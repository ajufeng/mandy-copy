//! On-demand cached attachment `VkImageView` resolution for RTVs and DSVs.
//!
//! Ensures every dynamic-rendering attachment view strictly satisfies:
//! - `VUID-VkRenderingInfo-imageView-06070` (`levelCount == 1`)
//! - `VUID-VkRenderingAttachmentInfo-imageView-06129` (stencil aspect present on stencil attachments)
//! - Non-zero `mip_slice`, `first_array_slice`, subset `array_size`, and sRGB/typeless format casts.

use std::sync::Arc;

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_backend::{UnifiedPipelineLayout, VulkanDevice};
use vk_cmd_ir::{GpuVa, QueryKind, ResourceId};
use vk_pipelines::{CompiledPipeline, dxgi_format_to_vk};
use vk_textures::GpuTexture;

/// Resolved Vulkan buffer binding for a guest resource or BDA address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayBufferBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
    pub guest_va: GpuVa,
}

/// Resolved Vulkan image binding for a guest texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayImageBinding {
    pub image: vk::Image,
    pub format: vk::Format,
    pub dxgi_format: u32,
    pub aspects: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub is_volume: bool,
    pub simultaneous_access: bool,
    pub sampled_in_general: bool,
    pub presentable: bool,
}

impl ReplayImageBinding {
    /// Constructs a [`ReplayImageBinding`] directly from a [`vk_textures::GpuTexture`].
    pub fn from_gpu_texture(tex: &GpuTexture, dxgi_format: u32, is_volume: bool) -> Self {
        Self {
            image: tex.raw(),
            format: tex.format(),
            dxgi_format,
            aspects: tex.aspect_mask(),
            extent: tex.extent(),
            mip_levels: tex.mip_levels(),
            array_layers: tex.array_layers(),
            samples: tex.samples(),
            is_volume,
            simultaneous_access: false,
            sampled_in_general: false,
            presentable: false,
        }
    }

    /// Returns the mip extent `[w, h, d]` for `mip_level`.
    #[inline]
    pub const fn mip_extent(&self, mip_level: u32) -> vk::Extent3D {
        let shift = if mip_level >= 32 { 31 } else { mip_level };
        let w = self.extent.width >> shift;
        let h = self.extent.height >> shift;
        let d = if self.is_volume {
            self.extent.depth >> shift
        } else {
            1
        };
        vk::Extent3D {
            width: if w == 0 { 1 } else { w },
            height: if h == 0 { 1 } else { h },
            depth: if d == 0 { 1 } else { d },
        }
    }

    /// Decomposes a D3D12 subresource index into `(mip_level, array_layer)`.
    #[inline]
    pub const fn decompose_subresource(&self, subresource: u32) -> (u32, u32) {
        let mips = if self.mip_levels == 0 {
            1
        } else {
            self.mip_levels
        };
        (subresource % mips, subresource / mips)
    }
}

/// Resolved Vulkan image view for an RTV or DSV attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayImageView {
    pub resource: ResourceId,
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub extent: vk::Extent2D,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

/// Key uniquely identifying an attachment view for lookup in [`crate::ReplayResourceTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachmentViewKey {
    pub resource: ResourceId,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub format: vk::Format,
}

/// Resolved pipeline entry supporting `OMSetSampleMaskX` masked twin switching, `RECTLIST` GS,
/// unbound vertex-binding zero-page fallback, and per-pipeline `code_base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayPipelineEntry {
    pub base: vk::Pipeline,
    pub masked_twin: Option<vk::Pipeline>,
    pub rect_list_gs: Option<vk::Pipeline>,
    pub sample_mask_failed: bool,
    pub is_mesh: bool,
    pub dynamic_vertex_stride: bool,
    pub primitive_restart_enable: bool,
    pub inline_vb_table: bool,
    /// Bitmask of vertex input binding slots (`0..32`) declared by this graphics PSO.
    pub vertex_binding_mask: u32,
    /// Per-PSO guest shader code virtual address for `s_getpc_b64` PC-relative loads (`0` = fallback to global).
    pub code_base: u64,
    pub layout: vk::PipelineLayout,
    pub push_constant_stages: vk::ShaderStageFlags,
    pub push_constant_bytes: u32,
}

impl ReplayPipelineEntry {
    /// Builds a [`ReplayPipelineEntry`] from `vk-pipelines` [`CompiledPipeline`] handles and
    /// [`UnifiedPipelineLayout`].
    pub fn from_compiled(
        base: &CompiledPipeline,
        masked_twin: Option<&CompiledPipeline>,
        rect_list_gs: Option<&CompiledPipeline>,
        sample_mask_failed: bool,
        is_mesh: bool,
        layout: &UnifiedPipelineLayout,
    ) -> Self {
        Self {
            base: base.raw(),
            masked_twin: masked_twin.map(CompiledPipeline::raw),
            rect_list_gs: rect_list_gs.map(CompiledPipeline::raw),
            sample_mask_failed,
            is_mesh,
            dynamic_vertex_stride: base.uses_dynamic_vertex_stride(),
            primitive_restart_enable: base.primitive_restart_enable(),
            inline_vb_table: false,
            vertex_binding_mask: base.vertex_binding_mask(),
            code_base: 0,
            layout: layout.pipeline_layout(),
            push_constant_stages: layout.push_constant_stages(),
            push_constant_bytes: layout.push_constant_bytes(),
        }
    }
}

/// Resolved Vulkan query pool bound to a D3D12-X [`vk_cmd_ir::QueryHeapId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayQueryPool {
    pub pool: vk::QueryPool,
    pub kind: QueryKind,
    pub count: u32,
}

/// Request parameters for resolving an RTV or DSV attachment `VkImageView`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachmentViewRequest {
    pub resource: ResourceId,
    pub dxgi_format: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

/// Pluggable on-demand attachment `VkImageView` provider for [`crate::ReplayResourceTable`].
///
/// Implementations (such as `LiveVulkanSubmitter` backed by `OwnedGpuImage` or standalone
/// [`DeviceAttachmentViewCache`]) create and cache per-`(mip, slice, count, format)` attachment
/// views on demand and own their lifetime until GPU retirement / drop.
pub trait AttachmentViewProvider: Send + Sync {
    /// Resolves (or lazily creates and caches) an attachment [`ReplayImageView`] matching `req`
    /// and `binding`.
    fn resolve_attachment_view(
        &self,
        req: AttachmentViewRequest,
        binding: &ReplayImageBinding,
    ) -> Option<ReplayImageView>;
}

/// Resolves the Vulkan view format for an RTV/DSV attachment request against `binding`.
///
/// Depth/stencil images always keep `binding.format` (e.g. when `D24_UNORM_S8_UINT` or
/// `D16_UNORM_S8_UINT` fell back to `D32_SFLOAT_S8_UINT`). Color images honor sRGB/typeless
/// reinterpretations when `dxgi_format` maps to a concrete Vulkan format.
#[inline]
pub fn resolve_attachment_vk_format(dxgi_format: u32, binding: &ReplayImageBinding) -> vk::Format {
    if dxgi_format == 0 || dxgi_format == binding.dxgi_format {
        return binding.format;
    }
    if binding.aspects.contains(vk::ImageAspectFlags::DEPTH)
        || binding.aspects.contains(vk::ImageAspectFlags::STENCIL)
    {
        return binding.format;
    }
    let mapped = dxgi_format_to_vk(dxgi_format);
    if mapped == vk::Format::UNDEFINED {
        binding.format
    } else {
        mapped
    }
}

/// Computes the VUID-safe attachment subresource parameters
/// `(mip_level, base_array_layer, layer_count, view_type, mip_extent_2d)` for `req` on `binding`.
pub fn compute_attachment_subrange(
    req: AttachmentViewRequest,
    binding: &ReplayImageBinding,
) -> (u32, u32, u32, vk::ImageViewType, vk::Extent2D) {
    let max_mip = binding.mip_levels.max(1) - 1;
    let mip_level = req.mip_slice.min(max_mip);
    let mip_ext = binding.mip_extent(mip_level);
    let extent_2d = vk::Extent2D {
        width: mip_ext.width.max(1),
        height: mip_ext.height.max(1),
    };
    let total_layers = if binding.is_volume {
        mip_ext.depth.max(1)
    } else {
        binding.array_layers.max(1)
    };
    let base_layer = req.first_array_slice.min(total_layers - 1);
    let remaining = total_layers - base_layer;
    let layer_count = if req.array_size == 0 || req.array_size == u32::MAX {
        remaining
    } else {
        req.array_size.min(remaining).max(1)
    };
    let view_type = if layer_count > 1 {
        vk::ImageViewType::TYPE_2D_ARRAY
    } else {
        vk::ImageViewType::TYPE_2D
    };
    (mip_level, base_layer, layer_count, view_type, extent_2d)
}

/// Standalone device-backed on-demand attachment `VkImageView` cache for [`crate::ReplayResourceTable`].
///
/// Caches views keyed by `(VkImage raw handle, AttachmentViewKey)` so recreated images under the
/// same [`ResourceId`] never alias stale handles, and destroys all created views on `Drop`.
pub struct DeviceAttachmentViewCache {
    device: Arc<VulkanDevice>,
    cache: RwLock<FxHashMap<(u64, AttachmentViewKey), ReplayImageView>>,
    owned_views: Mutex<Vec<vk::ImageView>>,
}

impl DeviceAttachmentViewCache {
    /// Creates an empty on-demand attachment view cache bound to `device`.
    pub fn new(device: Arc<VulkanDevice>) -> Self {
        Self {
            device,
            cache: RwLock::new(FxHashMap::default()),
            owned_views: Mutex::new(Vec::new()),
        }
    }
}

impl AttachmentViewProvider for DeviceAttachmentViewCache {
    fn resolve_attachment_view(
        &self,
        req: AttachmentViewRequest,
        binding: &ReplayImageBinding,
    ) -> Option<ReplayImageView> {
        let is_ds = binding
            .aspects
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let att_usage = if is_ds {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
        let req_feature = if is_ds {
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::FormatFeatureFlags::COLOR_ATTACHMENT
        };
        let requested_format = resolve_attachment_vk_format(req.dxgi_format, binding);
        // SAFETY: `self.device.physical_device()` belongs to `self.device.instance()`.
        let req_feats = unsafe {
            self.device
                .instance()
                .raw()
                .get_physical_device_format_properties(
                    self.device.physical_device(),
                    requested_format,
                )
                .optimal_tiling_features
        };
        let format = if req_feats.contains(req_feature) {
            requested_format
        } else {
            binding.format
        };
        let (mip_level, base_array_layer, layer_count, view_type, extent) =
            compute_attachment_subrange(req, binding);
        let img_raw = vk::Handle::as_raw(binding.image);
        let key = AttachmentViewKey {
            resource: req.resource,
            mip_slice: mip_level,
            first_array_slice: base_array_layer,
            array_size: layer_count,
            format,
        };
        if let Some(&hit) = self.cache.read().get(&(img_raw, key)) {
            return Some(hit);
        }

        let mut cache = self.cache.write();
        if let Some(&hit) = cache.get(&(img_raw, key)) {
            return Some(hit);
        }

        // Restrict view usage to attachment-only so sRGB views on `EXTENDED_USAGE` storage+RTV
        // images never violate `VUID-VkImageViewCreateInfo-usage-02275`.
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default().usage(att_usage);
        let ci = vk::ImageViewCreateInfo::default()
            .image(binding.image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: binding.aspects,
                base_mip_level: mip_level,
                level_count: 1,
                base_array_layer,
                layer_count,
            })
            .push_next(&mut usage_ci);
        // SAFETY: `binding.image` is a live `VkImage` on `self.device`, `level_count == 1`, and
        // `mip_level` / `base_array_layer` / `layer_count` were clamped within image bounds.
        let view = unsafe { self.device.raw().create_image_view(&ci, None) }.ok()?;
        self.owned_views.lock().push(view);

        let entry = ReplayImageView {
            resource: req.resource,
            view,
            image: binding.image,
            format,
            aspects: binding.aspects,
            extent,
            mip_level,
            base_array_layer,
            layer_count,
        };
        cache.insert((img_raw, key), entry);
        Some(entry)
    }
}

impl Drop for DeviceAttachmentViewCache {
    fn drop(&mut self) {
        let raw = self.device.raw();
        let mut views = self.owned_views.lock();
        for view in views.drain(..) {
            if view != vk::ImageView::null() {
                // SAFETY: Caller waits GPU idle before dropping `ReplayResourceTable`.
                unsafe { raw.destroy_image_view(view, None) };
            }
        }
    }
}

//! Helper types, cached on-demand `VkImageView`s, and minimal D3D12-dynamic initial state
//! defaults for [`crate::LiveVulkanSubmitter`].

use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_backend::{ViewKey, VulkanDevice};
use vk_cmd_ir::ResourceId;
use vk_d3d12x::D3d12ResourceDesc;
use vk_memory::select_memory_type;
use vk_replay::{
    AttachmentViewRequest, ReplayImageBinding, ReplayImageView, SubAllocation, VulkanSubAllocator,
    compute_attachment_subrange, resolve_attachment_vk_format,
};
use vk_textures::format::{
    DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R32_TYPELESS,
};
use vk_textures::{FormatSupport, dxgi_to_vk, mutable_image_create_flags};

use crate::error::BridgeError;
use crate::submitter_render_tex::{format_supports_view_usage, validated_mutable_formats};

/// Cache key for on-demand `VkImageView`s owned by an [`OwnedGpuImage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageViewSpec {
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub aspect_mask: vk::ImageAspectFlags,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub swizzle: [vk::ComponentSwizzle; 4],
    pub min_lod_bits: u32,
    pub usage: vk::ImageUsageFlags,
}

/// Sub-allocated optimal-tiling Vulkan image paired with its primary sampled view, optional
/// level-1 attachment view, and interior-synchronized on-demand view cache (fixes
/// `maxMemoryAllocationCount`, `VUID-06070`, `VUID-06129`, and per-subresource/format views).
///
/// Field drop order guarantees all `VkImageView`s are destroyed before `image`, which is
/// destroyed before `_alloc` returns its byte range to [`VulkanSubAllocator`].
pub struct OwnedGpuImage {
    device: Arc<VulkanDevice>,
    view: vk::ImageView,
    attachment_view: vk::ImageView,
    cached_views: Mutex<FxHashMap<ImageViewSpec, vk::ImageView>>,
    image: vk::Image,
    _alloc: SubAllocation,
    image_type: vk::ImageType,
    format: vk::Format,
    dxgi_format: u32,
    mutable_formats: Vec<vk::Format>,
    aspects: vk::ImageAspectFlags,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: vk::SampleCountFlags,
    is_volume: bool,
    supports_sampled: bool,
    supports_storage: bool,
    supports_attachment: bool,
    supports_transfer_dst: bool,
}

impl OwnedGpuImage {
    /// Creates a sub-allocated 2D color render-target + sampled + transfer texture.
    pub fn new_color_2d(
        device: Arc<VulkanDevice>,
        allocator: &Arc<VulkanSubAllocator>,
        width: u32,
        height: u32,
        format: vk::Format,
        dxgi_format: u32,
    ) -> Result<Self, BridgeError> {
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let props = unsafe {
            device
                .instance()
                .raw()
                .get_physical_device_format_properties(device.physical_device(), format)
        };
        let feats = props.optimal_tiling_features;
        if feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        let mutable_formats = validated_mutable_formats(
            &device,
            dxgi_format,
            format,
            vk::ImageAspectFlags::COLOR,
            usage.contains(vk::ImageUsageFlags::STORAGE),
        );
        let create_flags = mutable_image_create_flags(&mutable_formats);
        Self::create_internal(
            device,
            allocator,
            vk::ImageType::TYPE_2D,
            vk::ImageViewType::TYPE_2D,
            vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            },
            1,
            1,
            vk::SampleCountFlags::TYPE_1,
            format,
            dxgi_format,
            mutable_formats,
            create_flags,
            vk::ImageAspectFlags::COLOR,
            usage,
            false,
        )
    }

    /// Creates a sub-allocated Vulkan image from a guest [`D3d12ResourceDesc`], strictly gating
    /// usage flags and create flags against physical-device `optimalTilingFeatures` for zero VVL
    /// errors.
    pub fn from_d3d12_desc(
        device: Arc<VulkanDevice>,
        allocator: &Arc<VulkanSubAllocator>,
        desc: &D3d12ResourceDesc,
    ) -> Result<Self, BridgeError> {
        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let fmt_support = unsafe {
            FormatSupport::probe(
                device.instance().raw(),
                device.physical_device(),
                device.caps(),
            )
        };
        // Typeless single-channel depth resources (`R32_TYPELESS` / `R16_TYPELESS` with
        // `ALLOW_DEPTH_STENCIL`) must be created with Vulkan depth formats so DSV attachment
        // usage is legal.
        let effective_dxgi = if (desc.flags & 2) != 0 {
            match desc.format {
                DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_D32_FLOAT,
                DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_D16_UNORM,
                other => other,
            }
        } else {
            desc.format
        };
        let fmt_info = dxgi_to_vk(effective_dxgi, fmt_support).map_err(|_| {
            BridgeError::InvalidArgument(format!("unsupported DXGI texture format {}", desc.format))
        })?;
        if fmt_info.vk_format == vk::Format::UNDEFINED {
            return Err(BridgeError::InvalidArgument(format!(
                "DXGI format {} resolved to VK_FORMAT_UNDEFINED",
                desc.format
            )));
        }

        let (image_type, is_volume) = match desc.dimension {
            2 => (vk::ImageType::TYPE_1D, false),
            3 => (vk::ImageType::TYPE_2D, false),
            4 => (vk::ImageType::TYPE_3D, true),
            _ => {
                return Err(BridgeError::InvalidArgument(format!(
                    "non-image D3D12 resource dimension {}",
                    desc.dimension
                )));
            }
        };
        let width = u32::try_from(desc.width.clamp(1, 16_384)).unwrap_or(1);
        let height = if image_type == vk::ImageType::TYPE_1D {
            1
        } else {
            desc.height.clamp(1, 16_384)
        };
        let (depth, array_layers) = if is_volume {
            (u32::from(desc.depth_or_array_size).clamp(1, 2_048), 1)
        } else {
            (1, u32::from(desc.depth_or_array_size).clamp(1, 2_048))
        };
        let max_dim = width.max(height).max(depth);
        let max_mips = 32 - max_dim.leading_zeros();
        // D3D12 convention: `mip_levels == 0` requests the full mip chain (`max_mips`).
        let mip_levels = if desc.mip_levels == 0 {
            max_mips
        } else {
            u32::from(desc.mip_levels).clamp(1, max_mips)
        };
        // VUID-VkImageCreateInfo-samples-02257: MSAA (`samples != TYPE_1`) requires
        // `imageType == TYPE_2D && mipLevels == 1`.
        let samples = if image_type == vk::ImageType::TYPE_2D && mip_levels == 1 {
            match desc.sample_desc.count {
                2 => vk::SampleCountFlags::TYPE_2,
                4 => vk::SampleCountFlags::TYPE_4,
                8 => vk::SampleCountFlags::TYPE_8,
                _ => vk::SampleCountFlags::TYPE_1,
            }
        } else {
            vk::SampleCountFlags::TYPE_1
        };
        let view_type = match (image_type, array_layers > 1) {
            (vk::ImageType::TYPE_1D, false) => vk::ImageViewType::TYPE_1D,
            (vk::ImageType::TYPE_1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (vk::ImageType::TYPE_2D, false) => vk::ImageViewType::TYPE_2D,
            (vk::ImageType::TYPE_2D, true) => vk::ImageViewType::TYPE_2D_ARRAY,
            _ => vk::ImageViewType::TYPE_3D,
        };

        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let props = unsafe {
            device
                .instance()
                .raw()
                .get_physical_device_format_properties(device.physical_device(), fmt_info.vk_format)
        };
        let feats = props.optimal_tiling_features;
        let mut usage = vk::ImageUsageFlags::empty();
        if feats.contains(vk::FormatFeatureFlags::TRANSFER_SRC) {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if feats.contains(vk::FormatFeatureFlags::TRANSFER_DST) {
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        if feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            usage |= vk::ImageUsageFlags::SAMPLED;
        }
        if (desc.flags & 1) != 0 && feats.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if (desc.flags & 2) != 0 && feats.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        if (desc.flags & 4) != 0
            && samples == vk::SampleCountFlags::TYPE_1
            && feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
        {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        // Allow RTV usage on uncompressed color 2D textures when hardware supports it so
        // guest RTVs without explicit flag bit 1 remain clearable/presentable.
        if fmt_info.aspect == vk::ImageAspectFlags::COLOR
            && fmt_info.block_dim == 1
            && feats.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
        {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        // Also allow DSV usage on depth/stencil textures when hardware supports it.
        if fmt_info.is_depth_stencil()
            && feats.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        // VUID-VkImageCreateInfo-usage-requiredbitmask: `usage` must never be 0.
        if usage.is_empty() {
            return Err(BridgeError::InvalidArgument(format!(
                "format {:?} supports no optimal-tiling image usage flags",
                fmt_info.vk_format
            )));
        }

        let mutable_formats = validated_mutable_formats(
            &device,
            desc.format,
            fmt_info.vk_format,
            fmt_info.aspect,
            usage.contains(vk::ImageUsageFlags::STORAGE),
        );
        let mut create_flags = mutable_image_create_flags(&mutable_formats);
        // VUID-00949: `CUBE_COMPATIBLE` requires 2D, square, `array_layers >= 6`, and 1x samples.
        if image_type == vk::ImageType::TYPE_2D
            && width == height
            && array_layers >= 6
            && samples == vk::SampleCountFlags::TYPE_1
        {
            create_flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        // VUID-00950: `2D_ARRAY_COMPATIBLE` is valid on 3D images so 2D/2DArray slice RTV/UAV views work.
        if image_type == vk::ImageType::TYPE_3D {
            create_flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }

        Self::create_internal(
            device,
            allocator,
            image_type,
            view_type,
            vk::Extent3D {
                width,
                height,
                depth,
            },
            mip_levels,
            array_layers,
            samples,
            fmt_info.vk_format,
            desc.format,
            mutable_formats,
            create_flags,
            fmt_info.aspect,
            usage,
            is_volume,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_internal(
        device: Arc<VulkanDevice>,
        allocator: &Arc<VulkanSubAllocator>,
        image_type: vk::ImageType,
        view_type: vk::ImageViewType,
        extent: vk::Extent3D,
        mip_levels: u32,
        array_layers: u32,
        samples: vk::SampleCountFlags,
        format: vk::Format,
        dxgi_format: u32,
        mutable_formats: Vec<vk::Format>,
        create_flags: vk::ImageCreateFlags,
        aspects: vk::ImageAspectFlags,
        usage: vk::ImageUsageFlags,
        is_volume: bool,
    ) -> Result<Self, BridgeError> {
        let raw = device.raw();
        let mut fmt_list_ci =
            vk::ImageFormatListCreateInfo::default().view_formats(&mutable_formats);
        let mut img_ci = vk::ImageCreateInfo::default()
            .flags(create_flags)
            .image_type(image_type)
            .format(format)
            .extent(extent)
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if mutable_formats.len() > 1 {
            img_ci = img_ci.push_next(&mut fmt_list_ci);
        }
        // SAFETY: `img_ci` parameters, create flags, and format list were validated against props.
        let image = unsafe {
            raw.create_image(&img_ci, None)
                .map_err(|r| BridgeError::InvalidArgument(format!("vkCreateImage: {r:?}")))?
        };
        // SAFETY: `image` was just created on `device`.
        let reqs = unsafe { raw.get_image_memory_requirements(image) };
        let mem_type = select_memory_type(
            device.vulkan_memory_facts(),
            reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            reqs.size,
        )
        .ok_or_else(|| {
            // SAFETY: Clean up `image` before returning OOM.
            unsafe { raw.destroy_image(image, None) };
            BridgeError::InvalidArgument("no DEVICE_LOCAL memory type for image".into())
        })?;

        let alloc = match allocator.allocate(reqs.size, reqs.alignment, mem_type, false, false, true)
        {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up `image` on sub-allocation error.
                unsafe { raw.destroy_image(image, None) };
                return Err(BridgeError::Replay(err));
            }
        };

        // SAFETY: `alloc` satisfies `image`'s memory type, size, and alignment requirements.
        if let Err(res) = unsafe { raw.bind_image_memory(image, alloc.memory(), alloc.offset()) } {
            // SAFETY: Clean up `image` before `alloc` drops.
            unsafe { raw.destroy_image(image, None) };
            return Err(BridgeError::InvalidArgument(format!(
                "vkBindImageMemory: {res:?}"
            )));
        }

        // Primary sampled/default view: single-aspect DEPTH for depth-stencil images (required by
        // `VUID-VkDescriptorImageInfo-imageView-01976`).
        let sampled_aspect = if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspects
        };
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: sampled_aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            });
        // SAFETY: `image` is bound and `view_ci` matches its format, aspect, and subresource range.
        let view = match unsafe { raw.create_image_view(&view_ci, None) } {
            Ok(v) => v,
            Err(res) => {
                // SAFETY: Clean up `image` before `alloc` drops.
                unsafe { raw.destroy_image(image, None) };
                return Err(BridgeError::InvalidArgument(format!(
                    "vkCreateImageView: {res:?}"
                )));
            }
        };

        // Dedicated level-0 attachment view: ALWAYS `level_count = 1` (`VUID-06070`) and full
        // `aspects` including `STENCIL` (`VUID-06129`).
        let supports_attachment = usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let attachment_view = if supports_attachment {
            let att_layers = if is_volume {
                extent.depth.max(1)
            } else {
                array_layers.max(1)
            };
            let att_view_type = match (image_type, att_layers > 1) {
                (vk::ImageType::TYPE_1D, false) => vk::ImageViewType::TYPE_1D,
                (vk::ImageType::TYPE_1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
                (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
                (_, false) => vk::ImageViewType::TYPE_2D,
            };
            let att_ci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(att_view_type)
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspects,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: att_layers,
                });
            // SAFETY: `image` is bound with attachment usage and `att_ci` has `level_count == 1`.
            unsafe { raw.create_image_view(&att_ci, None) }.unwrap_or(vk::ImageView::null())
        } else {
            vk::ImageView::null()
        };

        Ok(Self {
            device,
            view,
            attachment_view,
            cached_views: Mutex::new(FxHashMap::default()),
            image,
            _alloc: alloc,
            image_type,
            format,
            dxgi_format,
            mutable_formats,
            aspects,
            extent,
            mip_levels,
            array_layers,
            samples,
            is_volume,
            supports_sampled: usage.contains(vk::ImageUsageFlags::SAMPLED),
            supports_storage: usage.contains(vk::ImageUsageFlags::STORAGE),
            supports_attachment,
            supports_transfer_dst: usage.contains(vk::ImageUsageFlags::TRANSFER_DST),
        })
    }

    #[inline]
    pub(crate) const fn supports_transfer_dst(&self) -> bool {
        self.supports_transfer_dst
    }

    #[inline]
    pub fn raw(&self) -> vk::Image {
        self.image
    }

    #[inline]
    pub fn view(&self) -> vk::ImageView {
        self.view
    }

    #[inline]
    pub fn image_type(&self) -> vk::ImageType {
        self.image_type
    }

    #[inline]
    pub fn format(&self) -> vk::Format {
        self.format
    }

    #[inline]
    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }

    #[inline]
    pub fn aspects(&self) -> vk::ImageAspectFlags {
        self.aspects
    }

    #[inline]
    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    #[inline]
    pub fn array_layers(&self) -> u32 {
        self.array_layers
    }

    #[inline]
    pub fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    #[inline]
    pub fn is_volume(&self) -> bool {
        self.is_volume
    }

    #[inline]
    pub fn supports_sampled(&self) -> bool {
        self.supports_sampled
    }

    #[inline]
    pub fn supports_storage(&self) -> bool {
        self.supports_storage
    }

    /// Returns `true` if `fmt` is legal for creating a `VkImageView` on this image AND its
    /// `optimalTilingFeatures` support every flag in `usage` (`VUID-VkImageViewCreateInfo-usage-02275`).
    pub fn supports_view_format_for_usage(&self, fmt: vk::Format, usage: vk::ImageUsageFlags) -> bool {
        (fmt == self.format || self.mutable_formats.contains(&fmt))
            && format_supports_view_usage(&self.device, fmt, usage)
    }

    /// Resolves (or lazily creates and caches) an attachment `VkImageView` for `req` with
    /// `level_count = 1` (`VUID-06070`) and full `aspects` including `STENCIL` (`VUID-06129`).
    pub fn get_or_create_attachment_view(
        &self,
        req: AttachmentViewRequest,
        binding: &ReplayImageBinding,
    ) -> Option<ReplayImageView> {
        if !self.supports_attachment {
            return None;
        }
        let att_usage = if self
            .aspects
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
        let requested_fmt = resolve_attachment_vk_format(req.dxgi_format, binding);
        let format = if self.supports_view_format_for_usage(requested_fmt, att_usage) {
            requested_fmt
        } else if self.supports_view_format_for_usage(self.format, att_usage) {
            self.format
        } else {
            return None;
        };
        let (mip_level, base_array_layer, layer_count, _, extent) =
            compute_attachment_subrange(req, binding);
        let view_type = match (self.image_type, layer_count > 1) {
            (vk::ImageType::TYPE_1D, false) => vk::ImageViewType::TYPE_1D,
            (vk::ImageType::TYPE_1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
            (_, false) => vk::ImageViewType::TYPE_2D,
        };
        let default_layers = if self.is_volume {
            self.extent.depth.max(1)
        } else {
            self.array_layers.max(1)
        };
        if self.attachment_view != vk::ImageView::null()
            && mip_level == 0
            && base_array_layer == 0
            && layer_count == default_layers
            && format == self.format
        {
            return Some(ReplayImageView {
                resource: req.resource,
                view: self.attachment_view,
                image: self.image,
                format,
                aspects: self.aspects,
                extent,
                mip_level: 0,
                base_array_layer: 0,
                layer_count,
            });
        }

        let spec = ImageViewSpec {
            view_type,
            format,
            aspect_mask: self.aspects,
            base_mip_level: mip_level,
            level_count: 1,
            base_array_layer,
            layer_count,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            min_lod_bits: 0.0f32.to_bits(),
            usage: att_usage,
        };
        let view = self.get_or_create_spec_view(spec)?;
        Some(ReplayImageView {
            resource: req.resource,
            view,
            image: self.image,
            format,
            aspects: self.aspects,
            extent,
            mip_level,
            base_array_layer,
            layer_count,
        })
    }

    /// Resolves (or lazily creates and caches) a per-`T#` bindless `VkImageView` matching `key`
    /// (format, viewType, mip/array subrange, component swizzle, restricted view usage, and
    /// absolute `minLod`).
    pub fn get_or_create_bindless_view(&self, key: &ViewKey) -> Option<vk::ImageView> {
        let usage = if key.needs_storage_slot {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::SAMPLED
        };
        let format = if self.supports_view_format_for_usage(key.format, usage) {
            key.format
        } else if self.supports_view_format_for_usage(self.format, usage) {
            self.format
        } else {
            return None;
        };
        let spec = ImageViewSpec {
            view_type: key.view_type,
            format,
            aspect_mask: key.aspect_mask,
            base_mip_level: key.base_mip_level,
            level_count: key.level_count,
            base_array_layer: key.base_array_layer,
            layer_count: key.layer_count,
            swizzle: key.swizzle,
            min_lod_bits: key.min_lod_bits,
            usage,
        };
        self.get_or_create_spec_view(spec)
    }

    fn get_or_create_spec_view(&self, spec: ImageViewSpec) -> Option<vk::ImageView> {
        let mut cache = self.cached_views.lock();
        if let Some(&hit) = cache.get(&spec) {
            return Some(hit);
        }
        let mut base_mip = spec.base_mip_level;
        let mut level_count = spec.level_count.max(1);
        let last_mip = base_mip.saturating_add(level_count - 1);
        let raw_min_lod = f32::from_bits(spec.min_lod_bits);
        let mut min_lod_ci = vk::ImageViewMinLodCreateInfoEXT::default();
        let mut chain_min_lod = false;
        if raw_min_lod.is_finite() && raw_min_lod > base_mip as f32 && raw_min_lod <= last_mip as f32
        {
            if self.device.caps().image_view_min_lod {
                min_lod_ci = min_lod_ci.min_lod(raw_min_lod);
                chain_min_lod = true;
            } else {
                let shifted = (raw_min_lod.floor() as u32).min(last_mip);
                let delta = shifted.saturating_sub(base_mip);
                base_mip = shifted;
                level_count = level_count.saturating_sub(delta).max(1);
            }
        }
        // Restrict `VkImageView` usage strictly to the target usage so mutable sRGB views on
        // `EXTENDED_USAGE` storage/attachment images never violate `VUID-02275`.
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default().usage(spec.usage);
        let mut ci = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(spec.view_type)
            .format(spec.format)
            .components(vk::ComponentMapping {
                r: spec.swizzle[0],
                g: spec.swizzle[1],
                b: spec.swizzle[2],
                a: spec.swizzle[3],
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: spec.aspect_mask,
                base_mip_level: base_mip,
                level_count,
                base_array_layer: spec.base_array_layer,
                layer_count: spec.layer_count,
            })
            .push_next(&mut usage_ci);
        if chain_min_lod {
            ci = ci.push_next(&mut min_lod_ci);
        }
        // SAFETY: `self.image` is live on `self.device` and `spec` is validated within bounds.
        let view = unsafe { self.device.raw().create_image_view(&ci, None) }.ok()?;
        cache.insert(spec, view);
        Some(view)
    }

    pub fn replay_binding(&self) -> ReplayImageBinding {
        ReplayImageBinding {
            image: self.image,
            format: self.format,
            dxgi_format: self.dxgi_format,
            aspects: self.aspects,
            extent: self.extent,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            samples: self.samples,
            is_volume: self.is_volume,
            simultaneous_access: false,
            sampled_in_general: false,
            presentable: self.aspects == vk::ImageAspectFlags::COLOR && !self.is_volume,
        }
    }

    /// Returns the level-0 default attachment view (when attachment usage is supported).
    pub fn replay_view(&self, id: ResourceId) -> Option<ReplayImageView> {
        if self.attachment_view == vk::ImageView::null() {
            return None;
        }
        Some(ReplayImageView {
            resource: id,
            view: self.attachment_view,
            image: self.image,
            format: self.format,
            aspects: self.aspects,
            extent: vk::Extent2D {
                width: self.extent.width,
                height: self.extent.height,
            },
            mip_level: 0,
            base_array_layer: 0,
            layer_count: if self.is_volume {
                self.extent.depth.max(1)
            } else {
                self.array_layers.max(1)
            },
        })
    }
}

impl Drop for OwnedGpuImage {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Caller drains GPU idle (or retires past timeline) before dropping `OwnedGpuImage`.
        unsafe {
            for (_, v) in self.cached_views.get_mut().drain() {
                if v != vk::ImageView::null() {
                    raw.destroy_image_view(v, None);
                }
            }
            if self.attachment_view != vk::ImageView::null() {
                raw.destroy_image_view(self.attachment_view, None);
                self.attachment_view = vk::ImageView::null();
            }
            if self.view != vk::ImageView::null() {
                raw.destroy_image_view(self.view, None);
                self.view = vk::ImageView::null();
            }
            if self.image != vk::Image::null() {
                raw.destroy_image(self.image, None);
                self.image = vk::Image::null();
            }
        }
    }
}

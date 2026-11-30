//! Helper types and initial dynamic-state emission for [`crate::LiveVulkanSubmitter`].

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::ResourceId;
use vk_d3d12x::D3d12ResourceDesc;
use vk_memory::select_memory_type;
use vk_replay::{ReplayImageBinding, ReplayImageView, SubAllocation, VulkanSubAllocator};
use vk_textures::{FormatSupport, GpuTexture, GpuTextureCreateInfo, SurfaceDimension, dxgi_to_vk};

use crate::error::BridgeError;

/// Sub-allocated optimal-tiling Vulkan image paired with its primary `VkImageView` (fixes
/// `maxMemoryAllocationCount` by sub-allocating from [`VulkanSubAllocator`] optimal-image blocks).
///
/// Field drop order guarantees `view` is destroyed before `image`, which is destroyed before
/// `_alloc` returns its byte range to [`VulkanSubAllocator`].
pub struct OwnedGpuImage {
    device: Arc<VulkanDevice>,
    view: vk::ImageView,
    image: vk::Image,
    _alloc: SubAllocation,
    format: vk::Format,
    dxgi_format: u32,
    aspects: vk::ImageAspectFlags,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: vk::SampleCountFlags,
    is_volume: bool,
    supports_sampled: bool,
    supports_storage: bool,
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
            vk::ImageAspectFlags::COLOR,
            usage,
            false,
        )
    }

    /// Creates a sub-allocated Vulkan image from a guest [`D3d12ResourceDesc`], strictly gating
    /// usage flags against physical-device `optimalTilingFeatures` for zero VVL errors.
    pub fn from_d3d12_desc(
        device: Arc<VulkanDevice>,
        allocator: &Arc<VulkanSubAllocator>,
        desc: &D3d12ResourceDesc,
    ) -> Result<Self, BridgeError> {
        let fmt_support = FormatSupport::from_caps(device.caps(), false);
        let fmt_info = dxgi_to_vk(desc.format, fmt_support).map_err(|_| {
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
        // VUID-VkImageCreateInfo-usage-requiredbitmask: `usage` must never be 0.
        if usage.is_empty() {
            return Err(BridgeError::InvalidArgument(format!(
                "format {:?} supports no optimal-tiling image usage flags",
                fmt_info.vk_format
            )));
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
        aspects: vk::ImageAspectFlags,
        usage: vk::ImageUsageFlags,
        is_volume: bool,
    ) -> Result<Self, BridgeError> {
        let raw = device.raw();
        let img_ci = vk::ImageCreateInfo::default()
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
        // SAFETY: `img_ci` parameters were clamped and usage flags validated against format props.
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

        let view_aspect = if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspects
        };
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: view_aspect,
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

        Ok(Self {
            device,
            view,
            image,
            _alloc: alloc,
            format,
            dxgi_format,
            aspects,
            extent,
            mip_levels,
            array_layers,
            samples,
            is_volume,
            supports_sampled: usage.contains(vk::ImageUsageFlags::SAMPLED),
            supports_storage: usage.contains(vk::ImageUsageFlags::STORAGE),
        })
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

    pub fn replay_view(&self, id: ResourceId) -> ReplayImageView {
        ReplayImageView {
            resource: id,
            view: self.view,
            image: self.image,
            format: self.format,
            aspects: self.aspects,
            extent: vk::Extent2D {
                width: self.extent.width,
                height: self.extent.height,
            },
            mip_level: 0,
            base_array_layer: 0,
            layer_count: self.array_layers,
        }
    }
}

impl Drop for OwnedGpuImage {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Caller drains GPU idle (or retires past timeline) before dropping `OwnedGpuImage`.
        unsafe {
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

/// Owned render-target / sampled 2D texture paired with its primary `VkImageView`.
///
/// Field drop order guarantees `view` is destroyed strictly BEFORE `texture` (`VkImage` +
/// `VkDeviceMemory`).
pub struct OwnedRenderTexture {
    device: Arc<VulkanDevice>,
    view: vk::ImageView,
    texture: GpuTexture,
    dxgi_format: u32,
}

impl OwnedRenderTexture {
    /// Creates an optimal 2D texture usable as RTV, sampled texture, and transfer src/dst.
    pub fn new_color_2d(
        device: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        format: vk::Format,
        dxgi_format: u32,
    ) -> Result<Self, BridgeError> {
        let info = GpuTextureCreateInfo {
            dimension: SurfaceDimension::Tex2d,
            width: width.max(1),
            height: height.max(1),
            depth_or_layers: 1,
            mip_levels: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format,
            mutable_formats: Default::default(),
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            allow_host_image_copy: false,
        };
        let texture = GpuTexture::new(Arc::clone(&device), &info)?;
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(texture.raw())
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `texture` owns a valid bound `vk::Image` on `device`.
        let view = unsafe {
            device
                .raw()
                .create_image_view(&view_ci, None)
                .map_err(|r| BridgeError::InvalidArgument(format!("vkCreateImageView: {r:?}")))?
        };
        Ok(Self {
            device,
            view,
            texture,
            dxgi_format,
        })
    }

    #[inline]
    pub fn texture(&self) -> &GpuTexture {
        &self.texture
    }

    #[inline]
    pub fn view(&self) -> vk::ImageView {
        self.view
    }

    #[inline]
    pub fn dxgi_format(&self) -> u32 {
        self.dxgi_format
    }

    pub fn replay_binding(&self) -> ReplayImageBinding {
        ReplayImageBinding::from_gpu_texture(&self.texture, self.dxgi_format, false)
    }

    pub fn replay_view(&self, id: ResourceId) -> ReplayImageView {
        let ext = self.texture.extent();
        ReplayImageView {
            resource: id,
            view: self.view,
            image: self.texture.raw(),
            format: self.texture.format(),
            aspects: self.texture.aspect_mask(),
            extent: vk::Extent2D {
                width: ext.width,
                height: ext.height,
            },
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        }
    }
}

impl Drop for OwnedRenderTexture {
    fn drop(&mut self) {
        if self.view != vk::ImageView::null() {
            // SAFETY: Caller drains GPU idle before dropping owned resources.
            unsafe { self.device.raw().destroy_image_view(self.view, None) };
            self.view = vk::ImageView::null();
        }
    }
}

/// Initializes all capability-gated core, EDS1, EDS2, and EDS3 dynamic states expected by
/// `vk-pipelines::PipelineLibrary` graphics PSOs (`dynamic_states_for_caps`) on a freshly begun
/// graphics-capable primary command buffer.
///
/// # Safety
/// `cmd` must be a valid primary `VkCommandBuffer` in the recording state on a graphics-capable
/// queue family of `device`.
pub(crate) unsafe fn emit_initial_dynamic_state_defaults(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
) {
    let raw = device.raw();
    let caps = device.caps();
    // SAFETY: Caller guarantees `cmd` is recording on a graphics-capable queue family.
    unsafe {
        raw.cmd_set_depth_bias(cmd, 0.0, 0.0, 0.0);
        raw.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
        raw.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
        raw.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
        raw.cmd_set_blend_constants(cmd, &[0.0, 0.0, 0.0, 0.0]);
        if caps.depth_bounds {
            raw.cmd_set_depth_bounds(cmd, 0.0, 1.0);
        }
        if caps.extended_dynamic_state {
            raw.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
            raw.cmd_set_front_face(cmd, vk::FrontFace::COUNTER_CLOCKWISE);
            raw.cmd_set_depth_test_enable(cmd, false);
            raw.cmd_set_depth_write_enable(cmd, false);
            raw.cmd_set_depth_compare_op(cmd, vk::CompareOp::ALWAYS);
            raw.cmd_set_stencil_test_enable(cmd, false);
            raw.cmd_set_stencil_op(
                cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::CompareOp::ALWAYS,
            );
            raw.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
            if caps.depth_bounds {
                raw.cmd_set_depth_bounds_test_enable(cmd, false);
            }
        }
        if caps.extended_dynamic_state2 {
            raw.cmd_set_rasterizer_discard_enable(cmd, false);
            raw.cmd_set_depth_bias_enable(cmd, false);
            raw.cmd_set_primitive_restart_enable(cmd, false);
        }
        if caps.extended_dynamic_state3
            && let Some(ref eds3) = device.extensions().extended_dynamic_state3
        {
            let max_att = (caps.descriptor_limits.max_color_attachments as usize).clamp(1, 8);
            if caps.eds3_polygon_mode {
                eds3.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
            }
            if caps.eds3_color_write_mask {
                let masks = [vk::ColorComponentFlags::RGBA; 8];
                eds3.cmd_set_color_write_mask(cmd, 0, &masks[..max_att]);
            }
            if caps.eds3_sample_mask {
                eds3.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[0xFFFF_FFFF]);
            }
            if caps.eds3_color_blend_enable {
                let enables = [vk::FALSE; 8];
                eds3.cmd_set_color_blend_enable(cmd, 0, &enables[..max_att]);
            }
            if caps.eds3_color_blend_equation {
                let eq = vk::ColorBlendEquationEXT::default()
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ZERO)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                    .alpha_blend_op(vk::BlendOp::ADD);
                let eqs = [eq; 8];
                eds3.cmd_set_color_blend_equation(cmd, 0, &eqs[..max_att]);
            }
            if caps.eds3_depth_clamp_enable {
                eds3.cmd_set_depth_clamp_enable(cmd, false);
            }
            if caps.eds3_depth_clip_enable {
                eds3.cmd_set_depth_clip_enable(cmd, true);
            }
        }
    }
}

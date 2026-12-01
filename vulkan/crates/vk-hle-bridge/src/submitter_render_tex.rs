//! Legacy standalone [`OwnedRenderTexture`] wrapper and minimal D3D12-dynamic initial state
//! defaults for [`crate::LiveVulkanSubmitter`].

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::ResourceId;
use vk_present::SurfaceExtent;
use vk_replay::{ReplayImageBinding, ReplayImageView, ReplayStats};
use vk_scheduler::DispatchOutcome;
use vk_textures::{GpuTexture, GpuTextureCreateInfo, SurfaceDimension, minimal_mutable_format_list};

use crate::error::BridgeError;

/// Returns `true` if `fmt`'s `optimalTilingFeatures` on `device` satisfy every image usage bit
/// in `usage` (`VUID-VkImageViewCreateInfo-usage-02275`).
pub(crate) fn format_supports_view_usage(
    device: &VulkanDevice,
    fmt: vk::Format,
    usage: vk::ImageUsageFlags,
) -> bool {
    // SAFETY: `device.physical_device()` belongs to `device.instance()`.
    let feats = unsafe {
        device
            .instance()
            .raw()
            .get_physical_device_format_properties(device.physical_device(), fmt)
            .optimal_tiling_features
    };
    (!usage.contains(vk::ImageUsageFlags::SAMPLED)
        || feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE))
        && (!usage.contains(vk::ImageUsageFlags::STORAGE)
            || feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE))
        && (!usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            || feats.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT))
        && (!usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            || feats.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT))
}

/// Computes the validated mutable view format list for `dxgi_format` on `device`.
pub(crate) fn validated_mutable_formats(
    device: &VulkanDevice,
    dxgi_format: u32,
    primary: vk::Format,
    aspects: vk::ImageAspectFlags,
    include_r32ui: bool,
) -> Vec<vk::Format> {
    if aspects != vk::ImageAspectFlags::COLOR {
        return Vec::new();
    }
    let raw = minimal_mutable_format_list(dxgi_format, include_r32ui);
    if raw.len() <= 1 {
        return Vec::new();
    }
    let mut filtered: Vec<vk::Format> = Vec::with_capacity(raw.len());
    for fmt in raw {
        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let props = unsafe {
            device
                .instance()
                .raw()
                .get_physical_device_format_properties(device.physical_device(), fmt)
        };
        let f = props.optimal_tiling_features;
        if (fmt == primary
            || f.intersects(
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::STORAGE_IMAGE,
            ))
            && !filtered.contains(&fmt)
        {
            filtered.push(fmt);
        }
    }
    if !filtered.contains(&primary) {
        filtered.push(primary);
    }
    if filtered.len() > 1 {
        filtered
    } else {
        Vec::new()
    }
}

/// Snapshot of a bound image resource ready to be read by `vk_present::PresentComposer`.
#[derive(Clone, Copy, Debug)]
pub struct PresentSourceInfo {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: SurfaceExtent,
    pub layout: vk::ImageLayout,
}

/// Snapshot of a live GPU image's metadata for Bindless Set 0 descriptor updates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageDescriptorInfo {
    pub image: vk::Image,
    pub image_type: vk::ImageType,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub is_volume: bool,
    pub supports_sampled: bool,
    pub supports_storage: bool,
}

/// Outcome returned when [`crate::LiveVulkanSubmitter`] replays and submits a command-list segment.
#[derive(Clone, Debug)]
pub struct SubmitSegmentOutcome {
    pub dispatch: DispatchOutcome,
    pub replay_stats: ReplayStats,
}

pub(crate) fn map_vk_err(op: &str, r: vk::Result) -> BridgeError {
    if r == vk::Result::ERROR_DEVICE_LOST {
        BridgeError::DeviceLost(format!("{op}: {r:?}"))
    } else {
        BridgeError::InvalidArgument(format!("{op}: {r:?}"))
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

/// Initializes ONLY the true D3D12-dynamic states expected by `vk-pipelines::dynamic_states_for_caps`
/// on a freshly begun graphics-capable primary command buffer.
///
/// Static PSO rasterizer, depth-stencil, blend, color write mask, depth bias, polygon mode, and
/// sample mask states are honored directly from `VkGraphicsPipelineCreateInfo` and are NEVER
/// overridden here.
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
        raw.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
        raw.cmd_set_blend_constants(cmd, &[1.0, 1.0, 1.0, 1.0]);
        if caps.depth_bounds {
            raw.cmd_set_depth_bounds(cmd, 0.0, 1.0);
        }
        if caps.extended_dynamic_state {
            raw.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
        }
        if caps.extended_dynamic_state2 {
            raw.cmd_set_primitive_restart_enable(cmd, false);
        }
    }
}

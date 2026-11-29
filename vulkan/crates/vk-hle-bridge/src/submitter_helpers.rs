//! Helper types and initial dynamic-state emission for [`crate::LiveVulkanSubmitter`].

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::ResourceId;
use vk_replay::{ReplayImageBinding, ReplayImageView};
use vk_textures::{GpuTexture, GpuTextureCreateInfo, SurfaceDimension};

use crate::error::BridgeError;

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

//! 1-2 plane HDR10/SDR composer (`PresentComposer`), aspect-ratio scaling, linear-light
//! alpha blending, transfer-function selection, and headless offscreen readback helpers.

mod blit;
mod params;

pub use blit::{ReadbackBuffer, record_blit_present_target};
pub use params::{
    COMPOSE_FLAG_GAMMA22_INPUT, COMPOSE_FLAG_HDR10_INPUT, COMPOSE_FLAG_LINEAR_INPUT,
    COMPOSE_FLAG_OPAQUE, COMPOSE_FLAG_POINT, COMPOSE_FLAG_SRGB_VIEW, COMPOSE_FLAG_STRAIGHT_ALPHA,
    ComposeParams, ComposePushConstants, FPS_OVERLAY_ENABLE_BIT, PlaneDesc, ScalingMode, TexelRect,
    TransferFunction, build_compose_push_constants, compute_dest_rect, effective_output_transfer,
    encode_fps_overlay, is_srgb_format, nits_to_pq_f32, srgb_decode_f32, srgb_encode_f32,
};

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;

use crate::compose_spv::COMPOSE_SHADER_SPV;
use crate::error::{PresentError, VkResultExt};
use crate::mailbox::COMPOSE_SLOT_COUNT;
use crate::surface::SurfaceExtent;

pub struct PresentComposer {
    device: Arc<VulkanDevice>,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_sets: [vk::DescriptorSet; COMPOSE_SLOT_COUNT],
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl PresentComposer {
    /// Creates the compute pipeline, pipeline layout, descriptor set layout, and
    /// [`COMPOSE_SLOT_COUNT`] per-slot descriptor sets.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, PresentError> {
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `device` is valid and `bindings` lives across the call.
        let set_layout = unsafe {
            device
                .raw()
                .create_descriptor_set_layout(&set_layout_ci, None)
                .vk_ctx("vkCreateDescriptorSetLayout(PresentComposer)")?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count((2 * COMPOSE_SLOT_COUNT) as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(COMPOSE_SLOT_COUNT as u32),
        ];
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(COMPOSE_SLOT_COUNT as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: `device` is valid and `pool_sizes` matches `max_sets`.
        let descriptor_pool = match unsafe { device.raw().create_descriptor_pool(&pool_ci, None) } {
            Ok(p) => p,
            Err(res) => {
                // SAFETY: Clean up `set_layout` on failure.
                unsafe { device.raw().destroy_descriptor_set_layout(set_layout, None) };
                return Err(PresentError::vk(
                    "vkCreateDescriptorPool(PresentComposer)",
                    res,
                ));
            }
        };

        let set_layouts = [set_layout; COMPOSE_SLOT_COUNT];
        let alloc_ci = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);
        // SAFETY: `descriptor_pool` has capacity for `COMPOSE_SLOT_COUNT` sets.
        let sets_vec = match unsafe { device.raw().allocate_descriptor_sets(&alloc_ci) } {
            Ok(v) => v,
            Err(res) => {
                // SAFETY: Clean up pool and layout on failure.
                unsafe {
                    device.raw().destroy_descriptor_pool(descriptor_pool, None);
                    device.raw().destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(PresentError::vk(
                    "vkAllocateDescriptorSets(PresentComposer)",
                    res,
                ));
            }
        };
        let descriptor_sets = [sets_vec[0], sets_vec[1], sets_vec[2]];

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<ComposePushConstants>() as u32)];
        let one_layout = [set_layout];
        let pipe_layout_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&one_layout)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `set_layout` is live and `push_ranges` <= 128 B minimum Vulkan limit.
        let pipeline_layout =
            match unsafe { device.raw().create_pipeline_layout(&pipe_layout_ci, None) } {
                Ok(pl) => pl,
                Err(res) => {
                    // SAFETY: Clean up pool and set layout on failure.
                    unsafe {
                        device.raw().destroy_descriptor_pool(descriptor_pool, None);
                        device.raw().destroy_descriptor_set_layout(set_layout, None);
                    }
                    return Err(PresentError::vk(
                        "vkCreatePipelineLayout(PresentComposer)",
                        res,
                    ));
                }
            };

        let mod_ci = vk::ShaderModuleCreateInfo::default().code(COMPOSE_SHADER_SPV);
        // SAFETY: `COMPOSE_SHADER_SPV` is a valid Vulkan 1.3 SPIR-V compute module.
        let shader_module = match unsafe { device.raw().create_shader_module(&mod_ci, None) } {
            Ok(m) => m,
            Err(res) => {
                // SAFETY: Clean up pipeline layout, pool, and set layout on failure.
                unsafe {
                    device.raw().destroy_pipeline_layout(pipeline_layout, None);
                    device.raw().destroy_descriptor_pool(descriptor_pool, None);
                    device.raw().destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(PresentError::vk(
                    "vkCreateShaderModule(PresentComposer)",
                    res,
                ));
            }
        };

        let stage_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let comp_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_ci)
            .layout(pipeline_layout)];
        // SAFETY: `shader_module` and `pipeline_layout` match descriptor bindings & push constants.
        let pipeline_res = unsafe {
            device
                .raw()
                .create_compute_pipelines(vk::PipelineCache::null(), &comp_ci, None)
        };
        // SAFETY: Shader module is no longer needed after `create_compute_pipelines`.
        unsafe { device.raw().destroy_shader_module(shader_module, None) };

        let pipeline = match pipeline_res {
            Ok(pipes) => pipes[0],
            Err((_, res)) => {
                // SAFETY: Clean up pipeline layout, pool, and set layout on failure.
                unsafe {
                    device.raw().destroy_pipeline_layout(pipeline_layout, None);
                    device.raw().destroy_descriptor_pool(descriptor_pool, None);
                    device.raw().destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(PresentError::vk(
                    "vkCreateComputePipelines(PresentComposer)",
                    res,
                ));
            }
        };

        Ok(Self {
            device,
            set_layout,
            descriptor_pool,
            descriptor_sets,
            pipeline_layout,
            pipeline,
        })
    }

    /// Records the 1-2 plane HDR10/SDR compose pass into `cmd`, writing into `target_image`
    /// (`RGBA16F`) and leaving `target_image` in `VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL`.
    ///
    /// `slot_index` selects one of the 3 per-mailbox-slot descriptor sets; callers must ensure
    /// any previous GPU work using `slot_index` has retired before calling this method.
    ///
    /// # Safety
    /// - `cmd` must be in the recording state on a compute-capable queue family of `self.device`.
    /// - All image and image-view handles in `params` and `target_image`/`target_view` must be
    ///   live handles owned by `self.device` and remain alive until the submitted batch retires.
    /// - `slot_index` must refer to a GPU-retired mailbox slot (`0..COMPOSE_SLOT_COUNT`).
    pub unsafe fn record_compose(
        &self,
        cmd: vk::CommandBuffer,
        slot_index: usize,
        target_image: vk::Image,
        target_view: vk::ImageView,
        target_extent: SurfaceExtent,
        params: &ComposeParams,
    ) -> Result<(), PresentError> {
        if slot_index >= COMPOSE_SLOT_COUNT {
            return Err(PresentError::InvalidArgument(format!(
                "compose slot_index {slot_index} out of bounds (max {})",
                COMPOSE_SLOT_COUNT - 1
            )));
        }
        let push = build_compose_push_constants(params, target_extent)?;
        let set = self.descriptor_sets[slot_index];

        let plane0_read_layout = match params.plane0.layout {
            vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
            _ => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let plane1_desc = params.plane1.unwrap_or(params.plane0);
        let plane1_read_layout = match plane1_desc.layout {
            vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
            _ => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };

        let img_infos = [
            vk::DescriptorImageInfo::default()
                .image_view(params.plane0.view)
                .image_layout(plane0_read_layout),
            vk::DescriptorImageInfo::default()
                .image_view(plane1_desc.view)
                .image_layout(plane1_read_layout),
            vk::DescriptorImageInfo::default()
                .image_view(target_view)
                .image_layout(vk::ImageLayout::GENERAL),
        ];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_infos[0..1]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&img_infos[1..2]),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&img_infos[2..3]),
        ];
        // SAFETY: `set` belongs to a GPU-retired slot; all image views are valid per caller contract.
        unsafe { self.device.raw().update_descriptor_sets(&writes, &[]) };

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let mut pre_barriers = smallvec::SmallVec::<[vk::ImageMemoryBarrier2<'_>; 3]>::new();
        if params.plane0.layout != plane0_read_layout {
            pre_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(params.plane0.layout)
                    .new_layout(plane0_read_layout)
                    .image(params.plane0.image)
                    .subresource_range(color_range),
            );
        }
        if let Some(p1) = params.plane1
            && p1.image != params.plane0.image
            && p1.layout != plane1_read_layout
        {
            pre_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(p1.layout)
                    .new_layout(plane1_read_layout)
                    .image(p1.image)
                    .subresource_range(color_range),
            );
        }
        pre_barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::BLIT
                        | vk::PipelineStageFlags2::COPY,
                )
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(target_image)
                .subresource_range(color_range),
        );

        let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
        // SAFETY: `cmd` is recording; barriers synchronize target & any input layout transitions.
        unsafe { self.device.raw().cmd_pipeline_barrier2(cmd, &pre_dep) };

        // SAFETY: `push` is a `#[repr(C)]` plain-old-data struct of 112 bytes with no padding UB.
        let push_bytes = unsafe {
            std::slice::from_raw_parts(
                (&push as *const ComposePushConstants).cast::<u8>(),
                std::mem::size_of::<ComposePushConstants>(),
            )
        };

        let groups_x = target_extent.width.div_ceil(8);
        let groups_y = target_extent.height.div_ceil(8);
        // SAFETY: Pipeline, descriptor set, and push constants match `COMPOSE_SHADER_SPV`.
        unsafe {
            self.device
                .raw()
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.raw().cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            self.device.raw().cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            self.device.raw().cmd_dispatch(cmd, groups_x, groups_y, 1);
        }

        let post_barriers = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::BLIT
                    | vk::PipelineStageFlags2::COPY
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(target_image)
            .subresource_range(color_range)];
        let post_dep = vk::DependencyInfo::default().image_memory_barriers(&post_barriers);
        // SAFETY: Transitions composed `RGBA16F` target for downstream blit/copy on `PresentWorker`.
        unsafe { self.device.raw().cmd_pipeline_barrier2(cmd, &post_dep) };

        Ok(())
    }
}

impl Drop for PresentComposer {
    fn drop(&mut self) {
        // SAFETY: Caller ensures GPU work referencing `PresentComposer` has retired before drop.
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                self.device.raw().destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .raw()
                    .destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                self.device
                    .raw()
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .raw()
                    .destroy_descriptor_set_layout(self.set_layout, None);
            }
        }
    }
}

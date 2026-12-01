//! RTV/DSV/UAV clears and live Xbox GPU queries.

mod queries;

pub use queries::{
    OwnedQueryPool, PIPELINE_STATISTICS_COUNTER_COUNT, PIPELINE_STATISTICS_STRUCT_BYTES,
};

use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{
    ClearDepthStencilDesc, ClearRenderTargetDesc, ClearUavFloatDesc, ClearUavUintDesc, GpuVa,
    QueryHeapId, ScissorRect,
};

use crate::error::ReplayError;
use crate::gpu_alloc::{InternalComputePipeline, as_bytes};
use crate::rendering::RenderingScope;
use crate::resources::{LayoutAccess, ReplayResourceTable};
use crate::scratch::EmitScratch;
use crate::shaders::{BINARY_OCCLUSION_SPIRV, STATISTICS_SUM_SPIRV, UAV_CLEAR_SPIRV};

#[derive(Clone, Copy)]
#[repr(C)]
struct UavClearPush {
    dst: u64,
    dword_count: u32,
    components: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
}


#[derive(Clone, Copy)]
#[repr(C)]
struct StatisticsSumPushLayout { _a: u64, _b: u64, _c: u32, _d: u32 }
#[derive(Clone, Copy)]
#[repr(C)]
struct BinaryOcclusionPushLayout { _a: u64, _b: u64, _c: u32, _d: u32 }

#[derive(Default)]
pub(super) struct QuerySlotTracking {
    /// Query slots written since last reset; must be reset outside dynamic rendering before reuse.
    pub(super) dirty: FxHashSet<(QueryHeapId, u32)>,
    /// Query slots initialized on GPU when `hostQueryReset` is unavailable.
    pub(super) initialized: FxHashSet<(QueryHeapId, u32)>,
}

/// Engine handling RTV/DSV clears (in-scope `vkCmdClearAttachments` & outside-scope image clears),
/// UAV pattern clears (`ClearUavUint`/`ClearUavFloat`), and Xbox GPU query resolution.
pub struct ClearQueryEngine {
    pub(super) device: Arc<VulkanDevice>,
    uav_clear_pipeline: InternalComputePipeline,
    pub(super) stats_sum_pipeline: InternalComputePipeline,
    pub(super) binary_occ_pipeline: InternalComputePipeline,
    max_workgroup_count_x: u32,
    pub(super) query_tracking: Mutex<QuerySlotTracking>,
}

impl ClearQueryEngine {
    /// Initializes the UAV clear, pipeline-statistics sum, and binary-occlusion compute helpers.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let uav_clear_pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            UAV_CLEAR_SPIRV,
            std::mem::size_of::<UavClearPush>() as u32,
        )?;
        let stats_sum_pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            STATISTICS_SUM_SPIRV,
            std::mem::size_of::<StatisticsSumPushLayout>() as u32,
        )?;
        let binary_occ_pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            BINARY_OCCLUSION_SPIRV,
            std::mem::size_of::<BinaryOcclusionPushLayout>() as u32,
        )?;
        let max_workgroup_count_x = crate::gpu_alloc::query_max_compute_workgroup_count(&device)[0];
        Ok(Self {
            device,
            uav_clear_pipeline,
            stats_sum_pipeline,
            binary_occ_pipeline,
            max_workgroup_count_x,
            query_tracking: Mutex::new(QuerySlotTracking::default()),
        })
    }

    /// Records `ClearRenderTarget` (`vkCmdClearAttachments` inside dynamic rendering for sub-rect
    /// clears, active-scope clears, or predicated clears; `vkCmdClearColorImage` outside rendering
    /// for whole-target unpredicated clears).
    ///
    /// # Safety
    /// `cmd` must be recording.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_clear_rtv(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        rendering: &mut RenderingScope,
        scratch: &mut EmitScratch,
        desc: &ClearRenderTargetDesc,
        rects: &[ScissorRect],
        predication_active: bool,
    ) -> Result<(), ReplayError> {
        let raw = self.device.raw();
        let bound_idx = rendering.rtvs().iter().position(|r| *r == desc.rtv);

        // Fast path 1: whole-target unpredicated clear before first rendering open folds into LOAD_OP_CLEAR.
        if rects.is_empty() && !predication_active && rendering.try_fold_color_clear(desc.rtv, desc.rgba) {
            return Ok(());
        }

        // Path 2: Inside dynamic rendering (`vkCmdClearAttachments`) when target is bound AND
        // either sub-rects are given, rendering is already active, or predication is active
        // (since `vkCmdClearAttachments` respects `VK_EXT_conditional_rendering` while
        // `vkCmdClearColorImage` does not!).
        if let Some(color_idx) = bound_idx
            && (!rects.is_empty() || rendering.is_active() || predication_active)
        {
            // SAFETY: Caller guarantees `cmd` is recording.
            unsafe { rendering.ensure_active(&self.device, cmd, resources, layouts, scratch)? };
            scratch.clear_attachments.clear();
            scratch.clear_attachments.push(
                vk::ClearAttachment::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .color_attachment(color_idx as u32)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: desc.rgba },
                    }),
            );
            fill_clear_rects(scratch, rects, rendering.render_area(), rendering.layer_count());
            if !scratch.clear_rects.is_empty() {
                // SAFETY: `cmd` is inside dynamic rendering and `color_idx` is a valid bound RTV.
                unsafe {
                    raw.cmd_clear_attachments(cmd, &scratch.clear_attachments, &scratch.clear_rects);
                }
            }
            return Ok(());
        }

        // Path 3: Unbound target with sub-rects or active predication -> temporary single-attachment
        // dynamic rendering scope + `vkCmdClearAttachments` (respects predication!).
        if !rects.is_empty() || predication_active {
            // SAFETY: Caller guarantees `cmd` is recording.
            unsafe {
                rendering.flush_pending_clears(&self.device, cmd, resources, layouts, scratch)?;
                rendering.suspend(&self.device, cmd, resources);
            }
            let view = resources
                .resolve_attachment_view(
                    desc.rtv.resource,
                    desc.rtv.dxgi_format,
                    desc.rtv.mip_slice,
                    desc.rtv.first_array_slice,
                    desc.rtv.array_size,
                )
                .ok_or(ReplayError::MissingResource(desc.rtv.resource))?;
            let img_meta = resources.image(view.resource);
            let is_volume = img_meta.is_some_and(|img| img.is_volume);
            let (bar_base_layer, bar_layer_count) = if is_volume {
                (0, 1)
            } else {
                (view.base_array_layer, view.layer_count.max(1))
            };
            let att_layout = if img_meta.is_some_and(|img| img.simultaneous_access) {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            // SAFETY: Outside dynamic rendering.
            unsafe {
                transition_single_view(
                    raw,
                    cmd,
                    layouts,
                    scratch,
                    view.resource,
                    view.image,
                    view.mip_level,
                    bar_base_layer,
                    bar_layer_count,
                    view.aspects,
                    att_layout,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
            }
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: view.extent,
            };
            let att = [vk::RenderingAttachmentInfo::default()
                .image_view(view.view)
                .image_layout(att_layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            let ri = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(view.layer_count.max(1))
                .color_attachments(&att);
            scratch.clear_attachments.clear();
            scratch.clear_attachments.push(
                vk::ClearAttachment::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .color_attachment(0)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: desc.rgba },
                    }),
            );
            fill_clear_rects(scratch, rects, area, view.layer_count.max(1));
            // SAFETY: Valid single-attachment temporary dynamic rendering scope.
            unsafe {
                raw.cmd_begin_rendering(cmd, &ri);
                if !scratch.clear_rects.is_empty() {
                    raw.cmd_clear_attachments(cmd, &scratch.clear_attachments, &scratch.clear_rects);
                }
                raw.cmd_end_rendering(cmd);
            }
            return Ok(());
        }

        // Path 4: Whole-target unpredicated clear outside dynamic rendering (`vkCmdClearColorImage`).
        // SAFETY: Caller guarantees `cmd` is recording.
        unsafe {
            rendering.flush_pending_clears(&self.device, cmd, resources, layouts, scratch)?;
            rendering.suspend(&self.device, cmd, resources);
        }
        let img = resources
            .image(desc.rtv.resource)
            .ok_or(ReplayError::MissingResource(desc.rtv.resource))?;
        let (base_layer, layers) = if img.is_volume {
            (0, 1)
        } else {
            let l = desc
                .rtv
                .array_size
                .max(1)
                .min(img.array_layers.max(1).saturating_sub(desc.rtv.first_array_slice));
            (desc.rtv.first_array_slice, l)
        };
        if layers == 0 {
            return Ok(());
        }
        let clear_layout = if img.simultaneous_access {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        // SAFETY: Outside dynamic rendering.
        unsafe {
            transition_single_view(
                raw,
                cmd,
                layouts,
                scratch,
                desc.rtv.resource,
                img.image,
                desc.rtv.mip_slice,
                base_layer,
                layers,
                vk::ImageAspectFlags::COLOR,
                clear_layout,
                vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let range = [vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(desc.rtv.mip_slice)
                .level_count(1)
                .base_array_layer(base_layer)
                .layer_count(layers)];
            let val = vk::ClearColorValue { float32: desc.rgba };
            raw.cmd_clear_color_image(cmd, img.image, clear_layout, &val, &range);
        }
        Ok(())
    }

    /// Records `ClearDepthStencil` (sub-rect/predicated via `vkCmdClearAttachments`, or
    /// whole-target unpredicated via `LOAD_OP_CLEAR` / `vkCmdClearDepthStencilImage`).
    ///
    /// # Safety
    /// `cmd` must be recording.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_clear_dsv(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        rendering: &mut RenderingScope,
        scratch: &mut EmitScratch,
        desc: &ClearDepthStencilDesc,
        rects: &[ScissorRect],
        predication_active: bool,
    ) -> Result<(), ReplayError> {
        let mut aspects = vk::ImageAspectFlags::empty();
        if desc.flags.clear_depth {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if desc.flags.clear_stencil {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        if aspects.is_empty() {
            return Ok(());
        }

        if rects.is_empty()
            && !predication_active
            && rendering.try_fold_depth_stencil_clear(
                desc.dsv,
                desc.flags.clear_depth,
                desc.flags.clear_stencil,
                desc.depth,
                desc.stencil,
            )
        {
            return Ok(());
        }

        let raw = self.device.raw();
        let clear_val = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: desc.depth,
                stencil: u32::from(desc.stencil),
            },
        };

        // Path 2: Bound DSV inside dynamic rendering.
        if rendering.dsv() == Some(desc.dsv)
            && (!rects.is_empty() || rendering.is_active() || predication_active)
        {
            // SAFETY: Caller guarantees `cmd` is recording.
            unsafe { rendering.ensure_active(&self.device, cmd, resources, layouts, scratch)? };
            let eff_aspects = resources
                .image(desc.dsv.resource)
                .map(|img| aspects & img.aspects)
                .unwrap_or(aspects);
            if eff_aspects.is_empty() {
                return Ok(());
            }
            scratch.clear_attachments.clear();
            scratch.clear_attachments.push(
                vk::ClearAttachment::default()
                    .aspect_mask(eff_aspects)
                    .clear_value(clear_val),
            );
            fill_clear_rects(scratch, rects, rendering.render_area(), rendering.layer_count());
            if !scratch.clear_rects.is_empty() {
                // SAFETY: `cmd` is inside dynamic rendering with bound DSV.
                unsafe {
                    raw.cmd_clear_attachments(cmd, &scratch.clear_attachments, &scratch.clear_rects);
                }
            }
            return Ok(());
        }

        // Path 3: Unbound DSV with sub-rects or active predication -> temporary single-attachment
        // dynamic rendering scope + `vkCmdClearAttachments` (honors sub-rects AND predication!).
        if !rects.is_empty() || predication_active {
            // SAFETY: Caller guarantees `cmd` is recording.
            unsafe {
                rendering.flush_pending_clears(&self.device, cmd, resources, layouts, scratch)?;
                rendering.suspend(&self.device, cmd, resources);
            }
            let view = resources
                .resolve_attachment_view(
                    desc.dsv.resource,
                    desc.dsv.dxgi_format,
                    desc.dsv.mip_slice,
                    desc.dsv.first_array_slice,
                    desc.dsv.array_size,
                )
                .ok_or(ReplayError::MissingResource(desc.dsv.resource))?;
            let eff_aspects = aspects & view.aspects;
            if eff_aspects.is_empty() {
                return Ok(());
            }
            let att_layout = if resources
                .image(view.resource)
                .is_some_and(|img| img.simultaneous_access)
            {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            // SAFETY: Outside dynamic rendering.
            unsafe {
                transition_single_view(
                    raw,
                    cmd,
                    layouts,
                    scratch,
                    view.resource,
                    view.image,
                    view.mip_level,
                    view.base_array_layer,
                    view.layer_count.max(1),
                    view.aspects,
                    att_layout,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                );
            }
            let area = vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: view.extent,
            };
            let ds_att = vk::RenderingAttachmentInfo::default()
                .image_view(view.view)
                .image_layout(att_layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let mut ri = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(view.layer_count.max(1));
            if view.aspects.contains(vk::ImageAspectFlags::DEPTH) {
                ri = ri.depth_attachment(&ds_att);
            }
            if view.aspects.contains(vk::ImageAspectFlags::STENCIL) {
                ri = ri.stencil_attachment(&ds_att);
            }
            scratch.clear_attachments.clear();
            scratch.clear_attachments.push(
                vk::ClearAttachment::default()
                    .aspect_mask(eff_aspects)
                    .clear_value(clear_val),
            );
            fill_clear_rects(scratch, rects, area, view.layer_count.max(1));
            // SAFETY: Valid single-attachment temporary dynamic rendering scope.
            unsafe {
                raw.cmd_begin_rendering(cmd, &ri);
                if !scratch.clear_rects.is_empty() {
                    raw.cmd_clear_attachments(cmd, &scratch.clear_attachments, &scratch.clear_rects);
                }
                raw.cmd_end_rendering(cmd);
            }
            return Ok(());
        }

        // Path 4: Whole-target unpredicated clear outside dynamic rendering (`vkCmdClearDepthStencilImage`).
        // SAFETY: Caller guarantees `cmd` is recording.
        unsafe {
            rendering.flush_pending_clears(&self.device, cmd, resources, layouts, scratch)?;
            rendering.suspend(&self.device, cmd, resources);
        }
        let img = resources
            .image(desc.dsv.resource)
            .ok_or(ReplayError::MissingResource(desc.dsv.resource))?;
        let layers = desc
            .dsv
            .array_size
            .max(1)
            .min(img.array_layers.max(1).saturating_sub(desc.dsv.first_array_slice));
        if layers == 0 {
            return Ok(());
        }
        let clear_layout = if img.simultaneous_access {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        let eff_aspects = aspects & img.aspects;
        if eff_aspects.is_empty() {
            return Ok(());
        }
        // SAFETY: Outside dynamic rendering.
        unsafe {
            transition_single_view(
                raw,
                cmd,
                layouts,
                scratch,
                desc.dsv.resource,
                img.image,
                desc.dsv.mip_slice,
                desc.dsv.first_array_slice,
                layers,
                eff_aspects,
                clear_layout,
                vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let range = [vk::ImageSubresourceRange::default()
                .aspect_mask(eff_aspects)
                .base_mip_level(desc.dsv.mip_slice)
                .level_count(1)
                .base_array_layer(desc.dsv.first_array_slice)
                .layer_count(layers)];
            raw.cmd_clear_depth_stencil_image(
                cmd,
                img.image,
                clear_layout,
                &clear_val.depth_stencil,
                &range,
            );
        }
        Ok(())
    }

    /// Records `ClearUavUint` via `uav_clear.comp` (respects active conditional rendering!).
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering.
    pub unsafe fn record_clear_uav_uint(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        desc: &ClearUavUintDesc,
    ) -> Result<bool, ReplayError> {
        // SAFETY: Caller guarantees `cmd` is outside dynamic rendering.
        unsafe {
            self.record_clear_uav_words(cmd, resources, desc.resource, desc.gpu_descriptor_va, desc.values)
        }
    }

    /// Records `ClearUavFloat` via `uav_clear.comp` (respects active conditional rendering!).
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering.
    pub unsafe fn record_clear_uav_float(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        desc: &ClearUavFloatDesc,
    ) -> Result<bool, ReplayError> {
        let words = [
            desc.values[0].to_bits(),
            desc.values[1].to_bits(),
            desc.values[2].to_bits(),
            desc.values[3].to_bits(),
        ];
        // SAFETY: Caller guarantees `cmd` is outside dynamic rendering.
        unsafe {
            self.record_clear_uav_words(cmd, resources, desc.resource, desc.gpu_descriptor_va, words)
        }
    }

    unsafe fn record_clear_uav_words(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        resource: vk_cmd_ir::ResourceId,
        va: GpuVa,
        values: [u32; 4],
    ) -> Result<bool, ReplayError> {
        let (bda, byte_len) = if let Some(b) = resources.buffer(resource) {
            (b.device_address, b.size)
        } else if let Some((_, _, bda, avail)) = resources.resolve_va(va) {
            (bda, avail)
        } else {
            return Ok(false);
        };
        let total_dwords = byte_len / 4;
        if total_dwords == 0 {
            return Ok(false);
        }
        let raw = self.device.raw();
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE)];
        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);

        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);

        // Chunk dispatches so `groups <= maxComputeWorkGroupCount[0]`.
        let max_chunk_dwords = (u64::from(self.max_workgroup_count_x) * 64)
            .min(u64::from(u32::MAX))
            .max(64);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
            let mut done = 0u64;
            while done < total_dwords {
                let chunk = (total_dwords - done).min(max_chunk_dwords) as u32;
                let rot = (done % 4) as usize;
                let push = UavClearPush {
                    dst: bda.saturating_add(done.saturating_mul(4)),
                    dword_count: chunk,
                    components: 4,
                    v0: values[rot],
                    v1: values[(rot + 1) & 3],
                    v2: values[(rot + 2) & 3],
                    v3: values[(rot + 3) & 3],
                };
                let groups = chunk.div_ceil(64);
                self.uav_clear_pipeline
                    .dispatch(cmd, as_bytes(&push), groups, 1, 1);
                done += u64::from(chunk);
            }
            raw.cmd_pipeline_barrier2(cmd, &post_dep);
        }
        Ok(true)
    }

}

fn fill_clear_rects(
    scratch: &mut EmitScratch,
    rects: &[ScissorRect],
    render_area: vk::Rect2D,
    layer_count: u32,
) {
    scratch.clear_rects.clear();
    if rects.is_empty() {
        scratch.clear_rects.push(vk::ClearRect {
            rect: render_area,
            base_array_layer: 0,
            layer_count: layer_count.max(1),
        });
        return;
    }
    let max_x = render_area.offset.x + render_area.extent.width as i32;
    let max_y = render_area.offset.y + render_area.extent.height as i32;
    for r in rects {
        let x0 = r.left.max(render_area.offset.x);
        let y0 = r.top.max(render_area.offset.y);
        let x1 = r.right.min(max_x);
        let y1 = r.bottom.min(max_y);
        if x1 > x0 && y1 > y0 {
            scratch.clear_rects.push(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                },
                base_array_layer: 0,
                layer_count: layer_count.max(1),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn transition_single_view(
    raw: &ash::Device,
    cmd: vk::CommandBuffer,
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    resource: vk_cmd_ir::ResourceId,
    image: vk::Image,
    mip: u32,
    base_layer: u32,
    layer_count: u32,
    aspects: vk::ImageAspectFlags,
    new_layout: vk::ImageLayout,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    scratch.clear_barriers();
    let split_ds = layouts.separate_depth_stencil()
        && aspects.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        && !layouts.depth_stencil_planes_match(resource, mip, base_layer);
    if split_ds {
        for aspect in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
            let old_layout = layouts.get(resource, mip, base_layer, aspect);
            scratch.image_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .image(image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(aspect)
                            .base_mip_level(mip)
                            .level_count(1)
                            .base_array_layer(base_layer)
                            .layer_count(layer_count),
                    ),
            );
            layouts.set_range(resource, mip, 1, base_layer, layer_count, aspect, new_layout);
        }
    } else {
        let old_layout = layouts.get(resource, mip, base_layer, aspects);
        // Always emit a barrier even when `old_layout == new_layout` so prior writes are ordered
        // before the clear (e.g. consecutive clears or draw -> clear on `GENERAL` images).
        scratch.image_barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(new_layout)
                .image(image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects)
                        .base_mip_level(mip)
                        .level_count(1)
                        .base_array_layer(base_layer)
                        .layer_count(layer_count),
                ),
        );
        layouts.set_range(resource, mip, 1, base_layer, layer_count, aspects, new_layout);
    }
    let dep = vk::DependencyInfo::default().image_memory_barriers(&scratch.image_barriers);
    // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
}

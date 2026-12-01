//! Synchronization barriers (`vkCmdPipelineBarrier2`), Round 9 Console `GlobalPipelineSync`
//! (slots `131`/`132`), and in-stream Xbox `WriteValue32/64`.

mod mapping;
mod write_value;

pub use write_value::{RecordedWriteValue, WriteValueEngine};

use ash::vk;
use vk_backend::{QueueRole, VulkanDevice};
use vk_cmd_ir::{BarrierLayout, PipelineSyncFlags, ResourceBarrier};

use crate::resources::{LayoutAccess, ReplayImageBinding, ReplayResourceTable};
use crate::scratch::EmitScratch;
use mapping::{
    SyncStageFeatures, legacy_buffer_state_to_sync2, legacy_state_to_sync2, map_barrier_access,
    map_barrier_layout, map_barrier_sync, sanitize_stage_and_access_for_queue,
};

const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = u32::MAX;

/// Emits Round 9 Console `GlobalPipelineSync` (slots `131`/`132`, older `129`/`130`):
/// full global `sync2` memory barrier (`ALL_COMMANDS`, `MEMORY_WRITE -> MEMORY_READ | MEMORY_WRITE`).
///
/// Returns `true` if `indirect_args_synced` should be marked active.
///
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance.
pub unsafe fn emit_global_pipeline_sync(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    flags: PipelineSyncFlags,
) -> bool {
    let mem = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    let dep = vk::DependencyInfo::default().memory_barriers(&mem);
    // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
    unsafe { device.raw().cmd_pipeline_barrier2(cmd, &dep) };
    flags.sync_indirect_args || flags.raw_mask != 0
}

/// Lowers legacy D3D12 and Enhanced barriers to `vkCmdPipelineBarrier2` using 0-alloc
/// [`EmitScratch`] and updates [`ReplayResourceTable::layouts`].
///
/// Sanitizes all stage/access masks to the queue family capabilities of `queue_role`
/// (`VUID-vkCmdPipelineBarrier2-{src,dst}StageMask-09673/09674`) and translates D3D12
/// Enhanced discard barriers (`layout_after == BarrierLayout::Undefined`) without emitting
/// illegal `VK_IMAGE_LAYOUT_UNDEFINED` `newLayout` transitions (`VUID-01198`).
///
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance on `queue_role`'s family.
#[allow(clippy::too_many_arguments)]
pub unsafe fn emit_resource_barriers(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    queue_role: QueueRole,
    resources: &ReplayResourceTable,
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    barriers: &[ResourceBarrier],
) {
    if barriers.is_empty() {
        return;
    }
    scratch.clear_barriers();
    let cond = device.caps().conditional_rendering;
    let stage_feats = SyncStageFeatures {
        cond_rendering: cond,
        geometry_shader: device.caps().geometry_shader,
        // `vk-backend` does not enable `VkPhysicalDeviceFeatures::tessellationShader`; gate
        // tessellation stage bits to satisfy VUID-Vk*MemoryBarrier2-{src,dst}StageMask-03930.
        tessellation_shader: false,
    };

    for &barrier in barriers {
        match barrier {
            ResourceBarrier::Transition {
                resource,
                subresource,
                before,
                after,
            } => {
                if let Some(img) = resources.image(resource) {
                    let (raw_src_st, raw_src_ac, _) = legacy_state_to_sync2(before, img, cond);
                    let (raw_dst_st, raw_dst_ac, new_layout) =
                        legacy_state_to_sync2(after, img, cond);
                    let (src_stage, src_access) =
                        sanitize_stage_and_access_for_queue(raw_src_st, raw_src_ac, queue_role);
                    let (dst_stage, dst_access) =
                        sanitize_stage_and_access_for_queue(raw_dst_st, raw_dst_ac, queue_role);

                    if subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                        let mips = img.mip_levels.max(1);
                        let layers = img.array_layers.max(1);
                        push_image_range_barriers(
                            layouts,
                            scratch,
                            queue_role,
                            resource,
                            img,
                            0,
                            mips,
                            0,
                            layers,
                            false,
                            src_stage,
                            src_access,
                            dst_stage,
                            dst_access,
                            new_layout,
                        );
                    } else {
                        let (mip, layer) = img.decompose_subresource(subresource);
                        if mip < img.mip_levels.max(1) && layer < img.array_layers.max(1) {
                            push_image_range_barriers(
                                layouts,
                                scratch,
                                queue_role,
                                resource,
                                img,
                                mip,
                                1,
                                layer,
                                1,
                                false,
                                src_stage,
                                src_access,
                                dst_stage,
                                dst_access,
                                new_layout,
                            );
                        }
                    }
                } else {
                    // Buffer or sparse BDA transition -> global `sync2` memory barrier.
                    let (raw_src_st, raw_src_ac) = legacy_buffer_state_to_sync2(before, cond);
                    let (raw_dst_st, raw_dst_ac) = legacy_buffer_state_to_sync2(after, cond);
                    let (src_stage, src_access) =
                        sanitize_stage_and_access_for_queue(raw_src_st, raw_src_ac, queue_role);
                    let (dst_stage, dst_access) =
                        sanitize_stage_and_access_for_queue(raw_dst_st, raw_dst_ac, queue_role);
                    scratch.memory_barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access),
                    );
                }
            }
            ResourceBarrier::Aliasing { .. } => {
                scratch.memory_barriers.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(
                            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        ),
                );
            }
            ResourceBarrier::Uav { .. } => {
                let (src_stage, src_access) = sanitize_stage_and_access_for_queue(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    queue_role,
                );
                let (dst_stage, dst_access) = sanitize_stage_and_access_for_queue(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    queue_role,
                );
                scratch.memory_barriers.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst_access),
                );
            }
            ResourceBarrier::EnhancedGlobal {
                sync_before,
                sync_after,
                access_before,
                access_after,
            } => {
                let raw_src_st = map_barrier_sync(sync_before, stage_feats);
                let raw_dst_st = map_barrier_sync(sync_after, stage_feats);
                let (src_stage, src_access) = sanitize_stage_and_access_for_queue(
                    raw_src_st,
                    map_barrier_access(access_before, raw_src_st),
                    queue_role,
                );
                let (dst_stage, dst_access) = sanitize_stage_and_access_for_queue(
                    raw_dst_st,
                    map_barrier_access(access_after, raw_dst_st),
                    queue_role,
                );
                scratch.memory_barriers.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst_access),
                );
            }
            ResourceBarrier::EnhancedBuffer {
                resource,
                offset,
                size,
                sync_before,
                sync_after,
                access_before,
                access_after,
            } => {
                let raw_src_st = map_barrier_sync(sync_before, stage_feats);
                let raw_dst_st = map_barrier_sync(sync_after, stage_feats);
                let (src_stage, src_access) = sanitize_stage_and_access_for_queue(
                    raw_src_st,
                    map_barrier_access(access_before, raw_src_st),
                    queue_role,
                );
                let (dst_stage, dst_access) = sanitize_stage_and_access_for_queue(
                    raw_dst_st,
                    map_barrier_access(access_after, raw_dst_st),
                    queue_role,
                );
                if let Some(buf) = resources.buffer(resource) {
                    let eff_size = if size == u64::MAX {
                        vk::WHOLE_SIZE
                    } else {
                        size
                    };
                    scratch.buffer_barriers.push(
                        vk::BufferMemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access)
                            .buffer(buf.buffer)
                            .offset(buf.offset + offset)
                            .size(eff_size),
                    );
                } else {
                    scratch.memory_barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access),
                    );
                }
            }
            ResourceBarrier::EnhancedTexture {
                resource,
                first_mip,
                mip_count,
                first_array_slice,
                array_size,
                sync_before,
                sync_after,
                access_before,
                access_after,
                layout_before,
                layout_after,
            } => {
                if let Some(img) = resources.image(resource) {
                    let max_mips = img.mip_levels.max(1);
                    let max_layers = img.array_layers.max(1);
                    if first_mip >= max_mips || first_array_slice >= max_layers {
                        continue;
                    }
                    let mips = mip_count.max(1).min(max_mips - first_mip);
                    let layers = array_size.max(1).min(max_layers - first_array_slice);
                    let raw_src_st = map_barrier_sync(sync_before, stage_feats);
                    let raw_dst_st = map_barrier_sync(sync_after, stage_feats);
                    let (src_stage, src_access) = sanitize_stage_and_access_for_queue(
                        raw_src_st,
                        map_barrier_access(access_before, raw_src_st),
                        queue_role,
                    );
                    let (dst_stage, dst_access) = sanitize_stage_and_access_for_queue(
                        raw_dst_st,
                        map_barrier_access(access_after, raw_dst_st),
                        queue_role,
                    );
                    let new_layout = map_barrier_layout(layout_after, img);
                    // D3D12 Enhanced Barriers permit `layout_after == UNDEFINED` (discard), whereas
                    // Vulkan forbids `newLayout == VK_IMAGE_LAYOUT_UNDEFINED` (`VUID-01198`).
                    // Record any execution/memory dependency as a `MemoryBarrier2` and reset the
                    // tracked subresource layout to `UNDEFINED` so the next use discards cleanly.
                    if layout_after == BarrierLayout::Undefined
                        || new_layout == vk::ImageLayout::UNDEFINED
                    {
                        if src_stage != vk::PipelineStageFlags2::NONE
                            || dst_stage != vk::PipelineStageFlags2::NONE
                        {
                            scratch.memory_barriers.push(
                                vk::MemoryBarrier2::default()
                                    .src_stage_mask(src_stage)
                                    .src_access_mask(src_access)
                                    .dst_stage_mask(dst_stage)
                                    .dst_access_mask(dst_access),
                            );
                        }
                        layouts.set_range(
                            resource,
                            first_mip,
                            mips,
                            first_array_slice,
                            layers,
                            img.aspects,
                            vk::ImageLayout::UNDEFINED,
                        );
                        continue;
                    }
                    let force_undefined = layout_before == BarrierLayout::Undefined;
                    push_image_range_barriers(
                        layouts,
                        scratch,
                        queue_role,
                        resource,
                        img,
                        first_mip,
                        mips,
                        first_array_slice,
                        layers,
                        force_undefined,
                        src_stage,
                        src_access,
                        dst_stage,
                        dst_access,
                        new_layout,
                    );
                }
            }
        }
    }

    if !scratch.memory_barriers.is_empty()
        || !scratch.buffer_barriers.is_empty()
        || !scratch.image_barriers.is_empty()
    {
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&scratch.memory_barriers)
            .buffer_memory_barriers(&scratch.buffer_barriers)
            .image_memory_barriers(&scratch.image_barriers);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { device.raw().cmd_pipeline_barrier2(cmd, &dep) };
    }
}

/// Pushes `vk::ImageMemoryBarrier2` entries for `[first_mip..first_mip+mips]` x
/// `[first_layer..first_layer+layers]`, handling non-uniform subresource layouts and separate
/// depth/stencil plane layouts (`VK_KHR_separate_depth_stencil_layouts`) cleanly.
#[allow(clippy::too_many_arguments)]
fn push_image_range_barriers(
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    queue_role: QueueRole,
    resource: vk_cmd_ir::ResourceId,
    img: ReplayImageBinding,
    first_mip: u32,
    mips: u32,
    first_layer: u32,
    layers: u32,
    force_undefined: bool,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    new_layout: vk::ImageLayout,
) {
    let separate_ds = layouts.separate_depth_stencil()
        && img
            .aspects
            .contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);

    if force_undefined {
        scratch.image_barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(new_layout)
                .image(img.image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(img.aspects)
                        .base_mip_level(first_mip)
                        .level_count(mips)
                        .base_array_layer(first_layer)
                        .layer_count(layers),
                ),
        );
        layouts.set_range(
            resource,
            first_mip,
            mips,
            first_layer,
            layers,
            img.aspects,
            new_layout,
        );
        return;
    }

    // Check whether all subresources (and both depth/stencil planes, if applicable) share one layout.
    let first = layouts.get(resource, first_mip, first_layer, img.aspects);
    let mut uniform = true;
    'check: for l in first_layer..first_layer.saturating_add(layers) {
        for m in first_mip..first_mip.saturating_add(mips) {
            if separate_ds && !layouts.depth_stencil_planes_match(resource, m, l) {
                uniform = false;
                break 'check;
            }
            if layouts.get(resource, m, l, img.aspects) != first {
                uniform = false;
                break 'check;
            }
        }
    }

    if uniform {
        if first != new_layout
            || src_access != vk::AccessFlags2::NONE
            || dst_access != vk::AccessFlags2::NONE
        {
            scratch.image_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(first)
                    .new_layout(new_layout)
                    .image(img.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(img.aspects)
                            .base_mip_level(first_mip)
                            .level_count(mips)
                            .base_array_layer(first_layer)
                            .layer_count(layers),
                    ),
            );
            layouts.set_range(
                resource,
                first_mip,
                mips,
                first_layer,
                layers,
                img.aspects,
                new_layout,
            );
        }
        return;
    }

    for l in first_layer..first_layer.saturating_add(layers) {
        for m in first_mip..first_mip.saturating_add(mips) {
            if separate_ds && !layouts.depth_stencil_planes_match(resource, m, l) {
                for aspect in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
                    let old = layouts.get(resource, m, l, aspect);
                    let (mut p_src_stage, mut p_src_access) = (src_stage, src_access);
                    if queue_role == QueueRole::Direct
                        && matches!(
                            old,
                            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                                | vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                                | vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                        )
                    {
                        p_src_stage |= vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
                        p_src_access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
                    }
                    scratch.image_barriers.push(
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(p_src_stage)
                            .src_access_mask(p_src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access)
                            .old_layout(old)
                            .new_layout(new_layout)
                            .image(img.image)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(aspect)
                                    .base_mip_level(m)
                                    .level_count(1)
                                    .base_array_layer(l)
                                    .layer_count(1),
                            ),
                    );
                    layouts.set(resource, m, l, aspect, new_layout);
                }
            } else {
                let old = layouts.get(resource, m, l, img.aspects);
                scratch.image_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(dst_access)
                        .old_layout(old)
                        .new_layout(new_layout)
                        .image(img.image)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(img.aspects)
                                .base_mip_level(m)
                                .level_count(1)
                                .base_array_layer(l)
                                .layer_count(1),
                        ),
                );
                layouts.set(resource, m, l, img.aspects, new_layout);
            }
        }
    }
}

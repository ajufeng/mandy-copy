//! Synchronization barriers (`vkCmdPipelineBarrier2`), Round 9 Console `GlobalPipelineSync`
//! (slots `131`/`132`), and in-stream Xbox `WriteValue32/64`.

mod write_value;

pub use write_value::{RecordedWriteValue, WriteValueEngine};

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, PipelineSyncFlags, ResourceBarrier, ResourceStates,
};

use crate::resources::{LayoutAccess, ReplayImageBinding, ReplayResourceTable};
use crate::scratch::EmitScratch;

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
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance.
pub unsafe fn emit_resource_barriers(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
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
                    let (src_stage, src_access, _) =
                        legacy_state_to_sync2(before, img, cond);
                    let (dst_stage, dst_access, new_layout) =
                        legacy_state_to_sync2(after, img, cond);

                    if subresource == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES {
                        let mips = img.mip_levels.max(1);
                        let layers = img.array_layers.max(1);
                        push_image_range_barriers(
                            layouts,
                            scratch,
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
                    let (src_stage, src_access) = legacy_buffer_state_to_sync2(before, cond);
                    let (dst_stage, dst_access) = legacy_buffer_state_to_sync2(after, cond);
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
                scratch.memory_barriers.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(
                            vk::PipelineStageFlags2::ALL_GRAPHICS
                                | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        )
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::ALL_GRAPHICS
                                | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        )
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                        ),
                );
            }
            ResourceBarrier::EnhancedGlobal {
                sync_before,
                sync_after,
                access_before,
                access_after,
            } => {
                let src_stage = map_barrier_sync(sync_before, stage_feats);
                let dst_stage = map_barrier_sync(sync_after, stage_feats);
                scratch.memory_barriers.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(map_barrier_access(access_before, src_stage))
                        .dst_stage_mask(dst_stage)
                        .dst_access_mask(map_barrier_access(access_after, dst_stage)),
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
                let src_stage = map_barrier_sync(sync_before, stage_feats);
                let dst_stage = map_barrier_sync(sync_after, stage_feats);
                let src_access = map_barrier_access(access_before, src_stage);
                let dst_access = map_barrier_access(access_after, dst_stage);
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
                    let src_stage = map_barrier_sync(sync_before, stage_feats);
                    let dst_stage = map_barrier_sync(sync_after, stage_feats);
                    let src_access = map_barrier_access(access_before, src_stage);
                    let dst_access = map_barrier_access(access_after, dst_stage);
                    let new_layout = map_barrier_layout(layout_after, img);
                    let force_undefined = layout_before == BarrierLayout::Undefined;
                    push_image_range_barriers(
                        layouts,
                        scratch,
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

fn legacy_buffer_state_to_sync2(
    state: ResourceStates,
    cond_rendering: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let s = state.0;
    if s == 0 {
        return (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
    }
    let mut stages = vk::PipelineStageFlags2::empty();
    let mut access = vk::AccessFlags2::empty();
    if (s & ResourceStates::VERTEX_AND_CONSTANT_BUFFER.0) != 0 {
        stages |= vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::UNIFORM_READ;
    }
    if (s & ResourceStates::INDEX_BUFFER.0) != 0 {
        stages |= vk::PipelineStageFlags2::INDEX_INPUT;
        access |= vk::AccessFlags2::INDEX_READ;
    }
    if (s & ResourceStates::UNORDERED_ACCESS.0) != 0 {
        stages |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE;
    }
    if (s & ResourceStates::NON_PIXEL_SHADER_RESOURCE.0) != 0 {
        stages |= vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (s & ResourceStates::PIXEL_SHADER_RESOURCE.0) != 0 {
        stages |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (s & ResourceStates::INDIRECT_ARGUMENT.0) != 0 {
        stages |= vk::PipelineStageFlags2::DRAW_INDIRECT;
        access |= vk::AccessFlags2::INDIRECT_COMMAND_READ;
        if cond_rendering {
            stages |= vk::PipelineStageFlags2::CONDITIONAL_RENDERING_EXT;
            access |= vk::AccessFlags2::CONDITIONAL_RENDERING_READ_EXT;
        }
    }
    if (s & ResourceStates::COPY_DEST.0) != 0 {
        stages |= vk::PipelineStageFlags2::ALL_TRANSFER;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (s & ResourceStates::COPY_SOURCE.0) != 0 {
        stages |= vk::PipelineStageFlags2::ALL_TRANSFER;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if stages.is_empty() {
        stages = vk::PipelineStageFlags2::ALL_COMMANDS;
        access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    }
    (stages, access)
}

fn legacy_state_to_sync2(
    state: ResourceStates,
    img: ReplayImageBinding,
    cond_rendering: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    let s = state.0;
    if img.simultaneous_access {
        let (st, ac) = legacy_buffer_state_to_sync2(state, cond_rendering);
        return (st, ac, vk::ImageLayout::GENERAL);
    }
    if s == ResourceStates::COMMON.0 {
        let layout = if img.presentable {
            vk::ImageLayout::PRESENT_SRC_KHR
        } else {
            vk::ImageLayout::GENERAL
        };
        return (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            layout,
        );
    }
    if s == ResourceStates::RENDER_TARGET.0 {
        return (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags2::CLEAR,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
    }
    if s == ResourceStates::DEPTH_WRITE.0 {
        return (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::CLEAR,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        );
    }
    if s == ResourceStates::DEPTH_READ.0 {
        return (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        );
    }
    if s == ResourceStates::COPY_DEST.0 {
        return (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
    }
    if s == ResourceStates::COPY_SOURCE.0 {
        return (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    }
    if s == ResourceStates::UNORDERED_ACCESS.0 {
        return (
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            vk::ImageLayout::GENERAL,
        );
    }
    let srv_bits = ResourceStates::PIXEL_SHADER_RESOURCE.0 | ResourceStates::NON_PIXEL_SHADER_RESOURCE.0;
    if (s & !srv_bits) == 0 {
        let mut stages = vk::PipelineStageFlags2::empty();
        if (s & ResourceStates::PIXEL_SHADER_RESOURCE.0) != 0 {
            stages |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        }
        if (s & ResourceStates::NON_PIXEL_SHADER_RESOURCE.0) != 0 {
            stages |=
                vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        }
        let layout = if img.sampled_in_general {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        return (stages, vk::AccessFlags2::SHADER_READ, layout);
    }
    let (st, ac) = legacy_buffer_state_to_sync2(state, cond_rendering);
    (st, ac, vk::ImageLayout::GENERAL)
}

/// Pushes `vk::ImageMemoryBarrier2` entries for `[first_mip..first_mip+mips]` x
/// `[first_layer..first_layer+layers]`, handling non-uniform subresource layouts and separate
/// depth/stencil plane layouts (`VK_KHR_separate_depth_stencil_layouts`) cleanly.
#[allow(clippy::too_many_arguments)]
fn push_image_range_barriers(
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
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
        layouts.set_range(resource, first_mip, mips, first_layer, layers, img.aspects, new_layout);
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
                    // A plane whose tracked layout was a writable attachment (e.g. stencil plane
                    // in `STENCIL_ATTACHMENT_OPTIMAL` while depth was read-only) may have pending
                    // `storeOp = STORE` writes; include `LATE_FRAGMENT_TESTS` +
                    // `DEPTH_STENCIL_ATTACHMENT_WRITE` so the layout transition has zero WAW hazard.
                    let (mut p_src_stage, mut p_src_access) = (src_stage, src_access);
                    if matches!(
                        old,
                        vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                            | vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                            | vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                    ) {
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

/// D3D12 `D3D12_BARRIER_ACCESS_NO_ACCESS` (`0x8000_0000`).
const D3D12_BARRIER_ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// Enabled device stage features gating optional Vulkan pipeline stage bits (`VUID-03929/03930`).
#[derive(Clone, Copy, Debug)]
struct SyncStageFeatures {
    cond_rendering: bool,
    geometry_shader: bool,
    tessellation_shader: bool,
}

fn map_barrier_sync(sync: BarrierSync, feats: SyncStageFeatures) -> vk::PipelineStageFlags2 {
    let bits = sync.0;
    if bits == 0 {
        return vk::PipelineStageFlags2::NONE;
    }
    // `D3D12_BARRIER_SYNC_ALL` (bit 0) subsumes every other sync bit.
    if (bits & 1) != 0 {
        return vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    let mut out = vk::PipelineStageFlags2::empty();
    let mut handled = 0u32;
    if (bits & (1 << 1)) != 0 {
        // DRAW
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS;
        handled |= 1 << 1;
    }
    if (bits & (1 << 2)) != 0 {
        // INDEX_INPUT
        out |= vk::PipelineStageFlags2::INDEX_INPUT;
        handled |= 1 << 2;
    }
    if (bits & (1 << 3)) != 0 {
        // VERTEX_SHADING
        out |= vk::PipelineStageFlags2::VERTEX_INPUT | vk::PipelineStageFlags2::VERTEX_SHADER;
        if feats.tessellation_shader {
            out |= vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER
                | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER;
        }
        if feats.geometry_shader {
            out |= vk::PipelineStageFlags2::GEOMETRY_SHADER;
        }
        handled |= 1 << 3;
    }
    if (bits & (1 << 4)) != 0 {
        // PIXEL_SHADING
        out |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        handled |= 1 << 4;
    }
    if (bits & (1 << 5)) != 0 {
        // DEPTH_STENCIL
        out |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        handled |= 1 << 5;
    }
    if (bits & (1 << 6)) != 0 {
        // RENDER_TARGET
        out |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        handled |= 1 << 6;
    }
    if (bits & (1 << 7)) != 0 {
        // COMPUTE_SHADING
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        handled |= 1 << 7;
    }
    if (bits & (1 << 8)) != 0 {
        // RAYTRACING (XDXR runs on compute)
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        handled |= 1 << 8;
    }
    if (bits & (1 << 9)) != 0 {
        // COPY (include CLEAR because vkCmdUpdateBuffer / vkCmdFillBuffer execute in CLEAR under sync2)
        out |= vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::CLEAR;
        handled |= 1 << 9;
    }
    if (bits & (1 << 10)) != 0 {
        // RESOLVE
        out |= vk::PipelineStageFlags2::RESOLVE;
        handled |= 1 << 10;
    }
    if (bits & (1 << 11)) != 0 {
        // EXECUTE_INDIRECT (also covers predication on D3D12)
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT;
        if feats.cond_rendering {
            out |= vk::PipelineStageFlags2::CONDITIONAL_RENDERING_EXT;
        }
        handled |= 1 << 11;
    }
    if (bits & (1 << 12)) != 0 {
        // ALL_SHADING
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
        handled |= 1 << 12;
    }
    if (bits & (1 << 13)) != 0 {
        // NON_PIXEL_SHADING
        out |= vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if feats.tessellation_shader {
            out |= vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER
                | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER;
        }
        if feats.geometry_shader {
            out |= vk::PipelineStageFlags2::GEOMETRY_SHADER;
        }
        handled |= 1 << 13;
    }
    if (bits & (1 << 14)) != 0 {
        // EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        handled |= 1 << 14;
    }
    if (bits & (1 << 15)) != 0 {
        // CLEAR_UNORDERED_ACCESS_VIEW (0x8000 = 1 << 15)
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::CLEAR;
        handled |= 1 << 15;
    }
    if (bits & (1 << 23)) != 0 {
        // BUILD_RAYTRACING_ACCELERATION_STRUCTURE
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
        handled |= 1 << 23;
    }
    if (bits & (1 << 24)) != 0 {
        // COPY_RAYTRACING_ACCELERATION_STRUCTURE
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::COPY;
        handled |= 1 << 24;
    }
    // Conservatively promote any unmapped non-zero bits (e.g. video/split/vendor bits).
    if (bits & !handled) != 0 || out.is_empty() {
        out |= vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    out
}

fn map_barrier_access(access: BarrierAccess, stage: vk::PipelineStageFlags2) -> vk::AccessFlags2 {
    // Note: `access.0 == 0` is `D3D12_BARRIER_ACCESS_COMMON` (all accesses valid for the layout),
    // NOT `NO_ACCESS` (`0x8000_0000`). Only return `NONE` when `stage == NONE` or `NO_ACCESS` is set.
    if stage == vk::PipelineStageFlags2::NONE
        || (access.0 & D3D12_BARRIER_ACCESS_NO_ACCESS) != 0
    {
        return vk::AccessFlags2::NONE;
    }
    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
}

fn map_barrier_layout(layout: BarrierLayout, img: ReplayImageBinding) -> vk::ImageLayout {
    if img.simultaneous_access {
        return vk::ImageLayout::GENERAL;
    }
    match layout {
        BarrierLayout::Undefined => vk::ImageLayout::UNDEFINED,
        BarrierLayout::Common | BarrierLayout::GenericRead | BarrierLayout::UnorderedAccess => {
            vk::ImageLayout::GENERAL
        }
        BarrierLayout::RenderTarget => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        BarrierLayout::DepthStencilWrite => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        BarrierLayout::DepthStencilRead => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        BarrierLayout::ShaderResource => {
            if img.sampled_in_general {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            }
        }
        BarrierLayout::CopySource => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        BarrierLayout::CopyDest => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        BarrierLayout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_barrier_sync_gates_tessellation_and_geometry_stages() {
        let tess = vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER
            | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER;
        let off = SyncStageFeatures {
            cond_rendering: false,
            geometry_shader: false,
            tessellation_shader: false,
        };
        let on = SyncStageFeatures {
            cond_rendering: false,
            geometry_shader: true,
            tessellation_shader: true,
        };
        for sync in [BarrierSync(1 << 3), BarrierSync(1 << 13)] {
            let s_off = map_barrier_sync(sync, off);
            assert!(!s_off.intersects(tess), "VUID-03930: tessellation must be excluded when off");
            assert!(!s_off.contains(vk::PipelineStageFlags2::GEOMETRY_SHADER));
            assert!(s_off.contains(vk::PipelineStageFlags2::VERTEX_SHADER));

            let s_on = map_barrier_sync(sync, on);
            assert!(s_on.contains(tess), "tessellation stages must be included when enabled");
            assert!(s_on.contains(vk::PipelineStageFlags2::GEOMETRY_SHADER));
        }
    }
}

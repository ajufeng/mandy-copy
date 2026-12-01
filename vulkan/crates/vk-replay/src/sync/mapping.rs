//! D3D12 legacy & Enhanced barrier mapping to Vulkan `sync2` stages, accesses, and layouts,
//! including queue-family stage/access sanitization (`VUID-vkCmdPipelineBarrier2-{src,dst}StageMask-09673/09674`).

use ash::vk;
use vk_backend::QueueRole;
use vk_cmd_ir::{BarrierAccess, BarrierLayout, BarrierSync, ResourceStates};

use crate::resources::ReplayImageBinding;

/// D3D12 `D3D12_BARRIER_ACCESS_NO_ACCESS` (`0x8000_0000`).
const D3D12_BARRIER_ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// Enabled device stage features gating optional Vulkan pipeline stage bits (`VUID-03929/03930`).
#[derive(Clone, Copy, Debug)]
pub(super) struct SyncStageFeatures {
    pub cond_rendering: bool,
    pub geometry_shader: bool,
    pub tessellation_shader: bool,
}

/// Filters `stage` and `access` to pipeline stages and access flags legal for `queue_role`'s
/// Vulkan queue family capabilities (`VUID-vkCmdPipelineBarrier2-srcStageMask-09673` /
/// `dstStageMask-09674` and matching access-stage VUIDs).
pub(crate) fn sanitize_stage_and_access_for_queue(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    queue_role: QueueRole,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if matches!(queue_role, QueueRole::Direct | QueueRole::Present) {
        return (stage, access);
    }

    let (allowed_stages, allowed_access) = match queue_role {
        QueueRole::Direct | QueueRole::Present => unreachable!(),
        QueueRole::AsyncCompute => (
            vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::DRAW_INDIRECT
                | vk::PipelineStageFlags2::COPY
                | vk::PipelineStageFlags2::CLEAR
                | vk::PipelineStageFlags2::ALL_TRANSFER
                | vk::PipelineStageFlags2::ALL_COMMANDS
                | vk::PipelineStageFlags2::TOP_OF_PIPE
                | vk::PipelineStageFlags2::BOTTOM_OF_PIPE
                | vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::INDIRECT_COMMAND_READ
                | vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::HOST_READ
                | vk::AccessFlags2::HOST_WRITE
                | vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE,
        ),
        QueueRole::AsyncCopy | QueueRole::SparseBind => (
            vk::PipelineStageFlags2::COPY
                | vk::PipelineStageFlags2::CLEAR
                | vk::PipelineStageFlags2::ALL_TRANSFER
                | vk::PipelineStageFlags2::ALL_COMMANDS
                | vk::PipelineStageFlags2::TOP_OF_PIPE
                | vk::PipelineStageFlags2::BOTTOM_OF_PIPE
                | vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::HOST_READ
                | vk::AccessFlags2::HOST_WRITE
                | vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE,
        ),
    };

    if stage == vk::PipelineStageFlags2::NONE {
        return (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
    }

    let mut clean_stage = stage & allowed_stages;
    let stage_was_stripped = clean_stage != stage;
    if clean_stage.is_empty() {
        clean_stage = vk::PipelineStageFlags2::ALL_COMMANDS;
    }

    let mut clean_access = access & allowed_access;
    let access_was_stripped = clean_access != access;
    if !access.is_empty() && (access_was_stripped || stage_was_stripped) {
        // `MEMORY_READ | MEMORY_WRITE` is legal with every non-NONE pipeline stage in `sync2`,
        // avoiding stage/access mismatch VUIDs when graphics-specific bits are stripped.
        clean_access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    }

    (clean_stage, clean_access)
}

pub(super) fn legacy_buffer_state_to_sync2(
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

pub(super) fn legacy_state_to_sync2(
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
    let srv_bits =
        ResourceStates::PIXEL_SHADER_RESOURCE.0 | ResourceStates::NON_PIXEL_SHADER_RESOURCE.0;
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

pub(super) fn map_barrier_sync(
    sync: BarrierSync,
    feats: SyncStageFeatures,
) -> vk::PipelineStageFlags2 {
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

pub(super) fn map_barrier_access(
    access: BarrierAccess,
    stage: vk::PipelineStageFlags2,
) -> vk::AccessFlags2 {
    // Note: `access.0 == 0` is `D3D12_BARRIER_ACCESS_COMMON` (all accesses valid for the layout),
    // NOT `NO_ACCESS` (`0x8000_0000`). Only return `NONE` when `stage == NONE` or `NO_ACCESS` is set.
    if stage == vk::PipelineStageFlags2::NONE
        || (access.0 & D3D12_BARRIER_ACCESS_NO_ACCESS) != 0
    {
        return vk::AccessFlags2::NONE;
    }
    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
}

pub(super) fn map_barrier_layout(
    layout: BarrierLayout,
    img: ReplayImageBinding,
) -> vk::ImageLayout {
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
            assert!(
                !s_off.intersects(tess),
                "VUID-03930: tessellation must be excluded when off"
            );
            assert!(!s_off.contains(vk::PipelineStageFlags2::GEOMETRY_SHADER));
            assert!(s_off.contains(vk::PipelineStageFlags2::VERTEX_SHADER));

            let s_on = map_barrier_sync(sync, on);
            assert!(
                s_on.contains(tess),
                "tessellation stages must be included when enabled"
            );
            assert!(s_on.contains(vk::PipelineStageFlags2::GEOMETRY_SHADER));
        }
    }

    #[test]
    fn sanitize_stage_and_access_strips_graphics_for_async_compute() {
        let (st, ac) = sanitize_stage_and_access_for_queue(
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            QueueRole::AsyncCompute,
        );
        assert_eq!(st, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert!(!st.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(ac.contains(vk::AccessFlags2::MEMORY_WRITE));

        let (st2, ac2) = sanitize_stage_and_access_for_queue(
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            QueueRole::AsyncCompute,
        );
        assert_eq!(st2, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(
            ac2,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        );
    }

    #[test]
    fn sanitize_stage_and_access_strips_compute_for_async_copy() {
        let (st, ac) = sanitize_stage_and_access_for_queue(
            vk::PipelineStageFlags2::CLEAR | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE,
            QueueRole::AsyncCopy,
        );
        assert_eq!(st, vk::PipelineStageFlags2::CLEAR);
        assert!(!st.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert_eq!(
            ac,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        );
    }
}

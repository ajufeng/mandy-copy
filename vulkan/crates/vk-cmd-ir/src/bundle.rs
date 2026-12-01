//! D3D12-X bundle recording and replay helpers (`record_bundle` -> `execute_bundle`).
//!
//! Replaying a bundle deep-copies all arena-resident payloads into the parent list's
//! [`CommandArena`] (zero heap allocations in steady state, zero cross-arena lifetime coupling)
//! and validates D3D12 descriptor-heap compatibility before mutating parent state.

use std::sync::Arc;

use crate::arena::CommandArena;
use crate::cmd::Command;
use crate::stream::{CommandRecorder, IrError, RecordedCommandList};
use crate::types::DescriptorHeapsBinding;

/// Convenience helper that creates a `Bundle` recorder, runs `record_fn`, and closes it into an
/// immutable `Arc<RecordedCommandList>`.
pub fn record_bundle(
    record_fn: impl FnOnce(&mut CommandRecorder) -> Result<(), IrError>,
) -> Result<Arc<RecordedCommandList>, IrError> {
    let mut rec = CommandRecorder::new_bundle();
    record_fn(&mut rec)?;
    rec.close()
}

/// Checks D3D12 descriptor-heap compatibility between parent and bundle: any heap class
/// (`CbvSrvUav` or `Sampler`) bound by the bundle MUST already be bound to the exact same heap
/// (ID and GPU VA) on the parent list.
pub(crate) fn descriptor_heaps_compatible(
    parent: DescriptorHeapsBinding,
    bundle: DescriptorHeapsBinding,
) -> bool {
    let cbv_ok = match (parent.cbv_srv_uav, bundle.cbv_srv_uav) {
        (Some(p), Some(b)) => p.heap == b.heap && p.gpu_va == b.gpu_va,
        (None, Some(_)) => false,
        (_, None) => true,
    };
    let smp_ok = match (parent.sampler, bundle.sampler) {
        (Some(p), Some(b)) => p.heap == b.heap && p.gpu_va == b.gpu_va,
        (None, Some(_)) => false,
        (_, None) => true,
    };
    cbv_ok && smp_ok
}

/// Deep-copies a bundle command and all of its arena-resident payloads (including nested
/// `ExecuteIndirectDesc::root_args`) from `src_arena` into `dst_arena`.
///
/// Exhaustive over all [`Command`] variants so adding any future bundle-allowed command with an
/// arena payload produces a compile error until remapping is implemented.
pub(crate) fn remap_bundle_command(
    cmd: Command,
    src_arena: &CommandArena,
    dst_arena: &mut CommandArena,
) -> Result<Command, IrError> {
    Ok(match cmd {
        // Commands carrying arena payloads (must be deep-copied into `dst_arena`).
        Command::ExecuteIndirect(desc_ref) => {
            let mut desc = *src_arena
                .try_get_one(desc_ref)
                .ok_or(IrError::InvalidBundlePayload)?;
            desc.root_args = dst_arena
                .copy_slice_from(src_arena, desc.root_args)
                .ok_or(IrError::InvalidBundlePayload)?;
            Command::ExecuteIndirect(dst_arena.push_one(desc))
        }
        Command::SetVertexBuffers { start_slot, views } => {
            let views = dst_arena
                .copy_slice_from(src_arena, views)
                .ok_or(IrError::InvalidBundlePayload)?;
            Command::SetVertexBuffers { start_slot, views }
        }
        Command::SetRootData {
            bind_point,
            offset_dwords,
            values,
        } => {
            let values = dst_arena
                .copy_slice_from(src_arena, values)
                .ok_or(IrError::InvalidBundlePayload)?;
            Command::SetRootData {
                bind_point,
                offset_dwords,
                values,
            }
        }
        Command::SetDescriptorHeaps(heaps_ref) => {
            let heaps_ref = dst_arena
                .copy_one_from(src_arena, heaps_ref)
                .ok_or(IrError::InvalidBundlePayload)?;
            Command::SetDescriptorHeaps(heaps_ref)
        }
        Command::DebugMarker { kind, color, text } => {
            let text = dst_arena
                .copy_slice_from(src_arena, text)
                .ok_or(IrError::InvalidBundlePayload)?;
            Command::DebugMarker { kind, color, text }
        }

        // Pure inline bundle-allowed commands (verified zero arena references).
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::Dispatch { .. }
        | Command::DispatchMesh { .. }
        | Command::SetGraphicsPipeline { .. }
        | Command::SetComputePipeline { .. }
        | Command::SetGraphicsRootSignature { .. }
        | Command::SetComputeRootSignature { .. }
        | Command::SetSampleMask { .. }
        | Command::SetBlendFactor { .. }
        | Command::SetStencilRef { .. }
        | Command::SetFrontAndBackStencilRef { .. }
        | Command::SetPrimitiveTopology { .. }
        | Command::SetIndexBuffer { .. } => cmd,

        // Commands forbidden inside D3D12-X bundles.
        Command::SetDepthBounds { .. }
        | Command::SetViewports { .. }
        | Command::SetScissors { .. }
        | Command::SetRenderTargets(_)
        | Command::SetPredication { .. }
        | Command::CopyBufferRegion { .. }
        | Command::CopyMemory { .. }
        | Command::CopyTextureRegion(_)
        | Command::CopyResource { .. }
        | Command::ResolveSubresource(_)
        | Command::DiscardResource(_)
        | Command::ClearRenderTarget(_)
        | Command::ClearDepthStencil(_)
        | Command::ClearUavUint(_)
        | Command::ClearUavFloat(_)
        | Command::ResourceBarrier { .. }
        | Command::GlobalPipelineSync { .. }
        | Command::WriteValue { .. }
        | Command::WaitValue { .. }
        | Command::BeginQuery { .. }
        | Command::EndQuery { .. }
        | Command::ResolveQueryData(_)
        | Command::BuildRaytracingAs(_) => return Err(IrError::CommandDisallowedInBundle),
    })
}

//! Serializable mirror of all 39 [`vk_cmd_ir::Command`] variants and payload span helpers.

use serde::{Deserialize, Serialize};

use super::types::*;
use crate::error::DiagError;

/// Complete serializable mirror of every [`vk_cmd_ir::Command`] variant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedCommand {
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    ExecuteIndirect {
        signature: u64,
        kind: CapturedIndirectKind,
        max_command_count: u32,
        arg_buffer_va: u64,
        arg_stride_bytes: u32,
        draw_arg_offset_bytes: u32,
        count_buffer_va: Option<u64>,
        root_args: Vec<CapturedIndirectRootArg>,
    },
    SetGraphicsPipeline {
        pso: u64,
    },
    SetComputePipeline {
        pso: u64,
    },
    SetGraphicsRootSignature {
        root_sig: u64,
    },
    SetComputeRootSignature {
        root_sig: u64,
    },
    SetSampleMask {
        quad_mask: u8,
    },
    SetDepthBounds {
        min: F32Bits,
        max: F32Bits,
    },
    SetBlendFactor {
        rgba: [F32Bits; 4],
    },
    SetStencilRef {
        reference: u32,
    },
    SetFrontAndBackStencilRef {
        front: u32,
        back: u32,
    },
    SetViewports {
        viewports: Vec<CapturedViewport>,
    },
    SetScissors {
        scissors: Vec<CapturedScissorRect>,
    },
    SetPrimitiveTopology {
        topology: CapturedTopology,
    },
    SetIndexBuffer {
        view: CapturedIndexBufferView,
    },
    SetVertexBuffers {
        start_slot: u32,
        views: Vec<CapturedVertexBufferView>,
    },
    SetRenderTargets {
        rtvs: Vec<CapturedRtv>,
        dsv: Option<CapturedDsv>,
    },
    /// Root constant dwords stored as LE bytes inside `payload_bytes[values]`.
    SetRootData {
        bind_point: CapturedBindPoint,
        offset_dwords: u32,
        values: PayloadSpan,
    },
    SetDescriptorHeaps(CapturedDescriptorHeaps),
    SetPredication {
        va: u64,
        op: CapturedPredicationOp,
    },
    CopyBufferRegion {
        dst_va: u64,
        src_va: u64,
        size_bytes: u64,
    },
    CopyMemory {
        dst_va: u64,
        src_va: u64,
        size_bytes: u64,
    },
    CopyTextureRegion {
        dst: CapturedTextureCopyLocation,
        dst_origin: [u32; 3],
        src: CapturedTextureCopyLocation,
        src_box: Option<CapturedTextureBox>,
    },
    CopyResource {
        dst: u64,
        src: u64,
    },
    ResolveSubresource {
        dst: u64,
        dst_subresource: u32,
        src: u64,
        src_subresource: u32,
        dxgi_format: u32,
    },
    DiscardResource {
        resource: u64,
        region: Option<CapturedDiscardRegion>,
    },
    ClearRenderTarget {
        rtv: CapturedRtv,
        rgba: [F32Bits; 4],
        rects: Vec<CapturedScissorRect>,
    },
    ClearDepthStencil {
        dsv: CapturedDsv,
        clear_depth: bool,
        clear_stencil: bool,
        depth: F32Bits,
        stencil: u8,
        rects: Vec<CapturedScissorRect>,
    },
    ClearUavUint {
        resource: u64,
        gpu_descriptor_va: u64,
        cpu_descriptor_va: u64,
        values: [u32; 4],
        rects: Vec<CapturedScissorRect>,
    },
    ClearUavFloat {
        resource: u64,
        gpu_descriptor_va: u64,
        cpu_descriptor_va: u64,
        values: [F32Bits; 4],
        rects: Vec<CapturedScissorRect>,
    },
    ResourceBarrier {
        barriers: Vec<CapturedResourceBarrier>,
    },
    GlobalPipelineSync {
        raw_mask: u32,
        sync_indirect_args: bool,
    },
    WriteValue {
        va: u64,
        value: u64,
        size: CapturedValueSize,
        flags: CapturedWriteValueFlags,
    },
    WaitValue {
        va: u64,
        value: u64,
        mask: u64,
        op: CapturedCompareOp,
        size: CapturedValueSize,
    },
    BeginQuery {
        heap: u64,
        kind: CapturedQueryKind,
        index: u32,
    },
    EndQuery {
        heap: u64,
        kind: CapturedQueryKind,
        index: u32,
    },
    ResolveQueryData {
        heap: u64,
        kind: CapturedQueryKind,
        start_index: u32,
        count: u32,
        dst_va: u64,
    },
    BuildRaytracingAs {
        dst_va: u64,
        scratch_va: u64,
        src_va: Option<u64>,
        kind: CapturedRaytracingAsKind,
        box_format: CapturedXdxrBoxFormat,
        element_count: u32,
        build_flags: u32,
        inputs: Vec<CapturedRaytracingInput>,
    },
    /// UTF-8 debug marker text stored inside `payload_bytes[text]`.
    DebugMarker {
        kind: CapturedDebugMarkerKind,
        color: u32,
        text: PayloadSpan,
    },
}

impl CapturedCommand {
    /// Returns `true` if this command is a draw or dispatch subject to draw-range bisection.
    #[inline]
    pub const fn is_draw_or_dispatch(&self) -> bool {
        matches!(
            self,
            Self::Draw { .. }
                | Self::DrawIndexed { .. }
                | Self::Dispatch { .. }
                | Self::DispatchMesh { .. }
                | Self::ExecuteIndirect { .. }
        )
    }

    /// Validates that any [`PayloadSpan`] in this command falls within `payload_len` bytes.
    pub(crate) fn validate_payload_spans(&self, payload_len: usize) -> Result<(), DiagError> {
        match *self {
            Self::SetRootData { values, .. } => {
                check_span(values, payload_len)?;
                if !(values.len as usize).is_multiple_of(4) {
                    return Err(DiagError::MalformedCapture {
                        reason: format!(
                            "SetRootData payload byte length {} is not a multiple of 4",
                            values.len
                        ),
                    });
                }
            }
            Self::DebugMarker { text, .. } => {
                check_span(text, payload_len)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Returns `true` if this command performs observable GPU work, matching `Command::is_gpu_work`.
    #[inline]
    pub const fn is_gpu_work(&self) -> bool {
        matches!(
            self,
            Self::Draw { .. }
                | Self::DrawIndexed { .. }
                | Self::Dispatch { .. }
                | Self::DispatchMesh { .. }
                | Self::ExecuteIndirect { .. }
                | Self::CopyBufferRegion { .. }
                | Self::CopyMemory { .. }
                | Self::CopyTextureRegion { .. }
                | Self::CopyResource { .. }
                | Self::ResolveSubresource { .. }
                | Self::DiscardResource { .. }
                | Self::ClearRenderTarget { .. }
                | Self::ClearDepthStencil { .. }
                | Self::ClearUavUint { .. }
                | Self::ClearUavFloat { .. }
                | Self::ResourceBarrier { .. }
                | Self::GlobalPipelineSync { .. }
                | Self::WriteValue { .. }
                | Self::BeginQuery { .. }
                | Self::EndQuery { .. }
                | Self::ResolveQueryData { .. }
                | Self::BuildRaytracingAs { .. }
        )
    }

    /// Clones this command while repacking any referenced `payload_bytes` slice into `dst_payload`.
    pub(crate) fn clone_repacked(
        &self,
        src_payload: &[u8],
        dst_payload: &mut Vec<u8>,
    ) -> Result<Self, DiagError> {
        let mut cloned = self.clone();
        match &mut cloned {
            Self::SetRootData { values, .. } => {
                let bytes = resolve_span(src_payload, *values)?;
                *values = push_payload_checked(dst_payload, bytes)?;
            }
            Self::DebugMarker { text, .. } => {
                let bytes = resolve_span(src_payload, *text)?;
                *text = push_payload_checked(dst_payload, bytes)?;
            }
            _ => {}
        }
        Ok(cloned)
    }
}

pub(crate) fn push_payload(buf: &mut Vec<u8>, bytes: &[u8]) -> PayloadSpan {
    let offset = u32::try_from(buf.len()).expect("frame capture payload offset exceeds u32::MAX");
    let len = u32::try_from(bytes.len()).expect("frame capture payload slice exceeds u32::MAX");
    buf.extend_from_slice(bytes);
    PayloadSpan { offset, len }
}

pub(crate) fn push_payload_checked(
    buf: &mut Vec<u8>,
    bytes: &[u8],
) -> Result<PayloadSpan, DiagError> {
    let offset = u32::try_from(buf.len()).map_err(|_| DiagError::MalformedCapture {
        reason: "repacked payload buffer exceeds u32::MAX bytes".to_owned(),
    })?;
    let len = u32::try_from(bytes.len()).map_err(|_| DiagError::MalformedCapture {
        reason: "repacked payload slice exceeds u32::MAX bytes".to_owned(),
    })?;
    buf.extend_from_slice(bytes);
    Ok(PayloadSpan { offset, len })
}

fn check_span(span: PayloadSpan, payload_len: usize) -> Result<(usize, usize), DiagError> {
    let offset = span.offset as usize;
    let end = offset
        .checked_add(span.len as usize)
        .ok_or(DiagError::PayloadOutOfBounds {
            offset,
            end: usize::MAX,
            payload_len,
        })?;
    if end > payload_len {
        return Err(DiagError::PayloadOutOfBounds {
            offset,
            end,
            payload_len,
        });
    }
    Ok((offset, end))
}

pub(crate) fn resolve_span(payload: &[u8], span: PayloadSpan) -> Result<&[u8], DiagError> {
    let (start, end) = check_span(span, payload.len())?;
    Ok(&payload[start..end])
}


//! Compact typed Xbox D3D12-X [`Command`] enum (`size_of::<Command>() <= 64`) and
//! [`quad_pixels`] `OMSetSampleMaskX` helper.

use crate::arena::{ArenaRef, ArenaSlice, SliceRef};
use crate::types::{
    BuildRaytracingAsDesc, ClearDepthStencilDesc, ClearRenderTargetDesc, ClearUavFloatDesc,
    ClearUavUintDesc, CompareOp, CopyTextureRegionDesc, DebugMarkerKind, DescriptorHeapsBinding,
    DiscardResourceDesc, ExecuteIndirectDesc, GpuVa, IndexBufferView, PipelineBindPoint,
    PipelineId, PipelineSyncFlags, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind,
    RenderTargetBinding, ResolveQueryDesc, ResolveSubresourceDesc, ResourceBarrier, ResourceId,
    RootSignatureId, ScissorRect, ValueSize, VertexBufferView, Viewport, WriteValueFlags,
};

/// Full 4-bit 2x2 quad pixel sample mask (`0x0F` = all four pixels of every 2x2 quad active).
///
/// This is the default mask on list reset and is restored automatically whenever a graphics
/// pipeline state is bound (`SetGraphicsPipeline`), matching Xbox `OMSetSampleMaskX` semantics.
pub const FULL_QUAD_SAMPLE_MASK: u8 = 0x0F;

/// Extracts the 4-bit 2x2 quad pixel mask (sample 0 of each pixel: `X0Y0`, `X1Y0`, `X0Y1`, `X1Y1`)
/// from the Xbox 64-bit `PA_SC_AA_MASK_X0Y0_X1Y0` / `PA_SC_AA_MASK_X0Y1_X1Y1` sample mask passed
/// to `OMSetSampleMaskX` (console list slot 142).
///
/// - bit 0 <- `mask64` bit 0  (`X0Y0`, sample 0)
/// - bit 1 <- `mask64` bit 16 (`X1Y0`, sample 0)
/// - bit 2 <- `mask64` bit 32 (`X0Y1`, sample 0)
/// - bit 3 <- `mask64` bit 48 (`X1Y1`, sample 0)
///
/// A return value of `0x0F` ([`FULL_QUAD_SAMPLE_MASK`]) indicates a plain unmasked draw.
#[inline]
pub const fn quad_pixels(mask64: u64) -> u8 {
    (((mask64) & 1)
        | (((mask64 >> 16) & 1) << 1)
        | (((mask64 >> 32) & 1) << 2)
        | (((mask64 >> 48) & 1) << 3)) as u8
}

/// Compact, cache-friendly (`<= 64` bytes) typed Xbox D3D12-X command stream item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    // --- Draws & Dispatches ---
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
    /// Xbox `DispatchMesh(x, y, z)` (console slot 129 / older 127), preserving full 3D grid.
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    ExecuteIndirect(ArenaRef<ExecuteIndirectDesc>),

    // --- Pipelines & Dynamic State ---
    /// Binds a graphics PSO. Per Xbox `OMSetSampleMaskX` contract, this implicitly resets the
    /// active quad sample mask back to `0x0F` ([`FULL_QUAD_SAMPLE_MASK`]).
    SetGraphicsPipeline {
        pso: PipelineId,
    },
    /// Binds a compute PSO. Unlike [`Self::SetGraphicsPipeline`], this preserves the active
    /// graphics quad sample mask.
    SetComputePipeline {
        pso: PipelineId,
    },
    /// Binds a graphics root signature (`RootSignatureId(0)` clears the binding).
    SetGraphicsRootSignature {
        root_sig: RootSignatureId,
    },
    /// Binds a compute root signature (`RootSignatureId(0)` clears the binding).
    SetComputeRootSignature {
        root_sig: RootSignatureId,
    },
    /// Xbox `OMSetSampleMaskX` (slot 142) reduced to the 4-bit 2x2 quad mask via [`quad_pixels`].
    SetSampleMask {
        quad_mask: u8,
    },
    SetDepthBounds {
        min: f32,
        max: f32,
    },
    SetBlendFactor {
        rgba: [f32; 4],
    },
    SetStencilRef {
        reference: u32,
    },
    /// Independent front/back stencil reference (`ID3D12GraphicsCommandList8::OMSetFrontAndBackStencilRef`).
    SetFrontAndBackStencilRef {
        front: u32,
        back: u32,
    },
    SetViewports {
        viewports: SliceRef<Viewport>,
    },
    SetScissors {
        scissors: SliceRef<ScissorRect>,
    },
    SetPrimitiveTopology {
        topology: PrimitiveTopology,
    },
    SetIndexBuffer {
        view: IndexBufferView,
    },
    SetVertexBuffers {
        start_slot: u32,
        views: SliceRef<VertexBufferView>,
    },
    SetRenderTargets(ArenaRef<RenderTargetBinding>),
    SetRootData {
        bind_point: PipelineBindPoint,
        offset_dwords: u32,
        values: SliceRef<u32>,
    },
    SetDescriptorHeaps(ArenaRef<DescriptorHeapsBinding>),
    /// 64-bit GPU VA predication (`va == 0` disables predication).
    SetPredication {
        va: GpuVa,
        op: PredicationOp,
    },

    // --- Transfers & Clears ---
    CopyBufferRegion {
        dst_va: GpuVa,
        src_va: GpuVa,
        size_bytes: u64,
    },
    /// Xbox `CopyMemoryToMemoryX` (console slot 62 / older 60), overlap-safe BDA memory copy.
    CopyMemory {
        dst_va: GpuVa,
        src_va: GpuVa,
        size_bytes: u64,
    },
    CopyTextureRegion(ArenaRef<CopyTextureRegionDesc>),
    CopyResource {
        dst: ResourceId,
        src: ResourceId,
    },
    /// Xbox `ResolveSubresource` (console slot 19): resolves a multisampled subresource into a
    /// non-multisampled destination subresource.
    ResolveSubresource(ArenaRef<ResolveSubresourceDesc>),
    /// D3D12 `DiscardResource`: indicates prior resource/subresource contents may be discarded.
    DiscardResource(ArenaRef<DiscardResourceDesc>),
    ClearRenderTarget(ArenaRef<ClearRenderTargetDesc>),
    ClearDepthStencil(ArenaRef<ClearDepthStencilDesc>),
    ClearUavUint(ArenaRef<ClearUavUintDesc>),
    ClearUavFloat(ArenaRef<ClearUavFloatDesc>),

    // --- Synchronization, Queries & Raytracing ---
    ResourceBarrier {
        barriers: SliceRef<ResourceBarrier>,
    },
    /// Console pipeline sync (slots 131/132, older 129/130): full `ALL_COMMANDS` `sync2` barrier.
    GlobalPipelineSync {
        flags: PipelineSyncFlags,
    },
    WriteValue {
        va: GpuVa,
        value: u64,
        size: ValueSize,
        flags: WriteValueFlags,
    },
    WaitValue {
        va: GpuVa,
        value: u64,
        mask: u64,
        op: CompareOp,
        size: ValueSize,
    },
    BeginQuery {
        heap: QueryHeapId,
        kind: QueryKind,
        index: u32,
    },
    EndQuery {
        heap: QueryHeapId,
        kind: QueryKind,
        index: u32,
    },
    ResolveQueryData(ArenaRef<ResolveQueryDesc>),
    BuildRaytracingAs(ArenaRef<BuildRaytracingAsDesc>),
    DebugMarker {
        kind: DebugMarkerKind,
        color: u32,
        text: ArenaSlice,
    },
}

const _: () = {
    assert!(
        std::mem::size_of::<Command>() <= 64,
        "Command enum must stay <= 64 bytes for cache-friendly command streaming"
    );
};

impl Command {
    /// Returns `true` if this command performs observable GPU work (draws, dispatches, transfers,
    /// clears, barriers, queries, `WriteValue`, or raytracing AS builds), as opposed to pure
    /// state binding or debug annotations.
    pub const fn is_gpu_work(&self) -> bool {
        matches!(
            self,
            Self::Draw { .. }
                | Self::DrawIndexed { .. }
                | Self::Dispatch { .. }
                | Self::DispatchMesh { .. }
                | Self::ExecuteIndirect(_)
                | Self::CopyBufferRegion { .. }
                | Self::CopyMemory { .. }
                | Self::CopyTextureRegion(_)
                | Self::CopyResource { .. }
                | Self::ResolveSubresource(_)
                | Self::DiscardResource(_)
                | Self::ClearRenderTarget(_)
                | Self::ClearDepthStencil(_)
                | Self::ClearUavUint(_)
                | Self::ClearUavFloat(_)
                | Self::ResourceBarrier { .. }
                | Self::GlobalPipelineSync { .. }
                | Self::WriteValue { .. }
                | Self::BeginQuery { .. }
                | Self::EndQuery { .. }
                | Self::ResolveQueryData(_)
                | Self::BuildRaytracingAs(_)
        )
    }

    /// Returns `true` if this command is permitted inside a D3D12-X bundle.
    pub const fn is_allowed_in_bundle(&self) -> bool {
        matches!(
            self,
            Self::Draw { .. }
                | Self::DrawIndexed { .. }
                | Self::Dispatch { .. }
                | Self::DispatchMesh { .. }
                | Self::ExecuteIndirect(_)
                | Self::SetGraphicsPipeline { .. }
                | Self::SetComputePipeline { .. }
                | Self::SetGraphicsRootSignature { .. }
                | Self::SetComputeRootSignature { .. }
                | Self::SetSampleMask { .. }
                | Self::SetBlendFactor { .. }
                | Self::SetStencilRef { .. }
                | Self::SetFrontAndBackStencilRef { .. }
                | Self::SetPrimitiveTopology { .. }
                | Self::SetIndexBuffer { .. }
                | Self::SetVertexBuffers { .. }
                | Self::SetRootData { .. }
                | Self::SetDescriptorHeaps(_)
                | Self::DebugMarker { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_size_fits_cache_line() {
        let sz = std::mem::size_of::<Command>();
        assert!(sz <= 64, "Command size was {sz} bytes");
        assert_eq!(sz, 32, "expected compact 32-byte Command enum, got {sz}");
    }

    #[test]
    fn quad_pixels_extracts_bits_0_16_32_48() {
        assert_eq!(quad_pixels(0), 0x0);
        assert_eq!(quad_pixels(u64::MAX), 0xF);
        assert_eq!(quad_pixels(1u64 << 0), 0b0001);
        assert_eq!(quad_pixels(1u64 << 16), 0b0010);
        assert_eq!(quad_pixels(1u64 << 32), 0b0100);
        assert_eq!(quad_pixels(1u64 << 48), 0b1000);
        assert_eq!(quad_pixels((1u64 << 0) | (1u64 << 48)), 0b1001);
        assert_eq!(quad_pixels((1u64 << 16) | (1u64 << 32)), 0b0110);
        assert_eq!(quad_pixels(0xFFFE_FFFE_FFFE_FFFE), 0x0);
        assert_eq!(quad_pixels(0x0001_FFFF_0000_FFFE), 0b1100);
    }

    #[test]
    fn xbox_primitive_topologies_round_trip() {
        assert_eq!(
            PrimitiveTopology::from_d3d_raw(17),
            Some(PrimitiveTopology::RectList)
        );
        assert_eq!(PrimitiveTopology::RectList.to_d3d_raw(), 17);
        assert!(PrimitiveTopology::RectList.is_xbox_extended());

        assert_eq!(
            PrimitiveTopology::from_d3d_raw(19),
            Some(PrimitiveTopology::QuadList)
        );
        assert_eq!(PrimitiveTopology::QuadList.to_d3d_raw(), 19);
        assert!(PrimitiveTopology::QuadList.is_xbox_extended());

        assert_eq!(
            PrimitiveTopology::from_d3d_raw(4),
            Some(PrimitiveTopology::TriangleList)
        );
        assert!(!PrimitiveTopology::TriangleList.is_xbox_extended());

        assert_eq!(
            PrimitiveTopology::from_d3d_raw(36),
            Some(PrimitiveTopology::PatchList(4))
        );
        assert_eq!(PrimitiveTopology::PatchList(4).to_d3d_raw(), 36);
        assert_eq!(PrimitiveTopology::from_d3d_raw(99), None);
    }

    #[test]
    fn compare_op_evaluates_32_and_64_bit_masks() {
        assert!(CompareOp::Eq.eval(0x1_0000_0005, 5, u64::MAX, ValueSize::U32));
        assert!(!CompareOp::Eq.eval(0x1_0000_0005, 5, u64::MAX, ValueSize::U64));
        assert!(CompareOp::Ne.eval(0x1_0000_0005, 5, u64::MAX, ValueSize::U64));
        assert!(CompareOp::Lt.eval(3, 4, 0xFF, ValueSize::U32));
        assert!(CompareOp::Le.eval(4, 4, 0xFF, ValueSize::U32));
        assert!(CompareOp::Gt.eval(0x105, 0x004, 0x0FF, ValueSize::U32));
        assert!(CompareOp::Ge.eval(0x104, 0x004, 0x0FF, ValueSize::U32));
    }
}

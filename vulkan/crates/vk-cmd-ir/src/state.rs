//! Live D3D12-X command-list state tracker and arena-backed [`StateSnapshot`].
//!
//! Tracks active graphics/compute pipelines, Xbox `OMSetSampleMaskX` lifecycle (reset to `0x0F`
//! on `SetGraphicsPipeline`, preserved across `SetComputePipeline`), root constants/data,
//! descriptor heaps, render targets, viewports, scissors, depth bounds, blend factor, stencil
//! ref, primitive topology, vertex/index buffers, 64-bit predication, and open queries.
//!
//! Snapshots taken at `WaitValue` segment splits allocate exclusively from [`CommandArena`] so
//! steady-state recording and splitting perform zero heap allocations.

use smallvec::SmallVec;

use crate::arena::{CommandArena, SliceRef};
use crate::cmd::{Command, FULL_QUAD_SAMPLE_MASK};
use crate::types::{
    DepthStencilView, DescriptorHeapsBinding, GpuVa, IndexBufferView, PipelineBindPoint,
    PipelineId, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind, RenderTargetView,
    ResourceId, RootSignatureId, ScissorRect, VertexBufferView, Viewport,
};

/// Maximum simultaneous render target views (D3D12 hardware limit).
pub const MAX_RENDER_TARGETS: usize = 8;
/// Maximum simultaneous rasterizer viewports (D3D12 hardware limit).
pub const MAX_VIEWPORTS: usize = 16;
/// Maximum simultaneous scissor rects (D3D12 hardware limit).
pub const MAX_SCISSORS: usize = 16;
/// Maximum vertex buffer input slots (D3D12 hardware limit).
pub const MAX_VERTEX_BUFFERS: usize = 32;
/// Maximum root signature size in 32-bit dwords (D3D12 hardware limit; Xbox user SGPRs use 0..32).
pub const MAX_ROOT_DWORDS: usize = 64;

/// A single active GPU query opened by `BeginQuery` and not yet closed by `EndQuery`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ActiveQuery {
    pub heap: QueryHeapId,
    pub kind: QueryKind,
    pub index: u32,
}

/// A single bound vertex buffer slot recorded into a [`StateSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundVertexBuffer {
    pub slot: u32,
    pub view: VertexBufferView,
}

/// Mutable state tracker updated incrementally while recording commands.
///
/// Retains internal `SmallVec` capacity across [`Self::reset`] for zero-allocation steady-state
/// recording.
#[derive(Clone, Debug)]
pub struct TrackedState {
    graphics_pipeline: Option<PipelineId>,
    compute_pipeline: Option<PipelineId>,
    graphics_root_signature: Option<RootSignatureId>,
    compute_root_signature: Option<RootSignatureId>,
    sample_mask: u8,
    sample_mask_after_graphics_pso: bool,
    depth_bounds: Option<(f32, f32)>,
    blend_factor: Option<[f32; 4]>,
    stencil_ref: Option<u32>,
    primitive_topology: Option<PrimitiveTopology>,
    index_buffer: Option<IndexBufferView>,
    vertex_buffers: [Option<VertexBufferView>; MAX_VERTEX_BUFFERS],
    vertex_buffer_mask: u32,
    render_targets: [RenderTargetView; MAX_RENDER_TARGETS],
    render_target_count: u8,
    dsv: Option<DepthStencilView>,
    render_targets_bound: bool,
    viewports: [Viewport; MAX_VIEWPORTS],
    viewport_count: u8,
    scissors: [ScissorRect; MAX_SCISSORS],
    scissor_count: u8,
    graphics_root_dwords: [u32; MAX_ROOT_DWORDS],
    graphics_root_mask: u64,
    compute_root_dwords: [u32; MAX_ROOT_DWORDS],
    compute_root_mask: u64,
    descriptor_heaps: DescriptorHeapsBinding,
    descriptor_heaps_bound: bool,
    predication: Option<(GpuVa, PredicationOp)>,
    active_queries: SmallVec<[ActiveQuery; 8]>,
}

const ZERO_VIEWPORT: Viewport = Viewport {
    x: 0.0,
    y: 0.0,
    width: 0.0,
    height: 0.0,
    min_depth: 0.0,
    max_depth: 1.0,
};

const ZERO_SCISSOR: ScissorRect = ScissorRect {
    left: 0,
    top: 0,
    right: 0,
    bottom: 0,
};

const ZERO_RTV: RenderTargetView = RenderTargetView {
    resource: ResourceId(0),
    base_va: GpuVa::NULL,
    dxgi_format: 0,
    mip_slice: 0,
    first_array_slice: 0,
    array_size: 0,
};

impl Default for TrackedState {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackedState {
    /// Creates a freshly initialized D3D12-X command list state (`sample_mask == 0x0F`).
    pub fn new() -> Self {
        Self {
            graphics_pipeline: None,
            compute_pipeline: None,
            graphics_root_signature: None,
            compute_root_signature: None,
            sample_mask: FULL_QUAD_SAMPLE_MASK,
            sample_mask_after_graphics_pso: false,
            depth_bounds: None,
            blend_factor: None,
            stencil_ref: None,
            primitive_topology: None,
            index_buffer: None,
            vertex_buffers: [None; MAX_VERTEX_BUFFERS],
            vertex_buffer_mask: 0,
            render_targets: [ZERO_RTV; MAX_RENDER_TARGETS],
            render_target_count: 0,
            dsv: None,
            render_targets_bound: false,
            viewports: [ZERO_VIEWPORT; MAX_VIEWPORTS],
            viewport_count: 0,
            scissors: [ZERO_SCISSOR; MAX_SCISSORS],
            scissor_count: 0,
            graphics_root_dwords: [0; MAX_ROOT_DWORDS],
            graphics_root_mask: 0,
            compute_root_dwords: [0; MAX_ROOT_DWORDS],
            compute_root_mask: 0,
            descriptor_heaps: DescriptorHeapsBinding::default(),
            descriptor_heaps_bound: false,
            predication: None,
            active_queries: SmallVec::new(),
        }
    }

    /// Resets all tracked state to D3D12-X list-reset defaults while retaining `active_queries`
    /// allocation capacity.
    pub fn reset(&mut self) {
        self.graphics_pipeline = None;
        self.compute_pipeline = None;
        self.graphics_root_signature = None;
        self.compute_root_signature = None;
        self.sample_mask = FULL_QUAD_SAMPLE_MASK;
        self.sample_mask_after_graphics_pso = false;
        self.depth_bounds = None;
        self.blend_factor = None;
        self.stencil_ref = None;
        self.primitive_topology = None;
        self.index_buffer = None;
        self.vertex_buffers = [None; MAX_VERTEX_BUFFERS];
        self.vertex_buffer_mask = 0;
        self.render_target_count = 0;
        self.dsv = None;
        self.render_targets_bound = false;
        self.viewport_count = 0;
        self.scissor_count = 0;
        self.graphics_root_dwords.fill(0);
        self.graphics_root_mask = 0;
        self.compute_root_dwords.fill(0);
        self.compute_root_mask = 0;
        self.descriptor_heaps = DescriptorHeapsBinding::default();
        self.descriptor_heaps_bound = false;
        self.predication = None;
        self.active_queries.clear();
    }

    /// Currently bound graphics PSO, if any.
    #[inline]
    pub fn graphics_pipeline(&self) -> Option<PipelineId> {
        self.graphics_pipeline
    }

    /// Currently bound compute PSO, if any.
    #[inline]
    pub fn compute_pipeline(&self) -> Option<PipelineId> {
        self.compute_pipeline
    }

    /// Currently bound graphics root signature, if any.
    #[inline]
    pub fn graphics_root_signature(&self) -> Option<RootSignatureId> {
        self.graphics_root_signature
    }

    /// Currently bound compute root signature, if any.
    #[inline]
    pub fn compute_root_signature(&self) -> Option<RootSignatureId> {
        self.compute_root_signature
    }

    /// Active 4-bit 2x2 quad pixel mask (`0x0F` = all pixels kept).
    #[inline]
    pub fn sample_mask(&self) -> u8 {
        self.sample_mask
    }

    /// Returns `true` if `SetSampleMask` was issued after the most recent `SetGraphicsPipeline`.
    #[inline]
    pub fn sample_mask_after_graphics_pso(&self) -> bool {
        self.sample_mask_after_graphics_pso
    }

    /// Currently bound descriptor heaps (if `SetDescriptorHeaps` was called).
    #[inline]
    pub fn descriptor_heaps(&self) -> Option<DescriptorHeapsBinding> {
        self.descriptor_heaps_bound.then_some(self.descriptor_heaps)
    }

    /// Currently open queries.
    #[inline]
    pub fn active_queries(&self) -> &[ActiveQuery] {
        &self.active_queries
    }

    /// Applies `cmd` (resolving slice payloads from `arena`) to update the tracked state.
    pub fn apply(&mut self, cmd: &Command, arena: &CommandArena) {
        match *cmd {
            Command::SetGraphicsPipeline { pso } => {
                self.graphics_pipeline = Some(pso);
                // Xbox OMSetSampleMaskX contract: binding a graphics PSO restores its default
                // full sample mask (0x0F), clearing any previous OMSetSampleMaskX override.
                self.sample_mask = FULL_QUAD_SAMPLE_MASK;
                self.sample_mask_after_graphics_pso = false;
            }
            Command::SetComputePipeline { pso } => {
                // Binding a compute PSO preserves the active graphics sample mask.
                self.compute_pipeline = Some(pso);
            }
            Command::SetGraphicsRootSignature { root_sig } => {
                self.graphics_root_signature = (root_sig.0 != 0).then_some(root_sig);
            }
            Command::SetComputeRootSignature { root_sig } => {
                self.compute_root_signature = (root_sig.0 != 0).then_some(root_sig);
            }
            Command::SetSampleMask { quad_mask } => {
                self.sample_mask = quad_mask & FULL_QUAD_SAMPLE_MASK;
                self.sample_mask_after_graphics_pso = true;
            }
            Command::SetDepthBounds { min, max } => {
                self.depth_bounds = Some((min, max));
            }
            Command::SetBlendFactor { rgba } => {
                self.blend_factor = Some(rgba);
            }
            Command::SetStencilRef { reference } => {
                self.stencil_ref = Some(reference);
            }
            Command::SetPrimitiveTopology { topology } => {
                self.primitive_topology = Some(topology);
            }
            Command::SetIndexBuffer { view } => {
                self.index_buffer = Some(view);
            }
            Command::SetVertexBuffers { start_slot, views } => {
                let slice = arena.get(views);
                for (i, &view) in slice.iter().enumerate() {
                    if let Some(slot) = (start_slot as usize).checked_add(i)
                        && slot < MAX_VERTEX_BUFFERS
                    {
                        self.vertex_buffers[slot] = Some(view);
                        self.vertex_buffer_mask |= 1u32 << slot;
                    }
                }
            }
            Command::SetRenderTargets(binding_ref) => {
                let binding = arena.get_one(binding_ref);
                let rtvs = arena.get(binding.rtvs);
                let count = rtvs.len().min(MAX_RENDER_TARGETS);
                self.render_targets[..count].copy_from_slice(&rtvs[..count]);
                self.render_target_count = count as u8;
                self.dsv = binding.dsv;
                self.render_targets_bound = true;
            }
            Command::SetViewports { viewports } => {
                let slice = arena.get(viewports);
                let count = slice.len().min(MAX_VIEWPORTS);
                self.viewports[..count].copy_from_slice(&slice[..count]);
                self.viewport_count = count as u8;
            }
            Command::SetScissors { scissors } => {
                let slice = arena.get(scissors);
                let count = slice.len().min(MAX_SCISSORS);
                self.scissors[..count].copy_from_slice(&slice[..count]);
                self.scissor_count = count as u8;
            }
            Command::SetRootData {
                bind_point,
                offset_dwords,
                values,
            } => {
                let slice = arena.get(values);
                let (dst, mask) = match bind_point {
                    PipelineBindPoint::Graphics => (
                        &mut self.graphics_root_dwords,
                        &mut self.graphics_root_mask,
                    ),
                    PipelineBindPoint::Compute => {
                        (&mut self.compute_root_dwords, &mut self.compute_root_mask)
                    }
                };
                for (i, &word) in slice.iter().enumerate() {
                    if let Some(idx) = (offset_dwords as usize).checked_add(i)
                        && idx < MAX_ROOT_DWORDS
                    {
                        dst[idx] = word;
                        *mask |= 1u64 << idx;
                    }
                }
            }
            Command::SetDescriptorHeaps(heaps_ref) => {
                self.descriptor_heaps = *arena.get_one(heaps_ref);
                self.descriptor_heaps_bound = true;
            }
            Command::SetPredication { va, op } => {
                if va.is_null() {
                    self.predication = None;
                } else {
                    self.predication = Some((va, op));
                }
            }
            Command::BeginQuery { heap, kind, index } => {
                let query = ActiveQuery { heap, kind, index };
                if !self.active_queries.contains(&query) {
                    self.active_queries.push(query);
                }
            }
            Command::EndQuery { heap, kind, index } => {
                let query = ActiveQuery { heap, kind, index };
                if let Some(pos) = self.active_queries.iter().position(|q| *q == query) {
                    self.active_queries.remove(pos);
                }
            }
            _ => {}
        }
    }

    /// Captures a compact, arena-backed [`StateSnapshot`] with zero heap allocations.
    pub fn snapshot(&self, arena: &mut CommandArena) -> StateSnapshot {
        let render_targets = if self.render_target_count > 0 {
            arena.push_slice(&self.render_targets[..self.render_target_count as usize])
        } else {
            SliceRef::EMPTY
        };

        let viewports = if self.viewport_count > 0 {
            arena.push_slice(&self.viewports[..self.viewport_count as usize])
        } else {
            SliceRef::EMPTY
        };

        let scissors = if self.scissor_count > 0 {
            arena.push_slice(&self.scissors[..self.scissor_count as usize])
        } else {
            SliceRef::EMPTY
        };

        let mut vb_buf = [BoundVertexBuffer {
            slot: 0,
            view: VertexBufferView {
                va: GpuVa::NULL,
                size_bytes: 0,
                stride_bytes: 0,
            },
        }; MAX_VERTEX_BUFFERS];
        let mut vb_count = 0usize;
        if self.vertex_buffer_mask != 0 {
            for (slot, maybe_vb) in self.vertex_buffers.iter().enumerate() {
                if let Some(view) = *maybe_vb {
                    vb_buf[vb_count] = BoundVertexBuffer {
                        slot: slot as u32,
                        view,
                    };
                    vb_count += 1;
                }
            }
        }
        let vertex_buffers = arena.push_slice(&vb_buf[..vb_count]);

        let graphics_root_dwords = push_root_prefix(
            arena,
            &self.graphics_root_dwords,
            self.graphics_root_mask,
        );
        let compute_root_dwords =
            push_root_prefix(arena, &self.compute_root_dwords, self.compute_root_mask);
        let active_queries = arena.push_slice(&self.active_queries);

        StateSnapshot {
            graphics_pipeline: self.graphics_pipeline,
            compute_pipeline: self.compute_pipeline,
            graphics_root_signature: self.graphics_root_signature,
            compute_root_signature: self.compute_root_signature,
            sample_mask: self.sample_mask,
            sample_mask_after_graphics_pso: self.sample_mask_after_graphics_pso,
            depth_bounds: self.depth_bounds,
            blend_factor: self.blend_factor,
            stencil_ref: self.stencil_ref,
            primitive_topology: self.primitive_topology,
            index_buffer: self.index_buffer,
            vertex_buffers,
            render_targets,
            dsv: self.dsv,
            render_targets_bound: self.render_targets_bound,
            viewports,
            scissors,
            graphics_root_dwords,
            graphics_root_mask: self.graphics_root_mask,
            compute_root_dwords,
            compute_root_mask: self.compute_root_mask,
            descriptor_heaps: self.descriptor_heaps,
            descriptor_heaps_bound: self.descriptor_heaps_bound,
            predication: self.predication,
            active_queries,
        }
    }
}

fn push_root_prefix(
    arena: &mut CommandArena,
    dwords: &[u32; MAX_ROOT_DWORDS],
    mask: u64,
) -> SliceRef<u32> {
    if mask == 0 {
        return SliceRef::EMPTY;
    }
    let highest_len = 64 - mask.leading_zeros() as usize;
    arena.push_slice(&dwords[..highest_len])
}

/// Ordered state restoration item emitted by [`StateSnapshot::emit_restore_ops`] when resuming a
/// command stream after a mid-list `WaitValue` split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RestoreOp<'a> {
    SetDescriptorHeaps(DescriptorHeapsBinding),
    /// Always emitted BEFORE [`Self::SetSampleMask`] to preserve Xbox `OMSetSampleMaskX` ordering.
    SetGraphicsPipeline(PipelineId),
    /// Emitted strictly AFTER [`Self::SetGraphicsPipeline`] whenever a non-default or post-PSO
    /// sample mask is active.
    SetSampleMask(u8),
    SetComputePipeline(PipelineId),
    SetGraphicsRootSignature(RootSignatureId),
    SetComputeRootSignature(RootSignatureId),
    SetRootData {
        bind_point: PipelineBindPoint,
        offset_dwords: u32,
        values: &'a [u32],
    },
    SetRenderTargets {
        rtvs: &'a [RenderTargetView],
        dsv: Option<DepthStencilView>,
    },
    SetViewports(&'a [Viewport]),
    SetScissors(&'a [ScissorRect]),
    SetDepthBounds {
        min: f32,
        max: f32,
    },
    SetBlendFactor([f32; 4]),
    SetStencilRef(u32),
    SetPrimitiveTopology(PrimitiveTopology),
    SetIndexBuffer(IndexBufferView),
    SetVertexBuffer {
        slot: u32,
        view: VertexBufferView,
    },
    SetPredication {
        va: GpuVa,
        op: PredicationOp,
    },
    ResumeQuery(ActiveQuery),
}

/// Immutable, arena-backed snapshot of command-list dynamic state captured at a segment boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StateSnapshot {
    pub graphics_pipeline: Option<PipelineId>,
    pub compute_pipeline: Option<PipelineId>,
    pub graphics_root_signature: Option<RootSignatureId>,
    pub compute_root_signature: Option<RootSignatureId>,
    pub sample_mask: u8,
    pub sample_mask_after_graphics_pso: bool,
    pub depth_bounds: Option<(f32, f32)>,
    pub blend_factor: Option<[f32; 4]>,
    pub stencil_ref: Option<u32>,
    pub primitive_topology: Option<PrimitiveTopology>,
    pub index_buffer: Option<IndexBufferView>,
    pub vertex_buffers: SliceRef<BoundVertexBuffer>,
    pub render_targets: SliceRef<RenderTargetView>,
    pub dsv: Option<DepthStencilView>,
    pub render_targets_bound: bool,
    pub viewports: SliceRef<Viewport>,
    pub scissors: SliceRef<ScissorRect>,
    pub graphics_root_dwords: SliceRef<u32>,
    pub graphics_root_mask: u64,
    pub compute_root_dwords: SliceRef<u32>,
    pub compute_root_mask: u64,
    pub descriptor_heaps: DescriptorHeapsBinding,
    pub descriptor_heaps_bound: bool,
    pub predication: Option<(GpuVa, PredicationOp)>,
    pub active_queries: SliceRef<ActiveQuery>,
}

impl StateSnapshot {
    /// Reads a single graphics root dword if it was set in this snapshot.
    pub fn graphics_root_dword(&self, arena: &CommandArena, index: usize) -> Option<u32> {
        if index >= MAX_ROOT_DWORDS || (self.graphics_root_mask & (1u64 << index)) == 0 {
            return None;
        }
        arena.get(self.graphics_root_dwords).get(index).copied()
    }

    /// Reads a single compute root dword if it was set in this snapshot.
    pub fn compute_root_dword(&self, arena: &CommandArena, index: usize) -> Option<u32> {
        if index >= MAX_ROOT_DWORDS || (self.compute_root_mask & (1u64 << index)) == 0 {
            return None;
        }
        arena.get(self.compute_root_dwords).get(index).copied()
    }

    /// Returns the snapshotted render target views.
    #[inline]
    pub fn render_targets<'a>(&self, arena: &'a CommandArena) -> &'a [RenderTargetView] {
        arena.get(self.render_targets)
    }

    /// Returns the snapshotted viewports.
    #[inline]
    pub fn viewports<'a>(&self, arena: &'a CommandArena) -> &'a [Viewport] {
        arena.get(self.viewports)
    }

    /// Returns the snapshotted scissor rects.
    #[inline]
    pub fn scissors<'a>(&self, arena: &'a CommandArena) -> &'a [ScissorRect] {
        arena.get(self.scissors)
    }

    /// Returns the snapshotted bound vertex buffer slots.
    #[inline]
    pub fn vertex_buffers<'a>(&self, arena: &'a CommandArena) -> &'a [BoundVertexBuffer] {
        arena.get(self.vertex_buffers)
    }

    /// Returns the snapshotted active queries open across the split.
    #[inline]
    pub fn active_queries<'a>(&self, arena: &'a CommandArena) -> &'a [ActiveQuery] {
        arena.get(self.active_queries)
    }

    /// Emits all state restoration operations in replay-safe order, guaranteeing:
    /// - Descriptor heaps precede root data.
    /// - `SetGraphicsPipeline` strictly precedes `SetSampleMask` (so Xbox `OMSetSampleMaskX`
    ///   semantics are preserved exactly across segment boundaries).
    /// - `SetComputePipeline` is emitted without resetting `sample_mask`.
    /// - Active queries are resumed last once pipeline/target state is bound.
    pub fn emit_restore_ops<'a>(
        &self,
        arena: &'a CommandArena,
        mut emit: impl FnMut(RestoreOp<'a>),
    ) {
        if self.descriptor_heaps_bound {
            emit(RestoreOp::SetDescriptorHeaps(self.descriptor_heaps));
        }
        if let Some(pso) = self.graphics_pipeline {
            emit(RestoreOp::SetGraphicsPipeline(pso));
        }
        // Emit SetSampleMask strictly AFTER SetGraphicsPipeline whenever a custom mask is active
        // or was explicitly set after the graphics PSO.
        if self.sample_mask_after_graphics_pso || self.sample_mask != FULL_QUAD_SAMPLE_MASK {
            emit(RestoreOp::SetSampleMask(self.sample_mask));
        }
        if let Some(pso) = self.compute_pipeline {
            emit(RestoreOp::SetComputePipeline(pso));
        }
        if let Some(root_sig) = self.graphics_root_signature {
            emit(RestoreOp::SetGraphicsRootSignature(root_sig));
        }
        if let Some(root_sig) = self.compute_root_signature {
            emit(RestoreOp::SetComputeRootSignature(root_sig));
        }

        emit_root_runs(
            PipelineBindPoint::Graphics,
            arena.get(self.graphics_root_dwords),
            self.graphics_root_mask,
            &mut emit,
        );
        emit_root_runs(
            PipelineBindPoint::Compute,
            arena.get(self.compute_root_dwords),
            self.compute_root_mask,
            &mut emit,
        );

        if self.render_targets_bound {
            emit(RestoreOp::SetRenderTargets {
                rtvs: arena.get(self.render_targets),
                dsv: self.dsv,
            });
        }
        let vps = arena.get(self.viewports);
        if !vps.is_empty() {
            emit(RestoreOp::SetViewports(vps));
        }
        let scs = arena.get(self.scissors);
        if !scs.is_empty() {
            emit(RestoreOp::SetScissors(scs));
        }
        if let Some((min, max)) = self.depth_bounds {
            emit(RestoreOp::SetDepthBounds { min, max });
        }
        if let Some(rgba) = self.blend_factor {
            emit(RestoreOp::SetBlendFactor(rgba));
        }
        if let Some(reference) = self.stencil_ref {
            emit(RestoreOp::SetStencilRef(reference));
        }
        if let Some(topology) = self.primitive_topology {
            emit(RestoreOp::SetPrimitiveTopology(topology));
        }
        if let Some(ib) = self.index_buffer {
            emit(RestoreOp::SetIndexBuffer(ib));
        }
        for vb in arena.get(self.vertex_buffers) {
            emit(RestoreOp::SetVertexBuffer {
                slot: vb.slot,
                view: vb.view,
            });
        }
        if let Some((va, op)) = self.predication {
            emit(RestoreOp::SetPredication { va, op });
        }
        for &query in arena.get(self.active_queries) {
            emit(RestoreOp::ResumeQuery(query));
        }
    }
}

fn emit_root_runs<'a>(
    bind_point: PipelineBindPoint,
    dwords: &'a [u32],
    mask: u64,
    emit: &mut impl FnMut(RestoreOp<'a>),
) {
    let mut i = 0usize;
    while i < dwords.len() {
        if (mask & (1u64 << i)) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < dwords.len() && (mask & (1u64 << i)) != 0 {
            i += 1;
        }
        emit(RestoreOp::SetRootData {
            bind_point,
            offset_dwords: start as u32,
            values: &dwords[start..i],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_vs_compute_pso_sample_mask_lifecycle() {
        let mut arena = CommandArena::new();
        let mut state = TrackedState::new();

        // Starts at full quad mask 0x0F.
        assert_eq!(state.sample_mask(), 0x0F);
        assert!(!state.sample_mask_after_graphics_pso());

        // Graphics PSO -> SetSampleMask(0x5) activates masked state.
        state.apply(
            &Command::SetGraphicsPipeline { pso: PipelineId(1) },
            &arena,
        );
        assert_eq!(state.sample_mask(), 0x0F);

        state.apply(&Command::SetSampleMask { quad_mask: 0x5 }, &arena);
        assert_eq!(state.sample_mask(), 0x5);
        assert!(state.sample_mask_after_graphics_pso());

        // Compute PSO MUST preserve active sample mask.
        state.apply(
            &Command::SetComputePipeline {
                pso: PipelineId(100),
            },
            &arena,
        );
        assert_eq!(state.sample_mask(), 0x5);
        assert!(state.sample_mask_after_graphics_pso());

        let snap_after_cs = state.snapshot(&mut arena);
        let mut ops = Vec::new();
        snap_after_cs.emit_restore_ops(&arena, |op| ops.push(op));
        let gfx_pos = ops
            .iter()
            .position(|op| matches!(op, RestoreOp::SetGraphicsPipeline(PipelineId(1))))
            .expect("graphics PSO restored");
        let mask_pos = ops
            .iter()
            .position(|op| matches!(op, RestoreOp::SetSampleMask(0x5)))
            .expect("sample mask restored");
        assert!(
            gfx_pos < mask_pos,
            "SetGraphicsPipeline must be emitted strictly before SetSampleMask"
        );

        // Next Graphics PSO MUST reset sample mask back to 0x0F.
        state.apply(
            &Command::SetGraphicsPipeline { pso: PipelineId(2) },
            &arena,
        );
        assert_eq!(state.sample_mask(), 0x0F);
        assert!(!state.sample_mask_after_graphics_pso());

        let snap_after_gfx2 = state.snapshot(&mut arena);
        let mut ops2 = Vec::new();
        snap_after_gfx2.emit_restore_ops(&arena, |op| ops2.push(op));
        assert!(
            ops2.iter()
                .any(|op| matches!(op, RestoreOp::SetGraphicsPipeline(PipelineId(2))))
        );
        assert!(
            !ops2
                .iter()
                .any(|op| matches!(op, RestoreOp::SetSampleMask(_))),
            "reset graphics PSO should not emit stale SetSampleMask override"
        );
    }

    #[test]
    fn reset_zeroes_stale_root_dwords_in_snapshot_gaps() {
        let mut arena = CommandArena::new();
        let mut state = TrackedState::new();

        let vals = arena.push_slice(&[0xDEAD_BEEF, 0xCAFE_BABE]);
        state.apply(
            &Command::SetRootData {
                bind_point: PipelineBindPoint::Graphics,
                offset_dwords: 0,
                values: vals,
            },
            &arena,
        );

        state.reset();
        let vals2 = arena.push_slice(&[0x1234_5678]);
        state.apply(
            &Command::SetRootData {
                bind_point: PipelineBindPoint::Graphics,
                offset_dwords: 3,
                values: vals2,
            },
            &arena,
        );

        let snap = state.snapshot(&mut arena);
        assert_eq!(
            arena.get(snap.graphics_root_dwords),
            &[0, 0, 0, 0x1234_5678]
        );
        assert_eq!(snap.graphics_root_dword(&arena, 0), None);
        assert_eq!(snap.graphics_root_dword(&arena, 3), Some(0x1234_5678));
    }
}

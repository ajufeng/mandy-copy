//! Immutable [`RecordedCommandList`] snapshots, reusable [`CommandAllocator`], and
//! [`CommandRecorder`] with D3D12-X bundle replay.
//!
//! [`CommandRecorder::close`] produces an immutable `Arc<RecordedCommandList>` that can be
//! executed multiple times concurrently, survives title release-after-enqueue, and is isolated from
//! post-record caller mutations. Once all external `Arc` clones drop, [`CommandRecorder::reset`]
//! reclaims the underlying `Arc<RecordedCommandList>` and its [`CommandArena`] slabs in place
//! with **zero** heap allocations in steady state.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use smallvec::SmallVec;
use thiserror::Error;

use crate::allocator::{AllocatorStats, CommandAllocator};
use crate::arena::{ArenaStats, CommandArena, DEFAULT_SLAB_BYTES};
use crate::bundle::{descriptor_heaps_compatible, remap_bundle_command};
use crate::cmd::{Command, FULL_QUAD_SAMPLE_MASK, quad_pixels};
use crate::copy_clip::{CopyClipResult, clip_texture_copy_to_dest};
use crate::segment::{Segment, SegmentSplitter};
use crate::state::{StateSnapshot, TrackedState};
use crate::types::{
    BuildRaytracingAsDesc, ClearDepthStencilDesc, ClearDepthStencilFlags, ClearRenderTargetDesc,
    ClearUavFloatDesc, ClearUavUintDesc, CommandListType, CompareOp, CopyTextureRegionDesc,
    DebugMarkerKind, DepthStencilView, DescriptorHeapsBinding, DiscardRegion, DiscardRegionInput,
    DiscardResourceDesc, ExecuteIndirectDesc, GpuVa, IndexBufferView, IndirectRootArg,
    PipelineBindPoint, PipelineId, PipelineSyncFlags, PredicationOp, PrimitiveTopology,
    QueryHeapId, QueryKind, RaytracingGeometryInput, RenderTargetBinding, RenderTargetView,
    ResolveQueryDesc, ResolveSubresourceDesc, ResourceBarrier, ResourceId, ScissorRect,
    TextureCopyLocation, ValueSize, VertexBufferView, Viewport, WriteValueFlags,
};

static NEXT_RECORDING_GEN: AtomicU64 = AtomicU64::new(1);

fn next_recording_gen() -> u64 {
    NEXT_RECORDING_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Errors returned by command list recording, closing, resetting, or bundle execution.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum IrError {
    #[error("command recorder is closed; call reset() before recording")]
    ListClosed,
    #[error("command recorder is already closed")]
    ListAlreadyClosed,
    #[error("command is not permitted inside a bundle command list")]
    CommandDisallowedInBundle,
    #[error("execute_bundle requires a closed Bundle command list")]
    BundleOnlyOperation,
    #[error("nested execute_bundle calls are disallowed inside a bundle")]
    NestedBundleDisallowed,
    #[error("execute_bundle is only permitted on a Direct command list")]
    DirectListRequired,
    #[error("copy command lists cannot bind an initial pipeline state")]
    PipelineDisallowedOnCopyList,
    #[error("bundle descriptor heaps do not match parent command list descriptor heaps")]
    IncompatibleBundleDescriptorHeaps,
    #[error("bundle contained an invalid arena payload reference")]
    InvalidBundlePayload,
    #[error("command allocator still has {in_flight} in-flight recorded command list(s)")]
    AllocatorBusy { in_flight: usize },
}

/// Immutable, thread-safe snapshot of a recorded Xbox D3D12-X command list.
///
/// Returned inside `Arc<RecordedCommandList>` from [`CommandRecorder::close`]. May be executed
/// multiple times without re-recording and safely outlives its originating [`CommandRecorder`].
#[derive(Debug)]
pub struct RecordedCommandList {
    list_type: CommandListType,
    generation: u64,
    arena: CommandArena,
    commands: Vec<Command>,
    segments: SmallVec<[Segment; 2]>,
    final_state: Option<StateSnapshot>,
}

/// Alias emphasizing immutable snapshot semantics at submission boundaries.
pub type CommandListSnapshot = RecordedCommandList;

impl RecordedCommandList {
    pub(crate) fn with_slab_bytes(list_type: CommandListType, slab_bytes: usize) -> Self {
        Self {
            list_type,
            generation: next_recording_gen(),
            arena: CommandArena::with_slab_bytes(slab_bytes),
            commands: Vec::new(),
            segments: SmallVec::new(),
            final_state: None,
        }
    }

    pub(crate) fn clear_retaining_capacity(&mut self, list_type: CommandListType) {
        self.list_type = list_type;
        self.generation = next_recording_gen();
        self.arena.reset();
        self.commands.clear();
        self.segments.clear();
        self.final_state = None;
    }

    /// Returns the D3D12-X command list type (`Direct`, `Bundle`, `Compute`, or `Copy`).
    #[inline]
    pub const fn list_type(&self) -> CommandListType {
        self.list_type
    }

    /// Returns `true` if this snapshot was recorded as a `Bundle`.
    #[inline]
    pub const fn is_bundle(&self) -> bool {
        matches!(self.list_type, CommandListType::Bundle)
    }

    /// Returns the monotonic generation ID assigned when this recording began.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the arena storing all slice and out-of-line command payloads for this snapshot.
    #[inline]
    pub fn arena(&self) -> &CommandArena {
        &self.arena
    }

    /// Returns the complete flat recorded command stream (including any `WaitValue` commands).
    #[inline]
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// Returns the executable segments partitioned at `WaitValue` boundaries.
    #[inline]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Returns the command slice belonging to `segment`.
    #[inline]
    pub fn segment_commands(&self, segment: &Segment) -> &[Command] {
        &self.commands[segment.command_range()]
    }

    /// Returns `true` if this list contains one or more `WaitValue` gates / mid-list splits.
    #[inline]
    pub fn has_wait_splits(&self) -> bool {
        self.segments.len() > 1 || self.segments.first().is_some_and(|s| s.entry_wait.is_some())
    }

    /// Returns the state snapshot at the end of the recorded list.
    #[inline]
    pub fn final_state(&self) -> Option<&StateSnapshot> {
        self.final_state.as_ref()
    }

    /// Returns payload arena capacity and slab-growth statistics.
    #[inline]
    pub fn arena_stats(&self) -> ArenaStats {
        self.arena.stats()
    }
}

/// Stateful Xbox D3D12-X command list recorder producing immutable `Arc<RecordedCommandList>`
/// snapshots with built-in state tracking and `WaitValue` segment splitting.
#[derive(Debug)]
pub struct CommandRecorder {
    allocator: CommandAllocator,
    active: Option<Arc<RecordedCommandList>>,
    state: TrackedState,
    splitter: SegmentSplitter,
}

impl CommandRecorder {
    /// Creates an open recorder for `list_type` with default 64 KiB arena slabs.
    pub fn new(list_type: CommandListType) -> Self {
        Self::with_slab_bytes(list_type, DEFAULT_SLAB_BYTES)
    }

    /// Creates an open recorder for `list_type` with a custom slab size in bytes.
    pub fn with_slab_bytes(list_type: CommandListType, slab_bytes: usize) -> Self {
        Self::from_allocator(CommandAllocator::with_slab_bytes(list_type, slab_bytes))
    }

    /// Creates an open recorder backed by an existing [`CommandAllocator`].
    pub fn from_allocator(mut allocator: CommandAllocator) -> Self {
        let active = allocator.acquire();
        Self {
            allocator,
            active: Some(active),
            state: TrackedState::new(),
            splitter: SegmentSplitter::new(),
        }
    }

    /// Creates an open recorder configured for a D3D12-X `Bundle`.
    pub fn new_bundle() -> Self {
        Self::new(CommandListType::Bundle)
    }

    /// Consumes the recorder and returns its underlying [`CommandAllocator`] (retaining its
    /// pooled slabs for reuse by another recorder).
    pub fn into_allocator(mut self) -> CommandAllocator {
        if let Some(open) = self.active.take() {
            self.allocator.return_closed(open);
        }
        self.allocator
    }

    /// Returns a reference to the underlying [`CommandAllocator`].
    #[inline]
    pub fn allocator(&self) -> &CommandAllocator {
        &self.allocator
    }

    /// Returns a mutable reference to the underlying [`CommandAllocator`].
    #[inline]
    pub fn allocator_mut(&mut self) -> &mut CommandAllocator {
        &mut self.allocator
    }

    /// Returns the command list type of this recorder.
    #[inline]
    pub const fn list_type(&self) -> CommandListType {
        self.allocator.list_type()
    }

    /// Returns `true` if the recorder is currently open for recording.
    #[inline]
    pub fn is_open(&self) -> bool {
        self.active.is_some()
    }

    /// Returns a read-only view of the live tracked dynamic state.
    #[inline]
    pub fn state(&self) -> &TrackedState {
        &self.state
    }

    /// Returns allocator recycling and pool statistics.
    #[inline]
    pub fn allocator_stats(&self) -> AllocatorStats {
        self.allocator.stats()
    }

    /// Closes the current recording and returns an immutable `Arc<RecordedCommandList>`.
    ///
    /// The returned snapshot can be executed multiple times safely and survives even if this
    /// recorder is subsequently reset or dropped.
    pub fn close(&mut self) -> Result<Arc<RecordedCommandList>, IrError> {
        let mut active = self.active.take().ok_or(IrError::ListAlreadyClosed)?;
        {
            let list = Arc::get_mut(&mut active)
                .expect("active recording Arc must remain uniquely owned until close()");
            self.splitter.finish(list.commands.len(), &mut list.segments);
            list.final_state = Some(self.state.snapshot(&mut list.arena));
        }
        let snapshot = Arc::clone(&active);
        self.allocator.return_closed(active);
        Ok(snapshot)
    }

    /// Resets the recorder for a new command stream.
    ///
    /// Reuses a retired `Arc<RecordedCommandList>` and its arena slabs in place (**zero** heap
    /// allocations in steady state) while leaving any still-referenced prior snapshots untouched.
    pub fn reset(&mut self) -> Result<(), IrError> {
        self.reset_with_pipeline(None)
    }

    /// Resets the recorder and optionally binds an initial pipeline state (compute PSO on
    /// `Compute` lists, graphics PSO on `Direct`/`Bundle` lists).
    pub fn reset_with_pipeline(&mut self, initial_pso: Option<PipelineId>) -> Result<(), IrError> {
        if let Some(mut open) = self.active.take() {
            let list = Arc::get_mut(&mut open)
                .expect("active recording Arc must remain uniquely owned");
            list.clear_retaining_capacity(self.allocator.list_type());
            self.active = Some(open);
        } else {
            self.active = Some(self.allocator.acquire());
        }
        self.state.reset();
        self.splitter.reset();
        if let Some(pso) = initial_pso {
            match self.allocator.list_type() {
                CommandListType::Compute => self.set_compute_pipeline(pso)?,
                CommandListType::Copy => return Err(IrError::PipelineDisallowedOnCopyList),
                CommandListType::Direct | CommandListType::Bundle => {
                    self.set_graphics_pipeline(pso)?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn reject_in_bundle(&self) -> Result<(), IrError> {
        if self.allocator.list_type() == CommandListType::Bundle {
            Err(IrError::CommandDisallowedInBundle)
        } else {
            Ok(())
        }
    }

    fn active_mut(&mut self) -> Result<&mut RecordedCommandList, IrError> {
        let arc = self.active.as_mut().ok_or(IrError::ListClosed)?;
        Ok(Arc::get_mut(arc).expect("active recording Arc must remain uniquely owned"))
    }

    fn push_command(&mut self, cmd: Command) -> Result<(), IrError> {
        if self.allocator.list_type() == CommandListType::Bundle && !cmd.is_allowed_in_bundle() {
            return Err(IrError::CommandDisallowedInBundle);
        }
        let arc = self.active.as_mut().ok_or(IrError::ListClosed)?;
        let list = Arc::get_mut(arc).expect("active recording Arc must remain uniquely owned");
        let cmd_idx = list.commands.len();
        list.commands.push(cmd);
        let RecordedCommandList {
            arena,
            commands,
            segments,
            ..
        } = list;
        self.splitter
            .on_command(cmd_idx, &commands[cmd_idx], &mut self.state, arena, segments);
        Ok(())
    }

    // --- Draws & Dispatches ---

    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<(), IrError> {
        self.push_command(Command::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        })
    }

    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) -> Result<(), IrError> {
        self.push_command(Command::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        })
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), IrError> {
        self.push_command(Command::Dispatch { x, y, z })
    }

    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) -> Result<(), IrError> {
        self.push_command(Command::DispatchMesh { x, y, z })
    }

    pub fn execute_indirect(
        &mut self,
        mut desc: ExecuteIndirectDesc,
        root_args: &[IndirectRootArg],
    ) -> Result<(), IrError> {
        let list = self.active_mut()?;
        desc.root_args = list.arena.push_slice(root_args);
        let desc_ref = list.arena.push_one(desc);
        self.push_command(Command::ExecuteIndirect(desc_ref))
    }

    // --- Pipelines & Dynamic State ---

    /// Binds a graphics PSO and resets the tracked quad sample mask to `0x0F`.
    pub fn set_graphics_pipeline(&mut self, pso: PipelineId) -> Result<(), IrError> {
        self.push_command(Command::SetGraphicsPipeline { pso })
    }

    /// Binds a compute PSO while preserving the tracked graphics quad sample mask.
    pub fn set_compute_pipeline(&mut self, pso: PipelineId) -> Result<(), IrError> {
        self.push_command(Command::SetComputePipeline { pso })
    }

    /// Sets the 4-bit 2x2 quad pixel mask directly (masked to `0x0F`).
    pub fn set_sample_mask(&mut self, quad_mask: u8) -> Result<(), IrError> {
        self.push_command(Command::SetSampleMask {
            quad_mask: quad_mask & FULL_QUAD_SAMPLE_MASK,
        })
    }

    /// Sets the sample mask from a raw 64-bit Xbox `OMSetSampleMaskX` value via [`quad_pixels`].
    pub fn set_sample_mask_raw(&mut self, mask64: u64) -> Result<(), IrError> {
        self.set_sample_mask(quad_pixels(mask64))
    }

    pub fn set_depth_bounds(&mut self, min: f32, max: f32) -> Result<(), IrError> {
        self.push_command(Command::SetDepthBounds { min, max })
    }

    pub fn set_blend_factor(&mut self, rgba: [f32; 4]) -> Result<(), IrError> {
        self.push_command(Command::SetBlendFactor { rgba })
    }

    pub fn set_stencil_ref(&mut self, reference: u32) -> Result<(), IrError> {
        self.push_command(Command::SetStencilRef { reference })
    }

    pub fn set_viewports(&mut self, viewports: &[Viewport]) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let handle = self.active_mut()?.arena.push_slice(viewports);
        self.push_command(Command::SetViewports { viewports: handle })
    }

    pub fn set_scissors(&mut self, scissors: &[ScissorRect]) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let handle = self.active_mut()?.arena.push_slice(scissors);
        self.push_command(Command::SetScissors { scissors: handle })
    }

    pub fn set_primitive_topology(&mut self, topology: PrimitiveTopology) -> Result<(), IrError> {
        self.push_command(Command::SetPrimitiveTopology { topology })
    }

    pub fn set_index_buffer(&mut self, view: IndexBufferView) -> Result<(), IrError> {
        self.push_command(Command::SetIndexBuffer { view })
    }

    pub fn set_vertex_buffers(
        &mut self,
        start_slot: u32,
        views: &[VertexBufferView],
    ) -> Result<(), IrError> {
        let handle = self.active_mut()?.arena.push_slice(views);
        self.push_command(Command::SetVertexBuffers {
            start_slot,
            views: handle,
        })
    }

    pub fn set_render_targets(
        &mut self,
        rtvs: &[RenderTargetView],
        dsv: Option<DepthStencilView>,
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        let rtv_slice = list.arena.push_slice(rtvs);
        let binding_ref = list.arena.push_one(RenderTargetBinding {
            rtvs: rtv_slice,
            dsv,
        });
        self.push_command(Command::SetRenderTargets(binding_ref))
    }

    pub fn set_root_data(
        &mut self,
        bind_point: PipelineBindPoint,
        offset_dwords: u32,
        values: &[u32],
    ) -> Result<(), IrError> {
        let handle = self.active_mut()?.arena.push_slice(values);
        self.push_command(Command::SetRootData {
            bind_point,
            offset_dwords,
            values: handle,
        })
    }

    /// Convenience helper writing a 64-bit GPU VA into two consecutive root dwords (lo, hi).
    pub fn set_root_gpu_va(
        &mut self,
        bind_point: PipelineBindPoint,
        offset_dwords: u32,
        va: GpuVa,
    ) -> Result<(), IrError> {
        let words = [va.0 as u32, (va.0 >> 32) as u32];
        self.set_root_data(bind_point, offset_dwords, &words)
    }

    pub fn set_descriptor_heaps(
        &mut self,
        heaps: DescriptorHeapsBinding,
    ) -> Result<(), IrError> {
        let handle = self.active_mut()?.arena.push_one(heaps);
        self.push_command(Command::SetDescriptorHeaps(handle))
    }

    /// Sets 64-bit GPU VA predication (`va == GpuVa::NULL` disables predication).
    pub fn set_predication(&mut self, va: GpuVa, op: PredicationOp) -> Result<(), IrError> {
        let normalized_op = if va.is_null() {
            PredicationOp::EqualZero
        } else {
            op
        };
        self.push_command(Command::SetPredication {
            va,
            op: normalized_op,
        })
    }

    // --- Transfers & Clears ---

    pub fn copy_buffer_region(
        &mut self,
        dst_va: GpuVa,
        src_va: GpuVa,
        size_bytes: u64,
    ) -> Result<(), IrError> {
        self.push_command(Command::CopyBufferRegion {
            dst_va,
            src_va,
            size_bytes,
        })
    }

    /// Xbox `CopyMemoryToMemoryX` (slot 62 / older 60), overlap-safe BDA memory copy.
    pub fn copy_memory(
        &mut self,
        dst_va: GpuVa,
        src_va: GpuVa,
        size_bytes: u64,
    ) -> Result<(), IrError> {
        self.push_command(Command::CopyMemory {
            dst_va,
            src_va,
            size_bytes,
        })
    }

    /// Records `CopyTextureRegion` verbatim (used for buffer<->texture copies or `LEONIDA_COPY_CLIP=0`).
    pub fn copy_texture_region(&mut self, desc: CopyTextureRegionDesc) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let handle = self.active_mut()?.arena.push_one(desc);
        self.push_command(Command::CopyTextureRegion(handle))
    }

    /// Records `CopyTextureRegion` applying Round 9 `LEONIDA_COPY_CLIP` destination-mip clipping
    /// when both endpoints are texture subresources. Drops empty copies cleanly without emitting a
    /// command and returns the [`CopyClipResult`].
    pub fn copy_texture_region_clipped(
        &mut self,
        mut desc: CopyTextureRegionDesc,
    ) -> Result<CopyClipResult, IrError> {
        self.reject_in_bundle()?;
        let _ = self.active_mut()?;

        let clip = match (desc.dst, desc.src) {
            (
                TextureCopyLocation::Subresource {
                    subresource_index: dst_sub,
                    shape: dst_shape,
                    ..
                },
                TextureCopyLocation::Subresource {
                    subresource_index: src_sub,
                    shape: src_shape,
                    ..
                },
            ) => clip_texture_copy_to_dest(
                dst_shape,
                dst_sub,
                desc.dst_origin,
                src_shape,
                src_sub,
                desc.src_box,
            ),
            _ => CopyClipResult::Unchanged,
        };

        match clip {
            CopyClipResult::DroppedEmpty => Ok(CopyClipResult::DroppedEmpty),
            CopyClipResult::Unchanged => {
                self.copy_texture_region(desc)?;
                Ok(CopyClipResult::Unchanged)
            }
            CopyClipResult::Clipped(clipped_box) => {
                desc.src_box = Some(clipped_box);
                self.copy_texture_region(desc)?;
                Ok(CopyClipResult::Clipped(clipped_box))
            }
        }
    }

    pub fn copy_resource(&mut self, dst: ResourceId, src: ResourceId) -> Result<(), IrError> {
        self.push_command(Command::CopyResource { dst, src })
    }

    /// Xbox `ResolveSubresource` (console slot 19): resolves multisampled `src` into `dst`.
    pub fn resolve_subresource(&mut self, desc: ResolveSubresourceDesc) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let handle = self.active_mut()?.arena.push_one(desc);
        self.push_command(Command::ResolveSubresource(handle))
    }

    /// D3D12 `DiscardResource`: marks the entire resource (`region == None`) or a subresource /
    /// rect subset (`region == Some(...)`) as discardable.
    pub fn discard_resource(
        &mut self,
        resource: ResourceId,
        region: Option<DiscardRegionInput<'_>>,
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        let stored_region = region.map(|r| DiscardRegion {
            first_subresource: r.first_subresource,
            num_subresources: r.num_subresources,
            rects: list.arena.push_slice(r.rects),
        });
        let desc_ref = list.arena.push_one(DiscardResourceDesc {
            resource,
            region: stored_region,
        });
        self.push_command(Command::DiscardResource(desc_ref))
    }

    pub fn clear_render_target(
        &mut self,
        rtv: RenderTargetView,
        rgba: [f32; 4],
        rects: &[ScissorRect],
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        let rects_ref = list.arena.push_slice(rects);
        let desc_ref = list.arena.push_one(ClearRenderTargetDesc {
            rtv,
            rgba,
            rects: rects_ref,
        });
        self.push_command(Command::ClearRenderTarget(desc_ref))
    }

    pub fn clear_depth_stencil(
        &mut self,
        dsv: DepthStencilView,
        flags: ClearDepthStencilFlags,
        depth: f32,
        stencil: u8,
        rects: &[ScissorRect],
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        let rects_ref = list.arena.push_slice(rects);
        let desc_ref = list.arena.push_one(ClearDepthStencilDesc {
            dsv,
            flags,
            depth,
            stencil,
            rects: rects_ref,
        });
        self.push_command(Command::ClearDepthStencil(desc_ref))
    }

    pub fn clear_uav_uint(
        &mut self,
        resource: ResourceId,
        gpu_descriptor_va: GpuVa,
        cpu_descriptor_va: GpuVa,
        values: [u32; 4],
        rects: &[ScissorRect],
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        let rects_ref = list.arena.push_slice(rects);
        let desc_ref = list.arena.push_one(ClearUavUintDesc {
            resource,
            gpu_descriptor_va,
            cpu_descriptor_va,
            values,
            rects: rects_ref,
        });
        self.push_command(Command::ClearUavUint(desc_ref))
    }

    pub fn clear_uav_float(
        &mut self,
        resource: ResourceId,
        gpu_descriptor_va: GpuVa,
        cpu_descriptor_va: GpuVa,
        values: [f32; 4],
        rects: &[ScissorRect],
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        let rects_ref = list.arena.push_slice(rects);
        let desc_ref = list.arena.push_one(ClearUavFloatDesc {
            resource,
            gpu_descriptor_va,
            cpu_descriptor_va,
            values,
            rects: rects_ref,
        });
        self.push_command(Command::ClearUavFloat(desc_ref))
    }

    // --- Synchronization, Queries, Raytracing & Debug Markers ---

    pub fn resource_barriers(&mut self, barriers: &[ResourceBarrier]) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let handle = self.active_mut()?.arena.push_slice(barriers);
        self.push_command(Command::ResourceBarrier { barriers: handle })
    }

    /// Console pipeline sync (slots 131/132, older 129/130).
    pub fn global_pipeline_sync(&mut self, flags: PipelineSyncFlags) -> Result<(), IrError> {
        self.push_command(Command::GlobalPipelineSync { flags })
    }

    pub fn write_value(
        &mut self,
        va: GpuVa,
        value: u64,
        size: ValueSize,
        flags: WriteValueFlags,
    ) -> Result<(), IrError> {
        self.push_command(Command::WriteValue {
            va,
            value,
            size,
            flags,
        })
    }

    pub fn wait_value(
        &mut self,
        va: GpuVa,
        value: u64,
        mask: u64,
        op: CompareOp,
        size: ValueSize,
    ) -> Result<(), IrError> {
        self.push_command(Command::WaitValue {
            va,
            value,
            mask,
            op,
            size,
        })
    }

    pub fn begin_query(
        &mut self,
        heap: QueryHeapId,
        kind: QueryKind,
        index: u32,
    ) -> Result<(), IrError> {
        self.push_command(Command::BeginQuery { heap, kind, index })
    }

    pub fn end_query(
        &mut self,
        heap: QueryHeapId,
        kind: QueryKind,
        index: u32,
    ) -> Result<(), IrError> {
        self.push_command(Command::EndQuery { heap, kind, index })
    }

    pub fn resolve_query_data(&mut self, desc: ResolveQueryDesc) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let handle = self.active_mut()?.arena.push_one(desc);
        self.push_command(Command::ResolveQueryData(handle))
    }

    pub fn build_raytracing_as(
        &mut self,
        mut desc: BuildRaytracingAsDesc,
        inputs: &[RaytracingGeometryInput],
    ) -> Result<(), IrError> {
        self.reject_in_bundle()?;
        let list = self.active_mut()?;
        desc.inputs = list.arena.push_slice(inputs);
        let handle = list.arena.push_one(desc);
        self.push_command(Command::BuildRaytracingAs(handle))
    }

    pub fn debug_marker(
        &mut self,
        kind: DebugMarkerKind,
        color: u32,
        text: &str,
    ) -> Result<(), IrError> {
        let handle = self.active_mut()?.arena.push_str(text);
        self.push_command(Command::DebugMarker {
            kind,
            color,
            text: handle,
        })
    }

    // --- Bundle Replay ---

    /// Replays a closed [`CommandListType::Bundle`] into this parent `Direct` command stream,
    /// deep-copying all bundle payloads into this recorder's arena and enforcing D3D12-X rules:
    /// - Only permitted on [`CommandListType::Direct`] lists (rejects `Bundle`, `Compute`, `Copy`).
    /// - Any descriptor heap class bound by the bundle must already match the parent's bound heap
    ///   for that class; redundant `SetDescriptorHeaps` commands are skipped on replay so the
    ///   parent's other heap class is never clobbered.
    /// - All pipeline, sample-mask, root-data, topology, vertex/index buffer, blend-factor, and
    ///   stencil-ref updates from the bundle persist on the parent list.
    pub fn execute_bundle(&mut self, bundle: &RecordedCommandList) -> Result<(), IrError> {
        match self.allocator.list_type() {
            CommandListType::Direct => {}
            CommandListType::Bundle => return Err(IrError::NestedBundleDisallowed),
            CommandListType::Compute | CommandListType::Copy => {
                return Err(IrError::DirectListRequired);
            }
        }
        if !bundle.is_bundle() {
            return Err(IrError::BundleOnlyOperation);
        }
        if !self.is_open() {
            return Err(IrError::ListClosed);
        }

        // Validate every `SetDescriptorHeaps` in the bundle against the parent's currently bound
        // heaps (defaulting to empty when parent has bound none) before mutating parent state.
        let parent_heaps = self.state.descriptor_heaps().unwrap_or_default();
        for cmd in bundle.commands() {
            if let Command::SetDescriptorHeaps(heaps_ref) = *cmd {
                let bundle_heaps = *bundle
                    .arena()
                    .try_get_one(heaps_ref)
                    .ok_or(IrError::InvalidBundlePayload)?;
                if !descriptor_heaps_compatible(parent_heaps, bundle_heaps) {
                    return Err(IrError::IncompatibleBundleDescriptorHeaps);
                }
            }
        }

        for cmd in bundle.commands() {
            // Skip redundant `SetDescriptorHeaps` once validated so a bundle setting only one
            // heap class (e.g. CBV/SRV/UAV) never clobbers the parent's other heap class (Sampler).
            if matches!(cmd, Command::SetDescriptorHeaps(_)) {
                continue;
            }
            let remapped = {
                let list = self.active_mut()?;
                remap_bundle_command(*cmd, bundle.arena(), &mut list.arena)?
            };
            self.push_command(remapped)?;
        }
        Ok(())
    }
}

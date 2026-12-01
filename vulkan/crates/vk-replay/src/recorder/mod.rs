//! Core Command-IR Replay Engine (`ReplayContext`, `ReplayRecorder`, `ReplayedSegment`).

mod commands;
mod draws;

use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{PipelineLayoutTier, QueueRole, UnifiedPipelineLayout, VulkanDevice};
use vk_cmd_ir::{RecordedCommandList, RestoreOp, Segment};
use vk_scheduler::SubmitWork;

use crate::breadcrumbs::BreadcrumbTracker;
use crate::clears_queries::ClearQueryEngine;
use crate::copies::copy_clip_enabled;
use crate::error::ReplayError;
use crate::gpu_alloc::{
    DEFAULT_SCRATCH_CHUNK_BYTES, DEFAULT_TAIL_UBO_SLOTS, DeviceScratchPool, OwnedBdaBuffer,
    ScratchBatch, ScratchSlice, TailUboRing,
};
use crate::indirect::IndirectClampEngine;
use crate::predication::{ActivePredication, PredicateEngine};
use crate::rendering::{RenderingScope, RenderingScopeStats};
use crate::resources::{ImageLayoutOverlay, LayoutAccess, ReplayResourceTable};
use crate::scratch::EmitScratch;
use crate::state::{ReplayStateCache, StateCacheStats};
use crate::sync::{RecordedWriteValue, WriteValueEngine};
use crate::topology::{QuadIndexExpander, RectListComputeExpander};
use crate::xdxr::XdxrBuilder;

/// Cumulative replay telemetry for a replayed command-list segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayStats {
    pub commands_replayed: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub mesh_dispatches: u64,
    pub indirect_calls: u64,
    pub copies: u64,
    pub copies_clipped_dropped: u64,
    pub resolves: u64,
    pub discards: u64,
    pub clears: u64,
    pub barriers: u64,
    pub global_syncs: u64,
    pub write_values: u64,
    pub xdxr_builds: u64,
    pub indirect_args_synced: bool,
    pub rendering: RenderingScopeStats,
    pub state_cache: StateCacheStats,
}

/// Output produced by replaying a [`Segment`] into a `vk::CommandBuffer`.
///
/// Retain `scratch_batch` until the submission's timeline ticket completes; dropping it recycles
/// its device-local BDA scratch chunks back to [`DeviceScratchPool`].
pub struct ReplayedSegment {
    /// Device-local scratch allocations consumed by helper passes in this segment.
    pub scratch_batch: ScratchBatch,
    /// In-stream `WriteValue32/64` records emitted by this segment (for retirement CPU mirroring).
    pub recorded_writes: SmallVec<[RecordedWriteValue; 4]>,
    /// Inclusive breadcrumb sequence range `[first_seq, last_seq]` emitted for this segment.
    pub breadcrumb_range: Option<(u64, u64)>,
    /// Telemetry counters for this segment.
    pub stats: ReplayStats,
}

impl ReplayedSegment {
    /// Wraps `cmd` and an optional immutable `list` snapshot into a [`vk_scheduler::SubmitWork`]
    /// ready for `SchedulerHandle::submit`.
    pub fn into_submit_work(
        &self,
        cmd: vk::CommandBuffer,
        list: Option<Arc<RecordedCommandList>>,
    ) -> SubmitWork {
        let mut work = SubmitWork::from_command_buffer(cmd);
        work.recorded_list = list;
        work
    }
}

/// Immutable, lock-free shared (`Send + Sync`) device-level replay pipelines and subsystems.
///
/// Shared via `Arc<ReplayPipelines>` across all per-queue command recorders (`Direct`,
/// `AsyncCompute`, `AsyncCopy`, `Upload`, `SparseBind`) so concurrent multi-queue command-buffer
/// recording never serializes on internal pipelines, scratch pools, or breadcrumbs.
pub struct ReplayPipelines {
    device: Arc<VulkanDevice>,
    layout_tier: PipelineLayoutTier,
    scratch_pool: Arc<DeviceScratchPool>,
    pub xdxr: XdxrBuilder,
    pub indirect: IndirectClampEngine,
    pub quad_expander: QuadIndexExpander,
    pub rect_expander: RectListComputeExpander,
    pub predication: PredicateEngine,
    pub clears_queries: ClearQueryEngine,
    pub write_value: WriteValueEngine,
    pub breadcrumbs: BreadcrumbTracker,
    zero_page_vb: OwnedBdaBuffer,
    pub(super) copy_clip: AtomicBool,
}

impl ReplayPipelines {
    /// Initializes all 7 immutable Xbox GPU replay subsystems on `device` for `layout_tier`.
    pub fn new(
        device: Arc<VulkanDevice>,
        layout_tier: PipelineLayoutTier,
    ) -> Result<Self, ReplayError> {
        let scratch_pool = Arc::new(DeviceScratchPool::new(
            Arc::clone(&device),
            DEFAULT_SCRATCH_CHUNK_BYTES,
        ));
        let xdxr = XdxrBuilder::new(Arc::clone(&device))?;
        let indirect = IndirectClampEngine::new(Arc::clone(&device))?;
        let quad_expander = QuadIndexExpander::new(Arc::clone(&device))?;
        let rect_expander = RectListComputeExpander::new(Arc::clone(&device))?;
        let predication = PredicateEngine::new(Arc::clone(&device))?;
        let clears_queries = ClearQueryEngine::new(Arc::clone(&device))?;
        let write_value = WriteValueEngine::new(Arc::clone(&device))?;
        let breadcrumbs = BreadcrumbTracker::new(Arc::clone(&device))?;
        let mut zero_page_vb = OwnedBdaBuffer::new(
            Arc::clone(&device),
            4096,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        zero_page_vb.write_bytes(0, &[0u8; 4096])?;

        Ok(Self {
            device,
            layout_tier,
            scratch_pool,
            xdxr,
            indirect,
            quad_expander,
            rect_expander,
            predication,
            clears_queries,
            write_value,
            breadcrumbs,
            zero_page_vb,
            copy_clip: AtomicBool::new(copy_clip_enabled()),
        })
    }

    /// Allocates an independent per-queue Set 1 [`TailUboRing`] when `layout_tier` is
    /// [`PipelineLayoutTier::TailUbo128`] and `unified_layout` provides the Set 1 layout.
    pub fn create_tail_ubo_ring(
        &self,
        unified_layout: Option<&UnifiedPipelineLayout>,
    ) -> Result<Option<TailUboRing>, ReplayError> {
        match (self.layout_tier, unified_layout) {
            (PipelineLayoutTier::TailUbo128 { tail_ubo_stride }, Some(ul)) => {
                if let Some(set1_layout) = ul.set1_tail_ubo_layout() {
                    // SAFETY: `set1_layout` comes from `UnifiedPipelineLayout` created on `self.device`.
                    Ok(Some(unsafe {
                        TailUboRing::new(
                            Arc::clone(&self.device),
                            set1_layout,
                            tail_ubo_stride,
                            DEFAULT_TAIL_UBO_SLOTS,
                        )?
                    }))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    #[inline]
    pub fn layout_tier(&self) -> PipelineLayoutTier {
        self.layout_tier
    }

    #[inline]
    pub fn scratch_pool(&self) -> &Arc<DeviceScratchPool> {
        &self.scratch_pool
    }

    /// Returns the 4 KiB zero-initialized `VERTEX_BUFFER` used for PSO-declared unbound VB slots.
    #[inline]
    pub fn zero_page_vertex_buffer(&self) -> vk::Buffer {
        self.zero_page_vb.raw()
    }

    #[inline]
    pub fn copy_clip_enabled(&self) -> bool {
        self.copy_clip.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_copy_clip_enabled(&self, enabled: bool) {
        self.copy_clip.store(enabled, Ordering::Relaxed);
    }
}

/// Convenience single-owner replay context bundling [`Arc<ReplayPipelines>`] with a single
/// mutable Set 1 [`TailUboRing`].
pub struct ReplayContext {
    pipelines: Arc<ReplayPipelines>,
    pub(super) tail_ubo_ring: Option<TailUboRing>,
}

impl Deref for ReplayContext {
    type Target = ReplayPipelines;

    #[inline]
    fn deref(&self) -> &ReplayPipelines {
        &self.pipelines
    }
}

impl ReplayContext {
    /// Initializes all 7 Xbox GPU replay subsystems on `device` for `layout_tier`.
    ///
    /// Pass `unified_layout` when using [`PipelineLayoutTier::TailUbo128`] so the Set 1 Binding 0
    /// dynamic [`TailUboRing`] is allocated automatically.
    pub fn new(
        device: Arc<VulkanDevice>,
        layout_tier: PipelineLayoutTier,
        unified_layout: Option<&UnifiedPipelineLayout>,
    ) -> Result<Self, ReplayError> {
        let pipelines = Arc::new(ReplayPipelines::new(device, layout_tier)?);
        let tail_ubo_ring = pipelines.create_tail_ubo_ring(unified_layout)?;
        Ok(Self {
            pipelines,
            tail_ubo_ring,
        })
    }

    /// Returns the underlying shared immutable [`ReplayPipelines`].
    #[inline]
    pub fn pipelines(&self) -> &Arc<ReplayPipelines> {
        &self.pipelines
    }

    #[inline]
    pub fn tail_ubo_ring_mut(&mut self) -> Option<&mut TailUboRing> {
        self.tail_ubo_ring.as_mut()
    }

    /// Resets the Set 1 `TailUboRing` epoch counter once prior submissions using the ring have
    /// retired on the GPU timeline.
    #[inline]
    pub fn reset_tail_ubo_epoch(&mut self) {
        if let Some(ref mut ring) = self.tail_ubo_ring {
            ring.reset_epoch();
        }
    }
}

/// Reusable, zero-steady-state-allocation command-IR replay recorder.
///
/// Retains [`EmitScratch`], [`ReplayStateCache`], and [`RenderingScope`] across segments so
/// steady-state recording executes with zero per-draw heap allocations.
pub struct ReplayRecorder {
    pub(super) state: ReplayStateCache,
    pub(super) rendering: RenderingScope,
    pub(super) scratch: EmitScratch,
    pub(super) active_predication: Option<ActivePredication>,
    pub(super) indirect_args_synced: bool,
}

impl ReplayRecorder {
    /// Creates a reusable [`ReplayRecorder`] matching `layout_tier`.
    pub fn new(layout_tier: PipelineLayoutTier) -> Self {
        Self {
            state: ReplayStateCache::new(layout_tier),
            rendering: RenderingScope::new(),
            scratch: EmitScratch::new(),
            active_predication: None,
            indirect_args_synced: false,
        }
    }

    #[inline]
    pub fn state(&self) -> &ReplayStateCache {
        &self.state
    }

    #[inline]
    pub fn state_mut(&mut self) -> &mut ReplayStateCache {
        &mut self.state
    }

    #[inline]
    pub fn rendering(&self) -> &RenderingScope {
        &self.rendering
    }

    #[inline]
    pub fn scratch(&self) -> &EmitScratch {
        &self.scratch
    }

    /// Replays all commands in `segment` of `list` into `cmd` while holding only a shared
    /// `&ReplayResourceTable` read lock and immutable `&ReplayPipelines`, recording any image
    /// layout transitions into the caller's per-queue [`ImageLayoutOverlay`].
    ///
    /// # Safety
    /// `cmd` must be a valid primary `VkCommandBuffer` in the recording state (`vkBeginCommandBuffer`
    /// already called) on a queue compatible with `queue_role`, outside any render pass instance.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn replay_segment_shared(
        &mut self,
        pipelines: &ReplayPipelines,
        tail_ubo_ring: Option<&mut TailUboRing>,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        resources: &ReplayResourceTable,
        layout_overlay: &mut ImageLayoutOverlay,
        list: &RecordedCommandList,
        segment: &Segment,
    ) -> Result<ReplayedSegment, ReplayError> {
        let mut layouts = LayoutAccess::Overlay {
            base: resources,
            overlay: layout_overlay,
        };
        // SAFETY: Caller upholds `cmd` recording contract.
        unsafe {
            self.replay_segment_inner(
                pipelines,
                tail_ubo_ring,
                cmd,
                queue_role,
                resources,
                &mut layouts,
                list,
                segment,
            )
        }
    }

    /// Replays all commands in `segment` of `list` into `cmd`, restoring any `segment.entry_state`
    /// snapshot before executing segment commands and cleanly suspending dynamic rendering and
    /// conditional rendering before returning.
    ///
    /// # Safety
    /// `cmd` must be a valid primary `VkCommandBuffer` in the recording state (`vkBeginCommandBuffer`
    /// already called) on a queue compatible with `queue_role`, outside any render pass instance.
    pub unsafe fn replay_segment_into_raw_cmd(
        &mut self,
        ctx: &mut ReplayContext,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        resources: &mut ReplayResourceTable,
        list: &RecordedCommandList,
        segment: &Segment,
    ) -> Result<ReplayedSegment, ReplayError> {
        // Move `resources.layouts` out temporarily so `resources` can be borrowed immutably
        // while `layouts` is mutated directly with zero heap allocation, then restore it before
        // returning on both `Ok` and `Err`.
        let mut direct_layouts = std::mem::take(&mut resources.layouts);
        let mut layouts = LayoutAccess::Direct(&mut direct_layouts);
        // SAFETY: Caller upholds `cmd` recording contract.
        let res = unsafe {
            self.replay_segment_inner(
                &ctx.pipelines,
                ctx.tail_ubo_ring.as_mut(),
                cmd,
                queue_role,
                resources,
                &mut layouts,
                list,
                segment,
            )
        };
        resources.layouts = direct_layouts;
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn replay_segment_inner(
        &mut self,
        ctx: &ReplayPipelines,
        mut tail_ubo_ring: Option<&mut TailUboRing>,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        list: &RecordedCommandList,
        segment: &Segment,
    ) -> Result<ReplayedSegment, ReplayError> {
        self.state.reset();
        self.rendering.reset();
        self.scratch.clear_all();
        self.active_predication = None;
        self.indirect_args_synced = false;

        let mut scratch_batch = ctx.scratch_pool.begin_batch();
        let mut list_budget_slot: Option<ScratchSlice> = None;
        let mut recorded_writes: SmallVec<[RecordedWriteValue; 4]> = SmallVec::new();
        let mut stats = ReplayStats::default();
        let mut first_seq: Option<u64> = None;
        let mut last_seq: Option<u64> = None;
        let list_gen = list.generation();
        let arena = list.arena();

        // 1. Restore carried-forward dynamic state across mid-list `WaitValue` segment splits.
        if let Some(ref snapshot) = segment.entry_state {
            let mut restore_err: Option<ReplayError> = None;
            snapshot.emit_restore_ops(arena, |op| {
                if restore_err.is_some() {
                    return;
                }
                // SAFETY: `cmd` is recording outside dynamic rendering.
                if let Err(err) = unsafe {
                    self.apply_restore_op(ctx, cmd, resources, layouts, &mut scratch_batch, op)
                } {
                    restore_err = Some(err);
                }
            });
            if let Some(err) = restore_err {
                // SAFETY: Clean up any open conditional rendering scope before error return.
                unsafe { self.close_all_scopes(ctx, cmd, resources) };
                return Err(err);
            }
        }

        // 2. Replay every command in this segment.
        let cmds = list.segment_commands(segment);
        for (local_idx, cmd_ir) in cmds.iter().enumerate() {
            let cmd_index = (segment.command_start + local_idx) as u32;
            stats.commands_replayed += 1;

            // SAFETY: Caller guarantees `cmd` is in recording state.
            let step_res = unsafe {
                self.replay_one_command(
                    ctx,
                    tail_ubo_ring.as_deref_mut(),
                    cmd,
                    queue_role,
                    list_gen,
                    cmd_index,
                    resources,
                    layouts,
                    arena,
                    cmd_ir,
                    &mut scratch_batch,
                    &mut list_budget_slot,
                    &mut recorded_writes,
                    &mut stats,
                    &mut first_seq,
                    &mut last_seq,
                )
            };
            if let Err(err) = step_res {
                // SAFETY: Always close rendering & conditional scopes cleanly on error.
                unsafe { self.close_all_scopes(ctx, cmd, resources) };
                return Err(err);
            }
        }

        // 3. Flush any pending deferred clears that had no subsequent draw, then close all scopes.
        // SAFETY: `cmd` is still in recording state.
        let flush_res = unsafe {
            self.rendering.flush_pending_clears(
                &ctx.device,
                cmd,
                resources,
                layouts,
                &mut self.scratch,
            )
        };
        // SAFETY: `cmd` is still in recording state.
        unsafe { self.close_all_scopes(ctx, cmd, resources) };
        flush_res?;

        stats.indirect_args_synced = self.indirect_args_synced;
        stats.rendering = self.rendering.stats;
        stats.state_cache = self.state.stats;

        let breadcrumb_range = first_seq.zip(last_seq);
        Ok(ReplayedSegment {
            scratch_batch,
            recorded_writes,
            breadcrumb_range,
            stats,
        })
    }

    /// Replays every segment of `list` into `cmd` sequentially (convenience helper for lists
    /// without mid-list `WaitValue` splits).
    ///
    /// # Safety
    /// Same safety requirements as [`Self::replay_segment_into_raw_cmd`].
    pub unsafe fn replay_list_into_raw_cmd(
        &mut self,
        ctx: &mut ReplayContext,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        resources: &mut ReplayResourceTable,
        list: &RecordedCommandList,
    ) -> Result<SmallVec<[ReplayedSegment; 2]>, ReplayError> {
        let mut out = SmallVec::new();
        for seg in list.segments() {
            // SAFETY: Caller upholds `cmd` recording contract.
            let res = unsafe {
                self.replay_segment_into_raw_cmd(ctx, cmd, queue_role, resources, list, seg)?
            };
            out.push(res);
        }
        Ok(out)
    }

    unsafe fn close_all_scopes(
        &mut self,
        ctx: &ReplayPipelines,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
    ) {
        // SAFETY: Caller guarantees `cmd` is recording.
        unsafe {
            self.rendering.suspend(&ctx.device, cmd, resources);
            if let Some(ref mut pred) = self.active_predication {
                ctx.predication.end_scope(cmd, pred);
            }
        }
    }

    pub(super) unsafe fn suspend_for_non_rendering(
        &mut self,
        ctx: &ReplayPipelines,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        pause_predication: bool,
    ) -> Result<(), ReplayError> {
        // SAFETY: Caller guarantees `cmd` is recording. Any folded deferred clear is unpredicated
        // and precedes any active render pass, so flush it before suspending rendering and ending
        // conditional rendering (`VUID-vkCmdEndConditionalRenderingEXT-None-01987`).
        unsafe {
            self.rendering.flush_pending_clears(
                &ctx.device,
                cmd,
                resources,
                layouts,
                &mut self.scratch,
            )?;
            self.rendering.suspend(&ctx.device, cmd, resources);
            if pause_predication && let Some(ref mut pred) = self.active_predication {
                ctx.predication.end_scope(cmd, pred);
            }
        }
        Ok(())
    }

    pub(super) unsafe fn ensure_predication_open(
        &mut self,
        ctx: &ReplayPipelines,
        cmd: vk::CommandBuffer,
    ) {
        if let Some(ref mut pred) = self.active_predication {
            // SAFETY: Caller guarantees `cmd` is recording and predication is safe to open here.
            unsafe { ctx.predication.begin_scope(cmd, pred) };
        }
    }

    unsafe fn apply_restore_op(
        &mut self,
        ctx: &ReplayPipelines,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch_batch: &mut ScratchBatch,
        op: RestoreOp<'_>,
    ) -> Result<(), ReplayError> {
        match op {
            RestoreOp::SetDescriptorHeaps(_) => {}
            RestoreOp::SetGraphicsPipeline(pso) => self.state.set_graphics_pipeline(pso),
            RestoreOp::SetSampleMask(mask) => self.state.set_sample_mask(mask),
            RestoreOp::SetComputePipeline(pso) => self.state.set_compute_pipeline(pso),
            RestoreOp::SetGraphicsRootSignature(root_sig) => {
                self.state.set_graphics_root_signature(root_sig);
            }
            RestoreOp::SetComputeRootSignature(root_sig) => {
                self.state.set_compute_root_signature(root_sig);
            }
            RestoreOp::SetRootData {
                bind_point,
                offset_dwords,
                values,
            } => self.state.set_root_data(bind_point, offset_dwords, values),
            RestoreOp::SetRenderTargets { rtvs, dsv } => {
                // SAFETY: `cmd` is recording outside dynamic rendering.
                unsafe {
                    self.rendering.set_render_targets(
                        &ctx.device,
                        cmd,
                        resources,
                        layouts,
                        &mut self.scratch,
                        rtvs,
                        dsv,
                    )?;
                }
            }
            RestoreOp::SetViewports(vps) => self.state.set_viewports(vps),
            RestoreOp::SetScissors(scs) => self.state.set_scissors(scs),
            RestoreOp::SetDepthBounds { min, max } => self.state.set_depth_bounds(min, max),
            RestoreOp::SetBlendFactor(rgba) => self.state.set_blend_factor(rgba),
            RestoreOp::SetStencilRef(r) => self.state.set_stencil_ref(r),
            RestoreOp::SetFrontAndBackStencilRef { front, back } => {
                self.state.set_front_and_back_stencil_ref(front, back);
            }
            RestoreOp::SetPrimitiveTopology(t) => self.state.set_topology(t),
            RestoreOp::SetIndexBuffer(ib) => self.state.set_index_buffer(ib),
            RestoreOp::SetVertexBuffer { slot, view } => {
                self.state.set_vertex_buffers(slot, &[view]);
            }
            RestoreOp::SetPredication { va, op } => {
                // SAFETY: `cmd` is outside dynamic rendering and conditional rendering.
                let captured = unsafe {
                    ctx.predication
                        .capture_predicate(cmd, resources, scratch_batch, va, op)?
                };
                self.state.invalidate_compute_emitted();
                self.active_predication = Some(captured);
            }
            RestoreOp::ResumeQuery(q) => {
                // SAFETY: `cmd` is recording.
                unsafe {
                    ctx.clears_queries.record_begin_query(
                        cmd,
                        resources,
                        &mut self.rendering,
                        q.heap,
                        q.kind,
                        q.index,
                    )?;
                }
            }
        }
        Ok(())
    }

}

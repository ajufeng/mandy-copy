//! Live Unified-Memory `SparseArena` + `vkQueueBindSparse` + `SnapshotDelta` Uploads +
//! Dual-Home Descriptor Filtering + `GpuWriteBackQueue` Readbacks (`MEM-01`, `MEM-02`, `MEM-03`).

pub mod arena;
pub mod backing_pool;
pub mod readback;
pub mod uploads;

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::{DescriptorFilterEngine, FilteredHeapSpan, QueueRole, VulkanDevice};
use vk_cmd_ir::{PipelineId, RecordedCommandList, Segment};
use vk_memory::{
    AddressSpace, ArenaAddressingKind, FrameHandle, MemoryBackingKind, PAGE_SIZE, PhysFrameId,
    SubmissionSnapshot,
};
use vk_replay::ReplayBufferBinding;
use vk_scheduler::{QueueTicket, SchedulerHandle};

use crate::error::BridgeError;
use crate::sparse_bridge::arena::LiveSparseArena;
use crate::sparse_bridge::backing_pool::{LiveBackingPool, LiveRingBuffer, PreparedSparseBindBatch};
use crate::sparse_bridge::readback::{
    GpuWriteBackQueue, PreparedReadbackCopy, WriteBackRange, WriteBackSource, WriteBackStats,
    record_readback_copies,
};
use crate::sparse_bridge::uploads::{
    PreparedUploadBatch, collect_address_space_dirty_vas, collect_dirty_page_vas,
    plan_delta_uploads, plan_filtered_descriptor_patch, record_upload_batch,
    resolve_pending_slot_zeros,
};

/// Cumulative telemetry snapshot exported by [`LiveSparseBridge::stats`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseBridgeStats {
    pub arena_kind: ArenaAddressingKind,
    pub backing_kind: MemoryBackingKind,
    pub aperture_bytes: u64,
    pub heap_base: u64,
    pub chunk_count: usize,
    pub active_backing_units: usize,
    pub active_backing_slots: usize,
    pub sparse_binds_submitted: u64,
    pub sparse_unbinds_submitted: u64,
    pub direct_upload_bytes: u64,
    pub staged_upload_bytes: u64,
    pub descriptor_patches_applied: u64,
    pub filtered_heaps_registered: u64,
    pub writeback: WriteBackStats,
}

/// Prepared per-submission sparse-sync state consumed during segment command-buffer recording.
pub struct PreparedSubmissionSync {
    pub upload_batch: PreparedUploadBatch,
    pub touched_frames: Vec<PhysFrameId>,
    pub dirty_page_vas: Vec<u64>,
    pub bridge_timeline: u64,
}

/// Pre-planned post-segment GPU-to-CPU readback copies recorded inside `qpool` without locks.
#[derive(Default)]
pub struct PreparedReadbackBatch {
    pub readback_buffer: Option<vk::Buffer>,
    pub copies: Vec<PreparedReadbackCopy>,
}

struct TrackedOverflowBuffer {
    timeline: u64,
    /// Per-submission `(role, dispatched_ticket)` allowing immediate out-of-order destruction
    /// when a submission retires even while an unrelated earlier gate is still parked.
    ticket: Option<(QueueRole, Arc<AtomicU64>)>,
    buffer: LiveRingBuffer,
}

struct SparseBridgeInner {
    arena: LiveSparseArena,
    pool: LiveBackingPool,
    filter: DescriptorFilterEngine,
    writeback: GpuWriteBackQueue,
    next_bridge_timeline: u64,
    /// Timelines allocated in `prepare_submission` that have not yet been handed to
    /// `track_submission_ticket` or `abort_submission` (prevents concurrent threads from
    /// prematurely reclaiming an actively-recording submission's staging/overflow buffers).
    preparing_timelines: FxHashSet<u64>,
    /// Timelines currently preparing that actually allocated bytes from the persistent `StagingRing`.
    preparing_ring_timelines: FxHashSet<u64>,
    /// `(bridge_timeline, role, dispatched_ticket, pins_staging_ring)`.
    in_flight_timelines: VecDeque<(u64, QueueRole, Arc<AtomicU64>, bool)>,
    overflow_staging: VecDeque<TrackedOverflowBuffer>,
    /// Frames & filtered-heap page VAs whose GPU zero-fills were scheduled in a preparing
    /// submission; restored if the submission aborts before `scheduler.submit()`.
    pending_zero_by_timeline: FxHashMap<u64, (Vec<FrameHandle>, Vec<u64>)>,
    direct_upload_bytes: u64,
    staged_upload_bytes: u64,
    descriptor_patches_applied: u64,
}

impl SparseBridgeInner {
    /// Returns `true` if any Vulkan submission is actively running on GPU or currently recording.
    ///
    /// Parked gate entries (`dispatched_ticket == 0`) have not been submitted to Vulkan yet and
    /// will run strictly after any host-coherent direct writes flushed prior to their submission,
    /// so they do not force unrelated queues off the `RebarHostSparse` direct-write fast path.
    #[inline]
    fn has_active_gpu_work(&self) -> bool {
        !self.preparing_timelines.is_empty()
            || self
                .in_flight_timelines
                .iter()
                .any(|(_, _, cell, _)| cell.load(Ordering::Acquire) > 0)
    }
}

/// Thread-safe coordinator owning the live sparse BDA arena, 32 MiB backing units,
/// `StagingRing` / `ReadbackRing`, dual-home filtered descriptor alias engine, and
/// [`GpuWriteBackQueue`].
///
/// Lock discipline (strictly acyclic):
/// - `sparse_bind_lock` (outermost): serializes `AddressSpace::drain_mapping_deltas_up_to ->
///   build_sparse_batch -> submit_sparse -> bound_pages.write()` and filtered-heap binds.
/// - `bridge.inner`: NEVER held across `AddressSpace` L3/L5/L6 calls, `resolve_tsharp` /
///   `BridgeDescriptorManager` / `qpool` calls, or blocking `vk-scheduler` awaits.
pub struct LiveSparseBridge {
    device: Arc<VulkanDevice>,
    address_space: Arc<AddressSpace>,
    scheduler: SchedulerHandle,
    heap_base: u64,
    aperture_bytes: u64,
    arena_kind: ArenaAddressingKind,
    backing_kind: MemoryBackingKind,
    bound_pages: Arc<RwLock<FxHashSet<u64>>>,
    sparse_bind_lock: Mutex<()>,
    inner: Mutex<SparseBridgeInner>,
    destroyed: AtomicBool,
}

impl LiveSparseBridge {
    /// Creates the live capability-probed sparse arena and backing pool on `device`.
    pub fn new(
        device: Arc<VulkanDevice>,
        address_space: Arc<AddressSpace>,
        scheduler: SchedulerHandle,
        forced_backing: Option<MemoryBackingKind>,
        forced_arena: Option<ArenaAddressingKind>,
    ) -> Result<Self, BridgeError> {
        let mut arena = LiveSparseArena::new(&device, forced_arena)?;
        if let Err(err) = arena.init_internal_scratch(&device, &scheduler) {
            tracing::debug!(error = %err, "internal arena scratch region unavailable; using dedicated scratch pool");
        }
        let heap_base = arena.heap_base();
        let aperture_bytes = arena.aperture_bytes();
        let arena_kind = arena.kind();
        let capture_replay = arena.capture_replay();
        let pool = LiveBackingPool::new(Arc::clone(&device), forced_backing, capture_replay)?;
        let backing_kind = pool.strategy.kind();

        tracing::info!(
            ?arena_kind,
            ?backing_kind,
            heap_base = format_args!("{heap_base:#x}"),
            aperture_gib = aperture_bytes / (1024 * 1024 * 1024),
            chunks = arena.chunk_count(),
            "mounted LiveSparseBridge unified-memory arena"
        );

        Ok(Self {
            device,
            address_space,
            scheduler,
            heap_base,
            aperture_bytes,
            arena_kind,
            backing_kind,
            bound_pages: Arc::new(RwLock::new(FxHashSet::default())),
            sparse_bind_lock: Mutex::new(()),
            inner: Mutex::new(SparseBridgeInner {
                arena,
                pool,
                filter: DescriptorFilterEngine::new(),
                writeback: GpuWriteBackQueue::default(),
                next_bridge_timeline: 1,
                preparing_timelines: FxHashSet::default(),
                preparing_ring_timelines: FxHashSet::default(),
                in_flight_timelines: VecDeque::new(),
                overflow_staging: VecDeque::new(),
                pending_zero_by_timeline: FxHashMap::default(),
                direct_upload_bytes: 0,
                staged_upload_bytes: 0,
                descriptor_patches_applied: 0,
            }),
            destroyed: AtomicBool::new(false),
        })
    }

    #[inline]
    pub fn heap_base(&self) -> u64 {
        self.heap_base
    }

    #[inline]
    pub fn aperture_bytes(&self) -> u64 {
        self.aperture_bytes
    }

    #[inline]
    pub fn arena_kind(&self) -> ArenaAddressingKind {
        self.arena_kind
    }

    #[inline]
    pub fn backing_kind(&self) -> MemoryBackingKind {
        self.backing_kind
    }

    /// Returns all chunk bindings for [`vk_replay::ReplayResourceTable::set_sparse_arena_chunks`].
    pub fn replay_arena_bindings(&self) -> Vec<ReplayBufferBinding> {
        self.inner.lock().arena.replay_bindings()
    }

    /// Returns the arena-backed internal replay scratch slices (positive guest-relative VAs).
    pub fn internal_scratch_slices(&self) -> Vec<vk_replay::ScratchSlice> {
        self.inner.lock().arena.internal_scratch_slices().to_vec()
    }

    /// Returns a shared handle to the set of 64 KiB page-aligned guest VAs currently bound in the
    /// live sparse arena (installed into `ReplayResourceTable::set_bound_sparse_pages`).
    pub fn bound_pages_handle(&self) -> Arc<RwLock<FxHashSet<u64>>> {
        Arc::clone(&self.bound_pages)
    }

    /// Returns cumulative bridge telemetry.
    pub fn stats(&self) -> SparseBridgeStats {
        let g = self.inner.lock();
        let bstats = g.pool.strategy.stats();
        SparseBridgeStats {
            arena_kind: self.arena_kind,
            backing_kind: self.backing_kind,
            aperture_bytes: self.aperture_bytes,
            heap_base: self.heap_base,
            chunk_count: g.arena.chunk_count(),
            active_backing_units: g.pool.units.len(),
            active_backing_slots: bstats.active_slots,
            sparse_binds_submitted: g.pool.sparse_binds_submitted,
            sparse_unbinds_submitted: g.pool.sparse_unbinds_submitted,
            direct_upload_bytes: g.direct_upload_bytes,
            staged_upload_bytes: g.staged_upload_bytes,
            descriptor_patches_applied: g.descriptor_patches_applied,
            filtered_heaps_registered: g.filter.stats().heaps_registered,
            writeback: g.writeback.stats,
        }
    }

    fn apply_bound_page_updates(&self, updates: &[(u64, bool)]) {
        if updates.is_empty() {
            return;
        }
        let mut bp = self.bound_pages.write();
        for &(va, is_bind) in updates {
            let page_va = va & !(PAGE_SIZE - 1);
            if is_bind {
                bp.insert(page_va);
            } else {
                bp.remove(&page_va);
            }
        }
    }

    /// Registers a shader-visible descriptor heap for dual-home `< 4 GiB` filtered aliasing
    /// (plus 64 MiB unbound sparse guard tail) and submits its sparse bindings immediately.
    pub fn register_filtered_descriptor_heap(
        &self,
        raw_guest_va: u64,
        byte_len: u64,
    ) -> Result<Option<FilteredHeapSpan>, BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let _bind_guard = self.sparse_bind_lock.lock();
        let (span, prepared) = {
            let mut g = self.inner.lock();
            let Some(span) = g.filter.register_heap(raw_guest_va, byte_len) else {
                return Ok(None);
            };
            let g_ref = &mut *g;
            let prepared = g_ref.pool.bind_filtered_heap_pages(&g_ref.arena, span)?;
            (span, prepared)
        };
        if !prepared.batch.ops.is_empty() {
            // SAFETY: All sparse chunk `VkBuffer`s and 32 MiB `VkDeviceMemory` handles are owned by
            // `LiveSparseBridge` and live until `destroy_resources()` runs after `QueueScheduler` shutdown.
            let receipt = unsafe { self.scheduler.submit_sparse(prepared.batch) }?;
            let _ = receipt.wait()?;
            self.apply_bound_page_updates(&prepared.page_updates);
        }
        Ok(Some(span))
    }

    /// Translates a guest descriptor VA to its `< 4 GiB` filtered-alias VA, if registered.
    pub fn filtered_va_for_raw(&self, raw_va: u64) -> Option<u64> {
        self.inner.lock().filter.filtered_va_for_raw(raw_va)
    }

    /// Applies an explicit filtered descriptor-heap sync (e.g., from `CreatePlacedSRV` or direct
    /// guest descriptor write) and returns any GPU patches that must be uploaded before dispatch.
    ///
    /// Resolves candidate GFX10 `T#` slots strictly **outside** `bridge.inner` to preserve acyclic
    /// lock order with `BridgeDescriptorManager` / `LiveVulkanSubmitter::queue_pools`.
    pub fn sync_filtered_descriptor_slice(
        &self,
        raw_va: u64,
        raw_bytes: &[u8],
        mut resolve_tsharp: impl FnMut(u64, [u32; 8]) -> Option<u32>,
    ) -> Result<PreparedUploadBatch, BridgeError> {
        let candidates = self
            .inner
            .lock()
            .filter
            .collect_candidate_tsharps(raw_va, raw_bytes);
        let mut resolved: FxHashMap<u64, u32> = FxHashMap::default();
        for (slot_va, words) in candidates {
            if let Some(tag) = resolve_tsharp(slot_va, words) {
                resolved.insert(slot_va, tag);
            }
        }

        let mut g = self.inner.lock();
        self.reclaim_completed_locked(&mut g);
        let any_gpu_in_flight = g.has_active_gpu_work();
        let patches = g
            .filter
            .sync_raw_slice(raw_va, raw_bytes, |slot_va, _| resolved.get(&slot_va).copied());
        let mut batch = PreparedUploadBatch::default();
        if patches.is_empty() {
            return Ok(batch);
        }
        let timeline = g.next_bridge_timeline;
        g.next_bridge_timeline += 1;
        let g_ref = &mut *g;
        for patch in patches {
            plan_filtered_descriptor_patch(
                &self.device,
                &g_ref.arena,
                &mut g_ref.pool,
                patch.page_va,
                patch.page_offset,
                &patch.bytes,
                any_gpu_in_flight,
                timeline,
                &mut batch,
            )?;
        }
        g_ref.direct_upload_bytes += batch.direct_bytes;
        g_ref.staged_upload_bytes += batch.staged_bytes;
        g_ref.descriptor_patches_applied += batch.descriptor_patches;
        for overflow in batch.overflow_buffers.drain(..) {
            g_ref.overflow_staging.push_back(TrackedOverflowBuffer {
                timeline,
                ticket: None,
                buffer: overflow,
            });
        }
        Ok(batch)
    }

    /// Enqueues a one-shot guest VA range for GPU-to-CPU readback at the end of the next segment.
    pub fn enqueue_writeback_range(&self, guest_va: u64, len: u64, source: WriteBackSource) {
        self.inner
            .lock()
            .writeback
            .enqueue_range(guest_va, len, source);
    }

    /// Registers a persistent writable guest VA range read back whenever a `writes_buffer` PSO runs.
    pub fn register_shader_writable_range(&self, guest_va: u64, len: u64) {
        self.inner
            .lock()
            .writeback
            .register_shader_writable_range(guest_va, len);
    }

    /// Unregisters a persistent writable guest VA range.
    pub fn unregister_shader_writable_range(&self, guest_va: u64) {
        self.inner
            .lock()
            .writeback
            .unregister_shader_writable_range(guest_va);
    }

    /// Collects writable ranges for `segment` and ensures mixed-page baselines exist in
    /// `AddressSpace` **without** clobbering existing baselines (run BEFORE `prepare_submission`
    /// so `capture_submission_snapshot` advances baselines to exact `T_snap` bytes).
    pub fn collect_writable_ranges_and_ensure_baselines(
        &self,
        list: &RecordedCommandList,
        segment: &Segment,
        pso_writes_buffer: impl FnMut(PipelineId) -> bool,
    ) -> Vec<WriteBackRange> {
        let ranges = self
            .inner
            .lock()
            .writeback
            .collect_segment_ranges(list, segment, pso_writes_buffer);
        if !ranges.is_empty() {
            let _ = GpuWriteBackQueue::capture_leases_for_ranges(&self.address_space, &ranges);
        }
        ranges
    }

    /// Consumes a `SubmissionSnapshot` (or captures one from `AddressSpace` if `None`):
    /// 1. Serializes `MappingDelta` drain -> `vkQueueBindSparse` -> `bound_pages` under
    ///    `sparse_bind_lock` (never interleaved across parallel submitters).
    /// 2. Collects candidate `T#` slots, resolves them strictly **outside** `bridge.inner`
    ///    (eliminating `bridge.inner -> qpool` AB-BA deadlock), and plans all `SnapshotDelta`
    ///    uploads & filtered descriptor patches (using `any_gpu_in_flight` so `RebarHostSparse`
    ///    never races host writes against live GPU BDA reads!).
    pub fn prepare_submission(
        &self,
        snapshot: Option<SubmissionSnapshot>,
        mut resolve_tsharp: impl FnMut(u64, [u32; 8]) -> Option<u32>,
    ) -> Result<PreparedSubmissionSync, BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost("LiveSparseBridge shut down".into()));
        }

        let t0 = std::time::Instant::now();
        let owned_snap = match snapshot {
            Some(s) => Some(s),
            None => {
                if let Ok(Some(permit)) = self.address_space.submit_credits().try_acquire() {
                    Some(self.address_space.capture_submission_snapshot(permit)?)
                } else {
                    None
                }
            }
        };
        let capture_ms = t0.elapsed().as_millis();

        let target_seq = owned_snap
            .as_ref()
            .map_or_else(|| self.address_space.published_space_seq(), |s| s.submit_space_seq());

        // Step A+B: Serialized outer `sparse_bind_lock` preserves strict `drain -> bind -> bound_pages` order.
        let t_bind = std::time::Instant::now();
        let (mut touched_frames, bound_page_updates) = {
            let _bind_guard = self.sparse_bind_lock.lock();
            let deltas = self.address_space.drain_mapping_deltas_up_to(target_seq);
            let prepared = {
                let mut g = self.inner.lock();
                self.reclaim_completed_locked(&mut g);
                if deltas.is_empty() {
                    PreparedSparseBindBatch::default()
                } else {
                    let g_ref = &mut *g;
                    g_ref.pool.build_sparse_batch_for_deltas(&g_ref.arena, &deltas)?
                }
            };
            let build_ms = t_bind.elapsed().as_millis();
            if !prepared.batch.ops.is_empty() {
                tracing::debug!(
                    capture_ms,
                    build_ms,
                    deltas = deltas.len(),
                    sparse_ops = prepared.batch.ops.len(),
                    spans = owned_snap.as_ref().map_or(0, |s| s.delta.spans.len()),
                    "LiveSparseBridge submitting vkQueueBindSparse batch"
                );
                // SAFETY: All sparse chunk `VkBuffer`s and 32 MiB `VkDeviceMemory` handles are owned by
                // `LiveSparseBridge` and live until `destroy_resources()` runs after `QueueScheduler` shutdown.
                let receipt = unsafe { self.scheduler.submit_sparse(prepared.batch) }?;
                let _ = receipt.wait()?;
                self.apply_bound_page_updates(&prepared.page_updates);
            }
            (prepared.touched_frames, prepared.page_updates)
        };

        // Step C.1: Collect candidate `T#` slots under `bridge.inner`, then resolve OUTSIDE `bridge.inner`.
        let mut resolved_tsharps: FxHashMap<u64, u32> = FxHashMap::default();
        if let Some(ref snap) = owned_snap
            && !snap.delta.is_empty()
        {
            let candidates: Vec<(u64, [u32; 8])> = {
                let g = self.inner.lock();
                if g.filter.heap_count() == 0 {
                    Vec::new()
                } else {
                    let mut cands = Vec::new();
                    for span in &snap.delta.spans {
                        if span.len == 0 {
                            continue;
                        }
                        let bytes = snap.delta.span_bytes(span);
                        if bytes.is_empty() {
                            continue;
                        }
                        if let Some(vas) = g.pool.frame_to_vas.get(&span.frame) {
                            for &va in vas {
                                let raw_va = va + u64::from(span.page_offset);
                                cands.extend(g.filter.collect_candidate_tsharps(raw_va, bytes));
                            }
                        }
                    }
                    cands
                }
            };
            for (slot_va, words) in candidates {
                if let Some(tag) = resolve_tsharp(slot_va, words) {
                    resolved_tsharps.insert(slot_va, tag);
                }
            }
        }

        // Step C.2: Resolve AddressSpace VAs outside `bridge.inner`, then plan uploads/patches.
        let aspace_dirty = collect_address_space_dirty_vas(&self.address_space, owned_snap.as_ref().map(|s| &s.delta));
        let (upload_batch, dirty_page_vas, bridge_timeline) = {
            let mut g = self.inner.lock();
            self.reclaim_completed_locked(&mut g);
            let dirty_page_vas = collect_dirty_page_vas(&g.pool, &bound_page_updates, &aspace_dirty, owned_snap.as_ref().map(|s| &s.delta));
            let any_gpu_in_flight = g.has_active_gpu_work();
            let timeline = g.next_bridge_timeline;
            g.next_bridge_timeline += 1;
            g.preparing_timelines.insert(timeline);
            let mut upload_batch = PreparedUploadBatch::default();
            let g_ref = &mut *g;
            if let Err(err) = resolve_pending_slot_zeros(
                &g_ref.arena,
                &mut g_ref.pool,
                any_gpu_in_flight,
                &mut upload_batch,
            ) {
                g_ref.preparing_timelines.remove(&timeline);
                self.reclaim_completed_locked(g_ref);
                return Err(err);
            }
            if let Some(ref snap) = owned_snap
                && !snap.delta.is_empty()
            {
                match plan_delta_uploads(
                    &self.device,
                    &g_ref.arena,
                    &mut g_ref.pool,
                    &mut g_ref.filter,
                    &snap.delta,
                    timeline,
                    |_| any_gpu_in_flight,
                    |slot_va, _| resolved_tsharps.get(&slot_va).copied(),
                ) {
                    Ok(mut b) => {
                        b.merge_zero_init_from(upload_batch);
                        upload_batch = b;
                    }
                    Err(err) => {
                        g_ref.pool.restore_pending_zeros(
                            upload_batch.gpu_zeroed_frames,
                            upload_batch.gpu_zeroed_filtered_vas,
                        );
                        g_ref.preparing_timelines.remove(&timeline);
                        self.reclaim_completed_locked(g_ref);
                        return Err(err);
                    }
                }
            }
            if upload_batch.uses_staging_ring {
                g.preparing_ring_timelines.insert(timeline);
            }
            if !upload_batch.gpu_zeroed_frames.is_empty()
                || !upload_batch.gpu_zeroed_filtered_vas.is_empty()
            {
                g.pending_zero_by_timeline.insert(
                    timeline,
                    (
                        std::mem::take(&mut upload_batch.gpu_zeroed_frames),
                        std::mem::take(&mut upload_batch.gpu_zeroed_filtered_vas),
                    ),
                );
            }
            g.direct_upload_bytes += upload_batch.direct_bytes;
            g.staged_upload_bytes += upload_batch.staged_bytes;
            g.descriptor_patches_applied += upload_batch.descriptor_patches;
            for overflow in upload_batch.overflow_buffers.drain(..) {
                g.overflow_staging.push_back(TrackedOverflowBuffer {
                    timeline,
                    ticket: None,
                    buffer: overflow,
                });
            }
            (upload_batch, dirty_page_vas, timeline)
        };
        if !upload_batch.touched_frames.is_empty() {
            let mut seen: FxHashSet<PhysFrameId> = touched_frames.iter().copied().collect();
            for &fid in &upload_batch.touched_frames {
                if seen.insert(fid) {
                    touched_frames.push(fid);
                }
            }
        }
        drop(owned_snap);
        Ok(PreparedSubmissionSync {
            upload_batch,
            touched_frames,
            dirty_page_vas,
            bridge_timeline,
        })
    }

    /// Records staged uploads and inline descriptor patches into `cmd` BEFORE segment replay.
    ///
    /// # Safety
    /// `cmd` must be recording on `role`'s family outside any render pass instance.
    pub unsafe fn record_pre_segment_uploads(
        &self,
        cmd: vk::CommandBuffer,
        role: QueueRole,
        sync: &PreparedSubmissionSync,
    ) {
        // SAFETY: Caller upholds recording state outside dynamic rendering.
        unsafe {
            record_upload_batch(&self.device, cmd, role, &sync.upload_batch);
        }
    }

    /// Captures leases & plans GPU-to-CPU `ReadbackRing` copies strictly **outside** `qpool` so
    /// command recording inside `qpool` never locks `bridge.inner` or `AddressSpace`.
    pub fn plan_post_segment_readbacks(
        &self,
        role: QueueRole,
        ranges: &[WriteBackRange],
        dispatched_ticket: &Arc<AtomicU64>,
        retire_timeline: u64,
    ) -> Result<PreparedReadbackBatch, BridgeError> {
        if ranges.is_empty() {
            return Ok(PreparedReadbackBatch::default());
        }
        let leases = GpuWriteBackQueue::capture_leases_for_ranges(&self.address_space, ranges);
        if leases.is_empty() {
            return Ok(PreparedReadbackBatch::default());
        }
        let mut g = self.inner.lock();
        let g_ref = &mut *g;
        let (readback_buffer, copies) = g_ref.writeback.plan_readback_copies(
            &g_ref.arena,
            &mut g_ref.pool,
            role,
            dispatched_ticket,
            retire_timeline,
            &leases,
        )?;
        Ok(PreparedReadbackBatch {
            readback_buffer,
            copies,
        })
    }

    /// Records previously planned GPU-to-CPU `ReadbackRing` copies at the end of `cmd` with ZERO
    /// `bridge.inner` or `AddressSpace` locks held.
    ///
    /// # Safety
    /// `cmd` must be recording on `role`'s family outside any render pass instance.
    pub unsafe fn record_planned_readbacks(
        &self,
        cmd: vk::CommandBuffer,
        role: QueueRole,
        planned: &PreparedReadbackBatch,
    ) -> usize {
        if planned.copies.is_empty() {
            return 0;
        }
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            record_readback_copies(&self.device, cmd, role, planned.readback_buffer, &planned.copies);
        }
        planned.copies.len()
    }

    /// Registers a **successfully submitted** segment's `(bridge_timeline, role, dispatched_ticket)`
    /// for GPU-in-flight tracking and contiguous ring reclamation.
    pub fn track_submission_ticket(
        &self,
        bridge_timeline: u64,
        role: QueueRole,
        dispatched_ticket: Arc<AtomicU64>,
    ) {
        let mut g = self.inner.lock();
        g.preparing_timelines.remove(&bridge_timeline);
        let pins_staging_ring = g.preparing_ring_timelines.remove(&bridge_timeline);
        g.pending_zero_by_timeline.remove(&bridge_timeline);
        for entry in &mut g.overflow_staging {
            if entry.timeline == bridge_timeline && entry.ticket.is_none() {
                entry.ticket = Some((role, Arc::clone(&dispatched_ticket)));
            }
        }
        g.in_flight_timelines.push_back((
            bridge_timeline,
            role,
            dispatched_ticket,
            pins_staging_ring,
        ));
    }

    /// Cleans up planned readbacks & transient overflow staging buffers for a `bridge_timeline`
    /// whose segment failed before `scheduler.submit()` succeeded, preventing permanent ring leaks
    /// without prematurely reclaiming any concurrently preparing or in-flight submission.
    pub fn abort_submission(&self, bridge_timeline: u64) {
        if bridge_timeline == 0 {
            return;
        }
        let mut g = self.inner.lock();
        g.preparing_timelines.remove(&bridge_timeline);
        g.preparing_ring_timelines.remove(&bridge_timeline);
        if let Some((frames, filtered_vas)) = g.pending_zero_by_timeline.remove(&bridge_timeline) {
            g.pool.restore_pending_zeros(frames, filtered_vas);
        }
        g.writeback.abort_timeline(bridge_timeline);
        let mut keep = VecDeque::with_capacity(g.overflow_staging.len());
        while let Some(entry) = g.overflow_staging.pop_front() {
            if entry.timeline == bridge_timeline {
                entry.buffer.destroy(&self.device);
            } else {
                keep.push_back(entry);
            }
        }
        g.overflow_staging = keep;
        self.reclaim_completed_locked(&mut g);
    }

    /// Polls all retired GPU readbacks, drains ready `ReadbackRing` payloads **before** reclaiming
    /// rings, merges GPU-written bytes back into guest `AddressSpace` RAM via CPU-wins conflict
    /// resolution, and finally reclaims strictly up to the safe contiguous watermark.
    pub fn poll_completed_readbacks(&self) -> Result<usize, BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        // Drain ready readback payloads FIRST so no unread `ReadbackRing` slot is ever reclaimed!
        let ready_payloads = {
            let mut g = self.inner.lock();
            let g_ref = &mut *g;
            let (payloads, _max_rb_tl) = g_ref
                .writeback
                .drain_ready_payloads(&self.device, &self.scheduler, &g_ref.pool)?;
            payloads
        };

        let mut merged_count = 0usize;
        let mut stale_count = 0u64;
        let mut bytes_merged = 0u64;

        // Perform CPU-wins merge OUTSIDE bridge lock (strict L3 -> L5 lock discipline).
        for payload in ready_payloads {
            match self.address_space.merge_gpu_readback_cpu_wins(
                payload.lease,
                payload.page_offset,
                &payload.gpu_bytes,
            )? {
                Some(ranges) => {
                    merged_count += 1;
                    for r in ranges {
                        bytes_merged += u64::from(r.len);
                    }
                }
                None => {
                    stale_count += 1;
                }
            }
        }

        // Reclaim rings strictly AFTER draining payloads, capped by the contiguous safe watermark.
        let mut g = self.inner.lock();
        g.writeback.stats.readbacks_merged += merged_count as u64;
        g.writeback.stats.stale_leases_skipped += stale_count;
        g.writeback.stats.bytes_merged_to_cpu += bytes_merged;
        self.reclaim_completed_locked(&mut g);
        Ok(merged_count)
    }

    fn reclaim_completed_locked(&self, g: &mut SparseBridgeInner) {
        // Drain ALL completed submissions (handles cross-queue & out-of-order completion cleanly).
        g.in_flight_timelines.retain(|&(_, role, ref cell, _)| {
            let val = cell.load(Ordering::Acquire);
            if val == 0 {
                return true;
            }
            !self
                .scheduler
                .wait_ticket(QueueTicket::new(role, val), Duration::ZERO)
                .unwrap_or(false)
        });

        // Single contiguous safe watermark strictly `<` ring-using preparing/in-flight submissions
        // and pending writebacks. Zero-ring parked gates (e.g. AsyncCompute waiting on Direct's
        // WriteValue64) never freeze StagingRing reclamation!
        let min_active = g
            .preparing_ring_timelines
            .iter()
            .copied()
            .chain(
                g.in_flight_timelines
                    .iter()
                    .filter(|e| e.3)
                    .map(|&(tl, _, _, _)| tl),
            )
            .chain(g.writeback.min_pending_timeline())
            .min();
        let safe_tl = min_active.unwrap_or(g.next_bridge_timeline).saturating_sub(1);
        // Separate conservative watermark over ALL preparing & in-flight timelines (regardless of
        // `pins_staging_ring`) for standalone `ticket: None` overflow buffers so non-ring GPU work
        // can never have its descriptor-sync overflow buffer reclaimed prematurely.
        let min_all_active = g
            .preparing_timelines
            .iter()
            .copied()
            .chain(g.in_flight_timelines.iter().map(|&(tl, _, _, _)| tl))
            .chain(g.writeback.min_pending_timeline())
            .min();
        let safe_untracked_tl = min_all_active
            .unwrap_or(g.next_bridge_timeline)
            .saturating_sub(1);

        // Destroy each overflow staging buffer immediately when its own GPU ticket retires
        // (out-of-order across queues), or via `safe_untracked_tl` for standalone descriptor-sync buffers.
        let mut keep = VecDeque::with_capacity(g.overflow_staging.len());
        while let Some(entry) = g.overflow_staging.pop_front() {
            let retired = match &entry.ticket {
                Some((role, cell)) => {
                    let val = cell.load(Ordering::Acquire);
                    val > 0
                        && self
                            .scheduler
                            .wait_ticket(QueueTicket::new(*role, val), Duration::ZERO)
                            .unwrap_or(false)
                }
                None => {
                    !g.preparing_timelines.contains(&entry.timeline)
                        && entry.timeline <= safe_untracked_tl
                }
            };
            if retired {
                entry.buffer.destroy(&self.device);
            } else {
                keep.push_back(entry);
            }
        }
        g.overflow_staging = keep;

        if safe_tl > g.pool.last_reclaimed_timeline {
            g.pool.strategy.reclaim_completed(safe_tl);
            g.pool.last_reclaimed_timeline = safe_tl;
            if safe_tl >= g.pool.staging_overflow_until_timeline {
                g.pool.staging_overflow_until_timeline = 0;
            }
        }
    }

    /// Destroys all sparse chunk `VkBuffer`s, 32 MiB backing `VkDeviceMemory` units, and
    /// `StagingRing` / `ReadbackRing` allocations cleanly.
    ///
    /// Must be called strictly AFTER `QueueScheduler` and `LiveVulkanSubmitter` are idle/destroyed
    /// and BEFORE `VulkanDevice` drops.
    pub fn destroy_resources(&self) {
        if self.destroyed.swap(true, Ordering::AcqRel) {
            return;
        }
        let _ = self.device.wait_idle();
        let mut g = self.inner.lock();
        while let Some(entry) = g.overflow_staging.pop_front() {
            entry.buffer.destroy(&self.device);
        }
        g.arena.destroy(&self.device);
        g.pool.destroy();
        g.preparing_timelines.clear();
        g.preparing_ring_timelines.clear();
        g.pending_zero_by_timeline.clear();
        g.in_flight_timelines.clear();
        self.bound_pages.write().clear();
    }
}

impl Drop for LiveSparseBridge {
    fn drop(&mut self) {
        self.destroy_resources();
    }
}

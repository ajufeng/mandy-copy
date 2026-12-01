//! Live sparse-arena, dual-home descriptor-filter, and `GpuWriteBackQueue` integration helpers
//! for [`LiveVulkanSubmitter`].

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Weak};

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use vk_backend::QueueRole;
use vk_cmd_ir::{
    Command, PipelineId, RecordedCommandList, ResourceBarrier, ResourceId, Segment,
    TextureCopyLocation,
};
use vk_memory::{AddressSpace, PhysFrameId, SubmissionSnapshot};
use vk_replay::ReplayStats;
use vk_scheduler::{DispatchOutcome, FenceId, LogicalQueueId, SubmissionReceipt, WaitSet};
use vk_textures::TextureRegistry;

use crate::bindless_descriptors::BridgeDescriptorManager;
use crate::cpu_tex_sync::{PreparedCpuTextureBatch, record_cpu_texture_uploads};
use crate::error::BridgeError;
use crate::sparse_bridge::readback::WriteBackRange;
use crate::sparse_bridge::{LiveSparseBridge, PreparedReadbackBatch, PreparedSubmissionSync};
use crate::submitter::{LiveVulkanSubmitter, SubmitSegmentOutcome};

/// RAII guard that automatically calls [`LiveVulkanSubmitter::abort_sparse_submission`] on any
/// error path between `prepare_sparse_sync` and a successful `scheduler.submit()`.
pub(crate) struct SparseAbortGuard<'a> {
    submitter: &'a LiveVulkanSubmitter,
    bridge_timeline: u64,
}

impl<'a> SparseAbortGuard<'a> {
    pub(crate) fn arm(submitter: &'a LiveVulkanSubmitter, bridge_timeline: u64) -> Self {
        Self {
            submitter,
            bridge_timeline,
        }
    }

    pub(crate) fn disarm(mut self) {
        self.bridge_timeline = 0;
    }
}

impl Drop for SparseAbortGuard<'_> {
    fn drop(&mut self) {
        if self.bridge_timeline > 0 {
            self.submitter.abort_sparse_submission(self.bridge_timeline);
        }
    }
}

impl LiveVulkanSubmitter {
    /// Replays segment `seg_idx` of `list` into a primary `VkCommandBuffer` on `role` and
    /// enqueues it **non-blockingly** onto `vk-scheduler` (never blocking on `receipt.wait()` so
    /// multi-segment `WaitValue` chains cannot self-deadlock).
    pub fn enqueue_recorded_segment(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        seg_idx: usize,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<(SubmissionReceipt, ReplayStats), BridgeError> {
        self.enqueue_recorded_segment_inner(
            role,
            LogicalQueueId::DEFAULT,
            list,
            seg_idx,
            extra_waits,
            touched_frames,
            snapshot,
        )
    }

    /// Replays and enqueues every segment of `list` non-blockingly on `role` (default lane).
    pub fn enqueue_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, BridgeError> {
        self.enqueue_recorded_list_on_lane(
            role,
            LogicalQueueId::DEFAULT,
            list,
            extra_waits,
            touched_frames,
            snapshot,
        )
    }

    /// Replays and enqueues every segment of `list` non-blockingly on independent logical queue
    /// lane `(role, logical_queue_id)`.
    pub fn enqueue_recorded_list_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        list: Arc<RecordedCommandList>,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
        mut snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, BridgeError> {
        let seg_count = list.segments().len();
        let mut receipts = Vec::with_capacity(seg_count);
        for seg_idx in 0..seg_count {
            let waits = if seg_idx == 0 {
                extra_waits.clone()
            } else {
                WaitSet::new()
            };
            let (receipt, _) = self.enqueue_recorded_segment_inner(
                role,
                logical_queue_id,
                Arc::clone(&list),
                seg_idx,
                waits,
                touched_frames,
                snapshot.take(),
            )?;
            receipts.push(receipt);
        }
        Ok(receipts)
    }

    /// Attaches the live [`LiveSparseBridge`] and installs its sparse arena chunk bindings and
    /// `heap_base` into `ReplayResourceTable`.
    pub fn attach_sparse_bridge(
        &self,
        bridge: Arc<LiveSparseBridge>,
        address_space: Arc<AddressSpace>,
    ) {
        let heap_base = bridge.heap_base();
        let chunks = bridge.replay_arena_bindings();
        let bound_pages = bridge.bound_pages_handle();
        let arena_scratch = bridge.internal_scratch_slices();
        if !arena_scratch.is_empty()
            && let Some(pipelines) = self.replay_pipelines.read().as_ref()
        {
            pipelines.scratch_pool().register_arena_slices(arena_scratch);
        }
        {
            let mut res = self.resources.write();
            res.set_sparse_arena_chunks(heap_base, chunks);
            res.set_bound_sparse_pages(bound_pages);
        }
        *self.sparse_bridge.write() = Some(bridge);
        *self.address_space.write() = Some(address_space);
    }

    /// Attaches weak references to [`BridgeDescriptorManager`] and [`TextureRegistry`] so
    /// dual-home filtered descriptor-heap sync resolves placed/committed `T#` slots to Bindless Set 0.
    pub fn attach_descriptor_resolver(
        &self,
        descriptor_mgr: Weak<BridgeDescriptorManager>,
        texture_registry: Arc<Mutex<TextureRegistry>>,
    ) {
        *self.descriptor_mgr.write() = Some(descriptor_mgr);
        *self.texture_registry.write() = Some(texture_registry);
    }

    /// Returns the active live sparse arena `heap_base` GPU device address (`0` if unmounted).
    #[inline]
    pub fn heap_base(&self) -> u64 {
        self.resources.read().heap_base
    }

    /// Converts an absolute Vulkan `VkDeviceAddress` (`bda`) into the 48-bit shader-relative VA
    /// such that translated RDNA2 shaders computing `sext48(va) + heap_base` land on `bda`.
    #[inline]
    pub fn shader_va_for_bda(&self, bda: u64) -> u64 {
        bda.wrapping_sub(self.heap_base())
    }

    /// Looks up a live texture [`ResourceId`] registered at guest/placed address `guest_va`
    /// (with optional shape-gated truncated 32-bit T# canonicalization via [`TextureRegistry`]).
    pub fn lookup_texture_id_by_va(
        &self,
        guest_va: u64,
        expected_shape: Option<vk_memory::TextureShape>,
    ) -> Option<ResourceId> {
        if guest_va == 0 {
            return None;
        }
        if let Some(&id) = self.texture_va_to_id.read().get(&guest_va) {
            return Some(id);
        }
        let shape = expected_shape?;
        let reg = self.texture_registry.read().as_ref().cloned()?;
        let guard = reg.lock();
        if let Some(resolved) = guard.resolve_tsharp_key(guest_va, None, shape) {
            return self.texture_va_to_id.read().get(&resolved.canonical_key).copied();
        }
        None
    }

    /// Returns `true` if the compiled pipeline `id` declares `writes_uav_or_bda`.
    pub(crate) fn pso_writes_buffer(&self, id: PipelineId) -> bool {
        self.owned_pipelines
            .read()
            .get(&id)
            .is_some_and(|p| p.side_effects().writes_uav_or_bda)
    }

    /// Returns `true` if `va` is a live mapped guest page inside `AddressSpace` and covered by the
    /// active `LiveSparseBridge` aperture.
    pub(crate) fn is_live_sparse_xmem_va(&self, va: u64) -> bool {
        if va == 0 {
            return false;
        }
        let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() else {
            return false;
        };
        if va >= bridge.aperture_bytes() {
            return false;
        }
        let Some(aspace) = self.address_space.read().as_ref().cloned() else {
            return false;
        };
        aspace.capture_lease(va).is_some()
    }

    /// Consumes `snapshot` into live `vkQueueBindSparse` + `SnapshotDelta` uploads & filtered
    /// descriptor patches via the attached [`LiveSparseBridge`].
    pub(crate) fn prepare_sparse_sync(
        &self,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Option<PreparedSubmissionSync>, BridgeError> {
        let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() else {
            drop(snapshot);
            return Ok(None);
        };
        let desc_mgr = self
            .descriptor_mgr
            .read()
            .as_ref()
            .and_then(Weak::upgrade);
        let sync = bridge.prepare_submission(snapshot, |raw_slot_va, words| {
            desc_mgr
                .as_ref()
                .and_then(|mgr| mgr.resolve_tsharp_for_filter(raw_slot_va, words, false))
        })?;
        Ok(Some(sync))
    }

    /// Prepares dirty `TitleCpu` texture uploads strictly OUTSIDE `qpool`.
    ///
    /// On [`QueueRole::AsyncCopy`], only textures referenced by `(list, seg)` are drained so
    /// unrelated sampled textures remain pending for `Direct` / `AsyncCompute` to transition
    /// directly into `SHADER_READ_ONLY_OPTIMAL`.
    pub(crate) fn prepare_cpu_texture_uploads(
        &self,
        role: QueueRole,
        list: &RecordedCommandList,
        seg: &Segment,
        sync: Option<&PreparedSubmissionSync>,
    ) -> PreparedCpuTextureBatch {
        let dirty_pages = sync.map_or(&[][..], |s| &s.dirty_page_vas);
        let aspace = self.address_space.read().as_ref().cloned();
        let resources = self.resources.read();
        let copy_filter = (role == QueueRole::AsyncCopy)
            .then(|| collect_segment_referenced_resources(list, seg));
        self.cpu_tex_sync.prepare_uploads(
            &self.device,
            &self.suballoc,
            &resources,
            aspace.as_ref(),
            dirty_pages,
            copy_filter.as_ref(),
        )
    }

    /// Records staged sparse uploads, inline descriptor patches, and dirty `TitleCpu` texture
    /// uploads at the start of `cmd`.
    ///
    /// # Safety
    /// `cmd` must be recording on `role`'s family outside any render pass instance.
    pub(crate) unsafe fn record_sparse_and_texture_pre_uploads(
        &self,
        cmd: vk::CommandBuffer,
        role: QueueRole,
        sync: Option<&PreparedSubmissionSync>,
        resources: &vk_replay::ReplayResourceTable,
        layout_overlay: &mut vk_replay::ImageLayoutOverlay,
        tex_batch: &PreparedCpuTextureBatch,
    ) {
        let mut has_sparse_gpu_writes = false;
        if let Some(sync) = sync
            && let Some(bridge) = self.sparse_bridge.read().as_ref().cloned()
        {
            has_sparse_gpu_writes = sync.upload_batch.has_gpu_writes();
            // SAFETY: Caller upholds recording state outside dynamic rendering.
            unsafe {
                bridge.record_pre_segment_uploads(cmd, role, sync);
            }
        }
        // SAFETY: Caller upholds recording state outside dynamic rendering.
        unsafe {
            record_cpu_texture_uploads(
                &self.device,
                cmd,
                role,
                resources,
                layout_overlay,
                tex_batch,
                has_sparse_gpu_writes,
            );
        }
    }

    /// Retires staging buffers created for `PreparedCpuTextureBatch` at `submit_seq`.
    pub(crate) fn retire_cpu_texture_staging(
        &self,
        submit_seq: u64,
        mut batch: PreparedCpuTextureBatch,
    ) {
        if !batch.staging_buffers.is_empty() {
            let mut retired = self.retired_buffers.lock();
            for buf in batch.staging_buffers.drain(..) {
                retired.push_back((submit_seq, buf));
            }
        }
    }

    /// Collects writable ranges for `seg` and ensures mixed-page baselines exist BEFORE
    /// `capture_submission_snapshot` runs (never overwriting existing baselines).
    pub(crate) fn collect_sparse_writable_ranges(
        &self,
        list: &RecordedCommandList,
        seg: &Segment,
    ) -> Vec<WriteBackRange> {
        let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() else {
            return Vec::new();
        };
        bridge.collect_writable_ranges_and_ensure_baselines(list, seg, |pso_id| {
            self.pso_writes_buffer(pso_id)
        })
    }

    /// Plans GPU-to-CPU `ReadbackRing` copies strictly OUTSIDE `qpool` so recording inside
    /// `qpool` never acquires `bridge.inner` or `AddressSpace` L3/L5 locks.
    pub(crate) fn plan_sparse_post_readbacks(
        &self,
        role: QueueRole,
        ranges: &[WriteBackRange],
        dispatched_ticket: &Arc<AtomicU64>,
        retire_timeline: u64,
    ) -> Result<PreparedReadbackBatch, BridgeError> {
        let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() else {
            return Ok(PreparedReadbackBatch::default());
        };
        bridge.plan_post_segment_readbacks(role, ranges, dispatched_ticket, retire_timeline)
    }

    /// Records pre-planned GPU-to-CPU `ReadbackRing` copies at the end of `cmd` with ZERO
    /// `bridge.inner` or `AddressSpace` locks held.
    ///
    /// # Safety
    /// `cmd` must be recording on `role`'s family outside any render pass instance.
    pub(crate) unsafe fn record_sparse_planned_readbacks(
        &self,
        cmd: vk::CommandBuffer,
        role: QueueRole,
        planned: &PreparedReadbackBatch,
    ) -> usize {
        let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() else {
            return 0;
        };
        // SAFETY: Caller upholds recording state outside dynamic rendering.
        unsafe { bridge.record_planned_readbacks(cmd, role, planned) }
    }

    /// Registers a **successfully submitted** segment's bridge timeline for reclamation tracking.
    pub(crate) fn track_sparse_ticket(
        &self,
        bridge_timeline: u64,
        role: QueueRole,
        dispatched_ticket: Arc<AtomicU64>,
    ) {
        if let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() {
            bridge.track_submission_ticket(bridge_timeline, role, dispatched_ticket);
        }
    }

    /// Aborts a prepared `bridge_timeline` when segment recording or `scheduler.submit()` fails.
    pub(crate) fn abort_sparse_submission(&self, bridge_timeline: u64) {
        if bridge_timeline == 0 {
            return;
        }
        if let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() {
            bridge.abort_submission(bridge_timeline);
        }
    }

    /// Polls retired GPU readbacks and merges them back into guest `AddressSpace` via CPU-wins merge.
    pub fn poll_sparse_readbacks(&self) -> Result<usize, BridgeError> {
        let Some(bridge) = self.sparse_bridge.read().as_ref().cloned() else {
            return Ok(0);
        };
        bridge.poll_completed_readbacks()
    }

    /// Replays every segment of `list` into primary `VkCommandBuffer`s on `role`, gates any
    /// compiling PSOs via [`crate::PipelineSubmitGate`], and submits each segment to `vk-scheduler`.
    pub fn submit_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
    ) -> Result<Vec<SubmitSegmentOutcome>, BridgeError> {
        let seg_count = list.segments().len();
        let mut outcomes = Vec::with_capacity(seg_count);
        for seg_idx in 0..seg_count {
            let waits = if seg_idx == 0 {
                extra_waits.clone()
            } else {
                WaitSet::new()
            };
            outcomes.push(self.submit_recorded_segment(
                role,
                Arc::clone(&list),
                seg_idx,
                waits,
                touched_frames,
            )?);
        }
        Ok(outcomes)
    }

    /// Replays segment `seg_idx` of `list` into a recycled primary `VkCommandBuffer` for `role`,
    /// submits it to `vk-scheduler`, and returns its [`SubmitSegmentOutcome`] once dispatched.
    pub fn submit_recorded_segment(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        seg_idx: usize,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
    ) -> Result<SubmitSegmentOutcome, BridgeError> {
        let (receipt, replay_stats) =
            self.enqueue_recorded_segment(role, list, seg_idx, extra_waits, touched_frames, None)?;
        let dispatch = receipt.wait()?;
        Ok(SubmitSegmentOutcome {
            dispatch,
            replay_stats,
        })
    }

    /// Queues a GPU timeline fence signal on `role` so `FenceRegistry` / Console Fence Slot 12
    /// advances to `value` once preceding work on `role` retires on the GPU.
    pub fn signal_fence_on_queue(
        &self,
        role: QueueRole,
        fence_id: FenceId,
        value: u64,
    ) -> Result<DispatchOutcome, BridgeError> {
        let receipt = self.scheduler.enqueue_fence_signal(role, fence_id, value)?;
        Ok(receipt.wait()?)
    }
}

/// Collects all [`ResourceId`]s explicitly referenced by copy/barrier commands in `(list, seg)`.
fn collect_segment_referenced_resources(
    list: &RecordedCommandList,
    seg: &Segment,
) -> FxHashSet<ResourceId> {
    let mut ids = FxHashSet::default();
    let arena = list.arena();
    for cmd in list.segment_commands(seg) {
        match *cmd {
            Command::CopyTextureRegion(desc_ref) => {
                let d = arena.get_one(desc_ref);
                let (
                    TextureCopyLocation::Subresource { resource: dst, .. }
                    | TextureCopyLocation::PlacedFootprint { resource: dst, .. }
                ) = d.dst;
                let (
                    TextureCopyLocation::Subresource { resource: src, .. }
                    | TextureCopyLocation::PlacedFootprint { resource: src, .. }
                ) = d.src;
                ids.insert(dst);
                ids.insert(src);
            }
            Command::CopyResource { dst, src } => {
                ids.insert(dst);
                ids.insert(src);
            }
            Command::ResolveSubresource(desc_ref) => {
                let d = arena.get_one(desc_ref);
                ids.insert(d.dst);
                ids.insert(d.src);
            }
            Command::ResourceBarrier { barriers } => {
                for b in arena.get(barriers) {
                    match *b {
                        ResourceBarrier::Transition { resource, .. }
                        | ResourceBarrier::EnhancedTexture { resource, .. } => {
                            ids.insert(resource);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    ids
}

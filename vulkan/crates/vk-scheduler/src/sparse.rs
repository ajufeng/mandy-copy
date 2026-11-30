//! 4-Step Cross-Queue Sparse Bind/Unbind Protocol (`SparseCoordinator`, plan §3.5).
//!
//! Strictly owned by the single-threaded Level 0 `QueueScheduler` actor — zero internal
//! mutexes or lock contention on the hot submission path!
//!
//! # 4-Step Protocol
//! 1. **Collect active reader/writer waits** from L0 [`FrameQueueUseTable`] across all
//!    non-`SparseBind` logical queues for every [`PhysFrameId`] touched by a sparse
//!    bind or unbind batch (`Wait-before-Signal`).
//! 2. **Build validated `VkSparseMemoryBind` payloads** via [`vk_backend::build_sparse_bind`]
//!    and [`vk_backend::build_sparse_unbind_binds`] (using [`SparseUnbindMode::RebindToZeroPage`]
//!    when `quirks.sparse_unbind_zero_page` is active, or [`SparseUnbindMode::UnbindNull`]
//!    otherwise).
//! 3. **Emit `vkQueueBindSparse`** on [`QueueRole::SparseBind`], waiting on every collected
//!    reader/writer timeline ticket and signaling `(SparseBind, T_bind)`. On failure, roll
//!    back without advancing timeline or `frame_last_bind` state.
//! 4. **Inject `(SparseBind, T_bind)`** automatically into every subsequent
//!    `Direct` / `AsyncCompute` / `AsyncCopy` submission touching those frames (and expose
//!    `T_bind` for physical `BackingSlot` recycling).

use std::sync::Arc;

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{
    QueueRole, SparseRange, SparseUnbindMode, VulkanDevice, ZeroPage, build_sparse_bind,
    build_sparse_unbind_binds, unbind_mode_from,
};
use vk_memory::{FrameQueueUseTable, MAX_QUEUES, PhysFrameId};

use crate::error::{SchedulerError, VkResultExt};
use crate::timeline::{QueueTicket, TimelinePool, WaitSet, queue_role_from_index, queue_role_index};

/// Single sparse buffer bind or unbind operation in a [`SparseBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseBindOp {
    /// Bind backing memory into a sparse `VkBuffer` range.
    Bind {
        /// Target sparse `VkBuffer`.
        buffer: vk::Buffer,
        /// Resource byte offset inside `buffer` (aligned to sparse block size).
        resource_offset: u64,
        /// Byte size (aligned to sparse block size).
        size: u64,
        /// Backing `VkDeviceMemory` handle (non-null).
        memory: vk::DeviceMemory,
        /// Byte offset inside `memory`.
        memory_offset: u64,
        /// Optional physical frame tracked in L0 [`FrameQueueUseTable`].
        frame_id: Option<PhysFrameId>,
    },
    /// Unbind a sparse `VkBuffer` range (`RebindToZeroPage` or `UnbindNull`).
    Unbind {
        /// Target sparse `VkBuffer`.
        buffer: vk::Buffer,
        /// Virtual byte range to unbind.
        range: SparseRange,
        /// Optional total buffer byte size (for exact buffer-tail validation).
        buffer_size: Option<u64>,
        /// Optional physical frame tracked in L0 [`FrameQueueUseTable`].
        frame_id: Option<PhysFrameId>,
    },
}

impl SparseBindOp {
    /// Returns the target sparse `VkBuffer`.
    #[inline]
    pub const fn buffer(&self) -> vk::Buffer {
        match *self {
            Self::Bind { buffer, .. } | Self::Unbind { buffer, .. } => buffer,
        }
    }

    /// Returns the optional [`PhysFrameId`] associated with this operation.
    #[inline]
    pub const fn frame_id(&self) -> Option<PhysFrameId> {
        match *self {
            Self::Bind { frame_id, .. } | Self::Unbind { frame_id, .. } => frame_id,
        }
    }
}

/// Batch of sparse bind/unbind operations submitted atomically through [`SparseCoordinator`].
#[derive(Clone, Debug, Default)]
pub struct SparseBatch {
    /// Ordered bind and unbind operations.
    pub ops: SmallVec<[SparseBindOp; 8]>,
    /// Additional affected frames whose in-flight reader/writer queues must finish before
    /// this sparse batch executes (in addition to any `frame_id` attached to `ops`).
    pub affected_frames: SmallVec<[PhysFrameId; 8]>,
    /// Optional explicit extra timeline waits merged into Step 1.
    pub extra_waits: WaitSet,
    /// Optional explicit override for unbind mode (defaults to device quirk / `ZeroPage`).
    pub unbind_mode_override: Option<SparseUnbindMode>,
}

impl SparseBatch {
    /// Creates an empty [`SparseBatch`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a [`SparseBindOp::Bind`] entry, coalescing contiguous binds targeting the same
    /// chunk `VkBuffer` and backing `VkDeviceMemory` into a single `VkSparseMemoryBind`.
    pub fn push_bind(
        &mut self,
        buffer: vk::Buffer,
        resource_offset: u64,
        size: u64,
        memory: vk::DeviceMemory,
        memory_offset: u64,
        frame_id: Option<PhysFrameId>,
    ) -> &mut Self {
        if let Some(SparseBindOp::Bind {
            buffer: prev_buf,
            resource_offset: prev_res_off,
            size: prev_size,
            memory: prev_mem,
            memory_offset: prev_mem_off,
            ..
        }) = self.ops.last_mut()
            && *prev_buf == buffer
            && *prev_mem == memory
            && prev_res_off.checked_add(*prev_size) == Some(resource_offset)
            && prev_mem_off.checked_add(*prev_size) == Some(memory_offset)
            && let Some(new_size) = prev_size.checked_add(size)
        {
            *prev_size = new_size;
            if let Some(fid) = frame_id {
                self.affected_frames.push(fid);
            }
            return self;
        }
        self.ops.push(SparseBindOp::Bind {
            buffer,
            resource_offset,
            size,
            memory,
            memory_offset,
            frame_id,
        });
        self
    }

    /// Appends a [`SparseBindOp::Unbind`] entry.
    pub fn push_unbind(
        &mut self,
        buffer: vk::Buffer,
        range: SparseRange,
        buffer_size: Option<u64>,
        frame_id: Option<PhysFrameId>,
    ) -> &mut Self {
        self.ops.push(SparseBindOp::Unbind {
            buffer,
            range,
            buffer_size,
            frame_id,
        });
        self
    }
}

/// Pure, pre-validated 4-step sparse execution plan (testable without live Vulkan calls).
#[derive(Clone, Debug)]
pub struct SparseBindPlan {
    /// Deduplicated timeline waits on all active reader/writer queues (`Wait-before-Signal`).
    pub wait_set: WaitSet,
    /// Per-buffer `VkSparseMemoryBind` arrays ready for `VkSparseBufferMemoryBindInfo`.
    pub buffer_binds: Vec<(vk::Buffer, SmallVec<[vk::SparseMemoryBind; 8]>)>,
    /// Deduplicated physical frames whose `frame_last_bind` must advance on commit.
    pub frames_touched: SmallVec<[PhysFrameId; 8]>,
    /// Effective [`SparseUnbindMode`] applied to any unbind ops in this batch.
    pub effective_unbind_mode: SparseUnbindMode,
}

/// Level 0 (`QueueScheduler`-private) coordinator for cross-queue sparse synchronization.
pub struct SparseCoordinator {
    frame_use: FrameQueueUseTable,
    frame_last_bind: Vec<u64>,
    latest_sparse_ticket: u64,
    zero_page: Option<ZeroPage>,
    block_align: u64,
}

impl SparseCoordinator {
    /// Constructs a pure (non-Vulkan) [`SparseCoordinator`] for unit tests.
    pub fn new_pure(max_frames: usize, block_align: u64) -> Self {
        let cap = max_frames.max(1);
        Self {
            frame_use: FrameQueueUseTable::new(cap),
            frame_last_bind: vec![0u64; cap],
            latest_sparse_ticket: 0,
            zero_page: None,
            block_align: block_align.max(1),
        }
    }

    /// Constructs a Vulkan-backed [`SparseCoordinator`], automatically allocating a
    /// [`ZeroPage`] when `device.quirks().sparse_unbind_zero_page` is active.
    pub fn new_vulkan(
        device: Arc<VulkanDevice>,
        max_frames: usize,
        capture_replay: bool,
    ) -> Self {
        let block_align = device.vulkan_memory_facts().sparse_block_size.max(1);
        let zero_page = ZeroPage::for_device(device, capture_replay);
        let cap = max_frames.max(1);
        Self {
            frame_use: FrameQueueUseTable::new(cap),
            frame_last_bind: vec![0u64; cap],
            latest_sparse_ticket: 0,
            zero_page,
            block_align,
        }
    }

    /// Constructs a Vulkan-backed [`SparseCoordinator`] with an explicitly provided
    /// optional [`ZeroPage`] (useful when tests explicitly select `RebindToZeroPage` or
    /// `UnbindNull`).
    pub fn with_zero_page(
        device: &VulkanDevice,
        max_frames: usize,
        zero_page: Option<ZeroPage>,
    ) -> Self {
        let block_align = device.vulkan_memory_facts().sparse_block_size.max(1);
        let cap = max_frames.max(1);
        Self {
            frame_use: FrameQueueUseTable::new(cap),
            frame_last_bind: vec![0u64; cap],
            latest_sparse_ticket: 0,
            zero_page,
            block_align,
        }
    }

    /// Returns the active default [`SparseUnbindMode`] derived from `ZeroPage` / `DriverQuirks`.
    #[inline]
    pub fn default_unbind_mode(&self) -> SparseUnbindMode {
        unbind_mode_from(self.zero_page.as_ref())
    }

    /// Returns a reference to the optional shared [`ZeroPage`].
    #[inline]
    pub fn zero_page(&self) -> Option<&ZeroPage> {
        self.zero_page.as_ref()
    }

    /// Returns the configured sparse block alignment in bytes.
    #[inline]
    pub const fn block_align(&self) -> u64 {
        self.block_align
    }

    /// Returns the configured physical-frame capacity (`max_frames`).
    #[inline]
    pub fn max_frames(&self) -> usize {
        self.frame_last_bind.len()
    }

    /// Validates that every [`PhysFrameId`] in `frames` lies within `0..self.max_frames()`.
    ///
    /// Rejecting out-of-bounds frame IDs prevents silently dropping sparse or cross-queue
    /// synchronization barriers.
    pub fn validate_frames(&self, frames: &[PhysFrameId]) -> Result<(), SchedulerError> {
        let cap = self.frame_last_bind.len();
        for &fid in frames {
            if fid.index() >= cap {
                return Err(SchedulerError::InvalidArgument(format!(
                    "PhysFrameId({}) is out of bounds for SparseCoordinator max_frames={cap}",
                    fid.0
                )));
            }
        }
        Ok(())
    }

    /// Returns the most recent `SparseBind` timeline value committed for `frame_id`.
    #[inline]
    pub fn frame_last_bind(&self, frame_id: PhysFrameId) -> u64 {
        self.frame_last_bind
            .get(frame_id.index())
            .copied()
            .unwrap_or(0)
    }

    /// Returns the highest `SparseBind` timeline value committed across all frames.
    #[inline]
    pub const fn latest_sparse_ticket(&self) -> u64 {
        self.latest_sparse_ticket
    }

    /// Returns a read-only view of the L0 [`FrameQueueUseTable`].
    #[inline]
    pub fn frame_use_table(&self) -> &FrameQueueUseTable {
        &self.frame_use
    }

    /// Records that `role` submitted GPU work touching `frames` at `ticket_value`.
    pub fn record_submission_use(
        &mut self,
        role: QueueRole,
        frames: &[PhysFrameId],
        ticket_value: u64,
    ) {
        if ticket_value == 0 {
            return;
        }
        let q_idx = queue_role_index(role);
        for &frame_id in frames {
            self.frame_use.record_use(frame_id, q_idx, ticket_value);
        }
    }

    /// Records that a sparse bind/unbind touching `frames` committed with `t_bind`.
    pub fn record_bind_committed(&mut self, frames: &[PhysFrameId], t_bind: u64) {
        if t_bind == 0 {
            return;
        }
        self.latest_sparse_ticket = self.latest_sparse_ticket.max(t_bind);
        for &frame_id in frames {
            if let Some(slot) = self.frame_last_bind.get_mut(frame_id.index()) {
                *slot = (*slot).max(t_bind);
            }
        }
    }

    /// Restores `latest_sparse_ticket` and per-frame bind watermarks if a speculatively
    /// planned sparse bind fails on the physical queue owner without losing the device.
    pub(crate) fn rollback_bind(
        &mut self,
        prev_latest: u64,
        failed_t_bind: u64,
        prev_frame_binds: &[(PhysFrameId, u64)],
    ) {
        if self.latest_sparse_ticket == failed_t_bind {
            self.latest_sparse_ticket = prev_latest;
        }
        for &(frame_id, prev_val) in prev_frame_binds {
            if let Some(slot) = self.frame_last_bind.get_mut(frame_id.index())
                && *slot == failed_t_bind
            {
                *slot = prev_val;
            }
        }
    }

    /// Steps 1 & 2 of the 4-step protocol: collects active reader/writer queue waits from
    /// L0 [`FrameQueueUseTable`] and builds validated `VkSparseMemoryBind` arrays.
    ///
    /// Does not mutate coordinator state; safe to abort cleanly if validation or submission fails.
    pub fn plan_batch(
        &self,
        batch: &SparseBatch,
        completed: &[u64; MAX_QUEUES],
    ) -> Result<SparseBindPlan, SchedulerError> {
        let mut frames_touched: SmallVec<[PhysFrameId; 8]> = SmallVec::new();
        let mut push_unique_frame = |fid: PhysFrameId| {
            if !frames_touched.contains(&fid) {
                frames_touched.push(fid);
            }
        };
        for &fid in &batch.affected_frames {
            push_unique_frame(fid);
        }
        for op in &batch.ops {
            if let Some(fid) = op.frame_id() {
                push_unique_frame(fid);
            }
        }
        self.validate_frames(&frames_touched)?;

        // Step 1: Collect every active reader/writer queue timeline ticket from FrameQueueUseTable.
        let mut wait_set = WaitSet::new();
        let sparse_idx = queue_role_index(QueueRole::SparseBind);
        for &fid in &frames_touched {
            for (q_idx, val) in self.frame_use.cross_queue_waits(fid, sparse_idx, completed) {
                if let Some(role) = queue_role_from_index(q_idx) {
                    wait_set.add_all_commands(QueueTicket::new(role, val));
                }
            }
        }
        wait_set.prune_completed(completed);
        // Preserve explicit caller-supplied `batch.extra_waits` so cross-queue GPU memory
        // dependencies are never stripped prematurely by `vkGetSemaphoreCounterValue`.
        wait_set.merge(&batch.extra_waits);

        // Step 2: Build validated VkSparseMemoryBind payloads grouped per target VkBuffer.
        let effective_unbind_mode = batch
            .unbind_mode_override
            .unwrap_or_else(|| self.default_unbind_mode());
        let mut buffer_binds: Vec<(vk::Buffer, SmallVec<[vk::SparseMemoryBind; 8]>)> = Vec::new();

        for op in &batch.ops {
            let buf = op.buffer();
            if buf == vk::Buffer::null() {
                return Err(SchedulerError::InvalidArgument(
                    "sparse bind/unbind operation requires a non-null VkBuffer handle".into(),
                ));
            }
            let entry = if let Some(existing) = buffer_binds.iter_mut().find(|(b, _)| *b == buf) {
                &mut existing.1
            } else {
                buffer_binds.push((buf, SmallVec::new()));
                &mut buffer_binds.last_mut().expect("just pushed").1
            };

            match *op {
                SparseBindOp::Bind {
                    resource_offset,
                    size,
                    memory,
                    memory_offset,
                    ..
                } => {
                    let bind = build_sparse_bind(
                        resource_offset,
                        size,
                        memory,
                        memory_offset,
                        self.block_align,
                    )?;
                    entry.push(bind);
                }
                SparseBindOp::Unbind {
                    range, buffer_size, ..
                } => {
                    let binds = build_sparse_unbind_binds(
                        &[range],
                        effective_unbind_mode,
                        self.block_align,
                        buffer_size,
                    )?;
                    entry.extend(binds);
                }
            }
        }

        Ok(SparseBindPlan {
            wait_set,
            buffer_binds,
            frames_touched,
            effective_unbind_mode,
        })
    }

    /// Executes the full 4-step cross-queue `vkQueueBindSparse` protocol on `QueueRole::SparseBind`.
    ///
    /// On error (including `VK_ERROR_DEVICE_LOST`), coordinator state is rolled back cleanly
    /// without advancing `frame_last_bind` or `TimelinePool::last_submitted`.
    ///
    /// # Safety
    /// - Every `vk::Buffer` and non-null `vk::DeviceMemory` handle in `batch` (including any
    ///   `unbind_mode_override` `RebindToZeroPage::memory`) must be a valid, live handle created
    ///   from `device`, must remain alive until the returned `QueueTicket` completes, and must
    ///   satisfy Vulkan sparse buffer bind/residency requirements (`VK_BUFFER_CREATE_SPARSE_*`,
    ///   compatible `memoryTypeBits`, and in-bounds offsets).
    pub unsafe fn execute_batch(
        &mut self,
        device: &VulkanDevice,
        timelines: &TimelinePool,
        batch: &SparseBatch,
    ) -> Result<(QueueTicket, WaitSet), SchedulerError> {
        if device.raw().handle() != timelines.device().raw().handle() {
            return Err(SchedulerError::InvalidArgument(
                "TimelinePool and VulkanDevice must belong to the same VkDevice".into(),
            ));
        }
        let sparse_queue = &device.queues().sparse_bind;
        if !sparse_queue.supports_sparse {
            return Err(SchedulerError::InvalidQueue {
                role: QueueRole::SparseBind,
                reason: "queue family does not support VK_QUEUE_SPARSE_BINDING_BIT",
            });
        }

        let completed = timelines.poll_all_completed()?;
        let plan = self.plan_batch(batch, &completed)?;
        if plan.buffer_binds.is_empty() && plan.wait_set.is_empty() {
            return Ok((
                QueueTicket::new(
                    QueueRole::SparseBind,
                    timelines.last_submitted(QueueRole::SparseBind),
                ),
                WaitSet::new(),
            ));
        }

        // Step 3: Reserve monotonic T_bind and submit vkQueueBindSparse with Wait-before-Signal.
        let t_bind = timelines.reserve_next(QueueRole::SparseBind);
        let (wait_sems, wait_vals) = plan.wait_set.to_vk_sparse_waits(timelines);
        let signal_sems = [timelines.semaphore(QueueRole::SparseBind)];
        let signal_vals = [t_bind];

        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_vals);
        if !wait_vals.is_empty() {
            timeline_info = timeline_info.wait_semaphore_values(&wait_vals);
        }

        let buf_bind_infos: SmallVec<[vk::SparseBufferMemoryBindInfo<'_>; 4]> = plan
            .buffer_binds
            .iter()
            .map(|(buf, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buf)
                    .binds(binds)
            })
            .collect();

        let mut bind_info = vk::BindSparseInfo::default()
            .push_next(&mut timeline_info)
            .signal_semaphores(&signal_sems);
        if !wait_sems.is_empty() {
            bind_info = bind_info.wait_semaphores(&wait_sems);
        }
        if !buf_bind_infos.is_empty() {
            bind_info = bind_info.buffer_binds(&buf_bind_infos);
        }

        let submit_res = sparse_queue.with_exec_lock(|vk_q| {
            // SAFETY: Underlying `VkQueue` is serialized by its Level 1 `exec_lock`;
            // `TimelinePool` shares `device` (verified above); caller guarantees all raw
            // `VkBuffer` and `VkDeviceMemory` handles in `batch` are live and valid.
            unsafe {
                device
                    .raw()
                    .queue_bind_sparse(vk_q, &[bind_info], vk::Fence::null())
            }
        });
        submit_res.vk_ctx("vkQueueBindSparse")?;

        // Commit ONLY after VK_SUCCESS!
        timelines.record_submitted(QueueRole::SparseBind, t_bind);
        self.record_bind_committed(&plan.frames_touched, t_bind);
        Ok((QueueTicket::new(QueueRole::SparseBind, t_bind), plan.wait_set))
    }

    /// Step 4: Collects automatic `(SparseBind, T_bind)` waits (including `latest_sparse_ticket`
    /// for BDA / untracked submissions with empty `frames` or `frame_id: None`, per plan §3.5
    /// step 3) and optional cross-queue frame read/write waits required before `target_role`
    /// accesses `frames`.
    pub fn collect_waits_for_submission(
        &self,
        target_role: QueueRole,
        frames: &[PhysFrameId],
        completed: &[u64; MAX_QUEUES],
        include_cross_queue_rw: bool,
    ) -> Result<WaitSet, SchedulerError> {
        self.validate_frames(frames)?;
        let mut waits = WaitSet::new();
        let sparse_idx = queue_role_index(QueueRole::SparseBind);
        let sparse_done = completed[sparse_idx];
        let target_idx = queue_role_index(target_role);

        // Plan §3.5 step 3: every subsequent vkQueueSubmit2 across queues waits on the latest
        // unretired sparse bind ticket (pruned automatically once retired).
        if self.latest_sparse_ticket > sparse_done {
            waits.add_all_commands(QueueTicket::new(
                QueueRole::SparseBind,
                self.latest_sparse_ticket,
            ));
        }

        for &fid in frames {
            let t_bind = self.frame_last_bind(fid);
            if t_bind > sparse_done {
                waits.add_all_commands(QueueTicket::new(QueueRole::SparseBind, t_bind));
            }
            if include_cross_queue_rw {
                for (q_idx, val) in self.frame_use.cross_queue_waits(fid, target_idx, completed) {
                    if let Some(role) = queue_role_from_index(q_idx) {
                        waits.add_all_commands(QueueTicket::new(role, val));
                    }
                }
            }
        }
        Ok(waits)
    }

    /// Step 4 (backing recycling): Returns the `(SparseBind, T_bind)` ticket that transitively
    /// guarantees all pre-unbind GPU readers/writers and the unbind itself have retired before
    /// physical `BackingSlot` memory is reused.
    pub fn backing_recycle_ticket(&self, frames: &[PhysFrameId]) -> QueueTicket {
        let mut max_bind = 0u64;
        for &fid in frames {
            max_bind = max_bind.max(self.frame_last_bind(fid));
        }
        QueueTicket::new(QueueRole::SparseBind, max_bind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use vk_backend::ZERO_PAGE_BYTES;

    #[test]
    fn four_step_protocol_collects_reader_waits_and_injects_bind_wait_for_subsequent_submits() {
        let mut coord = SparseCoordinator::new_pure(64, ZERO_PAGE_BYTES);
        let f0 = PhysFrameId(3);
        let f1 = PhysFrameId(7);

        // Step 0: Direct read f0 at ticket 4, AsyncCompute wrote f0 at ticket 9, AsyncCopy read f1 at ticket 2.
        coord.record_submission_use(QueueRole::Direct, &[f0], 4);
        coord.record_submission_use(QueueRole::AsyncCompute, &[f0], 9);
        coord.record_submission_use(QueueRole::AsyncCopy, &[f1], 2);

        let fake_buf = vk::Buffer::from_raw(0x1000);
        let fake_zero = vk::DeviceMemory::from_raw(0x2000);

        let mut batch = SparseBatch::new();
        batch.push_unbind(
            fake_buf,
            SparseRange::new(0, 2 * ZERO_PAGE_BYTES),
            None,
            Some(f0),
        );
        batch.affected_frames.push(f1);
        batch.unbind_mode_override = Some(SparseUnbindMode::RebindToZeroPage {
            memory: fake_zero,
            page_size: ZERO_PAGE_BYTES,
        });

        // Assume AsyncCopy ticket 2 already completed, while Direct(4) and AsyncCompute(9) are in flight.
        let mut completed = [0u64; MAX_QUEUES];
        completed[queue_role_index(QueueRole::AsyncCopy)] = 2;

        let plan = coord.plan_batch(&batch, &completed).expect("plan_batch");
        // Wait-before-Signal: must wait on Direct(4) and AsyncCompute(9), NOT completed AsyncCopy(2).
        assert_eq!(plan.wait_set.len(), 2);
        assert_eq!(
            plan.wait_set.get(QueueRole::Direct).unwrap().ticket.value,
            4
        );
        assert_eq!(
            plan.wait_set
                .get(QueueRole::AsyncCompute)
                .unwrap()
                .ticket
                .value,
            9
        );
        assert!(plan.wait_set.get(QueueRole::AsyncCopy).is_none());

        // RebindToZeroPage must split 2 * 64 KiB into 2 aliased zero-page binds.
        assert_eq!(plan.buffer_binds.len(), 1);
        assert_eq!(plan.buffer_binds[0].1.len(), 2);
        assert_eq!(plan.buffer_binds[0].1[0].memory, fake_zero);
        assert_eq!(plan.buffer_binds[0].1[1].memory, fake_zero);

        // Commit T_bind = 15.
        coord.record_bind_committed(&plan.frames_touched, 15);

        // Step 4: Subsequent Direct submission touching f0 (or empty BDA frames!) MUST wait on (SparseBind, 15).
        let downstream = coord
            .collect_waits_for_submission(QueueRole::Direct, &[f0], &completed, false)
            .expect("collect_waits");
        assert_eq!(downstream.len(), 1);
        assert_eq!(
            downstream.get(QueueRole::SparseBind).unwrap().ticket,
            QueueTicket::new(QueueRole::SparseBind, 15)
        );
        let bda_untracked = coord
            .collect_waits_for_submission(QueueRole::AsyncCompute, &[], &completed, false)
            .expect("collect_waits empty BDA frames");
        assert_eq!(
            bda_untracked.get(QueueRole::SparseBind).unwrap().ticket,
            QueueTicket::new(QueueRole::SparseBind, 15)
        );
        assert_eq!(
            coord.backing_recycle_ticket(&[f0, f1]),
            QueueTicket::new(QueueRole::SparseBind, 15)
        );

        // Once SparseBind(15) completes, downstream wait is pruned away cleanly.
        completed[queue_role_index(QueueRole::SparseBind)] = 15;
        let downstream_done = coord
            .collect_waits_for_submission(QueueRole::Direct, &[f0], &completed, false)
            .expect("collect_waits done");
        assert!(downstream_done.is_empty());

        // Out-of-bounds PhysFrameId and null VkBuffer are rejected explicitly.
        assert!(
            coord
                .collect_waits_for_submission(QueueRole::Direct, &[PhysFrameId(999)], &completed, false)
                .is_err()
        );
        let mut bad_buf_batch = SparseBatch::new();
        bad_buf_batch.push_unbind(vk::Buffer::null(), SparseRange::new(0, ZERO_PAGE_BYTES), None, None);
        assert!(coord.plan_batch(&bad_buf_batch, &completed).is_err());
    }
}

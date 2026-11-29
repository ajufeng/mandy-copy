//! Pure Level 0 planning state for Vulkan and Mock backends (ZERO `vkQueueSubmit2` /
//! `vkQueueBindSparse` calls — all queue execution lives in [`super::queue_owner`]).

use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use smallvec::SmallVec;
use vk_backend::{DeviceFaultReport, QueueRole, VulkanDevice};
use vk_memory::{MAX_QUEUES, PhysFrameId};

use crate::error::SchedulerError;
use crate::sparse::{SparseBatch, SparseBindPlan, SparseCoordinator};
use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitSet, queue_role_index,
};

use super::SubmitWork;
use super::queue_owner::SparseUndo;

/// Shared synchronization state allowing caller threads and mock queue-owner threads to
/// observe and advance Mock timelines without ever blocking the L0 scheduler actor.
#[derive(Default)]
pub(super) struct MockTimelineSync {
    state: Mutex<MockTimelineCounters>,
    cv: Condvar,
}

#[derive(Default, Clone, Copy)]
struct MockTimelineCounters {
    submitted: [u64; QUEUE_ROLE_COUNT],
    completed: [u64; QUEUE_ROLE_COUNT],
}

impl MockTimelineSync {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn record_submitted(&self, role: QueueRole, signal_val: u64, auto_retire: bool) {
        let idx = queue_role_index(role);
        let mut s = self.state.lock();
        s.submitted[idx] = s.submitted[idx].max(signal_val);
        if auto_retire {
            s.completed[idx] = s.completed[idx].max(signal_val);
        }
        self.cv.notify_all();
    }

    pub(super) fn complete(&self, role: QueueRole, completed_val: u64) {
        let idx = queue_role_index(role);
        let mut s = self.state.lock();
        s.completed[idx] = s.completed[idx].max(completed_val);
        self.cv.notify_all();
    }

    pub(super) fn snapshot_submitted(&self) -> [u64; QUEUE_ROLE_COUNT] {
        self.state.lock().submitted
    }

    pub(super) fn snapshot_completed(&self) -> [u64; QUEUE_ROLE_COUNT] {
        self.state.lock().completed
    }

    pub(super) fn notify_all(&self) {
        let _guard = self.state.lock();
        self.cv.notify_all();
    }

    pub(super) fn wait_ticket_slice(&self, ticket: QueueTicket, slice: Duration) -> bool {
        if ticket.value == 0 {
            return true;
        }
        let idx = queue_role_index(ticket.role);
        let mut s = self.state.lock();
        if s.completed[idx] >= ticket.value {
            return true;
        }
        let _ = self.cv.wait_for(&mut s, slice);
        s.completed[idx] >= ticket.value
    }

    pub(super) fn wait_idle_slice(&self, slice: Duration) -> bool {
        let mut s = self.state.lock();
        let is_idle = |c: &MockTimelineCounters| {
            (0..QUEUE_ROLE_COUNT).all(|i| c.completed[i] >= c.submitted[i])
        };
        if is_idle(&s) {
            return true;
        }
        let _ = self.cv.wait_for(&mut s, slice);
        is_idle(&s)
    }
}

pub(super) struct VulkanActorState {
    pub(super) device: Arc<VulkanDevice>,
    pub(super) timelines: Arc<TimelinePool>,
    pub(super) sparse: SparseCoordinator,
}

pub(super) struct MockActorState {
    pub(super) sparse: SparseCoordinator,
    pub(super) next_values: [u64; QUEUE_ROLE_COUNT],
    pub(super) sync: Arc<MockTimelineSync>,
}

pub(super) enum ActorBackend {
    Vulkan(VulkanActorState),
    Mock(MockActorState),
}

/// Result of L0 pure sparse planning (either a no-op or a reserved `t_bind` + plan for the
/// `SparseBind` physical queue owner thread).
pub(super) enum PlannedSparse {
    NoOp(QueueTicket),
    Submit {
        plan: Box<SparseBindPlan>,
        t_bind: u64,
        undo: SparseUndo,
    },
}

impl ActorBackend {
    pub(super) fn poll_completed_all(&mut self) -> Result<[u64; MAX_QUEUES], SchedulerError> {
        match self {
            Self::Vulkan(v) => v.timelines.poll_all_completed(),
            Self::Mock(m) => {
                let mut out = [0u64; MAX_QUEUES];
                let completed = m.sync.snapshot_completed();
                out[..QUEUE_ROLE_COUNT].copy_from_slice(&completed);
                Ok(out)
            }
        }
    }

    pub(super) fn is_gpu_idle(&self, completed: &[u64; MAX_QUEUES]) -> bool {
        match self {
            Self::Vulkan(v) => ALL_QUEUE_ROLES.iter().all(|&r| {
                let idx = queue_role_index(r);
                completed[idx] >= v.timelines.last_submitted(r)
            }),
            Self::Mock(m) => {
                let submitted = m.sync.snapshot_submitted();
                (0..QUEUE_ROLE_COUNT).all(|i| completed[i] >= submitted[i])
            }
        }
    }

    pub(super) fn last_submitted_array(&self) -> [u64; QUEUE_ROLE_COUNT] {
        match self {
            Self::Vulkan(v) => {
                core::array::from_fn(|i| v.timelines.last_submitted(ALL_QUEUE_ROLES[i]))
            }
            Self::Mock(m) => m.sync.snapshot_submitted(),
        }
    }

    pub(super) fn sparse_mut(&mut self) -> &mut SparseCoordinator {
        match self {
            Self::Vulkan(v) => &mut v.sparse,
            Self::Mock(m) => &mut m.sparse,
        }
    }

    fn reserve_next(&mut self, role: QueueRole) -> u64 {
        match self {
            Self::Vulkan(v) => v.timelines.reserve_next(role),
            Self::Mock(m) => {
                let idx = queue_role_index(role);
                let val = m.next_values[idx];
                m.next_values[idx] += 1;
                val
            }
        }
    }

    /// Pure L0 planning for a work submission: validates frames, builds the deduplicated
    /// `WaitSet`, reserves the monotonic `signal_val`, and updates L0 `FrameQueueUseTable`.
    ///
    /// Makes ZERO Vulkan queue calls and acquires ZERO driver/submit-gate locks.
    pub(super) fn plan_work_submit(
        &mut self,
        role: QueueRole,
        work: &SubmitWork,
        relay_waits: &WaitSet,
    ) -> Result<(u64, WaitSet), SchedulerError> {
        let completed = self.poll_completed_all()?;
        let mut waits = self.sparse_mut().collect_waits_for_submission(
            role,
            &work.touched_frames,
            &completed,
            work.include_cross_queue_frame_waits,
        )?;
        waits.merge(relay_waits);
        waits.prune_completed(&completed);
        // Preserve explicit caller-supplied `work.extra_waits` verbatim (never prune them on
        // `vkGetSemaphoreCounterValue`): waiting on an already-signaled timeline semaphore is
        // zero-stall and preserves cross-queue GPU memory-visibility edges under SyncVal.
        waits.merge(&work.extra_waits);

        let signal_val = self.reserve_next(role);
        self.sparse_mut()
            .record_submission_use(role, &work.touched_frames, signal_val);
        Ok((signal_val, waits))
    }

    /// Pure L0 planning for a 4-step cross-queue sparse bind/unbind batch.
    ///
    /// Makes ZERO Vulkan queue calls; returns a [`PlannedSparse`] handed to `SparseBind`'s
    /// physical queue owner thread along with an exact [`SparseUndo`] rollback record.
    pub(super) fn plan_sparse_submit(
        &mut self,
        batch: &SparseBatch,
    ) -> Result<PlannedSparse, SchedulerError> {
        if let Self::Vulkan(v) = self
            && !v.device.queues().sparse_bind.supports_sparse
        {
            return Err(SchedulerError::InvalidQueue {
                role: QueueRole::SparseBind,
                reason: "queue family does not support VK_QUEUE_SPARSE_BINDING_BIT",
            });
        }

        let completed = self.poll_completed_all()?;
        let plan = self.sparse_mut().plan_batch(batch, &completed)?;
        if plan.buffer_binds.is_empty() && plan.wait_set.is_empty() {
            let last = self.last_submitted_array()[queue_role_index(QueueRole::SparseBind)];
            return Ok(PlannedSparse::NoOp(QueueTicket::new(
                QueueRole::SparseBind,
                last,
            )));
        }

        let t_bind = self.reserve_next(QueueRole::SparseBind);
        let sparse = self.sparse_mut();
        let prev_latest_ticket = sparse.latest_sparse_ticket();
        let mut prev_frame_binds: SmallVec<[(PhysFrameId, u64); 8]> = SmallVec::new();
        for &fid in &plan.frames_touched {
            prev_frame_binds.push((fid, sparse.frame_last_bind(fid)));
        }
        sparse.record_bind_committed(&plan.frames_touched, t_bind);

        Ok(PlannedSparse::Submit {
            plan: Box::new(plan),
            t_bind,
            undo: SparseUndo {
                prev_latest_ticket,
                prev_frame_binds,
            },
        })
    }

    pub(super) fn query_device_fault(&self) -> Option<DeviceFaultReport> {
        match self {
            Self::Vulkan(v) => match v.device.query_device_fault() {
                Ok(report) => report,
                Err(err) => {
                    tracing::warn!("vkGetDeviceFaultInfoEXT failed during DeviceLost dump: {err}");
                    None
                }
            },
            Self::Mock(_) => None,
        }
    }

    /// Safely drains all GPU work AFTER all physical queue-owner threads have been joined,
    /// BEFORE dropping `TimelinePool` and `ZeroPage`.
    ///
    /// Always invokes `vkDeviceWaitIdle` (spec-legal even on genuine `VK_ERROR_DEVICE_LOST`
    /// and mandatory after simulated `inject_device_lost` so `vkDestroySemaphore` / `ZeroPage`
    /// never destroy in-use handles — `VUID-vkDestroySemaphore-semaphore-05149`).
    pub(super) fn drain_for_drop(&mut self, timeout: Duration, genuine_device_lost: bool) {
        match self {
            Self::Vulkan(v) => {
                if !genuine_device_lost {
                    let _ = v.timelines.wait_idle(timeout);
                }
                let _ = v.device.wait_idle();
                // Wait briefly for any caller thread exiting its 5 ms `wait_ticket`/`wait_idle`
                // slice to drop its cloned `Arc<TimelinePool>` so semaphores destroy cleanly
                // before `QueueScheduler::drop` returns.
                let deadline = Instant::now() + timeout.min(Duration::from_secs(1));
                while Arc::strong_count(&v.timelines) > 1 && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Self::Mock(m) => {
                m.sync.notify_all();
            }
        }
    }
}

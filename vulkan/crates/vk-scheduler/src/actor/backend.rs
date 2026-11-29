//! Vulkan 1.3 (`vkQueueSubmit2` / `vkQueueBindSparse`) and deterministic Mock
//! execution backends owned exclusively by the single-threaded Level 0 actor.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::{Condvar, Mutex};
use smallvec::SmallVec;
use vk_backend::{DeviceFaultReport, QueueRole, VulkanDevice};
use vk_memory::MAX_QUEUES;

use crate::error::{SchedulerError, VkResultExt};
use crate::sparse::{SparseBatch, SparseCoordinator};
use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitSet, queue_role_index,
};

use super::SubmitWork;

/// Shared synchronization state allowing caller threads to wait on Mock timelines
/// without ever blocking the single-owner Level 0 scheduler actor thread.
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

    pub(super) fn update(&self, submitted: [u64; QUEUE_ROLE_COUNT], completed: [u64; QUEUE_ROLE_COUNT]) {
        let mut s = self.state.lock();
        s.submitted = submitted;
        s.completed = completed;
        self.cv.notify_all();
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
    pub(super) submitted: [u64; QUEUE_ROLE_COUNT],
    pub(super) completed: [u64; QUEUE_ROLE_COUNT],
    pub(super) auto_retire: bool,
    pub(super) sync: Arc<MockTimelineSync>,
}

pub(super) enum ActorBackend {
    Vulkan(VulkanActorState),
    Mock(MockActorState),
}

impl ActorBackend {
    pub(super) fn poll_completed_all(&mut self) -> Result<[u64; MAX_QUEUES], SchedulerError> {
        match self {
            Self::Vulkan(v) => v.timelines.poll_all_completed(),
            Self::Mock(m) => {
                let mut out = [0u64; MAX_QUEUES];
                out[..QUEUE_ROLE_COUNT].copy_from_slice(&m.completed);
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
            Self::Mock(m) => (0..QUEUE_ROLE_COUNT).all(|i| m.completed[i] >= m.submitted[i]),
        }
    }

    pub(super) fn last_submitted_array(&self) -> [u64; QUEUE_ROLE_COUNT] {
        match self {
            Self::Vulkan(v) => {
                core::array::from_fn(|i| v.timelines.last_submitted(ALL_QUEUE_ROLES[i]))
            }
            Self::Mock(m) => m.submitted,
        }
    }

    pub(super) fn sparse_mut(&mut self) -> &mut SparseCoordinator {
        match self {
            Self::Vulkan(v) => &mut v.sparse,
            Self::Mock(m) => &mut m.sparse,
        }
    }

    /// Submits `work` to `role` via `vkQueueSubmit2` (or mock backend).
    ///
    /// # Safety
    /// Any `vk::CommandBuffer` in `work.command_buffers` must be a valid, executable primary
    /// command buffer created from the scheduler's `VulkanDevice` on `role`'s queue family,
    /// and all resources it references must remain alive until the returned ticket retires.
    pub(super) unsafe fn submit_work(
        &mut self,
        role: QueueRole,
        work: &SubmitWork,
        relay_waits: &WaitSet,
    ) -> Result<(QueueTicket, WaitSet), SchedulerError> {
        let completed = self.poll_completed_all()?;
        let mut waits = self.sparse_mut().collect_waits_for_submission(
            role,
            &work.touched_frames,
            &completed,
            work.include_cross_queue_frame_waits,
        )?;
        waits.merge(&work.extra_waits);
        waits.merge(relay_waits);
        waits.prune_completed(&completed);

        match self {
            Self::Vulkan(v) => {
                let signal_val = v.timelines.reserve_next(role);
                let wait_infos = waits.to_vk_submit_infos(&v.timelines);
                let cmd_infos: SmallVec<[vk::CommandBufferSubmitInfo<'_>; 4]> = work
                    .command_buffers
                    .iter()
                    .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb))
                    .collect();
                let signal_stage = if work.signal_stage_mask.is_empty() {
                    vk::PipelineStageFlags2::ALL_COMMANDS
                } else {
                    work.signal_stage_mask
                };
                let signal_infos = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(v.timelines.semaphore(role))
                    .value(signal_val)
                    .stage_mask(signal_stage)];

                let submit_info = vk::SubmitInfo2::default()
                    .wait_semaphore_infos(&wait_infos)
                    .command_buffer_infos(&cmd_infos)
                    .signal_semaphore_infos(&signal_infos);

                let q = v.device.queues().by_role(role);
                let submit_res = q.with_exec_lock(|vk_q| {
                    // SAFETY: Queue access is serialized by the unified Level 1 `exec_lock`;
                    // timeline semaphores belong to `v.device`; caller upholds command-buffer
                    // validity and resource lifetime per `submit_work`'s `# Safety` contract.
                    unsafe {
                        v.device
                            .raw()
                            .queue_submit2(vk_q, &[submit_info], vk::Fence::null())
                    }
                });
                submit_res.vk_ctx("vkQueueSubmit2")?;

                v.timelines.record_submitted(role, signal_val);
                v.sparse
                    .record_submission_use(role, &work.touched_frames, signal_val);
                Ok((QueueTicket::new(role, signal_val), waits))
            }
            Self::Mock(m) => {
                let idx = queue_role_index(role);
                let signal_val = m.next_values[idx];
                m.next_values[idx] += 1;
                m.submitted[idx] = signal_val;
                if m.auto_retire {
                    m.completed[idx] = signal_val;
                }
                m.sync.update(m.submitted, m.completed);
                m.sparse
                    .record_submission_use(role, &work.touched_frames, signal_val);
                Ok((QueueTicket::new(role, signal_val), waits))
            }
        }
    }

    /// Executes a 4-step cross-queue sparse bind/unbind batch.
    ///
    /// # Safety
    /// Caller guarantees every `vk::Buffer` and non-null `vk::DeviceMemory` in `batch`
    /// belongs to the scheduler's `VulkanDevice` and satisfies Vulkan sparse bind rules.
    pub(super) unsafe fn submit_sparse(
        &mut self,
        batch: &SparseBatch,
    ) -> Result<(QueueTicket, WaitSet), SchedulerError> {
        match self {
            Self::Vulkan(v) => {
                // SAFETY: Caller guarantees raw sparse handles in `batch` are valid on `v.device`.
                unsafe { v.sparse.execute_batch(&v.device, &v.timelines, batch) }
            }
            Self::Mock(m) => {
                let mut completed = [0u64; MAX_QUEUES];
                completed[..QUEUE_ROLE_COUNT].copy_from_slice(&m.completed);
                let plan = m.sparse.plan_batch(batch, &completed)?;
                if plan.buffer_binds.is_empty() && plan.wait_set.is_empty() {
                    return Ok((
                        QueueTicket::new(
                            QueueRole::SparseBind,
                            m.submitted[queue_role_index(QueueRole::SparseBind)],
                        ),
                        WaitSet::new(),
                    ));
                }
                let idx = queue_role_index(QueueRole::SparseBind);
                let t_bind = m.next_values[idx];
                m.next_values[idx] += 1;
                m.submitted[idx] = t_bind;
                if m.auto_retire {
                    m.completed[idx] = t_bind;
                }
                m.sync.update(m.submitted, m.completed);
                m.sparse.record_bind_committed(&plan.frames_touched, t_bind);
                Ok((QueueTicket::new(QueueRole::SparseBind, t_bind), plan.wait_set))
            }
        }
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

    /// Safely drains all GPU work before dropping `TimelinePool` and `ZeroPage`.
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

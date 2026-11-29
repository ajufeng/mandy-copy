//! Deduplicated per-physical-`VkQueue` owner thread pool with bounded depth-2 handoff
//! channels and non-blocking Dekker-synchronized L0 backlogs (plan v5.1 §1.5 & §3.5).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle, ThreadId};

use ash::vk;
use crossbeam_channel::{Sender, TrySendError};
use smallvec::SmallVec;
use vk_backend::{QueueHandle, QueueRole, VulkanDevice};
use vk_cmd_ir::RecordedCommandList;
use vk_memory::PhysFrameId;

use crate::error::SchedulerError;
use crate::gates::{FenceId, GateResolution};
use crate::sparse::SparseBindPlan;
use crate::submit_gate::SubmitGate;
use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitSet, queue_role_index,
};

use super::backend::MockTimelineSync;
use super::msg::{ReplyTx, SchedulerMsg};
use super::owner_exec::{OwnerExecBackend, owner_thread_main};
use super::{DispatchOutcome, OnDispatchedCallback, SharedState};

/// Bounded handoff channel depth per distinct physical `VkQueue` owner thread.
pub const QUEUE_OWNER_HANDOFF_DEPTH: usize = 2;

/// Rollback record saved by L0 before speculative sparse commit, applied if an owner
/// `vkQueueBindSparse` call fails with a non-`DeviceLost` error.
#[derive(Clone, Debug)]
pub(super) struct SparseUndo {
    pub(super) prev_latest_ticket: u64,
    pub(super) prev_frame_binds: SmallVec<[(PhysFrameId, u64); 8]>,
}

/// Work payload handed from the Level 0 `QueueScheduler` actor to a physical queue owner.
pub(super) enum OwnerJobKind {
    /// Planned `vkQueueSubmit2` batch (or mock work submission).
    SubmitWork {
        role: QueueRole,
        signal_val: u64,
        command_buffers: SmallVec<[vk::CommandBuffer; 4]>,
        waits: WaitSet,
        signal_stage_mask: vk::PipelineStageFlags2,
        resolution: GateResolution,
        fence_signal: Option<(FenceId, u64)>,
        /// Whether `FrameQueueUseTable` was speculatively updated for this submission.
        had_touched_frames: bool,
        /// Keeps recorded command IR alive through submission.
        _recorded_list: Option<Arc<RecordedCommandList>>,
        on_dispatched: Option<OnDispatchedCallback>,
    },
    /// Planned 4-step `vkQueueBindSparse` batch (or mock sparse submission).
    SparseBind {
        plan: Box<SparseBindPlan>,
        t_bind: u64,
        resolution: GateResolution,
        undo: SparseUndo,
    },
    /// Deferred host callback executed strictly in FIFO order on the role's physical owner
    /// without entering [`SubmitGate`].
    Callback {
        cb: Box<dyn FnOnce() + Send>,
        resolution: GateResolution,
        waited_on: WaitSet,
    },
}

/// Single job sent over an owner's bounded depth-2 handoff channel.
pub(super) struct OwnerJob {
    pub(super) kind: OwnerJobKind,
    pub(super) reply: ReplyTx<DispatchOutcome>,
}

/// Execution outcome reported back from a physical queue owner to L0 `QueueScheduler`.
pub(super) enum OwnerJobResult {
    WorkOk {
        ticket: QueueTicket,
        waited_on: WaitSet,
        resolution: GateResolution,
        fence_signal: Option<(FenceId, u64)>,
    },
    SparseOk {
        ticket: QueueTicket,
        waited_on: WaitSet,
        resolution: GateResolution,
    },
    CallbackOk {
        resolution: GateResolution,
        waited_on: WaitSet,
    },
    Failed {
        role: QueueRole,
        ticket: Option<QueueTicket>,
        had_touched_frames: bool,
        sparse_undo: Option<SparseUndo>,
        err: SchedulerError,
    },
}

/// Completion envelope sent back from an owner thread to the Level 0 actor inbox.
pub(super) struct OwnerJobDone {
    pub(super) owner_idx: usize,
    pub(super) reply: ReplyTx<DispatchOutcome>,
    pub(super) result: OwnerJobResult,
}

struct OwnerSlot {
    tx: Option<Sender<OwnerJob>>,
    backlog: VecDeque<OwnerJob>,
    backlog_waiting: Arc<AtomicBool>,
    thread_id: ThreadId,
    join_handle: Option<JoinHandle<()>>,
    in_flight: usize,
}

/// Pool of deduplicated per-physical-`VkQueue` owner threads owned by L0 `SchedulerActor`.
pub(super) struct QueueOwnerPool {
    owners: Vec<OwnerSlot>,
    role_to_owner: [usize; QUEUE_ROLE_COUNT],
}

/// Immutable read-only routing metadata shared with [`super::SchedulerHandle`].
#[derive(Clone, Debug)]
pub(super) struct QueueOwnerMetadata {
    pub(super) owner_thread_ids: Vec<ThreadId>,
    pub(super) role_to_owner: [usize; QUEUE_ROLE_COUNT],
}

impl QueueOwnerPool {
    /// Spawns one owner thread per distinct physical `vk::Queue` handle across all 5 roles.
    pub(super) fn spawn_vulkan(
        device: &Arc<VulkanDevice>,
        timelines: &Arc<TimelinePool>,
        submit_gate: Arc<dyn SubmitGate>,
        shared: Arc<SharedState>,
        actor_tx: Sender<SchedulerMsg>,
        base_thread_name: &str,
    ) -> Result<(Self, QueueOwnerMetadata), SchedulerError> {
        let mut unique_handles: Vec<(vk::Queue, QueueHandle)> = Vec::new();
        let mut role_to_owner = [0usize; QUEUE_ROLE_COUNT];

        for role in ALL_QUEUE_ROLES {
            let qh = device.queues().by_role(role);
            let owner_idx = if let Some(pos) = unique_handles
                .iter()
                .position(|(existing_q, _)| *existing_q == qh.queue)
            {
                pos
            } else {
                let idx = unique_handles.len();
                unique_handles.push((qh.queue, qh.clone()));
                idx
            };
            role_to_owner[queue_role_index(role)] = owner_idx;
        }

        let mut owners = Vec::with_capacity(unique_handles.len());
        let mut owner_thread_ids = Vec::with_capacity(unique_handles.len());

        for (owner_idx, (vk_queue, queue_handle)) in unique_handles.into_iter().enumerate() {
            let exec_backend = OwnerExecBackend::Vulkan {
                device: Arc::clone(device),
                timelines: Arc::clone(timelines),
                vk_queue,
                queue_handle,
            };
            match spawn_owner_slot(
                owner_idx,
                exec_backend,
                Arc::clone(&submit_gate),
                Arc::clone(&shared),
                actor_tx.clone(),
                format!("{base_thread_name}-q{owner_idx}"),
            ) {
                Ok(slot) => {
                    owner_thread_ids.push(slot.thread_id);
                    owners.push(slot);
                }
                Err(err) => {
                    let mut partial = Self {
                        owners,
                        role_to_owner,
                    };
                    partial.shutdown_and_join(&err);
                    return Err(err);
                }
            }
        }

        let meta = QueueOwnerMetadata {
            owner_thread_ids,
            role_to_owner,
        };
        Ok((
            Self {
                owners,
                role_to_owner,
            },
            meta,
        ))
    }

    /// Spawns one owner thread per distinct simulated physical queue group in Mock mode.
    pub(super) fn spawn_mock(
        sync: &Arc<MockTimelineSync>,
        auto_retire: bool,
        physical_groups: [u8; QUEUE_ROLE_COUNT],
        submit_gate: Arc<dyn SubmitGate>,
        shared: Arc<SharedState>,
        actor_tx: Sender<SchedulerMsg>,
        base_thread_name: &str,
    ) -> Result<(Self, QueueOwnerMetadata), SchedulerError> {
        let mut unique_groups: Vec<u8> = Vec::new();
        let mut role_to_owner = [0usize; QUEUE_ROLE_COUNT];

        for (role_idx, &group) in physical_groups.iter().enumerate() {
            let owner_idx = if let Some(pos) = unique_groups.iter().position(|&g| g == group) {
                pos
            } else {
                let idx = unique_groups.len();
                unique_groups.push(group);
                idx
            };
            role_to_owner[role_idx] = owner_idx;
        }

        let mut owners = Vec::with_capacity(unique_groups.len());
        let mut owner_thread_ids = Vec::with_capacity(unique_groups.len());

        for owner_idx in 0..unique_groups.len() {
            let exec_backend = OwnerExecBackend::Mock {
                sync: Arc::clone(sync),
                auto_retire,
            };
            match spawn_owner_slot(
                owner_idx,
                exec_backend,
                Arc::clone(&submit_gate),
                Arc::clone(&shared),
                actor_tx.clone(),
                format!("{base_thread_name}-mq{owner_idx}"),
            ) {
                Ok(slot) => {
                    owner_thread_ids.push(slot.thread_id);
                    owners.push(slot);
                }
                Err(err) => {
                    let mut partial = Self {
                        owners,
                        role_to_owner,
                    };
                    partial.shutdown_and_join(&err);
                    return Err(err);
                }
            }
        }

        let meta = QueueOwnerMetadata {
            owner_thread_ids,
            role_to_owner,
        };
        Ok((
            Self {
                owners,
                role_to_owner,
            },
            meta,
        ))
    }

    #[inline]
    pub(super) fn owner_index(&self, role: QueueRole) -> usize {
        self.role_to_owner[queue_role_index(role)]
    }

    pub(super) fn total_in_flight(&self) -> usize {
        self.owners.iter().map(|o| o.in_flight).sum()
    }

    pub(super) fn total_backlog_len(&self) -> usize {
        self.owners.iter().map(|o| o.backlog.len()).sum()
    }

    #[inline]
    pub(super) fn note_completed(&mut self, owner_idx: usize) {
        if let Some(slot) = self.owners.get_mut(owner_idx) {
            slot.in_flight = slot.in_flight.saturating_sub(1);
        }
    }

    /// Hands `job` to `role`'s physical queue owner strictly WITHOUT blocking L0.
    pub(super) fn dispatch(&mut self, role: QueueRole, job: OwnerJob, shared: &SharedState) {
        let owner_idx = self.owner_index(role);
        let slot = &mut self.owners[owner_idx];
        slot.in_flight += 1;

        if !slot.backlog.is_empty() {
            shared.record_owner_backpressure();
            slot.backlog.push_back(job);
            Self::flush_slot_backlog(slot, shared);
            return;
        }

        let Some(ref tx) = slot.tx else {
            slot.in_flight = slot.in_flight.saturating_sub(1);
            let err = shared
                .current_error()
                .unwrap_or_else(|| shared.make_device_lost_error());
            let _ = job.reply.send(Err(err));
            return;
        };

        match tx.try_send(job) {
            Ok(()) => {}
            Err(TrySendError::Full(job)) => {
                shared.record_owner_backpressure();
                // Formal Dekker ordering: publish `backlog_waiting = true` + `fence(SeqCst)`
                // BEFORE retrying `try_send` so a concurrent owner `rx.recv() + fence(SeqCst)`
                // either opens a slot visible to our retry or observes `backlog_waiting == true`.
                slot.backlog_waiting.store(true, Ordering::Release);
                std::sync::atomic::fence(Ordering::SeqCst);
                match tx.try_send(job) {
                    Ok(()) => {
                        slot.backlog_waiting.store(false, Ordering::Release);
                    }
                    Err(TrySendError::Full(job)) => {
                        slot.backlog.push_back(job);
                    }
                    Err(TrySendError::Disconnected(job)) => {
                        slot.tx = None;
                        Self::fail_disconnected_slot(slot, Some(job), shared);
                    }
                }
            }
            Err(TrySendError::Disconnected(job)) => {
                slot.tx = None;
                Self::fail_disconnected_slot(slot, Some(job), shared);
            }
        }
    }

    pub(super) fn flush_all_backlogs(&mut self, shared: &SharedState) {
        for slot in &mut self.owners {
            if !slot.backlog.is_empty() {
                Self::flush_slot_backlog(slot, shared);
            }
        }
    }

    fn fail_disconnected_slot(
        slot: &mut OwnerSlot,
        failed_job: Option<OwnerJob>,
        shared: &SharedState,
    ) {
        let err = shared
            .current_error()
            .unwrap_or_else(|| shared.make_device_lost_error());
        if let Some(job) = failed_job {
            slot.in_flight = slot.in_flight.saturating_sub(1);
            let _ = job.reply.send(Err(clone_err(&err, shared)));
        }
        while let Some(rem) = slot.backlog.pop_front() {
            slot.in_flight = slot.in_flight.saturating_sub(1);
            let _ = rem.reply.send(Err(clone_err(&err, shared)));
        }
        slot.backlog_waiting.store(false, Ordering::Release);
    }

    fn flush_slot_backlog(slot: &mut OwnerSlot, shared: &SharedState) {
        if slot.tx.is_none() {
            Self::fail_disconnected_slot(slot, None, shared);
            return;
        }

        while let Some(job) = slot.backlog.pop_front() {
            let send_res = slot.tx.as_ref().expect("checked tx").try_send(job);
            match send_res {
                Ok(()) => {}
                Err(TrySendError::Full(job)) => {
                    slot.backlog_waiting.store(true, Ordering::Release);
                    std::sync::atomic::fence(Ordering::SeqCst);
                    let retry_res = slot.tx.as_ref().expect("checked tx").try_send(job);
                    match retry_res {
                        Ok(()) => {}
                        Err(TrySendError::Full(job)) => {
                            slot.backlog.push_front(job);
                            return;
                        }
                        Err(TrySendError::Disconnected(job)) => {
                            slot.tx = None;
                            Self::fail_disconnected_slot(slot, Some(job), shared);
                            return;
                        }
                    }
                }
                Err(TrySendError::Disconnected(job)) => {
                    slot.tx = None;
                    Self::fail_disconnected_slot(slot, Some(job), shared);
                    return;
                }
            }
        }

        if slot.backlog.is_empty() {
            slot.backlog_waiting.store(false, Ordering::Release);
        }
    }

    pub(super) fn fail_all_backlogs(&mut self, err_template: &SchedulerError, shared: &SharedState) {
        for slot in &mut self.owners {
            while let Some(job) = slot.backlog.pop_front() {
                slot.in_flight = slot.in_flight.saturating_sub(1);
                let _ = job.reply.send(Err(clone_err(err_template, shared)));
            }
            slot.backlog_waiting.store(false, Ordering::Release);
        }
    }

    /// Closes every owner's bounded handoff channel and joins all owner threads in order.
    pub(super) fn shutdown_and_join(&mut self, err_template: &SchedulerError) {
        for slot in &mut self.owners {
            while let Some(job) = slot.backlog.pop_front() {
                slot.in_flight = slot.in_flight.saturating_sub(1);
                let _ = job.reply.send(Err(if err_template.is_device_lost() {
                    SchedulerError::device_lost(err_template.to_string(), None)
                } else {
                    SchedulerError::Shutdown
                }));
            }
            slot.backlog_waiting.store(false, Ordering::Release);
            drop(slot.tx.take());
        }
        for slot in &mut self.owners {
            if let Some(jh) = slot.join_handle.take() {
                let _ = jh.join();
            }
            slot.in_flight = 0;
        }
    }
}

impl Drop for QueueOwnerPool {
    fn drop(&mut self) {
        if self.owners.iter().any(|s| s.join_handle.is_some()) {
            self.shutdown_and_join(&SchedulerError::Shutdown);
        }
    }
}

fn clone_err(template: &SchedulerError, shared: &SharedState) -> SchedulerError {
    if template.is_device_lost() {
        shared.make_device_lost_error()
    } else {
        SchedulerError::Shutdown
    }
}

fn spawn_owner_slot(
    owner_idx: usize,
    exec_backend: OwnerExecBackend,
    submit_gate: Arc<dyn SubmitGate>,
    shared: Arc<SharedState>,
    actor_tx: Sender<SchedulerMsg>,
    thread_name: String,
) -> Result<OwnerSlot, SchedulerError> {
    let (tx, rx) = crossbeam_channel::bounded::<OwnerJob>(QUEUE_OWNER_HANDOFF_DEPTH);
    let backlog_waiting = Arc::new(AtomicBool::new(false));
    let worker_backlog_waiting = Arc::clone(&backlog_waiting);

    let join_handle = thread::Builder::new()
        .name(thread_name)
        .spawn(move || {
            owner_thread_main(
                owner_idx,
                exec_backend,
                submit_gate,
                shared,
                rx,
                worker_backlog_waiting,
                actor_tx,
            );
        })
        .map_err(|e| {
            SchedulerError::InvalidArgument(format!("failed to spawn queue owner thread: {e}"))
        })?;

    let thread_id = join_handle.thread().id();
    Ok(OwnerSlot {
        tx: Some(tx),
        backlog: VecDeque::new(),
        backlog_waiting,
        thread_id,
        join_handle: Some(join_handle),
        in_flight: 0,
    })
}

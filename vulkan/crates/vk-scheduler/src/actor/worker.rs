//! Single-owner Level 0 scheduler actor event loop, adaptive gate pumping,
//! non-blocking handoff to per-physical-`VkQueue` owner threads, device-loss & panic
//! poisoning, and 4-stage graceful teardown.
//!
//! Invariant: this module makes **ZERO** `vkQueueSubmit2` / `vkQueueBindSparse` calls and
//! NEVER blocks on `SubmitGate` or driver locks.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ash::vk;
use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError};
use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_memory::MAX_QUEUES;

use crate::error::SchedulerError;
use crate::gates::{FenceId, GateEngine, GateOpKind, GateResolution, ValueMemory, WriteValueSpec};
use crate::sparse::SparseBatch;
use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, WaitSet, queue_role_index,
};

use super::backend::{ActorBackend, PlannedSparse};
use super::msg::{QueuedInner, QueuedPayload, ReplyTx, SchedulerMsg, reply_error_for_msg};
use super::queue_owner::{OwnerJob, OwnerJobDone, OwnerJobKind, OwnerJobResult, QueueOwnerPool};
use super::{
    DeferredPageMappingOp, DispatchOutcome, LIFECYCLE_DEVICE_LOST, SchedulerStats, SharedState,
    SubmitWork,
};

pub(super) struct SchedulerActor {
    /// Declared BEFORE `backend` so Rust drop order guarantees all physical queue-owner
    /// threads join BEFORE `TimelinePool`, `ZeroPage`, and `VulkanDevice` drop even on
    /// unexpected unwind.
    pub(super) owners: QueueOwnerPool,
    pub(super) backend: ActorBackend,
    pub(super) gates: GateEngine<QueuedPayload>,
    pub(super) value_memory: Arc<dyn ValueMemory>,
    pub(super) shared: Arc<SharedState>,
    pub(super) rx: Receiver<SchedulerMsg>,
    pub(super) shutdown_wait_timeout: Duration,
    pub(super) total_work_submits: u64,
    pub(super) total_sparse_submits: u64,
    pub(super) last_known_completed: [u64; QUEUE_ROLE_COUNT],
    pub(super) max_waited_by_other_queue: [u64; QUEUE_ROLE_COUNT],
    pub(super) max_relayed_ticket: [u64; QUEUE_ROLE_COUNT],
    pub(super) genuine_device_lost: bool,
    pub(super) exiting: bool,
}

impl SchedulerActor {
    pub(super) fn run(&mut self) {
        let poll_min = self
            .gates
            .config()
            .poll_interval_min
            .max(Duration::from_micros(50));
        let poll_max = self.gates.config().poll_interval_max.max(poll_min);
        let mut poll_interval = poll_min;
        let mut last_diag = Instant::now();

        while !self.exiting {
            let should_poll = !self.is_device_lost()
                && (self.gates.has_held_gates() || self.has_unretired_submitted_gpu_work());
            let msg = if should_poll {
                match self.rx.recv_timeout(poll_interval) {
                    Ok(m) => {
                        poll_interval = poll_min;
                        Some(m)
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        poll_interval = (poll_interval * 2).min(poll_max);
                        None
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        self.exiting = true;
                        break;
                    }
                }
            } else {
                match self.rx.recv() {
                    Ok(m) => {
                        poll_interval = poll_min;
                        Some(m)
                    }
                    Err(_) => {
                        self.exiting = true;
                        break;
                    }
                }
            };

            if let Some(m) = msg {
                self.handle_message(m);
            }
            while !self.exiting {
                match self.rx.try_recv() {
                    Ok(m) => self.handle_message(m),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.exiting = true;
                        break;
                    }
                }
            }

            if !self.exiting && !self.is_device_lost() {
                self.owners.flush_all_backlogs(&self.shared);
                self.poll_completions_and_pump();
                if tracing::enabled!(tracing::Level::DEBUG)
                    && last_diag.elapsed() >= Duration::from_secs(2)
                    && (self.gates.has_held_gates()
                        || self.has_unretired_submitted_gpu_work()
                        || self.shared.active_submissions.load(Ordering::Acquire) > 0)
                {
                    last_diag = Instant::now();
                    let completed = self.last_known_completed;
                    let submitted = self.backend.last_submitted_array();
                    let owners_in_flight = self.owners.total_in_flight();
                    let active_submissions = self.shared.active_submissions.load(Ordering::Acquire);
                    let lanes = self
                        .gates
                        .held_lane_diagnostics(last_diag, &*self.value_memory);
                    tracing::debug!(
                        owners_in_flight,
                        active_submissions,
                        present_queued = self.gates.is_present_queued(),
                        ?submitted,
                        ?completed,
                        held_lanes = ?lanes,
                        "vk-scheduler heartbeat"
                    );
                }
            }
        }

        self.finish_teardown();
    }

    /// Invoked by `catch_unwind` if `run()` panics unexpectedly.
    pub(super) fn poison_on_panic(&mut self, panic_msg: String) {
        tracing::error!(%panic_msg, "vk-scheduler: actor thread panicked; poisoning device state");
        self.shared.mark_device_lost(panic_msg, None);
        self.exiting = true;
        self.finish_teardown();
    }

    /// 4-stage teardown order:
    /// 1. Drain L0 actor (gates + owner backlogs + inbox).
    /// 2. Flush & join all physical queue-owner threads (closing bounded handoff channels).
    /// 3. Drain any final `OwnerJobDone` completions left in `self.rx`.
    /// 4. Detach caller `TimelinePool` + `device.wait_idle()` before semaphores/`ZeroPage` drop.
    fn finish_teardown(&mut self) {
        let terminal_err = if self.is_device_lost() {
            self.shared.make_device_lost_error()
        } else {
            SchedulerError::Shutdown
        };
        self.fail_all_pending(&terminal_err);
        self.owners.shutdown_and_join(&terminal_err);

        let post_join_err = if self.is_device_lost() {
            self.shared.make_device_lost_error()
        } else {
            SchedulerError::Shutdown
        };
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                SchedulerMsg::OwnerJobDone(done) => {
                    self.deliver_final_owner_done(done, &post_join_err);
                }
                other => {
                    reply_error_for_msg(other, self.clone_terminal_error(&post_join_err));
                }
            }
        }

        self.shared.clear_timelines();
        self.backend
            .drain_for_drop(self.shutdown_wait_timeout, self.genuine_device_lost);
    }

    fn deliver_final_owner_done(&mut self, done: OwnerJobDone, err_template: &SchedulerError) {
        match done.result {
            OwnerJobResult::WorkOk {
                ticket,
                waited_on,
                resolution,
                ..
            }
            | OwnerJobResult::SparseOk {
                ticket,
                waited_on,
                resolution,
            } => {
                let _ = done.reply.send(Ok(DispatchOutcome {
                    ticket,
                    resolution,
                    waited_on,
                }));
            }
            OwnerJobResult::CallbackOk {
                resolution,
                waited_on,
            } => {
                let ticket = QueueTicket::new(
                    QueueRole::SparseBind,
                    self.backend.last_submitted_array()[queue_role_index(QueueRole::SparseBind)],
                );
                let _ = done.reply.send(Ok(DispatchOutcome {
                    ticket,
                    resolution,
                    waited_on,
                }));
            }
            OwnerJobResult::Failed { err, .. } => {
                if err.is_device_lost() {
                    self.genuine_device_lost = true;
                }
                let out_err = if err.is_device_lost() || err_template.is_device_lost() {
                    self.shared.make_device_lost_error()
                } else {
                    err
                };
                let _ = done.reply.send(Err(out_err));
            }
        }
    }

    #[inline]
    fn is_device_lost(&self) -> bool {
        self.shared.lifecycle.load(Ordering::Acquire) == LIFECYCLE_DEVICE_LOST
    }

    fn has_unretired_submitted_gpu_work(&self) -> bool {
        let submitted = self.backend.last_submitted_array();
        (0..QUEUE_ROLE_COUNT).any(|i| self.last_known_completed[i] < submitted[i])
    }

    fn record_cross_queue_waits(&mut self, consumer_role: QueueRole, waits: &WaitSet) {
        for entry in waits.iter() {
            if entry.ticket.role != consumer_role {
                let idx = queue_role_index(entry.ticket.role);
                self.max_waited_by_other_queue[idx] =
                    self.max_waited_by_other_queue[idx].max(entry.ticket.value);
            }
        }
    }

    fn handle_message(&mut self, msg: SchedulerMsg) {
        match msg {
            SchedulerMsg::Shutdown => {
                self.exiting = true;
                return;
            }
            SchedulerMsg::InjectDeviceLost { detail } => {
                self.trigger_device_lost(detail, false);
                return;
            }
            SchedulerMsg::GenuineDeviceLost { detail } => {
                self.trigger_device_lost(detail, true);
                return;
            }
            SchedulerMsg::OwnerPanicked { owner_idx, detail } => {
                tracing::error!(owner_idx, %detail, "vk-scheduler: handling owner-thread panic");
                self.trigger_device_lost(detail, false);
                return;
            }
            SchedulerMsg::OwnerJobDone(done) => {
                self.handle_owner_job_done(done);
                return;
            }
            _ => {}
        }

        if self.is_device_lost() {
            reply_error_for_msg(msg, self.shared.make_device_lost_error());
            return;
        }

        match msg {
            SchedulerMsg::SubmitWork { role, work, permit, reply } => {
                drop(permit);
                let (lane, gate, writes) = (work.logical_queue_id, work.entry_gate, work.writes.clone());
                let payload = QueuedPayload { reply, inner: QueuedInner::Work(work) };
                self.gates.enqueue_on_lane(role, lane, GateOpKind::Work { gate, writes, payload });
            }
            SchedulerMsg::SubmitRecordedList { role, logical_queue_id, segments, permit } => {
                drop(permit);
                for seg in segments {
                    let (gate, writes) = (seg.work.entry_gate, seg.work.writes.clone());
                    let payload = QueuedPayload { reply: seg.reply, inner: QueuedInner::Work(seg.work) };
                    self.gates.enqueue_on_lane(role, logical_queue_id, GateOpKind::Work { gate, writes, payload });
                }
            }
            SchedulerMsg::SubmitSparse { batch, permit, reply } => {
                drop(permit);
                self.poll_completions_and_pump();
                if self.is_device_lost() {
                    let _ = reply.send(Err(self.shared.make_device_lost_error()));
                    return;
                }
                self.dispatch_sparse_batch(&batch, GateResolution::Ungated, reply);
            }
            SchedulerMsg::DeferredPageMapping { role, logical_queue_id, op, permit, reply } => {
                drop(permit);
                let payload = QueuedPayload { reply, inner: QueuedInner::DeferredMapping(op) };
                self.gates.enqueue_on_lane(role, logical_queue_id, GateOpKind::DeferredPageMapping { payload });
            }
            SchedulerMsg::FenceWait { role, logical_queue_id, fence_id, value, permit, reply } => {
                drop(permit);
                let payload = QueuedPayload { reply, inner: QueuedInner::FenceOp };
                self.gates.enqueue_on_lane(role, logical_queue_id, GateOpKind::FenceWait { fence_id, value, payload });
            }
            SchedulerMsg::FenceSignal { role, logical_queue_id, fence_id, value, reply } => {
                let payload = QueuedPayload { reply, inner: QueuedInner::FenceOp };
                self.gates.enqueue_on_lane(role, logical_queue_id, GateOpKind::FenceSignal { fence_id, value, payload });
            }
            SchedulerMsg::RegisterFence {
                fence_id,
                initial_value,
            } => {
                self.gates.register_fence(fence_id, initial_value);
            }
            SchedulerMsg::FenceCpuSignal { fence_id, value } => {
                self.gates.on_fence_cpu_signal(fence_id, value);
            }
            SchedulerMsg::NotifyPresent { queued } => {
                self.gates.set_present_queued(queued);
            }
            SchedulerMsg::WakePump => {
                self.owners.flush_all_backlogs(&self.shared);
            }
            SchedulerMsg::QueryStats { reply } => {
                self.owners.flush_all_backlogs(&self.shared);
                self.poll_completions_and_pump();
                if self.is_device_lost() {
                    let _ = reply.send(Err(self.shared.make_device_lost_error()));
                    return;
                }
                let stats = SchedulerStats {
                    gates: self.gates.stats(),
                    pending_ops: self.gates.pending_count() + self.owners.total_backlog_len(),
                    total_work_submits: self.total_work_submits,
                    total_sparse_submits: self.total_sparse_submits,
                    last_submitted: self.backend.last_submitted_array(),
                    last_completed: self.last_known_completed,
                };
                let _ = reply.send(Ok(stats));
            }
            SchedulerMsg::BackingRecycleTicket { frames, reply } => {
                self.poll_completions_and_pump();
                if self.is_device_lost() {
                    let _ = reply.send(Err(self.shared.make_device_lost_error()));
                    return;
                }
                if let Err(err) = self.backend.sparse_mut().validate_frames(&frames) {
                    let _ = reply.send(Err(err));
                    return;
                }
                let ticket = self.backend.sparse_mut().backing_recycle_ticket(&frames);
                let _ = reply.send(Ok(ticket));
            }
            SchedulerMsg::MockCompleteQueue {
                role,
                completed_val,
            } => {
                if let ActorBackend::Mock(m) = &mut self.backend {
                    m.sync.complete(role, completed_val);
                }
            }
            SchedulerMsg::OwnerJobDone(_)
            | SchedulerMsg::OwnerPanicked { .. }
            | SchedulerMsg::InjectDeviceLost { .. }
            | SchedulerMsg::GenuineDeviceLost { .. }
            | SchedulerMsg::Shutdown => unreachable!(),
        }
    }

    fn handle_owner_job_done(&mut self, done: OwnerJobDone) {
        self.owners.note_completed(done.owner_idx);
        if !self.is_device_lost() {
            self.owners.flush_all_backlogs(&self.shared);
        }

        match done.result {
            OwnerJobResult::WorkOk {
                ticket,
                waited_on,
                resolution,
                fence_signal,
            } => {
                self.total_work_submits += 1;
                if let Some((fence_id, value)) = fence_signal
                    && !self.is_device_lost()
                {
                    self.gates
                        .on_fence_gpu_signal_submitted(fence_id, value, ticket);
                    // If the GPU (or mock auto-retire) already retired `ticket.value` before L0
                    // processed `OwnerJobDone`, immediately promote `fence_value_word(fence_id)`
                    // so Console Fence Slot 12 can never stick!
                    let idx = queue_role_index(ticket.role);
                    let known = self.last_known_completed[idx];
                    if ticket.value <= known {
                        self.gates
                            .on_queue_completed(ticket.role, known, &*self.value_memory);
                    }
                }
                let _ = done.reply.send(Ok(DispatchOutcome {
                    ticket,
                    resolution,
                    waited_on,
                }));
            }
            OwnerJobResult::SparseOk {
                ticket,
                waited_on,
                resolution,
            } => {
                self.total_sparse_submits += 1;
                let _ = done.reply.send(Ok(DispatchOutcome {
                    ticket,
                    resolution,
                    waited_on,
                }));
            }
            OwnerJobResult::CallbackOk {
                resolution,
                waited_on,
            } => {
                self.total_sparse_submits += 1;
                let ticket = QueueTicket::new(
                    QueueRole::SparseBind,
                    self.backend.last_submitted_array()[queue_role_index(QueueRole::SparseBind)],
                );
                let _ = done.reply.send(Ok(DispatchOutcome {
                    ticket,
                    resolution,
                    waited_on,
                }));
            }
            OwnerJobResult::Failed {
                role,
                ticket,
                had_touched_frames,
                sparse_undo,
                err,
            } => {
                if let Some(failed_ticket) = ticket {
                    self.gates.rollback_failed_ticket_writes(failed_ticket);
                    if let Some(undo) = sparse_undo {
                        self.backend.sparse_mut().rollback_bind(
                            undo.prev_latest_ticket,
                            failed_ticket.value,
                            &undo.prev_frame_binds,
                        );
                    }
                }
                let role_idx = queue_role_index(role);
                let has_dependent_or_dirty_frame_use = ticket.is_some_and(|t| {
                    had_touched_frames
                        || self.max_waited_by_other_queue[role_idx] >= t.value
                        || self.max_relayed_ticket[role_idx] >= t.value
                });
                if err.is_device_lost() {
                    self.trigger_device_lost(err.to_string(), true);
                    let _ = done.reply.send(Err(self.shared.make_device_lost_error()));
                } else if has_dependent_or_dirty_frame_use {
                    self.trigger_device_lost(
                        format!(
                            "queue {role:?} submit failed ({err}) with live dependents or speculative frame use"
                        ),
                        false,
                    );
                    let _ = done.reply.send(Err(self.shared.make_device_lost_error()));
                } else {
                    let _ = done.reply.send(Err(err));
                }
            }
        }
    }

    fn dispatch_sparse_batch(
        &mut self,
        batch: &SparseBatch,
        resolution: GateResolution,
        reply: ReplyTx<DispatchOutcome>,
    ) {
        match self.backend.plan_sparse_submit(batch) {
            Ok(PlannedSparse::NoOp(ticket)) => {
                let _ = reply.send(Ok(DispatchOutcome {
                    ticket,
                    resolution,
                    waited_on: WaitSet::new(),
                }));
            }
            Ok(PlannedSparse::Submit { plan, t_bind, undo }) => {
                self.record_cross_queue_waits(QueueRole::SparseBind, &plan.wait_set);
                self.owners.dispatch(
                    QueueRole::SparseBind,
                    OwnerJob {
                        kind: OwnerJobKind::SparseBind {
                            plan,
                            t_bind,
                            resolution,
                            undo,
                        },
                        reply,
                    },
                    &self.shared,
                );
            }
            Err(err) => self.reply_or_poison(reply, err),
        }
    }

    fn reply_or_poison<T>(&mut self, reply: ReplyTx<T>, err: SchedulerError) {
        if err.is_device_lost() {
            self.trigger_device_lost(err.to_string(), true);
            let _ = reply.send(Err(self.shared.make_device_lost_error()));
        } else {
            let _ = reply.send(Err(err));
        }
    }

    fn poll_completions_only(&mut self) -> Option<[u64; MAX_QUEUES]> {
        match self.backend.poll_completed_all() {
            Ok(completed) => {
                for role in ALL_QUEUE_ROLES {
                    let idx = queue_role_index(role);
                    if completed[idx] > self.last_known_completed[idx] {
                        self.last_known_completed[idx] = completed[idx];
                        self.gates
                            .on_queue_completed(role, completed[idx], &*self.value_memory);
                    }
                }
                Some(completed)
            }
            Err(err) => {
                if err.is_device_lost() {
                    self.trigger_device_lost(err.to_string(), true);
                } else {
                    tracing::warn!("vk-scheduler completion poll error: {err}");
                }
                None
            }
        }
    }

    fn poll_completions_and_pump(&mut self) {
        loop {
            if self.is_device_lost() {
                return;
            }
            let Some(completed) = self.poll_completions_only() else {
                return;
            };
            let owners_in_flight = self.owners.total_in_flight();
            let backend_idle = self.backend.is_gpu_idle(&completed);
            let active_submissions = self.shared.active_submissions.load(Ordering::Acquire);
            let gpu_idle = owners_in_flight == 0 && backend_idle && active_submissions == 0;
            let ready = self
                .gates
                .pump(Instant::now(), &*self.value_memory, gpu_idle);
            if ready.is_empty() {
                if self.gates.has_held_gates() {
                    tracing::trace!(
                        gpu_idle,
                        owners_in_flight,
                        backend_idle,
                        active_submissions,
                        held = self.gates.total_held_entries(),
                        submitted = ?self.backend.last_submitted_array(),
                        completed = ?completed,
                        "vk-scheduler: gates held after pump"
                    );
                }
                break;
            }

            for item in ready {
                if self.is_device_lost() {
                    let _ = item
                        .payload
                        .reply
                        .send(Err(self.shared.make_device_lost_error()));
                    continue;
                }
                self.dispatch_ready_item(
                    item.role,
                    item.payload,
                    item.resolution,
                    item.relay_waits,
                    &item.writes,
                    item.fence_signal,
                );
            }
        }
    }

    fn dispatch_ready_item(
        &mut self,
        role: QueueRole,
        payload: QueuedPayload,
        resolution: GateResolution,
        relay_waits: WaitSet,
        writes: &[WriteValueSpec],
        fence_signal: Option<(FenceId, u64)>,
    ) {
        let QueuedPayload { reply, inner } = payload;

        if let GateResolution::SatisfiedByGpuRelay { writer_ticket } = resolution {
            let idx = queue_role_index(writer_ticket.role);
            self.max_relayed_ticket[idx] = self.max_relayed_ticket[idx].max(writer_ticket.value);
        }

        match inner {
            QueuedInner::Work(mut work) => {
                drop(work.snapshot.take());
                let had_touched_frames = !work.touched_frames.is_empty();
                match self.backend.plan_work_submit(role, &work, &relay_waits) {
                    Ok((signal_val, waits)) => {
                        let ticket = QueueTicket::new(role, signal_val);
                        self.record_cross_queue_waits(role, &waits);
                        if !writes.is_empty() {
                            self.gates
                                .on_gpu_writes_submitted(ticket, writes, &*self.value_memory);
                        }
                        self.owners.dispatch(
                            role,
                            OwnerJob {
                                kind: OwnerJobKind::SubmitWork {
                                    role,
                                    signal_val,
                                    command_buffers: work.command_buffers,
                                    waits,
                                    signal_stage_mask: work.signal_stage_mask,
                                    resolution,
                                    fence_signal: None,
                                    had_touched_frames,
                                    _recorded_list: work.recorded_list,
                                    on_dispatched: work.on_dispatched.take(),
                                },
                                reply,
                            },
                            &self.shared,
                        );
                    }
                    Err(err) => self.reply_or_poison(reply, err),
                }
            }
            QueuedInner::DeferredMapping(op) => match op {
                DeferredPageMappingOp::Callback(cb) => {
                    self.owners.dispatch(
                        role,
                        OwnerJob {
                            kind: OwnerJobKind::Callback {
                                cb,
                                resolution,
                                waited_on: relay_waits,
                            },
                            reply,
                        },
                        &self.shared,
                    );
                }
                DeferredPageMappingOp::Sparse(mut batch) => {
                    batch.extra_waits.merge(&relay_waits);
                    self.dispatch_sparse_batch(&batch, resolution, reply);
                }
            },
            QueuedInner::FenceOp => {
                let empty_work = SubmitWork::new();
                match self
                    .backend
                    .plan_work_submit(role, &empty_work, &relay_waits)
                {
                    Ok((signal_val, waits)) => {
                        self.record_cross_queue_waits(role, &waits);
                        self.owners.dispatch(
                            role,
                            OwnerJob {
                                kind: OwnerJobKind::SubmitWork {
                                    role,
                                    signal_val,
                                    command_buffers: SmallVec::new(),
                                    waits,
                                    signal_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                                    resolution,
                                    fence_signal,
                                    had_touched_frames: false,
                                    _recorded_list: None,
                                    on_dispatched: None,
                                },
                                reply,
                            },
                            &self.shared,
                        );
                    }
                    Err(err) => self.reply_or_poison(reply, err),
                }
            }
        }
    }

    fn trigger_device_lost(&mut self, detail: String, query_vulkan_fault: bool) {
        let already_lost = self.is_device_lost();
        if query_vulkan_fault {
            self.genuine_device_lost = true;
        }
        let report = if query_vulkan_fault
            && (!already_lost || self.shared.fault_report.lock().is_none())
        {
            self.backend.query_device_fault()
        } else {
            None
        };
        if let Some(ref r) = report {
            tracing::error!(
                description = %r.description,
                address_infos = r.address_infos.len(),
                vendor_infos = r.vendor_infos.len(),
                "vk-scheduler: VK_ERROR_DEVICE_LOST with VK_EXT_device_fault diagnostics"
            );
        } else {
            tracing::error!(%detail, query_vulkan_fault, "vk-scheduler: VK_ERROR_DEVICE_LOST");
        }
        self.shared.mark_device_lost(detail, report);
        let err = self.shared.make_device_lost_error();
        self.fail_all_pending(&err);
    }

    fn fail_all_pending(&mut self, err_template: &SchedulerError) {
        let drained = self.gates.drain_all();
        for (_role, payload) in drained {
            let _ = payload
                .reply
                .send(Err(self.clone_terminal_error(err_template)));
        }
        self.owners.fail_all_backlogs(err_template, &self.shared);
        while let Ok(msg) = self.rx.try_recv() {
            if matches!(msg, SchedulerMsg::Shutdown) {
                self.exiting = true;
                continue;
            }
            if let SchedulerMsg::OwnerJobDone(done) = msg {
                self.owners.note_completed(done.owner_idx);
                self.deliver_final_owner_done(done, err_template);
                continue;
            }
            reply_error_for_msg(msg, self.clone_terminal_error(err_template));
        }
    }

    fn clone_terminal_error(&self, template: &SchedulerError) -> SchedulerError {
        if template.is_device_lost() || self.is_device_lost() {
            self.shared.make_device_lost_error()
        } else {
            SchedulerError::Shutdown
        }
    }
}

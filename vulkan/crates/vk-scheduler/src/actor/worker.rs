//! Single-owner Level 0 scheduler actor event loop, adaptive gate pumping,
//! device-loss & panic poisoning, and deadlock-free shutdown drain.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_memory::{MAX_QUEUES, PhysFrameId, SubmitCreditPermit};

use crate::error::SchedulerError;
use crate::gates::{FenceId, GateEngine, GateOpKind, GateResolution, ValueMemory, WriteValueSpec};
use crate::sparse::SparseBatch;
use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, WaitSet, queue_role_index,
};

use super::backend::ActorBackend;
use super::{
    DeferredPageMappingOp, DispatchOutcome, LIFECYCLE_DEVICE_LOST, SchedulerStats, SharedState,
    SubmitWork,
};

pub(super) type ReplyTx<T> = Sender<Result<T, SchedulerError>>;

pub(super) struct QueuedPayload {
    pub(super) reply: ReplyTx<DispatchOutcome>,
    pub(super) inner: QueuedInner,
}

pub(super) enum QueuedInner {
    Work(Box<SubmitWork>),
    DeferredMapping(DeferredPageMappingOp),
    FenceOp,
}

pub(super) struct RecordedSegmentItem {
    pub(super) work: Box<SubmitWork>,
    pub(super) reply: ReplyTx<DispatchOutcome>,
}

pub(super) enum SchedulerMsg {
    SubmitWork {
        role: QueueRole,
        work: Box<SubmitWork>,
        permit: Option<SubmitCreditPermit>,
        reply: ReplyTx<DispatchOutcome>,
    },
    SubmitRecordedList {
        role: QueueRole,
        segments: SmallVec<[RecordedSegmentItem; 2]>,
        permit: Option<SubmitCreditPermit>,
    },
    SubmitSparse {
        batch: Box<SparseBatch>,
        permit: Option<SubmitCreditPermit>,
        reply: ReplyTx<DispatchOutcome>,
    },
    DeferredPageMapping {
        role: QueueRole,
        op: DeferredPageMappingOp,
        permit: Option<SubmitCreditPermit>,
        reply: ReplyTx<DispatchOutcome>,
    },
    FenceWait {
        role: QueueRole,
        fence_id: FenceId,
        value: u64,
        permit: Option<SubmitCreditPermit>,
        reply: ReplyTx<DispatchOutcome>,
    },
    FenceSignal {
        role: QueueRole,
        fence_id: FenceId,
        value: u64,
        reply: ReplyTx<DispatchOutcome>,
    },
    RegisterFence {
        fence_id: FenceId,
        initial_value: u64,
    },
    FenceCpuSignal {
        fence_id: FenceId,
        value: u64,
    },
    NotifyPresent {
        queued: bool,
    },
    WakePump,
    QueryStats {
        reply: ReplyTx<SchedulerStats>,
    },
    BackingRecycleTicket {
        frames: SmallVec<[PhysFrameId; 8]>,
        reply: ReplyTx<QueueTicket>,
    },
    MockCompleteQueue {
        role: QueueRole,
        completed_val: u64,
    },
    InjectDeviceLost {
        detail: String,
    },
    GenuineDeviceLost {
        detail: String,
    },
    Shutdown,
}

pub(super) struct SchedulerActor {
    pub(super) backend: ActorBackend,
    pub(super) gates: GateEngine<QueuedPayload>,
    pub(super) value_memory: Arc<dyn ValueMemory>,
    pub(super) shared: Arc<SharedState>,
    pub(super) rx: Receiver<SchedulerMsg>,
    pub(super) shutdown_wait_timeout: Duration,
    pub(super) total_work_submits: u64,
    pub(super) total_sparse_submits: u64,
    pub(super) last_known_completed: [u64; QUEUE_ROLE_COUNT],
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

        while !self.exiting {
            // Park cleanly in `rx.recv()` after `DeviceLost` (avoids 2 kHz spin).
            let should_poll = !self.is_device_lost()
                && (self.gates.has_held_gates() || self.has_unretired_gpu_work());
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
                self.poll_completions_and_pump();
            }
        }

        self.finish_teardown();
    }

    /// Invoked by `catch_unwind` if `run()` panics unexpectedly (e.g. a panicking user callback).
    /// Immediately poisons `SharedState`, `SubmitCredits`, and all Console Fence Slot 12 words
    /// (`u64::MAX`), fails all pending waiters, and runs safe Vulkan teardown.
    pub(super) fn poison_on_panic(&mut self, panic_msg: String) {
        tracing::error!(%panic_msg, "vk-scheduler: actor thread panicked; poisoning device state");
        self.shared.mark_device_lost(panic_msg, None);
        self.exiting = true;
        self.finish_teardown();
    }

    fn finish_teardown(&mut self) {
        let terminal_err = if self.is_device_lost() {
            self.shared.make_device_lost_error()
        } else {
            SchedulerError::Shutdown
        };
        self.fail_all_pending(&terminal_err);
        // Detach caller-visible TimelinePool handle BEFORE waiting idle and destroying semaphores.
        self.shared.clear_timelines();
        self.backend
            .drain_for_drop(self.shutdown_wait_timeout, self.genuine_device_lost);
    }

    #[inline]
    fn is_device_lost(&self) -> bool {
        self.shared.lifecycle.load(Ordering::Acquire) == LIFECYCLE_DEVICE_LOST
    }

    fn has_unretired_gpu_work(&self) -> bool {
        let submitted = self.backend.last_submitted_array();
        (0..QUEUE_ROLE_COUNT).any(|i| self.last_known_completed[i] < submitted[i])
    }

    fn handle_message(&mut self, msg: SchedulerMsg) {
        match msg {
            SchedulerMsg::Shutdown => {
                self.exiting = true;
                return;
            }
            SchedulerMsg::InjectDeviceLost { detail } => {
                // Simulated device loss: do NOT call vkGetDeviceFaultInfoEXT on a non-lost VkDevice!
                self.trigger_device_lost(detail, false);
                return;
            }
            SchedulerMsg::GenuineDeviceLost { detail } => {
                self.trigger_device_lost(detail, true);
                return;
            }
            _ => {}
        }

        if self.is_device_lost() {
            let err = self.shared.make_device_lost_error();
            Self::reply_error_for_msg(msg, err);
            return;
        }

        match msg {
            SchedulerMsg::SubmitWork {
                role,
                work,
                permit,
                reply,
            } => {
                // Release MPSC channel permit on dequeue into L0 GateEngine (plan §3.3 Step 5),
                // preventing held gates on one queue from starving cross-queue unblocking writes.
                drop(permit);
                let gate = work.entry_gate;
                let writes = work.writes.clone();
                self.gates.enqueue(
                    role,
                    GateOpKind::Work {
                        gate,
                        writes,
                        payload: QueuedPayload {
                            reply,
                            inner: QueuedInner::Work(work),
                        },
                    },
                );
            }
            SchedulerMsg::SubmitRecordedList {
                role,
                segments,
                permit,
            } => {
                drop(permit);
                for seg in segments {
                    let gate = seg.work.entry_gate;
                    let writes = seg.work.writes.clone();
                    self.gates.enqueue(
                        role,
                        GateOpKind::Work {
                            gate,
                            writes,
                            payload: QueuedPayload {
                                reply: seg.reply,
                                inner: QueuedInner::Work(seg.work),
                            },
                        },
                    );
                }
            }
            SchedulerMsg::SubmitSparse {
                batch,
                permit,
                reply,
            } => {
                drop(permit);
                // Drain any previously enqueued ungated SubmitWork in this batch BEFORE sparse bind
                // so FrameQueueUseTable records prior readers/writers (4-step protocol Step 1).
                self.poll_completions_and_pump();
                if self.is_device_lost() {
                    let _ = reply.send(Err(self.shared.make_device_lost_error()));
                    return;
                }
                // SAFETY: Caller of `SchedulerHandle::submit_sparse` upheld raw handle validity.
                let res = unsafe { self.backend.submit_sparse(&batch) };
                match res {
                    Ok((ticket, waited_on)) => {
                        self.total_sparse_submits += 1;
                        let _ = reply.send(Ok(DispatchOutcome {
                            ticket,
                            resolution: GateResolution::Ungated,
                            waited_on,
                        }));
                    }
                    Err(err) => self.reply_or_poison(reply, err),
                }
            }
            SchedulerMsg::DeferredPageMapping {
                role,
                op,
                permit,
                reply,
            } => {
                drop(permit);
                self.gates.enqueue(
                    role,
                    GateOpKind::DeferredPageMapping {
                        payload: QueuedPayload {
                            reply,
                            inner: QueuedInner::DeferredMapping(op),
                        },
                    },
                );
            }
            SchedulerMsg::FenceWait {
                role,
                fence_id,
                value,
                permit,
                reply,
            } => {
                drop(permit);
                self.gates.enqueue(
                    role,
                    GateOpKind::FenceWait {
                        fence_id,
                        value,
                        payload: QueuedPayload {
                            reply,
                            inner: QueuedInner::FenceOp,
                        },
                    },
                );
            }
            SchedulerMsg::FenceSignal {
                role,
                fence_id,
                value,
                reply,
            } => {
                self.gates.enqueue(
                    role,
                    GateOpKind::FenceSignal {
                        fence_id,
                        value,
                        payload: QueuedPayload {
                            reply,
                            inner: QueuedInner::FenceOp,
                        },
                    },
                );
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
            SchedulerMsg::WakePump => {}
            SchedulerMsg::QueryStats { reply } => {
                self.poll_completions_and_pump();
                if self.is_device_lost() {
                    let _ = reply.send(Err(self.shared.make_device_lost_error()));
                    return;
                }
                let stats = SchedulerStats {
                    gates: self.gates.stats(),
                    pending_ops: self.gates.pending_count(),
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
                    let idx = queue_role_index(role);
                    m.completed[idx] = m.completed[idx].max(completed_val);
                    m.sync.update(m.submitted, m.completed);
                }
            }
            SchedulerMsg::InjectDeviceLost { .. }
            | SchedulerMsg::GenuineDeviceLost { .. }
            | SchedulerMsg::Shutdown => unreachable!(),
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
            let gpu_idle = self.backend.is_gpu_idle(&completed);
            let ready = self
                .gates
                .pump(Instant::now(), &*self.value_memory, gpu_idle);
            if ready.is_empty() {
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

        match inner {
            QueuedInner::Work(mut work) => {
                // SAFETY: Caller of `SchedulerHandle::submit*` upheld raw handle validity.
                let res = unsafe { self.backend.submit_work(role, &work, &relay_waits) };
                match res {
                    Ok((ticket, waited_on)) => {
                        self.total_work_submits += 1;
                        if !writes.is_empty() {
                            self.gates
                                .on_gpu_writes_submitted(ticket, writes, &*self.value_memory);
                        }
                        if let Some(cb) = work.on_dispatched.take() {
                            cb(ticket, &waited_on, &resolution);
                        }
                        // Drop any attached SubmissionSnapshot immediately upon dispatch so its
                        // SnapshotRing slice and pre-lock SubmitCreditPermit recycle promptly.
                        drop(work.snapshot.take());
                        let _ = reply.send(Ok(DispatchOutcome {
                            ticket,
                            resolution,
                            waited_on,
                        }));
                    }
                    Err(err) => self.reply_or_poison(reply, err),
                }
            }
            QueuedInner::DeferredMapping(op) => match op {
                DeferredPageMappingOp::Callback(cb) => {
                    cb();
                    self.total_sparse_submits += 1;
                    let ticket = QueueTicket::new(
                        QueueRole::SparseBind,
                        self.backend.last_submitted_array()
                            [queue_role_index(QueueRole::SparseBind)],
                    );
                    let _ = reply.send(Ok(DispatchOutcome {
                        ticket,
                        resolution,
                        waited_on: relay_waits,
                    }));
                }
                DeferredPageMappingOp::Sparse(mut batch) => {
                    batch.extra_waits.merge(&relay_waits);
                    // SAFETY: Caller of `enqueue_deferred_page_mapping` upheld raw handle validity.
                    match unsafe { self.backend.submit_sparse(&batch) } {
                        Ok((ticket, waited_on)) => {
                            self.total_sparse_submits += 1;
                            let _ = reply.send(Ok(DispatchOutcome {
                                ticket,
                                resolution,
                                waited_on,
                            }));
                        }
                        Err(err) => self.reply_or_poison(reply, err),
                    }
                }
            },
            QueuedInner::FenceOp => {
                let empty_work = SubmitWork::new();
                // SAFETY: `empty_work` carries zero raw Vulkan command buffers.
                match unsafe { self.backend.submit_work(role, &empty_work, &relay_waits) } {
                    Ok((ticket, waited_on)) => {
                        self.total_work_submits += 1;
                        if let Some((fence_id, value)) = fence_signal {
                            self.gates
                                .on_fence_gpu_signal_submitted(fence_id, value, ticket);
                        }
                        let _ = reply.send(Ok(DispatchOutcome {
                            ticket,
                            resolution,
                            waited_on,
                        }));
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
        while let Ok(msg) = self.rx.try_recv() {
            // Preserve Shutdown so concurrent DeviceLost + Drop never swallows Shutdown!
            if matches!(msg, SchedulerMsg::Shutdown) {
                self.exiting = true;
                continue;
            }
            Self::reply_error_for_msg(msg, self.clone_terminal_error(err_template));
        }
    }

    fn clone_terminal_error(&self, template: &SchedulerError) -> SchedulerError {
        if template.is_device_lost() || self.is_device_lost() {
            self.shared.make_device_lost_error()
        } else {
            SchedulerError::Shutdown
        }
    }

    fn reply_error_for_msg(msg: SchedulerMsg, err: SchedulerError) {
        match msg {
            SchedulerMsg::SubmitWork { reply, .. }
            | SchedulerMsg::SubmitSparse { reply, .. }
            | SchedulerMsg::DeferredPageMapping { reply, .. }
            | SchedulerMsg::FenceWait { reply, .. }
            | SchedulerMsg::FenceSignal { reply, .. } => {
                let _ = reply.send(Err(err));
            }
            SchedulerMsg::SubmitRecordedList { segments, .. } => {
                for seg in segments {
                    let e = if err.is_device_lost() {
                        SchedulerError::device_lost(err.to_string(), None)
                    } else {
                        SchedulerError::Shutdown
                    };
                    let _ = seg.reply.send(Err(e));
                }
            }
            SchedulerMsg::QueryStats { reply } => {
                let _ = reply.send(Err(err));
            }
            SchedulerMsg::BackingRecycleTicket { reply, .. } => {
                let _ = reply.send(Err(err));
            }
            SchedulerMsg::RegisterFence { .. }
            | SchedulerMsg::FenceCpuSignal { .. }
            | SchedulerMsg::NotifyPresent { .. }
            | SchedulerMsg::WakePump
            | SchedulerMsg::MockCompleteQueue { .. }
            | SchedulerMsg::InjectDeviceLost { .. }
            | SchedulerMsg::GenuineDeviceLost { .. }
            | SchedulerMsg::Shutdown => {}
        }
    }
}

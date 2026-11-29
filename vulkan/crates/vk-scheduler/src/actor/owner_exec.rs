//! Physical `VkQueue` owner-thread execution loop: `SubmitGate` acquisition,
//! `ThreadId` assertions, `vkQueueSubmit2` / `vkQueueBindSparse`, and `catch_unwind`
//! device-loss + Fence Slot 12 (`u64::MAX`) poisoning.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, ThreadId};

use ash::vk;
use crossbeam_channel::{Receiver, Sender};
use smallvec::SmallVec;
use vk_backend::{QueueHandle, QueueRole, VulkanDevice};

use crate::error::VkResultExt;
use crate::submit_gate::SubmitGate;
use crate::timeline::{QueueTicket, TimelinePool};

use super::backend::MockTimelineSync;
use super::msg::SchedulerMsg;
use super::queue_owner::{OwnerJob, OwnerJobDone, OwnerJobKind, OwnerJobResult};
use super::{DispatchOutcome, SharedState};

pub(super) enum OwnerExecBackend {
    Vulkan {
        device: Arc<VulkanDevice>,
        timelines: Arc<TimelinePool>,
        vk_queue: vk::Queue,
        queue_handle: QueueHandle,
    },
    Mock {
        sync: Arc<MockTimelineSync>,
        auto_retire: bool,
    },
}

pub(super) fn owner_thread_main(
    owner_idx: usize,
    exec_backend: OwnerExecBackend,
    submit_gate: Arc<dyn SubmitGate>,
    shared: Arc<SharedState>,
    rx: Receiver<OwnerJob>,
    backlog_waiting: Arc<AtomicBool>,
    actor_tx: Sender<SchedulerMsg>,
) {
    let owner_tid = thread::current().id();

    while let Ok(job) = rx.recv() {
        // Formal Dekker fence: pairs with L0's `backlog_waiting.store(true, Release)` +
        // `fence(SeqCst)` before `tx.try_send()`, ordering `rx.recv()`'s Release slot-free
        // strictly before reading `backlog_waiting` on both x86-64 TSO and weakly ordered CPUs.
        std::sync::atomic::fence(Ordering::SeqCst);
        if backlog_waiting.load(Ordering::Acquire) {
            let _ = actor_tx.send(SchedulerMsg::WakePump);
        }

        let OwnerJob { kind, reply } = job;

        // Do not enter SubmitGate or issue new driver calls after DeviceLost / Shutdown.
        if let Some(err) = shared.current_error() {
            let _ = reply.send(Err(err));
            continue;
        }

        let exec = catch_unwind(AssertUnwindSafe(|| {
            execute_owner_job(&exec_backend, owner_tid, &*submit_gate, kind)
        }));

        match exec {
            Ok(result) => {
                if let OwnerJobResult::Failed { ref err, .. } = result
                    && err.is_device_lost()
                {
                    shared.mark_device_lost(err.to_string(), None);
                }
                let msg = SchedulerMsg::OwnerJobDone(OwnerJobDone {
                    owner_idx,
                    reply,
                    result,
                });
                if let Err(crossbeam_channel::SendError(SchedulerMsg::OwnerJobDone(done))) =
                    actor_tx.send(msg)
                {
                    deliver_direct_after_actor_drop(done, &shared);
                }
            }
            Err(payload) => {
                let panic_msg = format_owner_panic(owner_idx, payload);
                tracing::error!(
                    %panic_msg,
                    "vk-scheduler: physical queue owner thread panicked; poisoning device state"
                );
                shared.mark_device_lost(panic_msg.clone(), None);
                let _ = reply.send(Err(shared.make_device_lost_error()));
                while let Ok(rem) = rx.try_recv() {
                    let _ = rem.reply.send(Err(shared.make_device_lost_error()));
                }
                let _ = actor_tx.send(SchedulerMsg::OwnerPanicked {
                    owner_idx,
                    detail: panic_msg,
                });
                return;
            }
        }
    }
}

fn execute_owner_job(
    backend: &OwnerExecBackend,
    owner_tid: ThreadId,
    submit_gate: &dyn SubmitGate,
    kind: OwnerJobKind,
) -> OwnerJobResult {
    assert_eq!(
        thread::current().id(),
        owner_tid,
        "vk-scheduler invariant violated: queue job executed on non-owner thread"
    );

    match kind {
        OwnerJobKind::SubmitWork {
            role,
            signal_val,
            command_buffers,
            waits,
            signal_stage_mask,
            resolution,
            fence_signal,
            had_touched_frames,
            _recorded_list,
            on_dispatched,
        } => {
            let ticket = QueueTicket::new(role, signal_val);
            match backend {
                OwnerExecBackend::Vulkan {
                    device,
                    timelines,
                    vk_queue,
                    queue_handle,
                } => {
                    assert_eq!(
                        device.queues().by_role(role).queue,
                        *vk_queue,
                        "vk-scheduler invariant violated: role routed to wrong physical VkQueue owner"
                    );
                    let wait_infos = waits.to_vk_submit_infos(timelines);
                    let cmd_infos: SmallVec<[vk::CommandBufferSubmitInfo<'_>; 4]> = command_buffers
                        .iter()
                        .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb))
                        .collect();
                    let signal_stage = if signal_stage_mask.is_empty() {
                        vk::PipelineStageFlags2::ALL_COMMANDS
                    } else {
                        signal_stage_mask
                    };
                    let signal_infos = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(timelines.semaphore(role))
                        .value(signal_val)
                        .stage_mask(signal_stage)];

                    let submit_info = vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait_infos)
                        .command_buffer_infos(&cmd_infos)
                        .signal_semaphore_infos(&signal_infos);

                    let submit_res = {
                        let _gate_guard = submit_gate.enter_submit();
                        queue_handle.with_exec_lock(|vk_q| {
                            debug_assert_eq!(vk_q, *vk_queue);
                            // SAFETY: Queue access runs strictly on its deduplicated physical
                            // owner thread and is synchronized with external present callers
                            // via Level 1 `exec_lock`; timeline semaphores belong to `device`;
                            // caller upheld command-buffer validity and resource lifetimes.
                            unsafe {
                                device.raw().queue_submit2(vk_q, &[submit_info], vk::Fence::null())
                            }
                        })
                    };
                    if let Err(err) = submit_res.vk_ctx("vkQueueSubmit2") {
                        return OwnerJobResult::Failed {
                            role,
                            ticket: Some(ticket),
                            had_touched_frames,
                            sparse_undo: None,
                            err,
                        };
                    }
                    timelines.record_submitted(role, signal_val);
                }
                OwnerExecBackend::Mock { sync, auto_retire } => {
                    {
                        let _gate_guard = submit_gate.enter_submit();
                    }
                    sync.record_submitted(role, signal_val, *auto_retire);
                }
            }

            if let Some(cb) = on_dispatched {
                cb(ticket, &waits, &resolution);
            }
            OwnerJobResult::WorkOk {
                ticket,
                waited_on: waits,
                resolution,
                fence_signal,
            }
        }
        OwnerJobKind::SparseBind {
            plan,
            t_bind,
            resolution,
            undo,
        } => {
            let ticket = QueueTicket::new(QueueRole::SparseBind, t_bind);
            match backend {
                OwnerExecBackend::Vulkan {
                    device,
                    timelines,
                    vk_queue,
                    queue_handle,
                } => {
                    assert_eq!(
                        device.queues().sparse_bind.queue,
                        *vk_queue,
                        "vk-scheduler invariant violated: SparseBind routed to wrong physical VkQueue owner"
                    );
                    let (wait_sems, wait_vals) = plan.wait_set.to_vk_sparse_waits(timelines);
                    let signal_sems = [timelines.semaphore(QueueRole::SparseBind)];
                    let signal_vals = [t_bind];

                    let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                        .signal_semaphore_values(&signal_vals);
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

                    let bind_res = {
                        let _gate_guard = submit_gate.enter_submit();
                        queue_handle.with_exec_lock(|vk_q| {
                            debug_assert_eq!(vk_q, *vk_queue);
                            // SAFETY: Sparse bind runs strictly on SparseBind's deduplicated
                            // physical owner thread under Level 1 `exec_lock`; timeline
                            // semaphores belong to `device`; caller guarantees all raw
                            // `VkBuffer` and `VkDeviceMemory` handles in `plan` are valid.
                            unsafe {
                                device
                                    .raw()
                                    .queue_bind_sparse(vk_q, &[bind_info], vk::Fence::null())
                            }
                        })
                    };
                    if let Err(err) = bind_res.vk_ctx("vkQueueBindSparse") {
                        return OwnerJobResult::Failed {
                            role: QueueRole::SparseBind,
                            ticket: Some(ticket),
                            had_touched_frames: false,
                            sparse_undo: Some(undo),
                            err,
                        };
                    }
                    timelines.record_submitted(QueueRole::SparseBind, t_bind);
                }
                OwnerExecBackend::Mock { sync, auto_retire } => {
                    {
                        let _gate_guard = submit_gate.enter_submit();
                    }
                    sync.record_submitted(QueueRole::SparseBind, t_bind, *auto_retire);
                }
            }

            OwnerJobResult::SparseOk {
                ticket,
                waited_on: plan.wait_set,
                resolution,
            }
        }
        OwnerJobKind::Callback {
            cb,
            resolution,
            waited_on,
        } => {
            cb();
            OwnerJobResult::CallbackOk {
                resolution,
                waited_on,
            }
        }
    }
}

fn deliver_direct_after_actor_drop(done: OwnerJobDone, shared: &SharedState) {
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
            let _ = done.reply.send(Ok(DispatchOutcome {
                ticket: QueueTicket::new(QueueRole::SparseBind, 0),
                resolution,
                waited_on,
            }));
        }
        OwnerJobResult::Failed { err, .. } => {
            let out_err = if err.is_device_lost() {
                shared.make_device_lost_error()
            } else {
                err
            };
            let _ = done.reply.send(Err(out_err));
        }
    }
}

fn format_owner_panic(owner_idx: usize, payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("queue owner {owner_idx} panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("queue owner {owner_idx} panicked: {s}")
    } else {
        format!("queue owner {owner_idx} panicked (non-string payload)")
    }
}

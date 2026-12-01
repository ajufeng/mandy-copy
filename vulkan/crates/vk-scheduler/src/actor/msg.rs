//! Internal message protocol between [`super::SchedulerHandle`], physical queue-owner
//! threads, and the Level 0 [`super::worker::SchedulerActor`].

use crossbeam_channel::Sender;
use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_memory::{PhysFrameId, SubmitCreditPermit};

use crate::error::SchedulerError;
use crate::gates::{FenceId, LogicalQueueId};
use crate::sparse::SparseBatch;
use crate::timeline::QueueTicket;

use super::queue_owner::OwnerJobDone;
use super::{DeferredPageMappingOp, DispatchOutcome, SchedulerStats, SubmitWork};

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
        logical_queue_id: LogicalQueueId,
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
        logical_queue_id: LogicalQueueId,
        op: DeferredPageMappingOp,
        permit: Option<SubmitCreditPermit>,
        reply: ReplyTx<DispatchOutcome>,
    },
    FenceWait {
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        fence_id: FenceId,
        value: u64,
        permit: Option<SubmitCreditPermit>,
        reply: ReplyTx<DispatchOutcome>,
    },
    FenceSignal {
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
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
    OwnerJobDone(OwnerJobDone),
    OwnerPanicked {
        owner_idx: usize,
        detail: String,
    },
    InjectDeviceLost {
        detail: String,
    },
    GenuineDeviceLost {
        detail: String,
    },
    Shutdown,
}

pub(super) fn reply_error_for_msg(msg: SchedulerMsg, err: SchedulerError) {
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
        SchedulerMsg::OwnerJobDone(done) => {
            let _ = done.reply.send(Err(err));
        }
        SchedulerMsg::RegisterFence { .. }
        | SchedulerMsg::FenceCpuSignal { .. }
        | SchedulerMsg::NotifyPresent { .. }
        | SchedulerMsg::WakePump
        | SchedulerMsg::MockCompleteQueue { .. }
        | SchedulerMsg::OwnerPanicked { .. }
        | SchedulerMsg::InjectDeviceLost { .. }
        | SchedulerMsg::GenuineDeviceLost { .. }
        | SchedulerMsg::Shutdown => {}
    }
}

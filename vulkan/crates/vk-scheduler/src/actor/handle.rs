//! Cheap `Clone + Send + Sync` [`SchedulerHandle`] for submitting work, sparse binds,
//! deferred mappings, fences, and non-blocking caller-thread timeline waits.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crossbeam_channel::Sender;
use smallvec::SmallVec;
use vk_backend::{DeviceFaultReport, QueueRole};
use vk_cmd_ir::RecordedCommandList;
use vk_memory::{PhysFrameId, SubmissionSnapshot, SubmitCreditPermit, SubmitCredits};

use crate::error::SchedulerError;
use crate::gates::{FenceId, LogicalQueueId, extract_segment_writes};
use crate::sparse::SparseBatch;
use crate::timeline::QueueTicket;

use super::msg::{RecordedSegmentItem, SchedulerMsg};
use super::{
    CALLER_WAIT_SLICE, DeferredPageMappingOp, LIFECYCLE_DEVICE_LOST, LIFECYCLE_SHUTTING_DOWN,
    SchedulerStats, SharedState, SubmissionReceipt, SubmitWork,
};

/// RAII guard marking that a host thread is actively preparing or compiling a GPU submission
/// (`ExecuteCommandLists` / PSO materialization).
///
/// While at least one guard is live, the scheduler does not consider the GPU idle-stalled,
/// preventing `WaitValue` stall/present watchdogs from prematurely releasing gates while a
/// producer queue is compiling shaders or recording its `WriteValue` command buffer.
pub struct SubmissionActivityGuard {
    shared: Arc<SharedState>,
}

impl Drop for SubmissionActivityGuard {
    fn drop(&mut self) {
        self.shared.active_submissions.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Cheap `Clone + Send + Sync` handle to the single-owner [`super::QueueScheduler`] actor.
#[derive(Clone)]
pub struct SchedulerHandle {
    pub(super) tx: Sender<SchedulerMsg>,
    pub(super) shared: Arc<SharedState>,
}

impl SchedulerHandle {
    fn acquire_credit(&self) -> Result<SubmitCreditPermit, SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        match self.shared.credits.acquire() {
            Ok(permit) => {
                if let Some(err) = self.shared.current_error() {
                    drop(permit);
                    return Err(err);
                }
                Ok(permit)
            }
            Err(_) => Err(self
                .shared
                .current_error()
                .unwrap_or(SchedulerError::Shutdown)),
        }
    }

    fn send_msg(&self, msg: SchedulerMsg) -> Result<(), SchedulerError> {
        self.tx.send(msg).map_err(|_| {
            self.shared
                .current_error()
                .unwrap_or(SchedulerError::Shutdown)
        })
    }

    /// Enqueues a work submission on `role` without blocking on held gates or GPU execution.
    ///
    /// If `work.snapshot` is `None`, acquires a pre-lock [`SubmitCredits`] permit (caller must
    /// hold no leveled locks). If `work.snapshot` is `Some(_)`, reuses the snapshot's embedded
    /// pre-lock permit without re-acquiring credits (safe to call under L3 `SubmitSnapshotLock`).
    ///
    /// # Safety
    /// Every `vk::CommandBuffer` in `work.command_buffers` must be a valid, executable primary
    /// command buffer created from this scheduler's `VulkanDevice` on `role`'s queue family,
    /// and all GPU resources referenced by those command buffers must remain live until the
    /// returned submission's [`QueueTicket`] completes.
    pub unsafe fn submit(
        &self,
        role: QueueRole,
        work: SubmitWork,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        let permit = if work.snapshot.is_some() {
            if let Some(err) = self.shared.current_error() {
                return Err(err);
            }
            None
        } else {
            Some(self.acquire_credit()?)
        };
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::SubmitWork {
            role,
            work: Box::new(work),
            permit,
            reply,
        })?;
        Ok(SubmissionReceipt {
            rx,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Enqueues a work submission using a caller-supplied pre-lock [`SubmitCreditPermit`].
    ///
    /// Safe to invoke while holding Level 3 `SubmitSnapshotLock` because no credit acquisition
    /// occurs inside this call (plan §3.3 Step 4).
    ///
    /// # Safety
    /// Same command-buffer and resource-lifetime invariants as [`Self::submit`].
    pub unsafe fn submit_with_permit(
        &self,
        role: QueueRole,
        work: SubmitWork,
        permit: SubmitCreditPermit,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            drop(permit);
            return Err(err);
        }
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::SubmitWork {
            role,
            work: Box::new(work),
            permit: Some(permit),
            reply,
        })?;
        Ok(SubmissionReceipt {
            rx,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Enqueues a work submission paired with a [`SubmissionSnapshot`] (whose embedded
    /// pre-lock permit prevents double-acquisition and L3 lock-order violations).
    ///
    /// # Safety
    /// Same command-buffer and resource-lifetime invariants as [`Self::submit`].
    pub unsafe fn submit_with_snapshot(
        &self,
        role: QueueRole,
        mut work: SubmitWork,
        snapshot: SubmissionSnapshot,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        work.snapshot = Some(snapshot);
        // SAFETY: Caller upholds `submit`'s command-buffer and lifetime contract.
        unsafe { self.submit(role, work) }
    }

    /// Splits a [`RecordedCommandList`] along its `WaitValue` segments and enqueues the
    /// entire list non-blockingly under a **single** pre-lock [`SubmitCreditPermit`] (so lists
    /// with more segments than `credit_capacity` never self-deadlock).
    pub fn submit_recorded_list(
        &self,
        list: Arc<RecordedCommandList>,
        touched_frames: SmallVec<[PhysFrameId; 8]>,
    ) -> Result<SmallVec<[SubmissionReceipt; 2]>, SchedulerError> {
        let role = QueueRole::from_command_list_type(list.list_type());
        self.submit_recorded_list_with_snapshot(role, list, touched_frames, None)
    }

    /// Marks that the caller thread is actively preparing/compiling a submission until the
    /// returned [`SubmissionActivityGuard`] is dropped (zero locks, zero allocations).
    pub fn begin_submission_activity(&self) -> SubmissionActivityGuard {
        self.shared.active_submissions.fetch_add(1, Ordering::AcqRel);
        SubmissionActivityGuard {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Splits a [`RecordedCommandList`] along its `WaitValue` segments and enqueues the entire
    /// list on `(role, LogicalQueueId::DEFAULT)` non-blockingly under a **single** pre-lock
    /// [`SubmitCreditPermit`].
    pub fn submit_recorded_list_with_snapshot(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        touched_frames: SmallVec<[PhysFrameId; 8]>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<SmallVec<[SubmissionReceipt; 2]>, SchedulerError> {
        self.submit_recorded_list_on_lane(
            role,
            LogicalQueueId::DEFAULT,
            list,
            touched_frames,
            snapshot,
        )
    }

    /// Splits a [`RecordedCommandList`] along its `WaitValue` segments and enqueues the entire
    /// list on independent logical queue lane `(role, logical_queue_id)` non-blockingly under
    /// a **single** pre-lock [`SubmitCreditPermit`].
    pub fn submit_recorded_list_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        list: Arc<RecordedCommandList>,
        touched_frames: SmallVec<[PhysFrameId; 8]>,
        mut snapshot: Option<SubmissionSnapshot>,
    ) -> Result<SmallVec<[SubmissionReceipt; 2]>, SchedulerError> {
        let permit = if snapshot.is_some() {
            if let Some(err) = self.shared.current_error() {
                drop(snapshot);
                return Err(err);
            }
            None
        } else {
            Some(self.acquire_credit()?)
        };
        let mut receipts = SmallVec::new();
        let mut segments = SmallVec::new();
        for seg in list.segments() {
            let mut work = SubmitWork::new();
            work.touched_frames = touched_frames.clone();
            work.entry_gate = seg.entry_wait.map(Into::into);
            work.writes = extract_segment_writes(&list, seg);
            work.recorded_list = Some(Arc::clone(&list));
            work.snapshot = snapshot.take();
            work.logical_queue_id = logical_queue_id;
            let (reply, rx) = crossbeam_channel::bounded(1);
            receipts.push(SubmissionReceipt {
                rx,
                shared: Arc::clone(&self.shared),
            });
            segments.push(RecordedSegmentItem {
                work: Box::new(work),
                reply,
            });
        }
        if segments.is_empty() {
            drop(snapshot);
            drop(permit);
            return Ok(receipts);
        }
        self.send_msg(SchedulerMsg::SubmitRecordedList {
            role,
            logical_queue_id,
            segments,
            permit,
        })?;
        Ok(receipts)
    }

    /// Submits a 4-step cross-queue sparse bind/unbind batch on [`QueueRole::SparseBind`].
    ///
    /// # Safety
    /// Every `vk::Buffer` and non-null `vk::DeviceMemory` handle in `batch` must be valid,
    /// live, created from this scheduler's `VulkanDevice`, and remain alive until the
    /// returned `QueueTicket` retires.
    pub unsafe fn submit_sparse(
        &self,
        batch: SparseBatch,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        let permit = self.acquire_credit()?;
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::SubmitSparse {
            batch: Box::new(batch),
            permit: Some(permit),
            reply,
        })?;
        Ok(SubmissionReceipt {
            rx,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Queues a deferred `CopyPageMappingsBatchX` operation strictly behind any held gates
    /// currently pending on `role`.
    ///
    /// # Safety
    /// If `op` is [`DeferredPageMappingOp::Sparse`], all raw Vulkan handles in its
    /// [`SparseBatch`] must uphold [`Self::submit_sparse`]'s safety invariants.
    pub unsafe fn enqueue_deferred_page_mapping(
        &self,
        role: QueueRole,
        op: DeferredPageMappingOp,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        // SAFETY: Caller upholds `enqueue_deferred_page_mapping_on_lane`'s safety contract.
        unsafe { self.enqueue_deferred_page_mapping_on_lane(role, LogicalQueueId::DEFAULT, op) }
    }

    /// Queues a deferred `CopyPageMappingsBatchX` operation strictly behind any held gates
    /// currently pending on `(role, logical_queue_id)`.
    ///
    /// # Safety
    /// Same raw-handle safety invariants as [`Self::enqueue_deferred_page_mapping`].
    pub unsafe fn enqueue_deferred_page_mapping_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        op: DeferredPageMappingOp,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        let permit = self.acquire_credit()?;
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::DeferredPageMapping {
            role,
            logical_queue_id,
            op,
            permit: Some(permit),
            reply,
        })?;
        Ok(SubmissionReceipt {
            rx,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Safe convenience wrapper queueing a host-only deferred callback behind held gates on `role`.
    pub fn enqueue_deferred_callback(
        &self,
        role: QueueRole,
        cb: Box<dyn FnOnce() + Send>,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        self.enqueue_deferred_callback_on_lane(role, LogicalQueueId::DEFAULT, cb)
    }

    /// Safe convenience wrapper queueing a host-only deferred callback on `(role, logical_queue_id)`.
    pub fn enqueue_deferred_callback_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        cb: Box<dyn FnOnce() + Send>,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        // SAFETY: `DeferredPageMappingOp::Callback` contains zero raw Vulkan handles.
        unsafe {
            self.enqueue_deferred_page_mapping_on_lane(
                role,
                logical_queue_id,
                DeferredPageMappingOp::Callback(cb),
            )
        }
    }

    /// Enqueues a D3D12 Wait-before-Signal fence wait on `role`.
    pub fn enqueue_fence_wait(
        &self,
        role: QueueRole,
        fence_id: FenceId,
        value: u64,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        self.enqueue_fence_wait_on_lane(role, LogicalQueueId::DEFAULT, fence_id, value)
    }

    /// Enqueues a D3D12 Wait-before-Signal fence wait on `(role, logical_queue_id)`.
    pub fn enqueue_fence_wait_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        fence_id: FenceId,
        value: u64,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        let permit = self.acquire_credit()?;
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::FenceWait {
            role,
            logical_queue_id,
            fence_id,
            value,
            permit: Some(permit),
            reply,
        })?;
        Ok(SubmissionReceipt {
            rx,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Enqueues a D3D12 GPU fence signal on `role` (bypasses `SubmitCredits` so a producer
    /// signal can never be starved behind held gates on another queue).
    pub fn enqueue_fence_signal(
        &self,
        role: QueueRole,
        fence_id: FenceId,
        value: u64,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        self.enqueue_fence_signal_on_lane(role, LogicalQueueId::DEFAULT, fence_id, value)
    }

    /// Enqueues a D3D12 GPU fence signal on `(role, logical_queue_id)`.
    pub fn enqueue_fence_signal_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        fence_id: FenceId,
        value: u64,
    ) -> Result<SubmissionReceipt, SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::FenceSignal {
            role,
            logical_queue_id,
            fence_id,
            value,
            reply,
        })?;
        Ok(SubmissionReceipt {
            rx,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Registers a D3D12 fence and returns its permanently addressable Console Fence Slot 12
    /// `Arc<AtomicU64>` value word (`u64::MAX` on `DeviceLost` or actor panic).
    pub fn register_fence(&self, fence_id: FenceId, initial_value: u64) -> Arc<AtomicU64> {
        let word = self.shared.fences.register(fence_id, initial_value);
        if self.shared.current_error().is_none() {
            let _ = self.tx.send(SchedulerMsg::RegisterFence {
                fence_id,
                initial_value,
            });
        }
        word
    }

    /// Returns the stable addressable Console Fence Slot 12 `Arc<AtomicU64>` word for `fence_id`.
    pub fn fence_value_word(&self, fence_id: FenceId) -> Arc<AtomicU64> {
        self.shared.fences.word(fence_id)
    }

    /// Signals a D3D12 fence from the CPU (supports virtual rewind without `.max()` clamping;
    /// updates the Fence Slot 12 `AtomicU64` synchronously and wakes held waiters).
    pub fn signal_fence_cpu(&self, fence_id: FenceId, value: u64) -> Result<(), SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.shared.fences.store(fence_id, value);
        self.send_msg(SchedulerMsg::FenceCpuSignal { fence_id, value })
    }

    /// Notifies the scheduler whether a Present is queued (enables release condition (b)).
    pub fn notify_present(&self, queued: bool) -> Result<(), SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.send_msg(SchedulerMsg::NotifyPresent { queued })
    }

    /// Nudges the actor to immediately re-poll held gates (e.g. after a CPU write to `ValueMemory`).
    pub fn wake_pump(&self) -> Result<(), SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.send_msg(SchedulerMsg::WakePump)
    }

    /// Waits on the **caller thread** (never blocking the Level 0 actor thread) for `ticket`
    /// to complete within `timeout`, checking for `DeviceLost`/`Shutdown` every 5 ms.
    pub fn wait_ticket(
        &self,
        ticket: QueueTicket,
        timeout: Duration,
    ) -> Result<bool, SchedulerError> {
        if ticket.is_trivially_signaled() {
            return match self.shared.current_error() {
                Some(err) => Err(err),
                None => Ok(true),
            };
        }
        let deadline = Instant::now().checked_add(timeout);
        loop {
            if let Some(err) = self.shared.current_error() {
                return Err(err);
            }
            let slice = match deadline {
                Some(dl) => dl
                    .saturating_duration_since(Instant::now())
                    .min(CALLER_WAIT_SLICE),
                None => CALLER_WAIT_SLICE,
            };

            if let Some(ref sync) = self.shared.mock_sync {
                if sync.wait_ticket_slice(ticket, slice) {
                    return Ok(true);
                }
            } else {
                let pool = self.shared.timelines.read().clone().ok_or_else(|| {
                    self.shared
                        .current_error()
                        .unwrap_or(SchedulerError::Shutdown)
                })?;
                match pool.wait_for(ticket, slice) {
                    Ok(true) => {
                        let _ = self.tx.send(SchedulerMsg::WakePump);
                        return Ok(true);
                    }
                    Ok(false) => {}
                    Err(err) => {
                        if err.is_device_lost() {
                            let msg = err.to_string();
                            self.shared.mark_device_lost(msg.clone(), None);
                            let _ = self.tx.send(SchedulerMsg::GenuineDeviceLost { detail: msg });
                            return Err(self.shared.make_device_lost_error());
                        }
                        return Err(err);
                    }
                }
            }

            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                return Ok(false);
            }
        }
    }

    /// Waits on the **caller thread** (never blocking the Level 0 actor thread) until all
    /// submitted GPU work across all 5 queues has retired within `timeout`.
    pub fn wait_idle(&self, timeout: Duration) -> Result<bool, SchedulerError> {
        let deadline = Instant::now().checked_add(timeout);
        loop {
            if let Some(err) = self.shared.current_error() {
                return Err(err);
            }
            let slice = match deadline {
                Some(dl) => dl
                    .saturating_duration_since(Instant::now())
                    .min(CALLER_WAIT_SLICE),
                None => CALLER_WAIT_SLICE,
            };

            if let Some(ref sync) = self.shared.mock_sync {
                if sync.wait_idle_slice(slice) {
                    return Ok(true);
                }
            } else {
                let pool = self.shared.timelines.read().clone().ok_or_else(|| {
                    self.shared
                        .current_error()
                        .unwrap_or(SchedulerError::Shutdown)
                })?;
                match pool.wait_idle(slice) {
                    Ok(true) => {
                        let _ = self.tx.send(SchedulerMsg::WakePump);
                        return Ok(true);
                    }
                    Ok(false) => {}
                    Err(err) => {
                        if err.is_device_lost() {
                            let msg = err.to_string();
                            self.shared.mark_device_lost(msg.clone(), None);
                            let _ = self.tx.send(SchedulerMsg::GenuineDeviceLost { detail: msg });
                            return Err(self.shared.make_device_lost_error());
                        }
                        return Err(err);
                    }
                }
            }

            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                return Ok(false);
            }
        }
    }

    /// Queries a point-in-time [`SchedulerStats`] snapshot from the actor.
    pub fn stats(&self) -> Result<SchedulerStats, SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::QueryStats { reply })?;
        rx.recv().map_err(|_| {
            self.shared
                .current_error()
                .unwrap_or(SchedulerError::Shutdown)
        })?
    }

    /// Returns the `(SparseBind, T_bind)` ticket required before recycling physical backing
    /// slots of `frames`.
    pub fn backing_recycle_ticket(
        &self,
        frames: &[PhysFrameId],
    ) -> Result<QueueTicket, SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.send_msg(SchedulerMsg::BackingRecycleTicket {
            frames: SmallVec::from_slice(frames),
            reply,
        })?;
        rx.recv().map_err(|_| {
            self.shared
                .current_error()
                .unwrap_or(SchedulerError::Shutdown)
        })?
    }

    /// Mock-only helper advancing the simulated completed timeline counter for `role`.
    pub fn mock_complete_queue(
        &self,
        role: QueueRole,
        completed_val: u64,
    ) -> Result<(), SchedulerError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.send_msg(SchedulerMsg::MockCompleteQueue {
            role,
            completed_val,
        })
    }

    /// Injects a simulated device-loss event, immediately poisoning `SubmitCredits`,
    /// Console Fence Slot 12 words (`u64::MAX`), and failing all pending/held callers
    /// without invoking `vkGetDeviceFaultInfoEXT` on a non-lost `VkDevice`.
    pub fn inject_device_lost(&self, detail: impl Into<String>) {
        let msg = detail.into();
        self.shared.mark_device_lost(msg.clone(), None);
        let _ = self.tx.send(SchedulerMsg::InjectDeviceLost { detail: msg });
    }

    /// Returns `true` if `VK_ERROR_DEVICE_LOST` (or an actor panic) has occurred.
    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.shared.lifecycle.load(Ordering::Acquire) == LIFECYCLE_DEVICE_LOST
    }

    /// Returns `true` if shutdown has started or completed.
    #[inline]
    pub fn is_shutdown(&self) -> bool {
        self.shared.lifecycle.load(Ordering::Acquire) == LIFECYCLE_SHUTTING_DOWN
    }

    /// Returns any captured `VK_EXT_device_fault` report recorded upon genuine device loss.
    pub fn device_fault_report(&self) -> Option<DeviceFaultReport> {
        self.shared.fault_report.lock().clone()
    }

    /// Returns the underlying pre-lock [`SubmitCredits`] pool.
    #[inline]
    pub fn submit_credits(&self) -> &SubmitCredits {
        &self.shared.credits
    }

    /// Returns the number of deduplicated physical `VkQueue` owner threads spawned by this
    /// scheduler (`1..=5`).
    pub fn queue_owner_count(&self) -> usize {
        self.shared
            .owner_meta
            .read()
            .as_ref()
            .map_or(0, |m| m.owner_thread_ids.len())
    }

    /// Returns the OS [`std::thread::ThreadId`] of the dedicated physical queue-owner thread
    /// servicing `role`. Two logical roles sharing one physical `vk::Queue` return the exact
    /// same `ThreadId`.
    pub fn queue_owner_thread_id(&self, role: QueueRole) -> Option<std::thread::ThreadId> {
        let guard = self.shared.owner_meta.read();
        let meta = guard.as_ref()?;
        let owner_idx = meta.role_to_owner[crate::timeline::queue_role_index(role)];
        meta.owner_thread_ids.get(owner_idx).copied()
    }

    /// Returns the cumulative count of bounded depth-2 handoff backpressure events observed
    /// when a physical queue owner's handoff channel was full and L0 staged work non-blockingly.
    #[inline]
    pub fn owner_backpressure_events(&self) -> u64 {
        self.shared.owner_backpressure_events.load(Ordering::Relaxed)
    }
}

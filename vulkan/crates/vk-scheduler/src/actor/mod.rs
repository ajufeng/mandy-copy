//! Single-owner Level 0 `QueueScheduler` actor thread and `SchedulerHandle`
//! (plan §1.5, §3.2, §3.5, §3.9, §4.1).
//!
//! - Title threads interact exclusively through cheap `Clone + Send + Sync` [`SchedulerHandle`].
//! - Submissions acquire a pre-lock [`SubmitCredits`] permit (or accept an already-acquired
//!   permit / [`vk_memory::SubmissionSnapshot`] safely under Level 3 `SubmitSnapshotLock`)
//!   BEFORE sending over `crossbeam-channel`.
//! - `wait_ticket` / `wait_idle` execute on the **caller thread** in bounded 5 ms slices via
//!   shared [`TimelinePool`] / mock sync, NEVER blocking the single-owner actor thread.
//! - The actor thread wraps its event loop in `std::panic::catch_unwind` to poison
//!   `SubmitCredits`, Console Fence Slot 12 words (`u64::MAX`), and pending waiters on panic.

mod backend;
mod handle;
mod worker;

pub use handle::SchedulerHandle;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ash::vk;
use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError};
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;
use vk_backend::{DeviceFaultReport, VulkanDevice, ZeroPage};
use vk_cmd_ir::RecordedCommandList;
use vk_memory::{
    DEFAULT_MAX_FRAMES, DEFAULT_SUBMIT_CREDITS, PhysFrameId, SubmissionSnapshot, SubmitCredits,
};

use crate::error::SchedulerError;
use crate::gates::{
    FenceRegistry, GateConfig, GateEngine, GatePredicate, GateResolution, GateStats,
    NullValueMemory, ValueMemory, WriteValueSpec,
};
use crate::sparse::{SparseBatch, SparseCoordinator};
use crate::timeline::{QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitSet};

use backend::{ActorBackend, MockActorState, MockTimelineSync, VulkanActorState};
use worker::{SchedulerActor, SchedulerMsg};

pub(super) const LIFECYCLE_RUNNING: u8 = 0;
pub(super) const LIFECYCLE_SHUTTING_DOWN: u8 = 1;
pub(super) const LIFECYCLE_DEVICE_LOST: u8 = 2;

pub(super) const CALLER_WAIT_SLICE: Duration = Duration::from_millis(5);

/// Default bounded wait timeout during graceful scheduler shutdown.
pub const DEFAULT_SHUTDOWN_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Configuration for [`QueueScheduler::spawn`] and [`QueueScheduler::spawn_mock`].
pub struct SchedulerConfig {
    /// Physical frame capacity for L0 [`vk_memory::FrameQueueUseTable`].
    pub max_frames: usize,
    /// Optional caller-owned [`SubmitCredits`] pool (e.g. from `AddressSpace::submit_credits()`).
    /// When `None`, allocates a new pool with [`Self::credit_capacity`] permits.
    pub submit_credits: Option<SubmitCredits>,
    /// Capacity for newly created [`SubmitCredits`] when `submit_credits` is `None` (default: 64).
    pub credit_capacity: usize,
    /// Gate polling and unmet-release watchdog configuration.
    pub gate_config: GateConfig,
    /// Guest/test memory backing `WriteValue` / `WaitValue` atomic operations.
    pub value_memory: Arc<dyn ValueMemory>,
    /// Whether `ZeroPage` allocation should request `BUFFER_DEVICE_ADDRESS_CAPTURE_REPLAY`.
    pub capture_replay_zero_page: bool,
    /// Optional explicit [`ZeroPage`] override (used by tests exercising both unbind modes).
    pub zero_page_override: Option<Option<ZeroPage>>,
    /// Bounded GPU drain timeout during graceful shutdown.
    pub shutdown_wait_timeout: Duration,
    /// OS thread name for the single-owner scheduler actor.
    pub thread_name: String,
    /// Mock-only: whether mock submissions automatically retire immediately (`false` keeps
    /// tickets in flight until `mock_complete_queue`).
    pub mock_auto_retire: bool,
    /// Mock-only: sparse block alignment for pure sparse planning tests (default: 64 KiB).
    pub mock_sparse_block_align: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_FRAMES,
            submit_credits: None,
            credit_capacity: DEFAULT_SUBMIT_CREDITS,
            gate_config: GateConfig::default(),
            value_memory: Arc::new(NullValueMemory),
            capture_replay_zero_page: false,
            zero_page_override: None,
            shutdown_wait_timeout: DEFAULT_SHUTDOWN_WAIT_TIMEOUT,
            thread_name: "leonida-vk-scheduler".to_owned(),
            mock_auto_retire: false,
            mock_sparse_block_align: vk_backend::ZERO_PAGE_BYTES,
        }
    }
}

/// Optional callback invoked on the scheduler thread immediately when a work item is dispatched.
pub type OnDispatchedCallback = Box<dyn FnOnce(QueueTicket, &WaitSet, &GateResolution) + Send>;

/// One command-submission payload submitted to a logical [`vk_backend::QueueRole`].
pub struct SubmitWork {
    /// Recorded Vulkan primary command buffers to submit via `vkQueueSubmit2`.
    /// Callers passing non-empty command buffers must uphold the `# Safety` contract of
    /// [`SchedulerHandle::submit`] / [`SchedulerHandle::submit_with_permit`].
    pub command_buffers: SmallVec<[vk::CommandBuffer; 4]>,
    /// Physical frames accessed by this batch (updates L0 `FrameQueueUseTable` and injects
    /// automatic `(SparseBind, T_bind)` waits).
    pub touched_frames: SmallVec<[PhysFrameId; 8]>,
    /// Explicit caller timeline waits merged with sparse/relay waits.
    pub extra_waits: WaitSet,
    /// When `true`, also injects cross-queue read/write frame waits from `FrameQueueUseTable`
    /// (required for staging uploads overwriting frames in flight on another queue, §3.3 Step 5).
    pub include_cross_queue_frame_waits: bool,
    /// Signal stage mask for `VkSubmitInfo2` (default: `ALL_COMMANDS`).
    pub signal_stage_mask: vk::PipelineStageFlags2,
    /// Optional `WaitValue32/64` gate checked non-blockingly before dispatch.
    pub entry_gate: Option<GatePredicate>,
    /// `WriteValue32/64` commands emitted by this work item (enables GPU-to-GPU relay).
    pub writes: SmallVec<[WriteValueSpec; 4]>,
    /// Optional immutable IR snapshot retained until submission is dispatched.
    pub recorded_list: Option<Arc<RecordedCommandList>>,
    /// Optional submission-point memory snapshot carrying its own pre-lock `SubmitCreditPermit`.
    pub snapshot: Option<SubmissionSnapshot>,
    /// Optional dispatch notification callback.
    pub on_dispatched: Option<OnDispatchedCallback>,
}

impl Default for SubmitWork {
    fn default() -> Self {
        Self {
            command_buffers: SmallVec::new(),
            touched_frames: SmallVec::new(),
            extra_waits: WaitSet::new(),
            include_cross_queue_frame_waits: false,
            signal_stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
            entry_gate: None,
            writes: SmallVec::new(),
            recorded_list: None,
            snapshot: None,
            on_dispatched: None,
        }
    }
}

impl SubmitWork {
    /// Creates an empty [`SubmitWork`] batch.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`SubmitWork`] containing one recorded `vk::CommandBuffer`.
    #[inline]
    pub fn from_command_buffer(cmd: vk::CommandBuffer) -> Self {
        let mut w = Self::new();
        w.command_buffers.push(cmd);
        w
    }
}

/// Deferred `CopyPageMappingsBatchX` / sparse remap queued behind held work on a logical queue.
pub enum DeferredPageMappingOp {
    /// Real 4-step `vkQueueBindSparse` batch executed once preceding held gates open.
    Sparse(Box<SparseBatch>),
    /// Host callback executed strictly in FIFO order once preceding held gates open.
    Callback(Box<dyn FnOnce() + Send>),
}

impl DeferredPageMappingOp {
    /// Wraps a [`SparseBatch`] as a deferred page-mapping operation.
    #[inline]
    pub fn sparse(batch: SparseBatch) -> Self {
        Self::Sparse(Box::new(batch))
    }
}

/// Result delivered asynchronously when a submitted operation is dispatched onto Vulkan/mock queues.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchOutcome {
    /// Monotonic [`QueueTicket`] signaled by this dispatch.
    pub ticket: QueueTicket,
    /// Gate resolution path taken (`Ungated`, `SatisfiedByCpuPoll`, `SatisfiedByGpuRelay`, etc.).
    pub resolution: GateResolution,
    /// Final deduplicated [`WaitSet`] attached to the GPU submission (for verification & telemetry).
    pub waited_on: WaitSet,
}

/// Non-blocking receipt returned immediately by [`SchedulerHandle`] submission calls.
///
/// Dropping a receipt without awaiting it never blocks or cancels the submission.
pub struct SubmissionReceipt {
    pub(super) rx: Receiver<Result<DispatchOutcome, SchedulerError>>,
}

impl SubmissionReceipt {
    /// Blocks the caller until the operation is dispatched or fails (e.g. `DeviceLost`/`Shutdown`).
    pub fn wait(self) -> Result<DispatchOutcome, SchedulerError> {
        self.rx.recv().map_err(|_| SchedulerError::Shutdown)?
    }

    /// Waits up to `timeout` for dispatch; returns `Ok(None)` if still held behind a gate.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Result<Option<DispatchOutcome>, SchedulerError> {
        match self.rx.recv_timeout(timeout) {
            Ok(res) => res.map(Some),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(SchedulerError::Shutdown),
        }
    }

    /// Non-blocking poll for dispatch completion.
    pub fn try_recv(&self) -> Result<Option<DispatchOutcome>, SchedulerError> {
        match self.rx.try_recv() {
            Ok(res) => res.map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(SchedulerError::Shutdown),
        }
    }
}

/// Point-in-time scheduler telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Cumulative gate resolution & watchdog counters.
    pub gates: GateStats,
    /// Number of currently queued/held operations across all 5 queues.
    pub pending_ops: usize,
    /// Total `vkQueueSubmit2` / mock work submissions dispatched.
    pub total_work_submits: u64,
    /// Total `vkQueueBindSparse` / deferred sparse operations dispatched.
    pub total_sparse_submits: u64,
    /// Highest submitted timeline counter per queue role.
    pub last_submitted: [u64; QUEUE_ROLE_COUNT],
    /// Latest known completed timeline counter per queue role.
    pub last_completed: [u64; QUEUE_ROLE_COUNT],
}

struct SharedState {
    lifecycle: AtomicU8,
    fault_report: Mutex<Option<DeviceFaultReport>>,
    fault_detail: Mutex<Option<String>>,
    credits: SubmitCredits,
    fences: Arc<FenceRegistry>,
    timelines: RwLock<Option<Arc<TimelinePool>>>,
    mock_sync: Option<Arc<MockTimelineSync>>,
}

impl SharedState {
    fn current_error(&self) -> Option<SchedulerError> {
        match self.lifecycle.load(Ordering::Acquire) {
            LIFECYCLE_RUNNING => None,
            LIFECYCLE_SHUTTING_DOWN => Some(SchedulerError::Shutdown),
            LIFECYCLE_DEVICE_LOST => Some(self.make_device_lost_error()),
            _ => Some(SchedulerError::Shutdown),
        }
    }

    fn make_device_lost_error(&self) -> SchedulerError {
        let detail = self
            .fault_detail
            .lock()
            .clone()
            .unwrap_or_else(|| "VK_ERROR_DEVICE_LOST".to_owned());
        let report = self.fault_report.lock().clone();
        SchedulerError::device_lost(detail, report)
    }

    fn mark_device_lost(&self, detail: String, report: Option<DeviceFaultReport>) {
        if let Some(r) = report {
            *self.fault_report.lock() = Some(r);
        }
        {
            let mut d = self.fault_detail.lock();
            if d.is_none() {
                *d = Some(detail);
            }
        }
        self.lifecycle
            .store(LIFECYCLE_DEVICE_LOST, Ordering::Release);
        self.fences.poison_all_device_lost();
        self.credits.signal_device_lost();
        if let Some(ref sync) = self.mock_sync {
            sync.notify_all();
        }
    }

    fn mark_shutting_down(&self) {
        let _ = self.lifecycle.compare_exchange(
            LIFECYCLE_RUNNING,
            LIFECYCLE_SHUTTING_DOWN,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        self.credits.signal_device_lost();
        if let Some(ref sync) = self.mock_sync {
            sync.notify_all();
        }
    }

    fn clear_timelines(&self) {
        *self.timelines.write() = None;
        if let Some(ref sync) = self.mock_sync {
            sync.notify_all();
        }
    }
}

/// Single-owner Level 0 Vulkan queue scheduler actor.
///
/// Dropping [`QueueScheduler`] performs a deadlock-free graceful shutdown that drains all
/// pending credits & gates, waits for in-flight GPU work, destroys all Vulkan timeline
/// semaphores and `ZeroPage`, and joins the scheduler thread.
pub struct QueueScheduler {
    handle: SchedulerHandle,
    join_handle: Option<JoinHandle<()>>,
}

impl QueueScheduler {
    /// Spawns a live Vulkan 1.3 [`QueueScheduler`] actor owning `TimelinePool`,
    /// L0 [`SparseCoordinator`], and [`GateEngine`].
    pub fn spawn(
        device: Arc<VulkanDevice>,
        mut config: SchedulerConfig,
    ) -> Result<Self, SchedulerError> {
        let timelines = Arc::new(TimelinePool::new(Arc::clone(&device))?);
        let sparse = match config.zero_page_override.take() {
            Some(zp_opt) => SparseCoordinator::with_zero_page(&device, config.max_frames, zp_opt),
            None => SparseCoordinator::new_vulkan(
                Arc::clone(&device),
                config.max_frames,
                config.capture_replay_zero_page,
            ),
        };
        let shared_timelines = Some(Arc::clone(&timelines));
        let backend = ActorBackend::Vulkan(VulkanActorState {
            device,
            timelines,
            sparse,
        });
        Self::spawn_with_backend(backend, shared_timelines, None, config)
    }

    /// Spawns a pure mock [`QueueScheduler`] actor (no Vulkan device required) for
    /// deterministic unit & concurrency tests.
    pub fn spawn_mock(config: SchedulerConfig) -> Result<Self, SchedulerError> {
        let sync = Arc::new(MockTimelineSync::new());
        let backend = ActorBackend::Mock(MockActorState {
            sparse: SparseCoordinator::new_pure(config.max_frames, config.mock_sparse_block_align),
            next_values: [1u64; QUEUE_ROLE_COUNT],
            submitted: [0u64; QUEUE_ROLE_COUNT],
            completed: [0u64; QUEUE_ROLE_COUNT],
            auto_retire: config.mock_auto_retire,
            sync: Arc::clone(&sync),
        });
        Self::spawn_with_backend(backend, None, Some(sync), config)
    }

    fn spawn_with_backend(
        backend: ActorBackend,
        shared_timelines: Option<Arc<TimelinePool>>,
        mock_sync: Option<Arc<MockTimelineSync>>,
        config: SchedulerConfig,
    ) -> Result<Self, SchedulerError> {
        let credits = config
            .submit_credits
            .unwrap_or_else(|| SubmitCredits::new(config.credit_capacity));
        let fences = Arc::new(FenceRegistry::new());
        let shared = Arc::new(SharedState {
            lifecycle: AtomicU8::new(LIFECYCLE_RUNNING),
            fault_report: Mutex::new(None),
            fault_detail: Mutex::new(None),
            credits,
            fences: Arc::clone(&fences),
            timelines: RwLock::new(shared_timelines),
            mock_sync,
        });
        let (tx, rx) = crossbeam_channel::unbounded();
        let actor_shared = Arc::clone(&shared);
        let thread_name = config.thread_name.clone();
        let gate_config = config.gate_config;
        let value_memory = config.value_memory;
        let shutdown_wait_timeout = config.shutdown_wait_timeout;

        let join_handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let mut actor = SchedulerActor {
                    backend,
                    gates: GateEngine::with_fence_registry(gate_config, fences),
                    value_memory,
                    shared: actor_shared,
                    rx,
                    shutdown_wait_timeout,
                    total_work_submits: 0,
                    total_sparse_submits: 0,
                    last_known_completed: [0u64; QUEUE_ROLE_COUNT],
                    genuine_device_lost: false,
                    exiting: false,
                };
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| actor.run())) {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        format!("scheduler actor panicked: {s}")
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        format!("scheduler actor panicked: {s}")
                    } else {
                        "scheduler actor panicked (non-string payload)".to_owned()
                    };
                    actor.poison_on_panic(msg);
                }
            })
            .map_err(|e| {
                SchedulerError::InvalidArgument(format!("failed to spawn scheduler thread: {e}"))
            })?;

        Ok(Self {
            handle: SchedulerHandle { tx, shared },
            join_handle: Some(join_handle),
        })
    }

    /// Returns a cloneable [`SchedulerHandle`] for submitting work from any thread.
    #[inline]
    pub fn handle(&self) -> SchedulerHandle {
        self.handle.clone()
    }

    /// Explicitly shuts down the actor, draining all gates/credits and joining the thread.
    pub fn shutdown(mut self) {
        self.shutdown_in_place();
    }

    fn shutdown_in_place(&mut self) {
        self.handle.shared.mark_shutting_down();
        let _ = self.handle.tx.send(SchedulerMsg::Shutdown);
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

impl Drop for QueueScheduler {
    fn drop(&mut self) {
        self.shutdown_in_place();
    }
}

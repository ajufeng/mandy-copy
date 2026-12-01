//! Single-owner Level 0 `QueueScheduler` actor thread, deduplicated per-physical-`VkQueue`
//! owner threads, and `SchedulerHandle` (plan v5.1 §1.5, §3.2, §3.5, §3.9, §4.1).
//!
//! - Title threads interact exclusively through cheap `Clone + Send + Sync` [`SchedulerHandle`].
//! - Submissions acquire a pre-lock [`SubmitCredits`] permit (or accept an already-acquired
//!   permit / [`vk_memory::SubmissionSnapshot`] safely under Level 3 `SubmitSnapshotLock`)
//!   BEFORE sending over `crossbeam-channel`.
//! - The Level 0 `QueueScheduler` actor is a pure state machine: it makes **ZERO**
//!   `vkQueueSubmit2` / `vkQueueBindSparse` calls, holds zero locks across driver calls, and
//!   NEVER blocks on [`SubmitGate`] or driver locks.
//! - Dedicated per-physical-`VkQueue` owner threads (deduplicated by physical `vk::Queue`
//!   handle) receive planned submissions over bounded depth-2 channels, acquire
//!   [`SubmitGate::enter_submit`] strictly around `vkQueueSubmit2` / `vkQueueBindSparse`,
//!   assert owner `ThreadId` on every submit, and wrap execution in `std::panic::catch_unwind`.
//! - `wait_ticket` / `wait_idle` execute on the **caller thread** in bounded 5 ms slices via
//!   shared [`TimelinePool`] / mock sync, NEVER blocking the single-owner actor thread.

mod backend;
mod handle;
mod msg;
mod owner_exec;
mod queue_owner;
mod worker;

pub use handle::{SchedulerHandle, SubmissionActivityGuard};
pub use queue_owner::QUEUE_OWNER_HANDOFF_DEPTH;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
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
    LogicalQueueId, NullValueMemory, ValueMemory, WriteValueSpec,
};
use crate::sparse::{SparseBatch, SparseCoordinator};
use crate::submit_gate::{NoopSubmitGate, SubmitGate};
use crate::timeline::{QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitSet};

use backend::{ActorBackend, MockActorState, MockTimelineSync, VulkanActorState};
use msg::SchedulerMsg;
use queue_owner::{QueueOwnerMetadata, QueueOwnerPool};
use worker::SchedulerActor;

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
    /// Gate polling and unmet-release watchdog / value-wait budget configuration.
    pub gate_config: GateConfig,
    /// Guest/test memory backing `WriteValue` / `WaitValue` atomic operations.
    pub value_memory: Arc<dyn ValueMemory>,
    /// Optional [`SubmitGate`] acquired strictly on physical `VkQueue` owner threads around
    /// `vkQueueSubmit2` / `vkQueueBindSparse` (NEVER on the Level 0 `QueueScheduler` actor).
    /// When `None`, defaults to [`NoopSubmitGate`].
    pub submit_gate: Option<Arc<dyn SubmitGate>>,
    /// Whether `ZeroPage` allocation should request `BUFFER_DEVICE_ADDRESS_CAPTURE_REPLAY`.
    pub capture_replay_zero_page: bool,
    /// Optional explicit [`ZeroPage`] override (used by tests exercising both unbind modes).
    pub zero_page_override: Option<Option<ZeroPage>>,
    /// Bounded GPU drain timeout during graceful shutdown.
    pub shutdown_wait_timeout: Duration,
    /// OS thread name for the single-owner scheduler actor (owner threads use `<name>-qN`).
    pub thread_name: String,
    /// Mock-only: whether mock submissions automatically retire immediately (`false` keeps
    /// tickets in flight until `mock_complete_queue`).
    pub mock_auto_retire: bool,
    /// Mock-only: sparse block alignment for pure sparse planning tests (default: 64 KiB).
    pub mock_sparse_block_align: u64,
    /// Mock-only: optional physical-queue group assignment per logical `QueueRole` index
    /// (`[Direct, AsyncCompute, AsyncCopy, SparseBind, Present]`). Roles sharing a group ID
    /// share a single deduplicated owner thread. `None` assigns 5 distinct owners `[0,1,2,3,4]`.
    pub mock_physical_queue_groups: Option<[u8; QUEUE_ROLE_COUNT]>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_FRAMES,
            submit_credits: None,
            credit_capacity: DEFAULT_SUBMIT_CREDITS,
            gate_config: GateConfig::default(),
            value_memory: Arc::new(NullValueMemory),
            submit_gate: None,
            capture_replay_zero_page: false,
            zero_page_override: None,
            shutdown_wait_timeout: DEFAULT_SHUTDOWN_WAIT_TIMEOUT,
            thread_name: "leonida-vk-scheduler".to_owned(),
            mock_auto_retire: false,
            mock_sparse_block_align: vk_backend::ZERO_PAGE_BYTES,
            mock_physical_queue_groups: None,
        }
    }
}

impl SchedulerConfig {
    /// Attaches a [`SubmitGate`] invoked strictly by physical `VkQueue` owner threads.
    #[inline]
    pub fn with_submit_gate(mut self, gate: Arc<dyn SubmitGate>) -> Self {
        self.submit_gate = Some(gate);
        self
    }

    /// Configures simulated physical queue deduplication groups for [`QueueScheduler::spawn_mock`].
    #[inline]
    pub fn with_mock_physical_queue_groups(mut self, groups: [u8; QUEUE_ROLE_COUNT]) -> Self {
        self.mock_physical_queue_groups = Some(groups);
        self
    }
}

/// Optional callback invoked on the physical queue-owner thread immediately after a work
/// item succeeds submission.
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
    /// Independent logical guest queue lane (`LogicalQueueId::DEFAULT` for legacy callers).
    pub logical_queue_id: LogicalQueueId,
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
            logical_queue_id: LogicalQueueId::DEFAULT,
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
    pub(in crate::actor) rx: Receiver<Result<DispatchOutcome, SchedulerError>>,
    pub(in crate::actor) shared: Arc<SharedState>,
}

impl SubmissionReceipt {
    fn disconnected_error(&self) -> SchedulerError {
        self.shared
            .current_error()
            .unwrap_or(SchedulerError::Shutdown)
    }

    /// Blocks the caller until the operation is dispatched or fails (e.g. `DeviceLost`/`Shutdown`).
    pub fn wait(self) -> Result<DispatchOutcome, SchedulerError> {
        self.rx.recv().map_err(|_| self.disconnected_error())?
    }

    /// Waits up to `timeout` for dispatch; returns `Ok(None)` if still held behind a gate.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
    ) -> Result<Option<DispatchOutcome>, SchedulerError> {
        match self.rx.recv_timeout(timeout) {
            Ok(res) => res.map(Some),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(self.disconnected_error()),
        }
    }

    /// Non-blocking poll for dispatch completion.
    pub fn try_recv(&self) -> Result<Option<DispatchOutcome>, SchedulerError> {
        match self.rx.try_recv() {
            Ok(res) => res.map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(self.disconnected_error()),
        }
    }
}

/// Point-in-time scheduler telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    /// Cumulative gate resolution & watchdog counters.
    pub gates: GateStats,
    /// Number of currently queued/held operations across all 5 queues (including L0 owner backlogs).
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

pub(in crate::actor) struct SharedState {
    pub(in crate::actor) lifecycle: AtomicU8,
    pub(in crate::actor) fault_report: Mutex<Option<DeviceFaultReport>>,
    pub(in crate::actor) fault_detail: Mutex<Option<String>>,
    pub(in crate::actor) credits: SubmitCredits,
    pub(in crate::actor) fences: Arc<FenceRegistry>,
    pub(in crate::actor) timelines: RwLock<Option<Arc<TimelinePool>>>,
    pub(in crate::actor) mock_sync: Option<Arc<MockTimelineSync>>,
    pub(in crate::actor) owner_meta: RwLock<Option<QueueOwnerMetadata>>,
    pub(in crate::actor) owner_backpressure_events: AtomicU64,
    /// Number of host threads actively preparing/compiling a submission (`ExecuteCommandLists` /
    /// PSO materialization). While `> 0`, held gates are not idle-stalled.
    pub(in crate::actor) active_submissions: AtomicU32,
}

impl SharedState {
    pub(super) fn current_error(&self) -> Option<SchedulerError> {
        match self.lifecycle.load(Ordering::Acquire) {
            LIFECYCLE_RUNNING => None,
            LIFECYCLE_SHUTTING_DOWN => Some(SchedulerError::Shutdown),
            LIFECYCLE_DEVICE_LOST => Some(self.make_device_lost_error()),
            _ => Some(SchedulerError::Shutdown),
        }
    }

    pub(super) fn make_device_lost_error(&self) -> SchedulerError {
        let detail = self
            .fault_detail
            .lock()
            .clone()
            .unwrap_or_else(|| "VK_ERROR_DEVICE_LOST".to_owned());
        let report = self.fault_report.lock().clone();
        SchedulerError::device_lost(detail, report)
    }

    pub(super) fn mark_device_lost(&self, detail: String, report: Option<DeviceFaultReport>) {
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

    pub(super) fn mark_shutting_down(&self) {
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

    pub(super) fn clear_timelines(&self) {
        *self.timelines.write() = None;
        if let Some(ref sync) = self.mock_sync {
            sync.notify_all();
        }
    }

    #[inline]
    pub(super) fn record_owner_backpressure(&self) {
        self.owner_backpressure_events
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Single-owner Level 0 Vulkan queue scheduler actor + deduplicated per-physical-`VkQueue`
/// owner thread pool.
///
/// Dropping [`QueueScheduler`] performs a deadlock-free 4-stage graceful shutdown:
/// drain L0 actor -> flush & join all queue-owner threads -> `device.wait_idle()` ->
/// destroy all Vulkan timeline semaphores and `ZeroPage`.
pub struct QueueScheduler {
    handle: SchedulerHandle,
    join_handle: Option<JoinHandle<()>>,
}

impl QueueScheduler {
    /// Spawns a live Vulkan 1.3 [`QueueScheduler`] actor owning `TimelinePool`,
    /// L0 [`SparseCoordinator`], [`GateEngine`], and one physical queue-owner thread per
    /// distinct `vk::Queue` handle.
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
        let (tx, rx) = crossbeam_channel::unbounded();
        let fences = Arc::new(FenceRegistry::new());
        let shared = Self::make_shared(&config, Arc::clone(&fences), Some(Arc::clone(&timelines)), None);
        let submit_gate: Arc<dyn SubmitGate> = config
            .submit_gate
            .take()
            .unwrap_or_else(|| Arc::new(NoopSubmitGate));

        let (owners, owner_meta) = QueueOwnerPool::spawn_vulkan(
            &device,
            &timelines,
            submit_gate,
            Arc::clone(&shared),
            tx.clone(),
            &config.thread_name,
        )?;
        *shared.owner_meta.write() = Some(owner_meta);

        let backend = ActorBackend::Vulkan(VulkanActorState {
            device,
            timelines,
            sparse,
        });
        Self::spawn_actor_thread(backend, owners, fences, shared, tx, rx, config)
    }

    /// Spawns a pure mock [`QueueScheduler`] actor (no Vulkan device required) backed by
    /// deduplicated mock physical queue-owner threads for deterministic unit & concurrency tests.
    pub fn spawn_mock(mut config: SchedulerConfig) -> Result<Self, SchedulerError> {
        let sync = Arc::new(MockTimelineSync::new());
        let (tx, rx) = crossbeam_channel::unbounded();
        let fences = Arc::new(FenceRegistry::new());
        let shared = Self::make_shared(&config, Arc::clone(&fences), None, Some(Arc::clone(&sync)));
        let submit_gate: Arc<dyn SubmitGate> = config
            .submit_gate
            .take()
            .unwrap_or_else(|| Arc::new(NoopSubmitGate));
        let physical_groups = config
            .mock_physical_queue_groups
            .unwrap_or([0, 1, 2, 3, 4]);

        let (owners, owner_meta) = QueueOwnerPool::spawn_mock(
            &sync,
            config.mock_auto_retire,
            physical_groups,
            submit_gate,
            Arc::clone(&shared),
            tx.clone(),
            &config.thread_name,
        )?;
        *shared.owner_meta.write() = Some(owner_meta);

        let backend = ActorBackend::Mock(MockActorState {
            sparse: SparseCoordinator::new_pure(config.max_frames, config.mock_sparse_block_align),
            next_values: [1u64; QUEUE_ROLE_COUNT],
            sync,
        });
        Self::spawn_actor_thread(backend, owners, fences, shared, tx, rx, config)
    }

    fn make_shared(
        config: &SchedulerConfig,
        fences: Arc<FenceRegistry>,
        shared_timelines: Option<Arc<TimelinePool>>,
        mock_sync: Option<Arc<MockTimelineSync>>,
    ) -> Arc<SharedState> {
        let credits = config
            .submit_credits
            .clone()
            .unwrap_or_else(|| SubmitCredits::new(config.credit_capacity));
        Arc::new(SharedState {
            lifecycle: AtomicU8::new(LIFECYCLE_RUNNING),
            fault_report: Mutex::new(None),
            fault_detail: Mutex::new(None),
            credits,
            fences,
            timelines: RwLock::new(shared_timelines),
            mock_sync,
            owner_meta: RwLock::new(None),
            owner_backpressure_events: AtomicU64::new(0),
            active_submissions: AtomicU32::new(0),
        })
    }

    fn spawn_actor_thread(
        backend: ActorBackend,
        owners: QueueOwnerPool,
        fences: Arc<FenceRegistry>,
        shared: Arc<SharedState>,
        tx: crossbeam_channel::Sender<SchedulerMsg>,
        rx: Receiver<SchedulerMsg>,
        config: SchedulerConfig,
    ) -> Result<Self, SchedulerError> {
        let actor_shared = Arc::clone(&shared);
        let thread_name = config.thread_name.clone();
        let gate_config = config.gate_config;
        let value_memory = config.value_memory;
        let shutdown_wait_timeout = config.shutdown_wait_timeout;

        let spawn_res = thread::Builder::new().name(thread_name).spawn(move || {
            let mut actor = SchedulerActor {
                owners,
                backend,
                gates: GateEngine::with_fence_registry(gate_config, fences),
                value_memory,
                shared: actor_shared,
                rx,
                shutdown_wait_timeout,
                total_work_submits: 0,
                total_sparse_submits: 0,
                last_known_completed: [0u64; QUEUE_ROLE_COUNT],
                max_waited_by_other_queue: [0u64; QUEUE_ROLE_COUNT],
                max_relayed_ticket: [0u64; QUEUE_ROLE_COUNT],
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
        });

        let join_handle = match spawn_res {
            Ok(jh) => jh,
            Err(e) => {
                // `owners` was moved into the closure and dropped on spawn failure; its Drop
                // impl closes handoff channels and joins all owner threads cleanly.
                shared.mark_shutting_down();
                return Err(SchedulerError::InvalidArgument(format!(
                    "failed to spawn scheduler thread: {e}"
                )));
            }
        };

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

    /// Explicitly shuts down the actor, draining all gates/credits, flushing & joining all
    /// physical queue-owner threads, waiting idle, and joining the L0 actor thread.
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

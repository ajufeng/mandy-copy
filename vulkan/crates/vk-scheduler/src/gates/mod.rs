//! Non-blocking Xbox `WriteValue` / `WaitValue` gate engine, Wait-before-Signal
//! fence table, deferred `CopyPageMappingsBatchX` ordering, watchdog & optional
//! retail value-wait budget release (plan §3.5, §4.1 & v4.1 §1.9).

mod memory;
mod watchdog;

pub use memory::{
    AtomicValueMemory, CanonicalValueKey, FENCE_DEVICE_LOST_VALUE, FenceId, FenceRegistry,
    GateCompareOp, GatePredicate, LogicalQueueId, NullValueMemory, ValueMemory, WriteValueSpec,
    extract_segment_writes,
};
pub use watchdog::{
    DEFAULT_VALUE_WAIT_DEMOTED_BUDGET, DEFAULT_VALUE_WAIT_DEMOTE_THRESHOLD,
    DEFAULT_VALUE_WAIT_IDLE_BUDGET, DEFAULT_VALUE_WAIT_PAUSE_CAP, ValueWaitBudgetConfig,
};

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_cmd_ir::{GpuVa, ValueSize, WriteValueFlags};

use crate::timeline::{ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, WaitSet, queue_role_index};
use watchdog::{
    AddressBudgetState, FenceEval, GateEval, evaluate_fence_wait, evaluate_wait_gate,
};

/// Default title stall watchdog timeout before an unmet gate is force-released (plan §3.5).
pub const DEFAULT_STALL_WATCHDOG_TIMEOUT: Duration = Duration::from_secs(2);
/// Default grace window before releasing a gate blocking a queued Present when all GPU queues are idle.
pub const DEFAULT_PRESENT_BLOCKED_GRACE: Duration = Duration::from_millis(50);
/// Default minimum adaptive poll interval when gates are held.
pub const DEFAULT_POLL_INTERVAL_MIN: Duration = Duration::from_micros(100);
/// Default maximum adaptive poll interval when gates are held.
pub const DEFAULT_POLL_INTERVAL_MAX: Duration = Duration::from_micros(500);

/// Reason why a held gate was released without its predicate observing a matching value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnmetReleaseReason {
    /// Cross-queue dependency cycle detected deterministically (same-queue monotonic
    /// handshakes are never classified as cycles).
    CrossQueueCycle {
        /// Queues participating in the detected cycle.
        involved_queues: SmallVec<[QueueRole; QUEUE_ROLE_COUNT]>,
    },
    /// Present is queued with zero runnable work across all queues and idle GPU.
    PresentBlocked,
    /// Gate exceeded the configured title stall watchdog timeout.
    StallWatchdog {
        /// Elapsed time the gate remained held.
        waited: Duration,
    },
    /// Gate exceeded its optional retail value-wait idle budget (v4.1 §1.9).
    ValueWaitBudget {
        /// Idle budget elapsed while waiting at queue head.
        waited: Duration,
        /// Whether this canonical value address is now demoted after repeated timeouts.
        demoted: bool,
    },
}

/// How a queued gate / operation became ready to dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateResolution {
    /// No gate was attached to the item.
    Ungated,
    /// Predicate was already satisfied on first check (Tier 1).
    SatisfiedImmediately,
    /// Predicate became satisfied by a subsequent CPU write / memory poll.
    SatisfiedByCpuPoll,
    /// Predicate or fence wait was satisfied by an in-flight GPU write/signal (Tier 2 relay).
    SatisfiedByGpuRelay {
        /// Writer/signaler queue ticket attached to the consumer's `WaitSet`.
        writer_ticket: QueueTicket,
    },
    /// Gate was force-released under an unmet release policy.
    ReleasedUnmet(UnmetReleaseReason),
}

/// Configuration for [`GateEngine`]'s polling, stall watchdog, and optional retail
/// value-wait budget policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateConfig {
    /// Watchdog timeout before an unmet gate is force-released (default: 2 s).
    pub stall_timeout: Duration,
    /// Grace duration before releasing a gate blocking a queued Present when all queues are idle.
    pub present_blocked_grace: Duration,
    /// Minimum adaptive poll interval while gates are held.
    pub poll_interval_min: Duration,
    /// Maximum adaptive poll interval while gates are held.
    pub poll_interval_max: Duration,
    /// Whether retiring GPU `WriteValueFlags::Immediate` writes mirror into `ValueMemory`.
    pub mirror_retired_immediate_writes: bool,
    /// Optional retail value-wait idle budget policy (v4.1 §1.9).
    /// When `None` (default), uses the standard fixed [`Self::stall_timeout`] watchdog.
    pub value_wait_budget: Option<ValueWaitBudgetConfig>,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            stall_timeout: DEFAULT_STALL_WATCHDOG_TIMEOUT,
            present_blocked_grace: DEFAULT_PRESENT_BLOCKED_GRACE,
            poll_interval_min: DEFAULT_POLL_INTERVAL_MIN,
            poll_interval_max: DEFAULT_POLL_INTERVAL_MAX,
            mirror_retired_immediate_writes: true,
            value_wait_budget: None,
        }
    }
}

impl GateConfig {
    /// Enables the optional retail value-wait idle budget mode (v4.1 §1.9).
    #[inline]
    pub const fn with_value_wait_budget(mut self, budget: ValueWaitBudgetConfig) -> Self {
        self.value_wait_budget = Some(budget);
        self
    }
}

/// Cumulative telemetry counters for [`GateEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GateStats {
    /// Gates satisfied immediately on arrival (Tier 1).
    pub satisfied_immediately: u64,
    /// Held gates opened later by CPU memory writes.
    pub satisfied_by_cpu_poll: u64,
    /// Gates satisfied via Tier 2 GPU-to-GPU timeline relay (direct or retroactive).
    pub satisfied_by_gpu_relay: u64,
    /// Unmet gates released due to detected cross-queue/self cycles.
    pub cycle_releases: u64,
    /// Unmet gates released because Present was blocked with zero runnable work.
    pub present_blocked_releases: u64,
    /// Unmet gates released by the title stall watchdog.
    pub watchdog_releases: u64,
    /// Unmet `WaitValue` gates released by the optional retail value-wait idle budget.
    pub value_wait_budget_releases: u64,
    /// Number of canonical value addresses demoted after repeated budget timeouts.
    pub budget_demotions: u64,
    /// Number of demoted addresses restored upon a late predicate meet.
    pub budget_restorations: u64,
    /// Total heuristic unmet releases (`cycle + present_blocked + watchdog + value_wait_budget`).
    /// Non-zero values taint correctness/parity verdicts per plan §3.5.
    pub quiescence_heuristic_releases: u64,
}

impl GateStats {
    /// Returns `true` if any unmet gate had to be force-released (tainting strict parity).
    #[inline]
    pub const fn is_tainted(&self) -> bool {
        self.quiescence_heuristic_releases > 0
    }
}

/// Kind of FIFO operation managed per queue inside [`GateEngine`].
pub enum GateOpKind<T> {
    /// Command segment or GPU work item with optional `WaitValue` entry gate and `WriteValue`s.
    Work {
        /// Optional entry `WaitValue` gate.
        gate: Option<GatePredicate>,
        /// `WriteValue`s emitted by this work item.
        writes: SmallVec<[WriteValueSpec; 4]>,
        /// Caller payload.
        payload: T,
    },
    /// Deferred `CopyPageMappingsBatchX` / sparse remap queued behind held work on this queue.
    DeferredPageMapping {
        /// Caller payload.
        payload: T,
    },
    /// D3D12 Wait-before-Signal fence wait.
    FenceWait {
        /// Guest fence ID.
        fence_id: FenceId,
        /// Target fence value (`observed >= value`).
        value: u64,
        /// Caller payload.
        payload: T,
    },
    /// D3D12 fence signal emitted on this queue.
    FenceSignal {
        /// Guest fence ID.
        fence_id: FenceId,
        /// Value to signal.
        value: u64,
        /// Caller payload.
        payload: T,
    },
}

pub(super) struct QueuedGateEntry<T> {
    pub(super) kind: GateOpKind<T>,
    pub(super) held_since: Option<Instant>,
    pub(super) last_sample_at: Option<Instant>,
    /// Accumulated held duration strictly while `gpu_idle == true` (so active PSO compilation
    /// or GPU work on another queue never trips `stall_timeout` or `present_blocked_grace`).
    pub(super) idle_held_elapsed: Duration,
    pub(super) idle_elapsed: Duration,
    pub(super) paused_elapsed: Duration,
}

pub(super) struct QueueLane<T> {
    pub(super) role: QueueRole,
    pub(super) logical_id: LogicalQueueId,
    pub(super) entries: VecDeque<QueuedGateEntry<T>>,
}

/// Ready item popped from a queue's FIFO by [`GateEngine::pump`].
pub struct ReadyGateItem<T> {
    /// Target queue owning this operation.
    pub role: QueueRole,
    /// Operation payload.
    pub payload: T,
    /// Resolution outcome (useful for stats, telemetry, and tests).
    pub resolution: GateResolution,
    /// Deduplicated GPU timeline waits attached via Tier 2 relay (empty unless relayed).
    pub relay_waits: WaitSet,
    /// Any `WriteValue`s produced by this work item (for caller to register once submitted).
    pub writes: SmallVec<[WriteValueSpec; 4]>,
    /// Optional fence signal info when this item is a `FenceSignal`.
    pub fence_signal: Option<(FenceId, u64)>,
    /// `true` if this item was a deferred page mapping (`CopyPageMappingsBatchX`).
    pub is_deferred_page_mapping: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct InFlightWrite {
    pub(super) seq: u64,
    pub(super) va: GpuVa,
    pub(super) ticket: QueueTicket,
    pub(super) value: u64,
    pub(super) size: ValueSize,
    pub(super) flags: WriteValueFlags,
}

#[derive(Default)]
pub(super) struct FenceState {
    pub(super) completed_value: u64,
    pub(super) in_flight_signals: SmallVec<[(u64, QueueTicket); 4]>,
}

/// Single-owner L0 `WriteValue` / `WaitValue` + Fence Wait-before-Signal gate engine.
///
/// Never blocks the calling thread and uses zero internal locks.
pub struct GateEngine<T> {
    pub(super) config: GateConfig,
    /// Per-`(QueueRole, LogicalQueueId)` independent FIFO lanes (`0..QUEUE_ROLE_COUNT` are the
    /// permanent `LogicalQueueId::DEFAULT` lanes for each `QueueRole`).
    pub(super) lanes: Vec<QueueLane<T>>,
    pub(super) in_flight_writes: FxHashMap<CanonicalValueKey, SmallVec<[InFlightWrite; 2]>>,
    pub(super) fences: FxHashMap<FenceId, FenceState>,
    pub(in crate::gates) budget_states: FxHashMap<CanonicalValueKey, AddressBudgetState>,
    fence_registry: Arc<FenceRegistry>,
    next_write_seq: u64,
    pub(super) present_queued: bool,
    pub(super) stats: GateStats,
}

impl<T> GateEngine<T> {
    /// Creates a new [`GateEngine`] with its own fresh [`FenceRegistry`].
    pub fn new(config: GateConfig) -> Self {
        Self::with_fence_registry(config, Arc::new(FenceRegistry::new()))
    }

    /// Creates a new [`GateEngine`] sharing an addressable [`FenceRegistry`] with
    /// [`crate::SchedulerHandle`] for Console Fence Slot 12 value words.
    pub fn with_fence_registry(config: GateConfig, fence_registry: Arc<FenceRegistry>) -> Self {
        let lanes = ALL_QUEUE_ROLES
            .iter()
            .map(|&role| QueueLane {
                role,
                logical_id: LogicalQueueId::DEFAULT,
                entries: VecDeque::new(),
            })
            .collect();
        Self {
            config,
            lanes,
            in_flight_writes: FxHashMap::default(),
            fences: FxHashMap::default(),
            budget_states: FxHashMap::default(),
            fence_registry,
            next_write_seq: 1,
            present_queued: false,
            stats: GateStats::default(),
        }
    }

    /// Returns the shared [`FenceRegistry`] backing Console Fence Slot 12 words.
    #[inline]
    pub fn fence_registry(&self) -> &Arc<FenceRegistry> {
        &self.fence_registry
    }

    /// Returns the configured [`GateConfig`].
    #[inline]
    pub const fn config(&self) -> GateConfig {
        self.config
    }

    /// Returns cumulative [`GateStats`].
    #[inline]
    pub const fn stats(&self) -> GateStats {
        self.stats
    }

    /// Returns `true` if `key` is currently demoted under [`ValueWaitBudgetConfig`].
    #[inline]
    pub fn is_address_demoted(&self, key: CanonicalValueKey) -> bool {
        self.budget_states.get(&key).is_some_and(|s| s.demoted)
    }

    /// Sets whether a `Present` operation is currently waiting for queued GPU work.
    #[inline]
    pub fn set_present_queued(&mut self, queued: bool) {
        self.present_queued = queued;
    }

    /// Returns whether a `Present` is currently marked as queued.
    #[inline]
    pub const fn is_present_queued(&self) -> bool {
        self.present_queued
    }

    /// Enqueues a [`GateOpKind`] at the tail of `role`'s default FIFO lane (strictly non-blocking).
    pub fn enqueue(&mut self, role: QueueRole, kind: GateOpKind<T>) {
        self.enqueue_on_lane(role, LogicalQueueId::DEFAULT, kind);
    }

    /// Enqueues a [`GateOpKind`] at the tail of the independent `(role, logical_id)` FIFO lane.
    pub fn enqueue_on_lane(
        &mut self,
        role: QueueRole,
        logical_id: LogicalQueueId,
        kind: GateOpKind<T>,
    ) {
        let lane_idx = if logical_id == LogicalQueueId::DEFAULT {
            queue_role_index(role)
        } else if let Some(idx) = self
            .lanes
            .iter()
            .position(|l| l.role == role && l.logical_id == logical_id)
        {
            idx
        } else {
            self.lanes.push(QueueLane {
                role,
                logical_id,
                entries: VecDeque::new(),
            });
            self.lanes.len() - 1
        };
        self.lanes[lane_idx].entries.push_back(QueuedGateEntry {
            kind,
            held_since: None,
            last_sample_at: None,
            idle_held_elapsed: Duration::ZERO,
            idle_elapsed: Duration::ZERO,
            paused_elapsed: Duration::ZERO,
        });
    }

    /// Returns the total number of queued items across all active queue lanes.
    pub fn pending_count(&self) -> usize {
        self.lanes.iter().map(|l| l.entries.len()).sum()
    }

    /// Returns the number of queued items across all lanes targeting `role`.
    #[inline]
    pub fn queue_len(&self, role: QueueRole) -> usize {
        self.lanes
            .iter()
            .filter(|l| l.role == role)
            .map(|l| l.entries.len())
            .sum()
    }

    /// Returns `true` if at least one active lane currently has a held gate at its head.
    pub fn has_held_gates(&self) -> bool {
        self.lanes
            .iter()
            .any(|l| l.entries.front().is_some_and(|e| e.held_since.is_some()))
    }

    /// Returns total queued entries across all active lanes.
    pub fn total_held_entries(&self) -> usize {
        self.lanes.iter().map(|l| l.entries.len()).sum()
    }

    /// Formats concise per-lane diagnostics for any currently held gates (for debug tracing).
    pub fn held_lane_diagnostics(&self, now: Instant, memory: &dyn ValueMemory) -> Vec<String> {
        let mut out = Vec::new();
        for lane in &self.lanes {
            let Some(head) = lane.entries.front() else {
                continue;
            };
            let wall_ms = head
                .held_since
                .map_or(0, |t| now.saturating_duration_since(t).as_millis());
            let idle_ms = head.idle_held_elapsed.as_millis();
            match &head.kind {
                GateOpKind::Work { gate: Some(p), .. } => {
                    let cur = memory.read_value(p.va, p.size);
                    let key = memory.canonical_key(p.va);
                    let writers = self.in_flight_writes.get(&key).map_or(0, |v| v.len());
                    out.push(format!(
                        "{:?}#{} len={} WaitValue(va={:#x} op={:?} target={} cur={:?} writers={} wall={}ms idle={}ms)",
                        lane.role,
                        lane.logical_id.0,
                        lane.entries.len(),
                        p.va.0,
                        p.op,
                        p.value,
                        cur,
                        writers,
                        wall_ms,
                        idle_ms,
                    ));
                }
                GateOpKind::FenceWait { fence_id, value, .. } => {
                    let cur = self.fences.get(fence_id).map_or(0, |f| f.completed_value);
                    out.push(format!(
                        "{:?}#{} len={} FenceWait(id={:?} target={} cur={} wall={}ms idle={}ms)",
                        lane.role,
                        lane.logical_id.0,
                        lane.entries.len(),
                        fence_id,
                        value,
                        cur,
                        wall_ms,
                        idle_ms,
                    ));
                }
                _ => {
                    out.push(format!(
                        "{:?}#{} len={} Other(wall={}ms idle={}ms)",
                        lane.role,
                        lane.logical_id.0,
                        lane.entries.len(),
                        wall_ms,
                        idle_ms,
                    ));
                }
            }
        }
        out
    }

    /// Records that GPU work submitted on `ticket` will execute `writes`.
    ///
    /// Immediately enables Tier 2 GPU-to-GPU relay (including retroactive promotion of
    /// already-parked `WaitValue` gates on other queues).
    pub fn on_gpu_writes_submitted(
        &mut self,
        ticket: QueueTicket,
        writes: &[WriteValueSpec],
        memory: &dyn ValueMemory,
    ) {
        for &w in writes {
            let key = memory.canonical_key(w.va);
            let seq = self.next_write_seq;
            self.next_write_seq = self.next_write_seq.wrapping_add(1);
            self.in_flight_writes
                .entry(key)
                .or_default()
                .push(InFlightWrite {
                    seq,
                    va: w.va,
                    ticket,
                    value: w.value,
                    size: w.size,
                    flags: w.flags,
                });
        }
    }

    /// Removes any speculatively registered `in_flight_writes` belonging to a failed `ticket`
    /// whose owner-thread `vkQueueSubmit2` returned an error.
    pub fn rollback_failed_ticket_writes(&mut self, ticket: QueueTicket) {
        self.in_flight_writes.retain(|_, list| {
            list.retain(|w| w.ticket != ticket);
            !list.is_empty()
        });
    }

    /// Records a CPU-side D3D12 fence signal (`ID3D12Fence::Signal`).
    ///
    /// Supports D3D12 virtual rewind: sets `completed_value` directly to `value` (no `.max()`
    /// clamp), clears superseded pre-rewind in-flight GPU signals, and updates the stable
    /// addressable Fence Slot 12 `AtomicU64` word.
    pub fn on_fence_cpu_signal(&mut self, fence_id: FenceId, value: u64) {
        let entry = self.fences.entry(fence_id).or_default();
        entry.completed_value = value;
        entry.in_flight_signals.clear();
        self.fence_registry.store(fence_id, value);
    }

    /// Registers a fence's initial value inside both `GateEngine` and [`FenceRegistry`].
    pub fn register_fence(&mut self, fence_id: FenceId, initial_value: u64) {
        let entry = self.fences.entry(fence_id).or_insert_with(|| FenceState {
            completed_value: initial_value,
            in_flight_signals: SmallVec::new(),
        });
        let _ = self
            .fence_registry
            .register(fence_id, entry.completed_value);
    }

    /// Records that `ticket` was submitted to signal `fence_id` to `value` on the GPU.
    ///
    /// Call ONLY after `vkQueueSubmit2` returns `VK_SUCCESS` (plan §3.5 #2).
    pub fn on_fence_gpu_signal_submitted(
        &mut self,
        fence_id: FenceId,
        value: u64,
        ticket: QueueTicket,
    ) {
        let entry = self.fences.entry(fence_id).or_default();
        let _ = self.fence_registry.word(fence_id);
        entry.in_flight_signals.push((value, ticket));
    }

    /// Returns the current completed value for `fence_id` (`u64::MAX` if poisoned).
    pub fn fence_completed_value(&self, fence_id: FenceId) -> u64 {
        if self.fence_registry.is_poisoned() {
            return FENCE_DEVICE_LOST_VALUE;
        }
        self.fences
            .get(&fence_id)
            .map(|f| f.completed_value)
            .unwrap_or_else(|| self.fence_registry.load(fence_id))
    }

    /// Notifies the gate engine that all GPU work on `role` up to `completed_val` has retired.
    ///
    /// Mirrors retired `WriteValueFlags::Immediate` writes into `memory` (if enabled),
    /// promotes retired GPU fence signals to `completed_value`, updates Console Fence
    /// Slot 12 `AtomicU64` words, and checks for late budget meets.
    pub fn on_queue_completed(
        &mut self,
        role: QueueRole,
        completed_val: u64,
        memory: &dyn ValueMemory,
    ) {
        if completed_val == 0 {
            return;
        }
        let mirror = self.config.mirror_retired_immediate_writes;
        self.in_flight_writes.retain(|_, list| {
            let mut idx = 0;
            while idx < list.len() {
                let w = list[idx];
                if w.ticket.role == role && w.ticket.value <= completed_val {
                    if mirror && w.flags == WriteValueFlags::Immediate {
                        let _ = memory.write_value(w.va, w.value, w.size);
                    }
                    list.remove(idx);
                } else {
                    idx += 1;
                }
            }
            !list.is_empty()
        });

        for (&fence_id, fence) in &mut self.fences {
            let mut updated = false;
            let mut next_completed = fence.completed_value;
            fence.in_flight_signals.retain(|sig| {
                let (val, ticket) = *sig;
                if ticket.role == role && ticket.value <= completed_val {
                    next_completed = next_completed.max(val);
                    updated = true;
                    false
                } else {
                    true
                }
            });
            if updated {
                fence.completed_value = next_completed;
                self.fence_registry.store(fence_id, next_completed);
            }
        }

        self.check_budget_late_meets(memory);
    }

    /// Pumps all currently runnable operations across all 5 queues without blocking.
    ///
    /// If zero operations are runnable and at least one gate is held, evaluates the unmet
    /// release conditions via `Self::try_release_unmet`.
    pub fn pump(
        &mut self,
        now: Instant,
        memory: &dyn ValueMemory,
        gpu_idle: bool,
    ) -> Vec<ReadyGateItem<T>> {
        self.check_budget_late_meets(memory);
        let budget_cfg = self.config.value_wait_budget;
        let mut ready = Vec::new();

        for lane_idx in 0..self.lanes.len() {
            let role = self.lanes[lane_idx].role;
            while let Some(front) = self.lanes[lane_idx].entries.front_mut() {
                let mut satisfied_wait_key: Option<CanonicalValueKey> = None;
                let decision = match &front.kind {
                    GateOpKind::DeferredPageMapping { .. }
                    | GateOpKind::FenceSignal { .. }
                    | GateOpKind::Work { gate: None, .. } => FrontDecision::ReadyUngated,
                    GateOpKind::FenceWait {
                        fence_id, value, ..
                    } => match evaluate_fence_wait(&self.fences, *fence_id, *value) {
                        FenceEval::Satisfied => {
                            FrontDecision::ReadyMemory(front.held_since.is_some())
                        }
                        FenceEval::Relay(t) => FrontDecision::ReadyRelay(t),
                        FenceEval::Pending => {
                            advance_held_timers(front, now, gpu_idle, budget_cfg);
                            FrontDecision::Blocked
                        }
                    },
                    GateOpKind::Work {
                        gate: Some(predicate),
                        ..
                    } => match evaluate_wait_gate(*predicate, &self.in_flight_writes, memory) {
                        GateEval::SatisfiedMemory => {
                            satisfied_wait_key = Some(memory.canonical_key(predicate.va));
                            FrontDecision::ReadyMemory(front.held_since.is_some())
                        }
                        GateEval::Relay(t) => {
                            satisfied_wait_key = Some(memory.canonical_key(predicate.va));
                            FrontDecision::ReadyRelay(t)
                        }
                        GateEval::Pending => {
                            advance_held_timers(front, now, gpu_idle, budget_cfg);
                            FrontDecision::Blocked
                        }
                    },
                };

                let (resolution, relay_waits) = match decision {
                    FrontDecision::Blocked => break,
                    FrontDecision::ReadyUngated => (GateResolution::Ungated, WaitSet::new()),
                    FrontDecision::ReadyMemory(was_held) => {
                        let res = if was_held {
                            self.stats.satisfied_by_cpu_poll += 1;
                            GateResolution::SatisfiedByCpuPoll
                        } else {
                            self.stats.satisfied_immediately += 1;
                            GateResolution::SatisfiedImmediately
                        };
                        (res, WaitSet::new())
                    }
                    FrontDecision::ReadyRelay(ticket) => {
                        self.stats.satisfied_by_gpu_relay += 1;
                        let mut waits = WaitSet::new();
                        if ticket.role != role {
                            waits.add_all_commands(ticket);
                        }
                        (
                            GateResolution::SatisfiedByGpuRelay {
                                writer_ticket: ticket,
                            },
                            waits,
                        )
                    }
                };

                if let Some(key) = satisfied_wait_key {
                    self.note_budget_satisfied(key);
                }

                let entry = self.lanes[lane_idx].entries.pop_front().expect("checked front");
                ready.push(entry_into_ready(role, entry.kind, resolution, relay_waits));
            }
        }

        if ready.is_empty()
            && let Some(released) = self.try_release_unmet(now, memory, gpu_idle)
        {
            ready.push(released);
        }
        // Prune drained dynamic logical lanes (`idx >= QUEUE_ROLE_COUNT`) to keep lane count bounded.
        if self.lanes.len() > QUEUE_ROLE_COUNT {
            let mut idx = QUEUE_ROLE_COUNT;
            while idx < self.lanes.len() {
                if self.lanes[idx].entries.is_empty() {
                    self.lanes.swap_remove(idx);
                } else {
                    idx += 1;
                }
            }
        }
        ready
    }

    /// Drains all remaining queued/held payloads across all lanes (shutdown / DeviceLost).
    pub fn drain_all(&mut self) -> Vec<(QueueRole, T)> {
        let mut out = Vec::new();
        for lane in &mut self.lanes {
            let role = lane.role;
            while let Some(entry) = lane.entries.pop_front() {
                let payload = match entry.kind {
                    GateOpKind::Work { payload, .. }
                    | GateOpKind::DeferredPageMapping { payload }
                    | GateOpKind::FenceWait { payload, .. }
                    | GateOpKind::FenceSignal { payload, .. } => payload,
                };
                out.push((role, payload));
            }
        }
        self.lanes.truncate(QUEUE_ROLE_COUNT);
        self.in_flight_writes.clear();
        self.present_queued = false;
        out
    }
}

fn advance_held_timers<T>(
    front: &mut QueuedGateEntry<T>,
    now: Instant,
    gpu_idle: bool,
    budget_cfg: Option<ValueWaitBudgetConfig>,
) {
    if front.held_since.is_none() {
        front.held_since = Some(now);
        front.last_sample_at = Some(now);
        return;
    }
    let dt = now.saturating_duration_since(front.last_sample_at.unwrap_or(now));
    front.last_sample_at = Some(now);
    if gpu_idle {
        front.idle_held_elapsed = front.idle_held_elapsed.saturating_add(dt);
    }
    if let Some(cfg) = budget_cfg {
        if gpu_idle {
            front.idle_elapsed = front.idle_elapsed.saturating_add(dt);
        } else {
            let rem_pause = cfg.max_pause_duration.saturating_sub(front.paused_elapsed);
            let paused_dt = dt.min(rem_pause);
            let overflow_dt = dt.saturating_sub(paused_dt);
            front.paused_elapsed = front.paused_elapsed.saturating_add(paused_dt);
            front.idle_elapsed = front.idle_elapsed.saturating_add(overflow_dt);
        }
    }
}

enum FrontDecision {
    Blocked,
    ReadyUngated,
    ReadyMemory(bool),
    ReadyRelay(QueueTicket),
}

fn entry_into_ready<T>(
    role: QueueRole,
    kind: GateOpKind<T>,
    resolution: GateResolution,
    relay_waits: WaitSet,
) -> ReadyGateItem<T> {
    match kind {
        GateOpKind::Work {
            writes, payload, ..
        } => ReadyGateItem {
            role,
            payload,
            resolution,
            relay_waits,
            writes,
            fence_signal: None,
            is_deferred_page_mapping: false,
        },
        GateOpKind::DeferredPageMapping { payload } => ReadyGateItem {
            role,
            payload,
            resolution,
            relay_waits,
            writes: SmallVec::new(),
            fence_signal: None,
            is_deferred_page_mapping: true,
        },
        GateOpKind::FenceWait { payload, .. } => ReadyGateItem {
            role,
            payload,
            resolution,
            relay_waits,
            writes: SmallVec::new(),
            fence_signal: None,
            is_deferred_page_mapping: false,
        },
        GateOpKind::FenceSignal {
            fence_id,
            value,
            payload,
        } => ReadyGateItem {
            role,
            payload,
            resolution,
            relay_waits,
            writes: SmallVec::new(),
            fence_signal: Some((fence_id, value)),
            is_deferred_page_mapping: false,
        },
    }
}

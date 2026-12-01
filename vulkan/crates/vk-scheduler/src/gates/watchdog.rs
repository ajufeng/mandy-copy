//! Deterministic cross-queue cycle detection, Present-blocked quiescence heuristic,
//! title stall watchdog, and optional retail value-wait idle budget policy
//! for [`super::GateEngine`] (plan §3.5 & v4.1 §1.9).

use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_cmd_ir::{ValueSize, WriteValueFlags};

use crate::timeline::{QUEUE_ROLE_COUNT, QueueTicket, WaitSet};

use super::memory::{CanonicalValueKey, FenceId, GateCompareOp, GatePredicate, ValueMemory};
use super::{
    FenceState, GateEngine, GateOpKind, GateResolution, InFlightWrite, ReadyGateItem,
    UnmetReleaseReason,
};

/// Default idle budget for optional retail value-wait budget mode (v4.1 §1.9: 200 ms).
pub const DEFAULT_VALUE_WAIT_IDLE_BUDGET: Duration = Duration::from_millis(200);
/// Default maximum cumulative pause time while `!gpu_idle` before elapsed time counts
/// against `idle_budget` anyway.
pub const DEFAULT_VALUE_WAIT_PAUSE_CAP: Duration = Duration::from_secs(2);
/// Default consecutive budget timeouts on one canonical value address before demotion.
pub const DEFAULT_VALUE_WAIT_DEMOTE_THRESHOLD: u32 = 3;
/// Default idle budget for a demoted address (immediate release once idle).
pub const DEFAULT_VALUE_WAIT_DEMOTED_BUDGET: Duration = Duration::ZERO;

/// Optional retail `WaitValue` idle-budget policy (v4.1 §1.9).
///
/// Tracks per-canonical-address idle time from when earlier gates opened (`held_since`),
/// pauses the idle budget while GPU work is active (up to [`Self::max_pause_duration`]),
/// demotes repeatedly timing-out addresses to [`Self::demoted_budget`], and restores full
/// [`Self::idle_budget`] when a late meet occurs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueWaitBudgetConfig {
    /// Idle budget accrued while `gpu_idle == true` after earlier gates on the queue opened.
    pub idle_budget: Duration,
    /// Maximum cumulative pause while `!gpu_idle`; once exhausted, elapsed time counts
    /// against `idle_budget` so unrelated GPU trickle cannot starve a dead wait forever.
    pub max_pause_duration: Duration,
    /// Number of consecutive budget timeouts on one canonical address before demotion
    /// (`0` disables demotion).
    pub demote_after_timeouts: u32,
    /// Idle budget applied to a demoted address (default: `Duration::ZERO`).
    pub demoted_budget: Duration,
    /// Whether a late predicate meet (memory later matches a timed-out predicate, or a
    /// subsequent wait on that address succeeds legitimately) restores full `idle_budget`.
    pub restore_on_late_meet: bool,
}

impl Default for ValueWaitBudgetConfig {
    fn default() -> Self {
        Self {
            idle_budget: DEFAULT_VALUE_WAIT_IDLE_BUDGET,
            max_pause_duration: DEFAULT_VALUE_WAIT_PAUSE_CAP,
            demote_after_timeouts: DEFAULT_VALUE_WAIT_DEMOTE_THRESHOLD,
            demoted_budget: DEFAULT_VALUE_WAIT_DEMOTED_BUDGET,
            restore_on_late_meet: true,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AddressBudgetState {
    pub(super) consecutive_timeouts: u32,
    pub(super) demoted: bool,
    pub(super) last_timed_out_predicate: Option<GatePredicate>,
}

impl<T> GateEngine<T> {
    /// Checks whether any previously timed-out or demoted canonical address has now received
    /// a late value matching its last timed-out predicate, restoring full budget if enabled
    /// and pruning the cleared entry from `budget_states`.
    pub(super) fn check_budget_late_meets(&mut self, memory: &dyn ValueMemory) {
        let Some(cfg) = self.config.value_wait_budget else {
            return;
        };
        if !cfg.restore_on_late_meet || self.budget_states.is_empty() {
            return;
        }
        let mut restorations = 0u64;
        self.budget_states.retain(|_, state| {
            if let Some(pred) = state.last_timed_out_predicate
                && let Some(observed) = memory.read_value(pred.va, pred.size)
                && pred.is_satisfied_by(observed)
            {
                if state.demoted {
                    restorations += 1;
                }
                return false;
            }
            true
        });
        self.stats.budget_restorations += restorations;
    }

    /// Resets and prunes timeout/demotion state when a `WaitValue` gate on `key` succeeds
    /// legitimately.
    pub(super) fn note_budget_satisfied(&mut self, key: CanonicalValueKey) {
        let Some(cfg) = self.config.value_wait_budget else {
            return;
        };
        if !cfg.restore_on_late_meet {
            return;
        }
        if let Some(state) = self.budget_states.remove(&key)
            && state.demoted
        {
            self.stats.budget_restorations += 1;
        }
    }

    /// Evaluates unmet release conditions in strict priority order:
    /// (a) cross-queue dependency cycle detected deterministically (with zero active in-flight
    ///     GPU producers for any node in the cycle),
    /// (b) Present queued with zero runnable work across all queues and `gpu_idle == true`,
    /// (c) optional retail [`ValueWaitBudgetConfig`] expiry for held `WaitValue` gates, OR
    ///     standard title stall watchdog timeout exceeded while `gpu_idle == true`.
    pub(super) fn try_release_unmet(
        &mut self,
        _now: Instant,
        memory: &dyn ValueMemory,
        gpu_idle: bool,
    ) -> Option<ReadyGateItem<T>> {
        // (a) Deterministic cross-queue dependency cycle detection.
        if let Some((victim_lane, victim_role, involved_queues)) = self.detect_cycle(memory) {
            tracing::warn!(
                ?victim_role,
                ?involved_queues,
                "vk-scheduler: breaking detected cross-queue WaitValue/Fence dependency cycle (quiescence heuristic)"
            );
            self.stats.cycle_releases += 1;
            self.stats.quiescence_heuristic_releases += 1;
            return Some(self.pop_unmet(
                victim_lane,
                UnmetReleaseReason::CrossQueueCycle { involved_queues },
            ));
        }

        // (b) Present queued with zero runnable work across all queues and all GPU queues idle.
        if self.present_queued
            && gpu_idle
            && let Some((victim_lane, victim_role, waited)) = self.oldest_held_gate(false)
            && waited >= self.config.present_blocked_grace
        {
            let gate_info = self.lanes[victim_lane]
                .entries
                .front()
                .and_then(|e| match &e.kind {
                    GateOpKind::Work { gate, .. } => *gate,
                    _ => None,
                });
            let cur_val = gate_info.and_then(|g| memory.read_value(g.va, g.size));
            tracing::warn!(
                ?victim_role,
                waited_ms = waited.as_millis() as u64,
                ?gate_info,
                ?cur_val,
                "vk-scheduler: releasing held gate blocking queued Present (quiescence heuristic)"
            );
            self.stats.present_blocked_releases += 1;
            self.stats.quiescence_heuristic_releases += 1;
            return Some(self.pop_unmet(victim_lane, UnmetReleaseReason::PresentBlocked));
        }

        // (c) Optional retail value-wait idle budget mode for held `WaitValue` gates.
        if let Some(budget_cfg) = self.config.value_wait_budget
            && let Some((victim_lane, victim_role, key, pred, waited)) =
                self.find_expired_value_wait_budget(budget_cfg, memory, gpu_idle)
        {
            let entry = self.budget_states.entry(key).or_default();
            entry.consecutive_timeouts = entry.consecutive_timeouts.saturating_add(1);
            entry.last_timed_out_predicate = Some(pred);
            if !entry.demoted
                && budget_cfg.demote_after_timeouts > 0
                && entry.consecutive_timeouts >= budget_cfg.demote_after_timeouts
            {
                entry.demoted = true;
                self.stats.budget_demotions += 1;
            }
            let is_demoted = entry.demoted;
            tracing::warn!(
                ?victim_role,
                va = format_args!("0x{:016x}", pred.va.0),
                waited_ms = waited.as_millis() as u64,
                demoted = is_demoted,
                "vk-scheduler: releasing unmet WaitValue gate after value-wait idle budget expiry"
            );
            self.stats.value_wait_budget_releases += 1;
            self.stats.quiescence_heuristic_releases += 1;
            return Some(self.pop_unmet(
                victim_lane,
                UnmetReleaseReason::ValueWaitBudget {
                    waited,
                    demoted: is_demoted,
                },
            ));
        }

        // (c') Standard title stall watchdog timeout — gated on `gpu_idle` so long-running
        // in-flight GPU passes, PSO compilations, or GpuTimestamp writes are never prematurely
        // released (plan §3.5).
        if gpu_idle
            && let Some((victim_lane, victim_role, waited)) =
                self.oldest_held_gate(self.config.value_wait_budget.is_some())
            && waited >= self.config.stall_timeout
        {
            tracing::warn!(
                ?victim_role,
                waited_ms = waited.as_millis() as u64,
                "vk-scheduler: releasing unmet held gate after stall watchdog timeout (quiescence heuristic)"
            );
            self.stats.watchdog_releases += 1;
            self.stats.quiescence_heuristic_releases += 1;
            return Some(self.pop_unmet(
                victim_lane,
                UnmetReleaseReason::StallWatchdog { waited },
            ));
        }

        None
    }

    fn find_expired_value_wait_budget(
        &self,
        cfg: ValueWaitBudgetConfig,
        memory: &dyn ValueMemory,
        gpu_idle: bool,
    ) -> Option<(usize, QueueRole, CanonicalValueKey, GatePredicate, Duration)> {
        let mut best: Option<(usize, QueueRole, Instant, CanonicalValueKey, GatePredicate, Duration)> =
            None;
        for (lane_idx, lane) in self.lanes.iter().enumerate() {
            let Some(front) = lane.entries.front() else {
                continue;
            };
            let Some(since) = front.held_since else {
                continue;
            };
            let GateOpKind::Work {
                gate: Some(pred), ..
            } = front.kind
            else {
                continue;
            };
            let pause_cap_hit = front.paused_elapsed >= cfg.max_pause_duration;
            if !gpu_idle && !pause_cap_hit {
                continue;
            }
            let key = memory.canonical_key(pred.va);
            let demoted = self.is_address_demoted(key);
            let effective_budget = if demoted {
                cfg.demoted_budget
            } else {
                cfg.idle_budget
            };
            if front.idle_elapsed < effective_budget {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, _, best_since, ..)) => since < best_since,
            };
            if replace {
                best = Some((lane_idx, lane.role, since, key, pred, front.idle_elapsed));
            }
        }
        best.map(|(lane_idx, role, _, key, pred, waited)| (lane_idx, role, key, pred, waited))
    }

    fn oldest_held_gate(&self, skip_budget_wait_values: bool) -> Option<(usize, QueueRole, Duration)> {
        let mut best: Option<(usize, QueueRole, Instant, Duration)> = None;
        for (lane_idx, lane) in self.lanes.iter().enumerate() {
            if let Some(front) = lane.entries.front()
                && let Some(since) = front.held_since
            {
                if skip_budget_wait_values
                    && matches!(front.kind, GateOpKind::Work { gate: Some(_), .. })
                {
                    continue;
                }
                let replace = match best {
                    None => true,
                    Some((_, _, best_since, _)) => since < best_since,
                };
                if replace {
                    best = Some((lane_idx, lane.role, since, front.idle_held_elapsed));
                }
            }
        }
        best.map(|(lane_idx, role, _, waited)| (lane_idx, role, waited))
    }

    fn pop_unmet(&mut self, lane_idx: usize, reason: UnmetReleaseReason) -> ReadyGateItem<T> {
        let role = self.lanes[lane_idx].role;
        let entry = self.lanes[lane_idx]
            .entries
            .pop_front()
            .expect("victim lane must be non-empty");
        match entry.kind {
            GateOpKind::Work {
                writes, payload, ..
            } => ReadyGateItem {
                role,
                payload,
                resolution: GateResolution::ReleasedUnmet(reason),
                relay_waits: WaitSet::new(),
                writes,
                fence_signal: None,
                is_deferred_page_mapping: false,
            },
            GateOpKind::FenceWait { payload, .. } => ReadyGateItem {
                role,
                payload,
                resolution: GateResolution::ReleasedUnmet(reason),
                relay_waits: WaitSet::new(),
                writes: SmallVec::new(),
                fence_signal: None,
                is_deferred_page_mapping: false,
            },
            GateOpKind::DeferredPageMapping { payload } => ReadyGateItem {
                role,
                payload,
                resolution: GateResolution::ReleasedUnmet(reason),
                relay_waits: WaitSet::new(),
                writes: SmallVec::new(),
                fence_signal: None,
                is_deferred_page_mapping: true,
            },
            GateOpKind::FenceSignal {
                fence_id,
                value,
                payload,
            } => ReadyGateItem {
                role,
                payload,
                resolution: GateResolution::ReleasedUnmet(reason),
                relay_waits: WaitSet::new(),
                writes: SmallVec::new(),
                fence_signal: Some((fence_id, value)),
                is_deferred_page_mapping: false,
            },
        }
    }

    /// Detects a directed cross-lane dependency cycle among currently held logical queue lanes.
    ///
    /// Same-lane edges are intentionally excluded so monotonic CPU->GPU->CPU handshakes
    /// are never misclassified as cycles. Furthermore, any lane whose wait target currently
    /// has an active in-flight GPU producer (`in_flight_writes` or `in_flight_signals`) is
    /// excluded so in-flight GPU work can finish legitimately before declaring deadlock.
    fn detect_cycle(
        &self,
        memory: &dyn ValueMemory,
    ) -> Option<(usize, QueueRole, SmallVec<[QueueRole; QUEUE_ROLE_COUNT]>)> {
        let n = self.lanes.len();
        let mut adj: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];

        for waiter in 0..n {
            let Some(front) = self.lanes[waiter].entries.front() else {
                continue;
            };
            if front.held_since.is_none() {
                continue;
            }
            match &front.kind {
                GateOpKind::Work {
                    gate: Some(pred), ..
                } => {
                    let wait_key = memory.canonical_key(pred.va);
                    // Do not declare a cycle while an in-flight GPU write to `wait_key` is still running.
                    if self.in_flight_writes.contains_key(&wait_key) {
                        continue;
                    }
                    for (producer, prod_lane) in self.lanes.iter().enumerate() {
                        // Only track cross-lane edges so a monotonic CPU->GPU->CPU handshake
                        // (`WaitValue(X >= 1)` followed by `WriteValue(X = 2)` on the same lane)
                        // is never misclassified as a cycle.
                        if producer == waiter {
                            continue;
                        }
                        let produces = prod_lane.entries.iter().any(|entry| {
                            let GateOpKind::Work { writes, .. } = &entry.kind else {
                                return false;
                            };
                            writes.iter().any(|w| {
                                if memory.canonical_key(w.va) != wait_key {
                                    return false;
                                }
                                if pred.size == ValueSize::U64
                                    && w.size == ValueSize::U32
                                    && (pred.mask >> 32) != 0
                                {
                                    return false;
                                }
                                match w.flags {
                                    WriteValueFlags::Immediate => pred.is_satisfied_by(w.value),
                                    WriteValueFlags::GpuTimestamp
                                    | WriteValueFlags::QpcTimestamp => true,
                                }
                            })
                        });
                        if produces {
                            adj[waiter].push(producer);
                        }
                    }
                }
                GateOpKind::FenceWait {
                    fence_id, value, ..
                } => {
                    // Do not declare a cycle while an in-flight GPU fence signal can satisfy it.
                    if self.fences.get(fence_id).is_some_and(|f| {
                        f.in_flight_signals
                            .iter()
                            .any(|&(sig_val, _)| sig_val >= *value)
                    }) {
                        continue;
                    }
                    for (producer, prod_lane) in self.lanes.iter().enumerate() {
                        if producer == waiter {
                            continue;
                        }
                        let produces = prod_lane.entries.iter().any(|entry| {
                            matches!(
                                entry.kind,
                                GateOpKind::FenceSignal {
                                    fence_id: sig_id,
                                    value: sig_val,
                                    ..
                                } if sig_id == *fence_id && sig_val >= *value
                            )
                        });
                        if produces {
                            adj[waiter].push(producer);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut color = vec![0u8; n];
        let mut stack: Vec<usize> = Vec::with_capacity(n);

        fn dfs(
            u: usize,
            adj: &[SmallVec<[usize; 4]>],
            color: &mut [u8],
            stack: &mut Vec<usize>,
        ) -> Option<Vec<usize>> {
            color[u] = 1;
            stack.push(u);
            for &v in &adj[u] {
                if color[v] == 1 {
                    let pos = stack.iter().position(|&x| x == v).expect("in stack");
                    return Some(stack[pos..].to_vec());
                }
                if color[v] == 0
                    && let Some(cycle) = dfs(v, adj, color, stack)
                {
                    return Some(cycle);
                }
            }
            stack.pop();
            color[u] = 2;
            None
        }

        let mut found_cycle: Option<Vec<usize>> = None;
        for start in 0..n {
            if color[start] == 0
                && !adj[start].is_empty()
                && let Some(cycle) = dfs(start, &adj, &mut color, &mut stack)
            {
                found_cycle = Some(cycle);
                break;
            }
        }

        let cycle_indices = found_cycle?;
        let mut involved: SmallVec<[QueueRole; QUEUE_ROLE_COUNT]> = SmallVec::new();
        let mut victim_idx = cycle_indices[0];
        let mut victim_since = self.lanes[victim_idx]
            .entries
            .front()
            .and_then(|e| e.held_since);

        for &idx in &cycle_indices {
            let role = self.lanes[idx].role;
            if !involved.contains(&role) {
                involved.push(role);
            }
            let since = self.lanes[idx].entries.front().and_then(|e| e.held_since);
            let better = match (since, victim_since) {
                (Some(s), Some(vs)) => s < vs || (s == vs && idx < victim_idx),
                (Some(_), None) => true,
                _ => false,
            };
            if better {
                victim_idx = idx;
                victim_since = since;
            }
        }

        Some((victim_idx, self.lanes[victim_idx].role, involved))
    }
}

pub(super) enum GateEval {
    SatisfiedMemory,
    Relay(QueueTicket),
    Pending,
}

pub(super) fn evaluate_wait_gate(
    pred: GatePredicate,
    in_flight_writes: &FxHashMap<CanonicalValueKey, SmallVec<[InFlightWrite; 2]>>,
    memory: &dyn ValueMemory,
) -> GateEval {
    if pred.op == GateCompareOp::Always {
        return GateEval::SatisfiedMemory;
    }
    if pred.op == GateCompareOp::Never {
        return GateEval::Pending;
    }

    let key = memory.canonical_key(pred.va);

    if let Some(writes) = in_flight_writes.get(&key)
        && !writes.is_empty()
    {
        let first_role = writes[0].ticket.role;
        if writes.iter().any(|w| w.ticket.role != first_role) {
            return GateEval::Pending;
        }
        if let Some(latest) = writes.iter().max_by_key(|w| w.seq) {
            if pred.size == ValueSize::U64
                && latest.size == ValueSize::U32
                && (pred.mask >> 32) != 0
            {
                return GateEval::Pending;
            }
            return match latest.flags {
                WriteValueFlags::Immediate => {
                    if pred.is_satisfied_by(latest.value) {
                        GateEval::Relay(latest.ticket)
                    } else {
                        GateEval::Pending
                    }
                }
                WriteValueFlags::GpuTimestamp | WriteValueFlags::QpcTimestamp => GateEval::Pending,
            };
        }
    }

    if let Some(observed) = memory.read_value(pred.va, pred.size)
        && pred.is_satisfied_by(observed)
    {
        return GateEval::SatisfiedMemory;
    }

    GateEval::Pending
}

pub(super) enum FenceEval {
    Satisfied,
    Relay(QueueTicket),
    Pending,
}

pub(super) fn evaluate_fence_wait(
    fences: &FxHashMap<FenceId, FenceState>,
    fence_id: FenceId,
    target_value: u64,
) -> FenceEval {
    if target_value == 0 {
        return FenceEval::Satisfied;
    }
    let Some(state) = fences.get(&fence_id) else {
        return FenceEval::Pending;
    };
    if state.completed_value >= target_value {
        return FenceEval::Satisfied;
    }
    if let Some(&(_, ticket)) = state
        .in_flight_signals
        .iter()
        .find(|&&(sig_val, _)| sig_val >= target_value)
    {
        return FenceEval::Relay(ticket);
    }
    FenceEval::Pending
}

#[cfg(test)]
#[path = "watchdog_tests.rs"]
mod tests;

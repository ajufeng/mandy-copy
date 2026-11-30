//! Deterministic cross-queue cycle detection, Present-blocked quiescence heuristic,
//! title stall watchdog, and optional retail value-wait idle budget policy
//! for [`super::GateEngine`] (plan §3.5 & v4.1 §1.9).

use std::time::{Duration, Instant};

use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_cmd_ir::{ValueSize, WriteValueFlags};

use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, WaitSet, queue_role_from_index, queue_role_index,
};

use super::memory::{CanonicalValueKey, GatePredicate, ValueMemory};
use super::{GateEngine, GateOpKind, GateResolution, ReadyGateItem, UnmetReleaseReason};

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
        now: Instant,
        memory: &dyn ValueMemory,
        gpu_idle: bool,
    ) -> Option<ReadyGateItem<T>> {
        // (a) Deterministic cross-queue dependency cycle detection.
        if let Some((victim_role, involved_queues)) = self.detect_cycle(memory) {
            tracing::warn!(
                ?victim_role,
                ?involved_queues,
                "vk-scheduler: breaking detected cross-queue WaitValue/Fence dependency cycle (quiescence heuristic)"
            );
            self.stats.cycle_releases += 1;
            self.stats.quiescence_heuristic_releases += 1;
            return Some(self.pop_unmet(
                victim_role,
                UnmetReleaseReason::CrossQueueCycle { involved_queues },
            ));
        }

        // (b) Present queued with zero runnable work across all queues and all GPU queues idle.
        if self.present_queued
            && gpu_idle
            && let Some((victim_role, waited)) = self.oldest_held_gate(now, false)
            && waited >= self.config.present_blocked_grace
        {
            let gate_info = self.queues[queue_role_index(victim_role)]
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
            return Some(self.pop_unmet(victim_role, UnmetReleaseReason::PresentBlocked));
        }

        // (c) Optional retail value-wait idle budget mode for held `WaitValue` gates.
        if let Some(budget_cfg) = self.config.value_wait_budget
            && let Some((victim_role, key, pred, waited)) =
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
                victim_role,
                UnmetReleaseReason::ValueWaitBudget {
                    waited,
                    demoted: is_demoted,
                },
            ));
        }

        // (c') Standard title stall watchdog timeout — gated on `gpu_idle` so long-running
        // in-flight GPU passes / GpuTimestamp writes are never prematurely released (plan §3.5).
        // When `value_wait_budget` is active, `WaitValue` gates are bounded strictly by `(c)`
        // (`max_pause_duration + idle_budget`) and excluded here so `(c')` never steals their
        // idle budget; non-budget gates (such as `FenceWait`) still use `(c')`.
        if gpu_idle
            && let Some((victim_role, waited)) =
                self.oldest_held_gate(now, self.config.value_wait_budget.is_some())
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
                victim_role,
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
    ) -> Option<(QueueRole, CanonicalValueKey, GatePredicate, Duration)> {
        let mut best: Option<(QueueRole, Instant, CanonicalValueKey, GatePredicate, Duration)> =
            None;
        for role in ALL_QUEUE_ROLES {
            let Some(front) = self.queues[queue_role_index(role)].front() else {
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
                Some((_, best_since, ..)) => since < best_since,
            };
            if replace {
                best = Some((role, since, key, pred, front.idle_elapsed));
            }
        }
        best.map(|(role, _, key, pred, waited)| (role, key, pred, waited))
    }

    fn oldest_held_gate(
        &self,
        now: Instant,
        skip_budget_wait_values: bool,
    ) -> Option<(QueueRole, Duration)> {
        let mut best: Option<(QueueRole, Instant)> = None;
        for role in ALL_QUEUE_ROLES {
            if let Some(front) = self.queues[queue_role_index(role)].front()
                && let Some(since) = front.held_since
            {
                if skip_budget_wait_values
                    && matches!(front.kind, GateOpKind::Work { gate: Some(_), .. })
                {
                    continue;
                }
                let replace = match best {
                    None => true,
                    Some((_, best_since)) => since < best_since,
                };
                if replace {
                    best = Some((role, since));
                }
            }
        }
        best.map(|(role, since)| (role, now.saturating_duration_since(since)))
    }

    fn pop_unmet(&mut self, role: QueueRole, reason: UnmetReleaseReason) -> ReadyGateItem<T> {
        let entry = self.queues[queue_role_index(role)]
            .pop_front()
            .expect("victim queue must be non-empty");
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

    /// Detects a directed cross-queue dependency cycle among currently held queues.
    ///
    /// Same-queue edges are intentionally excluded so monotonic CPU->GPU->CPU handshakes
    /// are never misclassified as cycles. Furthermore, any queue whose wait target currently
    /// has an active in-flight GPU producer (`in_flight_writes` or `in_flight_signals`) is
    /// excluded so in-flight GPU work can finish legitimately before declaring deadlock.
    ///
    /// Returns `(victim_role, involved_queues)` where `victim_role` is deterministically chosen
    /// as the oldest held queue in the cycle (tie-breaking by lowest [`QueueRole`] index).
    fn detect_cycle(
        &self,
        memory: &dyn ValueMemory,
    ) -> Option<(QueueRole, SmallVec<[QueueRole; QUEUE_ROLE_COUNT]>)> {
        let mut adj = [0u8; QUEUE_ROLE_COUNT];

        for waiter in 0..QUEUE_ROLE_COUNT {
            let Some(front) = self.queues[waiter].front() else {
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
                    for (producer, prod_queue) in self.queues.iter().enumerate() {
                        // Only track cross-queue edges so a monotonic CPU->GPU->CPU handshake
                        // (`WaitValue(X >= 1)` followed by `WriteValue(X = 2)` on the same queue)
                        // is never misclassified as a cycle.
                        if producer == waiter {
                            continue;
                        }
                        let produces = prod_queue.iter().any(|entry| {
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
                            adj[waiter] |= 1u8 << producer;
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
                    for (producer, prod_queue) in self.queues.iter().enumerate() {
                        if producer == waiter {
                            continue;
                        }
                        let produces = prod_queue.iter().any(|entry| {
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
                            adj[waiter] |= 1u8 << producer;
                        }
                    }
                }
                _ => {}
            }
        }

        let mut color = [0u8; QUEUE_ROLE_COUNT];
        let mut stack: SmallVec<[usize; QUEUE_ROLE_COUNT]> = SmallVec::new();

        fn dfs(
            u: usize,
            adj: &[u8; QUEUE_ROLE_COUNT],
            color: &mut [u8; QUEUE_ROLE_COUNT],
            stack: &mut SmallVec<[usize; QUEUE_ROLE_COUNT]>,
        ) -> Option<SmallVec<[usize; QUEUE_ROLE_COUNT]>> {
            color[u] = 1;
            stack.push(u);
            for v in 0..QUEUE_ROLE_COUNT {
                if (adj[u] & (1u8 << v)) == 0 {
                    continue;
                }
                if color[v] == 1 {
                    let pos = stack.iter().position(|&x| x == v).expect("in stack");
                    let mut cycle = SmallVec::new();
                    cycle.extend_from_slice(&stack[pos..]);
                    return Some(cycle);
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

        let mut found_cycle: Option<SmallVec<[usize; QUEUE_ROLE_COUNT]>> = None;
        for start in 0..QUEUE_ROLE_COUNT {
            if color[start] == 0
                && adj[start] != 0
                && let Some(cycle) = dfs(start, &adj, &mut color, &mut stack)
            {
                found_cycle = Some(cycle);
                break;
            }
        }

        let cycle_indices = found_cycle?;
        let mut involved: SmallVec<[QueueRole; QUEUE_ROLE_COUNT]> = SmallVec::new();
        let mut victim_idx = cycle_indices[0];
        let mut victim_since = self.queues[victim_idx]
            .front()
            .and_then(|e| e.held_since);

        for &idx in &cycle_indices {
            if let Some(role) = queue_role_from_index(idx) {
                involved.push(role);
            }
            let since = self.queues[idx].front().and_then(|e| e.held_since);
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

        Some((queue_role_from_index(victim_idx)?, involved))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gates::{
        AtomicValueMemory, CanonicalValueKey, GateCompareOp, GateConfig, GatePredicate,
        WriteValueSpec,
    };
    use crate::timeline::QueueTicket;
    use vk_cmd_ir::{GpuVa, ValueSize};
    use vk_memory::PhysFrameId;

    #[test]
    fn compare_op_evaluates_all_eight_ops_and_widths() {
        let ops = [
            (GateCompareOp::Always, 0u64, 1u64, true),
            (GateCompareOp::Never, 1, 1, false),
            (GateCompareOp::Equal, 5, 5, true),
            (GateCompareOp::Equal, 5, 6, false),
            (GateCompareOp::NotEqual, 5, 6, true),
            (GateCompareOp::Less, 4, 5, true),
            (GateCompareOp::LessOrEqual, 5, 5, true),
            (GateCompareOp::Greater, 6, 5, true),
            (GateCompareOp::GreaterOrEqual, 5, 5, true),
        ];
        for (op, obs, exp, want) in ops {
            assert_eq!(op.eval(obs, exp, u64::MAX, ValueSize::U64), want);
        }
        assert!(GateCompareOp::Equal.eval(0xDEAD_0000_0000_0042, 0x0042, u64::MAX, ValueSize::U32));
        assert!(!GateCompareOp::Equal.eval(0xDEAD_0000_0000_0042, 0x0042, u64::MAX, ValueSize::U64));
    }

    #[test]
    fn timestamp_write_cannot_release_value_specific_wait_early() {
        let mem = AtomicValueMemory::new();
        let va = GpuVa(0x1_0000);
        let mut engine = GateEngine::new(GateConfig::default());
        let now = Instant::now();

        engine.on_gpu_writes_submitted(
            QueueTicket::new(QueueRole::AsyncCompute, 3),
            &[WriteValueSpec {
                va,
                value: 1,
                size: ValueSize::U64,
                flags: WriteValueFlags::GpuTimestamp,
            }],
            &mem,
        );
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(
                    va,
                    1,
                    GateCompareOp::GreaterOrEqual,
                    ValueSize::U64,
                )),
                writes: SmallVec::new(),
                payload: 99u32,
            },
        );
        assert!(engine.pump(now, &mem, false).is_empty());

        engine.on_queue_completed(QueueRole::AsyncCompute, 3, &mem);
        mem.store_u64(va, 12345);
        let ready = engine.pump(now, &mem, true);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].payload, 99);
        assert_eq!(ready[0].resolution, GateResolution::SatisfiedByCpuPoll);
    }

    #[test]
    fn alias_va_write_relays_to_wait_on_different_va_sharing_canonical_key() {
        let mem = AtomicValueMemory::new();
        let va_a = GpuVa(0x20_0010);
        let va_b = GpuVa(0x80_0010);
        let canonical = CanonicalValueKey {
            frame_id: PhysFrameId(5),
            page_offset: 0x10,
        };
        mem.register_alias(va_a, canonical);
        mem.register_alias(va_b, canonical);

        let mut engine = GateEngine::new(GateConfig::default());
        let now = Instant::now();

        engine.on_gpu_writes_submitted(
            QueueTicket::new(QueueRole::AsyncCopy, 7),
            &[WriteValueSpec {
                va: va_a,
                value: 0xCAFE,
                size: ValueSize::U32,
                flags: WriteValueFlags::Immediate,
            }],
            &mem,
        );
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(
                    va_b,
                    0xCAFE,
                    GateCompareOp::Equal,
                    ValueSize::U32,
                )),
                writes: SmallVec::new(),
                payload: 1u32,
            },
        );
        let ready = engine.pump(now, &mem, false);
        assert_eq!(ready.len(), 1);
        assert_eq!(
            ready[0].relay_waits.get(QueueRole::AsyncCopy).unwrap().ticket,
            QueueTicket::new(QueueRole::AsyncCopy, 7)
        );
    }

    #[test]
    fn value_wait_budget_idle_pause_cap_demotion_and_late_meet_restoration() {
        let mem = AtomicValueMemory::new();
        let va_early = GpuVa(0x90_0000);
        let va_target = GpuVa(0x91_0000);
        let key_target = mem.canonical_key(va_target);

        let budget_cfg = ValueWaitBudgetConfig {
            idle_budget: Duration::from_millis(200),
            max_pause_duration: Duration::from_millis(400),
            demote_after_timeouts: 2,
            demoted_budget: Duration::ZERO,
            restore_on_late_meet: true,
        };
        let cfg = GateConfig {
            stall_timeout: Duration::from_secs(60),
            present_blocked_grace: Duration::from_secs(60),
            ..GateConfig::default()
        }
        .with_value_wait_budget(budget_cfg);

        let mut engine = GateEngine::new(cfg);
        let t0 = Instant::now();

        // 1. Enqueue earlier gate followed by target gate on Direct.
        //    Target's 200 ms budget MUST start ONLY after earlier gate opens!
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(
                    va_early,
                    1,
                    GateCompareOp::Equal,
                    ValueSize::U32,
                )),
                writes: SmallVec::new(),
                payload: 1u32,
            },
        );
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(
                    va_target,
                    7,
                    GateCompareOp::Equal,
                    ValueSize::U32,
                )),
                writes: SmallVec::new(),
                payload: 2u32,
            },
        );

        assert!(engine.pump(t0, &mem, true).is_empty());
        // Advance 150 ms while early gate holds queue: target is NOT at front yet.
        assert!(engine.pump(t0 + Duration::from_millis(150), &mem, true).is_empty());
        // Open early gate at t0 + 150 ms -> early gate pops, target starts at t0 + 150 ms!
        mem.store_u32(va_early, 1);
        let r_early = engine.pump(t0 + Duration::from_millis(150), &mem, true);
        assert_eq!(r_early.len(), 1);
        assert_eq!(r_early[0].payload, 1);

        // 100 ms idle on target (< 200 ms): must stay held!
        assert!(engine.pump(t0 + Duration::from_millis(250), &mem, true).is_empty());

        // Pause for 300 ms while `!gpu_idle` (< 400 ms pause cap): idle_elapsed stays 100 ms!
        assert!(engine.pump(t0 + Duration::from_millis(550), &mem, false).is_empty());

        // Another 250 ms while `!gpu_idle`: hits 400 ms pause cap after 100 ms, then 150 ms
        // overflows into idle_elapsed (100 + 150 = 250 ms >= 200 ms) -> Timeout #1!
        let r_to1 = engine.pump(t0 + Duration::from_millis(800), &mem, false);
        assert_eq!(r_to1.len(), 1);
        assert_eq!(r_to1[0].payload, 2);
        assert!(matches!(
            r_to1[0].resolution,
            GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget {
                demoted: false,
                ..
            })
        ));
        assert!(!engine.is_address_demoted(key_target));

        // 2. Second timeout on `va_target` triggers demotion (`demote_after_timeouts = 2`).
        let t2 = t0 + Duration::from_secs(2);
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(
                    va_target,
                    7,
                    GateCompareOp::Equal,
                    ValueSize::U32,
                )),
                writes: SmallVec::new(),
                payload: 3u32,
            },
        );
        assert!(engine.pump(t2, &mem, true).is_empty());
        let r_to2 = engine.pump(t2 + Duration::from_millis(200), &mem, true);
        assert_eq!(r_to2.len(), 1);
        assert!(matches!(
            r_to2[0].resolution,
            GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget {
                demoted: true,
                ..
            })
        ));
        assert!(engine.is_address_demoted(key_target));
        assert_eq!(engine.stats().budget_demotions, 1);

        // 3. While demoted, a new unmet wait releases immediately when `gpu_idle` (0 ms budget).
        let t3 = t0 + Duration::from_secs(3);
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(
                    va_target,
                    7,
                    GateCompareOp::Equal,
                    ValueSize::U32,
                )),
                writes: SmallVec::new(),
                payload: 4u32,
            },
        );
        let r_demoted = engine.pump(t3, &mem, true);
        assert_eq!(r_demoted.len(), 1);
        assert_eq!(r_demoted[0].payload, 4);
        assert!(matches!(
            r_demoted[0].resolution,
            GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget {
                demoted: true,
                ..
            })
        ));

        // 4. Late meet: value 7 finally lands in memory -> next pump restores full 200 ms budget!
        mem.store_u32(va_target, 7);
        assert!(engine.pump(t3 + Duration::from_millis(10), &mem, true).is_empty());
        assert!(!engine.is_address_demoted(key_target));
        assert_eq!(engine.stats().budget_restorations, 1);

        // Subsequent unmet wait (`value == 8`) must once again wait the full 200 ms budget!
        let t4 = t0 + Duration::from_secs(4);
        engine.enqueue(
            QueueRole::Direct,
            GateOpKind::Work {
                gate: Some(GatePredicate::new(va_target, 8, GateCompareOp::Equal, ValueSize::U32)),
                writes: SmallVec::new(),
                payload: 5u32,
            },
        );
        assert!(engine.pump(t4, &mem, true).is_empty());
        assert!(engine.pump(t4 + Duration::from_millis(199), &mem, true).is_empty());
        let r_restored = engine.pump(t4 + Duration::from_millis(200), &mem, true);
        assert_eq!(r_restored.len(), 1);
        assert_eq!(r_restored[0].payload, 5);
        assert!(matches!(
            r_restored[0].resolution,
            GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget { demoted: false, .. })
        ));
    }
}

//! Deterministic cross-queue cycle detection, Present-blocked quiescence heuristic,
//! and title stall watchdog release rules for [`super::GateEngine`] (plan §3.5).

use std::time::{Duration, Instant};

use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_cmd_ir::{ValueSize, WriteValueFlags};

use crate::timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, WaitSet, queue_role_from_index, queue_role_index,
};

use super::memory::ValueMemory;
use super::{GateEngine, GateOpKind, GateResolution, ReadyGateItem, UnmetReleaseReason};

impl<T> GateEngine<T> {
    /// Evaluates the 3 exact unmet release conditions in strict priority order:
    /// (a) cross-queue dependency cycle detected deterministically (with zero active in-flight
    ///     GPU producers for any node in the cycle),
    /// (b) Present queued with zero runnable work across all queues and `gpu_idle == true`,
    /// (c) title stall watchdog timeout exceeded while `gpu_idle == true`.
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
            && let Some((victim_role, waited)) = self.oldest_held_gate(now)
            && waited >= self.config.present_blocked_grace
        {
            tracing::warn!(
                ?victim_role,
                waited_ms = waited.as_millis() as u64,
                "vk-scheduler: releasing held gate blocking queued Present (quiescence heuristic)"
            );
            self.stats.present_blocked_releases += 1;
            self.stats.quiescence_heuristic_releases += 1;
            return Some(self.pop_unmet(victim_role, UnmetReleaseReason::PresentBlocked));
        }

        // (c) Title stall watchdog timeout — gated on `gpu_idle` so long-running in-flight
        // GPU passes / GpuTimestamp writes are never prematurely released (plan §3.5).
        if gpu_idle
            && let Some((victim_role, waited)) = self.oldest_held_gate(now)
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

    fn oldest_held_gate(&self, now: Instant) -> Option<(QueueRole, Duration)> {
        let mut best: Option<(QueueRole, Instant)> = None;
        for role in ALL_QUEUE_ROLES {
            if let Some(front) = self.queues[queue_role_index(role)].front()
                && let Some(since) = front.held_since
            {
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
}

use super::*;
use crate::gates::{
    AtomicValueMemory, CanonicalValueKey, GateCompareOp, GateConfig, GatePredicate,
    LogicalQueueId, WriteValueSpec,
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
fn distinct_async_compute_lanes_never_block_each_other() {
    let mem = AtomicValueMemory::new();
    let va_blocked = GpuVa(0x10_0000);
    let va_ready = GpuVa(0x10_0008);
    let mut engine = GateEngine::new(GateConfig::default());
    let t0 = Instant::now();

    // Compute queue lane 1 is blocked waiting for Direct to write `va_blocked >= 42`.
    engine.enqueue_on_lane(
        QueueRole::AsyncCompute,
        LogicalQueueId(1),
        GateOpKind::Work {
            gate: Some(GatePredicate::new(
                va_blocked,
                42,
                GateCompareOp::GreaterOrEqual,
                ValueSize::U64,
            )),
            writes: SmallVec::new(),
            payload: 10u32,
        },
    );

    // Compute queue lane 2 is ungated and produces `va_ready = 42` needed by Direct!
    let mut lane2_writes = SmallVec::new();
    lane2_writes.push(WriteValueSpec {
        va: va_ready,
        value: 42,
        size: ValueSize::U64,
        flags: WriteValueFlags::Immediate,
    });
    engine.enqueue_on_lane(
        QueueRole::AsyncCompute,
        LogicalQueueId(2),
        GateOpKind::Work {
            gate: None,
            writes: lane2_writes,
            payload: 20u32,
        },
    );

    // Lane 2 MUST dispatch immediately even though Lane 1 on the same QueueRole is held!
    let ready = engine.pump(t0, &mem, true);
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].payload, 20);
    assert_eq!(ready[0].role, QueueRole::AsyncCompute);
    assert_eq!(ready[0].resolution, GateResolution::Ungated);
    assert_eq!(engine.stats().present_blocked_releases, 0);
    assert_eq!(engine.stats().watchdog_releases, 0);
}

#[test]
fn non_idle_pso_compile_window_does_not_accrue_stall_watchdog_time() {
    let mem = AtomicValueMemory::new();
    let va = GpuVa(0x10_0000);
    let cfg = GateConfig {
        stall_timeout: Duration::from_secs(2),
        present_blocked_grace: Duration::from_millis(50),
        ..GateConfig::default()
    };
    let mut engine = GateEngine::new(cfg);
    let t0 = Instant::now();

    engine.enqueue_on_lane(
        QueueRole::AsyncCompute,
        LogicalQueueId(1),
        GateOpKind::Work {
            gate: Some(GatePredicate::new(
                va,
                42,
                GateCompareOp::GreaterOrEqual,
                ValueSize::U64,
            )),
            writes: SmallVec::new(),
            payload: 77u32,
        },
    );

    // Simulate 5 seconds of active Direct PSO compilation (`gpu_idle == false`) polled every 100 ms.
    for step in 0..=50u64 {
        let now = t0 + Duration::from_millis(step * 100);
        assert!(engine.pump(now, &mem, false).is_empty());
    }

    // Even 10 ms after Direct finishes compiling (`gpu_idle == true`), stall_timeout (2s) MUST NOT
    // fire immediately because idle_held_elapsed is only 10 ms!
    let t_after_compile = t0 + Duration::from_millis(5_010);
    assert!(engine.pump(t_after_compile, &mem, true).is_empty());

    // Direct submits `WriteValue64(va, 42)` -> AsyncCompute resolves via GPU relay (0 unmet releases)!
    engine.on_gpu_writes_submitted(
        QueueTicket::new(QueueRole::Direct, 7),
        &[WriteValueSpec {
            va,
            value: 42,
            size: ValueSize::U64,
            flags: WriteValueFlags::Immediate,
        }],
        &mem,
    );
    let ready = engine.pump(t_after_compile + Duration::from_millis(1), &mem, false);
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].payload, 77);
    assert_eq!(
        ready[0].resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: QueueTicket::new(QueueRole::Direct, 7)
        }
    );
    assert_eq!(engine.stats().present_blocked_releases, 0);
    assert_eq!(engine.stats().watchdog_releases, 0);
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

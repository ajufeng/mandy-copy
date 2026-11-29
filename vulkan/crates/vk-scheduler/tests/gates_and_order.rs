//! Pure unit & concurrency tests for `vk-scheduler`:
//! non-blocking `WaitValue`/`WriteValue` gates, deferred `CopyPageMappingsBatchX` ordering,
//! cross-queue GPU-to-GPU relay (including U32-vs-U64 & multi-queue unordered guards),
//! deterministic cycle breaking, Present-blocked & `gpu_idle`-gated stall watchdog,
//! graceful shutdown & `DeviceLost`+`shutdown` race freedom, `SubmitCredits` / `SubmissionSnapshot`
//! L3 discipline, Console Fence Slot 12 addressable words + rewind + `u64::MAX` poison,
//! caller-thread non-blocking `wait_ticket`, actor `catch_unwind` poisoning, and
//! non-blocking `submit` + `submit_sparse` Step-1/Step-4 ordering.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use ash::vk::{self, Handle};
use parking_lot::Mutex;
use smallvec::smallvec;
use vk_backend::{QueueRole, SparseRange, ZERO_PAGE_BYTES};
use vk_cmd_ir::{CommandListType, CommandRecorder, CompareOp, GpuVa, ValueSize, WriteValueFlags};
use vk_memory::{
    AddressSpace, AddressSpaceConfig, LEVEL_SUBMIT_SNAPSHOT, LeveledLock, PhysFrameId,
    VirtualPageProtectOps,
};
use vk_scheduler::{
    AtomicValueMemory, FENCE_DEVICE_LOST_VALUE, FenceId, GateCompareOp, GateConfig, GatePredicate,
    GateResolution, QueueScheduler, QueueTicket, SchedulerConfig, SparseBatch, SubmitWork,
    UnmetReleaseReason, WriteValueSpec,
};

fn fast_gate_config(stall_timeout: Duration, present_grace: Duration) -> GateConfig {
    GateConfig {
        stall_timeout,
        present_blocked_grace: present_grace,
        poll_interval_min: Duration::from_micros(100),
        poll_interval_max: Duration::from_micros(500),
        mirror_retired_immediate_writes: true,
        ..GateConfig::default()
    }
}

#[test]
fn wait_value_cpu_write_opens_gate_and_runs_deferred_page_mapping_in_order() {
    let mem = Arc::new(AtomicValueMemory::new());
    let gate_va = GpuVa(0x10_0000);

    let cfg = SchedulerConfig {
        max_frames: 128,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: mem.clone(),
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock scheduler");
    let handle = sched.handle();

    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    // 1. Submit gated work on Direct — MUST return immediately without blocking caller!
    let t0 = Instant::now();
    let order_w1 = order.clone();
    let mut w1 = SubmitWork::new();
    w1.entry_gate = Some(GatePredicate::new(
        gate_va,
        0xCAFE_BABE,
        GateCompareOp::Equal,
        ValueSize::U32,
    ));
    w1.on_dispatched = Some(Box::new(move |_ticket, _waits, _res| {
        order_w1.lock().push("W1");
    }));
    // SAFETY: Mock scheduler submission carries zero raw Vulkan handles.
    let r1 = unsafe { handle.submit(QueueRole::Direct, w1) }.expect("submit W1");
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "submit must never block the calling title thread"
    );

    // 2. Queue deferred CopyPageMappingsBatchX behind held W1 on Direct.
    let order_map = order.clone();
    let r_map = handle
        .enqueue_deferred_callback(
            QueueRole::Direct,
            Box::new(move || {
                order_map.lock().push("DeferredCopyPageMappings");
            }),
        )
        .expect("enqueue deferred page mapping");

    // 3. Queue follow-up ungated work W2 behind the deferred mapping.
    let order_w2 = order.clone();
    let mut w2 = SubmitWork::new();
    w2.on_dispatched = Some(Box::new(move |_ticket, _waits, _res| {
        order_w2.lock().push("W2");
    }));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r2 = unsafe { handle.submit(QueueRole::Direct, w2) }.expect("submit W2");

    // Verify none of the three have dispatched while gate is unmet.
    assert!(
        r1.wait_timeout(Duration::from_millis(15))
            .expect("poll W1")
            .is_none()
    );
    assert!(r_map.try_recv().expect("poll mapping").is_none());
    assert!(r2.try_recv().expect("poll W2").is_none());
    assert!(order.lock().is_empty());

    // 4. Separate CPU thread writes the expected 32-bit value into memory.
    let writer_mem = mem.clone();
    let writer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        writer_mem.store_u32(gate_va, 0xCAFE_BABE);
    });

    let out1 = r1
        .wait_timeout(Duration::from_secs(2))
        .expect("wait W1")
        .expect("W1 must dispatch after CPU write");
    let out_map = r_map
        .wait_timeout(Duration::from_secs(2))
        .expect("wait mapping")
        .expect("deferred mapping must run after W1");
    let out2 = r2
        .wait_timeout(Duration::from_secs(2))
        .expect("wait W2")
        .expect("W2 must dispatch after deferred mapping");
    writer.join().expect("writer thread join");

    assert_eq!(out1.resolution, GateResolution::SatisfiedByCpuPoll);
    assert_eq!(out_map.resolution, GateResolution::Ungated);
    assert_eq!(out2.resolution, GateResolution::Ungated);
    assert_eq!(
        *order.lock(),
        vec!["W1", "DeferredCopyPageMappings", "W2"],
        "deferred CopyPageMappingsBatchX must execute strictly in FIFO order after held gate opens"
    );

    let stats = handle.stats().expect("stats");
    assert_eq!(stats.gates.satisfied_by_cpu_poll, 1);
    assert_eq!(stats.gates.quiescence_heuristic_releases, 0);
    assert!(!stats.gates.is_tainted());
}

#[test]
fn cross_queue_write_value_gpu_relay_attaches_writer_timeline_ticket() {
    let mem = Arc::new(AtomicValueMemory::new());
    let va_fwd = GpuVa(0x20_0000);
    let va_retro = GpuVa(0x21_0000);
    let va_intervene = GpuVa(0x22_0000);

    let cfg = SchedulerConfig {
        max_frames: 128,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: mem,
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock scheduler");
    let handle = sched.handle();

    // --- Part A: Forward GPU relay ---
    let mut writer_work = SubmitWork::new();
    writer_work.writes.push(WriteValueSpec {
        va: va_fwd,
        value: 77,
        size: ValueSize::U64,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let writer_out = unsafe { handle.submit(QueueRole::AsyncCopy, writer_work) }
        .expect("submit writer")
        .wait()
        .expect("writer dispatched");
    assert_eq!(writer_out.ticket, QueueTicket::new(QueueRole::AsyncCopy, 1));

    let mut reader_work = SubmitWork::new();
    reader_work.entry_gate = Some(GatePredicate::new(
        va_fwd,
        77,
        GateCompareOp::Equal,
        ValueSize::U64,
    ));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let reader_out = unsafe { handle.submit(QueueRole::Direct, reader_work) }
        .expect("submit reader")
        .wait()
        .expect("reader dispatched via GPU relay");

    assert_eq!(
        reader_out.resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: writer_out.ticket
        }
    );
    assert_eq!(
        reader_out
            .waited_on
            .get(QueueRole::AsyncCopy)
            .expect("must attach AsyncCopy writer timeline ticket")
            .ticket,
        writer_out.ticket
    );

    // --- Part B: Retroactive GPU relay via RecordedCommandList ---
    let mut comp_rec = CommandRecorder::new(CommandListType::Compute);
    comp_rec
        .wait_value(va_retro, 99, u64::MAX, CompareOp::Eq, ValueSize::U64)
        .expect("record wait_value");
    comp_rec.dispatch(1, 1, 1).expect("record dispatch");
    let comp_list = comp_rec.close().expect("close compute list");

    let comp_receipts = handle
        .submit_recorded_list(comp_list, smallvec![])
        .expect("submit compute list");
    assert_eq!(comp_receipts.len(), 1);
    assert!(
        comp_receipts[0]
            .wait_timeout(Duration::from_millis(10))
            .expect("poll")
            .is_none()
    );

    let mut direct_rec = CommandRecorder::new(CommandListType::Direct);
    direct_rec
        .write_value(va_retro, 99, ValueSize::U64, WriteValueFlags::Immediate)
        .expect("record write_value");
    let direct_list = direct_rec.close().expect("close direct list");
    let direct_receipts = handle
        .submit_recorded_list(direct_list, smallvec![])
        .expect("submit direct list");
    let direct_out = direct_receipts
        .into_iter()
        .next()
        .unwrap()
        .wait()
        .expect("direct writer dispatched");

    let comp_out = comp_receipts
        .into_iter()
        .next()
        .unwrap()
        .wait_timeout(Duration::from_secs(2))
        .expect("wait compute")
        .expect("compute must wake retroactively via GPU relay");
    assert_eq!(
        comp_out.resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: direct_out.ticket
        }
    );
    assert_eq!(
        comp_out.waited_on.get(QueueRole::Direct).unwrap().ticket,
        direct_out.ticket
    );

    // --- Part C: Intervening write invalidates earlier matching in-flight write ---
    let mut w_match = SubmitWork::new();
    w_match.writes.push(WriteValueSpec {
        va: va_intervene,
        value: 1,
        size: ValueSize::U32,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let _ = unsafe { handle.submit(QueueRole::AsyncCopy, w_match) }
        .unwrap()
        .wait()
        .unwrap();

    let mut w_overwrite = SubmitWork::new();
    w_overwrite.writes.push(WriteValueSpec {
        va: va_intervene,
        value: 0,
        size: ValueSize::U32,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let _ = unsafe { handle.submit(QueueRole::AsyncCopy, w_overwrite) }
        .unwrap()
        .wait()
        .unwrap();

    let mut r_intervene = SubmitWork::new();
    r_intervene.entry_gate = Some(GatePredicate::new(
        va_intervene,
        1,
        GateCompareOp::Equal,
        ValueSize::U32,
    ));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_int_receipt = unsafe { handle.submit(QueueRole::Direct, r_intervene) }.unwrap();
    assert!(
        r_int_receipt
            .wait_timeout(Duration::from_millis(15))
            .unwrap()
            .is_none(),
        "must NOT relay onto overwritten earlier write `1` after intervening write `0`"
    );

    let stats = handle.stats().expect("stats");
    assert_eq!(stats.gates.satisfied_by_gpu_relay, 2);
    assert_eq!(stats.gates.quiescence_heuristic_releases, 0);
}

#[test]
fn gpu_relay_refuses_u32_write_for_u64_wait_and_unordered_multi_queue_writes() {
    let mem = Arc::new(AtomicValueMemory::new());
    let va_width = GpuVa(0x25_0000);
    let va_multi = GpuVa(0x26_0000);
    // Pre-populate upper 32 bits of va_width with non-zero bits!
    mem.store_u64(va_width, 0xAAAA_0000_0000_0000);

    let cfg = SchedulerConfig {
        max_frames: 64,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: mem.clone(),
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    // Part A: 32-bit WriteValue32(0x1) MUST NOT falsely satisfy 64-bit WaitValue64(0x1)
    // because upper 32 bits are 0xAAAA_0000 (not 0)!
    let mut w32 = SubmitWork::new();
    w32.writes.push(WriteValueSpec {
        va: va_width,
        value: 1,
        size: ValueSize::U32,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let w32_out = unsafe { handle.submit(QueueRole::AsyncCopy, w32) }
        .unwrap()
        .wait()
        .unwrap();

    let mut wait64 = SubmitWork::new();
    wait64.entry_gate = Some(GatePredicate::new(
        va_width,
        1,
        GateCompareOp::Equal,
        ValueSize::U64,
    ));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_wait64 = unsafe { handle.submit(QueueRole::Direct, wait64) }.unwrap();
    assert!(
        r_wait64
            .wait_timeout(Duration::from_millis(15))
            .unwrap()
            .is_none(),
        "WriteValue32 must NOT falsely relay to WaitValue64 testing upper 32 bits"
    );
    // Retiring w32 mirrors low 32 bits -> 0xAAAA_0000_0000_0001, STILL != 1!
    handle
        .mock_complete_queue(QueueRole::AsyncCopy, w32_out.ticket.value)
        .unwrap();
    assert!(
        r_wait64
            .wait_timeout(Duration::from_millis(15))
            .unwrap()
            .is_none()
    );
    // Writing full 64-bit 1 satisfies it cleanly.
    mem.store_u64(va_width, 1);
    let out64 = r_wait64
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("opens once full 64-bit value matches");
    assert_eq!(out64.resolution, GateResolution::SatisfiedByCpuPoll);

    // Part B: Concurrent unordered writes on AsyncCopy AND AsyncCompute to the same canonical key
    // MUST refuse early GPU relay until only <= 1 queue remains in flight.
    let mut wc1 = SubmitWork::new();
    wc1.writes.push(WriteValueSpec {
        va: va_multi,
        value: 1,
        size: ValueSize::U64,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let c1_out = unsafe { handle.submit(QueueRole::AsyncCopy, wc1) }
        .unwrap()
        .wait()
        .unwrap();

    let mut wc2 = SubmitWork::new();
    wc2.writes.push(WriteValueSpec {
        va: va_multi,
        value: 2,
        size: ValueSize::U64,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let c2_out = unsafe { handle.submit(QueueRole::AsyncCompute, wc2) }
        .unwrap()
        .wait()
        .unwrap();

    let mut wait_multi = SubmitWork::new();
    wait_multi.entry_gate = Some(GatePredicate::new(
        va_multi,
        2,
        GateCompareOp::Equal,
        ValueSize::U64,
    ));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_multi = unsafe { handle.submit(QueueRole::Direct, wait_multi) }.unwrap();
    assert!(
        r_multi
            .wait_timeout(Duration::from_millis(15))
            .unwrap()
            .is_none(),
        "concurrent unordered writes from >1 queue must refuse early GPU relay"
    );

    // Once AsyncCopy retires, only AsyncCompute(value=2) remains in flight -> relays cleanly!
    handle
        .mock_complete_queue(QueueRole::AsyncCopy, c1_out.ticket.value)
        .unwrap();
    let multi_out = r_multi
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("relays cleanly once only AsyncCompute remains in flight");
    assert_eq!(
        multi_out.resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: c2_out.ticket
        }
    );
}

#[test]
fn cross_queue_cycle_detection_breaks_deadlock_deterministically() {
    let mem = Arc::new(AtomicValueMemory::new());
    let va_x = GpuVa(0x30_0000);
    let va_y = GpuVa(0x31_0000);

    let cfg = SchedulerConfig {
        max_frames: 128,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: mem,
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock scheduler");
    let handle = sched.handle();

    let mut direct_work = SubmitWork::new();
    direct_work.entry_gate = Some(GatePredicate::new(
        va_y,
        1,
        GateCompareOp::Equal,
        ValueSize::U32,
    ));
    direct_work.writes.push(WriteValueSpec {
        va: va_x,
        value: 1,
        size: ValueSize::U32,
        flags: WriteValueFlags::Immediate,
    });

    let mut comp_work = SubmitWork::new();
    comp_work.entry_gate = Some(GatePredicate::new(
        va_x,
        1,
        GateCompareOp::Equal,
        ValueSize::U32,
    ));
    comp_work.writes.push(WriteValueSpec {
        va: va_y,
        value: 1,
        size: ValueSize::U32,
        flags: WriteValueFlags::Immediate,
    });

    let t0 = Instant::now();
    // SAFETY: Mock submissions carry zero raw Vulkan handles.
    let r_direct = unsafe { handle.submit(QueueRole::Direct, direct_work) }.expect("submit direct");
    // SAFETY: Mock submissions carry zero raw Vulkan handles.
    let r_comp = unsafe { handle.submit(QueueRole::AsyncCompute, comp_work) }.expect("submit compute");

    let out_direct = r_direct
        .wait_timeout(Duration::from_secs(2))
        .expect("wait direct")
        .expect("cycle must break deterministically");
    let out_comp = r_comp
        .wait_timeout(Duration::from_secs(2))
        .expect("wait compute")
        .expect("second queue must proceed after victim breaks cycle");

    assert!(t0.elapsed() < Duration::from_secs(1));
    let (victim, follower) = match (&out_direct.resolution, &out_comp.resolution) {
        (GateResolution::ReleasedUnmet(UnmetReleaseReason::CrossQueueCycle { .. }), _) => {
            (&out_direct, &out_comp)
        }
        (_, GateResolution::ReleasedUnmet(UnmetReleaseReason::CrossQueueCycle { .. })) => {
            (&out_comp, &out_direct)
        }
        other => panic!("expected one CrossQueueCycle release, got {other:?}"),
    };
    assert_eq!(
        follower.resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: victim.ticket
        }
    );

    let stats = handle.stats().expect("stats");
    assert_eq!(stats.gates.cycle_releases, 1);
    assert_eq!(stats.gates.quiescence_heuristic_releases, 1);
    assert!(stats.gates.is_tainted());
}

#[test]
fn present_blocked_stall_watchdog_gpu_idle_gate_and_clean_shutdown() {
    // --- Part A: Present-blocked unmet release ---
    {
        let mem = Arc::new(AtomicValueMemory::new());
        let cfg = SchedulerConfig {
            max_frames: 64,
            gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_millis(10)),
            value_memory: mem,
            mock_auto_retire: true,
            ..SchedulerConfig::default()
        };
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        let mut work = SubmitWork::new();
        work.entry_gate = Some(GatePredicate::new(
            GpuVa(0x40_0000),
            1234,
            GateCompareOp::Equal,
            ValueSize::U64,
        ));
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        let receipt = unsafe { handle.submit(QueueRole::Direct, work) }.expect("submit");
        assert!(
            receipt
                .wait_timeout(Duration::from_millis(15))
                .unwrap()
                .is_none()
        );

        handle.notify_present(true).expect("notify_present");
        let out = receipt
            .wait_timeout(Duration::from_secs(2))
            .expect("wait")
            .expect("present-blocked gate must release");
        assert_eq!(
            out.resolution,
            GateResolution::ReleasedUnmet(UnmetReleaseReason::PresentBlocked)
        );
        let stats = handle.stats().expect("stats");
        assert_eq!(stats.gates.present_blocked_releases, 1);
        assert_eq!(stats.gates.quiescence_heuristic_releases, 1);
    }

    // --- Part B: Stall watchdog held off while `!gpu_idle`, fires once `gpu_idle` ---
    {
        let mem = Arc::new(AtomicValueMemory::new());
        let ts_va = GpuVa(0x41_0000);
        let cfg = SchedulerConfig {
            max_frames: 64,
            gate_config: fast_gate_config(Duration::from_millis(20), Duration::from_secs(10)),
            value_memory: mem,
            mock_auto_retire: false,
            ..SchedulerConfig::default()
        };
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        // In-flight GpuTimestamp write keeps `gpu_idle == false`.
        let mut ts_writer = SubmitWork::new();
        ts_writer.writes.push(WriteValueSpec {
            va: ts_va,
            value: 0,
            size: ValueSize::U64,
            flags: WriteValueFlags::GpuTimestamp,
        });
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        let ts_out = unsafe { handle.submit(QueueRole::AsyncCopy, ts_writer) }
            .unwrap()
            .wait()
            .unwrap();

        let mut work = SubmitWork::new();
        work.entry_gate = Some(GatePredicate::new(
            ts_va,
            0,
            GateCompareOp::Never,
            ValueSize::U32,
        ));
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        let receipt = unsafe { handle.submit(QueueRole::AsyncCompute, work) }.expect("submit");

        // Wait 45 ms (> 2x stall_timeout) while GPU is busy: watchdog MUST NOT fire yet!
        assert!(
            receipt
                .wait_timeout(Duration::from_millis(45))
                .expect("poll")
                .is_none(),
            "StallWatchdog must NOT fire while in-flight GPU work is active (!gpu_idle)"
        );
        assert_eq!(handle.stats().unwrap().gates.watchdog_releases, 0);

        // Retire in-flight GPU work -> gpu_idle becomes true -> watchdog fires cleanly!
        handle
            .mock_complete_queue(QueueRole::AsyncCopy, ts_out.ticket.value)
            .unwrap();
        let out = receipt
            .wait_timeout(Duration::from_secs(2))
            .expect("wait")
            .expect("stall watchdog must release unmet gate once gpu_idle");
        assert!(matches!(
            out.resolution,
            GateResolution::ReleasedUnmet(UnmetReleaseReason::StallWatchdog { .. })
        ));
        let stats = handle.stats().expect("stats");
        assert_eq!(stats.gates.watchdog_releases, 1);
        assert_eq!(stats.gates.quiescence_heuristic_releases, 1);
    }

    // --- Part C: Clean shutdown with permanently held gates (zero hang!) ---
    {
        let mem = Arc::new(AtomicValueMemory::new());
        let cfg = SchedulerConfig {
            max_frames: 64,
            gate_config: fast_gate_config(Duration::from_secs(60), Duration::from_secs(60)),
            value_memory: mem,
            mock_auto_retire: false,
            ..SchedulerConfig::default()
        };
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        let mut receipts = Vec::new();
        for role in [QueueRole::Direct, QueueRole::AsyncCompute, QueueRole::AsyncCopy] {
            let mut work = SubmitWork::new();
            work.entry_gate = Some(GatePredicate::new(
                GpuVa(0x42_0000),
                999,
                GateCompareOp::Never,
                ValueSize::U64,
            ));
            // SAFETY: Mock submission carries zero raw Vulkan handles.
            receipts.push(unsafe { handle.submit(role, work) }.expect("submit held gate"));
        }

        let t0 = Instant::now();
        sched.shutdown();
        assert!(t0.elapsed() < Duration::from_secs(1));
        for r in receipts {
            assert!(r.wait().expect_err("must fail").is_shutdown());
        }
        let post_shutdown = {
            // SAFETY: Mock submission carries zero raw Vulkan handles.
            unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }
        };
        assert!(
            post_shutdown
                .err()
                .expect("post-shutdown submit must fail")
                .is_shutdown()
        );
    }
}

#[test]
fn submit_credits_backpressure_l3_snapshot_and_device_lost_wakeup() {
    // Part A: Pre-acquired SubmitCreditPermit / SubmissionSnapshot under L3 lock + zero starvation.
    {
        let space = AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                submit_credits: 2,
                ..AddressSpaceConfig::default()
            },
            Arc::new(VirtualPageProtectOps::new()),
        )
        .expect("AddressSpace");

        let cfg = SchedulerConfig {
            max_frames: 64,
            submit_credits: Some(space.submit_credits().clone()),
            gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
            value_memory: Arc::new(AtomicValueMemory::new()),
            mock_auto_retire: true,
            ..SchedulerConfig::default()
        };
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        // Capture SubmissionSnapshot (consumes pre-lock credit) and submit while holding L3 lock!
        let credit = space
            .submit_credits()
            .acquire()
            .expect("acquire pre-lock credit");
        let snapshot = space
            .capture_submission_snapshot(credit)
            .expect("capture_submission_snapshot");
        let l3_lock = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, ()>::new(());
        let r_snap = {
            let _l3_guard = l3_lock.lock();
            // Must NOT double-acquire credits or panic on L3 lock-hierarchy check!
            // SAFETY: Mock submission carries zero raw Vulkan handles.
            unsafe { handle.submit_with_snapshot(QueueRole::Direct, SubmitWork::new(), snapshot) }
                .expect("submit_with_snapshot under L3")
        };
        r_snap.wait().expect("snapshot submission dispatched");

        // Submit > credit_capacity (5 > 2) held gates on Queue A, then unblock via Queue B!
        let gate_va = GpuVa(0x51_0000);
        let mut held_receipts = Vec::new();
        for _ in 0..5 {
            let mut w = SubmitWork::new();
            w.entry_gate = Some(GatePredicate::new(
                gate_va,
                42,
                GateCompareOp::Equal,
                ValueSize::U32,
            ));
            // SAFETY: Mock submission carries zero raw Vulkan handles.
            held_receipts.push(unsafe { handle.submit(QueueRole::Direct, w) }.unwrap());
        }
        // Queue B's unblocking WriteValue MUST NOT starve behind Queue A's held gates!
        let mut unblock = SubmitWork::new();
        unblock.writes.push(WriteValueSpec {
            va: gate_va,
            value: 42,
            size: ValueSize::U32,
            flags: WriteValueFlags::Immediate,
        });
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        unsafe { handle.submit(QueueRole::AsyncCompute, unblock) }
            .expect("cross-queue unblocker must not starve")
            .wait()
            .unwrap();
        for r in held_receipts {
            r.wait_timeout(Duration::from_secs(2))
                .unwrap()
                .expect("held gate must open");
        }
    }

    // Part B: Exhausted SubmitCredits backpressure + immediate DeviceLost wakeup.
    {
        let cfg = SchedulerConfig {
            max_frames: 64,
            credit_capacity: 2,
            gate_config: fast_gate_config(Duration::from_secs(60), Duration::from_secs(60)),
            value_memory: Arc::new(AtomicValueMemory::new()),
            mock_auto_retire: false,
            ..SchedulerConfig::default()
        };
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        // Hold 1 gated receipt AND exhaust both pre-lock permits to simulate full backpressure.
        let mut held = SubmitWork::new();
        held.entry_gate = Some(GatePredicate::new(
            GpuVa(0x50_0000),
            1,
            GateCompareOp::Never,
            ValueSize::U32,
        ));
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        let r1 = unsafe { handle.submit(QueueRole::Direct, held) }.expect("submit held");
        // Wait briefly for actor to dequeue `r1` and drop its MPSC permit.
        let _ = r1.wait_timeout(Duration::from_millis(10));

        let p1 = handle.submit_credits().acquire().expect("permit 1");
        let p2 = handle.submit_credits().acquire().expect("permit 2");
        assert_eq!(handle.submit_credits().in_flight(), 2);

        // Thread T1 blocks inside SubmitCredits::acquire().
        let h_blocked = handle.clone();
        let t1 = thread::spawn(move || {
            // SAFETY: Mock submission carries zero raw Vulkan handles.
            unsafe { h_blocked.submit(QueueRole::AsyncCopy, SubmitWork::new()) }
        });
        // Thread T2 blocks waiting on held receipt r1.
        let t2 = thread::spawn(move || r1.wait());
        thread::sleep(Duration::from_millis(15));

        let t0 = Instant::now();
        handle.inject_device_lost("simulated GPU fault");

        let res_t1 = t1.join().expect("T1 joined");
        let res_t2 = t2.join().expect("T2 joined");
        drop((p1, p2));

        assert!(t0.elapsed() < Duration::from_secs(1));
        assert!(res_t1.err().expect("T1 must fail").is_device_lost());
        assert!(res_t2.expect_err("T2 must fail").is_device_lost());
        assert!(handle.is_device_lost());
        drop(sched);
    }
}

#[test]
fn device_lost_and_concurrent_shutdown_never_deadlocks() {
    for iter in 0..20 {
        let cfg = SchedulerConfig {
            max_frames: 32,
            gate_config: fast_gate_config(Duration::from_secs(60), Duration::from_secs(60)),
            value_memory: Arc::new(AtomicValueMemory::new()),
            mock_auto_retire: false,
            ..SchedulerConfig::default()
        };
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        let mut held = SubmitWork::new();
        held.entry_gate = Some(GatePredicate::new(
            GpuVa(0x55_0000),
            1,
            GateCompareOp::Never,
            ValueSize::U32,
        ));
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        let _r = unsafe { handle.submit(QueueRole::Direct, held) }.expect("submit");

        // Race inject_device_lost and shutdown concurrently!
        let h2 = handle.clone();
        let racer = thread::spawn(move || {
            h2.inject_device_lost(format!("race iter {iter}"));
        });
        let t0 = Instant::now();
        sched.shutdown();
        racer.join().expect("racer joined");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "concurrent DeviceLost + Shutdown deadlocked on iteration {iter}"
        );
    }
}

#[test]
fn wait_ticket_runs_on_caller_thread_without_blocking_actor() {
    let cfg = SchedulerConfig {
        max_frames: 64,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: Arc::new(AtomicValueMemory::new()),
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let d_out = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }
        .unwrap()
        .wait()
        .unwrap();

    // Spawn thread waiting up to 5 seconds for Direct(1) — MUST NOT block actor!
    let h_wait = handle.clone();
    let waiter = thread::spawn(move || h_wait.wait_ticket(d_out.ticket, Duration::from_secs(5)));
    thread::sleep(Duration::from_millis(15));

    // While waiter is parked in wait_ticket, actor must keep serving AsyncCompute & stats!
    let t0 = Instant::now();
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let c_out = unsafe { handle.submit(QueueRole::AsyncCompute, SubmitWork::new()) }
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(c_out.ticket, QueueTicket::new(QueueRole::AsyncCompute, 1));
    let _ = handle.stats().expect("stats must respond immediately");
    assert!(
        t0.elapsed() < Duration::from_millis(200),
        "wait_ticket blocked the actor thread!"
    );

    // Completing Direct(1) wakes the waiting thread immediately.
    handle
        .mock_complete_queue(QueueRole::Direct, d_out.ticket.value)
        .unwrap();
    assert!(waiter.join().unwrap().unwrap());
}

#[test]
fn console_fence_slot12_word_rewind_and_actor_panic_u64_max_poison() {
    let cfg = SchedulerConfig {
        max_frames: 64,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: Arc::new(AtomicValueMemory::new()),
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let fid = FenceId(12);
    let word = handle.register_fence(fid, 5);
    let word_again = handle.fence_value_word(fid);
    assert!(
        Arc::ptr_eq(&word, &word_again),
        "Console Fence Slot 12 AtomicU64 address must remain stable"
    );
    assert_eq!(word.load(Ordering::Acquire), 5);

    // Advance CPU signal to 10, then virtually rewind to 3 (no `.max()` clamp!).
    handle.signal_fence_cpu(fid, 10).unwrap();
    assert_eq!(word.load(Ordering::Acquire), 10);
    handle.signal_fence_cpu(fid, 3).unwrap();
    assert_eq!(word.load(Ordering::Acquire), 3);

    // Wait for >= 5 must stay HELD after virtual rewind to 3!
    let r_wait = handle.enqueue_fence_wait(QueueRole::Direct, fid, 5).unwrap();
    assert!(
        r_wait
            .wait_timeout(Duration::from_millis(15))
            .unwrap()
            .is_none(),
        "FenceWait(>=5) must remain held after CPU virtual rewind to 3"
    );

    // Signal back to 6 -> opens wait cleanly!
    handle.signal_fence_cpu(fid, 6).unwrap();
    assert_eq!(word.load(Ordering::Acquire), 6);
    let wait_out = r_wait
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("FenceWait opens once signaled >= 5");
    assert_eq!(wait_out.resolution, GateResolution::SatisfiedByCpuPoll);

    // Trigger an unexpected panic inside a callback on the actor thread -> catch_unwind
    // must poison SubmitCredits, set Fence Slot 12 word to u64::MAX, and fail held waiters!
    let mut held_other = SubmitWork::new();
    held_other.entry_gate = Some(GatePredicate::new(
        GpuVa(0x70_0000),
        1,
        GateCompareOp::Never,
        ValueSize::U32,
    ));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_held = unsafe { handle.submit(QueueRole::AsyncCopy, held_other) }.unwrap();
    let _ = handle.enqueue_deferred_callback(
        QueueRole::AsyncCompute,
        Box::new(|| panic!("intentional actor panic test")),
    );

    let err = r_held
        .wait()
        .expect_err("held waiter must fail on actor panic");
    assert!(err.is_device_lost());
    assert!(handle.is_device_lost());
    assert_eq!(
        word.load(Ordering::Acquire),
        FENCE_DEVICE_LOST_VALUE,
        "actor panic must poison Console Fence Slot 12 word to u64::MAX"
    );
    assert!(handle.submit_credits().is_device_lost());
    drop(sched);
}

#[test]
fn non_blocking_submit_followed_by_submit_sparse_preserves_step1_and_bda_step4_ordering() {
    let cfg = SchedulerConfig {
        max_frames: 64,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: Arc::new(AtomicValueMemory::new()),
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let f0 = PhysFrameId(4);
    let mut write_f0 = SubmitWork::new();
    write_f0.touched_frames = smallvec![f0];
    // Fire-and-forget WITHOUT `.wait()` before `submit_sparse`!
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_write = unsafe { handle.submit(QueueRole::Direct, write_f0) }.expect("submit write_f0");

    let mut unbind = SparseBatch::new();
    unbind.push_unbind(
        vk::Buffer::from_raw(0xBEEF),
        SparseRange::new(0, ZERO_PAGE_BYTES),
        None,
        Some(f0),
    );
    // SAFETY: Mock sparse batch is never passed to real Vulkan.
    let r_unbind = unsafe { handle.submit_sparse(unbind) }.expect("submit_sparse unbind");

    let write_out = r_write.wait().expect("write_f0 dispatched");
    let unbind_out = r_unbind.wait().expect("unbind dispatched");
    // Step 1: `submit_sparse` MUST have pumped `write_f0` first and waited on `Direct(1)`!
    assert_eq!(
        unbind_out.waited_on.get(QueueRole::Direct).map(|w| w.ticket),
        Some(write_out.ticket),
        "non-blocking submit + submit_sparse must preserve Step 1 reader/writer wait"
    );

    // Step 4: Subsequent BDA submission with EMPTY `touched_frames` MUST still wait on `(SparseBind, T_unbind)`!
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let bda_out = unsafe { handle.submit(QueueRole::AsyncCompute, SubmitWork::new()) }
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(
        bda_out.waited_on.get(QueueRole::SparseBind).map(|w| w.ticket),
        Some(unbind_out.ticket),
        "empty touched_frames BDA submission must wait on latest_sparse_ticket"
    );
}

#[test]
fn wait_before_signal_fence_and_monotonic_same_queue_handshake() {
    let mem = Arc::new(AtomicValueMemory::new());
    let va_ping = GpuVa(0x60_0000);

    let cfg = SchedulerConfig {
        max_frames: 64,
        gate_config: fast_gate_config(Duration::from_secs(10), Duration::from_secs(10)),
        value_memory: mem.clone(),
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let r_wait = handle
        .enqueue_fence_wait(QueueRole::Direct, FenceId(7), 3)
        .expect("enqueue fence wait");
    assert!(
        r_wait
            .wait_timeout(Duration::from_millis(10))
            .unwrap()
            .is_none()
    );

    let sig_out = handle
        .enqueue_fence_signal(QueueRole::AsyncCopy, FenceId(7), 3)
        .expect("enqueue fence signal")
        .wait()
        .expect("signal dispatched");
    let wait_out = r_wait
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("wait must wake via GPU fence relay");
    assert_eq!(
        wait_out.resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: sig_out.ticket
        }
    );
    assert_eq!(
        wait_out.waited_on.get(QueueRole::AsyncCopy).unwrap().ticket,
        sig_out.ticket
    );

    let mut handshake = SubmitWork::new();
    handshake.entry_gate = Some(GatePredicate::new(
        va_ping,
        1,
        GateCompareOp::GreaterOrEqual,
        ValueSize::U64,
    ));
    handshake.writes.push(WriteValueSpec {
        va: va_ping,
        value: 2,
        size: ValueSize::U64,
        flags: WriteValueFlags::Immediate,
    });
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_hs = unsafe { handle.submit(QueueRole::Direct, handshake) }.expect("submit handshake");
    assert!(
        r_hs.wait_timeout(Duration::from_millis(20))
            .unwrap()
            .is_none()
    );

    mem.store_u64(va_ping, 1);
    let hs_out = r_hs
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("handshake must open once CPU writes 1");
    assert_eq!(hs_out.resolution, GateResolution::SatisfiedByCpuPoll);

    let stats = handle.stats().expect("stats");
    assert_eq!(stats.gates.cycle_releases, 0);
    assert_eq!(stats.gates.quiescence_heuristic_releases, 0);
}

#[test]
fn wait_ticket_and_wait_idle_accept_duration_max_without_panicking() {
    let sched = QueueScheduler::spawn_mock(SchedulerConfig {
        max_frames: 16,
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    })
    .expect("spawn mock");
    let handle = sched.handle();

    // Idle scheduler: Duration::MAX must not overflow `Instant::now() + timeout`.
    assert!(handle.wait_idle(Duration::MAX).expect("wait_idle"));

    // Submit one mock ticket and retire it asynchronously while caller waits with Duration::MAX.
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let out = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }
        .expect("submit")
        .wait()
        .expect("dispatch");
    let h2 = handle.clone();
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(10));
        h2.mock_complete_queue(QueueRole::Direct, out.ticket.value)
            .expect("complete");
    });
    assert!(
        handle
            .wait_ticket(out.ticket, Duration::MAX)
            .expect("wait_ticket")
    );
    t.join().expect("join");
    assert!(handle.wait_idle(Duration::MAX).expect("wait_idle"));
}

#[test]
fn fence_registry_store_vs_poison_has_no_toctou_unpoison() {
    use vk_scheduler::FenceRegistry;

    for iter in 0..64u64 {
        let reg = Arc::new(FenceRegistry::new());
        let fid = FenceId(iter + 1);
        let word = reg.register(fid, 0);

        let reg_writer = Arc::clone(&reg);
        let writer = thread::spawn(move || {
            for v in 1..256u64 {
                reg_writer.store(fid, v);
            }
        });
        thread::yield_now();
        reg.poison_all_device_lost();
        writer.join().expect("writer join");

        // Once poisoned, NO concurrent `store` may have overwritten `FENCE_DEVICE_LOST_VALUE`.
        assert_eq!(word.load(Ordering::Acquire), FENCE_DEVICE_LOST_VALUE);
        assert_eq!(reg.load(fid), FENCE_DEVICE_LOST_VALUE);
    }
}

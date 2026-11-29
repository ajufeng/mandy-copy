//! Wave 2B tests for `vk-scheduler`:
//! - Blocking `SubmitGate` (500 ms simulated driver lock) on Queue A NEVER blocking L0
//!   `QueueScheduler`, synchronous CPU fence signals, `FenceRegistry::fence_value_word`,
//!   `QueryStats`, or submissions to Queue B.
//! - Physical queue deduplication & per-owner `ThreadId` isolation.
//! - Owner-thread `catch_unwind` panic -> `DeviceLost` + Console Fence Slot 12 (`u64::MAX`)
//!   poison + waking all pending callers.
//! - Bounded depth-2 handoff channel backpressure + FIFO drain.
//! - Held batch failing at release still allowing downstream `FenceSignal` to execute cleanly.
//! - Optional retail `ValueWaitBudgetConfig` end-to-end through `QueueScheduler`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use smallvec::smallvec;
use vk_backend::QueueRole;
use vk_cmd_ir::{GpuVa, ValueSize};
use vk_memory::PhysFrameId;
use vk_scheduler::{
    AtomicValueMemory, FENCE_DEVICE_LOST_VALUE, FenceId, GateCompareOp, GateConfig, GatePredicate,
    GateResolution, QUEUE_OWNER_HANDOFF_DEPTH, QueueScheduler, QueueTicket, SchedulerConfig,
    SubmitGate, SubmitGateGuard, SubmitWork, UnmetReleaseReason, ValueWaitBudgetConfig,
};

/// `SubmitGate` that blocks ONLY when entered on a specific target `ThreadId` (e.g. Queue A's
/// physical owner), allowing all other physical queue owners through immediately.
struct TargetedSleepGate {
    target_tid: Mutex<Option<ThreadId>>,
    sleep_duration: Duration,
    entered: Mutex<bool>,
    entered_cv: Condvar,
    enter_count: AtomicUsize,
}

impl TargetedSleepGate {
    fn new(sleep_duration: Duration) -> Self {
        Self {
            target_tid: Mutex::new(None),
            sleep_duration,
            entered: Mutex::new(false),
            entered_cv: Condvar::new(),
            enter_count: AtomicUsize::new(0),
        }
    }

    fn set_target(&self, tid: ThreadId) {
        *self.target_tid.lock() = Some(tid);
    }

    fn wait_until_entered(&self, timeout: Duration) -> bool {
        let mut g = self.entered.lock();
        if *g {
            return true;
        }
        let _ = self.entered_cv.wait_for(&mut g, timeout);
        *g
    }
}

impl SubmitGate for TargetedSleepGate {
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        self.enter_count.fetch_add(1, Ordering::AcqRel);
        let is_target = *self.target_tid.lock() == Some(thread::current().id());
        if is_target {
            {
                let mut g = self.entered.lock();
                *g = true;
                self.entered_cv.notify_all();
            }
            thread::sleep(self.sleep_duration);
        }
        SubmitGateGuard::noop()
    }
}

/// Deterministic Condvar-controlled `SubmitGate` holding the first submit on a target owner
/// until explicitly released (zero timing flakiness for bounded backpressure tests).
struct LatchSubmitGate {
    target_tid: Mutex<Option<ThreadId>>,
    state: Mutex<(bool, bool)>, // (entered, released)
    cv: Condvar,
}

impl LatchSubmitGate {
    fn new() -> Self {
        Self {
            target_tid: Mutex::new(None),
            state: Mutex::new((false, false)),
            cv: Condvar::new(),
        }
    }

    fn set_target(&self, tid: ThreadId) {
        *self.target_tid.lock() = Some(tid);
    }

    fn wait_entered(&self, timeout: Duration) -> bool {
        let mut s = self.state.lock();
        if s.0 {
            return true;
        }
        let _ = self.cv.wait_for(&mut s, timeout);
        s.0
    }

    fn release(&self) {
        let mut s = self.state.lock();
        s.1 = true;
        self.cv.notify_all();
    }
}

impl SubmitGate for LatchSubmitGate {
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        if *self.target_tid.lock() == Some(thread::current().id()) {
            let mut s = self.state.lock();
            if !s.1 {
                s.0 = true;
                self.cv.notify_all();
                while !s.1 {
                    self.cv.wait(&mut s);
                }
            }
        }
        SubmitGateGuard::noop()
    }
}

struct PanicOnceSubmitGate {
    armed: AtomicBool,
}

impl SubmitGate for PanicOnceSubmitGate {
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        if self.armed.swap(false, Ordering::AcqRel) {
            panic!("intentional SubmitGate panic on physical queue owner");
        }
        SubmitGateGuard::noop()
    }
}

#[test]
fn blocking_submit_gate_500ms_on_queue_a_never_blocks_l0_fences_stats_or_queue_b() {
    let gate = Arc::new(TargetedSleepGate::new(Duration::from_millis(500)));
    let cfg = SchedulerConfig {
        max_frames: 64,
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    }
    .with_submit_gate(gate.clone());

    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let direct_tid = handle
        .queue_owner_thread_id(QueueRole::Direct)
        .expect("Direct owner ThreadId");
    let compute_tid = handle
        .queue_owner_thread_id(QueueRole::AsyncCompute)
        .expect("AsyncCompute owner ThreadId");
    assert_ne!(
        direct_tid, compute_tid,
        "Direct and AsyncCompute must have distinct owner threads"
    );
    gate.set_target(direct_tid);

    let fid = FenceId(42);
    let fence_word = handle.register_fence(fid, 1);

    // 1. Submit A1 on Direct -> blocks inside SubmitGate for 500 ms on Direct's owner thread.
    let t_submit = Instant::now();
    // SAFETY: Mock scheduler carries zero raw Vulkan handles.
    let r_a1 = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }.expect("submit A1");
    assert!(
        gate.wait_until_entered(Duration::from_secs(2)),
        "Direct owner thread must enter SubmitGate promptly"
    );

    // 2. WHILE Direct owner is blocked for 500 ms inside SubmitGate:
    //    - Synchronous CPU fence signal + FenceRegistry::fence_value_word update
    //    - FenceWait on AsyncCompute woken by that CPU signal
    //    - QueryStats (`handle.stats()`)
    //    - Fresh work submission B1 on AsyncCompute
    //    ALL must complete immediately (well under 200 ms, while A1 is still blocked)!
    let t_nonblocking = Instant::now();

    let r_wait = handle
        .enqueue_fence_wait(QueueRole::AsyncCompute, fid, 77)
        .expect("enqueue fence wait");
    handle
        .signal_fence_cpu(fid, 77)
        .expect("signal_fence_cpu while Direct is blocked");
    assert_eq!(fence_word.load(Ordering::Acquire), 77);
    assert_eq!(handle.fence_value_word(fid).load(Ordering::Acquire), 77);

    let wait_out = r_wait
        .wait_timeout(Duration::from_millis(200))
        .expect("poll fence wait")
        .expect("AsyncCompute FenceWait must dispatch while Direct is blocked in SubmitGate");
    assert_eq!(wait_out.ticket.role, QueueRole::AsyncCompute);

    let stats = handle.stats().expect("QueryStats while Direct is blocked");
    assert!(stats.total_work_submits >= 1);

    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let b1_out = unsafe { handle.submit(QueueRole::AsyncCompute, SubmitWork::new()) }
        .expect("submit B1")
        .wait_timeout(Duration::from_millis(200))
        .expect("poll B1")
        .expect("Queue B submit must complete while Queue A is blocked in SubmitGate");
    assert_eq!(b1_out.ticket.role, QueueRole::AsyncCompute);

    assert!(
        t_nonblocking.elapsed() < Duration::from_millis(250),
        "L0 actor, FenceCpuSignal, QueryStats, and Queue B took {:?} (blocked on Queue A!)",
        t_nonblocking.elapsed()
    );
    assert!(
        r_a1.try_recv().expect("try_recv A1").is_none(),
        "A1 should still be inside its 500 ms SubmitGate hold"
    );

    // 3. After ~500 ms, A1 finishes cleanly!
    let a1_out = r_a1
        .wait_timeout(Duration::from_secs(2))
        .expect("wait A1")
        .expect("A1 must complete after SubmitGate hold ends");
    assert_eq!(a1_out.ticket, QueueTicket::new(QueueRole::Direct, 1));
    assert!(t_submit.elapsed() >= Duration::from_millis(450));

    sched.shutdown();
}

#[test]
fn physical_queue_deduplication_and_owner_thread_id_isolation() {
    // Share physical group 0 across Direct, SparseBind, and Present; dedicate groups 1 and 2
    // to AsyncCompute and AsyncCopy -> exactly 3 physical owner threads!
    let cfg = SchedulerConfig {
        max_frames: 64,
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    }
    .with_mock_physical_queue_groups([0, 1, 2, 0, 0]);

    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    assert_eq!(handle.queue_owner_count(), 3);
    let direct_tid = handle.queue_owner_thread_id(QueueRole::Direct).unwrap();
    let compute_tid = handle
        .queue_owner_thread_id(QueueRole::AsyncCompute)
        .unwrap();
    let copy_tid = handle.queue_owner_thread_id(QueueRole::AsyncCopy).unwrap();
    let sparse_tid = handle.queue_owner_thread_id(QueueRole::SparseBind).unwrap();
    let present_tid = handle.queue_owner_thread_id(QueueRole::Present).unwrap();

    assert_eq!(direct_tid, sparse_tid);
    assert_eq!(direct_tid, present_tid);
    assert_ne!(direct_tid, compute_tid);
    assert_ne!(direct_tid, copy_tid);
    assert_ne!(compute_tid, copy_tid);

    let caller_tid = thread::current().id();
    for (role, expected_tid) in [
        (QueueRole::Direct, direct_tid),
        (QueueRole::Present, present_tid),
        (QueueRole::AsyncCompute, compute_tid),
        (QueueRole::AsyncCopy, copy_tid),
    ] {
        let observed = Arc::new(Mutex::new(None::<ThreadId>));
        let obs_clone = Arc::clone(&observed);
        let mut work = SubmitWork::new();
        work.on_dispatched = Some(Box::new(move |_ticket, _waits, _res| {
            *obs_clone.lock() = Some(thread::current().id());
        }));
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        unsafe { handle.submit(role, work) }
            .expect("submit")
            .wait()
            .expect("dispatched");
        let ran_on = observed.lock().expect("callback ran");
        assert_eq!(ran_on, expected_tid, "role {role:?} ran on wrong owner thread");
        assert_ne!(ran_on, caller_tid);
    }
}

#[test]
fn owner_thread_panic_poisons_device_lost_and_u64_max_fences_and_wakes_waiters() {
    let gate = Arc::new(PanicOnceSubmitGate {
        armed: AtomicBool::new(true),
    });
    let cfg = SchedulerConfig {
        max_frames: 64,
        gate_config: GateConfig {
            stall_timeout: Duration::from_secs(60),
            present_blocked_grace: Duration::from_secs(60),
            ..GateConfig::default()
        },
        value_memory: Arc::new(AtomicValueMemory::new()),
        ..SchedulerConfig::default()
    }
    .with_submit_gate(gate);

    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let w1 = handle.register_fence(FenceId(10), 5);
    let w2 = handle.register_fence(FenceId(20), 99);

    // Park a held gate on AsyncCopy to verify owner panic wakes held L0 waiters too.
    let mut held = SubmitWork::new();
    held.entry_gate = Some(GatePredicate::new(
        GpuVa(0x88_0000),
        1,
        GateCompareOp::Never,
        ValueSize::U32,
    ));
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_held = unsafe { handle.submit(QueueRole::AsyncCopy, held) }.expect("submit held");
    assert!(
        r_held
            .wait_timeout(Duration::from_millis(15))
            .unwrap()
            .is_none()
    );

    // Submit on Direct -> triggers panic inside SubmitGate on Direct's owner thread!
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_panic =
        unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }.expect("submit panic");

    let err_panic = r_panic
        .wait_timeout(Duration::from_secs(2))
        .expect_err("panicking job receipt must fail with DeviceLost");
    assert!(err_panic.is_device_lost());

    let err_held = r_held
        .wait_timeout(Duration::from_secs(2))
        .expect_err("held L0 gate must fail with DeviceLost after owner panic");
    assert!(err_held.is_device_lost());

    assert!(handle.is_device_lost());
    assert!(handle.submit_credits().is_device_lost());
    assert_eq!(w1.load(Ordering::Acquire), FENCE_DEVICE_LOST_VALUE);
    assert_eq!(w2.load(Ordering::Acquire), FENCE_DEVICE_LOST_VALUE);

    let t0 = Instant::now();
    sched.shutdown();
    assert!(t0.elapsed() < Duration::from_secs(1));
}

#[test]
fn bounded_handoff_depth2_backpressure_keeps_l0_nonblocking_and_drains_fifo() {
    assert_eq!(QUEUE_OWNER_HANDOFF_DEPTH, 2);

    let gate = Arc::new(LatchSubmitGate::new());
    let cfg = SchedulerConfig {
        max_frames: 64,
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    }
    .with_submit_gate(gate.clone());

    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let direct_tid = handle.queue_owner_thread_id(QueueRole::Direct).unwrap();
    gate.set_target(direct_tid);

    // 1. Submit A1 -> owner pops A1 from bounded(2) channel and parks inside LatchSubmitGate.
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let mut receipts = vec![unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }.unwrap()];
    assert!(
        gate.wait_entered(Duration::from_secs(2)),
        "A1 must enter LatchSubmitGate"
    );

    // 2. Submit 5 more batches on Direct: 2 fill the bounded(2) handoff channel and >= 3 trigger
    //    non-blocking L0 backlog backpressure!
    for _ in 0..5 {
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        receipts.push(unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }.unwrap());
    }

    // 3. QueryStats & Queue B MUST still respond immediately while Direct's handoff is saturated!
    let t0 = Instant::now();
    let stats = handle.stats().expect("stats under backpressure");
    assert!(
        handle.owner_backpressure_events() >= 3,
        "expected >= 3 bounded(2) backpressure events, got {}",
        handle.owner_backpressure_events()
    );
    assert!(stats.pending_ops >= 3);

    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let b_out = unsafe { handle.submit(QueueRole::AsyncCompute, SubmitWork::new()) }
        .expect("submit Queue B")
        .wait_timeout(Duration::from_millis(200))
        .expect("poll B")
        .expect("Queue B must complete while Direct's depth-2 handoff is full");
    assert_eq!(b_out.ticket, QueueTicket::new(QueueRole::AsyncCompute, 1));
    assert!(t0.elapsed() < Duration::from_millis(250));

    // 4. Release the gate -> all 6 Direct submissions drain in strict FIFO monotonic order!
    gate.release();
    for (idx, r) in receipts.into_iter().enumerate() {
        let out = r
            .wait_timeout(Duration::from_secs(2))
            .expect("wait Direct")
            .expect("Direct batch dispatched");
        assert_eq!(
            out.ticket,
            QueueTicket::new(QueueRole::Direct, (idx + 1) as u64)
        );
    }
}

#[test]
fn held_batch_failure_at_release_allows_downstream_fence_signal_to_proceed() {
    let mem = Arc::new(AtomicValueMemory::new());
    let gate_va = GpuVa(0x95_0000);
    let cfg = SchedulerConfig {
        max_frames: 16,
        gate_config: GateConfig {
            stall_timeout: Duration::from_secs(10),
            present_blocked_grace: Duration::from_secs(10),
            ..GateConfig::default()
        },
        value_memory: mem.clone(),
        mock_auto_retire: false,
        ..SchedulerConfig::default()
    };

    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let fid = FenceId(77);
    let word = handle.register_fence(fid, 0);

    // Enqueue a held batch with an out-of-bounds PhysFrameId so it FAILS when its gate opens!
    let mut bad_work = SubmitWork::new();
    bad_work.entry_gate = Some(GatePredicate::new(
        gate_va,
        1,
        GateCompareOp::Equal,
        ValueSize::U32,
    ));
    bad_work.touched_frames = smallvec![PhysFrameId(999)];
    // SAFETY: Mock submission carries zero raw Vulkan handles.
    let r_bad = unsafe { handle.submit(QueueRole::Direct, bad_work) }.expect("submit bad");

    // Enqueue a downstream FenceSignal behind the failing held batch, plus a cross-queue waiter!
    let r_sig = handle
        .enqueue_fence_signal(QueueRole::Direct, fid, 1)
        .expect("enqueue signal");
    let r_wait = handle
        .enqueue_fence_wait(QueueRole::AsyncCompute, fid, 1)
        .expect("enqueue wait");

    // Open gate -> `bad_work` fails cleanly, downstream `FenceSignal` STILL runs & unblocks waiter!
    mem.store_u32(gate_va, 1);
    assert!(
        r_bad
            .wait_timeout(Duration::from_secs(2))
            .expect_err("out-of-bounds frame must fail at release")
            .to_string()
            .contains("out of bounds")
    );

    let sig_out = r_sig
        .wait_timeout(Duration::from_secs(2))
        .expect("poll sig")
        .expect("downstream FenceSignal must still dispatch after held batch failure");
    let wait_out = r_wait
        .wait_timeout(Duration::from_secs(2))
        .expect("poll wait")
        .expect("cross-queue FenceWait must not hang");
    assert_eq!(
        wait_out.resolution,
        GateResolution::SatisfiedByGpuRelay {
            writer_ticket: sig_out.ticket
        }
    );

    handle
        .mock_complete_queue(QueueRole::Direct, sig_out.ticket.value)
        .expect("complete Direct");
    let _ = handle.stats().expect("pump completion");
    assert_eq!(word.load(Ordering::Acquire), 1);
}

#[test]
fn retail_value_wait_budget_end_to_end_demotion_and_late_meet_restoration() {
    let mem = Arc::new(AtomicValueMemory::new());
    let va = GpuVa(0xA0_0000);
    let budget = ValueWaitBudgetConfig {
        idle_budget: Duration::from_millis(35),
        max_pause_duration: Duration::from_millis(200),
        demote_after_timeouts: 2,
        demoted_budget: Duration::ZERO,
        restore_on_late_meet: true,
    };
    let cfg = SchedulerConfig {
        max_frames: 32,
        gate_config: GateConfig {
            stall_timeout: Duration::from_secs(60),
            present_blocked_grace: Duration::from_secs(60),
            poll_interval_min: Duration::from_micros(200),
            poll_interval_max: Duration::from_millis(2),
            ..GateConfig::default()
        }
        .with_value_wait_budget(budget),
        value_memory: mem.clone(),
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    };

    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let submit_wait = |expected: u64| {
        let mut w = SubmitWork::new();
        w.entry_gate = Some(GatePredicate::new(
            va,
            expected,
            GateCompareOp::Equal,
            ValueSize::U32,
        ));
        // SAFETY: Mock submission carries zero raw Vulkan handles.
        unsafe { handle.submit(QueueRole::Direct, w) }.expect("submit wait")
    };

    // Timeout #1: not yet demoted.
    let out1 = submit_wait(5)
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("timeout #1");
    assert!(matches!(
        out1.resolution,
        GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget { demoted: false, .. })
    ));

    // Timeout #2: triggers demotion.
    let out2 = submit_wait(5)
        .wait_timeout(Duration::from_secs(2))
        .unwrap()
        .expect("timeout #2");
    assert!(matches!(
        out2.resolution,
        GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget { demoted: true, .. })
    ));

    // Late meet: value 5 arrives in memory -> next pump restores full idle_budget!
    mem.store_u32(va, 5);
    handle.wake_pump().unwrap();
    let stats = handle.stats().unwrap();
    assert_eq!(stats.gates.budget_demotions, 1);
    assert_eq!(stats.gates.budget_restorations, 1);
    assert_eq!(stats.gates.value_wait_budget_releases, 2);
}

/// Regression test for MUST-FIX #1: when GPU / mock `auto_retire` retires a `FenceSignal`
/// ticket before L0 processes `OwnerJobDone` (and L0 runs `poll_completions_only` in between),
/// Console Fence Slot 12 must STILL immediately promote to the signaled value.
#[test]
fn fence_signal_promoted_even_when_gpu_retires_before_owner_job_done() {
    let cfg = SchedulerConfig {
        max_frames: 32,
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
    let handle = sched.handle();

    let fid = FenceId(313);
    let word = handle.register_fence(fid, 0);

    // Hammer concurrent `stats()` (which invokes `poll_completions_only()` on L0) while
    // issuing 64 auto-retiring GPU `FenceSignal`s on Direct.
    let stop = Arc::new(AtomicBool::new(false));
    let stop_poller = Arc::clone(&stop);
    let h_poller = handle.clone();
    let poller = thread::spawn(move || {
        while !stop_poller.load(Ordering::Acquire) {
            let _ = h_poller.stats();
        }
    });

    for v in 1..=64u64 {
        let receipt = handle
            .enqueue_fence_signal(QueueRole::Direct, fid, v)
            .expect("enqueue fence signal");
        let _out = receipt
            .wait_timeout(Duration::from_secs(2))
            .expect("poll")
            .expect("dispatched");
        // Kick one pump/stats round-trip if not already promoted in `handle_owner_job_done`.
        let _ = handle.stats().expect("stats");
        assert_eq!(
            word.load(Ordering::Acquire),
            v,
            "Console Fence Slot 12 word stuck at value < {v} after auto-retired FenceSignal"
        );
    }

    stop.store(true, Ordering::Release);
    poller.join().expect("poller join");
    sched.shutdown();
}

/// Regression test for MUST-FIX #2: under default `GateConfig::default().with_value_wait_budget(...)`
/// (`stall_timeout = 2 s`, `max_pause_duration = 2 s`, `idle_budget = 200 ms`), pausing 2.0 s
/// while `!gpu_idle` must NOT let step `(c')` `StallWatchdog` steal the 200 ms idle budget!
#[test]
fn default_stall_timeout_does_not_steal_value_wait_budget_after_pause() {
    use smallvec::SmallVec;
    use vk_scheduler::{GateEngine, GateOpKind};

    let mem = AtomicValueMemory::new();
    let va = GpuVa(0xB0_0000);
    let cfg = GateConfig::default().with_value_wait_budget(ValueWaitBudgetConfig::default());
    let mut engine = GateEngine::new(cfg);
    let t0 = Instant::now();

    engine.enqueue(
        QueueRole::Direct,
        GateOpKind::Work {
            gate: Some(GatePredicate::new(
                va,
                42,
                GateCompareOp::Equal,
                ValueSize::U32,
            )),
            writes: SmallVec::new(),
            payload: 1u32,
        },
    );

    // Block at t0, then stay paused (`!gpu_idle`) for the full 2.0 s pause cap.
    assert!(engine.pump(t0, &mem, false).is_empty());
    assert!(engine.pump(t0 + Duration::from_secs(2), &mem, false).is_empty());

    // At 2.05 s (`gpu_idle = true`): wall clock >= 2.0 s `stall_timeout`, but idle_elapsed is
    // only 50 ms (< 200 ms) — MUST NOT be killed prematurely by `StallWatchdog`!
    assert!(
        engine
            .pump(t0 + Duration::from_millis(2050), &mem, true)
            .is_empty(),
        "StallWatchdog must not steal WaitValue gate's 200 ms idle budget"
    );
    assert!(
        engine
            .pump(t0 + Duration::from_millis(2199), &mem, true)
            .is_empty()
    );

    // At 2.20 s (`idle_elapsed == 200 ms`): releases cleanly via `ValueWaitBudget`!
    let ready = engine.pump(t0 + Duration::from_millis(2200), &mem, true);
    assert_eq!(ready.len(), 1);
    assert!(matches!(
        ready[0].resolution,
        GateResolution::ReleasedUnmet(UnmetReleaseReason::ValueWaitBudget { .. })
    ));
    assert_eq!(engine.stats().watchdog_releases, 0);
    assert_eq!(engine.stats().value_wait_budget_releases, 1);

    // Non-budget `FenceWait` under the same config STILL uses `StallWatchdog` at 2.0 s.
    let tf = t0 + Duration::from_secs(5);
    engine.enqueue(
        QueueRole::AsyncCompute,
        GateOpKind::FenceWait {
            fence_id: FenceId(88),
            value: 1,
            payload: 2u32,
        },
    );
    assert!(engine.pump(tf, &mem, true).is_empty());
    let fence_ready = engine.pump(tf + Duration::from_secs(2), &mem, true);
    assert_eq!(fence_ready.len(), 1);
    assert!(matches!(
        fence_ready[0].resolution,
        GateResolution::ReleasedUnmet(UnmetReleaseReason::StallWatchdog { .. })
    ));
    assert_eq!(engine.stats().watchdog_releases, 1);
}

/// Regression test for SHOULD-FIX #5 & #6: flooding submissions across an owner-thread panic
/// must NEVER mask `DeviceLost` as `Shutdown` on `SubmissionReceipt` disconnect or strand
/// trailing backlog items.
#[test]
fn owner_panic_under_flood_reports_device_lost_never_shutdown() {
    for iter in 0..8usize {
        let gate = Arc::new(PanicOnceSubmitGate {
            armed: AtomicBool::new(true),
        });
        let cfg = SchedulerConfig {
            max_frames: 32,
            ..SchedulerConfig::default()
        }
        .with_submit_gate(gate);
        let sched = QueueScheduler::spawn_mock(cfg).expect("spawn mock");
        let handle = sched.handle();

        let mut receipts = Vec::new();
        for _ in 0..16 {
            // SAFETY: Mock submission carries zero raw Vulkan handles.
            match unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) } {
                Ok(r) => receipts.push(r),
                Err(err) => {
                    assert!(
                        err.is_device_lost(),
                        "iter {iter}: submit error after owner panic must be DeviceLost, got {err:?}"
                    );
                }
            }
        }

        for r in receipts {
            let err = r
                .wait_timeout(Duration::from_secs(2))
                .expect_err("all receipts on panicking owner must fail");
            assert!(
                err.is_device_lost(),
                "iter {iter}: receipt must report DeviceLost (never masked as Shutdown), got {err:?}"
            );
        }
        assert!(handle.is_device_lost());
        sched.shutdown();
    }
}

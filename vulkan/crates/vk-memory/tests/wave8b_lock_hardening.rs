//! Wave 8B hardening tests for `vk-memory::lock`:
//! - Linux `HostSrwLock` `SYS_futex` (`FUTEX_WAIT_PRIVATE` / `FUTEX_WAKE_PRIVATE`) heavy
//!   contention mutual exclusion, progress/fairness, and zero lost wakeups.
//! - Lock-order enforcement with out-of-order guard drops and nested `VehContextGuard` scopes.
//! - Async-signal-safe `VehContextGuard` + debug lock-order tracker under real POSIX signal
//!   reentrancy (`SIGUSR1` interrupting live `enter`/`exit` loops in debug builds).

#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use vk_memory::{
    HostSrwLock, LEVEL_ADDRESS_SPACE, LEVEL_RESOURCE_REGISTRY, LEVEL_SUBMIT_SNAPSHOT, LeveledLock,
    LeveledRwLock, ProtectStripeLock, VehContextGuard, debug_held_l6_lock_count,
    debug_held_lock_count, is_in_veh_context,
};

#[test]
fn host_srw_lock_futex_contended_mutual_exclusion_and_fairness() {
    const THREADS: usize = 8;
    const ITERS_PER_THREAD: usize = 60;

    let lock = Arc::new(ProtectStripeLock::new(7, 0u64));
    let active_holders = Arc::new(AtomicUsize::new(0));
    let per_thread_counts: Arc<Vec<AtomicUsize>> =
        Arc::new((0..THREADS).map(|_| AtomicUsize::new(0)).collect());
    let start = Arc::new(Barrier::new(THREADS));

    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let lock = Arc::clone(&lock);
        let active = Arc::clone(&active_holders);
        let counts = Arc::clone(&per_thread_counts);
        let start = Arc::clone(&start);
        handles.push(thread::spawn(move || {
            start.wait();
            for iter in 0..ITERS_PER_THREAD {
                let mut guard = lock.lock();
                let prev = active.fetch_add(1, Ordering::AcqRel);
                assert_eq!(prev, 0, "mutual exclusion violated on HostSrwLock");
                *guard += 1;
                counts[tid].fetch_add(1, Ordering::Relaxed);
                // Hold long enough on every 5th iteration to force waiters past SPIN_LIMIT
                // into `FUTEX_WAIT_PRIVATE` sleep and `FUTEX_WAKE_PRIVATE` wakeup.
                if (iter + tid) % 5 == 0 {
                    thread::sleep(Duration::from_micros(150));
                }
                let prev_end = active.fetch_sub(1, Ordering::AcqRel);
                assert_eq!(prev_end, 1, "active holder count corrupted");
            }
            assert_eq!(debug_held_lock_count(), 0);
        }));
    }

    for h in handles {
        h.join().expect("contended worker thread panicked");
    }

    assert_eq!(*lock.lock(), (THREADS * ITERS_PER_THREAD) as u64);
    for (tid, c) in per_thread_counts.iter().enumerate() {
        assert_eq!(
            c.load(Ordering::Relaxed),
            ITERS_PER_THREAD,
            "thread {tid} starved under futex contention"
        );
    }
}

#[test]
fn host_srw_lock_raw_try_lock_and_wakeup_under_burst_waiters() {
    let raw = Arc::new(HostSrwLock::new());
    let acquired_count = Arc::new(AtomicU64::new(0));
    let ready = Arc::new(Barrier::new(5));

    // Hold lock before spawning waiters so all 4 waiters park on futex.
    assert!(raw.try_lock_raw());
    assert!(!raw.try_lock_raw());

    let mut waiters = Vec::new();
    for _ in 0..4 {
        let raw = Arc::clone(&raw);
        let acquired_count = Arc::clone(&acquired_count);
        let ready = Arc::clone(&ready);
        waiters.push(thread::spawn(move || {
            ready.wait();
            raw.lock_raw();
            acquired_count.fetch_add(1, Ordering::AcqRel);
            // SAFETY: Just acquired `raw` via `lock_raw`.
            unsafe { raw.unlock_raw() };
        }));
    }

    ready.wait();
    // Give waiters time to exhaust spin iterations and park in `FUTEX_WAIT_PRIVATE`.
    thread::sleep(Duration::from_millis(15));
    assert_eq!(acquired_count.load(Ordering::Acquire), 0);

    // SAFETY: Current thread acquired `raw` via `try_lock_raw`.
    unsafe { raw.unlock_raw() };

    for w in waiters {
        w.join().expect("futex waiter panicked");
    }
    assert_eq!(acquired_count.load(Ordering::Acquire), 4);
    assert!(raw.try_lock_raw());
    // SAFETY: Current thread acquired `raw` via `try_lock_raw`.
    unsafe { raw.unlock_raw() };
}

#[test]
fn out_of_order_guard_drops_and_nested_veh_contexts_preserve_exact_tracker_state() {
    let l3 = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(3);
    let l4 = LeveledLock::<LEVEL_RESOURCE_REGISTRY, u32>::new(4);
    let l5 = LeveledRwLock::<LEVEL_ADDRESS_SPACE, u32>::new(5);
    let s1 = ProtectStripeLock::new(1, 10u32);
    let s9 = ProtectStripeLock::new(9, 20u32);
    let s20 = ProtectStripeLock::new(20, 30u32);

    let g3 = l3.lock();
    let g4 = l4.lock();
    let g5 = l5.read();
    let gs1 = s1.lock();
    let gs9 = s9.lock();
    #[cfg(debug_assertions)]
    {
        assert_eq!(debug_held_lock_count(), 5);
        assert_eq!(debug_held_l6_lock_count(), 2);
    }

    // Drop middle guards out of LIFO order and verify remaining slots stay intact.
    drop(g4);
    drop(gs1);
    #[cfg(debug_assertions)]
    {
        assert_eq!(debug_held_lock_count(), 3);
        assert_eq!(debug_held_l6_lock_count(), 1);
    }

    // Nested VEH context entering while L3/L5/L6(9) are held can still acquire higher L6(20).
    {
        let _veh_outer = VehContextGuard::enter_with_abort(false);
        assert!(is_in_veh_context());
        {
            let _veh_inner = VehContextGuard::enter();
            assert!(is_in_veh_context());
            let _gs20 = s20.lock();
            #[cfg(debug_assertions)]
            assert_eq!(debug_held_l6_lock_count(), 2);
        }
        assert!(is_in_veh_context());
    }
    assert!(!is_in_veh_context());

    drop(gs9);
    drop(g5);
    drop(g3);
    assert_eq!(debug_held_lock_count(), 0);
    assert_eq!(debug_held_l6_lock_count(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn debug_tracker_and_veh_guard_are_async_signal_reentrant_on_linux() {
    static SIGNAL_STRIPE: ProtectStripeLock<u64> = ProtectStripeLock::new(63, 0);
    static SIGNAL_HITS: AtomicU64 = AtomicU64::new(0);

    extern "C" fn handle_sigusr1(_sig: libc::c_int) {
        let _veh = VehContextGuard::enter();
        let mut guard = SIGNAL_STRIPE.lock();
        *guard += 1;
        SIGNAL_HITS.fetch_add(1, Ordering::Relaxed);
    }

    struct SigUsr1Guard {
        prev: libc::sigaction,
    }
    impl Drop for SigUsr1Guard {
        fn drop(&mut self) {
            // SAFETY: Restoring the original `SIGUSR1` action captured at installation.
            unsafe {
                libc::sigaction(libc::SIGUSR1, &self.prev, std::ptr::null_mut());
            }
        }
    }

    // SAFETY: `libc::sigaction` is a C POD struct where all-zero is a valid initial state.
    let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
    sa.sa_sigaction = handle_sigusr1 as *const () as usize;
    sa.sa_flags = libc::SA_RESTART;
    // SAFETY: `libc::sigaction` is a C POD struct where all-zero is a valid initial state.
    let mut prev: libc::sigaction = unsafe { std::mem::zeroed() };
    // SAFETY: Valid `sigaction` struct with async-signal-safe handler using only atomic TLS
    // slots and futex-backed `ProtectStripeLock`.
    let rc = unsafe { libc::sigaction(libc::SIGUSR1, &sa, &mut prev) };
    assert_eq!(rc, 0, "sigaction(SIGUSR1) failed");
    let _restore = SigUsr1Guard { prev };

    let hits_before = SIGNAL_HITS.load(Ordering::Relaxed);
    let stop = Arc::new(AtomicBool::new(false));
    let target_tid = Arc::new(AtomicU64::new(0));
    let worker_ready = Arc::new(Barrier::new(2));

    let stop_w = Arc::clone(&stop);
    let tid_w = Arc::clone(&target_tid);
    let ready_w = Arc::clone(&worker_ready);

    let worker = thread::spawn(move || {
        // SAFETY: `pthread_self()` returns the current thread's `pthread_t`.
        let self_tid = unsafe { libc::pthread_self() } as u64;
        tid_w.store(self_tid, Ordering::Release);
        ready_w.wait();

        let l3 = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(0);
        let l5 = LeveledRwLock::<LEVEL_ADDRESS_SPACE, u32>::new(0);
        let s4 = ProtectStripeLock::new(4, 0u32);

        while !stop_w.load(Ordering::Acquire) {
            let mut g3 = l3.lock();
            *g3 = g3.wrapping_add(1);
            let _g5 = l5.read();
            let mut gs4 = s4.lock();
            *gs4 = gs4.wrapping_add(1);
            drop(gs4);
            drop(_g5);
            drop(g3);
        }
        assert_eq!(debug_held_lock_count(), 0);
        assert_eq!(debug_held_l6_lock_count(), 0);
        assert!(!is_in_veh_context());
    });

    worker_ready.wait();
    let pthread_id = target_tid.load(Ordering::Acquire) as libc::pthread_t;
    for _ in 0..200 {
        // SAFETY: `pthread_id` is alive until `stop` is stored and `worker.join()` completes.
        unsafe {
            libc::pthread_kill(pthread_id, libc::SIGUSR1);
        }
        thread::sleep(Duration::from_micros(50));
    }
    stop.store(true, Ordering::Release);
    worker.join().expect("signal-reentrant worker panicked");

    let hits_after = SIGNAL_HITS.load(Ordering::Relaxed);
    assert!(
        hits_after > hits_before,
        "expected SIGUSR1 handler to run at least once (before={hits_before}, after={hits_after})"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn futex_contended_lock_and_unlock_preserve_thread_errno() {
    let lock = Arc::new(HostSrwLock::new());
    let ready = Arc::new(Barrier::new(2));

    // Acquire `lock` before spawning the waiter so the waiter is forced past its spin
    // budget into `FUTEX_WAIT_PRIVATE`, and our unlock triggers `FUTEX_WAKE_PRIVATE`.
    lock.lock_raw();

    let l_waiter = Arc::clone(&lock);
    let r_waiter = Arc::clone(&ready);
    let waiter = thread::spawn(move || {
        const SENTINEL_ERRNO: i32 = libc::ENOMSG;
        // SAFETY: `__errno_location()` returns this thread's valid `errno` pointer.
        unsafe { *libc::__errno_location() = SENTINEL_ERRNO };
        r_waiter.wait();
        l_waiter.lock_raw();
        // SAFETY: Read this thread's `errno` immediately after contended `FUTEX_WAIT_PRIVATE`.
        let after_lock = unsafe { *libc::__errno_location() };
        // SAFETY: Holding `l_waiter`.
        unsafe { l_waiter.unlock_raw() };
        // SAFETY: Read this thread's `errno` after `unlock_raw`.
        let after_unlock = unsafe { *libc::__errno_location() };
        assert_eq!(
            after_lock, SENTINEL_ERRNO,
            "FUTEX_WAIT_PRIVATE clobbered thread errno"
        );
        assert_eq!(
            after_unlock, SENTINEL_ERRNO,
            "unlock_raw clobbered thread errno"
        );
    });

    ready.wait();
    // Give the waiter enough time to exhaust `SPIN_LIMIT` and park inside `FUTEX_WAIT_PRIVATE`.
    thread::sleep(Duration::from_millis(5));
    const HOLDER_ERRNO: i32 = libc::EILSEQ;
    // SAFETY: Set a distinct sentinel `errno` on the holder before `FUTEX_WAKE_PRIVATE`.
    unsafe { *libc::__errno_location() = HOLDER_ERRNO };
    // SAFETY: Holding `lock`.
    unsafe { lock.unlock_raw() };
    // SAFETY: Read holder's `errno` immediately after contended `FUTEX_WAKE_PRIVATE`.
    let holder_after = unsafe { *libc::__errno_location() };
    assert_eq!(
        holder_after, HOLDER_ERRNO,
        "FUTEX_WAKE_PRIVATE clobbered holder errno"
    );

    waiter.join().expect("errno preservation waiter panicked");
}

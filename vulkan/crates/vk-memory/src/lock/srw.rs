//! Portable zero-allocation, async-signal-safe exclusive lock ([`HostSrwLock`]) for Level 6
//! page-protection stripes:
//! - Windows: native Win32 `SRWLOCK`.
//! - Linux: 3-state atomic mutex with bounded TTAS spin followed by raw `SYS_futex`
//!   (`FUTEX_WAIT_PRIVATE` / `FUTEX_WAKE_PRIVATE`) sleep/wake backoff (zero heap allocations,
//!   zero `std::sync`/`parking_lot`, 100% async-signal-safe).
//! - Other non-Windows targets: TTAS atomic spin lock fallback.

#[cfg(windows)]
mod srw_impl {
    use std::cell::UnsafeCell;
    use windows_sys::Win32::System::Threading::{
        AcquireSRWLockExclusive, ReleaseSRWLockExclusive, SRWLOCK, SRWLOCK_INIT,
        TryAcquireSRWLockExclusive,
    };

    /// Portable zero-allocation exclusive lock safe for Level 6 VEH handlers.
    /// Backed by native Win32 `SRWLOCK` on Windows.
    pub struct HostSrwLock {
        raw: UnsafeCell<SRWLOCK>,
    }

    // SAFETY: Win32 `SRWLOCK` is designed for cross-thread synchronization and
    // is safe to share across threads.
    unsafe impl Send for HostSrwLock {}
    // SAFETY: Win32 `SRWLOCK` synchronizes concurrent callers atomically inside
    // the OS kernel/ntdll without external state.
    unsafe impl Sync for HostSrwLock {}

    impl HostSrwLock {
        /// Creates an initialized unlocked `HostSrwLock`.
        #[inline]
        pub const fn new() -> Self {
            Self {
                raw: UnsafeCell::new(SRWLOCK_INIT),
            }
        }

        /// Acquires the lock exclusively.
        #[inline]
        pub fn lock_raw(&self) {
            // SAFETY: `self.raw` is a valid, pinned-in-place `SRWLOCK` initialized
            // with `SRWLOCK_INIT`, and `AcquireSRWLockExclusive` takes its address.
            unsafe {
                AcquireSRWLockExclusive(self.raw.get());
            }
        }

        /// Attempts to acquire the lock without blocking.
        #[inline]
        pub fn try_lock_raw(&self) -> bool {
            // SAFETY: `self.raw` is a valid initialized `SRWLOCK`.
            unsafe { TryAcquireSRWLockExclusive(self.raw.get()) }
        }

        /// Releases the exclusive lock.
        ///
        /// # Safety
        /// Caller must currently hold the lock acquired via `lock_raw` or `try_lock_raw`.
        #[inline]
        pub unsafe fn unlock_raw(&self) {
            // SAFETY: Precondition guarantees the current thread holds the exclusive
            // SRWLOCK on `self.raw`.
            unsafe {
                ReleaseSRWLockExclusive(self.raw.get());
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod srw_impl {
    use std::ptr;
    use std::sync::atomic::{AtomicU32, Ordering};

    const UNLOCKED: u32 = 0;
    const LOCKED_NO_WAITERS: u32 = 1;
    const LOCKED_WITH_WAITERS: u32 = 2;

    const FUTEX_WAIT_PRIVATE: libc::c_int = libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG;
    const FUTEX_WAKE_PRIVATE: libc::c_int = libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG;

    /// Bounded TTAS spin iterations before parking in the kernel via `FUTEX_WAIT_PRIVATE`.
    const SPIN_LIMIT: u32 = 40;

    /// Portable zero-allocation exclusive lock safe for Level 6 leaf & signal-handler critical
    /// sections.
    ///
    /// On Linux, uses a 3-state `AtomicU32` mutex (`0 = unlocked`, `1 = locked/uncontended`,
    /// `2 = locked/contended`) with bounded TTAS spinning followed by raw `libc::syscall(SYS_futex)`
    /// (`FUTEX_WAIT_PRIVATE` / `FUTEX_WAKE_PRIVATE`) so heavy contention sleeps cleanly in the
    /// kernel instead of burning 100% CPU or triggering priority inversion.
    pub struct HostSrwLock {
        state: AtomicU32,
    }

    impl HostSrwLock {
        /// Creates an initialized unlocked `HostSrwLock`.
        #[inline]
        pub const fn new() -> Self {
            Self {
                state: AtomicU32::new(UNLOCKED),
            }
        }

        /// Acquires the lock exclusively, spinning briefly before sleeping via `FUTEX_WAIT_PRIVATE`.
        #[inline]
        pub fn lock_raw(&self) {
            if self
                .state
                .compare_exchange_weak(
                    UNLOCKED,
                    LOCKED_NO_WAITERS,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return;
            }
            self.lock_contended();
        }

        #[cold]
        fn lock_contended(&self) {
            // Phase 1: Bounded TTAS spin while uncontended (no waiters parked yet).
            let mut spins = 0u32;
            while spins < SPIN_LIMIT {
                let cur = self.state.load(Ordering::Relaxed);
                if cur == UNLOCKED {
                    if self
                        .state
                        .compare_exchange_weak(
                            UNLOCKED,
                            LOCKED_NO_WAITERS,
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        return;
                    }
                } else if cur == LOCKED_WITH_WAITERS {
                    // Other waiters are already sleeping; stop spinning immediately and park.
                    break;
                }
                core::hint::spin_loop();
                spins += 1;
            }

            // Phase 2: Async-signal-safe futex sleep loop (`FUTEX_WAIT_PRIVATE`).
            let mut cur = self.state.load(Ordering::Relaxed);
            loop {
                if cur == UNLOCKED {
                    // Acquire as `LOCKED_WITH_WAITERS` so any sibling sleepers still receive a wake
                    // when we unlock.
                    if self
                        .state
                        .compare_exchange_weak(
                            UNLOCKED,
                            LOCKED_WITH_WAITERS,
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        return;
                    }
                    cur = self.state.load(Ordering::Relaxed);
                    continue;
                }

                if cur == LOCKED_NO_WAITERS
                    && let Err(actual) = self.state.compare_exchange(
                        LOCKED_NO_WAITERS,
                        LOCKED_WITH_WAITERS,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                {
                    cur = actual;
                    continue;
                }

                // SAFETY: `__errno_location()` returns this thread's `errno` pointer (POSIX
                // async-signal-safe). Preserving `errno` ensures `FUTEX_WAIT_PRIVATE`
                // (`EAGAIN`/`EINTR`) never clobbers an interrupted caller's `errno` inside a
                // signal handler. `self.state.as_ptr()` is a valid aligned 32-bit futex word.
                unsafe {
                    let errno_ptr = libc::__errno_location();
                    let saved_errno = *errno_ptr;
                    libc::syscall(
                        libc::SYS_futex,
                        self.state.as_ptr(),
                        FUTEX_WAIT_PRIVATE,
                        LOCKED_WITH_WAITERS,
                        ptr::null::<libc::timespec>(),
                        ptr::null::<u32>(),
                        0u32,
                    );
                    *errno_ptr = saved_errno;
                }
                cur = self.state.load(Ordering::Relaxed);
            }
        }

        /// Attempts to acquire the lock without blocking or issuing syscalls.
        #[inline]
        pub fn try_lock_raw(&self) -> bool {
            self.state
                .compare_exchange(
                    UNLOCKED,
                    LOCKED_NO_WAITERS,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
        }

        /// Releases the exclusive lock and wakes one parked waiter via `FUTEX_WAKE_PRIVATE` if
        /// contended.
        ///
        /// # Safety
        /// Caller must currently hold the lock acquired via `lock_raw` or `try_lock_raw`.
        #[inline]
        pub unsafe fn unlock_raw(&self) {
            if self.state.swap(UNLOCKED, Ordering::Release) == LOCKED_WITH_WAITERS {
                self.wake_one();
            }
        }

        #[cold]
        fn wake_one(&self) {
            // SAFETY: `__errno_location()` returns this thread's `errno` pointer (POSIX
            // async-signal-safe). Saving/restoring `errno` preserves caller `errno` when called
            // from a signal handler. `self.state.as_ptr()` is a valid aligned 32-bit futex word.
            unsafe {
                let errno_ptr = libc::__errno_location();
                let saved_errno = *errno_ptr;
                libc::syscall(
                    libc::SYS_futex,
                    self.state.as_ptr(),
                    FUTEX_WAKE_PRIVATE,
                    1i32,
                    ptr::null::<libc::timespec>(),
                    ptr::null::<u32>(),
                    0u32,
                );
                *errno_ptr = saved_errno;
            }
        }
    }
}

#[cfg(all(not(windows), not(target_os = "linux")))]
mod srw_impl {
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Portable zero-allocation exclusive lock safe for Level 6 leaf critical sections.
    /// Backed by a TTAS atomic spin-mutex on non-Windows, non-Linux targets.
    pub struct HostSrwLock {
        locked: AtomicBool,
    }

    impl HostSrwLock {
        /// Creates an initialized unlocked `HostSrwLock`.
        #[inline]
        pub const fn new() -> Self {
            Self {
                locked: AtomicBool::new(false),
            }
        }

        /// Acquires the lock exclusively.
        #[inline]
        pub fn lock_raw(&self) {
            loop {
                if self
                    .locked
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return;
                }
                while self.locked.load(Ordering::Relaxed) {
                    core::hint::spin_loop();
                }
            }
        }

        /// Attempts to acquire the lock without blocking.
        #[inline]
        pub fn try_lock_raw(&self) -> bool {
            self.locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        }

        /// Releases the exclusive lock.
        ///
        /// # Safety
        /// Caller must currently hold the lock acquired via `lock_raw` or `try_lock_raw`.
        #[inline]
        pub unsafe fn unlock_raw(&self) {
            self.locked.store(false, Ordering::Release);
        }
    }
}

pub use srw_impl::HostSrwLock;

impl Default for HostSrwLock {
    fn default() -> Self {
        Self::new()
    }
}

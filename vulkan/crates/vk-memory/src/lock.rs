//! Strict lock hierarchy (`L0 < L1 < L2 < L3 < L4 < L5 < L6`), pre-lock
//! `SubmitCredits`, and portable zero-alloc `HostSrwLock` for Level 6 stripes.
//!
//! In `debug_assertions` and `#[cfg(test)]` builds, every acquisition validates
//! against a thread-local stack of held `(level, stripe_opt)` pairs:
//! - Acquiring `(level, stripe)` is legal iff:
//!   - `level > max_held_level`, OR
//!   - `level == 6 && max_held_level == 6 && stripe > max_held_l6_stripe`.
//! - Any reentrancy (same level, same stripe) or lock inversion panics
//!   immediately BEFORE blocking.

use std::cell::{Cell, UnsafeCell};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::{
    Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard,
};

use crate::error::MemoryError;

/// Level 0 (Outermost): QueueScheduler actor (single-threaded owner).
pub const LEVEL_SCHEDULER: u8 = 0;
/// Level 1: Swapchain / PresentComposer state & unified per-VkQueue exec lock.
pub const LEVEL_SWAPCHAIN: u8 = 1;
/// Level 2: PipelineCache & AsyncCompilerQueue lock.
pub const LEVEL_PIPELINE: u8 = 2;
/// Level 3: SubmitSnapshotLock (serializes submission snapshot & PieceHashStore).
pub const LEVEL_SUBMIT_SNAPSHOT: u8 = 3;
/// Level 4: ResourceRegistry / TextureTable / BindlessPool / PlacementIndex.
pub const LEVEL_RESOURCE_REGISTRY: u8 = 4;
/// Level 5: AddressSpace structural RwLock (xmem map/unmap/alias, FrameMeta).
pub const LEVEL_ADDRESS_SPACE: u8 = 5;
/// Level 6 (Leaf ONLY): `protect_stripes[64]` (acquired strictly in ascending stripe order).
pub const LEVEL_PROTECT_STRIPE: u8 = 6;

/// Controls whether a lock hierarchy violation inside a [`VehContextGuard`] aborts the
/// process immediately (`std::process::abort()`, avoiding undefined Rust unwinding inside a
/// Windows VEH / POSIX signal handler) or panics (e.g. for `#[should_panic]` unit tests).
///
/// Defaults to `true` (abort without unwinding on VEH lock violations).
static ABORT_ON_VEH_LOCK_VIOLATION: AtomicBool = AtomicBool::new(true);

thread_local! {
    /// Zero-allocation nesting counter marking the current thread as executing inside a
    /// Vectored Exception Handler / signal handler critical path (Level 6 leaf ONLY).
    static IN_VEH_CONTEXT: Cell<u32> = const { Cell::new(0) };
    /// Optional thread-local override for abort-vs-panic on VEH lock violations (used by tests).
    static VEH_ABORT_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Configures whether lock violations detected inside [`VehContextGuard`] abort without
/// unwinding (`true`, default) or panic (`false`, for unit tests).
#[inline]
pub fn set_abort_on_veh_lock_violation(abort: bool) {
    ABORT_ON_VEH_LOCK_VIOLATION.store(abort, Ordering::Release);
}

/// Returns `true` if lock violations inside [`VehContextGuard`] will call `std::process::abort()`.
#[inline]
pub fn abort_on_veh_lock_violation() -> bool {
    VEH_ABORT_OVERRIDE.with(|ov| ov.get()).unwrap_or_else(|| {
        ABORT_ON_VEH_LOCK_VIOLATION.load(Ordering::Acquire)
    })
}

/// Returns `true` if the calling thread is currently inside a [`VehContextGuard`].
#[inline]
pub fn is_in_veh_context() -> bool {
    IN_VEH_CONTEXT.with(|c| c.get() > 0)
}

/// Zero-allocation RAII scope marking the current thread as executing inside a VEH / fault
/// handler where only Level 6 [`ProtectStripeLock`] acquisitions are legal and unwinding is UB.
pub struct VehContextGuard {
    prev_override: Option<bool>,
    has_override: bool,
}

impl VehContextGuard {
    /// Enters a VEH context scope on the calling thread using the global
    /// [`abort_on_veh_lock_violation`] policy (defaults to `true` = abort without unwinding).
    #[inline]
    pub fn enter() -> Self {
        IN_VEH_CONTEXT.with(|c| c.set(c.get().saturating_add(1)));
        Self {
            prev_override: None,
            has_override: false,
        }
    }

    /// Enters a VEH context scope with an explicit thread-local abort-vs-panic policy.
    #[inline]
    pub fn enter_with_abort(abort: bool) -> Self {
        IN_VEH_CONTEXT.with(|c| c.set(c.get().saturating_add(1)));
        let prev_override = VEH_ABORT_OVERRIDE.with(|ov| ov.replace(Some(abort)));
        Self {
            prev_override,
            has_override: true,
        }
    }
}

impl Drop for VehContextGuard {
    #[inline]
    fn drop(&mut self) {
        if self.has_override {
            VEH_ABORT_OVERRIDE.with(|ov| ov.set(self.prev_override));
        }
        IN_VEH_CONTEXT.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

#[cfg(any(debug_assertions, test))]
mod debug_tracker {
    use std::cell::RefCell;

    /// Stack entry: `(level, rank)` where `rank == -1` for single-per-level locks and
    /// `rank >= 0` for ascending-rank groups (such as Level 6 `protect_stripes` `0..64`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct HeldLock {
        level: u8,
        rank: i16,
    }

    const MAX_HELD_LOCKS: usize = 16;

    /// Fixed-capacity stack with zero heap allocations even in debug/test builds.
    struct HeldStack {
        entries: [HeldLock; MAX_HELD_LOCKS],
        len: usize,
    }

    impl HeldStack {
        const fn new() -> Self {
            Self {
                entries: [HeldLock {
                    level: 0,
                    rank: -1,
                }; MAX_HELD_LOCKS],
                len: 0,
            }
        }

        fn as_slice(&self) -> &[HeldLock] {
            &self.entries[..self.len]
        }

        fn push(&mut self, entry: HeldLock) {
            if self.len >= MAX_HELD_LOCKS {
                if super::is_in_veh_context() && super::abort_on_veh_lock_violation() {
                    std::process::abort();
                }
                panic!(
                    "lock hierarchy stack overflow (>{MAX_HELD_LOCKS} simultaneous locks)"
                );
            }
            self.entries[self.len] = entry;
            self.len += 1;
        }

        fn remove(&mut self, idx: usize) {
            for i in idx..self.len - 1 {
                self.entries[i] = self.entries[i + 1];
            }
            self.len -= 1;
        }
    }

    thread_local! {
        static HELD_LOCKS: RefCell<HeldStack> = const { RefCell::new(HeldStack::new()) };
    }

    /// Asserts that no leveled locks are currently held on this thread.
    pub fn assert_no_locks_held(context: &str) {
        HELD_LOCKS.with(|stack| {
            let s = stack.borrow();
            if s.len != 0 {
                if super::is_in_veh_context() && super::abort_on_veh_lock_violation() {
                    std::process::abort();
                }
                panic!(
                    "lock hierarchy violation in {context}: must hold NO locks, but holding {:?}",
                    s.as_slice()
                );
            }
        });
    }

    /// Validates acquisition order and records `(level, rank)` on the TLS stack.
    pub fn enter(level: u8, rank: i16) {
        let in_veh = super::is_in_veh_context();
        if in_veh && level < super::LEVEL_PROTECT_STRIPE {
            if super::abort_on_veh_lock_violation() {
                std::process::abort();
            }
            panic!(
                "lock hierarchy violation in VEH: attempted to acquire non-leaf L{level} lock"
            );
        }

        HELD_LOCKS.with(|stack| {
            let mut s = stack.borrow_mut();
            let mut max_level: i16 = -1;
            let mut max_same_level_rank: i16 = -1;
            for entry in s.as_slice() {
                if (entry.level as i16) > max_level {
                    max_level = entry.level as i16;
                }
                if entry.level == level && entry.rank > max_same_level_rank {
                    max_same_level_rank = entry.rank;
                }
            }

            let ok = if (level as i16) > max_level {
                true
            } else {
                (level as i16) == max_level && rank >= 0 && rank > max_same_level_rank
            };

            if !ok {
                if in_veh && super::abort_on_veh_lock_violation() {
                    std::process::abort();
                }
                panic!(
                    "lock hierarchy violation: attempted to acquire (L{level}, rank={rank}) \
                     while holding max_level=L{max_level}, max_rank={max_same_level_rank}, stack={:?}",
                    s.as_slice()
                );
            }

            s.push(HeldLock { level, rank });
        });
    }

    /// Removes the most recent matching `(level, rank)` entry from the TLS stack.
    pub fn exit(level: u8, rank: i16) {
        HELD_LOCKS.with(|stack| {
            let mut s = stack.borrow_mut();
            if let Some(pos) = s
                .as_slice()
                .iter()
                .rposition(|e| e.level == level && e.rank == rank)
            {
                s.remove(pos);
            }
        });
    }

    /// Returns the number of leveled locks currently held by this thread.
    pub fn held_count() -> usize {
        HELD_LOCKS.with(|stack| stack.borrow().len)
    }

    /// Returns the number of Level 6 protect-stripe locks currently held by this thread.
    pub fn held_l6_count() -> usize {
        HELD_LOCKS.with(|stack| {
            stack
                .borrow()
                .as_slice()
                .iter()
                .filter(|e| e.level == super::LEVEL_PROTECT_STRIPE)
                .count()
        })
    }
}

#[cfg(not(any(debug_assertions, test)))]
mod debug_tracker {
    #[inline(always)]
    pub fn assert_no_locks_held(_context: &str) {}
    #[inline(always)]
    pub fn enter(_level: u8, _rank: i16) {}
    #[inline(always)]
    pub fn exit(_level: u8, _rank: i16) {}
    #[inline(always)]
    pub fn held_count() -> usize {
        0
    }
    #[inline(always)]
    pub fn held_l6_count() -> usize {
        0
    }
}

/// Returns the number of leveled locks held by the current thread in debug/test builds
/// (always 0 in release builds).
#[inline]
pub fn debug_held_lock_count() -> usize {
    debug_tracker::held_count()
}

/// Returns the number of Level 6 protect-stripe locks held by the current thread in debug/test
/// builds (always 0 in release builds).
#[inline]
pub fn debug_held_l6_lock_count() -> usize {
    debug_tracker::held_l6_count()
}

/// RAII token tracking a single lock acquisition on the thread-local stack.
struct LockOrderToken {
    level: u8,
    stripe: i16,
}

impl LockOrderToken {
    #[inline]
    fn enter(level: u8, stripe: i16) -> Self {
        debug_tracker::enter(level, stripe);
        Self { level, stripe }
    }
}

impl Drop for LockOrderToken {
    #[inline]
    fn drop(&mut self) {
        debug_tracker::exit(self.level, self.stripe);
    }
}

// ============================================================================
// LeveledLock<LEVEL, T>
// ============================================================================

/// Mutex enforcing strict compile-time level `LEVEL` (`L0 < L1 < ... < L6`)
/// and runtime lock-order + non-reentrancy checks in debug/test builds.
pub struct LeveledLock<const LEVEL: u8, T> {
    inner: Mutex<T>,
}

/// Guard returned by [`LeveledLock::lock`].
pub struct LeveledLockGuard<'a, const LEVEL: u8, T> {
    guard: MutexGuard<'a, T>,
    _token: LockOrderToken,
}

impl<const LEVEL: u8, T> LeveledLock<LEVEL, T> {
    /// Creates a new leveled mutex wrapping `value`.
    /// Compile-time asserts `LEVEL < LEVEL_PROTECT_STRIPE` (Level 6 uses [`ProtectStripeLock`]).
    #[inline]
    pub const fn new(value: T) -> Self {
        const {
            assert!(LEVEL < LEVEL_PROTECT_STRIPE);
        }
        Self {
            inner: Mutex::new(value),
        }
    }

    /// Acquires the mutex, panicking in debug/test builds if lock order is violated.
    #[inline]
    pub fn lock(&self) -> LeveledLockGuard<'_, LEVEL, T> {
        let token = LockOrderToken::enter(LEVEL, -1);
        let guard = self.inner.lock();
        LeveledLockGuard {
            guard,
            _token: token,
        }
    }

    /// Attempts to acquire the mutex without blocking.
    /// Still validates lock order before attempting acquisition.
    #[inline]
    pub fn try_lock(&self) -> Option<LeveledLockGuard<'_, LEVEL, T>> {
        let token = LockOrderToken::enter(LEVEL, -1);
        match self.inner.try_lock() {
            Some(guard) => Some(LeveledLockGuard {
                guard,
                _token: token,
            }),
            None => {
                drop(token);
                None
            }
        }
    }

    /// Consumes the mutex and returns the inner value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.inner.into_inner()
    }

    /// Returns a mutable reference to the underlying data without locking.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }
}

impl<const LEVEL: u8, T> Deref for LeveledLockGuard<'_, LEVEL, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<const LEVEL: u8, T> DerefMut for LeveledLockGuard<'_, LEVEL, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

// ============================================================================
// LeveledRwLock<LEVEL, T>
// ============================================================================

/// Read-write lock enforcing strict `LEVEL` ordering and zero reentrancy in debug/test builds.
pub struct LeveledRwLock<const LEVEL: u8, T> {
    inner: RwLock<T>,
}

/// Shared read guard returned by [`LeveledRwLock::read`].
pub struct LeveledRwLockReadGuard<'a, const LEVEL: u8, T> {
    guard: RwLockReadGuard<'a, T>,
    _token: LockOrderToken,
}

/// Exclusive write guard returned by [`LeveledRwLock::write`].
pub struct LeveledRwLockWriteGuard<'a, const LEVEL: u8, T> {
    guard: RwLockWriteGuard<'a, T>,
    _token: LockOrderToken,
}

impl<const LEVEL: u8, T> LeveledRwLock<LEVEL, T> {
    /// Creates a new leveled read-write lock wrapping `value`.
    /// Compile-time asserts `LEVEL < LEVEL_PROTECT_STRIPE`.
    #[inline]
    pub const fn new(value: T) -> Self {
        const {
            assert!(LEVEL < LEVEL_PROTECT_STRIPE);
        }
        Self {
            inner: RwLock::new(value),
        }
    }

    /// Acquires a shared read lock.
    #[inline]
    pub fn read(&self) -> LeveledRwLockReadGuard<'_, LEVEL, T> {
        let token = LockOrderToken::enter(LEVEL, -1);
        let guard = self.inner.read();
        LeveledRwLockReadGuard {
            guard,
            _token: token,
        }
    }

    /// Attempts to acquire a shared read lock without blocking.
    #[inline]
    pub fn try_read(&self) -> Option<LeveledRwLockReadGuard<'_, LEVEL, T>> {
        let token = LockOrderToken::enter(LEVEL, -1);
        match self.inner.try_read() {
            Some(guard) => Some(LeveledRwLockReadGuard {
                guard,
                _token: token,
            }),
            None => {
                drop(token);
                None
            }
        }
    }

    /// Acquires an exclusive write lock.
    #[inline]
    pub fn write(&self) -> LeveledRwLockWriteGuard<'_, LEVEL, T> {
        let token = LockOrderToken::enter(LEVEL, -1);
        let guard = self.inner.write();
        LeveledRwLockWriteGuard {
            guard,
            _token: token,
        }
    }

    /// Attempts to acquire an exclusive write lock without blocking.
    #[inline]
    pub fn try_write(&self) -> Option<LeveledRwLockWriteGuard<'_, LEVEL, T>> {
        let token = LockOrderToken::enter(LEVEL, -1);
        match self.inner.try_write() {
            Some(guard) => Some(LeveledRwLockWriteGuard {
                guard,
                _token: token,
            }),
            None => {
                drop(token);
                None
            }
        }
    }

    /// Returns a mutable reference to the underlying data without locking.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }
}

impl<const LEVEL: u8, T> Deref for LeveledRwLockReadGuard<'_, LEVEL, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<const LEVEL: u8, T> Deref for LeveledRwLockWriteGuard<'_, LEVEL, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<const LEVEL: u8, T> DerefMut for LeveledRwLockWriteGuard<'_, LEVEL, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

// ============================================================================
// Portable Zero-Alloc HostSrwLock (Win32 SRWLOCK / non-Windows Atomic SpinLock)
// ============================================================================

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

#[cfg(not(windows))]
mod srw_impl {
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Portable zero-allocation exclusive lock safe for Level 6 leaf critical sections.
    /// Backed by a TTAS atomic spin-mutex on non-Windows targets (zero heap allocations).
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

/// Level 6 stripe lock wrapping [`HostSrwLock`] and enforcing ascending stripe
/// acquisition order (`stripe_a < stripe_b`) in debug/test builds.
pub struct ProtectStripeLock<T = ()> {
    stripe_idx: u8,
    raw: HostSrwLock,
    data: UnsafeCell<T>,
}

// SAFETY: `ProtectStripeLock<T>` provides mutual exclusion over `data` via `HostSrwLock`.
unsafe impl<T: Send> Send for ProtectStripeLock<T> {}
// SAFETY: Concurrent access to `data` is serialized by `HostSrwLock`.
unsafe impl<T: Send> Sync for ProtectStripeLock<T> {}

/// Guard returned by [`ProtectStripeLock::lock`].
pub struct ProtectStripeGuard<'a, T = ()> {
    lock: &'a ProtectStripeLock<T>,
    _token: LockOrderToken,
}

impl<T> ProtectStripeLock<T> {
    /// Creates a new Level 6 stripe lock with its stripe index `0..64`.
    #[inline]
    pub const fn new(stripe_idx: u8, value: T) -> Self {
        Self {
            stripe_idx,
            raw: HostSrwLock::new(),
            data: UnsafeCell::new(value),
        }
    }

    /// Returns this lock's stripe index (`0..64`).
    #[inline]
    pub const fn stripe_index(&self) -> u8 {
        self.stripe_idx
    }

    /// Acquires the Level 6 stripe lock.
    /// Panics in debug/test builds if a higher-or-equal stripe is already held.
    #[inline]
    pub fn lock(&self) -> ProtectStripeGuard<'_, T> {
        let token = LockOrderToken::enter(LEVEL_PROTECT_STRIPE, self.stripe_idx as i16);
        self.raw.lock_raw();
        ProtectStripeGuard {
            lock: self,
            _token: token,
        }
    }

    /// Attempts to acquire the Level 6 stripe lock without blocking.
    #[inline]
    pub fn try_lock(&self) -> Option<ProtectStripeGuard<'_, T>> {
        let token = LockOrderToken::enter(LEVEL_PROTECT_STRIPE, self.stripe_idx as i16);
        if self.raw.try_lock_raw() {
            Some(ProtectStripeGuard {
                lock: self,
                _token: token,
            })
        } else {
            drop(token);
            None
        }
    }
}

impl<T> Deref for ProtectStripeGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: This guard exclusively holds `self.lock.raw`.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> DerefMut for ProtectStripeGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: This guard exclusively holds `self.lock.raw`.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> Drop for ProtectStripeGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: This guard acquired `self.lock.raw` and releases it exactly once.
        unsafe {
            self.lock.raw.unlock_raw();
        }
    }
}

// ============================================================================
// Pre-Lock Bounded SubmitCredits Semaphore (Capacity 64 Default)
// ============================================================================

/// Default capacity for [`SubmitCredits`], bounding queued command lists.
pub const DEFAULT_SUBMIT_CREDITS: usize = 64;

struct SubmitCreditsInner {
    capacity: usize,
    available: Mutex<usize>,
    condvar: Condvar,
    device_lost: AtomicBool,
    in_flight: AtomicUsize,
}

/// Pre-lock bounded credit semaphore acquired BEFORE taking `SubmitSnapshotLock` (L3).
///
/// Acquiring a credit before L3 guarantees that enqueuing to `QueueScheduler` under L3
/// is strictly non-blocking and cannot deadlock with L0 acquiring L3 on readback/WriteValue
/// retirement.
#[derive(Clone)]
pub struct SubmitCredits {
    inner: Arc<SubmitCreditsInner>,
}

/// RAII permit representing one reserved submission credit.
/// Dropping this permit returns the credit to [`SubmitCredits`] and wakes any blocked caller.
pub struct SubmitCreditPermit {
    inner: Arc<SubmitCreditsInner>,
}

impl SubmitCredits {
    /// Creates a new credit pool with `capacity` permits (must be > 0).
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "SubmitCredits capacity must be > 0");
        Self {
            inner: Arc::new(SubmitCreditsInner {
                capacity,
                available: Mutex::new(capacity),
                condvar: Condvar::new(),
                device_lost: AtomicBool::new(false),
                in_flight: AtomicUsize::new(0),
            }),
        }
    }

    /// Acquires one submission credit, blocking only if all credits are currently in flight.
    ///
    /// Panics in debug/test builds if the calling thread holds ANY leveled lock (L0–L6).
    /// Returns [`MemoryError::DeviceLost`] immediately if device loss or shutdown is signaled.
    pub fn acquire(&self) -> Result<SubmitCreditPermit, MemoryError> {
        debug_tracker::assert_no_locks_held("SubmitCredits::acquire");
        if self.inner.device_lost.load(Ordering::Acquire) {
            return Err(MemoryError::DeviceLost);
        }

        let mut avail = self.inner.available.lock();
        loop {
            if self.inner.device_lost.load(Ordering::Acquire) {
                return Err(MemoryError::DeviceLost);
            }
            if *avail > 0 {
                *avail -= 1;
                self.inner.in_flight.fetch_add(1, Ordering::Relaxed);
                return Ok(SubmitCreditPermit {
                    inner: Arc::clone(&self.inner),
                });
            }
            self.inner.condvar.wait(&mut avail);
        }
    }

    /// Non-blocking attempt to acquire a submission credit.
    pub fn try_acquire(&self) -> Result<Option<SubmitCreditPermit>, MemoryError> {
        debug_tracker::assert_no_locks_held("SubmitCredits::try_acquire");
        if self.inner.device_lost.load(Ordering::Acquire) {
            return Err(MemoryError::DeviceLost);
        }
        let mut avail = self.inner.available.lock();
        if self.inner.device_lost.load(Ordering::Acquire) {
            return Err(MemoryError::DeviceLost);
        }
        if *avail > 0 {
            *avail -= 1;
            self.inner.in_flight.fetch_add(1, Ordering::Relaxed);
            Ok(Some(SubmitCreditPermit {
                inner: Arc::clone(&self.inner),
            }))
        } else {
            Ok(None)
        }
    }

    /// Marks the runtime as device-lost / shutting down and immediately wakes all
    /// blocked callers so no title thread can hang.
    pub fn signal_device_lost(&self) {
        self.inner.device_lost.store(true, Ordering::Release);
        let _guard = self.inner.available.lock();
        self.inner.condvar.notify_all();
    }

    /// Returns whether device loss has been signaled.
    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.inner.device_lost.load(Ordering::Acquire)
    }

    /// Returns the total configured credit capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Returns the current number of outstanding credits.
    #[inline]
    pub fn in_flight(&self) -> usize {
        self.inner.in_flight.load(Ordering::Relaxed)
    }
}

impl Drop for SubmitCreditPermit {
    fn drop(&mut self) {
        let mut avail = self.inner.available.lock();
        *avail += 1;
        debug_assert!(*avail <= self.inner.capacity);
        self.inner.in_flight.fetch_sub(1, Ordering::Relaxed);
        self.inner.condvar.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_ascending_lock_order_and_stripes() {
        let l3 = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(1);
        let l5 = LeveledRwLock::<LEVEL_ADDRESS_SPACE, u32>::new(2);
        let s2 = ProtectStripeLock::new(2, 10u32);
        let s15 = ProtectStripeLock::new(15, 20u32);

        {
            let _g3 = l3.lock();
            let _g5 = l5.read();
            let _gs2 = s2.lock();
            let _gs15 = s15.lock();
            assert_eq!(debug_held_lock_count(), 4);
        }
        assert_eq!(debug_held_lock_count(), 0);
    }

    #[test]
    #[should_panic(expected = "lock hierarchy violation")]
    fn lock_inversion_l5_to_l3_panics() {
        let l3 = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(1);
        let l5 = LeveledRwLock::<LEVEL_ADDRESS_SPACE, u32>::new(2);

        let _g5 = l5.read();
        let _g3 = l3.lock();
    }

    #[test]
    #[should_panic(expected = "lock hierarchy violation")]
    fn same_level_reentrancy_panics() {
        let a = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(1);
        let b = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(2);

        let _ga = a.lock();
        let _gb = b.lock();
    }

    #[test]
    #[should_panic(expected = "lock hierarchy violation")]
    fn l6_descending_stripe_order_panics() {
        let s5 = ProtectStripeLock::new(5, ());
        let s2 = ProtectStripeLock::new(2, ());

        let _g5 = s5.lock();
        let _g2 = s2.lock();
    }

    #[test]
    #[should_panic(expected = "lock hierarchy violation")]
    fn submit_credits_under_lock_panics() {
        let credits = SubmitCredits::new(4);
        let l3 = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, ()>::new(());
        let _g3 = l3.lock();
        let _ = credits.acquire();
    }

    #[test]
    fn submit_credits_bounded_and_device_lost_unblocks() {
        let credits = SubmitCredits::new(2);
        let p1 = credits.acquire().unwrap();
        let p2 = credits.acquire().unwrap();
        assert!(credits.try_acquire().unwrap().is_none());
        assert_eq!(credits.in_flight(), 2);

        let credits_clone = credits.clone();
        let handle = std::thread::spawn(move || credits_clone.acquire());

        // Give the waiter a moment to enter wait, then trigger device loss.
        std::thread::sleep(std::time::Duration::from_millis(10));
        credits.signal_device_lost();

        let res = handle.join().unwrap();
        assert!(matches!(res, Err(MemoryError::DeviceLost)));

        drop(p1);
        drop(p2);
        assert_eq!(credits.in_flight(), 0);
    }

    #[test]
    fn debug_held_l6_lock_count_tracks_only_level6() {
        let l3 = LeveledLock::<LEVEL_SUBMIT_SNAPSHOT, u32>::new(1);
        let s1 = ProtectStripeLock::new(1, ());
        let s4 = ProtectStripeLock::new(4, ());
        assert_eq!(debug_held_l6_lock_count(), 0);
        {
            let _g3 = l3.lock();
            assert_eq!(debug_held_lock_count(), 1);
            assert_eq!(debug_held_l6_lock_count(), 0);
            let _gs1 = s1.lock();
            assert_eq!(debug_held_l6_lock_count(), 1);
            let _gs4 = s4.lock();
            assert_eq!(debug_held_l6_lock_count(), 2);
        }
        assert_eq!(debug_held_l6_lock_count(), 0);
    }

    #[test]
    fn veh_context_allows_ascending_l6_stripes_and_reports_default_abort() {
        assert!(abort_on_veh_lock_violation());
        let s1 = ProtectStripeLock::new(1, ());
        let s9 = ProtectStripeLock::new(9, ());
        {
            let _veh = VehContextGuard::enter();
            assert!(is_in_veh_context());
            let _g1 = s1.lock();
            let _g9 = s9.lock();
            assert_eq!(debug_held_l6_lock_count(), 2);
        }
        assert!(!is_in_veh_context());
    }

    #[test]
    #[should_panic(expected = "lock hierarchy violation in VEH")]
    fn veh_context_rejects_non_leaf_lock_when_abort_disabled_for_test() {
        let l5 = LeveledRwLock::<LEVEL_ADDRESS_SPACE, u32>::new(0);
        let _veh = VehContextGuard::enter_with_abort(false);
        let _g5 = l5.read();
    }
}

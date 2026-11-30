//! Strict lock hierarchy (`L0 < L1 < L2 < L3 < L4 < L5 < L6`), pre-lock
//! [`SubmitCredits`], and portable zero-alloc [`HostSrwLock`] (Windows `SRWLOCK`, Linux
//! `SYS_futex` backoff) for Level 6 stripes.
//!
//! In `debug_assertions` and `#[cfg(test)]` builds, every acquisition validates
//! against an async-signal-safe, lock-free thread-local table of held `(level, stripe_opt)` pairs:
//! - Acquiring `(level, stripe)` is legal iff:
//!   - `level > max_held_level`, OR
//!   - `level == 6 && max_held_level == 6 && stripe > max_held_l6_stripe`.
//! - Any reentrancy (same level, same stripe) or lock inversion panics (or aborts inside a
//!   [`VehContextGuard`]) immediately BEFORE blocking.

mod credits;
mod debug_tracker;
mod srw;

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};

use parking_lot::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

pub use credits::{DEFAULT_SUBMIT_CREDITS, SubmitCreditPermit, SubmitCredits};
pub use debug_tracker::{
    VehContextGuard, abort_on_veh_lock_violation, is_in_veh_context,
    set_abort_on_veh_lock_violation,
};
pub use srw::HostSrwLock;

use debug_tracker::LockOrderToken;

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
// ProtectStripeLock<T> (Level 6 Leaf)
// ============================================================================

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
        let token = LockOrderToken::enter(LEVEL_PROTECT_STRIPE, i16::from(self.stripe_idx));
        self.raw.lock_raw();
        ProtectStripeGuard {
            lock: self,
            _token: token,
        }
    }

    /// Attempts to acquire the Level 6 stripe lock without blocking.
    #[inline]
    pub fn try_lock(&self) -> Option<ProtectStripeGuard<'_, T>> {
        let token = LockOrderToken::enter(LEVEL_PROTECT_STRIPE, i16::from(self.stripe_idx));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::MemoryError;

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

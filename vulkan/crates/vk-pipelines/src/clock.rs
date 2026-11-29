//! Injectable monotonic millisecond clock enabling deterministic instant unit tests.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, MutexGuard};

/// Injectable monotonic millisecond clock enabling deterministic instant unit tests.
pub trait Clock: Send + Sync {
    /// Returns monotonic elapsed milliseconds.
    fn now_ms(&self) -> u64;

    /// Waits on `condvar` up to `timeout_ms` clock milliseconds (or until notified).
    fn wait_timeout<'a, T>(
        &self,
        cv: &Condvar,
        guard: MutexGuard<'a, T>,
        timeout_ms: u64,
    ) -> MutexGuard<'a, T>;
}

/// Real monotonic wall-clock implementation backed by [`Instant`].
#[derive(Debug)]
pub struct MonotonicClock {
    origin: Instant,
}

impl MonotonicClock {
    /// Creates a new monotonic clock anchored at the current instant.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    #[inline]
    fn now_ms(&self) -> u64 {
        self.origin.elapsed().as_millis() as u64
    }

    #[inline]
    fn wait_timeout<'a, T>(
        &self,
        cv: &Condvar,
        mut guard: MutexGuard<'a, T>,
        timeout_ms: u64,
    ) -> MutexGuard<'a, T> {
        let _ = cv.wait_for(&mut guard, Duration::from_millis(timeout_ms.max(1)));
        guard
    }
}

/// Deterministic fake clock for instant unit tests without real wall-clock sleeps.
#[derive(Debug, Default)]
pub struct FakeClock {
    now_ms: AtomicU64,
}

impl FakeClock {
    /// Creates a fake clock starting at `initial_ms`.
    pub const fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_ms),
        }
    }

    /// Advances the clock by `delta_ms` milliseconds and returns the new timestamp.
    #[inline]
    pub fn advance_ms(&self, delta_ms: u64) -> u64 {
        self.now_ms.fetch_add(delta_ms, Ordering::SeqCst) + delta_ms
    }

    /// Sets the clock to an exact timestamp `ms`.
    #[inline]
    pub fn set_ms(&self, ms: u64) {
        self.now_ms.store(ms, Ordering::SeqCst);
    }
}

impl Clock for FakeClock {
    #[inline]
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }

    #[inline]
    fn wait_timeout<'a, T>(
        &self,
        cv: &Condvar,
        mut guard: MutexGuard<'a, T>,
        _timeout_ms: u64,
    ) -> MutexGuard<'a, T> {
        // Short real-time poll fallback ensures waiters wake immediately on
        // `notify_clock_advanced()` and also observe advances without explicit notification.
        let _ = cv.wait_for(&mut guard, Duration::from_millis(1));
        guard
    }
}

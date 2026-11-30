//! Pre-lock bounded [`SubmitCredits`] semaphore (capacity 64 default).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::{Condvar, Mutex};

use super::debug_tracker;
use crate::error::MemoryError;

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

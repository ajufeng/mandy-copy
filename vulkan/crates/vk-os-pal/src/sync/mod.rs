//! Wait-on-address (`AtomicU64`) & NT synchronization primitives (`NtSyncDriver`).
//!
//! - **Linux:** Raw `SYS_futex` (`FUTEX_WAIT_BITSET_PRIVATE` / `FUTEX_WAKE_PRIVATE`) safe for
//!   full 64-bit `AtomicU64` transitions (including upper-32-bit-only updates and `u64::MAX`
//!   device-lost wakeups), plus `/dev/ntsync` ioctl driver (`NTSYNC_IOC_CREATE_{SEM,MUTEX,EVENT}`,
//!   `NTSYNC_IOC_WAIT_{ANY,ALL}`) with an automatic in-process fallback when `/dev/ntsync` is
//!   unavailable.
//! - **Windows:** `WaitOnAddress` / `WakeByAddressSingle` / `WakeByAddressAll` (`api-ms-win-core-synch-l1-2-0.dll`)
//!   plus portable in-process [`NtSyncDriver`] support.

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(windows)]
pub mod windows;

/// Signals a native OS Win32 event `HANDLE` (`SetEvent` on Windows; always `false` elsewhere).
#[inline]
pub fn signal_native_event_handle(handle: usize) -> bool {
    #[cfg(windows)]
    {
        windows::signal_native_event_handle(handle)
    }
    #[cfg(not(windows))]
    {
        let _ = handle;
        false
    }
}

/// Sets the calling thread's native Win32 last-error code (`SetLastError` on Windows; no-op elsewhere).
#[inline]
pub fn set_native_last_error(code: u32) {
    #[cfg(windows)]
    {
        windows::set_native_last_error(code);
    }
    #[cfg(not(windows))]
    {
        let _ = code;
    }
}

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::error::PalError;

/// Maximum number of objects supported in a single `wait_any` / `wait_all` call
/// (`NTSYNC_MAX_WAIT_COUNT` / Win32 `MAXIMUM_WAIT_OBJECTS`).
pub const MAX_WAIT_OBJECTS: usize = 64;

/// Outcome returned by [`wait_on_address_u64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaitResult {
    /// The thread blocked and woke up after the 64-bit value changed from `undesired`.
    Woken,
    /// The 64-bit value already differed from `undesired` without blocking.
    ValueChanged,
    /// The timeout elapsed while the value remained equal to `undesired`.
    TimedOut,
    /// The wait was interrupted by a signal before completion.
    Interrupted,
}

/// Active backend backing an [`NtSyncDriver`] instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NtSyncBackendKind {
    /// Linux kernel `/dev/ntsync` character device ioctls.
    KernelNtSync,
    /// Portable in-process mutex/condvar implementation (zero daemon IPC).
    UserspaceFallback,
}

/// Result returned by [`NtSyncDriver::wait_any`] and [`NtSyncDriver::wait_all`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NtWaitResult {
    /// Wait succeeded; contains the 0-based index of the satisfied object (`0` for `wait_all`).
    Signaled(usize),
    /// Wait acquired an abandoned mutex; contains the 0-based object index (`WAIT_ABANDONED_0 + idx`).
    Abandoned(usize),
    /// Timeout expired before the wait condition could be satisfied.
    TimedOut,
}

/// Waits while `*addr == undesired`, returning once `*addr != undesired` or `timeout` elapses.
///
/// Safe for arbitrary 64-bit transitions including upper-32-bit-only updates and `u64::MAX`
/// device-lost broadcasts.
#[inline]
pub fn wait_on_address_u64(
    addr: &AtomicU64,
    undesired: u64,
    timeout: Option<Duration>,
) -> WaitResult {
    #[cfg(target_os = "linux")]
    {
        linux::wait_on_address_u64(addr, undesired, timeout)
    }
    #[cfg(windows)]
    {
        windows::wait_on_address_u64(addr, undesired, timeout)
    }
}

/// Wakes one thread waiting on `addr`.
#[inline]
pub fn wake_by_address_single(addr: &AtomicU64) {
    #[cfg(target_os = "linux")]
    {
        linux::wake_by_address_single(addr);
    }
    #[cfg(windows)]
    {
        windows::wake_by_address_single(addr);
    }
}

/// Wakes all threads waiting on `addr`.
#[inline]
pub fn wake_by_address_all(addr: &AtomicU64) {
    #[cfg(target_os = "linux")]
    {
        linux::wake_by_address_all(addr);
    }
    #[cfg(windows)]
    {
        windows::wake_by_address_all(addr);
    }
}

#[cfg(target_os = "linux")]
pub use linux::{NtSyncDriver, NtSyncObject};
#[cfg(windows)]
pub use windows::{NtSyncDriver, NtSyncObject};

// ============================================================================
// Portable In-Process NT Sync Fallback (Shared by Linux fallback & Windows)
// ============================================================================

#[derive(Clone, Debug)]
enum UserspaceEntry {
    Semaphore { count: u32, max: u32 },
    Mutex { owner: u32, count: u32, abandoned: bool },
    Event { manual: bool, signaled: bool },
}

impl UserspaceEntry {
    fn is_signaled(&self, owner: u32) -> bool {
        match *self {
            Self::Semaphore { count, .. } => count > 0,
            Self::Mutex {
                owner: cur_owner,
                count,
                ..
            } => count == 0 || (owner != 0 && cur_owner == owner),
            Self::Event { signaled, .. } => signaled,
        }
    }

    /// Consumes/acquires the object once `is_signaled(owner)` is true.
    /// Returns `true` if an abandoned mutex was acquired.
    fn acquire(&mut self, owner: u32) -> bool {
        match self {
            Self::Semaphore { count, .. } => {
                *count -= 1;
                false
            }
            Self::Mutex {
                owner: cur_owner,
                count,
                abandoned,
            } => {
                let was_abandoned = *abandoned;
                *abandoned = false;
                if *count == 0 {
                    *cur_owner = owner;
                    *count = 1;
                } else {
                    *count = count.saturating_add(1);
                }
                was_abandoned
            }
            Self::Event { manual, signaled } => {
                if !*manual {
                    *signaled = false;
                }
                false
            }
        }
    }
}

#[derive(Default)]
struct UserspaceTable {
    entries: Vec<Option<UserspaceEntry>>,
    free_ids: Vec<usize>,
}

/// Portable in-process NT synchronization state with exact atomic `wait_any` / `wait_all` semantics.
pub(crate) struct UserspaceNtSync {
    state: Mutex<UserspaceTable>,
    cv: Condvar,
}

impl UserspaceNtSync {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(UserspaceTable::default()),
            cv: Condvar::new(),
        })
    }

    fn insert(&self, entry: UserspaceEntry) -> usize {
        let mut table = self.state.lock();
        if let Some(id) = table.free_ids.pop() {
            table.entries[id] = Some(entry);
            id
        } else {
            let id = table.entries.len();
            table.entries.push(Some(entry));
            id
        }
    }

    pub(crate) fn remove(&self, id: usize) {
        let mut table = self.state.lock();
        if let Some(slot) = table.entries.get_mut(id)
            && slot.is_some()
        {
            *slot = None;
            table.free_ids.push(id);
        }
    }

    pub(crate) fn create_semaphore(&self, count: u32, max: u32) -> Result<usize, PalError> {
        if max == 0 || count > max {
            return Err(PalError::InvalidArgument {
                detail: "semaphore requires max > 0 and count <= max",
            });
        }
        Ok(self.insert(UserspaceEntry::Semaphore { count, max }))
    }

    pub(crate) fn create_mutex(&self, owner: u32, count: u32) -> Result<usize, PalError> {
        if (owner == 0) != (count == 0) {
            return Err(PalError::InvalidArgument {
                detail: "mutex owner and count must either both be 0 or both non-zero",
            });
        }
        Ok(self.insert(UserspaceEntry::Mutex {
            owner,
            count,
            abandoned: false,
        }))
    }

    pub(crate) fn create_event(&self, manual: bool, signaled: bool) -> usize {
        self.insert(UserspaceEntry::Event { manual, signaled })
    }

    pub(crate) fn release_semaphore(&self, id: usize, add: u32) -> Result<u32, PalError> {
        let mut table = self.state.lock();
        let Some(Some(UserspaceEntry::Semaphore { count, max })) = table.entries.get_mut(id) else {
            return Err(PalError::InvalidArgument {
                detail: "handle is not a semaphore",
            });
        };
        let prev = *count;
        let next = prev.checked_add(add).ok_or(PalError::InvalidArgument {
            detail: "semaphore release overflow",
        })?;
        if next > *max {
            return Err(PalError::InvalidArgument {
                detail: "semaphore release exceeds max",
            });
        }
        *count = next;
        self.cv.notify_all();
        Ok(prev)
    }

    pub(crate) fn unlock_mutex(&self, id: usize, owner: u32) -> Result<u32, PalError> {
        let mut table = self.state.lock();
        let Some(Some(UserspaceEntry::Mutex {
            owner: cur_owner,
            count,
            ..
        })) = table.entries.get_mut(id)
        else {
            return Err(PalError::InvalidArgument {
                detail: "handle is not a mutex",
            });
        };
        if *count == 0 || *cur_owner != owner {
            return Err(PalError::InvalidArgument {
                detail: "caller does not own mutex",
            });
        }
        let prev = *count;
        *count -= 1;
        if *count == 0 {
            *cur_owner = 0;
            self.cv.notify_all();
        }
        Ok(prev)
    }

    pub(crate) fn kill_mutex(&self, id: usize, owner: u32) -> Result<(), PalError> {
        if owner == 0 {
            return Err(PalError::InvalidArgument {
                detail: "kill_mutex requires a non-zero owner",
            });
        }
        let mut table = self.state.lock();
        let Some(Some(UserspaceEntry::Mutex {
            owner: cur_owner,
            count,
            abandoned,
        })) = table.entries.get_mut(id)
        else {
            return Err(PalError::InvalidArgument {
                detail: "handle is not a mutex",
            });
        };
        if *count == 0 || *cur_owner != owner {
            return Err(PalError::InvalidArgument {
                detail: "mutex is not owned by the specified owner",
            });
        }
        *cur_owner = 0;
        *count = 0;
        *abandoned = true;
        self.cv.notify_all();
        Ok(())
    }

    pub(crate) fn set_event(&self, id: usize) -> Result<bool, PalError> {
        let mut table = self.state.lock();
        let Some(Some(UserspaceEntry::Event { signaled, .. })) = table.entries.get_mut(id) else {
            return Err(PalError::InvalidArgument {
                detail: "handle is not an event",
            });
        };
        let prev = *signaled;
        *signaled = true;
        self.cv.notify_all();
        Ok(prev)
    }

    pub(crate) fn reset_event(&self, id: usize) -> Result<bool, PalError> {
        let mut table = self.state.lock();
        let Some(Some(UserspaceEntry::Event { signaled, .. })) = table.entries.get_mut(id) else {
            return Err(PalError::InvalidArgument {
                detail: "handle is not an event",
            });
        };
        let prev = *signaled;
        *signaled = false;
        Ok(prev)
    }

    pub(crate) fn wait_any(
        &self,
        ids: &[usize],
        owner: u32,
        timeout: Option<Duration>,
    ) -> Result<NtWaitResult, PalError> {
        if ids.is_empty() || ids.len() > MAX_WAIT_OBJECTS {
            return Err(PalError::InvalidArgument {
                detail: "wait_any object count must be in 1..=64",
            });
        }
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut table = self.state.lock();
        loop {
            for (idx, &id) in ids.iter().enumerate() {
                let Some(Some(entry)) = table.entries.get_mut(id) else {
                    return Err(PalError::InvalidArgument {
                        detail: "invalid wait object handle",
                    });
                };
                if entry.is_signaled(owner) {
                    let abandoned = entry.acquire(owner);
                    return Ok(if abandoned {
                        NtWaitResult::Abandoned(idx)
                    } else {
                        NtWaitResult::Signaled(idx)
                    });
                }
            }
            if let Some(dl) = deadline {
                if self.cv.wait_until(&mut table, dl).timed_out() {
                    return Ok(NtWaitResult::TimedOut);
                }
            } else {
                self.cv.wait(&mut table);
            }
        }
    }

    pub(crate) fn wait_all(
        &self,
        ids: &[usize],
        owner: u32,
        timeout: Option<Duration>,
    ) -> Result<NtWaitResult, PalError> {
        if ids.is_empty() || ids.len() > MAX_WAIT_OBJECTS {
            return Err(PalError::InvalidArgument {
                detail: "wait_all object count must be in 1..=64",
            });
        }
        // Reject duplicate handles in wait_all (matches NT kernel & /dev/ntsync EINVAL).
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                if ids[i] == ids[j] {
                    return Err(PalError::InvalidArgument {
                        detail: "wait_all forbids duplicate object handles",
                    });
                }
            }
        }
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut table = self.state.lock();
        loop {
            let mut all_ready = true;
            for &id in ids {
                let Some(Some(entry)) = table.entries.get(id) else {
                    return Err(PalError::InvalidArgument {
                        detail: "invalid wait object handle",
                    });
                };
                if !entry.is_signaled(owner) {
                    all_ready = false;
                    break;
                }
            }
            if all_ready {
                let mut any_abandoned = false;
                for &id in ids {
                    if let Some(Some(entry)) = table.entries.get_mut(id)
                        && entry.acquire(owner)
                    {
                        any_abandoned = true;
                    }
                }
                return Ok(if any_abandoned {
                    NtWaitResult::Abandoned(0)
                } else {
                    NtWaitResult::Signaled(0)
                });
            }
            if let Some(dl) = deadline {
                if self.cv.wait_until(&mut table, dl).timed_out() {
                    return Ok(NtWaitResult::TimedOut);
                }
            } else {
                self.cv.wait(&mut table);
            }
        }
    }
}

//! Windows wait-on-address (`WaitOnAddress` / `WakeByAddressSingle` / `WakeByAddressAll`)
//! and portable in-process [`NtSyncDriver`].

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{ERROR_TIMEOUT, GetLastError};
use windows_sys::Win32::System::Threading::{
    INFINITE, WaitOnAddress, WakeByAddressAll, WakeByAddressSingle,
};

use crate::error::PalError;
use crate::sync::{MAX_WAIT_OBJECTS, NtSyncBackendKind, NtWaitResult, UserspaceNtSync, WaitResult};

/// Waits while `*addr == undesired` using Win32 `WaitOnAddress` (`api-ms-win-core-synch-l1-2-0.dll`).
pub fn wait_on_address_u64(
    addr: &AtomicU64,
    undesired: u64,
    timeout: Option<Duration>,
) -> WaitResult {
    if addr.load(Ordering::Acquire) != undesired {
        return WaitResult::ValueChanged;
    }
    if timeout == Some(Duration::ZERO) {
        return WaitResult::TimedOut;
    }

    let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
    loop {
        if addr.load(Ordering::Acquire) != undesired {
            return WaitResult::Woken;
        }
        let wait_ms = match deadline {
            None => INFINITE,
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    return WaitResult::TimedOut;
                }
                let rem_ms = dl.saturating_duration_since(now).as_millis();
                // Clamp below `INFINITE` (`u32::MAX`) so finite long waits loop instead of waiting forever.
                rem_ms.clamp(1, (INFINITE - 1) as u128) as u32
            }
        };
        let compare = undesired;
        // SAFETY: `addr` and `compare` are valid 8-byte aligned pointers for the duration of `WaitOnAddress`.
        let ok = unsafe {
            WaitOnAddress(
                addr as *const AtomicU64 as *const c_void,
                &compare as *const u64 as *const c_void,
                core::mem::size_of::<u64>(),
                wait_ms,
            )
        };
        if ok == 0 {
            // SAFETY: `GetLastError` is safe immediately following a failed Win32 API call.
            let err = unsafe { GetLastError() };
            if err == ERROR_TIMEOUT {
                if addr.load(Ordering::Acquire) != undesired {
                    return WaitResult::Woken;
                }
                if let Some(dl) = deadline
                    && Instant::now() >= dl
                {
                    return WaitResult::TimedOut;
                }
            } else {
                // Unexpected Win32 error: return cleanly rather than spinning indefinitely.
                return if addr.load(Ordering::Acquire) != undesired {
                    WaitResult::Woken
                } else {
                    WaitResult::Interrupted
                };
            }
        }
    }
}

/// Wakes a single thread waiting on `addr` via Win32 `WakeByAddressSingle`.
#[inline]
pub fn wake_by_address_single(addr: &AtomicU64) {
    // SAFETY: `addr` is a valid non-null address.
    unsafe {
        WakeByAddressSingle(addr as *const AtomicU64 as *const c_void);
    }
}

/// Wakes all threads waiting on `addr` via Win32 `WakeByAddressAll`.
#[inline]
pub fn wake_by_address_all(addr: &AtomicU64) {
    // SAFETY: `addr` is a valid non-null address.
    unsafe {
        WakeByAddressAll(addr as *const AtomicU64 as *const c_void);
    }
}

/// Portable NT synchronization object handle on Windows builds.
pub struct NtSyncObject {
    table: Arc<UserspaceNtSync>,
    id: usize,
}

impl Drop for NtSyncObject {
    fn drop(&mut self) {
        self.table.remove(self.id);
    }
}

impl NtSyncObject {
    /// Releases `add` units on a semaphore, returning its previous count.
    pub fn release_semaphore(&self, add: u32) -> Result<u32, PalError> {
        self.table.release_semaphore(self.id, add)
    }

    /// Unlocks a mutex owned by `owner`, returning its previous recursion count.
    pub fn unlock_mutex(&self, owner: u32) -> Result<u32, PalError> {
        self.table.unlock_mutex(self.id, owner)
    }

    /// Marks a mutex owned by `owner` as abandoned.
    pub fn kill_mutex(&self, owner: u32) -> Result<(), PalError> {
        self.table.kill_mutex(self.id, owner)
    }

    /// Signals an event, returning its previous signaled state.
    pub fn set_event(&self) -> Result<bool, PalError> {
        self.table.set_event(self.id)
    }

    /// Resets an event to unsignaled, returning its previous signaled state.
    pub fn reset_event(&self) -> Result<bool, PalError> {
        self.table.reset_event(self.id)
    }
}

/// Portable NT synchronization driver on Windows builds.
pub struct NtSyncDriver {
    table: Arc<UserspaceNtSync>,
}

impl NtSyncDriver {
    /// Creates an in-process NT synchronization driver.
    pub fn open_or_fallback() -> Self {
        Self::new_fallback()
    }

    /// Creates an in-process NT synchronization driver.
    pub fn new_fallback() -> Self {
        Self {
            table: UserspaceNtSync::new(),
        }
    }

    /// Returns [`NtSyncBackendKind::UserspaceFallback`] on Windows.
    #[inline]
    pub const fn backend_kind(&self) -> NtSyncBackendKind {
        NtSyncBackendKind::UserspaceFallback
    }

    /// Creates an NT semaphore.
    pub fn create_semaphore(&self, count: u32, max: u32) -> Result<NtSyncObject, PalError> {
        let id = self.table.create_semaphore(count, max)?;
        Ok(NtSyncObject {
            table: Arc::clone(&self.table),
            id,
        })
    }

    /// Creates an NT mutex.
    pub fn create_mutex(&self, owner: u32, count: u32) -> Result<NtSyncObject, PalError> {
        let id = self.table.create_mutex(owner, count)?;
        Ok(NtSyncObject {
            table: Arc::clone(&self.table),
            id,
        })
    }

    /// Creates an NT event.
    pub fn create_event(&self, manual: bool, signaled: bool) -> Result<NtSyncObject, PalError> {
        let id = self.table.create_event(manual, signaled);
        Ok(NtSyncObject {
            table: Arc::clone(&self.table),
            id,
        })
    }

    /// Waits until ANY object in `objs` becomes signaled.
    pub fn wait_any(
        &self,
        objs: &[&NtSyncObject],
        owner: u32,
        timeout: Option<Duration>,
    ) -> Result<NtWaitResult, PalError> {
        let mut ids = [0usize; MAX_WAIT_OBJECTS];
        if objs.len() > MAX_WAIT_OBJECTS {
            return Err(PalError::InvalidArgument {
                detail: "wait_any object count exceeds 64",
            });
        }
        for (slot, obj) in ids.iter_mut().zip(objs.iter()) {
            if !Arc::ptr_eq(&self.table, &obj.table) {
                return Err(PalError::InvalidArgument {
                    detail: "ntsync object belongs to a different NtSyncDriver instance",
                });
            }
            *slot = obj.id;
        }
        self.table.wait_any(&ids[..objs.len()], owner, timeout)
    }

    /// Atomically waits until ALL objects in `objs` are simultaneously signaled.
    pub fn wait_all(
        &self,
        objs: &[&NtSyncObject],
        owner: u32,
        timeout: Option<Duration>,
    ) -> Result<NtWaitResult, PalError> {
        let mut ids = [0usize; MAX_WAIT_OBJECTS];
        if objs.len() > MAX_WAIT_OBJECTS {
            return Err(PalError::InvalidArgument {
                detail: "wait_all object count exceeds 64",
            });
        }
        for (slot, obj) in ids.iter_mut().zip(objs.iter()) {
            if !Arc::ptr_eq(&self.table, &obj.table) {
                return Err(PalError::InvalidArgument {
                    detail: "ntsync object belongs to a different NtSyncDriver instance",
                });
            }
            *slot = obj.id;
        }
        self.table.wait_all(&ids[..objs.len()], owner, timeout)
    }
}

/// Signals a native Win32 `HANDLE` event (`kernel32!SetEvent`), returning `true` on success.
///
/// Used by portable Xbox shims (`dstorage_xs`, `xapu`) when a guest running under Windows/Wine
/// passes a native Win32 event handle created via `kernel32!CreateEventW`.
pub fn signal_native_event_handle(handle: usize) -> bool {
    if handle == 0 {
        return false;
    }
    // SAFETY: Caller passes an opaque Win32 event `HANDLE`; `SetEvent` validates the handle table
    // entry safely and returns `0` (`ERROR_INVALID_HANDLE`) if invalid.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(handle as *mut core::ffi::c_void) != 0 }
}

/// Sets the calling thread's native Win32 last-error code (`kernel32!SetLastError`).
#[inline]
pub fn set_native_last_error(code: u32) {
    // SAFETY: `SetLastError` is always safe to call on any Win32 thread.
    unsafe { windows_sys::Win32::Foundation::SetLastError(code) };
}

//! Native Linux x86-64 **`extern "win64"`** Win32 process & thread control shims
//! (`GetCurrentProcess`, `GetProcessId`, `TerminateProcess`, `SetProcessPriorityBoost`,
//! `GetCurrentThreadStackLimits`, `GetThreadPriority`, `SetThreadPriority`,
//! `GetThreadGroupAffinity`, `SetThreadGroupAffinity`, `SetThreadAffinityMask`,
//! `SetThreadIdealProcessorEx`, `OpenThread`, `IsProcessorFeaturePresent`).

#![allow(non_snake_case)]

use std::ptr;
use std::sync::atomic::Ordering;

use crate::abi::{
    CURRENT_PROCESS_PSEUDO_HANDLE, CURRENT_THREAD_PSEUDO_HANDLE, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, FALSE, TRUE, checked_mut, checked_ref, checked_write, hle_ffi_guard,
};
use crate::host_state::{HandleEntry, HleHostState, current_tid_u32, with_active_host};
use crate::win32_fs_crt::ExitProcess;

/// Windows `GROUP_AFFINITY` (16 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

/// Windows `PROCESSOR_NUMBER` (4 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
}

fn default_cpu_mask() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 64))
        .unwrap_or(8);
    if cpus >= 64 {
        usize::MAX
    } else {
        (1usize << cpus) - 1
    }
}

fn resolve_tid(host: &HleHostState, h_thread: usize) -> Option<u32> {
    if h_thread == CURRENT_THREAD_PSEUDO_HANDLE {
        return Some(current_tid_u32());
    }
    host.handles.lock().get_thread_tid(h_thread)
}

/// `kernelbase!GetCurrentProcess` (`extern "win64"`): returns `(HANDLE)-1`.
pub extern "win64" fn GetCurrentProcess() -> usize {
    CURRENT_PROCESS_PSEUDO_HANDLE
}

/// `kernelbase!GetProcessId` (`extern "win64"`).
pub extern "win64" fn GetProcessId(h_process: usize) -> u32 {
    hle_ffi_guard(0, || {
        with_active_host(std::process::id(), |host| {
            if h_process == CURRENT_PROCESS_PSEUDO_HANDLE || h_process == 0 {
                host.process_id
            } else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                0
            }
        })
    })
}

/// `kernelbase!TerminateProcess` (`extern "win64"`).
pub extern "win64" fn TerminateProcess(h_process: usize, u_exit_code: u32) -> i32 {
    if h_process == CURRENT_PROCESS_PSEUDO_HANDLE {
        ExitProcess(u_exit_code);
        return TRUE;
    }
    with_active_host((), |h| h.set_last_error(ERROR_INVALID_HANDLE));
    FALSE
}

/// `kernelbase!SetProcessPriorityBoost` (`extern "win64"`).
pub extern "win64" fn SetProcessPriorityBoost(_h_process: usize, _disable_boost: i32) -> i32 {
    TRUE
}

/// `kernelbase!GetCurrentThreadStackLimits` (`extern "win64"`).
///
/// # Safety
/// `low_limit` and `high_limit` must be valid aligned writable `*mut usize`.
pub unsafe extern "win64" fn GetCurrentThreadStackLimits(
    low_limit: *mut usize,
    high_limit: *mut usize,
) {
    hle_ffi_guard((), || {
        let local: usize = 0;
        let sp = ptr::addr_of!(local) as usize;
        let high = (sp.saturating_add(0x1_0000)) & !0xFFF;
        let low = high.saturating_sub(8 * 1024 * 1024);
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe {
            checked_write(low_limit, low);
            checked_write(high_limit, high);
        }
    });
}

/// `kernelbase!GetThreadPriority` (`extern "win64"`).
pub extern "win64" fn GetThreadPriority(h_thread: usize) -> i32 {
    hle_ffi_guard(i32::MAX, || {
        with_active_host(0, |host| {
            let Some(tid) = resolve_tid(host, h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return i32::MAX;
            };
            host.ext
                .lock()
                .thread_priorities
                .get(&tid)
                .copied()
                .unwrap_or(0)
        })
    })
}

/// `kernelbase!SetThreadPriority` (`extern "win64"`).
pub extern "win64" fn SetThreadPriority(h_thread: usize, n_priority: i32) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(tid) = resolve_tid(host, h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            host.ext.lock().thread_priorities.insert(tid, n_priority);
            TRUE
        })
    })
}

/// `kernelbase!GetThreadGroupAffinity` (`extern "win64"`).
///
/// # Safety
/// `group_affinity` must be a valid aligned writable [`GroupAffinity`].
pub unsafe extern "win64" fn GetThreadGroupAffinity(
    h_thread: usize,
    group_affinity: *mut GroupAffinity,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(tid) = resolve_tid(host, h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            // SAFETY: Validated non-null and aligned by `checked_mut`.
            let Some(out) = (unsafe { checked_mut(group_affinity) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let mask = host
                .ext
                .lock()
                .thread_affinities
                .get(&tid)
                .copied()
                .unwrap_or_else(default_cpu_mask);
            *out = GroupAffinity {
                mask,
                group: 0,
                reserved: [0; 3],
            };
            TRUE
        })
    })
}

/// `kernelbase!SetThreadGroupAffinity` (`extern "win64"`).
///
/// # Safety
/// `new_aff` must be aligned readable; `prev_aff`, if non-null, aligned writable.
pub unsafe extern "win64" fn SetThreadGroupAffinity(
    h_thread: usize,
    new_aff: *const GroupAffinity,
    prev_aff: *mut GroupAffinity,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(tid) = resolve_tid(host, h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            // SAFETY: Validated non-null and aligned by `checked_ref`.
            let Some(&aff) = (unsafe { checked_ref(new_aff) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let prev = host
                .ext
                .lock()
                .thread_affinities
                .insert(tid, aff.mask)
                .unwrap_or_else(default_cpu_mask);
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe {
                checked_write(
                    prev_aff,
                    GroupAffinity {
                        mask: prev,
                        group: 0,
                        reserved: [0; 3],
                    },
                )
            };
            TRUE
        })
    })
}

/// `kernelbase!SetThreadAffinityMask` (`extern "win64"`).
pub extern "win64" fn SetThreadAffinityMask(h_thread: usize, mask: usize) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if mask == 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let Some(tid) = resolve_tid(host, h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            };
            host.ext
                .lock()
                .thread_affinities
                .insert(tid, mask)
                .unwrap_or_else(default_cpu_mask)
        })
    })
}

/// `kernelbase!SetThreadIdealProcessorEx` (`extern "win64"`).
///
/// # Safety
/// `prev`, if non-null, must be aligned writable.
pub unsafe extern "win64" fn SetThreadIdealProcessorEx(
    h_thread: usize,
    ideal: *const ProcessorNumber,
    prev: *mut ProcessorNumber,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if resolve_tid(host, h_thread).is_none() || ideal.is_null() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(prev, ProcessorNumber::default()) };
            TRUE
        })
    })
}

/// `kernelbase!OpenThread` (`extern "win64"`): returns a real closable handle in `host.handles`.
pub extern "win64" fn OpenThread(
    _dw_desired_access: u32,
    _b_inherit_handle: i32,
    dw_thread_id: u32,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let found = host
                .threads
                .lock()
                .iter()
                .find(|t| t.tid.load(Ordering::Acquire) == dw_thread_id)
                .cloned();
            if let Some(rec) = found {
                return host.handles.lock().insert(HandleEntry::Thread(rec));
            }
            if dw_thread_id == current_tid_u32() {
                return host
                    .handles
                    .lock()
                    .insert(HandleEntry::ThreadAlias(dw_thread_id));
            }
            host.set_last_error(ERROR_INVALID_PARAMETER);
            0
        })
    })
}

/// `kernelbase!IsProcessorFeaturePresent` (`extern "win64"`): reports standard x86-64 baseline features.
pub extern "win64" fn IsProcessorFeaturePresent(feature: u32) -> i32 {
    match feature {
        2 | 6 | 8 | 10 | 12 | 13 | 14 | 17 | 23 | 39 | 40 => TRUE,
        _ => FALSE,
    }
}

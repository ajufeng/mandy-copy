//! Native Linux x86-64 **`extern "win64"`** `kernelbase.dll` / `kernel32.dll` HLE shims.
//!
//! Every exported function uses the exact Microsoft x64 ABI (`extern "win64"`), catches Rust
//! panics via [`hle_ffi_guard`], validates guest pointers, enforces W^X on virtual memory, and
//! delegates to `vk-os-pal` (`HostVirtualMemory`, `NtSyncDriver`, `wait_on_address_u64`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use vk_os_pal::{
    MAX_WAIT_OBJECTS, NtWaitResult, PAGE_GRANULARITY, VirtualMemoryPal, WaitResult,
    wait_on_address_u64, wake_by_address_all,
};

use crate::abi::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_TIMEOUT, FALSE, INFINITE, MEM_4MB_PAGES, MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT,
    MEM_DECOMMIT, MEM_GRAPHICS, MEM_LARGE_PAGES, MEM_PHYSICAL, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_RESERVE, MEM_TOP_DOWN, MemoryBasicInformation, PAGE_NOACCESS, TRUE,
    WAIT_ABANDONED_0, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT, checked_ref, checked_slice,
    checked_write, hle_ffi_guard, win32_prot_to_pal,
};
use crate::host_state::{HandleEntry, current_tid_u32, with_active_host};
use crate::threads::check_suspend_checkpoint;
use crate::win32_sync::SRW_EXCLUSIVE_BIT;

pub use crate::host_state::{ActiveHleGuard, HleHostState};
pub use crate::kernelbase_sys::{
    CreateFileW, GetCurrentProcessId, GetCurrentThreadId, GetFileSizeEx, GetLastError,
    GetModuleHandleW, GetOverlappedResult, GetOverlappedResultEx, GetProcAddress, Overlapped,
    QueryPerformanceCounter, QueryPerformanceFrequency, ReadFile, SetLastError, TlsAlloc, TlsFree,
    TlsGetValue, TlsSetValue,
};
pub use crate::ntdll::{
    GetSystemInfo, GlobalMemoryStatusEx, NtQueryVirtualMemory, RtlAddFunctionTable,
    RtlDeleteFunctionTable, RtlLookupFunctionEntry,
};
pub use crate::threads::{
    CreateThread, ExitThread, GetCurrentThread, GetExitCodeThread, ResumeThread,
    SetThreadDescription, SuspendThread,
};

/// Static address-hashed sequence buckets backing arbitrary-width (`1/2/4/8`-byte) `WaitOnAddress`
/// via `vk_os_pal::wait_on_address_u64` without ever constructing an `&AtomicU64` over a narrow
/// guest variable.
const WAIT_ADDR_BUCKETS: usize = 64;
static WAIT_ADDR_SEQS: [AtomicU64; WAIT_ADDR_BUCKETS] =
    [const { AtomicU64::new(0) }; WAIT_ADDR_BUCKETS];

#[inline]
fn wait_bucket(addr: usize) -> &'static AtomicU64 {
    let idx = (addr.wrapping_mul(0x9E37_79B9_7F4A_7C15_usize) >> 58) & (WAIT_ADDR_BUCKETS - 1);
    &WAIT_ADDR_SEQS[idx]
}

// ============================================================================
// Virtual Memory (`VirtualAlloc` / `VirtualFree` / `VirtualProtect` / `VirtualQuery`)
// ============================================================================

/// `kernelbase!VirtualAlloc` (`extern "win64"`).
///
/// # Safety
/// `lp_address` is treated strictly as an optional guest virtual address hint or tracked base.
pub unsafe extern "win64" fn VirtualAlloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let action_mask = MEM_COMMIT | MEM_RESERVE;
            let mod_mask =
                MEM_TOP_DOWN | MEM_LARGE_PAGES | MEM_GRAPHICS | MEM_4MB_PAGES | MEM_PHYSICAL;
            if (fl_allocation_type & !(action_mask | mod_mask)) != 0
                || (fl_allocation_type & action_mask) == 0
            {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            }
            let req_addr = lp_address as usize;
            if req_addr != 0
                && (fl_allocation_type & MEM_COMMIT) != 0
                && (fl_allocation_type & MEM_RESERVE) == 0
            {
                match host.commit_reserved_vmem(req_addr, dw_size, fl_protect) {
                    Ok(base) => {
                        if crate::xmem_vmem::vmem_trace_enabled() {
                            eprintln!(
                                "[vmem] VirtualAlloc(COMMIT) req={req_addr:#x} size={dw_size:#x} prot={fl_protect:#x} -> {base:#x}"
                            );
                        }
                        return base as *mut c_void;
                    }
                    Err(code) => {
                        if crate::xmem_vmem::vmem_trace_enabled() {
                            eprintln!(
                                "[vmem] VirtualAlloc(COMMIT) FAILED req={req_addr:#x} size={dw_size:#x} prot={fl_protect:#x} err={code}"
                            );
                        }
                        host.set_last_error(code);
                        return ptr::null_mut();
                    }
                }
            }

            let hint = if req_addr != 0 && req_addr.is_multiple_of(PAGE_GRANULARITY) {
                Some(req_addr)
            } else {
                None
            };
            match host.alloc_vmem(hint, dw_size, fl_allocation_type, fl_protect) {
                Ok(va) => {
                    if crate::xmem_vmem::vmem_trace_enabled() {
                        eprintln!(
                            "[vmem] VirtualAlloc req={req_addr:#x} size={dw_size:#x} type={fl_allocation_type:#x} prot={fl_protect:#x} -> {va:#x}"
                        );
                    }
                    va as *mut c_void
                }
                Err(code) => {
                    if crate::xmem_vmem::vmem_trace_enabled() {
                        eprintln!(
                            "[vmem] VirtualAlloc FAILED req={req_addr:#x} size={dw_size:#x} type={fl_allocation_type:#x} prot={fl_protect:#x} err={code}"
                        );
                    }
                    host.set_last_error(code);
                    ptr::null_mut()
                }
            }
        })
    })
}

/// `kernelbase!VirtualFree` (`extern "win64"`).
///
/// # Safety
/// `lp_address` must be an address previously returned by `VirtualAlloc` with no live references.
pub unsafe extern "win64" fn VirtualFree(
    lp_address: *mut c_void,
    dw_size: usize,
    dw_free_type: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let addr = lp_address as usize;
            if crate::xmem_vmem::vmem_trace_enabled() {
                eprintln!(
                    "[vmem] VirtualFree addr={addr:#x} size={dw_size:#x} type={dw_free_type:#x}"
                );
            }
            if addr == 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            if dw_free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
                || dw_free_type == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
            {
                if dw_size == 0
                    || !addr.is_multiple_of(PAGE_GRANULARITY)
                    || !dw_size.is_multiple_of(PAGE_GRANULARITY)
                {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
                let Some(end) = addr.checked_add(dw_size) else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                };
                // Check `XMemVirtualAlloc` placeholder reservations first (Win32/Xbox split/coalesce).
                let mut xregions = host.xmem_virtual.lock();
                if let Some(region) = xregions.values_mut().find(|r| {
                    r.page_count
                        .checked_mul(PAGE_GRANULARITY)
                        .and_then(|bytes| r.base_va.checked_add(bytes))
                        .is_some_and(|rend| addr >= r.base_va && end <= rend)
                }) {
                    if (dw_free_type & MEM_PRESERVE_PLACEHOLDER) != 0 {
                        let start_slot = (addr - region.base_va) / PAGE_GRANULARITY;
                        let count = dw_size / PAGE_GRANULARITY;
                        for i in 0..count {
                            let idx = start_slot + i;
                            if matches!(region.slots[idx], crate::host_state::XMemSlotState::Mapped { .. }) {
                                let target_va = region.base_va + idx * PAGE_GRANULARITY;
                                host.sync_xmem_unmap_from_address_space(target_va);
                                // SAFETY: Unmapping active 64 KiB view back to placeholder.
                                let _ = unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) };
                                region.slots[idx] = crate::host_state::XMemSlotState::Placeholder;
                            }
                        }
                    }
                    return TRUE;
                }
                drop(xregions);
                let regions = host.vmem_regions.lock();
                if regions
                    .values()
                    .any(|r| addr >= r.base && end <= r.base.saturating_add(r.size))
                {
                    return TRUE;
                }
                host.set_last_error(ERROR_INVALID_ADDRESS);
                return FALSE;
            }
            if dw_free_type == MEM_RELEASE {
                if dw_size != 0 {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
                if let Some(reg) = host.vmem_regions.lock().remove(&addr) {
                    // SAFETY: `reg` was exclusively tracked by `host.vmem_regions` and just removed.
                    let res = unsafe {
                        if reg.is_private_commit {
                            host.vmem.release_private(reg.base, reg.size)
                        } else {
                            host.vmem.release_placeholder(reg.base, reg.size)
                        }
                    };
                    if res.is_ok() {
                        return TRUE;
                    }
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                }
                if crate::xmem::free_xmem_virtual_region(host, addr) {
                    return TRUE;
                }
                host.set_last_error(ERROR_INVALID_ADDRESS);
                FALSE
            } else if dw_free_type == MEM_DECOMMIT {
                let mut regions = host.vmem_regions.lock();
                if let Some(reg) = regions
                    .values_mut()
                    .find(|r| addr >= r.base && addr < r.base.saturating_add(r.size))
                {
                    let effective_len = if dw_size == 0 {
                        if addr != reg.base {
                            host.set_last_error(ERROR_INVALID_PARAMETER);
                            return FALSE;
                        }
                        reg.size
                    } else {
                        dw_size
                    };
                    let Some((start_idx, end_idx)) = reg.granule_range(addr, effective_len) else {
                        host.set_last_error(ERROR_INVALID_ADDRESS);
                        return FALSE;
                    };
                    let decommit_base = reg.base + start_idx * PAGE_GRANULARITY;
                    let decommit_len = (end_idx - start_idx) * PAGE_GRANULARITY;
                    // SAFETY: `[decommit_base, decommit_base + decommit_len)` is a validated
                    // 64 KiB subrange owned exclusively by `host.vmem_regions` under mutex.
                    let res = unsafe { host.vmem.decommit(decommit_base, decommit_len) };
                    if res.is_ok() {
                        for i in start_idx..end_idx {
                            reg.granule_committed[i] = false;
                            reg.granule_protect[i] = PAGE_NOACCESS;
                        }
                        return TRUE;
                    }
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                }
                drop(regions);
                // Also support `VirtualFree(..., MEM_DECOMMIT)` on `XMemVirtualAlloc` regions.
                match crate::xmem_vmem::decommit_xmem_virtual_range(host, addr, dw_size) {
                    Ok(()) => TRUE,
                    Err(code) => {
                        host.set_last_error(code);
                        FALSE
                    }
                }
            } else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                FALSE
            }
        })
    })
}

/// `kernelbase!VirtualProtect` (`extern "win64"`).
///
/// # Safety
/// `lp_address` must lie within a live committed `VirtualAlloc` mapping and `lpfl_old_protect`
/// must be writable.
pub unsafe extern "win64" fn VirtualProtect(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_new_protect: u32,
    lpfl_old_protect: *mut u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let addr = lp_address as usize;
            if crate::xmem_vmem::vmem_trace_enabled() {
                eprintln!(
                    "[vmem] VirtualProtect addr={addr:#x} size={dw_size:#x} prot={fl_new_protect:#x}"
                );
            }
            let Some(pal_prot) = win32_prot_to_pal(fl_new_protect) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            if addr == 0
                || dw_size == 0
                || lpfl_old_protect.is_null()
                || !lpfl_old_protect.is_aligned()
            {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let mut regions = host.vmem_regions.lock();
            if let Some(reg) = regions
                .values_mut()
                .find(|r| addr >= r.base && addr < r.base.saturating_add(r.size))
            {
                let Some((start_idx, end_idx)) = reg.granule_range(addr, dw_size) else {
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                };
                // Every granule in the requested range must be committed (`MEM_COMMIT`).
                if !reg.granule_committed[start_idx..end_idx].iter().all(|&c| c) {
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                }
                let prev_prot = reg.granule_protect[start_idx];
                let prot_base = reg.base + start_idx * PAGE_GRANULARITY;
                let prot_len = (end_idx - start_idx) * PAGE_GRANULARITY;
                // SAFETY: `[prot_base, prot_base + prot_len)` is a validated 64 KiB-aligned
                // committed subrange of our owned region.
                if unsafe { host.vmem.protect_range(prot_base, prot_len, pal_prot) }.is_err() {
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                }
                for p in &mut reg.granule_protect[start_idx..end_idx] {
                    *p = fl_new_protect;
                }
                // SAFETY: `lpfl_old_protect` verified non-null and aligned above.
                unsafe { checked_write(lpfl_old_protect, prev_prot) };
                return TRUE;
            }
            drop(regions);
            match crate::xmem_vmem::protect_xmem_virtual_range(host, addr, dw_size, pal_prot) {
                Ok(prev_prot) => {
                    // SAFETY: `lpfl_old_protect` verified non-null and aligned above.
                    unsafe { checked_write(lpfl_old_protect, prev_prot) };
                    TRUE
                }
                Err(code) => {
                    tracing::warn!(
                        addr = format_args!("{addr:#x}"),
                        size = format_args!("{dw_size:#x}"),
                        prot = format_args!("{fl_new_protect:#x}"),
                        "VirtualProtect failed: address not committed in vmem_regions or xmem_virtual"
                    );
                    host.set_last_error(code);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!VirtualQuery` (`extern "win64"`).
///
/// # Safety
/// `lp_buffer` must point to at least `dw_length` writable bytes.
pub unsafe extern "win64" fn VirtualQuery(
    lp_address: *const c_void,
    lp_buffer: *mut MemoryBasicInformation,
    dw_length: usize,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let required = std::mem::size_of::<MemoryBasicInformation>();
            if dw_length < required || lp_buffer.is_null() || !lp_buffer.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let info = host.query_memory_basic_info(lp_address as usize);
            // SAFETY: `lp_buffer` verified non-null, aligned, and `dw_length >= size_of`.
            unsafe { checked_write(lp_buffer, info) };
            required
        })
    })
}

// ============================================================================
// NT Synchronization (`CreateEventW` / `SetEvent` / `ResetEvent` / `WaitFor*` / `CloseHandle`)
// ============================================================================

/// `kernelbase!CreateEventW` (`extern "win64"`).
///
/// Backed by `vk_os_pal::NtSyncDriver` (`/dev/ntsync` with automatic in-process fallback).
///
/// # Safety
/// `_lp_event_attributes` and `_lp_name` may be null.
pub unsafe extern "win64" fn CreateEventW(
    _lp_event_attributes: *const c_void,
    b_manual_reset: i32,
    b_initial_state: i32,
    _lp_name: *const u16,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            match host
                .ntsync
                .create_event(b_manual_reset != 0, b_initial_state != 0)
            {
                Ok(obj) => host.handles.lock().insert(HandleEntry::Event(Arc::new(obj))),
                Err(_) => {
                    host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    0
                }
            }
        })
    })
}

/// `kernelbase!SetEvent` (`extern "win64"`).
pub extern "win64" fn SetEvent(h_event: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(ev) = host.handles.lock().get_event(h_event) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            if ev.set_event().is_ok() {
                TRUE
            } else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                FALSE
            }
        })
    })
}

/// `kernelbase!ResetEvent` (`extern "win64"`).
pub extern "win64" fn ResetEvent(h_event: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(ev) = host.handles.lock().get_event(h_event) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            if ev.reset_event().is_ok() {
                TRUE
            } else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                FALSE
            }
        })
    })
}

/// `kernelbase!WaitForSingleObject` (`extern "win64"`).
///
/// Waits on either an NT event handle or a Win64 guest thread handle (`CreateThread`).
pub extern "win64" fn WaitForSingleObject(h_handle: usize, dw_milliseconds: u32) -> u32 {
    hle_ffi_guard(WAIT_FAILED, || {
        check_suspend_checkpoint();
        with_active_host(WAIT_FAILED, |host| {
            let Some(ev) = host.handles.lock().get_waitable(h_handle) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return WAIT_FAILED;
            };
            let timeout = timeout_ms_to_option(dw_milliseconds);
            let owner = current_tid_u32();
            match host.ntsync.wait_any(&[ev.as_ref()], owner, timeout) {
                Ok(NtWaitResult::Signaled(idx)) => WAIT_OBJECT_0 + idx as u32,
                Ok(NtWaitResult::Abandoned(idx)) => WAIT_ABANDONED_0 + idx as u32,
                Ok(NtWaitResult::TimedOut) => WAIT_TIMEOUT,
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_HANDLE);
                    WAIT_FAILED
                }
            }
        })
    })
}

/// `kernelbase!WaitForMultipleObjects` (`extern "win64"`).
///
/// # Safety
/// `lp_handles` must point to `n_count` valid `usize` handles.
pub unsafe extern "win64" fn WaitForMultipleObjects(
    n_count: u32,
    lp_handles: *const usize,
    b_wait_all: i32,
    dw_milliseconds: u32,
) -> u32 {
    hle_ffi_guard(WAIT_FAILED, || {
        check_suspend_checkpoint();
        with_active_host(WAIT_FAILED, |host| {
            let count = n_count as usize;
            if count == 0 || count > MAX_WAIT_OBJECTS {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return WAIT_FAILED;
            }
            // SAFETY: Validated non-null, aligned, and bounded (`count <= 64`).
            let Some(raw_handles) = (unsafe { checked_slice(lp_handles, count) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return WAIT_FAILED;
            };
            let mut objs = Vec::with_capacity(count);
            {
                let table = host.handles.lock();
                for &h in raw_handles {
                    let Some(ev) = table.get_waitable(h) else {
                        host.set_last_error(ERROR_INVALID_HANDLE);
                        return WAIT_FAILED;
                    };
                    objs.push(ev);
                }
            }
            let refs: Vec<&vk_os_pal::NtSyncObject> = objs.iter().map(|o| o.as_ref()).collect();
            let timeout = timeout_ms_to_option(dw_milliseconds);
            let owner = current_tid_u32();
            let res = if b_wait_all != 0 {
                host.ntsync.wait_all(&refs, owner, timeout)
            } else {
                host.ntsync.wait_any(&refs, owner, timeout)
            };
            match res {
                Ok(NtWaitResult::Signaled(idx)) => WAIT_OBJECT_0 + idx as u32,
                Ok(NtWaitResult::Abandoned(idx)) => WAIT_ABANDONED_0 + idx as u32,
                Ok(NtWaitResult::TimedOut) => WAIT_TIMEOUT,
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    WAIT_FAILED
                }
            }
        })
    })
}

/// `kernelbase!CloseHandle` (`extern "win64"`).
pub extern "win64" fn CloseHandle(h_object: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if host.handles.lock().remove(h_object).is_some() {
                TRUE
            } else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                FALSE
            }
        })
    })
}

// ============================================================================
// WaitOnAddress / WakeByAddress & SRWLock (`vk-os-pal` futex / WaitOnAddress)
// ============================================================================

/// `kernelbase!WaitOnAddress` (`extern "win64"`).
///
/// # Safety
/// `address` and `compare_address` must point to readable `address_size` bytes (`1`, `2`, `4`, or `8`).
pub unsafe extern "win64" fn WaitOnAddress(
    address: *const c_void,
    compare_address: *const c_void,
    address_size: usize,
    dw_milliseconds: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        check_suspend_checkpoint();
        if address.is_null()
            || compare_address.is_null()
            || !matches!(address_size, 1 | 2 | 4 | 8)
        {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let deadline =
            timeout_ms_to_option(dw_milliseconds).and_then(|d| Instant::now().checked_add(d));
        let bucket = wait_bucket(address as usize);

        loop {
            let seq = bucket.load(Ordering::SeqCst);
            // SAFETY: Caller guarantees `address` and `compare_address` are valid for `address_size`.
            if !unsafe { atomic_bytes_equal(address, compare_address, address_size) } {
                return TRUE;
            }
            let rem = match deadline {
                None => None,
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        with_active_host((), |h| h.set_last_error(ERROR_TIMEOUT));
                        return FALSE;
                    }
                    Some(dl.saturating_duration_since(now))
                }
            };
            match wait_on_address_u64(bucket, seq, rem) {
                WaitResult::TimedOut => {
                    // SAFETY: Same validity as above.
                    if !unsafe { atomic_bytes_equal(address, compare_address, address_size) } {
                        return TRUE;
                    }
                    with_active_host((), |h| h.set_last_error(ERROR_TIMEOUT));
                    return FALSE;
                }
                WaitResult::Woken | WaitResult::ValueChanged | WaitResult::Interrupted => {}
            }
        }
    })
}

/// `kernelbase!WakeByAddressSingle` (`extern "win64"`).
pub extern "win64" fn WakeByAddressSingle(address: *const c_void) {
    hle_ffi_guard((), || {
        if !address.is_null() {
            let bucket = wait_bucket(address as usize);
            bucket.fetch_add(1, Ordering::SeqCst);
            wake_by_address_all(bucket);
        }
    });
}

/// `kernelbase!WakeByAddressAll` (`extern "win64"`).
pub extern "win64" fn WakeByAddressAll(address: *const c_void) {
    hle_ffi_guard((), || {
        if !address.is_null() {
            let bucket = wait_bucket(address as usize);
            bucket.fetch_add(1, Ordering::SeqCst);
            wake_by_address_all(bucket);
        }
    });
}

/// `kernelbase!InitializeSRWLock` (`extern "win64"`).
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned writable pointer.
pub unsafe extern "win64" fn InitializeSRWLock(srw_lock: *mut u64) {
    hle_ffi_guard((), || {
        // SAFETY: `checked_write` validates non-null and 8-byte alignment.
        unsafe { checked_write(srw_lock, 0) };
    });
}

/// `kernelbase!AcquireSRWLockExclusive` (`extern "win64"`).
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned pointer to an initialized `SRWLOCK`.
pub unsafe extern "win64" fn AcquireSRWLockExclusive(srw_lock: *mut u64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and 8-byte aligned.
        let Some(word) = (unsafe { checked_ref(srw_lock.cast::<AtomicU64>()) }) else {
            return;
        };
        loop {
            if word
                .compare_exchange_weak(0, SRW_EXCLUSIVE_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
            let cur = word.load(Ordering::Relaxed);
            if cur != 0 {
                let _ = wait_on_address_u64(word, cur, None);
            }
        }
    });
}

/// `kernelbase!ReleaseSRWLockExclusive` (`extern "win64"`).
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned pointer to an exclusively acquired `SRWLOCK`.
pub unsafe extern "win64" fn ReleaseSRWLockExclusive(srw_lock: *mut u64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and 8-byte aligned.
        let Some(word) = (unsafe { checked_ref(srw_lock.cast::<AtomicU64>()) }) else {
            return;
        };
        word.store(0, Ordering::Release);
        wake_by_address_all(word);
    });
}

#[inline]
fn timeout_ms_to_option(ms: u32) -> Option<Duration> {
    if ms == INFINITE {
        None
    } else {
        Some(Duration::from_millis(u64::from(ms)))
    }
}

/// Atomically compares `size` (`1 | 2 | 4 | 8`) bytes at `address` against `compare_address`
/// using strictly atomic loads (including per-byte `AtomicU8` for unaligned guest addresses so
/// concurrent writes never cause Rust/LLVM data-race UB).
///
/// # Safety
/// Both pointers must be non-null and valid for reading `size` bytes.
unsafe fn atomic_bytes_equal(
    address: *const c_void,
    compare_address: *const c_void,
    size: usize,
) -> bool {
    match size {
        1 => {
            // SAFETY: Non-null 1-byte pointers guaranteed readable by caller.
            let cur = unsafe { (*(address as *const AtomicU8)).load(Ordering::Acquire) };
            // SAFETY: Non-null 1-byte compare pointer guaranteed readable.
            let cmp = unsafe { *(compare_address as *const u8) };
            cur == cmp
        }
        2 if (address as usize).is_multiple_of(2) => {
            // SAFETY: Aligned 2-byte pointer guaranteed readable.
            let cur = unsafe { (*(address as *const AtomicU16)).load(Ordering::Acquire) };
            // SAFETY: Compare pointer guaranteed readable for 2 bytes.
            let cmp = unsafe { (compare_address as *const u16).read_unaligned() };
            cur == cmp
        }
        4 if (address as usize).is_multiple_of(4) => {
            // SAFETY: Aligned 4-byte pointer guaranteed readable.
            let cur = unsafe { (*(address as *const AtomicU32)).load(Ordering::Acquire) };
            // SAFETY: Compare pointer guaranteed readable for 4 bytes.
            let cmp = unsafe { (compare_address as *const u32).read_unaligned() };
            cur == cmp
        }
        8 if (address as usize).is_multiple_of(8) => {
            // SAFETY: Aligned 8-byte pointer guaranteed readable.
            let cur = unsafe { (*(address as *const AtomicU64)).load(Ordering::Acquire) };
            // SAFETY: Compare pointer guaranteed readable for 8 bytes.
            let cmp = unsafe { (compare_address as *const u64).read_unaligned() };
            cur == cmp
        }
        _ => {
            let src = address.cast::<AtomicU8>();
            let cmp = compare_address.cast::<u8>();
            for i in 0..size {
                // SAFETY: Every byte in `0..size` is 1-byte aligned and guaranteed readable;
                // `AtomicU8::load` avoids non-atomic data-race UB under concurrent writes.
                let b = unsafe { (*src.add(i)).load(Ordering::Acquire) };
                // SAFETY: `compare_address` is caller-local and readable for `size` bytes.
                let expected = unsafe { *cmp.add(i) };
                if b != expected {
                    return false;
                }
            }
            true
        }
    }
}

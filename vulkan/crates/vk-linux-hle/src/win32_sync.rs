//! Native Linux x86-64 **`extern "win64"`** Win32 synchronization, fibers/FLS, and thread
//! sleep/yield shims:
//! - Critical Sections (`InitializeCriticalSection*`, `Enter/TryEnter/Leave/DeleteCriticalSection`)
//! - Condition Variables (`InitializeConditionVariable`, `SleepConditionVariableCS/SRW`,
//!   `WakeConditionVariable`, `WakeAllConditionVariable`)
//! - Shared & Exclusive SRW Locks (`AcquireSRWLockShared`, `TryAcquireSRWLockShared`,
//!   `ReleaseSRWLockShared`, `TryAcquireSRWLockExclusive`, interoperable with `kernelbase`'s
//!   `AcquireSRWLockExclusive` / `ReleaseSRWLockExclusive`)
//! - Fiber-Local Storage (`FlsAlloc`, `FlsGetValue`, `FlsSetValue`, `FlsFree`)
//! - Cooperative sleep/yield (`Sleep`, `SleepEx`, `SwitchToThread`)

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;
use vk_os_pal::{wait_on_address_u64, wake_by_address_all};

use crate::abi::{
    ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_TIMEOUT, FALSE, INFINITE, TRUE,
    checked_mut, checked_ref, checked_write, hle_ffi_guard,
};
use crate::host_state::{current_tid_u32, with_active_host};
use crate::threads::{check_suspend_checkpoint, enter_host_frame};

/// Win32 `FLS_OUT_OF_INDEXES` (`0xFFFF_FFFF`).
pub const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;
/// Win32 `CONDITION_VARIABLE_LOCKMODE_SHARED` (`0x1`).
pub const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 0x1;
/// Exclusive-holder bit (`bit 0 = 1`) inside an 8-byte `SRWLOCK` word; upper 63 bits (`+= 2`)
/// store the active shared reader count so exclusive acquisition writes exact `1`.
pub(crate) const SRW_EXCLUSIVE_BIT: u64 = 1;
const SRW_SHARED_STEP: u64 = 2;

/// Windows x86-64 `RTL_CRITICAL_SECTION` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RtlCriticalSection {
    pub debug_info: *mut c_void,
    pub lock_count: i32,
    pub recursion_count: i32,
    pub owning_thread: usize,
    pub lock_semaphore: usize,
    pub spin_count: usize,
}

const _: () = {
    assert!(size_of::<RtlCriticalSection>() == 40);
    assert!(offset_of!(RtlCriticalSection, lock_count) == 0x08);
    assert!(offset_of!(RtlCriticalSection, recursion_count) == 0x0C);
    assert!(offset_of!(RtlCriticalSection, owning_thread) == 0x10);
    assert!(offset_of!(RtlCriticalSection, spin_count) == 0x20);
};

struct CsState {
    owner_tid: u32,
    recursion: u32,
}

struct CriticalSectionEntry {
    state: Mutex<CsState>,
    cv: Condvar,
}

impl CriticalSectionEntry {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CsState {
                owner_tid: 0,
                recursion: 0,
            }),
            cv: Condvar::new(),
        })
    }

    fn enter(&self, tid: u32) {
        let mut st = self.state.lock();
        while st.owner_tid != 0 && st.owner_tid != tid {
            self.cv.wait(&mut st);
        }
        st.owner_tid = tid;
        st.recursion = st.recursion.saturating_add(1);
    }

    fn try_enter(&self, tid: u32) -> bool {
        let mut st = self.state.lock();
        if st.owner_tid == 0 || st.owner_tid == tid {
            st.owner_tid = tid;
            st.recursion = st.recursion.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn leave(&self, tid: u32) {
        let mut st = self.state.lock();
        if st.owner_tid != tid || st.recursion == 0 {
            return;
        }
        st.recursion -= 1;
        if st.recursion == 0 {
            st.owner_tid = 0;
            self.cv.notify_one();
        }
    }

    /// Releases all recursive acquisitions by `tid` (for `SleepConditionVariableCS`), returning the
    /// saved recursion depth so it can be restored after wakeup.
    fn release_all(&self, tid: u32) -> u32 {
        let mut st = self.state.lock();
        if st.owner_tid != tid || st.recursion == 0 {
            return 0;
        }
        let depth = st.recursion;
        st.recursion = 0;
        st.owner_tid = 0;
        self.cv.notify_one();
        depth
    }

    fn reacquire_depth(&self, tid: u32, depth: u32) {
        if depth == 0 {
            return;
        }
        let mut st = self.state.lock();
        while st.owner_tid != 0 && st.owner_tid != tid {
            self.cv.wait(&mut st);
        }
        st.owner_tid = tid;
        st.recursion = depth;
    }
}

struct CondVarEntry {
    wait_seq: Mutex<u64>,
    cv: Condvar,
}

impl CondVarEntry {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            wait_seq: Mutex::new(0),
            cv: Condvar::new(),
        })
    }
}

/// Maximum per-process FLS slots (Windows supports up to 4096).
const MAX_FLS_SLOTS: usize = 4096;

/// Scoped critical-section, condition-variable, and FLS state owned by `HleHostState`.
pub struct HostSyncState {
    cs_map: FxHashMap<usize, Arc<CriticalSectionEntry>>,
    cv_map: FxHashMap<usize, Arc<CondVarEntry>>,
    fls_allocated: Vec<bool>,
    fls_callbacks: FxHashMap<u32, usize>,
    fls_values: FxHashMap<(u32, u32), usize>,
}

impl HostSyncState {
    pub(crate) fn new() -> Self {
        Self {
            cs_map: FxHashMap::default(),
            cv_map: FxHashMap::default(),
            fls_allocated: vec![false; MAX_FLS_SLOTS],
            fls_callbacks: FxHashMap::default(),
            fls_values: FxHashMap::default(),
        }
    }

    fn get_or_init_cs(&mut self, addr: usize) -> Arc<CriticalSectionEntry> {
        Arc::clone(self.cs_map.entry(addr).or_insert_with(CriticalSectionEntry::new))
    }

    fn get_or_init_cv(&mut self, addr: usize) -> Arc<CondVarEntry> {
        Arc::clone(self.cv_map.entry(addr).or_insert_with(CondVarEntry::new))
    }

    pub(crate) fn drain_thread_fls_callbacks(&mut self, tid: u32) -> Vec<(usize, usize)> {
        let mut slots: Vec<(u32, usize)> = Vec::new();
        self.fls_values.retain(|&(t, slot), &mut val| {
            if t == tid {
                slots.push((slot, val));
                false
            } else {
                true
            }
        });
        slots.sort_by_key(|&(slot, _)| slot);
        slots
            .into_iter()
            .filter_map(|(slot, val)| {
                let cb = self.fls_callbacks.get(&slot).copied().unwrap_or(0);
                if val != 0 && cb != 0 {
                    Some((cb, val))
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Runs all registered non-null FLS destructors for `tid` outside host locks under a
/// [`crate::threads::HostFrameGuard`] and prunes `tid`'s FLS entries on thread exit.
pub(crate) fn run_thread_fls_destructors(tid: u32) {
    let cbs = with_active_host(Vec::new(), |host| {
        host.sync.lock().drain_thread_fls_callbacks(tid)
    });
    if cbs.is_empty() {
        return;
    }
    let _host_frame = enter_host_frame();
    for (cb_addr, val) in cbs {
        // SAFETY: Guest registered `PFLS_CALLBACK_FUNCTION` (`extern "win64" fn(*mut c_void)`).
        let f: unsafe extern "win64" fn(*mut c_void) = unsafe { std::mem::transmute(cb_addr) };
        // SAFETY: Invoking FLS destructor outside host locks with the slot's non-null value.
        unsafe { f(val as *mut c_void) };
    }
}

// ---- Critical Sections -----------------------------------------------------

/// `kernelbase!InitializeCriticalSection` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to a valid 8-byte aligned writable [`RtlCriticalSection`].
pub unsafe extern "win64" fn InitializeCriticalSection(lp_cs: *mut RtlCriticalSection) {
    // SAFETY: Delegates directly to `InitializeCriticalSectionEx`.
    let _ = unsafe { InitializeCriticalSectionEx(lp_cs, 0, 0) };
}

/// `kernelbase!InitializeCriticalSectionAndSpinCount` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to a valid 8-byte aligned writable [`RtlCriticalSection`].
pub unsafe extern "win64" fn InitializeCriticalSectionAndSpinCount(
    lp_cs: *mut RtlCriticalSection,
    dw_spin_count: u32,
) -> i32 {
    // SAFETY: Delegates directly to `InitializeCriticalSectionEx`.
    unsafe { InitializeCriticalSectionEx(lp_cs, dw_spin_count, 0) }
}

/// `kernelbase!InitializeCriticalSectionEx` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to a valid 8-byte aligned writable [`RtlCriticalSection`].
pub unsafe extern "win64" fn InitializeCriticalSectionEx(
    lp_cs: *mut RtlCriticalSection,
    dw_spin_count: u32,
    _flags: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Validated non-null and aligned by `checked_mut`.
            let Some(cs) = (unsafe { checked_mut(lp_cs) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            *cs = RtlCriticalSection {
                debug_info: std::ptr::null_mut(),
                lock_count: -1,
                recursion_count: 0,
                owning_thread: 0,
                lock_semaphore: 0,
                spin_count: dw_spin_count as usize,
            };
            let addr = lp_cs as usize;
            host.sync
                .lock()
                .cs_map
                .insert(addr, CriticalSectionEntry::new());
            TRUE
        })
    })
}

/// `kernelbase!EnterCriticalSection` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to an initialized [`RtlCriticalSection`].
pub unsafe extern "win64" fn EnterCriticalSection(lp_cs: *mut RtlCriticalSection) {
    hle_ffi_guard((), || {
        if lp_cs.is_null() {
            return;
        }
        let entry = with_active_host(None, |host| {
            Some(host.sync.lock().get_or_init_cs(lp_cs as usize))
        });
        if let Some(cs) = entry {
            cs.enter(current_tid_u32());
        }
    });
}

/// `kernelbase!TryEnterCriticalSection` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to an initialized [`RtlCriticalSection`].
pub unsafe extern "win64" fn TryEnterCriticalSection(lp_cs: *mut RtlCriticalSection) -> i32 {
    hle_ffi_guard(FALSE, || {
        if lp_cs.is_null() {
            return FALSE;
        }
        let entry = with_active_host(None, |host| {
            Some(host.sync.lock().get_or_init_cs(lp_cs as usize))
        });
        match entry {
            Some(cs) if cs.try_enter(current_tid_u32()) => TRUE,
            _ => FALSE,
        }
    })
}

/// `kernelbase!LeaveCriticalSection` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to an initialized [`RtlCriticalSection`] held by the calling thread.
pub unsafe extern "win64" fn LeaveCriticalSection(lp_cs: *mut RtlCriticalSection) {
    hle_ffi_guard((), || {
        if lp_cs.is_null() {
            return;
        }
        let entry = with_active_host(None, |host| {
            host.sync.lock().cs_map.get(&(lp_cs as usize)).cloned()
        });
        if let Some(cs) = entry {
            cs.leave(current_tid_u32());
        }
    });
}

/// `kernelbase!DeleteCriticalSection` (`extern "win64"`).
///
/// # Safety
/// `lp_cs` must point to an unowned [`RtlCriticalSection`].
pub unsafe extern "win64" fn DeleteCriticalSection(lp_cs: *mut RtlCriticalSection) {
    hle_ffi_guard((), || {
        if lp_cs.is_null() {
            return;
        }
        with_active_host((), |host| {
            host.sync.lock().cs_map.remove(&(lp_cs as usize));
        });
    });
}

// ---- Shared & Exclusive SRW Locks ------------------------------------------

/// `kernelbase!TryAcquireSRWLockExclusive` (`extern "win64"`): returns `1` on success, `0` if busy.
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned pointer to an initialized `SRWLOCK`.
pub unsafe extern "win64" fn TryAcquireSRWLockExclusive(srw_lock: *mut u64) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and 8-byte aligned.
        let Some(word) = (unsafe { checked_ref(srw_lock.cast::<AtomicU64>()) }) else {
            return 0;
        };
        u8::from(
            word.compare_exchange(0, SRW_EXCLUSIVE_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok(),
        )
    })
}

/// `kernelbase!AcquireSRWLockShared` (`extern "win64"`).
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned pointer to an initialized `SRWLOCK`.
pub unsafe extern "win64" fn AcquireSRWLockShared(srw_lock: *mut u64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and 8-byte aligned.
        let Some(word) = (unsafe { checked_ref(srw_lock.cast::<AtomicU64>()) }) else {
            return;
        };
        loop {
            let cur = word.load(Ordering::Relaxed);
            if (cur & SRW_EXCLUSIVE_BIT) == 0 && cur <= (u64::MAX - SRW_SHARED_STEP) {
                if word
                    .compare_exchange_weak(
                        cur,
                        cur + SRW_SHARED_STEP,
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    return;
                }
            } else {
                let _ = wait_on_address_u64(word, cur, None);
            }
        }
    });
}

/// `kernelbase!TryAcquireSRWLockShared` (`extern "win64"`): returns `1` on success, `0` if busy.
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned pointer to an initialized `SRWLOCK`.
pub unsafe extern "win64" fn TryAcquireSRWLockShared(srw_lock: *mut u64) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and 8-byte aligned.
        let Some(word) = (unsafe { checked_ref(srw_lock.cast::<AtomicU64>()) }) else {
            return 0;
        };
        loop {
            let cur = word.load(Ordering::Relaxed);
            if (cur & SRW_EXCLUSIVE_BIT) != 0 || cur > (u64::MAX - SRW_SHARED_STEP) {
                return 0;
            }
            if word
                .compare_exchange_weak(
                    cur,
                    cur + SRW_SHARED_STEP,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return 1;
            }
        }
    })
}

/// `kernelbase!ReleaseSRWLockShared` (`extern "win64"`).
///
/// # Safety
/// `srw_lock` must be a valid 8-byte aligned pointer to a shared-acquired `SRWLOCK`.
pub unsafe extern "win64" fn ReleaseSRWLockShared(srw_lock: *mut u64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and 8-byte aligned.
        let Some(word) = (unsafe { checked_ref(srw_lock.cast::<AtomicU64>()) }) else {
            return;
        };
        loop {
            let cur = word.load(Ordering::Acquire);
            if cur < SRW_SHARED_STEP || (cur & SRW_EXCLUSIVE_BIT) != 0 {
                return;
            }
            let next = cur - SRW_SHARED_STEP;
            if word
                .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                if next == 0 {
                    wake_by_address_all(word);
                }
                return;
            }
        }
    });
}

// ---- Condition Variables ---------------------------------------------------

/// `kernelbase!InitializeConditionVariable` (`extern "win64"`).
///
/// # Safety
/// `cond_var` must be a valid 8-byte aligned writable `*mut u64`.
pub unsafe extern "win64" fn InitializeConditionVariable(cond_var: *mut u64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_write`.
        if unsafe { checked_write(cond_var, 0u64) } {
            with_active_host((), |host| {
                let _ = host.sync.lock().get_or_init_cv(cond_var as usize);
            });
        }
    });
}

/// `kernelbase!WakeConditionVariable` (`extern "win64"`).
///
/// # Safety
/// `cond_var` must point to an initialized `CONDITION_VARIABLE`.
pub unsafe extern "win64" fn WakeConditionVariable(cond_var: *mut u64) {
    hle_ffi_guard((), || {
        if cond_var.is_null() {
            return;
        }
        let entry = with_active_host(None, |host| {
            Some(host.sync.lock().get_or_init_cv(cond_var as usize))
        });
        if let Some(cv) = entry {
            let mut seq = cv.wait_seq.lock();
            *seq = seq.wrapping_add(1);
            cv.cv.notify_one();
        }
    });
}

/// `kernelbase!WakeAllConditionVariable` (`extern "win64"`).
///
/// # Safety
/// `cond_var` must point to an initialized `CONDITION_VARIABLE`.
pub unsafe extern "win64" fn WakeAllConditionVariable(cond_var: *mut u64) {
    hle_ffi_guard((), || {
        if cond_var.is_null() {
            return;
        }
        let entry = with_active_host(None, |host| {
            Some(host.sync.lock().get_or_init_cv(cond_var as usize))
        });
        if let Some(cv) = entry {
            let mut seq = cv.wait_seq.lock();
            *seq = seq.wrapping_add(1);
            cv.cv.notify_all();
        }
    });
}

fn wait_cv_until_seq_change(cv: &CondVarEntry, seq_before: u64, timeout_ms: u32) -> bool {
    let mut seq = cv.wait_seq.lock();
    if *seq != seq_before {
        return true;
    }
    if timeout_ms == INFINITE {
        while *seq == seq_before {
            cv.cv.wait(&mut seq);
        }
        true
    } else {
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        while *seq == seq_before {
            if cv.cv.wait_until(&mut seq, deadline).timed_out() {
                return *seq != seq_before;
            }
        }
        true
    }
}

/// `kernelbase!SleepConditionVariableCS` (`extern "win64"`).
///
/// # Safety
/// `cond_var` and `lp_cs` must point to initialized `CONDITION_VARIABLE` / `RTL_CRITICAL_SECTION`.
pub unsafe extern "win64" fn SleepConditionVariableCS(
    cond_var: *mut u64,
    lp_cs: *mut RtlCriticalSection,
    dw_milliseconds: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        check_suspend_checkpoint();
        if cond_var.is_null() || lp_cs.is_null() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let pair = with_active_host(None, |host| {
            let mut sync = host.sync.lock();
            Some((
                sync.get_or_init_cv(cond_var as usize),
                sync.get_or_init_cs(lp_cs as usize),
            ))
        });
        let Some((cv, cs)) = pair else {
            return FALSE;
        };
        let tid = current_tid_u32();
        let seq_before = *cv.wait_seq.lock();
        let depth = cs.release_all(tid);
        let woken = wait_cv_until_seq_change(&cv, seq_before, dw_milliseconds);
        cs.reacquire_depth(tid, depth);
        check_suspend_checkpoint();
        if woken {
            TRUE
        } else {
            with_active_host((), |h| h.set_last_error(ERROR_TIMEOUT));
            FALSE
        }
    })
}

/// `kernelbase!SleepConditionVariableSRW` (`extern "win64"`).
///
/// # Safety
/// `cond_var` and `srw_lock` must point to valid 8-byte aligned `CONDITION_VARIABLE` / `SRWLOCK`.
pub unsafe extern "win64" fn SleepConditionVariableSRW(
    cond_var: *mut u64,
    srw_lock: *mut u64,
    dw_milliseconds: u32,
    flags: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        check_suspend_checkpoint();
        if cond_var.is_null() || srw_lock.is_null() || !srw_lock.is_aligned() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let Some(cv) = with_active_host(None, |host| {
            Some(host.sync.lock().get_or_init_cv(cond_var as usize))
        }) else {
            return FALSE;
        };
        let shared = (flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
        let seq_before = *cv.wait_seq.lock();
        if shared {
            // SAFETY: Caller holds `srw_lock` in shared mode per Win32 contract.
            unsafe { ReleaseSRWLockShared(srw_lock) };
        } else {
            // SAFETY: Caller holds `srw_lock` in exclusive mode per Win32 contract.
            unsafe { crate::kernelbase::ReleaseSRWLockExclusive(srw_lock) };
        }
        let woken = wait_cv_until_seq_change(&cv, seq_before, dw_milliseconds);
        if shared {
            // SAFETY: Re-acquiring caller's shared SRWLock before return.
            unsafe { AcquireSRWLockShared(srw_lock) };
        } else {
            // SAFETY: Re-acquiring caller's exclusive SRWLock before return.
            unsafe { crate::kernelbase::AcquireSRWLockExclusive(srw_lock) };
        }
        check_suspend_checkpoint();
        if woken {
            TRUE
        } else {
            with_active_host((), |h| h.set_last_error(ERROR_TIMEOUT));
            FALSE
        }
    })
}

// ---- Fiber-Local Storage (FLS) ---------------------------------------------

/// `kernelbase!FlsAlloc` (`extern "win64"`).
pub extern "win64" fn FlsAlloc(lp_callback: *const c_void) -> u32 {
    hle_ffi_guard(FLS_OUT_OF_INDEXES, || {
        with_active_host(FLS_OUT_OF_INDEXES, |host| {
            let mut sync = host.sync.lock();
            let Some(idx) = sync.fls_allocated.iter().position(|&used| !used) else {
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return FLS_OUT_OF_INDEXES;
            };
            sync.fls_allocated[idx] = true;
            let idx_u32 = idx as u32;
            if !lp_callback.is_null() {
                sync.fls_callbacks.insert(idx_u32, lp_callback as usize);
            }
            idx_u32
        })
    })
}

/// `kernelbase!FlsGetValue` (`extern "win64"`).
pub extern "win64" fn FlsGetValue(dw_fls_index: u32) -> *mut c_void {
    hle_ffi_guard(std::ptr::null_mut(), || {
        with_active_host(std::ptr::null_mut(), |host| {
            let sync = host.sync.lock();
            if !sync
                .fls_allocated
                .get(dw_fls_index as usize)
                .copied()
                .unwrap_or(false)
            {
                drop(sync);
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return std::ptr::null_mut();
            }
            let val = sync
                .fls_values
                .get(&(current_tid_u32(), dw_fls_index))
                .copied()
                .unwrap_or(0);
            drop(sync);
            host.set_last_error(0);
            val as *mut c_void
        })
    })
}

/// `kernelbase!FlsSetValue` (`extern "win64"`).
pub extern "win64" fn FlsSetValue(dw_fls_index: u32, lp_fls_data: *mut c_void) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let mut sync = host.sync.lock();
            if !sync
                .fls_allocated
                .get(dw_fls_index as usize)
                .copied()
                .unwrap_or(false)
            {
                drop(sync);
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            sync.fls_values
                .insert((current_tid_u32(), dw_fls_index), lp_fls_data as usize);
            TRUE
        })
    })
}

/// `kernelbase!FlsFree` (`extern "win64"`): frees an FLS slot and invokes its registered
/// `PFLS_CALLBACK_FUNCTION` (`extern "win64" fn(*mut c_void)`) for any non-null stored values.
pub extern "win64" fn FlsFree(dw_fls_index: u32) -> i32 {
    hle_ffi_guard(FALSE, || {
        let cb_and_vals = with_active_host(None, |host| {
            let mut sync = host.sync.lock();
            let Some(slot) = sync.fls_allocated.get_mut(dw_fls_index as usize) else {
                drop(sync);
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return None;
            };
            if !*slot {
                drop(sync);
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return None;
            }
            *slot = false;
            let cb = sync.fls_callbacks.remove(&dw_fls_index);
            let mut vals = Vec::new();
            sync.fls_values.retain(|&(_, s), &mut v| {
                if s == dw_fls_index {
                    if v != 0 {
                        vals.push(v);
                    }
                    false
                } else {
                    true
                }
            });
            Some((cb, vals))
        });
        let Some((cb_opt, vals)) = cb_and_vals else {
            return FALSE;
        };
        if let Some(cb_addr) = cb_opt {
            let _host_frame = enter_host_frame();
            // SAFETY: Guest registered a valid `extern "win64" fn(*mut c_void)` in `FlsAlloc`.
            let cb: unsafe extern "win64" fn(*mut c_void) =
                unsafe { std::mem::transmute(cb_addr) };
            for v in vals {
                // SAFETY: Invoking guest FLS destructor callback outside all host locks.
                unsafe { cb(v as *mut c_void) };
            }
        }
        TRUE
    })
}

// ---- Sleep / Yield ---------------------------------------------------------

/// `kernelbase!Sleep` (`extern "win64"`).
pub extern "win64" fn Sleep(dw_milliseconds: u32) {
    let _ = SleepEx(dw_milliseconds, FALSE);
}

/// `kernelbase!SleepEx` (`extern "win64"`).
pub extern "win64" fn SleepEx(dw_milliseconds: u32, _b_alertable: i32) -> u32 {
    hle_ffi_guard(0, || {
        check_suspend_checkpoint();
        if dw_milliseconds == 0 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(u64::from(dw_milliseconds)));
        }
        check_suspend_checkpoint();
        0
    })
}

/// `kernelbase!SwitchToThread` (`extern "win64"`).
pub extern "win64" fn SwitchToThread() -> i32 {
    hle_ffi_guard(FALSE, || {
        check_suspend_checkpoint();
        std::thread::yield_now();
        check_suspend_checkpoint();
        TRUE
    })
}

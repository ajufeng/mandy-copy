//! Native Linux x86-64 **`extern "win64"`** Win32 extended sync, InitOnce, SList,
//! and Win32 threadpool (`PTP_WORK` & `PTP_TIMER`) shims.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant, SystemTime};

use parking_lot::{Condvar, Mutex};
use vk_linux_loader::GuestThreadContext;

use crate::abi::{
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_SUCCESS, FALSE,
    TRUE, checked_ref, checked_write, hle_ffi_guard,
};
use crate::host_state::{HandleEntry, HleHostState, current_tid_u32, with_active_host};
use crate::kernelbase::{CreateEventW, WaitForSingleObject};
use crate::threads::enter_host_frame;
use crate::win32_core_time::system_time_to_filetime_u64;
use crate::win32_ext_state::{ThreadpoolTimerState, ThreadpoolWorkState};

pub use crate::win32_proc_thread::{
    GetCurrentProcess, GetCurrentThreadStackLimits, GetProcessId, GetThreadGroupAffinity,
    GetThreadPriority, GroupAffinity, IsProcessorFeaturePresent, OpenThread, ProcessorNumber,
    SetProcessPriorityBoost, SetThreadAffinityMask, SetThreadGroupAffinity,
    SetThreadIdealProcessorEx, SetThreadPriority, TerminateProcess,
};

// ---- Sync: EventA, Mutex, Semaphore, WaitForSingleObjectEx -----------------

/// `kernelbase!CreateEventA` (`extern "win64"`).
///
/// # Safety
/// `lp_event_attributes` and `lp_name` may be null.
pub unsafe extern "win64" fn CreateEventA(
    lp_event_attributes: *const c_void,
    b_manual_reset: i32,
    b_initial_state: i32,
    _lp_name: *const u8,
) -> usize {
    // SAFETY: Delegates to `CreateEventW` (unnamed event backed by `NtSyncDriver`).
    unsafe { CreateEventW(lp_event_attributes, b_manual_reset, b_initial_state, ptr::null()) }
}

/// `kernelbase!CreateMutexA` (`extern "win64"`).
pub extern "win64" fn CreateMutexA(
    _lp_mutex_attributes: *const c_void,
    b_initial_owner: i32,
    _lp_name: *const u8,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let (owner, count) = if b_initial_owner != 0 {
                (current_tid_u32(), 1)
            } else {
                (0, 0)
            };
            match host.ntsync.create_mutex(owner, count) {
                Ok(obj) => {
                    host.set_last_error(ERROR_SUCCESS);
                    host.handles.lock().insert(HandleEntry::Mutex(Arc::new(obj)))
                }
                Err(_) => {
                    host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    0
                }
            }
        })
    })
}

/// `kernelbase!ReleaseMutex` (`extern "win64"`).
pub extern "win64" fn ReleaseMutex(h_mutex: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(m) = host.handles.lock().get_mutex(h_mutex) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            match m.unlock_mutex(current_tid_u32()) {
                Ok(_) => TRUE,
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_HANDLE);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!CreateSemaphoreW` (`extern "win64"`).
pub extern "win64" fn CreateSemaphoreW(
    _lp_semaphore_attributes: *const c_void,
    l_initial_count: i32,
    l_maximum_count: i32,
    _lp_name: *const u16,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if l_maximum_count <= 0 || l_initial_count < 0 || l_initial_count > l_maximum_count {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            match host
                .ntsync
                .create_semaphore(l_initial_count as u32, l_maximum_count as u32)
            {
                Ok(obj) => {
                    host.set_last_error(ERROR_SUCCESS);
                    host.handles
                        .lock()
                        .insert(HandleEntry::Semaphore(Arc::new(obj)))
                }
                Err(_) => {
                    host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    0
                }
            }
        })
    })
}

/// `kernelbase!CreateSemaphoreExW` (`extern "win64"`).
pub extern "win64" fn CreateSemaphoreExW(
    lp_semaphore_attributes: *const c_void,
    l_initial_count: i32,
    l_maximum_count: i32,
    lp_name: *const u16,
    _dw_flags: u32,
    _dw_desired_access: u32,
) -> usize {
    CreateSemaphoreW(
        lp_semaphore_attributes,
        l_initial_count,
        l_maximum_count,
        lp_name,
    )
}

/// `kernelbase!ReleaseSemaphore` (`extern "win64"`).
///
/// # Safety
/// `lp_previous_count`, if non-null, must point to a valid aligned writable `i32`.
pub unsafe extern "win64" fn ReleaseSemaphore(
    h_semaphore: usize,
    l_release_count: i32,
    lp_previous_count: *mut i32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if l_release_count <= 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let Some(sem) = host.handles.lock().get_semaphore(h_semaphore) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            match sem.release_semaphore(l_release_count as u32) {
                Ok(prev) => {
                    // SAFETY: `checked_write` validates non-null and alignment.
                    unsafe { checked_write(lp_previous_count, prev as i32) };
                    TRUE
                }
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!WaitForSingleObjectEx` (`extern "win64"`).
pub extern "win64" fn WaitForSingleObjectEx(
    h_handle: usize,
    dw_milliseconds: u32,
    _b_alertable: i32,
) -> u32 {
    WaitForSingleObject(h_handle, dw_milliseconds)
}

// ---- InitOnceExecuteOnce & SList -------------------------------------------

static INIT_ONCE_LOCK: Mutex<()> = Mutex::new(());
static INIT_ONCE_CV: Condvar = Condvar::new();

const INIT_ONCE_COMPLETE_BIT: usize = 0x2;
const INIT_ONCE_PENDING_BIT: usize = 0x1;

struct InitOncePendingGuard<'a> {
    slot: &'a AtomicUsize,
    disarmed: bool,
}

impl Drop for InitOncePendingGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            let _g = INIT_ONCE_LOCK.lock();
            self.slot.store(0, Ordering::Release);
            INIT_ONCE_CV.notify_all();
        }
    }
}

/// `kernelbase!InitOnceExecuteOnce` (`extern "win64"`).
///
/// # Safety
/// `init_once` must be a valid 8-byte aligned writable `INIT_ONCE`; `init_fn` must be a valid
/// `extern "win64" fn(*mut usize, *mut c_void, *mut *mut c_void) -> i32`.
pub unsafe extern "win64" fn InitOnceExecuteOnce(
    init_once: *mut usize,
    init_fn: *const c_void,
    parameter: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        if init_once.is_null() || !init_once.is_aligned() || init_fn.is_null() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        // SAFETY: Validated non-null and pointer-aligned above.
        let slot = unsafe { &*(init_once.cast::<AtomicUsize>()) };
        let cur = slot.load(Ordering::Acquire);
        if (cur & INIT_ONCE_COMPLETE_BIT) != 0 {
            let saved_ctx = (cur & !0x3) as *mut c_void;
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(context, saved_ctx) };
            return TRUE;
        }

        let mut guard = INIT_ONCE_LOCK.lock();
        loop {
            let state = slot.load(Ordering::Acquire);
            if (state & INIT_ONCE_COMPLETE_BIT) != 0 {
                let saved_ctx = (state & !0x3) as *mut c_void;
                drop(guard);
                // SAFETY: `checked_write` validates non-null and alignment.
                unsafe { checked_write(context, saved_ctx) };
                return TRUE;
            }
            if (state & INIT_ONCE_PENDING_BIT) == 0 {
                slot.store(INIT_ONCE_PENDING_BIT, Ordering::Release);
                break;
            }
            INIT_ONCE_CV.wait(&mut guard);
        }
        drop(guard);

        let mut pending_guard = InitOncePendingGuard {
            slot,
            disarmed: false,
        };
        let mut out_ctx: *mut c_void = ptr::null_mut();
        let _frame = enter_host_frame();
        // SAFETY: Caller supplies `PINIT_ONCE_FN` (`extern "win64"`).
        let cb: unsafe extern "win64" fn(*mut usize, *mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(init_fn) };
        // SAFETY: Invoking guest one-time init callback outside host locks.
        let ok = unsafe { cb(init_once, parameter, &mut out_ctx) } != 0;

        if ok {
            let masked_val = (out_ctx as usize) & !0x3;
            let encoded = masked_val | INIT_ONCE_COMPLETE_BIT;
            let _g = INIT_ONCE_LOCK.lock();
            slot.store(encoded, Ordering::Release);
            pending_guard.disarmed = true;
            INIT_ONCE_CV.notify_all();
            drop(_g);
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(context, masked_val as *mut c_void) };
            TRUE
        } else {
            drop(pending_guard);
            FALSE
        }
    })
}

/// Windows x64 `SLIST_HEADER` (16 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct SListHeader {
    pub alignment: u64,
    pub region: u64,
}

/// Windows x64 `SLIST_ENTRY` (16-byte aligned intrusive node).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct SListEntry {
    pub next: *mut SListEntry,
}

const SLIST_STRIPES: usize = 32;
static SLIST_LOCKS: [Mutex<()>; SLIST_STRIPES] = [const { Mutex::new(()) }; SLIST_STRIPES];

#[inline]
fn slist_lock(head: *const SListHeader) -> &'static Mutex<()> {
    let idx = ((head as usize) >> 4) & (SLIST_STRIPES - 1);
    &SLIST_LOCKS[idx]
}

/// `kernelbase!InitializeSListHead` (`extern "win64"`).
///
/// # Safety
/// `list_head` must point to a valid 16-byte aligned writable [`SListHeader`].
pub unsafe extern "win64" fn InitializeSListHead(list_head: *mut SListHeader) {
    hle_ffi_guard((), || {
        if list_head.is_null() || !list_head.is_aligned() {
            return;
        }
        let _g = slist_lock(list_head);
        // SAFETY: Validated non-null, 16-byte aligned, and synchronized under `slist_lock`.
        let h = unsafe { &mut *list_head };
        h.alignment = 0;
        h.region = 0;
    });
}

/// `kernelbase!InterlockedPushEntrySList` (`extern "win64"`).
///
/// # Safety
/// `list_head` and `list_entry` must be valid aligned pointers.
pub unsafe extern "win64" fn InterlockedPushEntrySList(
    list_head: *mut SListHeader,
    list_entry: *mut SListEntry,
) -> *mut SListEntry {
    hle_ffi_guard(ptr::null_mut(), || {
        if list_head.is_null()
            || !list_head.is_aligned()
            || list_entry.is_null()
            || !list_entry.is_aligned()
        {
            return ptr::null_mut();
        }
        let _g = slist_lock(list_head);
        // SAFETY: Validated non-null, aligned, and synchronized under `slist_lock`.
        let head = unsafe { &mut *list_head };
        let prev = head.region as *mut SListEntry;
        // SAFETY: Validated non-null and aligned `list_entry`.
        unsafe { (*list_entry).next = prev };
        head.region = list_entry as usize as u64;
        let depth = (head.alignment & 0xFFFF).wrapping_add(1);
        let seq = ((head.alignment >> 16) & 0x1FF).wrapping_add(1);
        head.alignment = (depth & 0xFFFF) | ((seq & 0x1FF) << 16);
        prev
    })
}

/// `kernelbase!InterlockedFlushSList` (`extern "win64"`).
///
/// # Safety
/// `list_head` must be a valid 16-byte aligned writable [`SListHeader`].
pub unsafe extern "win64" fn InterlockedFlushSList(list_head: *mut SListHeader) -> *mut SListEntry {
    hle_ffi_guard(ptr::null_mut(), || {
        if list_head.is_null() || !list_head.is_aligned() {
            return ptr::null_mut();
        }
        let _g = slist_lock(list_head);
        // SAFETY: Validated non-null, aligned, and synchronized under `slist_lock`.
        let head = unsafe { &mut *list_head };
        let prev = head.region as *mut SListEntry;
        head.region = 0;
        let seq = ((head.alignment >> 16) & 0x1FF).wrapping_add(1);
        head.alignment = (seq & 0x1FF) << 16;
        prev
    })
}

// ---- Win32 Threadpool (`PTP_WORK` & `PTP_TIMER`) ---------------------------

/// Invokes a Win64 threadpool callback with a real `GuestThreadContext` + `ScopedGuestGs`
/// (matching `threads.rs`), verifying `weak_host` is still alive before executing guest code.
unsafe fn invoke_tp_callback_with_teb(
    weak_host: &Weak<HleHostState>,
    cb_addr: usize,
    ctx_addr: usize,
    obj_handle: usize,
) {
    let Some(host) = weak_host.upgrade() else {
        return;
    };
    let image_base = host.modules.lock().main_module_handle() as u64;
    let pid = u64::from(host.process_id);
    let tls_templates = host.static_tls_templates.lock().clone();
    drop(host);

    let tid = u64::from(current_tid_u32());
    let mut guest_ctx =
        GuestThreadContext::new_with_tls_modules(image_base, pid, tid, &tls_templates);
    let _frame = enter_host_frame();
    // SAFETY: Caller supplies valid `extern "win64" fn(*mut c_void, *mut c_void, usize)` callback.
    let cb: unsafe extern "win64" fn(*mut c_void, *mut c_void, usize) =
        unsafe { std::mem::transmute(cb_addr) };

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if let Ok(_gs) = vk_os_pal::ScopedGuestGs::enter(guest_ctx.teb_mut()) {
            // SAFETY: `ScopedGuestGs` keeps `GS:` pointed at `guest_ctx.teb()` across callback.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                cb(ptr::null_mut(), ctx_addr as *mut c_void, obj_handle);
            }));
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = &mut guest_ctx;
        // SAFETY: Executing guest threadpool callback on non-Linux host.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            cb(ptr::null_mut(), ctx_addr as *mut c_void, obj_handle);
        }));
    }
}

struct WorkRunningGuard<'a> {
    work: &'a ThreadpoolWorkState,
}

impl Drop for WorkRunningGuard<'_> {
    fn drop(&mut self) {
        let mut q = self.work.queue.lock();
        q.running = q.running.saturating_sub(1);
        if q.queued == 0 && q.running == 0 {
            self.work.done_cv.notify_all();
        }
    }
}

struct TimerActiveGuard<'a> {
    timer: &'a ThreadpoolTimerState,
}

impl Drop for TimerActiveGuard<'_> {
    fn drop(&mut self) {
        let mut c = self.timer.core.lock();
        c.active_callbacks = c.active_callbacks.saturating_sub(1);
        if c.active_callbacks == 0 {
            self.timer.done_cv.notify_all();
        }
    }
}

/// `kernelbase!CreateThreadpoolWork` (`extern "win64"`).
pub extern "win64" fn CreateThreadpoolWork(
    pfnwk: *const c_void,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> usize {
    hle_ffi_guard(0, || {
        if pfnwk.is_null() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        }
        with_active_host(0, |host| {
            let mut ext = host.ext.lock();
            let handle = ext.alloc_tp_handle();
            ext.tp_works
                .insert(handle, ThreadpoolWorkState::new(pfnwk as usize, pv as usize));
            handle
        })
    })
}

/// `kernelbase!SubmitThreadpoolWork` (`extern "win64"`).
pub extern "win64" fn SubmitThreadpoolWork(pwk: usize) {
    hle_ffi_guard((), || {
        let info = with_active_host(None, |host| {
            let work = host.ext.lock().tp_works.get(&pwk).cloned()?;
            Some((Arc::downgrade(host), work))
        });
        let Some((weak_host, work)) = info else {
            return;
        };
        let mut worker_slot = work.worker.lock();
        {
            let mut q = work.queue.lock();
            if q.shutdown {
                return;
            }
            q.queued = q.queued.saturating_add(1);
            work.wake_cv.notify_one();
        }
        if worker_slot.is_none() {
            let w = Arc::clone(&work);
            let wh = weak_host;
            *worker_slot = Some(std::thread::spawn(move || {
                let _guard = HleHostState::activate_weak(wh.clone());
                loop {
                    {
                        let mut q = w.queue.lock();
                        while q.queued == 0 && !q.shutdown {
                            w.wake_cv.wait(&mut q);
                        }
                        if q.queued == 0 && q.shutdown {
                            return;
                        }
                        q.queued -= 1;
                        q.running += 1;
                    }
                    let _running_guard = WorkRunningGuard { work: &w };
                    // SAFETY: Invoking guest work callback with valid TEB/GS setup.
                    unsafe { invoke_tp_callback_with_teb(&wh, w.callback, w.context, pwk) };
                }
            }));
        }
    });
}

/// `kernelbase!WaitForThreadpoolWorkCallbacks` (`extern "win64"`).
pub extern "win64" fn WaitForThreadpoolWorkCallbacks(pwk: usize, f_cancel_pending: i32) {
    hle_ffi_guard((), || {
        let work = with_active_host(None, |host| host.ext.lock().tp_works.get(&pwk).cloned());
        if let Some(w) = work {
            w.wait_all(f_cancel_pending != 0);
        }
    });
}

/// `kernelbase!CloseThreadpoolWork` (`extern "win64"`).
pub extern "win64" fn CloseThreadpoolWork(pwk: usize) {
    hle_ffi_guard((), || {
        let work = with_active_host(None, |host| host.ext.lock().tp_works.remove(&pwk));
        if let Some(w) = work {
            w.shutdown_and_join();
        }
    });
}

/// `kernelbase!CreateThreadpoolTimer` (`extern "win64"`).
pub extern "win64" fn CreateThreadpoolTimer(
    pfnti: *const c_void,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> usize {
    hle_ffi_guard(0, || {
        if pfnti.is_null() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        }
        with_active_host(0, |host| {
            let mut ext = host.ext.lock();
            let handle = ext.alloc_tp_handle();
            ext.tp_timers
                .insert(handle, ThreadpoolTimerState::new(pfnti as usize, pv as usize));
            handle
        })
    })
}

/// `kernelbase!SetThreadpoolTimer` (`extern "win64"`).
///
/// # Safety
/// `pft_due_time`, if non-null, must point to an aligned readable `i64` (negative = relative
/// 100ns ticks; positive = absolute UTC `FILETIME` 100ns ticks).
pub unsafe extern "win64" fn SetThreadpoolTimer(
    pti: usize,
    pft_due_time: *const i64,
    ms_period: u32,
    _ms_window_length: u32,
) {
    hle_ffi_guard((), || {
        let info = with_active_host(None, |host| {
            let timer = host.ext.lock().tp_timers.get(&pti).cloned()?;
            Some((Arc::downgrade(host), timer))
        });
        let Some((weak_host, timer)) = info else {
            return;
        };
        if pft_due_time.is_null() {
            let mut c = timer.core.lock();
            c.next_fire = None;
            c.period = None;
            c.generation = c.generation.wrapping_add(1);
            timer.wake_cv.notify_all();
            return;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(&due_raw) = (unsafe { checked_ref(pft_due_time) }) else {
            return;
        };
        let delay = if due_raw < 0 {
            Duration::from_nanos(due_raw.unsigned_abs().saturating_mul(100))
        } else {
            let now_ft = system_time_to_filetime_u64(SystemTime::now());
            let target_ft = due_raw as u64;
            if target_ft > now_ft {
                Duration::from_nanos((target_ft - now_ft).saturating_mul(100))
            } else {
                Duration::ZERO
            }
        };
        let next_fire = Instant::now().checked_add(delay);
        let period = if ms_period > 0 {
            Some(Duration::from_millis(u64::from(ms_period)))
        } else {
            None
        };
        let mut worker_slot = timer.worker.lock();
        {
            let mut c = timer.core.lock();
            if c.shutdown {
                return;
            }
            c.next_fire = next_fire;
            c.period = period;
            c.generation = c.generation.wrapping_add(1);
            timer.wake_cv.notify_all();
        }
        if worker_slot.is_none() {
            let t = Arc::clone(&timer);
            let wh = weak_host;
            *worker_slot = Some(std::thread::spawn(move || {
                let _guard = HleHostState::activate_weak(wh.clone());
                loop {
                    let should_fire = {
                        let mut c = t.core.lock();
                        if c.shutdown {
                            return;
                        }
                        match c.next_fire {
                            None => {
                                t.wake_cv.wait(&mut c);
                                false
                            }
                            Some(deadline) => {
                                let now = Instant::now();
                                if now >= deadline {
                                    c.next_fire = c.period.and_then(|p| now.checked_add(p));
                                    c.active_callbacks += 1;
                                    true
                                } else {
                                    let _ = t.wake_cv.wait_until(&mut c, deadline);
                                    false
                                }
                            }
                        }
                    };
                    if should_fire {
                        let _active_guard = TimerActiveGuard { timer: &t };
                        // SAFETY: Invoking guest timer callback with valid TEB/GS setup.
                        unsafe { invoke_tp_callback_with_teb(&wh, t.callback, t.context, pti) };
                    }
                }
            }));
        }
    });
}

/// `kernelbase!WaitForThreadpoolTimerCallbacks` (`extern "win64"`).
pub extern "win64" fn WaitForThreadpoolTimerCallbacks(pti: usize, f_cancel_pending: i32) {
    hle_ffi_guard((), || {
        let timer = with_active_host(None, |host| host.ext.lock().tp_timers.get(&pti).cloned());
        if let Some(t) = timer {
            t.wait_callbacks(f_cancel_pending != 0);
        }
    });
}

/// `kernelbase!CloseThreadpoolTimer` (`extern "win64"`).
pub extern "win64" fn CloseThreadpoolTimer(pti: usize) {
    hle_ffi_guard((), || {
        let timer = with_active_host(None, |host| host.ext.lock().tp_timers.remove(&pti));
        if let Some(t) = timer {
            t.shutdown_and_join();
        }
    });
}

/// `kernelbase!CallbackMayRunLong` (`extern "win64"`).
pub extern "win64" fn CallbackMayRunLong(_pci: *mut c_void) -> i32 {
    TRUE
}

/// `kernelbase!DisassociateCurrentThreadFromCallback` (`extern "win64"`).
pub extern "win64" fn DisassociateCurrentThreadFromCallback(_pci: *mut c_void) {}

/// `kernelbase!FreeLibraryWhenCallbackReturns` (`extern "win64"`).
pub extern "win64" fn FreeLibraryWhenCallbackReturns(_pci: *mut c_void, _hmod: usize) {}

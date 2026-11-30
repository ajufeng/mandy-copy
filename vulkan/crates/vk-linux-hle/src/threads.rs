//! Multi-threaded Win64 guest execution (`CreateThread`, `ExitThread`, `GetExitCodeThread`,
//! `ResumeThread`, `SuspendThread`, `SetThreadDescription`, `GetCurrentThread`).
//!
//! Each spawned Win64 guest thread runs on a real OS thread with its own pinned
//! [`vk_linux_loader::GuestThreadContext`] (including aligned multi-DLL static TLS blocks in
//! `gs:[0x58]`), activates a weak [`crate::host_state::ActiveHleGuard`] (so live threads never
//! hold a strong `Arc<HleHostState>` cycle blocking host teardown), enters
//! [`vk_os_pal::ScopedGuestGs`], runs `DLL_THREAD_ATTACH` / `DLL_THREAD_DETACH` TLS callbacks
//! across loaded modules, and invokes the guest `extern "win64" fn(*mut c_void) -> u32`.

#![allow(non_snake_case)]

use std::cell::{Cell, UnsafeCell};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};
use vk_d3d12x::{E_INVALIDARG, HResult, S_OK};
use vk_linux_loader::{
    DLL_THREAD_ATTACH, DLL_THREAD_DETACH, GuestThreadContext, MappedPeModule, StaticTlsTemplate,
};
use vk_os_pal::NtSyncObject;

use crate::abi::{
    CREATE_SUSPENDED, CURRENT_THREAD_PSEUDO_HANDLE, E_HANDLE, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_SIGNAL_REFUSED, FALSE,
    MAXIMUM_SUSPEND_COUNT, STILL_ACTIVE, TRUE, checked_write, hle_ffi_guard, read_utf16_z,
};
use crate::host_state::{HandleEntry, HleHostState, current_tid_u32, with_active_host};

const MAX_THREAD_DESC_UNITS: usize = 1024;
const MIN_GUEST_STACK_BYTES: usize = 256 * 1024;
const MAX_GUEST_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Shared state for one guest Win64 thread created by [`CreateThread`].
pub struct GuestThreadRecord {
    pub(crate) tid: AtomicU32,
    pub(crate) done_event: Arc<NtSyncObject>,
    pub(crate) exit_code: AtomicU32,
    pub(crate) finished: AtomicBool,
    pub(crate) cancelled: AtomicBool,
    suspend_state: Mutex<u32>,
    resume_cv: Condvar,
    description: Mutex<String>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl GuestThreadRecord {
    fn new(done_event: Arc<NtSyncObject>, initial_suspend_count: u32) -> Arc<Self> {
        Arc::new(Self {
            tid: AtomicU32::new(0),
            done_event,
            exit_code: AtomicU32::new(STILL_ACTIVE),
            finished: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            suspend_state: Mutex::new(initial_suspend_count),
            resume_cv: Condvar::new(),
            description: Mutex::new(String::new()),
            join_handle: Mutex::new(None),
        })
    }

    /// Returns the guest/OS thread ID once started.
    #[inline]
    pub fn tid(&self) -> u32 {
        self.tid.load(Ordering::Acquire)
    }

    /// Returns the recorded thread description set via [`SetThreadDescription`].
    pub fn description(&self) -> String {
        self.description.lock().clone()
    }

    /// Marks the thread cancelled (waking any initial `CREATE_SUSPENDED` wait) and joins its OS
    /// thread handle if not yet joined.
    pub(crate) fn cancel_and_join(&self) {
        self.cancelled.store(true, Ordering::Release);
        {
            let mut count = self.suspend_state.lock();
            *count = 0;
            self.resume_cv.notify_all();
        }
        if let Some(handle) = self.join_handle.lock().take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }

    fn wait_while_suspended(&self) -> bool {
        let mut count = self.suspend_state.lock();
        while *count > 0 {
            if self.cancelled.load(Ordering::Acquire) {
                return false;
            }
            self.resume_cv.wait(&mut count);
        }
        !self.cancelled.load(Ordering::Acquire)
    }

    fn resume(&self) -> u32 {
        let mut count = self.suspend_state.lock();
        let prev = *count;
        if *count > 0 {
            *count -= 1;
            if *count == 0 {
                self.resume_cv.notify_all();
            }
        }
        prev
    }

    fn suspend(&self) -> Result<u32, u32> {
        if self.finished.load(Ordering::Acquire) {
            return Err(ERROR_INVALID_HANDLE);
        }
        let mut count = self.suspend_state.lock();
        if self.finished.load(Ordering::Acquire) {
            return Err(ERROR_INVALID_HANDLE);
        }
        let prev = *count;
        if prev >= MAXIMUM_SUSPEND_COUNT {
            return Err(ERROR_SIGNAL_REFUSED);
        }
        *count = prev + 1;
        Ok(prev)
    }

    fn mark_finished(&self, code: u32) {
        self.exit_code.store(code, Ordering::Release);
        self.finished.store(true, Ordering::Release);
        let _ = self.done_event.set_event();
    }
}

#[repr(C)]
#[derive(Default)]
struct GuestExitJumpBuf {
    regs: [u64; 8],
}

thread_local! {
    static CURRENT_GUEST_EXIT_BUF: Cell<*mut GuestExitJumpBuf> = const { Cell::new(std::ptr::null_mut()) };
    static CURRENT_GUEST_RECORD: Cell<*const GuestThreadRecord> = const { Cell::new(std::ptr::null()) };
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".global vk_linux_hle_enter_guest_thread",
    ".type vk_linux_hle_enter_guest_thread, @function",
    "vk_linux_hle_enter_guest_thread:",
    "    mov [rdx + 0x00], rbx",
    "    mov [rdx + 0x08], rbp",
    "    mov [rdx + 0x10], r12",
    "    mov [rdx + 0x18], r13",
    "    mov [rdx + 0x20], r14",
    "    mov [rdx + 0x28], r15",
    "    mov [rdx + 0x30], rsp",
    "    lea rax, [rip + .Lvk_linux_hle_guest_exit_return]",
    "    mov [rdx + 0x38], rax",
    "    sub rsp, 0x28",
    "    mov rcx, rsi",
    "    call rdi",
    "    add rsp, 0x28",
    "    ret",
    ".Lvk_linux_hle_guest_exit_return:",
    "    ret",
    ".size vk_linux_hle_enter_guest_thread, . - vk_linux_hle_enter_guest_thread",
    ".global vk_linux_hle_exit_guest_thread",
    ".type vk_linux_hle_exit_guest_thread, @function",
    "vk_linux_hle_exit_guest_thread:",
    "    cld",
    "    mov eax, esi",
    "    mov rbx, [rdi + 0x00]",
    "    mov rbp, [rdi + 0x08]",
    "    mov r12, [rdi + 0x10]",
    "    mov r13, [rdi + 0x18]",
    "    mov r14, [rdi + 0x20]",
    "    mov r15, [rdi + 0x28]",
    "    mov rsp, [rdi + 0x30]",
    "    jmp qword ptr [rdi + 0x38]",
    ".size vk_linux_hle_exit_guest_thread, . - vk_linux_hle_exit_guest_thread",
);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe extern "C" {
    fn vk_linux_hle_enter_guest_thread(
        start_addr: usize,
        param: *mut c_void,
        jmp_buf: *mut GuestExitJumpBuf,
    ) -> u32;
    fn vk_linux_hle_exit_guest_thread(jmp_buf: *mut GuestExitJumpBuf, exit_code: u32) -> !;
}

struct ThreadExitSlotGuard {
    prev_buf: *mut GuestExitJumpBuf,
    prev_rec: *const GuestThreadRecord,
}

impl ThreadExitSlotGuard {
    fn install(buf: *mut GuestExitJumpBuf, rec: *const GuestThreadRecord) -> Self {
        let prev_buf = CURRENT_GUEST_EXIT_BUF.replace(buf);
        let prev_rec = CURRENT_GUEST_RECORD.replace(rec);
        Self { prev_buf, prev_rec }
    }
}

impl Drop for ThreadExitSlotGuard {
    fn drop(&mut self) {
        CURRENT_GUEST_EXIT_BUF.set(self.prev_buf);
        CURRENT_GUEST_RECORD.set(self.prev_rec);
    }
}

/// Invokes a Win64 guest function pointer `(param) -> u32` under the `ExitThread` exit trap
/// trampoline so calling [`ExitThread`] from guest code unwinds cleanly out of the guest frame
/// without executing any instructions following `ExitThread`.
///
/// # Safety
/// `start_addr` must be a valid executable `extern "win64" fn(*mut c_void) -> u32` function
/// pointer; caller must have already installed any desired `GS:` guest TEB and `ActiveHleGuard`.
pub unsafe fn call_guest_with_exit_trap(start_addr: usize, param: *mut c_void) -> u32 {
    let jmp_buf = UnsafeCell::new(GuestExitJumpBuf::default());
    let jmp_buf_ptr = jmp_buf.get();
    let cur_rec = CURRENT_GUEST_RECORD.get();
    let _slot_guard = ThreadExitSlotGuard::install(jmp_buf_ptr, cur_rec);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // SAFETY: `jmp_buf_ptr` derives from a single `UnsafeCell::get()` mutable provenance
        // shared exclusively with `CURRENT_GUEST_EXIT_BUF` for the duration of this call;
        // caller guarantees `start_addr` is an executable `extern "win64"` entry point.
        unsafe { vk_linux_hle_enter_guest_thread(start_addr, param, jmp_buf_ptr) }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = jmp_buf_ptr;
        // SAFETY: Caller guarantees `start_addr` is a valid `extern "win64"` function pointer.
        let start_fn: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute(start_addr) };
        // SAFETY: Invoking validated Win64 function pointer on non-Linux host.
        unsafe { start_fn(param) }
    }
}

struct GuestThreadLaunch {
    host_weak: Weak<HleHostState>,
    record: Arc<GuestThreadRecord>,
    start_addr: usize,
    param_addr: usize,
    image_base: u64,
    pid: u64,
    tls_templates: Vec<StaticTlsTemplate>,
    modules: Vec<Arc<MappedPeModule>>,
    tid_ready: Arc<(Mutex<Option<u32>>, Condvar)>,
}

fn invoke_module_tls_callbacks(
    modules: &[Arc<MappedPeModule>],
    ctx: &mut GuestThreadContext,
    reason: u32,
) {
    for module in modules {
        if module.tls_callback_rvas().is_empty() {
            continue;
        }
        // SAFETY: Loaded modules in `PeImageSet` have validated executable Win64 TLS callbacks.
        let _ = unsafe { module.call_tls_callbacks(ctx.teb_mut(), reason) };
    }
}

fn run_guest_thread(launch: GuestThreadLaunch) {
    let GuestThreadLaunch {
        host_weak,
        record,
        start_addr,
        param_addr,
        image_base,
        pid,
        tls_templates,
        modules,
        tid_ready,
    } = launch;

    let tid = current_tid_u32();
    record.tid.store(tid, Ordering::Release);
    {
        let (lock, cv) = &*tid_ready;
        let mut slot = lock.lock();
        *slot = Some(tid);
        cv.notify_all();
    }

    if !record.wait_while_suspended() {
        record.mark_finished(0);
        return;
    }

    if host_weak.strong_count() == 0 {
        record.mark_finished(0);
        return;
    }

    // Activate via `Weak<HleHostState>` so this guest thread NEVER holds a long-lived strong
    // `Arc<HleHostState>` that would prevent `HleHostState::drop` from running on the owner thread.
    let _hle_guard = HleHostState::activate_weak(host_weak);
    let mut ctx =
        GuestThreadContext::new_with_tls_modules(image_base, pid, u64::from(tid), &tls_templates);

    // Run `DLL_THREAD_ATTACH` TLS callbacks across all loaded modules before entering the guest
    // start routine (note: `call_tls_callbacks` installs `ScopedGuestGs` internally).
    invoke_module_tls_callbacks(&modules, &mut ctx, DLL_THREAD_ATTACH);

    // Single `UnsafeCell::get()` raw mutable pointer shared by both `CURRENT_GUEST_EXIT_BUF` and
    // `vk_linux_hle_enter_guest_thread` (zero Stacked Borrows aliasing conflict).
    let jmp_buf = UnsafeCell::new(GuestExitJumpBuf::default());
    let jmp_buf_ptr = jmp_buf.get();
    let _slot_guard = ThreadExitSlotGuard::install(jmp_buf_ptr, Arc::as_ptr(&record));

    let exit_code = {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            match vk_os_pal::ScopedGuestGs::enter(ctx.teb_mut()) {
                Ok(_gs) => {
                    // SAFETY: `start_addr` was supplied by guest `CreateThread` as an executable
                    // `extern "win64" fn(*mut c_void) -> u32`; `jmp_buf_ptr` comes from `UnsafeCell`
                    // with single mutable provenance; `_gs` keeps `GS:` pointed at `ctx.teb()`.
                    unsafe {
                        vk_linux_hle_enter_guest_thread(
                            start_addr,
                            param_addr as *mut c_void,
                            jmp_buf_ptr,
                        )
                    }
                }
                Err(err) => {
                    tracing::error!(?err, "CreateThread failed to enter ScopedGuestGs");
                    1
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = jmp_buf_ptr;
            // SAFETY: Caller supplied a valid `extern "win64" fn(*mut c_void) -> u32` start routine.
            let start_fn: unsafe extern "win64" fn(*mut c_void) -> u32 =
                unsafe { std::mem::transmute(start_addr) };
            // SAFETY: Executing guest start routine on non-Linux host.
            unsafe { start_fn(param_addr as *mut c_void) }
        }
    };

    drop(_slot_guard);
    // Run `DLL_THREAD_DETACH` TLS callbacks before tearing down `GuestThreadContext`.
    invoke_module_tls_callbacks(&modules, &mut ctx, DLL_THREAD_DETACH);

    record.mark_finished(exit_code);
}

/// `kernelbase!CreateThread` (`extern "win64"`).
///
/// Spawns a real OS thread running the Win64 guest start routine with its own pinned
/// [`GuestThreadContext`], aligned multi-DLL static TLS array (`gs:[0x58]`), active weak
/// [`crate::host_state::ActiveHleGuard`], `DLL_THREAD_ATTACH`/`DLL_THREAD_DETACH` TLS callbacks,
/// and [`vk_os_pal::ScopedGuestGs`].
///
/// # Safety
/// `lp_start_address` must point to a valid executable `extern "win64" fn(*mut c_void) -> u32`;
/// `lp_thread_id` may be null or a valid 4-byte aligned writable `*mut u32`.
pub unsafe extern "win64" fn CreateThread(
    _lp_thread_attributes: *const c_void,
    dw_stack_size: usize,
    lp_start_address: *const c_void,
    lp_parameter: *mut c_void,
    dw_creation_flags: u32,
    lp_thread_id: *mut u32,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let start_addr = lp_start_address as usize;
            if start_addr == 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if !lp_thread_id.is_null() && !lp_thread_id.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }

            // Reap finished threads whose handles have already been closed so `host.threads`
            // never grows unboundedly over long sessions.
            let mut reaped = Vec::new();
            {
                let mut list = host.threads.lock();
                let mut idx = 0usize;
                while idx < list.len() {
                    if list[idx].finished.load(Ordering::Acquire)
                        && Arc::strong_count(&list[idx]) == 1
                    {
                        reaped.push(list.swap_remove(idx));
                    } else {
                        idx += 1;
                    }
                }
            }
            for dead in reaped {
                dead.cancel_and_join();
            }

            let Ok(done_event) = host.ntsync.create_event(true, false) else {
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return 0;
            };
            let initial_suspend = u32::from((dw_creation_flags & CREATE_SUSPENDED) != 0);
            let record = GuestThreadRecord::new(Arc::new(done_event), initial_suspend);

            let image_base = host.modules.lock().main_module_handle() as u64;
            let pid = u64::from(host.process_id);
            let tls_templates = host.static_tls_templates.lock().clone();
            let modules = host
                .loaded_modules
                .lock()
                .as_ref()
                .map(|t| t.snapshot_modules())
                .unwrap_or_default();
            let host_weak = Arc::downgrade(host);
            let param_addr = lp_parameter as usize;
            let tid_ready = Arc::new((Mutex::new(None::<u32>), Condvar::new()));

            let mut builder = thread::Builder::new().name("leonida-win64-guest".to_string());
            if dw_stack_size != 0 {
                builder = builder
                    .stack_size(dw_stack_size.clamp(MIN_GUEST_STACK_BYTES, MAX_GUEST_STACK_BYTES));
            }

            let launch = GuestThreadLaunch {
                host_weak,
                record: Arc::clone(&record),
                start_addr,
                param_addr,
                image_base,
                pid,
                tls_templates,
                modules,
                tid_ready: Arc::clone(&tid_ready),
            };
            let Ok(join_handle) = builder.spawn(move || {
                run_guest_thread(launch);
            }) else {
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return 0;
            };

            *record.join_handle.lock() = Some(join_handle);

            let tid = {
                let (lock, cv) = &*tid_ready;
                let mut slot = lock.lock();
                while slot.is_none() {
                    cv.wait(&mut slot);
                }
                slot.unwrap_or(0)
            };

            // SAFETY: `lp_thread_id` checked null/alignment above.
            unsafe { checked_write(lp_thread_id, tid) };

            host.threads.lock().push(Arc::clone(&record));
            host.handles.lock().insert(HandleEntry::Thread(record))
        })
    })
}

/// `kernelbase!ExitThread` (`extern "win64"`).
///
/// Inside a thread spawned by [`CreateThread`] or entered via [`call_guest_with_exit_trap`] on
/// Linux x86-64, transfers control cleanly out of the guest frame via the saved register
/// trampoline so all Rust RAII guards (`ScopedGuestGs`, `ActiveHleGuard`, `GuestThreadContext`)
/// drop normally and `DLL_THREAD_DETACH` callbacks run.
///
/// Outside an installed exit trap (e.g., direct host-side unit test call or non-Linux target),
/// records `dw_exit_code` if a thread record is active and returns without killing the host test
/// process.
pub extern "win64" fn ExitThread(dw_exit_code: u32) {
    let jmp_buf = CURRENT_GUEST_EXIT_BUF.get();
    let rec_ptr = CURRENT_GUEST_RECORD.get();
    if !rec_ptr.is_null() {
        // SAFETY: `rec_ptr` was installed by `ThreadExitSlotGuard` for the live `Arc` on this thread.
        let rec = unsafe { &*rec_ptr };
        rec.exit_code.store(dw_exit_code, Ordering::Release);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !jmp_buf.is_null() {
        CURRENT_GUEST_EXIT_BUF.set(std::ptr::null_mut());
        // SAFETY: `jmp_buf` was populated by `vk_linux_hle_enter_guest_thread` from the single
        // `UnsafeCell` provenance on this exact thread; zero Rust values with `Drop` are live here.
        unsafe { vk_linux_hle_exit_guest_thread(jmp_buf, dw_exit_code) };
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = jmp_buf;
    }
}

/// `kernelbase!GetExitCodeThread` (`extern "win64"`).
///
/// Supports both real thread handles and [`CURRENT_THREAD_PSEUDO_HANDLE`] (`-2`).
///
/// # Safety
/// `lp_exit_code` must be a valid 4-byte aligned writable `*mut u32`.
pub unsafe extern "win64" fn GetExitCodeThread(h_thread: usize, lp_exit_code: *mut u32) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if lp_exit_code.is_null() || !lp_exit_code.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            if h_thread == CURRENT_THREAD_PSEUDO_HANDLE {
                // SAFETY: Validated non-null and aligned above.
                unsafe { checked_write(lp_exit_code, STILL_ACTIVE) };
                return TRUE;
            }
            let Some(rec) = host.handles.lock().get_thread(h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let code = if rec.finished.load(Ordering::Acquire) {
                rec.exit_code.load(Ordering::Acquire)
            } else {
                STILL_ACTIVE
            };
            // SAFETY: Validated non-null and 4-byte aligned above.
            unsafe { checked_write(lp_exit_code, code) };
            TRUE
        })
    })
}

/// `kernelbase!ResumeThread` (`extern "win64"`).
///
/// Supports both real thread handles and [`CURRENT_THREAD_PSEUDO_HANDLE`] (`-2`).
pub extern "win64" fn ResumeThread(h_thread: usize) -> u32 {
    hle_ffi_guard(u32::MAX, || {
        with_active_host(u32::MAX, |host| {
            if h_thread == CURRENT_THREAD_PSEUDO_HANDLE {
                let rec_ptr = CURRENT_GUEST_RECORD.get();
                if !rec_ptr.is_null() {
                    // SAFETY: Live record installed for the current spawned guest thread.
                    return unsafe { (*rec_ptr).resume() };
                }
                return 0;
            }
            let Some(rec) = host.handles.lock().get_thread(h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return u32::MAX;
            };
            rec.resume()
        })
    })
}

/// `kernelbase!SuspendThread` (`extern "win64"`).
///
/// Enforces `MAXIMUM_SUSPEND_COUNT` (`127`), rejects already-finished threads, and supports
/// [`CURRENT_THREAD_PSEUDO_HANDLE`] (`-2`).
pub extern "win64" fn SuspendThread(h_thread: usize) -> u32 {
    hle_ffi_guard(u32::MAX, || {
        with_active_host(u32::MAX, |host| {
            if h_thread == CURRENT_THREAD_PSEUDO_HANDLE {
                let rec_ptr = CURRENT_GUEST_RECORD.get();
                if !rec_ptr.is_null() {
                    // SAFETY: Live record installed for the current spawned guest thread.
                    return match unsafe { (*rec_ptr).suspend() } {
                        Ok(prev) => prev,
                        Err(code) => {
                            host.set_last_error(code);
                            u32::MAX
                        }
                    };
                }
                return 0;
            }
            let Some(rec) = host.handles.lock().get_thread(h_thread) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return u32::MAX;
            };
            match rec.suspend() {
                Ok(prev) => prev,
                Err(code) => {
                    host.set_last_error(code);
                    u32::MAX
                }
            }
        })
    })
}

/// `kernelbase!GetCurrentThread` (`extern "win64"`): returns the current-thread pseudo-handle (`-2`).
pub extern "win64" fn GetCurrentThread() -> usize {
    CURRENT_THREAD_PSEUDO_HANDLE
}

/// `kernelbase!SetThreadDescription` (`extern "win64"`).
///
/// # Safety
/// `lp_thread_description` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn SetThreadDescription(
    h_thread: usize,
    lp_thread_description: *const u16,
) -> HResult {
    hle_ffi_guard(E_INVALIDARG, || {
        with_active_host(E_HANDLE, |host| {
            // SAFETY: Bounded UTF-16LE read with null/alignment checks.
            let Some(desc) = (unsafe { read_utf16_z(lp_thread_description, MAX_THREAD_DESC_UNITS) })
            else {
                return E_INVALIDARG;
            };
            if h_thread == CURRENT_THREAD_PSEUDO_HANDLE {
                let tid = current_tid_u32();
                host.thread_descriptions.lock().insert(tid, desc.clone());
                let rec_ptr = CURRENT_GUEST_RECORD.get();
                if !rec_ptr.is_null() {
                    // SAFETY: Live record installed for current spawned guest thread.
                    unsafe {
                        *(*rec_ptr).description.lock() = desc;
                    }
                }
                return S_OK;
            }
            let Some(rec) = host.handles.lock().get_thread(h_thread) else {
                return E_HANDLE;
            };
            let tid = rec.tid();
            *rec.description.lock() = desc.clone();
            if tid != 0 {
                host.thread_descriptions.lock().insert(tid, desc);
            }
            S_OK
        })
    })
}

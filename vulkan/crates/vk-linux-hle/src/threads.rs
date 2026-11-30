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
use std::marker::PhantomData;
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
    suspend_count_atomic: AtomicU32,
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
            suspend_count_atomic: AtomicU32::new(initial_suspend_count),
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
            self.suspend_count_atomic.store(0, Ordering::Release);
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
            self.suspend_count_atomic.store(*count, Ordering::Release);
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
        self.suspend_count_atomic.store(*count, Ordering::Release);
        Ok(prev)
    }

    #[inline]
    fn is_suspend_requested(&self) -> bool {
        self.suspend_count_atomic.load(Ordering::Acquire) > 0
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
    static HOST_FRAME_DEPTH: Cell<u32> = const { Cell::new(0) };
    static PENDING_GUEST_EXIT: Cell<Option<u32>> = const { Cell::new(None) };
}

/// RAII guard marking an active re-entrant Rust host frame on the calling thread.
///
/// While [`host_frame_depth`] is greater than zero, [`ExitThread`] NEVER `longjmp`s across
/// live Rust `Drop`/`Mutex` guards; instead it records a deferred exit code recoverable via
/// [`take_pending_guest_exit`] so all Rust RAII frames unwind cleanly without leaking locks.
pub struct HostFrameGuard {
    _not_send: PhantomData<*mut ()>,
}

/// Marks entry into a Rust host frame that may re-enter guest Win64 code (e.g. TLS callbacks,
/// `XTaskQueue` dispatch, `IXAudio2VoiceCallback`, or SEH/VEH handlers).
#[inline]
pub fn enter_host_frame() -> HostFrameGuard {
    let _ = HOST_FRAME_DEPTH.try_with(|c| c.set(c.get().saturating_add(1)));
    HostFrameGuard {
        _not_send: PhantomData,
    }
}

impl Drop for HostFrameGuard {
    #[inline]
    fn drop(&mut self) {
        let _ = HOST_FRAME_DEPTH.try_with(|c| c.set(c.get().saturating_sub(1)));
    }
}

/// Returns the current re-entrant Rust host-frame nesting depth on the calling thread.
#[inline]
pub fn host_frame_depth() -> u32 {
    HOST_FRAME_DEPTH.try_with(Cell::get).unwrap_or(0)
}

/// Takes and clears any deferred guest [`ExitThread`] exit code recorded while inside a
/// [`HostFrameGuard`].
#[inline]
pub fn take_pending_guest_exit() -> Option<u32> {
    PENDING_GUEST_EXIT.take()
}

/// Cooperative thread suspension checkpoint invoked at Win32 wait/yield/shim boundaries.
///
/// Zero-cost lock-free fast path when no suspension is pending (`suspend_count_atomic == 0`);
/// when another thread has called [`SuspendThread`] on this guest thread, blocks cleanly until
/// [`ResumeThread`] brings the suspend count back to `0` (or host teardown cancels the thread).
#[inline]
pub fn check_suspend_checkpoint() {
    let rec_ptr = CURRENT_GUEST_RECORD.get();
    if !rec_ptr.is_null() {
        // SAFETY: `rec_ptr` is installed by `ThreadExitSlotGuard` for the live `Arc<GuestThreadRecord>`
        // owned on this thread's stack frame.
        let rec = unsafe { &*rec_ptr };
        if rec.is_suspend_requested() {
            let _ = rec.wait_while_suspended();
        }
    }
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
    let _ = take_pending_guest_exit();
    let jmp_buf = UnsafeCell::new(GuestExitJumpBuf::default());
    let jmp_buf_ptr = jmp_buf.get();
    let cur_rec = CURRENT_GUEST_RECORD.get();
    let _slot_guard = ThreadExitSlotGuard::install(jmp_buf_ptr, cur_rec);
    let code = {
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
    };
    take_pending_guest_exit().unwrap_or(code)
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
    main_tls_callbacks: Vec<(usize, u64)>,
    tid_ready: Arc<(Mutex<Option<u32>>, Condvar)>,
}

fn invoke_module_tls_callbacks(
    modules: &[Arc<MappedPeModule>],
    main_tls_callbacks: &[(usize, u64)],
    ctx: &mut GuestThreadContext,
    reason: u32,
) {
    let _host_frame = enter_host_frame();
    for module in modules {
        if module.tls_callback_rvas().is_empty() {
            continue;
        }
        // SAFETY: Loaded modules in `PeImageSet` have validated executable Win64 TLS callbacks.
        let _ = unsafe { module.call_tls_callbacks(ctx.teb_mut(), reason) };
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if modules.is_empty() && !main_tls_callbacks.is_empty() {
        let teb = ctx.teb_mut();
        if teb.self_ptr == 0 {
            teb.init_self_ptr();
        }
        if let Ok(_gs) = vk_os_pal::ScopedGuestGs::enter(teb) {
            for &(base, cb_va) in main_tls_callbacks {
                // SAFETY: `cb_va` was pre-validated executable in `MappedPeModule::load` and
                // belongs to the live main module registered via `register_main_module`.
                let cb: unsafe extern "win64" fn(usize, u32, usize) =
                    unsafe { std::mem::transmute(cb_va as usize) };
                // SAFETY: Invoking pre-validated Win64 TLS callback under active `ScopedGuestGs`.
                unsafe { cb(base, reason, 0) };
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = main_tls_callbacks;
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
        main_tls_callbacks,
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

    #[cfg(target_os = "linux")]
    let _alt_stack = vk_os_pal::watch::SigAltStackGuard::install(0).ok();

    // Activate via `Weak<HleHostState>` so this guest thread NEVER holds a long-lived strong
    // `Arc<HleHostState>` that would prevent `HleHostState::drop` from running on the owner thread.
    let _hle_guard = HleHostState::activate_weak(host_weak);
    let mut ctx =
        GuestThreadContext::new_with_tls_modules(image_base, pid, u64::from(tid), &tls_templates);
    ctx.set_process_heap(crate::win32_heap::DEFAULT_PROCESS_HEAP_HANDLE as u64);
    let peb_ldr = with_active_host(0, |h| h.peb_ldr_addr.load(Ordering::Acquire));
    if peb_ldr != 0 {
        ctx.set_peb_ldr(peb_ldr);
    }

    // Run `DLL_THREAD_ATTACH` TLS callbacks across all loaded modules before entering the guest
    // start routine (note: `call_tls_callbacks` installs `ScopedGuestGs` internally).
    let _ = take_pending_guest_exit();
    invoke_module_tls_callbacks(&modules, &main_tls_callbacks, &mut ctx, DLL_THREAD_ATTACH);

    // Single `UnsafeCell::get()` raw mutable pointer shared by both `CURRENT_GUEST_EXIT_BUF` and
    // `vk_linux_hle_enter_guest_thread` (zero Stacked Borrows aliasing conflict).
    let jmp_buf = UnsafeCell::new(GuestExitJumpBuf::default());
    let jmp_buf_ptr = jmp_buf.get();
    let _slot_guard = ThreadExitSlotGuard::install(jmp_buf_ptr, Arc::as_ptr(&record));

    let exit_code = if let Some(early_exit) = take_pending_guest_exit() {
        early_exit
    } else {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            match vk_os_pal::ScopedGuestGs::enter(ctx.teb_mut()) {
                Ok(_gs) => {
                    // SAFETY: `start_addr` was supplied by guest `CreateThread` as an executable
                    // `extern "win64" fn(*mut c_void) -> u32`; `jmp_buf_ptr` comes from `UnsafeCell`
                    // with single mutable provenance; `_gs` keeps `GS:` pointed at `ctx.teb()`.
                    let code = unsafe {
                        vk_linux_hle_enter_guest_thread(
                            start_addr,
                            param_addr as *mut c_void,
                            jmp_buf_ptr,
                        )
                    };
                    take_pending_guest_exit().unwrap_or(code)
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
            let code = unsafe { start_fn(param_addr as *mut c_void) };
            take_pending_guest_exit().unwrap_or(code)
        }
    };

    drop(_slot_guard);
    // Run per-thread FLS destructors (outside locks under `HostFrameGuard` + guest `GS:`) and
    // prune this thread's FLS values before `DLL_THREAD_DETACH`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if let Ok(_gs) = vk_os_pal::ScopedGuestGs::enter(ctx.teb_mut()) {
            crate::win32_sync::run_thread_fls_destructors(tid);
        } else {
            crate::win32_sync::run_thread_fls_destructors(tid);
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        crate::win32_sync::run_thread_fls_destructors(tid);
    }
    // Run `DLL_THREAD_DETACH` TLS callbacks before tearing down `GuestThreadContext`.
    invoke_module_tls_callbacks(&modules, &main_tls_callbacks, &mut ctx, DLL_THREAD_DETACH);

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
            let main_tls_callbacks = if modules.is_empty() {
                host.main_module_meta
                    .lock()
                    .as_ref()
                    .map(|m| {
                        m.tls_callback_vas
                            .iter()
                            .map(|&va| (m.mapped_base, va))
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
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
                main_tls_callbacks,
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

    // Never `longjmp` across live Rust host frames (`Drop` guards / `Mutex` locks).
    // Record the deferred exit code and return so host RAII unwinds cleanly.
    if HOST_FRAME_DEPTH.get() > 0 {
        PENDING_GUEST_EXIT.set(Some(dw_exit_code));
        tracing::debug!(
            exit_code = dw_exit_code,
            depth = HOST_FRAME_DEPTH.get(),
            "ExitThread deferred across active re-entrant Rust host frame"
        );
        return;
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !jmp_buf.is_null() {
        CURRENT_GUEST_EXIT_BUF.set(std::ptr::null_mut());
        // SAFETY: `jmp_buf` was populated by `vk_linux_hle_enter_guest_thread` from the single
        // `UnsafeCell` provenance on this exact thread; `HOST_FRAME_DEPTH == 0` guarantees zero
        // intermediate Rust `Drop` / `Mutex` frames are skipped.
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

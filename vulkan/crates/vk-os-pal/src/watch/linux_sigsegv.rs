//! Async-signal-safe Linux `SIGSEGV(SA_SIGINFO | SA_ONSTACK)` write-fault guard.
//!
//! Strict async-signal-safety invariants enforced inside `sigsegv_trampoline`:
//! - **Zero** heap allocations (`malloc`/`Box`/`Vec`/`String`).
//! - **Zero** mutexes or `parking_lot` locks (only lock-free `AtomicUsize`/`AtomicPtr` loads
//!   and `vk_memory`'s Level 6 `ProtectStripeLock` + raw `mprotect(2)`).
//! - **Zero** panics or unwinding.
//! - Saves and restores thread-local `errno` (`__errno_location`) on every exit path.
//! - Tracks active in-flight invocations via `IN_FLIGHT: AtomicUsize` so [`SigsegvGuard::drop`]
//!   drains concurrent signal handlers before freeing owned state or releasing `INSTALL_MUTEX`.
//! - Executes on a dedicated per-thread 64 KiB `sigaltstack` installed by [`SigAltStackGuard`].
//! - Gates write-guard dispatch strictly on `si_code == SEGV_ACCERR`, and chains cleanly to the
//!   previous `sigaction` (`SA_SIGINFO`, legacy `sa_handler`, `SA_RESETHAND`, `SIG_DFL`, and
//!   `libc::raise(sig)` for non-hardware `si_code <= 0` signals).

use std::cell::{Cell, UnsafeCell};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use vk_memory::AddressSpace;

use crate::error::PalError;
use crate::watch::{FaultCallback, WriteFaultAction};

/// Default alternate signal stack size per thread (64 KiB usable + 4 KiB `PROT_NONE` guard page).
pub const DEFAULT_ALT_STACK_BYTES: usize = 65_536;
/// Linux `si_code`: address not mapped to object (`<asm-generic/siginfo.h>`).
pub const SEGV_MAPERR: libc::c_int = 1;
/// Linux `si_code`: invalid permissions for mapped object (`<asm-generic/siginfo.h>`).
pub const SEGV_ACCERR: libc::c_int = 2;
const GUARD_PAGE_BYTES: usize = 4096;

thread_local! {
    /// Prevents nested `SigAltStackGuard` installation on the same thread (which could otherwise
    /// allow out-of-order drops restoring an unmapped stack pointer).
    static ALT_STACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// `Sync` wrapper around the saved previous `sigaction` struct.
///
/// Written exclusively under `INSTALL_MUTEX` BEFORE installing `sigsegv_trampoline` (with
/// `Release` publication via `PREV_ACTION_VALID`) and read-only inside the signal handler while
/// `IN_FLIGHT > 0`.
struct PrevSigactionCell(UnsafeCell<libc::sigaction>);

// SAFETY: Synchronized via `INSTALL_MUTEX` on install/uninstall, `IN_FLIGHT` drain on drop,
// and `Release`/`Acquire` via `PREV_ACTION_VALID` before the signal handler reads it.
unsafe impl Sync for PrevSigactionCell {}

pub(crate) static INSTALL_MUTEX: Mutex<()> = Mutex::new(());
static GUARD_INSTALLED: AtomicBool = AtomicBool::new(false);
static SIGSEGV_TRAMPOLINE_REFS: AtomicUsize = AtomicUsize::new(0);
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_CALLBACK: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_CTX: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static PREV_ACTION_VALID: AtomicBool = AtomicBool::new(false);
static PREV_SIGACTION: PrevSigactionCell = {
    // SAFETY: `libc::sigaction` is a plain C struct valid when zero-initialized prior to
    // population by `libc::sigaction(SIGSEGV, ...)`.
    PrevSigactionCell(UnsafeCell::new(unsafe { MaybeUninit::zeroed().assume_init() }))
};

static FAULTS_HANDLED: AtomicU64 = AtomicU64::new(0);
static FAULTS_CHAINED: AtomicU64 = AtomicU64::new(0);

/// Returns `(faults_handled, faults_chained)` telemetry counters from the process-wide guard.
#[inline]
pub fn sigsegv_fault_stats() -> (u64, u64) {
    (
        FAULTS_HANDLED.load(Ordering::Relaxed),
        FAULTS_CHAINED.load(Ordering::Relaxed),
    )
}

/// Zero-alloc RAII guard saving and restoring thread-local `errno` across the signal handler.
pub(crate) struct ErrnoSaveGuard {
    saved: libc::c_int,
    restored: bool,
}

impl ErrnoSaveGuard {
    #[inline]
    pub(crate) fn save() -> Self {
        // SAFETY: `libc::__errno_location` returns a valid pointer to the calling thread's `errno`.
        let saved = unsafe { *libc::__errno_location() };
        Self {
            saved,
            restored: false,
        }
    }

    #[inline]
    pub(crate) fn restore_now(&mut self) {
        if !self.restored {
            self.restored = true;
            // SAFETY: Restoring thread-local `errno` before returning or tail-chaining.
            unsafe {
                *libc::__errno_location() = self.saved;
            }
        }
    }
}

impl Drop for ErrnoSaveGuard {
    #[inline]
    fn drop(&mut self) {
        self.restore_now();
    }
}

/// Zero-alloc RAII guard tracking active threads inside `sigsegv_trampoline` so `SigsegvGuard::drop`
/// waits for all in-flight handlers before releasing owned resources or mutating `PREV_SIGACTION`.
struct InFlightGuard {
    active: bool,
}

impl InFlightGuard {
    #[inline]
    fn enter() -> Self {
        // `SeqCst` pairs with `SeqCst` stores to `ACTIVE_CALLBACK`/`PREV_ACTION_VALID` + `SeqCst`
        // load of `IN_FLIGHT` in `SigsegvGuard::drop` (Dekker store-load ordering).
        IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        Self { active: true }
    }

    #[inline]
    fn leave_now(&mut self) {
        if self.active {
            self.active = false;
            IN_FLIGHT.fetch_sub(1, Ordering::Release);
        }
    }
}

impl Drop for InFlightGuard {
    #[inline]
    fn drop(&mut self) {
        self.leave_now();
    }
}

/// Per-thread RAII `sigaltstack` guard allocating a guarded alternate signal stack so
/// `SIGSEGV(SA_ONSTACK)` never touches the thread's active stack or SysV red zone.
///
/// At most one [`SigAltStackGuard`] may be active per OS thread at a time.
pub struct SigAltStackGuard {
    mmap_base: *mut c_void,
    stack_ptr: *mut c_void,
    mmap_len: usize,
    prev_stack: libc::stack_t,
    /// `sigaltstack` is strictly per-OS-thread; prevent moving the guard across threads.
    _not_send: PhantomData<*mut ()>,
}

impl SigAltStackGuard {
    /// Installs a guarded alternate signal stack of `stack_bytes` usable bytes (at least
    /// `DEFAULT_ALT_STACK_BYTES`) on the calling thread.
    pub fn install(stack_bytes: usize) -> Result<Self, PalError> {
        let already_active = ALT_STACK_ACTIVE.with(|c| c.get());
        if already_active {
            return Err(PalError::AlreadyActive {
                what: "SigAltStackGuard (current thread)",
            });
        }

        let usable = stack_bytes.max(DEFAULT_ALT_STACK_BYTES);
        let usable_aligned = usable
            .checked_add(4095)
            .map(|v| v & !4095)
            .ok_or(PalError::InvalidArgument {
                detail: "sigaltstack usable size overflow",
            })?;
        let mmap_len = usable_aligned
            .checked_add(GUARD_PAGE_BYTES)
            .ok_or(PalError::InvalidArgument {
                detail: "sigaltstack total size overflow",
            })?;

        // SAFETY: Anonymous private mapping for this thread's alternate signal stack.
        let mmap_base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                mmap_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mmap_base == libc::MAP_FAILED {
            return Err(PalError::from_io(
                "mmap(sigaltstack)",
                std::io::Error::last_os_error(),
            ));
        }

        // Guard the lowest 4 KiB page against stack overflow inside the signal handler.
        // SAFETY: `mmap_base` is page-aligned and `GUARD_PAGE_BYTES <= mmap_len`.
        let guard_rc = unsafe { libc::mprotect(mmap_base, GUARD_PAGE_BYTES, libc::PROT_NONE) };
        if guard_rc != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: Roll back the mapping we just created.
            unsafe {
                let _ = libc::munmap(mmap_base, mmap_len);
            }
            return Err(PalError::from_io("mprotect(sigaltstack guard)", err));
        }

        // SAFETY: `GUARD_PAGE_BYTES < mmap_len` within the mapping we just allocated.
        let stack_ptr = unsafe { mmap_base.cast::<u8>().add(GUARD_PAGE_BYTES).cast::<c_void>() };
        let new_stack = libc::stack_t {
            ss_sp: stack_ptr,
            ss_flags: 0,
            ss_size: usable_aligned,
        };
        let mut prev_stack: libc::stack_t = libc::stack_t {
            ss_sp: ptr::null_mut(),
            ss_flags: libc::SS_DISABLE,
            ss_size: 0,
        };
        // SAFETY: `new_stack` points to valid RW memory `[stack_ptr, stack_ptr + usable_aligned)`.
        let rc = unsafe { libc::sigaltstack(&new_stack, &mut prev_stack) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: `sigaltstack` failed, so unmapping our fresh buffer is immediately safe.
            unsafe {
                let _ = libc::munmap(mmap_base, mmap_len);
            }
            return Err(PalError::from_io("sigaltstack(install)", err));
        }

        // Strip `SS_ONSTACK` (a read-only status flag rejected as `EINVAL` if passed back to `sigaltstack`).
        prev_stack.ss_flags &= !libc::SS_ONSTACK;
        ALT_STACK_ACTIVE.with(|c| c.set(true));

        Ok(Self {
            mmap_base,
            stack_ptr,
            mmap_len,
            prev_stack,
            _not_send: PhantomData,
        })
    }

    /// Returns the usable byte size of the installed alternate stack.
    #[inline]
    pub const fn usable_bytes(&self) -> usize {
        self.mmap_len - GUARD_PAGE_BYTES
    }
}

impl Drop for SigAltStackGuard {
    fn drop(&mut self) {
        let mut cur = libc::stack_t {
            ss_sp: ptr::null_mut(),
            ss_flags: 0,
            ss_size: 0,
        };
        // SAFETY: Querying current thread's active `sigaltstack` without mutating it.
        let query_ok = unsafe { libc::sigaltstack(ptr::null(), &mut cur) == 0 };
        let can_uninstall =
            query_ok && cur.ss_sp == self.stack_ptr && (cur.ss_flags & libc::SS_ONSTACK) == 0;

        if can_uninstall {
            let restore = if (self.prev_stack.ss_flags & libc::SS_DISABLE) != 0
                || self.prev_stack.ss_sp.is_null()
            {
                libc::stack_t {
                    ss_sp: ptr::null_mut(),
                    ss_flags: libc::SS_DISABLE,
                    ss_size: 0,
                }
            } else {
                libc::stack_t {
                    ss_sp: self.prev_stack.ss_sp,
                    ss_flags: self.prev_stack.ss_flags & !libc::SS_ONSTACK,
                    ss_size: self.prev_stack.ss_size,
                }
            };
            // SAFETY: Only unmap `mmap_base` if `sigaltstack` cleanly swapped away from `self.stack_ptr`.
            let restored = unsafe { libc::sigaltstack(&restore, ptr::null_mut()) == 0 };
            if restored {
                ALT_STACK_ACTIVE.with(|c| c.set(false));
                // SAFETY: `self.stack_ptr` is no longer registered as the thread's alternate stack.
                unsafe {
                    let _ = libc::munmap(self.mmap_base, self.mmap_len);
                }
                return;
            }
        }
        // If we are currently executing on the altstack or another subsystem replaced it,
        // intentionally keep the mapping alive rather than causing a kernel UAF.
        ALT_STACK_ACTIVE.with(|c| c.set(false));
    }
}

/// Extracts whether a Linux `SIGSEGV` (`SEGV_ACCERR`) fault was triggered by a memory write.
#[inline]
pub(crate) unsafe fn is_write_fault(info: *const libc::siginfo_t, uctx: *const c_void) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !uctx.is_null() {
            // SAFETY: Kernel passes a valid `*const ucontext_t` as the 3rd `SA_SIGINFO` argument.
            let uc = unsafe { &*(uctx as *const libc::ucontext_t) };
            // x86 page-fault error code bit 1 (`PF_WRITE = 0x2`) is set iff the access was a write.
            let err = uc.uc_mcontext.gregs[libc::REG_ERR as usize];
            return (err & 0x2) != 0;
        }
        let _ = info;
        false
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = uctx;
        if info.is_null() {
            return false;
        }
        // SAFETY: Kernel passes a valid `*const siginfo_t`.
        unsafe { (*info).si_code == SEGV_ACCERR }
    }
}

/// Installs a clean `SIG_DFL` disposition for `sig` (zeroed flags, empty mask).
#[inline]
pub(crate) unsafe fn restore_signal_default(sig: libc::c_int) {
    // SAFETY: Zeroed `libc::sigaction` is valid; setting `sa_sigaction = SIG_DFL` clears stale flags.
    let mut dfl: libc::sigaction = unsafe { MaybeUninit::zeroed().assume_init() };
    dfl.sa_sigaction = libc::SIG_DFL;
    // SAFETY: `sigemptyset` and `sigaction` are POSIX async-signal-safe.
    unsafe {
        libc::sigemptyset(&mut dfl.sa_mask);
        let _ = libc::sigaction(sig, &dfl, ptr::null_mut());
    }
}

/// Installs a clean `SIG_DFL` disposition for `SIGSEGV` (zeroed flags, empty mask).
#[inline]
unsafe fn restore_sigsegv_default() {
    // SAFETY: Delegates directly to `restore_signal_default(SIGSEGV)`.
    unsafe {
        restore_signal_default(libc::SIGSEGV);
    }
}

/// Async-signal-safe `SIGSEGV(SA_SIGINFO | SA_ONSTACK)` handler trampoline.
///
/// Strictly zero heap allocation, zero mutexes, zero panics; saves/restores `errno` and tracks
/// `IN_FLIGHT` across its entire lifetime.
unsafe extern "C" fn sigsegv_trampoline(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut c_void,
) {
    let mut errno_guard = ErrnoSaveGuard::save();
    let mut in_flight = InFlightGuard::enter();

    // Gate write-guard dispatch strictly on hardware permission faults (`SEGV_ACCERR`).
    // Unmapped pages (`SEGV_MAPERR`), `#GP` (`SI_KERNEL`), and async `kill`/`raise` (`si_code <= 0`)
    // skip the write-guard callback and chain directly to the previous disposition.
    let si_code = if info.is_null() {
        0
    } else {
        // SAFETY: Kernel passes a valid `siginfo_t` pointer to `SA_SIGINFO` handlers.
        unsafe { (*info).si_code }
    };

    if si_code == SEGV_ACCERR {
        // `SeqCst` load pairs with `IN_FLIGHT.fetch_add(1, SeqCst)` and `Drop`'s `SeqCst` store/load.
        let cb_addr = ACTIVE_CALLBACK.load(Ordering::SeqCst);
        if cb_addr != 0 {
            // SAFETY: `info` is non-null (`si_code == SEGV_ACCERR`) and kernel-populated.
            let fault_va = unsafe { (*info).si_addr() as usize as u64 };
            // SAFETY: `info` and `uctx` are kernel-provided signal context pointers.
            let is_write = unsafe { is_write_fault(info, uctx) };
            let ctx = ACTIVE_CTX.load(Ordering::Acquire);
            // SAFETY: `cb_addr` was stored by `SigsegvGuard::install` from a valid `FaultCallback`.
            let cb: FaultCallback = unsafe { core::mem::transmute(cb_addr) };
            // SAFETY: `cb` obeys the async-signal-safe `FaultCallback` contract and `ctx` remains
            // valid while `in_flight` holds `IN_FLIGHT > 0`.
            let action = unsafe { cb(fault_va, is_write, ctx) };
            if action == WriteFaultAction::ContinueExecution {
                FAULTS_HANDLED.fetch_add(1, Ordering::Relaxed);
                in_flight.leave_now();
                errno_guard.restore_now();
                return;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    if si_code > 0 {
        // After `AddressSpace` write-watch declines (or for non-`SEGV_ACCERR` hardware faults),
        // give the registered async-signal-safe guest trap handler (`STATUS_ACCESS_VIOLATION`)
        // an opportunity to handle and resume execution directly.
        // SAFETY: `info` and `uctx` are kernel-provided signal context pointers; `IN_FLIGHT > 0`.
        if unsafe { crate::watch::linux_trap::try_dispatch_sigsegv_trap(sig, info, uctx) } {
            in_flight.leave_now();
            errno_guard.restore_now();
            return;
        }
    }

    FAULTS_CHAINED.fetch_add(1, Ordering::Relaxed);
    let prev_opt = if PREV_ACTION_VALID.load(Ordering::SeqCst) {
        // SAFETY: `PREV_SIGACTION` is immutable while `IN_FLIGHT > 0`.
        Some(unsafe { *PREV_SIGACTION.0.get() })
    } else {
        None
    };

    if let Some(prev) = prev_opt {
        let is_siginfo = (prev.sa_flags & libc::SA_SIGINFO) != 0;
        let handler_addr = prev.sa_sigaction;
        if handler_addr == libc::SIG_IGN && si_code <= 0 {
            // Preserve previous `SIG_IGN` disposition for software-raised signals (`kill`/`raise`)
            // without uninstalling our trampoline or terminating the process.
            in_flight.leave_now();
            errno_guard.restore_now();
            return;
        }
        let is_callable =
            handler_addr != 0 && handler_addr != libc::SIG_DFL && handler_addr != libc::SIG_IGN;

        if is_callable {
            if (prev.sa_flags & libc::SA_RESETHAND) != 0 {
                // One-shot previous handler: reset to `SIG_DFL` and mark consumed so a later
                // `SigsegvGuard::drop` does not reinstall the already-fired one-shot handler.
                // SAFETY: `restore_sigsegv_default` is async-signal-safe.
                unsafe {
                    restore_sigsegv_default();
                }
                PREV_ACTION_VALID.store(false, Ordering::SeqCst);
            }
            // Drop our `IN_FLIGHT` count and restore `errno` BEFORE tail-chaining in case the
            // previous handler never returns (e.g., `siglongjmp` or `_exit`).
            in_flight.leave_now();
            errno_guard.restore_now();

            if is_siginfo {
                // SAFETY: Previous handler had `SA_SIGINFO` set with a valid 3-arg fn pointer.
                let prev_fn: unsafe extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut c_void) =
                    unsafe { core::mem::transmute(handler_addr) };
                // SAFETY: Forwarding exact signal arguments to the previous `SA_SIGINFO` handler.
                unsafe {
                    prev_fn(sig, info, uctx);
                }
            } else {
                // SAFETY: Previous handler was a standard 1-arg signal handler.
                let prev_fn: unsafe extern "C" fn(libc::c_int) =
                    unsafe { core::mem::transmute(handler_addr) };
                // SAFETY: Invoking chained 1-arg handler with `sig`.
                unsafe {
                    prev_fn(sig);
                }
            }
            return;
        }
    }

    // No callable previous handler (`SIG_DFL` / `SIG_IGN`): restore a clean `SIG_DFL` action.
    // SAFETY: `restore_sigsegv_default` uses a zeroed `sigaction` with `SIG_DFL`.
    unsafe {
        restore_sigsegv_default();
    }
    in_flight.leave_now();
    errno_guard.restore_now();

    // For non-fault signals (`si_code <= 0` from `kill`/`raise`), simply returning would swallow
    // the signal instead of terminating; re-raise with `SIG_DFL` now active.
    if si_code <= 0 {
        // SAFETY: `raise(sig)` is POSIX async-signal-safe and delivers to the restored `SIG_DFL`.
        unsafe {
            let _ = libc::raise(sig);
        }
    }
}

/// Async-signal-safe [`FaultCallback`] bridging directly into `vk_memory::AddressSpace`.
unsafe extern "C" fn address_space_fault_callback(
    fault_va: u64,
    is_write: bool,
    ctx: *mut c_void,
) -> WriteFaultAction {
    if !is_write || ctx.is_null() {
        return WriteFaultAction::ContinueSearch;
    }
    // SAFETY: `ctx` was created via `Arc::into_raw` by `SigsegvGuard::install_for_address_space`
    // and `SigsegvGuard::drop` drains `IN_FLIGHT == 0` before calling `Arc::from_raw`.
    let space = unsafe { &*(ctx as *const AddressSpace) };
    space.handle_veh_write_fault(fault_va).into()
}

/// Ensures `sigsegv_trampoline` is installed for `SIGSEGV` (reference-counted across
/// [`SigsegvGuard`] and [`crate::watch::linux_trap::GuestTrapGuard`]).
///
/// Caller MUST hold `INSTALL_MUTEX`.
pub(crate) fn acquire_sigsegv_trampoline_locked() -> Result<(), PalError> {
    let refs = SIGSEGV_TRAMPOLINE_REFS.load(Ordering::Acquire);
    if refs > 0 {
        SIGSEGV_TRAMPOLINE_REFS.store(refs + 1, Ordering::Release);
        return Ok(());
    }

    // Defensive drain before mutating `PREV_SIGACTION`.
    while IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        core::hint::spin_loop();
    }

    // Capture current `SIGSEGV` action first so `PREV_SIGACTION` is initialized BEFORE our
    // trampoline can ever execute.
    // SAFETY: `libc::sigaction` is a plain C struct safe to zero-initialize.
    let mut prev: libc::sigaction = unsafe { MaybeUninit::zeroed().assume_init() };
    // SAFETY: Querying current `SIGSEGV` disposition into `prev`.
    let query_rc = unsafe { libc::sigaction(libc::SIGSEGV, ptr::null(), &mut prev) };
    if query_rc != 0 {
        return Err(PalError::from_io(
            "sigaction(query SIGSEGV)",
            std::io::Error::last_os_error(),
        ));
    }

    // SAFETY: Holding `INSTALL_MUTEX`, `SIGSEGV_TRAMPOLINE_REFS == 0`, and `IN_FLIGHT == 0`.
    unsafe {
        *PREV_SIGACTION.0.get() = prev;
    }
    PREV_ACTION_VALID.store(true, Ordering::Release);

    // SAFETY: `libc::sigaction` is a plain C struct safe to zero-initialize.
    let mut action: libc::sigaction = unsafe { MaybeUninit::zeroed().assume_init() };
    action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
    action.sa_sigaction = sigsegv_trampoline as *const () as usize;
    // SAFETY: Initializes an empty signal mask for `action.sa_mask`.
    unsafe {
        libc::sigemptyset(&mut action.sa_mask);
    }

    // SAFETY: Installing `sigsegv_trampoline` with `SA_SIGINFO | SA_ONSTACK`.
    let rc = unsafe { libc::sigaction(libc::SIGSEGV, &action, ptr::null_mut()) };
    if rc != 0 {
        PREV_ACTION_VALID.store(false, Ordering::Release);
        return Err(PalError::from_io(
            "sigaction(install SIGSEGV)",
            std::io::Error::last_os_error(),
        ));
    }

    SIGSEGV_TRAMPOLINE_REFS.store(1, Ordering::Release);
    Ok(())
}

/// Releases one consumer reference on `sigsegv_trampoline`, restoring `PREV_SIGACTION` when the
/// last consumer drops, and drains `IN_FLIGHT == 0` so cleared callback/context state is never
/// observed after drop.
///
/// Caller MUST hold `INSTALL_MUTEX` and MUST have already cleared its own atomic callback pointer
/// with `Ordering::SeqCst`.
pub(crate) fn release_sigsegv_trampoline_locked() {
    let prev_refs = SIGSEGV_TRAMPOLINE_REFS.load(Ordering::Acquire);
    let next_refs = prev_refs.saturating_sub(1);
    SIGSEGV_TRAMPOLINE_REFS.store(next_refs, Ordering::SeqCst);
    if next_refs == 0 && PREV_ACTION_VALID.load(Ordering::Acquire) {
        // SAFETY: `PREV_SIGACTION` was populated when the first consumer installed the trampoline.
        let prev = unsafe { *PREV_SIGACTION.0.get() };
        // SAFETY: Restore previous `SIGSEGV` disposition FIRST (while keeping
        // `PREV_ACTION_VALID == true` until `IN_FLIGHT == 0` so in-flight handlers still chain
        // to `prev` instead of overwriting it with `SIG_DFL`).
        unsafe {
            let _ = libc::sigaction(libc::SIGSEGV, &prev, ptr::null_mut());
        }
    }
    // Drain any threads already inside `sigsegv_trampoline` before clearing `PREV_ACTION_VALID`
    // or allowing callers to drop owned callback state.
    while IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        core::hint::spin_loop();
    }
    if next_refs == 0 {
        PREV_ACTION_VALID.store(false, Ordering::SeqCst);
    }
}

/// RAII handle owning the process-wide `SIGSEGV(SA_SIGINFO | SA_ONSTACK)` write-fault handler.
///
/// Dropping this guard restores the previous `SIGSEGV` `sigaction` (when no guest trap handler
/// remains active), drains all in-flight signal handler executions (`IN_FLIGHT == 0`), and only
/// then releases any owned `Arc<AddressSpace>`.
pub struct SigsegvGuard {
    owned_space_raw: *const AddressSpace,
}

// SAFETY: `SigsegvGuard` coordinates install/uninstall through `INSTALL_MUTEX` and owns an `Arc`
// pointer to a `Send + Sync` `AddressSpace`.
unsafe impl Send for SigsegvGuard {}

impl SigsegvGuard {
    /// Installs a custom async-signal-safe [`FaultCallback`] as the `SIGSEGV` guard handler.
    ///
    /// # Safety
    /// - `ctx` must remain valid for dereference by `callback` until the returned [`SigsegvGuard`]
    ///   is dropped.
    /// - `callback` must be 100% async-signal-safe (zero heap allocation, zero non-leaf locks,
    ///   zero panics).
    pub unsafe fn install(callback: FaultCallback, ctx: *mut c_void) -> Result<Self, PalError> {
        let _lock = INSTALL_MUTEX.lock();
        if GUARD_INSTALLED.load(Ordering::Acquire) {
            return Err(PalError::AlreadyActive {
                what: "SigsegvGuard",
            });
        }

        ACTIVE_CTX.store(ctx, Ordering::Release);
        ACTIVE_CALLBACK.store(callback as usize, Ordering::Release);

        if let Err(err) = acquire_sigsegv_trampoline_locked() {
            ACTIVE_CALLBACK.store(0, Ordering::Release);
            ACTIVE_CTX.store(ptr::null_mut(), Ordering::Release);
            return Err(err);
        }

        GUARD_INSTALLED.store(true, Ordering::Release);
        Ok(Self {
            owned_space_raw: ptr::null(),
        })
    }

    /// Installs the async-signal-safe `SIGSEGV` handler wired directly to
    /// `vk_memory::AddressSpace::handle_veh_write_fault`.
    pub fn install_for_address_space(space: Arc<AddressSpace>) -> Result<Self, PalError> {
        let raw = Arc::into_raw(space);
        // SAFETY: `address_space_fault_callback` is async-signal-safe (L6 stripe + `mprotect` only)
        // and `raw` stays alive until after `SigsegvGuard::drop` restores `sigaction` and drains `IN_FLIGHT`.
        match unsafe { Self::install(address_space_fault_callback, raw.cast_mut().cast::<c_void>()) }
        {
            Ok(mut guard) => {
                guard.owned_space_raw = raw;
                Ok(guard)
            }
            Err(err) => {
                // SAFETY: Installation failed; reclaim the `Arc` so it does not leak.
                unsafe {
                    drop(Arc::from_raw(raw));
                }
                Err(err)
            }
        }
    }
}

impl Drop for SigsegvGuard {
    fn drop(&mut self) {
        let _lock = INSTALL_MUTEX.lock();
        if GUARD_INSTALLED.swap(false, Ordering::AcqRel) {
            ACTIVE_CALLBACK.store(0, Ordering::SeqCst);
            ACTIVE_CTX.store(ptr::null_mut(), Ordering::SeqCst);
            release_sigsegv_trampoline_locked();
        }
        if !self.owned_space_raw.is_null() {
            // SAFETY: `ACTIVE_CALLBACK == 0` and `IN_FLIGHT == 0`, so no thread can reference `owned_space_raw`.
            unsafe {
                drop(Arc::from_raw(self.owned_space_raw));
            }
            self.owned_space_raw = ptr::null();
        }
    }
}

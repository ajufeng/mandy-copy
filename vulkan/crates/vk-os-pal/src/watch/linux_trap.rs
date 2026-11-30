//! Async-signal-safe Linux x86-64 POSIX signal -> Win64 SEH guest trap dispatcher.
//!
//! Translates synchronous hardware traps/faults into [`GuestTrapContext`] for a registered
//! [`GuestTrapCallback`]:
//! - `SIGSEGV` -> [`STATUS_ACCESS_VIOLATION`] (invoked from [`crate::watch::linux_sigsegv`]
//!   strictly AFTER `AddressSpace` write-watch declines the fault)
//! - `SIGILL` -> [`STATUS_ILLEGAL_INSTRUCTION`]
//! - `SIGTRAP` -> [`STATUS_BREAKPOINT`]
//! - `SIGFPE` -> [`STATUS_INTEGER_DIVIDE_BY_ZERO`]
//!
//! Strict async-signal-safety invariants:
//! - **Zero** heap allocations, **zero** non-leaf locks, **zero** panics inside signal trampolines.
//! - Saves and restores thread-local `errno` on every exit path.
//! - Tracks active invocations via `TRAP_IN_FLIGHT` + `linux_sigsegv`'s `IN_FLIGHT` so
//!   [`GuestTrapGuard::drop`] drains every in-flight handler before returning.

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use crate::error::PalError;
use crate::watch::linux_sigsegv::{
    ErrnoSaveGuard, INSTALL_MUTEX, acquire_sigsegv_trampoline_locked, is_write_fault,
    release_sigsegv_trampoline_locked, restore_signal_default,
};
use crate::watch::trap::{
    GuestTrapAction, GuestTrapCallback, GuestTrapContext, STATUS_ACCESS_VIOLATION,
    STATUS_BREAKPOINT, STATUS_ILLEGAL_INSTRUCTION, STATUS_INTEGER_DIVIDE_BY_ZERO,
};

const TRAP_SIGNALS: [libc::c_int; 3] = [libc::SIGILL, libc::SIGTRAP, libc::SIGFPE];

struct PrevTrapActionCell(UnsafeCell<libc::sigaction>);

// SAFETY: Mutated strictly under `INSTALL_MUTEX` while `TRAP_INSTALLED == false` and
// `TRAP_IN_FLIGHT == 0`, and read-only inside `guest_trap_trampoline` while `TRAP_IN_FLIGHT > 0`.
unsafe impl Sync for PrevTrapActionCell {}

const fn zeroed_prev_cell() -> PrevTrapActionCell {
    // SAFETY: `libc::sigaction` is a plain C struct valid when zero-initialized prior to population.
    PrevTrapActionCell(UnsafeCell::new(unsafe {
        MaybeUninit::zeroed().assume_init()
    }))
}

static TRAP_INSTALLED: AtomicBool = AtomicBool::new(false);
static TRAP_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static TRAP_CALLBACK: AtomicUsize = AtomicUsize::new(0);
static TRAP_USER_DATA: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());

static PREV_VALID: [AtomicBool; 3] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];
static PREV_ACTIONS: [PrevTrapActionCell; 3] = [
    zeroed_prev_cell(),
    zeroed_prev_cell(),
    zeroed_prev_cell(),
];

static TRAPS_HANDLED: AtomicU64 = AtomicU64::new(0);
static TRAPS_CHAINED: AtomicU64 = AtomicU64::new(0);

/// Returns `(traps_handled, traps_chained)` telemetry counters for the guest trap dispatcher.
#[inline]
pub fn guest_trap_stats() -> (u64, u64) {
    (
        TRAPS_HANDLED.load(Ordering::Relaxed),
        TRAPS_CHAINED.load(Ordering::Relaxed),
    )
}

#[inline]
const fn trap_signal_slot(sig: libc::c_int) -> Option<usize> {
    match sig {
        libc::SIGILL => Some(0),
        libc::SIGTRAP => Some(1),
        libc::SIGFPE => Some(2),
        _ => None,
    }
}

#[inline]
const fn signal_to_ntstatus(sig: libc::c_int) -> u32 {
    match sig {
        libc::SIGSEGV => STATUS_ACCESS_VIOLATION,
        libc::SIGILL => STATUS_ILLEGAL_INSTRUCTION,
        libc::SIGTRAP => STATUS_BREAKPOINT,
        libc::SIGFPE => STATUS_INTEGER_DIVIDE_BY_ZERO,
        _ => STATUS_ACCESS_VIOLATION,
    }
}

struct TrapInFlightGuard {
    active: bool,
}

impl TrapInFlightGuard {
    #[inline]
    fn enter() -> Self {
        TRAP_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        Self { active: true }
    }

    #[inline]
    fn leave_now(&mut self) {
        if self.active {
            self.active = false;
            TRAP_IN_FLIGHT.fetch_sub(1, Ordering::Release);
        }
    }
}

impl Drop for TrapInFlightGuard {
    #[inline]
    fn drop(&mut self) {
        self.leave_now();
    }
}

/// Populates a [`GuestTrapContext`] from Linux x86-64 `siginfo_t` + `ucontext_t`, invokes the
/// registered [`GuestTrapCallback`], and writes modified registers back to `ucontext_t` on
/// [`GuestTrapAction::Continue`].
///
/// # Safety
/// - `info` and `uctx` must be valid kernel-supplied signal context pointers (or null).
/// - Caller must hold an active in-flight guard (`IN_FLIGHT` or `TRAP_IN_FLIGHT > 0`).
#[inline]
unsafe fn dispatch_trap_core(
    sig: libc::c_int,
    info: *const libc::siginfo_t,
    uctx: *mut c_void,
) -> bool {
    let cb_addr = TRAP_CALLBACK.load(Ordering::SeqCst);
    if cb_addr == 0 || uctx.is_null() {
        return false;
    }

    // SAFETY: Kernel guarantees `uctx` points to a valid mutable `libc::ucontext_t`.
    let uc = unsafe { &mut *(uctx as *mut libc::ucontext_t) };
    let gregs = &mut uc.uc_mcontext.gregs;

    let fault_addr = if info.is_null() {
        0
    } else {
        // SAFETY: `info` is non-null kernel-populated `siginfo_t`.
        unsafe { (*info).si_addr() as usize as u64 }
    };
    let access_write = if sig == libc::SIGSEGV {
        // SAFETY: `info` and `uctx` are valid signal context pointers.
        unsafe { is_write_fault(info, uctx) }
    } else {
        false
    };
    let fault_rip = gregs[libc::REG_RIP as usize] as u64;

    let mut ctx = GuestTrapContext {
        exception_code: signal_to_ntstatus(sig),
        signal_number: sig,
        fault_rip,
        fault_addr,
        access_write,
        rax: gregs[libc::REG_RAX as usize] as u64,
        rbx: gregs[libc::REG_RBX as usize] as u64,
        rcx: gregs[libc::REG_RCX as usize] as u64,
        rdx: gregs[libc::REG_RDX as usize] as u64,
        rsi: gregs[libc::REG_RSI as usize] as u64,
        rdi: gregs[libc::REG_RDI as usize] as u64,
        rbp: gregs[libc::REG_RBP as usize] as u64,
        rsp: gregs[libc::REG_RSP as usize] as u64,
        r8: gregs[libc::REG_R8 as usize] as u64,
        r9: gregs[libc::REG_R9 as usize] as u64,
        r10: gregs[libc::REG_R10 as usize] as u64,
        r11: gregs[libc::REG_R11 as usize] as u64,
        r12: gregs[libc::REG_R12 as usize] as u64,
        r13: gregs[libc::REG_R13 as usize] as u64,
        r14: gregs[libc::REG_R14 as usize] as u64,
        r15: gregs[libc::REG_R15 as usize] as u64,
        rip: fault_rip,
        eflags: gregs[libc::REG_EFL as usize] as u64,
    };

    let user_data = TRAP_USER_DATA.load(Ordering::Acquire);
    // SAFETY: `cb_addr` was stored from a valid `GuestTrapCallback` by `register_guest_trap_handler`.
    let cb: GuestTrapCallback = unsafe { core::mem::transmute(cb_addr) };
    // SAFETY: `cb` obeys the async-signal-safe `GuestTrapCallback` contract and `user_data` stays
    // valid while the caller's in-flight guard is active.
    let action = unsafe { cb(&mut ctx, user_data) };
    if action == GuestTrapAction::Continue {
        gregs[libc::REG_RAX as usize] = ctx.rax as libc::greg_t;
        gregs[libc::REG_RBX as usize] = ctx.rbx as libc::greg_t;
        gregs[libc::REG_RCX as usize] = ctx.rcx as libc::greg_t;
        gregs[libc::REG_RDX as usize] = ctx.rdx as libc::greg_t;
        gregs[libc::REG_RSI as usize] = ctx.rsi as libc::greg_t;
        gregs[libc::REG_RDI as usize] = ctx.rdi as libc::greg_t;
        gregs[libc::REG_RBP as usize] = ctx.rbp as libc::greg_t;
        gregs[libc::REG_RSP as usize] = ctx.rsp as libc::greg_t;
        gregs[libc::REG_R8 as usize] = ctx.r8 as libc::greg_t;
        gregs[libc::REG_R9 as usize] = ctx.r9 as libc::greg_t;
        gregs[libc::REG_R10 as usize] = ctx.r10 as libc::greg_t;
        gregs[libc::REG_R11 as usize] = ctx.r11 as libc::greg_t;
        gregs[libc::REG_R12 as usize] = ctx.r12 as libc::greg_t;
        gregs[libc::REG_R13 as usize] = ctx.r13 as libc::greg_t;
        gregs[libc::REG_R14 as usize] = ctx.r14 as libc::greg_t;
        gregs[libc::REG_R15 as usize] = ctx.r15 as libc::greg_t;
        gregs[libc::REG_RIP as usize] = ctx.rip as libc::greg_t;
        gregs[libc::REG_EFL as usize] = ctx.eflags as libc::greg_t;
        TRAPS_HANDLED.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    }
}

/// Entry point invoked from `linux_sigsegv::sigsegv_trampoline` strictly AFTER `AddressSpace`
/// write-watch declines a hardware `SIGSEGV`.
///
/// # Safety
/// Must be called inside `sigsegv_trampoline` while `IN_FLIGHT > 0` with valid signal pointers.
#[inline]
pub(crate) unsafe fn try_dispatch_sigsegv_trap(
    sig: libc::c_int,
    info: *const libc::siginfo_t,
    uctx: *mut c_void,
) -> bool {
    // SAFETY: Caller holds `IN_FLIGHT > 0` and passes kernel-supplied `info`/`uctx`.
    unsafe { dispatch_trap_core(sig, info, uctx) }
}

/// Async-signal-safe trampoline for `SIGILL`, `SIGTRAP`, and `SIGFPE`.
unsafe extern "C" fn guest_trap_trampoline(
    sig: libc::c_int,
    info: *mut libc::siginfo_t,
    uctx: *mut c_void,
) {
    let mut errno_guard = ErrnoSaveGuard::save();
    let mut in_flight = TrapInFlightGuard::enter();

    let si_code = if info.is_null() {
        0
    } else {
        // SAFETY: Kernel passes a valid `siginfo_t` pointer to `SA_SIGINFO` handlers.
        unsafe { (*info).si_code }
    };

    if si_code > 0 {
        // SAFETY: `in_flight` holds `TRAP_IN_FLIGHT > 0`; `info` and `uctx` are kernel-provided.
        if unsafe { dispatch_trap_core(sig, info, uctx) } {
            in_flight.leave_now();
            errno_guard.restore_now();
            return;
        }
    }

    TRAPS_CHAINED.fetch_add(1, Ordering::Relaxed);
    let slot = trap_signal_slot(sig);
    let prev_opt = slot.and_then(|idx| {
        if PREV_VALID[idx].load(Ordering::SeqCst) {
            // SAFETY: `PREV_ACTIONS[idx]` is immutable while `TRAP_IN_FLIGHT > 0`.
            Some((idx, unsafe { *PREV_ACTIONS[idx].0.get() }))
        } else {
            None
        }
    });

    if let Some((idx, prev)) = prev_opt {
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
                // SAFETY: `restore_signal_default` is async-signal-safe.
                unsafe {
                    restore_signal_default(sig);
                }
                PREV_VALID[idx].store(false, Ordering::SeqCst);
            }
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

    // No callable previous handler: restore clean `SIG_DFL` and re-raise for non-hardware signals
    // or hardware traps (`SIGTRAP` / `int3`) whose `RIP` already advanced past the trap opcode.
    // SAFETY: `restore_signal_default` uses a zeroed `sigaction` with `SIG_DFL`.
    unsafe {
        restore_signal_default(sig);
    }
    in_flight.leave_now();
    errno_guard.restore_now();

    if si_code <= 0 || sig == libc::SIGTRAP {
        // SAFETY: `raise(sig)` is POSIX async-signal-safe.
        unsafe {
            let _ = libc::raise(sig);
        }
    }
}

/// RAII handle owning the process-wide Linux x86-64 guest trap dispatcher (`SIGSEGV`, `SIGILL`,
/// `SIGTRAP`, `SIGFPE`).
///
/// Dropping this guard restores previous signal dispositions, drains all in-flight signal
/// handlers, and guarantees `user_data` is never dereferenced after drop.
pub struct GuestTrapGuard {
    active: bool,
}

// SAFETY: `GuestTrapGuard` coordinates install/uninstall strictly under `INSTALL_MUTEX`.
unsafe impl Send for GuestTrapGuard {}

/// Registers an async-signal-safe process-wide guest trap handler for `SIGSEGV` (post-write-watch),
/// `SIGILL`, `SIGTRAP`, and `SIGFPE` on Linux x86-64.
///
/// # Safety
/// - `callback` must be strictly async-signal-safe (zero heap allocation, zero non-leaf locks,
///   zero panics/unwinding).
/// - `user_data` must remain valid for dereference by `callback` until the returned
///   [`GuestTrapGuard`] is dropped.
pub unsafe fn register_guest_trap_handler(
    callback: GuestTrapCallback,
    user_data: *mut c_void,
) -> Result<GuestTrapGuard, PalError> {
    let _lock = INSTALL_MUTEX.lock();
    if TRAP_INSTALLED.load(Ordering::Acquire) {
        return Err(PalError::AlreadyActive {
            what: "GuestTrapGuard",
        });
    }
    while TRAP_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        core::hint::spin_loop();
    }

    TRAP_USER_DATA.store(user_data, Ordering::Release);
    TRAP_CALLBACK.store(callback as usize, Ordering::Release);

    if let Err(err) = acquire_sigsegv_trampoline_locked() {
        TRAP_CALLBACK.store(0, Ordering::SeqCst);
        TRAP_USER_DATA.store(ptr::null_mut(), Ordering::SeqCst);
        return Err(err);
    }

    // SAFETY: `libc::sigaction` is a plain C struct safe to zero-initialize.
    let mut action: libc::sigaction = unsafe { MaybeUninit::zeroed().assume_init() };
    action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
    action.sa_sigaction = guest_trap_trampoline as *const () as usize;
    // SAFETY: Initializes an empty signal mask for `action.sa_mask`.
    unsafe {
        libc::sigemptyset(&mut action.sa_mask);
    }

    for (idx, &sig) in TRAP_SIGNALS.iter().enumerate() {
        // SAFETY: `libc::sigaction` is a plain C struct safe to zero-initialize.
        let mut prev: libc::sigaction = unsafe { MaybeUninit::zeroed().assume_init() };
        // SAFETY: Querying current signal disposition into `prev`.
        let qrc = unsafe { libc::sigaction(sig, ptr::null(), &mut prev) };
        if qrc != 0 {
            let err = std::io::Error::last_os_error();
            teardown_trap_signals_locked(idx);
            return Err(PalError::from_io("sigaction(query trap signal)", err));
        }
        // SAFETY: Holding `INSTALL_MUTEX`, `TRAP_INSTALLED == false`, and `TRAP_IN_FLIGHT == 0`.
        unsafe {
            *PREV_ACTIONS[idx].0.get() = prev;
        }
        PREV_VALID[idx].store(true, Ordering::Release);

        // SAFETY: Installing `guest_trap_trampoline` with `SA_SIGINFO | SA_ONSTACK`.
        let irc = unsafe { libc::sigaction(sig, &action, ptr::null_mut()) };
        if irc != 0 {
            let err = std::io::Error::last_os_error();
            PREV_VALID[idx].store(false, Ordering::SeqCst);
            teardown_trap_signals_locked(idx);
            return Err(PalError::from_io("sigaction(install trap signal)", err));
        }
    }

    TRAP_INSTALLED.store(true, Ordering::Release);
    Ok(GuestTrapGuard { active: true })
}

/// Ordered teardown for `TRAP_SIGNALS[0..count]` + shared `SIGSEGV` trampoline:
/// 1. Restore previous `sigaction`s FIRST while keeping `PREV_VALID[0..count] == true` so any
///    in-flight handler still chains to the saved action instead of overwriting it with `SIG_DFL`.
/// 2. Clear `TRAP_CALLBACK` and `TRAP_USER_DATA` (`SeqCst`).
/// 3. Release `SIGSEGV` trampoline ref and drain `IN_FLIGHT == 0`.
/// 4. Drain `TRAP_IN_FLIGHT == 0`.
/// 5. Clear `PREV_VALID[0..count] = false` only after all in-flight handlers have exited.
fn teardown_trap_signals_locked(count: usize) {
    for idx in 0..count {
        if PREV_VALID[idx].load(Ordering::Acquire) {
            // SAFETY: `PREV_ACTIONS[idx]` was populated prior to installing `guest_trap_trampoline`.
            let prev = unsafe { *PREV_ACTIONS[idx].0.get() };
            // SAFETY: Restoring previous signal action for `TRAP_SIGNALS[idx]` before draining.
            unsafe {
                let _ = libc::sigaction(TRAP_SIGNALS[idx], &prev, ptr::null_mut());
            }
        }
    }
    TRAP_CALLBACK.store(0, Ordering::SeqCst);
    TRAP_USER_DATA.store(ptr::null_mut(), Ordering::SeqCst);
    release_sigsegv_trampoline_locked();
    while TRAP_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        core::hint::spin_loop();
    }
    for prev_valid in PREV_VALID.iter().take(count) {
        prev_valid.store(false, Ordering::SeqCst);
    }
}

impl Drop for GuestTrapGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let _lock = INSTALL_MUTEX.lock();
        if TRAP_INSTALLED.swap(false, Ordering::AcqRel) {
            teardown_trap_signals_locked(TRAP_SIGNALS.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::arch::asm;
    use std::sync::atomic::AtomicU32;

    struct TrapTestState {
        last_code: AtomicU32,
        hits: AtomicUsize,
        guarded_page: AtomicUsize,
    }

    unsafe extern "C" fn test_trap_handler(
        ctx: &mut GuestTrapContext,
        user_data: *mut c_void,
    ) -> GuestTrapAction {
        if user_data.is_null() {
            return GuestTrapAction::Unhandled;
        }
        // SAFETY: `user_data` points to `TrapTestState` pinned for the guard's lifetime.
        let state = unsafe { &*(user_data as *const TrapTestState) };
        state.last_code.store(ctx.exception_code, Ordering::Release);
        state.hits.fetch_add(1, Ordering::AcqRel);

        match ctx.exception_code {
            STATUS_BREAKPOINT => {
                // `int3` already advanced RIP past `0xCC`; update `rax` to prove reg writeback.
                ctx.rax = 0x1337_CAFE;
                GuestTrapAction::Continue
            }
            STATUS_ILLEGAL_INSTRUCTION => {
                // Skip 2-byte `ud2` (`0x0F 0x0B`) and set sentinel value in `rax`.
                ctx.rip = ctx.rip.wrapping_add(2);
                ctx.rax = 0x4242_BEEF;
                GuestTrapAction::Continue
            }
            STATUS_INTEGER_DIVIDE_BY_ZERO => {
                // Replace zero divisor in `rcx` with `2` and retry `idiv rcx`.
                ctx.rcx = 2;
                GuestTrapAction::Continue
            }
            STATUS_ACCESS_VIOLATION => {
                let page = state.guarded_page.load(Ordering::Acquire);
                if page != 0
                    && ctx.access_write
                    && ctx.fault_addr >= page as u64
                    && ctx.fault_addr < (page + 4096) as u64
                {
                    // SAFETY: `page` is our test's private 4 KiB anonymous mapping.
                    unsafe {
                        let _ = libc::mprotect(
                            page as *mut c_void,
                            4096,
                            libc::PROT_READ | libc::PROT_WRITE,
                        );
                    }
                    return GuestTrapAction::Continue;
                }
                GuestTrapAction::Unhandled
            }
            _ => GuestTrapAction::Unhandled,
        }
    }

    #[test]
    fn linux_x64_guest_trap_intercepts_sigtrap_sigill_sigfpe_and_sigsegv_and_resumes() {
        let state = TrapTestState {
            last_code: AtomicU32::new(0),
            hits: AtomicUsize::new(0),
            guarded_page: AtomicUsize::new(0),
        };

        // SAFETY: `test_trap_handler` is strictly async-signal-safe and `state` outlives `guard`.
        let guard = unsafe {
            register_guest_trap_handler(
                test_trap_handler,
                (&state as *const TrapTestState).cast_mut().cast::<c_void>(),
            )
            .expect("register_guest_trap_handler must succeed")
        };

        // Reject duplicate registration while active.
        // SAFETY: Fails immediately with `AlreadyActive` before installing anything.
        let dup_res = unsafe { register_guest_trap_handler(test_trap_handler, ptr::null_mut()) };
        assert!(matches!(dup_res, Err(PalError::AlreadyActive { .. })));

        // 1. Deliberate `SIGTRAP` (`int3`): handler intercepts `STATUS_BREAKPOINT` & writes `rax`.
        let trap_rax: u64;
        // SAFETY: `int3` triggers `SIGTRAP`, intercepted by `test_trap_handler` which sets `rax`
        // and returns `GuestTrapAction::Continue`.
        unsafe {
            asm!(
                "xor rax, rax",
                "int3",
                out("rax") trap_rax,
                options(nostack),
            );
        }
        assert_eq!(trap_rax, 0x1337_CAFE);
        assert_eq!(state.last_code.load(Ordering::Acquire), STATUS_BREAKPOINT);

        // 2. Deliberate `SIGILL` (`ud2`): handler intercepts `STATUS_ILLEGAL_INSTRUCTION`, skips 2 bytes.
        let ill_rax: u64;
        // SAFETY: `ud2` triggers `SIGILL`; `test_trap_handler` advances RIP by 2 bytes & sets `rax`.
        unsafe {
            asm!(
                "xor rax, rax",
                "ud2",
                out("rax") ill_rax,
                options(nostack),
            );
        }
        assert_eq!(ill_rax, 0x4242_BEEF);
        assert_eq!(
            state.last_code.load(Ordering::Acquire),
            STATUS_ILLEGAL_INSTRUCTION
        );

        // 3. Deliberate `SIGFPE` (`idiv rcx` with `rcx == 0`): handler patches `rcx = 2` and retries!
        let div_quot: u64;
        // SAFETY: `idiv rcx` with `rcx = 0` triggers `SIGFPE`; `test_trap_handler` patches `rcx = 2`.
        unsafe {
            asm!(
                "mov rax, 84",
                "xor rdx, rdx",
                "xor rcx, rcx",
                "idiv rcx",
                out("rax") div_quot,
                out("rdx") _,
                out("rcx") _,
                options(nostack),
            );
        }
        assert_eq!(div_quot, 42);
        assert_eq!(
            state.last_code.load(Ordering::Acquire),
            STATUS_INTEGER_DIVIDE_BY_ZERO
        );

        // 4. Deliberate `SIGSEGV` write to `PROT_NONE` page: handler intercepts `STATUS_ACCESS_VIOLATION`
        //    with `access_write == true`, calls `mprotect(RW)`, and resumes cleanly!
        // SAFETY: Private 4 KiB `PROT_NONE` mapping owned solely by this test.
        let page = unsafe {
            libc::mmap(
                ptr::null_mut(),
                4096,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(page, libc::MAP_FAILED);
        state.guarded_page.store(page as usize, Ordering::Release);

        // SAFETY: Writing to `PROT_NONE` page raises `SIGSEGV`; `test_trap_handler` unprotects it.
        unsafe {
            ptr::write_volatile(page as *mut u64, 0xDEAD_C0DE_55AA_1234);
        }
        // SAFETY: Page was marked RW by `test_trap_handler` and holds our written sentinel.
        let read_back = unsafe { ptr::read_volatile(page as *const u64) };
        assert_eq!(read_back, 0xDEAD_C0DE_55AA_1234);
        assert_eq!(
            state.last_code.load(Ordering::Acquire),
            STATUS_ACCESS_VIOLATION
        );
        assert_eq!(state.hits.load(Ordering::Acquire), 4);
        assert!(guest_trap_stats().0 >= 4);

        // Clean teardown of first guard.
        state.guarded_page.store(0, Ordering::Release);
        drop(guard);

        // 5. Verify `SigsegvGuard` + `GuestTrapGuard` compose cleanly in both directions:
        //    write-watch declines -> guest trap handles `SIGSEGV`; dropping `SigsegvGuard` first
        //    keeps `GuestTrapGuard` active!
        unsafe extern "C" fn decline_write_watch(
            _va: u64,
            _is_write: bool,
            _ctx: *mut c_void,
        ) -> crate::watch::WriteFaultAction {
            crate::watch::WriteFaultAction::ContinueSearch
        }

        // SAFETY: `page` is our private 4 KiB mapping; re-protect it `PROT_NONE`.
        unsafe {
            assert_eq!(libc::mprotect(page, 4096, libc::PROT_NONE), 0);
        }
        state.guarded_page.store(page as usize, Ordering::Release);
        // SAFETY: `decline_write_watch` is async-signal-safe and takes no context.
        let ww_guard = unsafe {
            crate::watch::SigsegvGuard::install(decline_write_watch, ptr::null_mut())
                .expect("SigsegvGuard::install must succeed")
        };
        // SAFETY: `test_trap_handler` is async-signal-safe and `state` outlives `trap_guard2`.
        let trap_guard2 = unsafe {
            register_guest_trap_handler(
                test_trap_handler,
                (&state as *const TrapTestState).cast_mut().cast::<c_void>(),
            )
            .expect("register_guest_trap_handler alongside SigsegvGuard must succeed")
        };
        // Drop write-watch FIRST while `trap_guard2` stays active!
        drop(ww_guard);

        // SAFETY: Writing to `PROT_NONE` page must still be intercepted by `trap_guard2`.
        unsafe {
            ptr::write_volatile(page as *mut u64, 0xCAFE_BABE_1111_2222);
        }
        // SAFETY: Page was marked RW by `test_trap_handler`.
        let read_back2 = unsafe { ptr::read_volatile(page as *const u64) };
        assert_eq!(read_back2, 0xCAFE_BABE_1111_2222);
        assert_eq!(state.hits.load(Ordering::Acquire), 5);

        state.guarded_page.store(0, Ordering::Release);
        drop(trap_guard2);

        // 6. Reverse ref-count composition: install `GuestTrapGuard` FIRST, then `SigsegvGuard`
        //    SECOND, drop `GuestTrapGuard` FIRST, and verify `SigsegvGuard` STILL intercepts
        //    write faults and restores cleanly on drop!
        struct WatchCtx {
            page: usize,
            hits: AtomicUsize,
        }
        unsafe extern "C" fn recover_write_watch(
            va: u64,
            is_write: bool,
            ctx: *mut c_void,
        ) -> crate::watch::WriteFaultAction {
            if !is_write || ctx.is_null() {
                return crate::watch::WriteFaultAction::ContinueSearch;
            }
            // SAFETY: `ctx` points to pinned `WatchCtx` outliving `ww_guard2`.
            let wctx = unsafe { &*(ctx as *const WatchCtx) };
            if va >= wctx.page as u64 && va < (wctx.page + 4096) as u64 {
                wctx.hits.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `wctx.page` is our private 4 KiB test mapping.
                unsafe {
                    let _ = libc::mprotect(
                        wctx.page as *mut c_void,
                        4096,
                        libc::PROT_READ | libc::PROT_WRITE,
                    );
                }
                return crate::watch::WriteFaultAction::ContinueExecution;
            }
            crate::watch::WriteFaultAction::ContinueSearch
        }

        // SAFETY: `page` is our private 4 KiB mapping; mark read-only (`SEGV_ACCERR` on write).
        unsafe {
            assert_eq!(libc::mprotect(page, 4096, libc::PROT_READ), 0);
        }
        let watch_ctx = WatchCtx {
            page: page as usize,
            hits: AtomicUsize::new(0),
        };
        // SAFETY: `test_trap_handler` is async-signal-safe and `state` outlives `trap_guard3`.
        let trap_guard3 = unsafe {
            register_guest_trap_handler(
                test_trap_handler,
                (&state as *const TrapTestState).cast_mut().cast::<c_void>(),
            )
            .expect("register_guest_trap_handler (reverse order) must succeed")
        };
        // SAFETY: `recover_write_watch` is async-signal-safe and `watch_ctx` outlives `ww_guard2`.
        let ww_guard2 = unsafe {
            crate::watch::SigsegvGuard::install(
                recover_write_watch,
                (&watch_ctx as *const WatchCtx).cast_mut().cast::<c_void>(),
            )
            .expect("SigsegvGuard::install alongside GuestTrapGuard must succeed")
        };
        // Drop `GuestTrapGuard` FIRST while `SigsegvGuard` stays active!
        drop(trap_guard3);

        // SAFETY: Writing to read-only `page` raises `SEGV_ACCERR`; `ww_guard2` must recover it.
        unsafe {
            ptr::write_volatile(page as *mut u64, 0x0123_4567_89AB_CDEF);
        }
        // SAFETY: Page was marked RW by `recover_write_watch`.
        let read_back3 = unsafe { ptr::read_volatile(page as *const u64) };
        assert_eq!(read_back3, 0x0123_4567_89AB_CDEF);
        assert_eq!(watch_ctx.hits.load(Ordering::Acquire), 1);
        drop(ww_guard2);

        // SAFETY: Unmaps the private 4 KiB page allocated above.
        unsafe {
            let _ = libc::munmap(page, 4096);
        }
    }
}

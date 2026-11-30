//! Portable Win64 exception code constants and async-signal-safe guest trap context types
//! for POSIX signal -> SEH trap dispatching on Linux x86-64.

use std::ffi::c_void;

/// Win32/NT `STATUS_ACCESS_VIOLATION` (`SIGSEGV` not handled by write-watch).
pub const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;
/// Win32/NT `STATUS_ILLEGAL_INSTRUCTION` (`SIGILL`).
pub const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
/// Win32/NT `STATUS_BREAKPOINT` (`SIGTRAP` / `int3`).
pub const STATUS_BREAKPOINT: u32 = 0x8000_0003;
/// Win32/NT `STATUS_INTEGER_DIVIDE_BY_ZERO` (`SIGFPE`).
pub const STATUS_INTEGER_DIVIDE_BY_ZERO: u32 = 0xC000_0094;

/// Disposition returned by a registered [`GuestTrapCallback`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuestTrapAction {
    /// Trap was handled (optional register/RIP/RSP updates written back to `ucontext_t`);
    /// resume guest execution directly.
    Continue = 0,
    /// Trap was not handled; chain cleanly to the previous OS signal handler / default action.
    Unhandled = 1,
}

/// Mutable x86-64 Win64 architectural trap context populated from POSIX `siginfo_t` and
/// `ucontext_t.uc_mcontext.gregs`.
///
/// When a [`GuestTrapCallback`] returns [`GuestTrapAction::Continue`], all mutable GPRs
/// (`rax..r15`), `rsp`, `rip`, and `eflags` are written back into `ucontext_t` before returning
/// from the signal trampoline.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestTrapContext {
    /// Translated Win64 NTSTATUS exception code (`STATUS_ACCESS_VIOLATION`, etc.).
    pub exception_code: u32,
    /// Originating POSIX signal number (`SIGSEGV`, `SIGILL`, `SIGTRAP`, `SIGFPE`).
    pub signal_number: i32,
    /// Original instruction pointer (`RIP`) at the moment the trap/fault was raised.
    ///
    /// On Linux x86-64:
    /// - `SIGSEGV`, `SIGILL`, and `SIGFPE` are hardware **faults**, so `fault_rip` points at the
    ///   faulting instruction itself.
    /// - `SIGTRAP` (`int3`, `0xCC`) is a hardware **trap**, so the Linux kernel delivers the
    ///   **post-`0xCC` `RIP`** (already advanced by 1 byte past `0xCC`, unlike Windows
    ///   `KiBreakpointTrap` which decrements `RIP` by 1 before invoking SEH). SEH dispatchers
    ///   translating `STATUS_BREAKPOINT` should account for this offset if they expect `RIP` at
    ///   the `0xCC` opcode.
    pub fault_rip: u64,
    /// Faulting memory address (`siginfo_t.si_addr`, or `0` when unavailable).
    pub fault_addr: u64,
    /// `true` if a `SIGSEGV` fault was caused by a memory write (`PF_WRITE`).
    pub access_write: bool,
    /// Mutable x86-64 `RAX`.
    pub rax: u64,
    /// Mutable x86-64 `RBX`.
    pub rbx: u64,
    /// Mutable x86-64 `RCX`.
    pub rcx: u64,
    /// Mutable x86-64 `RDX`.
    pub rdx: u64,
    /// Mutable x86-64 `RSI`.
    pub rsi: u64,
    /// Mutable x86-64 `RDI`.
    pub rdi: u64,
    /// Mutable x86-64 `RBP`.
    pub rbp: u64,
    /// Mutable x86-64 `RSP`.
    pub rsp: u64,
    /// Mutable x86-64 `R8`.
    pub r8: u64,
    /// Mutable x86-64 `R9`.
    pub r9: u64,
    /// Mutable x86-64 `R10`.
    pub r10: u64,
    /// Mutable x86-64 `R11`.
    pub r11: u64,
    /// Mutable x86-64 `R12`.
    pub r12: u64,
    /// Mutable x86-64 `R13`.
    pub r13: u64,
    /// Mutable x86-64 `R14`.
    pub r14: u64,
    /// Mutable x86-64 `R15`.
    pub r15: u64,
    /// Mutable x86-64 `RIP` written back to `ucontext_t` on [`GuestTrapAction::Continue`].
    ///
    /// Initialized to `fault_rip` (post-`0xCC` for Linux `SIGTRAP` `int3`; faulting instruction
    /// address for `SIGSEGV`/`SIGILL`/`SIGFPE`).
    pub rip: u64,
    /// Mutable x86-64 `RFLAGS` / `EFLAGS` written back on [`GuestTrapAction::Continue`].
    pub eflags: u64,
}

/// Async-signal-safe guest trap callback invoked from Linux `SIGSEGV` / `SIGILL` / `SIGTRAP` /
/// `SIGFPE` trampolines.
///
/// # Safety Contract
/// Implementations MUST perform zero heap allocations, acquire zero non-leaf locks
/// (no `parking_lot` / `std::sync::Mutex`), and NEVER panic or unwind across the signal frame.
pub type GuestTrapCallback =
    unsafe extern "C" fn(ctx: &mut GuestTrapContext, user_data: *mut c_void) -> GuestTrapAction;

//! Async-signal-safe bridge connecting `vk-os-pal`'s Linux x86-64 POSIX trap dispatcher
//! (`SIGSEGV` post-write-watch, `SIGILL`, `SIGTRAP`, `SIGFPE`) to `vk-linux-hle`'s Win64 VEH/SEH
//! runtime (`seh_unwind`) and lock-free unhandled-trap diagnostics.
//!
//! Strict async-signal-safety invariants inside the trap callback:
//! - **Zero** heap allocations (`Vec`, `String`, `Box`, `format!`).
//! - **Zero** non-leaf locks (`parking_lot::Mutex`, `std::sync::Mutex`); all host metadata (VEH
//!   handlers, loaded PE modules, `.pdata` tables) is read from internal bounded-retry
//!   seqlock mirrors.
//! - **Zero** Rust panics/unwinds across the signal frame.
//! - Compact stack footprint (~4 KiB) so it executes safely on a 64 KiB `sigaltstack`.

use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use vk_linux_loader::RuntimeFunction;
use vk_os_pal::{
    GuestTrapAction, GuestTrapContext, STATUS_ACCESS_VIOLATION, STATUS_BREAKPOINT,
    STATUS_ILLEGAL_INSTRUCTION, STATUS_INTEGER_DIVIDE_BY_ZERO,
};

use crate::api_trace::{StackBuf, dump_recent_hle_calls_signal_safe, write_stderr_raw};
use crate::host_state::HleHostState;
use crate::seh_abi::{
    CONTEXT_AMD64_FULL, Context, DISPOSITION_CONTINUE_EXECUTION, DispatcherContext,
    EXCEPTION_CONTINUE_EXECUTION, ExceptionPointers, ExceptionRecord, UNW_FLAG_EHANDLER,
};
use crate::seh_unwind::apply_unwind_info_with_len;
pub(crate) use crate::trap_state::TrapState;
pub use crate::trap_state::TrapBridgeStats;
use crate::trap_state::MAX_SIGNAL_VEH;

const MAX_TRAP_SEH_FRAMES: usize = 64;
const MAX_DIAG_BACKTRACE_FRAMES: usize = 12;
const MAX_DIAG_HLE_CALLS: usize = 32;

// ---- Optional TLS redirect so `RtlUnwindEx` called inside a hardware-trap SEH handler ----
// can resume execution at the unwound `__except` target via signal return (`ucontext_t`).

thread_local! {
    static ACTIVE_TRAP_UNWIND_SLOT: Cell<*mut TrapUnwindCapture> = const { Cell::new(ptr::null_mut()) };
}

struct TrapUnwindCapture {
    trap_state: *const TrapState,
    captured: bool,
    target_ctx: Context,
}

struct TrapUnwindGuard {
    prev: *mut TrapUnwindCapture,
}

impl TrapUnwindGuard {
    fn install(slot: *mut TrapUnwindCapture) -> Self {
        let prev = ACTIVE_TRAP_UNWIND_SLOT
            .try_with(|c| c.replace(slot))
            .unwrap_or(ptr::null_mut());
        Self { prev }
    }
}

impl Drop for TrapUnwindGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        let _ = ACTIVE_TRAP_UNWIND_SLOT.try_with(|c| c.set(prev));
    }
}

/// Returns the active [`TrapState`] pointer when executing inside a hardware-trap SEH handler so
/// [`crate::seh_unwind::RtlUnwindEx`] can unwind strictly lock-free without acquiring mutexes.
pub(crate) fn active_trap_state() -> Option<*const TrapState> {
    ACTIVE_TRAP_UNWIND_SLOT
        .try_with(|cell| {
            let slot = cell.get();
            if slot.is_null() {
                None
            } else {
                // SAFETY: `slot` points to a live stack-pinned `TrapUnwindCapture` on this thread.
                let ts = unsafe { (*slot).trap_state };
                (!ts.is_null()).then_some(ts)
            }
        })
        .ok()
        .flatten()
}

/// Performs one lock-free `.pdata` lookup + `UNW_FLAG_UHANDLER` virtual unwind step inside a
/// hardware-trap signal handler (`RtlUnwindEx`).
///
/// # Safety
/// `trap_state` must point to a live [`TrapState`]; `next_ctx` must hold a valid guest context.
pub(crate) unsafe fn unwind_step_signal_safe(
    trap_state: *const TrapState,
    control_pc: u64,
    next_ctx: &mut Context,
) -> Option<(
    u64,
    *const vk_linux_loader::RuntimeFunction,
    *const c_void,
    *mut c_void,
    u64,
)> {
    // SAFETY: Caller guarantees `trap_state` is live for the enclosing trap handler frame.
    let state = unsafe { &*trap_state };
    let (image_base, mapped_len, rf_ptr, rf) = state.lookup_pdata_signal_safe(control_pc)?;
    // SAFETY: `rf` belongs to an arena-pinned `.pdata` entry inside a live mapped module.
    let (est_frame, lang, h_data) = unsafe {
        apply_unwind_info_with_len(
            u32::from(crate::seh_unwind::UNW_FLAG_UHANDLER),
            image_base,
            mapped_len,
            control_pc,
            rf,
            next_ctx,
            None,
        )
    };
    Some((image_base, rf_ptr, lang, h_data, est_frame))
}

/// Called by [`crate::seh_unwind::RtlUnwindEx`] after populating the target `Context`; when
/// executing inside a hardware-trap SEH language handler, records the unwound context so the
/// trap bridge writes it back into `ucontext_t` and resumes directly at `target_ip`.
pub(crate) fn notify_trap_unwind(ctx: &Context) {
    let _ = ACTIVE_TRAP_UNWIND_SLOT.try_with(|cell| {
        let ptr = cell.get();
        if !ptr.is_null() {
            // SAFETY: `ptr` points to a stack-pinned `TrapUnwindCapture` owned by the enclosing
            // `guest_trap_bridge_callback` frame on the current thread.
            unsafe {
                (*ptr).target_ctx = *ctx;
                (*ptr).captured = true;
            }
        }
    });
}

/// Converts a `GuestTrapContext` into Win64 `ExceptionRecord` + `Context`.
fn guest_trap_to_win64(trap: &GuestTrapContext, state: &TrapState) -> (ExceptionRecord, Context) {
    // Linux x86-64 delivers `SIGTRAP` (`int3` = `0xCC`) with `fault_rip` pointing 1 byte AFTER
    // the `0xCC` opcode, whereas Windows `KiBreakpointTrap` sets `ExceptionAddress` / `Rip` to
    // the `0xCC` instruction itself.
    let mut effective_rip = trap.fault_rip;
    if trap.exception_code == STATUS_BREAKPOINT && trap.fault_rip > 0 {
        let prev_byte_addr = trap.fault_rip.wrapping_sub(1);
        let safe_to_peek = crate::seh_abi::is_canonical_user_addr(prev_byte_addr, 1)
            && ((trap.fault_rip & 0xFFF) != 0
                || state.lookup_module_signal_safe(prev_byte_addr).is_some());
        if safe_to_peek {
            // SAFETY: CPU just executed the 1-byte trap instruction immediately preceding
            // `fault_rip` inside a readable executable page.
            let opcode = unsafe { ptr::read_volatile(prev_byte_addr as *const u8) };
            if opcode == 0xCC {
                effective_rip = prev_byte_addr;
            }
        }
    }

    let mut record = ExceptionRecord {
        exception_code: trap.exception_code,
        exception_flags: 0,
        exception_address: effective_rip as *mut c_void,
        ..ExceptionRecord::default()
    };
    if trap.exception_code == STATUS_ACCESS_VIOLATION {
        record.number_parameters = 2;
        record.exception_information[0] = usize::from(trap.access_write);
        record.exception_information[1] = trap.fault_addr as usize;
    }

    let mut ctx = Context {
        context_flags: CONTEXT_AMD64_FULL,
        eflags: trap.eflags as u32,
        rip: effective_rip,
        ..Context::default()
    };
    // Exact Windows/x64 unwind GPR index order:
    // 0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8..15=R8..R15.
    ctx.gprs = [
        trap.rax, trap.rcx, trap.rdx, trap.rbx, trap.rsp, trap.rbp, trap.rsi, trap.rdi, trap.r8,
        trap.r9, trap.r10, trap.r11, trap.r12, trap.r13, trap.r14, trap.r15,
    ];
    (record, ctx)
}

/// Copies a modified Win64 `Context` back into `GuestTrapContext` for `ucontext_t` writeback.
fn win64_to_guest_trap(ctx: &Context, trap: &mut GuestTrapContext) {
    trap.rax = ctx.gprs[0];
    trap.rcx = ctx.gprs[1];
    trap.rdx = ctx.gprs[2];
    trap.rbx = ctx.gprs[3];
    trap.rsp = ctx.gprs[4];
    trap.rbp = ctx.gprs[5];
    trap.rsi = ctx.gprs[6];
    trap.rdi = ctx.gprs[7];
    trap.r8 = ctx.gprs[8];
    trap.r9 = ctx.gprs[9];
    trap.r10 = ctx.gprs[10];
    trap.r11 = ctx.gprs[11];
    trap.r12 = ctx.gprs[12];
    trap.r13 = ctx.gprs[13];
    trap.r14 = ctx.gprs[14];
    trap.r15 = ctx.gprs[15];
    trap.rip = ctx.rip;
    trap.eflags = (trap.eflags & !0xFFFF_FFFF) | u64::from(ctx.eflags);
}

fn signal_name_bytes(sig: i32, exception_code: u32) -> &'static [u8] {
    #[cfg(target_os = "linux")]
    match sig {
        libc::SIGSEGV => return b"SIGSEGV",
        libc::SIGILL => return b"SIGILL",
        libc::SIGTRAP => return b"SIGTRAP",
        libc::SIGFPE => return b"SIGFPE",
        _ => {}
    }
    #[cfg(not(target_os = "linux"))]
    let _ = sig;
    match exception_code {
        STATUS_ACCESS_VIOLATION => b"SIGSEGV",
        STATUS_ILLEGAL_INSTRUCTION => b"SIGILL",
        STATUS_BREAKPOINT => b"SIGTRAP",
        STATUS_INTEGER_DIVIDE_BY_ZERO => b"SIGFPE",
        _ => b"SIGUNK",
    }
}

fn current_tid_signal_safe() -> u32 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `SYS_gettid` is async-signal-safe and requires no TLS or locks.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        if tid > 0 && tid <= i64::from(u32::MAX) {
            return tid as u32;
        }
    }
    0
}

fn push_addr_with_module<const N: usize>(buf: &mut StackBuf<N>, state: &TrapState, addr: u64) {
    buf.push_bytes(b"0x");
    buf.push_u64_hex_padded(addr);
    if let Some((name, nlen, rva)) = state.lookup_module_signal_safe(addr) {
        buf.push_bytes(b" (");
        buf.push_bytes(&name[..nlen]);
        buf.push_bytes(b"+0x");
        buf.push_u64_hex(rva);
        buf.push_bytes(b")");
    }
}

/// Emits a concise, strictly async-signal-safe unhandled-trap diagnostic block to stderr.
fn emit_unhandled_trap_diagnostic(
    trap: &GuestTrapContext,
    effective_rip: u64,
    initial_ctx: &Context,
    state: &TrapState,
) {
    let tid = current_tid_signal_safe();
    let mut b = StackBuf::<512>::new();
    b.push_bytes(b"\n[leonida-vk] UNHANDLED GUEST TRAP: sig=");
    b.push_bytes(signal_name_bytes(trap.signal_number, trap.exception_code));
    b.push_bytes(b"(");
    b.push_u64_dec(trap.signal_number.max(0) as u64);
    b.push_bytes(b") code=0x");
    b.push_u32_hex_padded(trap.exception_code);
    b.push_bytes(b" tid=");
    b.push_u64_dec(u64::from(tid));
    b.push_bytes(b"\n  rip=");
    push_addr_with_module(&mut b, state, effective_rip);
    if effective_rip != trap.fault_rip {
        b.push_bytes(b" raw_rip=0x");
        b.push_u64_hex_padded(trap.fault_rip);
    }
    b.push_bytes(b" fault_addr=0x");
    b.push_u64_hex_padded(trap.fault_addr);
    b.push_bytes(if trap.access_write {
        b" write=1\n"
    } else {
        b" write=0\n"
    });
    write_stderr_raw(b.as_bytes());

    let mut r = StackBuf::<512>::new();
    r.push_bytes(b"  regs: RSP=0x");
    r.push_u64_hex_padded(trap.rsp);
    r.push_bytes(b" RBP=0x");
    r.push_u64_hex_padded(trap.rbp);
    r.push_bytes(b" RAX=0x");
    r.push_u64_hex_padded(trap.rax);
    r.push_bytes(b" RCX=0x");
    r.push_u64_hex_padded(trap.rcx);
    r.push_bytes(b"\n        RDX=0x");
    r.push_u64_hex_padded(trap.rdx);
    r.push_bytes(b" RBX=0x");
    r.push_u64_hex_padded(trap.rbx);
    r.push_bytes(b" RSI=0x");
    r.push_u64_hex_padded(trap.rsi);
    r.push_bytes(b" RDI=0x");
    r.push_u64_hex_padded(trap.rdi);
    r.push_bytes(b"\n        R8 =0x");
    r.push_u64_hex_padded(trap.r8);
    r.push_bytes(b" R9 =0x");
    r.push_u64_hex_padded(trap.r9);
    r.push_bytes(b" R10=0x");
    r.push_u64_hex_padded(trap.r10);
    r.push_bytes(b" R11=0x");
    r.push_u64_hex_padded(trap.r11);
    r.push_bytes(b"\n        R12=0x");
    r.push_u64_hex_padded(trap.r12);
    r.push_bytes(b" R13=0x");
    r.push_u64_hex_padded(trap.r13);
    r.push_bytes(b" R14=0x");
    r.push_u64_hex_padded(trap.r14);
    r.push_bytes(b" R15=0x");
    r.push_u64_hex_padded(trap.r15);
    r.push_bytes(b" EFL=0x");
    r.push_u64_hex(trap.eflags);
    r.push_bytes(b"\n");
    write_stderr_raw(r.as_bytes());

    // Emit the lock-free HLE API trace ring BEFORE walking `.pdata` so a corrupted guest stack
    // never prevents recent HLE call diagnostics from reaching stderr.
    dump_recent_hle_calls_signal_safe(MAX_DIAG_HLE_CALLS);

    // Compact lock-free `.pdata` unwind backtrace (best-effort; stops cleanly on unknown frame).
    write_stderr_raw(b"  backtrace:\n");
    let mut bt_ctx = *initial_ctx;
    for frame_idx in 0..MAX_DIAG_BACKTRACE_FRAMES {
        let pc = bt_ctx.rip;
        let prev_rsp = bt_ctx.rsp();
        if pc == 0 {
            break;
        }
        let mut line = StackBuf::<160>::new();
        line.push_bytes(b"    #");
        line.push_u64_dec(frame_idx as u64);
        line.push_bytes(b" ");
        push_addr_with_module(&mut line, state, pc);
        line.push_bytes(b" rsp=0x");
        line.push_u64_hex_padded(prev_rsp);
        line.push_bytes(b"\n");
        write_stderr_raw(line.as_bytes());

        let Some((img_base, mapped_len, _rf_ptr, rf)) = state.lookup_pdata_signal_safe(pc) else {
            break;
        };
        // SAFETY: `rf` was looked up in arena-pinned `.pdata`; `bt_ctx.rsp()` is validated inside
        // `read_stack_u64`.
        let _ = unsafe {
            apply_unwind_info_with_len(0, img_base, mapped_len, pc, rf, &mut bt_ctx, None)
        };
        if bt_ctx.rip == pc && bt_ctx.rsp() == prev_rsp {
            break;
        }
    }
}

/// Core async-signal-safe trap dispatcher shared by the live POSIX callback and unit tests.
///
/// # Safety
/// `user_data` must point to a live [`TrapState`] owned by an active [`HleHostState`].
pub(crate) unsafe extern "C" fn guest_trap_bridge_callback(
    trap: &mut GuestTrapContext,
    user_data: *mut c_void,
) -> GuestTrapAction {
    if user_data.is_null() {
        return GuestTrapAction::Unhandled;
    }
    // SAFETY: `user_data` points to `HleHostState::trap_state`, guaranteed live while
    // `GuestTrapBridgeGuard` is installed (`GuestTrapGuard::drop` drains all in-flight handlers).
    let state = unsafe { &*(user_data as *const TrapState) };
    state.received.fetch_add(1, Ordering::Relaxed);

    let (mut record, mut win_ctx) = guest_trap_to_win64(trap, state);
    let effective_rip = win_ctx.rip;
    // Guard guest VEH/SEH handler invocations with a signal-safe `HOST_FRAME_DEPTH` counter so
    // `ExitThread` inside a handler defers instead of `longjmp`ing off `sigaltstack`.
    let _host_frame = crate::threads::enter_host_frame();

    // Phase 1: Vectored Exception Handlers (VEH) in exact Win64 registration order.
    let mut veh_addrs = [0usize; MAX_SIGNAL_VEH];
    let veh_count = state.snapshot_veh_signal_safe(&mut veh_addrs);
    let mut exc_ptrs = ExceptionPointers {
        exception_record: &mut record,
        context_record: &mut win_ctx,
    };
    for &handler_addr in veh_addrs.iter().take(veh_count) {
        if handler_addr == 0 {
            continue;
        }
        // SAFETY: Guest registered `PVECTORED_EXCEPTION_HANDLER` (`extern "win64"`).
        let f: unsafe extern "win64" fn(*mut ExceptionPointers) -> i32 =
            unsafe { std::mem::transmute(handler_addr) };
        // SAFETY: Invoking registered VEH handler with valid 16-byte-aligned `ExceptionPointers`.
        let action = unsafe { f(&mut exc_ptrs) };
        if action == EXCEPTION_CONTINUE_EXECUTION {
            win64_to_guest_trap(&win_ctx, trap);
            state.handled_veh.fetch_add(1, Ordering::Relaxed);
            return GuestTrapAction::Continue;
        }
    }

    // Phase 2: Lock-free SEH frame walk using mirrored `.pdata` tables.
    let mut walk_ctx = win_ctx;
    let mut unwind_capture = TrapUnwindCapture {
        trap_state: state as *const TrapState,
        captured: false,
        target_ctx: Context::default(),
    };
    for _ in 0..MAX_TRAP_SEH_FRAMES {
        let control_pc = walk_ctx.rip;
        let prev_rsp = walk_ctx.rsp();
        if control_pc == 0 {
            break;
        }
        let Some((image_base, mapped_len, rf_ptr, rf)) =
            state.lookup_pdata_signal_safe(control_pc)
        else {
            break;
        };
        // SAFETY: `rf` belongs to an arena-pinned `.pdata` entry inside a live mapped module.
        let (est_frame, lang_handler, handler_data) = unsafe {
            apply_unwind_info_with_len(
                u32::from(UNW_FLAG_EHANDLER),
                image_base,
                mapped_len,
                control_pc,
                rf,
                &mut walk_ctx,
                None,
            )
        };
        if !lang_handler.is_null() {
            let mut disp = DispatcherContext {
                control_pc,
                image_base,
                function_entry: rf_ptr,
                establisher_frame: est_frame,
                target_ip: 0,
                context_record: &mut walk_ctx,
                language_handler: lang_handler,
                handler_data,
                history_table: ptr::null_mut(),
                scope_index: 0,
                fill0: 0,
            };
            unwind_capture.captured = false;
            let _unwind_guard = TrapUnwindGuard::install(&mut unwind_capture);
            // SAFETY: `lang_handler` is a validated PE language-specific handler (`extern "win64"`).
            let handler: unsafe extern "win64" fn(
                *mut ExceptionRecord,
                u64,
                *mut Context,
                *mut DispatcherContext,
            ) -> i32 = unsafe { std::mem::transmute(lang_handler) };
            // SAFETY: Invoking SEH language-specific handler with valid exception & context records.
            let disposition = unsafe { handler(&mut record, est_frame, &mut win_ctx, &mut disp) };
            drop(_unwind_guard);

            if unwind_capture.captured {
                win64_to_guest_trap(&unwind_capture.target_ctx, trap);
                state.handled_seh.fetch_add(1, Ordering::Relaxed);
                return GuestTrapAction::Continue;
            }
            if disposition == DISPOSITION_CONTINUE_EXECUTION {
                win64_to_guest_trap(&win_ctx, trap);
                state.handled_seh.fetch_add(1, Ordering::Relaxed);
                return GuestTrapAction::Continue;
            }
        }
        if walk_ctx.rip == control_pc && walk_ctx.rsp() == prev_rsp {
            break;
        }
    }

    // Phase 3: Unhandled trap -> emit async-signal-safe stderr diagnostics and chain.
    state.unhandled.fetch_add(1, Ordering::Relaxed);
    emit_unhandled_trap_diagnostic(trap, effective_rip, &win_ctx, state);
    GuestTrapAction::Unhandled
}

/// RAII guard connecting `vk-os-pal`'s Linux x86-64 guest trap dispatcher to an active
/// [`HleHostState`]'s VEH/SEH runtime.
///
/// Holds an `Arc<HleHostState>` declared strictly AFTER the PAL `GuestTrapGuard` so on drop:
/// 1. `GuestTrapGuard` restores OS signals and drains every in-flight trap callback to zero.
/// 2. Only THEN is `Arc<HleHostState>` dropped (guaranteeing zero UAF on `TrapState`).
pub struct GuestTrapBridgeGuard {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    _pal_guard: vk_os_pal::watch::GuestTrapGuard,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    _alt_stack: Option<vk_os_pal::watch::SigAltStackGuard>,
    _host: Arc<HleHostState>,
}

impl GuestTrapBridgeGuard {
    /// Installs the process-wide POSIX signal -> Win64 VEH/SEH bridge for `host` (and ensures a
    /// 64 KiB `sigaltstack` is active on the calling thread on Linux x86-64).
    pub fn install(host: &Arc<HleHostState>) -> Result<Self, crate::abi::HleError> {
        host.sync_trap_modules_snapshot();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let alt_stack = vk_os_pal::watch::SigAltStackGuard::install(0).ok();
            let user_data = (&host.trap_state as *const TrapState)
                .cast_mut()
                .cast::<c_void>();
            // SAFETY: `guest_trap_bridge_callback` is strictly async-signal-safe (zero allocs,
            // zero non-leaf locks, zero panics), and `_host: Arc<HleHostState>` is dropped strictly
            // AFTER `_pal_guard` drains all in-flight signal invocations.
            let pal_guard = unsafe {
                vk_os_pal::watch::register_guest_trap_handler(
                    guest_trap_bridge_callback,
                    user_data,
                )?
            };
            Ok(Self {
                _pal_guard: pal_guard,
                _alt_stack: alt_stack,
                _host: Arc::clone(host),
            })
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            Ok(Self {
                _host: Arc::clone(host),
            })
        }
    }
}

impl HleHostState {
    /// Installs the RAII Linux x86-64 POSIX trap -> Win64 VEH/SEH bridge for this host.
    pub fn install_guest_trap_bridge(
        self: &Arc<Self>,
    ) -> Result<GuestTrapBridgeGuard, crate::abi::HleError> {
        GuestTrapBridgeGuard::install(self)
    }

    /// Returns telemetry counters for the POSIX trap -> Win64 VEH/SEH bridge.
    pub fn trap_bridge_stats(&self) -> TrapBridgeStats {
        self.trap_state.stats()
    }

    /// Synchronizes loaded PE modules + dynamic `.pdata` tables into the lock-free signal mirror.
    pub(crate) fn sync_trap_modules_snapshot(&self) {
        let mut mod_entries: Vec<(u64, usize, String, *const RuntimeFunction, usize)> = Vec::new();
        {
            let pdata = self.static_pdata.lock();
            if let Some(table) = self.loaded_modules.lock().as_ref() {
                for (name, module) in table.snapshot_named_modules() {
                    let base = module.mapped_base() as u64;
                    let len = module.mapped_len();
                    let (ptr, plen) = pdata
                        .iter()
                        .find(|e| e.base_address == base)
                        .map(|e| (e.entries.as_ptr(), e.entries.len()))
                        .unwrap_or((ptr::null(), 0));
                    mod_entries.push((base, len, name, ptr, plen));
                }
            }
            if mod_entries.is_empty()
                && let Some(meta) = self.main_module_meta.lock().as_ref()
            {
                let base = meta.mapped_base as u64;
                let name = self.main_module_name.lock().clone();
                let (ptr, plen) = pdata
                    .iter()
                    .find(|e| e.base_address == base)
                    .map(|e| (e.entries.as_ptr(), e.entries.len()))
                    .unwrap_or((ptr::null(), 0));
                mod_entries.push((base, meta.mapped_len, name, ptr, plen));
            }
        }
        let dyn_entries: Vec<(u64, *const RuntimeFunction, usize)> = self
            .unwind_tables
            .lock()
            .iter()
            .map(|t| (t.base_address, t.entries.as_ptr(), t.entries.len()))
            .collect();
        let mod_refs: Vec<(u64, usize, &str, *const RuntimeFunction, usize)> = mod_entries
            .iter()
            .map(|(b, l, n, p, pl)| (*b, *l, n.as_str(), *p, *pl))
            .collect();
        self.trap_state
            .publish_modules_snapshot(&mod_refs, &dyn_entries);
    }

    /// Directly invokes the trap bridge callback against this host's `TrapState` (for deterministic
    /// unit tests without raising a real OS signal when verifying diagnostic / dispatch logic).
    pub fn dispatch_synthetic_trap(&self, trap: &mut GuestTrapContext) -> GuestTrapAction {
        let user_data = (&self.trap_state as *const TrapState)
            .cast_mut()
            .cast::<c_void>();
        // SAFETY: `self.trap_state` is live for the duration of this synchronous call.
        unsafe { guest_trap_bridge_callback(trap, user_data) }
    }
}

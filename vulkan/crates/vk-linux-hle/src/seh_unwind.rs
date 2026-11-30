//! Native Linux x86-64 **`extern "win64"`** x64 SEH / VEH exception & stack-unwinding shims:
//! - `AddVectoredExceptionHandler` / `RemoveVectoredExceptionHandler`
//! - `RtlCaptureContext` (real x86-64 register capture via `global_asm!` on Linux x86-64)
//! - `RtlVirtualUnwind` (full PE32+ x64 `UNWIND_INFO` opcode decoder + `UNW_FLAG_CHAININFO`
//!   chaining + language-specific handler & `handler_data` extraction)
//! - `RaiseException` (ordered VEH dispatch + SEH frame walk + language handler invocation)
//! - `RtlUnwindEx` (two-phase unwind dispatch with `EXCEPTION_UNWINDING` / `EXCEPTION_EXIT_UNWIND`)

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;

use vk_linux_loader::RuntimeFunction;

use crate::abi::{checked_mut, checked_ref, checked_slice, checked_write, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::ntdll::RtlLookupFunctionEntry;
use crate::seh_abi::{SehDepthGuard, check_rva_range, read_stack_u64, unwind_code_slots};
pub use crate::seh_abi::{
    CONTEXT_AMD64_FULL, Context, DISPOSITION_COLLIDED_UNWIND, DISPOSITION_CONTINUE_EXECUTION,
    DISPOSITION_CONTINUE_SEARCH, DISPOSITION_NESTED_EXCEPTION, DispatcherContext,
    EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_EXECUTE_HANDLER,
    EXCEPTION_EXIT_UNWIND, EXCEPTION_MAXIMUM_PARAMETERS, EXCEPTION_NONCONTINUABLE,
    EXCEPTION_TARGET_UNWIND, EXCEPTION_UNWINDING, ExceptionPointers, ExceptionRecord,
    KNonvolatileContextPointers, M128A, UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER, UNW_FLAG_NHANDLER,
    UNW_FLAG_UHANDLER, UWOP_ALLOC_LARGE, UWOP_ALLOC_SMALL, UWOP_EPILOG, UWOP_PUSH_MACHFRAME,
    UWOP_PUSH_NONVOL, UWOP_SAVE_NONVOL, UWOP_SAVE_NONVOL_FAR, UWOP_SAVE_XMM128,
    UWOP_SAVE_XMM128_FAR, UWOP_SET_FPREG, UWOP_SPARE_CODE, VehRegistry,
};
use crate::threads::enter_host_frame;

const MAX_CHAIN_DEPTH: usize = 32;
const MAX_UNWIND_FRAMES: usize = 256;

/// `kernelbase!AddVectoredExceptionHandler` / `ntdll!RtlAddVectoredExceptionHandler` (`extern "win64"`).
pub extern "win64" fn AddVectoredExceptionHandler(
    first: u32,
    handler: *const c_void,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        if handler.is_null() {
            return ptr::null_mut();
        }
        with_active_host(ptr::null_mut(), |host| {
            let mut veh = host.veh.lock();
            let h = veh.add(first != 0, handler as usize);
            let snap = veh.snapshot();
            host.trap_state.publish_veh_locked(&snap);
            h as *mut c_void
        })
    })
}

/// `kernelbase!RemoveVectoredExceptionHandler` / `ntdll!RtlRemoveVectoredExceptionHandler` (`extern "win64"`).
pub extern "win64" fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32 {
    hle_ffi_guard(0, || {
        if handle.is_null() {
            return 0;
        }
        with_active_host(0, |host| {
            let mut veh = host.veh.lock();
            let removed = veh.remove(handle as usize);
            if removed {
                let snap = veh.snapshot();
                host.trap_state.publish_veh_locked(&snap);
            }
            u32::from(removed)
        })
    })
}

/// `kernelbase!RtlCaptureContext` / `ntdll!RtlCaptureContext` (`extern "win64"`).
///
/// Implemented as a naked x86-64 Win64 entrypoint so `Rip`, `Rsp`, non-volatile GPRs, `EFlags`,
/// `MxCsr`, and `Xmm0..Xmm15` reflect the **caller's** exact architectural state without any
/// intervening Rust frame prologue or flag-clobbering instructions.
///
/// # Safety
/// `context_record` must be a valid 16-byte aligned writable `*mut Context` (or null, which is a
/// no-op).
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
pub unsafe extern "win64" fn RtlCaptureContext(_context_record: *mut Context) {
    // Win64 ABI: RCX = *mut Context.
    // Push caller EFLAGS first before any flag-modifying test instruction.
    // Stack layout after `pushfq`: [rsp] = EFLAGS, [rsp + 8] = return RIP, rsp + 16 = caller RSP.
    core::arch::naked_asm!(
        "pushfq",
        "test rcx, rcx",
        "jz 2f",
        "test rcx, 15",
        "jnz 2f",
        "mov dword ptr [rcx + 0x30], 0x0010000B",
        "stmxcsr dword ptr [rcx + 0x34]",
        "stmxcsr dword ptr [rcx + 0x118]",
        "mov [rcx + 0x78], rax",
        "mov rax, [rsp]",
        "mov dword ptr [rcx + 0x44], eax",
        "mov [rcx + 0x80], rcx",
        "mov [rcx + 0x88], rdx",
        "mov [rcx + 0x90], rbx",
        "lea rax, [rsp + 16]",
        "mov [rcx + 0x98], rax",
        "mov [rcx + 0xA0], rbp",
        "mov [rcx + 0xA8], rsi",
        "mov [rcx + 0xB0], rdi",
        "mov [rcx + 0xB8], r8",
        "mov [rcx + 0xC0], r9",
        "mov [rcx + 0xC8], r10",
        "mov [rcx + 0xD0], r11",
        "mov [rcx + 0xD8], r12",
        "mov [rcx + 0xE0], r13",
        "mov [rcx + 0xE8], r14",
        "mov [rcx + 0xF0], r15",
        "mov rax, [rsp + 8]",
        "mov [rcx + 0xF8], rax",
        "movaps [rcx + 0x1A0], xmm0",
        "movaps [rcx + 0x1B0], xmm1",
        "movaps [rcx + 0x1C0], xmm2",
        "movaps [rcx + 0x1D0], xmm3",
        "movaps [rcx + 0x1E0], xmm4",
        "movaps [rcx + 0x1F0], xmm5",
        "movaps [rcx + 0x200], xmm6",
        "movaps [rcx + 0x210], xmm7",
        "movaps [rcx + 0x220], xmm8",
        "movaps [rcx + 0x230], xmm9",
        "movaps [rcx + 0x240], xmm10",
        "movaps [rcx + 0x250], xmm11",
        "movaps [rcx + 0x260], xmm12",
        "movaps [rcx + 0x270], xmm13",
        "movaps [rcx + 0x280], xmm14",
        "movaps [rcx + 0x290], xmm15",
        "mov rax, [rcx + 0x78]",
        "2:",
        "popfq",
        "ret",
    );
}

/// `kernelbase!RtlCaptureContext` / `ntdll!RtlCaptureContext` (`extern "win64"`).
///
/// # Safety
/// `context_record` must be a valid 16-byte aligned writable `*mut Context`.
#[cfg(not(target_arch = "x86_64"))]
pub unsafe extern "win64" fn RtlCaptureContext(context_record: *mut Context) {
    if context_record.is_null() || !context_record.is_aligned() {
        return;
    }
    // SAFETY: Validated non-null and 16-byte aligned.
    unsafe {
        let ctx = &mut *context_record;
        *ctx = Context::default();
        ctx.context_flags = CONTEXT_AMD64_FULL;
    }
}

fn lookup_module_mapped_len(image_base: u64) -> Option<usize> {
    if let Some(meta) = vk_linux_loader::lookup_live_module_metadata(image_base as usize) {
        return Some(meta.mapped_len);
    }
    with_active_host(None, |host| {
        if let Some(meta) = host.main_module_meta.lock().as_ref()
            && meta.mapped_base as u64 == image_base
        {
            return Some(meta.mapped_len);
        }
        host.static_pdata
            .lock()
            .iter()
            .find(|e| e.base_address == image_base)
            .map(|e| e.mapped_len)
    })
}

/// Decodes and applies one PE32+ x64 `UNWIND_INFO` record (following `UNW_FLAG_CHAININFO` up to
/// `MAX_CHAIN_DEPTH`) to `ctx`, returning `(establisher_frame, language_handler, handler_data)`.
///
/// # Safety
/// `image_base + unwind_info_rva` and the unwound stack addresses inside `ctx.rsp()` must be
/// valid readable guest memory.
unsafe fn apply_unwind_info(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    func: RuntimeFunction,
    ctx: &mut Context,
    ctx_ptrs: Option<&mut KNonvolatileContextPointers>,
) -> (u64, *const c_void, *mut c_void) {
    let mapped_len = lookup_module_mapped_len(image_base);
    // SAFETY: Forwarded with caller's invariants and resolved `mapped_len`.
    unsafe {
        apply_unwind_info_with_len(
            handler_type,
            image_base,
            mapped_len,
            control_pc,
            func,
            ctx,
            ctx_ptrs,
        )
    }
}

/// Lock-free / async-signal-safe core of [`apply_unwind_info`] accepting a pre-resolved
/// `mapped_len` so signal-handler SEH walking never acquires any mutex.
///
/// # Safety
/// `image_base + unwind_info_rva` and the unwound stack addresses inside `ctx.rsp()` must be
/// valid readable guest memory.
pub(crate) unsafe fn apply_unwind_info_with_len(
    handler_type: u32,
    image_base: u64,
    mapped_len: Option<usize>,
    control_pc: u64,
    mut func: RuntimeFunction,
    ctx: &mut Context,
    mut ctx_ptrs: Option<&mut KNonvolatileContextPointers>,
) -> (u64, *const c_void, *mut c_void) {
    let mut establisher_frame = ctx.rsp();
    let mut establisher_computed = false;
    let mut mach_frame_applied = false;
    let mut language_handler = ptr::null::<c_void>();
    let mut handler_data = ptr::null_mut::<c_void>();

    for hop in 0..MAX_CHAIN_DEPTH {
        // Resolve PE32+ bit-0 chained/indirect `RUNTIME_FUNCTION` entries.
        let mut rva = func.unwind_info_rva;
        let mut indirect_hops = 0usize;
        while (rva & 1) != 0 {
            if indirect_hops >= MAX_CHAIN_DEPTH {
                return (establisher_frame, language_handler, handler_data);
            }
            let target_rva = u64::from(rva & !1);
            if !check_rva_range(mapped_len, target_rva, std::mem::size_of::<RuntimeFunction>()) {
                return (establisher_frame, language_handler, handler_data);
            }
            let Some(rf_addr) = image_base.checked_add(target_rva) else {
                return (establisher_frame, language_handler, handler_data);
            };
            if rf_addr == 0 {
                return (establisher_frame, language_handler, handler_data);
            }
            // SAFETY: Validated non-zero, aligned target inside module bounds.
            func = unsafe { (rf_addr as *const RuntimeFunction).read_unaligned() };
            rva = func.unwind_info_rva;
            indirect_hops += 1;
        }
        if (rva & 3) != 0 || !check_rva_range(mapped_len, u64::from(rva), 4) {
            break;
        }
        let Some(info_addr) = image_base.checked_add(u64::from(rva)) else {
            break;
        };
        if info_addr == 0 {
            break;
        }
        let info_ptr = info_addr as *const u8;
        // SAFETY: `info_ptr` validated within module bounds (at least 4 bytes).
        let hdr = unsafe { [*info_ptr, *info_ptr.add(1), *info_ptr.add(2), *info_ptr.add(3)] };
        let version = hdr[0] & 0x07;
        let flags = hdr[0] >> 3;
        if version == 0 || version > 2 {
            break;
        }
        let count_of_codes = usize::from(hdr[2]);
        let frame_reg = usize::from(hdr[3] & 0x0F);
        let frame_offset = u64::from(hdr[3] >> 4) * 16;

        let aligned_codes = (count_of_codes + 1) & !1;
        let tail_off = 4 + aligned_codes * 2;
        if !check_rva_range(mapped_len, u64::from(rva), tail_off) {
            break;
        }

        let func_start = image_base.wrapping_add(u64::from(func.begin_rva));
        let prolog_offset = control_pc.saturating_sub(func_start);

        // Determine whether `UWOP_SET_FPREG` has already executed at `control_pc` (or unconditionally
        // on chained hops `hop > 0`).
        let mut set_fpreg_active = false;
        if frame_reg != 0 && frame_reg < 16 {
            let mut scan = 0usize;
            while scan < count_of_codes {
                // SAFETY: `4 + scan * 2 + 1 < tail_off`, verified against module bounds above.
                let (code_off, op_byte) =
                    unsafe { (*info_ptr.add(4 + scan * 2), *info_ptr.add(4 + scan * 2 + 1)) };
                let op = op_byte & 0x0F;
                let op_info = usize::from(op_byte >> 4);
                let slots = unwind_code_slots(op, op_info);
                if scan + slots > count_of_codes {
                    break;
                }
                if op == UWOP_SET_FPREG && (hop > 0 || u64::from(code_off) <= prolog_offset) {
                    set_fpreg_active = true;
                    break;
                }
                scan += slots;
            }
        }

        let established_frame_base = if set_fpreg_active {
            ctx.gprs[frame_reg].saturating_sub(frame_offset)
        } else {
            ctx.rsp()
        };
        if !establisher_computed {
            establisher_frame = established_frame_base;
            establisher_computed = true;
        }

        // Capture language handler / handler_data on the first non-chained info if flags match.
        if language_handler.is_null() && (flags & UNW_FLAG_CHAININFO) == 0 {
            let wanted = (handler_type as u8) & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER);
            if (flags & wanted) != 0 && check_rva_range(mapped_len, u64::from(rva), tail_off + 4) {
                // SAFETY: `info_ptr.add(tail_off)` verified within module bounds (4 bytes).
                let handler_rva = unsafe { info_ptr.add(tail_off).cast::<u32>().read_unaligned() };
                if handler_rva != 0 && check_rva_range(mapped_len, u64::from(handler_rva), 1) {
                    language_handler = image_base.wrapping_add(u64::from(handler_rva)) as *const c_void;
                    // SAFETY: `handler_data` immediately follows the 4-byte handler RVA.
                    handler_data = unsafe { info_ptr.add(tail_off + 4) as *mut c_void };
                }
            }
        }

        let mut i = 0usize;
        while i < count_of_codes {
            // SAFETY: `i < count_of_codes`; each `UNWIND_CODE` is 2 bytes starting at offset 4.
            let (code_off, op_byte) = unsafe {
                (*info_ptr.add(4 + i * 2), *info_ptr.add(4 + i * 2 + 1))
            };
            let op = op_byte & 0x0F;
            let op_info = usize::from(op_byte >> 4);
            let slots = unwind_code_slots(op, op_info);
            if i + slots > count_of_codes {
                break;
            }
            // On chained hops (`hop > 0`), all parent unwind codes executed before entering the
            // child fragment and must be applied unconditionally.
            let active = hop > 0 || u64::from(code_off) <= prolog_offset;
            if active {
                match op {
                    UWOP_PUSH_NONVOL => {
                        let rsp = ctx.rsp();
                        // SAFETY: Popping saved non-volatile register from guest stack.
                        if let Some(val) = unsafe { read_stack_u64(rsp) } {
                            if op_info < 16 {
                                ctx.gprs[op_info] = val;
                                if let Some(ref mut ptrs) = ctx_ptrs {
                                    ptrs.integer_context[op_info] = rsp as *mut u64;
                                }
                            }
                            ctx.set_rsp(rsp.wrapping_add(8));
                        }
                    }
                    UWOP_ALLOC_SMALL => {
                        let bytes = ((op_info as u64) + 1) * 8;
                        ctx.set_rsp(ctx.rsp().wrapping_add(bytes));
                    }
                    UWOP_ALLOC_LARGE => {
                        let bytes = if op_info == 0 {
                            // SAFETY: `i + 1 < count_of_codes`.
                            let scaled = unsafe {
                                info_ptr.add(4 + (i + 1) * 2).cast::<u16>().read_unaligned()
                            };
                            u64::from(scaled) * 8
                        } else {
                            // SAFETY: `i + 2 < count_of_codes`.
                            let raw = unsafe {
                                info_ptr.add(4 + (i + 1) * 2).cast::<u32>().read_unaligned()
                            };
                            u64::from(raw)
                        };
                        ctx.set_rsp(ctx.rsp().wrapping_add(bytes));
                    }
                    UWOP_SET_FPREG => {
                        if frame_reg != 0 && frame_reg < 16 {
                            ctx.set_rsp(ctx.gprs[frame_reg].saturating_sub(frame_offset));
                        }
                    }
                    UWOP_SAVE_NONVOL | UWOP_SAVE_NONVOL_FAR => {
                        let off = if op == UWOP_SAVE_NONVOL {
                            // SAFETY: `i + 1 < count_of_codes`.
                            let scaled = unsafe {
                                info_ptr.add(4 + (i + 1) * 2).cast::<u16>().read_unaligned()
                            };
                            u64::from(scaled) * 8
                        } else {
                            // SAFETY: `i + 2 < count_of_codes`.
                            let raw = unsafe {
                                info_ptr.add(4 + (i + 1) * 2).cast::<u32>().read_unaligned()
                            };
                            u64::from(raw)
                        };
                        let base = if set_fpreg_active {
                            established_frame_base
                        } else {
                            ctx.rsp()
                        };
                        let addr = base.wrapping_add(off);
                        // SAFETY: Reading saved non-volatile register at `[frame_base + off]`.
                        if let Some(val) = unsafe { read_stack_u64(addr) }
                            && op_info < 16
                        {
                            ctx.gprs[op_info] = val;
                            if let Some(ref mut ptrs) = ctx_ptrs {
                                ptrs.integer_context[op_info] = addr as *mut u64;
                            }
                        }
                    }
                    UWOP_SAVE_XMM128 | UWOP_SAVE_XMM128_FAR => {
                        let off = if op == UWOP_SAVE_XMM128 {
                            // SAFETY: `i + 1 < count_of_codes`.
                            let scaled = unsafe {
                                info_ptr.add(4 + (i + 1) * 2).cast::<u16>().read_unaligned()
                            };
                            u64::from(scaled) * 16
                        } else {
                            // SAFETY: `i + 2 < count_of_codes`.
                            let raw = unsafe {
                                info_ptr.add(4 + (i + 1) * 2).cast::<u32>().read_unaligned()
                            };
                            u64::from(raw)
                        };
                        let base = if set_fpreg_active {
                            established_frame_base
                        } else {
                            ctx.rsp()
                        };
                        let addr = base.wrapping_add(off);
                        if addr != 0 && op_info < 16 {
                            // SAFETY: Reading 16-byte XMM save slot from guest stack.
                            let val = unsafe { (addr as *const M128A).read_unaligned() };
                            ctx.xmm[op_info] = val;
                            if let Some(ref mut ptrs) = ctx_ptrs {
                                ptrs.floating_context[op_info] = addr as *mut M128A;
                            }
                        }
                    }
                    UWOP_PUSH_MACHFRAME => {
                        let rsp = ctx.rsp().wrapping_add(if op_info != 0 { 8 } else { 0 });
                        // SAFETY: Machine frame stores RIP at `[rsp]` and old RSP at `[rsp + 24]`.
                        let frame = unsafe { (read_stack_u64(rsp), read_stack_u64(rsp.wrapping_add(24))) };
                        if let (Some(new_rip), Some(new_rsp)) = frame {
                            ctx.rip = new_rip;
                            ctx.set_rsp(new_rsp);
                            mach_frame_applied = true;
                        }
                    }
                    UWOP_EPILOG | UWOP_SPARE_CODE => {}
                    _ => {}
                }
            }
            i += slots;
        }

        if (flags & UNW_FLAG_CHAININFO) != 0 {
            if !check_rva_range(
                mapped_len,
                u64::from(rva),
                tail_off + std::mem::size_of::<RuntimeFunction>(),
            ) {
                break;
            }
            // SAFETY: Chained `RuntimeFunction` (12 bytes) verified within module bounds.
            func = unsafe { info_ptr.add(tail_off).cast::<RuntimeFunction>().read_unaligned() };
            continue;
        }
        break;
    }

    if !mach_frame_applied {
        let rsp = ctx.rsp();
        // SAFETY: Popping caller return address from top of unwound frame.
        if let Some(ret_rip) = unsafe { read_stack_u64(rsp) } {
            ctx.rip = ret_rip;
            ctx.set_rsp(rsp.wrapping_add(8));
        }
    }

    (establisher_frame, language_handler, handler_data)
}

/// `ntdll!RtlVirtualUnwind` / `kernelbase!RtlVirtualUnwind` (`extern "win64"`).
///
/// # Safety
/// `function_entry`, `context_record`, `handler_data`, and `establisher_frame` must be valid
/// pointers into readable/writable guest memory.
pub unsafe extern "win64" fn RtlVirtualUnwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    function_entry: *const RuntimeFunction,
    context_record: *mut Context,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    context_pointers: *mut KNonvolatileContextPointers,
) -> *const c_void {
    hle_ffi_guard(ptr::null(), || {
        // SAFETY: Validated non-null and aligned by `checked_ref` / `checked_mut`.
        let (Some(rf), Some(ctx)) =
            (unsafe { (checked_ref(function_entry), checked_mut(context_record)) })
        else {
            return ptr::null();
        };
        // SAFETY: Optional non-volatile pointer table validated when non-null.
        let ptrs = unsafe { checked_mut(context_pointers) };
        // SAFETY: Caller supplies valid `image_base`, `rf`, and guest stack inside `ctx`.
        let (est_frame, lang_handler, h_data) =
            unsafe { apply_unwind_info(handler_type, image_base, control_pc, *rf, ctx, ptrs) };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe {
            checked_write(establisher_frame, est_frame);
            checked_write(handler_data, h_data);
        }
        lang_handler
    })
}

/// `kernelbase!RaiseException` (`extern "win64"`): dispatches first through registered VEH
/// handlers (`AddVectoredExceptionHandler`), then walks stack frames via `RtlLookupFunctionEntry`
/// + `RtlVirtualUnwind(UNW_FLAG_EHANDLER)` invoking language-specific exception handlers.
///
/// # Safety
/// When `n_number_of_arguments > 0`, `lp_arguments` must point to readable `usize` parameters.
pub unsafe extern "win64" fn RaiseException(
    dw_exception_code: u32,
    dw_exception_flags: u32,
    n_number_of_arguments: u32,
    lp_arguments: *const usize,
) {
    hle_ffi_guard((), || {
        let Some(_depth_guard) = SehDepthGuard::try_enter() else {
            tracing::warn!(code = format_args!("{dw_exception_code:#010x}"), "RaiseException recursion limit reached");
            return;
        };
        let mut record = ExceptionRecord {
            exception_code: dw_exception_code,
            exception_flags: dw_exception_flags,
            ..ExceptionRecord::default()
        };
        let n_args = (n_number_of_arguments as usize).min(EXCEPTION_MAXIMUM_PARAMETERS);
        if n_args > 0 && !lp_arguments.is_null() {
            // SAFETY: Validated non-null, aligned, and bounded by `checked_slice`.
            if let Some(args) = unsafe { checked_slice(lp_arguments, n_args) } {
                record.number_parameters = n_args as u32;
                record.exception_information[..n_args].copy_from_slice(args);
            }
        }
        let mut ctx = Context::default();
        // SAFETY: `ctx` is 16-byte aligned and writable on our stack.
        unsafe { RtlCaptureContext(&mut ctx) };
        record.exception_address = ctx.rip as *mut c_void;

        // Phase 1: Vectored Exception Handlers (VEH).
        let veh_list = with_active_host(Vec::new(), |host| host.veh.lock().snapshot());
        let mut exc_ptrs = ExceptionPointers {
            exception_record: &mut record,
            context_record: &mut ctx,
        };
        {
            let _host_frame = enter_host_frame();
            for handler_addr in veh_list {
                // SAFETY: Guest registered `PVECTORED_EXCEPTION_HANDLER` (`extern "win64"`).
                let f: unsafe extern "win64" fn(*mut ExceptionPointers) -> i32 =
                    unsafe { std::mem::transmute(handler_addr) };
                // SAFETY: Invoking registered VEH handler with valid `ExceptionPointers`.
                let action = unsafe { f(&mut exc_ptrs) };
                if action == EXCEPTION_CONTINUE_EXECUTION {
                    return;
                }
            }
        }

        // Phase 2: SEH frame walk via `RtlLookupFunctionEntry` + `RtlVirtualUnwind`.
        let mut walk_ctx = ctx;
        let _host_frame = enter_host_frame();
        for _ in 0..MAX_UNWIND_FRAMES {
            let control_pc = walk_ctx.rip;
            let prev_rsp = walk_ctx.rsp();
            if control_pc == 0 {
                break;
            }
            let mut image_base = 0u64;
            // SAFETY: `image_base` is a valid aligned writable local.
            let rf = unsafe { RtlLookupFunctionEntry(control_pc, &mut image_base, ptr::null_mut()) };
            if rf.is_null() {
                break;
            }
            let mut h_data = ptr::null_mut();
            let mut est_frame = 0u64;
            // SAFETY: `rf` and `walk_ctx` are valid for unwinding.
            let lang = unsafe {
                RtlVirtualUnwind(
                    u32::from(UNW_FLAG_EHANDLER),
                    image_base,
                    control_pc,
                    rf,
                    &mut walk_ctx,
                    &mut h_data,
                    &mut est_frame,
                    ptr::null_mut(),
                )
            };
            if !lang.is_null() {
                let mut disp = DispatcherContext {
                    control_pc,
                    image_base,
                    function_entry: rf,
                    establisher_frame: est_frame,
                    target_ip: 0,
                    context_record: &mut walk_ctx,
                    language_handler: lang,
                    handler_data: h_data,
                    history_table: ptr::null_mut(),
                    scope_index: 0,
                    fill0: 0,
                };
                // SAFETY: `lang` is a validated PE language-specific handler (`extern "win64"`).
                let handler: unsafe extern "win64" fn(
                    *mut ExceptionRecord,
                    u64,
                    *mut Context,
                    *mut DispatcherContext,
                ) -> i32 = unsafe { std::mem::transmute(lang) };
                // SAFETY: Invoking SEH language-specific handler.
                let disposition = unsafe { handler(&mut record, est_frame, &mut ctx, &mut disp) };
                if disposition == DISPOSITION_CONTINUE_EXECUTION {
                    return;
                }
            }
            if walk_ctx.rip == control_pc && walk_ctx.rsp() == prev_rsp {
                break;
            }
        }

        tracing::warn!(
            code = format_args!("{dw_exception_code:#010x}"),
            flags = dw_exception_flags,
            "RaiseException completed without continuing execution"
        );
    });
}

/// `ntdll!RtlUnwindEx` / `kernelbase!RtlUnwindEx` (`extern "win64"`): unwinds stack frames up to
/// `target_frame` invoking `UNW_FLAG_UHANDLER` cleanup handlers and populating `context_record`
/// with the unwound state (`RAX = return_value`, `RIP = target_ip`).
///
/// # Safety
/// `context_record` must point to a valid 16-byte aligned writable [`Context`]; `exception_record`
/// may be null or a valid [`ExceptionRecord`].
pub unsafe extern "win64" fn RtlUnwindEx(
    target_frame: *const c_void,
    target_ip: *const c_void,
    exception_record: *mut ExceptionRecord,
    return_value: *mut c_void,
    context_record: *mut Context,
    history_table: *mut c_void,
) {
    hle_ffi_guard((), || {
        let Some(_depth_guard) = SehDepthGuard::try_enter() else {
            return;
        };
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(ctx) = (unsafe { checked_mut(context_record) }) else {
            return;
        };
        if ctx.context_flags == 0 && ctx.rip == 0 {
            // SAFETY: `ctx` is valid 16-byte aligned writable `Context`.
            unsafe { RtlCaptureContext(ctx) };
        }
        let target_frame_u64 = target_frame as u64;
        let target_ip_u64 = target_ip as u64;

        let mut local_rec = ExceptionRecord {
            exception_code: 0xC000_0027, // STATUS_UNWIND
            exception_flags: EXCEPTION_UNWINDING
                | if target_frame_u64 == 0 {
                    EXCEPTION_EXIT_UNWIND
                } else {
                    0
                },
            exception_address: ctx.rip as *mut c_void,
            ..ExceptionRecord::default()
        };
        let rec_ptr = if exception_record.is_null() || !exception_record.is_aligned() {
            &mut local_rec as *mut ExceptionRecord
        } else {
            // SAFETY: Validated non-null and aligned above.
            unsafe {
                (*exception_record).exception_flags |= EXCEPTION_UNWINDING
                    | if target_frame_u64 == 0 {
                        EXCEPTION_EXIT_UNWIND
                    } else {
                        0
                    };
            }
            exception_record
        };

        let _host_frame = enter_host_frame();
        let active_trap_state = crate::trap_bridge::active_trap_state();
        for _ in 0..MAX_UNWIND_FRAMES {
            let control_pc = ctx.rip;
            let prev_rsp = ctx.rsp();
            if control_pc == 0 {
                break;
            }
            let mut next_ctx = *ctx;
            let (image_base, rf, lang, h_data, est_frame) = if let Some(ts_ptr) = active_trap_state
            {
                // SAFETY: `ts_ptr` is live for the enclosing hardware-trap callback frame; zero
                // locks are acquired inside the signal handler.
                let Some((base, rf_ptr, lang, h_data, est_frame)) =
                    (unsafe { crate::trap_bridge::unwind_step_signal_safe(ts_ptr, control_pc, &mut next_ctx) })
                else {
                    break;
                };
                (base, rf_ptr, lang, h_data, est_frame)
            } else {
                let mut image_base = 0u64;
                // SAFETY: `image_base` is a valid aligned local.
                let rf = unsafe { RtlLookupFunctionEntry(control_pc, &mut image_base, history_table) };
                if rf.is_null() {
                    break;
                }
                let mut h_data = ptr::null_mut();
                let mut est_frame = 0u64;
                // SAFETY: `rf` and `next_ctx` are valid for unwinding.
                let lang = unsafe {
                    RtlVirtualUnwind(
                        u32::from(UNW_FLAG_UHANDLER),
                        image_base,
                        control_pc,
                        rf,
                        &mut next_ctx,
                        &mut h_data,
                        &mut est_frame,
                        ptr::null_mut(),
                    )
                };
                (image_base, rf, lang, h_data, est_frame)
            };
            let reached_target = target_frame_u64 != 0 && est_frame == target_frame_u64;
            if reached_target {
                // SAFETY: `rec_ptr` is valid and writable.
                unsafe { (*rec_ptr).exception_flags |= EXCEPTION_TARGET_UNWIND };
            }
            if !lang.is_null() {
                let mut disp = DispatcherContext {
                    control_pc,
                    image_base,
                    function_entry: rf,
                    establisher_frame: est_frame,
                    target_ip: target_ip_u64,
                    context_record: &mut next_ctx,
                    language_handler: lang,
                    handler_data: h_data,
                    history_table,
                    scope_index: 0,
                    fill0: 0,
                };
                // SAFETY: `lang` is a validated PE unwind language handler (`extern "win64"`).
                let handler: unsafe extern "win64" fn(
                    *mut ExceptionRecord,
                    u64,
                    *mut Context,
                    *mut DispatcherContext,
                ) -> i32 = unsafe { std::mem::transmute(lang) };
                // SAFETY: Invoking unwind handler with `EXCEPTION_UNWINDING` set.
                let _ = unsafe { handler(rec_ptr, est_frame, ctx, &mut disp) };
            }
            if reached_target {
                // Keep `*ctx` at the target frame (do NOT overwrite with caller's `next_ctx`).
                break;
            }
            if next_ctx.rip == control_pc && next_ctx.rsp() == prev_rsp {
                break;
            }
            *ctx = next_ctx;
        }
        ctx.gprs[Context::REG_RAX] = return_value as u64;
        if target_ip_u64 != 0 {
            ctx.rip = target_ip_u64;
        }
        crate::trap_bridge::notify_trap_unwind(ctx);
    });
}

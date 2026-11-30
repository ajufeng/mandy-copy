//! Wave 8A integration tests for `vk-linux-hle`:
//! - Live Linux x86-64 POSIX signal (`SIGTRAP`, `SIGILL`, `SIGFPE`, `SIGSEGV`) -> Win64 VEH
//!   dispatch via `GuestTrapBridgeGuard` (`EXCEPTION_CONTINUE_EXECUTION` register/RIP writeback)
//! - Lock-free `.pdata` SEH frame walk + language-specific handler (`DISPOSITION_CONTINUE_EXECUTION`
//!   and `RtlUnwindEx` target redirect)
//! - Unhandled guest trap telemetry + lock-free 64-entry HLE API call trace ring + pure-`.text`
//!   W^X `LinuxHleResolver::with_api_tracing(true)` thunks

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use vk_linux_hle::seh_unwind::{
    AddVectoredExceptionHandler, Context, DISPOSITION_CONTINUE_EXECUTION,
    DISPOSITION_CONTINUE_SEARCH, DispatcherContext, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, ExceptionPointers, ExceptionRecord, RemoveVectoredExceptionHandler,
    RtlUnwindEx, UNW_FLAG_EHANDLER,
};
use vk_linux_hle::{
    HLE_TRACE_RING_LEN, HleHostState, LinuxHleResolver, clear_hle_trace_ring, record_hle_call,
    snapshot_recent_hle_calls,
};
use vk_linux_loader::{ImportResolver, RuntimeFunction};
use vk_os_pal::{
    GuestTrapAction, GuestTrapContext, STATUS_ACCESS_VIOLATION, STATUS_BREAKPOINT,
    STATUS_ILLEGAL_INSTRUCTION, STATUS_INTEGER_DIVIDE_BY_ZERO,
};

static VEH_HITS: AtomicUsize = AtomicUsize::new(0);
static VEH_LAST_CODE: AtomicU32 = AtomicU32::new(0);
static VEH_GUARDED_PAGE: AtomicUsize = AtomicUsize::new(0);
static VEH_SAW_INT3_BYTE: AtomicUsize = AtomicUsize::new(0);
/// Process-global POSIX signal handler (`sigaction`) tests serialize on this mutex so parallel
/// Rust test threads do not overwrite each other's active `GuestTrapBridgeGuard`.
static TRAP_BRIDGE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe extern "win64" fn test_veh_handler(exc_ptrs: *mut ExceptionPointers) -> i32 {
    if exc_ptrs.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: `trap_bridge` passes valid aligned `ExceptionPointers` on the signal stack.
    let (rec, ctx) = unsafe { (&*(*exc_ptrs).exception_record, &mut *(*exc_ptrs).context_record) };
    VEH_LAST_CODE.store(rec.exception_code, Ordering::Release);
    VEH_HITS.fetch_add(1, Ordering::AcqRel);

    match rec.exception_code {
        STATUS_BREAKPOINT => {
            // Windows `KiBreakpointTrap` semantics: `Rip` and `ExceptionAddress` point AT `0xCC`.
            let rip = ctx.rip;
            if rip != 0 {
                // SAFETY: `rip` points at the executed `int3` (`0xCC`) opcode in our test code.
                let op = unsafe { ptr::read_volatile(rip as *const u8) };
                if op == 0xCC {
                    VEH_SAW_INT3_BYTE.fetch_add(1, Ordering::AcqRel);
                }
            }
            ctx.rip = rip.wrapping_add(1);
            ctx.gprs[Context::REG_RAX] = 0x55AA_1234_5678_9ABC;
            EXCEPTION_CONTINUE_EXECUTION
        }
        STATUS_ILLEGAL_INSTRUCTION => {
            // Skip 2-byte `ud2` (`0x0F 0x0B`) and write sentinel to `RAX`.
            ctx.rip = ctx.rip.wrapping_add(2);
            ctx.gprs[Context::REG_RAX] = 0xCAFE_0001;
            EXCEPTION_CONTINUE_EXECUTION
        }
        STATUS_INTEGER_DIVIDE_BY_ZERO => {
            // Patch zero divisor in `RCX` (Win64 GPR index 1) to 3 and retry `idiv rcx`.
            ctx.gprs[1] = 3;
            EXCEPTION_CONTINUE_EXECUTION
        }
        STATUS_ACCESS_VIOLATION => {
            let page = VEH_GUARDED_PAGE.load(Ordering::Acquire);
            let is_write = rec.number_parameters >= 2 && rec.exception_information[0] == 1;
            let addr = rec.exception_information[1];
            if page != 0 && is_write && addr >= page && addr < page + 4096 {
                // SAFETY: `page` is our test's private 4 KiB anonymous mapping.
                unsafe {
                    let _ = libc::mprotect(
                        page as *mut c_void,
                        4096,
                        libc::PROT_READ | libc::PROT_WRITE,
                    );
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
        _ => EXCEPTION_CONTINUE_SEARCH,
    }
}

#[test]
fn wave8a_live_posix_trap_dispatches_veh_continue_execution_and_writes_back_regs() {
    let _guard = TRAP_BRIDGE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    VEH_HITS.store(0, Ordering::SeqCst);
    VEH_LAST_CODE.store(0, Ordering::SeqCst);
    VEH_GUARDED_PAGE.store(0, Ordering::SeqCst);
    VEH_SAW_INT3_BYTE.store(0, Ordering::SeqCst);

    let host = HleHostState::new();
    let _active = host.activate();
    let _bridge = host
        .install_guest_trap_bridge()
        .expect("install_guest_trap_bridge must succeed");

    let veh_handle =
        AddVectoredExceptionHandler(1, test_veh_handler as *const () as *const c_void);
    assert!(!veh_handle.is_null());

    // 1. Live `SIGTRAP` (`int3`): verify Windows-style RIP at `0xCC`, advance +1, writeback `RAX`.
    let int3_rax: u64;
    // SAFETY: `int3` triggers `SIGTRAP`, intercepted by `test_veh_handler` which advances RIP +1.
    unsafe {
        core::arch::asm!(
            "xor rax, rax",
            "int3",
            out("rax") int3_rax,
            options(nostack),
        );
    }
    assert_eq!(int3_rax, 0x55AA_1234_5678_9ABC);
    assert_eq!(VEH_SAW_INT3_BYTE.load(Ordering::Acquire), 1);
    assert_eq!(VEH_LAST_CODE.load(Ordering::Acquire), STATUS_BREAKPOINT);

    // 2. Live `SIGILL` (`ud2`): handler skips 2 bytes and updates `RAX`.
    let ud2_rax: u64;
    // SAFETY: `ud2` triggers `SIGILL`, handled by `test_veh_handler`.
    unsafe {
        core::arch::asm!(
            "xor rax, rax",
            "ud2",
            out("rax") ud2_rax,
            options(nostack),
        );
    }
    assert_eq!(ud2_rax, 0xCAFE_0001);
    assert_eq!(
        VEH_LAST_CODE.load(Ordering::Acquire),
        STATUS_ILLEGAL_INSTRUCTION
    );

    // 3. Live `SIGFPE` (`idiv rcx` with `rcx=0`): handler patches `RCX=3` and retries.
    let quot: u64;
    // SAFETY: `idiv rcx` with `rcx=0` raises `SIGFPE`, patched to divisor 3 by `test_veh_handler`.
    unsafe {
        core::arch::asm!(
            "mov rax, 99",
            "xor rdx, rdx",
            "xor rcx, rcx",
            "idiv rcx",
            out("rax") quot,
            out("rdx") _,
            out("rcx") _,
            options(nostack),
        );
    }
    assert_eq!(quot, 33);
    assert_eq!(
        VEH_LAST_CODE.load(Ordering::Acquire),
        STATUS_INTEGER_DIVIDE_BY_ZERO
    );

    // 4. Live `SIGSEGV` write to `PROT_NONE` page -> `STATUS_ACCESS_VIOLATION` with write=1.
    // SAFETY: Private 4 KiB anonymous mapping owned solely by this test.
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
    VEH_GUARDED_PAGE.store(page as usize, Ordering::Release);

    // SAFETY: Writing triggers `SIGSEGV`; `test_veh_handler` unprotects RW and resumes.
    unsafe {
        ptr::write_volatile(page as *mut u64, 0x1122_3344_5566_7788);
    }
    // SAFETY: Page was unprotected RW by `test_veh_handler`.
    let read_back = unsafe { ptr::read_volatile(page as *const u64) };
    assert_eq!(read_back, 0x1122_3344_5566_7788);
    assert_eq!(
        VEH_LAST_CODE.load(Ordering::Acquire),
        STATUS_ACCESS_VIOLATION
    );

    let stats = host.trap_bridge_stats();
    assert_eq!(stats.received, 4);
    assert_eq!(stats.handled_veh, 4);
    assert_eq!(stats.handled_seh, 0);
    assert_eq!(stats.unhandled, 0);

    assert_eq!(RemoveVectoredExceptionHandler(veh_handle), 1);
    VEH_GUARDED_PAGE.store(0, Ordering::Release);
    // SAFETY: Unmaps the private 4 KiB test mapping allocated above.
    unsafe {
        let _ = libc::munmap(page, 4096);
    }
}

static SEH_MODE: AtomicU32 = AtomicU32::new(0);
static SEH_OBSERVED_FAULT_ADDR: AtomicU64 = AtomicU64::new(0);

unsafe extern "win64" fn test_seh_language_handler(
    exc_record: *mut ExceptionRecord,
    establisher_frame: u64,
    context_record: *mut Context,
    dispatcher_context: *mut DispatcherContext,
) -> i32 {
    if exc_record.is_null() || context_record.is_null() || dispatcher_context.is_null() {
        return DISPOSITION_CONTINUE_SEARCH;
    }
    // SAFETY: Valid pointers passed by `trap_bridge` Phase 2 SEH frame walk.
    let (rec, ctx) = unsafe { (&*exc_record, &mut *context_record) };
    if rec.number_parameters >= 2 {
        SEH_OBSERVED_FAULT_ADDR.store(rec.exception_information[1] as u64, Ordering::Release);
    }
    match SEH_MODE.load(Ordering::Acquire) {
        1 => {
            ctx.rip = 0x0000_0001_4000_9999;
            ctx.gprs[Context::REG_RAX] = 0xBEEF_1234;
            DISPOSITION_CONTINUE_EXECUTION
        }
        2 => {
            let mut unwind_ctx = *ctx;
            // SAFETY: Unwinds to `establisher_frame` and sets target RIP/RAX, captured by
            // `trap_bridge::notify_trap_unwind`.
            unsafe {
                RtlUnwindEx(
                    establisher_frame as *const c_void,
                    0x0000_0001_4000_7777 as *const c_void,
                    exc_record,
                    0x7777_8888 as *mut c_void,
                    &mut unwind_ctx,
                    ptr::null_mut(),
                );
            }
            DISPOSITION_CONTINUE_SEARCH
        }
        _ => DISPOSITION_CONTINUE_SEARCH,
    }
}

#[test]
fn wave8a_trap_seh_frame_walk_continue_and_unwind_redirect() {
    let host = HleHostState::new();
    let _active = host.activate();

    // Build a synthetic image buffer containing:
    // - offset 0x0000: UNWIND_INFO (version=1, UNW_FLAG_EHANDLER, 0 codes) + handler RVA
    // - offset 0x0040: tiny trampoline `mov rax, imm64; jmp rax` jumping to `test_seh_language_handler`
    // Using a real `mmap` buffer ensures `handler_rva` fits in 32-bit RVA from `image_base`.
    // SAFETY: Private 4 KiB anonymous buffer for synthetic `.pdata` + `UNWIND_INFO` trampoline.
    let img_ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            4096,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(img_ptr, libc::MAP_FAILED);
    let img_base = img_ptr as u64;

    let handler_rva: u32 = 0x0100;
    let unwind_info_rva: u32 = 0x0040;
    let func_begin_rva: u32 = 0x0200;
    let func_end_rva: u32 = 0x0300;

    // Write `UNWIND_INFO` header (4 bytes) + handler RVA (4 bytes) at `img_base + 0x40`.
    let unw_hdr: [u8; 4] = [1 | (UNW_FLAG_EHANDLER << 3), 0, 0, 0];
    // SAFETY: Writing inside our private 4 KiB mapping.
    unsafe {
        ptr::copy_nonoverlapping(
            unw_hdr.as_ptr(),
            (img_ptr as *mut u8).add(unwind_info_rva as usize),
            4,
        );
        ptr::copy_nonoverlapping(
            handler_rva.to_le_bytes().as_ptr(),
            (img_ptr as *mut u8).add(unwind_info_rva as usize + 4),
            4,
        );
        // Write 12-byte Win64-preserving trampoline at `handler_rva`:
        // `mov rax, <test_seh_language_handler>; jmp rax`
        let fn_addr = test_seh_language_handler as *const () as u64;
        let mut tramp = [0u8; 12];
        tramp[0] = 0x48;
        tramp[1] = 0xB8;
        tramp[2..10].copy_from_slice(&fn_addr.to_le_bytes());
        tramp[10] = 0xFF;
        tramp[11] = 0xE0;
        ptr::copy_nonoverlapping(
            tramp.as_ptr(),
            (img_ptr as *mut u8).add(handler_rva as usize),
            tramp.len(),
        );
        // Flip page to strict W^X (`PROT_READ | PROT_EXEC`).
        assert_eq!(
            libc::mprotect(img_ptr, 4096, libc::PROT_READ | libc::PROT_EXEC),
            0
        );
    }

    let rf = RuntimeFunction {
        begin_rva: func_begin_rva,
        end_rva: func_end_rva,
        unwind_info_rva,
    };
    // SAFETY: `rf` is valid for the `RtlAddFunctionTable` copy.
    let added = unsafe { vk_linux_hle::ntdll::RtlAddFunctionTable(&rf, 1, img_base) };
    assert_eq!(added, 1);

    // Fake guest stack frame with a return address of 0 so unwind stops cleanly.
    let mut fake_stack = [0u64; 8];
    let fake_rsp = fake_stack.as_mut_ptr() as u64;

    // Case A: SEH handler returns `DISPOSITION_CONTINUE_EXECUTION` with updated RIP/RAX.
    SEH_MODE.store(1, Ordering::Release);
    SEH_OBSERVED_FAULT_ADDR.store(0, Ordering::Release);
    let mut trap = GuestTrapContext {
        exception_code: STATUS_ACCESS_VIOLATION,
        signal_number: libc::SIGSEGV,
        fault_rip: img_base + u64::from(func_begin_rva) + 0x10,
        fault_addr: 0x0000_0000_0000_1234,
        access_write: true,
        rsp: fake_rsp,
        rip: img_base + u64::from(func_begin_rva) + 0x10,
        ..GuestTrapContext::default()
    };
    let act1 = host.dispatch_synthetic_trap(&mut trap);
    assert_eq!(act1, GuestTrapAction::Continue);
    assert_eq!(SEH_OBSERVED_FAULT_ADDR.load(Ordering::Acquire), 0x1234);
    assert_eq!(trap.rip, 0x0000_0001_4000_9999);
    assert_eq!(trap.rax, 0xBEEF_1234);

    // Case B: SEH handler invokes `RtlUnwindEx` to redirect execution to an `__except` target.
    SEH_MODE.store(2, Ordering::Release);
    let mut trap2 = GuestTrapContext {
        exception_code: STATUS_ACCESS_VIOLATION,
        signal_number: libc::SIGSEGV,
        fault_rip: img_base + u64::from(func_begin_rva) + 0x20,
        fault_addr: 0x0000_0000_0000_5678,
        access_write: false,
        rsp: fake_rsp,
        rip: img_base + u64::from(func_begin_rva) + 0x20,
        ..GuestTrapContext::default()
    };
    let act2 = host.dispatch_synthetic_trap(&mut trap2);
    assert_eq!(act2, GuestTrapAction::Continue);
    assert_eq!(trap2.rip, 0x0000_0001_4000_7777);
    assert_eq!(trap2.rax, 0x7777_8888);

    // Case C: Unhandled trap (handler returns CONTINUE_SEARCH) increments `unhandled`.
    SEH_MODE.store(0, Ordering::Release);
    record_hle_call("kernelbase!VirtualAlloc", 0x10000, 0x4);
    let mut trap3 = GuestTrapContext {
        exception_code: STATUS_BREAKPOINT,
        signal_number: libc::SIGTRAP,
        fault_rip: img_base + u64::from(func_begin_rva) + 0x24,
        rsp: fake_rsp,
        rip: img_base + u64::from(func_begin_rva) + 0x24,
        ..GuestTrapContext::default()
    };
    let act3 = host.dispatch_synthetic_trap(&mut trap3);
    assert_eq!(act3, GuestTrapAction::Unhandled);

    let stats = host.trap_bridge_stats();
    assert_eq!(stats.received, 3);
    assert_eq!(stats.handled_seh, 2);
    assert_eq!(stats.unhandled, 1);

    // SAFETY: Unmaps the synthetic 4 KiB test mapping allocated above.
    unsafe {
        let _ = libc::munmap(img_ptr, 4096);
    }
}

#[test]
fn wave8a_hle_trace_ring_and_pure_text_tracing_thunks() {
    clear_hle_trace_ring();

    // 1. Push > 64 direct records and verify chronological wrap-around retains latest 64.
    for i in 1u64..=100 {
        record_hle_call("synthetic!Step", i, i * 10);
    }
    let snap = snapshot_recent_hle_calls(HLE_TRACE_RING_LEN);
    assert_eq!(snap.len(), HLE_TRACE_RING_LEN);
    assert_eq!(snap.first().unwrap().arg0, 37);
    assert_eq!(snap.last().unwrap().arg0, 100);
    assert_eq!(snap.last().unwrap().status, 1000);

    // 2. Verify `LinuxHleResolver::with_api_tracing(true)` emits working pure-`.text` Win64 stubs
    //    that preserve return values and record `dll!Symbol` in the lock-free trace ring.
    let host = HleHostState::new();
    let _active = host.activate();
    let resolver = LinuxHleResolver::new().with_api_tracing(true);
    let pid_addr = resolver
        .resolve_by_name("kernelbase.dll", "GetCurrentProcessId")
        .expect("must resolve GetCurrentProcessId");
    // SAFETY: Resolved stub obeys Win64 ABI (`extern "win64" fn() -> u32`).
    let pid_fn: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(pid_addr) };
    let pid = pid_fn();
    assert_eq!(pid, std::process::id());

    let after = snapshot_recent_hle_calls(8);
    assert!(
        after
            .iter()
            .any(|e| e.name == "kernelbase!GetCurrentProcessId"),
        "expected kernelbase!GetCurrentProcessId in recent ring: {after:?}"
    );
}

#[test]
fn wave8a_tracing_thunk_preserves_win64_nonvolatile_registers() {
    let host = HleHostState::new();
    let _active = host.activate();
    let resolver = LinuxHleResolver::new().with_api_tracing(true);
    let pid_addr = resolver
        .resolve_by_name("kernelbase.dll", "GetCurrentProcessId")
        .expect("must resolve GetCurrentProcessId");

    // Verify Win64 non-volatile registers (`RDI`, `RSI`, `XMM6`) are preserved bit-for-bit
    // across a call through the pure-`.text` tracing trampoline.
    let expected_rdi: u64 = 0x1122_3344_5566_7788;
    let expected_rsi: u64 = 0x8877_6655_4433_2211;
    let expected_xmm6: u64 = 0xCAFE_BABE_DEAD_F00D;
    let out_pid: u64;
    let mut out_rdi: u64 = expected_rdi;
    let mut out_rsi: u64 = expected_rsi;
    let out_xmm6: u64;

    // SAFETY: Invokes resolved Win64 tracing stub with 32-byte shadow space and 16-byte stack
    // alignment (frame starts 16-byte aligned; `sub rsp, 0x20` preserves 16-byte alignment before
    // `call`). Explicit register constraints prevent allocator overlap with `rdi`/`rsi`/`xmm6`.
    unsafe {
        core::arch::asm!(
            "movq xmm6, {in_xmm6}",
            "sub rsp, 0x20",
            "call {target}",
            "add rsp, 0x20",
            "movq {out_xmm6}, xmm6",
            in_xmm6 = in(reg) expected_xmm6,
            target = in(reg) pid_addr,
            inout("rdi") out_rdi,
            inout("rsi") out_rsi,
            out_xmm6 = lateout(reg) out_xmm6,
            lateout("rax") out_pid,
            out("rcx") _,
            out("rdx") _,
            out("r8") _,
            out("r9") _,
            out("r10") _,
            out("r11") _,
            out("xmm0") _,
            out("xmm1") _,
            out("xmm2") _,
            out("xmm3") _,
            out("xmm4") _,
            out("xmm5") _,
            out("xmm6") _,
        );
    }
    assert_eq!(out_pid as u32, std::process::id());
    assert_eq!(out_rdi, expected_rdi, "Win64 tracing stub clobbered RDI");
    assert_eq!(out_rsi, expected_rsi, "Win64 tracing stub clobbered RSI");
    assert_eq!(out_xmm6, expected_xmm6, "Win64 tracing stub clobbered XMM6");
}

#[test]
fn wave8a_xbox_xmem_placeholder_split_carve_and_physical_mapping() {
    use vk_linux_hle::abi::{
        MEM_COALESCE_PLACEHOLDERS, MEM_PHYSICAL, MEM_PRESERVE_PLACEHOLDER,
        MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_GRAPHICS_MASK,
    };
    use vk_linux_hle::{
        ERROR_INVALID_PARAMETER, FALSE, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE, MEM_RESERVE,
        PAGE_EXECUTE_READWRITE, PAGE_READWRITE, TRUE, kernelbase, xmem,
    };

    let host = HleHostState::new();
    let _active = host.activate();

    // 1. Reserve a 4 MiB placeholder via 5-arg Xbox ABI and verify 40-bit VA aperture `[8 GiB, 1 TiB)`.
    let total_size: usize = 4 * 1024 * 1024;
    let split_size: usize = 2 * 1024 * 1024;
    // SAFETY: Valid 5-arg `XMemVirtualAllocXbox` placeholder reservation.
    let base = unsafe {
        xmem::XMemVirtualAllocXbox(
            ptr::null_mut(),
            total_size,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            0,
            PAGE_READWRITE | (0x0000_2000 & PAGE_GRAPHICS_MASK),
        )
    };
    assert!(!base.is_null(), "placeholder reservation must succeed");
    let base_va = base as u64;
    assert!(
        (8u64 * 1024 * 1024 * 1024..1024u64 * 1024 * 1024 * 1024).contains(&base_va),
        "Xbox XMem VA must lie inside 40-bit GPU aperture, got 0x{base_va:x}"
    );

    // 2. Reject RWX even when combined with graphics bits.
    // SAFETY: Testing W^X rejection.
    let bad_rwx = unsafe {
        xmem::XMemVirtualAllocXbox(
            ptr::null_mut(),
            vk_os_pal::PAGE_GRANULARITY,
            MEM_RESERVE | MEM_COMMIT,
            0,
            PAGE_EXECUTE_READWRITE | (0x0000_2000 & PAGE_GRAPHICS_MASK),
        )
    };
    assert!(bad_rwx.is_null());
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

    // 3. Split the first 2 MiB placeholder with `VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`.
    assert_eq!(
        // SAFETY: Splitting the placeholder range owned by `base`.
        unsafe { kernelbase::VirtualFree(base, split_size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) },
        TRUE
    );

    // 4. Carve the split 2 MiB subrange with `MEM_REPLACE_PLACEHOLDER | MEM_PHYSICAL | MEM_RESERVE | MEM_COMMIT`.
    // SAFETY: Replacing placeholder subrange at `base`.
    let carved = unsafe {
        xmem::XMemVirtualAllocXbox(
            base,
            split_size,
            MEM_RESERVE | MEM_COMMIT | MEM_PHYSICAL | MEM_REPLACE_PLACEHOLDER,
            0,
            PAGE_READWRITE | (0x0000_2000 & PAGE_GRAPHICS_MASK),
        )
    };
    assert_eq!(carved, base);

    // 5. Allocate 32 physical 64 KiB pages (2 MiB) via 3-arg Xbox ABI and map + read/write + unmap.
    let mut page_count: usize = split_size / vk_os_pal::PAGE_GRANULARITY;
    let mut pages = vec![0u64; page_count];
    assert_eq!(
        // SAFETY: Valid `page_count_inout` and `page_array_out`.
        unsafe { xmem::XMemAllocatePhysicalPagesXbox(0, &mut page_count, pages.as_mut_ptr()) },
        TRUE
    );
    assert_eq!(page_count, split_size / vk_os_pal::PAGE_GRANULARITY);
    assert!(pages.iter().all(|&p| p != 0));

    assert_eq!(
        // SAFETY: Mapping allocated physical pages into the carved physical region.
        unsafe { xmem::XMemMapPhysicalPagesXbox(carved, page_count, pages.as_ptr()) },
        carved
    );
    // SAFETY: First 8 bytes of mapped 2 MiB physical region are writable.
    unsafe {
        ptr::write_volatile(carved.cast::<u64>(), 0xA5A5_5A5A_1234_5678);
        assert_eq!(ptr::read_volatile(carved.cast::<u64>()), 0xA5A5_5A5A_1234_5678);
    }

    // 6. `page_array == NULL` unmaps cleanly, and `VirtualFree(MEM_RELEASE)` + coalesce succeeds.
    assert_eq!(
        // SAFETY: NULL `page_array` is the Xbox unmap convention.
        unsafe { xmem::XMemMapPhysicalPagesXbox(carved, page_count, ptr::null()) },
        carved
    );
    assert_eq!(
        // SAFETY: `MEM_COALESCE_PLACEHOLDERS` accepted cleanly before final release.
        unsafe {
            kernelbase::VirtualFree(base, total_size, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)
        },
        TRUE
    );
    // SAFETY: Releases the full placeholder reservation.
    assert_eq!(unsafe { kernelbase::VirtualFree(base, 0, MEM_RELEASE) }, TRUE);

    // 7. 2 MiB alignment for `MEM_LARGE_PAGES` without `MEM_PHYSICAL`.
    // SAFETY: Valid 2 MiB large-page allocation.
    let lp = unsafe {
        xmem::XMemVirtualAllocXbox(
            ptr::null_mut(),
            2 * 1024 * 1024,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            0,
            PAGE_READWRITE,
        )
    };
    assert!(!lp.is_null());
    assert_eq!((lp as usize) % (2 * 1024 * 1024), 0, "MEM_LARGE_PAGES must be 2 MiB aligned");
    // SAFETY: Releases the 2 MiB large-page allocation via `VirtualFree` fallback into `xmem_virtual`.
    assert_eq!(unsafe { kernelbase::VirtualFree(lp, 0, MEM_RELEASE) }, TRUE);
    // SAFETY: Null base must fail cleanly.
    assert_eq!(unsafe { kernelbase::VirtualFree(ptr::null_mut(), 0, MEM_RELEASE) }, FALSE);
}

#[test]
fn wave8a_xgameruntime_api_and_positioned_overlapped_readfile() {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};
    use vk_d3d12x::types::Guid;
    use vk_linux_hle::{
        FALSE, GENERIC_READ, INVALID_HANDLE_VALUE, OPEN_EXISTING, S_OK, TRUE, WAIT_OBJECT_0,
        kernelbase, xgameruntime_api,
    };

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("leonida_w8a_ov_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp vfs dir");
    fs::write(dir.join("data.bin"), b"ABCDEFGHIJKLMNOP").expect("write data.bin");

    let host = HleHostState::with_vfs_root(&dir).expect("sandboxed vfs");
    let _active = host.activate();

    // 1. Exercise offline `xgameruntime_api` lifecycle & version queries.
    assert_eq!(xgameruntime_api::InitializeApiImpl(10002, 7901), S_OK);
    assert_eq!(xgameruntime_api::InitializeApiImplEx(10002, 7901, 1), S_OK);
    assert_eq!(
        xgameruntime_api::InitializeApiImplEx2(10002, 7901, 2, ptr::null()),
        S_OK
    );
    let mut v1 = 0u64;
    let mut v2 = 0u64;
    // SAFETY: Valid writable out-pointers.
    assert_eq!(unsafe { xgameruntime_api::GetApiVersionImpl(&mut v1, &mut v2) }, S_OK);
    assert_ne!(v1, 0);
    assert_eq!(v1, v2);
    let mut iface: *mut c_void = ptr::dangling_mut();
    let fake_guid = Guid::new(0x1111_1111, 0x2222, 0x3333, [0x44; 8]);
    // SAFETY: Valid GUID pointers and out-pointer.
    let q_hr = unsafe {
        xgameruntime_api::QueryApiImpl(&fake_guid, &fake_guid, &mut iface)
    };
    assert!(q_hr < 0, "unknown runtime class must return failure HRESULT");
    assert!(iface.is_null(), "QueryApiImpl must zero out-pointer on failure");
    // SAFETY: NUL-terminated ASCII message.
    assert_eq!(unsafe { xgameruntime_api::XErrorReport(0, c"offline probe".as_ptr().cast()) }, S_OK);
    assert_eq!(xgameruntime_api::UninitializeApiImpl(), S_OK);

    // 2. Positioned `OVERLAPPED` `ReadFile` with `hEvent` signaling + `GetOverlappedResult(Ex)`.
    let wide: Vec<u16> = "data.bin\0".encode_utf16().collect();
    // SAFETY: Valid UTF-16 path.
    let fh = unsafe {
        kernelbase::CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            1,
            ptr::null(),
            OPEN_EXISTING,
            0x4000_0000, // FILE_FLAG_OVERLAPPED
            0,
        )
    };
    assert_ne!(fh, INVALID_HANDLE_VALUE);

    // SAFETY: Valid manual-reset unsignaled event.
    let ev = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
    assert_ne!(ev, 0);

    let mut ov = kernelbase::Overlapped {
        offset: 4,
        h_event: ev,
        ..kernelbase::Overlapped::default()
    };
    let mut buf = [0u8; 6];
    let mut n_read = 0u32;
    assert_eq!(
        // SAFETY: Valid buffer, `n_read`, and aligned `Overlapped`.
        unsafe {
            kernelbase::ReadFile(
                fh,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut n_read,
                (&mut ov as *mut kernelbase::Overlapped).cast::<c_void>(),
            )
        },
        TRUE
    );
    assert_eq!(n_read, 6);
    assert_eq!(&buf, b"EFGHIJ");
    assert_eq!(ov.internal, 0);
    assert_eq!(ov.internal_high, 6);
    assert_eq!(kernelbase::WaitForSingleObject(ev, 0), WAIT_OBJECT_0);

    let mut ov_bytes = 0u32;
    assert_eq!(
        // SAFETY: Valid `Overlapped` and writable out-pointer.
        unsafe {
            kernelbase::GetOverlappedResult(
                fh,
                (&ov as *const kernelbase::Overlapped).cast::<c_void>(),
                &mut ov_bytes,
                TRUE,
            )
        },
        TRUE
    );
    assert_eq!(ov_bytes, 6);
    ov_bytes = 0;
    assert_eq!(
        // SAFETY: Valid `Overlapped` and writable out-pointer.
        unsafe {
            kernelbase::GetOverlappedResultEx(
                fh,
                (&ov as *const kernelbase::Overlapped).cast::<c_void>(),
                &mut ov_bytes,
                0,
                FALSE,
            )
        },
        TRUE
    );
    assert_eq!(ov_bytes, 6);

    // Sequential cursor must still be at offset 0.
    let mut seq = [0u8; 4];
    assert_eq!(
        // SAFETY: Valid synchronous read at sequential cursor 0.
        unsafe { kernelbase::ReadFile(fh, seq.as_mut_ptr(), 4, &mut n_read, ptr::null_mut()) },
        TRUE
    );
    assert_eq!(&seq, b"ABCD");

    // Overflowing `OVERLAPPED` offset near `u64::MAX` must fail cleanly with ERROR_INVALID_PARAMETER.
    let mut ov_overflow = kernelbase::Overlapped {
        offset: u32::MAX,
        offset_high: u32::MAX,
        ..kernelbase::Overlapped::default()
    };
    assert_eq!(
        // SAFETY: Testing offset+len overflow rejection before any I/O.
        unsafe {
            kernelbase::ReadFile(
                fh,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut n_read,
                (&mut ov_overflow as *mut kernelbase::Overlapped).cast::<c_void>(),
            )
        },
        FALSE
    );
    assert_eq!(kernelbase::GetLastError(), vk_linux_hle::ERROR_INVALID_PARAMETER);

    assert_eq!(kernelbase::CloseHandle(ev), TRUE);
    assert_eq!(kernelbase::CloseHandle(fh), TRUE);
    let _ = fs::remove_dir_all(&dir);
}

static CHILD_PEB_HEAP: AtomicU64 = AtomicU64::new(0);
static CHILD_PEB_LDR: AtomicU64 = AtomicU64::new(0);

unsafe extern "win64" fn child_thread_peb_and_trap_entry(_param: *mut c_void) -> u32 {
    let peb: u64;
    // SAFETY: `CreateThread` installed a live Win64 TEB in `GS` pointing to `PEB` at `gs:[0x60]`.
    unsafe {
        core::arch::asm!("mov {}, gs:[0x60]", out(reg) peb, options(nostack, readonly));
    }
    if peb != 0 {
        // SAFETY: `PEB.Ldr` is at `+0x18` and `PEB.ProcessHeap` is at `+0x30`.
        unsafe {
            CHILD_PEB_LDR.store(ptr::read_volatile((peb + 0x18) as *const u64), Ordering::Release);
            CHILD_PEB_HEAP.store(ptr::read_volatile((peb + 0x30) as *const u64), Ordering::Release);
        }
    }
    let recovered: u64;
    // SAFETY: `int3` triggers `SIGTRAP` on the spawned thread's `SigAltStackGuard`; `test_veh_handler`
    // advances RIP +1 and returns `0x55AA_1234_5678_9ABC` in `RAX`.
    unsafe {
        core::arch::asm!("xor rax, rax", "int3", out("rax") recovered, options(nostack));
    }
    if recovered == 0x55AA_1234_5678_9ABC {
        77
    } else {
        1
    }
}

#[test]
fn wave8a_spawned_guest_thread_has_peb_heap_ldr_and_trap_altstack() {
    use vk_linux_hle::{INFINITE, TRUE, WAIT_OBJECT_0, kernelbase, threads};
    use vk_linux_loader::{MapOptions, PeImageSet, SyntheticPeBuilder};

    let _guard = TRAP_BRIDGE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    CHILD_PEB_HEAP.store(0, Ordering::SeqCst);
    CHILD_PEB_LDR.store(0, Ordering::SeqCst);

    let mut pe_b = SyntheticPeBuilder::new();
    pe_b.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let built = pe_b.build();
    let resolver = LinuxHleResolver::new();
    let mut image_set = PeImageSet::new();
    image_set
        .load_main("child_probe.exe", &built.bytes, &resolver, MapOptions::default())
        .expect("load synthetic main PE");
    let expected_ldr = image_set.peb_ldr_addr();
    assert_ne!(expected_ldr, 0);

    let host = HleHostState::new();
    host.register_image_set(&image_set);
    let _active = host.activate();
    let _bridge = host
        .install_guest_trap_bridge()
        .expect("install_guest_trap_bridge must succeed");
    let veh = AddVectoredExceptionHandler(1, test_veh_handler as *const () as *const c_void);
    assert!(!veh.is_null());

    let mut tid = 0u32;
    // SAFETY: `child_thread_peb_and_trap_entry` is an `extern "win64"` thread entry function.
    let th = unsafe {
        threads::CreateThread(
            ptr::null(),
            0,
            child_thread_peb_and_trap_entry as *const () as *const c_void,
            ptr::null_mut(),
            0,
            &mut tid,
        )
    };
    assert_ne!(th, 0);
    assert_eq!(kernelbase::WaitForSingleObject(th, INFINITE), WAIT_OBJECT_0);

    let mut exit_code = 0u32;
    // SAFETY: Valid writable out-pointer.
    assert_eq!(unsafe { threads::GetExitCodeThread(th, &mut exit_code) }, TRUE);
    assert_eq!(exit_code, 77, "spawned thread VEH int3 recovery must return 77");
    assert_ne!(CHILD_PEB_HEAP.load(Ordering::Acquire), 0, "child thread PEB.ProcessHeap must be non-null");
    assert_eq!(CHILD_PEB_LDR.load(Ordering::Acquire), expected_ldr, "child thread PEB.Ldr must match host");

    assert_eq!(kernelbase::CloseHandle(th), TRUE);
    assert_eq!(RemoveVectoredExceptionHandler(veh), 1);
}

#[test]
fn wave8a_trap_multi_dynamic_pdata_no_shadowing_and_corrupt_rsp_safety() {
    let host = HleHostState::new();
    let _active = host.activate();

    // Allocate two separate 4 KiB pages (`lower_page < higher_page`) to verify dynamic `.pdata`
    // tables neither shadow earlier tables sharing the same base NOR let a lower-base table
    // registered later shadow a higher-base table.
    // SAFETY: Private 8 KiB anonymous mapping owned solely by this test.
    let region = unsafe {
        libc::mmap(
            ptr::null_mut(),
            8192,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(region, libc::MAP_FAILED);
    let lower_base = region as u64;
    let higher_base = lower_base + 4096;

    let unw_hdr: [u8; 4] = [1 | (UNW_FLAG_EHANDLER << 3), 0, 0, 0];
    let handler_rva: u32 = 0x0100;
    let unwind_info_rva: u32 = 0x0040;
    let fn_addr = test_seh_language_handler as *const () as u64;
    let mut tramp = [0u8; 12];
    tramp[0] = 0x48;
    tramp[1] = 0xB8;
    tramp[2..10].copy_from_slice(&fn_addr.to_le_bytes());
    tramp[10] = 0xFF;
    tramp[11] = 0xE0;

    // SAFETY: Populate identical `UNWIND_INFO` + trampoline on both pages and flip to W^X RX.
    unsafe {
        for page_off in [0usize, 4096usize] {
            let p = (region as *mut u8).add(page_off);
            ptr::copy_nonoverlapping(unw_hdr.as_ptr(), p.add(unwind_info_rva as usize), 4);
            ptr::copy_nonoverlapping(
                handler_rva.to_le_bytes().as_ptr(),
                p.add(unwind_info_rva as usize + 4),
                4,
            );
            ptr::copy_nonoverlapping(tramp.as_ptr(), p.add(handler_rva as usize), tramp.len());
        }
        assert_eq!(libc::mprotect(region, 8192, libc::PROT_READ | libc::PROT_EXEC), 0);
    }

    // 1. Register two tables at `higher_base` with disjoint RVA ranges (`0x200..0x300` and `0x400..0x500`).
    let rf_hi_a = RuntimeFunction {
        begin_rva: 0x0200,
        end_rva: 0x0300,
        unwind_info_rva,
    };
    let rf_hi_b = RuntimeFunction {
        begin_rva: 0x0400,
        end_rva: 0x0500,
        unwind_info_rva,
    };
    // 2. Register a table at `lower_base` AFTER `higher_base` (`lower_base < higher_base <= pc`),
    //    which previously shadowed `higher_base` when `lookup_pdata_signal_safe` broke on first match!
    let rf_lo = RuntimeFunction {
        begin_rva: 0x0200,
        end_rva: 0x0300,
        unwind_info_rva,
    };
    // SAFETY: All `RuntimeFunction` pointers are valid for copy by `RtlAddFunctionTable`.
    unsafe {
        assert_eq!(vk_linux_hle::ntdll::RtlAddFunctionTable(&rf_hi_a, 1, higher_base), 1);
        assert_eq!(vk_linux_hle::ntdll::RtlAddFunctionTable(&rf_hi_b, 1, higher_base), 1);
        assert_eq!(vk_linux_hle::ntdll::RtlAddFunctionTable(&rf_lo, 1, lower_base), 1);
    }

    let mut fake_stack = [0u64; 8];
    let fake_rsp = fake_stack.as_mut_ptr() as u64;
    SEH_MODE.store(2, Ordering::Release); // Exercises lock-free `RtlUnwindEx` inside trap!

    // PC in `rf_hi_a` (earlier same-base table AND higher-base than `rf_lo`) MUST still match & unwind!
    let mut trap_a = GuestTrapContext {
        exception_code: STATUS_ACCESS_VIOLATION,
        signal_number: libc::SIGSEGV,
        fault_rip: higher_base + 0x0210,
        fault_addr: 0x4242,
        rsp: fake_rsp,
        rip: higher_base + 0x0210,
        ..GuestTrapContext::default()
    };
    assert_eq!(host.dispatch_synthetic_trap(&mut trap_a), GuestTrapAction::Continue);
    assert_eq!(trap_a.rip, 0x0000_0001_4000_7777);

    // PC in `rf_hi_b` (second same-base table) MUST also match & unwind!
    let mut trap_b = GuestTrapContext {
        exception_code: STATUS_ACCESS_VIOLATION,
        signal_number: libc::SIGSEGV,
        fault_rip: higher_base + 0x0410,
        fault_addr: 0x4343,
        rsp: fake_rsp,
        rip: higher_base + 0x0410,
        ..GuestTrapContext::default()
    };
    assert_eq!(host.dispatch_synthetic_trap(&mut trap_b), GuestTrapAction::Continue);
    assert_eq!(trap_b.rip, 0x0000_0001_4000_7777);

    // Unhandled trap with a corrupted non-canonical `RSP` MUST NOT double-fault inside unwind!
    SEH_MODE.store(0, Ordering::Release);
    let mut trap_bad_rsp = GuestTrapContext {
        exception_code: STATUS_BREAKPOINT,
        signal_number: libc::SIGTRAP,
        fault_rip: higher_base + 0x0210,
        rsp: 0xDEAD_BEEF_DEAD_BEEF,
        rip: higher_base + 0x0210,
        ..GuestTrapContext::default()
    };
    assert_eq!(host.dispatch_synthetic_trap(&mut trap_bad_rsp), GuestTrapAction::Unhandled);

    // SAFETY: Unmaps the private 8 KiB test region allocated above.
    unsafe {
        let _ = libc::munmap(region, 8192);
    }
}

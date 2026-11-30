//! Windows x86-64 SEH / VEH ABI structures, constants, compile-time layout assertions, and
//! [`VehRegistry`] backing [`crate::seh_unwind`].

use std::cell::Cell;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

use vk_linux_loader::RuntimeFunction;

/// VEH return value: resume execution at the (possibly updated) context.
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
/// VEH return value: continue searching subsequent handlers.
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// SEH filter / disposition: execute handler.
pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;

/// `EXCEPTION_DISPOSITION::ExceptionContinueExecution` (`0`).
pub const DISPOSITION_CONTINUE_EXECUTION: i32 = 0;
/// `EXCEPTION_DISPOSITION::ExceptionContinueSearch` (`1`).
pub const DISPOSITION_CONTINUE_SEARCH: i32 = 1;
/// `EXCEPTION_DISPOSITION::ExceptionNestedException` (`2`).
pub const DISPOSITION_NESTED_EXCEPTION: i32 = 2;
/// `EXCEPTION_DISPOSITION::ExceptionCollidedUnwind` (`3`).
pub const DISPOSITION_COLLIDED_UNWIND: i32 = 3;

/// `EXCEPTION_RECORD::ExceptionFlags` bits.
pub const EXCEPTION_NONCONTINUABLE: u32 = 0x01;
pub const EXCEPTION_UNWINDING: u32 = 0x02;
pub const EXCEPTION_EXIT_UNWIND: u32 = 0x04;
pub const EXCEPTION_TARGET_UNWIND: u32 = 0x20;
pub const EXCEPTION_MAXIMUM_PARAMETERS: usize = 15;

/// `CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER`.
pub const CONTEXT_AMD64_FULL: u32 = 0x0010_000B;

/// `UNWIND_INFO` flag bits.
pub const UNW_FLAG_NHANDLER: u8 = 0x00;
pub const UNW_FLAG_EHANDLER: u8 = 0x01;
pub const UNW_FLAG_UHANDLER: u8 = 0x02;
pub const UNW_FLAG_CHAININFO: u8 = 0x04;

/// x64 PE `UNWIND_CODE` opcodes.
pub const UWOP_PUSH_NONVOL: u8 = 0;
pub const UWOP_ALLOC_LARGE: u8 = 1;
pub const UWOP_ALLOC_SMALL: u8 = 2;
pub const UWOP_SET_FPREG: u8 = 3;
pub const UWOP_SAVE_NONVOL: u8 = 4;
pub const UWOP_SAVE_NONVOL_FAR: u8 = 5;
pub const UWOP_EPILOG: u8 = 6;
pub const UWOP_SPARE_CODE: u8 = 7;
pub const UWOP_SAVE_XMM128: u8 = 8;
pub const UWOP_SAVE_XMM128_FAR: u8 = 9;
pub const UWOP_PUSH_MACHFRAME: u8 = 10;

/// Windows x86-64 `EXCEPTION_RECORD` (152 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_record: *mut ExceptionRecord,
    pub exception_address: *mut c_void,
    pub number_parameters: u32,
    pub _pad: u32,
    pub exception_information: [usize; EXCEPTION_MAXIMUM_PARAMETERS],
}

impl Default for ExceptionRecord {
    fn default() -> Self {
        Self {
            exception_code: 0,
            exception_flags: 0,
            exception_record: ptr::null_mut(),
            exception_address: ptr::null_mut(),
            number_parameters: 0,
            _pad: 0,
            exception_information: [0; EXCEPTION_MAXIMUM_PARAMETERS],
        }
    }
}

/// 128-bit XMM register storage (`M128A`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct M128A {
    pub low: u64,
    pub high: i64,
}

/// Windows x86-64 `CONTEXT` (1232 bytes, 16-byte aligned).
///
/// General-purpose registers `gprs[0..16]` follow the exact Windows/x64 unwind index order:
/// `0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8..=15=R8..=R15`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Context {
    pub p_home: [u64; 6],
    pub context_flags: u32,
    pub mx_csr: u32,
    pub seg_cs: u16,
    pub seg_ds: u16,
    pub seg_es: u16,
    pub seg_fs: u16,
    pub seg_gs: u16,
    pub seg_ss: u16,
    pub eflags: u32,
    pub dr: [u64; 6],
    /// `[RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15]`.
    pub gprs: [u64; 16],
    pub rip: u64,
    pub flt_header: [u8; 160],
    pub xmm: [M128A; 16],
    pub tail: [u8; 560],
}

impl Default for Context {
    fn default() -> Self {
        Self {
            p_home: [0; 6],
            context_flags: 0,
            mx_csr: 0x1F80,
            seg_cs: 0,
            seg_ds: 0,
            seg_es: 0,
            seg_fs: 0,
            seg_gs: 0,
            seg_ss: 0,
            eflags: 0,
            dr: [0; 6],
            gprs: [0; 16],
            rip: 0,
            flt_header: [0; 160],
            xmm: [M128A::default(); 16],
            tail: [0; 560],
        }
    }
}

impl Context {
    /// Register index for `RSP` in [`Self::gprs`].
    pub const REG_RSP: usize = 4;
    /// Register index for `RBP` in [`Self::gprs`].
    pub const REG_RBP: usize = 5;
    /// Register index for `RAX` in [`Self::gprs`].
    pub const REG_RAX: usize = 0;

    #[inline]
    pub fn rsp(&self) -> u64 {
        self.gprs[Self::REG_RSP]
    }

    #[inline]
    pub fn set_rsp(&mut self, val: u64) {
        self.gprs[Self::REG_RSP] = val;
    }

    #[inline]
    pub fn rbp(&self) -> u64 {
        self.gprs[Self::REG_RBP]
    }
}

/// Windows x86-64 `EXCEPTION_POINTERS` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExceptionPointers {
    pub exception_record: *mut ExceptionRecord,
    pub context_record: *mut Context,
}

/// Windows x86-64 `KNONVOLATILE_CONTEXT_POINTERS` (256 bytes: 16 XMM ptrs + 16 GPR ptrs).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KNonvolatileContextPointers {
    pub floating_context: [*mut M128A; 16],
    pub integer_context: [*mut u64; 16],
}

impl Default for KNonvolatileContextPointers {
    fn default() -> Self {
        Self {
            floating_context: [ptr::null_mut(); 16],
            integer_context: [ptr::null_mut(); 16],
        }
    }
}

/// Windows x86-64 `DISPATCHER_CONTEXT` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DispatcherContext {
    pub control_pc: u64,
    pub image_base: u64,
    pub function_entry: *const RuntimeFunction,
    pub establisher_frame: u64,
    pub target_ip: u64,
    pub context_record: *mut Context,
    pub language_handler: *const c_void,
    pub handler_data: *mut c_void,
    pub history_table: *mut c_void,
    pub scope_index: u32,
    pub fill0: u32,
}

const _: () = {
    assert!(size_of::<ExceptionRecord>() == 152);
    assert!(offset_of!(ExceptionRecord, exception_address) == 0x10);
    assert!(offset_of!(ExceptionRecord, exception_information) == 0x20);
    assert!(size_of::<Context>() == 1232);
    assert!(align_of::<Context>() == 16);
    assert!(offset_of!(Context, context_flags) == 0x30);
    assert!(offset_of!(Context, eflags) == 0x44);
    assert!(offset_of!(Context, gprs) == 0x78);
    assert!(offset_of!(Context, rip) == 0xF8);
    assert!(offset_of!(Context, xmm) == 0x1A0);
    assert!(size_of::<KNonvolatileContextPointers>() == 256);
    assert!(size_of::<DispatcherContext>() == 80);
};

/// Ordered Vectored Exception Handler (VEH) registry owned by [`crate::host_state::HleHostState`].
pub struct VehRegistry {
    next_handle: usize,
    handlers: Vec<(usize, usize)>,
}

impl VehRegistry {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 0x0040_0001,
            handlers: Vec::new(),
        }
    }

    pub(crate) fn add(&mut self, first: bool, handler_addr: usize) -> usize {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(1);
        if first {
            self.handlers.insert(0, (handle, handler_addr));
        } else {
            self.handlers.push((handle, handler_addr));
        }
        handle
    }

    pub(crate) fn remove(&mut self, handle: usize) -> bool {
        let before = self.handlers.len();
        self.handlers.retain(|&(h, _)| h != handle);
        self.handlers.len() < before
    }

    pub(crate) fn snapshot(&self) -> Vec<usize> {
        self.handlers.iter().map(|&(_, addr)| addr).collect()
    }
}

const MAX_SEH_RECURSION: u32 = 32;

thread_local! {
    static SEH_RECURSION_DEPTH: Cell<u32> = const { Cell::new(0) };
}

pub(crate) struct SehDepthGuard;

impl SehDepthGuard {
    pub(crate) fn try_enter() -> Option<Self> {
        SEH_RECURSION_DEPTH
            .try_with(|d| {
                let cur = d.get();
                if cur >= MAX_SEH_RECURSION {
                    None
                } else {
                    d.set(cur + 1);
                    Some(Self)
                }
            })
            .ok()
            .flatten()
    }
}

impl Drop for SehDepthGuard {
    fn drop(&mut self) {
        let _ = SEH_RECURSION_DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Returns `true` when `[addr, addr + len)` is a valid canonical user-space address range above
/// the 64 KiB null-guard region (`[0x1_0000, 0x0000_8000_0000_0000)`).
#[inline]
pub(crate) fn is_canonical_user_addr(addr: u64, len: u64) -> bool {
    addr >= 0x1_0000
        && (addr >> 47) == 0
        && addr
            .checked_add(len)
            .is_some_and(|end| end >= addr && (end >> 47) == 0)
}

/// Async-signal-safe lookup of the active Win64 TEB `[StackLimit, StackBase)` via `ARCH_GET_GS`
/// (returns `None` when no guest TEB is installed in `GS` or bounds are unpopulated).
#[inline]
pub(crate) fn current_teb_stack_bounds_signal_safe() -> Option<(u64, u64)> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        const ARCH_GET_GS: libc::c_int = 0x1004;
        let mut gs_base: u64 = 0;
        // SAFETY: Preserves thread-local `errno` across the raw `SYS_arch_prctl(ARCH_GET_GS)`
        // syscall so signal handlers remain strictly async-signal-safe.
        let rc = unsafe {
            let errno_ptr = libc::__errno_location();
            let saved = *errno_ptr;
            let r = libc::syscall(
                libc::SYS_arch_prctl,
                ARCH_GET_GS,
                (&mut gs_base as *mut u64).cast::<c_void>(),
            );
            *errno_ptr = saved;
            r
        };
        if rc != 0 || !is_canonical_user_addr(gs_base, 0x38) {
            return None;
        }
        // SAFETY: `gs_base` is a live canonical `GuestTeb` installed by `ScopedGuestGs`; verify
        // `NtTib.Self` (`+0x30`) matches `gs_base` before trusting `StackBase`/`StackLimit`.
        let (self_ptr, stack_base, stack_limit) = unsafe {
            (
                std::ptr::read_volatile((gs_base + 0x30) as *const u64),
                std::ptr::read_volatile((gs_base + 0x08) as *const u64),
                std::ptr::read_volatile((gs_base + 0x10) as *const u64),
            )
        };
        if self_ptr == gs_base
            && is_canonical_user_addr(stack_limit, 8)
            && stack_base > stack_limit
            && (stack_base >> 47) == 0
        {
            return Some((stack_limit, stack_base));
        }
        None
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        None
    }
}

/// Reads an 8-byte value from guest stack address `addr` (validating canonical user-space bounds
/// and active Win64 TEB `[StackLimit, StackBase)` when installed).
///
/// # Safety
/// When valid, `addr` must point to 8 readable stack bytes.
#[inline]
pub(crate) unsafe fn read_stack_u64(addr: u64) -> Option<u64> {
    if !is_canonical_user_addr(addr, 8) {
        return None;
    }
    if let Some((stack_limit, stack_base)) = current_teb_stack_bounds_signal_safe()
        && (addr < stack_limit || addr.saturating_add(8) > stack_base)
    {
        return None;
    }
    let ptr = addr as *const u64;
    // SAFETY: Validated canonical user-space address (and within active TEB stack bounds).
    Some(unsafe { ptr.read_unaligned() })
}

pub(crate) fn check_rva_range(mapped_len: Option<usize>, rva: u64, bytes: usize) -> bool {
    let Some(end) = rva.checked_add(bytes as u64) else {
        return false;
    };
    match mapped_len {
        Some(len) => end <= len as u64,
        None => true,
    }
}

pub(crate) fn unwind_code_slots(op: u8, op_info: usize) -> usize {
    match op {
        UWOP_PUSH_NONVOL | UWOP_ALLOC_SMALL | UWOP_SET_FPREG | UWOP_EPILOG
        | UWOP_PUSH_MACHFRAME => 1,
        UWOP_ALLOC_LARGE => if op_info == 0 { 2 } else { 3 },
        UWOP_SAVE_NONVOL | UWOP_SAVE_XMM128 | UWOP_SPARE_CODE => 2,
        UWOP_SAVE_NONVOL_FAR | UWOP_SAVE_XMM128_FAR => 3,
        _ => 1,
    }
}

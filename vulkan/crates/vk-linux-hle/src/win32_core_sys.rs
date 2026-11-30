//! Native Linux x86-64 **`extern "win64"`** Win32 system info, wall clocks, module loader,
//! debug, SEH/stack helpers, memory free wrappers, AppModel notifications, and pipe shims.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::Ordering;
use std::time::SystemTime;

use crate::abi::{
    CURRENT_PROCESS_PSEUDO_HANDLE, ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND, ERROR_NOT_SUPPORTED, ERROR_SUCCESS, FALSE,
    MemoryBasicInformation, SystemInfo, TRUE, checked_mut, checked_slice_mut, checked_write,
    hle_ffi_guard, read_ascii_z, read_utf16_z,
};
use crate::host_state::{normalize_dll_name, with_active_host};
use crate::kernelbase::{GetModuleHandleW, VirtualQuery};
use crate::ntdll::GetSystemInfo;
use crate::seh_unwind::RtlUnwindEx;
use crate::win32_core_time::{
    SystemTimeWin32, filetime_u64_to_systemtime, system_time_to_filetime_u64, u64_to_filetime,
};
use crate::win32_fs_crt::FileTime;
use crate::win32_heap::{DEFAULT_PROCESS_HEAP_HANDLE, HeapFree};

const MAX_PATH_UNITS: usize = 4096;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

// ---- Time & System Info ----------------------------------------------------

/// `kernelbase!GetSystemTimeAsFileTime` (`extern "win64"`).
///
/// # Safety
/// `lp_ft` must be a valid aligned writable `*mut FileTime`.
pub unsafe extern "win64" fn GetSystemTimeAsFileTime(lp_ft: *mut FileTime) {
    hle_ffi_guard((), || {
        let ticks = system_time_to_filetime_u64(SystemTime::now());
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(lp_ft, u64_to_filetime(ticks)) };
    });
}

/// `kernelbase!GetSystemTimePreciseAsFileTime` (`extern "win64"`).
///
/// # Safety
/// `lp_ft` must be a valid aligned writable `*mut FileTime`.
pub unsafe extern "win64" fn GetSystemTimePreciseAsFileTime(lp_ft: *mut FileTime) {
    // SAFETY: Delegates directly to `GetSystemTimeAsFileTime`.
    unsafe { GetSystemTimeAsFileTime(lp_ft) };
}

/// `kernelbase!GetSystemTime` (`extern "win64"`).
///
/// # Safety
/// `lp_st` must be a valid aligned writable `*mut SystemTimeWin32`.
pub unsafe extern "win64" fn GetSystemTime(lp_st: *mut SystemTimeWin32) {
    hle_ffi_guard((), || {
        let ticks = system_time_to_filetime_u64(SystemTime::now());
        let st = filetime_u64_to_systemtime(ticks);
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(lp_st, st) };
    });
}

/// `kernelbase!GetLocalTime` (`extern "win64"`): deterministic UTC in offline HLE mode.
///
/// # Safety
/// `lp_st` must be a valid aligned writable `*mut SystemTimeWin32`.
pub unsafe extern "win64" fn GetLocalTime(lp_st: *mut SystemTimeWin32) {
    // SAFETY: Delegates to `GetSystemTime`.
    unsafe { GetSystemTime(lp_st) };
}

/// `kernelbase!GetTickCount64` (`extern "win64"`): monotonic milliseconds since process start.
pub extern "win64" fn GetTickCount64() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// `kernelbase!GetNativeSystemInfo` (`extern "win64"`).
///
/// # Safety
/// `lp_system_info` must be a valid aligned writable `*mut SystemInfo`.
pub unsafe extern "win64" fn GetNativeSystemInfo(lp_system_info: *mut SystemInfo) {
    // SAFETY: Delegates directly to `GetSystemInfo`.
    unsafe { GetSystemInfo(lp_system_info) };
}

/// Windows x64 `SYSTEM_LOGICAL_PROCESSOR_INFORMATION` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemLogicalProcessorInfo {
    pub processor_mask: usize,
    pub relationship: u32,
    pub _pad: u32,
    pub payload: [u64; 2],
}

const _: () = {
    assert!(size_of::<SystemLogicalProcessorInfo>() == 32);
};

/// `kernelbase!GetLogicalProcessorInformation` (`extern "win64"`).
///
/// # Safety
/// `return_length` must be aligned writable; `buffer`, when non-null, writable for `*return_length`.
pub unsafe extern "win64" fn GetLogicalProcessorInformation(
    buffer: *mut SystemLogicalProcessorInfo,
    return_length: *mut u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Validated non-null and aligned by `checked_mut`.
            let Some(len_ref) = (unsafe { checked_mut(return_length) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let cpus = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 64))
                .unwrap_or(8);
            let mut entries = Vec::with_capacity(cpus + 2);
            for i in 0..cpus {
                entries.push(SystemLogicalProcessorInfo {
                    processor_mask: 1usize << i,
                    relationship: 0, // RelationProcessorCore
                    _pad: 0,
                    payload: [0, 0],
                });
            }
            let all_mask = if cpus >= 64 {
                usize::MAX
            } else {
                (1usize << cpus) - 1
            };
            entries.push(SystemLogicalProcessorInfo {
                processor_mask: all_mask,
                relationship: 1, // RelationNumaNode
                _pad: 0,
                payload: [0, 0],
            });
            entries.push(SystemLogicalProcessorInfo {
                processor_mask: all_mask,
                relationship: 3, // RelationProcessorPackage
                _pad: 0,
                payload: [0, 0],
            });
            let needed = (entries.len() * size_of::<SystemLogicalProcessorInfo>()) as u32;
            if buffer.is_null() || *len_ref < needed {
                *len_ref = needed;
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return FALSE;
            }
            // SAFETY: Validated non-null, aligned, and `*len_ref >= needed`.
            let Some(dst) = (unsafe { checked_slice_mut(buffer, entries.len()) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            dst.copy_from_slice(&entries);
            *len_ref = needed;
            host.set_last_error(ERROR_SUCCESS);
            TRUE
        })
    })
}

// ---- Pointer Obfuscation, Strings, FormatMessageA --------------------------

/// `kernelbase!EncodePointer` (`extern "win64"`).
pub extern "win64" fn EncodePointer(ptr_val: *mut c_void) -> *mut c_void {
    let cookie = with_active_host(0x5A3C_96A5_1F2E_7D4B_usize, |h| {
        h.ext.lock().pointer_cookie.load(Ordering::Relaxed)
    });
    ((ptr_val as usize) ^ cookie).rotate_right(13) as *mut c_void
}

/// `kernelbase!DecodePointer` (`extern "win64"`).
pub extern "win64" fn DecodePointer(ptr_val: *mut c_void) -> *mut c_void {
    let cookie = with_active_host(0x5A3C_96A5_1F2E_7D4B_usize, |h| {
        h.ext.lock().pointer_cookie.load(Ordering::Relaxed)
    });
    ((ptr_val as usize).rotate_left(13) ^ cookie) as *mut c_void
}

/// `kernelbase!lstrcmpW` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be aligned NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn lstrcmpW(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: Delegates directly to `crt_wcscmp`.
    unsafe { crate::win32_crt::crt_wcscmp(a, b) }
}

/// `kernelbase!FormatMessageA` (`extern "win64"`).
///
/// # Safety
/// `lp_buffer` must be writable for `n_size` bytes when `FORMAT_MESSAGE_ALLOCATE_BUFFER` is unset.
pub unsafe extern "win64" fn FormatMessageA(
    dw_flags: u32,
    _lp_source: *const c_void,
    dw_message_id: u32,
    _dw_language_id: u32,
    lp_buffer: *mut u8,
    n_size: u32,
    _arguments: *const c_void,
) -> u32 {
    hle_ffi_guard(0, || {
        const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x0100;
        let msg = format!("Win32 error 0x{dw_message_id:08X}\r\n");
        let bytes = msg.as_bytes();
        if (dw_flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
            let out_ptr = lp_buffer.cast::<*mut u8>();
            if out_ptr.is_null() || !out_ptr.is_aligned() {
                with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
                return 0;
            }
            let mem = crate::win32_crt::crt_malloc(bytes.len() + 1).cast::<u8>();
            if mem.is_null() {
                return 0;
            }
            // SAFETY: `mem` was freshly allocated for `bytes.len() + 1` bytes and `out_ptr` validated.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), mem, bytes.len());
                mem.add(bytes.len()).write(0);
                checked_write(out_ptr, mem);
            }
            return bytes.len() as u32;
        }
        if lp_buffer.is_null() || n_size == 0 {
            return 0;
        }
        // SAFETY: Validated non-null and bounded.
        let Some(dst) = (unsafe { checked_slice_mut(lp_buffer, n_size as usize) }) else {
            return 0;
        };
        let copy_len = bytes.len().min((n_size as usize).saturating_sub(1));
        dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
        dst[copy_len] = 0;
        copy_len as u32
    })
}

// ---- Module Loader (`GetModuleHandle*`, `LoadLibrary*`, `FreeLibrary`) -----

fn is_builtin_hle_dll(norm: &str) -> bool {
    matches!(
        norm,
        "kernelbase"
            | "kernel32"
            | "ntdll"
            | "ucrtbase"
            | "vcruntime140"
            | "vcruntime140_1"
            | "msvcp140"
            | "advapi32"
            | "sechost"
            | "user32"
            | "ole32"
            | "combase"
            | "ws2_32"
            | "winhttp"
            | "bcrypt"
            | "bcryptprimitives"
            | "crypt32"
            | "mfplat"
            | "mfreadwrite"
            | "wer"
            | "xmem"
            | "d3d12"
            | "d3d12_x"
            | "d3d12_xs"
            | "dstorage"
            | "dstorage_xs"
            | "xgameruntime"
            | "gameinput"
            | "xaudio2_9"
            | "xaudio2_9redist"
            | "xinput1_4"
            | "xinput9_1_0"
            | "xinput1_3"
            | "xboxbvhbuilder"
    ) || norm.starts_with("api-ms-win-")
        || norm.starts_with("ext-ms-win-")
}

fn load_or_lookup_module(name: &str, register_if_hle: bool) -> usize {
    with_active_host(0, |host| {
        let norm = normalize_dll_name(name);
        let mut mods = host.modules.lock();
        if let Some(h) = mods.lookup_handle(&norm) {
            return h;
        }
        if register_if_hle && is_builtin_hle_dll(&norm) {
            return mods.register(&norm, None);
        }
        drop(mods);
        host.set_last_error(ERROR_MOD_NOT_FOUND);
        0
    })
}

/// `kernelbase!GetModuleHandleA` (`extern "win64"`).
///
/// # Safety
/// `lp_module_name` may be null or a valid NUL-terminated ASCII/UTF-8 DLL name.
pub unsafe extern "win64" fn GetModuleHandleA(lp_module_name: *const u8) -> usize {
    hle_ffi_guard(0, || {
        if lp_module_name.is_null() {
            return with_active_host(0, |h| h.modules.lock().main_module_handle());
        }
        // SAFETY: Bounded C string read.
        let Some(name) = (unsafe { read_ascii_z(lp_module_name, MAX_PATH_UNITS) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        };
        load_or_lookup_module(&name, true)
    })
}

/// `kernelbase!GetModuleHandleExW` (`extern "win64"`).
///
/// # Safety
/// `ph_module` must be aligned writable; `lp_module_name` depends on `dw_flags`.
pub unsafe extern "win64" fn GetModuleHandleExW(
    dw_flags: u32,
    lp_module_name: *const u16,
    ph_module: *mut usize,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        if ph_module.is_null() || !ph_module.is_aligned() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
            let addr = lp_module_name as usize;
            if addr == 0 {
                // SAFETY: Validated non-null and aligned above.
                unsafe { checked_write(ph_module, 0usize) };
                with_active_host((), |h| h.set_last_error(ERROR_MOD_NOT_FOUND));
                return FALSE;
            }
            let h = with_active_host(0, |host| {
                if let Some(tbl) = host.loaded_modules.lock().as_ref()
                    && let Some(m) = tbl.lookup_by_addr(addr)
                {
                    return m.mapped_base();
                }
                if let Some(meta) = host.main_module_meta.lock().as_ref()
                    && addr >= meta.mapped_base
                    && addr < meta.mapped_base.saturating_add(meta.mapped_len)
                {
                    return meta.mapped_base;
                }
                let pc64 = addr as u64;
                for entry in host.static_pdata.lock().iter() {
                    if let Some(d) = pc64.checked_sub(entry.base_address)
                        && (d as usize) < entry.mapped_len
                    {
                        return entry.base_address as usize;
                    }
                }
                0
            });
            // SAFETY: Validated non-null and aligned above.
            unsafe { checked_write(ph_module, h) };
            if h == 0 {
                with_active_host((), |host| host.set_last_error(ERROR_MOD_NOT_FOUND));
                return FALSE;
            }
            return TRUE;
        }
        // SAFETY: Delegates to `GetModuleHandleW`.
        let h = unsafe { GetModuleHandleW(lp_module_name) };
        // SAFETY: Validated non-null and aligned above.
        unsafe { checked_write(ph_module, h) };
        i32::from(h != 0)
    })
}

/// `kernelbase!LoadLibraryA` (`extern "win64"`).
///
/// # Safety
/// `lp_lib_name` must be a valid NUL-terminated ASCII/UTF-8 string.
pub unsafe extern "win64" fn LoadLibraryA(lp_lib_name: *const u8) -> usize {
    hle_ffi_guard(0, || {
        // SAFETY: Bounded C string read.
        let Some(name) = (unsafe { read_ascii_z(lp_lib_name, MAX_PATH_UNITS) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        };
        load_or_lookup_module(&name, true)
    })
}

/// `kernelbase!LoadLibraryExA` (`extern "win64"`).
///
/// # Safety
/// `lp_lib_name` must be a valid NUL-terminated ASCII/UTF-8 string.
pub unsafe extern "win64" fn LoadLibraryExA(
    lp_lib_name: *const u8,
    _h_file: usize,
    _dw_flags: u32,
) -> usize {
    // SAFETY: Delegates to `LoadLibraryA`.
    unsafe { LoadLibraryA(lp_lib_name) }
}

/// `kernelbase!LoadLibraryW` (`extern "win64"`).
///
/// # Safety
/// `lp_lib_name` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn LoadLibraryW(lp_lib_name: *const u16) -> usize {
    hle_ffi_guard(0, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(name) = (unsafe { read_utf16_z(lp_lib_name, MAX_PATH_UNITS) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        };
        load_or_lookup_module(&name, true)
    })
}

/// `kernelbase!LoadLibraryExW` (`extern "win64"`).
///
/// # Safety
/// `lp_lib_name` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn LoadLibraryExW(
    lp_lib_name: *const u16,
    _h_file: usize,
    _dw_flags: u32,
) -> usize {
    // SAFETY: Delegates to `LoadLibraryW`.
    unsafe { LoadLibraryW(lp_lib_name) }
}

/// `kernelbase!FreeLibrary` (`extern "win64"`).
pub extern "win64" fn FreeLibrary(h_lib: usize) -> i32 {
    i32::from(h_lib != 0)
}

/// `kernelbase!DisableThreadLibraryCalls` (`extern "win64"`).
pub extern "win64" fn DisableThreadLibraryCalls(h_lib: usize) -> i32 {
    i32::from(h_lib != 0)
}

// ---- Memory, Debug, SEH, WER, AppModel & Pipes -----------------------------

/// `kernelbase!GlobalFree` / `LocalFree` (`extern "win64"`).
///
/// # Safety
/// `h_mem` must be null or a pointer previously allocated on the default process heap.
pub unsafe extern "win64" fn GlobalFree(h_mem: *mut c_void) -> *mut c_void {
    if h_mem.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Delegates to `HeapFree` on the default process heap.
    let _ = unsafe { HeapFree(DEFAULT_PROCESS_HEAP_HANDLE, 0, h_mem) };
    ptr::null_mut()
}

/// `kernelbase!LocalFree` (`extern "win64"`).
///
/// # Safety
/// `h_mem` must be null or a pointer previously allocated on the default process heap.
pub unsafe extern "win64" fn LocalFree(h_mem: *mut c_void) -> *mut c_void {
    // SAFETY: Delegates directly to `GlobalFree`.
    unsafe { GlobalFree(h_mem) }
}

/// `kernelbase!VirtualQueryEx` (`extern "win64"`).
///
/// # Safety
/// `lp_buffer` must point to at least `dw_length` writable bytes.
pub unsafe extern "win64" fn VirtualQueryEx(
    h_process: usize,
    lp_address: *const c_void,
    lp_buffer: *mut MemoryBasicInformation,
    dw_length: usize,
) -> usize {
    if h_process != CURRENT_PROCESS_PSEUDO_HANDLE && h_process != 0 {
        with_active_host((), |h| h.set_last_error(ERROR_INVALID_HANDLE));
        return 0;
    }
    // SAFETY: Delegates to `VirtualQuery`.
    unsafe { VirtualQuery(lp_address, lp_buffer, dw_length) }
}

/// `kernelbase!IsDebuggerPresent` (`extern "win64"`): always returns `FALSE` (`0`).
pub extern "win64" fn IsDebuggerPresent() -> i32 {
    FALSE
}

/// `kernelbase!OutputDebugStringA` (`extern "win64"`).
///
/// # Safety
/// `lp_output_string` must be null or a valid NUL-terminated ASCII/UTF-8 string.
pub unsafe extern "win64" fn OutputDebugStringA(lp_output_string: *const u8) {
    hle_ffi_guard((), || {
        // SAFETY: Bounded C string read.
        if let Some(msg) = unsafe { read_ascii_z(lp_output_string, 8192) } {
            tracing::debug!(guest_debug = %msg, "OutputDebugStringA");
            with_active_host((), |host| host.ext.lock().debug_output.push(msg));
        }
    });
}

/// `kernelbase!OutputDebugStringW` (`extern "win64"`).
///
/// # Safety
/// `lp_output_string` must be null or a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn OutputDebugStringW(lp_output_string: *const u16) {
    hle_ffi_guard((), || {
        // SAFETY: Bounded UTF-16LE read.
        if let Some(msg) = unsafe { read_utf16_z(lp_output_string, 8192) } {
            tracing::debug!(guest_debug = %msg, "OutputDebugStringW");
            with_active_host((), |host| host.ext.lock().debug_output.push(msg));
        }
    });
}

/// `kernelbase!SetUnhandledExceptionFilter` (`extern "win64"`).
pub extern "win64" fn SetUnhandledExceptionFilter(filter: *const c_void) -> *const c_void {
    hle_ffi_guard(ptr::null(), || {
        with_active_host(ptr::null(), |host| {
            let mut ext = host.ext.lock();
            let prev = ext.unhandled_exception_filter;
            ext.unhandled_exception_filter = filter as usize;
            prev as *const c_void
        })
    })
}

/// `kernelbase!UnhandledExceptionFilter` (`extern "win64"`): invokes registered filter or returns `EXCEPTION_EXECUTE_HANDLER` (`1`).
///
/// # Safety
/// `exc_ptrs` must be null or a valid `EXCEPTION_POINTERS` pointer expected by the registered filter.
pub unsafe extern "win64" fn UnhandledExceptionFilter(exc_ptrs: *mut c_void) -> i32 {
    hle_ffi_guard(1, || {
        let filter = with_active_host(0, |h| h.ext.lock().unhandled_exception_filter);
        if filter == 0 {
            return 1;
        }
        let _frame = crate::threads::enter_host_frame();
        // SAFETY: Guest registered `LPTOP_LEVEL_EXCEPTION_FILTER` (`extern "win64" fn(*mut c_void) -> i32`).
        let f: unsafe extern "win64" fn(*mut c_void) -> i32 = unsafe { std::mem::transmute(filter) };
        // SAFETY: Invoking registered unhandled exception filter outside host locks.
        unsafe { f(exc_ptrs) }
    })
}

/// `kernelbase!WerRegisterFile` (`extern "win64"`): offline no-op returning `S_OK` (`0`).
pub extern "win64" fn WerRegisterFile(
    _pwz_file: *const u16,
    _reg_file_type: u32,
    _dw_flags: u32,
) -> i32 {
    0
}

/// `kernelbase!RtlCaptureStackBackTrace` (`extern "win64"`): returns 0 frames safely without UB.
///
/// # Safety
/// `back_trace_hash`, if non-null, must be aligned writable.
pub unsafe extern "win64" fn RtlCaptureStackBackTrace(
    _frames_to_skip: u32,
    _frames_to_capture: u32,
    _back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    // SAFETY: `checked_write` validates non-null and alignment.
    unsafe { checked_write(back_trace_hash, 0u32) };
    0
}

/// `kernelbase!RtlPcToFileHeader` (`extern "win64"`).
///
/// # Safety
/// `base_of_image` must be a valid aligned writable `*mut *mut c_void`.
pub unsafe extern "win64" fn RtlPcToFileHeader(
    pc_value: *const c_void,
    base_of_image: *mut *mut c_void,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        let pc = pc_value as usize;
        let base = with_active_host(0usize, |host| {
            if let Some(tbl) = host.loaded_modules.lock().as_ref()
                && let Some(m) = tbl.lookup_by_addr(pc)
            {
                return m.mapped_base();
            }
            if let Some(meta) = host.main_module_meta.lock().as_ref()
                && pc >= meta.mapped_base
                && pc < meta.mapped_base.saturating_add(meta.mapped_len)
            {
                return meta.mapped_base;
            }
            let pc64 = pc as u64;
            for entry in host.static_pdata.lock().iter() {
                if let Some(d) = pc64.checked_sub(entry.base_address)
                    && (d as usize) < entry.mapped_len
                {
                    return entry.base_address as usize;
                }
            }
            0
        });
        let base_ptr = base as *mut c_void;
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(base_of_image, base_ptr) };
        base_ptr
    })
}

/// `kernelbase!RtlUnwind` (`extern "win64"`): delegates directly to `RtlUnwindEx`.
///
/// # Safety
/// `exception_record` may be null or a valid writable `ExceptionRecord`.
pub unsafe extern "win64" fn RtlUnwind(
    target_frame: *mut c_void,
    target_ip: *mut c_void,
    exception_record: *mut crate::seh_unwind::ExceptionRecord,
    return_value: *mut c_void,
) {
    let mut ctx = crate::seh_unwind::Context::default();
    // SAFETY: Local 16-byte aligned `Context` passed to `RtlUnwindEx`.
    unsafe {
        RtlUnwindEx(
            target_frame,
            target_ip,
            exception_record,
            return_value,
            &mut ctx,
            ptr::null_mut(),
        );
    }
}

/// `kernelbase!RegisterAppStateChangeNotification` (`extern "win64"`).
///
/// # Safety
/// `routine` must be a valid `extern "win64" fn(u8, *mut c_void)` callback and `registration`
/// must be aligned writable.
pub unsafe extern "win64" fn RegisterAppStateChangeNotification(
    routine: *const c_void,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    hle_ffi_guard(ERROR_INVALID_PARAMETER, || {
        if registration.is_null() || !registration.is_aligned() {
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { registration.write(0) };
        if routine.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        with_active_host(ERROR_INVALID_PARAMETER, |host| {
            let mut ext = host.ext.lock();
            let cookie = ext.alloc_cookie();
            ext.app_state_notifications
                .push((cookie, routine as usize, context as usize));
            // SAFETY: Validated non-null and aligned above.
            unsafe { checked_write(registration, cookie) };
            ERROR_SUCCESS
        })
    })
}

/// `kernelbase!UnregisterAppStateChangeNotification` (`extern "win64"`).
pub extern "win64" fn UnregisterAppStateChangeNotification(registration: usize) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            host.ext
                .lock()
                .app_state_notifications
                .retain(|&(c, _, _)| c != registration);
        });
    });
}

/// `kernelbase!RegisterAppConstrainedChangeNotification` (`extern "win64"`).
///
/// # Safety
/// `routine` must be a valid `extern "win64" fn(u8, *mut c_void)` callback and `registration`
/// must be aligned writable.
pub unsafe extern "win64" fn RegisterAppConstrainedChangeNotification(
    routine: *const c_void,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    hle_ffi_guard(ERROR_INVALID_PARAMETER, || {
        if registration.is_null() || !registration.is_aligned() {
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { registration.write(0) };
        if routine.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        with_active_host(ERROR_INVALID_PARAMETER, |host| {
            let mut ext = host.ext.lock();
            let cookie = ext.alloc_cookie();
            ext.app_constrained_notifications
                .push((cookie, routine as usize, context as usize));
            // SAFETY: Validated non-null and aligned above.
            unsafe { checked_write(registration, cookie) };
            ERROR_SUCCESS
        })
    })
}

/// `kernelbase!UnregisterAppConstrainedChangeNotification` (`extern "win64"`).
pub extern "win64" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            host.ext
                .lock()
                .app_constrained_notifications
                .retain(|&(c, _, _)| c != registration);
        });
    });
}

/// Fires registered app constrained notifications (`constrained = 1`) followed by app state/suspend
/// notifications (`quiesced = 1`), strictly outside host locks, re-checking registration before
/// each invocation so re-entrant unregistration never invokes a freed context.
pub(crate) fn fire_app_shutdown_notifications_for_host(
    host: &crate::host_state::HleHostState,
) -> usize {
    let cookies: Vec<(bool, usize)> = {
        let ext = host.ext.lock();
        ext.app_constrained_notifications
            .iter()
            .map(|&(c, _, _)| (true, c))
            .chain(ext.app_state_notifications.iter().map(|&(c, _, _)| (false, c)))
            .collect()
    };
    if cookies.is_empty() {
        return 0;
    }
    let _frame = crate::threads::enter_host_frame();
    let mut fired = 0usize;
    for (is_constrained, cookie) in cookies {
        let target = {
            let ext = host.ext.lock();
            let list = if is_constrained {
                &ext.app_constrained_notifications
            } else {
                &ext.app_state_notifications
            };
            list.iter()
                .find(|&&(c, _, _)| c == cookie)
                .map(|&(_, r, ctx)| (r, ctx))
        };
        let Some((routine, context)) = target else {
            continue;
        };
        if routine == 0 {
            continue;
        }
        // SAFETY: Registered via `RegisterAppConstrainedChangeNotification` /
        // `RegisterAppStateChangeNotification` as `extern "win64" fn(u8, *mut c_void)`.
        let cb: unsafe extern "win64" fn(u8, *mut c_void) =
            unsafe { std::mem::transmute(routine) };
        // SAFETY: Invoking guest lifecycle callback outside all host locks under `HostFrameGuard`.
        unsafe { cb(1u8, context as *mut c_void) };
        fired += 1;
    }
    fired
}

/// `kernelbase!SetNamedPipeHandleState` (`extern "win64"`): offline unsupported stub.
pub extern "win64" fn SetNamedPipeHandleState(
    _h_pipe: usize,
    _lp_mode: *const u32,
    _lp_max_count: *const u32,
    _lp_timeout: *const u32,
) -> i32 {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    FALSE
}

/// `kernelbase!WaitNamedPipeW` (`extern "win64"`): offline unsupported stub.
pub extern "win64" fn WaitNamedPipeW(_lp_pipe_name: *const u16, _n_timeout: u32) -> i32 {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    FALSE
}

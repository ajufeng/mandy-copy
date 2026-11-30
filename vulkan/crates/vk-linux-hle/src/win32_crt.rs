//! Native Linux x86-64 **`extern "win64"`** UCRT / VCRuntime shims (`ucrtbase`,
//! `api-ms-win-crt-*`, `vcruntime140`) and strictly offline network stubs (`ws2_32`, `winhttp`).
//!
//! Zero online network traffic: every socket/HTTP API fails deterministically offline.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::abi::{
    ERROR_NOT_SUPPORTED, FALSE, TRUE, checked_mut, checked_slice, checked_write, hle_ffi_guard,
};
use crate::host_state::with_active_host;
use crate::threads::enter_host_frame;
use crate::win32_fs_crt::ExitProcess;
use crate::win32_heap::{DEFAULT_PROCESS_HEAP_HANDLE, HEAP_ZERO_MEMORY, HeapAlloc, HeapFree, HeapReAlloc, HeapSize};

// ---- UCRT Heap Wrappers ----------------------------------------------------

/// `ucrtbase!malloc` (`extern "win64"`).
pub extern "win64" fn crt_malloc(size: usize) -> *mut c_void {
    HeapAlloc(DEFAULT_PROCESS_HEAP_HANDLE, 0, size)
}

/// `ucrtbase!calloc` (`extern "win64"`).
pub extern "win64" fn crt_calloc(count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        return ptr::null_mut();
    };
    HeapAlloc(DEFAULT_PROCESS_HEAP_HANDLE, HEAP_ZERO_MEMORY, total)
}

/// `ucrtbase!realloc` (`extern "win64"`).
///
/// # Safety
/// `mem` must be null or a live pointer allocated by `crt_malloc`/`crt_calloc`/`crt_realloc`.
pub unsafe extern "win64" fn crt_realloc(mem: *mut c_void, new_size: usize) -> *mut c_void {
    // SAFETY: Forwards validated pointer to `HeapReAlloc` on default process heap.
    unsafe { HeapReAlloc(DEFAULT_PROCESS_HEAP_HANDLE, 0, mem, new_size) }
}

/// `ucrtbase!free` (`extern "win64"`).
///
/// # Safety
/// `mem` must be null or a live pointer allocated on the default process heap.
pub unsafe extern "win64" fn crt_free(mem: *mut c_void) {
    // SAFETY: Forwards validated pointer to `HeapFree`.
    let _ = unsafe { HeapFree(DEFAULT_PROCESS_HEAP_HANDLE, 0, mem) };
}

/// `ucrtbase!_aligned_malloc` (`extern "win64"`).
pub extern "win64" fn crt_aligned_malloc(size: usize, align: usize) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        if align == 0 || !align.is_power_of_two() {
            return ptr::null_mut();
        }
        // Over-allocate by `align + 8` and store the base pointer right before the aligned ptr.
        let Some(total) = size.checked_add(align).and_then(|v| v.checked_add(8)) else {
            return ptr::null_mut();
        };
        let raw = HeapAlloc(DEFAULT_PROCESS_HEAP_HANDLE, 0, total);
        if raw.is_null() {
            return ptr::null_mut();
        }
        let raw_addr = raw as usize;
        let aligned = (raw_addr + 8 + align - 1) & !(align - 1);
        // SAFETY: `aligned >= raw_addr + 8` and `aligned + size <= raw_addr + total`.
        unsafe {
            ((aligned - 8) as *mut usize).write_unaligned(raw_addr);
        }
        aligned as *mut c_void
    })
}

/// `ucrtbase!_aligned_free` (`extern "win64"`).
///
/// # Safety
/// `mem` must be null or a live pointer returned by [`crt_aligned_malloc`].
pub unsafe extern "win64" fn crt_aligned_free(mem: *mut c_void) {
    hle_ffi_guard((), || {
        if mem.is_null() {
            return;
        }
        let Some(hdr_addr) = (mem as usize).checked_sub(8) else {
            return;
        };
        if hdr_addr == 0 {
            return;
        }
        let raw_addr = hdr_addr as *const usize;
        // SAFETY: `crt_aligned_malloc` stored the original base pointer at `mem - 8`.
        let base = unsafe { raw_addr.read_unaligned() };
        // SAFETY: Freeing original base block on default process heap.
        let _ = unsafe { HeapFree(DEFAULT_PROCESS_HEAP_HANDLE, 0, base as *mut c_void) };
    });
}

/// `ucrtbase!_msize` (`extern "win64"`).
///
/// # Safety
/// `mem` must be a live pointer allocated by `crt_malloc`/`crt_calloc`/`crt_realloc`.
pub unsafe extern "win64" fn crt_msize(mem: *mut c_void) -> usize {
    // SAFETY: Forwards to `HeapSize`.
    unsafe { HeapSize(DEFAULT_PROCESS_HEAP_HANDLE, 0, mem) }
}

// ---- Memory & String Primitives --------------------------------------------

/// `ucrtbase!memcpy` (`extern "win64"`).
///
/// # Safety
/// `dst` and `src` must be valid for `n` non-overlapping bytes.
pub unsafe extern "win64" fn crt_memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if !dst.is_null() && !src.is_null() && n > 0 {
        // SAFETY: Caller guarantees non-overlapping readable `src` and writable `dst` of `n` bytes.
        unsafe { ptr::copy_nonoverlapping(src, dst, n) };
    }
    dst
}

/// `ucrtbase!memmove` (`extern "win64"`).
///
/// # Safety
/// `dst` and `src` must be valid for `n` bytes (may overlap).
pub unsafe extern "win64" fn crt_memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if !dst.is_null() && !src.is_null() && n > 0 {
        // SAFETY: Caller guarantees readable `src` and writable `dst` of `n` bytes.
        unsafe { ptr::copy(src, dst, n) };
    }
    dst
}

/// `ucrtbase!memset` (`extern "win64"`).
///
/// # Safety
/// `dst` must be writable for `n` bytes.
pub unsafe extern "win64" fn crt_memset(dst: *mut u8, val: i32, n: usize) -> *mut u8 {
    if !dst.is_null() && n > 0 {
        // SAFETY: Caller guarantees writable `dst` of `n` bytes.
        unsafe { ptr::write_bytes(dst, val as u8, n) };
    }
    dst
}

/// `ucrtbase!memcmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be readable for `n` bytes.
pub unsafe extern "win64" fn crt_memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    if a.is_null() || b.is_null() || n == 0 {
        return 0;
    }
    for i in 0..n {
        // SAFETY: Caller guarantees `a` and `b` are readable for `n` bytes.
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        if x != y {
            return i32::from(x) - i32::from(y);
        }
    }
    0
}

/// `ucrtbase!strlen` (`extern "win64"`).
///
/// # Safety
/// `s` must point to a NUL-terminated byte string.
pub unsafe extern "win64" fn crt_strlen(s: *const u8) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    // SAFETY: Caller guarantees NUL-terminated byte string.
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

/// `ucrtbase!strnlen` (`extern "win64"`).
///
/// # Safety
/// `s` must be readable up to the first NUL or `max_len` bytes.
pub unsafe extern "win64" fn crt_strnlen(s: *const u8, max_len: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    // SAFETY: Caller guarantees `s` is readable up to NUL or `max_len`.
    while n < max_len && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

/// `ucrtbase!strcmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must point to NUL-terminated byte strings.
pub unsafe extern "win64" fn crt_strcmp(a: *const u8, b: *const u8) -> i32 {
    if a.is_null() || b.is_null() {
        return 0;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Caller guarantees NUL-terminated strings.
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
        i += 1;
    }
}

/// `ucrtbase!strncmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be readable up to NUL or `n` bytes.
pub unsafe extern "win64" fn crt_strncmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    if a.is_null() || b.is_null() || n == 0 {
        return 0;
    }
    for i in 0..n {
        // SAFETY: Caller guarantees readable bytes up to NUL or `n`.
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
    }
    0
}

/// `ucrtbase!wcslen` (`extern "win64"`).
///
/// # Safety
/// `s` must point to a NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wcslen(s: *const u16) -> usize {
    if s.is_null() || !s.is_aligned() {
        return 0;
    }
    let mut n = 0usize;
    // SAFETY: Caller guarantees NUL-terminated UTF-16LE string.
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

/// `ucrtbase!wcscmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must point to NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wcscmp(a: *const u16, b: *const u16) -> i32 {
    if a.is_null() || b.is_null() || !a.is_aligned() || !b.is_aligned() {
        return 0;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Caller guarantees NUL-terminated UTF-16LE strings.
        let (x, y) = unsafe { (*a.add(i), *b.add(i)) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
        i += 1;
    }
}

// ---- Startup, Initializers, Onexit & Runtime -------------------------------

/// `ucrtbase!_initterm` (`extern "win64"`): invokes non-null `void(__cdecl*)()` initializers in `[first, last)`.
///
/// # Safety
/// `[first, last)` must be a valid array of function pointers (each null or `extern "win64" fn()`).
pub unsafe extern "win64" fn crt_initterm(first: *const usize, last: *const usize) {
    hle_ffi_guard((), || {
        if first.is_null() || last.is_null() || !first.is_aligned() || first >= last {
            return;
        }
        let _host_frame = enter_host_frame();
        let mut cur = first;
        while cur < last {
            // SAFETY: `[first, last)` is a valid table of function pointers.
            let addr = unsafe { *cur };
            if addr != 0 {
                // SAFETY: Guest CRT initializer table entry is `extern "win64" fn()`.
                let f: unsafe extern "win64" fn() = unsafe { std::mem::transmute(addr) };
                // SAFETY: Invoking guest static initializer inside `HostFrameGuard`.
                unsafe { f() };
            }
            // SAFETY: Advancing within `[first, last)`.
            cur = unsafe { cur.add(1) };
        }
    });
}

/// `ucrtbase!_initterm_e` (`extern "win64"`): invokes `int(__cdecl*)()` initializers until non-zero or end.
///
/// # Safety
/// `[first, last)` must be a valid array of function pointers (each null or `extern "win64" fn() -> i32`).
pub unsafe extern "win64" fn crt_initterm_e(first: *const usize, last: *const usize) -> i32 {
    hle_ffi_guard(-1, || {
        if first.is_null() || last.is_null() || !first.is_aligned() || first >= last {
            return 0;
        }
        let _host_frame = enter_host_frame();
        let mut cur = first;
        while cur < last {
            // SAFETY: `[first, last)` is a valid table of function pointers.
            let addr = unsafe { *cur };
            if addr != 0 {
                // SAFETY: Guest CRT initializer table entry is `extern "win64" fn() -> i32`.
                let f: unsafe extern "win64" fn() -> i32 = unsafe { std::mem::transmute(addr) };
                // SAFETY: Invoking guest initializer inside `HostFrameGuard`.
                let rc = unsafe { f() };
                if rc != 0 {
                    return rc;
                }
            }
            // SAFETY: Advancing within `[first, last)`.
            cur = unsafe { cur.add(1) };
        }
        0
    })
}

/// Windows `_onexit_table_t` (24 bytes: `_first`, `_last`, `_end`).
#[repr(C)]
pub struct CrtOnexitTable {
    pub first: *mut usize,
    pub last: *mut usize,
    pub end: *mut usize,
}

/// `ucrtbase!_initialize_onexit_table` (`extern "win64"`).
///
/// # Safety
/// `table` must be a valid writable [`CrtOnexitTable`].
pub unsafe extern "win64" fn crt_initialize_onexit_table(table: *mut CrtOnexitTable) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(t) = (unsafe { checked_mut(table) }) else {
            return -1;
        };
        t.first = ptr::null_mut();
        t.last = ptr::null_mut();
        t.end = ptr::null_mut();
        0
    })
}

/// `ucrtbase!_register_onexit_function` (`extern "win64"`).
pub extern "win64" fn crt_register_onexit_function(
    _table: *mut CrtOnexitTable,
    _func: *const c_void,
) -> i32 {
    0
}

/// `ucrtbase!_execute_onexit_table` (`extern "win64"`).
pub extern "win64" fn crt_execute_onexit_table(_table: *mut CrtOnexitTable) -> i32 {
    0
}

/// `ucrtbase!_crt_atexit` / `atexit` (`extern "win64"`).
pub extern "win64" fn crt_atexit(_func: *const c_void) -> i32 {
    0
}

/// `ucrtbase!_cexit` / `_c_exit` (`extern "win64"`).
pub extern "win64" fn crt_noop() {}

/// `ucrtbase!_set_app_type` / `_configure_narrow_argv` / `_initialize_narrow_environment` (`extern "win64"`).
pub extern "win64" fn crt_return_zero(_arg: usize) -> i32 {
    0
}

/// `ucrtbase!exit` / `_exit` (`extern "win64"`).
pub extern "win64" fn crt_exit(code: i32) {
    ExitProcess(code as u32);
}

/// `ucrtbase!abort` / `terminate` (`extern "win64"`).
pub extern "win64" fn crt_abort() {
    ExitProcess(3);
}

static CRT_ERRNO_SLOT: AtomicI32 = AtomicI32::new(0);
static mut CRT_ARGC_SLOT: i32 = 1;
static mut CRT_ARGV0: *const u8 = c"guest.exe".as_ptr().cast::<u8>();
static mut CRT_ARGV_PTR: *const *const u8 = ptr::addr_of!(CRT_ARGV0);
static mut CRT_IOB_SLOTS: [u64; 12] = [0; 12];

/// `ucrtbase!_errno` (`extern "win64"`).
pub extern "win64" fn crt_errno() -> *mut i32 {
    CRT_ERRNO_SLOT.as_ptr()
}

/// `ucrtbase!__p___argc` (`extern "win64"`).
pub extern "win64" fn crt_p_argc() -> *mut i32 {
    ptr::addr_of_mut!(CRT_ARGC_SLOT)
}

/// `ucrtbase!__p___argv` (`extern "win64"`).
pub extern "win64" fn crt_p_argv() -> *mut *const *const u8 {
    ptr::addr_of_mut!(CRT_ARGV_PTR)
}

/// `ucrtbase!__acrt_iob_func` (`extern "win64"`): returns synthetic `FILE*` for stdin/stdout/stderr.
pub extern "win64" fn crt_acrt_iob_func(idx: u32) -> *mut c_void {
    let slot = (idx as usize).min(2) * 4;
    // SAFETY: Returning address of static dummy `FILE` slot (`slot < 12`).
    unsafe { ptr::addr_of_mut!(CRT_IOB_SLOTS).cast::<u64>().add(slot).cast::<c_void>() }
}

/// `ucrtbase!_seh_filter_exe` / `_seh_filter_dll` (`extern "win64"`): returns `EXCEPTION_CONTINUE_SEARCH` (`0`).
pub extern "win64" fn crt_seh_filter(_exc_code: u32, _exc_ptrs: *const c_void) -> i32 {
    0
}

/// `ucrtbase!puts` (`extern "win64"`).
///
/// # Safety
/// `s` must point to a NUL-terminated byte string.
pub unsafe extern "win64" fn crt_puts(s: *const u8) -> i32 {
    hle_ffi_guard(-1, || {
        if s.is_null() {
            return -1;
        }
        // SAFETY: Caller guarantees NUL-terminated string.
        let len = unsafe { crt_strlen(s) };
        // SAFETY: Readable for `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(s, len) };
        with_active_host((), |host| {
            let mut extra = host.fs_extra.lock();
            extra.stdout_capture.extend_from_slice(bytes);
            extra.stdout_capture.push(b'\n');
        });
        0
    })
}

/// `ucrtbase!fwrite` (`extern "win64"`).
///
/// # Safety
/// `buf` must be readable for `size * count` bytes.
pub unsafe extern "win64" fn crt_fwrite(
    buf: *const u8,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    hle_ffi_guard(0, || {
        let Some(total) = size.checked_mul(count) else {
            return 0;
        };
        if buf.is_null() || total == 0 {
            return 0;
        }
        // SAFETY: Validated non-null and bounded (`total <= isize::MAX`) by `checked_slice`.
        let Some(bytes) = (unsafe { checked_slice(buf, total) }) else {
            return 0;
        };
        let is_stderr = stream == crt_acrt_iob_func(2);
        with_active_host((), |host| {
            let mut extra = host.fs_extra.lock();
            if is_stderr {
                extra.stderr_capture.extend_from_slice(bytes);
            } else {
                extra.stdout_capture.extend_from_slice(bytes);
            }
        });
        count
    })
}

/// `ucrtbase!fflush` (`extern "win64"`).
pub extern "win64" fn crt_fflush(_stream: *mut c_void) -> i32 {
    0
}

/// `ucrtbase!_time64` (`extern "win64"`).
///
/// # Safety
/// `dest` may be null or a valid 8-byte aligned writable `*mut i64`.
pub unsafe extern "win64" fn crt_time64(dest: *mut i64) -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    // SAFETY: `checked_write` validates non-null and alignment.
    unsafe { checked_write(dest, secs) };
    secs
}

// ---- Math Shims (`extern "win64"`) -----------------------------------------

pub extern "win64" fn crt_sin(x: f64) -> f64 { x.sin() }
pub extern "win64" fn crt_cos(x: f64) -> f64 { x.cos() }
pub extern "win64" fn crt_tan(x: f64) -> f64 { x.tan() }
pub extern "win64" fn crt_asin(x: f64) -> f64 { x.asin() }
pub extern "win64" fn crt_acos(x: f64) -> f64 { x.acos() }
pub extern "win64" fn crt_atan(x: f64) -> f64 { x.atan() }
pub extern "win64" fn crt_atan2(y: f64, x: f64) -> f64 { y.atan2(x) }
pub extern "win64" fn crt_sqrt(x: f64) -> f64 { x.sqrt() }
pub extern "win64" fn crt_pow(x: f64, y: f64) -> f64 { x.powf(y) }
pub extern "win64" fn crt_exp(x: f64) -> f64 { x.exp() }
pub extern "win64" fn crt_log(x: f64) -> f64 { x.ln() }
pub extern "win64" fn crt_log10(x: f64) -> f64 { x.log10() }
pub extern "win64" fn crt_floor(x: f64) -> f64 { x.floor() }
pub extern "win64" fn crt_ceil(x: f64) -> f64 { x.ceil() }
pub extern "win64" fn crt_fmod(x: f64, y: f64) -> f64 { x % y }
pub extern "win64" fn crt_fabs(x: f64) -> f64 { x.abs() }
pub extern "win64" fn crt_sinf(x: f32) -> f32 { x.sin() }
pub extern "win64" fn crt_cosf(x: f32) -> f32 { x.cos() }
pub extern "win64" fn crt_tanf(x: f32) -> f32 { x.tan() }
pub extern "win64" fn crt_sqrtf(x: f32) -> f32 { x.sqrt() }
pub extern "win64" fn crt_powf(x: f32, y: f32) -> f32 { x.powf(y) }
pub extern "win64" fn crt_expf(x: f32) -> f32 { x.exp() }
pub extern "win64" fn crt_logf(x: f32) -> f32 { x.ln() }
pub extern "win64" fn crt_floorf(x: f32) -> f32 { x.floor() }
pub extern "win64" fn crt_ceilf(x: f32) -> f32 { x.ceil() }
pub extern "win64" fn crt_fmodf(x: f32, y: f32) -> f32 { x % y }

// ---- Offline Network Stubs (`ws2_32`, `winhttp`) ---------------------------

/// `WSAENETUNREACH` (`10051`): strictly offline stub error.
pub const WSAENETUNREACH: i32 = 10051;
/// `WSAHOST_NOT_FOUND` (`11001`).
pub const WSAHOST_NOT_FOUND: i32 = 11001;
/// `INVALID_SOCKET` (`usize::MAX`).
pub const INVALID_SOCKET: usize = usize::MAX;
/// `SOCKET_ERROR` (`-1`).
pub const SOCKET_ERROR: i32 = -1;

static WSA_LAST_ERROR: AtomicI32 = AtomicI32::new(WSAENETUNREACH);

/// `ws2_32!WSAStartup` (`extern "win64"`): succeeds offline (returns `0`).
pub extern "win64" fn WSAStartup(_ver: u16, _wsa_data: *mut c_void) -> i32 {
    WSA_LAST_ERROR.store(0, Ordering::Relaxed);
    0
}

/// `ws2_32!WSACleanup` (`extern "win64"`).
pub extern "win64" fn WSACleanup() -> i32 {
    0
}

/// `ws2_32!WSAGetLastError` (`extern "win64"`).
pub extern "win64" fn WSAGetLastError() -> i32 {
    WSA_LAST_ERROR.load(Ordering::Relaxed)
}

/// `ws2_32!socket` (`extern "win64"`): fails cleanly offline with `WSAENETUNREACH`.
pub extern "win64" fn ws2_socket(_af: i32, _ty: i32, _proto: i32) -> usize {
    WSA_LAST_ERROR.store(WSAENETUNREACH, Ordering::Relaxed);
    INVALID_SOCKET
}

/// `ws2_32!connect` / `send` / `recv` / `sendto` / `recvfrom` / `select` (`extern "win64"`): offline fail.
pub extern "win64" fn ws2_socket_error() -> i32 {
    WSA_LAST_ERROR.store(WSAENETUNREACH, Ordering::Relaxed);
    SOCKET_ERROR
}

/// `ws2_32!closesocket` (`extern "win64"`).
pub extern "win64" fn ws2_closesocket(_s: usize) -> i32 {
    0
}

/// `ws2_32!getaddrinfo` (`extern "win64"`): fails offline with `WSAHOST_NOT_FOUND`.
///
/// # Safety
/// `res`, if non-null, must point to writable storage for a pointer.
pub unsafe extern "win64" fn ws2_getaddrinfo(
    _node: *const u8,
    _service: *const u8,
    _hints: *const c_void,
    res: *mut *mut c_void,
) -> i32 {
    // SAFETY: Null-initializes output pointer if non-null and aligned.
    unsafe { checked_write(res, ptr::null_mut()) };
    WSA_LAST_ERROR.store(WSAHOST_NOT_FOUND, Ordering::Relaxed);
    WSAHOST_NOT_FOUND
}

/// `ws2_32!freeaddrinfo` (`extern "win64"`).
pub extern "win64" fn ws2_freeaddrinfo(_res: *mut c_void) {}

pub extern "win64" fn ws2_htons(v: u16) -> u16 { v.to_be() }
pub extern "win64" fn ws2_htonl(v: u32) -> u32 { v.to_be() }
pub extern "win64" fn ws2_ntohs(v: u16) -> u16 { u16::from_be(v) }
pub extern "win64" fn ws2_ntohl(v: u32) -> u32 { u32::from_be(v) }

/// `winhttp!WinHttpOpen` / `WinHttpConnect` / `WinHttpOpenRequest` (`extern "win64"`): offline null.
pub extern "win64" fn winhttp_open_offline() -> *mut c_void {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    ptr::null_mut()
}

/// `winhttp!WinHttpSendRequest` / `WinHttpReceiveResponse` (`extern "win64"`): offline `FALSE`.
pub extern "win64" fn winhttp_fail_offline() -> i32 {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    FALSE
}

/// `winhttp!WinHttpCloseHandle` (`extern "win64"`).
pub extern "win64" fn winhttp_close_handle(_h: *mut c_void) -> i32 {
    TRUE
}

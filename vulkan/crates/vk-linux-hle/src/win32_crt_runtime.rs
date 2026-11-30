//! Native Linux x86-64 **`extern "win64"`** UCRT runtime, thread, filesystem, sorting, and PRNG
//! shims (`_beginthreadex`, `_endthreadex`, `_callnewh`, `_set_new_handler`, `_set_new_mode`,
//! `_crt_at_quick_exit`, `_register_thread_local_exe_atexit_callback`, `_get_errno`, `_set_errno`,
//! `_get_narrow_winmain_command_line`, `_invalid_parameter_noinfo`,
//! `_invalid_parameter_noinfo_noreturn`, `_set_invalid_parameter_handler`, `_invoke_watson`,
//! `_wassert`, `_wchdir`, `_wgetcwd`, `_wremove`, `_wrename`, `_wrmdir`, `_wstat64`, `remove`,
//! `bsearch`, `qsort`, `rand`, `srand`, `rand_s`).

#![allow(non_snake_case)]

use std::cell::Cell;
use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::time::UNIX_EPOCH;

use crate::abi::{
    checked_mut, checked_slice_mut, checked_write, hle_ffi_guard, read_ascii_z, read_utf16_z,
};
use crate::host_state::with_active_host;
use crate::threads::{CreateThread, ExitThread, enter_host_frame};
use crate::win32_crt::{crt_errno, crt_malloc};
use crate::win32_crt_stdio::{qualify_crt_path, set_crt_errno};
use crate::win32_encoding::BCryptGenRandom;
use crate::win32_fs_crt::{ExitProcess, GetCommandLineA};

const MAX_PATH_LEN: usize = 4096;
const ENOENT: i32 = 2;
const EACCES: i32 = 13;
const EINVAL: i32 = 22;
const ERANGE: i32 = 34;

const S_IFDIR: u16 = 0o040000;
const S_IFREG: u16 = 0o100000;
const S_IREAD: u16 = 0o000400;
const S_IWRITE: u16 = 0o000200;

/// MSVC x64 `struct __stat64` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrtStat64 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub _pad1: u32,
    pub st_size: i64,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

const _: () = {
    assert!(std::mem::size_of::<CrtStat64>() == 56);
    assert!(std::mem::offset_of!(CrtStat64, st_size) == 0x18);
};

thread_local! {
    static RAND_SEED: Cell<u32> = const { Cell::new(1) };
}

// ---- Threads, Errno, New Handler, Exit & Diagnostics -----------------------

/// `ucrtbase!_beginthreadex` (`extern "win64"`): delegates directly to `CreateThread`.
///
/// # Safety
/// `start_address` must be a valid `extern "win64" fn(*mut c_void) -> u32` entrypoint.
pub unsafe extern "win64" fn crt_beginthreadex(
    security: *const c_void,
    stack_size: u32,
    start_address: *const c_void,
    arglist: *mut c_void,
    initflag: u32,
    thrdaddr: *mut u32,
) -> usize {
    // SAFETY: Delegates directly to `CreateThread` with matching Win64 thread proc ABI.
    unsafe {
        CreateThread(
            security,
            stack_size as usize,
            start_address,
            arglist,
            initflag,
            thrdaddr,
        )
    }
}

/// `ucrtbase!_endthreadex` (`extern "win64"`).
pub extern "win64" fn crt_endthreadex(retval: u32) {
    ExitThread(retval);
}

/// `ucrtbase!_get_errno` (`extern "win64"`).
///
/// # Safety
/// `out` must be a valid aligned writable `*mut i32`.
pub unsafe extern "win64" fn crt_get_errno(out: *mut i32) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return EINVAL;
    }
    let slot = crt_errno();
    // SAFETY: `crt_errno()` points to the current thread's aligned thread-local `TLS_ERRNO` slot.
    let val = unsafe { *slot };
    // SAFETY: `out` validated non-null and aligned above.
    unsafe { checked_write(out, val) };
    0
}

/// `ucrtbase!_set_errno` (`extern "win64"`).
pub extern "win64" fn crt_set_errno_fn(val: i32) -> i32 {
    set_crt_errno(val);
    0
}

/// `ucrtbase!_get_narrow_winmain_command_line` (`extern "win64"`).
pub extern "win64" fn crt_get_narrow_winmain_command_line() -> *const u8 {
    GetCommandLineA()
}

/// `ucrtbase!_callnewh` (`extern "win64"`).
pub extern "win64" fn crt_callnewh(size: usize) -> i32 {
    hle_ffi_guard(0, || {
        let handler = with_active_host(0, |host| host.ext.lock().crt_new_handler);
        if handler == 0 {
            return 0;
        }
        let _frame = enter_host_frame();
        // SAFETY: Guest registered `int (__cdecl *)(size_t)` via `_set_new_handler`.
        let f: unsafe extern "win64" fn(usize) -> i32 = unsafe { std::mem::transmute(handler) };
        // SAFETY: Invoking guest new-handler outside host locks.
        unsafe { f(size) }
    })
}

/// `ucrtbase!_set_new_handler` (`extern "win64"`).
pub extern "win64" fn crt_set_new_handler(handler: *const c_void) -> *const c_void {
    hle_ffi_guard(ptr::null(), || {
        with_active_host(ptr::null(), |host| {
            let mut ext = host.ext.lock();
            let prev = ext.crt_new_handler;
            ext.crt_new_handler = handler as usize;
            prev as *const c_void
        })
    })
}

/// `ucrtbase!_set_new_mode` (`extern "win64"`).
pub extern "win64" fn crt_set_new_mode(mode: i32) -> i32 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let mut ext = host.ext.lock();
            let prev = ext.crt_new_mode;
            ext.crt_new_mode = mode;
            prev
        })
    })
}

/// `ucrtbase!_crt_at_quick_exit` (`extern "win64"`).
pub extern "win64" fn crt_at_quick_exit(func: *const c_void) -> i32 {
    hle_ffi_guard(-1, || {
        if func.is_null() {
            return -1;
        }
        with_active_host(0, |host| {
            host.ext.lock().crt_quick_exit_cbs.push(func as usize);
            0
        })
    })
}

/// `ucrtbase!_register_thread_local_exe_atexit_callback` (`extern "win64"`).
pub extern "win64" fn crt_register_tls_atexit(cb: *const c_void) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            host.ext.lock().crt_tls_atexit_cb = cb as usize;
        });
    });
}

/// `ucrtbase!_set_invalid_parameter_handler` (`extern "win64"`).
pub extern "win64" fn crt_set_invalid_parameter_handler(handler: *const c_void) -> *const c_void {
    hle_ffi_guard(ptr::null(), || {
        with_active_host(ptr::null(), |host| {
            let mut ext = host.ext.lock();
            let prev = ext.crt_invalid_param_handler;
            ext.crt_invalid_param_handler = handler as usize;
            prev as *const c_void
        })
    })
}

/// `ucrtbase!_invalid_parameter_noinfo` (`extern "win64"`).
pub extern "win64" fn crt_invalid_parameter_noinfo() {
    set_crt_errno(EINVAL);
}

/// `ucrtbase!_invalid_parameter_noinfo_noreturn` (`extern "win64"`).
pub extern "win64" fn crt_invalid_parameter_noinfo_noreturn() {
    set_crt_errno(EINVAL);
    ExitProcess(0xC000_0417);
}

/// `ucrtbase!_invoke_watson` (`extern "win64"`).
pub extern "win64" fn crt_invoke_watson(
    _expr: *const u16,
    _func: *const u16,
    _file: *const u16,
    _line: u32,
    _reserved: usize,
) {
    ExitProcess(0xC000_0417);
}

/// `ucrtbase!_wassert` (`extern "win64"`).
///
/// # Safety
/// `msg` and `file`, if non-null, must be valid NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wassert(msg: *const u16, file: *const u16, line: u32) {
    hle_ffi_guard((), || {
        // SAFETY: Bounded UTF-16LE reads.
        let m = unsafe { read_utf16_z(msg, 1024) }.unwrap_or_default();
        // SAFETY: Bounded UTF-16LE reads.
        let f = unsafe { read_utf16_z(file, 1024) }.unwrap_or_default();
        tracing::error!(expr = %m, file = %f, line, "guest UCRT _wassert triggered");
    });
    ExitProcess(3);
}

// ---- Jailed CRT Filesystem Shims -------------------------------------------

fn remove_overlay_path(raw: &str) -> i32 {
    with_active_host(-1, |host| {
        let qualified = qualify_crt_path(host, raw);
        let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
            set_crt_errno(EACCES);
            return -1;
        };
        let Ok(target) = ov.resolve_writable_file(&qualified) else {
            set_crt_errno(EACCES);
            return -1;
        };
        match fs::remove_file(&target) {
            Ok(()) => 0,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                set_crt_errno(ENOENT);
                -1
            }
            Err(_) => {
                set_crt_errno(EACCES);
                -1
            }
        }
    })
}

/// `ucrtbase!remove` (`extern "win64"`).
///
/// # Safety
/// `path` must be a valid NUL-terminated byte string.
pub unsafe extern "win64" fn crt_remove(path: *const u8) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded C string read.
        let Some(p) = (unsafe { read_ascii_z(path, MAX_PATH_LEN) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        remove_overlay_path(&p)
    })
}

/// `ucrtbase!_wremove` (`extern "win64"`).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wremove(path: *const u16) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(p) = (unsafe { read_utf16_z(path, MAX_PATH_LEN) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        remove_overlay_path(&p)
    })
}

/// `ucrtbase!_wrename` (`extern "win64"`).
///
/// # Safety
/// `old_path` and `new_path` must be valid NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wrename(old_path: *const u16, new_path: *const u16) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE reads.
        let (Some(old_s), Some(new_s)) = (
            unsafe { read_utf16_z(old_path, MAX_PATH_LEN) },
            unsafe { read_utf16_z(new_path, MAX_PATH_LEN) },
        ) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        with_active_host(-1, |host| {
            let old_q = qualify_crt_path(host, &old_s);
            let new_q = qualify_crt_path(host, &new_s);
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                set_crt_errno(EACCES);
                return -1;
            };
            let (Ok(src), Ok(dst)) = (ov.resolve_existing_entry(&old_q), ov.resolve_writable_file(&new_q)) else {
                set_crt_errno(EACCES);
                return -1;
            };
            if src == ov.root() {
                set_crt_errno(EACCES);
                return -1;
            }
            match fs::rename(&src, &dst) {
                Ok(()) => 0,
                Err(_) => {
                    set_crt_errno(EACCES);
                    -1
                }
            }
        })
    })
}

/// `ucrtbase!_wrmdir` (`extern "win64"`).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wrmdir(path: *const u16) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(raw) = (unsafe { read_utf16_z(path, MAX_PATH_LEN) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        with_active_host(-1, |host| {
            let qualified = qualify_crt_path(host, &raw);
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                set_crt_errno(EACCES);
                return -1;
            };
            let Ok(target) = ov.resolve_existing_entry(&qualified) else {
                set_crt_errno(ENOENT);
                return -1;
            };
            if target == ov.root() || !target.is_dir() {
                set_crt_errno(EACCES);
                return -1;
            }
            match fs::remove_dir(&target) {
                Ok(()) => 0,
                Err(_) => {
                    set_crt_errno(EACCES);
                    -1
                }
            }
        })
    })
}

/// `ucrtbase!_wchdir` (`extern "win64"`): validates jailed directory inside VFS/overlay.
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wchdir(path: *const u16) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(raw) = (unsafe { read_utf16_z(path, MAX_PATH_LEN) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        with_active_host(-1, |host| {
            let qualified = qualify_crt_path(host, &raw);
            let overlay = host.fs_extra.lock().writable_overlay.clone();
            let resolved = overlay
                .as_ref()
                .and_then(|ov| ov.resolve_existing_entry(&qualified).ok().map(|p| (ov.root().to_path_buf(), p)))
                .or_else(|| {
                    host.vfs
                        .as_ref()
                        .and_then(|v| v.resolve_existing_entry(&qualified).ok().map(|p| (v.root().to_path_buf(), p)))
                });
            let Some((root, dir)) = resolved else {
                set_crt_errno(ENOENT);
                return -1;
            };
            if !dir.is_dir() {
                set_crt_errno(ENOENT);
                return -1;
            }
            let rel = dir
                .strip_prefix(&root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_default();
            host.ext.lock().cwd_relative = rel;
            0
        })
    })
}

/// `ucrtbase!_wgetcwd` (`extern "win64"`).
///
/// # Safety
/// `buf`, if non-null, must be aligned writable for `maxlen` UTF-16 units.
pub unsafe extern "win64" fn crt_wgetcwd(buf: *mut u16, maxlen: i32) -> *mut u16 {
    hle_ffi_guard(ptr::null_mut(), || {
        let cwd_str = with_active_host(String::from("D:\\"), |host| {
            let rel = host.ext.lock().cwd_relative.clone();
            if rel.is_empty() {
                String::from("D:\\")
            } else {
                format!("D:\\{}", rel.replace('/', "\\"))
            }
        });
        let units: Vec<u16> = cwd_str.encode_utf16().collect();
        let needed = units.len() + 1;
        if buf.is_null() {
            let cap = if maxlen > 0 { (maxlen as usize).max(needed) } else { needed };
            let alloc = crt_malloc(cap * 2).cast::<u16>();
            if alloc.is_null() {
                return ptr::null_mut();
            }
            // SAFETY: `alloc` was freshly allocated for `cap` u16 units.
            unsafe {
                ptr::copy_nonoverlapping(units.as_ptr(), alloc, units.len());
                alloc.add(units.len()).write(0);
            }
            return alloc;
        }
        if maxlen <= 0 || (maxlen as usize) < needed {
            set_crt_errno(ERANGE);
            return ptr::null_mut();
        }
        // SAFETY: Validated non-null, aligned, and bounded.
        let Some(dst) = (unsafe { checked_slice_mut(buf, maxlen as usize) }) else {
            set_crt_errno(EINVAL);
            return ptr::null_mut();
        };
        dst[..units.len()].copy_from_slice(&units);
        dst[units.len()] = 0;
        buf
    })
}

/// `ucrtbase!_wstat64` (`extern "win64"`).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-16LE string; `out_stat` aligned writable.
pub unsafe extern "win64" fn crt_wstat64(path: *const u16, out_stat: *mut CrtStat64) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read and aligned output validation.
        let (Some(raw), Some(st)) = (
            unsafe { read_utf16_z(path, MAX_PATH_LEN) },
            unsafe { checked_mut(out_stat) },
        ) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        with_active_host(-1, |host| {
            let qualified = qualify_crt_path(host, &raw);
            let meta = host
                .fs_extra
                .lock()
                .writable_overlay
                .as_ref()
                .and_then(|ov| ov.resolve_existing_entry(&qualified).ok())
                .and_then(|p| fs::metadata(p).ok())
                .or_else(|| {
                    host.vfs
                        .as_ref()
                        .and_then(|v| v.resolve_existing_entry(&qualified).ok())
                        .and_then(|p| fs::metadata(p).ok())
                });
            let Some(m) = meta else {
                set_crt_errno(ENOENT);
                return -1;
            };
            let mtime = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs() as i64);
            let mode = if m.is_dir() {
                S_IFDIR | S_IREAD | S_IWRITE
            } else {
                S_IFREG | S_IREAD | S_IWRITE
            };
            *st = CrtStat64 {
                st_dev: 0,
                st_ino: 0,
                st_mode: mode,
                st_nlink: 1,
                st_uid: 0,
                st_gid: 0,
                _pad0: 0,
                st_rdev: 0,
                _pad1: 0,
                st_size: if m.is_dir() { 0 } else { m.len() as i64 },
                st_atime: mtime,
                st_mtime: mtime,
                st_ctime: mtime,
            };
            0
        })
    })
}

// ---- `qsort`, `bsearch`, `srand`, `rand`, `rand_s` -------------------------

/// `ucrtbase!bsearch` (`extern "win64"`).
///
/// # Safety
/// `base` must be readable for `num * size` bytes; `cmp` must be a valid Win64 comparator.
pub unsafe extern "win64" fn crt_bsearch(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    size: usize,
    cmp: *const c_void,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        if key.is_null() || base.is_null() || cmp.is_null() || num == 0 || size == 0 {
            return ptr::null_mut();
        }
        if num.checked_mul(size).is_none_or(|b| b > isize::MAX as usize) {
            return ptr::null_mut();
        }
        let _frame = enter_host_frame();
        // SAFETY: Caller supplies `int (__cdecl *)(const void*, const void*)` Win64 comparator.
        let cmp_fn: unsafe extern "win64" fn(*const c_void, *const c_void) -> i32 =
            unsafe { std::mem::transmute(cmp) };
        let base_u8 = base.cast::<u8>();
        let mut lo = 0usize;
        let mut hi = num;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            // SAFETY: `mid < num`, caller guarantees `num * size` readable bytes.
            let elem = unsafe { base_u8.add(mid * size) }.cast::<c_void>();
            // SAFETY: Invoking guest comparator inside `HostFrameGuard`.
            let ord = unsafe { cmp_fn(key, elem) };
            if ord == 0 {
                return elem.cast_mut();
            } else if ord < 0 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        ptr::null_mut()
    })
}

/// `ucrtbase!qsort` (`extern "win64"`): heapsort guaranteeing O(n log n) worst-case time and
/// O(1) auxiliary stack space with zero unbounded recursion.
///
/// # Safety
/// `base` must be writable for `num * size` bytes; `cmp` must be a valid Win64 comparator.
pub unsafe extern "win64" fn crt_qsort(
    base: *mut c_void,
    num: usize,
    size: usize,
    cmp: *const c_void,
) {
    hle_ffi_guard((), || {
        if base.is_null() || cmp.is_null() || num <= 1 || size == 0 {
            return;
        }
        let Some(total) = num.checked_mul(size) else {
            return;
        };
        if total > isize::MAX as usize {
            return;
        }
        let _frame = enter_host_frame();
        // SAFETY: Caller supplies Win64 comparator `extern "win64" fn(*const c_void, *const c_void) -> i32`.
        let cmp_fn: unsafe extern "win64" fn(*const c_void, *const c_void) -> i32 =
            unsafe { std::mem::transmute(cmp) };
        let buf = base.cast::<u8>();
        let swap_elems = |a: usize, b: usize| {
            if a == b {
                return;
            }
            // SAFETY: `a != b` and both `< num`, so `[a*size..]` and `[b*size..]` are disjoint.
            unsafe { ptr::swap_nonoverlapping(buf.add(a * size), buf.add(b * size), size) };
        };
        let sift_down = |mut root: usize, end: usize| {
            loop {
                let left = root * 2 + 1;
                if left >= end {
                    break;
                }
                let mut largest = root;
                // SAFETY: `left < end <= num`.
                let ord_l = unsafe {
                    cmp_fn(
                        buf.add(largest * size).cast::<c_void>(),
                        buf.add(left * size).cast::<c_void>(),
                    )
                };
                if ord_l < 0 {
                    largest = left;
                }
                let right = left + 1;
                if right < end {
                    // SAFETY: `right < end <= num`.
                    let ord_r = unsafe {
                        cmp_fn(
                            buf.add(largest * size).cast::<c_void>(),
                            buf.add(right * size).cast::<c_void>(),
                        )
                    };
                    if ord_r < 0 {
                        largest = right;
                    }
                }
                if largest == root {
                    break;
                }
                swap_elems(root, largest);
                root = largest;
            }
        };
        for start in (0..num / 2).rev() {
            sift_down(start, num);
        }
        for end in (1..num).rev() {
            swap_elems(0, end);
            sift_down(0, end);
        }
    });
}

/// `ucrtbase!srand` (`extern "win64"`).
pub extern "win64" fn crt_srand(seed: u32) {
    RAND_SEED.set(seed);
}

/// `ucrtbase!rand` (`extern "win64"`): exact MSVC LCG (`0..=32767`).
pub extern "win64" fn crt_rand() -> i32 {
    let next = RAND_SEED.get().wrapping_mul(214_013).wrapping_add(2_531_011);
    RAND_SEED.set(next);
    ((next >> 16) & 0x7FFF) as i32
}

/// `ucrtbase!rand_s` (`extern "win64"`): fills `*out` via CSPRNG (`BCryptGenRandom`).
///
/// # Safety
/// `out` must be a valid aligned writable `*mut u32`.
pub unsafe extern "win64" fn crt_rand_s(out: *mut u32) -> i32 {
    hle_ffi_guard(EINVAL, || {
        if out.is_null() || !out.is_aligned() {
            set_crt_errno(EINVAL);
            return EINVAL;
        }
        let mut bytes = [0u8; 4];
        // SAFETY: Valid 4-byte stack buffer passed to `BCryptGenRandom`.
        let status = unsafe { BCryptGenRandom(ptr::null_mut(), bytes.as_mut_ptr(), 4, 0) };
        if status != 0 {
            return EINVAL;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { checked_write(out, u32::from_le_bytes(bytes)) };
        0
    })
}

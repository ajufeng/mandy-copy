//! Native Linux x86-64 **`extern "win64"`** UCRT stdio `FILE*` stream and low-level POSIX fd
//! shims (`fopen`, `_wfopen`, `_fsopen`, `_wfsopen`, `fclose`, `fread`, `fseek`, `_fseeki64`,
//! `ftell`, `_ftelli64`, `fgetpos`, `fsetpos`, `rewind`, `ferror`, `fgetc`, `fputc`, `fputs`,
//! `fgetwc`, `fputwc`, `ungetc`, `ungetwc`, `setvbuf`, `_lock_file`, `_unlock_file`,
//! `_get_stream_buffer_pointers`, `_set_fmode`, `__p__commode`, `_open`, `_wopen`, `_read`,
//! `_write`, `_lseeki64`, `_close`), strictly jailed to `SandboxedVfs` / writable overlay.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::AtomicI32;

use parking_lot::Mutex;

use crate::abi::{
    checked_ref, checked_slice, checked_slice_mut, checked_write, hle_ffi_guard, read_ascii_z,
    read_utf16_z,
};
use crate::host_state::{HleHostState, current_tid_u32, with_active_host};
use crate::win32_crt::{crt_acrt_iob_func, crt_errno};
use crate::win32_ext_state::{CrtFileInner, CrtStreamBacking, StreamReentrantLock};

const MAX_PATH_LEN: usize = 4096;
const EOF: i32 = -1;
const WEOF: u16 = 0xFFFF;
const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

const ENOENT: i32 = 2;
const EBADF: i32 = 9;
const EACCES: i32 = 13;
const EINVAL: i32 = 22;

static CRT_COMMODE: AtomicI32 = AtomicI32::new(0);

#[inline]
pub(crate) fn set_crt_errno(code: i32) {
    let p = crt_errno();
    if !p.is_null() && p.is_aligned() {
        // SAFETY: `crt_errno()` returns the current thread's aligned thread-local `TLS_ERRNO` slot.
        unsafe { p.write(code) };
    }
}

/// Resolves a guest path relative to the host's jailed CWD if non-empty.
pub(crate) fn qualify_crt_path(host: &HleHostState, raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let has_drive = norm.len() >= 2 && norm.as_bytes()[0].is_ascii_alphabetic() && norm.as_bytes()[1] == b':';
    if has_drive || norm.starts_with('/') {
        return raw.to_string();
    }
    let cwd = host.ext.lock().cwd_relative.clone();
    if cwd.is_empty() {
        raw.to_string()
    } else {
        format!("{cwd}/{norm}")
    }
}

fn open_vfs_for_crt(host: &HleHostState, raw_path: &str, mode: &str) -> Result<(File, bool), i32> {
    let qualified = qualify_crt_path(host, raw_path);
    let m = mode.as_bytes();
    let base = m.first().copied().unwrap_or(b'r');
    let plus = m.contains(&b'+');
    let wants_write = matches!(base, b'w' | b'a') || plus;

    if !wants_write {
        if let Some(ov) = host.fs_extra.lock().writable_overlay.clone()
            && let Ok(f) = ov.open_read_only(&qualified)
        {
            return Ok((f, false));
        }
        let Some(vfs) = host.vfs.as_ref() else {
            return Err(EACCES);
        };
        return vfs
            .open_read_only(&qualified)
            .map(|f| (f, false))
            .map_err(|e| if e == crate::abi::ERROR_FILE_NOT_FOUND { ENOENT } else { EACCES });
    }

    let overlay = host.fs_extra.lock().writable_overlay.clone();
    let Some(ov) = overlay else {
        return Err(EACCES);
    };
    let target = ov
        .resolve_writable_file(&qualified)
        .map_err(|e| if e == crate::abi::ERROR_FILE_NOT_FOUND { ENOENT } else { EACCES })?;
    let mut opts = OpenOptions::new();
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    match base {
        b'r' => {
            opts.read(true).write(true);
        }
        b'w' => {
            opts.read(plus).write(true).create(true).truncate(true);
        }
        b'a' => {
            opts.read(plus).write(true).create(true).append(true);
        }
        _ => return Err(EINVAL),
    }
    opts.open(&target).map(|f| (f, true)).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => ENOENT,
        _ => EACCES,
    })
}

fn open_stream_impl(path: &str, mode: &str) -> *mut c_void {
    with_active_host(ptr::null_mut(), |host| match open_vfs_for_crt(host, path, mode) {
        Ok((file, writable)) => {
            let inner = CrtFileInner {
                backing: CrtStreamBacking::Disk { file, writable },
                eof: false,
                error: false,
                ungot_bytes: Vec::new(),
                ungot_wchars: Vec::new(),
                file_lock: Arc::new(StreamReentrantLock::new()),
            };
            host.ext.lock().alloc_crt_stream(inner)
        }
        Err(e) => {
            set_crt_errno(e);
            ptr::null_mut()
        }
    })
}

fn lookup_stream(host: &HleHostState, stream: *mut c_void) -> Option<Arc<Mutex<CrtFileInner>>> {
    if stream.is_null() {
        return None;
    }
    host.ext
        .lock()
        .crt_streams
        .get(&(stream as usize))
        .map(|h| Arc::clone(&h.inner))
}

/// Writes `data` to either a VFS-backed `FILE*` stream or stdout/stderr capture.
pub(crate) fn write_bytes_to_stream(stream: *mut c_void, data: &[u8]) -> usize {
    if data.is_empty() {
        return 0;
    }
    with_active_host(0, |host| {
        if let Some(inner_arc) = lookup_stream(host, stream) {
            let mut st = inner_arc.lock();
            match &mut st.backing {
                CrtStreamBacking::Disk { file, writable } => {
                    if !*writable {
                        st.error = true;
                        set_crt_errno(EACCES);
                        return 0;
                    }
                    match file.write(data) {
                        Ok(n) => n,
                        Err(_) => {
                            st.error = true;
                            0
                        }
                    }
                }
            }
        } else if stream == crt_acrt_iob_func(1) {
            host.fs_extra.lock().stdout_capture.extend_from_slice(data);
            data.len()
        } else if stream == crt_acrt_iob_func(2) {
            host.fs_extra.lock().stderr_capture.extend_from_slice(data);
            data.len()
        } else {
            set_crt_errno(EBADF);
            0
        }
    })
}

/// Flushes a VFS-backed `FILE*` stream if open and writable.
pub(crate) fn flush_stream_impl(stream: *mut c_void) -> i32 {
    with_active_host(0, |host| {
        if stream.is_null() {
            let streams: Vec<_> = host
                .ext
                .lock()
                .crt_streams
                .values()
                .map(|h| Arc::clone(&h.inner))
                .collect();
            for s in streams {
                if let CrtStreamBacking::Disk { file, writable: true } = &mut s.lock().backing {
                    let _ = file.flush();
                }
            }
            return 0;
        }
        if let Some(inner_arc) = lookup_stream(host, stream) {
            let mut st = inner_arc.lock();
            if let CrtStreamBacking::Disk { file, writable: true } = &mut st.backing
                && file.flush().is_err()
            {
                st.error = true;
                return EOF;
            }
        }
        0
    })
}

/// `ucrtbase!__p__commode` (`extern "win64"`).
pub extern "win64" fn crt_p_commode() -> *mut i32 {
    CRT_COMMODE.as_ptr()
}

/// `ucrtbase!_set_fmode` (`extern "win64"`).
pub extern "win64" fn crt_set_fmode(mode: i32) -> i32 {
    hle_ffi_guard(EINVAL, || {
        with_active_host(0, |host| {
            host.ext.lock().crt_fmode = mode;
            0
        })
    })
}

/// `ucrtbase!fopen` (`extern "win64"`).
///
/// # Safety
/// `path` and `mode` must be valid NUL-terminated byte strings.
pub unsafe extern "win64" fn crt_fopen(path: *const u8, mode: *const u8) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        // SAFETY: Bounded NUL-terminated ASCII/UTF-8 reads.
        let (Some(p), Some(m)) =
            (unsafe { read_ascii_z(path, MAX_PATH_LEN) }, unsafe { read_ascii_z(mode, 32) })
        else {
            set_crt_errno(EINVAL);
            return ptr::null_mut();
        };
        open_stream_impl(&p, &m)
    })
}

/// `ucrtbase!_fsopen` (`extern "win64"`).
///
/// # Safety
/// `path` and `mode` must be valid NUL-terminated byte strings.
pub unsafe extern "win64" fn crt_fsopen(
    path: *const u8,
    mode: *const u8,
    _shflag: i32,
) -> *mut c_void {
    // SAFETY: Delegates directly to `crt_fopen`.
    unsafe { crt_fopen(path, mode) }
}

/// `ucrtbase!_wfopen` (`extern "win64"`).
///
/// # Safety
/// `path` and `mode` must be valid NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wfopen(path: *const u16, mode: *const u16) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        // SAFETY: Bounded UTF-16LE reads.
        let (Some(p), Some(m)) =
            (unsafe { read_utf16_z(path, MAX_PATH_LEN) }, unsafe { read_utf16_z(mode, 32) })
        else {
            set_crt_errno(EINVAL);
            return ptr::null_mut();
        };
        open_stream_impl(&p, &m)
    })
}

/// `ucrtbase!_wfsopen` (`extern "win64"`).
///
/// # Safety
/// `path` and `mode` must be valid NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wfsopen(
    path: *const u16,
    mode: *const u16,
    _shflag: i32,
) -> *mut c_void {
    // SAFETY: Delegates directly to `crt_wfopen`.
    unsafe { crt_wfopen(path, mode) }
}

/// `ucrtbase!fclose` (`extern "win64"`).
pub extern "win64" fn crt_fclose(stream: *mut c_void) -> i32 {
    hle_ffi_guard(EOF, || {
        if stream.is_null() {
            set_crt_errno(EINVAL);
            return EOF;
        }
        with_active_host(EOF, |host| {
            let removed = host.ext.lock().crt_streams.remove(&(stream as usize));
            match removed {
                Some(h) => {
                    if let CrtStreamBacking::Disk { file, writable: true } = &mut h.inner.lock().backing {
                        let _ = file.flush();
                    }
                    0
                }
                None => EOF,
            }
        })
    })
}

/// `ucrtbase!fread` (`extern "win64"`).
///
/// # Safety
/// `buf` must be writable for `size * count` bytes.
pub unsafe extern "win64" fn crt_fread(
    buf: *mut u8,
    size: usize,
    count: usize,
    stream: *mut c_void,
) -> usize {
    hle_ffi_guard(0, || {
        let Some(total) = size.checked_mul(count) else {
            return 0;
        };
        if total == 0 || size == 0 {
            return 0;
        }
        // SAFETY: Validated non-null and bounded by `checked_slice_mut`.
        let Some(dst) = (unsafe { checked_slice_mut(buf, total) }) else {
            return 0;
        };
        with_active_host(0, |host| {
            let Some(inner_arc) = lookup_stream(host, stream) else {
                return 0;
            };
            let mut st = inner_arc.lock();
            let mut filled = 0usize;
            while filled < total {
                if let Some(b) = st.ungot_bytes.pop() {
                    dst[filled] = b;
                    filled += 1;
                } else {
                    break;
                }
            }
            if filled < total {
                let space_opt = host.address_space.lock().clone();
                let va = dst[filled..].as_ptr() as u64;
                let rem = (total - filled) as u64;
                let pin = space_opt.as_ref().and_then(|s| {
                    va.checked_add(rem)
                        .is_some_and(|e| e <= vk_memory::MAX_GUEST_VA)
                        .then(|| s.begin_kernel_write(va, rem).ok())
                        .flatten()
                });
                let CrtStreamBacking::Disk { file, .. } = &mut st.backing;
                while filled < total {
                    match file.read(&mut dst[filled..]) {
                        Ok(0) => {
                            st.eof = true;
                            break;
                        }
                        Ok(n) => filled += n,
                        Err(_) => {
                            st.error = true;
                            break;
                        }
                    }
                }
                if let Some(p) = pin {
                    p.finish(filled > 0);
                }
            }
            filled / size
        })
    })
}

/// `ucrtbase!_fseeki64` (`extern "win64"`).
pub extern "win64" fn crt_fseeki64(stream: *mut c_void, offset: i64, origin: i32) -> i32 {
    hle_ffi_guard(-1, || {
        with_active_host(-1, |host| {
            let Some(inner_arc) = lookup_stream(host, stream) else {
                set_crt_errno(EBADF);
                return -1;
            };
            let mut st = inner_arc.lock();
            let ungot_adj = st.ungot_bytes.len() as i64;
            let seek_from = match origin {
                SEEK_SET => match u64::try_from(offset) {
                    Ok(p) => SeekFrom::Start(p),
                    Err(_) => {
                        set_crt_errno(EINVAL);
                        return -1;
                    }
                },
                SEEK_CUR => SeekFrom::Current(offset.saturating_sub(ungot_adj)),
                SEEK_END => SeekFrom::End(offset),
                _ => {
                    set_crt_errno(EINVAL);
                    return -1;
                }
            };
            st.ungot_bytes.clear();
            st.ungot_wchars.clear();
            st.eof = false;
            let CrtStreamBacking::Disk { file, .. } = &mut st.backing;
            match file.seek(seek_from) {
                Ok(_) => 0,
                Err(_) => {
                    st.error = true;
                    -1
                }
            }
        })
    })
}

/// `ucrtbase!fseek` (`extern "win64"`).
pub extern "win64" fn crt_fseek(stream: *mut c_void, offset: i32, origin: i32) -> i32 {
    crt_fseeki64(stream, i64::from(offset), origin)
}

/// `ucrtbase!_ftelli64` (`extern "win64"`).
pub extern "win64" fn crt_ftelli64(stream: *mut c_void) -> i64 {
    hle_ffi_guard(-1, || {
        with_active_host(-1, |host| {
            let Some(inner_arc) = lookup_stream(host, stream) else {
                set_crt_errno(EBADF);
                return -1;
            };
            let mut st = inner_arc.lock();
            let ungot = st.ungot_bytes.len() as i64;
            let CrtStreamBacking::Disk { file, .. } = &mut st.backing;
            match file.stream_position() {
                Ok(pos) => (pos as i64).saturating_sub(ungot),
                Err(_) => -1,
            }
        })
    })
}

/// `ucrtbase!ftell` (`extern "win64"`).
pub extern "win64" fn crt_ftell(stream: *mut c_void) -> i32 {
    let pos = crt_ftelli64(stream);
    if pos < 0 { -1 } else { pos as i32 }
}

/// `ucrtbase!fgetpos` (`extern "win64"`).
///
/// # Safety
/// `pos` must be a valid aligned writable `*mut i64`.
pub unsafe extern "win64" fn crt_fgetpos(stream: *mut c_void, pos: *mut i64) -> i32 {
    hle_ffi_guard(-1, || {
        if pos.is_null() || !pos.is_aligned() {
            set_crt_errno(EINVAL);
            return -1;
        }
        let cur = crt_ftelli64(stream);
        if cur < 0 {
            return -1;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { checked_write(pos, cur) };
        0
    })
}

/// `ucrtbase!fsetpos` (`extern "win64"`).
///
/// # Safety
/// `pos` must be a valid aligned readable `*const i64`.
pub unsafe extern "win64" fn crt_fsetpos(stream: *mut c_void, pos: *const i64) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(&val) = (unsafe { checked_ref(pos) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        crt_fseeki64(stream, val, SEEK_SET)
    })
}

/// `ucrtbase!rewind` (`extern "win64"`).
pub extern "win64" fn crt_rewind(stream: *mut c_void) {
    let _ = crt_fseeki64(stream, 0, SEEK_SET);
    with_active_host((), |host| {
        if let Some(inner_arc) = lookup_stream(host, stream) {
            let mut st = inner_arc.lock();
            st.eof = false;
            st.error = false;
        }
    });
}

/// `ucrtbase!ferror` (`extern "win64"`).
pub extern "win64" fn crt_ferror(stream: *mut c_void) -> i32 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            lookup_stream(host, stream).map_or(0, |s| i32::from(s.lock().error))
        })
    })
}

/// `ucrtbase!fgetc` (`extern "win64"`).
pub extern "win64" fn crt_fgetc(stream: *mut c_void) -> i32 {
    hle_ffi_guard(EOF, || {
        let mut b = [0u8; 1];
        if read_bytes_from_stream(stream, &mut b) == 1 {
            i32::from(b[0])
        } else {
            EOF
        }
    })
}

fn read_bytes_from_stream(stream: *mut c_void, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    with_active_host(0, |host| {
        let Some(inner_arc) = lookup_stream(host, stream) else {
            return 0;
        };
        let mut st = inner_arc.lock();
        let mut filled = 0usize;
        while filled < dst.len() {
            if let Some(b) = st.ungot_bytes.pop() {
                dst[filled] = b;
                filled += 1;
            } else {
                break;
            }
        }
        let space_opt = crate::host_state::with_active_host(None, |h| h.address_space.lock().clone());
        let va = dst[filled..].as_ptr() as u64;
        let rem = (dst.len() - filled) as u64;
        let pin = space_opt.as_ref().and_then(|s| {
            (rem > 0 && va.checked_add(rem).is_some_and(|e| e <= vk_memory::MAX_GUEST_VA))
                .then(|| s.begin_kernel_write(va, rem).ok())
                .flatten()
        });
        let CrtStreamBacking::Disk { file, .. } = &mut st.backing;
        while filled < dst.len() {
            match file.read(&mut dst[filled..]) {
                Ok(0) => {
                    st.eof = true;
                    break;
                }
                Ok(n) => filled += n,
                Err(_) => {
                    st.error = true;
                    break;
                }
            }
        }
        if let Some(p) = pin {
            p.finish(filled > 0);
        }
        filled
    })
}

/// `ucrtbase!fputc` (`extern "win64"`).
pub extern "win64" fn crt_fputc(ch: i32, stream: *mut c_void) -> i32 {
    hle_ffi_guard(EOF, || {
        let b = [ch as u8];
        if write_bytes_to_stream(stream, &b) == 1 {
            i32::from(b[0])
        } else {
            EOF
        }
    })
}

/// `ucrtbase!fputs` (`extern "win64"`).
///
/// # Safety
/// `s` must point to a NUL-terminated byte string.
pub unsafe extern "win64" fn crt_fputs(s: *const u8, stream: *mut c_void) -> i32 {
    hle_ffi_guard(EOF, || {
        if s.is_null() {
            return EOF;
        }
        // SAFETY: Caller supplies NUL-terminated C string.
        let len = unsafe { crate::win32_crt::crt_strlen(s) };
        if len == 0 {
            return 0;
        }
        // SAFETY: Validated non-null and readable for `len` bytes.
        let Some(bytes) = (unsafe { checked_slice(s, len) }) else {
            return EOF;
        };
        if write_bytes_to_stream(stream, bytes) == len {
            0
        } else {
            EOF
        }
    })
}

const MAX_UNGET_DEPTH: usize = 64;

/// `ucrtbase!fgetwc` (`extern "win64"`): decodes UTF-8 stream bytes into UTF-16 code units.
pub extern "win64" fn crt_fgetwc(stream: *mut c_void) -> u16 {
    hle_ffi_guard(WEOF, || {
        let popped = with_active_host(None, |host| {
            lookup_stream(host, stream).and_then(|s| s.lock().ungot_wchars.pop())
        });
        if let Some(w) = popped {
            return w;
        }
        let b0 = crt_fgetc(stream);
        if b0 == EOF {
            return WEOF;
        }
        let first = b0 as u8;
        if first < 0x80 {
            return u16::from(first);
        }
        let width = if (first & 0xE0) == 0xC0 {
            2
        } else if (first & 0xF0) == 0xE0 {
            3
        } else if (first & 0xF8) == 0xF0 {
            4
        } else {
            return u16::from(first);
        };
        let mut seq = [first, 0, 0, 0];
        for slot in seq.iter_mut().take(width).skip(1) {
            let next = crt_fgetc(stream);
            if next == EOF {
                return WEOF;
            }
            *slot = next as u8;
        }
        let Ok(s) = std::str::from_utf8(&seq[..width]) else {
            return 0xFFFD;
        };
        let Some(ch) = s.chars().next() else {
            return WEOF;
        };
        let mut utf16 = [0u16; 2];
        let encoded = ch.encode_utf16(&mut utf16);
        if encoded.len() == 2 {
            with_active_host((), |host| {
                if let Some(s_arc) = lookup_stream(host, stream) {
                    let mut st = s_arc.lock();
                    if st.ungot_wchars.len() < MAX_UNGET_DEPTH {
                        st.ungot_wchars.push(encoded[1]);
                    }
                }
            });
        }
        encoded[0]
    })
}

/// `ucrtbase!fputwc` (`extern "win64"`).
pub extern "win64" fn crt_fputwc(ch: u16, stream: *mut c_void) -> u16 {
    hle_ffi_guard(WEOF, || {
        let mut utf8 = [0u8; 4];
        let c = char::from_u32(u32::from(ch)).unwrap_or('?');
        let encoded = c.encode_utf8(&mut utf8).as_bytes();
        if write_bytes_to_stream(stream, encoded) == encoded.len() {
            ch
        } else {
            WEOF
        }
    })
}

/// `ucrtbase!ungetc` (`extern "win64"`).
pub extern "win64" fn crt_ungetc(ch: i32, stream: *mut c_void) -> i32 {
    hle_ffi_guard(EOF, || {
        if ch == EOF {
            return EOF;
        }
        with_active_host(EOF, |host| {
            let Some(inner_arc) = lookup_stream(host, stream) else {
                return EOF;
            };
            let mut st = inner_arc.lock();
            if st.ungot_bytes.len() >= MAX_UNGET_DEPTH {
                return EOF;
            }
            st.eof = false;
            st.ungot_bytes.push(ch as u8);
            i32::from(ch as u8)
        })
    })
}

/// `ucrtbase!ungetwc` (`extern "win64"`).
pub extern "win64" fn crt_ungetwc(ch: u16, stream: *mut c_void) -> u16 {
    hle_ffi_guard(WEOF, || {
        if ch == WEOF {
            return WEOF;
        }
        with_active_host(WEOF, |host| {
            let Some(inner_arc) = lookup_stream(host, stream) else {
                return WEOF;
            };
            let mut st = inner_arc.lock();
            if st.ungot_wchars.len() >= MAX_UNGET_DEPTH {
                return WEOF;
            }
            st.eof = false;
            st.ungot_wchars.push(ch);
            ch
        })
    })
}

/// `ucrtbase!setvbuf` (`extern "win64"`): validates open stream and buffering mode (`_IOFBF`/`_IOLBF`/`_IONBF`).
pub extern "win64" fn crt_setvbuf(
    stream: *mut c_void,
    _buf: *mut u8,
    mode: i32,
    _size: usize,
) -> i32 {
    hle_ffi_guard(-1, || {
        // MSVC modes: _IOFBF = 0x0000, _IONBF = 0x0004, _IOLBF = 0x0040
        if !matches!(mode, 0x0000 | 0x0004 | 0x0040) {
            set_crt_errno(EINVAL);
            return -1;
        }
        if stream == crt_acrt_iob_func(0)
            || stream == crt_acrt_iob_func(1)
            || stream == crt_acrt_iob_func(2)
        {
            return 0;
        }
        with_active_host(-1, |host| {
            if lookup_stream(host, stream).is_some() {
                0
            } else {
                set_crt_errno(EBADF);
                -1
            }
        })
    })
}

/// `ucrtbase!_lock_file` (`extern "win64"`): acquires the per-stream reentrant lock.
pub extern "win64" fn crt_lock_file(stream: *mut c_void) {
    hle_ffi_guard((), || {
        let lock_arc = with_active_host(None, |host| {
            lookup_stream(host, stream).map(|s| Arc::clone(&s.lock().file_lock))
        });
        if let Some(lk) = lock_arc {
            lk.lock(current_tid_u32());
        }
    });
}

/// `ucrtbase!_unlock_file` (`extern "win64"`): releases the per-stream reentrant lock.
pub extern "win64" fn crt_unlock_file(stream: *mut c_void) {
    hle_ffi_guard((), || {
        let lock_arc = with_active_host(None, |host| {
            lookup_stream(host, stream).map(|s| Arc::clone(&s.lock().file_lock))
        });
        if let Some(lk) = lock_arc {
            lk.unlock(current_tid_u32());
        }
    });
}

/// `ucrtbase!_get_stream_buffer_pointers` (`extern "win64"`): sets unbuffered null pointers so
/// MSVC `<fstream>` falls back cleanly to `fgetc`/`fputc`/`fread`/`fwrite`.
///
/// # Safety
/// Non-null output pointers must be aligned and writable.
pub unsafe extern "win64" fn crt_get_stream_buffer_pointers(
    _stream: *mut c_void,
    base: *mut *mut *mut u8,
    ptr_out: *mut *mut *mut u8,
    cnt: *mut *mut i32,
) {
    hle_ffi_guard((), || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe {
            checked_write(base, ptr::null_mut());
            checked_write(ptr_out, ptr::null_mut());
            checked_write(cnt, ptr::null_mut());
        }
    });
}

pub use crate::win32_crt_fd::{crt_close, crt_lseeki64, crt_open, crt_read, crt_wopen, crt_write};

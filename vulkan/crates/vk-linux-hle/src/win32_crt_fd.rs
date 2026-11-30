//! Native Linux x86-64 **`extern "win64"`** UCRT low-level POSIX fd shims
//! (`_open`, `_wopen`, `_read`, `_write`, `_lseeki64`, `_close`), jailed to `SandboxedVfs`.

#![allow(non_snake_case)]

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

use crate::abi::{checked_slice, checked_slice_mut, hle_ffi_guard, read_ascii_z, read_utf16_z};
use crate::host_state::with_active_host;
use crate::win32_crt_stdio::{qualify_crt_path, set_crt_errno};

const MAX_PATH_LEN: usize = 4096;
const SEEK_SET: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

const ENOENT: i32 = 2;
const EBADF: i32 = 9;
const EACCES: i32 = 13;
const EINVAL: i32 = 22;

const O_WRONLY: i32 = 0x0001;
const O_RDWR: i32 = 0x0002;
const O_APPEND: i32 = 0x0008;
const O_CREAT: i32 = 0x0100;
const O_TRUNC: i32 = 0x0200;
const O_EXCL: i32 = 0x0400;

fn open_fd_impl(raw_path: &str, oflag: i32) -> i32 {
    with_active_host(-1, |host| {
        let qualified = qualify_crt_path(host, raw_path);
        let wants_write = (oflag & (O_WRONLY | O_RDWR | O_CREAT | O_TRUNC | O_APPEND)) != 0;
        if !wants_write {
            if let Some(ov) = host.fs_extra.lock().writable_overlay.clone()
                && let Ok(f) = ov.open_read_only(&qualified)
            {
                return host.ext.lock().alloc_crt_fd(f, false);
            }
            let Some(vfs) = host.vfs.as_ref() else {
                set_crt_errno(EACCES);
                return -1;
            };
            return match vfs.open_read_only(&qualified) {
                Ok(f) => host.ext.lock().alloc_crt_fd(f, false),
                Err(e) => {
                    set_crt_errno(if e == crate::abi::ERROR_FILE_NOT_FOUND {
                        ENOENT
                    } else {
                        EACCES
                    });
                    -1
                }
            };
        }
        let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
            set_crt_errno(EACCES);
            return -1;
        };
        let target = match ov.resolve_writable_file(&qualified) {
            Ok(p) => p,
            Err(_) => {
                set_crt_errno(EACCES);
                return -1;
            }
        };
        let mut opts = OpenOptions::new();
        opts.read((oflag & O_WRONLY) == 0 || (oflag & O_RDWR) != 0);
        opts.write(true);
        if (oflag & O_CREAT) != 0 {
            if (oflag & O_EXCL) != 0 {
                opts.create_new(true);
            } else {
                opts.create(true);
            }
        }
        if (oflag & O_TRUNC) != 0 {
            opts.truncate(true);
        }
        if (oflag & O_APPEND) != 0 {
            opts.append(true);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        match opts.open(&target) {
            Ok(f) => host.ext.lock().alloc_crt_fd(f, true),
            Err(_) => {
                set_crt_errno(EACCES);
                -1
            }
        }
    })
}

/// `ucrtbase!_open` (`extern "win64"`).
///
/// # Safety
/// `path` must be a valid NUL-terminated byte string.
pub unsafe extern "win64" fn crt_open(path: *const u8, oflag: i32, _pmode: i32) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded C string read.
        let Some(p) = (unsafe { read_ascii_z(path, MAX_PATH_LEN) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        open_fd_impl(&p, oflag)
    })
}

/// `ucrtbase!_wopen` (`extern "win64"`).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wopen(path: *const u16, oflag: i32, _pmode: i32) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(p) = (unsafe { read_utf16_z(path, MAX_PATH_LEN) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        open_fd_impl(&p, oflag)
    })
}

/// `ucrtbase!_read` (`extern "win64"`).
///
/// # Safety
/// `buf` must be writable for `count` bytes.
pub unsafe extern "win64" fn crt_read(fd: i32, buf: *mut u8, count: u32) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Validated non-null and bounded.
        let Some(dst) = (unsafe { checked_slice_mut(buf, count as usize) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        with_active_host(-1, |host| {
            let Some(entry) = host.ext.lock().crt_fds.get(&fd).cloned() else {
                set_crt_errno(EBADF);
                return -1;
            };
            let space_opt = host.address_space.lock().clone();
            let pin = space_opt.as_ref().and_then(|space| {
                let va = buf as u64;
                let len = u64::from(count);
                if len > 0 && va.checked_add(len).is_some_and(|end| end <= vk_memory::MAX_GUEST_VA) {
                    space.begin_kernel_write(va, len).ok()
                } else {
                    None
                }
            });
            let res = entry.lock().file.read(dst);
            match res {
                Ok(n) => {
                    if let Some(p) = pin {
                        p.finish(n > 0);
                    }
                    n as i32
                }
                Err(_) => {
                    if let Some(p) = pin {
                        p.finish(false);
                    }
                    -1
                }
            }
        })
    })
}

/// `ucrtbase!_write` (`extern "win64"`).
///
/// # Safety
/// `buf` must be readable for `count` bytes.
pub unsafe extern "win64" fn crt_write(fd: i32, buf: *const u8, count: u32) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Validated non-null and bounded.
        let Some(src) = (unsafe { checked_slice(buf, count as usize) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        with_active_host(-1, |host| {
            if fd == 1 || fd == 2 {
                let mut extra = host.fs_extra.lock();
                if fd == 1 {
                    extra.stdout_capture.extend_from_slice(src);
                } else {
                    extra.stderr_capture.extend_from_slice(src);
                }
                return src.len() as i32;
            }
            let Some(entry) = host.ext.lock().crt_fds.get(&fd).cloned() else {
                set_crt_errno(EBADF);
                return -1;
            };
            let mut f = entry.lock();
            if !f.writable {
                set_crt_errno(EACCES);
                return -1;
            }
            match f.file.write(src) {
                Ok(n) => n as i32,
                Err(_) => -1,
            }
        })
    })
}

/// `ucrtbase!_lseeki64` (`extern "win64"`).
pub extern "win64" fn crt_lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    hle_ffi_guard(-1, || {
        let seek_from = match origin {
            SEEK_SET => match u64::try_from(offset) {
                Ok(p) => SeekFrom::Start(p),
                Err(_) => {
                    set_crt_errno(EINVAL);
                    return -1;
                }
            },
            SEEK_CUR => SeekFrom::Current(offset),
            SEEK_END => SeekFrom::End(offset),
            _ => {
                set_crt_errno(EINVAL);
                return -1;
            }
        };
        with_active_host(-1, |host| {
            let Some(entry) = host.ext.lock().crt_fds.get(&fd).cloned() else {
                set_crt_errno(EBADF);
                return -1;
            };
            match entry.lock().file.seek(seek_from) {
                Ok(pos) => pos as i64,
                Err(_) => -1,
            }
        })
    })
}

/// `ucrtbase!_close` (`extern "win64"`).
pub extern "win64" fn crt_close(fd: i32) -> i32 {
    hle_ffi_guard(-1, || {
        with_active_host(-1, |host| {
            if host.ext.lock().crt_fds.remove(&fd).is_some() {
                0
            } else {
                set_crt_errno(EBADF);
                -1
            }
        })
    })
}

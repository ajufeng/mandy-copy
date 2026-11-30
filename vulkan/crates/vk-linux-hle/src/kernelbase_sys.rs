//! Clocks, thread/process IDs, TLS, LastError, module lookup, and sandboxed VFS shims for
//! `kernelbase.dll` (`extern "win64"`). Re-exported by [`crate::kernelbase`].

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::io::Read;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use crate::abi::{
    ERROR_ACCESS_DENIED, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND,
    ERROR_NOT_ENOUGH_MEMORY, ERROR_PROC_NOT_FOUND, ERROR_SUCCESS, FALSE, INVALID_HANDLE_VALUE,
    OPEN_EXISTING, READ_ONLY_ACCESS_MASK, TLS_OUT_OF_INDEXES, TRUE, checked_mut,
    checked_slice_mut, checked_write, hle_ffi_guard, read_ascii_z, read_utf16_z,
};
use crate::host_state::{HandleEntry, current_tid_u32, with_active_host};

const MAX_GUEST_PATH_UNITS: usize = 4096;
const MAX_PROC_NAME_BYTES: usize = 512;

/// `kernelbase!QueryPerformanceCounter` (`extern "win64"`).
///
/// # Safety
/// `lp_performance_count` must be a valid 8-byte aligned writable `*mut i64`.
pub unsafe extern "win64" fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32 {
    hle_ffi_guard(FALSE, || {
        let ticks = monotonic_ns();
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(lp_performance_count, ticks) } {
            TRUE
        } else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            FALSE
        }
    })
}

/// `kernelbase!QueryPerformanceFrequency` (`extern "win64"`).
///
/// # Safety
/// `lp_frequency` must be a valid 8-byte aligned writable `*mut i64`.
pub unsafe extern "win64" fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(lp_frequency, 1_000_000_000) } {
            TRUE
        } else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            FALSE
        }
    })
}

/// `kernelbase!GetCurrentThreadId` (`extern "win64"`).
pub extern "win64" fn GetCurrentThreadId() -> u32 {
    hle_ffi_guard(1, current_tid_u32)
}

/// `kernelbase!GetCurrentProcessId` (`extern "win64"`).
pub extern "win64" fn GetCurrentProcessId() -> u32 {
    hle_ffi_guard(std::process::id(), || {
        with_active_host(std::process::id(), |h| h.process_id)
    })
}

/// `kernelbase!TlsAlloc` (`extern "win64"`).
pub extern "win64" fn TlsAlloc() -> u32 {
    hle_ffi_guard(TLS_OUT_OF_INDEXES, || {
        with_active_host(TLS_OUT_OF_INDEXES, |host| {
            let tid = current_tid_u32();
            let mut tls = host.tls.lock();
            match tls.alloc() {
                Some(idx) => idx,
                None => {
                    tls.set_last_error(tid, ERROR_NOT_ENOUGH_MEMORY);
                    TLS_OUT_OF_INDEXES
                }
            }
        })
    })
}

/// `kernelbase!TlsGetValue` (`extern "win64"`).
pub extern "win64" fn TlsGetValue(dw_tls_index: u32) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let tid = current_tid_u32();
            let mut tls = host.tls.lock();
            match tls.get(tid, dw_tls_index) {
                Some(val) => {
                    tls.set_last_error(tid, ERROR_SUCCESS);
                    val as *mut c_void
                }
                None => {
                    tls.set_last_error(tid, ERROR_INVALID_PARAMETER);
                    ptr::null_mut()
                }
            }
        })
    })
}

/// `kernelbase!TlsSetValue` (`extern "win64"`).
pub extern "win64" fn TlsSetValue(dw_tls_index: u32, lp_tls_value: *mut c_void) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let tid = current_tid_u32();
            let mut tls = host.tls.lock();
            if tls.set(tid, dw_tls_index, lp_tls_value as usize) {
                TRUE
            } else {
                tls.set_last_error(tid, ERROR_INVALID_PARAMETER);
                FALSE
            }
        })
    })
}

/// `kernelbase!TlsFree` (`extern "win64"`).
pub extern "win64" fn TlsFree(dw_tls_index: u32) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let tid = current_tid_u32();
            let mut tls = host.tls.lock();
            if tls.free(dw_tls_index) {
                TRUE
            } else {
                tls.set_last_error(tid, ERROR_INVALID_PARAMETER);
                FALSE
            }
        })
    })
}

/// `kernelbase!GetLastError` (`extern "win64"`).
pub extern "win64" fn GetLastError() -> u32 {
    hle_ffi_guard(ERROR_SUCCESS, || {
        with_active_host(ERROR_SUCCESS, |host| host.last_error())
    })
}

/// `kernelbase!SetLastError` (`extern "win64"`).
pub extern "win64" fn SetLastError(dw_err_code: u32) {
    hle_ffi_guard((), || {
        with_active_host((), |host| host.set_last_error(dw_err_code));
    });
}

/// `kernelbase!GetModuleHandleW` (`extern "win64"`).
///
/// Returns the registered main guest executable handle when `lp_module_name` is null.
///
/// # Safety
/// `lp_module_name` may be null or a valid NUL-terminated UTF-16LE DLL name.
pub unsafe extern "win64" fn GetModuleHandleW(lp_module_name: *const u16) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if lp_module_name.is_null() {
                return host.modules.lock().main_module_handle();
            }
            // SAFETY: Validated non-null above; bounded UTF-16LE read.
            let Some(name) = (unsafe { read_utf16_z(lp_module_name, MAX_GUEST_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            match host.modules.lock().lookup_handle(&name) {
                Some(h) => h,
                None => {
                    host.set_last_error(ERROR_MOD_NOT_FOUND);
                    0
                }
            }
        })
    })
}

/// `kernelbase!GetProcAddress` (`extern "win64"`).
///
/// # Safety
/// `lp_proc_name` must be a valid NUL-terminated ASCII symbol name (or ordinal `< 0x10000`).
pub unsafe extern "win64" fn GetProcAddress(h_module: usize, lp_proc_name: *const u8) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if h_module == 0 || lp_proc_name.is_null() {
                host.set_last_error(ERROR_PROC_NOT_FOUND);
                return 0;
            }
            let raw = lp_proc_name as usize;
            if raw < 0x10000 {
                let ord_name = format!("#{raw}");
                let modules = host.modules.lock();
                if let Some(addr) = modules.resolve_proc(h_module, &ord_name) {
                    return addr;
                }
                if let Some(mod_name) = modules.lookup_name(h_module)
                    && let Some(addr) =
                        crate::resolver::resolve_hle_ordinal_export(mod_name, raw as u16)
                {
                    return addr;
                }
                host.set_last_error(ERROR_PROC_NOT_FOUND);
                return 0;
            }
            // SAFETY: Validated non-null and above ordinal range; bounded ASCII read.
            let Some(name) = (unsafe { read_ascii_z(lp_proc_name, MAX_PROC_NAME_BYTES) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            match host.modules.lock().resolve_proc(h_module, &name) {
                Some(addr) => addr,
                None => {
                    host.set_last_error(ERROR_PROC_NOT_FOUND);
                    0
                }
            }
        })
    })
}

/// `kernelbase!CreateFileW` (`extern "win64"`), strictly jailed read-only to the VFS root.
///
/// Allow-lists strictly read/query/synchronize access flags (`READ_ONLY_ACCESS_MASK`), rejecting
/// `GENERIC_WRITE`, `GENERIC_ALL`, `FILE_WRITE_DATA`, `FILE_APPEND_DATA`, `DELETE`, `WRITE_DAC`,
/// `WRITE_OWNER`, `MAXIMUM_ALLOWED`, and any non-`OPEN_EXISTING` disposition.
///
/// # Safety
/// `lp_file_name` must be a valid NUL-terminated UTF-16LE path string.
pub unsafe extern "win64" fn CreateFileW(
    lp_file_name: *const u16,
    dw_desired_access: u32,
    _dw_share_mode: u32,
    _lp_security_attributes: *const c_void,
    dw_creation_disposition: u32,
    _dw_flags_and_attributes: u32,
    _h_template_file: usize,
) -> usize {
    hle_ffi_guard(INVALID_HANDLE_VALUE, || {
        with_active_host(INVALID_HANDLE_VALUE, |host| {
            let wants_write = (dw_desired_access & !READ_ONLY_ACCESS_MASK) != 0
                || dw_creation_disposition != OPEN_EXISTING;
            // SAFETY: Bounded UTF-16LE read with null/alignment validation.
            let Some(raw_path) = (unsafe { read_utf16_z(lp_file_name, MAX_GUEST_PATH_UNITS) })
            else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            };
            let drive_target = crate::vfs::classify_guest_drive(&raw_path);
            if wants_write {
                if drive_target == crate::vfs::DriveTarget::GameReadOnly {
                    host.set_last_error(ERROR_ACCESS_DENIED);
                    return INVALID_HANDLE_VALUE;
                }
                let overlay = host.fs_extra.lock().writable_overlay.clone();
                let Some(ov) = overlay else {
                    host.set_last_error(ERROR_ACCESS_DENIED);
                    return INVALID_HANDLE_VALUE;
                };
                let target = match ov.resolve_writable_file(&raw_path) {
                    Ok(p) => p,
                    Err(code) => {
                        host.set_last_error(code);
                        return INVALID_HANDLE_VALUE;
                    }
                };
                let existed = target.symlink_metadata().is_ok();
                let mut opts = std::fs::OpenOptions::new();
                opts.read(true).write(true);
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    opts.custom_flags(libc::O_NOFOLLOW);
                }
                match dw_creation_disposition {
                    crate::abi::CREATE_NEW => {
                        opts.create_new(true);
                    }
                    crate::abi::CREATE_ALWAYS => {
                        opts.create(true).truncate(true);
                    }
                    OPEN_EXISTING => {}
                    crate::abi::OPEN_ALWAYS => {
                        opts.create(true);
                    }
                    crate::abi::TRUNCATE_EXISTING => {
                        opts.truncate(true);
                    }
                    _ => {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return INVALID_HANDLE_VALUE;
                    }
                }
                return match opts.open(&target) {
                    Ok(file) => {
                        let status = if existed
                            && matches!(
                                dw_creation_disposition,
                                crate::abi::CREATE_ALWAYS | crate::abi::OPEN_ALWAYS
                            )
                        {
                            crate::abi::ERROR_ALREADY_EXISTS
                        } else {
                            ERROR_SUCCESS
                        };
                        host.set_last_error(status);
                        host.handles.lock().insert(HandleEntry::WritableFile(Arc::new(
                            parking_lot::Mutex::new(file),
                        )))
                    }
                    Err(err) => {
                        host.set_last_error(crate::win32_fs_crt::map_io_err_win32(&err));
                        INVALID_HANDLE_VALUE
                    }
                };
            }
            if drive_target == crate::vfs::DriveTarget::WritableOverlay {
                let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                    host.set_last_error(ERROR_ACCESS_DENIED);
                    return INVALID_HANDLE_VALUE;
                };
                return match ov.open_read_only(&raw_path) {
                    Ok(file) => {
                        host.set_last_error(ERROR_SUCCESS);
                        host.handles
                            .lock()
                            .insert(HandleEntry::File(Arc::new(parking_lot::Mutex::new(file))))
                    }
                    Err(code) => {
                        host.set_last_error(code);
                        INVALID_HANDLE_VALUE
                    }
                };
            }
            if drive_target != crate::vfs::DriveTarget::GameReadOnly
                && let Some(ov) = host.fs_extra.lock().writable_overlay.clone()
                && let Ok(file) = ov.open_read_only(&raw_path)
            {
                host.set_last_error(ERROR_SUCCESS);
                return host
                    .handles
                    .lock()
                    .insert(HandleEntry::File(Arc::new(parking_lot::Mutex::new(file))));
            }
            let Some(vfs) = host.vfs.as_ref() else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return INVALID_HANDLE_VALUE;
            };
            match vfs.open_read_only(&raw_path) {
                Ok(file) => {
                    host.set_last_error(ERROR_SUCCESS);
                    host.handles
                        .lock()
                        .insert(HandleEntry::File(Arc::new(parking_lot::Mutex::new(file))))
                }
                Err(code) => {
                    tracing::debug!(
                        code,
                        path_len = raw_path.len(),
                        "CreateFileW(RO) failed to open path in VFS"
                    );
                    host.set_last_error(code);
                    INVALID_HANDLE_VALUE
                }
            }
        })
    })
}

/// Win64 `OVERLAPPED` structure (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: usize,
}

const _: () = {
    assert!(size_of::<Overlapped>() == 32);
};

/// `kernelbase!ReadFile` (`extern "win64"`).
///
/// Supports both sequential reads (`lp_overlapped == NULL`) and positioned synchronous-completion
/// `OVERLAPPED` reads (`lp_overlapped != NULL`, reading at `Offset | (OffsetHigh << 32)` without
/// perturbing the handle's sequential cursor, updating `Internal`/`InternalHigh`, and signaling
/// `hEvent` when provided).
///
/// # Safety
/// `lp_buffer` must point to `n_number_of_bytes_to_read` writable bytes; `lp_number_of_bytes_read`
/// may be null or a valid 4-byte aligned writable `*mut u32`; `lp_overlapped` may be null or an
/// 8-byte aligned writable `*mut Overlapped`.
pub unsafe extern "win64" fn ReadFile(
    h_file: usize,
    lp_buffer: *mut u8,
    n_number_of_bytes_to_read: u32,
    lp_number_of_bytes_read: *mut u32,
    lp_overlapped: *mut c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if !lp_number_of_bytes_read.is_null() && !lp_number_of_bytes_read.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let ov_ptr = lp_overlapped.cast::<Overlapped>();
            if !ov_ptr.is_null() && !ov_ptr.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            // SAFETY: Validated non-null (when len > 0) and `isize::MAX` bounded.
            let Some(dst) =
                (unsafe { checked_slice_mut(lp_buffer, n_number_of_bytes_to_read as usize) })
            else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            // Pin any guarded XMem pages in `dst` so kernel `read`/`pread64` never returns EFAULT.
            let space_opt = host.address_space.lock().clone();
            let kernel_pin = space_opt.as_ref().and_then(|space| {
                let va = lp_buffer as u64;
                let len = dst.len() as u64;
                if len > 0 && va.checked_add(len).is_some_and(|end| end <= vk_memory::MAX_GUEST_VA) {
                    space.begin_kernel_write(va, len).ok()
                } else {
                    None
                }
            });

            if !ov_ptr.is_null() {
                // SAFETY: Validated non-null and 8-byte aligned above.
                let ov = unsafe { &mut *ov_ptr };
                let file_offset = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
                if file_offset.checked_add(dst.len() as u64).is_none() {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
                let mut total = 0usize;
                let read_res: std::io::Result<()> = {
                    #[cfg(unix)]
                    let file = file_arc.lock();
                    #[cfg(not(unix))]
                    let mut file = file_arc.lock();
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::FileExt;
                        let mut res = Ok(());
                        while total < dst.len() {
                            let Some(cur_offset) = file_offset.checked_add(total as u64) else {
                                res = Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
                                break;
                            };
                            match file.read_at(&mut dst[total..], cur_offset) {
                                Ok(0) => break,
                                Ok(n) => total += n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(e) => {
                                    res = Err(e);
                                    break;
                                }
                            }
                        }
                        res
                    }
                    #[cfg(not(unix))]
                    {
                        let saved = file.stream_position().ok();
                        let mut res = file.seek(SeekFrom::Start(file_offset)).map(|_| ());
                        if res.is_ok() {
                            while total < dst.len() {
                                match file.read(&mut dst[total..]) {
                                    Ok(0) => break,
                                    Ok(n) => total += n,
                                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                                        continue;
                                    }
                                    Err(e) => {
                                        res = Err(e);
                                        break;
                                    }
                                }
                            }
                        }
                        if let Some(pos) = saved {
                            let _ = file.seek(SeekFrom::Start(pos));
                        }
                        res
                    }
                };
                match read_res {
                    Ok(()) => {
                        if let Some(pin) = kernel_pin {
                            pin.finish(total > 0);
                        }
                        ov.internal = 0; // STATUS_SUCCESS
                        ov.internal_high = total;
                        if ov.h_event != 0 {
                            let ev_handle = ov.h_event & !1usize;
                            if let Some(ev) = host.handles.lock().get_event(ev_handle) {
                                let _ = ev.set_event();
                            }
                        }
                        // SAFETY: Verified null or 4-byte aligned up front.
                        unsafe { checked_write(lp_number_of_bytes_read, total as u32) };
                        host.set_last_error(ERROR_SUCCESS);
                        return TRUE;
                    }
                    Err(_) => {
                        host.set_last_error(ERROR_ACCESS_DENIED);
                        return FALSE;
                    }
                }
            }

            let mut file = file_arc.lock();
            let mut total = 0usize;
            while total < dst.len() {
                match file.read(&mut dst[total..]) {
                    Ok(0) => break,
                    Ok(n) => total += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        host.set_last_error(ERROR_ACCESS_DENIED);
                        return FALSE;
                    }
                }
            }
            if let Some(pin) = kernel_pin {
                pin.finish(total > 0);
            }
            // SAFETY: Verified null or 4-byte aligned up front.
            unsafe { checked_write(lp_number_of_bytes_read, total as u32) };
            TRUE
        })
    })
}

/// `kernelbase!GetOverlappedResult` (`extern "win64"`): reads `Overlapped.internal_high` since
/// all HLE overlapped I/O completes synchronously.
///
/// # Safety
/// `lp_overlapped` must be a valid aligned `*const Overlapped`; `lp_number_of_bytes_transferred`
/// must be a valid aligned writable `*mut u32`.
pub unsafe extern "win64" fn GetOverlappedResult(
    _h_file: usize,
    lp_overlapped: *const c_void,
    lp_number_of_bytes_transferred: *mut u32,
    _b_wait: i32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        let ov_ptr = lp_overlapped.cast::<Overlapped>();
        if ov_ptr.is_null()
            || !ov_ptr.is_aligned()
            || lp_number_of_bytes_transferred.is_null()
            || !lp_number_of_bytes_transferred.is_aligned()
        {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        // SAFETY: Validated non-null and 8-byte aligned above.
        let bytes = unsafe { (*ov_ptr).internal_high }.min(u32::MAX as usize) as u32;
        // SAFETY: Validated non-null and 4-byte aligned above.
        unsafe { checked_write(lp_number_of_bytes_transferred, bytes) };
        TRUE
    })
}

/// `kernelbase!GetOverlappedResultEx` (`extern "win64"`).
///
/// # Safety
/// Same as [`GetOverlappedResult`].
pub unsafe extern "win64" fn GetOverlappedResultEx(
    h_file: usize,
    lp_overlapped: *const c_void,
    lp_number_of_bytes_transferred: *mut u32,
    _dw_milliseconds: u32,
    b_alertable: i32,
) -> i32 {
    // SAFETY: Delegates directly to `GetOverlappedResult`.
    unsafe { GetOverlappedResult(h_file, lp_overlapped, lp_number_of_bytes_transferred, b_alertable) }
}

/// `kernelbase!GetFileSizeEx` (`extern "win64"`).
///
/// # Safety
/// `lp_file_size` must be a valid 8-byte aligned writable `*mut i64`.
pub unsafe extern "win64" fn GetFileSizeEx(h_file: usize, lp_file_size: *mut i64) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Validated non-null and alignment.
            let Some(out) = (unsafe { checked_mut(lp_file_size) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let file = file_arc.lock();
            match file.metadata() {
                Ok(meta) => {
                    *out = meta.len().min(i64::MAX as u64) as i64;
                    TRUE
                }
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_HANDLE);
                    FALSE
                }
            }
        })
    })
}

#[inline]
fn monotonic_ns() -> i64 {
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid stack `libc::timespec` and `CLOCK_MONOTONIC` is always valid.
        unsafe {
            let _ = libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        ts.tv_sec
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec)
            .max(1)
    }
    #[cfg(not(target_os = "linux"))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        let origin = EPOCH.get_or_init(Instant::now);
        origin
            .elapsed()
            .as_nanos()
            .min(i64::MAX as u128)
            .max(1) as i64
    }
}

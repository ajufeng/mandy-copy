//! Native Linux x86-64 **`extern "win64"`** extended Win32 filesystem and file-time shims
//! (`CopyFile2`, `CreateDirectoryW`, `CreateFile2`, `CreateFileA`, `CreateHardLinkW`,
//! `CreateSymbolicLinkW`, `DeleteFileW`, `FileTimeToLocalFileTime`, `FileTimeToSystemTime`,
//! `FindFirstFileExW`, `FlushFileBuffers`, `GetDiskFreeSpaceExW`, `GetFileAttributesA`,
//! `GetFileInformationByHandle`, `GetFileTime`, `GetTempPathW`, `LocalFileTimeToFileTime`,
//! `MoveFileExW`, `RemoveDirectoryW`, `SetEndOfFile`, `SetFileAttributesW`, `SetFilePointer`,
//! `SetFileTime`, `SystemTimeToFileTime`).
//!
//! Every write/mutate operation is strictly jailed inside `SandboxedVfs` writable overlay;
//! symlinks, hardlinks, and path traversal attempts are unconditionally rejected with
//! `ERROR_ACCESS_DENIED`.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::fs::{self, Metadata};
use std::io::{Seek, SeekFrom};
use std::ptr;

use crate::abi::{
    ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, FALSE, FILE_ATTRIBUTE_DIRECTORY,
    FILE_ATTRIBUTE_NORMAL, INVALID_FILE_ATTRIBUTES, INVALID_HANDLE_VALUE, TRUE, checked_mut,
    checked_ref, checked_slice_mut, checked_write, hle_ffi_guard, read_ascii_z, read_utf16_z,
};
use crate::host_state::with_active_host;
use crate::kernelbase_sys::CreateFileW;
pub use crate::win32_core_time::{
    FileTimeToLocalFileTime, FileTimeToSystemTime, LocalFileTimeToFileTime, SystemTimeToFileTime,
    SystemTimeWin32,
};
use crate::win32_core_time::{system_time_to_filetime_u64, u64_to_filetime};
use crate::win32_crt_stdio::qualify_crt_path;
use crate::win32_fs_crt::{
    FileTime, FindFirstFileW, GetFileAttributesW, Win32FindDataW, map_io_err_win32,
};

const MAX_PATH_UNITS: usize = 4096;
const INVALID_SET_FILE_POINTER: u32 = u32::MAX;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
const COPY_FILE_FAIL_IF_EXISTS: u32 = 0x0000_0001;
const ERROR_FILE_EXISTS: u32 = 80;

/// Windows `BY_HANDLE_FILE_INFORMATION` (52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByHandleFileInformation {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FileTime,
    pub ft_last_access_time: FileTime,
    pub ft_last_write_time: FileTime,
    pub dw_volume_serial_number: u32,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
    pub n_number_of_links: u32,
    pub n_file_index_high: u32,
    pub n_file_index_low: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ByHandleFileInformation>() == 52);
};

fn metadata_times(meta: &Metadata) -> (FileTime, FileTime, FileTime) {
    let mtime = meta
        .modified()
        .map(system_time_to_filetime_u64)
        .unwrap_or(0);
    let atime = meta
        .accessed()
        .map(system_time_to_filetime_u64)
        .unwrap_or(mtime);
    let ctime = meta
        .created()
        .map(system_time_to_filetime_u64)
        .unwrap_or(mtime);
    (
        u64_to_filetime(ctime),
        u64_to_filetime(atime),
        u64_to_filetime(mtime),
    )
}

#[inline]
fn hresult_from_win32(code: u32) -> i32 {
    if code == 0 {
        0
    } else {
        (0x8007_0000u32 | (code & 0xFFFF)) as i32
    }
}

// ---- File Open / Seek / Truncate / Flush / Metadata ------------------------

/// `kernelbase!CreateFileA` (`extern "win64"`).
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated ASCII/UTF-8 path string.
pub unsafe extern "win64" fn CreateFileA(
    lp_file_name: *const u8,
    dw_desired_access: u32,
    dw_share_mode: u32,
    lp_security_attributes: *const c_void,
    dw_creation_disposition: u32,
    dw_flags_and_attributes: u32,
    h_template_file: usize,
) -> usize {
    hle_ffi_guard(INVALID_HANDLE_VALUE, || {
        // SAFETY: Bounded C string read.
        let Some(raw) = (unsafe { read_ascii_z(lp_file_name, MAX_PATH_UNITS) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return INVALID_HANDLE_VALUE;
        };
        let mut wide: Vec<u16> = raw.encode_utf16().collect();
        wide.push(0);
        // SAFETY: Valid NUL-terminated UTF-16LE buffer delegated to `CreateFileW`.
        unsafe {
            CreateFileW(
                wide.as_ptr(),
                dw_desired_access,
                dw_share_mode,
                lp_security_attributes,
                dw_creation_disposition,
                dw_flags_and_attributes,
                h_template_file,
            )
        }
    })
}

/// Win32 `CREATEFILE2_EXTENDED_PARAMETERS` (`#[repr(C)]`, 32 bytes on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CreateFile2ExtendedParameters {
    pub dw_size: u32,
    pub dw_file_attributes: u32,
    pub dw_file_flags: u32,
    pub dw_security_qos_flags: u32,
    pub lp_security_attributes: *const c_void,
    pub h_template_file: usize,
}

/// `kernelbase!CreateFile2` (`extern "win64"`): honors `p_create_ex_params` when non-null.
///
/// # Safety
/// `lp_file_name` must point to a NUL-terminated UTF-16LE string; `p_create_ex_params`, if
/// non-null, must point to an aligned readable [`CreateFile2ExtendedParameters`] (or >= 16B header).
pub unsafe extern "win64" fn CreateFile2(
    lp_file_name: *const u16,
    dw_desired_access: u32,
    dw_share_mode: u32,
    dw_creation_disposition: u32,
    p_create_ex_params: *const c_void,
) -> usize {
    hle_ffi_guard(INVALID_HANDLE_VALUE, || {
        let (mut flags_attrs, mut sec, mut tmpl) = (FILE_ATTRIBUTE_NORMAL, ptr::null(), 0usize);
        if !p_create_ex_params.is_null() {
            // SAFETY: Validated non-null and aligned by `checked_ref`.
            let Some(&sz) = (unsafe { checked_ref(p_create_ex_params.cast::<u32>()) }) else {
                with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
                return INVALID_HANDLE_VALUE;
            };
            if sz < 16 {
                with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
                return INVALID_HANDLE_VALUE;
            }
            if sz as usize >= std::mem::size_of::<CreateFile2ExtendedParameters>() {
                // SAFETY: `sz >= 32` covers full struct; `checked_ref` validates alignment.
                let Some(ext) = (unsafe {
                    checked_ref(p_create_ex_params.cast::<CreateFile2ExtendedParameters>())
                }) else {
                    with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
                    return INVALID_HANDLE_VALUE;
                };
                let c = ext.dw_file_attributes | ext.dw_file_flags | ext.dw_security_qos_flags;
                if c != 0 { flags_attrs = c; }
                sec = ext.lp_security_attributes;
                tmpl = ext.h_template_file;
            } else {
                // SAFETY: `sz >= 16` covers the 4 leading `u32` fields.
                let h = unsafe { std::slice::from_raw_parts(p_create_ex_params.cast::<u32>(), 4) };
                if (h[1] | h[2] | h[3]) != 0 { flags_attrs = h[1] | h[2] | h[3]; }
            }
        }
        // SAFETY: Delegates directly to `CreateFileW` with extracted flags/attributes.
        unsafe {
            CreateFileW(
                lp_file_name, dw_desired_access, dw_share_mode, sec,
                dw_creation_disposition, flags_attrs, tmpl,
            )
        }
    })
}

/// `kernelbase!GetFileAttributesA` (`extern "win64"`).
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated ASCII/UTF-8 path string.
pub unsafe extern "win64" fn GetFileAttributesA(lp_file_name: *const u8) -> u32 {
    hle_ffi_guard(INVALID_FILE_ATTRIBUTES, || {
        // SAFETY: Bounded C string read.
        let Some(raw) = (unsafe { read_ascii_z(lp_file_name, MAX_PATH_UNITS) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return INVALID_FILE_ATTRIBUTES;
        };
        let mut wide: Vec<u16> = raw.encode_utf16().collect();
        wide.push(0);
        // SAFETY: Valid NUL-terminated UTF-16LE buffer delegated to `GetFileAttributesW`.
        unsafe { GetFileAttributesW(wide.as_ptr()) }
    })
}

/// `kernelbase!FindFirstFileExW` (`extern "win64"`).
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated UTF-16LE pattern; `lp_find_file_data` must
/// point to a valid aligned writable [`Win32FindDataW`].
pub unsafe extern "win64" fn FindFirstFileExW(
    lp_file_name: *const u16,
    _f_info_level_id: u32,
    lp_find_file_data: *mut Win32FindDataW,
    _f_search_op: u32,
    _lp_search_filter: *const c_void,
    _dw_additional_flags: u32,
) -> usize {
    // SAFETY: Delegates directly to `FindFirstFileW`.
    unsafe { FindFirstFileW(lp_file_name, lp_find_file_data) }
}

/// `kernelbase!SetFilePointer` (`extern "win64"`).
///
/// # Safety
/// `lp_distance_to_move_high`, if non-null, must point to an aligned writable `i32`.
pub unsafe extern "win64" fn SetFilePointer(
    h_file: usize,
    l_distance_to_move: i32,
    lp_distance_to_move_high: *mut i32,
    dw_move_method: u32,
) -> u32 {
    hle_ffi_guard(INVALID_SET_FILE_POINTER, || {
        with_active_host(INVALID_SET_FILE_POINTER, |host| {
            let high_part = if lp_distance_to_move_high.is_null() {
                None
            } else {
                // SAFETY: Validated non-null and aligned by `checked_ref`.
                let Some(&hi) = (unsafe { checked_ref(lp_distance_to_move_high) }) else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return INVALID_SET_FILE_POINTER;
                };
                Some(hi)
            };
            let dist = match high_part {
                Some(hi) => (i64::from(hi) << 32) | i64::from(l_distance_to_move as u32),
                None => i64::from(l_distance_to_move),
            };
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return INVALID_SET_FILE_POINTER;
            };
            let seek_from = match dw_move_method {
                0 => match u64::try_from(dist) {
                    Ok(p) => SeekFrom::Start(p),
                    Err(_) => {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return INVALID_SET_FILE_POINTER;
                    }
                },
                1 => SeekFrom::Current(dist),
                2 => SeekFrom::End(dist),
                _ => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return INVALID_SET_FILE_POINTER;
                }
            };
            match file_arc.lock().seek(seek_from) {
                Ok(pos) => {
                    if !lp_distance_to_move_high.is_null() {
                        // SAFETY: Validated non-null and aligned above.
                        unsafe { checked_write(lp_distance_to_move_high, (pos >> 32) as i32) };
                    }
                    host.set_last_error(ERROR_SUCCESS);
                    pos as u32
                }
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    INVALID_SET_FILE_POINTER
                }
            }
        })
    })
}

/// `kernelbase!FlushFileBuffers` (`extern "win64"`).
pub extern "win64" fn FlushFileBuffers(h_file: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            match file_arc.lock().sync_all() {
                Ok(()) => TRUE,
                Err(_) => {
                    host.set_last_error(ERROR_ACCESS_DENIED);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!SetEndOfFile` (`extern "win64"`): truncates/extends writable overlay file at current pos.
pub extern "win64" fn SetEndOfFile(h_file: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(file_arc) = host.handles.lock().get_writable_file(h_file) else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            };
            let mut f = file_arc.lock();
            let Ok(pos) = f.stream_position() else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            match f.set_len(pos) {
                Ok(()) => TRUE,
                Err(_) => {
                    host.set_last_error(ERROR_ACCESS_DENIED);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!GetFileTime` (`extern "win64"`).
///
/// # Safety
/// Non-null output `FileTime` pointers must be aligned and writable.
pub unsafe extern "win64" fn GetFileTime(
    h_file: usize,
    lp_creation: *mut FileTime,
    lp_last_access: *mut FileTime,
    lp_last_write: *mut FileTime,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let Ok(meta) = file_arc.lock().metadata() else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let (ct, at, mt) = metadata_times(&meta);
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe {
                checked_write(lp_creation, ct);
                checked_write(lp_last_access, at);
                checked_write(lp_last_write, mt);
            }
            TRUE
        })
    })
}

/// `kernelbase!SetFileTime` (`extern "win64"`): validates writable handle and succeeds cleanly.
pub extern "win64" fn SetFileTime(
    h_file: usize,
    _lp_creation: *const FileTime,
    _lp_last_access: *const FileTime,
    _lp_last_write: *const FileTime,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if host.handles.lock().get_writable_file(h_file).is_some() {
                TRUE
            } else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                FALSE
            }
        })
    })
}

/// `kernelbase!GetFileInformationByHandle` (`extern "win64"`).
///
/// # Safety
/// `lp_info` must point to a valid aligned writable [`ByHandleFileInformation`].
pub unsafe extern "win64" fn GetFileInformationByHandle(
    h_file: usize,
    lp_info: *mut ByHandleFileInformation,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Validated non-null and aligned by `checked_mut`.
            let Some(out) = (unsafe { checked_mut(lp_info) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let Ok(meta) = file_arc.lock().metadata() else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let (ct, at, mt) = metadata_times(&meta);
            let len = if meta.is_dir() { 0 } else { meta.len() };
            *out = ByHandleFileInformation {
                dw_file_attributes: if meta.is_dir() {
                    FILE_ATTRIBUTE_DIRECTORY
                } else {
                    FILE_ATTRIBUTE_NORMAL
                },
                ft_creation_time: ct,
                ft_last_access_time: at,
                ft_last_write_time: mt,
                dw_volume_serial_number: 0x4C45_4F4E,
                n_file_size_high: (len >> 32) as u32,
                n_file_size_low: len as u32,
                n_number_of_links: 1,
                n_file_index_high: 0,
                n_file_index_low: h_file as u32,
            };
            TRUE
        })
    })
}

// ---- Jailed Directory & File Mutation Ops ----------------------------------

/// `kernelbase!CreateDirectoryW` (`extern "win64"`): jailed strictly inside writable overlay.
///
/// # Safety
/// `lp_path_name` must point to a valid NUL-terminated UTF-16LE path string.
pub unsafe extern "win64" fn CreateDirectoryW(
    lp_path_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Bounded UTF-16LE read.
            let Some(raw) = (unsafe { read_utf16_z(lp_path_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            };
            let qualified = qualify_crt_path(host, &raw);
            if ov.resolve_existing_entry(&qualified).is_ok() {
                host.set_last_error(ERROR_ALREADY_EXISTS);
                return FALSE;
            }
            let target = match ov.resolve_writable_file(&qualified) {
                Ok(p) => p,
                Err(code) => {
                    host.set_last_error(code);
                    return FALSE;
                }
            };
            match fs::create_dir(&target) {
                Ok(()) => {
                    host.set_last_error(ERROR_SUCCESS);
                    TRUE
                }
                Err(e) => {
                    host.set_last_error(map_io_err_win32(&e));
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!RemoveDirectoryW` (`extern "win64"`): jailed strictly inside writable overlay.
///
/// # Safety
/// `lp_path_name` must point to a valid NUL-terminated UTF-16LE path string.
pub unsafe extern "win64" fn RemoveDirectoryW(lp_path_name: *const u16) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Bounded UTF-16LE read.
            let Some(raw) = (unsafe { read_utf16_z(lp_path_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            };
            let qualified = qualify_crt_path(host, &raw);
            let target = match ov.resolve_existing_entry(&qualified) {
                Ok(p) => p,
                Err(code) => {
                    host.set_last_error(code);
                    return FALSE;
                }
            };
            if target == ov.root() || !target.is_dir() {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            }
            match fs::remove_dir(&target) {
                Ok(()) => {
                    host.set_last_error(ERROR_SUCCESS);
                    TRUE
                }
                Err(e) => {
                    host.set_last_error(map_io_err_win32(&e));
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!DeleteFileW` (`extern "win64"`): jailed strictly inside writable overlay.
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated UTF-16LE path string.
pub unsafe extern "win64" fn DeleteFileW(lp_file_name: *const u16) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Bounded UTF-16LE read.
            let Some(raw) = (unsafe { read_utf16_z(lp_file_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            };
            let qualified = qualify_crt_path(host, &raw);
            let target = match ov.resolve_writable_file(&qualified) {
                Ok(p) => p,
                Err(code) => {
                    host.set_last_error(code);
                    return FALSE;
                }
            };
            match fs::remove_file(&target) {
                Ok(()) => {
                    host.set_last_error(ERROR_SUCCESS);
                    TRUE
                }
                Err(e) => {
                    host.set_last_error(map_io_err_win32(&e));
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!MoveFileExW` (`extern "win64"`): jailed strictly inside writable overlay.
///
/// # Safety
/// `lp_existing` and `lp_new` must be valid NUL-terminated UTF-16LE paths.
pub unsafe extern "win64" fn MoveFileExW(
    lp_existing: *const u16,
    lp_new: *const u16,
    dw_flags: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Bounded UTF-16LE reads.
            let (Some(src_raw), Some(dst_raw)) = (
                unsafe { read_utf16_z(lp_existing, MAX_PATH_UNITS) },
                unsafe { read_utf16_z(lp_new, MAX_PATH_UNITS) },
            ) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            };
            let src_q = qualify_crt_path(host, &src_raw);
            let dst_q = qualify_crt_path(host, &dst_raw);
            let src = match ov.resolve_existing_entry(&src_q) {
                Ok(p) if p != ov.root() => p,
                Ok(_) => {
                    host.set_last_error(ERROR_ACCESS_DENIED);
                    return FALSE;
                }
                Err(code) => {
                    host.set_last_error(code);
                    return FALSE;
                }
            };
            let dst = match ov.resolve_writable_file(&dst_q) {
                Ok(p) => p,
                Err(code) => {
                    host.set_last_error(code);
                    return FALSE;
                }
            };
            if dst.symlink_metadata().is_ok() && (dw_flags & MOVEFILE_REPLACE_EXISTING) == 0 {
                host.set_last_error(ERROR_ALREADY_EXISTS);
                return FALSE;
            }
            match fs::rename(&src, &dst) {
                Ok(()) => {
                    host.set_last_error(ERROR_SUCCESS);
                    TRUE
                }
                Err(e) => {
                    host.set_last_error(map_io_err_win32(&e));
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!CopyFile2` (`extern "win64"`): copies from VFS/overlay to jailed writable overlay,
/// honoring `COPYFILE2_EXTENDED_PARAMETERS::dwCopyFlags` (`COPY_FILE_FAIL_IF_EXISTS`).
///
/// # Safety
/// `pwsz_existing` and `pwsz_new` must be valid NUL-terminated UTF-16LE paths; `p_ext_params`,
/// if non-null, must point to at least 8 readable bytes (`cbSize`, `dwCopyFlags`).
pub unsafe extern "win64" fn CopyFile2(
    pwsz_existing: *const u16,
    pwsz_new: *const u16,
    p_ext_params: *const c_void,
) -> i32 {
    hle_ffi_guard(hresult_from_win32(ERROR_INVALID_PARAMETER), || {
        with_active_host(hresult_from_win32(ERROR_ACCESS_DENIED), |host| {
            // SAFETY: Bounded UTF-16LE reads.
            let (Some(src_raw), Some(dst_raw)) = (
                unsafe { read_utf16_z(pwsz_existing, MAX_PATH_UNITS) },
                unsafe { read_utf16_z(pwsz_new, MAX_PATH_UNITS) },
            ) else {
                return hresult_from_win32(ERROR_INVALID_PARAMETER);
            };
            let copy_flags = if p_ext_params.is_null() {
                0u32
            } else {
                let hdr = p_ext_params.cast::<u32>();
                if !hdr.is_aligned() {
                    return hresult_from_win32(ERROR_INVALID_PARAMETER);
                }
                // SAFETY: Validated non-null aligned `COPYFILE2_EXTENDED_PARAMETERS` header.
                let cb_size = unsafe { *hdr };
                if cb_size < 8 {
                    return hresult_from_win32(ERROR_INVALID_PARAMETER);
                }
                // SAFETY: `cb_size >= 8`, so offset 4 (`dwCopyFlags`) is readable.
                unsafe { *hdr.add(1) }
            };
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                return hresult_from_win32(ERROR_ACCESS_DENIED);
            };
            let src_q = qualify_crt_path(host, &src_raw);
            let dst_q = qualify_crt_path(host, &dst_raw);
            let src = ov
                .resolve_existing_file(&src_q)
                .or_else(|_| match host.vfs.as_ref() {
                    Some(v) => v.resolve_existing_file(&src_q),
                    None => Err(ERROR_FILE_NOT_FOUND),
                });
            let src_path = match src {
                Ok(p) => p,
                Err(code) => return hresult_from_win32(code),
            };
            let dst_path = match ov.resolve_writable_file(&dst_q) {
                Ok(p) => p,
                Err(code) => return hresult_from_win32(code),
            };
            if (copy_flags & COPY_FILE_FAIL_IF_EXISTS) != 0 && dst_path.symlink_metadata().is_ok() {
                return hresult_from_win32(ERROR_FILE_EXISTS);
            }
            match fs::copy(&src_path, &dst_path) {
                Ok(_) => 0, // S_OK
                Err(e) => hresult_from_win32(map_io_err_win32(&e)),
            }
        })
    })
}

/// `kernelbase!SetFileAttributesW` (`extern "win64"`): validates jailed target exists in overlay.
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated UTF-16LE path.
pub unsafe extern "win64" fn SetFileAttributesW(
    lp_file_name: *const u16,
    _dw_file_attributes: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: Bounded UTF-16LE read.
            let Some(raw) = (unsafe { read_utf16_z(lp_file_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(ov) = host.fs_extra.lock().writable_overlay.clone() else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            };
            let qualified = qualify_crt_path(host, &raw);
            match ov.resolve_existing_entry(&qualified) {
                Ok(_) => TRUE,
                Err(code) => {
                    host.set_last_error(code);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!CreateHardLinkW` (`extern "win64"`): unconditionally rejected to preserve jail.
pub extern "win64" fn CreateHardLinkW(
    _lp_file_name: *const u16,
    _lp_existing_file_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    with_active_host((), |h| h.set_last_error(ERROR_ACCESS_DENIED));
    FALSE
}

/// `kernelbase!CreateSymbolicLinkW` (`extern "win64"`): unconditionally rejected to preserve jail.
pub extern "win64" fn CreateSymbolicLinkW(
    _lp_symlink_file_name: *const u16,
    _lp_target_file_name: *const u16,
    _dw_flags: u32,
) -> u8 {
    with_active_host((), |h| h.set_last_error(ERROR_ACCESS_DENIED));
    0
}

/// `kernelbase!GetDiskFreeSpaceExW` (`extern "win64"`): reports deterministic 64 GiB free space.
///
/// # Safety
/// Non-null output `*mut u64` pointers must be aligned and writable.
pub unsafe extern "win64" fn GetDiskFreeSpaceExW(
    _lp_directory_name: *const u16,
    lp_free_bytes_available: *mut u64,
    lp_total_number_of_bytes: *mut u64,
    lp_total_number_of_free_bytes: *mut u64,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        const TOTAL: u64 = 512 * 1024 * 1024 * 1024;
        const FREE: u64 = 64 * 1024 * 1024 * 1024;
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe {
            checked_write(lp_free_bytes_available, FREE);
            checked_write(lp_total_number_of_bytes, TOTAL);
            checked_write(lp_total_number_of_free_bytes, FREE);
        }
        TRUE
    })
}

/// `kernelbase!GetTempPathW` (`extern "win64"`): returns jailed `"D:\\temp\\"` path.
///
/// # Safety
/// `lp_buffer` must be aligned writable for `n_buffer_length` UTF-16 units.
pub unsafe extern "win64" fn GetTempPathW(n_buffer_length: u32, lp_buffer: *mut u16) -> u32 {
    hle_ffi_guard(0, || {
        const TEMP_PATH: &str = "D:\\temp\\";
        let units: Vec<u16> = TEMP_PATH.encode_utf16().collect();
        let needed = (units.len() + 1) as u32;
        if n_buffer_length == 0 || lp_buffer.is_null() {
            return needed;
        }
        if n_buffer_length < needed {
            with_active_host((), |h| h.set_last_error(ERROR_INSUFFICIENT_BUFFER));
            return needed;
        }
        // SAFETY: Validated non-null, aligned, and bounded.
        let Some(dst) = (unsafe { checked_slice_mut(lp_buffer, n_buffer_length as usize) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        };
        dst[..units.len()].copy_from_slice(&units);
        dst[units.len()] = 0;
        units.len() as u32
    })
}

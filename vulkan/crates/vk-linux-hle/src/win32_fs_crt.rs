//! Native Linux x86-64 **`extern "win64"`** Win32 process startup, extended file I/O,
//! directory enumeration, UTF-8/UTF-16 transcoding, and CSPRNG shims.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::fs::{self, Metadata};
use std::io::{Seek, SeekFrom, Write};
use std::mem::{offset_of, size_of};
use std::ptr;

use rustc_hash::FxHashMap;

use crate::abi::{
    ERROR_ACCESS_DENIED, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NO_MORE_FILES, ERROR_NOT_SUPPORTED,
    ERROR_PATH_NOT_FOUND, ERROR_SUCCESS, FALSE, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_NORMAL,
    INVALID_FILE_ATTRIBUTES, INVALID_HANDLE_VALUE, STD_ERROR_HANDLE, STD_INPUT_HANDLE,
    STD_OUTPUT_HANDLE, TRUE, checked_mut, checked_slice, checked_slice_mut, checked_write,
    hle_ffi_guard, read_utf16_z,
};
use crate::host_state::with_active_host;
use crate::threads::ExitThread;
use crate::vfs::SandboxedVfs;
pub use crate::win32_encoding::{BCryptGenRandom, MultiByteToWideChar, WideCharToMultiByte};

const MAX_PATH_WIN32: usize = 260;
const MAX_PATH_UNITS: usize = 4096;
const FILE_BEGIN: u32 = 0;
const FILE_CURRENT: u32 = 1;
const FILE_END: u32 = 2;

/// Pseudo-handle returned by `GetStdHandle(STD_INPUT_HANDLE)`.
pub const STDIN_PSEUDO_HANDLE: usize = 0xFFFF_FFF0;
/// Pseudo-handle returned by `GetStdHandle(STD_OUTPUT_HANDLE)`.
pub const STDOUT_PSEUDO_HANDLE: usize = 0xFFFF_FFF1;
/// Pseudo-handle returned by `GetStdHandle(STD_ERROR_HANDLE)`.
pub const STDERR_PSEUDO_HANDLE: usize = 0xFFFF_FFF2;

/// Windows x86-64 `STARTUPINFOW` (104 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StartupInfoW {
    pub cb: u32,
    pub _pad0: u32,
    pub lp_reserved: *mut u16,
    pub lp_desktop: *mut u16,
    pub lp_title: *mut u16,
    pub dw_x: u32,
    pub dw_y: u32,
    pub dw_x_size: u32,
    pub dw_y_size: u32,
    pub dw_x_count_chars: u32,
    pub dw_y_count_chars: u32,
    pub dw_fill_attribute: u32,
    pub dw_flags: u32,
    pub w_show_window: u16,
    pub cb_reserved2: u16,
    pub _pad1: u32,
    pub lp_reserved2: *mut u8,
    pub h_std_input: usize,
    pub h_std_output: usize,
    pub h_std_error: usize,
}

/// Windows `FILETIME` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FileTime {
    pub dw_low_date_time: u32,
    pub dw_high_date_time: u32,
}

/// Windows `WIN32_FILE_ATTRIBUTE_DATA` (36 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Win32FileAttributeData {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FileTime,
    pub ft_last_access_time: FileTime,
    pub ft_last_write_time: FileTime,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
}

/// Windows `WIN32_FIND_DATAW` (592 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Win32FindDataW {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FileTime,
    pub ft_last_access_time: FileTime,
    pub ft_last_write_time: FileTime,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
    pub dw_reserved0: u32,
    pub dw_reserved1: u32,
    pub c_file_name: [u16; MAX_PATH_WIN32],
    pub c_alternate_file_name: [u16; 14],
}

const _: () = {
    assert!(size_of::<StartupInfoW>() == 104);
    assert!(offset_of!(StartupInfoW, h_std_input) == 0x50);
    assert!(offset_of!(StartupInfoW, h_std_output) == 0x58);
    assert!(offset_of!(StartupInfoW, h_std_error) == 0x60);
    assert!(size_of::<Win32FileAttributeData>() == 36);
    assert!(size_of::<Win32FindDataW>() == 592);
    assert!(offset_of!(Win32FindDataW, c_file_name) == 0x2C);
};

struct FindEntryItem {
    name: String,
    is_dir: bool,
    size: u64,
}

struct FindEnumeration {
    entries: Vec<FindEntryItem>,
    cursor: usize,
}

/// Scoped host state for writable VFS overlay, `FindFirstFileW` enumerations, command line,
/// environment block allocations, and captured `ExitProcess` code.
pub struct HostFsExtra {
    pub(crate) writable_overlay: Option<SandboxedVfs>,
    next_find_handle: usize,
    find_handles: FxHashMap<usize, FindEnumeration>,
    // Stable heap-allocated NUL-terminated strings returned by `GetCommandLineA/W` + append-only
    // retired arena so previously returned guest raw pointers never dangle on `set_command_line`.
    cmd_line_a: Box<[u8]>,
    cmd_line_w: Box<[u16]>,
    retired_cmd_a: Vec<Box<[u8]>>,
    retired_cmd_w: Vec<Box<[u16]>>,
    // Environment blocks allocated by `GetEnvironmentStringsW` and freed by `FreeEnvironmentStringsW`.
    env_blocks: FxHashMap<usize, Box<[u16]>>,
    pub(crate) exit_process_code: Option<u32>,
    pub(crate) stdout_capture: Vec<u8>,
    pub(crate) stderr_capture: Vec<u8>,
}

impl HostFsExtra {
    pub(crate) fn new() -> Self {
        let default_cmd = "guest.exe";
        let mut a = default_cmd.as_bytes().to_vec();
        a.push(0);
        let mut w: Vec<u16> = default_cmd.encode_utf16().collect();
        w.push(0);
        Self {
            writable_overlay: None,
            next_find_handle: 0x0020_0000,
            find_handles: FxHashMap::default(),
            cmd_line_a: a.into_boxed_slice(),
            cmd_line_w: w.into_boxed_slice(),
            retired_cmd_a: Vec::new(),
            retired_cmd_w: Vec::new(),
            env_blocks: FxHashMap::default(),
            exit_process_code: None,
            stdout_capture: Vec::new(),
            stderr_capture: Vec::new(),
        }
    }

    pub(crate) fn set_command_line(&mut self, cmd: &str) {
        let mut a = cmd.as_bytes().to_vec();
        a.push(0);
        let mut w: Vec<u16> = cmd.encode_utf16().collect();
        w.push(0);
        let old_a = std::mem::replace(&mut self.cmd_line_a, a.into_boxed_slice());
        let old_w = std::mem::replace(&mut self.cmd_line_w, w.into_boxed_slice());
        self.retired_cmd_a.push(old_a);
        self.retired_cmd_w.push(old_w);
    }

    fn alloc_find_handle(&mut self, entries: Vec<FindEntryItem>) -> usize {
        let h = self.next_find_handle;
        self.next_find_handle = self.next_find_handle.wrapping_add(4);
        if self.next_find_handle == 0 || self.next_find_handle == INVALID_HANDLE_VALUE {
            self.next_find_handle = 0x0020_0000;
        }
        self.find_handles
            .insert(h, FindEnumeration { entries, cursor: 0 });
        h
    }
}

fn fill_find_data(item: &FindEntryItem) -> Win32FindDataW {
    let mut name_buf = [0u16; MAX_PATH_WIN32];
    for (dst, ch) in name_buf.iter_mut().take(MAX_PATH_WIN32 - 1).zip(item.name.encode_utf16()) {
        *dst = ch;
    }
    Win32FindDataW {
        dw_file_attributes: if item.is_dir { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL },
        ft_creation_time: FileTime::default(),
        ft_last_access_time: FileTime::default(),
        ft_last_write_time: FileTime::default(),
        n_file_size_high: (item.size >> 32) as u32,
        n_file_size_low: item.size as u32,
        dw_reserved0: 0,
        dw_reserved1: 0,
        c_file_name: name_buf,
        c_alternate_file_name: [0u16; 14],
    }
}

fn metadata_to_attr_data(meta: &Metadata) -> Win32FileAttributeData {
    let len = if meta.is_dir() { 0 } else { meta.len() };
    Win32FileAttributeData {
        dw_file_attributes: if meta.is_dir() { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL },
        ft_creation_time: FileTime::default(),
        ft_last_access_time: FileTime::default(),
        ft_last_write_time: FileTime::default(),
        n_file_size_high: (len >> 32) as u32,
        n_file_size_low: len as u32,
    }
}

fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

// ---- Process Startup & Module Info -----------------------------------------

/// `kernelbase!GetStdHandle` (`extern "win64"`).
pub extern "win64" fn GetStdHandle(n_std_handle: u32) -> usize {
    match n_std_handle {
        STD_INPUT_HANDLE => STDIN_PSEUDO_HANDLE,
        STD_OUTPUT_HANDLE => STDOUT_PSEUDO_HANDLE,
        STD_ERROR_HANDLE => STDERR_PSEUDO_HANDLE,
        _ => INVALID_HANDLE_VALUE,
    }
}

/// `kernelbase!GetStartupInfoW` (`extern "win64"`).
///
/// # Safety
/// `lp_startup_info` must point to a valid 8-byte aligned writable [`StartupInfoW`].
pub unsafe extern "win64" fn GetStartupInfoW(lp_startup_info: *mut StartupInfoW) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        if let Some(info) = unsafe { checked_mut(lp_startup_info) } {
            *info = StartupInfoW {
                cb: size_of::<StartupInfoW>() as u32,
                _pad0: 0,
                lp_reserved: ptr::null_mut(),
                lp_desktop: ptr::null_mut(),
                lp_title: ptr::null_mut(),
                dw_x: 0,
                dw_y: 0,
                dw_x_size: 0,
                dw_y_size: 0,
                dw_x_count_chars: 0,
                dw_y_count_chars: 0,
                dw_fill_attribute: 0,
                dw_flags: 0,
                w_show_window: 1,
                cb_reserved2: 0,
                _pad1: 0,
                lp_reserved2: ptr::null_mut(),
                h_std_input: STDIN_PSEUDO_HANDLE,
                h_std_output: STDOUT_PSEUDO_HANDLE,
                h_std_error: STDERR_PSEUDO_HANDLE,
            };
        }
    });
}

/// `kernelbase!GetCommandLineA` (`extern "win64"`).
pub extern "win64" fn GetCommandLineA() -> *const u8 {
    hle_ffi_guard(c"guest.exe".as_ptr().cast::<u8>(), || {
        with_active_host(c"guest.exe".as_ptr().cast::<u8>(), |host| {
            host.fs_extra.lock().cmd_line_a.as_ptr()
        })
    })
}

/// `kernelbase!GetCommandLineW` (`extern "win64"`).
pub extern "win64" fn GetCommandLineW() -> *const u16 {
    static FALLBACK_W: [u16; 10] = [
        b'g' as u16, b'u' as u16, b'e' as u16, b's' as u16, b't' as u16, b'.' as u16, b'e' as u16,
        b'x' as u16, b'e' as u16, 0,
    ];
    hle_ffi_guard(FALLBACK_W.as_ptr(), || {
        with_active_host(FALLBACK_W.as_ptr(), |host| {
            host.fs_extra.lock().cmd_line_w.as_ptr()
        })
    })
}

/// `kernelbase!GetEnvironmentStringsW` (`extern "win64"`).
pub extern "win64" fn GetEnvironmentStringsW() -> *mut u16 {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            // Minimal deterministic double-NUL-terminated environment block.
            let mut units: Vec<u16> = "OS=Windows_NT\0".encode_utf16().collect();
            units.push(0);
            let mut boxed = units.into_boxed_slice();
            let ptr = boxed.as_mut_ptr();
            host.fs_extra.lock().env_blocks.insert(ptr as usize, boxed);
            ptr
        })
    })
}

/// `kernelbase!FreeEnvironmentStringsW` (`extern "win64"`).
///
/// # Safety
/// `penv` must be a pointer returned by [`GetEnvironmentStringsW`] or null.
pub unsafe extern "win64" fn FreeEnvironmentStringsW(penv: *mut u16) -> i32 {
    hle_ffi_guard(FALSE, || {
        if penv.is_null() {
            return TRUE;
        }
        with_active_host(FALSE, |host| {
            let removed = host.fs_extra.lock().env_blocks.remove(&(penv as usize));
            i32::from(removed.is_some())
        })
    })
}

/// `kernelbase!GetModuleFileNameA` (`extern "win64"`).
///
/// # Safety
/// `lp_filename` must point to `n_size` writable bytes.
pub unsafe extern "win64" fn GetModuleFileNameA(
    h_module: usize,
    lp_filename: *mut u8,
    n_size: u32,
) -> u32 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if n_size == 0 {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: Validated non-null and bounded.
            let Some(out) = (unsafe { checked_slice_mut(lp_filename, n_size as usize) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            let name = resolve_module_path_str(host, h_module);
            let bytes = name.as_bytes();
            let cap = (n_size as usize) - 1;
            let copy_len = bytes.len().min(cap);
            out[..copy_len].copy_from_slice(&bytes[..copy_len]);
            out[copy_len] = 0;
            if bytes.len() > cap {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                n_size
            } else {
                host.set_last_error(ERROR_SUCCESS);
                copy_len as u32
            }
        })
    })
}

/// `kernelbase!GetModuleFileNameW` (`extern "win64"`).
///
/// # Safety
/// `lp_filename` must point to `n_size` writable `u16` code units.
pub unsafe extern "win64" fn GetModuleFileNameW(
    h_module: usize,
    lp_filename: *mut u16,
    n_size: u32,
) -> u32 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if n_size == 0 {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            // SAFETY: Validated non-null, aligned, and bounded.
            let Some(out) = (unsafe { checked_slice_mut(lp_filename, n_size as usize) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            let name = resolve_module_path_str(host, h_module);
            let units: Vec<u16> = name.encode_utf16().collect();
            let cap = (n_size as usize) - 1;
            let copy_len = units.len().min(cap);
            out[..copy_len].copy_from_slice(&units[..copy_len]);
            out[copy_len] = 0;
            if units.len() > cap {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                n_size
            } else {
                host.set_last_error(ERROR_SUCCESS);
                copy_len as u32
            }
        })
    })
}

fn resolve_module_path_str(host: &crate::host_state::HleHostState, h_module: usize) -> String {
    if h_module == 0 || h_module == host.modules.lock().main_module_handle() {
        format!("D:\\{}", host.main_module_name.lock())
    } else if let Some(n) = host.modules.lock().lookup_name(h_module) {
        format!("D:\\{n}.dll")
    } else {
        format!("D:\\{}", host.main_module_name.lock())
    }
}

/// `kernelbase!ExitProcess` (`extern "win64"`): records the guest exit code on `HleHostState`
/// and cleanly exits the guest thread via [`ExitThread`] (never aborting the host process).
pub extern "win64" fn ExitProcess(u_exit_code: u32) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            host.fs_extra.lock().exit_process_code = Some(u_exit_code);
        });
    });
    ExitThread(u_exit_code);
}

// ---- Extended File I/O -----------------------------------------------------

/// `kernelbase!WriteFile` (`extern "win64"`): writes to stdout/stderr pseudo-handles or a
/// writable-overlay file handle. Read-only VFS handles fail cleanly with `ERROR_ACCESS_DENIED`.
///
/// # Safety
/// `lp_buffer` must point to `n_number_of_bytes_to_write` readable bytes;
/// `lp_number_of_bytes_written` may be null or a valid 4-byte aligned writable `*mut u32`.
pub unsafe extern "win64" fn WriteFile(
    h_file: usize,
    lp_buffer: *const u8,
    n_number_of_bytes_to_write: u32,
    lp_number_of_bytes_written: *mut u32,
    lp_overlapped: *mut c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if !lp_overlapped.is_null() {
                host.set_last_error(ERROR_NOT_SUPPORTED);
                return FALSE;
            }
            if !lp_number_of_bytes_written.is_null() && !lp_number_of_bytes_written.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            // SAFETY: Validated non-null/aligned/bounded by `checked_slice`.
            let Some(data) =
                (unsafe { checked_slice(lp_buffer, n_number_of_bytes_to_write as usize) })
            else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            if h_file == STDOUT_PSEUDO_HANDLE || h_file == STDERR_PSEUDO_HANDLE {
                let mut extra = host.fs_extra.lock();
                if h_file == STDOUT_PSEUDO_HANDLE {
                    extra.stdout_capture.extend_from_slice(data);
                } else {
                    extra.stderr_capture.extend_from_slice(data);
                }
                // SAFETY: Alignment validated above.
                unsafe { checked_write(lp_number_of_bytes_written, data.len() as u32) };
                return TRUE;
            }
            if let Some(file_arc) = host.handles.lock().get_writable_file(h_file) {
                let mut f = file_arc.lock();
                match f.write(data) {
                    Ok(n) => {
                        // SAFETY: Alignment validated above.
                        unsafe { checked_write(lp_number_of_bytes_written, n as u32) };
                        return TRUE;
                    }
                    Err(_) => {
                        host.set_last_error(ERROR_ACCESS_DENIED);
                        return FALSE;
                    }
                }
            }
            if host.handles.lock().get_file(h_file).is_some() {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return FALSE;
            }
            host.set_last_error(ERROR_INVALID_HANDLE);
            FALSE
        })
    })
}

/// `kernelbase!SetFilePointerEx` (`extern "win64"`).
///
/// # Safety
/// `lp_new_file_pointer` may be null or a valid 8-byte aligned writable `*mut i64`.
pub unsafe extern "win64" fn SetFilePointerEx(
    h_file: usize,
    li_distance_to_move: i64,
    lp_new_file_pointer: *mut i64,
    dw_move_method: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if !lp_new_file_pointer.is_null() && !lp_new_file_pointer.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let Some(file_arc) = host.handles.lock().get_any_file(h_file) else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            let seek_from = match dw_move_method {
                FILE_BEGIN => match u64::try_from(li_distance_to_move) {
                    Ok(pos) => SeekFrom::Start(pos),
                    Err(_) => {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return FALSE;
                    }
                },
                FILE_CURRENT => SeekFrom::Current(li_distance_to_move),
                FILE_END => SeekFrom::End(li_distance_to_move),
                _ => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
            };
            match file_arc.lock().seek(seek_from) {
                Ok(new_pos) => {
                    // SAFETY: Alignment validated above.
                    unsafe { checked_write(lp_new_file_pointer, new_pos as i64) };
                    TRUE
                }
                Err(_) => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    FALSE
                }
            }
        })
    })
}

fn lookup_entry_metadata(
    host: &crate::host_state::HleHostState,
    raw_path: &str,
) -> Result<Metadata, u32> {
    let target = crate::vfs::classify_guest_drive(raw_path);
    if target != crate::vfs::DriveTarget::GameReadOnly
        && let Some(ref overlay) = host.fs_extra.lock().writable_overlay
        && let Ok(p) = overlay.resolve_existing_entry(raw_path)
        && let Ok(m) = fs::metadata(p)
    {
        return Ok(m);
    }
    if target == crate::vfs::DriveTarget::WritableOverlay {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    let Some(ref vfs) = host.vfs else {
        return Err(ERROR_FILE_NOT_FOUND);
    };
    let p = vfs.resolve_existing_entry(raw_path)?;
    fs::metadata(p).map_err(|_| ERROR_FILE_NOT_FOUND)
}

/// `kernelbase!GetFileAttributesW` (`extern "win64"`).
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated UTF-16LE path.
pub unsafe extern "win64" fn GetFileAttributesW(lp_file_name: *const u16) -> u32 {
    hle_ffi_guard(INVALID_FILE_ATTRIBUTES, || {
        with_active_host(INVALID_FILE_ATTRIBUTES, |host| {
            // SAFETY: Bounded UTF-16LE read.
            let Some(path) = (unsafe { read_utf16_z(lp_file_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_FILE_ATTRIBUTES;
            };
            match lookup_entry_metadata(host, &path) {
                Ok(m) => {
                    host.set_last_error(ERROR_SUCCESS);
                    if m.is_dir() {
                        FILE_ATTRIBUTE_DIRECTORY
                    } else {
                        FILE_ATTRIBUTE_NORMAL
                    }
                }
                Err(code) => {
                    host.set_last_error(code);
                    INVALID_FILE_ATTRIBUTES
                }
            }
        })
    })
}

/// `kernelbase!GetFileAttributesExW` (`extern "win64"`).
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated UTF-16LE path; `lp_file_information` must
/// point to a valid 4-byte aligned writable [`Win32FileAttributeData`].
pub unsafe extern "win64" fn GetFileAttributesExW(
    lp_file_name: *const u16,
    f_info_level_id: u32,
    lp_file_information: *mut c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if f_info_level_id != 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            // SAFETY: Bounded UTF-16LE read.
            let Some(path) = (unsafe { read_utf16_z(lp_file_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let out_ptr = lp_file_information.cast::<Win32FileAttributeData>();
            if out_ptr.is_null() || !out_ptr.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            match lookup_entry_metadata(host, &path) {
                Ok(m) => {
                    // SAFETY: Non-null and aligned verified above.
                    unsafe { checked_write(out_ptr, metadata_to_attr_data(&m)) };
                    host.set_last_error(ERROR_SUCCESS);
                    TRUE
                }
                Err(code) => {
                    host.set_last_error(code);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!FindFirstFileW` (`extern "win64"`).
///
/// # Safety
/// `lp_file_name` must point to a valid NUL-terminated UTF-16LE glob path; `lp_find_file_data`
/// must point to a valid 4-byte aligned writable [`Win32FindDataW`].
pub unsafe extern "win64" fn FindFirstFileW(
    lp_file_name: *const u16,
    lp_find_file_data: *mut Win32FindDataW,
) -> usize {
    hle_ffi_guard(INVALID_HANDLE_VALUE, || {
        with_active_host(INVALID_HANDLE_VALUE, |host| {
            // SAFETY: Bounded UTF-16LE read.
            let Some(raw) = (unsafe { read_utf16_z(lp_file_name, MAX_PATH_UNITS) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            };
            if lp_find_file_data.is_null() || !lp_find_file_data.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            }
            let Ok(stripped) = crate::vfs::strip_verbatim_local_prefix(&raw) else {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return INVALID_HANDLE_VALUE;
            };
            if stripped.starts_with('/') || stripped.starts_with('\\') {
                host.set_last_error(ERROR_ACCESS_DENIED);
                return INVALID_HANDLE_VALUE;
            }
            let norm = stripped.replace('\\', "/");
            let (dir_part, pat) = match norm.rsplit_once('/') {
                Some((d, p)) => (if d.is_empty() { "." } else { d }, p),
                None => (".", norm.as_str()),
            };
            if pat.is_empty() || pat.contains("..") {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return INVALID_HANDLE_VALUE;
            }
            let mut results = Vec::new();
            let mut seen = rustc_hash::FxHashSet::default();
            let mut collect_from = |vfs: &SandboxedVfs| {
                if let Ok(dir_path) = vfs.resolve_existing_entry(dir_part)
                    && dir_path.is_dir()
                    && let Ok(rd) = fs::read_dir(dir_path)
                {
                    for entry in rd.flatten() {
                        let fname = entry.file_name().to_string_lossy().into_owned();
                        if glob_match_ci(pat, &fname)
                            && seen.insert(fname.to_ascii_lowercase())
                            && let Ok(meta) = entry.metadata()
                        {
                            results.push(FindEntryItem {
                                name: fname,
                                is_dir: meta.is_dir(),
                                size: if meta.is_dir() { 0 } else { meta.len() },
                            });
                        }
                    }
                }
            };
            let target = crate::vfs::classify_guest_drive(&raw);
            let overlay = host.fs_extra.lock().writable_overlay.clone();
            if target != crate::vfs::DriveTarget::GameReadOnly
                && let Some(ref ov) = overlay
            {
                collect_from(ov);
            }
            if target != crate::vfs::DriveTarget::WritableOverlay
                && let Some(ref ro) = host.vfs
            {
                collect_from(ro);
            }
            if results.is_empty() {
                host.set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_HANDLE_VALUE;
            }
            results.sort_by(|a, b| a.name.cmp(&b.name));
            let first = fill_find_data(&results[0]);
            // SAFETY: Non-null and aligned validated above.
            unsafe { checked_write(lp_find_file_data, first) };
            let remaining = results.into_iter().skip(1).collect();
            host.set_last_error(ERROR_SUCCESS);
            host.fs_extra.lock().alloc_find_handle(remaining)
        })
    })
}

/// `kernelbase!FindNextFileW` (`extern "win64"`).
///
/// # Safety
/// `lp_find_file_data` must point to a valid 4-byte aligned writable [`Win32FindDataW`].
pub unsafe extern "win64" fn FindNextFileW(
    h_find_file: usize,
    lp_find_file_data: *mut Win32FindDataW,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if lp_find_file_data.is_null() || !lp_find_file_data.is_aligned() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let mut extra = host.fs_extra.lock();
            let Some(enum_state) = extra.find_handles.get_mut(&h_find_file) else {
                drop(extra);
                host.set_last_error(ERROR_INVALID_HANDLE);
                return FALSE;
            };
            if enum_state.cursor >= enum_state.entries.len() {
                drop(extra);
                host.set_last_error(ERROR_NO_MORE_FILES);
                return FALSE;
            }
            let data = fill_find_data(&enum_state.entries[enum_state.cursor]);
            enum_state.cursor += 1;
            drop(extra);
            // SAFETY: Non-null and aligned validated above.
            unsafe { checked_write(lp_find_file_data, data) };
            TRUE
        })
    })
}

/// `kernelbase!FindClose` (`extern "win64"`).
pub extern "win64" fn FindClose(h_find_file: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if host.fs_extra.lock().find_handles.remove(&h_find_file).is_some() {
                TRUE
            } else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                FALSE
            }
        })
    })
}

/// Helper mapping `std::io::ErrorKind` (and Unix `ELOOP`) for overlay file opens.
pub(crate) fn map_io_err_win32(err: &std::io::Error) -> u32 {
    #[cfg(unix)]
    if err.raw_os_error() == Some(libc::ELOOP) {
        return ERROR_ACCESS_DENIED;
    }
    match err.kind() {
        std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
        std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
        std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
        _ => ERROR_PATH_NOT_FOUND,
    }
}

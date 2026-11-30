//! Native Linux x86-64 **`extern "win64"`** UCRT `__stdio_common_v*printf*` shims
//! delegating to [`crate::win32_crt_fmt`].

#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::abi::{checked_slice_mut, hle_ffi_guard, read_ascii_z, read_utf16_z};
use crate::win32_crt_fmt::format_win64_printf;
use crate::win32_crt_stdio::write_bytes_to_stream;

const MAX_FMT_LEN: usize = 65_536;
const CRT_PRINTF_STANDARD_SNPRINTF: u64 = 0x0002;

unsafe fn write_narrow_fmt_output(
    options: u64,
    buf: *mut u8,
    buf_cnt: usize,
    max_cnt: usize,
    formatted: &str,
    secure: bool,
    truncate_mode: bool,
) -> i32 {
    let bytes = formatted.as_bytes();
    let total = bytes.len();
    if buf.is_null() || buf_cnt == 0 {
        return if secure { -1 } else { total as i32 };
    }
    // SAFETY: Caller supplies writable `buf` of `buf_cnt` bytes.
    let Some(dst) = (unsafe { checked_slice_mut(buf, buf_cnt) }) else {
        return -1;
    };
    let effective_limit = if max_cnt == usize::MAX {
        buf_cnt.saturating_sub(1)
    } else {
        max_cnt.min(buf_cnt.saturating_sub(1))
    };
    if total > effective_limit {
        if secure && !truncate_mode {
            dst[0] = 0;
            return -1;
        }
        let copy_len = effective_limit;
        dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
        dst[copy_len] = 0;
        if secure {
            return -1;
        }
        return if (options & CRT_PRINTF_STANDARD_SNPRINTF) != 0 {
            total as i32
        } else {
            -1
        };
    }
    dst[..total].copy_from_slice(bytes);
    dst[total] = 0;
    total as i32
}

unsafe fn write_wide_fmt_output(
    options: u64,
    buf: *mut u16,
    buf_cnt: usize,
    max_cnt: usize,
    formatted: &str,
    secure: bool,
    truncate_mode: bool,
) -> i32 {
    let units: Vec<u16> = formatted.encode_utf16().collect();
    let total = units.len();
    if buf.is_null() || buf_cnt == 0 {
        return if secure { -1 } else { total as i32 };
    }
    // SAFETY: Caller supplies writable aligned `buf` of `buf_cnt` u16 units.
    let Some(dst) = (unsafe { checked_slice_mut(buf, buf_cnt) }) else {
        return -1;
    };
    let effective_limit = if max_cnt == usize::MAX {
        buf_cnt.saturating_sub(1)
    } else {
        max_cnt.min(buf_cnt.saturating_sub(1))
    };
    if total > effective_limit {
        if secure && !truncate_mode {
            dst[0] = 0;
            return -1;
        }
        let copy_len = effective_limit;
        dst[..copy_len].copy_from_slice(&units[..copy_len]);
        dst[copy_len] = 0;
        if secure {
            return -1;
        }
        return if (options & CRT_PRINTF_STANDARD_SNPRINTF) != 0 {
            total as i32
        } else {
            -1
        };
    }
    dst[..total].copy_from_slice(&units);
    dst[total] = 0;
    total as i32
}

/// `ucrtbase!__stdio_common_vfprintf` (`extern "win64"`).
///
/// # Safety
/// `format` must be a valid NUL-terminated format string matching `va_list`.
pub unsafe extern "win64" fn crt_stdio_common_vfprintf(
    _options: u64,
    stream: *mut c_void,
    format: *const u8,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded C string read.
        let Some(fmt) = (unsafe { read_ascii_z(format, MAX_FMT_LEN) }) else {
            return -1;
        };
        // SAFETY: Formatting caller `va_list` per `fmt`.
        let out = unsafe { format_win64_printf(&fmt, va_list, false) };
        let bytes = out.as_bytes();
        let written = write_bytes_to_stream(stream, bytes);
        if written < bytes.len() {
            -1
        } else {
            written as i32
        }
    })
}

/// `ucrtbase!__stdio_common_vfwprintf` (`extern "win64"`).
///
/// # Safety
/// `format` must be a valid NUL-terminated UTF-16LE format string matching `va_list`.
pub unsafe extern "win64" fn crt_stdio_common_vfwprintf(
    _options: u64,
    stream: *mut c_void,
    format: *const u16,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(fmt) = (unsafe { read_utf16_z(format, MAX_FMT_LEN) }) else {
            return -1;
        };
        // SAFETY: Formatting caller `va_list` per `fmt`.
        let out = unsafe { format_win64_printf(&fmt, va_list, true) };
        let bytes = out.as_bytes();
        let written = write_bytes_to_stream(stream, bytes);
        if written < bytes.len() {
            -1
        } else {
            out.encode_utf16().count() as i32
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn common_vsprintf_impl(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    max_count: usize,
    format: *const u8,
    va_list: *const c_void,
    secure: bool,
    truncate_mode: bool,
) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded C string read.
        let Some(fmt) = (unsafe { read_ascii_z(format, MAX_FMT_LEN) }) else {
            return -1;
        };
        // SAFETY: Formatting caller `va_list` per `fmt`.
        let out = unsafe { format_win64_printf(&fmt, va_list, false) };
        // SAFETY: Writing into validated `buffer`.
        unsafe {
            write_narrow_fmt_output(
                options,
                buffer,
                buffer_count,
                max_count,
                &out,
                secure,
                truncate_mode,
            )
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn common_vswprintf_impl(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    max_count: usize,
    format: *const u16,
    va_list: *const c_void,
    secure: bool,
    truncate_mode: bool,
) -> i32 {
    hle_ffi_guard(-1, || {
        // SAFETY: Bounded UTF-16LE read.
        let Some(fmt) = (unsafe { read_utf16_z(format, MAX_FMT_LEN) }) else {
            return -1;
        };
        // SAFETY: Formatting caller `va_list` per `fmt`.
        let out = unsafe { format_win64_printf(&fmt, va_list, true) };
        // SAFETY: Writing into validated `buffer`.
        unsafe {
            write_wide_fmt_output(
                options,
                buffer,
                buffer_count,
                max_count,
                &out,
                secure,
                truncate_mode,
            )
        }
    })
}

/// `ucrtbase!__stdio_common_vsprintf` (`extern "win64"`).
///
/// # Safety
/// `buffer` must be writable for `buffer_count` bytes (or null for length query).
pub unsafe extern "win64" fn crt_stdio_common_vsprintf(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    // SAFETY: Delegates to `common_vsprintf_impl`.
    unsafe {
        common_vsprintf_impl(options, buffer, buffer_count, usize::MAX, format, va_list, false, true)
    }
}

/// `ucrtbase!__stdio_common_vsprintf_s` (`extern "win64"`).
///
/// # Safety
/// `buffer` must be writable for `buffer_count` bytes.
pub unsafe extern "win64" fn crt_stdio_common_vsprintf_s(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    // SAFETY: Delegates to `common_vsprintf_impl` (non-truncating secure mode).
    unsafe {
        common_vsprintf_impl(options, buffer, buffer_count, usize::MAX, format, va_list, true, false)
    }
}

/// `ucrtbase!__stdio_common_vsnprintf_s` (`extern "win64"`).
///
/// # Safety
/// `buffer` must be writable for `buffer_count` bytes.
pub unsafe extern "win64" fn crt_stdio_common_vsnprintf_s(
    options: u64,
    buffer: *mut u8,
    buffer_count: usize,
    max_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    // SAFETY: Delegates to `common_vsprintf_impl` (truncation allowed when `max_count == _TRUNCATE`).
    unsafe {
        common_vsprintf_impl(
            options,
            buffer,
            buffer_count,
            max_count,
            format,
            va_list,
            true,
            max_count == usize::MAX,
        )
    }
}

/// `ucrtbase!__stdio_common_vswprintf` (`extern "win64"`).
///
/// # Safety
/// `buffer` must be writable for `buffer_count` UTF-16 units (or null for length query).
pub unsafe extern "win64" fn crt_stdio_common_vswprintf(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    format: *const u16,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    // SAFETY: Delegates to `common_vswprintf_impl`.
    unsafe {
        common_vswprintf_impl(options, buffer, buffer_count, usize::MAX, format, va_list, false, true)
    }
}

/// `ucrtbase!__stdio_common_vswprintf_s` (`extern "win64"`).
///
/// # Safety
/// `buffer` must be writable for `buffer_count` UTF-16 units.
pub unsafe extern "win64" fn crt_stdio_common_vswprintf_s(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    format: *const u16,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    // SAFETY: Delegates to `common_vswprintf_impl` (non-truncating secure mode).
    unsafe {
        common_vswprintf_impl(options, buffer, buffer_count, usize::MAX, format, va_list, true, false)
    }
}

/// `ucrtbase!__stdio_common_vsnwprintf_s` (`extern "win64"`).
///
/// # Safety
/// `buffer` must be writable for `buffer_count` UTF-16 units.
pub unsafe extern "win64" fn crt_stdio_common_vsnwprintf_s(
    options: u64,
    buffer: *mut u16,
    buffer_count: usize,
    max_count: usize,
    format: *const u16,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    // SAFETY: Delegates to `common_vswprintf_impl`.
    unsafe {
        common_vswprintf_impl(
            options,
            buffer,
            buffer_count,
            max_count,
            format,
            va_list,
            true,
            max_count == usize::MAX,
        )
    }
}

//! Native Linux x86-64 **`extern "win64"`** UCRT time & calendar formatting shims
//! (`_difftime64`, `_ftime64`, `_gmtime64`, `_gmtime64_s`, `_localtime64_s`, `_mkgmtime64`,
//! `_mktime64`, `strftime`, `_Strftime`, `_Wcsftime`).

#![allow(non_snake_case)]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::abi::{
    checked_mut, checked_ref, checked_slice_mut, hle_ffi_guard, read_ascii_z, read_utf16_z,
};
use crate::win32_crt_stdio::set_crt_errno;

const EINVAL: i32 = 22;
/// MSVC UCRT upper limit for 64-bit timestamps (`3000-12-31 23:59:59 UTC`).
const MAX_TIME64_SECS: i64 = 32_536_799_999;

/// MSVC `struct tm` (36 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrtTm {
    pub tm_sec: i32,
    pub tm_min: i32,
    pub tm_hour: i32,
    pub tm_mday: i32,
    pub tm_mon: i32,
    pub tm_year: i32,
    pub tm_wday: i32,
    pub tm_yday: i32,
    pub tm_isdst: i32,
}

/// MSVC `struct __timeb64` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CrtTimeb64 {
    pub time: i64,
    pub millitm: u16,
    pub timezone: i16,
    pub dstflag: i16,
    pub _pad: u16,
}

const _: () = {
    assert!(std::mem::size_of::<CrtTm>() == 36);
    assert!(std::mem::size_of::<CrtTimeb64>() == 16);
};

thread_local! {
    static TLS_TM: UnsafeCell<CrtTm> = const { UnsafeCell::new(CrtTm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 1,
        tm_mon: 0,
        tm_year: 70,
        tm_wday: 4,
        tm_yday: 0,
        tm_isdst: 0,
    }) };
}

/// Converts Unix epoch seconds (UTC) into a civil [`CrtTm`] using Howard Hinnant's exact algorithm.
pub(crate) fn unix_secs_to_tm(secs: i64) -> CrtTm {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = (rem / 3600) as i32;
    let min = ((rem % 3600) / 60) as i32;
    let sec = (rem % 60) as i32;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    let wday = (days + 4).rem_euclid(7) as i32;
    let jan1_days = days_from_civil(year, 1, 1);
    let yday = (days - jan1_days) as i32;

    CrtTm {
        tm_sec: sec,
        tm_min: min,
        tm_hour: hour,
        tm_mday: d as i32,
        tm_mon: (m - 1) as i32,
        tm_year: (year - 1900) as i32,
        tm_wday: wday,
        tm_yday: yday,
        tm_isdst: 0,
    }
}

/// Converts civil `(year, month 1..=12, day 1..=31)` into days since 1970-01-01.
pub(crate) fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Converts a [`CrtTm`] (normalizing out-of-range fields) to Unix epoch seconds (UTC),
/// returning `None` if outside MSVC `[0, 32_536_799_999]` or on arithmetic overflow.
pub(crate) fn tm_to_unix_secs(tm: &mut CrtTm) -> Option<i64> {
    let total_months = i128::from(tm.tm_year) * 12 + i128::from(tm.tm_mon);
    let norm_year_128 = total_months.div_euclid(12) + 1900;
    let norm_mon = total_months.rem_euclid(12) as i64 + 1;
    let norm_year = i64::try_from(norm_year_128).ok()?;
    if !(1900..=3001).contains(&norm_year) {
        return None;
    }
    let days = i128::from(days_from_civil(norm_year, norm_mon, 1)) + i128::from(tm.tm_mday) - 1;
    let secs_128 = days
        .checked_mul(86_400)?
        .checked_add(i128::from(tm.tm_hour) * 3600)?
        .checked_add(i128::from(tm.tm_min) * 60)?
        .checked_add(i128::from(tm.tm_sec))?;
    let secs = i64::try_from(secs_128).ok()?;
    if !(0..=MAX_TIME64_SECS).contains(&secs) {
        return None;
    }
    *tm = unix_secs_to_tm(secs);
    Some(secs)
}

/// `ucrtbase!_difftime64` (`extern "win64"`).
pub extern "win64" fn crt_difftime64(t1: i64, t0: i64) -> f64 {
    hle_ffi_guard(0.0, || (i128::from(t1) - i128::from(t0)) as f64)
}

/// `ucrtbase!_ftime64` (`extern "win64"`).
///
/// # Safety
/// `tb` must be a valid aligned writable `*mut CrtTimeb64`.
pub unsafe extern "win64" fn crt_ftime64(tb: *mut CrtTimeb64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(out) = (unsafe { checked_mut(tb) }) else {
            return;
        };
        let dur = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        out.time = dur.as_secs() as i64;
        out.millitm = dur.subsec_millis() as u16;
        out.timezone = 0;
        out.dstflag = 0;
        out._pad = 0;
    });
}

/// `ucrtbase!_gmtime64_s` (`extern "win64"`).
///
/// # Safety
/// `out_tm` and `timer` must be valid aligned pointers.
pub unsafe extern "win64" fn crt_gmtime64_s(out_tm: *mut CrtTm, timer: *const i64) -> i32 {
    hle_ffi_guard(EINVAL, || {
        // SAFETY: Validated non-null and aligned.
        let (Some(dst), Some(&secs)) = (unsafe { checked_mut(out_tm) }, unsafe { checked_ref(timer) })
        else {
            set_crt_errno(EINVAL);
            return EINVAL;
        };
        if !(0..=MAX_TIME64_SECS).contains(&secs) {
            set_crt_errno(EINVAL);
            return EINVAL;
        }
        *dst = unix_secs_to_tm(secs);
        0
    })
}

/// `ucrtbase!_gmtime64` (`extern "win64"`).
///
/// # Safety
/// `timer` must be a valid aligned readable `*const i64`.
pub unsafe extern "win64" fn crt_gmtime64(timer: *const i64) -> *mut CrtTm {
    hle_ffi_guard(ptr::null_mut(), || {
        // SAFETY: Validated non-null and aligned.
        let Some(&secs) = (unsafe { checked_ref(timer) }) else {
            set_crt_errno(EINVAL);
            return ptr::null_mut();
        };
        if !(0..=MAX_TIME64_SECS).contains(&secs) {
            set_crt_errno(EINVAL);
            return ptr::null_mut();
        }
        let val = unix_secs_to_tm(secs);
        TLS_TM.with(|cell| {
            // SAFETY: Thread-local static storage for `_gmtime64` per C standard.
            unsafe {
                *cell.get() = val;
            }
            cell.get()
        })
    })
}

/// `ucrtbase!_localtime64_s` (`extern "win64"`): uses UTC deterministically in offline HLE mode.
///
/// # Safety
/// `out_tm` and `timer` must be valid aligned pointers.
pub unsafe extern "win64" fn crt_localtime64_s(out_tm: *mut CrtTm, timer: *const i64) -> i32 {
    // SAFETY: Delegates to `crt_gmtime64_s`.
    unsafe { crt_gmtime64_s(out_tm, timer) }
}

/// `ucrtbase!_mkgmtime64` (`extern "win64"`).
///
/// # Safety
/// `tm_ptr` must be a valid aligned writable `*mut CrtTm`.
pub unsafe extern "win64" fn crt_mkgmtime64(tm_ptr: *mut CrtTm) -> i64 {
    hle_ffi_guard(-1, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(tm) = (unsafe { checked_mut(tm_ptr) }) else {
            set_crt_errno(EINVAL);
            return -1;
        };
        match tm_to_unix_secs(tm) {
            Some(secs) => secs,
            None => {
                set_crt_errno(EINVAL);
                -1
            }
        }
    })
}

/// `ucrtbase!_mktime64` (`extern "win64"`).
///
/// # Safety
/// `tm_ptr` must be a valid aligned writable `*mut CrtTm`.
pub unsafe extern "win64" fn crt_mktime64(tm_ptr: *mut CrtTm) -> i64 {
    // SAFETY: Delegates to `crt_mkgmtime64`.
    unsafe { crt_mkgmtime64(tm_ptr) }
}

const SHORT_DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const LONG_DAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const SHORT_MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const LONG_MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn format_tm_string(fmt: &str, tm: &CrtTm) -> String {
    let mut out = String::with_capacity(fmt.len() + 16);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let wday = (tm.tm_wday.clamp(0, 6)) as usize;
    let mon = (tm.tm_mon.clamp(0, 11)) as usize;
    let year = i64::from(tm.tm_year) + 1900;
    let yday = i64::from(tm.tm_yday) + 1;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&fmt[start..i]);
            continue;
        }
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'#' | b'E' | b'O') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        match spec {
            b'%' => out.push('%'),
            b'a' => out.push_str(SHORT_DAYS[wday]),
            b'A' => out.push_str(LONG_DAYS[wday]),
            b'b' | b'h' => out.push_str(SHORT_MONTHS[mon]),
            b'B' => out.push_str(LONG_MONTHS[mon]),
            b'Y' => {
                let _ = write!(&mut out, "{year:04}");
            }
            b'y' => {
                let _ = write!(&mut out, "{:02}", year.rem_euclid(100));
            }
            b'm' => {
                let _ = write!(&mut out, "{:02}", mon + 1);
            }
            b'd' => {
                let _ = write!(&mut out, "{:02}", tm.tm_mday);
            }
            b'e' => {
                let _ = write!(&mut out, "{:2}", tm.tm_mday);
            }
            b'H' => {
                let _ = write!(&mut out, "{:02}", tm.tm_hour);
            }
            b'I' => {
                let h12 = match tm.tm_hour.rem_euclid(12) {
                    0 => 12,
                    h => h,
                };
                let _ = write!(&mut out, "{h12:02}");
            }
            b'M' => {
                let _ = write!(&mut out, "{:02}", tm.tm_min);
            }
            b'S' => {
                let _ = write!(&mut out, "{:02}", tm.tm_sec);
            }
            b'p' => out.push_str(if tm.tm_hour < 12 { "AM" } else { "PM" }),
            b'j' => {
                let _ = write!(&mut out, "{yday:03}");
            }
            b'w' => {
                let _ = write!(&mut out, "{wday}");
            }
            b'F' => {
                let _ = write!(&mut out, "{year:04}-{:02}-{:02}", mon + 1, tm.tm_mday);
            }
            b'T' | b'X' => {
                let _ = write!(&mut out, "{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec);
            }
            b'D' | b'x' => {
                let _ = write!(
                    &mut out,
                    "{:02}/{:02}/{:02}",
                    mon + 1,
                    tm.tm_mday,
                    year.rem_euclid(100)
                );
            }
            b'c' => {
                let _ = write!(
                    &mut out,
                    "{} {} {:2} {:02}:{:02}:{:02} {year:04}",
                    SHORT_DAYS[wday], SHORT_MONTHS[mon], tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec
                );
            }
            b'Z' => out.push_str("UTC"),
            b'z' => out.push_str("+0000"),
            b'n' => out.push('\n'),
            b't' => out.push('\t'),
            other => {
                out.push('%');
                out.push(char::from(other));
            }
        }
    }
    out
}

/// `ucrtbase!strftime` (`extern "win64"`).
///
/// # Safety
/// `buf` must be writable for `max_size` bytes; `fmt` NUL-terminated; `tm_ptr` aligned.
pub unsafe extern "win64" fn crt_strftime(
    buf: *mut u8,
    max_size: usize,
    fmt: *const u8,
    tm_ptr: *const CrtTm,
) -> usize {
    hle_ffi_guard(0, || {
        if max_size == 0 {
            return 0;
        }
        // SAFETY: Validated non-null, aligned, and bounded.
        let (Some(out), Some(fmt_str), Some(tm)) = (
            unsafe { checked_slice_mut(buf, max_size) },
            unsafe { read_ascii_z(fmt, 4096) },
            unsafe { checked_ref(tm_ptr) },
        ) else {
            return 0;
        };
        let rendered = format_tm_string(&fmt_str, tm);
        let bytes = rendered.as_bytes();
        if bytes.len() >= max_size {
            out[0] = 0;
            return 0;
        }
        out[..bytes.len()].copy_from_slice(bytes);
        out[bytes.len()] = 0;
        bytes.len()
    })
}

/// `ucrtbase!_Strftime` (`extern "win64"`).
///
/// # Safety
/// Same as [`crt_strftime`].
pub unsafe extern "win64" fn crt_ucrt_strftime(
    buf: *mut u8,
    max_size: usize,
    fmt: *const u8,
    tm_ptr: *const CrtTm,
    _lc_time: *const c_void,
) -> usize {
    // SAFETY: Delegates directly to `crt_strftime`.
    unsafe { crt_strftime(buf, max_size, fmt, tm_ptr) }
}

/// `ucrtbase!_Wcsftime` (`extern "win64"`).
///
/// # Safety
/// `buf` must be aligned writable for `max_size` UTF-16 units; `fmt` NUL-terminated; `tm_ptr` aligned.
pub unsafe extern "win64" fn crt_ucrt_wcsftime(
    buf: *mut u16,
    max_size: usize,
    fmt: *const u16,
    tm_ptr: *const CrtTm,
    _lc_time: *const c_void,
) -> usize {
    hle_ffi_guard(0, || {
        if max_size == 0 {
            return 0;
        }
        // SAFETY: Validated non-null, aligned, and bounded.
        let (Some(out), Some(fmt_str), Some(tm)) = (
            unsafe { checked_slice_mut(buf, max_size) },
            unsafe { read_utf16_z(fmt, 4096) },
            unsafe { checked_ref(tm_ptr) },
        ) else {
            return 0;
        };
        let rendered = format_tm_string(&fmt_str, tm);
        let units: Vec<u16> = rendered.encode_utf16().collect();
        if units.len() >= max_size {
            out[0] = 0;
            return 0;
        }
        out[..units.len()].copy_from_slice(&units);
        out[units.len()] = 0;
        units.len()
    })
}

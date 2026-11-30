//! Native Linux x86-64 **`extern "win64"`** Win32 `FILETIME` / `SYSTEMTIME` conversion shims
//! (`FileTimeToLocalFileTime`, `LocalFileTimeToFileTime`, `FileTimeToSystemTime`,
//! `SystemTimeToFileTime`).

#![allow(non_snake_case)]

use std::time::{SystemTime, UNIX_EPOCH};

use crate::abi::{ERROR_INVALID_PARAMETER, FALSE, TRUE, checked_mut, checked_ref, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::win32_crt_time::{days_from_civil, unix_secs_to_tm};
use crate::win32_fs_crt::FileTime;

const FILETIME_EPOCH_DIFF_SECS: i64 = 11_644_473_600;
const TICKS_PER_SEC: i64 = 10_000_000;

/// Windows `SYSTEMTIME` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemTimeWin32 {
    pub w_year: u16,
    pub w_month: u16,
    pub w_day_of_week: u16,
    pub w_day: u16,
    pub w_hour: u16,
    pub w_minute: u16,
    pub w_second: u16,
    pub w_milliseconds: u16,
}

const _: () = {
    assert!(std::mem::size_of::<SystemTimeWin32>() == 16);
};

#[inline]
pub(crate) fn system_time_to_filetime_u64(t: SystemTime) -> u64 {
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as i64 + FILETIME_EPOCH_DIFF_SECS;
    let sub_ticks = i64::from(dur.subsec_nanos() / 100);
    (secs.saturating_mul(TICKS_PER_SEC).saturating_add(sub_ticks)).max(0) as u64
}

#[inline]
pub(crate) fn u64_to_filetime(ticks: u64) -> FileTime {
    FileTime {
        dw_low_date_time: ticks as u32,
        dw_high_date_time: (ticks >> 32) as u32,
    }
}

#[inline]
pub(crate) fn filetime_to_u64(ft: FileTime) -> u64 {
    (u64::from(ft.dw_high_date_time) << 32) | u64::from(ft.dw_low_date_time)
}

#[inline]
pub(crate) fn filetime_u64_to_systemtime(ticks: u64) -> SystemTimeWin32 {
    let total_secs = (ticks / (TICKS_PER_SEC as u64)) as i64;
    let unix_secs = total_secs - FILETIME_EPOCH_DIFF_SECS;
    let rem_ticks = ticks % (TICKS_PER_SEC as u64);
    let ms = (rem_ticks / 10_000) as u16;
    let tm = unix_secs_to_tm(unix_secs);
    SystemTimeWin32 {
        w_year: (tm.tm_year + 1900).max(1601) as u16,
        w_month: (tm.tm_mon + 1) as u16,
        w_day_of_week: tm.tm_wday as u16,
        w_day: tm.tm_mday as u16,
        w_hour: tm.tm_hour as u16,
        w_minute: tm.tm_min as u16,
        w_second: tm.tm_sec as u16,
        w_milliseconds: ms,
    }
}

/// `kernelbase!FileTimeToLocalFileTime` (`extern "win64"`): deterministic UTC local time.
///
/// # Safety
/// `src` and `dst` must be valid aligned `FileTime` pointers.
pub unsafe extern "win64" fn FileTimeToLocalFileTime(
    src: *const FileTime,
    dst: *mut FileTime,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned.
        let (Some(&ft), Some(out)) = (unsafe { checked_ref(src) }, unsafe { checked_mut(dst) })
        else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        *out = ft;
        TRUE
    })
}

/// `kernelbase!LocalFileTimeToFileTime` (`extern "win64"`).
///
/// # Safety
/// `src` and `dst` must be valid aligned `FileTime` pointers.
pub unsafe extern "win64" fn LocalFileTimeToFileTime(
    src: *const FileTime,
    dst: *mut FileTime,
) -> i32 {
    // SAFETY: Identical UTC conversion.
    unsafe { FileTimeToLocalFileTime(src, dst) }
}

/// `kernelbase!FileTimeToSystemTime` (`extern "win64"`).
///
/// # Safety
/// `src` and `dst` must be valid aligned pointers.
pub unsafe extern "win64" fn FileTimeToSystemTime(
    src: *const FileTime,
    dst: *mut SystemTimeWin32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned.
        let (Some(&ft), Some(out)) = (unsafe { checked_ref(src) }, unsafe { checked_mut(dst) })
        else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        *out = filetime_u64_to_systemtime(filetime_to_u64(ft));
        TRUE
    })
}

/// `kernelbase!SystemTimeToFileTime` (`extern "win64"`).
///
/// # Safety
/// `src` and `dst` must be valid aligned pointers.
pub unsafe extern "win64" fn SystemTimeToFileTime(
    src: *const SystemTimeWin32,
    dst: *mut FileTime,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned.
        let (Some(&st), Some(out)) = (unsafe { checked_ref(src) }, unsafe { checked_mut(dst) })
        else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        if st.w_year < 1601
            || !(1..=12).contains(&st.w_month)
            || !(1..=31).contains(&st.w_day)
            || st.w_hour > 23
            || st.w_minute > 59
            || st.w_second > 59
            || st.w_milliseconds > 999
        {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let days = days_from_civil(i64::from(st.w_year), i64::from(st.w_month), i64::from(st.w_day));
        let unix_secs = days * 86_400
            + i64::from(st.w_hour) * 3600
            + i64::from(st.w_minute) * 60
            + i64::from(st.w_second);
        let ft_secs = unix_secs + FILETIME_EPOCH_DIFF_SECS;
        if ft_secs < 0 {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let ticks = (ft_secs as u64)
            .saturating_mul(TICKS_PER_SEC as u64)
            .saturating_add(u64::from(st.w_milliseconds) * 10_000);
        *out = u64_to_filetime(ticks);
        TRUE
    })
}

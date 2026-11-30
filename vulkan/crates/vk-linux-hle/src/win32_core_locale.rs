//! Native Linux x86-64 **`extern "win64"`** Win32 National Language Support (NLS) and
//! locale shims (`GetCPInfo`, `GetDateFormatEx`, `GetLocaleInfoEx`, `GetStringTypeW`,
//! `GetTimeFormatEx`, `GetUserDefaultGeoName`, `GetUserDefaultLocaleName`, `LCMapStringEx`,
//! `LocaleNameToLCID`, `CompareStringEx`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::time::SystemTime;

use crate::abi::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, FALSE, TRUE, checked_mut, checked_ref,
    checked_slice, checked_slice_mut, hle_ffi_guard, read_utf16_z,
};
use crate::host_state::with_active_host;
use crate::win32_core_time::{
    SystemTimeWin32, filetime_u64_to_systemtime, system_time_to_filetime_u64,
};

const NORM_IGNORECASE: u32 = 0x0000_0001;
const LCMAP_LOWERCASE: u32 = 0x0000_0100;
const LCMAP_UPPERCASE: u32 = 0x0000_0200;
const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;
const CT_CTYPE1: u32 = 0x0000_0001;

/// Windows `CPINFO` (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpInfo {
    pub max_char_size: u32,
    pub default_char: [u8; 2],
    pub lead_byte: [u8; 12],
    pub _pad: [u8; 2],
}

const _: () = {
    assert!(std::mem::size_of::<CpInfo>() == 20);
};

fn write_wide_z(dst: *mut u16, cap: i32, text: &str) -> i32 {
    if cap < 0 {
        with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
        return 0;
    }
    let units: Vec<u16> = text.encode_utf16().collect();
    let needed = (units.len() + 1) as i32;
    if cap == 0 || dst.is_null() {
        return needed;
    }
    if cap < needed {
        with_active_host((), |h| h.set_last_error(ERROR_INSUFFICIENT_BUFFER));
        return 0;
    }
    // SAFETY: Validated non-null, aligned, and positive length.
    let Some(out) = (unsafe { checked_slice_mut(dst, cap as usize) }) else {
        with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
        return 0;
    };
    out[..units.len()].copy_from_slice(&units);
    out[units.len()] = 0;
    needed
}

/// `kernelbase!GetCPInfo` (`extern "win64"`).
///
/// # Safety
/// `lp_cp_info` must be a valid aligned writable [`CpInfo`].
pub unsafe extern "win64" fn GetCPInfo(code_page: u32, lp_cp_info: *mut CpInfo) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(info) = (unsafe { checked_mut(lp_cp_info) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        *info = CpInfo {
            max_char_size: if code_page == 65001 { 4 } else { 1 },
            default_char: [b'?', 0],
            lead_byte: [0; 12],
            _pad: [0; 2],
        };
        TRUE
    })
}

/// `kernelbase!GetUserDefaultLocaleName` (`extern "win64"`): returns `"en-US"`.
///
/// # Safety
/// `lp_locale_name` must be aligned writable for `cch_locale_name` UTF-16 units.
pub unsafe extern "win64" fn GetUserDefaultLocaleName(
    lp_locale_name: *mut u16,
    cch_locale_name: i32,
) -> i32 {
    hle_ffi_guard(0, || write_wide_z(lp_locale_name, cch_locale_name, "en-US"))
}

/// `kernelbase!GetUserDefaultGeoName` (`extern "win64"`): returns `"US"`.
///
/// # Safety
/// `geo_name` must be aligned writable for `geo_name_count` UTF-16 units.
pub unsafe extern "win64" fn GetUserDefaultGeoName(
    geo_name: *mut u16,
    geo_name_count: i32,
) -> i32 {
    hle_ffi_guard(0, || write_wide_z(geo_name, geo_name_count, "US"))
}

/// `kernelbase!LocaleNameToLCID` (`extern "win64"`).
///
/// # Safety
/// `lp_name` may be null or a valid NUL-terminated UTF-16LE locale name.
pub unsafe extern "win64" fn LocaleNameToLCID(lp_name: *const u16, _dw_flags: u32) -> u32 {
    hle_ffi_guard(0x0409, || {
        if lp_name.is_null() {
            return 0x0409; // en-US
        }
        // SAFETY: Bounded UTF-16LE read.
        let Some(name) = (unsafe { read_utf16_z(lp_name, 128) }) else {
            return 0;
        };
        if name.is_empty() {
            0x007F // LOCALE_INVARIANT
        } else {
            0x0409 // en-US
        }
    })
}

/// `kernelbase!GetLocaleInfoEx` (`extern "win64"`).
///
/// # Safety
/// `lp_lc_data`, if non-null, must be writable for `cch_data` UTF-16 units.
pub unsafe extern "win64" fn GetLocaleInfoEx(
    _lp_locale_name: *const u16,
    lc_type: u32,
    lp_lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    hle_ffi_guard(0, || {
        let base_type = lc_type & 0x0FFF_FFFF;
        if (lc_type & LOCALE_RETURN_NUMBER) != 0 {
            let num: u32 = match base_type {
                0x0000_000B => 437,  // LOCALE_IDEFAULTCODEPAGE
                0x0000_000D => 0,    // LOCALE_IMEASURE
                0x0000_0011 => 2,    // LOCALE_IDIGITS
                0x0000_1004 => 1252, // LOCALE_IDEFAULTANSICODEPAGE
                _ => 0,
            };
            if cch_data == 0 || lp_lc_data.is_null() {
                return 2;
            }
            if cch_data < 2 {
                with_active_host((), |h| h.set_last_error(ERROR_INSUFFICIENT_BUFFER));
                return 0;
            }
            // SAFETY: Validated non-null, 2-byte aligned, and `cch_data >= 2` UTF-16 units.
            let Some(out) = (unsafe { checked_slice_mut(lp_lc_data, 2) }) else {
                with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
                return 0;
            };
            out[0] = num as u16;
            out[1] = (num >> 16) as u16;
            return 2;
        }
        let val = match base_type {
            0x0000_000E => ".",      // LOCALE_SDECIMAL
            0x0000_000F => ",",      // LOCALE_STHOUSAND
            0x0000_0010 => "3;0",    // LOCALE_SGROUPING
            0x0000_0014 => "$",      // LOCALE_SCURRENCY
            0x0000_001D => "/",      // LOCALE_SDATE
            0x0000_001E => ":",      // LOCALE_STIME
            0x0000_001F => "M/d/yyyy", // LOCALE_SSHORTDATE
            0x0000_0020 => "dddd, MMMM d, yyyy", // LOCALE_SLONGDATE
            0x0000_005C => "en-US",  // LOCALE_SNAME
            0x0000_0059 => "en",     // LOCALE_SISO639LANGNAME
            0x0000_005A => "US",     // LOCALE_SISO3166CTRYNAME
            0x0000_1004 => "1252",   // LOCALE_IDEFAULTANSICODEPAGE
            _ => "",
        };
        write_wide_z(lp_lc_data, cch_data, val)
    })
}

/// `kernelbase!GetStringTypeW` (`extern "win64"`).
///
/// # Safety
/// `lp_src_str` and `lp_char_type` must be aligned and valid for `cch_src` units.
pub unsafe extern "win64" fn GetStringTypeW(
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        if lp_src_str.is_null() || !lp_src_str.is_aligned() || lp_char_type.is_null() || !lp_char_type.is_aligned() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let len = if cch_src < 0 {
            // SAFETY: Caller supplies NUL-terminated UTF-16LE string when `cch_src < 0`.
            (unsafe { crate::win32_crt::crt_wcslen(lp_src_str) }) + 1
        } else {
            cch_src as usize
        };
        // SAFETY: Validated non-null, aligned, and bounded.
        let (Some(src), Some(dst)) = (
            unsafe { checked_slice(lp_src_str, len) },
            unsafe { checked_slice_mut(lp_char_type, len) },
        ) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        for (i, &u) in src.iter().enumerate() {
            if dw_info_type != CT_CTYPE1 {
                dst[i] = 0;
                continue;
            }
            let mut flags = 0u16;
            if let Some(ch) = char::from_u32(u32::from(u)) {
                if ch.is_uppercase() {
                    flags |= 0x0001 | 0x0100;
                }
                if ch.is_lowercase() {
                    flags |= 0x0002 | 0x0100;
                }
                if ch.is_ascii_digit() {
                    flags |= 0x0004 | 0x0080;
                }
                if ch.is_whitespace() {
                    flags |= 0x0008;
                }
                if ch == ' ' || ch == '\t' {
                    flags |= 0x0040;
                }
                if ch.is_ascii_hexdigit() {
                    flags |= 0x0080;
                }
                if ch.is_ascii_punctuation() {
                    flags |= 0x0010;
                }
                if ch.is_control() {
                    flags |= 0x0020;
                }
                if ch.is_alphabetic() {
                    flags |= 0x0100;
                }
            }
            dst[i] = flags;
        }
        TRUE
    })
}

/// `kernelbase!CompareStringEx` (`extern "win64"`): returns `1` (<), `2` (==), `3` (>), or `0` on error.
///
/// # Safety
/// `str1` and `str2` must be aligned and readable for `cch1`/`cch2` units (or NUL-terminated when `< 0`).
pub unsafe extern "win64" fn CompareStringEx(
    _lp_locale_name: *const u16,
    dw_cmp_flags: u32,
    str1: *const u16,
    cch1: i32,
    str2: *const u16,
    cch2: i32,
    _lp_ver: *const c_void,
    _lp_reserved: *const c_void,
    _lparam: isize,
) -> i32 {
    hle_ffi_guard(0, || {
        if str1.is_null() || str2.is_null() || !str1.is_aligned() || !str2.is_aligned() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        }
        let len1 = if cch1 < 0 {
            // SAFETY: NUL-terminated UTF-16LE when `cch1 < 0`.
            unsafe { crate::win32_crt::crt_wcslen(str1) }
        } else {
            cch1 as usize
        };
        let len2 = if cch2 < 0 {
            // SAFETY: NUL-terminated UTF-16LE when `cch2 < 0`.
            unsafe { crate::win32_crt::crt_wcslen(str2) }
        } else {
            cch2 as usize
        };
        // SAFETY: Validated non-null, aligned, and bounded.
        let (Some(s1), Some(s2)) = (unsafe { checked_slice(str1, len1) }, unsafe { checked_slice(str2, len2) })
        else {
            return 0;
        };
        let ci = (dw_cmp_flags & NORM_IGNORECASE) != 0;
        let a = String::from_utf16_lossy(s1);
        let b = String::from_utf16_lossy(s2);
        let ord = if ci {
            a.to_lowercase().cmp(&b.to_lowercase())
        } else {
            a.cmp(&b)
        };
        match ord {
            std::cmp::Ordering::Less => 1,    // CSTR_LESS_THAN
            std::cmp::Ordering::Equal => 2,   // CSTR_EQUAL
            std::cmp::Ordering::Greater => 3, // CSTR_GREATER_THAN
        }
    })
}

/// `kernelbase!LCMapStringEx` (`extern "win64"`).
///
/// # Safety
/// `lp_src_str` must be aligned readable; `lp_dest_str` aligned writable when `cch_dest > 0`.
pub unsafe extern "win64" fn LCMapStringEx(
    _lp_locale_name: *const u16,
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
    _lp_ver: *const c_void,
    _lp_reserved: *const c_void,
    _sort_handle: isize,
) -> i32 {
    hle_ffi_guard(0, || {
        if lp_src_str.is_null() || !lp_src_str.is_aligned() || cch_src == 0 || cch_dest < 0 {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        }
        let include_nul = cch_src < 0;
        let len = if include_nul {
            // SAFETY: NUL-terminated UTF-16LE when `cch_src < 0`.
            unsafe { crate::win32_crt::crt_wcslen(lp_src_str) }
        } else {
            cch_src as usize
        };
        // SAFETY: Validated non-null, aligned, and bounded.
        let Some(src) = (unsafe { checked_slice(lp_src_str, len) }) else {
            return 0;
        };
        let text = String::from_utf16_lossy(src);
        let mapped = if (dw_map_flags & LCMAP_LOWERCASE) != 0 {
            text.to_lowercase()
        } else if (dw_map_flags & LCMAP_UPPERCASE) != 0 {
            text.to_uppercase()
        } else {
            text
        };
        let mut units: Vec<u16> = mapped.encode_utf16().collect();
        if include_nul {
            units.push(0);
        }
        if cch_dest == 0 || lp_dest_str.is_null() {
            return units.len() as i32;
        }
        if (cch_dest as usize) < units.len() {
            with_active_host((), |h| h.set_last_error(ERROR_INSUFFICIENT_BUFFER));
            return 0;
        }
        // SAFETY: Validated non-null, aligned, and bounded.
        let Some(dst) = (unsafe { checked_slice_mut(lp_dest_str, cch_dest as usize) }) else {
            return 0;
        };
        dst[..units.len()].copy_from_slice(&units);
        units.len() as i32
    })
}

/// `kernelbase!GetDateFormatEx` (`extern "win64"`).
///
/// # Safety
/// `lp_date` may be null or aligned readable; `lp_date_str` aligned writable for `cch_date`.
pub unsafe extern "win64" fn GetDateFormatEx(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_date: *const SystemTimeWin32,
    _lp_format: *const u16,
    lp_date_str: *mut u16,
    cch_date: i32,
    _lp_calendar: *const u16,
) -> i32 {
    hle_ffi_guard(0, || {
        // SAFETY: `checked_ref` validates non-null and alignment.
        let st = unsafe { checked_ref(lp_date) }
            .copied()
            .unwrap_or_else(|| filetime_u64_to_systemtime(system_time_to_filetime_u64(SystemTime::now())));
        let rendered = format!("{}/{}/{}", st.w_month, st.w_day, st.w_year);
        write_wide_z(lp_date_str, cch_date, &rendered)
    })
}

/// `kernelbase!GetTimeFormatEx` (`extern "win64"`).
///
/// # Safety
/// `lp_time` may be null or aligned readable; `lp_time_str` aligned writable for `cch_time`.
pub unsafe extern "win64" fn GetTimeFormatEx(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_time: *const SystemTimeWin32,
    _lp_format: *const u16,
    lp_time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    hle_ffi_guard(0, || {
        // SAFETY: `checked_ref` validates non-null and alignment.
        let st = unsafe { checked_ref(lp_time) }
            .copied()
            .unwrap_or_else(|| filetime_u64_to_systemtime(system_time_to_filetime_u64(SystemTime::now())));
        let rendered = format!("{:02}:{:02}:{:02}", st.w_hour, st.w_minute, st.w_second);
        write_wide_z(lp_time_str, cch_time, &rendered)
    })
}

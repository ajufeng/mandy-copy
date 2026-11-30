//! Native Linux x86-64 **`extern "win64"`** UCRT extended math and string-to-number conversion
//! shims (`__setusermatherr`, `_dtest`, `_fdsign`, `_fdtest`, `_isnan`, `acosf`, `asinf`,
//! `atan2f`, `atanf`, `cbrtf`, `erff`, `exp2`, `exp2f`, `frexp`, `ldexp`, `log10f`, `log2`,
//! `log2f`, `lroundf`, `modf`, `modff`, `nextafterf`, `nexttowardf`, `remainderf`, `sinhf`,
//! `_itoa`, `_strtoi64`, `_strtoui64`, `_wtoi`, `atof`, `atoi`, `atol`, `atoll`, `strtod`,
//! `strtof`, `strtol`, `strtoll`, `strtoul`, `strtoull`, `wcstoull`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::num::FpCategory;
use std::ptr;

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::win32_crt_stdio::set_crt_errno;

const EDOM: i32 = 33;
const ERANGE: i32 = 34;

// ---- Math Shims (`extern "win64"`) -----------------------------------------

/// `ucrtbase!__setusermatherr` (`extern "win64"`).
pub extern "win64" fn crt_setusermatherr(_handler: *const c_void) {}

/// `ucrtbase!_dtest` (`extern "win64"`): classifies `*px` per MSVC `<math.h>` codes
/// (`2` = NaN, `1` = Inf, `0` = Zero, `-2` = Subnormal, `-1` = Normal).
///
/// # Safety
/// `px` must point to a valid aligned readable `f64`.
pub unsafe extern "win64" fn crt_dtest(px: *const f64) -> i16 {
    // SAFETY: Validated non-null and aligned by `checked_ref`.
    let Some(&x) = (unsafe { checked_ref(px) }) else {
        return 0;
    };
    match x.classify() {
        FpCategory::Nan => 2,
        FpCategory::Infinite => 1,
        FpCategory::Zero => 0,
        FpCategory::Subnormal => -2,
        FpCategory::Normal => -1,
    }
}

/// `ucrtbase!_fdtest` (`extern "win64"`).
///
/// # Safety
/// `px` must point to a valid aligned readable `f32`.
pub unsafe extern "win64" fn crt_fdtest(px: *const f32) -> i16 {
    // SAFETY: Validated non-null and aligned by `checked_ref`.
    let Some(&x) = (unsafe { checked_ref(px) }) else {
        return 0;
    };
    match x.classify() {
        FpCategory::Nan => 2,
        FpCategory::Infinite => 1,
        FpCategory::Zero => 0,
        FpCategory::Subnormal => -2,
        FpCategory::Normal => -1,
    }
}

/// `ucrtbase!_fdsign` (`extern "win64"`).
pub extern "win64" fn crt_fdsign(x: f32) -> i32 {
    if (x.to_bits() & 0x8000_0000) != 0 { 0x8000 } else { 0 }
}

/// `ucrtbase!_isnan` (`extern "win64"`).
pub extern "win64" fn crt_isnan(x: f64) -> i32 {
    i32::from(x.is_nan())
}

#[inline]
pub(crate) fn check_log_errno_f32(x: f32) {
    if x == 0.0 {
        set_crt_errno(ERANGE);
    } else if x < 0.0 {
        set_crt_errno(EDOM);
    }
}

#[inline]
pub(crate) fn check_log_errno_f64(x: f64) {
    if x == 0.0 {
        set_crt_errno(ERANGE);
    } else if x < 0.0 {
        set_crt_errno(EDOM);
    }
}

#[inline]
pub(crate) fn check_exp_errno_f32(x: f32, res: f32) -> f32 {
    if x.is_finite() && (res.is_infinite() || res == 0.0) {
        set_crt_errno(ERANGE);
    }
    res
}

#[inline]
pub(crate) fn check_exp_errno_f64(x: f64, res: f64) -> f64 {
    if x.is_finite() && (res.is_infinite() || res == 0.0) {
        set_crt_errno(ERANGE);
    }
    res
}

#[inline]
pub(crate) fn check_domain_errno_f32(x: f32, res: f32) -> f32 {
    if !x.is_nan() && res.is_nan() {
        set_crt_errno(EDOM);
    }
    res
}

#[inline]
pub(crate) fn check_domain_errno_f64(x: f64, res: f64) -> f64 {
    if !x.is_nan() && res.is_nan() {
        set_crt_errno(EDOM);
    }
    res
}

pub extern "win64" fn crt_acosf(x: f32) -> f32 {
    check_domain_errno_f32(x, x.acos())
}
pub extern "win64" fn crt_asinf(x: f32) -> f32 {
    check_domain_errno_f32(x, x.asin())
}
pub extern "win64" fn crt_atan2f(y: f32, x: f32) -> f32 { y.atan2(x) }
pub extern "win64" fn crt_atanf(x: f32) -> f32 { x.atan() }
pub extern "win64" fn crt_cbrtf(x: f32) -> f32 { x.cbrt() }
pub extern "win64" fn crt_exp2(x: f64) -> f64 {
    check_exp_errno_f64(x, x.exp2())
}
pub extern "win64" fn crt_exp2f(x: f32) -> f32 {
    check_exp_errno_f32(x, x.exp2())
}
pub extern "win64" fn crt_log10f(x: f32) -> f32 {
    check_log_errno_f32(x);
    x.log10()
}
pub extern "win64" fn crt_log2(x: f64) -> f64 {
    check_log_errno_f64(x);
    x.log2()
}
pub extern "win64" fn crt_log2f(x: f32) -> f32 {
    check_log_errno_f32(x);
    x.log2()
}
pub extern "win64" fn crt_sinhf(x: f32) -> f32 {
    let res = x.sinh();
    if x.is_finite() && (res.is_infinite() || (x != 0.0 && res == 0.0)) {
        set_crt_errno(ERANGE);
    }
    res
}

/// `ucrtbase!lroundf` (`extern "win64"`): Win64 `long` is 32-bit `i32`; returns `i32::MIN` and
/// sets `EDOM` on NaN, infinity, or out-of-range finite values per C/MSVC `lroundf`.
pub extern "win64" fn crt_lroundf(x: f32) -> i32 {
    if !x.is_finite() {
        set_crt_errno(EDOM);
        return i32::MIN;
    }
    let rounded = f64::from(x).round();
    if rounded < f64::from(i32::MIN) || rounded > f64::from(i32::MAX) {
        set_crt_errno(EDOM);
        return i32::MIN;
    }
    rounded as i32
}

/// `ucrtbase!erff` (`extern "win64"`): pure-Rust Abramowitz & Stegun 7.1.26 approximation
/// (max error < 1.5e-7, fully portable across Linux and Windows targets).
pub extern "win64" fn crt_erff(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return x.signum();
    }
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = f64::from(x).abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let y = 1.0 - poly * (-ax * ax).exp();
    (sign * y) as f32
}

/// `ucrtbase!frexp` (`extern "win64"`).
///
/// # Safety
/// `exp_out` may be null or a valid aligned writable `*mut i32`.
pub unsafe extern "win64" fn crt_frexp(x: f64, exp_out: *mut i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(exp_out, 0) };
        return x;
    }
    let mut bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7FF) as i32;
    let mut shift = 0i32;
    if exp == 0 {
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000); // * 2^54
        bits = scaled.to_bits();
        exp = ((bits >> 52) & 0x7FF) as i32;
        shift = -54;
    }
    let e = exp - 1022 + shift;
    let mant = f64::from_bits((bits & 0x800F_FFFF_FFFF_FFFF) | 0x3FE0_0000_0000_0000);
    // SAFETY: `checked_write` validates non-null and alignment.
    unsafe { checked_write(exp_out, e) };
    mant
}

/// `ucrtbase!ldexp` (`extern "win64"`).
pub extern "win64" fn crt_ldexp(x: f64, exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    let mut val = x;
    let mut rem = exp;
    while rem > 1023 {
        val *= f64::from_bits(0x7FE0_0000_0000_0000); // 2^1023
        rem -= 1023;
        if val.is_infinite() {
            set_crt_errno(ERANGE);
            return val;
        }
    }
    while rem < -1022 {
        val *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
        rem += 1022;
        if val == 0.0 {
            set_crt_errno(ERANGE);
            return val;
        }
    }
    let scale = f64::from_bits(((rem + 1023) as u64) << 52);
    let res = val * scale;
    if res.is_infinite() || res == 0.0 {
        set_crt_errno(ERANGE);
    }
    res
}

/// `ucrtbase!modf` (`extern "win64"`).
///
/// # Safety
/// `iptr` may be null or a valid aligned writable `*mut f64`.
pub unsafe extern "win64" fn crt_modf(x: f64, iptr: *mut f64) -> f64 {
    if x.is_nan() {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(iptr, x) };
        return x;
    }
    if x.is_infinite() {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(iptr, x) };
        return 0.0_f64.copysign(x);
    }
    let int_part = x.trunc();
    // SAFETY: `checked_write` validates non-null and alignment.
    unsafe { checked_write(iptr, int_part) };
    (x - int_part).copysign(x)
}

/// `ucrtbase!modff` (`extern "win64"`).
///
/// # Safety
/// `iptr` may be null or a valid aligned writable `*mut f32`.
pub unsafe extern "win64" fn crt_modff(x: f32, iptr: *mut f32) -> f32 {
    if x.is_nan() {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(iptr, x) };
        return x;
    }
    if x.is_infinite() {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(iptr, x) };
        return 0.0_f32.copysign(x);
    }
    let int_part = x.trunc();
    // SAFETY: `checked_write` validates non-null and alignment.
    unsafe { checked_write(iptr, int_part) };
    (x - int_part).copysign(x)
}

/// `ucrtbase!nextafterf` (`extern "win64"`).
pub extern "win64" fn crt_nextafterf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x == y {
        return y;
    }
    if x == 0.0 {
        return if y > 0.0 { f32::from_bits(1) } else { f32::from_bits(0x8000_0001) };
    }
    let bits = x.to_bits();
    let next = if (x < y) == (x > 0.0) { bits + 1 } else { bits - 1 };
    f32::from_bits(next)
}

/// `ucrtbase!nexttowardf` (`extern "win64"`).
pub extern "win64" fn crt_nexttowardf(x: f32, y: f64) -> f32 {
    if x.is_nan() || y.is_nan() {
        return (f64::from(x) + y) as f32;
    }
    let xd = f64::from(x);
    if xd == y {
        return y as f32;
    }
    if x == 0.0 {
        return if y > 0.0 { f32::from_bits(1) } else { f32::from_bits(0x8000_0001) };
    }
    let bits = x.to_bits();
    let next = if (xd < y) == (x > 0.0) { bits + 1 } else { bits - 1 };
    f32::from_bits(next)
}

/// `ucrtbase!remainderf` (`extern "win64"`).
pub extern "win64" fn crt_remainderf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if !x.is_finite() || y == 0.0 {
        set_crt_errno(EDOM);
        return f32::NAN;
    }
    if y.is_infinite() {
        return x;
    }
    let q = (f64::from(x) / f64::from(y)).round_ties_even();
    (f64::from(x) - q * f64::from(y)) as f32
}

// ---- Conversion Shims (`extern "win64"`) -----------------------------------

unsafe fn read_c_prefix(s: *const u8, max_len: usize) -> Vec<u8> {
    if s.is_null() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        // SAFETY: Caller supplies readable NUL-terminated C string.
        let b = unsafe { *s.add(i) };
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

fn parse_u64_radix(bytes: &[u8], base: i32) -> (u64, bool, bool, usize) {
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let mut radix = base;
    let mut fallback_zero_end: Option<usize> = None;
    if radix == 0 {
        if i + 1 < bytes.len() && bytes[i] == b'0' && matches!(bytes[i + 1], b'x' | b'X') {
            radix = 16;
            fallback_zero_end = Some(i + 1);
            i += 2;
        } else if i < bytes.len() && bytes[i] == b'0' {
            radix = 8;
        } else {
            radix = 10;
        }
    } else if radix == 16
        && i + 1 < bytes.len()
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X')
    {
        fallback_zero_end = Some(i + 1);
        i += 2;
    }
    if !(2..=36).contains(&radix) {
        return (0, neg, false, 0);
    }
    let r = radix as u64;
    let digit_start = i;
    let mut acc = 0u64;
    let mut overflow = false;
    while i < bytes.len() {
        let Some(d) = (bytes[i] as char).to_digit(radix as u32) else {
            break;
        };
        match acc.checked_mul(r).and_then(|v| v.checked_add(u64::from(d))) {
            Some(v) => acc = v,
            None => overflow = true,
        }
        i += 1;
    }
    if i == digit_start {
        if let Some(zero_end) = fallback_zero_end {
            return (0, neg, false, zero_end);
        }
        return (0, neg, false, 0);
    }
    (acc, neg, overflow, i)
}

fn finish_signed_i64(mag: u64, neg: bool, overflow: bool) -> i64 {
    if overflow {
        set_crt_errno(ERANGE);
        return if neg { i64::MIN } else { i64::MAX };
    }
    if neg {
        if mag > (i64::MAX as u64) + 1 {
            set_crt_errno(ERANGE);
            i64::MIN
        } else if mag == (i64::MAX as u64) + 1 {
            i64::MIN
        } else {
            -(mag as i64)
        }
    } else if mag > i64::MAX as u64 {
        set_crt_errno(ERANGE);
        i64::MAX
    } else {
        mag as i64
    }
}

/// `ucrtbase!strtoll` / `_strtoi64` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated; `endptr`, if non-null, must be aligned and writable.
pub unsafe extern "win64" fn crt_strtoll(
    s: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> i64 {
    hle_ffi_guard(0, || {
        // SAFETY: Bounded C string read.
        let bytes = unsafe { read_c_prefix(s, 4096) };
        let (mag, neg, overflow, consumed) = parse_u64_radix(&bytes, base);
        let end = if s.is_null() {
            ptr::null()
        } else {
            // SAFETY: `consumed <= bytes.len()`.
            unsafe { s.add(consumed) }
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(endptr, end) };
        finish_signed_i64(mag, neg, overflow)
    })
}

/// `ucrtbase!strtoull` / `_strtoui64` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated; `endptr`, if non-null, must be aligned and writable.
pub unsafe extern "win64" fn crt_strtoull(
    s: *const u8,
    endptr: *mut *const u8,
    base: i32,
) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Bounded C string read.
        let bytes = unsafe { read_c_prefix(s, 4096) };
        let (mag, neg, overflow, consumed) = parse_u64_radix(&bytes, base);
        let end = if s.is_null() {
            ptr::null()
        } else {
            // SAFETY: `consumed <= bytes.len()`.
            unsafe { s.add(consumed) }
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(endptr, end) };
        if overflow {
            set_crt_errno(ERANGE);
            return u64::MAX;
        }
        if neg { mag.wrapping_neg() } else { mag }
    })
}

/// `ucrtbase!strtol` (`extern "win64"`): Win64 `long` is 32-bit `i32`.
///
/// # Safety
/// `s` must be NUL-terminated; `endptr`, if non-null, must be aligned and writable.
pub unsafe extern "win64" fn crt_strtol(s: *const u8, endptr: *mut *const u8, base: i32) -> i32 {
    // SAFETY: Delegates to `crt_strtoll` and clamps to 32-bit signed range.
    let v = unsafe { crt_strtoll(s, endptr, base) };
    if v > i64::from(i32::MAX) {
        set_crt_errno(ERANGE);
        i32::MAX
    } else if v < i64::from(i32::MIN) {
        set_crt_errno(ERANGE);
        i32::MIN
    } else {
        v as i32
    }
}

/// `ucrtbase!strtoul` (`extern "win64"`): Win64 `unsigned long` is 32-bit `u32`; negative inputs
/// in `[-u32::MAX, 0]` wrap modulo `2^32` without setting `ERANGE` per C/UCRT `strtoul`.
///
/// # Safety
/// `s` must be NUL-terminated; `endptr`, if non-null, must be aligned and writable.
pub unsafe extern "win64" fn crt_strtoul(s: *const u8, endptr: *mut *const u8, base: i32) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Bounded C string read.
        let bytes = unsafe { read_c_prefix(s, 4096) };
        let (mag, neg, overflow, consumed) = parse_u64_radix(&bytes, base);
        let end = if s.is_null() {
            ptr::null()
        } else {
            // SAFETY: `consumed <= bytes.len()`.
            unsafe { s.add(consumed) }
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(endptr, end) };
        if overflow || mag > u64::from(u32::MAX) {
            set_crt_errno(ERANGE);
            return u32::MAX;
        }
        let v32 = mag as u32;
        if neg { v32.wrapping_neg() } else { v32 }
    })
}

/// `ucrtbase!wcstoull` (`extern "win64"`).
///
/// # Safety
/// `s` must be aligned NUL-terminated UTF-16LE; `endptr`, if non-null, must be aligned.
pub unsafe extern "win64" fn crt_wcstoull(
    s: *const u16,
    endptr: *mut *const u16,
    base: i32,
) -> u64 {
    hle_ffi_guard(0, || {
        if s.is_null() || !s.is_aligned() {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(endptr, s) };
            return 0;
        }
        let mut ascii = Vec::new();
        for i in 0..4096usize {
            // SAFETY: Caller supplies NUL-terminated UTF-16LE string.
            let u = unsafe { *s.add(i) };
            if u == 0 || u > 0x7F {
                break;
            }
            ascii.push(u as u8);
        }
        let (mag, neg, overflow, consumed) = parse_u64_radix(&ascii, base);
        // SAFETY: `consumed <= ascii.len()`.
        unsafe { checked_write(endptr, s.add(consumed)) };
        if overflow {
            set_crt_errno(ERANGE);
            return u64::MAX;
        }
        if neg { mag.wrapping_neg() } else { mag }
    })
}

fn parse_float_prefix(bytes: &[u8]) -> (f64, usize) {
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let rest_lower: Vec<u8> = bytes[i..bytes.len().min(i + 8)]
        .iter()
        .map(u8::to_ascii_lowercase)
        .collect();
    if rest_lower.starts_with(b"infinity") {
        let sign = if bytes[start] == b'-' { -1.0 } else { 1.0 };
        return (sign * f64::INFINITY, i + 8);
    }
    if rest_lower.starts_with(b"inf") {
        let sign = if bytes[start] == b'-' { -1.0 } else { 1.0 };
        return (sign * f64::INFINITY, i + 3);
    }
    if rest_lower.starts_with(b"nan") {
        return (f64::NAN, i + 3);
    }
    let mut saw_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return (0.0, 0);
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let exp_pos = i;
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_digits = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_digits {
            i = exp_pos;
        }
    }
    let Ok(s) = std::str::from_utf8(&bytes[start..i]) else {
        return (0.0, 0);
    };
    match s.parse::<f64>() {
        Ok(v) => (v, i),
        Err(_) => (0.0, 0),
    }
}

/// `ucrtbase!strtod` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated; `endptr`, if non-null, must be aligned and writable.
pub unsafe extern "win64" fn crt_strtod(s: *const u8, endptr: *mut *const u8) -> f64 {
    hle_ffi_guard(0.0, || {
        // SAFETY: Bounded C string read.
        let bytes = unsafe { read_c_prefix(s, 4096) };
        let (val, consumed) = parse_float_prefix(&bytes);
        let end = if s.is_null() {
            ptr::null()
        } else {
            // SAFETY: `consumed <= bytes.len()`.
            unsafe { s.add(consumed) }
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(endptr, end) };
        val
    })
}

/// `ucrtbase!strtof` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated; `endptr`, if non-null, must be aligned and writable.
pub unsafe extern "win64" fn crt_strtof(s: *const u8, endptr: *mut *const u8) -> f32 {
    // SAFETY: Delegates to `crt_strtod`.
    unsafe { crt_strtod(s, endptr) as f32 }
}

/// `ucrtbase!atof` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated.
pub unsafe extern "win64" fn crt_atof(s: *const u8) -> f64 {
    // SAFETY: Delegates to `crt_strtod`.
    unsafe { crt_strtod(s, ptr::null_mut()) }
}

/// `ucrtbase!atoi` / `atol` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated.
pub unsafe extern "win64" fn crt_atoi(s: *const u8) -> i32 {
    // SAFETY: Delegates to `crt_strtol`.
    unsafe { crt_strtol(s, ptr::null_mut(), 10) }
}

/// `ucrtbase!atoll` (`extern "win64"`).
///
/// # Safety
/// `s` must be NUL-terminated.
pub unsafe extern "win64" fn crt_atoll(s: *const u8) -> i64 {
    // SAFETY: Delegates to `crt_strtoll`.
    unsafe { crt_strtoll(s, ptr::null_mut(), 10) }
}

/// `ucrtbase!_wtoi` (`extern "win64"`).
///
/// # Safety
/// `s` must be an aligned NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wtoi(s: *const u16) -> i32 {
    hle_ffi_guard(0, || {
        if s.is_null() || !s.is_aligned() {
            return 0;
        }
        let mut ascii = Vec::new();
        for i in 0..256usize {
            // SAFETY: Caller supplies NUL-terminated UTF-16LE string.
            let u = unsafe { *s.add(i) };
            if u == 0 || u > 0x7F {
                break;
            }
            ascii.push(u as u8);
        }
        let (mag, neg, overflow, _) = parse_u64_radix(&ascii, 10);
        finish_signed_i64(mag, neg, overflow).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    })
}

/// `ucrtbase!_itoa` (`extern "win64"`).
///
/// # Safety
/// `buf` must be writable for enough bytes to hold the formatted integer + NUL (up to 34 bytes).
pub unsafe extern "win64" fn crt_itoa(val: i32, buf: *mut u8, radix: i32) -> *mut u8 {
    hle_ffi_guard(buf, || {
        if buf.is_null() || !(2..=36).contains(&radix) {
            return buf;
        }
        let mut chars = Vec::with_capacity(34);
        let neg = val < 0 && radix == 10;
        let mut mag: u32 = if neg { val.unsigned_abs() } else { val as u32 };
        if mag == 0 {
            chars.push(b'0');
        } else {
            const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
            let r = radix as u32;
            while mag > 0 {
                chars.push(DIGITS[(mag % r) as usize]);
                mag /= r;
            }
            if neg {
                chars.push(b'-');
            }
            chars.reverse();
        }
        for (i, &b) in chars.iter().enumerate() {
            // SAFETY: Caller guarantees sufficient writable buffer for `_itoa`.
            unsafe { buf.add(i).write(b) };
        }
        // SAFETY: Writing NUL terminator.
        unsafe { buf.add(chars.len()).write(0) };
        buf
    })
}

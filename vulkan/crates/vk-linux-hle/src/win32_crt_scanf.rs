//! Win64 `va_list` scanning engine backing UCRT `__stdio_common_vsscanf` and
//! `__stdio_common_vswscanf`.
//!
//! Honors `_CRT_INTERNAL_SCANF_SECURECRT` (`0x0001`), handles `i64::MIN` without overflow,
//! supports `%I`/`%I32`/`%I64`, and operates directly on UTF-16 code units in wide mode.

#![allow(non_snake_case)]

use std::ffi::c_void;

use crate::win32_crt_fmt::Win64VaList;

const CRT_SCANF_SECURECRT: u64 = 0x0001;
const MAX_SCAN_LEN: usize = 1_048_576;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanLen {
    Default,
    Char,
    Short,
    Long,
    LongLong,
}

#[derive(Clone, Copy)]
enum ScanInput<'a> {
    Narrow(&'a [u8]),
    Wide(&'a [u16]),
}

impl<'a> ScanInput<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Narrow(s) => s.len(),
            Self::Wide(s) => s.len(),
        }
    }

    fn unit_at(&self, idx: usize) -> u16 {
        match self {
            Self::Narrow(s) => u16::from(s[idx]),
            Self::Wide(s) => s[idx],
        }
    }

    fn is_ws_at(&self, idx: usize) -> bool {
        let u = self.unit_at(idx);
        u <= 0x7F && (u as u8).is_ascii_whitespace()
    }

    fn is_wide(&self) -> bool {
        matches!(self, Self::Wide(_))
    }

    fn slice_ascii_prefix(&self, start: usize, max_units: usize) -> Vec<u8> {
        let end = self.len().min(start.saturating_add(max_units));
        let mut out = Vec::with_capacity(end.saturating_sub(start).min(128));
        for i in start..end {
            let u = self.unit_at(i);
            if u > 0x7F {
                break;
            }
            out.push(u as u8);
        }
        out
    }
}

unsafe fn scan_win64_units(
    input: ScanInput<'_>,
    fmt: &[u16],
    va_raw: *const c_void,
    secure: bool,
) -> i32 {
    if va_raw.is_null() {
        return -1;
    }
    let mut va = Win64VaList::new(va_raw);
    let mut ii = 0usize;
    let mut fi = 0usize;
    let mut assigned = 0i32;

    while fi < fmt.len() {
        let fc = fmt[fi];
        if fc <= 0x7F && (fc as u8).is_ascii_whitespace() {
            while fi < fmt.len() && fmt[fi] <= 0x7F && (fmt[fi] as u8).is_ascii_whitespace() {
                fi += 1;
            }
            while ii < input.len() && input.is_ws_at(ii) {
                ii += 1;
            }
            continue;
        }
        if fc != u16::from(b'%') {
            if ii >= input.len() || input.unit_at(ii) != fc {
                return if assigned == 0 && ii >= input.len() {
                    -1
                } else {
                    assigned
                };
            }
            fi += 1;
            ii += 1;
            continue;
        }
        fi += 1;
        if fi >= fmt.len() {
            break;
        }
        if fmt[fi] == u16::from(b'%') {
            while ii < input.len() && input.is_ws_at(ii) {
                ii += 1;
            }
            if ii >= input.len() || input.unit_at(ii) != u16::from(b'%') {
                return assigned;
            }
            fi += 1;
            ii += 1;
            continue;
        }

        let suppress = if fmt[fi] == u16::from(b'*') {
            fi += 1;
            true
        } else {
            false
        };

        let mut max_width: Option<usize> = None;
        let mut w = 0usize;
        let mut has_w = false;
        while fi < fmt.len() && fmt[fi] <= 0x7F && (fmt[fi] as u8).is_ascii_digit() {
            has_w = true;
            w = w
                .saturating_mul(10)
                .saturating_add(usize::from((fmt[fi] as u8) - b'0'));
            fi += 1;
        }
        if has_w {
            max_width = Some(w.clamp(1, MAX_SCAN_LEN));
        }

        let mut len_mod = ScanLen::Default;
        if fi < fmt.len() {
            match fmt[fi] as u8 {
                b'h' if fmt[fi] <= 0x7F => {
                    if fi + 1 < fmt.len() && fmt[fi + 1] == u16::from(b'h') {
                        len_mod = ScanLen::Char;
                        fi += 2;
                    } else {
                        len_mod = ScanLen::Short;
                        fi += 1;
                    }
                }
                b'l' if fmt[fi] <= 0x7F => {
                    if fi + 1 < fmt.len() && fmt[fi + 1] == u16::from(b'l') {
                        len_mod = ScanLen::LongLong;
                        fi += 2;
                    } else {
                        len_mod = ScanLen::Long;
                        fi += 1;
                    }
                }
                b'z' | b't' | b'j' if fmt[fi] <= 0x7F => {
                    len_mod = ScanLen::LongLong;
                    fi += 1;
                }
                b'I' if fmt[fi] <= 0x7F => {
                    if fi + 2 < fmt.len()
                        && fmt[fi + 1] == u16::from(b'6')
                        && fmt[fi + 2] == u16::from(b'4')
                    {
                        len_mod = ScanLen::LongLong;
                        fi += 3;
                    } else if fi + 2 < fmt.len()
                        && fmt[fi + 1] == u16::from(b'3')
                        && fmt[fi + 2] == u16::from(b'2')
                    {
                        len_mod = ScanLen::Long;
                        fi += 3;
                    } else {
                        len_mod = ScanLen::LongLong;
                        fi += 1;
                    }
                }
                _ => {}
            }
        }
        if fi >= fmt.len() {
            break;
        }
        let conv_u16 = fmt[fi];
        fi += 1;
        if conv_u16 > 0x7F {
            return assigned;
        }
        let conv = conv_u16 as u8;

        if conv == b'n' {
            if !suppress {
                // SAFETY: Caller supplies destination pointer for `%n`.
                let dst = unsafe { va.next_u64() };
                if dst == 0 {
                    return assigned;
                }
                // SAFETY: Validated non-null destination written per `len_mod`.
                unsafe { write_scanned_int(dst, ii as u64, len_mod) };
            }
            continue;
        }

        if conv != b'c' {
            while ii < input.len() && input.is_ws_at(ii) {
                ii += 1;
            }
        }
        if ii >= input.len() {
            return if assigned == 0 { -1 } else { assigned };
        }

        match conv {
            b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'p' => {
                let radix = match conv {
                    b'd' | b'u' => 10,
                    b'i' => 0,
                    b'x' | b'X' | b'p' => 16,
                    _ => 8,
                };
                let ascii = input.slice_ascii_prefix(ii, max_width.unwrap_or(256));
                let Some((val, consumed)) = parse_int_token(&ascii, max_width, radix) else {
                    return assigned;
                };
                ii += consumed;
                if !suppress {
                    // SAFETY: Caller supplies integer destination pointer.
                    let dst = unsafe { va.next_u64() };
                    if dst == 0 {
                        return assigned;
                    }
                    let eff_len = if conv == b'p' {
                        ScanLen::LongLong
                    } else {
                        len_mod
                    };
                    // SAFETY: Writing scanned integer to validated non-null destination.
                    unsafe { write_scanned_int(dst, val, eff_len) };
                    assigned += 1;
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
                let ascii = input.slice_ascii_prefix(ii, max_width.unwrap_or(256));
                let Some((val, consumed)) = parse_float_token(&ascii, max_width) else {
                    return assigned;
                };
                ii += consumed;
                if !suppress {
                    // SAFETY: Caller supplies float/double destination pointer.
                    let dst = unsafe { va.next_u64() };
                    if dst == 0 {
                        return assigned;
                    }
                    if matches!(len_mod, ScanLen::Long | ScanLen::LongLong) {
                        let p = dst as *mut f64;
                        if !p.is_aligned() {
                            return assigned;
                        }
                        // SAFETY: Validated non-null aligned `f64` destination.
                        unsafe { p.write(val) };
                    } else {
                        let p = dst as *mut f32;
                        if !p.is_aligned() {
                            return assigned;
                        }
                        // SAFETY: Validated non-null aligned `f32` destination.
                        unsafe { p.write(val as f32) };
                    }
                    assigned += 1;
                }
            }
            b's' => {
                let limit = max_width.unwrap_or(MAX_SCAN_LEN);
                let start = ii;
                while ii < input.len() && (ii - start) < limit && !input.is_ws_at(ii) {
                    ii += 1;
                }
                if ii == start {
                    return assigned;
                }
                if !suppress {
                    // SAFETY: Caller supplies string destination pointer.
                    let dst = unsafe { va.next_u64() };
                    // Under `_CRT_INTERNAL_SCANF_SECURECRT`, UCRT passes an extra buffer-size slot.
                    let buf_cap = if secure {
                        // SAFETY: Secure scanf always provides buffer size immediately after pointer.
                        Some((unsafe { va.next_u64() } as u32) as usize)
                    } else {
                        None
                    };
                    if dst == 0 {
                        return assigned;
                    }
                    let write_wide = (input.is_wide() && len_mod != ScanLen::Short)
                        || (!input.is_wide() && len_mod == ScanLen::Long);
                    // SAFETY: Writing scanned string into caller destination with `buf_cap` bounds check.
                    if !unsafe { write_scanned_str(input, start, ii, dst, write_wide, buf_cap) } {
                        return assigned;
                    }
                    assigned += 1;
                }
            }
            b'c' => {
                let count = max_width.unwrap_or(1);
                if ii + count > input.len() {
                    return assigned;
                }
                let start = ii;
                ii += count;
                if !suppress {
                    // SAFETY: Caller supplies char buffer destination pointer.
                    let dst = unsafe { va.next_u64() };
                    let buf_cap = if secure {
                        // SAFETY: Secure scanf provides buffer size immediately after pointer.
                        Some((unsafe { va.next_u64() } as u32) as usize)
                    } else {
                        None
                    };
                    if dst == 0 || buf_cap.is_some_and(|cap| count > cap) {
                        return assigned;
                    }
                    let write_wide = (input.is_wide() && len_mod != ScanLen::Short)
                        || (!input.is_wide() && len_mod == ScanLen::Long);
                    // SAFETY: Copying exact `count` units into validated non-null destination.
                    if !unsafe { write_scanned_chars(input, start, count, dst, write_wide) } {
                        return assigned;
                    }
                    assigned += 1;
                }
            }
            _ => return assigned,
        }
    }

    assigned
}

unsafe fn write_scanned_str(
    input: ScanInput<'_>,
    start: usize,
    end: usize,
    dst: u64,
    write_wide: bool,
    buf_cap: Option<usize>,
) -> bool {
    if write_wide {
        let p = dst as *mut u16;
        if !p.is_aligned() {
            return false;
        }
        let units: Vec<u16> = match input {
            ScanInput::Wide(s) => s[start..end].to_vec(),
            ScanInput::Narrow(s) => String::from_utf8_lossy(&s[start..end]).encode_utf16().collect(),
        };
        if let Some(cap) = buf_cap
            && (cap == 0 || units.len() >= cap)
        {
            if cap > 0 {
                // SAFETY: `p` is non-null aligned writable for at least 1 unit.
                unsafe { p.write(0) };
            }
            return false;
        }
        for (idx, &u) in units.iter().enumerate() {
            // SAFETY: Caller guarantees destination capacity (validated against `buf_cap` in secure mode).
            unsafe { p.add(idx).write(u) };
        }
        // SAFETY: NUL-terminating scanned wide string.
        unsafe { p.add(units.len()).write(0) };
        true
    } else {
        let p = dst as *mut u8;
        let bytes: Vec<u8> = match input {
            ScanInput::Narrow(s) => s[start..end].to_vec(),
            ScanInput::Wide(s) => String::from_utf16_lossy(&s[start..end]).into_bytes(),
        };
        if let Some(cap) = buf_cap
            && (cap == 0 || bytes.len() >= cap)
        {
            if cap > 0 {
                // SAFETY: `p` is non-null writable for at least 1 byte.
                unsafe { p.write(0) };
            }
            return false;
        }
        for (idx, &b) in bytes.iter().enumerate() {
            // SAFETY: Caller guarantees destination capacity (validated against `buf_cap` in secure mode).
            unsafe { p.add(idx).write(b) };
        }
        // SAFETY: NUL-terminating scanned narrow string.
        unsafe { p.add(bytes.len()).write(0) };
        true
    }
}

unsafe fn write_scanned_chars(
    input: ScanInput<'_>,
    start: usize,
    count: usize,
    dst: u64,
    write_wide: bool,
) -> bool {
    if write_wide {
        let p = dst as *mut u16;
        if !p.is_aligned() {
            return false;
        }
        for idx in 0..count {
            // SAFETY: Caller guarantees destination capacity for `count` UTF-16 units.
            unsafe { p.add(idx).write(input.unit_at(start + idx)) };
        }
        true
    } else {
        let p = dst as *mut u8;
        for idx in 0..count {
            // SAFETY: Caller guarantees destination capacity for `count` bytes.
            unsafe { p.add(idx).write(input.unit_at(start + idx) as u8) };
        }
        true
    }
}

unsafe fn write_scanned_int(dst: u64, val: u64, len: ScanLen) {
    match len {
        ScanLen::Char => {
            let p = dst as *mut u8;
            // SAFETY: Non-null 1-byte destination from caller `va_list`.
            unsafe { p.write(val as u8) };
        }
        ScanLen::Short => {
            let p = dst as *mut u16;
            // SAFETY: Non-null `u16` destination; `write_unaligned` supports packed x86-64 structs.
            unsafe { p.write_unaligned(val as u16) };
        }
        ScanLen::LongLong => {
            let p = dst as *mut u64;
            // SAFETY: Non-null `u64` destination; `write_unaligned` supports packed x86-64 structs.
            unsafe { p.write_unaligned(val) };
        }
        ScanLen::Default | ScanLen::Long => {
            let p = dst as *mut u32;
            // SAFETY: Non-null `u32` destination; `write_unaligned` supports packed x86-64 structs.
            unsafe { p.write_unaligned(val as u32) };
        }
    }
}

fn parse_int_token(bytes: &[u8], max_width: Option<usize>, mut radix: u32) -> Option<(u64, usize)> {
    let limit = max_width.unwrap_or(bytes.len()).min(bytes.len());
    let mut i = 0usize;
    let mut neg = false;
    if i < limit && (bytes[i] == b'-' || bytes[i] == b'+') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    if radix == 0 {
        if i + 1 < limit && bytes[i] == b'0' && matches!(bytes[i + 1], b'x' | b'X') {
            radix = 16;
            i += 2;
        } else if i < limit && bytes[i] == b'0' {
            radix = 8;
        } else {
            radix = 10;
        }
    } else if radix == 16
        && i + 1 < limit
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X')
    {
        i += 2;
    }
    let digit_start = i;
    let mut acc: u64 = 0;
    while i < limit {
        let Some(d) = (bytes[i] as char).to_digit(radix) else {
            break;
        };
        acc = acc.wrapping_mul(u64::from(radix)).wrapping_add(u64::from(d));
        i += 1;
    }
    if i == digit_start {
        return None;
    }
    let final_val = if neg { acc.wrapping_neg() } else { acc };
    Some((final_val, i))
}

fn parse_float_token(bytes: &[u8], max_width: Option<usize>) -> Option<(f64, usize)> {
    let limit = max_width.unwrap_or(bytes.len()).min(bytes.len());
    let mut i = 0usize;
    if i < limit && matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let mut saw_digit = false;
    while i < limit && bytes[i].is_ascii_digit() {
        saw_digit = true;
        i += 1;
    }
    if i < limit && bytes[i] == b'.' {
        i += 1;
        while i < limit && bytes[i].is_ascii_digit() {
            saw_digit = true;
            i += 1;
        }
    }
    if !saw_digit {
        return None;
    }
    if i < limit && matches!(bytes[i], b'e' | b'E') {
        let exp_pos = i;
        i += 1;
        if i < limit && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_digits = i;
        while i < limit && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_digits {
            i = exp_pos;
        }
    }
    let s = std::str::from_utf8(&bytes[..i]).ok()?;
    let val = s.parse::<f64>().ok()?;
    Some((val, i))
}

/// `ucrtbase!__stdio_common_vsscanf` (`extern "win64"`).
///
/// # Safety
/// `buffer` and `format` must be valid readable strings; `va_list` must supply writable destinations.
pub unsafe extern "win64" fn crt_stdio_common_vsscanf(
    options: u64,
    buffer: *const u8,
    buffer_count: usize,
    format: *const u8,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    crate::abi::hle_ffi_guard(-1, || {
        if buffer.is_null() || format.is_null() || va_list.is_null() {
            return -1;
        }
        let max_in = buffer_count.min(MAX_SCAN_LEN);
        let mut bytes = Vec::new();
        for i in 0..max_in {
            // SAFETY: Caller supplies readable input string up to NUL or `buffer_count`.
            let b = unsafe { *buffer.add(i) };
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        // SAFETY: Bounded C string read for `format`.
        let Some(fmt) = (unsafe { crate::abi::read_ascii_z(format, 65_536) }) else {
            return -1;
        };
        let fmt_units: Vec<u16> = fmt.bytes().map(u16::from).collect();
        let secure = (options & CRT_SCANF_SECURECRT) != 0;
        // SAFETY: Scanning into caller-supplied `va_list` pointers.
        unsafe { scan_win64_units(ScanInput::Narrow(&bytes), &fmt_units, va_list, secure) }
    })
}

/// `ucrtbase!__stdio_common_vswscanf` (`extern "win64"`).
///
/// # Safety
/// `buffer` and `format` must be valid readable UTF-16LE strings; `va_list` must supply writable
/// destinations.
pub unsafe extern "win64" fn crt_stdio_common_vswscanf(
    options: u64,
    buffer: *const u16,
    buffer_count: usize,
    format: *const u16,
    _locale: *mut c_void,
    va_list: *const c_void,
) -> i32 {
    crate::abi::hle_ffi_guard(-1, || {
        if buffer.is_null()
            || !buffer.is_aligned()
            || format.is_null()
            || !format.is_aligned()
            || va_list.is_null()
        {
            return -1;
        }
        let max_in = buffer_count.min(MAX_SCAN_LEN);
        let mut units = Vec::new();
        for i in 0..max_in {
            // SAFETY: Caller supplies readable UTF-16LE input up to NUL or `buffer_count`.
            let u = unsafe { *buffer.add(i) };
            if u == 0 {
                break;
            }
            units.push(u);
        }
        let mut fmt_units = Vec::new();
        for i in 0..65_536usize {
            // SAFETY: Caller supplies NUL-terminated UTF-16LE format string.
            let u = unsafe { *format.add(i) };
            if u == 0 {
                break;
            }
            fmt_units.push(u);
        }
        let secure = (options & CRT_SCANF_SECURECRT) != 0;
        // SAFETY: Scanning into caller-supplied `va_list` pointers.
        unsafe { scan_win64_units(ScanInput::Wide(&units), &fmt_units, va_list, secure) }
    })
}

//! Win64 `va_list` formatting engine backing UCRT `__stdio_common_v*printf*` shims.
//!
//! Supports flags (`-`, `+`, ` `, `0`, `#`), width & `*`, precision & `.*`, length modifiers
//! (`hh`, `h`, `l`, `ll`, `z`, `t`, `j`, `I`, `I32`, `I64`, `w`), and specifiers
//! (`d`, `i`, `u`, `x`, `X`, `o`, `p`, `s`, `S`, `c`, `C`, `f`, `F`, `e`, `E`, `g`, `G`, `%`).

use std::ffi::c_void;
use std::fmt::Write as _;

/// Cursor over a Microsoft x64 `va_list` (contiguous 8-byte argument slots).
pub(crate) struct Win64VaList {
    ptr: *const u64,
    remaining: usize,
}

impl Win64VaList {
    /// Creates a bounded `Win64VaList` cursor (capped at 256 args to prevent runaway reads).
    pub(crate) fn new(raw: *const c_void) -> Self {
        Self {
            ptr: raw.cast::<u64>(),
            remaining: if raw.is_null() { 0 } else { 256 },
        }
    }

    /// Reads the next 8-byte Win64 variadic slot (0 if null/exhausted).
    ///
    /// # Safety
    /// Caller guarantees `raw` points to enough valid Win64 `va_list` slots for the format string.
    pub(crate) unsafe fn next_u64(&mut self) -> u64 {
        if self.ptr.is_null() || self.remaining == 0 {
            return 0;
        }
        // SAFETY: Validated non-null and within caller's `va_list` argument sequence.
        let val = unsafe { self.ptr.read_unaligned() };
        // SAFETY: Advancing by one 8-byte slot inside the `va_list` buffer.
        self.ptr = unsafe { self.ptr.add(1) };
        self.remaining -= 1;
        val
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LengthMod {
    Default,
    Char,     // hh
    Short,    // h
    Long,     // l (32-bit int on Win64, wide for %s/%c)
    LongLong, // ll / I64
    Size,     // z / t / j / I
    Wide,     // w
}

#[derive(Default)]
struct FmtSpec {
    left: bool,
    plus: bool,
    space: bool,
    zero: bool,
    alt: bool,
    width: usize,
    precision: Option<usize>,
    length: Option<LengthMod>,
}

/// Formats a UTF-8/UTF-16-decoded `fmt` string using a Win64 `va_list` into a `String`.
///
/// `wide_mode` selects whether bare `%s` / `%c` read UTF-16 (`true`, `wprintf`) or narrow bytes
/// (`false`, `printf`).
///
/// # Safety
/// `va_raw` must point to valid Win64 variadic arguments matching every specifier in `fmt`.
pub(crate) unsafe fn format_win64_printf(
    fmt: &str,
    va_raw: *const c_void,
    wide_mode: bool,
) -> String {
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut va = Win64VaList::new(va_raw);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&fmt[start..i]);
            continue;
        }
        i += 1; // skip '%'
        if i >= bytes.len() {
            out.push('%');
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut spec = FmtSpec::default();
        // 1. Flags
        while i < bytes.len() {
            match bytes[i] {
                b'-' => spec.left = true,
                b'+' => spec.plus = true,
                b' ' => spec.space = true,
                b'0' => spec.zero = true,
                b'#' => spec.alt = true,
                _ => break,
            }
            i += 1;
        }

        // 2. Width (capped at MAX_FMT_WIDTH to prevent OOM/DoS loops)
        const MAX_FMT_WIDTH: usize = 65_536;
        if i < bytes.len() && bytes[i] == b'*' {
            // SAFETY: Caller supplies integer width argument for `*`.
            let w = unsafe { va.next_u64() } as i32;
            if w < 0 {
                spec.left = true;
                spec.width = (w.unsigned_abs() as usize).min(MAX_FMT_WIDTH);
            } else {
                spec.width = (w as usize).min(MAX_FMT_WIDTH);
            }
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                spec.width = spec
                    .width
                    .saturating_mul(10)
                    .saturating_add(usize::from(bytes[i] - b'0'))
                    .min(MAX_FMT_WIDTH);
                i += 1;
            }
        }

        // 3. Precision (capped at MAX_FMT_WIDTH)
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                // SAFETY: Caller supplies integer precision argument for `.*`.
                let p = unsafe { va.next_u64() } as i32;
                spec.precision = if p < 0 {
                    None
                } else {
                    Some((p as usize).min(MAX_FMT_WIDTH))
                };
                i += 1;
            } else {
                let mut p = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add(usize::from(bytes[i] - b'0'))
                        .min(MAX_FMT_WIDTH);
                    i += 1;
                }
                spec.precision = Some(p);
            }
        }

        // 4. Length modifier
        let mut len_mod = LengthMod::Default;
        if i < bytes.len() {
            match bytes[i] {
                b'h' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'h' {
                        len_mod = LengthMod::Char;
                        i += 2;
                    } else {
                        len_mod = LengthMod::Short;
                        i += 1;
                    }
                }
                b'l' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'l' {
                        len_mod = LengthMod::LongLong;
                        i += 2;
                    } else {
                        len_mod = LengthMod::Long;
                        i += 1;
                    }
                }
                b'z' | b't' | b'j' => {
                    len_mod = LengthMod::Size;
                    i += 1;
                }
                b'w' => {
                    len_mod = LengthMod::Wide;
                    i += 1;
                }
                b'I' => {
                    if i + 2 < bytes.len() && bytes[i + 1] == b'6' && bytes[i + 2] == b'4' {
                        len_mod = LengthMod::LongLong;
                        i += 3;
                    } else if i + 2 < bytes.len() && bytes[i + 1] == b'3' && bytes[i + 2] == b'2' {
                        len_mod = LengthMod::Long;
                        i += 3;
                    } else {
                        len_mod = LengthMod::Size;
                        i += 1;
                    }
                }
                b'L' => {
                    i += 1;
                }
                _ => {}
            }
        }
        spec.length = Some(len_mod);

        if i >= bytes.len() {
            break;
        }
        let conv = bytes[i];
        i += 1;

        // SAFETY: Dispatching specifier with caller-provided `va_list`.
        unsafe { format_one_spec(&mut out, conv, &spec, len_mod, wide_mode, &mut va) };
    }
    out
}

unsafe fn format_one_spec(
    out: &mut String,
    conv: u8,
    spec: &FmtSpec,
    len_mod: LengthMod,
    wide_mode: bool,
    va: &mut Win64VaList,
) {
    match conv {
        b'd' | b'i' => {
            // SAFETY: Caller supplies integer argument for `%d`/`%i`.
            let raw = unsafe { va.next_u64() };
            let val: i64 = match len_mod {
                LengthMod::Char => i64::from(raw as i8),
                LengthMod::Short => i64::from(raw as i16),
                LengthMod::LongLong | LengthMod::Size => raw as i64,
                _ => i64::from(raw as i32),
            };
            let neg = val < 0;
            let mag = val.unsigned_abs();
            let prefix = if neg {
                "-"
            } else if spec.plus {
                "+"
            } else if spec.space {
                " "
            } else {
                ""
            };
            let digits = if mag == 0 && spec.precision == Some(0) {
                String::new()
            } else {
                mag.to_string()
            };
            emit_numeric(out, prefix, &digits, spec);
        }
        b'u' | b'x' | b'X' | b'o' => {
            // SAFETY: Caller supplies unsigned integer argument.
            let raw = unsafe { va.next_u64() };
            let val: u64 = match len_mod {
                LengthMod::Char => u64::from(raw as u8),
                LengthMod::Short => u64::from(raw as u16),
                LengthMod::LongLong | LengthMod::Size => raw,
                _ => u64::from(raw as u32),
            };
            let mut prefix = "";
            let digits = if val == 0 && spec.precision == Some(0) {
                if conv == b'o' && spec.alt {
                    String::from("0")
                } else {
                    String::new()
                }
            } else {
                match conv {
                    b'u' => val.to_string(),
                    b'x' => {
                        if spec.alt && val != 0 {
                            prefix = "0x";
                        }
                        format!("{val:x}")
                    }
                    b'X' => {
                        if spec.alt && val != 0 {
                            prefix = "0X";
                        }
                        format!("{val:X}")
                    }
                    _ => {
                        if spec.alt && val != 0 {
                            prefix = "0";
                        }
                        format!("{val:o}")
                    }
                }
            };
            emit_numeric(out, prefix, &digits, spec);
        }
        b'p' => {
            // SAFETY: Caller supplies pointer argument for `%p`.
            let ptr_val = unsafe { va.next_u64() };
            let s = format!("{ptr_val:016X}");
            emit_padded(out, &s, spec.width, spec.left, ' ');
        }
        b'c' | b'C' => {
            // SAFETY: Caller supplies character code argument.
            let raw = unsafe { va.next_u64() };
            let is_wide = match (conv, len_mod, wide_mode) {
                (_, LengthMod::Long | LengthMod::Wide, _) => true,
                (_, LengthMod::Short, _) => false,
                (b'C', _, w) => !w,
                (_, _, w) => w,
            };
            let ch = if is_wide {
                char::from_u32(u32::from(raw as u16)).unwrap_or('\u{FFFD}')
            } else {
                char::from(raw as u8)
            };
            let mut tmp = [0u8; 4];
            let s = ch.encode_utf8(&mut tmp);
            emit_padded(out, s, spec.width, spec.left, ' ');
        }
        b's' | b'S' => {
            // SAFETY: Caller supplies pointer to NUL-terminated string.
            let raw = unsafe { va.next_u64() };
            let is_wide = match (conv, len_mod, wide_mode) {
                (_, LengthMod::Long | LengthMod::Wide, _) => true,
                (_, LengthMod::Short, _) => false,
                (b'S', _, w) => !w,
                (_, _, w) => w,
            };
            let text = if raw == 0 {
                String::from("(null)")
            } else if is_wide {
                // SAFETY: Non-null wide string pointer supplied for `%ls`/`%ws`/wide `%s`.
                unsafe { read_wide_lossy(raw as *const u16, spec.precision) }
            } else {
                // SAFETY: Non-null narrow string pointer supplied for `%s`/`%hs`.
                unsafe { read_narrow_lossy(raw as *const u8, spec.precision) }
            };
            let truncated = match spec.precision {
                Some(max_chars) => text.chars().take(max_chars).collect::<String>(),
                None => text,
            };
            emit_padded(out, &truncated, spec.width, spec.left, ' ');
        }
        b'f' | b'F' | b'e' | b'E' | b'g' | b'G' => {
            // SAFETY: Caller supplies `double` in 8-byte Win64 variadic slot.
            let bits = unsafe { va.next_u64() };
            let val = f64::from_bits(bits);
            let formatted = format_float(val, conv, spec);
            emit_float_padded(out, &formatted, spec);
        }
        b'n' => {
            // UCRT disables `%n` by default for security: consume argument slot safely without writing memory.
            // SAFETY: Consuming the unused `%n` pointer slot from `va_list`.
            let _ = unsafe { va.next_u64() };
        }
        other => {
            out.push('%');
            out.push(char::from(other));
        }
    }
}

unsafe fn read_narrow_lossy(ptr: *const u8, max_len: Option<usize>) -> String {
    let cap = max_len.unwrap_or(1_048_576).min(1_048_576);
    let mut bytes = Vec::new();
    for i in 0..cap {
        // SAFETY: Caller supplies readable NUL-terminated or precision-bounded C string.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

unsafe fn read_wide_lossy(ptr: *const u16, max_len: Option<usize>) -> String {
    let cap = max_len.unwrap_or(1_048_576).min(1_048_576);
    let mut units = Vec::new();
    for i in 0..cap {
        // SAFETY: Caller supplies readable NUL-terminated or precision-bounded UTF-16 string;
        // `read_unaligned` safely handles 1-byte aligned guest buffers.
        let u = unsafe { ptr.add(i).read_unaligned() };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

fn emit_numeric(out: &mut String, prefix: &str, digits: &str, spec: &FmtSpec) {
    let prec = spec.precision.unwrap_or(0);
    let prec_zeros = prec.saturating_sub(digits.len());
    let total_len = prefix.len() + prec_zeros + digits.len();
    let pad = spec.width.saturating_sub(total_len);
    let zero_pad = spec.zero && !spec.left && spec.precision.is_none();

    if !spec.left && !zero_pad {
        for _ in 0..pad {
            out.push(' ');
        }
    }
    out.push_str(prefix);
    if zero_pad {
        for _ in 0..pad {
            out.push('0');
        }
    }
    for _ in 0..prec_zeros {
        out.push('0');
    }
    out.push_str(digits);
    if spec.left {
        for _ in 0..pad {
            out.push(' ');
        }
    }
}

fn emit_padded(out: &mut String, text: &str, width: usize, left: bool, pad_ch: char) {
    let char_len = text.chars().count();
    let pad = width.saturating_sub(char_len);
    if !left {
        for _ in 0..pad {
            out.push(pad_ch);
        }
    }
    out.push_str(text);
    if left {
        for _ in 0..pad {
            out.push(' ');
        }
    }
}

fn format_float(val: f64, conv: u8, spec: &FmtSpec) -> String {
    let upper = matches!(conv, b'F' | b'E' | b'G');
    if val.is_nan() {
        return if upper {
            String::from("NAN")
        } else {
            String::from("nan")
        };
    }
    let sign = if val.is_sign_negative() {
        "-"
    } else if spec.plus {
        "+"
    } else if spec.space {
        " "
    } else {
        ""
    };
    let abs = val.abs();
    if abs.is_infinite() {
        return format!("{sign}{}", if upper { "INF" } else { "inf" });
    }
    let prec = spec.precision.unwrap_or(6).min(128);
    let mut body = String::new();
    match conv {
        b'f' | b'F' => {
            let _ = write!(&mut body, "{abs:.prec$}");
            if spec.alt && prec == 0 {
                body.push('.');
            }
        }
        b'e' | b'E' => {
            format_sci(&mut body, abs, prec, upper, spec.alt);
        }
        _ => {
            // %g / %G
            let sig = prec.max(1);
            let exp = if abs == 0.0 {
                0
            } else {
                abs.log10().floor() as i32
            };
            if exp < -4 || exp >= sig as i32 {
                format_sci(&mut body, abs, sig - 1, upper, spec.alt);
                if !spec.alt {
                    trim_sci_trailing_zeros(&mut body);
                }
            } else {
                let frac_digits = (sig as i32 - 1 - exp).max(0) as usize;
                let _ = write!(&mut body, "{abs:.frac_digits$}");
                if !spec.alt && body.contains('.') {
                    while body.ends_with('0') {
                        body.pop();
                    }
                    if body.ends_with('.') {
                        body.pop();
                    }
                } else if spec.alt && !body.contains('.') {
                    body.push('.');
                }
            }
        }
    }
    format!("{sign}{body}")
}

fn format_sci(out: &mut String, abs: f64, prec: usize, upper: bool, alt: bool) {
    let raw = if upper {
        format!("{abs:.prec$E}")
    } else {
        format!("{abs:.prec$e}")
    };
    let sep = if upper { 'E' } else { 'e' };
    if let Some((mant, exp_str)) = raw.split_once(sep) {
        out.push_str(mant);
        if alt && prec == 0 && !mant.contains('.') {
            out.push('.');
        }
        out.push(sep);
        let exp: i32 = exp_str.parse().unwrap_or(0);
        if exp < 0 {
            let _ = write!(out, "-{:02}", exp.unsigned_abs());
        } else {
            let _ = write!(out, "+{exp:02}");
        }
    } else {
        out.push_str(&raw);
    }
}

fn trim_sci_trailing_zeros(s: &mut String) {
    if let Some(pos) = s.find(['e', 'E']) {
        let mut mant = s[..pos].to_string();
        let exp_part = s[pos..].to_string();
        if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        s.clear();
        s.push_str(&mant);
        s.push_str(&exp_part);
    }
}

fn emit_float_padded(out: &mut String, formatted: &str, spec: &FmtSpec) {
    let pad = spec.width.saturating_sub(formatted.len());
    let is_special = formatted.ends_with("nan")
        || formatted.ends_with("NAN")
        || formatted.ends_with("inf")
        || formatted.ends_with("INF");
    if spec.zero && !spec.left && !is_special {
        let has_sign = formatted.starts_with(['-', '+', ' ']);
        if has_sign {
            out.push_str(&formatted[..1]);
            for _ in 0..pad {
                out.push('0');
            }
            out.push_str(&formatted[1..]);
        } else {
            for _ in 0..pad {
                out.push('0');
            }
            out.push_str(formatted);
        }
    } else {
        emit_padded(out, formatted, spec.width, spec.left, ' ');
    }
}

pub use crate::win32_crt_printf::{
    crt_stdio_common_vfprintf, crt_stdio_common_vfwprintf, crt_stdio_common_vsnprintf_s,
    crt_stdio_common_vsnwprintf_s, crt_stdio_common_vsprintf, crt_stdio_common_vsprintf_s,
    crt_stdio_common_vswprintf, crt_stdio_common_vswprintf_s,
};

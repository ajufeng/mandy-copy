//! Native Linux x86-64 **`extern "win64"`** UCRT string, wide-string, and ctype shims.

#![allow(non_snake_case)]

use std::cell::Cell;
use std::ptr;

use crate::abi::{checked_mut, checked_slice_mut, hle_ffi_guard};
use crate::win32_crt::{crt_malloc, crt_strlen, crt_strnlen, crt_wcslen};

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const WEOF: u16 = 0xFFFF;
const TRUNCATE: usize = usize::MAX;

thread_local! {
    static STRTOK_STATE: Cell<*mut u8> = const { Cell::new(ptr::null_mut()) };
}

#[inline]
fn ascii_lower(b: u8) -> u8 {
    b.to_ascii_lowercase()
}

#[inline]
fn w_lower(u: u16) -> u16 {
    if u <= 0x7F {
        u16::from((u as u8).to_ascii_lowercase())
    } else {
        u
    }
}

// ---- CType Narrow & Wide ---------------------------------------------------

pub extern "win64" fn crt_isalnum(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_alphanumeric())
}
pub extern "win64" fn crt_isalpha(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_alphabetic())
}
pub extern "win64" fn crt_isdigit(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_digit())
}
pub extern "win64" fn crt_islower(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_lowercase())
}
pub extern "win64" fn crt_isupper(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_uppercase())
}
pub extern "win64" fn crt_isspace(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && matches!(c as u8, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C))
}
pub extern "win64" fn crt_isxdigit(c: i32) -> i32 {
    i32::from((0..=255).contains(&c) && (c as u8).is_ascii_hexdigit())
}
pub extern "win64" fn crt_iswalnum(c: u16) -> i32 {
    i32::from(char::from_u32(u32::from(c)).is_some_and(char::is_alphanumeric))
}
pub extern "win64" fn crt_iswdigit(c: u16) -> i32 {
    i32::from(c <= 0x7F && (c as u8).is_ascii_digit())
}
pub extern "win64" fn crt_iswspace(c: u16) -> i32 {
    i32::from(char::from_u32(u32::from(c)).is_some_and(char::is_whitespace))
}
pub extern "win64" fn crt_iswxdigit(c: u16) -> i32 {
    i32::from(c <= 0x7F && (c as u8).is_ascii_hexdigit())
}
pub extern "win64" fn crt_tolower(c: i32) -> i32 {
    if (0..=255).contains(&c) {
        i32::from((c as u8).to_ascii_lowercase())
    } else {
        c
    }
}
pub extern "win64" fn crt_toupper(c: i32) -> i32 {
    if (0..=255).contains(&c) {
        i32::from((c as u8).to_ascii_uppercase())
    } else {
        c
    }
}
pub extern "win64" fn crt_btowc(c: i32) -> u16 {
    if (0..=0x7F).contains(&c) { c as u16 } else { WEOF }
}

// ---- Narrow Strings --------------------------------------------------------

/// `ucrtbase!__strncnt` (`extern "win64"`).
///
/// # Safety
/// `s` must be readable up to NUL or `count` bytes.
pub unsafe extern "win64" fn crt_strncnt(s: *const u8, count: usize) -> usize {
    // SAFETY: Identical semantics to `strnlen`.
    unsafe { crt_strnlen(s, count) }
}

/// `ucrtbase!_stricmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be valid NUL-terminated byte strings.
pub unsafe extern "win64" fn crt_stricmp(a: *const u8, b: *const u8) -> i32 {
    if a.is_null() || b.is_null() {
        return 0;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Caller supplies NUL-terminated byte strings.
        let (x, y) = unsafe { (ascii_lower(*a.add(i)), ascii_lower(*b.add(i))) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
        i += 1;
    }
}

/// `ucrtbase!_strnicmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be readable up to NUL or `n` bytes.
pub unsafe extern "win64" fn crt_strnicmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    if a.is_null() || b.is_null() || n == 0 {
        return 0;
    }
    for i in 0..n {
        // SAFETY: Caller guarantees readable bytes up to NUL or `n`.
        let (x, y) = unsafe { (ascii_lower(*a.add(i)), ascii_lower(*b.add(i))) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
    }
    0
}

/// `ucrtbase!strcpy` (`extern "win64"`).
///
/// # Safety
/// `src` must be NUL-terminated; `dst` must be writable for `strlen(src) + 1` bytes.
pub unsafe extern "win64" fn crt_strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    if dst.is_null() || src.is_null() {
        return dst;
    }
    // SAFETY: Caller supplies NUL-terminated `src` and sufficient `dst`.
    let len = unsafe { crt_strlen(src) };
    // SAFETY: Non-overlapping copy of `len + 1` bytes including NUL.
    unsafe { ptr::copy(src, dst, len + 1) };
    dst
}

/// `ucrtbase!strcpy_s` (`extern "win64"`).
///
/// # Safety
/// `dst` must be writable for `dst_sz` bytes; `src` must be NUL-terminated.
pub unsafe extern "win64" fn crt_strcpy_s(dst: *mut u8, dst_sz: usize, src: *const u8) -> i32 {
    hle_ffi_guard(EINVAL, || {
        if dst.is_null() || dst_sz == 0 || dst_sz > isize::MAX as usize {
            return EINVAL;
        }
        if src.is_null() {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        // SAFETY: Caller supplies NUL-terminated `src`.
        let len = unsafe { crt_strlen(src) };
        if len >= dst_sz {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return ERANGE;
        }
        // SAFETY: Raw pointer copy avoids holding `&mut [u8]` across `ptr::copy`; `len + 1 <= dst_sz`.
        unsafe { ptr::copy(src, dst, len + 1) };
        0
    })
}

/// `ucrtbase!strncpy` (`extern "win64"`).
///
/// # Safety
/// `dst` must be writable for `count` bytes; `src` readable up to NUL or `count`.
pub unsafe extern "win64" fn crt_strncpy(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    if dst.is_null() || src.is_null() || count == 0 {
        return dst;
    }
    let mut i = 0usize;
    while i < count {
        // SAFETY: Readable within `count` bytes.
        let b = unsafe { *src.add(i) };
        // SAFETY: Writable within `count` bytes.
        unsafe { dst.add(i).write(b) };
        i += 1;
        if b == 0 {
            break;
        }
    }
    while i < count {
        // SAFETY: Zero-padding remaining tail bytes up to `count`.
        unsafe { dst.add(i).write(0) };
        i += 1;
    }
    dst
}

/// `ucrtbase!strncpy_s` (`extern "win64"`).
///
/// # Safety
/// `dst` must be writable for `dst_sz` bytes; `src` readable up to NUL or `count`.
pub unsafe extern "win64" fn crt_strncpy_s(
    dst: *mut u8,
    dst_sz: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    hle_ffi_guard(EINVAL, || {
        if dst.is_null() || dst_sz == 0 || dst_sz > isize::MAX as usize {
            return EINVAL;
        }
        if src.is_null() {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        let max_scan = if count == TRUNCATE { dst_sz } else { count };
        // SAFETY: Bounded scan of `src`.
        let src_len = unsafe { crt_strnlen(src, max_scan) };
        if count == TRUNCATE {
            let copy_len = src_len.min(dst_sz - 1);
            // SAFETY: Raw pointer copy + NUL termination strictly within `dst_sz`.
            unsafe {
                ptr::copy(src, dst, copy_len);
                dst.add(copy_len).write(0);
            }
            return if src_len >= dst_sz { 80 } else { 0 }; // STRUNCATE = 80
        }
        if src_len >= dst_sz {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return ERANGE;
        }
        // SAFETY: Raw pointer copy + NUL termination strictly within `dst_sz`.
        unsafe {
            ptr::copy(src, dst, src_len);
            dst.add(src_len).write(0);
        }
        0
    })
}

/// `ucrtbase!strcat` (`extern "win64"`).
///
/// # Safety
/// `dst` and `src` must be NUL-terminated; `dst` must have space for both + NUL.
pub unsafe extern "win64" fn crt_strcat(dst: *mut u8, src: *const u8) -> *mut u8 {
    if dst.is_null() || src.is_null() {
        return dst;
    }
    // SAFETY: Caller supplies NUL-terminated `dst` and `src`.
    let dlen = unsafe { crt_strlen(dst) };
    // SAFETY: Caller supplies NUL-terminated `src`.
    let slen = unsafe { crt_strlen(src) };
    // SAFETY: Appending `slen + 1` bytes at end of `dst`.
    unsafe { ptr::copy(src, dst.add(dlen), slen + 1) };
    dst
}

/// `ucrtbase!strcat_s` (`extern "win64"`).
///
/// # Safety
/// `dst` must be writable for `dst_sz` bytes and contain a NUL-terminated string.
pub unsafe extern "win64" fn crt_strcat_s(dst: *mut u8, dst_sz: usize, src: *const u8) -> i32 {
    hle_ffi_guard(EINVAL, || {
        if dst.is_null() || dst_sz == 0 || dst_sz > isize::MAX as usize {
            return EINVAL;
        }
        if src.is_null() {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        // SAFETY: Bounded scan inside `dst_sz` using raw pointers (zero `&mut` aliasing).
        let dlen = unsafe { crt_strnlen(dst, dst_sz) };
        if dlen == dst_sz {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        // SAFETY: Caller supplies NUL-terminated `src`.
        let slen = unsafe { crt_strlen(src) };
        if slen >= dst_sz - dlen {
            // SAFETY: Validated non-null writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return ERANGE;
        }
        // SAFETY: `dlen + slen + 1 <= dst_sz` proven overflow-free above.
        unsafe { ptr::copy(src, dst.add(dlen), slen + 1) };
        0
    })
}

/// `ucrtbase!strncat` (`extern "win64"`).
///
/// # Safety
/// `dst` must be NUL-terminated with enough tail space; `src` readable up to NUL or `count`.
pub unsafe extern "win64" fn crt_strncat(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    if dst.is_null() || src.is_null() || count == 0 {
        return dst;
    }
    // SAFETY: Caller supplies NUL-terminated `dst`.
    let dlen = unsafe { crt_strlen(dst) };
    // SAFETY: Bounded scan of `src`.
    let slen = unsafe { crt_strnlen(src, count) };
    // SAFETY: Appending `slen` bytes + NUL at end of `dst`.
    unsafe {
        ptr::copy(src, dst.add(dlen), slen);
        dst.add(dlen + slen).write(0);
    }
    dst
}

/// `ucrtbase!strcspn` (`extern "win64"`).
///
/// # Safety
/// `s` and `reject` must be NUL-terminated byte strings.
pub unsafe extern "win64" fn crt_strcspn(s: *const u8, reject: *const u8) -> usize {
    if s.is_null() || reject.is_null() {
        return 0;
    }
    let mut table = [false; 256];
    let mut r = 0usize;
    loop {
        // SAFETY: Caller supplies NUL-terminated `reject`.
        let b = unsafe { *reject.add(r) };
        if b == 0 {
            break;
        }
        table[usize::from(b)] = true;
        r += 1;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Caller supplies NUL-terminated `s`.
        let b = unsafe { *s.add(i) };
        if b == 0 || table[usize::from(b)] {
            return i;
        }
        i += 1;
    }
}

/// `ucrtbase!strpbrk` (`extern "win64"`).
///
/// # Safety
/// `s` and `accept` must be NUL-terminated byte strings.
pub unsafe extern "win64" fn crt_strpbrk(s: *const u8, accept: *const u8) -> *const u8 {
    if s.is_null() || accept.is_null() {
        return ptr::null();
    }
    // SAFETY: Computes index of first matching byte or NUL.
    let idx = unsafe { crt_strcspn(s, accept) };
    // SAFETY: `idx` is within `s`'s NUL-terminated range.
    let ch = unsafe { *s.add(idx) };
    if ch == 0 {
        ptr::null()
    } else {
        // SAFETY: Points to matching byte inside `s`.
        unsafe { s.add(idx) }
    }
}

/// `ucrtbase!strtok_s` (`extern "win64"`).
///
/// # Safety
/// `s` (when non-null) and `delim` must be valid NUL-terminated strings; `ctx` must be aligned.
pub unsafe extern "win64" fn crt_strtok_s(
    s: *mut u8,
    delim: *const u8,
    ctx: *mut *mut u8,
) -> *mut u8 {
    hle_ffi_guard(ptr::null_mut(), || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(state) = (unsafe { checked_mut(ctx) }) else {
            return ptr::null_mut();
        };
        if delim.is_null() {
            return ptr::null_mut();
        }
        let mut cur = if !s.is_null() { s } else { *state };
        if cur.is_null() {
            return ptr::null_mut();
        }
        let mut is_delim = [false; 256];
        let mut d = 0usize;
        loop {
            // SAFETY: Caller supplies NUL-terminated `delim`.
            let b = unsafe { *delim.add(d) };
            if b == 0 {
                break;
            }
            is_delim[usize::from(b)] = true;
            d += 1;
        }
        loop {
            // SAFETY: Advancing through NUL-terminated token buffer.
            let b = unsafe { *cur };
            if b == 0 {
                *state = ptr::null_mut();
                return ptr::null_mut();
            }
            if !is_delim[usize::from(b)] {
                break;
            }
            // SAFETY: Advancing past leading delimiter.
            cur = unsafe { cur.add(1) };
        }
        let tok = cur;
        loop {
            // SAFETY: Scanning for end of token.
            let b = unsafe { *cur };
            if b == 0 {
                *state = cur;
                return tok;
            }
            if is_delim[usize::from(b)] {
                // SAFETY: Replacing delimiter with NUL terminator in mutable guest string.
                unsafe { cur.write(0) };
                // SAFETY: Saving pointer past the written NUL.
                *state = unsafe { cur.add(1) };
                return tok;
            }
            // SAFETY: Advancing within token.
            cur = unsafe { cur.add(1) };
        }
    })
}

/// `ucrtbase!strtok` (`extern "win64"`).
///
/// # Safety
/// `s` (when non-null) and `delim` must be valid NUL-terminated strings.
pub unsafe extern "win64" fn crt_strtok(s: *mut u8, delim: *const u8) -> *mut u8 {
    let mut state = STRTOK_STATE.get();
    // SAFETY: Passes valid local mutable state pointer to `crt_strtok_s`.
    let res = unsafe { crt_strtok_s(s, delim, &mut state) };
    STRTOK_STATE.set(state);
    res
}

/// `ucrtbase!strerror` (`extern "win64"`).
pub extern "win64" fn crt_strerror(errnum: i32) -> *const u8 {
    match errnum {
        0 => c"No error".as_ptr().cast::<u8>(),
        1 => c"Operation not permitted".as_ptr().cast::<u8>(),
        2 => c"No such file or directory".as_ptr().cast::<u8>(),
        9 => c"Bad file descriptor".as_ptr().cast::<u8>(),
        12 => c"Not enough space".as_ptr().cast::<u8>(),
        13 => c"Permission denied".as_ptr().cast::<u8>(),
        17 => c"File exists".as_ptr().cast::<u8>(),
        22 => c"Invalid argument".as_ptr().cast::<u8>(),
        34 => c"Result too large".as_ptr().cast::<u8>(),
        _ => c"Unknown error".as_ptr().cast::<u8>(),
    }
}

// ---- Wide Strings ----------------------------------------------------------

/// `ucrtbase!wcsnlen` (`extern "win64"`).
///
/// # Safety
/// `s` must be aligned and readable up to NUL or `max_len` units.
pub unsafe extern "win64" fn crt_wcsnlen(s: *const u16, max_len: usize) -> usize {
    if s.is_null() || !s.is_aligned() {
        return 0;
    }
    let mut n = 0usize;
    // SAFETY: Caller supplies readable UTF-16LE buffer up to NUL or `max_len`.
    while n < max_len && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

/// `ucrtbase!_wcsdup` (`extern "win64"`).
///
/// # Safety
/// `s` must be a valid aligned NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn crt_wcsdup(s: *const u16) -> *mut u16 {
    hle_ffi_guard(ptr::null_mut(), || {
        if s.is_null() || !s.is_aligned() {
            return ptr::null_mut();
        }
        // SAFETY: Caller supplies NUL-terminated UTF-16LE string.
        let len = unsafe { crt_wcslen(s) };
        let Some(bytes) = (len + 1).checked_mul(2) else {
            return ptr::null_mut();
        };
        let dst = crt_malloc(bytes).cast::<u16>();
        if dst.is_null() {
            return ptr::null_mut();
        }
        // SAFETY: `dst` was just allocated for `len + 1` UTF-16 units.
        unsafe { ptr::copy_nonoverlapping(s, dst, len + 1) };
        dst
    })
}

/// `ucrtbase!_wcsnicmp` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be aligned and readable up to NUL or `n` units.
pub unsafe extern "win64" fn crt_wcsnicmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    if a.is_null() || b.is_null() || !a.is_aligned() || !b.is_aligned() || n == 0 {
        return 0;
    }
    for i in 0..n {
        // SAFETY: Readable within NUL or `n`.
        let (x, y) = unsafe { (w_lower(*a.add(i)), w_lower(*b.add(i))) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
    }
    0
}

/// `ucrtbase!_wcsicoll` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be aligned NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wcsicoll(a: *const u16, b: *const u16) -> i32 {
    if a.is_null() || b.is_null() || !a.is_aligned() || !b.is_aligned() {
        return 0;
    }
    let mut i = 0usize;
    loop {
        // SAFETY: Caller supplies NUL-terminated UTF-16LE strings.
        let (x, y) = unsafe { (w_lower(*a.add(i)), w_lower(*b.add(i))) };
        if x != y || x == 0 {
            return i32::from(x) - i32::from(y);
        }
        i += 1;
    }
}

/// `ucrtbase!wcscoll` (`extern "win64"`).
///
/// # Safety
/// `a` and `b` must be aligned NUL-terminated UTF-16LE strings.
pub unsafe extern "win64" fn crt_wcscoll(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: C-locale collation equals `wcscmp`.
    unsafe { crate::win32_crt::crt_wcscmp(a, b) }
}

/// `ucrtbase!wcscpy_s` (`extern "win64"`).
///
/// # Safety
/// `dst` must be aligned writable for `dst_sz` UTF-16 units; `src` NUL-terminated.
pub unsafe extern "win64" fn crt_wcscpy_s(dst: *mut u16, dst_sz: usize, src: *const u16) -> i32 {
    hle_ffi_guard(EINVAL, || {
        if dst.is_null()
            || !dst.is_aligned()
            || dst_sz == 0
            || dst_sz.checked_mul(2).is_none_or(|b| b > isize::MAX as usize)
        {
            return EINVAL;
        }
        if src.is_null() || !src.is_aligned() {
            // SAFETY: Validated non-null aligned writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        // SAFETY: Caller supplies NUL-terminated `src`.
        let len = unsafe { crt_wcslen(src) };
        if len >= dst_sz {
            // SAFETY: Validated non-null aligned writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return ERANGE;
        }
        // SAFETY: Raw pointer copy avoids holding `&mut [u16]`; `len + 1 <= dst_sz`.
        unsafe { ptr::copy(src, dst, len + 1) };
        0
    })
}

/// `ucrtbase!wcscat_s` (`extern "win64"`).
///
/// # Safety
/// `dst` must be aligned writable for `dst_sz` UTF-16 units; `src` NUL-terminated.
pub unsafe extern "win64" fn crt_wcscat_s(dst: *mut u16, dst_sz: usize, src: *const u16) -> i32 {
    hle_ffi_guard(EINVAL, || {
        if dst.is_null()
            || !dst.is_aligned()
            || dst_sz == 0
            || dst_sz.checked_mul(2).is_none_or(|b| b > isize::MAX as usize)
        {
            return EINVAL;
        }
        if src.is_null() || !src.is_aligned() {
            // SAFETY: Validated non-null aligned writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        // SAFETY: Bounded scan inside `dst_sz` using raw pointers.
        let dlen = unsafe { crt_wcsnlen(dst, dst_sz) };
        if dlen == dst_sz {
            // SAFETY: Validated non-null aligned writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return EINVAL;
        }
        // SAFETY: Caller supplies NUL-terminated `src`.
        let slen = unsafe { crt_wcslen(src) };
        if slen >= dst_sz - dlen {
            // SAFETY: Validated non-null aligned writable `dst` of `dst_sz >= 1`.
            unsafe { dst.write(0) };
            return ERANGE;
        }
        // SAFETY: `dlen + slen + 1 <= dst_sz` proven overflow-free above.
        unsafe { ptr::copy(src, dst.add(dlen), slen + 1) };
        0
    })
}

/// `ucrtbase!wcsncpy` (`extern "win64"`).
///
/// # Safety
/// `dst` must be aligned writable for `count` units; `src` readable up to NUL or `count`.
pub unsafe extern "win64" fn crt_wcsncpy(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    if dst.is_null() || src.is_null() || !dst.is_aligned() || !src.is_aligned() || count == 0 {
        return dst;
    }
    let mut i = 0usize;
    while i < count {
        // SAFETY: Readable within `count`.
        let u = unsafe { *src.add(i) };
        // SAFETY: Writable within `count`.
        unsafe { dst.add(i).write(u) };
        i += 1;
        if u == 0 {
            break;
        }
    }
    while i < count {
        // SAFETY: Zero-padding tail up to `count`.
        unsafe { dst.add(i).write(0) };
        i += 1;
    }
    dst
}

/// `ucrtbase!wcstok_s` (`extern "win64"`).
///
/// # Safety
/// `s` (when non-null) and `delim` must be aligned NUL-terminated UTF-16LE strings; `ctx` aligned.
pub unsafe extern "win64" fn crt_wcstok_s(
    s: *mut u16,
    delim: *const u16,
    ctx: *mut *mut u16,
) -> *mut u16 {
    hle_ffi_guard(ptr::null_mut(), || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(state) = (unsafe { checked_mut(ctx) }) else {
            return ptr::null_mut();
        };
        if delim.is_null() || !delim.is_aligned() {
            return ptr::null_mut();
        }
        let mut cur = if !s.is_null() { s } else { *state };
        if cur.is_null() || !cur.is_aligned() {
            return ptr::null_mut();
        }
        let mut delims = Vec::new();
        let mut d = 0usize;
        loop {
            // SAFETY: Caller supplies NUL-terminated `delim`.
            let u = unsafe { *delim.add(d) };
            if u == 0 {
                break;
            }
            delims.push(u);
            d += 1;
        }
        loop {
            // SAFETY: Scanning NUL-terminated wide string.
            let u = unsafe { *cur };
            if u == 0 {
                *state = ptr::null_mut();
                return ptr::null_mut();
            }
            if !delims.contains(&u) {
                break;
            }
            // SAFETY: Advancing past leading delimiter.
            cur = unsafe { cur.add(1) };
        }
        let tok = cur;
        loop {
            // SAFETY: Scanning for end of wide token.
            let u = unsafe { *cur };
            if u == 0 {
                *state = cur;
                return tok;
            }
            if delims.contains(&u) {
                // SAFETY: Writing NUL terminator in-place.
                unsafe { cur.write(0) };
                // SAFETY: Advancing state past terminator.
                *state = unsafe { cur.add(1) };
                return tok;
            }
            // SAFETY: Advancing within token.
            cur = unsafe { cur.add(1) };
        }
    })
}

/// `ucrtbase!wcstombs` (`extern "win64"`).
///
/// # Safety
/// `src` must be aligned NUL-terminated UTF-16LE; `dst`, if non-null, writable for `max_bytes`.
pub unsafe extern "win64" fn crt_wcstombs(dst: *mut u8, src: *const u16, max_bytes: usize) -> usize {
    hle_ffi_guard(usize::MAX, || {
        if src.is_null() || !src.is_aligned() {
            return usize::MAX;
        }
        // SAFETY: Caller supplies NUL-terminated UTF-16LE string.
        let len = unsafe { crt_wcslen(src) };
        // SAFETY: Readable for `len` units.
        let units = unsafe { std::slice::from_raw_parts(src, len) };
        let utf8 = String::from_utf16_lossy(units);
        let bytes = utf8.as_bytes();
        if dst.is_null() {
            return bytes.len();
        }
        let copy_len = bytes.len().min(max_bytes);
        // SAFETY: Validated non-null and bounded.
        let Some(out) = (unsafe { checked_slice_mut(dst, max_bytes) }) else {
            return usize::MAX;
        };
        out[..copy_len].copy_from_slice(&bytes[..copy_len]);
        if copy_len < max_bytes {
            out[copy_len] = 0;
        }
        copy_len
    })
}

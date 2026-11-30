//! Native Linux x86-64 **`extern "win64"`** UCRT locale and C-ctype table shims
//! (`_Getdays`, `_Getmonths`, `_Gettnames`, `_W_Getdays`, `_W_Getmonths`, `_W_Gettnames`,
//! `___lc_codepage_func`, `___lc_collate_cp_func`, `___lc_locale_name_func`,
//! `___mb_cur_max_func`, `__pctype_func`, `_configthreadlocale`, `_lock_locales`,
//! `_unlock_locales`, `localeconv`, `setlocale`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::abi::hle_ffi_guard;
use crate::win32_crt::{crt_calloc, crt_malloc};

// MSVC `<ctype.h>` bitmasks
const C_UPPER: u16 = 0x0001;
const C_LOWER: u16 = 0x0002;
const C_DIGIT: u16 = 0x0004;
const C_SPACE: u16 = 0x0008;
const C_PUNCT: u16 = 0x0010;
const C_CONTROL: u16 = 0x0020;
const C_BLANK: u16 = 0x0040;
const C_HEX: u16 = 0x0080;
const C_ALPHA: u16 = 0x0100;

const fn build_pctype_table() -> [u16; 256] {
    let mut tbl = [0u16; 256];
    let mut i = 0usize;
    while i < 128 {
        let b = i as u8;
        let mut flags = 0u16;
        if b < 0x20 || b == 0x7F {
            flags |= C_CONTROL;
        }
        if b == b' ' || b == b'\t' {
            flags |= C_BLANK | C_SPACE;
        } else if b == b'\n' || b == b'\r' || b == 0x0B || b == 0x0C {
            flags |= C_SPACE;
        }
        if b >= b'A' && b <= b'Z' {
            flags |= C_UPPER | C_ALPHA;
            if b <= b'F' {
                flags |= C_HEX;
            }
        } else if b >= b'a' && b <= b'z' {
            flags |= C_LOWER | C_ALPHA;
            if b <= b'f' {
                flags |= C_HEX;
            }
        } else if b >= b'0' && b <= b'9' {
            flags |= C_DIGIT | C_HEX;
        } else if b > 0x20 && b < 0x7F {
            flags |= C_PUNCT;
        }
        tbl[i] = flags;
        i += 1;
    }
    tbl
}

static PCTYPE_TABLE: [u16; 256] = build_pctype_table();
static THREAD_LOCALE_MODE: AtomicI32 = AtomicI32::new(2); // _DISABLE_PER_THREAD_LOCALE

/// Windows x64 `struct lconv` (152 bytes on MSVC UCRT).
#[repr(C)]
pub struct CrtLconv {
    pub decimal_point: *const u8,
    pub thousands_sep: *const u8,
    pub grouping: *const u8,
    pub int_curr_symbol: *const u8,
    pub currency_symbol: *const u8,
    pub mon_decimal_point: *const u8,
    pub mon_thousands_sep: *const u8,
    pub mon_grouping: *const u8,
    pub positive_sign: *const u8,
    pub negative_sign: *const u8,
    pub int_frac_digits: i8,
    pub frac_digits: i8,
    pub p_cs_precedes: i8,
    pub p_sep_by_space: i8,
    pub n_cs_precedes: i8,
    pub n_sep_by_space: i8,
    pub p_sign_posn: i8,
    pub n_sign_posn: i8,
    pub w_decimal_point: *const u16,
    pub w_thousands_sep: *const u16,
    pub w_int_curr_symbol: *const u16,
    pub w_currency_symbol: *const u16,
    pub w_mon_decimal_point: *const u16,
    pub w_mon_thousands_sep: *const u16,
    pub w_positive_sign: *const u16,
    pub w_negative_sign: *const u16,
}

// SAFETY: `CrtLconv` holds only immutable pointers to static string literals.
unsafe impl Sync for CrtLconv {}

static W_DOT: [u16; 2] = [b'.' as u16, 0];
static W_EMPTY: [u16; 1] = [0];

static C_LCONV: CrtLconv = CrtLconv {
    decimal_point: c".".as_ptr().cast::<u8>(),
    thousands_sep: c"".as_ptr().cast::<u8>(),
    grouping: c"".as_ptr().cast::<u8>(),
    int_curr_symbol: c"".as_ptr().cast::<u8>(),
    currency_symbol: c"".as_ptr().cast::<u8>(),
    mon_decimal_point: c"".as_ptr().cast::<u8>(),
    mon_thousands_sep: c"".as_ptr().cast::<u8>(),
    mon_grouping: c"".as_ptr().cast::<u8>(),
    positive_sign: c"".as_ptr().cast::<u8>(),
    negative_sign: c"".as_ptr().cast::<u8>(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    w_decimal_point: W_DOT.as_ptr(),
    w_thousands_sep: W_EMPTY.as_ptr(),
    w_int_curr_symbol: W_EMPTY.as_ptr(),
    w_currency_symbol: W_EMPTY.as_ptr(),
    w_mon_decimal_point: W_EMPTY.as_ptr(),
    w_mon_thousands_sep: W_EMPTY.as_ptr(),
    w_positive_sign: W_EMPTY.as_ptr(),
    w_negative_sign: W_EMPTY.as_ptr(),
};

static mut LC_LOCALE_NAMES: [*const u16; 6] = [ptr::null(); 6];

fn alloc_crt_bytes(s: &str) -> *mut u8 {
    let bytes = s.as_bytes();
    let ptr = crt_malloc(bytes.len() + 1).cast::<u8>();
    if ptr.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `ptr` was just allocated for `bytes.len() + 1` bytes on the process heap.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        ptr.add(bytes.len()).write(0);
    }
    ptr
}

fn alloc_crt_wide(s: &str) -> *mut u16 {
    let units: Vec<u16> = s.encode_utf16().collect();
    let ptr = crt_malloc((units.len() + 1) * 2).cast::<u16>();
    if ptr.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `ptr` was just allocated for `(units.len() + 1) * 2` bytes on the process heap.
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len());
        ptr.add(units.len()).write(0);
    }
    ptr
}

const DAYS_STR: &str =
    ":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday";
const MONTHS_STR: &str = ":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December";

/// `ucrtbase!_Getdays` (`extern "win64"`): heap-allocated day name table (caller frees via `free`).
pub extern "win64" fn crt_getdays() -> *mut u8 {
    hle_ffi_guard(ptr::null_mut(), || alloc_crt_bytes(DAYS_STR))
}

/// `ucrtbase!_Getmonths` (`extern "win64"`): heap-allocated month name table.
pub extern "win64" fn crt_getmonths() -> *mut u8 {
    hle_ffi_guard(ptr::null_mut(), || alloc_crt_bytes(MONTHS_STR))
}

/// `ucrtbase!_Gettnames` (`extern "win64"`): zero-initialized opaque time locale snapshot.
pub extern "win64" fn crt_gettnames() -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || crt_calloc(1, 64))
}

/// `ucrtbase!_W_Getdays` (`extern "win64"`).
pub extern "win64" fn crt_w_getdays() -> *mut u16 {
    hle_ffi_guard(ptr::null_mut(), || alloc_crt_wide(DAYS_STR))
}

/// `ucrtbase!_W_Getmonths` (`extern "win64"`).
pub extern "win64" fn crt_w_getmonths() -> *mut u16 {
    hle_ffi_guard(ptr::null_mut(), || alloc_crt_wide(MONTHS_STR))
}

/// `ucrtbase!_W_Gettnames` (`extern "win64"`): zero-initialized opaque time locale snapshot.
pub extern "win64" fn crt_w_gettnames() -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || crt_calloc(1, 64))
}

/// `ucrtbase!___lc_codepage_func` (`extern "win64"`): returns `65001` (UTF-8) / `0` (C locale).
pub extern "win64" fn crt_lc_codepage_func() -> u32 {
    0
}

/// `ucrtbase!___lc_collate_cp_func` (`extern "win64"`).
pub extern "win64" fn crt_lc_collate_cp_func() -> u32 {
    0
}

/// `ucrtbase!___lc_locale_name_func` (`extern "win64"`): returns array of 6 locale name pointers.
pub extern "win64" fn crt_lc_locale_name_func() -> *mut *const u16 {
    ptr::addr_of_mut!(LC_LOCALE_NAMES).cast::<*const u16>()
}

/// `ucrtbase!___mb_cur_max_func` (`extern "win64"`): returns `1` for C locale.
pub extern "win64" fn crt_mb_cur_max_func() -> i32 {
    1
}

/// `ucrtbase!__pctype_func` (`extern "win64"`): returns pointer to 256-entry MSVC ctype table.
pub extern "win64" fn crt_pctype_func() -> *const u16 {
    PCTYPE_TABLE.as_ptr()
}

/// `ucrtbase!_configthreadlocale` (`extern "win64"`).
pub extern "win64" fn crt_configthreadlocale(flag: i32) -> i32 {
    if flag == 0 {
        return THREAD_LOCALE_MODE.load(Ordering::Relaxed);
    }
    if flag == 1 || flag == 2 {
        return THREAD_LOCALE_MODE.swap(flag, Ordering::Relaxed);
    }
    -1
}

/// `ucrtbase!_lock_locales` (`extern "win64"`).
pub extern "win64" fn crt_lock_locales() {}

/// `ucrtbase!_unlock_locales` (`extern "win64"`).
pub extern "win64" fn crt_unlock_locales() {}

/// `ucrtbase!localeconv` (`extern "win64"`).
pub extern "win64" fn crt_localeconv() -> *const CrtLconv {
    ptr::addr_of!(C_LCONV)
}

/// `ucrtbase!setlocale` (`extern "win64"`): supports `"C"`, `""`, and `"POSIX"` cleanly.
///
/// # Safety
/// `locale`, if non-null, must point to a valid NUL-terminated C string.
pub unsafe extern "win64" fn crt_setlocale(_category: i32, locale: *const u8) -> *const u8 {
    hle_ffi_guard(ptr::null(), || {
        if locale.is_null() {
            return c"C".as_ptr().cast::<u8>();
        }
        // SAFETY: Bounded C string read validates guest pointer before acknowledging C locale.
        let Some(_s) = (unsafe { crate::abi::read_ascii_z(locale, 128) }) else {
            return ptr::null();
        };
        c"C".as_ptr().cast::<u8>()
    })
}

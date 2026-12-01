//! Shared Win64 ABI types, constants, panic-catching FFI guard, and checked pointer helpers.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};

use thiserror::Error;
use vk_os_pal::PageProt;

/// Host-side error type returned by `vk-linux-hle` setup and adapter APIs.
#[derive(Debug, Error)]
pub enum HleError {
    /// Underlying OS PAL failure.
    #[error("OS PAL error: {0}")]
    Pal(#[from] vk_os_pal::PalError),
    /// Unified memory / shadow section error.
    #[error("memory error: {0}")]
    Memory(#[from] vk_memory::MemoryError),
    /// Host I/O failure (e.g. canonicalizing VFS root directory).
    #[error("host I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid configuration or argument supplied by the host caller.
    #[error("invalid HLE argument: {0}")]
    InvalidArgument(&'static str),
}

/// Win32 boolean `TRUE`.
pub const TRUE: i32 = 1;
/// Win32 boolean `FALSE`.
pub const FALSE: i32 = 0;

/// Win32 `INVALID_HANDLE_VALUE` (`(HANDLE)-1`).
pub const INVALID_HANDLE_VALUE: usize = usize::MAX;
/// Win32 `INFINITE` wait timeout (`0xFFFF_FFFF`).
pub const INFINITE: u32 = 0xFFFF_FFFF;

/// Win32 `WAIT_OBJECT_0`.
pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
/// Win32 `WAIT_ABANDONED_0`.
pub const WAIT_ABANDONED_0: u32 = 0x0000_0080;
/// Win32 `WAIT_TIMEOUT`.
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
/// Win32 `WAIT_FAILED`.
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;

/// Win32 `TLS_OUT_OF_INDEXES`.
pub const TLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;

/// Win32 / Xbox memory allocation / free flags.
pub const MEM_COALESCE_PLACEHOLDERS: u32 = 0x0000_0001;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
pub const MEM_COMMIT: u32 = 0x0000_1000;
pub const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_DECOMMIT: u32 = 0x0000_4000;
pub const MEM_RELEASE: u32 = 0x0000_8000;
pub const MEM_FREE: u32 = 0x0001_0000;
/// Win32 `MEM_PRIVATE` memory type.
pub const MEM_PRIVATE: u32 = 0x0002_0000;
/// Win32 `MEM_TOP_DOWN` allocation hint.
pub const MEM_TOP_DOWN: u32 = 0x0010_0000;
/// Win32 / Xbox `MEM_REPLACE_PLACEHOLDER` (`0x0000_4000`).
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
/// Win32 / Xbox `MEM_RESERVE_PLACEHOLDER` (`0x0004_0000`).
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
/// Win32 / Xbox `MEM_PHYSICAL` (`0x0040_0000`; combined with `MEM_LARGE_PAGES` selects 64 KiB Xbox mode).
pub const MEM_PHYSICAL: u32 = 0x0040_0000;
/// Win32 `MEM_IMAGE` memory type.
pub const MEM_IMAGE: u32 = 0x0100_0000;
/// Xbox `MEM_GRAPHICS` unified GPU-visible memory hint (`0x1000_0000`).
pub const MEM_GRAPHICS: u32 = 0x1000_0000;
/// Win32 / Xbox `MEM_LARGE_PAGES` (`0x2000_0000`).
pub const MEM_LARGE_PAGES: u32 = 0x2000_0000;
/// Xbox `MEM_4MB_PAGES` (`0x8000_0000`).
pub const MEM_4MB_PAGES: u32 = 0x8000_0000;

/// Xbox `PAGE_GRAPHICS_*` protection modifier bitmask (`0x0000_0800..=0x0004_0000`).
pub const PAGE_GRAPHICS_MASK: u32 = 0x0007_F800;

/// Win32 thread creation flag: start suspended (`CREATE_SUSPENDED`).
pub const CREATE_SUSPENDED: u32 = 0x0000_0004;
/// Win32 `STILL_ACTIVE` thread exit code (`259`).
pub const STILL_ACTIVE: u32 = 259;
/// Win32 maximum thread suspend count (`MAXIMUM_SUSPEND_COUNT = 127`).
pub const MAXIMUM_SUSPEND_COUNT: u32 = 127;
/// Win32 `ERROR_SIGNAL_REFUSED` (`156`, returned when suspend count would exceed 127).
pub const ERROR_SIGNAL_REFUSED: u32 = 156;
/// Win32 `GetCurrentProcess()` pseudo-handle (`(HANDLE)-1`).
pub const CURRENT_PROCESS_PSEUDO_HANDLE: usize = usize::MAX;
/// Win32 `GetCurrentThread()` pseudo-handle (`(HANDLE)-2`).
pub const CURRENT_THREAD_PSEUDO_HANDLE: usize = usize::MAX - 1;

/// NTSTATUS success (`0x0000_0000`).
pub const STATUS_SUCCESS: i32 = 0;
/// NTSTATUS invalid information class (`0xC000_0003`).
pub const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003u32 as i32;
/// NTSTATUS buffer too small (`0xC000_0004`).
pub const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
/// NTSTATUS invalid handle (`0xC000_0008`).
pub const STATUS_INVALID_HANDLE: i32 = 0xC000_0008u32 as i32;
/// NTSTATUS invalid parameter (`0xC000_000D`).
pub const STATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
/// Win32/COM `E_HANDLE` (`0x8007_0006`).
pub const E_HANDLE: i32 = 0x8007_0006u32 as i32;

/// Xbox console device type reported by `XSystemGetDeviceType` / `XSystemGetAnalyticsInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ConsoleDeviceType {
    /// Xbox Series S (`XboxScarlettLockhart = 6`).
    XboxSeriesS = 6,
    /// Xbox Series X (`XboxScarlettAnaconda = 7`).
    XboxSeriesX = 7,
}

impl ConsoleDeviceType {
    /// Converts a raw `XSystemDeviceType` discriminant back to [`ConsoleDeviceType`].
    #[inline]
    pub const fn from_u32(v: u32) -> Self {
        match v {
            6 => Self::XboxSeriesS,
            _ => Self::XboxSeriesX,
        }
    }

    /// Returns the analytics form factor string for this console model.
    #[inline]
    pub const fn form_name(self) -> &'static str {
        match self {
            Self::XboxSeriesS => "Xbox Series S",
            Self::XboxSeriesX => "Xbox Series X",
        }
    }

    /// Returns the nominal physical RAM size in bytes (16 GiB Series X / 10 GiB Series S).
    #[inline]
    pub const fn total_phys_bytes(self) -> u64 {
        match self {
            Self::XboxSeriesS => 10u64 * 1024 * 1024 * 1024,
            Self::XboxSeriesX => 16u64 * 1024 * 1024 * 1024,
        }
    }
}

/// Win32 page protection constants.
pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_WRITECOPY: u32 = 0x08;
pub const PAGE_EXECUTE: u32 = 0x10;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub const PAGE_GUARD: u32 = 0x100;
pub const PAGE_NOCACHE: u32 = 0x200;
pub const PAGE_WRITECOMBINE: u32 = 0x400;

/// Win32 file access and creation disposition flags.
pub const GENERIC_READ: u32 = 0x8000_0000;
pub const GENERIC_WRITE: u32 = 0x4000_0000;
pub const GENERIC_ALL: u32 = 0x1000_0000;
pub const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
pub const SYNCHRONIZE: u32 = 0x0010_0000;
pub const READ_CONTROL: u32 = 0x0002_0000;
pub const DELETE: u32 = 0x0001_0000;
pub const FILE_READ_DATA: u32 = 0x0000_0001;
pub const FILE_WRITE_DATA: u32 = 0x0000_0002;
pub const FILE_APPEND_DATA: u32 = 0x0000_0004;
pub const FILE_READ_EA: u32 = 0x0000_0008;
pub const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;

/// Strictly allow-listed read/query/synchronize access bits permitted by the read-only VFS jail.
pub const READ_ONLY_ACCESS_MASK: u32 =
    GENERIC_READ | FILE_READ_DATA | FILE_READ_EA | FILE_READ_ATTRIBUTES | READ_CONTROL | SYNCHRONIZE;

pub const CREATE_NEW: u32 = 1;
pub const CREATE_ALWAYS: u32 = 2;
pub const OPEN_EXISTING: u32 = 3;
pub const OPEN_ALWAYS: u32 = 4;
pub const TRUNCATE_EXISTING: u32 = 5;

/// Win32 error codes (`GetLastError` / `SetLastError`).
pub const ERROR_SUCCESS: u32 = 0;
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
pub const ERROR_PATH_NOT_FOUND: u32 = 3;
pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
pub const ERROR_INVALID_DATA: u32 = 13;
pub const ERROR_NO_MORE_FILES: u32 = 18;
pub const ERROR_NOT_SUPPORTED: u32 = 50;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_MOD_NOT_FOUND: u32 = 126;
pub const ERROR_PROC_NOT_FOUND: u32 = 127;
pub const ERROR_ALREADY_EXISTS: u32 = 183;
pub const ERROR_INVALID_ADDRESS: u32 = 487;
pub const ERROR_TIMEOUT: u32 = 1460;

/// Win32 standard console/stream pseudo-handles.
pub const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
pub const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
pub const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
/// Win32 `INVALID_FILE_ATTRIBUTES` (`0xFFFF_FFFF`).
pub const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
/// Win32 `FILE_ATTRIBUTE_DIRECTORY`.
pub const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
/// Win32 `FILE_ATTRIBUTE_NORMAL`.
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;

/// Windows x86-64 `MEMORY_BASIC_INFORMATION` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBasicInformation {
    pub base_address: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub _pad0: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub mem_type: u32,
    pub _pad1: u32,
}

const _: () = {
    assert!(size_of::<MemoryBasicInformation>() == 48);
    assert!(offset_of!(MemoryBasicInformation, base_address) == 0x00);
    assert!(offset_of!(MemoryBasicInformation, allocation_base) == 0x08);
    assert!(offset_of!(MemoryBasicInformation, allocation_protect) == 0x10);
    assert!(offset_of!(MemoryBasicInformation, region_size) == 0x18);
    assert!(offset_of!(MemoryBasicInformation, state) == 0x20);
    assert!(offset_of!(MemoryBasicInformation, protect) == 0x24);
    assert!(offset_of!(MemoryBasicInformation, mem_type) == 0x28);
};

/// Windows x86-64 `SYSTEM_INFO` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemInfo {
    pub processor_architecture: u16,
    pub reserved: u16,
    pub page_size: u32,
    pub minimum_application_address: usize,
    pub maximum_application_address: usize,
    pub active_processor_mask: usize,
    pub number_of_processors: u32,
    pub processor_type: u32,
    pub allocation_granularity: u32,
    pub processor_level: u16,
    pub processor_revision: u16,
}

const _: () = {
    assert!(size_of::<SystemInfo>() == 48);
    assert!(offset_of!(SystemInfo, processor_architecture) == 0x00);
    assert!(offset_of!(SystemInfo, page_size) == 0x04);
    assert!(offset_of!(SystemInfo, minimum_application_address) == 0x08);
    assert!(offset_of!(SystemInfo, maximum_application_address) == 0x10);
    assert!(offset_of!(SystemInfo, active_processor_mask) == 0x18);
    assert!(offset_of!(SystemInfo, number_of_processors) == 0x20);
    assert!(offset_of!(SystemInfo, processor_type) == 0x24);
    assert!(offset_of!(SystemInfo, allocation_granularity) == 0x28);
    assert!(offset_of!(SystemInfo, processor_level) == 0x2C);
    assert!(offset_of!(SystemInfo, processor_revision) == 0x2E);
};

/// Windows x86-64 `MEMORYSTATUSEX` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStatusEx {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub ull_total_phys: u64,
    pub ull_avail_phys: u64,
    pub ull_total_page_file: u64,
    pub ull_avail_page_file: u64,
    pub ull_total_virtual: u64,
    pub ull_avail_virtual: u64,
    pub ull_avail_extended_virtual: u64,
}

const _: () = {
    assert!(size_of::<MemoryStatusEx>() == 64);
    assert!(offset_of!(MemoryStatusEx, dw_length) == 0x00);
    assert!(offset_of!(MemoryStatusEx, dw_memory_load) == 0x04);
    assert!(offset_of!(MemoryStatusEx, ull_total_phys) == 0x08);
    assert!(offset_of!(MemoryStatusEx, ull_avail_phys) == 0x10);
    assert!(offset_of!(MemoryStatusEx, ull_total_page_file) == 0x18);
    assert!(offset_of!(MemoryStatusEx, ull_avail_page_file) == 0x20);
    assert!(offset_of!(MemoryStatusEx, ull_total_virtual) == 0x28);
    assert!(offset_of!(MemoryStatusEx, ull_avail_virtual) == 0x30);
    assert!(offset_of!(MemoryStatusEx, ull_avail_extended_virtual) == 0x38);
};

/// Catches any Rust panic so an unwind can NEVER cross an `extern "win64"` FFI boundary.
#[inline]
pub fn hle_ffi_guard<R>(default: R, f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(_) => {
            tracing::error!("vk-linux-hle caught panic at extern \"win64\" boundary");
            default
        }
    }
}

/// Converts a Win32/Xbox `PAGE_*` protection constant into [`vk_os_pal::PageProt`].
///
/// Accepts `PAGE_NOCACHE` (`0x200`), `PAGE_WRITECOMBINE` (`0x400`), and Xbox `PAGE_GRAPHICS_*`
/// (`PAGE_GRAPHICS_MASK`) modifiers, rejects mutually exclusive cache bits, `PAGE_GUARD`, and
/// unknown upper bits, and enforces strict **W^X** (`PAGE_EXECUTE_READWRITE` /
/// `PAGE_EXECUTE_WRITECOPY` are rejected unless `allow_rwx` is explicitly `true`).
#[inline]
pub const fn win32_prot_to_pal_checked(protect: u32, allow_rwx: bool) -> Option<PageProt> {
    let cpu_protect = protect & !PAGE_GRAPHICS_MASK;
    let cache_mods = cpu_protect & (PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if cache_mods == (PAGE_NOCACHE | PAGE_WRITECOMBINE) {
        return None;
    }
    let base = cpu_protect & !(PAGE_NOCACHE | PAGE_WRITECOMBINE);
    if base == PAGE_NOACCESS && cache_mods != 0 {
        return None;
    }
    match base {
        PAGE_NOACCESS => Some(PageProt::NoAccess),
        PAGE_READONLY => Some(PageProt::ReadOnly),
        PAGE_READWRITE | PAGE_WRITECOPY => Some(PageProt::ReadWrite),
        PAGE_EXECUTE | PAGE_EXECUTE_READ => Some(PageProt::ExecuteRead),
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY if allow_rwx => {
            Some(PageProt::ExecuteReadWrite)
        }
        _ => None,
    }
}

/// Converts an exact Win32 `PAGE_*` constant into [`vk_os_pal::PageProt`] with strict **W^X**
/// enabled (`RWX` rejected).
#[inline]
pub const fn win32_prot_to_pal(protect: u32) -> Option<PageProt> {
    win32_prot_to_pal_checked(protect, false)
}

/// Converts [`vk_os_pal::PageProt`] into a Win32 `PAGE_*` constant.
#[inline]
pub const fn pal_prot_to_win32(prot: PageProt) -> u32 {
    match prot {
        PageProt::NoAccess => PAGE_NOACCESS,
        PageProt::ReadOnly => PAGE_READONLY,
        PageProt::ReadWrite => PAGE_READWRITE,
        PageProt::ExecuteRead => PAGE_EXECUTE_READ,
        PageProt::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
    }
}

/// Validates a non-null, aligned `*const T` before dereferencing.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to a readable initialized `T` for `'a`.
#[inline]
pub unsafe fn checked_ref<'a, T>(ptr: *const T) -> Option<&'a T> {
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: Verified non-null and aligned; caller guarantees initialized readable pointee.
    Some(unsafe { &*ptr })
}

/// Validates a non-null, aligned `*mut T` before dereferencing.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to an exclusively accessible initialized `T`.
#[inline]
pub unsafe fn checked_mut<'a, T>(ptr: *mut T) -> Option<&'a mut T> {
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: Verified non-null and aligned; caller guarantees exclusive initialized pointee.
    Some(unsafe { &mut *ptr })
}

/// Validates a non-null, aligned `*mut T` before writing `val`.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to writable storage for `T`.
#[inline]
pub unsafe fn checked_write<T>(ptr: *mut T, val: T) -> bool {
    if ptr.is_null() || !ptr.is_aligned() {
        return false;
    }
    // SAFETY: Verified non-null and aligned; caller guarantees writable destination.
    unsafe { ptr.write(val) };
    true
}

/// Validates a pointer + count before constructing a shared slice.
///
/// # Safety
/// When `count > 0` and non-null/aligned, `ptr` must point to `count` contiguous readable `T`s.
#[inline]
pub unsafe fn checked_slice<'a, T>(ptr: *const T, count: usize) -> Option<&'a [T]> {
    if count == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    let bytes = count.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    // SAFETY: Non-null, aligned, bounded by `isize::MAX`; caller guarantees readable elements.
    Some(unsafe { std::slice::from_raw_parts(ptr, count) })
}

/// Validates a pointer + count before constructing a mutable slice.
///
/// # Safety
/// When `count > 0` and non-null/aligned, `ptr` must point to `count` contiguous writable `T`s.
#[inline]
pub unsafe fn checked_slice_mut<'a, T>(ptr: *mut T, count: usize) -> Option<&'a mut [T]> {
    if count == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    let bytes = count.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    // SAFETY: Non-null, aligned, bounded by `isize::MAX`; caller guarantees exclusive writable elements.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, count) })
}

/// Reads a bounded NUL-terminated UTF-16LE string from guest memory (unaligned-safe).
///
/// # Safety
/// When non-null, `ptr` must point to readable UTF-16 code units up to the NUL terminator
/// (or `max_units`).
pub unsafe fn read_utf16_z(ptr: *const u16, max_units: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller guarantees readable NUL-terminated UTF-16LE sequence; `read_unaligned`
        // prevents UB and silent drops on unaligned guest pointers.
        let ch = unsafe { std::ptr::read_unaligned(ptr.add(i)) };
        if ch == 0 {
            return String::from_utf16(&units).ok();
        }
        units.push(ch);
    }
    None
}

/// Reads a bounded NUL-terminated ASCII/UTF-8 string from guest memory.
///
/// # Safety
/// When non-null, `ptr` must point to readable bytes up to the NUL terminator (or `max_bytes`).
pub unsafe fn read_ascii_z(ptr: *const u8, max_bytes: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        // SAFETY: Caller guarantees readable NUL-terminated byte sequence.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            return String::from_utf8(bytes).ok();
        }
        bytes.push(b);
    }
    None
}

/// Helper converting an opaque `*const c_void` pointer to `usize`.
#[inline]
pub fn ptr_to_addr(ptr: *const c_void) -> usize {
    ptr as usize
}

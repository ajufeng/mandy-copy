//! Clean-room offline `rpcrt4.dll` UUID exports (`extern "win64"`):
//! `UuidCreate`, `UuidCreateSequential`, `UuidFromStringA`, `UuidFromStringW`,
//! `UuidToStringA`, `UuidToStringW`, `RpcStringFreeA`, `RpcStringFreeW`.
//!
//! Generates RFC 4122 version-4 UUIDs locally without touching hardware MAC addresses or
//! any network service.

#![allow(non_snake_case)]

use std::ptr;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_d3d12x::Guid;

use crate::abi::{checked_write, hle_ffi_guard, read_ascii_z, read_utf16_z};

/// Win32 RPC status codes.
pub const RPC_S_OK: i32 = 0;
pub const RPC_S_INVALID_STRING_UUID: i32 = 1705;
pub const RPC_S_INVALID_ARG: i32 = 87;

static FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Owns heap-allocated RPC strings via raw pointers (`Box::into_raw`) so handing the
/// pointer to Win64 callers and storing ownership in `RPC_STRINGS` never invalidates the
/// pointer under `Box<T>` `noalias` / Stacked-Borrows rules on map move or rehash.
enum OwnedRpcString {
    Ascii(*mut [u8]),
    Wide(*mut [u16]),
}

// SAFETY: Owned heap allocations are never aliased by Rust code while stored in `RPC_STRINGS`,
// and are reclaimed exclusively under the `RPC_STRINGS` mutex on `RpcStringFree*`.
unsafe impl Send for OwnedRpcString {}

impl Drop for OwnedRpcString {
    fn drop(&mut self) {
        match *self {
            // SAFETY: Allocated via `Box::into_raw` in `UuidToStringA` and reclaimed once here.
            Self::Ascii(raw) => drop(unsafe { Box::from_raw(raw) }),
            // SAFETY: Allocated via `Box::into_raw` in `UuidToStringW` and reclaimed once here.
            Self::Wide(raw) => drop(unsafe { Box::from_raw(raw) }),
        }
    }
}

static RPC_STRINGS: LazyLock<Mutex<FxHashMap<usize, OwnedRpcString>>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

fn fill_random_bytes(out: &mut [u8; 16]) {
    #[cfg(target_os = "linux")]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom")
            && f.read_exact(out).is_ok()
        {
            return;
        }
    }
    let seq = FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mut s0 = (nanos as u64) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut s1 = ((nanos >> 64) as u64) ^ seq.rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    s0 = (s0 ^ (s0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    s1 = (s1 ^ (s1 >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    out[..8].copy_from_slice(&s0.to_le_bytes());
    out[8..].copy_from_slice(&s1.to_le_bytes());
}

fn generate_v4_guid() -> Guid {
    let mut b = [0u8; 16];
    fill_random_bytes(&mut b);
    // RFC 4122 version 4 & variant 10xx.
    b[7] = (b[7] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;
    Guid {
        data1: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        data2: u16::from_le_bytes([b[4], b[5]]),
        data3: u16::from_le_bytes([b[6], b[7]]),
        data4: [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
    }
}

fn format_uuid_lower(g: &Guid) -> String {
    format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

fn parse_uuid_str(s: &str) -> Option<Guid> {
    let trimmed = s.trim();
    let core = trimmed
        .strip_prefix('{')
        .and_then(|t| t.strip_suffix('}'))
        .unwrap_or(trimmed);
    let parts: Vec<&str> = core.split('-').collect();
    if parts.len() != 5
        || parts[0].len() != 8
        || parts[1].len() != 4
        || parts[2].len() != 4
        || parts[3].len() != 4
        || parts[4].len() != 12
        || !parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    let data1 = u32::from_str_radix(parts[0], 16).ok()?;
    let data2 = u16::from_str_radix(parts[1], 16).ok()?;
    let data3 = u16::from_str_radix(parts[2], 16).ok()?;
    let d4_hi = u16::from_str_radix(parts[3], 16).ok()?;
    let d4_lo = u64::from_str_radix(parts[4], 16).ok()?;
    let hi = d4_hi.to_be_bytes();
    let lo = d4_lo.to_be_bytes();
    Some(Guid {
        data1,
        data2,
        data3,
        data4: [hi[0], hi[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]],
    })
}

/// `rpcrt4!UuidCreate` (`extern "win64"`).
///
/// # Safety
/// `uuid` must be null or a valid 4-byte-aligned writable `*mut Guid`.
pub unsafe extern "win64" fn UuidCreate(uuid: *mut Guid) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_ARG, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(uuid, generate_v4_guid()) } {
            RPC_S_OK
        } else {
            RPC_S_INVALID_ARG
        }
    })
}

/// `rpcrt4!UuidCreateSequential` (`extern "win64"`): offline v4 UUID (zero hardware MAC leak).
///
/// # Safety
/// `uuid` must be null or a valid 4-byte-aligned writable `*mut Guid`.
pub unsafe extern "win64" fn UuidCreateSequential(uuid: *mut Guid) -> i32 {
    // SAFETY: Same pointer contract as `UuidCreate`.
    unsafe { UuidCreate(uuid) }
}

/// `rpcrt4!UuidFromStringA` (`extern "win64"`).
///
/// # Safety
/// `string_uuid` may be null or a NUL-terminated ASCII string; `uuid` must be writable when non-null.
pub unsafe extern "win64" fn UuidFromStringA(string_uuid: *const u8, uuid: *mut Guid) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_STRING_UUID, || {
        if uuid.is_null() || !uuid.is_aligned() {
            return RPC_S_INVALID_ARG;
        }
        if string_uuid.is_null() {
            // SAFETY: Validated non-null and aligned above; Win32 maps null string to nil UUID.
            unsafe { uuid.write(Guid::new(0, 0, 0, [0; 8])) };
            return RPC_S_OK;
        }
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(s) = (unsafe { read_ascii_z(string_uuid, 64) }) else {
            return RPC_S_INVALID_STRING_UUID;
        };
        let Some(parsed) = parse_uuid_str(&s) else {
            return RPC_S_INVALID_STRING_UUID;
        };
        // SAFETY: Validated non-null and aligned above.
        unsafe { uuid.write(parsed) };
        RPC_S_OK
    })
}

/// `rpcrt4!UuidFromStringW` (`extern "win64"`).
///
/// # Safety
/// `string_uuid` may be null or a NUL-terminated UTF-16LE string; `uuid` must be writable when non-null.
pub unsafe extern "win64" fn UuidFromStringW(string_uuid: *const u16, uuid: *mut Guid) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_STRING_UUID, || {
        if uuid.is_null() || !uuid.is_aligned() {
            return RPC_S_INVALID_ARG;
        }
        if string_uuid.is_null() {
            // SAFETY: Validated non-null and aligned above.
            unsafe { uuid.write(Guid::new(0, 0, 0, [0; 8])) };
            return RPC_S_OK;
        }
        // SAFETY: Bounded NUL-terminated UTF-16LE read.
        let Some(s) = (unsafe { read_utf16_z(string_uuid, 64) }) else {
            return RPC_S_INVALID_STRING_UUID;
        };
        let Some(parsed) = parse_uuid_str(&s) else {
            return RPC_S_INVALID_STRING_UUID;
        };
        // SAFETY: Validated non-null and aligned above.
        unsafe { uuid.write(parsed) };
        RPC_S_OK
    })
}

/// `rpcrt4!UuidToStringA` (`extern "win64"`).
///
/// # Safety
/// `uuid` must be readable (or null for nil UUID); `out_str` must be an aligned writable pointer.
pub unsafe extern "win64" fn UuidToStringA(uuid: *const Guid, out_str: *mut *mut u8) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_ARG, || {
        if out_str.is_null() || !out_str.is_aligned() {
            return RPC_S_INVALID_ARG;
        }
        let g = if uuid.is_null() {
            Guid::new(0, 0, 0, [0; 8])
        } else if !uuid.is_aligned() {
            return RPC_S_INVALID_ARG;
        } else {
            // SAFETY: Validated non-null and aligned above.
            unsafe { *uuid }
        };
        let mut bytes = format_uuid_lower(&g).into_bytes();
        bytes.push(0);
        let raw = Box::into_raw(bytes.into_boxed_slice());
        let ptr = raw.cast::<u8>();
        RPC_STRINGS
            .lock()
            .insert(ptr as usize, OwnedRpcString::Ascii(raw));
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_str.write(ptr) };
        RPC_S_OK
    })
}

/// `rpcrt4!UuidToStringW` (`extern "win64"`).
///
/// # Safety
/// `uuid` must be readable (or null for nil UUID); `out_str` must be an aligned writable pointer.
pub unsafe extern "win64" fn UuidToStringW(uuid: *const Guid, out_str: *mut *mut u16) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_ARG, || {
        if out_str.is_null() || !out_str.is_aligned() {
            return RPC_S_INVALID_ARG;
        }
        let g = if uuid.is_null() {
            Guid::new(0, 0, 0, [0; 8])
        } else if !uuid.is_aligned() {
            return RPC_S_INVALID_ARG;
        } else {
            // SAFETY: Validated non-null and aligned above.
            unsafe { *uuid }
        };
        let mut units: Vec<u16> = format_uuid_lower(&g).encode_utf16().collect();
        units.push(0);
        let raw = Box::into_raw(units.into_boxed_slice());
        let ptr = raw.cast::<u16>();
        RPC_STRINGS
            .lock()
            .insert(ptr as usize, OwnedRpcString::Wide(raw));
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_str.write(ptr) };
        RPC_S_OK
    })
}

/// `rpcrt4!RpcStringFreeA` (`extern "win64"`).
///
/// # Safety
/// `string_ptr` must be null or an aligned writable pointer to a string allocated by [`UuidToStringA`].
pub unsafe extern "win64" fn RpcStringFreeA(string_ptr: *mut *mut u8) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_ARG, || {
        if string_ptr.is_null() || !string_ptr.is_aligned() {
            return RPC_S_INVALID_ARG;
        }
        // SAFETY: Validated non-null and aligned above.
        let p = unsafe { *string_ptr };
        if !p.is_null() {
            RPC_STRINGS.lock().remove(&(p as usize));
            // SAFETY: Validated non-null and aligned above.
            unsafe { string_ptr.write(ptr::null_mut()) };
        }
        RPC_S_OK
    })
}

/// `rpcrt4!RpcStringFreeW` (`extern "win64"`).
///
/// # Safety
/// `string_ptr` must be null or an aligned writable pointer to a string allocated by [`UuidToStringW`].
pub unsafe extern "win64" fn RpcStringFreeW(string_ptr: *mut *mut u16) -> i32 {
    hle_ffi_guard(RPC_S_INVALID_ARG, || {
        if string_ptr.is_null() || !string_ptr.is_aligned() {
            return RPC_S_INVALID_ARG;
        }
        // SAFETY: Validated non-null and aligned above.
        let p = unsafe { *string_ptr };
        if !p.is_null() {
            RPC_STRINGS.lock().remove(&(p as usize));
            // SAFETY: Validated non-null and aligned above.
            unsafe { string_ptr.write(ptr::null_mut()) };
        }
        RPC_S_OK
    })
}

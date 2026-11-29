//! FFI boundary soundness helpers for `extern "win64"` COM and DLL entrypoints.
//!
//! Guarantees:
//! - No Rust panic ever unwinds across an `extern "win64"` boundary ([`ffi_guard`]).
//! - Every guest pointer / slice is validated for null, alignment, and `isize::MAX` byte-length
//!   overflow before constructing a Rust reference or slice ([`checked_ref`], [`checked_mut`],
//!   [`checked_slice`], [`checked_write`]).

use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Runs `f` inside `catch_unwind`, returning `default` if a panic occurs so no unwind ever
/// crosses an `extern "win64"` ABI boundary.
#[inline]
pub fn ffi_guard<R>(default: R, f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            tracing::error!("vk-d3d12x caught panic at extern \"win64\" FFI boundary");
            default
        }
    }
}

/// Validates a guest `*const T` for non-null and alignment before returning `&T`.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to a valid initialized `T` for `'a`.
#[inline]
pub unsafe fn checked_ref<'a, T>(ptr: *const T) -> Option<&'a T> {
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: Verified non-null and properly aligned; caller guarantees initialized pointee.
    Some(unsafe { &*ptr })
}

/// Validates a guest `*mut T` for non-null and alignment before returning `&mut T`.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to a valid, exclusively accessible `T` for `'a`.
#[inline]
pub unsafe fn checked_mut<'a, T>(ptr: *mut T) -> Option<&'a mut T> {
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    // SAFETY: Verified non-null and properly aligned; caller guarantees exclusive initialized pointee.
    Some(unsafe { &mut *ptr })
}

/// Validates a guest pointer + count for null, alignment, and `isize::MAX` byte-length bounds.
///
/// Returns `Some(&[])` when `count == 0` (even if `ptr` is null).
/// Returns `None` when `count > 0` and `ptr` is null, misaligned, or `count * size_of::<T>()`
/// overflows `isize::MAX`.
///
/// # Safety
/// When `count > 0` and `ptr` passes validation, `ptr` must point to `count` contiguous
/// initialized `T` values readable for `'a`.
#[inline]
pub unsafe fn checked_slice<'a, T>(ptr: *const T, count: usize) -> Option<&'a [T]> {
    if count == 0 {
        return Some(&[]);
    }
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    let total_bytes = count.checked_mul(size_of::<T>())?;
    if total_bytes > isize::MAX as usize {
        return None;
    }
    // SAFETY: Non-null, aligned, `total_bytes <= isize::MAX`; caller guarantees readable elements.
    Some(unsafe { std::slice::from_raw_parts(ptr, count) })
}

/// Validates a guest `*mut T` for non-null and alignment before writing `value`.
///
/// # Safety
/// If `ptr` is non-null and aligned, it must point to writable memory for `T`.
#[inline]
pub unsafe fn checked_write<T>(ptr: *mut T, value: T) -> bool {
    if ptr.is_null() || !ptr.is_aligned() {
        return false;
    }
    // SAFETY: Verified non-null and aligned; caller guarantees writable destination.
    unsafe { ptr.write(value) };
    true
}

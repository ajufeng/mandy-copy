//! Windows x86-64 `GS:` TEB inspection helpers.
//!
//! On Windows x64, the OS kernel owns `GS:` for the thread's native TEB, so overriding `GS:`
//! with a synthetic [`GuestTeb`] is intentionally rejected with [`PalError::Unsupported`].

use std::marker::PhantomData;

use crate::error::PalError;
use crate::teb::{GsBaseMechanism, GuestTeb};

/// Returns [`GsBaseMechanism::NativeWindowsTeb`] on Windows.
#[inline]
pub const fn active_gs_mechanism() -> GsBaseMechanism {
    GsBaseMechanism::NativeWindowsTeb
}

/// Reads the current thread's native Windows x64 TEB self-pointer (`gs:[0x30]`).
#[inline]
pub fn read_gs_base() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let self_ptr: u64;
        // SAFETY: On Windows x86-64, `gs:[0x30]` always holds `NtCurrentTeb()` (linear TEB pointer).
        unsafe {
            core::arch::asm!(
                "mov {out}, gs:[0x30]",
                out = out(reg) self_ptr,
                options(nostack, readonly, preserves_flags),
            );
        }
        self_ptr
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

/// Placeholder guard on Windows: replacing the native Windows TEB `GS:` base is unsupported.
pub struct ScopedGuestGs<'a> {
    _teb: PhantomData<&'a GuestTeb>,
    _not_send: PhantomData<*mut ()>,
}

impl<'a> ScopedGuestGs<'a> {
    /// Always returns [`PalError::Unsupported`] on Windows because the OS owns `GS:`.
    pub fn enter(_teb: &'a GuestTeb) -> Result<Self, PalError> {
        Err(PalError::Unsupported {
            feature: "ScopedGuestGs",
            reason: "Windows owns the native thread TEB in GS:".to_string(),
        })
    }

    /// Returns the previous `GS:` base (unreachable on Windows).
    #[inline]
    pub const fn previous_gs(&self) -> u64 {
        0
    }

    /// Returns the active `GS:` base (unreachable on Windows).
    #[inline]
    pub const fn active_gs(&self) -> u64 {
        0
    }

    /// Returns [`GsBaseMechanism::NativeWindowsTeb`].
    #[inline]
    pub const fn mechanism(&self) -> GsBaseMechanism {
        GsBaseMechanism::NativeWindowsTeb
    }
}

impl Drop for ScopedGuestGs<'_> {
    fn drop(&mut self) {}
}

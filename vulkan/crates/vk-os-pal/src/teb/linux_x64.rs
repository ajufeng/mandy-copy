//! Linux x86-64 `GS:` segment base management with runtime `FSGSBASE` detection
//! (`rdgsbase` / `wrgsbase` 0-syscall fast path) and `arch_prctl(ARCH_SET_GS)` fallback.

use core::arch::asm;
use core::arch::x86_64::__cpuid_count;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::error::PalError;
use crate::teb::{GsBaseMechanism, GuestTeb};

/// `<asm/prctl.h>`: set/get `GS:` base address via `SYS_arch_prctl`.
const ARCH_SET_GS: libc::c_int = 0x1001;
const ARCH_GET_GS: libc::c_int = 0x1004;
/// `<asm/hwcap2.h>`: bit 1 indicates the Linux kernel enabled `CR4.FSGSBASE` for user space.
const HWCAP2_FSGSBASE: libc::c_ulong = 1 << 1;

const PROBE_UNINIT: u8 = 0;
const PROBE_DISABLED: u8 = 1;
const PROBE_ENABLED: u8 = 2;

static FSGSBASE_STATE: AtomicU8 = AtomicU8::new(PROBE_UNINIT);

/// Probes BOTH hardware CPUID leaf 7 subleaf 0 `EBX[0]` (`FSGSBASE`) AND Linux kernel
/// `getauxval(AT_HWCAP2) & HWCAP2_FSGSBASE` (`CR4.FSGSBASE` enabled).
fn probe_fsgsbase() -> bool {
    // 1. Check CPUID max leaf >= 7 and Leaf 7 Subleaf 0 EBX bit 0 (`FSGSBASE`).
    let leaf0 = __cpuid_count(0, 0);
    if leaf0.eax < 7 {
        return false;
    }
    let leaf7 = __cpuid_count(7, 0);
    let cpu_has_fsgsbase = (leaf7.ebx & 1) != 0;
    if !cpu_has_fsgsbase {
        return false;
    }

    // 2. Confirm the Linux kernel actually enabled `CR4.FSGSBASE` for user-space instructions.
    // SAFETY: `getauxval(AT_HWCAP2)` is always safe to call on Linux glibc/musl.
    let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) };
    (hwcap2 & HWCAP2_FSGSBASE) != 0
}

/// Returns `true` if `rdgsbase`/`wrgsbase` are both CPU-supported and kernel-enabled (`CR4.FSGSBASE`).
#[inline]
pub fn has_fsgsbase() -> bool {
    match FSGSBASE_STATE.load(Ordering::Relaxed) {
        PROBE_ENABLED => true,
        PROBE_DISABLED => false,
        _ => {
            let enabled = probe_fsgsbase();
            FSGSBASE_STATE.store(
                if enabled {
                    PROBE_ENABLED
                } else {
                    PROBE_DISABLED
                },
                Ordering::Relaxed,
            );
            enabled
        }
    }
}

/// Returns which `GS:` base read/write mechanism is active on this Linux x86-64 host.
#[inline]
pub fn active_gs_mechanism() -> GsBaseMechanism {
    if has_fsgsbase() {
        GsBaseMechanism::FsgsbaseInstructions
    } else {
        GsBaseMechanism::ArchPrctlSyscall
    }
}

/// Reads the calling thread's current `GS:` segment base address.
#[inline]
pub fn read_gs_base() -> u64 {
    if has_fsgsbase() {
        let base: u64;
        // SAFETY: `has_fsgsbase()` verified both CPUID support and `AT_HWCAP2 & HWCAP2_FSGSBASE`.
        unsafe {
            asm!(
                "rdgsbase {out}",
                out = out(reg) base,
                options(nomem, nostack, preserves_flags),
            );
        }
        return base;
    }

    let mut base: libc::c_ulong = 0;
    // SAFETY: `SYS_arch_prctl(ARCH_GET_GS, &mut base)` writes the calling thread's `GS` base.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut base as *mut libc::c_ulong) };
    if rc == 0 { base as u64 } else { 0 }
}

/// Sets the calling thread's `GS:` segment base address.
///
/// Uses the zero-syscall `wrgsbase` fast path strictly for canonical 4-level (LA48) user VAs
/// (`(base >> 47) == 0`). Any address `>= (1 << 47)` is delegated to `arch_prctl(ARCH_SET_GS)` so
/// the kernel validates it cleanly against the active LA48/LA57 `TASK_SIZE_MAX` without raising `#GP`.
///
/// # Safety
/// - `base` must either be `0`, a previously saved `GS:` base, or a canonical pointer to a live
///   [`GuestTeb`] (or equivalent x64 TEB layout) valid for as long as guest code executes with
///   this `GS:` base active.
#[inline]
pub unsafe fn write_gs_base(base: u64) -> Result<(), PalError> {
    if has_fsgsbase() && is_canonical_la48_user_va(base) {
        // SAFETY: `has_fsgsbase()` confirmed `CR4.FSGSBASE` is active and `base < (1 << 47)` is
        // guaranteed canonical on both LA48 and LA57 x86-64 CPUs. Omitting `nomem` ensures the
        // compiler treats the `GS:` switch as a memory barrier around guest TEB accesses.
        unsafe {
            asm!(
                "wrgsbase {val}",
                val = in(reg) base,
                options(nostack, preserves_flags),
            );
        }
        return Ok(());
    }

    // SAFETY: `SYS_arch_prctl(ARCH_SET_GS, base)` updates only the calling thread's `GS` base
    // and validates canonicality against the running kernel's `TASK_SIZE_MAX`.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, base as libc::c_ulong) };
    if rc != 0 {
        return Err(PalError::from_io(
            "arch_prctl(ARCH_SET_GS)",
            std::io::Error::last_os_error(),
        ));
    }
    Ok(())
}

/// Returns `true` if `addr` is guaranteed canonical in user space on ALL x86-64 paging modes
/// (both 4-level LA48 `[0, 0x0000_7FFF_FFFF_FFFF]` and 5-level LA57).
#[inline]
const fn is_canonical_la48_user_va(addr: u64) -> bool {
    (addr >> 47) == 0
}

/// RAII guard activating a [`GuestTeb`] in the calling thread's `GS:` base and unconditionally
/// restoring the previous `GS:` base on drop.
///
/// Strictly `!Send` because `GS:` is per-OS-thread state. Nested [`ScopedGuestGs`] guards on the
/// same thread MUST be dropped in strict LIFO order (inner guard dropped before outer guard) so
/// each drop restores the exact preceding `GS:` base.
pub struct ScopedGuestGs<'a> {
    previous_gs: u64,
    active_gs: u64,
    mechanism: GsBaseMechanism,
    _teb: PhantomData<&'a GuestTeb>,
    /// Prevent moving across threads while `GS:` is modified on the originating thread.
    _not_send: PhantomData<*mut ()>,
}

impl<'a> ScopedGuestGs<'a> {
    /// Installs `teb` as the calling thread's `GS:` segment base.
    ///
    /// Validates that `teb.self_ptr` matches `teb as *const GuestTeb as u64` so guest reads of
    /// `gs:[0x30]` (`NtCurrentTeb()`) always resolve accurately.
    pub fn enter(teb: &'a GuestTeb) -> Result<Self, PalError> {
        let teb_addr = (teb as *const GuestTeb) as usize as u64;
        if teb.self_ptr != teb_addr {
            return Err(PalError::InvalidArgument {
                detail: "GuestTeb.self_ptr must match its pinned address (call init_self_ptr or new_boxed)",
            });
        }
        let mechanism = active_gs_mechanism();
        let previous_gs = read_gs_base();
        // SAFETY: `teb` is borrowed for `'a`, pinned for the lifetime of `ScopedGuestGs<'a>`,
        // and `Drop` restores `previous_gs` before the borrow ends.
        unsafe {
            write_gs_base(teb_addr)?;
        }
        Ok(Self {
            previous_gs,
            active_gs: teb_addr,
            mechanism,
            _teb: PhantomData,
            _not_send: PhantomData,
        })
    }

    /// Returns the `GS:` base saved prior to entering this guard.
    #[inline]
    pub const fn previous_gs(&self) -> u64 {
        self.previous_gs
    }

    /// Returns the active [`GuestTeb`] base installed in `GS:`.
    #[inline]
    pub const fn active_gs(&self) -> u64 {
        self.active_gs
    }

    /// Returns which mechanism (`FsgsbaseInstructions` or `ArchPrctlSyscall`) was used.
    #[inline]
    pub const fn mechanism(&self) -> GsBaseMechanism {
        self.mechanism
    }
}

impl Drop for ScopedGuestGs<'_> {
    fn drop(&mut self) {
        // SAFETY: Restores the exact `GS:` base that was active prior to `ScopedGuestGs::enter`.
        unsafe {
            let _ = write_gs_base(self.previous_gs);
        }
    }
}

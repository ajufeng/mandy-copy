//! Coherent page-write tracking & fault-guard PAL.
//!
//! Supported tracking backends:
//! - [`WriteWatchMode::UffdPagemapScan`]: Linux zero-signal `UFFD_FEATURE_WP_ASYNC` +
//!   `PAGEMAP_SCAN` ioctl working on both `MEM_MAPPED` (`memfd_create`) and `MEM_PRIVATE` ranges.
//! - [`WriteWatchMode::SigsegvGuard`]: Linux async-signal-safe `SIGSEGV(SA_SIGINFO | SA_ONSTACK)`
//!   with per-thread `sigaltstack` calling `vk_memory::AddressSpace::handle_veh_write_fault`.
//! - [`WriteWatchMode::WinWriteWatch`]: Windows `MEM_WRITE_WATCH` + `GetWriteWatch` /
//!   `ResetWriteWatch` (with startup 1-page self-test).
//! - [`WriteWatchMode::WinVehGuard`]: Windows `AddVectoredExceptionHandler(1, ...)` guard.

#[cfg(target_os = "linux")]
pub mod linux_sigsegv;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod linux_trap;
#[cfg(target_os = "linux")]
pub mod linux_uffd;
pub mod trap;
#[cfg(windows)]
pub mod windows;

use std::ffi::c_void;
#[cfg(target_os = "linux")]
use std::sync::Arc;

use vk_memory::{MemoryError, PageProtectOps, VehAction};

/// Active or probed OS coherent page-write tracking mechanism.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WriteWatchMode {
    /// Linux zero-signal `UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` ioctl (both `MEM_MAPPED` & `MEM_PRIVATE`).
    UffdPagemapScan,
    /// Linux `SIGSEGV(SA_SIGINFO | SA_ONSTACK)` write-fault guard with per-thread `sigaltstack`.
    SigsegvGuard,
    /// Windows `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch`.
    WinWriteWatch,
    /// Windows `AddVectoredExceptionHandler(1, ...)` write-fault guard.
    WinVehGuard,
}

/// Disposition returned by an async-signal-safe [`FaultCallback`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WriteFaultAction {
    /// Page write permissions were restored; resume the faulting instruction.
    ContinueExecution,
    /// Fault was not owned by the write-guard; chain to the previous handler / crash reporter.
    ContinueSearch,
}

impl From<VehAction> for WriteFaultAction {
    #[inline]
    fn from(action: VehAction) -> Self {
        match action {
            VehAction::ContinueExecution => Self::ContinueExecution,
            VehAction::ContinueSearch => Self::ContinueSearch,
        }
    }
}

impl From<WriteFaultAction> for VehAction {
    #[inline]
    fn from(action: WriteFaultAction) -> Self {
        match action {
            WriteFaultAction::ContinueExecution => Self::ContinueExecution,
            WriteFaultAction::ContinueSearch => Self::ContinueSearch,
        }
    }
}

/// Async-signal-safe fault callback invoked directly from Linux `SIGSEGV` or Windows VEH.
///
/// # Safety Contract
/// Implementations MUST perform zero heap allocations, acquire zero non-leaf locks
/// (no `parking_lot` / `std::sync::Mutex`), and NEVER panic/unwind across the FFI boundary.
pub type FaultCallback =
    unsafe extern "C" fn(fault_va: u64, is_write: bool, ctx: *mut c_void) -> WriteFaultAction;

/// Summary of runtime write-tracking capabilities probed on the current host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteWatchCapabilities {
    /// Best verified write-tracking mode for this host.
    pub best_mode: WriteWatchMode,
    /// Linux: `UFFD_FEATURE_WP_ASYNC` confirmed available.
    pub uffd_wp_async: bool,
    /// Linux: `UFFD_FEATURE_WP_HUGETLBFS_SHMEM` (`memfd_create` / `MEM_MAPPED`) confirmed available.
    pub uffd_wp_shmem: bool,
    /// Linux: `PAGEMAP_SCAN` ioctl on `/proc/self/pagemap` confirmed available.
    pub pagemap_scan: bool,
    /// Windows: 1-page `MEM_WRITE_WATCH` startup self-test passed.
    pub win_write_watch_verified: bool,
    /// Optional explanation when a preferred tier fell back (e.g., restricted sandbox `EPERM`).
    pub fallback_reason: Option<String>,
}

/// Probes the current host and returns the best supported [`WriteWatchCapabilities`].
pub fn probe_write_watch_capabilities() -> WriteWatchCapabilities {
    #[cfg(target_os = "linux")]
    {
        let report = linux_uffd::probe_uffd_pagemap_scan();
        if report.wp_async_supported && report.pagemap_scan_supported {
            WriteWatchCapabilities {
                best_mode: WriteWatchMode::UffdPagemapScan,
                uffd_wp_async: true,
                uffd_wp_shmem: report.wp_shmem_supported,
                pagemap_scan: true,
                win_write_watch_verified: false,
                fallback_reason: None,
            }
        } else {
            WriteWatchCapabilities {
                best_mode: WriteWatchMode::SigsegvGuard,
                uffd_wp_async: report.wp_async_supported,
                uffd_wp_shmem: report.wp_shmem_supported,
                pagemap_scan: report.pagemap_scan_supported,
                win_write_watch_verified: false,
                fallback_reason: Some(report.detail),
            }
        }
    }
    #[cfg(windows)]
    {
        match windows::WinWriteWatch::run_startup_self_test() {
            Ok(true) => WriteWatchCapabilities {
                best_mode: WriteWatchMode::WinWriteWatch,
                uffd_wp_async: false,
                uffd_wp_shmem: false,
                pagemap_scan: false,
                win_write_watch_verified: true,
                fallback_reason: None,
            },
            Ok(false) => WriteWatchCapabilities {
                best_mode: WriteWatchMode::WinVehGuard,
                uffd_wp_async: false,
                uffd_wp_shmem: false,
                pagemap_scan: false,
                win_write_watch_verified: false,
                fallback_reason: Some("MEM_WRITE_WATCH 1-page self-test failed; using VEH guard".to_string()),
            },
            Err(err) => WriteWatchCapabilities {
                best_mode: WriteWatchMode::WinVehGuard,
                uffd_wp_async: false,
                uffd_wp_shmem: false,
                pagemap_scan: false,
                win_write_watch_verified: false,
                fallback_reason: Some(format!("MEM_WRITE_WATCH self-test error ({err}); using VEH guard")),
            },
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_sigsegv::{SigAltStackGuard, SigsegvGuard};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use linux_trap::{GuestTrapGuard, guest_trap_stats, register_guest_trap_handler};
#[cfg(target_os = "linux")]
pub use linux_uffd::{
    PageRegion, PmScanArg, UffdPagemapWatcher, UffdProbeReport, decode_pagemap_regions_to_64k_pages,
    probe_uffd_pagemap_scan,
};
pub use trap::{
    GuestTrapAction, GuestTrapCallback, GuestTrapContext, STATUS_ACCESS_VIOLATION,
    STATUS_BREAKPOINT, STATUS_ILLEGAL_INSTRUCTION, STATUS_INTEGER_DIVIDE_BY_ZERO,
};
#[cfg(windows)]
pub use windows::{WinVehGuard, WinWriteWatch};

/// Native OS implementation of [`vk_memory::PageProtectOps`] wired directly into the PAL.
///
/// - On Linux: uses `mprotect(2)` (with an async-signal-safe zero-alloc fast path in
///   `protect_read_write_in_fault`) and optional [`UffdPagemapWatcher`] for `get_write_watch_reset`.
/// - On Windows: delegates to Win32 `VirtualProtect` and `GetWriteWatch(WRITE_WATCH_FLAG_RESET)`.
pub struct HostPageProtectOps {
    #[cfg(target_os = "linux")]
    uffd: Option<Arc<UffdPagemapWatcher>>,
}

impl Default for HostPageProtectOps {
    fn default() -> Self {
        Self::new()
    }
}

impl HostPageProtectOps {
    /// Creates a new `HostPageProtectOps` using OS page protection (`mprotect` / `VirtualProtect`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            uffd: None,
        }
    }

    /// Attaches a [`UffdPagemapWatcher`] on Linux so `get_write_watch_reset` drains dirty pages
    /// atomically via `PAGEMAP_SCAN`.
    #[cfg(target_os = "linux")]
    #[inline]
    pub fn with_uffd(uffd: Arc<UffdPagemapWatcher>) -> Self {
        Self { uffd: Some(uffd) }
    }

    /// Returns the active [`WriteWatchMode`] for this ops instance.
    #[inline]
    pub fn mode(&self) -> WriteWatchMode {
        #[cfg(target_os = "linux")]
        {
            if self.uffd.is_some() {
                WriteWatchMode::UffdPagemapScan
            } else {
                WriteWatchMode::SigsegvGuard
            }
        }
        #[cfg(windows)]
        {
            WriteWatchMode::WinWriteWatch
        }
    }
}

#[cfg(target_os = "linux")]
impl PageProtectOps for HostPageProtectOps {
    fn protect_read_only(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        let prot = if orig_exec {
            libc::PROT_READ | libc::PROT_EXEC
        } else {
            libc::PROT_READ
        };
        // SAFETY: Caller holds L6 protect stripe(s) and validated `[va, va + byte_len)` is mapped.
        let rc = unsafe { libc::mprotect(va as usize as *mut c_void, byte_len as usize, prot) };
        if rc == 0 {
            Ok(())
        } else {
            let err = std::io::Error::last_os_error();
            Err(MemoryError::ProtectFailed {
                va,
                len: byte_len,
                detail: format!("Linux mprotect(RO) failed: {err}"),
            })
        }
    }

    fn protect_read_write(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        if self.protect_read_write_in_fault(va, byte_len, orig_exec) {
            Ok(())
        } else {
            let err = std::io::Error::last_os_error();
            Err(MemoryError::ProtectFailed {
                va,
                len: byte_len,
                detail: format!("Linux mprotect(RW) failed: {err}"),
            })
        }
    }

    #[inline]
    fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, orig_exec: bool) -> bool {
        crate::vmem::linux::mprotect_rw_async_signal_safe(va, byte_len, orig_exec)
    }

    fn get_write_watch_reset(
        &self,
        base_va: u64,
        byte_len: u64,
        out_pages: &mut Vec<u64>,
    ) -> Result<(), MemoryError> {
        let Some(uffd) = &self.uffd else {
            return Ok(());
        };
        uffd.harvest_dirty_pages(base_va as usize, byte_len as usize, true, out_pages)
            .map(|_| ())
            .map_err(|err| MemoryError::ProtectFailed {
                va: base_va,
                len: byte_len,
                detail: err.to_string(),
            })
    }
}

#[cfg(windows)]
impl PageProtectOps for HostPageProtectOps {
    fn protect_read_only(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        vk_memory::Win32PageProtectOps.protect_read_only(va, byte_len, orig_exec)
    }

    fn protect_read_only_checked(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<vk_memory::ProtectRoOutcome, MemoryError> {
        vk_memory::Win32PageProtectOps.protect_read_only_checked(va, byte_len, orig_exec)
    }

    fn protect_read_write(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        vk_memory::Win32PageProtectOps.protect_read_write(va, byte_len, orig_exec)
    }

    #[inline]
    fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, orig_exec: bool) -> bool {
        vk_memory::Win32PageProtectOps.protect_read_write_in_fault(va, byte_len, orig_exec)
    }

    fn get_write_watch_reset(
        &self,
        base_va: u64,
        byte_len: u64,
        out_pages: &mut Vec<u64>,
    ) -> Result<(), MemoryError> {
        vk_memory::Win32PageProtectOps.get_write_watch_reset(base_va, byte_len, out_pages)
    }

    #[inline]
    fn max_protect_run_bytes(&self) -> u64 {
        vk_memory::Win32PageProtectOps.max_protect_run_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_action_roundtrip() {
        assert_eq!(
            WriteFaultAction::from(VehAction::ContinueExecution),
            WriteFaultAction::ContinueExecution
        );
        assert_eq!(
            VehAction::from(WriteFaultAction::ContinueSearch),
            VehAction::ContinueSearch
        );
    }
}

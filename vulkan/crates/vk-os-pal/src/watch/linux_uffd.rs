//! Linux zero-signal page-write tracking via `userfaultfd(UFFD_FEATURE_WP_ASYNC)` +
//! `/proc/self/pagemap` `PAGEMAP_SCAN` ioctl.
//!
//! Supports both anonymous `MAP_PRIVATE` ranges and `memfd_create` (`MEM_MAPPED`) shared
//! sections when the host kernel exposes `UFFD_FEATURE_WP_ASYNC` and
//! `UFFD_FEATURE_WP_HUGETLBFS_SHMEM`. Cleanly reports `PalError::Unsupported` when blocked
//! by `EPERM`/`ENOSYS` (such as inside a restricted container/seccomp sandbox) so callers fall
//! back to [`crate::watch::SigsegvGuard`].

use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use vk_memory::{PAGE_SIZE, align_down_page};

use crate::error::PalError;

/// `UFFD_API` version constant (`<linux/userfaultfd.h>`).
pub const UFFD_API: u64 = 0xAA;
/// `UFFD_USER_MODE_ONLY` flag for `userfaultfd(2)` (works even with `vm.unprivileged_userfaultfd=0`).
pub const UFFD_USER_MODE_ONLY: libc::c_int = 1;
/// Kernel feature bit: userfaultfd write-protection supported on hugetlbfs & shmem (`memfd_create`).
pub const UFFD_FEATURE_WP_HUGETLBFS_SHMEM: u64 = 1 << 12;
/// Kernel feature bit: asynchronous kernel-resolved write-protection (zero user-space fault traps).
pub const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;

/// `UFFDIO_REGISTER_MODE_WP` registration mode bit.
pub const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
/// `UFFDIO_WRITEPROTECT_MODE_WP`: arm write-protection on range.
pub const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1 << 0;
/// `UFFDIO_WRITEPROTECT_MODE_DONTWAKE`: unprotect without waking blocked threads.
pub const UFFDIO_WRITEPROTECT_MODE_DONTWAKE: u64 = 1 << 1;

/// `UFFDIO_API` ioctl request (`_IOWR(0xAA, 0x3F, struct uffdio_api)`).
pub const UFFDIO_API: libc::Ioctl = 0xC018_AA3F_u32 as libc::Ioctl;
/// `UFFDIO_REGISTER` ioctl request (`_IOWR(0xAA, 0x00, struct uffdio_register)`).
pub const UFFDIO_REGISTER: libc::Ioctl = 0xC020_AA00_u32 as libc::Ioctl;
/// `UFFDIO_UNREGISTER` ioctl request (`_IOR(0xAA, 0x01, struct uffdio_range)`).
pub const UFFDIO_UNREGISTER: libc::Ioctl = 0x8010_AA01_u32 as libc::Ioctl;
/// `UFFDIO_WRITEPROTECT` ioctl request (`_IOWR(0xAA, 0x06, struct uffdio_writeprotect)`).
pub const UFFDIO_WRITEPROTECT: libc::Ioctl = 0xC018_AA06_u32 as libc::Ioctl;

/// `PAGEMAP_SCAN` ioctl request on `/proc/self/pagemap` (`_IOWR('f', 16, struct pm_scan_arg)`).
pub const PAGEMAP_SCAN: libc::Ioctl = 0xC060_6610_u32 as libc::Ioctl;

/// `PAGEMAP_SCAN` flag: atomically write-protect matched dirty pages during the scan.
pub const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
/// `PAGEMAP_SCAN` flag: abort scan with error if a non-WP-async page is encountered.
pub const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;

/// Page category bit: page supports userfaultfd write-protection.
pub const PAGE_IS_WPALLOWED: u64 = 1 << 0;
/// Page category bit: page was written since last WP arming (`!uffd_wp`).
pub const PAGE_IS_WRITTEN: u64 = 1 << 1;
/// Page category bit: file/shmem-backed page.
pub const PAGE_IS_FILE: u64 = 1 << 2;
/// Page category bit: page is resident in RAM.
pub const PAGE_IS_PRESENT: u64 = 1 << 3;
/// Page category bit: page is soft-dirty.
pub const PAGE_IS_SOFT_DIRTY: u64 = 1 << 7;

/// Kernel ABI `struct uffdio_api` (`<linux/userfaultfd.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UffdioApi {
    /// Requested API version (`UFFD_API = 0xAA`).
    pub api: u64,
    /// Requested / returned feature bitmask (`UFFD_FEATURE_*`).
    pub features: u64,
    /// Returned supported ioctls bitmask.
    pub ioctls: u64,
}

/// Kernel ABI `struct uffdio_range` (`<linux/userfaultfd.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UffdioRange {
    /// Page-aligned start VA.
    pub start: u64,
    /// Page-aligned byte length.
    pub len: u64,
}

/// Kernel ABI `struct uffdio_register` (`<linux/userfaultfd.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UffdioRegister {
    /// Target VA range.
    pub range: UffdioRange,
    /// Registration mode bitmask (`UFFDIO_REGISTER_MODE_WP`).
    pub mode: u64,
    /// Returned ioctls bitmask supported on this range.
    pub ioctls: u64,
}

/// Kernel ABI `struct uffdio_writeprotect` (`<linux/userfaultfd.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UffdioWriteProtect {
    /// Target VA range.
    pub range: UffdioRange,
    /// Mode flags (`UFFDIO_WRITEPROTECT_MODE_WP` or `0` to unprotect).
    pub mode: u64,
}

/// Kernel ABI `struct page_region` returned by `PAGEMAP_SCAN` (`<linux/fs.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageRegion {
    /// Start VA of this contiguous matching page span.
    pub start: u64,
    /// Exclusive end VA of this contiguous matching page span.
    pub end: u64,
    /// Matched `PAGE_IS_*` category bitmask.
    pub categories: u64,
}

/// Kernel ABI `struct pm_scan_arg` for `PAGEMAP_SCAN` (`<linux/fs.h>`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PmScanArg {
    /// Must be `size_of::<PmScanArg>() as u64` (`96`).
    pub size: u64,
    /// `PM_SCAN_*` flags (`PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC`).
    pub flags: u64,
    /// Inclusive scan start VA.
    pub start: u64,
    /// Exclusive scan end VA.
    pub end: u64,
    /// Output: VA where the kernel stopped scanning (`walk_end == end` when complete).
    pub walk_end: u64,
    /// Pointer to output `[PageRegion]` buffer cast to `u64`.
    pub vec: u64,
    /// Element capacity of the `vec` buffer.
    pub vec_len: u64,
    /// Optional cap on returned pages (`0` = unlimited).
    pub max_pages: u64,
    /// Categories inverted when matching.
    pub category_inverted: u64,
    /// Categories that must all match.
    pub category_mask: u64,
    /// Categories of which at least one must match.
    pub category_anyof_mask: u64,
    /// Categories reported in returned [`PageRegion`] entries.
    pub return_mask: u64,
}

const _: () = {
    assert!(core::mem::size_of::<UffdioApi>() == 24);
    assert!(core::mem::size_of::<UffdioRange>() == 16);
    assert!(core::mem::size_of::<UffdioRegister>() == 32);
    assert!(core::mem::size_of::<UffdioWriteProtect>() == 24);
    assert!(core::mem::size_of::<PageRegion>() == 24);
    assert!(core::mem::size_of::<PmScanArg>() == 96);
};

/// Result of probing Linux `UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` availability.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UffdProbeReport {
    /// Whether `userfaultfd(2)` syscall succeeded.
    pub userfaultfd_opened: bool,
    /// Whether `UFFD_FEATURE_WP_ASYNC` was accepted by `UFFDIO_API`.
    pub wp_async_supported: bool,
    /// Whether `UFFD_FEATURE_WP_HUGETLBFS_SHMEM` (`memfd_create`) was accepted.
    pub wp_shmem_supported: bool,
    /// Whether `PAGEMAP_SCAN` ioctl on `/proc/self/pagemap` succeeded.
    pub pagemap_scan_supported: bool,
    /// Platform `errno` if a required syscall failed (e.g., `EPERM` in restricted containers).
    pub errno: Option<i32>,
    /// Human-readable probe summary.
    pub detail: String,
}

/// Opens `/proc/self/pagemap` with `O_RDONLY | O_CLOEXEC`.
fn open_pagemap_fd() -> Result<OwnedFd, PalError> {
    let file = File::open("/proc/self/pagemap")
        .map_err(|err| PalError::from_io("open(/proc/self/pagemap)", err))?;
    Ok(file.into())
}

/// Probes whether the running kernel supports the `PAGEMAP_SCAN` ioctl on `pagemap_fd`.
fn probe_pagemap_scan_ioctl(pagemap_fd: RawFd) -> Result<(), i32> {
    let mut regions = [PageRegion::default(); 4];
    // Scan a single valid 4 KiB stack page with `PAGE_IS_PRESENT` (read-only query, no WP).
    let probe_va = ((&regions as *const _ as usize) & !4095usize) as u64;
    let mut arg = PmScanArg {
        size: core::mem::size_of::<PmScanArg>() as u64,
        flags: 0,
        start: probe_va,
        end: probe_va + 4096,
        walk_end: 0,
        vec: regions.as_mut_ptr() as usize as u64,
        vec_len: regions.len() as u64,
        max_pages: 0,
        category_inverted: 0,
        category_mask: PAGE_IS_PRESENT,
        category_anyof_mask: 0,
        return_mask: PAGE_IS_PRESENT,
    };
    // SAFETY: `pagemap_fd` is an open `/proc/self/pagemap` fd and `arg` points to stack `regions`.
    let rc = unsafe { libc::ioctl(pagemap_fd, PAGEMAP_SCAN, &mut arg as *mut PmScanArg) };
    if rc >= 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1))
    }
}

/// Opens a `userfaultfd` descriptor preferring `UFFD_USER_MODE_ONLY` so unprivileged processes
/// work even when `vm.unprivileged_userfaultfd = 0`.
fn open_userfaultfd() -> Result<OwnedFd, i32> {
    let flags = libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY;
    // SAFETY: `SYS_userfaultfd` takes a single `flags` argument and returns a new fd or `-1`.
    let raw = unsafe { libc::syscall(libc::SYS_userfaultfd, flags) };
    if raw >= 0 {
        // SAFETY: `raw >= 0` is a freshly opened userfaultfd descriptor.
        return Ok(unsafe { OwnedFd::from_raw_fd(raw as RawFd) });
    }
    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
    if err == libc::EINVAL {
        // Older kernels without `UFFD_USER_MODE_ONLY`: retry without that flag.
        // SAFETY: `SYS_userfaultfd` with `O_CLOEXEC | O_NONBLOCK`.
        let retry = unsafe { libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC | libc::O_NONBLOCK) };
        if retry >= 0 {
            // SAFETY: `retry >= 0` is a freshly opened userfaultfd descriptor.
            return Ok(unsafe { OwnedFd::from_raw_fd(retry as RawFd) });
        }
        return Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(-1));
    }
    Err(err)
}

/// Probes `UFFD_FEATURE_WP_ASYNC`, `UFFD_FEATURE_WP_HUGETLBFS_SHMEM`, and `PAGEMAP_SCAN`
/// without failing when blocked by container seccomp policies.
pub fn probe_uffd_pagemap_scan() -> UffdProbeReport {
    let pagemap_scan_supported = match open_pagemap_fd() {
        Ok(fd) => probe_pagemap_scan_ioctl(fd.as_raw_fd()).is_ok(),
        Err(_) => false,
    };

    let uffd = match open_userfaultfd() {
        Ok(fd) => fd,
        Err(code) => {
            return UffdProbeReport {
                userfaultfd_opened: false,
                wp_async_supported: false,
                wp_shmem_supported: false,
                pagemap_scan_supported,
                errno: Some(code),
                detail: format!(
                    "userfaultfd syscall unavailable (errno={code}: {}); pagemap_scan={pagemap_scan_supported}",
                    std::io::Error::from_raw_os_error(code)
                ),
            };
        }
    };

    // First query supported features with `features = 0` so `UFFDIO_API` never rejects an unknown bit,
    // then confirm availability of `UFFD_FEATURE_WP_ASYNC` and `UFFD_FEATURE_WP_HUGETLBFS_SHMEM`.
    let mut query = UffdioApi {
        api: UFFD_API,
        features: 0,
        ioctls: 0,
    };
    // SAFETY: `uffd` is an open userfaultfd descriptor and `query` is a valid `UffdioApi`.
    let rc = unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut query as *mut UffdioApi) };
    if rc != 0 {
        let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
        return UffdProbeReport {
            userfaultfd_opened: true,
            wp_async_supported: false,
            wp_shmem_supported: false,
            pagemap_scan_supported,
            errno: Some(code),
            detail: format!("UFFDIO_API probe failed (errno={code})"),
        };
    }

    let wp_async = (query.features & UFFD_FEATURE_WP_ASYNC) != 0;
    let wp_shmem = (query.features & UFFD_FEATURE_WP_HUGETLBFS_SHMEM) != 0;
    let detail = if wp_async && pagemap_scan_supported {
        format!("UFFD_FEATURE_WP_ASYNC + PAGEMAP_SCAN ready (shmem={wp_shmem})")
    } else {
        format!(
            "incomplete UFFD/PAGEMAP_SCAN support (wp_async={wp_async}, shmem={wp_shmem}, pagemap_scan={pagemap_scan_supported})"
        )
    };
    UffdProbeReport {
        userfaultfd_opened: true,
        wp_async_supported: wp_async,
        wp_shmem_supported: wp_shmem,
        pagemap_scan_supported,
        errno: None,
        detail,
    }
}

/// Converts raw 4 KiB-granularity [`PageRegion`] spans returned by `PAGEMAP_SCAN` into
/// deduplicated 64 KiB-aligned page base VAs appended to `out_64k_pages`.
///
/// Returns the number of distinct 64 KiB pages appended.
pub fn decode_pagemap_regions_to_64k_pages(
    regions: &[PageRegion],
    out_64k_pages: &mut Vec<u64>,
) -> usize {
    let before = out_64k_pages.len();
    let mut last_pushed = out_64k_pages.last().copied().unwrap_or(u64::MAX);

    for region in regions {
        if region.end <= region.start {
            continue;
        }
        let mut page = align_down_page(region.start);
        let last_page = align_down_page(region.end - 1);
        while page <= last_page {
            if page != last_pushed {
                out_64k_pages.push(page);
                last_pushed = page;
            }
            match page.checked_add(PAGE_SIZE) {
                Some(next) => page = next,
                None => break,
            }
        }
    }

    out_64k_pages.len() - before
}

/// Live Linux `UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` zero-signal write watcher.
#[derive(Debug)]
pub struct UffdPagemapWatcher {
    uffd: OwnedFd,
    pagemap: OwnedFd,
    features: u64,
}

impl UffdPagemapWatcher {
    /// Initializes a `userfaultfd` instance with `UFFD_FEATURE_WP_ASYNC` (and
    /// `UFFD_FEATURE_WP_HUGETLBFS_SHMEM` when supported) plus `/proc/self/pagemap`.
    ///
    /// Returns [`PalError::Unsupported`] when `userfaultfd` is blocked (`EPERM`/`ENOSYS`) or
    /// when the kernel lacks `UFFD_FEATURE_WP_ASYNC` / `PAGEMAP_SCAN`.
    pub fn try_new() -> Result<Self, PalError> {
        let pagemap = open_pagemap_fd()?;
        if let Err(code) = probe_pagemap_scan_ioctl(pagemap.as_raw_fd()) {
            return Err(PalError::Unsupported {
                feature: "PAGEMAP_SCAN",
                reason: format!("PAGEMAP_SCAN ioctl failed (errno={code})"),
            });
        }

        let uffd = match open_userfaultfd() {
            Ok(fd) => fd,
            Err(code) if code == libc::EPERM || code == libc::ENOSYS || code == libc::EACCES => {
                return Err(PalError::Unsupported {
                    feature: "userfaultfd",
                    reason: format!(
                        "userfaultfd blocked by kernel/sandbox (errno={code}: {})",
                        std::io::Error::from_raw_os_error(code)
                    ),
                });
            }
            Err(code) => return Err(PalError::from_os_code("userfaultfd", code)),
        };

        // Request both `WP_ASYNC` and `WP_HUGETLBFS_SHMEM` (`memfd_create` / `MEM_MAPPED`).
        let mut api = UffdioApi {
            api: UFFD_API,
            features: UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_HUGETLBFS_SHMEM,
            ioctls: 0,
        };
        // SAFETY: `uffd` is a freshly opened userfaultfd descriptor.
        let mut rc = unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api as *mut UffdioApi) };
        if rc != 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            if err == libc::EINVAL {
                // Retry with `WP_ASYNC` alone on kernels without shmem WP.
                api = UffdioApi {
                    api: UFFD_API,
                    features: UFFD_FEATURE_WP_ASYNC,
                    ioctls: 0,
                };
                // SAFETY: Re-issuing `UFFDIO_API` after failed handshake on the same fresh fd.
                rc = unsafe { libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api as *mut UffdioApi) };
            }
        }
        if rc != 0 {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            return Err(PalError::Unsupported {
                feature: "UFFD_FEATURE_WP_ASYNC",
                reason: format!("UFFDIO_API handshake failed (errno={code})"),
            });
        }
        if (api.features & UFFD_FEATURE_WP_ASYNC) == 0 {
            return Err(PalError::Unsupported {
                feature: "UFFD_FEATURE_WP_ASYNC",
                reason: "kernel did not negotiate UFFD_FEATURE_WP_ASYNC".to_string(),
            });
        }

        Ok(Self {
            uffd,
            pagemap,
            features: api.features,
        })
    }

    /// Returns the negotiated `UFFD_FEATURE_*` bitmask.
    #[inline]
    pub const fn negotiated_features(&self) -> u64 {
        self.features
    }

    /// Returns `true` if `UFFD_FEATURE_WP_HUGETLBFS_SHMEM` (`memfd_create` / `MEM_MAPPED`) is active.
    #[inline]
    pub const fn supports_shmem(&self) -> bool {
        (self.features & UFFD_FEATURE_WP_HUGETLBFS_SHMEM) != 0
    }

    /// Registers `[start_va, start_va + byte_len)` with `UFFDIO_REGISTER_MODE_WP`.
    pub fn register_range(&self, start_va: usize, byte_len: usize) -> Result<(), PalError> {
        validate_page_range("uffd register", start_va, byte_len)?;
        let mut reg = UffdioRegister {
            range: UffdioRange {
                start: start_va as u64,
                len: byte_len as u64,
            },
            mode: UFFDIO_REGISTER_MODE_WP,
            ioctls: 0,
        };
        // SAFETY: `self.uffd` is an initialized userfaultfd and `reg` holds a valid page-aligned range.
        let rc = unsafe {
            libc::ioctl(
                self.uffd.as_raw_fd(),
                UFFDIO_REGISTER,
                &mut reg as *mut UffdioRegister,
            )
        };
        if rc != 0 {
            return Err(PalError::from_io(
                "ioctl(UFFDIO_REGISTER)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    /// Unregisters `[start_va, start_va + byte_len)` from this userfaultfd.
    pub fn unregister_range(&self, start_va: usize, byte_len: usize) -> Result<(), PalError> {
        validate_page_range("uffd unregister", start_va, byte_len)?;
        let mut range = UffdioRange {
            start: start_va as u64,
            len: byte_len as u64,
        };
        // SAFETY: `self.uffd` is an initialized userfaultfd and `range` is page-aligned.
        let rc = unsafe {
            libc::ioctl(
                self.uffd.as_raw_fd(),
                UFFDIO_UNREGISTER,
                &mut range as *mut UffdioRange,
            )
        };
        if rc != 0 {
            return Err(PalError::from_io(
                "ioctl(UFFDIO_UNREGISTER)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    /// Arms (`protect = true`) or disarms (`protect = false`) write-protection on
    /// `[start_va, start_va + byte_len)` via `UFFDIO_WRITEPROTECT`.
    pub fn write_protect(
        &self,
        start_va: usize,
        byte_len: usize,
        protect: bool,
    ) -> Result<(), PalError> {
        validate_page_range("uffd write_protect", start_va, byte_len)?;
        let mut wp = UffdioWriteProtect {
            range: UffdioRange {
                start: start_va as u64,
                len: byte_len as u64,
            },
            mode: if protect {
                UFFDIO_WRITEPROTECT_MODE_WP
            } else {
                0
            },
        };
        // SAFETY: `self.uffd` is initialized and `[start_va, start_va + byte_len)` is WP-registered.
        let rc = unsafe {
            libc::ioctl(
                self.uffd.as_raw_fd(),
                UFFDIO_WRITEPROTECT,
                &mut wp as *mut UffdioWriteProtect,
            )
        };
        if rc != 0 {
            return Err(PalError::from_io(
                "ioctl(UFFDIO_WRITEPROTECT)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    /// Atomically harvests dirty pages in `[start_va, start_va + byte_len)` using `PAGEMAP_SCAN`
    /// (`PM_SCAN_CHECK_WPASYNC | PM_SCAN_WP_MATCHING` when `rearm_wp` is `true`), appending
    /// deduplicated 64 KiB-aligned page VAs to `out_64k_pages`.
    ///
    /// Returns the count of newly appended 64 KiB dirty pages.
    pub fn harvest_dirty_pages(
        &self,
        start_va: usize,
        byte_len: usize,
        rearm_wp: bool,
        out_64k_pages: &mut Vec<u64>,
    ) -> Result<usize, PalError> {
        validate_page_range("pagemap_scan", start_va, byte_len)?;
        let end_va = (start_va as u64)
            .checked_add(byte_len as u64)
            .ok_or(PalError::InvalidArgument {
                detail: "pagemap_scan range overflow",
            })?;

        let flags = if rearm_wp {
            PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC
        } else {
            PM_SCAN_CHECK_WPASYNC
        };

        let mut total_pages = 0usize;
        let mut cursor = start_va as u64;
        let mut regions = [PageRegion::default(); 256];

        while cursor < end_va {
            let mut arg = PmScanArg {
                size: core::mem::size_of::<PmScanArg>() as u64,
                flags,
                start: cursor,
                end: end_va,
                walk_end: 0,
                vec: regions.as_mut_ptr() as usize as u64,
                vec_len: regions.len() as u64,
                max_pages: 0,
                category_inverted: 0,
                category_mask: PAGE_IS_WRITTEN,
                category_anyof_mask: 0,
                return_mask: PAGE_IS_WRITTEN,
            };
            // SAFETY: `self.pagemap` is open `/proc/self/pagemap`, `regions` is writable for `vec_len` entries.
            let count = unsafe {
                libc::ioctl(
                    self.pagemap.as_raw_fd(),
                    PAGEMAP_SCAN,
                    &mut arg as *mut PmScanArg,
                )
            };
            if count < 0 {
                return Err(PalError::from_io(
                    "ioctl(PAGEMAP_SCAN)",
                    std::io::Error::last_os_error(),
                ));
            }
            let n = (count as usize).min(regions.len());
            total_pages += decode_pagemap_regions_to_64k_pages(&regions[..n], out_64k_pages);
            if arg.walk_end <= cursor || arg.walk_end >= end_va {
                break;
            }
            cursor = arg.walk_end;
        }
        Ok(total_pages)
    }
}

fn validate_page_range(what: &'static str, start_va: usize, byte_len: usize) -> Result<(), PalError> {
    if start_va == 0 {
        return Err(PalError::InvalidArgument {
            detail: "start_va must be non-zero",
        });
    }
    if byte_len == 0 {
        return Err(PalError::InvalidArgument {
            detail: "byte_len must be non-zero",
        });
    }
    if !(start_va as u64).is_multiple_of(4096) || !(byte_len as u64).is_multiple_of(4096) {
        return Err(PalError::Unaligned {
            what,
            value: (start_va | byte_len) as u64,
            alignment: 4096,
        });
    }
    if start_va.checked_add(byte_len).is_none() {
        return Err(PalError::InvalidArgument {
            detail: "page range overflows virtual address space",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_regions_coalesces_4k_spans_to_unique_64k_pages() {
        let base = 0x2_0000_0000u64;
        let regions = [
            PageRegion {
                start: base + 0x1000,
                end: base + 0x3000,
                categories: PAGE_IS_WRITTEN,
            },
            PageRegion {
                start: base + 0x8000,
                end: base + 0x12000, // crosses into second 64 KiB page
                categories: PAGE_IS_WRITTEN,
            },
            PageRegion {
                start: base + 0x30000,
                end: base + 0x30000, // empty span ignored
                categories: PAGE_IS_WRITTEN,
            },
            PageRegion {
                start: base + 0x40000,
                end: base + 0x60000, // two full 64 KiB pages
                categories: PAGE_IS_WRITTEN,
            },
        ];
        let mut out = Vec::new();
        let added = decode_pagemap_regions_to_64k_pages(&regions, &mut out);
        assert_eq!(added, 4);
        assert_eq!(
            out,
            vec![base, base + 0x1_0000, base + 0x4_0000, base + 0x5_0000]
        );
    }
}

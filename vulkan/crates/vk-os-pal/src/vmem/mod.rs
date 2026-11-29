//! Unified 64 KiB aliased virtual memory PAL (`VirtualMemoryPal` + `HostVirtualMemory`).
//!
//! Provides a single cross-platform abstraction over:
//! - Linux (`cfg(target_os = "linux")`): `memfd_create("leonida-xmem", MFD_CLOEXEC)` +
//!   `ftruncate` + 64 KiB-aligned `mmap(MAP_SHARED | MAP_FIXED)` aliasing + `mprotect` +
//!   `madvise(MADV_DONTNEED)` + `fallocate(FALLOC_FL_PUNCH_HOLE)`.
//! - Windows (`cfg(windows)`): dynamically loaded `VirtualAlloc2` / `MapViewOfFile3` /
//!   `UnmapViewOfFile2` (with clean `VirtualAlloc` / `MapViewOfFileEx` / `UnmapViewOfFile`
//!   fallback), `CreateFileMappingW`, `VirtualQuery` + `VirtualProtect`, and `DiscardVirtualMemory`.

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(windows)]
pub mod windows;

use std::sync::Arc;

use vk_memory::{MemoryError, SectionView};

use crate::error::PalError;

/// Mandatory 64 KiB virtual-memory allocation and aliasing granularity matching console / Win32.
pub const PAGE_GRANULARITY: usize = 65_536;

/// OS-agnostic page protection flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PageProt {
    /// Neither readable, writable, nor executable (`PROT_NONE` / `PAGE_NOACCESS`).
    NoAccess,
    /// Readable only (`PROT_READ` / `PAGE_READONLY`).
    ReadOnly,
    /// Readable and writable (`PROT_READ | PROT_WRITE` / `PAGE_READWRITE`).
    ReadWrite,
    /// Readable and executable (`PROT_READ | PROT_EXEC` / `PAGE_EXECUTE_READ`).
    ExecuteRead,
    /// Readable, writable, and executable (`PROT_READ | PROT_WRITE | PROT_EXEC` / `PAGE_EXECUTE_READWRITE`).
    ExecuteReadWrite,
}

impl PageProt {
    /// Returns `true` if this protection grants execute permission.
    #[inline]
    pub const fn is_exec(self) -> bool {
        matches!(self, Self::ExecuteRead | Self::ExecuteReadWrite)
    }

    /// Returns `true` if this protection grants write permission.
    #[inline]
    pub const fn is_writable(self) -> bool {
        matches!(self, Self::ReadWrite | Self::ExecuteReadWrite)
    }

    /// Returns `true` if this protection grants read permission.
    #[inline]
    pub const fn is_readable(self) -> bool {
        !matches!(self, Self::NoAccess)
    }

    /// Returns the read-only counterpart preserving the execute bit.
    #[inline]
    pub const fn to_read_only(self) -> Self {
        if self.is_exec() {
            Self::ExecuteRead
        } else {
            Self::ReadOnly
        }
    }

    /// Returns the read-write counterpart preserving the execute bit.
    #[inline]
    pub const fn to_read_write(self) -> Self {
        if self.is_exec() {
            Self::ExecuteReadWrite
        } else {
            Self::ReadWrite
        }
    }
}

/// Reserved 64 KiB-aligned virtual address range placeholder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlaceholderHandle {
    /// 64 KiB-aligned starting virtual address.
    pub base_va: usize,
    /// 64 KiB-multiple byte length.
    pub byte_len: usize,
}

impl PlaceholderHandle {
    /// Returns the checked exclusive end virtual address (`base_va.checked_add(byte_len)`).
    #[inline]
    pub const fn checked_end_va(self) -> Option<usize> {
        self.base_va.checked_add(self.byte_len)
    }

    /// Returns the saturating exclusive end virtual address (`base_va.saturating_add(byte_len)`).
    #[inline]
    pub const fn end_va(self) -> usize {
        self.base_va.saturating_add(self.byte_len)
    }
}

/// Active view of a physical [`SectionBacking`] mapped at a 64 KiB-aligned virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MappedView {
    /// 64 KiB-aligned starting virtual address of this view.
    pub base_va: usize,
    /// 64 KiB-multiple byte length of this view.
    pub byte_len: usize,
    /// Initial protection of this view.
    pub prot: PageProt,
}

/// Validates that `value` is a 64 KiB multiple.
#[inline]
pub(crate) fn check_granularity(what: &'static str, value: u64) -> Result<(), PalError> {
    if !value.is_multiple_of(PAGE_GRANULARITY as u64) {
        return Err(PalError::Unaligned {
            what,
            value,
            alignment: PAGE_GRANULARITY as u64,
        });
    }
    Ok(())
}

/// Validates that `byte_len` is non-zero and 64 KiB-aligned.
#[inline]
pub(crate) fn check_nonzero_granularity(
    what: &'static str,
    byte_len: usize,
) -> Result<(), PalError> {
    if byte_len == 0 {
        return Err(PalError::InvalidArgument {
            detail: "byte_len must be non-zero",
        });
    }
    check_granularity(what, byte_len as u64)
}

/// Validates that `[va, va + byte_len)` is non-null, 64 KiB-aligned, non-empty, and does not
/// overflow `usize`. Returns the exclusive end address `va + byte_len`.
#[inline]
pub(crate) fn check_va_range(
    what: &'static str,
    va: usize,
    byte_len: usize,
) -> Result<usize, PalError> {
    if va == 0 {
        return Err(PalError::InvalidArgument {
            detail: "virtual address must be non-zero",
        });
    }
    check_granularity(what, va as u64)?;
    check_nonzero_granularity("byte_len", byte_len)?;
    va.checked_add(byte_len).ok_or(PalError::InvalidArgument {
        detail: "virtual address range overflow",
    })
}

#[cfg(target_os = "linux")]
pub use linux::{HostVirtualMemory, SectionBacking};
#[cfg(windows)]
pub use windows::{HostVirtualMemory, SectionBacking};

/// Unified 64 KiB-granularity virtual memory & multi-VA section aliasing trait.
///
/// Implementations guarantee:
/// - All placeholder reservations, section sizes, offsets, and mapped views are strictly
///   64 KiB-aligned (`PAGE_GRANULARITY`).
/// - The same [`SectionBacking`] can be mapped simultaneously at multiple disjoint 64 KiB-aligned
///   virtual addresses (`map_section_view`), with immediate cache-coherent visibility of writes
///   across all aliases and independent per-alias page protection (`protect_range`).
/// - Every method that mutates, protects, discards, or unmaps an arbitrary caller-supplied raw
///   virtual address range is `unsafe fn` so safe Rust cannot corrupt unrelated process memory.
pub trait VirtualMemoryPal: Send + Sync {
    /// Reserves a 64 KiB-aligned virtual address placeholder of `byte_len` bytes.
    ///
    /// If `hint_va` is `Some(va)`, it must be 64 KiB-aligned and `va + byte_len` must not overflow;
    /// the OS attempts non-clobbering placement at `va` and falls back to an OS-chosen 64 KiB VA.
    fn reserve_placeholder(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
    ) -> Result<PlaceholderHandle, PalError>;

    /// Splits a placeholder `[base_va, base_va + total_len)` into two contiguous placeholders:
    /// `[base_va, base_va + first_len)` and `[base_va + first_len, base_va + total_len)`.
    ///
    /// # Safety
    /// `[base_va, base_va + total_len)` must be a live, exclusively owned placeholder reserved
    /// via [`Self::reserve_placeholder`].
    unsafe fn split_placeholder(
        &self,
        base_va: usize,
        first_len: usize,
        total_len: usize,
    ) -> Result<(PlaceholderHandle, PlaceholderHandle), PalError>;

    /// Coalesces adjacent placeholders spanning `[base_va, base_va + total_len)` into one.
    ///
    /// # Safety
    /// `[base_va, base_va + total_len)` must consist solely of adjacent, exclusively owned
    /// unmapped placeholders.
    unsafe fn coalesce_placeholders(
        &self,
        base_va: usize,
        total_len: usize,
    ) -> Result<PlaceholderHandle, PalError>;

    /// Releases a previously reserved placeholder `[base_va, base_va + byte_len)`.
    ///
    /// # Safety
    /// `[base_va, base_va + byte_len)` must be a live, exclusively owned placeholder with no
    /// remaining active references or mapped views.
    unsafe fn release_placeholder(&self, base_va: usize, byte_len: usize) -> Result<(), PalError>;

    /// Allocates a 64 KiB-backed physical memory section of `byte_len` bytes.
    fn create_section(&self, byte_len: usize) -> Result<SectionBacking, PalError>;

    /// Maps `[section_offset, section_offset + byte_len)` of `section` at `target_va`
    /// (replacing a previously reserved placeholder of matching size).
    ///
    /// # Safety
    /// `[target_va, target_va + byte_len)` must be a live, exclusively owned placeholder (not
    /// arbitrary host/stack/allocator memory) with no active Rust references aliasing it.
    unsafe fn map_section_view(
        &self,
        section: &SectionBacking,
        section_offset: u64,
        target_va: usize,
        byte_len: usize,
        prot: PageProt,
    ) -> Result<MappedView, PalError>;

    /// Unmaps a previously mapped section view at `[base_va, base_va + byte_len)`.
    ///
    /// When `preserve_placeholder` is `true`, the virtual address range atomically reverts to a
    /// `NoAccess` placeholder so it can be remapped without racing other allocators.
    ///
    /// # Safety
    /// `[base_va, base_va + byte_len)` must be an active mapped view created by
    /// [`Self::map_section_view`] with no live Rust references or concurrent unprotected accesses.
    unsafe fn unmap_view(
        &self,
        base_va: usize,
        byte_len: usize,
        preserve_placeholder: bool,
    ) -> Result<(), PalError>;

    /// Updates page protection on `[va, va + byte_len)` to `prot`.
    ///
    /// Returns `Ok(Some(prev_prot))` on OSes that report the prior protection (Windows) or
    /// `Ok(None)` when the kernel does not return the previous protection (Linux `mprotect`).
    ///
    /// # Safety
    /// `[va, va + byte_len)` must be a live mapped/committed region owned by the caller; removing
    /// read/write access must not violate any live Rust reference invariants.
    unsafe fn protect_range(
        &self,
        va: usize,
        byte_len: usize,
        prot: PageProt,
    ) -> Result<Option<PageProt>, PalError>;

    /// Allocates and commits a 64 KiB-aligned private memory region (`MAP_PRIVATE` / `MEM_PRIVATE`).
    ///
    /// When `write_watch` is `true`, requests kernel write-watch tracking where supported
    /// (`MEM_WRITE_WATCH` on Windows; on Linux write tracking is attached separately via
    /// [`crate::watch::UffdPagemapWatcher`] or [`crate::watch::SigsegvGuard`]).
    fn commit_private(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
        prot: PageProt,
        write_watch: bool,
    ) -> Result<usize, PalError>;

    /// Decommits backing physical pages in `[va, va + byte_len)` while retaining the VA range
    /// as inaccessible (`NoAccess`).
    ///
    /// # Safety
    /// `[va, va + byte_len)` must be a live private allocation owned by the caller with no active
    /// Rust references into it.
    unsafe fn decommit(&self, va: usize, byte_len: usize) -> Result<(), PalError>;

    /// Discards the contents of committed pages in `[va, va + byte_len)` while keeping the
    /// range accessible (`MADV_DONTNEED` / `DiscardVirtualMemory`).
    ///
    /// # Safety
    /// `[va, va + byte_len)` must be a live committed region owned by the caller with no active
    /// Rust references assuming contents are preserved.
    unsafe fn discard_pages(&self, va: usize, byte_len: usize) -> Result<(), PalError>;

    /// Releases a private allocation created by [`Self::commit_private`].
    ///
    /// # Safety
    /// `[va, va + byte_len)` must be the exact live allocation returned by [`Self::commit_private`]
    /// with no remaining references.
    unsafe fn release_private(&self, va: usize, byte_len: usize) -> Result<(), PalError>;
}

/// Maps a 64 KiB slice of a [`SectionBacking`] into an always-readable [`vk_memory::SectionView`]
/// suitable for `AddressSpace::allocate_physical_frame` / `allocate_guest_page`.
pub fn map_section_shadow_view(
    section: &SectionBacking,
    section_offset: u64,
    byte_len: usize,
) -> Result<Arc<SectionView>, MemoryError> {
    section.map_shadow_section_view(section_offset, byte_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_prot_helpers() {
        assert!(!PageProt::NoAccess.is_readable());
        assert!(!PageProt::NoAccess.is_writable());
        assert!(!PageProt::NoAccess.is_exec());

        assert!(PageProt::ReadOnly.is_readable());
        assert!(!PageProt::ReadOnly.is_writable());
        assert_eq!(PageProt::ReadOnly.to_read_write(), PageProt::ReadWrite);

        assert!(PageProt::ExecuteReadWrite.is_exec());
        assert!(PageProt::ExecuteReadWrite.is_writable());
        assert_eq!(
            PageProt::ExecuteReadWrite.to_read_only(),
            PageProt::ExecuteRead
        );
        assert_eq!(
            PageProt::ExecuteRead.to_read_write(),
            PageProt::ExecuteReadWrite
        );
    }

    #[test]
    fn granularity_and_va_range_checks_reject_unaligned_zero_and_overflow() {
        assert!(check_granularity("va", 0).is_ok());
        assert!(check_granularity("va", PAGE_GRANULARITY as u64).is_ok());
        assert!(check_granularity("va", 4096).is_err());
        assert!(check_nonzero_granularity("len", 0).is_err());
        assert!(check_nonzero_granularity("len", PAGE_GRANULARITY).is_ok());

        assert!(check_va_range("va", 0, PAGE_GRANULARITY).is_err());
        assert!(check_va_range("va", usize::MAX - PAGE_GRANULARITY + 1, 2 * PAGE_GRANULARITY).is_err());
        assert_eq!(
            check_va_range("va", 0x10_0000, PAGE_GRANULARITY).unwrap(),
            0x11_0000
        );
        let overflow_ph = PlaceholderHandle {
            base_va: usize::MAX - PAGE_GRANULARITY + 1,
            byte_len: 2 * PAGE_GRANULARITY,
        };
        assert_eq!(overflow_ph.checked_end_va(), None);
        assert_eq!(overflow_ph.end_va(), usize::MAX);
    }
}

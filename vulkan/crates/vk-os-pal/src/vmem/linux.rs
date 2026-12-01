//! Linux 64 KiB aliased virtual memory implementation backed by `memfd_create`, `mmap`,
//! `mprotect`, `madvise(MADV_DONTNEED)`, and `fallocate(FALLOC_FL_PUNCH_HOLE)`.

use std::ffi::CStr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use vk_memory::{MemoryError, PAGE_SIZE_USIZE, SectionView};

use crate::error::PalError;
use crate::vmem::{
    MappedView, PAGE_GRANULARITY, PageProt, PlaceholderHandle, VirtualMemoryPal, check_granularity,
    check_nonzero_granularity, check_va_range,
};

const MEMFD_NAME: &CStr = c"leonida-xmem";

/// Converts [`PageProt`] to Linux `PROT_*` bitmask.
#[inline]
pub(crate) const fn prot_to_linux(prot: PageProt) -> libc::c_int {
    match prot {
        PageProt::NoAccess => libc::PROT_NONE,
        PageProt::ReadOnly => libc::PROT_READ,
        PageProt::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
        PageProt::ExecuteRead => libc::PROT_READ | libc::PROT_EXEC,
        PageProt::ExecuteReadWrite => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
    }
}

/// Async-signal-safe raw `mprotect` restore strictly for `SIGSEGV` fault handlers.
///
/// Performs zero heap allocations, zero locks, and zero error formatting.
#[inline]
pub(crate) fn mprotect_rw_async_signal_safe(va: u64, byte_len: u64, orig_exec: bool) -> bool {
    let prot = if orig_exec {
        libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
    } else {
        libc::PROT_READ | libc::PROT_WRITE
    };
    // SAFETY: Caller verified `[va, va + byte_len)` is a live 64 KiB-aligned guest mapping
    // under the Level 6 stripe lock. `mprotect(2)` is POSIX async-signal-safe.
    unsafe { libc::mprotect(va as usize as *mut libc::c_void, byte_len as usize, prot) == 0 }
}

/// Keepalive guard unmapping an internal linear shadow mapping when the owning [`SectionView`]
/// is dropped.
struct MmapShadowKeepalive {
    ptr: NonNull<u8>,
    byte_len: usize,
}

// SAFETY: `MmapShadowKeepalive` owns a distinct OS virtual mapping that can be unmapped from any thread.
unsafe impl Send for MmapShadowKeepalive {}
// SAFETY: `MmapShadowKeepalive` only unmaps in `Drop` when the last `Arc<SectionView>` is released.
unsafe impl Sync for MmapShadowKeepalive {}

impl Drop for MmapShadowKeepalive {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `byte_len` were returned by a successful `mmap` in
        // `SectionBacking::map_shadow_section_view` and are unmapped exactly once here.
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.byte_len);
        }
    }
}

/// Physical 64 KiB-backed memory section implemented over an anonymous Linux `memfd_create` file.
#[derive(Debug)]
pub struct SectionBacking {
    fd: OwnedFd,
    byte_len: usize,
}

impl SectionBacking {
    /// Creates a new `byte_len`-byte anonymous `memfd_create("leonida-xmem", MFD_CLOEXEC)` section.
    pub fn try_new(byte_len: usize) -> Result<Self, PalError> {
        check_nonzero_granularity("section byte_len", byte_len)?;
        let len_off = libc::off_t::try_from(byte_len).map_err(|_| PalError::InvalidArgument {
            detail: "section byte_len exceeds off_t range",
        })?;
        // SAFETY: `MEMFD_NAME` is a valid NUL-terminated C string; `MFD_CLOEXEC` is a valid flag.
        let raw_fd = unsafe { libc::memfd_create(MEMFD_NAME.as_ptr(), libc::MFD_CLOEXEC) };
        if raw_fd < 0 {
            return Err(PalError::from_io(
                "memfd_create",
                std::io::Error::last_os_error(),
            ));
        }
        // SAFETY: `raw_fd >= 0` is a freshly created owned file descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        // SAFETY: `fd` is a valid memfd descriptor and `len_off` was range-checked above.
        let rc = unsafe { libc::ftruncate(fd.as_raw_fd(), len_off) };
        if rc != 0 {
            return Err(PalError::from_io(
                "ftruncate(memfd)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(Self { fd, byte_len })
    }

    /// Returns the total byte length of this physical section (always a 64 KiB multiple).
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns the underlying raw `memfd` file descriptor.
    #[inline]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Releases physical backing RAM for `[offset, offset + byte_len)` back to the kernel via
    /// `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)` while keeping the section size intact.
    pub fn punch_hole(&self, offset: u64, byte_len: usize) -> Result<(), PalError> {
        check_granularity("punch_hole offset", offset)?;
        check_nonzero_granularity("punch_hole byte_len", byte_len)?;
        let end = offset
            .checked_add(byte_len as u64)
            .ok_or(PalError::InvalidArgument {
                detail: "punch_hole range overflow",
            })?;
        if end > self.byte_len as u64 {
            return Err(PalError::InvalidArgument {
                detail: "punch_hole range exceeds section length",
            });
        }
        let off = libc::off_t::try_from(offset).map_err(|_| PalError::InvalidArgument {
            detail: "punch_hole offset exceeds off_t range",
        })?;
        let len = libc::off_t::try_from(byte_len).map_err(|_| PalError::InvalidArgument {
            detail: "punch_hole byte_len exceeds off_t range",
        })?;
        // SAFETY: `self.fd` is an open memfd and `[off, off + len)` is in bounds.
        let rc = unsafe {
            libc::fallocate(
                self.fd.as_raw_fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                off,
                len,
            )
        };
        if rc != 0 {
            return Err(PalError::from_io(
                "fallocate(FALLOC_FL_PUNCH_HOLE)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    /// Creates an always-readable, never-guarded internal [`vk_memory::SectionView`] mapped
    /// directly onto `[section_offset, section_offset + byte_len)` of this `memfd`.
    pub fn map_shadow_section_view(
        &self,
        section_offset: u64,
        byte_len: usize,
    ) -> Result<Arc<SectionView>, MemoryError> {
        if byte_len < PAGE_SIZE_USIZE
            || !byte_len.is_multiple_of(PAGE_GRANULARITY)
            || !section_offset.is_multiple_of(PAGE_GRANULARITY as u64)
        {
            return Err(MemoryError::Unaligned {
                value: section_offset | byte_len as u64,
                alignment: PAGE_GRANULARITY as u64,
            });
        }
        let end = section_offset
            .checked_add(byte_len as u64)
            .ok_or(MemoryError::RangeOutOfBounds {
                offset: section_offset as usize,
                len: byte_len,
                limit: self.byte_len,
            })?;
        if end > self.byte_len as u64 {
            return Err(MemoryError::RangeOutOfBounds {
                offset: section_offset as usize,
                len: byte_len,
                limit: self.byte_len,
            });
        }

        // SAFETY: Mapping a validated in-bounds `memfd` slice with `MAP_SHARED` and `PROT_READ | PROT_WRITE`.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                byte_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.fd.as_raw_fd(),
                section_offset as libc::off_t,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(MemoryError::OutOfMemory("mmap(shadow_section_view)"));
        }
        let Some(ptr) = NonNull::new(raw.cast::<u8>()) else {
            return Err(MemoryError::OutOfMemory("mmap(shadow_section_view) null"));
        };
        let keepalive = Box::new(MmapShadowKeepalive { ptr, byte_len });
        // SAFETY: `ptr` is a valid RW mapping of `byte_len >= 64 KiB` kept alive by `keepalive`,
        // and `SectionView` exclusively accesses it via atomic loads/stores.
        unsafe { SectionView::from_external(ptr, byte_len, Some(keepalive)) }
    }
}

/// Reserves or commits an anonymous mapping aligned to `align` (power of two `>= 64 KiB`) via
/// over-allocation and trimming of leading/trailing 4 KiB slack pages.
fn mmap_aligned(
    hint_va: Option<usize>,
    byte_len: usize,
    align: usize,
    prot: libc::c_int,
    extra_flags: libc::c_int,
) -> Result<usize, PalError> {
    check_nonzero_granularity("byte_len", byte_len)?;
    if !align.is_power_of_two() || align < PAGE_GRANULARITY {
        return Err(PalError::InvalidArgument {
            detail: "alignment must be a power of two >= 64 KiB",
        });
    }
    if let Some(hint) = hint_va {
        let _ = check_va_range("hint_va", hint, byte_len)?;
        if hint.is_multiple_of(align) {
            // SAFETY: `MAP_FIXED_NOREPLACE` fails cleanly with `EEXIST` rather than clobbering
            // any existing mapping; `hint` and `byte_len` are validated aligned.
            let fixed = unsafe {
                libc::mmap(
                    hint as *mut libc::c_void,
                    byte_len,
                    prot,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE | extra_flags,
                    -1,
                    0,
                )
            };
            if fixed != libc::MAP_FAILED {
                let addr = fixed as usize;
                if addr == hint {
                    return Ok(addr);
                }
                // SAFETY: Kernel returned a non-matching address; unmap before falling back.
                unsafe {
                    let _ = libc::munmap(fixed, byte_len);
                }
            }
        }
    }

    // Over-allocate by `align` so we can always carve an exact `align`-aligned subrange.
    let alloc_len = byte_len
        .checked_add(align)
        .ok_or(PalError::InvalidArgument {
            detail: "byte_len overflow adding alignment slack",
        })?;
    let hint_ptr = hint_va.map_or(ptr::null_mut(), |va| va as *mut libc::c_void);
    // SAFETY: Anonymous private mapping of `alloc_len` bytes with no `MAP_FIXED` clobbering.
    let raw = unsafe {
        libc::mmap(
            hint_ptr,
            alloc_len,
            prot,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | extra_flags,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(PalError::from_io("mmap", std::io::Error::last_os_error()));
    }

    let raw_addr = raw as usize;
    let aligned_addr = (raw_addr + (align - 1)) & !(align - 1);
    let prefix_len = aligned_addr - raw_addr;
    let suffix_addr = aligned_addr + byte_len;
    let suffix_len = (raw_addr + alloc_len) - suffix_addr;

    if prefix_len > 0 {
        // SAFETY: `[raw_addr, raw_addr + prefix_len)` is the unused page-aligned prefix of `raw`.
        unsafe {
            let _ = libc::munmap(raw_addr as *mut libc::c_void, prefix_len);
        }
    }
    if suffix_len > 0 {
        // SAFETY: `[suffix_addr, suffix_addr + suffix_len)` is the unused page-aligned suffix of `raw`.
        unsafe {
            let _ = libc::munmap(suffix_addr as *mut libc::c_void, suffix_len);
        }
    }
    Ok(aligned_addr)
}

fn mmap_aligned_64k(
    hint_va: Option<usize>,
    byte_len: usize,
    prot: libc::c_int,
    extra_flags: libc::c_int,
) -> Result<usize, PalError> {
    mmap_aligned(hint_va, byte_len, PAGE_GRANULARITY, prot, extra_flags)
}

/// Native Linux implementation of [`VirtualMemoryPal`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostVirtualMemory;

impl HostVirtualMemory {
    /// Creates a new Linux virtual memory PAL handle.
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Reserves an unbacked `PROT_NONE` placeholder aligned to `align` (power of two `>= 64 KiB`,
    /// e.g. `2 MiB` for large-page Xbox reservations).
    pub fn reserve_placeholder_aligned(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
        align: usize,
    ) -> Result<PlaceholderHandle, PalError> {
        let base_va = mmap_aligned(hint_va, byte_len, align, libc::PROT_NONE, libc::MAP_NORESERVE)?;
        // SAFETY: `base_va..base_va + byte_len` was just mapped; `MADV_DONTDUMP` excludes
        // multi-GiB sparse guest reservations from kernel core dumps (best-effort advisory).
        unsafe {
            let _ = libc::madvise(base_va as *mut libc::c_void, byte_len, libc::MADV_DONTDUMP);
        }
        Ok(PlaceholderHandle { base_va, byte_len })
    }
}

impl VirtualMemoryPal for HostVirtualMemory {
    fn reserve_placeholder(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
    ) -> Result<PlaceholderHandle, PalError> {
        let base_va = mmap_aligned_64k(hint_va, byte_len, libc::PROT_NONE, libc::MAP_NORESERVE)?;
        // SAFETY: `base_va..base_va + byte_len` was just mapped; `MADV_DONTDUMP` excludes
        // multi-GiB sparse guest reservations from kernel core dumps (best-effort advisory).
        unsafe {
            let _ = libc::madvise(base_va as *mut libc::c_void, byte_len, libc::MADV_DONTDUMP);
        }
        Ok(PlaceholderHandle { base_va, byte_len })
    }

    unsafe fn split_placeholder(
        &self,
        base_va: usize,
        first_len: usize,
        total_len: usize,
    ) -> Result<(PlaceholderHandle, PlaceholderHandle), PalError> {
        let _ = check_va_range("base_va", base_va, total_len)?;
        check_nonzero_granularity("first_len", first_len)?;
        if first_len >= total_len {
            return Err(PalError::InvalidArgument {
                detail: "first_len must be strictly less than total_len",
            });
        }
        let second_base = base_va
            .checked_add(first_len)
            .ok_or(PalError::InvalidArgument {
                detail: "placeholder split address overflow",
            })?;
        // On Linux, `mmap(MAP_FIXED)` replaces any subrange atomically without VMA placeholder splits.
        Ok((
            PlaceholderHandle {
                base_va,
                byte_len: first_len,
            },
            PlaceholderHandle {
                base_va: second_base,
                byte_len: total_len - first_len,
            },
        ))
    }

    unsafe fn coalesce_placeholders(
        &self,
        base_va: usize,
        total_len: usize,
    ) -> Result<PlaceholderHandle, PalError> {
        let _ = check_va_range("base_va", base_va, total_len)?;
        // Linux merges adjacent compatible `PROT_NONE` VMAs automatically in kernel `vma_merge`.
        Ok(PlaceholderHandle {
            base_va,
            byte_len: total_len,
        })
    }

    unsafe fn release_placeholder(&self, base_va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("base_va", base_va, byte_len)?;
        // SAFETY: Caller guarantees `[base_va, base_va + byte_len)` is an exclusively owned placeholder.
        let rc = unsafe { libc::munmap(base_va as *mut libc::c_void, byte_len) };
        if rc != 0 {
            return Err(PalError::from_io(
                "munmap(placeholder)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    fn create_section(&self, byte_len: usize) -> Result<SectionBacking, PalError> {
        SectionBacking::try_new(byte_len)
    }

    unsafe fn map_section_view(
        &self,
        section: &SectionBacking,
        section_offset: u64,
        target_va: usize,
        byte_len: usize,
        prot: PageProt,
    ) -> Result<MappedView, PalError> {
        check_granularity("section_offset", section_offset)?;
        let _ = check_va_range("target_va", target_va, byte_len)?;
        let end = section_offset
            .checked_add(byte_len as u64)
            .ok_or(PalError::InvalidArgument {
                detail: "section range overflow",
            })?;
        if end > section.byte_len() as u64 {
            return Err(PalError::InvalidArgument {
                detail: "section view exceeds section byte_len",
            });
        }
        let off = libc::off_t::try_from(section_offset).map_err(|_| PalError::InvalidArgument {
            detail: "section_offset exceeds off_t range",
        })?;

        // SAFETY: Caller guarantees `[target_va, target_va + byte_len)` is an exclusively owned
        // placeholder; `MAP_SHARED | MAP_FIXED` atomically maps `section.as_raw_fd()` there.
        let mapped = unsafe {
            libc::mmap(
                target_va as *mut libc::c_void,
                byte_len,
                prot_to_linux(prot),
                libc::MAP_SHARED | libc::MAP_FIXED,
                section.as_raw_fd(),
                off,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(PalError::from_io(
                "mmap(section_view)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(MappedView {
            base_va: mapped as usize,
            byte_len,
            prot,
        })
    }

    unsafe fn unmap_view(
        &self,
        base_va: usize,
        byte_len: usize,
        preserve_placeholder: bool,
    ) -> Result<(), PalError> {
        let _ = check_va_range("base_va", base_va, byte_len)?;
        if preserve_placeholder {
            // Atomically replace the mapped view with a `PROT_NONE` anonymous placeholder so no
            // concurrent allocator can steal `base_va` in a gap between `munmap` and `mmap`.
            // SAFETY: Caller guarantees `[base_va, base_va + byte_len)` is an active view owned by it.
            let res = unsafe {
                libc::mmap(
                    base_va as *mut libc::c_void,
                    byte_len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if res == libc::MAP_FAILED {
                return Err(PalError::from_io(
                    "mmap(unmap_preserve_placeholder)",
                    std::io::Error::last_os_error(),
                ));
            }
        } else {
            // SAFETY: Caller guarantees `[base_va, base_va + byte_len)` is an active view owned by it.
            let rc = unsafe { libc::munmap(base_va as *mut libc::c_void, byte_len) };
            if rc != 0 {
                return Err(PalError::from_io(
                    "munmap(section_view)",
                    std::io::Error::last_os_error(),
                ));
            }
        }
        Ok(())
    }

    unsafe fn protect_range(
        &self,
        va: usize,
        byte_len: usize,
        prot: PageProt,
    ) -> Result<Option<PageProt>, PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // SAFETY: Caller guarantees `[va, va + byte_len)` is a live mapped range owned by it.
        let rc = unsafe { libc::mprotect(va as *mut libc::c_void, byte_len, prot_to_linux(prot)) };
        if rc != 0 {
            return Err(PalError::from_io(
                "mprotect",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(None)
    }

    fn commit_private(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
        prot: PageProt,
        _write_watch: bool,
    ) -> Result<usize, PalError> {
        mmap_aligned_64k(hint_va, byte_len, prot_to_linux(prot), 0)
    }

    unsafe fn decommit(&self, va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // Set `PROT_NONE` BEFORE `MADV_DONTNEED` so concurrent accesses cannot re-fault pages
        // back into RAM between discard and unprotect.
        // SAFETY: Caller guarantees `[va, va + byte_len)` is a live private allocation owned by it.
        let rc_prot = unsafe { libc::mprotect(va as *mut libc::c_void, byte_len, libc::PROT_NONE) };
        if rc_prot != 0 {
            return Err(PalError::from_io(
                "mprotect(PROT_NONE)",
                std::io::Error::last_os_error(),
            ));
        }
        // SAFETY: `[va, va + byte_len)` is now inaccessible; discard backing physical pages.
        let rc_adv = unsafe { libc::madvise(va as *mut libc::c_void, byte_len, libc::MADV_DONTNEED) };
        if rc_adv != 0 {
            return Err(PalError::from_io(
                "madvise(MADV_DONTNEED)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    unsafe fn discard_pages(&self, va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // SAFETY: Caller guarantees `[va, va + byte_len)` is a live committed range owned by it.
        let rc = unsafe { libc::madvise(va as *mut libc::c_void, byte_len, libc::MADV_DONTNEED) };
        if rc != 0 {
            return Err(PalError::from_io(
                "madvise(MADV_DONTNEED)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }

    unsafe fn release_private(&self, va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // SAFETY: Caller guarantees `[va, va + byte_len)` was returned by `commit_private`.
        let rc = unsafe { libc::munmap(va as *mut libc::c_void, byte_len) };
        if rc != 0 {
            return Err(PalError::from_io(
                "munmap(private)",
                std::io::Error::last_os_error(),
            ));
        }
        Ok(())
    }
}

//! Windows 64 KiB aliased virtual memory implementation using dynamically loaded
//! `VirtualAlloc2` / `MapViewOfFile3` / `UnmapViewOfFile2` (with clean fallback to
//! `VirtualAlloc` / `MapViewOfFileEx` / `UnmapViewOfFile`), `CreateFileMappingW`,
//! `VirtualQuery` + `VirtualProtect`, and `DiscardVirtualMemory`.

use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::{self, NonNull};
use std::sync::{Arc, OnceLock};

use vk_memory::{MemoryError, PAGE_SIZE_USIZE, SectionView};
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::core::BOOL;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, DiscardVirtualMemory, FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE,
    MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT, MEM_EXTENDED_PARAMETER,
    MEM_EXTENDED_PARAMETER_0, MEM_EXTENDED_PARAMETER_1, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFileEx,
    MemExtendedParameterAddressRequirements, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, SEC_COMMIT,
    UNMAP_VIEW_OF_FILE_FLAGS, UnmapViewOfFile, VIRTUAL_ALLOCATION_TYPE, VirtualAlloc, VirtualFree,
    VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::error::PalError;
use crate::vmem::{
    MappedView, PAGE_GRANULARITY, PageProt, PlaceholderHandle, VirtualMemoryPal, check_granularity,
    check_nonzero_granularity, check_va_range,
};

/// `MEM_COALESCE_PLACEHOLDERS` (`0x0000_0001`) is not exported by `windows-sys 0.61.2`.
const MEM_COALESCE_PLACEHOLDERS_RAW: u32 = 0x0000_0001;
/// `MEM_WRITE_WATCH` (`0x0020_0000`) is not exported by `windows-sys 0.61.2`.
const MEM_WRITE_WATCH_RAW: u32 = 0x0020_0000;

type VirtualAlloc2Fn = unsafe extern "system" fn(
    process: HANDLE,
    base_address: *const c_void,
    size: usize,
    allocation_type: VIRTUAL_ALLOCATION_TYPE,
    page_protection: u32,
    extended_parameters: *mut MEM_EXTENDED_PARAMETER,
    parameter_count: u32,
) -> *mut c_void;

type MapViewOfFile3Fn = unsafe extern "system" fn(
    file_mapping: HANDLE,
    process: HANDLE,
    base_address: *const c_void,
    offset: u64,
    view_size: usize,
    allocation_type: VIRTUAL_ALLOCATION_TYPE,
    page_protection: u32,
    extended_parameters: *mut MEM_EXTENDED_PARAMETER,
    parameter_count: u32,
) -> MEMORY_MAPPED_VIEW_ADDRESS;

type UnmapViewOfFile2Fn = unsafe extern "system" fn(
    process: HANDLE,
    base_address: MEMORY_MAPPED_VIEW_ADDRESS,
    unmap_flags: UNMAP_VIEW_OF_FILE_FLAGS,
) -> BOOL;

/// Dynamically resolved Windows 10 1803+ placeholder APIs from `kernelbase.dll` so binaries never
/// hard-import `api-ms-win-core-memory-l1-1-{5,6}.dll` on older Windows / MinGW linkers.
struct DynamicMemoryApi {
    virtual_alloc2: Option<VirtualAlloc2Fn>,
    map_view_of_file3: Option<MapViewOfFile3Fn>,
    unmap_view_of_file2: Option<UnmapViewOfFile2Fn>,
}

static DYNAMIC_MEM_API: OnceLock<DynamicMemoryApi> = OnceLock::new();

fn dynamic_memory_api() -> &'static DynamicMemoryApi {
    DYNAMIC_MEM_API.get_or_init(|| {
        // UTF-16 "kernelbase.dll\0"
        const KERNELBASE_W: &[u16] = &[
            b'k' as u16,
            b'e' as u16,
            b'r' as u16,
            b'n' as u16,
            b'e' as u16,
            b'l' as u16,
            b'b' as u16,
            b'a' as u16,
            b's' as u16,
            b'e' as u16,
            b'.' as u16,
            b'd' as u16,
            b'l' as u16,
            b'l' as u16,
            0,
        ];
        // SAFETY: `KERNELBASE_W` is a valid NUL-terminated UTF-16 string and `kernelbase.dll` is
        // permanently loaded in every Win32 process.
        let module = unsafe { GetModuleHandleW(KERNELBASE_W.as_ptr()) };
        if module.is_null() {
            return DynamicMemoryApi {
                virtual_alloc2: None,
                map_view_of_file3: None,
                unmap_view_of_file2: None,
            };
        }
        // SAFETY: `module` is a live `HMODULE` for `kernelbase.dll` and each symbol name is a
        // NUL-terminated ASCII export whose signature matches its Windows SDK prototype.
        unsafe {
            let virtual_alloc2 = GetProcAddress(module, c"VirtualAlloc2".as_ptr().cast::<u8>())
                .map(|f| core::mem::transmute::<_, VirtualAlloc2Fn>(f));
            let map_view_of_file3 =
                GetProcAddress(module, c"MapViewOfFile3".as_ptr().cast::<u8>())
                    .map(|f| core::mem::transmute::<_, MapViewOfFile3Fn>(f));
            let unmap_view_of_file2 =
                GetProcAddress(module, c"UnmapViewOfFile2".as_ptr().cast::<u8>())
                    .map(|f| core::mem::transmute::<_, UnmapViewOfFile2Fn>(f));
            DynamicMemoryApi {
                virtual_alloc2,
                map_view_of_file3,
                unmap_view_of_file2,
            }
        }
    })
}

/// Converts [`PageProt`] to Win32 `PAGE_*` protection flags.
#[inline]
pub(crate) const fn prot_to_win32(prot: PageProt) -> PAGE_PROTECTION_FLAGS {
    match prot {
        PageProt::NoAccess => PAGE_NOACCESS,
        PageProt::ReadOnly => PAGE_READONLY,
        PageProt::ReadWrite => PAGE_READWRITE,
        PageProt::ExecuteRead => PAGE_EXECUTE_READ,
        PageProt::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
    }
}

/// Converts Win32 `PAGE_*` protection flags (masking modifier bits) back to [`PageProt`].
#[inline]
pub(crate) const fn win32_to_prot(raw: PAGE_PROTECTION_FLAGS) -> Option<PageProt> {
    match raw & 0xFF {
        PAGE_NOACCESS => Some(PageProt::NoAccess),
        PAGE_READONLY => Some(PageProt::ReadOnly),
        PAGE_READWRITE => Some(PageProt::ReadWrite),
        PAGE_EXECUTE_READ => Some(PageProt::ExecuteRead),
        PAGE_EXECUTE_READWRITE => Some(PageProt::ExecuteReadWrite),
        _ => None,
    }
}

#[inline]
fn last_win32_err(op: &'static str) -> PalError {
    // SAFETY: `GetLastError` is always safe to call on Windows.
    let code = unsafe { GetLastError() };
    PalError::from_os_code(op, code as i32)
}

/// Keepalive guard unmapping a Win32 shadow view when the owning [`SectionView`] is dropped.
struct WinViewKeepalive {
    addr: MEMORY_MAPPED_VIEW_ADDRESS,
}

// SAFETY: Win32 mapped view addresses are process-wide and safe to unmap from any thread.
unsafe impl Send for WinViewKeepalive {}
// SAFETY: `WinViewKeepalive` only unmaps in `Drop` once the last `Arc<SectionView>` drops.
unsafe impl Sync for WinViewKeepalive {}

impl Drop for WinViewKeepalive {
    fn drop(&mut self) {
        // SAFETY: `self.addr` was returned by `MapViewOfFile` and is unmapped exactly once.
        unsafe {
            let _ = UnmapViewOfFile(self.addr);
        }
    }
}

/// Physical 64 KiB-backed memory section implemented over a pagefile-backed Win32 section handle.
#[derive(Debug)]
pub struct SectionBacking {
    handle: HANDLE,
    byte_len: usize,
}

// SAFETY: Win32 section handles are kernel handles valid across all threads of the process.
unsafe impl Send for SectionBacking {}
// SAFETY: Mapping independent views from a Win32 section handle is thread-safe in the kernel.
unsafe impl Sync for SectionBacking {}

impl SectionBacking {
    /// Creates a pagefile-backed Win32 section of `byte_len` bytes (64 KiB multiple).
    pub fn try_new(byte_len: usize) -> Result<Self, PalError> {
        check_nonzero_granularity("section byte_len", byte_len)?;
        let size_u64 = byte_len as u64;
        let high = (size_u64 >> 32) as u32;
        let low = size_u64 as u32;
        // SAFETY: `INVALID_HANDLE_VALUE` creates an anonymous pagefile-backed section with
        // read/write/execute ceiling so individual views can select any `PageProt`.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_EXECUTE_READWRITE | SEC_COMMIT,
                high,
                low,
                ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(last_win32_err("CreateFileMappingW"));
        }
        Ok(Self { handle, byte_len })
    }

    /// Returns the total byte length of this physical section.
    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns the raw Win32 section `HANDLE`.
    #[inline]
    pub const fn as_raw_handle(&self) -> HANDLE {
        self.handle
    }

    /// Maps `[section_offset, section_offset + byte_len)` into an always-readable [`SectionView`].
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

        let off_high = (section_offset >> 32) as u32;
        let off_low = section_offset as u32;
        // SAFETY: `self.handle` is a live section handle and `[section_offset, end)` is in bounds.
        let view = unsafe {
            MapViewOfFile(
                self.handle,
                FILE_MAP_READ | FILE_MAP_WRITE,
                off_high,
                off_low,
                byte_len,
            )
        };
        let Some(ptr) = NonNull::new(view.Value.cast::<u8>()) else {
            return Err(MemoryError::OutOfMemory("MapViewOfFile(shadow_section_view)"));
        };
        let keepalive = Box::new(WinViewKeepalive { addr: view });
        // SAFETY: `ptr` is valid for `byte_len >= 64 KiB` until `keepalive` unmaps it, and
        // `SectionView` exclusively accesses it via atomic operations.
        unsafe { SectionView::from_external(ptr, byte_len, Some(keepalive)) }
    }
}

impl Drop for SectionBacking {
    fn drop(&mut self) {
        if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
            // SAFETY: `self.handle` is owned by `SectionBacking` and closed once on drop.
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

/// Native Windows implementation of [`VirtualMemoryPal`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostVirtualMemory;

impl HostVirtualMemory {
    /// Creates a new Windows virtual memory PAL handle.
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Reserves a virtual placeholder aligned to `align` (a power of two `>= 64 KiB`).
    ///
    /// For alignments above 64 KiB (such as 2 MiB / 4 MiB console reservations), uses
    /// `VirtualAlloc2` with `MEM_ADDRESS_REQUIREMENTS` (`MemExtendedParameterAddressRequirements`),
    /// falling back cleanly to over-reservation + placeholder splitting if the host OS or Wine
    /// rejects extended alignment parameters.
    pub fn reserve_placeholder_aligned(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
        align: usize,
    ) -> Result<PlaceholderHandle, PalError> {
        check_nonzero_granularity("byte_len", byte_len)?;
        if !align.is_power_of_two() || align < PAGE_GRANULARITY {
            return Err(PalError::InvalidArgument {
                detail: "alignment must be a power of two >= 64 KiB",
            });
        }
        if align == PAGE_GRANULARITY {
            return self.reserve_placeholder(hint_va, byte_len);
        }

        // Fast path: if caller supplied an already-aligned hint, attempt reserving directly there.
        if let Some(va) = hint_va {
            let _ = check_va_range("hint_va", va, byte_len)?;
            if va.is_multiple_of(align)
                && let Ok(ph) = self.reserve_placeholder(Some(va), byte_len)
            {
                if ph.base_va.is_multiple_of(align) {
                    return Ok(ph);
                }
                // SAFETY: `ph` was just reserved above and must be released before fallback.
                unsafe {
                    let _ = self.release_placeholder(ph.base_va, ph.byte_len);
                }
            }
        }

        let api = dynamic_memory_api();
        if let Some(va2) = api.virtual_alloc2 {
            let mut req = MEM_ADDRESS_REQUIREMENTS {
                LowestStartingAddress: ptr::null_mut(),
                HighestEndingAddress: ptr::null_mut(),
                Alignment: align,
            };
            let mut ext = MEM_EXTENDED_PARAMETER {
                Anonymous1: MEM_EXTENDED_PARAMETER_0 {
                    _bitfield: MemExtendedParameterAddressRequirements as u64,
                },
                Anonymous2: MEM_EXTENDED_PARAMETER_1 {
                    Pointer: (&mut req as *mut MEM_ADDRESS_REQUIREMENTS).cast::<c_void>(),
                },
            };
            // SAFETY: `va2` is dynamically resolved `kernelbase.dll!VirtualAlloc2`; `BaseAddress`
            // is null as required with `MEM_ADDRESS_REQUIREMENTS`, `ext` points to stack-resident
            // `req` valid for this call, and `align` is a validated power of two >= 64 KiB.
            let ptr = unsafe {
                va2(
                    GetCurrentProcess(),
                    ptr::null(),
                    byte_len,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    &mut ext,
                    1,
                )
            };
            if !ptr.is_null() {
                let base_va = ptr as usize;
                if base_va.is_multiple_of(align) {
                    return Ok(PlaceholderHandle { base_va, byte_len });
                }
                // SAFETY: Unexpected misaligned address; release before trying fallback.
                unsafe {
                    let _ = VirtualFree(ptr, 0, MEM_RELEASE);
                }
            }

            // Fallback when the host OS or Wine rejects `MemExtendedParameterAddressRequirements`:
            // over-reserve by `align - PAGE_GRANULARITY` and trim leading/trailing slack via
            // `split_placeholder` + `release_placeholder`.
            let slack = align - PAGE_GRANULARITY;
            let alloc_len = byte_len.checked_add(slack).ok_or(PalError::InvalidArgument {
                detail: "byte_len overflow adding alignment slack",
            })?;
            let raw = self.reserve_placeholder(None, alloc_len)?;
            let aligned = raw
                .base_va
                .checked_add(align - 1)
                .map(|v| v & !(align - 1))
                .ok_or_else(|| {
                    // SAFETY: Roll back the freshly reserved `raw` placeholder on overflow.
                    unsafe {
                        let _ = self.release_placeholder(raw.base_va, raw.byte_len);
                    }
                    PalError::InvalidArgument {
                        detail: "aligned placeholder base address overflow",
                    }
                })?;
            let prefix = aligned - raw.base_va;
            let mut cur_va = raw.base_va;
            let mut cur_len = raw.byte_len;
            if prefix > 0 {
                // SAFETY: `raw` is exclusively owned by this function and `0 < prefix < cur_len`.
                match unsafe { self.split_placeholder(cur_va, prefix, cur_len) } {
                    Ok((lead, rest)) => {
                        // SAFETY: Release trimmed unaligned prefix placeholder.
                        unsafe {
                            let _ = self.release_placeholder(lead.base_va, lead.byte_len);
                        }
                        cur_va = rest.base_va;
                        cur_len = rest.byte_len;
                    }
                    Err(e) => {
                        // SAFETY: Release unsplit placeholder on split failure.
                        unsafe {
                            let _ = self.release_placeholder(cur_va, cur_len);
                        }
                        return Err(e);
                    }
                }
            }
            if cur_len > byte_len {
                // SAFETY: `[cur_va, cur_va + cur_len)` is exclusively owned and `byte_len < cur_len`.
                match unsafe { self.split_placeholder(cur_va, byte_len, cur_len) } {
                    Ok((kept, tail)) => {
                        // SAFETY: Release trimmed trailing slack placeholder.
                        unsafe {
                            let _ = self.release_placeholder(tail.base_va, tail.byte_len);
                        }
                        return Ok(kept);
                    }
                    Err(e) => {
                        // SAFETY: Release remaining placeholder on split failure.
                        unsafe {
                            let _ = self.release_placeholder(cur_va, cur_len);
                        }
                        return Err(e);
                    }
                }
            }
            return Ok(PlaceholderHandle {
                base_va: cur_va,
                byte_len: cur_len,
            });
        }

        Err(PalError::Unsupported {
            feature: "VirtualAlloc2(MEM_ADDRESS_REQUIREMENTS)",
            reason: "kernelbase.dll!VirtualAlloc2 is required for placeholder alignments > 64 KiB"
                .to_string(),
        })
    }
}

impl VirtualMemoryPal for HostVirtualMemory {
    fn reserve_placeholder(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
    ) -> Result<PlaceholderHandle, PalError> {
        check_nonzero_granularity("byte_len", byte_len)?;
        if let Some(va) = hint_va {
            let _ = check_va_range("hint_va", va, byte_len)?;
        }
        let base_ptr = hint_va.map_or(ptr::null(), |va| va as *const c_void);
        let api = dynamic_memory_api();
        if let Some(va2) = api.virtual_alloc2 {
            // SAFETY: `va2` was dynamically resolved from `kernelbase.dll!VirtualAlloc2` and
            // reserves a 64 KiB-aligned placeholder range with `PAGE_NOACCESS`.
            let ptr = unsafe {
                va2(
                    GetCurrentProcess(),
                    base_ptr,
                    byte_len,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    ptr::null_mut(),
                    0,
                )
            };
            if ptr.is_null() {
                return Err(last_win32_err("VirtualAlloc2(MEM_RESERVE_PLACEHOLDER)"));
            }
            return Ok(PlaceholderHandle {
                base_va: ptr as usize,
                byte_len,
            });
        }

        // Legacy fallback when `VirtualAlloc2` is absent on Windows < 10 1803.
        // SAFETY: `VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS)` reserves a 64 KiB-aligned range.
        let ptr = unsafe { VirtualAlloc(base_ptr, byte_len, MEM_RESERVE, PAGE_NOACCESS) };
        if ptr.is_null() {
            return Err(last_win32_err("VirtualAlloc(MEM_RESERVE)"));
        }
        Ok(PlaceholderHandle {
            base_va: ptr as usize,
            byte_len,
        })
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
        // SAFETY: Caller owns the placeholder `[base_va, base_va + total_len)`.
        let ok = unsafe {
            VirtualFree(
                base_va as *mut c_void,
                first_len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if ok == 0 {
            return Err(last_win32_err("VirtualFree(MEM_PRESERVE_PLACEHOLDER)"));
        }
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
        // SAFETY: Caller owns adjacent placeholders spanning `[base_va, base_va + total_len)`.
        let ok = unsafe {
            VirtualFree(
                base_va as *mut c_void,
                total_len,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS_RAW,
            )
        };
        if ok == 0 {
            return Err(last_win32_err("VirtualFree(MEM_COALESCE_PLACEHOLDERS)"));
        }
        Ok(PlaceholderHandle {
            base_va,
            byte_len: total_len,
        })
    }

    unsafe fn release_placeholder(&self, base_va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("base_va", base_va, byte_len)?;
        // SAFETY: Caller transfers ownership of the placeholder starting at `base_va`.
        let ok = unsafe { VirtualFree(base_va as *mut c_void, 0, MEM_RELEASE) };
        if ok == 0 {
            return Err(last_win32_err("VirtualFree(MEM_RELEASE placeholder)"));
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

        let api = dynamic_memory_api();
        if let Some(map3) = api.map_view_of_file3 {
            // Windows/Wine caps a `MapViewOfFile3` view's maximum future `VirtualProtect` access to
            // the initial protection passed at map time. Map data views with `PAGE_READWRITE`
            // ceiling (or `PAGE_EXECUTE_READWRITE` when execute access is requested) and apply the
            // exact requested `prot` immediately via `VirtualProtect` so cold-armed `ReadOnly` /
            // `NoAccess` pages can transparently upgrade to `PAGE_READWRITE` inside `WinVehGuard`.
            let ceiling_prot = match prot {
                PageProt::NoAccess | PageProt::ReadOnly | PageProt::ReadWrite => PAGE_READWRITE,
                PageProt::ExecuteRead | PageProt::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
            };
            let target_prot = prot_to_win32(prot);
            // SAFETY: `section.as_raw_handle()` is live and caller owns placeholder `target_va`.
            let view3 = unsafe {
                map3(
                    section.as_raw_handle(),
                    GetCurrentProcess(),
                    target_va as *const c_void,
                    section_offset,
                    byte_len,
                    MEM_REPLACE_PLACEHOLDER,
                    ceiling_prot,
                    ptr::null_mut(),
                    0,
                )
            };
            if !view3.Value.is_null() {
                if target_prot != ceiling_prot {
                    let mut old_prot: PAGE_PROTECTION_FLAGS = 0;
                    // SAFETY: `view3.Value` is a freshly mapped view owned by this function.
                    let ok = unsafe {
                        VirtualProtect(view3.Value, byte_len, target_prot, &mut old_prot)
                    };
                    if ok == 0 {
                        let err = last_win32_err("VirtualProtect(MapViewOfFile3 init)");
                        // SAFETY: Roll back the freshly mapped view (preserving placeholder if possible).
                        unsafe {
                            if let Some(unmap2) = api.unmap_view_of_file2 {
                                let _ = unmap2(GetCurrentProcess(), view3, MEM_PRESERVE_PLACEHOLDER);
                            } else {
                                let _ = UnmapViewOfFile(view3);
                            }
                        }
                        return Err(err);
                    }
                }
                return Ok(MappedView {
                    base_va: view3.Value as usize,
                    byte_len,
                    prot,
                });
            }
            // Capture `MapViewOfFile3`'s exact Win32 error before any fallback overwrites it.
            let map3_err = last_win32_err("MapViewOfFile3");
            // Only attempt `MapViewOfFileEx` fallback if `target_va` was unreserved (e.g. legacy caller);
            // if that also fails, preserve `map3_err`.
            if let Ok(mapped) = map_view_ex_with_prot(section, section_offset, target_va, byte_len, prot) {
                return Ok(mapped);
            }
            return Err(map3_err);
        }

        map_view_ex_with_prot(section, section_offset, target_va, byte_len, prot)
    }

    unsafe fn unmap_view(
        &self,
        base_va: usize,
        byte_len: usize,
        preserve_placeholder: bool,
    ) -> Result<(), PalError> {
        let _ = check_va_range("base_va", base_va, byte_len)?;
        let addr = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: base_va as *mut c_void,
        };
        if preserve_placeholder {
            let Some(unmap2) = dynamic_memory_api().unmap_view_of_file2 else {
                return Err(PalError::Unsupported {
                    feature: "UnmapViewOfFile2(MEM_PRESERVE_PLACEHOLDER)",
                    reason: "kernelbase.dll!UnmapViewOfFile2 is unavailable on this Windows build"
                        .to_string(),
                });
            };
            // SAFETY: `base_va` is an active view mapped over a placeholder owned by the caller.
            let ok = unsafe { unmap2(GetCurrentProcess(), addr, MEM_PRESERVE_PLACEHOLDER) };
            if ok == 0 {
                return Err(last_win32_err("UnmapViewOfFile2"));
            }
        } else {
            // SAFETY: `base_va` is an active mapped view owned by the caller.
            let ok = unsafe { UnmapViewOfFile(addr) };
            if ok == 0 {
                return Err(last_win32_err("UnmapViewOfFile"));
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
        let end_va = check_va_range("va", va, byte_len)?;
        let win_prot = prot_to_win32(prot);
        let mut cursor = va;
        let mut first_old: Option<PageProt> = None;

        // Iterate across adjacent Win32 allocation/view boundaries via `VirtualQuery` because
        // `VirtualProtect` fails with `ERROR_INVALID_ADDRESS` if a single call spans two views.
        while cursor < end_va {
            // SAFETY: `MEMORY_BASIC_INFORMATION` is a plain C struct safe to zero-initialize.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { MaybeUninit::zeroed().assume_init() };
            // SAFETY: `VirtualQuery` inspects virtual memory metadata without dereferencing it.
            let queried = unsafe {
                VirtualQuery(
                    cursor as *const c_void,
                    &mut mbi,
                    core::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if queried == 0 || mbi.RegionSize == 0 {
                return Err(last_win32_err("VirtualQuery(protect_range)"));
            }
            let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
            let step_end = region_end.min(end_va);
            if step_end <= cursor {
                return Err(PalError::InvalidArgument {
                    detail: "VirtualQuery returned non-advancing region",
                });
            }
            let step_len = step_end - cursor;
            let mut old_prot: PAGE_PROTECTION_FLAGS = 0;
            // SAFETY: `[cursor, cursor + step_len)` lies strictly within a single Win32 region
            // owned by the caller.
            let ok = unsafe {
                VirtualProtect(
                    cursor as *const c_void,
                    step_len,
                    win_prot,
                    &mut old_prot,
                )
            };
            if ok == 0 {
                return Err(last_win32_err("VirtualProtect"));
            }
            if first_old.is_none() {
                first_old = win32_to_prot(old_prot);
            }
            cursor = step_end;
        }
        Ok(first_old)
    }

    fn commit_private(
        &self,
        hint_va: Option<usize>,
        byte_len: usize,
        prot: PageProt,
        write_watch: bool,
    ) -> Result<usize, PalError> {
        check_nonzero_granularity("byte_len", byte_len)?;
        if let Some(va) = hint_va {
            let _ = check_va_range("hint_va", va, byte_len)?;
        }
        let mut flags = MEM_RESERVE | MEM_COMMIT;
        if write_watch {
            flags |= MEM_WRITE_WATCH_RAW;
        }
        let base_ptr = hint_va.map_or(ptr::null(), |va| va as *const c_void);
        // SAFETY: `VirtualAlloc` allocates a fresh 64 KiB-aligned private region.
        let ptr = unsafe { VirtualAlloc(base_ptr, byte_len, flags, prot_to_win32(prot)) };
        if ptr.is_null() {
            return Err(last_win32_err("VirtualAlloc(commit_private)"));
        }
        Ok(ptr as usize)
    }

    unsafe fn decommit(&self, va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // SAFETY: `[va, va + byte_len)` is a committed private range owned by the caller.
        let ok = unsafe { VirtualFree(va as *mut c_void, byte_len, MEM_DECOMMIT) };
        if ok == 0 {
            return Err(last_win32_err("VirtualFree(MEM_DECOMMIT)"));
        }
        Ok(())
    }

    unsafe fn discard_pages(&self, va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // SAFETY: `[va, va + byte_len)` is a committed read-write range owned by the caller.
        let status = unsafe { DiscardVirtualMemory(va as *mut c_void, byte_len) };
        if status != 0 {
            return Err(PalError::from_os_code("DiscardVirtualMemory", status as i32));
        }
        Ok(())
    }

    unsafe fn release_private(&self, va: usize, byte_len: usize) -> Result<(), PalError> {
        let _ = check_va_range("va", va, byte_len)?;
        // SAFETY: `va` is the base address of a `VirtualAlloc` reservation owned by the caller.
        let ok = unsafe { VirtualFree(va as *mut c_void, 0, MEM_RELEASE) };
        if ok == 0 {
            return Err(last_win32_err("VirtualFree(MEM_RELEASE private)"));
        }
        Ok(())
    }
}

/// Maps via `MapViewOfFileEx` with full `FILE_MAP_READ | FILE_MAP_WRITE | FILE_MAP_EXECUTE`
/// ceiling (so later `VirtualProtect` upgrades for VEH/write-watch always succeed) and immediately
/// sets the requested exact `prot` via `VirtualProtect` (unmapping on failure).
fn map_view_ex_with_prot(
    section: &SectionBacking,
    section_offset: u64,
    target_va: usize,
    byte_len: usize,
    prot: PageProt,
) -> Result<MappedView, PalError> {
    let off_high = (section_offset >> 32) as u32;
    let off_low = section_offset as u32;
    let access = FILE_MAP_READ | FILE_MAP_WRITE | FILE_MAP_EXECUTE;
    // SAFETY: `section.as_raw_handle()` is valid and `[section_offset, section_offset + byte_len)`
    // was validated to be within `section.byte_len()`.
    let view = unsafe {
        MapViewOfFileEx(
            section.as_raw_handle(),
            access,
            off_high,
            off_low,
            byte_len,
            target_va as *const c_void,
        )
    };
    if view.Value.is_null() {
        return Err(last_win32_err("MapViewOfFileEx"));
    }
    if prot != PageProt::ExecuteReadWrite {
        let mut old_prot: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: `view.Value` is a freshly mapped view of `byte_len` bytes owned by this function.
        let ok = unsafe { VirtualProtect(view.Value, byte_len, prot_to_win32(prot), &mut old_prot) };
        if ok == 0 {
            let err = last_win32_err("VirtualProtect(MapViewOfFileEx init)");
            // SAFETY: Roll back the freshly created view on protection failure.
            unsafe {
                let _ = UnmapViewOfFile(view);
            }
            return Err(err);
        }
    }
    Ok(MappedView {
        base_va: view.Value as usize,
        byte_len,
        prot,
    })
}

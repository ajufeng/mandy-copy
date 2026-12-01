//! Measured Xbox Series Win64-ABI `xmem.dll` virtual & physical memory entrypoints and
//! subrange placeholder helpers backing [`crate::xmem`].
//!
//! Covers:
//! - 5-arg `XMemVirtualAlloc(address, size, allocation_type, attributes, protect)` supporting
//!   64 KiB (`MEM_LARGE_PAGES | MEM_PHYSICAL`), 2 MiB (`MEM_LARGE_PAGES`), placeholder
//!   (`MEM_RESERVE_PLACEHOLDER` / `MEM_REPLACE_PLACEHOLDER`), in-place `MEM_COMMIT`, and
//!   `PAGE_GRAPHICS_*` protection modifiers with strict CPU W^X enforcement.
//! - 3-arg `XMemAllocatePhysicalPages(flags, *mut page_count, *mut page_array)`.
//! - 3-arg `XMemMapPhysicalPages(va, page_count, page_array)` where `page_array == NULL` unmaps.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use vk_memory::{VA_XMEM_MAX_END, VA_XMEM_START, WritePolicy};
use vk_os_pal::{PAGE_GRANULARITY, PageProt, VirtualMemoryPal};

use crate::abi::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE,
    MEM_4MB_PAGES, MEM_COMMIT, MEM_GRAPHICS, MEM_LARGE_PAGES, MEM_PHYSICAL,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEM_TOP_DOWN,
    PAGE_GRAPHICS_MASK, PAGE_READWRITE, TRUE, checked_mut, hle_ffi_guard, win32_prot_to_pal,
};
use crate::host_state::{
    HleHostState, XMemSlotState, XMemVirtualRegion, align_up_64k, with_active_host,
};
use crate::xmem::{XMemAllocatePhysicalPages, XMemMapPhysicalPages, XMemUnmapPhysicalPages};

#[inline]
pub(crate) fn vmem_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LEONIDA_VK_TRACE_VMEM")
            .ok()
            .is_some_and(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
    })
}

const ALIGN_2M: usize = 2 * 1024 * 1024;
const XMEM_ATTR_ADDRESS_32BIT: u64 = 4;
const VA_32BIT_START: usize = 0x3000_0000;
const VA_32BIT_END: usize = 0xF800_0000;
const VA_32BIT_LIMIT: usize = 0x1_0000_0000;

/// Bump cursor inside `[VA_XMEM_START, VA_XMEM_MAX_END)` (`[8 GiB, 1 TiB)`) so `XMemVirtualAlloc`
/// reservations stay within the 40-bit Xbox GPU VA aperture whenever OS address space permits.
static NEXT_XMEM_VA_HINT: AtomicUsize = AtomicUsize::new(VA_XMEM_START as usize);
/// Dedicated bump cursor strictly below 4 GiB for `XMEM_ATTR_ADDRESS_32BIT` (`ul_attributes & 4`).
static NEXT_XMEM_VA32_HINT: AtomicUsize = AtomicUsize::new(VA_32BIT_START);

/// Computes the `(min_va, max_end)` hint window implied by Xbox `XMemVirtualAlloc` `ul_attributes`.
///
/// - `ul_attributes & 4 != 0` (`ADDRESS_32BIT`): strictly below 4 GiB (`[VA_32BIT_START, VA_32BIT_END)`).
/// - Otherwise: bitfield `(ul_attributes >> 12) & 7` selects 46..=40-bit upper limit (`47 - field`,
///   defaulting to 40-bit when `field == 0`), clamped to host user-space limits.
pub(crate) fn xmem_va_window(ul_attributes: u64) -> (usize, usize, bool) {
    if (ul_attributes & XMEM_ATTR_ADDRESS_32BIT) != 0 {
        return (VA_32BIT_START, VA_32BIT_END, true);
    }
    let field = (ul_attributes >> 12) & 7;
    let bits = if field == 0 { 40 } else { (47 - field).clamp(40, 46) };
    let upper = ((1u64 << bits).saturating_sub(PAGE_GRANULARITY as u64)) as usize;
    let min_va = VA_XMEM_START as usize;
    let max_va = upper.min(VA_XMEM_MAX_END as usize).max(min_va);
    (min_va, max_va, false)
}

fn next_xmem_va_hint_in(
    cursor: &AtomicUsize,
    min_va: usize,
    max_va: usize,
    len: usize,
    align: usize,
) -> Option<usize> {
    let step = len.checked_add(align - 1)? & !(align - 1);
    let mut cur = cursor.load(Ordering::Relaxed);
    for _ in 0..8 {
        let aligned = (cur.max(min_va).checked_add(align - 1)?) & !(align - 1);
        let next = aligned.checked_add(step)?;
        let (candidate, new_cursor) = if next <= max_va {
            (aligned, next)
        } else {
            let wrapped_next = min_va.checked_add(step)?;
            if wrapped_next > max_va {
                return None;
            }
            (min_va, wrapped_next)
        };
        match cursor.compare_exchange_weak(
            cur,
            new_cursor,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Some(candidate),
            Err(obs) => cur = obs,
        }
    }
    None
}

impl HleHostState {
    /// Commits `[req_addr, req_addr + size)` inside an existing `VirtualAlloc` or
    /// `XMemVirtualAlloc` region with strict bounds and W^X validation.
    pub(crate) fn commit_reserved_vmem(
        &self,
        req_addr: usize,
        size: usize,
        protect: u32,
    ) -> Result<usize, u32> {
        let cpu_prot = protect & !PAGE_GRAPHICS_MASK;
        let Some(pal_prot) = win32_prot_to_pal(cpu_prot) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        if size == 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        {
            let mut regions = self.vmem_regions.lock();
            if let Some(reg) = regions
                .values_mut()
                .find(|r| req_addr >= r.base && req_addr < r.base.saturating_add(r.size))
            {
                let Some((start_idx, end_idx)) = reg.granule_range(req_addr, size) else {
                    return Err(ERROR_INVALID_ADDRESS);
                };
                let prot_base = reg.base + start_idx * PAGE_GRANULARITY;
                let prot_len = (end_idx - start_idx) * PAGE_GRANULARITY;
                #[cfg(windows)]
                {
                    #[link(name = "kernel32")]
                    unsafe extern "system" {
                        fn VirtualAlloc(
                            lp_address: *const c_void,
                            dw_size: usize,
                            fl_allocation_type: u32,
                            fl_protect: u32,
                        ) -> *mut c_void;
                    }
                    let win_prot = crate::abi::pal_prot_to_win32(pal_prot);
                    // SAFETY: `[prot_base, prot_base + prot_len)` is a validated 64 KiB-aligned
                    // subrange of our exclusively tracked `MEM_RESERVE` region under `vmem_regions`.
                    let committed = unsafe {
                        VirtualAlloc(prot_base as *const c_void, prot_len, MEM_COMMIT, win_prot)
                    };
                    if committed.is_null() {
                        return Err(ERROR_NOT_ENOUGH_MEMORY);
                    }
                }
                #[cfg(not(windows))]
                {
                    // SAFETY: `[prot_base, prot_base + prot_len)` is a validated 64 KiB-aligned
                    // subrange of our exclusively tracked region under `self.vmem_regions` mutex.
                    unsafe {
                        self.vmem
                            .protect_range(prot_base, prot_len, pal_prot)
                            .map_err(|_| ERROR_INVALID_ADDRESS)?;
                    }
                }
                for i in start_idx..end_idx {
                    reg.granule_committed[i] = true;
                    reg.granule_protect[i] = protect;
                }
                return Ok(prot_base);
            }
        }
        let start_aligned = req_addr & !(PAGE_GRANULARITY - 1);
        let raw_end = req_addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
        let end_aligned = raw_end
            .checked_add(PAGE_GRANULARITY - 1)
            .map(|v| v & !(PAGE_GRANULARITY - 1))
            .ok_or(ERROR_INVALID_PARAMETER)?;
        let mut xregions = self.xmem_virtual.lock();
        if let Some(region) = xregions.values_mut().find(|r| {
            r.page_count
                .checked_mul(PAGE_GRANULARITY)
                .and_then(|bytes| r.base_va.checked_add(bytes))
                .is_some_and(|end| start_aligned >= r.base_va && end_aligned <= end)
        }) {
            let start_slot = (start_aligned - region.base_va) / PAGE_GRANULARITY;
            let sub_pages = (end_aligned - start_aligned) / PAGE_GRANULARITY;
            if commit_subrange_locked(self, region, start_slot, sub_pages, pal_prot) {
                return Ok(start_aligned);
            }
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        Err(ERROR_INVALID_ADDRESS)
    }

    /// Ensures a reserved `XMemVirtualRegion` is split into 64 KiB placeholder granules.
    pub(crate) fn ensure_xmem_split(
        &self,
        region: &mut XMemVirtualRegion,
    ) -> Result<(), vk_os_pal::PalError> {
        if region.split_into_granules || region.page_count <= 1 {
            region.split_into_granules = true;
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            // On Linux, `mmap(MAP_FIXED)` replaces any 64 KiB subrange inside a `PROT_NONE`
            // placeholder atomically without OS VMA placeholder splits; O(1) even for 24 GiB.
            region.split_into_granules = true;
            Ok(())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let mut cur_base = region.base_va;
            let mut rem_len = region.page_count * PAGE_GRANULARITY;
            while rem_len > PAGE_GRANULARITY {
                // SAFETY: `[cur_base, cur_base + rem_len)` is an exclusively owned placeholder.
                let (_first, rest) = unsafe {
                    self.vmem
                        .split_placeholder(cur_base, PAGE_GRANULARITY, rem_len)?
                };
                cur_base = rest.base_va;
                rem_len = rest.byte_len;
            }
            region.split_into_granules = true;
            Ok(())
        }
    }
}

/// `xmem!XMemVirtualAlloc` (5-arg measured Xbox Win64 ABI: `address, size, allocation_type,
/// attributes, protect`).
///
/// # Safety
/// `lp_address` may be null or a guest address hint / existing placeholder subrange.
pub unsafe extern "win64" fn XMemVirtualAllocXbox(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    ul_attributes: u64,
    fl_protect: u32,
) -> *mut c_void {
    xmem_virtual_alloc_impl(
        lp_address,
        dw_size,
        fl_allocation_type,
        ul_attributes,
        fl_protect,
    )
}

/// `xmem!XMemAllocatePhysicalPages` (3-arg measured Xbox Win64 ABI: `flags, *mut page_count,
/// *mut page_array`).
///
/// # Safety
/// `page_count_inout` must be an aligned writable `*mut usize`; when `*page_count_inout > 0`,
/// `page_array_out` must point to `*page_count_inout` writable `u64` entries.
pub unsafe extern "win64" fn XMemAllocatePhysicalPagesXbox(
    _flags: u64,
    page_count_inout: *mut usize,
    page_array_out: *mut u64,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(count_ref) = (unsafe { checked_mut(page_count_inout) }) else {
            with_active_host((), |host| host.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        let requested = *count_ref;
        // SAFETY: Forwarded with caller's `page_array_out` contract for `requested` pages.
        let ok = unsafe { XMemAllocatePhysicalPages(requested, page_array_out) };
        if ok != TRUE {
            *count_ref = 0;
        }
        ok
    })
}

/// `xmem!XMemMapPhysicalPages` (3-arg measured Xbox Win64 ABI: `va, page_count, page_array`;
/// `page_array == NULL` unmaps `page_count` pages back to placeholders).
///
/// Returns `virtual_address` on success, or `NULL` on failure (matching Xbox console ABI).
///
/// # Safety
/// `[virtual_address, virtual_address + page_count * 64 KiB)` must lie inside an
/// `XMemVirtualAlloc` region; when non-null, `page_array` must point to `page_count` page IDs.
pub unsafe extern "win64" fn XMemMapPhysicalPagesXbox(
    virtual_address: *mut c_void,
    page_count: usize,
    page_array: *const u64,
) -> *mut c_void {
    let ok = if page_array.is_null() {
        // SAFETY: Unmaps `page_count` pages at `virtual_address` back into placeholders.
        unsafe { XMemUnmapPhysicalPages(virtual_address, page_count) }
    } else {
        // SAFETY: Maps `page_count` physical page IDs with read-write view protection.
        unsafe { XMemMapPhysicalPages(virtual_address, page_count, page_array, PAGE_READWRITE) }
    };
    if ok != FALSE {
        virtual_address
    } else {
        ptr::null_mut()
    }
}

/// Computes the initial OS protection and `MAP_FLAG_IS_GUARDED` flag for a newly mapped `XMem`
/// physical page: when the attached [`vk_memory::AddressSpace`] has initial write-guarding enabled
/// and `page_id` is a brand-new all-zero frame (not yet tracked in `AddressSpace`), writable maps
/// start read-only guarded so untouched pages avoid initial dirty scans and minor page faults.
pub(crate) fn initial_xmem_map_prot(
    host: &HleHostState,
    page_id: u64,
    prot: PageProt,
) -> (PageProt, bool) {
    let Some(space) = host.address_space.lock().clone() else {
        return (prot, false);
    };
    if !space.initial_guard_enabled() {
        return (prot, false);
    }
    let guarded_prot = match prot {
        PageProt::ReadWrite => PageProt::ReadOnly,
        PageProt::ExecuteReadWrite => PageProt::ExecuteRead,
        _ => return (prot, false),
    };
    let Ok(page_u32) = u32::try_from(page_id) else {
        return (prot, false);
    };
    if space
        .lookup_guest_page(vk_memory::GuestPageNumber(page_u32))
        .is_some()
    {
        return (prot, false);
    }
    (guarded_prot, true)
}

pub(crate) fn commit_subrange_locked(
    host: &HleHostState,
    region: &mut XMemVirtualRegion,
    start_slot: usize,
    sub_pages: usize,
    prot: PageProt,
) -> bool {
    if host.ensure_xmem_split(region).is_err() {
        return false;
    }
    let mut phys = host.xmem_phys.lock();
    let mut new_ids: Vec<(usize, u64)> = Vec::new();
    let mut ok = true;
    for i in 0..sub_pages {
        let slot_idx = start_slot + i;
        if matches!(region.slots[slot_idx], XMemSlotState::Mapped { .. }) {
            continue;
        }
        let Ok(page_id) = phys.alloc_page(&host.vmem) else {
            ok = false;
            break;
        };
        let Some(entry) = phys.get(page_id) else {
            let _ = phys.free_page(page_id);
            ok = false;
            break;
        };
        let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;
        let (map_prot, initially_guarded) = initial_xmem_map_prot(host, page_id, prot);
        // SAFETY: `target_va` is a 64 KiB placeholder owned exclusively by `region`.
        if unsafe {
            host.vmem.map_section_view(
                &entry.section,
                entry.offset,
                target_va,
                PAGE_GRANULARITY,
                map_prot,
            )
        }
        .is_err()
        {
            let _ = phys.free_page(page_id);
            ok = false;
            break;
        }
        host.sync_xmem_map_to_address_space(
            target_va,
            page_id,
            entry,
            prot,
            region.reservation_id,
            slot_idx == 0,
            region.write_policy,
            initially_guarded,
        );
        region.slots[slot_idx] = XMemSlotState::Mapped { page_id, prot };
        new_ids.push((slot_idx, page_id));
    }
    if !ok {
        for (slot_idx, page_id) in new_ids {
            let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;
            host.sync_xmem_unmap_from_address_space(target_va);
            // SAFETY: Rolling back newly mapped slot owned by `region`.
            let _ = unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) };
            region.slots[slot_idx] = XMemSlotState::Placeholder;
            host.sync_xmem_free_page_in_address_space(page_id);
            let _ = phys.free_page(page_id);
        }
        return false;
    }
    for (_, page_id) in new_ids {
        region.owned_pages.push(page_id);
    }
    true
}

pub(crate) fn xmem_virtual_alloc_impl(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    ul_attributes: u64,
    fl_protect: u32,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let action_mask = MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER;
            let xbox_mod_mask = MEM_LARGE_PAGES
                | MEM_GRAPHICS
                | MEM_4MB_PAGES
                | MEM_TOP_DOWN
                | MEM_PHYSICAL
                | MEM_RESERVE_PLACEHOLDER;
            if (fl_allocation_type & !(action_mask | xbox_mod_mask)) != 0
                || (fl_allocation_type & action_mask) == 0
                || ((fl_allocation_type & MEM_LARGE_PAGES) != 0
                    && (fl_allocation_type & MEM_4MB_PAGES) != 0)
            {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            }
            let Some(aligned_len) = align_up_64k(dw_size) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            };
            let cpu_prot = fl_protect & !PAGE_GRAPHICS_MASK;
            let Some(prot) = win32_prot_to_pal(cpu_prot) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            };
            let hint_raw = lp_address as usize;
            let want_commit = (fl_allocation_type & MEM_COMMIT) != 0;
            let want_replace = (fl_allocation_type & MEM_REPLACE_PLACEHOLDER) != 0;

            if hint_raw != 0
                && (want_replace || (want_commit && (fl_allocation_type & MEM_RESERVE) == 0))
            {
                let (eff_start, eff_len) = if want_replace {
                    if !hint_raw.is_multiple_of(PAGE_GRANULARITY) {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return ptr::null_mut();
                    }
                    (hint_raw, aligned_len)
                } else {
                    if dw_size == 0 {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return ptr::null_mut();
                    }
                    let start_aligned = hint_raw & !(PAGE_GRANULARITY - 1);
                    let Some(raw_end) = hint_raw.checked_add(dw_size) else {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return ptr::null_mut();
                    };
                    let Some(end_aligned) = raw_end
                        .checked_add(PAGE_GRANULARITY - 1)
                        .map(|v| v & !(PAGE_GRANULARITY - 1))
                    else {
                        host.set_last_error(ERROR_INVALID_PARAMETER);
                        return ptr::null_mut();
                    };
                    (start_aligned, end_aligned - start_aligned)
                };
                let Some(req_end) = eff_start.checked_add(eff_len) else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return ptr::null_mut();
                };
                let mut vregions = host.xmem_virtual.lock();
                if let Some(region) = vregions.values_mut().find(|r| {
                    r.page_count
                        .checked_mul(PAGE_GRANULARITY)
                        .and_then(|bytes| r.base_va.checked_add(bytes))
                        .is_some_and(|end| eff_start >= r.base_va && req_end <= end)
                }) {
                    if !want_commit {
                        return eff_start as *mut c_void;
                    }
                    let start_slot = (eff_start - region.base_va) / PAGE_GRANULARITY;
                    let sub_pages = eff_len / PAGE_GRANULARITY;
                    if commit_subrange_locked(host, region, start_slot, sub_pages, prot) {
                        return eff_start as *mut c_void;
                    }
                    host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return ptr::null_mut();
                }
                if want_replace {
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return ptr::null_mut();
                }
            }

            let align = if (fl_allocation_type & MEM_LARGE_PAGES) != 0
                && (fl_allocation_type & MEM_PHYSICAL) == 0
            {
                ALIGN_2M
            } else {
                PAGE_GRANULARITY
            };
            let (min_va, max_va, want_32bit) = xmem_va_window(ul_attributes);
            let cursor = if want_32bit {
                &NEXT_XMEM_VA32_HINT
            } else {
                &NEXT_XMEM_VA_HINT
            };
            let hint = if hint_raw != 0 && hint_raw.is_multiple_of(PAGE_GRANULARITY) {
                Some(hint_raw)
            } else {
                next_xmem_va_hint_in(cursor, min_va, max_va, aligned_len, align)
            };
            let reservation_id = host.next_xmem_reservation_id();
            let write_policy = if (fl_allocation_type & MEM_GRAPHICS) != 0
                || (fl_protect & PAGE_GRAPHICS_MASK) != 0
            {
                WritePolicy::GpuPreferred
            } else {
                WritePolicy::CpuPreferred
            };

            let mut reserved = host
                .vmem
                .reserve_placeholder_aligned(hint, aligned_len, align)
                .ok();
            if want_32bit
                && let Some(ref ph) = reserved
                && ph.base_va.saturating_add(ph.byte_len) > VA_32BIT_LIMIT
            {
                // SAFETY: `ph` was freshly reserved and never exposed to the guest.
                unsafe {
                    let _ = host.vmem.release_placeholder(ph.base_va, ph.byte_len);
                }
                reserved = None;
                let probe_step = align.max(0x0400_0000);
                let mut probe = 0x1000_0000usize;
                while probe.saturating_add(aligned_len) <= VA_32BIT_LIMIT {
                    if let Ok(cand) =
                        host.vmem
                            .reserve_placeholder_aligned(Some(probe), aligned_len, align)
                    {
                        if cand.base_va.saturating_add(cand.byte_len) <= VA_32BIT_LIMIT {
                            reserved = Some(cand);
                            break;
                        }
                        // SAFETY: `cand` exceeded 4 GiB and was never exposed to the guest.
                        unsafe {
                            let _ = host.vmem.release_placeholder(cand.base_va, cand.byte_len);
                        }
                    }
                    probe = probe.saturating_add(probe_step);
                }
            }
            let Some(ph) = reserved else {
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return ptr::null_mut();
            };
            let page_count = aligned_len / PAGE_GRANULARITY;
            let mut region = XMemVirtualRegion {
                base_va: ph.base_va,
                page_count,
                slots: vec![XMemSlotState::Placeholder; page_count],
                split_into_granules: page_count <= 1,
                reservation_id,
                write_policy,
                owned_pages: if want_commit {
                    Vec::with_capacity(page_count)
                } else {
                    Vec::new()
                },
            };
            if want_commit && !commit_subrange_locked(host, &mut region, 0, page_count, prot) {
                // SAFETY: `ph` was freshly reserved and never exposed to the guest.
                unsafe {
                    let _ = host.vmem.release_placeholder(ph.base_va, ph.byte_len);
                }
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return ptr::null_mut();
            }
            let base = region.base_va;
            if vmem_trace_enabled() {
                eprintln!(
                    "[vmem] XMemVirtualAlloc req={:#x} size={:#x} type={:#x} prot={:#x} -> base={:#x} pages={}",
                    hint_raw, dw_size, fl_allocation_type, fl_protect, base, page_count
                );
            }
            host.xmem_virtual.lock().insert(base, region);
            base as *mut c_void
        })
    })
}

/// Decommits a 64 KiB-aligned subrange inside an `XMemVirtualAlloc` reservation for `VirtualFree`.
///
/// Unmaps each active `Mapped` section view back into a `NoAccess` placeholder via
/// `host.vmem.unmap_view(..., true)` BEFORE updating `AddressSpace` and slot state, then recycles
/// any unaliased internally-owned physical pages (`owned_pages`).
pub(crate) fn decommit_xmem_virtual_range(
    host: &HleHostState,
    addr: usize,
    dw_size: usize,
) -> Result<(), u32> {
    let mut xregions = host.xmem_virtual.lock();
    let Some(base_va) = xregions
        .values()
        .find(|r| {
            r.page_count
                .checked_mul(PAGE_GRANULARITY)
                .and_then(|bytes| r.base_va.checked_add(bytes))
                .is_some_and(|end| addr >= r.base_va && addr < end)
        })
        .map(|r| r.base_va)
    else {
        return Err(ERROR_INVALID_ADDRESS);
    };
    let mut unmapped_page_ids: Vec<u64> = Vec::new();
    let mut unmap_err: Option<u32> = None;
    {
        let xreg = xregions
            .get_mut(&base_va)
            .expect("region base_va just looked up under lock");
        let region_bytes = xreg.page_count * PAGE_GRANULARITY;
        let effective_len = if dw_size == 0 {
            if addr != xreg.base_va {
                return Err(ERROR_INVALID_PARAMETER);
            }
            region_bytes
        } else {
            dw_size
        };
        let Some(req_end) = addr.checked_add(effective_len) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        if req_end > xreg.base_va + region_bytes {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let start_idx = (addr - xreg.base_va) / PAGE_GRANULARITY;
        let end_idx = (req_end - xreg.base_va).div_ceil(PAGE_GRANULARITY);
        for i in start_idx..end_idx {
            if let XMemSlotState::Mapped { page_id, .. } = xreg.slots[i] {
                let target_va = xreg.base_va + i * PAGE_GRANULARITY;
                // SAFETY: `target_va` is an active 64 KiB mapped view owned exclusively by `xreg`.
                if unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) }.is_err() {
                    unmap_err = Some(ERROR_INVALID_ADDRESS);
                    break;
                }
                host.sync_xmem_unmap_from_address_space(target_va);
                xreg.slots[i] = XMemSlotState::Placeholder;
                unmapped_page_ids.push(page_id);
            }
        }
    }

    if !unmapped_page_ids.is_empty() {
        let mut to_free: Vec<u64> = Vec::new();
        for pid in unmapped_page_ids {
            let still_mapped = xregions.values().any(|r| {
                r.slots
                    .iter()
                    .any(|s| matches!(*s, XMemSlotState::Mapped { page_id, .. } if page_id == pid))
            });
            if still_mapped {
                continue;
            }
            if let Some(xreg) = xregions.get_mut(&base_va)
                && let Some(pos) = xreg.owned_pages.iter().position(|&id| id == pid)
            {
                xreg.owned_pages.swap_remove(pos);
                to_free.push(pid);
            }
        }
        if !to_free.is_empty() {
            let mut phys = host.xmem_phys.lock();
            for pid in to_free {
                host.sync_xmem_free_page_in_address_space(pid);
                let _ = phys.free_page(pid);
            }
        }
    }

    match unmap_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Updates CPU protection on a committed subrange inside an `XMemVirtualAlloc` reservation for
/// `VirtualProtect`, rejecting any range containing uncommitted `Placeholder` slots.
pub(crate) fn protect_xmem_virtual_range(
    host: &HleHostState,
    addr: usize,
    dw_size: usize,
    pal_prot: PageProt,
) -> Result<u32, u32> {
    let start_aligned = addr & !(PAGE_GRANULARITY - 1);
    let end_aligned = addr
        .checked_add(dw_size)
        .and_then(|e| e.checked_add(PAGE_GRANULARITY - 1))
        .map(|e| e & !(PAGE_GRANULARITY - 1))
        .ok_or(ERROR_INVALID_ADDRESS)?;
    let mut xregions = host.xmem_virtual.lock();
    let Some(xreg) = xregions.values_mut().find(|r| {
        r.page_count
            .checked_mul(PAGE_GRANULARITY)
            .and_then(|bytes| r.base_va.checked_add(bytes))
            .is_some_and(|end| start_aligned >= r.base_va && end_aligned <= end)
    }) else {
        return Err(ERROR_INVALID_ADDRESS);
    };
    let start_slot = (start_aligned - xreg.base_va) / PAGE_GRANULARITY;
    let end_slot = (end_aligned - xreg.base_va) / PAGE_GRANULARITY;
    if start_slot >= end_slot
        || !xreg.slots[start_slot..end_slot]
            .iter()
            .all(|s| matches!(*s, XMemSlotState::Mapped { .. }))
    {
        return Err(ERROR_INVALID_ADDRESS);
    }
    let prev_prot = match xreg.slots[start_slot] {
        XMemSlotState::Mapped { prot, .. } => crate::abi::pal_prot_to_win32(prot),
        XMemSlotState::Placeholder => return Err(ERROR_INVALID_ADDRESS),
    };
    let prot_len = (end_slot - start_slot) * PAGE_GRANULARITY;
    // SAFETY: `[start_aligned, end_aligned)` is validated as all-`Mapped` inside `xreg` under lock.
    unsafe { host.vmem.protect_range(start_aligned, prot_len, pal_prot) }
        .map_err(|_| ERROR_INVALID_ADDRESS)?;
    if matches!(pal_prot, PageProt::ReadWrite | PageProt::ExecuteReadWrite)
        && let Some(space) = host.address_space.lock().clone()
        && let Ok(pin) = space.begin_kernel_write(start_aligned as u64, prot_len as u64)
    {
        pin.finish(true);
    }
    for slot in &mut xreg.slots[start_slot..end_slot] {
        if let XMemSlotState::Mapped { prot, .. } = slot {
            *prot = pal_prot;
        }
    }
    Ok(prev_prot)
}

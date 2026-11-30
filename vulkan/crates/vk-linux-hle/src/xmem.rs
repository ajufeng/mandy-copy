//! Native Linux x86-64 **`extern "win64"`** `xmem.dll` HLE shims backed by
//! `vk-os-pal` (`HostVirtualMemory` + `SectionBacking` `memfd_create` 64 KiB physical aliasing).
//!
//! Supports:
//! - `XMemAlloc` / `XMemFree` (aligned zeroed guest heap allocations tracked per `HleHostState`)
//! - `XMemVirtualAlloc` (64 KiB-granularity virtual placeholder reservation / commit with atomic
//!   rollback on partial failure)
//! - `XMemAllocatePhysicalPages` / `XMemFreePhysicalPages` (64 KiB `memfd_create` physical pages)
//! - `XMemMapPhysicalPages` / `XMemUnmapPhysicalPages` (multi-VA physical aliasing so two distinct
//!   guest virtual addresses map the exact same 64 KiB physical page natively on Linux)

#![allow(non_snake_case)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr;

use vk_memory::WritePolicy;
use vk_os_pal::{PAGE_GRANULARITY, VirtualMemoryPal};

use crate::abi::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE,
    MEM_4MB_PAGES, MEM_COMMIT, MEM_GRAPHICS, MEM_LARGE_PAGES, MEM_RESERVE, MEM_TOP_DOWN, TRUE,
    checked_slice, checked_slice_mut, hle_ffi_guard, win32_prot_to_pal,
};
use crate::host_state::{
    XMemHeapBlock, XMemSlotState, XMemVirtualRegion, align_up_64k, with_active_host,
};

const XMEM_DEFAULT_ALIGN: usize = 64;

pub use crate::xbox_shims_dispatch::xmem_ext::{
    XMemAllocDefault, XMemFreeDefault, XMemGetWorkingSetStatistics, XMemIsToolsMemAvailable,
    XMemMapPhysicalPagesScatter, XMemTransferMemory, XMemVirtualQuery,
};

/// `xmem!XMemAlloc` (`extern "win64"`): allocates `dw_size` zeroed, 64-byte-aligned bytes
/// tracked inside the active [`crate::kernelbase::HleHostState`].
pub extern "win64" fn XMemAlloc(dw_size: usize, _dw_alloc_attributes: u64) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let size = dw_size.max(1);
            let align = if size >= PAGE_GRANULARITY {
                PAGE_GRANULARITY
            } else {
                XMEM_DEFAULT_ALIGN
            };
            let Ok(layout) = Layout::from_size_align(size, align) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            };
            // SAFETY: `layout` has non-zero size and power-of-two alignment.
            let raw = unsafe { alloc_zeroed(layout) };
            if raw.is_null() {
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return ptr::null_mut();
            }
            let addr = raw as usize;
            host.xmem_heap
                .lock()
                .insert(addr, XMemHeapBlock { ptr: raw, layout });
            raw.cast::<c_void>()
        })
    })
}

/// `xmem!XMemFree` (`extern "win64"`): frees an allocation returned by [`XMemAlloc`] or releases
/// a virtual region allocated via [`XMemVirtualAlloc`] (unmapping it cleanly from any attached
/// [`vk_memory::AddressSpace`] and recycling internally allocated physical pages).
///
/// # Safety
/// `p_address` must be null or a live pointer previously returned by [`XMemAlloc`] /
/// [`XMemVirtualAlloc`] with no remaining references.
pub unsafe extern "win64" fn XMemFree(p_address: *mut c_void, _dw_alloc_attributes: u64) {
    hle_ffi_guard((), || {
        if p_address.is_null() {
            return;
        }
        with_active_host((), |host| {
            let addr = p_address as usize;
            if let Some(blk) = host.xmem_heap.lock().remove(&addr) {
                // SAFETY: `blk.ptr` was allocated with `blk.layout` by `XMemAlloc` and just removed.
                unsafe {
                    dealloc(blk.ptr, blk.layout);
                }
                return;
            }
            if let Some(reg) = host.xmem_virtual.lock().remove(&addr) {
                if !reg.split_into_granules
                    && reg.slots.iter().all(|s| *s == XMemSlotState::Placeholder)
                {
                    // SAFETY: Unsplit placeholder region removed exclusively from `xmem_virtual`.
                    unsafe {
                        let _ = host
                            .vmem
                            .release_placeholder(reg.base_va, reg.page_count * PAGE_GRANULARITY);
                    }
                } else {
                    for (i, slot) in reg.slots.iter().enumerate() {
                        let va = reg.base_va + i * PAGE_GRANULARITY;
                        if matches!(*slot, XMemSlotState::Mapped { .. }) {
                            host.sync_xmem_unmap_from_address_space(va);
                        }
                        // SAFETY: Each 64 KiB slot belongs exclusively to `reg`.
                        unsafe {
                            match *slot {
                                XMemSlotState::Placeholder => {
                                    let _ = host.vmem.release_placeholder(va, PAGE_GRANULARITY);
                                }
                                XMemSlotState::Mapped { .. } => {
                                    let _ = host.vmem.unmap_view(va, PAGE_GRANULARITY, false);
                                }
                            }
                        }
                    }
                }
                if !reg.owned_pages.is_empty() {
                    let mut phys = host.xmem_phys.lock();
                    for id in reg.owned_pages {
                        host.sync_xmem_free_page_in_address_space(id);
                        let _ = phys.free_page(id);
                    }
                }
            }
        });
    });
}

/// `xmem!XMemVirtualAlloc` (`extern "win64"`): reserves a 64 KiB-granularity virtual address
/// region suitable for physical page aliasing via [`XMemMapPhysicalPages`], or commits physical
/// 64 KiB pages when `MEM_COMMIT` is specified.
///
/// Rejects `fl_allocation_type == 0`, unknown allocation bits, invalid/RWX `fl_protect`, and rolls
/// back all partial mappings/placeholders/physical pages cleanly on mid-loop failure.
///
/// # Safety
/// `lp_address` is treated strictly as an optional 64 KiB-aligned VA hint.
pub unsafe extern "win64" fn XMemVirtualAlloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let action_mask = MEM_RESERVE | MEM_COMMIT;
            let xbox_mod_mask = MEM_LARGE_PAGES | MEM_GRAPHICS | MEM_4MB_PAGES | MEM_TOP_DOWN;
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
            let Some(prot) = win32_prot_to_pal(fl_protect) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return ptr::null_mut();
            };
            let hint_raw = lp_address as usize;
            let hint = if hint_raw != 0 && hint_raw.is_multiple_of(PAGE_GRANULARITY) {
                Some(hint_raw)
            } else {
                None
            };
            let reservation_id = host.next_xmem_reservation_id();
            let write_policy = if (fl_allocation_type & MEM_GRAPHICS) != 0 {
                WritePolicy::GpuPreferred
            } else {
                WritePolicy::CpuPreferred
            };

            let reserve_only = (fl_allocation_type & MEM_COMMIT) == 0;
            if reserve_only {
                let Ok(ph) = host.vmem.reserve_placeholder(hint, aligned_len) else {
                    host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return ptr::null_mut();
                };
                let page_count = aligned_len / PAGE_GRANULARITY;
                host.xmem_virtual.lock().insert(
                    ph.base_va,
                    XMemVirtualRegion {
                        base_va: ph.base_va,
                        page_count,
                        slots: vec![XMemSlotState::Placeholder; page_count],
                        split_into_granules: page_count <= 1,
                        reservation_id,
                        write_policy,
                        owned_pages: Vec::new(),
                    },
                );
                return ph.base_va as *mut c_void;
            }

            let Ok(ph) = host.vmem.reserve_placeholder(hint, aligned_len) else {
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
                owned_pages: Vec::with_capacity(page_count),
            };
            if host.ensure_xmem_split(&mut region).is_err() {
                // SAFETY: `ph` was just reserved and never handed out.
                unsafe {
                    let _ = host.vmem.release_placeholder(ph.base_va, ph.byte_len);
                }
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return ptr::null_mut();
            }

            let mut allocated_ids = Vec::with_capacity(page_count);
            let mut phys = host.xmem_phys.lock();
            let mut failed = false;
            for (i, slot) in region.slots.iter_mut().enumerate() {
                let Ok(page_id) = phys.alloc_page(&host.vmem) else {
                    failed = true;
                    break;
                };
                allocated_ids.push(page_id);
                let Some(entry) = phys.get(page_id) else {
                    failed = true;
                    break;
                };
                let target_va = ph.base_va + i * PAGE_GRANULARITY;
                // SAFETY: `target_va` is a 64 KiB placeholder owned exclusively by `region`.
                if unsafe {
                    host.vmem.map_section_view(
                        &entry.section,
                        entry.offset,
                        target_va,
                        PAGE_GRANULARITY,
                        prot,
                    )
                }
                .is_err()
                {
                    failed = true;
                    break;
                }
                host.sync_xmem_map_to_address_space(
                    target_va,
                    page_id,
                    entry,
                    prot,
                    reservation_id,
                    i == 0,
                    write_policy,
                );
                *slot = XMemSlotState::Mapped { page_id, prot };
            }

            if failed {
                for (i, slot) in region.slots.iter().enumerate() {
                    let va = region.base_va + i * PAGE_GRANULARITY;
                    if matches!(*slot, XMemSlotState::Mapped { .. }) {
                        host.sync_xmem_unmap_from_address_space(va);
                    }
                    // SAFETY: Rolling back unexposed slots owned exclusively by `region`.
                    unsafe {
                        match *slot {
                            XMemSlotState::Mapped { .. } => {
                                let _ = host.vmem.unmap_view(va, PAGE_GRANULARITY, false);
                            }
                            XMemSlotState::Placeholder => {
                                let _ = host.vmem.release_placeholder(va, PAGE_GRANULARITY);
                            }
                        }
                    }
                }
                for id in allocated_ids {
                    host.sync_xmem_free_page_in_address_space(id);
                    let _ = phys.free_page(id);
                }
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return ptr::null_mut();
            }
            drop(phys);

            region.owned_pages = allocated_ids;
            let base = region.base_va;
            host.xmem_virtual.lock().insert(base, region);
            base as *mut c_void
        })
    })
}

/// `xmem!XMemAllocatePhysicalPages` (`extern "win64"`): allocates `page_count` 64 KiB physical
/// pages backed by `vk_os_pal::SectionBacking` (`memfd_create` on Linux) and writes their page
/// IDs into `page_array_out`, rolling back all pages cleanly on mid-loop failure.
///
/// # Safety
/// `page_array_out` must point to `page_count` writable `u64` entries.
pub unsafe extern "win64" fn XMemAllocatePhysicalPages(
    page_count: usize,
    page_array_out: *mut u64,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if page_count == 0 {
                return TRUE;
            }
            // SAFETY: Validated non-null, aligned, and `isize::MAX`-bounded.
            let Some(out) = (unsafe { checked_slice_mut(page_array_out, page_count) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let mut phys = host.xmem_phys.lock();
            let mut allocated = Vec::with_capacity(page_count);
            for slot in out.iter_mut() {
                match phys.alloc_page(&host.vmem) {
                    Ok(id) => {
                        allocated.push(id);
                        *slot = id;
                    }
                    Err(_) => {
                        for id in allocated {
                            let _ = phys.free_page(id);
                        }
                        out.fill(0);
                        host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                        return FALSE;
                    }
                }
            }
            TRUE
        })
    })
}

/// `xmem!XMemFreePhysicalPages` (`extern "win64"`): releases `page_count` physical page IDs.
///
/// # Safety
/// `page_array` must point to `page_count` readable `u64` page IDs.
pub unsafe extern "win64" fn XMemFreePhysicalPages(
    page_count: usize,
    page_array: *const u64,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if page_count == 0 {
                return TRUE;
            }
            // SAFETY: Validated non-null, aligned, and `isize::MAX`-bounded.
            let Some(pages) = (unsafe { checked_slice(page_array, page_count) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            // Lock order: `xmem_virtual` -> `xmem_phys` (matches `XMemMapPhysicalPages` / `XMemFree`).
            // Reject freeing any physical page that is still mapped or owned by a live VA region.
            let vregions = host.xmem_virtual.lock();
            for &id in pages {
                let in_use = vregions.values().any(|r| {
                    r.owned_pages.contains(&id)
                        || r.slots.iter().any(|s| {
                            matches!(s, XMemSlotState::Mapped { page_id, .. } if *page_id == id)
                        })
                });
                if in_use {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
            }
            let mut phys = host.xmem_phys.lock();
            for &id in pages {
                host.sync_xmem_free_page_in_address_space(id);
                let _ = phys.free_page(id);
            }
            drop(phys);
            drop(vregions);
            TRUE
        })
    })
}

/// `xmem!XMemMapPhysicalPages` (`extern "win64"`): maps `page_count` 64 KiB physical page IDs
/// (`page_array[i]`) at `[virtual_address + i * 65536]` inside a region reserved by
/// [`XMemVirtualAlloc`].
///
/// Pre-validates strict W^X `fl_protect`, checked byte-range arithmetic, and EVERY `page_id`
/// before modifying any slot so an invalid mid-array ID never leaves partial mutations.
///
/// # Safety
/// `virtual_address` must lie inside an [`XMemVirtualAlloc`] region with at least `page_count`
/// 64 KiB slots remaining, and `page_array` must point to `page_count` readable `u64` page IDs.
pub unsafe extern "win64" fn XMemMapPhysicalPages(
    virtual_address: *mut c_void,
    page_count: usize,
    page_array: *const u64,
    fl_protect: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let va = virtual_address as usize;
            if va == 0 || !va.is_multiple_of(PAGE_GRANULARITY) || page_count == 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let Some(req_bytes) = page_count.checked_mul(PAGE_GRANULARITY) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(req_end) = va.checked_add(req_bytes) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(prot) = win32_prot_to_pal(fl_protect) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            // SAFETY: Validated non-null, aligned, and `isize::MAX`-bounded.
            let Some(pages) = (unsafe { checked_slice(page_array, page_count) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };

            let mut vregions = host.xmem_virtual.lock();
            let Some(region) = vregions.values_mut().find(|r| {
                r.page_count
                    .checked_mul(PAGE_GRANULARITY)
                    .and_then(|bytes| r.base_va.checked_add(bytes))
                    .is_some_and(|end| va >= r.base_va && req_end <= end)
            }) else {
                host.set_last_error(ERROR_INVALID_ADDRESS);
                return FALSE;
            };

            let phys = host.xmem_phys.lock();
            // Pre-validate every physical page ID before mutating any mapping.
            for &page_id in pages {
                if phys.get(page_id).is_none() {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
            }

            if host.ensure_xmem_split(region).is_err() {
                host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return FALSE;
            }

            let start_slot = (va - region.base_va) / PAGE_GRANULARITY;
            let prior_slots: Vec<XMemSlotState> =
                region.slots[start_slot..start_slot + page_count].to_vec();
            let mut failed_idx: Option<(usize, u32)> = None;
            for (i, &page_id) in pages.iter().enumerate() {
                let entry = phys
                    .get(page_id)
                    .expect("page_id pre-validated under phys lock");
                let slot_idx = start_slot + i;
                let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;

                if matches!(region.slots[slot_idx], XMemSlotState::Mapped { .. }) {
                    host.sync_xmem_unmap_from_address_space(target_va);
                    // SAFETY: `target_va` is an active 64 KiB view owned exclusively by `region`.
                    if unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) }.is_err() {
                        failed_idx = Some((i, ERROR_INVALID_ADDRESS));
                        break;
                    }
                    region.slots[slot_idx] = XMemSlotState::Placeholder;
                }

                // SAFETY: `target_va` is a 64 KiB placeholder owned exclusively by `region`.
                if unsafe {
                    host.vmem.map_section_view(
                        &entry.section,
                        entry.offset,
                        target_va,
                        PAGE_GRANULARITY,
                        prot,
                    )
                }
                .is_err()
                {
                    failed_idx = Some((i, ERROR_NOT_ENOUGH_MEMORY));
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
                );
                region.slots[slot_idx] = XMemSlotState::Mapped { page_id, prot };
            }
            if let Some((fail_i, err_code)) = failed_idx {
                // Roll back slots `0..=fail_i` in both `vmem` and `AddressSpace` to their exact
                // pre-call state so mid-loop failure leaves zero partial mutations.
                for (j, &prior) in prior_slots.iter().enumerate().take(fail_i + 1) {
                    let slot_idx = start_slot + j;
                    let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;
                    if matches!(region.slots[slot_idx], XMemSlotState::Mapped { .. }) {
                        host.sync_xmem_unmap_from_address_space(target_va);
                        // SAFETY: `target_va` is a mapped view owned by `region`.
                        let _ = unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) };
                        region.slots[slot_idx] = XMemSlotState::Placeholder;
                    }
                    if let XMemSlotState::Mapped {
                        page_id: old_id,
                        prot: old_prot,
                    } = prior
                        && let Some(old_entry) = phys.get(old_id)
                    {
                        // SAFETY: Restoring prior 64 KiB section view into placeholder `target_va`.
                        if unsafe {
                            host.vmem.map_section_view(
                                &old_entry.section,
                                old_entry.offset,
                                target_va,
                                PAGE_GRANULARITY,
                                old_prot,
                            )
                        }
                        .is_ok()
                        {
                            host.sync_xmem_map_to_address_space(
                                target_va,
                                old_id,
                                old_entry,
                                old_prot,
                                region.reservation_id,
                                slot_idx == 0,
                                region.write_policy,
                            );
                            region.slots[slot_idx] = prior;
                        }
                    }
                }
                host.set_last_error(err_code);
                return FALSE;
            }
            TRUE
        })
    })
}

/// `xmem!XMemUnmapPhysicalPages` (`extern "win64"`): unmaps `page_count` 64 KiB physical views
/// back into `NoAccess` placeholders so the VA range stays reserved.
///
/// # Safety
/// `[virtual_address, virtual_address + page_count * 64 KiB)` must be owned by an active
/// [`XMemVirtualAlloc`] region with no live Rust references into the unmapped range.
pub unsafe extern "win64" fn XMemUnmapPhysicalPages(
    virtual_address: *mut c_void,
    page_count: usize,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let va = virtual_address as usize;
            if va == 0 || !va.is_multiple_of(PAGE_GRANULARITY) || page_count == 0 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let Some(req_bytes) = page_count.checked_mul(PAGE_GRANULARITY) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let Some(req_end) = va.checked_add(req_bytes) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let mut vregions = host.xmem_virtual.lock();
            let Some(region) = vregions.values_mut().find(|r| {
                r.page_count
                    .checked_mul(PAGE_GRANULARITY)
                    .and_then(|bytes| r.base_va.checked_add(bytes))
                    .is_some_and(|end| va >= r.base_va && req_end <= end)
            }) else {
                host.set_last_error(ERROR_INVALID_ADDRESS);
                return FALSE;
            };
            let start_slot = (va - region.base_va) / PAGE_GRANULARITY;
            for i in 0..page_count {
                let slot_idx = start_slot + i;
                if matches!(region.slots[slot_idx], XMemSlotState::Mapped { .. }) {
                    let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;
                    host.sync_xmem_unmap_from_address_space(target_va);
                    // SAFETY: `target_va` is an active 64 KiB mapped view owned by `region`.
                    if unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) }.is_err() {
                        host.set_last_error(ERROR_INVALID_ADDRESS);
                        return FALSE;
                    }
                    region.slots[slot_idx] = XMemSlotState::Placeholder;
                }
            }
            TRUE
        })
    })
}

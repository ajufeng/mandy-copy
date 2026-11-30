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
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;

use vk_os_pal::{PAGE_GRANULARITY, VirtualMemoryPal};

use crate::abi::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE, MEM_COMMIT,
    MEM_RESERVE, PAGE_READWRITE, TRUE, checked_slice, checked_slice_mut, hle_ffi_guard,
    win32_prot_to_pal,
};
use crate::host_state::{XMemHeapBlock, XMemSlotState, with_active_host};

const XMEM_DEFAULT_ALIGN: usize = 64;
const XMEM_MAX_ALIGN: usize = 4 * 1024 * 1024;
const XMEM_ATTR_ALLOC_32BIT: u64 = 1u64 << 33;
const XMEM_VMEM_ATTR_ADDRESS_32BIT: u64 = 4;

thread_local! {
    static XMEM_HOOK_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

struct XMemHookReentrancyGuard;

impl XMemHookReentrancyGuard {
    fn try_enter() -> Option<Self> {
        XMEM_HOOK_ACTIVE.with(|flag| {
            if flag.get() {
                None
            } else {
                flag.set(true);
                Some(Self)
            }
        })
    }
}

impl Drop for XMemHookReentrancyGuard {
    fn drop(&mut self) {
        XMEM_HOOK_ACTIVE.with(|flag| flag.set(false));
    }
}

fn decode_xmem_align(size: usize, dw_alloc_attributes: u64) -> usize {
    let shift = ((dw_alloc_attributes >> 24) & 0x1F) as u32;
    let attr_align = if shift == 0 {
        XMEM_DEFAULT_ALIGN
    } else {
        (1usize << shift.min(22)).clamp(XMEM_DEFAULT_ALIGN, XMEM_MAX_ALIGN)
    };
    let size_align = if size >= PAGE_GRANULARITY {
        PAGE_GRANULARITY
    } else {
        XMEM_DEFAULT_ALIGN
    };
    attr_align.max(size_align)
}

pub use crate::xbox_shims_dispatch::xmem_ext::{
    XMemAllocDefault, XMemFreeDefault, XMemGetWorkingSetStatistics, XMemIsToolsMemAvailable,
    XMemMapPhysicalPagesScatter, XMemTransferMemory, XMemVirtualQuery,
};
pub use crate::xmem_vmem::{
    XMemAllocatePhysicalPagesXbox, XMemMapPhysicalPagesXbox, XMemVirtualAllocXbox,
};

/// Direct default allocator backing `XMemAllocDefault` and the non-hook fallback of `XMemAlloc`.
pub(crate) fn xmem_alloc_default_impl(dw_size: usize, dw_alloc_attributes: u64) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let size = dw_size.max(1);
            if (dw_alloc_attributes & XMEM_ATTR_ALLOC_32BIT) != 0 {
                // SAFETY: Allocates a committed `< 4 GiB` zeroed region tracked in `xmem_virtual`
                // and released cleanly by `xmem_free_default_impl`.
                return unsafe {
                    XMemVirtualAllocXbox(
                        ptr::null_mut(),
                        size,
                        MEM_RESERVE | MEM_COMMIT,
                        XMEM_VMEM_ATTR_ADDRESS_32BIT,
                        PAGE_READWRITE,
                    )
                };
            }
            let align = decode_xmem_align(size, dw_alloc_attributes);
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

/// Direct default deallocator backing `XMemFreeDefault` and the non-hook fallback of `XMemFree`.
///
/// # Safety
/// `p_address` must be null or a live pointer previously returned by `XMemAlloc*` /
/// `XMemVirtualAlloc` with no remaining references.
pub(crate) unsafe fn xmem_free_default_impl(p_address: *mut c_void, _dw_alloc_attributes: u64) {
    hle_ffi_guard((), || {
        if p_address.is_null() {
            return;
        }
        with_active_host((), |host| {
            let addr = p_address as usize;
            if let Some(blk) = host.xmem_heap.lock().remove(&addr) {
                // SAFETY: `blk.ptr` was allocated with `blk.layout` by `XMemAlloc*` and just removed.
                unsafe {
                    dealloc(blk.ptr, blk.layout);
                }
                return;
            }
            let _ = free_xmem_virtual_region(host, addr);
        });
    });
}

/// `xmem!XMemAlloc` (`extern "win64"`): routes through title-exported `__XMemAllocationHooks__`
/// when installed, otherwise allocates via [`XMemAllocDefault`] honoring alignment and
/// 32-bit attribute bits.
pub extern "win64" fn XMemAlloc(dw_size: usize, dw_alloc_attributes: u64) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        let hook_fn = with_active_host(None, |host| {
            let ptr = host.xmem_allocation_hooks();
            if ptr.is_null() || !ptr.is_aligned() {
                None
            } else {
                // SAFETY: Registered via `set_xmem_allocation_hooks` from a live mapped module
                // that outlives the active host scope.
                unsafe { (*ptr).alloc }
            }
        });
        if let Some(alloc_fn) = hook_fn
            && let Some(_guard) = XMemHookReentrancyGuard::try_enter()
        {
            // SAFETY: Guest-exported `extern "win64"` `__XMemAllocationHooks__::alloc` callback.
            return unsafe { alloc_fn(dw_size, dw_alloc_attributes) };
        }
        xmem_alloc_default_impl(dw_size, dw_alloc_attributes)
    })
}

/// `xmem!XMemFree` (`extern "win64"`): routes through title-exported `__XMemAllocationHooks__`
/// when installed, otherwise frees via [`XMemFreeDefault`].
///
/// # Safety
/// `p_address` must be null or a live pointer previously returned by [`XMemAlloc`] /
/// [`XMemVirtualAlloc`] with no remaining references.
pub unsafe extern "win64" fn XMemFree(p_address: *mut c_void, dw_alloc_attributes: u64) {
    hle_ffi_guard((), || {
        if p_address.is_null() {
            return;
        }
        let hook_fn = with_active_host(None, |host| {
            let ptr = host.xmem_allocation_hooks();
            if ptr.is_null() || !ptr.is_aligned() {
                None
            } else {
                // SAFETY: Registered via `set_xmem_allocation_hooks` from a live mapped module
                // that outlives the active host scope.
                unsafe { (*ptr).free }
            }
        });
        if let Some(free_fn) = hook_fn
            && let Some(_guard) = XMemHookReentrancyGuard::try_enter()
        {
            // SAFETY: Guest-exported `extern "win64"` `__XMemAllocationHooks__::free` callback.
            unsafe { free_fn(p_address, dw_alloc_attributes) };
            return;
        }
        // SAFETY: Caller upholds `xmem_free_default_impl` pointer lifetime requirements.
        unsafe { xmem_free_default_impl(p_address, dw_alloc_attributes) }
    });
}

/// Atomically removes and releases an `XMemVirtualAlloc` region at `addr` (returns `true` if
/// found and released). Mirrors `HleHostState::drop`'s O(1) Linux `release_placeholder` path
/// after unmapping any `Mapped` slots from `AddressSpace`.
pub(crate) fn free_xmem_virtual_region(host: &crate::host_state::HleHostState, addr: usize) -> bool {
    let Some(reg) = host.xmem_virtual.lock().remove(&addr) else {
        return false;
    };
    if crate::xmem_vmem::vmem_trace_enabled() {
        eprintln!(
            "[vmem] free_xmem_virtual_region base={:#x} pages={}",
            reg.base_va, reg.page_count
        );
    }
    let total_bytes = reg.page_count * PAGE_GRANULARITY;
    #[cfg(target_os = "linux")]
    {
        for (i, slot) in reg.slots.iter().enumerate() {
            if matches!(*slot, XMemSlotState::Mapped { .. }) {
                host.sync_xmem_unmap_from_address_space(reg.base_va + i * PAGE_GRANULARITY);
            }
        }
        // SAFETY: Entire contiguous `[reg.base_va, reg.base_va + total_bytes)` region was removed
        // exclusively from `xmem_virtual`; single `munmap` releases all subranges in O(1).
        unsafe {
            let _ = host.vmem.release_placeholder(reg.base_va, total_bytes);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        if !reg.split_into_granules
            && reg.slots.iter().all(|s| *s == XMemSlotState::Placeholder)
        {
            // SAFETY: Unsplit placeholder region removed exclusively from `xmem_virtual`.
            unsafe {
                let _ = host.vmem.release_placeholder(reg.base_va, total_bytes);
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
    }
    if !reg.owned_pages.is_empty() {
        let mut phys = host.xmem_phys.lock();
        for id in reg.owned_pages {
            host.sync_xmem_free_page_in_address_space(id);
            let _ = phys.free_page(id);
        }
    }
    true
}

/// `xmem!XMemVirtualAlloc` (`extern "win64"`, 4-arg Rust helper delegating to
/// `xmem_vmem::xmem_virtual_alloc_impl`; guest PE imports bind to [`XMemVirtualAllocXbox`]).
///
/// # Safety
/// `lp_address` is treated as an optional 64 KiB-aligned VA hint or placeholder subrange.
pub unsafe extern "win64" fn XMemVirtualAlloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    crate::xmem_vmem::xmem_virtual_alloc_impl(lp_address, dw_size, fl_allocation_type, 0, fl_protect)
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
            if crate::xmem_vmem::vmem_trace_enabled() {
                eprintln!(
                    "[vmem] XMemMapPhysicalPages va={va:#x} pages={page_count} prot={fl_protect:#x}"
                );
            }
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

                let (map_prot, initially_guarded) =
                    crate::xmem_vmem::initial_xmem_map_prot(host, page_id, prot);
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
                    initially_guarded,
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
                                false,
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
            if crate::xmem_vmem::vmem_trace_enabled() {
                eprintln!("[vmem] XMemUnmapPhysicalPages va={va:#x} pages={page_count}");
            }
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

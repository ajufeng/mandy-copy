//! Extended Xbox Series `xmem.dll` `extern "win64"` exports:
//! - `XMemAllocDefault` / `XMemFreeDefault`
//! - `XMemGetWorkingSetStatistics` (honoring `LEONIDA_TITLE_MEMORY_MB` clamped `[2048, 65536]` MiB)
//! - `XMemIsToolsMemAvailable` (`FALSE` on retail PC)
//! - `XMemMapPhysicalPagesScatter` (atomic 64 KiB scatter map/unmap via `XMemPhysicalPool` + `AddressSpace`)
//! - `XMemTransferMemory` (`TRUE` without mutating `LastError`)
//! - `XMemVirtualQuery` (48-byte `MEMORY_BASIC_INFORMATION` + zero-filled tail up to 64 bytes)

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

use vk_os_pal::{PAGE_GRANULARITY, PageProt, VirtualMemoryPal};

use crate::abi::{
    CURRENT_PROCESS_PSEUDO_HANDLE, ERROR_INVALID_ADDRESS, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE, MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE,
    MemoryBasicInformation, PAGE_NOACCESS, PAGE_READWRITE, TRUE, checked_slice, hle_ffi_guard,
    pal_prot_to_win32,
};
use crate::host_state::{HleHostState, XMemSlotState, with_active_host};
use crate::xmem::{xmem_alloc_default_impl, xmem_free_default_impl};

const DEFAULT_TITLE_MEMORY_FALLBACK: u64 = 12 * 1024 * 1024 * 1024;
const MIN_TITLE_MEMORY_MIB: u64 = 2048;
const MAX_TITLE_MEMORY_MIB: u64 = 65_536;
const XMEM_VIRTUAL_QUERY_OUT_MAX: usize = 64;
/// Exclusive upper bound of Windows x86-64 canonical user-space virtual addresses.
const WIN64_USER_VA_LIMIT: usize = 0x0000_8000_0000_0000;

/// `xmem!XMemAllocDefault` (`extern "win64"`): direct default allocator bypassing title hooks
/// (`__XMemAllocationHooks__`) while honoring alignment and 32-bit attribute bits.
pub extern "win64" fn XMemAllocDefault(dw_size: usize, dw_alloc_attributes: u64) -> *mut c_void {
    xmem_alloc_default_impl(dw_size, dw_alloc_attributes)
}

/// `xmem!XMemFreeDefault` (`extern "win64"`): direct default deallocator bypassing title hooks.
///
/// # Safety
/// `p_address` must be null or a live pointer previously returned by `XMemAlloc*` /
/// `XMemVirtualAlloc` with no remaining references.
pub unsafe extern "win64" fn XMemFreeDefault(p_address: *mut c_void, dw_alloc_attributes: u64) {
    // SAFETY: Caller upholds `xmem_free_default_impl` pointer lifetime requirements.
    unsafe { xmem_free_default_impl(p_address, dw_alloc_attributes) }
}

fn parse_title_memory_override() -> Option<u64> {
    let raw = std::env::var("LEONIDA_TITLE_MEMORY_MB").ok()?;
    let trimmed = raw.as_str();
    if trimmed.is_empty() || trimmed.starts_with('+') || trimmed.starts_with('-') {
        return None;
    }
    let mib: u64 = trimmed.parse().ok()?;
    if mib == 0 {
        return None;
    }
    let clamped = mib.clamp(MIN_TITLE_MEMORY_MIB, MAX_TITLE_MEMORY_MIB);
    Some(clamped * 1024 * 1024)
}

fn host_working_set_bytes(host: &HleHostState) -> u64 {
    let heap_bytes: u64 = host
        .xmem_heap
        .lock()
        .values()
        .map(|b| b.layout.size() as u64)
        .sum();
    let (live_pages, _, _) = host.xmem_phys.lock().stats();
    let phys_bytes = (live_pages as u64).saturating_mul(PAGE_GRANULARITY as u64);
    let vmem_bytes: u64 = host
        .vmem_regions
        .lock()
        .values()
        .map(|r| {
            let committed = r.granule_committed.iter().filter(|&&c| c).count() as u64;
            committed.saturating_mul(PAGE_GRANULARITY as u64)
        })
        .sum();
    let tracked = heap_bytes
        .saturating_add(phys_bytes)
        .saturating_add(vmem_bytes);

    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
            && let Some(rss_pages) = statm
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u64>().ok())
        {
            // SAFETY: `sysconf(_SC_PAGESIZE)` is always safe to call on Linux.
            let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_bytes = if page_sz > 0 { page_sz as u64 } else { 4096 };
            return rss_pages.saturating_mul(page_bytes).max(tracked);
        }
    }
    tracked
}

/// `xmem!XMemGetWorkingSetStatistics` (`extern "win64"`).
///
/// Writes only the 16-byte header (`+0`: total title memory bytes honoring
/// `LEONIDA_TITLE_MEMORY_MB` clamped to `[2048, 65536]` MiB; `+8`: current working set bytes),
/// leaving bytes `16..63` untouched. Returns `FALSE` on null `p_stats`.
///
/// # Safety
/// When non-null, `p_stats` must point to at least 16 writable bytes.
pub unsafe extern "win64" fn XMemGetWorkingSetStatistics(
    _kind: u32,
    p_stats: *mut c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        if p_stats.is_null() {
            return FALSE;
        }
        let (default_total, working_set) = with_active_host(
            (DEFAULT_TITLE_MEMORY_FALLBACK, 0u64),
            |host| {
                let total = host.console_device_type().total_phys_bytes();
                let ws = host_working_set_bytes(host);
                (total, ws)
            },
        );
        let total_memory = parse_title_memory_override().unwrap_or(default_total);
        let mut hdr = [0u8; 16];
        hdr[0..8].copy_from_slice(&total_memory.to_le_bytes());
        hdr[8..16].copy_from_slice(&working_set.to_le_bytes());
        // SAFETY: `p_stats` verified non-null; caller provides at least 16 writable bytes and
        // bytes `16..63` are intentionally left untouched.
        unsafe {
            ptr::copy_nonoverlapping(hdr.as_ptr(), p_stats.cast::<u8>(), hdr.len());
        }
        TRUE
    })
}

/// `xmem!XMemIsToolsMemAvailable` (`extern "win64"`): retail PC has no devkit tools memory.
pub extern "win64" fn XMemIsToolsMemAvailable() -> i32 {
    FALSE
}

/// `xmem!XMemTransferMemory` (`extern "win64"`): PC has no title/system partition split, so
/// returns `TRUE` immediately without modifying `LastError`.
pub extern "win64" fn XMemTransferMemory(_transfer_type: u32, _size: usize) -> i32 {
    TRUE
}

fn query_xmem_mbi(host: &HleHostState, addr: usize) -> Option<MemoryBasicInformation> {
    const PAGE_4K: usize = 0x1000;
    let page_base = addr & !(PAGE_4K - 1);

    // 1. Check `XMemVirtualAlloc` regions.
    let vregions = host.xmem_virtual.lock();
    for reg in vregions.values() {
        let Some(len) = reg.page_count.checked_mul(PAGE_GRANULARITY) else {
            continue;
        };
        let Some(end) = reg.base_va.checked_add(len) else {
            continue;
        };
        if addr >= reg.base_va && addr < end {
            let start_slot = (page_base.saturating_sub(reg.base_va)) / PAGE_GRANULARITY;
            let first = reg.slots[start_slot];
            let mut end_slot = start_slot + 1;
            let same_class = |a: XMemSlotState, b: XMemSlotState| -> bool {
                match (a, b) {
                    (XMemSlotState::Placeholder, XMemSlotState::Placeholder) => true,
                    (
                        XMemSlotState::Mapped { prot: pa, .. },
                        XMemSlotState::Mapped { prot: pb, .. },
                    ) => pa == pb,
                    _ => false,
                }
            };
            while end_slot < reg.slots.len() && same_class(first, reg.slots[end_slot]) {
                end_slot += 1;
            }
            let run_end = reg.base_va + end_slot * PAGE_GRANULARITY;
            let (state, protect) = match first {
                XMemSlotState::Placeholder => (MEM_RESERVE, PAGE_NOACCESS),
                XMemSlotState::Mapped { prot, .. } => (MEM_COMMIT, pal_prot_to_win32(prot)),
            };
            return Some(MemoryBasicInformation {
                base_address: page_base,
                allocation_base: reg.base_va,
                allocation_protect: PAGE_READWRITE,
                partition_id: 0,
                _pad0: 0,
                region_size: run_end.saturating_sub(page_base),
                state,
                protect,
                mem_type: MEM_PRIVATE,
                _pad1: 0,
            });
        }
    }
    drop(vregions);

    // 2. Check `XMemAlloc` heap allocations.
    let heap = host.xmem_heap.lock();
    for (&base, blk) in heap.iter() {
        let Some(end) = base.checked_add(blk.layout.size()) else {
            continue;
        };
        if addr >= base && addr < end {
            let region_end = end.checked_next_multiple_of(PAGE_4K).unwrap_or(end);
            let region_size = region_end.saturating_sub(page_base);
            return Some(MemoryBasicInformation {
                base_address: page_base,
                allocation_base: base,
                allocation_protect: PAGE_READWRITE,
                partition_id: 0,
                _pad0: 0,
                region_size,
                state: MEM_COMMIT,
                protect: PAGE_READWRITE,
                mem_type: MEM_PRIVATE,
                _pad1: 0,
            });
        }
    }
    None
}

/// `xmem!XMemVirtualQuery` (`extern "win64"`, 3-arg measured Xbox ABI).
///
/// Always zero-fills the 64-byte output buffer at `lp_buffer`, writes the 48-byte
/// [`MemoryBasicInformation`] prefix, and returns `48`, or `0` on invalid handle, null buffer,
/// null address, or non-user-space address (`>= 0x0000_8000_0000_0000`).
///
/// # Safety
/// `lp_buffer` must point to at least 64 writable bytes when non-null.
pub unsafe extern "win64" fn XMemVirtualQuery(
    h_process: usize,
    lp_address: *const c_void,
    lp_buffer: *mut c_void,
) -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let mbi_size = size_of::<MemoryBasicInformation>();
            if lp_buffer.is_null() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            // SAFETY: Caller supplies at least `XMEM_VIRTUAL_QUERY_OUT_MAX` (64) writable bytes.
            unsafe {
                ptr::write_bytes(lp_buffer.cast::<u8>(), 0, XMEM_VIRTUAL_QUERY_OUT_MAX);
            }
            if h_process != 0 && h_process != CURRENT_PROCESS_PSEUDO_HANDLE {
                host.set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
            let addr = lp_address as usize;
            if addr == 0 || addr >= WIN64_USER_VA_LIMIT {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let info = query_xmem_mbi(host, addr)
                .unwrap_or_else(|| host.query_memory_basic_info(addr));
            // SAFETY: `lp_buffer` has 64 >= `mbi_size` (48) writable bytes; unaligned write
            // safely supports arbitrary caller alignment.
            unsafe {
                ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&info).cast::<u8>(),
                    lp_buffer.cast::<u8>(),
                    mbi_size,
                );
            }
            // Console `XMemVirtualQuery` writes `flags` at `+0x30` (`3` = `GRAPHICS` for committed
            // GPU-reachable pages, `0` otherwise), leaving `+0x38..+0x40` zeroed.
            const XMEM_GRAPHICS_FLAG: u64 = 3;
            let flags = if info.state == MEM_COMMIT {
                XMEM_GRAPHICS_FLAG
            } else {
                0
            };
            // SAFETY: `lp_buffer` has 64 writable bytes; `+0x30..+0x38` is in bounds and unaligned-safe.
            unsafe {
                ptr::copy_nonoverlapping(
                    flags.to_le_bytes().as_ptr(),
                    lp_buffer.cast::<u8>().add(mbi_size),
                    size_of::<u64>(),
                );
            }
            mbi_size
        })
    })
}

/// `xmem!XMemMapPhysicalPagesScatter` (`extern "win64"`, 3-arg measured Xbox ABI).
///
/// Scatter-maps or unmaps `ul_page_count` individual 64 KiB physical pages across arbitrary
/// `XMemVirtualAlloc` virtual addresses (`RCX = p_virtual_addresses`, `EDX = ul_page_count`,
/// `R8 = p_page_numbers`), inheriting `PageProt::ReadWrite` view protection:
/// - `p_page_numbers == NULL` or `p_page_numbers[i] == 0` unmaps `p_virtual_addresses[i]` back
///   into a reserved placeholder.
/// - Non-zero `p_page_numbers[i]` maps that 64 KiB physical page from `XMemPhysicalPool` at
///   `p_virtual_addresses[i]` and synchronizes with any attached [`vk_memory::AddressSpace`].
///
/// Pre-validates every virtual address, region membership, and physical page ID before mutating
/// any slot, with full reverse rollback on mid-loop OS failure.
///
/// # Safety
/// `p_virtual_addresses` must point to `ul_page_count` readable pointers; when non-null,
/// `p_page_numbers` must point to `ul_page_count` readable `u64` page numbers.
pub unsafe extern "win64" fn XMemMapPhysicalPagesScatter(
    p_virtual_addresses: *const *mut c_void,
    ul_page_count: u32,
    p_page_numbers: *const u64,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let count = ul_page_count as usize;
            if count == 0 {
                return TRUE;
            }
            // SAFETY: Validated non-null, aligned, and `isize::MAX`-bounded.
            let Some(vas) = (unsafe { checked_slice(p_virtual_addresses, count) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            let pages_opt = if p_page_numbers.is_null() {
                None
            } else {
                // SAFETY: Validated non-null, aligned, and `isize::MAX`-bounded.
                let Some(slice) = (unsafe { checked_slice(p_page_numbers, count) }) else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                };
                Some(slice)
            };

            let prot = PageProt::ReadWrite;
            let mut vregions = host.xmem_virtual.lock();
            let phys = host.xmem_phys.lock();

            // 1. Pre-validate every VA, owning region, and non-zero physical page ID.
            let mut ops: Vec<(usize, usize, u64)> = Vec::with_capacity(count);
            for (i, &va_ptr) in vas.iter().enumerate() {
                let va = va_ptr as usize;
                if va == 0 || !va.is_multiple_of(PAGE_GRANULARITY) {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
                let Some(req_end) = va.checked_add(PAGE_GRANULARITY) else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                };
                let Some((&reg_base, region)) = vregions.iter().find(|(_, r)| {
                    r.page_count
                        .checked_mul(PAGE_GRANULARITY)
                        .and_then(|bytes| r.base_va.checked_add(bytes))
                        .is_some_and(|end| va >= r.base_va && req_end <= end)
                }) else {
                    host.set_last_error(ERROR_INVALID_ADDRESS);
                    return FALSE;
                };
                let page_id = pages_opt.map_or(0u64, |p| p[i]);
                if page_id != 0 && phys.get(page_id).is_none() {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return FALSE;
                }
                let slot_idx = (va - region.base_va) / PAGE_GRANULARITY;
                ops.push((reg_base, slot_idx, page_id));
            }

            // 2. Ensure every referenced region is split into 64 KiB placeholder granules.
            for &(reg_base, _, _) in &ops {
                if let Some(region) = vregions.get_mut(&reg_base)
                    && host.ensure_xmem_split(region).is_err()
                {
                    host.set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return FALSE;
                }
            }

            // 3. Apply each scatter map/unmap while recording prior state for atomic rollback.
            let mut undo: Vec<(usize, usize, XMemSlotState)> = Vec::with_capacity(ops.len());
            let mut fail_err: Option<u32> = None;

            for &(reg_base, slot_idx, page_id) in &ops {
                let region = vregions
                    .get_mut(&reg_base)
                    .expect("region base pre-validated under xmem_virtual lock");
                let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;
                let prior = region.slots[slot_idx];

                if matches!(prior, XMemSlotState::Mapped { .. }) {
                    // SAFETY: `target_va` is an active 64 KiB mapped view owned by `region`.
                    if unsafe { host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true) }.is_err() {
                        // Do not record this untouched slot in `undo` so rollback avoids a
                        // redundant `unmap_view` on the slot that failed to unmap.
                        fail_err = Some(ERROR_INVALID_ADDRESS);
                        break;
                    }
                    host.sync_xmem_unmap_from_address_space(target_va);
                    region.slots[slot_idx] = XMemSlotState::Placeholder;
                }
                undo.push((reg_base, slot_idx, prior));

                if page_id != 0 {
                    let entry = phys
                        .get(page_id)
                        .expect("page_id pre-validated under xmem_phys lock");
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
                        fail_err = Some(ERROR_NOT_ENOUGH_MEMORY);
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
            }

            if let Some(err_code) = fail_err {
                for (reg_base, slot_idx, prior) in undo.into_iter().rev() {
                    if let Some(region) = vregions.get_mut(&reg_base) {
                        let target_va = region.base_va + slot_idx * PAGE_GRANULARITY;
                        if matches!(region.slots[slot_idx], XMemSlotState::Mapped { .. }) {
                            host.sync_xmem_unmap_from_address_space(target_va);
                            // SAFETY: `target_va` is a mapped view owned by `region`.
                            let _ = unsafe {
                                host.vmem.unmap_view(target_va, PAGE_GRANULARITY, true)
                            };
                            region.slots[slot_idx] = XMemSlotState::Placeholder;
                        }
                        if let XMemSlotState::Mapped {
                            page_id: old_id,
                            prot: old_prot,
                        } = prior
                            && let Some(old_entry) = phys.get(old_id)
                        {
                            // SAFETY: Restoring prior 64 KiB section view into placeholder.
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
                }
                host.set_last_error(err_code);
                if crate::xmem_vmem::vmem_trace_enabled() {
                    eprintln!(
                        "[vmem] XMemMapPhysicalPagesScatter count={count} FAILED err={err_code:#x}"
                    );
                }
                return FALSE;
            }
            if crate::xmem_vmem::vmem_trace_enabled() {
                let first_va = vas.first().map_or(0usize, |&p| p as usize);
                eprintln!(
                    "[vmem] XMemMapPhysicalPagesScatter count={count} first_va={first_va:#x} -> TRUE"
                );
            }
            TRUE
        })
    })
}

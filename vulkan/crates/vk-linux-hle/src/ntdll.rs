//! Structured x64 unwind tables (`RtlAddFunctionTable`, `RtlDeleteFunctionTable`,
//! `RtlLookupFunctionEntry`), `ntdll!NtQueryVirtualMemory`, and system/memory queries
//! (`GetSystemInfo`, `GlobalMemoryStatusEx`), all `extern "win64"`.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use vk_linux_loader::{RuntimeFunction, SectionProtection};
use vk_os_pal::PAGE_GRANULARITY;

use crate::abi::{
    CURRENT_PROCESS_PSEUDO_HANDLE, ERROR_INVALID_PARAMETER, FALSE, MEM_COMMIT, MEM_FREE, MEM_IMAGE,
    MEM_PRIVATE, MEM_RESERVE, MemoryBasicInformation, MemoryStatusEx, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    STATUS_INFO_LENGTH_MISMATCH, STATUS_INVALID_HANDLE, STATUS_INVALID_INFO_CLASS,
    STATUS_INVALID_PARAMETER, STATUS_SUCCESS, SystemInfo, TRUE, checked_mut, checked_slice,
    checked_write, hle_ffi_guard,
};
use crate::host_state::{HleHostState, with_active_host};

/// Windows `PROCESSOR_ARCHITECTURE_AMD64`.
const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
/// Windows `PROCESSOR_AMD_X8664`.
const PROCESSOR_TYPE_AMD64: u32 = 8664;
/// `MemoryBasicInformation` class for `NtQueryVirtualMemory`.
const MEMORY_BASIC_INFORMATION_CLASS: u32 = 0;

/// One dynamic `.pdata` function table registered via [`RtlAddFunctionTable`].
pub struct RegisteredFunctionTable {
    /// Original guest table address used as key for [`RtlDeleteFunctionTable`].
    pub guest_table_addr: usize,
    /// Image/JIT base address relative to which `RuntimeFunction` RVAs are measured.
    pub base_address: u64,
    /// Arena-pinned immutable slice of `RUNTIME_FUNCTION` entries.
    ///
    /// Also retained inside `HleHostState::unwind_arena` until host teardown (after all guest
    /// threads join) so concurrent [`RtlDeleteFunctionTable`] can never free an entry while
    /// another thread dereferences a pointer returned by [`RtlLookupFunctionEntry`].
    pub entries: Arc<[RuntimeFunction]>,
}

/// Arena-pinned cache of static `.pdata` entries from mapped PE modules so
/// [`RtlLookupFunctionEntry`] can return a valid stable `*const RuntimeFunction`.
pub struct StaticPdataEntry {
    pub base_address: u64,
    pub mapped_len: usize,
    pub entries: Arc<[RuntimeFunction]>,
}

fn query_image_sections_mbi(
    page_base: usize,
    mapped_base: usize,
    mapped_len: usize,
    sections: &[SectionProtection],
) -> MemoryBasicInformation {
    const PAGE_4K: usize = 0x1000;
    let prot_for_rva = |rva: usize| -> u32 {
        let mut found = false;
        let (mut r, mut w, mut x) = (false, false, false);
        for s in sections {
            let start = s.virtual_address as usize;
            let end = start.saturating_add(s.mapped_len);
            if rva >= start && rva < end {
                found = true;
                r |= s.read;
                w |= s.write;
                x |= s.execute;
            }
        }
        if !found {
            return PAGE_READONLY;
        }
        match (r, w, x) {
            (_, true, true) => PAGE_EXECUTE_READWRITE,
            (_, false, true) => PAGE_EXECUTE_READ,
            (_, true, false) => PAGE_READWRITE,
            (true, false, false) => PAGE_READONLY,
            (false, false, false) => PAGE_NOACCESS,
        }
    };
    let start_rva = page_base - mapped_base;
    let protect = prot_for_rva(start_rva);
    let mut end_rva = start_rva.saturating_add(PAGE_4K).min(mapped_len);
    while end_rva < mapped_len && prot_for_rva(end_rva) == protect {
        end_rva = end_rva.saturating_add(PAGE_4K).min(mapped_len);
    }
    MemoryBasicInformation {
        base_address: page_base,
        allocation_base: mapped_base,
        allocation_protect: PAGE_EXECUTE_READ,
        partition_id: 0,
        _pad0: 0,
        region_size: end_rva.saturating_sub(start_rva),
        state: MEM_COMMIT,
        protect,
        mem_type: MEM_IMAGE,
        _pad1: 0,
    }
}

impl HleHostState {
    /// Queries a 48-byte [`MemoryBasicInformation`] snapshot for `addr` across both tracked
    /// `VirtualAlloc` regions and mapped PE images, returning 4 KiB page-aligned `base_address`
    /// and exact contiguous same-state/same-protection `region_size`.
    pub(crate) fn query_memory_basic_info(&self, addr: usize) -> MemoryBasicInformation {
        const PAGE_4K: usize = 0x1000;
        let page_base = addr & !(PAGE_4K - 1);
        let regions = self.vmem_regions.lock();
        if let Some(reg) = regions
            .values()
            .find(|r| addr >= r.base && addr < r.base.saturating_add(r.size))
        {
            let start_idx = (page_base.saturating_sub(reg.base)) / PAGE_GRANULARITY;
            let committed = reg.granule_committed[start_idx];
            let prot = reg.granule_protect[start_idx];
            let mut end_idx = start_idx + 1;
            while end_idx < reg.granule_committed.len()
                && reg.granule_committed[end_idx] == committed
                && reg.granule_protect[end_idx] == prot
            {
                end_idx += 1;
            }
            let run_end = reg.base + end_idx * PAGE_GRANULARITY;
            return MemoryBasicInformation {
                base_address: page_base,
                allocation_base: reg.base,
                allocation_protect: reg.allocation_protect,
                partition_id: 0,
                _pad0: 0,
                region_size: run_end.saturating_sub(page_base),
                state: if committed { MEM_COMMIT } else { MEM_RESERVE },
                protect: prot,
                mem_type: MEM_PRIVATE,
                _pad1: 0,
            };
        }
        drop(regions);

        if let Some(table) = self.loaded_modules.lock().as_ref()
            && let Some(module) = table.lookup_by_addr(addr)
        {
            return query_image_sections_mbi(
                page_base,
                module.mapped_base(),
                module.mapped_len(),
                module.section_protections(),
            );
        }

        if let Some(meta) = self.main_module_meta.lock().as_ref()
            && addr >= meta.mapped_base
            && addr < meta.mapped_base.saturating_add(meta.mapped_len)
        {
            return query_image_sections_mbi(
                page_base,
                meta.mapped_base,
                meta.mapped_len,
                &meta.section_protections,
            );
        }

        MemoryBasicInformation {
            base_address: page_base,
            allocation_base: 0,
            allocation_protect: 0,
            partition_id: 0,
            _pad0: 0,
            region_size: PAGE_GRANULARITY,
            state: MEM_FREE,
            protect: PAGE_NOACCESS,
            mem_type: 0,
            _pad1: 0,
        }
    }
}

/// `ntdll!RtlAddFunctionTable` / `kernelbase!RtlAddFunctionTable` (`extern "win64"`).
///
/// Registers a dynamic `.pdata` [`RuntimeFunction`] table in [`HleHostState`] for structured x64
/// stack unwinding.
///
/// # Safety
/// `function_table` must point to `entry_count` readable [`RuntimeFunction`] entries.
pub unsafe extern "win64" fn RtlAddFunctionTable(
    function_table: *const RuntimeFunction,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let count = entry_count as usize;
            if function_table.is_null() || count == 0 || count > 1_000_000 {
                return 0;
            }
            // SAFETY: Validated non-null, aligned, and bounded count.
            let Some(slice) = (unsafe { checked_slice(function_table, count) }) else {
                return 0;
            };
            let guest_table_addr = function_table as usize;
            let entries: Arc<[RuntimeFunction]> = Arc::from(slice);
            // Retain an immutable clone in the append-only host unwind arena so pointers returned
            // by concurrent `RtlLookupFunctionEntry` calls remain valid even after deletion.
            host.unwind_arena.lock().push(Arc::clone(&entries));
            let mut tables = host.unwind_tables.lock();
            tables.retain(|t| t.guest_table_addr != guest_table_addr);
            tables.push(RegisteredFunctionTable {
                guest_table_addr,
                base_address,
                entries,
            });
            drop(tables);
            host.sync_trap_modules_snapshot();
            1
        })
    })
}

/// `ntdll!RtlDeleteFunctionTable` / `kernelbase!RtlDeleteFunctionTable` (`extern "win64"`).
pub extern "win64" fn RtlDeleteFunctionTable(function_table: *const RuntimeFunction) -> u8 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let target = function_table as usize;
            if target == 0 {
                return 0;
            }
            let mut tables = host.unwind_tables.lock();
            let before = tables.len();
            tables.retain(|t| t.guest_table_addr != target);
            let removed = tables.len() < before;
            drop(tables);
            if removed {
                host.sync_trap_modules_snapshot();
            }
            u8::from(removed)
        })
    })
}

/// `ntdll!RtlLookupFunctionEntry` / `kernelbase!RtlLookupFunctionEntry` (`extern "win64"`).
///
/// Searches both dynamically registered function tables ([`RtlAddFunctionTable`]) and static
/// `.pdata` tables of mapped PE modules registered with [`HleHostState`].
///
/// # Safety
/// `image_base` must be a valid 8-byte aligned writable `*mut u64`; `_history_table` may be null.
pub unsafe extern "win64" fn RtlLookupFunctionEntry(
    control_pc: u64,
    image_base: *mut u64,
    _history_table: *mut c_void,
) -> *const RuntimeFunction {
    hle_ffi_guard(ptr::null(), || {
        with_active_host(ptr::null(), |host| {
            // 1. Search dynamic tables registered via `RtlAddFunctionTable`.
            {
                let tables = host.unwind_tables.lock();
                for tbl in tables.iter() {
                    if let Some(delta) = control_pc.checked_sub(tbl.base_address)
                        && let Ok(rva) = u32::try_from(delta)
                    {
                        for (idx, rf) in tbl.entries.iter().enumerate() {
                            if rva >= rf.begin_rva && rva < rf.end_rva {
                                // SAFETY: `checked_write` validates non-null and alignment.
                                unsafe { checked_write(image_base, tbl.base_address) };
                                // Return pointer into the append-only `Arc<[RuntimeFunction]>`
                                // pinned in `host.unwind_arena` (valid across concurrent deletes
                                // until `HleHostState::drop` joins all guest threads).
                                // SAFETY: `idx < tbl.entries.len()`.
                                return unsafe { tbl.entries.as_ptr().add(idx) };
                            }
                        }
                    }
                }
            }

            // 2. Search static `.pdata` tables from mapped PE modules.
            {
                let pdata = host.static_pdata.lock();
                for tbl in pdata.iter() {
                    if let Some(delta) = control_pc.checked_sub(tbl.base_address)
                        && (delta as usize) < tbl.mapped_len
                        && let Ok(rva) = u32::try_from(delta)
                    {
                        for (idx, rf) in tbl.entries.iter().enumerate() {
                            if rva >= rf.begin_rva && rva < rf.end_rva {
                                // SAFETY: `checked_write` validates non-null and alignment.
                                unsafe { checked_write(image_base, tbl.base_address) };
                                // SAFETY: `idx < tbl.entries.len()`; slice pinned in `unwind_arena`.
                                return unsafe { tbl.entries.as_ptr().add(idx) };
                            }
                        }
                    }
                }
            }

            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(image_base, 0) };
            ptr::null()
        })
    })
}

/// `ntdll!NtQueryVirtualMemory` (`extern "win64"`).
///
/// Supports `MemoryBasicInformation` (`memory_info_class == 0`) for the current process
/// (`process_handle == (HANDLE)-1` or `0`).
///
/// # Safety
/// `memory_info` must point to `memory_info_len` writable bytes; `return_length` may be null or
/// a valid 8-byte aligned writable `*mut usize`.
pub unsafe extern "win64" fn NtQueryVirtualMemory(
    process_handle: usize,
    base_address: *const c_void,
    memory_info_class: u32,
    memory_info: *mut c_void,
    memory_info_len: usize,
    return_length: *mut usize,
) -> i32 {
    hle_ffi_guard(STATUS_INVALID_PARAMETER, || {
        with_active_host(STATUS_INVALID_HANDLE, |host| {
            if process_handle != CURRENT_PROCESS_PSEUDO_HANDLE && process_handle != 0 {
                return STATUS_INVALID_HANDLE;
            }
            if memory_info_class != MEMORY_BASIC_INFORMATION_CLASS {
                return STATUS_INVALID_INFO_CLASS;
            }
            let required = size_of::<MemoryBasicInformation>();
            if memory_info_len < required {
                // SAFETY: `checked_write` validates non-null and alignment.
                unsafe { checked_write(return_length, required) };
                return STATUS_INFO_LENGTH_MISMATCH;
            }
            let out_ptr = memory_info.cast::<MemoryBasicInformation>();
            if out_ptr.is_null() || !out_ptr.is_aligned() {
                return STATUS_INVALID_PARAMETER;
            }
            let info = host.query_memory_basic_info(base_address as usize);
            // SAFETY: `out_ptr` verified non-null, aligned, and `memory_info_len >= 48`.
            unsafe {
                checked_write(out_ptr, info);
                checked_write(return_length, required);
            }
            STATUS_SUCCESS
        })
    })
}

/// `kernelbase!GetSystemInfo` (`extern "win64"`).
///
/// # Safety
/// `lp_system_info` must be a valid 8-byte aligned writable `*mut SystemInfo`.
pub unsafe extern "win64" fn GetSystemInfo(lp_system_info: *mut SystemInfo) {
    hle_ffi_guard((), || {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 64))
            .unwrap_or(8);
        let mask = if cpus >= 64 {
            usize::MAX
        } else {
            (1usize << cpus) - 1
        };
        let info = SystemInfo {
            processor_architecture: PROCESSOR_ARCHITECTURE_AMD64,
            reserved: 0,
            page_size: 4096,
            minimum_application_address: 0x0001_0000,
            maximum_application_address: 0x0000_7FFF_FFFE_FFFF,
            active_processor_mask: mask,
            number_of_processors: cpus as u32,
            processor_type: PROCESSOR_TYPE_AMD64,
            allocation_granularity: PAGE_GRANULARITY as u32,
            processor_level: 23,
            processor_revision: 0x0100,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(lp_system_info, info) };
    });
}

/// `kernelbase!GlobalMemoryStatusEx` (`extern "win64"`).
///
/// # Safety
/// `lp_buffer` must point to a valid 8-byte aligned [`MemoryStatusEx`] whose `dw_length` is `64`.
pub unsafe extern "win64" fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            // SAFETY: `checked_mut` validates non-null and alignment.
            let Some(buf) = (unsafe { checked_mut(lp_buffer) }) else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            };
            if buf.dw_length != size_of::<MemoryStatusEx>() as u32 {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return FALSE;
            }
            let total_phys = host.console_device_type().total_phys_bytes();
            let avail_phys = (total_phys / 4) * 3;
            let total_virt = 1u64 << 47;
            buf.dw_memory_load = 25;
            buf.ull_total_phys = total_phys;
            buf.ull_avail_phys = avail_phys;
            buf.ull_total_page_file = total_phys;
            buf.ull_avail_page_file = avail_phys;
            buf.ull_total_virtual = total_virt;
            buf.ull_avail_virtual = total_virt - (total_phys - avail_phys);
            buf.ull_avail_extended_virtual = 0;
            TRUE
        })
    })
}

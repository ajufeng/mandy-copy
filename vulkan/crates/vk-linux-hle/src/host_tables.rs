//! Handle table, Win32 TLS slot allocator, and module registry backing [`crate::host_state::HleHostState`].

use std::fs::File;
use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_memory::WritePolicy;
use vk_os_pal::{
    HostVirtualMemory, NtSyncObject, PAGE_GRANULARITY, PageProt, SectionBacking, VirtualMemoryPal,
};

use crate::abi::ERROR_SUCCESS;
use crate::threads::GuestThreadRecord;

/// Per-64 KiB granule bookkeeping for one `VirtualAlloc` reservation/commit region.
#[derive(Clone, Debug)]
pub struct VmemRegion {
    /// 64 KiB-aligned base virtual address.
    pub base: usize,
    /// Total mapped byte length (64 KiB multiple via `HostVirtualMemory`).
    pub size: usize,
    /// Initial Win32 `PAGE_*` protection recorded at allocation time.
    pub allocation_protect: u32,
    /// Per-64 KiB granule commit state (`true` = `MEM_COMMIT`, `false` = `MEM_RESERVE`).
    pub granule_committed: Vec<bool>,
    /// Per-64 KiB granule active Win32 `PAGE_*` protection.
    pub granule_protect: Vec<u32>,
    /// `true` when created via `commit_private`, `false` when created via `reserve_placeholder`.
    pub is_private_commit: bool,
}

impl VmemRegion {
    /// Converts `[addr, addr + len)` inside this region into inclusive granule indices
    /// `start_idx..end_idx`, returning `None` on overflow or out-of-bounds.
    pub fn granule_range(&self, addr: usize, len: usize) -> Option<(usize, usize)> {
        if len == 0 || addr < self.base {
            return None;
        }
        let req_end = addr.checked_add(len)?;
        let reg_end = self.base.checked_add(self.size)?;
        if req_end > reg_end {
            return None;
        }
        let start_idx = (addr - self.base) / PAGE_GRANULARITY;
        let end_off = req_end - self.base;
        let end_idx = end_off.div_ceil(PAGE_GRANULARITY);
        if end_idx > self.granule_committed.len() {
            return None;
        }
        Some((start_idx, end_idx))
    }
}

/// One heap allocation returned by `XMemAlloc`.
pub struct XMemHeapBlock {
    pub ptr: *mut u8,
    pub layout: std::alloc::Layout,
}

// SAFETY: `XMemHeapBlock` owns a disjoint global-allocator buffer freed exclusively under lock / Drop.
unsafe impl Send for XMemHeapBlock {}

/// State of one 64 KiB slot inside an `XMemVirtualAlloc` reserved region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XMemSlotState {
    /// Unmapped 64 KiB placeholder (`PROT_NONE`).
    Placeholder,
    /// Active mapped 64 KiB view of a physical page ID.
    Mapped { page_id: u64, prot: PageProt },
}

/// Bookkeeping for one 64 KiB-granularity `XMemVirtualAlloc` reservation.
#[derive(Debug)]
pub struct XMemVirtualRegion {
    pub base_va: usize,
    pub page_count: usize,
    pub slots: Vec<XMemSlotState>,
    /// Whether the placeholder has been split into individual 64 KiB sub-placeholders.
    pub split_into_granules: bool,
    /// Reservation identifier recorded in attached [`vk_memory::AddressSpace`] leaves.
    pub reservation_id: u32,
    /// Write policy derived from Xbox allocation flags (`MEM_GRAPHICS` -> `GpuPreferred`).
    pub write_policy: WritePolicy,
    /// Physical page IDs internally allocated by `XMemVirtualAlloc(MEM_COMMIT)` (owned by region).
    pub owned_pages: Vec<u64>,
}

/// 64 KiB physical page backing stored inside a `vk_os_pal::SectionBacking` (`memfd_create`).
pub struct PhysicalPageEntry {
    pub section: Arc<SectionBacking>,
    pub offset: u64,
}

/// Physical 64 KiB page pool backed by `vk_os_pal::SectionBacking` (`memfd_create` on Linux).
///
/// Recycles freed 64 KiB slots via an internal free list and punches holes with
/// `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)` on Linux so freed physical pages
/// release RAM back to the OS and zero-fill cleanly on reuse.
pub struct XMemPhysicalPool {
    next_page_id: u64,
    pages: FxHashMap<u64, PhysicalPageEntry>,
    free_slots: Vec<PhysicalPageEntry>,
    chunks: Vec<Arc<SectionBacking>>,
    chunk_cursor: usize,
}

impl XMemPhysicalPool {
    const CHUNK_PAGES: usize = 64; // 4 MiB per lazy `memfd_create` chunk
    /// Xbox Series 4 KiB-frame PFN stride per 64 KiB physical page (`65536 >> 12 = 16`).
    ///
    /// Callers pack 64 KiB PFNs via `pfn >> 4` and unpack via `<< 4` before `XMemMapPhysicalPages`.
    pub const PFN_STRIDE: u64 = (PAGE_GRANULARITY >> 12) as u64;
    /// Default physical pool ceiling: 16 GiB at 64 KiB/page (allocated lazily on demand).
    pub const MAX_PAGES: usize = 262_144;

    pub(crate) fn new() -> Self {
        Self {
            next_page_id: Self::PFN_STRIDE,
            pages: FxHashMap::default(),
            free_slots: Vec::new(),
            chunks: Vec::new(),
            chunk_cursor: Self::CHUNK_PAGES,
        }
    }

    /// Allocates one 64 KiB physical page backed by `SectionBacking` (`memfd_create`), reusing
    /// recycled free-list slots before growing new 4 MiB backing chunks.
    pub fn alloc_page(&mut self, vmem: &HostVirtualMemory) -> Result<u64, vk_os_pal::PalError> {
        if self.pages.len() >= Self::MAX_PAGES {
            return Err(vk_os_pal::PalError::InvalidArgument {
                detail: "XMemPhysicalPool capacity ceiling exceeded",
            });
        }
        let entry = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            if self.chunk_cursor >= Self::CHUNK_PAGES {
                let chunk = Arc::new(vmem.create_section(Self::CHUNK_PAGES * PAGE_GRANULARITY)?);
                self.chunks.push(chunk);
                self.chunk_cursor = 0;
            }
            let section = Arc::clone(self.chunks.last().expect("chunk just pushed"));
            let offset = (self.chunk_cursor as u64) * (PAGE_GRANULARITY as u64);
            self.chunk_cursor += 1;
            PhysicalPageEntry { section, offset }
        };

        let Some(next) = self.next_page_id.checked_add(Self::PFN_STRIDE) else {
            return Err(vk_os_pal::PalError::InvalidArgument {
                detail: "XMemPhysicalPool page ID space exhausted",
            });
        };
        let id = self.next_page_id;
        self.next_page_id = next;
        self.pages.insert(id, entry);
        Ok(id)
    }

    /// Looks up a physical page entry by ID.
    pub fn get(&self, page_id: u64) -> Option<&PhysicalPageEntry> {
        self.pages.get(&page_id)
    }

    /// Frees a physical page ID from the pool, punching a 64 KiB hole in the backing `memfd`
    /// on Linux to release physical RAM and guarantee zero-fill before recycling onto `free_slots`.
    pub fn free_page(&mut self, page_id: u64) -> bool {
        let Some(entry) = self.pages.remove(&page_id) else {
            return false;
        };
        #[cfg(target_os = "linux")]
        {
            let fd = entry.section.as_raw_fd();
            // SAFETY: `fd` is a live `memfd_create` descriptor owned by `entry.section`, and
            // `[entry.offset, entry.offset + 65536)` is a valid 64 KiB slot inside that chunk.
            let rc = unsafe {
                libc::fallocate(
                    fd,
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    entry.offset as libc::off_t,
                    PAGE_GRANULARITY as libc::off_t,
                )
            };
            let zeroed = if rc == 0 {
                true
            } else {
                // Fallback when hole-punch is unsupported: explicitly zero-fill all 64 KiB via
                // `pwrite` before recycling; if writing fails, retire the slot without recycling.
                let zeros = [0u8; 4096];
                let mut written = 0usize;
                let mut ok = true;
                while written < PAGE_GRANULARITY {
                    let chunk = (PAGE_GRANULARITY - written).min(zeros.len());
                    // SAFETY: `zeros` is a valid stack buffer of `chunk` bytes and `fd` is live.
                    let n = unsafe {
                        libc::pwrite(
                            fd,
                            zeros.as_ptr().cast(),
                            chunk,
                            (entry.offset + written as u64) as libc::off_t,
                        )
                    };
                    if n <= 0 {
                        ok = false;
                        break;
                    }
                    written += n as usize;
                }
                ok
            };
            if zeroed {
                self.free_slots.push(entry);
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            // Non-Linux hosts cannot punch holes via `fallocate`; retire the slot instead of
            // recycling potentially non-zero backing bytes.
            let _ = entry;
        }
        true
    }

    /// Returns `(live_pages, free_list_slots, backing_chunk_count)` for diagnostics/testing.
    pub fn stats(&self) -> (usize, usize, usize) {
        (self.pages.len(), self.free_slots.len(), self.chunks.len())
    }
}

/// Default synthetic `HMODULE` returned by `GetModuleHandleW(NULL)` when no explicit main
/// executable image has been registered yet.
pub const DEFAULT_MAIN_MODULE_HANDLE: usize = 0x0000_0001_4000_0000;

/// Callback used by `GetProcAddress` to resolve a `(module_name, proc_name)` pair.
pub type ProcLookupFn = Arc<dyn Fn(&str, &str) -> Option<usize> + Send + Sync>;

/// Kernel handle table entry owned by [`crate::host_state::HleHostState`].
pub enum HandleEntry {
    /// NT event backed by `vk-os-pal::NtSyncObject` (`/dev/ntsync` or in-process fallback).
    Event(Arc<NtSyncObject>),
    /// NT mutex backed by `vk-os-pal::NtSyncObject`.
    Mutex(Arc<NtSyncObject>),
    /// NT semaphore backed by `vk-os-pal::NtSyncObject`.
    Semaphore(Arc<NtSyncObject>),
    /// Read-only sandboxed VFS file handle.
    File(Arc<Mutex<File>>),
    /// Writable overlay VFS file handle (only created when an explicit writable overlay is set).
    WritableFile(Arc<Mutex<File>>),
    /// Guest Win64 thread handle created by `CreateThread`.
    Thread(Arc<GuestThreadRecord>),
    /// Closable thread handle alias returned by `OpenThread` for a live host/guest TID.
    ThreadAlias(u32),
}

/// Handle table state.
pub struct HandleTable {
    next_handle: usize,
    entries: FxHashMap<usize, HandleEntry>,
}

impl HandleTable {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 0x1000,
            entries: FxHashMap::default(),
        }
    }

    pub fn insert(&mut self, entry: HandleEntry) -> usize {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(4);
        if self.next_handle == 0 || self.next_handle == usize::MAX {
            self.next_handle = 0x1000;
        }
        self.entries.insert(handle, entry);
        handle
    }

    pub fn get_event(&self, handle: usize) -> Option<Arc<NtSyncObject>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Event(ev)) => Some(Arc::clone(ev)),
            _ => None,
        }
    }

    pub fn get_mutex(&self, handle: usize) -> Option<Arc<NtSyncObject>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Mutex(m)) => Some(Arc::clone(m)),
            _ => None,
        }
    }

    pub fn get_semaphore(&self, handle: usize) -> Option<Arc<NtSyncObject>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Semaphore(s)) => Some(Arc::clone(s)),
            _ => None,
        }
    }

    pub fn get_waitable(&self, handle: usize) -> Option<Arc<NtSyncObject>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Event(ev)) => Some(Arc::clone(ev)),
            Some(HandleEntry::Mutex(m)) => Some(Arc::clone(m)),
            Some(HandleEntry::Semaphore(s)) => Some(Arc::clone(s)),
            Some(HandleEntry::Thread(th)) => Some(Arc::clone(&th.done_event)),
            _ => None,
        }
    }

    pub fn get_thread(&self, handle: usize) -> Option<Arc<GuestThreadRecord>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Thread(th)) => Some(Arc::clone(th)),
            _ => None,
        }
    }

    pub fn get_thread_tid(&self, handle: usize) -> Option<u32> {
        match self.entries.get(&handle) {
            Some(HandleEntry::Thread(th)) => Some(th.tid.load(std::sync::atomic::Ordering::Acquire)),
            Some(HandleEntry::ThreadAlias(tid)) => Some(*tid),
            _ => None,
        }
    }

    pub fn get_file(&self, handle: usize) -> Option<Arc<Mutex<File>>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::File(f)) => Some(Arc::clone(f)),
            _ => None,
        }
    }

    pub fn get_writable_file(&self, handle: usize) -> Option<Arc<Mutex<File>>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::WritableFile(f)) => Some(Arc::clone(f)),
            _ => None,
        }
    }

    pub fn get_any_file(&self, handle: usize) -> Option<Arc<Mutex<File>>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::File(f) | HandleEntry::WritableFile(f)) => Some(Arc::clone(f)),
            _ => None,
        }
    }

    pub fn remove(&mut self, handle: usize) -> Option<HandleEntry> {
        self.entries.remove(&handle)
    }
}

/// Per-host TLS index allocator and per-thread TLS values + Win32 `LastError`.
pub struct TlsState {
    allocated: Vec<bool>,
    values: FxHashMap<(u32, u32), usize>,
    last_errors: FxHashMap<u32, u32>,
}

impl TlsState {
    /// Maximum per-process Win32 TLS slot count (`64` inline TEB slots + `1024` expansion slots).
    pub const MAX_SLOTS: usize = 1088;

    pub(crate) fn new() -> Self {
        Self {
            allocated: vec![false; Self::MAX_SLOTS],
            values: FxHashMap::default(),
            last_errors: FxHashMap::default(),
        }
    }

    pub fn alloc(&mut self) -> Option<u32> {
        let idx = self.allocated.iter().position(|&used| !used)?;
        self.allocated[idx] = true;
        Some(idx as u32)
    }

    pub fn free(&mut self, idx: u32) -> bool {
        let Some(slot) = self.allocated.get_mut(idx as usize) else {
            return false;
        };
        if !*slot {
            return false;
        }
        *slot = false;
        self.values.retain(|&(_, s), _| s != idx);
        true
    }

    pub fn get(&self, tid: u32, idx: u32) -> Option<usize> {
        if !self.allocated.get(idx as usize).copied().unwrap_or(false) {
            return None;
        }
        Some(self.values.get(&(tid, idx)).copied().unwrap_or(0))
    }

    pub fn set(&mut self, tid: u32, idx: u32, val: usize) -> bool {
        if !self.allocated.get(idx as usize).copied().unwrap_or(false) {
            return false;
        }
        self.values.insert((tid, idx), val);
        true
    }

    pub fn last_error(&self, tid: u32) -> u32 {
        self.last_errors.get(&tid).copied().unwrap_or(ERROR_SUCCESS)
    }

    pub fn set_last_error(&mut self, tid: u32, err: u32) {
        self.last_errors.insert(tid, err);
    }
}

/// Synthetic loaded-module registry supporting `GetModuleHandleW` and `GetProcAddress`.
pub struct ModuleTable {
    by_name: FxHashMap<String, usize>,
    by_handle: FxHashMap<usize, String>,
    main_module_handle: usize,
    next_handle: usize,
    proc_lookup: Option<ProcLookupFn>,
}

impl ModuleTable {
    pub(crate) fn new() -> Self {
        let mut tbl = Self {
            by_name: FxHashMap::default(),
            by_handle: FxHashMap::default(),
            main_module_handle: DEFAULT_MAIN_MODULE_HANDLE,
            next_handle: 0x0000_7FF0_0001_0000,
            proc_lookup: None,
        };
        for name in [
            "kernelbase",
            "kernel32",
            "ntdll",
            "ucrtbase",
            "vcruntime140",
            "advapi32",
            "user32",
            "ole32",
            "combase",
            "ws2_32",
            "winhttp",
            "bcrypt",
            "crypt32",
            "mfplat",
            "mfreadwrite",
            "xmem",
            "d3d12_x",
            "d3d12_xs",
            "dstorage",
            "dstorage_xs",
            "xgameruntime",
            "xboxbvhbuilder",
        ] {
            tbl.register(name, None);
        }
        tbl
    }

    /// Registers `name` with either an explicit module base or a fresh synthetic handle.
    pub fn register(&mut self, name: &str, explicit_base: Option<usize>) -> usize {
        let norm = normalize_dll_name(name);
        match explicit_base {
            Some(base) => {
                if let Some(old_handle) = self.by_name.remove(&norm) {
                    self.by_handle.remove(&old_handle);
                }
                if let Some(old_name) = self.by_handle.remove(&base) {
                    self.by_name.remove(&old_name);
                }
                self.by_name.insert(norm.clone(), base);
                self.by_handle.insert(base, norm);
                base
            }
            None => {
                if let Some(&existing) = self.by_name.get(&norm) {
                    return existing;
                }
                let handle = self.next_handle;
                self.next_handle = self.next_handle.wrapping_add(0x1_0000);
                self.by_name.insert(norm.clone(), handle);
                self.by_handle.insert(handle, norm);
                handle
            }
        }
    }

    /// Registers the main guest executable module returned by `GetModuleHandleW(NULL)`.
    pub fn set_main_module(&mut self, name: &str, base: usize) -> usize {
        let handle = self.register(name, Some(base));
        self.main_module_handle = handle;
        handle
    }

    /// Returns the `HMODULE` for `GetModuleHandleW(NULL)`.
    #[inline]
    pub const fn main_module_handle(&self) -> usize {
        self.main_module_handle
    }

    pub fn lookup_handle(&self, name: &str) -> Option<usize> {
        let norm = normalize_dll_name(name);
        self.by_name.get(&norm).copied()
    }

    pub fn lookup_name(&self, handle: usize) -> Option<&str> {
        self.by_handle.get(&handle).map(String::as_str)
    }

    pub fn set_proc_lookup(&mut self, f: ProcLookupFn) {
        self.proc_lookup = Some(f);
    }

    pub fn resolve_proc(&self, handle: usize, proc_name: &str) -> Option<usize> {
        let mod_name = self.lookup_name(handle)?;
        let f = self.proc_lookup.as_ref()?;
        f(mod_name, proc_name)
    }
}

/// Normalizes a Win32 DLL name: strips directory prefixes, lowercases ASCII, strips `.dll`.
pub fn normalize_dll_name(raw: &str) -> String {
    let base = raw.rsplit(['\\', '/']).next().unwrap_or(raw);
    let lower = base.to_ascii_lowercase();
    lower.strip_suffix(".dll").unwrap_or(&lower).to_string()
}

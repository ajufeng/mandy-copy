//! Explicitly scoped [`HleHostState`] and RAII thread-local activation guard.
//!
//! Ensures zero leaked global state across unit/integration tests and clean teardown of all
//! virtual allocations, `memfd_create` physical sections, mapped views, and NT sync handles.

use std::cell::RefCell;
use std::fs::File;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_memory::{PAGE_SIZE_USIZE, SectionView};
use vk_os_pal::{
    HostVirtualMemory, NtSyncDriver, NtSyncObject, PAGE_GRANULARITY, PageProt, SectionBacking,
    VirtualMemoryPal, map_section_shadow_view,
};

use crate::abi::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_SUCCESS,
    HleError, MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, win32_prot_to_pal,
};
use crate::vfs::SandboxedVfs;

/// Default synthetic `HMODULE` returned by `GetModuleHandleW(NULL)` when no explicit main
/// executable image has been registered yet.
pub const DEFAULT_MAIN_MODULE_HANDLE: usize = 0x0000_0001_4000_0000;

/// Callback used by `GetProcAddress` to resolve a `(module_name, proc_name)` pair.
pub type ProcLookupFn = Arc<dyn Fn(&str, &str) -> Option<usize> + Send + Sync>;

/// Kernel handle table entry owned by [`HleHostState`].
pub enum HandleEntry {
    /// NT event backed by `vk-os-pal::NtSyncObject` (`/dev/ntsync` or in-process fallback).
    Event(Arc<NtSyncObject>),
    /// Read-only sandboxed VFS file handle.
    File(Arc<Mutex<File>>),
}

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
}

/// 64 KiB physical page backing stored inside a `vk_os_pal::SectionBacking` (`memfd_create`).
pub struct PhysicalPageEntry {
    pub section: Arc<SectionBacking>,
    pub offset: u64,
}

/// Physical 64 KiB page pool backed by `vk_os_pal::SectionBacking` (`memfd_create` on Linux).
pub struct XMemPhysicalPool {
    next_page_id: u64,
    pages: FxHashMap<u64, PhysicalPageEntry>,
    chunks: Vec<Arc<SectionBacking>>,
    chunk_cursor: usize,
}

impl XMemPhysicalPool {
    const CHUNK_PAGES: usize = 64; // 4 MiB per `memfd_create` chunk

    fn new() -> Self {
        Self {
            next_page_id: 1,
            pages: FxHashMap::default(),
            chunks: Vec::new(),
            chunk_cursor: Self::CHUNK_PAGES,
        }
    }

    /// Allocates one 64 KiB physical page backed by `SectionBacking` (`memfd_create`).
    pub fn alloc_page(&mut self, vmem: &HostVirtualMemory) -> Result<u64, vk_os_pal::PalError> {
        if self.chunk_cursor >= Self::CHUNK_PAGES {
            let chunk = Arc::new(vmem.create_section(Self::CHUNK_PAGES * PAGE_GRANULARITY)?);
            self.chunks.push(chunk);
            self.chunk_cursor = 0;
        }
        let section = Arc::clone(self.chunks.last().expect("chunk just pushed"));
        let offset = (self.chunk_cursor as u64) * (PAGE_GRANULARITY as u64);
        self.chunk_cursor += 1;

        let id = self.next_page_id;
        self.next_page_id = self.next_page_id.saturating_add(1);
        self.pages.insert(id, PhysicalPageEntry { section, offset });
        Ok(id)
    }

    /// Looks up a physical page entry by ID.
    pub fn get(&self, page_id: u64) -> Option<&PhysicalPageEntry> {
        self.pages.get(&page_id)
    }

    /// Frees a physical page ID from the pool.
    pub fn free_page(&mut self, page_id: u64) -> bool {
        self.pages.remove(&page_id).is_some()
    }
}

/// Handle table state.
pub struct HandleTable {
    next_handle: usize,
    entries: FxHashMap<usize, HandleEntry>,
}

impl HandleTable {
    fn new() -> Self {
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

    pub fn get_file(&self, handle: usize) -> Option<Arc<Mutex<File>>> {
        match self.entries.get(&handle) {
            Some(HandleEntry::File(f)) => Some(Arc::clone(f)),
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

    fn new() -> Self {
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
    fn new() -> Self {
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
            "xmem",
            "d3d12_x",
            "d3d12_xs",
            "xgameruntime",
            "xboxbvhbuilder",
        ] {
            tbl.register(name, None);
        }
        tbl
    }

    /// Registers `name` with either an explicit module base or a fresh synthetic handle.
    ///
    /// Evicts stale reverse entries if `name` is re-registered at a new explicit base or if
    /// `explicit_base` replaces a prior module at the same address.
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

/// Scoped native Linux x86-64 HLE host state.
///
/// Activated per-thread for guest execution via [`HleHostState::activate`], returning an RAII
/// [`ActiveHleGuard`] that cleanly removes its own entry on drop (safe even under out-of-order
/// drops or thread-local teardown).
pub struct HleHostState {
    pub(crate) ntsync: NtSyncDriver,
    pub(crate) vmem: HostVirtualMemory,
    pub(crate) handles: Mutex<HandleTable>,
    pub(crate) vmem_regions: Mutex<FxHashMap<usize, VmemRegion>>,
    pub(crate) xmem_heap: Mutex<FxHashMap<usize, XMemHeapBlock>>,
    pub(crate) xmem_virtual: Mutex<FxHashMap<usize, XMemVirtualRegion>>,
    pub(crate) xmem_phys: Mutex<XMemPhysicalPool>,
    pub(crate) tls: Mutex<TlsState>,
    pub(crate) modules: Mutex<ModuleTable>,
    pub(crate) vfs: Option<SandboxedVfs>,
    pub(crate) process_id: u32,
}

impl HleHostState {
    /// Creates a new scoped [`HleHostState`] with `/dev/ntsync` (or automatic fallback) and
    /// default HLE module registry.
    pub fn new() -> Arc<Self> {
        Self::build(None)
    }

    /// Creates a new scoped [`HleHostState`] with a canonicalized read-only VFS root jail.
    pub fn with_vfs_root(root_dir: impl AsRef<Path>) -> Result<Arc<Self>, HleError> {
        let vfs = SandboxedVfs::new(root_dir)?;
        Ok(Self::build(Some(vfs)))
    }

    fn build(vfs: Option<SandboxedVfs>) -> Arc<Self> {
        let mut modules = ModuleTable::new();
        modules.set_proc_lookup(Arc::new(|dll, name| {
            crate::resolver::LinuxHleResolver::new().resolve_export_by_name(dll, name)
        }));
        Arc::new(Self {
            ntsync: NtSyncDriver::open_or_fallback(),
            vmem: HostVirtualMemory::new(),
            handles: Mutex::new(HandleTable::new()),
            vmem_regions: Mutex::new(FxHashMap::default()),
            xmem_heap: Mutex::new(FxHashMap::default()),
            xmem_virtual: Mutex::new(FxHashMap::default()),
            xmem_phys: Mutex::new(XMemPhysicalPool::new()),
            tls: Mutex::new(TlsState::new()),
            modules: Mutex::new(modules),
            vfs,
            process_id: std::process::id(),
        })
    }

    /// Activates this host state on the calling thread until the returned [`ActiveHleGuard`] drops.
    pub fn activate(self: &Arc<Self>) -> ActiveHleGuard {
        let guard_id = NEXT_GUARD_ID.fetch_add(1, Ordering::Relaxed);
        let _ = ACTIVE_HOST_STACK.try_with(|stack| {
            stack.borrow_mut().push((guard_id, Arc::clone(self)));
        });
        ActiveHleGuard {
            guard_id,
            _not_send: PhantomData,
        }
    }

    /// Returns the active [`vk_os_pal::NtSyncBackendKind`] backing `CreateEventW`/`WaitFor*`.
    #[inline]
    pub fn ntsync_backend(&self) -> vk_os_pal::NtSyncBackendKind {
        self.ntsync.backend_kind()
    }

    /// Registers a mapped guest PE module so `GetModuleHandleW` can locate it.
    pub fn register_module(&self, name: &str, base: usize) -> usize {
        self.modules.lock().register(name, Some(base))
    }

    /// Registers the main guest PE executable returned by `GetModuleHandleW(NULL)`.
    pub fn register_main_module(&self, name: &str, base: usize) -> usize {
        self.modules.lock().set_main_module(name, base)
    }

    /// Maps an allocated 64 KiB physical page ID into an always-readable [`vk_memory::SectionView`]
    /// suitable for unified GPU/CPU memory registration in `vk-memory::AddressSpace`.
    pub fn map_physical_page_shadow_view(&self, page_id: u64) -> Result<Arc<SectionView>, HleError> {
        let phys = self.xmem_phys.lock();
        let entry = phys
            .get(page_id)
            .ok_or(HleError::InvalidArgument("unknown physical page ID"))?;
        Ok(map_section_shadow_view(
            &entry.section,
            entry.offset,
            PAGE_SIZE_USIZE,
        )?)
    }

    /// Sets the Win32 `LastError` for the calling thread.
    #[inline]
    pub fn set_last_error(&self, err: u32) {
        self.tls.lock().set_last_error(current_tid_u32(), err);
    }

    /// Reads the Win32 `LastError` for the calling thread.
    #[inline]
    pub fn last_error(&self) -> u32 {
        self.tls.lock().last_error(current_tid_u32())
    }

    /// Reserves or commits a 64 KiB-aligned `VirtualAlloc` region with strict flag & W^X checks.
    pub(crate) fn alloc_vmem(
        &self,
        hint_va: Option<usize>,
        size: usize,
        alloc_type: u32,
        protect: u32,
    ) -> Result<usize, u32> {
        let valid_mask = MEM_COMMIT | MEM_RESERVE;
        if size == 0 || (alloc_type & !valid_mask) != 0 || (alloc_type & valid_mask) == 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let Some(aligned_len) = align_up_64k(size) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let Some(pal_prot) = win32_prot_to_pal(protect) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let granules = aligned_len / PAGE_GRANULARITY;
        let commit = (alloc_type & MEM_COMMIT) != 0;

        if commit {
            let va = self
                .vmem
                .commit_private(hint_va, aligned_len, pal_prot, false)
                .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            self.vmem_regions.lock().insert(
                va,
                VmemRegion {
                    base: va,
                    size: aligned_len,
                    allocation_protect: protect,
                    granule_committed: vec![true; granules],
                    granule_protect: vec![protect; granules],
                    is_private_commit: true,
                },
            );
            Ok(va)
        } else {
            let ph = self
                .vmem
                .reserve_placeholder(hint_va, aligned_len)
                .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
            self.vmem_regions.lock().insert(
                ph.base_va,
                VmemRegion {
                    base: ph.base_va,
                    size: ph.byte_len,
                    allocation_protect: protect,
                    granule_committed: vec![false; granules],
                    granule_protect: vec![PAGE_NOACCESS; granules],
                    is_private_commit: false,
                },
            );
            Ok(ph.base_va)
        }
    }

    /// Commits `[req_addr, req_addr + size)` inside an existing `VirtualAlloc` region with strict
    /// bounds and W^X validation.
    pub(crate) fn commit_reserved_vmem(
        &self,
        req_addr: usize,
        size: usize,
        protect: u32,
    ) -> Result<usize, u32> {
        let Some(pal_prot) = win32_prot_to_pal(protect) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        if size == 0 {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let mut regions = self.vmem_regions.lock();
        let Some(reg) = regions
            .values_mut()
            .find(|r| req_addr >= r.base && req_addr < r.base.saturating_add(r.size))
        else {
            return Err(ERROR_INVALID_ADDRESS);
        };
        let Some((start_idx, end_idx)) = reg.granule_range(req_addr, size) else {
            return Err(ERROR_INVALID_ADDRESS);
        };
        let prot_base = reg.base + start_idx * PAGE_GRANULARITY;
        let prot_len = (end_idx - start_idx) * PAGE_GRANULARITY;
        // SAFETY: `[prot_base, prot_base + prot_len)` is a validated 64 KiB-aligned subrange of
        // our exclusively tracked region under `self.vmem_regions` mutex.
        unsafe {
            self.vmem
                .protect_range(prot_base, prot_len, pal_prot)
                .map_err(|_| ERROR_INVALID_ADDRESS)?;
        }
        for i in start_idx..end_idx {
            reg.granule_committed[i] = true;
            reg.granule_protect[i] = protect;
        }
        Ok(prot_base)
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
        let mut cur_base = region.base_va;
        let mut rem_len = region.page_count * PAGE_GRANULARITY;
        while rem_len > PAGE_GRANULARITY {
            // SAFETY: `[cur_base, cur_base + rem_len)` is an exclusively owned unmapped placeholder.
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

impl Drop for HleHostState {
    fn drop(&mut self) {
        let regions: Vec<VmemRegion> = self.vmem_regions.get_mut().drain().map(|(_, v)| v).collect();
        for reg in regions {
            // SAFETY: Every tracked region was allocated by `self.vmem` and is unmapped once on Drop.
            unsafe {
                if reg.is_private_commit {
                    let _ = self.vmem.release_private(reg.base, reg.size);
                } else {
                    let _ = self.vmem.release_placeholder(reg.base, reg.size);
                }
            }
        }

        let xregions: Vec<XMemVirtualRegion> =
            self.xmem_virtual.get_mut().drain().map(|(_, v)| v).collect();
        for reg in xregions {
            if !reg.split_into_granules && reg.slots.iter().all(|s| *s == XMemSlotState::Placeholder)
            {
                // SAFETY: Unsplit placeholder region owned exclusively by `HleHostState`.
                unsafe {
                    let _ = self
                        .vmem
                        .release_placeholder(reg.base_va, reg.page_count * PAGE_GRANULARITY);
                }
            } else {
                for (i, slot) in reg.slots.iter().enumerate() {
                    let va = reg.base_va + i * PAGE_GRANULARITY;
                    // SAFETY: Each 64 KiB slot belongs exclusively to this `XMemVirtualRegion`.
                    unsafe {
                        match *slot {
                            XMemSlotState::Placeholder => {
                                let _ = self.vmem.release_placeholder(va, PAGE_GRANULARITY);
                            }
                            XMemSlotState::Mapped { .. } => {
                                let _ = self.vmem.unmap_view(va, PAGE_GRANULARITY, false);
                            }
                        }
                    }
                }
            }
        }

        let blocks: Vec<XMemHeapBlock> = self.xmem_heap.get_mut().drain().map(|(_, v)| v).collect();
        for blk in blocks {
            // SAFETY: `blk.ptr` was allocated with `blk.layout` in `XMemAlloc`.
            unsafe {
                std::alloc::dealloc(blk.ptr, blk.layout);
            }
        }
    }
}

/// RAII guard keeping an [`HleHostState`] active on the calling thread.
///
/// Strictly `!Send` because activation is thread-local. Tracks a unique `guard_id` so even
/// out-of-order drops remove only their own stack entry without corrupting nested guards, and
/// uses `try_with` so thread-local teardown never panics.
pub struct ActiveHleGuard {
    guard_id: u64,
    _not_send: PhantomData<*mut ()>,
}

impl Drop for ActiveHleGuard {
    fn drop(&mut self) {
        let target = self.guard_id;
        let _ = ACTIVE_HOST_STACK.try_with(|stack| {
            let mut entries = stack.borrow_mut();
            if let Some(pos) = entries.iter().rposition(|(id, _)| *id == target) {
                entries.remove(pos);
            }
        });
    }
}

thread_local! {
    static ACTIVE_HOST_STACK: RefCell<Vec<(u64, Arc<HleHostState>)>> = const { RefCell::new(Vec::new()) };
    static THREAD_ID_CACHE: u32 = alloc_thread_id();
}

static NEXT_GUARD_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_thread_id() -> u32 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `SYS_gettid` is always safe and returns the calling Linux thread's TID.
        let tid = unsafe { libc::syscall(libc::SYS_gettid) };
        if tid > 0 && tid <= i64::from(u32::MAX) {
            return tid as u32;
        }
    }
    NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed) as u32
}

/// Returns a stable non-zero 32-bit thread ID for the calling OS thread.
#[inline]
pub fn current_tid_u32() -> u32 {
    THREAD_ID_CACHE
        .try_with(|&tid| tid)
        .unwrap_or_else(|_| alloc_thread_id())
}

/// Executes `f` against the active [`HleHostState`] for the calling thread, or returns `default`
/// if no [`ActiveHleGuard`] is active (or during thread-local destruction).
#[inline]
pub fn with_active_host<R>(default: R, f: impl FnOnce(&Arc<HleHostState>) -> R) -> R {
    let host = ACTIVE_HOST_STACK
        .try_with(|stack| stack.borrow().last().map(|(_, h)| Arc::clone(h)))
        .ok()
        .flatten();
    match host {
        Some(h) => f(&h),
        None => default,
    }
}

/// Rounds `size` up to a non-zero 64 KiB multiple.
#[inline]
pub fn align_up_64k(size: usize) -> Option<usize> {
    if size == 0 {
        return None;
    }
    let mask = PAGE_GRANULARITY - 1;
    size.checked_add(mask).map(|v| v & !mask)
}

/// Default Win32 protection used by helper tests.
pub const DEFAULT_ALLOC_PROTECT: u32 = PAGE_READWRITE;

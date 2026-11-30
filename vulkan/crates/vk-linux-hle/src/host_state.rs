//! Explicitly scoped [`HleHostState`] and RAII thread-local activation guard.
//!
//! Ensures zero leaked global state across unit/integration tests and clean teardown of all
//! virtual allocations, `memfd_create` physical sections, mapped views, and NT sync handles.

use std::cell::RefCell;
use std::fs::File;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_linux_loader::{LoadedModuleTable, PeImageSet, StaticTlsTemplate};
use vk_memory::{PAGE_SIZE_USIZE, SectionView};
use vk_os_pal::{
    AudioFormat, AudioSink, HostVirtualMemory, NtSyncDriver, PAGE_GRANULARITY, PageProt,
    SectionBacking, VirtualMemoryPal, map_section_shadow_view,
};

use crate::abi::{
    ConsoleDeviceType, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY,
    HleError, MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, win32_prot_to_pal,
};
use crate::dstorage::DStorageStatusArrayShared;
use crate::dstorage_queue::QueueShared;
use crate::gameinput_evdev::EvdevGamepadManager;
use crate::ntdll::{RegisteredFunctionTable, StaticPdataEntry};
use crate::pipewire_audio::PipeWireAudioSink;
use crate::threads::GuestThreadRecord;
use crate::vfs::SandboxedVfs;
use crate::xaudio2::{XAudio2EngineShared, mix_host_xaudio2_frames};
use crate::xgameruntime::TaskQueueTable;

pub use crate::host_tables::{
    DEFAULT_MAIN_MODULE_HANDLE, HandleEntry, HandleTable, ModuleTable, ProcLookupFn, TlsState,
    normalize_dll_name,
};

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
    pub(crate) loaded_modules: Mutex<Option<Arc<LoadedModuleTable>>>,
    pub(crate) static_tls_templates: Mutex<Vec<StaticTlsTemplate>>,
    pub(crate) threads: Mutex<Vec<Arc<GuestThreadRecord>>>,
    pub(crate) thread_descriptions: Mutex<FxHashMap<u32, String>>,
    pub(crate) unwind_tables: Mutex<Vec<RegisteredFunctionTable>>,
    pub(crate) static_pdata: Mutex<Vec<StaticPdataEntry>>,
    pub(crate) console_device_type: AtomicU32,
    pub(crate) task_queues: Mutex<TaskQueueTable>,
    pub(crate) dstorage_files: Mutex<FxHashMap<usize, Arc<Mutex<Option<File>>>>>,
    pub(crate) dstorage_status_arrays: Mutex<FxHashMap<usize, Arc<DStorageStatusArrayShared>>>,
    pub(crate) dstorage_queues: Mutex<Vec<Weak<QueueShared>>>,
    pub(crate) input: Arc<Mutex<EvdevGamepadManager>>,
    pub(crate) audio_sink: Arc<Mutex<PipeWireAudioSink>>,
    pub(crate) xaudio2_engines: Mutex<Vec<Weak<XAudio2EngineShared>>>,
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
            loaded_modules: Mutex::new(None),
            static_tls_templates: Mutex::new(Vec::new()),
            threads: Mutex::new(Vec::new()),
            thread_descriptions: Mutex::new(FxHashMap::default()),
            unwind_tables: Mutex::new(Vec::new()),
            static_pdata: Mutex::new(Vec::new()),
            console_device_type: AtomicU32::new(ConsoleDeviceType::XboxSeriesX as u32),
            task_queues: Mutex::new(TaskQueueTable::new()),
            dstorage_files: Mutex::new(FxHashMap::default()),
            dstorage_status_arrays: Mutex::new(FxHashMap::default()),
            dstorage_queues: Mutex::new(Vec::new()),
            input: Arc::new(Mutex::new(EvdevGamepadManager::new())),
            audio_sink: Arc::new(Mutex::new(PipeWireAudioSink::new_silent(
                AudioFormat::stereo_48khz(),
            ))),
            xaudio2_engines: Mutex::new(Vec::new()),
            vfs,
            process_id: std::process::id(),
        })
    }

    /// Activates this host state on the calling thread until the returned [`ActiveHleGuard`] drops.
    pub fn activate(self: &Arc<Self>) -> ActiveHleGuard {
        let guard_id = NEXT_GUARD_ID.fetch_add(1, Ordering::Relaxed);
        let _ = ACTIVE_HOST_STACK.try_with(|stack| {
            stack
                .borrow_mut()
                .push((guard_id, ActiveHostRef::Strong(Arc::clone(self))));
        });
        ActiveHleGuard {
            guard_id,
            _not_send: PhantomData,
        }
    }

    /// Activates a weak host reference on a spawned worker/guest thread so live background
    /// threads never hold a strong `Arc<HleHostState>` that blocks or defers [`HleHostState::drop`].
    pub(crate) fn activate_weak(weak: Weak<Self>) -> ActiveHleGuard {
        let guard_id = NEXT_GUARD_ID.fetch_add(1, Ordering::Relaxed);
        let _ = ACTIVE_HOST_STACK.try_with(|stack| {
            stack
                .borrow_mut()
                .push((guard_id, ActiveHostRef::Weak(weak)));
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

    /// Registers an entire [`PeImageSet`] so child threads spawned via `CreateThread` inherit
    /// multi-DLL static TLS templates, `GetModuleHandleW` / `GetProcAddress` resolve sibling
    /// modules, and `RtlLookupFunctionEntry` / `NtQueryVirtualMemory` observe every mapped image.
    pub fn register_image_set(&self, image_set: &PeImageSet) {
        *self.loaded_modules.lock() = Some(Arc::clone(image_set.module_table()));
        *self.static_tls_templates.lock() = image_set.tls_templates().to_vec();
        let mut pdata = self.static_pdata.lock();
        pdata.clear();
        let mut mods = self.modules.lock();
        let main_base = image_set.main_module().map(|m| m.mapped_base());
        for (name, module) in image_set.modules() {
            if Some(module.mapped_base()) == main_base {
                mods.set_main_module(&name, module.mapped_base());
            } else {
                mods.register(&name, Some(module.mapped_base()));
            }
            if !module.exception_functions().is_empty() {
                pdata.push(StaticPdataEntry {
                    base_address: module.mapped_base() as u64,
                    mapped_len: module.mapped_len(),
                    entries: module.exception_functions().to_vec().into_boxed_slice(),
                });
            }
        }
        let table = Arc::clone(image_set.module_table());
        mods.set_proc_lookup(Arc::new(move |dll, name| {
            let hle = crate::resolver::LinuxHleResolver::new();
            table
                .resolve_export_with_fallback(dll, name, Some(&hle))
                .or_else(|| hle.resolve_export_by_name(dll, name))
        }));
    }

    /// Configures the reported Xbox console model (`XboxSeriesX` or `XboxSeriesS`).
    #[inline]
    pub fn set_console_device_type(&self, dev: ConsoleDeviceType) {
        self.console_device_type.store(dev as u32, Ordering::Release);
    }

    /// Returns the configured Xbox console model (`XboxSeriesX` by default).
    #[inline]
    pub fn console_device_type(&self) -> ConsoleDeviceType {
        ConsoleDeviceType::from_u32(self.console_device_type.load(Ordering::Acquire))
    }

    /// Returns the recorded thread description for `tid`, if set via `SetThreadDescription`.
    pub fn thread_description(&self, tid: u32) -> Option<String> {
        self.thread_descriptions.lock().get(&tid).cloned()
    }

    /// Returns the host-scoped `evdev` / synthetic gamepad & keyboard manager backing `XInput`
    /// and `GameInput`.
    #[inline]
    pub const fn input_manager(&self) -> &Arc<Mutex<EvdevGamepadManager>> {
        &self.input
    }

    /// Returns the host-scoped PipeWire / silent-ring [`PipeWireAudioSink`] backing `XAudio2`.
    #[inline]
    pub const fn audio_sink(&self) -> &Arc<Mutex<PipeWireAudioSink>> {
        &self.audio_sink
    }

    /// Reconfigures the host audio sink (live PipeWire when `audio_enabled` and a PipeWire
    /// daemon is reachable, or silent ring fallback otherwise).
    pub fn configure_audio_sink(&self, format: AudioFormat, audio_enabled: bool) {
        let mut sink = self.audio_sink.lock();
        let _ = sink.stop();
        *sink = PipeWireAudioSink::open(format, audio_enabled);
    }

    /// Software-mixes `frames` stereo `f32` frames from every active `IXAudio2` engine on this
    /// host into [`Self::audio_sink`], returning the total frames pushed to the SPSC ring.
    pub fn mix_xaudio2_frames(&self, frames: usize) -> usize {
        mix_host_xaudio2_frames(self, frames)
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
        // 1. Terminate all XTaskQueue workers, DirectStorage queue workers, and join all guest
        //    threads BEFORE releasing virtual memory, physical pages, or heap allocations.
        self.task_queues.get_mut().shutdown_all();
        let ds_queues = std::mem::take(self.dstorage_queues.get_mut());
        for weak_q in ds_queues {
            if let Some(q) = weak_q.upgrade() {
                q.shutdown_and_join();
            }
        }
        let threads = std::mem::take(self.threads.get_mut());
        for th in threads {
            th.cancel_and_join();
        }
        self.xaudio2_engines.get_mut().clear();
        let _ = self.audio_sink.lock().stop();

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

enum ActiveHostRef {
    Strong(Arc<HleHostState>),
    Weak(Weak<HleHostState>),
}

impl ActiveHostRef {
    fn upgrade(&self) -> Option<Arc<HleHostState>> {
        match self {
            Self::Strong(arc) => Some(Arc::clone(arc)),
            Self::Weak(weak) => weak.upgrade(),
        }
    }
}

thread_local! {
    static ACTIVE_HOST_STACK: RefCell<Vec<(u64, ActiveHostRef)>> = const { RefCell::new(Vec::new()) };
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
        .try_with(|stack| stack.borrow().last().and_then(|(_, h)| h.upgrade()))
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

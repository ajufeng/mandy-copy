//! Explicitly scoped [`HleHostState`] and RAII thread-local activation guard.
//!
//! Ensures zero leaked global state across unit/integration tests and clean teardown of all
//! virtual allocations, `memfd_create` physical sections, mapped views, and NT sync handles.

use std::cell::RefCell;
use std::fs::File;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_linux_loader::{
    LoadedModuleTable, MappedPeMetadata, MappedPeModule, PeImageSet, RuntimeFunction,
    StaticTlsTemplate, lookup_live_module_metadata,
};
use vk_memory::{
    AddressSpace, GuestPageNumber, MAP_FLAG_IS_GUARDED, MAP_FLAG_IS_MEM_MAPPED, MAP_FLAG_ORIG_EXEC,
    MAP_FLAG_RESERVATION_HEAD, MAX_GUEST_VA, PAGE_SIZE_USIZE, SectionView, WritePolicy,
};
use vk_os_pal::{
    AudioFormat, AudioSink, HostVirtualMemory, NtSyncDriver, PAGE_GRANULARITY, PageProt,
    VirtualMemoryPal, map_section_shadow_view,
};

use crate::abi::{
    ConsoleDeviceType, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, HleError, MEM_4MB_PAGES,
    MEM_COMMIT, MEM_GRAPHICS, MEM_LARGE_PAGES, MEM_PHYSICAL, MEM_RESERVE, MEM_TOP_DOWN,
    PAGE_NOACCESS, PAGE_READWRITE, win32_prot_to_pal,
};
use crate::dstorage::DStorageStatusArrayShared;
use crate::dstorage_queue::QueueShared;
use crate::gameinput_evdev::EvdevGamepadManager;
use crate::ntdll::{RegisteredFunctionTable, StaticPdataEntry};
use crate::pipewire_audio::PipeWireAudioSink;
use crate::seh_unwind::VehRegistry;
use crate::threads::GuestThreadRecord;
use crate::trap_bridge::TrapState;
use crate::vfs::SandboxedVfs;
use crate::win32_ext_state::Win32ExtState;
use crate::win32_fs_crt::HostFsExtra;
use crate::win32_heap::HostHeapTable;
use crate::win32_sync::HostSyncState;
use crate::xaudio2::{XAudio2EngineShared, mix_host_xaudio2_frames};
use crate::xgameruntime::TaskQueueTable;

pub use crate::host_tables::{
    DEFAULT_MAIN_MODULE_HANDLE, HandleEntry, HandleTable, ModuleTable, PhysicalPageEntry,
    ProcLookupFn, TlsState, VmemRegion, XMemHeapBlock, XMemPhysicalPool, XMemSlotState,
    XMemVirtualRegion, normalize_dll_name,
};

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
    pub(crate) xmem_alloc_hooks: AtomicUsize,
    pub(crate) address_space: Mutex<Option<Arc<AddressSpace>>>,
    pub(crate) next_xmem_reservation_id: AtomicU32,
    pub(crate) tls: Mutex<TlsState>,
    pub(crate) modules: Mutex<ModuleTable>,
    pub(crate) loaded_modules: Mutex<Option<Arc<LoadedModuleTable>>>,
    pub(crate) main_module_meta: Mutex<Option<MappedPeMetadata>>,
    pub(crate) main_module_name: Mutex<String>,
    pub(crate) peb_ldr_addr: AtomicU64,
    pub(crate) static_tls_templates: Mutex<Vec<StaticTlsTemplate>>,
    pub(crate) threads: Mutex<Vec<Arc<GuestThreadRecord>>>,
    pub(crate) thread_descriptions: Mutex<FxHashMap<u32, String>>,
    pub(crate) unwind_tables: Mutex<Vec<RegisteredFunctionTable>>,
    pub(crate) static_pdata: Mutex<Vec<StaticPdataEntry>>,
    pub(crate) unwind_arena: Mutex<Vec<Arc<[RuntimeFunction]>>>,
    pub(crate) console_device_type: AtomicU32,
    pub(crate) task_queues: Mutex<TaskQueueTable>,
    pub(crate) dstorage_files: Mutex<FxHashMap<usize, Arc<Mutex<Option<File>>>>>,
    pub(crate) dstorage_status_arrays: Mutex<FxHashMap<usize, Arc<DStorageStatusArrayShared>>>,
    pub(crate) dstorage_queues: Mutex<Vec<Weak<QueueShared>>>,
    pub(crate) input: Arc<Mutex<EvdevGamepadManager>>,
    pub(crate) audio_sink: Arc<Mutex<PipeWireAudioSink>>,
    pub(crate) xaudio2_engines: Mutex<Vec<Weak<XAudio2EngineShared>>>,
    pub(crate) heap: Mutex<HostHeapTable>,
    pub(crate) sync: Mutex<HostSyncState>,
    pub(crate) veh: Mutex<VehRegistry>,
    pub(crate) trap_state: TrapState,
    pub(crate) fs_extra: Mutex<HostFsExtra>,
    pub(crate) ext: Mutex<Win32ExtState>,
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
            xmem_alloc_hooks: AtomicUsize::new(0),
            address_space: Mutex::new(None),
            next_xmem_reservation_id: AtomicU32::new(1),
            tls: Mutex::new(TlsState::new()),
            modules: Mutex::new(modules),
            loaded_modules: Mutex::new(None),
            main_module_meta: Mutex::new(None),
            main_module_name: Mutex::new(String::from("guest.exe")),
            peb_ldr_addr: AtomicU64::new(0),
            static_tls_templates: Mutex::new(Vec::new()),
            threads: Mutex::new(Vec::new()),
            thread_descriptions: Mutex::new(FxHashMap::default()),
            unwind_tables: Mutex::new(Vec::new()),
            static_pdata: Mutex::new(Vec::new()),
            unwind_arena: Mutex::new(Vec::new()),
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
            heap: Mutex::new(HostHeapTable::new()),
            sync: Mutex::new(HostSyncState::new()),
            veh: Mutex::new(VehRegistry::new()),
            trap_state: TrapState::new(),
            fs_extra: Mutex::new(HostFsExtra::new()),
            ext: Mutex::new(Win32ExtState::new()),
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

    /// Registers this host state as a process-wide weak fallback used ONLY on threads that do not
    /// have an explicit thread-local [`ActiveHleGuard`] (e.g., native Win32 `CreateThread` worker
    /// threads spawned by a guest PE under `vk-win-loader` on Windows/Wine).
    ///
    /// Thread-local guards from [`Self::activate`] always take strict precedence so concurrent
    /// unit tests remain fully isolated.
    pub fn activate_process_wide(self: &Arc<Self>) -> ProcessActiveHleGuard {
        let guard_id = NEXT_GUARD_ID.fetch_add(1, Ordering::Relaxed);
        PROCESS_ACTIVE_HOST_STACK
            .lock()
            .push((guard_id, Arc::downgrade(self)));
        ProcessActiveHleGuard { guard_id }
    }

    /// Registers a title-exported `__XMemAllocationHooks__` pointer for [`crate::xmem::XMemAlloc`]
    /// and [`crate::xmem::XMemFree`].
    ///
    /// # Safety
    /// `table` must point to a valid, aligned [`vk_d3d12x::XMemAllocationHooksTable`] whose
    /// backing image remains mapped until [`Self::clear_xmem_allocation_hooks`] is called.
    pub unsafe fn set_xmem_allocation_hooks(&self, table: *const vk_d3d12x::XMemAllocationHooksTable) {
        self.xmem_alloc_hooks
            .store(table as usize, Ordering::Release);
    }

    /// Clears any registered `__XMemAllocationHooks__` pointer before guest image teardown.
    pub fn clear_xmem_allocation_hooks(&self) {
        self.xmem_alloc_hooks.store(0, Ordering::Release);
    }

    /// Returns the registered `__XMemAllocationHooks__` pointer, if any.
    #[inline]
    pub(crate) fn xmem_allocation_hooks(&self) -> *const vk_d3d12x::XMemAllocationHooksTable {
        self.xmem_alloc_hooks.load(Ordering::Acquire)
            as *const vk_d3d12x::XMemAllocationHooksTable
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
    ///
    /// When `base` corresponds to a live [`MappedPeModule`], automatically populates
    /// `static_pdata`, `static_tls_templates`, and `main_module_meta` so `RtlLookupFunctionEntry`,
    /// `NtQueryVirtualMemory`, and `CreateThread` TLS callbacks work seamlessly for the main image.
    pub fn register_main_module(&self, name: &str, base: usize) -> usize {
        *self.main_module_name.lock() = name.to_string();
        let handle = self.modules.lock().set_main_module(name, base);
        if let Some(meta) = lookup_live_module_metadata(base) {
            if !meta.exception_functions.is_empty() {
                let entries: Arc<[RuntimeFunction]> = Arc::from(meta.exception_functions.as_slice());
                self.unwind_arena.lock().push(Arc::clone(&entries));
                let mut pdata = self.static_pdata.lock();
                pdata.retain(|e| e.base_address != base as u64);
                pdata.push(StaticPdataEntry {
                    base_address: base as u64,
                    mapped_len: meta.mapped_len,
                    entries,
                });
            }
            if let Some(ref tpl) = meta.static_tls_template {
                let mut tpls = self.static_tls_templates.lock();
                if tpls.is_empty() {
                    tpls.push(tpl.clone());
                } else {
                    tpls[0] = tpl.clone();
                }
            }
            *self.main_module_meta.lock() = Some(meta);
        } else {
            *self.main_module_meta.lock() = None;
        }
        self.sync_trap_modules_snapshot();
        handle
    }

    /// Registers a main [`MappedPeModule`] directly into `loaded_modules`, `static_tls_templates`,
    /// `static_pdata`, and `modules`.
    pub fn register_main_pe_module(&self, name: &str, module: Arc<MappedPeModule>) -> usize {
        let base = module.mapped_base();
        let handle = self.register_main_module(name, base);
        let table = {
            let mut guard = self.loaded_modules.lock();
            Arc::clone(guard.get_or_insert_with(|| Arc::new(LoadedModuleTable::new())))
        };
        table.register_named(name, module);
        self.sync_trap_modules_snapshot();
        handle
    }

    /// Registers an entire [`PeImageSet`] so child threads spawned via `CreateThread` inherit
    /// multi-DLL static TLS templates, `GetModuleHandleW` / `GetProcAddress` resolve sibling
    /// modules, and `RtlLookupFunctionEntry` / `NtQueryVirtualMemory` observe every mapped image.
    pub fn register_image_set(&self, image_set: &PeImageSet) {
        *self.main_module_meta.lock() = None;
        self.peb_ldr_addr
            .store(image_set.peb_ldr_addr(), Ordering::Release);
        *self.loaded_modules.lock() = Some(Arc::clone(image_set.module_table()));
        *self.static_tls_templates.lock() = image_set.tls_templates().to_vec();
        let mut pdata = self.static_pdata.lock();
        pdata.clear();
        let mut arena = self.unwind_arena.lock();
        let mut mods = self.modules.lock();
        let main_base = image_set.main_module().map(|m| m.mapped_base());
        for (name, module) in image_set.modules() {
            if Some(module.mapped_base()) == main_base {
                *self.main_module_name.lock() = name.clone();
                mods.set_main_module(&name, module.mapped_base());
            } else {
                mods.register(&name, Some(module.mapped_base()));
            }
            if !module.exception_functions().is_empty() {
                let entries: Arc<[RuntimeFunction]> = Arc::from(module.exception_functions());
                arena.push(Arc::clone(&entries));
                pdata.push(StaticPdataEntry {
                    base_address: module.mapped_base() as u64,
                    mapped_len: module.mapped_len(),
                    entries,
                });
            }
        }
        drop(arena);
        let table = Arc::clone(image_set.module_table());
        mods.set_proc_lookup(Arc::new(move |dll, name| {
            let hle = crate::resolver::LinuxHleResolver::new().with_api_tracing(true);
            table
                .resolve_export_with_fallback(dll, name, Some(&hle))
                .or_else(|| hle.resolve_export_by_name(dll, name))
        }));
        drop(mods);
        drop(pdata);
        self.sync_trap_modules_snapshot();
    }

    /// Attaches a unified [`vk_memory::AddressSpace`] so `XMemVirtualAlloc`,
    /// `XMemMapPhysicalPages`, `XMemUnmapPhysicalPages`, and `XMemFree` register and unmap
    /// CPU-mapped 64 KiB physical regions coherently with GPU address tracking.
    pub fn attach_address_space(&self, space: Arc<AddressSpace>) {
        *self.address_space.lock() = Some(space);
    }

    /// Returns the attached [`vk_memory::AddressSpace`], if any.
    pub fn address_space(&self) -> Option<Arc<AddressSpace>> {
        self.address_space.lock().clone()
    }

    /// Returns `(live_pages, free_list_slots, backing_chunk_count)` for `XMemPhysicalPool`.
    pub fn xmem_physical_pool_stats(&self) -> (usize, usize, usize) {
        self.xmem_phys.lock().stats()
    }

    /// Configures a jailed writable overlay directory for `CreateFileW` write opens and `WriteFile`.
    pub fn set_writable_overlay_root(&self, root_dir: impl AsRef<Path>) -> Result<(), HleError> {
        let vfs = SandboxedVfs::new(root_dir)?;
        self.fs_extra.lock().writable_overlay = Some(vfs);
        Ok(())
    }

    /// Sets the command line string returned by `GetCommandLineA` and `GetCommandLineW`.
    pub fn set_command_line(&self, cmd: &str) {
        self.fs_extra.lock().set_command_line(cmd);
    }

    /// Returns the guest exit code recorded by `ExitProcess`, if called.
    pub fn exit_process_code(&self) -> Option<u32> {
        self.fs_extra.lock().exit_process_code
    }

    /// Returns bytes written by guest code to stdout (`WriteFile(STD_OUTPUT_HANDLE)` / `puts` / `fwrite`).
    pub fn captured_stdout(&self) -> Vec<u8> {
        self.fs_extra.lock().stdout_capture.clone()
    }

    /// Returns bytes written by guest code to stderr (`WriteFile(STD_ERROR_HANDLE)`).
    pub fn captured_stderr(&self) -> Vec<u8> {
        self.fs_extra.lock().stderr_capture.clone()
    }

    /// Fires registered `RegisterAppConstrainedChangeNotification` callbacks (`constrained = 1`)
    /// followed by `RegisterAppStateChangeNotification` callbacks (`quiesced = 1`), strictly
    /// outside host locks, so titles flush saves cleanly before window close.
    pub fn fire_app_shutdown_notifications(&self) -> usize {
        crate::win32_core_sys::fire_app_shutdown_notifications_for_host(self)
    }

    /// Configures the host display extent `(width, height)` used by `CreateWindowExA`/`W` to
    /// proportionally clamp oversized top-level console windows (e.g. 4K on a 1080p display).
    pub fn set_display_extent(&self, width: u32, height: u32) {
        let clamped = if width > 0 && height > 0 {
            Some((
                width.min(i32::MAX as u32) as i32,
                height.min(i32::MAX as u32) as i32,
            ))
        } else {
            None
        };
        self.ext.lock().ntuser_display_extent = clamped;
    }

    pub(crate) fn next_xmem_reservation_id(&self) -> u32 {
        self.next_xmem_reservation_id
            .fetch_add(1, Ordering::Relaxed)
            .max(1)
    }

    /// Synchronizes a mapped 64 KiB `XMem` physical page slot into the attached [`AddressSpace`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sync_xmem_map_to_address_space(
        &self,
        target_va: usize,
        page_id: u64,
        entry: &PhysicalPageEntry,
        prot: PageProt,
        reservation_id: u32,
        is_head: bool,
        write_policy: WritePolicy,
        initially_guarded: bool,
    ) {
        let Some(space) = self.address_space.lock().clone() else {
            return;
        };
        let va_u64 = target_va as u64;
        if va_u64 >= MAX_GUEST_VA {
            return;
        }
        let Ok(page_u32) = u32::try_from(page_id) else {
            return;
        };
        let gpn = GuestPageNumber(page_u32);
        let handle = match space.lookup_guest_page(gpn) {
            Some(h) => h,
            None => {
                let Ok(shadow) =
                    map_section_shadow_view(&entry.section, entry.offset, PAGE_SIZE_USIZE)
                else {
                    return;
                };
                match space.allocate_guest_page(gpn, shadow, write_policy) {
                    Ok(h) => h,
                    Err(_) => return,
                }
            }
        };
        let mut flags = MAP_FLAG_IS_MEM_MAPPED;
        if initially_guarded {
            flags |= MAP_FLAG_IS_GUARDED;
        }
        if matches!(prot, PageProt::ExecuteRead | PageProt::ExecuteReadWrite) {
            flags |= MAP_FLAG_ORIG_EXEC;
        }
        if is_head {
            flags |= MAP_FLAG_RESERVATION_HEAD;
        }
        let _ = space.map_va(va_u64, handle, reservation_id, flags);
    }

    /// Unmaps a 64 KiB `XMem` VA slot from the attached [`AddressSpace`], if present.
    pub(crate) fn sync_xmem_unmap_from_address_space(&self, target_va: usize) {
        let Some(space) = self.address_space.lock().clone() else {
            return;
        };
        let va_u64 = target_va as u64;
        if va_u64 < MAX_GUEST_VA {
            let _ = space.unmap_va(va_u64);
        }
    }

    /// Detaches a freed physical page ID from the attached [`AddressSpace`], if present.
    pub(crate) fn sync_xmem_free_page_in_address_space(&self, page_id: u64) {
        let Some(space) = self.address_space.lock().clone() else {
            return;
        };
        if let Ok(page_u32) = u32::try_from(page_id) {
            let _ = space.free_guest_page(GuestPageNumber(page_u32));
        }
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

    /// Returns `true` if `addr` falls within any virtual memory reservation or `XMem` virtual
    /// region owned by this [`HleHostState`] (used by Windows hybrid `VirtualFree`/`VirtualProtect`
    /// /`VirtualQuery` hooks to route console allocations to HLE and native allocations to Win32).
    pub fn owns_virtual_address(&self, addr: usize) -> bool {
        if addr == 0 {
            return false;
        }
        {
            let vmem = self.vmem_regions.lock();
            if vmem
                .values()
                .any(|r| addr >= r.base && addr < r.base.saturating_add(r.size))
            {
                return true;
            }
        }
        let xmem = self.xmem_virtual.lock();
        xmem.values().any(|r| {
            let len = r.page_count.saturating_mul(PAGE_GRANULARITY);
            addr >= r.base_va && addr < r.base_va.saturating_add(len)
        })
    }

    /// Reserves or commits a 64 KiB-aligned `VirtualAlloc` region with strict flag & W^X checks.
    pub(crate) fn alloc_vmem(
        &self,
        hint_va: Option<usize>,
        size: usize,
        alloc_type: u32,
        protect: u32,
    ) -> Result<usize, u32> {
        let action_mask = MEM_COMMIT | MEM_RESERVE;
        let mod_mask =
            MEM_TOP_DOWN | MEM_LARGE_PAGES | MEM_GRAPHICS | MEM_4MB_PAGES | MEM_PHYSICAL;
        if size == 0
            || (alloc_type & !(action_mask | mod_mask)) != 0
            || (alloc_type & action_mask) == 0
        {
            return Err(ERROR_INVALID_PARAMETER);
        }
        let Some(aligned_len) = align_up_64k(size) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let cpu_prot = protect & !crate::abi::PAGE_GRAPHICS_MASK;
        let Some(pal_prot) = win32_prot_to_pal(cpu_prot) else {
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
            #[cfg(windows)]
            let (base_va, byte_len, is_private_commit) = {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn VirtualAlloc(
                        lp_address: *const std::ffi::c_void,
                        dw_size: usize,
                        fl_allocation_type: u32,
                        fl_protect: u32,
                    ) -> *mut std::ffi::c_void;
                }
                let hint_ptr = hint_va.unwrap_or(0) as *const std::ffi::c_void;
                // SAFETY: Reserves a fresh private `MEM_RESERVE` VA band (not a placeholder) so
                // subsequent `VirtualAlloc(va, size, MEM_COMMIT, prot)` commits pages natively on
                // Windows/Wine without failing `VirtualProtect` on uncommitted placeholders.
                let mut ptr = unsafe { VirtualAlloc(hint_ptr, aligned_len, MEM_RESERVE, PAGE_NOACCESS) };
                if ptr.is_null() && !hint_ptr.is_null() {
                    // SAFETY: Hint collided; retry letting the OS choose a free address.
                    ptr = unsafe {
                        VirtualAlloc(std::ptr::null(), aligned_len, MEM_RESERVE, PAGE_NOACCESS)
                    };
                }
                if ptr.is_null() {
                    return Err(ERROR_NOT_ENOUGH_MEMORY);
                }
                (ptr as usize, aligned_len, true)
            };
            #[cfg(not(windows))]
            let (base_va, byte_len, is_private_commit) = {
                let ph = self
                    .vmem
                    .reserve_placeholder(hint_va, aligned_len)
                    .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
                (ph.base_va, ph.byte_len, false)
            };
            self.vmem_regions.lock().insert(
                base_va,
                VmemRegion {
                    base: base_va,
                    size: byte_len,
                    allocation_protect: protect,
                    granule_committed: vec![false; granules],
                    granule_protect: vec![PAGE_NOACCESS; granules],
                    is_private_commit,
                },
            );
            Ok(base_va)
        }
    }
}

impl Drop for HleHostState {
    fn drop(&mut self) {
        // 1. Terminate all XTaskQueue workers, DirectStorage queue workers, and join all guest
        //    threads BEFORE releasing virtual memory, physical pages, or heap allocations.
        self.task_queues.get_mut().shutdown_all();
        self.ext.get_mut().shutdown_all();
        crate::xbox_shims_dispatch::chad::cleanup_host_chad(self as *const Self as usize);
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
        let opt_space = self.address_space.get_mut().clone();
        for reg in xregions {
            #[cfg(target_os = "linux")]
            {
                if let Some(ref space) = opt_space {
                    for (i, slot) in reg.slots.iter().enumerate() {
                        if matches!(*slot, XMemSlotState::Mapped { .. }) {
                            let va = reg.base_va + i * PAGE_GRANULARITY;
                            if (va as u64) < MAX_GUEST_VA {
                                let _ = space.unmap_va(va as u64);
                            }
                        }
                    }
                }
                // SAFETY: On Linux, a single `munmap` over `[base_va, base_va + len)` cleanly
                // unmaps both placeholders and mapped section views in O(1) syscalls.
                unsafe {
                    let _ = self
                        .vmem
                        .release_placeholder(reg.base_va, reg.page_count * PAGE_GRANULARITY);
                }
            }
            #[cfg(not(target_os = "linux"))]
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
                    if matches!(*slot, XMemSlotState::Mapped { .. })
                        && let Some(ref space) = opt_space
                        && (va as u64) < MAX_GUEST_VA
                    {
                        let _ = space.unmap_va(va as u64);
                    }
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
            for id in reg.owned_pages {
                if let Some(ref space) = opt_space
                    && let Ok(page_u32) = u32::try_from(id)
                {
                    let _ = space.free_guest_page(GuestPageNumber(page_u32));
                }
                let _ = self.xmem_phys.get_mut().free_page(id);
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

/// RAII guard registering a process-wide weak fallback [`HleHostState`] for native OS worker
/// threads (such as Win32 `CreateThread` threads on Windows/Wine) that have no thread-local
/// [`ActiveHleGuard`].
pub struct ProcessActiveHleGuard {
    guard_id: u64,
}

impl Drop for ProcessActiveHleGuard {
    fn drop(&mut self) {
        let target = self.guard_id;
        let mut stack = PROCESS_ACTIVE_HOST_STACK.lock();
        if let Some(pos) = stack.iter().rposition(|(id, _)| *id == target) {
            stack.remove(pos);
        }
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

static PROCESS_ACTIVE_HOST_STACK: Mutex<Vec<(u64, Weak<HleHostState>)>> = Mutex::new(Vec::new());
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
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        // SAFETY: `kernel32!GetCurrentThreadId` has no preconditions and returns the OS TID.
        let tid = unsafe { GetCurrentThreadId() };
        if tid != 0 {
            return tid;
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

/// Executes `f` against the active [`HleHostState`] for the calling thread (or the process-wide
/// weak fallback when the calling thread has no thread-local guard), or returns `default` if no
/// host is active.
#[inline]
pub fn with_active_host<R>(default: R, f: impl FnOnce(&Arc<HleHostState>) -> R) -> R {
    let host = ACTIVE_HOST_STACK
        .try_with(|stack| stack.borrow().last().and_then(|(_, h)| h.upgrade()))
        .ok()
        .flatten()
        .or_else(|| {
            let stack = PROCESS_ACTIVE_HOST_STACK.lock();
            stack.iter().rev().find_map(|(_, weak)| weak.upgrade())
        });
    match host {
        Some(h) => f(&h),
        None => default,
    }
}

/// Executes `op` while pinning any mapped [`AddressSpace`] pages in `[va, va + byte_len)` on
/// `host` for a host kernel write (`DirectStorage`, etc.) so `PAGE_READONLY` write-watch guards
/// never cause `EFAULT` / `ERROR_NOACCESS` and dirty bits are never dropped on background threads
/// without a thread-local [`ActiveHleGuard`].
///
/// The closure returns `(result, written)` so [`vk_memory::KernelWritePin::finish`] marks pinned
/// frames dirty strictly after `op` completes.
pub fn with_host_kernel_write_pin<R, F>(
    host: Option<&HleHostState>,
    va: u64,
    byte_len: u64,
    op: F,
) -> R
where
    F: FnOnce() -> (R, bool),
{
    let space_opt =
        if byte_len > 0 && va.checked_add(byte_len).is_some_and(|end| end <= MAX_GUEST_VA) {
            host.and_then(|h| h.address_space.lock().clone())
        } else {
            None
        };
    let pin = space_opt
        .as_ref()
        .and_then(|space| space.begin_kernel_write(va, byte_len).ok());
    let (res, written) = op();
    if let Some(p) = pin {
        p.finish(written);
    }
    res
}

/// Executes `op` while pinning any mapped [`AddressSpace`] pages in `[va, va + byte_len)` on the
/// currently active host (`ReadFile`, etc.) so `PAGE_READONLY` write-watch guards never cause
/// `EFAULT` / `ERROR_NOACCESS` inside OS syscalls.
///
/// The closure returns `(result, written)` so [`vk_memory::KernelWritePin::finish`] marks pinned
/// frames dirty strictly after `op` completes.
pub fn with_active_kernel_write_pin<R, F>(va: u64, byte_len: u64, op: F) -> R
where
    F: FnOnce() -> (R, bool),
{
    let host_opt = with_active_host(None, |host| {
        if byte_len > 0 && va.checked_add(byte_len).is_some_and(|end| end <= MAX_GUEST_VA) {
            host.address_space.lock().clone()
        } else {
            None
        }
    });
    let pin = host_opt
        .as_ref()
        .and_then(|space| space.begin_kernel_write(va, byte_len).ok());
    let (res, written) = op();
    if let Some(p) = pin {
        p.finish(written);
    }
    res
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

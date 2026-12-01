//! Shared device runtime state (`DeviceState`), frame-pacer bridge trait, CPU view
//! descriptor table, page-pool registry, and lazy fence-completion watcher shared by
//! `DeviceX` and all child COM objects.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;
use vk_cmd_ir::{
    CommandSignatureId, DepthStencilView, DescriptorHeapId, PipelineId, QueryHeapId,
    RenderTargetView, ResourceId, RootSignatureId,
};
use vk_memory::{
    AddressSpace, SYNTHETIC_TEX_KEY_ALIGN, VA_SYNTHETIC_TEX_END, VA_SYNTHETIC_TEX_START,
};
use vk_present::{
    Clock, FrameEventKind, FramePacer, FrameStatMask, FrameStatistic, FrameWaitFlags,
    FrameWaitOutcome, PacerStatus, PresentSync, PresentTiming,
};
use vk_scheduler::{
    FENCE_DEVICE_LOST_VALUE, FenceId, FenceRegistry, LogicalQueueId, SchedulerHandle,
};
use vk_textures::TextureRegistry;

use crate::abi::ConsoleAbiEra;
use crate::fence::FenceWaitHub;
use crate::hooks::{
    CommandReplayHook, DescriptorHook, DescriptorUpdate, PipelineCreationHook,
    ResourceCreationHook,
};

/// Xbox GDK `XMEM_ALLOCATION_HOOKS` callback table exported by console titles as
/// `__XMemAllocationHooks__`.
///
/// When installed on [`DeviceState`], internal D3D12 allocations (such as descriptor heap backing
/// memory) route through these `extern "win64"` callbacks so title-managed unified addresses match
/// what `GetCPUDescriptorHandleForHeapStart` / `GetGPUDescriptorHandleForHeapStart` return.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XMemAllocationHooksTable {
    pub alloc: Option<unsafe extern "win64" fn(size: usize, attributes: u64) -> *mut c_void>,
    pub free: Option<unsafe extern "win64" fn(ptr: *mut c_void, attributes: u64)>,
}

/// Default GPU timestamp frequency when no live Vulkan `timestampPeriod` is attached (100 MHz).
pub const DEFAULT_TIMESTAMP_FREQUENCY_HZ: u64 = 100_000_000;

/// Type-erased bridge to [`vk_present::FramePacer<C>`] allowing both production `SteadyClock`
/// and deterministic test [`vk_present::ManualClock`] pacers.
pub trait FramePacerBridge: Send + Sync {
    fn set_frame_interval(&self, period_us: u32, latency: u32) -> PacerStatus;
    fn schedule_frame_event(&self, event: FrameEventKind, offset_us: u32) -> PacerStatus;
    fn wait_frame_event(
        &self,
        event: FrameEventKind,
        timeout_ms: u32,
        flags: FrameWaitFlags,
    ) -> FrameWaitOutcome;
    fn get_frame_statistics(&self, token: u64, mask: FrameStatMask) -> (bool, Vec<FrameStatistic>);
    fn present_timing(&self, token: u64) -> PresentTiming;
    fn commit_present_token(&self, token: u64, sync: PresentSync);
    fn note_untokened_present(&self);
    fn mark_device_lost(&self);
}

impl<C: Clock + 'static> FramePacerBridge for FramePacer<C> {
    fn set_frame_interval(&self, period_us: u32, latency: u32) -> PacerStatus {
        FramePacer::set_frame_interval(self, period_us, latency)
    }

    fn schedule_frame_event(&self, event: FrameEventKind, offset_us: u32) -> PacerStatus {
        FramePacer::schedule_frame_event(self, event, offset_us)
    }

    fn wait_frame_event(
        &self,
        event: FrameEventKind,
        timeout_ms: u32,
        flags: FrameWaitFlags,
    ) -> FrameWaitOutcome {
        FramePacer::wait_frame_event(self, event, timeout_ms, flags)
    }

    fn get_frame_statistics(&self, token: u64, mask: FrameStatMask) -> (bool, Vec<FrameStatistic>) {
        FramePacer::get_frame_statistics(self, token, mask)
    }

    fn present_timing(&self, token: u64) -> PresentTiming {
        FramePacer::present_timing(self, token)
    }

    fn commit_present_token(&self, token: u64, sync: PresentSync) {
        FramePacer::commit_present_token(self, token, sync)
    }

    fn note_untokened_present(&self) {
        FramePacer::note_untokened_present(self)
    }

    fn mark_device_lost(&self) {
        FramePacer::mark_device_lost(self)
    }
}

/// Metadata recorded by `DeviceX` slots 74–75 (`RegisterPagePoolX` / `UnregisterPagePoolX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagePoolRegistration {
    pub handle: usize,
    pub base_va: u64,
    pub page_count: u32,
}

/// Per-plane composition metadata decoded from `D3D12XBOX_PRESENT_PLANE_PARAMETERS`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PresentPlaneInfo {
    /// Primary resource ID for this plane (`pp_resources[0]`).
    pub resource: Option<ResourceId>,
    /// Optional texel source sub-rectangle `[left, top, right, bottom]` (`p_src_view_rects[0]`).
    pub source_rect: Option<[i32; 4]>,
    /// Optional normalized destination placement `[left, top, right, bottom]` in `0.0..=1.0`
    /// (`p_dest_placement_base`).
    pub dest_rect: Option<[f32; 4]>,
    /// Raw `DXGI_COLOR_SPACE_TYPE` (`0` = SDR G22/P709, `10` = Linear G10, `12` = HDR10 ST.2084).
    pub color_space: i32,
    /// Raw scale filter (`0` = default/bilinear, `1` = point, `2` = linear).
    pub scale_filter: i32,
    /// Raw plane flags (`bit 0` = overlay, `bit 1` = straight alpha).
    pub flags: u32,
}

/// Record emitted whenever `QueueX::PresentX` runs (for compositor hooks and integration tests).
#[derive(Clone, Debug, PartialEq)]
pub struct PresentEvent {
    pub plane_count: u32,
    pub primary_resource: Option<ResourceId>,
    /// Decoded plane 0 (primary scene backbuffer) metadata, when `plane_count >= 1`.
    pub primary_plane: Option<PresentPlaneInfo>,
    /// Decoded plane 1 (optional UI/HUD overlay) metadata, when `plane_count >= 2`.
    pub overlay_plane: Option<PresentPlaneInfo>,
    pub frame_token: u64,
    pub sync: PresentSync,
}

/// CPU-side RTV / DSV descriptor table keyed by unified descriptor handle VA.
///
/// `OMSetRenderTargets`, `ClearRenderTargetView`, and `ClearDepthStencilView` look up
/// descriptors here synchronously during command recording so subsequent guest mutations to
/// CPU descriptor heaps cannot corrupt already-recorded command lists.
#[derive(Default)]
pub struct ViewDescriptorTable {
    rtvs: FxHashMap<u64, RenderTargetView>,
    dsvs: FxHashMap<u64, DepthStencilView>,
}

impl ViewDescriptorTable {
    pub fn insert_rtv(&mut self, handle_va: u64, view: RenderTargetView) {
        self.rtvs.insert(handle_va, view);
    }

    pub fn insert_dsv(&mut self, handle_va: u64, view: DepthStencilView) {
        self.dsvs.insert(handle_va, view);
    }

    pub fn get_rtv(&self, handle_va: u64) -> Option<RenderTargetView> {
        self.rtvs.get(&handle_va).copied()
    }

    pub fn get_dsv(&self, handle_va: u64) -> Option<DepthStencilView> {
        self.dsvs.get(&handle_va).copied()
    }

    /// Copies a CPU RTV descriptor entry if present at `src_va` into `dst_va` (removing stale
    /// `dst_va` if `src_va` is absent).
    pub fn copy_rtv(&mut self, dst_va: u64, src_va: u64) {
        if let Some(view) = self.rtvs.get(&src_va).copied() {
            self.rtvs.insert(dst_va, view);
        } else {
            self.rtvs.remove(&dst_va);
        }
    }

    /// Copies a CPU DSV descriptor entry if present at `src_va` into `dst_va` (removing stale
    /// `dst_va` if `src_va` is absent).
    pub fn copy_dsv(&mut self, dst_va: u64, src_va: u64) {
        if let Some(view) = self.dsvs.get(&src_va).copied() {
            self.dsvs.insert(dst_va, view);
        } else {
            self.dsvs.remove(&dst_va);
        }
    }
}

/// Construction configuration for [`DeviceState`] / `DeviceX`.
pub struct DeviceRuntimeConfig {
    pub abi_era: ConsoleAbiEra,
    pub scheduler: Option<SchedulerHandle>,
    pub fences: Option<Arc<FenceRegistry>>,
    pub address_space: Option<Arc<AddressSpace>>,
    /// Optional shared [`TextureRegistry`] (when `None`, `DeviceState` creates a private registry).
    pub texture_registry: Option<Arc<Mutex<TextureRegistry>>>,
    pub frame_pacer: Option<Arc<dyn FramePacerBridge>>,
    pub timestamp_frequency_hz: u64,
    pub xmem_base: u64,
    pub on_present: Option<Arc<dyn Fn(PresentEvent) + Send + Sync>>,
    /// Optional portable OS-event signal callback invoked alongside Win32 `SetEvent` when an
    /// asynchronous `ID3D12Fence::SetEventOnCompletion` handle fires (enables Linux testing).
    pub on_event_signal: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    /// Optional live command-list replay hook (`LiveVulkanSubmitter`) for `QueueX::ExecuteCommandLists`.
    pub command_replay: Option<Arc<dyn CommandReplayHook>>,
    /// Optional live Vulkan resource/heap creation hook for `DeviceX::Create*Resource*` / `CreateHeap`.
    pub resource_hook: Option<Arc<dyn ResourceCreationHook>>,
    /// Optional live PSO/FSSM compilation hook for `DeviceX::Create*PipelineState*` / `Deserialize*`.
    pub pipeline_hook: Option<Arc<dyn PipelineCreationHook>>,
    /// Optional live Bindless Set 0 descriptor hook for `CreateCBV`/`SRV`/`UAV`/`Sampler`.
    pub descriptor_hook: Option<Arc<dyn DescriptorHook>>,
}

impl Default for DeviceRuntimeConfig {
    fn default() -> Self {
        Self {
            abi_era: ConsoleAbiEra::Newer,
            scheduler: None,
            fences: None,
            address_space: None,
            texture_registry: None,
            frame_pacer: None,
            timestamp_frequency_hz: DEFAULT_TIMESTAMP_FREQUENCY_HZ,
            xmem_base: vk_memory::VA_XMEM_START,
            on_present: None,
            on_event_signal: None,
            command_replay: None,
            resource_hook: None,
            pipeline_hook: None,
            descriptor_hook: None,
        }
    }
}

#[derive(Default)]
struct WatcherControl {
    stop: bool,
    nudge_gen: u64,
}

struct WatcherSignal {
    ctrl: Mutex<WatcherControl>,
    cv: Condvar,
}

/// Shared runtime backing `DeviceX` and every child object it creates.
pub struct DeviceState {
    pub abi_era: ConsoleAbiEra,
    pub scheduler: Option<SchedulerHandle>,
    pub fences: Arc<FenceRegistry>,
    pub address_space: Option<Arc<AddressSpace>>,
    pub texture_registry: Arc<Mutex<TextureRegistry>>,
    pub frame_pacer: Arc<dyn FramePacerBridge>,
    pub timestamp_frequency_hz: u64,
    pub page_pools: Mutex<FxHashMap<usize, PagePoolRegistration>>,
    pub views: Mutex<ViewDescriptorTable>,
    pub on_present: Option<Arc<dyn Fn(PresentEvent) + Send + Sync>>,
    pub on_event_signal: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    pub command_replay: Option<Arc<dyn CommandReplayHook>>,
    pub resource_hook: Option<Arc<dyn ResourceCreationHook>>,
    pub pipeline_hook: Option<Arc<dyn PipelineCreationHook>>,
    pub descriptor_hook: Option<Arc<dyn DescriptorHook>>,
    /// Live `HeapX` backing address ranges: `(start_va, end_va, heap_type, flags)`.
    descriptor_heap_ranges: Mutex<Vec<(u64, u64, u32, u32)>>,
    /// CPU-side descriptor metadata mirrored for `CopyDescriptors*` shader-visible propagation.
    pub(crate) cpu_descriptors: Mutex<FxHashMap<u64, DescriptorUpdate>>,
    /// Parsed `RTS0` console user-SGPR layouts keyed by [`RootSignatureId`].
    pub(crate) root_sig_layouts:
        Mutex<FxHashMap<RootSignatureId, Arc<crate::root_sig_layout::RootSigLayout>>>,
    live_fences: Arc<Mutex<Vec<Weak<FenceWaitHub>>>>,
    watcher_sig: Arc<WatcherSignal>,
    watcher_thread: Mutex<Option<JoinHandle<()>>>,
    /// Synchronizes `GetDevice` COM identity lookup against primary `DeviceXObject` teardown.
    pub(crate) owner_device_lock: Mutex<()>,
    pub(crate) owner_device_raw: AtomicUsize,
    /// Enables 32-byte Xbox console-extended `CreateDescriptorHeap` tail probing (`+0x10` VA,
    /// `+0x18` byte size). Defaults to `false` for 16-byte PC callers and enabled by live Xbox
    /// guest PE execution (`leonida-vk::native_exec`).
    pub console_extended_descriptor_heap: AtomicBool,
    /// Pointer to a live guest/test [`XMemAllocationHooksTable`] (`__XMemAllocationHooks__`), or `0`
    /// when unset. Cleared before guest PE unload via [`Self::clear_xmem_allocation_hooks`].
    xmem_alloc_hooks_ptr: AtomicUsize,
    next_resource_id: AtomicU64,
    next_pso_id: AtomicU64,
    next_fence_id: AtomicU64,
    next_heap_id: AtomicU64,
    next_cmd_sig_id: AtomicU64,
    next_query_heap_id: AtomicU64,
    next_root_sig_id: AtomicU64,
    next_logical_queue_id: AtomicU32,
    next_page_pool_handle: AtomicUsize,
    next_synthetic_va: AtomicU64,
}

impl DeviceState {
    /// Builds a new [`DeviceState`] from `config`.
    pub fn new(config: DeviceRuntimeConfig) -> Arc<Self> {
        let fences = config
            .fences
            .unwrap_or_else(|| Arc::new(FenceRegistry::new()));
        let frame_pacer = config
            .frame_pacer
            .unwrap_or_else(|| Arc::new(FramePacer::new_steady()));
        let texture_registry = config
            .texture_registry
            .unwrap_or_else(|| Arc::new(Mutex::new(TextureRegistry::new(config.xmem_base))));
        Arc::new(Self {
            abi_era: config.abi_era,
            scheduler: config.scheduler,
            fences,
            address_space: config.address_space,
            texture_registry,
            frame_pacer,
            timestamp_frequency_hz: config.timestamp_frequency_hz.max(1),
            page_pools: Mutex::new(FxHashMap::default()),
            views: Mutex::new(ViewDescriptorTable::default()),
            on_present: config.on_present,
            on_event_signal: config.on_event_signal,
            command_replay: config.command_replay,
            resource_hook: config.resource_hook,
            pipeline_hook: config.pipeline_hook,
            descriptor_hook: config.descriptor_hook,
            descriptor_heap_ranges: Mutex::new(Vec::new()),
            cpu_descriptors: Mutex::new(FxHashMap::default()),
            root_sig_layouts: Mutex::new(FxHashMap::default()),
            live_fences: Arc::new(Mutex::new(Vec::new())),
            watcher_sig: Arc::new(WatcherSignal {
                ctrl: Mutex::new(WatcherControl::default()),
                cv: Condvar::new(),
            }),
            watcher_thread: Mutex::new(None),
            owner_device_lock: Mutex::new(()),
            owner_device_raw: AtomicUsize::new(0),
            console_extended_descriptor_heap: AtomicBool::new(false),
            xmem_alloc_hooks_ptr: AtomicUsize::new(0),
            next_resource_id: AtomicU64::new(1),
            next_pso_id: AtomicU64::new(1),
            next_fence_id: AtomicU64::new(1),
            next_heap_id: AtomicU64::new(1),
            next_cmd_sig_id: AtomicU64::new(1),
            next_query_heap_id: AtomicU64::new(1),
            next_root_sig_id: AtomicU64::new(1),
            next_logical_queue_id: AtomicU32::new(1),
            next_page_pool_handle: AtomicUsize::new(1),
            next_synthetic_va: AtomicU64::new(
                VA_SYNTHETIC_TEX_START + u64::from(SYNTHETIC_TEX_KEY_ALIGN),
            ),
        })
    }

    /// Registers the primary `DeviceXObject` raw pointer so child `GetDevice` calls preserve COM
    /// pointer identity without introducing a reference-count cycle.
    pub(crate) fn register_owner_device(&self, raw_ptr: usize) {
        let _guard = self.owner_device_lock.lock();
        self.owner_device_raw.store(raw_ptr, Ordering::Release);
    }

    /// Clears the primary `DeviceXObject` pointer during `DeviceXInner::drop`.
    pub(crate) fn clear_owner_device(&self) {
        let _guard = self.owner_device_lock.lock();
        self.owner_device_raw.store(0, Ordering::Release);
    }

    /// Enables or disables 32-byte Xbox console-extended `CreateDescriptorHeap` descriptor tail
    /// interpretation (`+0x10` title VA, `+0x18` byte size).
    pub fn set_console_extended_descriptor_heap(&self, enabled: bool) {
        self.console_extended_descriptor_heap
            .store(enabled, Ordering::Release);
    }

    /// Registers a live [`XMemAllocationHooksTable`] (`__XMemAllocationHooks__`) exported by a
    /// mapped guest PE image (or synthetic test).
    ///
    /// # Safety
    /// `table` must be null or remain readable (and its function pointers callable under
    /// `extern "win64"`) until [`Self::clear_xmem_allocation_hooks`] is called.
    pub unsafe fn set_xmem_allocation_hooks(&self, table: *const XMemAllocationHooksTable) {
        self.xmem_alloc_hooks_ptr
            .store(table as usize, Ordering::Release);
    }

    /// Clears any registered [`XMemAllocationHooksTable`] before guest PE unload.
    pub fn clear_xmem_allocation_hooks(&self) {
        self.xmem_alloc_hooks_ptr.store(0, Ordering::Release);
    }

    /// Allocates `size` bytes via the registered `__XMemAllocationHooks__` table if present.
    pub(crate) fn alloc_via_xmem_hooks(&self, size: usize, attributes: u64) -> Option<u64> {
        let raw = self.xmem_alloc_hooks_ptr.load(Ordering::Acquire);
        if raw == 0 {
            return None;
        }
        let table_ptr = raw as *const XMemAllocationHooksTable;
        // SAFETY: Caller of `set_xmem_allocation_hooks` guarantees `table_ptr` stays valid until
        // `clear_xmem_allocation_hooks`; use `read_unaligned` defensively against packed PE exports.
        let table = unsafe { table_ptr.read_unaligned() };
        let alloc_fn = table.alloc?;
        // SAFETY: Guest/test-supplied `extern "win64"` `XMemAlloc` hook callback.
        let ptr = unsafe { alloc_fn(size, attributes) };
        let va = ptr as u64;
        (va != 0).then_some(va)
    }

    /// Frees `va` via the registered `__XMemAllocationHooks__` table if still active.
    pub(crate) fn free_via_xmem_hooks(&self, va: u64, attributes: u64) {
        if va == 0 {
            return;
        }
        let raw = self.xmem_alloc_hooks_ptr.load(Ordering::Acquire);
        if raw == 0 {
            return;
        }
        let table_ptr = raw as *const XMemAllocationHooksTable;
        // SAFETY: Caller of `set_xmem_allocation_hooks` guarantees `table_ptr` stays valid until
        // `clear_xmem_allocation_hooks`; use `read_unaligned` defensively.
        let table = unsafe { table_ptr.read_unaligned() };
        if let Some(free_fn) = table.free {
            // SAFETY: Guest/test-supplied `extern "win64"` `XMemFree` hook callback for `va`.
            unsafe { free_fn(va as *mut c_void, attributes) };
        }
    }

    /// Validates a candidate title-managed descriptor heap VA `[va, va + len)` against canonical
    /// user-space bounds and, when an [`AddressSpace`] is attached, verifies the start and end
    /// pages are mapped in `AddressSpace::radix()`.
    pub(crate) fn is_valid_console_heap_va(&self, va: u64, len: u64) -> bool {
        if va < 0x10000 || !va.is_multiple_of(64) || (va >> 47) != 0 || len == 0 {
            return false;
        }
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        if (end >> 47) != 0 {
            return false;
        }
        if let Some(ref addr_space) = self.address_space {
            let radix = addr_space.radix();
            let first_mapped = radix.load(va).is_some_and(|leaf| leaf.is_mapped());
            let last_mapped = radix.load(end - 1).is_some_and(|leaf| leaf.is_mapped());
            if !first_mapped || !last_mapped {
                return false;
            }
        }
        true
    }

    /// Registers a live `HeapX` backing address range `[start_va, start_va + len_bytes)` so
    /// `CreateCBV`/`SRV`/`UAV`/`Sampler` and `CopyDescriptors*` can validate destination writes
    /// and distinguish CPU-only staging heaps from `SHADER_VISIBLE` heaps.
    pub(crate) fn register_descriptor_heap_range(
        &self,
        start_va: u64,
        len_bytes: u64,
        heap_type: u32,
        flags: u32,
    ) {
        if start_va != 0 && len_bytes > 0 {
            self.descriptor_heap_ranges.lock().push((
                start_va,
                start_va.saturating_add(len_bytes),
                heap_type,
                flags,
            ));
        }
    }

    /// Unregisters a `HeapX` backing address range when the heap drops and purges cached metadata.
    pub(crate) fn unregister_descriptor_heap_range(&self, start_va: u64) {
        if start_va != 0 {
            let removed = {
                let mut ranges = self.descriptor_heap_ranges.lock();
                ranges
                    .iter()
                    .position(|&(s, _, _, _)| s == start_va)
                    .map(|pos| ranges.swap_remove(pos))
            };
            if let Some((start, stop, _, _)) = removed {
                self.cpu_descriptors
                    .lock()
                    .retain(|&va, _| va < start || va >= stop);
            }
        }
    }

    /// Validates `[dest_va, dest_va + write_bytes)` inside a live `HeapX` owned by this device.
    /// Returns `Some(true)` for a `SHADER_VISIBLE` heap, `Some(false)` for a CPU-only heap, or
    /// `None` if unaligned / out of bounds.
    pub(crate) fn descriptor_dest_kind(&self, dest_va: u64, write_bytes: usize) -> Option<bool> {
        if dest_va == 0 || write_bytes == 0 || !dest_va.is_multiple_of(4) {
            return None;
        }
        let end = dest_va.checked_add(write_bytes as u64)?;
        let ranges = self.descriptor_heap_ranges.lock();
        if let Some(sv) = ranges.iter().find_map(|&(start, stop, _, flags)| {
            (dest_va >= start && end <= stop).then_some((flags & 1) != 0)
        }) {
            return Some(sv);
        }
        drop(ranges);
        // On Xbox Series D3D12-X (console-extended mode), titles may write descriptors directly
        // into mapped XMem GPU/CPU memory without a `CreateDescriptorHeap` wrapper.
        if self.console_extended_descriptor_heap.load(Ordering::Acquire)
            && let Some(ref addr_space) = self.address_space
            && (end >> 47) == 0
        {
            let radix = addr_space.radix();
            if radix.load(dest_va).is_some_and(|leaf| leaf.is_mapped())
                && radix.load(end - 1).is_some_and(|leaf| leaf.is_mapped())
            {
                return Some(true);
            }
        }
        None
    }

    /// Allocates the next monotonic [`ResourceId`].
    #[inline]
    pub fn alloc_resource_id(&self) -> ResourceId {
        ResourceId(self.next_resource_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next monotonic [`PipelineId`].
    #[inline]
    pub fn alloc_pipeline_id(&self) -> PipelineId {
        PipelineId(self.next_pso_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next monotonic [`FenceId`].
    #[inline]
    pub fn alloc_fence_id(&self) -> FenceId {
        FenceId(self.next_fence_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next monotonic [`DescriptorHeapId`].
    #[inline]
    pub fn alloc_heap_id(&self) -> DescriptorHeapId {
        DescriptorHeapId(self.next_heap_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next monotonic [`CommandSignatureId`].
    #[inline]
    pub fn alloc_cmd_sig_id(&self) -> CommandSignatureId {
        CommandSignatureId(self.next_cmd_sig_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next monotonic [`QueryHeapId`].
    #[inline]
    pub fn alloc_query_heap_id(&self) -> QueryHeapId {
        QueryHeapId(self.next_query_heap_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next monotonic [`RootSignatureId`].
    #[inline]
    pub fn alloc_root_sig_id(&self) -> RootSignatureId {
        RootSignatureId(self.next_root_sig_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocates the next non-zero monotonic [`LogicalQueueId`] for a new `QueueX`.
    #[inline]
    pub fn alloc_logical_queue_id(&self) -> LogicalQueueId {
        loop {
            let id = self.next_logical_queue_id.fetch_add(1, Ordering::Relaxed);
            if id != 0 {
                return LogicalQueueId(id);
            }
        }
    }

    /// Allocates the next non-zero monotonic page-pool registration handle (DeviceX slot 74).
    #[inline]
    pub fn alloc_page_pool_handle(&self) -> usize {
        loop {
            let h = self.next_page_pool_handle.fetch_add(1, Ordering::Relaxed);
            if h != 0 {
                return h;
            }
        }
    }

    /// Allocates a unique synthetic committed-texture VA in `[4 GiB, 5 GiB)` (256 B aligned),
    /// returning `None` if the synthetic VA range is exhausted (never reusing/colliding VAs).
    pub fn alloc_synthetic_va(&self) -> Option<u64> {
        let step = u64::from(SYNTHETIC_TEX_KEY_ALIGN);
        let mut cur = self.next_synthetic_va.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(step)?;
            if cur >= VA_SYNTHETIC_TEX_END {
                return None;
            }
            match self.next_synthetic_va.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Registers a live [`FenceWaitHub`] weak reference so `mark_device_lost()` and the lazy
    /// GPU fence watcher can wake all pending waiters without leaking fences.
    pub(crate) fn register_live_fence(&self, hub: &Arc<FenceWaitHub>) {
        let mut live = self.live_fences.lock();
        live.retain(|w| w.strong_count() > 0);
        live.push(Arc::downgrade(hub));
    }

    /// Ensures the single lazy per-device fence watcher thread is running and nudges it to poll
    /// active asynchronous `SetEventOnCompletion` waiters.
    pub(crate) fn nudge_fence_watcher(&self) {
        if self.scheduler.is_none() {
            return;
        }
        {
            let mut slot = self.watcher_thread.lock();
            if slot.is_none() {
                let live_fences = Arc::clone(&self.live_fences);
                let sig = Arc::clone(&self.watcher_sig);
                let sched = self.scheduler.clone();
                let fences = Arc::clone(&self.fences);
                let on_event = self.on_event_signal.clone();
                if let Ok(jh) = std::thread::Builder::new()
                    .name("vk-d3d12x-fence-watch".to_owned())
                    .spawn(move || {
                        run_fence_watcher(live_fences, sig, sched, fences, on_event);
                    })
                {
                    *slot = Some(jh);
                }
            }
        }
        let mut ctrl = self.watcher_sig.ctrl.lock();
        ctrl.nudge_gen = ctrl.nudge_gen.wrapping_add(1);
        self.watcher_sig.cv.notify_all();
    }

    /// Returns `true` if device loss has been latched on either the scheduler or fence registry.
    pub fn is_device_lost(&self) -> bool {
        self.fences.is_poisoned()
            || self
                .scheduler
                .as_ref()
                .is_some_and(SchedulerHandle::is_device_lost)
    }

    /// Poisons all fence slot-12 words to `u64::MAX`, wakes all pending fence waiters, and
    /// notifies the frame pacer.
    pub fn mark_device_lost(&self) {
        self.fences.poison_all_device_lost();
        let hubs: Vec<Arc<FenceWaitHub>> = {
            let mut live = self.live_fences.lock();
            live.retain(|w| w.strong_count() > 0);
            live.iter().filter_map(Weak::upgrade).collect()
        };
        for hub in hubs {
            hub.value_word
                .store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
            hub.notify_waiters(FENCE_DEVICE_LOST_VALUE, self.on_event_signal.as_deref());
        }
        self.frame_pacer.mark_device_lost();
        let mut ctrl = self.watcher_sig.ctrl.lock();
        ctrl.nudge_gen = ctrl.nudge_gen.wrapping_add(1);
        self.watcher_sig.cv.notify_all();
    }
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        {
            let mut ctrl = self.watcher_sig.ctrl.lock();
            ctrl.stop = true;
            self.watcher_sig.cv.notify_all();
        }
        if let Some(jh) = self.watcher_thread.lock().take() {
            let _ = jh.join();
        }
    }
}

fn run_fence_watcher(
    live_fences: Arc<Mutex<Vec<Weak<FenceWaitHub>>>>,
    sig: Arc<WatcherSignal>,
    scheduler: Option<SchedulerHandle>,
    fences: Arc<FenceRegistry>,
    on_event_signal: Option<Arc<dyn Fn(usize) + Send + Sync>>,
) {
    loop {
        let hubs: Vec<Arc<FenceWaitHub>> = {
            let mut list = live_fences.lock();
            list.retain(|w| w.strong_count() > 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        let lost = fences.is_poisoned()
            || scheduler
                .as_ref()
                .is_some_and(SchedulerHandle::is_device_lost);
        let mut any_pending = false;
        for hub in &hubs {
            let cur = if lost {
                hub.value_word
                    .store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
                FENCE_DEVICE_LOST_VALUE
            } else {
                hub.value_word.load(Ordering::Acquire)
            };
            if hub.has_pending_waiters() {
                hub.notify_waiters(cur, on_event_signal.as_deref());
                if hub.has_pending_waiters() {
                    any_pending = true;
                }
            }
        }
        let mut ctrl = sig.ctrl.lock();
        if ctrl.stop {
            break;
        }
        if any_pending {
            let _ = sig.cv.wait_for(&mut ctrl, Duration::from_millis(1));
        } else {
            let gen_before = ctrl.nudge_gen;
            while !ctrl.stop && ctrl.nudge_gen == gen_before {
                sig.cv.wait(&mut ctrl);
            }
        }
        if ctrl.stop {
            break;
        }
    }
}

/// Converts a [`vk_present::PacerStatus`] into the matching Win32/D3D12 `HRESULT`.
pub const fn pacer_status_to_hresult(status: PacerStatus) -> crate::types::HResult {
    match status {
        PacerStatus::Ok => crate::types::S_OK,
        PacerStatus::TimedOutWithToken => crate::types::S_FALSE,
        PacerStatus::Timeout => crate::types::HRESULT_WAIT_TIMEOUT,
        PacerStatus::InvalidArg => crate::types::E_INVALIDARG,
        PacerStatus::InvalidState => crate::types::HRESULT_INVALID_STATE,
        PacerStatus::DeviceLost => crate::types::DXGI_ERROR_DEVICE_REMOVED,
    }
}

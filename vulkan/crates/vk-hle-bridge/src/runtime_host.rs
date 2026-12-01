//! [`VulkanRuntimeHost`] & [`RuntimeConfig`]: Top-level owner and coordinator of all
//! Rust Vulkan runtime crates with strict deterministic, leak-free `Drop` teardown:
//! 1. `PresentWorker` -> 2. `QueueScheduler` -> 3. `DeviceX` & `FramePacer` ->
//! 4. `LiveVulkanSubmitter`, `BridgeDescriptorManager`, `LiveSparseBridge`, `BridgePipelineHook`,
//!    `BridgeDetileDispatcher`, `GpuBcpackHelper` -> 5. `PresentBridge` & `SurfaceHost` ->
//! 6. `PipelineSubmitGate`, `PipelineLibrary`, shader providers ->
//! 7. `BindlessDescriptorSet` & `UnifiedPipelineLayout` -> 8. `TextureRegistry` ->
//! 9. `AddressSpace` -> 10. `VulkanDevice` -> `VulkanInstance`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;
use vk_backend::{
    BindlessConfig, BindlessDescriptorSet, DeviceConfig, InstanceConfig, PipelineLayoutTier,
    QueueRole, QuirkOverrides, SurfaceMode, UnifiedPipelineLayout, VulkanDevice, VulkanInstance,
};
use vk_cmd_ir::PipelineId;
use vk_d3d12x::{
    ActiveDeviceRuntimeGuard, CommandReplayHook, ComPtr, DescriptorHook, DeviceRuntimeConfig,
    DeviceVtable, DeviceXInner, DeviceXObject, ListXObject, PipelineCreationHook,
    ResourceCreationHook, ResourceXObject, create_device_x, install_active_runtime_device,
};
use vk_memory::{AddressSpace, AddressSpaceConfig, ArenaAddressingKind, MemoryBackingKind};
use vk_os_pal::HostPageProtectOps;
use vk_pipelines::{
    CompilePriority, CompiledPipeline, CompilerPoolConfig, ComputePsoDesc, LookupResult,
    ManifestCompatibility, OfflineSpirvProvider, OnlineRustSpirvProvider, PipelineLibrary,
    PipelineLibraryConfig, PsoSideEffects, ShaderProvider, ShaderRequest, ShaderStageInput,
    ShaderStageKind, ValidatedDigestTable, target_caps_from_device,
};
use vk_present::{
    ComposeRing, FramePacer, HeadlessSurfaceHost, PackageSplashImage, PresentComposer,
    PresentHandle, PresentWorker, PresentWorkerConfig, PresentWorkerStats, SteadyClock,
    SurfaceExtent, SurfaceHost, SwapchainConfig,
};
use vk_replay::{ReplayBufferBinding, ReplayImageBinding};
use vk_scheduler::{QueueScheduler, SchedulerConfig, SchedulerHandle, WaitSet};
use vk_textures::{
    FormatSupport, GpuBcpackHelper, TextureRegistry, device_supports_gpu_bcpack, dxgi_to_vk,
};

use crate::bindless_descriptors::BridgeDescriptorManager;
use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::detile_bridge::BridgeDetileDispatcher;
use crate::error::BridgeError;
use crate::present_bridge::{ComposeCommandPool, PresentBridge};
use crate::pso_bridge::BridgePipelineHook;
pub use crate::runtime_config::{
    DEFAULT_RUNTIME_MAX_FRAMES, DEFAULT_RUNTIME_SNAPSHOT_RING_BYTES, RuntimeConfig,
};
use crate::sparse_bridge::{LiveSparseBridge, SparseBridgeStats};
use crate::submitter::{LiveVulkanSubmitter, SubmitSegmentOutcome};

/// [`vk_scheduler::ValueMemory`] backed by live [`AddressSpace`] unified physical frames so
/// `vk-scheduler` `WaitValue` / `WriteValue` gates observe CPU writes and canonicalize aliases.
struct AddressSpaceValueMemory {
    address_space: Arc<AddressSpace>,
}

impl vk_scheduler::ValueMemory for AddressSpaceValueMemory {
    fn canonical_key(&self, va: vk_cmd_ir::GpuVa) -> vk_scheduler::CanonicalValueKey {
        if let Some((frame_id, page_offset)) = self.address_space.resolve_canonical_va(va.0) {
            vk_scheduler::CanonicalValueKey {
                frame_id,
                page_offset,
            }
        } else {
            vk_scheduler::CanonicalValueKey {
                frame_id: vk_memory::PhysFrameId((va.0 >> vk_memory::PAGE_SHIFT) as u32),
                page_offset: (va.0 & (vk_memory::PAGE_SIZE - 1)) as u32,
            }
        }
    }

    fn read_value(&self, va: vk_cmd_ir::GpuVa, size: vk_cmd_ir::ValueSize) -> Option<u64> {
        let len = match size {
            vk_cmd_ir::ValueSize::U32 => 4,
            vk_cmd_ir::ValueSize::U64 => 8,
        };
        self.address_space.read_mapped_word(va.0, len)
    }

    fn write_value(&self, va: vk_cmd_ir::GpuVa, value: u64, size: vk_cmd_ir::ValueSize) -> bool {
        let len = match size {
            vk_cmd_ir::ValueSize::U32 => 4,
            vk_cmd_ir::ValueSize::U64 => 8,
        };
        self.address_space.write_mapped_word(va.0, value, len)
    }
}

/// Complete live end-to-end Vulkan runtime host owning and coordinating all subsystems
/// with deterministic, leak-free `Drop` teardown.
pub struct VulkanRuntimeHost {
    // Option wrappers enforce exact explicit teardown order in `Drop`:
    present_worker: Option<PresentWorker>,
    scheduler: Option<QueueScheduler>,
    submitter: Option<Arc<LiveVulkanSubmitter>>,
    descriptor_mgr: Option<Arc<BridgeDescriptorManager>>,
    sparse_bridge: Option<Arc<LiveSparseBridge>>,
    pso_hook: Option<Arc<BridgePipelineHook>>,
    detile_dispatcher: Option<Arc<BridgeDetileDispatcher>>,
    pub(crate) bcpack_helper: Option<Arc<GpuBcpackHelper>>,
    present_bridge: Option<Arc<PresentBridge>>,
    headless_host: Option<Arc<HeadlessSurfaceHost>>,
    surface_host: Option<Arc<dyn SurfaceHost>>,
    frame_pacer: Option<Arc<FramePacer<SteadyClock>>>,
    device_x: Option<ComPtr<DeviceVtable, DeviceXInner>>,
    submit_gate: Option<Arc<PipelineSubmitGate>>,
    pipeline_library: Option<Arc<PipelineLibrary>>,
    online_provider: Option<Arc<OnlineRustSpirvProvider>>,
    offline_provider: Option<Arc<OfflineSpirvProvider>>,
    bindless_set: Option<BindlessDescriptorSet>,
    pipeline_layout: Option<Arc<UnifiedPipelineLayout>>,
    texture_registry: Option<Arc<Mutex<TextureRegistry>>>,
    address_space: Option<Arc<AddressSpace>>,
    device: Option<Arc<VulkanDevice>>,
    instance: Option<Arc<VulkanInstance>>,
    memory_strategy: MemoryBackingKind,
    arena_kind: ArenaAddressingKind,
    default_wave_probe: vk_shader_compiler::ShaderManifest,
    next_bridge_pso_id: AtomicU64,
}

impl VulkanRuntimeHost {
    /// Boots a complete headless [`VulkanRuntimeHost`] backed by [`HeadlessSurfaceHost`].
    pub fn new_headless(mut config: RuntimeConfig) -> Result<Self, BridgeError> {
        config.surface_mode = SurfaceMode::Headless;
        let headless = Arc::new(HeadlessSurfaceHost::new(
            config.surface_extent.width.max(1),
            config.surface_extent.height.max(1),
        ));
        let surface_host: Arc<dyn SurfaceHost> = headless.clone();
        Self::new_internal(config, surface_host, Some(headless))
    }

    /// Boots a [`VulkanRuntimeHost`] attached to a caller-provided [`SurfaceHost`]
    /// (`WaylandSurfaceHost`, `Win32SurfaceHost`, or `HeadlessSurfaceHost`).
    pub fn new_with_surface(
        mut config: RuntimeConfig,
        surface_host: Arc<dyn SurfaceHost>,
    ) -> Result<Self, BridgeError> {
        config.surface_mode = surface_host.surface_mode();
        Self::new_internal(config, surface_host, None)
    }

    fn new_internal(
        config: RuntimeConfig,
        surface_host: Arc<dyn SurfaceHost>,
        headless_host: Option<Arc<HeadlessSurfaceHost>>,
    ) -> Result<Self, BridgeError> {
        let inst_cfg = InstanceConfig {
            app_name: config.app_name.clone(),
            api_version: vk::make_api_version(0, 1, 4, 0),
            surface_mode: config.surface_mode,
            validation: config.validation,
            synchronization_validation: config.synchronization_validation,
            request_swapchain_colorspace: config.surface_mode != SurfaceMode::Headless,
        };
        let instance = Arc::new(VulkanInstance::new(&inst_cfg)?);

        let dev_cfg = DeviceConfig {
            selection: config.device_selection.clone(),
            allow_bring_up_tier: config.allow_bring_up_tier,
            quirk_overrides: QuirkOverrides::from_env(),
            enable_swapchain: config.surface_mode != SurfaceMode::Headless,
            ..DeviceConfig::default()
        };
        let device = Arc::new(VulkanDevice::new(Arc::clone(&instance), &dev_cfg)?);

        let max_frames = config.max_frames.max(64);
        let piece_hash_lru_cap_bytes = max_frames
            .saturating_mul(vk_memory::HASH_TABLE_BYTES_PER_FRAME)
            .max(vk_memory::DEFAULT_PIECE_HASH_LRU_CAP_BYTES);
        let addr_cfg = AddressSpaceConfig {
            max_frames,
            piece_hash_lru_cap_bytes,
            snapshot_ring_bytes: config.snapshot_ring_bytes.max(64 * 1024),
            ..AddressSpaceConfig::default()
        };
        let address_space = Arc::new(AddressSpace::try_new(
            addr_cfg,
            Arc::new(HostPageProtectOps::new()),
        )?);
        let texture_registry = Arc::new(Mutex::new(TextureRegistry::new(vk_memory::VA_XMEM_START)));

        // Bindless Set 0 + unified `VkPipelineLayout`.
        let bindless_cfg = BindlessConfig::from_capabilities(device.caps());
        let pipeline_layout = Arc::new(UnifiedPipelineLayout::new(
            Arc::clone(&device),
            bindless_cfg.clone(),
            config.pipeline_layout_mode,
        )?);
        let bindless_set = pipeline_layout.allocate_set0()?;

        // Pipeline compiler pool + cache + online/offline shader providers.
        let mut pool_cfg = CompilerPoolConfig::default();
        if let Some(workers) = config.compiler_workers {
            pool_cfg.worker_count = workers.max(1);
        }
        let mut large_gate_cfg = vk_pipelines::LargeModuleGateConfig::default();
        if let Some(max_inflight) = config.large_module_max_inflight {
            large_gate_cfg.max_inflight = max_inflight.max(1);
        }
        if let Some(budget) = config.large_module_ram_budget_bytes {
            large_gate_cfg.ram_budget_bytes = Some(budget);
        }
        let lib_cfg = PipelineLibraryConfig {
            cache_root_dir: config.cache_root_dir.clone(),
            enable_gpl_fast_link: config.enable_gpl_fast_link,
            enable_background_lto_upgrade: false,
            pool: pool_cfg,
            compile_gate: config.compile_gate,
            large_module_gate: large_gate_cfg,
        };
        let pipeline_library = Arc::new(PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&pipeline_layout),
            lib_cfg,
        )?);

        let pc_tail_ubo = matches!(
            pipeline_layout.tier(),
            PipelineLayoutTier::TailUbo128 { .. }
        );
        let compat = ManifestCompatibility::from_device_caps(device.caps(), pc_tail_ubo);
        let offline_provider = match &config.offline_spirv_dir {
            Some(dir) => match OfflineSpirvProvider::from_dir(dir, compat) {
                Ok(provider) => Some(Arc::new(provider)),
                Err(err) => {
                    tracing::warn!(
                        dir = %dir.display(),
                        error = %err,
                        "offline SPIR-V directory index is not a compatible OfflineShaderIndex; falling back to OnlineRustSpirvProvider"
                    );
                    None
                }
            },
            None => None,
        };
        let target_caps = target_caps_from_device(device.caps());
        let online_provider = Arc::new(OnlineRustSpirvProvider::new(
            target_caps,
            ValidatedDigestTable::allow_all(),
            offline_provider.clone(),
        )?);

        // Acyclic `PipelineSubmitGate` plugged into `vk-scheduler` owner threads.
        let submit_gate = Arc::new(PipelineSubmitGate::from_library(
            Arc::clone(&pipeline_library),
            true,
        ));

        let sched_cfg = SchedulerConfig {
            max_frames: config.max_frames.max(64),
            submit_credits: Some(address_space.submit_credits().clone()),
            value_memory: Arc::new(AddressSpaceValueMemory {
                address_space: Arc::clone(&address_space),
            }),
            ..SchedulerConfig::default()
        }
        .with_submit_gate(Arc::clone(&submit_gate) as Arc<dyn vk_scheduler::SubmitGate>);
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), sched_cfg)?;
        let sched_handle = scheduler.handle();

        // Live unified-memory `SparseArena` + `BackingPool` + `GpuWriteBackQueue` (`MEM-01`..`MEM-03`).
        let sparse_bridge = Arc::new(LiveSparseBridge::new(
            Arc::clone(&device),
            Arc::clone(&address_space),
            sched_handle.clone(),
            config.forced_memory_strategy,
            config.forced_arena_strategy,
        )?);
        let memory_strategy = sparse_bridge.backing_kind();
        let arena_kind = sparse_bridge.arena_kind();

        // Live command-IR replay & submission engine + Bindless Set 0 descriptor manager + GPU detiler.
        let submitter = Arc::new(LiveVulkanSubmitter::new(
            Arc::clone(&device),
            Arc::clone(&pipeline_layout),
            Some(bindless_set.set()),
            sched_handle.clone(),
            Arc::clone(&submit_gate),
        )?);
        submitter.attach_sparse_bridge(Arc::clone(&sparse_bridge), Arc::clone(&address_space));
        let descriptor_mgr = Arc::new(BridgeDescriptorManager::new(
            Arc::clone(&device),
            submitter.suballocator(),
            bindless_set.set(),
            bindless_cfg,
            Arc::downgrade(&submitter),
        )?);
        submitter.attach_descriptor_resolver(
            Arc::downgrade(&descriptor_mgr),
            Arc::clone(&texture_registry),
        );
        let detile_dispatcher = Arc::new(BridgeDetileDispatcher::new(
            Arc::clone(&device),
            config.detile_policy,
        )?);
        let bcpack_helper = if device_supports_gpu_bcpack(&device) {
            GpuBcpackHelper::new(Arc::clone(&device)).ok().map(Arc::new)
        } else {
            None
        };

        // Presentation: 3-slot ComposeRing + PresentComposer + FramePacer + PresentWorker.
        let initial_ext = SurfaceExtent::new(
            config.surface_extent.width.max(1),
            config.surface_extent.height.max(1),
        );
        let compose_ring = Arc::new(ComposeRing::new(Arc::clone(&device), initial_ext)?);
        let composer = PresentComposer::new(Arc::clone(&device))?;
        let compose_pool = ComposeCommandPool::new(
            Arc::clone(&device),
            device.queues().direct.family_index,
        )?;
        let frame_pacer = Arc::new(FramePacer::new_steady());
        let worker_cfg = PresentWorkerConfig {
            swapchain: SwapchainConfig {
                vsync: config.vsync,
                enable_readback: config.enable_capture_readback,
                headless_format: vk::Format::R8G8B8A8_UNORM,
            },
            ..PresentWorkerConfig::default()
        };
        let present_worker = PresentWorker::spawn(
            Arc::clone(&device),
            Arc::clone(&surface_host),
            Arc::clone(&compose_ring),
            Arc::clone(&frame_pacer),
            worker_cfg,
        )?;
        let present_handle = present_worker.handle();

        let present_bridge = Arc::new(PresentBridge {
            device: Arc::clone(&device),
            surface_host: Arc::clone(&surface_host),
            startup_splash: Mutex::new(None),
            compose_ring,
            composer,
            compose_pool: Mutex::new(compose_pool),
            present_handle,
            submit_gate: Arc::clone(&submit_gate),
            pipeline_library: Arc::clone(&pipeline_library),
            submitter: Arc::downgrade(&submitter),
            composed_presents: AtomicU64::new(0),
        });
        let bridge_weak = Arc::downgrade(&present_bridge);

        let default_wave_probe = vk_shader_compiler::compile_bytes(
            &0xBF81_0000u32.to_le_bytes(),
            online_provider.target_caps(),
            None,
            None,
        )?
        .manifest;

        let pso_hook = Arc::new(BridgePipelineHook::new(
            Arc::clone(&pipeline_library),
            Arc::clone(&online_provider),
            offline_provider.clone(),
            Arc::clone(&submit_gate),
            Arc::downgrade(&submitter),
            default_wave_probe.clone(),
        ));
        *submitter.pipeline_hook.write() = Some(Arc::downgrade(&pso_hook));

        // Compute GPU timestamp frequency from probed `timestampPeriod` (ns/tick).
        let ts_period = device.caps().timestamp_period;
        let timestamp_frequency_hz = if ts_period > 0.0 && ts_period.is_finite() {
            (1_000_000_000.0 / f64::from(ts_period)).round() as u64
        } else {
            vk_d3d12x::DEFAULT_TIMESTAMP_FREQUENCY_HZ
        };

        let device_x = create_device_x(DeviceRuntimeConfig {
            abi_era: config.abi_era,
            scheduler: Some(sched_handle),
            fences: None,
            address_space: Some(Arc::clone(&address_space)),
            texture_registry: Some(Arc::clone(&texture_registry)),
            frame_pacer: Some(Arc::clone(&frame_pacer) as Arc<dyn vk_d3d12x::FramePacerBridge>),
            timestamp_frequency_hz,
            xmem_base: vk_memory::VA_XMEM_START,
            on_present: Some(Arc::new(move |event| {
                if let Some(bridge) = bridge_weak.upgrade()
                    && let Err(err) = bridge.compose_and_present(event)
                {
                    tracing::warn!(error = %err, "PresentBridge::compose_and_present failed");
                }
            })),
            on_event_signal: None,
            command_replay: Some(Arc::clone(&submitter) as Arc<dyn CommandReplayHook>),
            resource_hook: Some(Arc::clone(&submitter) as Arc<dyn ResourceCreationHook>),
            pipeline_hook: Some(Arc::clone(&pso_hook) as Arc<dyn PipelineCreationHook>),
            descriptor_hook: Some(Arc::clone(&descriptor_mgr) as Arc<dyn DescriptorHook>),
        });

        Ok(Self {
            present_worker: Some(present_worker),
            scheduler: Some(scheduler),
            submitter: Some(submitter),
            descriptor_mgr: Some(descriptor_mgr),
            sparse_bridge: Some(sparse_bridge),
            pso_hook: Some(pso_hook),
            detile_dispatcher: Some(detile_dispatcher),
            bcpack_helper,
            present_bridge: Some(present_bridge),
            headless_host,
            surface_host: Some(surface_host),
            frame_pacer: Some(frame_pacer),
            device_x: Some(device_x),
            submit_gate: Some(submit_gate),
            pipeline_library: Some(pipeline_library),
            online_provider: Some(online_provider),
            offline_provider,
            bindless_set: Some(bindless_set),
            pipeline_layout: Some(pipeline_layout),
            texture_registry: Some(texture_registry),
            address_space: Some(address_space),
            device: Some(device),
            instance: Some(instance),
            memory_strategy,
            arena_kind,
            default_wave_probe,
            next_bridge_pso_id: AtomicU64::new(1_000),
        })
    }

    /// Returns the owned [`VulkanInstance`].
    pub fn instance(&self) -> &Arc<VulkanInstance> {
        self.instance.as_ref().expect("host live")
    }

    /// Returns the owned [`VulkanDevice`].
    pub fn device(&self) -> &Arc<VulkanDevice> {
        self.device.as_ref().expect("host live")
    }

    /// Returns the capability-selected [`MemoryBackingKind`].
    #[inline]
    pub const fn memory_strategy(&self) -> MemoryBackingKind {
        self.memory_strategy
    }

    /// Returns the capability-selected [`ArenaAddressingKind`].
    #[inline]
    pub const fn arena_kind(&self) -> ArenaAddressingKind {
        self.arena_kind
    }

    /// Returns the unified [`AddressSpace`].
    pub fn address_space(&self) -> &Arc<AddressSpace> {
        self.address_space.as_ref().expect("host live")
    }

    /// Returns the shared [`TextureRegistry`].
    pub fn texture_registry(&self) -> &Arc<Mutex<TextureRegistry>> {
        self.texture_registry.as_ref().expect("host live")
    }

    /// Returns the unified [`UnifiedPipelineLayout`].
    pub fn pipeline_layout(&self) -> &Arc<UnifiedPipelineLayout> {
        self.pipeline_layout.as_ref().expect("host live")
    }

    /// Returns the off-scheduler [`PipelineLibrary`] (`PipelineCompilerPool` + cache).
    pub fn pipeline_library(&self) -> &Arc<PipelineLibrary> {
        self.pipeline_library.as_ref().expect("host live")
    }

    /// Returns the online Rust RDNA2 -> SPIR-V shader provider.
    pub fn online_shader_provider(&self) -> &Arc<OnlineRustSpirvProvider> {
        self.online_provider.as_ref().expect("host live")
    }

    /// Returns the optional offline SPIR-V provider, if configured.
    pub fn offline_shader_provider(&self) -> Option<&Arc<OfflineSpirvProvider>> {
        self.offline_provider.as_ref()
    }

    /// Returns the [`PipelineSubmitGate`] plugged into `vk-scheduler`.
    pub fn submit_gate(&self) -> &Arc<PipelineSubmitGate> {
        self.submit_gate.as_ref().expect("host live")
    }

    /// Returns a cloneable [`SchedulerHandle`].
    pub fn scheduler_handle(&self) -> SchedulerHandle {
        self.scheduler.as_ref().expect("host live").handle()
    }

    /// Returns the [`LiveVulkanSubmitter`].
    pub fn submitter(&self) -> &Arc<LiveVulkanSubmitter> {
        self.submitter.as_ref().expect("host live")
    }

    /// Returns the live unified-memory [`LiveSparseBridge`].
    pub fn sparse_bridge(&self) -> &Arc<LiveSparseBridge> {
        self.sparse_bridge.as_ref().expect("host live")
    }

    /// Returns the live sparse arena `heap_base` GPU device address (`0` if `ChunkTable`).
    #[inline]
    pub fn sparse_heap_base(&self) -> u64 {
        self.sparse_bridge().heap_base()
    }

    /// Returns a live telemetry snapshot of the sparse arena, uploads, descriptor filter, and
    /// GPU-to-CPU writeback queue.
    pub fn sparse_stats(&self) -> SparseBridgeStats {
        self.sparse_bridge().stats()
    }

    /// Returns the GPU Async-Compute / CPU fallback [`BridgeDetileDispatcher`].
    pub fn detile_dispatcher(&self) -> &Arc<BridgeDetileDispatcher> {
        self.detile_dispatcher.as_ref().expect("host live")
    }

    /// Returns the 3-slot [`ComposeRing`].
    pub fn compose_ring(&self) -> &Arc<ComposeRing> {
        &self.present_bridge.as_ref().expect("host live").compose_ring
    }

    /// Returns the [`PresentHandle`] controlling `PresentWorker`.
    pub fn present_handle(&self) -> &PresentHandle {
        &self
            .present_bridge
            .as_ref()
            .expect("host live")
            .present_handle
    }

    /// Returns the [`HeadlessSurfaceHost`] if constructed via [`Self::new_headless`].
    pub fn headless_host(&self) -> Option<&Arc<HeadlessSurfaceHost>> {
        self.headless_host.as_ref()
    }

    /// Returns the total number of `PresentX` calls composed through `PresentBridge`.
    pub fn composed_present_count(&self) -> u64 {
        self.present_bridge
            .as_ref()
            .map_or(0, |b| b.composed_presents.load(Ordering::Relaxed))
    }

    /// Uploads an Xbox package splash image (`RGBA8`) and immediately presents an initial splash
    /// frame while holding it across initial all-black title `PresentX` frames until the title
    /// produces its first non-black composed frame.
    pub fn install_package_splash(&self, image: &PackageSplashImage) -> Result<bool, BridgeError> {
        self.present_bridge
            .as_ref()
            .expect("host live")
            .install_package_splash(image)
    }

    /// Returns `true` while the startup package splash handoff is still active (awaiting the
    /// title's first non-black composed frame).
    pub fn is_package_splash_active(&self) -> bool {
        self.present_bridge
            .as_ref()
            .is_some_and(|b| b.is_package_splash_active())
    }

    /// Returns a reference to the live `DeviceX` COM pointer (`ID3D12DeviceX`).
    pub fn device_x(&self) -> &ComPtr<DeviceVtable, DeviceXInner> {
        self.device_x.as_ref().expect("host live")
    }

    /// Returns the raw `*mut DeviceXObject` pointer for direct `extern "win64"` COM vtable calls.
    pub fn device_x_raw(&self) -> *mut DeviceXObject {
        self.device_x().as_raw()
    }

    /// Installs this host's live `DeviceX` as the active runtime returned by guest
    /// `D3D12XboxCreateDevice` calls until the returned [`ActiveDeviceRuntimeGuard`] is dropped.
    pub fn activate_d3d12_device(&self) -> ActiveDeviceRuntimeGuard {
        install_active_runtime_device(self.device_x())
    }

    /// Returns the live Bindless Set 0 [`BridgeDescriptorManager`].
    pub fn descriptor_manager(&self) -> &Arc<BridgeDescriptorManager> {
        self.descriptor_mgr.as_ref().expect("host live")
    }

    /// Returns the live PSO/FSSM compilation hook [`BridgePipelineHook`].
    pub fn pipeline_hook(&self) -> &Arc<BridgePipelineHook> {
        self.pso_hook.as_ref().expect("host live")
    }

    /// Binds a `DeviceX`-created buffer [`ResourceXObject`] to a live host-visible Vulkan BDA
    /// buffer in [`LiveVulkanSubmitter`] (reusing the already-created buffer if wired via
    /// `ResourceCreationHook`), copying any initial guest host bytes.
    pub fn bind_d3d12_buffer(
        &self,
        res: &ResourceXObject,
    ) -> Result<ReplayBufferBinding, BridgeError> {
        let binding = match self.submitter().lookup_buffer_binding(res.inner.id) {
            Some(existing) => existing,
            None => self.submitter().create_host_bda_buffer(
                res.inner.id,
                res.inner.size_bytes,
                res.inner.gpu_va,
            )?,
        };
        if res.inner.live_mapped_ptr.is_none()
            && let Some(ref host_buf) = res.inner.backing
        {
            // SAFETY: `host_buf` is an owned live allocation of `host_buf.len()` bytes.
            let slice = unsafe {
                std::slice::from_raw_parts(host_buf.as_mut_ptr() as *const u8, host_buf.len())
            };
            let copy_len = slice.len().min(res.inner.size_bytes as usize);
            self.submitter()
                .write_buffer_bytes(res.inner.id, 0, &slice[..copy_len])?;
        }
        Ok(binding)
    }

    /// Binds a `DeviceX`-created 2D texture [`ResourceXObject`] to a live device-local Vulkan
    /// render-target + sampled image in [`LiveVulkanSubmitter`] (reusing the already-created image
    /// when wired via `ResourceCreationHook`).
    pub fn bind_d3d12_render_target(
        &self,
        res: &ResourceXObject,
    ) -> Result<ReplayImageBinding, BridgeError> {
        if let Some(existing) = self.submitter().lookup_image_binding(res.inner.id) {
            return Ok(existing);
        }
        let fmt_support = FormatSupport::from_caps(self.device().caps(), false);
        let fmt_info = dxgi_to_vk(res.inner.desc.format, fmt_support).map_err(|_| {
            BridgeError::InvalidArgument(format!(
                "unsupported DXGI render-target format {}",
                res.inner.desc.format
            ))
        })?;
        if fmt_info.vk_format == vk::Format::UNDEFINED
            || fmt_info.aspect != vk::ImageAspectFlags::COLOR
            || fmt_info.block_dim != 1
        {
            return Err(BridgeError::InvalidArgument(format!(
                "DXGI format {} ({:?}) is not an uncompressed color render-target format",
                res.inner.desc.format, fmt_info.vk_format
            )));
        }
        if res.inner.desc.width == 0 || res.inner.desc.height == 0 {
            return Err(BridgeError::InvalidArgument(format!(
                "render-target dimensions must be non-zero (got {}x{})",
                res.inner.desc.width, res.inner.desc.height
            )));
        }
        let width = u32::try_from(res.inner.desc.width).map_err(|_| {
            BridgeError::InvalidArgument(format!(
                "render-target width {} exceeds u32::MAX",
                res.inner.desc.width
            ))
        })?;
        let height = res.inner.desc.height;
        self.submitter().create_render_target_texture(
            res.inner.id,
            width,
            height,
            fmt_info.vk_format,
            res.inner.desc.format,
        )
    }

    /// Replays and submits the closed [`vk_cmd_ir::RecordedCommandList`] captured on a COM
    /// [`ListXObject`] through [`LiveVulkanSubmitter`] -> `vk-scheduler` (`vkQueueSubmit2`).
    pub fn execute_d3d12_list(
        &self,
        role: QueueRole,
        list: &ListXObject,
    ) -> Result<Vec<SubmitSegmentOutcome>, BridgeError> {
        let closed = list
            .inner
            .last_closed
            .lock()
            .as_ref()
            .map(|(arc, _)| Arc::clone(arc))
            .ok_or_else(|| {
                BridgeError::InvalidArgument("ListX has no closed RecordedCommandList".into())
            })?;
        self.submitter()
            .submit_recorded_list(role, closed, WaitSet::new(), &[])
    }

    /// Compiles raw RDNA2 compute machine code online via `vk-shader-compiler` +
    /// [`OnlineRustSpirvProvider`] -> [`PipelineLibrary`] (`PipelineCompilerPool`), registers
    /// the compiled `VkPipeline` in [`LiveVulkanSubmitter`], and returns `(PipelineId, Arc<CompiledPipeline>)`.
    pub fn compile_online_rdna2_compute(
        &self,
        shader_id: &str,
        rdna_bytes: Vec<u8>,
        priority: CompilePriority,
    ) -> Result<(PipelineId, Arc<CompiledPipeline>), BridgeError> {
        let target_caps = *self.online_shader_provider().target_caps();
        let spec_key = target_caps.default_specialization_key(
            ShaderStageKind::Compute.into(),
            self.default_wave_probe.program_wave,
        );
        let artifact = self.online_shader_provider().resolve(&ShaderRequest {
            shader_id: shader_id.to_owned(),
            raw_rdna_bytes: Some(rdna_bytes),
            spec_key,
        })?;
        let desc = ComputePsoDesc {
            shader: ShaderStageInput::new(
                artifact.spirv,
                artifact.spec_digest,
                artifact.manifest.writes_buffer,
            ),
            spec_params: None,
            side_effects: PsoSideEffects {
                writes_uav_or_bda: artifact.manifest.writes_buffer,
                ..PsoSideEffects::default()
            },
        };
        let pso = match self.pipeline_library().get_or_enqueue_compute(desc, priority) {
            LookupResult::Ready(p) => p,
            LookupResult::Pending(ticket) => ticket.wait()?,
            LookupResult::Failed(err) => return Err(BridgeError::Pipeline(err)),
        };
        let pso_id = PipelineId(self.next_bridge_pso_id.fetch_add(1, Ordering::Relaxed));
        self.submitter()
            .register_compiled_pipeline(pso_id, Arc::clone(&pso), false, false, false);
        Ok((pso_id, pso))
    }

    /// Flushes `PresentWorker` so any queued `ComposeRing` slot is blitted & captured.
    pub fn flush_present(&self) -> Result<PresentWorkerStats, BridgeError> {
        Ok(self.present_handle().flush()?)
    }

    /// Waits for all submitted GPU work across all 5 scheduler queues and `PresentBridge`
    /// compose slots to retire.
    pub fn wait_idle(&self, timeout: Duration) -> Result<bool, BridgeError> {
        let sched_idle = self.scheduler_handle().wait_idle(timeout)?;
        let compose_idle = self
            .present_bridge
            .as_ref()
            .expect("host live")
            .wait_compose_idle(timeout)?;
        let idle = sched_idle && compose_idle;
        if idle {
            let _ = self.submitter().reclaim_retired();
        }
        Ok(idle)
    }

    /// Returns the cumulative Khronos Validation Layer error count on this host's instance.
    #[inline]
    pub fn validation_error_count(&self) -> u64 {
        self.instance().validation_error_count()
    }

    /// Returns captured VVL error messages for diagnostics/assertions.
    pub fn validation_errors(&self) -> Vec<String> {
        self.instance().validation_errors()
    }
}

impl Drop for VulkanRuntimeHost {
    fn drop(&mut self) {
        // 1. Stop `PresentWorker` first (joins thread, drains present queue & compose ring).
        if let Some(worker) = self.present_worker.take() {
            worker.shutdown();
        }
        // 2. Drain & shutdown `QueueScheduler` (joins queue-owner threads, waits device idle,
        //    destroys `TimelinePool` and `ZeroPage`).
        if let Some(sched) = self.scheduler.take() {
            sched.shutdown();
        }
        // 3. Drop `DeviceX` (`DeviceState` fence watcher + hook `Arc`s) & `FramePacer` before
        //    tearing down Vulkan descriptor/submitter pools so teardown order is strictly acyclic.
        drop(self.device_x.take());
        drop(self.frame_pacer.take());
        // 4. Drain & drop `LiveVulkanSubmitter`, `BridgeDescriptorManager`, `BridgePipelineHook`,
        //    and `BridgeDetileDispatcher` strictly before `BindlessDescriptorSet` and `VulkanDevice`.
        if let Some(mgr) = self.descriptor_mgr.take() {
            mgr.destroy_resources();
            drop(mgr);
        }
        drop(self.pso_hook.take());
        if let Some(sub) = self.submitter.take() {
            sub.drain_and_destroy_pools();
            drop(sub);
        }
        // Destroy live `SparseArena` chunks, 32 MiB backing units, and staging/readback rings
        // strictly AFTER `QueueScheduler` and `LiveVulkanSubmitter` are idle/destroyed and BEFORE
        // `AddressSpace` and `VulkanDevice` drop!
        if let Some(sb) = self.sparse_bridge.take() {
            sb.destroy_resources();
            drop(sb);
        }
        drop(self.detile_dispatcher.take());
        drop(self.bcpack_helper.take());
        // 5. Drop `PresentBridge` (`ComposeCommandPool`, `PresentComposer`, `ComposeRing`) and surface.
        drop(self.present_bridge.take());
        drop(self.headless_host.take());
        drop(self.surface_host.take());
        // 6. Drop `PipelineSubmitGate`, `PipelineLibrary` (`PipelineCompilerPool` + caches),
        //    and shader providers.
        drop(self.submit_gate.take());
        if let Some(lib) = self.pipeline_library.take() {
            lib.shutdown();
            drop(lib);
        }
        drop(self.online_provider.take());
        drop(self.offline_provider.take());
        // 7. Drop bindless Set 0 descriptor set & unified `VkPipelineLayout`.
        drop(self.bindless_set.take());
        drop(self.pipeline_layout.take());
        // 8. Drop `TextureRegistry`.
        drop(self.texture_registry.take());
        // 9. Drop `AddressSpace`.
        drop(self.address_space.take());
        // 10. Final device wait_idle, drop `VulkanDevice`, then drop `VulkanInstance`.
        if let Some(dev) = self.device.take() {
            let _ = dev.wait_idle();
            drop(dev);
        }
        drop(self.instance.take());
    }
}

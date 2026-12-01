//! Configuration for [`crate::runtime_host::VulkanRuntimeHost`].

use std::path::PathBuf;

use vk_backend::{DeviceSelection, PipelineLayoutMode, SurfaceMode, ValidationMode};
use vk_d3d12x::ConsoleAbiEra;
use vk_memory::{ArenaAddressingKind, MemoryBackingKind};
use vk_pipelines::CompileGateConfig;
use vk_present::SurfaceExtent;

use crate::detile_bridge::DetileDispatchPolicy;

/// Default headless / bring-up physical frame capacity for `AddressSpace` (4,096 x 64 KiB = 256 MiB).
pub const DEFAULT_RUNTIME_MAX_FRAMES: usize = 4_096;
/// Default `SnapshotRing` size for `AddressSpace` (4 MiB).
pub const DEFAULT_RUNTIME_SNAPSHOT_RING_BYTES: usize = 4 * 1024 * 1024;

/// Configuration for [`crate::runtime_host::VulkanRuntimeHost`].
#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    /// Vulkan application name.
    pub app_name: String,
    /// Presentation surface mode (`Headless`, `Wayland` on Linux, `Win32` on Windows).
    pub surface_mode: SurfaceMode,
    /// Initial surface extent in physical pixels.
    pub surface_extent: SurfaceExtent,
    /// Validation layer activation policy.
    pub validation: ValidationMode,
    /// Enable Vulkan Synchronization Validation when validation is active.
    pub synchronization_validation: bool,
    /// Physical device selection rule (defaults to `LEONIDA_VK_DEVICE` or `Auto`).
    pub device_selection: DeviceSelection,
    /// Allow bring-up tier adapters (e.g. non-ReBAR or software bring-up).
    pub allow_bring_up_tier: bool,
    /// Optional explicit memory backing strategy override (`None` = capability-probed).
    pub forced_memory_strategy: Option<MemoryBackingKind>,
    /// Optional explicit sparse arena addressing strategy override (`None` = capability-probed).
    pub forced_arena_strategy: Option<ArenaAddressingKind>,
    /// Unified pipeline layout push-constant tier selection.
    pub pipeline_layout_mode: PipelineLayoutMode,
    /// Optional root directory for per-pipeline `.vkcache` files and `known_pipelines.journal`.
    pub cache_root_dir: Option<PathBuf>,
    /// Optional offline pre-translated SPIR-V directory (`index.json` + `.spv`).
    pub offline_spirv_dir: Option<PathBuf>,
    /// Enable `VK_EXT_graphics_pipeline_library` 4-part fast-linking when supported.
    pub enable_gpl_fast_link: bool,
    /// Enable headless offscreen readback capture in `PresentWorker`.
    pub enable_capture_readback: bool,
    /// Initial vsync preference (`FIFO` vs `MAILBOX`/`IMMEDIATE`).
    pub vsync: bool,
    /// Xbox D3D12-X console COM vtable era.
    pub abi_era: ConsoleAbiEra,
    /// Physical frame capacity for `AddressSpace` and L0 `FrameQueueUseTable`.
    pub max_frames: usize,
    /// Submission-point `SnapshotRing` capacity in bytes.
    pub snapshot_ring_bytes: usize,
    /// Adaptive compile gate configuration.
    pub compile_gate: CompileGateConfig,
    /// Optional pipeline compiler worker count override.
    pub compiler_workers: Option<usize>,
    /// Optional `LargeModuleGate` concurrent large-SPIR-V compile cap override.
    pub large_module_max_inflight: Option<usize>,
    /// Optional `LargeModuleGate` host-RAM budget override in bytes (`None` = 75% available RAM).
    pub large_module_ram_budget_bytes: Option<u64>,
    /// GPU Async-Compute vs CPU Xbox texture detile policy (`LEONIDA_VK_FORCE_CPU_DETILE`).
    pub detile_policy: DetileDispatchPolicy,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            app_name: "leonida-vk".to_owned(),
            surface_mode: SurfaceMode::Headless,
            surface_extent: SurfaceExtent::new(256, 256),
            validation: ValidationMode::Auto,
            synchronization_validation: true,
            device_selection: DeviceSelection::from_env(),
            allow_bring_up_tier: true,
            forced_memory_strategy: None,
            forced_arena_strategy: None,
            pipeline_layout_mode: PipelineLayoutMode::Auto,
            cache_root_dir: None,
            offline_spirv_dir: None,
            enable_gpl_fast_link: true,
            enable_capture_readback: true,
            vsync: false,
            abi_era: ConsoleAbiEra::Newer,
            max_frames: DEFAULT_RUNTIME_MAX_FRAMES,
            snapshot_ring_bytes: DEFAULT_RUNTIME_SNAPSHOT_RING_BYTES,
            compile_gate: CompileGateConfig::default(),
            compiler_workers: None,
            large_module_max_inflight: None,
            large_module_ram_budget_bytes: None,
            detile_policy: DetileDispatchPolicy::from_env(),
        }
    }
}

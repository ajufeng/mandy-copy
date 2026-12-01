//! `vk-hle-bridge`: End-to-end Vulkan runtime integration bridge wiring `vk-d3d12x`,
//! `vk-scheduler`, `vk-replay`, `vk-pipelines`, `vk-textures`, `vk-memory`, `vk-present`,
//! `vk-shader-compiler`, and `vk-os-pal`.
//!
//! Zero PCI vendor IDs or vendor names appear in `src/`, and Linux presentation is strictly
//! headless or Wayland-native.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod aot_warmer;
pub mod bcpack_bridge;
pub mod bindless_descriptors;
mod bindless_fallbacks;
mod bindless_views;
pub mod compile_gate_adapter;
mod cpu_tex_sync;
pub mod detile_bridge;
pub mod error;
mod present_bridge;
pub mod probe;
pub mod pso_bridge;
mod pso_helpers;
pub mod runtime_config;
pub mod runtime_host;
pub mod sparse_bridge;
mod splash_bridge;
pub mod submitter;
mod submitter_helpers;
mod submitter_hooks;
mod submitter_render_tex;
mod submitter_sparse;

pub use aot_warmer::{AotManifestEntry, AotPipelineManifest, AotPipelineWarmer, AotWarmConfig, WarmReport};
pub use bindless_descriptors::BridgeDescriptorManager;
pub use compile_gate_adapter::{PipelineSubmitGate, ResolvedPipeline, SubmitGateStats};
pub use detile_bridge::{
    BridgeDetileDispatcher, DetileDispatchPolicy, DetileMetricsSnapshot, DetileOutcome,
    DetilePath, DetileSelfTestSummary, DetileUploadOutcome, ENV_FORCE_CPU_DETILE,
    device_supports_gpu_detile, is_swizzle_gpu_eligible, run_detile_self_test,
};
pub use error::BridgeError;
pub use probe::{
    PlatformProbeReport, ProbeReport, QueuePlanReport, QueueSlotReport, SelfTestReport,
    VulkanProbeReport, probe_system, run_headless_self_test, synthetic_rdna2_store_lanes_kernel,
};
pub use pso_bridge::BridgePipelineHook;
pub use runtime_config::{
    DEFAULT_RUNTIME_MAX_FRAMES, DEFAULT_RUNTIME_SNAPSHOT_RING_BYTES, RuntimeConfig,
};
pub use runtime_host::VulkanRuntimeHost;
pub use sparse_bridge::readback::{WriteBackRange, WriteBackSource, WriteBackStats};
pub use sparse_bridge::{LiveSparseBridge, SparseBridgeStats};
pub use submitter::{
    LiveVulkanSubmitter, OwnedRenderTexture, PresentSourceInfo, SubmitSegmentOutcome,
};
pub use vk_d3d12x::{ActiveDeviceRuntimeGuard, DeviceState, XMemAllocationHooksTable};
pub use vk_memory::TitleWritePolicy;

//! `vk-pipelines`: Off-scheduler Vulkan pipeline compiler pool, calibrated per-kind
//! [`AdaptiveCompileGate`], host-RAM-bounded [`LargeModuleGate`], crash-safe per-pipeline
//! disk cache + `VkPipelineCreationFeedback` telemetry, versioned [`ShaderProvider`]s,
//! `OMSetSampleMaskX` masked twins, and `VK_EXT_graphics_pipeline_library` (GPL) + monolithic
//! PSO builders.
//!
//! Zero PCI vendor IDs or vendor names appear in this crate: every behavior is driven strictly
//! by probed [`vk_backend::DeviceCapabilities`] and runtime measurement.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod blob_a_state;
pub mod cache;
pub mod clock;
pub mod compile_gate;
pub mod d3d12_state;
pub mod error;
pub mod gpl;
mod gpl_digest;
pub mod handles;
pub mod large_gate;
pub mod library;
pub mod manifest;
pub mod pool;
pub mod provider;
pub mod pso;
pub mod pso_build;
pub mod sample_mask;
mod sample_mask_struct;

pub use cache::{
    CacheTelemetrySnapshot, JOURNAL_SCHEMA_VERSION, JournalEntry, OwnedPipelineCache,
    PipelineCacheKey, PipelineCacheStore, PipelineCacheTelemetry, PipelineCreationFeedbackInfo,
};
pub use compile_gate::{
    AdaptiveCompileGate, Clock, CompileCreateInfo, CompileGateConfig, CompileGateMode,
    CompileGateStats, CompileGuard, DEFAULT_HELD_RETURN_MS, DEFAULT_MAX_CREATE_WAIT_MS,
    DEFAULT_MAX_HOLDING_CREATE_MS, DEFAULT_PROBE_HELD_MS, DEFAULT_PROBE_QUICK_MS,
    DEFAULT_PROBE_SPAN_MS, DEFAULT_QUICK_PROBES_REQUIRED, DEFAULT_WINDOW_BUDGET_MS,
    DEFAULT_WINDOW_MS, FakeClock, GateVerdict, InDriverSnapshot, MonotonicClock,
    PIPELINE_KIND_COUNT, PipelineKind, SubmitGuard,
};
pub use d3d12_state::{
    BlendStateSpec, DepthStencilOverride, DerivedPsoOverride, GraphicsFixedState,
    RawD3d12InputElement, build_d3d12_blend_attachment, build_d3d12_rasterizer_state,
    build_d3d12_rendering_formats, build_d3d12_stencil_face, build_d3d12_vertex_input,
    map_d3d12_blend_factor, map_d3d12_blend_op, map_d3d12_compare_op, map_d3d12_cull_mode,
    map_d3d12_dsv_format, map_d3d12_fill_mode, map_d3d12_logic_op, map_d3d12_sample_count,
    map_d3d12_stencil_op, map_d3d12_topology_type,
};
pub use error::PipelineError;
pub use gpl::{
    GplCacheStats, GplLibraryCache, GplPartKind, OwnedPipelineLibrary,
    build_fragment_output_library, build_fragment_shader_library, build_pre_rasterization_library,
    build_vertex_input_library, link_gpl_libraries,
};
pub use library::{PipelineLibrary, PipelineLibraryConfig, PipelineLibraryStats};
pub use pool::{
    ACTIVE_PRESENT_WINDOW_MS, BYTES_PER_SPIRV_BYTE, CompilePriority, CompileTicket,
    CompilerPoolConfig, DEFAULT_FALLBACK_RAM_BUDGET_BYTES, DEFAULT_LARGE_MODULE_THRESHOLD_BYTES,
    LargeModuleDemandGuard, LargeModuleGate, LargeModuleGateConfig, LargeModuleStats,
    LargeModuleTicket, LookupResult, PipelineCompilerPool, PipelineKey, PoolStats,
    WORKER_STACK_SIZE_BYTES, default_worker_count, estimate_compile_ram_bytes,
    lower_current_thread_priority_for_prewarm, query_available_host_memory_bytes,
};
pub use provider::{
    CURRENT_MANIFEST_VERSION, DigestGatePolicy, ManifestCompatibility, OfflineShaderIndex,
    OfflineSpirvProvider, OnlineRustSpirvProvider, ShaderArtifact, ShaderArtifactManifest,
    ShaderOrigin, ShaderProvider, ShaderRequest, ShaderStageKind, ValidatedDigestTable, WaveMode,
    hash_spirv_words, target_caps_from_device,
};
pub use pso::{
    BlobAPsoState, ColorBlendAttachment, CompiledPipeline, ComputePsoDesc, DepthStencilState,
    GraphicsPsoDesc, OwnedShaderModule, PipelineBuildMode, PrimitiveTopologyKind, PsoSideEffects,
    RasterizerState, RenderingFormats, ShaderStageInput, StencilOpState, VertexInputDesc,
    build_compute_pipeline, build_monolithic_graphics_pipeline, color_write_mask_from_nibble,
    compute_mrt_int_masks, decode_blob_b_to_vk, dxgi_format_component_type, dxgi_format_to_vk,
    dynamic_states_for_caps, is_integer_vk_format, is_sint_vk_format, is_uint_vk_format,
    validate_graphics_pso_desc,
};
pub use sample_mask::{
    FULL_QUAD_PIXEL_MASK, SampleMaskSource, SampleMaskTwinCache, patch_fragment_sample_mask,
    quad_pixels,
};
pub use vk_spv_ir::SpecKeyDigest;

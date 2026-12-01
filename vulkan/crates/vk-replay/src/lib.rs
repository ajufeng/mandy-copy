//! `vk-replay`: Command-IR replay into Vulkan 1.3/1.4 command buffers plus all 7 Xbox Series
//! GPU subsystems:
//! 1. [`xdxr`][] / [`xdxr_traverse`][]: XDXR BVH4 raytracing layout, compute builder, and CPU ray
//!    traversal validator.
//! 2. [`indirect`][]: `ExecuteIndirect` (`Draw`, `DrawIndexed`, `Dispatch`, `DispatchMesh`, `*Count`)
//!    with GPU argument clamping (`indirect_clamp.comp`) strictly outside dynamic rendering.
//! 3. [`topology`][]: Xbox `QUADLIST` (topology 19) compute index expander + `RECTLIST` (topology
//!    17 / PSO 19) Geometry Shader SPIR-V 1.5 synthesizer and compute fallback.
//! 4. [`predication`][]: 64-bit `SetPredication` compute reduction (`predicate_reduce.comp`) into
//!    `VK_EXT_conditional_rendering` + predicated compute buffer copier.
//! 5. [`clears_queries`][]: RTV/DSV/UAV clears (respecting predication) and live Xbox queries
//!    (`Occlusion`, `BinaryOcclusion`, `PipelineStatistics` 88-byte D3D12 struct via
//!    `statistics_sum.comp`, and `Timestamp`).
//! 6. [`copies`][]: Overlap-safe `CopyMemory`, `CopyBufferRegion`, `CopyTextureRegion` with Round 9
//!    `LEONIDA_COPY_CLIP` (`VUID-VkImageCopy-srcImage-01727`), `ResolveSubresource`, and
//!    `DiscardResource`.
//! 7. [`sync`][] & [`breadcrumbs`][]: Legacy & Enhanced `sync2` barriers, Round 9 Console
//!    `GlobalPipelineSync` (slots `131`/`132`), in-stream `WriteValue32/64`, and legal diagnostic
//!    breadcrumbs (`VK_AMD_buffer_marker` / `VK_NV_device_diagnostic_checkpoints` + lock-free CPU
//!    ring fallback — never `vkCmdFillBuffer` inside dynamic rendering!).
//!
//! Zero PCI vendor IDs or vendor names appear in `src/`: every optional path is strictly driven
//! by probed Vulkan capabilities and enabled device extension flags.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod breadcrumbs;
pub mod clears_queries;
pub mod copies;
pub mod error;
pub mod gpu_alloc;
pub mod indirect;
pub mod predication;
pub mod recorder;
pub mod rendering;
pub mod resources;
pub mod resources_views;
pub mod scratch;
pub mod scratch_pool;
pub mod shaders;
pub mod state;
pub mod suballoc;
pub mod sync;
pub mod topology;
pub mod xdxr;
pub mod xdxr_traverse;

pub use breadcrumbs::{
    BREADCRUMB_RING_CAPACITY, BreadcrumbEntry, BreadcrumbKind, BreadcrumbRing, BreadcrumbTracker,
    GpuBreadcrumbBackend, QueueMarkerPair,
};
pub use clears_queries::{
    ClearQueryEngine, OwnedQueryPool, PIPELINE_STATISTICS_COUNTER_COUNT,
    PIPELINE_STATISTICS_STRUCT_BYTES,
};
pub use copies::{
    ENV_COPY_CLIP, build_image_copy_region, copy_clip_enabled, record_copy_buffer,
    record_copy_resource, record_copy_texture_region, record_discard_resource,
    record_resolve_subresource,
};
pub use error::ReplayError;
pub use gpu_alloc::{
    DEFAULT_SCRATCH_CHUNK_BYTES, DEFAULT_SUBALLOC_BLOCK_BYTES, DEFAULT_TAIL_UBO_SLOTS,
    DeviceScratchPool, InternalComputePipeline, OwnedBdaBuffer, ScratchBatch, ScratchSlice,
    SubAllocStats, SubAllocation, TailUboData, TailUboRing, VulkanSubAllocator, align_up,
    checked_align_up,
};
pub use indirect::{
    ENV_INDIRECT_CLAMP, INDIRECT_LIST_BUDGET, INDIRECT_MAX_GROUPS, INDIRECT_MAX_VERTEX_INSTANCES,
    INDIRECT_MAX_VERTICES, INDIRECT_UNFILLED_DRAW, IndirectClampEngine, PreparedIndirect,
    indirect_clamp_enabled, indirect_record_bytes,
};
pub use predication::{ActivePredication, PredicateEngine};
pub use recorder::{ReplayContext, ReplayPipelines, ReplayRecorder, ReplayStats, ReplayedSegment};
pub use rendering::{DeferredAttachmentClear, RenderingScope, RenderingScopeStats};
pub use resources::{
    AttachmentViewKey, ImageLayoutOverlay, ImageLayoutTracker, LayoutAccess, ReplayBufferBinding,
    ReplayImageBinding, ReplayImageView, ReplayPipelineEntry, ReplayQueryPool, ReplayResourceTable,
};
pub use resources_views::{
    AttachmentViewProvider, AttachmentViewRequest, DeviceAttachmentViewCache,
    compute_attachment_subrange, resolve_attachment_vk_format,
};
pub use scratch::EmitScratch;
pub use shaders::{
    BINARY_OCCLUSION_SPIRV, INDIRECT_CLAMP_SPIRV, PREDICATED_COPY_SPIRV, PREDICATE_REDUCE_SPIRV,
    QUAD_INDEX_EXPAND_SPIRV, RECT_LIST_EXPAND_SPIRV, STATISTICS_SUM_SPIRV, UAV_CLEAR_SPIRV,
    WRITE_VALUE_BDA_SPIRV, XDXR_BUILD_SPIRV, all_embedded_spirv,
};
pub use state::{
    ReplayStateCache, SamplePositionsState, StateCacheStats, USER_ROOT_DWORDS,
    map_primitive_topology, sanitize_depth, to_vk_viewport, to_vk_viewport_with_depth_range,
};
pub use sync::{
    RecordedWriteValue, WriteValueEngine, emit_global_pipeline_sync, emit_resource_barriers,
};
pub use topology::{
    ExpandedQuadIndices, ExpandedRectVertices, PSO_TOPOLOGY_TYPE_RECT_LIST, QuadIndexExpander,
    RectListComputeExpander, TOPOLOGY_QUAD_LIST, TOPOLOGY_RECT_LIST,
    synthesize_rect_list_geometry_spirv, synthesize_rect_list_geometry_spirv_with_bary,
};
pub use xdxr::{
    XDXR_AS_ALIGNMENT, XDXR_BOX16_BYTES, XDXR_BOX32_BYTES, XDXR_HEADER_BYTES,
    XDXR_MAX_BLAS_ADDRESS, XDXR_UNIT_BYTES, XdxrBlasTable, XdxrBuilder, XdxrLayout, XdxrTriangles,
};
pub use xdxr_traverse::{
    XdxrHit, XdxrRay, XdxrTraversalMemory, decode_f16_clamped, trace_blas, trace_tlas,
};

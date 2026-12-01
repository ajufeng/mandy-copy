//! `vk-backend`: Vulkan 1.3/1.4 device, capability probing, edge-only `DriverQuirks`,
//! shared sparse `ZeroPage`, Bindless Set 0 (`0..=29`), and unified `VkPipelineLayout`.
//!
//! Platform-clean across Linux (Wayland-only or headless; zero X11/XCB/XWayland) and
//! Windows (Win32 or headless), with zero vendor-ID checks outside `quirks.rs` / capability
//! probing.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod bindless;
pub mod caps;
pub mod descriptor_filter;
pub mod device;
pub mod error;
pub mod instance;
pub mod quirks;
pub mod zero_page;

pub use bindless::{
    BINDING_DESCRIPTOR_TABLE, BINDING_SAMPLED_1D, BINDING_SAMPLED_2D, BINDING_SAMPLED_2D_ARRAY,
    BINDING_SAMPLED_3D, BINDING_SAMPLER, BINDING_STORAGE_2D_R32UI, BINDING_STORAGE_2D_R64UI,
    BINDING_STORAGE_3D_R32UI, BindlessAllocator, BindlessConfig, BindlessDescriptorSet,
    ComponentClass, ENV_PC_TAIL_UBO, EffectiveMinLod, FIRST_1D_ARRAY_STORAGE_BINDING,
    FIRST_MS_BINDING, FIRST_TYPED_STORAGE_BINDING, FULL_PC_USER_PIXEL_MASK_OFFSET,
    ImageDimension, MS_BINDING_COUNT, PUSH_CONSTANT_BYTES_FULL, PUSH_CONSTANT_BYTES_TAIL_UBO,
    PipelineLayoutMode, PipelineLayoutTier, SET0_BINDINGS, SET0_BINDING_COUNT, Set0BindingSpec,
    SlotHandle, TAIL_UBO_BYTES, TAIL_UBO_USER_PIXEL_MASK_OFFSET, UnifiedPipelineLayout, ViewKey,
    compute_effective_min_lod, create_image_view_with_min_lod, default_binding_counts,
    is_ms_binding, r32ui_binding, r64ui_binding, sampled_binding, select_pipeline_layout_tier,
    storage_binding,
};
pub use caps::{
    DEFAULT_SPARSE_HEADROOM_BYTES, DEFAULT_TARGET_APERTURE_BYTES, DescriptorLimits,
    DeviceCapabilities, DeviceIdentity, DeviceTier, KHR_MAINTENANCE7_NAME, KHR_MAINTENANCE8_NAME,
    KHR_MAINTENANCE10_NAME, KHR_PIPELINE_BINARY_NAME, KHR_SHADER_FMA_NAME,
    KHR_SURFACE_MAINTENANCE1_NAME, KHR_SWAPCHAIN_MAINTENANCE1_NAME, PNextChainPlan,
    REBAR_MIN_HEAP_BYTES, VulkanMemoryFacts, summarize_memory_heaps,
};
pub use descriptor_filter::{
    DESCRIPTOR_FILTER_GUARD_TAIL_BYTES, DESCRIPTOR_SLOT_BYTES, DescriptorFilterEngine,
    DescriptorFilterStats, FILTERED_HEAP_WINDOW_END, FILTERED_HEAP_WINDOW_START,
    FilteredDescriptorPatch, FilteredHeapSpan, TSHARP_INDEX_TAG_NIBBLE, is_candidate_gfx10_tsharp,
};
pub use device::{
    CalibratedTimestampSample, CalibratedTimestampsDevice, DeviceConfig, DeviceExtensions,
    DeviceFaultReport, DeviceQueues, DeviceSelection, ENV_DEVICE_FAULT, ENV_VK_DEVICE,
    MemoryBudgetSnapshot, QueueHandle, QueuePlan, QueueRole, QueueSlotPlan, VulkanDevice,
    compute_cache_identity_hash, select_calibrated_host_time_domain,
    select_device_swapchain_maintenance1,
};
pub use error::BackendError;
pub use instance::{
    ENV_VK_VALIDATION, InstanceConfig, SurfaceMaintenance1Variant, SurfaceMode,
    VALIDATION_LAYER_NAME, ValidationMode, VulkanInstance, select_surface_maintenance1,
};
pub use quirks::{
    DriverQuirks, ENV_REQUIRE_DESCRIPTOR_POOL_HOST_RESET, ENV_SPARSE_UNBIND_ZERO_PAGE,
    QuirkOverride, QuirkOverrides,
};
pub use zero_page::{
    SparseRange, SparseUnbindMode, ZERO_PAGE_BYTES, ZeroPage, build_sparse_bind,
    build_sparse_unbind_binds, unbind_mode_from,
};

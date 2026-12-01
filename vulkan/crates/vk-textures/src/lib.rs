//! `vk-textures`: Title texture watch, console XG surface layout & addressing,
//! Round 9 partial-mip streaming & `dword 6` refill, exact absolute `minLod` & bindless
//! views (`R32_UINT` / `R64_UINT` Binding 29), per-subresource `D16`/`R16` shadow aliasing,
//! `VK_KHR_maintenance7` read-only DSV policy, and linear/tiled GPU upload engine.
//!
//! Strictly capability-driven via `vk_backend::DeviceCapabilities` (zero vendor IDs or
//! vendor names anywhere in `src/`).

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod bcpack_gpu;
pub mod bcpack_gpu_spv;
mod bcpack_stream;
mod bcpack_tables;
pub mod error;
pub mod format;
pub mod gpu_detile;
mod gpu_detile_helper;
pub mod gpu_detile_spv;
pub mod layout;
pub mod registry;
pub mod shadow;
pub mod streaming;
pub mod upload;
pub mod views;

pub use bcpack_gpu::{
    BCPACK_TABLES_SIZE, BcPackFormat, DEFAULT_MIN_GPU_BCPACK_BLOCKS, GpuBcpackHelper,
    GpuBcpackMetrics, GpuBcpackOutcome, GpuBcpackPipeline, GpuBcpackPushConstants,
    MAX_GPU_BCPACK_BLOCKS, device_supports_gpu_bcpack,
};
pub use bcpack_gpu_spv::{
    GPU_BCPACK_PUSH_CONSTANT_BYTES, GPU_BCPACK_SPIRV, GPU_BCPACK_WORKGROUP_SIZE_X,
};
pub use error::TextureError;
pub use format::{
    DecodedTsharp, DxgiFormatInfo, FormatSupport, Gfx10ImageType, TSHARP_INDEX_DWORD,
    TSHARP_INDEX_LIMIT, TSHARP_INDEX_TAG, dxgi_to_vk, format_channels, gfx10_to_vk_format,
    gfx10_view_format_for_image, has_tsharp_index, is_r64ui_atomic_format, is_zombie_tsharp,
    minimal_mutable_format_list, mutable_image_create_flags, tsharp_index_of, tsharp_index_word,
    tsharp_key, tsharp_kind_of, vk_format_element, vk_to_gfx10_format,
};
pub use gpu_detile::{
    BdaStagingBuffer, GpuDetileBarrier, GpuDetileDispatch, GpuDetileHelper, GpuDetileParams,
    GpuDetilePipeline, GpuDetilePushConstants, GpuDetileSubresource, upload_tiled_subresource_gpu,
    upload_tiled_subresource_gpu_from_bda,
};
pub use gpu_detile_spv::{
    GPU_DETILE_PUSH_CONSTANT_BYTES, GPU_DETILE_SPIRV, GPU_DETILE_WORKGROUP_SIZE_X,
};
pub use layout::{MipLayout, MipTailPlacement, SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};
pub use registry::{
    GpuWriteMipOutcome, ResolvedTexture, SlotChange, TextureEntry, TextureOwnership,
    TextureRegistration, TextureRegistry, compute_lowest_resident_mip, full_mip_mask,
};
pub use shadow::{
    D16R16BitPreservingCopy, D16R16ShadowTracker, ReadOnlyDsvPolicy, ShadowCoherence,
    ShadowSyncDirection, ShadowSyncPlan, ShadowTransferKind, SubresourceKey,
    record_d16_r16_bit_preserving_sync, select_read_only_dsv_policy,
    select_read_only_dsv_policy_from_flag,
};
pub use streaming::{
    StreamManager, TsharpBindDecision, TsharpDword6Patch, TsharpSlotRequest, WaitingTsharpSlot,
};
pub use upload::{
    GpuTexture, GpuTextureCreateInfo, MAX_HOST_IMAGE_COPY_BYTES, StagingBuffer, UploadPath,
    readback_mip, required_linear_subresource_bytes, sync_d16_r16_subresource, upload_linear_mip,
    upload_tiled_mip,
};
pub use views::{
    MinLodStrategy, OwnedImageView, SampledViewDesc, bind_sampled_view, bind_storage_view,
    create_sampled_view, create_storage_r32ui_view, create_storage_r64ui_view,
    plan_min_lod_strategy, plan_sampled_view_min_lod,
};

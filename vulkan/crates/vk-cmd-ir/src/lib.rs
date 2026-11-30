//! Zero-allocation steady-state typed Xbox D3D12-X command IR (`vk-cmd-ir`).
//!
//! `vk-cmd-ir` sits between the 1-layer Xbox D3D12-X COM frontend (`vk-d3d12x`) and the
//! single-owner Vulkan queue scheduler (`vk-scheduler`) / replay encoder (`vk-replay`).
//! It contains zero COM, Win32, or Vulkan driver handle dependencies.
//!
//! # Module Layout
//! - [`arena`]: Page-slab bump allocator ([`CommandArena`]) and generation-checked typed
//!   payload handles ([`SliceRef<T>`], [`ArenaRef<T>`], [`ArenaSlice`]).
//! - [`types`]: Strongly typed Xbox D3D12-X handles, views, barriers, and descriptors.
//! - [`cmd`]: Compact [`Command`] enum (`size_of::<Command>() <= 64`) and [`quad_pixels`] helper.
//! - [`copy_clip`]: Pure `LEONIDA_COPY_CLIP` destination-mip clipping for `CopyTextureRegion`.
//! - [`state`]: Live [`TrackedState`] and zero-alloc arena-backed [`StateSnapshot`].
//! - [`segment`]: Mid-list `WaitValue` [`Segment`] splitter preserving active dynamic state,
//!   PSO-vs-sample-mask ordering, and open queries.
//! - [`bundle`]: D3D12-X bundle recording (`record_bundle`) and payload remapping.
//! - [`stream`]: Immutable `Arc<RecordedCommandList>` snapshots, reusable [`CommandAllocator`],
//!   and [`CommandRecorder`].

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]

pub mod allocator;
pub mod arena;
pub mod bundle;
pub mod cmd;
pub mod copy_clip;
pub mod recorded;
pub mod segment;
pub mod state;
pub mod stream;
pub mod types;

pub use allocator::{AllocatorStats, CommandAllocator};
pub use arena::{
    ArenaRef, ArenaSlice, ArenaStats, CommandArena, DEFAULT_SLAB_BYTES, MAX_SLAB_ALIGN,
    MAX_SLAB_BYTES, SliceRef,
};
pub use bundle::record_bundle;
pub use cmd::{Command, FULL_QUAD_SAMPLE_MASK, quad_pixels};
pub use copy_clip::{
    CopyClipResult, TextureShape, clip_texture_copy_to_dest, dxgi_format_element,
};
pub use segment::{Segment, WaitValueGate};
pub use state::{
    ActiveQuery, BoundVertexBuffer, MAX_RENDER_TARGETS, MAX_ROOT_DWORDS, MAX_SCISSORS,
    MAX_VERTEX_BUFFERS, MAX_VIEWPORTS, RestoreOp, StateSnapshot, TrackedState,
};
pub use stream::{CommandListSnapshot, CommandRecorder, IrError, RecordedCommandList};
pub use types::{
    BarrierAccess, BarrierLayout, BarrierSync, BuildRaytracingAsDesc, ClearDepthStencilDesc,
    ClearDepthStencilFlags, ClearRenderTargetDesc, ClearUavFloatDesc, ClearUavUintDesc,
    CommandListType, CommandSignatureId, CompareOp, CopyTextureRegionDesc, DebugMarkerKind,
    DepthStencilView, DepthStencilViewFlags, DescriptorHeapBinding, DescriptorHeapId,
    DescriptorHeapKind, DescriptorHeapsBinding, DiscardRegion, DiscardRegionInput,
    DiscardResourceDesc, ExecuteIndirectDesc, GpuVa, IndexBufferView,
    IndexFormat, IndirectCommandKind, IndirectRootArg, IndirectRootArgKind, PipelineBindPoint,
    PipelineId, PipelineSyncFlags, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind,
    RaytracingAsKind, RaytracingGeometryInput, RenderTargetBinding, RenderTargetView,
    ResolveQueryDesc, ResolveSubresourceDesc, ResourceBarrier, ResourceId, ResourceStates,
    RootSignatureId, ScissorRect, TextureBox,
    TextureCopyLocation, TextureSubresourceFootprint, ValueSize, VertexBufferView, Viewport,
    WriteValueFlags, XdxrBoxFormat,
};

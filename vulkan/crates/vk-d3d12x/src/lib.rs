//! Direct 1-layer Xbox D3D12-X COM ABI (`extern "win64"`) for both Windows and Native Linux x86-64.
//!
//! Provides:
//! - `#[repr(C)]` [`ComObject`] & [`ComPtr`] infrastructure with `extern "win64"` `IUnknown` /
//!   `ID3D12Object` vtables ([`com`], [`types`], [`xbox_types`], [`ffi`]).
//! - Dual-era Xbox console vtable layouts ([`ConsoleAbiEra::Newer`] and [`ConsoleAbiEra::Older`]
//!   with `-2` shift on `QueueX` slots 14+ and `ListX` slots 59+) ([`abi`]).
//! - `DeviceX` (`ID3D12DeviceX`) + `D3D12XboxCreateDevice` (`extern "win64"`) ([`device`], [`state`]).
//! - `HeapX` (scalar `RAX` handle returns at slots 9–10), `HeapMemX` (`ID3D12Heap`), `ResourceX`,
//!   `AllocatorX`, `PsoX`, `CmdSigX`, `QueryHeapX`, and `RootSigX` ([`objects`]).
//! - `FenceX` wired directly to `vk_scheduler::FenceRegistry` with Console Fence Slot 12
//!   addressable `*const AtomicU64`, CPU signal rewind, GPU completion wakeups, and `u64::MAX`
//!   device-lost poison ([`fence`]).
//! - `QueueX` with pre-lock `SubmitCredits`, `SubmissionSnapshot`, and non-blocking `vk-scheduler`
//!   enqueue ([`queue`]).
//! - `ListX` with exact console inline header (`+0x18..+0x544`, `write_ptr == buffer_end` sentinel,
//!   1024 B tail guard) and full v5.1 §3.2 vtable recording directly into
//!   `vk-cmd-ir::CommandRecorder` ([`list`]).
//! - Standalone `XboxBvhBuilder.dll` `extern "win64"` exports ([`bvh_builder`]).

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod abi;
pub mod bvh_builder;
pub mod com;
pub mod device;
pub mod dxgi;
pub mod fence;
pub mod ffi;
pub mod hooks;
pub mod list;
pub mod objects;
pub mod queue;
pub mod root_sig_layout;
pub mod state;
pub mod trace;
pub mod types;
pub mod xbox_types;

pub use abi::{
    ConsoleAbiEra, VtableBuilder, allocator_slots, blob_slots, device_slots, fence_slots,
    heap_mem_slots, heap_slots, list_slots, pso_slots, queue_slots, resource_slots,
    state_object_props_slots, state_object_slots, vtable_fn,
};
pub use bvh_builder::{
    BuildRaytracingAccelerationStructure, BuildRaytracingAccelerationStructureBatched2X,
    D3d12BuildRaytracingAsDesc, D3d12BuildRaytracingAsInputs, D3d12RaytracingAsPostbuildInfoDesc,
    D3d12RaytracingAsPrebuildInfo, D3d12RaytracingGeometryDesc,
    D3d12RaytracingGeometryTrianglesDesc, D3d12XboxBuildRaytracingAsBatchedDesc2,
    D3d12XboxXdxrStreamDesc, GetRaytracingAccelerationStructurePrebuildInfo, XDXR_AS_ALIGNMENT,
    XDXR_AS_TYPE_BOTTOM_LEVEL, XDXR_AS_TYPE_TOP_LEVEL, XDXR_BUILD_FLAG_MINIMIZE_MEMORY,
    XDXR_POSTBUILD_OFFLINE_STATISTICS, XboxBvhBuilder_BuildRaytracingAccelerationStructure,
    XboxBvhBuilder_BuildRaytracingAccelerationStructureBatched2X,
    XboxBvhBuilder_GetRaytracingAccelerationStructurePrebuildInfo, compute_xdxr_prebuild_info,
};
pub use com::{
    ComClass, ComObject, ComPtr, RawVtable, VtableSlot, com_add_ref, com_query_interface,
    com_release, hand_out_com, matches_iid, release_raw, unimplemented_slot,
};
pub use device::console_slots::D3d12ResourceAllocationInfo1;
pub use device::descriptors::decode_console_sampler_desc;
pub use device::descriptor_heap::XMEM_DESCRIPTOR_HEAP_ATTRIBUTES;
pub use device::pso_state::{
    D3d12BlendDesc, D3d12CachedPipelineState, D3d12DepthStencilDesc, D3d12DepthStencilDesc1,
    D3d12DepthStencilDesc2, D3d12DepthStencilOpDesc, D3d12DepthStencilOpDesc1,
    D3d12GraphicsPipelineStateDesc, D3d12InputElementDesc, D3d12InputLayoutDesc,
    D3d12RasterizerDesc, D3d12RasterizerDesc1, D3d12RasterizerDesc2, D3d12RenderTargetBlendDesc,
    D3d12RtFormatArray, D3d12StreamOutputDesc, pc_stream_type,
};
pub use device::resources::XMEM_COMMITTED_RESOURCE_ATTRIBUTES;
pub use device::{
    ActiveDeviceRuntimeGuard, D3D12XboxCreateDevice, DEVICE_VTABLE, DEVICE_VTABLE_NEWER,
    DEVICE_VTABLE_OLDER, DeviceVtable, DeviceXInner, DeviceXObject, create_device_x,
    device_vtable_for_era, install_active_runtime_device, install_active_runtime_state,
};
pub use hooks::{
    CommandReplayHook, DescriptorHook, DescriptorUpdate, GuestComputePsoRequest,
    GuestGraphicsPsoRequest, LiveResourceResult, PipelineCreationHook, ResourceCreationHook,
};
pub use fence::{FENCE_VTABLE, FenceVtable, FenceWaitHub, FenceXInner, FenceXObject};
pub use list::{
    ConsoleListInlineHeader, DISPATCH_X_FLAG_THREAD_DIMENSIONS, LIST_VTABLE_NEWER,
    LIST_VTABLE_OLDER, ListVtable, ListXInner, ListXObject, ROOT_PARAM_STRIDE_DWORDS,
    list_vtable_for_era,
};
pub use objects::{
    ALLOCATOR_VTABLE, AllocatorVtable, AllocatorXInner, AllocatorXObject, BLOB_VTABLE, BlobVtable,
    CMD_SIG_VTABLE, CmdSigVtable, CmdSigXInner, CmdSigXObject, D3dBlobXInner, D3dBlobXObject,
    DEFAULT_UPLOAD_SLAB_BYTES, HEAP_MEM_VTABLE, HEAP_VTABLE, HeapMemVtable, HeapMemXInner,
    HeapMemXObject, HeapVtable, HeapXInner, HeapXObject, OwnedAlignedBuffer, PSO_VTABLE, PsoVtable,
    PsoXInner, PsoXObject, QUERY_HEAP_VTABLE, QueryHeapVtable, QueryHeapXInner, QueryHeapXObject,
    RESOURCE_VTABLE, ROOT_SIG_VTABLE, ResourceVtable, ResourceXInner, ResourceXObject,
    RootSigVtable, RootSigXInner, RootSigXObject, STATE_OBJECT_PROPS_VTABLE, STATE_OBJECT_VTABLE,
    StateObjectPropertiesXInner, StateObjectPropertiesXObject, StateObjectPropsVtable,
    StateObjectShared, StateObjectVtable, StateObjectXInner, StateObjectXObject, UploadSlabPool,
    create_d3d_blob, descriptor_increment_size,
};
pub use queue::{
    QUEUE_VTABLE_NEWER, QUEUE_VTABLE_OLDER, QueueVtable, QueueXInner, QueueXObject,
    queue_vtable_for_era,
};
pub use state::{
    DEFAULT_TIMESTAMP_FREQUENCY_HZ, DeviceRuntimeConfig, DeviceState, FramePacerBridge,
    PagePoolRegistration, PresentEvent, PresentPlaneInfo, ViewDescriptorTable,
    XMemAllocationHooksTable,
    pacer_status_to_hresult,
};
pub use types::*;

//! Runtime hook traits decoupling `vk-d3d12x` COM objects from `vk-hle-bridge` / `vk-replay`:
//! - [`CommandReplayHook`]: replays `QueueX::ExecuteCommandLists` into live Vulkan command buffers.
//! - [`ResourceCreationHook`]: backs `CreateHeap`/`CreateCommittedResource`/`CreatePlacedResource*`
//!   with real sub-allocated Vulkan buffers and images.
//! - [`PipelineCreationHook`]: compiles guest shader/FSSM blobs into live `VkPipeline`s via
//!   `PipelineLibrary` and registers them in `LiveVulkanSubmitter`.
//! - [`DescriptorHook`]: propagates shader-visible CBV/SRV/UAV/Sampler writes into Bindless Set 0.

use std::sync::Arc;

use vk_backend::QueueRole;
use vk_cmd_ir::{GpuVa, PipelineId, RecordedCommandList, ResourceId};
use vk_memory::SubmissionSnapshot;
use vk_pipelines::{BlobAPsoState, DerivedPsoOverride, GraphicsFixedState};
use vk_scheduler::{LogicalQueueId, SchedulerError, SubmissionReceipt};

use crate::types::{D3d12HeapDesc, D3d12HeapProperties, D3d12ResourceDesc};

/// Live command-IR replay and non-blocking submission hook invoked by
/// `QueueX::ExecuteCommandLists` / `ExecuteCommandListsX`.
pub trait CommandReplayHook: Send + Sync {
    /// Replays all segments of `list` into primary Vulkan command buffers on `role` and enqueues
    /// them non-blockingly onto `vk-scheduler`, returning one [`SubmissionReceipt`] per segment.
    fn submit_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError>;

    /// Replays all segments of `list` on independent logical queue lane `(role, logical_queue_id)`.
    fn submit_recorded_list_on_lane(
        &self,
        role: QueueRole,
        _logical_queue_id: LogicalQueueId,
        list: Arc<RecordedCommandList>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError> {
        self.submit_recorded_list(role, list, snapshot)
    }

    /// Queries a hardware-calibrated `(gpu_timestamp, cpu_timestamp)` pair via
    /// `VK_KHR_calibrated_timestamps` / `VK_EXT_calibrated_timestamps`, returning `None` if
    /// unavailable (falling back to a monotonic synthetic clock in `QueueX::GetClockCalibration`).
    fn query_clock_calibration(&self) -> Option<(u64, u64)> {
        None
    }
}

/// Live Vulkan backing details returned by [`ResourceCreationHook`] on resource/heap creation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveResourceResult {
    /// Live GPU buffer device address (`VkDeviceAddress`), when applicable.
    pub device_address: Option<u64>,
    /// Persistent host-mapped pointer (`usize` representation of `*mut u8`), when host-visible.
    pub mapped_ptr: Option<usize>,
}

/// Hook notified when `DeviceX` creates or drops heaps and committed/placed resources.
pub trait ResourceCreationHook: Send + Sync {
    /// Called when `DeviceX::CreateHeap` allocates an `ID3D12Heap`.
    fn on_create_heap(
        &self,
        base_va: u64,
        size_bytes: u64,
        desc: &D3d12HeapDesc,
    ) -> Option<LiveResourceResult> {
        let _ = (base_va, size_bytes, desc);
        None
    }

    /// Called when `DeviceX` creates a committed or placed resource (`ResourceX`).
    #[allow(clippy::too_many_arguments)]
    fn on_create_resource(
        &self,
        id: ResourceId,
        desc: &D3d12ResourceDesc,
        heap_properties: &D3d12HeapProperties,
        heap_flags: u32,
        gpu_va: GpuVa,
        size_bytes: u64,
        placed_on_heap: bool,
    ) -> Option<LiveResourceResult>;

    /// Called when a `ResourceX` COM object is dropped (deferred GPU retirement).
    fn on_destroy_resource(&self, id: ResourceId) {
        let _ = id;
    }
}

/// Extracted guest graphics PSO shader bytecode / FSSM blobs and fixed-function state
/// passed to [`PipelineCreationHook`].
#[derive(Clone, Debug)]
pub struct GuestGraphicsPsoRequest {
    pub id: PipelineId,
    pub vs: Option<Vec<u8>>,
    pub ps: Option<Vec<u8>>,
    pub ds: Option<Vec<u8>>,
    pub hs: Option<Vec<u8>>,
    pub gs: Option<Vec<u8>>,
    /// Amplification (Task) shader bytecode from `CreatePipelineState` subobject tag 24.
    pub as_shader: Option<Vec<u8>>,
    /// Mesh shader bytecode from `CreatePipelineState` subobject tag 25.
    pub ms_shader: Option<Vec<u8>>,
    pub state_blob: Option<Vec<u8>>,
    pub pipeline_blob: Option<Vec<u8>>,
    pub prog_a: Option<Vec<u8>>,
    pub stage_a: Option<Vec<u8>>,
    pub prog_b: Option<Vec<u8>>,
    pub stage_b: Option<Vec<u8>>,
    /// Slot 2 native stage program (Mesh Shader in slot-57 `DeserializeGraphicsPipelineStateX`).
    pub prog_ms: Option<Vec<u8>>,
    /// Slot 2 native stage records blob.
    pub stage_ms: Option<Vec<u8>>,
    pub blob_a_state: Option<BlobAPsoState>,
    /// Decoded fixed-function state from `CreateGraphicsPipelineState` or `CreatePipelineState` stream.
    pub fixed_state: Option<GraphicsFixedState>,
    /// Guest virtual address of the primary shader code blob for per-PSO `s_getpc_b64` resolution.
    pub code_base: u64,
    /// Slot-57 guest code VAs for `(prog_a, prog_b, prog_ms)`.
    pub prog_vas: [u64; 3],
}

impl GuestGraphicsPsoRequest {
    /// Creates an empty request for `id`.
    pub fn new(id: PipelineId) -> Self {
        Self {
            id,
            vs: None,
            ps: None,
            ds: None,
            hs: None,
            gs: None,
            as_shader: None,
            ms_shader: None,
            state_blob: None,
            pipeline_blob: None,
            prog_a: None,
            stage_a: None,
            prog_b: None,
            stage_b: None,
            prog_ms: None,
            stage_ms: None,
            blob_a_state: None,
            fixed_state: None,
            code_base: 0,
            prog_vas: [0; 3],
        }
    }
}

/// Extracted guest compute PSO shader bytecode / FSSM blobs passed to [`PipelineCreationHook`].
#[derive(Clone, Debug)]
pub struct GuestComputePsoRequest {
    pub id: PipelineId,
    pub cs: Option<Vec<u8>>,
    pub kind0: Option<Vec<u8>>,
    pub kind1: Option<Vec<u8>>,
    pub kind6: Option<Vec<u8>>,
    pub kind7: Option<Vec<u8>>,
    /// Guest virtual address of the compute shader code blob for per-PSO `s_getpc_b64` resolution.
    pub code_base: u64,
}

impl GuestComputePsoRequest {
    /// Creates an empty request for `id`.
    pub fn new(id: PipelineId) -> Self {
        Self {
            id,
            cs: None,
            kind0: None,
            kind1: None,
            kind6: None,
            kind7: None,
            code_base: 0,
        }
    }
}

/// Hook notified when `DeviceX` creates or deserializes graphics/compute pipeline states.
pub trait PipelineCreationHook: Send + Sync {
    /// Compiles and/or enqueues a graphics PSO in `PipelineLibrary` and registers it under `req.id`.
    fn on_create_graphics_pso(&self, req: GuestGraphicsPsoRequest);

    /// Compiles and/or enqueues a compute PSO in `PipelineLibrary` and registers it under `req.id`.
    fn on_create_compute_pso(&self, req: GuestComputePsoRequest);

    /// Notifies the hook that `derived_id` was created from `base_id` via Xbox
    /// `CreateDerivedPipelineState` (slot 55) with decoded fixed-function state `overrides`.
    fn on_create_derived_pso(
        &self,
        _base_id: PipelineId,
        _derived_id: PipelineId,
        _overrides: &[DerivedPsoOverride],
    ) {
    }
}

/// Shader-visible descriptor update emitted by `CreateConstantBufferView`,
/// `CreateShaderResourceView`, `CreateUnorderedAccessView`, and `CreateSampler`.
#[derive(Clone, Debug)]
pub enum DescriptorUpdate {
    /// 32-byte CBV (`V#`) descriptor written at `dest_va`.
    Cbv {
        dest_va: u64,
        buffer_va: u64,
        size_bytes: u32,
        words: [u32; 8],
    },
    /// 32-byte SRV (`T#` or `V#`) descriptor written at `dest_va`.
    Srv {
        dest_va: u64,
        resource_id: Option<ResourceId>,
        dxgi_format: u32,
        view_dimension: u32,
        is_buffer: bool,
        words: [u32; 8],
        /// Optional resource description for `CreatePlacedShaderResourceViewX` (slot 70) views
        /// created directly over title-placed memory without an `ID3D12Resource`.
        placed_desc: Option<D3d12ResourceDesc>,
    },
    /// 32-byte UAV (`T#` or `V#`) descriptor written at `dest_va`.
    Uav {
        dest_va: u64,
        resource_id: Option<ResourceId>,
        dxgi_format: u32,
        view_dimension: u32,
        is_buffer: bool,
        words: [u32; 8],
    },
    /// 16-byte Sampler (`S#`) descriptor written at `dest_va`.
    Sampler {
        dest_va: u64,
        filter: u32,
        address_u: u32,
        address_v: u32,
        address_w: u32,
        mip_lod_bias: f32,
        max_anisotropy: u32,
        comparison_func: u32,
        border_color: [f32; 4],
        min_lod: f32,
        max_lod: f32,
        words: [u32; 4],
    },
}

impl DescriptorUpdate {
    /// Returns a copy of this update redirected to `new_dest_va` (used by `CopyDescriptors*`).
    pub fn with_dest_va(mut self, new_dest_va: u64) -> Self {
        match &mut self {
            Self::Cbv { dest_va, .. }
            | Self::Srv { dest_va, .. }
            | Self::Uav { dest_va, .. }
            | Self::Sampler { dest_va, .. } => *dest_va = new_dest_va,
        }
        self
    }
}

/// Hook propagating shader-visible CBV/SRV/UAV/Sampler creation into live Vulkan Bindless Set 0
/// (`BINDING_DESCRIPTOR_TABLE` + `BindlessAllocator`).
///
/// Returns an optional `dword6` (`vk_textures::tsharp_index_word`) to stamp into the guest's `T#`
/// descriptor memory when a live bindless Set 0 slot index was assigned.
pub trait DescriptorHook: Send + Sync {
    fn on_descriptor_write(&self, update: DescriptorUpdate) -> Option<u32>;

    /// Notifies the descriptor manager that `id` is being destroyed so any cached Bindless Set 0
    /// view slots referencing `id` can be released back to `BindlessAllocator`.
    fn on_destroy_resource(&self, id: ResourceId) {
        let _ = id;
    }
}

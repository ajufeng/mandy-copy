//! Pure Xbox D3D12-X and Vulkan replay data types referenced by [`crate::Command`].
//!
//! Zero COM, Win32, or Vulkan driver handle leakage: every resource, pipeline, heap, and GPU
//! address is represented by a strongly-typed Rust value.

use crate::arena::SliceRef;
use crate::copy_clip::TextureShape;

/// Guest 64-bit GPU virtual address inside the unified sparse BDA address space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct GpuVa(pub u64);

impl GpuVa {
    /// Null GPU virtual address (`0`).
    pub const NULL: Self = Self(0);

    /// Returns `true` when this address is zero.
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// Opaque monotonic resource handle (decoupled from guest VA reuse per §3.10 #7).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ResourceId(pub u64);

/// Opaque pipeline state object handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PipelineId(pub u64);

/// Opaque root signature handle (`ID3D12RootSignature`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RootSignatureId(pub u64);

/// Opaque indirect command signature handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CommandSignatureId(pub u64);

/// Opaque descriptor heap handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct DescriptorHeapId(pub u64);

/// Opaque query heap handle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct QueryHeapId(pub u64);

/// D3D12-X command list kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CommandListType {
    /// Direct graphics + compute + copy command list.
    Direct = 0,
    /// Reusable secondary bundle (replayed into a Direct list via `execute_bundle`).
    Bundle = 1,
    /// Async compute command list.
    Compute = 2,
    /// DMA / copy-only command list.
    Copy = 3,
}

/// Target pipeline bind point for root data updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PipelineBindPoint {
    Graphics = 0,
    Compute = 1,
}

/// Primitive topology including Xbox-native `RectList` (17) and `QuadList` (19).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
    Undefined,
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    /// Xbox console `D3D_PRIMITIVE_TOPOLOGY_TRIANGLEFAN` (raw value 6).
    TriangleFan,
    LineListAdj,
    LineStripAdj,
    TriangleListAdj,
    TriangleStripAdj,
    /// Xbox console `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` (raw value 17; PSO topology type 19).
    RectList,
    /// Xbox console `D3D_PRIMITIVE_TOPOLOGY_LINELOOP` (raw value 18).
    LineLoop,
    /// Xbox console `D3D_PRIMITIVE_TOPOLOGY_QUADLIST` (raw value 19).
    QuadList,
    /// Xbox console `D3D_PRIMITIVE_TOPOLOGY_QUADSTRIP` (raw value 20).
    QuadStrip,
    /// Tessellation patch list with `1..=32` control points (raw values `33..=64`).
    PatchList(u8),
}

impl PrimitiveTopology {
    /// Converts a raw D3D12-X `D3D_PRIMITIVE_TOPOLOGY` integer into [`PrimitiveTopology`].
    pub const fn from_d3d_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Undefined),
            1 => Some(Self::PointList),
            2 => Some(Self::LineList),
            3 => Some(Self::LineStrip),
            4 => Some(Self::TriangleList),
            5 => Some(Self::TriangleStrip),
            6 => Some(Self::TriangleFan),
            10 => Some(Self::LineListAdj),
            11 => Some(Self::LineStripAdj),
            12 => Some(Self::TriangleListAdj),
            13 => Some(Self::TriangleStripAdj),
            17 => Some(Self::RectList),
            18 => Some(Self::LineLoop),
            19 => Some(Self::QuadList),
            20 => Some(Self::QuadStrip),
            33..=64 => Some(Self::PatchList((raw - 32) as u8)),
            _ => None,
        }
    }

    /// Returns the raw D3D12-X `D3D_PRIMITIVE_TOPOLOGY` numeric code.
    pub const fn to_d3d_raw(self) -> u32 {
        match self {
            Self::Undefined => 0,
            Self::PointList => 1,
            Self::LineList => 2,
            Self::LineStrip => 3,
            Self::TriangleList => 4,
            Self::TriangleStrip => 5,
            Self::TriangleFan => 6,
            Self::LineListAdj => 10,
            Self::LineStripAdj => 11,
            Self::TriangleListAdj => 12,
            Self::TriangleStripAdj => 13,
            Self::RectList => 17,
            Self::LineLoop => 18,
            Self::QuadList => 19,
            Self::QuadStrip => 20,
            Self::PatchList(cp) => 32 + cp as u32,
        }
    }

    /// Returns `true` for Xbox-only topologies that require replay expansion or a synthesized GS.
    pub const fn is_xbox_extended(self) -> bool {
        matches!(
            self,
            Self::TriangleFan | Self::RectList | Self::LineLoop | Self::QuadList | Self::QuadStrip
        )
    }
}

/// Index buffer element width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IndexFormat {
    U16 = 0,
    U32 = 1,
}

/// Index buffer binding snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexBufferView {
    pub va: GpuVa,
    pub size_bytes: u32,
    pub format: IndexFormat,
}

/// Vertex buffer slot binding snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBufferView {
    pub va: GpuVa,
    pub size_bytes: u32,
    pub stride_bytes: u32,
}

/// Rasterizer viewport (D3D12 coordinate conventions).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// Signed integer scissor / clear rectangle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ScissorRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// CPU-snapshotted render target view descriptor (copied synchronously at record time so later
/// title mutations to CPU RTV descriptor heaps never affect the recorded command list).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RenderTargetView {
    pub resource: ResourceId,
    pub base_va: GpuVa,
    pub dxgi_format: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

/// Read-only flags on a bound depth-stencil view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepthStencilViewFlags {
    pub read_only_depth: bool,
    pub read_only_stencil: bool,
}

/// CPU-snapshotted depth-stencil view descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DepthStencilView {
    pub resource: ResourceId,
    pub base_va: GpuVa,
    pub dxgi_format: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub flags: DepthStencilViewFlags,
}

/// Out-of-line render target + optional DSV binding payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderTargetBinding {
    pub rtvs: SliceRef<RenderTargetView>,
    pub dsv: Option<DepthStencilView>,
}

/// Descriptor heap class (Xbox: 32 B CBV/SRV/UAV entries, 16 B Sampler entries).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DescriptorHeapKind {
    CbvSrvUav = 0,
    Sampler = 1,
}

/// Descriptor heap binding snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DescriptorHeapBinding {
    pub heap: DescriptorHeapId,
    pub kind: DescriptorHeapKind,
    pub gpu_va: GpuVa,
    pub num_descriptors: u32,
    pub stride_bytes: u32,
}

/// Out-of-line `SetDescriptorHeaps` payload (at most one CBV/SRV/UAV heap and one Sampler heap).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DescriptorHeapsBinding {
    pub cbv_srv_uav: Option<DescriptorHeapBinding>,
    pub sampler: Option<DescriptorHeapBinding>,
}

/// Predication comparison mode (`SetPredication`, console slot 31).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PredicationOp {
    /// Skip subsequent rendering/copy ops when the 64-bit value at `va` equals 0.
    EqualZero = 0,
    /// Skip subsequent rendering/copy ops when the 64-bit value at `va` is non-zero.
    NotEqualZero = 1,
}

/// Execution kind carried by an indirect command signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IndirectCommandKind {
    Draw = 0,
    DrawIndexed = 1,
    Dispatch = 2,
    DispatchMesh = 3,
}

/// Per-argument root/binding override inside an indirect command signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndirectRootArg {
    pub arg_byte_offset: u32,
    pub root_dword_offset: u32,
    pub num_dwords: u32,
    pub kind: IndirectRootArgKind,
}

/// Kind of per-command override in an indirect command signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IndirectRootArgKind {
    Constant = 0,
    Cbv = 1,
    Srv = 2,
    Uav = 3,
    VertexBuffer = 4,
    IndexBuffer = 5,
}

/// Out-of-line `ExecuteIndirect` descriptor (console slot 61 / older 59).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecuteIndirectDesc {
    pub signature: CommandSignatureId,
    pub kind: IndirectCommandKind,
    pub max_command_count: u32,
    pub arg_buffer_va: GpuVa,
    pub arg_stride_bytes: u32,
    pub draw_arg_offset_bytes: u32,
    pub count_buffer_va: Option<GpuVa>,
    pub root_args: SliceRef<IndirectRootArg>,
}

/// 3D half-open texture box `[left, right) x [top, bottom) x [front, back)` in texels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureBox {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

impl TextureBox {
    /// Width, height, and depth of the box in texels (`0` if inverted/empty).
    #[inline]
    pub const fn extent(self) -> [u32; 3] {
        [
            self.right.saturating_sub(self.left),
            self.bottom.saturating_sub(self.top),
            self.back.saturating_sub(self.front),
        ]
    }

    /// Returns `true` if any axis has zero or negative extent.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.right <= self.left || self.bottom <= self.top || self.back <= self.front
    }
}

/// Linear buffer footprint for buffer<->texture copies (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureSubresourceFootprint {
    pub buffer_va: GpuVa,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// Endpoint of a `CopyTextureRegion` command.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureCopyLocation {
    Subresource {
        resource: ResourceId,
        subresource_index: u32,
        shape: TextureShape,
    },
    PlacedFootprint {
        resource: ResourceId,
        footprint: TextureSubresourceFootprint,
    },
}

/// Out-of-line `CopyTextureRegion` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CopyTextureRegionDesc {
    pub dst: TextureCopyLocation,
    pub dst_origin: [u32; 3],
    pub src: TextureCopyLocation,
    pub src_box: Option<TextureBox>,
}

/// Out-of-line `ResolveSubresource` descriptor (console slot 19).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResolveSubresourceDesc {
    pub dst: ResourceId,
    pub dst_subresource: u32,
    pub src: ResourceId,
    pub src_subresource: u32,
    pub dxgi_format: u32,
}

/// Optional subresource and rect subset stored in [`crate::CommandArena`] for
/// [`DiscardResourceDesc`] (`D3D12_DISCARD_REGION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscardRegion {
    pub first_subresource: u32,
    pub num_subresources: u32,
    pub rects: SliceRef<ScissorRect>,
}

/// Borrowed caller input for [`crate::CommandRecorder::discard_resource`] (`D3D12_DISCARD_REGION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscardRegionInput<'a> {
    pub first_subresource: u32,
    pub num_subresources: u32,
    pub rects: &'a [ScissorRect],
}

/// Out-of-line `DiscardResource` descriptor (D3D12 `DiscardResource`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscardResourceDesc {
    pub resource: ResourceId,
    pub region: Option<DiscardRegion>,
}

/// Out-of-line `ClearRenderTarget` descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClearRenderTargetDesc {
    pub rtv: RenderTargetView,
    pub rgba: [f32; 4],
    pub rects: SliceRef<ScissorRect>,
}

/// Depth/stencil clear aspect flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClearDepthStencilFlags {
    pub clear_depth: bool,
    pub clear_stencil: bool,
}

/// Out-of-line `ClearDepthStencil` descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClearDepthStencilDesc {
    pub dsv: DepthStencilView,
    pub flags: ClearDepthStencilFlags,
    pub depth: f32,
    pub stencil: u8,
    pub rects: SliceRef<ScissorRect>,
}

/// Out-of-line `ClearUavUint` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearUavUintDesc {
    pub resource: ResourceId,
    pub gpu_descriptor_va: GpuVa,
    pub cpu_descriptor_va: GpuVa,
    pub values: [u32; 4],
    pub rects: SliceRef<ScissorRect>,
}

/// Out-of-line `ClearUavFloat` descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClearUavFloatDesc {
    pub resource: ResourceId,
    pub gpu_descriptor_va: GpuVa,
    pub cpu_descriptor_va: GpuVa,
    pub values: [f32; 4],
    pub rects: SliceRef<ScissorRect>,
}

/// Resource state bitmask (legacy D3D12 transition barriers; values match D3D12 resource states).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ResourceStates(pub u32);

impl ResourceStates {
    pub const COMMON: Self = Self(0);
    pub const VERTEX_AND_CONSTANT_BUFFER: Self = Self(1 << 0);
    pub const INDEX_BUFFER: Self = Self(1 << 1);
    pub const RENDER_TARGET: Self = Self(1 << 2);
    pub const UNORDERED_ACCESS: Self = Self(1 << 3);
    pub const DEPTH_WRITE: Self = Self(1 << 4);
    pub const DEPTH_READ: Self = Self(1 << 5);
    pub const NON_PIXEL_SHADER_RESOURCE: Self = Self(1 << 6);
    pub const PIXEL_SHADER_RESOURCE: Self = Self(1 << 7);
    pub const INDIRECT_ARGUMENT: Self = Self(1 << 9);
    pub const COPY_DEST: Self = Self(1 << 10);
    pub const COPY_SOURCE: Self = Self(1 << 11);
    pub const GENERIC_READ: Self = Self(0x0AC3);
}

/// Synchronization scope bitmask for enhanced barriers (console slot 146).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct BarrierSync(pub u32);

/// Memory access bitmask for enhanced barriers (console slot 146).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct BarrierAccess(pub u32);

/// Texture layout enum for enhanced barriers (console slot 146).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BarrierLayout {
    #[default]
    Undefined = 0,
    Common = 1,
    GenericRead = 2,
    RenderTarget = 3,
    UnorderedAccess = 4,
    DepthStencilWrite = 5,
    DepthStencilRead = 6,
    ShaderResource = 7,
    CopySource = 8,
    CopyDest = 9,
    Present = 10,
}

/// Legacy or enhanced resource barrier entry stored in [`crate::CommandArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceBarrier {
    Transition {
        resource: ResourceId,
        subresource: u32,
        before: ResourceStates,
        after: ResourceStates,
    },
    Aliasing {
        before: Option<ResourceId>,
        after: Option<ResourceId>,
    },
    Uav {
        resource: Option<ResourceId>,
    },
    EnhancedGlobal {
        sync_before: BarrierSync,
        sync_after: BarrierSync,
        access_before: BarrierAccess,
        access_after: BarrierAccess,
    },
    EnhancedBuffer {
        resource: ResourceId,
        offset: u64,
        size: u64,
        sync_before: BarrierSync,
        sync_after: BarrierSync,
        access_before: BarrierAccess,
        access_after: BarrierAccess,
    },
    EnhancedTexture {
        resource: ResourceId,
        first_mip: u32,
        mip_count: u32,
        first_array_slice: u32,
        array_size: u32,
        sync_before: BarrierSync,
        sync_after: BarrierSync,
        access_before: BarrierAccess,
        access_after: BarrierAccess,
        layout_before: BarrierLayout,
        layout_after: BarrierLayout,
    },
}

/// Flags for [`crate::Command::GlobalPipelineSync`] (console slots 131/132, older 129/130).
///
/// Emits a full global `ALL_COMMANDS` `sync2` memory barrier and marks indirect arguments synced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PipelineSyncFlags {
    /// Raw Xbox pipeline sync mask/slot code (`131`/`132` on newer lists, `129`/`130` on older).
    pub raw_mask: u32,
    /// Ensure indirect argument buffers are visible before subsequent `ExecuteIndirect`.
    pub sync_indirect_args: bool,
}

impl PipelineSyncFlags {
    /// Full global memory + indirect-arg synchronization barrier (Round 9 default).
    pub const FULL: Self = Self {
        raw_mask: 0xFFFF_FFFF,
        sync_indirect_args: true,
    };
}

/// Width of an Xbox `WriteValue` / `WaitValue` memory operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueSize {
    U32 = 4,
    U64 = 8,
}

/// Mode flags for Xbox `WriteValue32/64` (console slots 71-72 / older 69-70).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WriteValueFlags {
    /// `flags = 0`: write the immediate `value` at bottom-of-pipe into BDA + CPU mirror.
    Immediate = 0,
    /// `flags = 1`: write the GPU timestamp (`vkCmdWriteTimestamp2`) into BDA + CPU mirror.
    GpuTimestamp = 1,
    /// `flags = 2`: write a calibrated QPC host timestamp on retirement.
    QpcTimestamp = 2,
}

/// Comparison predicate for Xbox `WaitValue32/64` (console slots 73-74 / older 71-72).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CompareOp {
    Eq = 0,
    Ne = 1,
    Lt = 2,
    Le = 3,
    Gt = 4,
    Ge = 5,
}

impl CompareOp {
    /// Evaluates `(observed & mask) <op> (expected & mask)` according to `size`.
    #[inline]
    pub const fn eval(self, observed: u64, expected: u64, mask: u64, size: ValueSize) -> bool {
        let width_mask = match size {
            ValueSize::U32 => 0xFFFF_FFFFu64,
            ValueSize::U64 => u64::MAX,
        };
        let eff_mask = mask & width_mask;
        let lhs = observed & eff_mask;
        let rhs = expected & eff_mask;
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
        }
    }
}

/// Xbox GPU query kind (console slots 28-30: `BeginQuery`, `EndQuery`, `ResolveQueryData`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QueryKind {
    Occlusion = 0,
    BinaryOcclusion = 1,
    Timestamp = 2,
    PipelineStatistics = 3,
}

/// Out-of-line `ResolveQueryData` descriptor (console slot 30).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResolveQueryDesc {
    pub heap: QueryHeapId,
    pub kind: QueryKind,
    pub start_index: u32,
    pub count: u32,
    pub dst_va: GpuVa,
}

/// Acceleration structure hierarchy level for XDXR BVH4 builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RaytracingAsKind {
    Tlas = 0,
    Blas = 1,
}

/// XDXR BVH4 internal node box format (BOX32 = 128 B, BOX16 = 64 B + trailing 64 B zero guard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum XdxrBoxFormat {
    Box32 = 0,
    Box16 = 1,
}

/// Geometry or instance input descriptor for `BuildRaytracingAs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RaytracingGeometryInput {
    pub vertex_or_instance_va: GpuVa,
    pub index_va: Option<GpuVa>,
    pub transform_va: Option<GpuVa>,
    pub count: u32,
    pub vertex_stride: u32,
    pub index_count: u32,
    pub index_format: IndexFormat,
    pub flags: u32,
}

/// Out-of-line `BuildRaytracingAs` descriptor (XDXR BOX32 / BOX16 BVH4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildRaytracingAsDesc {
    pub dst_va: GpuVa,
    pub scratch_va: GpuVa,
    pub src_va: Option<GpuVa>,
    pub kind: RaytracingAsKind,
    pub box_format: XdxrBoxFormat,
    pub element_count: u32,
    pub build_flags: u32,
    pub inputs: SliceRef<RaytracingGeometryInput>,
}

/// Debug annotation event kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DebugMarkerKind {
    BeginEvent = 0,
    EndEvent = 1,
    SetMarker = 2,
}

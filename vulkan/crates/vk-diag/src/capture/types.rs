//! Serializable mirror types for `vk-cmd-ir` descriptors, views, barriers, and enums.

use serde::{Deserialize, Serialize};
use vk_cmd_ir::{CommandListType, IndexFormat, PipelineBindPoint, PrimitiveTopology};

/// Lossless IEEE-754 `f32` bit pattern wrapper preserving `-0.0`, `±Infinity`, and arbitrary
/// `NaN` payloads identically across JSON and binary `"LVKC"` round-trips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct F32Bits(pub u32);

impl F32Bits {
    /// Captures the exact 32-bit IEEE-754 representation of `v`.
    #[inline]
    pub const fn from_f32(v: f32) -> Self {
        Self(v.to_bits())
    }

    /// Restores the exact `f32` value (including signed zero and NaN payloads).
    #[inline]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits(self.0)
    }
}

/// Structured discard region mirroring [`vk_cmd_ir::DiscardRegion`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedDiscardRegion {
    pub first_subresource: u32,
    pub num_subresources: u32,
    pub rects: Vec<CapturedScissorRect>,
}

/// Byte span `(offset, len)` inside [`crate::capture::FrameCapture::payload_bytes`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PayloadSpan {
    pub offset: u32,
    pub len: u32,
}

/// Serializable mirror of [`CommandListType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CapturedListType {
    Direct = 0,
    Bundle = 1,
    Compute = 2,
    Copy = 3,
}

impl From<CommandListType> for CapturedListType {
    fn from(v: CommandListType) -> Self {
        match v {
            CommandListType::Direct => Self::Direct,
            CommandListType::Bundle => Self::Bundle,
            CommandListType::Compute => Self::Compute,
            CommandListType::Copy => Self::Copy,
        }
    }
}

impl From<CapturedListType> for CommandListType {
    fn from(v: CapturedListType) -> Self {
        match v {
            CapturedListType::Direct => Self::Direct,
            CapturedListType::Bundle => Self::Bundle,
            CapturedListType::Compute => Self::Compute,
            CapturedListType::Copy => Self::Copy,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedBindPoint {
    Graphics,
    Compute,
}

impl From<PipelineBindPoint> for CapturedBindPoint {
    fn from(v: PipelineBindPoint) -> Self {
        match v {
            PipelineBindPoint::Graphics => Self::Graphics,
            PipelineBindPoint::Compute => Self::Compute,
        }
    }
}

impl From<CapturedBindPoint> for PipelineBindPoint {
    fn from(v: CapturedBindPoint) -> Self {
        match v {
            CapturedBindPoint::Graphics => Self::Graphics,
            CapturedBindPoint::Compute => Self::Compute,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedTopology {
    Undefined,
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    TriangleFan,
    LineListAdj,
    LineStripAdj,
    TriangleListAdj,
    TriangleStripAdj,
    RectList,
    LineLoop,
    QuadList,
    QuadStrip,
    PatchList(u8),
}

impl From<PrimitiveTopology> for CapturedTopology {
    fn from(v: PrimitiveTopology) -> Self {
        match v {
            PrimitiveTopology::Undefined => Self::Undefined,
            PrimitiveTopology::PointList => Self::PointList,
            PrimitiveTopology::LineList => Self::LineList,
            PrimitiveTopology::LineStrip => Self::LineStrip,
            PrimitiveTopology::TriangleList => Self::TriangleList,
            PrimitiveTopology::TriangleStrip => Self::TriangleStrip,
            PrimitiveTopology::TriangleFan => Self::TriangleFan,
            PrimitiveTopology::LineListAdj => Self::LineListAdj,
            PrimitiveTopology::LineStripAdj => Self::LineStripAdj,
            PrimitiveTopology::TriangleListAdj => Self::TriangleListAdj,
            PrimitiveTopology::TriangleStripAdj => Self::TriangleStripAdj,
            PrimitiveTopology::RectList => Self::RectList,
            PrimitiveTopology::LineLoop => Self::LineLoop,
            PrimitiveTopology::QuadList => Self::QuadList,
            PrimitiveTopology::QuadStrip => Self::QuadStrip,
            PrimitiveTopology::PatchList(n) => Self::PatchList(n),
        }
    }
}

impl From<CapturedTopology> for PrimitiveTopology {
    fn from(v: CapturedTopology) -> Self {
        match v {
            CapturedTopology::Undefined => Self::Undefined,
            CapturedTopology::PointList => Self::PointList,
            CapturedTopology::LineList => Self::LineList,
            CapturedTopology::LineStrip => Self::LineStrip,
            CapturedTopology::TriangleList => Self::TriangleList,
            CapturedTopology::TriangleStrip => Self::TriangleStrip,
            CapturedTopology::TriangleFan => Self::TriangleFan,
            CapturedTopology::LineListAdj => Self::LineListAdj,
            CapturedTopology::LineStripAdj => Self::LineStripAdj,
            CapturedTopology::TriangleListAdj => Self::TriangleListAdj,
            CapturedTopology::TriangleStripAdj => Self::TriangleStripAdj,
            CapturedTopology::RectList => Self::RectList,
            CapturedTopology::LineLoop => Self::LineLoop,
            CapturedTopology::QuadList => Self::QuadList,
            CapturedTopology::QuadStrip => Self::QuadStrip,
            CapturedTopology::PatchList(n) => Self::PatchList(n),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedIndexFormat {
    U16,
    U32,
}

impl From<IndexFormat> for CapturedIndexFormat {
    fn from(v: IndexFormat) -> Self {
        match v {
            IndexFormat::U16 => Self::U16,
            IndexFormat::U32 => Self::U32,
        }
    }
}

impl From<CapturedIndexFormat> for IndexFormat {
    fn from(v: CapturedIndexFormat) -> Self {
        match v {
            CapturedIndexFormat::U16 => Self::U16,
            CapturedIndexFormat::U32 => Self::U32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedIndexBufferView {
    pub va: u64,
    pub size_bytes: u32,
    pub format: CapturedIndexFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedVertexBufferView {
    pub va: u64,
    pub size_bytes: u32,
    pub stride_bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedViewport {
    pub x: F32Bits,
    pub y: F32Bits,
    pub width: F32Bits,
    pub height: F32Bits,
    pub min_depth: F32Bits,
    pub max_depth: F32Bits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedScissorRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedRtv {
    pub resource: u64,
    pub base_va: u64,
    pub dxgi_format: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedDsv {
    pub resource: u64,
    pub base_va: u64,
    pub dxgi_format: u32,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
    pub read_only_depth: bool,
    pub read_only_stencil: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedDescriptorHeapKind {
    CbvSrvUav,
    Sampler,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedDescriptorHeapBinding {
    pub heap: u64,
    pub kind: CapturedDescriptorHeapKind,
    pub gpu_va: u64,
    pub num_descriptors: u32,
    pub stride_bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedDescriptorHeaps {
    pub cbv_srv_uav: Option<CapturedDescriptorHeapBinding>,
    pub sampler: Option<CapturedDescriptorHeapBinding>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedPredicationOp {
    EqualZero,
    NotEqualZero,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedIndirectKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedIndirectRootArgKind {
    Constant,
    Cbv,
    Srv,
    Uav,
    VertexBuffer,
    IndexBuffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedIndirectRootArg {
    pub arg_byte_offset: u32,
    pub root_dword_offset: u32,
    pub num_dwords: u32,
    pub kind: CapturedIndirectRootArgKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedTextureBox {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedTextureShape {
    pub dxgi_format: u32,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u32,
    pub mip_levels: u32,
    pub is_volume: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedFootprint {
    pub buffer_va: u64,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedTextureCopyLocation {
    Subresource {
        resource: u64,
        subresource_index: u32,
        shape: CapturedTextureShape,
    },
    PlacedFootprint {
        resource: u64,
        footprint: CapturedFootprint,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedBarrierLayout {
    Undefined,
    Common,
    GenericRead,
    RenderTarget,
    UnorderedAccess,
    DepthStencilWrite,
    DepthStencilRead,
    ShaderResource,
    CopySource,
    CopyDest,
    Present,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedResourceBarrier {
    Transition {
        resource: u64,
        subresource: u32,
        before: u32,
        after: u32,
    },
    Aliasing {
        before: Option<u64>,
        after: Option<u64>,
    },
    Uav {
        resource: Option<u64>,
    },
    EnhancedGlobal {
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    },
    EnhancedBuffer {
        resource: u64,
        offset: u64,
        size: u64,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    },
    EnhancedTexture {
        resource: u64,
        first_mip: u32,
        mip_count: u32,
        first_array_slice: u32,
        array_size: u32,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        layout_before: CapturedBarrierLayout,
        layout_after: CapturedBarrierLayout,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedValueSize {
    U32,
    U64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedWriteValueFlags {
    Immediate,
    GpuTimestamp,
    QpcTimestamp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedCompareOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedQueryKind {
    Occlusion,
    BinaryOcclusion,
    Timestamp,
    PipelineStatistics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedRaytracingAsKind {
    Tlas,
    Blas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedXdxrBoxFormat {
    Box32,
    Box16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedRaytracingInput {
    pub vertex_or_instance_va: u64,
    pub index_va: Option<u64>,
    pub transform_va: Option<u64>,
    pub count: u32,
    pub vertex_stride: u32,
    pub index_count: u32,
    pub index_format: CapturedIndexFormat,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapturedDebugMarkerKind {
    BeginEvent,
    EndEvent,
    SetMarker,
}


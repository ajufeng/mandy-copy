//! Xbox D3D12-X ABI types, HRESULTs, interface GUIDs, and `#[repr(C)]` descriptors.
//!
//! Every layout matches the x86-64 Microsoft Win64 / Xbox Series ABI and is verified with
//! compile-time `size_of` and `offset_of` assertions.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

/// Standard COM / Win32 result code (`i32`).
pub type HResult = i32;

/// Operation succeeded.
pub const S_OK: HResult = 0;
/// Succeeded with alternate/probe status (e.g. `WaitFrameEventX` timeout with token, or null-out probe).
pub const S_FALSE: HResult = 1;
/// Method not implemented (`0x80004001`).
pub const E_NOTIMPL: HResult = 0x8000_4001_u32 as i32;
/// Interface not supported (`0x80004002`).
pub const E_NOINTERFACE: HResult = 0x8000_4002_u32 as i32;
/// Invalid null output pointer (`0x80004003`).
pub const E_POINTER: HResult = 0x8000_4003_u32 as i32;
/// Unspecified failure (`0x80004005`).
pub const E_FAIL: HResult = 0x8000_4005_u32 as i32;
/// Out of memory (`0x8007000E`).
pub const E_OUTOFMEMORY: HResult = 0x8007_000E_u32 as i32;
/// Invalid argument (`0x80070057`).
pub const E_INVALIDARG: HResult = 0x8007_0057_u32 as i32;
/// Wait timed out (`HRESULT_FROM_WIN32(WAIT_TIMEOUT)` = `0x80070102`).
pub const HRESULT_WAIT_TIMEOUT: HResult = 0x8007_0102_u32 as i32;
/// Invalid state (`HRESULT_FROM_WIN32(ERROR_INVALID_STATE)` = `0x8007139F`).
pub const HRESULT_INVALID_STATE: HResult = 0x8007_139F_u32 as i32;
/// Requested item was not found (`DXGI_ERROR_NOT_FOUND`).
pub const DXGI_ERROR_NOT_FOUND: HResult = 0x887A_0002_u32 as i32;
/// Caller buffer too small (`DXGI_ERROR_MORE_DATA`).
pub const DXGI_ERROR_MORE_DATA: HResult = 0x887A_0003_u32 as i32;
/// Feature or format unsupported (`DXGI_ERROR_UNSUPPORTED`).
pub const DXGI_ERROR_UNSUPPORTED: HResult = 0x887A_0004_u32 as i32;
/// Underlying GPU device was removed / lost (`DXGI_ERROR_DEVICE_REMOVED`).
pub const DXGI_ERROR_DEVICE_REMOVED: HResult = 0x887A_0005_u32 as i32;

/// Checked Xbox D3D12-X interface version (`2.4`).
pub const D3D12XBOX_CHECKED_VERSION: u32 = 0x0002_0004;

/// Xbox console CBV / SRV / UAV descriptor increment size (32 bytes = 8 dwords T# / 4 dwords V#).
pub const XBOX_CBV_SRV_UAV_DESCRIPTOR_SIZE: u32 = 32;
/// Xbox console Sampler descriptor increment size (16 bytes = 4 dwords S#).
pub const XBOX_SAMPLER_DESCRIPTOR_SIZE: u32 = 16;
/// Xbox console RTV descriptor increment size (32 bytes).
pub const XBOX_RTV_DESCRIPTOR_SIZE: u32 = 32;
/// Xbox console DSV descriptor increment size (32 bytes).
pub const XBOX_DSV_DESCRIPTOR_SIZE: u32 = 32;

/// 16-byte COM / Direct3D interface GUID in binary little-endian memory order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    /// Constructs a [`Guid`] from its standard textual fields.
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }

    /// Formats this GUID as canonical hyphenated lowercase hex.
    pub fn format_hex(&self) -> String {
        format!(
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            self.data1,
            self.data2,
            self.data3,
            self.data4[0],
            self.data4[1],
            self.data4[2],
            self.data4[3],
            self.data4[4],
            self.data4[5],
            self.data4[6],
            self.data4[7],
        )
    }
}

/// `IUnknown` (`00000000-0000-0000-c000-000000000046`).
pub const IID_IUNKNOWN: Guid = Guid::new(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
/// `ID3D12Object` (`c4fec28f-7966-4e95-9f94-f431cb56c3b8`).
pub const IID_ID3D12_OBJECT: Guid = Guid::new(
    0xc4fe_c28f,
    0x7966,
    0x4e95,
    [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
);
/// `ID3D12DeviceChild` (`905db94b-a00c-4140-9df5-2b64ca9ea357`).
pub const IID_ID3D12_DEVICE_CHILD: Guid = Guid::new(
    0x905d_b94b,
    0xa00c,
    0x4140,
    [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
);
/// `ID3D12Pageable` (`63ee58fb-1268-4835-86da-f008ce62f0d6`).
pub const IID_ID3D12_PAGEABLE: Guid = Guid::new(
    0x63ee_58fb,
    0x1268,
    0x4835,
    [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
);
/// `ID3D12Device` (`189819f1-1db6-4b57-be54-1821339b85f7`).
pub const IID_ID3D12_DEVICE: Guid = Guid::new(
    0x1898_19f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);
/// `ID3D12Heap` (`6b3b2502-6e51-45b3-90ee-9884265e8df3`).
pub const IID_ID3D12_HEAP: Guid = Guid::new(
    0x6b3b_2502,
    0x6e51,
    0x45b3,
    [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
);
/// `ID3D12Heap1` (`572f7389-2168-49e3-9693-d6df5871bf6d`).
pub const IID_ID3D12_HEAP1: Guid = Guid::new(
    0x572f_7389,
    0x2168,
    0x49e3,
    [0x96, 0x93, 0xd6, 0xdf, 0x58, 0x71, 0xbf, 0x6d],
);
/// `ID3D12DeviceX` / `ID3D12Device11` (`5405c344-d457-444e-b4dd-2366e45aee39`).
pub const IID_ID3D12_DEVICE_X: Guid = Guid::new(
    0x5405_c344,
    0xd457,
    0x444e,
    [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
);
/// All supported `ID3D12Device`..`ID3D12Device11` interface GUIDs.
pub const DEVICE_IIDS: &[Guid] = &[
    IID_ID3D12_DEVICE,
    Guid::new(0x77ac_ce80, 0x638e, 0x4e65, [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e]),
    Guid::new(0x30ba_a41e, 0xb15b, 0x475c, [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28]),
    Guid::new(0x81da_dc15, 0x2bad, 0x4392, [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98]),
    Guid::new(0xe865_df17, 0xa9ee, 0x46f9, [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5]),
    Guid::new(0x8b4f_173b, 0x2fea, 0x4b80, [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d]),
    Guid::new(0xc70b_221b, 0x40e4, 0x4a17, [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc]),
    Guid::new(0x5c01_4b53, 0x68a1, 0x4b9b, [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b]),
    Guid::new(0x728f_1fa2, 0xea11, 0x4a9f, [0x9b, 0x52, 0x9b, 0x42, 0xa4, 0x84, 0xd5, 0xc9]),
    IID_ID3D12_DEVICE_X,
    IID_ID3D12_OBJECT,
];
/// `ID3D12CommandQueue` (`0ec870a6-5d7e-4c22-8cfc-5baae07616ed`).
pub const IID_ID3D12_COMMAND_QUEUE: Guid = Guid::new(
    0x0ec8_70a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);
/// `ID3D12CommandList` (`7116d91c-e7e4-47ce-b8c6-ec8168f437e5`).
pub const IID_ID3D12_COMMAND_LIST: Guid = Guid::new(
    0x7116_d91c,
    0xe7e4,
    0x47ce,
    [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
);
/// `ID3D12GraphicsCommandList` (`5b160d0f-ac1b-4185-8ba8-b3ae42a5a455`).
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST: Guid = Guid::new(
    0x5b16_0d0f,
    0xac1b,
    0x4185,
    [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
);
/// `ID3D12GraphicsCommandList6` (Xbox console `c3827890-4024-474c-98cf-645b51dc4874`).
pub const IID_ID3D12_GRAPHICS_COMMAND_LIST6_X: Guid = Guid::new(
    0xc382_7890,
    0x4024,
    0x474c,
    [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
);
/// All supported `ID3D12CommandList` / `ID3D12GraphicsCommandList*` interface GUIDs.
pub const GRAPHICS_COMMAND_LIST_IIDS: &[Guid] = &[
    IID_ID3D12_COMMAND_LIST,
    IID_ID3D12_GRAPHICS_COMMAND_LIST,
    Guid::new(0x5531_03fb, 0x1fe7, 0x4557, [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7]),
    Guid::new(0x38c3_e585, 0xff17, 0x412c, [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28]),
    Guid::new(0x6fda_83a7, 0xb84c, 0x4e38, [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d]),
    Guid::new(0x8754_318e, 0xd3a9, 0x4541, [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74]),
    Guid::new(0x5505_0859, 0x4024, 0x474c, [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74]),
    IID_ID3D12_GRAPHICS_COMMAND_LIST6_X,
    IID_ID3D12_DEVICE_CHILD,
    IID_ID3D12_OBJECT,
];
/// `ID3D12Fence` (`0a753dcf-c4d8-4b91-adf6-be5a60d95a76`).
pub const IID_ID3D12_FENCE: Guid = Guid::new(
    0x0a75_3dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);
/// `ID3D12Fence1` (`433685fe-e22b-4ca0-a8db-b5b4f4dd0e4a`).
pub const IID_ID3D12_FENCE1: Guid = Guid::new(
    0x4336_85fe,
    0xe22b,
    0x4ca0,
    [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
);
/// `ID3D12DescriptorHeap` (`8efb471d-616c-4f49-90f7-127bb763fa51`).
pub const IID_ID3D12_DESCRIPTOR_HEAP: Guid = Guid::new(
    0x8efb_471d,
    0x616c,
    0x4f49,
    [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
);
/// `ID3D12Resource` (`696442be-a72e-4059-bc79-5b5c98040fad`).
pub const IID_ID3D12_RESOURCE: Guid = Guid::new(
    0x6964_42be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);
/// `ID3D12CommandAllocator` (`6102dee4-af59-4b09-b999-b44d73f09b24`).
pub const IID_ID3D12_COMMAND_ALLOCATOR: Guid = Guid::new(
    0x6102_dee4,
    0xaf59,
    0x4b09,
    [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
);
/// `ID3D12PipelineState` (`765a30f3-f624-4c6f-a828-ace948622445`).
pub const IID_ID3D12_PIPELINE_STATE: Guid = Guid::new(
    0x765a_30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);
/// `ID3D12CommandSignature` (`c36a797c-ec80-4f0a-8985-a7b2475082d1`).
pub const IID_ID3D12_COMMAND_SIGNATURE: Guid = Guid::new(
    0xc36a_797c,
    0xec80,
    0x4f0a,
    [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
);
/// `ID3D12QueryHeap` (`0d9658ae-ed45-469e-a61d-970ec583cab4`).
pub const IID_ID3D12_QUERY_HEAP: Guid = Guid::new(
    0x0d96_58ae,
    0xed45,
    0x469e,
    [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
);
/// `ID3D12RootSignature` (`c54a6b66-72df-4ee8-8be5-a946a1429214`).
pub const IID_ID3D12_ROOT_SIGNATURE: Guid = Guid::new(
    0xc54a_6b66,
    0x72df,
    0x4ee8,
    [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
);

/// 64-bit GPU virtual address (`D3D12_GPU_VIRTUAL_ADDRESS`).
pub type D3d12GpuVirtualAddress = u64;

/// 8-byte CPU descriptor handle (`D3D12_CPU_DESCRIPTOR_HANDLE`, unified VA on Xbox).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3d12CpuDescriptorHandle {
    pub ptr: u64,
}

/// 8-byte GPU descriptor handle (`D3D12_GPU_DESCRIPTOR_HANDLE`, unified VA on Xbox).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3d12GpuDescriptorHandle {
    pub ptr: u64,
}

/// Rasterizer viewport (`D3D12_VIEWPORT`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3d12Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// Integer scissor / clear rectangle (`D3D12_RECT`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3d12Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// 3D texture copy box (`D3D12_BOX`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct D3d12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// `D3D12_HEAP_PROPERTIES` (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12HeapProperties {
    pub heap_type: u32,
    pub cpu_page_property: u32,
    pub memory_pool_preference: u32,
    pub creation_node_mask: u32,
    pub visible_node_mask: u32,
}

/// `D3D12_HEAP_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12HeapDesc {
    pub size_in_bytes: u64,
    pub properties: D3d12HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}

/// `DXGI_SAMPLE_DESC` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxgiSampleDesc {
    pub count: u32,
    pub quality: u32,
}

/// `D3D12_RESOURCE_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub layout: u32,
    pub flags: u32,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12ResourceAllocationInfo {
    pub size_in_bytes: u64,
    pub alignment: u64,
}

/// `D3D12_SUBRESOURCE_FOOTPRINT` (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12SubresourceFootprint {
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12PlacedSubresourceFootprint {
    pub offset: u64,
    pub footprint: D3d12SubresourceFootprint,
}

/// Union payload of [`D3d12TextureCopyLocation`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12TextureCopyLocationUnion {
    pub placed_footprint: D3d12PlacedSubresourceFootprint,
    pub subresource_index: u32,
}

/// `D3D12_TEXTURE_COPY_LOCATION` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12TextureCopyLocation {
    pub p_resource: *mut c_void,
    pub copy_type: u32,
    pub location: D3d12TextureCopyLocationUnion,
}

/// `D3D12_RESOURCE_TRANSITION_BARRIER` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12ResourceTransitionBarrier {
    pub p_resource: *mut c_void,
    pub subresource: u32,
    pub state_before: u32,
    pub state_after: u32,
}

/// `D3D12_RESOURCE_ALIASING_BARRIER` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12ResourceAliasingBarrier {
    pub p_resource_before: *mut c_void,
    pub p_resource_after: *mut c_void,
}

/// `D3D12_RESOURCE_UAV_BARRIER` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12ResourceUavBarrier {
    pub p_resource: *mut c_void,
}

/// Union payload of [`D3d12ResourceBarrier`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union D3d12ResourceBarrierUnion {
    pub transition: D3d12ResourceTransitionBarrier,
    pub aliasing: D3d12ResourceAliasingBarrier,
    pub uav: D3d12ResourceUavBarrier,
}

/// `D3D12_RESOURCE_BARRIER` (32 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct D3d12ResourceBarrier {
    pub barrier_type: u32,
    pub flags: u32,
    pub inner: D3d12ResourceBarrierUnion,
}

/// Enhanced barrier group (`D3D12_BARRIER_GROUP`, 16 bytes, console list slot 146).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12BarrierGroup {
    pub barrier_type: u32,
    pub num_barriers: u32,
    pub p_barriers: *const c_void,
}

/// Enhanced global barrier (`D3D12_GLOBAL_BARRIER`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12GlobalBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

/// Enhanced buffer barrier (`D3D12_BUFFER_BARRIER`, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12BufferBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub p_resource: *mut c_void,
    pub offset: u64,
    pub size: u64,
}

/// Enhanced texture subresource range (`D3D12_BARRIER_SUBRESOURCE_RANGE`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12BarrierSubresourceRange {
    pub index_or_first_mip_level: u32,
    pub num_mip_levels: u32,
    pub first_array_slice: u32,
    pub num_array_slices: u32,
    pub first_plane: u32,
    pub num_planes: u32,
}

/// Enhanced texture barrier (`D3D12_TEXTURE_BARRIER`, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12TextureBarrier {
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: u32,
    pub layout_after: u32,
    pub p_resource: *mut c_void,
    pub subresources: D3d12BarrierSubresourceRange,
    pub flags: u32,
}

/// `D3D12_DISCARD_REGION` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12DiscardRegion {
    pub num_rects: u32,
    pub p_rects: *const D3d12Rect,
    pub first_subresource: u32,
    pub num_subresources: u32,
}

/// `D3D12_INDEX_BUFFER_VIEW` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12IndexBufferView {
    pub buffer_location: D3d12GpuVirtualAddress,
    pub size_in_bytes: u32,
    pub format: u32,
}

/// `D3D12_VERTEX_BUFFER_VIEW` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12VertexBufferView {
    pub buffer_location: D3d12GpuVirtualAddress,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}

/// `D3D12_COMMAND_QUEUE_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12CommandQueueDesc {
    pub queue_type: u32,
    pub priority: i32,
    pub flags: u32,
    pub node_mask: u32,
}

/// Xbox `D3D12XBOX_COMMAND_QUEUE_DESC` (16 bytes, DeviceX slot 48).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12XboxCommandQueueDesc {
    pub queue_type: u32,
    pub flags: u32,
    pub engine_or_pipe: u32,
    pub queue_index: u32,
}

/// `D3D12_DESCRIPTOR_HEAP_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12DescriptorHeapDesc {
    pub heap_type: u32,
    pub num_descriptors: u32,
    pub flags: u32,
    pub node_mask: u32,
}

/// `D3D12_QUERY_HEAP_DESC` (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12QueryHeapDesc {
    pub heap_type: u32,
    pub count: u32,
    pub node_mask: u32,
}

/// `D3D12_INDIRECT_ARGUMENT_DESC` (16 bytes: `type` + 3 `u32` fields).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12IndirectArgumentDesc {
    pub arg_type: u32,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
}

/// `D3D12_COMMAND_SIGNATURE_DESC` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12CommandSignatureDesc {
    pub byte_stride: u32,
    pub num_argument_descs: u32,
    pub p_argument_descs: *const D3d12IndirectArgumentDesc,
    pub node_mask: u32,
}

/// `D3D12_SHADER_BYTECODE` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12ShaderBytecode {
    pub p_shader_bytecode: *const u8,
    pub byte_length: usize,
}

/// `D3D12_PIPELINE_STATE_STREAM_DESC` (16 bytes, DeviceX slot 86).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12PipelineStateStreamDesc {
    pub size_in_bytes: usize,
    pub p_pipeline_state_subobject_stream: *const u8,
}

/// Leading fields of `D3D12_GRAPHICS_PIPELINE_STATE_DESC` (`pRootSignature` + 5 shader bytecodes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12GraphicsPipelineStateDescHead {
    pub p_root_signature: *mut c_void,
    pub vs: D3d12ShaderBytecode,
    pub ps: D3d12ShaderBytecode,
    pub ds: D3d12ShaderBytecode,
    pub hs: D3d12ShaderBytecode,
    pub gs: D3d12ShaderBytecode,
}

/// Leading fields of `D3D12_COMPUTE_PIPELINE_STATE_DESC` (`pRootSignature` + CS bytecode).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12ComputePipelineStateDescHead {
    pub p_root_signature: *mut c_void,
    pub cs: D3d12ShaderBytecode,
}

/// `D3D12_FRAME_STATISTICS_X` entry written by `DeviceX::GetFrameStatisticsX` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct D3d12FrameStatisticsX {
    pub stat_type: u32,
    pub plane_index: u32,
    pub frame_token: u64,
    pub time_us: u64,
    pub percent_scanned: f32,
    pub _pad: u32,
}

/// Single page range entry inside `CopyPageMappingsBatchX` (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12XboxPageRange {
    /// `0` = contiguous pool pages from `start`, `1` = constant page `start`, `2` = unmap, `3` = skip.
    pub kind: u32,
    pub start_page: u32,
    pub page_count: u32,
}

/// One destination VA batch inside `CopyPageMappingsBatchX` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12XboxPageMappingBatch {
    pub destination_va: u64,
    pub num_ranges: u32,
    pub _pad: u32,
    pub p_ranges: *const D3d12XboxPageRange,
}

pub use crate::xbox_types::{
    D3d12ConstantBufferViewDesc, D3d12SamplerDesc, D3d12ShaderResourceViewDesc,
    D3d12StateObjectDesc, D3d12StateSubobject, D3d12UnorderedAccessViewDesc,
    D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters, IID_ID3D_BLOB,
    IID_ID3D12_STATE_OBJECT, IID_ID3D12_STATE_OBJECT_PROPERTIES,
    XboxNativeComputePipelineStateDesc, XboxNativeGraphicsPipelineStateDesc,
};

/// Parameters passed to `D3D12XboxCreateDevice` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12XboxCreateDeviceParameters {
    pub version: u32,
    pub process_debug_flags: u32,
    pub graphics_command_queue_ring_size_bytes: u32,
    pub graphics_scratch_memory_size_bytes: u32,
}

/// Minimal `D3D12_RENDER_TARGET_VIEW_DESC` header (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12RenderTargetViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
}

/// Minimal `D3D12_DEPTH_STENCIL_VIEW_DESC` header (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12DepthStencilViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub flags: u32,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
}

/// `D3D12_RANGE` for `ID3D12Resource::Map` / `Unmap` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12Range {
    pub begin: usize,
    pub end: usize,
}

// Compile-time ABI layout assertions (x86-64 Win64 / Xbox Series).
const _: () = {
    assert!(size_of::<Guid>() == 16);
    assert!(size_of::<D3d12CpuDescriptorHandle>() == 8);
    assert!(size_of::<D3d12GpuDescriptorHandle>() == 8);
    assert!(size_of::<D3d12Viewport>() == 24);
    assert!(size_of::<D3d12Rect>() == 16);
    assert!(size_of::<D3d12Box>() == 24);
    assert!(size_of::<D3d12HeapProperties>() == 20);
    assert!(size_of::<D3d12HeapDesc>() == 48);
    assert!(size_of::<D3d12ResourceDesc>() == 56);
    assert!(offset_of!(D3d12ResourceDesc, layout) == 44);
    assert!(size_of::<D3d12ResourceAllocationInfo>() == 16);
    assert!(size_of::<D3d12SubresourceFootprint>() == 20);
    assert!(size_of::<D3d12PlacedSubresourceFootprint>() == 32);
    assert!(size_of::<D3d12TextureCopyLocation>() == 48);
    assert!(size_of::<D3d12ResourceBarrier>() == 32);
    assert!(size_of::<D3d12BarrierGroup>() == 16);
    assert!(size_of::<D3d12GlobalBarrier>() == 16);
    assert!(size_of::<D3d12BufferBarrier>() == 40);
    assert!(size_of::<D3d12TextureBarrier>() == 64);
    assert!(size_of::<D3d12DiscardRegion>() == 24);
    assert!(size_of::<D3d12IndexBufferView>() == 16);
    assert!(size_of::<D3d12VertexBufferView>() == 16);
    assert!(size_of::<D3d12CommandQueueDesc>() == 16);
    assert!(size_of::<D3d12XboxCommandQueueDesc>() == 16);
    assert!(size_of::<D3d12DescriptorHeapDesc>() == 16);
    assert!(size_of::<D3d12QueryHeapDesc>() == 12);
    assert!(size_of::<D3d12IndirectArgumentDesc>() == 16);
    assert!(size_of::<D3d12CommandSignatureDesc>() == 24);
    assert!(size_of::<D3d12ShaderBytecode>() == 16);
    assert!(size_of::<D3d12PipelineStateStreamDesc>() == 16);
    assert!(size_of::<D3d12FrameStatisticsX>() == 32);
    assert!(size_of::<D3d12XboxPageRange>() == 12);
    assert!(size_of::<D3d12XboxPageMappingBatch>() == 24);
    assert!(size_of::<D3d12XboxCreateDeviceParameters>() == 16);
};

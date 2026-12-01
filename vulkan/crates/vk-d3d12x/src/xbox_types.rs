//! Retail Xbox-specific `#[repr(C)]` ABI descriptors verified against `runtime/shims/xbox_present.h`
//! and `runtime/shims/d3d12_xs_device.cpp` (PresentX 72 B plane params, 32 B present params,
//! and native graphics/compute pipeline deserialization descriptors).

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use crate::ffi::{checked_ref, checked_slice};
use crate::objects::ResourceXObject;
use crate::state::PresentPlaneInfo;
use crate::types::{D3d12Rect, E_INVALIDARG, Guid, HResult};

/// `ID3D12StateObject` (`47016943-fca8-4594-93ea-af258b55346d`).
pub const IID_ID3D12_STATE_OBJECT: Guid = Guid::new(
    0x4701_6943,
    0xfca8,
    0x4594,
    [0x93, 0xea, 0xaf, 0x25, 0x8b, 0x55, 0x34, 0x6d],
);
/// `ID3D12StateObjectProperties` (`de5fa827-9bf9-4f26-89ff-d7f56fde3860`).
pub const IID_ID3D12_STATE_OBJECT_PROPERTIES: Guid = Guid::new(
    0xde5f_a827,
    0x9bf9,
    0x4f26,
    [0x89, 0xff, 0xd7, 0xf5, 0x6f, 0xde, 0x38, 0x60],
);
/// `ID3DBlob` / `ID3D10Blob` (`8ba5fb08-5195-40e2-ac58-0d989c3a0102`).
pub const IID_ID3D_BLOB: Guid = Guid::new(
    0x8ba5_fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);

/// `D3D12_STATE_SUBOBJECT` (16 bytes on Win64/Xbox).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12StateSubobject {
    pub subobject_type: u32,
    pub _pad: u32,
    pub p_desc: *const c_void,
}

impl Default for D3d12StateSubobject {
    fn default() -> Self {
        Self {
            subobject_type: 0,
            _pad: 0,
            p_desc: std::ptr::null(),
        }
    }
}

/// `D3D12_STATE_OBJECT_DESC` (16 bytes on Win64/Xbox, passed to `DeviceX::CreateStateObject`
/// at slot 101).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12StateObjectDesc {
    pub state_object_type: u32,
    pub num_subobjects: u32,
    pub p_subobjects: *const D3d12StateSubobject,
}

impl Default for D3d12StateObjectDesc {
    fn default() -> Self {
        Self {
            state_object_type: 0,
            num_subobjects: 0,
            p_subobjects: std::ptr::null(),
        }
    }
}

/// Retail Xbox `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (`0x48` = 72 bytes, matching
/// `runtime/shims/xbox_present.h:74-87`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12XboxPresentPlaneParameters {
    pub token: u64,
    pub resource_count: u32,
    pub _pad0: u32,
    pub pp_resources: *const *mut c_void,
    pub p_src_view_rects: *const D3d12Rect,
    pub p_dest_placement_base: *const [f32; 4],
    pub color_space: i32,
    pub scale_filter: i32,
    pub extended_desc_count: u32,
    pub _pad1: u32,
    pub p_extended_descs: *const c_void,
    pub flags: u32,
    pub _pad2: u32,
}

impl Default for D3d12XboxPresentPlaneParameters {
    fn default() -> Self {
        Self {
            token: 0,
            resource_count: 0,
            _pad0: 0,
            pp_resources: std::ptr::null(),
            p_src_view_rects: std::ptr::null(),
            p_dest_placement_base: std::ptr::null(),
            color_space: 0,
            scale_filter: 0,
            extended_desc_count: 0,
            _pad1: 0,
            p_extended_descs: std::ptr::null(),
            flags: 0,
            _pad2: 0,
        }
    }
}

impl D3d12XboxPresentPlaneParameters {
    /// Decodes one `D3D12XBOX_PRESENT_PLANE_PARAMETERS` struct into [`PresentPlaneInfo`],
    /// validating all guest pointers and bounding optional source/destination rectangles.
    pub(crate) fn decode(&self) -> Result<PresentPlaneInfo, HResult> {
        let resource = if self.resource_count > 0 {
            // SAFETY: Validated for non-null, alignment, and bounds.
            let Some(res_ptrs) =
                (unsafe { checked_slice(self.pp_resources, self.resource_count as usize) })
            else {
                return Err(E_INVALIDARG);
            };
            // SAFETY: Validated for non-null and alignment.
            unsafe { checked_ref(res_ptrs[0].cast::<ResourceXObject>()) }.map(|r| r.inner.id)
        } else {
            None
        };
        let source_rect = if !self.p_src_view_rects.is_null() {
            // SAFETY: Validated for non-null and alignment.
            unsafe { checked_ref(self.p_src_view_rects) }.and_then(|r| {
                (r.left >= 0 && r.top >= 0 && r.left < r.right && r.top < r.bottom)
                    .then_some([r.left, r.top, r.right, r.bottom])
            })
        } else {
            None
        };
        let dest_rect = if !self.p_dest_placement_base.is_null() {
            // SAFETY: Validated for non-null and alignment.
            unsafe { checked_ref(self.p_dest_placement_base) }.and_then(|r| {
                let valid = r[0] >= 0.0
                    && r[0] < r[2]
                    && r[2] <= 1.0
                    && r[1] >= 0.0
                    && r[1] < r[3]
                    && r[3] <= 1.0;
                let full = r[0] == 0.0 && r[1] == 0.0 && r[2] == 1.0 && r[3] == 1.0;
                (valid && !full).then_some(*r)
            })
        } else {
            None
        };
        Ok(PresentPlaneInfo {
            resource,
            source_rect,
            dest_rect,
            color_space: self.color_space,
            scale_filter: self.scale_filter,
            flags: self.flags,
        })
    }
}

/// Retail Xbox `D3D12XBOX_PRESENT_PARAMETERS` (`0x20` = 32 bytes, matching
/// `runtime/shims/xbox_present.h:90-98`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12XboxPresentParameters {
    pub immediate_threshold_percent: f32,
    pub view_count: u32,
    pub extended_desc_count: u32,
    pub _pad0: u32,
    pub p_extended_descs: *const c_void,
    pub flags: u32,
    pub _pad1: u32,
}

impl Default for D3d12XboxPresentParameters {
    fn default() -> Self {
        Self {
            immediate_threshold_percent: 0.0,
            view_count: 0,
            extended_desc_count: 0,
            _pad0: 0,
            p_extended_descs: std::ptr::null(),
            flags: 0,
            _pad1: 0,
        }
    }
}

/// One `{code, code_size, stage_records, stage_records_size}` stage block in the retail Xbox
/// slot-57 `DeserializeGraphicsPipelineStateX` descriptor (`0x20` = 32 bytes, matching
/// `runtime/src/native_pso.h:46-63`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XboxNativeStageBlock {
    pub p_code: *const u8,
    pub code_size: u64,
    pub p_records: *const u8,
    pub records_size: u64,
}

impl Default for XboxNativeStageBlock {
    fn default() -> Self {
        Self {
            p_code: std::ptr::null(),
            code_size: 0,
            p_records: std::ptr::null(),
            records_size: 0,
        }
    }
}

/// Retail Xbox native graphics PSO deserialization descriptor (`0x108` = 264 bytes, matching
/// `runtime/src/native_pso.h:53-63`, DeviceX slot 57):
/// - `+0x00`: root signature
/// - `+0x08`: State Blob A (blend/depth/raster RDNA2 context registers)
/// - `+0x18`: State Blob B (RTV/DSV formats, topology, sample count, input layout)
/// - `+0x28`: Stage slot 0 (`prog_a`/`stage_a` — Pixel Shader)
/// - `+0x48`: Stage slot 1 (`prog_b`/`stage_b` — Vertex Shader)
/// - `+0x68..+0x108`: Stage slots 2..6 (`stages_extra[0]` = slot 2 Mesh Shader)
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XboxNativeGraphicsPipelineStateDesc {
    pub p_root_signature: *mut c_void,
    pub p_state_blob: *const u8,
    pub state_blob_size: u64,
    pub p_pipeline_blob: *const u8,
    pub pipeline_blob_size: u64,
    pub p_prog_a: *const u8,
    pub prog_a_size: u64,
    pub p_stage_a: *const u8,
    pub stage_a_size: u64,
    pub p_prog_b: *const u8,
    pub prog_b_size: u64,
    pub p_stage_b: *const u8,
    pub stage_b_size: u64,
    pub stages_extra: [XboxNativeStageBlock; 5],
}

impl Default for XboxNativeGraphicsPipelineStateDesc {
    fn default() -> Self {
        Self {
            p_root_signature: std::ptr::null_mut(),
            p_state_blob: std::ptr::null(),
            state_blob_size: 0,
            p_pipeline_blob: std::ptr::null(),
            pipeline_blob_size: 0,
            p_prog_a: std::ptr::null(),
            prog_a_size: 0,
            p_stage_a: std::ptr::null(),
            stage_a_size: 0,
            p_prog_b: std::ptr::null(),
            prog_b_size: 0,
            p_stage_b: std::ptr::null(),
            stage_b_size: 0,
            stages_extra: [XboxNativeStageBlock::default(); 5],
        }
    }
}

/// Retail Xbox native compute PSO deserialization descriptor (`0x48` = 72 bytes, matching
/// `d3d12_xs_device.cpp:5405-5415`, DeviceX slot 67).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XboxNativeComputePipelineStateDesc {
    pub p_root_signature: *mut c_void,
    pub p_kind0: *const u8,
    pub kind0_size: u64,
    pub p_kind1: *const u8,
    pub kind1_size: u64,
    pub p_kind6: *const u8,
    pub kind6_size: u64,
    pub p_kind7: *const u8,
    pub kind7_size: u64,
}

impl Default for XboxNativeComputePipelineStateDesc {
    fn default() -> Self {
        Self {
            p_root_signature: std::ptr::null_mut(),
            p_kind0: std::ptr::null(),
            kind0_size: 0,
            p_kind1: std::ptr::null(),
            kind1_size: 0,
            p_kind6: std::ptr::null(),
            kind6_size: 0,
            p_kind7: std::ptr::null(),
            kind7_size: 0,
        }
    }
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12ConstantBufferViewDesc {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub _pad: u32,
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` (40 bytes, align 8 on Win64/Xbox: 4-byte padding at offset 12
/// precedes the 8-byte-aligned union starting at offset 16).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12ShaderResourceViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub shader_4_component_mapping: u32,
    pub _pad: u32,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
    pub param3: u32,
    pub param4: u32,
    pub _tail_pad: u32,
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` (40 bytes, align 8 on Win64/Xbox: 8-byte-aligned union
/// starts at offset 8 covering `D3D12_BUFFER_UAV` and all texture variants).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12UnorderedAccessViewDesc {
    pub format: u32,
    pub view_dimension: u32,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
    pub param3: u32,
    pub param4: u32,
    pub param5: u32,
    pub param6: u32,
    pub _tail_pad: u32,
}

/// `D3D12_SAMPLER_DESC` (52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3d12SamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

impl Default for D3d12SamplerDesc {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 1, // WRAP
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1, // NEVER
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        }
    }
}

// Compile-time layout verification matching `xbox_present.h` and `d3d12_xs_device.cpp` byte-for-byte.
const _: () = {
    assert!(size_of::<D3d12ConstantBufferViewDesc>() == 16);
    assert!(size_of::<D3d12ShaderResourceViewDesc>() == 40);
    assert!(align_of::<D3d12ShaderResourceViewDesc>() == 8);
    assert!(offset_of!(D3d12ShaderResourceViewDesc, shader_4_component_mapping) == 8);
    assert!(offset_of!(D3d12ShaderResourceViewDesc, param0) == 16);
    assert!(size_of::<D3d12UnorderedAccessViewDesc>() == 40);
    assert!(align_of::<D3d12UnorderedAccessViewDesc>() == 8);
    assert!(offset_of!(D3d12UnorderedAccessViewDesc, param0) == 8);
    assert!(size_of::<D3d12SamplerDesc>() == 52);
    assert!(size_of::<D3d12XboxPresentPlaneParameters>() == 0x48);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, token) == 0x00);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, resource_count) == 0x08);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, pp_resources) == 0x10);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, p_src_view_rects) == 0x18);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, p_dest_placement_base) == 0x20);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, color_space) == 0x28);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, scale_filter) == 0x2C);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, extended_desc_count) == 0x30);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, p_extended_descs) == 0x38);
    assert!(offset_of!(D3d12XboxPresentPlaneParameters, flags) == 0x40);

    assert!(size_of::<D3d12XboxPresentParameters>() == 0x20);
    assert!(offset_of!(D3d12XboxPresentParameters, immediate_threshold_percent) == 0x00);
    assert!(offset_of!(D3d12XboxPresentParameters, view_count) == 0x04);
    assert!(offset_of!(D3d12XboxPresentParameters, extended_desc_count) == 0x08);
    assert!(offset_of!(D3d12XboxPresentParameters, p_extended_descs) == 0x10);
    assert!(offset_of!(D3d12XboxPresentParameters, flags) == 0x18);

    assert!(size_of::<XboxNativeStageBlock>() == 0x20);
    assert!(size_of::<XboxNativeGraphicsPipelineStateDesc>() == 0x108);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_root_signature) == 0x00);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_state_blob) == 0x08);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, state_blob_size) == 0x10);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_pipeline_blob) == 0x18);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_stage_b) == 0x58);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, stage_b_size) == 0x60);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, stages_extra) == 0x68);

    assert!(size_of::<XboxNativeComputePipelineStateDesc>() == 0x48);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, p_root_signature) == 0x00);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, p_kind0) == 0x08);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, kind0_size) == 0x10);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, p_kind7) == 0x38);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, kind7_size) == 0x40);

    assert!(size_of::<D3d12StateSubobject>() == 16);
    assert!(offset_of!(D3d12StateSubobject, subobject_type) == 0);
    assert!(offset_of!(D3d12StateSubobject, p_desc) == 8);
    assert!(size_of::<D3d12StateObjectDesc>() == 16);
    assert!(offset_of!(D3d12StateObjectDesc, state_object_type) == 0);
    assert!(offset_of!(D3d12StateObjectDesc, num_subobjects) == 4);
    assert!(offset_of!(D3d12StateObjectDesc, p_subobjects) == 8);
};

//! Retail Xbox-specific `#[repr(C)]` ABI descriptors verified against `runtime/shims/xbox_present.h`
//! and `runtime/shims/d3d12_xs_device.cpp` (PresentX 72 B plane params, 32 B present params,
//! and native graphics/compute pipeline deserialization descriptors).

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use crate::types::D3d12Rect;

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

/// Retail Xbox native graphics PSO deserialization descriptor (`0x68` = 104 bytes, matching
/// `d3d12_xs_device.cpp:5632-5646`, DeviceX slot 57).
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

// Compile-time layout verification matching `xbox_present.h` and `d3d12_xs_device.cpp` byte-for-byte.
const _: () = {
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

    assert!(size_of::<XboxNativeGraphicsPipelineStateDesc>() == 0x68);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_root_signature) == 0x00);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_state_blob) == 0x08);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, state_blob_size) == 0x10);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_pipeline_blob) == 0x18);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, p_stage_b) == 0x58);
    assert!(offset_of!(XboxNativeGraphicsPipelineStateDesc, stage_b_size) == 0x60);

    assert!(size_of::<XboxNativeComputePipelineStateDesc>() == 0x48);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, p_root_signature) == 0x00);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, p_kind0) == 0x08);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, kind0_size) == 0x10);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, p_kind7) == 0x38);
    assert!(offset_of!(XboxNativeComputePipelineStateDesc, kind7_size) == 0x40);
};

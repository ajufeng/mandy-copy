//! Win64 x86-64 `#[repr(C)]` D3D12 graphics PSO fixed-function ABI structures with
//! compile-time `size_of` and `offset_of` assertions matching Windows `d3d12.h`.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use crate::types::{D3d12ShaderBytecode, DxgiSampleDesc};

/// `D3D12_STREAM_OUTPUT_DESC` (32 bytes on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12StreamOutputDesc {
    pub p_so_declaration: *const c_void,
    pub num_entries: u32,
    pub p_buffer_strides: *const u32,
    pub num_strides: u32,
    pub rasterized_stream: u32,
}

impl Default for D3d12StreamOutputDesc {
    fn default() -> Self {
        Self {
            p_so_declaration: std::ptr::null(),
            num_entries: 0,
            p_buffer_strides: std::ptr::null(),
            num_strides: 0,
            rasterized_stream: 0,
        }
    }
}

/// `D3D12_RENDER_TARGET_BLEND_DESC` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12RenderTargetBlendDesc {
    pub blend_enable: i32,
    pub logic_op_enable: i32,
    pub src_blend: u32,
    pub dest_blend: u32,
    pub blend_op: u32,
    pub src_blend_alpha: u32,
    pub dest_blend_alpha: u32,
    pub blend_op_alpha: u32,
    pub logic_op: u32,
    pub render_target_write_mask: u8,
    pub _pad: [u8; 3],
}

impl Default for D3d12RenderTargetBlendDesc {
    fn default() -> Self {
        Self {
            blend_enable: 0,
            logic_op_enable: 0,
            src_blend: 2,
            dest_blend: 1,
            blend_op: 1,
            src_blend_alpha: 2,
            dest_blend_alpha: 1,
            blend_op_alpha: 1,
            logic_op: 4,
            render_target_write_mask: 0x0F,
            _pad: [0; 3],
        }
    }
}

/// `D3D12_BLEND_DESC` (328 bytes = `0x148`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12BlendDesc {
    pub alpha_to_coverage_enable: i32,
    pub independent_blend_enable: i32,
    pub render_target: [D3d12RenderTargetBlendDesc; 8],
}

/// `D3D12_RASTERIZER_DESC` (44 bytes = `0x2c`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12RasterizerDesc {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
}

impl Default for D3d12RasterizerDesc {
    fn default() -> Self {
        Self {
            fill_mode: 3,
            cull_mode: 3,
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            multisample_enable: 0,
            antialiased_line_enable: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
        }
    }
}

/// `D3D12_RASTERIZER_DESC1` (44 bytes, float `depth_bias`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12RasterizerDesc1 {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: f32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub multisample_enable: i32,
    pub antialiased_line_enable: i32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
}

/// `D3D12_RASTERIZER_DESC2` (40 bytes, `line_rasterization_mode`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12RasterizerDesc2 {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: i32,
    pub depth_bias: f32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip_enable: i32,
    pub line_rasterization_mode: u32,
    pub forced_sample_count: u32,
    pub conservative_raster: u32,
}

/// `D3D12_DEPTH_STENCILOP_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12DepthStencilOpDesc {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
}

impl Default for D3d12DepthStencilOpDesc {
    fn default() -> Self {
        Self {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 1,
            stencil_func: 8,
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC` (52 bytes = `0x34`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12DepthStencilDesc {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub _pad: [u8; 2],
    pub front_face: D3d12DepthStencilOpDesc,
    pub back_face: D3d12DepthStencilOpDesc,
}

impl Default for D3d12DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: 0,
            depth_write_mask: 1,
            depth_func: 2,
            stencil_enable: 0,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            _pad: [0; 2],
            front_face: D3d12DepthStencilOpDesc::default(),
            back_face: D3d12DepthStencilOpDesc::default(),
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC1` (56 bytes = `0x38`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12DepthStencilDesc1 {
    pub base: D3d12DepthStencilDesc,
    pub depth_bounds_test_enable: i32,
}

/// `D3D12_DEPTH_STENCILOP_DESC1` (20 bytes, per-face read/write masks).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12DepthStencilOpDesc1 {
    pub stencil_fail_op: u32,
    pub stencil_depth_fail_op: u32,
    pub stencil_pass_op: u32,
    pub stencil_func: u32,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub _pad: [u8; 2],
}

/// `D3D12_DEPTH_STENCIL_DESC2` (60 bytes = `0x3c`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12DepthStencilDesc2 {
    pub depth_enable: i32,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    pub stencil_enable: i32,
    pub front_face: D3d12DepthStencilOpDesc1,
    pub back_face: D3d12DepthStencilOpDesc1,
    pub depth_bounds_test_enable: i32,
}

/// `D3D12_INPUT_ELEMENT_DESC` (32 bytes on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12InputElementDesc {
    pub semantic_name: *const u8,
    pub semantic_index: u32,
    pub format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

impl Default for D3d12InputElementDesc {
    fn default() -> Self {
        Self {
            semantic_name: std::ptr::null(),
            semantic_index: 0,
            format: 0,
            input_slot: 0,
            aligned_byte_offset: u32::MAX,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        }
    }
}

/// `D3D12_INPUT_LAYOUT_DESC` (16 bytes on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12InputLayoutDesc {
    pub p_input_element_descs: *const D3d12InputElementDesc,
    pub num_elements: u32,
    pub _pad: u32,
}

impl Default for D3d12InputLayoutDesc {
    fn default() -> Self {
        Self {
            p_input_element_descs: std::ptr::null(),
            num_elements: 0,
            _pad: 0,
        }
    }
}

/// `D3D12_CACHED_PIPELINE_STATE` (16 bytes on Win64).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12CachedPipelineState {
    pub p_cached_blob: *const u8,
    pub cached_blob_size_in_bytes: usize,
}

impl Default for D3d12CachedPipelineState {
    fn default() -> Self {
        Self {
            p_cached_blob: std::ptr::null(),
            cached_blob_size_in_bytes: 0,
        }
    }
}

/// `D3D12_RT_FORMAT_ARRAY` (36 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3d12RtFormatArray {
    pub rt_formats: [u32; 8],
    pub num_render_targets: u32,
}

/// Full Win64 x86-64 `D3D12_GRAPHICS_PIPELINE_STATE_DESC` (656 bytes = `0x290`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12GraphicsPipelineStateDesc {
    pub p_root_signature: *mut c_void,
    pub vs: D3d12ShaderBytecode,
    pub ps: D3d12ShaderBytecode,
    pub ds: D3d12ShaderBytecode,
    pub hs: D3d12ShaderBytecode,
    pub gs: D3d12ShaderBytecode,
    pub stream_output: D3d12StreamOutputDesc,
    pub blend_state: D3d12BlendDesc,
    pub sample_mask: u32,
    pub rasterizer_state: D3d12RasterizerDesc,
    pub depth_stencil_state: D3d12DepthStencilDesc,
    pub input_layout: D3d12InputLayoutDesc,
    pub ib_strip_cut_value: u32,
    pub primitive_topology_type: u32,
    pub num_render_targets: u32,
    pub rtv_formats: [u32; 8],
    pub dsv_format: u32,
    pub sample_desc: DxgiSampleDesc,
    pub node_mask: u32,
    pub cached_pso: D3d12CachedPipelineState,
    pub flags: u32,
}

impl Default for D3d12GraphicsPipelineStateDesc {
    fn default() -> Self {
        let empty_bc = D3d12ShaderBytecode {
            p_shader_bytecode: std::ptr::null(),
            byte_length: 0,
        };
        Self {
            p_root_signature: std::ptr::null_mut(),
            vs: empty_bc,
            ps: empty_bc,
            ds: empty_bc,
            hs: empty_bc,
            gs: empty_bc,
            stream_output: D3d12StreamOutputDesc::default(),
            blend_state: D3d12BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer_state: D3d12RasterizerDesc::default(),
            depth_stencil_state: D3d12DepthStencilDesc::default(),
            input_layout: D3d12InputLayoutDesc::default(),
            ib_strip_cut_value: 0,
            primitive_topology_type: 3,
            num_render_targets: 0,
            rtv_formats: [0; 8],
            dsv_format: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            cached_pso: D3d12CachedPipelineState::default(),
            flags: 0,
        }
    }
}

const _: () = {
    assert!(size_of::<D3d12StreamOutputDesc>() == 32);
    assert!(size_of::<D3d12RenderTargetBlendDesc>() == 40);
    assert!(size_of::<D3d12BlendDesc>() == 328);
    assert!(size_of::<D3d12RasterizerDesc>() == 44);
    assert!(size_of::<D3d12RasterizerDesc1>() == 44);
    assert!(size_of::<D3d12RasterizerDesc2>() == 40);
    assert!(size_of::<D3d12DepthStencilOpDesc>() == 16);
    assert!(size_of::<D3d12DepthStencilDesc>() == 52);
    assert!(offset_of!(D3d12DepthStencilDesc, stencil_read_mask) == 0x10);
    assert!(offset_of!(D3d12DepthStencilDesc, stencil_write_mask) == 0x11);
    assert!(size_of::<D3d12DepthStencilDesc1>() == 56);
    assert!(size_of::<D3d12DepthStencilOpDesc1>() == 20);
    assert!(size_of::<D3d12DepthStencilDesc2>() == 60);
    assert!(size_of::<D3d12InputElementDesc>() == 32);
    assert!(size_of::<D3d12InputLayoutDesc>() == 16);
    assert!(size_of::<D3d12CachedPipelineState>() == 16);
    assert!(size_of::<D3d12RtFormatArray>() == 36);
    assert!(size_of::<D3d12GraphicsPipelineStateDesc>() == 656);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, blend_state) == 120);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, sample_mask) == 448);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, rasterizer_state) == 452);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, depth_stencil_state) == 496);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, input_layout) == 552);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, ib_strip_cut_value) == 568);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, num_render_targets) == 576);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, dsv_format) == 612);
    assert!(offset_of!(D3d12GraphicsPipelineStateDesc, sample_desc) == 616);
};

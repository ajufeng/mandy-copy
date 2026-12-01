//! Live Vulkan 1.3 + VVL + SyncVal tests for Pass 2C Replay Draw-State Parity:
//! 1. Unbound VB slots bind zero-page buffer with stride 0 (`VUID-vkCmdDraw-None-04007` clean) and
//!    recover cleanly when a real VB is later bound or unbound again.
//! 2. Separate front/back stencil reference (`OMSetFrontAndBackStencilRef`) drives independent
//!    front-face and back-face stencil comparisons on GPU.
//! 3. Per-pipeline `code_base` propagates accurately into both `Full160` push constants (offset 136)
//!    and `TailUbo128` Set 1 dynamic UBO (offset 8).
//! 4. `VK_KHR/EXT_vertex_attribute_divisor` (`InstanceDataStepRate = 2`) and `VK_KHR_maintenance5`
//!    `vkCmdBindIndexBuffer2KHR` execute cleanly with exact GPU pixel readback.

mod common;

use std::sync::Arc;

use ash::vk;
use vk_backend::{BindlessConfig, PipelineLayoutMode, QueueRole, UnifiedPipelineLayout};
use vk_cmd_ir::{
    ClearDepthStencilFlags, CommandListType, CommandRecorder, CopyTextureRegionDesc,
    DepthStencilView, DepthStencilViewFlags, GpuVa, IndexBufferView, IndexFormat,
    PipelineBindPoint, PipelineId, PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect,
    TextureCopyLocation, TextureShape, TextureSubresourceFootprint, VertexBufferView, Viewport,
};
use vk_pipelines::{
    ColorBlendAttachment, ComputePsoDesc, DepthStencilState, GraphicsPsoDesc,
    PipelineCacheTelemetry, RasterizerState, RenderingFormats, ShaderStageInput, StencilOpState,
    VertexInputDesc, build_compute_pipeline, build_monolithic_graphics_pipeline,
};
use vk_replay::{ReplayContext, ReplayPipelineEntry, ReplayRecorder, ReplayResourceTable};

use common::{
    LiveTestEnv, TEST_COLOR_FS_SPIRV, TEST_VB_VS_SPIRV, TestCmdBuffer, TestImage,
    make_host_bda_buffer,
};

#[rustfmt::skip]
const VB2_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000a000f, 0x00000000, 0x00000004, 0x6e69616d,
    0x00000000, 0x0000000d, 0x00000011, 0x00000017, 0x00000028, 0x00000029, 0x00030047, 0x0000000b, 0x00000002, 0x00050048,
    0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047,
    0x00000011, 0x0000001e, 0x00000000, 0x00040047, 0x00000017, 0x0000000b, 0x0000002b, 0x00040047, 0x00000028, 0x0000001e,
    0x00000000, 0x00040047, 0x00000029, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020,
    0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e,
    0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f,
    0x00000000, 0x00040020, 0x00000010, 0x00000001, 0x00000007, 0x0004003b, 0x00000010, 0x00000011, 0x00000001, 0x0004002b,
    0x00000008, 0x00000012, 0x00000000, 0x00040020, 0x00000013, 0x00000001, 0x00000006, 0x00040020, 0x00000016, 0x00000001,
    0x0000000e, 0x0004003b, 0x00000016, 0x00000017, 0x00000001, 0x0004002b, 0x00000006, 0x0000001a, 0x3f000000, 0x0004002b,
    0x00000008, 0x0000001f, 0x00000002, 0x0004002b, 0x00000008, 0x00000022, 0x00000003, 0x00040020, 0x00000026, 0x00000003,
    0x00000007, 0x0004003b, 0x00000026, 0x00000028, 0x00000003, 0x0004003b, 0x00000010, 0x00000029, 0x00000001, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x00000013, 0x00000014, 0x00000011,
    0x00000012, 0x0004003d, 0x00000006, 0x00000015, 0x00000014, 0x0004003d, 0x0000000e, 0x00000018, 0x00000017, 0x0004006f,
    0x00000006, 0x00000019, 0x00000018, 0x00050085, 0x00000006, 0x0000001b, 0x00000019, 0x0000001a, 0x00050081, 0x00000006,
    0x0000001c, 0x00000015, 0x0000001b, 0x00050041, 0x00000013, 0x0000001d, 0x00000011, 0x00000009, 0x0004003d, 0x00000006,
    0x0000001e, 0x0000001d, 0x00050041, 0x00000013, 0x00000020, 0x00000011, 0x0000001f, 0x0004003d, 0x00000006, 0x00000021,
    0x00000020, 0x00050041, 0x00000013, 0x00000023, 0x00000011, 0x00000022, 0x0004003d, 0x00000006, 0x00000024, 0x00000023,
    0x00070050, 0x00000007, 0x00000025, 0x0000001c, 0x0000001e, 0x00000021, 0x00000024, 0x00050041, 0x00000026, 0x00000027,
    0x0000000d, 0x0000000f, 0x0003003e, 0x00000027, 0x00000025, 0x0004003d, 0x00000007, 0x0000002a, 0x00000029, 0x0003003e,
    0x00000028, 0x0000002a, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const VB2_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004, 0x6e69616d,
    0x00000000, 0x00000009, 0x0000000b, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000,
    0x00040047, 0x0000000b, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007,
    0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000007, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
    0x00000007, 0x0000000c, 0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const CODEBASE_FULL160_CS_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x00020011, 0x0000000b, 0x00020011,
    0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
    0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000e, 0x00060010, 0x00000004, 0x00000011, 0x00000001,
    0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x00000006, 0x00000004, 0x00030047, 0x0000000c, 0x00000002, 0x00050048,
    0x0000000c, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000c, 0x00000001, 0x00000023, 0x00000088, 0x00030047,
    0x0000001e, 0x00000002, 0x00050048, 0x0000001e, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000040, 0x00000000, 0x00040015, 0x00000009, 0x00000020, 0x00000000,
    0x0004002b, 0x00000009, 0x0000000a, 0x00000020, 0x0004001c, 0x0000000b, 0x00000009, 0x0000000a, 0x0004001e, 0x0000000c,
    0x0000000b, 0x00000006, 0x00040020, 0x0000000d, 0x00000009, 0x0000000c, 0x0004003b, 0x0000000d, 0x0000000e, 0x00000009,
    0x00040015, 0x0000000f, 0x00000020, 0x00000001, 0x0004002b, 0x0000000f, 0x00000010, 0x00000000, 0x00040020, 0x00000011,
    0x00000009, 0x00000009, 0x0004002b, 0x0000000f, 0x00000015, 0x00000001, 0x0004002b, 0x0000000f, 0x00000019, 0x00000020,
    0x00030027, 0x0000001d, 0x000014e5, 0x0003001e, 0x0000001e, 0x00000006, 0x00040020, 0x0000001d, 0x000014e5, 0x0000001e,
    0x00040020, 0x00000021, 0x00000009, 0x00000006, 0x00040020, 0x00000024, 0x000014e5, 0x00000006, 0x0004002b, 0x00000009,
    0x00000029, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00060041,
    0x00000011, 0x00000012, 0x0000000e, 0x00000010, 0x00000010, 0x0004003d, 0x00000009, 0x00000013, 0x00000012, 0x00040071,
    0x00000006, 0x00000014, 0x00000013, 0x00060041, 0x00000011, 0x00000016, 0x0000000e, 0x00000010, 0x00000015, 0x0004003d,
    0x00000009, 0x00000017, 0x00000016, 0x00040071, 0x00000006, 0x00000018, 0x00000017, 0x000500c4, 0x00000006, 0x0000001a,
    0x00000018, 0x00000019, 0x000500c5, 0x00000006, 0x0000001b, 0x00000014, 0x0000001a, 0x00040078, 0x0000001d, 0x0000001f,
    0x0000001b, 0x00050041, 0x00000021, 0x00000022, 0x0000000e, 0x00000029, 0x0004003d, 0x00000006, 0x00000023, 0x00000022,
    0x00050041, 0x00000024, 0x00000025, 0x0000001f, 0x00000010, 0x0005003e, 0x00000025, 0x00000023, 0x00000002, 0x00000008,
    0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const CODEBASE_TAIL128_CS_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002c, 0x00000000, 0x00020011, 0x00000001, 0x00020011, 0x0000000b, 0x00020011,
    0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
    0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000e, 0x00000022, 0x00060010, 0x00000004, 0x00000011,
    0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x00000006, 0x00000004, 0x00030047, 0x0000000c, 0x00000002,
    0x00050048, 0x0000000c, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000001e, 0x00000002, 0x00050048, 0x0000001e,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000020, 0x00000002, 0x00050048, 0x00000020, 0x00000000, 0x00000023,
    0x00000008, 0x00040047, 0x00000022, 0x00000021, 0x00000000, 0x00040047, 0x00000022, 0x00000022, 0x00000001, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000040, 0x00000000, 0x00040015, 0x00000009,
    0x00000020, 0x00000000, 0x0004002b, 0x00000009, 0x0000000a, 0x00000020, 0x0004001c, 0x0000000b, 0x00000009, 0x0000000a,
    0x0003001e, 0x0000000c, 0x0000000b, 0x00040020, 0x0000000d, 0x00000009, 0x0000000c, 0x0004003b, 0x0000000d, 0x0000000e,
    0x00000009, 0x00040015, 0x0000000f, 0x00000020, 0x00000001, 0x0004002b, 0x0000000f, 0x00000010, 0x00000000, 0x00040020,
    0x00000011, 0x00000009, 0x00000009, 0x0004002b, 0x0000000f, 0x00000015, 0x00000001, 0x0004002b, 0x0000000f, 0x00000019,
    0x00000020, 0x00030027, 0x0000001d, 0x000014e5, 0x0003001e, 0x0000001e, 0x00000006, 0x00040020, 0x0000001d, 0x000014e5,
    0x0000001e, 0x0003001e, 0x00000020, 0x00000006, 0x00040020, 0x00000021, 0x00000002, 0x00000020, 0x0004003b, 0x00000021,
    0x00000022, 0x00000002, 0x00040020, 0x00000023, 0x00000002, 0x00000006, 0x00040020, 0x00000026, 0x000014e5, 0x00000006,
    0x0004002b, 0x00000009, 0x0000002b, 0x00000000, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00060041, 0x00000011, 0x00000012, 0x0000000e, 0x00000010, 0x00000010, 0x0004003d, 0x00000009, 0x00000013,
    0x00000012, 0x00040071, 0x00000006, 0x00000014, 0x00000013, 0x00060041, 0x00000011, 0x00000016, 0x0000000e, 0x00000010,
    0x00000015, 0x0004003d, 0x00000009, 0x00000017, 0x00000016, 0x00040071, 0x00000006, 0x00000018, 0x00000017, 0x000500c4,
    0x00000006, 0x0000001a, 0x00000018, 0x00000019, 0x000500c5, 0x00000006, 0x0000001b, 0x00000014, 0x0000001a, 0x00040078,
    0x0000001d, 0x0000001f, 0x0000001b, 0x00050041, 0x00000023, 0x00000024, 0x00000022, 0x0000002b, 0x0004003d, 0x00000006,
    0x00000025, 0x00000024, 0x00050041, 0x00000026, 0x00000027, 0x0000001f, 0x00000010, 0x0005003e, 0x00000027, 0x00000025,
    0x00000002, 0x00000008, 0x000100fd, 0x00010038,
];

fn stage_input(words: &[u32], tag: u8) -> ShaderStageInput {
    ShaderStageInput::new(
        words.to_vec(),
        vk_pipelines::SpecKeyDigest::from_bytes([tag; 32]),
        false,
    )
}

fn copy_rtv_to_buf(rec: &mut CommandRecorder, rtv_id: ResourceId, buf_id: ResourceId, va: u64, w: u32, h: u32) {
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: buf_id,
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(va),
                dxgi_format: 28,
                width: w,
                height: h,
                depth: 1,
                row_pitch: w * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: rtv_id,
            subresource_index: 0,
            shape: TextureShape {
                dxgi_format: 28,
                width: u64::from(w),
                height: h,
                depth_or_array: 1,
                mip_levels: 1,
                is_volume: false,
            },
        },
        src_box: None,
    })
    .unwrap();
}

#[test]
fn vvl_unbound_vb_binds_zero_page_and_recovers_on_real_vb_rebind() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let layout = UnifiedPipelineLayout::new(
        Arc::clone(&env.device),
        BindlessConfig::from_capabilities(env.device.caps()),
        PipelineLayoutMode::Auto,
    )
    .unwrap();
    let telemetry = PipelineCacheTelemetry::new();
    let mut desc = GraphicsPsoDesc {
        vertex_shader: Some(stage_input(VB2_VS_SPIRV, 1)),
        fragment_shader: Some(stage_input(VB2_FS_SPIRV, 2)),
        rendering: RenderingFormats {
            color_formats: smallvec::smallvec![vk::Format::R8G8B8A8_UNORM],
            ..RenderingFormats::default()
        },
        blend_attachments: smallvec::smallvec![ColorBlendAttachment::default()],
        ..GraphicsPsoDesc::default()
    };
    desc.rasterizer.cull_mode = vk::CullModeFlags::NONE;
    desc.vertex_input = VertexInputDesc {
        bindings: smallvec::smallvec![
            vk::VertexInputBindingDescription {
                binding: 0,
                stride: 16,
                input_rate: vk::VertexInputRate::VERTEX,
            },
            vk::VertexInputBindingDescription {
                binding: 1,
                stride: 16,
                input_rate: vk::VertexInputRate::VERTEX,
            },
        ],
        attributes: smallvec::smallvec![
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
        ],
        binding_divisors: Default::default(),
        use_dynamic_vertex_input: false,
    };
    let compiled = build_monolithic_graphics_pipeline(
        Arc::clone(&env.device),
        &layout,
        &desc,
        None,
        &telemetry,
    )
    .unwrap();
    assert_eq!(compiled.vertex_binding_mask(), 0b11);

    let mut ctx = ReplayContext::new(Arc::clone(&env.device), layout.tier(), Some(&layout)).unwrap();
    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 4, 4, 1, vk::SampleCountFlags::TYPE_1);
    let pos_verts: [[f32; 4]; 3] = [[-1.0, -1.0, 0.5, 1.0], [3.0, -1.0, 0.5, 1.0], [-1.0, 3.0, 0.5, 1.0]];
    let pos_bytes: Vec<u8> = pos_verts.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
    let (mut vb0, vb0_b) = make_host_bda_buffer(Arc::clone(&env.device), pos_bytes.len() as u64, 0x10_0000);
    vb0.write_bytes(0, &pos_bytes).unwrap();
    let green_verts: [[f32; 4]; 3] = [[0.0, 1.0, 0.0, 1.0]; 3];
    let green_bytes: Vec<u8> = green_verts.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
    let (mut vb1, vb1_b) = make_host_bda_buffer(Arc::clone(&env.device), green_bytes.len() as u64, 0x11_0000);
    vb1.write_bytes(0, &green_bytes).unwrap();
    let (rb_zero, rb_zero_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x20_0000);
    let (rb_green, rb_green_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x21_0000);
    let (rb_null, rb_null_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x22_0000);

    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), vb0_b);
    resources.insert_buffer(ResourceId(3), vb1_b);
    resources.insert_buffer(ResourceId(4), rb_zero_b);
    resources.insert_buffer(ResourceId(5), rb_green_b);
    resources.insert_buffer(ResourceId(6), rb_null_b);
    resources.insert_pipeline(
        PipelineId(1),
        ReplayPipelineEntry::from_compiled(&compiled, None, None, false, false, &layout),
    );

    let rtv = RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.clear_render_target(rtv, [1.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 }]).unwrap();
    rec.set_scissors(&[ScissorRect { left: 0, top: 0, right: 4, bottom: 4 }]).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    // Draw 1: ONLY bind slot 0; slot 1 is completely unbound -> zero-page buffer writes [0,0,0,0]!
    rec.set_vertex_buffers(0, &[VertexBufferView { va: GpuVa(0x10_0000), size_bytes: pos_bytes.len() as u32, stride_bytes: 16 }]).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    copy_rtv_to_buf(&mut rec, ResourceId(1), ResourceId(4), 0x20_0000, 4, 4);

    // Draw 2: Bind real green VB to slot 1 -> framebuffer becomes [0, 255, 0, 255]!
    rec.set_vertex_buffers(1, &[VertexBufferView { va: GpuVa(0x11_0000), size_bytes: green_bytes.len() as u32, stride_bytes: 16 }]).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    copy_rtv_to_buf(&mut rec, ResourceId(1), ResourceId(5), 0x21_0000, 4, 4);

    // Draw 3: Explicitly unbind slot 1 with GpuVa::NULL -> zero-page rebinds -> [0,0,0,0]!
    rec.set_vertex_buffers(1, &[VertexBufferView { va: GpuVa::NULL, size_bytes: 0, stride_bytes: 0 }]).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    copy_rtv_to_buf(&mut rec, ResourceId(1), ResourceId(6), 0x22_0000, 4, 4);

    let list = rec.close().unwrap();
    let cmd = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(layout.tier());
    // SAFETY: `cmd` is recording on Direct queue family.
    let segs = unsafe { replay.replay_list_into_raw_cmd(&mut ctx, cmd.cmd, QueueRole::Direct, &mut resources, &list).unwrap() };
    cmd.end();
    env.submit_and_wait(cmd.cmd);
    drop(segs);

    assert_eq!(&rb_zero.read_bytes(0, 4).unwrap()[..], &[0, 0, 0, 0], "unbound slot 1 reads zero-page");
    assert_eq!(&rb_green.read_bytes(0, 4).unwrap()[..], &[0, 255, 0, 255], "bound slot 1 reads green");
    assert_eq!(&rb_null.read_bytes(0, 4).unwrap()[..], &[0, 0, 0, 0], "null-VA slot 1 falls back to zero-page");
    env.assert_zero_vvl_errors("pass2c unbound VB zero-page");
}

#[test]
fn vvl_separate_front_and_back_stencil_ref_evaluates_faces_independently() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let layout = UnifiedPipelineLayout::new(
        Arc::clone(&env.device),
        BindlessConfig::from_capabilities(env.device.caps()),
        PipelineLayoutMode::Auto,
    )
    .unwrap();
    let telemetry = PipelineCacheTelemetry::new();
    let ds_img = TestImage::new_depth_stencil(Arc::clone(&env.device), 4, 4);
    let eq_face = StencilOpState {
        fail_op: vk::StencilOp::KEEP,
        pass_op: vk::StencilOp::KEEP,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::EQUAL,
        compare_mask: 0xFF,
        write_mask: 0x00,
        reference: 0,
    };
    let desc = GraphicsPsoDesc {
        vertex_shader: Some(stage_input(TEST_VB_VS_SPIRV, 3)),
        fragment_shader: Some(stage_input(TEST_COLOR_FS_SPIRV, 4)),
        rendering: RenderingFormats {
            color_formats: smallvec::smallvec![vk::Format::R8G8B8A8_UNORM],
            depth_format: ds_img.format,
            stencil_format: ds_img.format,
            view_mask: 0,
            read_only_dsv: false,
        },
        blend_attachments: smallvec::smallvec![ColorBlendAttachment::default()],
        rasterizer: RasterizerState {
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            ..RasterizerState::default()
        },
        depth_stencil: DepthStencilState {
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::ALWAYS,
            depth_bounds_test_enable: false,
            stencil_test_enable: true,
            front: eq_face,
            back: eq_face,
        },
        vertex_input: VertexInputDesc {
            bindings: smallvec::smallvec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: 16,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            attributes: smallvec::smallvec![vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            }],
            binding_divisors: Default::default(),
            use_dynamic_vertex_input: false,
        },
        ..GraphicsPsoDesc::default()
    };
    let compiled = build_monolithic_graphics_pipeline(
        Arc::clone(&env.device),
        &layout,
        &desc,
        None,
        &telemetry,
    )
    .unwrap();

    // Two fullscreen triangles with OPPOSITE winding (one front-facing, one back-facing):
    // With negative-height viewport Y-flip, (-1,-1)->(-1,3)->(3,-1) is CW in framebuffer space
    // (front-facing for `FrontFace::CLOCKWISE`), and (-1,-1)->(3,-1)->(-1,3) is CCW (back-facing).
    let verts: [[f32; 4]; 6] = [
        // Front-facing triangle (verts 0..3)
        [-1.0, -1.0, 0.5, 1.0],
        [-1.0, 3.0, 0.5, 1.0],
        [3.0, -1.0, 0.5, 1.0],
        // Back-facing triangle (verts 3..6)
        [-1.0, -1.0, 0.5, 1.0],
        [3.0, -1.0, 0.5, 1.0],
        [-1.0, 3.0, 0.5, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
    let (mut vb, vb_b) = make_host_bda_buffer(Arc::clone(&env.device), vb_bytes.len() as u64, 0x10_0000);
    vb.write_bytes(0, &vb_bytes).unwrap();
    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 4, 4, 1, vk::SampleCountFlags::TYPE_1);
    let (rb_after_front, rb1_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x20_0000);
    let (rb_after_back_pass, rb2_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x21_0000);

    let mut ctx = ReplayContext::new(Arc::clone(&env.device), layout.tier(), Some(&layout)).unwrap();
    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_image(ResourceId(2), ds_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(ds_img.view_binding(ResourceId(2)));
    resources.insert_buffer(ResourceId(3), vb_b);
    resources.insert_buffer(ResourceId(4), rb1_b);
    resources.insert_buffer(ResourceId(5), rb2_b);
    resources.insert_pipeline(
        PipelineId(1),
        ReplayPipelineEntry::from_compiled(&compiled, None, None, false, false, &layout),
    );

    let rtv = RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv = DepthStencilView {
        resource: ResourceId(2),
        base_va: GpuVa(0),
        dxgi_format: 20,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags::default(),
    };
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&[rtv], Some(dsv)).unwrap();
    rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.clear_depth_stencil(
        dsv,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: true,
        },
        1.0,
        0x55,
        &[],
    )
    .unwrap();
    rec.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 4.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 }]).unwrap();
    rec.set_scissors(&[ScissorRect { left: 0, top: 0, right: 4, bottom: 4 }]).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_vertex_buffers(0, &[VertexBufferView { va: GpuVa(0x10_0000), size_bytes: vb_bytes.len() as u32, stride_bytes: 16 }]).unwrap();

    // Front ref = 0x55 (matches clear!), Back ref = 0xAA (mismatches clear!).
    rec.set_front_and_back_stencil_ref(0x55, 0xAA).unwrap();
    // Draw front-facing RED -> MUST PASS!
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()]).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    // Draw back-facing GREEN -> MUST FAIL stencil (0x55 != 0xAA), preserving RED!
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()]).unwrap();
    rec.draw(3, 1, 3, 0).unwrap();
    copy_rtv_to_buf(&mut rec, ResourceId(1), ResourceId(4), 0x20_0000, 4, 4);

    // Now swap: Front ref = 0x11 (fails), Back ref = 0x55 (matches clear!).
    rec.set_front_and_back_stencil_ref(0x11, 0x55).unwrap();
    // Draw back-facing BLUE -> MUST PASS!
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()]).unwrap();
    rec.draw(3, 1, 3, 0).unwrap();
    copy_rtv_to_buf(&mut rec, ResourceId(1), ResourceId(5), 0x21_0000, 4, 4);

    let list = rec.close().unwrap();
    let cmd = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(layout.tier());
    // SAFETY: `cmd` is recording on Direct queue family.
    let segs = unsafe { replay.replay_list_into_raw_cmd(&mut ctx, cmd.cmd, QueueRole::Direct, &mut resources, &list).unwrap() };
    cmd.end();
    env.submit_and_wait(cmd.cmd);
    drop(segs);

    assert_eq!(&rb_after_front.read_bytes(0, 4).unwrap()[..], &[255, 0, 0, 255], "front ref passed & back ref rejected");
    assert_eq!(&rb_after_back_pass.read_bytes(0, 4).unwrap()[..], &[0, 0, 255, 255], "updated back ref passed");
    env.assert_zero_vvl_errors("pass2c separate front/back stencil ref");
}

#[test]
fn vvl_per_pipeline_code_base_both_layout_tiers() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let telemetry = PipelineCacheTelemetry::new();
    for mode in [PipelineLayoutMode::Auto, PipelineLayoutMode::ForceTailUbo128] {
        let layout = UnifiedPipelineLayout::new(
            Arc::clone(&env.device),
            BindlessConfig::from_capabilities(env.device.caps()),
            mode,
        )
        .unwrap();
        let spv_to_use = match layout.tier() {
            vk_backend::PipelineLayoutTier::Full160 => CODEBASE_FULL160_CS_SPIRV,
            vk_backend::PipelineLayoutTier::TailUbo128 { .. } => CODEBASE_TAIL128_CS_SPIRV,
        };
        let pso1 = build_compute_pipeline(
            Arc::clone(&env.device),
            &layout,
            &ComputePsoDesc {
                shader: stage_input(spv_to_use, 10),
                spec_params: None,
                side_effects: Default::default(),
            },
            None,
            &telemetry,
        )
        .unwrap();
        let pso2 = build_compute_pipeline(
            Arc::clone(&env.device),
            &layout,
            &ComputePsoDesc {
                shader: stage_input(spv_to_use, 20),
                spec_params: None,
                side_effects: Default::default(),
            },
            None,
            &telemetry,
        )
        .unwrap();

        let (out1, out1_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x30_0000);
        let (out2, out2_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x31_0000);
        let mut ctx = ReplayContext::new(Arc::clone(&env.device), layout.tier(), Some(&layout)).unwrap();
        let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
        resources.code_base = 0; // Global code_base is 0; each PSO supplies its own!
        resources.insert_buffer(ResourceId(1), out1_b);
        resources.insert_buffer(ResourceId(2), out2_b);

        let mut e1 = ReplayPipelineEntry::from_compiled(&pso1, None, None, false, false, &layout);
        e1.code_base = 0x0001_2345_6789_0000;
        let mut e2 = ReplayPipelineEntry::from_compiled(&pso2, None, None, false, false, &layout);
        e2.code_base = 0x0009_8765_4321_0000;
        resources.insert_pipeline(PipelineId(10), e1);
        resources.insert_pipeline(PipelineId(20), e2);

        let mut rec = CommandRecorder::new(CommandListType::Direct);
        let a1 = out1.device_address();
        rec.set_compute_pipeline(PipelineId(10)).unwrap();
        rec.set_root_data(PipelineBindPoint::Compute, 0, &[a1 as u32, (a1 >> 32) as u32]).unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        let a2 = out2.device_address();
        rec.set_compute_pipeline(PipelineId(20)).unwrap();
        rec.set_root_data(PipelineBindPoint::Compute, 0, &[a2 as u32, (a2 >> 32) as u32]).unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        let list = rec.close().unwrap();

        let cmd = TestCmdBuffer::begin(Arc::clone(&env.device));
        let mut replay = ReplayRecorder::new(layout.tier());
        // SAFETY: `cmd` is recording on Direct queue family.
        let segs = unsafe { replay.replay_list_into_raw_cmd(&mut ctx, cmd.cmd, QueueRole::Direct, &mut resources, &list).unwrap() };
        cmd.end();
        env.submit_and_wait(cmd.cmd);
        drop(segs);

        let v1 = u64::from_le_bytes(out1.read_bytes(0, 8).unwrap().try_into().unwrap());
        let v2 = u64::from_le_bytes(out2.read_bytes(0, 8).unwrap().try_into().unwrap());
        assert_eq!(v1, e1.code_base, "PSO 10 code_base mismatch for {mode:?}");
        assert_eq!(v2, e2.code_base, "PSO 20 code_base mismatch for {mode:?}");
    }
    env.assert_zero_vvl_errors("pass2c per-pipeline code_base");
}

#[test]
fn vvl_interleaved_compute_graphics_compute_preserves_code_base_and_root_dwords() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let telemetry = PipelineCacheTelemetry::new();
    for mode in [PipelineLayoutMode::Auto, PipelineLayoutMode::ForceTailUbo128] {
        let layout = UnifiedPipelineLayout::new(
            Arc::clone(&env.device),
            BindlessConfig::from_capabilities(env.device.caps()),
            mode,
        )
        .unwrap();
        let cs_spv = match layout.tier() {
            vk_backend::PipelineLayoutTier::Full160 => CODEBASE_FULL160_CS_SPIRV,
            vk_backend::PipelineLayoutTier::TailUbo128 { .. } => CODEBASE_TAIL128_CS_SPIRV,
        };
        let cmp_pso = build_compute_pipeline(
            Arc::clone(&env.device),
            &layout,
            &ComputePsoDesc {
                shader: stage_input(cs_spv, 40),
                spec_params: None,
                side_effects: Default::default(),
            },
            None,
            &telemetry,
        )
        .unwrap();
        let mut gfx_desc = GraphicsPsoDesc {
            vertex_shader: Some(stage_input(TEST_VB_VS_SPIRV, 41)),
            fragment_shader: Some(stage_input(TEST_COLOR_FS_SPIRV, 42)),
            rendering: RenderingFormats {
                color_formats: smallvec::smallvec![vk::Format::R8G8B8A8_UNORM],
                ..RenderingFormats::default()
            },
            blend_attachments: smallvec::smallvec![ColorBlendAttachment::default()],
            vertex_input: VertexInputDesc {
                bindings: smallvec::smallvec![vk::VertexInputBindingDescription {
                    binding: 0,
                    stride: 16,
                    input_rate: vk::VertexInputRate::VERTEX,
                }],
                attributes: smallvec::smallvec![vk::VertexInputAttributeDescription {
                    location: 0,
                    binding: 0,
                    format: vk::Format::R32G32B32A32_SFLOAT,
                    offset: 0,
                }],
                binding_divisors: Default::default(),
                use_dynamic_vertex_input: false,
            },
            ..GraphicsPsoDesc::default()
        };
        gfx_desc.rasterizer.cull_mode = vk::CullModeFlags::NONE;
        let gfx_pso = build_monolithic_graphics_pipeline(
            Arc::clone(&env.device),
            &layout,
            &gfx_desc,
            None,
            &telemetry,
        )
        .unwrap();

        let (mut out_buf, out_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x40_0000);
        let (snap1_buf, snap1_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x41_0000);
        let (mut zero_buf, zero_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x42_0000);
        out_buf.write_bytes(0, &[0u8; 16]).unwrap();
        zero_buf.write_bytes(0, &[0u8; 16]).unwrap();
        let (mut vb_buf, vb_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x43_0000);
        let verts: [[f32; 4]; 3] = [
            [-1.0, -1.0, 0.0, 1.0],
            [3.0, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ];
        let mut vb_bytes = Vec::with_capacity(48);
        for v in verts {
            for f in v {
                vb_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        vb_buf.write_bytes(0, &vb_bytes).unwrap();
        let rt_img =
            TestImage::new_color(Arc::clone(&env.device), 4, 4, 1, vk::SampleCountFlags::TYPE_1);

        let mut ctx =
            ReplayContext::new(Arc::clone(&env.device), layout.tier(), Some(&layout)).unwrap();
        let mut resources =
            ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
        resources.insert_buffer(ResourceId(1), out_b);
        resources.insert_buffer(ResourceId(2), snap1_b);
        resources.insert_buffer(ResourceId(3), zero_b);
        resources.insert_buffer(ResourceId(4), vb_b);
        resources.insert_image(
            ResourceId(5),
            rt_img.binding(),
            vk::ImageLayout::UNDEFINED,
        );
        resources.insert_view(rt_img.view_binding(ResourceId(5)));

        let mut cmp_entry =
            ReplayPipelineEntry::from_compiled(&cmp_pso, None, None, false, false, &layout);
        cmp_entry.code_base = 0x0001_2345_6789_0000;
        let mut gfx_entry =
            ReplayPipelineEntry::from_compiled(&gfx_pso, None, None, false, false, &layout);
        gfx_entry.code_base = 0x0009_DEAD_BEEF_0000;
        resources.insert_pipeline(PipelineId(40), cmp_entry);
        resources.insert_pipeline(PipelineId(41), gfx_entry);

        let rtv = RenderTargetView {
            resource: ResourceId(5),
            base_va: GpuVa(0),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        let out_bda = out_buf.device_address();
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        // 1. Dispatch #1 with compute PSO 40 & compute root dwords `[out_bda_lo, out_bda_hi]`.
        rec.set_compute_pipeline(PipelineId(40)).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Compute,
            0,
            &[out_bda as u32, (out_bda >> 32) as u32],
        )
        .unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        // Snapshot Dispatch #1 output and zero `out_buf` before the interleaved Graphics Draw.
        rec.resource_barriers(&[vk_cmd_ir::ResourceBarrier::Transition {
            resource: ResourceId(1),
            subresource: u32::MAX,
            before: vk_cmd_ir::ResourceStates::UNORDERED_ACCESS,
            after: vk_cmd_ir::ResourceStates::COPY_SOURCE,
        }])
        .unwrap();
        rec.copy_buffer_region(GpuVa(0x41_0000), GpuVa(0x40_0000), 16)
            .unwrap();
        rec.resource_barriers(&[vk_cmd_ir::ResourceBarrier::Transition {
            resource: ResourceId(1),
            subresource: u32::MAX,
            before: vk_cmd_ir::ResourceStates::COPY_SOURCE,
            after: vk_cmd_ir::ResourceStates::COPY_DEST,
        }])
        .unwrap();
        rec.copy_buffer_region(GpuVa(0x40_0000), GpuVa(0x42_0000), 16)
            .unwrap();
        rec.resource_barriers(&[vk_cmd_ir::ResourceBarrier::Transition {
            resource: ResourceId(1),
            subresource: u32::MAX,
            before: vk_cmd_ir::ResourceStates::COPY_DEST,
            after: vk_cmd_ir::ResourceStates::UNORDERED_ACCESS,
        }])
        .unwrap();
        // 2. Interleaved Graphics Draw with different `code_base` and different root dwords
        //    (overwrites shared command-buffer push-constant storage!).
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
        rec.set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 4.0,
            height: 4.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
        rec.set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }])
        .unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList)
            .unwrap();
        rec.set_graphics_pipeline(PipelineId(41)).unwrap();
        rec.set_vertex_buffers(
            0,
            &[VertexBufferView {
                va: GpuVa(0x43_0000),
                size_bytes: 48,
                stride_bytes: 16,
            }],
        )
        .unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[
                1.0f32.to_bits(),
                0.5f32.to_bits(),
                0.25f32.to_bits(),
                1.0f32.to_bits(),
            ],
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        // 3. Dispatch #2 with UNCHANGED compute pipeline & UNCHANGED compute root dwords!
        //    Must re-emit `vkCmdPushConstants` so Compute gets its own `out_bda` & `code_base`.
        rec.dispatch(1, 1, 1).unwrap();
        let list = rec.close().unwrap();

        let cmd = TestCmdBuffer::begin(Arc::clone(&env.device));
        let mut replay = ReplayRecorder::new(layout.tier());
        // SAFETY: `cmd` is recording on Direct queue family.
        let segs = unsafe {
            replay
                .replay_list_into_raw_cmd(&mut ctx, cmd.cmd, QueueRole::Direct, &mut resources, &list)
                .unwrap()
        };
        cmd.end();
        env.submit_and_wait(cmd.cmd);
        drop(segs);

        let v1 = u64::from_le_bytes(snap1_buf.read_bytes(0, 8).unwrap().try_into().unwrap());
        let v2 = u64::from_le_bytes(out_buf.read_bytes(0, 8).unwrap().try_into().unwrap());
        assert_eq!(v1, cmp_entry.code_base, "Dispatch #1 code_base mismatch for {mode:?}");
        assert_eq!(
            v2, cmp_entry.code_base,
            "Dispatch #2 after interleaved Graphics Draw must preserve Compute root dwords & code_base for {mode:?}"
        );
    }
    env.assert_zero_vvl_errors("pass2c interleaved compute/graphics/compute push constants");
}

#[test]
fn vvl_vertex_attribute_divisor_and_maintenance5_index_buffer2() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    assert!(
        env.device.caps().vertex_attribute_divisor,
        "Raphael must support vertex_attribute_divisor"
    );
    let layout = UnifiedPipelineLayout::new(
        Arc::clone(&env.device),
        BindlessConfig::from_capabilities(env.device.caps()),
        PipelineLayoutMode::Auto,
    )
    .unwrap();
    let telemetry = PipelineCacheTelemetry::new();

    let mut desc = GraphicsPsoDesc {
        vertex_shader: Some(stage_input(VB2_VS_SPIRV, 30)),
        fragment_shader: Some(stage_input(VB2_FS_SPIRV, 31)),
        rendering: RenderingFormats {
            color_formats: smallvec::smallvec![vk::Format::R8G8B8A8_UNORM],
            ..RenderingFormats::default()
        },
        blend_attachments: smallvec::smallvec![ColorBlendAttachment::default()],
        ..GraphicsPsoDesc::default()
    };
    desc.rasterizer.cull_mode = vk::CullModeFlags::NONE;
    desc.vertex_input = VertexInputDesc {
        bindings: smallvec::smallvec![
            vk::VertexInputBindingDescription {
                binding: 0,
                stride: 16,
                input_rate: vk::VertexInputRate::VERTEX,
            },
            vk::VertexInputBindingDescription {
                binding: 1,
                stride: 16,
                input_rate: vk::VertexInputRate::INSTANCE,
            },
        ],
        attributes: smallvec::smallvec![
            vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
            vk::VertexInputAttributeDescription {
                location: 1,
                binding: 1,
                format: vk::Format::R32G32B32A32_SFLOAT,
                offset: 0,
            },
        ],
        binding_divisors: smallvec::smallvec![vk::VertexInputBindingDivisorDescriptionKHR {
            binding: 1,
            divisor: 2,
        }], // divisor = 2!
        use_dynamic_vertex_input: false,
    };
    let compiled = build_monolithic_graphics_pipeline(
        Arc::clone(&env.device),
        &layout,
        &desc,
        None,
        &telemetry,
    )
    .unwrap();

    // Quad covering x in [-1.0, -0.5] (1/4 width); 4 instances shift by +0.5 each -> full 8x4 RT!
    let quad_verts: [[f32; 4]; 4] = [
        [-1.0, -1.0, 0.5, 1.0],
        [-0.5, -1.0, 0.5, 1.0],
        [-1.0, 1.0, 0.5, 1.0],
        [-0.5, 1.0, 0.5, 1.0],
    ];
    let quad_bytes: Vec<u8> = quad_verts.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();
    let indices: [u16; 6] = [0, 1, 2, 2, 1, 3];
    let idx_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    // 2 instance colors with divisor=2 across 4 instances: [RED, RED, BLUE, BLUE]!
    let inst_colors: [[f32; 4]; 2] = [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
    let col_bytes: Vec<u8> = inst_colors.iter().flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes())).collect();

    let (mut vb0, vb0_b) = make_host_bda_buffer(Arc::clone(&env.device), quad_bytes.len() as u64, 0x10_0000);
    vb0.write_bytes(0, &quad_bytes).unwrap();
    let (mut vb1, vb1_b) = make_host_bda_buffer(Arc::clone(&env.device), col_bytes.len() as u64, 0x11_0000);
    vb1.write_bytes(0, &col_bytes).unwrap();
    let (mut ib, ib_b) = make_host_bda_buffer(Arc::clone(&env.device), idx_bytes.len() as u64, 0x12_0000);
    ib.write_bytes(0, &idx_bytes).unwrap();

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 4, 1, vk::SampleCountFlags::TYPE_1);
    let (rb, rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 4 * 4, 0x20_0000);

    let mut ctx = ReplayContext::new(Arc::clone(&env.device), layout.tier(), Some(&layout)).unwrap();
    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), vb0_b);
    resources.insert_buffer(ResourceId(3), vb1_b);
    resources.insert_buffer(ResourceId(4), ib_b);
    resources.insert_buffer(ResourceId(5), rb_b);
    resources.insert_pipeline(
        PipelineId(1),
        ReplayPipelineEntry::from_compiled(&compiled, None, None, false, false, &layout),
    );

    let rtv = RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 8.0, height: 4.0, min_depth: 0.0, max_depth: 1.0 }]).unwrap();
    rec.set_scissors(&[ScissorRect { left: 0, top: 0, right: 8, bottom: 4 }]).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_index_buffer(IndexBufferView {
        va: GpuVa(0x12_0000),
        size_bytes: idx_bytes.len() as u32,
        format: IndexFormat::U16,
    })
    .unwrap();
    rec.set_vertex_buffers(
        0,
        &[
            VertexBufferView { va: GpuVa(0x10_0000), size_bytes: quad_bytes.len() as u32, stride_bytes: 16 },
            VertexBufferView { va: GpuVa(0x11_0000), size_bytes: col_bytes.len() as u32, stride_bytes: 16 },
        ],
    )
    .unwrap();
    rec.draw_indexed(6, 4, 0, 0, 0).unwrap();
    copy_rtv_to_buf(&mut rec, ResourceId(1), ResourceId(5), 0x20_0000, 8, 4);

    let list = rec.close().unwrap();
    let cmd = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(layout.tier());
    // SAFETY: `cmd` is recording on Direct queue family.
    let segs = unsafe { replay.replay_list_into_raw_cmd(&mut ctx, cmd.cmd, QueueRole::Direct, &mut resources, &list).unwrap() };
    cmd.end();
    env.submit_and_wait(cmd.cmd);
    drop(segs);

    let pixels = rb.read_bytes(0, 8 * 4 * 4).unwrap();
    // Row 2: x=0..4 (instances 0 & 1) MUST be RED; x=4..8 (instances 2 & 3) MUST be BLUE!
    let px = |x: usize, y: usize| -> [u8; 4] {
        let off = (y * 8 + x) * 4;
        pixels[off..off + 4].try_into().unwrap()
    };
    assert_eq!(px(1, 2), [255, 0, 0, 255], "instance 0 must sample color[0] RED");
    assert_eq!(px(3, 2), [255, 0, 0, 255], "instance 1 (divisor=2) must still sample color[0] RED");
    assert_eq!(px(5, 2), [0, 0, 255, 255], "instance 2 (divisor=2) must advance to color[1] BLUE");
    assert_eq!(px(7, 2), [0, 0, 255, 255], "instance 3 (divisor=2) must sample color[1] BLUE");
    env.assert_zero_vvl_errors("pass2c vertex attribute divisor + maintenance5 index buffer 2");
}

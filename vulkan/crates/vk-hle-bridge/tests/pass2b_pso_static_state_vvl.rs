//! Clean-room VVL + SyncVal GPU tests for Pass 2 Slice 2B (Part 1):
//! Proves static PSO fixed-function state (`depth_test`, `depth_write`, `depth_compare_op`,
//! alpha blending `SRC_ALPHA`/`ONE_MINUS_SRC_ALPHA`, back-face culling `CULL_MODE_BACK` +
//! `FRONT_FACE_CLOCKWISE` with negative-height viewport, color write mask `R|A`) and
//! multi-viewport (`count = 2` via `VIEWPORT_WITH_COUNT` / `SCISSOR_WITH_COUNT`) are honored
//! directly on GPU draw readback with 0 VVL/SyncVal errors.

use std::time::Duration;

use ash::vk;
use vk_backend::{DeviceSelection, QueueRole, SurfaceMode, ValidationMode, VulkanInstance};
use vk_cmd_ir::{
    ClearDepthStencilFlags, CommandListType, CommandRecorder, CopyTextureRegionDesc,
    DepthStencilView, DepthStencilViewFlags, GpuVa, PipelineBindPoint, PipelineId,
    PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, Viewport,
};
use vk_d3d12x::{
    D3d12HeapProperties, D3d12ResourceDesc, DxgiSampleDesc, ResourceCreationHook,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_pipelines::{
    ColorBlendAttachment, CompilePriority, DepthStencilState, GraphicsPsoDesc, LookupResult,
    RasterizerState, RenderingFormats, ShaderStageInput,
};
use vk_scheduler::WaitSet;
use vk_spv_ir::SpecKeyDigest;

fn spec_digest(tag: &str) -> SpecKeyDigest {
    SpecKeyDigest::from_bytes(*blake3::hash(tag.as_bytes()).as_bytes())
}

/// Fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers, clean-room).
#[rustfmt::skip]
const FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047,
    0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a,
    0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
    0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b,
    0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012,
    0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b,
    0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e,
    0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
    0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020,
    0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e,
    0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b, 0x00000006, 0x00000023,
    0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003,
    0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d,
    0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022,
    0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

/// Push-constant `vec4 color` fragment shader (offset 0..16, SPIR-V 1.5, clean-room).
#[rustfmt::skip]
const COLOR_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008,
    0x00000009, 0x00000003, 0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000009,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009,
    0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011,
    0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
];

/// Specializes `FS_TRI_VS_SPIRV` with a constant `z` NDC depth and either D3D12 clockwise
/// (`(-1,-1), (-1,3), (3,-1)`) or counter-clockwise (`(-1,-1), (3,-1), (-1,3)`) vertex order.
fn make_fs_tri_vs(z: f32, clockwise_d3d: bool) -> Vec<u32> {
    let mut words = FS_TRI_VS_SPIRV.to_vec();
    let mut patched_z = false;
    let mut patched_order = false;
    for i in 5..words.len() {
        // OpConstant %f32 %23 0.0 -> replace literal z.
        if i + 3 < words.len()
            && words[i] == 0x0004002b
            && words[i + 1] == 0x00000006
            && words[i + 2] == 0x00000023
        {
            words[i + 3] = z.to_bits();
            patched_z = true;
        }
        // OpConstantComposite %arr %12 %14 %16 %17 -> swap %16 and %17 for CW in D3D12 NDC.
        if i + 5 < words.len()
            && words[i] == 0x0006002c
            && words[i + 2] == 0x00000012
            && words[i + 3] == 0x0000000e
        {
            if clockwise_d3d {
                words[i + 4] = 0x00000011;
                words[i + 5] = 0x00000010;
            } else {
                words[i + 4] = 0x00000010;
                words[i + 5] = 0x00000011;
            }
            patched_order = true;
        }
    }
    assert!(patched_z && patched_order, "expected VS constants present");
    words
}

fn boot_vvl_host() -> VulkanRuntimeHost {
    let cfg = RuntimeConfig {
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        ..RuntimeConfig::default()
    };
    VulkanRuntimeHost::new_headless(cfg).expect("VulkanRuntimeHost::new_headless with VVL")
}

fn assert_zero_vvl(instance: &VulkanInstance, ctx: &str) {
    let n = instance.validation_error_count();
    assert_eq!(
        n,
        0,
        "expected 0 VVL/SyncVal errors during {ctx}, got {n}: {:?}",
        instance.validation_errors()
    );
}

fn compile_and_register(host: &VulkanRuntimeHost, id: PipelineId, desc: GraphicsPsoDesc) {
    let pso = match host
        .pipeline_library()
        .get_or_enqueue_graphics(desc, CompilePriority::Foreground)
    {
        LookupResult::Ready(p) => p,
        LookupResult::Pending(t) => t.wait().expect("compile graphics PSO"),
        LookupResult::Failed(e) => panic!("graphics PSO build failed: {e}"),
    };
    let dyn_stride = pso.uses_dynamic_vertex_stride();
    host.submitter()
        .register_compiled_pipeline(id, pso, false, dyn_stride, false);
}

fn color_dwords(c: [f32; 4]) -> [u32; 4] {
    [
        c[0].to_bits(),
        c[1].to_bits(),
        c[2].to_bits(),
        c[3].to_bits(),
    ]
}

fn readback_pixel_0(
    host: &VulkanRuntimeHost,
    rtv_id: ResourceId,
    rb_id: ResourceId,
    rb_va: GpuVa,
    width: u32,
    height: u32,
    rec: &mut CommandRecorder,
) -> [u8; 4] {
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: rb_id,
            footprint: TextureSubresourceFootprint {
                buffer_va: rb_va,
                dxgi_format: 28,
                width,
                height,
                depth: 1,
                row_pitch: width * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: rtv_id,
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, u64::from(width), height, 1),
        },
        src_box: None,
    })
    .unwrap();
    let list = rec.close().expect("close list");
    let receipts = host
        .submitter()
        .enqueue_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[], None)
        .expect("enqueue_recorded_list");
    for r in receipts {
        let out = r.wait().expect("dispatch receipt");
        assert!(
            host.scheduler_handle()
                .wait_ticket(out.ticket, Duration::from_secs(10))
                .expect("wait_ticket")
        );
    }
    let bytes = host
        .submitter()
        .read_buffer_bytes(rb_id, 0, 4)
        .expect("read_buffer_bytes");
    [bytes[0], bytes[1], bytes[2], bytes[3]]
}

#[test]
fn pass2b_static_pso_depth_blend_cull_write_mask_and_multi_viewport_vvl() {
    let host = boot_vvl_host();
    let sub = host.submitter();

    const W: u32 = 16;
    const H: u32 = 16;
    let rtv_id = ResourceId(101);
    let dsv_id = ResourceId(102);
    let rb_id = ResourceId(103);
    let rb_va = GpuVa(0x6000_0000);

    sub.create_render_target_texture(rtv_id, W, H, vk::Format::R8G8B8A8_UNORM, 28)
        .expect("create RTV");
    let dsv_desc = D3d12ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: u64::from(W),
        height: H,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 20, // DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 2, // ALLOW_DEPTH_STENCIL
    };
    sub.on_create_resource(
        dsv_id,
        &dsv_desc,
        &D3d12HeapProperties::default(),
        0,
        GpuVa(0),
        0,
        false,
    )
    .expect("create DSV");
    sub.create_host_bda_buffer(rb_id, u64::from(W * H * 4), rb_va)
        .expect("create readback buffer");

    let fs_input = ShaderStageInput::new(COLOR_FS_SPIRV.to_vec(), spec_digest("pass2b-fs"), false);
    let vs_near = ShaderStageInput::new(make_fs_tri_vs(0.2, true), spec_digest("pass2b-vs-near"), false);
    let vs_far = ShaderStageInput::new(make_fs_tri_vs(0.8, true), spec_digest("pass2b-vs-far"), false);
    let vs_cw = ShaderStageInput::new(make_fs_tri_vs(0.5, true), spec_digest("pass2b-vs-cw"), false);
    let vs_ccw = ShaderStageInput::new(make_fs_tri_vs(0.5, false), spec_digest("pass2b-vs-ccw"), false);

    // 1. Depth test LESS + depth write enabled (near z=0.2 RED, then far z=0.8 GREEN -> RED wins!).
    let pso_depth_near = PipelineId(201);
    let pso_depth_far = PipelineId(202);
    let depth_rendering = RenderingFormats {
        color_formats: vec![vk::Format::R8G8B8A8_UNORM].into(),
        depth_format: vk::Format::D32_SFLOAT_S8_UINT,
        stencil_format: vk::Format::D32_SFLOAT_S8_UINT,
        ..RenderingFormats::default()
    };
    let depth_state = DepthStencilState {
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_op: vk::CompareOp::LESS,
        ..DepthStencilState::default()
    };
    compile_and_register(
        &host,
        pso_depth_near,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_near),
            fragment_shader: Some(fs_input.clone()),
            depth_stencil: depth_state,
            rendering: depth_rendering.clone(),
            ..GraphicsPsoDesc::default()
        },
    );
    compile_and_register(
        &host,
        pso_depth_far,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_far),
            fragment_shader: Some(fs_input.clone()),
            depth_stencil: depth_state,
            rendering: depth_rendering,
            ..GraphicsPsoDesc::default()
        },
    );

    let rtv = RenderTargetView {
        resource: rtv_id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv = DepthStencilView {
        resource: dsv_id,
        base_va: GpuVa(0),
        dxgi_format: 20,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags::default(),
    };
    let vp_full = Viewport {
        x: 0.0,
        y: 0.0,
        width: W as f32,
        height: H as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let sc_full = ScissorRect {
        left: 0,
        top: 0,
        right: W as i32,
        bottom: H as i32,
    };

    {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
        rec.clear_depth_stencil(
            dsv,
            ClearDepthStencilFlags {
                clear_depth: true,
                clear_stencil: true,
            },
            1.0,
            0,
            &[],
        )
        .unwrap();
        rec.set_render_targets(&[rtv], Some(dsv)).unwrap();
        rec.set_viewports(&[vp_full]).unwrap();
        rec.set_scissors(&[sc_full]).unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        // Draw near RED (z=0.2)
        rec.set_graphics_pipeline(pso_depth_near).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([1.0, 0.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        // Draw far GREEN (z=0.8) — must be rejected by static PSO depth test LESS!
        rec.set_graphics_pipeline(pso_depth_far).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([0.0, 1.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        let px = readback_pixel_0(&host, rtv_id, rb_id, rb_va, W, H, &mut rec);
        assert_eq!(
            px,
            [255, 0, 0, 255],
            "static PSO depth test LESS must keep near RED triangle over far GREEN triangle"
        );
    }

    // 2. Alpha blending (SRC_ALPHA / ONE_MINUS_SRC_ALPHA) over BLUE background.
    let color_rendering = RenderingFormats {
        color_formats: vec![vk::Format::R8G8B8A8_UNORM].into(),
        ..RenderingFormats::default()
    };
    let pso_blend = PipelineId(203);
    compile_and_register(
        &host,
        pso_blend,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_cw.clone()),
            fragment_shader: Some(fs_input.clone()),
            blend_attachments: vec![ColorBlendAttachment {
                blend_enable: true,
                src_color_blend_factor: vk::BlendFactor::SRC_ALPHA,
                dst_color_blend_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                color_blend_op: vk::BlendOp::ADD,
                src_alpha_blend_factor: vk::BlendFactor::ONE,
                dst_alpha_blend_factor: vk::BlendFactor::ZERO,
                alpha_blend_op: vk::BlendOp::ADD,
                color_write_mask: vk::ColorComponentFlags::RGBA,
            }]
            .into(),
            rendering: color_rendering.clone(),
            ..GraphicsPsoDesc::default()
        },
    );
    {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv, [0.0, 0.0, 1.0, 1.0], &[]).unwrap();
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.set_viewports(&[vp_full]).unwrap();
        rec.set_scissors(&[sc_full]).unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_blend).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([1.0, 0.0, 0.0, 0.5]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        let px = readback_pixel_0(&host, rtv_id, rb_id, rb_va, W, H, &mut rec);
        assert!(
            (126..=130).contains(&px[0]) && px[1] == 0 && (126..=130).contains(&px[2]),
            "static PSO alpha blend expected ~(128, 0, 128), got {px:?}"
        );
    }

    // 3. Back-face culling (`CULL_MODE_BACK` + `FRONT_FACE_CLOCKWISE` with negative-height Y-flip).
    let pso_cull_cw = PipelineId(204);
    let pso_cull_ccw = PipelineId(205);
    let cull_rast = RasterizerState {
        cull_mode: vk::CullModeFlags::BACK,
        front_face: vk::FrontFace::CLOCKWISE,
        ..RasterizerState::default()
    };
    compile_and_register(
        &host,
        pso_cull_cw,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_cw.clone()),
            fragment_shader: Some(fs_input.clone()),
            rasterizer: cull_rast,
            rendering: color_rendering.clone(),
            ..GraphicsPsoDesc::default()
        },
    );
    compile_and_register(
        &host,
        pso_cull_ccw,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_ccw),
            fragment_shader: Some(fs_input.clone()),
            rasterizer: cull_rast,
            rendering: color_rendering.clone(),
            ..GraphicsPsoDesc::default()
        },
    );
    {
        // CCW triangle must be culled (BLUE clear survives).
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv, [0.0, 0.0, 1.0, 1.0], &[]).unwrap();
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.set_viewports(&[vp_full]).unwrap();
        rec.set_scissors(&[sc_full]).unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_cull_ccw).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([1.0, 0.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        let px_culled = readback_pixel_0(&host, rtv_id, rb_id, rb_va, W, H, &mut rec);
        assert_eq!(
            px_culled,
            [0, 0, 255, 255],
            "back-facing CCW triangle must be culled by static PSO CULL_MODE_BACK + CLOCKWISE"
        );

        // CW triangle must pass culling and render GREEN.
        let mut rec2 = CommandRecorder::new(CommandListType::Direct);
        rec2.set_render_targets(&[rtv], None).unwrap();
        rec2.set_viewports(&[vp_full]).unwrap();
        rec2.set_scissors(&[sc_full]).unwrap();
        rec2.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec2.set_graphics_pipeline(pso_cull_cw).unwrap();
        rec2.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([0.0, 1.0, 0.0, 1.0]))
            .unwrap();
        rec2.draw(3, 1, 0, 0).unwrap();
        let px_front = readback_pixel_0(&host, rtv_id, rb_id, rb_va, W, H, &mut rec2);
        assert_eq!(
            px_front,
            [0, 255, 0, 255],
            "front-facing CW triangle must survive static PSO CULL_MODE_BACK + CLOCKWISE"
        );
    }

    // 4. Color write mask (`R | A` only — G and B channels preserved from clear).
    let pso_mask = PipelineId(206);
    compile_and_register(
        &host,
        pso_mask,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_cw),
            fragment_shader: Some(fs_input),
            blend_attachments: vec![ColorBlendAttachment {
                color_write_mask: vk::ColorComponentFlags::R | vk::ColorComponentFlags::A,
                ..ColorBlendAttachment::default()
            }]
            .into(),
            rendering: color_rendering,
            ..GraphicsPsoDesc::default()
        },
    );
    {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv, [0.0, 200.0 / 255.0, 150.0 / 255.0, 1.0], &[])
            .unwrap();
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.set_viewports(&[vp_full]).unwrap();
        rec.set_scissors(&[sc_full]).unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_mask).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([1.0, 0.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        let px = readback_pixel_0(&host, rtv_id, rb_id, rb_va, W, H, &mut rec);
        assert!(
            px[0] == 255
                && (199..=201).contains(&px[1])
                && (149..=151).contains(&px[2])
                && px[3] == 255,
            "static PSO color write mask R|A must preserve G~200 and B~150, got {px:?}"
        );
    }

    // 5. Multi-viewport (`count = 2` via VIEWPORT_WITH_COUNT / SCISSOR_WITH_COUNT) -> 0 VVL errors!
    if host.device().caps().multi_viewport {
        let vp_left = Viewport {
            x: 0.0,
            y: 0.0,
            width: (W / 2) as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let vp_right = Viewport {
            x: (W / 2) as f32,
            y: 0.0,
            width: (W / 2) as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc_left = ScissorRect {
            left: 0,
            top: 0,
            right: (W / 2) as i32,
            bottom: H as i32,
        };
        let sc_right = ScissorRect {
            left: (W / 2) as i32,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.set_viewports(&[vp_left, vp_right]).unwrap();
        rec.set_scissors(&[sc_left, sc_right]).unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_cull_cw).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([1.0, 1.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        let px = readback_pixel_0(&host, rtv_id, rb_id, rb_va, W, H, &mut rec);
        assert_eq!(px, [255, 255, 0, 255], "multi-viewport draw on viewport 0");
    }

    assert_zero_vvl(
        host.instance(),
        "pass2b_static_pso_depth_blend_cull_write_mask_and_multi_viewport_vvl",
    );
}

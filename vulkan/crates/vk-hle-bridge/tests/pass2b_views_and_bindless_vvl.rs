//! Clean-room VVL + SyncVal GPU tests for Pass 2 Slice 2B (Part 2):
//! - (a) Cached on-demand attachment `VkImageView`s: mipmapped RTV (`mip_slice = 1`, `mip_levels = 3`,
//!   `VUID-06070`), combined depth-stencil attachment with `STENCIL_BIT` (`D24S8`/`D32S8`,
//!   `VUID-06129`) + live stencil test, and sRGB mutable view (`R8G8B8A8_TYPELESS` -> `R8G8B8A8_SRGB`).
//! - (b) Bindless Set 0 index-0 fallback read/write via a compiled RDNA2 compute shader + non-2D
//!   `kind` bits (`1D`, `2DArray`, `Cube`, `3D`) verified against `vk-shader-compiler`'s
//!   `mimg_dim_info().dim_tag_bit` and per-`T#` image view creation (`mip`/`layer` subrange, sRGB,
//!   swizzle, `minLod`) with 0 VVL/SyncVal errors.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{
    DeviceSelection, ImageDimension, QueueRole, SurfaceMode, ValidationMode, VulkanInstance,
};
use vk_cmd_ir::{
    ClearDepthStencilFlags, CommandListType, CommandRecorder, CopyTextureRegionDesc,
    DepthStencilView, DepthStencilViewFlags, GpuVa, PipelineBindPoint, PipelineId,
    PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, Viewport,
};
use vk_d3d12x::{
    D3d12HeapProperties, D3d12ResourceDesc, DescriptorHook, DescriptorUpdate, DxgiSampleDesc,
    ResourceCreationHook,
};
use vk_hle_bridge::bindless_descriptors::bindless_kind_bits;
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_pipelines::{
    CompilePriority, ComputePsoDesc, DepthStencilState, GraphicsPsoDesc, LookupResult,
    PsoSideEffects, RenderingFormats, ShaderStageInput, StencilOpState, target_caps_from_device,
};
use vk_rdna_decode::{
    DecodedProgram, Encoding, MachineInst, MemFlags, NO_EXT, Opcode, Operand,
};
use vk_scheduler::WaitSet;
use vk_shader_compiler::compile_program;
use vk_spv_ir::{ShaderStage, SpecKeyDigest, WaveSize};
use vk_textures::{FormatSupport, Gfx10ImageType, has_tsharp_index, tsharp_index_of, tsharp_kind_of};

fn spec_digest(tag: &str) -> SpecKeyDigest {
    SpecKeyDigest::from_bytes(*blake3::hash(tag.as_bytes()).as_bytes())
}

fn tex_desc(
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    flags: u32,
) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension,
        alignment: 0,
        width,
        height,
        depth_or_array_size,
        mip_levels,
        format,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags,
    }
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

fn compile_graphics(host: &VulkanRuntimeHost, id: PipelineId, desc: GraphicsPsoDesc) {
    let pso = match host
        .pipeline_library()
        .get_or_enqueue_graphics(desc, CompilePriority::Foreground)
    {
        LookupResult::Ready(p) => p,
        LookupResult::Pending(t) => t.wait().expect("compile graphics PSO"),
        LookupResult::Failed(e) => panic!("graphics PSO failed: {e}"),
    };
    let dyn_stride = pso.uses_dynamic_vertex_stride();
    host.submitter()
        .register_compiled_pipeline(id, pso, false, dyn_stride, false);
}

fn submit_and_wait(host: &VulkanRuntimeHost, list: Arc<vk_cmd_ir::RecordedCommandList>) {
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
}

fn color_dwords(c: [f32; 4]) -> [u32; 4] {
    [
        c[0].to_bits(),
        c[1].to_bits(),
        c[2].to_bits(),
        c[3].to_bits(),
    ]
}

/// Encodes a clean-room GFX10 `T#` (`SQ_IMG_RSRC_WORD0..7`) for testing per-T# view creation.
#[allow(clippy::too_many_arguments)]
fn encode_tsharp(
    addr: u64,
    gfx10_fmt: u32,
    img_type: Gfx10ImageType,
    width: u32,
    height: u32,
    depth: u32,
    first_mip: u32,
    last_mip: u32,
    resource_mips: u32,
    first_layer: u32,
    last_layer: u32,
    dst_sel: [u8; 4],
    min_lod: f32,
) -> [u32; 8] {
    let addr_256 = addr >> 8;
    let w = width.saturating_sub(1);
    let h = height.saturating_sub(1);
    let min_lod_48 = ((min_lod.max(0.0) * 256.0).round() as u32).min(0xFFF);
    let w0 = addr_256 as u32;
    let w1 = ((addr_256 >> 32) as u32 & 0xFF)
        | (min_lod_48 << 8)
        | ((gfx10_fmt & 0x1FF) << 20)
        | ((w & 0x3) << 30);
    let w2 = ((w >> 2) & 0xFFF) | ((h & 0x3FFF) << 14);
    let sel_bits = u32::from(dst_sel[0])
        | (u32::from(dst_sel[1]) << 3)
        | (u32::from(dst_sel[2]) << 6)
        | (u32::from(dst_sel[3]) << 9);
    let w3 = sel_bits
        | ((first_mip & 0xF) << 12)
        | ((last_mip & 0xF) << 16)
        | ((img_type as u32) << 28);
    let w4 = match img_type {
        Gfx10ImageType::Image3d => depth.saturating_sub(1) & 0x1FFF,
        _ => (last_layer & 0x1FFF) | ((first_layer & 0x1FFF) << 16),
    };
    let w5 = (resource_mips.saturating_sub(1) & 0xF) << 4;
    [w0, w1, w2, w3, w4, w5, 0, 0]
}

#[test]
fn pass2b_attachment_mip_dsv_stencil_and_srgb_mutable_views_vvl() {
    let host = boot_vvl_host();
    let sub = host.submitter();

    // Resolve the actual DSV Vulkan format chosen by the device for D24_UNORM_S8_UINT (45).
    // SAFETY: `physical_device` belongs to `instance`.
    let fmt_support = unsafe {
        FormatSupport::probe(
            host.device().instance().raw(),
            host.device().physical_device(),
            host.device().caps(),
        )
    };
    let dsv_vk_fmt = if fmt_support.d24_unorm_s8_uint {
        vk::Format::D24_UNORM_S8_UINT
    } else {
        vk::Format::D32_SFLOAT_S8_UINT
    };

    // 1. Create 32x32 3-mip RTV, 32x32 D24S8 DSV, 16x16 R8G8B8A8_TYPELESS RTV, and readback buffer.
    let mip_rtv_id = ResourceId(301);
    let dsv_id = ResourceId(302);
    let srgb_rtv_id = ResourceId(303);
    let rb_id = ResourceId(304);
    let rb_va = GpuVa(0x6100_0000);

    sub.on_create_resource(
        mip_rtv_id,
        &D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 1,
            mip_levels: 3,
            format: 28, // R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1, // ALLOW_RENDER_TARGET
        },
        &D3d12HeapProperties::default(),
        0,
        GpuVa(0),
        0,
        false,
    )
    .expect("create 3-mip RTV");

    sub.on_create_resource(
        dsv_id,
        &D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 45, // D24_UNORM_S8_UINT -> D32_SFLOAT_S8_UINT on RADV
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 2, // ALLOW_DEPTH_STENCIL
        },
        &D3d12HeapProperties::default(),
        0,
        GpuVa(0),
        0,
        false,
    )
    .expect("create D24S8/D32S8 DSV");

    sub.on_create_resource(
        srgb_rtv_id,
        &D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 27, // R8G8B8A8_TYPELESS (mutable UNORM + SRGB!)
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1,
        },
        &D3d12HeapProperties::default(),
        0,
        GpuVa(0),
        0,
        false,
    )
    .expect("create R8G8B8A8_TYPELESS RTV");

    sub.create_host_bda_buffer(rb_id, 32 * 32 * 4, rb_va)
        .expect("create readback buffer");

    let vs_in = ShaderStageInput::new(FS_TRI_VS_SPIRV.to_vec(), spec_digest("pass2b-v2-vs"), false);
    let fs_in = ShaderStageInput::new(COLOR_FS_SPIRV.to_vec(), spec_digest("pass2b-v2-fs"), false);

    // PSO A: plain UNORM for mip 1 draw.
    let pso_unorm = PipelineId(310);
    compile_graphics(
        &host,
        pso_unorm,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_in.clone()),
            fragment_shader: Some(fs_in.clone()),
            rendering: RenderingFormats {
                color_formats: vec![vk::Format::R8G8B8A8_UNORM].into(),
                ..RenderingFormats::default()
            },
            ..GraphicsPsoDesc::default()
        },
    );

    // PSO B1: stencil write ALWAYS -> REPLACE; PSO B2: stencil test EQUAL.
    let pso_stencil_write = PipelineId(311);
    let pso_stencil_eq = PipelineId(312);
    let ds_rendering = RenderingFormats {
        color_formats: vec![vk::Format::R8G8B8A8_UNORM].into(),
        depth_format: dsv_vk_fmt,
        stencil_format: dsv_vk_fmt,
        ..RenderingFormats::default()
    };
    let st_write = StencilOpState {
        fail_op: vk::StencilOp::KEEP,
        pass_op: vk::StencilOp::REPLACE,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::ALWAYS,
        compare_mask: 0xFF,
        write_mask: 0xFF,
        reference: 0,
    };
    let st_eq = StencilOpState {
        fail_op: vk::StencilOp::KEEP,
        pass_op: vk::StencilOp::KEEP,
        depth_fail_op: vk::StencilOp::KEEP,
        compare_op: vk::CompareOp::EQUAL,
        compare_mask: 0xFF,
        write_mask: 0x00,
        reference: 0,
    };
    compile_graphics(
        &host,
        pso_stencil_write,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_in.clone()),
            fragment_shader: Some(fs_in.clone()),
            depth_stencil: DepthStencilState {
                stencil_test_enable: true,
                front: st_write,
                back: st_write,
                ..DepthStencilState::default()
            },
            rendering: ds_rendering.clone(),
            ..GraphicsPsoDesc::default()
        },
    );
    compile_graphics(
        &host,
        pso_stencil_eq,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_in.clone()),
            fragment_shader: Some(fs_in.clone()),
            depth_stencil: DepthStencilState {
                stencil_test_enable: true,
                front: st_eq,
                back: st_eq,
                ..DepthStencilState::default()
            },
            rendering: ds_rendering,
            ..GraphicsPsoDesc::default()
        },
    );

    // PSO C: R8G8B8A8_SRGB output.
    let pso_srgb = PipelineId(313);
    compile_graphics(
        &host,
        pso_srgb,
        GraphicsPsoDesc {
            vertex_shader: Some(vs_in),
            fragment_shader: Some(fs_in),
            rendering: RenderingFormats {
                color_formats: vec![vk::Format::R8G8B8A8_SRGB].into(),
                ..RenderingFormats::default()
            },
            ..GraphicsPsoDesc::default()
        },
    );

    // (a1) Draw GREEN into mip_slice = 1 (16x16) of 3-mip RTV (exercises VUID-06070 fix!).
    {
        let rtv_mip1 = RenderTargetView {
            resource: mip_rtv_id,
            base_va: GpuVa(0),
            dxgi_format: 28,
            mip_slice: 1,
            first_array_slice: 0,
            array_size: 1,
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv_mip1, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
        rec.set_render_targets(&[rtv_mip1], None).unwrap();
        rec.set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
        rec.set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        }])
        .unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_unorm).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([0.0, 1.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        rec.copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: rb_va,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    row_pitch: 16 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: mip_rtv_id,
                subresource_index: 1,
                shape: TextureShape::flat_2d(28, 32, 32, 3),
            },
            src_box: None,
        })
        .unwrap();
        submit_and_wait(&host, rec.close().unwrap());
        let px = sub.read_buffer_bytes(rb_id, 0, 4).unwrap();
        assert_eq!(px, vec![0, 255, 0, 255], "mip_slice=1 RTV draw readback");
    }

    // (a2) Depth-stencil attachment with STENCIL_BIT (`VUID-06129` clean!) + live stencil ref test.
    {
        let rtv_mip0 = RenderTargetView {
            resource: mip_rtv_id,
            base_va: GpuVa(0),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        let dsv = DepthStencilView {
            resource: dsv_id,
            base_va: GpuVa(0),
            dxgi_format: 45,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            flags: DepthStencilViewFlags::default(),
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv_mip0, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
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
        rec.set_render_targets(&[rtv_mip0], Some(dsv)).unwrap();
        rec.set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 32.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
        rec.set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 32,
            bottom: 32,
        }])
        .unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        // Write stencil = 0x5A with BLACK color.
        rec.set_graphics_pipeline(pso_stencil_write).unwrap();
        rec.set_stencil_ref(0x5A).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([0.0, 0.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        // Draw RED where stencil == 0x5A (passes).
        rec.set_graphics_pipeline(pso_stencil_eq).unwrap();
        rec.set_stencil_ref(0x5A).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([1.0, 0.0, 0.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        // Draw BLUE where stencil == 0x11 (fails!).
        rec.set_stencil_ref(0x11).unwrap();
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &color_dwords([0.0, 0.0, 1.0, 1.0]))
            .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        rec.copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: rb_va,
                    dxgi_format: 28,
                    width: 32,
                    height: 32,
                    depth: 1,
                    row_pitch: 32 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: mip_rtv_id,
                subresource_index: 0,
                shape: TextureShape::flat_2d(28, 32, 32, 3),
            },
            src_box: None,
        })
        .unwrap();
        submit_and_wait(&host, rec.close().unwrap());
        let px = sub.read_buffer_bytes(rb_id, 0, 4).unwrap();
        assert_eq!(
            px,
            vec![255, 0, 0, 255],
            "stencil EQUAL 0x5A must pass RED and reject BLUE 0x11"
        );
    }

    // (a3) sRGB mutable RTV view (`R8G8B8A8_TYPELESS` -> `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB = 29`).
    {
        let rtv_srgb = RenderTargetView {
            resource: srgb_rtv_id,
            base_va: GpuVa(0),
            dxgi_format: 29, // R8G8B8A8_UNORM_SRGB
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv_srgb, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
        rec.set_render_targets(&[rtv_srgb], None).unwrap();
        rec.set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
        rec.set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        }])
        .unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_srgb).unwrap();
        // Linear (0.5, 0.25, 0.0, 1.0) -> sRGB (~188, ~137, 0, 255).
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &color_dwords([0.5, 0.25, 0.0, 1.0]),
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        rec.copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: rb_va,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    row_pitch: 16 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: srgb_rtv_id,
                subresource_index: 0,
                shape: TextureShape::flat_2d(28, 16, 16, 1),
            },
            src_box: None,
        })
        .unwrap();
        submit_and_wait(&host, rec.close().unwrap());
        let px = sub.read_buffer_bytes(rb_id, 0, 4).unwrap();
        assert!(
            (186..=190).contains(&px[0])
                && (135..=139).contains(&px[1])
                && px[2] == 0
                && px[3] == 255,
            "sRGB mutable RTV view must encode linear (0.5, 0.25, 0, 1) -> ~(188, 137, 0, 255), got {px:?}"
        );
    }

    // (a4) 3D texture (8x8x8, 2 mips) rendered as a 2DArray RTV slice view at mip_slice = 1
    // (mip-1 depth = 4, requesting array_size = 8 -> clamped to 4 for VUID-02724 & level_count = 1
    // for VUID-04972 via `VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`, 0 VVL errors!).
    {
        let rtv_3d_id = ResourceId(305);
        sub.on_create_resource(
            rtv_3d_id,
            &tex_desc(4, 8, 8, 8, 2, 28, 1), // TEXTURE3D + ALLOW_RENDER_TARGET
            &D3d12HeapProperties::default(),
            0,
            GpuVa(0),
            0,
            false,
        )
        .expect("create 3D RTV");
        let rtv_3d_mip1 = RenderTargetView {
            resource: rtv_3d_id,
            base_va: GpuVa(0),
            dxgi_format: 28,
            mip_slice: 1,
            first_array_slice: 0,
            array_size: 8, // intentionally > mip-1 depth (4) to verify VUID-02724 clamping
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(rtv_3d_mip1, [0.25, 0.5, 0.75, 1.0], &[])
            .unwrap();
        rec.set_render_targets(&[rtv_3d_mip1], None).unwrap();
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
        rec.set_graphics_pipeline(pso_unorm).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &color_dwords([0.0, 0.5, 1.0, 1.0]),
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        submit_and_wait(&host, rec.close().unwrap());
    }

    assert_zero_vvl(
        host.instance(),
        "pass2b_attachment_mip_dsv_stencil_and_srgb_mutable_views_vvl",
    );
}

#[test]
fn pass2b_bindless_index0_fallback_and_non2d_kind_bits_vvl() {
    // 1. Cross-check every non-2D `bindless_kind_bits` against `vk-shader-compiler/src/lower/mimg_desc.rs::mimg_dim_info().dim_tag_bit`.
    // Contract table from `mimg_desc.rs:55-154`:
    // dim 0 (1D)->3, dim 1 (2D)->0, dim 2 (3D)->2, dim 3 (Cube)->1,
    // dim 4 (1DArray)->4, dim 5 (2DArray)->1, dim 6 (2DMs)->5, dim 7 (2DMsArray)->6.
    let cases = [
        (3u32, ImageDimension::Dim1d),        // SQ_RSRC_IMG_1D
        (0u32, ImageDimension::Dim2d),        // SQ_RSRC_IMG_2D
        (2u32, ImageDimension::Dim3d),        // SQ_RSRC_IMG_3D
        (1u32, ImageDimension::Dim2dArray),   // SQ_RSRC_IMG_CUBE / SQ_RSRC_IMG_2D_ARRAY
        (4u32, ImageDimension::Dim1dArray),   // SQ_RSRC_IMG_1D_ARRAY
        (5u32, ImageDimension::Dim2dMs),      // SQ_RSRC_IMG_2D_MSAA
        (6u32, ImageDimension::Dim2dMsArray), // SQ_RSRC_IMG_2D_MSAA_ARRAY
    ];
    for (dim_tag_bit, dim) in cases {
        assert_eq!(
            bindless_kind_bits(dim, false),
            1u32 << dim_tag_bit,
            "sampled kind mismatch for {dim:?}"
        );
        assert_eq!(
            bindless_kind_bits(dim, true),
            1u32 << (dim_tag_bit + 8),
            "storage kind mismatch for {dim:?}"
        );
    }

    let host = boot_vvl_host();
    let sub = host.submitter();
    let dm = host.descriptor_manager();

    // 2. Create live 1D, 2DArray (3 mips, 4 layers), Cube (6-layer square), and 3D resources and
    //    bind per-T# views (mip/layer subranges, sRGB mutable reinterpretation, swizzle, minLod).
    let id_1d = ResourceId(401);
    let id_2da = ResourceId(402);
    let id_cube = ResourceId(403);
    let id_3d = ResourceId(404);

    for (id, desc) in [
        (id_1d, tex_desc(2, 32, 1, 1, 2, 28, 0)),
        (id_2da, tex_desc(3, 16, 16, 4, 3, 27, 4)),
        (id_cube, tex_desc(3, 16, 16, 6, 2, 28, 0)),
        (id_3d, tex_desc(4, 8, 8, 8, 2, 28, 4)),
    ] {
        sub.on_create_resource(
            id,
            &desc,
            &D3d12HeapProperties::default(),
            0,
            GpuVa(0),
            0,
            false,
        )
        .expect("create non-2D texture");
    }

    // Bind 1D SRV (view_dim = 2), 2DArray sRGB SRV with mip 1..2 + layers 1..2 + BGRA swizzle + minLod=1.5,
    // Cube SRV (view_dim = 9), and 3D SRV (view_dim = 8) + 3D UAV.
    let w_1d = encode_tsharp(
        0x1000_0000,
        59, // R8G8B8A8_UNORM
        Gfx10ImageType::Image1d,
        32,
        1,
        1,
        0,
        1,
        2,
        0,
        0,
        [4, 5, 6, 7],
        0.0,
    );
    let tag_1d = dm
        .on_descriptor_write(DescriptorUpdate::Srv {
            dest_va: 0x100,
            resource_id: Some(id_1d),
            dxgi_format: 28,
            view_dimension: 2,
            is_buffer: false,
            words: w_1d,
            placed_desc: None,
        })
        .expect("1D SRV slot");
    let mut chk = w_1d;
    chk[6] = tag_1d;
    assert!(has_tsharp_index(&chk) && tsharp_index_of(&chk) > 0);
    assert_eq!(tsharp_kind_of(&chk), bindless_kind_bits(ImageDimension::Dim1d, false));

    let w_2da = encode_tsharp(
        0x2000_0000,
        62, // R8G8B8A8_SRGB
        Gfx10ImageType::Image2dArray,
        16,
        16,
        1,
        1,
        2,
        3,
        1,
        2,
        [6, 5, 4, 7], // BGRA custom swizzle
        1.5,
    );
    let tag_2da = dm
        .on_descriptor_write(DescriptorUpdate::Srv {
            dest_va: 0x120,
            resource_id: Some(id_2da),
            dxgi_format: 29, // R8G8B8A8_UNORM_SRGB on TYPELESS image
            view_dimension: 5,
            is_buffer: false,
            words: w_2da,
            placed_desc: None,
        })
        .expect("2DArray sRGB subrange SRV slot");
    let mut chk = w_2da;
    chk[6] = tag_2da;
    assert!(has_tsharp_index(&chk) && tsharp_index_of(&chk) > 0);
    assert_eq!(
        tsharp_kind_of(&chk),
        bindless_kind_bits(ImageDimension::Dim2dArray, false)
    );

    let w_cube = encode_tsharp(
        0x3000_0000,
        59,
        Gfx10ImageType::Cube,
        16,
        16,
        1,
        0,
        1,
        2,
        0,
        5,
        [4, 5, 6, 7],
        0.0,
    );
    let tag_cube = dm
        .on_descriptor_write(DescriptorUpdate::Srv {
            dest_va: 0x140,
            resource_id: Some(id_cube),
            dxgi_format: 28,
            view_dimension: 9, // TEXTURECUBE
            is_buffer: false,
            words: w_cube,
            placed_desc: None,
        })
        .expect("Cube SRV slot");
    let mut chk = w_cube;
    chk[6] = tag_cube;
    assert_eq!(
        tsharp_kind_of(&chk),
        bindless_kind_bits(ImageDimension::Dim2dArray, false)
    );

    let w_3d = encode_tsharp(
        0x4000_0000,
        59,
        Gfx10ImageType::Image3d,
        8,
        8,
        8,
        0,
        1,
        2,
        0,
        0,
        [4, 5, 6, 7],
        0.0,
    );
    let tag_3d_srv = dm
        .on_descriptor_write(DescriptorUpdate::Srv {
            dest_va: 0x160,
            resource_id: Some(id_3d),
            dxgi_format: 28,
            view_dimension: 8,
            is_buffer: false,
            words: w_3d,
            placed_desc: None,
        })
        .expect("3D SRV slot");
    let mut chk = w_3d;
    chk[6] = tag_3d_srv;
    assert_eq!(tsharp_kind_of(&chk), bindless_kind_bits(ImageDimension::Dim3d, false));

    let tag_3d_uav = dm
        .on_descriptor_write(DescriptorUpdate::Uav {
            dest_va: 0x180,
            resource_id: Some(id_3d),
            dxgi_format: 28,
            view_dimension: 8,
            is_buffer: false,
            words: w_3d,
        })
        .expect("3D UAV slot");
    let mut chk = w_3d;
    chk[6] = tag_3d_uav;
    assert_eq!(tsharp_kind_of(&chk), bindless_kind_bits(ImageDimension::Dim3d, true));

    // MUST-FIX #2 regression: R8G8B8A8_TYPELESS storage image requested with sRGB format (29)
    // as a UAV MUST fall back to storage-capable R8G8B8A8_UNORM without triggering VUID-02275!
    let tag_2da_srgb_uav = dm
        .on_descriptor_write(DescriptorUpdate::Uav {
            dest_va: 0x1A0,
            resource_id: Some(id_2da),
            dxgi_format: 29, // R8G8B8A8_UNORM_SRGB (does NOT support STORAGE_IMAGE)
            view_dimension: 5,
            is_buffer: false,
            words: w_2da,
        })
        .expect("2DArray sRGB UAV must cleanly fall back to storage-capable UNORM");
    let mut chk = w_2da;
    chk[6] = tag_2da_srgb_uav;
    assert!(has_tsharp_index(&chk) && tsharp_index_of(&chk) > 0);
    assert_eq!(
        tsharp_kind_of(&chk),
        bindless_kind_bits(ImageDimension::Dim2dArray, true)
    );

    // MUST-FIX #3 regression: Mipmapped 3D texture (8x8x8, 2 mips) receiving a 2DArray descriptor
    // request at base_mip_level = 1 MUST resolve to `Dim3d` (`TYPE_3D`, base_layer=0, count=1) so
    // `vkUpdateDescriptorSets` never violates `VUID-VkDescriptorImageInfo-imageView-06712`!
    let w_3d_as_2da_mip1 = encode_tsharp(
        0x4100_0000,
        59,
        Gfx10ImageType::Image2dArray,
        4,
        4,
        1,
        1, // base_mip = 1
        2, // intentionally > 1 level
        2,
        0,
        7, // intentionally 8 layers (> mip-1 depth 4!)
        [4, 5, 6, 7],
        0.0,
    );
    let tag_3d_2da_srv = dm
        .on_descriptor_write(DescriptorUpdate::Srv {
            dest_va: 0x1C0,
            resource_id: Some(id_3d),
            dxgi_format: 28,
            view_dimension: 5, // TEXTURE2DARRAY descriptor request on 3D image -> safe Dim3d
            is_buffer: false,
            words: w_3d_as_2da_mip1,
            placed_desc: None,
        })
        .expect("3D mip 1 SRV slot");
    let mut chk = w_3d_as_2da_mip1;
    chk[6] = tag_3d_2da_srv;
    assert!(has_tsharp_index(&chk) && tsharp_index_of(&chk) > 0);
    assert_eq!(
        tsharp_kind_of(&chk),
        bindless_kind_bits(ImageDimension::Dim3d, false)
    );
    let tag_3d_2da_uav = dm
        .on_descriptor_write(DescriptorUpdate::Uav {
            dest_va: 0x1E0,
            resource_id: Some(id_3d),
            dxgi_format: 28,
            view_dimension: 5, // TEXTURE2DARRAY UAV request on 3D image -> safe Dim3d
            is_buffer: false,
            words: w_3d_as_2da_mip1,
        })
        .expect("3D mip 1 UAV slot");
    let mut chk = w_3d_as_2da_mip1;
    chk[6] = tag_3d_2da_uav;
    assert!(has_tsharp_index(&chk) && tsharp_index_of(&chk) > 0);
    assert_eq!(
        tsharp_kind_of(&chk),
        bindless_kind_bits(ImageDimension::Dim3d, true)
    );

    // 3. Compile & execute a clean-room RDNA2 compute shader that issues `image_load` (2D & 2DArray)
    //    and `image_store` (2D) against an all-zero T# in `s[8:15]` (hitting Set 0 index-0 fallbacks!),
    //    then stores the loaded RGBA dwords to a BDA buffer pre-filled with 0xDEAD_BEEF.
    let prog = DecodedProgram {
        insts: vec![
            // v2 = 0, v3 = 0, v4 = 0 (coordinates + byte offset 0)
            MachineInst {
                pc: 0,
                len_bytes: 4,
                encoding: Encoding::Vop1,
                opcode: Opcode::VMovB32,
                dst: Operand::vgpr(2, 1),
                dst2: Operand::NONE,
                src: [Operand::inline_const(128), Operand::NONE, Operand::NONE, Operand::NONE],
                aux: 0,
                ext_idx: NO_EXT,
            },
            MachineInst {
                pc: 4,
                len_bytes: 4,
                encoding: Encoding::Vop1,
                opcode: Opcode::VMovB32,
                dst: Operand::vgpr(3, 1),
                dst2: Operand::NONE,
                src: [Operand::inline_const(128), Operand::NONE, Operand::NONE, Operand::NONE],
                aux: 0,
                ext_idx: NO_EXT,
            },
            MachineInst {
                pc: 8,
                len_bytes: 4,
                encoding: Encoding::Vop1,
                opcode: Opcode::VMovB32,
                dst: Operand::vgpr(4, 1),
                dst2: Operand::NONE,
                src: [Operand::inline_const(128), Operand::NONE, Operand::NONE, Operand::NONE],
                aux: 0,
                ext_idx: NO_EXT,
            },
            // image_load v[8:11], v[2:3], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D (dim=1)
            MachineInst {
                pc: 12,
                len_bytes: 8,
                encoding: Encoding::Mimg,
                opcode: Opcode::ImageLoad,
                dst: Operand::vgpr(8, 4),
                dst2: Operand::NONE,
                src: [Operand::vgpr(2, 2), Operand::sgpr(8, 8), Operand::NONE, Operand::NONE],
                aux: MemFlags {
                    dmask: 0xF,
                    dim: 1, // SQ_RSRC_IMG_2D
                    unorm: true,
                    ..MemFlags::default()
                }
                .to_aux(),
                ext_idx: NO_EXT,
            },
            // image_load v[12:15], v[2:4], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY (dim=5)
            MachineInst {
                pc: 20,
                len_bytes: 8,
                encoding: Encoding::Mimg,
                opcode: Opcode::ImageLoad,
                dst: Operand::vgpr(12, 4),
                dst2: Operand::NONE,
                src: [Operand::vgpr(2, 3), Operand::sgpr(8, 8), Operand::NONE, Operand::NONE],
                aux: MemFlags {
                    dmask: 0xF,
                    dim: 5, // SQ_RSRC_IMG_2D_ARRAY
                    unorm: true,
                    ..MemFlags::default()
                }
                .to_aux(),
                ext_idx: NO_EXT,
            },
            // image_store v[8:11], v[2:3], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D (index-0 storage fallback!)
            MachineInst {
                pc: 28,
                len_bytes: 8,
                encoding: Encoding::Mimg,
                opcode: Opcode::ImageStore,
                dst: Operand::NONE,
                dst2: Operand::NONE,
                src: [
                    Operand::vgpr(2, 2),
                    Operand::sgpr(8, 8),
                    Operand::vgpr(8, 4),
                    Operand::NONE,
                ],
                aux: MemFlags {
                    dmask: 0xF,
                    dim: 1,
                    unorm: true,
                    ..MemFlags::default()
                }
                .to_aux(),
                ext_idx: NO_EXT,
            },
            // global_store_dwordx4 v2, v[8:11], s[0:1] (`src[0]=vaddr, src[1]=vdata, src[2]=saddr`)
            MachineInst {
                pc: 36,
                len_bytes: 8,
                encoding: Encoding::Flat,
                opcode: Opcode::GlobalStoreDwordx4,
                dst: Operand::NONE,
                dst2: Operand::NONE,
                src: [
                    Operand::vgpr(2, 1),
                    Operand::vgpr(8, 4),
                    Operand::sgpr(0, 2),
                    Operand::NONE,
                ],
                aux: 0,
                ext_idx: NO_EXT,
            },
            // global_store_dwordx4 v2, v[12:15], s[2:3]
            MachineInst {
                pc: 44,
                len_bytes: 8,
                encoding: Encoding::Flat,
                opcode: Opcode::GlobalStoreDwordx4,
                dst: Operand::NONE,
                dst2: Operand::NONE,
                src: [
                    Operand::vgpr(2, 1),
                    Operand::vgpr(12, 4),
                    Operand::sgpr(2, 2),
                    Operand::NONE,
                ],
                aux: 0,
                ext_idx: NO_EXT,
            },
            MachineInst {
                pc: 52,
                len_bytes: 4,
                encoding: Encoding::Sopp,
                opcode: Opcode::SEndpgm,
                dst: Operand::NONE,
                dst2: Operand::NONE,
                src: [Operand::NONE; 4],
                aux: 0,
                ext_idx: NO_EXT,
            },
        ],
        ..DecodedProgram::default()
    };

    let target_caps = target_caps_from_device(host.device().caps());
    let spec_key = target_caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &spec_key).expect("compile index-0 fallback CS");

    let cs_id = PipelineId(410);
    let cs_desc = ComputePsoDesc {
        shader: ShaderStageInput::new(compiled.spirv, compiled.spec_digest, true),
        spec_params: None,
        side_effects: PsoSideEffects {
            writes_uav_or_bda: true,
            ..PsoSideEffects::default()
        },
    };
    let cs_pso = match host
        .pipeline_library()
        .get_or_enqueue_compute(cs_desc, CompilePriority::Foreground)
    {
        LookupResult::Ready(p) => p,
        LookupResult::Pending(t) => t.wait().expect("compile CS PSO"),
        LookupResult::Failed(e) => panic!("CS PSO failed: {e}"),
    };
    sub.register_compiled_pipeline(cs_id, cs_pso, false, false, false);

    let out_id = ResourceId(411);
    let out_binding = sub
        .create_host_bda_buffer(out_id, 64, GpuVa(0x6200_0000))
        .expect("create output BDA buffer");
    let sentinel = [0xEFu8, 0xBE, 0xAD, 0xDE].repeat(8);
    sub.write_buffer_bytes(out_id, 0, &sentinel).unwrap();

    let bda0 = sub.shader_va_for_bda(out_binding.device_address);
    let bda1 = bda0 + 16;
    // Root constants: s[0:1] = bda0, s[2:3] = bda1, s[8:15] = all-zero T# (forces slot-0 fallback!).
    let mut root_dwords = [0u32; 16];
    root_dwords[0] = bda0 as u32;
    root_dwords[1] = (bda0 >> 32) as u32;
    root_dwords[2] = bda1 as u32;
    root_dwords[3] = (bda1 >> 32) as u32;

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(cs_id).unwrap();
    rec.set_root_data(PipelineBindPoint::Compute, 0, &root_dwords)
        .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    submit_and_wait(&host, rec.close().unwrap());

    let out_bytes = sub.read_buffer_bytes(out_id, 0, 32).unwrap();
    assert_eq!(
        out_bytes,
        vec![0u8; 32],
        "Set 0 index-0 fallback sampled 2D & 2DArray loads must overwrite sentinel with exact zeros"
    );

    assert_zero_vvl(
        host.instance(),
        "pass2b_bindless_index0_fallback_and_non2d_kind_bits_vvl",
    );
}

#[test]
fn pass2b_literal_sampler_registration_vvl() {
    let host = boot_vvl_host();
    let dm = host.descriptor_manager();

    // Linear clamp-to-edge literal GFX10 S#: CLAMP_X/Y/Z=2 (0x92), MAX_LOD=12.0 (0xC00<<12),
    // MAG/MIN=LINEAR (1<<20 | 1<<22), MIP=POINT (1<<26).
    let linear_clamp = [0x0000_0092u32, 0x00C0_0000, 0x0450_0000, 0x0000_0000];
    // Point wrap literal GFX10 S#: CLAMP_X/Y/Z=0, MIP=NONE (0), BORDER=OPAQUE_WHITE (2<<30).
    let point_wrap = [0x0000_0000u32, 0x0000_0000, 0x0000_0000, 0x8000_0000];
    // Unnormalized literal GFX10 S#: FORCE_UNNORMALIZED (bit 15) + WRAP (must sanitize cleanly).
    let unorm_samp = [0x0000_8000u32, 0x0000_0000, 0x0050_0000, 0x4000_0000];

    let s0 = dm
        .register_literal_sampler(linear_clamp)
        .expect("register linear clamp literal S#");
    let s0_dup = dm
        .register_literal_sampler(linear_clamp)
        .expect("cache hit for identical literal S#");
    assert_ne!(s0, 0, "literal sampler must allocate non-fallback slot");
    assert_eq!(s0, s0_dup, "identical literal S# must reuse cached slot");

    let s1 = dm
        .register_literal_sampler(point_wrap)
        .expect("register point wrap literal S#");
    let s2 = dm
        .register_literal_sampler(unorm_samp)
        .expect("register unnormalized literal S#");
    assert_ne!(s0, s1);
    assert_ne!(s1, s2);
    assert_eq!(dm.lookup_sampler_slot(linear_clamp, [0.0; 4]), Some(s0));
    assert_eq!(dm.lookup_sampler_slot(point_wrap, [0.0; 4]), Some(s1));
    assert_eq!(dm.lookup_sampler_slot(unorm_samp, [0.0; 4]), Some(s2));

    assert_zero_vvl(host.instance(), "pass2b_literal_sampler_registration_vvl");
}

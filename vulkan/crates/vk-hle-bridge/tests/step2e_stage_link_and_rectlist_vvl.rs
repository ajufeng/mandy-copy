//! Live Vulkan 1.3/1.4 + VVL + SyncVal regression tests for cross-stage `StageLinkMap` wiring
//! and synthesized `RECTLIST` Geometry Shader execution through `BridgePipelineHook` +
//! `LiveVulkanSubmitter`:
//!
//! 1. Synthetic DXBC/FSSM VS + PS pair where VS exports unused `COLOR0` on `exp param0`
//!    (`(1.0, 0.0, 0.0, 1.0)` = red) and consumed `TEXCOORD0` on `exp param1`
//!    (`(0.25, 0.75, 0.5, 1.0)` = teal), while PS reads `TEXCOORD0` on `attr0` (`v_interp_*`).
//!    Compiled with `PrimitiveTopologyKind::RectList` and drawn with 3 `SV_VertexID` vertices
//!    (no VB0) covering `[-1, +1]^2`: proves BOTH cross-stage `Location 1` remapping AND
//!    synthesized `RECTLIST` GS 4th-vertex quad expansion execute cleanly across both half-triangles
//!    with 0 VVL / SyncVal errors.
//! 2. Indexed `RECTLIST` (`draw_indexed(3, 1, 0, 0, 0)`) using the same `RECTLIST` GS pipeline:
//!    proves indexed `RECTLIST` draws execute cleanly via the Geometry Shader path instead of
//!    aborting the command segment with `UnsupportedFeature`.

use std::time::Duration;

use ash::vk;
use vk_backend::{DeviceSelection, QueueRole, SurfaceMode, ValidationMode};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, CopyTextureRegionDesc, GpuVa, IndexBufferView, IndexFormat,
    PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, Viewport,
};
use vk_d3d12x::{
    D3d12HeapProperties, D3d12ResourceDesc, DxgiSampleDesc, GuestGraphicsPsoRequest,
    ResourceCreationHook,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_pipelines::{GraphicsFixedState, PrimitiveTopologyKind, RenderingFormats};
use vk_rdna_decode::{CODE_END_UNSET, FourCC};
use vk_scheduler::WaitSet;

fn boot_vvl_host(name: &str) -> VulkanRuntimeHost {
    let cfg = RuntimeConfig {
        app_name: name.to_owned(),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        ..RuntimeConfig::default()
    };
    VulkanRuntimeHost::new_headless(cfg).expect("boot VulkanRuntimeHost with VVL + SyncVal")
}

fn assert_zero_vvl(host: &VulkanRuntimeHost, ctx: &str) {
    let errs = host.validation_errors();
    assert!(
        errs.is_empty(),
        "expected 0 VVL/SyncVal errors during {ctx}, got {}: {errs:?}",
        errs.len()
    );
}

fn build_dxbc(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fcc, d) in parts {
        out.extend_from_slice(&fcc.0);
        out.extend_from_slice(&(d.len() as u32).to_le_bytes());
        out.extend_from_slice(d);
    }
    out
}

fn build_sig(elems: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let hdr_and_elems = 8 + 32 * elems.len();
    let mut strings = Vec::new();
    let mut offsets = Vec::new();
    for (name, ..) in elems {
        offsets.push((hdr_and_elems + strings.len()) as u32);
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, (_, sidx, sysv, ctype, reg, mask, rw)) in elems.iter().enumerate() {
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
        out.extend_from_slice(&sidx.to_le_bytes());
        out.extend_from_slice(&sysv.to_le_bytes());
        out.extend_from_slice(&ctype.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(*mask);
        out.push(*rw);
        out.extend_from_slice(&[0u8; 6]);
    }
    out.extend_from_slice(&strings);
    out
}

/// Clean-room `FSSM` v`0x101` Vertex Shader blob with explicit `VS_OUTPUTS` table.
fn build_fssm_vs(outputs: &[(u8, u8, u8, u8)], code: &[u8]) -> Vec<u8> {
    const STAGE_DATA_LEN: usize = 0x1A0;
    let mut payload = 6u64.to_le_bytes().to_vec();
    payload.resize(0x68, 0);
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[slot_off..slot_off + 8].copy_from_slice(&CODE_END_UNSET.to_le_bytes());
    }
    payload.resize(0xB0, 0);
    let rec_off = payload.len() as u64;
    // VS slot offset is 0x28.
    payload[0x28..0x30].copy_from_slice(&rec_off.to_le_bytes());
    let code_off = rec_off + 0x54 + STAGE_DATA_LEN as u64;
    payload.extend_from_slice(&code_off.to_le_bytes());
    payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    let flags: u32 = 1 << 5; // Wave32
    payload.extend_from_slice(&flags.to_le_bytes());
    payload.resize(rec_off as usize + 0x50, 0);
    payload.extend_from_slice(&(16u32 | (16 << 20)).to_le_bytes());

    let mut stage_data = vec![0u8; STAGE_DATA_LEN];
    stage_data[0x188..0x18C].copy_from_slice(&(outputs.len() as u32).to_le_bytes());
    for (i, &(usage, row, param, flags)) in outputs.iter().enumerate() {
        let at = 0xC8 + i * 6;
        stage_data[at] = usage;
        stage_data[at + 1] = row;
        stage_data[at + 2] = param;
        stage_data[at + 5] = flags;
    }
    payload.extend_from_slice(&stage_data);
    payload.extend_from_slice(code);

    let mut blob = b"FSSM".to_vec();
    blob.extend_from_slice(&0x101u32.to_le_bytes());
    blob.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    blob.extend_from_slice(&payload);
    blob
}

/// Clean-room `FSSM` v`0x101` Pixel Shader blob with explicit `PS_INPUTS` table.
fn build_fssm_ps(inputs: &[(u8, u8, u8, u8)], code: &[u8]) -> Vec<u8> {
    const STAGE_DATA_LEN: usize = 0x14C + 8 * (4 + 10 * 10 * 4);
    let mut payload = 6u64.to_le_bytes().to_vec();
    payload.resize(0x68, 0);
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[slot_off..slot_off + 8].copy_from_slice(&CODE_END_UNSET.to_le_bytes());
    }
    payload.resize(0xB0, 0);
    let rec_off = payload.len() as u64;
    // PS slot offset is 0x30.
    payload[0x30..0x38].copy_from_slice(&rec_off.to_le_bytes());
    let code_off = rec_off + 0x54 + STAGE_DATA_LEN as u64;
    payload.extend_from_slice(&code_off.to_le_bytes());
    payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    let flags: u32 = 1 << 5; // Wave32
    payload.extend_from_slice(&flags.to_le_bytes());
    payload.resize(rec_off as usize + 0x50, 0);
    payload.extend_from_slice(&(16u32 | (16 << 20)).to_le_bytes());

    let mut stage_data = vec![0u8; STAGE_DATA_LEN];
    stage_data[0x124..0x128].copy_from_slice(&(inputs.len() as u32).to_le_bytes());
    for (i, &(usage, row, mask, attr)) in inputs.iter().enumerate() {
        let at = 0x24 + i * 8;
        stage_data[at] = usage;
        stage_data[at + 1] = row;
        stage_data[at + 2] = mask;
        stage_data[at + 3] = attr;
    }
    stage_data[0x134..0x138].copy_from_slice(&0x0002u32.to_le_bytes()); // SPI_PS_INPUT_ADDR
    for mrt in 0..8 {
        let at = 0x14C + mrt * (4 + 10 * 10 * 4);
        stage_data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    payload.extend_from_slice(&stage_data);
    payload.extend_from_slice(code);

    let mut blob = b"FSSM".to_vec();
    blob.extend_from_slice(&0x101u32.to_le_bytes());
    blob.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    blob.extend_from_slice(&payload);
    blob
}

/// Clean-room RDNA2 `SV_VertexID` VS producing 3 corners of a fullscreen `RECTLIST`:
/// - `v0 = 0 -> (-1, -1, 0, 1)` (right-angle corner)
/// - `v0 = 1 -> (+1, -1, 0, 1)`
/// - `v0 = 2 -> (-1, +1, 0, 1)`
///
/// Exports:
/// - `param0` (`COLOR0`, unused by PS)    = `(1.0, 0.0, 0.0, 1.0)` (red)
/// - `param1` (`TEXCOORD0`, read by PS)   = `(0.25, 0.75, 0.5, 1.0)` (teal)
fn build_synthetic_rectlist_vs_dxbc() -> Vec<u8> {
    let words: [u32; 22] = [
        // v1 = v0 & 1; v2 = v0 >> 1
        (0x1Bu32 << 25) | (1 << 17) | 0x81,
        (0x16u32 << 25) | (2 << 17) | 0x81,
        // v1 = float(v1); v2 = float(v2)
        0x7E00_0000 | (1 << 17) | (0x06 << 9) | (256 + 1),
        0x7E00_0000 | (2 << 17) | (0x06 << 9) | (256 + 2),
        // v1 = v1 * 2.0 - 1.0; v2 = v2 * 2.0 - 1.0
        (0x08u32 << 25) | (1 << 17) | (1 << 9) | 0xF4,
        (0x03u32 << 25) | (1 << 17) | (1 << 9) | 0xF3,
        (0x08u32 << 25) | (2 << 17) | (2 << 9) | 0xF4,
        (0x03u32 << 25) | (2 << 17) | (2 << 9) | 0xF3,
        // v3 = 0.0; v4 = 1.0; v5 = 0.25; v6 = 0.75; v7 = 0.5
        0x7E00_0000 | (3 << 17) | (0x01 << 9) | 0x80,
        0x7E00_0000 | (4 << 17) | (0x01 << 9) | 0xF2,
        0x7E00_0000 | (5 << 17) | (0x01 << 9) | 0xFF,
        0.25f32.to_bits(),
        0x7E00_0000 | (6 << 17) | (0x01 << 9) | 0xFF,
        0.75f32.to_bits(),
        0x7E00_0000 | (7 << 17) | (0x01 << 9) | 0xF0,
        // exp param0 v4, v3, v3, v4  (unused COLOR0 = red)
        0xF800_020F,
        (4 << 24) | (3 << 16) | (3 << 8) | 4,
        // exp param1 v5, v6, v7, v4  (consumed TEXCOORD0 = teal)
        0xF800_021F,
        (4 << 24) | (7 << 16) | (6 << 8) | 5,
        // exp pos0 v1, v2, v3, v4 done
        0xF800_08CF,
        (4 << 24) | (3 << 16) | (2 << 8) | 1,
        // s_endpgm
        0xBF81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let osg1 = build_sig(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x0),
        ("COLOR", 0, 0, 3, 1, 0xF, 0x0),
        ("TEXCOORD", 0, 0, 3, 2, 0xF, 0x0),
    ]);
    let fssm = build_fssm_vs(&[(0x06, 1, 0, 0), (0x06, 2, 1, 0)], &code);
    build_dxbc(&[(FourCC::OSG1, &osg1), (FourCC::FSSM, &fssm)])
}

/// Clean-room RDNA2 PS interpolating all 4 channels of `attr0` (`TEXCOORD0`) into `mrt0`.
fn build_synthetic_remapped_ps_dxbc() -> Vec<u8> {
    let mut words = Vec::with_capacity(11);
    for ch in 0u32..4 {
        let vdst = 2 + ch;
        // v_interp_p1_f32 vdst, v0, attr0.<ch>
        words.push((0x32u32 << 26) | (vdst << 18) | (ch << 8));
        // v_interp_p2_f32 vdst, v1, attr0.<ch>
        words.push((0x32u32 << 26) | (vdst << 18) | (1 << 16) | (ch << 8) | 1);
    }
    // exp mrt0 v2, v3, v4, v5 done vm
    words.push(0xF800_180F);
    words.push((5 << 24) | (4 << 16) | (3 << 8) | 2);
    // s_endpgm
    words.push(0xBF81_0000);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let isg1 = build_sig(&[("TEXCOORD", 0, 0, 3, 0, 0xF, 0xF)]);
    let osg1 = build_sig(&[("SV_Target", 0, 0, 3, 0, 0xF, 0x0)]);
    let fssm = build_fssm_ps(&[(0x06, 2, 0xF, 0)], &code);
    build_dxbc(&[
        (FourCC::ISG1, &isg1),
        (FourCC::OSG1, &osg1),
        (FourCC::FSSM, &fssm),
    ])
}

fn create_rt_and_readback(
    host: &VulkanRuntimeHost,
    rt_id: ResourceId,
    rb_id: ResourceId,
    width: u32,
    height: u32,
) -> (GpuVa, *const u8) {
    let submitter = host.submitter();
    let default_heap = D3d12HeapProperties {
        heap_type: 1, // DEFAULT
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let readback_heap = D3d12HeapProperties {
        heap_type: 3, // READBACK
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let rt_desc = D3d12ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0x1, // ALLOW_RENDER_TARGET
    };
    let rb_bytes = 256u64 * u64::from(height);
    let rb_desc = D3d12ResourceDesc {
        dimension: 1, // BUFFER
        alignment: 0,
        width: rb_bytes,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: 0,
    };
    submitter
        .on_create_resource(
            rt_id,
            &rt_desc,
            &default_heap,
            0,
            GpuVa::NULL,
            u64::from(width) * u64::from(height) * 4,
            false,
        )
        .expect("create R8G8B8A8_UNORM render target");
    let rb_res = submitter
        .on_create_resource(rb_id, &rb_desc, &readback_heap, 0, GpuVa::NULL, rb_bytes, false)
        .expect("create readback buffer");
    let rb_va = GpuVa(rb_res.device_address.expect("readback BDA"));
    let rb_ptr = rb_res
        .mapped_ptr
        .expect("readback buffer must be host-mapped") as *const u8;
    (rb_va, rb_ptr)
}

fn compile_rectlist_remapped_pso(host: &VulkanRuntimeHost) -> vk_cmd_ir::PipelineId {
    let pso_id = host.device_x().inner.state.alloc_pipeline_id();
    let mut rendering = RenderingFormats::default();
    rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    let mut fixed = GraphicsFixedState {
        has_explicit_formats: true,
        topology: PrimitiveTopologyKind::RectList,
        rendering,
        ..GraphicsFixedState::default()
    };
    fixed.rasterizer.cull_mode = vk::CullModeFlags::NONE;
    let mut req = GuestGraphicsPsoRequest::new(pso_id);
    req.vs = Some(build_synthetic_rectlist_vs_dxbc());
    req.ps = Some(build_synthetic_remapped_ps_dxbc());
    req.fixed_state = Some(fixed);
    host.device_x()
        .inner
        .state
        .pipeline_hook
        .as_ref()
        .expect("pipeline_hook")
        .on_create_graphics_pso(req);
    pso_id
}

fn assert_all_pixels_teal(rb_ptr: *const u8, width: usize, height: usize, ctx: &str) {
    // SAFETY: Caller waited for GPU ticket retirement; buffer is 256 * height readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(rb_ptr, 256 * height) };
    // Expected UNORM8 for `(0.25, 0.75, 0.5, 1.0)` is `(64, 191, 128, 255)` (tolerance +/- 2).
    for y in 0..height {
        for x in 0..width {
            let off = y * 256 + x * 4;
            let px = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            assert!(
                px[0].abs_diff(64) <= 2
                    && px[1].abs_diff(191) <= 2
                    && px[2].abs_diff(128) <= 2
                    && px[3] >= 253,
                "{ctx}: pixel ({x},{y}) expected teal ~(64,191,128,255) from remapped Location 1 \
                 across both RECTLIST triangles, got {px:?}"
            );
        }
    }
}

#[test]
fn stage_link_remap_and_vb0less_rectlist_gs_draws_full_quad_vvl() {
    let host = boot_vvl_host("step2e-stage-link-rectlist-vvl");
    let submitter = host.submitter();
    let rt_id = ResourceId(0x2E00_0001);
    let rb_id = ResourceId(0x2E00_0002);
    let (rb_va, rb_ptr) = create_rt_and_readback(&host, rt_id, rb_id, 8, 8);
    let pso_id = compile_rectlist_remapped_pso(&host);

    let rtv = RenderTargetView {
        resource: rt_id,
        base_va: GpuVa::NULL,
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 0.0], &[]).unwrap();
    rec.set_graphics_pipeline(pso_id).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::RectList).unwrap();
    rec.set_viewports(&[Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }])
    .unwrap();
    rec.set_scissors(&[ScissorRect {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    }])
    .unwrap();
    rec.set_render_targets(&[rtv], None).unwrap();
    // 3-vertex VB0-less RECTLIST draw: GS synthesizes 4th corner (+1,+1) covering full 8x8 target.
    rec.draw(3, 1, 0, 0).unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: rb_id,
            footprint: TextureSubresourceFootprint {
                buffer_va: rb_va,
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 256,
            },
        },
        src: TextureCopyLocation::Subresource {
            resource: rt_id,
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
        dst_origin: [0, 0, 0],
    })
    .unwrap();
    let list = rec.close().expect("close direct list");

    let (receipt, _) = submitter
        .enqueue_recorded_segment(QueueRole::Direct, list, 0, WaitSet::new(), &[], None)
        .expect("enqueue VB0-less RECTLIST draw segment");
    let outcome = receipt
        .wait_timeout(Duration::from_secs(10))
        .expect("dispatch")
        .expect("outcome");
    host.scheduler_handle()
        .wait_ticket(outcome.ticket, Duration::from_secs(10))
        .expect("wait ticket");

    assert_all_pixels_teal(rb_ptr, 8, 8, "VB0-less RECTLIST GS + StageLinkMap");
    assert_zero_vvl(&host, "VB0-less RECTLIST GS + StageLinkMap draw");
}

#[test]
fn indexed_rectlist_gs_draw_succeeds_without_segment_abort_vvl() {
    let host = boot_vvl_host("step2e-indexed-rectlist-vvl");
    let submitter = host.submitter();
    let rt_id = ResourceId(0x2E00_0011);
    let rb_id = ResourceId(0x2E00_0012);
    let ib_id = ResourceId(0x2E00_0013);
    let (rb_va, rb_ptr) = create_rt_and_readback(&host, rt_id, rb_id, 8, 8);

    // Upload 16-bit index buffer `[0, 1, 2]`.
    let upload_heap = D3d12HeapProperties {
        heap_type: 2, // UPLOAD
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let ib_desc = D3d12ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: 256,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: 0,
    };
    let ib_res = submitter
        .on_create_resource(ib_id, &ib_desc, &upload_heap, 0, GpuVa::NULL, 256, false)
        .expect("create index buffer");
    let ib_va = GpuVa(ib_res.device_address.expect("index buffer BDA"));
    let ib_ptr = ib_res
        .mapped_ptr
        .expect("upload index buffer must be host-mapped") as *mut u16;
    // SAFETY: `ib_ptr` is a 256-byte host-mapped upload buffer with >= 2-byte alignment.
    unsafe {
        std::slice::from_raw_parts_mut(ib_ptr, 3).copy_from_slice(&[0u16, 1, 2]);
    }

    let pso_id = compile_rectlist_remapped_pso(&host);
    let rtv = RenderTargetView {
        resource: rt_id,
        base_va: GpuVa::NULL,
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 0.0], &[]).unwrap();
    rec.set_graphics_pipeline(pso_id).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::RectList).unwrap();
    rec.set_index_buffer(IndexBufferView {
        va: ib_va,
        size_bytes: 6,
        format: IndexFormat::U16,
    })
    .unwrap();
    rec.set_viewports(&[Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }])
    .unwrap();
    rec.set_scissors(&[ScissorRect {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    }])
    .unwrap();
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.draw_indexed(3, 1, 0, 0, 0).unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: rb_id,
            footprint: TextureSubresourceFootprint {
                buffer_va: rb_va,
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 256,
            },
        },
        src: TextureCopyLocation::Subresource {
            resource: rt_id,
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
        dst_origin: [0, 0, 0],
    })
    .unwrap();
    let list = rec.close().expect("close direct list");

    let (receipt, _) = submitter
        .enqueue_recorded_segment(QueueRole::Direct, list, 0, WaitSet::new(), &[], None)
        .expect("enqueue indexed RECTLIST draw segment");
    let outcome = receipt
        .wait_timeout(Duration::from_secs(10))
        .expect("dispatch")
        .expect("outcome");
    host.scheduler_handle()
        .wait_ticket(outcome.ticket, Duration::from_secs(10))
        .expect("wait ticket");

    assert_all_pixels_teal(rb_ptr, 8, 8, "indexed RECTLIST GS + StageLinkMap");
    assert_zero_vvl(&host, "indexed RECTLIST GS + StageLinkMap draw");
}

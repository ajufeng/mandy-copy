//! Live Vulkan 1.3/1.4 VVL + SyncVal integration tests for `vk-replay`.
//!
//! Run pinned to Raphael iGPU (`1002:164e!`):
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-replay --offline`

mod common;

use std::io::Write;
use std::process::{Command as ProcessCommand, Stdio};
use std::sync::Arc;

use ash::vk;
use common::{
    LiveTestEnv, TEST_FS_TRI_VS_SPIRV, TEST_VB_VS_SPIRV, TestCmdBuffer, TestGraphicsBundle,
    TestImage, make_host_bda_buffer,
};
use vk_backend::{PipelineLayoutMode, QueueRole};
use vk_cmd_ir::{
    BuildRaytracingAsDesc, CommandListType, CommandRecorder, CopyTextureRegionDesc,
    ExecuteIndirectDesc, GpuVa, IndexBufferView, IndexFormat, IndirectCommandKind,
    PipelineBindPoint, PipelineId, PipelineSyncFlags, PredicationOp, PrimitiveTopology,
    QueryHeapId, QueryKind, RaytracingAsKind, RaytracingGeometryInput, RenderTargetView,
    ResolveQueryDesc, ResolveSubresourceDesc, ResourceId, ScissorRect, TextureBox,
    TextureCopyLocation, TextureShape, TextureSubresourceFootprint, ValueSize, VertexBufferView,
    Viewport, WriteValueFlags, XdxrBoxFormat,
};
use vk_pipelines::VertexInputDesc;
use vk_replay::{
    OwnedQueryPool, PIPELINE_STATISTICS_STRUCT_BYTES, ReplayContext, ReplayRecorder,
    ReplayResourceTable, XDXR_AS_ALIGNMENT, XdxrLayout, XdxrRay, XdxrTraversalMemory,
    all_embedded_spirv, synthesize_rect_list_geometry_spirv, trace_blas, trace_tlas,
};

fn validate_spirv_with_tool(name: &str, words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut child = ProcessCommand::new("/usr/bin/spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn /usr/bin/spirv-val");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(&bytes)
        .expect("write spirv to stdin");
    let out = child.wait_with_output().expect("wait spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed for {name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn spirv_val_all_embedded_shaders_and_rect_list_gs() {
    let all = all_embedded_spirv();
    assert!(all.len() >= 10, "expected all embedded compute shaders");
    for &(name, words) in all {
        validate_spirv_with_tool(name, words);
    }

    // Validate dynamically synthesized RECTLIST Geometry Shader against Vulkan 1.3 SPIR-V 1.5
    // (both standard and non-barycentric `bary_fallback_loc = Some(29)` variants).
    let rect_gs = synthesize_rect_list_geometry_spirv(TEST_FS_TRI_VS_SPIRV)
        .expect("synthesize RECTLIST GS");
    validate_spirv_with_tool("rect_list_synthesized.geom", &rect_gs);
    let rect_gs_bary = vk_replay::synthesize_rect_list_geometry_spirv_with_bary(
        TEST_FS_TRI_VS_SPIRV,
        Some(29),
    )
    .expect("synthesize RECTLIST GS with bary_fallback_loc");
    validate_spirv_with_tool("rect_list_synthesized_bary.geom", &rect_gs_bary);
}

#[test]
fn vvl_dynamic_rendering_suspend_resume_and_sample_mask_twin_both_tiers() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };

    for mode in [
        PipelineLayoutMode::ForceFull160,
        PipelineLayoutMode::ForceTailUbo128,
    ] {
        let bundle = TestGraphicsBundle::build(
            Arc::clone(&env.device),
            mode,
            TEST_FS_TRI_VS_SPIRV,
            VertexInputDesc::default(),
        );
        let mut ctx = ReplayContext::new(
            Arc::clone(&env.device),
            bundle.unified_layout.tier(),
            Some(&bundle.unified_layout),
        )
        .expect("ReplayContext::new");

        let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
        let (mut copy_src, copy_src_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x10_0000);
        let (copy_dst, copy_dst_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x20_0000);
        let (readback, readback_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x30_0000);
        copy_src.write_bytes(0, &[0x5Au8; 32]).unwrap();

        let rtv_id = ResourceId(1);
        let pso_id = PipelineId(10);
        let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
        resources.insert_image(rtv_id, rtv_img.binding(), vk::ImageLayout::UNDEFINED);
        resources.insert_view(rtv_img.view_binding(rtv_id));
        resources.insert_buffer(ResourceId(2), copy_src_b);
        resources.insert_buffer(ResourceId(3), copy_dst_b);
        resources.insert_buffer(ResourceId(4), readback_b);
        resources.insert_pipeline(pso_id, bundle.entry());

        let rtv = RenderTargetView {
            resource: rtv_id,
            base_va: GpuVa(0),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.set_render_targets(&[rtv], None).unwrap();
        // Whole-target clear to BLUE (folds into LOAD_OP_CLEAR on first open, NEVER on resume!).
        rec.clear_render_target(rtv, [0.0, 0.0, 1.0, 1.0], &[]).unwrap();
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
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_id).unwrap();

        // Draw 1: OMSetSampleMaskX = 0b0001 (X0Y0 only) -> RED.
        rec.set_sample_mask(0b0001).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();

        // Mid-pass transfer forces dynamic rendering SUSPEND; Draw 2 MUST resume with LOAD_OP_LOAD!
        rec.copy_memory(GpuVa(0x20_0000), GpuVa(0x10_0000), 32).unwrap();

        // Draw 2: OMSetSampleMaskX = 0b1000 (X1Y1 only) -> GREEN.
        rec.set_sample_mask(0b1000).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();

        // Copy RTV back to host-visible readback buffer.
        rec.copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: ResourceId(4),
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(0x30_0000),
                    dxgi_format: 28,
                    width: 8,
                    height: 8,
                    depth: 1,
                    row_pitch: 8 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: rtv_id,
                subresource_index: 0,
                shape: TextureShape::flat_2d(28, 8, 8, 1),
            },
            src_box: None,
        })
        .unwrap();

        let list = rec.close().unwrap();
        let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
        let mut replay = ReplayRecorder::new(bundle.unified_layout.tier());
        // SAFETY: `cb.cmd` is recording outside dynamic rendering.
        let seg = unsafe {
            replay.replay_segment_into_raw_cmd(
                &mut ctx,
                cb.cmd,
                QueueRole::Direct,
                &mut resources,
                &list,
                &list.segments()[0],
            )
        }
        .expect("replay segment");
        cb.end();
        env.submit_and_wait(cb.cmd);
        drop(seg.scratch_batch);

        assert_eq!(seg.stats.rendering.begins, 1);
        assert_eq!(seg.stats.rendering.resumes, 1);
        assert_eq!(seg.stats.state_cache.masked_twin_binds, 2);
        assert!(seg.breadcrumb_range.is_some());

        assert_eq!(copy_dst.read_bytes(0, 32).unwrap(), vec![0x5Au8; 32]);
        let pixels = readback.read_bytes(0, 8 * 8 * 4).unwrap();
        for y in 0..8usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                let px = [pixels[off], pixels[off + 1], pixels[off + 2], pixels[off + 3]];
                match (x & 1, y & 1) {
                    (0, 0) => assert_eq!(px, [255, 0, 0, 255], "mode={mode:?} ({x},{y}) expected RED (preserved across suspend/resume)"),
                    (1, 1) => assert_eq!(px, [0, 255, 0, 255], "mode={mode:?} ({x},{y}) expected GREEN (Draw 2 masked twin)"),
                    _ => assert_eq!(px, [0, 0, 255, 255], "mode={mode:?} ({x},{y}) expected BLUE (initial clear demoted by sample mask)"),
                }
            }
        }
        env.assert_zero_vvl_errors(&format!("dynamic_rendering_and_sample_mask ({mode:?})"));
    }
}

#[test]
fn vvl_copy_memory_sync_write_value_resolve_discard_and_copy_clip() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        vk_backend::PipelineLayoutTier::Full160,
        None,
    )
    .expect("ReplayContext::new");

    // 1. Overlapping CopyMemory buffer, WriteValue targets, and staging/readback buffers.
    let (mut overlap_buf, overlap_b) = make_host_bda_buffer(Arc::clone(&env.device), 256, 0x100_0000);
    let init: Vec<u8> = (0u8..64).collect();
    overlap_buf.write_bytes(0, &init).unwrap();

    let (wv_buf, wv_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x200_0000);
    let (mut tex_src_buf, tex_src_b) = make_host_bda_buffer(Arc::clone(&env.device), 16 * 16 * 4, 0x300_0000);
    let mut src_rgba = vec![0u8; 16 * 16 * 4];
    for y in 0..16 {
        for x in 0..16 {
            let o = (y * 16 + x) * 4;
            src_rgba[o] = (x * 16) as u8;
            src_rgba[o + 1] = (y * 16) as u8;
            src_rgba[o + 2] = 0x77;
            src_rgba[o + 3] = 0xFF;
        }
    }
    tex_src_buf.write_bytes(0, &src_rgba).unwrap();

    let (mip2_readback, mip2_rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x400_0000);
    let (resolve_readback, resolve_rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 4 * 4 * 4, 0x500_0000);

    // 2. Images for LEONIDA_COPY_CLIP (16x16 src -> 16x16 dst mip 2 = 4x4) and ResolveSubresource (4x MSAA -> 1x).
    let clip_src_img = TestImage::new_color(Arc::clone(&env.device), 16, 16, 1, vk::SampleCountFlags::TYPE_1);
    let clip_dst_img = TestImage::new_color(Arc::clone(&env.device), 16, 16, 3, vk::SampleCountFlags::TYPE_1);
    let msaa_img = TestImage::new_color(Arc::clone(&env.device), 4, 4, 1, vk::SampleCountFlags::TYPE_4);
    let resolved_img = TestImage::new_color(Arc::clone(&env.device), 4, 4, 1, vk::SampleCountFlags::TYPE_1);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_buffer(ResourceId(1), overlap_b);
    resources.insert_buffer(ResourceId(2), wv_b);
    resources.insert_buffer(ResourceId(3), tex_src_b);
    resources.insert_buffer(ResourceId(4), mip2_rb_b);
    resources.insert_buffer(ResourceId(5), resolve_rb_b);
    resources.insert_image(ResourceId(10), clip_src_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_image(ResourceId(11), clip_dst_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_image(ResourceId(12), msaa_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_image(ResourceId(13), resolved_img.binding(), vk::ImageLayout::UNDEFINED);

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    // Overlap-safe CopyMemory: copy bytes [0..32) to [16..48) in the SAME buffer!
    rec.copy_memory(GpuVa(0x100_0010), GpuVa(0x100_0000), 32).unwrap();
    // Console slot 131/132 GlobalPipelineSync.
    rec.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    // WriteValue32 Immediate, WriteValue64 Immediate, and WriteValue64 GpuTimestamp.
    rec.write_value(GpuVa(0x200_0000), 0xDEAD_BEEF, ValueSize::U32, WriteValueFlags::Immediate)
        .unwrap();
    rec.write_value(
        GpuVa(0x200_0008),
        0x0123_4567_89AB_CDEF,
        ValueSize::U64,
        WriteValueFlags::Immediate,
    )
    .unwrap();
    rec.write_value(GpuVa(0x200_0010), 0, ValueSize::U64, WriteValueFlags::GpuTimestamp)
        .unwrap();

    // Upload 16x16 src image, then CopyTextureRegion into mip 2 (4x4) with omitted src_box -> LEONIDA_COPY_CLIP!
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::Subresource {
            resource: ResourceId(10),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 16, 16, 1),
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(3),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x300_0000),
                dxgi_format: 28,
                width: 16,
                height: 16,
                depth: 1,
                row_pitch: 16 * 4,
            },
        },
        src_box: None,
    })
    .unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::Subresource {
            resource: ResourceId(11),
            subresource_index: 2, // 4x4 mip 2
            shape: TextureShape::flat_2d(28, 16, 16, 3),
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(10),
            subresource_index: 0, // 16x16 > 4x4 -> clipped cleanly!
            shape: TextureShape::flat_2d(28, 16, 16, 1),
        },
        src_box: None,
    })
    .unwrap();
    // Out-of-bounds dst_origin copy drops cleanly without VVL errors.
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::Subresource {
            resource: ResourceId(11),
            subresource_index: 2,
            shape: TextureShape::flat_2d(28, 16, 16, 3),
        },
        dst_origin: [8, 8, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(10),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 16, 16, 1),
        },
        src_box: None,
    })
    .unwrap();
    // Read back mip 2 (4x4).
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(4),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x400_0000),
                dxgi_format: 28,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 4 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(11),
            subresource_index: 2,
            shape: TextureShape::flat_2d(28, 16, 16, 3),
        },
        src_box: Some(TextureBox {
            left: 0,
            top: 0,
            front: 0,
            right: 4,
            bottom: 4,
            back: 1,
        }),
    })
    .unwrap();

    // Clear 4x MSAA image -> ResolveSubresource -> DiscardResource -> readback resolved 1x image.
    let msaa_rtv = RenderTargetView {
        resource: ResourceId(12),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    rec.clear_render_target(msaa_rtv, [1.0, 0.5, 0.0, 1.0], &[]).unwrap();
    rec.resolve_subresource(ResolveSubresourceDesc {
        dst: ResourceId(13),
        dst_subresource: 0,
        src: ResourceId(12),
        src_subresource: 0,
        dxgi_format: 28,
    })
    .unwrap();
    rec.discard_resource(ResourceId(12), None).unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(5),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x500_0000),
                dxgi_format: 28,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 4 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(13),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 4, 4, 1),
        },
        src_box: None,
    })
    .unwrap();

    let list = rec.close().unwrap();
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(vk_backend::PipelineLayoutTier::Full160);
    // SAFETY: `cb.cmd` is recording outside dynamic rendering.
    let seg = unsafe {
        replay.replay_segment_into_raw_cmd(
            &mut ctx,
            cb.cmd,
            QueueRole::Direct,
            &mut resources,
            &list,
            &list.segments()[0],
        )
    }
    .expect("replay segment");
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    assert!(seg.stats.indirect_args_synced);
    assert_eq!(seg.stats.global_syncs, 1);
    assert_eq!(seg.stats.write_values, 3);
    assert_eq!(seg.stats.resolves, 1);
    assert_eq!(seg.stats.discards, 1);
    assert_eq!(seg.stats.copies_clipped_dropped, 1);
    assert_eq!(
        resources
            .layouts
            .get(ResourceId(12), 0, 0, vk::ImageAspectFlags::COLOR),
        vk::ImageLayout::UNDEFINED,
        "DiscardResource must reset tracked layout to UNDEFINED"
    );

    // Verify overlap-safe CopyMemory preserved bytes [0..32) at [16..48).
    let got_overlap = overlap_buf.read_bytes(16, 32).unwrap();
    assert_eq!(got_overlap, (0u8..32).collect::<Vec<u8>>());

    // Verify WriteValue32, WriteValue64, and GpuTimestamp.
    let wv_bytes = wv_buf.read_bytes(0, 24).unwrap();
    assert_eq!(u32::from_le_bytes(wv_bytes[0..4].try_into().unwrap()), 0xDEAD_BEEF);
    assert_eq!(
        u64::from_le_bytes(wv_bytes[8..16].try_into().unwrap()),
        0x0123_4567_89AB_CDEF
    );
    let ts_buf = u64::from_le_bytes(wv_bytes[16..24].try_into().unwrap());
    let ts_slot = seg.recorded_writes[2].timestamp_slot.expect("ts slot");
    let ts_ring = ctx.write_value.read_timestamp_slot(ts_slot).unwrap();
    assert_eq!(ts_buf, ts_ring);
    assert!(ts_buf > 0, "GPU timestamp must be nonzero");

    // Verify LEONIDA_COPY_CLIP copied exact top-left 4x4 texels into mip 2.
    let mip2 = mip2_readback.read_bytes(0, 4 * 4 * 4).unwrap();
    for y in 0..4usize {
        for x in 0..4usize {
            let o = (y * 4 + x) * 4;
            assert_eq!(
                &mip2[o..o + 4],
                &[(x * 16) as u8, (y * 16) as u8, 0x77, 0xFF]
            );
        }
    }

    // Verify ResolveSubresource output.
    let res_px = resolve_readback.read_bytes(0, 4 * 4 * 4).unwrap();
    assert_eq!(res_px[0], 255);
    assert!((127..=128).contains(&res_px[1]));
    assert_eq!(res_px[2], 0);
    assert_eq!(res_px[3], 255);

    env.assert_zero_vvl_errors("copy_memory_sync_write_value_resolve_discard_copy_clip");
}

#[test]
fn vvl_indirect_clamp_quadlist_rectlist_64bit_predication_and_stats_sum() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let vb_input = VertexInputDesc {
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
        binding_divisors: smallvec::SmallVec::new(),
        use_dynamic_vertex_input: false,
    };
    let tri_bundle = TestGraphicsBundle::build(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_FS_TRI_VS_SPIRV,
        VertexInputDesc::default(),
    );
    let vb_bundle = TestGraphicsBundle::build(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_VB_VS_SPIRV,
        vb_input,
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        tri_bundle.unified_layout.tier(),
        Some(&tri_bundle.unified_layout),
    )
    .expect("ReplayContext::new");

    // Buffers: indirect args (record 0 = garbage 0xFFFFFFFF unfilled, record 1 = valid 3 verts!),
    // count buffer (9999 -> clamped to 2!), quad VB + IB (16-bit), rect VB (3 corners),
    // 64-bit predicates (high-half-only nonzero + zero), predicated copy src/dst, UAV clear, stats.
    let (mut ind_args, ind_args_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x100_0000);
    let mut args_u32 = [0u32; 8];
    // Record 0: unfilled garbage (must be clamped to 0 vertices, zero TDR!).
    args_u32[0] = 0xFFFF_FFFF;
    args_u32[1] = 0xFFFF_FFFF;
    // Record 1: valid 3-vertex fullscreen triangle draw.
    args_u32[4] = 3;
    args_u32[5] = 1;
    let args_bytes: Vec<u8> = args_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
    ind_args.write_bytes(0, &args_bytes).unwrap();

    let (mut ind_cnt, ind_cnt_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x110_0000);
    ind_cnt.write_bytes(0, &9999u32.to_le_bytes()).unwrap();

    let (mut quad_vb, quad_vb_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x120_0000);
    let quad_verts: [[f32; 4]; 4] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    let qvb_bytes: Vec<u8> = quad_verts
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    quad_vb.write_bytes(0, &qvb_bytes).unwrap();

    let (mut quad_ib, quad_ib_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x130_0000);
    let qib_bytes: Vec<u8> = [0u16, 1, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    quad_ib.write_bytes(0, &qib_bytes).unwrap();

    let (mut rect_vb, rect_vb_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x140_0000);
    let rect_verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    let rvb_bytes: Vec<u8> = rect_verts
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    rect_vb.write_bytes(0, &rvb_bytes).unwrap();

    // 64-bit predicates:
    // offset 0: 0x0000_0001_0000_0000 (ZERO low half + NONZERO high half!)
    // offset 8: 0x0000_0000_0000_0000 (zero)
    let (mut pred_buf, pred_b) = make_host_bda_buffer(Arc::clone(&env.device), 32, 0x150_0000);
    pred_buf
        .write_bytes(0, &0x0000_0001_0000_0000u64.to_le_bytes())
        .unwrap();
    pred_buf.write_bytes(8, &0u64.to_le_bytes()).unwrap();

    let (mut pcopy_src, pcopy_src_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x160_0000);
    pcopy_src.write_bytes(0, &[0xABu8; 32]).unwrap();
    let (mut pcopy_dst_run, pcopy_dst_run_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x170_0000);
    pcopy_dst_run.write_bytes(0, &[0x11u8; 32]).unwrap();
    let (mut pcopy_dst_skip, pcopy_dst_skip_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x180_0000);
    pcopy_dst_skip.write_bytes(0, &[0x22u8; 32]).unwrap();
    let (mut uav_buf, uav_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x190_0000);
    uav_buf.write_bytes(0, &[0u8; 64]).unwrap();

    let rtv_ind = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let rtv_quad = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let rtv_rect = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (rb_ind, rb_ind_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x200_0000);
    let (rb_quad, rb_quad_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x210_0000);
    let (rb_rect, rb_rect_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x220_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_buffer(ResourceId(1), ind_args_b);
    resources.insert_buffer(ResourceId(2), ind_cnt_b);
    resources.insert_buffer(ResourceId(3), quad_vb_b);
    resources.insert_buffer(ResourceId(4), quad_ib_b);
    resources.insert_buffer(ResourceId(5), rect_vb_b);
    resources.insert_buffer(ResourceId(6), pred_b);
    resources.insert_buffer(ResourceId(7), pcopy_src_b);
    resources.insert_buffer(ResourceId(8), pcopy_dst_run_b);
    resources.insert_buffer(ResourceId(9), pcopy_dst_skip_b);
    resources.insert_buffer(ResourceId(10), uav_b);
    resources.insert_buffer(ResourceId(11), rb_ind_b);
    resources.insert_buffer(ResourceId(12), rb_quad_b);
    resources.insert_buffer(ResourceId(13), rb_rect_b);
    resources.insert_image(ResourceId(20), rtv_ind.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_ind.view_binding(ResourceId(20)));
    resources.insert_image(ResourceId(21), rtv_quad.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_quad.view_binding(ResourceId(21)));
    resources.insert_image(ResourceId(22), rtv_rect.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_rect.view_binding(ResourceId(22)));
    resources.insert_pipeline(PipelineId(1), tri_bundle.entry());
    resources.insert_pipeline(PipelineId(2), vb_bundle.entry());

    let mk_rtv = |id: ResourceId| RenderTargetView {
        resource: id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let vp = [Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc = [ScissorRect {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    }];

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_viewports(&vp).unwrap();
    rec.set_scissors(&sc).unwrap();

    // A) ExecuteIndirect with clamping (record 0 garbage + record 1 valid RED draw, count 9999 -> 2).
    rec.set_render_targets(&[mk_rtv(ResourceId(20))], None).unwrap();
    rec.clear_render_target(mk_rtv(ResourceId(20)), [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.execute_indirect(
        ExecuteIndirectDesc {
            signature: vk_cmd_ir::CommandSignatureId(1),
            kind: IndirectCommandKind::Draw,
            max_command_count: 2,
            arg_buffer_va: GpuVa(0x100_0000),
            arg_stride_bytes: 16,
            draw_arg_offset_bytes: 0,
            count_buffer_va: Some(GpuVa(0x110_0000)),
            root_args: vk_cmd_ir::SliceRef::EMPTY,
        },
        &[],
    )
    .unwrap();

    // B) QUADLIST 16-bit indexed expansion -> full 8x8 GREEN quad!
    rec.set_render_targets(&[mk_rtv(ResourceId(21))], None).unwrap();
    rec.clear_render_target(mk_rtv(ResourceId(21)), [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_graphics_pipeline(PipelineId(2)).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::QuadList).unwrap();
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x120_0000),
            size_bytes: 64,
            stride_bytes: 16,
        }],
    )
    .unwrap();
    rec.set_index_buffer(IndexBufferView {
        va: GpuVa(0x130_0000),
        size_bytes: 8,
        format: IndexFormat::U16,
    })
    .unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw_indexed(4, 1, 0, 0, 0).unwrap();

    // C) RECTLIST compute expansion (3 corners -> synthesized 4th corner (1,1) -> full 8x8 YELLOW)!
    rec.set_render_targets(&[mk_rtv(ResourceId(22))], None).unwrap();
    rec.clear_render_target(mk_rtv(ResourceId(22)), [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::RectList).unwrap();
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x140_0000),
            size_bytes: 48,
            stride_bytes: 16,
        }],
    )
    .unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[1.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // D) 64-bit SetPredication with ZERO low half + NONZERO high half (0x0000_0001_0000_0000)!
    // EqualZero (skip if 0 -> MUST RUN because high half is nonzero!).
    rec.set_predication(GpuVa(0x150_0000), PredicationOp::EqualZero).unwrap();
    rec.copy_buffer_region(GpuVa(0x170_0000), GpuVa(0x160_0000), 32).unwrap();
    rec.clear_uav_uint(
        ResourceId(10),
        GpuVa(0x190_0000),
        GpuVa(0),
        [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888],
        &[],
    )
    .unwrap();
    // NotEqualZero on the same high-half-nonzero predicate (skip if nonzero -> MUST SKIP!).
    rec.set_predication(GpuVa(0x150_0000), PredicationOp::NotEqualZero).unwrap();
    rec.copy_buffer_region(GpuVa(0x180_0000), GpuVa(0x160_0000), 32).unwrap();
    // Disable predication before readback copies.
    rec.set_predication(GpuVa::NULL, PredicationOp::EqualZero).unwrap();

    for (src_id, dst_id, dst_va) in [
        (ResourceId(20), ResourceId(11), GpuVa(0x200_0000)),
        (ResourceId(21), ResourceId(12), GpuVa(0x210_0000)),
        (ResourceId(22), ResourceId(13), GpuVa(0x220_0000)),
    ] {
        rec.copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: dst_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: dst_va,
                    dxgi_format: 28,
                    width: 8,
                    height: 8,
                    depth: 1,
                    row_pitch: 8 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: src_id,
                subresource_index: 0,
                shape: TextureShape::flat_2d(28, 8, 8, 1),
            },
            src_box: None,
        })
        .unwrap();
    }

    let list = rec.close().unwrap();

    // E) Also verify `statistics_sum.comp` 88-byte 64-bit carry-propagating sum in the same CB!
    let (mut seg_stats, _) =
        make_host_bda_buffer(Arc::clone(&env.device), PIPELINE_STATISTICS_STRUCT_BYTES * 2, 0x300_0000);
    let (tot_stats, _) =
        make_host_bda_buffer(Arc::clone(&env.device), PIPELINE_STATISTICS_STRUCT_BYTES, 0x310_0000);
    let mut seg_raw = Vec::new();
    for s in 0u64..2 {
        for c in 0u64..11 {
            // Trigger 32-bit -> 64-bit carry overflow on every counter!
            let val = if s == 0 { 0xFFFF_FFF0u64 + c } else { 0x20u64 + c };
            seg_raw.extend_from_slice(&val.to_le_bytes());
        }
    }
    seg_stats.write_bytes(0, &seg_raw).unwrap();

    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(tri_bundle.unified_layout.tier());
    // SAFETY: `cb.cmd` is recording outside dynamic rendering.
    let seg = unsafe {
        let r = replay
            .replay_segment_into_raw_cmd(
                &mut ctx,
                cb.cmd,
                QueueRole::Direct,
                &mut resources,
                &list,
                &list.segments()[0],
            )
            .expect("replay segment");
        ctx.clears_queries.dispatch_statistics_sum(
            cb.cmd,
            tot_stats.device_address(),
            seg_stats.device_address(),
            2,
            false,
            true,
        );
        r
    };
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    // Verify ExecuteIndirect clamped garbage record & drew valid RED fullscreen triangle.
    let ind_px = rb_ind.read_bytes(0, 8 * 8 * 4).unwrap();
    for p in ind_px.as_chunks::<4>().0 {
        assert_eq!(p, &[255, 0, 0, 255], "ExecuteIndirect valid draw must cover 8x8 in RED");
    }

    // Verify QUADLIST drew both expanded triangles covering all 8x8 pixels in GREEN.
    let quad_px = rb_quad.read_bytes(0, 8 * 8 * 4).unwrap();
    for p in quad_px.as_chunks::<4>().0 {
        assert_eq!(p, &[0, 255, 0, 255], "QUADLIST expansion must cover all 8x8 pixels in GREEN");
    }

    // Verify RECTLIST synthesized 4th corner (1,1) covering all 8x8 pixels in YELLOW.
    let rect_px = rb_rect.read_bytes(0, 8 * 8 * 4).unwrap();
    for p in rect_px.as_chunks::<4>().0 {
        assert_eq!(p, &[255, 255, 0, 255], "RECTLIST expansion must cover all 8x8 pixels in YELLOW");
    }

    // Verify 64-bit SetPredication (zero low half + nonzero high half!)
    if ctx.predication.supports_conditional_rendering() {
        assert_eq!(
            pcopy_dst_run.read_bytes(0, 32).unwrap(),
            vec![0xABu8; 32],
            "EqualZero on 0x0000_0001_0000_0000 MUST execute predicated copy"
        );
        assert_eq!(
            pcopy_dst_skip.read_bytes(0, 32).unwrap(),
            vec![0x22u8; 32],
            "NotEqualZero on 0x0000_0001_0000_0000 MUST skip predicated copy"
        );
    }
    let uav_out = uav_buf.read_bytes(0, 16).unwrap();
    assert_eq!(u32::from_le_bytes(uav_out[0..4].try_into().unwrap()), 0x1111_2222);
    assert_eq!(u32::from_le_bytes(uav_out[4..8].try_into().unwrap()), 0x3333_4444);
    assert_eq!(u32::from_le_bytes(uav_out[8..12].try_into().unwrap()), 0x5555_6666);
    assert_eq!(u32::from_le_bytes(uav_out[12..16].try_into().unwrap()), 0x7777_8888);

    // Verify 88-byte PIPELINE_STATISTICS 64-bit carry sum.
    let stat_bytes = tot_stats.read_bytes(0, PIPELINE_STATISTICS_STRUCT_BYTES as usize).unwrap();
    for c in 0u64..11 {
        let off = (c as usize) * 8;
        let got = u64::from_le_bytes(stat_bytes[off..off + 8].try_into().unwrap());
        let expected = (0xFFFF_FFF0u64 + c) + (0x20u64 + c);
        assert_eq!(got, expected, "pipeline statistics counter {c} carry mismatch");
    }

    env.assert_zero_vvl_errors("indirect_clamp_quadlist_rectlist_64bit_predication_stats");
}

#[test]
fn vvl_xdxr_bvh4_box32_box16_tlas_and_ray_traversal_hit_miss() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        vk_backend::PipelineLayoutTier::Full160,
        None,
    )
    .expect("ReplayContext::new");

    // 3 disjoint triangles in XY plane at z = 0, z = 2, z = 4.
    let verts: [[f32; 3]; 9] = [
        // Tri 0: [0,1]x[0,1] at z=0
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        // Tri 1: [2,3]x[0,1] at z=2
        [2.0, 0.0, 2.0],
        [3.0, 0.0, 2.0],
        [2.0, 1.0, 2.0],
        // Tri 2: [0,1]x[2,3] at z=4
        [0.0, 2.0, 4.0],
        [1.0, 2.0, 4.0],
        [0.0, 3.0, 4.0],
    ];
    let v_bytes: Vec<u8> = verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    let (mut v_buf, v_b) = make_host_bda_buffer(Arc::clone(&env.device), 256, 0x10_0000);
    v_buf.write_bytes(0, &v_bytes).unwrap();

    let blas32_layout = XdxrLayout::compute(3, false, false).unwrap();
    let blas16_layout = XdxrLayout::compute(3, false, true).unwrap();
    let tlas_layout = XdxrLayout::compute(2, true, false).unwrap();

    // Place BLAS32 and BLAS16 at 256-byte aligned VAs strictly < 2^40 inside a single arena buffer
    // so TLAS `bias` maps guest VA -> live BDA cleanly!
    let arena_bytes = 64 * 1024u64;
    let (mut arena_buf, arena_b) = make_host_bda_buffer(Arc::clone(&env.device), arena_bytes, 0);
    let blas32_va = 0x0400u64; // 256-byte aligned, < 2^40
    let blas16_va = 0x2000u64;
    let tlas_va = 0x4000u64;
    let inst_va = 0x6000u64;
    let scratch_va = 0x8000u64;
    assert!(XdxrLayout::is_valid_blas_va(blas32_va));
    assert!(XdxrLayout::is_valid_blas_va(blas16_va));
    assert_eq!(blas32_va % XDXR_AS_ALIGNMENT, 0);

    // Write 2 D3D12_RAYTRACING_INSTANCE_DESC (64 bytes each):
    // Instance 0: identity transform -> BLAS32 at `blas32_va`
    // Instance 1: translate (+10, 0, 0) -> BLAS32 at `blas32_va`
    let mk_inst = |tx: f32, inst_id: u32, blas_va: u64| -> [u8; 64] {
        let mut out = [0u8; 64];
        let m: [f32; 12] = [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (i, f) in m.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
        let id_mask = (inst_id & 0x00FF_FFFF) | (0xFFu32 << 24);
        out[48..52].copy_from_slice(&id_mask.to_le_bytes());
        out[52..56].copy_from_slice(&0u32.to_le_bytes());
        out[56..64].copy_from_slice(&blas_va.to_le_bytes());
        out
    };
    arena_buf.write_bytes(inst_va, &mk_inst(0.0, 0, blas32_va)).unwrap();
    arena_buf.write_bytes(inst_va + 64, &mk_inst(10.0, 1, blas32_va)).unwrap();

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.set_sparse_arena(arena_b);
    resources.insert_buffer(ResourceId(1), v_b);

    let geo = [RaytracingGeometryInput {
        vertex_or_instance_va: GpuVa(0x10_0000),
        index_va: None,
        transform_va: None,
        count: 9,
        vertex_stride: 12,
        index_count: 0,
        index_format: IndexFormat::U32,
        flags: 1,
    }];
    let inst_input = [RaytracingGeometryInput {
        vertex_or_instance_va: GpuVa(inst_va),
        index_va: None,
        transform_va: None,
        count: 2,
        vertex_stride: 64,
        index_count: 0,
        index_format: IndexFormat::U32,
        flags: 0,
    }];

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    // Build BLAS (BOX32)
    rec.build_raytracing_as(
        BuildRaytracingAsDesc {
            dst_va: GpuVa(blas32_va),
            scratch_va: GpuVa(scratch_va),
            src_va: None,
            kind: RaytracingAsKind::Blas,
            box_format: XdxrBoxFormat::Box32,
            element_count: 3,
            build_flags: 0,
            inputs: vk_cmd_ir::SliceRef::EMPTY,
        },
        &geo,
    )
    .unwrap();
    rec.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    // Build BLAS (BOX16)
    rec.build_raytracing_as(
        BuildRaytracingAsDesc {
            dst_va: GpuVa(blas16_va),
            scratch_va: GpuVa(scratch_va),
            src_va: None,
            kind: RaytracingAsKind::Blas,
            box_format: XdxrBoxFormat::Box16,
            element_count: 3,
            build_flags: 0,
            inputs: vk_cmd_ir::SliceRef::EMPTY,
        },
        &geo,
    )
    .unwrap();
    rec.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    // Build TLAS referencing BLAS32 at 2 instances
    rec.build_raytracing_as(
        BuildRaytracingAsDesc {
            dst_va: GpuVa(tlas_va),
            scratch_va: GpuVa(scratch_va),
            src_va: None,
            kind: RaytracingAsKind::Tlas,
            box_format: XdxrBoxFormat::Box32,
            element_count: 2,
            build_flags: 0,
            inputs: vk_cmd_ir::SliceRef::EMPTY,
        },
        &inst_input,
    )
    .unwrap();

    let list = rec.close().unwrap();
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(vk_backend::PipelineLayoutTier::Full160);
    // SAFETY: `cb.cmd` is recording outside dynamic rendering.
    let seg = unsafe {
        replay.replay_segment_into_raw_cmd(
            &mut ctx,
            cb.cmd,
            QueueRole::Direct,
            &mut resources,
            &list,
            &list.segments()[0],
        )
    }
    .expect("replay XDXR builds");
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);
    assert_eq!(seg.stats.xdxr_builds, 3);

    // Read back GPU-built BLAS32, BLAS16, and TLAS and verify via real ray traversal!
    let blas32_bytes = arena_buf.read_bytes(blas32_va, blas32_layout.size as usize).unwrap();
    let blas16_bytes = arena_buf.read_bytes(blas16_va, blas16_layout.size as usize).unwrap();
    let tlas_bytes = arena_buf.read_bytes(tlas_va, tlas_layout.size as usize).unwrap();

    // Verify BOX16 trailing 64-byte zero guard!
    let guard = &blas16_bytes[blas16_bytes.len() - 64..];
    assert!(guard.iter().all(|&b| b == 0), "BOX16 trailing 64 B zero guard must be zeroed");

    let mut mem = XdxrTraversalMemory::new();
    mem.place(blas32_va, blas32_bytes);
    mem.place(blas16_va, blas16_bytes);
    mem.place(tlas_va, tlas_bytes);

    // Trace rays against BOTH BOX32 and BOX16 BLAS!
    for (label, va) in [("BOX32", blas32_va), ("BOX16", blas16_va)] {
        let hit0 = trace_blas(
            &mem,
            va,
            XdxrRay {
                origin: [0.25, 0.25, -5.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 100.0,
            },
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label}: ray must hit tri 0"));
        assert_eq!(hit0.primitive_index, 0, "{label} tri 0");
        assert!((hit0.t - 5.0).abs() < 1e-4, "{label} t0={}", hit0.t);

        let hit1 = trace_blas(
            &mem,
            va,
            XdxrRay {
                origin: [2.25, 0.25, -5.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 100.0,
            },
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label}: ray must hit tri 1"));
        assert_eq!(hit1.primitive_index, 1, "{label} tri 1");
        assert!((hit1.t - 7.0).abs() < 1e-4, "{label} t1={}", hit1.t);

        let hit2 = trace_blas(
            &mem,
            va,
            XdxrRay {
                origin: [0.25, 2.25, -5.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 100.0,
            },
        )
        .unwrap()
        .unwrap_or_else(|| panic!("{label}: ray must hit tri 2"));
        assert_eq!(hit2.primitive_index, 2, "{label} tri 2");
        assert!((hit2.t - 9.0).abs() < 1e-4, "{label} t2={}", hit2.t);

        let miss = trace_blas(
            &mem,
            va,
            XdxrRay {
                origin: [5.0, 5.0, -5.0],
                dir: [0.0, 0.0, 1.0],
                tmax: 100.0,
            },
        )
        .unwrap();
        assert!(miss.is_none(), "{label}: empty-space ray must miss");
    }

    // Trace rays against TLAS (instance 0 at x=0, instance 1 at x=+10, miss at x=5).
    let tlas_hit0 = trace_tlas(
        &mem,
        tlas_va,
        XdxrRay {
            origin: [0.25, 0.25, -5.0],
            dir: [0.0, 0.0, 1.0],
            tmax: 100.0,
        },
        0xFF,
    )
    .unwrap()
    .expect("TLAS must hit instance 0");
    assert_eq!(tlas_hit0.instance_index, 0);
    assert_eq!(tlas_hit0.primitive_index, 0);

    let tlas_hit1 = trace_tlas(
        &mem,
        tlas_va,
        XdxrRay {
            origin: [10.25, 0.25, -5.0],
            dir: [0.0, 0.0, 1.0],
            tmax: 100.0,
        },
        0xFF,
    )
    .unwrap()
    .expect("TLAS must hit translated instance 1");
    assert_eq!(tlas_hit1.instance_index, 1);
    assert_eq!(tlas_hit1.primitive_index, 0);
    assert!((tlas_hit1.t - 5.0).abs() < 1e-4);

    let tlas_miss = trace_tlas(
        &mem,
        tlas_va,
        XdxrRay {
            origin: [5.0, 0.25, -5.0],
            dir: [0.0, 0.0, 1.0],
            tmax: 100.0,
        },
        0xFF,
    )
    .unwrap();
    assert!(tlas_miss.is_none(), "TLAS ray between instances must miss");

    env.assert_zero_vvl_errors("xdxr_bvh4_box32_box16_tlas_ray_traversal");
}

#[test]
fn vvl_queries_occlusion_binary_timestamp_and_subrect_clear_attachments() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let bundle = TestGraphicsBundle::build(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_FS_TRI_VS_SPIRV,
        VertexInputDesc::default(),
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        bundle.unified_layout.tier(),
        Some(&bundle.unified_layout),
    )
    .expect("ReplayContext::new");

    let occ_pool = OwnedQueryPool::new(Arc::clone(&env.device), QueryKind::Occlusion, 4).unwrap();
    let bin_pool =
        OwnedQueryPool::new(Arc::clone(&env.device), QueryKind::BinaryOcclusion, 4).unwrap();
    let ts_pool = OwnedQueryPool::new(Arc::clone(&env.device), QueryKind::Timestamp, 4).unwrap();

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (q_out, q_out_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x10_0000);
    let (px_rb, px_rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x20_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), q_out_b);
    resources.insert_buffer(ResourceId(3), px_rb_b);
    resources.insert_pipeline(PipelineId(1), bundle.entry());
    resources.insert_query_pool(QueryHeapId(1), occ_pool.as_replay_pool());
    resources.insert_query_pool(QueryHeapId(2), bin_pool.as_replay_pool());
    resources.insert_query_pool(QueryHeapId(3), ts_pool.as_replay_pool());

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
    rec.clear_render_target(rtv, [0.0, 0.0, 1.0, 1.0], &[]).unwrap();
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
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();

    // Run Occlusion and BinaryOcclusion sequentially (Vulkan forbids two simultaneous
    // VK_QUERY_TYPE_OCCLUSION queries, VUID-vkCmdBeginQuery-queryPool-01922).
    rec.begin_query(QueryHeapId(1), QueryKind::Occlusion, 0).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(1), QueryKind::Occlusion, 0).unwrap();

    rec.begin_query(QueryHeapId(2), QueryKind::BinaryOcclusion, 0).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(2), QueryKind::BinaryOcclusion, 0).unwrap();

    // Sub-rect clear [0..4, 0..4) to MAGENTA via vkCmdClearAttachments inside rendering!
    rec.clear_render_target(
        rtv,
        [1.0, 0.0, 1.0, 1.0],
        &[ScissorRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }],
    )
    .unwrap();
    rec.end_query(QueryHeapId(3), QueryKind::Timestamp, 0).unwrap();

    // Resolve all three query heaps into `q_out` at offsets 0, 8, 16.
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(1),
        kind: QueryKind::Occlusion,
        start_index: 0,
        count: 1,
        dst_va: GpuVa(0x10_0000),
    })
    .unwrap();
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(2),
        kind: QueryKind::BinaryOcclusion,
        start_index: 0,
        count: 1,
        dst_va: GpuVa(0x10_0008),
    })
    .unwrap();
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(3),
        kind: QueryKind::Timestamp,
        start_index: 0,
        count: 1,
        dst_va: GpuVa(0x10_0010),
    })
    .unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(3),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x20_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(1),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();

    let list = rec.close().unwrap();
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(bundle.unified_layout.tier());
    // SAFETY: `cb.cmd` is recording outside dynamic rendering.
    let seg = unsafe {
        replay
            .replay_segment_into_raw_cmd(
                &mut ctx,
                cb.cmd,
                QueueRole::Direct,
                &mut resources,
                &list,
                &list.segments()[0],
            )
            .expect("replay queries + sub-rect clear")
    };
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    let q_bytes = q_out.read_bytes(0, 24).unwrap();
    let occ = u64::from_le_bytes(q_bytes[0..8].try_into().unwrap());
    let bin = u64::from_le_bytes(q_bytes[8..16].try_into().unwrap());
    let ts = u64::from_le_bytes(q_bytes[16..24].try_into().unwrap());
    assert!(occ >= 64, "occlusion query expected >= 64 samples, got {occ}");
    assert_eq!(bin, 1, "binary occlusion query must normalize to 1");
    assert!(ts > 0, "timestamp query must be nonzero");

    let px = px_rb.read_bytes(0, 8 * 8 * 4).unwrap();
    for y in 0..8usize {
        for x in 0..8usize {
            let o = (y * 8 + x) * 4;
            let expected = if x < 4 && y < 4 {
                [255, 0, 255, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(&px[o..o + 4], &expected, "sub-rect clear mismatch at ({x},{y})");
        }
    }

    env.assert_zero_vvl_errors("queries_occlusion_binary_timestamp_and_subrect_clear");
}

#[test]
fn vvl_steady_state_zero_alloc_scratch_and_pool_recycling() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let bundle = TestGraphicsBundle::build(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_FS_TRI_VS_SPIRV,
        VertexInputDesc::default(),
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        bundle.unified_layout.tier(),
        Some(&bundle.unified_layout),
    )
    .expect("ReplayContext::new");

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (mut buf, buf_b) = make_host_bda_buffer(Arc::clone(&env.device), 128, 0x10_0000);
    buf.write_bytes(0, &[1u8; 64]).unwrap();

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), buf_b);
    resources.insert_pipeline(PipelineId(1), bundle.entry());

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
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    for _ in 0..8 {
        rec.draw(3, 1, 0, 0).unwrap();
    }
    // Overlapping copy triggers a scratch chunk allocation so we verify recycling!
    rec.copy_memory(GpuVa(0x10_0010), GpuVa(0x10_0000), 32).unwrap();
    let list = rec.close().unwrap();

    let mut replay = ReplayRecorder::new(bundle.unified_layout.tier());
    let caps_before = (
        replay.scratch().color_attachments.capacity(),
        replay.scratch().viewports.capacity(),
        replay.scratch().scissors.capacity(),
        replay.scratch().image_barriers.capacity(),
    );

    for iter in 0..5 {
        let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
        // SAFETY: `cb.cmd` is recording outside dynamic rendering.
        let seg = unsafe {
            replay
                .replay_segment_into_raw_cmd(
                    &mut ctx,
                    cb.cmd,
                    QueueRole::Direct,
                    &mut resources,
                    &list,
                    &list.segments()[0],
                )
                .expect("steady-state replay")
        };
        cb.end();
        env.submit_and_wait(cb.cmd);
        assert_eq!(seg.stats.rendering.draws_coalesced, 7);
        assert!(seg.stats.state_cache.pipeline_elided >= 7);
        assert_eq!(seg.scratch_batch.chunk_count(), 1);
        drop(seg.scratch_batch);
        assert_eq!(
            ctx.scratch_pool().spare_chunk_count(),
            1,
            "iter {iter}: scratch chunk must recycle into pool"
        );
    }

    let caps_after = (
        replay.scratch().color_attachments.capacity(),
        replay.scratch().viewports.capacity(),
        replay.scratch().scissors.capacity(),
        replay.scratch().image_barriers.capacity(),
    );
    assert_eq!(caps_before, caps_after, "EmitScratch must never reallocate in steady state");
    env.assert_zero_vvl_errors("steady_state_zero_alloc_and_scratch_recycling");
}

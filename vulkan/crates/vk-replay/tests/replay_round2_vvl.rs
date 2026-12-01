//! Round 2 regression tests (unit + live Raphael iGPU `1002:164e!` VVL + SyncVal) covering all
//! review findings:
//! - `entry_state` restore across mid-list `WaitValue` splits
//! - `dynamic_vertex_stride` PSO switching, `stride == 0`, and `RECTLIST` dynamic-stride expansion
//! - `ClearDepthStencil` (unbound sub-rect + predicated), separate depth/stencil plane transitions,
//!   and `Enhanced*` barriers (`SYNC_NONE` + `ACCESS_NO_ACCESS`, non-uniform mip layouts)
//! - Query reuse inside open dynamic rendering + multi-count query resolve (aligned & unaligned)
//! - Attachmentless dynamic rendering draw + `CopyTextureRegion` `PlacedFootprint` non-zero origins
//!   + predicated buffer `CopyResource` + 4-byte aligned `WriteValue64(GpuTimestamp)` + loud errors
//!     for unsupported `ExecuteIndirect` root overrides and indexed `RECTLIST` without GS
//! - Seqlock `BreadcrumbRing` concurrency, `align_up` overflow saturation, `TailUboRing` epoch
//!   exhaustion, `va_buffers` `GpuVa(0)` retention, and `RECTLIST` GS `gl_PerVertex` BuiltIn check.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;
use common::{
    LiveTestEnv, TEST_FS_TRI_VS_SPIRV, TEST_VB_VS_SPIRV, TestCmdBuffer, TestGraphicsBundle,
    TestImage, make_host_bda_buffer,
};
use vk_backend::{BindlessConfig, PipelineLayoutMode, QueueRole, UnifiedPipelineLayout};
use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, ClearDepthStencilFlags, CommandListType,
    CommandRecorder, CompareOp, CopyTextureRegionDesc, DepthStencilView, DepthStencilViewFlags,
    ExecuteIndirectDesc, GpuVa, IndirectCommandKind, IndirectRootArg, IndirectRootArgKind,
    PipelineBindPoint, PipelineId, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind,
    RenderTargetView, ResolveQueryDesc, ResourceBarrier, ResourceId, ResourceStates, ScissorRect,
    TextureBox, TextureCopyLocation, TextureShape, TextureSubresourceFootprint, ValueSize,
    VertexBufferView, Viewport, WriteValueFlags,
};
use vk_pipelines::VertexInputDesc;
use vk_replay::{
    BreadcrumbKind, BreadcrumbRing, OwnedQueryPool, ReplayBufferBinding, ReplayContext,
    ReplayError, ReplayRecorder, ReplayResourceTable, TailUboData, TailUboRing, align_up,
    checked_align_up, synthesize_rect_list_geometry_spirv,
};

#[test]
fn unit_align_up_overflow_and_va_zero_retention_and_seqlock_breadcrumbs() {
    // 1. Checked and saturating `align_up` must never wrap downward on `u64::MAX`.
    assert_eq!(checked_align_up(u64::MAX, 16), None);
    assert_eq!(checked_align_up(u64::MAX - 15, 16), Some(u64::MAX - 15));
    assert_eq!(align_up(u64::MAX, 16), u64::MAX);
    assert_eq!(align_up(17, 16), 32);

    // 2. `ReplayResourceTable` keeps multiple `GpuVa(0)` buffers distinct (no eviction) and
    //    replaces an existing `ResourceId`'s old VA cleanly on re-insertion.
    let mut table = ReplayResourceTable::new(true);
    let b1 = ReplayBufferBinding {
        buffer: vk::Buffer::null(),
        offset: 0,
        size: 64,
        device_address: 0x1000_0000,
        guest_va: GpuVa(0),
    };
    let b2 = ReplayBufferBinding {
        buffer: vk::Buffer::null(),
        offset: 0,
        size: 64,
        device_address: 0x2000_0000,
        guest_va: GpuVa(0),
    };
    table.insert_buffer(ResourceId(1), b1);
    table.insert_buffer(ResourceId(2), b2);
    assert_eq!(
        table.resolve_bda(GpuVa(0x1000_0010)),
        Some(0x1000_0010),
        "first GpuVa(0) buffer must not be evicted by second GpuVa(0) buffer"
    );
    assert_eq!(table.resolve_bda(GpuVa(0x2000_0020)), Some(0x2000_0020));
    assert_eq!(table.resolve_bda(GpuVa(0)), None, "null VA must never match GpuVa(0) entries");

    // Re-inserting ResourceId(1) at a new VA replaces the old mapping.
    let b1_new = ReplayBufferBinding {
        device_address: 0x3000_0000,
        guest_va: GpuVa(0x4000_0000),
        ..b1
    };
    table.insert_buffer(ResourceId(1), b1_new);
    assert_eq!(table.resolve_bda(GpuVa(0x1000_0010)), None);
    assert_eq!(table.resolve_bda(GpuVa(0x4000_0010)), Some(0x3000_0010));

    // 3. Concurrent seqlock `BreadcrumbRing` stress test (zero torn reads).
    let ring = Arc::new(BreadcrumbRing::new());
    let done = Arc::new(AtomicBool::new(false));
    let ring_r = Arc::clone(&ring);
    let done_r = Arc::clone(&done);
    let reader = std::thread::spawn(move || {
        let mut observed = 0u64;
        while !done_r.load(Ordering::Relaxed) {
            let snap = ring_r.recent(64);
            for entry in &snap {
                // Writer sets `list_generation == seq`, `command_index == seq as u32`, `arg0 == seq as u32 ^ 0xA5A5`.
                assert_eq!(entry.list_generation, entry.seq, "seqlock torn list_generation");
                assert_eq!(entry.command_index, entry.seq as u32, "seqlock torn command_index");
                assert_eq!(
                    entry.arg0,
                    (entry.seq as u32) ^ 0xA5A5,
                    "seqlock torn arg0"
                );
                observed += 1;
            }
        }
        observed
    });
    for i in 1u64..=20_000 {
        let seq = ring.push(
            QueueRole::Direct,
            BreadcrumbKind::Draw,
            i,
            i as u32,
            PipelineId(i),
            (i as u32) ^ 0xA5A5,
            0,
        );
        assert_eq!(seq, i);
    }
    done.store(true, Ordering::Relaxed);
    let _ = reader.join().expect("reader thread");
    assert_eq!(ring.latest_seq(), 20_000);
}

#[test]
fn unit_rect_list_gs_rejects_clip_distance_member_access_allows_unused_per_vertex() {
    // Standard glslc VS with unused ClipDistance/CullDistance in gl_PerVertex MUST succeed.
    assert!(synthesize_rect_list_geometry_spirv(TEST_FS_TRI_VS_SPIRV).is_ok());

    // Both OpAccessChain (65) and OpInBoundsAccessChain (66) writing BuiltIn ClipDistance MUST be rejected.
    for access_op in [65u32, 66u32] {
        let mut spv = vec![0x0723_0203u32, 0x0001_0500, 0, 20, 0];
        let emit = |buf: &mut Vec<u32>, op: u32, args: &[u32]| {
            buf.push((((args.len() as u32) + 1) << 16) | op);
            buf.extend_from_slice(args);
        };
        // MemberDecorate %struct(10) 0 BuiltIn Position(0)
        emit(&mut spv, 72, &[10, 0, 11, 0]);
        // MemberDecorate %struct(10) 2 BuiltIn ClipDistance(3)
        emit(&mut spv, 72, &[10, 2, 11, 3]);
        // OpTypeInt %u32(1) 32 0
        emit(&mut spv, 21, &[1, 32, 0]);
        // OpConstant %u32(1) %c2(2) 2
        emit(&mut spv, 43, &[1, 2, 2]);
        // OpTypePointer %p_struct(11) Output(3) %struct(10)
        emit(&mut spv, 32, &[11, 3, 10]);
        // OpVariable %p_struct(11) %out_var(12) Output(3)
        emit(&mut spv, 59, &[11, 12, 3]);
        // OpAccessChain / OpInBoundsAccessChain %ptr(13) %res(14) %out_var(12) %c2(2)
        emit(&mut spv, access_op, &[13, 14, 12, 2]);

        let err = synthesize_rect_list_geometry_spirv(&spv)
            .expect_err("VS writing gl_PerVertex ClipDistance must be rejected");
        assert!(
            err.to_string().contains("ClipDistance"),
            "unexpected error for op {access_op}: {err}"
        );
    }

    // With `bary_fallback_loc = Some(29)`, synthesized GS must emit Output Location 29.
    let gs_bary = vk_replay::synthesize_rect_list_geometry_spirv_with_bary(
        TEST_FS_TRI_VS_SPIRV,
        Some(29),
    )
    .expect("RECTLIST GS with bary_fallback_loc = Some(29)");
    let mut found_loc29 = false;
    let mut i = 5usize;
    while i < gs_bary.len() {
        let wc = (gs_bary[i] >> 16) as usize;
        let opc = gs_bary[i] & 0xFFFF;
        if opc == 71 && wc >= 4 && gs_bary[i + 2] == 30 && gs_bary[i + 3] == 29 {
            found_loc29 = true;
        }
        i += wc;
    }
    assert!(found_loc29, "synthesized GS must decorate Location 29 when bary_fallback_loc = Some(29)");

    // Colliding `bary_fallback_loc` with a VS output Location must return an error.
    let mut vs_with_loc0 = vec![0x0723_0203u32, 0x0001_0500, 0, 20, 0];
    let emit = |buf: &mut Vec<u32>, op: u32, args: &[u32]| {
        buf.push((((args.len() as u32) + 1) << 16) | op);
        buf.extend_from_slice(args);
    };
    emit(&mut vs_with_loc0, 22, &[1, 32]); // f32
    emit(&mut vs_with_loc0, 23, &[2, 1, 4]); // vec4<f32>
    emit(&mut vs_with_loc0, 32, &[3, 3, 2]); // ptr Output vec4<f32>
    emit(&mut vs_with_loc0, 71, &[4, 11, 0]); // BuiltIn Position
    emit(&mut vs_with_loc0, 71, &[5, 30, 0]); // Location 0
    emit(&mut vs_with_loc0, 59, &[3, 4, 3]); // var Position
    emit(&mut vs_with_loc0, 59, &[3, 5, 3]); // var Location 0
    let collide_err = vk_replay::synthesize_rect_list_geometry_spirv_with_bary(&vs_with_loc0, Some(0))
        .expect_err("colliding bary_fallback_loc must be rejected");
    assert!(
        collide_err.to_string().contains("collides"),
        "unexpected collision error: {collide_err}"
    );
}

#[test]
fn vvl_tail_ubo_ring_epoch_exhaustion_and_reset() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let bindless = BindlessConfig::from_capabilities(env.device.caps());
    let ul = UnifiedPipelineLayout::new(
        Arc::clone(&env.device),
        bindless,
        PipelineLayoutMode::ForceTailUbo128,
    )
    .expect("TailUbo128 layout");
    let set1 = ul.set1_tail_ubo_layout().expect("set1 layout");
    let stride = match ul.tier() {
        vk_backend::PipelineLayoutTier::TailUbo128 { tail_ubo_stride } => tail_ubo_stride,
        _ => panic!("expected TailUbo128"),
    };
    // SAFETY: `set1` comes from `UnifiedPipelineLayout` on `env.device`.
    let mut ring = unsafe { TailUboRing::new(Arc::clone(&env.device), set1, stride, 4) }.unwrap();
    for i in 0..4 {
        let off = ring
            .push(TailUboData {
                user_pixel_mask: i,
                ..TailUboData::default()
            })
            .expect("slot within epoch capacity");
        assert_eq!(off as u64, u64::from(i) * ring.stride());
    }
    let err = ring
        .push(TailUboData::default())
        .expect_err("5th push without epoch reset must return OutOfMemory");
    assert!(matches!(err, ReplayError::OutOfMemory(_)));

    // After GPU timeline retirement, `reset_epoch` allows safe reuse.
    ring.reset_epoch();
    assert!(ring.push(TailUboData::default()).is_ok());
    env.assert_zero_vvl_errors("tail_ubo_ring_epoch_exhaustion");
}

#[test]
fn vvl_entry_state_restore_across_mid_list_wait_value_splits() {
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
    .unwrap();

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (readback, rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x30_0000);
    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), rb_b);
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
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_sample_mask(0b0001).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // Mid-list WaitValue splits the command list into Segment 0 and Segment 1 with `entry_state`.
    rec.wait_value(
        GpuVa(0x90_0000),
        1,
        u64::MAX,
        CompareOp::Ge,
        ValueSize::U64,
    )
    .unwrap();

    // Segment 1 relies completely on `entry_state` for RTV, PSO, viewport, scissor, topology!
    rec.set_sample_mask(0b1000).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(2),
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
            resource: ResourceId(1),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();

    let list = rec.close().unwrap();
    assert_eq!(list.segments().len(), 2, "WaitValue must partition into 2 segments");
    assert!(
        list.segments()[1].entry_state.is_some(),
        "Segment 1 must carry entry_state snapshot"
    );

    let mut replay = ReplayRecorder::new(bundle.unified_layout.tier());
    for seg_desc in list.segments() {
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
                    seg_desc,
                )
                .expect("replay split segment")
        };
        cb.end();
        env.submit_and_wait(cb.cmd);
        drop(seg.scratch_batch);
    }

    let pixels = readback.read_bytes(0, 8 * 8 * 4).unwrap();
    for y in 0..8usize {
        for x in 0..8usize {
            let off = (y * 8 + x) * 4;
            let px = [pixels[off], pixels[off + 1], pixels[off + 2], pixels[off + 3]];
            match (x & 1, y & 1) {
                (0, 0) => assert_eq!(px, [255, 0, 0, 255], "Segment 0 RED lost"),
                (1, 1) => assert_eq!(px, [0, 255, 0, 255], "Segment 1 GREEN via entry_state lost"),
                _ => assert_eq!(px, [0, 0, 255, 255], "Segment 0 BLUE clear lost"),
            }
        }
    }
    env.assert_zero_vvl_errors("entry_state_restore_across_wait_value_split");
}

#[test]
fn vvl_dynamic_vertex_stride_switching_zero_stride_and_rectlist() {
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
    let static_pso = TestGraphicsBundle::build_with_options(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_VB_VS_SPIRV,
        vb_input.clone(),
        false,
        false,
        false,
    );
    let dyn_pso = TestGraphicsBundle::build_with_options(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_VB_VS_SPIRV,
        vb_input,
        true,
        false,
        false,
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        static_pso.unified_layout.tier(),
        Some(&static_pso.unified_layout),
    )
    .unwrap();

    let (mut vb, vb_b) = make_host_bda_buffer(Arc::clone(&env.device), 128, 0x10_0000);
    let verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
    ];
    let v_bytes: Vec<u8> = verts.iter().flatten().flat_map(|f| f.to_le_bytes()).collect();
    vb.write_bytes(0, &v_bytes).unwrap();

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (readback, rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x20_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_buffer(ResourceId(1), vb_b);
    resources.insert_buffer(ResourceId(2), rb_b);
    resources.insert_image(ResourceId(10), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(10)));
    resources.insert_pipeline(PipelineId(1), static_pso.entry());
    resources.insert_pipeline(PipelineId(2), dyn_pso.entry());

    let rtv = RenderTargetView {
        resource: ResourceId(10),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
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
    // Bind VB0 ONCE with stride 16.
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x10_0000),
            size_bytes: 48,
            stride_bytes: 16,
        }],
    )
    .unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    // Draw 1: static-stride PSO.
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // Draw 2: switch to dynamic-stride PSO WITHOUT re-binding VB0 (must emit cmd_bind_vertex_buffers2!).
    rec.set_graphics_pipeline(PipelineId(2)).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // Draw 3: dynamic-stride PSO with `stride == 0` (must still pass `pStrides = &[0]`, 0 VVL errors!).
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x10_0000),
            size_bytes: 48,
            stride_bytes: 0,
        }],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // Draw 4: RECTLIST compute expansion with dynamic-stride PSO (covers full 8x8 in CYAN!).
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x10_0000),
            size_bytes: 48,
            stride_bytes: 16,
        }],
    )
    .unwrap();
    rec.set_primitive_topology(PrimitiveTopology::RectList).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(2),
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
            resource: ResourceId(10),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();

    let list = rec.close().unwrap();
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(static_pso.unified_layout.tier());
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
            .expect("replay dynamic vertex stride test")
    };
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    let px = readback.read_bytes(0, 8 * 8 * 4).unwrap();
    for p in px.as_chunks::<4>().0 {
        assert_eq!(p, &[0, 255, 255, 255], "RECTLIST with dynamic_vertex_stride must fill CYAN");
    }
    env.assert_zero_vvl_errors("dynamic_vertex_stride_switching_zero_stride_rectlist");
}

#[test]
fn vvl_depth_stencil_clears_separate_planes_and_enhanced_barriers() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let ds_bundle = TestGraphicsBundle::build_with_options(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_FS_TRI_VS_SPIRV,
        VertexInputDesc::default(),
        false,
        false,
        true,
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        ds_bundle.unified_layout.tier(),
        Some(&ds_bundle.unified_layout),
    )
    .unwrap();

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let ds_img = TestImage::new_depth_stencil(Arc::clone(&env.device), 8, 8);
    let mip_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 2, vk::SampleCountFlags::TYPE_1);
    let (mut pred_buf, pred_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x10_0000);
    pred_buf
        .write_bytes(0, &0x0000_0001_0000_0000u64.to_le_bytes())
        .unwrap();
    let (mut c_src, c_src_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x20_0000);
    c_src.write_bytes(0, &[0x7Au8; 64]).unwrap();
    let (c_mid, c_mid_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x30_0000);
    let (c_dst, c_dst_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x40_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_image(ResourceId(2), ds_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(ds_img.view_binding(ResourceId(2)));
    resources.insert_image(ResourceId(3), mip_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_buffer(ResourceId(4), pred_b);
    resources.insert_buffer(ResourceId(5), c_src_b);
    resources.insert_buffer(ResourceId(6), c_mid_b);
    resources.insert_buffer(ResourceId(7), c_dst_b);
    resources.insert_pipeline(PipelineId(1), ds_bundle.entry());

    let rtv = RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv_rw = DepthStencilView {
        resource: ResourceId(2),
        base_va: GpuVa(0),
        dxgi_format: 20,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags::default(),
    };
    let dsv_ro_depth = DepthStencilView {
        flags: DepthStencilViewFlags {
            read_only_depth: true,
            read_only_stencil: false,
        },
        ..dsv_rw
    };

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    // 1. Unbound DSV sub-rect clear (Path 3 temporary dynamic rendering + vkCmdClearAttachments).
    rec.clear_depth_stencil(
        dsv_rw,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: true,
        },
        0.5,
        0x33,
        &[ScissorRect {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }],
    )
    .unwrap();

    // 2. Unbound DSV predicated clear (Path 3 under VK_EXT_conditional_rendering).
    rec.set_predication(GpuVa(0x10_0000), PredicationOp::NotEqualZero)
        .unwrap();
    rec.clear_depth_stencil(
        dsv_rw,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: false,
        },
        1.0,
        0,
        &[],
    )
    .unwrap();
    rec.set_predication(GpuVa::NULL, PredicationOp::EqualZero).unwrap();

    // 3. Separate depth/stencil planes: bind `read_only_depth = true, read_only_stencil = false`,
    //    draw, then transition combined DSV to DEPTH_WRITE via legacy Transition barrier!
    rec.set_render_targets(&[rtv], Some(dsv_ro_depth)).unwrap();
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
    rec.draw(3, 1, 0, 0).unwrap();
    rec.resource_barriers(&[ResourceBarrier::Transition {
        resource: ResourceId(2),
        subresource: u32::MAX,
        before: ResourceStates::DEPTH_READ,
        after: ResourceStates::DEPTH_WRITE,
    }])
    .unwrap();

    // 4. Enhanced barriers: SYNC_NONE (0) + ACCESS_NO_ACCESS (0x8000_0000) MUST produce
    //    AccessFlags2::NONE (0 VVL errors on VUID-*-srcAccessMask-03900!), AND EnhancedTexture
    //    on non-uniform mips (mip 0 transitioned to CopyDest, mip 1 still Undefined) -> ShaderResource!
    rec.resource_barriers(&[
        ResourceBarrier::EnhancedGlobal {
            sync_before: BarrierSync(0),
            sync_after: BarrierSync(1 << 7),
            access_before: BarrierAccess(0x8000_0000),
            access_after: BarrierAccess(0x8000_0000),
        },
        ResourceBarrier::EnhancedTexture {
            resource: ResourceId(3),
            first_mip: 0,
            mip_count: 1,
            first_array_slice: 0,
            array_size: 1,
            sync_before: BarrierSync(0),
            sync_after: BarrierSync(1 << 9),
            access_before: BarrierAccess(0x8000_0000),
            access_after: BarrierAccess(1),
            layout_before: BarrierLayout::Undefined,
            layout_after: BarrierLayout::CopyDest,
        },
        // Now mip 0 is TRANSFER_DST_OPTIMAL while mip 1 is UNDEFINED; transition mips 0..2!
        ResourceBarrier::EnhancedTexture {
            resource: ResourceId(3),
            first_mip: 0,
            mip_count: 2,
            first_array_slice: 0,
            array_size: 1,
            sync_before: BarrierSync(1 << 9),
            sync_after: BarrierSync(1 << 4),
            access_before: BarrierAccess(1),
            access_after: BarrierAccess(1),
            layout_before: BarrierLayout::CopyDest,
            layout_after: BarrierLayout::ShaderResource,
        },
    ])
    .unwrap();

    // 5. `D3D12_BARRIER_ACCESS_COMMON` (`BarrierAccess(0)`) with non-zero `BarrierSync(1 << 9)`
    //    (COPY) MUST emit full memory availability/visibility so SyncVal sees 0 RAW hazard
    //    between `c_src -> c_mid` and `c_mid -> c_dst`!
    rec.copy_buffer_region(GpuVa(0x30_0000), GpuVa(0x20_0000), 64)
        .unwrap();
    rec.resource_barriers(&[ResourceBarrier::EnhancedBuffer {
        resource: ResourceId(6),
        offset: 0,
        size: u64::MAX,
        sync_before: BarrierSync(1 << 9),
        sync_after: BarrierSync(1 << 9),
        access_before: BarrierAccess(0), // D3D12_BARRIER_ACCESS_COMMON
        access_after: BarrierAccess(0),  // D3D12_BARRIER_ACCESS_COMMON
    }])
    .unwrap();
    rec.copy_buffer_region(GpuVa(0x40_0000), GpuVa(0x30_0000), 64)
        .unwrap();
    // 6. Independently test `CopyBufferRegion -> WriteValue32(Immediate) -> CopyBufferRegion` on
    //    `c_mid` with NO caller barrier between them (verifies `vkCmdUpdateBuffer` pre/post sync
    //    on `PipelineStageFlags2::CLEAR` produces 0 SyncVal WAW/RAW hazards!).
    rec.write_value(
        GpuVa(0x30_0000),
        0xCAFE_BABE,
        ValueSize::U32,
        WriteValueFlags::Immediate,
    )
    .unwrap();
    rec.copy_buffer_region(GpuVa(0x40_0000), GpuVa(0x30_0000), 64)
        .unwrap();

    let list = rec.close().unwrap();
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(ds_bundle.unified_layout.tier());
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
            .expect("replay ds + enhanced barriers")
    };
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    let mut expected = vec![0x7Au8; 64];
    expected[0..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    assert_eq!(c_mid.read_bytes(0, 64).unwrap(), expected);
    assert_eq!(c_dst.read_bytes(0, 64).unwrap(), expected);
    env.assert_zero_vvl_errors("depth_stencil_clears_separate_planes_and_enhanced_barriers");
}

#[test]
fn vvl_query_reuse_inside_dynamic_rendering_and_multi_count_unaligned_resolve() {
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
    .unwrap();

    let occ_pool = OwnedQueryPool::new(Arc::clone(&env.device), QueryKind::Occlusion, 4).unwrap();
    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (q_out, q_out_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x10_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), q_out_b);
    resources.insert_pipeline(PipelineId(1), bundle.entry());
    resources.insert_query_pool(QueryHeapId(1), occ_pool.as_replay_pool());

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

    // Pass 1: use query slots 0 and 1.
    rec.begin_query(QueryHeapId(1), QueryKind::Occlusion, 0).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(1), QueryKind::Occlusion, 0).unwrap();

    rec.begin_query(QueryHeapId(1), QueryKind::Occlusion, 1).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(1), QueryKind::Occlusion, 1).unwrap();

    // Resolve BOTH slots (count = 2) into an 8-byte aligned offset AND a 4-byte unaligned offset!
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(1),
        kind: QueryKind::Occlusion,
        start_index: 0,
        count: 2,
        dst_va: GpuVa(0x10_0000),
    })
    .unwrap();
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(1),
        kind: QueryKind::Occlusion,
        start_index: 0,
        count: 2,
        dst_va: GpuVa(0x10_0014), // 4-byte aligned (not 8-byte) -> exercises scratch bounce!
    })
    .unwrap();

    // Pass 2: draw first so dynamic rendering is ACTIVE, then REUSE dirty query slot 0 inside
    // active dynamic rendering (must suspend, reset, and resume cleanly with LOAD_OP_LOAD!).
    rec.draw(3, 1, 0, 0).unwrap();
    rec.begin_query(QueryHeapId(1), QueryKind::Occlusion, 0).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(1), QueryKind::Occlusion, 0).unwrap();
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(1),
        kind: QueryKind::Occlusion,
        start_index: 0,
        count: 1,
        dst_va: GpuVa(0x10_0028),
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
            .expect("replay query reuse")
    };
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    let bytes = q_out.read_bytes(0, 48).unwrap();
    let s0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let s1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let u0 = u64::from_le_bytes(bytes[20..28].try_into().unwrap());
    let u1 = u64::from_le_bytes(bytes[28..36].try_into().unwrap());
    let reused = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    assert!(s0 >= 64 && s1 >= 64, "count=2 slots must both resolve: s0={s0} s1={s1}");
    assert_eq!((u0, u1), (s0, s1), "4-byte unaligned bounce must match aligned resolve");
    assert!(reused >= 64, "reused dirty slot 0 must resolve cleanly: reused={reused}");

    env.assert_zero_vvl_errors("query_reuse_inside_dynamic_rendering_and_multi_count");
}

#[test]
fn vvl_attachmentless_draw_footprint_offsets_predicated_copy_resource_and_errors() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };
    let attless = TestGraphicsBundle::build_with_options(
        Arc::clone(&env.device),
        PipelineLayoutMode::ForceFull160,
        TEST_FS_TRI_VS_SPIRV,
        VertexInputDesc::default(),
        false,
        true,
        false,
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        attless.unified_layout.tier(),
        Some(&attless.unified_layout),
    )
    .unwrap();

    // 8x8 source footprint where pixel (x, y) has R=x, G=y, B=0xAA, A=0xFF.
    let (mut src_fp, src_fp_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x10_0000);
    let mut fp_data = vec![0u8; 8 * 8 * 4];
    for y in 0..8 {
        for x in 0..8 {
            let o = (y * 8 + x) * 4;
            fp_data[o] = x as u8;
            fp_data[o + 1] = y as u8;
            fp_data[o + 2] = 0xAA;
            fp_data[o + 3] = 0xFF;
        }
    }
    src_fp.write_bytes(0, &fp_data).unwrap();
    let (mut dst_fp, dst_fp_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x20_0000);
    dst_fp.write_bytes(0, &[0u8; 8 * 8 * 4]).unwrap();
    let tex = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);

    let (mut pred_buf, pred_b) = make_host_bda_buffer(Arc::clone(&env.device), 16, 0x30_0000);
    pred_buf
        .write_bytes(0, &0x0000_0001_0000_0000u64.to_le_bytes())
        .unwrap();
    let (mut cr_src, cr_src_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x40_0000);
    cr_src.write_bytes(0, &[0xCCu8; 64]).unwrap();
    let (mut cr_dst_skip, cr_dst_skip_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x50_0000);
    cr_dst_skip.write_bytes(0, &[0x33u8; 64]).unwrap();
    let (mut cr_dst_run, cr_dst_run_b) = make_host_bda_buffer(Arc::clone(&env.device), 64, 0x60_0000);
    cr_dst_run.write_bytes(0, &[0x44u8; 64]).unwrap();
    let (ts_buf, ts_b) = make_host_bda_buffer(Arc::clone(&env.device), 32, 0x70_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_buffer(ResourceId(1), src_fp_b);
    resources.insert_buffer(ResourceId(2), dst_fp_b);
    resources.insert_image(ResourceId(3), tex.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_buffer(ResourceId(4), pred_b);
    resources.insert_buffer(ResourceId(5), cr_src_b);
    resources.insert_buffer(ResourceId(6), cr_dst_skip_b);
    resources.insert_buffer(ResourceId(7), cr_dst_run_b);
    resources.insert_buffer(ResourceId(8), ts_b);
    resources.insert_pipeline(PipelineId(1), attless.entry());

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    // 1. Attachmentless dynamic rendering draw (0 RTVs, no DSV).
    rec.set_render_targets(&[], None).unwrap();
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
    rec.draw(3, 1, 0, 0).unwrap();

    // 2. PlacedFootprint -> Subresource with non-zero `src_box` origin [4, 4, 0]..[8, 8, 1] into [0, 0, 0],
    //    then Subresource -> PlacedFootprint with non-zero `dst_origin` [4, 4, 0]!
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::Subresource {
            resource: ResourceId(3),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(1),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x10_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        src_box: Some(TextureBox {
            left: 4,
            top: 4,
            front: 0,
            right: 8,
            bottom: 8,
            back: 1,
        }),
    })
    .unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(2),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x20_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        dst_origin: [4, 4, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(3),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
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

    // 3. Predicated buffer CopyResource (skip on NotEqualZero, execute on EqualZero).
    rec.set_predication(GpuVa(0x30_0000), PredicationOp::NotEqualZero)
        .unwrap();
    rec.copy_resource(ResourceId(6), ResourceId(5)).unwrap();
    rec.set_predication(GpuVa(0x30_0000), PredicationOp::EqualZero)
        .unwrap();
    rec.copy_resource(ResourceId(7), ResourceId(5)).unwrap();
    rec.set_predication(GpuVa::NULL, PredicationOp::EqualZero).unwrap();

    // 4. WriteValue64 GpuTimestamp to a 4-byte aligned (non-8-byte) offset (`+4`).
    rec.write_value(
        GpuVa(0x70_0004),
        0,
        ValueSize::U64,
        WriteValueFlags::GpuTimestamp,
    )
    .unwrap();

    let list = rec.close().unwrap();
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    let mut replay = ReplayRecorder::new(attless.unified_layout.tier());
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
            .expect("replay attachmentless + footprint + predicated CopyResource")
    };
    cb.end();
    env.submit_and_wait(cb.cmd);
    drop(seg.scratch_batch);

    assert_eq!(seg.stats.rendering.begins, 1, "attachmentless draw must open rendering scope");

    // Verify bottom-right 4x4 of `dst_fp` received bottom-right 4x4 of `src_fp`, while (0,0) stayed 0!
    let out_fp = dst_fp.read_bytes(0, 8 * 8 * 4).unwrap();
    assert_eq!(&out_fp[0..4], &[0, 0, 0, 0], "(0,0) must remain untouched");
    for y in 4..8usize {
        for x in 4..8usize {
            let o = (y * 8 + x) * 4;
            assert_eq!(
                &out_fp[o..o + 4],
                &[x as u8, y as u8, 0xAA, 0xFF],
                "footprint src_box + dst_origin mismatch at ({x},{y})"
            );
        }
    }

    if ctx.predication.supports_conditional_rendering() {
        assert_eq!(cr_dst_skip.read_bytes(0, 64).unwrap(), vec![0x33u8; 64]);
        assert_eq!(cr_dst_run.read_bytes(0, 64).unwrap(), vec![0xCCu8; 64]);
    }

    let ts_bytes = ts_buf.read_bytes(4, 8).unwrap();
    let ts_val = u64::from_le_bytes(ts_bytes.try_into().unwrap());
    assert!(ts_val > 0, "4-byte aligned WriteValue64(GpuTimestamp) must write nonzero timestamp");

    // 5. Verify loud UnsupportedFeature errors for ExecuteIndirect root_args and indexed RECTLIST without GS.
    let mut err_rec = CommandRecorder::new(CommandListType::Direct);
    err_rec
        .execute_indirect(
            ExecuteIndirectDesc {
                signature: vk_cmd_ir::CommandSignatureId(1),
                kind: IndirectCommandKind::Draw,
                max_command_count: 1,
                arg_buffer_va: GpuVa(0x10_0000),
                arg_stride_bytes: 16,
                draw_arg_offset_bytes: 0,
                count_buffer_va: None,
                root_args: vk_cmd_ir::SliceRef::EMPTY,
            },
            &[IndirectRootArg {
                kind: IndirectRootArgKind::Constant,
                arg_byte_offset: 0,
                root_dword_offset: 0,
                num_dwords: 1,
            }],
        )
        .unwrap();
    let err_list = err_rec.close().unwrap();
    let err_cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `err_cb.cmd` is recording outside dynamic rendering.
    let err = unsafe {
        replay.replay_segment_into_raw_cmd(
            &mut ctx,
            err_cb.cmd,
            QueueRole::Direct,
            &mut resources,
            &err_list,
            &err_list.segments()[0],
        )
    }
    .err()
    .expect("ExecuteIndirect with root_args must return UnsupportedFeature");
    assert!(matches!(err, ReplayError::UnsupportedFeature(_)));
    err_cb.end();

    let mut rect_err_rec = CommandRecorder::new(CommandListType::Direct);
    rect_err_rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rect_err_rec
        .set_primitive_topology(PrimitiveTopology::RectList)
        .unwrap();
    rect_err_rec.draw_indexed(3, 1, 0, 0, 0).unwrap();
    let rect_err_list = rect_err_rec.close().unwrap();
    let rect_err_cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `rect_err_cb.cmd` is recording outside dynamic rendering.
    let err2 = unsafe {
        replay.replay_segment_into_raw_cmd(
            &mut ctx,
            rect_err_cb.cmd,
            QueueRole::Direct,
            &mut resources,
            &rect_err_list,
            &rect_err_list.segments()[0],
        )
    }
    .err()
    .expect("indexed RECTLIST without GS must return UnsupportedFeature");
    assert!(matches!(err2, ReplayError::UnsupportedFeature(_)));
    rect_err_cb.end();

    env.assert_zero_vvl_errors("attachmentless_footprint_predicated_copy_resource_and_errors");
}

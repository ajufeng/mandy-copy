//! Integration tests for `RecordedCommandList` immutability, post-record isolation,
//! `WaitValue` segment splitting, `CommandAllocator` lifecycle, bundle replay, and copy clipping.

use std::sync::Arc;

use vk_cmd_ir::{
    ActiveQuery, Command, CommandAllocator, CommandListType, CommandRecorder, CommandSignatureId,
    CompareOp, CopyClipResult, CopyTextureRegionDesc, DebugMarkerKind, DescriptorHeapBinding,
    DescriptorHeapId, DescriptorHeapKind, DescriptorHeapsBinding, DiscardRegionInput,
    ExecuteIndirectDesc, FULL_QUAD_SAMPLE_MASK, GpuVa, IndexBufferView, IndexFormat,
    IndirectCommandKind, IndirectRootArg, IndirectRootArgKind, IrError, PipelineBindPoint,
    PipelineId, PipelineSyncFlags, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind,
    RenderTargetView, ResolveSubresourceDesc, ResourceId, RestoreOp, ScissorRect, SliceRef,
    TextureBox, TextureCopyLocation, TextureShape, ValueSize, Viewport, record_bundle,
};

#[test]
fn execute_same_list_twice_and_survive_recorder_reset_and_drop() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_graphics_pipeline(PipelineId(7)).unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[10, 20, 30])
        .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    let snap1 = rec.close().unwrap();

    // Executing the same list twice (including concurrently across threads) sees identical data.
    let run_a = Arc::clone(&snap1);
    let run_b = Arc::clone(&snap1);
    let handle = std::thread::spawn(move || (run_b.commands().len(), run_b.segments().len()));
    assert_eq!(run_a.commands().len(), 3);
    assert_eq!(handle.join().unwrap(), (3, 1));

    // Resetting and re-recording into the same recorder MUST NOT mutate `snap1`.
    rec.reset().unwrap();
    rec.set_graphics_pipeline(PipelineId(99)).unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[999])
        .unwrap();
    rec.draw(6, 2, 0, 0).unwrap();
    let snap2 = rec.close().unwrap();

    // Title release-after-enqueue: dropping the recorder leaves both snapshots valid.
    drop(rec);

    assert_ne!(snap1.generation(), snap2.generation());
    if let Command::SetRootData { values, .. } = snap1.commands()[1] {
        assert_eq!(snap1.arena().get(values), &[10, 20, 30]);
    } else {
        panic!("expected SetRootData in snap1");
    }
    if let Command::SetRootData { values, .. } = snap2.commands()[1] {
        assert_eq!(snap2.arena().get(values), &[999]);
    } else {
        panic!("expected SetRootData in snap2");
    }
}

#[test]
fn post_record_caller_mutation_is_isolated() {
    let mut rtvs = [RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0x1000_0000),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }];
    let mut viewports = [Viewport {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let mut root_vals = [0x1111_2222u32, 0x3333_4444u32];

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&rtvs, None).unwrap();
    rec.set_viewports(&viewports).unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 4, &root_vals)
        .unwrap();

    // Mutate caller-owned CPU RTV descriptors, viewports, and root constants immediately!
    rtvs[0].resource = ResourceId(999);
    rtvs[0].dxgi_format = 999;
    viewports[0].width = 1.0;
    root_vals[0] = 0xDEAD_BEEF;
    assert_eq!(rtvs[0].dxgi_format, 999);
    assert_eq!(viewports[0].width, 1.0);
    assert_eq!(root_vals[0], 0xDEAD_BEEF);

    let snap = rec.close().unwrap();
    let final_state = snap.final_state().unwrap();
    assert_eq!(
        final_state.render_targets(snap.arena())[0].resource,
        ResourceId(1)
    );
    assert_eq!(final_state.render_targets(snap.arena())[0].dxgi_format, 28);
    assert_eq!(final_state.viewports(snap.arena())[0].width, 1920.0);
    assert_eq!(
        final_state.graphics_root_dword(snap.arena(), 4),
        Some(0x1111_2222)
    );
}

#[test]
fn wait_value_mid_list_split_preserves_state_pso_sample_mask_order_and_queries() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    let heaps = DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(1),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x0010_0000),
            num_descriptors: 4096,
            stride_bytes: 32,
        }),
        sampler: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(2),
            kind: DescriptorHeapKind::Sampler,
            gpu_va: GpuVa(0x0020_0000),
            num_descriptors: 256,
            stride_bytes: 16,
        }),
    };
    let rtv = RenderTargetView {
        resource: ResourceId(10),
        base_va: GpuVa(0x2_0000_0000),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let vp = Viewport {
        x: 0.0,
        y: 0.0,
        width: 1280.0,
        height: 720.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let sc = ScissorRect {
        left: 0,
        top: 0,
        right: 1280,
        bottom: 720,
    };

    rec.set_descriptor_heaps(heaps).unwrap();
    rec.set_graphics_pipeline(PipelineId(42)).unwrap();
    rec.set_sample_mask_raw((1u64 << 0) | (1u64 << 48)).unwrap(); // 0b1001 = 0x9
    // Compute PSO must preserve active sample mask!
    rec.set_compute_pipeline(PipelineId(77)).unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 2, &[0xAA, 0xBB])
        .unwrap();
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.set_viewports(&[vp]).unwrap();
    rec.set_scissors(&[sc]).unwrap();
    rec.set_depth_bounds(0.1, 0.9).unwrap();
    rec.set_predication(GpuVa(0x3_0000_0000), PredicationOp::NotEqualZero)
        .unwrap();
    rec.begin_query(QueryHeapId(5), QueryKind::Occlusion, 3)
        .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // First mid-list WaitValue splits Segment 0 -> Segment 1.
    rec.wait_value(
        GpuVa(0x4_0000_0000),
        1,
        u64::MAX,
        CompareOp::Ge,
        ValueSize::U64,
    )
    .unwrap();
    rec.draw(6, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(5), QueryKind::Occlusion, 3)
        .unwrap();

    // Binding a new graphics PSO resets sample_mask back to 0x0F before second WaitValue.
    rec.set_graphics_pipeline(PipelineId(43)).unwrap();
    rec.set_predication(GpuVa::NULL, PredicationOp::NotEqualZero)
        .unwrap();
    rec.draw(9, 1, 0, 0).unwrap();
    rec.wait_value(
        GpuVa(0x4_0000_0008),
        2,
        0xFFFF_FFFF,
        CompareOp::Eq,
        ValueSize::U32,
    )
    .unwrap();
    rec.draw(12, 1, 0, 0).unwrap();

    let snap = rec.close().unwrap();
    assert!(snap.has_wait_splits());
    assert_eq!(snap.segments().len(), 3);

    // Segment 0: ends strictly before first WaitValue.
    let seg0 = &snap.segments()[0];
    assert_eq!(seg0.entry_wait, None);
    assert_eq!(seg0.entry_state, None);
    assert!(seg0.has_gpu_work);
    assert!(!snap
        .segment_commands(seg0)
        .iter()
        .any(|c| matches!(c, Command::WaitValue { .. })));

    // Segment 1: gated on first WaitValue, carries full state + PSO-before-sample-mask + open query.
    let seg1 = &snap.segments()[1];
    let wait1 = seg1.entry_wait.expect("seg1 must carry WaitValue gate");
    assert_eq!(wait1.va, GpuVa(0x4_0000_0000));
    assert!(wait1.is_satisfied_by(1));
    assert!(!wait1.is_satisfied_by(0));

    let st1 = seg1.entry_state.expect("seg1 must carry StateSnapshot");
    assert_eq!(st1.graphics_pipeline, Some(PipelineId(42)));
    assert_eq!(st1.compute_pipeline, Some(PipelineId(77)));
    assert_eq!(st1.sample_mask, 0x9);
    assert!(st1.sample_mask_after_graphics_pso);
    assert_eq!(st1.depth_bounds, Some((0.1, 0.9)));
    assert_eq!(
        st1.predication,
        Some((GpuVa(0x3_0000_0000), PredicationOp::NotEqualZero))
    );
    assert_eq!(
        st1.active_queries(snap.arena()),
        &[ActiveQuery {
            heap: QueryHeapId(5),
            kind: QueryKind::Occlusion,
            index: 3,
        }]
    );

    let mut ops1 = Vec::new();
    st1.emit_restore_ops(snap.arena(), |op| ops1.push(op));
    let heaps_idx = ops1
        .iter()
        .position(|op| matches!(op, RestoreOp::SetDescriptorHeaps(_)))
        .unwrap();
    let gfx_idx = ops1
        .iter()
        .position(|op| matches!(op, RestoreOp::SetGraphicsPipeline(PipelineId(42))))
        .unwrap();
    let mask_idx = ops1
        .iter()
        .position(|op| matches!(op, RestoreOp::SetSampleMask(0x9)))
        .unwrap();
    let root_idx = ops1
        .iter()
        .position(|&op| {
            matches!(
                op,
                RestoreOp::SetRootData {
                    bind_point: PipelineBindPoint::Graphics,
                    offset_dwords: 2,
                    values: [0xAA, 0xBB],
                }
            )
        })
        .unwrap();
    let query_idx = ops1
        .iter()
        .position(|op| matches!(op, RestoreOp::ResumeQuery(_)))
        .unwrap();
    assert!(heaps_idx < root_idx);
    assert!(gfx_idx < mask_idx);
    assert!(mask_idx < query_idx);

    // Segment 2: graphics PSO 43 reset sample_mask to 0xF, predication cleared, query closed.
    let seg2 = &snap.segments()[2];
    let st2 = seg2.entry_state.expect("seg2 must carry StateSnapshot");
    assert_eq!(st2.graphics_pipeline, Some(PipelineId(43)));
    assert_eq!(st2.sample_mask, FULL_QUAD_SAMPLE_MASK);
    assert!(!st2.sample_mask_after_graphics_pso);
    assert_eq!(st2.predication, None);
    assert!(st2.active_queries(snap.arena()).is_empty());
}

#[test]
fn leading_consecutive_and_trailing_wait_values_are_preserved() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.wait_value(GpuVa(0x10), 1, u64::MAX, CompareOp::Eq, ValueSize::U64)
        .unwrap();
    rec.wait_value(GpuVa(0x20), 2, u64::MAX, CompareOp::Eq, ValueSize::U64)
        .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.wait_value(GpuVa(0x30), 3, u64::MAX, CompareOp::Eq, ValueSize::U64)
        .unwrap();

    let snap = rec.close().unwrap();
    assert_eq!(snap.segments().len(), 3);
    assert_eq!(snap.segments()[0].entry_wait.unwrap().va, GpuVa(0x10));
    assert_eq!(
        snap.segments()[0].entry_state.unwrap().graphics_pipeline,
        Some(PipelineId(1))
    );
    assert_eq!(snap.segments()[1].entry_wait.unwrap().va, GpuVa(0x20));
    assert_eq!(snap.segment_commands(&snap.segments()[1]).len(), 1);
    assert_eq!(snap.segments()[2].entry_wait.unwrap().va, GpuVa(0x30));
    assert_eq!(snap.segment_commands(&snap.segments()[2]).len(), 0);
}

#[test]
fn bundle_recording_and_replay_enforces_d3d12_postconditions() {
    let heap_a = DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(10),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x1000_0000),
            num_descriptors: 1024,
            stride_bytes: 32,
        }),
        sampler: None,
    };
    let heap_b = DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(20),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x2000_0000),
            num_descriptors: 1024,
            stride_bytes: 32,
        }),
        sampler: None,
    };

    // Disallowed command inside bundle returns an error.
    let bad = record_bundle(|b| {
        b.global_pipeline_sync(PipelineSyncFlags::FULL)?;
        Ok(())
    });
    assert_eq!(bad.unwrap_err(), IrError::CommandDisallowedInBundle);

    // Valid bundle sets heaps, graphics PSO, sample mask, root data, IB, indirect, and draws.
    let bundle = record_bundle(|b| {
        b.set_descriptor_heaps(heap_a)?;
        b.set_graphics_pipeline(PipelineId(55))?;
        b.set_sample_mask(0x3)?;
        b.set_root_data(PipelineBindPoint::Graphics, 0, &[7, 8, 9])?;
        b.set_primitive_topology(PrimitiveTopology::RectList)?;
        b.set_index_buffer(IndexBufferView {
            va: GpuVa(0x5000),
            size_bytes: 64,
            format: IndexFormat::U16,
        })?;
        b.execute_indirect(
            ExecuteIndirectDesc {
                signature: CommandSignatureId(1),
                kind: IndirectCommandKind::DrawIndexed,
                max_command_count: 4,
                arg_buffer_va: GpuVa(0x6000),
                arg_stride_bytes: 20,
                draw_arg_offset_bytes: 0,
                count_buffer_va: None,
                root_args: SliceRef::EMPTY,
            },
            &[IndirectRootArg {
                arg_byte_offset: 0,
                root_dword_offset: 3,
                num_dwords: 1,
                kind: IndirectRootArgKind::Constant,
            }],
        )?;
        b.draw_indexed(6, 1, 0, 0, 0)?;
        Ok(())
    })
    .unwrap();

    // Nested bundle execution is rejected.
    let mut nested = CommandRecorder::new_bundle();
    assert_eq!(
        nested.execute_bundle(&bundle).unwrap_err(),
        IrError::NestedBundleDisallowed
    );

    // Non-bundle passed to execute_bundle is rejected.
    let mut direct_list = CommandRecorder::new(CommandListType::Direct);
    let closed_direct = direct_list.close().unwrap();
    let mut parent_check = CommandRecorder::new(CommandListType::Direct);
    assert_eq!(
        parent_check.execute_bundle(&closed_direct).unwrap_err(),
        IrError::BundleOnlyOperation
    );

    // Incompatible parent descriptor heap is rejected.
    let mut mismatched_parent = CommandRecorder::new(CommandListType::Direct);
    mismatched_parent.set_descriptor_heaps(heap_b).unwrap();
    assert_eq!(
        mismatched_parent.execute_bundle(&bundle).unwrap_err(),
        IrError::IncompatibleBundleDescriptorHeaps
    );

    // Compatible parent merges bundle commands and retains bundle's state postconditions.
    let mut parent = CommandRecorder::new(CommandListType::Direct);
    parent.set_descriptor_heaps(heap_a).unwrap();
    parent.execute_bundle(&bundle).unwrap();

    assert_eq!(parent.state().graphics_pipeline(), Some(PipelineId(55)));
    assert_eq!(parent.state().sample_mask(), 0x3);

    // Dropping the bundle before closing/reading parent proves zero arena lifetime coupling.
    drop(bundle);

    let snap = parent.close().unwrap();
    let st = snap.final_state().unwrap();
    assert_eq!(st.graphics_pipeline, Some(PipelineId(55)));
    assert_eq!(st.sample_mask, 0x3);
    assert_eq!(st.primitive_topology, Some(PrimitiveTopology::RectList));
    assert_eq!(st.graphics_root_dword(snap.arena(), 0), Some(7));
    assert_eq!(st.graphics_root_dword(snap.arena(), 2), Some(9));
    let indirect_cmd = snap
        .commands()
        .iter()
        .find_map(|c| match *c {
            Command::ExecuteIndirect(r) => Some(r),
            _ => None,
        })
        .expect("ExecuteIndirect merged into parent");
    let desc = snap.arena().get_one(indirect_cmd);
    assert_eq!(snap.arena().get(desc.root_args).len(), 1);
    assert_eq!(snap.arena().get(desc.root_args)[0].root_dword_offset, 3);
}

#[test]
fn copy_texture_region_clipped_drops_empty_and_records_clipped_box() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    let bc7 = TextureShape::flat_2d(98, 128, 128, 8);
    let scratch = TextureShape::flat_2d(3, 32, 32, 1);

    // Empty fit: dropped cleanly without emitting any command.
    let dropped = rec
        .copy_texture_region_clipped(CopyTextureRegionDesc {
            dst: TextureCopyLocation::Subresource {
                resource: ResourceId(1),
                subresource_index: 2, // 32x32 texels = 8x8 blocks
                shape: bc7,
            },
            dst_origin: [32, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: ResourceId(2),
                subresource_index: 0,
                shape: scratch,
            },
            src_box: None,
        })
        .unwrap();
    assert_eq!(dropped, CopyClipResult::DroppedEmpty);

    // Clipped fit: records CopyTextureRegion with clipped src_box (0..16, 0..16, 0..1).
    let clipped = rec
        .copy_texture_region_clipped(CopyTextureRegionDesc {
            dst: TextureCopyLocation::Subresource {
                resource: ResourceId(1),
                subresource_index: 1, // 64x64 texels = 16x16 blocks
                shape: bc7,
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: ResourceId(2),
                subresource_index: 0,
                shape: scratch,
            },
            src_box: None,
        })
        .unwrap();
    let expected_box = TextureBox {
        left: 0,
        top: 0,
        front: 0,
        right: 16,
        bottom: 16,
        back: 1,
    };
    assert_eq!(clipped, CopyClipResult::Clipped(expected_box));

    let snap = rec.close().unwrap();
    assert_eq!(snap.commands().len(), 1);
    if let Command::CopyTextureRegion(desc_ref) = snap.commands()[0] {
        assert_eq!(snap.arena().get_one(desc_ref).src_box, Some(expected_box));
    } else {
        panic!("expected CopyTextureRegion");
    }
}

#[test]
fn allocator_reset_and_acquire_handle_weak_references_without_panic() {
    let alloc = CommandAllocator::new(CommandListType::Direct);
    let mut rec = CommandRecorder::from_allocator(alloc);
    rec.draw(3, 1, 0, 0).unwrap();
    let snap = rec.close().unwrap();
    let weak = Arc::downgrade(&snap);

    // Allocator refuses reset while strong snapshot is held.
    assert_eq!(
        rec.allocator_mut().reset(),
        Err(IrError::AllocatorBusy { in_flight: 1 })
    );

    // Drop strong handle while keeping Weak alive: strong_count == 1, weak_count == 1.
    drop(snap);
    assert_eq!(rec.allocator_stats().in_flight_buffers, 1);
    assert_eq!(
        rec.allocator_mut().reset(),
        Err(IrError::AllocatorBusy { in_flight: 1 })
    );

    // Resetting must NOT panic when a Weak exists — it must allocate a fresh buffer instead.
    rec.reset().unwrap();
    assert_eq!(rec.allocator_stats().fresh_allocations, 2);
    assert_eq!(rec.allocator_stats().recycled_reuses, 0);
    rec.draw(6, 1, 0, 0).unwrap();
    let snap2 = rec.close().unwrap();

    // Dropping both Weak and snap2 makes both buffers reclaimable cleanly.
    drop(weak);
    drop(snap2);
    assert_eq!(rec.allocator_mut().reset(), Ok(()));

    rec.reset().unwrap();
    assert_eq!(rec.allocator_stats().recycled_reuses, 1);
    let recovered = rec.into_allocator();
    assert_eq!(recovered.stats().in_flight_buffers, 0);
    assert_eq!(recovered.stats().pooled_buffers, 2);
}

#[test]
fn bundle_rejects_unbound_parent_heaps_preserves_other_heap_and_requires_direct_list() {
    let cbv_heap = DescriptorHeapBinding {
        heap: DescriptorHeapId(10),
        kind: DescriptorHeapKind::CbvSrvUav,
        gpu_va: GpuVa(0x1000_0000),
        num_descriptors: 1024,
        stride_bytes: 32,
    };
    let smp_heap = DescriptorHeapBinding {
        heap: DescriptorHeapId(20),
        kind: DescriptorHeapKind::Sampler,
        gpu_va: GpuVa(0x2000_0000),
        num_descriptors: 256,
        stride_bytes: 16,
    };

    // Bundle binds ONLY CBV/SRV/UAV heap (sampler: None).
    let bundle = record_bundle(|b| {
        b.set_descriptor_heaps(DescriptorHeapsBinding {
            cbv_srv_uav: Some(cbv_heap),
            sampler: None,
        })?;
        b.draw(3, 1, 0, 0)?;
        Ok(())
    })
    .unwrap();

    // Parent with NO descriptor heaps bound must reject the bundle!
    let mut no_heap_parent = CommandRecorder::new(CommandListType::Direct);
    assert_eq!(
        no_heap_parent.execute_bundle(&bundle).unwrap_err(),
        IrError::IncompatibleBundleDescriptorHeaps
    );

    // Parent with BOTH CBV + Sampler heaps bound must keep its Sampler heap intact!
    let mut both_heaps_parent = CommandRecorder::new(CommandListType::Direct);
    both_heaps_parent
        .set_descriptor_heaps(DescriptorHeapsBinding {
            cbv_srv_uav: Some(cbv_heap),
            sampler: Some(smp_heap),
        })
        .unwrap();
    both_heaps_parent.execute_bundle(&bundle).unwrap();
    let active_heaps = both_heaps_parent.state().descriptor_heaps().unwrap();
    assert_eq!(active_heaps.cbv_srv_uav, Some(cbv_heap));
    assert_eq!(
        active_heaps.sampler,
        Some(smp_heap),
        "bundle binding only CBV heap must not clobber parent's Sampler heap"
    );
    let snap = both_heaps_parent.close().unwrap();
    let set_heap_count = snap
        .commands()
        .iter()
        .filter(|c| matches!(c, Command::SetDescriptorHeaps(_)))
        .count();
    assert_eq!(
        set_heap_count, 1,
        "redundant bundle SetDescriptorHeaps must not be re-emitted to overwrite parent heaps"
    );

    // Compute and Copy recorders must reject execute_bundle (Direct-only in D3D12).
    let mut compute_rec = CommandRecorder::new(CommandListType::Compute);
    assert_eq!(
        compute_rec.execute_bundle(&bundle).unwrap_err(),
        IrError::DirectListRequired
    );
    let mut copy_rec = CommandRecorder::new(CommandListType::Copy);
    assert_eq!(
        copy_rec.execute_bundle(&bundle).unwrap_err(),
        IrError::DirectListRequired
    );
    // Copy list must also reject binding an initial pipeline on reset.
    assert_eq!(
        copy_rec.reset_with_pipeline(Some(PipelineId(1))).unwrap_err(),
        IrError::PipelineDisallowedOnCopyList
    );
}

#[test]
fn leading_debug_marker_before_wait_value_is_preserved() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.debug_marker(DebugMarkerKind::BeginEvent, 0xFF00_00FF, "frame")
        .unwrap();
    rec.wait_value(
        GpuVa(0x1000),
        1,
        u64::MAX,
        CompareOp::Ge,
        ValueSize::U64,
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.debug_marker(DebugMarkerKind::EndEvent, 0, "").unwrap();

    let snap = rec.close().unwrap();
    assert_eq!(snap.segments().len(), 2);

    // Segment 0 preserves BeginEvent strictly before the WaitValue!
    let seg0_cmds = snap.segment_commands(&snap.segments()[0]);
    assert_eq!(seg0_cmds.len(), 1);
    assert!(matches!(
        seg0_cmds[0],
        Command::DebugMarker {
            kind: DebugMarkerKind::BeginEvent,
            ..
        }
    ));

    // Segment 1 carries the WaitValue gate, Draw, and matching EndEvent.
    assert_eq!(snap.segments()[1].entry_wait.unwrap().va, GpuVa(0x1000));
    let seg1_cmds = snap.segment_commands(&snap.segments()[1]);
    assert_eq!(seg1_cmds.len(), 2);
    assert!(matches!(seg1_cmds[0], Command::Draw { .. }));
    assert!(matches!(
        seg1_cmds[1],
        Command::DebugMarker {
            kind: DebugMarkerKind::EndEvent,
            ..
        }
    ));
}

#[test]
fn resolve_subresource_and_discard_resource_record_isolate_and_reject_in_bundles() {
    let resolve_desc = ResolveSubresourceDesc {
        dst: ResourceId(101),
        dst_subresource: 2,
        src: ResourceId(102),
        src_subresource: 0,
        dxgi_format: 28,
    };
    let mut rects = [ScissorRect {
        left: 16,
        top: 32,
        right: 256,
        bottom: 128,
    }];

    // Both commands are disallowed inside D3D12-X bundles.
    assert_eq!(
        record_bundle(|b| b.resolve_subresource(resolve_desc)).unwrap_err(),
        IrError::CommandDisallowedInBundle
    );
    assert_eq!(
        record_bundle(|b| b.discard_resource(ResourceId(101), None)).unwrap_err(),
        IrError::CommandDisallowedInBundle
    );

    // Record on a Direct list: ResolveSubresource + whole-resource Discard + regional Discard.
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.resolve_subresource(resolve_desc).unwrap();
    rec.discard_resource(ResourceId(101), None).unwrap();
    rec.discard_resource(
        ResourceId(102),
        Some(DiscardRegionInput {
            first_subresource: 1,
            num_subresources: 3,
            rects: &rects,
        }),
    )
    .unwrap();

    // Mutate caller rect slice after recording to verify arena snapshot isolation.
    rects[0].right = 9999;
    assert_eq!(rects[0].right, 9999);

    let snap = rec.close().unwrap();
    assert_eq!(snap.commands().len(), 3);
    assert_eq!(snap.segments().len(), 1);
    assert!(snap.segments()[0].has_gpu_work);

    match snap.commands()[0] {
        Command::ResolveSubresource(r) => {
            assert!(snap.commands()[0].is_gpu_work());
            assert!(!snap.commands()[0].is_allowed_in_bundle());
            assert_eq!(*snap.arena().get_one(r), resolve_desc);
        }
        other => panic!("expected ResolveSubresource, got {other:?}"),
    }

    match snap.commands()[1] {
        Command::DiscardResource(r) => {
            assert!(snap.commands()[1].is_gpu_work());
            assert!(!snap.commands()[1].is_allowed_in_bundle());
            let d = snap.arena().get_one(r);
            assert_eq!(d.resource, ResourceId(101));
            assert!(d.region.is_none());
        }
        other => panic!("expected DiscardResource (whole), got {other:?}"),
    }

    match snap.commands()[2] {
        Command::DiscardResource(r) => {
            let d = snap.arena().get_one(r);
            assert_eq!(d.resource, ResourceId(102));
            let reg = d.region.expect("expected DiscardRegion");
            assert_eq!(reg.first_subresource, 1);
            assert_eq!(reg.num_subresources, 3);
            let stored_rects = snap.arena().get(reg.rects);
            assert_eq!(stored_rects.len(), 1);
            assert_eq!(stored_rects[0].right, 256);
        }
        other => panic!("expected DiscardResource (region), got {other:?}"),
    }
}

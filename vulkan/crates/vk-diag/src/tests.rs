use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use vk_backend::{DeviceFaultReport, QueueRole};
use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, BuildRaytracingAsDesc, ClearDepthStencilFlags,
    Command, CommandListType, CommandRecorder, CommandSignatureId, CompareOp,
    CopyTextureRegionDesc, DebugMarkerKind, DepthStencilView, DepthStencilViewFlags,
    DescriptorHeapBinding, DescriptorHeapId, DescriptorHeapKind, DescriptorHeapsBinding,
    DiscardRegionInput, ExecuteIndirectDesc, GpuVa, IndexBufferView, IndexFormat,
    IndirectCommandKind, IndirectRootArg, IndirectRootArgKind, PipelineBindPoint, PipelineId,
    PipelineSyncFlags, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind,
    RaytracingAsKind, RaytracingGeometryInput, RenderTargetView, ResolveQueryDesc,
    ResolveSubresourceDesc, ResourceBarrier, ResourceId, ResourceStates, ScissorRect,
    SliceRef, TextureBox, TextureCopyLocation, TextureShape, ValueSize, VertexBufferView,
    Viewport, WriteValueFlags, XdxrBoxFormat,
};
use vk_memory::MemoryBackingKind;
use vk_replay::{BreadcrumbKind, BreadcrumbRing};
use vk_scheduler::{GateStats, SchedulerStats};

use super::*;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    p.push(format!("leonida_vk_diag_{tag}_{pid}_{nanos}"));
    p
}

#[test]
fn config_parses_all_valid_switches_without_warnings() {
    let env: BTreeMap<&str, &str> = BTreeMap::from([
        (ENV_SYNC_EVERY_DRAW, "true"),
        (ENV_FORCE_STRATEGY, "device_local_staged"),
        (ENV_FORCE_MONO_PSO, "1"),
        (ENV_DUMP_SHADER, "0xdeadbeef, 42, cafebabe"),
        (ENV_CRASH_DIR, "/tmp/leonida-crashes/run1"),
        (ENV_CAPTURE_FRAME, "12345"),
        (ENV_BISECT_RANGE, "10..=25"),
        (ENV_LOG_SUBMITS, "yes"),
    ]);

    let (cfg, warnings) = DiagConfig::from_lookup(|k| env.get(k).map(|v| (*v).to_owned()));
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    assert!(cfg.is_any_enabled());
    assert!(cfg.sync_every_draw);
    assert_eq!(cfg.force_strategy, Some(ForcedStrategy::DeviceLocalStaged));
    assert_eq!(
        cfg.force_strategy.unwrap().to_memory_backing_kind(),
        MemoryBackingKind::DeviceLocalStagedSparse
    );
    assert!(cfg.force_mono_pso);
    assert_eq!(
        cfg.dump_shader,
        ShaderDumpFilter::Hashes(vec![0xdeadbeef, 42, 0xcafebabe])
    );
    assert!(cfg.dump_shader.matches(0xdeadbeef));
    assert!(cfg.dump_shader.matches(42));
    assert!(!cfg.dump_shader.matches(999));
    assert_eq!(cfg.crash_dir, Some(PathBuf::from("/tmp/leonida-crashes/run1")));
    assert_eq!(cfg.capture_frame, Some(12345));
    assert_eq!(cfg.bisect_range, Some(10..=25));
    assert!(cfg.log_submits);
}

#[test]
fn config_parses_bisect_variants_and_tolerates_garbage() {
    let (c_half, w1) = DiagConfig::from_lookup(|k| match k {
        ENV_BISECT_RANGE => Some("5..10".to_owned()),
        ENV_FORCE_STRATEGY => Some("RebarHostSparse".to_owned()),
        ENV_DUMP_SHADER => Some("all".to_owned()),
        _ => None,
    });
    assert!(w1.is_empty());
    assert_eq!(c_half.bisect_range, Some(5..=9));
    assert_eq!(c_half.force_strategy, Some(ForcedStrategy::RebarHostSparse));
    assert_eq!(
        c_half.force_strategy.unwrap().to_memory_backing_kind(),
        MemoryBackingKind::RebarHostSparse
    );
    assert_eq!(c_half.dump_shader, ShaderDumpFilter::All);
    assert!(c_half.dump_shader.matches(0x1234));

    let (c_single, w2) = DiagConfig::from_lookup(|k| match k {
        ENV_BISECT_RANGE => Some("77".to_owned()),
        _ => None,
    });
    assert!(w2.is_empty());
    assert_eq!(c_single.bisect_range, Some(77..=77));

    let garbage: BTreeMap<&str, &str> = BTreeMap::from([
        (ENV_SYNC_EVERY_DRAW, "maybe"),
        (ENV_FORCE_STRATEGY, "magic_tier"),
        (ENV_FORCE_MONO_PSO, "2"),
        (ENV_DUMP_SHADER, "0x1234,not_a_hex_!@#"),
        (ENV_CRASH_DIR, "/tmp/safe/../../etc/passwd"),
        (ENV_CAPTURE_FRAME, "-5"),
        (ENV_BISECT_RANGE, "20..=10"),
        (ENV_LOG_SUBMITS, "nah"),
    ]);
    let (cfg, warnings) = DiagConfig::from_lookup(|k| garbage.get(k).map(|v| (*v).to_owned()));
    assert_eq!(warnings.len(), 8, "expected 8 warnings, got {warnings:?}");
    assert!(!cfg.sync_every_draw);
    assert_eq!(cfg.force_strategy, None);
    assert!(!cfg.force_mono_pso);
    assert_eq!(cfg.dump_shader, ShaderDumpFilter::Hashes(vec![0x1234]));
    assert_eq!(cfg.crash_dir, None);
    assert_eq!(cfg.capture_frame, None);
    assert_eq!(cfg.bisect_range, None);
    assert!(!cfg.log_submits);
}

#[test]
fn api_ring_wraparound_and_concurrent_push_snapshot() {
    let ring = ApiTraceRing::with_capacity(16);
    assert_eq!(ring.capacity(), 16);
    assert!(ring.snapshot().is_empty());

    for i in 0..40u64 {
        let seq = ring.push_with_timestamp_ns(
            i * 100,
            ApiEventKind::ExecuteCommandLists,
            Some(QueueRole::Direct),
            i + 1,
            [i, i * 2],
        );
        assert_eq!(seq, i + 1);
    }

    let snap = ring.snapshot();
    assert_eq!(snap.len(), 16);
    assert_eq!(snap.first().unwrap().seq, 25);
    assert_eq!(snap.last().unwrap().seq, 40);
    for w in snap.windows(2) {
        assert_eq!(w[1].seq, w[0].seq + 1);
    }

    // Concurrent multi-thread writers + concurrent snapshot readers.
    let shared = Arc::new(ApiTraceRing::with_capacity(256));
    let mut handles = Vec::new();
    for tid in 0..4u64 {
        let r = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            for n in 0..500u64 {
                r.push(
                    ApiEventKind::SignalFence,
                    Some(QueueRole::AsyncCompute),
                    n,
                    [tid, n],
                );
            }
        }));
    }
    let reader_ring = Arc::clone(&shared);
    let reader = thread::spawn(move || {
        for _ in 0..64 {
            let s = reader_ring.snapshot();
            for w in s.windows(2) {
                assert!(w[0].seq < w[1].seq, "snapshot must stay strictly chronological");
            }
        }
    });
    for h in handles {
        h.join().unwrap();
    }
    reader.join().unwrap();
    assert_eq!(shared.latest_seq(), 2000);
    assert_eq!(shared.snapshot().len(), 256);
}

#[test]
fn telemetry_counters_percentiles_json_and_hud() {
    let rec = TelemetryRecorder::with_frame_window(128);
    assert_eq!(rec.frame_window_capacity(), 128);

    for us in 1..=100u64 {
        rec.record_frame_time_us(us * 100);
    }
    rec.inc_frames_presented();
    rec.inc_submits(4);
    rec.inc_draws(320);
    rec.inc_dispatches(16);
    rec.inc_pso_hits(90);
    rec.inc_pso_misses(10);
    rec.inc_pso_slow_builds_500ms(1);
    rec.inc_veh_faults(7);
    rec.inc_dirty_frames_scanned(512);
    rec.add_staging_bytes(4 * 1024 * 1024);
    rec.inc_quiescence_releases(2);
    rec.inc_device_lost();
    rec.record_present(Duration::from_micros(10_000));

    let snap = rec.snapshot();
    assert_eq!(snap.frames_presented, 2);
    assert_eq!(snap.submits_total, 4);
    assert_eq!(snap.draws_total, 320);
    assert_eq!(snap.dispatches_total, 16);
    assert_eq!(snap.pso_hits, 90);
    assert_eq!(snap.pso_misses, 10);
    assert_eq!(snap.pso_slow_builds_500ms, 1);
    assert_eq!(snap.veh_faults, 7);
    assert_eq!(snap.dirty_frames_scanned, 512);
    assert_eq!(snap.staging_bytes, 4 * 1024 * 1024);
    assert_eq!(snap.quiescence_releases, 2);
    assert_eq!(snap.device_lost_count, 1);
    assert!((snap.pso_hit_rate() - 0.9).abs() < 1e-9);

    // Exact percentile test on clean 1..=100 sequence.
    let stats = FrameTimeStats::from_samples(&(1..=100u64).collect::<Vec<_>>());
    assert_eq!(stats.sample_count, 100);
    assert_eq!(stats.min_us, 1);
    assert_eq!(stats.p50_us, 50);
    assert_eq!(stats.p95_us, 95);
    assert_eq!(stats.p99_us, 99);
    assert_eq!(stats.max_us, 100);

    let json = snap.to_json().expect("telemetry JSON must serialize");
    let parsed: TelemetrySnapshot = serde_json::from_str(&json).expect("JSON round-trip");
    assert_eq!(parsed, snap);

    let hud = snap.format_hud_line();
    assert!(!hud.contains('\n'), "HUD must be a single compact line");
    assert!(hud.contains("FPS:"));
    assert!(hud.contains("draws:320"));
    assert!(hud.contains("PSO:90/10"));
}

fn build_full_coverage_command_list() -> Arc<CommandList> {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.debug_marker(DebugMarkerKind::BeginEvent, 0xFF00_FF00, "GBufferPass")
        .unwrap();
    rec.set_descriptor_heaps(DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(1),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x1000_0000),
            num_descriptors: 4096,
            stride_bytes: 32,
        }),
        sampler: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(2),
            kind: DescriptorHeapKind::Sampler,
            gpu_va: GpuVa(0x2000_0000),
            num_descriptors: 256,
            stride_bytes: 16,
        }),
    })
    .unwrap();
    rec.set_graphics_pipeline(PipelineId(42)).unwrap();
    rec.set_sample_mask(0b0101).unwrap();
    rec.set_depth_bounds(0.1, 0.9).unwrap();
    rec.set_blend_factor([0.25, 0.5, 0.75, 1.0]).unwrap();
    rec.set_stencil_ref(7).unwrap();
    rec.set_viewports(&[Viewport {
        x: 0.0,
        y: 0.0,
        width: 1280.0,
        height: 720.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }])
    .unwrap();
    rec.set_scissors(&[ScissorRect {
        left: 0,
        top: 0,
        right: 1280,
        bottom: 720,
    }])
    .unwrap();
    rec.set_primitive_topology(PrimitiveTopology::QuadList)
        .unwrap();
    rec.set_index_buffer(IndexBufferView {
        va: GpuVa(0x3000_0000),
        size_bytes: 4096,
        format: IndexFormat::U32,
    })
    .unwrap();
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x4000_0000),
            size_bytes: 8192,
            stride_bytes: 32,
        }],
    )
    .unwrap();
    let rtv = RenderTargetView {
        resource: ResourceId(10),
        base_va: GpuVa(0x5000_0000),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv = DepthStencilView {
        resource: ResourceId(11),
        base_va: GpuVa(0x5100_0000),
        dxgi_format: 40,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags {
            read_only_depth: false,
            read_only_stencil: true,
        },
    };
    rec.set_render_targets(&[rtv], Some(dsv)).unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 2, &[0x1111_2222, 0x3333_4444])
        .unwrap();
    rec.set_predication(GpuVa(0x6000_0000), PredicationOp::NotEqualZero)
        .unwrap();
    rec.clear_render_target(rtv, [0.1, 0.2, 0.3, 1.0], &[])
        .unwrap();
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
    rec.clear_uav_uint(ResourceId(12), GpuVa(0x6100), GpuVa(0x6200), [1, 2, 3, 4], &[])
        .unwrap();
    rec.clear_uav_float(
        ResourceId(13),
        GpuVa(0x6300),
        GpuVa(0x6400),
        [1.0, 2.0, 3.0, 4.0],
        &[],
    )
    .unwrap();
    rec.resource_barriers(&[
        ResourceBarrier::Transition {
            resource: ResourceId(10),
            subresource: 0,
            before: ResourceStates::COMMON,
            after: ResourceStates::RENDER_TARGET,
        },
        ResourceBarrier::EnhancedTexture {
            resource: ResourceId(10),
            first_mip: 0,
            mip_count: 1,
            first_array_slice: 0,
            array_size: 1,
            sync_before: BarrierSync(1),
            sync_after: BarrierSync(2),
            access_before: BarrierAccess(3),
            access_after: BarrierAccess(4),
            layout_before: BarrierLayout::Common,
            layout_after: BarrierLayout::RenderTarget,
        },
    ])
    .unwrap();
    rec.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    rec.begin_query(QueryHeapId(5), QueryKind::Occlusion, 0)
        .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.draw_indexed(36, 2, 0, -4, 1).unwrap();
    rec.end_query(QueryHeapId(5), QueryKind::Occlusion, 0)
        .unwrap();
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(5),
        kind: QueryKind::Occlusion,
        start_index: 0,
        count: 1,
        dst_va: GpuVa(0x7000_0000),
    })
    .unwrap();
    rec.set_compute_pipeline(PipelineId(99)).unwrap();
    rec.dispatch(8, 8, 1).unwrap();
    rec.dispatch_mesh(4, 2, 1).unwrap();
    rec.execute_indirect(
        ExecuteIndirectDesc {
            signature: CommandSignatureId(3),
            kind: IndirectCommandKind::DrawIndexed,
            max_command_count: 16,
            arg_buffer_va: GpuVa(0x8000_0000),
            arg_stride_bytes: 20,
            draw_arg_offset_bytes: 0,
            count_buffer_va: Some(GpuVa(0x8001_0000)),
            root_args: SliceRef::EMPTY,
        },
        &[IndirectRootArg {
            arg_byte_offset: 0,
            root_dword_offset: 0,
            num_dwords: 2,
            kind: IndirectRootArgKind::Constant,
        }],
    )
    .unwrap();
    rec.copy_buffer_region(GpuVa(0x9000), GpuVa(0x9100), 256)
        .unwrap();
    rec.copy_memory(GpuVa(0x9200), GpuVa(0x9300), 128).unwrap();
    rec.copy_resource(ResourceId(20), ResourceId(21)).unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::Subresource {
            resource: ResourceId(20),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 64, 64, 1),
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(21),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 64, 64, 1),
        },
        src_box: Some(TextureBox {
            left: 0,
            top: 0,
            front: 0,
            right: 32,
            bottom: 32,
            back: 1,
        }),
    })
    .unwrap();
    rec.resolve_subresource(ResolveSubresourceDesc {
        dst: ResourceId(22),
        dst_subresource: 0,
        src: ResourceId(23),
        src_subresource: 0,
        dxgi_format: 28,
    })
    .unwrap();
    rec.discard_resource(
        ResourceId(24),
        Some(DiscardRegionInput {
            first_subresource: 0,
            num_subresources: 1,
            rects: &[ScissorRect {
                left: 0,
                top: 0,
                right: 16,
                bottom: 16,
            }],
        }),
    )
    .unwrap();
    rec.build_raytracing_as(
        BuildRaytracingAsDesc {
            dst_va: GpuVa(0xA000_0000),
            scratch_va: GpuVa(0xA100_0000),
            src_va: None,
            kind: RaytracingAsKind::Blas,
            box_format: XdxrBoxFormat::Box32,
            element_count: 1,
            build_flags: 0,
            inputs: SliceRef::EMPTY,
        },
        &[RaytracingGeometryInput {
            vertex_or_instance_va: GpuVa(0xA200_0000),
            index_va: Some(GpuVa(0xA300_0000)),
            transform_va: None,
            count: 3,
            vertex_stride: 12,
            index_count: 3,
            index_format: IndexFormat::U32,
            flags: 1,
        }],
    )
    .unwrap();
    rec.write_value(
        GpuVa(0xB000_0000),
        0x42,
        ValueSize::U64,
        WriteValueFlags::Immediate,
    )
    .unwrap();
    rec.wait_value(
        GpuVa(0xB000_0000),
        0x42,
        u64::MAX,
        CompareOp::Ge,
        ValueSize::U64,
    )
    .unwrap();
    rec.debug_marker(DebugMarkerKind::EndEvent, 0, "GBufferPass")
        .unwrap();
    rec.close().unwrap()
}

#[test]
fn frame_capture_round_trip_and_blake3_tamper_rejection() {
    let original = build_full_coverage_command_list();
    let cap = capture_command_list_with_meta(
        &original,
        99,
        FrameCaptureMeta {
            label: "full-coverage".to_owned(),
            ..FrameCaptureMeta::default()
        },
    );
    assert_eq!(cap.magic, FRAME_CAPTURE_MAGIC);
    assert_eq!(cap.version, FRAME_CAPTURE_VERSION);
    assert_eq!(cap.frame_index, 99);
    assert_eq!(cap.draw_dispatch_count(), 5);
    cap.verify_integrity().expect("fresh capture must verify");

    // Binary envelope round-trip + BLAKE3 check.
    let raw = cap.to_bytes().expect("encode binary envelope");
    assert_eq!(&raw[0..4], b"LVKC");
    let decoded = FrameCapture::from_bytes(&raw).expect("decode binary envelope");
    assert_eq!(decoded, cap);

    // Tamper 1 bit in the JSON body -> must fail BLAKE3 integrity (or malformed JSON).
    let mut tampered = raw.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    assert!(FrameCapture::from_bytes(&tampered).is_err());

    // Tamper 1 bit in an in-memory field -> must fail with IntegrityMismatch.
    let mut mutated = cap.clone();
    mutated.frame_index += 1;
    assert!(matches!(
        mutated.verify_integrity(),
        Err(DiagError::IntegrityMismatch { .. })
    ));
    assert!(matches!(
        reconstruct_command_list(&mutated),
        Err(DiagError::IntegrityMismatch { .. })
    ));

    // Wrong magic -> InvalidCaptureMagic.
    let mut bad_magic = raw.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        FrameCapture::from_bytes(&bad_magic),
        Err(DiagError::InvalidCaptureMagic { .. })
    ));

    // Exact IR reconstruction: re-capturing the reconstructed list must yield identical
    // commands and payload bytes!
    let reconstructed = reconstruct_command_list(&cap).expect("reconstruct IR");
    assert_eq!(reconstructed.list_type(), original.list_type());
    assert_eq!(reconstructed.commands().len(), original.commands().len());
    assert_eq!(reconstructed.segments().len(), original.segments().len());

    let recapped = capture_command_list_with_meta(&reconstructed, 99, cap.metadata.clone());
    assert_eq!(recapped.commands, cap.commands);
    assert_eq!(recapped.payload_bytes, cap.payload_bytes);
}

#[test]
fn slice_draw_range_preserves_state_and_bisect_converges_in_14_steps_for_10k_draws() {
    let original = build_full_coverage_command_list();
    let cap = capture_command_list(&original);
    assert_eq!(cap.draw_dispatch_count(), 5);

    // Keep only draws 1..=2 (DrawIndexed + Dispatch), dropping Draw(0), DispatchMesh(3), ExecuteIndirect(4).
    let sliced = slice_draw_range(&cap, 1..=2).expect("slice 1..=2");
    sliced.verify_integrity().expect("sliced capture valid");
    assert_eq!(sliced.draw_dispatch_count(), 2);
    assert_eq!(sliced.metadata.sliced_draw_range, Some(1..=2));

    let rebuilt = reconstruct_command_list(&sliced).expect("reconstruct sliced");
    let draw_cmds: Vec<_> = rebuilt
        .commands()
        .iter()
        .filter(|c| {
            matches!(
                c,
                Command::Draw { .. }
                    | Command::DrawIndexed { .. }
                    | Command::Dispatch { .. }
                    | Command::DispatchMesh { .. }
                    | Command::ExecuteIndirect(_)
            )
        })
        .collect();
    assert_eq!(draw_cmds.len(), 2);
    assert!(matches!(draw_cmds[0], Command::DrawIndexed { .. }));
    assert!(matches!(draw_cmds[1], Command::Dispatch { .. }));

    // All state-setting commands (SetGraphicsPipeline, SetRenderTargets, SetViewports,
    // SetScissors, SetRootData, SetVertexBuffers, SetIndexBuffer, ResourceBarrier, etc.) preserved!
    let orig_non_draw = original.commands().len() - 5;
    let sliced_non_draw = rebuilt.commands().len() - 2;
    assert_eq!(sliced_non_draw, orig_non_draw);

    // Binary search over a 10,000-draw frame must isolate ANY culprit in <= 14 steps!
    for culprit in [0u32, 1, 2, 4999, 5000, 7331, 9998, 9999] {
        let mut session = BisectSession::new(10_000).expect("10k session");
        assert_eq!(session.max_steps_bound(), 14);
        let isolated = loop {
            match session.current_probe() {
                BisectStep::TestRange { prefix_range, .. } => {
                    let is_bad = prefix_range.contains(&culprit);
                    if let BisectStep::Isolated {
                        draw_index,
                        steps_taken,
                    } = session.step(is_bad)
                    {
                        break (draw_index, steps_taken);
                    }
                }
                BisectStep::Isolated {
                    draw_index,
                    steps_taken,
                } => break (draw_index, steps_taken),
            }
        };
        assert_eq!(isolated.0, culprit, "must isolate exact culprit {culprit}");
        assert!(
            isolated.1 <= 14,
            "culprit {culprit} took {} steps (must be <= 14)",
            isolated.1
        );
    }
}

#[test]
fn crash_bundle_writer_atomic_output_and_path_traversal_rejection() {
    // Reject traversal in root dir.
    assert!(matches!(
        CrashBundleWriter::new("/tmp/foo/../bar"),
        Err(DiagError::InvalidPath { .. })
    ));

    let dir = unique_temp_dir("bundle");
    let writer = CrashBundleWriter::new(&dir).expect("valid temp dir");

    let bc_ring = BreadcrumbRing::new();
    bc_ring.push(
        QueueRole::Direct,
        BreadcrumbKind::DrawIndexed,
        12,
        7,
        PipelineId(55),
        36,
        1,
    );
    let api_ring = ApiTraceRing::with_capacity(32);
    api_ring.push(
        ApiEventKind::DeviceLost,
        Some(QueueRole::Direct),
        88,
        [0xDEAD, 0xBEEF],
    );
    let telemetry = TelemetryRecorder::new();
    telemetry.inc_device_lost();
    telemetry.record_frame_time_us(16_667);

    let sched_stats = SchedulerStats {
        gates: GateStats {
            satisfied_immediately: 10,
            watchdog_releases: 1,
            quiescence_heuristic_releases: 1,
            ..GateStats::default()
        },
        pending_ops: 2,
        total_work_submits: 44,
        total_sparse_submits: 3,
        last_submitted: [44, 2, 1, 3, 10],
        last_completed: [43, 2, 1, 3, 10],
    };
    let fault = DeviceFaultReport {
        description: "page fault on BDA buffer".to_owned(),
        address_infos: Vec::new(),
        vendor_infos: Vec::new(),
    };
    let fake_spv = vec![0x0723_0203u32, 0x0001_0500, 0x0000_0000, 0x0000_0001, 0];
    let shader = ShaderDumpEntry::new("test_ps_main", ShaderStage::Fragment, 0xABCD, fake_spv);

    let bundle = CrashBundle::assemble(
        CrashReason::DeviceLost,
        "simulated device lost",
        Some("test-adapter".to_owned()),
        BreadcrumbSnapshot::from_ring(&bc_ring, 16),
        SchedulerSummary::from_stats(
            sched_stats,
            vec![PendingGateSummary {
                queue_role: DiagQueueRole::Direct,
                target_va: 0x1000_2000,
                expected_value: 5,
                mask: u64::MAX,
                compare_op: "Ge".to_owned(),
                held_ms: 2100,
                note: "watchdog threshold exceeded".to_owned(),
            }],
        ),
        Some(&fault),
        &api_ring,
        telemetry.snapshot(),
        vec![shader],
    );

    // Path traversal in subdir must be rejected.
    assert!(matches!(
        writer.write_bundle(&bundle, Some("../escape")),
        Err(DiagError::InvalidPath { .. })
    ));
    assert!(matches!(
        writer.write_bundle(&bundle, Some("a/b")),
        Err(DiagError::InvalidPath { .. })
    ));

    // Path traversal in shader label must be rejected.
    let mut bad_shader_bundle = bundle.clone();
    bad_shader_bundle.shaders[0].label = "../evil".to_owned();
    assert!(matches!(
        writer.write_bundle(&bad_shader_bundle, Some("bad_shader")),
        Err(DiagError::InvalidPath { .. })
    ));

    // Valid write succeeds atomically and produces JSON + Markdown + `.spv`.
    let paths = writer
        .write_bundle(&bundle, Some("crash_001"))
        .expect("write bundle");
    assert!(paths.json_path.is_file());
    assert!(paths.summary_path.is_file());
    assert_eq!(paths.shader_paths.len(), 1);
    assert!(paths.shader_paths[0].is_file());

    let json_text = std::fs::read_to_string(&paths.json_path).unwrap();
    let loaded: CrashBundle = serde_json::from_str(&json_text).unwrap();
    assert_eq!(loaded.reason, CrashReason::DeviceLost);
    assert_eq!(loaded.api_events.len(), 1);
    assert_eq!(loaded.shaders.len(), 1);
    assert!(loaded.shaders[0].dumped_file.is_some());

    let md_text = std::fs::read_to_string(&paths.summary_path).unwrap();
    assert!(md_text.contains("DeviceLost"));
    assert!(md_text.contains("page fault on BDA buffer"));
    assert!(md_text.contains("test_ps_main"));

    let spv_bytes = std::fs::read(&paths.shader_paths[0]).unwrap();
    assert_eq!(spv_bytes.len(), 20);
    assert_eq!(
        blake3::hash(&spv_bytes).to_hex().as_str(),
        loaded.shaders[0].blake3_hex.as_str()
    );

    // I/O failure must return Err(DiagError::Io) rather than panicking.
    let file_as_dir = dir.join("not_a_dir");
    std::fs::write(&file_as_dir, b"blocking-file").unwrap();
    let blocked_writer = CrashBundleWriter::new(&file_as_dir).unwrap();
    assert!(matches!(
        blocked_writer.write_bundle(&bundle, Some("sub")),
        Err(DiagError::Io { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn edge_cases_default_config_bisect_bounds_and_capture_errors() {
    let (def_cfg, def_warns) = DiagConfig::from_lookup(|_| None);
    assert!(def_warns.is_empty());
    assert!(!def_cfg.is_any_enabled());

    assert!(matches!(
        BisectSession::new(0),
        Err(DiagError::InvalidBisectRange { .. })
    ));
    let single = BisectSession::new(1).expect("1-draw session");
    assert_eq!(single.max_steps_bound(), 0);
    assert_eq!(
        single.current_probe(),
        BisectStep::Isolated {
            draw_index: 0,
            steps_taken: 0
        }
    );

    assert!(matches!(
        FrameCapture::from_bytes(&[0u8; 8]),
        Err(DiagError::MalformedCapture { .. })
    ));
    let mut bad_ver = [0u8; 44];
    bad_ver[0..4].copy_from_slice(&FRAME_CAPTURE_MAGIC);
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        FrameCapture::from_bytes(&bad_ver),
        Err(DiagError::UnsupportedCaptureVersion { version: 99, .. })
    ));
}

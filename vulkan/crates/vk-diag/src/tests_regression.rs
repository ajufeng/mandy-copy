//! Regression tests for Round 1 adversarial audit findings (`#785`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use vk_backend::QueueRole;
use vk_cmd_ir::{
    ClearDepthStencilFlags, Command, CommandListType, CommandRecorder, CompareOp,
    DepthStencilView, GpuVa, PipelineId, RenderTargetView, ResourceId, ValueSize, Viewport,
};
use vk_replay::{BreadcrumbKind, BreadcrumbRing};
use vk_scheduler::SchedulerStats;

use crate::crash_bundle::find_entry_by_role_and_lo32;
use crate::*;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    p.push(format!("leonida_vk_diag_reg_{tag}_{pid}_{nanos}"));
    p
}

#[test]
fn non_finite_f32_and_signed_zero_round_trip_bit_identically() {
    let qnan = f32::from_bits(0x7fc0_1234);
    let neg_zero = -0.0_f32;
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_depth_bounds(neg_zero, f32::INFINITY).unwrap();
    rec.set_blend_factor([qnan, f32::NEG_INFINITY, neg_zero, 1.0])
        .unwrap();
    rec.set_viewports(&[Viewport {
        x: neg_zero,
        y: qnan,
        width: f32::INFINITY,
        height: f32::NEG_INFINITY,
        min_depth: 0.0,
        max_depth: 1.0,
    }])
    .unwrap();
    rec.clear_render_target(
        RenderTargetView::default(),
        [qnan, f32::INFINITY, f32::NEG_INFINITY, neg_zero],
        &[],
    )
    .unwrap();
    rec.clear_depth_stencil(
        DepthStencilView::default(),
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: false,
        },
        qnan,
        0,
        &[],
    )
    .unwrap();
    rec.clear_uav_float(
        ResourceId(1),
        GpuVa(0x1000),
        GpuVa(0x2000),
        [qnan, f32::INFINITY, f32::NEG_INFINITY, neg_zero],
        &[],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    let list = rec.close().unwrap();

    let cap = capture_command_list(&list);
    let wire = cap.to_bytes().expect("to_bytes must succeed with non-finite floats");
    let decoded = FrameCapture::from_bytes(&wire).expect("from_bytes must round-trip non-finite floats");
    assert_eq!(decoded, cap);

    let rebuilt = reconstruct_command_list(&decoded).expect("reconstruct non-finite floats");
    match rebuilt.commands()[0] {
        Command::SetDepthBounds { min, max } => {
            assert_eq!(min.to_bits(), neg_zero.to_bits());
            assert_eq!(max.to_bits(), f32::INFINITY.to_bits());
        }
        other => panic!("unexpected cmd 0: {other:?}"),
    }
    match rebuilt.commands()[1] {
        Command::SetBlendFactor { rgba } => {
            assert_eq!(rgba[0].to_bits(), qnan.to_bits());
            assert_eq!(rgba[1].to_bits(), f32::NEG_INFINITY.to_bits());
            assert_eq!(rgba[2].to_bits(), neg_zero.to_bits());
        }
        other => panic!("unexpected cmd 1: {other:?}"),
    }
}

#[test]
fn wire_blake3_verified_before_json_parse_rejects_syntax_and_whitespace_tamper() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.draw(3, 1, 0, 0).unwrap();
    let cap = capture_command_list(&rec.close().unwrap());
    let wire = cap.to_bytes().unwrap();

    // 1. Flip 1 bit inside JSON body -> must return IntegrityMismatch, NOT DiagError::Json!
    let mut flipped = wire.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    assert!(matches!(
        FrameCapture::from_bytes(&flipped),
        Err(DiagError::IntegrityMismatch { .. })
    ));

    // 2. Append trailing whitespace and update body_len header (keeping old digest) ->
    // must still be caught as IntegrityMismatch!
    let mut spaced = wire.clone();
    spaced.push(b' ');
    let new_body_len = (spaced.len() - 44) as u32;
    spaced[40..44].copy_from_slice(&new_body_len.to_le_bytes());
    assert!(matches!(
        FrameCapture::from_bytes(&spaced),
        Err(DiagError::IntegrityMismatch { .. })
    ));
}

#[test]
fn slice_updates_segment_count_and_bisect_plan_rejects_mismatched_capture() {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.draw(3, 1, 0, 0).unwrap(); // draw 0 -> forces segment 0 before WaitValue
    rec.wait_value(GpuVa(0x1000), 1, u64::MAX, CompareOp::Ge, ValueSize::U64)
        .unwrap();
    rec.draw(6, 1, 0, 0).unwrap(); // draw 1 -> segment 1
    let orig = rec.close().unwrap();
    assert_eq!(orig.segments().len(), 2);

    let cap = capture_command_list(&orig);
    assert_eq!(cap.metadata.segment_count, 2);

    // Slicing to draw 1..=1 drops draw 0 before WaitValue, hoisting WaitValue into segment 0.
    let sliced = slice_draw_range(&cap, 1..=1).unwrap();
    let rebuilt = reconstruct_command_list(&sliced).unwrap();
    assert_eq!(rebuilt.segments().len(), 1);
    assert_eq!(sliced.metadata.segment_count, 1);

    // BisectPlan must reject a different FrameCapture passed to slice_current_probe.
    let plan = BisectPlan::for_capture(&cap).unwrap();
    let mut rec2 = CommandRecorder::new(CommandListType::Direct);
    rec2.draw(9, 1, 0, 0).unwrap();
    let other_cap = capture_command_list(&rec2.close().unwrap());
    assert!(matches!(
        plan.slice_current_probe(&other_cap),
        Err(DiagError::IntegrityMismatch { .. })
    ));
}

#[test]
fn telemetry_concurrent_warmup_never_injects_spurious_zero_and_preserves_legit_zero() {
    // Legitimate 0 us sample must be preserved.
    let zero_rec = TelemetryRecorder::with_frame_window(16);
    zero_rec.record_frame_time_us(0);
    let zsnap = zero_rec.snapshot();
    assert_eq!(zsnap.frame_times.sample_count, 1);
    assert_eq!(zsnap.frame_times.min_us, 0);
    assert_eq!(zsnap.frame_times.max_us, 0);

    // Concurrent warmup with values >= 1000 must never report min_us < 1000.
    let rec = Arc::new(TelemetryRecorder::with_frame_window(256));
    let mut writers = Vec::new();
    for tid in 0..4u64 {
        let r = Arc::clone(&rec);
        writers.push(thread::spawn(move || {
            for i in 0..200u64 {
                r.record_frame_time_us(1000 + tid * 100 + i);
            }
        }));
    }
    for _ in 0..128 {
        let s = rec.snapshot();
        if s.frame_times.sample_count > 0 {
            assert!(
                s.frame_times.min_us >= 1000,
                "spurious 0 us sample observed during concurrent warmup: {:?}",
                s.frame_times
            );
        }
    }
    for w in writers {
        w.join().unwrap();
    }
    let final_snap = rec.snapshot();
    assert_eq!(final_snap.frame_times.sample_count, 256);
    assert!(final_snap.frame_times.min_us >= 1000);
}

#[test]
fn shader_blake3_hex_validation_prevalidation_atomicity_and_windows_hardening() {
    let dir = unique_temp_dir("hardening");
    let writer = CrashBundleWriter::new(&dir).unwrap();
    let api_ring = ApiTraceRing::with_capacity(8);
    let bc_ring = BreadcrumbRing::new();

    let make_bundle = |shaders: Vec<ShaderDumpEntry>| {
        CrashBundle::assemble(
            CrashReason::Manual,
            "hardening",
            None,
            BreadcrumbSnapshot::from_ring(&bc_ring, 8),
            SchedulerSummary::from_stats(SchedulerStats::default(), Vec::new()),
            None,
            &api_ring,
            TelemetrySnapshot::default(),
            shaders,
        )
    };

    // 1. Non-ASCII UTF-8 crossing byte 12, path separator, and Windows ADS in blake3_hex.
    for bad_hex in ["", "🦀🦀🦀🦀🦀", "/sub/evil", "dead:beef", "0123456789ag"] {
        let mut sh = ShaderDumpEntry::new("good_label", ShaderStage::Compute, 1, vec![1, 2, 3]);
        sh.blake3_hex = bad_hex.to_owned();
        let b = make_bundle(vec![sh]);
        assert!(
            matches!(writer.write_bundle(&b, Some("bad_hex")), Err(DiagError::InvalidPath { .. })),
            "expected InvalidPath for blake3_hex={bad_hex:?}"
        );
    }

    // 2. Pre-validation atomicity: valid shader #0 + invalid shader #1 must leave ZERO dirs/files!
    let good = ShaderDumpEntry::new("valid_first", ShaderStage::Vertex, 1, vec![1, 2, 3]);
    let mut bad = ShaderDumpEntry::new("CON", ShaderStage::Fragment, 2, vec![4, 5, 6]);
    let b_atomic = make_bundle(vec![good.clone(), bad.clone()]);
    assert!(matches!(
        writer.write_bundle(&b_atomic, Some("atomic_check")),
        Err(DiagError::InvalidPath { .. })
    ));
    assert!(
        !dir.join("atomic_check").exists(),
        "partial directory must not be created when later shader fails validation"
    );

    // 3. Windows forbidden names / trailing dot / DEL rejected.
    for bad_seg in ["CON", "nul.txt", "COM1", "LPT9", "foo.", "foo ", "a<b", "a\x7fb"] {
        bad.label = bad_seg.to_owned();
        let b = make_bundle(vec![bad.clone()]);
        assert!(
            matches!(writer.write_bundle(&b, Some("ok")), Err(DiagError::InvalidPath { .. })),
            "expected InvalidPath for shader label={bad_seg:?}"
        );
        assert!(
            matches!(writer.write_bundle(&make_bundle(vec![]), Some(bad_seg)), Err(DiagError::InvalidPath { .. })),
            "expected InvalidPath for subdir={bad_seg:?}"
        );
    }

    // 4. Config hardening: DEL, UNC, verbatim, backslash traversal, leading `+`.
    let hostile: BTreeMap<&str, &str> = BTreeMap::from([
        (ENV_CRASH_DIR, r"\\server\share\crashes"),
        (ENV_DUMP_SHADER, "0x+1234,+99"),
        (ENV_CAPTURE_FRAME, "+42"),
        (ENV_BISECT_RANGE, "+1..=+5"),
    ]);
    let (cfg, warns) = DiagConfig::from_lookup(|k| hostile.get(k).map(|v| (*v).to_owned()));
    assert_eq!(cfg.crash_dir, None);
    assert_eq!(cfg.dump_shader, ShaderDumpFilter::None);
    assert_eq!(cfg.capture_frame, None);
    assert_eq!(cfg.bisect_range, None);
    assert!(warns.len() >= 5, "expected warnings for all hostile inputs: {warns:?}");

    for bad_dir in [r"\\?\C:\temp", "/tmp/a\x7fb", r"foo\..\bar"] {
        let (c, w) = DiagConfig::from_lookup(|k| (k == ENV_CRASH_DIR).then(|| bad_dir.to_owned()));
        assert_eq!(c.crash_dir, None, "must reject crash dir {bad_dir:?}");
        assert_eq!(w.len(), 1);
    }

    // 5. Symlink rejection on Unix.
    #[cfg(unix)]
    {
        let outside = unique_temp_dir("outside");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let link = dir.join("sym_sub");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        assert!(matches!(
            writer.write_bundle(&make_bundle(vec![]), Some("sym_sub")),
            Err(DiagError::InvalidPath { .. })
        ));
        let _ = std::fs::remove_dir_all(&outside);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn breadcrumb_lookup_filters_by_role_and_searches_beyond_recent_limit() {
    let ring = BreadcrumbRing::new();
    let s1 = ring.push(QueueRole::Direct, BreadcrumbKind::Draw, 1, 0, PipelineId(1), 3, 1);
    for i in 0..8u32 {
        ring.push(
            QueueRole::AsyncCompute,
            BreadcrumbKind::Dispatch,
            2,
            i,
            PipelineId(2),
            1,
            1,
        );
    }
    let snap = BreadcrumbSnapshot::from_ring(&ring, 2);
    assert_eq!(snap.latest_seq, 9);
    assert_eq!(snap.recent_entries.len(), 2);
    assert_eq!(snap.recent_entries.last().unwrap().seq, 9);

    // Even with recent_limit == 2, Direct queue's seq 1 entry is still resolved from full ring!
    let direct_q = snap
        .queues
        .iter()
        .find(|q| q.queue_role == DiagQueueRole::Direct)
        .unwrap();
    assert_eq!(direct_q.last_begun.unwrap().seq, s1);

    // Role filtering prevents matching a Direct seq under AsyncCompute.
    let newest_first: Vec<_> = (1..=9u64)
        .rev()
        .filter_map(|s| ring.get(s).map(CapturedBreadcrumbEntry::from))
        .collect();
    assert!(find_entry_by_role_and_lo32(&newest_first, DiagQueueRole::Direct, s1 as u32).is_some());
    assert!(
        find_entry_by_role_and_lo32(&newest_first, DiagQueueRole::AsyncCompute, s1 as u32).is_none()
    );
}

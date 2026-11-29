//! Live Vulkan 1.3/1.4 VVL integration test for `vk-diag`.
//!
//! Respects standard environment device selection (`MESA_VK_DEVICE_SELECT` / `LEONIDA_VK_DEVICE`)
//! with zero hardcoded PCI vendor IDs or vendor names.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ash::vk;
use vk_backend::{
    DeviceConfig, InstanceConfig, QueueRole, SurfaceMode, ValidationMode, VulkanDevice,
    VulkanInstance,
};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, PipelineBindPoint, PipelineId, PrimitiveTopology,
    ScissorRect, Viewport,
};
use vk_diag::{
    ApiEventKind, ApiTraceRing, BisectPlan, BisectStep, BreadcrumbSnapshot, CrashBundle,
    CrashBundleWriter, CrashReason, FrameCapture, FrameCaptureMeta, SchedulerSummary,
    ShaderDumpEntry, ShaderStage, TelemetryRecorder, capture_command_list_with_meta,
    reconstruct_command_list,
};
use vk_replay::{BreadcrumbKind, BreadcrumbTracker, INDIRECT_CLAMP_SPIRV};
use vk_scheduler::{QueueScheduler, SchedulerConfig, SubmitWork};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    p.push(format!("leonida_vk_diag_vvl_{tag}_{pid}_{nanos}"));
    p
}

#[test]
fn live_vulkan_breadcrumb_capture_bisect_and_crash_bundle_zero_vvl_errors() {
    let inst_cfg = InstanceConfig {
        app_name: "vk-diag-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = match VulkanInstance::new(&inst_cfg) {
        Ok(i) => Arc::new(i),
        Err(err) => {
            eprintln!("SKIP: VulkanInstance::new unavailable: {err}");
            return;
        }
    };

    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        ..DeviceConfig::default()
    };
    let device = match VulkanDevice::new(Arc::clone(&instance), &dev_cfg) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            eprintln!("SKIP: VulkanDevice::new unavailable: {err}");
            return;
        }
    };

    if std::env::var("VK_INSTANCE_LAYERS")
        .map(|v| v.contains("VK_LAYER_KHRONOS_validation"))
        .unwrap_or(false)
    {
        assert!(
            instance.is_validation_active(),
            "VK_LAYER_KHRONOS_validation was requested but not active"
        );
    }

    let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
        .expect("spawn QueueScheduler");
    let handle = scheduler.handle();

    let tracker =
        BreadcrumbTracker::new(Arc::clone(&device)).expect("initialize live BreadcrumbTracker");
    eprintln!(
        "vk-diag live VVL: device='{}' validation={} syncval={} breadcrumbs={:?}",
        device.caps().identity.device_name,
        instance.is_validation_active(),
        instance.is_sync_validation_active(),
        tracker.backend()
    );

    // Record a real Vulkan command buffer with legal GPU begin/end breadcrumbs and submit it.
    let direct_family = device.queues().by_role(QueueRole::Direct).family_index;
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(direct_family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: `device` is live and `direct_family` is a valid queue family on this device.
    let cmd_pool = unsafe { device.raw().create_command_pool(&pool_info, None) }
        .expect("create command pool");
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: `cmd_pool` is valid and owned by this test.
    let cmd_buf = unsafe { device.raw().allocate_command_buffers(&alloc_info) }
        .expect("allocate command buffer")[0];

    let begin_info = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cmd_buf` is freshly allocated in initial state.
    unsafe { device.raw().begin_command_buffer(cmd_buf, &begin_info) }
        .expect("begin command buffer");
    // SAFETY: `cmd_buf` is in recording state.
    let seq = unsafe {
        tracker.mark_begin(
            cmd_buf,
            QueueRole::Direct,
            BreadcrumbKind::Draw,
            1,
            0,
            PipelineId(101),
            3,
            1,
        )
    };
    // SAFETY: `cmd_buf` is still in recording state.
    unsafe { tracker.mark_end(cmd_buf, QueueRole::Direct, seq) };
    // SAFETY: `cmd_buf` is in recording state and ready to end.
    unsafe { device.raw().end_command_buffer(cmd_buf) }.expect("end command buffer");

    // SAFETY: `cmd_buf` is a valid executable primary command buffer that stays alive until
    // `wait_ticket` completes below.
    let receipt = unsafe { handle.submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmd_buf)) }
        .expect("submit breadcrumb command buffer");
    let outcome = receipt.wait().expect("dispatch breadcrumb command buffer");
    handle
        .wait_ticket(outcome.ticket, Duration::from_secs(5))
        .expect("wait for breadcrumb command buffer completion");

    // Build a multi-draw `vk-cmd-ir` list, capture it, bisect it, and reconstruct the slice.
    let mut ir_rec = CommandRecorder::new(CommandListType::Direct);
    ir_rec.set_graphics_pipeline(PipelineId(101)).unwrap();
    ir_rec
        .set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 640.0,
            height: 360.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
    ir_rec
        .set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 640,
            bottom: 360,
        }])
        .unwrap();
    ir_rec
        .set_primitive_topology(PrimitiveTopology::TriangleList)
        .unwrap();
    ir_rec
        .set_root_data(PipelineBindPoint::Graphics, 0, &[1, 2, 3, 4])
        .unwrap();
    for draw_i in 0..32u32 {
        ir_rec.draw(3, 1, draw_i * 3, 0).unwrap();
    }
    let ir_list = ir_rec.close().unwrap();

    let capture = capture_command_list_with_meta(
        &ir_list,
        42,
        FrameCaptureMeta {
            label: "live-vvl-frame".to_owned(),
            ..FrameCaptureMeta::default()
        },
    );
    capture.verify_integrity().expect("capture BLAKE3 valid");

    let mut plan = BisectPlan::for_capture(&capture).expect("create bisect plan");
    let culprit = 19u32;
    let isolated = loop {
        match plan.session.current_probe() {
            BisectStep::TestRange { prefix_range, .. } => {
                let sliced = plan
                    .slice_current_probe(&capture)
                    .expect("slice current probe");
                let rebuilt = reconstruct_command_list(&sliced).expect("reconstruct probe slice");
                assert!(rebuilt.commands().len() >= 5);
                let is_bad = prefix_range.contains(&culprit);
                if let BisectStep::Isolated { draw_index, .. } = plan.session.step(is_bad) {
                    break draw_index;
                }
            }
            BisectStep::Isolated { draw_index, .. } => break draw_index,
        }
    };
    assert_eq!(isolated, culprit);

    // Record live API trace + telemetry and dump a complete CrashBundle + capture to a temp dir.
    let api_ring = ApiTraceRing::new();
    api_ring.push(
        ApiEventKind::ExecuteCommandLists,
        Some(QueueRole::Direct),
        outcome.ticket.value,
        [ir_list.generation(), 32],
    );
    api_ring.push(
        ApiEventKind::Present,
        Some(QueueRole::Present),
        42,
        [640, 360],
    );

    let telemetry = TelemetryRecorder::new();
    telemetry.inc_submits(1);
    telemetry.inc_draws(32);
    telemetry.record_present(Duration::from_micros(8_333));

    let bc_snapshot = BreadcrumbSnapshot::from_tracker(&tracker, 32);
    assert_eq!(bc_snapshot.latest_seq, seq);
    assert!(
        !bc_snapshot.has_mismatch(),
        "completed GPU breadcrumb must have matching started/finished markers"
    );

    let sched_stats = handle.stats().expect("query scheduler stats");
    let fault_report = device
        .query_device_fault()
        .expect("query_device_fault must not error");
    let shader_dump = ShaderDumpEntry::new(
        "indirect_clamp_cs",
        ShaderStage::Compute,
        0x1122_3344_5566_7788,
        INDIRECT_CLAMP_SPIRV.to_vec(),
    );

    let bundle = CrashBundle::assemble(
        CrashReason::Manual,
        "live VVL diagnostic smoke bundle",
        Some(device.caps().identity.device_name.clone()),
        bc_snapshot,
        SchedulerSummary::from_stats(sched_stats, Vec::new()),
        fault_report.as_ref(),
        &api_ring,
        telemetry.snapshot(),
        vec![shader_dump],
    );

    let out_dir = unique_temp_dir("live");
    let writer = CrashBundleWriter::new(&out_dir).expect("create CrashBundleWriter");
    let paths = writer
        .write_bundle(&bundle, Some("frame_42"))
        .expect("write live CrashBundle");
    let capture_path = paths.bundle_dir.join("frame_42.lvkc");
    capture
        .save_to_file(&capture_path)
        .expect("save FrameCapture");
    let reloaded = FrameCapture::load_from_file(&capture_path).expect("reload FrameCapture");
    assert_eq!(reloaded, capture);

    assert!(paths.json_path.is_file());
    assert!(paths.summary_path.is_file());
    assert_eq!(paths.shader_paths.len(), 1);
    assert!(paths.shader_paths[0].is_file());

    let bundle_json = std::fs::read_to_string(&paths.json_path).expect("read bundle.json");
    let parsed_bundle: CrashBundle =
        serde_json::from_str(&bundle_json).expect("deserialize bundle.json");
    assert_eq!(parsed_bundle.reason, CrashReason::Manual);
    assert_eq!(parsed_bundle.api_events.len(), 2);
    assert_eq!(parsed_bundle.shaders.len(), 1);
    let spv_bytes = std::fs::read(&paths.shader_paths[0]).expect("read dumped .spv");
    assert_eq!(
        blake3::hash(&spv_bytes).to_hex().as_str(),
        parsed_bundle.shaders[0].blake3_hex.as_str()
    );
    let summary_md = std::fs::read_to_string(&paths.summary_path).expect("read summary.md");
    assert!(summary_md.contains(&device.caps().identity.device_name));
    assert!(summary_md.contains("indirect_clamp_cs"));

    // Tear down Vulkan objects cleanly before verifying zero VVL errors.
    drop(scheduler);
    drop(tracker);
    // SAFETY: All submissions referencing `cmd_pool` have completed and scheduler is stopped.
    unsafe { device.raw().destroy_command_pool(cmd_pool, None) };
    drop(device);

    let vvl_errors = instance.validation_errors();
    assert_eq!(
        instance.validation_error_count(),
        0,
        "expected 0 VVL errors, got: {vvl_errors:#?}"
    );

    let _ = std::fs::remove_dir_all(&out_dir);
}

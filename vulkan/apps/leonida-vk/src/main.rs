//! `leonida-vk`: Leonida Rust Vulkan Runtime CLI (`probe`, `warm`, `self-test`, `run`, `diag`).
//!
//! Zero PCI vendor IDs or vendor names appear here; hardware selection follows
//! `LEONIDA_VK_DEVICE` / `MESA_VK_DEVICE_SELECT` and probed Vulkan 1.3/1.4 capabilities.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod cli;
mod diag_support;
mod interactive;
mod log_subscriber;
mod native_exec;
mod runner;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use serde::Serialize;
use vk_backend::{DeviceSelection, QueueRole, ValidationMode};
use vk_diag::{
    ApiEventKind, ApiTraceRing, CrashReason, DiagConfig, DiagConfigWarning, TelemetryRecorder,
    TelemetrySnapshot,
};
use vk_hle_bridge::{
    AotPipelineWarmer, AotWarmConfig, SelfTestReport, probe_system, run_headless_self_test,
};

use cli::{CliCommand, HELP_TEXT, VERSION, parse_args};
use diag_support::{
    WrittenCrashBundle, attach_crash_bundle_on_error, load_diag_report, render_diag_text,
    resolve_crash_dir, validate_crash_dir, write_and_verify_crash_bundle,
};
use interactive::run_wave5_self_test;
use runner::{RunOptions, execute_run, print_run_text};

#[derive(Serialize)]
struct SelfTestCliReport {
    #[serde(flatten)]
    report: SelfTestReport,
    wayland_headless_fallback_ok: bool,
    evdev_synthetic_input_ok: bool,
    xaudio2_ring_mix_ok: bool,
    xaudio2_mixed_frames: usize,
    diag_config: DiagConfig,
    diag_warnings: Vec<DiagConfigWarning>,
    telemetry: TelemetrySnapshot,
    api_events_recorded: u64,
    crash_bundle: Option<WrittenCrashBundle>,
}

fn main() -> ExitCode {
    log_subscriber::init_stderr_tracing();
    match run_cli() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli() -> Result<ExitCode, String> {
    let cmd = parse_args(std::env::args().skip(1)).map_err(|e| e.to_string())?;
    match cmd {
        CliCommand::Help => {
            print!("{HELP_TEXT}");
            Ok(ExitCode::SUCCESS)
        }
        CliCommand::Version => {
            println!("leonida-vk {VERSION}");
            Ok(ExitCode::SUCCESS)
        }
        CliCommand::Probe { json } => cmd_probe(json),
        CliCommand::Warm {
            spirv_dir,
            cache_dir,
            json,
            enable_gpl,
            workers,
        } => cmd_warm(spirv_dir, cache_dir, json, enable_gpl, workers),
        CliCommand::SelfTest { crash_dir, json } => cmd_self_test(crash_dir, json),
        CliCommand::Run {
            pe_path,
            headless,
            window,
            width,
            height,
            title,
            no_audio,
            execute,
            vfs_root,
            unresolved_imports,
            no_sidecars,
            crash_dir,
            json,
        } => cmd_run(RunOptions {
            pe_path,
            headless,
            window,
            width,
            height,
            title,
            no_audio,
            execute,
            vfs_root,
            unresolved_imports,
            no_sidecars,
            crash_dir,
            json,
        }),
        CliCommand::Diag { json } => cmd_diag(json),
    }
}

fn cmd_diag(json: bool) -> Result<ExitCode, String> {
    let report = load_diag_report();
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        print!("{}", render_diag_text(&report));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_probe(json: bool) -> Result<ExitCode, String> {
    let report = probe_system(DeviceSelection::from_env(), ValidationMode::Auto)
        .map_err(|e| e.to_string())?;
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        let v = &report.vulkan;
        let p = &report.platform;
        println!("Vulkan Adapter : {} ({})", v.device_name, v.api_version);
        println!("Driver         : {} {}", v.driver_name, v.driver_info);
        println!("Device Tier    : {}", v.device_tier);
        println!(
            "Memory Strategy: {} (arena: {}, unified: {}, ReBAR: {} MiB)",
            v.memory_strategy,
            v.arena_strategy,
            v.is_unified_memory,
            v.rebar_heap_bytes / (1024 * 1024)
        );
        println!(
            "Pipeline Layout: {} (maxPushConstants={} B)",
            v.pipeline_layout_tier, v.max_push_constants_size
        );
        println!(
            "Capabilities   : GPL={} (fast_link={}), EDS3={}, maint7={} (sep_ds={}), mesh={}, bary={}, hic={}",
            v.gpl,
            v.gpl_fast_linking,
            v.extended_dynamic_state3,
            v.maintenance7,
            v.separate_depth_stencil_attachment_access,
            v.mesh_shader,
            v.barycentric,
            v.host_image_copy
        );
        println!(
            "Queues         : Direct(f{}:q{}), Compute(f{}:q{}), Copy(f{}:q{}), Sparse(f{}:q{}), Present(f{}:q{})",
            v.queues.direct.family_index,
            v.queues.direct.queue_index,
            v.queues.async_compute.family_index,
            v.queues.async_compute.queue_index,
            v.queues.async_copy.family_index,
            v.queues.async_copy.queue_index,
            v.queues.sparse_bind.family_index,
            v.queues.sparse_bind.queue_index,
            v.queues.present.family_index,
            v.queues.present.queue_index,
        );
        println!(
            "Platform PAL   : {}/{} section_backing={} ntsync={} gs_base={} watch={} (uffd_wp={}, pagemap_scan={})",
            p.os,
            p.arch,
            p.section_backing_ok,
            p.ntsync_backend,
            p.gs_base_mechanism,
            p.write_watch_mode,
            p.uffd_wp_async,
            p.pagemap_scan,
        );
    }
    if report.vulkan.validation_errors > 0 {
        return Err(format!(
            "Vulkan validation reported {} errors during probe",
            report.vulkan.validation_errors
        ));
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_warm(
    spirv_dir: PathBuf,
    cache_dir: PathBuf,
    json: bool,
    enable_gpl: bool,
    workers: Option<usize>,
) -> Result<ExitCode, String> {
    let cfg = AotWarmConfig {
        spirv_dir,
        cache_dir,
        enable_gpl_fast_link: enable_gpl,
        worker_count: workers,
    };
    let (report, vvl_errors) =
        AotPipelineWarmer::warm_standalone(DeviceSelection::from_env(), ValidationMode::Auto, &cfg)
            .map_err(|e| e.to_string())?;

    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        println!(
            "AOT Warm: total={} compiled={} cache_hits={} failed={} gpl={} elapsed_ms={}",
            report.total,
            report.compiled,
            report.cache_hits,
            report.failed,
            report.gpl_fast_link_active,
            report.elapsed_ms
        );
    }

    if vvl_errors > 0 {
        return Err(format!(
            "Vulkan validation reported {vvl_errors} errors during warm"
        ));
    }
    if report.failed > 0 {
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_self_test(crash_dir: Option<PathBuf>, json: bool) -> Result<ExitCode, String> {
    // Validate explicit `--crash-dir` before booting the GPU self-test so bad paths fail fast.
    if let Some(dir) = crash_dir.as_deref() {
        validate_crash_dir(dir)?;
    }

    let diag = load_diag_report();
    let effective_crash_dir = resolve_crash_dir(crash_dir.as_deref(), &diag.config);
    let api_ring = ApiTraceRing::with_capacity(64);
    let telemetry = TelemetryRecorder::new();
    let start = Instant::now();

    api_ring.push(
        ApiEventKind::ExecuteCommandLists,
        Some(QueueRole::Direct),
        1,
        [0, 0],
    );

    let mut report = match run_headless_self_test(DeviceSelection::from_env(), ValidationMode::Auto) {
        Ok(r) => r,
        Err(e) => {
            let err_msg = e.to_string();
            telemetry.record_frame_duration(start.elapsed());
            return Err(attach_crash_bundle_on_error(
                err_msg.clone(),
                effective_crash_dir,
                format!("leonida-vk self-test failed before completion: {err_msg}"),
                None,
                &api_ring,
                telemetry.snapshot(),
            ));
        }
    };

    let wave5 = run_wave5_self_test();
    for msg in &wave5.details {
        report.details.push(format!("wave5: {msg}"));
    }
    report.passed = report.passed && wave5.all_passed();

    telemetry.inc_submits(1);
    if report.compute_shader_ok {
        telemetry.inc_dispatches(1);
    }
    if report.gpu_detile_dispatches > 0 {
        telemetry.inc_dispatches(report.gpu_detile_dispatches);
    }
    telemetry.record_present(Duration::from_millis(report.elapsed_ms));
    api_ring.push(
        ApiEventKind::SignalFence,
        Some(QueueRole::Direct),
        2,
        [u64::from(report.passed), report.validation_errors],
    );
    api_ring.push(
        ApiEventKind::Present,
        Some(QueueRole::Present),
        3,
        [report.elapsed_ms, 0],
    );

    let telemetry_snapshot = telemetry.snapshot();
    let succeeded = report.passed && report.validation_errors == 0;

    // Always write and verify a Manual crash bundle when `--crash-dir` is supplied on CLI;
    // also capture automatically when self-test fails or reports VVL errors and
    // `LEONIDA_VK_CRASH_DIR` is set.
    let bundle_target = crash_dir
        .as_deref()
        .or_else(|| (!succeeded).then_some(diag.config.crash_dir.as_deref()).flatten());
    let crash_bundle = match bundle_target {
        Some(dir) => Some(write_and_verify_crash_bundle(
            dir,
            CrashReason::Manual,
            format!(
                "leonida-vk self-test {} (elapsed={}ms, vvl_errors={})",
                if succeeded { "PASS" } else { "FAIL" },
                report.elapsed_ms,
                report.validation_errors
            ),
            Some(report.device_name.clone()),
            &api_ring,
            telemetry_snapshot.clone(),
        )?),
        None => None,
    };

    let cli_report = SelfTestCliReport {
        report,
        wayland_headless_fallback_ok: wave5.wayland_headless_fallback_ok,
        evdev_synthetic_input_ok: wave5.evdev_synthetic_input_ok,
        xaudio2_ring_mix_ok: wave5.xaudio2_ring_mix_ok,
        xaudio2_mixed_frames: wave5.mixed_frames,
        diag_config: diag.config,
        diag_warnings: diag.warnings,
        telemetry: telemetry_snapshot,
        api_events_recorded: api_ring.latest_seq(),
        crash_bundle,
    };

    if json {
        let text = serde_json::to_string_pretty(&cli_report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        let r = &cli_report.report;
        let verdict = if succeeded { "PASS" } else { "FAIL" };
        println!("Self-Test      : {verdict} ({} ms)", r.elapsed_ms);
        println!("Device         : {} ({})", r.device_name, r.memory_strategy);
        println!("  compute      : {}", r.compute_shader_ok);
        println!("  clear/copy   : {}", r.clear_copy_ok);
        println!("  timeline     : {}", r.timeline_fence_ok);
        println!("  mailbox      : {}", r.mailbox_compose_ok);
        println!(
            "  gpu_detile   : {} (gpu={}, cpu_fallback={}, bytes={})",
            r.gpu_detile_ok, r.gpu_detile_dispatches, r.cpu_detile_fallbacks, r.detile_bytes
        );
        println!("  wayland_fb   : {}", cli_report.wayland_headless_fallback_ok);
        println!("  evdev_input  : {}", cli_report.evdev_synthetic_input_ok);
        println!(
            "  xaudio2_mix  : {} (frames={})",
            cli_report.xaudio2_ring_mix_ok, cli_report.xaudio2_mixed_frames
        );
        println!("  vvl_errors   : {}", r.validation_errors);
        for d in &r.details {
            println!("  detail       : {d}");
        }
        println!(
            "Diagnostics    : any_enabled={} warnings={} api_events={}",
            cli_report.diag_config.is_any_enabled(),
            cli_report.diag_warnings.len(),
            cli_report.api_events_recorded
        );
        println!("Telemetry      : {}", cli_report.telemetry.format_hud_line());
        if let Some(ref b) = cli_report.crash_bundle {
            println!(
                "Crash Bundle   : {} (verified={}, json={})",
                b.bundle_dir, b.verified, b.json_path
            );
        }
    }

    if succeeded {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_run(opts: RunOptions) -> Result<ExitCode, String> {
    let json = opts.json;
    let report = execute_run(&opts)?;
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        print_run_text(&report);
    }
    if report.validation_errors > 0 {
        return Err(format!(
            "Vulkan validation reported {} errors during run",
            report.validation_errors
        ));
    }
    Ok(ExitCode::SUCCESS)
}

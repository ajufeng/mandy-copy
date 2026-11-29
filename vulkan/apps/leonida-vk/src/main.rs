//! `leonida-vk`: Leonida Rust Vulkan Runtime CLI (`probe`, `warm`, `self-test`, `run`).
//!
//! Zero PCI vendor IDs or vendor names appear here; hardware selection follows
//! `LEONIDA_VK_DEVICE` / `MESA_VK_DEVICE_SELECT` and probed Vulkan 1.3/1.4 capabilities.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod cli;

use std::process::ExitCode;

use serde::Serialize;
use vk_backend::{DeviceSelection, ValidationMode};
use vk_hle_bridge::{
    AotPipelineWarmer, AotWarmConfig, ProbeReport, probe_system, run_headless_self_test,
};

use cli::{CliCommand, HELP_TEXT, PeValidationSummary, VERSION, parse_args, validate_pe_file};

#[derive(Serialize)]
struct RunReadinessReport {
    status: &'static str,
    headless: bool,
    loader_stage: &'static str,
    pe: PeValidationSummary,
    host_probe: ProbeReport,
}

fn main() -> ExitCode {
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
        CliCommand::SelfTest { json } => cmd_self_test(json),
        CliCommand::Run {
            pe_path,
            headless,
            json,
        } => cmd_run(&pe_path, headless, json),
    }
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
        println!("Pipeline Layout: {} (maxPushConstants={} B)", v.pipeline_layout_tier, v.max_push_constants_size);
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
    spirv_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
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

fn cmd_self_test(json: bool) -> Result<ExitCode, String> {
    let report = run_headless_self_test(DeviceSelection::from_env(), ValidationMode::Auto)
        .map_err(|e| e.to_string())?;
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        let verdict = if report.passed { "PASS" } else { "FAIL" };
        println!("Self-Test      : {verdict} ({} ms)", report.elapsed_ms);
        println!("Device         : {} ({})", report.device_name, report.memory_strategy);
        println!("  compute      : {}", report.compute_shader_ok);
        println!("  clear/copy   : {}", report.clear_copy_ok);
        println!("  timeline     : {}", report.timeline_fence_ok);
        println!("  mailbox      : {}", report.mailbox_compose_ok);
        println!("  vvl_errors   : {}", report.validation_errors);
        for d in &report.details {
            println!("  detail       : {d}");
        }
    }
    if report.passed {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

fn cmd_run(pe_path: &std::path::Path, headless: bool, json: bool) -> Result<ExitCode, String> {
    let pe = validate_pe_file(pe_path).map_err(|e| e.to_string())?;
    let host_probe = probe_system(DeviceSelection::from_env(), ValidationMode::Auto)
        .map_err(|e| e.to_string())?;
    let report = RunReadinessReport {
        status: "ready_for_wave3_5_loader_hle",
        headless,
        loader_stage: "vk-linux-loader/vk-linux-hle wiring pending Wave 3.5",
        pe,
        host_probe,
    };
    if json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{text}");
    } else {
        println!(
            "Launch Host Ready: {} (x86_64={}, sections={}, headless={})",
            report.pe.path, report.pe.is_x86_64, report.pe.section_count, report.headless
        );
        println!(
            "Vulkan Host      : {} ({})",
            report.host_probe.vulkan.device_name, report.host_probe.vulkan.memory_strategy
        );
        println!("Loader Status    : {}", report.loader_stage);
    }
    if report.host_probe.vulkan.validation_errors > 0 {
        return Err(format!(
            "Vulkan validation reported {} errors during run host probe",
            report.host_probe.vulkan.validation_errors
        ));
    }
    Ok(ExitCode::SUCCESS)
}

//! Portable PE32+ inspection (`vk-linux-loader`) and native Linux x86-64 zero-Wine PE
//! execution host (`vk-linux-hle`) with integrated `vk-diag` telemetry and crash-bundle capture.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vk_backend::{DeviceSelection, QueueRole, ValidationMode};
use vk_diag::{
    ApiEventKind, ApiTraceRing, CrashReason, DiagConfig, DiagConfigWarning, TelemetryRecorder,
    TelemetrySnapshot,
};
use vk_hle_bridge::{ProbeReport, probe_system};
use vk_linux_hle::SandboxedVfs;
use vk_linux_loader::{IMAGE_FILE_MACHINE_AMD64, PeImage};

use crate::diag_support::{
    WrittenCrashBundle, attach_crash_bundle_on_error, load_diag_report, resolve_crash_dir,
    validate_crash_dir, write_and_verify_crash_bundle,
};
use crate::interactive::{
    DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_TITLE, DEFAULT_WINDOW_WIDTH, InteractiveBackends,
    InteractiveConfig, InteractiveSession,
};

/// Options passed to [`execute_run`].
#[derive(Clone, Debug)]
pub struct RunOptions {
    /// Path to the x86-64 PE32+ executable.
    pub pe_path: PathBuf,
    /// Run in headless mode without creating a presentation window.
    pub headless: bool,
    /// Opt-in interactive Wayland presentation window (`--window`).
    pub window: bool,
    /// Optional surface width in physical pixels (`--width`).
    pub width: Option<u32>,
    /// Optional surface height in physical pixels (`--height`).
    pub height: Option<u32>,
    /// Optional interactive window title (`--title`).
    pub title: Option<String>,
    /// Disable PipeWire audio output and force `SilentAudioSink` fallback (`--no-audio`).
    pub no_audio: bool,
    /// Map and execute the PE32+ natively on Linux x86-64 (zero Wine).
    pub execute: bool,
    /// Optional read-only canonicalized VFS root jail for guest file I/O.
    pub vfs_root: Option<PathBuf>,
    /// Optional crash-bundle output directory overriding `LEONIDA_VK_CRASH_DIR`.
    pub crash_dir: Option<PathBuf>,
    /// Emit structured JSON output instead of human-readable text.
    pub json: bool,
}

/// Portable structural metadata parsed from a PE32+ executable via [`PeImage::parse`].
///
/// Contains only structural header fields and imported DLL names (zero game content).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeSummary {
    /// Input filesystem path.
    pub path: String,
    /// Parsed raw image length in bytes (matches the parsed byte buffer).
    pub file_size_bytes: u64,
    /// COFF machine identifier formatted as hex (e.g. `"0x8664"`).
    pub machine_hex: String,
    /// `true` for AMD64 (`0x8664`) PE32+ images.
    pub is_x86_64: bool,
    /// Preferred 64-bit load base formatted as hex.
    pub image_base_hex: String,
    /// Total mapped virtual size in bytes (`SizeOfImage`).
    pub size_of_image: u32,
    /// Entry point RVA (`AddressOfEntryPoint`).
    pub entry_point_rva: u32,
    /// Entry point RVA formatted as hex.
    pub entry_point_rva_hex: String,
    /// Number of COFF sections.
    pub section_count: usize,
    /// Section names in file order.
    pub sections: Vec<String>,
    /// Imported DLL names from the Import Directory.
    pub import_dlls: Vec<String>,
    /// Total imported symbol thunks across all DLLs.
    pub import_symbol_count: usize,
    /// Number of parsed exports in the Export Directory.
    pub export_count: usize,
    /// Number of base relocation entries in `.reloc`.
    pub relocation_count: usize,
    /// Number of TLS callback pointers in the TLS Directory.
    pub tls_callback_count: usize,
    /// Number of `.pdata` `RUNTIME_FUNCTION` entries.
    pub pdata_count: usize,
}

/// Structured output emitted by `leonida-vk run`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunReport {
    /// High-level run outcome (`"executed"` or `"validated"`).
    pub status: String,
    /// Whether headless mode was requested.
    pub headless: bool,
    /// Active presentation mode (`"wayland"` or `"headless"`).
    pub presentation_mode: String,
    /// Active audio backend (`"pipewire"` or `"silent"`).
    pub audio_backend: String,
    /// Active input backend (`"evdev"` or `"synthetic"`).
    pub input_backend: String,
    /// Whether native Linux x86-64 guest PE execution ran to completion.
    pub executed: bool,
    /// Return value from the guest PE32+ entry point when `executed == true`.
    pub entry_exit_code: Option<i32>,
    /// Number of TLS callbacks executed before the entry point.
    pub tls_callbacks_invoked: usize,
    /// Actual mapped virtual base address formatted as hex when `executed == true`.
    pub mapped_base_hex: Option<String>,
    /// Whether the mapped PE32+ image was relocated away from its preferred `ImageBase`.
    pub relocated: Option<bool>,
    /// Active NT synchronization backend used by `HleHostState` when `executed == true`.
    pub ntsync_backend: Option<String>,
    /// Canonicalized VFS root jail path when `--vfs-root` was configured.
    pub vfs_root: Option<String>,
    /// Parsed PE32+ structural summary from `vk-linux-loader::PeImage::parse`
    /// (serialized as `"pe"` for schema backwards compatibility).
    #[serde(rename = "pe")]
    pub pe_summary: PeSummary,
    /// Active diagnostic switches parsed from `DiagConfig::from_env()`.
    pub diag_config: DiagConfig,
    /// Non-fatal parse warnings from `DiagConfig::from_env()`.
    pub diag_warnings: Vec<DiagConfigWarning>,
    /// Lock-free runtime telemetry snapshot captured around the run.
    pub telemetry: TelemetrySnapshot,
    /// Total API trace events recorded into `ApiTraceRing`.
    pub api_events_recorded: u64,
    /// Host Vulkan 1.3/1.4 + OS PAL capability probe report.
    pub host_probe: ProbeReport,
    /// Whether live [`vk_hle_bridge::VulkanRuntimeHost`] was booted and attached during execution.
    pub vulkan_runtime_active: bool,
    /// Total command-list segments replayed onto live Vulkan queues during guest execution.
    pub replayed_segments: u64,
    /// Total `PresentX` frames composed through `PresentBridge` during guest execution.
    pub composed_presents: u64,
    /// Vulkan validation error count observed during host probing & live execution (must be 0).
    pub validation_errors: u64,
    /// Written & verified crash bundle metadata, if captured.
    pub crash_bundle: Option<WrittenCrashBundle>,
}

/// Reads and parses a regular x86-64 PE32+ file using [`PeImage::parse`].
pub fn inspect_pe_file(path: &Path) -> Result<(Vec<u8>, PeSummary), String> {
    let path_str = path.display().to_string();
    let meta = fs::metadata(path)
        .map_err(|e| format!("PE path validation failed for `{path_str}`: {e}"))?;
    if !meta.is_file() {
        return Err(format!(
            "PE path validation failed for `{path_str}`: path is not a regular file"
        ));
    }
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read PE file `{path_str}`: {e}"))?;
    let pe = PeImage::parse(&bytes)
        .map_err(|e| format!("PE32+ parse failed for `{path_str}`: {e}"))?;

    let import_dlls: Vec<String> = pe.imports.iter().map(|m| m.dll_name.clone()).collect();
    let import_symbol_count: usize = pe.imports.iter().map(|m| m.thunks.len()).sum();
    let tls_callback_count = pe.tls.as_ref().map_or(0, |t| t.callback_vas.len());
    let summary = PeSummary {
        path: path_str,
        file_size_bytes: bytes.len() as u64,
        machine_hex: format!("{:#06x}", pe.machine),
        is_x86_64: pe.machine == IMAGE_FILE_MACHINE_AMD64,
        image_base_hex: format!("{:#018x}", pe.image_base),
        size_of_image: pe.size_of_image,
        entry_point_rva: pe.entry_point_rva,
        entry_point_rva_hex: format!("{:#010x}", pe.entry_point_rva),
        section_count: pe.sections.len(),
        sections: pe.sections.iter().map(|s| s.name.clone()).collect(),
        import_dlls,
        import_symbol_count,
        export_count: pe.exports.len(),
        relocation_count: pe.relocations.len(),
        tls_callback_count,
        pdata_count: pe.exception_functions.len(),
    };
    Ok((bytes, summary))
}

/// Runs `leonida-vk run`: validates CLI paths, parses PE32+, loads `DiagConfig`, probes host
/// Vulkan/PAL, and optionally executes the guest PE natively on Linux x86-64.
pub fn execute_run(opts: &RunOptions) -> Result<RunReport, String> {
    let diag = load_diag_report();
    let api_ring = ApiTraceRing::with_capacity(64);
    let telemetry = TelemetryRecorder::new();
    let run_start = Instant::now();

    // Validate explicit `--crash-dir` up front so traversal/control-char paths always fail fast,
    // even on successful runs without `--execute`.
    if let Some(dir) = opts.crash_dir.as_deref() {
        validate_crash_dir(dir)?;
    }
    let effective_crash_dir = resolve_crash_dir(opts.crash_dir.as_deref(), &diag.config);

    // Validate optional `--vfs-root` up front on all platforms so bad roots fail fast.
    let canonical_vfs_root = match opts.vfs_root.as_deref() {
        Some(dir) => {
            let vfs = SandboxedVfs::new(dir)
                .map_err(|e| format!("invalid --vfs-root `{}`: {e}", dir.display()))?;
            Some(vfs.root().to_path_buf())
        }
        None => None,
    };

    let (bytes, pe_summary) = inspect_pe_file(&opts.pe_path)?;

    let host_probe = match probe_system(DeviceSelection::from_env(), ValidationMode::Auto) {
        Ok(probe) => probe,
        Err(e) => {
            let err_msg = e.to_string();
            telemetry.record_frame_duration(run_start.elapsed());
            return Err(attach_crash_bundle_on_error(
                err_msg.clone(),
                effective_crash_dir,
                format!(
                    "Vulkan/PAL host probe failed while preparing `{}`: {err_msg}",
                    pe_summary.path
                ),
                None,
                &api_ring,
                telemetry.snapshot(),
            ));
        }
    };
    let device_label = Some(host_probe.vulkan.device_name.clone());
    let mut validation_errors = host_probe.vulkan.validation_errors;

    api_ring.push(
        ApiEventKind::ExecuteCommandLists,
        Some(QueueRole::Direct),
        1,
        [
            u64::from(pe_summary.entry_point_rva),
            pe_summary.section_count as u64,
        ],
    );

    let interactive_cfg = InteractiveConfig {
        window: opts.window,
        headless: opts.headless,
        width: opts.width.unwrap_or(DEFAULT_WINDOW_WIDTH),
        height: opts.height.unwrap_or(DEFAULT_WINDOW_HEIGHT),
        title: opts
            .title
            .clone()
            .unwrap_or_else(|| DEFAULT_WINDOW_TITLE.to_owned()),
        no_audio: opts.no_audio,
    };
    let mut interactive = InteractiveSession::open(&interactive_cfg)?;

    let mut executed = false;
    let mut entry_exit_code = None;
    let mut tls_callbacks_invoked = 0usize;
    let mut mapped_base_hex = None;
    let mut relocated = None;
    let mut ntsync_backend = None;
    let mut vulkan_runtime_active = false;
    let mut replayed_segments = 0u64;
    let mut composed_presents = 0u64;

    let backends = if opts.execute {
        match execute_native_pe(
            &opts.pe_path,
            &bytes,
            canonical_vfs_root.as_deref(),
            &mut interactive,
            &api_ring,
            &telemetry,
        ) {
            Ok(outcome) => {
                executed = true;
                entry_exit_code = Some(outcome.entry_exit_code);
                tls_callbacks_invoked = outcome.tls_callbacks_invoked;
                mapped_base_hex = Some(format!("{:#018x}", outcome.mapped_base));
                relocated = Some(outcome.relocated);
                ntsync_backend = Some(outcome.ntsync_backend);
                vulkan_runtime_active = outcome.vulkan_runtime_active;
                replayed_segments = outcome.replayed_segments;
                composed_presents = outcome.composed_presents;
                validation_errors = validation_errors.saturating_add(outcome.runtime_validation_errors);
                outcome.backends
            }
            Err(err_msg) => {
                telemetry.record_frame_duration(run_start.elapsed());
                return Err(attach_crash_bundle_on_error(
                    err_msg.clone(),
                    effective_crash_dir,
                    format!(
                        "native PE execution failed for `{}`: {err_msg}",
                        pe_summary.path
                    ),
                    device_label,
                    &api_ring,
                    telemetry.snapshot(),
                ));
            }
        }
    } else {
        interactive.probe_standalone()
    };
    drop(interactive);

    telemetry.record_frame_duration(run_start.elapsed());
    let telemetry_snapshot = telemetry.snapshot();

    let crash_bundle = if validation_errors > 0 {
        if let Some(crash_dir) = effective_crash_dir {
            Some(write_and_verify_crash_bundle(
                crash_dir,
                CrashReason::Manual,
                format!(
                    "Vulkan validation reported {validation_errors} errors during run of `{}`",
                    pe_summary.path
                ),
                device_label,
                &api_ring,
                telemetry_snapshot.clone(),
            )?)
        } else {
            None
        }
    } else {
        None
    };

    Ok(RunReport {
        status: if executed {
            "executed".to_owned()
        } else {
            "validated".to_owned()
        },
        headless: opts.headless,
        presentation_mode: backends.presentation_mode,
        audio_backend: backends.audio_backend,
        input_backend: backends.input_backend,
        executed,
        entry_exit_code,
        tls_callbacks_invoked,
        mapped_base_hex,
        relocated,
        ntsync_backend,
        vfs_root: canonical_vfs_root.map(|p| p.display().to_string()),
        pe_summary,
        diag_config: diag.config,
        diag_warnings: diag.warnings,
        telemetry: telemetry_snapshot,
        api_events_recorded: api_ring.latest_seq(),
        host_probe,
        vulkan_runtime_active,
        replayed_segments,
        composed_presents,
        validation_errors,
        crash_bundle,
    })
}

/// Prints a human-readable summary of [`RunReport`].
pub fn print_run_text(report: &RunReport) {
    let pe = &report.pe_summary;
    println!(
        "PE32+ Image    : {} (size={} B, x86_64={}, entry={}, sections={})",
        pe.path, pe.file_size_bytes, pe.is_x86_64, pe.entry_point_rva_hex, pe.section_count
    );
    println!(
        "PE Tables      : imports={} ({} symbols), tls_callbacks={}, pdata={}, relocs={}",
        if pe.import_dlls.is_empty() {
            "none".to_owned()
        } else {
            pe.import_dlls.join(", ")
        },
        pe.import_symbol_count,
        pe.tls_callback_count,
        pe.pdata_count,
        pe.relocation_count
    );
    println!(
        "Vulkan Host    : {} ({}, vvl_errors={})",
        report.host_probe.vulkan.device_name,
        report.host_probe.vulkan.memory_strategy,
        report.validation_errors
    );
    println!(
        "Execution      : status={} executed={} headless={} exit_code={:?} tls_ran={}",
        report.status,
        report.executed,
        report.headless,
        report.entry_exit_code,
        report.tls_callbacks_invoked
    );
    println!(
        "Interactive    : presentation={} audio={} input={}",
        report.presentation_mode, report.audio_backend, report.input_backend
    );
    if report.vulkan_runtime_active {
        println!(
            "Vulkan Runtime : active=true replayed_segments={} composed_presents={}",
            report.replayed_segments, report.composed_presents
        );
    }
    if let Some(ref base) = report.mapped_base_hex {
        println!(
            "Mapping        : base={} relocated={:?} ntsync={}",
            base,
            report.relocated,
            report.ntsync_backend.as_deref().unwrap_or("n/a")
        );
    }
    if let Some(ref vfs) = report.vfs_root {
        println!("VFS Root       : {vfs}");
    }
    println!(
        "Diagnostics    : any_enabled={} warnings={} api_events={}",
        report.diag_config.is_any_enabled(),
        report.diag_warnings.len(),
        report.api_events_recorded
    );
    println!("Telemetry      : {}", report.telemetry.format_hud_line());
    if let Some(ref b) = report.crash_bundle {
        println!(
            "Crash Bundle   : {} (verified={}, json={})",
            b.bundle_dir, b.verified, b.json_path
        );
    }
}

struct NativeExecOutcome {
    entry_exit_code: i32,
    tls_callbacks_invoked: usize,
    mapped_base: usize,
    relocated: bool,
    ntsync_backend: String,
    backends: InteractiveBackends,
    vulkan_runtime_active: bool,
    replayed_segments: u64,
    composed_presents: u64,
    runtime_validation_errors: u64,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn execute_native_pe(
    pe_path: &Path,
    bytes: &[u8],
    vfs_root: Option<&Path>,
    interactive: &mut InteractiveSession,
    api_ring: &ApiTraceRing,
    telemetry: &TelemetryRecorder,
) -> Result<NativeExecOutcome, String> {
    use std::time::Duration;
    use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
    use vk_linux_hle::{HleHostState, LinuxHleResolver, host_state::current_tid_u32};
    use vk_linux_loader::{GuestThreadContext, MapOptions, MappedPeModule};

    const DLL_PROCESS_ATTACH: u32 = 1;

    let host_state = match vfs_root {
        Some(root) => HleHostState::with_vfs_root(root)
            .map_err(|e| format!("failed to initialize HleHostState with VFS root: {e}"))?,
        None => HleHostState::new(),
    };
    let ntsync_backend = format!("{:?}", host_state.ntsync_backend());
    let backends = interactive.attach_to_hle_host(&host_state);
    let _hle_guard = host_state.activate();

    let resolver = LinuxHleResolver::new();
    let module = MappedPeModule::load(bytes, &resolver, MapOptions::default())
        .map_err(|e| format!("failed to map PE32+ image: {e}"))?;

    // Pre-validate entry point executability BEFORE booting Vulkan or running TLS callbacks so a
    // malformed PE with a zero or non-executable entry point fails fast with zero side effects.
    let entry_rva = module.entry_point_rva();
    if entry_rva == 0 || !module.is_rva_executable(entry_rva) {
        return Err(format!(
            "invalid or non-executable PE entry point RVA {entry_rva:#010x}"
        ));
    }

    // Boot live `VulkanRuntimeHost` attached to the Wayland/Headless `SurfaceHost` and route
    // guest `d3d12_x!D3D12XboxCreateDevice` calls to `vk_host.device_x()`.
    let mut rt_cfg = RuntimeConfig {
        app_name: "leonida-vk".to_owned(),
        surface_extent: interactive.surface_extent(),
        validation: ValidationMode::Auto,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        enable_capture_readback: interactive.is_headless(),
        ..RuntimeConfig::default()
    };
    if let Some(dir) = std::env::var_os("LEONIDA_SHADERS") {
        let p = PathBuf::from(dir);
        let idx = p.join("index.json");
        if idx.is_file() {
            let is_offline_manifest = fs::read_to_string(&idx)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .is_some_and(|v| v.get("manifest_version").is_some());
            if is_offline_manifest {
                rt_cfg.offline_spirv_dir = Some(p);
            } else {
                eprintln!(
                    "warning: LEONIDA_SHADERS `{}` is not an OfflineShaderIndex manifest; using OnlineRustSpirvProvider",
                    idx.display()
                );
            }
        }
    }
    let vk_host = if interactive.is_headless() {
        VulkanRuntimeHost::new_headless(rt_cfg)
    } else {
        let surface_host = interactive.take_surface_host()?;
        VulkanRuntimeHost::new_with_surface(rt_cfg, surface_host)
    }
    .map_err(|e| format!("failed to boot VulkanRuntimeHost: {e}"))?;
    let _d3d12_guard = vk_host.activate_d3d12_device();

    let main_mod_name = pe_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("guest.exe");
    host_state.register_main_module(main_mod_name, module.mapped_base());

    let mut thread_ctx = GuestThreadContext::new(
        module.mapped_base() as u64,
        u64::from(std::process::id()),
        u64::from(current_tid_u32()),
        module.tls_template(),
        module.tls_zero_fill(),
    );

    // SAFETY: Native guest execution was explicitly requested via `--execute`, establishing the
    // caller trust boundary that the PE image obeys the Win64 ABI without corrupting host memory.
    // `module` is parsed, relocated, IAT-resolved, and strictly W^X-protected; `call_tls_callbacks`
    // pre-validates every callback RVA as `PROT_EXEC`; and `_hle_guard`, `_d3d12_guard`, `vk_host`,
    // and pinned `thread_ctx` outlive the call.
    let tls_callbacks_invoked = unsafe {
        module.call_tls_callbacks(thread_ctx.teb_mut(), DLL_PROCESS_ATTACH)
    }
    .map_err(|e| format!("TLS callback execution failed: {e}"))?;

    // SAFETY: Native guest execution was explicitly requested via `--execute` under the same
    // Win64-ABI trust boundary. `entry_rva` was pre-validated non-zero and mapped `PROT_EXEC`
    // above, and `_hle_guard`, `_d3d12_guard`, `vk_host`, and pinned `thread_ctx` remain live
    // across the call while `ScopedGuestGs` installs and restores `GS:`.
    let entry_exit_code = unsafe {
        module.call_entry_point(thread_ctx.teb_mut(), DLL_PROCESS_ATTACH)
    }
    .map_err(|e| format!("entry point execution failed: {e}"))?;

    // Drain live GPU queues & flush any queued `PresentX` frames before collecting metrics and
    // tearing down `VulkanRuntimeHost` strictly before `InteractiveSession` (`WaylandWindow`).
    let _ = vk_host.wait_idle(Duration::from_secs(5));
    let composed_presents = vk_host.composed_present_count();
    if composed_presents > 0 {
        let _ = vk_host.flush_present();
    }
    let replayed_segments = vk_host.submitter().total_replayed_segments();
    let runtime_validation_errors = vk_host.validation_error_count();
    if runtime_validation_errors > 0 {
        for msg in vk_host.instance().validation_errors() {
            eprintln!("VVL: {msg}");
        }
    }
    drop(_d3d12_guard);
    drop(vk_host);

    interactive.pump_and_stop(&host_state);

    telemetry.inc_submits(replayed_segments.max(1));
    api_ring.push(
        ApiEventKind::SignalFence,
        Some(QueueRole::Direct),
        2,
        [entry_exit_code as u64, tls_callbacks_invoked as u64],
    );

    Ok(NativeExecOutcome {
        entry_exit_code,
        tls_callbacks_invoked,
        mapped_base: module.mapped_base(),
        relocated: module.is_relocated(),
        ntsync_backend,
        backends,
        vulkan_runtime_active: true,
        replayed_segments,
        composed_presents,
        runtime_validation_errors,
    })
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn execute_native_pe(
    _pe_path: &Path,
    _bytes: &[u8],
    _vfs_root: Option<&Path>,
    _interactive: &mut InteractiveSession,
    _api_ring: &ApiTraceRing,
    _telemetry: &TelemetryRecorder,
) -> Result<NativeExecOutcome, String> {
    Err(
        "native Linux PE execution (`--execute`) requires Linux x86-64 (target_os=linux, target_arch=x86_64)"
            .to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_linux_loader::SyntheticPeBuilder;

    #[test]
    fn inspects_synthetic_pe32_plus_portably() {
        let mut builder = SyntheticPeBuilder::new();
        builder
            .add_import("kernelbase.dll", "QueryPerformanceCounter")
            .add_import("xmem.dll", "XMemAlloc");
        builder.set_text(vec![0x31, 0xC0, 0xC3], 0);
        let built = builder.build();

        let tmp = std::env::temp_dir().join(format!(
            "leonida_vk_runner_inspect_{}_{}.exe",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::write(&tmp, &built.bytes).expect("write temp synthetic PE");

        let (bytes, summary) = inspect_pe_file(&tmp).expect("synthetic PE32+ must parse");
        let _ = fs::remove_file(&tmp);

        assert!(summary.is_x86_64);
        assert_eq!(summary.file_size_bytes, bytes.len() as u64);
        assert_eq!(summary.machine_hex, "0x8664");
        assert!(summary.section_count >= 1);
        assert_eq!(summary.import_dlls.len(), 2);
        assert_eq!(summary.import_symbol_count, 2);
        assert_ne!(summary.entry_point_rva, 0);
    }

    #[test]
    fn rejects_corrupt_and_missing_pe_files() {
        assert!(inspect_pe_file(Path::new("/nonexistent/leonida_missing_unit.exe")).is_err());

        let tmp = std::env::temp_dir().join(format!(
            "leonida_vk_runner_bad_{}.bin",
            std::process::id()
        ));
        fs::write(&tmp, b"NOT_A_PE_IMAGE").expect("write junk file");
        let res = inspect_pe_file(&tmp);
        let _ = fs::remove_file(&tmp);
        assert!(res.is_err());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rejects_non_executable_entry_before_running_tls_callbacks() {
        // Put an invalid `ud2` (`0x0F 0x0B`) as the TLS callback in `.text` so if TLS ran before
        // entry-point validation, the test process would trap with SIGILL!
        let mut b = SyntheticPeBuilder::new();
        b.add_rodata("non_exec_entry", 8, &[0xC3; 8]);
        let plan = b.plan_layout();
        b.set_text(vec![0x0F, 0x0B], 0);
        b.set_tls(&[1, 2, 3, 4], &[plan.text_rva]);
        let mut built = b.build();

        // Point `AddressOfEntryPoint` at `.rdata` (non-executable).
        let opt_off = 0x80 + 4 + 20;
        built.bytes[opt_off + 0x10..opt_off + 0x14]
            .copy_from_slice(&plan.rodata_rvas["non_exec_entry"].to_le_bytes());

        let ring = ApiTraceRing::with_capacity(16);
        let telemetry = TelemetryRecorder::new();
        let mut interactive = InteractiveSession::open(&InteractiveConfig {
            no_audio: true,
            ..InteractiveConfig::default()
        })
        .expect("headless interactive session");
        let err = execute_native_pe(
            Path::new("bad_entry.exe"),
            &built.bytes,
            None,
            &mut interactive,
            &ring,
            &telemetry,
        )
        .err()
        .expect("non-executable entry point must be rejected before TLS execution");
        assert!(
            err.contains("non-executable PE entry point"),
            "unexpected error: {err}"
        );
    }
}

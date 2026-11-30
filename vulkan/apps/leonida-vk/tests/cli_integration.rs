//! Live CLI integration tests for `leonida-vk` (`--help`, `--version`, `probe --json`,
//! `self-test [--crash-dir] --json`, `diag --json`, `warm`, and `run <synthetic-pe> [--execute]`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use vk_diag::{
    CrashBundle, CrashReason, ENV_BISECT_RANGE, ENV_CAPTURE_FRAME, ENV_CRASH_DIR, ENV_DUMP_SHADER,
    ENV_FORCE_MONO_PSO, ENV_FORCE_STRATEGY, ENV_LOG_SUBMITS, ENV_SYNC_EVERY_DRAW,
};
use vk_linux_loader::SyntheticPeBuilder;

fn bin_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_leonida-vk"));
    // Respect caller's MESA_VK_DEVICE_SELECT / LEONIDA_VK_DEVICE; otherwise default to `auto`
    // so integration tests stay portable across all Vulkan adapters.
    if std::env::var_os("MESA_VK_DEVICE_SELECT").is_none()
        && std::env::var_os("LEONIDA_VK_DEVICE").is_none()
    {
        cmd.env("LEONIDA_VK_DEVICE", "auto");
    }
    cmd
}

fn unique_temp_path(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()))
}

#[test]
fn cli_help_and_version_exit_zero() {
    let help = bin_cmd().arg("--help").output().expect("run --help");
    assert!(
        help.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&help.stderr)
    );
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("probe"));
    assert!(stdout.contains("warm"));
    assert!(stdout.contains("self-test"));
    assert!(stdout.contains("run"));
    assert!(stdout.contains("diag"));
    assert!(stdout.contains("--execute"));
    assert!(stdout.contains("--vfs-root"));
    assert!(stdout.contains("--crash-dir"));
    assert!(stdout.contains("--window"));
    assert!(stdout.contains("--width"));
    assert!(stdout.contains("--height"));
    assert!(stdout.contains("--title"));
    assert!(stdout.contains("--no-audio"));

    let ver = bin_cmd().arg("--version").output().expect("run --version");
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("leonida-vk"));
}

#[test]
fn cli_probe_json_exits_zero_with_vvl() {
    let out = bin_cmd()
        .args(["probe", "--json"])
        .output()
        .expect("run probe --json");
    assert!(
        out.status.success(),
        "probe --json failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("probe --json must emit valid JSON");
    assert!(val["vulkan"]["device_name"].is_string());
    assert!(val["vulkan"]["memory_strategy"].is_string());
    assert_eq!(val["vulkan"]["validation_errors"].as_u64(), Some(0));
    assert!(val["platform"]["os"].is_string());
    assert!(val["platform"]["ntsync_backend"].is_string());
    assert!(val["platform"]["gs_base_mechanism"].is_string());
}

#[test]
fn cli_self_test_json_passes_with_zero_vvl_errors() {
    let out = bin_cmd()
        .args(["self-test", "--json"])
        .output()
        .expect("run self-test --json");
    assert!(
        out.status.success(),
        "self-test --json failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("self-test --json must emit valid JSON");
    assert_eq!(
        val["passed"].as_bool(),
        Some(true),
        "self-test report: {val}"
    );
    assert_eq!(val["compute_shader_ok"].as_bool(), Some(true));
    assert_eq!(val["clear_copy_ok"].as_bool(), Some(true));
    assert_eq!(val["timeline_fence_ok"].as_bool(), Some(true));
    assert_eq!(val["mailbox_compose_ok"].as_bool(), Some(true));
    assert_eq!(val["gpu_detile_ok"].as_bool(), Some(true));
    assert!(val["gpu_detile_dispatches"].as_u64().unwrap_or(0) >= 2);
    assert!(val["cpu_detile_fallbacks"].as_u64().unwrap_or(0) >= 2);
    assert!(val["detile_bytes"].as_u64().unwrap_or(0) > 0);
    assert_eq!(val["wayland_headless_fallback_ok"].as_bool(), Some(true));
    assert_eq!(val["evdev_synthetic_input_ok"].as_bool(), Some(true));
    assert_eq!(val["xaudio2_ring_mix_ok"].as_bool(), Some(true));
    assert_eq!(val["xaudio2_mixed_frames"].as_u64(), Some(64));
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
    assert!(val["telemetry"]["submits_total"].as_u64().unwrap_or(0) >= 1);
    assert!(val["api_events_recorded"].as_u64().unwrap_or(0) >= 1);
    assert!(val["diag_config"].is_object());
}

#[test]
fn cli_run_validates_synthetic_pe_and_rejects_missing_path() {
    let missing = bin_cmd()
        .args(["run", "/nonexistent/leonida_missing.exe", "--headless"])
        .output()
        .expect("run missing pe");
    assert!(!missing.status.success());

    let mut builder = SyntheticPeBuilder::new();
    builder.add_import("kernelbase.dll", "QueryPerformanceCounter");
    builder.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let built = builder.build();

    let tmp_pe = unique_temp_path("leonida_vk_cli_validate_pe").with_extension("exe");
    fs::write(&tmp_pe, &built.bytes).expect("write temp synthetic PE");

    let out = bin_cmd()
        .args(["run", &tmp_pe.display().to_string(), "--headless", "--json"])
        .output()
        .expect("run synthetic pe");
    let _ = fs::remove_file(&tmp_pe);

    assert!(
        out.status.success(),
        "run synthetic PE failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("run --json must emit valid JSON");
    assert_eq!(val["status"].as_str(), Some("validated"));
    assert_eq!(val["headless"].as_bool(), Some(true));
    assert_eq!(val["executed"].as_bool(), Some(false));
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
    assert_eq!(val["pe"]["is_x86_64"].as_bool(), Some(true));
    assert!(val["pe"]["section_count"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(
        val["pe"]["import_dlls"],
        serde_json::json!(["kernelbase.dll"])
    );
    assert!(val["diag_config"].is_object());
    assert!(val["telemetry"].is_object());
    assert!(val["host_probe"]["vulkan"]["device_name"].is_string());
}

#[test]
fn cli_warm_cold_then_warm_journal_and_rejects_flag_swallowing() {
    let base = unique_temp_path("leonida_vk_cli_warm");
    let work_cwd = base.join("cwd");
    let spirv_dir = base.join("spirv");
    let cache_dir = base.join("cache");
    fs::create_dir_all(&work_cwd).expect("create temp cwd");
    fs::create_dir_all(&spirv_dir).expect("create temp spirv_dir");

    // 1. Flag-swallowing / missing-value error cases must fail cleanly without creating `--json`.
    let swallowed = bin_cmd()
        .current_dir(&work_cwd)
        .args(["warm", "--spirv-dir", "/tmp/s", "--cache-dir", "--json"])
        .output()
        .expect("run swallowed warm args");
    assert!(!swallowed.status.success());
    assert!(
        !work_cwd.join("--json").exists(),
        "warm CLI must never swallow --json as a cache directory"
    );

    let missing_val = bin_cmd()
        .current_dir(&work_cwd)
        .args(["warm", "--spirv-dir"])
        .output()
        .expect("run missing spirv-dir value");
    assert!(!missing_val.status.success());

    // 2. Write a minimal valid SPIR-V 1.5 GLCompute `main() {}` + versioned `index.json`.
    const MINIMAL_CS_SPV: &[u32] = &[
        0x0723_0203,
        0x0001_0500,
        0x0000_0000,
        0x0000_0006,
        0x0000_0000,
        (2 << 16) | 17,
        1,
        (3 << 16) | 14,
        0,
        1,
        (5 << 16) | 15,
        5,
        4,
        0x6E69_616D,
        0,
        (6 << 16) | 16,
        4,
        17,
        1,
        1,
        1,
        (2 << 16) | 19,
        2,
        (3 << 16) | 33,
        3,
        2,
        (5 << 16) | 54,
        2,
        4,
        0,
        3,
        (2 << 16) | 248,
        5,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut spv_bytes = Vec::with_capacity(MINIMAL_CS_SPV.len() * 4);
    for &w in MINIMAL_CS_SPV {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    fs::write(spirv_dir.join("noop_cs.spv"), &spv_bytes).expect("write minimal cs spv");

    let index_json = serde_json::json!({
        "manifest_version": vk_pipelines::CURRENT_MANIFEST_VERSION,
        "entries": {
            "noop_cs": {
                "manifest_version": vk_pipelines::CURRENT_MANIFEST_VERSION,
                "src_sha256": "0000000000000000000000000000000000000000000000000000000000000001",
                "fssm_sha256": null,
                "translator_rev": "cli-test",
                "shader_abi_version": 1,
                "stage": "Compute",
                "root_window": null,
                "push_constant_bytes": 160,
                "pc_tail_ubo": false,
                "mesh_compute": false,
                "bary_fallback": false,
                "wave_mode": "NativeWave32",
                "int64_addresses": true,
                "writes_buffer": false,
                "integer_dot_fallback": false,
                "f16_interp_fallback": false,
                "texel_offset_fallback": false,
                "address_guard": false,
                "descriptor_hash": "",
                "descriptor_table": "",
                "required_set0_bindings": [],
                "required_features": [],
                "stage_link_hash": 0,
                "exports_depth_or_stencil": false,
                "uses_post_depth_coverage": false,
                "early_fragment_tests": false,
                "spirv_path": "noop_cs.spv"
            }
        }
    });
    fs::write(
        spirv_dir.join("index.json"),
        serde_json::to_string_pretty(&index_json).unwrap(),
    )
    .expect("write index.json");

    // Cold warm run: compiles shader & writes .vkcache + known_pipelines.journal.
    let cold = bin_cmd()
        .args([
            "warm",
            "--spirv-dir",
            &spirv_dir.display().to_string(),
            "--cache-dir",
            &cache_dir.display().to_string(),
            "--json",
        ])
        .output()
        .expect("run cold warm --json");
    assert!(
        cold.status.success(),
        "cold warm failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cold.stdout),
        String::from_utf8_lossy(&cold.stderr)
    );
    let cold_val: serde_json::Value =
        serde_json::from_slice(&cold.stdout).expect("cold warm must emit JSON");
    assert_eq!(cold_val["total"].as_u64(), Some(1));
    assert_eq!(cold_val["compiled"].as_u64(), Some(1));
    assert_eq!(cold_val["failed"].as_u64(), Some(0));

    // Warm run: discovers the entry from `known_pipelines.journal` via BLAKE3 hex & hits cache!
    let warm = bin_cmd()
        .args([
            "warm",
            "--spirv-dir",
            &spirv_dir.display().to_string(),
            "--cache-dir",
            &cache_dir.display().to_string(),
            "--json",
        ])
        .output()
        .expect("run warm --json");
    assert!(
        warm.status.success(),
        "warm run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&warm.stdout),
        String::from_utf8_lossy(&warm.stderr)
    );
    let warm_val: serde_json::Value =
        serde_json::from_slice(&warm.stdout).expect("warm run must emit JSON");
    assert_eq!(warm_val["total"].as_u64(), Some(1));
    assert_eq!(warm_val["compiled"].as_u64(), Some(1));
    assert_eq!(warm_val["failed"].as_u64(), Some(0));
    assert_eq!(warm_val["entries_from_journal"].as_u64(), Some(1));
    assert!(
        warm_val["cache_hits"].as_u64().unwrap_or(0) >= 1,
        "warm CLI run must hit .vkcache: {warm_val}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn cli_self_test_writes_crash_bundle_and_diag_subcommand() {
    let base = unique_temp_path("leonida_vk_cli_selftest_crash");
    let crash_dir = base.join("cli_crash");
    let env_crash_dir = base.join("env_crash");

    // 1. `self-test --crash-dir <tmp> --json` must pass, override LEONIDA_VK_CRASH_DIR, and emit a
    // verified CrashBundle strictly into `--crash-dir`.
    let out = bin_cmd()
        .args([
            "self-test",
            "--crash-dir",
            &crash_dir.display().to_string(),
            "--json",
        ])
        .env(ENV_CRASH_DIR, env_crash_dir.display().to_string())
        .output()
        .expect("run self-test --crash-dir --json");
    assert!(
        out.status.success(),
        "self-test --crash-dir failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("self-test --json must emit valid JSON");
    assert_eq!(val["passed"].as_bool(), Some(true));
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
    assert_eq!(val["crash_bundle"]["verified"].as_bool(), Some(true));

    let bundle_json_path = crash_dir.join("bundle.json");
    let summary_md_path = crash_dir.join("summary.md");
    assert!(bundle_json_path.is_file(), "bundle.json must exist");
    assert!(summary_md_path.is_file(), "summary.md must exist");
    assert!(
        !env_crash_dir.join("bundle.json").exists(),
        "--crash-dir must take precedence over LEONIDA_VK_CRASH_DIR"
    );

    let bundle_bytes = fs::read(&bundle_json_path).expect("read bundle.json");
    let parsed_bundle: CrashBundle =
        serde_json::from_slice(&bundle_bytes).expect("bundle.json must parse as CrashBundle");
    assert_eq!(parsed_bundle.schema_version, CrashBundle::SCHEMA_VERSION);
    assert_eq!(parsed_bundle.reason, CrashReason::Manual);
    assert!(!parsed_bundle.api_events.is_empty());

    let summary_md = fs::read_to_string(&summary_md_path).expect("read summary.md");
    assert!(summary_md.contains("Leonida Vulkan Crash / Hang Bundle"));

    // 2. `diag --json` must surface active switches and non-fatal warnings without panicking.
    let diag_out = bin_cmd()
        .args(["diag", "--json"])
        .env(ENV_SYNC_EVERY_DRAW, "1")
        .env(ENV_FORCE_STRATEGY, "DeviceLocalStaged")
        .env(ENV_FORCE_MONO_PSO, "true")
        .env(ENV_DUMP_SHADER, "all")
        .env(ENV_CRASH_DIR, crash_dir.display().to_string())
        .env(ENV_BISECT_RANGE, "4..=12")
        .env(ENV_LOG_SUBMITS, "1")
        .env(ENV_CAPTURE_FRAME, "not_a_number")
        .output()
        .expect("run diag --json");
    assert!(
        diag_out.status.success(),
        "diag --json failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&diag_out.stdout),
        String::from_utf8_lossy(&diag_out.stderr)
    );
    let diag_val: serde_json::Value =
        serde_json::from_slice(&diag_out.stdout).expect("diag --json must emit valid JSON");
    assert_eq!(diag_val["any_enabled"].as_bool(), Some(true));
    assert_eq!(diag_val["config"]["sync_every_draw"].as_bool(), Some(true));
    assert_eq!(
        diag_val["config"]["force_strategy"].as_str(),
        Some("DeviceLocalStaged")
    );
    assert_eq!(diag_val["config"]["force_mono_pso"].as_bool(), Some(true));
    assert_eq!(diag_val["config"]["dump_shader"].as_str(), Some("All"));
    assert_eq!(diag_val["config"]["log_submits"].as_bool(), Some(true));
    assert_eq!(diag_val["config"]["capture_frame"], serde_json::Value::Null);
    let warnings = diag_val["warnings"]
        .as_array()
        .expect("warnings must be array");
    assert!(
        warnings
            .iter()
            .any(|w| w["var_name"].as_str() == Some(ENV_CAPTURE_FRAME)),
        "expected parse warning for {ENV_CAPTURE_FRAME}: {diag_val}"
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn cli_rejects_flag_swallowing_duplicates_and_path_traversal() {
    let base = unique_temp_path("leonida_vk_cli_sec");
    let cwd = base.join("cwd");
    fs::create_dir_all(&cwd).expect("create temp cwd");

    let mut builder = SyntheticPeBuilder::new();
    builder.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let valid_pe = base.join("valid.exe");
    fs::write(&valid_pe, &builder.build().bytes).expect("write valid synthetic PE");
    let regular_file = base.join("not_a_dir.txt");
    fs::write(&regular_file, b"hello").expect("write regular file");

    let pe_arg = valid_pe.display().to_string();
    let reg_arg = regular_file.display().to_string();

    let cases: &[&[&str]] = &[
        // Flag-swallowing / missing values
        &["self-test", "--crash-dir"],
        &["self-test", "--crash-dir", "--json"],
        &["run", ""],
        &["run", "game.exe", "--vfs-root"],
        &["run", "game.exe", "--vfs-root", "--execute"],
        &["run", "game.exe", "--crash-dir"],
        &["run", "game.exe", "--crash-dir", "--json"],
        // Duplicate flags across all subcommands
        &["probe", "--json", "--json"],
        &["diag", "--json", "--json"],
        &["self-test", "--json", "--json"],
        &["self-test", "--crash-dir", "/tmp/a", "--crash-dir", "/tmp/b"],
        &["warm", "--spirv-dir", "/tmp/a", "--cache-dir", "/tmp/b", "--json", "--json"],
        &["run", &pe_arg, "--headless", "--headless"],
        &["run", &pe_arg, "--vfs-root", "/tmp/a", "--vfs-root", "/tmp/b"],
        &["run", &pe_arg, "--crash-dir", "/tmp/a", "--crash-dir", "/tmp/b"],
        // Invalid `--vfs-root` (non-existent dir & regular file instead of dir)
        &["run", &pe_arg, "--headless", "--vfs-root", "/nonexistent/leonida_vfs_missing"],
        &["run", &pe_arg, "--headless", "--vfs-root", &reg_arg],
        // Path-traversal `--crash-dir ../escape` rejected upfront on BOTH `self-test` & `run`
        &["self-test", "--crash-dir", "../escape"],
        &["run", &pe_arg, "--headless", "--crash-dir", "../escape"],
    ];

    for args in cases {
        let out = bin_cmd()
            .current_dir(&cwd)
            .args(*args)
            .output()
            .expect("invoke CLI with invalid args");
        assert!(
            !out.status.success(),
            "expected failure for args {args:?}, got success:\nstdout:\n{}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    assert!(!cwd.join("--json").exists());
    assert!(!cwd.join("--execute").exists());
    assert!(!base.join("escape").exists());
    let _ = fs::remove_dir_all(&base);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Win64Asm {
    text_rva: u32,
    code: Vec<u8>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Win64Asm {
    fn new(text_rva: u32) -> Self {
        Self {
            text_rva,
            code: Vec::new(),
        }
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn cur_rva(&self) -> u32 {
        self.text_rva + self.code.len() as u32
    }

    fn emit_rip_disp32(&mut self, target_rva: u32) {
        let next_rip = self.cur_rva() + 4;
        let disp = (i64::from(target_rva) - i64::from(next_rip)) as i32;
        self.emit(&disp.to_le_bytes());
    }

    fn call_iat(&mut self, iat_rva: u32) {
        self.emit(&[0xFF, 0x15]);
        self.emit_rip_disp32(iat_rva);
    }

    fn lea_rdx_rip(&mut self, target_rva: u32) {
        self.emit(&[0x48, 0x8D, 0x15]);
        self.emit_rip_disp32(target_rva);
    }

    fn lea_r8_rip(&mut self, target_rva: u32) {
        self.emit(&[0x4C, 0x8D, 0x05]);
        self.emit_rip_disp32(target_rva);
    }

    fn jz_placeholder(&mut self) -> usize {
        self.emit(&[0x0F, 0x84, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    fn jnz_placeholder(&mut self) -> usize {
        self.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    fn jle_placeholder(&mut self) -> usize {
        self.emit(&[0x0F, 0x8E, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    fn patch_here(&mut self, patch_off: usize) {
        let target = self.code.len() as isize;
        let next = (patch_off + 4) as isize;
        let disp = (target - next) as i32;
        self.code[patch_off..patch_off + 4].copy_from_slice(&disp.to_le_bytes());
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn cli_run_executes_synthetic_win64_pe_natively_on_linux() {
    use vk_linux_hle::{D3D12XBOX_CHECKED_VERSION, IID_ID3D12_DEVICE};

    const XMEM_PATTERN: u64 = 0xCAFE_BABE_1337_C0DE;
    const EXPECTED_CHECKSUM: i64 = 0x1F;

    let mut builder = SyntheticPeBuilder::new();
    builder
        .add_import("kernelbase.dll", "QueryPerformanceCounter")
        .add_import("kernelbase.dll", "GetCurrentThreadId")
        .add_import("xmem.dll", "XMemAlloc")
        .add_import("xmem.dll", "XMemFree")
        .add_import("d3d12_x.dll", "D3D12XboxCreateDevice");

    // D3D12XBOX_CREATE_DEVICE_PARAMETERS { Version, ProcessDebugFlags, RingSize, ScratchSize }
    let mut params_bytes = Vec::with_capacity(16);
    params_bytes.extend_from_slice(&D3D12XBOX_CHECKED_VERSION.to_le_bytes());
    params_bytes.extend_from_slice(&0u32.to_le_bytes());
    params_bytes.extend_from_slice(&0u32.to_le_bytes());
    params_bytes.extend_from_slice(&0u32.to_le_bytes());
    builder.add_rodata("d3d12_params", 8, &params_bytes);

    let mut iid_bytes = Vec::with_capacity(16);
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data1.to_le_bytes());
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data2.to_le_bytes());
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data3.to_le_bytes());
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data4);
    builder.add_rodata("iid_device", 8, &iid_bytes);

    let plan = builder.plan_layout();
    let iat = |dll: &str, sym: &str| -> u32 { plan.iat_rvas[&(dll.to_string(), sym.to_string())] };
    let params_rva = plan.rodata_rvas["d3d12_params"];
    let iid_rva = plan.rodata_rvas["iid_device"];

    let mut asm = Win64Asm::new(plan.text_rva);
    // Prologue: push rbx; push rsi; push rdi; sub rsp, 0x40
    asm.emit(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x40]);
    // xor ebx, ebx
    asm.emit(&[0x31, 0xDB]);

    // Step 1 (bit 0 = 0x01): Read gs:[0x30] guest TEB self-pointer
    asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00]);
    asm.emit(&[0x48, 0x85, 0xC0]);
    let skip1 = asm.jz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x01]);
    asm.patch_here(skip1);

    // Step 2 (bit 1 = 0x02): kernelbase!QueryPerformanceCounter via IAT
    asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20]); // lea rcx, [rsp+0x20]
    asm.call_iat(iat("kernelbase.dll", "QueryPerformanceCounter"));
    asm.emit(&[0x85, 0xC0]);
    let skip2a = asm.jz_placeholder();
    asm.emit(&[0x48, 0x83, 0x7C, 0x24, 0x20, 0x00]);
    let skip2b = asm.jle_placeholder();
    asm.emit(&[0x83, 0xCB, 0x02]);
    asm.patch_here(skip2a);
    asm.patch_here(skip2b);

    // Step 3 (bit 2 = 0x04): xmem!XMemAlloc -> write/read -> xmem!XMemFree via IAT
    asm.emit(&[0xB9, 0x00, 0x01, 0x00, 0x00]); // mov ecx, 256
    asm.emit(&[0x31, 0xD2]); // xor edx, edx
    asm.call_iat(iat("xmem.dll", "XMemAlloc"));
    asm.emit(&[0x48, 0x89, 0xC6]); // mov rsi, rax
    asm.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    let skip3a = asm.jz_placeholder();
    asm.emit(&[0x48, 0xB9]); // mov rcx, XMEM_PATTERN
    asm.emit(&XMEM_PATTERN.to_le_bytes());
    asm.emit(&[0x48, 0x89, 0x0E]); // mov [rsi], rcx
    asm.emit(&[0x48, 0x8B, 0x06]); // mov rax, [rsi]
    asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
    asm.emit(&[0x40, 0x0F, 0x94, 0xC7]); // sete dil
    asm.emit(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
    asm.emit(&[0x31, 0xD2]); // xor edx, edx
    asm.call_iat(iat("xmem.dll", "XMemFree"));
    asm.emit(&[0x40, 0x84, 0xFF]); // test dil, dil
    let skip3b = asm.jz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x04]);
    asm.patch_here(skip3a);
    asm.patch_here(skip3b);

    // Step 4 (bit 3 = 0x08): d3d12_x!D3D12XboxCreateDevice -> IUnknown::Release (vtable slot 2)
    asm.emit(&[0x31, 0xC9]); // xor ecx, ecx
    asm.lea_rdx_rip(params_rva); // rdx = &params
    asm.lea_r8_rip(iid_rva); // r8 = &IID_ID3D12_DEVICE
    asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x28]); // lea r9, [rsp+0x28]
    asm.call_iat(iat("d3d12_x.dll", "D3D12XboxCreateDevice"));
    asm.emit(&[0x85, 0xC0]); // S_OK == 0
    let skip4a = asm.jnz_placeholder();
    asm.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x28]); // mov rcx, [rsp+0x28]
    asm.emit(&[0x48, 0x85, 0xC9]);
    let skip4b = asm.jz_placeholder();
    asm.emit(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
    asm.emit(&[0xFF, 0x50, 0x10]); // call qword ptr [rax + 16] (IUnknown::Release)
    asm.emit(&[0x83, 0xF8, 0x01]); // refcount == 1 (live VulkanRuntimeHost still holds its DeviceX ref)
    let skip4c = asm.jnz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x08]);
    asm.patch_here(skip4a);
    asm.patch_here(skip4b);
    asm.patch_here(skip4c);

    // Step 5 (bit 4 = 0x10): Verify gs:[0x48] (UniqueThread) matches kernelbase!GetCurrentThreadId
    asm.call_iat(iat("kernelbase.dll", "GetCurrentThreadId"));
    asm.emit(&[0x89, 0xC6]); // mov esi, eax (zero-extends to rsi)
    asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x48, 0x00, 0x00, 0x00]); // mov rax, gs:[0x48]
    asm.emit(&[0x48, 0x39, 0xF0]); // cmp rax, rsi
    let skip5 = asm.jnz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x10]);
    asm.patch_here(skip5);

    // Epilogue: mov eax, ebx; add rsp, 0x40; pop rdi; pop rsi; pop rbx; ret
    asm.emit(&[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x40, 0x5F, 0x5E, 0x5B, 0xC3]);

    builder.set_text(asm.code, 0);
    let built = builder.build();

    let work_dir = unique_temp_path("leonida_vk_cli_exec");
    let vfs_dir = work_dir.join("vfs");
    let pe_path = work_dir.join("synthetic_guest.exe");
    fs::create_dir_all(&vfs_dir).expect("create temp vfs dir");
    fs::write(&pe_path, &built.bytes).expect("write temp synthetic PE");

    let out = bin_cmd()
        .args([
            "run",
            &pe_path.display().to_string(),
            "--headless",
            "--execute",
            "--vfs-root",
            &vfs_dir.display().to_string(),
            "--json",
        ])
        .output()
        .expect("run native synthetic PE via leonida-vk");

    assert!(
        out.status.success(),
        "run --execute failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("run --execute --json must emit valid JSON");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["executed"].as_bool(), Some(true));
    assert_eq!(
        val["entry_exit_code"].as_i64(),
        Some(EXPECTED_CHECKSUM),
        "guest PE must pass all 5 native steps (gs:[0x30], QPC, XMem, D3D12XboxCreateDevice+Release, gs:[0x48]==GetCurrentThreadId): {val}"
    );
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
    assert_eq!(val["vulkan_runtime_active"].as_bool(), Some(true));
    assert!(val["mapped_base_hex"].is_string());
    assert!(val["vfs_root"].is_string());
    assert!(val["api_events_recorded"].as_u64().unwrap_or(0) >= 2);
    assert!(val["telemetry"]["submits_total"].as_u64().unwrap_or(0) >= 1);

    // Verify failure crash-bundle precedence:
    // (a) `--crash-dir` overrides `LEONIDA_VK_CRASH_DIR`, and
    // (b) `LEONIDA_VK_CRASH_DIR` fallback works when `--crash-dir` is omitted.
    let mut bad_builder = SyntheticPeBuilder::new();
    bad_builder.add_import("nonexistent_test.dll", "MissingProc");
    bad_builder.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let bad_pe = work_dir.join("unresolved_import.exe");
    fs::write(&bad_pe, &bad_builder.build().bytes).expect("write bad synthetic PE");

    let cli_crash_dir = work_dir.join("cli_fail_crash");
    let ignored_env_dir = work_dir.join("ignored_env_crash");
    let fail_cli = bin_cmd()
        .args([
            "run",
            &bad_pe.display().to_string(),
            "--headless",
            "--execute",
            "--crash-dir",
            &cli_crash_dir.display().to_string(),
        ])
        .env(ENV_CRASH_DIR, ignored_env_dir.display().to_string())
        .output()
        .expect("run failing synthetic PE with --crash-dir");
    assert!(!fail_cli.status.success());
    assert!(cli_crash_dir.join("bundle.json").is_file());
    assert!(cli_crash_dir.join("summary.md").is_file());
    assert!(
        !ignored_env_dir.join("bundle.json").exists(),
        "--crash-dir must override LEONIDA_VK_CRASH_DIR on run failure"
    );

    let env_fallback_dir = work_dir.join("env_fallback_crash");
    let fail_env = bin_cmd()
        .args([
            "run",
            &bad_pe.display().to_string(),
            "--headless",
            "--execute",
        ])
        .env(ENV_CRASH_DIR, env_fallback_dir.display().to_string())
        .output()
        .expect("run failing synthetic PE with LEONIDA_VK_CRASH_DIR");
    assert!(!fail_env.status.success());
    assert!(
        env_fallback_dir.join("bundle.json").is_file(),
        "LEONIDA_VK_CRASH_DIR fallback must write bundle.json on run --execute failure"
    );
    assert!(
        env_fallback_dir.join("summary.md").is_file(),
        "LEONIDA_VK_CRASH_DIR fallback must write summary.md on run --execute failure"
    );

    let _ = fs::remove_dir_all(&work_dir);
}

//! Live CLI integration tests for `leonida-vk` (`--help`, `--version`, `probe --json`,
//! `self-test --json`, and `run <synthetic-pe> --headless --json`).

use std::fs;
use std::process::Command;

fn bin_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_leonida-vk"));
    // Respect caller's MESA_VK_DEVICE_SELECT / VK_INSTANCE_LAYERS; if unset, pin Raphael iGPU
    // so live CLI tests never touch RX 7900 XTX.
    if std::env::var_os("MESA_VK_DEVICE_SELECT").is_none()
        && std::env::var_os("LEONIDA_VK_DEVICE").is_none()
    {
        cmd.env("LEONIDA_VK_DEVICE", "1002:164e");
    }
    cmd
}

#[test]
fn cli_help_and_version_exit_zero() {
    let help = bin_cmd().arg("--help").output().expect("run --help");
    assert!(help.status.success(), "stderr: {}", String::from_utf8_lossy(&help.stderr));
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("probe"));
    assert!(stdout.contains("warm"));
    assert!(stdout.contains("self-test"));
    assert!(stdout.contains("run"));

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
    assert_eq!(val["passed"].as_bool(), Some(true), "self-test report: {val}");
    assert_eq!(val["compute_shader_ok"].as_bool(), Some(true));
    assert_eq!(val["clear_copy_ok"].as_bool(), Some(true));
    assert_eq!(val["timeline_fence_ok"].as_bool(), Some(true));
    assert_eq!(val["mailbox_compose_ok"].as_bool(), Some(true));
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
}

#[test]
fn cli_run_validates_synthetic_pe_and_rejects_missing_path() {
    let missing = bin_cmd()
        .args(["run", "/nonexistent/leonida_missing.exe", "--headless"])
        .output()
        .expect("run missing pe");
    assert!(!missing.status.success());

    let tmp_pe = std::env::temp_dir().join(format!(
        "leonida_vk_cli_test_pe_{}.bin",
        std::process::id()
    ));
    let mut header = vec![0u8; 0x80];
    header[0..2].copy_from_slice(b"MZ");
    header[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    header[0x40..0x44].copy_from_slice(b"PE\0\0");
    header[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes());
    header[0x46..0x48].copy_from_slice(&2u16.to_le_bytes());
    fs::write(&tmp_pe, &header).expect("write temp synthetic PE");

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
    assert_eq!(val["status"].as_str(), Some("ready_for_wave3_5_loader_hle"));
    assert_eq!(val["headless"].as_bool(), Some(true));
    assert_eq!(val["pe"]["is_x86_64"].as_bool(), Some(true));
}

#[test]
fn cli_warm_cold_then_warm_journal_and_rejects_flag_swallowing() {
    let base = std::env::temp_dir().join(format!(
        "leonida_vk_cli_warm_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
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

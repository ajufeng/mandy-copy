//! Wave 5B CLI integration tests for `leonida-vk`:
//! - Interactive `run` flags (`--window`, `--width`, `--height`, `--title`, `--no-audio`)
//! - Mutual exclusion (`--headless` vs `--window`), duplicate-flag, and flag-swallowing rejection
//! - `RunReport` reporting `presentation_mode`, `audio_backend`, and `input_backend`
//! - Automatic Wayland -> headless fallback when `WAYLAND_DISPLAY` is absent
//! - Extended `self-test` human-readable text output covering Wave 4C detile + Wave 5A checks

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use vk_linux_loader::SyntheticPeBuilder;

fn bin_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_leonida-vk"));
    if std::env::var_os("MESA_VK_DEVICE_SELECT").is_none()
        && std::env::var_os("LEONIDA_VK_DEVICE").is_none()
    {
        cmd.env("LEONIDA_VK_DEVICE", "1002:164e");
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
fn cli_run_interactive_flags_and_wayland_headless_fallback() {
    let mut builder = SyntheticPeBuilder::new();
    builder.add_import("kernelbase.dll", "QueryPerformanceCounter");
    builder.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let built = builder.build();

    let tmp_pe = unique_temp_path("leonida_vk_w5b_pe").with_extension("exe");
    fs::write(&tmp_pe, &built.bytes).expect("write temp synthetic PE");
    let pe_arg = tmp_pe.display().to_string();

    // 1. `--window --width 800 --height 600 --title ... --no-audio --json` with WAYLAND_DISPLAY
    //    removed must cleanly fall back to headless + silent audio with 0 VVL errors.
    let out = bin_cmd()
        .env_remove("WAYLAND_DISPLAY")
        .args([
            "run",
            &pe_arg,
            "--window",
            "--width",
            "800",
            "--height",
            "600",
            "--title",
            "Leonida Wave 5B",
            "--no-audio",
            "--json",
        ])
        .output()
        .expect("run interactive fallback");
    assert!(
        out.status.success(),
        "interactive fallback failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("must emit valid JSON");
    assert_eq!(val["status"].as_str(), Some("validated"));
    assert_eq!(val["headless"].as_bool(), Some(false));
    assert_eq!(val["presentation_mode"].as_str(), Some("headless"));
    assert_eq!(val["audio_backend"].as_str(), Some("silent"));
    let input_backend = val["input_backend"].as_str().unwrap_or("");
    assert!(
        input_backend == "evdev" || input_backend == "synthetic",
        "unexpected input_backend: {input_backend:?}"
    );
    assert_eq!(val["validation_errors"].as_u64(), Some(0));

    // 2. `--headless --no-audio` in text mode reports interactive backends cleanly.
    let text_out = bin_cmd()
        .args(["run", &pe_arg, "--headless", "--no-audio"])
        .output()
        .expect("run headless text mode");
    assert!(
        text_out.status.success(),
        "run headless text failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&text_out.stdout),
        String::from_utf8_lossy(&text_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&text_out.stdout);
    assert!(stdout.contains("Interactive    : presentation=headless audio=silent"));

    // 3. Reject conflicting `--headless --window`, duplicate flags, flag-swallowing, and bad dims.
    let invalid_cases: &[&[&str]] = &[
        &["run", &pe_arg, "--headless", "--window"],
        &["run", &pe_arg, "--window", "--headless"],
        &["run", &pe_arg, "--window", "--window"],
        &["run", &pe_arg, "--no-audio", "--no-audio"],
        &["run", &pe_arg, "--width", "800", "--width", "1280"],
        &["run", &pe_arg, "--height", "600", "--height", "720"],
        &["run", &pe_arg, "--title", "One", "--title", "Two"],
        &["run", &pe_arg, "--width", "--json"],
        &["run", &pe_arg, "--height", "--no-audio"],
        &["run", &pe_arg, "--title", "--json"],
        &["run", &pe_arg, "--width", "0"],
        &["run", &pe_arg, "--height", "0"],
        &["run", &pe_arg, "--width", "99999"],
    ];
    for args in invalid_cases {
        let res = bin_cmd()
            .args(*args)
            .output()
            .expect("invoke invalid interactive args");
        assert!(
            !res.status.success(),
            "expected failure for {args:?}, got success:\n{}",
            String::from_utf8_lossy(&res.stdout)
        );
    }

    let _ = fs::remove_file(&tmp_pe);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn cli_run_execute_reports_interactive_backends_with_no_audio() {
    let mut builder = SyntheticPeBuilder::new();
    builder.add_import("kernelbase.dll", "QueryPerformanceCounter");
    // Minimal `xor eax, eax; ret` returning exit code 0.
    builder.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let built = builder.build();

    let tmp_pe = unique_temp_path("leonida_vk_w5b_exec").with_extension("exe");
    fs::write(&tmp_pe, &built.bytes).expect("write temp synthetic PE");

    let out = bin_cmd()
        .env_remove("WAYLAND_DISPLAY")
        .args([
            "run",
            &tmp_pe.display().to_string(),
            "--window",
            "--no-audio",
            "--execute",
            "--json",
        ])
        .output()
        .expect("run native PE with interactive wiring");
    let _ = fs::remove_file(&tmp_pe);

    assert!(
        out.status.success(),
        "run --window --no-audio --execute failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("must emit valid JSON");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["executed"].as_bool(), Some(true));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(0));
    assert_eq!(val["presentation_mode"].as_str(), Some("headless"));
    assert_eq!(val["audio_backend"].as_str(), Some("silent"));
    let input_backend = val["input_backend"].as_str().unwrap_or("");
    assert!(input_backend == "evdev" || input_backend == "synthetic");
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
}

#[test]
fn cli_self_test_text_mode_reports_wave4c_detile_and_wave5a_checks() {
    let out = bin_cmd()
        .arg("self-test")
        .output()
        .expect("run self-test text");
    assert!(
        out.status.success(),
        "self-test text failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Self-Test      : PASS"), "stdout:\n{stdout}");
    assert!(stdout.contains("gpu_detile   : true"), "stdout:\n{stdout}");
    assert!(stdout.contains("wayland_fb   : true"), "stdout:\n{stdout}");
    assert!(stdout.contains("evdev_input  : true"), "stdout:\n{stdout}");
    assert!(stdout.contains("xaudio2_mix  : true"), "stdout:\n{stdout}");
    assert!(stdout.contains("vvl_errors   : 0"), "stdout:\n{stdout}");
}

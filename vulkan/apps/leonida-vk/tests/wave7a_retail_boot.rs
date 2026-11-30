//! Wave 7A retail-boot integration tests for `leonida-vk`:
//! - `--unresolved-imports=log-and-stub` (vs default strict `error`) with JSON & text summaries
//! - Multi-DLL sidecar auto-discovery across `pe_path.parent()` + `--vfs-root` (and `--no-sidecars`)
//! - Live `PEB.Ldr` module list populated before `DllMain` / entry point
//! - Live `HostMediaRuntime` background audio mixer & Wayland/evdev input pump start/stop cleanly
//!   with zero hangs and 0 VVL+SyncVal errors

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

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
        cmd.env("LEONIDA_VK_DEVICE", "auto");
    }
    cmd
}

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn emit_call_iat(code: &mut Vec<u8>, text_rva: u32, iat_rva: u32) {
    code.extend_from_slice(&[0xFF, 0x15]);
    let next_rva = text_rva + code.len() as u32 + 4;
    let disp = (iat_rva as i64 - next_rva as i64) as i32;
    code.extend_from_slice(&disp.to_le_bytes());
}

#[test]
fn wave7a_unresolved_imports_strict_vs_log_and_stub() {
    let dir = unique_temp_dir("leonida_w7a_unresolved");

    // Synthetic PE importing an unknown DLL symbol plus `kernelbase!GetCurrentProcessId`.
    // Calls the unknown symbol (stub returns 0), adds 77, returns 77.
    let mut b = SyntheticPeBuilder::new();
    b.add_import("mystery_sdk.dll", "UnknownRetailFunc");
    b.add_import("kernelbase.dll", "GetCurrentProcessId");
    let plan = b.plan_layout();
    let iat_unknown = plan.iat_rvas[&(
        "mystery_sdk.dll".to_string(),
        "UnknownRetailFunc".to_string(),
    )];

    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    emit_call_iat(&mut code, plan.text_rva, iat_unknown); // returns 0 from stub thunk
    code.extend_from_slice(&[0x83, 0xC0, 77]); // add eax, 77
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret
    b.set_text(code, 0);

    let pe_path = dir.join("stub_test.exe");
    fs::write(&pe_path, &b.build().bytes).expect("write stub_test.exe");
    let pe_arg = pe_path.display().to_string();

    // 1. Default strict policy (`error`) MUST reject unresolved imports!
    let strict = bin_cmd()
        .args(["run", &pe_arg, "--execute", "--headless", "--no-audio", "--json"])
        .output()
        .expect("run strict unresolved import");
    assert!(
        !strict.status.success(),
        "expected strict mode to fail on unresolved import"
    );

    // 2. `--unresolved-imports=log-and-stub` succeeds, stubs cleanly, and reports JSON summary!
    let stubbed = bin_cmd()
        .args([
            "run",
            &pe_arg,
            "--execute",
            "--headless",
            "--no-audio",
            "--unresolved-imports=log-and-stub",
            "--json",
        ])
        .output()
        .expect("run log-and-stub JSON");
    assert!(
        stubbed.status.success(),
        "log-and-stub JSON failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&stubbed.stdout),
        String::from_utf8_lossy(&stubbed.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&stubbed.stdout).expect("valid JSON RunReport");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(77));
    assert_eq!(val["unresolved_import_policy"].as_str(), Some("log-and-stub"));
    let stubs = val["stubbed_imports"].as_array().expect("stubbed_imports array");
    assert!(
        stubs
            .iter()
            .any(|s| s.as_str() == Some("mystery_sdk.dll!UnknownRetailFunc")),
        "missing expected stubbed import in {stubs:?}"
    );
    assert_eq!(val["validation_errors"].as_u64(), Some(0));

    // 3. Space-separated `--unresolved-imports log-and-stub` text output shows stub summary!
    let text = bin_cmd()
        .args([
            "run",
            &pe_arg,
            "--execute",
            "--headless",
            "--no-audio",
            "--unresolved-imports",
            "log-and-stub",
        ])
        .output()
        .expect("run log-and-stub text");
    assert!(
        text.status.success(),
        "log-and-stub text failed:\n{}",
        String::from_utf8_lossy(&text.stderr)
    );
    let stdout = String::from_utf8_lossy(&text.stdout);
    assert!(
        stdout.contains("Stubbed Imports: policy=log-and-stub count=1 [mystery_sdk.dll!UnknownRetailFunc]"),
        "unexpected text output:\n{stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave7a_multi_dll_sidecars_peb_ldr_and_no_sidecars_flag() {
    let root = unique_temp_dir("leonida_w7a_sidecars");
    let vfs_dir = root.join("vfs");
    fs::create_dir_all(&vfs_dir).expect("create vfs_dir");

    // sidecar_b.dll lives inside `--vfs-root`: DllMain sets flag and returns 1; exports `ValB` = 19.
    let mut b_dll = SyntheticPeBuilder::new();
    let b_plan = b_dll.plan_layout();
    let mut b_code = Vec::new();
    b_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // DllMain: mov eax, 1; ret
    let val_b_off = b_code.len() as u32;
    b_code.extend_from_slice(&[0xB8, 19, 0, 0, 0, 0xC3]); // ValB: mov eax, 19; ret
    b_dll.set_text(b_code, 0);
    b_dll.add_export("ValB", b_plan.text_rva + val_b_off);
    fs::write(vfs_dir.join("sidecar_b.dll"), &b_dll.build().bytes).expect("write sidecar_b.dll");

    // sidecar_a.dll lives next to `app.exe`: imports `sidecar_b.dll!ValB`, exports `ValA` = ValB() + 20 = 39.
    let mut a_dll = SyntheticPeBuilder::new();
    a_dll.add_import("sidecar_b.dll", "ValB");
    let a_plan = a_dll.plan_layout();
    let a_iat_val_b = a_plan.iat_rvas[&("sidecar_b.dll".to_string(), "ValB".to_string())];
    let mut a_code = Vec::new();
    a_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // DllMain: mov eax, 1; ret
    let val_a_off = a_code.len() as u32;
    a_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut a_code, a_plan.text_rva, a_iat_val_b);
    a_code.extend_from_slice(&[0x83, 0xC0, 20]); // add eax, 20
    a_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    a_dll.set_text(a_code, 0);
    a_dll.add_export("ValA", a_plan.text_rva + val_a_off);
    fs::write(root.join("sidecar_a.dll"), &a_dll.build().bytes).expect("write sidecar_a.dll");

    // app.exe: calls `sidecar_a.dll!ValA` (39) + counts modules in `PEB.Ldr.InLoadOrderModuleList` (3) = 42!
    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.add_import("sidecar_a.dll", "ValA");
    let exe_plan = exe_b.plan_layout();
    let iat_val_a = exe_plan.iat_rvas[&("sidecar_a.dll".to_string(), "ValA".to_string())];

    let mut code = Vec::new();
    code.extend_from_slice(&[0x53, 0x48, 0x83, 0xEC, 0x20]); // push rbx; sub rsp, 0x20
    emit_call_iat(&mut code, exe_plan.text_rva, iat_val_a);
    code.extend_from_slice(&[0x89, 0xC3]); // mov ebx, eax (39)
    // Walk gs:[0x60]->Ldr (+0x18)->InLoadOrderModuleList (+0x10)
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00]); // mov rax, gs:[0x60]
    code.extend_from_slice(&[0x48, 0x8B, 0x40, 0x18]); // mov rax, [rax+0x18]
    code.extend_from_slice(&[0x48, 0x8D, 0x48, 0x10]); // lea rcx, [rax+0x10]
    code.extend_from_slice(&[0x48, 0x8B, 0x11]); // mov rdx, [rcx]
    let loop_off = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xCA]); // cmp rdx, rcx
    code.extend_from_slice(&[0x74, 0x07]); // je done
    code.extend_from_slice(&[0xFF, 0xC3]); // inc ebx
    code.extend_from_slice(&[0x48, 0x8B, 0x12]); // mov rdx, [rdx]
    let back = (loop_off as isize - (code.len() as isize + 2)) as i8;
    code.extend_from_slice(&[0xEB, back as u8]);
    code.extend_from_slice(&[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]); // mov eax, ebx; ret
    exe_b.set_text(code, 0);

    let exe_path = root.join("app.exe");
    fs::write(&exe_path, &exe_b.build().bytes).expect("write app.exe");
    let exe_arg = exe_path.display().to_string();
    let vfs_arg = vfs_dir.display().to_string();

    // 1. Default sidecar auto-discovery loads both `sidecar_b.dll` and `sidecar_a.dll`!
    let out = bin_cmd()
        .args([
            "run",
            &exe_arg,
            "--execute",
            "--vfs-root",
            &vfs_arg,
            "--headless",
            "--no-audio",
            "--json",
        ])
        .output()
        .expect("run with sidecars");
    assert!(
        out.status.success(),
        "sidecar run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(42));
    assert_eq!(val["dlls_initialized"].as_u64(), Some(2));
    assert_eq!(
        val["sidecars_loaded"],
        serde_json::json!(["sidecar_b.dll", "sidecar_a.dll"])
    );
    assert_eq!(val["validation_errors"].as_u64(), Some(0));

    // 2. `--no-sidecars` disables sidecar loading so `sidecar_a.dll!ValA` fails strict resolution!
    let disabled = bin_cmd()
        .args([
            "run",
            &exe_arg,
            "--execute",
            "--vfs-root",
            &vfs_arg,
            "--no-sidecars",
            "--headless",
            "--no-audio",
            "--json",
        ])
        .output()
        .expect("run with --no-sidecars");
    assert!(
        !disabled.status.success(),
        "expected --no-sidecars to reject unresolved sidecar import"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn wave7a_live_host_media_runtime_ticks_and_stops_cleanly_without_vvl_errors() {
    let dir = unique_temp_dir("leonida_w7a_media");

    // Guest PE calls `kernelbase.dll!Sleep(35)` so `HostMediaRuntime`'s background audio mixer
    // (5 ms quantum) and Wayland/evdev input pump (8 ms interval) run concurrently with guest
    // execution, then stop & join cleanly before teardown with zero hangs or VVL errors.
    let mut b = SyntheticPeBuilder::new();
    b.add_import("kernelbase.dll", "Sleep");
    let plan = b.plan_layout();
    let iat_sleep = plan.iat_rvas[&("kernelbase.dll".to_string(), "Sleep".to_string())];

    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    code.push(0xB9); // mov ecx, 35
    code.extend_from_slice(&35u32.to_le_bytes());
    emit_call_iat(&mut code, plan.text_rva, iat_sleep);
    code.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret
    b.set_text(code, 0);

    let pe_path = dir.join("media_sleep.exe");
    fs::write(&pe_path, &b.build().bytes).expect("write media_sleep.exe");
    let pe_arg = pe_path.display().to_string();

    let out = bin_cmd()
        .env_remove("WAYLAND_DISPLAY")
        .args([
            "run",
            &pe_arg,
            "--execute",
            "--window",
            "--no-audio",
            "--json",
        ])
        .output()
        .expect("run media runtime guest");
    let _ = fs::remove_dir_all(&dir);

    assert!(
        out.status.success(),
        "media runtime guest failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(0));
    assert!(
        val["media_audio_ticks"].as_u64().unwrap_or(0) >= 2,
        "expected >= 2 background XAudio2 mixer ticks, got {:?}",
        val["media_audio_ticks"]
    );
    assert!(
        val["media_input_ticks"].as_u64().unwrap_or(0) >= 2,
        "expected >= 2 background Wayland/evdev input ticks, got {:?}",
        val["media_input_ticks"]
    );
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
}

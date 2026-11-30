//! Wave 8A live `leonida-vk` CLI & boot bring-up integration tests:
//! - Zero-dep `tracing::Subscriber` (`LEONIDA_VK_LOG` / `RUST_LOG`) writing exclusively to stderr
//!   so `--json` stdout remains 100% pure JSON
//! - Opt-in `LEONIDA_VK_TRACE_API=1` live HLE API call tracing
//! - Live compiled Win64 PE executing `int3` and recovering cleanly via `AddVectoredExceptionHandler`
//!   wired through `vk-os-pal` -> `vk-linux-hle::trap_bridge`
//! - Unhandled guest `SIGTRAP` emitting async-signal-safe stderr diagnostics (module+RVA, regs,
//!   backtrace, and recent lock-free HLE API calls)

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use vk_linux_loader::{BuiltPe, SyntheticPeBuilder};

fn iat_rva(built: &BuiltPe, dll: &str, sym: &str) -> u32 {
    built.iat_rvas[&(dll.to_string(), sym.to_string())]
}

fn bin_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_leonida-vk"));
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

fn emit_call_iat(code: &mut Vec<u8>, text_rva: u32, iat_rva: u32) {
    code.extend_from_slice(&[0xFF, 0x15]);
    let next_rva = text_rva + code.len() as u32 + 4;
    let disp = (iat_rva as i64 - next_rva as i64) as i32;
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_lea_rip(code: &mut Vec<u8>, rex: u8, modrm_reg: u8, text_rva: u32, target_rva: u32) {
    code.push(rex);
    code.push(0x8D);
    code.push((modrm_reg << 3) | 0x05);
    let next_rva = text_rva + code.len() as u32 + 4;
    let disp = (target_rva as i64 - next_rva as i64) as i32;
    code.extend_from_slice(&disp.to_le_bytes());
}

#[test]
fn wave8a_tracing_subscriber_writes_stderr_and_preserves_json_stdout() {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("synthetic_missing.dll", "MissingProbeFn");
    b.add_import("kernelbase.dll", "GetCurrentProcessId");
    b.set_text(vec![0x90; 48], 0);
    let layout = b.build();

    let mut code = Vec::new();
    // sub rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut code, layout.text_rva, iat_rva(&layout, "synthetic_missing.dll", "MissingProbeFn"));
    emit_call_iat(&mut code, layout.text_rva, iat_rva(&layout, "kernelbase.dll", "GetCurrentProcessId"));
    // xor eax, eax; add rsp, 0x28; ret
    code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    b.set_text(code, 0);
    let built = b.build();

    let pe_path = unique_temp_path("leonida_w8a_trace").with_extension("exe");
    fs::write(&pe_path, &built.bytes).expect("write synthetic PE");

    // 1. LEONIDA_VK_LOG=warn + LEONIDA_VK_TRACE_API=1 -> stderr logs WARN + [hle-api #...], stdout pure JSON.
    let out = bin_cmd()
        .env("LEONIDA_VK_LOG", "warn")
        .env("LEONIDA_VK_TRACE_API", "1")
        .args([
            "run",
            &pe_path.display().to_string(),
            "--headless",
            "--no-audio",
            "--execute",
            "--unresolved-imports",
            "log-and-stub",
            "--json",
        ])
        .output()
        .expect("run leonida-vk with tracing");
    assert!(
        out.status.success(),
        "failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("stdout must remain pure JSON");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(0));
    assert_eq!(val["validation_errors"].as_u64(), Some(0));

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("WARN") && stderr.contains("MissingProbeFn"),
        "expected structured WARN log on stderr, got:\n{stderr}"
    );
    assert!(
        stderr.contains("[hle-api #") && stderr.contains("kernelbase!GetCurrentProcessId"),
        "expected LEONIDA_VK_TRACE_API=1 stderr trace line, got:\n{stderr}"
    );

    // 2. LEONIDA_VK_LOG=off suppresses tracing warnings while keeping JSON stdout intact.
    let quiet = bin_cmd()
        .env("LEONIDA_VK_LOG", "off")
        .env_remove("LEONIDA_VK_TRACE_API")
        .args([
            "run",
            &pe_path.display().to_string(),
            "--headless",
            "--no-audio",
            "--execute",
            "--unresolved-imports",
            "log-and-stub",
            "--json",
        ])
        .output()
        .expect("run leonida-vk quiet");
    assert!(quiet.status.success());
    let _: serde_json::Value =
        serde_json::from_slice(&quiet.stdout).expect("stdout must remain pure JSON");
    let quiet_err = String::from_utf8_lossy(&quiet.stderr);
    assert!(
        !quiet_err.contains("WARN"),
        "LEONIDA_VK_LOG=off must suppress WARN logs, got:\n{quiet_err}"
    );

    let _ = fs::remove_file(&pe_path);
}

#[test]
fn wave8a_execute_pe_with_live_veh_recovers_int3_via_trap_bridge() {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("kernelbase.dll", "AddVectoredExceptionHandler");
    b.add_import("kernelbase.dll", "RemoveVectoredExceptionHandler");
    b.set_text(vec![0x90; 128], 0);
    let layout = b.build();

    // Place our `extern "win64"` VEH handler at `text_rva + 0x60`:
    //   rcx = *mut ExceptionPointers
    //   rax = [rcx + 0] (ExceptionRecord*)
    //   cmp dword ptr [rax + 0], 0x80000003 (STATUS_BREAKPOINT)
    //   jne .not_ours
    //   rdx = [rcx + 8] (Context*)
    //   inc qword ptr [rdx + 0xF8]     ; Context.Rip += 1 (skip 0xCC)
    //   mov qword ptr [rdx + 0x78], 42 ; Context.Rax = 42
    //   mov eax, -1                    ; EXCEPTION_CONTINUE_EXECUTION
    //   ret
    // .not_ours:
    //   xor eax, eax                   ; EXCEPTION_CONTINUE_SEARCH
    //   ret
    let veh_off: u32 = 0x60;
    let veh_rva = layout.text_rva + veh_off;

    let mut code = Vec::new();
    // Prologue: push rbx; push rsi; sub rsp, 0x28  (entry rsp%16==8 -> 8-16-40 -> rsp%16==0)
    code.extend_from_slice(&[0x53, 0x56, 0x48, 0x83, 0xEC, 0x28]);
    // AddVectoredExceptionHandler(1, &veh_handler)
    // mov ecx, 1
    code.extend_from_slice(&[0xB9, 0x01, 0x00, 0x00, 0x00]);
    // lea rdx, [rip + disp32 -> veh_rva]
    emit_lea_rip(&mut code, 0x48, 2, layout.text_rva, veh_rva);
    emit_call_iat(&mut code, layout.text_rva, iat_rva(&layout, "kernelbase.dll", "AddVectoredExceptionHandler"));
    // mov rbx, rax (save VEH handle)
    code.extend_from_slice(&[0x48, 0x89, 0xC3]);
    // xor eax, eax; int3 -> VEH sets rax = 42 and advances rip past 0xCC!
    code.extend_from_slice(&[0x31, 0xC0, 0xCC]);
    // mov rsi, rax (preserve recovered 42 across RemoveVectoredExceptionHandler)
    code.extend_from_slice(&[0x48, 0x89, 0xC6]);
    // RemoveVectoredExceptionHandler(rbx)
    code.extend_from_slice(&[0x48, 0x89, 0xD9]);
    emit_call_iat(&mut code, layout.text_rva, iat_rva(&layout, "kernelbase.dll", "RemoveVectoredExceptionHandler"));
    // mov eax, esi; add rsp, 0x28; pop rsi; pop rbx; ret
    code.extend_from_slice(&[0x89, 0xF0, 0x48, 0x83, 0xC4, 0x28, 0x5E, 0x5B, 0xC3]);

    assert!(
        code.len() <= veh_off as usize,
        "entry code exceeded veh_off ({} > {veh_off})",
        code.len()
    );
    code.resize(veh_off as usize, 0x90);

    // Emit VEH handler bytes at `veh_off`:
    code.extend_from_slice(&[
        0x48, 0x8B, 0x01, // mov rax, [rcx]
        0x81, 0x38, 0x03, 0x00, 0x00, 0x80, // cmp dword ptr [rax], 0x80000003
        0x75, 0x1A, // jne +26 (.not_ours)
        0x48, 0x8B, 0x51, 0x08, // mov rdx, [rcx + 8]
        0x48, 0xFF, 0x82, 0xF8, 0x00, 0x00, 0x00, // inc qword ptr [rdx + 0xF8]
        0x48, 0xC7, 0x42, 0x78, 0x2A, 0x00, 0x00, 0x00, // mov qword ptr [rdx + 0x78], 42
        0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // mov eax, -1
        0xC3, // ret
        // .not_ours:
        0x31, 0xC0, // xor eax, eax
        0xC3, // ret
    ]);
    b.set_text(code, 0);
    let built = b.build();

    let pe_path = unique_temp_path("leonida_w8a_veh").with_extension("exe");
    fs::write(&pe_path, &built.bytes).expect("write VEH PE");

    let out = bin_cmd()
        .args([
            "run",
            &pe_path.display().to_string(),
            "--headless",
            "--no-audio",
            "--execute",
            "--json",
        ])
        .output()
        .expect("run VEH PE");
    let _ = fs::remove_file(&pe_path);

    assert!(
        out.status.success(),
        "VEH recovery PE failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("stdout must be valid JSON");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(42));
    assert_eq!(val["validation_errors"].as_u64(), Some(0));
}

#[test]
fn wave8a_execute_pe_unhandled_trap_emits_signal_safe_diagnostics_with_rva_and_hle_ring() {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("kernelbase.dll", "GetCurrentProcessId");
    b.set_text(vec![0x90; 48], 0);
    let layout = b.build();

    let mut code = Vec::new();
    // sub rsp, 0x28; call [GetCurrentProcessId]; int3; add rsp, 0x28; ret
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut code, layout.text_rva, iat_rva(&layout, "kernelbase.dll", "GetCurrentProcessId"));
    code.extend_from_slice(&[0xCC, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    b.set_text(code, 0);
    let built = b.build();

    let pe_path = unique_temp_path("leonida_w8a_unhandled").with_extension("exe");
    fs::write(&pe_path, &built.bytes).expect("write unhandled trap PE");

    let out = bin_cmd()
        .args([
            "run",
            &pe_path.display().to_string(),
            "--headless",
            "--no-audio",
            "--execute",
        ])
        .output()
        .expect("run unhandled trap PE");
    let _ = fs::remove_file(&pe_path);

    assert!(
        !out.status.success(),
        "unhandled SIGTRAP PE must terminate abnormally"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("[leonida-vk] UNHANDLED GUEST TRAP: sig=SIGTRAP"),
        "missing trap header:\n{stderr}"
    );
    assert!(
        stderr.contains("code=0x80000003"),
        "missing STATUS_BREAKPOINT code:\n{stderr}"
    );
    assert!(
        stderr.contains("leonida_w8a_unhandled"),
        "missing faulting PE module name + RVA:\n{stderr}"
    );
    assert!(
        stderr.contains("last_hle_calls") && stderr.contains("kernelbase!GetCurrentProcessId"),
        "missing recent HLE call trace ring dump:\n{stderr}"
    );
}

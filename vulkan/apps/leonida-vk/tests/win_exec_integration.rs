//! End-to-end CLI integration test for Windows/Wine `leonida-vk.exe run <PE> --execute`.

#[cfg(all(windows, target_arch = "x86_64"))]
mod win_cli_exec {
    use std::process::Command;

    use vk_linux_loader::SyntheticPeBuilder;

    fn emit_call_iat(code: &mut Vec<u8>, text_rva: u32, iat_rva: u32) {
        let next_rip_rva = text_rva + code.len() as u32 + 6;
        let disp = (iat_rva as i64 - next_rip_rva as i64) as i32;
        code.extend_from_slice(&[0xFF, 0x15]);
        code.extend_from_slice(&disp.to_le_bytes());
    }

    #[test]
    fn leonida_vk_run_execute_runs_hybrid_win32_and_xbox_guest_pe() {
        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetCurrentThreadId");
        b.add_import("xgameruntime.dll", "XSystemGetDeviceType");
        b.add_import("xmem.dll", "XMemAlloc");
        b.add_import("xmem.dll", "XMemFree");
        let plan = b.plan_layout();

        let iat_tid = plan.iat_rvas[&("kernel32.dll".into(), "GetCurrentThreadId".into())];
        let iat_dev = plan.iat_rvas[&("xgameruntime.dll".into(), "XSystemGetDeviceType".into())];
        let iat_alloc = plan.iat_rvas[&("xmem.dll".into(), "XMemAlloc".into())];
        let iat_free = plan.iat_rvas[&("xmem.dll".into(), "XMemFree".into())];

        let mut code = Vec::new();
        code.extend_from_slice(&[0x53, 0x56, 0x57]); // push rbx; push rsi; push rdi
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30 (16-byte aligned)
        code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi

        // Native kernel32!GetCurrentThreadId() -> ebx
        emit_call_iat(&mut code, plan.text_rva, iat_tid);
        code.extend_from_slice(&[0x89, 0xC3]);

        // Xbox xgameruntime!XSystemGetDeviceType() -> esi (XboxSeriesX == 7)
        emit_call_iat(&mut code, plan.text_rva, iat_dev);
        code.extend_from_slice(&[0x89, 0xC6]);

        // Xbox xmem!XMemAlloc(64, 0) -> write 42, read back to edi, XMemFree
        code.extend_from_slice(&[0xB9, 0x40, 0x00, 0x00, 0x00]);
        code.extend_from_slice(&[0x31, 0xD2]);
        emit_call_iat(&mut code, plan.text_rva, iat_alloc);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        code.extend_from_slice(&[0x74, 0x16]);
        code.extend_from_slice(&[0xC7, 0x00, 0x2A, 0x00, 0x00, 0x00]);
        code.extend_from_slice(&[0x8B, 0x38]);
        code.extend_from_slice(&[0x48, 0x89, 0xC1]);
        code.extend_from_slice(&[0x31, 0xD2]);
        emit_call_iat(&mut code, plan.text_rva, iat_free);
        code.extend_from_slice(&[0x90, 0x90, 0x90]);

        // Return `(ebx != 0 ? 10_000 : 0) + esi * 100 + edi` -> 10_742
        code.extend_from_slice(&[0x6B, 0xC6, 0x64]);
        code.extend_from_slice(&[0x01, 0xF8]);
        code.extend_from_slice(&[0x85, 0xDB]);
        code.extend_from_slice(&[0x74, 0x05]);
        code.extend_from_slice(&[0x05, 0x10, 0x27, 0x00, 0x00]);

        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x30]);
        code.extend_from_slice(&[0x5F, 0x5E, 0x5B, 0xC3]);

        b.set_text(code, 0);
        let built = b.build();

        let dir = std::env::temp_dir().join(format!(
            "leonida-vk-win-exec-cli-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let pe_path = dir.join("hybrid_cli_guest.exe");
        std::fs::write(&pe_path, &built.bytes).expect("write synthetic PE");

        let exe = env!("CARGO_BIN_EXE_leonida-vk");
        let output = Command::new(exe)
            .arg("run")
            .arg(&pe_path)
            .arg("--execute")
            .arg("--headless")
            .arg("--no-audio")
            .arg("--json")
            .env("LEONIDA_VK_MAX_FRAMES", "4096")
            .output()
            .expect("spawn leonida-vk.exe");

        let _ = std::fs::remove_dir_all(&dir);

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "leonida-vk.exe run --execute failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
        let json: serde_json::Value =
            serde_json::from_str(&stdout).expect("valid RunReport JSON");
        assert_eq!(json["status"], "executed");
        assert_eq!(json["executed"], true);
        assert_eq!(json["vulkan_runtime_active"], true);
        let expected = 10_000 + (vk_linux_hle::ConsoleDeviceType::XboxSeriesX as i64) * 100 + 42;
        assert_eq!(json["entry_exit_code"], expected);
    }
}

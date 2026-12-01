//! Synthetic clean-room x64 PE32+ end-to-end execution tests for `vk-win-loader`.
//!
//! Runs portable PE preparation & hybrid routing checks on all hosts, and live prepared-copy
//! `LoadLibraryExW` + `WindowsHybridResolver` + static TLS index-0 redirect + `WinVehGuard`
//! guest PE execution tests under Windows and Wine 11.22!

use vk_linux_loader::SyntheticPeBuilder;
use vk_win_loader::{
    HybridResolution, ImportProvenance, WindowsHybridResolver, prepare_pe,
};

#[test]
fn portable_prepare_and_hybrid_routing_sanity() {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("kernel32.dll", "GetCurrentThreadId");
    b.add_import("xmem.dll", "XMemAlloc");
    b.add_import("xgameruntime.dll", "XSystemGetDeviceType");
    b.add_import("xapu.dll", "XApuConnect");
    b.add_import("ws2_32.dll", "socket");
    let built = b.build();

    let prepared = prepare_pe(&built.bytes).expect("prepare_pe");
    assert_eq!(prepared.total_import_slots(), 5);

    let resolver = WindowsHybridResolver::new();
    assert!(matches!(
        resolver.resolve_named("xmem.dll", "XMemAlloc"),
        HybridResolution::Found {
            provenance: ImportProvenance::XboxShim,
            ..
        }
    ));
    assert!(matches!(
        resolver.resolve_named("xgameruntime.dll", "XSystemGetDeviceType"),
        HybridResolution::Found {
            provenance: ImportProvenance::XboxShim,
            ..
        }
    ));
    assert!(matches!(
        resolver.resolve_named("xapu.dll", "XApuConnect"),
        HybridResolution::Found {
            provenance: ImportProvenance::XboxShim,
            ..
        }
    ));
    assert!(matches!(
        resolver.resolve_named("ws2_32.dll", "socket"),
        HybridResolution::Found {
            provenance: ImportProvenance::OfflineNet,
            ..
        }
    ));
}

#[cfg(windows)]
mod win_live_tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use vk_linux_hle::HleHostState;
    use vk_linux_loader::SyntheticPeBuilder;
    use vk_memory::{AddressSpace, AddressSpaceConfig};
    use vk_os_pal::{HostPageProtectOps, WinVehGuard, watch::windows::veh_handled_fault_count};
    use vk_win_loader::{WinPeImageSet, WindowsHybridResolver};

    static CACHE_SEQ: AtomicU64 = AtomicU64::new(1);

    fn unique_cache_dir(tag: &str) -> PathBuf {
        let seq = CACHE_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "leonida-vk-win-loader-test-{}-{}-{seq}",
            tag,
            std::process::id()
        ))
    }

    /// Emits `call qword ptr [rip + disp32]` targeting `iat_rva` from `text_rva + code.len()`.
    fn emit_call_iat(code: &mut Vec<u8>, text_rva: u32, iat_rva: u32) {
        let next_rip_rva = text_rva + code.len() as u32 + 6;
        let disp = (iat_rva as i64 - next_rip_rva as i64) as i32;
        code.extend_from_slice(&[0xFF, 0x15]);
        code.extend_from_slice(&disp.to_le_bytes());
    }

    /// Emits `lea reg, [rip + disp32]` targeting `target_rva` from `text_rva + code.len()`.
    fn emit_lea_rip(code: &mut Vec<u8>, rex: u8, modrm: u8, text_rva: u32, target_rva: u32) {
        let next_rip_rva = text_rva + code.len() as u32 + 7;
        let disp = (target_rva as i64 - next_rip_rva as i64) as i32;
        code.extend_from_slice(&[rex, 0x8D, modrm]);
        code.extend_from_slice(&disp.to_le_bytes());
    }

    #[test]
    fn guest_pe_executes_native_win32_and_xbox_shims_end_to_end() {
        let host = HleHostState::new();
        let _hle_guard = host.activate();
        let _proc_guard = host.activate_process_wide();

        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetCurrentThreadId");
        b.add_import("xgameruntime.dll", "XSystemGetDeviceType");
        b.add_import("xmem.dll", "XMemAlloc");
        b.add_import("xmem.dll", "XMemFree");
        b.add_import("xapu.dll", "XApuConnect");
        b.add_import("xapu.dll", "XApuDisconnect");
        // 24-byte `XApuConnectInput`: processing=1 (Opus), streams=1, commands_per_stream=1,
        // memory_bytes=4096, frames_per_output=0, options=0.
        let mut xapu_in = Vec::with_capacity(24);
        for word in [1u32, 1, 1, 4096, 0, 0] {
            xapu_in.extend_from_slice(&word.to_le_bytes());
        }
        b.add_rodata("xapu_in", 8, &xapu_in);
        b.add_data("xapu_out", 8, &[0u8; 16]);
        b.add_data("xapu_handle", 8, &[0u8; 8]);
        let plan = b.plan_layout();

        let iat_tid = plan.iat_rvas[&("kernel32.dll".into(), "GetCurrentThreadId".into())];
        let iat_dev = plan.iat_rvas[&("xgameruntime.dll".into(), "XSystemGetDeviceType".into())];
        let iat_alloc = plan.iat_rvas[&("xmem.dll".into(), "XMemAlloc".into())];
        let iat_free = plan.iat_rvas[&("xmem.dll".into(), "XMemFree".into())];
        let iat_apu_conn = plan.iat_rvas[&("xapu.dll".into(), "XApuConnect".into())];
        let iat_apu_disc = plan.iat_rvas[&("xapu.dll".into(), "XApuDisconnect".into())];
        let rva_xapu_in = plan.rodata_rvas["xapu_in"];
        let rva_xapu_out = plan.data_rvas["xapu_out"];
        let rva_xapu_handle = plan.data_rvas["xapu_handle"];

        // Win64 prologue: 3 pushes (24 B) + return addr (8 B) = 32 B; `sub rsp, 0x30` -> 16-byte aligned!
        let mut code = Vec::new();
        code.extend_from_slice(&[0x53, 0x56, 0x57]); // push rbx; push rsi; push rdi
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
        code.extend_from_slice(&[0x31, 0xFF]); // xor edi, edi

        // 1. Native `kernel32!GetCurrentThreadId()` -> save in ebx (must be non-zero).
        emit_call_iat(&mut code, plan.text_rva, iat_tid);
        code.extend_from_slice(&[0x89, 0xC3]); // mov ebx, eax

        // 2. Xbox `xgameruntime!XSystemGetDeviceType()` -> save in esi (XboxSeriesX == 6).
        emit_call_iat(&mut code, plan.text_rva, iat_dev);
        code.extend_from_slice(&[0x89, 0xC6]); // mov esi, eax

        // 3. Xbox `xmem!XMemAlloc(64, 0)` -> write 42 to [rax], read back into edi, then XMemFree.
        code.extend_from_slice(&[0xB9, 0x40, 0x00, 0x00, 0x00]); // mov ecx, 64
        code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        emit_call_iat(&mut code, plan.text_rva, iat_alloc);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
        code.extend_from_slice(&[0x74, 0x16]); // jz skip_free (22 bytes)
        code.extend_from_slice(&[0xC7, 0x00, 0x2A, 0x00, 0x00, 0x00]); // mov dword ptr [rax], 42 (6)
        code.extend_from_slice(&[0x8B, 0x38]); // mov edi, dword ptr [rax] (2)
        code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax (3)
        code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (2)
        emit_call_iat(&mut code, plan.text_rva, iat_free); // (6)
        code.extend_from_slice(&[0x90, 0x90, 0x90]); // pad to 22

        // 4. Xbox `xapu!XApuConnect(&xapu_in, &xapu_out, &xapu_handle)` -> if S_OK, disconnect + add 1000.
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, rva_xapu_in); // lea rcx, [rip + xapu_in]
        emit_lea_rip(&mut code, 0x48, 0x15, plan.text_rva, rva_xapu_out); // lea rdx, [rip + xapu_out]
        emit_lea_rip(&mut code, 0x4C, 0x05, plan.text_rva, rva_xapu_handle); // lea r8, [rip + xapu_handle]
        emit_call_iat(&mut code, plan.text_rva, iat_apu_conn);
        code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
        // Jump over disconnect block if eax != 0 (patch rel8 below).
        let jnz_off = code.len();
        code.extend_from_slice(&[0x75, 0x00]); // jnz skip_apu
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, rva_xapu_handle); // lea rcx, [rip + xapu_handle]
        code.extend_from_slice(&[0x48, 0x8B, 0x09]); // mov rcx, [rcx]
        code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
        emit_call_iat(&mut code, plan.text_rva, iat_apu_disc);
        code.extend_from_slice(&[0x81, 0xC7, 0xE8, 0x03, 0x00, 0x00]); // add edi, 1000
        let skip_apu_delta = (code.len() - (jnz_off + 2)) as u8;
        code[jnz_off + 1] = skip_apu_delta;

        // 5. Return `(ebx != 0 ? 10_000 : 0) + esi * 100 + edi` -> expect `10_000 + 600 + 1042 = 11_642`.
        code.extend_from_slice(&[0x6B, 0xC6, 0x64]); // imul eax, esi, 100
        code.extend_from_slice(&[0x01, 0xF8]); // add eax, edi
        code.extend_from_slice(&[0x85, 0xDB]); // test ebx, ebx
        code.extend_from_slice(&[0x74, 0x05]); // jz +5
        code.extend_from_slice(&[0x05, 0x10, 0x27, 0x00, 0x00]); // add eax, 10000

        // Epilogue
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x30]); // add rsp, 0x30
        code.extend_from_slice(&[0x5F, 0x5E, 0x5B, 0xC3]); // pop rdi; pop rsi; pop rbx; ret

        b.set_text(code, 0);
        let built = b.build();

        let cache_dir = unique_cache_dir("hybrid");
        let resolver = WindowsHybridResolver::new();
        let image_set = WinPeImageSet::load_executable(
            "hybrid_guest.exe",
            &built.bytes,
            &[],
            &cache_dir,
            &resolver,
            None,
            false,
        )
        .expect("load_executable should succeed");

        let report = image_set.bind_report();
        assert_eq!(report.native_host, 1, "kernel32!GetCurrentThreadId must pass through natively");
        assert_eq!(report.xbox_shims, 5, "all 5 Xbox exports must bind to portable Rust shims");
        assert_eq!(report.stubbed, 0);

        // SAFETY: Clean-room synthetic Win64 machine code constructed above.
        let exit_code = unsafe { image_set.call_main_entry_point() }.expect("call_main_entry_point");
        let expected = 10_000 + (vk_linux_hle::ConsoleDeviceType::XboxSeriesX as i32) * 100 + 1042;
        assert_eq!(exit_code, expected);

        drop(image_set);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn guest_exe_static_tls_index0_redirect_and_callback_work_live() {
        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetCurrentThreadId");
        let plan = b.plan_layout();

        // Layout in `.text`:
        // - Offset 0x00: Entry point:
        //     mov rax, gs:[0x58]    ; 9 bytes (redirected to `&tls_array[assigned_index]`)
        //     mov rax, [rax]        ; 3 bytes (loads TLS block pointer for our EXE!)
        //     mov eax, [rax]        ; 2 bytes (loads u32 at offset 0 of TLS template)
        //     ret                   ; 1 byte
        // - Offset 0x20: TLS callback (DLL_PROCESS_ATTACH):
        //     mov rax, gs:[0x58]    ; 9 bytes (also redirected!)
        //     mov rax, [rax]        ; 3 bytes
        //     add dword ptr [rax], 7; 3 bytes (mutates TLS slot 0 from 0x1000 -> 0x1007!)
        //     ret                   ; 1 byte
        let mut code = vec![0x90u8; 0x40];
        let entry: [u8; 15] = [
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
            0x48, 0x8B, 0x00, // mov rax, [rax]
            0x8B, 0x00, // mov eax, [rax]
            0xC3, // ret
        ];
        code[0..entry.len()].copy_from_slice(&entry);

        let cb: [u8; 16] = [
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
            0x48, 0x8B, 0x00, // mov rax, [rax]
            0x83, 0x00, 0x07, // add dword ptr [rax], 7
            0xC3, // ret
        ];
        code[0x20..0x20 + cb.len()].copy_from_slice(&cb);

        let initial_tls_val: u32 = 0x1000;
        let mut tls_tpl = vec![0u8; 16];
        tls_tpl[0..4].copy_from_slice(&initial_tls_val.to_le_bytes());

        b.set_text(code, 0);
        b.set_tls(&tls_tpl, &[plan.text_rva + 0x20]);
        let built = b.build();

        let cache_dir = unique_cache_dir("tls");
        let resolver = WindowsHybridResolver::new();
        let image_set = WinPeImageSet::load_executable(
            "tls_guest.exe",
            &built.bytes,
            &[],
            &cache_dir,
            &resolver,
            None,
            false,
        )
        .expect("load_executable with static TLS should succeed");

        let main_mod = image_set.main_module();
        assert_ne!(
            main_mod.tls_assigned_index(),
            0,
            "host test binary owns TLS slot 0 so prepared guest EXE gets a non-zero slot"
        );
        assert_eq!(
            main_mod.tls_redirected_sites(),
            2,
            "both entry and TLS callback `mov rax, gs:[0x58]` sites must be redirected"
        );

        // SAFETY: Clean-room synthetic Win64 machine code constructed above.
        let invoked = unsafe { image_set.call_main_tls_callbacks() }.expect("call_main_tls_callbacks");
        assert_eq!(invoked, 1);

        // SAFETY: Clean-room synthetic Win64 machine code constructed above.
        let result = unsafe { image_set.call_main_entry_point() }.expect("call_main_entry_point");
        assert_eq!(result, 0x1007, "TLS template 0x1000 + callback (+7) must be read via redirected slot 0");

        drop(image_set);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn guest_pe_offline_network_guard_blocks_ws2_32_and_winhttp() {
        let host = HleHostState::new();
        let _hle_guard = host.activate();

        let mut b = SyntheticPeBuilder::new();
        b.add_import("ws2_32.dll", "socket");
        b.add_import("winhttp.dll", "WinHttpOpen");
        let plan = b.plan_layout();
        let iat_socket = plan.iat_rvas[&("ws2_32.dll".into(), "socket".into())];
        let iat_winhttp = plan.iat_rvas[&("winhttp.dll".into(), "WinHttpOpen".into())];

        let mut code = Vec::new();
        code.extend_from_slice(&[0x53]); // push rbx
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30

        // Call `ws2_32!socket(2, 1, 6)` -> expect `INVALID_SOCKET` (`!0u64`).
        code.extend_from_slice(&[0xB9, 0x02, 0x00, 0x00, 0x00]); // mov ecx, 2
        code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
        code.extend_from_slice(&[0x41, 0xB8, 0x06, 0x00, 0x00, 0x00]); // mov r8d, 6
        emit_call_iat(&mut code, plan.text_rva, iat_socket);
        code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF]); // cmp rax, -1
        code.extend_from_slice(&[0x75, 0x03]); // jne +3
        code.extend_from_slice(&[0x83, 0xC3, 0x01]); // add ebx, 1

        // Call `winhttp!WinHttpOpen(0, 0, 0, 0, 0)` -> expect NULL (`0`).
        code.extend_from_slice(&[0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
        code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
        emit_call_iat(&mut code, plan.text_rva, iat_winhttp);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
        code.extend_from_slice(&[0x75, 0x03]); // jnz +3
        code.extend_from_slice(&[0x83, 0xC3, 0x02]); // add ebx, 2

        code.extend_from_slice(&[0x89, 0xD8]); // mov eax, ebx (expect 3)
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x30, 0x5B, 0xC3]);

        b.set_text(code, 0);
        let built = b.build();

        let cache_dir = unique_cache_dir("offline_net");
        let resolver = WindowsHybridResolver::new();
        let image_set = WinPeImageSet::load_executable(
            "offline_net_guest.exe",
            &built.bytes,
            &[],
            &cache_dir,
            &resolver,
            None,
            false,
        )
        .expect("load_executable");

        assert_eq!(image_set.bind_report().offline_net, 2);
        assert_eq!(image_set.bind_report().native_host, 0);

        // SAFETY: Clean-room synthetic Win64 machine code constructed above.
        let rc = unsafe { image_set.call_main_entry_point() }.expect("call_main_entry_point");
        assert_eq!(rc, 3, "both ws2_32!socket and winhttp!WinHttpOpen must fail offline");

        drop(image_set);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn guest_pe_xmem_veh_write_fault_resumes_transparently() {
        let host = HleHostState::new();
        let _hle_guard = host.activate();
        let _proc_guard = host.activate_process_wide();

        let space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 64,
                    ..AddressSpaceConfig::default()
                },
                Arc::new(HostPageProtectOps::new()),
            )
            .expect("AddressSpace::try_new"),
        );
        space.set_initial_guard_enabled(true);
        host.attach_address_space(Arc::clone(&space));
        let _veh_guard =
            WinVehGuard::install_for_address_space(Arc::clone(&space)).expect("install WinVehGuard");

        // Reserve and map one 64 KiB physical page through Xbox XMem (initially armed RO!).
        // SAFETY: Calling portable XMem shims with valid stack arguments under active HLE host.
        let va = unsafe {
            vk_linux_hle::xmem::XMemVirtualAllocXbox(
                std::ptr::null_mut(),
                64 * 1024,
                vk_linux_hle::MEM_RESERVE | vk_linux_hle::MEM_GRAPHICS,
                0,
                vk_linux_hle::PAGE_READWRITE,
            )
        } as u64;
        assert_ne!(va, 0, "XMemVirtualAllocXbox must succeed");
        let mut page_count: usize = 1;
        let mut page_id: u64 = 0;
        // SAFETY: Valid stack out-pointers.
        let alloc_ok = unsafe {
            vk_linux_hle::xmem::XMemAllocatePhysicalPagesXbox(
                0,
                &mut page_count,
                &mut page_id,
            )
        };
        assert_ne!(alloc_ok, 0);
        // SAFETY: Valid reserved VA and allocated physical page ID.
        let map_ptr = unsafe {
            vk_linux_hle::xmem::XMemMapPhysicalPagesXbox(
                va as *mut std::ffi::c_void,
                1,
                &page_id,
            )
        };
        assert!(!map_ptr.is_null(), "XMemMapPhysicalPagesXbox must succeed");

        let faults_before = veh_handled_fault_count();

        // Build a synthetic guest PE whose entry point writes `0xCAFE_BABE` directly to `va`,
        // triggering a live `EXCEPTION_ACCESS_VIOLATION` write fault intercepted by `WinVehGuard`!
        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetCurrentThreadId");
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0xB8]); // mov rax, imm64 (va)
        code.extend_from_slice(&va.to_le_bytes());
        code.extend_from_slice(&[0xC7, 0x00, 0xBE, 0xBA, 0xFE, 0xCA]); // mov dword ptr [rax], 0xCAFEBABE
        code.extend_from_slice(&[0x8B, 0x00]); // mov eax, dword ptr [rax]
        code.push(0xC3); // ret
        b.set_text(code, 0);
        let built = b.build();

        let cache_dir = unique_cache_dir("veh_xmem");
        let resolver = WindowsHybridResolver::new();
        let image_set = WinPeImageSet::load_executable(
            "veh_xmem_guest.exe",
            &built.bytes,
            &[],
            &cache_dir,
            &resolver,
            None,
            false,
        )
        .expect("load_executable");

        // SAFETY: Clean-room synthetic Win64 machine code writing to our guarded XMem VA.
        let read_back = unsafe { image_set.call_main_entry_point() }.expect("call_main_entry_point");
        assert_eq!(read_back as u32, 0xCAFE_BABE);
        assert!(
            veh_handled_fault_count() > faults_before,
            "WinVehGuard must intercept and transparently resolve the cold-armed XMem write fault"
        );
        assert_eq!(space.read_mapped_word(va, 4), Some(0xCAFE_BABE));

        drop(image_set);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn guest_pe_loader_refcount_dynamic_getprocaddress_and_vmem_commit_work_live() {
        let host = HleHostState::new();
        let _hle_guard = host.activate();
        let _proc_guard = host.activate_process_wide();

        let to_utf16 = |s: &str| -> Vec<u8> {
            s.encode_utf16()
                .chain(std::iter::once(0))
                .flat_map(u16::to_le_bytes)
                .collect()
        };

        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetModuleHandleExW");
        b.add_import("kernel32.dll", "GetModuleHandleW");
        b.add_import("kernel32.dll", "GetProcAddress");
        b.add_import("kernel32.dll", "LoadLibraryW");
        b.add_import("kernel32.dll", "FreeLibrary");
        b.add_import("kernel32.dll", "VirtualAlloc");
        b.add_import("kernel32.dll", "VirtualFree");
        b.add_rodata("k32_w", 2, &to_utf16("kernel32.dll"));
        b.add_rodata("ws2_w", 2, &to_utf16("ws2_32.dll"));
        b.add_rodata("loadlib_a", 1, b"LoadLibraryW\0");
        b.add_rodata("socket_a", 1, b"socket\0");
        b.add_data("hmod_out", 8, &[0u8; 8]);
        let plan = b.plan_layout();

        let iat_gmhex = plan.iat_rvas[&("kernel32.dll".into(), "GetModuleHandleExW".into())];
        let iat_gmhw = plan.iat_rvas[&("kernel32.dll".into(), "GetModuleHandleW".into())];
        let iat_gpa = plan.iat_rvas[&("kernel32.dll".into(), "GetProcAddress".into())];
        let iat_llw = plan.iat_rvas[&("kernel32.dll".into(), "LoadLibraryW".into())];
        let iat_fl = plan.iat_rvas[&("kernel32.dll".into(), "FreeLibrary".into())];
        let iat_va = plan.iat_rvas[&("kernel32.dll".into(), "VirtualAlloc".into())];
        let iat_vf = plan.iat_rvas[&("kernel32.dll".into(), "VirtualFree".into())];

        let mut code = Vec::new();
        code.extend_from_slice(&[0x53, 0x56, 0x57]); // push rbx; push rsi; push rdi
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30 (16-byte aligned)
        code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx (bitmask of passed subchecks)

        // 1. `GetModuleHandleExW(0, NULL, &hmod_out)` + `FreeLibrary(hmod_out)`:
        //    must bump OS refcount so FreeLibrary does NOT unmap the running EXE!
        code.extend_from_slice(&[0x31, 0xC9, 0x31, 0xD2]); // xor ecx, ecx; xor edx, edx
        emit_lea_rip(&mut code, 0x4C, 0x05, plan.text_rva, plan.data_rvas["hmod_out"]); // lea r8, [hmod_out]
        emit_call_iat(&mut code, plan.text_rva, iat_gmhex);
        code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
        let j1 = code.len();
        code.extend_from_slice(&[0x74, 0x00]); // jz skip1
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.data_rvas["hmod_out"]);
        code.extend_from_slice(&[0x48, 0x8B, 0x09]); // mov rcx, [rcx]
        emit_call_iat(&mut code, plan.text_rva, iat_fl);
        code.extend_from_slice(&[0x85, 0xC0, 0x74, 0x03, 0x83, 0xCB, 0x01]); // test eax; jz +3; or ebx, 1
        code[j1 + 1] = (code.len() - (j1 + 2)) as u8;

        // 2. `LoadLibraryW(L"ws2_32.dll")` -> `FreeLibrary(h)` returns TRUE (1) for synthetic HMODULE.
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.rodata_rvas["ws2_w"]);
        emit_call_iat(&mut code, plan.text_rva, iat_llw);
        code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax
        emit_call_iat(&mut code, plan.text_rva, iat_fl);
        code.extend_from_slice(&[0x85, 0xC0, 0x74, 0x03, 0x83, 0xCB, 0x02]); // or ebx, 2

        // 3. Dynamic bypass check: `GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LoadLibraryW")`
        //    -> call dynamic `LoadLibraryW(L"ws2_32.dll")` -> `GetProcAddress(h, "socket")`
        //    -> call `socket(2, 1, 6)` -> must still return `INVALID_SOCKET` (`-1`)!
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.rodata_rvas["k32_w"]);
        emit_call_iat(&mut code, plan.text_rva, iat_gmhw);
        code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax (k32)
        emit_lea_rip(&mut code, 0x48, 0x15, plan.text_rva, plan.rodata_rvas["loadlib_a"]);
        emit_call_iat(&mut code, plan.text_rva, iat_gpa);
        code.extend_from_slice(&[0x48, 0x89, 0xC6]); // mov rsi, rax (hooked LoadLibraryW)
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.rodata_rvas["ws2_w"]);
        code.extend_from_slice(&[0xFF, 0xD6]); // call rsi
        code.extend_from_slice(&[0x48, 0x89, 0xC1]); // mov rcx, rax (synthetic ws2_32)
        emit_lea_rip(&mut code, 0x48, 0x15, plan.text_rva, plan.rodata_rvas["socket_a"]);
        emit_call_iat(&mut code, plan.text_rva, iat_gpa);
        code.extend_from_slice(&[0x48, 0x89, 0xC6]); // mov rsi, rax (offline socket stub)
        code.extend_from_slice(&[0xB9, 0x02, 0x00, 0x00, 0x00]); // mov ecx, 2
        code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1
        code.extend_from_slice(&[0x41, 0xB8, 0x06, 0x00, 0x00, 0x00]); // mov r8d, 6
        code.extend_from_slice(&[0xFF, 0xD6]); // call rsi
        code.extend_from_slice(&[0x48, 0x83, 0xF8, 0xFF, 0x75, 0x03, 0x83, 0xCB, 0x04]); // cmp rax,-1; or ebx,4

        // 4. Console `VirtualAlloc(NULL, 65536, MEM_RESERVE | MEM_GRAPHICS, PAGE_READWRITE)` ->
        //    `VirtualAlloc(va, 65536, MEM_COMMIT, PAGE_READWRITE)` -> write/read -> `VirtualFree`.
        code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
        code.extend_from_slice(&[0xBA, 0x00, 0x00, 0x01, 0x00]); // mov edx, 0x10000
        let reserve_gfx = vk_linux_hle::MEM_RESERVE | vk_linux_hle::MEM_GRAPHICS;
        code.extend_from_slice(&[0x41, 0xB8]);
        code.extend_from_slice(&reserve_gfx.to_le_bytes()); // mov r8d, MEM_RESERVE|MEM_GRAPHICS
        code.extend_from_slice(&[0x41, 0xB9, 0x04, 0x00, 0x00, 0x00]); // mov r9d, PAGE_READWRITE
        emit_call_iat(&mut code, plan.text_rva, iat_va);
        code.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
        code.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
        let j4 = code.len();
        code.extend_from_slice(&[0x74, 0x00]); // jz skip4
        code.extend_from_slice(&[0x48, 0x89, 0xF9]); // mov rcx, rdi
        code.extend_from_slice(&[0xBA, 0x00, 0x00, 0x01, 0x00]); // mov edx, 0x10000
        code.extend_from_slice(&[0x41, 0xB8, 0x00, 0x10, 0x00, 0x00]); // mov r8d, MEM_COMMIT
        code.extend_from_slice(&[0x41, 0xB9, 0x04, 0x00, 0x00, 0x00]); // mov r9d, PAGE_READWRITE
        emit_call_iat(&mut code, plan.text_rva, iat_va);
        code.extend_from_slice(&[0x48, 0x85, 0xC0]);
        let j4b = code.len();
        code.extend_from_slice(&[0x74, 0x00]);
        code.extend_from_slice(&[0xC7, 0x00, 0x34, 0x12, 0xAA, 0x55]); // mov dword [rax], 0x55AA1234
        code.extend_from_slice(&[0x81, 0x38, 0x34, 0x12, 0xAA, 0x55]); // cmp dword [rax], 0x55AA1234
        code.extend_from_slice(&[0x75, 0x03, 0x83, 0xCB, 0x08]); // jne +3; or ebx, 8
        code[j4b + 1] = (code.len() - (j4b + 2)) as u8;
        code.extend_from_slice(&[0x48, 0x89, 0xF9, 0x31, 0xD2]); // mov rcx, rdi; xor edx, edx
        code.extend_from_slice(&[0x41, 0xB8, 0x00, 0x80, 0x00, 0x00]); // mov r8d, MEM_RELEASE
        emit_call_iat(&mut code, plan.text_rva, iat_vf);
        code[j4 + 1] = (code.len() - (j4 + 2)) as u8;

        code.extend_from_slice(&[0x89, 0xD8]); // mov eax, ebx (expect 0x0F = 15)
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x30, 0x5F, 0x5E, 0x5B, 0xC3]);

        b.set_text(code, 0);
        let built = b.build();

        let cache_dir = unique_cache_dir("refcount_dyn");
        let resolver = WindowsHybridResolver::new();
        let image_set = WinPeImageSet::load_executable(
            "refcount_dyn_guest.exe",
            &built.bytes,
            &[],
            &cache_dir,
            &resolver,
            None,
            false,
        )
        .expect("load_executable");

        // SAFETY: Clean-room synthetic Win64 machine code constructed above.
        let rc = unsafe { image_set.call_main_entry_point() }.expect("call_main_entry_point");
        assert_eq!(
            rc, 0x0F,
            "all 4 checks (refcount+FreeLibrary, synthetic FreeLibrary, dynamic GetProcAddress offline guard, reserve+commit MEM_GRAPHICS) must pass"
        );

        drop(image_set);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn guest_pe_vfs_traversal_is_rejected_with_access_denied() {
        let to_utf16 = |s: &str| -> Vec<u8> {
            s.encode_utf16()
                .chain(std::iter::once(0))
                .flat_map(u16::to_le_bytes)
                .collect()
        };

        let vfs_dir = unique_cache_dir("vfs_jail");
        let _ = std::fs::remove_dir_all(&vfs_dir);
        std::fs::create_dir_all(&vfs_dir).unwrap();
        std::fs::write(vfs_dir.join("hello.txt"), b"ok").unwrap();

        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetFileAttributesW");
        b.add_import("kernel32.dll", "GetLastError");
        b.add_rodata("trav_w", 2, &to_utf16(r"G:\..\secret.txt"));
        b.add_rodata("rel_trav_w", 2, &to_utf16(r"..\..\Windows\System32\kernel32.dll"));
        b.add_rodata("good_w", 2, &to_utf16("G:hello.txt"));
        let plan = b.plan_layout();

        let iat_gfa = plan.iat_rvas[&("kernel32.dll".into(), "GetFileAttributesW".into())];
        let iat_gle = plan.iat_rvas[&("kernel32.dll".into(), "GetLastError".into())];

        let mut code = Vec::new();
        code.extend_from_slice(&[0x53]); // push rbx
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 0x20 (16-byte aligned)
        code.extend_from_slice(&[0x31, 0xDB]); // xor ebx, ebx

        // 1. `GetFileAttributesW(L"G:\\..\\secret.txt")` -> must return INVALID_FILE_ATTRIBUTES
        //    (`0xFFFF_FFFF`) AND `GetLastError() == ERROR_ACCESS_DENIED (5)`.
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.rodata_rvas["trav_w"]);
        emit_call_iat(&mut code, plan.text_rva, iat_gfa);
        code.extend_from_slice(&[0x83, 0xF8, 0xFF]); // cmp eax, -1
        let j1 = code.len();
        code.extend_from_slice(&[0x75, 0x00]);
        emit_call_iat(&mut code, plan.text_rva, iat_gle);
        code.extend_from_slice(&[0x83, 0xF8, 0x05, 0x75, 0x03, 0x83, 0xCB, 0x01]); // cmp eax,5; or ebx,1
        code[j1 + 1] = (code.len() - (j1 + 2)) as u8;

        // 2. Relative traversal `..\..\Windows\System32\kernel32.dll` -> also rejected (bit 2).
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.rodata_rvas["rel_trav_w"]);
        emit_call_iat(&mut code, plan.text_rva, iat_gfa);
        code.extend_from_slice(&[0x83, 0xF8, 0xFF]);
        let j2 = code.len();
        code.extend_from_slice(&[0x75, 0x00]);
        emit_call_iat(&mut code, plan.text_rva, iat_gle);
        code.extend_from_slice(&[0x83, 0xF8, 0x05, 0x75, 0x03, 0x83, 0xCB, 0x02]);
        code[j2 + 1] = (code.len() - (j2 + 2)) as u8;

        // 3. Drive-relative valid VFS path `G:hello.txt` -> succeeds (`!= -1`, bit 4).
        emit_lea_rip(&mut code, 0x48, 0x0D, plan.text_rva, plan.rodata_rvas["good_w"]);
        emit_call_iat(&mut code, plan.text_rva, iat_gfa);
        code.extend_from_slice(&[0x83, 0xF8, 0xFF, 0x74, 0x03, 0x83, 0xCB, 0x04]);

        code.extend_from_slice(&[0x89, 0xD8]); // mov eax, ebx (expect 7)
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);

        b.set_text(code, 0);
        let built = b.build();

        let cache_dir = unique_cache_dir("vfs_trav_cache");
        let resolver = WindowsHybridResolver::new().with_vfs_hooks(true);
        let image_set = WinPeImageSet::load_executable(
            "vfs_trav_guest.exe",
            &built.bytes,
            &[],
            &cache_dir,
            &resolver,
            Some(vfs_dir.clone()),
            false,
        )
        .expect("load_executable");

        // SAFETY: Clean-room synthetic Win64 machine code constructed above.
        let rc = unsafe { image_set.call_main_entry_point() }.expect("call_main_entry_point");
        assert_eq!(rc, 7, "both traversal paths must fail ERROR_ACCESS_DENIED and G:hello.txt must succeed");

        drop(image_set);
        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::remove_dir_all(&vfs_dir);
    }
}

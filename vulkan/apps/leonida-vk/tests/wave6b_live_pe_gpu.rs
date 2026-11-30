//! Wave 6B Live Zero-Wine Compiled Win64 PE32+ -> `d3d12_x!D3D12XboxCreateDevice` ->
//! Live `VulkanRuntimeHost` -> Real GPU Render-Target Clear & PresentX Integration Test.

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

fn unique_temp_path(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()))
}

fn guid_bytes(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&d1.to_le_bytes());
    out[4..6].copy_from_slice(&d2.to_le_bytes());
    out[6..8].copy_from_slice(&d3.to_le_bytes());
    out[8..16].copy_from_slice(&d4);
    out
}

/// Emits `lea reg, [rip + disp32]` referencing `target_rva` from `text_rva + code.len()`.
fn emit_lea_rip(code: &mut Vec<u8>, rex: u8, modrm_reg: u8, text_rva: u32, target_rva: u32) {
    code.push(rex);
    code.push(0x8D);
    code.push((modrm_reg << 3) | 0x05);
    let next_rva = text_rva + code.len() as u32 + 4;
    let disp = (target_rva as i64 - next_rva as i64) as i32;
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Emits `call qword ptr [rip + disp32]` invoking an IAT thunk at `iat_rva`.
fn emit_call_iat(code: &mut Vec<u8>, text_rva: u32, iat_rva: u32) {
    code.push(0xFF);
    code.push(0x15);
    let next_rva = text_rva + code.len() as u32 + 4;
    let disp = (iat_rva as i64 - next_rva as i64) as i32;
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Emits `mov rax, [rcx]; call qword ptr [rax + slot*8]` (or disp32 when slot*8 >= 128).
fn emit_call_vtable_rcx(code: &mut Vec<u8>, slot: usize) {
    // mov rax, [rcx]
    code.extend_from_slice(&[0x48, 0x8B, 0x01]);
    let off = (slot * 8) as u32;
    if off < 128 {
        // call qword ptr [rax + disp8]
        code.extend_from_slice(&[0xFF, 0x50, off as u8]);
    } else {
        // call qword ptr [rax + disp32]
        code.extend_from_slice(&[0xFF, 0x90]);
        code.extend_from_slice(&off.to_le_bytes());
    }
}

/// Emits `test eax, eax; jnz fail` using a rel32 patch slot returned to the caller.
fn emit_check_s_ok(code: &mut Vec<u8>, fail_patches: &mut Vec<usize>) {
    // test eax, eax
    code.extend_from_slice(&[0x85, 0xC0]);
    // jnz rel32
    code.extend_from_slice(&[0x0F, 0x85]);
    fail_patches.push(code.len());
    code.extend_from_slice(&0i32.to_le_bytes());
}

/// Builds a real Win64 x86-64 PE32+ executable that imports `d3d12_x.dll!D3D12XboxCreateDevice`
/// and drives a complete COM frame (`CreateCommandQueue` -> `CreateCommandAllocator` ->
/// `CreateCommandList` -> `CreateDescriptorHeap` -> `CreateCommittedResource(32x32 RGBA8 RT)` ->
/// `CreateRenderTargetView` -> `ClearRenderTargetView` -> `Close` -> `ExecuteCommandLists` ->
/// `PresentX` -> `Release` all -> returns `0`).
fn build_live_d3d12_frame_pe() -> Vec<u8> {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("d3d12_x.dll", "D3D12XboxCreateDevice");

    // Static descriptors in `.rdata`
    let mut create_params = [0u8; 16];
    create_params[0..4].copy_from_slice(&0x0002_0004u32.to_le_bytes()); // D3D12XBOX_CHECKED_VERSION
    b.add_rodata("create_params", 8, &create_params);

    b.add_rodata("iid_device", 8, &guid_bytes(0x1898_19f1, 0x1db6, 0x4b57, [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7]));
    b.add_rodata("iid_queue", 8, &guid_bytes(0x0ec8_70a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed]));
    b.add_rodata("iid_alloc", 8, &guid_bytes(0x6102_dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]));
    b.add_rodata("iid_list", 8, &guid_bytes(0x5b16_0d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]));
    b.add_rodata("iid_heap", 8, &guid_bytes(0x8efb_471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]));
    b.add_rodata("iid_res", 8, &guid_bytes(0x6964_42be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]));

    let q_desc = [0u8; 16]; // Direct queue
    b.add_rodata("q_desc", 8, &q_desc);

    let mut heap_desc = [0u8; 16];
    heap_desc[0..4].copy_from_slice(&2u32.to_le_bytes()); // RTV
    heap_desc[4..8].copy_from_slice(&4u32.to_le_bytes()); // 4 descriptors
    b.add_rodata("heap_desc", 8, &heap_desc);

    let mut heap_props = [0u8; 20];
    heap_props[0..4].copy_from_slice(&1u32.to_le_bytes()); // DEFAULT
    b.add_rodata("heap_props", 8, &heap_props);

    // D3D12_RESOURCE_DESC (56 bytes): 32x32 RGBA8_UNORM TEXTURE2D with ALLOW_RENDER_TARGET
    let mut tex_desc = [0u8; 56];
    tex_desc[0..4].copy_from_slice(&3u32.to_le_bytes()); // dimension = TEXTURE2D
    tex_desc[16..24].copy_from_slice(&32u64.to_le_bytes()); // width = 32
    tex_desc[24..28].copy_from_slice(&32u32.to_le_bytes()); // height = 32
    tex_desc[28..30].copy_from_slice(&1u16.to_le_bytes()); // depth_or_array = 1
    tex_desc[30..32].copy_from_slice(&1u16.to_le_bytes()); // mip_levels = 1
    tex_desc[32..36].copy_from_slice(&28u32.to_le_bytes()); // DXGI_FORMAT_R8G8B8A8_UNORM
    tex_desc[36..40].copy_from_slice(&1u32.to_le_bytes()); // sample count = 1
    tex_desc[48..52].copy_from_slice(&1u32.to_le_bytes()); // flags = ALLOW_RENDER_TARGET
    b.add_rodata("tex_desc", 8, &tex_desc);

    let mut clear_color = [0u8; 16];
    clear_color[0..4].copy_from_slice(&0.25f32.to_le_bytes());
    clear_color[4..8].copy_from_slice(&0.75f32.to_le_bytes());
    clear_color[8..12].copy_from_slice(&1.0f32.to_le_bytes());
    clear_color[12..16].copy_from_slice(&1.0f32.to_le_bytes());
    b.add_rodata("clear_color", 8, &clear_color);

    let mut present_params = [0u8; 32];
    present_params[0..4].copy_from_slice(&100.0f32.to_le_bytes());
    b.add_rodata("present_params", 8, &present_params);

    let plan = b.plan_layout();
    let text_rva = plan.text_rva;
    let iat_create_dev = plan.iat_rvas[&("d3d12_x.dll".to_owned(), "D3D12XboxCreateDevice".to_owned())];
    let r = |name: &str| plan.rodata_rvas[name];

    // Stack frame layout (all 16-byte aligned before every `call`, 0x158 bytes after `push rbx`):
    //   [rsp+0x00..0x20]: shadow space
    //   [rsp+0x20..0x40]: stack args 5..8
    //   [rsp+0x50]: dev
    //   [rsp+0x58]: queue
    //   [rsp+0x60]: alloc
    //   [rsp+0x68]: list
    //   [rsp+0x70]: rtv_heap
    //   [rsp+0x78]: rt_tex
    //   [rsp+0x80]: rtv_handle
    //   [rsp+0x90..0xD8]: D3d12XboxPresentPlaneParameters (72 bytes, zeroed)
    let mut code: Vec<u8> = Vec::with_capacity(512);
    let mut fail_patches: Vec<usize> = Vec::new();

    // push rbx; sub rsp, 0x150 (entry rsp is 8 mod 16 -> after push rbx 0 mod 16 -> sub 0x150 = 0 mod 16)
    code.extend_from_slice(&[0x53, 0x48, 0x81, 0xEC]);
    code.extend_from_slice(&0x150u32.to_le_bytes());

    // Zero stack locals [rsp+0x50..0xE0]
    // xor eax, eax; mov ecx, 18; lea rdi, [rsp+0x50]? Avoid rdi (callee-saved on Win64!).
    // Zero explicitly via mov qword ptr [rsp+off], 0 using rax=0.
    code.extend_from_slice(&[0x48, 0x31, 0xC0]); // xor rax, rax
    for off in (0x50u32..0xE0u32).step_by(8) {
        // mov [rsp + disp32], rax
        code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
        code.extend_from_slice(&off.to_le_bytes());
    }

    // 1. D3D12XboxCreateDevice(NULL, &create_params, &iid_device, &dev)
    code.extend_from_slice(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
    emit_lea_rip(&mut code, 0x48, 2, text_rva, r("create_params")); // rdx
    emit_lea_rip(&mut code, 0x4C, 0, text_rva, r("iid_device")); // r8
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x50]); // lea r9, [rsp+0x50]
    emit_call_iat(&mut code, text_rva, iat_create_dev);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 2. dev->CreateCommandQueue(&q_desc, &iid_queue, &queue) (slot 8)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, [rsp+0x50]
    emit_lea_rip(&mut code, 0x48, 2, text_rva, r("q_desc")); // rdx
    emit_lea_rip(&mut code, 0x4C, 0, text_rva, r("iid_queue")); // r8
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x58]); // lea r9, [rsp+0x58]
    emit_call_vtable_rcx(&mut code, 8);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 3. dev->CreateCommandAllocator(0, &iid_alloc, &alloc) (slot 9)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, [rsp+0x50]
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
    emit_lea_rip(&mut code, 0x4C, 0, text_rva, r("iid_alloc")); // r8
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x60]); // lea r9, [rsp+0x60]
    emit_call_vtable_rcx(&mut code, 9);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 4. dev->CreateCommandList(0, 0, alloc, NULL, &iid_list, &list) (slot 12)
    // Stack args: [rsp+0x20]=NULL (initial_pso), [rsp+0x28]=&iid_list, [rsp+0x30]=&list
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // mov qword [rsp+0x20], 0
    emit_lea_rip(&mut code, 0x48, 0, text_rva, r("iid_list")); // lea rax, [rip+iid_list]
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x28]); // mov [rsp+0x28], rax
    code.extend_from_slice(&[0x48, 0x8D, 0x44, 0x24, 0x68]); // lea rax, [rsp+0x68]
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x30]); // mov [rsp+0x30], rax
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, dev
    code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx (node_mask=0)
    code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (list_type=0)
    code.extend_from_slice(&[0x4C, 0x8B, 0x4C, 0x24, 0x60]); // mov r9, alloc
    emit_call_vtable_rcx(&mut code, 12);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 5. dev->CreateDescriptorHeap(&heap_desc, &iid_heap, &rtv_heap) (slot 14)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, dev
    emit_lea_rip(&mut code, 0x48, 2, text_rva, r("heap_desc")); // rdx
    emit_lea_rip(&mut code, 0x4C, 0, text_rva, r("iid_heap")); // r8
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x70]); // lea r9, [rsp+0x70]
    emit_call_vtable_rcx(&mut code, 14);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 6. rtv_handle = rtv_heap->GetCPUDescriptorHandleForHeapStart() (slot 9, scalar RAX!)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x70]); // mov rcx, rtv_heap
    emit_call_vtable_rcx(&mut code, 9);
    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]); // mov [rsp+0x80], rax
    code.extend_from_slice(&0x80u32.to_le_bytes());

    // 7. dev->CreateCommittedResource(&heap_props, 0, &tex_desc, 0, NULL, &iid_res, &rt_tex) (slot 27)
    // Args: rcx=dev, rdx=&heap_props, r8=0, r9=&tex_desc,
    //       [rsp+0x20]=0 (initial_state), [rsp+0x28]=0 (clear), [rsp+0x30]=&iid_res, [rsp+0x38]=&rt_tex
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]);
    emit_lea_rip(&mut code, 0x48, 0, text_rva, r("iid_res")); // rax
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x30]);
    code.extend_from_slice(&[0x48, 0x8D, 0x44, 0x24, 0x78]); // lea rax, [rsp+0x78]
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x38]);
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, dev
    emit_lea_rip(&mut code, 0x48, 2, text_rva, r("heap_props")); // rdx
    code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    emit_lea_rip(&mut code, 0x4C, 1, text_rva, r("tex_desc")); // r9
    emit_call_vtable_rcx(&mut code, 27);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 8. dev->CreateRenderTargetView(rt_tex, NULL, rtv_handle) (slot 20)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, dev
    code.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, 0x78]); // mov rdx, rt_tex
    code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (NULL desc)
    code.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24]); // mov r9, [rsp+0x80]
    code.extend_from_slice(&0x80u32.to_le_bytes());
    emit_call_vtable_rcx(&mut code, 20);

    // 9. list->ClearRenderTargetView(rtv_handle, &clear_color, 0, NULL) (slot 52)
    code.extend_from_slice(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // p_rects = NULL
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x68]); // mov rcx, list
    code.extend_from_slice(&[0x48, 0x8B, 0x94, 0x24]); // mov rdx, [rsp+0x80]
    code.extend_from_slice(&0x80u32.to_le_bytes());
    emit_lea_rip(&mut code, 0x4C, 0, text_rva, r("clear_color")); // r8
    code.extend_from_slice(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (num_rects=0)
    emit_call_vtable_rcx(&mut code, 52);

    // 10. list->Close() (slot 9)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x68]); // mov rcx, list
    emit_call_vtable_rcx(&mut code, 9);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 11. queue->ExecuteCommandLists(1, &[rsp+0x68]) (slot 10)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x58]); // mov rcx, queue
    code.extend_from_slice(&[0xBA, 1, 0, 0, 0]); // mov edx, 1
    code.extend_from_slice(&[0x4C, 0x8D, 0x44, 0x24, 0x68]); // lea r8, [rsp+0x68]
    emit_call_vtable_rcx(&mut code, 10);

    // 12. Populate D3d12XboxPresentPlaneParameters at [rsp+0x90]:
    //     +0x00: token = 1, +0x08: resource_count = 1, +0x10: pp_resources = &[rsp+0x78]
    code.extend_from_slice(&[0x48, 0xC7, 0x84, 0x24]); // mov qword [rsp+0x90], 1
    code.extend_from_slice(&0x90u32.to_le_bytes());
    code.extend_from_slice(&1u32.to_le_bytes());
    code.extend_from_slice(&[0xC7, 0x84, 0x24]); // mov dword [rsp+0x98], 1
    code.extend_from_slice(&0x98u32.to_le_bytes());
    code.extend_from_slice(&1u32.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x8D, 0x44, 0x24, 0x78]); // lea rax, [rsp+0x78]
    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]); // mov [rsp+0xA0], rax
    code.extend_from_slice(&0xA0u32.to_le_bytes());

    // 13. queue->PresentX(1, &[rsp+0x90], &present_params) (slot 32 = OLDER_PRESENT_X + 2)
    code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x58]); // mov rcx, queue
    code.extend_from_slice(&[0xBA, 1, 0, 0, 0]); // mov edx, 1
    code.extend_from_slice(&[0x4C, 0x8D, 0x84, 0x24]); // lea r8, [rsp+0x90]
    code.extend_from_slice(&0x90u32.to_le_bytes());
    emit_lea_rip(&mut code, 0x4C, 1, text_rva, r("present_params")); // r9
    emit_call_vtable_rcx(&mut code, 32);
    emit_check_s_ok(&mut code, &mut fail_patches);

    // 14. Release all 6 COM pointers (slot 2) in reverse order.
    for off in [0x78u8, 0x70, 0x68, 0x60, 0x58, 0x50] {
        code.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, off]);
        emit_call_vtable_rcx(&mut code, 2);
    }

    // Success epilogue: xor eax, eax; add rsp, 0x150; pop rbx; ret
    code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x81, 0xC4]);
    code.extend_from_slice(&0x150u32.to_le_bytes());
    code.extend_from_slice(&[0x5B, 0xC3]);

    // Fail target: return HRESULT in eax
    let fail_off = code.len();
    for patch_at in fail_patches {
        let rel = (fail_off as i64 - (patch_at as i64 + 4)) as i32;
        code[patch_at..patch_at + 4].copy_from_slice(&rel.to_le_bytes());
    }
    code.extend_from_slice(&[0x48, 0x81, 0xC4]);
    code.extend_from_slice(&0x150u32.to_le_bytes());
    code.extend_from_slice(&[0x5B, 0xC3]);

    b.set_text(code, 0);
    b.build().bytes
}

#[test]
fn wave6b_compiled_win64_pe_executes_d3d12_frame_on_live_vulkan_gpu() {
    let pe_bytes = build_live_d3d12_frame_pe();
    let tmp_pe = unique_temp_path("leonida_vk_w6b_live_frame").with_extension("exe");
    fs::write(&tmp_pe, &pe_bytes).expect("write temp synthetic D3D12 PE");
    // MF1 regression: supply a flat `LEONIDA_SHADERS/index.json` (like `tools/vulkan_rs_build.py`)
    // and verify `leonida-vk run --execute` falls back cleanly instead of crashing on boot!
    let flat_shaders = unique_temp_path("leonida_vk_w6b_flat_shaders");
    fs::create_dir_all(&flat_shaders).expect("create temp flat shader dir");
    fs::write(
        flat_shaders.join("index.json"),
        r#"{"cs_0": {"file": "cs_0.spv", "stage": "cs", "compiler": "rust"}}"#,
    )
    .expect("write flat index.json");
    let pe_arg = tmp_pe.display().to_string();

    let out = bin_cmd()
        .env("LEONIDA_SHADERS", &flat_shaders)
        .args(["run", &pe_arg, "--execute", "--headless", "--no-audio", "--json"])
        .output()
        .expect("run leonida-vk --execute");
    let _ = fs::remove_file(&tmp_pe);
    let _ = fs::remove_dir_all(&flat_shaders);

    assert!(
        out.status.success(),
        "live PE GPU execution failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let val: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("must emit valid JSON RunReport");
    assert_eq!(val["status"].as_str(), Some("executed"));
    assert_eq!(val["executed"].as_bool(), Some(true));
    assert_eq!(val["entry_exit_code"].as_i64(), Some(0));
    assert_eq!(val["vulkan_runtime_active"].as_bool(), Some(true));
    assert!(
        val["replayed_segments"].as_u64().unwrap_or(0) >= 1,
        "expected >= 1 replayed Vulkan command segment, got {:?}",
        val["replayed_segments"]
    );
    assert!(
        val["composed_presents"].as_u64().unwrap_or(0) >= 1,
        "expected >= 1 composed PresentX frame, got {:?}",
        val["composed_presents"]
    );
    assert_eq!(
        val["validation_errors"].as_u64(),
        Some(0),
        "expected 0 VVL+SyncVal errors during live PE GPU frame"
    );
}

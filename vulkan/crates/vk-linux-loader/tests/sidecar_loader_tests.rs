//! Integration tests for Wave 7A multi-DLL sidecar loading (`PeImageSet::load_executable_with_sidecars`),
//! circular DLL imports (2-phase map-then-resolve-IAT), topological `DllMain` init ordering,
//! forwarded/ordinal exports, `PEB.Ldr` circular list walking, and `resolve_module_handle` /
//! `resolve_proc_address`.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use vk_linux_loader::{
    ImportResolver, LdrDataTableEntry, ListEntry, LoadError, MapOptions, PeImageSet, PebLdrData,
    RuntimeFunction, SyntheticPeBuilder, UnicodeString,
};

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Emits `call qword ptr [rip + disp32]` targeting `iat_rva`.
fn emit_call_iat(code: &mut Vec<u8>, text_rva: u32, iat_rva: u32) {
    code.extend_from_slice(&[0xFF, 0x15]);
    let next_rva = text_rva + code.len() as u32 + 4;
    let disp = (iat_rva as i64 - next_rva as i64) as i32;
    code.extend_from_slice(&disp.to_le_bytes());
}

static INIT_LOG: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static RECORD_CALLS: AtomicUsize = AtomicUsize::new(0);

extern "win64" fn hle_record_init(tag: u32) -> u32 {
    INIT_LOG.lock().push(tag);
    RECORD_CALLS.fetch_add(1, Ordering::AcqRel);
    tag
}

extern "win64" fn hle_get_host_base() -> u32 {
    1000
}

struct TestHleResolver;

impl ImportResolver for TestHleResolver {
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        let lower = dll.to_ascii_lowercase();
        let stem = lower.strip_suffix(".dll").unwrap_or(&lower);
        match (stem, name) {
            ("hle", "RecordInit") => Some(hle_record_init as *const () as usize),
            ("hle", "GetHostBase") => Some(hle_get_host_base as *const () as usize),
            _ => None,
        }
    }

    fn resolve_by_ordinal(&self, _dll: &str, _ordinal: u16) -> Option<usize> {
        None
    }
}

/// Builds a DLL whose `DllMain` calls `hle!RecordInit(init_tag)` and returns `1`, and exports
/// `export_name` which optionally calls `dep_call = Some((dep_dll, dep_sym))` and adds `add_val`.
fn build_chain_dll(
    init_tag: u32,
    export_name: &str,
    dep_call: Option<(&str, &str)>,
    add_val: u32,
    extra_forwarder: Option<(&str, &str)>,
) -> Vec<u8> {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("hle.dll", "RecordInit");
    if let Some((dep_dll, dep_sym)) = dep_call {
        b.add_import(dep_dll, dep_sym);
    }
    let plan = b.plan_layout();
    let iat_record = plan.iat_rvas[&("hle.dll".to_string(), "RecordInit".to_string())];

    let mut code = Vec::new();
    // DllMain at offset 0: sub rsp, 0x28; mov ecx, init_tag; call [RecordInit]; mov eax, 1; add rsp, 0x28; ret
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    code.push(0xB9);
    code.extend_from_slice(&init_tag.to_le_bytes());
    emit_call_iat(&mut code, plan.text_rva, iat_record);
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // mov eax, 1 (TRUE)
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

    // Exported function:
    let exp_off = code.len() as u32;
    if let Some((dep_dll, dep_sym)) = dep_call {
        let iat_dep = plan.iat_rvas[&(dep_dll.to_string(), dep_sym.to_string())];
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
        emit_call_iat(&mut code, plan.text_rva, iat_dep);
        code.push(0x05); // add eax, imm32
        code.extend_from_slice(&add_val.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    } else {
        code.push(0xB8); // mov eax, add_val
        code.extend_from_slice(&add_val.to_le_bytes());
        code.push(0xC3);
    }

    b.set_text(code, 0);
    b.add_export(export_name, plan.text_rva + exp_off);
    if let Some((fwd_name, fwd_target)) = extra_forwarder {
        b.add_forwarded_export(fwd_name, fwd_target);
    }
    b.add_exception_function(RuntimeFunction {
        begin_rva: plan.text_rva,
        end_rva: plan.text_rva + exp_off + 32,
        unwind_info_rva: plan.rdata_rva,
    });
    b.build().bytes
}

fn read_unicode_string(us: UnicodeString) -> String {
    if us.buffer == 0 || us.length == 0 {
        return String::new();
    }
    let len_u16 = (us.length as usize) / 2;
    // SAFETY: `us.buffer` points to a live UTF-16LE buffer owned by `PeImageSet`'s `PebLdrTable`.
    let slice = unsafe { std::slice::from_raw_parts(us.buffer as usize as *const u16, len_u16) };
    String::from_utf16_lossy(slice)
}

fn walk_ldr_list(head: &ListEntry, link_offset: usize) -> Vec<(u64, u64, u32, String, String)> {
    let head_addr = (head as *const ListEntry) as usize as u64;
    let mut cur = head.flink;
    let mut out = Vec::new();
    let mut guard = 0usize;
    while cur != head_addr {
        assert!(guard < 64, "PEB.Ldr circular list did not terminate at head");
        guard += 1;
        let entry_addr = cur as usize - link_offset;
        // SAFETY: `entry_addr` is a live `LdrDataTableEntry` owned by `PeImageSet`.
        let entry = unsafe { &*(entry_addr as *const LdrDataTableEntry) };
        out.push((
            entry.dll_base,
            entry.entry_point,
            entry.size_of_image,
            read_unicode_string(entry.base_dll_name),
            read_unicode_string(entry.full_dll_name),
        ));
        // SAFETY: `cur` is a valid `ListEntry` inside `entry`.
        let next = unsafe { (*(cur as usize as *const ListEntry)).flink };
        cur = next;
    }
    out
}

#[test]
fn loads_multi_dll_sidecar_chain_in_topological_order_with_peb_ldr_and_forwarders() {
    INIT_LOG.lock().clear();

    let root = unique_temp_dir("leonida_sidecar_chain");
    let extra_dir = root.join("sidecars");
    fs::create_dir_all(&extra_dir).expect("create extra search dir");

    // c.dll (leaf): imports hle!GetHostBase (+10), DllMain tag = 1
    let c_bytes = build_chain_dll(1, "GetC", Some(("hle.dll", "GetHostBase")), 10, None);
    // B.DLL (uppercase on disk in extra_dir to verify case-insensitive search_dirs lookup!):
    // imports c.dll!GetC (+20), exports GetB and forwarded ForwardHle -> hle.GetHostBase, DllMain tag = 2
    let b_bytes = build_chain_dll(
        2,
        "GetB",
        Some(("c.dll", "GetC")),
        20,
        Some(("ForwardHle", "hle.GetHostBase")),
    );
    // a.dll: imports b.dll!GetB (+30), exports GetA and forwarded ForwardC -> c.GetC, DllMain tag = 3
    let a_bytes = build_chain_dll(
        3,
        "GetA",
        Some(("b.dll", "GetB")),
        30,
        Some(("ForwardC", "c.GetC")),
    );

    fs::write(root.join("c.dll"), &c_bytes).expect("write c.dll");
    fs::write(extra_dir.join("B.DLL"), &b_bytes).expect("write B.DLL");
    fs::write(root.join("a.dll"), &a_bytes).expect("write a.dll");

    // app.exe: TLS callback calls hle!RecordInit(4); entry point calls hle!RecordInit(5),
    // calls a.dll!GetA (1000+10+20+30 = 1060), and walks `gs:[0x60]->Ldr->InMemoryOrderModuleList`
    // to count loaded modules (4: app.exe + c.dll + B.DLL + a.dll), returning `1060 + count` = 1064!
    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.add_import("hle.dll", "RecordInit");
    exe_b.add_import("a.dll", "GetA");
    exe_b.set_tls(&0x55AAu32.to_le_bytes(), &[]);
    let plan0 = exe_b.plan_layout();
    let iat_rec = plan0.iat_rvas[&("hle.dll".to_string(), "RecordInit".to_string())];
    let iat_get_a = plan0.iat_rvas[&("a.dll".to_string(), "GetA".to_string())];

    let mut code = Vec::new();
    // TLS callback at offset 0: sub rsp, 0x28; mov ecx, 4; call [RecordInit]; add rsp, 0x28; ret
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    code.push(0xB9);
    code.extend_from_slice(&4u32.to_le_bytes());
    emit_call_iat(&mut code, plan0.text_rva, iat_rec);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);

    // Main entry point:
    let entry_off = code.len() as u32;
    // push rbx; sub rsp, 0x20
    code.extend_from_slice(&[0x53, 0x48, 0x83, 0xEC, 0x20]);
    // RecordInit(5)
    code.push(0xB9);
    code.extend_from_slice(&5u32.to_le_bytes());
    emit_call_iat(&mut code, plan0.text_rva, iat_rec);
    // ebx = GetA()
    emit_call_iat(&mut code, plan0.text_rva, iat_get_a);
    code.extend_from_slice(&[0x89, 0xC3]); // mov ebx, eax
    // Walk PEB.Ldr.InMemoryOrderModuleList via gs:[0x60]:
    // mov rax, gs:[0x60]  (PEB)
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x60, 0x00, 0x00, 0x00]);
    // mov rax, [rax + 0x18] (PEB.Ldr)
    code.extend_from_slice(&[0x48, 0x8B, 0x40, 0x18]);
    // lea rcx, [rax + 0x20] (head = &Ldr->InMemoryOrderModuleList)
    code.extend_from_slice(&[0x48, 0x8D, 0x48, 0x20]);
    // mov rdx, [rcx] (cur = head.Flink)
    code.extend_from_slice(&[0x48, 0x8B, 0x11]);
    // loop: cmp rdx, rcx; je done; inc ebx; mov rdx, [rdx]; jmp loop
    let loop_start = code.len();
    code.extend_from_slice(&[0x48, 0x39, 0xCA]); // cmp rdx, rcx
    code.extend_from_slice(&[0x74, 0x07]); // je +7 (done)
    code.extend_from_slice(&[0xFF, 0xC3]); // inc ebx
    code.extend_from_slice(&[0x48, 0x8B, 0x12]); // mov rdx, [rdx]
    let jmp_back = (loop_start as isize - (code.len() as isize + 2)) as i8;
    code.extend_from_slice(&[0xEB, jmp_back as u8]);
    // done: mov eax, ebx; add rsp, 0x20; pop rbx; ret
    code.extend_from_slice(&[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);

    exe_b.set_tls(&0x55AAu32.to_le_bytes(), &[plan0.text_rva]);
    exe_b.set_text(code, entry_off);
    let exe_built = exe_b.build();
    let exe_path = root.join("app.exe");
    fs::write(&exe_path, &exe_built.bytes).expect("write app.exe");

    let mut set = PeImageSet::load_executable_with_sidecars(
        &exe_path,
        std::slice::from_ref(&extra_dir),
        &TestHleResolver,
    )
    .expect("load_executable_with_sidecars must succeed");

    // Verify topological sidecar order: c.dll, B.DLL, a.dll
    let sidecars: Vec<String> = set
        .sidecar_names()
        .into_iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    assert_eq!(sidecars, vec!["c.dll", "b.dll", "a.dll"]);

    // Verify `resolve_module_handle` and `resolve_proc_address` (direct, ordinal, forwarded!).
    let main_base = set.resolve_module_handle("").expect("main handle");
    let a_base = set.resolve_module_handle("A.DLL").expect("a.dll handle");
    let b_base = set.resolve_module_handle("b").expect("b handle");
    let c_base = set.resolve_module_handle("c.dll").expect("c.dll handle");
    assert_ne!(main_base, 0);
    assert_ne!(a_base, b_base);

    let get_c_by_name = set.resolve_proc_address(c_base, "GetC").expect("GetC by name");
    let get_c_by_ord = set
        .resolve_proc_address_by_ordinal(c_base, 1)
        .expect("GetC by ordinal #1");
    assert_eq!(get_c_by_name, get_c_by_ord);

    let fwd_c = set
        .resolve_proc_address(a_base, "ForwardC")
        .expect("forwarded ForwardC -> c.GetC");
    assert_eq!(fwd_c, get_c_by_name);

    let fwd_hle = set
        .resolve_proc_address_with_fallback(b_base, "ForwardHle", &TestHleResolver)
        .expect("forwarded ForwardHle -> hle.GetHostBase");
    assert_eq!(fwd_hle, hle_get_host_base as *const () as usize);

    // Verify `PEB.Ldr` circular linked lists in Rust.
    let ldr_addr = set.peb_ldr_addr();
    assert_ne!(ldr_addr, 0);
    // SAFETY: `ldr_addr` points to live `PebLdrData` owned by `set`.
    let ldr = unsafe { &*(ldr_addr as usize as *const PebLdrData) };
    assert_eq!(ldr.initialized, 1);

    let load_list = walk_ldr_list(&ldr.in_load_order_module_list, 0x00);
    let mem_list = walk_ldr_list(&ldr.in_memory_order_module_list, 0x10);
    let init_list = walk_ldr_list(&ldr.in_initialization_order_module_list, 0x20);

    assert_eq!(load_list.len(), 4);
    assert_eq!(mem_list.len(), 4);
    assert_eq!(init_list.len(), 4);
    // Main EXE is first in InLoadOrder & InMemoryOrder!
    assert_eq!(load_list[0].0, main_base as u64);
    assert_eq!(mem_list[0].0, main_base as u64);
    assert_eq!(load_list[0].3.to_ascii_lowercase(), "app.exe");
    assert!(load_list[0].4.ends_with("app.exe"));
    assert_ne!(load_list[0].1, 0); // EntryPoint populated
    assert!(load_list[0].2 >= 4096); // SizeOfImage populated

    // InInitializationOrder lists c -> b -> a -> app.exe!
    let init_bases: Vec<u64> = init_list.iter().map(|e| e.0).collect();
    assert_eq!(
        init_bases,
        vec![c_base as u64, b_base as u64, a_base as u64, main_base as u64]
    );

    // Execute sidecar DllMains -> main TLS callback -> main entry point!
    let mut ctx = set.create_thread_context(10, 20);
    assert_eq!(ctx.peb().peb_ldr(), ldr_addr);
    // SAFETY: All synthetic PEs were constructed in-test with verified Win64 assembly.
    let exit_code = unsafe { set.run_main(ctx.teb_mut()) }.expect("run_main must succeed");
    assert_eq!(exit_code, 1064, "expected 1000+10+20+30 + 4 PEB.Ldr modules");

    // Verify exact initialization order: c(1) -> b(2) -> a(3) -> exe TLS(4) -> exe entry(5).
    assert_eq!(*INIT_LOG.lock(), vec![1, 2, 3, 4, 5]);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolves_circular_dll_imports_via_two_phase_mapping_with_strict_wx() {
    let root = unique_temp_dir("leonida_sidecar_circular");

    // circ_a.dll:
    //   DllMain -> returns 1
    //   Export `ComputeA`: calls circ_b!StepB() and adds 7
    //   Export `LeafA`: returns 30
    let mut a_b = SyntheticPeBuilder::new();
    a_b.add_import("circ_b.dll", "StepB");
    let a_plan = a_b.plan_layout();
    let a_iat_step_b = a_plan.iat_rvas[&("circ_b.dll".to_string(), "StepB".to_string())];
    let mut a_code = Vec::new();
    // DllMain at 0: mov eax, 1; ret
    a_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    // ComputeA:
    let compute_a_off = a_code.len() as u32;
    a_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut a_code, a_plan.text_rva, a_iat_step_b);
    a_code.extend_from_slice(&[0x83, 0xC0, 0x07]); // add eax, 7
    a_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    // LeafA:
    let leaf_a_off = a_code.len() as u32;
    a_code.extend_from_slice(&[0xB8, 30, 0, 0, 0, 0xC3]); // mov eax, 30; ret
    a_b.set_text(a_code, 0);
    a_b.add_export("ComputeA", a_plan.text_rva + compute_a_off);
    a_b.add_export("LeafA", a_plan.text_rva + leaf_a_off);
    fs::write(root.join("circ_a.dll"), &a_b.build().bytes).expect("write circ_a.dll");

    // circ_b.dll:
    //   DllMain -> returns 1
    //   Export `StepB`: calls circ_a!LeafA() and adds 5 -> 35
    let mut b_b = SyntheticPeBuilder::new();
    b_b.add_import("circ_a.dll", "LeafA");
    let b_plan = b_b.plan_layout();
    let b_iat_leaf_a = b_plan.iat_rvas[&("circ_a.dll".to_string(), "LeafA".to_string())];
    let mut b_code = Vec::new();
    // DllMain at 0: mov eax, 1; ret
    b_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    // StepB:
    let step_b_off = b_code.len() as u32;
    b_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut b_code, b_plan.text_rva, b_iat_leaf_a);
    b_code.extend_from_slice(&[0x83, 0xC0, 0x05]); // add eax, 5
    b_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    b_b.set_text(b_code, 0);
    b_b.add_export("StepB", b_plan.text_rva + step_b_off);
    fs::write(root.join("circ_b.dll"), &b_b.build().bytes).expect("write circ_b.dll");

    // app.exe: calls circ_a!ComputeA() -> 30 + 5 + 7 = 42!
    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.add_import("circ_a.dll", "ComputeA");
    let exe_plan = exe_b.plan_layout();
    let iat_compute_a = exe_plan.iat_rvas[&("circ_a.dll".to_string(), "ComputeA".to_string())];
    let mut exe_code = Vec::new();
    exe_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut exe_code, exe_plan.text_rva, iat_compute_a);
    exe_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    exe_b.set_text(exe_code, 0);
    let exe_path = root.join("circ_app.exe");
    fs::write(&exe_path, &exe_b.build().bytes).expect("write circ_app.exe");

    let opts = MapOptions {
        force_relocate: true,
        allow_rwx: false,
        ..MapOptions::default()
    };
    let mut set = PeImageSet::load_executable_with_sidecars_with_options(
        &exe_path,
        &[],
        &TestHleResolver,
        opts,
    )
    .expect("circular multi-DLL sidecar load must succeed");

    // Verify all 3 modules are strictly W^X (no section is both write and execute).
    for (_name, m) in set.modules() {
        for sec in m.section_protections() {
            assert!(
                !(sec.write && sec.execute),
                "W^X violated on section {}",
                sec.name
            );
        }
    }

    let mut ctx = set.create_thread_context(100, 200);
    // SAFETY: All synthetic PEs were constructed in-test with verified Win64 assembly.
    let rc = unsafe { set.run_main(ctx.teb_mut()) }.expect("circular run_main must succeed");
    assert_eq!(rc, 42);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolves_circular_forwarder_back_to_importing_module() {
    let root = unique_temp_dir("leonida_sidecar_circ_fwd");

    // fwd_b.dll: DllMain returns 1; exports `FwdToA` forwarding back to `fwd_a.TargetA`!
    let mut b_b = SyntheticPeBuilder::new();
    b_b.set_text(vec![0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3], 0);
    b_b.add_forwarded_export("FwdToA", "fwd_a.TargetA");
    fs::write(root.join("fwd_b.dll"), &b_b.build().bytes).expect("write fwd_b.dll");

    // fwd_a.dll: imports `fwd_b.dll!FwdToA` (which forwards right back to `fwd_a.dll!TargetA`!),
    // exports `CallBounce` (calls `FwdToA()` + 3 = 99) and `TargetA` (returns 96).
    let mut a_b = SyntheticPeBuilder::new();
    a_b.add_import("fwd_b.dll", "FwdToA");
    let a_plan = a_b.plan_layout();
    let iat_fwd = a_plan.iat_rvas[&("fwd_b.dll".to_string(), "FwdToA".to_string())];
    let mut a_code = Vec::new();
    // DllMain at 0: mov eax, 1; ret
    a_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    let bounce_off = a_code.len() as u32;
    a_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut a_code, a_plan.text_rva, iat_fwd);
    a_code.extend_from_slice(&[0x83, 0xC0, 3]); // add eax, 3
    a_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    let target_off = a_code.len() as u32;
    a_code.extend_from_slice(&[0xB8, 96, 0, 0, 0, 0xC3]); // mov eax, 96; ret
    a_b.set_text(a_code, 0);
    a_b.add_export("CallBounce", a_plan.text_rva + bounce_off);
    a_b.add_export("TargetA", a_plan.text_rva + target_off);
    fs::write(root.join("fwd_a.dll"), &a_b.build().bytes).expect("write fwd_a.dll");

    // app.exe: calls `fwd_a.dll!CallBounce` -> 96 + 3 = 99.
    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.add_import("fwd_a.dll", "CallBounce");
    let exe_plan = exe_b.plan_layout();
    let iat_bounce = exe_plan.iat_rvas[&("fwd_a.dll".to_string(), "CallBounce".to_string())];
    let mut exe_code = Vec::new();
    exe_code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    emit_call_iat(&mut exe_code, exe_plan.text_rva, iat_bounce);
    exe_code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]);
    exe_b.set_text(exe_code, 0);
    let exe_path = root.join("fwd_app.exe");
    fs::write(&exe_path, &exe_b.build().bytes).expect("write fwd_app.exe");

    let mut set = PeImageSet::load_executable_with_sidecars(&exe_path, &[], &TestHleResolver)
        .expect("circular forwarder A -> B!FwdToA -> A!TargetA must resolve cleanly");
    let mut ctx = set.create_thread_context(10, 20);
    // SAFETY: Synthetic PEs built in-test with verified Win64 assembly.
    let rc = unsafe { set.run_main(ctx.teb_mut()) }.expect("run_main must succeed");
    assert_eq!(rc, 99);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn rejects_sidecar_dllmain_returning_false_with_dll_init_failed() {
    let root = unique_temp_dir("leonida_sidecar_dllmain_false");

    // fail_init.dll: DllMain returns 0 (FALSE); exports `UnusedFunc`.
    let mut dll_b = SyntheticPeBuilder::new();
    let plan = dll_b.plan_layout();
    // DllMain at 0: xor eax, eax; ret (returns FALSE)
    let mut code = vec![0x31, 0xC0, 0xC3];
    let fn_off = code.len() as u32;
    code.extend_from_slice(&[0x31, 0xC0, 0xC3]);
    dll_b.set_text(code, 0);
    dll_b.add_export("UnusedFunc", plan.text_rva + fn_off);
    fs::write(root.join("fail_init.dll"), &dll_b.build().bytes).expect("write fail_init.dll");

    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.add_import("fail_init.dll", "UnusedFunc");
    exe_b.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let exe_path = root.join("app.exe");
    fs::write(&exe_path, &exe_b.build().bytes).expect("write app.exe");

    let mut set = PeImageSet::load_executable_with_sidecars(&exe_path, &[], &TestHleResolver)
        .expect("loading should succeed before DllMain runs");
    let mut ctx = set.create_thread_context(1, 2);
    // SAFETY: Synthetic PEs built in-test with verified Win64 assembly.
    let err = unsafe { set.run_main(ctx.teb_mut()) }
        .expect_err("DllMain returning FALSE must fail with DllInitFailed");
    assert!(
        matches!(err, LoadError::DllInitFailed { ref name } if name.eq_ignore_ascii_case("fail_init.dll")),
        "unexpected error: {err:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn terminates_forwarded_export_cycle_at_max_depth_without_overflow() {
    let root = unique_temp_dir("leonida_sidecar_fwd_cycle");

    let mut a_b = SyntheticPeBuilder::new();
    a_b.set_text(vec![0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3], 0);
    a_b.add_forwarded_export("Loop", "cyc_b.Loop");
    fs::write(root.join("cyc_a.dll"), &a_b.build().bytes).expect("write cyc_a.dll");

    let mut b_b = SyntheticPeBuilder::new();
    b_b.set_text(vec![0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3], 0);
    b_b.add_forwarded_export("Loop", "cyc_a.Loop");
    fs::write(root.join("cyc_b.dll"), &b_b.build().bytes).expect("write cyc_b.dll");

    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.add_import("cyc_a.dll", "Loop");
    exe_b.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let exe_path = root.join("cyc_app.exe");
    fs::write(&exe_path, &exe_b.build().bytes).expect("write cyc_app.exe");

    let err = match PeImageSet::load_executable_with_sidecars(&exe_path, &[], &TestHleResolver) {
        Ok(_) => panic!("forwarded export cycle must terminate with UnresolvedImport"),
        Err(e) => e,
    };
    assert!(
        matches!(err, LoadError::UnresolvedImport { ref dll, ref symbol } if dll == "cyc_a.dll" && symbol == "Loop"),
        "unexpected error for forwarder cycle: {err:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn rejects_path_traversal_in_pe_import_dll_name() {
    let parent = unique_temp_dir("leonida_sidecar_traversal");
    let app_dir = parent.join("app");
    fs::create_dir_all(&app_dir).expect("create app_dir");

    // Place `evil_sibling.dll` in BOTH parent and app_dir to prove `../evil_sibling.dll` is
    // strictly rejected rather than resolved from parent OR silently stripped to `evil_sibling.dll`.
    let mut evil_b = SyntheticPeBuilder::new();
    let e_plan = evil_b.plan_layout();
    evil_b.set_text(vec![0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3], 0);
    evil_b.add_export("Sneaky", e_plan.text_rva);
    let evil_bytes = evil_b.build().bytes;
    fs::write(parent.join("evil_sibling.dll"), &evil_bytes).expect("write parent evil_sibling.dll");
    fs::write(app_dir.join("evil_sibling.dll"), &evil_bytes).expect("write app evil_sibling.dll");

    for bad_import in ["../evil_sibling.dll", "..\\evil_sibling.dll", "sub/evil_sibling.dll"] {
        let mut exe_b = SyntheticPeBuilder::new();
        exe_b.add_import(bad_import, "Sneaky");
        exe_b.set_text(vec![0x31, 0xC0, 0xC3], 0);
        let exe_path = app_dir.join("trav_app.exe");
        fs::write(&exe_path, &exe_b.build().bytes).expect("write trav_app.exe");

        let err = match PeImageSet::load_executable_with_sidecars(&exe_path, &[], &TestHleResolver) {
            Ok(_) => panic!("path traversal import `{bad_import}` must be rejected"),
            Err(e) => e,
        };
        assert!(
            matches!(err, LoadError::UnresolvedImport { ref dll, .. } if dll == bad_import),
            "unexpected error for `{bad_import}`: {err:?}"
        );
    }

    let _ = fs::remove_dir_all(&parent);
}

#[test]
fn sidecar_tls_reserves_slot_zero_for_main_executable_with_tls() {
    let root = unique_temp_dir("leonida_sidecar_tls0");
    fs::create_dir_all(&root).expect("create temp root");

    // Sidecar DLL with its own `.tls` template and an exported function.
    let mut dll_b = SyntheticPeBuilder::new();
    dll_b.set_tls(&[0xAA, 0xBB, 0xCC, 0xDD], &[]);
    let dll_plan = dll_b.plan_layout();
    dll_b.set_text(vec![0xB8, 0x07, 0x00, 0x00, 0x00, 0xC3], 0);
    dll_b.add_export("SidecarFn", dll_plan.text_rva);
    let dll_built = dll_b.build();
    assert_ne!(dll_built.tls_index_rva, 0, "sidecar DLL must have _tls_index");
    fs::write(root.join("tls_sidecar.dll"), &dll_built.bytes).expect("write tls_sidecar.dll");

    // Main executable ALSO has `.tls` and imports from `tls_sidecar.dll`.
    let mut exe_b = SyntheticPeBuilder::new();
    exe_b.set_tls(&[0x11, 0x22, 0x33, 0x44], &[]);
    exe_b.add_import("tls_sidecar.dll", "SidecarFn");
    exe_b.set_text(vec![0x31, 0xC0, 0xC3], 0);
    let exe_built = exe_b.build();
    assert_ne!(exe_built.tls_index_rva, 0, "main EXE must have _tls_index");
    let exe_path = root.join("tls_main.exe");
    fs::write(&exe_path, &exe_built.bytes).expect("write tls_main.exe");

    let set = PeImageSet::load_executable_with_sidecars(&exe_path, &[], &TestHleResolver)
        .expect("load main + tls sidecar");

    // Main executable MUST own static TLS slot 0 (MSVC `/GA`), sidecar gets slot 1.
    let main_base = set.resolve_module_handle("").expect("main handle");
    let main_idx_ptr = (main_base + exe_built.tls_index_rva as usize) as *const u32;
    // SAFETY: `tls_index_rva` lies inside the mapped `.data` section of the main module.
    let main_tls_index = unsafe { std::ptr::read_unaligned(main_idx_ptr) };
    assert_eq!(main_tls_index, 0, "main executable must own static TLS slot 0");

    let sc_base = set
        .resolve_module_handle("tls_sidecar.dll")
        .expect("sidecar handle");
    let sc_idx_ptr = (sc_base + dll_built.tls_index_rva as usize) as *const u32;
    // SAFETY: `tls_index_rva` lies inside the mapped `.data` section of the sidecar DLL.
    let sc_tls_index = unsafe { std::ptr::read_unaligned(sc_idx_ptr) };
    assert_eq!(sc_tls_index, 1, "sidecar DLL must receive static TLS slot 1");

    // Also verify `tls_templates()` has main EXE in slot 0 and sidecar in slot 1.
    let tpls = set.tls_templates();
    assert_eq!(tpls.len(), 2);
    assert_eq!(tpls[0].raw_data, [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(tpls[1].raw_data, [0xAA, 0xBB, 0xCC, 0xDD]);
    drop(set);
    let _ = fs::remove_dir_all(&root);
}

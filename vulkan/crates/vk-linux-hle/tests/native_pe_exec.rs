//! Live Native (Zero-Wine) Linux x86-64 Synthetic PE32+ End-to-End Integration Test Suite.
//!
//! Proves:
//! 1. A real synthetic x86-64 PE32+ executable built in memory via `SyntheticPeBuilder` is
//!    parsed, mapped at a **relocated** address (`.reloc` `DIR64`), IAT-resolved against
//!    `LinuxHleResolver`, strictly W^X-protected, and executed **natively on Linux x86-64**
//!    under live `GS:` guest TEB (`ScopedGuestGs`), exercising:
//!    - `gs:[0x30]` guest TEB self-pointer read,
//!    - `.reloc` `DIR64` relocated pointer dereference,
//!    - `kernelbase!QueryPerformanceCounter` via IAT,
//!    - `kernelbase!CreateEventW`, `SetEvent`, `WaitForSingleObject`, `CloseHandle` via IAT
//!      (backed by `/dev/ntsync` or automatic in-process fallback),
//!    - `xmem!XMemAlloc` + memory write/read + `xmem!XMemFree` via IAT,
//!    - `d3d12_x!D3D12XboxCreateDevice` via IAT + live COM `IUnknown::Release` (vtable slot 2).
//! 2. `XMemMapPhysicalPages` native two-VA `memfd_create` 64 KiB physical aliasing (two distinct
//!    guest VAs share one physical page with immediate cross-alias visibility).
//! 3. `kernelbase` `WaitOnAddress` / `WakeByAddressAll`, `SRWLOCK`, `Tls*`, `Virtual*`,
//!    `GetModuleHandleW` / `GetProcAddress`, and sandboxed VFS path-traversal rejection.
//! 4. Malformed PE rejection & W^X `RWX` section rejection.

use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use vk_linux_hle::{
    ERROR_ACCESS_DENIED, ERROR_SUCCESS, FALSE, GENERIC_READ, GENERIC_WRITE, HleHostState,
    INVALID_HANDLE_VALUE, LinuxHleResolver, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    MemoryBasicInformation, OPEN_EXISTING, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, TRUE,
    WAIT_OBJECT_0, kernelbase, xmem,
};
use vk_linux_loader::{LoadError, MapOptions, MappedPeModule, PeError, PeImage, SyntheticPeBuilder};

// ============================================================================
// Minimal Win64 x86-64 Assembler Helper for Clean-Room Synthetic PE Tests
// ============================================================================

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

    /// `call qword ptr [rip + disp32]`
    fn call_iat(&mut self, iat_rva: u32) {
        self.emit(&[0xFF, 0x15]);
        self.emit_rip_disp32(iat_rva);
    }

    /// `mov rax, qword ptr [rip + disp32]`
    fn mov_rax_mem_rip(&mut self, target_rva: u32) {
        self.emit(&[0x48, 0x8B, 0x05]);
        self.emit_rip_disp32(target_rva);
    }

    /// `lea rdx, [rip + disp32]`
    fn lea_rdx_rip(&mut self, target_rva: u32) {
        self.emit(&[0x48, 0x8D, 0x15]);
        self.emit_rip_disp32(target_rva);
    }

    /// `lea r8, [rip + disp32]`
    fn lea_r8_rip(&mut self, target_rva: u32) {
        self.emit(&[0x4C, 0x8D, 0x05]);
        self.emit_rip_disp32(target_rva);
    }

    /// Emits `jz rel32` placeholder and returns patch index.
    fn jz_placeholder(&mut self) -> usize {
        self.emit(&[0x0F, 0x84, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    /// Emits `jnz rel32` placeholder and returns patch index.
    fn jnz_placeholder(&mut self) -> usize {
        self.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    /// Emits `jle rel32` placeholder and returns patch index.
    fn jle_placeholder(&mut self) -> usize {
        self.emit(&[0x0F, 0x8E, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    /// Patches a `rel32` jump placeholder to jump to the current code position.
    fn patch_here(&mut self, patch_off: usize) {
        let target = self.code.len() as isize;
        let next = (patch_off + 4) as isize;
        let disp = (target - next) as i32;
        self.code[patch_off..patch_off + 4].copy_from_slice(&disp.to_le_bytes());
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_linux_x86_64_synthetic_pe_exec_end_to_end() {
    use vk_d3d12x::{D3D12XBOX_CHECKED_VERSION, D3d12XboxCreateDeviceParameters, IID_ID3D12_DEVICE};
    use vk_linux_loader::GuestThreadContext;

    const MAGIC_SENTINEL: u64 = 0x1122_3344_5566_7788;
    const XMEM_PATTERN: u64 = 0xCAFE_BABE_1337_C0DE;

    // 1. Declare imports & embedded `.rdata`/`.data` structures.
    let mut builder = SyntheticPeBuilder::new();
    builder
        .add_import("kernelbase.dll", "QueryPerformanceCounter")
        .add_import("kernelbase.dll", "CreateEventW")
        .add_import("kernelbase.dll", "SetEvent")
        .add_import("kernelbase.dll", "WaitForSingleObject")
        .add_import("kernelbase.dll", "CloseHandle")
        .add_import("xmem.dll", "XMemAlloc")
        .add_import("xmem.dll", "XMemFree")
        .add_import("d3d12_x.dll", "D3D12XboxCreateDevice");

    builder.add_rodata("magic", 8, &MAGIC_SENTINEL.to_le_bytes());

    let create_params = D3d12XboxCreateDeviceParameters {
        version: D3D12XBOX_CHECKED_VERSION,
        process_debug_flags: 0,
        graphics_command_queue_ring_size_bytes: 0,
        graphics_scratch_memory_size_bytes: 0,
    };
    let mut params_bytes = Vec::with_capacity(16);
    params_bytes.extend_from_slice(&create_params.version.to_le_bytes());
    params_bytes.extend_from_slice(&create_params.process_debug_flags.to_le_bytes());
    params_bytes.extend_from_slice(&create_params.graphics_command_queue_ring_size_bytes.to_le_bytes());
    params_bytes.extend_from_slice(&create_params.graphics_scratch_memory_size_bytes.to_le_bytes());
    builder.add_rodata("d3d12_params", 8, &params_bytes);

    let mut iid_bytes = Vec::with_capacity(16);
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data1.to_le_bytes());
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data2.to_le_bytes());
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data3.to_le_bytes());
    iid_bytes.extend_from_slice(&IID_ID3D12_DEVICE.data4);
    builder.add_rodata("iid_device", 8, &iid_bytes);

    // Register a DIR64-relocated pointer in `.data` pointing to `magic` in `.rdata`.
    let initial_plan = builder.plan_layout();
    let magic_rva = initial_plan.rodata_rvas["magic"];
    let reloc_ptr_rva = builder.add_relocated_data_ptr("reloc_magic_ptr", magic_rva);

    let plan = builder.plan_layout();
    let iat = |dll: &str, sym: &str| -> u32 { plan.iat_rvas[&(dll.to_string(), sym.to_string())] };
    let params_rva = plan.rodata_rvas["d3d12_params"];
    let iid_rva = plan.rodata_rvas["iid_device"];

    // 2. Assemble native x86-64 Win64 guest entry point.
    let mut asm = Win64Asm::new(plan.text_rva);
    // Prologue: push rbx; push rsi; push rdi; sub rsp, 0x40 (keeps 16-byte stack alignment + 32B shadow space)
    asm.emit(&[0x53, 0x56, 0x57, 0x48, 0x83, 0xEC, 0x40]);
    // xor ebx, ebx (checksum accumulator)
    asm.emit(&[0x31, 0xDB]);

    // --- Step 1 (bit 0 = 0x01): Read gs:[0x30] guest TEB self-pointer ---
    // mov rax, gs:[0x30]; test rax, rax; jz skip_step1; or ebx, 1
    asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00]);
    asm.emit(&[0x48, 0x85, 0xC0]);
    let skip1 = asm.jz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x01]);
    asm.patch_here(skip1);

    // --- Step 2 (bit 1 = 0x02): Verify .reloc DIR64 pointer dereferences MAGIC_SENTINEL ---
    asm.mov_rax_mem_rip(reloc_ptr_rva);
    asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
    asm.emit(&[0x48, 0xB9]); // mov rcx, imm64
    asm.emit(&MAGIC_SENTINEL.to_le_bytes());
    asm.emit(&[0x48, 0x39, 0xC8]); // cmp rax, rcx
    let skip2 = asm.jnz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x02]);
    asm.patch_here(skip2);

    // --- Step 3 (bit 2 = 0x04): kernelbase!QueryPerformanceCounter via IAT ---
    asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20]); // lea rcx, [rsp+0x20]
    asm.call_iat(iat("kernelbase.dll", "QueryPerformanceCounter"));
    asm.emit(&[0x85, 0xC0]); // test eax, eax
    let skip3a = asm.jz_placeholder();
    asm.emit(&[0x48, 0x83, 0x7C, 0x24, 0x20, 0x00]); // cmp qword ptr [rsp+0x20], 0
    let skip3b = asm.jle_placeholder();
    asm.emit(&[0x83, 0xCB, 0x04]);
    asm.patch_here(skip3a);
    asm.patch_here(skip3b);

    // --- Step 4 (bit 3 = 0x08): CreateEventW -> SetEvent -> WaitForSingleObject -> CloseHandle ---
    asm.emit(&[0x31, 0xC9]); // xor ecx, ecx
    asm.emit(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // mov edx, 1 (manual reset)
    asm.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (unsignaled)
    asm.emit(&[0x45, 0x31, 0xC9]); // xor r9d, r9d (unnamed)
    asm.call_iat(iat("kernelbase.dll", "CreateEventW"));
    asm.emit(&[0x48, 0x89, 0xC6]); // mov rsi, rax
    asm.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    let skip4a = asm.jz_placeholder();
    asm.emit(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
    asm.call_iat(iat("kernelbase.dll", "SetEvent"));
    asm.emit(&[0x85, 0xC0]);
    let skip4b = asm.jz_placeholder();
    asm.emit(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
    asm.emit(&[0xBA, 0x88, 0x13, 0x00, 0x00]); // mov edx, 5000 ms
    asm.call_iat(iat("kernelbase.dll", "WaitForSingleObject"));
    asm.emit(&[0x85, 0xC0]); // expect WAIT_OBJECT_0 (0)
    let skip4c = asm.jnz_placeholder();
    asm.emit(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
    asm.call_iat(iat("kernelbase.dll", "CloseHandle"));
    asm.emit(&[0x85, 0xC0]);
    let skip4d = asm.jz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x08]);
    asm.patch_here(skip4a);
    asm.patch_here(skip4b);
    asm.patch_here(skip4c);
    asm.patch_here(skip4d);

    // --- Step 5 (bit 4 = 0x10): xmem!XMemAlloc -> write/read -> xmem!XMemFree ---
    asm.emit(&[0xB9, 0x00, 0x01, 0x00, 0x00]); // mov ecx, 256
    asm.emit(&[0x31, 0xD2]); // xor edx, edx
    asm.call_iat(iat("xmem.dll", "XMemAlloc"));
    asm.emit(&[0x48, 0x89, 0xC6]); // mov rsi, rax
    asm.emit(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    let skip5a = asm.jz_placeholder();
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
    let skip5b = asm.jz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x10]);
    asm.patch_here(skip5a);
    asm.patch_here(skip5b);

    // --- Step 6 (bit 5 = 0x20): d3d12_x!D3D12XboxCreateDevice -> DeviceX::IUnknown::Release ---
    asm.emit(&[0x31, 0xC9]); // xor ecx, ecx (adapter = NULL)
    asm.lea_rdx_rip(params_rva); // rdx = &params
    asm.lea_r8_rip(iid_rva); // r8 = &IID_ID3D12_DEVICE
    asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x28]); // lea r9, [rsp+0x28] (&mut dev_ptr)
    asm.call_iat(iat("d3d12_x.dll", "D3D12XboxCreateDevice"));
    asm.emit(&[0x85, 0xC0]); // S_OK == 0
    let skip6a = asm.jnz_placeholder();
    asm.emit(&[0x48, 0x8B, 0x4C, 0x24, 0x28]); // mov rcx, [rsp+0x28] (DeviceX*)
    asm.emit(&[0x48, 0x85, 0xC9]); // test rcx, rcx
    let skip6b = asm.jz_placeholder();
    asm.emit(&[0x48, 0x8B, 0x01]); // mov rax, [rcx] (vtable*)
    asm.emit(&[0xFF, 0x50, 0x10]); // call qword ptr [rax + 16] (IUnknown::Release, slot 2)
    asm.emit(&[0x85, 0xC0]); // refcount after Release == 0
    let skip6c = asm.jnz_placeholder();
    asm.emit(&[0x83, 0xCB, 0x20]);
    asm.patch_here(skip6a);
    asm.patch_here(skip6b);
    asm.patch_here(skip6c);

    // Epilogue: mov eax, ebx; add rsp, 0x40; pop rdi; pop rsi; pop rbx; ret
    asm.emit(&[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x40, 0x5F, 0x5E, 0x5B, 0xC3]);

    builder.set_text(asm.code, 0);
    let built = builder.build();

    // 3. Map with forced relocation, resolve all imports via LinuxHleResolver, and run natively!
    let resolver = LinuxHleResolver::new();
    let module = MappedPeModule::load(
        &built.bytes,
        &resolver,
        MapOptions {
            force_relocate: true,
            ..MapOptions::default()
        },
    )
    .expect("native PE32+ mapping must succeed");

    assert!(
        module.is_relocated(),
        "module must be relocated away from preferred ImageBase"
    );
    assert_ne!(module.mapped_base() as u64, module.preferred_base());

    let host = HleHostState::new();
    let _guard = host.activate();
    let mut thread_ctx = GuestThreadContext::new(
        module.mapped_base() as u64,
        std::process::id() as u64,
        1,
        module.tls_template(),
        module.tls_zero_fill(),
    );

    // SAFETY: `module` was built in-process from our verified Win64 assembly sequence and
    // mapped with strict W^X protections; `thread_ctx` provides a pinned `GuestTeb`.
    let checksum = unsafe { module.call_entry_point(thread_ctx.teb_mut(), 1) }
        .expect("native Linux x86-64 Win64 entry point execution must succeed");

    assert_eq!(
        checksum, 0x3F,
        "all 6 native guest steps (GS TEB, DIR64 reloc, QPC, NtSync Event, XMem, D3D12-X DeviceX COM) must pass; got {checksum:#x}"
    );
}

#[test]
fn xmem_map_physical_pages_two_va_memfd_aliasing() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let page_bytes = vk_os_pal::PAGE_GRANULARITY;
    // SAFETY: Reserving two disjoint 64 KiB-aligned guest VA placeholders.
    let va1 = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), page_bytes, MEM_RESERVE, PAGE_NOACCESS) };
    // SAFETY: Reserving second disjoint 64 KiB-aligned guest VA placeholder.
    let va2 = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), page_bytes, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!va1.is_null() && !va2.is_null());
    assert_ne!(va1, va2);

    let mut page_ids = [0u64; 1];
    // SAFETY: `page_ids` has capacity for 1 `u64`.
    assert_eq!(unsafe { xmem::XMemAllocatePhysicalPages(1, page_ids.as_mut_ptr()) }, TRUE);
    assert_ne!(page_ids[0], 0);

    // Map the EXACT SAME 64 KiB `memfd_create` physical page at BOTH `va1` and `va2`.
    assert_eq!(
        // SAFETY: `va1` is a live 64 KiB reservation owned by `host` and `page_ids` has length 1.
        unsafe { xmem::XMemMapPhysicalPages(va1, 1, page_ids.as_ptr(), PAGE_READWRITE) },
        TRUE
    );
    assert_eq!(
        // SAFETY: Mapping the same physical page as a second read-only alias at `va2`.
        unsafe { xmem::XMemMapPhysicalPages(va2, 1, page_ids.as_ptr(), PAGE_READONLY) },
        TRUE
    );

    // Write via VA1 and observe immediate kernel-coherent visibility via read-only alias VA2!
    let p1 = va1.cast::<u64>();
    let p2 = va2.cast::<u64>();
    // SAFETY: `va1` is mapped RW and `va2` is mapped RO for 64 KiB over the same physical page.
    unsafe {
        p1.write_volatile(0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(p2.read_volatile(), 0xDEAD_BEEF_CAFE_BABE);
        p1.add(1024).write_volatile(0x0123_4567_89AB_CDEF);
        assert_eq!(p2.add(1024).read_volatile(), 0x0123_4567_89AB_CDEF);
    }

    // SAFETY: Clean unmap and physical page release.
    unsafe {
        assert_eq!(xmem::XMemUnmapPhysicalPages(va1, 1), TRUE);
        assert_eq!(xmem::XMemUnmapPhysicalPages(va2, 1), TRUE);
        assert_eq!(xmem::XMemFreePhysicalPages(1, page_ids.as_ptr()), TRUE);
    }
}

#[test]
fn kernelbase_sync_srwlock_tls_vmem_and_module_lookup() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // VirtualAlloc -> VirtualQuery -> VirtualProtect -> VirtualFree
    // SAFETY: Committing private RW memory.
    let mem = unsafe { kernelbase::VirtualAlloc(ptr::null_mut(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let mut mbi = MemoryBasicInformation::default();
    // SAFETY: `mbi` is valid writable output.
    let queried = unsafe { kernelbase::VirtualQuery(mem, &mut mbi, std::mem::size_of::<MemoryBasicInformation>()) };
    assert_eq!(queried, std::mem::size_of::<MemoryBasicInformation>());
    assert_eq!(mbi.protect, PAGE_READWRITE);
    assert_eq!(mbi.state, MEM_COMMIT);

    let mut old_prot = 0u32;
    // SAFETY: Changing protection on our live region to read-only.
    assert_eq!(unsafe { kernelbase::VirtualProtect(mem, 4096, PAGE_READONLY, &mut old_prot) }, TRUE);
    assert_eq!(old_prot, PAGE_READWRITE);
    // SAFETY: Releasing our live region.
    assert_eq!(unsafe { kernelbase::VirtualFree(mem, 0, MEM_RELEASE) }, TRUE);

    // WaitOnAddress / WakeByAddressAll across threads
    let flag = Arc::new(AtomicU64::new(0));
    let flag_bg = Arc::clone(&flag);
    let waiter = thread::spawn(move || {
        let undesired = 0u64;
        // SAFETY: `flag_bg` and `undesired` are valid 8-byte pointers.
        unsafe {
            kernelbase::WaitOnAddress(
                Arc::as_ptr(&flag_bg).cast::<c_void>(),
                (&undesired as *const u64).cast::<c_void>(),
                8,
                5_000,
            )
        }
    });
    thread::sleep(std::time::Duration::from_millis(10));
    flag.store(42, Ordering::Release);
    kernelbase::WakeByAddressAll(Arc::as_ptr(&flag).cast::<c_void>());
    assert_eq!(waiter.join().unwrap(), TRUE);

    // SRWLock exclusive acquire/release
    let mut lock_word = 0u64;
    // SAFETY: `lock_word` is a valid 8-byte aligned stack `SRWLOCK`.
    unsafe {
        kernelbase::InitializeSRWLock(&mut lock_word);
        kernelbase::AcquireSRWLockExclusive(&mut lock_word);
        assert_eq!(lock_word, 1);
        kernelbase::ReleaseSRWLockExclusive(&mut lock_word);
        assert_eq!(lock_word, 0);
    }

    // WaitForMultipleObjects (wait_all)
    // SAFETY: Creating two unsignaled manual-reset events.
    let ev1 = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
    // SAFETY: Second event.
    let ev2 = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
    assert_eq!(kernelbase::SetEvent(ev1), TRUE);
    assert_eq!(kernelbase::SetEvent(ev2), TRUE);
    let handles = [ev1, ev2];
    // SAFETY: `handles` has 2 valid event handles.
    let wr = unsafe { kernelbase::WaitForMultipleObjects(2, handles.as_ptr(), TRUE, 1_000) };
    assert_eq!(wr, WAIT_OBJECT_0);
    assert_eq!(kernelbase::ResetEvent(ev1), TRUE);
    assert_eq!(kernelbase::CloseHandle(ev1), TRUE);
    assert_eq!(kernelbase::CloseHandle(ev2), TRUE);

    // TLS + LastError
    let slot = kernelbase::TlsAlloc();
    assert_ne!(slot, vk_linux_hle::TLS_OUT_OF_INDEXES);
    assert_eq!(kernelbase::TlsSetValue(slot, 0xABCD as *mut c_void), TRUE);
    assert_eq!(kernelbase::TlsGetValue(slot) as usize, 0xABCD);
    assert_eq!(kernelbase::GetLastError(), ERROR_SUCCESS);
    kernelbase::SetLastError(123);
    assert_eq!(kernelbase::GetLastError(), 123);
    assert_eq!(kernelbase::TlsFree(slot), TRUE);

    // GetModuleHandleW + GetProcAddress
    let mod_name: Vec<u16> = "d3d12_x.dll\0".encode_utf16().collect();
    // SAFETY: Valid NUL-terminated UTF-16LE string.
    let hmod = unsafe { kernelbase::GetModuleHandleW(mod_name.as_ptr()) };
    assert_ne!(hmod, 0);
    // SAFETY: Valid NUL-terminated ASCII symbol name.
    let proc_addr =
        unsafe { kernelbase::GetProcAddress(hmod, c"D3D12XboxCreateDevice".as_ptr().cast::<u8>()) };
    assert_eq!(proc_addr, vk_linux_hle::d3d12_xbox_create_device_addr());
}

#[test]
fn vfs_root_jail_reads_valid_file_and_rejects_path_traversal() {
    let root = std::env::temp_dir().join(format!(
        "leonida-hle-vfs-it-{}",
        std::process::id()
    ));
    let outside = std::env::temp_dir().join(format!(
        "leonida-hle-vfs-outside-{}.txt",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_file(&outside);
    fs::create_dir_all(root.join("data")).unwrap();
    fs::write(root.join("data/config.txt"), b"native-linux-pe32+").unwrap();
    fs::write(&outside, b"secret-outside").unwrap();

    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&outside, root.join("data/escape_link.txt"));
    }

    let host = HleHostState::with_vfs_root(&root).unwrap();
    let _guard = host.activate();

    let to_utf16 = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };

    // Valid jailed read
    let valid_path = to_utf16("D:\\data\\config.txt");
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    let fh = unsafe {
        kernelbase::CreateFileW(
            valid_path.as_ptr(),
            GENERIC_READ,
            0,
            ptr::null(),
            OPEN_EXISTING,
            0,
            0,
        )
    };
    assert_ne!(fh, INVALID_HANDLE_VALUE);
    let mut size = 0i64;
    // SAFETY: Valid output pointer.
    assert_eq!(unsafe { kernelbase::GetFileSizeEx(fh, &mut size) }, TRUE);
    assert_eq!(size, 18);
    let mut buf = [0u8; 32];
    let mut read_len = 0u32;
    assert_eq!(
        // SAFETY: `buf` is writable for `buf.len()` bytes and `read_len` is writable.
        unsafe { kernelbase::ReadFile(fh, buf.as_mut_ptr(), buf.len() as u32, &mut read_len, ptr::null_mut()) },
        TRUE
    );
    assert_eq!(&buf[..read_len as usize], b"native-linux-pe32+");
    assert_eq!(kernelbase::CloseHandle(fh), TRUE);

    // Path traversal & symlink escape attacks MUST be rejected with ERROR_ACCESS_DENIED.
    for attack in [
        "..\\..\\etc\\passwd",
        "data\\..\\..\\etc\\passwd",
        "/etc/passwd",
        "\\\\server\\share\\file",
        "data\\escape_link.txt",
    ] {
        let wide = to_utf16(attack);
        // SAFETY: Valid NUL-terminated UTF-16LE path.
        let h = unsafe {
            kernelbase::CreateFileW(wide.as_ptr(), GENERIC_READ, 0, ptr::null(), OPEN_EXISTING, 0, 0)
        };
        assert_eq!(h, INVALID_HANDLE_VALUE, "attack path '{attack}' must be blocked");
        assert_eq!(kernelbase::GetLastError(), ERROR_ACCESS_DENIED);
    }

    // Write access inside read-only jail must also be rejected.
    // SAFETY: Valid NUL-terminated UTF-16LE path.
    let wh = unsafe {
        kernelbase::CreateFileW(
            valid_path.as_ptr(),
            GENERIC_WRITE,
            0,
            ptr::null(),
            OPEN_EXISTING,
            0,
            0,
        )
    };
    assert_eq!(wh, INVALID_HANDLE_VALUE);
    assert_eq!(kernelbase::GetLastError(), ERROR_ACCESS_DENIED);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_file(&outside);
}

#[test]
fn rejects_malformed_pe_and_rwx_images() {
    assert!(matches!(PeImage::parse(b"not-a-pe"), Err(PeError::Truncated { .. })));

    let mut bad_e_lfanew = vec![0u8; 0x100];
    bad_e_lfanew[0..2].copy_from_slice(b"MZ");
    bad_e_lfanew[0x3C..0x40].copy_from_slice(&0xFFFF_FF00u32.to_le_bytes());
    assert!(PeImage::parse(&bad_e_lfanew).is_err());

    let rwx_pe = SyntheticPeBuilder::new().with_rwx_text(true).build();
    let resolver = LinuxHleResolver::new();
    let res = MappedPeModule::load(&rwx_pe.bytes, &resolver, MapOptions::default());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    assert!(matches!(res, Err(LoadError::RwxSectionRejected { .. })));
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    assert!(matches!(res, Err(LoadError::UnsupportedPlatform(_))));
}

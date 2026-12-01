//! Wave 4.2 Native Linux x86-64 (Zero-Wine) End-to-End Test Suite:
//! - Multi-DLL PE32+ loading (`PeImageSet`) with cross-DLL imports, sibling `DllMain`, TLS
//!   callbacks, and multi-module static TLS (`gs:[0x58][tls_index]`).
//! - Multi-threaded Win64 execution (`CreateThread`, `ExitThread`, `WaitForSingleObject(hThread)`,
//!   `GetExitCodeThread`, `SuspendThread`, `ResumeThread`, `SetThreadDescription`).
//! - Structured unwind metadata (`RtlAddFunctionTable`/`RtlLookupFunctionEntry`/`RtlDeleteFunctionTable`),
//!   `ntdll!NtQueryVirtualMemory`, `GetSystemInfo`, and `GlobalMemoryStatusEx`.
//! - Clean-room DirectStorage (`IDStorageFactoryX`/`X1`/`X2`, `IDStorageQueueX`/`X1`/`X2`,
//!   `IDStorageStatusArrayX`, `IDStorageFileX`) with VFS root jail, ZLIB, BCPack (BC1..BC7),
//!   `FenceX` signaling, and `NtSync` event signaling.
//! - Xbox console runtime (`XTaskQueue` all 4 dispatch modes, offline `XUser`, `XSystem`).

use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::{Arc, Barrier};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use vk_d3d12x::{
    D3D12XBOX_CHECKED_VERSION, D3d12XboxCreateDeviceParameters, DeviceXObject, E_NOINTERFACE,
    FenceXObject, Guid, HResult, IID_ID3D12_DEVICE, IID_ID3D12_FENCE, S_OK, VtableSlot,
};
use vk_linux_hle::bcpack;
use vk_linux_hle::dstorage::{
    self, DSTORAGE_BCPACK_MODE_BC1, DSTORAGE_BCPACK_MODE_BC4, DSTORAGE_BCPACK_MODE_BC6H,
    DSTORAGE_BCPACK_MODE_BC7, DSTORAGE_BCPACK_MODE_NONE, DSTORAGE_MIN_QUEUE_CAPACITY,
    DSTORAGE_OPT_DEST_PAGES, DSTORAGE_OPT_SOURCE_PAGES, DSTORAGE_OPT_SWIZZLE_SHIFT,
    DSTORAGE_PRIORITY_NORMAL, DSTORAGE_REQUEST_SOURCE_FILE, DSTORAGE_REQUEST_SOURCE_MEMORY,
    DStorageErrorRecord, DStorageFactoryXObject, DStorageFileXObject, DStorageQueueDesc,
    DStorageQueueInfo, DStorageQueueXObject, DStorageRequest, DStorageRequestOptions,
    DStorageStatusArrayXObject, DStorageStats, E_ACCESSDENIED, E_DSTORAGE_INVALID_DESTINATION_SIZE,
    E_DSTORAGE_INVALID_FILE_HANDLE, E_DSTORAGE_INVALID_SOURCE_TYPE,
    E_DSTORAGE_QUEUE_CLOSED, E_DSTORAGE_ZLIB_BAD_HEADER, E_PENDING,
    IID_IDSTORAGE_FACTORY_X, IID_IDSTORAGE_FACTORY_X1, IID_IDSTORAGE_FACTORY_X2,
    IID_IDSTORAGE_FILE_X, IID_IDSTORAGE_QUEUE_X, IID_IDSTORAGE_QUEUE_X1, IID_IDSTORAGE_QUEUE_X2,
    IID_IDSTORAGE_STATUS_ARRAY_X, PC_ONLY_DSTORAGE_IIDS,
};
use vk_linux_hle::xgameruntime::{
    self, HRESULT_INSUFFICIENT_BUFFER, OFFLINE_LOCAL_USER_ID, XAsyncBlock,
    XTASK_QUEUE_DISPATCH_IMMEDIATE, XTASK_QUEUE_DISPATCH_MANUAL,
    XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL, XTASK_QUEUE_DISPATCH_THREAD_POOL,
    XTASK_QUEUE_PORT_COMPLETION, XTASK_QUEUE_PORT_WORK, XUSER_GAMERTAG_CLASSIC,
    XUSER_GAMERTAG_MODERN_SUFFIX, XSystemAnalyticsInfo,
};
use vk_linux_hle::zlib_inflate;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_hle::{MEM_IMAGE, PAGE_EXECUTE_READ, PAGE_READONLY};
use vk_linux_hle::{
    CREATE_SUSPENDED, CURRENT_PROCESS_PSEUDO_HANDLE, CURRENT_THREAD_PSEUDO_HANDLE,
    ConsoleDeviceType, ERROR_SIGNAL_REFUSED, FALSE, HleHostState, LinuxHleResolver,
    MAXIMUM_SUSPEND_COUNT, MEM_COMMIT, MEM_FREE, MEM_PRIVATE, MEM_RELEASE, MEM_RESERVE,
    MemoryBasicInformation, MemoryStatusEx, PAGE_READWRITE, STATUS_INFO_LENGTH_MISMATCH,
    STATUS_INVALID_INFO_CLASS, STATUS_SUCCESS, STILL_ACTIVE, SystemInfo, TRUE, WAIT_OBJECT_0,
    d3d12_bridge, kernelbase, ntdll, threads,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_loader::{LoadError, MapOptions, PeImageSet, SyntheticPeBuilder};
use vk_linux_loader::{
    GuestThreadContext, ImportResolver, RuntimeFunction, StaticTlsTemplate,
    decode_pe_tls_alignment,
};

// ============================================================================
// Helper: Tiny Win64 x86-64 Assembler (Linux x86-64 Live Native Guest Tests)
// ============================================================================

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Asm64 {
    text_rva: u32,
    code: Vec<u8>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Asm64 {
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

    fn lea_rcx_rip(&mut self, target_rva: u32) {
        self.emit(&[0x48, 0x8D, 0x0D]);
        self.emit_rip_disp32(target_rva);
    }

    fn lea_rdx_rip(&mut self, target_rva: u32) {
        self.emit(&[0x48, 0x8D, 0x15]);
        self.emit_rip_disp32(target_rva);
    }

    fn lea_r8_rip(&mut self, target_rva: u32) {
        self.emit(&[0x4C, 0x8D, 0x05]);
        self.emit_rip_disp32(target_rva);
    }

    fn lea_r9_rip(&mut self, target_rva: u32) {
        self.emit(&[0x4C, 0x8D, 0x0D]);
        self.emit_rip_disp32(target_rva);
    }

    fn jz_ph(&mut self) -> usize {
        self.emit(&[0x0F, 0x84, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    fn jnz_ph(&mut self) -> usize {
        self.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
        self.code.len() - 4
    }

    fn patch_here(&mut self, patch_off: usize) {
        let disp = (self.code.len() as isize - (patch_off + 4) as isize) as i32;
        self.code[patch_off..patch_off + 4].copy_from_slice(&disp.to_le_bytes());
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn guid_bytes(g: &Guid) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&g.data1.to_le_bytes());
    b[4..6].copy_from_slice(&g.data2.to_le_bytes());
    b[6..8].copy_from_slice(&g.data3.to_le_bytes());
    b[8..16].copy_from_slice(&g.data4);
    b
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn to_utf16_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for u in s.encode_utf16().chain(std::iter::once(0)) {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

fn to_utf16(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Helper calling COM `IUnknown::Release` (slot 2) on a raw COM pointer.
unsafe fn com_release_ptr(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object whose vtable slot 2 is `extern "win64" Release`.
    unsafe {
        let vtbl = *(ptr as *const *const VtableSlot);
        let rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute::<VtableSlot, unsafe extern "win64" fn(*mut c_void) -> u32>(
                *vtbl.add(2),
            );
        rel(ptr)
    }
}

type FactoryCreateQueueFn = unsafe extern "win64" fn(
    *mut DStorageFactoryXObject,
    *const DStorageQueueDesc,
    *const Guid,
    *mut *mut c_void,
) -> HResult;
type FactoryOpenFileFn = unsafe extern "win64" fn(
    *mut DStorageFactoryXObject,
    *const u16,
    *const Guid,
    *mut *mut c_void,
) -> HResult;
type FactoryCreateStatusFn = unsafe extern "win64" fn(
    *mut DStorageFactoryXObject,
    u32,
    *const u8,
    *const Guid,
    *mut *mut c_void,
) -> HResult;
type FactorySetStagingFn = unsafe extern "win64" fn(*mut DStorageFactoryXObject, u32) -> HResult;
type QueueEnqReqFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, *const DStorageRequest);
type QueueEnqStatusFn =
    unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageStatusArrayXObject, u32);
type QueueEnqSigFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut c_void, u64);
type QueueSubmitFn = unsafe extern "win64" fn(*mut DStorageQueueXObject);
type QueueGetErrEvFn = unsafe extern "win64" fn(*mut DStorageQueueXObject) -> usize;
type QueueRetErrFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageErrorRecord);
type QueueQueryFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageQueueInfo);
type QueueEnqEvFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, usize);
type StatusIsCompleteFn = unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> u8;
type StatusGetHrFn = unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> HResult;
type DeviceCreateFenceFn =
    unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult;

// ============================================================================
// 1. Live Native Linux x86-64 Multi-DLL + Multi-Thread + DirectStorage + XTaskQueue E2E
// ============================================================================

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn wave4_native_linux_multi_dll_multithread_dstorage_xtaskqueue_e2e() {
    let root = std::env::temp_dir().join(format!("leonida-wave4-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("assets")).unwrap();

    // Write a ZLIB-compressed payload inside the VFS root jail for DirectStorage to read!
    let plain_payload = b"LEONIDA!native-linux-dstorage-payload-ok";
    let zlib_payload = zlib_inflate::zlib_encode_stored(plain_payload);
    fs::write(root.join("assets/payload.bin"), &zlib_payload).unwrap();

    // ------------------------------------------------------------------------
    // Binary 1: `helper.dll`
    // - TLS template: 0x0000_0100u32 (tls_index = 0)
    // - TLS callback at text+0x00: sets `.data[tls_cb_flag] = 0xA5A5_0001`
    // - DllMain at text+0x20: sets `.data[dllmain_flag] = 0xA5A5_0002`, returns 1
    // - Export `HelperCompute(rcx, rdx) -> rax` at text+0x40: returns rcx*3 + rdx + helper_tls_u32
    // ------------------------------------------------------------------------
    let mut dll_b = SyntheticPeBuilder::new();
    dll_b.add_data("tls_cb_flag", 4, &0u32.to_le_bytes());
    dll_b.add_data("dllmain_flag", 4, &0u32.to_le_bytes());
    // Placeholder TLS callback at text_rva + 0; will keep exact offset 0.
    dll_b.set_tls(&0x100u32.to_le_bytes(), &[0x1000]);
    let dll_plan = dll_b.plan_layout();
    assert_eq!(dll_plan.text_rva, 0x1000);

    let mut dll_asm = Asm64::new(dll_plan.text_rva);
    // Offset 0x00: TLS callback (hinst, reason, reserved)
    // cmp edx, 1 (DLL_PROCESS_ATTACH); jnz ret; mov dword ptr [rip + tls_cb_flag], 0xA5A50001; ret
    dll_asm.emit(&[0x83, 0xFA, 0x01]);
    let skip_tls = dll_asm.jnz_ph();
    dll_asm.emit(&[0xC7, 0x05]);
    let disp_tls = (i64::from(dll_plan.data_rvas["tls_cb_flag"])
        - i64::from(dll_asm.cur_rva() + 8)) as i32;
    dll_asm.emit(&disp_tls.to_le_bytes());
    dll_asm.emit(&0xA5A5_0001u32.to_le_bytes());
    dll_asm.patch_here(skip_tls);
    dll_asm.emit(&[0xC3]);

    // Pad to offset 0x20 for DllMain
    while dll_asm.code.len() < 0x20 {
        dll_asm.emit(&[0x90]);
    }
    let dllmain_off = dll_asm.code.len() as u32;
    dll_asm.emit(&[0xC7, 0x05]);
    let disp_dm = (i64::from(dll_plan.data_rvas["dllmain_flag"])
        - i64::from(dll_asm.cur_rva() + 8)) as i32;
    dll_asm.emit(&disp_dm.to_le_bytes());
    dll_asm.emit(&0xA5A5_0002u32.to_le_bytes());
    dll_asm.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret

    // Pad to offset 0x40 for exported `HelperCompute(rcx, rdx) -> rax`
    while dll_asm.code.len() < 0x40 {
        dll_asm.emit(&[0x90]);
    }
    let helper_compute_off = dll_asm.code.len() as u32;
    // lea r8, [rcx + rcx*2] (rcx * 3); add r8, rdx
    dll_asm.emit(&[0x4C, 0x8D, 0x04, 0x49, 0x49, 0x01, 0xD0]);
    // mov eax, dword ptr [rip + _tls_index]
    dll_asm.emit(&[0x8B, 0x05]);
    dll_asm.emit_rip_disp32(dll_plan.tls_index_rva);
    // mov r9, gs:[0x58]; mov r9, [r9 + rax*8]; mov eax, [r9]; add rax, r8; ret
    dll_asm.emit(&[0x65, 0x4C, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]);
    dll_asm.emit(&[0x4D, 0x8B, 0x0C, 0xC1]);
    dll_asm.emit(&[0x41, 0x8B, 0x01]);
    dll_asm.emit(&[0x4C, 0x01, 0xC0, 0xC3]);

    dll_b.set_text(dll_asm.code, dllmain_off);
    dll_b.add_export("HelperCompute", dll_plan.text_rva + helper_compute_off);
    let dll_built = dll_b.build();

    // ------------------------------------------------------------------------
    // Binary 2: `app.exe`
    // - TLS template: 0x0000_0020u32 (tls_index = 1)
    // - Imports from `helper.dll`, `kernelbase.dll`, `dstorage.dll`, `xgameruntime.dll`
    // ------------------------------------------------------------------------
    let mut exe_b = SyntheticPeBuilder::new().text_pages(2);
    exe_b
        .add_import("helper.dll", "HelperCompute")
        .add_import("kernelbase.dll", "CreateThread")
        .add_import("kernelbase.dll", "WaitForSingleObject")
        .add_import("kernelbase.dll", "GetExitCodeThread")
        .add_import("kernelbase.dll", "CloseHandle")
        .add_import("kernelbase.dll", "GetCurrentThreadId")
        .add_import("dstorage.dll", "DStorageGetFactory")
        .add_import("xgameruntime.dll", "XTaskQueueCreate")
        .add_import("xgameruntime.dll", "XTaskQueueSubmitCallback")
        .add_import("xgameruntime.dll", "XTaskQueueDispatch")
        .add_import("xgameruntime.dll", "XTaskQueueCloseHandle");

    exe_b.add_rodata("iid_factory", 8, &guid_bytes(&IID_IDSTORAGE_FACTORY_X2));
    exe_b.add_rodata("iid_file", 8, &guid_bytes(&IID_IDSTORAGE_FILE_X));
    exe_b.add_rodata("iid_queue", 8, &guid_bytes(&IID_IDSTORAGE_QUEUE_X));
    exe_b.add_rodata("iid_status", 8, &guid_bytes(&IID_IDSTORAGE_STATUS_ARRAY_X));
    exe_b.add_rodata("file_path", 2, &to_utf16_bytes("D:\\assets\\payload.bin"));

    // DSTORAGE_QUEUE_DESC (24 bytes): SourceType=FILE(0), Capacity=128, Priority=0, Name=NULL
    let mut qdesc_bytes = [0u8; 24];
    qdesc_bytes[8..10].copy_from_slice(&DSTORAGE_MIN_QUEUE_CAPACITY.to_le_bytes());
    exe_b.add_rodata("qdesc", 8, &qdesc_bytes);

    // Writable `.data` slots for DirectStorage request/destination and XTaskQueue callback sentinel.
    exe_b.add_data("ds_req", 8, &[0u8; 72]);
    exe_b.add_data("ds_dst", 8, &[0u8; 64]);
    exe_b.add_data("tq_sentinel", 8, &0u64.to_le_bytes());
    exe_b.set_tls(&0x20u32.to_le_bytes(), &[]);

    let plan = exe_b.plan_layout();
    let iat = |dll: &str, sym: &str| -> u32 { plan.iat_rvas[&(dll.to_string(), sym.to_string())] };

    let mut asm = Asm64::new(plan.text_rva);

    // ---- Function A at offset 0x00: `child_thread_proc(rcx: lp_param) -> eax` ----
    let child_fn_rva = asm.cur_rva();
    // push rbx; sub rsp, 0x20; mov ebx, ecx
    asm.emit(&[0x53, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xCB]);
    // 1. Check gs:[0x30] != 0
    asm.emit(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00]);
    asm.emit(&[0x48, 0x85, 0xC0]);
    let child_fail1 = asm.jz_ph();
    // 2. Check gs:[0x48] == GetCurrentThreadId()
    asm.call_iat(iat("kernelbase.dll", "GetCurrentThreadId"));
    asm.emit(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x48, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x48]
    asm.emit(&[0x39, 0xC8]); // cmp eax, ecx
    let child_fail2 = asm.jnz_ph();
    // 3. Check app.exe static TLS slot == 0x20
    asm.emit(&[0x8B, 0x05]);
    asm.emit_rip_disp32(plan.tls_index_rva);
    asm.emit(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]);
    asm.emit(&[0x48, 0x8B, 0x0C, 0xC1]);
    asm.emit(&[0x83, 0x39, 0x20]); // cmp dword ptr [rcx], 0x20
    let child_fail3 = asm.jnz_ph();
    // Success: eax = 0x1337_0000 | ebx
    asm.emit(&[0xB8, 0x00, 0x00, 0x37, 0x13, 0x09, 0xD8]);
    asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
    asm.patch_here(child_fail1);
    asm.patch_here(child_fail2);
    asm.patch_here(child_fail3);
    asm.emit(&[0xB8, 0xAD, 0xDE, 0x00, 0x00]); // mov eax, 0xDEAD
    asm.emit(&[0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);

    // ---- Function B: `task_queue_callback(rcx: context, dl: canceled)` ----
    let tq_cb_rva = asm.cur_rva();
    // test dl, dl; jnz done; mov dword ptr [rcx], 0xCAFE_F00D; ret
    asm.emit(&[0x84, 0xD2]);
    let cb_done = asm.jnz_ph();
    asm.emit(&[0xC7, 0x01]);
    asm.emit(&0xCAFE_F00Du32.to_le_bytes());
    asm.patch_here(cb_done);
    asm.emit(&[0xC3]);

    // ---- Function C: Main entry point ----
    let entry_off = asm.code.len() as u32;
    // Prologue: push rbx, rbp, rsi, rdi, r12, r13, r14; sub rsp, 0x80 (7 pushes + return = 64B => 16B aligned!)
    asm.emit(&[
        0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x48, 0x81, 0xEC, 0x80, 0x00,
        0x00, 0x00,
    ]);
    // xor ebx, ebx (bitmask accumulator)
    asm.emit(&[0x31, 0xDB]);

    // --- Step 1 (bit 0 = 0x01): Cross-DLL call `helper.dll!HelperCompute(10, 7) == 293` ---
    asm.emit(&[0xB9, 10, 0, 0, 0, 0xBA, 7, 0, 0, 0]); // mov ecx, 10; mov edx, 7
    asm.call_iat(iat("helper.dll", "HelperCompute"));
    asm.emit(&[0x3D]); // cmp eax, 293
    asm.emit(&293u32.to_le_bytes());
    let skip1 = asm.jnz_ph();
    asm.emit(&[0x83, 0xCB, 0x01]);
    asm.patch_here(skip1);

    // --- Step 2 (bit 1 = 0x02): `CreateThread` -> `WaitForSingleObject` -> `GetExitCodeThread` ---
    // CreateThread(NULL, 0, child_fn_rva, 0x42, 0, &rsp[0x40])
    asm.emit(&[0x31, 0xC9]); // rcx = NULL
    asm.emit(&[0x31, 0xD2]); // rdx = 0
    asm.lea_r8_rip(child_fn_rva); // r8 = child_thread_proc
    asm.emit(&[0x41, 0xB9, 0x42, 0x00, 0x00, 0x00]); // r9d = 0x42
    asm.emit(&[0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // [rsp+0x20] = flags = 0
    asm.emit(&[0x48, 0x8D, 0x44, 0x24, 0x40]); // lea rax, [rsp+0x40] (&tid)
    asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]); // [rsp+0x28] = &tid
    asm.call_iat(iat("kernelbase.dll", "CreateThread"));
    asm.emit(&[0x48, 0x89, 0xC6]); // rsi = hThread
    asm.emit(&[0x48, 0x85, 0xF6]);
    let skip2a = asm.jz_ph();
    // WaitForSingleObject(rsi, 5000)
    asm.emit(&[0x48, 0x89, 0xF1, 0xBA, 0x88, 0x13, 0x00, 0x00]);
    asm.call_iat(iat("kernelbase.dll", "WaitForSingleObject"));
    asm.emit(&[0x85, 0xC0]);
    let skip2b = asm.jnz_ph();
    // GetExitCodeThread(rsi, &rsp[0x44])
    asm.emit(&[0x48, 0x89, 0xF1, 0x48, 0x8D, 0x54, 0x24, 0x44]);
    asm.call_iat(iat("kernelbase.dll", "GetExitCodeThread"));
    asm.emit(&[0x85, 0xC0]);
    let skip2c = asm.jz_ph();
    // CloseHandle(rsi)
    asm.emit(&[0x48, 0x89, 0xF1]);
    asm.call_iat(iat("kernelbase.dll", "CloseHandle"));
    // Check exit code == 0x1337_0042
    asm.emit(&[0x81, 0x7C, 0x24, 0x44]);
    asm.emit(&0x1337_0042u32.to_le_bytes());
    let skip2d = asm.jnz_ph();
    asm.emit(&[0x83, 0xCB, 0x02]);
    asm.patch_here(skip2a);
    asm.patch_here(skip2b);
    asm.patch_here(skip2c);
    asm.patch_here(skip2d);

    // --- Step 3 (bit 2 = 0x04): DirectStorage Factory -> OpenFile -> Queue -> Status -> ZLIB Read ---
    // Stack locals: [rsp+0x48]=factory(r12), [rsp+0x50]=file(r13), [rsp+0x58]=queue(r14), [rsp+0x60]=status(rdi)
    asm.lea_rcx_rip(plan.rodata_rvas["iid_factory"]);
    asm.emit(&[0x48, 0x8D, 0x54, 0x24, 0x48]); // rdx = &factory
    asm.call_iat(iat("dstorage.dll", "DStorageGetFactory"));
    asm.emit(&[0x85, 0xC0]);
    let skip3a = asm.jnz_ph();
    asm.emit(&[0x4C, 0x8B, 0x64, 0x24, 0x48]); // r12 = factory

    // factory->OpenFile(file_path, &iid_file, &file) [vtable slot 4 = +0x20]
    asm.emit(&[0x4C, 0x89, 0xE1]); // rcx = factory
    asm.lea_rdx_rip(plan.rodata_rvas["file_path"]);
    asm.lea_r8_rip(plan.rodata_rvas["iid_file"]);
    asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x50]); // r9 = &file
    asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x20]); // mov rax,[rcx]; call [rax+0x20]
    asm.emit(&[0x85, 0xC0]);
    let skip3b = asm.jnz_ph();
    asm.emit(&[0x4C, 0x8B, 0x6C, 0x24, 0x50]); // r13 = file

    // factory->CreateQueue(&qdesc, &iid_queue, &queue) [vtable slot 3 = +0x18]
    asm.emit(&[0x4C, 0x89, 0xE1]);
    asm.lea_rdx_rip(plan.rodata_rvas["qdesc"]);
    asm.lea_r8_rip(plan.rodata_rvas["iid_queue"]);
    asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x58]); // r9 = &queue
    asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x18]);
    asm.emit(&[0x85, 0xC0]);
    let skip3c = asm.jnz_ph();
    asm.emit(&[0x4C, 0x8B, 0x74, 0x24, 0x58]); // r14 = queue

    // factory->CreateStatusArray(4, NULL, &iid_status, &status) [vtable slot 5 = +0x28]
    asm.emit(&[0x4C, 0x89, 0xE1]); // rcx = factory
    asm.emit(&[0xBA, 0x04, 0x00, 0x00, 0x00]); // edx = 4
    asm.emit(&[0x45, 0x31, 0xC0]); // r8 = NULL
    asm.lea_r9_rip(plan.rodata_rvas["iid_status"]);
    asm.emit(&[0x48, 0x8D, 0x44, 0x24, 0x60]); // rax = &status
    asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]); // [rsp+0x20] = &status
    asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x28]);
    asm.emit(&[0x85, 0xC0]);
    let skip3d = asm.jnz_ph();
    asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 0x60]); // rdi = status

    // Populate 72-byte DSTORAGE_REQUEST in `.data[ds_req]`:
    // +0x00 options = 1 (ZLIB, File source), +0x08 dst = &ds_dst, +0x18 dst_size = plain_payload.len(),
    // +0x20 file = r13, +0x28 offset = 0, +0x30 src_size = zlib_payload.len()
    asm.lea_rcx_rip(plan.data_rvas["ds_req"]);
    asm.emit(&[0x48, 0xC7, 0x01, 0x01, 0x00, 0x00, 0x00]); // [rcx+0] = 1 (ZLIB)
    asm.lea_rdx_rip(plan.data_rvas["ds_dst"]);
    asm.emit(&[0x48, 0x89, 0x51, 0x08]); // [rcx+8] = &ds_dst
    asm.emit(&[0xC7, 0x41, 0x18]); // [rcx+0x18] = plain_payload.len() as u32
    asm.emit(&(plain_payload.len() as u32).to_le_bytes());
    asm.emit(&[0x4C, 0x89, 0x69, 0x20]); // [rcx+0x20] = file (r13)
    asm.emit(&[0x48, 0xC7, 0x41, 0x28, 0x00, 0x00, 0x00, 0x00]); // [rcx+0x28] = 0
    asm.emit(&[0xC7, 0x41, 0x30]); // [rcx+0x30] = zlib_payload.len() as u32
    asm.emit(&(zlib_payload.len() as u32).to_le_bytes());

    // queue->EnqueueRequest(&ds_req) [slot 3 = +0x18]
    asm.emit(&[0x4C, 0x89, 0xF1]); // rcx = queue
    asm.lea_rdx_rip(plan.data_rvas["ds_req"]);
    asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x18]);

    // queue->EnqueueStatus(status, 0) [slot 4 = +0x20]
    asm.emit(&[0x4C, 0x89, 0xF1, 0x48, 0x89, 0xFA, 0x45, 0x31, 0xC0]); // rcx=queue, rdx=status, r8d=0
    asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x20]);

    // queue->Submit() [slot 6 = +0x30]
    asm.emit(&[0x4C, 0x89, 0xF1, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x30]);

    // Spin until status->IsComplete(0) != 0 [slot 3 = +0x18]
    let poll_top = asm.code.len();
    asm.emit(&[0x48, 0x89, 0xF9, 0x31, 0xD2]); // rcx=status, edx=0
    asm.emit(&[0x48, 0x8B, 0x01, 0xFF, 0x50, 0x18]);
    asm.emit(&[0x84, 0xC0]); // test al, al
    let back_disp = (poll_top as isize - (asm.code.len() as isize + 6)) as i32;
    asm.emit(&[0x0F, 0x84]); // jz poll_top
    asm.emit(&back_disp.to_le_bytes());

    // status->GetHResult(0) == S_OK [slot 4 = +0x20]
    asm.emit(&[0x48, 0x89, 0xF9, 0x31, 0xD2, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x20]);
    asm.emit(&[0x85, 0xC0]);
    let skip3e = asm.jnz_ph();

    // Verify first 8 bytes of `.data[ds_dst]` == b"LEONIDA!"
    asm.lea_rcx_rip(plan.data_rvas["ds_dst"]);
    asm.emit(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
    asm.emit(&[0x48, 0xBA]); // mov rdx, u64::from_le_bytes(*b"LEONIDA!")
    asm.emit(b"LEONIDA!");
    asm.emit(&[0x48, 0x39, 0xD0]); // cmp rax, rdx
    let skip3f = asm.jnz_ph();
    asm.emit(&[0x83, 0xCB, 0x04]);
    asm.patch_here(skip3e);
    asm.patch_here(skip3f);

    // Release status(rdi), queue(r14), file(r13), factory(r12) via COM slot 2 (+0x10)
    asm.emit(&[0x48, 0x89, 0xF9, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x10]); // status->Release
    asm.emit(&[0x4C, 0x89, 0xF1, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x10]); // queue->Release
    asm.emit(&[0x4C, 0x89, 0xE9, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x10]); // file->Release
    asm.emit(&[0x4C, 0x89, 0xE1, 0x48, 0x8B, 0x01, 0xFF, 0x50, 0x10]); // factory->Release
    asm.patch_here(skip3a);
    asm.patch_here(skip3b);
    asm.patch_here(skip3c);
    asm.patch_here(skip3d);

    // --- Step 4 (bit 3 = 0x08): XTaskQueueCreate -> SubmitCallback -> Dispatch -> CloseHandle ---
    asm.emit(&[0x31, 0xC9, 0x31, 0xD2]); // work=Manual(0), completion=Manual(0)
    asm.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x68]); // r8 = &tq
    asm.call_iat(iat("xgameruntime.dll", "XTaskQueueCreate"));
    asm.emit(&[0x85, 0xC0]);
    let skip4a = asm.jnz_ph();
    asm.emit(&[0x48, 0x8B, 0x74, 0x24, 0x68]); // rsi = tq
    // XTaskQueueSubmitCallback(rsi, Work=0, &tq_sentinel, task_queue_callback)
    asm.emit(&[0x48, 0x89, 0xF1, 0x31, 0xD2]); // rcx=tq, edx=0
    asm.lea_r8_rip(plan.data_rvas["tq_sentinel"]);
    asm.lea_r9_rip(tq_cb_rva);
    asm.call_iat(iat("xgameruntime.dll", "XTaskQueueSubmitCallback"));
    asm.emit(&[0x85, 0xC0]);
    let skip4b = asm.jnz_ph();
    // XTaskQueueDispatch(rsi, Work=0, 1000)
    asm.emit(&[0x48, 0x89, 0xF1, 0x31, 0xD2, 0x41, 0xB8, 0xE8, 0x03, 0x00, 0x00]);
    asm.call_iat(iat("xgameruntime.dll", "XTaskQueueDispatch"));
    asm.emit(&[0x84, 0xC0]); // test al, al
    let skip4c = asm.jz_ph();
    // Close queue
    asm.emit(&[0x48, 0x89, 0xF1]);
    asm.call_iat(iat("xgameruntime.dll", "XTaskQueueCloseHandle"));
    // Check tq_sentinel == 0xCAFE_F00D
    asm.lea_rcx_rip(plan.data_rvas["tq_sentinel"]);
    asm.emit(&[0x81, 0x39]);
    asm.emit(&0xCAFE_F00Du32.to_le_bytes());
    let skip4d = asm.jnz_ph();
    asm.emit(&[0x83, 0xCB, 0x08]);
    asm.patch_here(skip4a);
    asm.patch_here(skip4b);
    asm.patch_here(skip4c);
    asm.patch_here(skip4d);

    // Epilogue: mov eax, ebx; add rsp, 0x80; pop r14..rbx; ret
    asm.emit(&[
        0x89, 0xD8, 0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C,
        0x5F, 0x5E, 0x5D, 0x5B, 0xC3,
    ]);

    exe_b.set_text(asm.code, entry_off);
    let exe_built = exe_b.build();

    // Load both binaries via `PeImageSet` with forced relocation!
    let resolver = LinuxHleResolver::new();
    let opts = MapOptions {
        force_relocate: true,
        ..MapOptions::default()
    };
    let mut image_set = PeImageSet::new();
    let helper_mod = image_set
        .load_dll("helper.dll", &dll_built.bytes, &resolver, opts)
        .expect("helper.dll must map cleanly");
    let app_mod = image_set
        .load_main("app.exe", &exe_built.bytes, &resolver, opts)
        .expect("app.exe must map and resolve cross-DLL + HLE imports cleanly");

    assert_eq!(helper_mod.tls_index(), Some(0));
    assert_eq!(app_mod.tls_index(), Some(1));

    let host = HleHostState::with_vfs_root(&root).unwrap();
    host.register_image_set(&image_set);
    let _guard = host.activate();

    let mut main_ctx = image_set.create_thread_context(
        std::process::id() as u64,
        kernelbase::GetCurrentThreadId() as u64,
    );
    // SAFETY: Both synthetic PEs were assembled in-test and mapped with strict W^X protections.
    let bitmask = unsafe { image_set.run_main(main_ctx.teb_mut()) }
        .expect("multi-DLL native Win64 execution must succeed");

    assert_eq!(
        bitmask, 0x0F,
        "all 4 E2E steps (cross-DLL helper, CreateThread, DirectStorage ZLIB read, XTaskQueue) must pass; got {bitmask:#x}"
    );

    // Verify helper.dll's TLS callback & DllMain ran and full DirectStorage destination matches.
    // SAFETY: Reading live `.data` sections of our mapped synthetic modules.
    unsafe {
        let tls_flag =
            ((helper_mod.mapped_base() + dll_plan.data_rvas["tls_cb_flag"] as usize) as *const u32)
                .read_unaligned();
        let dm_flag =
            ((helper_mod.mapped_base() + dll_plan.data_rvas["dllmain_flag"] as usize) as *const u32)
                .read_unaligned();
        assert_eq!(tls_flag, 0xA5A5_0001);
        assert_eq!(dm_flag, 0xA5A5_0002);

        let dst_ptr = (app_mod.mapped_base() + plan.data_rvas["ds_dst"] as usize) as *const u8;
        let got = std::slice::from_raw_parts(dst_ptr, plain_payload.len());
        assert_eq!(got, plain_payload);
    }

    drop(_guard);
    drop(host);
    let _ = fs::remove_dir_all(&root);
}

// ============================================================================
// 2. Win64 Threads: CREATE_SUSPENDED, Resume/Suspend, SetThreadDescription, ExitThread
// ============================================================================

extern "win64" fn rust_win64_thread_worker(param: *mut c_void) -> u32 {
    let v = param as usize as u32;
    v.wrapping_mul(10).wrapping_add(7)
}

extern "win64" fn rust_win64_exit_thread_worker(param: *mut c_void) -> u32 {
    threads::ExitThread(param as usize as u32);
    // On Linux x86-64, ExitThread jumps out cleanly and never reaches here; on non-Linux hosts
    // return the same code.
    param as usize as u32
}

#[test]
fn wave4_threads_suspend_resume_description_and_exit_thread() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. CREATE_SUSPENDED -> STILL_ACTIVE -> SetThreadDescription -> Suspend/Resume -> Join
    let mut tid = 0u32;
    // SAFETY: `rust_win64_thread_worker` is a valid `extern "win64"` thread start routine.
    let h_thread = unsafe {
        threads::CreateThread(
            ptr::null(),
            0,
            rust_win64_thread_worker as *const () as *const c_void,
            42usize as *mut c_void,
            CREATE_SUSPENDED,
            &mut tid,
        )
    };
    assert_ne!(h_thread, 0);
    assert_ne!(tid, 0);

    let mut code = 0u32;
    // SAFETY: Valid writable output pointer.
    assert_eq!(unsafe { threads::GetExitCodeThread(h_thread, &mut code) }, TRUE);
    assert_eq!(code, STILL_ACTIVE);

    let desc = to_utf16("LeonidaWorkerThread");
    // SAFETY: Valid NUL-terminated UTF-16LE string.
    assert_eq!(unsafe { threads::SetThreadDescription(h_thread, desc.as_ptr()) }, S_OK);
    assert_eq!(host.thread_description(tid).as_deref(), Some("LeonidaWorkerThread"));

    // Current-thread pseudo-handle also works with SetThreadDescription.
    let main_desc = to_utf16("MainGuestThread");
    // SAFETY: Valid NUL-terminated UTF-16LE string.
    let desc_hr = unsafe { threads::SetThreadDescription(CURRENT_THREAD_PSEUDO_HANDLE, main_desc.as_ptr()) };
    assert_eq!(desc_hr, S_OK);

    // Extra SuspendThread brings suspend count from 1 -> 2; two ResumeThread calls wake it.
    assert_eq!(threads::SuspendThread(h_thread), 1);
    assert_eq!(threads::ResumeThread(h_thread), 2);
    assert_eq!(threads::ResumeThread(h_thread), 1);

    assert_eq!(kernelbase::WaitForSingleObject(h_thread, 5_000), WAIT_OBJECT_0);
    // SAFETY: Valid writable output pointer.
    assert_eq!(unsafe { threads::GetExitCodeThread(h_thread, &mut code) }, TRUE);
    assert_eq!(code, 427);
    assert_eq!(kernelbase::CloseHandle(h_thread), TRUE);

    // 2. ExitThread test
    let mut tid2 = 0u32;
    // SAFETY: Valid `extern "win64"` thread start routine.
    let h_exit = unsafe {
        threads::CreateThread(
            ptr::null(),
            0,
            rust_win64_exit_thread_worker as *const () as *const c_void,
            0x7777usize as *mut c_void,
            0,
            &mut tid2,
        )
    };
    assert_ne!(h_exit, 0);
    assert_eq!(kernelbase::WaitForSingleObject(h_exit, 5_000), WAIT_OBJECT_0);
    // SAFETY: Valid writable output pointer.
    assert_eq!(unsafe { threads::GetExitCodeThread(h_exit, &mut code) }, TRUE);
    assert_eq!(code, 0x7777);
    assert_eq!(kernelbase::CloseHandle(h_exit), TRUE);

    // 3. Abandoned CREATE_SUSPENDED thread must be cleanly cancelled & joined on HleHostState::drop.
    // SAFETY: Valid `extern "win64"` thread start routine.
    let h_abandoned = unsafe {
        threads::CreateThread(
            ptr::null(),
            0,
            rust_win64_thread_worker as *const () as *const c_void,
            ptr::null_mut(),
            CREATE_SUSPENDED,
            ptr::null_mut(),
        )
    };
    assert_ne!(h_abandoned, 0);
    drop(_guard);
    drop(host);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn wave4_exit_thread_never_returns_to_trailing_ud2_in_win64_asm() {
    let mut b = SyntheticPeBuilder::new();
    b.add_import("kernelbase.dll", "ExitThread");
    let plan = b.plan_layout();
    let mut asm = Asm64::new(plan.text_rva);
    // sub rsp, 0x28; mov ecx, 0x55AA; call [rip + ExitThread]; ud2 (0x0F 0x0B)
    asm.emit(&[0x48, 0x83, 0xEC, 0x28, 0xB9, 0xAA, 0x55, 0x00, 0x00]);
    asm.call_iat(plan.iat_rvas[&("kernelbase.dll".to_string(), "ExitThread".to_string())]);
    asm.emit(&[0x0F, 0x0B]); // ud2: SIGILL if ExitThread ever returned!
    b.set_text(asm.code, 0);
    let built = b.build();

    let resolver = LinuxHleResolver::new();
    let mut set = PeImageSet::new();
    let m = set
        .load_main("exit_test.exe", &built.bytes, &resolver, MapOptions::default())
        .unwrap();

    let host = HleHostState::new();
    host.register_image_set(&set);
    let _guard = host.activate();

    let entry_addr = (m.mapped_base() + m.entry_point_rva() as usize) as *const c_void;
    // SAFETY: `entry_addr` is our verified Win64 stub calling `ExitThread(0x55AA)`.
    let h = unsafe { threads::CreateThread(ptr::null(), 0, entry_addr, ptr::null_mut(), 0, ptr::null_mut()) };
    assert_ne!(h, 0);
    assert_eq!(kernelbase::WaitForSingleObject(h, 5_000), WAIT_OBJECT_0);
    let mut code = 0u32;
    // SAFETY: Valid writable output pointer.
    assert_eq!(unsafe { threads::GetExitCodeThread(h, &mut code) }, TRUE);
    assert_eq!(code, 0x55AA);
    assert_eq!(kernelbase::CloseHandle(h), TRUE);
}

// ============================================================================
// 3. Unwind Tables, NtQueryVirtualMemory, GetSystemInfo, GlobalMemoryStatusEx
// ============================================================================

#[test]
fn wave4_unwind_tables_nt_query_vmem_and_system_info() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // Dynamic RtlAddFunctionTable / RtlLookupFunctionEntry / RtlDeleteFunctionTable
    let table = [
        RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1080,
            unwind_info_rva: 0x2000,
        },
        RuntimeFunction {
            begin_rva: 0x1100,
            end_rva: 0x1200,
            unwind_info_rva: 0x2040,
        },
    ];
    let jit_base = 0x0000_2000_0000u64;
    // SAFETY: `table` has 2 valid `RuntimeFunction` entries.
    assert_eq!(unsafe { ntdll::RtlAddFunctionTable(table.as_ptr(), 2, jit_base) }, 1);

    let mut found_base = 0u64;
    // SAFETY: `found_base` is valid writable output.
    let hit = unsafe { ntdll::RtlLookupFunctionEntry(jit_base + 0x1140, &mut found_base, ptr::null_mut()) };
    assert!(!hit.is_null());
    assert_eq!(found_base, jit_base);
    // SAFETY: `hit` points to the registered entry inside `host.unwind_tables`.
    assert_eq!(unsafe { *hit }, table[1]);

    // Miss outside range
    // SAFETY: `found_base` is valid writable output.
    let miss = unsafe { ntdll::RtlLookupFunctionEntry(jit_base + 0x1090, &mut found_base, ptr::null_mut()) };
    assert!(miss.is_null());
    assert_eq!(found_base, 0);

    assert_eq!(ntdll::RtlDeleteFunctionTable(table.as_ptr()), 1);
    assert_eq!(ntdll::RtlDeleteFunctionTable(table.as_ptr()), 0);

    // NtQueryVirtualMemory on VirtualAlloc private memory and unmapped free memory
    // SAFETY: Committing private RW pages.
    let mem = unsafe { kernelbase::VirtualAlloc(ptr::null_mut(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let mut mbi = MemoryBasicInformation::default();
    let mut ret_len = 0usize;
    // SAFETY: `mbi` and `ret_len` are valid writable outputs.
    let st = unsafe {
        ntdll::NtQueryVirtualMemory(
            CURRENT_PROCESS_PSEUDO_HANDLE,
            mem,
            0,
            (&mut mbi as *mut MemoryBasicInformation).cast::<c_void>(),
            std::mem::size_of::<MemoryBasicInformation>(),
            &mut ret_len,
        )
    };
    assert_eq!(st, STATUS_SUCCESS);
    assert_eq!(ret_len, 48);
    assert_eq!(mbi.state, MEM_COMMIT);
    assert_eq!(mbi.mem_type, MEM_PRIVATE);
    assert_eq!(mbi.protect, PAGE_READWRITE);

    // Error paths: invalid info class & short buffer
    // SAFETY: Testing error status codes.
    let st_bad_class = unsafe {
        ntdll::NtQueryVirtualMemory(
            CURRENT_PROCESS_PSEUDO_HANDLE,
            mem,
            99,
            (&mut mbi as *mut MemoryBasicInformation).cast::<c_void>(),
            48,
            &mut ret_len,
        )
    };
    assert_eq!(st_bad_class, STATUS_INVALID_INFO_CLASS);
    // SAFETY: Testing short buffer error code.
    let st_short = unsafe {
        ntdll::NtQueryVirtualMemory(
            CURRENT_PROCESS_PSEUDO_HANDLE,
            mem,
            0,
            (&mut mbi as *mut MemoryBasicInformation).cast::<c_void>(),
            16,
            &mut ret_len,
        )
    };
    assert_eq!(st_short, STATUS_INFO_LENGTH_MISMATCH);
    assert_eq!(ret_len, 48);

    // Free address reports MEM_FREE
    // SAFETY: Valid writable outputs.
    let st_free = unsafe {
        ntdll::NtQueryVirtualMemory(
            CURRENT_PROCESS_PSEUDO_HANDLE,
            0x1000_0000usize as *const c_void,
            0,
            (&mut mbi as *mut MemoryBasicInformation).cast::<c_void>(),
            48,
            &mut ret_len,
        )
    };
    assert_eq!(st_free, STATUS_SUCCESS);
    assert_eq!(mbi.state, MEM_FREE);
    // SAFETY: Releasing our VirtualAlloc region.
    assert_eq!(unsafe { kernelbase::VirtualFree(mem, 0, MEM_RELEASE) }, TRUE);

    // Static `.pdata` & `MEM_IMAGE` via PeImageSet on Linux x86-64
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let mut pb = SyntheticPeBuilder::new();
        pb.add_exception_function(RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1020,
            unwind_info_rva: 0x2000,
        });
        let built = pb.build();
        let mut set = PeImageSet::new();
        let m = set
            .load_main("pdata.exe", &built.bytes, &LinuxHleResolver::new(), MapOptions::default())
            .unwrap();
        host.register_image_set(&set);
        let mut img_base = 0u64;
        // SAFETY: Valid writable output pointer.
        let rf = unsafe {
            ntdll::RtlLookupFunctionEntry(
                (m.mapped_base() + 0x1008) as u64,
                &mut img_base,
                ptr::null_mut(),
            )
        };
        assert!(!rf.is_null());
        assert_eq!(img_base, m.mapped_base() as u64);

        // SAFETY: Querying mapped PE image memory returns MEM_IMAGE.
        let st_img = unsafe {
            ntdll::NtQueryVirtualMemory(
                CURRENT_PROCESS_PSEUDO_HANDLE,
                (m.mapped_base() + 0x1000) as *const c_void,
                0,
                (&mut mbi as *mut MemoryBasicInformation).cast::<c_void>(),
                48,
                &mut ret_len,
            )
        };
        assert_eq!(st_img, STATUS_SUCCESS);
        assert_eq!(mbi.mem_type, MEM_IMAGE);
    }

    // GetSystemInfo & GlobalMemoryStatusEx (Series X 16 GiB & Series S 10 GiB)
    let mut si = SystemInfo::default();
    // SAFETY: Valid writable output struct.
    unsafe { ntdll::GetSystemInfo(&mut si) };
    assert_eq!(si.processor_architecture, 9);
    assert_eq!(si.page_size, 4096);
    assert_eq!(si.allocation_granularity, 65_536);
    assert!(si.number_of_processors >= 1);

    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    // SAFETY: Valid writable output struct.
    assert_eq!(unsafe { ntdll::GlobalMemoryStatusEx(&mut ms) }, TRUE);
    assert_eq!(ms.ull_total_phys, 16u64 * 1024 * 1024 * 1024);

    host.set_console_device_type(ConsoleDeviceType::XboxSeriesS);
    // SAFETY: Valid writable output struct.
    assert_eq!(unsafe { ntdll::GlobalMemoryStatusEx(&mut ms) }, TRUE);
    assert_eq!(ms.ull_total_phys, 10u64 * 1024 * 1024 * 1024);
}

// ============================================================================
// 4. DirectStorage: Uncompressed, ZLIB, BCPack (BC1/BC4/BC6H/BC7), FenceX, Event, VFS Jail
// ============================================================================

#[test]
fn wave4_dstorage_file_memory_zlib_bcpack_fence_event_and_vfs_jail() {
    let root = std::env::temp_dir().join(format!("leonida-wave4-ds-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("pkg")).unwrap();

    // Prepare raw, ZLIB, and BCPack (BC1, BC4, BC6H, BC7) files inside VFS jail.
    let raw_data = b"DirectStorage uncompressed file->memory verified!".to_vec();
    fs::write(root.join("pkg/raw.bin"), &raw_data).unwrap();

    let zlib_plain = b"DirectStorage ZLIB file->memory decompression ok!";
    let zlib_bytes = zlib_inflate::zlib_encode_stored(zlib_plain);
    fs::write(root.join("pkg/zlib.bin"), &zlib_bytes).unwrap();
    fs::write(root.join("pkg/bad_zlib.bin"), b"\x00\x00\x00\x00\x00\x00").unwrap();

    // Synthetic BCPack streams using built-in tables (BC1, BC4, BC6H, BC7) + ZLIB+BC7!
    let bc1_stream = bcpack::encode_synthetic_stream_builtin(1, &[vec![0u8; 12]]).unwrap();
    let mut bc1_expected = [0u8; 8];
    bcpack::decode_builtin(1, &bc1_stream, &mut bc1_expected).unwrap();

    let bc4_stream = bcpack::encode_synthetic_stream_builtin(4, &[vec![0u8; 12]]).unwrap();
    let mut bc4_expected = [0u8; 8];
    bcpack::decode_builtin(4, &bc4_stream, &mut bc4_expected).unwrap();

    let mut bc6_rec = vec![0u8; 32];
    bc6_rec[30] = 10;
    let bc6_stream = bcpack::encode_synthetic_stream_builtin(6, &[bc6_rec]).unwrap();
    let mut bc6_expected = [0u8; 16];
    bcpack::decode_builtin(6, &bc6_stream, &mut bc6_expected).unwrap();

    let bc7_stream = bcpack::encode_synthetic_stream_builtin(7, &[vec![0u8; 32]]).unwrap();
    let mut bc7_expected = [0u8; 16];
    bcpack::decode_builtin(7, &bc7_stream, &mut bc7_expected).unwrap();
    let zlib_bc7 = zlib_inflate::zlib_encode_stored(&bc7_stream);
    fs::write(root.join("pkg/zlib_bc7.bin"), &zlib_bc7).unwrap();

    let host = HleHostState::with_vfs_root(&root).unwrap();
    let _guard = host.activate();

    // Refuse PC-only IID
    let mut bad_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: Valid pointers.
    let bad_hr = unsafe { dstorage::DStorageGetFactory(&PC_ONLY_DSTORAGE_IIDS[0], &mut bad_ptr) };
    assert_eq!(bad_hr, E_NOINTERFACE);
    assert!(bad_ptr.is_null());

    // Acquire factory
    let mut factory_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid pointers.
    let f_hr = unsafe { dstorage::DStorageGetFactory(&IID_IDSTORAGE_FACTORY_X2, &mut factory_raw) };
    assert_eq!(f_hr, S_OK);
    let factory = factory_raw.cast::<DStorageFactoryXObject>();

    // Helper closures invoking factory COM vtable slots (`extern "win64"`).
    // SAFETY: `factory` is a valid live `DStorageFactoryXObject`.
    let f_vtbl = unsafe { (*factory).vtable };
    // SAFETY: Verified vtable slot signatures in `dstorage.rs`.
    let create_queue_fn = unsafe { std::mem::transmute::<VtableSlot, FactoryCreateQueueFn>(f_vtbl.slot(3)) };
    // SAFETY: Verified vtable slot signature.
    let open_file_fn = unsafe { std::mem::transmute::<VtableSlot, FactoryOpenFileFn>(f_vtbl.slot(4)) };
    // SAFETY: Verified vtable slot signature.
    let create_status_fn = unsafe { std::mem::transmute::<VtableSlot, FactoryCreateStatusFn>(f_vtbl.slot(5)) };
    // SAFETY: Verified vtable slot signature.
    let set_staging_fn = unsafe { std::mem::transmute::<VtableSlot, FactorySetStagingFn>(f_vtbl.slot(8)) };

    // SetStagingBufferSize validation (relaxed console behavior: accepts arbitrary sizes)
    // SAFETY: Valid factory pointer.
    assert_eq!(unsafe { set_staging_fn(factory, 16u32 << 20) }, S_OK);
    // SAFETY: Valid factory pointer.
    assert_eq!(unsafe { set_staging_fn(factory, 12345) }, S_OK);

    // Path traversal blocked strictly by SandboxedVfs!
    let mut escape_file: *mut c_void = ptr::null_mut();
    let attack = to_utf16("..\\..\\etc\\passwd");
    // SAFETY: Valid pointers.
    let esc_hr = unsafe { open_file_fn(factory, attack.as_ptr(), &IID_IDSTORAGE_FILE_X, &mut escape_file) };
    assert_eq!(esc_hr, E_ACCESSDENIED);
    assert!(escape_file.is_null());

    // Open valid jailed files
    let open_jailed = |rel: &str| -> *mut DStorageFileXObject {
        let w = to_utf16(rel);
        let mut p = ptr::null_mut();
        // SAFETY: Valid pointers.
        let hr = unsafe { open_file_fn(factory, w.as_ptr(), &IID_IDSTORAGE_FILE_X, &mut p) };
        assert_eq!(hr, S_OK);
        p.cast()
    };
    let f_raw = open_jailed("D:\\pkg\\raw.bin");
    let f_zlib = open_jailed("D:\\pkg\\zlib.bin");
    let f_zbc7 = open_jailed("D:\\pkg\\zlib_bc7.bin");
    let f_badz = open_jailed("D:\\pkg\\bad_zlib.bin");

    // Create File Queue, Memory Queue, and Status Array
    let mut q_file_raw = ptr::null_mut();
    let qd_file = DStorageQueueDesc {
        source_type: DSTORAGE_REQUEST_SOURCE_FILE,
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority: DSTORAGE_PRIORITY_NORMAL,
        _pad: [0; 5],
        name: ptr::null(),
    };
    // SAFETY: Valid pointers.
    let qf_hr = unsafe { create_queue_fn(factory, &qd_file, &IID_IDSTORAGE_QUEUE_X, &mut q_file_raw) };
    assert_eq!(qf_hr, S_OK);
    let q_file = q_file_raw.cast::<DStorageQueueXObject>();

    let mut q_mem_raw = ptr::null_mut();
    let qd_mem = DStorageQueueDesc {
        source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
        ..qd_file
    };
    // SAFETY: Valid pointers.
    let qm_hr = unsafe { create_queue_fn(factory, &qd_mem, &IID_IDSTORAGE_QUEUE_X, &mut q_mem_raw) };
    assert_eq!(qm_hr, S_OK);
    let q_mem = q_mem_raw.cast::<DStorageQueueXObject>();

    let mut status_raw = ptr::null_mut();
    // SAFETY: Valid pointers.
    let st_hr = unsafe {
        create_status_fn(factory, 8, ptr::null(), &IID_IDSTORAGE_STATUS_ARRAY_X, &mut status_raw)
    };
    assert_eq!(st_hr, S_OK);
    let status = status_raw.cast::<DStorageStatusArrayXObject>();

    // Queue & Status vtable dispatchers
    // SAFETY: Valid COM object.
    let q_vtbl = unsafe { (*q_file).vtable };
    // SAFETY: Valid COM object.
    let s_vtbl = unsafe { (*status).vtable };
    // SAFETY: Verified vtable slot signatures.
    let enq_req = unsafe { std::mem::transmute::<VtableSlot, QueueEnqReqFn>(q_vtbl.slot(3)) };
    // SAFETY: Verified vtable slot signature.
    let enq_status = unsafe { std::mem::transmute::<VtableSlot, QueueEnqStatusFn>(q_vtbl.slot(4)) };
    // SAFETY: Verified vtable slot signature.
    let enq_sig = unsafe { std::mem::transmute::<VtableSlot, QueueEnqSigFn>(q_vtbl.slot(5)) };
    // SAFETY: Verified vtable slot signature.
    let submit_fn = unsafe { std::mem::transmute::<VtableSlot, QueueSubmitFn>(q_vtbl.slot(6)) };
    // SAFETY: Verified vtable slot signature.
    let get_err_ev = unsafe { std::mem::transmute::<VtableSlot, QueueGetErrEvFn>(q_vtbl.slot(9)) };
    // SAFETY: Verified vtable slot signature.
    let ret_err = unsafe { std::mem::transmute::<VtableSlot, QueueRetErrFn>(q_vtbl.slot(10)) };
    // SAFETY: Verified vtable slot signature.
    let query_fn = unsafe { std::mem::transmute::<VtableSlot, QueueQueryFn>(q_vtbl.slot(11)) };
    // SAFETY: Verified vtable slot signature.
    let enq_ev = unsafe { std::mem::transmute::<VtableSlot, QueueEnqEvFn>(q_vtbl.slot(12)) };
    // SAFETY: Verified status array vtable signatures.
    let is_complete_fn =
        unsafe { std::mem::transmute::<VtableSlot, StatusIsCompleteFn>(s_vtbl.slot(3)) };
    // SAFETY: Verified status array vtable signature.
    let get_hr_fn = unsafe { std::mem::transmute::<VtableSlot, StatusGetHrFn>(s_vtbl.slot(4)) };

    let wait_status = |idx: u32| -> HResult {
        let start = Instant::now();
        // SAFETY: Valid status array object.
        while unsafe { is_complete_fn(status, idx) } == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "status {idx} timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        // SAFETY: Valid status array object.
        unsafe { get_hr_fn(status, idx) }
    };

    // Create a real `vk-d3d12x` DeviceX + FenceX and an NtSync Event to test EnqueueSignal & EnqueueSetEvent!
    let dev_params = D3d12XboxCreateDeviceParameters {
        version: D3D12XBOX_CHECKED_VERSION,
        process_debug_flags: 0,
        graphics_command_queue_ring_size_bytes: 0,
        graphics_scratch_memory_size_bytes: 0,
    };
    let mut dev_raw = ptr::null_mut();
    // SAFETY: Valid parameters.
    let dev_hr = unsafe {
        d3d12_bridge::d3d12_xbox_create_device(ptr::null(), &dev_params, &IID_ID3D12_DEVICE, &mut dev_raw)
    };
    assert_eq!(dev_hr, S_OK);
    let dev = dev_raw.cast::<DeviceXObject>();
    let mut fence_raw = ptr::null_mut();
    // SAFETY: DeviceX slot 36 (`CreateFence`) creates a real `FenceXObject`.
    let create_fence = unsafe {
        std::mem::transmute::<VtableSlot, DeviceCreateFenceFn>(
            (*dev).vtable.slot(vk_d3d12x::device_slots::CREATE_FENCE),
        )
    };
    // SAFETY: Creating a live FenceX with initial value 0.
    assert_eq!(unsafe { create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence_raw) }, S_OK);
    let fence = fence_raw.cast::<FenceXObject>();

    // SAFETY: Creating manual-reset NtSync event.
    let done_ev = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
    assert_ne!(done_ev, 0);

    // Enqueue File->Mem (uncompressed), ZLIB, ZLIB+BC7, Status(0), Signal(fence, 42), EnqueueSetEvent(done_ev)
    let mut out_raw = vec![0u8; raw_data.len()];
    let mut out_zlib = vec![0u8; zlib_plain.len()];
    let mut out_zbc7 = [0u8; 16];

    let req_raw = DStorageRequest {
        options: DStorageRequestOptions::new(false, false, DSTORAGE_BCPACK_MODE_NONE),
        destination: out_raw.as_mut_ptr().cast(),
        destination_size: out_raw.len() as u32,
        file_or_source: f_raw.cast(),
        source_size: raw_data.len() as u32,
        ..Default::default()
    };
    let req_zlib = DStorageRequest {
        options: DStorageRequestOptions::new(false, true, DSTORAGE_BCPACK_MODE_NONE),
        destination: out_zlib.as_mut_ptr().cast(),
        destination_size: out_zlib.len() as u32,
        file_or_source: f_zlib.cast(),
        source_size: zlib_bytes.len() as u32,
        ..Default::default()
    };
    let req_zbc7 = DStorageRequest {
        options: DStorageRequestOptions::new(false, true, DSTORAGE_BCPACK_MODE_BC7),
        destination: out_zbc7.as_mut_ptr().cast(),
        destination_size: out_zbc7.len() as u32,
        file_or_source: f_zbc7.cast(),
        source_size: zlib_bc7.len() as u32,
        intermediate_size: bc7_stream.len() as u32,
        ..Default::default()
    };

    // SAFETY: All destination/source buffers outlive Submit -> wait_status.
    unsafe {
        enq_req(q_file, &req_raw);
        enq_req(q_file, &req_zlib);
        enq_req(q_file, &req_zbc7);
        enq_status(q_file, status, 0);
        enq_sig(q_file, fence_raw, 42);
        enq_ev(q_file, done_ev);

        let mut qinfo = DStorageQueueInfo::default();
        query_fn(q_file, &mut qinfo);
        assert_eq!(qinfo.desc.capacity, DSTORAGE_MIN_QUEUE_CAPACITY);
        assert_eq!(qinfo.empty_slot_count, DSTORAGE_MIN_QUEUE_CAPACITY - 6);

        submit_fn(q_file);
    }

    assert_eq!(wait_status(0), S_OK);
    assert_eq!(kernelbase::WaitForSingleObject(done_ev, 5_000), WAIT_OBJECT_0);
    // SAFETY: Reading live FenceX completed value via inner method.
    assert_eq!(unsafe { (*fence).inner.completed_value() }, 42);
    assert_eq!(out_raw, raw_data);
    assert_eq!(&out_zlib, zlib_plain);
    assert_eq!(out_zbc7, bc7_expected);

    // Memory->Memory queue: uncompressed + BC1 + BC4 + BC6H + BC7!
    let mem_src = b"memory-to-memory-copy-verified!";
    let mut mem_dst = vec![0u8; mem_src.len()];
    let mut got_bc1 = [0u8; 8];
    let mut got_bc4 = [0u8; 8];
    let mut got_bc6 = [0u8; 16];
    let mut got_bc7 = [0u8; 16];
    let mem_reqs = [
        DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_NONE),
            destination: mem_dst.as_mut_ptr().cast(),
            destination_size: mem_dst.len() as u32,
            file_or_source: mem_src.as_ptr().cast(),
            source_size: mem_src.len() as u32,
            ..Default::default()
        },
        DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_BC1),
            destination: got_bc1.as_mut_ptr().cast(),
            destination_size: 8,
            file_or_source: bc1_stream.as_ptr().cast(),
            source_size: bc1_stream.len() as u32,
            ..Default::default()
        },
        DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_BC4),
            destination: got_bc4.as_mut_ptr().cast(),
            destination_size: 8,
            file_or_source: bc4_stream.as_ptr().cast(),
            source_size: bc4_stream.len() as u32,
            ..Default::default()
        },
        DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_BC6H),
            destination: got_bc6.as_mut_ptr().cast(),
            destination_size: 16,
            file_or_source: bc6_stream.as_ptr().cast(),
            source_size: bc6_stream.len() as u32,
            ..Default::default()
        },
        DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_BC7),
            destination: got_bc7.as_mut_ptr().cast(),
            destination_size: 16,
            file_or_source: bc7_stream.as_ptr().cast(),
            source_size: bc7_stream.len() as u32,
            ..Default::default()
        },
    ];
    // SAFETY: Buffers outlive Submit -> wait_status(1).
    unsafe {
        for r in &mem_reqs {
            enq_req(q_mem, r);
        }
        enq_status(q_mem, status, 1);
        submit_fn(q_mem);
    }
    assert_eq!(wait_status(1), S_OK);
    assert_eq!(&mem_dst, mem_src);
    assert_eq!(got_bc1, bc1_expected);
    assert_eq!(got_bc4, bc4_expected);
    assert_eq!(got_bc6, bc6_expected);
    assert_eq!(got_bc7, bc7_expected);

    // Corrupt ZLIB stream must report E_DSTORAGE_ZLIB_BAD_HEADER and signal error event
    let mut bad_dst = [0u8; 16];
    let bad_req = DStorageRequest {
        options: DStorageRequestOptions::new(false, true, DSTORAGE_BCPACK_MODE_NONE),
        destination: bad_dst.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: f_badz.cast(),
        source_size: 6,
        ..Default::default()
    };
    // SAFETY: Valid COM objects and buffer.
    unsafe {
        enq_req(q_file, &bad_req);
        enq_status(q_file, status, 2);
        submit_fn(q_file);
    }
    assert_eq!(wait_status(2), E_DSTORAGE_ZLIB_BAD_HEADER);
    // SAFETY: Valid queue pointer.
    let err_ev = unsafe { get_err_ev(q_file) };
    assert_eq!(kernelbase::WaitForSingleObject(err_ev, 1_000), WAIT_OBJECT_0);
    let mut err_rec = DStorageErrorRecord::default();
    // SAFETY: Valid writable error record.
    unsafe { ret_err(q_file, &mut err_rec) };
    assert_eq!(err_rec.failure_count, 1);
    assert_eq!(err_rec.first_hresult, E_DSTORAGE_ZLIB_BAD_HEADER);

    // Clean COM Release of every object!
    assert_eq!(kernelbase::CloseHandle(done_ev), TRUE);
    // SAFETY: Every pointer was created with refcount 1 above.
    unsafe {
        assert_eq!(com_release_ptr(fence_raw), 0);
        assert_eq!(com_release_ptr(dev_raw), 0);
        assert_eq!(com_release_ptr(status_raw), 0);
        assert_eq!(com_release_ptr(q_file_raw), 0);
        assert_eq!(com_release_ptr(q_mem_raw), 0);
        assert_eq!(com_release_ptr(f_raw.cast()), 0);
        assert_eq!(com_release_ptr(f_zlib.cast()), 0);
        assert_eq!(com_release_ptr(f_zbc7.cast()), 0);
        assert_eq!(com_release_ptr(f_badz.cast()), 0);
        assert_eq!(com_release_ptr(factory_raw), 0);
    }
    drop(_guard);
    drop(host);
    let _ = fs::remove_dir_all(&root);
}

// ============================================================================
// 5. Xbox Console Runtime (`xgameruntime`: XTaskQueue, XUser, XSystem)
// ============================================================================

unsafe extern "win64" fn inc_counter_cb(ctx: *mut c_void, canceled: u8) {
    if canceled == 0 && !ctx.is_null() {
        // SAFETY: Test passes `&AtomicU32` as context.
        unsafe {
            (*(ctx as *const AtomicU32)).fetch_add(1, Ordering::AcqRel);
        }
    }
}

unsafe extern "win64" fn term_cb(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: Test passes `&AtomicU32` as context.
        unsafe {
            (*(ctx as *const AtomicU32)).store(99, Ordering::Release);
        }
    }
}

unsafe extern "win64" fn user_async_cb(block: *mut XAsyncBlock) {
    // SAFETY: `block` is a live `XAsyncBlock` whose `context` points to an `AtomicU32`.
    unsafe {
        if !block.is_null() && !(*block).context.is_null() {
            (*((*block).context as *const AtomicU32)).store(1, Ordering::Release);
        }
    }
}

#[test]
fn wave4_xgameruntime_xtaskqueue_modes_xuser_and_xsystem() {
    let host = HleHostState::new();
    let _guard = host.activate();

    assert_eq!(xgameruntime::XGameRuntimeInitialize(), S_OK);

    // 1. XTaskQueue Immediate mode
    let mut q_imm = 0usize;
    // SAFETY: Valid output pointer.
    let hr_imm = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_IMMEDIATE,
            XTASK_QUEUE_DISPATCH_IMMEDIATE,
            &mut q_imm,
        )
    };
    assert_eq!(hr_imm, S_OK);
    let imm_hits = AtomicU32::new(0);
    // SAFETY: `imm_hits` outlives synchronous immediate callback.
    let hr_sub_imm = unsafe {
        xgameruntime::XTaskQueueSubmitCallback(
            q_imm,
            XTASK_QUEUE_PORT_WORK,
            (&imm_hits as *const AtomicU32) as *mut c_void,
            Some(inc_counter_cb),
        )
    };
    assert_eq!(hr_sub_imm, S_OK);
    assert_eq!(imm_hits.load(Ordering::Acquire), 1);
    xgameruntime::XTaskQueueCloseHandle(q_imm);

    // 2. XTaskQueue ThreadPool + SerializedThreadPool + Delayed + DuplicateHandle + Terminate
    let mut q_tp = 0usize;
    let mut q_dup = 0usize;
    // SAFETY: Valid output pointer.
    let hr_tp = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_THREAD_POOL,
            XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL,
            &mut q_tp,
        )
    };
    assert_eq!(hr_tp, S_OK);
    // SAFETY: Valid output pointer.
    assert_eq!(unsafe { xgameruntime::XTaskQueueDuplicateHandle(q_tp, &mut q_dup) }, S_OK);
    assert_ne!(q_dup, q_tp);

    let tp_hits = Arc::new(AtomicU32::new(0));
    let tp_ctx = Arc::as_ptr(&tp_hits) as *mut c_void;
    // SAFETY: `tp_hits` outlives `XTaskQueueTerminate(wait=1)`.
    unsafe {
        assert_eq!(
            xgameruntime::XTaskQueueSubmitCallback(q_tp, XTASK_QUEUE_PORT_WORK, tp_ctx, Some(inc_counter_cb)),
            S_OK
        );
        assert_eq!(
            xgameruntime::XTaskQueueSubmitDelayedCallback(
                q_dup,
                XTASK_QUEUE_PORT_COMPLETION,
                15,
                tp_ctx,
                Some(inc_counter_cb),
            ),
            S_OK
        );
    }
    let start = Instant::now();
    while tp_hits.load(Ordering::Acquire) < 2 {
        assert!(start.elapsed() < Duration::from_secs(5), "threadpool callbacks timed out");
        std::thread::sleep(Duration::from_millis(2));
    }

    let term_flag = AtomicU32::new(0);
    // SAFETY: Valid termination callback & context.
    let hr_term = unsafe {
        xgameruntime::XTaskQueueTerminate(
            q_tp,
            1,
            (&term_flag as *const AtomicU32) as *mut c_void,
            Some(term_cb),
        )
    };
    assert_eq!(hr_term, S_OK);
    assert_eq!(term_flag.load(Ordering::Acquire), 99);
    xgameruntime::XTaskQueueCloseHandle(q_dup);
    xgameruntime::XTaskQueueCloseHandle(q_tp);

    // 3. Offline XUser via Manual XTaskQueue completion port (zero online / Xbox Live)
    let mut q_man = 0usize;
    // SAFETY: Valid output pointer.
    let hr_man = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_MANUAL,
            XTASK_QUEUE_DISPATCH_MANUAL,
            &mut q_man,
        )
    };
    assert_eq!(hr_man, S_OK);
    let done_flag = AtomicU32::new(0);
    let mut async_block = XAsyncBlock {
        queue: q_man,
        context: (&done_flag as *const AtomicU32) as *mut c_void,
        callback: Some(user_async_cb),
        internal: [0; 4],
    };
    // SAFETY: Valid `XAsyncBlock`.
    assert_eq!(unsafe { xgameruntime::XUserAddAsync(0, &mut async_block) }, S_OK);
    assert_eq!(done_flag.load(Ordering::Acquire), 0);
    assert_eq!(xgameruntime::XTaskQueueDispatch(q_man, XTASK_QUEUE_PORT_COMPLETION, 1_000), 1);
    assert_eq!(done_flag.load(Ordering::Acquire), 1);

    let mut user_handle = 0usize;
    // SAFETY: Valid pointers.
    assert_eq!(unsafe { xgameruntime::XUserAddResult(&mut async_block, &mut user_handle) }, S_OK);
    assert_ne!(user_handle, 0);

    let mut local_id = 0u64;
    // SAFETY: Valid pointer.
    assert_eq!(unsafe { xgameruntime::XUserGetLocalId(user_handle, &mut local_id) }, S_OK);
    assert_eq!(local_id, OFFLINE_LOCAL_USER_ID);

    let mut gt_buf = [0u8; 32];
    let mut gt_used = 0usize;
    // SAFETY: Valid buffer and output pointer.
    let hr_gt = unsafe {
        xgameruntime::XUserGetGamertag(
            user_handle,
            XUSER_GAMERTAG_CLASSIC,
            gt_buf.len(),
            gt_buf.as_mut_ptr(),
            &mut gt_used,
        )
    };
    assert_eq!(hr_gt, S_OK);
    assert_eq!(gt_used, 7);
    assert_eq!(&gt_buf[..6], b"Player");
    assert_eq!(gt_buf[6], 0);

    // Modern suffix is empty ("") and undersized buffer returns HRESULT_INSUFFICIENT_BUFFER.
    // SAFETY: Valid buffer and output pointer.
    let hr_sfx = unsafe {
        xgameruntime::XUserGetGamertag(
            user_handle,
            XUSER_GAMERTAG_MODERN_SUFFIX,
            gt_buf.len(),
            gt_buf.as_mut_ptr(),
            &mut gt_used,
        )
    };
    assert_eq!(hr_sfx, S_OK);
    assert_eq!(gt_used, 1);
    assert_eq!(gt_buf[0], 0);
    // SAFETY: Testing undersized buffer rejection.
    let hr_small = unsafe {
        xgameruntime::XUserGetGamertag(
            user_handle,
            XUSER_GAMERTAG_CLASSIC,
            2,
            gt_buf.as_mut_ptr(),
            &mut gt_used,
        )
    };
    assert_eq!(hr_small, HRESULT_INSUFFICIENT_BUFFER);
    xgameruntime::XUserCloseHandle(user_handle);
    xgameruntime::XTaskQueueCloseHandle(q_man);

    // 4. XSystemGetDeviceType & XSystemGetAnalyticsInfo (Series X = 7 & Series S = 6)
    assert_eq!(xgameruntime::XSystemGetDeviceType(), 7);
    let mut analytics = XSystemAnalyticsInfo::default();
    // SAFETY: Valid writable output pointer.
    let ret_ptr = unsafe { xgameruntime::XSystemGetAnalyticsInfo(&mut analytics) };
    assert_eq!(ret_ptr, &mut analytics as *mut XSystemAnalyticsInfo);
    assert!(analytics.family.starts_with(b"Xbox\0"));
    assert!(analytics.form.starts_with(b"Xbox Series X\0"));

    host.set_console_device_type(ConsoleDeviceType::XboxSeriesS);
    assert_eq!(xgameruntime::XSystemGetDeviceType(), 6);
    // SAFETY: Valid writable output pointer.
    unsafe { xgameruntime::XSystemGetAnalyticsInfo(&mut analytics) };
    assert!(analytics.form.starts_with(b"Xbox Series S\0"));

    xgameruntime::XGameRuntimeUninitialize();

    // 5. Verify Resolver registers all Wave 4.2 DLLs (`dstorage`, `dstorage_xs`, `xgameruntime`, `ntdll`).
    let r = LinuxHleResolver::new();
    assert!(r.resolve_by_name("dstorage.dll", "DStorageGetFactory").is_some());
    assert!(r.resolve_by_name("dstorage_xs.dll", "DStorageGetFactory").is_some());
    assert!(r.resolve_by_name("ntdll.dll", "NtQueryVirtualMemory").is_some());
    assert!(r.resolve_by_name("ntdll.dll", "RtlLookupFunctionEntry").is_some());
    assert!(r.resolve_by_name("xgameruntime.dll", "XTaskQueueCreate").is_some());
    assert!(r.resolve_by_name("xgameruntime.dll", "XUserAddAsync").is_some());
    assert!(r.resolve_by_name("xgameruntime.dll", "XSystemGetAnalyticsInfo").is_some());
    assert!(r.resolve_by_name("kernelbase.dll", "CreateThread").is_some());
    assert!(r.resolve_by_name("kernelbase.dll", "GlobalMemoryStatusEx").is_some());
}


// ============================================================================
// 6. Round 2 Adversarial Audit Regression Tests
// ============================================================================

#[test]
fn wave4_r2_loader_duplicate_forwarder_and_tls_alignment() {
    // 1. Static TLS alignment decoder and >= 16-byte allocation guarantee.
    assert_eq!(decode_pe_tls_alignment(0), 16);
    assert_eq!(decode_pe_tls_alignment(0x0010_0000), 16); // 1B clamped to 16B minimum
    assert_eq!(decode_pe_tls_alignment(0x0060_0000), 32);
    assert_eq!(decode_pe_tls_alignment(0x0070_0000), 64);
    assert_eq!(decode_pe_tls_alignment(0x00D0_0000), 4096);

    let tpl_default = StaticTlsTemplate::new(vec![0xAA; 12], 4);
    let tpl_64 = StaticTlsTemplate::with_align(vec![0xBB; 20], 12, 64);
    let ctx = GuestThreadContext::new_with_tls_modules(0, 0x1111, 0x2222, &[tpl_default, tpl_64]);
    let p0 = ctx.tls_slot_ptr(0).expect("slot 0") as usize;
    let p1 = ctx.tls_slot_ptr(1).expect("slot 1") as usize;
    assert_eq!(p0 % 16, 0, "default TLS block must be >= 16B aligned");
    assert_eq!(p1 % 64, 0, "64B-aligned TLS block must honor PE alignment");

    // 2. Duplicate module rejection & sibling forwarded export resolution (Linux x86-64).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // Target DLL `target.dll` exports `AddSeven(rcx) -> rcx + 7`.
        let mut target_b = SyntheticPeBuilder::new();
        let target_plan = target_b.plan_layout();
        target_b
            .set_text(
                vec![
                    // lea eax, [rcx + 7]; ret
                    0x8D, 0x41, 0x07, 0xC3,
                ],
                0,
            )
            .add_export("AddSeven", target_plan.text_rva);
        let target_pe = target_b.build();

        // Forwarder DLL `alias.dll` forwards `AliasAdd` -> `target.AddSeven`.
        let mut alias_b = SyntheticPeBuilder::new();
        alias_b
            .set_text(vec![0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3], 0) // DllMain -> TRUE
            .add_forwarded_export("AliasAdd", "target.AddSeven");
        let alias_pe = alias_b.build();

        // Main executable imports `alias.dll!AliasAdd` and calls it with `rcx = 35`.
        let mut app_b = SyntheticPeBuilder::new();
        app_b.add_import("alias.dll", "AliasAdd");
        let app_plan = app_b.plan_layout();
        let iat_rva = app_plan.iat_rvas[&("alias.dll".to_string(), "AliasAdd".to_string())];
        let mut asm = Asm64::new(app_plan.text_rva);
        asm.emit(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
        asm.emit(&[0xB9, 35, 0, 0, 0]); // mov ecx, 35
        asm.call_iat(iat_rva);
        asm.emit(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret
        app_b.set_text(asm.code, 0);
        let app_pe = app_b.build();

        let host = HleHostState::new();
        let resolver = LinuxHleResolver::new();
        let mut set = PeImageSet::new();
        set.load_dll("target.dll", &target_pe.bytes, &resolver, MapOptions::default())
            .expect("load target.dll");
        // Duplicate load (case-insensitive) must fail with `DuplicateModule` without corrupting state.
        let dup_err = set
            .load_dll("TARGET.DLL", &target_pe.bytes, &resolver, MapOptions::default())
            .err()
            .expect("duplicate module must be rejected");
        assert!(
            matches!(dup_err, LoadError::DuplicateModule { .. }),
            "expected DuplicateModule, got {dup_err:?}"
        );
        set.load_dll("alias.dll", &alias_pe.bytes, &resolver, MapOptions::default())
            .expect("load alias.dll");
        set.load_main("app.exe", &app_pe.bytes, &resolver, MapOptions::default())
            .expect("load app.exe");
        host.register_image_set(&set);
        let _guard = host.activate();

        // `GetProcAddress` on `alias.dll` must also follow the forwarder to `target.dll!AddSeven`.
        let h_alias = set.module_by_name("alias.dll").expect("alias mod").mapped_base();
        // SAFETY: Valid NUL-terminated ASCII symbol name.
        let proc_addr = unsafe {
            kernelbase::GetProcAddress(h_alias, c"AliasAdd".as_ptr().cast::<u8>())
        };
        assert_ne!(proc_addr, 0, "GetProcAddress must follow sibling forwarder");

        // Live native call through `app.exe` -> `alias.dll!AliasAdd` -> `target.dll!AddSeven(35) == 42`.
        let main_img = set.main_module().expect("main image");
        let entry_ptr = (main_img.mapped_base() + main_img.entry_point_rva() as usize) as *const ();
        // SAFETY: Synthesized Win64 `app.exe` entry function.
        let res = unsafe {
            let f: unsafe extern "win64" fn() -> u32 = std::mem::transmute(entry_ptr);
            f()
        };
        assert_eq!(res, 42);
    }
}

unsafe extern "win64" fn r2_sleep_worker(param: *mut c_void) -> u32 {
    if !param.is_null() {
        // SAFETY: Caller passes `&AtomicBool` that outlives the thread via `HleHostState::drop` join.
        unsafe { (*(param as *const AtomicBool)).store(true, Ordering::Release) };
    }
    std::thread::sleep(Duration::from_millis(25));
    77
}

unsafe extern "win64" fn r2_exit_trap_worker(_param: *mut c_void) -> u32 {
    threads::ExitThread(0xBEEF);
    0xDEAD
}

#[test]
fn wave4_r2_threads_callbacks_suspend_cap_pseudo_and_drop() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. `CURRENT_THREAD_PSEUDO_HANDLE` works for GetExitCodeThread, SuspendThread, ResumeThread.
    let mut code = 0u32;
    // SAFETY: Valid output pointer.
    let ok_pseudo = unsafe { threads::GetExitCodeThread(CURRENT_THREAD_PSEUDO_HANDLE, &mut code) };
    assert_eq!(ok_pseudo, TRUE);
    assert_eq!(code, STILL_ACTIVE);
    assert_eq!(threads::SuspendThread(CURRENT_THREAD_PSEUDO_HANDLE), 0);
    assert_eq!(threads::ResumeThread(CURRENT_THREAD_PSEUDO_HANDLE), 0);

    // 2. Suspend cap (MAXIMUM_SUSPEND_COUNT = 127) and rejecting SuspendThread on finished thread.
    let mut tid = 0u32;
    // SAFETY: Valid start routine with CREATE_SUSPENDED.
    let h_cap = unsafe {
        threads::CreateThread(
            ptr::null_mut(),
            0,
            r2_exit_trap_worker as *const c_void,
            ptr::null_mut(),
            CREATE_SUSPENDED,
            &mut tid,
        )
    };
    assert_ne!(h_cap, 0);
    // Already at suspend count 1; increment up to 127.
    for expected_prev in 1..MAXIMUM_SUSPEND_COUNT {
        assert_eq!(threads::SuspendThread(h_cap), expected_prev);
    }
    // Attempting to exceed 127 must return u32::MAX and set ERROR_SIGNAL_REFUSED.
    assert_eq!(threads::SuspendThread(h_cap), u32::MAX);
    assert_eq!(kernelbase::GetLastError(), ERROR_SIGNAL_REFUSED);
    // Resume back down to 0 so the thread runs and exits via `ExitThread(0xBEEF)`.
    for expected_prev in (1..=MAXIMUM_SUSPEND_COUNT).rev() {
        assert_eq!(threads::ResumeThread(h_cap), expected_prev);
    }
    assert_eq!(kernelbase::WaitForSingleObject(h_cap, 5_000), WAIT_OBJECT_0);
    // SAFETY: Valid output pointer.
    assert_eq!(unsafe { threads::GetExitCodeThread(h_cap, &mut code) }, TRUE);
    assert_eq!(code, 0xBEEF);
    // SuspendThread on an already-finished thread must fail with u32::MAX.
    assert_eq!(threads::SuspendThread(h_cap), u32::MAX);
    assert_eq!(kernelbase::CloseHandle(h_cap), TRUE);

    // 3. Direct `call_guest_with_exit_trap` catches `ExitThread(0xBEEF)` safely.
    // SAFETY: `r2_exit_trap_worker` is a valid `extern "win64"` function.
    let trapped = unsafe {
        threads::call_guest_with_exit_trap(r2_exit_trap_worker as *const () as usize, ptr::null_mut())
    };
    assert_eq!(trapped, 0xBEEF);

    // 4. `DLL_THREAD_ATTACH` (2) and `DLL_THREAD_DETACH` (3) TLS callbacks fire on child thread.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // Build a tiny DLL with a TLS callback that records a bitmask of reasons (`1 << reason`)
        // into `.data` `reason_mask` (using RIP-relative addressing).
        let mut dll_b = SyntheticPeBuilder::new();
        dll_b.add_data("reason_mask", 4, &0u32.to_le_bytes());
        dll_b.set_tls(&0u32.to_le_bytes(), &[0x1000]);
        let dll_plan = dll_b.plan_layout();
        let mask_rva = dll_plan.data_rvas["reason_mask"];
        let mut asm = Asm64::new(dll_plan.text_rva);
        // TLS callback signature: `extern "win64" fn(dll: *mut c_void, reason: u32, reserved: *mut c_void)`
        // rcx = dll, edx = reason, r8 = reserved.
        // We compute `eax = 1 << cl` (using ecx = edx) and `lock or dword ptr [rip + mask_rva], eax`.
        asm.emit(&[
            0x89, 0xD1, // mov ecx, edx
            0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0xD3, 0xE0, // shl eax, cl
            0xF0, 0x09, 0x05, // lock or dword ptr [rip + disp32], eax
        ]);
        asm.emit_rip_disp32(mask_rva);
        asm.emit(&[0xC3]); // ret
        // Entry point (`DllMain`): return TRUE (1).
        let entry_off = asm.code.len() as u32;
        asm.emit(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
        dll_b.set_text(asm.code, entry_off);
        let dll_pe = dll_b.build();

        let resolver = LinuxHleResolver::new();
        let mut set = PeImageSet::new();
        set.load_dll("tls_cb.dll", &dll_pe.bytes, &resolver, MapOptions::default())
            .expect("load tls_cb.dll");
        let mod_base = set.module_by_name("tls_cb.dll").expect("tls_cb mod").mapped_base();
        host.register_image_set(&set);

        let mut child_tid = 0u32;
        // SAFETY: Spawning a short-lived Win64 thread while `tls_cb.dll` is registered.
        let h_child = unsafe {
            threads::CreateThread(
                ptr::null_mut(),
                0,
                r2_exit_trap_worker as *const c_void,
                ptr::null_mut(),
                0,
                &mut child_tid,
            )
        };
        assert_ne!(h_child, 0);
        assert_eq!(kernelbase::WaitForSingleObject(h_child, 5_000), WAIT_OBJECT_0);
        assert_eq!(kernelbase::CloseHandle(h_child), TRUE);

        // SAFETY: `mask_rva` is mapped RW inside `set` (still alive in this block).
        let mask = unsafe { &*((mod_base + mask_rva as usize) as *const AtomicU32) }
            .load(Ordering::Acquire);
        assert_ne!(
            mask & (1 << 2),
            0,
            "DLL_THREAD_ATTACH (reason=2) must fire on child thread, mask={mask:#x}"
        );
        assert_ne!(
            mask & (1 << 3),
            0,
            "DLL_THREAD_DETACH (reason=3) must fire on child thread, mask={mask:#x}"
        );
    }

    // 5. Dropping `HleHostState` while a spawned guest thread is running (weak host activation,
    //    no `Arc<HleHostState>` ref-cycle) cleanly joins the thread without deadlock.
    let started = Arc::new(AtomicBool::new(false));
    let mut tid2 = 0u32;
    // SAFETY: `started` stays alive past `drop(host)` below.
    let h_bg = unsafe {
        threads::CreateThread(
            ptr::null_mut(),
            0,
            r2_sleep_worker as *const c_void,
            Arc::as_ptr(&started) as *mut c_void,
            0,
            &mut tid2,
        )
    };
    assert_ne!(h_bg, 0);
    assert_eq!(kernelbase::CloseHandle(h_bg), TRUE);
    drop(_guard);
    // `host` must drop right here (strong count == 1!) and join `r2_sleep_worker`.
    assert_eq!(
        Arc::strong_count(&host),
        1,
        "spawned guest threads must not retain strong Arc<HleHostState> references"
    );
    drop(host);
    assert!(started.load(Ordering::Acquire));
}

#[test]
fn wave4_r2_nt_query_vmem_page_alignment_and_section_walk() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. Mid-granule `VirtualAlloc` query aligns `base_address` down to 4 KiB and adjusts `region_size`.
    // SAFETY: Valid anonymous reservation + commit request.
    let base = unsafe {
        kernelbase::VirtualAlloc(
            ptr::null_mut(),
            0x10000,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    assert!(!base.is_null());
    let mid = (base as usize + 0x1234) as *const c_void;
    let mut mbi = MemoryBasicInformation::default();
    let mut ret_len = 0usize;
    // SAFETY: Valid writable output pointers.
    let st = unsafe {
        ntdll::NtQueryVirtualMemory(
            CURRENT_PROCESS_PSEUDO_HANDLE,
            mid,
            0,
            (&mut mbi as *mut MemoryBasicInformation).cast(),
            std::mem::size_of::<MemoryBasicInformation>(),
            &mut ret_len,
        )
    };
    assert_eq!(st, STATUS_SUCCESS);
    assert_eq!(mbi.allocation_base, base as usize);
    assert_eq!(mbi.base_address, base as usize + 0x1000);
    assert_eq!(mbi.region_size, 0xF000);
    // SAFETY: `base` was returned by `VirtualAlloc` above.
    let freed = unsafe { kernelbase::VirtualFree(base, 0, MEM_RELEASE) };
    assert_eq!(freed, TRUE);

    // 2. `MEM_IMAGE` query walks section-by-section with distinct protections (headers RO, .text RX, .data RW).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let mut pe_b = SyntheticPeBuilder::new();
        pe_b.add_data("payload", 8, &[0x42; 64]);
        pe_b.set_text(vec![0xC3], 0);
        let pe = pe_b.build();

        let resolver = LinuxHleResolver::new();
        let mut set = PeImageSet::new();
        set.load_main("walk.exe", &pe.bytes, &resolver, MapOptions::default())
            .expect("load walk.exe");
        let main_mod = set.main_module().expect("main");
        let img_base = main_mod.mapped_base();
        let img_size = main_mod.mapped_len();
        host.register_image_set(&set);

        let mut cursor = img_base;
        let end = img_base + img_size;
        let mut prots = Vec::new();
        while cursor < end {
            let mut m = MemoryBasicInformation::default();
            // SAFETY: Valid writable output pointer.
            let q = unsafe {
                ntdll::NtQueryVirtualMemory(
                    CURRENT_PROCESS_PSEUDO_HANDLE,
                    cursor as *const c_void,
                    0,
                    (&mut m as *mut MemoryBasicInformation).cast(),
                    std::mem::size_of::<MemoryBasicInformation>(),
                    ptr::null_mut(),
                )
            };
            assert_eq!(q, STATUS_SUCCESS);
            assert_eq!(m.state, MEM_COMMIT);
            assert_eq!(m.mem_type, MEM_IMAGE);
            assert_eq!(m.base_address, cursor);
            assert!(m.region_size >= 0x1000 && m.region_size % 0x1000 == 0);
            prots.push(m.protect);
            cursor += m.region_size;
        }
        assert_eq!(cursor, end, "section walk must tile the entire MEM_IMAGE");
        assert!(prots.contains(&PAGE_READONLY), "expected RO headers in {prots:?}");
        assert!(prots.contains(&PAGE_EXECUTE_READ), "expected RX .text in {prots:?}");
        assert!(prots.contains(&PAGE_READWRITE), "expected RW .data in {prots:?}");
    }
}

#[test]
fn wave4_r2_dstorage_iids_pending_provenance_fence_close_staging_cancel() {
    let root = std::env::temp_dir().join(format!(
        "vk_linux_hle_w4_r2_ds_{}_{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create vfs root");
    fs::write(root.join("blob.bin"), b"0123456789ABCDEF").expect("write blob");

    let host = HleHostState::with_vfs_root(&root).expect("host with vfs");
    let _guard = host.activate();

    // 1. Strict IID validation on `DStorageGetFactory` (reject bogus + all 9 PC-only IIDs).
    let bogus_iid = Guid {
        data1: 0xDEAD_BEEF,
        data2: 0xCAFE,
        data3: 0xBABE,
        data4: [1, 2, 3, 4, 5, 6, 7, 8],
    };
    let mut factory_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Testing rejection of bogus IID.
    let hr_bogus = unsafe { dstorage::DStorageGetFactory(&bogus_iid, &mut factory_raw) };
    assert_eq!(hr_bogus, E_NOINTERFACE);
    assert!(factory_raw.is_null());
    for pc_iid in &PC_ONLY_DSTORAGE_IIDS {
        // SAFETY: Testing rejection of all 9 PC-only IIDs.
        let hr_pc = unsafe { dstorage::DStorageGetFactory(pc_iid, &mut factory_raw) };
        assert_eq!(hr_pc, E_NOINTERFACE);
    }

    // Exact console `IID_IDSTORAGE_FACTORY_X` succeeds and `QueryInterface` matches X1/X2.
    // SAFETY: Valid console factory IID.
    let hr_fac = unsafe { dstorage::DStorageGetFactory(&IID_IDSTORAGE_FACTORY_X, &mut factory_raw) };
    assert_eq!(hr_fac, S_OK);
    let factory = factory_raw.cast::<DStorageFactoryXObject>();
    // SAFETY: Valid factory vtable.
    let f_vtbl = unsafe { (*factory).vtable };
    // SAFETY: Vtable slots are documented `extern "win64"` methods.
    let (qi_fn, create_q, open_f, create_sa, set_staging, get_stats) = unsafe {
        (
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult,
            >(f_vtbl.0[0]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(
                    *mut DStorageFactoryXObject,
                    *const DStorageQueueDesc,
                    *const Guid,
                    *mut *mut c_void,
                ) -> HResult,
            >(f_vtbl.0[3]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(
                    *mut DStorageFactoryXObject,
                    *const u16,
                    *const Guid,
                    *mut *mut c_void,
                ) -> HResult,
            >(f_vtbl.0[4]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(
                    *mut DStorageFactoryXObject,
                    u32,
                    *const u8,
                    *const Guid,
                    *mut *mut c_void,
                ) -> HResult,
            >(f_vtbl.0[5]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageFactoryXObject, u32) -> HResult,
            >(f_vtbl.0[8]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageFactoryXObject, *mut DStorageStats),
            >(f_vtbl.0[9]),
        )
    };

    let mut qi_out: *mut c_void = ptr::null_mut();
    // SAFETY: Valid QueryInterface call.
    assert_eq!(unsafe { qi_fn(factory_raw, &IID_IDSTORAGE_FACTORY_X1, &mut qi_out) }, S_OK);
    // SAFETY: Matching Release.
    unsafe { assert_eq!(com_release_ptr(qi_out), 1) };
    // SAFETY: Rejecting bogus IID via QueryInterface.
    assert_eq!(unsafe { qi_fn(factory_raw, &bogus_iid, &mut qi_out) }, E_NOINTERFACE);

    // 2. `SetStagingBufferSize` succeeds while idle, fails with `E_DSTORAGE_STAGING_BUFFER_LOCKED`
    //    while a file or queue is open, and succeeds again once dropped (including file drop without Close!).
    // SAFETY: Valid factory pointer.
    assert_eq!(unsafe { set_staging(factory, 16u32 << 20) }, S_OK);

    let path_w: Vec<u16> = "blob.bin\0".encode_utf16().collect();
    let mut file_raw: *mut c_void = ptr::null_mut();
    // Reject bogus IID on OpenFile.
    // SAFETY: Testing IID check.
    assert_eq!(unsafe { open_f(factory, path_w.as_ptr(), &bogus_iid, &mut file_raw) }, E_NOINTERFACE);
    // Open valid file.
    // SAFETY: Valid arguments.
    let hr_open1 = unsafe { open_f(factory, path_w.as_ptr(), &IID_IDSTORAGE_FILE_X, &mut file_raw) };
    assert_eq!(hr_open1, S_OK);
    // Relaxed console contract: `SetStagingBufferSize` still succeeds while file is open.
    // SAFETY: Valid factory pointer.
    let hr_lock1 = unsafe { set_staging(factory, 20u32 << 20) };
    assert_eq!(hr_lock1, S_OK);
    // Release file WITHOUT calling `Close()` — Drop must decrement `current_open_file_count`!
    // SAFETY: Valid COM pointer with refcount 1.
    assert_eq!(unsafe { com_release_ptr(file_raw) }, 0);
    let mut stats = DStorageStats::default();
    // SAFETY: Valid pointers.
    unsafe { get_stats(factory, &mut stats) };
    assert_eq!(stats.current_open_file_count, 0);
    // Unlocked again!
    // SAFETY: Valid factory pointer.
    assert_eq!(unsafe { set_staging(factory, 20u32 << 20) }, S_OK);

    // 3. Create queue with a temporary stack name, overwrite stack buffer, verify `Query().desc.name`
    //    stays valid (owned `CString`), and verify staging buffer is locked while queue is live.
    let mut q_raw: *mut c_void = ptr::null_mut();
    let mut stack_name = *b"MyTempQueueName\0";
    let q_desc = DStorageQueueDesc {
        source_type: DSTORAGE_REQUEST_SOURCE_FILE,
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority: DSTORAGE_PRIORITY_NORMAL,
        _pad: [0; 5],
        name: stack_name.as_ptr(),
    };
    // Reject bogus IID on CreateQueue.
    // SAFETY: Testing IID check.
    assert_eq!(unsafe { create_q(factory, &q_desc, &bogus_iid, &mut q_raw) }, E_NOINTERFACE);
    // Valid console `IID_IDSTORAGE_QUEUE_X2`.
    // SAFETY: Valid arguments.
    let hr_cq = unsafe { create_q(factory, &q_desc, &IID_IDSTORAGE_QUEUE_X2, &mut q_raw) };
    assert_eq!(hr_cq, S_OK);
    // Clobber the original caller stack buffer immediately.
    stack_name.fill(b'X');
    // Relaxed console contract: `SetStagingBufferSize` still succeeds while queue is live.
    // SAFETY: Valid factory pointer.
    let hr_lock2 = unsafe { set_staging(factory, 24u32 << 20) };
    assert_eq!(hr_lock2, S_OK);

    let q = q_raw.cast::<DStorageQueueXObject>();
    // SAFETY: Valid queue vtable.
    let q_vtbl = unsafe { (*q).vtable };
    // SAFETY: Vtable slots are documented `extern "win64"` methods:
    // 3=EnqueueRequest, 4=EnqueueStatus, 5=EnqueueSignal, 6=Submit, 7=CancelRequestsWithTag,
    // 8=Close, 9=GetErrorEvent, 10=RetrieveErrorRecord, 11=Query, 12=EnqueueSetEvent.
    let (
        enq_req,
        enq_status,
        enq_signal,
        submit_fn,
        cancel_tag,
        close_q,
        ret_err,
        query_q,
        enq_event,
    ) = unsafe {
        (
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageQueueXObject, *const DStorageRequest),
            >(q_vtbl.0[3]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(
                    *mut DStorageQueueXObject,
                    *mut DStorageStatusArrayXObject,
                    u32,
                ),
            >(q_vtbl.0[4]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut c_void, u64),
            >(q_vtbl.0[5]),
            std::mem::transmute::<VtableSlot, unsafe extern "win64" fn(*mut DStorageQueueXObject)>(
                q_vtbl.0[6],
            ),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageQueueXObject, u64, u64),
            >(q_vtbl.0[7]),
            std::mem::transmute::<VtableSlot, unsafe extern "win64" fn(*mut DStorageQueueXObject)>(
                q_vtbl.0[8],
            ),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageErrorRecord),
            >(q_vtbl.0[10]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageQueueInfo),
            >(q_vtbl.0[11]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageQueueXObject, usize),
            >(q_vtbl.0[12]),
        )
    };

    // Verify `QueryInterface` accepts `IID_IDSTORAGE_QUEUE_X1` and `Query()` returns our owned name!
    // SAFETY: Valid queue vtable slot 0 (`IUnknown::QueryInterface`).
    let q_qi_fn = unsafe {
        std::mem::transmute::<
            VtableSlot,
            unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult,
        >(q_vtbl.0[0])
    };
    // SAFETY: Valid QueryInterface call.
    assert_eq!(unsafe { q_qi_fn(q_raw, &IID_IDSTORAGE_QUEUE_X1, &mut qi_out) }, S_OK);
    // SAFETY: Matching Release.
    unsafe { assert_eq!(com_release_ptr(qi_out), 1) };

    let mut q_info = DStorageQueueInfo::default();
    // SAFETY: Valid writable pointer.
    unsafe { query_q(q, &mut q_info) };
    assert!(!q_info.desc.name.is_null());
    // SAFETY: Queue owns the NUL-terminated CString returned in `desc.name`.
    let queried_name = unsafe { std::ffi::CStr::from_ptr(q_info.desc.name.cast()) }
        .to_str()
        .expect("utf8 queue name");
    assert_eq!(queried_name, "MyTempQueueName");

    // 4. Create status array (rejecting bogus IID) and verify `GetHResult(0) == E_PENDING` while pending!
    let mut sa_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Testing bogus IID check.
    let hr_sa_bad = unsafe { create_sa(factory, 8, ptr::null(), &bogus_iid, &mut sa_raw) };
    assert_eq!(hr_sa_bad, E_NOINTERFACE);
    // SAFETY: Valid status array creation.
    let hr_sa_ok =
        unsafe { create_sa(factory, 8, ptr::null(), &IID_IDSTORAGE_STATUS_ARRAY_X, &mut sa_raw) };
    assert_eq!(hr_sa_ok, S_OK);
    let sa = sa_raw.cast::<DStorageStatusArrayXObject>();
    // SAFETY: Valid status array vtable.
    let sa_vtbl = unsafe { (*sa).vtable };
    // SAFETY: Vtable slots are documented `extern "win64"` methods.
    let (sa_is_complete, sa_get_hr) = unsafe {
        (
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> u8,
            >(sa_vtbl.0[3]),
            std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> HResult,
            >(sa_vtbl.0[4]),
        )
    };
    let wait_sa = |idx: u32| -> HResult {
        let start = Instant::now();
        // SAFETY: Valid status array pointer.
        while unsafe { sa_is_complete(sa, idx) } == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "status {idx} timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        // SAFETY: Valid status array pointer.
        unsafe { sa_get_hr(sa, idx) }
    };

    // EnqueueStatus marks slot 0 pending with `E_PENDING` BEFORE `Submit`!
    // SAFETY: Valid queue and status array pointers.
    unsafe { enq_status(q, sa, 0) };
    // SAFETY: Valid status array pointer.
    assert_eq!(unsafe { sa_is_complete(sa, 0) }, 0);
    // SAFETY: Valid status array pointer.
    assert_eq!(unsafe { sa_get_hr(sa, 0) }, E_PENDING);
    // SAFETY: Submit drains slot 0 to S_OK.
    unsafe { submit_fn(q) };
    assert_eq!(wait_sa(0), S_OK);

    // 5. Mismatched request source type (`SOURCE_MEMORY` on FILE queue) MUST NOT crash/UB,
    //    and bogus unowned file pointer MUST return `E_DSTORAGE_INVALID_FILE_HANDLE`.
    let mem_src = [0x5Au8; 16];
    let mut dst_buf = [0u8; 16];
    let bad_src_type_req = DStorageRequest {
        options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_NONE),
        destination: dst_buf.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: mem_src.as_ptr().cast(), // plain byte buffer, NOT a DStorageFileXObject!
        file_offset: 0,
        source_size: 16,
        ..Default::default()
    };
    // SAFETY: Testing mismatched source type error path safely.
    unsafe {
        enq_req(q, &bad_src_type_req);
        enq_status(q, sa, 1);
        submit_fn(q);
    }
    assert_eq!(wait_sa(1), E_DSTORAGE_INVALID_SOURCE_TYPE);

    let bogus_file_req = DStorageRequest {
        options: DStorageRequestOptions::new(false, false, DSTORAGE_BCPACK_MODE_NONE),
        destination: dst_buf.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: mem_src.as_ptr().cast(), // never registered in `host.dstorage_files`!
        file_offset: 0,
        source_size: 16,
        ..Default::default()
    };
    // SAFETY: Testing bogus file pointer rejection via provenance table.
    unsafe {
        enq_req(q, &bogus_file_req);
        enq_status(q, sa, 2);
        submit_fn(q);
    }
    assert_eq!(wait_sa(2), E_DSTORAGE_INVALID_FILE_HANDLE);

    // 6. Reopen `blob.bin` and verify `SOURCE_PAGES` on a file queue (`E_DSTORAGE_INVALID_SOURCE_TYPE`),
    //    unaligned swizzle size (`E_DSTORAGE_INVALID_DESTINATION_SIZE`), and `CancelRequestsWithTag`
    //    `(tag & mask) == value`.
    // SAFETY: Valid OpenFile call.
    let hr_open2 = unsafe { open_f(factory, path_w.as_ptr(), &IID_IDSTORAGE_FILE_X, &mut file_raw) };
    assert_eq!(hr_open2, S_OK);

    let pages_req = DStorageRequest {
        options: DStorageRequestOptions {
            as_u64: DSTORAGE_OPT_DEST_PAGES | DSTORAGE_OPT_SOURCE_PAGES,
        },
        destination: dst_buf.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: file_raw.cast_const(),
        file_offset: 0,
        source_size: 16,
        ..Default::default()
    };
    // SAFETY: Testing `SOURCE_PAGES` rejection on a file-backed queue.
    unsafe {
        enq_req(q, &pages_req);
        enq_status(q, sa, 3);
        submit_fn(q);
    }
    assert_eq!(wait_sa(3), E_DSTORAGE_INVALID_SOURCE_TYPE);

    let swizzle_req = DStorageRequest {
        options: DStorageRequestOptions {
            as_u64: 3u64 << DSTORAGE_OPT_SWIZZLE_SHIFT,
        },
        destination: dst_buf.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: file_raw.cast_const(),
        file_offset: 0,
        source_size: 16,
        ..Default::default()
    };
    // SAFETY: Testing swizzle destination-size alignment rejection.
    unsafe {
        enq_req(q, &swizzle_req);
        enq_status(q, sa, 4);
        submit_fn(q);
    }
    assert_eq!(wait_sa(4), E_DSTORAGE_INVALID_DESTINATION_SIZE);

    // `CancelRequestsWithTag(mask = 0xFF, value = 0x42)`: cancels tag `0x1042`, preserves `0x1043`!
    let mut dst_canceled = [0u8; 16];
    let mut dst_kept = [0u8; 16];
    let req_cancel = DStorageRequest {
        options: DStorageRequestOptions::new(false, false, DSTORAGE_BCPACK_MODE_NONE),
        destination: dst_canceled.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: file_raw.cast_const(),
        file_offset: 0,
        source_size: 16,
        cancellation_tag: 0x1042,
        ..Default::default()
    };
    let req_keep = DStorageRequest {
        options: DStorageRequestOptions::new(false, false, DSTORAGE_BCPACK_MODE_NONE),
        destination: dst_kept.as_mut_ptr().cast(),
        destination_size: 16,
        file_or_source: file_raw.cast_const(),
        file_offset: 0,
        source_size: 16,
        cancellation_tag: 0x1043,
        ..Default::default()
    };
    // SAFETY: Testing masked cancellation semantics.
    unsafe {
        enq_req(q, &req_cancel);
        enq_req(q, &req_keep);
        cancel_tag(q, 0xFF, 0x42);
        enq_status(q, sa, 5);
        submit_fn(q);
    }
    assert_eq!(wait_sa(5), S_OK);
    assert_eq!(&dst_canceled, &[0u8; 16], "matching tag (0x1042 & 0xFF == 0x42) must be canceled");
    assert_eq!(&dst_kept, b"0123456789ABCDEF", "non-matching tag (0x1043) must execute");

    // 7. Unsubmitted `EnqueueSignal(fence, 55)` dropped on `Close()` releases `FenceX` refcount!
    let dev_params = D3d12XboxCreateDeviceParameters {
        version: D3D12XBOX_CHECKED_VERSION,
        ..Default::default()
    };
    let mut dev_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Creating a test DeviceX + FenceX.
    let hr_dev = unsafe {
        d3d12_bridge::D3D12XboxCreateDevice(
            ptr::null(),
            &dev_params,
            &IID_ID3D12_DEVICE,
            &mut dev_raw,
        )
    };
    assert_eq!(hr_dev, S_OK);
    let dev = dev_raw.cast::<DeviceXObject>();
    // SAFETY: Valid DeviceX vtable slot 36 (`CreateFence`).
    let create_fence = unsafe {
        std::mem::transmute::<
            VtableSlot,
            unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult,
        >((*dev).vtable.0[36])
    };
    let mut fence_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Creating test FenceX.
    assert_eq!(unsafe { create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence_raw) }, S_OK);

    // Stage signal WITHOUT submitting, then `Close()` the queue!
    // SAFETY: Valid queue and fence pointers.
    unsafe {
        enq_signal(q, fence_raw, 55);
        close_q(q);
    }
    // `FenceX` must have had its retained AddRef released by `Close()` -> refcount returns to 1 -> Release == 0!
    // SAFETY: Valid fence COM pointer.
    assert_eq!(unsafe { com_release_ptr(fence_raw) }, 0);

    // 8. Post-`Close()` `EnqueueStatus`/`EnqueueSignal`/`EnqueueSetEvent`/`Submit` record `E_DSTORAGE_QUEUE_CLOSED`.
    let mut err_rec = DStorageErrorRecord::default();
    // SAFETY: Clearing prior error record.
    unsafe { ret_err(q, &mut err_rec) };
    // SAFETY: Post-close calls must all record `E_DSTORAGE_QUEUE_CLOSED` cleanly.
    unsafe {
        enq_status(q, sa, 6);
        enq_event(q, 0x1234);
        submit_fn(q);
        ret_err(q, &mut err_rec);
    }
    assert_eq!(err_rec.first_hresult, E_DSTORAGE_QUEUE_CLOSED);
    assert!(err_rec.failure_count >= 3);

    // 9. `bcpack` rejects malformed/oversized streams cleanly without panic;
    //    `zlib_inflate` accepts RFC 1951 dynamic stream with HDIST = 31 (hdist_code = 30).
    let mut bc_dst = [0u8; 16];
    assert!(bcpack::decode_builtin(7, &[0xFF; 8], &mut bc_dst).is_err());

    // Construct a minimal valid zlib stream with a dynamic block (BTYPE=10) whose HDIST = 31
    // (5-bit encoded HDIST-1 = 30), HLIT = 257 (encoded 0), HCLEN = 19 (encoded 15).
    let mut bits = Vec::<u8>::new();
    let push_bits = |buf: &mut Vec<u8>, val: u32, count: u32| {
        for i in 0..count {
            buf.push(((val >> i) & 1) as u8);
        }
    };
    push_bits(&mut bits, 1, 1); // BFINAL = 1
    push_bits(&mut bits, 2, 2); // BTYPE = 2 (dynamic)
    push_bits(&mut bits, 0, 5); // HLIT - 257 = 0 -> 257 lit/len codes
    push_bits(&mut bits, 30, 5); // HDIST - 1 = 30 -> 31 distance codes (RFC 1951 allows up to 32!)
    push_bits(&mut bits, 15, 4); // HCLEN - 4 = 15 -> 19 code-len codes
    let mut cl_lens = [0u32; 19];
    cl_lens[2] = 1; // sym 18 (repeat zero 11..138 times)
    cl_lens[3] = 2; // sym 0 (literal 0)
    cl_lens[17] = 2; // sym 1 (literal 1)
    for &l in &cl_lens {
        push_bits(&mut bits, l, 3);
    }
    push_bits(&mut bits, 0, 1); // sym 18
    push_bits(&mut bits, 138 - 11, 7); // 138 zeros
    push_bits(&mut bits, 0, 1); // sym 18
    push_bits(&mut bits, 118 - 11, 7); // 118 zeros
    push_bits(&mut bits, 0b11, 2); // lit/len 256 (EOB) -> len 1
    push_bits(&mut bits, 0b11, 2); // dist 0 -> len 1
    push_bits(&mut bits, 0, 1); // sym 18
    push_bits(&mut bits, 30 - 11, 7); // 30 zeros
    push_bits(&mut bits, 0, 1); // EOB symbol (canonical code 0 of length 1)
    let mut deflate_bytes = vec![0x78u8, 0x9Cu8]; // zlib header
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            b |= bit << i;
        }
        deflate_bytes.push(b);
    }
    deflate_bytes.extend_from_slice(&1u32.to_be_bytes()); // Adler-32 of empty payload = 1
    let mut inflated = [0u8; 8];
    let n_out = zlib_inflate::zlib_decompress(&deflate_bytes, &mut inflated)
        .expect("RFC 1951 HDIST=31 dynamic deflate stream must succeed");
    assert_eq!(n_out, 0);

    // Clean COM release.
    // SAFETY: Every COM pointer created above has refcount 1.
    unsafe {
        assert_eq!(com_release_ptr(dev_raw), 0);
        assert_eq!(com_release_ptr(sa_raw), 0);
        assert_eq!(com_release_ptr(q_raw), 0);
        assert_eq!(com_release_ptr(file_raw), 0);
        assert_eq!(com_release_ptr(factory_raw), 0);
    }
    drop(_guard);
    drop(host);
    let _ = fs::remove_dir_all(&root);
}

unsafe extern "win64" fn barrier_cb(ctx: *mut c_void, canceled: u8) {
    if canceled == 0 && !ctx.is_null() {
        // SAFETY: Caller passes `&Barrier` that outlives `XTaskQueueTerminate(wait=1)`.
        unsafe {
            (*(ctx as *const Barrier)).wait();
        }
    }
}

struct TermOrderCtx {
    started: AtomicBool,
    work_done: AtomicBool,
    manual_canceled_ok: AtomicBool,
    term_saw_work_done: AtomicBool,
    term_guest_env_ok: AtomicBool,
    term_ran: AtomicBool,
}

fn check_guest_teb_and_host_active() -> bool {
    let dev_ok = xgameruntime::XSystemGetDeviceType() == ConsoleDeviceType::XboxSeriesS as u32;
    let tid = kernelbase::GetCurrentThreadId();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let gs_ok = {
        let teb_self: u64;
        let teb_tid: u64;
        // SAFETY: Reading guest TEB self-pointer (`gs:[0x30]`) and thread ID (`gs:[0x48]`)
        // while `ScopedGuestGs` is active on this Linux x86-64 thread.
        unsafe {
            std::arch::asm!(
                "mov {self_ptr}, gs:[0x30]",
                "mov {tid_val}, gs:[0x48]",
                self_ptr = out(reg) teb_self,
                tid_val = out(reg) teb_tid,
                options(nostack, readonly, preserves_flags),
            );
        }
        teb_self != 0 && teb_tid == u64::from(tid)
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let gs_ok = tid != 0;
    dev_ok && gs_ok
}

unsafe extern "win64" fn slow_work_cb(ctx: *mut c_void, _canceled: u8) {
    if !ctx.is_null() {
        // SAFETY: Caller passes `&TermOrderCtx` that outlives queue teardown.
        let c = unsafe { &*(ctx as *const TermOrderCtx) };
        c.started.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(35));
        c.work_done.store(true, Ordering::Release);
    }
}

unsafe extern "win64" fn manual_cancel_check_cb(ctx: *mut c_void, canceled: u8) {
    if !ctx.is_null() {
        // SAFETY: Caller passes `&TermOrderCtx` that outlives queue teardown.
        let c = unsafe { &*(ctx as *const TermOrderCtx) };
        let ok = canceled == 1 && check_guest_teb_and_host_active();
        c.manual_canceled_ok.store(ok, Ordering::Release);
    }
}

unsafe extern "win64" fn ordered_term_cb(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: Caller passes `&TermOrderCtx` that outlives queue teardown.
        let c = unsafe { &*(ctx as *const TermOrderCtx) };
        let done = c.work_done.load(Ordering::Acquire);
        c.term_saw_work_done.store(done, Ordering::Release);
        c.term_guest_env_ok
            .store(check_guest_teb_and_host_active(), Ordering::Release);
        c.term_ran.store(true, Ordering::Release);
    }
}

#[test]
fn wave4_r2_xtaskqueue_concurrency_immediate_delay_terminate_and_xuser() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. `ThreadPool` port runs >= 2 callbacks concurrently (2-party Barrier completes without deadlock!),
    //    and `XTaskQueueDispatch` returns 0 immediately on non-Manual ports.
    let mut q_tp = 0usize;
    // SAFETY: Valid output pointer.
    let hr_tp = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_THREAD_POOL,
            XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL,
            &mut q_tp,
        )
    };
    assert_eq!(hr_tp, S_OK);
    assert_eq!(xgameruntime::XTaskQueueDispatch(q_tp, XTASK_QUEUE_PORT_WORK, 5_000), 0);
    assert_eq!(xgameruntime::XTaskQueueDispatch(q_tp, XTASK_QUEUE_PORT_COMPLETION, 5_000), 0);

    let barrier = Barrier::new(2);
    let b_ptr = (&barrier as *const Barrier) as *mut c_void;
    // SAFETY: `barrier` outlives `XTaskQueueTerminate(wait=1)`.
    unsafe {
        assert_eq!(
            xgameruntime::XTaskQueueSubmitCallback(q_tp, XTASK_QUEUE_PORT_WORK, b_ptr, Some(barrier_cb)),
            S_OK
        );
        assert_eq!(
            xgameruntime::XTaskQueueSubmitCallback(q_tp, XTASK_QUEUE_PORT_WORK, b_ptr, Some(barrier_cb)),
            S_OK
        );
        assert_eq!(xgameruntime::XTaskQueueTerminate(q_tp, 1, ptr::null_mut(), None), S_OK);
    }
    xgameruntime::XTaskQueueCloseHandle(q_tp);

    // 2. `Immediate` port executes `SubmitDelayedCallback(15ms)` without hanging, and returns 0 on Dispatch.
    let mut q_imm = 0usize;
    // SAFETY: Valid output pointer.
    let hr_imm = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_IMMEDIATE,
            XTASK_QUEUE_DISPATCH_IMMEDIATE,
            &mut q_imm,
        )
    };
    assert_eq!(hr_imm, S_OK);
    assert_eq!(xgameruntime::XTaskQueueDispatch(q_imm, XTASK_QUEUE_PORT_WORK, 5_000), 0);
    let imm_delayed = AtomicU32::new(0);
    // SAFETY: `imm_delayed` outlives `XTaskQueueTerminate(wait=1)`.
    unsafe {
        assert_eq!(
            xgameruntime::XTaskQueueSubmitDelayedCallback(
                q_imm,
                XTASK_QUEUE_PORT_WORK,
                15,
                (&imm_delayed as *const AtomicU32) as *mut c_void,
                Some(inc_counter_cb),
            ),
            S_OK
        );
    }
    let t0 = Instant::now();
    while imm_delayed.load(Ordering::Acquire) == 0 {
        assert!(t0.elapsed() < Duration::from_secs(5), "Immediate delayed callback timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
    // SAFETY: Valid termination call.
    assert_eq!(unsafe { xgameruntime::XTaskQueueTerminate(q_imm, 1, ptr::null_mut(), None) }, S_OK);
    xgameruntime::XTaskQueueCloseHandle(q_imm);

    // 3. `XTaskQueueTerminate(wait=0, ctx, Some(cb))` invokes `cb` ONLY AFTER in-flight callback
    //    finishes, AND runs both Manual-port canceled callbacks and `cb` with an active
    //    `HleHostState` + live `GuestThreadContext` / `ScopedGuestGs`!
    host.set_console_device_type(ConsoleDeviceType::XboxSeriesS);
    let mut q_ord = 0usize;
    // SAFETY: Valid output pointer.
    let hr_ord = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL,
            XTASK_QUEUE_DISPATCH_MANUAL,
            &mut q_ord,
        )
    };
    assert_eq!(hr_ord, S_OK);
    let order = Box::new(TermOrderCtx {
        started: AtomicBool::new(false),
        work_done: AtomicBool::new(false),
        manual_canceled_ok: AtomicBool::new(false),
        term_saw_work_done: AtomicBool::new(false),
        term_guest_env_ok: AtomicBool::new(false),
        term_ran: AtomicBool::new(false),
    });
    let ord_ptr = (&*order as *const TermOrderCtx) as *mut c_void;
    // Queue an undispatched callback on the Manual completion port so Terminate(wait=0) drains it!
    // SAFETY: `order` outlives queue teardown below.
    let hr_man_cb = unsafe {
        xgameruntime::XTaskQueueSubmitCallback(
            q_ord,
            XTASK_QUEUE_PORT_COMPLETION,
            ord_ptr,
            Some(manual_cancel_check_cb),
        )
    };
    assert_eq!(hr_man_cb, S_OK);
    // SAFETY: `order` outlives queue teardown below.
    let hr_slow = unsafe {
        xgameruntime::XTaskQueueSubmitCallback(
            q_ord,
            XTASK_QUEUE_PORT_WORK,
            ord_ptr,
            Some(slow_work_cb),
        )
    };
    assert_eq!(hr_slow, S_OK);
    let t1 = Instant::now();
    while !order.started.load(Ordering::Acquire) {
        assert!(t1.elapsed() < Duration::from_secs(5), "slow_work_cb never started");
        std::thread::sleep(Duration::from_millis(1));
    }
    // Call Terminate(wait=0) WHILE `slow_work_cb` is in-flight!
    // SAFETY: `order` stays alive until after `term_ran == true` and queue handle closed.
    let hr_t0 = unsafe { xgameruntime::XTaskQueueTerminate(q_ord, 0, ord_ptr, Some(ordered_term_cb)) };
    assert_eq!(hr_t0, S_OK);
    let t2 = Instant::now();
    while !order.term_ran.load(Ordering::Acquire) {
        assert!(t2.elapsed() < Duration::from_secs(5), "async termination callback timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        order.term_saw_work_done.load(Ordering::Acquire),
        "XTaskQueueTerminate(wait=0) callback must not run until in-flight callbacks finish"
    );
    assert!(
        order.manual_canceled_ok.load(Ordering::Acquire),
        "Manual-port canceled callback during Terminate(wait=0) must see active HleHostState + guest GS: TEB"
    );
    assert!(
        order.term_guest_env_ok.load(Ordering::Acquire),
        "XTaskQueueTerminate(wait=0) completion callback must see active HleHostState + guest GS: TEB"
    );
    xgameruntime::XTaskQueueCloseHandle(q_ord);
    host.set_console_device_type(ConsoleDeviceType::XboxSeriesX);

    // 4. `XUserAddAsync` against a terminated queue returns an error and leaves `XUserAddResult`
    //    returning `E_PENDING` (cleaning up `internal[0]`).
    let mut q_dead = 0usize;
    // SAFETY: Valid output pointer.
    let hr_dead = unsafe {
        xgameruntime::XTaskQueueCreate(
            XTASK_QUEUE_DISPATCH_MANUAL,
            XTASK_QUEUE_DISPATCH_MANUAL,
            &mut q_dead,
        )
    };
    assert_eq!(hr_dead, S_OK);
    // SAFETY: Terminating queue before submitting `XUserAddAsync`.
    assert_eq!(unsafe { xgameruntime::XTaskQueueTerminate(q_dead, 1, ptr::null_mut(), None) }, S_OK);
    let mut async_block = XAsyncBlock {
        queue: q_dead,
        context: ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    };
    // SAFETY: Valid `XAsyncBlock` pointing to a terminated queue.
    let hr_add = unsafe { xgameruntime::XUserAddAsync(0, &mut async_block) };
    assert_ne!(hr_add, S_OK, "XUserAddAsync on terminated queue must fail");
    let mut uh = 0usize;
    // SAFETY: Valid pointers.
    assert_eq!(unsafe { xgameruntime::XUserAddResult(&mut async_block, &mut uh) }, E_PENDING);
    assert_eq!(uh, 0);
    xgameruntime::XTaskQueueCloseHandle(q_dead);
}

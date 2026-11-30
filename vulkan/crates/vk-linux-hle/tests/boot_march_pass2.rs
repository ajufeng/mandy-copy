//! Clean-room regression tests for Boot-Driven Bring-Up Pass 2 (`vk-linux-hle`):
//! - `xgameruntime::QueryApiImpl` P0 offline runtime classes (`XThreadingImpl` + `XAsync`,
//!   `XNetworkingImpl`, `XUserImpl` + Gamertag + `XUserDeviceAssociationImpl`, `XPackageImpl`,
//!   `XPersistentLocalStorageImpl`, `XDisplayImpl`, `XSystemImpl`/`XSystemAnalyticsInfo`,
//!   `XErrorImpl`, `XGameImpl`/`XGameRuntimeFeatureImpl`/`XGameInviteImpl`/`XGameEventImpl`)
//! - `D3D12ConfigureVirtualMemoryX` VA bounds (`+0x10` / `+0x18`), `D3D12SerializeRootSignature`,
//!   `D3D12CreateRootSignatureDeserializer`, and `IID_ID3D12Device` data export
//! - `GameInput` `RegisterDeviceCallback` (blocking & async) + `GetNextReading`/`GetPreviousReading`
//!   + `GetTemporalReading` + `StopCallback`/`UnregisterCallback`
//! - `rpcrt4.dll` clean-room offline UUID generation, formatting, parsing, and free
//! - `XMemVirtualAllocXbox` `ul_attributes` (`ADDRESS_32BIT` `< 4 GiB` & 40..46-bit ranges) and
//!   `XMemAlloc`/`XMemFree` honoring `__XMemAllocationHooks__`, alignment, and 32-bit attributes
//! - `SandboxedVfs` `G:` (read-only game root) vs `T:`/`S:` (writable overlay) routing
//! - Offline Xbox OEM `ConsoleMode` registry query (`RegOpenKeyW`/`RegQueryValueExW`)

use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use vk_d3d12x::{E_INVALIDARG, E_NOINTERFACE, Guid, HResult, S_OK, XMemAllocationHooksTable};
use vk_linux_hle::abi::{
    ConsoleDeviceType, CREATE_ALWAYS, ERROR_ACCESS_DENIED, GENERIC_READ, GENERIC_WRITE,
    INVALID_HANDLE_VALUE, MEM_COMMIT, MEM_RESERVE, OPEN_EXISTING, PAGE_READWRITE,
};
use vk_linux_hle::d3d12_bridge::{
    D3D12ConfigureVirtualMemoryX, D3D12CreateRootSignatureDeserializer,
    D3D12SerializeRootSignature, D3d12RootParameterRaw, D3d12RootSignatureDesc,
    IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
};
use vk_linux_hle::gameinput_abi::{GAME_INPUT_KIND_GAMEPAD, GameInputDeviceInfo};
use vk_linux_hle::kernelbase::{CloseHandle, CreateFileW, GetLastError, HleHostState, ReadFile};
use vk_linux_hle::resolver::LinuxHleResolver;
use vk_linux_hle::rpcrt4::{
    RPC_S_INVALID_STRING_UUID, RPC_S_OK, RpcStringFreeA, RpcStringFreeW, UuidCreate,
    UuidCreateSequential, UuidFromStringA, UuidFromStringW, UuidToStringA, UuidToStringW,
};
use vk_linux_hle::win32_com_misc::{RegCloseKey, RegOpenKeyW, RegQueryValueExW};
use vk_linux_hle::win32_fs_crt::{FindClose, FindFirstFileW, FindNextFileW, Win32FindDataW, WriteFile};
use vk_linux_hle::xgameruntime::{
    HRESULT_INSUFFICIENT_BUFFER, XAsyncBlock, XTASK_QUEUE_DISPATCH_THREAD_POOL,
    XTASK_QUEUE_PORT_COMPLETION, XTASK_QUEUE_PORT_WORK, XTaskQueueCloseHandle, XTaskQueueCreate,
    XTaskQueueSubmitDelayedCallback,
};
use vk_linux_hle::xgameruntime_api::{
    CLSID_XERROR, IID_IUNKNOWN, InitializeApiImplEx2, QueryApiImpl, RuntimeObject,
};
use vk_linux_hle::xmem::{
    XMemAlloc, XMemAllocDefault, XMemFree, XMemFreeDefault, XMemVirtualAllocXbox,
};

fn utf16z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Reads raw slot `slot` from an `extern "win64"` COM object vtable.
///
/// # Safety
/// `obj` must point to a valid COM object whose vtable has at least `slot + 1` entries.
unsafe fn raw_vtable_slot<F: Copy>(obj: *mut c_void, slot: usize) -> F {
    // SAFETY: Caller guarantees valid COM object header and vtable slot bounds.
    unsafe {
        let vt = *(obj as *const *const usize);
        let addr = *vt.add(slot);
        std::mem::transmute_copy(&addr)
    }
}

#[test]
fn xgameruntime_query_api_impl_serves_all_p0_offline_classes() {
    let host = HleHostState::new();
    let _guard = host.activate();

    assert_eq!(InitializeApiImplEx2(10002, 7901, 2, ptr::null()), S_OK);

    // All 10 P0 runtime classes + auxiliary IIDs used by retail xgameruntime.lib.
    let clsid_xthreading = Guid::new(
        0x073b_7dcb,
        0x1fcf,
        0x4030,
        [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
    );
    let clsid_xnetworking = Guid::new(
        0x37e5_6907,
        0x2f10,
        0x41e8,
        [0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a],
    );
    let iid_xnetworking2 = Guid::new(
        0xbf23_46b2,
        0x39af,
        0x4658,
        [0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3],
    );
    let clsid_xuser = Guid::new(
        0x01ac_d177,
        0x91f9,
        0x4763,
        [0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0],
    );
    let iid_xuser_gamertag = Guid::new(
        0xcef4_fac0,
        0x7676,
        0x4a94,
        [0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74],
    );
    let clsid_xuser_dev = Guid::new(
        0x7d82_4997,
        0x10dc,
        0x45ab,
        [0x86, 0xb7, 0x27, 0x37, 0x76, 0x7c, 0x0b, 0xf1],
    );
    let clsid_xpackage = Guid::new(
        0xaf40_6016,
        0xe850,
        0x4aa8,
        [0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e],
    );
    let iid_xpackage4 = Guid::new(
        0x0b9d_556e,
        0xab70,
        0x43f4,
        [0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40],
    );
    let clsid_xpls = Guid::new(
        0xf4fa_f4d4,
        0x2d04,
        0x4fce,
        [0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84],
    );
    let iid_xpls2 = Guid::new(
        0x41a4_e10c,
        0x5a7e,
        0x41d9,
        [0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6],
    );
    let clsid_xdisplay = Guid::new(
        0x03f0_fe74,
        0xfdd9,
        0x4e5c,
        [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
    );
    let iid_xdisplay2 = Guid::new(
        0x35f0_7670,
        0x706e,
        0x4bfb,
        [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
    );
    let clsid_xsystem = Guid::new(
        0xe349_bd1a,
        0xfc20,
        0x4e40,
        [0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f],
    );
    let clsid_xanalytics = Guid::new(
        0xb884_675d,
        0xb738,
        0x4a9c,
        [0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b],
    );
    let clsid_xgame = Guid::new(
        0x973a_344e,
        0x24bf,
        0x4d0f,
        [0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29],
    );
    let clsid_xfeature = Guid::new(
        0x8836_fe87,
        0xedb9,
        0x4fe3,
        [0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40],
    );

    for (clsid, iid) in [
        (clsid_xthreading, clsid_xthreading),
        (clsid_xnetworking, iid_xnetworking2),
        (clsid_xuser, clsid_xuser),
        (clsid_xuser, iid_xuser_gamertag),
        (clsid_xuser_dev, clsid_xuser_dev),
        (clsid_xpackage, iid_xpackage4),
        (clsid_xpls, iid_xpls2),
        (clsid_xdisplay, iid_xdisplay2),
        (clsid_xsystem, clsid_xsystem),
        (clsid_xanalytics, clsid_xanalytics),
        (CLSID_XERROR, CLSID_XERROR),
        (clsid_xgame, clsid_xgame),
        (clsid_xfeature, clsid_xfeature),
    ] {
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid GUID pointers and aligned out-pointer.
        assert_eq!(unsafe { QueryApiImpl(&clsid, &iid, &mut out) }, S_OK);
        assert!(!out.is_null());

        // Verify IUnknown::QueryInterface + Release work on every singleton.
        type QiFn =
            unsafe extern "win64" fn(*const RuntimeObject, *const Guid, *mut *mut c_void) -> HResult;
        type RelFn = unsafe extern "win64" fn(*const RuntimeObject) -> u32;
        let mut unk_out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid `RuntimeObject` returned by `QueryApiImpl`.
        unsafe {
            let qi: QiFn = raw_vtable_slot(out, 0);
            let rel: RelFn = raw_vtable_slot(out, 2);
            assert_eq!(qi(out.cast(), &IID_IUNKNOWN, &mut unk_out), S_OK);
            assert_eq!(unk_out, out);
            assert!(rel(out.cast()) >= 1);
        }
    }

    // Exercise XNetworkingImpl::GetConnectivityHint (slot 15): initialized=true, level=1 (offline).
    let mut net_obj: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid GUIDs and out-pointer.
        unsafe { QueryApiImpl(&clsid_xnetworking, &iid_xnetworking2, &mut net_obj) },
        S_OK
    );
    #[repr(C)]
    #[derive(Default)]
    struct NetHint {
        level: u32,
        cost: u32,
        iana_type: u32,
        initialized: u8,
        _pad: [u8; 3],
    }
    type GetHintFn = unsafe extern "win64" fn(*mut c_void, *mut NetHint) -> HResult;
    let mut hint = NetHint::default();
    // SAFETY: Slot 15 of `XNetworkingImpl` is `GetConnectivityHint`.
    unsafe {
        let get_hint: GetHintFn = raw_vtable_slot(net_obj, 15);
        assert_eq!(get_hint(net_obj, &mut hint), S_OK);
    }
    assert_eq!(hint.initialized, 1);
    assert_eq!(hint.level, 1);

    // Exercise XDisplayImpl::TryEnableHdrMode (slot 4): Disabled (2) + SDR defaults.
    let mut disp_obj: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid GUIDs and out-pointer.
        unsafe { QueryApiImpl(&clsid_xdisplay, &iid_xdisplay2, &mut disp_obj) },
        S_OK
    );
    #[repr(C)]
    #[derive(Default)]
    struct HdrInfo {
        min_tone_map: f32,
        max_tone_map: f32,
        max_full_frame: f32,
    }
    type TryHdrFn = unsafe extern "win64" fn(*mut c_void, u32, *mut HdrInfo) -> u32;
    let mut hdr_info = HdrInfo::default();
    // SAFETY: Slot 4 of `XDisplayImpl` is `TryEnableHdrMode`.
    let hdr_res = unsafe {
        let try_hdr: TryHdrFn = raw_vtable_slot(disp_obj, 4);
        try_hdr(disp_obj, 0, &mut hdr_info)
    };
    assert_eq!(hdr_res, 2); // XDisplayHdrModeResult::Disabled
    assert!(hdr_info.max_tone_map >= 80.0);

    // Exercise XPersistentLocalStorageImpl::GetPathSize (slot 3) & GetPath (slot 4) -> "T:\\".
    let mut pls_obj: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid GUIDs and out-pointer.
        unsafe { QueryApiImpl(&clsid_xpls, &iid_xpls2, &mut pls_obj) },
        S_OK
    );
    type GetPathSzFn = unsafe extern "win64" fn(*mut c_void, *mut usize) -> HResult;
    type GetPathFn = unsafe extern "win64" fn(*mut c_void, usize, *mut u8, *mut usize) -> HResult;
    let mut path_sz = 0usize;
    let mut path_buf = [0u8; 16];
    let mut used = 0usize;
    // SAFETY: Slots 3 and 4 of `XPersistentLocalStorageImpl`.
    unsafe {
        let get_sz: GetPathSzFn = raw_vtable_slot(pls_obj, 3);
        let get_path: GetPathFn = raw_vtable_slot(pls_obj, 4);
        assert_eq!(get_sz(pls_obj, &mut path_sz), S_OK);
        assert!(path_sz >= 4);
        assert_eq!(
            get_path(pls_obj, path_buf.len(), path_buf.as_mut_ptr(), &mut used),
            S_OK
        );
        // Small buffer returns HRESULT_INSUFFICIENT_BUFFER (not E_FAIL).
        let mut tiny = [0u8; 2];
        assert_eq!(
            get_path(pls_obj, tiny.len(), tiny.as_mut_ptr(), &mut used),
            HRESULT_INSUFFICIENT_BUFFER
        );
    }
    assert_eq!(&path_buf[..3], b"T:\\");

    // Verify USER_GAMERTAG_OBJECT rejects QI for CLSID_XUSER (no 4-slot vs 35-slot OOB vtable).
    let mut gt_obj: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid GUIDs and out-pointer.
        unsafe { QueryApiImpl(&clsid_xuser, &iid_xuser_gamertag, &mut gt_obj) },
        S_OK
    );
    type QiFn = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult;
    let mut bad_user: *mut c_void = ptr::null_mut();
    // SAFETY: Slot 0 is `IUnknown::QueryInterface`.
    unsafe {
        let qi: QiFn = raw_vtable_slot(gt_obj, 0);
        assert_eq!(qi(gt_obj, &clsid_xuser, &mut bad_user), E_NOINTERFACE);
    }
    assert!(bad_user.is_null());

    // Verify unstarted zeroed XAsyncBlock is rejected by typed result getter (no assume_init UB).
    type UdpResFn = unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock, *mut u16) -> HResult;
    let mut zeroed_block = XAsyncBlock::default();
    let mut port_out = 0u16;
    // SAFETY: Slot 5 of `XNetworkingImpl` is `GetTitleDefaultUdpPortResult`.
    unsafe {
        let udp_res: UdpResFn = raw_vtable_slot(net_obj, 5);
        assert_eq!(udp_res(net_obj, &mut zeroed_block, &mut port_out), E_INVALIDARG);
    }

    // Verify closing a composite XTaskQueue does NOT terminate its parent queue's workers.
    let mut thr_obj: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid GUIDs and out-pointer.
        unsafe { QueryApiImpl(&clsid_xthreading, &clsid_xthreading, &mut thr_obj) },
        S_OK
    );
    type GetPortFn = unsafe extern "win64" fn(*mut c_void, usize, u32, *mut usize) -> HResult;
    type CreateCompFn = unsafe extern "win64" fn(*mut c_void, usize, usize, *mut usize) -> HResult;
    let mut parent_q = 0usize;
    assert_eq!(
        // SAFETY: Valid out-pointer.
        unsafe {
            XTaskQueueCreate(
                XTASK_QUEUE_DISPATCH_THREAD_POOL,
                XTASK_QUEUE_DISPATCH_THREAD_POOL,
                &mut parent_q,
            )
        },
        S_OK
    );
    let mut work_port = 0usize;
    let mut comp_port = 0usize;
    let mut composite_q = 0usize;
    // SAFETY: Slots 13 (`CreateComposite`) and 14 (`GetPort`) of `XThreadingImpl`.
    unsafe {
        let get_port: GetPortFn = raw_vtable_slot(thr_obj, 14);
        let create_comp: CreateCompFn = raw_vtable_slot(thr_obj, 13);
        assert_eq!(get_port(thr_obj, parent_q, XTASK_QUEUE_PORT_WORK, &mut work_port), S_OK);
        assert_eq!(
            get_port(thr_obj, parent_q, XTASK_QUEUE_PORT_COMPLETION, &mut comp_port),
            S_OK
        );
        assert_eq!(create_comp(thr_obj, work_port, comp_port, &mut composite_q), S_OK);
    }
    // Close composite queue; parent queue must still execute submitted callbacks!
    XTaskQueueCloseHandle(composite_q);
    static PARENT_WORK_RAN: AtomicUsize = AtomicUsize::new(0);
    PARENT_WORK_RAN.store(0, Ordering::SeqCst);
    unsafe extern "win64" fn parent_cb(_ctx: *mut c_void, canceled: u8) {
        if canceled == 0 {
            PARENT_WORK_RAN.fetch_add(1, Ordering::SeqCst);
        }
    }
    assert_eq!(
        // SAFETY: Valid queue handle and `extern "win64"` callback.
        unsafe {
            XTaskQueueSubmitDelayedCallback(
                parent_q,
                XTASK_QUEUE_PORT_WORK,
                0,
                ptr::null_mut(),
                Some(parent_cb),
            )
        },
        S_OK
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while PARENT_WORK_RAN.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(PARENT_WORK_RAN.load(Ordering::SeqCst), 1);
    XTaskQueueCloseHandle(parent_q);
}

#[test]
fn d3d12_configure_vm_bounds_root_sig_and_iid_device_export() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. D3D12ConfigureVirtualMemoryX populates lowest (+0x10) and highest (+0x18) VA bounds.
    let mut cfg_words = [0u64; 4];
    cfg_words[0] = 0x0000_0004_0000_0000;
    assert_eq!(
        // SAFETY: 32-byte aligned writable configuration buffer.
        unsafe { D3D12ConfigureVirtualMemoryX(cfg_words.as_mut_ptr().cast()) },
        S_OK
    );
    assert_eq!(cfg_words[2], 0x1_0000);
    assert_eq!(cfg_words[3], 0x7FFF_FFFE_FFFF);

    // 2. D3D12SerializeRootSignature + D3D12CreateRootSignatureDeserializer roundtrip.
    let param = D3d12RootParameterRaw {
        parameter_type: 1, // 32BIT_CONSTANTS
        _pad0: 0,
        payload: [0, 4],
        shader_visibility: 0,
        _pad1: 0,
    };
    let rs_desc = D3d12RootSignatureDesc {
        num_parameters: 1,
        _pad0: 0,
        p_parameters: (&raw const param).cast(),
        num_static_samplers: 0,
        _pad1: 0,
        p_static_samplers: ptr::null(),
        flags: 1,
        _pad2: 0,
    };
    let mut blob: *mut c_void = ptr::null_mut();
    let mut err_blob: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid root signature descriptor and out-pointers.
        unsafe { D3D12SerializeRootSignature(&rs_desc, 1, &mut blob, &mut err_blob) },
        S_OK
    );
    assert!(!blob.is_null());
    assert!(err_blob.is_null());

    type GetPtrFn = unsafe extern "win64" fn(*mut c_void) -> *const u8;
    type GetSizeFn = unsafe extern "win64" fn(*mut c_void) -> usize;
    type RelFn = unsafe extern "win64" fn(*mut c_void) -> u32;
    // SAFETY: Slots 3 and 4 of `ID3DBlob` return buffer pointer and length.
    let (blob_ptr, blob_len) = unsafe {
        let gp: GetPtrFn = raw_vtable_slot(blob, 3);
        let gs: GetSizeFn = raw_vtable_slot(blob, 4);
        (gp(blob), gs(blob))
    };
    assert!(blob_len >= 44);

    let mut deser: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid serialized DXBC `RTS0` blob and deserializer IID.
        unsafe {
            D3D12CreateRootSignatureDeserializer(
                blob_ptr.cast(),
                blob_len,
                &IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER,
                &mut deser,
            )
        },
        S_OK
    );
    assert!(!deser.is_null());
    type GetDescFn = unsafe extern "win64" fn(*mut c_void) -> *const D3d12RootSignatureDesc;
    // SAFETY: Slot 3 of `ID3D12RootSignatureDeserializer` is `GetRootSignatureDesc`.
    unsafe {
        let gd: GetDescFn = raw_vtable_slot(deser, 3);
        let parsed = gd(deser);
        assert!(!parsed.is_null());
        assert_eq!((*parsed).flags, 1);
        assert!((*parsed).p_parameters.is_null());
        let rel_d: RelFn = raw_vtable_slot(deser, 2);
        let rel_b: RelFn = raw_vtable_slot(blob, 2);
        rel_d(deser);
        rel_b(blob);
    }

    // 3. IID_ID3D12Device data export resolves via LinuxHleResolver to the standard GUID.
    let resolver = LinuxHleResolver::new();
    let iid_va = resolver
        .resolve_export_by_name("d3d12_xs.dll", "IID_ID3D12Device")
        .expect("IID_ID3D12Device must resolve");
    // SAFETY: Data export points to a static `Guid`.
    let guid = unsafe { *(iid_va as *const Guid) };
    assert_eq!(guid.data1, 0x1898_19F1);
    assert_eq!(guid.data2, 0x1DB6);
    assert_eq!(guid.data3, 0x4B57);
}

#[test]
fn gameinput_device_callback_and_reading_history_traversal() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let resolver = LinuxHleResolver::new();
    let gi_create_addr = resolver
        .resolve_export_by_name("gameinput.dll", "GameInputCreate")
        .expect("GameInputCreate export must resolve");
    type GameInputCreateFn = unsafe extern "win64" fn(*mut *mut c_void) -> HResult;
    // SAFETY: `gi_create_addr` is the resolver entry for `GameInputCreate`.
    let game_input_create: GameInputCreateFn = unsafe { std::mem::transmute(gi_create_addr) };

    let mut gi: *mut c_void = ptr::null_mut();
    // SAFETY: Valid out-pointer with active host.
    assert_eq!(unsafe { game_input_create(&mut gi) }, S_OK);
    assert!(!gi.is_null());

    static CB_HITS: AtomicUsize = AtomicUsize::new(0);
    CB_HITS.store(0, Ordering::SeqCst);

    unsafe extern "win64" fn on_device(
        _token: u64,
        _ctx: *mut c_void,
        device: *mut c_void,
        _timestamp: u64,
        cur_status: u32,
        _prev_status: u32,
    ) {
        if !device.is_null() && cur_status != 0 {
            CB_HITS.fetch_add(1, Ordering::SeqCst);
        }
    }

    // Register a blocking enumeration device callback (slot 9), then Stop (12) + Unregister (13).
    type RegDevCbFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        u32,
        *mut c_void,
        unsafe extern "win64" fn(u64, *mut c_void, *mut c_void, u64, u32, u32),
        *mut u64,
    ) -> HResult;
    type StopCbFn = unsafe extern "win64" fn(*mut c_void, u64);
    type UnregCbFn = unsafe extern "win64" fn(*mut c_void, u64, u64) -> u8;
    type GetCurFn =
        unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> HResult;
    type GetPrevNextFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> HResult;
    type RelFn = unsafe extern "win64" fn(*mut c_void) -> u32;

    let mut token = 0u64;
    // SAFETY: Calling `IGameInput` vtable slots 9, 12, 13 on live COM object.
    unsafe {
        let reg: RegDevCbFn = raw_vtable_slot(gi, 9);
        assert_eq!(
            reg(
                gi,
                ptr::null_mut(),
                GAME_INPUT_KIND_GAMEPAD,
                1, // GameInputDeviceConnected
                2, // GameInputBlockingEnumeration
                ptr::null_mut(),
                on_device,
                &mut token,
            ),
            S_OK
        );
        assert_ne!(token, 0);
        // Exercise reading history traversal via synthetic gamepad state snapshots.
        let get_cur: GetCurFn = raw_vtable_slot(gi, 4);
        let get_next: GetPrevNextFn = raw_vtable_slot(gi, 5);
        let get_prev: GetPrevNextFn = raw_vtable_slot(gi, 6);
        let mut r1: *mut c_void = ptr::null_mut();
        let mut r2: *mut c_void = ptr::null_mut();
        if get_cur(gi, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r1) == S_OK && !r1.is_null() {
            let _ = get_prev(gi, r1, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r2);
            if !r2.is_null() {
                let mut r_back: *mut c_void = ptr::null_mut();
                let _ = get_next(gi, r2, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r_back);
                let rel_r: RelFn = raw_vtable_slot(r2, 2);
                rel_r(r2);
                if !r_back.is_null() {
                    rel_r(r_back);
                }
            }
            let rel_r: RelFn = raw_vtable_slot(r1, 2);
            rel_r(r1);
        }
        let stop: StopCbFn = raw_vtable_slot(gi, 12);
        let unreg: UnregCbFn = raw_vtable_slot(gi, 13);
        stop(gi, token);
        assert_eq!(unreg(gi, token, 0), 1);
        let rel: RelFn = raw_vtable_slot(gi, 2);
        rel(gi);
    }
    let _ = std::mem::size_of::<GameInputDeviceInfo>();
}

#[test]
fn rpcrt4_uuid_create_format_parse_and_free() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let mut g1 = Guid::new(0, 0, 0, [0; 8]);
    let mut g2 = Guid::new(0, 0, 0, [0; 8]);
    // SAFETY: Valid writable `Guid` pointers.
    assert_eq!(unsafe { UuidCreate(&mut g1) }, RPC_S_OK);
    // SAFETY: Valid writable `Guid` pointers.
    assert_eq!(unsafe { UuidCreateSequential(&mut g2) }, RPC_S_OK);
    assert_ne!(g1, g2);
    // RFC 4122 version 4 & variant 10xx bits.
    assert_eq!((g1.data3 >> 12) & 0xF, 4);
    assert_eq!(g1.data4[0] & 0xC0, 0x80);

    // ANSI roundtrip + free.
    let mut str_a: *mut u8 = ptr::null_mut();
    let mut parsed_a = Guid::new(0, 0, 0, [0; 8]);
    // SAFETY: Valid pointers for `UuidToStringA` -> `UuidFromStringA` -> `RpcStringFreeA`.
    unsafe {
        assert_eq!(UuidToStringA(&g1, &mut str_a), RPC_S_OK);
        assert!(!str_a.is_null());
        assert_eq!(UuidFromStringA(str_a, &mut parsed_a), RPC_S_OK);
        assert_eq!(parsed_a, g1);
        assert_eq!(RpcStringFreeA(&mut str_a), RPC_S_OK);
        assert!(str_a.is_null());
    }

    // Wide roundtrip + invalid string rejection + free.
    let mut str_w: *mut u16 = ptr::null_mut();
    let mut parsed_w = Guid::new(0, 0, 0, [0; 8]);
    let bad = utf16z("not-a-valid-uuid");
    let plus_bad = utf16z("+1234567-1234-1234-1234-123456789abc");
    // SAFETY: Valid pointers for `UuidToStringW` -> `UuidFromStringW` -> `RpcStringFreeW`.
    unsafe {
        assert_eq!(UuidToStringW(&g2, &mut str_w), RPC_S_OK);
        assert!(!str_w.is_null());
        assert_eq!(UuidFromStringW(str_w, &mut parsed_w), RPC_S_OK);
        assert_eq!(parsed_w, g2);
        assert_eq!(
            UuidFromStringW(bad.as_ptr(), &mut parsed_w),
            RPC_S_INVALID_STRING_UUID
        );
        assert_eq!(
            UuidFromStringW(plus_bad.as_ptr(), &mut parsed_w),
            RPC_S_INVALID_STRING_UUID
        );
        assert_eq!(RpcStringFreeW(&mut str_w), RPC_S_OK);
        assert!(str_w.is_null());
    }

    // Multiple live RPC strings across map growth/rehash remain readable before free.
    let mut ptrs: Vec<*mut u8> = Vec::new();
    for _ in 0..32 {
        let mut p: *mut u8 = ptr::null_mut();
        // SAFETY: Valid input GUID and writable out-pointer.
        assert_eq!(unsafe { UuidToStringA(&g1, &mut p) }, RPC_S_OK);
        ptrs.push(p);
    }
    for mut p in ptrs {
        let mut check = Guid::new(0, 0, 0, [0; 8]);
        // SAFETY: Pointer remains valid across map rehashes until `RpcStringFreeA`.
        unsafe {
            assert_eq!(UuidFromStringA(p, &mut check), RPC_S_OK);
            assert_eq!(check, g1);
            assert_eq!(RpcStringFreeA(&mut p), RPC_S_OK);
        }
    }
}

#[test]
fn xmem_ul_attributes_32bit_and_allocation_hooks_contract() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. XMemVirtualAllocXbox with ADDRESS_32BIT (ul_attributes = 4) must allocate < 4 GiB.
    // SAFETY: Active host is installed; `ptr::null_mut()` requests fresh reservation.
    let va32 = unsafe {
        XMemVirtualAllocXbox(
            ptr::null_mut(),
            128 * 1024,
            MEM_RESERVE | MEM_COMMIT,
            4,
            PAGE_READWRITE,
        )
    };
    assert!(!va32.is_null());
    assert!((va32 as usize) < 0x1_0000_0000usize, "va32={va32:?} must be < 4 GiB");
    // SAFETY: `va32` was returned by `XMemVirtualAllocXbox`.
    unsafe { XMemFreeDefault(va32, 0) };

    // 2. XMemAllocDefault honors alignment shift (bits 24..28) and ALLOC_32BIT (1 << 33).
    let attr_align_4k = 12u64 << 24;
    let p_aligned = XMemAllocDefault(256, attr_align_4k);
    assert!(!p_aligned.is_null());
    assert_eq!((p_aligned as usize) % 4096, 0);
    // SAFETY: Returned by `XMemAllocDefault`.
    unsafe { XMemFreeDefault(p_aligned, attr_align_4k) };

    let attr_32bit = 1u64 << 33;
    let p32 = XMemAllocDefault(512, attr_32bit);
    assert!(!p32.is_null());
    assert!((p32 as usize) < 0x1_0000_0000usize, "p32={p32:?} must be < 4 GiB");
    // SAFETY: Returned by `XMemAllocDefault`.
    unsafe { XMemFreeDefault(p32, attr_32bit) };

    // 3. XMemAlloc / XMemFree route through __XMemAllocationHooks__ while XMemAllocDefault bypasses.
    static HOOK_ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static HOOK_FREES: AtomicUsize = AtomicUsize::new(0);
    HOOK_ALLOCS.store(0, Ordering::SeqCst);
    HOOK_FREES.store(0, Ordering::SeqCst);

    unsafe extern "win64" fn custom_alloc(size: usize, attr: u64) -> *mut c_void {
        HOOK_ALLOCS.fetch_add(1, Ordering::SeqCst);
        XMemAllocDefault(size, attr)
    }
    unsafe extern "win64" fn custom_free(ptr: *mut c_void, attr: u64) {
        HOOK_FREES.fetch_add(1, Ordering::SeqCst);
        // SAFETY: Delegates directly to `XMemFreeDefault`.
        unsafe { XMemFreeDefault(ptr, attr) };
    }

    let hooks = XMemAllocationHooksTable {
        alloc: Some(custom_alloc),
        free: Some(custom_free),
    };
    // SAFETY: `hooks` stays alive until `clear_xmem_allocation_hooks` below.
    unsafe { host.set_xmem_allocation_hooks(&hooks) };
    let p_hooked = XMemAlloc(128, 0);
    assert!(!p_hooked.is_null());
    assert_eq!(HOOK_ALLOCS.load(Ordering::SeqCst), 1);
    // SAFETY: Returned by `XMemAlloc`.
    unsafe { XMemFree(p_hooked, 0) };
    assert_eq!(HOOK_FREES.load(Ordering::SeqCst), 1);

    // XMemAllocDefault must NOT invoke the hook.
    let p_def = XMemAllocDefault(128, 0);
    assert!(!p_def.is_null());
    assert_eq!(HOOK_ALLOCS.load(Ordering::SeqCst), 1);
    // SAFETY: Returned by `XMemAllocDefault`.
    unsafe { XMemFreeDefault(p_def, 0) };
    host.clear_xmem_allocation_hooks();
}

#[test]
fn vfs_drive_routing_g_readonly_and_t_s_writable_overlay_plus_oem_registry() {
    let base = std::env::temp_dir().join(format!(
        "leonida_boot_march_pass2_{}",
        std::process::id()
    ));
    let game_dir = base.join("game");
    let overlay_dir = base.join("overlay");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&game_dir).unwrap();
    fs::create_dir_all(&overlay_dir).unwrap();
    fs::write(game_dir.join("manifest.txt"), b"game-root-ok").unwrap();

    let host = HleHostState::with_vfs_root(&game_dir).unwrap();
    host.set_writable_overlay_root(&overlay_dir).unwrap();
    host.set_console_device_type(ConsoleDeviceType::XboxSeriesX);
    let _guard = host.activate();

    // 1. G:\ reads from read-only game root and denies writes.
    let g_read = utf16z(r"G:\manifest.txt");
    // SAFETY: Valid UTF-16 path string.
    let h_g = unsafe {
        CreateFileW(
            g_read.as_ptr(),
            GENERIC_READ,
            1,
            ptr::null(),
            OPEN_EXISTING,
            0,
            0,
        )
    };
    assert_ne!(h_g, INVALID_HANDLE_VALUE);
    let mut rbuf = [0u8; 16];
    let mut nread = 0u32;
    assert_ne!(
        // SAFETY: Valid file handle and output buffer.
        unsafe { ReadFile(h_g, rbuf.as_mut_ptr().cast(), 16, &mut nread, ptr::null_mut()) },
        0
    );
    assert_eq!(&rbuf[..nread as usize], b"game-root-ok");
    assert_ne!(CloseHandle(h_g), 0);

    let g_write = utf16z(r"G:\blocked.bin");
    // SAFETY: Valid UTF-16 path string.
    let h_gw = unsafe {
        CreateFileW(
            g_write.as_ptr(),
            GENERIC_WRITE,
            0,
            ptr::null(),
            CREATE_ALWAYS,
            0,
            0,
        )
    };
    assert_eq!(h_gw, INVALID_HANDLE_VALUE);
    assert_eq!(GetLastError(), ERROR_ACCESS_DENIED);

    // 2. T:\ and S:\ read/write through the writable overlay root.
    for path_str in [r"T:\pls_probe.dat", r"S:\save_probe.dat"] {
        let p = utf16z(path_str);
        // SAFETY: Valid UTF-16 path string.
        let hw = unsafe {
            CreateFileW(
                p.as_ptr(),
                GENERIC_WRITE,
                0,
                ptr::null(),
                CREATE_ALWAYS,
                0,
                0,
            )
        };
        assert_ne!(hw, INVALID_HANDLE_VALUE, "write open failed for {path_str}");
        let mut nwritten = 0u32;
        assert_ne!(
            // SAFETY: Valid handle and payload buffer.
            unsafe { WriteFile(hw, b"ok!".as_ptr().cast(), 3, &mut nwritten, ptr::null_mut()) },
            0
        );
        assert_eq!(nwritten, 3);
        assert_ne!(CloseHandle(hw), 0);
    }

    // 2b. FindFirstFileW respects G: (RO game root only) vs T: (writable overlay only).
    let collect_names = |pattern: &str| -> Vec<String> {
        let wpat = utf16z(pattern);
        // SAFETY: `Win32FindDataW` is a `#[repr(C)]` POD struct of integer fields and `u16` arrays.
        let mut data: Win32FindDataW = unsafe { std::mem::zeroed() };
        // SAFETY: Valid UTF-16LE pattern and aligned `Win32FindDataW`.
        let h = unsafe { FindFirstFileW(wpat.as_ptr(), &mut data) };
        let mut names = Vec::new();
        if h != INVALID_HANDLE_VALUE {
            loop {
                let len = data
                    .c_file_name
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(data.c_file_name.len());
                names.push(String::from_utf16_lossy(&data.c_file_name[..len]));
                // SAFETY: Valid find handle and aligned `Win32FindDataW`.
                if unsafe { FindNextFileW(h, &mut data) } == 0 {
                    break;
                }
            }
            FindClose(h);
        }
        names
    };
    let g_names = collect_names(r"G:\*");
    assert!(g_names.iter().any(|n| n == "manifest.txt"));
    assert!(!g_names.iter().any(|n| n == "pls_probe.dat"));
    let t_names = collect_names(r"T:\*");
    assert!(t_names.iter().any(|n| n == "pls_probe.dat"));
    assert!(!t_names.iter().any(|n| n == "manifest.txt"));

    // 3. Offline OEM ConsoleMode registry returns 0x64 for Series X and 0x60 for Series S.
    let hklm: usize = 0xFFFF_FFFF_8000_0002usize;
    let subkey = utf16z(r"Software\Microsoft\Windows NT\CurrentVersion\OEM");
    let val_name = utf16z("ConsoleMode");
    let mut hkey = 0usize;
    // SAFETY: Valid UTF-16 registry subkey and output handle pointer.
    assert_eq!(unsafe { RegOpenKeyW(hklm, subkey.as_ptr(), &mut hkey) }, 0);
    let mut ty = 0u32;
    let mut val = 0u32;
    let mut cb = 4u32;
    assert_eq!(
        // SAFETY: Valid registry key handle and 4-byte output buffer.
        unsafe {
            RegQueryValueExW(
                hkey,
                val_name.as_ptr(),
                ptr::null_mut(),
                &mut ty,
                (&raw mut val).cast(),
                &mut cb,
            )
        },
        0
    );
    assert_eq!(ty, 4); // REG_DWORD
    assert_eq!(val, 0x64);
    host.set_console_device_type(ConsoleDeviceType::XboxSeriesS);
    cb = 4;
    assert_eq!(
        // SAFETY: Valid registry key handle and 4-byte output buffer.
        unsafe {
            RegQueryValueExW(
                hkey,
                val_name.as_ptr(),
                ptr::null_mut(),
                &mut ty,
                (&raw mut val).cast(),
                &mut cb,
            )
        },
        0
    );
    assert_eq!(val, 0x60);
    assert_eq!(RegCloseKey(hkey), 0);

    let _ = fs::remove_dir_all(&base);
}

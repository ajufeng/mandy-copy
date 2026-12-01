//! Clean-room P1 `vk-linux-hle` parity regression suite covering ALL 11 Track B items:
//! `XGR-11` (`XGameSaveImpl`), `XGR-13` (`XStoreImpl`), `XGR-14` (`XGameUiImpl`),
//! `HLE-07` (`XMemVirtualQuery` console `GRAPHICS` flag + `XMemPhysicalPool` `PFN_STRIDE = 16`),
//! `HLE-08` (`DirectStorage` BC2 / staging / short-ZLIB), `HLE-09` (`XAudio2` submix & callbacks),
//! `HLE-10` (`AcpHal` XMA2 & 96B `ShapeContexts`), `HLE-11` (`XApu` Opus decode + deinterleave),
//! `HLE-12` (local-only `MFPlat`/`MFReadWrite` & `CreateFile2`), `HLE-13` (`GameInput` fallback
//! pad & `GetMouseState`), and `HLE-14` (`CoCreateInstance` WASAPI -> `PipeWireAudioSink`).

use std::ffi::c_void;
use std::fs;
use std::mem::{size_of, transmute};
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use vk_d3d12x::{E_INVALIDARG, E_POINTER, Guid, HResult, S_OK};
use vk_linux_hle::dstorage::{
    DStorageFactoryXObject, DStorageGetFactory, DStorageQueueXObject, DStorageStatusArrayXObject,
};
use vk_linux_hle::dstorage_abi::{
    DSTORAGE_BCPACK_MODE_BC2, DSTORAGE_BCPACK_MODE_NONE, DSTORAGE_MIN_QUEUE_CAPACITY,
    DSTORAGE_PRIORITY_NORMAL, DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageQueueDesc, DStorageRequest,
    DStorageRequestOptions, E_ACCESSDENIED, IID_IDSTORAGE_FACTORY_X, IID_IDSTORAGE_QUEUE_X,
    IID_IDSTORAGE_STATUS_ARRAY_X,
};
use vk_linux_hle::gameinput_abi::{
    GAME_INPUT_DEVICE_CONNECTED, GAME_INPUT_FAMILY_VIRTUAL, GAME_INPUT_GAMEPAD_A,
    GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_MOUSE, GameInputDeviceInfo, GameInputGamepadState,
    GameInputMouseState,
};
use vk_linux_hle::gameinput_evdev::GameInputCreate;
use vk_linux_hle::host_state::XMemPhysicalPool;
use vk_linux_hle::kernelbase::{CloseHandle, GetLastError, ReadFile};
use vk_linux_hle::mf_local::{
    IID_IMF_ATTRIBUTES, IID_IMF_MEDIA_SOURCE, IID_IMF_MEDIA_TYPE, IID_IMF_SOURCE_READER,
    IID_IMF_SOURCE_RESOLVER, MF_E_UNSUPPORTED_SCHEME, MF_MT_MAJOR_TYPE, MF_OBJECT_MEDIASOURCE,
    MF_SOURCE_READERF_ENDOFSTREAM,
};
use vk_linux_hle::wasapi_bridge::{
    CLSID_MM_DEVICE_ENUMERATOR, IID_IAUDIO_CLIENT, IID_IAUDIO_CLIENT2, IID_IAUDIO_CLIENT3,
    IID_IAUDIO_RENDER_CLIENT, IID_IMM_DEVICE, IID_IMM_DEVICE_ENUMERATOR,
};
use vk_linux_hle::win32_com_misc::{CoCreateInstance, CoTaskMemFree, Win32Guid};
use vk_linux_hle::win32_core_fs::{CreateFile2, CreateFile2ExtendedParameters};
use vk_linux_hle::win32_ntuser_mf::{
    MFCreateAttributes, MFCreateMediaType, MFCreateSourceReaderFromMediaSource,
    MFCreateSourceResolver,
};
use vk_linux_hle::xaudio2::{
    WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx, XAudio2Buffer, XAudio2Create,
    XAudio2EngineCallbackVtable, XAudio2PerformanceData, XAudio2SendDescriptor,
    XAudio2VoiceCallbackVtable, XAudio2VoiceDetails, XAudio2VoiceSends,
};
use vk_linux_hle::xgameruntime::XAsyncBlock;
use vk_linux_hle::xgameruntime_api::QueryApiImpl;
use vk_linux_hle::{
    CURRENT_PROCESS_PSEUDO_HANDLE, ERROR_INVALID_PARAMETER, GENERIC_READ, HleHostState,
    INVALID_HANDLE_VALUE, LinuxHleResolver, MEM_COMMIT, MEM_RESERVE, MemoryBasicInformation,
    OPEN_EXISTING, TRUE, mix_host_xaudio2_frames, xmem,
};
use vk_os_pal::{PAGE_GRANULARITY, WindowEvent};

fn temp_test_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU32 = AtomicU32::new(1);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("leonida-p1-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn to_win32_guid(g: Guid) -> Win32Guid {
    Win32Guid {
        data1: g.data1,
        data2: g.data2,
        data3: g.data3,
        data4: g.data4,
    }
}

unsafe fn vtable_slot<F: Copy>(obj: *mut c_void, slot: usize) -> F {
    // SAFETY: Caller passes a live Win64 COM object with a valid vtable and matching slot type.
    unsafe {
        let vtbl = *(obj as *const *const *const ());
        std::mem::transmute_copy(&*vtbl.add(slot))
    }
}

fn zero_async() -> XAsyncBlock {
    XAsyncBlock {
        queue: 0,
        context: ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    }
}

// ============================================================================
// 1. XGR-11: XGameSaveImpl (Jailed Atomic Local Save Provider)
// ============================================================================

#[repr(C)]
struct TestContainerInfo {
    name: *const u8,
    display_name: *const u8,
    blob_count: u32,
    total_size: u64,
    last_modified: i64,
    needs_sync: u8,
}

#[repr(C)]
struct TestBlobInfo {
    name: *const u8,
    size: u32,
}

#[test]
fn xgr11_gamesave_jailed_atomic_roundtrip_and_traversal_defense() {
    const CLSID_GS: Guid = Guid::new(
        0x704c_3f58,
        0xe629,
        0x4cc2,
        [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
    );
    const IID_GS2: Guid = Guid::new(
        0x704c_3f58,
        0xe629,
        0x4cc2,
        [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6e, 0xe2],
    );
    const IID_GS3: Guid = Guid::new(
        0x1bff_f3af,
        0xf14a,
        0x40a3,
        [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
    );
    const E_GS_INVALID_CONTAINER: HResult = 0x8083_0001u32 as i32;
    const E_GS_NO_ACCESS: HResult = 0x8083_0002u32 as i32;
    const E_GS_BUFFER_TOO_SMALL: HResult = 0x8083_0007u32 as i32;

    let overlay_dir = temp_test_dir("xgr11");
    let host = HleHostState::new();
    let _guard = host.activate();

    // SAFETY: Standard Win64 COM `QueryApiImpl` and `XGameSaveImpl` vtable slots.
    unsafe {
        let mut gs: *mut c_void = ptr::null_mut();
        assert_eq!(QueryApiImpl(&CLSID_GS, &CLSID_GS, &mut gs), S_OK);
        assert!(!gs.is_null());
        let mut gs2: *mut c_void = ptr::null_mut();
        assert_eq!(QueryApiImpl(&CLSID_GS, &IID_GS2, &mut gs2), S_OK);
        assert_eq!(QueryApiImpl(&CLSID_GS, &IID_GS3, &mut gs2), S_OK);

        let init_async: unsafe extern "win64" fn(
            *mut c_void, usize, *const u8, u8, *mut XAsyncBlock,
        ) -> HResult = vtable_slot(gs, 4);
        let init_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> HResult =
            vtable_slot(gs, 5);
        let close_prov: unsafe extern "win64" fn(*mut c_void, usize) = vtable_slot(gs, 6);
        let quota_async: unsafe extern "win64" fn(*mut c_void, usize, *mut XAsyncBlock) -> HResult =
            vtable_slot(gs, 8);
        let quota_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock, *mut i64) -> HResult =
            vtable_slot(gs, 9);
        let del_async: unsafe extern "win64" fn(
            *mut c_void, usize, *const u8, *mut XAsyncBlock,
        ) -> HResult = vtable_slot(gs, 11);
        let del_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock) -> HResult =
            vtable_slot(gs, 12);
        let enum_c: unsafe extern "win64" fn(
            *mut c_void,
            usize,
            *mut c_void,
            unsafe extern "win64" fn(*const TestContainerInfo, *mut c_void) -> u8,
        ) -> HResult = vtable_slot(gs, 14);
        let create_c: unsafe extern "win64" fn(
            *mut c_void, usize, *const u8, *mut usize,
        ) -> HResult = vtable_slot(gs, 16);
        let close_c: unsafe extern "win64" fn(*mut c_void, usize) = vtable_slot(gs, 17);
        let enum_b: unsafe extern "win64" fn(
            *mut c_void,
            usize,
            *mut c_void,
            unsafe extern "win64" fn(*const TestBlobInfo, *mut c_void) -> u8,
        ) -> HResult = vtable_slot(gs, 18);
        let read_async: unsafe extern "win64" fn(
            *mut c_void, usize, *const *const u8, u32, *mut XAsyncBlock,
        ) -> HResult = vtable_slot(gs, 21);
        let read_res: unsafe extern "win64" fn(
            *mut c_void, *mut XAsyncBlock, usize, *mut u8, *mut u32,
        ) -> HResult = vtable_slot(gs, 22);
        let create_u: unsafe extern "win64" fn(
            *mut c_void, usize, *const u8, *mut usize,
        ) -> HResult = vtable_slot(gs, 23);
        let close_u: unsafe extern "win64" fn(*mut c_void, usize) = vtable_slot(gs, 24);
        let write_b: unsafe extern "win64" fn(
            *mut c_void, usize, *const u8, *const u8, usize,
        ) -> HResult = vtable_slot(gs, 25);
        let submit_async: unsafe extern "win64" fn(*mut c_void, usize, *mut XAsyncBlock) -> HResult =
            vtable_slot(gs, 28);
        let submit_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock) -> HResult =
            vtable_slot(gs, 29);

        // Without a writable overlay configured, provider init must fail strictly inside jail.
        let mut blk = zero_async();
        let mut prov = 0usize;
        assert_eq!(init_async(gs, 1, c"cfg-test".as_ptr().cast(), 0, &mut blk), S_OK);
        assert_eq!(init_res(gs, &mut blk, &mut prov), E_GS_NO_ACCESS);

        // Configure writable overlay jail and initialize provider.
        host.set_writable_overlay_root(&overlay_dir).unwrap();
        let mut blk = zero_async();
        assert_eq!(init_async(gs, 1, c"cfg-test".as_ptr().cast(), 0, &mut blk), S_OK);
        assert_eq!(init_res(gs, &mut blk, &mut prov), S_OK);
        assert_ne!(prov, 0);

        // Initial remaining quota = 256 MiB.
        let mut blk = zero_async();
        let mut quota = 0i64;
        assert_eq!(quota_async(gs, prov, &mut blk), S_OK);
        assert_eq!(quota_res(gs, &mut blk, &mut quota), S_OK);
        assert_eq!(quota, 256 * 1024 * 1024);

        // Reject path-traversal / illegal container names.
        let mut bad_c = 0usize;
        assert_eq!(
            create_c(gs, prov, c"../escape".as_ptr().cast(), &mut bad_c),
            E_GS_INVALID_CONTAINER
        );
        assert_eq!(
            create_c(gs, prov, c"slot.".as_ptr().cast(), &mut bad_c),
            E_GS_INVALID_CONTAINER
        );

        // Create valid container + atomic multi-blob update.
        let mut cont = 0usize;
        assert_eq!(create_c(gs, prov, c"profile/slot1".as_ptr().cast(), &mut cont), S_OK);
        let mut upd = 0usize;
        assert_eq!(create_u(gs, cont, c"Slot One".as_ptr().cast(), &mut upd), S_OK);
        let payload_a = b"save-header-v1";
        let payload_b = b"checkpoint-data-42";
        assert_eq!(
            write_b(gs, upd, c"hdr".as_ptr().cast(), payload_a.as_ptr(), payload_a.len()),
            S_OK
        );
        assert_eq!(
            write_b(gs, upd, c"body".as_ptr().cast(), payload_b.as_ptr(), payload_b.len()),
            S_OK
        );
        let mut blk = zero_async();
        assert_eq!(submit_async(gs, upd, &mut blk), S_OK);
        assert_eq!(submit_res(gs, &mut blk), S_OK);
        close_u(gs, upd);

        // Enumerate containers & blobs via Win64 callbacks.
        unsafe extern "win64" fn on_container(info: *const TestContainerInfo, ctx: *mut c_void) -> u8 {
            // SAFETY: Valid pointers from `XGameSaveEnumerateContainerInfo`.
            let (info, count) = unsafe { (&*info, &mut *ctx.cast::<u32>()) };
            assert_eq!(info.blob_count, 2);
            assert_eq!(info.needs_sync, 0);
            *count += 1;
            1
        }
        let mut c_count = 0u32;
        assert_eq!(enum_c(gs, prov, (&raw mut c_count).cast(), on_container), S_OK);
        assert_eq!(c_count, 1);

        unsafe extern "win64" fn on_blob(info: *const TestBlobInfo, ctx: *mut c_void) -> u8 {
            // SAFETY: Valid pointers from `XGameSaveEnumerateBlobInfo`.
            let (info, total) = unsafe { (&*info, &mut *ctx.cast::<u32>()) };
            *total += info.size;
            1
        }
        let mut b_bytes = 0u32;
        assert_eq!(enum_b(gs, cont, (&raw mut b_bytes).cast(), on_blob), S_OK);
        assert_eq!(b_bytes as usize, payload_a.len() + payload_b.len());

        // Read blobs asynchronously: verify small-buffer retry returns E_GS_BUFFER_TOO_SMALL first.
        let mut blk = zero_async();
        assert_eq!(read_async(gs, cont, ptr::null(), 0, &mut blk), S_OK);
        let mut tiny = [0u8; 8];
        let mut out_cnt = 0u32;
        assert_eq!(
            read_res(gs, &mut blk, tiny.len(), tiny.as_mut_ptr(), &mut out_cnt),
            E_GS_BUFFER_TOO_SMALL
        );
        let mut buf = vec![0u8; 512];
        assert_eq!(
            read_res(gs, &mut blk, buf.len(), buf.as_mut_ptr(), &mut out_cnt),
            S_OK
        );
        assert_eq!(out_cnt, 2);
        // Verify first blob ("body", sorted alphabetically) pointer fixup + contents.
        let data_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let data_ptr = usize::from_le_bytes(buf[16..24].try_into().unwrap()) as *const u8;
        let got_body = std::slice::from_raw_parts(data_ptr, data_len);
        assert_eq!(got_body, payload_b);

        // Verify gs_read_sync rejects null `count` with E_POINTER and huge `count` with E_INVALIDARG.
        let read_sync: unsafe extern "win64" fn(
            *mut c_void, usize, *const *const u8, *mut u32, usize, *mut u8,
        ) -> HResult = vtable_slot(gs, 20);
        assert_eq!(read_sync(gs, cont, ptr::null(), ptr::null_mut(), 0, ptr::null_mut()), E_POINTER);
        let dummy_name = c"header".as_ptr().cast::<u8>();
        let mut huge_cnt = u32::MAX;
        assert_eq!(
            read_sync(gs, cont, &dummy_name, &mut huge_cnt, buf.len(), buf.as_mut_ptr()),
            E_INVALIDARG
        );

        // Delete container and verify closed container handle returns E_GS_HANDLE_EXPIRED (0x8083000D).
        close_c(gs, cont);
        let mut expired_cnt = 0u32;
        assert_eq!(
            read_sync(gs, cont, ptr::null(), &mut expired_cnt, buf.len(), buf.as_mut_ptr()),
            0x8083_000Du32 as i32
        );
        let mut blk = zero_async();
        assert_eq!(del_async(gs, prov, c"profile/slot1".as_ptr().cast(), &mut blk), S_OK);
        assert_eq!(del_res(gs, &mut blk), S_OK);

        let mut blk = zero_async();
        let mut quota_after = 0i64;
        assert_eq!(quota_async(gs, prov, &mut blk), S_OK);
        assert_eq!(quota_res(gs, &mut blk, &mut quota_after), S_OK);
        assert_eq!(quota_after, 256 * 1024 * 1024);
        close_prov(gs, prov);
    }
    let _ = fs::remove_dir_all(&overlay_dir);
}

// ============================================================================
// 2. XGR-13 (XStoreImpl) & XGR-14 (XGameUiImpl)
// ============================================================================

#[repr(C)]
struct TestGameLicense {
    sku_store_id: [u8; 18],
    is_active: u8,
    is_trial_owned: u8,
    is_disc: u8,
    is_trial: u8,
    trial_secs: u32,
    trial_uid: [u8; 64],
    expiration: i64,
}

#[test]
fn xgr13_xstore_and_xgr14_xgameui_offline_contracts() {
    const CLSID_STORE: Guid = Guid::new(
        0x0dd1_12ac,
        0x7c24,
        0x448c,
        [0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c],
    );
    const IID_STORE_6: Guid = Guid::new(
        0xb09d_803c,
        0x2414,
        0x4a05,
        [0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44],
    );
    const CLSID_UI: Guid = Guid::new(
        0xdfcd_4649,
        0x4ff8,
        0x4043,
        [0xba, 0x07, 0x35, 0xd6, 0x07, 0xdf, 0x98, 0xb0],
    );
    const IID_UI_4: Guid = Guid::new(
        0xeaf6_69df,
        0x5542,
        0x4590,
        [0x99, 0xa3, 0x8d, 0xc0, 0x61, 0xf8, 0x37, 0xcc],
    );
    const E_STORE_NET: HResult = 0x8924_5301u32 as i32;

    let host = HleHostState::new();
    let _guard = host.activate();

    // SAFETY: Standard Win64 COM `QueryApiImpl` and `XStoreImpl` / `XGameUiImpl` vtable slots.
    unsafe {
        let mut store: *mut c_void = ptr::null_mut();
        assert_eq!(QueryApiImpl(&CLSID_STORE, &IID_STORE_6, &mut store), S_OK);
        assert!(!store.is_null());

        let create_ctx: unsafe extern "win64" fn(*mut c_void, usize, *mut usize) -> HResult =
            vtable_slot(store, 3);
        let close_ctx: unsafe extern "win64" fn(*mut c_void, usize) = vtable_slot(store, 4);
        let assoc_async: unsafe extern "win64" fn(
            *mut c_void, usize, u32, u32, *mut XAsyncBlock,
        ) -> HResult = vtable_slot(store, 5);
        let query_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock, *mut usize) -> HResult =
            vtable_slot(store, 6);
        let entitled_async: unsafe extern "win64" fn(
            *mut c_void, usize, u32, u32, *mut XAsyncBlock,
        ) -> HResult = vtable_slot(store, 9);
        let has_more: unsafe extern "win64" fn(*mut c_void, usize) -> u8 = vtable_slot(store, 16);
        let lic_async: unsafe extern "win64" fn(*mut c_void, usize, *mut XAsyncBlock) -> HResult =
            vtable_slot(store, 28);
        let lic_res: unsafe extern "win64" fn(
            *mut c_void, *mut XAsyncBlock, *mut TestGameLicense,
        ) -> HResult = vtable_slot(store, 29);
        let purchase_async: unsafe extern "win64" fn(
            *mut c_void, usize, *const u8, *const u8, *const u8, *mut XAsyncBlock,
        ) -> HResult = vtable_slot(store, 49);
        let purchase_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock) -> HResult =
            vtable_slot(store, 50);

        let mut ctx = 0usize;
        assert_eq!(create_ctx(store, 1, &mut ctx), S_OK);
        assert_ne!(ctx, 0);

        let mut blk = zero_async();
        assert_eq!(lic_async(store, ctx, &mut blk), S_OK);
        let mut lic = std::mem::zeroed::<TestGameLicense>();
        assert_eq!(lic_res(store, &mut blk, &mut lic), S_OK);
        assert_eq!(lic.is_active, 1);
        assert_eq!(lic.is_trial, 0);

        // Empty associated & entitled product queries.
        for f in [assoc_async, entitled_async] {
            let mut b = zero_async();
            let mut q = 0usize;
            assert_eq!(f(store, ctx, 0x1F, 25, &mut b), S_OK);
            assert_eq!(query_res(store, &mut b, &mut q), S_OK);
            assert_ne!(q, 0);
            assert_eq!(has_more(store, q), 0);
        }

        // Purchase UI fails cleanly offline.
        let mut blk = zero_async();
        assert_eq!(
            purchase_async(store, ctx, c"9TEST".as_ptr().cast(), ptr::null(), ptr::null(), &mut blk),
            S_OK
        );
        assert_eq!(purchase_res(store, &mut blk), E_STORE_NET);
        close_ctx(store, ctx);

        // XGameUiImpl: auto-completing offline dialogs.
        let mut ui: *mut c_void = ptr::null_mut();
        assert_eq!(QueryApiImpl(&CLSID_UI, &IID_UI_4, &mut ui), S_OK);
        assert!(!ui.is_null());
        let msg_async: unsafe extern "win64" fn(
            *mut c_void, *mut XAsyncBlock, *const u8, *const u8, *const u8, *const u8, *const u8, u32, u32,
        ) -> HResult = vtable_slot(ui, 3);
        let msg_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock, *mut u32) -> HResult =
            vtable_slot(ui, 4);
        let err_async: unsafe extern "win64" fn(
            *mut c_void, *mut XAsyncBlock, HResult, *const u8,
        ) -> HResult = vtable_slot(ui, 14);
        let err_res: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock) -> HResult =
            vtable_slot(ui, 15);
        let set_hint: unsafe extern "win64" fn(*mut c_void, u32) -> HResult = vtable_slot(ui, 16);
        let txt_async: unsafe extern "win64" fn(
            *mut c_void, *mut XAsyncBlock, *const u8, *const u8, *const u8, u32, u32,
        ) -> HResult = vtable_slot(ui, 17);
        let txt_size: unsafe extern "win64" fn(*mut c_void, *mut XAsyncBlock, *mut u32) -> HResult =
            vtable_slot(ui, 18);
        let txt_res: unsafe extern "win64" fn(
            *mut c_void, *mut XAsyncBlock, u32, *mut u8, *mut u32,
        ) -> HResult = vtable_slot(ui, 19);

        assert_eq!(set_hint(ui, 2), S_OK);
        let mut blk = zero_async();
        assert_eq!(
            msg_async(
                ui, &mut blk, c"Title".as_ptr().cast(), c"Body".as_ptr().cast(),
                c"OK".as_ptr().cast(), c"Cancel".as_ptr().cast(), ptr::null(), 1, 1,
            ),
            S_OK
        );
        let mut chosen = 99u32;
        assert_eq!(msg_res(ui, &mut blk, &mut chosen), S_OK);
        assert_eq!(chosen, 1);

        let mut blk = zero_async();
        assert_eq!(err_async(ui, &mut blk, E_INVALIDARG, c"ctx".as_ptr().cast()), S_OK);
        assert_eq!(err_res(ui, &mut blk), S_OK);

        let mut blk = zero_async();
        assert_eq!(
            txt_async(
                ui, &mut blk, c"Name".as_ptr().cast(), ptr::null(), c"Player12345".as_ptr().cast(), 0, 6
            ),
            S_OK
        );
        let mut sz = 0u32;
        assert_eq!(txt_size(ui, &mut blk, &mut sz), S_OK);
        assert_eq!(sz, 7);
        let mut out_buf = [0u8; 16];
        let mut used = 0u32;
        assert_eq!(txt_res(ui, &mut blk, 16, out_buf.as_mut_ptr(), &mut used), S_OK);
        assert_eq!(used, 7);
        assert_eq!(&out_buf[..7], b"Player\0");
    }
}

// ============================================================================
// 3. HLE-07: XMemVirtualQuery +0x30 GRAPHICS flag & XMem PFN_STRIDE = 16
// ============================================================================

#[test]
fn hle07_xmem_virtual_query_graphics_flag_and_pfn_stride() {
    let host = HleHostState::new();
    let _guard = host.activate();

    assert_eq!(XMemPhysicalPool::PFN_STRIDE, 16);
    let mut pages = [0u64; 4];
    let mut count = 4usize;
    // SAFETY: Valid aligned physical-page out-array.
    unsafe {
        assert_eq!(xmem::XMemAllocatePhysicalPagesXbox(0, &mut count, pages.as_mut_ptr()), TRUE);
    }
    assert_eq!(count, 4);
    for (i, &pfn) in pages.iter().enumerate() {
        assert_eq!(pfn % 16, 0, "64 KiB PFN must be 16-frame aligned");
        assert_eq!((pfn >> 4) << 4, pfn);
        assert_eq!(pfn, ((i as u64) + 1) * 16);
    }

    // Reserve 4 pages, map first 2 via XMemMapPhysicalPagesXbox (returns VA on success).
    // SAFETY: Null base asks the HLE allocator for a fresh 4-page reservation (`PAGE_READWRITE`).
    let va = unsafe {
        xmem::XMemVirtualAllocXbox(ptr::null_mut(), 4 * PAGE_GRANULARITY, MEM_RESERVE, 0, 0x04)
    };
    assert!(!va.is_null());
    // SAFETY: `va` is a valid 4-page reservation; first 2 pages map `pages[..2]`.
    unsafe {
        assert_eq!(xmem::XMemMapPhysicalPagesXbox(va, 2, pages.as_ptr()), va);
        // Invalid null VA returns NULL.
        assert!(xmem::XMemMapPhysicalPagesXbox(ptr::null_mut(), 1, pages.as_ptr()).is_null());

        let mut buf = [0xAAu8; 64];
        assert_eq!(
            xmem::XMemVirtualQuery(CURRENT_PROCESS_PSEUDO_HANDLE, va, buf.as_mut_ptr().cast()),
            size_of::<MemoryBasicInformation>()
        );
        let mbi: MemoryBasicInformation = ptr::read_unaligned(buf.as_ptr().cast());
        assert_eq!(mbi.state, MEM_COMMIT);
        assert_eq!(u64::from_le_bytes(buf[48..56].try_into().unwrap()), 3);
        assert_eq!(u64::from_le_bytes(buf[56..64].try_into().unwrap()), 0);

        // Reserved (uncommitted) slot reports flags == 0 at +0x30.
        let unmapped = (va as usize + 2 * PAGE_GRANULARITY) as *const c_void;
        buf.fill(0xAA);
        assert_eq!(
            xmem::XMemVirtualQuery(CURRENT_PROCESS_PSEUDO_HANDLE, unmapped, buf.as_mut_ptr().cast()),
            size_of::<MemoryBasicInformation>()
        );
        let mbi_res: MemoryBasicInformation = ptr::read_unaligned(buf.as_ptr().cast());
        assert_eq!(mbi_res.state, MEM_RESERVE);
        assert_eq!(u64::from_le_bytes(buf[48..56].try_into().unwrap()), 0);

        assert_eq!(xmem::XMemMapPhysicalPagesXbox(va, 2, ptr::null()), va);
        assert_eq!(xmem::XMemFreePhysicalPages(4, pages.as_ptr()), TRUE);
    }
}

// ============================================================================
// 4. HLE-08: DirectStorage BC2, Relaxed SetStagingBufferSize, Short ZLIB
// ============================================================================

#[test]
fn hle08_dstorage_bc2_staging_relaxation_and_short_zlib() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // SAFETY: Standard Win64 COM `DStorageGetFactory` and queue/status slots.
    unsafe {
        let mut f_raw: *mut c_void = ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_IDSTORAGE_FACTORY_X, &mut f_raw), S_OK);
        let create_q: unsafe extern "win64" fn(
            *mut DStorageFactoryXObject, *const DStorageQueueDesc, *const Guid, *mut *mut c_void,
        ) -> HResult = vtable_slot(f_raw, 3);
        let create_st: unsafe extern "win64" fn(
            *mut DStorageFactoryXObject, u32, *const u8, *const Guid, *mut *mut c_void,
        ) -> HResult = vtable_slot(f_raw, 5);
        let set_stg: unsafe extern "win64" fn(*mut DStorageFactoryXObject, u32) -> HResult =
            vtable_slot(f_raw, 8);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(f_raw, 2);

        let desc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
            priority: DSTORAGE_PRIORITY_NORMAL,
            _pad: [0; 5],
            name: ptr::null(),
        };
        let mut q_raw: *mut c_void = ptr::null_mut();
        let mut st_raw: *mut c_void = ptr::null_mut();
        assert_eq!(create_q(f_raw.cast(), &desc, &IID_IDSTORAGE_QUEUE_X, &mut q_raw), S_OK);
        assert_eq!(
            create_st(f_raw.cast(), 4, ptr::null(), &IID_IDSTORAGE_STATUS_ARRAY_X, &mut st_raw),
            S_OK
        );

        // Relaxed staging buffer size succeeds with non-standard sizes even while queue is live.
        assert_eq!(set_stg(f_raw.cast(), 12 * 1024 * 1024), S_OK);
        assert_eq!(set_stg(f_raw.cast(), 64 * 1024 * 1024), S_OK);

        let enq_req: unsafe extern "win64" fn(*mut DStorageQueueXObject, *const DStorageRequest) =
            vtable_slot(q_raw, 3);
        let enq_st: unsafe extern "win64" fn(
            *mut DStorageQueueXObject, *mut DStorageStatusArrayXObject, u32,
        ) = vtable_slot(q_raw, 4);
        let submit: unsafe extern "win64" fn(*mut DStorageQueueXObject) = vtable_slot(q_raw, 6);
        let is_done: unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> u8 =
            vtable_slot(st_raw, 3);
        let get_hr: unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> HResult =
            vtable_slot(st_raw, 4);

        // BC2 passthrough 16-byte blocks succeed cleanly (`DSTORAGE_BCPACK_MODE_BC2`).
        let bc2_src: Vec<u8> = (0..64u8).collect();
        let mut bc2_dst = vec![0u8; 64];
        let req_bc2 = DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_BC2),
            destination: bc2_dst.as_mut_ptr().cast(),
            destination_size: bc2_dst.len() as u32,
            file_or_source: bc2_src.as_ptr().cast(),
            source_size: bc2_src.len() as u32,
            ..Default::default()
        };
        enq_req(q_raw.cast(), &req_bc2);
        enq_st(q_raw.cast(), st_raw.cast(), 0);

        // Uncompressed `source_size < dest_size` succeeds cleanly.
        let raw_src = b"short-uncompressed";
        let mut raw_dst = vec![0u8; 64];
        let req_short = DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_NONE),
            destination: raw_dst.as_mut_ptr().cast(),
            destination_size: raw_dst.len() as u32,
            file_or_source: raw_src.as_ptr().cast(),
            source_size: raw_src.len() as u32,
            ..Default::default()
        };
        enq_req(q_raw.cast(), &req_short);
        enq_st(q_raw.cast(), st_raw.cast(), 1);
        submit(q_raw.cast());

        let deadline = Instant::now() + Duration::from_secs(5);
        while is_done(st_raw.cast(), 1) == 0 {
            assert!(Instant::now() < deadline, "DirectStorage request timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(get_hr(st_raw.cast(), 0), S_OK);
        assert_eq!(bc2_dst, bc2_src);
        assert_eq!(get_hr(st_raw.cast(), 1), S_OK);
        assert_eq!(&raw_dst[..raw_src.len()], raw_src);

        let q_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(q_raw, 2);
        let st_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(st_raw, 2);
        assert_eq!(st_rel(st_raw), 0);
        assert_eq!(q_rel(q_raw), 0);
        assert_eq!(release(f_raw), 0);
    }
}

// ============================================================================
// 5. HLE-09: XAudio2 Submix Voices & Engine/Voice ProcessingPass Callbacks
// ============================================================================

#[repr(C)]
struct TestEngineCb {
    vtable: *const XAudio2EngineCallbackVtable,
    starts: AtomicU32,
    ends: AtomicU32,
}

unsafe extern "win64" fn eng_on_start(this: *mut c_void) {
    // SAFETY: `this` points to our `TestEngineCb`.
    unsafe { (*this.cast::<TestEngineCb>()).starts.fetch_add(1, Ordering::Relaxed) };
}
unsafe extern "win64" fn eng_on_end(this: *mut c_void) {
    // SAFETY: `this` points to our `TestEngineCb`.
    unsafe { (*this.cast::<TestEngineCb>()).ends.fetch_add(1, Ordering::Relaxed) };
}
unsafe extern "win64" fn eng_on_err(_: *mut c_void, _: HResult) {}

#[repr(C)]
struct TestVoiceCb {
    vtable: *const XAudio2VoiceCallbackVtable,
    pass_starts: AtomicU32,
    pass_ends: AtomicU32,
    last_bytes_req: AtomicU32,
}

unsafe extern "win64" fn vcb_pass_start(this: *mut c_void, bytes_req: u32) {
    // SAFETY: `this` points to our `TestVoiceCb`.
    unsafe {
        let s = &*this.cast::<TestVoiceCb>();
        s.pass_starts.fetch_add(1, Ordering::Relaxed);
        s.last_bytes_req.store(bytes_req, Ordering::Relaxed);
    }
}
unsafe extern "win64" fn vcb_pass_end(this: *mut c_void) {
    // SAFETY: `this` points to our `TestVoiceCb`.
    unsafe { (*this.cast::<TestVoiceCb>()).pass_ends.fetch_add(1, Ordering::Relaxed) };
}
unsafe extern "win64" fn vcb_noop1(_: *mut c_void) {}
unsafe extern "win64" fn vcb_noop2(_: *mut c_void, _: *mut c_void) {}
unsafe extern "win64" fn vcb_noop3(_: *mut c_void, _: *mut c_void, _: HResult) {}

#[test]
fn hle09_xaudio2_submix_routing_and_engine_voice_callbacks() {
    let host = HleHostState::new();
    let _guard = host.activate();

    static ENG_VTBL: XAudio2EngineCallbackVtable = XAudio2EngineCallbackVtable {
        on_processing_pass_start: eng_on_start,
        on_processing_pass_end: eng_on_end,
        on_critical_error: eng_on_err,
    };
    static VOICE_VTBL: XAudio2VoiceCallbackVtable = XAudio2VoiceCallbackVtable {
        on_voice_processing_pass_start: vcb_pass_start,
        on_voice_processing_pass_end: vcb_pass_end,
        on_stream_end: vcb_noop1,
        on_buffer_start: vcb_noop2,
        on_buffer_end: vcb_noop2,
        on_loop_end: vcb_noop2,
        on_voice_error: vcb_noop3,
    };

    let mut eng_cb = TestEngineCb {
        vtable: &ENG_VTBL,
        starts: AtomicU32::new(0),
        ends: AtomicU32::new(0),
    };
    let mut voice_cb = TestVoiceCb {
        vtable: &VOICE_VTBL,
        pass_starts: AtomicU32::new(0),
        pass_ends: AtomicU32::new(0),
        last_bytes_req: AtomicU32::new(0),
    };

    // SAFETY: Standard Win64 XAudio2 2.9 COM vtables.
    unsafe {
        let mut xa2: *mut c_void = ptr::null_mut();
        assert_eq!(XAudio2Create(&mut xa2, 0, 0), S_OK);
        let rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(xa2, 2);
        let reg_cb: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HResult =
            vtable_slot(xa2, 3);
        let unreg_cb: unsafe extern "win64" fn(*mut c_void, *mut c_void) = vtable_slot(xa2, 4);
        let create_sv: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void, *const c_void, *const c_void,
        ) -> HResult = vtable_slot(xa2, 5);
        let create_sub: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, u32, u32, u32, u32, *const c_void, *const c_void,
        ) -> HResult = vtable_slot(xa2, 6);
        let create_mv: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32,
        ) -> HResult = vtable_slot(xa2, 7);
        let get_perf: unsafe extern "win64" fn(*mut c_void, *mut XAudio2PerformanceData) =
            vtable_slot(xa2, 11);

        assert_eq!(reg_cb(xa2, (&raw mut eng_cb).cast()), S_OK);

        let mut mv: *mut c_void = ptr::null_mut();
        assert_eq!(create_mv(xa2, &mut mv, 2, 48_000, 0, ptr::null(), ptr::null(), 0), S_OK);

        let mut sub: *mut c_void = ptr::null_mut();
        assert_eq!(create_sub(xa2, &mut sub, 2, 48_000, 0, 1, ptr::null(), ptr::null()), S_OK);
        let sub_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails) =
            vtable_slot(sub, 0);
        let sub_set_vol: unsafe extern "win64" fn(*mut c_void, f32, u32) -> HResult =
            vtable_slot(sub, 12);
        let sub_get_vol: unsafe extern "win64" fn(*mut c_void, *mut f32) = vtable_slot(sub, 13);
        let sub_destroy: unsafe extern "win64" fn(*mut c_void) = vtable_slot(sub, 18);

        let mut det = XAudio2VoiceDetails::default();
        sub_details(sub, &mut det);
        assert_eq!({ det.input_channels }, 2);
        assert_eq!({ det.input_sample_rate }, 48_000);
        assert_eq!(sub_set_vol(sub, 0.5, 0), S_OK);
        let mut vol = 0.0f32;
        sub_get_vol(sub, &mut vol);
        assert!((vol - 0.5).abs() < 1e-6);

        let mut perf = XAudio2PerformanceData::default();
        get_perf(xa2, &mut perf);
        assert_eq!({ perf.active_submix_voice_count }, 1);

        let send_desc = XAudio2SendDescriptor {
            flags: 0,
            p_output_voice: sub,
        };
        let sends = XAudio2VoiceSends {
            send_count: 1,
            p_sends: &send_desc,
        };
        let fmt = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 0,
        };
        let mut sv: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_sv(
                xa2,
                &mut sv,
                &fmt,
                0,
                2.0,
                (&raw mut voice_cb).cast(),
                (&raw const sends).cast(),
                ptr::null(),
            ),
            S_OK
        );
        let sv_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            vtable_slot(sv, 19);
        let sv_submit: unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> HResult =
            vtable_slot(sv, 21);
        let sv_destroy: unsafe extern "win64" fn(*mut c_void) = vtable_slot(sv, 18);

        let pcm = vec![0.8f32; 64 * 2];
        let buf = XAudio2Buffer {
            audio_bytes: (pcm.len() * 4) as u32,
            p_audio_data: pcm.as_ptr().cast(),
            ..Default::default()
        };
        assert_eq!(sv_submit(sv, &buf, ptr::null()), S_OK);
        assert_eq!(sv_start(sv, 0, 0), S_OK);

        assert_eq!(mix_host_xaudio2_frames(&host, 32), 32);
        assert_eq!(eng_cb.starts.load(Ordering::Relaxed), 1);
        assert_eq!(eng_cb.ends.load(Ordering::Relaxed), 1);
        assert_eq!(voice_cb.pass_starts.load(Ordering::Relaxed), 1);
        assert_eq!(voice_cb.pass_ends.load(Ordering::Relaxed), 1);
        assert!(voice_cb.last_bytes_req.load(Ordering::Relaxed) >= 32 * 8);

        // Verify submix 0.5 gain scaled 0.8 -> 0.4 in PipeWire ring!
        let mut drained = vec![0.0f32; 32 * 2];
        assert_eq!(host.audio_sink().lock().drain_ring(&mut drained), 32 * 2);
        assert!((drained[0] - 0.4).abs() < 1e-4, "expected 0.4, got {}", drained[0]);

        unreg_cb(xa2, (&raw mut eng_cb).cast());
        assert_eq!(mix_host_xaudio2_frames(&host, 16), 16);
        assert_eq!(eng_cb.starts.load(Ordering::Relaxed), 1);

        // Self-unregistering engine callback inside `OnProcessingPassStart` must NOT get `PassEnd`.
        #[repr(C)]
        struct SelfUnregCb {
            vtable: *const XAudio2EngineCallbackVtable,
            xa2: *mut c_void,
            unreg: unsafe extern "win64" fn(*mut c_void, *mut c_void),
            starts: AtomicU32,
            ends: AtomicU32,
        }
        unsafe extern "win64" fn self_unreg_start(this: *mut c_void) {
            // SAFETY: `this` points to our `SelfUnregCb`.
            unsafe {
                let s = &*this.cast::<SelfUnregCb>();
                s.starts.fetch_add(1, Ordering::Relaxed);
                (s.unreg)(s.xa2, this);
            }
        }
        unsafe extern "win64" fn self_unreg_end(this: *mut c_void) {
            // SAFETY: `this` points to our `SelfUnregCb`.
            unsafe { (*this.cast::<SelfUnregCb>()).ends.fetch_add(1, Ordering::Relaxed) };
        }
        let su_vtbl = XAudio2EngineCallbackVtable {
            on_processing_pass_start: self_unreg_start,
            on_processing_pass_end: self_unreg_end,
            on_critical_error: eng_on_err,
        };
        let mut su_cb = SelfUnregCb {
            vtable: &su_vtbl,
            xa2,
            unreg: unreg_cb,
            starts: AtomicU32::new(0),
            ends: AtomicU32::new(0),
        };
        assert_eq!(reg_cb(xa2, (&raw mut su_cb).cast()), S_OK);
        assert_eq!(mix_host_xaudio2_frames(&host, 16), 16);
        assert_eq!(su_cb.starts.load(Ordering::Relaxed), 1);
        assert_eq!(su_cb.ends.load(Ordering::Relaxed), 0);

        let mv_destroy: unsafe extern "win64" fn(*mut c_void) = vtable_slot(mv, 18);
        sv_destroy(sv);
        sub_destroy(sub);
        mv_destroy(mv);
        assert_eq!(rel(xa2), 0);
    }
}

// ============================================================================
// 6. HLE-10: AcpHal 96B ShapeContexts, APU_E_ALREADY_ALLOCATED & XMA2 Ring
// ============================================================================

#[repr(C)]
struct GuardedShape96 {
    counts: [u32; 6],
    arrays: [usize; 6],
    apu: [u32; 6],
    sentinel: [u8; 24],
}

#[test]
fn hle10_acphal_96b_shape_no_overrun_already_allocated_and_xma2_decode() {
    const APU_E_ALREADY_ALLOCATED: HResult = 0x8ACA_0001u32 as i32;
    let host = HleHostState::new();
    let _guard = host.activate();
    let res = LinuxHleResolver::new();

    // SAFETY: Exact Win64 `AcpHal.dll` exports.
    unsafe {
        let create_heap: unsafe extern "win64" fn(u32, u32) -> HResult =
            transmute(res.resolve_export_by_name("AcpHal.dll", "ApuCreateHeap").unwrap());
        let apu_alloc: unsafe extern "win64" fn(*mut *mut c_void, *mut u32, u32, u32, u32) -> HResult =
            transmute(res.resolve_export_by_name("AcpHal.dll", "ApuAlloc").unwrap());
        let apu_free: unsafe extern "win64" fn(*mut c_void) =
            transmute(res.resolve_export_by_name("AcpHal.dll", "ApuFree").unwrap());
        let alloc_shape: unsafe extern "win64" fn(*mut c_void) -> HResult =
            transmute(res.resolve_export_by_name("AcpHal.dll", "AcpHalAllocateShapeContexts").unwrap());
        let rel_shape: unsafe extern "win64" fn(*mut c_void) -> HResult =
            transmute(res.resolve_export_by_name("AcpHal.dll", "AcpHalReleaseShapeContexts").unwrap());
        let acp_create: unsafe extern "win64" fn(*mut *mut c_void) -> HResult =
            transmute(res.resolve_export_by_name("AcpHal.dll", "AcpHalCreate").unwrap());

        assert_eq!(create_heap(256 * 1024, 0), S_OK);
        assert_eq!(create_heap(65_536, 0), APU_E_ALREADY_ALLOCATED);

        // Verify exact 96-byte write with zero overrun into trailing 24-byte guard sentinel!
        let mut guarded = GuardedShape96 {
            counts: [0, 0, 0, 0, 2, 0],
            arrays: [0; 6],
            apu: [0; 6],
            sentinel: [0xDE; 24],
        };
        assert_eq!(alloc_shape((&raw mut guarded).cast()), S_OK);
        assert_ne!(guarded.arrays[4], 0);
        assert_ne!(guarded.apu[4], 0);
        assert!(guarded.sentinel.iter().all(|&b| b == 0xDE), "96B ShapeContexts must not overrun");

        // Allocate 1 XMA2 input packet (2048 B) + 4 output ring blocks (1024 B) in APU heap.
        let mut in_va: *mut c_void = ptr::null_mut();
        let mut in_apu = 0u32;
        assert_eq!(apu_alloc(&mut in_va, &mut in_apu, 2048, 2048, 0), S_OK);
        let in_slice = std::slice::from_raw_parts_mut(in_va.cast::<u8>(), 2048);
        in_slice.fill(0x55);
        // Header: 2 XMA frames in top 6 bits of BE u32 -> 1024 stereo samples.
        in_slice[0..4].copy_from_slice(&(2u32 << 26).to_be_bytes());

        let mut out_va: *mut c_void = ptr::null_mut();
        let mut out_apu = 0u32;
        assert_eq!(apu_alloc(&mut out_va, &mut out_apu, 4 * 256, 256, 0), S_OK);

        // Configure XMA context 0: 1 input packet, input 0 valid, 4-block ring, stereo, writable=1.
        let ctx0 = guarded.arrays[4] as *mut u32;
        ctx0.add(0).write_volatile(1 | (1 << 20) | (4 << 22));
        ctx0.add(1).write_volatile((3 << 27) | (1 << 29) | (1 << 31));
        ctx0.add(5).write_volatile(in_apu);
        ctx0.add(7).write_volatile(out_apu);
        ctx0.add(9).write_volatile(0);

        let mut hal: *mut c_void = ptr::null_mut();
        assert_eq!(acp_create(&mut hal), S_OK);
        let connect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            vtable_slot(hal, 0);
        let submit: unsafe extern "win64" fn(*mut c_void, u32, u64, u32, *const c_void, u32) -> HResult =
            vtable_slot(hal, 2);
        let release: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(hal, 5);
        assert_eq!(connect(hal, 64, 64), S_OK);

        // ENABLE_XMA (5) on context 0 -> fills all 4 ring blocks and clears writable bit.
        let enable_cfg = [0u32];
        assert_eq!(submit(hal, 5, 1, 0, enable_cfg.as_ptr().cast(), 0), S_OK);
        assert_eq!((ctx0.add(1).read_volatile() >> 31) & 1, 0);
        let out_bytes = std::slice::from_raw_parts(out_va.cast::<u8>(), 4 * 256);
        assert!(out_bytes.iter().any(|&b| b != 0), "XMA2 ring must contain decoded PCM");

        // ADVANCE_XMA_READ (18) by 2 blocks -> updates read_block=2 and refills ring!
        let adv_cfg = [0u32, 2u32];
        assert_eq!(submit(hal, 18, 2, 0, adv_cfg.as_ptr().cast(), 0), S_OK);
        assert_eq!(ctx0.add(9).read_volatile() & 0x1F, 2);

        // DISABLE_XMA (7) + cleanup.
        assert_eq!(submit(hal, 7, 3, 0, enable_cfg.as_ptr().cast(), 0), S_OK);
        assert_eq!(release(hal), S_OK);
        assert_eq!(rel_shape(ptr::null_mut()), S_OK);
        apu_free(in_va);
        apu_free(out_va);
    }
}

// ============================================================================
// 7. HLE-11: XApu Real Opus Decode & DEINTERLEAVED_OUTPUT (options & 4)
// ============================================================================

#[repr(C, packed)]
struct TestXApuConnectIn {
    processing: u32,
    streams: u32,
    cmds_per_stream: u32,
    memory_bytes: u32,
    frames_per_output: u32,
    options: u32,
}
#[repr(C, packed)]
struct TestXApuConnectOut {
    memory: *mut c_void,
    event: usize,
}
#[repr(C, packed)]
struct TestXApuCmdId {
    kind: u32,
    stream: u32,
    seq: u32,
    options: u32,
    ctx: u64,
}
#[repr(C, packed)]
struct TestXApuActivate {
    id: TestXApuCmdId,
    channels: u32,
    init_bytes: u32,
    init: *const c_void,
    start_pitch: f32,
    proc_bytes: u32,
    proc_ptr: *mut c_void,
}
#[repr(C, packed)]
struct TestXApuProcess {
    id: TestXApuCmdId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_bytes: u32,
    input: *const u8,
    output_bytes: u32,
    output: *mut u8,
}

#[test]
fn hle11_xapu_real_opus_decode_interleaved_and_deinterleaved() {
    let host = HleHostState::new();
    let _guard = host.activate();
    let res = LinuxHleResolver::new();

    // SAFETY: Exact Win64 `xapu.dll` exports.
    unsafe {
        let connect: unsafe extern "win64" fn(
            *const TestXApuConnectIn, *mut TestXApuConnectOut, *mut *mut c_void,
        ) -> HResult = transmute(res.resolve_export_by_name("xapu.dll", "XApuConnect").unwrap());
        let disconnect: unsafe extern "win64" fn(*mut c_void, u32) -> HResult =
            transmute(res.resolve_export_by_name("xapu.dll", "XApuDisconnect").unwrap());
        let enqueue: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut u32) -> HResult =
            transmute(res.resolve_export_by_name("xapu.dll", "XApuEnqueueCommand").unwrap());
        let dequeue: unsafe extern "win64" fn(*mut c_void, *mut u8) -> HResult =
            transmute(res.resolve_export_by_name("xapu.dll", "XApuDequeueResult").unwrap());

        let run_decode = |options: u32| -> Vec<f32> {
            let cfg = TestXApuConnectIn {
                processing: 1,
                streams: 2,
                cmds_per_stream: 4,
                memory_bytes: 65_536,
                frames_per_output: 0,
                options,
            };
            let mut out = TestXApuConnectOut {
                memory: ptr::null_mut(),
                event: 0,
            };
            let mut h: *mut c_void = ptr::null_mut();
            assert_eq!(connect(&cfg, &mut out, &mut h), S_OK);
            let act = TestXApuActivate {
                id: TestXApuCmdId { kind: 1, stream: 0, seq: 1, options: 0, ctx: 0 },
                channels: 2,
                init_bytes: 0,
                init: ptr::null(),
                start_pitch: 1.0,
                proc_bytes: 0,
                proc_ptr: ptr::null_mut(),
            };
            assert_eq!(enqueue(h, (&raw const act).cast(), ptr::null_mut()), S_OK);

            // 10 ms CELT frame (config=18 -> 480 samples at 48 kHz), varied payload bytes.
            let pkt = [18u8 << 3, 0x20, 0xE0, 0x40, 0xC0, 0x10, 0xF0, 0x33];
            let mut pcm = vec![0u8; 480 * 2 * 4];
            let proc_cmd = TestXApuProcess {
                id: TestXApuCmdId { kind: 3, stream: 0, seq: 2, options: 0, ctx: 0 },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 480,
                input_bytes: pkt.len() as u32,
                input: pkt.as_ptr(),
                output_bytes: pcm.len() as u32,
                output: pcm.as_mut_ptr(),
            };
            assert_eq!(enqueue(h, (&raw const proc_cmd).cast(), ptr::null_mut()), S_OK);
            let mut rbuf = [0u8; 0x50];
            assert_eq!(dequeue(h, rbuf.as_mut_ptr()), S_OK);
            assert_eq!(dequeue(h, rbuf.as_mut_ptr()), S_OK);
            assert_eq!(u32::from_le_bytes(rbuf[0x30..0x34].try_into().unwrap()), 480);
            assert_eq!(disconnect(h, 0), S_OK);
            pcm.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };

        let interleaved = run_decode(0);
        let planar = run_decode(4);
        assert!(interleaved.iter().any(|&s| s != 0.0));
        for i in 0..480 {
            assert_eq!(planar[i], interleaved[i * 2], "left channel mismatch at {i}");
            assert_eq!(planar[480 + i], interleaved[i * 2 + 1], "right channel mismatch at {i}");
        }
    }
}

// ============================================================================
// 8. HLE-12: Local-Only MFPlat/MFReadWrite & CreateFile2 Extended Params
// ============================================================================

#[test]
fn hle12_mf_local_only_jail_and_createfile2_extended_params() {
    let vfs_dir = temp_test_dir("hle12");
    fs::create_dir_all(vfs_dir.join("media")).unwrap();
    fs::write(vfs_dir.join("media/clip.bin"), b"LOCAL-MEDIA-BYTES").unwrap();

    let host = HleHostState::with_vfs_root(&vfs_dir).unwrap();
    let _guard = host.activate();

    // SAFETY: Standard Win64 COM `MFPlat`/`MFReadWrite` & `CreateFile2` calls.
    unsafe {
        // IMFAttributes + IMFMediaType round-trip.
        let mut mt: *mut c_void = ptr::null_mut();
        assert_eq!(MFCreateMediaType(&mut mt), S_OK);
        let mt_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(mt, 0);
        let mt_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(mt, 2);
        let set_u32: unsafe extern "win64" fn(*mut c_void, *const Guid, u32) -> HResult =
            vtable_slot(mt, 21);
        let get_u32: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut u32) -> HResult =
            vtable_slot(mt, 7);
        let set_guid: unsafe extern "win64" fn(*mut c_void, *const Guid, *const Guid) -> HResult =
            vtable_slot(mt, 24);
        let get_major: unsafe extern "win64" fn(*mut c_void, *mut Guid) -> HResult =
            vtable_slot(mt, 33);

        let mut attr_if: *mut c_void = ptr::null_mut();
        assert_eq!(mt_qi(mt, &IID_IMF_ATTRIBUTES, &mut attr_if), S_OK);
        assert_eq!(mt_rel(attr_if), 1);
        assert_eq!(set_u32(mt, &IID_IMF_MEDIA_TYPE, 0x1234), S_OK);
        let mut got_u32 = 0u32;
        assert_eq!(get_u32(mt, &IID_IMF_MEDIA_TYPE, &mut got_u32), S_OK);
        assert_eq!(got_u32, 0x1234);
        assert_eq!(set_guid(mt, &MF_MT_MAJOR_TYPE, &IID_IMF_SOURCE_READER), S_OK);
        let mut got_major = Guid::default();
        assert_eq!(get_major(mt, &mut got_major), S_OK);
        assert_eq!(got_major, IID_IMF_SOURCE_READER);
        assert_eq!(mt_rel(mt), 0);

        let mut attrs: *mut c_void = ptr::null_mut();
        assert_eq!(MFCreateAttributes(&mut attrs, 4), S_OK);
        let a_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(attrs, 2);
        assert_eq!(a_rel(attrs), 0);

        // IMFSourceResolver blocks network & UNC URLs strictly and opens jailed local file.
        let mut resolver: *mut c_void = ptr::null_mut();
        assert_eq!(MFCreateSourceResolver(&mut resolver), S_OK);
        let res_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(resolver, 0);
        let res_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(resolver, 2);
        let from_url: unsafe extern "win64" fn(
            *mut c_void, *const u16, u32, *mut c_void, *mut u32, *mut *mut c_void,
        ) -> HResult = vtable_slot(resolver, 3);
        let mut check_r: *mut c_void = ptr::null_mut();
        assert_eq!(res_qi(resolver, &IID_IMF_SOURCE_RESOLVER, &mut check_r), S_OK);
        assert_eq!(res_rel(check_r), 1);

        let mut obj_type = 99u32;
        let mut obj: *mut c_void = ptr::null_mut();
        for blocked in [
            "http://example.invalid/a.mp4",
            " http://example.invalid/leading-space.mp4",
            "https://example.invalid/b.mp4",
            "rtsp://127.0.0.1/live",
            "\\\\server\\share\\clip.bin",
            "\\\\?\\UNC\\server\\share\\clip.bin",
            "file://remote-host/share/clip.bin",
            "file://localhost//server/share/clip.bin",
        ] {
            let w = to_wide(blocked);
            assert_eq!(
                from_url(resolver, w.as_ptr(), 1, ptr::null_mut(), &mut obj_type, &mut obj),
                MF_E_UNSUPPORTED_SCHEME,
                "must block {blocked}"
            );
            assert!(obj.is_null());
            assert_eq!(obj_type, 0);
        }
        // Null `out_object` returns E_POINTER upfront before filesystem checks.
        let local_url_check = to_wide("file:///G:/media/clip.bin");
        assert_eq!(
            from_url(resolver, local_url_check.as_ptr(), 1, ptr::null_mut(), &mut obj_type, ptr::null_mut()),
            E_POINTER
        );
        // Path traversal rejected by SandboxedVfs!
        let esc = to_wide("..\\..\\etc\\passwd");
        assert_eq!(
            from_url(resolver, esc.as_ptr(), 1, ptr::null_mut(), &mut obj_type, &mut obj),
            E_ACCESSDENIED
        );

        // Local jailed file opens cleanly -> SourceReader reports EOF cleanly.
        let local_url = to_wide("file:///G:/media/clip.bin");
        assert_eq!(
            from_url(resolver, local_url.as_ptr(), 1, ptr::null_mut(), &mut obj_type, &mut obj),
            S_OK
        );
        assert_eq!(obj_type, MF_OBJECT_MEDIASOURCE);
        assert!(!obj.is_null());

        let mut src_check: *mut c_void = ptr::null_mut();
        let src_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(obj, 0);
        let src_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(obj, 2);
        assert_eq!(src_qi(obj, &IID_IMF_MEDIA_SOURCE, &mut src_check), S_OK);
        assert_eq!(src_rel(src_check), 1);

        let mut reader: *mut c_void = ptr::null_mut();
        assert_eq!(MFCreateSourceReaderFromMediaSource(obj, ptr::null_mut(), &mut reader), S_OK);
        let read_sample: unsafe extern "win64" fn(
            *mut c_void, u32, u32, *mut u32, *mut u32, *mut i64, *mut *mut c_void,
        ) -> HResult = vtable_slot(reader, 9);
        let rdr_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(reader, 2);
        let (mut actual, mut flags, mut ts, mut sample) = (9u32, 0u32, -1i64, ptr::dangling_mut());
        assert_eq!(read_sample(reader, 0, 0, &mut actual, &mut flags, &mut ts, &mut sample), S_OK);
        assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
        assert!(sample.is_null());
        assert_eq!(rdr_rel(reader), 0);
        assert_eq!(src_rel(obj), 0);
        assert_eq!(res_rel(resolver), 0);

        // CreateFile2 honors CreateFile2ExtendedParameters and rejects invalid dw_size < 16.
        let path_w = to_wide("G:\\media\\clip.bin");
        let bad_ext = CreateFile2ExtendedParameters {
            dw_size: 8,
            dw_file_attributes: 0x80,
            dw_file_flags: 0x0800_0000, // FILE_FLAG_SEQUENTIAL_SCAN
            dw_security_qos_flags: 0,
            lp_security_attributes: ptr::null(),
            h_template_file: 0,
        };
        assert_eq!(
            CreateFile2(path_w.as_ptr(), GENERIC_READ, 1, OPEN_EXISTING, (&raw const bad_ext).cast()),
            INVALID_HANDLE_VALUE
        );
        assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);

        let good_ext = CreateFile2ExtendedParameters {
            dw_size: size_of::<CreateFile2ExtendedParameters>() as u32,
            ..bad_ext
        };
        let fh = CreateFile2(
            path_w.as_ptr(),
            GENERIC_READ,
            1,
            OPEN_EXISTING,
            (&raw const good_ext).cast(),
        );
        assert_ne!(fh, INVALID_HANDLE_VALUE);
        let mut rbuf = [0u8; 32];
        let mut nread = 0u32;
        assert_eq!(ReadFile(fh, rbuf.as_mut_ptr().cast(), 32, &mut nread, ptr::null_mut()), TRUE);
        assert_eq!(&rbuf[..nread as usize], b"LOCAL-MEDIA-BYTES");
        assert_eq!(CloseHandle(fh), TRUE);
    }
    let _ = fs::remove_dir_all(&vfs_dir);
}

// ============================================================================
// 9. HLE-13: GameInput Fallback Pad & GetMouseState (Slot 16)
// ============================================================================

#[test]
fn hle13_gameinput_fallback_gamepad_and_mouse_state() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // No physical/synthetic gamepad attached — inject keyboard + mouse events only.
    {
        let mut mgr = host.input_manager().lock();
        mgr.set_key_state(0x11, b'W', b'w' as u32, true);
        mgr.set_key_state(0x1C, 0x0D, 0, true); // Enter -> Gamepad A
        mgr.apply_window_event(&WindowEvent::PointerMotion { dx: 120.0, dy: -45.0 });
        mgr.apply_window_event(&WindowEvent::PointerButton { button: 0, pressed: true });
        mgr.apply_window_event(&WindowEvent::MouseWheel { dx: 0.0, dy: 3.0 });
    }

    // SAFETY: Standard Win64 `IGameInput` v0 COM vtables.
    unsafe {
        let mut gi: *mut c_void = ptr::null_mut();
        assert_eq!(GameInputCreate(&mut gi), S_OK);
        let gi_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(gi, 2);
        let get_reading: unsafe extern "win64" fn(
            *mut c_void, u32, *mut c_void, *mut *mut c_void,
        ) -> HResult = vtable_slot(gi, 4);

        // Fallback virtual gamepad reading succeeds even with zero evdev controllers.
        let mut gp_r: *mut c_void = ptr::null_mut();
        assert_eq!(get_reading(gi, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut gp_r), S_OK);
        let r_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(gp_r, 2);
        let r_dev: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) = vtable_slot(gp_r, 6);
        let r_gp: unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> u8 =
            vtable_slot(gp_r, 22);
        let mut gs = GameInputGamepadState::default();
        assert_eq!(r_gp(gp_r, &mut gs), 1);
        assert!((gs.left_thumbstick_y - 1.0).abs() < 1e-5);
        assert_ne!(gs.buttons & GAME_INPUT_GAMEPAD_A, 0);

        let mut dev: *mut c_void = ptr::null_mut();
        r_dev(gp_r, &mut dev);
        assert!(!dev.is_null());
        let d_info: unsafe extern "win64" fn(*mut c_void) -> *const GameInputDeviceInfo =
            vtable_slot(dev, 3);
        let d_status: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(dev, 4);
        let d_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(dev, 2);
        assert_eq!((*d_info(dev)).device_family, GAME_INPUT_FAMILY_VIRTUAL);
        assert_ne!(d_status(dev) & GAME_INPUT_DEVICE_CONNECTED, 0);
        assert!(d_rel(dev) >= 1, "singleton IGameInputDevice retains cache ref until IGameInput drops");
        assert_eq!(r_rel(gp_r), 0);

        // GetMouseState (slot 16) returns live pointer position, button bitmask, and wheel delta.
        let mut ms_r: *mut c_void = ptr::null_mut();
        assert_eq!(get_reading(gi, GAME_INPUT_KIND_MOUSE, ptr::null_mut(), &mut ms_r), S_OK);
        let m_state_fn: unsafe extern "win64" fn(*mut c_void, *mut GameInputMouseState) -> u8 =
            vtable_slot(ms_r, 16);
        let m_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(ms_r, 2);
        let mut ms = GameInputMouseState::default();
        assert_eq!(m_state_fn(ms_r, &mut ms), 1);
        assert_eq!(ms.buttons, 1);
        assert_eq!(ms.position_x, 120);
        assert_eq!(ms.position_y, -45);
        assert_eq!(ms.wheel_y, 3);
        assert_eq!(m_rel(ms_r), 0);
        assert_eq!(gi_rel(gi), 0);
    }
}

// ============================================================================
// 10. HLE-14: COM CoCreateInstance WASAPI -> PipeWireAudioSink
// ============================================================================

#[test]
fn hle14_com_wasapi_render_pipeline_routes_pcm_to_pipewire_sink() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let clsid = to_win32_guid(CLSID_MM_DEVICE_ENUMERATOR);
    let iid_enum = to_win32_guid(IID_IMM_DEVICE_ENUMERATOR);

    // SAFETY: Standard Win64 COM WASAPI vtable chain.
    unsafe {
        let mut enumerator: *mut c_void = ptr::null_mut();
        assert_eq!(
            CoCreateInstance(&clsid, ptr::null_mut(), 1, &iid_enum, &mut enumerator),
            S_OK
        );
        assert!(!enumerator.is_null());

        let get_default: unsafe extern "win64" fn(
            *mut c_void, u32, u32, *mut *mut c_void,
        ) -> HResult = vtable_slot(enumerator, 4);
        let enum_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(enumerator, 2);

        let mut device: *mut c_void = ptr::null_mut();
        assert_eq!(get_default(enumerator, 0, 0, &mut device), S_OK);
        let dev_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(device, 0);
        let dev_activate: unsafe extern "win64" fn(
            *mut c_void, *const Guid, u32, *mut c_void, *mut *mut c_void,
        ) -> HResult = vtable_slot(device, 3);
        let dev_get_id: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> HResult =
            vtable_slot(device, 5);
        let dev_get_state: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(device, 6);
        let dev_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(device, 2);

        let mut dev_qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(dev_qi(device, &IID_IMM_DEVICE, &mut dev_qi_out), S_OK);
        assert_eq!(dev_qi_out, device);
        assert_eq!(dev_rel(dev_qi_out), 1);

        let mut id_ptr: *mut u16 = ptr::null_mut();
        assert_eq!(dev_get_id(device, &mut id_ptr), S_OK);
        assert!(!id_ptr.is_null());
        CoTaskMemFree(id_ptr.cast());
        let mut dev_state = 0u32;
        assert_eq!(dev_get_state(device, &mut dev_state), S_OK);
        assert_eq!(dev_state, 1);

        let mut client: *mut c_void = ptr::null_mut();
        assert_eq!(
            dev_activate(device, &IID_IAUDIO_CLIENT, 1, ptr::null_mut(), &mut client),
            S_OK
        );
        let ac_init: unsafe extern "win64" fn(
            *mut c_void, u32, u32, i64, i64, *const WaveFormatEx, *const Guid,
        ) -> HResult = vtable_slot(client, 3);
        let ac_buf_sz: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(client, 4);
        let ac_mix_fmt: unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx) -> HResult =
            vtable_slot(client, 8);
        let ac_start: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(client, 10);
        let ac_stop: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(client, 11);
        let ac_service: unsafe extern "win64" fn(
            *mut c_void, *const Guid, *mut *mut c_void,
        ) -> HResult = vtable_slot(client, 14);
        let ac_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(client, 2);

        let mut mix_fmt: *mut WaveFormatEx = ptr::null_mut();
        assert_eq!(ac_mix_fmt(client, &mut mix_fmt), S_OK);
        assert!(!mix_fmt.is_null());

        // Verify IAudioClient2 / IAudioClient3 QI & extended vtable slots 15 & 18.
        let ac_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(client, 0);
        let mut ac2: *mut c_void = ptr::null_mut();
        let mut ac3: *mut c_void = ptr::null_mut();
        assert_eq!(ac_qi(client, &IID_IAUDIO_CLIENT2, &mut ac2), S_OK);
        assert_eq!(ac_qi(client, &IID_IAUDIO_CLIENT3, &mut ac3), S_OK);
        let is_offload: unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> HResult =
            vtable_slot(ac2, 15);
        let mut offload = 1i32;
        assert_eq!(is_offload(ac2, 0, &mut offload), S_OK);
        assert_eq!(offload, 0);
        let get_period: unsafe extern "win64" fn(
            *mut c_void, *const WaveFormatEx, *mut u32, *mut u32, *mut u32, *mut u32,
        ) -> HResult = vtable_slot(ac3, 18);
        let (mut def_p, mut fund_p, mut min_p, mut max_p) = (0u32, 0u32, 0u32, 0u32);
        assert_eq!(get_period(ac3, mix_fmt, &mut def_p, &mut fund_p, &mut min_p, &mut max_p), S_OK);
        assert!(def_p > 0 && min_p > 0 && max_p >= min_p);
        assert_eq!(ac_rel(ac3), 2);
        assert_eq!(ac_rel(ac2), 1);

        assert_eq!(ac_init(client, 0, 0, 200_000, 0, mix_fmt, ptr::null()), S_OK);
        CoTaskMemFree(mix_fmt.cast());

        let mut buf_frames = 0u32;
        assert_eq!(ac_buf_sz(client, &mut buf_frames), S_OK);
        assert!(buf_frames >= 256);

        let mut render: *mut c_void = ptr::null_mut();
        assert_eq!(ac_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut render), S_OK);
        let rc_get_buf: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> HResult =
            vtable_slot(render, 3);
        let rc_rel_buf: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            vtable_slot(render, 4);
        let rc_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(render, 2);

        assert_eq!(ac_start(client), S_OK);
        let mut data_ptr: *mut u8 = ptr::null_mut();
        assert_eq!(rc_get_buf(render, 64, &mut data_ptr), S_OK);
        assert!(!data_ptr.is_null());
        let samples = std::slice::from_raw_parts_mut(data_ptr.cast::<f32>(), 64 * 2);
        for i in 0..64 {
            samples[i * 2] = 0.25;
            samples[i * 2 + 1] = -0.50;
        }
        assert_eq!(rc_rel_buf(render, 64, 0), S_OK);

        // Verify mixed PCM arrived in `host.audio_sink()` before `Stop` flushes the ring!
        let mut sink_out = vec![0.0f32; 64 * 2];
        assert_eq!(host.audio_sink().lock().drain_ring(&mut sink_out), 64 * 2);
        assert!((sink_out[0] - 0.25).abs() < 1e-5);
        assert!((sink_out[1] + 0.50).abs() < 1e-5);
        assert_eq!(ac_stop(client), S_OK);

        assert_eq!(rc_rel(render), 0);
        assert_eq!(ac_rel(client), 0);

        // Verify huge `hns_buffer_duration` clamps cleanly to 16_384 in `u128` without wraparound.
        let mut client2: *mut c_void = ptr::null_mut();
        assert_eq!(
            dev_activate(device, &IID_IAUDIO_CLIENT, 1, ptr::null_mut(), &mut client2),
            S_OK
        );
        let mut mix_fmt2: *mut WaveFormatEx = ptr::null_mut();
        assert_eq!(ac_mix_fmt(client2, &mut mix_fmt2), S_OK);
        assert_eq!(ac_init(client2, 0, 0, i64::MAX / 4, 0, mix_fmt2, ptr::null()), S_OK);
        CoTaskMemFree(mix_fmt2.cast());
        let mut clamped_frames = 0u32;
        assert_eq!(ac_buf_sz(client2, &mut clamped_frames), S_OK);
        assert_eq!(clamped_frames, 16_384);
        assert_eq!(ac_rel(client2), 0);

        assert_eq!(dev_rel(device), 0);
        assert_eq!(enum_rel(enumerator), 0);
    }
}

//! Clean-room P2 regression suite for `vk-linux-hle` (`Menu -> World` parity):
//! - `XGR-16`: `XAppCaptureImpl` & `XAppCaptureMetadataImpl` (all IIDs, no-op enable/disable,
//!   metadata, capture inactive status).
//! - `XGR-17`: `XGameStreamingImpl` (`IsStreaming = false`, `GetClients = 0`, all IIDs) and
//!   `XLauncherImpl` (`XLaunchUri` offline `E_ACCESSDENIED`, display timeout deferrals).
//! - `XGR-18`: `XAccessibilityImpl` / `XSpeech` (closed captions disabled, high contrast off,
//!   installed voice enumeration, silent 44-byte RIFF/WAVE TTS streams from text and SSML).
//! - `HLE-15`: `xg_xs.dll` edge cases (non-zero `options` in `XGSuggestSwizzleMode`, `E_INVALIDARG`
//!   with null `*pp_out` in `XGCreateTextureComputer`, bounds-checked `sample != 0`).
//! - `HLE-16`: `chad.dll` multi-stream pinned `Status` blocks, `XDspSubmitCommand` output zeroing
//!   with overflow/null checks, monotonic completion tickets, and teardown cleanup.
//! - `HLE-17`: `RegisterAppConstrainedChangeNotification` + `RegisterAppStateChangeNotification`
//!   context preservation and `HleHostState::fire_app_shutdown_notifications` `constrain(1) ->
//!   suspend(1)` ordering outside locks.
//! - `HLE-18`: Wide `NTUser` `*W` APIs (`RegisterClassExW`, `CreateWindowExW`, `PeekMessageW`,
//!   `GetMessageW`, `DispatchMessageW`, `DefWindowProcW`, `SendMessageW`, `PostMessageW`) and
//!   proportional fit-to-screen clamping for 4K windows on smaller display extents.
//! - UCRT math `errno` (`EDOM`/`ERANGE`) edge-case checks for `logf`/`exp2f`/`log10f`/`powf`.

use std::ffi::{CStr, c_void};
use std::mem::transmute;
use std::ptr;
use std::sync::Mutex;

use vk_d3d12x::{E_INVALIDARG, E_NOTIMPL, E_POINTER, Guid, HResult, S_OK, VtableSlot};
use vk_linux_hle::abi::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, FALSE, TRUE};
use vk_linux_hle::host_state::HleHostState;
use vk_linux_hle::resolver::LinuxHleResolver;
use vk_linux_hle::win32_core_sys::{
    RegisterAppConstrainedChangeNotification, RegisterAppStateChangeNotification,
    UnregisterAppConstrainedChangeNotification, UnregisterAppStateChangeNotification,
};
use vk_linux_hle::win32_crt::{crt_acos, crt_asin, crt_errno, crt_logf, crt_powf, crt_sqrt};
use vk_linux_hle::win32_crt_math::{
    crt_acosf, crt_asinf, crt_exp2f, crt_ldexp, crt_log10f, crt_log2f,
};
use vk_linux_hle::win32_ext_state::Win32Msg;
use vk_linux_hle::win32_ntuser_mf::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, PeekMessageW, PostMessageW,
    RegisterClassExW, SendMessageW, WndClassExW, fit_window_to_extent, ntuser_window_rect,
    ntuser_window_title,
};
use vk_linux_hle::xgameruntime::HRESULT_INSUFFICIENT_BUFFER;
use vk_linux_hle::xgameruntime_api::{
    HRESULT_NOT_SUPPORTED, IID_IUNKNOWN, QueryApiImpl, RuntimeObject,
};

unsafe fn vtable_slot<F: Copy>(obj: *mut c_void, slot: usize) -> F {
    // SAFETY: Caller passes a valid COM object returned by `QueryApiImpl` and a valid slot index.
    unsafe {
        let vtbl = *(obj as *const *const *const ());
        std::mem::transmute_copy(&*vtbl.add(slot))
    }
}

fn to_utf16z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

// ============================================================================
// XGR-16: XAppCaptureImpl & XAppCaptureMetadataImpl
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct TestCaptureSettings {
    width: u32,
    height: u32,
    max_record_ms: u64,
    encoding: u32,
    color_format: u32,
    is_capture_by_games_allowed: u8,
    _pad: [u8; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TestBroadcastStatus {
    flags: [u8; 9],
}

#[test]
fn xgr16_app_capture_all_iids_and_offline_contract() {
    let clsid_cap = Guid::new(
        0xa4f1_aee2,
        0x4bf1,
        0x4485,
        [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
    );
    let iid_cap2 = Guid::new(
        0x3a94_9778,
        0x772e,
        0x4799,
        [0xbd, 0xea, 0x0a, 0x66, 0x39, 0xe9, 0x6b, 0xaa],
    );
    let iid_cap3 = Guid::new(
        0x2bbc_a60a,
        0x619c,
        0x4fe1,
        [0x81, 0x2e, 0xfb, 0x5c, 0x1d, 0xbd, 0xcf, 0x51],
    );
    let iid_cap4 = Guid::new(
        0x22e6_72d7,
        0xb4e3,
        0x406c,
        [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
    );
    let clsid_meta = Guid::new(
        0x186d_5592,
        0xa72d,
        0x45fb,
        [0x95, 0x60, 0x11, 0xae, 0xd0, 0xe6, 0x64, 0x7a],
    );

    for iid in [clsid_cap, iid_cap2, iid_cap3, iid_cap4, IID_IUNKNOWN] {
        let mut obj = ptr::null_mut();
        // SAFETY: Valid GUID pointers and aligned out-pointer.
        assert_eq!(unsafe { QueryApiImpl(&clsid_cap, &iid, &mut obj) }, S_OK);
        assert!(!obj.is_null());

        // SAFETY: Valid `XAppCaptureImpl` COM singleton.
        unsafe {
            let take_shot: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(obj, 5);
            let enable_rec: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(obj, 9);
            let disable_rec: unsafe extern "win64" fn(*mut c_void) -> HResult =
                vtable_slot(obj, 10);
            let get_settings: unsafe extern "win64" fn(
                *mut c_void,
                *mut TestCaptureSettings,
            ) -> HResult = vtable_slot(obj, 11);
            let stop_rec: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(obj, 16);
            let cancel_rec: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(obj, 17);
            let release: unsafe extern "win64" fn(*const RuntimeObject) -> u32 =
                vtable_slot(obj, 2);

            assert_eq!(take_shot(obj), HRESULT_NOT_SUPPORTED);
            assert_eq!(enable_rec(obj), S_OK);
            assert_eq!(disable_rec(obj), S_OK);
            assert_eq!(stop_rec(obj), S_OK);
            assert_eq!(cancel_rec(obj), S_OK);

            let mut settings = TestCaptureSettings {
                width: 99,
                height: 99,
                max_record_ms: 99,
                encoding: 1,
                color_format: 1,
                is_capture_by_games_allowed: 1,
                _pad: [0; 7],
            };
            assert_eq!(get_settings(obj, &mut settings), S_OK);
            assert_eq!(settings.is_capture_by_games_allowed, 0);
            assert_eq!(settings.width, 0);
            assert_eq!(get_settings(obj, ptr::null_mut()), E_POINTER);
            assert!(release(obj.cast()) >= 1);
        }
    }

    let mut meta = ptr::null_mut();
    // SAFETY: Valid GUID pointers and aligned out-pointer.
    assert_eq!(unsafe { QueryApiImpl(&clsid_meta, &clsid_meta, &mut meta) }, S_OK);
    assert!(!meta.is_null());
    // SAFETY: Valid `XAppCaptureMetadataImpl` COM singleton.
    unsafe {
        let is_bcast: unsafe extern "win64" fn(*mut c_void) -> u8 = vtable_slot(meta, 3);
        let get_status: unsafe extern "win64" fn(
            *mut c_void,
            usize,
            *mut TestBroadcastStatus,
        ) -> HResult = vtable_slot(meta, 5);
        let add_str: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(meta, 8);
        let stop_all: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(meta, 15);
        let rem_bytes: unsafe extern "win64" fn(*mut c_void, *mut u64) -> HResult =
            vtable_slot(meta, 16);

        assert_eq!(is_bcast(meta), 0);
        let mut st = TestBroadcastStatus { flags: [1; 9] };
        assert_eq!(get_status(meta, 1, &mut st), S_OK);
        assert_eq!(st.flags, [0; 9]);
        assert_eq!(add_str(meta), S_OK);
        assert_eq!(stop_all(meta), S_OK);
        let mut remaining = 123u64;
        assert_eq!(rem_bytes(meta, &mut remaining), S_OK);
        assert_eq!(remaining, 0);
    }
}

// ============================================================================
// XGR-17: XGameStreamingImpl & XLauncherImpl
// ============================================================================

#[test]
fn xgr17_game_streaming_and_launcher_offline_contract() {
    let clsid_stream = Guid::new(
        0x0a21_92aa,
        0xb2d5,
        0x4d58,
        [0x83, 0xbe, 0x38, 0x3b, 0x6d, 0x80, 0x79, 0x9e],
    );
    let iid_stream1 = Guid::new(
        0x8aff_07f5,
        0xa1bf,
        0x4db8,
        [0x80, 0xa5, 0x31, 0xcc, 0xa0, 0xde, 0x51, 0xb7],
    );
    let iid_stream2 = Guid::new(
        0x5f5e_5169,
        0x746c,
        0x4001,
        [0xad, 0x1c, 0xda, 0x72, 0x8d, 0x01, 0xc9, 0xeb],
    );
    let iid_stream3 = Guid::new(
        0x5778_6622,
        0x6605,
        0x46d0,
        [0xb9, 0x17, 0x0f, 0x22, 0xbb, 0xcd, 0x9c, 0x52],
    );
    let clsid_launcher = Guid::new(
        0x1b33_9674,
        0x328d,
        0x4283,
        [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
    );

    for iid in [clsid_stream, iid_stream1, iid_stream2, iid_stream3, IID_IUNKNOWN] {
        let mut obj = ptr::null_mut();
        // SAFETY: Valid GUID pointers and aligned out-pointer.
        assert_eq!(unsafe { QueryApiImpl(&clsid_stream, &iid, &mut obj) }, S_OK);
        assert!(!obj.is_null());

        // SAFETY: Valid `XGameStreamingImpl` COM singleton.
        unsafe {
            let init: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(obj, 3);
            let is_streaming: unsafe extern "win64" fn(*mut c_void) -> u8 = vtable_slot(obj, 5);
            let client_count: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(obj, 9);
            let get_clients: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *mut u64,
                *mut u32,
            ) -> HResult = vtable_slot(obj, 10);
            let conn_state: unsafe extern "win64" fn(*mut c_void, u64) -> u32 =
                vtable_slot(obj, 11);
            let reg_conn: unsafe extern "win64" fn(
                *mut c_void,
                usize,
                *mut c_void,
                *const c_void,
                *mut u64,
            ) -> HResult = vtable_slot(obj, 12);
            let unreg_conn: unsafe extern "win64" fn(*mut c_void, u64, u8) -> u8 =
                vtable_slot(obj, 13);

            assert_eq!(init(obj), S_OK);
            assert_eq!(is_streaming(obj), 0);
            assert_eq!(client_count(obj), 0);
            let mut buf = [0u64; 4];
            let mut used = 99u32;
            assert_eq!(get_clients(obj, 4, buf.as_mut_ptr(), &mut used), S_OK);
            assert_eq!(used, 0);
            assert_eq!(conn_state(obj, 1), 0);

            let mut tok = 0u64;
            assert_eq!(
                reg_conn(obj, 0, ptr::null_mut(), 0x1000 as *const c_void, &mut tok),
                S_OK
            );
            assert_ne!(tok, 0);
            assert_eq!(unreg_conn(obj, tok, 0), 1);
        }
    }

    let mut launcher = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid GUID pointers and aligned out-pointer.
        unsafe { QueryApiImpl(&clsid_launcher, &clsid_launcher, &mut launcher) },
        S_OK
    );
    assert!(!launcher.is_null());

    // SAFETY: Valid `XLauncherImpl` COM singleton.
    unsafe {
        let launch_uri: unsafe extern "win64" fn(*mut c_void, usize, *const u8) -> HResult =
            vtable_slot(launcher, 3);
        let acquire_def: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HResult =
            vtable_slot(launcher, 4);
        let close_def: unsafe extern "win64" fn(*mut c_void, *mut c_void) =
            vtable_slot(launcher, 5);

        let e_accessdenied = 0x8007_0005u32 as i32;
        assert_eq!(
            launch_uri(launcher, 1, c"https://example.invalid".as_ptr().cast()),
            e_accessdenied
        );
        let mut def = ptr::null_mut();
        assert_eq!(acquire_def(launcher, &mut def), S_OK);
        assert!(!def.is_null());
        close_def(launcher, def);
        assert_eq!(acquire_def(launcher, ptr::null_mut()), E_POINTER);
    }
}

// ============================================================================
// XGR-18: XAccessibilityImpl / XSpeech
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TestClosedCaptionProps {
    bg: u32,
    font: u32,
    window: u32,
    edge: u32,
    style: u32,
    scale: f32,
    enabled: u8,
    _pad: [u8; 3],
}

#[repr(C)]
struct TestVoiceInfo {
    description: *const u8,
    display_name: *const u8,
    gender: u32,
    _pad: u32,
    voice_id: *const u8,
    language: *const u8,
}

unsafe extern "win64" fn count_voice_cb(info: *const TestVoiceInfo, ctx: *mut c_void) -> u8 {
    // SAFETY: Test passes a valid `&mut (usize, String)` context and runtime passes valid voice info.
    unsafe {
        let state = &mut *(ctx.cast::<(usize, String)>());
        state.0 += 1;
        if !info.is_null() && !(*info).voice_id.is_null() {
            state.1 = CStr::from_ptr((*info).voice_id.cast())
                .to_string_lossy()
                .into_owned();
        }
    }
    1
}

#[test]
fn xgr18_accessibility_and_speech_offline_silent_wave() {
    let clsid_acc = Guid::new(
        0x3e24_1977,
        0x6237,
        0x41e9,
        [0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1],
    );
    let iid_acc2 = Guid::new(
        0xd722_b373,
        0x8c4d,
        0x4692,
        [0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d],
    );

    for iid in [clsid_acc, iid_acc2, IID_IUNKNOWN] {
        let mut obj = ptr::null_mut();
        // SAFETY: Valid GUID pointers and aligned out-pointer.
        assert_eq!(unsafe { QueryApiImpl(&clsid_acc, &iid, &mut obj) }, S_OK);
        assert!(!obj.is_null());

        // SAFETY: Valid `XAccessibilityImpl` COM singleton.
        unsafe {
            let cc_props: unsafe extern "win64" fn(
                *mut c_void,
                *mut TestClosedCaptionProps,
            ) -> HResult = vtable_slot(obj, 3);
            let cc_set: unsafe extern "win64" fn(*mut c_void, u8) -> HResult = vtable_slot(obj, 4);
            let hc_mode: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
                vtable_slot(obj, 5);
            let enum_voices: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                unsafe extern "win64" fn(*const TestVoiceInfo, *mut c_void) -> u8,
            ) -> HResult = vtable_slot(obj, 8);
            let create_synth: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HResult =
                vtable_slot(obj, 9);
            let close_synth: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HResult =
                vtable_slot(obj, 10);
            let set_default: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HResult =
                vtable_slot(obj, 11);
            let set_custom: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
            ) -> HResult = vtable_slot(obj, 12);
            let stream_text: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
                *mut *mut c_void,
            ) -> HResult = vtable_slot(obj, 13);
            let close_stream: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> HResult =
                vtable_slot(obj, 14);
            let stream_size: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                *mut usize,
            ) -> HResult = vtable_slot(obj, 15);
            let stream_data: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                usize,
                *mut u8,
                *mut usize,
            ) -> HResult = vtable_slot(obj, 16);
            let stream_ssml: unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                *const u8,
                *mut *mut c_void,
            ) -> HResult = vtable_slot(obj, 21);

            let mut props = TestClosedCaptionProps {
                bg: 1,
                font: 1,
                window: 1,
                edge: 1,
                style: 1,
                scale: 2.0,
                enabled: 1,
                _pad: [0; 3],
            };
            assert_eq!(cc_props(obj, &mut props), S_OK);
            assert_eq!(props.enabled, 0);
            assert_eq!(cc_set(obj, 1), S_OK);

            let mut hc = 7u32;
            assert_eq!(hc_mode(obj, &mut hc), S_OK);
            assert_eq!(hc, 0);

            let mut voice_state = (0usize, String::new());
            assert_eq!(
                enum_voices(
                    obj,
                    (&raw mut voice_state).cast(),
                    count_voice_cb
                ),
                S_OK
            );
            assert_eq!(voice_state.0, 1);
            assert_eq!(voice_state.1, "offline-silent");

            let mut synth = ptr::null_mut();
            assert_eq!(create_synth(obj, &mut synth), S_OK);
            assert!(!synth.is_null());
            assert_eq!(set_default(obj, synth), S_OK);
            assert_eq!(set_custom(obj, synth, c"offline-silent".as_ptr().cast()), S_OK);

            for create_fn in [stream_text, stream_ssml] {
                let mut null_stream = 0x1000usize as *mut c_void;
                assert_eq!(create_fn(obj, synth, ptr::null(), &mut null_stream), E_INVALIDARG);
                assert!(null_stream.is_null());

                let mut stream = ptr::null_mut();
                assert_eq!(create_fn(obj, synth, c"hello".as_ptr().cast(), &mut stream), S_OK);
                assert!(!stream.is_null());

                let mut sz = 0usize;
                assert_eq!(stream_size(obj, stream, &mut sz), S_OK);
                assert_eq!(sz, 44);

                let mut small = [0u8; 8];
                let mut used = 99usize;
                assert_eq!(
                    stream_data(obj, stream, small.len(), small.as_mut_ptr(), &mut used),
                    HRESULT_INSUFFICIENT_BUFFER
                );
                assert_eq!(used, 0);

                let mut wav = vec![0u8; sz];
                assert_eq!(
                    stream_data(obj, stream, wav.len(), wav.as_mut_ptr(), &mut used),
                    S_OK
                );
                assert_eq!(used, 44);
                assert_eq!(&wav[..4], b"RIFF");
                assert_eq!(&wav[8..16], b"WAVEfmt ");
                assert_eq!(&wav[36..40], b"data");
                assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 0);
                assert_eq!(close_stream(obj, stream), S_OK);
            }
            assert_eq!(close_synth(obj, synth), S_OK);
        }
    }
}

// ============================================================================
// HLE-15: XG Edge Cases
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestXgDesc {
    dimension: u32,
    _pad0: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    _pad1: u32,
}

#[test]
fn hle15_xg_options_invalid_desc_and_sample_bounds() {
    let r = LinuxHleResolver::new();
    let suggest_addr = r.resolve_export_by_name("xg_xs.dll", "XGSuggestSwizzleMode").unwrap();
    let create_addr = r.resolve_export_by_name("xg_xs.dll", "XGCreateTextureComputer").unwrap();

    // SAFETY: Exact `extern "win64"` signatures for `xg_xs.dll`.
    let suggest: unsafe extern "win64" fn(*const TestXgDesc, u32, *mut u32) -> HResult =
        unsafe { transmute(suggest_addr) };
    // SAFETY: Exact `extern "win64"` signature.
    let create: unsafe extern "win64" fn(*const TestXgDesc, *mut *mut c_void) -> HResult =
        unsafe { transmute(create_addr) };

    let desc_2d = TestXgDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        layout: 0,
        flags: 0,
        ..Default::default()
    };

    // 1. Non-zero `options` flags are ignored in `XGSuggestSwizzleMode` (returns S_OK).
    let mut mode0 = 0u32;
    let mut mode_flags = 0u32;
    // SAFETY: Valid descriptors and aligned out-pointers.
    unsafe {
        assert_eq!(suggest(&desc_2d, 0, &mut mode0), S_OK);
        assert_eq!(suggest(&desc_2d, 0xFFFF_0001, &mut mode_flags), S_OK);
    }
    assert_eq!(mode_flags, mode0);

    // 2. Unsupported desc in `XGCreateTextureComputer` returns `E_INVALIDARG` with null `*pp_out`.
    let bad_desc = TestXgDesc {
        format: 9999,
        ..desc_2d
    };
    let mut out_comp = 0xDEAD_BEEFusize as *mut c_void;
    // SAFETY: Valid desc and aligned out-pointer.
    assert_eq!(unsafe { create(&bad_desc, &mut out_comp) }, E_INVALIDARG);
    assert!(out_comp.is_null());

    // 3. `sample != 0` bounds-checked against `sample_count`:
    //    For 4x MSAA, `sample = 1..=3` passes bounds check (hits MSAA `E_NOTIMPL`), while
    //    `sample = 4` fails bounds check with `E_INVALIDARG`.
    let msaa_desc = TestXgDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 4,
        layout: 0x100 | 9, // Sw64KbS
        flags: 1,
        ..Default::default()
    };
    let mut msaa_comp = ptr::null_mut();
    // SAFETY: Valid MSAA descriptor and aligned out-pointer.
    assert_eq!(unsafe { create(&msaa_desc, &mut msaa_comp) }, S_OK);
    assert!(!msaa_comp.is_null());

    // SAFETY: Valid `IXGTextureAddressComputer` returned by `XGCreateTextureComputer`.
    unsafe {
        let vtbl = *(msaa_comp as *const *const VtableSlot);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(1));
        let copy_from: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> HResult = transmute(*vtbl.add(9));

        let mut linear = vec![0u8; 64 * 64 * 4];
        let tiled = vec![0u8; 64 * 64 * 16 * 4];
        // In-bounds non-zero sample index (sample 2 of 4) is NOT rejected with E_INVALIDARG:
        assert_eq!(
            copy_from(
                msaa_comp,
                linear.as_mut_ptr().cast(),
                0,
                0,
                2,
                tiled.as_ptr().cast(),
                64 * 4,
                0,
            ),
            E_NOTIMPL
        );
        // Out-of-bounds sample index (sample 4 of 4) is rejected with E_INVALIDARG:
        assert_eq!(
            copy_from(
                msaa_comp,
                linear.as_mut_ptr().cast(),
                0,
                0,
                4,
                tiled.as_ptr().cast(),
                64 * 4,
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(release(msaa_comp), 0);
    }
}

// ============================================================================
// HLE-16: Chad DSP Multi-Stream Status, Output Zeroing & Monotonic Tickets
// ============================================================================

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct TestDspStreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TestDspCommand {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

#[test]
fn hle16_chad_per_stream_status_zeroing_and_monotonic_tickets() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let r = LinuxHleResolver::new();
    // SAFETY: Exact `extern "win64"` signatures for `chad.dll`.
    unsafe {
        let connect: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *mut *mut c_void,
        ) -> HResult = transmute(
            r.resolve_export_by_name("chad.dll", "XDspConnectWithMaximumStreamLimit")
                .unwrap(),
        );
        let disconnect: unsafe extern "win64" fn(*mut c_void) -> HResult =
            transmute(r.resolve_export_by_name("chad.dll", "XDspDisconnect").unwrap());
        let activate: unsafe extern "win64" fn(
            *mut c_void,
            *const TestDspStreamDesc,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> HResult = transmute(r.resolve_export_by_name("chad.dll", "XDspActivate").unwrap());
        let deactivate: unsafe extern "win64" fn(*mut c_void, u64, u64, u64) -> HResult =
            transmute(r.resolve_export_by_name("chad.dll", "XDspDeactivate").unwrap());
        let submit: unsafe extern "win64" fn(
            *mut c_void,
            *const TestDspCommand,
            *mut u32,
        ) -> HResult = transmute(r.resolve_export_by_name("chad.dll", "XDspSubmitCommand").unwrap());

        let mut base = vec![0u8; 0x10_0000];
        let mut client = ptr::null_mut();
        assert_eq!(
            connect(base.as_mut_ptr().cast(), 0x10_0000, 16, 4, 2, &mut client),
            S_OK
        );

        let ir = vec![0f32; 0x800];
        let stereo_desc = TestDspStreamDesc {
            kind: 1,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let mono_desc = TestDspStreamDesc {
            kind: 2,
            options: 0,
            frames: 0x200,
            channels: 1,
            ir_floats: 0,
            ir: ptr::null(),
        };
        // Reject invalid stereo option on mono stream and zero out-pointers on error:
        let bad_desc = TestDspStreamDesc {
            channels: 1,
            ..stereo_desc
        };
        let (mut st_bad, mut stream_bad) =
            (0x1000usize as *mut c_void, 0x2000usize as *mut c_void);
        assert_eq!(activate(client, &bad_desc, &mut st_bad, &mut stream_bad), E_INVALIDARG);
        assert!(st_bad.is_null());
        assert!(stream_bad.is_null());

        // Enforce `channels <= max_channel_count` on a mono-only client:
        let mut mono_client = ptr::null_mut();
        assert_eq!(
            connect(base.as_mut_ptr().cast(), 0x10_0000, 16, 4, 1, &mut mono_client),
            S_OK
        );
        let (mut st_mc, mut s_mc) = (0x3000usize as *mut c_void, 0x4000usize as *mut c_void);
        assert_eq!(activate(mono_client, &stereo_desc, &mut st_mc, &mut s_mc), E_INVALIDARG);
        assert!(st_mc.is_null());
        assert!(s_mc.is_null());
        assert_eq!(disconnect(mono_client), S_OK);

        // Activate two concurrent streams -> distinct pinned status & stream blocks.
        let (mut st1, mut s1) = (ptr::null_mut(), ptr::null_mut());
        let (mut st2, mut s2) = (ptr::null_mut(), ptr::null_mut());
        assert_eq!(activate(client, &stereo_desc, &mut st1, &mut s1), S_OK);
        assert_eq!(activate(client, &mono_desc, &mut st2, &mut s2), S_OK);
        assert_ne!(st1, st2);
        assert_ne!(s1, s2);

        // Submit twice on stream 1: zeroes `0x400 * 2` floats and advances ticket 1 -> 2 without
        // touching stream 2's status block!
        let mut out1 = vec![42.0f32; 0x800];
        let input1 = vec![0.5f32; 0x800];
        let cmd1 = TestDspCommand {
            gains: [1.0, 1.0],
            input: input1.as_ptr(),
            output: out1.as_mut_ptr(),
            reserved: 0,
        };
        let mut t1 = 0u32;
        assert_eq!(submit(s1, &cmd1, &mut t1), S_OK);
        assert_eq!(t1, 1);
        assert!(out1.iter().all(|&v| v == 0.0));
        let d1 = std::slice::from_raw_parts(st1.cast::<u32>(), 4);
        let d2 = std::slice::from_raw_parts(st2.cast::<u32>(), 4);
        assert_eq!((d1[0], d1[1], d1[3]), (1, 1, 0));
        assert_eq!((d2[0], d2[1], d2[3]), (0, 0, 0));

        // Second submission on stream 1 advances ticket to 2; null output pointer is safe.
        let cmd1_null = TestDspCommand {
            output: ptr::null_mut(),
            ..cmd1
        };
        assert_eq!(submit(s1, &cmd1_null, &mut t1), S_OK);
        assert_eq!(t1, 2);
        assert_eq!(std::slice::from_raw_parts(st1.cast::<u32>(), 4)[1], 2);

        // First submission on stream 2 zeroes `0x200 * 1` floats and advances stream 2 to ticket 1.
        let mut out2 = vec![-7.0f32; 0x200];
        let cmd2 = TestDspCommand {
            gains: [1.0, 0.0],
            input: ptr::null(),
            output: out2.as_mut_ptr(),
            reserved: 0,
        };
        let mut t2 = 0u32;
        assert_eq!(submit(s2, &cmd2, &mut t2), S_OK);
        assert_eq!(t2, 1);
        assert!(out2.iter().all(|&v| v == 0.0));
        assert_eq!(std::slice::from_raw_parts(st2.cast::<u32>(), 4)[1], 1);

        // Deactivate stream 1 -> subsequent submit on stream 1 fails cleanly, stream 2 still works.
        assert_eq!(deactivate(s1, 0, 0, 0), S_OK);
        assert_eq!(submit(s1, &cmd1_null, &mut t1), E_INVALIDARG);
        assert_eq!(submit(s2, &cmd2, &mut t2), S_OK);
        assert_eq!(t2, 2);

        assert_eq!(deactivate(s2, 0, 0, 0), S_OK);
        assert_eq!(disconnect(client), S_OK);
    }
}

// ============================================================================
// HLE-17: App Lifecycle Shutdown Ordering (constrain(1) -> suspend(1))
// ============================================================================

static LIFECYCLE_LOG: Mutex<Vec<(&'static str, u8, usize)>> = Mutex::new(Vec::new());

unsafe extern "win64" fn on_constrained(flag: u8, ctx: *mut c_void) {
    LIFECYCLE_LOG.lock().unwrap().push(("constrain", flag, ctx as usize));
}

unsafe extern "win64" fn on_suspend(flag: u8, ctx: *mut c_void) {
    LIFECYCLE_LOG.lock().unwrap().push(("suspend", flag, ctx as usize));
}

unsafe extern "win64" fn on_constrained_unregister_suspend(flag: u8, ctx: *mut c_void) {
    let target_cookie = ctx as usize;
    LIFECYCLE_LOG
        .lock()
        .unwrap()
        .push(("constrain_unreg", flag, target_cookie));
    UnregisterAppStateChangeNotification(target_cookie);
}

#[test]
fn hle17_app_shutdown_fires_constrain_before_suspend_with_preserved_context() {
    LIFECYCLE_LOG.lock().unwrap().clear();

    // Without an active host, registration zeroes `*registration` and fails cleanly.
    let mut no_host_cookie = 0xDEADusize;
    assert_eq!(
        // SAFETY: Valid callback pointer and aligned writable out-pointer.
        unsafe {
            RegisterAppStateChangeNotification(
                on_suspend as *const () as *const c_void,
                ptr::null_mut(),
                &mut no_host_cookie,
            )
        },
        ERROR_INVALID_PARAMETER
    );
    assert_eq!(no_host_cookie, 0);

    let host = HleHostState::new();
    let _guard = host.activate();

    let (mut s_cookie1, mut s_cookie2, mut c_cookie1, mut c_cookie2) = (0, 0, 0, 0);
    // Register suspend BEFORE constrain to prove shutdown still enforces constrain -> suspend order.
    // SAFETY: Valid `extern "win64"` callback pointers and aligned out-pointers.
    unsafe {
        assert_eq!(
            RegisterAppStateChangeNotification(
                on_suspend as *const () as *const c_void,
                0x2001 as *mut c_void,
                &mut s_cookie1,
            ),
            ERROR_SUCCESS
        );
        assert_eq!(
            RegisterAppStateChangeNotification(
                on_suspend as *const () as *const c_void,
                0x2002 as *mut c_void,
                &mut s_cookie2,
            ),
            ERROR_SUCCESS
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(
                on_constrained as *const () as *const c_void,
                0x1001 as *mut c_void,
                &mut c_cookie1,
            ),
            ERROR_SUCCESS
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(
                on_constrained as *const () as *const c_void,
                0x1002 as *mut c_void,
                &mut c_cookie2,
            ),
            ERROR_SUCCESS
        );
    }

    // Unregister one from each list to verify unregistration works cleanly.
    UnregisterAppConstrainedChangeNotification(c_cookie2);
    UnregisterAppStateChangeNotification(s_cookie1);

    let count = host.fire_app_shutdown_notifications();
    assert_eq!(count, 2);
    assert_eq!(
        *LIFECYCLE_LOG.lock().unwrap(),
        vec![("constrain", 1, 0x1001), ("suspend", 1, 0x2002)]
    );

    // Re-entrant unregistration during shutdown skips the unregistered suspend callback cleanly.
    LIFECYCLE_LOG.lock().unwrap().clear();
    UnregisterAppConstrainedChangeNotification(c_cookie1);
    let mut c_unreg = 0usize;
    assert_eq!(
        // SAFETY: Valid `extern "win64"` callback pointer and aligned out-pointer.
        unsafe {
            RegisterAppConstrainedChangeNotification(
                on_constrained_unregister_suspend as *const () as *const c_void,
                s_cookie2 as *mut c_void,
                &mut c_unreg,
            )
        },
        ERROR_SUCCESS
    );
    let count_reentrant = host.fire_app_shutdown_notifications();
    assert_eq!(count_reentrant, 1);
    assert_eq!(
        *LIFECYCLE_LOG.lock().unwrap(),
        vec![("constrain_unreg", 1, s_cookie2)]
    );
}

// ============================================================================
// HLE-18: Wide NTUser *W APIs & Fit-to-Screen Clamping
// ============================================================================

static WNDPROC_LOG: Mutex<Vec<(usize, u32, usize, isize)>> = Mutex::new(Vec::new());

unsafe extern "win64" fn test_wide_wndproc(
    hwnd: usize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    WNDPROC_LOG.lock().unwrap().push((hwnd, msg, wparam, lparam));
    if msg == 0x0401 {
        return (wparam as isize) + lparam;
    }
    DefWindowProcW(hwnd, msg, wparam, lparam)
}

#[test]
fn hle18_wide_ntuser_apis_and_fit_to_screen_clamping() {
    WNDPROC_LOG.lock().unwrap().clear();

    // Resolver exports all 8 new wide/message NTUser symbols under user32 and rtcore api-sets.
    let r = LinuxHleResolver::new();
    for dll in ["user32.dll", "ext-ms-win-rtcore-ntuser-window-l1-1-0.dll"] {
        for sym in [
            "RegisterClassExW",
            "CreateWindowExW",
            "PeekMessageW",
            "GetMessageW",
            "DispatchMessageW",
            "DefWindowProcW",
            "SendMessageW",
            "PostMessageW",
        ] {
            assert!(
                r.resolve_export_by_name(dll, sym).is_some(),
                "missing export {dll}!{sym}"
            );
        }
    }

    // Pure fit-to-screen geometry checks.
    assert_eq!(
        fit_window_to_extent(0, 0, 0, 3840, 2160, Some((1920, 1080))),
        (0, 0, 1920, 1080)
    );
    assert_eq!(
        fit_window_to_extent(0, 0, 0, 3840, 2160, Some((1920, 1040))),
        (36, 0, 1848, 1040)
    );
    assert_eq!(
        fit_window_to_extent(0, 50, 60, 1280, 720, Some((1920, 1080))),
        (50, 60, 1280, 720)
    );
    // Child windows are never clamped.
    assert_eq!(
        fit_window_to_extent(0x100, 10, 20, 3840, 2160, Some((1920, 1080))),
        (10, 20, 3840, 2160)
    );

    let host = HleHostState::new();
    let _guard = host.activate();
    host.set_display_extent(1920, 1080);

    let class_w = to_utf16z("WideTestClass");
    let title_w = to_utf16z("Wide Title 4K");
    let wc = WndClassExW {
        cb_size: std::mem::size_of::<WndClassExW>() as u32,
        style: 0,
        lpfn_wnd_proc: test_wide_wndproc as *const () as *const c_void,
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: 0,
        h_icon: 0,
        h_cursor: 0,
        hbr_background: 0,
        lpsz_menu_name: ptr::null(),
        lpsz_class_name: class_w.as_ptr(),
        h_icon_sm: 0,
    };

    // SAFETY: Valid UTF-16LE buffers and `WndClassExW`.
    let atom = unsafe { RegisterClassExW(&wc) };
    assert_ne!(atom, 0);

    // SAFETY: Valid class atom and UTF-16LE window title.
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            atom as usize as *const u16,
            title_w.as_ptr(),
            0,
            0,
            0,
            3840,
            2160,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    };
    assert_ne!(hwnd, 0);
    assert_eq!(ntuser_window_title(hwnd).as_deref(), Some("Wide Title 4K"));
    assert_eq!(ntuser_window_rect(hwnd), Some((0, 0, 1920, 1080)));

    // WS_CHILD (0x4000_0000) and WS_EX_TOOLWINDOW (0x0000_0080) skip fit-to-screen clamping.
    // SAFETY: Valid class atom and UTF-16LE window title.
    let child_hwnd = unsafe {
        CreateWindowExW(
            0,
            atom as usize as *const u16,
            title_w.as_ptr(),
            0x4000_0000,
            10,
            20,
            3840,
            2160,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    };
    assert_eq!(ntuser_window_rect(child_hwnd), Some((10, 20, 3840, 2160)));
    // SAFETY: Valid class atom and UTF-16LE window title.
    let tool_hwnd = unsafe {
        CreateWindowExW(
            0x0000_0080,
            atom as usize as *const u16,
            title_w.as_ptr(),
            0,
            15,
            25,
            3840,
            2160,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    };
    assert_eq!(ntuser_window_rect(tool_hwnd), Some((15, 25, 3840, 2160)));

    // Synchronous SendMessageW invokes WndProc immediately and returns LRESULT.
    assert_eq!(SendMessageW(hwnd, 0x0401, 100, 23), 123);

    // PostMessageW -> PeekMessageW (no remove) -> GetMessageW -> DispatchMessageW.
    assert_eq!(PostMessageW(hwnd, 0x0401, 7, 35), TRUE);
    assert_eq!(PostMessageW(hwnd, 0x0010, 0, 0), TRUE); // WM_CLOSE

    let mut msg = Win32Msg::default();
    // SAFETY: Aligned writable `Win32Msg`.
    unsafe {
        assert_eq!(PeekMessageW(&mut msg, hwnd, 0, 0, 0), TRUE);
        assert_eq!(msg.message, 0x0401);
        assert_eq!(GetMessageW(&mut msg, hwnd, 0, 0), TRUE);
        assert_eq!(DispatchMessageW(&msg), 42);

        // Next message is WM_CLOSE -> DefWindowProcW marks closed -> GetMessageW yields WM_QUIT (0).
        assert_eq!(GetMessageW(&mut msg, hwnd, 0, 0), TRUE);
        assert_eq!(msg.message, 0x0010);
        assert_eq!(DispatchMessageW(&msg), 0);

        assert_eq!(GetMessageW(&mut msg, hwnd, 0, 0), FALSE);
        assert_eq!(msg.message, 0x0012); // WM_QUIT
    }
    assert_eq!(PostMessageW(0xDEAD_BEEF, 0x0401, 0, 0), FALSE);
}

// ============================================================================
// UCRT Math ABI & `errno` Edge Cases (`logf`, `exp2f`, `log10f`, `powf`, etc.)
// ============================================================================

#[test]
fn ucrt_math_errno_domain_and_range_edge_cases() {
    const EDOM: i32 = 33;
    const ERANGE: i32 = 34;

    // SAFETY: `crt_errno` returns a valid thread-local `*mut i32`.
    let set_zero = || unsafe { *crt_errno() = 0 };
    // SAFETY: `crt_errno` returns a valid thread-local `*mut i32`.
    let get_errno = || unsafe { *crt_errno() };

    // Valid finite inputs leave errno untouched and return accurate IEEE-754 values.
    set_zero();
    assert!((crt_logf(std::f32::consts::E) - 1.0).abs() < 1e-6);
    assert!((crt_exp2f(3.0) - 8.0).abs() < 1e-6);
    assert!((crt_log10f(1000.0) - 3.0).abs() < 1e-6);
    assert!((crt_log2f(16.0) - 4.0).abs() < 1e-6);
    assert!((crt_powf(2.0, 5.0) - 32.0).abs() < 1e-6);
    assert_eq!(get_errno(), 0);

    // Pole error: logf(0.0) / log10f(0.0) -> -inf + ERANGE.
    set_zero();
    assert_eq!(crt_logf(0.0), f32::NEG_INFINITY);
    assert_eq!(get_errno(), ERANGE);

    set_zero();
    assert_eq!(crt_log10f(0.0), f32::NEG_INFINITY);
    assert_eq!(get_errno(), ERANGE);

    // Domain error: logf(-1.0) / log10f(-2.0) / powf(-2.0, 0.5) -> NaN + EDOM.
    set_zero();
    assert!(crt_logf(-1.0).is_nan());
    assert_eq!(get_errno(), EDOM);

    set_zero();
    assert!(crt_log10f(-2.0).is_nan());
    assert_eq!(get_errno(), EDOM);

    set_zero();
    assert!(crt_powf(-2.0, 0.5).is_nan());
    assert_eq!(get_errno(), EDOM);

    // Overflow & underflow: exp2f(200.0), exp2f(-200.0), ldexp(1.0, 4000) -> ERANGE.
    set_zero();
    assert_eq!(crt_exp2f(200.0), f32::INFINITY);
    assert_eq!(get_errno(), ERANGE);

    set_zero();
    assert_eq!(crt_exp2f(-200.0), 0.0);
    assert_eq!(get_errno(), ERANGE);

    set_zero();
    assert_eq!(crt_ldexp(1.0, 4000), f64::INFINITY);
    assert_eq!(get_errno(), ERANGE);

    // Domain errors for infinite inputs: sqrt(-inf), asin(±inf), acos(±inf) -> NaN + EDOM.
    set_zero();
    assert!(crt_sqrt(f64::NEG_INFINITY).is_nan());
    assert_eq!(get_errno(), EDOM);

    set_zero();
    assert!(crt_acos(f64::INFINITY).is_nan());
    assert_eq!(get_errno(), EDOM);

    set_zero();
    assert!(crt_asin(f64::NEG_INFINITY).is_nan());
    assert_eq!(get_errno(), EDOM);

    set_zero();
    assert!(crt_acosf(f32::INFINITY).is_nan());
    assert_eq!(get_errno(), EDOM);

    set_zero();
    assert!(crt_asinf(f32::NEG_INFINITY).is_nan());
    assert_eq!(get_errno(), EDOM);

    // NaN inputs propagate NaN without spuriously setting errno.
    set_zero();
    assert!(crt_logf(f32::NAN).is_nan());
    assert!(crt_exp2f(f32::NAN).is_nan());
    assert!(crt_log10f(f32::NAN).is_nan());
    assert!(crt_sqrt(f64::NAN).is_nan());
    assert!(crt_acosf(f32::NAN).is_nan());
    assert_eq!(get_errno(), 0);
}

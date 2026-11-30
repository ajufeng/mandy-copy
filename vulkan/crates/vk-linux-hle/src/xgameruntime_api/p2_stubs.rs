//! Offline P2 `xgameruntime` COM runtime classes served via [`super::QueryApiImpl`]
//! (`extern "win64"`):
//! - `XAppCaptureImpl` (`a4f1aee2-4bf1-4485-b008-a7c26d52ac27`) & `XAppCaptureMetadataImpl`
//!   (`186d5592-a72d-45fb-9560-11aed0e6647a`): clean offline no-ops / capture inactive.
//! - `XGameStreamingImpl` (`0a2192aa-b2d5-4d58-83be-383b6d80799e`) & `XLauncherImpl`
//!   (`1b339674-328d-4283-a200-3171f18d3639`): `IsStreaming = false`, `GetClients = 0`,
//!   offline `XLaunchUri` (`E_ACCESSDENIED`, never launches external browsers), and display
//!   timeout deferral handles.
//! - `XAccessibilityImpl` / `XSpeech` (`3e241977-6237-41e9-8559-102c2d9983f1`): closed captions
//!   disabled, high contrast off, and silent empty-WAVE TTS streams.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{checked_write, hle_ffi_guard, read_ascii_z};
use crate::threads::enter_host_frame;
use crate::xgameruntime::HRESULT_INSUFFICIENT_BUFFER;
use crate::xgameruntime_api::{
    HRESULT_NOT_SUPPORTED, RuntimeBinding, RuntimeObject, RuntimeVtable, next_token, put_out,
    runtime_add_ref, runtime_query_interface, runtime_release,
};

type This = *const RuntimeObject;

/// `E_ACCESSDENIED` (`0x8007_0005`).
pub const E_ACCESSDENIED: HResult = 0x8007_0005u32 as i32;
/// `E_GAMESTREAMING_NOT_INITIALIZED` (`0x8924_5400`, low byte `0x00` also reads as `false`).
pub const E_GAMESTREAMING_NOT_INITIALIZED: HResult = 0x8924_5400u32 as i32;

// ============================================================================
// GUIDs (XGR-16, XGR-17, XGR-18)
// ============================================================================

/// `XAppCaptureImpl` class / `IXAppCaptureImpl` GUID (`a4f1aee2-4bf1-4485-b008-a7c26d52ac27`).
pub const CLSID_XAPPCAPTURE: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// `IXAppCaptureImpl2` IID (`3a949778-772e-4799-bdea-0a6639e96baa`).
pub const IID_XAPPCAPTURE_2: Guid = Guid::new(
    0x3a94_9778,
    0x772e,
    0x4799,
    [0xbd, 0xea, 0x0a, 0x66, 0x39, 0xe9, 0x6b, 0xaa],
);
/// `IXAppCaptureImpl3` IID (`2bbca60a-619c-4fe1-812e-fb5c1dbdcf51`).
pub const IID_XAPPCAPTURE_3: Guid = Guid::new(
    0x2bbc_a60a,
    0x619c,
    0x4fe1,
    [0x81, 0x2e, 0xfb, 0x5c, 0x1d, 0xbd, 0xcf, 0x51],
);
/// `IXAppCaptureImpl4` IID (`22e672d7-b4e3-406c-bd50-8f0d25236f9e`).
pub const IID_XAPPCAPTURE_4: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);
/// `XAppCaptureMetadataImpl` class / IID (`186d5592-a72d-45fb-9560-11aed0e6647a`).
pub const CLSID_XAPPCAPTURE_METADATA: Guid = Guid::new(
    0x186d_5592,
    0xa72d,
    0x45fb,
    [0x95, 0x60, 0x11, 0xae, 0xd0, 0xe6, 0x64, 0x7a],
);

/// `XGameStreamingImpl` class GUID (`0a2192aa-b2d5-4d58-83be-383b6d80799e`).
pub const CLSID_XGAMESTREAMING: Guid = Guid::new(
    0x0a21_92aa,
    0xb2d5,
    0x4d58,
    [0x83, 0xbe, 0x38, 0x3b, 0x6d, 0x80, 0x79, 0x9e],
);
/// `IXGameStreamingImpl` IID (`8aff07f5-a1bf-4db8-80a5-31cca0de51b7`).
pub const IID_XGAMESTREAMING_1: Guid = Guid::new(
    0x8aff_07f5,
    0xa1bf,
    0x4db8,
    [0x80, 0xa5, 0x31, 0xcc, 0xa0, 0xde, 0x51, 0xb7],
);
/// `IXGameStreamingImpl2` IID (`5f5e5169-746c-4001-ad1c-da728d01c9eb`).
pub const IID_XGAMESTREAMING_2: Guid = Guid::new(
    0x5f5e_5169,
    0x746c,
    0x4001,
    [0xad, 0x1c, 0xda, 0x72, 0x8d, 0x01, 0xc9, 0xeb],
);
/// `IXGameStreamingImpl3` IID (`57786622-6605-46d0-b917-0f22bbcd9c52`).
pub const IID_XGAMESTREAMING_3: Guid = Guid::new(
    0x5778_6622,
    0x6605,
    0x46d0,
    [0xb9, 0x17, 0x0f, 0x22, 0xbb, 0xcd, 0x9c, 0x52],
);

/// `XLauncherImpl` class / `IXLauncherImpl` GUID (`1b339674-328d-4283-a200-3171f18d3639`).
pub const CLSID_XLAUNCHER: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);

/// `XAccessibilityImpl` class / `IXAccessibilityImpl` GUID (`3e241977-6237-41e9-8559-102c2d9983f1`).
pub const CLSID_XACCESSIBILITY: Guid = Guid::new(
    0x3e24_1977,
    0x6237,
    0x41e9,
    [0x85, 0x59, 0x10, 0x2c, 0x2d, 0x99, 0x83, 0xf1],
);
/// `IXAccessibilityImpl2` IID (`d722b373-8c4d-4692-9e51-d6ad9b37aa7d`).
pub const IID_XACCESSIBILITY_2: Guid = Guid::new(
    0xd722_b373,
    0x8c4d,
    0x4692,
    [0x9e, 0x51, 0xd6, 0xad, 0x9b, 0x37, 0xaa, 0x7d],
);

// ============================================================================
// XGR-16: XAppCaptureImpl & XAppCaptureMetadataImpl
// ============================================================================

/// Inactive offline video capture settings (`XAppCaptureVideoCaptureSettings`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XAppCaptureVideoCaptureSettings {
    pub width: u32,
    pub height: u32,
    pub max_record_timespan_duration_ms: u64,
    pub encoding: u32,
    pub color_format: u32,
    pub is_capture_by_games_allowed: u8,
    pub _pad: [u8; 7],
}

/// Offline broadcast status (`XAppBroadcastStatus`, 9 `bool` flags — all inactive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XAppBroadcastStatus {
    pub can_start_broadcast: u8,
    pub is_any_app_broadcasting: u8,
    pub is_capture_resource_unavailable: u8,
    pub is_game_stream_in_progress: u8,
    pub is_gpu_constrained: u8,
    pub is_app_inactive: u8,
    pub is_blocked_for_app: u8,
    pub is_disabled_by_user: u8,
    pub is_disabled_by_system: u8,
}

unsafe extern "win64" fn capture_not_supported(_: This) -> HResult {
    HRESULT_NOT_SUPPORTED
}

unsafe extern "win64" fn capture_noop_ok(_: This) -> HResult {
    S_OK
}

unsafe extern "win64" fn capture_get_video_settings(
    _: This,
    out: *mut XAppCaptureVideoCaptureSettings,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        put_out(out, XAppCaptureVideoCaptureSettings::default())
    })
}

unsafe extern "win64" fn broadcast_is_broadcasting(_: This) -> u8 {
    0
}

unsafe extern "win64" fn broadcast_get_status(
    _: This,
    _user: usize,
    out: *mut XAppBroadcastStatus,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() {
            return E_POINTER;
        }
        put_out(out, XAppBroadcastStatus::default())
    })
}

unsafe extern "win64" fn capture_register_event(
    _: This,
    _queue: usize,
    _ctx: *mut c_void,
    cb: *const c_void,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if cb.is_null() || out_token.is_null() || !out_token.is_aligned() {
            return E_INVALIDARG;
        }
        put_out(out_token, next_token())
    })
}

unsafe extern "win64" fn capture_unregister_event(_: This, _token: u64, _wait: u8) -> u8 {
    1
}

unsafe extern "win64" fn capture_metadata_remaining_bytes(_: This, out: *mut u64) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        put_out(out, 0u64)
    })
}

static APPCAPTURE_VTABLE: RuntimeVtable<18> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    capture_not_supported as *const (),      // 3: XAppCaptureTakeDiagnosticScreenshot
    capture_not_supported as *const (),      // 4: XAppCaptureRecordDiagnosticClip
    capture_not_supported as *const (),      // 5: XAppCaptureTakeScreenshot
    capture_not_supported as *const (),      // 6: XAppCaptureOpenScreenshotStream
    capture_not_supported as *const (),      // 7: XAppCaptureReadScreenshotStream
    capture_noop_ok as *const (),            // 8: XAppCaptureCloseScreenshotStream
    capture_noop_ok as *const (),            // 9: XAppCaptureEnableRecord
    capture_noop_ok as *const (),            // 10: XAppCaptureDisableRecord
    capture_get_video_settings as *const (), // 11: XAppCaptureGetVideoCaptureSettings
    capture_not_supported as *const (),      // 12: XAppCaptureRecordTimespan
    capture_not_supported as *const (),      // 13: XAppCaptureReadLocalStream
    capture_noop_ok as *const (),            // 14: XAppCaptureCloseLocalStream
    capture_not_supported as *const (),      // 15: XAppCaptureStartUserRecord
    capture_noop_ok as *const (),            // 16: XAppCaptureStopUserRecord
    capture_noop_ok as *const (),            // 17: XAppCaptureCancelUserRecord
]);

static APPCAPTURE_META_VTABLE: RuntimeVtable<19> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    broadcast_is_broadcasting as *const (),         // 3: XAppBroadcastIsAppBroadcasting
    capture_not_supported as *const (),             // 4: XAppBroadcastShowUI
    broadcast_get_status as *const (),              // 5: XAppBroadcastGetStatus
    capture_register_event as *const (),            // 6: XAppBroadcastRegisterIsAppBroadcastingChanged
    capture_unregister_event as *const (),          // 7: XAppBroadcastUnregisterIsAppBroadcastingChanged
    capture_noop_ok as *const (),                   // 8: XAppCaptureMetadataAddStringEvent
    capture_noop_ok as *const (),                   // 9: XAppCaptureMetadataAddInt32Event
    capture_noop_ok as *const (),                   // 10: XAppCaptureMetadataAddDoubleEvent
    capture_noop_ok as *const (),                   // 11: XAppCaptureMetadataStartStringState
    capture_noop_ok as *const (),                   // 12: XAppCaptureMetadataStartInt32State
    capture_noop_ok as *const (),                   // 13: XAppCaptureMetadataStartDoubleState
    capture_noop_ok as *const (),                   // 14: XAppCaptureMetadataStopState
    capture_noop_ok as *const (),                   // 15: XAppCaptureMetadataStopAllStates
    capture_metadata_remaining_bytes as *const (),  // 16: XAppCaptureMetadataRemainingStorageBytesAvailable
    capture_register_event as *const (),            // 17: XAppCaptureRegisterMetadataPurged
    capture_unregister_event as *const (),          // 18: XAppCaptureUnRegisterMetadataPurged
]);

const APPCAPTURE_IIDS: &[Guid] = &[IID_XAPPCAPTURE_2, IID_XAPPCAPTURE_3, IID_XAPPCAPTURE_4];

pub static APPCAPTURE_OBJECT: RuntimeObject = RuntimeObject::new(
    "app_capture",
    CLSID_XAPPCAPTURE,
    APPCAPTURE_IIDS,
    &APPCAPTURE_VTABLE,
);
pub static APPCAPTURE_METADATA_OBJECT: RuntimeObject = RuntimeObject::new(
    "app_capture_metadata",
    CLSID_XAPPCAPTURE_METADATA,
    &[],
    &APPCAPTURE_META_VTABLE,
);

// ============================================================================
// XGR-17: XGameStreamingImpl & XLauncherImpl
// ============================================================================

unsafe extern "win64" fn streaming_initialize(_: This) -> HResult {
    S_OK
}

unsafe extern "win64" fn streaming_uninitialize(_: This) {}

unsafe extern "win64" fn streaming_is_streaming(_: This) -> u8 {
    0
}

unsafe extern "win64" fn streaming_client_count(_: This) -> u32 {
    0
}

unsafe extern "win64" fn streaming_get_clients(
    _: This,
    _max_clients: u32,
    _clients: *mut u64,
    clients_used: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if clients_used.is_null() || !clients_used.is_aligned() {
            return E_POINTER;
        }
        put_out(clients_used, 0u32)
    })
}

unsafe extern "win64" fn streaming_connection_state(_: This, _client: u64) -> u32 {
    0 // Disconnected
}

unsafe extern "win64" fn streaming_register_connection(
    _: This,
    _queue: usize,
    _ctx: *mut c_void,
    cb: *const c_void,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if cb.is_null() || out_token.is_null() || !out_token.is_aligned() {
            return E_INVALIDARG;
        }
        put_out(out_token, next_token())
    })
}

unsafe extern "win64" fn streaming_unregister(_: This, _token: u64, _wait: u8) -> u8 {
    1
}

unsafe extern "win64" fn streaming_no_client(_: This) -> HResult {
    E_GAMESTREAMING_NOT_INITIALIZED
}

static STREAMING_VTABLE: RuntimeVtable<35> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    streaming_initialize as *const (),          // 3: XGameStreamingInitialize
    streaming_uninitialize as *const (),        // 4: XGameStreamingUninitialize
    streaming_is_streaming as *const (),        // 5: XGameStreamingIsStreaming
    streaming_no_client as *const (),           // 6: XGameStreamingRegisterClientPropertiesChanged
    streaming_unregister as *const (),          // 7: XGameStreamingUnregisterClientPropertiesChanged
    streaming_no_client as *const (),           // 8: XGameStreamingGetStreamPhysicalDimensions
    streaming_client_count as *const (),        // 9: XGameStreamingGetClientCount
    streaming_get_clients as *const (),         // 10: XGameStreamingGetClients
    streaming_connection_state as *const (),    // 11: XGameStreamingGetConnectionState
    streaming_register_connection as *const (), // 12: XGameStreamingRegisterConnectionStateChanged
    streaming_unregister as *const (),          // 13: XGameStreamingUnregisterConnectionStateChanged
    streaming_no_client as *const (),           // 14: XGameStreamingGetStreamAddedLatency
    streaming_no_client as *const (),           // 15: XGameStreamingGetServerLocationNameSize
    streaming_no_client as *const (),           // 16: XGameStreamingGetServerLocationName
    streaming_no_client as *const (),           // 17: XGameStreamingHideTouchControls
    streaming_no_client as *const (),           // 18: XGameStreamingShowTouchControlLayout
    streaming_no_client as *const (),           // 19: XGameStreamingHideTouchControlsOnClient
    streaming_no_client as *const (),           // 20: XGameStreamingShowTouchControlLayoutOnClient
    streaming_no_client as *const (),           // 21: XGameStreamingIsTouchInputEnabled (al == 0)
    streaming_no_client as *const (),           // 22: XGameStreamingGetLastFrameDisplayed
    streaming_no_client as *const (),           // 23: XGameStreamingGetAssociatedFrame
    streaming_no_client as *const (),           // 24: XGameStreamingGetGamepadPhysicality
    streaming_no_client as *const (),           // 25: XGameStreamingUpdateTouchControlsState
    streaming_no_client as *const (),           // 26: XGameStreamingUpdateTouchControlsStateOnClient
    streaming_no_client as *const (),           // 27: XGameStreamingShowTouchControlsWithStateUpdate
    streaming_no_client as *const (),           // 28: XGameStreamingShowTouchControlsWithStateUpdateOnClient
    streaming_no_client as *const (),           // 29: XGameStreamingGetTouchBundleVersionNameSize
    streaming_no_client as *const (),           // 30: XGameStreamingGetTouchBundleVersion
    streaming_no_client as *const (),           // 31: XGameStreamingGetClientIPAddress
    streaming_no_client as *const (),           // 32: XGameStreamingGetSessionId (2)
    streaming_no_client as *const (),           // 33: XGameStreamingGetDisplayDetails (3)
    streaming_no_client as *const (),           // 34: XGameStreamingSetResolution (3)
]);

const STREAMING_IIDS: &[Guid] = &[
    IID_XGAMESTREAMING_1,
    IID_XGAMESTREAMING_2,
    IID_XGAMESTREAMING_3,
];

pub static STREAMING_OBJECT: RuntimeObject = RuntimeObject::new(
    "game_streaming",
    CLSID_XGAMESTREAMING,
    STREAMING_IIDS,
    &STREAMING_VTABLE,
);

static DISPLAY_DEFERRAL_SENTINEL: u8 = 0;

/// Offline `XLaunchUri`: refuses external browser/URI launches with `E_ACCESSDENIED`.
unsafe extern "win64" fn launcher_launch_uri(
    _: This,
    _user: usize,
    uri: *const u8,
) -> HResult {
    hle_ffi_guard(E_ACCESSDENIED, || {
        // SAFETY: Bounded NUL-terminated ASCII read for diagnostics only.
        let requested = unsafe { read_ascii_z(uri, 256) }.unwrap_or_default();
        tracing::info!(
            uri_len = requested.len(),
            "xgameruntime::XLauncherImpl::XLaunchUri blocked offline"
        );
        E_ACCESSDENIED
    })
}

unsafe extern "win64" fn launcher_acquire_deferral(
    _: This,
    out_handle: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_handle.is_null() || !out_handle.is_aligned() {
            return E_POINTER;
        }
        put_out(out_handle, (&raw const DISPLAY_DEFERRAL_SENTINEL).cast_mut().cast())
    })
}

unsafe extern "win64" fn launcher_close_deferral(_: This, _handle: *mut c_void) {}

static LAUNCHER_VTABLE: RuntimeVtable<6> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    launcher_launch_uri as *const (),       // 3: XLaunchUri
    launcher_acquire_deferral as *const (), // 4: XDisplayAcquireTimeoutDeferral
    launcher_close_deferral as *const (),   // 5: XDisplayCloseTimeoutDeferralHandle
]);

pub static LAUNCHER_OBJECT: RuntimeObject =
    RuntimeObject::new("launcher", CLSID_XLAUNCHER, &[], &LAUNCHER_VTABLE);

// ============================================================================
// XGR-18: XAccessibilityImpl / XSpeech (Offline Silent TTS + Disabled Captions)
// ============================================================================

/// `XClosedCaptionProperties` (28 bytes, `enabled == 0` when closed captions are disabled).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XClosedCaptionProperties {
    pub background_color: u32,
    pub font_color: u32,
    pub window_color: u32,
    pub font_edge_attribute: u32,
    pub font_style: u32,
    pub font_scale: f32,
    pub enabled: u8,
    pub _pad: [u8; 3],
}

/// `XSpeechSynthesizerVoiceInformation` (40 bytes on Win64).
#[repr(C)]
pub struct XSpeechSynthesizerVoiceInformation {
    pub description: *const u8,
    pub display_name: *const u8,
    pub gender: u32,
    pub _pad: u32,
    pub voice_id: *const u8,
    pub language: *const u8,
}

// SAFETY: Every pointer inside `SILENT_VOICE` refers to `'static` NUL-terminated byte literals.
unsafe impl Sync for XSpeechSynthesizerVoiceInformation {}

const _: () = {
    assert!(std::mem::size_of::<XClosedCaptionProperties>() == 28);
    assert!(std::mem::size_of::<XSpeechSynthesizerVoiceInformation>() == 40);
};

/// Valid 44-byte RIFF/WAVE header for 16 kHz mono 16-bit PCM with 0 sample bytes (silence).
pub const SILENT_SPEECH_WAVE: [u8; 44] = [
    b'R', b'I', b'F', b'F', 0x24, 0x00, 0x00, 0x00, b'W', b'A', b'V', b'E', b'f', b'm', b't', b' ',
    0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x80, 0x3e, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00,
    0x02, 0x00, 0x10, 0x00, b'd', b'a', b't', b'a', 0x00, 0x00, 0x00, 0x00,
];

static SILENT_VOICE: XSpeechSynthesizerVoiceInformation = XSpeechSynthesizerVoiceInformation {
    description: c"Offline silent voice - English (United States)".as_ptr().cast(),
    display_name: c"Offline silent voice".as_ptr().cast(),
    gender: 0,
    _pad: 0,
    voice_id: c"offline-silent".as_ptr().cast(),
    language: c"en-US".as_ptr().cast(),
};

static SPEECH_SYNTH_HANDLE: u8 = 0;
static SPEECH_STREAM_HANDLE: u8 = 0;
static NEXT_HYPOTHESIS_ID: AtomicU32 = AtomicU32::new(1);

type InstalledVoicesCallback =
    unsafe extern "win64" fn(info: *const XSpeechSynthesizerVoiceInformation, ctx: *mut c_void) -> u8;

fn is_valid_synth(handle: *mut c_void) -> bool {
    ptr::eq(handle.cast_const(), (&raw const SPEECH_SYNTH_HANDLE).cast())
}

fn is_valid_stream(handle: *mut c_void) -> bool {
    ptr::eq(handle.cast_const(), (&raw const SPEECH_STREAM_HANDLE).cast())
}

unsafe extern "win64" fn accessibility_cc_get_props(
    _: This,
    out: *mut XClosedCaptionProperties,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        put_out(out, XClosedCaptionProperties::default())
    })
}

unsafe extern "win64" fn accessibility_cc_set_enabled(_: This, _enabled: u8) -> HResult {
    S_OK
}

unsafe extern "win64" fn accessibility_high_contrast(_: This, out_mode: *mut u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_mode.is_null() || !out_mode.is_aligned() {
            return E_POINTER;
        }
        put_out(out_mode, 0u32) // XHighContrastMode::Off
    })
}

unsafe extern "win64" fn accessibility_stt_noop(_: This) -> HResult {
    S_OK
}

unsafe extern "win64" fn accessibility_stt_begin_hypothesis(
    _: This,
    _speaker: *const u8,
    _content: *const u8,
    _kind: u32,
    out_id: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !out_id.is_null() {
            let mut cur = NEXT_HYPOTHESIS_ID.load(Ordering::Relaxed);
            let id = loop {
                let next = match cur.wrapping_add(1) {
                    0 => 1,
                    n => n,
                };
                match NEXT_HYPOTHESIS_ID.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break cur.max(1),
                    Err(actual) => cur = actual,
                }
            };
            return put_out(out_id, id);
        }
        S_OK
    })
}

unsafe extern "win64" fn speech_enumerate_voices(
    _: This,
    context: *mut c_void,
    callback: Option<InstalledVoicesCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        let _frame = enter_host_frame();
        // SAFETY: Caller supplies a valid `extern "win64"` installed-voices callback.
        let _ = unsafe { cb(&raw const SILENT_VOICE, context) };
        S_OK
    })
}

unsafe extern "win64" fn speech_create(_: This, out: *mut *mut c_void) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        put_out(out, (&raw const SPEECH_SYNTH_HANDLE).cast_mut().cast())
    })
}

unsafe extern "win64" fn speech_close_synth(_: This, handle: *mut c_void) -> HResult {
    if is_valid_synth(handle) { S_OK } else { E_INVALIDARG }
}

unsafe extern "win64" fn speech_set_default_voice(_: This, handle: *mut c_void) -> HResult {
    if is_valid_synth(handle) { S_OK } else { E_INVALIDARG }
}

unsafe extern "win64" fn speech_set_custom_voice(
    _: This,
    handle: *mut c_void,
    voice_id: *const u8,
) -> HResult {
    if is_valid_synth(handle) && !voice_id.is_null() {
        S_OK
    } else {
        E_INVALIDARG
    }
}

unsafe extern "win64" fn speech_create_stream(
    _: This,
    synth: *mut c_void,
    text: *const u8,
    out_stream: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !out_stream.is_null() && out_stream.is_aligned() {
            // SAFETY: Validated non-null and aligned.
            unsafe { out_stream.write(ptr::null_mut()) };
        }
        if !is_valid_synth(synth) || text.is_null() {
            return E_INVALIDARG;
        }
        if out_stream.is_null() || !out_stream.is_aligned() {
            return E_POINTER;
        }
        put_out(out_stream, (&raw const SPEECH_STREAM_HANDLE).cast_mut().cast())
    })
}

unsafe extern "win64" fn speech_close_stream(_: This, stream: *mut c_void) -> HResult {
    if is_valid_stream(stream) { S_OK } else { E_INVALIDARG }
}

unsafe extern "win64" fn speech_stream_size(
    _: This,
    stream: *mut c_void,
    out_size: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !out_size.is_null() && out_size.is_aligned() {
            // SAFETY: Validated non-null and aligned.
            unsafe { out_size.write(0) };
        }
        if !is_valid_stream(stream) {
            return E_INVALIDARG;
        }
        if out_size.is_null() || !out_size.is_aligned() {
            return E_POINTER;
        }
        put_out(out_size, SILENT_SPEECH_WAVE.len())
    })
}

unsafe extern "win64" fn speech_stream_data(
    _: This,
    stream: *mut c_void,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !used.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(used, 0usize) };
        }
        if !is_valid_stream(stream) {
            return E_INVALIDARG;
        }
        if buffer.is_null() || size < SILENT_SPEECH_WAVE.len() {
            return HRESULT_INSUFFICIENT_BUFFER;
        }
        // SAFETY: `buffer` is non-null and caller supplies `size >= SILENT_SPEECH_WAVE.len()` bytes.
        unsafe {
            ptr::copy_nonoverlapping(SILENT_SPEECH_WAVE.as_ptr(), buffer, SILENT_SPEECH_WAVE.len());
        }
        if !used.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(used, SILENT_SPEECH_WAVE.len()) };
        }
        S_OK
    })
}

static ACCESSIBILITY_VTABLE: RuntimeVtable<22> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    accessibility_cc_get_props as *const (),         // 3: XClosedCaptionGetProperties
    accessibility_cc_set_enabled as *const (),       // 4: XClosedCaptionSetEnabled
    accessibility_high_contrast as *const (),        // 5: XHighContrastGetMode
    accessibility_stt_noop as *const (),             // 6: XSpeechToTextSetPositionHint
    accessibility_stt_noop as *const (),             // 7: XSpeechToTextSendString
    speech_enumerate_voices as *const (),            // 8: XSpeechSynthesizerEnumerateInstalledVoices
    speech_create as *const (),                      // 9: XSpeechSynthesizerCreate
    speech_close_synth as *const (),                 // 10: XSpeechSynthesizerCloseHandle
    speech_set_default_voice as *const (),           // 11: XSpeechSynthesizerSetDefaultVoice
    speech_set_custom_voice as *const (),            // 12: XSpeechSynthesizerSetCustomVoice
    speech_create_stream as *const (),               // 13: XSpeechSynthesizerCreateStreamFromText
    speech_close_stream as *const (),                // 14: XSpeechSynthesizerCloseStreamHandle
    speech_stream_size as *const (),                 // 15: XSpeechSynthesizerGetStreamDataSize
    speech_stream_data as *const (),                 // 16: XSpeechSynthesizerGetStreamData
    accessibility_stt_begin_hypothesis as *const (), // 17: XSpeechToTextBeginHypothesisString
    accessibility_stt_noop as *const (),             // 18: XSpeechToTextUpdateHypothesisString
    accessibility_stt_noop as *const (),             // 19: XSpeechToTextFinalizeHypothesisString
    accessibility_stt_noop as *const (),             // 20: XSpeechToTextCancelHypothesisString
    speech_create_stream as *const (),               // 21: XSpeechSynthesizerCreateStreamFromSsml
]);

const ACCESSIBILITY_IIDS: &[Guid] = &[IID_XACCESSIBILITY_2];

pub static ACCESSIBILITY_OBJECT: RuntimeObject = RuntimeObject::new(
    "accessibility",
    CLSID_XACCESSIBILITY,
    ACCESSIBILITY_IIDS,
    &ACCESSIBILITY_VTABLE,
);

/// All P2 `xgameruntime` class/IID bindings served by [`super::QueryApiImpl`].
pub const BINDINGS: &[RuntimeBinding] = &[
    // XGR-16: XAppCaptureImpl + XAppCaptureMetadataImpl
    (CLSID_XAPPCAPTURE, CLSID_XAPPCAPTURE, &APPCAPTURE_OBJECT),
    (CLSID_XAPPCAPTURE, IID_XAPPCAPTURE_2, &APPCAPTURE_OBJECT),
    (CLSID_XAPPCAPTURE, IID_XAPPCAPTURE_3, &APPCAPTURE_OBJECT),
    (CLSID_XAPPCAPTURE, IID_XAPPCAPTURE_4, &APPCAPTURE_OBJECT),
    (
        CLSID_XAPPCAPTURE_METADATA,
        CLSID_XAPPCAPTURE_METADATA,
        &APPCAPTURE_METADATA_OBJECT,
    ),
    // XGR-17: XGameStreamingImpl + XLauncherImpl
    (CLSID_XGAMESTREAMING, CLSID_XGAMESTREAMING, &STREAMING_OBJECT),
    (CLSID_XGAMESTREAMING, IID_XGAMESTREAMING_1, &STREAMING_OBJECT),
    (CLSID_XGAMESTREAMING, IID_XGAMESTREAMING_2, &STREAMING_OBJECT),
    (CLSID_XGAMESTREAMING, IID_XGAMESTREAMING_3, &STREAMING_OBJECT),
    (CLSID_XLAUNCHER, CLSID_XLAUNCHER, &LAUNCHER_OBJECT),
    // XGR-18: XAccessibilityImpl / XSpeech
    (CLSID_XACCESSIBILITY, CLSID_XACCESSIBILITY, &ACCESSIBILITY_OBJECT),
    (CLSID_XACCESSIBILITY, IID_XACCESSIBILITY_2, &ACCESSIBILITY_OBJECT),
];

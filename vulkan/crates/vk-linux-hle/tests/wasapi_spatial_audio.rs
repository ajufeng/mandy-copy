//! Clean-room regression tests for WASAPI Spatial Audio (`ISpatialAudioClient` /
//! `ISpatialAudioClient2` / `IAudioFormatEnumerator` / `ISpatialAudioObjectRenderStream` /
//! `ISpatialAudioObject`), `IPropertyStore`, `IMMEndpoint`, and event-driven periodic pacing.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::mem::{size_of, transmute_copy};
use std::ptr;

use vk_d3d12x::{Guid, HResult, S_OK};
use vk_linux_hle::wasapi_bridge::{
    CLSID_MM_DEVICE_ENUMERATOR, IID_IAUDIO_CLIENT, IID_IAUDIO_FORMAT_ENUMERATOR,
    IID_IAUDIO_RENDER_CLIENT, IID_IMM_DEVICE_ENUMERATOR, IID_IMM_ENDPOINT, IID_IPROPERTY_STORE,
    IID_ISPATIAL_AUDIO_CLIENT, IID_ISPATIAL_AUDIO_CLIENT2, IID_ISPATIAL_AUDIO_OBJECT,
    IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, PKEY_AUDIO_ENDPOINT_FORM_FACTOR,
    PKEY_DEVICE_FRIENDLY_NAME, PropVariant, PropertyKey, SPATIAL_BED_MASK_7_1,
    SPATIAL_OBJECT_FRAMES, SpatialAudioActivationParams,
};
use vk_linux_hle::kernelbase::{CloseHandle, CreateEventW, WaitForSingleObject};
use vk_linux_hle::win32_com_misc::{CoCreateInstance, CoTaskMemFree, PropVariantClear, Win32Guid};
use vk_linux_hle::xaudio2_abi::{WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx};
use vk_linux_hle::{HleHostState, WAIT_OBJECT_0};

const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 0x0000_0002;
const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 0x0000_0004;

fn to_win32_guid(g: Guid) -> Win32Guid {
    Win32Guid {
        data1: g.data1,
        data2: g.data2,
        data3: g.data3,
        data4: g.data4,
    }
}

/// Reads slot `index` from a COM object's vtable pointer.
///
/// # Safety
/// `obj` must point to a valid COM object whose vtable contains at least `index + 1` entries.
unsafe fn vtable_slot<F: Copy>(obj: *mut c_void, index: usize) -> F {
    // SAFETY: Caller guarantees `obj` has a valid COM vtable header with `index` in bounds.
    let vtbl = unsafe { *(obj as *const *const *const ()) };
    // SAFETY: Caller guarantees `index` is within the vtable.
    let slot = unsafe { *vtbl.add(index) };
    // SAFETY: Caller guarantees `F` matches the `extern "win64"` signature of vtable slot `index`.
    unsafe { transmute_copy(&slot) }
}

fn spawn_default_device() -> (*mut c_void, *mut c_void) {
    let clsid = to_win32_guid(CLSID_MM_DEVICE_ENUMERATOR);
    let iid_enum = to_win32_guid(IID_IMM_DEVICE_ENUMERATOR);
    // SAFETY: Standard Win64 COM activation via `CoCreateInstance`.
    unsafe {
        let mut enumerator: *mut c_void = ptr::null_mut();
        assert_eq!(
            CoCreateInstance(&clsid, ptr::null_mut(), 1, &iid_enum, &mut enumerator),
            S_OK
        );
        let get_default: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(enumerator, 4);
        let mut device: *mut c_void = ptr::null_mut();
        assert_eq!(get_default(enumerator, 0, 0, &mut device), S_OK);
        (enumerator, device)
    }
}

#[test]
fn spatial_audio_stream_paces_periodic_events_and_downmixes_pcm_to_sink() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let (enumerator, device) = spawn_default_device();
    // Auto-reset, initially non-signaled event for spatial audio pass notifications.
    // SAFETY: Null security attributes and null name create an unnamed auto-reset Win32 event.
    let h_event = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
    assert_ne!(h_event, 0);

    // SAFETY: Standard Win64 COM `IMMDevice` -> `ISpatialAudioClient` -> `ISpatialAudioObjectRenderStream` chain.
    unsafe {
        let dev_activate: unsafe extern "win64" fn(
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(device, 3);
        let dev_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(device, 2);
        let enum_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(enumerator, 2);

        let mut spatial_client: *mut c_void = ptr::null_mut();
        assert_eq!(
            dev_activate(
                device,
                &IID_ISPATIAL_AUDIO_CLIENT,
                1,
                ptr::null_mut(),
                &mut spatial_client
            ),
            S_OK
        );
        assert!(!spatial_client.is_null());

        let sac_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(spatial_client, 0);
        let sac_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(spatial_client, 2);
        let sac_mask: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(spatial_client, 4);
        let sac_max_dyn: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(spatial_client, 5);
        let sac_fmt_enum: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HResult =
            vtable_slot(spatial_client, 6);
        let sac_max_frames: unsafe extern "win64" fn(
            *mut c_void,
            *const WaveFormatEx,
            *mut u32,
        ) -> HResult = vtable_slot(spatial_client, 7);
        let sac_fmt_ok: unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> HResult =
            vtable_slot(spatial_client, 8);
        let sac_avail: unsafe extern "win64" fn(
            *mut c_void,
            *const Guid,
            *const PropVariant,
        ) -> HResult = vtable_slot(spatial_client, 9);
        let sac_activate: unsafe extern "win64" fn(
            *mut c_void,
            *const PropVariant,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(spatial_client, 10);

        // Verify ISpatialAudioClient2 QI.
        let mut sac2: *mut c_void = ptr::null_mut();
        assert_eq!(sac_qi(spatial_client, &IID_ISPATIAL_AUDIO_CLIENT2, &mut sac2), S_OK);
        assert_eq!(sac_rel(sac2), 1);

        let mut bed_mask = 0u32;
        assert_eq!(sac_mask(spatial_client, &mut bed_mask), S_OK);
        assert_eq!(bed_mask, SPATIAL_BED_MASK_7_1);

        let mut max_dyn = 99u32;
        assert_eq!(sac_max_dyn(spatial_client, &mut max_dyn), S_OK);
        assert_eq!(max_dyn, 0);

        // Enumerate object format via IAudioFormatEnumerator.
        let mut fe: *mut c_void = ptr::null_mut();
        assert_eq!(sac_fmt_enum(spatial_client, &mut fe), S_OK);
        let fe_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(fe, 0);
        let fe_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(fe, 2);
        let fe_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(fe, 3);
        let fe_get: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> HResult =
            vtable_slot(fe, 4);
        let mut fe_self: *mut c_void = ptr::null_mut();
        assert_eq!(fe_qi(fe, &IID_IAUDIO_FORMAT_ENUMERATOR, &mut fe_self), S_OK);
        assert_eq!(fe_rel(fe_self), 1);

        let mut fmt_count = 0u32;
        assert_eq!(fe_count(fe, &mut fmt_count), S_OK);
        assert_eq!(fmt_count, 1);

        let mut fmt_ptr: *mut WaveFormatEx = ptr::null_mut();
        assert_eq!(fe_get(fe, 0, &mut fmt_ptr), S_OK);
        assert!(!fmt_ptr.is_null());
        let wfx = ptr::read_unaligned(fmt_ptr);
        let (tag, ch, rate) = (wfx.w_format_tag, wfx.n_channels, wfx.n_samples_per_sec);
        assert_eq!((tag, ch, rate), (WAVE_FORMAT_IEEE_FLOAT, 1, 48_000));

        assert_eq!(sac_fmt_ok(spatial_client, fmt_ptr), S_OK);
        let mut max_frames = 0u32;
        assert_eq!(sac_max_frames(spatial_client, fmt_ptr, &mut max_frames), S_OK);
        assert_eq!(max_frames, SPATIAL_OBJECT_FRAMES);
        assert_eq!(
            sac_avail(spatial_client, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, ptr::null()),
            S_OK
        );

        // Activate spatial audio object render stream with our auto-reset event handle.
        let mut params = SpatialAudioActivationParams {
            object_format: fmt_ptr,
            static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT,
            min_dynamic_object_count: 0,
            max_dynamic_object_count: 0,
            category: 6,
            event_handle: h_event,
            notify_object: ptr::null_mut(),
        };
        let pv = PropVariant::blob(
            size_of::<SpatialAudioActivationParams>() as u32,
            (&mut params as *mut SpatialAudioActivationParams).cast::<u8>(),
        );
        let mut stream: *mut c_void = ptr::null_mut();
        assert_eq!(
            sac_activate(
                spatial_client,
                &pv,
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream
            ),
            S_OK
        );
        assert!(!stream.is_null());

        let rs_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(stream, 2);
        let rs_start: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(stream, 5);
        let rs_stop: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(stream, 6);
        let rs_reset: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(stream, 7);
        let rs_begin: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> HResult =
            vtable_slot(stream, 8);
        let rs_end: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(stream, 9);
        let rs_act_obj: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> HResult =
            vtable_slot(stream, 10);

        assert_eq!(rs_start(stream), S_OK);
        // Must receive at least 3 distinct periodic auto-reset wakeups within 250 ms.
        for _ in 0..3 {
            assert_eq!(WaitForSingleObject(h_event, 250), WAIT_OBJECT_0);
        }

        // Run one BeginUpdating -> Activate FL/FR -> write samples -> EndUpdating pass.
        let (mut avail_dyn, mut frame_count) = (99u32, 0u32);
        assert_eq!(rs_begin(stream, &mut avail_dyn, &mut frame_count), S_OK);
        assert_eq!(avail_dyn, 0);
        assert_eq!(frame_count, SPATIAL_OBJECT_FRAMES);

        let (mut fl_obj, mut fr_obj): (*mut c_void, *mut c_void) =
            (ptr::null_mut(), ptr::null_mut());
        assert_eq!(rs_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut fl_obj), S_OK);
        assert_eq!(rs_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_RIGHT, &mut fr_obj), S_OK);

        let obj_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(fl_obj, 0);
        let obj_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(fl_obj, 2);
        let obj_buf: unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> HResult =
            vtable_slot(fl_obj, 3);
        let obj_eos: unsafe extern "win64" fn(*mut c_void, u32) -> HResult = vtable_slot(fl_obj, 4);
        let obj_active: unsafe extern "win64" fn(*mut c_void, *mut i32) -> HResult =
            vtable_slot(fl_obj, 5);
        let obj_vol: unsafe extern "win64" fn(*mut c_void, f32) -> HResult = vtable_slot(fl_obj, 8);

        let mut fl_self: *mut c_void = ptr::null_mut();
        assert_eq!(obj_qi(fl_obj, &IID_ISPATIAL_AUDIO_OBJECT, &mut fl_self), S_OK);
        assert_eq!(obj_rel(fl_self), 1);

        let (mut fl_ptr, mut fl_bytes) = (ptr::null_mut(), 0u32);
        assert_eq!(obj_buf(fl_obj, &mut fl_ptr, &mut fl_bytes), S_OK);
        assert_eq!(fl_bytes, SPATIAL_OBJECT_FRAMES * 4);
        let fl_samples = std::slice::from_raw_parts_mut(fl_ptr.cast::<f32>(), frame_count as usize);
        fl_samples.fill(0.5);
        assert_eq!(obj_vol(fl_obj, 0.5), S_OK); // effective L = 0.25

        let (mut fr_ptr, mut fr_bytes) = (ptr::null_mut(), 0u32);
        assert_eq!(obj_buf(fr_obj, &mut fr_ptr, &mut fr_bytes), S_OK);
        let fr_samples = std::slice::from_raw_parts_mut(fr_ptr.cast::<f32>(), frame_count as usize);
        fr_samples.fill(-0.75);
        assert_eq!(obj_eos(fr_obj, frame_count), S_OK);

        assert_eq!(rs_end(stream), S_OK);

        // FR called SetEndOfStream so it must now be inactive while FL remains active.
        let (mut fl_act, mut fr_act) = (0i32, 1i32);
        assert_eq!(obj_active(fl_obj, &mut fl_act), S_OK);
        assert_eq!(obj_active(fr_obj, &mut fr_act), S_OK);
        assert_eq!(fl_act, 1);
        assert_eq!(fr_act, 0);

        // Verify stereo downmix arrived in the host's PipeWire / silent audio ring.
        let mut sink_out = vec![0.0f32; (frame_count as usize) * 2];
        assert_eq!(
            host.audio_sink().lock().drain_ring(&mut sink_out),
            (frame_count as usize) * 2
        );
        assert!((sink_out[0] - 0.25).abs() < 1e-5);
        assert!((sink_out[1] + 0.75).abs() < 1e-5);

        assert_eq!(rs_stop(stream), S_OK);
        assert_eq!(rs_reset(stream), S_OK);

        assert_eq!(obj_rel(fr_obj), 0);
        assert_eq!(obj_rel(fl_obj), 0);
        assert_eq!(rs_rel(stream), 0);
        assert_eq!(fe_rel(fe), 0);
        assert_eq!(sac_rel(spatial_client), 0);
        assert_eq!(dev_rel(device), 0);
        assert_eq!(enum_rel(enumerator), 0);
    }

    assert_ne!(CloseHandle(h_event), 0);
}

#[test]
fn wasapi_device_property_store_endpoint_and_event_client_pacer() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let (enumerator, device) = spawn_default_device();
    // SAFETY: Null security attributes and null name create an unnamed auto-reset Win32 event.
    let h_event = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
    assert_ne!(h_event, 0);

    // SAFETY: Standard Win64 COM `IMMDevice` property store, `IMMEndpoint`, and event-driven `IAudioClient`.
    unsafe {
        let dev_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(device, 0);
        let dev_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(device, 2);
        let dev_activate: unsafe extern "win64" fn(
            *mut c_void,
            *const Guid,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(device, 3);
        let dev_open_props: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(device, 4);
        let enum_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(enumerator, 2);

        // IMMEndpoint::GetDataFlow -> eRender (0).
        let mut endpoint: *mut c_void = ptr::null_mut();
        assert_eq!(dev_qi(device, &IID_IMM_ENDPOINT, &mut endpoint), S_OK);
        let ep_flow: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(endpoint, 3);
        let ep_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(endpoint, 2);
        let mut flow = 99u32;
        assert_eq!(ep_flow(endpoint, &mut flow), S_OK);
        assert_eq!(flow, 0);
        assert_eq!(ep_rel(endpoint), 0);

        // IPropertyStore::GetCount / GetAt / GetValue.
        let mut store: *mut c_void = ptr::null_mut();
        assert_eq!(dev_open_props(device, 0, &mut store), S_OK);
        let ps_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(store, 0);
        let ps_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(store, 2);
        let ps_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(store, 3);
        let ps_at: unsafe extern "win64" fn(*mut c_void, u32, *mut PropertyKey) -> HResult =
            vtable_slot(store, 4);
        let ps_val: unsafe extern "win64" fn(
            *mut c_void,
            *const PropertyKey,
            *mut PropVariant,
        ) -> HResult = vtable_slot(store, 5);

        let mut store_self: *mut c_void = ptr::null_mut();
        assert_eq!(ps_qi(store, &IID_IPROPERTY_STORE, &mut store_self), S_OK);
        assert_eq!(ps_rel(store_self), 1);

        let mut n_props = 0u32;
        assert_eq!(ps_count(store, &mut n_props), S_OK);
        assert!(n_props >= 2);
        let mut key0 = PropertyKey {
            fmtid: Guid::new(0, 0, 0, [0; 8]),
            pid: 99,
        };
        assert_eq!(ps_at(store, 0, &mut key0), S_OK);
        assert_eq!(key0, PKEY_AUDIO_ENDPOINT_FORM_FACTOR);

        let mut pv = PropVariant::empty();
        assert_eq!(ps_val(store, &PKEY_AUDIO_ENDPOINT_FORM_FACTOR, &mut pv), S_OK);
        assert_eq!(pv.vt, 19); // VT_UI4
        assert_eq!(pv.val_lo as u32, 1); // Speakers

        let mut pv_name = PropVariant::empty();
        assert_eq!(ps_val(store, &PKEY_DEVICE_FRIENDLY_NAME, &mut pv_name), S_OK);
        assert_eq!(pv_name.vt, 31); // VT_LPWSTR
        assert_ne!(pv_name.val_lo, 0);
        CoTaskMemFree(pv_name.val_lo as usize as *mut c_void);
        assert_eq!(PropVariantClear((&mut pv_name as *mut PropVariant).cast()), S_OK);
        assert_eq!(ps_rel(store), 0);

        // Event-driven IAudioClient paces periodic event wakeups and tracks padding.
        let mut client: *mut c_void = ptr::null_mut();
        assert_eq!(
            dev_activate(device, &IID_IAUDIO_CLIENT, 1, ptr::null_mut(), &mut client),
            S_OK
        );
        let ac_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(client, 2);
        let ac_init: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const WaveFormatEx,
            *const Guid,
        ) -> HResult = vtable_slot(client, 3);
        let ac_pad: unsafe extern "win64" fn(*mut c_void, *mut u32) -> HResult =
            vtable_slot(client, 6);
        let ac_mix: unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx) -> HResult =
            vtable_slot(client, 8);
        let ac_start: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(client, 10);
        let ac_stop: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(client, 11);
        let ac_set_ev: unsafe extern "win64" fn(*mut c_void, usize) -> HResult =
            vtable_slot(client, 13);
        let ac_svc: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(client, 14);

        let mut mix: *mut WaveFormatEx = ptr::null_mut();
        assert_eq!(ac_mix(client, &mut mix), S_OK);
        assert_eq!(
            ac_init(client, 0, AUDCLNT_STREAMFLAGS_EVENTCALLBACK, 200_000, 100_000, mix, ptr::null()),
            S_OK
        );
        CoTaskMemFree(mix.cast());
        assert_eq!(ac_set_ev(client, h_event), S_OK);

        let mut render: *mut c_void = ptr::null_mut();
        assert_eq!(ac_svc(client, &IID_IAUDIO_RENDER_CLIENT, &mut render), S_OK);
        let rc_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(render, 2);
        let rc_get: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> HResult =
            vtable_slot(render, 3);
        let rc_rel_buf: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            vtable_slot(render, 4);

        // Pre-fill 480 frames before Start; padding must stay 480 until Start.
        let mut p_data: *mut u8 = ptr::null_mut();
        assert_eq!(rc_get(render, 480, &mut p_data), S_OK);
        assert_eq!(rc_rel_buf(render, 480, 0), S_OK);
        let mut pad = 0u32;
        assert_eq!(ac_pad(client, &mut pad), S_OK);
        assert_eq!(pad, 480);

        assert_eq!(ac_start(client), S_OK);
        for _ in 0..3 {
            assert_eq!(WaitForSingleObject(h_event, 250), WAIT_OBJECT_0);
        }
        // After >=20 ms of playback at 48 kHz, the 480-frame (10 ms) pre-fill has drained.
        assert_eq!(ac_pad(client, &mut pad), S_OK);
        assert_eq!(pad, 0);

        assert_eq!(ac_stop(client), S_OK);
        assert_eq!(rc_rel(render), 0);
        assert_eq!(ac_rel(client), 0);

        // Huge `hns_periodicity` must clamp cleanly without u64 overflow in debug or release.
        let mut client_huge: *mut c_void = ptr::null_mut();
        assert_eq!(
            dev_activate(device, &IID_IAUDIO_CLIENT, 1, ptr::null_mut(), &mut client_huge),
            S_OK
        );
        let mut mix2: *mut WaveFormatEx = ptr::null_mut();
        assert_eq!(ac_mix(client_huge, &mut mix2), S_OK);
        assert_eq!(
            ac_init(
                client_huge,
                0,
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                200_000,
                i64::MAX,
                mix2,
                ptr::null()
            ),
            S_OK
        );
        CoTaskMemFree(mix2.cast());
        assert_eq!(ac_rel(client_huge), 0);

        assert_eq!(dev_rel(device), 0);
        assert_eq!(enum_rel(enumerator), 0);
    }

    assert_ne!(CloseHandle(h_event), 0);
}

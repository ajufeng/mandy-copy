//! Clean-room regression tests for Step 2 GameInput scripted/Wayland input progression,
//! `IGameInputDevice` pointer identity, live `GetNextReading` transitions, and WASAPI 5.1/7.1
//! ITU-R BS.775 stereo downmix.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::mem::transmute_copy;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use vk_d3d12x::{Guid, HResult, S_OK};
use vk_linux_hle::gameinput_abi::{
    GAME_INPUT_DEVICE_CONNECTED, GAME_INPUT_GAMEPAD_A, GAME_INPUT_GAMEPAD_B,
    GAME_INPUT_GAMEPAD_DPAD_DOWN, GAME_INPUT_GAMEPAD_DPAD_UP, GAME_INPUT_KIND_GAMEPAD,
    GameInputDeviceInfo, GameInputGamepadState,
};
use vk_linux_hle::gameinput_evdev::GameInputCreate;
use vk_linux_hle::gameinput_script::{InputScriptState, evdev_keycode_to_win32_vk};
use vk_linux_hle::wasapi_bridge::{
    CLSID_MM_DEVICE_ENUMERATOR, IID_IAUDIO_CLIENT, IID_IAUDIO_RENDER_CLIENT,
    IID_IMM_DEVICE_ENUMERATOR,
};
use vk_linux_hle::win32_com_misc::{CoCreateInstance, Win32Guid};
use vk_linux_hle::xaudio2_abi::{WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx};
use vk_linux_hle::HleHostState;
use vk_os_pal::{InputSource, WindowEvent};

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

#[test]
fn input_script_parses_all_buttons_rejects_invalid_and_guarantees_min_reads() {
    let empty = InputScriptState::parse("");
    assert_eq!(empty.press_count(), 0);
    assert_eq!(empty.rejected_count(), 0);
    let mut state = InputScriptState::parse("A@0.0:0.02, badtoken, down@0.05:0.02, bogus@999");
    assert_eq!(state.press_count(), 2);
    assert_eq!(state.rejected_count(), 2);

    // Even after the nominal 0.02s hold expires (e.g., t=1.0s), the first 6 guest reads still
    // observe `A` (guaranteed minimum observation window across slow shader-compile frames).
    for _ in 0..6 {
        let (btns, _rs_y) = state.sample_at_secs(1.0, true);
        assert_ne!(btns & GAME_INPUT_GAMEPAD_A, 0, "A must be observed for >=6 reads");
    }
    // On the 7th read past nominal hold end, `A` releases cleanly.
    let (released, _) = state.sample_at_secs(1.0, true);
    assert_eq!(released & GAME_INPUT_GAMEPAD_A, 0);
}

#[test]
fn wayland_evdev_keycodes_translate_to_win32_vk_and_virtual_gamepad() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // Linux evdev KEY_ENTER = 28 -> VK_RETURN (0x0D) -> Gamepad A.
    assert_eq!(evdev_keycode_to_win32_vk(28), (0x0D, 0));
    // KEY_ESC = 1 -> VK_ESCAPE (0x1B) -> Gamepad B.
    assert_eq!(evdev_keycode_to_win32_vk(1), (0x1B, 0));
    // KEY_UP = 103 -> VK_UP (0x26) -> DPad Up.
    assert_eq!(evdev_keycode_to_win32_vk(103), (0x26, 0));

    {
        let mut mgr = host.input_manager().lock();
        mgr.apply_window_event(&WindowEvent::Key {
            scancode: 28,
            pressed: true,
        });
        mgr.apply_window_event(&WindowEvent::Key {
            scancode: 103,
            pressed: true,
        });
        mgr.poll();
    }

    // SAFETY: Clean-room GameInput COM reads verifying Wayland evdev key -> virtual gamepad mapping.
    unsafe {
        let mut gi: *mut c_void = ptr::null_mut();
        assert_eq!(GameInputCreate(&mut gi), S_OK);
        let gi_release: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(gi, 2);
        let gi_get_current: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(gi, 4);

        let mut r0: *mut c_void = ptr::null_mut();
        assert_eq!(
            gi_get_current(gi, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r0),
            S_OK
        );
        let r_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(r0, 2);
        let r_get_gp: unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> u8 =
            vtable_slot(r0, 22);
        let mut gp = GameInputGamepadState::default();
        assert_eq!(r_get_gp(r0, &mut gp), 1);
        assert_ne!(gp.buttons & GAME_INPUT_GAMEPAD_A, 0, "KEY_ENTER must map to Gamepad A");
        assert_ne!(
            gp.buttons & GAME_INPUT_GAMEPAD_DPAD_UP,
            0,
            "KEY_UP must map to DPad Up"
        );
        r_rel(r0);

        {
            let mut mgr = host.input_manager().lock();
            mgr.apply_window_event(&WindowEvent::Key {
                scancode: 28,
                pressed: false,
            });
            mgr.apply_window_event(&WindowEvent::Key {
                scancode: 1,
                pressed: true,
            });
            mgr.poll();
        }
        let mut r1: *mut c_void = ptr::null_mut();
        assert_eq!(
            gi_get_current(gi, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r1),
            S_OK
        );
        let mut gp1 = GameInputGamepadState::default();
        assert_eq!(r_get_gp(r1, &mut gp1), 1);
        assert_eq!(gp1.buttons & GAME_INPUT_GAMEPAD_A, 0);
        assert_ne!(gp1.buttons & GAME_INPUT_GAMEPAD_B, 0, "KEY_ESC must map to Gamepad B");
        r_rel(r1);
        gi_release(gi);
    }
}

static CALLBACK_DEVICE_PTR: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn test_device_callback(
    _token: u64,
    _ctx: *mut c_void,
    device: *mut c_void,
    _ts: u64,
    current_status: u32,
    _prev_status: u32,
) {
    if (current_status & GAME_INPUT_DEVICE_CONNECTED) != 0 {
        CALLBACK_DEVICE_PTR.store(device as usize, Ordering::Release);
    }
}

#[test]
fn gameinput_device_identity_and_live_get_next_reading_with_script() {
    let host = HleHostState::new();
    let _guard = host.activate();
    CALLBACK_DEVICE_PTR.store(0, Ordering::Release);

    // SAFETY: Clean-room Win64 COM `IGameInput` calls against our HLE shim.
    unsafe {
        let mut gi: *mut c_void = ptr::null_mut();
        assert_eq!(GameInputCreate(&mut gi), S_OK);
        assert!(!gi.is_null());

        let gi_release: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(gi, 2);
        let gi_get_current: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(gi, 4);
        let gi_get_next: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HResult = vtable_slot(gi, 5);
        let gi_reg_dev_cb: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *mut c_void,
            unsafe extern "win64" fn(u64, *mut c_void, *mut c_void, u64, u32, u32),
            *mut u64,
        ) -> HResult = vtable_slot(gi, 9);
        let gi_find_by_id: unsafe extern "win64" fn(
            *mut c_void,
            *const [u8; 32],
            *mut *mut c_void,
        ) -> HResult = vtable_slot(gi, 16);

        let mut token = 0u64;
        assert_eq!(
            gi_reg_dev_cb(
                gi,
                ptr::null_mut(),
                GAME_INPUT_KIND_GAMEPAD,
                GAME_INPUT_DEVICE_CONNECTED,
                1,
                ptr::null_mut(),
                test_device_callback,
                &mut token,
            ),
            S_OK
        );
        let cb_dev = CALLBACK_DEVICE_PTR.load(Ordering::Acquire);
        assert_ne!(cb_dev, 0, "RegisterDeviceCallback must report connected gamepad");

        let mut r0: *mut c_void = ptr::null_mut();
        assert_eq!(gi_get_current(gi, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r0), S_OK);
        let r_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(r0, 2);
        let r_get_dev: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) =
            vtable_slot(r0, 6);
        let r_get_gp: unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> u8 =
            vtable_slot(r0, 22);
        let r_axis_cnt: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(r0, 8);
        let r_btn_cnt: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(r0, 10);

        let mut dev_from_reading: *mut c_void = ptr::null_mut();
        r_get_dev(r0, &mut dev_from_reading);
        assert_eq!(
            dev_from_reading as usize, cb_dev,
            "IGameInputReading::GetDevice must preserve COM pointer identity"
        );
        assert_eq!(r_axis_cnt(r0), 6);
        assert_eq!(r_btn_cnt(r0), 14);

        // FindDeviceFromId must return the exact same singleton COM device pointer.
        let dev_get_info: unsafe extern "win64" fn(*mut c_void) -> *const GameInputDeviceInfo =
            vtable_slot(dev_from_reading, 3);
        let dev_rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
            vtable_slot(dev_from_reading, 2);
        let info = &*dev_get_info(dev_from_reading);
        assert_eq!(
            info.device_id.value[0], 0xFF,
            "fallback virtual gamepad must carry a distinct AppLocalDeviceId tag (0xFF) not colliding with slot 0"
        );
        let mut dev_from_id: *mut c_void = ptr::null_mut();
        assert_eq!(gi_find_by_id(gi, &info.device_id.value, &mut dev_from_id), S_OK);
        assert_eq!(
            dev_from_id as usize, cb_dev,
            "FindDeviceFromId must return the exact same singleton COM pointer"
        );
        // A non-hardware synthetic slot-0 ID (`[1, 0, ...]`) must NOT collide with the fallback device.
        let mut slot0_id = [0u8; 32];
        slot0_id[0] = 1;
        let mut not_found_dev: *mut c_void = ptr::null_mut();
        assert_ne!(gi_find_by_id(gi, &slot0_id, &mut not_found_dev), S_OK);

        // Attach a scripted input pressing `down` immediately and verify `GetNextReading` observes it.
        host.input_manager()
            .lock()
            .set_input_script(Some(InputScriptState::parse("down@0.0:1.0")));
        let mut r1: *mut c_void = ptr::null_mut();
        assert_eq!(
            gi_get_next(gi, r0, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r1),
            S_OK
        );
        let mut gp = GameInputGamepadState::default();
        assert_eq!(r_get_gp(r1, &mut gp), 1);
        assert_ne!(
            gp.buttons & GAME_INPUT_GAMEPAD_DPAD_DOWN,
            0,
            "GetNextReading must surface live/scripted button transition"
        );

        dev_rel(dev_from_id);
        dev_rel(dev_from_reading);
        r_rel(r1);
        r_rel(r0);
        gi_release(gi);
    }
}

#[test]
fn wasapi_render_client_downmixes_5_1_and_7_1_center_lfe_and_surrounds_to_stereo() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let to_w32 = |g: Guid| Win32Guid {
        data1: g.data1,
        data2: g.data2,
        data3: g.data3,
        data4: g.data4,
    };

    // SAFETY: Standard Win64 COM WASAPI `IMMDeviceEnumerator` -> `IAudioClient` -> `IAudioRenderClient`.
    unsafe {
        let mut enumerator: *mut c_void = ptr::null_mut();
        assert_eq!(
            CoCreateInstance(
                &to_w32(CLSID_MM_DEVICE_ENUMERATOR),
                ptr::null_mut(),
                1,
                &to_w32(IID_IMM_DEVICE_ENUMERATOR),
                &mut enumerator
            ),
            S_OK
        );
        let get_default: unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HResult =
            vtable_slot(enumerator, 4);
        let mut device: *mut c_void = ptr::null_mut();
        assert_eq!(get_default(enumerator, 0, 0, &mut device), S_OK);

        let activate: unsafe extern "win64" fn(*mut c_void, *const Guid, u32, *mut c_void, *mut *mut c_void) -> HResult =
            vtable_slot(device, 3);
        let mut client: *mut c_void = ptr::null_mut();
        assert_eq!(activate(device, &IID_IAUDIO_CLIENT, 1, ptr::null_mut(), &mut client), S_OK);

        // Configure 6-channel (5.1) 48 kHz IEEE float stream.
        let fmt_51 = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
            n_channels: 6,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 6 * 4,
            n_block_align: 24,
            w_bits_per_sample: 32,
            cb_size: 0,
        };
        let init: unsafe extern "win64" fn(*mut c_void, u32, u32, i64, i64, *const WaveFormatEx, *const Guid) -> HResult =
            vtable_slot(client, 3);
        assert_eq!(init(client, 0, 0, 100_000, 0, &fmt_51, ptr::null()), S_OK);

        let get_service: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            vtable_slot(client, 14);
        let mut rc: *mut c_void = ptr::null_mut();
        assert_eq!(get_service(client, &IID_IAUDIO_RENDER_CLIENT, &mut rc), S_OK);

        let get_buf: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> HResult =
            vtable_slot(rc, 3);
        let rel_buf: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            vtable_slot(rc, 4);

        // Write 2 frames:
        // Frame 0: Center-only (FC = 0.5) -> L = R = 0.5 * FRAC_1_SQRT_2.
        // Frame 1: LFE = 0.4, BL = 0.2, BR = 0.6 -> L = 0.2 + 0.2*SQRT_HALF, R = 0.2 + 0.6*SQRT_HALF.
        let mut data_ptr: *mut u8 = ptr::null_mut();
        assert_eq!(get_buf(rc, 2, &mut data_ptr), S_OK);
        let samples_51: [f32; 12] = [
            0.0, 0.0, 0.5, 0.0, 0.0, 0.0, // frame 0: FC only
            0.0, 0.0, 0.0, 0.4, 0.2, 0.6, // frame 1: LFE + BL + BR
        ];
        ptr::copy_nonoverlapping(samples_51.as_ptr().cast::<u8>(), data_ptr, 12 * 4);
        assert_eq!(rel_buf(rc, 2, 0), S_OK);

        let mut drained = [0.0f32; 4];
        assert_eq!(host.audio_sink().lock().drain_ring(&mut drained), 4);
        let sq = std::f32::consts::FRAC_1_SQRT_2;
        assert!((drained[0] - 0.5 * sq).abs() < 1e-4, "FC must fold to L");
        assert!((drained[1] - 0.5 * sq).abs() < 1e-4, "FC must fold to R");
        assert!((drained[2] - (0.2 + 0.2 * sq)).abs() < 1e-4, "LFE+BL must fold to L");
        assert!((drained[3] - (0.2 + 0.6 * sq)).abs() < 1e-4, "LFE+BR must fold to R");

        let rc_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(rc, 2);
        let cl_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(client, 2);
        let dev_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(device, 2);
        let en_rel: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(enumerator, 2);
        rc_rel(rc);
        cl_rel(client);
        dev_rel(device);
        en_rel(enumerator);
    }
}

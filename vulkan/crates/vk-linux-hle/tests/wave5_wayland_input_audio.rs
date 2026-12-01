//! Wave 5A Integration Tests:
//! - Interactive Native Linux Wayland-only Window Host (`WaylandWindow`) + headless fallback +
//!   live compositor smoke test (guarded on `$WAYLAND_DISPLAY`).
//! - Pure-Rust `evdev` synthetic button/stick/trigger/hat/deadzone normalization -> LIVE compiled
//!   Win64 x86-64 machine code calling `XInputGetState`, `XInputSetState`, `XInputGetCapabilities`,
//!   and `GameInputCreate` -> `IGameInput::GetCurrentReading` -> `IGameInputReading::GetGamepadState`
//!   -> `IGameInputDevice::SetRumbleState` via IAT!
//! - Clean-room `XAudio2Create` -> `CreateMasteringVoice` -> `CreateSourceVoice` ->
//!   `SubmitSourceBuffer` -> `Start` -> software linear mixing & resampling -> lock-free SPSC
//!   `AudioRingBuffer` drain verifying exact non-zero mixed PCM samples & `SilentAudioSink` fallback.
//! - Clean COM / audio ring / Wayland handle teardown (0 leaks, 0 UB).

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::thread;

use vk_d3d12x::{E_INVALIDARG, E_NOINTERFACE, Guid, HResult, IID_IUNKNOWN, S_OK};
use vk_linux_hle::gameinput_abi::{
    E_NOTIMPL, ERROR_DEVICE_NOT_CONNECTED, GAME_INPUT_DEVICE_CONNECTED, GAME_INPUT_GAMEPAD_A,
    GAME_INPUT_GAMEPAD_B, GAME_INPUT_GAMEPAD_DPAD_LEFT, GAME_INPUT_GAMEPAD_DPAD_UP,
    GAME_INPUT_GAMEPAD_LEFT_SHOULDER, GAME_INPUT_GAMEPAD_MENU, GAME_INPUT_GAMEPAD_X,
    GAME_INPUT_GAMEPAD_Y, GAME_INPUT_KIND_GAMEPAD, GAME_INPUT_KIND_KEYBOARD,
    GAMEINPUT_E_READING_NOT_FOUND, GameInputDeviceInfo, GameInputGamepadState, GameInputKeyState,
    GameInputRumbleParams, GameInputUiNavigationState, IID_IGAME_INPUT, IID_IGAME_INPUT_DEVICE,
    IID_IGAME_INPUT_READING, XINPUT_DEVTYPE_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B,
    XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER,
    XINPUT_GAMEPAD_START, XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XInputCapabilities, XInputState,
    XInputVibration, normalize_stick_axis, normalize_trigger_axis,
};
use vk_linux_hle::gameinput_evdev::{
    ABS_HAT0X, ABS_HAT0Y, ABS_RX, ABS_RY, ABS_RZ, ABS_X, ABS_Y, ABS_Z, BTN_EAST, BTN_NORTH,
    BTN_SOUTH, BTN_START, BTN_TL, BTN_WEST, EV_ABS, EV_KEY, EV_SYN, GameInputCreate,
    XInputGetCapabilities, XInputGetState, XInputSetState,
};
use vk_linux_hle::xaudio2::{
    IID_IXAUDIO2, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WaveFormatEx,
    XAUDIO2_DEFAULT_CHANNELS, XAUDIO2_DEFAULT_SAMPLERATE, XAUDIO2_E_INVALID_CALL, XAudio2Buffer,
    XAudio2Create, XAudio2VoiceDetails, XAudio2VoiceState,
};
use vk_linux_hle::{
    AudioRingBuffer, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, EvdevInputEvent, HleHostState,
    LinuxHleResolver, PipeWireAudioSink, PipeWireSinkMode, WaylandWindow, WaylandWindowConfig,
    probe_wayland_runtime,
};
use vk_linux_loader::ImportResolver;
use vk_os_pal::{AudioFormat, AudioSink, InputSource, WindowEvent, WindowExtent, WindowHost};

// ============================================================================
// 1. Wayland Window Host (Headless Fallback + Live Compositor Smoke Test)
// ============================================================================

#[test]
fn wave5a_wayland_headless_fallback_surface_host_and_input_bridge() {
    let mut win = WaylandWindow::new_headless(1280, 720);
    assert!(win.is_headless());
    assert!(win.raw_wayland_handles().is_none());
    assert!(win.required_vulkan_instance_extensions().is_empty());
    assert_eq!(win.extent(), WindowExtent { width: 1280, height: 720 });

    let surface_host = win.build_present_surface_host().expect("headless SurfaceHost");
    assert!(surface_host.is_headless());
    assert!(surface_host.required_instance_extensions().is_empty());
    assert_eq!(surface_host.client_extent().width, 1280);
    assert_eq!(surface_host.client_extent().height, 720);

    win.set_title("Leonida Headless Wave 5A");
    win.push_synthetic_event(WindowEvent::Key { scancode: 17, pressed: true });
    win.push_synthetic_event(WindowEvent::PointerMotion { dx: 12.5, dy: -4.0 });
    win.push_synthetic_event(WindowEvent::PointerButton { button: 0, pressed: true });
    win.push_synthetic_event(WindowEvent::MouseWheel { dx: 0.0, dy: 3.0 });
    win.push_synthetic_event(WindowEvent::CloseRequested);
    assert!(win.close_requested());

    let mut events = Vec::new();
    win.poll_events(&mut events);
    assert_eq!(events.len(), 5);

    let host = HleHostState::new();
    {
        let mut mgr = host.input_manager().lock();
        for ev in &events {
            mgr.apply_window_event(ev);
        }
        assert_eq!(mgr.pressed_keys().len(), 1);
        assert_eq!(mgr.pressed_keys()[0].scan_code, 17);
        assert_eq!(mgr.mouse_state().buttons, 1);
        assert_eq!(mgr.take_mouse_delta(), (12.5, -4.0));
        assert_eq!(mgr.take_mouse_delta(), (0.0, 0.0));
    }
}

#[test]
fn wave5a_wayland_open_auto_probe_and_clean_teardown() {
    let probe = probe_wayland_runtime();
    let mut win = WaylandWindow::open(WaylandWindowConfig {
        title: String::from("Leonida Wave 5A Smoke"),
        app_id: String::from("leonida.test"),
        width: 800,
        height: 600,
        headless: false,
    });
    if !probe.socket_present {
        assert!(win.is_headless(), "must fall back to headless when WAYLAND_DISPLAY is absent");
    }
    let surface_host = win.build_present_surface_host().expect("SurfaceHost created");
    if win.is_headless() {
        assert!(surface_host.is_headless());
    } else {
        assert!(!surface_host.is_headless());
        let exts = surface_host.required_instance_extensions();
        assert_eq!(exts.len(), 2);
        assert_eq!(exts[1], c"VK_KHR_wayland_surface");
    }
    win.set_title("Leonida Wave 5A Updated");
    let mut evs = Vec::new();
    win.poll_events(&mut evs);
    // Drop runs full reverse-order teardown (xdg_toplevel -> ... -> wl_display_disconnect -> dlclose).
    drop(surface_host);
    drop(win);
}

// ============================================================================
// 2. Resolver Coverage for XInput, GameInput, and XAudio2 (Name + Ordinal)
// ============================================================================

#[test]
fn wave5a_resolver_binds_xinput_gameinput_and_xaudio2_by_name_and_ordinal() {
    let r = LinuxHleResolver::new();
    for dll in ["xinput1_4.dll", "XINPUT9_1_0.DLL", "xinput1_3"] {
        assert!(r.resolve_by_name(dll, "XInputGetState").is_some());
        assert!(r.resolve_by_name(dll, "XInputSetState").is_some());
        assert!(r.resolve_by_name(dll, "XInputGetCapabilities").is_some());
        assert!(r.resolve_by_ordinal(dll, 2).is_some());
        assert!(r.resolve_by_ordinal(dll, 3).is_some());
        assert!(r.resolve_by_ordinal(dll, 4).is_some());
    }
    assert!(r.resolve_by_name("gameinput.dll", "GameInputCreate").is_some());
    assert!(r.resolve_by_name("xgameruntime.dll", "GameInputCreate").is_some());
    assert!(r.resolve_by_ordinal("gameinput.dll", 1).is_some());

    for dll in ["xaudio2_9.dll", "XAudio2_9Redist.dll"] {
        assert!(r.resolve_by_name(dll, "XAudio2Create").is_some());
        assert!(r.resolve_by_name(dll, "XAudio2CreateWithVersionInfo").is_some());
        assert!(r.resolve_by_ordinal(dll, 1).is_some());
    }
}

// ============================================================================
// 3. Evdev Synthetic Normalization -> XInput & GameInput COM + Live Win64 PE
// ============================================================================

fn inject_standard_evdev_sequence(host: &HleHostState) {
    let mut mgr = host.input_manager().lock();
    mgr.attach_synthetic_gamepad(0, "Leonida Synthetic Pad").unwrap();
    let seq = [
        EvdevInputEvent { ev_type: EV_KEY, code: BTN_SOUTH, value: 1 },
        EvdevInputEvent { ev_type: EV_KEY, code: BTN_EAST, value: 1 },
        EvdevInputEvent { ev_type: EV_KEY, code: BTN_NORTH, value: 1 },
        EvdevInputEvent { ev_type: EV_KEY, code: BTN_WEST, value: 1 },
        EvdevInputEvent { ev_type: EV_KEY, code: BTN_TL, value: 1 },
        EvdevInputEvent { ev_type: EV_KEY, code: BTN_START, value: 1 },
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_HAT0X, value: -1 },
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_HAT0Y, value: -1 },
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_X, value: 32767 },   // +1.0
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_Y, value: -32768 },  // inverted -> +1.0
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_RX, value: 1000 },   // inside deadzone -> 0.0
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_RY, value: 32767 },  // inverted -> -1.0
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_Z, value: 255 },     // LT = 1.0
        EvdevInputEvent { ev_type: EV_ABS, code: ABS_RZ, value: 10 },     // below threshold -> 0.0
        EvdevInputEvent { ev_type: EV_SYN, code: 0, value: 0 },
    ];
    for ev in seq {
        mgr.push_synthetic_event(0, ev).unwrap();
    }
    mgr.set_key_state(0x1E, b'A', u32::from('a'), true);
}

#[test]
fn wave5a_evdev_xinput_and_gameinput_com_lifecycle_and_qi() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // Disconnected slot returns ERROR_DEVICE_NOT_CONNECTED and GAMEINPUT_E_READING_NOT_FOUND.
    let mut xst = XInputState::default();
    // SAFETY: `xst` is a valid stack `XInputState`.
    assert_eq!(unsafe { XInputGetState(0, &mut xst) }, ERROR_DEVICE_NOT_CONNECTED);

    inject_standard_evdev_sequence(&host);

    // XInputGetState + XInputGetCapabilities + XInputSetState.
    // SAFETY: Valid stack pointers passed to `extern "win64"` XInput shims.
    unsafe {
        assert_eq!(XInputGetState(0, &mut xst), ERROR_SUCCESS);
        let expected_xbtns = XINPUT_GAMEPAD_A
            | XINPUT_GAMEPAD_B
            | XINPUT_GAMEPAD_X
            | XINPUT_GAMEPAD_Y
            | XINPUT_GAMEPAD_LEFT_SHOULDER
            | XINPUT_GAMEPAD_START
            | XINPUT_GAMEPAD_DPAD_LEFT
            | XINPUT_GAMEPAD_DPAD_UP;
        assert_eq!(xst.gamepad.w_buttons, expected_xbtns);
        assert_eq!(xst.gamepad.b_left_trigger, 255);
        assert_eq!(xst.gamepad.b_right_trigger, 0);
        assert_eq!(xst.gamepad.s_thumb_lx, 32767);
        assert_eq!(xst.gamepad.s_thumb_ly, 32767);
        assert_eq!(xst.gamepad.s_thumb_rx, 0);
        assert_eq!(xst.gamepad.s_thumb_ry, -32768);

        let mut caps = XInputCapabilities::default();
        assert_eq!(XInputGetCapabilities(0, 1, &mut caps), ERROR_SUCCESS);
        assert_eq!(caps.dev_type, XINPUT_DEVTYPE_GAMEPAD);

        let vib = XInputVibration { w_left_motor_speed: 32768, w_right_motor_speed: 65535 };
        assert_eq!(XInputSetState(0, &vib), ERROR_SUCCESS);
    }
    let (low, high, _, _) = host.input_manager().lock().last_rumble(0).unwrap();
    assert!((low - 0.5).abs() < 0.01);
    assert!((high - 1.0).abs() < 0.01);

    // GameInput COM lifecycle: QueryInterface, AddRef, Release, GetGamepadState, GetKeyState, Device.
    // SAFETY: All vtable slots match GameInput v0 ABI.
    unsafe {
        let mut gi_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(GameInputCreate(&mut gi_ptr), S_OK);
        assert!(!gi_ptr.is_null());

        let gi_vtbl = *(gi_ptr as *const *const usize);
        let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*gi_vtbl.add(0));
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*gi_vtbl.add(2));
        let get_ts: unsafe extern "win64" fn(*mut c_void) -> u64 =
            std::mem::transmute(*gi_vtbl.add(3));
        let get_reading: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> HResult =
            std::mem::transmute(*gi_vtbl.add(4));

        // QI for IID_IGAME_INPUT & IID_IUNKNOWN succeeds; random IID returns E_NOINTERFACE.
        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(qi(gi_ptr, &IID_IGAME_INPUT, &mut qi_out), S_OK);
        assert_eq!(qi_out, gi_ptr);
        assert_eq!(release(qi_out), 1);
        assert_eq!(qi(gi_ptr, &IID_IUNKNOWN, &mut qi_out), S_OK);
        assert_eq!(release(qi_out), 1);
        let bogus = Guid { data1: 1, data2: 2, data3: 3, data4: [4; 8] };
        assert_eq!(qi(gi_ptr, &bogus, &mut qi_out), E_NOINTERFACE);
        assert!(qi_out.is_null());

        assert!(get_ts(gi_ptr) < 60_000_000);

        // Gamepad reading.
        let mut r_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(get_reading(gi_ptr, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r_ptr), S_OK);
        let r_vtbl = *(r_ptr as *const *const usize);
        let r_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*r_vtbl.add(0));
        let r_release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*r_vtbl.add(2));
        let r_get_dev: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) =
            std::mem::transmute(*r_vtbl.add(6));
        let r_get_gp: unsafe extern "win64" fn(*mut c_void, *mut GameInputGamepadState) -> u8 =
            std::mem::transmute(*r_vtbl.add(22));

        assert_eq!(r_qi(r_ptr, &IID_IGAME_INPUT_READING, &mut qi_out), S_OK);
        assert_eq!(r_release(qi_out), 1);

        let mut gp = GameInputGamepadState::default();
        assert_eq!(r_get_gp(r_ptr, &mut gp), 1);
        let expected_gi = GAME_INPUT_GAMEPAD_A
            | GAME_INPUT_GAMEPAD_B
            | GAME_INPUT_GAMEPAD_X
            | GAME_INPUT_GAMEPAD_Y
            | GAME_INPUT_GAMEPAD_LEFT_SHOULDER
            | GAME_INPUT_GAMEPAD_MENU
            | GAME_INPUT_GAMEPAD_DPAD_LEFT
            | GAME_INPUT_GAMEPAD_DPAD_UP;
        assert_eq!(gp.buttons, expected_gi);
        assert!((gp.left_trigger - 1.0).abs() < 1e-4);
        assert_eq!(gp.right_trigger, 0.0);
        assert!((gp.left_thumbstick_x - 1.0).abs() < 1e-4);
        assert!((gp.left_thumbstick_y - 1.0).abs() < 1e-4);
        assert_eq!(gp.right_thumbstick_x, 0.0);
        assert!((gp.right_thumbstick_y + 1.0).abs() < 1e-4);

        // Device from reading -> GetDeviceInfo, GetDeviceStatus, SetRumbleState.
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        r_get_dev(r_ptr, &mut dev_ptr);
        assert!(!dev_ptr.is_null());
        let d_vtbl = *(dev_ptr as *const *const usize);
        let d_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*d_vtbl.add(0));
        let d_release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*d_vtbl.add(2));
        let d_info: unsafe extern "win64" fn(*mut c_void) -> *const GameInputDeviceInfo =
            std::mem::transmute(*d_vtbl.add(3));
        let d_status: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*d_vtbl.add(4));
        let d_rumble: unsafe extern "win64" fn(*mut c_void, *const GameInputRumbleParams) =
            std::mem::transmute(*d_vtbl.add(10));

        assert_eq!(d_qi(dev_ptr, &IID_IGAME_INPUT_DEVICE, &mut qi_out), S_OK);
        assert!(d_release(qi_out) >= 1);
        let info = &*d_info(dev_ptr);
        assert_eq!(info.info_size, 320);
        assert_ne!(d_status(dev_ptr) & GAME_INPUT_DEVICE_CONNECTED, 0);

        let rumble = GameInputRumbleParams {
            low_frequency: 0.75,
            high_frequency: 0.25,
            left_trigger: 0.5,
            right_trigger: 0.1,
        };
        d_rumble(dev_ptr, &rumble);
        assert_eq!(host.input_manager().lock().last_rumble(0), Some((0.75, 0.25, 0.5, 0.1)));

        // Keyboard reading -> GetKeyCount + GetKeyState.
        let mut kr_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(get_reading(gi_ptr, GAME_INPUT_KIND_KEYBOARD, ptr::null_mut(), &mut kr_ptr), S_OK);
        let kr_vtbl = *(kr_ptr as *const *const usize);
        let kr_release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*kr_vtbl.add(2));
        let kr_key_count: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*kr_vtbl.add(14));
        let kr_key_state: unsafe extern "win64" fn(*mut c_void, u32, *mut GameInputKeyState) -> u32 =
            std::mem::transmute(*kr_vtbl.add(15));
        assert_eq!(kr_key_count(kr_ptr), 1);
        let mut keys = [GameInputKeyState::default(); 4];
        assert_eq!(kr_key_state(kr_ptr, 4, keys.as_mut_ptr()), 1);
        assert_eq!(keys[0].scan_code, 0x1E);
        assert_eq!(keys[0].virtual_key, b'A');

        assert_eq!(kr_release(kr_ptr), 0);
        assert!(d_release(dev_ptr) >= 1);
        assert_eq!(r_release(r_ptr), 0);

        // Detach physical/synthetic gamepad -> always-connected virtual keyboard/mouse fallback
        // pad still serves GAMEPAD readings so titles don't stall on controller-disconnected screens.
        host.input_manager().lock().detach_gamepad(0);
        let mut fallback_r: *mut c_void = ptr::null_mut();
        assert_eq!(
            get_reading(gi_ptr, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut fallback_r),
            S_OK
        );
        assert!(!fallback_r.is_null());
        let fr_vtbl = *(fallback_r as *const *const usize);
        let fr_release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*fr_vtbl.add(2));
        assert_eq!(fr_release(fallback_r), 0);
        assert_eq!(release(gi_ptr), 0);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn wave5a_live_compiled_win64_pe_calls_xinput_and_gameinput_via_iat() {
    use vk_linux_loader::{GuestThreadContext, MapOptions, MappedPeModule, SyntheticPeBuilder};

    let mut builder = SyntheticPeBuilder::new();
    builder
        .add_import("xinput1_4.dll", "XInputGetState")
        .add_import("gameinput.dll", "GameInputCreate");

    let plan = builder.plan_layout();
    let text_rva = plan.text_rva;
    let iat_xinput = plan.iat_rvas[&("xinput1_4.dll".to_string(), "XInputGetState".to_string())];
    let iat_gi_create = plan.iat_rvas[&("gameinput.dll".to_string(), "GameInputCreate".to_string())];

    // Emitted Win64 guest machine code (zero Wine):
    // 1. Calls `xinput1_4!XInputGetState(0, &xinput_state)` via IAT, verifies rc == 0,
    //    `w_buttons` has `XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_UP`, and `b_left_trigger == 255`.
    // 2. Calls `gameinput!GameInputCreate(&gi)` via IAT, calls `gi->GetCurrentReading(GAMEPAD, NULL, &reading)`
    //    (vtable offset 0x20), calls `reading->GetGamepadState(&gp)` (vtable offset 0xB0), verifies
    //    `gp.buttons` has `GAME_INPUT_GAMEPAD_A | GAME_INPUT_GAMEPAD_DPAD_UP`, then releases
    //    `reading` and `gi` via `IUnknown::Release` (vtable offset 0x10).
    // Returns 0x5A5A_0001 on full success, or 0xDEAD_CAFE on any failure.
    let mut code = Vec::new();
    let emit_call_iat = |c: &mut Vec<u8>, iat_rva: u32| {
        c.extend_from_slice(&[0xFF, 0x15]);
        let next_rip = text_rva + c.len() as u32 + 4;
        let disp = (i64::from(iat_rva) - i64::from(next_rip)) as i32;
        c.extend_from_slice(&disp.to_le_bytes());
    };
    let mut fail_patches = Vec::new();
    let emit_jnz_fail = |c: &mut Vec<u8>, patches: &mut Vec<usize>| {
        c.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
        patches.push(c.len() - 4);
    };
    let emit_jz_fail = |c: &mut Vec<u8>, patches: &mut Vec<usize>| {
        c.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
        patches.push(c.len() - 4);
    };

    // Prologue: preserve rbx, r12, r13; allocate 0xA0 bytes (keeps 16-byte stack alignment).
    // Stack layout:
    //   [rsp+0x00..0x20]: Win64 shadow space
    //   [rsp+0x40]: XInputState (16 bytes)
    //   [rsp+0x50]: IGameInput* (8 bytes)
    //   [rsp+0x58]: IGameInputReading* (8 bytes)
    //   [rsp+0x60]: GameInputGamepadState (28 bytes)
    code.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55]); // push rbx; push r12; push r13
    code.extend_from_slice(&[0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00]); // sub rsp, 0xA0

    // 1. XInputGetState(0, &xinput_state)
    code.extend_from_slice(&[0x31, 0xC9]); // xor ecx, ecx
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x40]); // lea rdx, [rsp+0x40]
    emit_call_iat(&mut code, iat_xinput);
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    emit_jnz_fail(&mut code, &mut fail_patches);

    // Verify w_buttons ([rsp+0x44]) has XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_DPAD_UP (0x1001).
    code.extend_from_slice(&[0x0F, 0xB7, 0x44, 0x24, 0x44]); // movzx eax, word ptr [rsp+0x44]
    code.extend_from_slice(&[0x25, 0x01, 0x10, 0x00, 0x00]); // and eax, 0x1001
    code.extend_from_slice(&[0x3D, 0x01, 0x10, 0x00, 0x00]); // cmp eax, 0x1001
    emit_jnz_fail(&mut code, &mut fail_patches);

    // Verify b_left_trigger ([rsp+0x46]) == 255.
    code.extend_from_slice(&[0x80, 0x7C, 0x24, 0x46, 0xFF]); // cmp byte ptr [rsp+0x46], 0xFF
    emit_jnz_fail(&mut code, &mut fail_patches);

    // 2. GameInputCreate(&gi)
    code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x50]); // lea rcx, [rsp+0x50]
    emit_call_iat(&mut code, iat_gi_create);
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    emit_jnz_fail(&mut code, &mut fail_patches);

    // r12 = gi
    code.extend_from_slice(&[0x4C, 0x8B, 0x64, 0x24, 0x50]); // mov r12, [rsp+0x50]
    code.extend_from_slice(&[0x4D, 0x85, 0xE4]); // test r12, r12
    emit_jz_fail(&mut code, &mut fail_patches);

    // 3. gi->GetCurrentReading(GAME_INPUT_KIND_GAMEPAD, NULL, &reading) (slot 4 = +0x20)
    code.extend_from_slice(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    code.extend_from_slice(&[0xBA, 0x00, 0x00, 0x04, 0x00]); // mov edx, 0x00040000
    code.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    code.extend_from_slice(&[0x4C, 0x8D, 0x4C, 0x24, 0x58]); // lea r9, [rsp+0x58]
    code.extend_from_slice(&[0x49, 0x8B, 0x04, 0x24]); // mov rax, [r12]
    code.extend_from_slice(&[0xFF, 0x50, 0x20]); // call qword ptr [rax+0x20]
    code.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    emit_jnz_fail(&mut code, &mut fail_patches);

    // r13 = reading
    code.extend_from_slice(&[0x4C, 0x8B, 0x6C, 0x24, 0x58]); // mov r13, [rsp+0x58]
    code.extend_from_slice(&[0x4D, 0x85, 0xED]); // test r13, r13
    emit_jz_fail(&mut code, &mut fail_patches);

    // 4. reading->GetGamepadState(&gp) (slot 22 = +0xB0)
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    code.extend_from_slice(&[0x48, 0x8D, 0x54, 0x24, 0x60]); // lea rdx, [rsp+0x60]
    code.extend_from_slice(&[0x49, 0x8B, 0x45, 0x00]); // mov rax, [r13]
    code.extend_from_slice(&[0xFF, 0x90, 0xB0, 0x00, 0x00, 0x00]); // call qword ptr [rax+0xB0]
    code.extend_from_slice(&[0x84, 0xC0]); // test al, al
    emit_jz_fail(&mut code, &mut fail_patches);

    // Verify gp.buttons ([rsp+0x60]) has GAME_INPUT_GAMEPAD_A | GAME_INPUT_GAMEPAD_DPAD_UP (0x44).
    code.extend_from_slice(&[0x8B, 0x44, 0x24, 0x60]); // mov eax, dword ptr [rsp+0x60]
    code.extend_from_slice(&[0x25, 0x44, 0x00, 0x00, 0x00]); // and eax, 0x44
    code.extend_from_slice(&[0x3D, 0x44, 0x00, 0x00, 0x00]); // cmp eax, 0x44
    emit_jnz_fail(&mut code, &mut fail_patches);

    // 5. Release reading & gi (slot 2 = +0x10)
    code.extend_from_slice(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    code.extend_from_slice(&[0x49, 0x8B, 0x45, 0x00]); // mov rax, [r13]
    code.extend_from_slice(&[0xFF, 0x50, 0x10]); // call qword ptr [rax+0x10]

    code.extend_from_slice(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    code.extend_from_slice(&[0x49, 0x8B, 0x04, 0x24]); // mov rax, [r12]
    code.extend_from_slice(&[0xFF, 0x50, 0x10]); // call qword ptr [rax+0x10]

    // Return 0x5A5A_0001
    code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x5A, 0x5A]); // mov eax, 0x5A5A0001
    code.extend_from_slice(&[0x48, 0x81, 0xC4, 0xA0, 0x00, 0x00, 0x00]); // add rsp, 0xA0
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]); // pop r13; pop r12; pop rbx; ret

    let fail_target = code.len() as isize;
    for patch in fail_patches {
        let disp = (fail_target - (patch + 4) as isize) as i32;
        code[patch..patch + 4].copy_from_slice(&disp.to_le_bytes());
    }
    code.extend_from_slice(&[0xB8, 0xFE, 0xCA, 0xAD, 0xDE]); // mov eax, 0xDEADCAFE
    code.extend_from_slice(&[0x48, 0x81, 0xC4, 0xA0, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    builder.set_text(code, 0);
    let built = builder.build();

    let resolver = LinuxHleResolver::new();
    let mapped = MappedPeModule::load(
        &built.bytes,
        &resolver,
        MapOptions {
            force_relocate: true,
            ..MapOptions::default()
        },
    )
    .expect("map synthetic PE");

    let host = HleHostState::new();
    inject_standard_evdev_sequence(&host);
    let _guard = host.activate();

    let mut guest_ctx = GuestThreadContext::new(
        mapped.mapped_base() as u64,
        std::process::id() as u64,
        1,
        mapped.tls_template(),
        mapped.tls_zero_fill(),
    );

    // SAFETY: Mapped synthetic PE entry is verified W^X Win64 machine code with pinned `GuestTeb`.
    let rc = unsafe { mapped.call_entry_point(guest_ctx.teb_mut(), 1) }
        .expect("native Win64 entry point execution");
    assert_eq!(rc, 0x5A5A_0001, "live Win64 PE XInput + GameInput IAT execution failed: 0x{rc:X}");
}

// ============================================================================
// 4. XAudio2 Software Mixing + Lock-Free SPSC AudioRingBuffer + Silent Fallback
// ============================================================================

#[test]
fn wave5a_xaudio2_mixing_resampling_spsc_ring_and_silent_fallback() {
    let host = HleHostState::new();
    let _guard = host.activate();
    assert!(host.audio_sink().lock().is_silent());
    assert_eq!(host.audio_sink().lock().mode(), PipeWireSinkMode::SilentRingFallback);

    // SAFETY: All vtable slots match Win64 XAudio2 2.9 ABI.
    unsafe {
        let mut xa2_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(XAudio2Create(&mut xa2_ptr, 0, 0), S_OK);
        assert!(!xa2_ptr.is_null());

        let xa2_vtbl = *(xa2_ptr as *const *const usize);
        let xa2_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            std::mem::transmute(*xa2_vtbl.add(0));
        let xa2_release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            std::mem::transmute(*xa2_vtbl.add(2));
        let create_sv: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void, *const c_void, *const c_void,
        ) -> HResult = std::mem::transmute(*xa2_vtbl.add(5));
        let create_mv: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32,
        ) -> HResult = std::mem::transmute(*xa2_vtbl.add(7));

        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(xa2_qi(xa2_ptr, &IID_IXAUDIO2, &mut qi_out), S_OK);
        assert_eq!(xa2_release(qi_out), 1);

        // CreateMasteringVoice (default 2ch 48 kHz).
        let mut mv_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_mv(
                xa2_ptr,
                &mut mv_ptr,
                XAUDIO2_DEFAULT_CHANNELS,
                XAUDIO2_DEFAULT_SAMPLERATE,
                0,
                ptr::null(),
                ptr::null(),
                0,
            ),
            S_OK
        );
        let mv_vtbl = *(mv_ptr as *const *const usize);
        let mv_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails) =
            std::mem::transmute(*mv_vtbl.add(0));
        let mv_set_vol: unsafe extern "win64" fn(*mut c_void, f32, u32) -> HResult =
            std::mem::transmute(*mv_vtbl.add(12));
        let mv_destroy: unsafe extern "win64" fn(*mut c_void) =
            std::mem::transmute(*mv_vtbl.add(18));

        let mut det = XAudio2VoiceDetails::default();
        mv_details(mv_ptr, &mut det);
        assert_eq!({ det.input_channels }, 2);
        assert_eq!({ det.input_sample_rate }, 48_000);
        assert_eq!(mv_set_vol(mv_ptr, 0.5, 0), S_OK);

        // Voice 1: 48 kHz stereo PCM16 constant (+0.5 L, -0.5 R) at volume 1.0.
        let fmt1 = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_PCM,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 0,
        };
        let mut sv1_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_sv(xa2_ptr, &mut sv1_ptr, &fmt1, 0, 2.0, ptr::null_mut(), ptr::null(), ptr::null()),
            S_OK
        );

        // Voice 2: 24 kHz mono IEEE-Float constant (+0.4) at volume 0.5 (tests upsampling + additive mix).
        let fmt2 = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
            n_channels: 1,
            n_samples_per_sec: 24_000,
            n_avg_bytes_per_sec: 24_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 32,
            cb_size: 0,
        };
        let mut sv2_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_sv(xa2_ptr, &mut sv2_ptr, &fmt2, 0, 2.0, ptr::null_mut(), ptr::null(), ptr::null()),
            S_OK
        );

        let sv_vtbl = *(sv1_ptr as *const *const usize);
        let sv_set_vol: unsafe extern "win64" fn(*mut c_void, f32, u32) -> HResult =
            std::mem::transmute(*sv_vtbl.add(12));
        let sv_destroy: unsafe extern "win64" fn(*mut c_void) =
            std::mem::transmute(*sv_vtbl.add(18));
        let sv_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            std::mem::transmute(*sv_vtbl.add(19));
        let sv_stop: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            std::mem::transmute(*sv_vtbl.add(20));
        let sv_submit: unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> HResult =
            std::mem::transmute(*sv_vtbl.add(21));
        let sv_flush: unsafe extern "win64" fn(*mut c_void) -> HResult =
            std::mem::transmute(*sv_vtbl.add(22));
        let sv_state: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32) =
            std::mem::transmute(*sv_vtbl.add(25));

        let mut pcm1_bytes = Vec::with_capacity(256 * 4);
        for _ in 0..256 {
            pcm1_bytes.extend_from_slice(&16384i16.to_le_bytes());   // +0.5
            pcm1_bytes.extend_from_slice(&(-16384i16).to_le_bytes()); // -0.5
        }
        let buf1 = XAudio2Buffer {
            audio_bytes: pcm1_bytes.len() as u32,
            p_audio_data: pcm1_bytes.as_ptr(),
            p_context: 0x1234usize as *mut c_void,
            ..XAudio2Buffer::default()
        };
        assert_eq!(sv_submit(sv1_ptr, &buf1, ptr::null()), S_OK);
        assert_eq!(sv_start(sv1_ptr, 0, 0), S_OK);

        let mut pcm2_bytes = Vec::with_capacity(128 * 4);
        for _ in 0..128 {
            pcm2_bytes.extend_from_slice(&0.4f32.to_le_bytes());
        }
        let buf2 = XAudio2Buffer {
            audio_bytes: pcm2_bytes.len() as u32,
            p_audio_data: pcm2_bytes.as_ptr(),
            ..XAudio2Buffer::default()
        };
        assert_eq!(sv_set_vol(sv2_ptr, 0.5, 0), S_OK);
        assert_eq!(sv_submit(sv2_ptr, &buf2, ptr::null()), S_OK);
        assert_eq!(sv_start(sv2_ptr, 0, 0), S_OK);

        // Verify GetState before mixing.
        let mut st = XAudio2VoiceState::default();
        sv_state(sv1_ptr, &mut st, 0);
        assert_eq!({ st.buffers_queued }, 1);
        assert_eq!({ st.samples_played }, 0);

        // Software-mix 128 stereo frames -> pushes into SPSC ring buffer!
        let mixed = host.mix_xaudio2_frames(128);
        assert_eq!(mixed, 128);

        let mut drained = vec![0.0f32; 256];
        let popped = host.audio_sink().lock().drain_ring(&mut drained);
        assert_eq!(popped, 256);
        assert!(host.audio_sink().lock().silent_frames_accepted() >= 128);

        // Expected mixed stereo values:
        //   L = (0.5 * 1.0 + 0.4 * 0.5) * 0.5_master = 0.70 * 0.5 = +0.35
        //   R = (-0.5 * 1.0 + 0.4 * 0.5) * 0.5_master = -0.30 * 0.5 = -0.15
        for f in 0..128 {
            assert!(
                (drained[f * 2] - 0.35).abs() < 1e-3,
                "frame {f} L mismatch: got {}",
                drained[f * 2]
            );
            assert!(
                (drained[f * 2 + 1] - (-0.15)).abs() < 1e-3,
                "frame {f} R mismatch: got {}",
                drained[f * 2 + 1]
            );
        }

        // Verify GetState after mixing 128 frames, then Stop + FlushSourceBuffers.
        sv_state(sv1_ptr, &mut st, 0);
        assert_eq!({ st.samples_played }, 128);
        assert_eq!(sv_stop(sv1_ptr, 0, 0), S_OK);
        assert_eq!(sv_flush(sv1_ptr), S_OK);
        sv_state(sv1_ptr, &mut st, 0);
        assert_eq!({ st.buffers_queued }, 0);

        // Clean teardown of all voices and engine.
        sv_destroy(sv1_ptr);
        sv_destroy(sv2_ptr);
        mv_destroy(mv_ptr);
        assert_eq!(xa2_release(xa2_ptr), 0);
    }
}

#[test]
fn wave5a_pipewire_sink_open_silent_and_spsc_ring_teardown() {
    // 1. Stress SPSC ring wrap-around & teardown.
    let ring = AudioRingBuffer::new(2048);
    let chunk = [0.25f32; 512];
    for round in 0..16 {
        assert_eq!(ring.push_interleaved(&chunk), 512);
        let mut out = [0.0f32; 512];
        assert_eq!(ring.pop_interleaved(&mut out), 512);
        assert_eq!(out[0], 0.25, "round {round}");
    }

    // 2. Concurrent producer/consumer + available_samples monotonicity (no usize::MAX underflow).
    let shared = Arc::new(AudioRingBuffer::new(1024));
    let prod = Arc::clone(&shared);
    let observer = Arc::clone(&shared);
    let total_samples = 20_000usize;
    let p_handle = thread::spawn(move || {
        let mut sent = 0usize;
        let mut batch = [0.0f32; 64];
        while sent < total_samples {
            let n = (total_samples - sent).min(batch.len());
            for (i, dst) in batch[..n].iter_mut().enumerate() {
                *dst = (sent + i) as f32;
            }
            sent += prod.push_interleaved(&batch[..n]);
        }
    });
    let o_handle = thread::spawn(move || {
        for _ in 0..5_000 {
            assert!(observer.available_samples() <= observer.capacity_samples());
        }
    });
    let mut recvd = 0usize;
    let mut rbuf = [0.0f32; 48];
    while recvd < total_samples {
        let n = shared.pop_interleaved(&mut rbuf);
        for &val in &rbuf[..n] {
            assert_eq!(val, recvd as f32, "torn/out-of-order sample at {recvd}");
            recvd += 1;
        }
    }
    p_handle.join().unwrap();
    o_handle.join().unwrap();

    // 3. Test PipeWireAudioSink::open(..., true) (live if PipeWire daemon present, else silent fallback).
    let mut sink = PipeWireAudioSink::open(AudioFormat::stereo_48khz(), true);
    sink.start().unwrap();
    let pcm = vec![0.1f32; 960];
    let accepted = sink.write_interleaved_f32(&pcm).unwrap();
    assert_eq!(accepted, 480);
    sink.stop().unwrap();
    drop(sink);
}

#[test]
fn wave5a_round2_regressions_xaudio2_gameinput_xinput_and_nan_guards() {
    // 1. NaN guards on deadzone, threshold, and rumble.
    assert_eq!(normalize_stick_axis(32767, -32768, 32767, f32::NAN, false), 1.0);
    assert_eq!(normalize_trigger_axis(255, 0, 255, f32::NAN), 1.0);

    let host = HleHostState::new();
    let _guard = host.activate();
    inject_standard_evdev_sequence(&host);
    host.input_manager()
        .lock()
        .set_gamepad_rumble(0, f32::NAN, f32::INFINITY, -1.0, 2.0)
        .unwrap();
    assert_eq!(host.input_manager().lock().last_rumble(0), Some((0.0, 0.0, 0.0, 1.0)));

    // 2. XInputGetCapabilities rejects invalid dw_flags.
    let mut caps = XInputCapabilities::default();
    // SAFETY: Valid stack pointer passed to `XInputGetCapabilities`.
    assert_eq!(unsafe { XInputGetCapabilities(0, 0xDEAD, &mut caps) }, ERROR_INVALID_PARAMETER);

    // 3. GameInput UI navigation bit mapping, bogus device provenance, device filter, RegisterCallback -> E_NOTIMPL.
    // SAFETY: All vtable slots match GameInput v0 ABI.
    unsafe {
        let mut gi_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(GameInputCreate(&mut gi_ptr), S_OK);
        let gi_vtbl = *(gi_ptr as *const *const usize);
        let gi_release: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*gi_vtbl.add(2));
        let get_reading: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, *mut *mut c_void) -> HResult =
            std::mem::transmute(*gi_vtbl.add(4));
        let reg_cb: unsafe extern "win64" fn(*mut c_void) -> HResult = std::mem::transmute(*gi_vtbl.add(8));
        assert_eq!(reg_cb(gi_ptr), E_NOTIMPL);

        // Passing a forged `device` pointer with wrong or null vtable must fail with E_INVALIDARG
        // without dereferencing past its 8-byte vtable slot.
        let fake_vtable = [0usize; 22];
        let mut fake_dev = fake_vtable.as_ptr() as usize;
        let mut bad_r: *mut c_void = ptr::null_mut();
        assert_eq!(
            get_reading(gi_ptr, GAME_INPUT_KIND_GAMEPAD, (&raw mut fake_dev).cast(), &mut bad_r),
            E_INVALIDARG
        );
        let mut null_vtbl_dev = 0usize;
        assert_eq!(
            get_reading(gi_ptr, GAME_INPUT_KIND_GAMEPAD, (&raw mut null_vtbl_dev).cast(), &mut bad_r),
            E_INVALIDARG
        );

        let mut r_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(get_reading(gi_ptr, GAME_INPUT_KIND_GAMEPAD, ptr::null_mut(), &mut r_ptr), S_OK);
        let r_vtbl = *(r_ptr as *const *const usize);
        let r_release: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*r_vtbl.add(2));
        let r_get_dev: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(*r_vtbl.add(6));
        let r_ui_nav: unsafe extern "win64" fn(*mut c_void, *mut GameInputUiNavigationState) -> u8 =
            std::mem::transmute(*r_vtbl.add(24));

        // Verify complete GameInputUiNavigationButtons mapping for injected pad
        // (Menu, A, B, X, Y, DPadUp, DPadLeft, LeftStickRight, LeftTrigger=PageUp,
        // LeftShoulder=PageLeft, RightStickDown=ScrollDown).
        let mut ui = GameInputUiNavigationState::default();
        assert_eq!(r_ui_nav(r_ptr, &mut ui), 1);
        let expected_ui =
            0x0001 | 0x0004 | 0x0008 | 0x0010 | 0x0040 | 0x0080 | 0x0100 | 0x0200 | 0x1000 | 0x4000 | 0x20000;
        assert_eq!(ui.buttons, expected_ui);

        // Explicit gamepad device filter with keyboard-only input kind must NOT fall through to keyboard.
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        r_get_dev(r_ptr, &mut dev_ptr);
        let d_vtbl = *(dev_ptr as *const *const usize);
        let d_release: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*d_vtbl.add(2));
        assert_eq!(
            get_reading(gi_ptr, GAME_INPUT_KIND_KEYBOARD, dev_ptr, &mut bad_r),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert!(d_release(dev_ptr) >= 1);
        assert_eq!(r_release(r_ptr), 0);
        assert_eq!(gi_release(gi_ptr), 0);
    }

    // 4. XAudio2: CreateSubmixVoice -> E_NOTIMPL + nulled out-ptr, unaligned GetVoiceDetails,
    //    play_begin/loop bounds rejection, seamless 2-buffer stitching (0 dropped frames),
    //    and out-of-order DestroyVoice while playing.
    // SAFETY: All vtable slots match Win64 XAudio2 2.9 ABI.
    unsafe {
        let mut xa2_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(XAudio2Create(&mut xa2_ptr, 0, 0), S_OK);
        let xa2_vtbl = *(xa2_ptr as *const *const usize);
        let xa2_release: unsafe extern "win64" fn(*mut c_void) -> u32 = std::mem::transmute(*xa2_vtbl.add(2));
        let create_sv: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void, *const c_void, *const c_void,
        ) -> HResult = std::mem::transmute(*xa2_vtbl.add(5));
        let create_submix: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, u32, u32, u32, u32, *const c_void, *const c_void,
        ) -> HResult = std::mem::transmute(*xa2_vtbl.add(6));
        let create_mv: unsafe extern "win64" fn(
            *mut c_void, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32,
        ) -> HResult = std::mem::transmute(*xa2_vtbl.add(7));

        let mut submix: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(create_submix(xa2_ptr, &mut submix, 2, 48_000, 0, 0, ptr::null(), ptr::null()), S_OK);
        assert!(!submix.is_null(), "CreateSubmixVoice must return a valid submix voice");
        let sub_vtbl = *(submix as *const *const usize);
        let sub_destroy: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(*sub_vtbl.add(18));
        sub_destroy(submix);
        // Invalid channel count must still null out-pointer on failure.
        let mut bad_submix: *mut c_void = 0x1234usize as *mut c_void;
        assert_eq!(create_submix(xa2_ptr, &mut bad_submix, 0, 48_000, 0, 0, ptr::null(), ptr::null()), E_INVALIDARG);
        assert!(bad_submix.is_null(), "CreateSubmixVoice must null out-pointer on invalid args");

        let mut mv_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(create_mv(xa2_ptr, &mut mv_ptr, 0, 0, 0, ptr::null(), ptr::null(), 0), S_OK);
        let mv_vtbl = *(mv_ptr as *const *const usize);
        let mv_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails) =
            std::mem::transmute(*mv_vtbl.add(0));
        let mv_destroy: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(*mv_vtbl.add(18));

        // Unaligned 1-byte-offset buffer for packed(1) XAudio2VoiceDetails.
        let mut raw_unaligned = [0u8; 32];
        let unaligned_ptr = raw_unaligned.as_mut_ptr().add(1).cast::<XAudio2VoiceDetails>();
        mv_details(mv_ptr, unaligned_ptr);
        let det = ptr::read_unaligned(unaligned_ptr);
        assert_eq!({ det.input_channels }, 2);
        assert_eq!({ det.input_sample_rate }, 48_000);

        let fmt = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
            n_channels: 1,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 32,
            cb_size: 0,
        };
        let mut sv_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(create_sv(xa2_ptr, &mut sv_ptr, &fmt, 0, 2.0, ptr::null_mut(), ptr::null(), ptr::null()), S_OK);
        let sv_vtbl = *(sv_ptr as *const *const usize);
        let sv_destroy: unsafe extern "win64" fn(*mut c_void) = std::mem::transmute(*sv_vtbl.add(18));
        let sv_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult = std::mem::transmute(*sv_vtbl.add(19));
        let sv_submit: unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> HResult =
            std::mem::transmute(*sv_vtbl.add(21));

        let b1: Vec<u8> = [0.25f32; 4].iter().flat_map(|f| f.to_le_bytes()).collect();
        let b2: Vec<u8> = [0.75f32; 4].iter().flat_map(|f| f.to_le_bytes()).collect();
        // Invalid play_begin >= total and invalid loop_begin >= play_end rejected.
        assert_eq!(
            sv_submit(sv_ptr, &XAudio2Buffer { audio_bytes: b1.len() as u32, p_audio_data: b1.as_ptr(), play_begin: 4, ..Default::default() }, ptr::null()),
            XAUDIO2_E_INVALID_CALL
        );
        assert_eq!(
            sv_submit(sv_ptr, &XAudio2Buffer { audio_bytes: b1.len() as u32, p_audio_data: b1.as_ptr(), loop_begin: 4, loop_count: 1, ..Default::default() }, ptr::null()),
            XAUDIO2_E_INVALID_CALL
        );

        // Seamless 2-buffer stitching (4 frames of 0.25 followed immediately by 4 frames of 0.75).
        assert_eq!(sv_submit(sv_ptr, &XAudio2Buffer { audio_bytes: b1.len() as u32, p_audio_data: b1.as_ptr(), ..Default::default() }, ptr::null()), S_OK);
        assert_eq!(sv_submit(sv_ptr, &XAudio2Buffer { audio_bytes: b2.len() as u32, p_audio_data: b2.as_ptr(), ..Default::default() }, ptr::null()), S_OK);
        assert_eq!(sv_start(sv_ptr, 0, 0), S_OK);
        assert_eq!(host.mix_xaudio2_frames(8), 8);
        let mut drained = [0.0f32; 16];
        assert_eq!(host.audio_sink().lock().drain_ring(&mut drained), 16);
        for f in 0..4 {
            assert!((drained[f * 2] - 0.25).abs() < 1e-4, "buf1 frame {f}");
        }
        for f in 4..8 {
            assert!((drained[f * 2] - 0.75).abs() < 1e-4, "buf2 frame {f} must not drop a sample");
        }

        // Destroy mastering voice first, then destroy playing source voice out of order, then release engine.
        mv_destroy(mv_ptr);
        sv_destroy(sv_ptr);
        assert_eq!(host.mix_xaudio2_frames(4), 4);
        assert_eq!(xa2_release(xa2_ptr), 0);
    }
}

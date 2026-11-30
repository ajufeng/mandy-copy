//! Clean-room Win64 ABI structures, GUIDs, constants, and deadzone normalization helpers for
//! `XInput` (`xinput1_4.dll`, `xinput9_1_0.dll`) and `GameInput` v0 (`gameinput.dll`), with
//! compile-time `size_of` / `offset_of!` layout verification.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use vk_d3d12x::{Guid, HResult};
use vk_os_pal::{GamepadButtons, GamepadState};

// ============================================================================
// XInput Constants & ABI Structures
// ============================================================================

/// Maximum XInput controller slots (`0..4`).
pub const XUSER_MAX_COUNT: u32 = 4;

/// Win32 error code returned by `XInput*` when a controller slot is not connected.
pub const ERROR_DEVICE_NOT_CONNECTED: u32 = 1167;

/// XInput device type (`XINPUT_DEVTYPE_GAMEPAD`).
pub const XINPUT_DEVTYPE_GAMEPAD: u8 = 0x01;
/// XInput device subtype (`XINPUT_DEVSUBTYPE_GAMEPAD`).
pub const XINPUT_DEVSUBTYPE_GAMEPAD: u8 = 0x01;
/// XInput capability flag filter (`XINPUT_FLAG_GAMEPAD`).
pub const XINPUT_FLAG_GAMEPAD: u32 = 0x0000_0001;

/// XInput digital button bitmask constants (`XINPUT_GAMEPAD_*`).
pub const XINPUT_GAMEPAD_DPAD_UP: u16 = 0x0001;
pub const XINPUT_GAMEPAD_DPAD_DOWN: u16 = 0x0002;
pub const XINPUT_GAMEPAD_DPAD_LEFT: u16 = 0x0004;
pub const XINPUT_GAMEPAD_DPAD_RIGHT: u16 = 0x0008;
pub const XINPUT_GAMEPAD_START: u16 = 0x0010;
pub const XINPUT_GAMEPAD_BACK: u16 = 0x0020;
pub const XINPUT_GAMEPAD_LEFT_THUMB: u16 = 0x0040;
pub const XINPUT_GAMEPAD_RIGHT_THUMB: u16 = 0x0080;
pub const XINPUT_GAMEPAD_LEFT_SHOULDER: u16 = 0x0100;
pub const XINPUT_GAMEPAD_RIGHT_SHOULDER: u16 = 0x0200;
pub const XINPUT_GAMEPAD_A: u16 = 0x1000;
pub const XINPUT_GAMEPAD_B: u16 = 0x2000;
pub const XINPUT_GAMEPAD_X: u16 = 0x4000;
pub const XINPUT_GAMEPAD_Y: u16 = 0x8000;

/// Standard XInput thumbstick and trigger deadzones.
pub const XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE: f32 = 7849.0 / 32767.0;
pub const XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE: f32 = 8689.0 / 32767.0;
pub const XINPUT_GAMEPAD_TRIGGER_THRESHOLD: f32 = 30.0 / 255.0;

/// Win64 `XINPUT_GAMEPAD` (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XInputGamepad {
    pub w_buttons: u16,
    pub b_left_trigger: u8,
    pub b_right_trigger: u8,
    pub s_thumb_lx: i16,
    pub s_thumb_ly: i16,
    pub s_thumb_rx: i16,
    pub s_thumb_ry: i16,
}

/// Win64 `XINPUT_STATE` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XInputState {
    pub dw_packet_number: u32,
    pub gamepad: XInputGamepad,
}

/// Win64 `XINPUT_VIBRATION` (4 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XInputVibration {
    pub w_left_motor_speed: u16,
    pub w_right_motor_speed: u16,
}

/// Win64 `XINPUT_CAPABILITIES` (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XInputCapabilities {
    pub dev_type: u8,
    pub sub_type: u8,
    pub flags: u16,
    pub gamepad: XInputGamepad,
    pub vibration: XInputVibration,
}

// ============================================================================
// GameInput v0 Constants, GUIDs & ABI Structures
// ============================================================================

/// `IGameInput` v0 COM interface GUID (`{11BE2A7E-4254-445A-9C09-FFC40F006918}`).
pub const IID_IGAME_INPUT: Guid = Guid {
    data1: 0x11BE_2A7E,
    data2: 0x4254,
    data3: 0x445A,
    data4: [0x9C, 0x09, 0xFF, 0xC4, 0x0F, 0x00, 0x69, 0x18],
};

/// `IGameInputReading` v0 COM interface GUID (`{2156947A-E1FA-4DE0-A30B-D812931DBD8D}`).
pub const IID_IGAME_INPUT_READING: Guid = Guid {
    data1: 0x2156_947A,
    data2: 0xE1FA,
    data3: 0x4DE0,
    data4: [0xA3, 0x0B, 0xD8, 0x12, 0x93, 0x1D, 0xBD, 0x8D],
};

/// `IGameInputDevice` v0 COM interface GUID (`{31DD86FB-4C1B-408A-868F-439B3CD47125}`).
pub const IID_IGAME_INPUT_DEVICE: Guid = Guid {
    data1: 0x31DD_86FB,
    data2: 0x4C1B,
    data3: 0x408A,
    data4: [0x86, 0x8F, 0x43, 0x9B, 0x3C, 0xD4, 0x71, 0x25],
};

/// `GameInputKind` bitmask flags.
pub const GAME_INPUT_KIND_UNKNOWN: u32 = 0x0000_0000;
pub const GAME_INPUT_KIND_CONTROLLER_AXIS: u32 = 0x0000_0002;
pub const GAME_INPUT_KIND_CONTROLLER_BUTTON: u32 = 0x0000_0004;
pub const GAME_INPUT_KIND_CONTROLLER: u32 = 0x0000_000E;
pub const GAME_INPUT_KIND_KEYBOARD: u32 = 0x0000_0010;
pub const GAME_INPUT_KIND_MOUSE: u32 = 0x0000_0020;
pub const GAME_INPUT_KIND_GAMEPAD: u32 = 0x0004_0000;
pub const GAME_INPUT_KIND_UI_NAVIGATION: u32 = 0x0100_0000;

/// `GameInputGamepadButtons` bitmask constants (identical to [`vk_os_pal::GamepadButtons`]).
pub const GAME_INPUT_GAMEPAD_NONE: u32 = 0x0000_0000;
pub const GAME_INPUT_GAMEPAD_MENU: u32 = GamepadButtons::MENU;
pub const GAME_INPUT_GAMEPAD_VIEW: u32 = GamepadButtons::VIEW;
pub const GAME_INPUT_GAMEPAD_A: u32 = GamepadButtons::A;
pub const GAME_INPUT_GAMEPAD_B: u32 = GamepadButtons::B;
pub const GAME_INPUT_GAMEPAD_X: u32 = GamepadButtons::X;
pub const GAME_INPUT_GAMEPAD_Y: u32 = GamepadButtons::Y;
pub const GAME_INPUT_GAMEPAD_DPAD_UP: u32 = GamepadButtons::DPAD_UP;
pub const GAME_INPUT_GAMEPAD_DPAD_DOWN: u32 = GamepadButtons::DPAD_DOWN;
pub const GAME_INPUT_GAMEPAD_DPAD_LEFT: u32 = GamepadButtons::DPAD_LEFT;
pub const GAME_INPUT_GAMEPAD_DPAD_RIGHT: u32 = GamepadButtons::DPAD_RIGHT;
pub const GAME_INPUT_GAMEPAD_LEFT_SHOULDER: u32 = GamepadButtons::LEFT_SHOULDER;
pub const GAME_INPUT_GAMEPAD_RIGHT_SHOULDER: u32 = GamepadButtons::RIGHT_SHOULDER;
pub const GAME_INPUT_GAMEPAD_LEFT_THUMBSTICK: u32 = GamepadButtons::LEFT_THUMBSTICK;
pub const GAME_INPUT_GAMEPAD_RIGHT_THUMBSTICK: u32 = GamepadButtons::RIGHT_THUMBSTICK;

/// `GameInputDeviceStatus` flags.
pub const GAME_INPUT_DEVICE_NO_STATUS: u32 = 0x0000_0000;
pub const GAME_INPUT_DEVICE_CONNECTED: u32 = 0x0000_0001;
pub const GAME_INPUT_DEVICE_INPUT_ENABLED: u32 = 0x0000_0002;
pub const GAME_INPUT_DEVICE_OUTPUT_ENABLED: u32 = 0x0000_0004;

/// `GameInputDeviceFamily` enum values.
pub const GAME_INPUT_FAMILY_VIRTUAL: i32 = -1;
pub const GAME_INPUT_FAMILY_XBOX_ONE: i32 = 1;
pub const GAME_INPUT_FAMILY_HID: i32 = 3;

/// `GameInputRumbleMotors` bitmask flags.
pub const GAME_INPUT_RUMBLE_LOW_FREQUENCY: u32 = 0x0000_0001;
pub const GAME_INPUT_RUMBLE_HIGH_FREQUENCY: u32 = 0x0000_0002;
pub const GAME_INPUT_RUMBLE_LEFT_TRIGGER: u32 = 0x0000_0004;
pub const GAME_INPUT_RUMBLE_RIGHT_TRIGGER: u32 = 0x0000_0008;

/// `GameInputBatteryStatus` values.
pub const GAME_INPUT_BATTERY_UNKNOWN: i32 = -1;
pub const GAME_INPUT_BATTERY_NOT_PRESENT: i32 = 0;

/// `GameInput` facility error HRESULTs (`FACILITY = 0x38A`).
pub const GAMEINPUT_E_DEVICE_DISCONNECTED: HResult = 0x838A_0001u32 as i32;
pub const GAMEINPUT_E_DEVICE_NOT_FOUND: HResult = 0x838A_0002u32 as i32;
pub const GAMEINPUT_E_READING_NOT_FOUND: HResult = 0x838A_0003u32 as i32;
pub const GAMEINPUT_E_REFERENCE_READING_TOO_OLD: HResult = 0x838A_0004u32 as i32;
pub const GAMEINPUT_E_TIMESTAMP_OUT_OF_RANGE: HResult = 0x838A_0005u32 as i32;
/// Standard COM `E_NOTIMPL`.
pub const E_NOTIMPL: HResult = 0x8000_4001u32 as i32;

/// `APP_LOCAL_DEVICE_ID` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AppLocalDeviceId {
    pub value: [u8; 32],
}

/// `GameInputGamepadState` (28 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GameInputGamepadState {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_thumbstick_x: f32,
    pub left_thumbstick_y: f32,
    pub right_thumbstick_x: f32,
    pub right_thumbstick_y: f32,
}

/// `GameInputKeyState` (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameInputKeyState {
    pub scan_code: u32,
    pub code_point: u32,
    pub virtual_key: u8,
    pub is_dead_key: u8,
    pub _pad: [u8; 2],
}

/// `GameInputUiNavigationState` (4 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameInputUiNavigationState {
    pub buttons: u32,
}

/// `GameInputMouseState` (40 bytes, Win64 v0 ABI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameInputMouseState {
    pub buttons: u32,
    pub _pad0: u32,
    pub position_x: i64,
    pub position_y: i64,
    pub wheel_x: i64,
    pub wheel_y: i64,
}

/// `GameInputRumbleParams` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GameInputRumbleParams {
    pub low_frequency: f32,
    pub high_frequency: f32,
    pub left_trigger: f32,
    pub right_trigger: f32,
}

/// `GameInputBatteryState` (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GameInputBatteryState {
    pub charge_rate: f32,
    pub max_charge_rate: f32,
    pub remaining_capacity: f32,
    pub full_charge_capacity: f32,
    pub status: i32,
}

/// `GameInputUsage` (4 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameInputUsage {
    pub page: u16,
    pub id: u16,
}

/// `GameInputVersion` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameInputVersion {
    pub major: u16,
    pub minor: u16,
    pub build: u16,
    pub revision: u16,
}

/// `GameInputString` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GameInputString {
    pub size_in_bytes: u32,
    pub code_point_count: u32,
    pub data: *const u8,
}

impl Default for GameInputString {
    fn default() -> Self {
        Self {
            size_in_bytes: 0,
            code_point_count: 0,
            data: std::ptr::null(),
        }
    }
}

/// `GameInputDeviceInfo` (exact 320-byte v0 ABI layout).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GameInputDeviceInfo {
    pub info_size: u32,
    pub vendor_id: u16,
    pub product_id: u16,
    pub revision_number: u16,
    pub interface_number: u8,
    pub collection_number: u8,
    pub usage: GameInputUsage,
    pub hardware_version: GameInputVersion,
    pub firmware_version: GameInputVersion,
    pub device_id: AppLocalDeviceId,
    pub device_root_id: AppLocalDeviceId,
    pub device_family: i32,
    pub capabilities: u32,
    pub supported_input: u32,
    pub supported_rumble_motors: u32,
    pub input_report_count: u32,
    pub output_report_count: u32,
    pub feature_report_count: u32,
    pub controller_axis_count: u32,
    pub controller_button_count: u32,
    pub controller_switch_count: u32,
    pub touch_point_count: u32,
    pub touch_sensor_count: u32,
    pub force_feedback_motor_count: u32,
    pub haptic_feedback_motor_count: u32,
    pub device_string_count: u32,
    pub device_descriptor_size: u32,
    pub input_report_info: *const c_void,
    pub output_report_info: *const c_void,
    pub feature_report_info: *const c_void,
    pub controller_axis_info: *const c_void,
    pub controller_button_info: *const c_void,
    pub controller_switch_info: *const c_void,
    pub keyboard_info: *const c_void,
    pub mouse_info: *const c_void,
    pub touch_sensor_info: *const c_void,
    pub motion_info: *const c_void,
    pub arcade_stick_info: *const c_void,
    pub flight_stick_info: *const c_void,
    pub gamepad_info: *const c_void,
    pub racing_wheel_info: *const c_void,
    pub ui_navigation_info: *const c_void,
    pub force_feedback_motor_info: *const c_void,
    pub haptic_feedback_motor_info: *const c_void,
    pub display_name: *const GameInputString,
    pub device_strings: *const GameInputString,
    pub device_descriptor_data: *const c_void,
}

impl Default for GameInputDeviceInfo {
    fn default() -> Self {
        Self {
            info_size: size_of::<Self>() as u32,
            vendor_id: 0,
            product_id: 0,
            revision_number: 0,
            interface_number: 0,
            collection_number: 0,
            usage: GameInputUsage::default(),
            hardware_version: GameInputVersion::default(),
            firmware_version: GameInputVersion::default(),
            device_id: AppLocalDeviceId::default(),
            device_root_id: AppLocalDeviceId::default(),
            device_family: GAME_INPUT_FAMILY_VIRTUAL,
            capabilities: 0,
            supported_input: GAME_INPUT_KIND_GAMEPAD,
            supported_rumble_motors: GAME_INPUT_RUMBLE_LOW_FREQUENCY | GAME_INPUT_RUMBLE_HIGH_FREQUENCY,
            input_report_count: 0,
            output_report_count: 0,
            feature_report_count: 0,
            controller_axis_count: 6,
            controller_button_count: 14,
            controller_switch_count: 0,
            touch_point_count: 0,
            touch_sensor_count: 0,
            force_feedback_motor_count: 0,
            haptic_feedback_motor_count: 0,
            device_string_count: 0,
            device_descriptor_size: 0,
            input_report_info: std::ptr::null(),
            output_report_info: std::ptr::null(),
            feature_report_info: std::ptr::null(),
            controller_axis_info: std::ptr::null(),
            controller_button_info: std::ptr::null(),
            controller_switch_info: std::ptr::null(),
            keyboard_info: std::ptr::null(),
            mouse_info: std::ptr::null(),
            touch_sensor_info: std::ptr::null(),
            motion_info: std::ptr::null(),
            arcade_stick_info: std::ptr::null(),
            flight_stick_info: std::ptr::null(),
            gamepad_info: std::ptr::null(),
            racing_wheel_info: std::ptr::null(),
            ui_navigation_info: std::ptr::null(),
            force_feedback_motor_info: std::ptr::null(),
            haptic_feedback_motor_info: std::ptr::null(),
            display_name: std::ptr::null(),
            device_strings: std::ptr::null(),
            device_descriptor_data: std::ptr::null(),
        }
    }
}

// ============================================================================
// Pure-Rust Deadzone Normalization & ABI Conversion Helpers
// ============================================================================

/// Normalizes a raw integer axis in `[min, max]` into `[-1.0, 1.0]` with symmetric deadzone
/// rescaling (`|v| <= deadzone` maps to `0.0`; outside deadzone rescales smoothly to `±1.0`).
#[inline]
pub fn normalize_stick_axis(raw: i32, min: i32, max: i32, deadzone: f32, invert: bool) -> f32 {
    if max <= min {
        return 0.0;
    }
    let span = f64::from(max) - f64::from(min);
    let mid = (f64::from(min) + f64::from(max)) * 0.5;
    let mut norm = ((f64::from(raw) - mid) / (span * 0.5)).clamp(-1.0, 1.0) as f32;
    if invert {
        norm = -norm;
    }
    let dz = if deadzone.is_finite() { deadzone.clamp(0.0, 0.95) } else { 0.0 };
    let mag = norm.abs();
    if mag <= dz {
        return 0.0;
    }
    let scaled = ((mag - dz) / (1.0 - dz)).clamp(0.0, 1.0);
    scaled.copysign(norm)
}

/// Normalizes a raw trigger axis in `[min, max]` into `[0.0, 1.0]` with threshold deadzone.
#[inline]
pub fn normalize_trigger_axis(raw: i32, min: i32, max: i32, threshold: f32) -> f32 {
    if max <= min {
        return 0.0;
    }
    let span = f64::from(max) - f64::from(min);
    let norm = ((f64::from(raw) - f64::from(min)) / span).clamp(0.0, 1.0) as f32;
    let th = if threshold.is_finite() { threshold.clamp(0.0, 0.95) } else { 0.0 };
    if norm <= th {
        return 0.0;
    }
    ((norm - th) / (1.0 - th)).clamp(0.0, 1.0)
}

/// Converts a normalized [`GamepadState`] into Win64 [`XInputGamepad`].
pub fn gamepad_state_to_xinput(state: &GamepadState) -> XInputGamepad {
    let b = state.buttons.0;
    let mut w_buttons = 0u16;
    if (b & GamepadButtons::DPAD_UP) != 0 { w_buttons |= XINPUT_GAMEPAD_DPAD_UP; }
    if (b & GamepadButtons::DPAD_DOWN) != 0 { w_buttons |= XINPUT_GAMEPAD_DPAD_DOWN; }
    if (b & GamepadButtons::DPAD_LEFT) != 0 { w_buttons |= XINPUT_GAMEPAD_DPAD_LEFT; }
    if (b & GamepadButtons::DPAD_RIGHT) != 0 { w_buttons |= XINPUT_GAMEPAD_DPAD_RIGHT; }
    if (b & GamepadButtons::MENU) != 0 { w_buttons |= XINPUT_GAMEPAD_START; }
    if (b & GamepadButtons::VIEW) != 0 { w_buttons |= XINPUT_GAMEPAD_BACK; }
    if (b & GamepadButtons::LEFT_THUMBSTICK) != 0 { w_buttons |= XINPUT_GAMEPAD_LEFT_THUMB; }
    if (b & GamepadButtons::RIGHT_THUMBSTICK) != 0 { w_buttons |= XINPUT_GAMEPAD_RIGHT_THUMB; }
    if (b & GamepadButtons::LEFT_SHOULDER) != 0 { w_buttons |= XINPUT_GAMEPAD_LEFT_SHOULDER; }
    if (b & GamepadButtons::RIGHT_SHOULDER) != 0 { w_buttons |= XINPUT_GAMEPAD_RIGHT_SHOULDER; }
    if (b & GamepadButtons::A) != 0 { w_buttons |= XINPUT_GAMEPAD_A; }
    if (b & GamepadButtons::B) != 0 { w_buttons |= XINPUT_GAMEPAD_B; }
    if (b & GamepadButtons::X) != 0 { w_buttons |= XINPUT_GAMEPAD_X; }
    if (b & GamepadButtons::Y) != 0 { w_buttons |= XINPUT_GAMEPAD_Y; }

    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let to_i16 = |v: f32| {
        let clamped = v.clamp(-1.0, 1.0);
        if clamped < 0.0 {
            (clamped * 32768.0).round().clamp(-32768.0, 0.0) as i16
        } else {
            (clamped * 32767.0).round().clamp(0.0, 32767.0) as i16
        }
    };

    XInputGamepad {
        w_buttons,
        b_left_trigger: to_u8(state.left_trigger),
        b_right_trigger: to_u8(state.right_trigger),
        s_thumb_lx: to_i16(state.left_thumbstick_x),
        s_thumb_ly: to_i16(state.left_thumbstick_y),
        s_thumb_rx: to_i16(state.right_thumbstick_x),
        s_thumb_ry: to_i16(state.right_thumbstick_y),
    }
}

/// Converts a normalized [`GamepadState`] into Win64 [`GameInputGamepadState`].
#[inline]
pub const fn gamepad_state_to_gameinput(state: &GamepadState) -> GameInputGamepadState {
    GameInputGamepadState {
        buttons: state.buttons.0,
        left_trigger: state.left_trigger,
        right_trigger: state.right_trigger,
        left_thumbstick_x: state.left_thumbstick_x,
        left_thumbstick_y: state.left_thumbstick_y,
        right_thumbstick_x: state.right_thumbstick_x,
        right_thumbstick_y: state.right_thumbstick_y,
    }
}

// Compile-time Win64 XInput & GameInput v0 ABI layout verification.
const _: () = {
    assert!(size_of::<XInputGamepad>() == 12);
    assert!(size_of::<XInputState>() == 16);
    assert!(offset_of!(XInputState, gamepad) == 4);
    assert!(size_of::<XInputVibration>() == 4);
    assert!(size_of::<XInputCapabilities>() == 20);
    assert!(offset_of!(XInputCapabilities, gamepad) == 4);
    assert!(offset_of!(XInputCapabilities, vibration) == 16);

    assert!(size_of::<AppLocalDeviceId>() == 32);
    assert!(size_of::<GameInputGamepadState>() == 28);
    assert!(size_of::<GameInputKeyState>() == 12);
    assert!(size_of::<GameInputUiNavigationState>() == 4);
    assert!(size_of::<GameInputRumbleParams>() == 16);
    assert!(size_of::<GameInputBatteryState>() == 20);
    assert!(size_of::<GameInputUsage>() == 4);
    assert!(size_of::<GameInputVersion>() == 8);
    assert!(size_of::<GameInputString>() == 16);
    assert!(size_of::<GameInputDeviceInfo>() == 320);
    assert!(offset_of!(GameInputDeviceInfo, device_id) == 32);
    assert!(offset_of!(GameInputDeviceInfo, device_family) == 96);
    assert!(offset_of!(GameInputDeviceInfo, input_report_count) == 112);
    assert!(offset_of!(GameInputDeviceInfo, input_report_info) == 160);
    assert!(offset_of!(GameInputDeviceInfo, gamepad_info) == 256);
    assert!(offset_of!(GameInputDeviceInfo, display_name) == 296);
};

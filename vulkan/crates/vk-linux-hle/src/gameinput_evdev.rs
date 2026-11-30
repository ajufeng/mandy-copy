//! Native Linux `/dev/input/event*` `evdev` gamepad reader, deterministic synthetic event queue,
//! and clean-room 100% `extern "win64"` `XInput` (`xinput1_4.dll`, `xinput9_1_0.dll`) +
//! `GameInput` v0 (`gameinput.dll`) re-exports.

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::time::Instant;

use vk_os_pal::{GamepadButtons, GamepadState, InputSource, MouseState, PalError, WindowEvent};

use crate::abi::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, checked_ref, checked_write, hle_ffi_guard};
use crate::gameinput_abi::{
    ERROR_DEVICE_NOT_CONNECTED, GameInputKeyState, GameInputMouseState, XINPUT_DEVTYPE_GAMEPAD,
    XINPUT_DEVSUBTYPE_GAMEPAD, XINPUT_FLAG_GAMEPAD, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE,
    XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE, XINPUT_GAMEPAD_TRIGGER_THRESHOLD, XUSER_MAX_COUNT,
    XInputCapabilities, XInputGamepad, XInputState, XInputVibration, gamepad_state_to_xinput,
    normalize_stick_axis, normalize_trigger_axis,
};
pub use crate::gameinput_com::{
    GAME_INPUT_DEVICE_VTABLE, GAME_INPUT_READING_VTABLE, GAME_INPUT_VTABLE, GameInputCreate,
    GameInputDeviceInner, GameInputDeviceObject, GameInputDeviceVtable, GameInputInner,
    GameInputObject, GameInputReadingInner, GameInputReadingObject, GameInputReadingVtable,
    GameInputVtable,
};
use crate::host_state::with_active_host;

// Linux `evdev` event types and key/axis codes (standard kernel input ABI).
pub const EV_SYN: u16 = 0;
pub const EV_KEY: u16 = 1;
pub const EV_ABS: u16 = 3;
pub const EV_FF: u16 = 21;
pub const FF_RUMBLE: u16 = 80;

pub const BTN_SOUTH: u16 = 304;
pub const BTN_EAST: u16 = 305;
pub const BTN_NORTH: u16 = 307;
pub const BTN_WEST: u16 = 308;
pub const BTN_TL: u16 = 310;
pub const BTN_TR: u16 = 311;
pub const BTN_SELECT: u16 = 314;
pub const BTN_START: u16 = 315;
pub const BTN_THUMBL: u16 = 317;
pub const BTN_THUMBR: u16 = 318;
pub const BTN_DPAD_UP: u16 = 544;
pub const BTN_DPAD_DOWN: u16 = 545;
pub const BTN_DPAD_LEFT: u16 = 546;
pub const BTN_DPAD_RIGHT: u16 = 547;

pub const ABS_X: u16 = 0;
pub const ABS_Y: u16 = 1;
pub const ABS_Z: u16 = 2;
pub const ABS_RX: u16 = 3;
pub const ABS_RY: u16 = 4;
pub const ABS_RZ: u16 = 5;
pub const ABS_HAT0X: u16 = 16;
pub const ABS_HAT0Y: u16 = 17;

/// Maximum simultaneous gamepad slots managed by [`EvdevGamepadManager`].
pub const MAX_GAMEPADS: usize = XUSER_MAX_COUNT as usize;

/// Platform-neutral `evdev` input event accepted by both real `/dev/input/event*` devices and
/// the deterministic synthetic test queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvdevInputEvent {
    pub ev_type: u16,
    pub code: u16,
    pub value: i32,
}

#[derive(Clone, Copy, Debug)]
struct AxisCalibration {
    min: i32,
    max: i32,
}

impl AxisCalibration {
    const STICK_DEFAULT: Self = Self { min: -32768, max: 32767 };
    const TRIGGER_DEFAULT: Self = Self { min: 0, max: 255 };
}

#[derive(Debug)]
struct GamepadSlot {
    connected: bool,
    is_hardware: bool,
    name: String,
    #[cfg(target_os = "linux")]
    device_path: Option<String>,
    #[cfg(target_os = "linux")]
    fd: Option<i32>,
    #[cfg(target_os = "linux")]
    ff_supported: bool,
    #[cfg(target_os = "linux")]
    ff_effect_id: i16,
    cal_lx: AxisCalibration,
    cal_ly: AxisCalibration,
    cal_rx: AxisCalibration,
    cal_ry: AxisCalibration,
    cal_lt: AxisCalibration,
    cal_rt: AxisCalibration,
    synthetic_queue: VecDeque<EvdevInputEvent>,
    state: GamepadState,
    packet_number: u32,
    last_rumble: (f32, f32, f32, f32),
}

impl Default for GamepadSlot {
    fn default() -> Self {
        Self {
            connected: false,
            is_hardware: false,
            name: String::new(),
            #[cfg(target_os = "linux")]
            device_path: None,
            #[cfg(target_os = "linux")]
            fd: None,
            #[cfg(target_os = "linux")]
            ff_supported: false,
            #[cfg(target_os = "linux")]
            ff_effect_id: -1,
            cal_lx: AxisCalibration::STICK_DEFAULT,
            cal_ly: AxisCalibration::STICK_DEFAULT,
            cal_rx: AxisCalibration::STICK_DEFAULT,
            cal_ry: AxisCalibration::STICK_DEFAULT,
            cal_lt: AxisCalibration::TRIGGER_DEFAULT,
            cal_rt: AxisCalibration::TRIGGER_DEFAULT,
            synthetic_queue: VecDeque::new(),
            state: GamepadState::default(),
            packet_number: 0,
            last_rumble: (0.0, 0.0, 0.0, 0.0),
        }
    }
}

impl GamepadSlot {
    fn close_fd(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(fd) = self.fd.take() {
            if self.ff_effect_id >= 0 {
                // SAFETY: `fd` is a valid evdev fd and `EVIOCRMFF` takes the effect ID by value.
                unsafe {
                    let _ = libc::ioctl(fd, linux_evdev::EVIOCRMFF as _, i32::from(self.ff_effect_id));
                }
                self.ff_effect_id = -1;
            }
            // SAFETY: `fd` was opened exclusively by this slot and is closed once.
            unsafe { libc::close(fd); }
        }
    }

    fn apply_event(&mut self, ev: EvdevInputEvent, ts_us: u64) {
        let mut changed = false;
        match ev.ev_type {
            EV_KEY => {
                let bit = match ev.code {
                    BTN_SOUTH => Some(GamepadButtons::A),
                    BTN_EAST => Some(GamepadButtons::B),
                    BTN_NORTH => Some(GamepadButtons::X),
                    BTN_WEST => Some(GamepadButtons::Y),
                    BTN_TL => Some(GamepadButtons::LEFT_SHOULDER),
                    BTN_TR => Some(GamepadButtons::RIGHT_SHOULDER),
                    BTN_SELECT => Some(GamepadButtons::VIEW),
                    BTN_START => Some(GamepadButtons::MENU),
                    BTN_THUMBL => Some(GamepadButtons::LEFT_THUMBSTICK),
                    BTN_THUMBR => Some(GamepadButtons::RIGHT_THUMBSTICK),
                    BTN_DPAD_UP => Some(GamepadButtons::DPAD_UP),
                    BTN_DPAD_DOWN => Some(GamepadButtons::DPAD_DOWN),
                    BTN_DPAD_LEFT => Some(GamepadButtons::DPAD_LEFT),
                    BTN_DPAD_RIGHT => Some(GamepadButtons::DPAD_RIGHT),
                    _ => None,
                };
                if let Some(mask) = bit {
                    let prev = self.state.buttons.0;
                    if ev.value != 0 {
                        self.state.buttons.0 |= mask;
                    } else {
                        self.state.buttons.0 &= !mask;
                    }
                    changed = self.state.buttons.0 != prev;
                }
            }
            EV_ABS => {
                changed = true;
                match ev.code {
                    ABS_X => self.state.left_thumbstick_x = normalize_stick_axis(
                        ev.value, self.cal_lx.min, self.cal_lx.max, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE, false,
                    ),
                    ABS_Y => self.state.left_thumbstick_y = normalize_stick_axis(
                        ev.value, self.cal_ly.min, self.cal_ly.max, XINPUT_GAMEPAD_LEFT_THUMB_DEADZONE, true,
                    ),
                    ABS_RX => self.state.right_thumbstick_x = normalize_stick_axis(
                        ev.value, self.cal_rx.min, self.cal_rx.max, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE, false,
                    ),
                    ABS_RY => self.state.right_thumbstick_y = normalize_stick_axis(
                        ev.value, self.cal_ry.min, self.cal_ry.max, XINPUT_GAMEPAD_RIGHT_THUMB_DEADZONE, true,
                    ),
                    ABS_Z => self.state.left_trigger = normalize_trigger_axis(
                        ev.value, self.cal_lt.min, self.cal_lt.max, XINPUT_GAMEPAD_TRIGGER_THRESHOLD,
                    ),
                    ABS_RZ => self.state.right_trigger = normalize_trigger_axis(
                        ev.value, self.cal_rt.min, self.cal_rt.max, XINPUT_GAMEPAD_TRIGGER_THRESHOLD,
                    ),
                    ABS_HAT0X => {
                        self.state.buttons.0 &= !(GamepadButtons::DPAD_LEFT | GamepadButtons::DPAD_RIGHT);
                        if ev.value < 0 { self.state.buttons.0 |= GamepadButtons::DPAD_LEFT; }
                        else if ev.value > 0 { self.state.buttons.0 |= GamepadButtons::DPAD_RIGHT; }
                    }
                    ABS_HAT0Y => {
                        self.state.buttons.0 &= !(GamepadButtons::DPAD_UP | GamepadButtons::DPAD_DOWN);
                        if ev.value < 0 { self.state.buttons.0 |= GamepadButtons::DPAD_UP; }
                        else if ev.value > 0 { self.state.buttons.0 |= GamepadButtons::DPAD_DOWN; }
                    }
                    _ => changed = false,
                }
            }
            _ => {}
        }
        if changed {
            self.state.timestamp_us = ts_us;
            self.packet_number = self.packet_number.wrapping_add(1);
        }
    }
}

impl Drop for GamepadSlot {
    fn drop(&mut self) {
        self.close_fd();
    }
}

/// Pure-Rust Linux `evdev` + synthetic gamepad/keyboard/pointer manager implementing
/// [`vk_os_pal::InputSource`] and backing `XInput` and `GameInput` HLE shims.
pub struct EvdevGamepadManager {
    slots: [GamepadSlot; MAX_GAMEPADS],
    pressed_keys: Vec<GameInputKeyState>,
    has_keyboard_activity: bool,
    mouse: MouseState,
    epoch: Instant,
    sequence_number: u64,
}

impl Default for EvdevGamepadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl EvdevGamepadManager {
    /// Creates a new manager with zero attached controllers.
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| GamepadSlot::default()),
            pressed_keys: Vec::new(),
            has_keyboard_activity: false,
            mouse: MouseState::default(),
            epoch: Instant::now(),
            sequence_number: 1,
        }
    }

    /// Returns monotonic elapsed microseconds since manager creation.
    #[inline]
    pub fn timestamp_us(&self) -> u64 {
        self.epoch.elapsed().as_micros() as u64
    }

    /// Returns the monotonic input sequence counter.
    #[inline]
    pub const fn sequence_number(&self) -> u64 {
        self.sequence_number
    }

    /// Scans `/dev/input/event0..31` on Linux and attaches up to [`MAX_GAMEPADS`] live gamepads.
    pub fn scan_linux_evdev(&mut self) -> usize {
        #[cfg(target_os = "linux")]
        {
            linux_evdev::scan_and_attach(&mut self.slots)
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Attaches a deterministic synthetic gamepad in `slot` (`0..4`) for headless/CI testing.
    pub fn attach_synthetic_gamepad(&mut self, slot: usize, name: &str) -> Result<(), PalError> {
        let Some(s) = self.slots.get_mut(slot) else {
            return Err(PalError::InvalidArgument { detail: "gamepad slot out of range (0..4)" });
        };
        s.close_fd();
        *s = GamepadSlot::default();
        s.connected = true;
        s.is_hardware = false;
        s.name = name.to_string();
        s.state = GamepadState { connected: true, ..GamepadState::default() };
        s.packet_number = 1;
        self.sequence_number = self.sequence_number.saturating_add(1);
        Ok(())
    }

    /// Detaches the gamepad in `slot` (`0..4`), closing any open `evdev` file descriptor.
    pub fn detach_gamepad(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.close_fd();
            *s = GamepadSlot::default();
            self.sequence_number = self.sequence_number.saturating_add(1);
        }
    }

    /// Enqueues a raw `evdev` event on `slot` (`0..4`), processed through the exact same
    /// deadzone, axis-inversion, and button-mapping pipeline as hardware `/dev/input/event*`.
    pub fn push_synthetic_event(&mut self, slot: usize, event: EvdevInputEvent) -> Result<(), PalError> {
        let Some(s) = self.slots.get_mut(slot) else {
            return Err(PalError::InvalidArgument { detail: "gamepad slot out of range (0..4)" });
        };
        if !s.connected {
            return Err(PalError::InvalidArgument { detail: "gamepad slot is not connected" });
        }
        s.synthetic_queue.push_back(event);
        Ok(())
    }

    /// Records a keyboard key press/release for `IGameInputReading::GetKeyState`.
    pub fn set_key_state(&mut self, scan_code: u32, virtual_key: u8, code_point: u32, pressed: bool) {
        self.has_keyboard_activity = true;
        if pressed {
            if !self.pressed_keys.iter().any(|k| k.scan_code == scan_code) {
                self.pressed_keys.push(GameInputKeyState {
                    scan_code,
                    code_point,
                    virtual_key,
                    is_dead_key: 0,
                    _pad: [0; 2],
                });
            }
        } else {
            self.pressed_keys.retain(|k| k.scan_code != scan_code);
        }
        self.sequence_number = self.sequence_number.saturating_add(1);
    }

    /// Forwards a [`WindowEvent`] from [`crate::wayland_window::WaylandWindow`] into input state.
    pub fn apply_window_event(&mut self, event: &WindowEvent) {
        match *event {
            WindowEvent::Key { scancode, pressed } => {
                self.set_key_state(scancode, (scancode & 0xFF) as u8, 0, pressed);
            }
            WindowEvent::PointerMotion { dx, dy } => {
                self.mouse.delta_x += dx;
                self.mouse.delta_y += dy;
                self.sequence_number = self.sequence_number.saturating_add(1);
            }
            WindowEvent::PointerButton { button, pressed } if button < 8 => {
                let bit = 1u8 << button;
                if pressed { self.mouse.buttons |= bit; } else { self.mouse.buttons &= !bit; }
                self.sequence_number = self.sequence_number.saturating_add(1);
            }
            WindowEvent::MouseWheel { dy, .. } => {
                self.mouse.wheel_y += dy;
                self.sequence_number = self.sequence_number.saturating_add(1);
            }
            _ => {}
        }
    }

    /// Returns a snapshot of current mouse buttons, cumulative position, and wheel ticks.
    pub fn mouse_state_snapshot(&self) -> GameInputMouseState {
        GameInputMouseState {
            buttons: u32::from(self.mouse.buttons), _pad0: 0,
            position_x: self.mouse.delta_x.round() as i64,
            position_y: self.mouse.delta_y.round() as i64,
            wheel_x: 0, wheel_y: self.mouse.wheel_y.round() as i64,
        }
    }

    /// Returns the most recently requested rumble motor intensities `(low, high, lt, rt)`.
    pub fn last_rumble(&self, slot: usize) -> Option<(f32, f32, f32, f32)> {
        self.slots.get(slot).filter(|s| s.connected).map(|s| s.last_rumble)
    }

    /// Returns a snapshot of currently pressed keys.
    pub fn pressed_keys(&self) -> Vec<GameInputKeyState> {
        self.pressed_keys.clone()
    }

    pub(crate) const fn has_keyboard_activity(&self) -> bool {
        self.has_keyboard_activity
    }

    pub(crate) fn slot_metadata(&self, slot: usize) -> Option<(String, bool)> {
        self.slots
            .get(slot)
            .filter(|s| s.connected)
            .map(|s| (s.name.clone(), s.is_hardware))
    }

    pub(crate) fn first_connected_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| s.connected)
    }

    fn slot_packet_and_state(&self, slot: usize) -> Option<(u32, GamepadState)> {
        self.slots.get(slot).filter(|s| s.connected).map(|s| (s.packet_number, s.state))
    }
}

impl InputSource for EvdevGamepadManager {
    fn poll(&mut self) {
        let ts = self.timestamp_us();
        let mut any_event = false;
        for slot in &mut self.slots {
            if !slot.connected {
                continue;
            }
            #[cfg(target_os = "linux")]
            if let Some(fd) = slot.fd {
                let mut hw_events = [EvdevInputEvent { ev_type: 0, code: 0, value: 0 }; 32];
                loop {
                    let n = linux_evdev::read_nonblocking(fd, &mut hw_events);
                    if n == 0 {
                        break;
                    }
                    for &ev in &hw_events[..n] {
                        slot.apply_event(ev, ts);
                        any_event = true;
                    }
                }
            }
            while let Some(ev) = slot.synthetic_queue.pop_front() {
                slot.apply_event(ev, ts);
                any_event = true;
            }
        }
        if any_event {
            self.sequence_number = self.sequence_number.saturating_add(1);
        }
    }

    fn gamepad_count(&self) -> usize {
        self.slots.iter().filter(|s| s.connected).count()
    }

    fn gamepad_state(&self, index: usize) -> Option<GamepadState> {
        self.slots.get(index).filter(|s| s.connected).map(|s| s.state)
    }

    fn set_gamepad_rumble(
        &mut self,
        index: usize,
        low_freq: f32,
        high_freq: f32,
        left_trigger: f32,
        right_trigger: f32,
    ) -> Result<(), PalError> {
        let Some(slot) = self.slots.get_mut(index) else {
            return Err(PalError::InvalidArgument { detail: "gamepad index out of range" });
        };
        if !slot.connected {
            return Err(PalError::InvalidArgument { detail: "gamepad not connected" });
        }
        let sanitize = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let (low, high, lt, rt) = (
            sanitize(low_freq),
            sanitize(high_freq),
            sanitize(left_trigger),
            sanitize(right_trigger),
        );
        slot.last_rumble = (low, high, lt, rt);
        #[cfg(target_os = "linux")]
        if let Some(fd) = slot.fd
            && slot.ff_supported
        {
            linux_evdev::upload_and_play_rumble(fd, &mut slot.ff_effect_id, low, high);
        }
        Ok(())
    }

    fn mouse_state(&self) -> MouseState {
        self.mouse
    }

    fn take_mouse_delta(&mut self) -> (f32, f32) {
        let out = (self.mouse.delta_x, self.mouse.delta_y);
        self.mouse.delta_x = 0.0;
        self.mouse.delta_y = 0.0;
        out
    }
}

#[cfg(target_os = "linux")]
mod linux_evdev {
    use std::collections::VecDeque;
    use std::ffi::CString;
    use std::mem::size_of;

    use super::{
        ABS_RX, ABS_RY, ABS_RZ, ABS_X, ABS_Y, ABS_Z, AxisCalibration, BTN_SOUTH, EV_ABS, EV_FF,
        EV_KEY, EvdevInputEvent, FF_RUMBLE, GamepadSlot, MAX_GAMEPADS,
    };

    pub(super) const EVIOCGNAME_256: libc::c_ulong = 0x8100_4506;
    pub(super) const EVIOCGBIT_EV_8: libc::c_ulong = 0x8008_4520;
    pub(super) const EVIOCGBIT_KEY_96: libc::c_ulong = 0x8060_4521;
    pub(super) const EVIOCGBIT_FF_16: libc::c_ulong = 0x8010_4535;
    pub(super) const EVIOCGABS_BASE: libc::c_ulong = 0x8018_4540;
    pub(super) const EVIOCSFF: libc::c_ulong = 0x4030_4580;
    pub(super) const EVIOCRMFF: libc::c_ulong = 0x4004_4581;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LinuxInputEvent {
        tv_sec: i64,
        tv_usec: i64,
        ev_type: u16,
        code: u16,
        value: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct LinuxAbsInfo {
        value: i32,
        minimum: i32,
        maximum: i32,
        fuzz: i32,
        flat: i32,
        resolution: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinuxFfEffect {
        ff_type: u16,
        id: i16,
        direction: u16,
        trigger_button: u16,
        trigger_interval: u16,
        replay_length: u16,
        replay_delay: u16,
        _pad: u16,
        strong_magnitude: u16,
        weak_magnitude: u16,
        _rest: [u8; 28],
    }

    const _: () = {
        assert!(size_of::<LinuxInputEvent>() == 24);
        assert!(size_of::<LinuxAbsInfo>() == 24);
        assert!(size_of::<LinuxFfEffect>() == 48);
    };

    #[inline]
    fn test_bit(bits: &[u8], bit: usize) -> bool {
        bits.get(bit / 8).is_some_and(|&b| (b & (1u8 << (bit % 8))) != 0)
    }

    fn query_abs(fd: i32, axis: u16, default: AxisCalibration) -> AxisCalibration {
        let mut info = LinuxAbsInfo::default();
        // SAFETY: `fd` is a valid evdev descriptor and `info` matches `struct input_absinfo`.
        let rc = unsafe { libc::ioctl(fd, (EVIOCGABS_BASE + libc::c_ulong::from(axis)) as _, &mut info) };
        if rc >= 0 && info.maximum > info.minimum {
            AxisCalibration { min: info.minimum, max: info.maximum }
        } else {
            default
        }
    }

    pub(super) fn scan_and_attach(slots: &mut [GamepadSlot; MAX_GAMEPADS]) -> usize {
        let mut attached = 0usize;
        for idx in 0..32u32 {
            let Some(free_slot) = slots.iter().position(|s| !s.connected) else {
                break;
            };
            let path_str = format!("/dev/input/event{idx}");
            if slots.iter().any(|s| s.device_path.as_deref() == Some(path_str.as_str())) {
                continue;
            }
            let Ok(c_path) = CString::new(path_str.as_str()) else {
                continue;
            };
            // SAFETY: `c_path` is a NUL-terminated path opened non-blockingly.
            let mut fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR | libc::O_NONBLOCK | libc::O_CLOEXEC) };
            let mut can_write = fd >= 0;
            if fd < 0 {
                // SAFETY: `c_path` is NUL-terminated; fallback read-only open.
                fd = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC) };
                can_write = false;
            }
            if fd < 0 {
                continue;
            }

            let mut ev_bits = [0u8; 8];
            let mut key_bits = [0u8; 96];
            // SAFETY: `fd` is open; buffer sizes match `EVIOCGBIT` requests.
            let is_gamepad = unsafe {
                libc::ioctl(fd, EVIOCGBIT_EV_8 as _, ev_bits.as_mut_ptr()) >= 0
                    && test_bit(&ev_bits, usize::from(EV_KEY))
                    && test_bit(&ev_bits, usize::from(EV_ABS))
                    && libc::ioctl(fd, EVIOCGBIT_KEY_96 as _, key_bits.as_mut_ptr()) >= 0
                    && test_bit(&key_bits, usize::from(BTN_SOUTH))
            };
            if !is_gamepad {
                // SAFETY: `fd` is valid and not retained.
                unsafe { libc::close(fd); }
                continue;
            }

            let mut name_buf = [0u8; 256];
            // SAFETY: `fd` is open; `name_buf` is 256 bytes matching `EVIOCGNAME(256)`.
            let name_len = unsafe { libc::ioctl(fd, EVIOCGNAME_256 as _, name_buf.as_mut_ptr()) };
            let name = if name_len > 0 {
                let end = name_buf.iter().position(|&b| b == 0).unwrap_or((name_len as usize).min(256));
                String::from_utf8_lossy(&name_buf[..end]).into_owned()
            } else {
                path_str.clone()
            };

            let mut ff_bits = [0u8; 16];
            // SAFETY: `fd` is open; `ff_bits` is 16 bytes matching `EVIOCGBIT(EV_FF, 16)`.
            let ff_supported = can_write
                && test_bit(&ev_bits, usize::from(EV_FF))
                && unsafe { libc::ioctl(fd, EVIOCGBIT_FF_16 as _, ff_bits.as_mut_ptr()) >= 0 }
                && test_bit(&ff_bits, usize::from(FF_RUMBLE));

            slots[free_slot] = GamepadSlot {
                connected: true,
                is_hardware: true,
                name,
                device_path: Some(path_str),
                fd: Some(fd),
                ff_supported,
                ff_effect_id: -1,
                cal_lx: query_abs(fd, ABS_X, AxisCalibration::STICK_DEFAULT),
                cal_ly: query_abs(fd, ABS_Y, AxisCalibration::STICK_DEFAULT),
                cal_rx: query_abs(fd, ABS_RX, AxisCalibration::STICK_DEFAULT),
                cal_ry: query_abs(fd, ABS_RY, AxisCalibration::STICK_DEFAULT),
                cal_lt: query_abs(fd, ABS_Z, AxisCalibration::TRIGGER_DEFAULT),
                cal_rt: query_abs(fd, ABS_RZ, AxisCalibration::TRIGGER_DEFAULT),
                synthetic_queue: VecDeque::new(),
                state: vk_os_pal::GamepadState { connected: true, ..Default::default() },
                packet_number: 1,
                last_rumble: (0.0, 0.0, 0.0, 0.0),
            };
            attached += 1;
        }
        attached
    }

    pub(super) fn read_nonblocking(fd: i32, out: &mut [EvdevInputEvent]) -> usize {
        let mut raw = [LinuxInputEvent::default(); 32];
        let max_n = out.len().min(raw.len());
        // SAFETY: `fd` is a valid non-blocking evdev fd; buffer size matches `max_n * 24`.
        let n_bytes = unsafe {
            libc::read(fd, raw.as_mut_ptr().cast(), max_n * size_of::<LinuxInputEvent>())
        };
        if n_bytes <= 0 {
            return 0;
        }
        let count = (n_bytes as usize) / size_of::<LinuxInputEvent>();
        for (dst, src) in out[..count].iter_mut().zip(&raw[..count]) {
            *dst = EvdevInputEvent { ev_type: src.ev_type, code: src.code, value: src.value };
        }
        count
    }

    pub(super) fn upload_and_play_rumble(fd: i32, effect_id: &mut i16, low: f32, high: f32) {
        let strong = (low.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let weak = (high.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let mut eff = LinuxFfEffect {
            ff_type: FF_RUMBLE,
            id: *effect_id,
            direction: 0,
            trigger_button: 0,
            trigger_interval: 0,
            replay_length: 2000,
            replay_delay: 0,
            _pad: 0,
            strong_magnitude: strong,
            weak_magnitude: weak,
            _rest: [0; 28],
        };
        // SAFETY: `fd` is an open RDWR evdev fd supporting `FF_RUMBLE`; `eff` matches `struct ff_effect`.
        if unsafe { libc::ioctl(fd, EVIOCSFF as _, &mut eff) } < 0 {
            return;
        }
        *effect_id = eff.id;
        let play = LinuxInputEvent {
            tv_sec: 0,
            tv_usec: 0,
            ev_type: EV_FF,
            code: eff.id as u16,
            value: i32::from(strong > 0 || weak > 0),
        };
        // SAFETY: Writing `struct input_event` of type `EV_FF` starts/stops the uploaded effect.
        unsafe { let _ = libc::write(fd, (&raw const play).cast(), size_of::<LinuxInputEvent>()); }
    }
}

// ============================================================================
// 100% `extern "win64"` XInput Exports (`xinput1_4.dll`, `xinput9_1_0.dll`)
// ============================================================================

/// `xinput1_4!XInputGetState` (`extern "win64"`).
///
/// # Safety
/// `p_state` must be null or a valid, writable, properly aligned [`XInputState`] pointer.
pub unsafe extern "win64" fn XInputGetState(dw_user_index: u32, p_state: *mut XInputState) -> u32 {
    hle_ffi_guard(ERROR_DEVICE_NOT_CONNECTED, || {
        if dw_user_index >= XUSER_MAX_COUNT || p_state.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        with_active_host(ERROR_DEVICE_NOT_CONNECTED, |host| {
            let mut mgr = host.input.lock();
            mgr.poll();
            let Some((pkt, gs)) = mgr.slot_packet_and_state(dw_user_index as usize) else {
                return ERROR_DEVICE_NOT_CONNECTED;
            };
            let out = XInputState {
                dw_packet_number: pkt,
                gamepad: gamepad_state_to_xinput(&gs),
            };
            // SAFETY: Validated non-null and aligned by `checked_write`.
            if unsafe { checked_write(p_state, out) } { ERROR_SUCCESS } else { ERROR_INVALID_PARAMETER }
        })
    })
}

/// `xinput1_4!XInputSetState` (`extern "win64"`).
///
/// # Safety
/// `p_vibration` must be null or a valid, readable, properly aligned [`XInputVibration`] pointer.
pub unsafe extern "win64" fn XInputSetState(
    dw_user_index: u32,
    p_vibration: *const XInputVibration,
) -> u32 {
    hle_ffi_guard(ERROR_DEVICE_NOT_CONNECTED, || {
        if dw_user_index >= XUSER_MAX_COUNT {
            return ERROR_INVALID_PARAMETER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(vib) = (unsafe { checked_ref(p_vibration) }) else {
            return ERROR_INVALID_PARAMETER;
        };
        let low = f32::from(vib.w_left_motor_speed) / 65535.0;
        let high = f32::from(vib.w_right_motor_speed) / 65535.0;
        with_active_host(ERROR_DEVICE_NOT_CONNECTED, |host| {
            let mut mgr = host.input.lock();
            match mgr.set_gamepad_rumble(dw_user_index as usize, low, high, 0.0, 0.0) {
                Ok(()) => ERROR_SUCCESS,
                Err(_) => ERROR_DEVICE_NOT_CONNECTED,
            }
        })
    })
}

/// `xinput1_4!XInputGetCapabilities` (`extern "win64"`).
///
/// # Safety
/// `p_capabilities` must be null or a valid, writable, aligned [`XInputCapabilities`] pointer.
pub unsafe extern "win64" fn XInputGetCapabilities(
    dw_user_index: u32,
    dw_flags: u32,
    p_capabilities: *mut XInputCapabilities,
) -> u32 {
    hle_ffi_guard(ERROR_DEVICE_NOT_CONNECTED, || {
        if dw_user_index >= XUSER_MAX_COUNT
            || (dw_flags != 0 && dw_flags != XINPUT_FLAG_GAMEPAD)
            || p_capabilities.is_null()
        {
            return ERROR_INVALID_PARAMETER;
        }
        with_active_host(ERROR_DEVICE_NOT_CONNECTED, |host| {
            let mgr = host.input.lock();
            if mgr.gamepad_state(dw_user_index as usize).is_none() {
                return ERROR_DEVICE_NOT_CONNECTED;
            }
            let caps = XInputCapabilities {
                dev_type: XINPUT_DEVTYPE_GAMEPAD,
                sub_type: XINPUT_DEVSUBTYPE_GAMEPAD,
                flags: 0,
                gamepad: XInputGamepad {
                    w_buttons: 0xF3FF,
                    b_left_trigger: 0xFF,
                    b_right_trigger: 0xFF,
                    s_thumb_lx: i16::MAX,
                    s_thumb_ly: i16::MAX,
                    s_thumb_rx: i16::MAX,
                    s_thumb_ry: i16::MAX,
                },
                vibration: XInputVibration {
                    w_left_motor_speed: 0xFF,
                    w_right_motor_speed: 0xFF,
                },
            };
            // SAFETY: Validated non-null and aligned by `checked_write`.
            if unsafe { checked_write(p_capabilities, caps) } { ERROR_SUCCESS } else { ERROR_INVALID_PARAMETER }
        })
    })
}

//! Native Windows input source (`Win32InputSource`) implementing [`InputSource`].
//!
//! Combines:
//! - Dynamically loaded XInput (`xinput1_4.dll`, falling back to `xinput9_1_0.dll`) across
//!   controller slots `0..4` for normalized [`GamepadState`] polling and rumble feedback.
//! - Keyboard and mouse state populated from [`WindowEvent`]s emitted by [`crate::Win32WindowHost`].

use std::sync::OnceLock;
use std::time::Instant;

use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

use crate::error::PalError;
use crate::host_io::{GamepadButtons, GamepadState, InputSource, MouseState, WindowEvent};

/// Maximum XInput controller slots (`XUSER_MAX_COUNT`).
pub const MAX_XINPUT_CONTROLLERS: usize = 4;

/// Win32 `ERROR_SUCCESS` returned by `XInputGetState` / `XInputSetState`.
const ERROR_SUCCESS: u32 = 0;

/// Raw Win32 `XINPUT_GAMEPAD` ABI layout (`xinput.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawXInputGamepad {
    /// XInput digital button bitmask (`XINPUT_GAMEPAD_*`).
    pub w_buttons: u16,
    /// Left analog trigger in `0..=255`.
    pub b_left_trigger: u8,
    /// Right analog trigger in `0..=255`.
    pub b_right_trigger: u8,
    /// Left thumbstick X in `-32768..=32767`.
    pub s_thumb_lx: i16,
    /// Left thumbstick Y in `-32768..=32767`.
    pub s_thumb_ly: i16,
    /// Right thumbstick X in `-32768..=32767`.
    pub s_thumb_rx: i16,
    /// Right thumbstick Y in `-32768..=32767`.
    pub s_thumb_ry: i16,
}

/// Raw Win32 `XINPUT_STATE` ABI layout (`xinput.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawXInputState {
    /// Monotonically incremented packet counter when controller state changes.
    pub dw_packet_number: u32,
    /// Raw gamepad state snapshot.
    pub gamepad: RawXInputGamepad,
}

/// Raw Win32 `XINPUT_VIBRATION` ABI layout (`xinput.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawXInputVibration {
    /// Low-frequency left motor speed in `0..=65535`.
    pub w_left_motor_speed: u16,
    /// High-frequency right motor speed in `0..=65535`.
    pub w_right_motor_speed: u16,
}

type XInputGetStateFn = unsafe extern "system" fn(u32, *mut RawXInputState) -> u32;
type XInputSetStateFn = unsafe extern "system" fn(u32, *const RawXInputVibration) -> u32;

struct DynamicXInputApi {
    dll_name: &'static str,
    get_state: XInputGetStateFn,
    set_state: XInputSetStateFn,
}

static DYNAMIC_XINPUT: OnceLock<Option<DynamicXInputApi>> = OnceLock::new();

fn load_xinput_api() -> Option<&'static DynamicXInputApi> {
    DYNAMIC_XINPUT
        .get_or_init(|| {
            const XINPUT1_4_W: &[u16] = &[
                b'x' as u16,
                b'i' as u16,
                b'n' as u16,
                b'p' as u16,
                b'u' as u16,
                b't' as u16,
                b'1' as u16,
                b'_' as u16,
                b'4' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ];
            const XINPUT9_1_0_W: &[u16] = &[
                b'x' as u16,
                b'i' as u16,
                b'n' as u16,
                b'p' as u16,
                b'u' as u16,
                b't' as u16,
                b'9' as u16,
                b'_' as u16,
                b'1' as u16,
                b'_' as u16,
                b'0' as u16,
                b'.' as u16,
                b'd' as u16,
                b'l' as u16,
                b'l' as u16,
                0,
            ];
            let candidates: [(&'static str, &[u16]); 2] = [
                ("xinput1_4.dll", XINPUT1_4_W),
                ("xinput9_1_0.dll", XINPUT9_1_0_W),
            ];
            for (name, wide) in candidates {
                // SAFETY: `wide` is a valid NUL-terminated UTF-16 DLL name; loaded module stays
                // resident for process lifetime inside `OnceLock`.
                let module = unsafe { LoadLibraryW(wide.as_ptr()) };
                if module.is_null() {
                    continue;
                }
                // SAFETY: `module` is a live XInput DLL and symbol names match standard Win32 ABI.
                unsafe {
                    type FarProc = unsafe extern "system" fn() -> isize;
                    let get_p = GetProcAddress(module, c"XInputGetState".as_ptr().cast::<u8>());
                    let set_p = GetProcAddress(module, c"XInputSetState".as_ptr().cast::<u8>());
                    if let (Some(g), Some(s)) = (get_p, set_p) {
                        return Some(DynamicXInputApi {
                            dll_name: name,
                            get_state: core::mem::transmute::<FarProc, XInputGetStateFn>(g),
                            set_state: core::mem::transmute::<FarProc, XInputSetStateFn>(s),
                        });
                    }
                    let _ = FreeLibrary(module);
                }
            }
            None
        })
        .as_ref()
}

/// Normalizes a signed 16-bit XInput thumbstick axis (`-32768..=32767`) into `[-1.0, 1.0]`.
#[inline]
pub fn normalize_xinput_thumb(raw: i16) -> f32 {
    if raw < 0 {
        (f32::from(raw) / 32_768.0).clamp(-1.0, 1.0)
    } else {
        (f32::from(raw) / 32_767.0).clamp(-1.0, 1.0)
    }
}

/// Normalizes an unsigned 8-bit XInput trigger (`0..=255`) into `[0.0, 1.0]`.
#[inline]
pub fn normalize_xinput_trigger(raw: u8) -> f32 {
    (f32::from(raw) / 255.0).clamp(0.0, 1.0)
}

/// Decodes a raw Win32 [`RawXInputGamepad`] into normalized [`GamepadState`].
pub fn decode_xinput_gamepad(raw: &RawXInputGamepad, timestamp_us: u64) -> GamepadState {
    let b = raw.w_buttons;
    let mut mask = 0u32;
    if (b & 0x0001) != 0 {
        mask |= GamepadButtons::DPAD_UP;
    }
    if (b & 0x0002) != 0 {
        mask |= GamepadButtons::DPAD_DOWN;
    }
    if (b & 0x0004) != 0 {
        mask |= GamepadButtons::DPAD_LEFT;
    }
    if (b & 0x0008) != 0 {
        mask |= GamepadButtons::DPAD_RIGHT;
    }
    if (b & 0x0010) != 0 {
        mask |= GamepadButtons::MENU;
    }
    if (b & 0x0020) != 0 {
        mask |= GamepadButtons::VIEW;
    }
    if (b & 0x0040) != 0 {
        mask |= GamepadButtons::LEFT_THUMBSTICK;
    }
    if (b & 0x0080) != 0 {
        mask |= GamepadButtons::RIGHT_THUMBSTICK;
    }
    if (b & 0x0100) != 0 {
        mask |= GamepadButtons::LEFT_SHOULDER;
    }
    if (b & 0x0200) != 0 {
        mask |= GamepadButtons::RIGHT_SHOULDER;
    }
    if (b & 0x1000) != 0 {
        mask |= GamepadButtons::A;
    }
    if (b & 0x2000) != 0 {
        mask |= GamepadButtons::B;
    }
    if (b & 0x4000) != 0 {
        mask |= GamepadButtons::X;
    }
    if (b & 0x8000) != 0 {
        mask |= GamepadButtons::Y;
    }

    GamepadState {
        connected: true,
        buttons: GamepadButtons(mask),
        left_trigger: normalize_xinput_trigger(raw.b_left_trigger),
        right_trigger: normalize_xinput_trigger(raw.b_right_trigger),
        left_thumbstick_x: normalize_xinput_thumb(raw.s_thumb_lx),
        left_thumbstick_y: normalize_xinput_thumb(raw.s_thumb_ly),
        right_thumbstick_x: normalize_xinput_thumb(raw.s_thumb_rx),
        right_thumbstick_y: normalize_xinput_thumb(raw.s_thumb_ry),
        timestamp_us,
    }
}

/// Encodes normalized `[0.0, 1.0]` body motor strengths into Win32 [`RawXInputVibration`].
#[inline]
pub fn encode_xinput_vibration(low_freq: f32, high_freq: f32) -> RawXInputVibration {
    let to_u16 = |v: f32| -> u16 {
        if !v.is_finite() {
            0
        } else {
            (v.clamp(0.0, 1.0) * 65_535.0).round() as u16
        }
    };
    RawXInputVibration {
        w_left_motor_speed: to_u16(low_freq),
        w_right_motor_speed: to_u16(high_freq),
    }
}

/// Windows input source combining dynamic XInput (`xinput1_4` / `xinput9_1_0`) gamepad polling
/// and Win32 keyboard/mouse [`WindowEvent`] state tracking.
pub struct Win32InputSource {
    epoch: Instant,
    gamepads: [Option<GamepadState>; MAX_XINPUT_CONTROLLERS],
    last_rumble: [Option<(f32, f32, f32, f32)>; MAX_XINPUT_CONTROLLERS],
    pressed_keys: Vec<u32>,
    mouse: MouseState,
}

impl Default for Win32InputSource {
    fn default() -> Self {
        Self::new()
    }
}

impl Win32InputSource {
    /// Creates a new [`Win32InputSource`] and resolves `xinput1_4.dll` / `xinput9_1_0.dll` lazily.
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            gamepads: [None; MAX_XINPUT_CONTROLLERS],
            last_rumble: [None; MAX_XINPUT_CONTROLLERS],
            pressed_keys: Vec::new(),
            mouse: MouseState::default(),
        }
    }

    /// Returns the name of the dynamically loaded XInput DLL (`"xinput1_4.dll"` or
    /// `"xinput9_1_0.dll"`), or `None` if neither is available.
    pub fn xinput_dll_name(&self) -> Option<&'static str> {
        load_xinput_api().map(|api| api.dll_name)
    }

    /// Returns currently held keyboard scancodes populated from [`WindowEvent::Key`].
    #[inline]
    pub fn pressed_keys(&self) -> &[u32] {
        &self.pressed_keys
    }

    /// Returns the last rumble command submitted to controller `index`, if any.
    #[inline]
    pub fn last_rumble(&self, index: usize) -> Option<(f32, f32, f32, f32)> {
        self.last_rumble.get(index).copied().flatten()
    }

    /// Consumes a [`WindowEvent`] from [`crate::Win32WindowHost`] to update keyboard and mouse state.
    pub fn apply_window_event(&mut self, ev: &WindowEvent) {
        match *ev {
            WindowEvent::Key { scancode, pressed } => {
                if pressed {
                    if !self.pressed_keys.contains(&scancode) {
                        self.pressed_keys.push(scancode);
                    }
                } else {
                    self.pressed_keys.retain(|&k| k != scancode);
                }
            }
            WindowEvent::PointerMotion { dx, dy } => {
                self.mouse.delta_x += dx;
                self.mouse.delta_y += dy;
            }
            WindowEvent::PointerButton { button, pressed } => {
                if button < 8 {
                    let bit = 1u8 << button;
                    if pressed {
                        self.mouse.buttons |= bit;
                    } else {
                        self.mouse.buttons &= !bit;
                    }
                }
            }
            WindowEvent::MouseWheel { dy, .. } => {
                self.mouse.wheel_y += dy;
            }
            WindowEvent::FocusChanged(false) => {
                self.pressed_keys.clear();
                self.mouse.buttons = 0;
            }
            WindowEvent::Resized(_) | WindowEvent::FocusChanged(true) | WindowEvent::CloseRequested => {}
        }
    }
}

impl InputSource for Win32InputSource {
    fn poll(&mut self) {
        let Some(api) = load_xinput_api() else {
            self.gamepads = [None; MAX_XINPUT_CONTROLLERS];
            return;
        };
        let ts_us = self.epoch.elapsed().as_micros() as u64;
        for (slot, dest) in self.gamepads.iter_mut().enumerate() {
            let mut raw = RawXInputState::default();
            // SAFETY: `api.get_state` was resolved from `xinput1_4.dll` / `xinput9_1_0.dll` and
            // `raw` is a properly aligned writable `RawXInputState`.
            let rc = unsafe { (api.get_state)(slot as u32, &mut raw) };
            if rc == ERROR_SUCCESS {
                *dest = Some(decode_xinput_gamepad(&raw.gamepad, ts_us));
            } else {
                *dest = None;
            }
        }
    }

    fn gamepad_count(&self) -> usize {
        self.gamepads.iter().filter(|g| g.is_some()).count()
    }

    fn gamepad_state(&self, index: usize) -> Option<GamepadState> {
        self.gamepads.get(index).copied().flatten()
    }

    fn set_gamepad_rumble(
        &mut self,
        index: usize,
        low_freq: f32,
        high_freq: f32,
        left_trigger: f32,
        right_trigger: f32,
    ) -> Result<(), PalError> {
        if index >= MAX_XINPUT_CONTROLLERS {
            return Err(PalError::InvalidArgument {
                detail: "XInput controller index must be in 0..4",
            });
        }
        let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let l = clamp01(low_freq);
        let h = clamp01(high_freq);
        let lt = clamp01(left_trigger);
        let rt = clamp01(right_trigger);
        self.last_rumble[index] = Some((l, h, lt, rt));

        let Some(api) = load_xinput_api() else {
            return Ok(());
        };
        if self.gamepads[index].is_some() {
            let vib = encode_xinput_vibration(l, h);
            // SAFETY: `api.set_state` was resolved from XInput and `vib` is a valid `RawXInputVibration`.
            let _ = unsafe { (api.set_state)(index as u32, &vib) };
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

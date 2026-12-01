//! Clean-room opt-in `LEONIDA_INPUT_SCRIPT` timeline, Linux `evdev` keycode -> Win32 `VK_*`
//! translation for Wayland keyboard input, and gamepad -> `GameInputUiNavigationState` mapping.
//!
//! Zero runtime overhead when `LEONIDA_INPUT_SCRIPT` is unset or empty.

#![allow(non_snake_case)]

use std::time::{Duration, Instant};

use vk_os_pal::{GamepadButtons, GamepadState, InputSource};

use crate::abi::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, checked_ref, checked_write, hle_ffi_guard};
use crate::gameinput_abi::{
    ERROR_DEVICE_NOT_CONNECTED, GameInputGamepadState, GameInputKeyState, XINPUT_DEVTYPE_GAMEPAD,
    XINPUT_DEVSUBTYPE_GAMEPAD, XINPUT_FLAG_GAMEPAD, XUSER_MAX_COUNT, XInputCapabilities,
    XInputGamepad, XInputState, XInputVibration, gamepad_state_to_xinput,
};
use crate::host_state::with_active_host;

/// Environment variable configuring opt-in timed gamepad button presses (`button@seconds[:hold]`).
pub const ENV_INPUT_SCRIPT: &str = "LEONIDA_INPUT_SCRIPT";

/// Default hold duration (seconds) when a script entry omits `:hold`.
pub const DEFAULT_HOLD_SECONDS: f64 = 0.3;

/// Maximum permitted `:hold` duration (seconds) to prevent accidental permanent button holds.
pub const MAX_HOLD_SECONDS: f64 = 600.0;

/// Minimum number of guest `GameInput` reads that must observe a started scripted press before it
/// releases (capped at `hold.max(MAX_READ_EXTENSION_SECONDS)` so slow frames never drop presses).
const MIN_READ_OBSERVATIONS: u32 = 6;
const MAX_READ_EXTENSION_SECONDS: f64 = 5.0;

// `GameInputUiNavigationButtons` bitmask constants (Microsoft GameInput v0 ABI).
pub const UI_NAV_MENU: u32 = 0x0000_0001;
pub const UI_NAV_VIEW: u32 = 0x0000_0002;
pub const UI_NAV_ACCEPT: u32 = 0x0000_0004;
pub const UI_NAV_CANCEL: u32 = 0x0000_0008;
pub const UI_NAV_UP: u32 = 0x0000_0010;
pub const UI_NAV_DOWN: u32 = 0x0000_0020;
pub const UI_NAV_LEFT: u32 = 0x0000_0040;
pub const UI_NAV_RIGHT: u32 = 0x0000_0080;
pub const UI_NAV_CONTEXT1: u32 = 0x0000_0100;
pub const UI_NAV_CONTEXT2: u32 = 0x0000_0200;
pub const UI_NAV_CONTEXT3: u32 = 0x0000_0400;
pub const UI_NAV_CONTEXT4: u32 = 0x0000_0800;
pub const UI_NAV_PAGE_UP: u32 = 0x0000_1000;
pub const UI_NAV_PAGE_DOWN: u32 = 0x0000_2000;
pub const UI_NAV_PAGE_LEFT: u32 = 0x0000_4000;
pub const UI_NAV_PAGE_RIGHT: u32 = 0x0000_8000;
pub const UI_NAV_SCROLL_UP: u32 = 0x0001_0000;
pub const UI_NAV_SCROLL_DOWN: u32 = 0x0002_0000;
pub const UI_NAV_SCROLL_LEFT: u32 = 0x0004_0000;
pub const UI_NAV_SCROLL_RIGHT: u32 = 0x0008_0000;

/// One parsed scripted input action (`button@seconds[:hold]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScriptPress {
    /// `GameInputGamepadButtons` bitmask (`0` for right-stick throws).
    pub button_bit: u32,
    /// Right thumbstick Y throw (`+1` = up, `-1` = down, `0` = none).
    pub right_stick_y: i8,
    /// Start offset in seconds from script clock start.
    pub at_secs: f64,
    /// Minimum hold duration in seconds.
    pub hold_secs: f64,
    /// Number of guest reads that have observed this press while active.
    pub observed_reads: u32,
}

/// Parsed `LEONIDA_INPUT_SCRIPT` timeline with lazy start clock and press-transition logging.
#[derive(Clone, Debug)]
pub struct InputScriptState {
    presses: Vec<ScriptPress>,
    rejected: usize,
    started_at: Option<Instant>,
    last_held_buttons: u32,
    last_held_stick: i8,
}

/// Named scriptable gamepad buttons (`button@seconds[:hold]`).
const SCRIPT_BUTTONS: &[(&str, u32)] = &[
    ("a", GamepadButtons::A),
    ("b", GamepadButtons::B),
    ("x", GamepadButtons::X),
    ("y", GamepadButtons::Y),
    ("start", GamepadButtons::MENU),
    ("back", GamepadButtons::VIEW),
    ("lb", GamepadButtons::LEFT_SHOULDER),
    ("rb", GamepadButtons::RIGHT_SHOULDER),
    ("up", GamepadButtons::DPAD_UP),
    ("down", GamepadButtons::DPAD_DOWN),
    ("left", GamepadButtons::DPAD_LEFT),
    ("right", GamepadButtons::DPAD_RIGHT),
];

impl InputScriptState {
    /// Parses `LEONIDA_INPUT_SCRIPT` from the process environment, returning `None` when unset or
    /// empty (zero overhead for normal runs).
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var(ENV_INPUT_SCRIPT).ok()?;
        if raw.trim().is_empty() {
            return None;
        }
        let parsed = Self::parse(&raw);
        tracing::info!(
            presses = parsed.presses.len(),
            rejected = parsed.rejected,
            "loaded LEONIDA_INPUT_SCRIPT timeline"
        );
        if parsed.presses.is_empty() {
            None
        } else {
            Some(parsed)
        }
    }

    /// Parses a comma-separated `button@seconds[:hold]` specification case-insensitively.
    pub fn parse(spec: &str) -> Self {
        let mut presses = Vec::new();
        let mut rejected = 0usize;
        if spec.is_empty() {
            return Self {
                presses,
                rejected,
                started_at: None,
                last_held_buttons: 0,
                last_held_stick: 0,
            };
        }
        for raw_item in spec.split(',') {
            let item = raw_item.trim();
            let Some((name_raw, timing_raw)) = item.split_once('@') else {
                rejected += 1;
                continue;
            };
            let name = name_raw.trim().to_ascii_lowercase();
            let timing = timing_raw.trim();
            if name.is_empty() || timing.is_empty() {
                rejected += 1;
                continue;
            }
            let (at_str, hold_secs) = match timing.split_once(':') {
                Some((a, h)) => {
                    let Ok(parsed_hold) = h.trim().parse::<f64>() else {
                        rejected += 1;
                        continue;
                    };
                    if !parsed_hold.is_finite()
                        || parsed_hold <= 0.0
                        || parsed_hold > MAX_HOLD_SECONDS
                    {
                        rejected += 1;
                        continue;
                    }
                    (a.trim(), parsed_hold)
                }
                None => (timing, DEFAULT_HOLD_SECONDS),
            };
            let Ok(at_secs) = at_str.parse::<f64>() else {
                rejected += 1;
                continue;
            };
            if !at_secs.is_finite() || at_secs < 0.0 {
                rejected += 1;
                continue;
            }
            if name == "rsup" || name == "rsdown" {
                presses.push(ScriptPress {
                    button_bit: 0,
                    right_stick_y: if name == "rsup" { 1 } else { -1 },
                    at_secs,
                    hold_secs,
                    observed_reads: 0,
                });
                continue;
            }
            if let Some(&(_, bit)) = SCRIPT_BUTTONS.iter().find(|&&(n, _)| n == name) {
                presses.push(ScriptPress {
                    button_bit: bit,
                    right_stick_y: 0,
                    at_secs,
                    hold_secs,
                    observed_reads: 0,
                });
            } else {
                rejected += 1;
            }
        }
        Self {
            presses,
            rejected,
            started_at: None,
            last_held_buttons: 0,
            last_held_stick: 0,
        }
    }

    /// Returns the number of accepted scripted presses.
    #[inline]
    pub fn press_count(&self) -> usize {
        self.presses.len()
    }

    /// Returns the number of rejected tokens encountered during parsing.
    #[inline]
    pub const fn rejected_count(&self) -> usize {
        self.rejected
    }

    /// Evaluates active scripted buttons and right-stick throw at the current wall-clock time.
    ///
    /// Lazily starts the script clock on first evaluation. When `observe_read` is `true` (a guest
    /// `GameInput` / `XInput` read), increments each active press's observation counter so a short
    /// hold is never silently skipped across slow shader-compile frames.
    pub fn sample_now(&mut self, observe_read: bool) -> (u32, f32) {
        let start = *self.started_at.get_or_insert_with(Instant::now);
        let elapsed = start.elapsed().as_secs_f64();
        self.sample_at_secs(elapsed, observe_read)
    }

    /// Deterministic evaluation at `elapsed_secs` (used by unit tests and [`Self::sample_now`]).
    pub fn sample_at_secs(&mut self, elapsed_secs: f64, observe_read: bool) -> (u32, f32) {
        let mut buttons = 0u32;
        let mut stick: i8 = 0;
        for p in &mut self.presses {
            if elapsed_secs < p.at_secs {
                continue;
            }
            let base_end = p.at_secs + p.hold_secs;
            let ext_end = p.at_secs + p.hold_secs.max(MAX_READ_EXTENSION_SECONDS);
            let active = elapsed_secs < base_end
                || (elapsed_secs < ext_end && p.observed_reads < MIN_READ_OBSERVATIONS);
            if !active {
                continue;
            }
            if observe_read {
                p.observed_reads = p.observed_reads.saturating_add(1);
            }
            if p.right_stick_y != 0 {
                stick = p.right_stick_y;
            } else {
                buttons |= p.button_bit;
            }
        }
        let newly_pressed = buttons & !self.last_held_buttons;
        if newly_pressed != 0 {
            for &(name, bit) in SCRIPT_BUTTONS {
                if (newly_pressed & bit) != 0 {
                    tracing::info!(
                        button = name,
                        elapsed_s = format_args!("{elapsed_secs:.2}"),
                        "gameinput scripted button press"
                    );
                }
            }
        }
        if stick != self.last_held_stick && stick != 0 {
            tracing::info!(
                button = if stick > 0 { "rsup" } else { "rsdown" },
                elapsed_s = format_args!("{elapsed_secs:.2}"),
                "gameinput scripted stick throw"
            );
        }
        self.last_held_buttons = buttons;
        self.last_held_stick = stick;
        (buttons, f32::from(stick))
    }

    /// Backdates the start clock by `offset` (useful in deterministic tests).
    pub fn rewind_clock(&mut self, offset: Duration) {
        self.started_at = Some(Instant::now().checked_sub(offset).unwrap_or_else(Instant::now));
    }
}

/// Translates a Linux `evdev` keycode (as delivered by Wayland `wl_keyboard::key`) into a Win32
/// Virtual-Key code (`VK_*`) and ASCII Unicode code point when printable.
#[inline]
pub const fn evdev_keycode_to_win32_vk(scancode: u32) -> (u8, u32) {
    match scancode {
        1 => (0x1B, 0),            // KEY_ESC -> VK_ESCAPE
        2 => (b'1', b'1' as u32),  // KEY_1
        3 => (b'2', b'2' as u32),  // KEY_2
        4 => (b'3', b'3' as u32),  // KEY_3
        5 => (b'4', b'4' as u32),  // KEY_4
        6 => (b'5', b'5' as u32),  // KEY_5
        7 => (b'6', b'6' as u32),  // KEY_6
        8 => (b'7', b'7' as u32),  // KEY_7
        9 => (b'8', b'8' as u32),  // KEY_8
        10 => (b'9', b'9' as u32), // KEY_9
        11 => (b'0', b'0' as u32), // KEY_0
        14 => (0x08, 0),           // KEY_BACKSPACE -> VK_BACK
        15 => (0x09, 0),           // KEY_TAB -> VK_TAB
        16 => (b'Q', b'q' as u32), // KEY_Q
        17 => (b'W', b'w' as u32), // KEY_W
        18 => (b'E', b'e' as u32), // KEY_E
        19 => (b'R', b'r' as u32), // KEY_R
        20 => (b'T', b't' as u32), // KEY_T
        21 => (b'Y', b'y' as u32), // KEY_Y
        22 => (b'U', b'u' as u32), // KEY_U
        23 => (b'I', b'i' as u32), // KEY_I
        24 => (b'O', b'o' as u32), // KEY_O
        25 => (b'P', b'p' as u32), // KEY_P
        28 | 96 => (0x0D, 0),      // KEY_ENTER / KEY_KPENTER -> VK_RETURN
        29 | 97 => (0x11, 0),      // KEY_LEFTCTRL / KEY_RIGHTCTRL -> VK_CONTROL
        30 => (b'A', b'a' as u32), // KEY_A
        31 => (b'S', b's' as u32), // KEY_S
        32 => (b'D', b'd' as u32), // KEY_D
        33 => (b'F', b'f' as u32), // KEY_F
        34 => (b'G', b'g' as u32), // KEY_G
        35 => (b'H', b'h' as u32), // KEY_H
        36 => (b'J', b'j' as u32), // KEY_J
        37 => (b'K', b'k' as u32), // KEY_K
        38 => (b'L', b'l' as u32), // KEY_L
        42 | 54 => (0x10, 0),      // KEY_LEFTSHIFT / KEY_RIGHTSHIFT -> VK_SHIFT
        44 => (b'Z', b'z' as u32), // KEY_Z
        45 => (b'X', b'x' as u32), // KEY_X
        46 => (b'C', b'c' as u32), // KEY_C
        47 => (b'V', b'v' as u32), // KEY_V
        48 => (b'B', b'b' as u32), // KEY_B
        49 => (b'N', b'n' as u32), // KEY_N
        50 => (b'M', b'm' as u32), // KEY_M
        56 | 100 => (0x12, 0),     // KEY_LEFTALT / KEY_RIGHTALT -> VK_MENU
        57 => (0x20, b' ' as u32), // KEY_SPACE -> VK_SPACE
        102 => (0x24, 0),          // KEY_HOME -> VK_HOME
        103 => (0x26, 0),          // KEY_UP -> VK_UP
        104 => (0x21, 0),          // KEY_PAGEUP -> VK_PRIOR
        105 => (0x25, 0),          // KEY_LEFT -> VK_LEFT
        106 => (0x27, 0),          // KEY_RIGHT -> VK_RIGHT
        107 => (0x23, 0),          // KEY_END -> VK_END
        108 => (0x28, 0),          // KEY_DOWN -> VK_DOWN
        109 => (0x22, 0),          // KEY_PAGEDOWN -> VK_NEXT
        110 => (0x2D, 0),          // KEY_INSERT -> VK_INSERT
        111 => (0x2E, 0),          // KEY_DELETE -> VK_DELETE
        other => ((other & 0xFF) as u8, 0),
    }
}

/// Synthesizes a virtual fallback gamepad state from active keyboard keys when no physical
/// `evdev` controller is connected, preventing controller-disconnected screens on PC/headless.
pub fn fallback_gamepad_from_keys(keys: &[GameInputKeyState]) -> GameInputGamepadState {
    let mut gp = GameInputGamepadState::default();
    let has = |vk: u8| keys.iter().any(|k| k.virtual_key == vk);
    if has(b'W') { gp.left_thumbstick_y += 1.0; }
    if has(b'S') { gp.left_thumbstick_y -= 1.0; }
    if has(b'D') { gp.left_thumbstick_x += 1.0; }
    if has(b'A') { gp.left_thumbstick_x -= 1.0; }
    if has(b'I') || has(0x21) { gp.right_thumbstick_y += 1.0; } // I / PageUp
    if has(b'K') || has(0x22) { gp.right_thumbstick_y -= 1.0; } // K / PageDown
    if has(b'L') { gp.right_thumbstick_x += 1.0; }
    if has(b'J') { gp.right_thumbstick_x -= 1.0; }
    if has(0x0D) || has(0x20) { gp.buttons |= GamepadButtons::A; } // Enter / Space
    if has(0x1B) || has(0x08) { gp.buttons |= GamepadButtons::B; } // Escape / Backspace
    if has(b'E') { gp.buttons |= GamepadButtons::X; }
    if has(b'F') { gp.buttons |= GamepadButtons::Y; }
    if has(0x09) { gp.buttons |= GamepadButtons::MENU; }           // Tab -> Start/Menu
    if has(b'V') { gp.buttons |= GamepadButtons::VIEW; }           // V -> Back/View
    if has(b'Q') { gp.buttons |= GamepadButtons::LEFT_SHOULDER; }
    if has(b'R') { gp.buttons |= GamepadButtons::RIGHT_SHOULDER; }
    if has(0x26) { gp.buttons |= GamepadButtons::DPAD_UP; }
    if has(0x28) { gp.buttons |= GamepadButtons::DPAD_DOWN; }
    if has(0x25) { gp.buttons |= GamepadButtons::DPAD_LEFT; }
    if has(0x27) { gp.buttons |= GamepadButtons::DPAD_RIGHT; }
    gp
}

/// Derives the complete `GameInputUiNavigationButtons` bitmask from a [`GameInputGamepadState`].
pub fn ui_navigation_from_gamepad(gp: &GameInputGamepadState) -> u32 {
    const THRESHOLD: f32 = 0.5;
    let b = gp.buttons;
    let mut ui = 0u32;
    if (b & GamepadButtons::MENU) != 0 { ui |= UI_NAV_MENU; }
    if (b & GamepadButtons::VIEW) != 0 { ui |= UI_NAV_VIEW; }
    if (b & GamepadButtons::A) != 0 { ui |= UI_NAV_ACCEPT; }
    if (b & GamepadButtons::B) != 0 { ui |= UI_NAV_CANCEL; }
    if (b & GamepadButtons::DPAD_UP) != 0 || gp.left_thumbstick_y > THRESHOLD { ui |= UI_NAV_UP; }
    if (b & GamepadButtons::DPAD_DOWN) != 0 || gp.left_thumbstick_y < -THRESHOLD { ui |= UI_NAV_DOWN; }
    if (b & GamepadButtons::DPAD_LEFT) != 0 || gp.left_thumbstick_x < -THRESHOLD { ui |= UI_NAV_LEFT; }
    if (b & GamepadButtons::DPAD_RIGHT) != 0 || gp.left_thumbstick_x > THRESHOLD { ui |= UI_NAV_RIGHT; }
    if (b & GamepadButtons::X) != 0 { ui |= UI_NAV_CONTEXT1; }
    if (b & GamepadButtons::Y) != 0 { ui |= UI_NAV_CONTEXT2; }
    if (b & GamepadButtons::LEFT_THUMBSTICK) != 0 { ui |= UI_NAV_CONTEXT3; }
    if (b & GamepadButtons::RIGHT_THUMBSTICK) != 0 { ui |= UI_NAV_CONTEXT4; }
    if gp.left_trigger > THRESHOLD { ui |= UI_NAV_PAGE_UP; }
    if gp.right_trigger > THRESHOLD { ui |= UI_NAV_PAGE_DOWN; }
    if (b & GamepadButtons::LEFT_SHOULDER) != 0 { ui |= UI_NAV_PAGE_LEFT; }
    if (b & GamepadButtons::RIGHT_SHOULDER) != 0 { ui |= UI_NAV_PAGE_RIGHT; }
    if gp.right_thumbstick_y > THRESHOLD { ui |= UI_NAV_SCROLL_UP; }
    if gp.right_thumbstick_y < -THRESHOLD { ui |= UI_NAV_SCROLL_DOWN; }
    if gp.right_thumbstick_x < -THRESHOLD { ui |= UI_NAV_SCROLL_LEFT; }
    if gp.right_thumbstick_x > THRESHOLD { ui |= UI_NAV_SCROLL_RIGHT; }
    ui
}

/// Converts a [`GameInputGamepadState`] into the 6 standard controller axes `[LX, LY, RX, RY, LT, RT]`
/// in `[0.0, 1.0]` normalized controller-axis range (`[-1, 1]` mapped to `[0, 1]` for sticks).
pub fn controller_axes_from_gamepad(gp: &GameInputGamepadState) -> [f32; 6] {
    [
        (gp.left_thumbstick_x * 0.5 + 0.5).clamp(0.0, 1.0),
        (gp.left_thumbstick_y * 0.5 + 0.5).clamp(0.0, 1.0),
        (gp.right_thumbstick_x * 0.5 + 0.5).clamp(0.0, 1.0),
        (gp.right_thumbstick_y * 0.5 + 0.5).clamp(0.0, 1.0),
        gp.left_trigger.clamp(0.0, 1.0),
        gp.right_trigger.clamp(0.0, 1.0),
    ]
}

/// Converts a [`GameInputGamepadState`] into the 14 digital controller button booleans.
pub fn controller_buttons_from_gamepad(gp: &GameInputGamepadState) -> [u8; 14] {
    let b = gp.buttons;
    [
        u8::from((b & GamepadButtons::A) != 0),
        u8::from((b & GamepadButtons::B) != 0),
        u8::from((b & GamepadButtons::X) != 0),
        u8::from((b & GamepadButtons::Y) != 0),
        u8::from((b & GamepadButtons::VIEW) != 0),
        u8::from((b & GamepadButtons::MENU) != 0),
        u8::from((b & GamepadButtons::LEFT_THUMBSTICK) != 0),
        u8::from((b & GamepadButtons::RIGHT_THUMBSTICK) != 0),
        u8::from((b & GamepadButtons::LEFT_SHOULDER) != 0),
        u8::from((b & GamepadButtons::RIGHT_SHOULDER) != 0),
        u8::from((b & GamepadButtons::DPAD_UP) != 0),
        u8::from((b & GamepadButtons::DPAD_DOWN) != 0),
        u8::from((b & GamepadButtons::DPAD_LEFT) != 0),
        u8::from((b & GamepadButtons::DPAD_RIGHT) != 0),
    ]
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
            let (pkt, mut gs) = match mgr.slot_packet_and_state(dw_user_index as usize) {
                Some(pair) => pair,
                None if dw_user_index == 0 && mgr.has_script() => {
                    (mgr.sequence_number() as u32, GamepadState { connected: true, ..Default::default() })
                }
                None => return ERROR_DEVICE_NOT_CONNECTED,
            };
            if dw_user_index == 0 {
                let (sb, sry) = mgr.sample_script_overlay(true);
                gs.buttons.0 |= sb;
                if sry != 0.0 {
                    gs.right_thumbstick_y = sry;
                }
            }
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
            if mgr.gamepad_state(dw_user_index as usize).is_none()
                && !(dw_user_index == 0 && mgr.has_script())
            {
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

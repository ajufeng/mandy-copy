//! Clean-room 100% `extern "win64"` `GameInput` v0 COM objects (`IGameInput`,
//! `IGameInputReading`, `IGameInputDevice`) and `GameInputCreate`.

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_void};
use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, RawVtable, S_OK,
    VtableSlot, com_add_ref, com_query_interface, com_release,
};
use vk_os_pal::InputSource;

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::gameinput_abi::{
    AppLocalDeviceId, E_NOTIMPL, GAME_INPUT_BATTERY_NOT_PRESENT, GAME_INPUT_DEVICE_CONNECTED,
    GAME_INPUT_DEVICE_INPUT_ENABLED, GAME_INPUT_DEVICE_NO_STATUS, GAME_INPUT_DEVICE_OUTPUT_ENABLED,
    GAME_INPUT_FAMILY_HID, GAME_INPUT_FAMILY_VIRTUAL, GAME_INPUT_KIND_CONTROLLER,
    GAME_INPUT_KIND_CONTROLLER_AXIS, GAME_INPUT_KIND_CONTROLLER_BUTTON, GAME_INPUT_KIND_GAMEPAD,
    GAME_INPUT_KIND_KEYBOARD, GAME_INPUT_KIND_MOUSE, GAME_INPUT_KIND_UI_NAVIGATION,
    GAME_INPUT_RUMBLE_HIGH_FREQUENCY, GAME_INPUT_RUMBLE_LOW_FREQUENCY,
    GAMEINPUT_E_DEVICE_NOT_FOUND, GAMEINPUT_E_READING_NOT_FOUND, GameInputBatteryState,
    GameInputDeviceInfo, GameInputGamepadState, GameInputKeyState, GameInputMouseState,
    GameInputRumbleParams, GameInputString, GameInputUiNavigationState, IID_IGAME_INPUT,
    IID_IGAME_INPUT_DEVICE, IID_IGAME_INPUT_READING, gamepad_state_to_gameinput,
};
use crate::gameinput_evdev::EvdevGamepadManager;
use crate::gameinput_history::{
    DeviceCallbackReg, MAX_READING_HISTORY, ReadingSnapshot, gi_find_device_from_id,
    gi_get_next_reading, gi_get_previous_reading, gi_get_temporal_reading,
    gi_register_device_callback, gi_stop_callback, gi_unregister_callback,
};
use crate::gameinput_script::{
    controller_axes_from_gamepad, controller_buttons_from_gamepad, fallback_gamepad_from_keys,
    ui_navigation_from_gamepad,
};
use crate::host_state::with_active_host;

/// Sentinel slot ID representing the always-connected virtual keyboard/mouse fallback gamepad.
pub(crate) const FALLBACK_VIRTUAL_GAMEPAD_SLOT: usize = usize::MAX;

/// Supported `GameInputKind` flags reported by gamepad devices and gamepad readings.
pub(crate) const GAME_INPUT_SUPPORTED_GAMEPAD_KINDS: u32 = GAME_INPUT_KIND_GAMEPAD
    | GAME_INPUT_KIND_UI_NAVIGATION
    | GAME_INPUT_KIND_CONTROLLER_AXIS
    | GAME_INPUT_KIND_CONTROLLER_BUTTON;

/// Vtable type for `IGameInput` (22 slots).
pub type GameInputVtable = RawVtable<22>;
/// COM object for `IGameInput`.
pub type GameInputObject = ComObject<GameInputVtable, GameInputInner>;

/// Vtable type for `IGameInputReading` (25 slots).
pub type GameInputReadingVtable = RawVtable<25>;
/// COM object for `IGameInputReading`.
pub type GameInputReadingObject = ComObject<GameInputReadingVtable, GameInputReadingInner>;

/// Vtable type for `IGameInputDevice` (22 slots).
pub type GameInputDeviceVtable = RawVtable<22>;
/// COM object for `IGameInputDevice`.
pub type GameInputDeviceObject = ComObject<GameInputDeviceVtable, GameInputDeviceInner>;

/// Owned storage backing `IGameInputDevice::GetDeviceInfo()` via stable raw heap pointers so
/// moving `OwnedDeviceInfo` into `ComObject::new_boxed` never violates `Box` `noalias` rules.
pub(crate) struct OwnedDeviceInfo {
    name_cstr: *mut c_char,
    display_name: *mut GameInputString,
    info: *mut GameInputDeviceInfo,
}

// SAFETY: `OwnedDeviceInfo` owns immutable heap allocations referenced only by `self.info`.
unsafe impl Send for OwnedDeviceInfo {}
// SAFETY: `OwnedDeviceInfo` is read-only after construction until Drop.
unsafe impl Sync for OwnedDeviceInfo {}

impl OwnedDeviceInfo {
    pub(crate) fn new(slot: usize, name: &str, is_hardware: bool) -> Self {
        let cstr = CString::new(name).unwrap_or_else(|_| CString::new("Gamepad").expect("valid"));
        let bytes_len = cstr.as_bytes().len() as u32;
        let code_points = cstr.to_str().map_or(bytes_len, |s| s.chars().count() as u32);
        let name_cstr = cstr.into_raw();
        let display_name = Box::into_raw(Box::new(GameInputString {
            size_in_bytes: bytes_len,
            code_point_count: code_points,
            data: name_cstr.cast::<u8>().cast_const(),
        }));
        let mut device_id = AppLocalDeviceId::default();
        device_id.value[0] = if slot == FALLBACK_VIRTUAL_GAMEPAD_SLOT {
            0xFF
        } else {
            (slot as u8).wrapping_add(1)
        };
        device_id.value[1] = u8::from(is_hardware);
        let info = Box::into_raw(Box::new(GameInputDeviceInfo {
            device_id,
            device_root_id: device_id,
            device_family: if is_hardware {
                GAME_INPUT_FAMILY_HID
            } else {
                GAME_INPUT_FAMILY_VIRTUAL
            },
            supported_input: GAME_INPUT_SUPPORTED_GAMEPAD_KINDS,
            supported_rumble_motors: GAME_INPUT_RUMBLE_LOW_FREQUENCY
                | GAME_INPUT_RUMBLE_HIGH_FREQUENCY,
            display_name: display_name.cast_const(),
            ..GameInputDeviceInfo::default()
        }));
        Self {
            name_cstr,
            display_name,
            info,
        }
    }
}

impl Drop for OwnedDeviceInfo {
    fn drop(&mut self) {
        // SAFETY: Reclaim `info` -> `display_name` -> `name_cstr` in reverse dependency order;
        // each pointer was created once via `Box::into_raw` / `CString::into_raw`.
        unsafe {
            if !self.info.is_null() {
                drop(Box::from_raw(self.info));
                self.info = ptr::null_mut();
            }
            if !self.display_name.is_null() {
                drop(Box::from_raw(self.display_name));
                self.display_name = ptr::null_mut();
            }
            if !self.name_cstr.is_null() {
                drop(CString::from_raw(self.name_cstr));
                self.name_cstr = ptr::null_mut();
            }
        }
    }
}

/// Payload for [`GameInputDeviceObject`].
pub struct GameInputDeviceInner {
    pub(crate) input: Arc<Mutex<EvdevGamepadManager>>,
    pub(crate) slot: usize,
    pub(crate) owned_info: OwnedDeviceInfo,
}

impl ComClass for GameInputDeviceInner {
    const NAME: &'static str = "IGameInputDevice";
    const IIDS: &'static [Guid] = &[IID_IGAME_INPUT_DEVICE];
}

/// Persistent per-slot `IGameInputDevice` cache preserving COM pointer identity across
/// `RegisterDeviceCallback`, `IGameInputReading::GetDevice`, and `FindDeviceFromId`.
pub(crate) struct DeviceCache {
    entries: Vec<(usize, *mut GameInputDeviceObject)>,
}

// SAFETY: Cached `GameInputDeviceObject` instances hold only immutable device info and thread-safe
// `Arc<Mutex<EvdevGamepadManager>>` and are managed strictly under `Mutex<DeviceCache>`.
unsafe impl Send for DeviceCache {}

impl DeviceCache {
    pub(crate) fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub(crate) fn get_or_create_addref(
        &mut self,
        input: &Arc<Mutex<EvdevGamepadManager>>,
        slot: usize,
        name: &str,
        is_hw: bool,
    ) -> *mut GameInputDeviceObject {
        if let Some(&(_, ptr)) = self.entries.iter().find(|&&(s, _)| s == slot) {
            // SAFETY: Cached device is kept alive by this cache's reference; add caller ref.
            unsafe { com_add_ref(ptr); }
            return ptr;
        }
        let dev = Box::into_raw(ComObject::new_boxed(
            &GAME_INPUT_DEVICE_VTABLE,
            GameInputDeviceInner {
                input: Arc::clone(input),
                slot,
                owned_info: OwnedDeviceInfo::new(slot, name, is_hw),
            },
        ));
        self.entries.push((slot, dev));
        // SAFETY: `dev` has refcount 1 owned by cache; add 1 ref for caller.
        unsafe { com_add_ref(dev); }
        dev
    }

    pub(crate) fn find_by_id_addref(&self, id: &AppLocalDeviceId) -> Option<*mut GameInputDeviceObject> {
        for &(_, dev) in &self.entries {
            // SAFETY: Cached device is live and its `owned_info` is immutable for its lifetime.
            let dev_id = unsafe { (*(*dev).inner.owned_info.info).device_id };
            if dev_id == *id {
                // SAFETY: Cached device is live; grant caller an owned reference.
                unsafe { com_add_ref(dev); }
                return Some(dev);
            }
        }
        None
    }
}

impl Drop for DeviceCache {
    fn drop(&mut self) {
        for (_, dev) in self.entries.drain(..) {
            // SAFETY: Releases the cache's single owned reference to each cached device.
            unsafe { com_release(dev); }
        }
    }
}

/// Payload for [`GameInputReadingObject`].
pub struct GameInputReadingInner {
    pub(crate) input: Arc<Mutex<EvdevGamepadManager>>,
    pub(crate) devices: Arc<Mutex<DeviceCache>>,
    pub(crate) slot: Option<usize>,
    pub(crate) input_kind: u32,
    pub(crate) sequence_number: u64,
    pub(crate) timestamp_us: u64,
    pub(crate) gamepad: Option<GameInputGamepadState>,
    pub(crate) mouse: Option<GameInputMouseState>,
    pub(crate) keys: Vec<GameInputKeyState>,
}

impl ComClass for GameInputReadingInner {
    const NAME: &'static str = "IGameInputReading";
    const IIDS: &'static [Guid] = &[IID_IGAME_INPUT_READING];
}

/// Payload for [`GameInputObject`].
pub struct GameInputInner {
    pub(crate) input: Arc<Mutex<EvdevGamepadManager>>,
    pub(crate) devices: Arc<Mutex<DeviceCache>>,
    pub(crate) history: Mutex<VecDeque<ReadingSnapshot>>,
    pub(crate) device_callbacks: Mutex<Vec<DeviceCallbackReg>>,
}

impl ComClass for GameInputInner {
    const NAME: &'static str = "IGameInput";
    const IIDS: &'static [Guid] = &[IID_IGAME_INPUT];
}

// ---- IGameInputDevice vtable methods ---------------------------------------

unsafe extern "win64" fn dev_get_info(this: *mut GameInputDeviceObject) -> *const GameInputDeviceInfo {
    hle_ffi_guard(ptr::null(), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(ptr::null(), |o| o.inner.owned_info.info.cast_const())
    })
}

unsafe extern "win64" fn dev_get_status(this: *mut GameInputDeviceObject) -> u32 {
    hle_ffi_guard(GAME_INPUT_DEVICE_NO_STATUS, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return GAME_INPUT_DEVICE_NO_STATUS;
        };
        if obj.inner.slot == FALLBACK_VIRTUAL_GAMEPAD_SLOT
            || obj.inner.input.lock().gamepad_state(obj.inner.slot).is_some()
        {
            GAME_INPUT_DEVICE_CONNECTED
                | GAME_INPUT_DEVICE_INPUT_ENABLED
                | GAME_INPUT_DEVICE_OUTPUT_ENABLED
        } else {
            GAME_INPUT_DEVICE_NO_STATUS
        }
    })
}

unsafe extern "win64" fn dev_get_battery(
    _this: *mut GameInputDeviceObject,
    state: *mut GameInputBatteryState,
) {
    hle_ffi_guard((), || {
        let bat = GameInputBatteryState {
            status: GAME_INPUT_BATTERY_NOT_PRESENT,
            ..GameInputBatteryState::default()
        };
        // SAFETY: Checked non-null and aligned by `checked_write`.
        let _ = unsafe { checked_write(state, bat) };
    });
}

unsafe extern "win64" fn dev_set_rumble(
    this: *mut GameInputDeviceObject,
    params: *const GameInputRumbleParams,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let (low, high, lt, rt) = if params.is_null() {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            // SAFETY: Validated non-null and aligned by `checked_ref`.
            let Some(p) = (unsafe { checked_ref(params) }) else {
                return;
            };
            (p.low_frequency, p.high_frequency, p.left_trigger, p.right_trigger)
        };
        let _ = obj.inner.input.lock().set_gamepad_rumble(obj.inner.slot, low, high, lt, rt);
    });
}

unsafe extern "win64" fn stub_not_impl(_: *mut c_void) -> HResult { E_NOTIMPL }
unsafe extern "win64" fn stub_ok(_: *mut c_void) -> HResult { S_OK }
unsafe extern "win64" fn stub_false(_: *mut c_void) -> u8 { 0 }
unsafe extern "win64" fn stub_zero_u32(_: *mut c_void) -> u32 { 0 }
unsafe extern "win64" fn stub_noop(_: *mut c_void) {}

/// Static `extern "win64"` vtable for [`GameInputDeviceObject`] (22 slots).
pub static GAME_INPUT_DEVICE_VTABLE: GameInputDeviceVtable = RawVtable([
    com_query_interface::<GameInputDeviceVtable, GameInputDeviceInner> as VtableSlot,
    com_add_ref::<GameInputDeviceVtable, GameInputDeviceInner> as VtableSlot,
    com_release::<GameInputDeviceVtable, GameInputDeviceInner> as VtableSlot,
    dev_get_info as VtableSlot,      // 3: GetDeviceInfo
    dev_get_status as VtableSlot,    // 4: GetDeviceStatus
    dev_get_battery as VtableSlot,   // 5: GetBatteryState
    stub_not_impl as VtableSlot,     // 6: CreateForceFeedbackEffect
    stub_false as VtableSlot,        // 7: IsForceFeedbackMotorPoweredOn
    stub_noop as VtableSlot,         // 8: SetForceFeedbackMotorGain
    stub_not_impl as VtableSlot,     // 9: SetHapticMotorState
    dev_set_rumble as VtableSlot,    // 10: SetRumbleState
    stub_noop as VtableSlot,         // 11: SetInputSynchronizationState
    stub_noop as VtableSlot,         // 12: SendInputSynchronizationHint
    stub_noop as VtableSlot,         // 13: PowerOff
    stub_not_impl as VtableSlot,     // 14: CreateRawDeviceReport
    stub_not_impl as VtableSlot,     // 15: GetRawDeviceFeature
    stub_not_impl as VtableSlot,     // 16: SetRawDeviceFeature
    stub_not_impl as VtableSlot,     // 17: SendRawDeviceOutput
    stub_not_impl as VtableSlot,     // 18: SendRawDeviceOutputWithResponse
    stub_not_impl as VtableSlot,     // 19: ExecuteRawDeviceIoControl
    stub_false as VtableSlot,        // 20: AcquireExclusiveRawDeviceAccess
    stub_noop as VtableSlot,         // 21: ReleaseExclusiveRawDeviceAccess
]);

// ---- IGameInputReading vtable methods --------------------------------------

unsafe extern "win64" fn reading_get_kind(this: *mut GameInputReadingObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.input_kind)
    })
}

unsafe extern "win64" fn reading_get_seq(this: *mut GameInputReadingObject, _kind: u32) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.sequence_number)
    })
}

unsafe extern "win64" fn reading_get_ts(this: *mut GameInputReadingObject) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.timestamp_us)
    })
}

unsafe extern "win64" fn reading_get_device(
    this: *mut GameInputReadingObject,
    out_dev: *mut *mut c_void,
) {
    hle_ffi_guard((), || {
        if out_dev.is_null() {
            return;
        }
        // SAFETY: Validated non-null by guard above.
        let _ = unsafe { checked_write(out_dev, ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let Some(slot) = obj.inner.slot else {
            return;
        };
        let Some((name, is_hw)) = (if slot == FALLBACK_VIRTUAL_GAMEPAD_SLOT {
            Some(("Virtual Keyboard/Mouse Gamepad".to_string(), false))
        } else {
            obj.inner.input.lock().slot_metadata(slot)
        }) else {
            return;
        };
        let dev = obj
            .inner
            .devices
            .lock()
            .get_or_create_addref(&obj.inner.input, slot, &name, is_hw);
        // SAFETY: `out_dev` was validated non-null and aligned.
        if !unsafe { checked_write(out_dev, dev.cast()) } {
            // SAFETY: Roll back caller reference if write failed.
            unsafe { com_release(dev); }
        }
    });
}

unsafe extern "win64" fn reading_get_axis_count(this: *mut GameInputReadingObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| if o.inner.gamepad.is_some() { 6 } else { 0 })
    })
}

unsafe extern "win64" fn reading_get_axis_state(
    this: *mut GameInputReadingObject,
    count: u32,
    out: *mut f32,
) -> u32 {
    hle_ffi_guard(0, || {
        if count == 0 || out.is_null() {
            return 0;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(gp) = (unsafe { checked_ref(this) }).and_then(|o| o.inner.gamepad) else {
            return 0;
        };
        let axes = controller_axes_from_gamepad(&gp);
        let n = axes.len().min(count as usize);
        for (i, &val) in axes[..n].iter().enumerate() {
            // SAFETY: Caller supplies `out` with `count` `f32` elements.
            if !unsafe { checked_write(out.add(i), val) } {
                return i as u32;
            }
        }
        n as u32
    })
}

unsafe extern "win64" fn reading_get_button_count(this: *mut GameInputReadingObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| if o.inner.gamepad.is_some() { 14 } else { 0 })
    })
}

unsafe extern "win64" fn reading_get_button_state(
    this: *mut GameInputReadingObject,
    count: u32,
    out: *mut u8,
) -> u32 {
    hle_ffi_guard(0, || {
        if count == 0 || out.is_null() {
            return 0;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(gp) = (unsafe { checked_ref(this) }).and_then(|o| o.inner.gamepad) else {
            return 0;
        };
        let buttons = controller_buttons_from_gamepad(&gp);
        let n = buttons.len().min(count as usize);
        for (i, &val) in buttons[..n].iter().enumerate() {
            // SAFETY: Caller supplies `out` with `count` `bool` (`u8`) elements.
            if !unsafe { checked_write(out.add(i), val) } {
                return i as u32;
            }
        }
        n as u32
    })
}

unsafe extern "win64" fn reading_get_key_count(this: *mut GameInputReadingObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.keys.len() as u32)
    })
}

unsafe extern "win64" fn reading_get_key_state(
    this: *mut GameInputReadingObject,
    state_array_count: u32,
    state_array: *mut GameInputKeyState,
) -> u32 {
    hle_ffi_guard(0, || {
        if state_array_count == 0 || state_array.is_null() {
            return 0;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let count = obj.inner.keys.len().min(state_array_count as usize);
        for (i, &k) in obj.inner.keys[..count].iter().enumerate() {
            // SAFETY: Caller supplies `state_array` with `state_array_count` elements.
            if !unsafe { checked_write(state_array.add(i), k) } {
                return i as u32;
            }
        }
        count as u32
    })
}

unsafe extern "win64" fn reading_get_mouse_state(
    this: *mut GameInputReadingObject,
    state: *mut GameInputMouseState,
) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let Some(ms) = obj.inner.mouse else {
            return 0;
        };
        // SAFETY: Validated non-null and aligned by `checked_write`.
        u8::from(unsafe { checked_write(state, ms) })
    })
}

unsafe extern "win64" fn reading_get_gamepad_state(
    this: *mut GameInputReadingObject,
    state: *mut GameInputGamepadState,
) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let Some(gp) = obj.inner.gamepad else {
            return 0;
        };
        // SAFETY: Validated non-null and aligned by `checked_write`.
        u8::from(unsafe { checked_write(state, gp) })
    })
}

unsafe extern "win64" fn reading_get_ui_nav(
    this: *mut GameInputReadingObject,
    state: *mut GameInputUiNavigationState,
) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let Some(gp) = obj.inner.gamepad else {
            return 0;
        };
        let ui = ui_navigation_from_gamepad(&gp);
        // SAFETY: Validated non-null and aligned by `checked_write`.
        u8::from(unsafe { checked_write(state, GameInputUiNavigationState { buttons: ui }) })
    })
}

/// Static `extern "win64"` vtable for [`GameInputReadingObject`] (25 slots).
pub static GAME_INPUT_READING_VTABLE: GameInputReadingVtable = RawVtable([
    com_query_interface::<GameInputReadingVtable, GameInputReadingInner> as VtableSlot,
    com_add_ref::<GameInputReadingVtable, GameInputReadingInner> as VtableSlot,
    com_release::<GameInputReadingVtable, GameInputReadingInner> as VtableSlot,
    reading_get_kind as VtableSlot,          // 3: GetInputKind
    reading_get_seq as VtableSlot,           // 4: GetSequenceNumber
    reading_get_ts as VtableSlot,            // 5: GetTimestamp
    reading_get_device as VtableSlot,        // 6: GetDevice
    stub_false as VtableSlot,                // 7: GetRawReport
    reading_get_axis_count as VtableSlot,    // 8: GetControllerAxisCount
    reading_get_axis_state as VtableSlot,    // 9: GetControllerAxisState
    reading_get_button_count as VtableSlot,  // 10: GetControllerButtonCount
    reading_get_button_state as VtableSlot,  // 11: GetControllerButtonState
    stub_zero_u32 as VtableSlot,             // 12: GetControllerSwitchCount
    stub_zero_u32 as VtableSlot,             // 13: GetControllerSwitchState
    reading_get_key_count as VtableSlot,     // 14: GetKeyCount
    reading_get_key_state as VtableSlot,     // 15: GetKeyState
    reading_get_mouse_state as VtableSlot,   // 16: GetMouseState
    stub_zero_u32 as VtableSlot,             // 17: GetTouchCount
    stub_zero_u32 as VtableSlot,             // 18: GetTouchState
    stub_false as VtableSlot,                // 19: GetMotionState
    stub_false as VtableSlot,                // 20: GetArcadeStickState
    stub_false as VtableSlot,                // 21: GetFlightStickState
    reading_get_gamepad_state as VtableSlot, // 22: GetGamepadState
    stub_false as VtableSlot,                // 23: GetRacingWheelState
    reading_get_ui_nav as VtableSlot,        // 24: GetUiNavigationState
]);

// ---- IGameInput vtable methods ---------------------------------------------

unsafe extern "win64" fn gi_get_current_timestamp(this: *mut GameInputObject) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.input.lock().timestamp_us())
    })
}

/// Polls live hardware/Wayland/scripted input, records any new sequence snapshot into `obj`'s
/// reading history, and returns the resulting [`ReadingSnapshot`].
pub(crate) fn sample_and_record_snapshot(
    obj: &GameInputObject,
    input_kind: u32,
    requested_slot: Option<usize>,
    observe_script_read: bool,
) -> Result<ReadingSnapshot, HResult> {
    let mut mgr = obj.inner.input.lock();
    mgr.poll();
    let (script_btns, script_ry) = mgr.sample_script_overlay(observe_script_read);
    let ts = mgr.timestamp_us();
    let seq = mgr.sequence_number();
    let keys = mgr.pressed_keys();
    let mouse_snap = mgr.mouse_state_snapshot();

    let gamepad_mask = GAME_INPUT_SUPPORTED_GAMEPAD_KINDS | GAME_INPUT_KIND_CONTROLLER;
    let want_gamepad = input_kind == 0 || (input_kind & gamepad_mask) != 0;
    let want_keyboard = (input_kind & GAME_INPUT_KIND_KEYBOARD) != 0;
    let want_mouse = (input_kind & GAME_INPUT_KIND_MOUSE) != 0;

    let slot = requested_slot.or_else(|| mgr.first_connected_slot());
    let gp_state = slot.and_then(|s| {
        if s == FALLBACK_VIRTUAL_GAMEPAD_SLOT { None } else { mgr.gamepad_state(s) }
    });
    let apply_script = |mut gp: GameInputGamepadState| {
        gp.buttons |= script_btns;
        if script_ry != 0.0 {
            gp.right_thumbstick_y = script_ry;
        }
        gp
    };

    let (kind_out, gamepad_out, mouse_out, slot_out) =
        if want_gamepad && let Some(gs) = gp_state {
            (
                GAME_INPUT_SUPPORTED_GAMEPAD_KINDS,
                Some(apply_script(gamepad_state_to_gameinput(&gs))),
                None,
                slot,
            )
        } else if want_gamepad
            && (requested_slot.is_none() || requested_slot == Some(FALLBACK_VIRTUAL_GAMEPAD_SLOT))
        {
            (
                GAME_INPUT_SUPPORTED_GAMEPAD_KINDS,
                Some(apply_script(fallback_gamepad_from_keys(&keys))),
                None,
                Some(FALLBACK_VIRTUAL_GAMEPAD_SLOT),
            )
        } else if requested_slot.is_some() {
            return Err(GAMEINPUT_E_READING_NOT_FOUND);
        } else if want_keyboard && mgr.has_keyboard_activity() {
            (GAME_INPUT_KIND_KEYBOARD, None, None, None)
        } else if want_mouse {
            (GAME_INPUT_KIND_MOUSE, None, Some(mouse_snap), None)
        } else {
            return Err(GAMEINPUT_E_READING_NOT_FOUND);
        };
    drop(mgr);

    let snap = ReadingSnapshot {
        slot: slot_out,
        input_kind: kind_out,
        sequence_number: seq,
        timestamp_us: ts,
        gamepad: gamepad_out,
        mouse: mouse_out,
        keys,
    };
    {
        let mut hist = obj.inner.history.lock();
        let duplicate = hist.back().is_some_and(|last| {
            last.sequence_number == snap.sequence_number
                && last.input_kind == snap.input_kind
                && last.slot == snap.slot
        });
        if !duplicate {
            if hist.len() >= MAX_READING_HISTORY {
                hist.pop_front();
            }
            hist.push_back(snap.clone());
        }
    }
    Ok(snap)
}

unsafe extern "win64" fn gi_get_current_reading(
    this: *mut GameInputObject,
    input_kind: u32,
    device: *mut GameInputDeviceObject,
    out_reading: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_reading.is_null() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null by guard above.
        if !unsafe { checked_write(out_reading, ptr::null_mut()) } {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let requested_slot = match crate::gameinput_history::validate_device_slot(device) {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let snap = match sample_and_record_snapshot(obj, input_kind, requested_slot, true) {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let reading = Box::into_raw(ComObject::new_boxed(
            &GAME_INPUT_READING_VTABLE,
            GameInputReadingInner {
                input: Arc::clone(&obj.inner.input),
                devices: Arc::clone(&obj.inner.devices),
                slot: snap.slot,
                input_kind: snap.input_kind,
                sequence_number: snap.sequence_number,
                timestamp_us: snap.timestamp_us,
                gamepad: snap.gamepad,
                mouse: snap.mouse,
                keys: snap.keys,
            },
        ));
        // SAFETY: `out_reading` was validated non-null and aligned above.
        if !unsafe { checked_write(out_reading, reading.cast()) } {
            // SAFETY: Roll back allocation if write failed.
            unsafe { com_release(reading); }
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn gi_device_not_found(_: *mut c_void) -> HResult { GAMEINPUT_E_DEVICE_NOT_FOUND }

/// Static `extern "win64"` vtable for [`GameInputObject`] (22 slots).
pub static GAME_INPUT_VTABLE: GameInputVtable = RawVtable([
    com_query_interface::<GameInputVtable, GameInputInner> as VtableSlot,
    com_add_ref::<GameInputVtable, GameInputInner> as VtableSlot,
    com_release::<GameInputVtable, GameInputInner> as VtableSlot,
    gi_get_current_timestamp as VtableSlot,    // 3: GetCurrentTimestamp
    gi_get_current_reading as VtableSlot,      // 4: GetCurrentReading
    gi_get_next_reading as VtableSlot,         // 5: GetNextReading
    gi_get_previous_reading as VtableSlot,     // 6: GetPreviousReading
    gi_get_temporal_reading as VtableSlot,     // 7: GetTemporalReading
    stub_not_impl as VtableSlot,               // 8: RegisterReadingCallback
    gi_register_device_callback as VtableSlot, // 9: RegisterDeviceCallback
    stub_not_impl as VtableSlot,               // 10: RegisterGuideButtonCallback
    stub_not_impl as VtableSlot,               // 11: RegisterKeyboardLayoutCallback
    gi_stop_callback as VtableSlot,            // 12: StopCallback
    gi_unregister_callback as VtableSlot,      // 13: UnregisterCallback
    stub_not_impl as VtableSlot,               // 14: CreateDispatcher
    stub_not_impl as VtableSlot,               // 15: CreateAggregateDevice
    gi_find_device_from_id as VtableSlot,      // 16: FindDeviceFromId
    gi_device_not_found as VtableSlot,         // 17: FindDeviceFromObject
    gi_device_not_found as VtableSlot,         // 18: FindDeviceFromPlatformHandle
    gi_device_not_found as VtableSlot,         // 19: FindDeviceFromPlatformString
    stub_ok as VtableSlot,                     // 20: EnableOemDeviceSupport
    stub_noop as VtableSlot,                   // 21: SetFocusPolicy
]);

/// `gameinput!GameInputCreate` (`extern "win64"`, also exported as ordinal `#1`).
///
/// # Safety
/// `game_input` must be null or a valid, writable, 8-byte-aligned output pointer.
pub unsafe extern "win64" fn GameInputCreate(game_input: *mut *mut c_void) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validate non-null/aligned and null-initialize `*game_input` before host lookup.
        if !unsafe { checked_write(game_input, ptr::null_mut()) } {
            return E_POINTER;
        }
        with_active_host(E_FAIL, |host| {
            let obj = Box::into_raw(ComObject::new_boxed(
                &GAME_INPUT_VTABLE,
                GameInputInner {
                    input: Arc::clone(&host.input),
                    devices: Arc::new(Mutex::new(DeviceCache::new())),
                    history: Mutex::new(VecDeque::with_capacity(MAX_READING_HISTORY)),
                    device_callbacks: Mutex::new(Vec::new()),
                },
            ));
            // SAFETY: `game_input` was validated non-null and aligned above.
            if !unsafe { checked_write(game_input, obj.cast()) } {
                // SAFETY: Roll back allocation if write failed.
                unsafe { com_release(obj); }
                return E_POINTER;
            }
            S_OK
        })
    })
}

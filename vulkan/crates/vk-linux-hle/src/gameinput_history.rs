//! `IGameInput` reading history traversal (`GetNextReading`, `GetPreviousReading`,
//! `GetTemporalReading`) and device callback enumeration (`RegisterDeviceCallback`,
//! `StopCallback`, `UnregisterCallback`) (`extern "win64"`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use vk_d3d12x::{ComObject, E_FAIL, E_INVALIDARG, E_POINTER, HResult, S_OK, com_release};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::gameinput_abi::{
    AppLocalDeviceId, GAME_INPUT_DEVICE_CONNECTED, GAME_INPUT_DEVICE_INPUT_ENABLED,
    GAME_INPUT_DEVICE_OUTPUT_ENABLED, GAME_INPUT_KIND_CONTROLLER, GAME_INPUT_KIND_GAMEPAD,
    GAME_INPUT_KIND_UI_NAVIGATION, GAMEINPUT_E_DEVICE_NOT_FOUND, GAMEINPUT_E_READING_NOT_FOUND,
    GameInputGamepadState, GameInputKeyState, GameInputMouseState,
};
use crate::gameinput_com::{
    DeviceCache, FALLBACK_VIRTUAL_GAMEPAD_SLOT, GAME_INPUT_DEVICE_VTABLE,
    GAME_INPUT_READING_VTABLE, GAME_INPUT_SUPPORTED_GAMEPAD_KINDS, GameInputDeviceObject,
    GameInputDeviceVtable, GameInputObject, GameInputReadingInner, GameInputReadingObject,
    GameInputReadingVtable, sample_and_record_snapshot,
};
use crate::gameinput_evdev::EvdevGamepadManager;

/// Maximum readings retained per [`GameInputObject`] for `GetNextReading`/`GetPreviousReading`.
pub(crate) const MAX_READING_HISTORY: usize = 64;

/// Guest `GameInputDeviceCallback` signature (`extern "win64"`).
pub type GameInputDeviceCallback = unsafe extern "win64" fn(
    callback_token: u64,
    context: *mut c_void,
    device: *mut c_void,
    timestamp: u64,
    current_status: u32,
    previous_status: u32,
);

#[derive(Clone)]
pub(crate) struct ReadingSnapshot {
    pub(crate) slot: Option<usize>,
    pub(crate) input_kind: u32,
    pub(crate) sequence_number: u64,
    pub(crate) timestamp_us: u64,
    pub(crate) gamepad: Option<GameInputGamepadState>,
    pub(crate) mouse: Option<GameInputMouseState>,
    pub(crate) keys: Vec<GameInputKeyState>,
}

pub(crate) struct DeviceCallbackReg {
    pub(crate) token: u64,
}

static NEXT_GI_CALLBACK_TOKEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn validate_device_slot(
    device: *mut GameInputDeviceObject,
) -> Result<Option<usize>, HResult> {
    if device.is_null() {
        return Ok(None);
    }
    let vtbl_slot = device.cast::<*const GameInputDeviceVtable>();
    if !vtbl_slot.is_aligned() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Non-null, pointer-aligned COM object starts with its vtable pointer; verify provenance.
    let vtbl = unsafe { *vtbl_slot };
    if !ptr::eq(vtbl, &GAME_INPUT_DEVICE_VTABLE) {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Vtable matched `&GAME_INPUT_DEVICE_VTABLE`; `checked_ref` checks alignment.
    let Some(dev) = (unsafe { checked_ref(device) }) else {
        return Err(E_INVALIDARG);
    };
    Ok(Some(dev.inner.slot))
}

fn spawn_reading_from_snapshot(
    input: &Arc<Mutex<EvdevGamepadManager>>,
    devices: &Arc<Mutex<DeviceCache>>,
    snap: &ReadingSnapshot,
    out_reading: *mut *mut c_void,
) -> HResult {
    let reading = Box::into_raw(ComObject::new_boxed(
        &GAME_INPUT_READING_VTABLE,
        GameInputReadingInner {
            input: Arc::clone(input),
            devices: Arc::clone(devices),
            slot: snap.slot,
            input_kind: snap.input_kind,
            sequence_number: snap.sequence_number,
            timestamp_us: snap.timestamp_us,
            gamepad: snap.gamepad,
            mouse: snap.mouse,
            keys: snap.keys.clone(),
        },
    ));
    // SAFETY: `out_reading` was validated non-null and aligned by caller.
    if !unsafe { checked_write(out_reading, reading.cast()) } {
        // SAFETY: Roll back allocation if write failed.
        unsafe { com_release(reading); }
        return E_POINTER;
    }
    S_OK
}

fn gi_relative_reading(
    this: *mut GameInputObject,
    reference: *mut GameInputReadingObject,
    input_kind: u32,
    device: *mut GameInputDeviceObject,
    out_reading: *mut *mut c_void,
    forward: bool,
) -> HResult {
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
    if reference.is_null() {
        return E_INVALIDARG;
    }
    let ref_vtbl_slot = reference.cast::<*const GameInputReadingVtable>();
    if !ref_vtbl_slot.is_aligned() {
        return E_INVALIDARG;
    }
    // SAFETY: Verify reading COM vtable provenance before forming `&GameInputReadingObject`.
    if !ptr::eq(unsafe { *ref_vtbl_slot }, &GAME_INPUT_READING_VTABLE) {
        return E_INVALIDARG;
    }
    // SAFETY: Vtable provenance verified above.
    let Some(ref_obj) = (unsafe { checked_ref(reference) }) else {
        return E_INVALIDARG;
    };
    let dev_slot = match validate_device_slot(device) {
        Ok(s) => s,
        Err(hr) => return hr,
    };
    let filter_slot = dev_slot;
    let ref_seq = ref_obj.inner.sequence_number;
    if forward {
        // Poll live hardware/Wayland/scripted input so `GetNextReading` loops observe new events
        // even when the caller does not re-issue `GetCurrentReading`.
        let _ = sample_and_record_snapshot(obj, input_kind, filter_slot, true);
    }
    let hist = obj.inner.history.lock();
    let matches = |snap: &&ReadingSnapshot| {
        (input_kind == 0 || (snap.input_kind & input_kind) != 0)
            && (filter_slot.is_none() || snap.slot == filter_slot)
    };
    let found = if forward {
        hist.iter().filter(|s| s.sequence_number > ref_seq).find(matches)
    } else {
        hist.iter().rev().filter(|s| s.sequence_number < ref_seq).find(matches)
    };
    let Some(snap) = found.cloned() else {
        return GAMEINPUT_E_READING_NOT_FOUND;
    };
    drop(hist);
    spawn_reading_from_snapshot(&obj.inner.input, &obj.inner.devices, &snap, out_reading)
}

pub(crate) unsafe extern "win64" fn gi_get_next_reading(
    this: *mut GameInputObject,
    reference: *mut GameInputReadingObject,
    input_kind: u32,
    device: *mut GameInputDeviceObject,
    out_reading: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        gi_relative_reading(this, reference, input_kind, device, out_reading, true)
    })
}

pub(crate) unsafe extern "win64" fn gi_get_previous_reading(
    this: *mut GameInputObject,
    reference: *mut GameInputReadingObject,
    input_kind: u32,
    device: *mut GameInputDeviceObject,
    out_reading: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        gi_relative_reading(this, reference, input_kind, device, out_reading, false)
    })
}

pub(crate) unsafe extern "win64" fn gi_get_temporal_reading(
    this: *mut GameInputObject,
    timestamp: u64,
    device: *mut GameInputDeviceObject,
    out_reading: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_reading.is_null() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null above.
        if !unsafe { checked_write(out_reading, ptr::null_mut()) } {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let dev_slot = match validate_device_slot(device) {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let _ = sample_and_record_snapshot(obj, GAME_INPUT_SUPPORTED_GAMEPAD_KINDS, dev_slot, false);
        let hist = obj.inner.history.lock();
        let found = hist
            .iter()
            .rev()
            .find(|s| s.timestamp_us <= timestamp && (dev_slot.is_none() || s.slot == dev_slot))
            .cloned();
        drop(hist);
        let Some(snap) = found else {
            return GAMEINPUT_E_READING_NOT_FOUND;
        };
        spawn_reading_from_snapshot(&obj.inner.input, &obj.inner.devices, &snap, out_reading)
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn gi_register_device_callback(
    this: *mut GameInputObject,
    device: *mut GameInputDeviceObject,
    input_kind: u32,
    status_filter: u32,
    enumeration_kind: u32,
    context: *mut c_void,
    callback: Option<GameInputDeviceCallback>,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let filter_slot = match validate_device_slot(device) {
            Ok(s) => s,
            Err(hr) => return hr,
        };
        let token = NEXT_GI_CALLBACK_TOKEN.fetch_add(1, Ordering::Relaxed);
        obj.inner.device_callbacks.lock().push(DeviceCallbackReg { token });
        if !out_token.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(out_token, token) };
        }
        let want_connected =
            enumeration_kind != 0 && (status_filter & GAME_INPUT_DEVICE_CONNECTED) != 0;
        let gamepad_mask = GAME_INPUT_KIND_GAMEPAD
            | GAME_INPUT_KIND_UI_NAVIGATION
            | GAME_INPUT_KIND_CONTROLLER
            | GAME_INPUT_SUPPORTED_GAMEPAD_KINDS;
        let want_gamepad = input_kind == 0 || (input_kind & gamepad_mask) != 0;
        if want_connected && want_gamepad {
            let (ts, connected): (u64, Vec<(usize, String, bool)>) = {
                let mgr = obj.inner.input.lock();
                let ts = mgr.timestamp_us();
                let mut list = Vec::new();
                for s in 0..4usize {
                    if filter_slot.is_some_and(|fs| fs != s) {
                        continue;
                    }
                    if let Some((name, is_hw)) = mgr.slot_metadata(s) {
                        list.push((s, name, is_hw));
                    }
                }
                if list.is_empty()
                    && (filter_slot.is_none()
                        || filter_slot == Some(FALLBACK_VIRTUAL_GAMEPAD_SLOT))
                {
                    list.push((
                        FALLBACK_VIRTUAL_GAMEPAD_SLOT,
                        "Virtual Keyboard/Mouse Gamepad".to_string(),
                        false,
                    ));
                }
                (ts, list)
            };
            let connected_status = GAME_INPUT_DEVICE_CONNECTED
                | GAME_INPUT_DEVICE_INPUT_ENABLED
                | GAME_INPUT_DEVICE_OUTPUT_ENABLED;
            for (slot, name, is_hw) in connected {
                let dev = obj
                    .inner
                    .devices
                    .lock()
                    .get_or_create_addref(&obj.inner.input, slot, &name, is_hw);
                // SAFETY: Guest registered a valid `extern "win64"` device callback + context.
                unsafe { cb(token, context, dev.cast(), ts, connected_status, 0) };
                // SAFETY: Release temporary reference owned by enumeration dispatch.
                unsafe { com_release(dev) };
            }
        }
        S_OK
    })
}

pub(crate) unsafe extern "win64" fn gi_find_device_from_id(
    this: *mut GameInputObject,
    value: *const AppLocalDeviceId,
    out_device: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_device.is_null() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null above.
        if !unsafe { checked_write(out_device, ptr::null_mut()) } {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(target_id)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(value) })
        else {
            return E_INVALIDARG;
        };
        // Ensure at least currently connected / fallback devices exist in cache before lookup.
        let active_devices: Vec<(usize, String, bool)> = {
            let mgr = obj.inner.input.lock();
            let mut list = Vec::new();
            for s in 0..4usize {
                if let Some((name, is_hw)) = mgr.slot_metadata(s) {
                    list.push((s, name, is_hw));
                }
            }
            if list.is_empty() {
                list.push((
                    FALLBACK_VIRTUAL_GAMEPAD_SLOT,
                    "Virtual Keyboard/Mouse Gamepad".to_string(),
                    false,
                ));
            }
            list
        };
        let mut cache = obj.inner.devices.lock();
        for (slot, name, is_hw) in active_devices {
            let dev = cache.get_or_create_addref(&obj.inner.input, slot, &name, is_hw);
            // SAFETY: Release temporary reference; cache retains its persistent reference.
            unsafe { com_release(dev); }
        }
        let Some(found) = cache.find_by_id_addref(target_id) else {
            return GAMEINPUT_E_DEVICE_NOT_FOUND;
        };
        drop(cache);
        // SAFETY: `out_device` validated non-null and aligned above.
        if !unsafe { checked_write(out_device, found.cast()) } {
            // SAFETY: Roll back caller ref on write failure.
            unsafe { com_release(found); }
            return E_POINTER;
        }
        S_OK
    })
}

pub(crate) unsafe extern "win64" fn gi_stop_callback(this: *mut GameInputObject, token: u64) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.device_callbacks.lock().retain(|r| r.token != token);
        }
    });
}

pub(crate) unsafe extern "win64" fn gi_unregister_callback(
    this: *mut GameInputObject,
    token: u64,
    _timeout_us: u64,
) -> u8 {
    hle_ffi_guard(1, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.device_callbacks.lock().retain(|r| r.token != token);
        }
        1
    })
}

//! Clean-room `IXAudio2SubmixVoice` (19-slot vtable) and `IXAudio2EngineCallback` (3-slot vtable)
//! support for [`crate::xaudio2`] (`extern "win64"`).

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, HResult, RawVtable, S_OK, VtableSlot};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::threads::enter_host_frame;
use crate::xaudio2_abi::{XAudio2EngineShared, XAudio2VoiceDetails};

/// Win64 `IXAudio2EngineCallback` vtable layout (3 `extern "win64"` slots; no `IUnknown`).
#[repr(C)]
pub struct XAudio2EngineCallbackVtable {
    pub on_processing_pass_start: unsafe extern "win64" fn(*mut c_void),
    pub on_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    pub on_critical_error: unsafe extern "win64" fn(*mut c_void, HResult),
}

/// Win64 `XAUDIO2_SEND_DESCRIPTOR` (`#[repr(C, packed(1))]`, 12 bytes).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug)]
pub struct XAudio2SendDescriptor {
    pub flags: u32,
    pub p_output_voice: *mut c_void,
}

/// Win64 `XAUDIO2_VOICE_SENDS` (`#[repr(C, packed(1))]`, 12 bytes).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug)]
pub struct XAudio2VoiceSends {
    pub send_count: u32,
    pub p_sends: *const XAudio2SendDescriptor,
}

const _: () = {
    assert!(std::mem::size_of::<XAudio2SendDescriptor>() == 12);
    assert!(std::mem::size_of::<XAudio2VoiceSends>() == 12);
};

/// Mutable state of an `IXAudio2SubmixVoice` tracked by [`XAudio2EngineShared`].
pub(crate) struct SubmixVoiceState {
    pub obj_addr: usize,
    pub channels: u32,
    pub sample_rate: u32,
    pub volume: f32,
    pub destroyed: bool,
}

/// Vtable for `IXAudio2MasteringVoice` (20 slots; does NOT inherit `IUnknown`).
pub type MasteringVoiceVtable = RawVtable<20>;

/// COM object for `IXAudio2MasteringVoice` (freed via `DestroyVoice` at slot 18).
#[repr(C)]
pub struct MasteringVoiceObject {
    pub vtable: &'static MasteringVoiceVtable,
    pub(crate) engine: Arc<XAudio2EngineShared>,
    pub(crate) channels: u32,
    pub(crate) sample_rate: u32,
}

unsafe extern "win64" fn mv_get_details(
    this: *mut MasteringVoiceObject,
    details: *mut XAudio2VoiceDetails,
) {
    hle_ffi_guard((), || {
        if details.is_null() {
            return;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let d = XAudio2VoiceDetails {
                creation_flags: 0,
                active_flags: 0,
                input_channels: obj.channels,
                input_sample_rate: obj.sample_rate,
            };
            // SAFETY: `details` is non-null; `write_unaligned` honors `packed(1)`.
            unsafe { ptr::write_unaligned(details, d); }
        }
    });
}

unsafe extern "win64" fn mv_set_volume(
    this: *mut MasteringVoiceObject,
    volume: f32,
    _op_set: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !volume.is_finite() {
            return E_INVALIDARG;
        }
        obj.engine.inner.lock().master_volume = volume.clamp(0.0, 16.0);
        S_OK
    })
}

unsafe extern "win64" fn mv_get_volume(this: *mut MasteringVoiceObject, p_vol: *mut f32) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let v = obj.engine.inner.lock().master_volume;
            // SAFETY: Validated non-null and aligned by `checked_write`.
            let _ = unsafe { checked_write(p_vol, v) };
        }
    });
}

pub(crate) unsafe extern "win64" fn mv_destroy_voice(this: *mut MasteringVoiceObject) {
    hle_ffi_guard((), || {
        if !this.is_null() && this.is_aligned() {
            // SAFETY: Allocated via `Box::into_raw` in `CreateMasteringVoice`; freed once here.
            unsafe { drop(Box::from_raw(this)); }
        }
    });
}

unsafe extern "win64" fn mv_get_channel_mask(
    _this: *mut MasteringVoiceObject,
    p_mask: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT = 0x3`; validated by `checked_write`.
        if unsafe { checked_write(p_mask, 0x3u32) } { S_OK } else { E_POINTER }
    })
}

/// Static `extern "win64"` vtable for [`MasteringVoiceObject`] (20 slots).
pub static MASTERING_VOICE_VTABLE: MasteringVoiceVtable = RawVtable([
    mv_get_details as VtableSlot,      // 0: GetVoiceDetails
    submix_ok as VtableSlot,           // 1: SetOutputVoices
    submix_ok as VtableSlot,           // 2: SetEffectChain
    submix_ok as VtableSlot,           // 3: EnableEffect
    submix_ok as VtableSlot,           // 4: DisableEffect
    submix_noop as VtableSlot,         // 5: GetEffectState
    submix_ok as VtableSlot,           // 6: SetEffectParameters
    submix_ok as VtableSlot,           // 7: GetEffectParameters
    submix_ok as VtableSlot,           // 8: SetFilterParameters
    submix_noop as VtableSlot,         // 9: GetFilterParameters
    submix_ok as VtableSlot,           // 10: SetOutputFilterParameters
    submix_noop as VtableSlot,         // 11: GetOutputFilterParameters
    mv_set_volume as VtableSlot,       // 12: SetVolume
    mv_get_volume as VtableSlot,       // 13: GetVolume
    submix_ok as VtableSlot,           // 14: SetChannelVolumes
    submix_noop as VtableSlot,         // 15: GetChannelVolumes
    submix_ok as VtableSlot,           // 16: SetOutputMatrix
    submix_noop as VtableSlot,         // 17: GetOutputMatrix
    mv_destroy_voice as VtableSlot,    // 18: DestroyVoice
    mv_get_channel_mask as VtableSlot, // 19: GetChannelMask
]);

/// Vtable for `IXAudio2SubmixVoice` (19 slots matching `IXAudio2Voice`; no `IUnknown`).
pub type SubmixVoiceVtable = RawVtable<19>;

/// COM object for `IXAudio2SubmixVoice` (freed via `DestroyVoice` at slot 18).
#[repr(C)]
pub struct SubmixVoiceObject {
    pub vtable: &'static SubmixVoiceVtable,
    pub(crate) engine: Arc<XAudio2EngineShared>,
    pub(crate) state: Arc<Mutex<SubmixVoiceState>>,
}

unsafe extern "win64" fn submix_ok(_: *mut c_void) -> HResult {
    S_OK
}

unsafe extern "win64" fn submix_noop(_: *mut c_void) {}

unsafe extern "win64" fn submix_get_details(
    this: *mut SubmixVoiceObject,
    details: *mut XAudio2VoiceDetails,
) {
    hle_ffi_guard((), || {
        if details.is_null() {
            return;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let st = obj.state.lock();
            let d = XAudio2VoiceDetails {
                creation_flags: 0,
                active_flags: 0,
                input_channels: st.channels,
                input_sample_rate: st.sample_rate,
            };
            // SAFETY: `details` is non-null; `write_unaligned` honors `packed(1)`.
            unsafe {
                ptr::write_unaligned(details, d);
            }
        }
    });
}

unsafe extern "win64" fn submix_set_volume(
    this: *mut SubmixVoiceObject,
    volume: f32,
    _op_set: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !volume.is_finite() {
            return E_INVALIDARG;
        }
        obj.state.lock().volume = volume.clamp(-16.0, 16.0);
        S_OK
    })
}

unsafe extern "win64" fn submix_get_volume(this: *mut SubmixVoiceObject, p_vol: *mut f32) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let v = obj.state.lock().volume;
            // SAFETY: Validated non-null and aligned by `checked_write`.
            let _ = unsafe { checked_write(p_vol, v) };
        }
    });
}

unsafe extern "win64" fn submix_destroy_voice(this: *mut SubmixVoiceObject) {
    hle_ffi_guard((), || {
        if !this.is_null() && this.is_aligned() {
            // SAFETY: Allocated via `Box::into_raw` in `CreateSubmixVoice`; freed once here.
            let boxed = unsafe { Box::from_raw(this) };
            boxed.state.lock().destroyed = true;
            boxed
                .engine
                .inner
                .lock()
                .submix_voices
                .retain(|s| !Arc::ptr_eq(s, &boxed.state));
        }
    });
}

/// Destroys a submix voice pointer directly (rollback helper on out-pointer write failure).
///
/// # Safety
/// `voice` must have been allocated via `Box::into_raw` in `CreateSubmixVoice`.
pub(crate) unsafe fn destroy_submix_voice_raw(voice: *mut SubmixVoiceObject) {
    // SAFETY: Caller passes an owned `SubmixVoiceObject` allocation.
    unsafe {
        submix_destroy_voice(voice);
    }
}

/// Static `extern "win64"` vtable for [`SubmixVoiceObject`] (19 slots).
pub static SUBMIX_VOICE_VTABLE: SubmixVoiceVtable = RawVtable([
    submix_get_details as VtableSlot,   // 0: GetVoiceDetails
    submix_ok as VtableSlot,            // 1: SetOutputVoices
    submix_ok as VtableSlot,            // 2: SetEffectChain
    submix_ok as VtableSlot,            // 3: EnableEffect
    submix_ok as VtableSlot,            // 4: DisableEffect
    submix_noop as VtableSlot,          // 5: GetEffectState
    submix_ok as VtableSlot,            // 6: SetEffectParameters
    submix_ok as VtableSlot,            // 7: GetEffectParameters
    submix_ok as VtableSlot,            // 8: SetFilterParameters
    submix_noop as VtableSlot,          // 9: GetFilterParameters
    submix_ok as VtableSlot,            // 10: SetOutputFilterParameters
    submix_noop as VtableSlot,          // 11: GetOutputFilterParameters
    submix_set_volume as VtableSlot,    // 12: SetVolume
    submix_get_volume as VtableSlot,    // 13: GetVolume
    submix_ok as VtableSlot,            // 14: SetChannelVolumes
    submix_noop as VtableSlot,          // 15: GetChannelVolumes
    submix_ok as VtableSlot,            // 16: SetOutputMatrix
    submix_noop as VtableSlot,          // 17: GetOutputMatrix
    submix_destroy_voice as VtableSlot, // 18: DestroyVoice
]);

/// Resolves the first matching submix voice target from an optional `XAUDIO2_VOICE_SENDS` list.
pub(crate) fn resolve_submix_target(
    engine: &XAudio2EngineShared,
    p_send_list: *const c_void,
) -> Option<Arc<Mutex<SubmixVoiceState>>> {
    if p_send_list.is_null() {
        return None;
    }
    // SAFETY: Caller supplies a readable `XAUDIO2_VOICE_SENDS` (`packed(1)`).
    let list = unsafe { ptr::read_unaligned(p_send_list.cast::<XAudio2VoiceSends>()) };
    let count = (list.send_count as usize).min(64);
    if count == 0 || list.p_sends.is_null() {
        return None;
    }
    let eng = engine.inner.lock();
    for i in 0..count {
        // SAFETY: `p_sends` is non-null and holds `send_count` packed `XAudio2SendDescriptor`s.
        let desc = unsafe { ptr::read_unaligned(list.p_sends.add(i)) };
        let target_addr = desc.p_output_voice as usize;
        if target_addr == 0 {
            continue;
        }
        if let Some(sub) = eng
            .submix_voices
            .iter()
            .find(|s| {
                let g = s.lock();
                !g.destroyed && g.obj_addr == target_addr
            })
            .cloned()
        {
            return Some(sub);
        }
    }
    None
}

/// Invokes `OnProcessingPassStart` (`start == true`) or `OnProcessingPassEnd` (`start == false`)
/// on a snapshotted slice of `IXAudio2EngineCallback` pointers strictly outside all engine locks.
pub(crate) fn dispatch_engine_callbacks(callbacks: &[usize], start: bool) {
    if callbacks.is_empty() {
        return;
    }
    let _host_frame = enter_host_frame();
    for &cb_addr in callbacks {
        if cb_addr == 0 {
            continue;
        }
        hle_ffi_guard((), || {
            let obj = cb_addr as *mut c_void;
            // SAFETY: Validated non-null and pointer-aligned by `checked_ref`.
            let Some(&vtbl_ptr) =
                (unsafe { checked_ref(obj as *const *const XAudio2EngineCallbackVtable) })
            else {
                return;
            };
            // SAFETY: Validated non-null and aligned by `checked_ref`.
            let Some(vtbl) = (unsafe { checked_ref(vtbl_ptr) }) else {
                return;
            };
            if start {
                // SAFETY: Invoking guest `extern "win64"` `OnProcessingPassStart` outside locks.
                unsafe { (vtbl.on_processing_pass_start)(obj) };
            } else {
                // SAFETY: Invoking guest `extern "win64"` `OnProcessingPassEnd` outside locks.
                unsafe { (vtbl.on_processing_pass_end)(obj) };
            }
        });
    }
}

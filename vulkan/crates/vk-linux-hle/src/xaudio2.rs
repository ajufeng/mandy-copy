//! Clean-room 100% `extern "win64"` `XAudio2` 2.9 (`xaudio2_9.dll`, `xaudio2_9redist.dll`) COM
//! shim (`XAudio2Create`, `IXAudio2`, `IXAudio2MasteringVoice`, `IXAudio2SourceVoice`) bridged
//! into the lock-free [`crate::pipewire_audio::PipeWireAudioSink`] ring buffer.

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, RawVtable, S_OK,
    VtableSlot, com_add_ref, com_query_interface, com_release,
};
use vk_os_pal::AudioSink;

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::gameinput_abi::E_NOTIMPL;
use crate::host_state::{HleHostState, with_active_host};
pub use crate::xaudio2_abi::{
    IID_IXAUDIO2, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_OPUS,
    KSDATAFORMAT_SUBTYPE_PCM, KSDATAFORMAT_SUBTYPE_XMA2, WAVE_FORMAT_EXTENSIBLE,
    WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_OPUS, WAVE_FORMAT_PCM, WAVE_FORMAT_XMA2, WaveFormatEx,
    WaveFormatExtensible, XAUDIO2_DEFAULT_CHANNELS, XAUDIO2_DEFAULT_SAMPLERATE,
    XAUDIO2_E_INVALID_CALL, XAUDIO2_END_OF_STREAM, XAUDIO2_LOOP_INFINITE,
    XAUDIO2_MAX_BUFFER_BYTES, XAUDIO2_MAX_QUEUED_BUFFERS, XAudio2Buffer, XAudio2EngineShared,
    XAudio2PerformanceData, XAudio2VoiceCallbackVtable, XAudio2VoiceDetails, XAudio2VoiceState,
    Xma2WaveFormatEx,
};
use crate::xaudio2_abi::{
    QueuedBuffer, QueuedVoiceCallback, SampleEncoding, SourceVoiceState, VoiceCallbackEvent,
    VoiceCallbackGate, decode_buffer_to_stereo, dispatch_voice_callbacks, parse_wave_format,
};

/// Drives software mixing for every live `IXAudio2` engine registered on `host`.
pub fn mix_host_xaudio2_frames(host: &HleHostState, frames: usize) -> usize {
    let engines = {
        let mut list = host.xaudio2_engines.lock();
        list.retain(|w| w.strong_count() > 0);
        list.iter().filter_map(std::sync::Weak::upgrade).collect::<Vec<_>>()
    };
    engines.iter().map(|eng| eng.mix_frames(frames)).sum()
}

/// Vtable for `IXAudio2` (13 slots).
pub type XAudio2Vtable = RawVtable<13>;
/// COM object for `IXAudio2`.
pub type XAudio2Object = ComObject<XAudio2Vtable, XAudio2Inner>;

/// Payload of [`XAudio2Object`].
pub struct XAudio2Inner {
    pub engine: Arc<XAudio2EngineShared>,
}

impl ComClass for XAudio2Inner {
    const NAME: &'static str = "IXAudio2";
    const IIDS: &'static [Guid] = &[IID_IXAUDIO2];
}

/// Vtable for `IXAudio2MasteringVoice` (20 slots; does NOT inherit `IUnknown`).
pub type MasteringVoiceVtable = RawVtable<20>;

/// COM object for `IXAudio2MasteringVoice` (freed via `DestroyVoice` at slot 18).
#[repr(C)]
pub struct MasteringVoiceObject {
    pub vtable: &'static MasteringVoiceVtable,
    engine: Arc<XAudio2EngineShared>,
    channels: u32,
    sample_rate: u32,
}

/// Vtable for `IXAudio2SourceVoice` (29 slots; does NOT inherit `IUnknown`).
pub type SourceVoiceVtable = RawVtable<29>;

/// COM object for `IXAudio2SourceVoice` (freed via `DestroyVoice` at slot 18).
#[repr(C)]
pub struct SourceVoiceObject {
    pub vtable: &'static SourceVoiceVtable,
    engine: Arc<XAudio2EngineShared>,
    state: Arc<Mutex<SourceVoiceState>>,
}

unsafe extern "win64" fn voice_ok(_: *mut c_void) -> HResult { S_OK }
unsafe extern "win64" fn voice_noop(_: *mut c_void) {}

// ---- MasteringVoice vtable methods -----------------------------------------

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

unsafe extern "win64" fn mv_destroy_voice(this: *mut MasteringVoiceObject) {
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
    voice_ok as VtableSlot,            // 1: SetOutputVoices
    voice_ok as VtableSlot,            // 2: SetEffectChain
    voice_ok as VtableSlot,            // 3: EnableEffect
    voice_ok as VtableSlot,            // 4: DisableEffect
    voice_noop as VtableSlot,          // 5: GetEffectState
    voice_ok as VtableSlot,            // 6: SetEffectParameters
    voice_ok as VtableSlot,            // 7: GetEffectParameters
    voice_ok as VtableSlot,            // 8: SetFilterParameters
    voice_noop as VtableSlot,          // 9: GetFilterParameters
    voice_ok as VtableSlot,            // 10: SetOutputFilterParameters
    voice_noop as VtableSlot,          // 11: GetOutputFilterParameters
    mv_set_volume as VtableSlot,       // 12: SetVolume
    mv_get_volume as VtableSlot,       // 13: GetVolume
    voice_ok as VtableSlot,            // 14: SetChannelVolumes
    voice_noop as VtableSlot,          // 15: GetChannelVolumes
    voice_ok as VtableSlot,            // 16: SetOutputMatrix
    voice_noop as VtableSlot,          // 17: GetOutputMatrix
    mv_destroy_voice as VtableSlot,    // 18: DestroyVoice
    mv_get_channel_mask as VtableSlot, // 19: GetChannelMask
]);

// ---- SourceVoice vtable methods --------------------------------------------

unsafe extern "win64" fn sv_get_details(
    this: *mut SourceVoiceObject,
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
                input_channels: u32::from(st.fmt.channels),
                input_sample_rate: st.fmt.sample_rate,
            };
            // SAFETY: `details` is non-null; `write_unaligned` honors `packed(1)`.
            unsafe { ptr::write_unaligned(details, d); }
        }
    });
}

unsafe extern "win64" fn sv_set_volume(
    this: *mut SourceVoiceObject,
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

unsafe extern "win64" fn sv_get_volume(this: *mut SourceVoiceObject, p_vol: *mut f32) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let v = obj.state.lock().volume;
            // SAFETY: Validated non-null and aligned by `checked_write`.
            let _ = unsafe { checked_write(p_vol, v) };
        }
    });
}

unsafe extern "win64" fn sv_destroy_voice(this: *mut SourceVoiceObject) {
    hle_ffi_guard((), || {
        if !this.is_null() && this.is_aligned() {
            // SAFETY: Allocated via `Box::into_raw` in `CreateSourceVoice`; freed once here.
            let boxed = unsafe { Box::from_raw(this) };
            let gate = {
                let mut st = boxed.state.lock();
                st.destroyed = true;
                Arc::clone(&st.callback_gate)
            };
            boxed.engine.inner.lock().voices.retain(|v| !Arc::ptr_eq(v, &boxed.state));
            // Wait for any in-flight mixer callback for this voice to finish (deadlock-free if
            // called from inside this voice's own callback).
            gate.mark_destroyed_and_wait(crate::host_state::current_tid_u32());
        }
    });
}

unsafe extern "win64" fn sv_start(this: *mut SourceVoiceObject, _flags: u32, _op_set: u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.state.lock().playing = true;
        S_OK
    })
}

unsafe extern "win64" fn sv_stop(this: *mut SourceVoiceObject, _flags: u32, _op_set: u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.state.lock().playing = false;
        S_OK
    })
}

unsafe extern "win64" fn sv_submit_source_buffer(
    this: *mut SourceVoiceObject,
    p_buffer: *const XAudio2Buffer,
    _p_wma: *const c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if p_buffer.is_null() {
            return E_POINTER;
        }
        // SAFETY: `p_buffer` is non-null; `read_unaligned` honors `packed(1)`.
        let desc = unsafe { ptr::read_unaligned(p_buffer) };
        let (audio_bytes, p_data) = (desc.audio_bytes, desc.p_audio_data);
        if audio_bytes == 0 || audio_bytes > XAUDIO2_MAX_BUFFER_BYTES || p_data.is_null() {
            return XAUDIO2_E_INVALID_CALL;
        }
        let mut st = obj.state.lock();
        if st.queue.len() >= XAUDIO2_MAX_QUEUED_BUFFERS {
            return XAUDIO2_E_INVALID_CALL;
        }
        // SAFETY: Caller supplies `p_data` readable for `audio_bytes` bytes.
        let raw = unsafe { std::slice::from_raw_parts(p_data, audio_bytes as usize) };
        let frames = decode_buffer_to_stereo(raw, st.fmt);
        let total = frames.len();
        if total == 0 {
            return XAUDIO2_E_INVALID_CALL;
        }
        let play_begin = desc.play_begin as usize;
        if play_begin >= total {
            return XAUDIO2_E_INVALID_CALL;
        }
        let play_end = if desc.play_length == 0 {
            total
        } else {
            let Some(end) = play_begin.checked_add(desc.play_length as usize) else {
                return XAUDIO2_E_INVALID_CALL;
            };
            if end > total || end <= play_begin {
                return XAUDIO2_E_INVALID_CALL;
            }
            end
        };
        let (loop_begin, loop_end, loops_remaining) = if desc.loop_count > 0 {
            let lb = desc.loop_begin as usize;
            if lb >= play_end {
                return XAUDIO2_E_INVALID_CALL;
            }
            let le = if desc.loop_length == 0 {
                play_end
            } else {
                let Some(end) = lb.checked_add(desc.loop_length as usize) else {
                    return XAUDIO2_E_INVALID_CALL;
                };
                if end > play_end || end <= lb {
                    return XAUDIO2_E_INVALID_CALL;
                }
                end
            };
            (lb, le, desc.loop_count)
        } else {
            (play_begin, play_end, 0)
        };
        st.queue.push_back(QueuedBuffer {
            frames,
            cursor: play_begin as f64,
            end_frame: play_end,
            loop_begin,
            loop_end,
            loops_remaining,
            context: desc.p_context as usize,
            flags: desc.flags,
            started_notified: false,
        });
        S_OK
    })
}

unsafe extern "win64" fn sv_flush_source_buffers(this: *mut SourceVoiceObject) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let events: Vec<QueuedVoiceCallback> = {
            let mut st = obj.state.lock();
            let cb = st.callback_ptr;
            let gate = Arc::clone(&st.callback_gate);
            st.queue
                .drain(..)
                .filter_map(|b| {
                    (cb != 0).then(|| QueuedVoiceCallback {
                        gate: Arc::clone(&gate),
                        event: VoiceCallbackEvent::BufferEnd { cb, ctx: b.context },
                    })
                })
                .collect()
        };
        dispatch_voice_callbacks(&events);
        S_OK
    })
}

unsafe extern "win64" fn sv_exit_loop(this: *mut SourceVoiceObject, _op_set: u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if let Some(buf) = obj.state.lock().queue.front_mut() {
            buf.loops_remaining = 0;
        }
        S_OK
    })
}

unsafe extern "win64" fn sv_get_state(
    this: *mut SourceVoiceObject,
    p_state: *mut XAudio2VoiceState,
    _flags: u32,
) {
    hle_ffi_guard((), || {
        if p_state.is_null() {
            return;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let st = obj.state.lock();
            let out = XAudio2VoiceState {
                p_current_buffer_context: st
                    .queue
                    .front()
                    .map_or(ptr::null_mut(), |b| b.context as *mut c_void),
                buffers_queued: st.queue.len() as u32,
                samples_played: st.samples_played,
            };
            // SAFETY: `p_state` is non-null; `write_unaligned` honors `packed(1)`.
            unsafe { ptr::write_unaligned(p_state, out); }
        }
    });
}

unsafe extern "win64" fn sv_set_freq_ratio(
    this: *mut SourceVoiceObject,
    ratio: f32,
    _op_set: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !ratio.is_finite() || ratio <= 0.0 {
            return E_INVALIDARG;
        }
        let mut st = obj.state.lock();
        st.frequency_ratio = ratio.min(st.max_frequency_ratio);
        S_OK
    })
}

unsafe extern "win64" fn sv_get_freq_ratio(this: *mut SourceVoiceObject, p_ratio: *mut f32) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let r = obj.state.lock().frequency_ratio;
            // SAFETY: Validated non-null and aligned by `checked_write`.
            let _ = unsafe { checked_write(p_ratio, r) };
        }
    });
}

unsafe extern "win64" fn sv_set_sample_rate(this: *mut SourceVoiceObject, new_rate: u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !(8_000..=384_000).contains(&new_rate) {
            return E_INVALIDARG;
        }
        obj.state.lock().fmt.sample_rate = new_rate;
        S_OK
    })
}

/// Static `extern "win64"` vtable for [`SourceVoiceObject`] (29 slots).
pub static SOURCE_VOICE_VTABLE: SourceVoiceVtable = RawVtable([
    sv_get_details as VtableSlot,          // 0: GetVoiceDetails
    voice_ok as VtableSlot,                // 1: SetOutputVoices
    voice_ok as VtableSlot,                // 2: SetEffectChain
    voice_ok as VtableSlot,                // 3: EnableEffect
    voice_ok as VtableSlot,                // 4: DisableEffect
    voice_noop as VtableSlot,              // 5: GetEffectState
    voice_ok as VtableSlot,                // 6: SetEffectParameters
    voice_ok as VtableSlot,                // 7: GetEffectParameters
    voice_ok as VtableSlot,                // 8: SetFilterParameters
    voice_noop as VtableSlot,              // 9: GetFilterParameters
    voice_ok as VtableSlot,                // 10: SetOutputFilterParameters
    voice_noop as VtableSlot,              // 11: GetOutputFilterParameters
    sv_set_volume as VtableSlot,           // 12: SetVolume
    sv_get_volume as VtableSlot,           // 13: GetVolume
    voice_ok as VtableSlot,                // 14: SetChannelVolumes
    voice_noop as VtableSlot,              // 15: GetChannelVolumes
    voice_ok as VtableSlot,                // 16: SetOutputMatrix
    voice_noop as VtableSlot,              // 17: GetOutputMatrix
    sv_destroy_voice as VtableSlot,        // 18: DestroyVoice
    sv_start as VtableSlot,                // 19: Start
    sv_stop as VtableSlot,                 // 20: Stop
    sv_submit_source_buffer as VtableSlot, // 21: SubmitSourceBuffer
    sv_flush_source_buffers as VtableSlot, // 22: FlushSourceBuffers
    voice_ok as VtableSlot,                // 23: Discontinuity
    sv_exit_loop as VtableSlot,            // 24: ExitLoop
    sv_get_state as VtableSlot,            // 25: GetState
    sv_set_freq_ratio as VtableSlot,       // 26: SetFrequencyRatio
    sv_get_freq_ratio as VtableSlot,       // 27: GetFrequencyRatio
    sv_set_sample_rate as VtableSlot,      // 28: SetSourceSampleRate
]);

// ---- IXAudio2 vtable methods -----------------------------------------------

unsafe extern "win64" fn xa2_create_source_voice(
    this: *mut XAudio2Object,
    pp_source_voice: *mut *mut c_void,
    p_source_format: *const WaveFormatEx,
    _flags: u32,
    max_frequency_ratio: f32,
    p_callback: *mut c_void,
    _p_send_list: *const c_void,
    _p_effect_chain: *const c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_write`.
        if !unsafe { checked_write(pp_source_voice, ptr::null_mut()) } {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(fmt) = parse_wave_format(p_source_format) else {
            return E_INVALIDARG;
        };
        let max_ratio = if max_frequency_ratio.is_finite() && max_frequency_ratio > 0.0 {
            max_frequency_ratio.clamp(1.0, 1024.0)
        } else {
            2.0
        };
        let state = Arc::new(Mutex::new(SourceVoiceState {
            fmt,
            playing: false,
            volume: 1.0,
            frequency_ratio: 1.0,
            max_frequency_ratio: max_ratio,
            samples_played: 0,
            queue: VecDeque::new(),
            callback_ptr: p_callback as usize,
            callback_gate: VoiceCallbackGate::new(),
            destroyed: false,
        }));
        obj.inner.engine.inner.lock().voices.push(Arc::clone(&state));
        let voice = Box::into_raw(Box::new(SourceVoiceObject {
            vtable: &SOURCE_VOICE_VTABLE,
            engine: Arc::clone(&obj.inner.engine),
            state,
        }));
        // SAFETY: `pp_source_voice` was validated non-null and aligned above.
        if !unsafe { checked_write(pp_source_voice, voice.cast()) } {
            // SAFETY: Roll back allocation on write failure.
            unsafe { sv_destroy_voice(voice); }
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn xa2_create_submix_voice(
    _this: *mut XAudio2Object,
    pp_submix_voice: *mut *mut c_void,
    _input_channels: u32,
    _input_sample_rate: u32,
    _flags: u32,
    _processing_stage: u32,
    _p_send_list: *const c_void,
    _p_effect_chain: *const c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Null-initialize `*pp_submix_voice` when non-null and aligned before failing.
        if !unsafe { checked_write(pp_submix_voice, ptr::null_mut()) } {
            return E_POINTER;
        }
        E_NOTIMPL
    })
}

unsafe extern "win64" fn xa2_create_mastering_voice(
    this: *mut XAudio2Object,
    pp_mastering_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    _flags: u32,
    _device_id: *const u16,
    _p_effect_chain: *const c_void,
    _stream_category: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_write`.
        if !unsafe { checked_write(pp_mastering_voice, ptr::null_mut()) } {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let sink_fmt = obj.inner.engine.sink.lock().format();
        let channels = if input_channels == XAUDIO2_DEFAULT_CHANNELS {
            u32::from(sink_fmt.channels.clamp(1, 8))
        } else {
            input_channels.min(8)
        };
        let rate = if input_sample_rate == XAUDIO2_DEFAULT_SAMPLERATE {
            sink_fmt.sample_rate_hz.clamp(8_000, 384_000)
        } else {
            input_sample_rate.clamp(8_000, 384_000)
        };
        {
            let mut eng = obj.inner.engine.inner.lock();
            eng.master_channels = channels;
            eng.master_sample_rate = rate;
        }
        let _ = obj.inner.engine.sink.lock().start();
        let mv = Box::into_raw(Box::new(MasteringVoiceObject {
            vtable: &MASTERING_VOICE_VTABLE,
            engine: Arc::clone(&obj.inner.engine),
            channels,
            sample_rate: rate,
        }));
        // SAFETY: `pp_mastering_voice` was validated non-null and aligned above.
        if !unsafe { checked_write(pp_mastering_voice, mv.cast()) } {
            // SAFETY: Roll back allocation on write failure.
            unsafe { mv_destroy_voice(mv); }
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn xa2_start_engine(this: *mut XAudio2Object) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.inner.engine.inner.lock().running = true;
        let _ = obj.inner.engine.sink.lock().start();
        S_OK
    })
}

unsafe extern "win64" fn xa2_stop_engine(this: *mut XAudio2Object) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.engine.inner.lock().running = false;
            let _ = obj.inner.engine.sink.lock().stop();
        }
    });
}

unsafe extern "win64" fn xa2_get_perf_data(
    this: *mut XAudio2Object,
    p_perf: *mut XAudio2PerformanceData,
) {
    hle_ffi_guard((), || {
        if p_perf.is_null() {
            return;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let eng = obj.inner.engine.inner.lock();
            let total = eng.voices.len() as u32;
            let mut active = 0u32;
            let mut active_xma = 0u32;
            for v in &eng.voices {
                let st = v.lock();
                if st.playing {
                    active += 1;
                    if matches!(st.fmt.encoding, SampleEncoding::Xma2 { .. }) {
                        active_xma += 1;
                    }
                }
            }
            let data = XAudio2PerformanceData {
                active_source_voice_count: active,
                total_source_voice_count: total,
                active_xma_source_voices: active_xma,
                active_xma_streams: active_xma,
                ..XAudio2PerformanceData::default()
            };
            // SAFETY: `p_perf` is non-null; `write_unaligned` honors `packed(1)`.
            unsafe { ptr::write_unaligned(p_perf, data); }
        }
    });
}

/// Static `extern "win64"` vtable for [`XAudio2Object`] (13 slots).
pub static XAUDIO2_VTABLE: XAudio2Vtable = RawVtable([
    com_query_interface::<XAudio2Vtable, XAudio2Inner> as VtableSlot,
    com_add_ref::<XAudio2Vtable, XAudio2Inner> as VtableSlot,
    com_release::<XAudio2Vtable, XAudio2Inner> as VtableSlot,
    voice_ok as VtableSlot,                   // 3: RegisterForCallbacks
    voice_noop as VtableSlot,                 // 4: UnregisterForCallbacks
    xa2_create_source_voice as VtableSlot,    // 5: CreateSourceVoice
    xa2_create_submix_voice as VtableSlot,    // 6: CreateSubmixVoice
    xa2_create_mastering_voice as VtableSlot, // 7: CreateMasteringVoice
    xa2_start_engine as VtableSlot,           // 8: StartEngine
    xa2_stop_engine as VtableSlot,            // 9: StopEngine
    voice_ok as VtableSlot,                   // 10: CommitChanges
    xa2_get_perf_data as VtableSlot,          // 11: GetPerformanceData
    voice_noop as VtableSlot,                 // 12: SetDebugConfiguration
]);

/// `xaudio2_9!XAudio2Create` (`extern "win64"`, also exported as ordinal `#1`).
///
/// # Safety
/// `pp_xaudio2` must be null or a valid, writable, 8-byte-aligned output pointer.
pub unsafe extern "win64" fn XAudio2Create(
    pp_xaudio2: *mut *mut c_void,
    _flags: u32,
    _processor: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validate non-null/aligned and null-initialize `*pp_xaudio2` before host lookup.
        if !unsafe { checked_write(pp_xaudio2, ptr::null_mut()) } {
            return E_POINTER;
        }
        with_active_host(E_FAIL, |host| {
            let engine = XAudio2EngineShared::new(Arc::clone(&host.audio_sink));
            host.xaudio2_engines.lock().push(Arc::downgrade(&engine));
            let obj = Box::into_raw(ComObject::new_boxed(&XAUDIO2_VTABLE, XAudio2Inner { engine }));
            // SAFETY: `pp_xaudio2` was validated non-null and aligned above.
            if !unsafe { checked_write(pp_xaudio2, obj.cast()) } {
                // SAFETY: Roll back allocation on write failure.
                unsafe { com_release(obj); }
                return E_POINTER;
            }
            S_OK
        })
    })
}

/// `xaudio2_9!XAudio2CreateWithVersionInfo` (`extern "win64"`).
///
/// # Safety
/// `pp_xaudio2` must be null or a valid, writable, 8-byte-aligned output pointer.
pub unsafe extern "win64" fn XAudio2CreateWithVersionInfo(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    processor: u32,
    _version: u32,
) -> HResult {
    // SAFETY: Forwards validated arguments directly to `XAudio2Create`.
    unsafe { XAudio2Create(pp_xaudio2, flags, processor) }
}

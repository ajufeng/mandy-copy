//! Clean-room Win64 `XAudio2` 2.9 ABI structures, GUIDs, constants, and software PCM decoder /
//! linear resampler / stereo mixer feeding [`crate::pipewire_audio::PipeWireAudioSink`].

use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::ptr;
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};
use vk_d3d12x::{Guid, HResult};
use vk_os_pal::AudioSink;

use crate::abi::{checked_ref, hle_ffi_guard};
use crate::host_state::current_tid_u32;
use crate::pipewire_audio::PipeWireAudioSink;
use crate::threads::enter_host_frame;
pub use crate::xaudio2_codecs::{
    KSDATAFORMAT_SUBTYPE_OPUS, KSDATAFORMAT_SUBTYPE_XMA2, WAVE_FORMAT_OPUS, WAVE_FORMAT_OPUS_ALT,
    WAVE_FORMAT_XMA2, XMA2_PACKET_BYTES, XMA2_SAMPLES_PER_FRAME, Xma2WaveFormatEx,
};
use crate::xaudio2_codecs::{decode_opus_to_stereo, decode_xma2_to_stereo};

/// `IXAudio2` 2.9 COM interface GUID (`{2B02E3CF-2E0B-4EC3-BE45-1B2A3FE7210D}`).
pub const IID_IXAUDIO2: Guid = Guid {
    data1: 0x2B02_E3CF,
    data2: 0x2E0B,
    data3: 0x4EC3,
    data4: [0xBE, 0x45, 0x1B, 0x2A, 0x3F, 0xE7, 0x21, 0x0D],
};

/// `KSDATAFORMAT_SUBTYPE_PCM`.
pub const KSDATAFORMAT_SUBTYPE_PCM: Guid = Guid {
    data1: 0x0000_0001,
    data2: 0x0000,
    data3: 0x0010,
    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
};
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT`.
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid {
    data1: 0x0000_0003,
    data2: 0x0000,
    data3: 0x0010,
    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
};

pub const WAVE_FORMAT_PCM: u16 = 0x0001;
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

pub const XAUDIO2_E_INVALID_CALL: HResult = 0x8896_0001u32 as i32;
pub const XAUDIO2_END_OF_STREAM: u32 = 0x0040;
pub const XAUDIO2_LOOP_INFINITE: u32 = 255;
pub const XAUDIO2_DEFAULT_CHANNELS: u32 = 0;
pub const XAUDIO2_DEFAULT_SAMPLERATE: u32 = 0;
pub const XAUDIO2_MAX_BUFFER_BYTES: u32 = 64 * 1024 * 1024;
pub const XAUDIO2_MAX_QUEUED_BUFFERS: usize = 64;

/// Win64 `WAVEFORMATEX` (18 bytes, packed(1)).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaveFormatEx {
    pub w_format_tag: u16,
    pub n_channels: u16,
    pub n_samples_per_sec: u32,
    pub n_avg_bytes_per_sec: u32,
    pub n_block_align: u16,
    pub w_bits_per_sample: u16,
    pub cb_size: u16,
}

/// Win64 `WAVEFORMATEXTENSIBLE` (40 bytes, packed(1)).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug)]
pub struct WaveFormatExtensible {
    pub format: WaveFormatEx,
    pub w_valid_bits_per_sample: u16,
    pub dw_channel_mask: u32,
    pub sub_format: Guid,
}

/// Win64 `XAUDIO2_BUFFER` (44 bytes, packed(1)).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug)]
pub struct XAudio2Buffer {
    pub flags: u32,
    pub audio_bytes: u32,
    pub p_audio_data: *const u8,
    pub play_begin: u32,
    pub play_length: u32,
    pub loop_begin: u32,
    pub loop_length: u32,
    pub loop_count: u32,
    pub p_context: *mut c_void,
}

impl Default for XAudio2Buffer {
    fn default() -> Self {
        Self {
            flags: 0,
            audio_bytes: 0,
            p_audio_data: ptr::null(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ptr::null_mut(),
        }
    }
}

/// Win64 `XAUDIO2_VOICE_STATE` (20 bytes, packed(1)).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug)]
pub struct XAudio2VoiceState {
    pub p_current_buffer_context: *mut c_void,
    pub buffers_queued: u32,
    pub samples_played: u64,
}

impl Default for XAudio2VoiceState {
    fn default() -> Self {
        Self {
            p_current_buffer_context: ptr::null_mut(),
            buffers_queued: 0,
            samples_played: 0,
        }
    }
}

/// Win64 `XAUDIO2_VOICE_DETAILS` (16 bytes, packed(1)).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XAudio2VoiceDetails {
    pub creation_flags: u32,
    pub active_flags: u32,
    pub input_channels: u32,
    pub input_sample_rate: u32,
}

/// Win64 `XAUDIO2_PERFORMANCE_DATA` (64 bytes, packed(1)).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug, Default)]
pub struct XAudio2PerformanceData {
    pub audio_cycles_since_last_query: u64,
    pub total_cycles_since_last_query: u64,
    pub minimum_cycles_per_quantum: u32,
    pub maximum_cycles_per_quantum: u32,
    pub memory_usage_in_bytes: u32,
    pub current_latency_in_samples: u32,
    pub glitches_since_engine_started: u32,
    pub active_source_voice_count: u32,
    pub total_source_voice_count: u32,
    pub active_submix_voice_count: u32,
    pub active_resampler_count: u32,
    pub active_matrix_mix_count: u32,
    pub active_xma_source_voices: u32,
    pub active_xma_streams: u32,
}

const _: () = {
    assert!(size_of::<WaveFormatEx>() == 18);
    assert!(offset_of!(WaveFormatEx, cb_size) == 16);
    assert!(size_of::<WaveFormatExtensible>() == 40);
    assert!(size_of::<XAudio2Buffer>() == 44);
    assert!(offset_of!(XAudio2Buffer, p_audio_data) == 8);
    assert!(offset_of!(XAudio2Buffer, play_begin) == 16);
    assert!(offset_of!(XAudio2Buffer, loop_count) == 32);
    assert!(offset_of!(XAudio2Buffer, p_context) == 36);
    assert!(size_of::<XAudio2VoiceState>() == 20);
    assert!(offset_of!(XAudio2VoiceState, buffers_queued) == 8);
    assert!(offset_of!(XAudio2VoiceState, samples_played) == 12);
    assert!(size_of::<XAudio2VoiceDetails>() == 16);
    assert!(align_of::<XAudio2VoiceDetails>() == 1);
    assert!(size_of::<XAudio2PerformanceData>() == 64);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SampleEncoding {
    PcmU8,
    PcmI16,
    PcmI32,
    IeeeF32,
    Xma2 { samples_encoded: u32 },
    Opus,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceFormat {
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    pub encoding: SampleEncoding,
}

pub(crate) fn parse_wave_format(p_fmt: *const WaveFormatEx) -> Option<SourceFormat> {
    if p_fmt.is_null() {
        return None;
    }
    // SAFETY: Caller provides a valid `WAVEFORMATEX`; unaligned read honors `packed(1)`.
    let wfx = unsafe { ptr::read_unaligned(p_fmt) };
    let (tag, channels, rate, bits) =
        (wfx.w_format_tag, wfx.n_channels, wfx.n_samples_per_sec, wfx.w_bits_per_sample);
    if channels == 0 || channels > 8 || !(8_000..=384_000).contains(&rate) {
        return None;
    }
    match tag {
        WAVE_FORMAT_XMA2 => {
            let samples_encoded = if wfx.cb_size >= 34 {
                // SAFETY: `cb_size >= 34` indicates a full 52-byte `XMA2WAVEFORMATEX` header.
                let xma2 = unsafe { ptr::read_unaligned(p_fmt.cast::<Xma2WaveFormatEx>()) };
                xma2.samples_encoded
            } else {
                0
            };
            return Some(SourceFormat {
                channels,
                sample_rate: rate,
                bits_per_sample: if bits == 0 { 16 } else { bits },
                encoding: SampleEncoding::Xma2 { samples_encoded },
            });
        }
        WAVE_FORMAT_OPUS | WAVE_FORMAT_OPUS_ALT => {
            return Some(SourceFormat {
                channels,
                sample_rate: rate,
                bits_per_sample: if bits == 0 { 16 } else { bits },
                encoding: SampleEncoding::Opus,
            });
        }
        _ => {}
    }
    let is_float = match tag {
        WAVE_FORMAT_PCM => false,
        WAVE_FORMAT_IEEE_FLOAT => true,
        WAVE_FORMAT_EXTENSIBLE if wfx.cb_size >= 22 => {
            // SAFETY: `cb_size >= 22` indicates a full `WAVEFORMATEXTENSIBLE` header.
            let ext = unsafe { ptr::read_unaligned(p_fmt.cast::<WaveFormatExtensible>()) };
            let sub = ext.sub_format;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                true
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM {
                false
            } else if sub == KSDATAFORMAT_SUBTYPE_XMA2 {
                return Some(SourceFormat {
                    channels,
                    sample_rate: rate,
                    bits_per_sample: if bits == 0 { 16 } else { bits },
                    encoding: SampleEncoding::Xma2 { samples_encoded: 0 },
                });
            } else if sub == KSDATAFORMAT_SUBTYPE_OPUS {
                return Some(SourceFormat {
                    channels,
                    sample_rate: rate,
                    bits_per_sample: if bits == 0 { 16 } else { bits },
                    encoding: SampleEncoding::Opus,
                });
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let encoding = match (is_float, bits) {
        (false, 8) => SampleEncoding::PcmU8,
        (false, 16) => SampleEncoding::PcmI16,
        (false, 32) => SampleEncoding::PcmI32,
        (true, 32) => SampleEncoding::IeeeF32,
        _ => return None,
    };
    Some(SourceFormat {
        channels,
        sample_rate: rate,
        bits_per_sample: bits,
        encoding,
    })
}

pub(crate) fn decode_buffer_to_stereo(
    bytes: &[u8],
    fmt: SourceFormat,
    opus_decoder: &mut Option<opus_pure::OpusDecoder>,
) -> Vec<[f32; 2]> {
    match fmt.encoding {
        SampleEncoding::Xma2 { samples_encoded } => {
            return decode_xma2_to_stereo(bytes, fmt.channels, samples_encoded);
        }
        SampleEncoding::Opus => {
            return decode_opus_to_stereo(bytes, fmt.channels, fmt.sample_rate, opus_decoder);
        }
        _ => {}
    }
    let bps = usize::from(fmt.bits_per_sample / 8);
    let ch = usize::from(fmt.channels);
    let frame_bytes = bps * ch;
    if frame_bytes == 0 {
        return Vec::new();
    }
    let n_frames = bytes.len() / frame_bytes;
    let mut out = Vec::with_capacity(n_frames);
    let read_sample = |off: usize| -> f32 {
        match fmt.encoding {
            SampleEncoding::PcmU8 => (f32::from(bytes[off]) - 128.0) / 128.0,
            SampleEncoding::PcmI16 => {
                f32::from(i16::from_le_bytes([bytes[off], bytes[off + 1]])) / 32768.0
            }
            SampleEncoding::PcmI32 => {
                let v = i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                (f64::from(v) / 2_147_483_648.0) as f32
            }
            SampleEncoding::IeeeF32 => {
                let v = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                if v.is_finite() { v } else { 0.0 }
            }
            SampleEncoding::Xma2 { .. } | SampleEncoding::Opus => 0.0,
        }
    };
    for f in 0..n_frames {
        let base = f * frame_bytes;
        let l = read_sample(base);
        let r = if ch >= 2 { read_sample(base + bps) } else { l };
        out.push([l, r]);
    }
    out
}

/// Win64 `IXAudio2VoiceCallback` vtable layout (7 `extern "win64"` slots; no `IUnknown`).
#[repr(C)]
pub struct XAudio2VoiceCallbackVtable {
    pub on_voice_processing_pass_start: unsafe extern "win64" fn(*mut c_void, u32),
    pub on_voice_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    pub on_stream_end: unsafe extern "win64" fn(*mut c_void),
    pub on_buffer_start: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    pub on_buffer_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    pub on_loop_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    pub on_voice_error: unsafe extern "win64" fn(*mut c_void, *mut c_void, HResult),
}

struct VoiceGateState {
    destroyed: bool,
    active_tids: Vec<u32>,
}

/// Synchronizes `IXAudio2SourceVoice::DestroyVoice` with in-flight `IXAudio2VoiceCallback`
/// dispatch on the mixer thread so destroyed voices cannot fire callbacks after `DestroyVoice`
/// returns (while remaining deadlock-free across overlapping threads or self-destroy).
pub(crate) struct VoiceCallbackGate {
    state: Mutex<VoiceGateState>,
    cv: Condvar,
}

impl VoiceCallbackGate {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(VoiceGateState {
                destroyed: false,
                active_tids: Vec::new(),
            }),
            cv: Condvar::new(),
        })
    }

    fn try_enter(self: &Arc<Self>, tid: u32) -> Option<VoiceCallbackGuard> {
        let mut st = self.state.lock();
        if st.destroyed {
            return None;
        }
        st.active_tids.push(tid);
        Some(VoiceCallbackGuard {
            gate: Arc::clone(self),
            tid,
        })
    }

    pub(crate) fn mark_destroyed_and_wait(&self, tid: u32) {
        let mut st = self.state.lock();
        st.destroyed = true;
        while st.active_tids.iter().any(|&t| t != tid) {
            self.cv.wait(&mut st);
        }
    }
}

struct VoiceCallbackGuard {
    gate: Arc<VoiceCallbackGate>,
    tid: u32,
}

impl Drop for VoiceCallbackGuard {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock();
        if let Some(pos) = st.active_tids.iter().rposition(|&t| t == self.tid) {
            st.active_tids.swap_remove(pos);
        }
        self.gate.cv.notify_all();
    }
}

#[derive(Clone)]
pub(crate) struct QueuedVoiceCallback {
    pub gate: Arc<VoiceCallbackGate>,
    pub event: VoiceCallbackEvent,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum VoiceCallbackEvent {
    ProcessingPassStart { cb: usize, bytes_required: u32 },
    ProcessingPassEnd { cb: usize },
    BufferStart { cb: usize, ctx: usize },
    LoopEnd { cb: usize, ctx: usize },
    BufferEnd { cb: usize, ctx: usize },
    StreamEnd { cb: usize },
}

/// Invokes a batch of deferred `IXAudio2VoiceCallback` notifications strictly outside all voice
/// mutexes and inside a [`crate::threads::HostFrameGuard`] + [`hle_ffi_guard`].
pub(crate) fn dispatch_voice_callbacks(events: &[QueuedVoiceCallback]) {
    if events.is_empty() {
        return;
    }
    let _host_frame = enter_host_frame();
    let tid = current_tid_u32();
    for item in events {
        let Some(_cb_guard) = item.gate.try_enter(tid) else {
            continue;
        };
        let ev = item.event;
        hle_ffi_guard((), || {
            let cb_addr = match ev {
                VoiceCallbackEvent::ProcessingPassStart { cb, .. }
                | VoiceCallbackEvent::ProcessingPassEnd { cb }
                | VoiceCallbackEvent::BufferStart { cb, .. }
                | VoiceCallbackEvent::LoopEnd { cb, .. }
                | VoiceCallbackEvent::BufferEnd { cb, .. }
                | VoiceCallbackEvent::StreamEnd { cb } => cb,
            };
            if cb_addr == 0 {
                return;
            }
            let obj = cb_addr as *mut c_void;
            // SAFETY: Validated non-null and pointer-aligned by `checked_ref`.
            let Some(&vtbl_ptr) =
                (unsafe { checked_ref(obj as *const *const XAudio2VoiceCallbackVtable) })
            else {
                return;
            };
            // SAFETY: Validated non-null and aligned by `checked_ref`.
            let Some(vtbl) = (unsafe { checked_ref(vtbl_ptr) }) else {
                return;
            };
            match ev {
                VoiceCallbackEvent::ProcessingPassStart { bytes_required, .. } => {
                    // SAFETY: Invoking guest `extern "win64"` `OnVoiceProcessingPassStart` outside locks.
                    unsafe { (vtbl.on_voice_processing_pass_start)(obj, bytes_required) };
                }
                VoiceCallbackEvent::ProcessingPassEnd { .. } => {
                    // SAFETY: Invoking guest `extern "win64"` `OnVoiceProcessingPassEnd` outside locks.
                    unsafe { (vtbl.on_voice_processing_pass_end)(obj) };
                }
                VoiceCallbackEvent::BufferStart { ctx, .. } => {
                    // SAFETY: Invoking guest `extern "win64"` `OnBufferStart` outside locks.
                    unsafe { (vtbl.on_buffer_start)(obj, ctx as *mut c_void) };
                }
                VoiceCallbackEvent::LoopEnd { ctx, .. } => {
                    // SAFETY: Invoking guest `extern "win64"` `OnLoopEnd` outside locks.
                    unsafe { (vtbl.on_loop_end)(obj, ctx as *mut c_void) };
                }
                VoiceCallbackEvent::BufferEnd { ctx, .. } => {
                    // SAFETY: Invoking guest `extern "win64"` `OnBufferEnd` outside locks.
                    unsafe { (vtbl.on_buffer_end)(obj, ctx as *mut c_void) };
                }
                VoiceCallbackEvent::StreamEnd { .. } => {
                    // SAFETY: Invoking guest `extern "win64"` `OnStreamEnd` outside locks.
                    unsafe { (vtbl.on_stream_end)(obj) };
                }
            }
        });
    }
}

pub(crate) struct QueuedBuffer {
    pub frames: Vec<[f32; 2]>,
    pub cursor: f64,
    pub end_frame: usize,
    pub loop_begin: usize,
    pub loop_end: usize,
    pub loops_remaining: u32,
    pub context: usize,
    pub flags: u32,
    pub started_notified: bool,
}

pub(crate) struct SourceVoiceState {
    pub fmt: SourceFormat,
    pub playing: bool,
    pub volume: f32,
    pub frequency_ratio: f32,
    pub max_frequency_ratio: f32,
    pub samples_played: u64,
    pub queue: VecDeque<QueuedBuffer>,
    pub opus_decoder: Option<opus_pure::OpusDecoder>,
    pub callback_ptr: usize,
    pub callback_gate: Arc<VoiceCallbackGate>,
    pub submix_target: Option<Arc<Mutex<crate::xaudio2_submix::SubmixVoiceState>>>,
    pub destroyed: bool,
}

impl SourceVoiceState {
    pub(crate) fn mix_into(
        &mut self,
        accum: &mut [[f32; 2]],
        master_rate: u32,
        master_vol: f32,
        cb_events: &mut Vec<QueuedVoiceCallback>,
    ) {
        if !self.playing || self.destroyed || self.queue.is_empty() {
            return;
        }
        let cb = self.callback_ptr;
        let gate = &self.callback_gate;
        let submix_vol = self.submix_target.as_ref().map_or(1.0, |s| {
            let g = s.lock();
            if g.destroyed { 1.0 } else { g.volume }
        });
        let gain = self.volume * submix_vol * master_vol;
        let step = (f64::from(self.fmt.sample_rate) * f64::from(self.frequency_ratio))
            / f64::from(master_rate.max(1));

        for dst in accum.iter_mut() {
            let buf = loop {
                match self.queue.front_mut() {
                    Some(b) if !b.frames.is_empty() && b.cursor < b.end_frame as f64 => {
                        if !b.started_notified {
                            b.started_notified = true;
                            if cb != 0 {
                                cb_events.push(QueuedVoiceCallback {
                                    gate: Arc::clone(gate),
                                    event: VoiceCallbackEvent::BufferStart {
                                        cb,
                                        ctx: b.context,
                                    },
                                });
                            }
                        }
                        break b;
                    }
                    Some(_) => {
                        if let Some(done) = self.queue.pop_front()
                            && cb != 0
                        {
                            cb_events.push(QueuedVoiceCallback {
                                gate: Arc::clone(gate),
                                event: VoiceCallbackEvent::BufferEnd {
                                    cb,
                                    ctx: done.context,
                                },
                            });
                            if (done.flags & XAUDIO2_END_OF_STREAM) != 0 {
                                cb_events.push(QueuedVoiceCallback {
                                    gate: Arc::clone(gate),
                                    event: VoiceCallbackEvent::StreamEnd { cb },
                                });
                            }
                        }
                    }
                    None => return,
                }
            };
            let idx0 = (buf.cursor as usize).min(buf.frames.len() - 1);
            let idx1 = (idx0 + 1).min(buf.frames.len() - 1);
            let frac = (buf.cursor - (idx0 as f64)) as f32;
            let (s0, s1) = (buf.frames[idx0], buf.frames[idx1]);
            dst[0] += (s0[0] + (s1[0] - s0[0]) * frac) * gain;
            dst[1] += (s0[1] + (s1[1] - s0[1]) * frac) * gain;

            let prev_int = buf.cursor as u64;
            buf.cursor += step;
            let new_int = buf.cursor as u64;
            self.samples_played = self.samples_played.saturating_add(new_int.saturating_sub(prev_int));

            if buf.loops_remaining > 0 && buf.cursor >= buf.loop_end as f64 {
                buf.cursor = buf.loop_begin as f64;
                if buf.loops_remaining != XAUDIO2_LOOP_INFINITE {
                    buf.loops_remaining -= 1;
                }
                if cb != 0 {
                    cb_events.push(QueuedVoiceCallback {
                        gate: Arc::clone(gate),
                        event: VoiceCallbackEvent::LoopEnd {
                            cb,
                            ctx: buf.context,
                        },
                    });
                }
            } else if buf.cursor >= buf.end_frame as f64
                && let Some(done) = self.queue.pop_front()
                && cb != 0
            {
                cb_events.push(QueuedVoiceCallback {
                    gate: Arc::clone(gate),
                    event: VoiceCallbackEvent::BufferEnd {
                        cb,
                        ctx: done.context,
                    },
                });
                if (done.flags & XAUDIO2_END_OF_STREAM) != 0 {
                    cb_events.push(QueuedVoiceCallback {
                        gate: Arc::clone(gate),
                        event: VoiceCallbackEvent::StreamEnd { cb },
                    });
                }
            }
        }
    }
}

pub(crate) struct EngineInner {
    pub running: bool,
    pub master_volume: f32,
    pub master_channels: u32,
    pub master_sample_rate: u32,
    pub voices: Vec<Arc<Mutex<SourceVoiceState>>>,
    pub submix_voices: Vec<Arc<Mutex<crate::xaudio2_submix::SubmixVoiceState>>>,
    pub engine_callbacks: Vec<usize>,
}

/// Shared mixing engine backing one `IXAudio2` instance and its voices.
pub struct XAudio2EngineShared {
    pub(crate) sink: Arc<Mutex<PipeWireAudioSink>>,
    pub(crate) inner: Mutex<EngineInner>,
}

impl XAudio2EngineShared {
    pub(crate) fn new(sink: Arc<Mutex<PipeWireAudioSink>>) -> Arc<Self> {
        let fmt = sink.lock().format();
        Arc::new(Self {
            sink,
            inner: Mutex::new(EngineInner {
                running: true,
                master_volume: 1.0,
                master_channels: u32::from(fmt.channels.max(2)),
                master_sample_rate: fmt.sample_rate_hz.clamp(8_000, 384_000),
                voices: Vec::new(),
                submix_voices: Vec::new(),
                engine_callbacks: Vec::new(),
            }),
        })
    }

    /// Software-mixes `frames` stereo `f32` frames from all active source voices, pushes the
    /// result into the attached lock-free [`PipeWireAudioSink`] ring buffer, and dispatches
    /// `IXAudio2EngineCallback` and `IXAudio2VoiceCallback` notifications strictly outside locks.
    pub fn mix_frames(&self, frames: usize) -> usize {
        if frames == 0 {
            return 0;
        }
        let (running, master_vol, master_rate, voices, engine_cbs) = {
            let mut g = self.inner.lock();
            g.voices.retain(|v| !v.lock().destroyed);
            g.submix_voices.retain(|s| !s.lock().destroyed);
            (
                g.running,
                g.master_volume,
                g.master_sample_rate,
                g.voices.clone(),
                g.engine_callbacks.clone(),
            )
        };
        if !running {
            return 0;
        }
        crate::xaudio2_submix::dispatch_engine_callbacks(&engine_cbs, true);

        let mut pass_start_events = Vec::new();
        let mut pass_end_events = Vec::new();
        for v in &voices {
            let st = v.lock();
            if st.playing && !st.destroyed && st.callback_ptr != 0 {
                let bytes_per_sample = (u32::from(st.fmt.bits_per_sample) / 8).max(2);
                let bytes_req = (frames as u32)
                    .saturating_mul(u32::from(st.fmt.channels).max(1))
                    .saturating_mul(bytes_per_sample);
                pass_start_events.push(QueuedVoiceCallback {
                    gate: Arc::clone(&st.callback_gate),
                    event: VoiceCallbackEvent::ProcessingPassStart {
                        cb: st.callback_ptr,
                        bytes_required: bytes_req,
                    },
                });
                pass_end_events.push(QueuedVoiceCallback {
                    gate: Arc::clone(&st.callback_gate),
                    event: VoiceCallbackEvent::ProcessingPassEnd { cb: st.callback_ptr },
                });
            }
        }
        dispatch_voice_callbacks(&pass_start_events);

        let mut accum = vec![[0.0f32; 2]; frames];
        let mut cb_events = Vec::new();
        for v in &voices {
            v.lock()
                .mix_into(&mut accum, master_rate, master_vol, &mut cb_events);
        }
        let mut interleaved = Vec::with_capacity(frames * 2);
        for pair in accum {
            interleaved.push(pair[0].clamp(-1.0, 1.0));
            interleaved.push(pair[1].clamp(-1.0, 1.0));
        }
        let written = self.sink.lock().write_interleaved_f32(&interleaved).unwrap_or(0);
        cb_events.extend(pass_end_events);
        dispatch_voice_callbacks(&cb_events);
        let end_engine_cbs: Vec<usize> = self
            .inner
            .lock()
            .engine_callbacks
            .iter()
            .copied()
            .filter(|cb| engine_cbs.contains(cb))
            .collect();
        crate::xaudio2_submix::dispatch_engine_callbacks(&end_engine_cbs, false);
        written
    }
}

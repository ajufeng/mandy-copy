//! Clean-room `IAudioClient` and `IAudioRenderClient` COM objects (`extern "win64"`)
//! bridging mixed PCM into [`crate::pipewire_audio::PipeWireAudioSink`].

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use vk_d3d12x::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, Guid, HResult, S_OK,
};
use vk_os_pal::AudioSink;

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::pipewire_audio::PipeWireAudioSink;
use crate::xaudio2_abi::{
    KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE,
    WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WaveFormatEx, WaveFormatExtensible,
};
use super::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_ALREADY_INITIALIZED, AUDCLNT_E_BUFFER_TOO_LARGE,
    AUDCLNT_E_NOT_INITIALIZED, AUDCLNT_E_OUT_OF_ORDER, AUDCLNT_E_UNSUPPORTED_FORMAT,
    DEFAULT_BUFFER_FRAMES, DEFAULT_PERIOD_HNS, IID_IAUDIO_CLIENT, IID_IAUDIO_CLIENT2,
    IID_IAUDIO_CLIENT3, IID_IAUDIO_RENDER_CLIENT, IID_IUNKNOWN, MIN_PERIOD_HNS, RawStagingBuffer,
    WasapiVtable, alloc_co_task_mem,
};

#[derive(Clone, Copy)]
enum WasapiSampleFmt {
    PcmI16,
    PcmI32,
    FloatF32,
}

struct AudioClientState {
    sink: Arc<Mutex<PipeWireAudioSink>>,
    initialized: bool,
    started: bool,
    channels: u16,
    sample_rate: u32,
    sample_fmt: WasapiSampleFmt,
    block_align: usize,
    buffer_frames: u32,
    staging: Option<RawStagingBuffer>,
    locked_frames: Option<u32>,
    event_handle: usize,
}

// ============================================================================
// IAudioRenderClient (5-slot vtable)
// ============================================================================

#[repr(C)]
struct WasapiRenderClient {
    vtable: *const *const (),
    refs: AtomicU32,
    client: Arc<Mutex<AudioClientState>>,
}

unsafe extern "win64" fn rc_qi(
    this: *mut WasapiRenderClient,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_NOINTERFACE, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if *req == IID_IUNKNOWN || *req == IID_IAUDIO_RENDER_CLIENT {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn rc_add_ref(this: *mut WasapiRenderClient) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn rc_release(this: *mut WasapiRenderClient) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `ac_get_service`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn rc_get_buffer(
    this: *mut WasapiRenderClient,
    num_frames_requested: u32,
    pp_data: *mut *mut u8,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_data.is_null() || !pp_data.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_data.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let mut st = obj.client.lock();
        if !st.initialized {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        if st.locked_frames.is_some() {
            return AUDCLNT_E_OUT_OF_ORDER;
        }
        if num_frames_requested > st.buffer_frames {
            return AUDCLNT_E_BUFFER_TOO_LARGE;
        }
        let Some(ref buf) = st.staging else {
            return E_FAIL;
        };
        let bytes = (num_frames_requested as usize).saturating_mul(st.block_align);
        if bytes > buf.len {
            return AUDCLNT_E_BUFFER_TOO_LARGE;
        }
        if bytes > 0 {
            // SAFETY: `buf.ptr` owns `buf.len >= bytes` writable bytes and is not currently checked out.
            unsafe { ptr::write_bytes(buf.ptr, 0, bytes) };
        }
        let out_ptr = buf.ptr;
        st.locked_frames = Some(num_frames_requested);
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_data.write(out_ptr) };
        S_OK
    })
}

unsafe extern "win64" fn rc_release_buffer(
    this: *mut WasapiRenderClient,
    num_frames_written: u32,
    dw_flags: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let (sink, stereo) = {
            let mut st = obj.client.lock();
            let Some(requested) = st.locked_frames else {
                return AUDCLNT_E_OUT_OF_ORDER;
            };
            if num_frames_written > requested {
                return E_INVALIDARG;
            }
            st.locked_frames = None;
            let frames = num_frames_written as usize;
            if frames == 0 {
                return S_OK;
            }
            let mut interleaved = vec![0.0f32; frames * 2];
            if (dw_flags & AUDCLNT_BUFFERFLAGS_SILENT) == 0
                && let Some(ref buf) = st.staging
            {
                let ch = usize::from(st.channels.max(1));
                let bytes = frames.saturating_mul(st.block_align).min(buf.len);
                // SAFETY: Guest finished writing `[0..bytes)` before calling `ReleaseBuffer`.
                let raw = unsafe { std::slice::from_raw_parts(buf.ptr, bytes) };
                decode_wasapi_to_stereo(raw, frames, ch, st.sample_fmt, &mut interleaved);
            }
            (Arc::clone(&st.sink), interleaved)
        };
        let _ = sink.lock().write_interleaved_f32(&stereo);
        S_OK
    })
}

fn decode_wasapi_to_stereo(
    raw: &[u8],
    frames: usize,
    channels: usize,
    fmt: WasapiSampleFmt,
    out: &mut [f32],
) {
    let sample_bytes = match fmt {
        WasapiSampleFmt::PcmI16 => 2,
        WasapiSampleFmt::PcmI32 | WasapiSampleFmt::FloatF32 => 4,
    };
    let read_sample = |off: usize| -> f32 {
        match fmt {
            WasapiSampleFmt::PcmI16 => raw
                .get(off..off + 2)
                .map_or(0.0, |b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0),
            WasapiSampleFmt::PcmI32 => raw.get(off..off + 4).map_or(0.0, |b| {
                (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2_147_483_648.0) as f32
            }),
            WasapiSampleFmt::FloatF32 => raw.get(off..off + 4).map_or(0.0, |b| {
                let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                if v.is_finite() { v } else { 0.0 }
            }),
        }
    };
    let stride = channels * sample_bytes;
    for f in 0..frames {
        let base = f * stride;
        let l = read_sample(base);
        let r = if channels >= 2 {
            read_sample(base + sample_bytes)
        } else {
            l
        };
        out[f * 2] = l.clamp(-1.0, 1.0);
        out[f * 2 + 1] = r.clamp(-1.0, 1.0);
    }
}

static RENDER_CLIENT_VTABLE: WasapiVtable<5> = WasapiVtable([
    rc_qi as *const (),
    rc_add_ref as *const (),
    rc_release as *const (),
    rc_get_buffer as *const (),     // 3: GetBuffer
    rc_release_buffer as *const (), // 4: ReleaseBuffer
]);

// ============================================================================
// IAudioClient / IAudioClient2 / IAudioClient3 (21-slot vtable)
// ============================================================================

#[repr(C)]
struct WasapiAudioClient {
    vtable: *const *const (),
    refs: AtomicU32,
    state: Arc<Mutex<AudioClientState>>,
}

unsafe extern "win64" fn ac_qi(
    this: *mut WasapiAudioClient,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_NOINTERFACE, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if *req == IID_IUNKNOWN
            || *req == IID_IAUDIO_CLIENT
            || *req == IID_IAUDIO_CLIENT2
            || *req == IID_IAUDIO_CLIENT3
        {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn ac_add_ref(this: *mut WasapiAudioClient) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn ac_release(this: *mut WasapiAudioClient) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `dev_activate`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

fn parse_wasapi_format(p_fmt: *const WaveFormatEx) -> Option<(u16, u32, WasapiSampleFmt, usize)> {
    if p_fmt.is_null() {
        return None;
    }
    // SAFETY: Caller supplies a readable `WAVEFORMATEX` (`packed(1)`).
    let wfx = unsafe { ptr::read_unaligned(p_fmt) };
    let (tag, ch, rate, bits) = (
        wfx.w_format_tag,
        wfx.n_channels,
        wfx.n_samples_per_sec,
        wfx.w_bits_per_sample,
    );
    if !(1..=8).contains(&ch) || !(8_000..=384_000).contains(&rate) {
        return None;
    }
    let fmt = match (tag, bits) {
        (WAVE_FORMAT_PCM, 16) => WasapiSampleFmt::PcmI16,
        (WAVE_FORMAT_PCM, 32) => WasapiSampleFmt::PcmI32,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => WasapiSampleFmt::FloatF32,
        (WAVE_FORMAT_EXTENSIBLE, 16 | 32) if wfx.cb_size >= 22 => {
            // SAFETY: `cb_size >= 22` indicates a full 40-byte `WAVEFORMATEXTENSIBLE`.
            let ext = unsafe { ptr::read_unaligned(p_fmt.cast::<WaveFormatExtensible>()) };
            let sub = ext.sub_format;
            if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT && bits == 32 {
                WasapiSampleFmt::FloatF32
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM && bits == 16 {
                WasapiSampleFmt::PcmI16
            } else if sub == KSDATAFORMAT_SUBTYPE_PCM && bits == 32 {
                WasapiSampleFmt::PcmI32
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let sample_bytes = usize::from(bits / 8);
    let block_align = usize::from(ch) * sample_bytes;
    Some((ch, rate, fmt, block_align))
}

unsafe extern "win64" fn ac_initialize(
    this: *mut WasapiAudioClient,
    _share_mode: u32,
    _stream_flags: u32,
    hns_buffer_duration: i64,
    _hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    _session_guid: *const Guid,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some((ch, rate, sample_fmt, block_align)) = parse_wasapi_format(p_format) else {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        };
        let mut st = obj.state.lock();
        if st.initialized {
            return AUDCLNT_E_ALREADY_INITIALIZED;
        }
        let frames = if hns_buffer_duration > 0 {
            let calc = (hns_buffer_duration as u128 * u128::from(rate)) / 10_000_000;
            calc.clamp(256, 16_384) as u32
        } else {
            DEFAULT_BUFFER_FRAMES
        };
        let bytes = (frames as usize).saturating_mul(block_align);
        let Some(buf) = RawStagingBuffer::new(bytes) else {
            return E_OUTOFMEMORY;
        };
        st.channels = ch;
        st.sample_rate = rate;
        st.sample_fmt = sample_fmt;
        st.block_align = block_align;
        st.buffer_frames = frames;
        st.staging = Some(buf);
        st.initialized = true;
        S_OK
    })
}

unsafe extern "win64" fn ac_get_buffer_size(
    this: *mut WasapiAudioClient,
    out_frames: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let st = obj.state.lock();
        if !st.initialized {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_frames, st.buffer_frames) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn ac_get_stream_latency(
    _this: *mut WasapiAudioClient,
    out_hns: *mut i64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_hns, DEFAULT_PERIOD_HNS) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn ac_get_current_padding(
    this: *mut WasapiAudioClient,
    out_padding: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !obj.state.lock().initialized {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_padding, 0u32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn ac_is_format_supported(
    _this: *mut WasapiAudioClient,
    _share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest: *mut *mut WaveFormatEx,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !pp_closest.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(pp_closest, ptr::null_mut()) };
        }
        if parse_wasapi_format(p_format).is_some() {
            S_OK
        } else {
            AUDCLNT_E_UNSUPPORTED_FORMAT
        }
    })
}

unsafe extern "win64" fn ac_get_mix_format(
    this: *mut WasapiAudioClient,
    pp_device_format: *mut *mut WaveFormatEx,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_device_format.is_null() || !pp_device_format.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_device_format.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let fmt = obj.state.lock().sink.lock().format();
        let rate = fmt.sample_rate_hz.clamp(8_000, 384_000);
        let ch = fmt.channels.max(2);
        let block_align = ch * 4;
        let mix = WaveFormatExtensible {
            format: WaveFormatEx {
                w_format_tag: WAVE_FORMAT_EXTENSIBLE,
                n_channels: ch,
                n_samples_per_sec: rate,
                n_avg_bytes_per_sec: rate * u32::from(block_align),
                n_block_align: block_align,
                w_bits_per_sample: 32,
                cb_size: 22,
            },
            w_valid_bits_per_sample: 32,
            dw_channel_mask: 0x3,
            sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        };
        let raw = alloc_co_task_mem(size_of::<WaveFormatExtensible>());
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        // SAFETY: `raw` is a fresh heap allocation of `size_of::<WaveFormatExtensible>()` bytes.
        unsafe { ptr::write_unaligned(raw.cast::<WaveFormatExtensible>(), mix) };
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_device_format.write(raw.cast::<WaveFormatEx>()) };
        S_OK
    })
}

unsafe extern "win64" fn ac_get_device_period(
    _this: *mut WasapiAudioClient,
    default_period: *mut i64,
    min_period: *mut i64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !default_period.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(default_period, DEFAULT_PERIOD_HNS) };
        }
        if !min_period.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(min_period, MIN_PERIOD_HNS) };
        }
        S_OK
    })
}

unsafe extern "win64" fn ac_start(this: *mut WasapiAudioClient) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let (sink, ev) = {
            let mut st = obj.state.lock();
            if !st.initialized {
                return AUDCLNT_E_NOT_INITIALIZED;
            }
            st.started = true;
            (Arc::clone(&st.sink), st.event_handle)
        };
        let _ = sink.lock().start();
        if ev != 0 {
            let _ = crate::kernelbase::SetEvent(ev);
        }
        S_OK
    })
}

unsafe extern "win64" fn ac_stop(this: *mut WasapiAudioClient) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let sink = {
            let mut st = obj.state.lock();
            st.started = false;
            Arc::clone(&st.sink)
        };
        let _ = sink.lock().stop();
        S_OK
    })
}

unsafe extern "win64" fn ac_reset(this: *mut WasapiAudioClient) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.state.lock().locked_frames = None;
        S_OK
    })
}

unsafe extern "win64" fn ac_set_event_handle(
    this: *mut WasapiAudioClient,
    event_handle: usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.state.lock().event_handle = event_handle;
        S_OK
    })
}

unsafe extern "win64" fn ac_get_service(
    this: *mut WasapiAudioClient,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if ppv.is_null() || !ppv.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { ppv.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(riid) })
        else {
            return E_INVALIDARG;
        };
        if !obj.state.lock().initialized {
            return AUDCLNT_E_NOT_INITIALIZED;
        }
        if *req == IID_IAUDIO_RENDER_CLIENT || *req == IID_IUNKNOWN {
            let rc = Box::into_raw(Box::new(WasapiRenderClient {
                vtable: RENDER_CLIENT_VTABLE.0.as_ptr(),
                refs: AtomicU32::new(1),
                client: Arc::clone(&obj.state),
            }));
            // SAFETY: Validated non-null and aligned above.
            unsafe { ppv.write(rc.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn ac2_is_offload_capable(
    _this: *mut WasapiAudioClient,
    _category: u32,
    pb_offload_capable: *mut i32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(pb_offload_capable, 0i32) } { S_OK } else { E_POINTER }
    })
}

unsafe extern "win64" fn ac2_set_client_properties(
    _this: *mut WasapiAudioClient,
    p_properties: *const c_void,
) -> HResult {
    if p_properties.is_null() { E_POINTER } else { S_OK }
}

unsafe extern "win64" fn ac2_get_buffer_size_limits(
    _this: *mut WasapiAudioClient,
    p_format: *const WaveFormatEx,
    _b_event_driven: i32,
    phns_min: *mut i64,
    phns_max: *mut i64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if parse_wasapi_format(p_format).is_none() {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        let ok_min = unsafe { checked_write(phns_min, MIN_PERIOD_HNS) };
        // SAFETY: `checked_write` validates non-null and alignment.
        let ok_max = unsafe { checked_write(phns_max, DEFAULT_PERIOD_HNS * 20) };
        if ok_min && ok_max { S_OK } else { E_POINTER }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn ac3_get_shared_mode_engine_period(
    _this: *mut WasapiAudioClient,
    p_format: *const WaveFormatEx,
    p_default: *mut u32,
    p_fundamental: *mut u32,
    p_min: *mut u32,
    p_max: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if parse_wasapi_format(p_format).is_none() {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
        // SAFETY: `checked_write` validates non-null and alignment for each output pointer.
        let ok = unsafe {
            checked_write(p_default, 480u32)
                && checked_write(p_fundamental, 128u32)
                && checked_write(p_min, 128u32)
                && checked_write(p_max, DEFAULT_BUFFER_FRAMES)
        };
        if ok { S_OK } else { E_POINTER }
    })
}

unsafe extern "win64" fn ac3_get_current_shared_mode_engine_period(
    this: *mut WasapiAudioClient,
    pp_format: *mut *mut WaveFormatEx,
    p_current: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if p_current.is_null() || !p_current.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: `ac_get_mix_format` validates `this` and `pp_format`.
        let hr = unsafe { ac_get_mix_format(this, pp_format) };
        if hr != S_OK {
            return hr;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { p_current.write(480u32) };
        S_OK
    })
}

unsafe extern "win64" fn ac3_initialize_shared_audio_stream(
    this: *mut WasapiAudioClient,
    stream_flags: u32,
    period_in_frames: u32,
    p_format: *const WaveFormatEx,
    session_guid: *const Guid,
) -> HResult {
    let hns = if period_in_frames > 0 {
        (i64::from(period_in_frames) * 10_000_000) / 48_000
    } else {
        DEFAULT_PERIOD_HNS * 2
    };
    // SAFETY: Delegates directly to `ac_initialize` which validates all pointers.
    unsafe { ac_initialize(this, 0, stream_flags, hns, 0, p_format, session_guid) }
}

static AUDIO_CLIENT_VTABLE: WasapiVtable<21> = WasapiVtable([
    ac_qi as *const (),
    ac_add_ref as *const (),
    ac_release as *const (),
    ac_initialize as *const (),                         // 3: Initialize
    ac_get_buffer_size as *const (),                    // 4: GetBufferSize
    ac_get_stream_latency as *const (),                 // 5: GetStreamLatency
    ac_get_current_padding as *const (),                // 6: GetCurrentPadding
    ac_is_format_supported as *const (),                // 7: IsFormatSupported
    ac_get_mix_format as *const (),                     // 8: GetMixFormat
    ac_get_device_period as *const (),                  // 9: GetDevicePeriod
    ac_start as *const (),                              // 10: Start
    ac_stop as *const (),                               // 11: Stop
    ac_reset as *const (),                              // 12: Reset
    ac_set_event_handle as *const (),                   // 13: SetEventHandle
    ac_get_service as *const (),                        // 14: GetService
    ac2_is_offload_capable as *const (),                // 15: IsOffloadCapable (IAudioClient2)
    ac2_set_client_properties as *const (),             // 16: SetClientProperties (IAudioClient2)
    ac2_get_buffer_size_limits as *const (),            // 17: GetBufferSizeLimits (IAudioClient2)
    ac3_get_shared_mode_engine_period as *const (),     // 18: GetSharedModeEnginePeriod (IAudioClient3)
    ac3_get_current_shared_mode_engine_period as *const (), // 19: GetCurrentSharedModeEnginePeriod
    ac3_initialize_shared_audio_stream as *const (),    // 20: InitializeSharedAudioStream
]);


pub(super) fn spawn_audio_client(sink: Arc<Mutex<PipeWireAudioSink>>) -> *mut c_void {
    Box::into_raw(Box::new(WasapiAudioClient {
        vtable: AUDIO_CLIENT_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        state: Arc::new(Mutex::new(AudioClientState {
            sink,
            initialized: false,
            started: false,
            channels: 2,
            sample_rate: 48_000,
            sample_fmt: WasapiSampleFmt::FloatF32,
            block_align: 8,
            buffer_frames: DEFAULT_BUFFER_FRAMES,
            staging: None,
            locked_frames: None,
            event_handle: 0,
        })),
    }))
    .cast()
}

//! Clean-room `IAudioRenderClient` (`extern "win64"`) PCM capture & stereo downmix into
//! [`crate::pipewire_audio::PipeWireAudioSink`].

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult, S_OK};
use vk_os_pal::AudioSink;

use crate::abi::{checked_ref, hle_ffi_guard};
use super::client::{AudioClientState, WasapiSampleFmt};
use super::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_BUFFER_TOO_LARGE, AUDCLNT_E_NOT_INITIALIZED,
    AUDCLNT_E_OUT_OF_ORDER, IID_IAUDIO_RENDER_CLIENT, IID_IUNKNOWN, WasapiVtable,
};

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
            // SAFETY: Allocated via `Box::into_raw` in `spawn_render_client`.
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
        let available = st.buffer_frames.saturating_sub(st.current_padding());
        if num_frames_requested > available {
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
            st.advance_clock();
            st.written_frames = st.written_frames.saturating_add(u64::from(num_frames_written));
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

pub(crate) fn decode_wasapi_to_stereo(
    raw: &[u8],
    frames: usize,
    channels: usize,
    fmt: WasapiSampleFmt,
    out: &mut [f32],
) {
    const SQRT_HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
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
        let (mut l, mut r) = if channels == 1 {
            let m = read_sample(base);
            (m, m)
        } else {
            (read_sample(base), read_sample(base + sample_bytes))
        };
        // Standard ITU-R BS.775 stereo fold-down for 3..=8 channel WAVEFORMATEXTENSIBLE
        // speaker orders (FL, FR, FC, LFE, BL/SL, BR/SR, [SL, SR]).
        if channels >= 3 {
            let center = read_sample(base + 2 * sample_bytes);
            l += center * SQRT_HALF;
            r += center * SQRT_HALF;
        }
        if channels >= 4 {
            let lfe = read_sample(base + 3 * sample_bytes);
            l += lfe * 0.5;
            r += lfe * 0.5;
        }
        if channels >= 5 {
            l += read_sample(base + 4 * sample_bytes) * SQRT_HALF;
        }
        if channels >= 6 {
            r += read_sample(base + 5 * sample_bytes) * SQRT_HALF;
        }
        if channels >= 7 {
            l += read_sample(base + 6 * sample_bytes) * SQRT_HALF;
        }
        if channels >= 8 {
            r += read_sample(base + 7 * sample_bytes) * SQRT_HALF;
        }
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

pub(super) fn spawn_render_client(client: Arc<Mutex<AudioClientState>>) -> *mut c_void {
    Box::into_raw(Box::new(WasapiRenderClient {
        vtable: RENDER_CLIENT_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        client,
    }))
    .cast()
}

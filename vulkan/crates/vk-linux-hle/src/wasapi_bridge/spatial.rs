//! Clean-room COM `ISpatialAudioClient`, `ISpatialAudioClient2`, and `IAudioFormatEnumerator`
//! (`extern "win64"`) backed by the internal spatial audio render stream bridge.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use parking_lot::Mutex;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::pipewire_audio::PipeWireAudioSink;
use crate::xaudio2_abi::{
    KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WaveFormatEx,
    WaveFormatExtensible,
};
use super::props_pacer::{PeriodicEventPacer, PropVariant, live_ring_target};
use super::spatial_stream::spawn_spatial_render_stream;
use super::{AUDCLNT_E_UNSUPPORTED_FORMAT, DEFAULT_PERIOD_HNS, IID_IUNKNOWN, WasapiVtable};

/// `IID_ISpatialAudioClient` (`BBF8E066-AAAA-49BE-9A4D-FD2A858EA27F`).
pub const IID_ISPATIAL_AUDIO_CLIENT: Guid = Guid::new(
    0xBBF8_E066,
    0xAAAA,
    0x49BE,
    [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
);
/// `IID_ISpatialAudioClient2` (`CAABE452-A66A-4BEE-A93E-E320463F6A53`).
pub const IID_ISPATIAL_AUDIO_CLIENT2: Guid = Guid::new(
    0xCAAB_E452,
    0xA66A,
    0x4BEE,
    [0xA9, 0x3E, 0xE3, 0x20, 0x46, 0x3F, 0x6A, 0x53],
);
/// `IID_IAudioFormatEnumerator` (`DCDAA858-895A-4A22-A5EB-67BDA506096D`).
pub const IID_IAUDIO_FORMAT_ENUMERATOR: Guid = Guid::new(
    0xDCDA_A858,
    0x895A,
    0x4A22,
    [0xA5, 0xEB, 0x67, 0xBD, 0xA5, 0x06, 0x09, 0x6D],
);
/// `IID_ISpatialAudioObjectBase` (`CCE0B8F2-8D4D-4EFB-A8CF-3D6ECF1C30E0`).
pub const IID_ISPATIAL_AUDIO_OBJECT_BASE: Guid = Guid::new(
    0xCCE0_B8F2,
    0x8D4D,
    0x4EFB,
    [0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0],
);
/// `IID_ISpatialAudioObject` (`DDE28967-521B-46E5-8F00-BD6F2BC8AB1D`).
pub const IID_ISPATIAL_AUDIO_OBJECT: Guid = Guid::new(
    0xDDE2_8967,
    0x521B,
    0x46E5,
    [0x8F, 0x00, 0xBD, 0x6F, 0x2B, 0xC8, 0xAB, 0x1D],
);
/// `IID_ISpatialAudioObjectRenderStreamBase` (`FEAAF403-C1D8-450D-AA05-E0CCEE7502A8`).
pub const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: Guid = Guid::new(
    0xFEAA_F403,
    0xC1D8,
    0x450D,
    [0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8],
);
/// `IID_ISpatialAudioObjectRenderStream` (`BAB5F473-B423-477B-85F5-B5A332A04153`).
pub const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: Guid = Guid::new(
    0xBAB5_F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);

pub(super) const SPTLAUDCLNT_E_OUT_OF_ORDER: HResult = 0x8889_0101u32 as i32;
pub(super) const SPTLAUDCLNT_E_RESOURCES_INVALIDATED: HResult = 0x8889_0102u32 as i32;
pub(super) const SPTLAUDCLNT_E_NO_MORE_OBJECTS: HResult = 0x8889_0103u32 as i32;
const SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE: HResult = 0x8889_0107u32 as i32;
pub(super) const SPTLAUDCLNT_E_STREAM_NOT_STOPPED: HResult = 0x8889_010Au32 as i32;
pub(super) const SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE: HResult = 0x8889_010Bu32 as i32;
pub(super) const SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE: HResult = 0x8889_010Cu32 as i32;

pub(super) const AUDIO_OBJECT_TYPE_DYNAMIC: u32 = 0x0000_0001;
pub(super) const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 0x0000_0002;
pub(super) const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 0x0000_0004;
pub(super) const AUDIO_OBJECT_TYPE_FRONT_CENTER: u32 = 0x0000_0008;
pub(super) const AUDIO_OBJECT_TYPE_LOW_FREQUENCY: u32 = 0x0000_0010;
pub(super) const AUDIO_OBJECT_TYPE_SIDE_LEFT: u32 = 0x0000_0020;
pub(super) const AUDIO_OBJECT_TYPE_SIDE_RIGHT: u32 = 0x0000_0040;
pub(super) const AUDIO_OBJECT_TYPE_BACK_LEFT: u32 = 0x0000_0080;
pub(super) const AUDIO_OBJECT_TYPE_BACK_RIGHT: u32 = 0x0000_0100;

/// 7.1 native static bed mask (`FL | FR | FC | LFE | SL | SR | BL | BR`).
pub const SPATIAL_BED_MASK_7_1: u32 = AUDIO_OBJECT_TYPE_FRONT_LEFT
    | AUDIO_OBJECT_TYPE_FRONT_RIGHT
    | AUDIO_OBJECT_TYPE_FRONT_CENTER
    | AUDIO_OBJECT_TYPE_LOW_FREQUENCY
    | AUDIO_OBJECT_TYPE_SIDE_LEFT
    | AUDIO_OBJECT_TYPE_SIDE_RIGHT
    | AUDIO_OBJECT_TYPE_BACK_LEFT
    | AUDIO_OBJECT_TYPE_BACK_RIGHT;

pub(super) const ALL_STATIC_OBJECT_TYPES: u32 = 0x000F_FFFE;
const SPATIAL_SAMPLE_RATE: u32 = 48_000;
/// 10 ms audio pass at 48 kHz (`480` mono `f32` frames per object).
pub const SPATIAL_OBJECT_FRAMES: u32 = SPATIAL_SAMPLE_RATE / 100;
pub(super) const SPATIAL_OBJECT_BYTES: usize = (SPATIAL_OBJECT_FRAMES as usize) * size_of::<f32>();

/// Win64 `SpatialAudioObjectRenderStreamActivationParams` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpatialAudioActivationParams {
    pub object_format: *const WaveFormatEx,
    pub static_object_type_mask: u32,
    pub min_dynamic_object_count: u32,
    pub max_dynamic_object_count: u32,
    pub category: u32,
    pub event_handle: usize,
    pub notify_object: *mut c_void,
}

fn spatial_object_wave_format() -> WaveFormatEx {
    WaveFormatEx {
        w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
        n_channels: 1,
        n_samples_per_sec: SPATIAL_SAMPLE_RATE,
        n_avg_bytes_per_sec: SPATIAL_SAMPLE_RATE * 4,
        n_block_align: 4,
        w_bits_per_sample: 32,
        cb_size: 0,
    }
}

fn is_valid_object_format(p_fmt: *const WaveFormatEx) -> bool {
    if p_fmt.is_null() {
        return false;
    }
    // SAFETY: Caller supplies a readable `WAVEFORMATEX` (`packed(1)`).
    let wfx = unsafe { ptr::read_unaligned(p_fmt) };
    let (tag, ch, rate, bits, align, cb) = (
        wfx.w_format_tag,
        wfx.n_channels,
        wfx.n_samples_per_sec,
        wfx.w_bits_per_sample,
        wfx.n_block_align,
        wfx.cb_size,
    );
    if ch != 1 || rate != SPATIAL_SAMPLE_RATE || bits != 32 || align != 4 {
        return false;
    }
    if tag == WAVE_FORMAT_IEEE_FLOAT {
        return true;
    }
    if tag == WAVE_FORMAT_EXTENSIBLE && cb >= 22 {
        // SAFETY: `cb_size >= 22` indicates a full 40-byte `WAVEFORMATEXTENSIBLE`.
        let ext = unsafe { ptr::read_unaligned(p_fmt.cast::<WaveFormatExtensible>()) };
        let sub = ext.sub_format;
        return sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
    }
    false
}

// ============================================================================
// IAudioFormatEnumerator (5-slot vtable)
// ============================================================================

#[repr(C)]
struct FormatEnumerator {
    vtable: *const *const (),
    refs: AtomicU32,
    format: Box<WaveFormatEx>,
}

unsafe extern "win64" fn fe_qi(
    this: *mut FormatEnumerator,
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
        if *req == IID_IUNKNOWN || *req == IID_IAUDIO_FORMAT_ENUMERATOR {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn fe_add_ref(this: *mut FormatEnumerator) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn fe_release(this: *mut FormatEnumerator) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `sac_get_format_enumerator`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn fe_get_count(_this: *mut FormatEnumerator, out: *mut u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out, 1u32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn fe_get_format(
    this: *mut FormatEnumerator,
    index: u32,
    out: *mut *mut WaveFormatEx,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(ptr::null_mut()) };
        if index != 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let fmt_ptr: *const WaveFormatEx = &*obj.format;
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(fmt_ptr.cast_mut()) };
        S_OK
    })
}

static FORMAT_ENUM_VTABLE: WasapiVtable<5> = WasapiVtable([
    fe_qi as *const (),
    fe_add_ref as *const (),
    fe_release as *const (),
    fe_get_count as *const (),  // 3: GetCount
    fe_get_format as *const (), // 4: GetFormat
]);

// ============================================================================
// ISpatialAudioClient / ISpatialAudioClient2 (13-slot vtable)
// ============================================================================

#[repr(C)]
struct SpatialAudioClientCom {
    vtable: *const *const (),
    refs: AtomicU32,
    sink: Arc<Mutex<PipeWireAudioSink>>,
}

unsafe extern "win64" fn sac_qi(
    this: *mut SpatialAudioClientCom,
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
            || *req == IID_ISPATIAL_AUDIO_CLIENT
            || *req == IID_ISPATIAL_AUDIO_CLIENT2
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

unsafe extern "win64" fn sac_add_ref(this: *mut SpatialAudioClientCom) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn sac_release(this: *mut SpatialAudioClientCom) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `spawn_spatial_client`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn sac_get_static_pos(
    _this: *mut SpatialAudioClientCom,
    obj_type: u32,
    out_x: *mut f32,
    out_y: *mut f32,
    out_z: *mut f32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_x.is_null()
            || !out_x.is_aligned()
            || out_y.is_null()
            || !out_y.is_aligned()
            || out_z.is_null()
            || !out_z.is_aligned()
        {
            return E_POINTER;
        }
        const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
        let (x, y, z) = match obj_type {
            AUDIO_OBJECT_TYPE_FRONT_LEFT => (-D, 0.0, -D),
            AUDIO_OBJECT_TYPE_FRONT_RIGHT => (D, 0.0, -D),
            AUDIO_OBJECT_TYPE_FRONT_CENTER => (0.0, 0.0, -1.0),
            AUDIO_OBJECT_TYPE_LOW_FREQUENCY => (0.0, 0.0, 0.0),
            AUDIO_OBJECT_TYPE_SIDE_LEFT => (-1.0, 0.0, 0.0),
            AUDIO_OBJECT_TYPE_SIDE_RIGHT => (1.0, 0.0, 0.0),
            AUDIO_OBJECT_TYPE_BACK_LEFT => (-D, 0.0, D),
            AUDIO_OBJECT_TYPE_BACK_RIGHT => (D, 0.0, D),
            _ => return E_INVALIDARG,
        };
        // SAFETY: Validated non-null and aligned above.
        unsafe {
            out_x.write(x);
            out_y.write(y);
            out_z.write(z);
        }
        S_OK
    })
}

unsafe extern "win64" fn sac_get_native_mask(
    _this: *mut SpatialAudioClientCom,
    out_mask: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_mask, SPATIAL_BED_MASK_7_1) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn sac_get_max_dynamic(
    _this: *mut SpatialAudioClientCom,
    out_val: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_val, 0u32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn sac_get_format_enumerator(
    _this: *mut SpatialAudioClientCom,
    out_enum: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_enum.is_null() || !out_enum.is_aligned() {
            return E_POINTER;
        }
        let fe = Box::into_raw(Box::new(FormatEnumerator {
            vtable: FORMAT_ENUM_VTABLE.0.as_ptr(),
            refs: AtomicU32::new(1),
            format: Box::new(spatial_object_wave_format()),
        }));
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_enum.write(fe.cast()) };
        S_OK
    })
}

unsafe extern "win64" fn sac_get_max_frame_count(
    _this: *mut SpatialAudioClientCom,
    p_fmt: *const WaveFormatEx,
    out_frames: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if p_fmt.is_null() || out_frames.is_null() || !out_frames.is_aligned() {
            return E_POINTER;
        }
        if !is_valid_object_format(p_fmt) {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_frames.write(SPATIAL_OBJECT_FRAMES) };
        S_OK
    })
}

unsafe extern "win64" fn sac_is_format_supported(
    _this: *mut SpatialAudioClientCom,
    p_fmt: *const WaveFormatEx,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if p_fmt.is_null() {
            return E_POINTER;
        }
        if is_valid_object_format(p_fmt) {
            S_OK
        } else {
            AUDCLNT_E_UNSUPPORTED_FORMAT
        }
    })
}

unsafe extern "win64" fn sac_is_stream_available(
    _this: *mut SpatialAudioClientCom,
    stream_uuid: *const Guid,
    _info: *const PropVariant,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(req) = (unsafe { checked_ref(stream_uuid) }) else {
            return E_POINTER;
        };
        if *req == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM {
            S_OK
        } else {
            SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE
        }
    })
}

unsafe extern "win64" fn sac_activate_stream(
    this: *mut SpatialAudioClientCom,
    params_pv: *const PropVariant,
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
        let (Some(obj), Some(pv), Some(req_iid)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(params_pv) },
            unsafe { checked_ref(riid) },
        ) else {
            return E_INVALIDARG;
        };
        if *req_iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
            && *req_iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
            && *req_iid != IID_IUNKNOWN
        {
            return E_NOINTERFACE;
        }
        let Some((cb_size, blob_ptr)) = pv.as_blob() else {
            return E_INVALIDARG;
        };
        if (cb_size as usize) < size_of::<SpatialAudioActivationParams>() {
            return E_INVALIDARG;
        }
        // SAFETY: `blob_ptr` is non-null with `cb_size >= size_of::<SpatialAudioActivationParams>()`.
        let params = unsafe { ptr::read_unaligned(blob_ptr.cast::<SpatialAudioActivationParams>()) };
        if params.object_format.is_null() || params.event_handle == 0 {
            return E_INVALIDARG;
        }
        if !is_valid_object_format(params.object_format) {
            return AUDCLNT_E_UNSUPPORTED_FORMAT;
        }
        if (params.static_object_type_mask & !ALL_STATIC_OBJECT_TYPES) != 0 {
            return E_INVALIDARG;
        }
        if params.min_dynamic_object_count > params.max_dynamic_object_count {
            return E_INVALIDARG;
        }
        let period = Duration::from_nanos((DEFAULT_PERIOD_HNS.max(10_000) as u64) * 100);
        let ring_target = live_ring_target(&obj.sink.lock());
        let pacer = with_active_host(None, |host| {
            Some(PeriodicEventPacer::start_with_ring(
                Arc::downgrade(host),
                period,
                params.event_handle,
                "leonida-spatial-audio",
                ring_target,
            ))
        });
        let stream = spawn_spatial_render_stream(
            Arc::clone(&obj.sink),
            params.event_handle,
            params.static_object_type_mask,
            pacer,
        );
        // SAFETY: Validated non-null and aligned above.
        unsafe { ppv.write(stream) };
        S_OK
    })
}

unsafe extern "win64" fn sac2_is_offload_capable(
    _this: *mut SpatialAudioClientCom,
    _category: u32,
    out_capable: *mut i32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_capable, 0i32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn sac2_get_max_frame_count_for_category(
    this: *mut SpatialAudioClientCom,
    _category: u32,
    _offload: i32,
    p_fmt: *const WaveFormatEx,
    out_frames: *mut u32,
) -> HResult {
    // SAFETY: Delegates directly to `sac_get_max_frame_count` which validates all pointers.
    unsafe { sac_get_max_frame_count(this, p_fmt, out_frames) }
}

static SPATIAL_CLIENT_VTABLE: WasapiVtable<13> = WasapiVtable([
    sac_qi as *const (),
    sac_add_ref as *const (),
    sac_release as *const (),
    sac_get_static_pos as *const (),                    // 3: GetStaticObjectPosition
    sac_get_native_mask as *const (),                   // 4: GetNativeStaticObjectTypeMask
    sac_get_max_dynamic as *const (),                   // 5: GetMaxDynamicObjectCount
    sac_get_format_enumerator as *const (),             // 6: GetSupportedAudioObjectFormatEnumerator
    sac_get_max_frame_count as *const (),               // 7: GetMaxFrameCount
    sac_is_format_supported as *const (),               // 8: IsAudioObjectFormatSupported
    sac_is_stream_available as *const (),               // 9: IsSpatialAudioStreamAvailable
    sac_activate_stream as *const (),                   // 10: ActivateSpatialAudioStream
    sac2_is_offload_capable as *const (),               // 11: IsOffloadCapable (ISpatialAudioClient2)
    sac2_get_max_frame_count_for_category as *const (), // 12: GetMaxFrameCountForCategory
]);

pub(super) fn spawn_spatial_client(sink: Arc<Mutex<PipeWireAudioSink>>) -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioClientCom {
        vtable: SPATIAL_CLIENT_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        sink,
    }))
    .cast()
}

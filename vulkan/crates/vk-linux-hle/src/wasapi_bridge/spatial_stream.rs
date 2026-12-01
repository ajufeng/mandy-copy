//! Clean-room `ISpatialAudioObjectRenderStream` & `ISpatialAudioObject` COM objects
//! (`extern "win64"`) with 10 ms periodic event pacing and stereo downmix into
//! [`crate::pipewire_audio::PipeWireAudioSink`].

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use vk_d3d12x::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, Guid, HResult, S_OK,
};
use vk_os_pal::AudioSink;

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::pipewire_audio::PipeWireAudioSink;
use super::props_pacer::PeriodicEventPacer;
use super::spatial::{
    ALL_STATIC_OBJECT_TYPES, AUDIO_OBJECT_TYPE_BACK_LEFT, AUDIO_OBJECT_TYPE_BACK_RIGHT,
    AUDIO_OBJECT_TYPE_DYNAMIC, AUDIO_OBJECT_TYPE_FRONT_CENTER, AUDIO_OBJECT_TYPE_FRONT_LEFT,
    AUDIO_OBJECT_TYPE_FRONT_RIGHT, AUDIO_OBJECT_TYPE_LOW_FREQUENCY, AUDIO_OBJECT_TYPE_SIDE_LEFT,
    AUDIO_OBJECT_TYPE_SIDE_RIGHT, IID_ISPATIAL_AUDIO_OBJECT, IID_ISPATIAL_AUDIO_OBJECT_BASE,
    IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
    SPATIAL_OBJECT_BYTES, SPATIAL_OBJECT_FRAMES, SPTLAUDCLNT_E_NO_MORE_OBJECTS,
    SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE, SPTLAUDCLNT_E_OUT_OF_ORDER,
    SPTLAUDCLNT_E_RESOURCES_INVALIDATED, SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE,
    SPTLAUDCLNT_E_STREAM_NOT_STOPPED,
};
use super::{IID_IUNKNOWN, RawStagingBuffer, WasapiVtable};

#[inline]
fn stereo_downmix_gains(obj_type: u32) -> (f32, f32) {
    const SQRT_HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
    match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (1.0, 0.0),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (0.0, 1.0),
        AUDIO_OBJECT_TYPE_FRONT_CENTER => (SQRT_HALF, SQRT_HALF),
        AUDIO_OBJECT_TYPE_LOW_FREQUENCY => (0.5, 0.5),
        AUDIO_OBJECT_TYPE_SIDE_LEFT
        | AUDIO_OBJECT_TYPE_BACK_LEFT
        | 0x0200
        | 0x0800
        | 0x2000
        | 0x8000 => (SQRT_HALF, 0.0),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT
        | AUDIO_OBJECT_TYPE_BACK_RIGHT
        | 0x0400
        | 0x1000
        | 0x4000
        | 0x1_0000 => (0.0, SQRT_HALF),
        _ => (0.5, 0.5),
    }
}

struct SpatialObjectShared {
    obj_type: u32,
    active: AtomicBool,
    type_held: AtomicBool,
    ending: AtomicBool,
    written_in_pass: AtomicBool,
    volume: Mutex<f32>,
    buffer: Mutex<RawStagingBuffer>,
}

struct SpatialStreamState {
    sink: Arc<Mutex<PipeWireAudioSink>>,
    event_handle: usize,
    static_mask: u32,
    active_types: u32,
    running: bool,
    updating: bool,
    objects: Vec<Weak<SpatialObjectShared>>,
    pacer: Option<PeriodicEventPacer>,
}

#[repr(C)]
struct SpatialAudioObjectCom {
    vtable: *const *const (),
    refs: AtomicU32,
    stream: Arc<Mutex<SpatialStreamState>>,
    shared: Arc<SpatialObjectShared>,
}

unsafe extern "win64" fn obj_qi(
    this: *mut SpatialAudioObjectCom,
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
            || *req == IID_ISPATIAL_AUDIO_OBJECT_BASE
            || *req == IID_ISPATIAL_AUDIO_OBJECT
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

unsafe extern "win64" fn obj_add_ref(this: *mut SpatialAudioObjectCom) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn obj_release(this: *mut SpatialAudioObjectCom) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            {
                let mut st = obj.stream.lock();
                if obj.shared.type_held.swap(false, Ordering::AcqRel) {
                    st.active_types &= !obj.shared.obj_type;
                }
                st.objects
                    .retain(|w| w.upgrade().is_some_and(|a| !Arc::ptr_eq(&a, &obj.shared)));
            }
            // SAFETY: Allocated via `Box::into_raw` in `rs_activate_object`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn obj_get_buffer(
    this: *mut SpatialAudioObjectCom,
    pp_buf: *mut *mut u8,
    p_len: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_buf.is_null() || !pp_buf.is_aligned() || p_len.is_null() || !p_len.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe {
            pp_buf.write(ptr::null_mut());
            p_len.write(0);
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !obj.shared.active.load(Ordering::Acquire) {
            return SPTLAUDCLNT_E_RESOURCES_INVALIDATED;
        }
        if !obj.stream.lock().updating {
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        let ptr_out = {
            let buf = obj.shared.buffer.lock();
            // SAFETY: `buf` owns `SPATIAL_OBJECT_BYTES` bytes exclusively for this object during the pass.
            unsafe { ptr::write_bytes(buf.ptr, 0, SPATIAL_OBJECT_BYTES) };
            buf.ptr
        };
        obj.shared.written_in_pass.store(true, Ordering::Release);
        // SAFETY: Validated non-null and aligned above.
        unsafe {
            pp_buf.write(ptr_out);
            p_len.write(SPATIAL_OBJECT_BYTES as u32);
        }
        S_OK
    })
}

unsafe extern "win64" fn obj_set_end_of_stream(
    this: *mut SpatialAudioObjectCom,
    _frame_count: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !obj.shared.active.load(Ordering::Acquire) {
            return SPTLAUDCLNT_E_RESOURCES_INVALIDATED;
        }
        if !obj.stream.lock().updating {
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        obj.shared.ending.store(true, Ordering::Release);
        S_OK
    })
}

unsafe extern "win64" fn obj_is_active(
    this: *mut SpatialAudioObjectCom,
    out_active: *mut i32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let active = i32::from(obj.shared.active.load(Ordering::Acquire));
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_active, active) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn obj_get_type(
    this: *mut SpatialAudioObjectCom,
    out_type: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_type, obj.shared.obj_type) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn obj_set_position(
    _this: *mut SpatialAudioObjectCom,
    _x: f32,
    _y: f32,
    _z: f32,
) -> HResult {
    S_OK
}

unsafe extern "win64" fn obj_set_volume(this: *mut SpatialAudioObjectCom, volume: f32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if !(0.0..=1.0).contains(&volume) {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        *obj.shared.volume.lock() = volume;
        S_OK
    })
}

static SPATIAL_OBJECT_VTABLE: WasapiVtable<9> = WasapiVtable([
    obj_qi as *const (),
    obj_add_ref as *const (),
    obj_release as *const (),
    obj_get_buffer as *const (),        // 3: GetBuffer
    obj_set_end_of_stream as *const (), // 4: SetEndOfStream
    obj_is_active as *const (),         // 5: IsActive
    obj_get_type as *const (),          // 6: GetAudioObjectType
    obj_set_position as *const (),      // 7: SetPosition
    obj_set_volume as *const (),        // 8: SetVolume
]);

#[repr(C)]
struct SpatialRenderStreamCom {
    vtable: *const *const (),
    refs: AtomicU32,
    state: Arc<Mutex<SpatialStreamState>>,
}

unsafe extern "win64" fn rs_qi(
    this: *mut SpatialRenderStreamCom,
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
            || *req == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
            || *req == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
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

unsafe extern "win64" fn rs_add_ref(this: *mut SpatialRenderStreamCom) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn rs_release(this: *mut SpatialRenderStreamCom) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            let pacer = obj.state.lock().pacer.take();
            drop(pacer);
            // SAFETY: Allocated via `Box::into_raw` in `spawn_spatial_render_stream`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn rs_get_available_dynamic(
    _this: *mut SpatialRenderStreamCom,
    out_count: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_count, 0u32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn rs_get_service(
    _this: *mut SpatialRenderStreamCom,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_NOINTERFACE, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(ppv, ptr::null_mut()) } {
            return E_POINTER;
        }
        E_NOINTERFACE
    })
}

unsafe extern "win64" fn rs_start(this: *mut SpatialRenderStreamCom) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let (sink, ev) = {
            let mut st = obj.state.lock();
            if st.running {
                return S_OK;
            }
            st.running = true;
            if let Some(ref pacer) = st.pacer {
                pacer.set_running(true);
            }
            (Arc::clone(&st.sink), st.event_handle)
        };
        let _ = sink.lock().start();
        with_active_host((), |host| PeriodicEventPacer::signal_now(host, ev));
        S_OK
    })
}

unsafe extern "win64" fn rs_stop(this: *mut SpatialRenderStreamCom) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let sink = {
            let mut st = obj.state.lock();
            st.running = false;
            if let Some(ref pacer) = st.pacer {
                pacer.set_running(false);
            }
            Arc::clone(&st.sink)
        };
        let _ = sink.lock().stop();
        S_OK
    })
}

unsafe extern "win64" fn rs_reset(this: *mut SpatialRenderStreamCom) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let mut st = obj.state.lock();
        if st.running {
            return SPTLAUDCLNT_E_STREAM_NOT_STOPPED;
        }
        st.objects.retain(|w| {
            if let Some(o) = w.upgrade() {
                o.active.store(false, Ordering::Release);
                o.type_held.store(false, Ordering::Release);
                o.ending.store(false, Ordering::Release);
                o.written_in_pass.store(false, Ordering::Release);
                true
            } else {
                false
            }
        });
        st.active_types = 0;
        S_OK
    })
}

unsafe extern "win64" fn rs_begin_updating(
    this: *mut SpatialRenderStreamCom,
    out_dynamic_count: *mut u32,
    out_frame_count: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_dynamic_count.is_null()
            || !out_dynamic_count.is_aligned()
            || out_frame_count.is_null()
            || !out_frame_count.is_aligned()
        {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let mut st = obj.state.lock();
        if st.updating {
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        st.updating = true;
        // SAFETY: Validated non-null and aligned above.
        unsafe {
            out_dynamic_count.write(0);
            out_frame_count.write(SPATIAL_OBJECT_FRAMES);
        }
        S_OK
    })
}

unsafe extern "win64" fn rs_end_updating(this: *mut SpatialRenderStreamCom) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let (sink, stereo) = {
            let mut st = obj.state.lock();
            if !st.updating {
                return SPTLAUDCLNT_E_OUT_OF_ORDER;
            }
            st.updating = false;
            let frames = SPATIAL_OBJECT_FRAMES as usize;
            let mut mixed = vec![0.0f32; frames * 2];
            let mut any_written = false;
            let mut cleared_types = 0u32;
            st.objects.retain(|w| {
                let Some(o) = w.upgrade() else {
                    return false;
                };
                if o.written_in_pass.swap(false, Ordering::AcqRel) {
                    any_written = true;
                    let vol = *o.volume.lock();
                    let (gl, gr) = stereo_downmix_gains(o.obj_type);
                    let (gl, gr) = (gl * vol, gr * vol);
                    let buf = o.buffer.lock();
                    // SAFETY: Guest finished writing `SPATIAL_OBJECT_BYTES` before `EndUpdatingAudioObjects`.
                    let raw = unsafe {
                        std::slice::from_raw_parts(buf.ptr, SPATIAL_OBJECT_BYTES)
                    };
                    for (i, chunk) in raw.as_chunks::<4>().0.iter().take(frames).enumerate() {
                        let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if s.is_finite() {
                            mixed[i * 2] += s * gl;
                            mixed[i * 2 + 1] += s * gr;
                        }
                    }
                }
                if o.ending.swap(false, Ordering::AcqRel) {
                    o.active.store(false, Ordering::Release);
                    if o.type_held.swap(false, Ordering::AcqRel) {
                        cleared_types |= o.obj_type;
                    }
                }
                true
            });
            st.active_types &= !cleared_types;
            if any_written {
                for s in &mut mixed {
                    *s = s.clamp(-1.0, 1.0);
                }
            }
            (Arc::clone(&st.sink), any_written.then_some(mixed))
        };
        if let Some(samples) = stereo {
            let _ = sink.lock().write_interleaved_f32(&samples);
        }
        S_OK
    })
}

unsafe extern "win64" fn rs_activate_object(
    this: *mut SpatialRenderStreamCom,
    obj_type: u32,
    out_obj: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_obj.is_null() || !out_obj.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_obj.write(ptr::null_mut()) };
        if obj_type == AUDIO_OBJECT_TYPE_DYNAMIC {
            return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
        }
        if obj_type.count_ones() != 1 || (obj_type & !ALL_STATIC_OBJECT_TYPES) != 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(stream) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(buffer) = RawStagingBuffer::new(SPATIAL_OBJECT_BYTES) else {
            return E_OUTOFMEMORY;
        };
        let shared = Arc::new(SpatialObjectShared {
            obj_type,
            active: AtomicBool::new(true),
            type_held: AtomicBool::new(true),
            ending: AtomicBool::new(false),
            written_in_pass: AtomicBool::new(false),
            volume: Mutex::new(1.0),
            buffer: Mutex::new(buffer),
        });
        {
            let mut st = stream.state.lock();
            if (st.static_mask & obj_type) == 0 {
                return SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE;
            }
            if (st.active_types & obj_type) != 0 {
                return SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE;
            }
            st.active_types |= obj_type;
            st.objects.push(Arc::downgrade(&shared));
        }
        let com = Box::into_raw(Box::new(SpatialAudioObjectCom {
            vtable: SPATIAL_OBJECT_VTABLE.0.as_ptr(),
            refs: AtomicU32::new(1),
            stream: Arc::clone(&stream.state),
            shared,
        }));
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_obj.write(com.cast()) };
        S_OK
    })
}

static RENDER_STREAM_VTABLE: WasapiVtable<11> = WasapiVtable([
    rs_qi as *const (),
    rs_add_ref as *const (),
    rs_release as *const (),
    rs_get_available_dynamic as *const (), // 3: GetAvailableDynamicObjectCount
    rs_get_service as *const (),           // 4: GetService
    rs_start as *const (),                 // 5: Start
    rs_stop as *const (),                  // 6: Stop
    rs_reset as *const (),                 // 7: Reset
    rs_begin_updating as *const (),        // 8: BeginUpdatingAudioObjects
    rs_end_updating as *const (),          // 9: EndUpdatingAudioObjects
    rs_activate_object as *const (),       // 10: ActivateSpatialAudioObject
]);

pub(super) fn spawn_spatial_render_stream(
    sink: Arc<Mutex<PipeWireAudioSink>>,
    event_handle: usize,
    static_mask: u32,
    pacer: Option<PeriodicEventPacer>,
) -> *mut c_void {
    Box::into_raw(Box::new(SpatialRenderStreamCom {
        vtable: RENDER_STREAM_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        state: Arc::new(Mutex::new(SpatialStreamState {
            sink,
            event_handle,
            static_mask,
            active_types: 0,
            running: false,
            updating: false,
            objects: Vec::new(),
            pacer,
        })),
    }))
    .cast()
}

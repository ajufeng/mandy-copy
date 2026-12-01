//! Clean-room WASAPI periodic event pacer (`PeriodicEventPacer`), `IPropertyStore`,
//! `IMMEndpoint`, and Win64 `PROPVARIANT` / `PROPERTYKEY` ABI helpers (`extern "win64"`).

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use vk_d3d12x::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, Guid, HResult, S_OK,
};
use vk_os_pal::AudioSink;

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::host_state::HleHostState;
use crate::pipewire_audio::{AudioRingBuffer, PipeWireAudioSink, PipeWireSinkMode};
use crate::xaudio2_abi::{
    KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_EXTENSIBLE, WaveFormatEx, WaveFormatExtensible,
};
use super::{IID_IUNKNOWN, WasapiVtable, alloc_co_task_mem};

/// `IID_IPropertyStore` (`886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99`).
pub const IID_IPROPERTY_STORE: Guid = Guid::new(
    0x886D_8EEB,
    0x8CF2,
    0x4446,
    [0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99],
);
/// `IID_IMMEndpoint` (`1BE09788-6894-4089-8586-9A2A6C265AC5`).
pub const IID_IMM_ENDPOINT: Guid = Guid::new(
    0x1BE0_9788,
    0x6894,
    0x4089,
    [0x85, 0x86, 0x9A, 0x2A, 0x6C, 0x26, 0x5A, 0xC5],
);

const STG_E_ACCESSDENIED: HResult = 0x8003_0005u32 as i32;
pub(super) const VT_EMPTY: u16 = 0;
pub(super) const VT_UI4: u16 = 19;
pub(super) const VT_LPWSTR: u16 = 31;
pub(super) const VT_BLOB: u16 = 65;

const FORM_FACTOR_SPEAKERS: u32 = 1;
const E_RENDER: u32 = 0;

/// Win64 `PROPERTYKEY` (20 bytes: 16-byte `fmtid` + 4-byte `pid`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropertyKey {
    pub fmtid: Guid,
    pub pid: u32,
}

/// Win64 `PROPVARIANT` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PropVariant {
    pub vt: u16,
    pub w_reserved1: u16,
    pub w_reserved2: u16,
    pub w_reserved3: u16,
    pub val_lo: u64,
    pub val_hi: u64,
}

impl PropVariant {
    pub const fn empty() -> Self {
        Self {
            vt: VT_EMPTY,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            val_lo: 0,
            val_hi: 0,
        }
    }

    pub const fn ui4(v: u32) -> Self {
        Self {
            vt: VT_UI4,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            val_lo: v as u64,
            val_hi: 0,
        }
    }

    pub fn lpwstr(ptr: *mut u16) -> Self {
        Self {
            vt: VT_LPWSTR,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            val_lo: ptr as usize as u64,
            val_hi: 0,
        }
    }

    pub fn blob(cb_size: u32, p_blob_data: *mut u8) -> Self {
        Self {
            vt: VT_BLOB,
            w_reserved1: 0,
            w_reserved2: 0,
            w_reserved3: 0,
            val_lo: u64::from(cb_size),
            val_hi: p_blob_data as usize as u64,
        }
    }

    /// Reads `(cb_size, p_blob_data)` if `self.vt == VT_BLOB`.
    pub fn as_blob(&self) -> Option<(u32, *const u8)> {
        if self.vt != VT_BLOB {
            return None;
        }
        let cb_size = self.val_lo as u32;
        let ptr = self.val_hi as usize as *const u8;
        if ptr.is_null() {
            return None;
        }
        Some((cb_size, ptr))
    }
}

const FMTID_AUDIO_ENDPOINT: Guid = Guid::new(
    0x1DA5_D803,
    0xD492,
    0x4EDD,
    [0x8C, 0x23, 0xE0, 0xC0, 0xFF, 0xEE, 0x7F, 0x0E],
);
const FMTID_DEVICE_PROP: Guid = Guid::new(
    0xA45C_254E,
    0xDF1C,
    0x4EFD,
    [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
);
const FMTID_AUDIO_ENGINE: Guid = Guid::new(
    0xF19F_064D,
    0x082C,
    0x4E27,
    [0xBC, 0x73, 0x68, 0x82, 0xA1, 0xBB, 0x8E, 0x4C],
);

/// `PKEY_AudioEndpoint_FormFactor` (`1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E`, pid 0).
pub const PKEY_AUDIO_ENDPOINT_FORM_FACTOR: PropertyKey = PropertyKey {
    fmtid: FMTID_AUDIO_ENDPOINT,
    pid: 0,
};
/// `PKEY_AudioEndpoint_GUID` (`1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E`, pid 4).
pub const PKEY_AUDIO_ENDPOINT_GUID: PropertyKey = PropertyKey {
    fmtid: FMTID_AUDIO_ENDPOINT,
    pid: 4,
};
/// `PKEY_AudioEndpoint_PhysicalSpeakers` (`1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E`, pid 3).
pub const PKEY_AUDIO_ENDPOINT_PHYSICAL_SPEAKERS: PropertyKey = PropertyKey {
    fmtid: FMTID_AUDIO_ENDPOINT,
    pid: 3,
};
/// `PKEY_Device_DeviceDesc` (`A45C254E-DF1C-4EFD-8020-67D146A850E0`, pid 2).
pub const PKEY_DEVICE_DESC: PropertyKey = PropertyKey {
    fmtid: FMTID_DEVICE_PROP,
    pid: 2,
};
/// `PKEY_Device_FriendlyName` (`A45C254E-DF1C-4EFD-8020-67D146A850E0`, pid 14).
pub const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: FMTID_DEVICE_PROP,
    pid: 14,
};
/// `PKEY_AudioEngine_DeviceFormat` (`F19F064D-082C-4E27-BC73-6882A1BB8E4C`, pid 0).
pub const PKEY_AUDIO_ENGINE_DEVICE_FORMAT: PropertyKey = PropertyKey {
    fmtid: FMTID_AUDIO_ENGINE,
    pid: 0,
};
/// `PKEY_AudioEngine_OEMFormat` (`E4870E26-3CC5-4CD2-BA46-CA0A9A70ED04`, pid 3).
pub const PKEY_AUDIO_ENGINE_OEM_FORMAT: PropertyKey = PropertyKey {
    fmtid: Guid::new(
        0xE487_0E26,
        0x3CC5,
        0x4CD2,
        [0xBA, 0x46, 0xCA, 0x0A, 0x9A, 0x70, 0xED, 0x04],
    ),
    pid: 3,
};

const STORE_KEYS: [PropertyKey; 7] = [
    PKEY_AUDIO_ENDPOINT_FORM_FACTOR,
    PKEY_AUDIO_ENDPOINT_PHYSICAL_SPEAKERS,
    PKEY_AUDIO_ENDPOINT_GUID,
    PKEY_DEVICE_DESC,
    PKEY_DEVICE_FRIENDLY_NAME,
    PKEY_AUDIO_ENGINE_DEVICE_FORMAT,
    PKEY_AUDIO_ENGINE_OEM_FORMAT,
];

// ============================================================================
// Periodic Event Pacer (drives event-callback WASAPI & Spatial Audio streams)
// ============================================================================

struct PacerControl {
    stop_lock: Mutex<bool>,
    stop_cv: Condvar,
    running: AtomicBool,
    event_handle: AtomicUsize,
}

/// Target live PipeWire SPSC ring cushion (45 ms ≈ 2160 frames @ 48 kHz, >2 full 1024-frame
/// PipeWire quanta) so PipeWire RT pulls never underrun at startup or across transient jitter.
pub(super) const LIVE_AUDIO_TARGET_CUSHION_MS: u32 = 45;
/// Upper backpressure watermark (110 ms ≈ 5280 frames @ 48 kHz, well below 8192-frame ring cap)
/// preventing ring overflow and sample drops when host wall-clock drifts ahead of PipeWire.
pub(super) const LIVE_AUDIO_MAX_CUSHION_MS: u32 = 110;

/// Optional live PipeWire ring watermarks used by [`PeriodicEventPacer`] to lock producer wakeup
/// cadence to the actual hardware drain rate.
pub(super) struct LiveRingPacerTarget {
    ring: Arc<AudioRingBuffer>,
    channels: u16,
    min_cushion_frames: u32,
    max_cushion_frames: u32,
}

/// Builds a [`LiveRingPacerTarget`] when `sink` is actively connected to PipeWire; returns `None`
/// in [`PipeWireSinkMode::SilentRingFallback`] so deterministic headless tests keep exact period.
pub(super) fn live_ring_target(sink: &PipeWireAudioSink) -> Option<LiveRingPacerTarget> {
    if sink.mode() != PipeWireSinkMode::LivePipeWire {
        return None;
    }
    let fmt = sink.format();
    let rate = u64::from(fmt.sample_rate_hz.max(8_000));
    let min_cushion_frames = ((rate * u64::from(LIVE_AUDIO_TARGET_CUSHION_MS)) / 1_000) as u32;
    let max_cushion_frames = ((rate * u64::from(LIVE_AUDIO_MAX_CUSHION_MS)) / 1_000) as u32;
    Some(LiveRingPacerTarget {
        ring: Arc::clone(sink.ring()),
        channels: fmt.channels.max(1),
        min_cushion_frames,
        max_cushion_frames,
    })
}

/// RAII background audio-period pacer signaling a guest Win32 event handle every `period`
/// while started. Holds only `Weak<HleHostState>` so it never prevents host teardown.
pub(super) struct PeriodicEventPacer {
    control: Arc<PacerControl>,
    worker: Option<JoinHandle<()>>,
}

impl PeriodicEventPacer {
    pub(super) fn start_with_ring(
        host_weak: Weak<HleHostState>,
        period: Duration,
        initial_event: usize,
        thread_name: &str,
        ring_target: Option<LiveRingPacerTarget>,
    ) -> Self {
        let control = Arc::new(PacerControl {
            stop_lock: Mutex::new(false),
            stop_cv: Condvar::new(),
            running: AtomicBool::new(false),
            event_handle: AtomicUsize::new(initial_event),
        });
        let ctrl = Arc::clone(&control);
        let period = period.max(Duration::from_millis(1));
        let worker = thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || run_pacer_loop(host_weak, ctrl, period, ring_target))
            .ok();
        Self { control, worker }
    }

    pub(super) fn set_event_handle(&self, event_handle: usize) {
        self.control
            .event_handle
            .store(event_handle, Ordering::Release);
    }

    pub(super) fn set_running(&self, running: bool) {
        self.control.running.store(running, Ordering::Release);
    }

    /// Signals the configured event immediately on `host` (if non-zero and valid).
    pub(super) fn signal_now(host: &HleHostState, event_handle: usize) {
        if event_handle == 0 {
            return;
        }
        let ev = host.handles.lock().get_event(event_handle);
        if let Some(ev) = ev {
            let _ = ev.set_event();
        }
    }

    pub(super) fn stop_and_join(&mut self) {
        self.control.running.store(false, Ordering::Release);
        {
            let mut stop = self.control.stop_lock.lock();
            *stop = true;
            self.control.stop_cv.notify_all();
        }
        if let Some(h) = self.worker.take()
            && h.thread().id() != thread::current().id()
        {
            let _ = h.join();
        }
    }
}

impl Drop for PeriodicEventPacer {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn run_pacer_loop(
    host_weak: Weak<HleHostState>,
    control: Arc<PacerControl>,
    period: Duration,
    ring_target: Option<LiveRingPacerTarget>,
) {
    let fast_period = (period / 2).max(Duration::from_millis(2));
    let mut next_tick = Instant::now() + period;
    loop {
        let mut stopped = control.stop_lock.lock();
        while !*stopped {
            if Instant::now() >= next_tick {
                break;
            }
            let _ = control.stop_cv.wait_until(&mut stopped, next_tick);
        }
        if *stopped {
            break;
        }
        drop(stopped);

        let Some(host) = host_weak.upgrade() else {
            break;
        };
        let running = control.running.load(Ordering::Acquire);
        let (should_signal, step) = if running && let Some(ref rt) = ring_target {
            let avail = rt.ring.available_frames(rt.channels);
            if avail < rt.min_cushion_frames {
                (true, fast_period)
            } else if avail >= rt.max_cushion_frames {
                (false, period)
            } else {
                (true, period)
            }
        } else {
            (running, period)
        };

        // Advance deadline cleanly without burst catch-up after long pauses.
        let now = Instant::now();
        next_tick = if next_tick + step < now {
            now + step
        } else {
            next_tick + step
        };

        if should_signal {
            let handle = control.event_handle.load(Ordering::Acquire);
            if handle != 0 {
                let ev = host.handles.lock().get_event(handle);
                if let Some(ev) = ev {
                    let _ = ev.set_event();
                }
            }
        }
    }
}

// ============================================================================
// IPropertyStore (8-slot vtable)
// ============================================================================

#[repr(C)]
struct WasapiPropertyStore {
    vtable: *const *const (),
    refs: AtomicU32,
    sink: Arc<Mutex<PipeWireAudioSink>>,
}

fn alloc_co_task_utf16(s: &str) -> *mut u16 {
    let mut wide: Vec<u16> = s.encode_utf16().collect();
    wide.push(0);
    let raw = alloc_co_task_mem(wide.len() * 2).cast::<u16>();
    if raw.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `raw` is a fresh heap allocation of `wide.len() * 2` bytes.
    unsafe { ptr::copy_nonoverlapping(wide.as_ptr(), raw, wide.len()) };
    raw
}

unsafe extern "win64" fn ps_qi(
    this: *mut WasapiPropertyStore,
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
        if *req == IID_IUNKNOWN || *req == IID_IPROPERTY_STORE {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn ps_add_ref(this: *mut WasapiPropertyStore) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn ps_release(this: *mut WasapiPropertyStore) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `spawn_property_store`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn ps_get_count(
    _this: *mut WasapiPropertyStore,
    out_count: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_count, STORE_KEYS.len() as u32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn ps_get_at(
    _this: *mut WasapiPropertyStore,
    index: u32,
    out_key: *mut PropertyKey,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(&key) = STORE_KEYS.get(index as usize) else {
            return E_INVALIDARG;
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_key, key) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn ps_get_value(
    this: *mut WasapiPropertyStore,
    key: *const PropertyKey,
    out_var: *mut PropVariant,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_var.is_null() || !out_var.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_var.write(PropVariant::empty()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(req_key)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let pv = if *req_key == PKEY_AUDIO_ENDPOINT_FORM_FACTOR {
            PropVariant::ui4(FORM_FACTOR_SPEAKERS)
        } else if *req_key == PKEY_AUDIO_ENDPOINT_PHYSICAL_SPEAKERS {
            PropVariant::ui4(0x3)
        } else if *req_key == PKEY_DEVICE_FRIENDLY_NAME || *req_key == PKEY_DEVICE_DESC {
            let p = alloc_co_task_utf16("Leonida PipeWire Audio Output");
            if p.is_null() {
                return E_OUTOFMEMORY;
            }
            PropVariant::lpwstr(p)
        } else if *req_key == PKEY_AUDIO_ENDPOINT_GUID {
            let p = alloc_co_task_utf16("{4C454F4E-4944-4100-5057-415544494F30}");
            if p.is_null() {
                return E_OUTOFMEMORY;
            }
            PropVariant::lpwstr(p)
        } else if *req_key == PKEY_AUDIO_ENGINE_DEVICE_FORMAT
            || *req_key == PKEY_AUDIO_ENGINE_OEM_FORMAT
        {
            let fmt = obj.sink.lock().format();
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
            PropVariant::blob(size_of::<WaveFormatExtensible>() as u32, raw)
        } else {
            PropVariant::empty()
        };
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_var.write(pv) };
        S_OK
    })
}

unsafe extern "win64" fn ps_set_value(
    _this: *mut WasapiPropertyStore,
    _key: *const PropertyKey,
    _var: *const PropVariant,
) -> HResult {
    STG_E_ACCESSDENIED
}

unsafe extern "win64" fn ps_commit(_this: *mut WasapiPropertyStore) -> HResult {
    STG_E_ACCESSDENIED
}

static PROPERTY_STORE_VTABLE: WasapiVtable<8> = WasapiVtable([
    ps_qi as *const (),
    ps_add_ref as *const (),
    ps_release as *const (),
    ps_get_count as *const (), // 3: GetCount
    ps_get_at as *const (),    // 4: GetAt
    ps_get_value as *const (), // 5: GetValue
    ps_set_value as *const (), // 6: SetValue
    ps_commit as *const (),    // 7: Commit
]);

pub(super) fn spawn_property_store(sink: Arc<Mutex<PipeWireAudioSink>>) -> *mut c_void {
    Box::into_raw(Box::new(WasapiPropertyStore {
        vtable: PROPERTY_STORE_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        sink,
    }))
    .cast()
}

// ============================================================================
// IMMEndpoint (4-slot vtable)
// ============================================================================

#[repr(C)]
struct WasapiEndpoint {
    vtable: *const *const (),
    refs: AtomicU32,
}

unsafe extern "win64" fn ep_qi(
    this: *mut WasapiEndpoint,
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
        if *req == IID_IUNKNOWN || *req == IID_IMM_ENDPOINT {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn ep_add_ref(this: *mut WasapiEndpoint) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn ep_release(this: *mut WasapiEndpoint) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `spawn_endpoint`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn ep_get_data_flow(
    _this: *mut WasapiEndpoint,
    out_flow: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_flow, E_RENDER) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

static ENDPOINT_VTABLE: WasapiVtable<4> = WasapiVtable([
    ep_qi as *const (),
    ep_add_ref as *const (),
    ep_release as *const (),
    ep_get_data_flow as *const (), // 3: GetDataFlow
]);

pub(super) fn spawn_endpoint() -> *mut c_void {
    Box::into_raw(Box::new(WasapiEndpoint {
        vtable: ENDPOINT_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
    }))
    .cast()
}

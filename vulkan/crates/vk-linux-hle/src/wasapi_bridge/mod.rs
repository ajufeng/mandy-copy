//! Clean-room COM WASAPI -> [`crate::pipewire_audio::PipeWireAudioSink`] bridge (`extern "win64"`):
//! `CLSID_MMDeviceEnumerator` -> `IMMDeviceEnumerator` -> `IMMDeviceCollection` / `IMMDevice` ->
//! `IAudioClient` -> `IAudioRenderClient`.
//!
//! Enables console audio middleware (e.g., FMOD / Wwise) to enumerate the default render endpoint
//! via `CoCreateInstance`, negotiate PCM/float formats, and push mixed PCM frames directly into
//! the host's PipeWire / silent audio ring buffer.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use vk_d3d12x::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, Guid, HResult, S_OK,
};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::pipewire_audio::PipeWireAudioSink;
use crate::win32_com_misc::Win32Guid;
use crate::win32_heap::{DEFAULT_PROCESS_HEAP_HANDLE, HeapAlloc};
mod client;
pub mod props_pacer;
mod render_client;
pub mod spatial;
mod spatial_stream;

pub use props_pacer::{
    IID_IMM_ENDPOINT, IID_IPROPERTY_STORE, PKEY_AUDIO_ENDPOINT_FORM_FACTOR,
    PKEY_AUDIO_ENDPOINT_GUID, PKEY_AUDIO_ENDPOINT_PHYSICAL_SPEAKERS,
    PKEY_AUDIO_ENGINE_DEVICE_FORMAT, PKEY_AUDIO_ENGINE_OEM_FORMAT, PKEY_DEVICE_DESC,
    PKEY_DEVICE_FRIENDLY_NAME, PropVariant, PropertyKey,
};
pub use spatial::{
    IID_IAUDIO_FORMAT_ENUMERATOR, IID_ISPATIAL_AUDIO_CLIENT, IID_ISPATIAL_AUDIO_CLIENT2,
    IID_ISPATIAL_AUDIO_OBJECT, IID_ISPATIAL_AUDIO_OBJECT_BASE,
    IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
    SPATIAL_BED_MASK_7_1, SPATIAL_OBJECT_FRAMES, SpatialAudioActivationParams,
};

/// `CLSID_MMDeviceEnumerator` (`BCDE0395-E52F-467C-8E3D-C4579291692E`).
pub const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid::new(
    0xBCDE_0395,
    0xE52F,
    0x467C,
    [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
);
/// `IID_IMMDeviceEnumerator` (`A95664D2-9614-4F35-A746-DE8DB63617E6`).
pub const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid::new(
    0xA956_64D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
/// `IID_IMMDeviceCollection` (`0BD7A1BE-7A1A-44DB-8397-CC5392387B5E`).
pub const IID_IMM_DEVICE_COLLECTION: Guid = Guid::new(
    0x0BD7_A1BE,
    0x7A1A,
    0x44DB,
    [0x83, 0x97, 0xCC, 0x53, 0x92, 0x38, 0x7B, 0x5E],
);
/// `IID_IMMDevice` (`D666063F-1587-4E43-81F1-B948E807363F`).
pub const IID_IMM_DEVICE: Guid = Guid::new(
    0xD666_063F,
    0x1587,
    0x4E43,
    [0x81, 0xF1, 0xB9, 0x48, 0xE8, 0x07, 0x36, 0x3F],
);
/// `IID_IAudioClient` (`1CB9AD4C-DBFA-4C32-B178-C2F568A703B2`).
pub const IID_IAUDIO_CLIENT: Guid = Guid::new(
    0x1CB9_AD4C,
    0xDBFA,
    0x4C32,
    [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
);
/// `IID_IAudioClient2` (`726778CD-F60A-4EDA-82DE-E47610CD78AA`).
pub const IID_IAUDIO_CLIENT2: Guid = Guid::new(
    0x7267_78CD,
    0xF60A,
    0x4EDA,
    [0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA],
);
/// `IID_IAudioClient3` (`7ED4EE07-8E67-4CD4-8C1A-2B7A5987AD42`).
pub const IID_IAUDIO_CLIENT3: Guid = Guid::new(
    0x7ED4_EE07,
    0x8E67,
    0x4CD4,
    [0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42],
);
/// `IID_IAudioRenderClient` (`F294ACFC-3146-4483-A7BF-ADDCA7C260E2`).
pub const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::new(
    0xF294_ACFC,
    0x3146,
    0x4483,
    [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
);

pub(super) const IID_IUNKNOWN: Guid = Guid::new(0x0000_0000, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
const E_ACCESSDENIED: HResult = 0x8007_0005u32 as i32;
const HRESULT_ERROR_NOT_FOUND: HResult = 0x8007_0490u32 as i32;
pub(super) const AUDCLNT_E_NOT_INITIALIZED: HResult = 0x8889_0001u32 as i32;
pub(super) const AUDCLNT_E_ALREADY_INITIALIZED: HResult = 0x8889_0002u32 as i32;
pub(super) const AUDCLNT_E_BUFFER_TOO_LARGE: HResult = 0x8889_0006u32 as i32;
pub(super) const AUDCLNT_E_OUT_OF_ORDER: HResult = 0x8889_0007u32 as i32;
pub(super) const AUDCLNT_E_UNSUPPORTED_FORMAT: HResult = 0x8889_0008u32 as i32;
pub(super) const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
pub(super) const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;
const DEVICE_STATE_ACTIVE: u32 = 0x1;
const E_CAPTURE: u32 = 1;
pub(super) const DEFAULT_PERIOD_HNS: i64 = 100_000;
pub(super) const MIN_PERIOD_HNS: i64 = 30_000;
pub(super) const DEFAULT_BUFFER_FRAMES: u32 = 2048;

#[repr(transparent)]
pub(super) struct WasapiVtable<const N: usize>(pub(super) [*const (); N]);
// SAFETY: Static arrays of `extern "win64"` function pointers are immutable and thread-safe.
unsafe impl<const N: usize> Sync for WasapiVtable<N> {}

#[inline]
fn to_guid(g: &Win32Guid) -> Guid {
    Guid::new(g.data1, g.data2, g.data3, g.data4)
}

pub(super) struct RawStagingBuffer {
    pub(super) ptr: *mut u8,
    pub(super) len: usize,
    layout: Layout,
}

// SAFETY: Exclusively owned allocation protected by `AudioClientState` mutex.
unsafe impl Send for RawStagingBuffer {}

impl RawStagingBuffer {
    pub(super) fn new(len: usize) -> Option<Self> {
        let layout = Layout::from_size_align(len.max(16), 16).ok()?;
        // SAFETY: Valid non-zero layout.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return None;
        }
        Some(Self { ptr, len, layout })
    }
}

impl Drop for RawStagingBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: Allocated with `self.layout` in `RawStagingBuffer::new`.
            unsafe { dealloc(self.ptr, self.layout) };
            self.ptr = ptr::null_mut();
        }
    }
}

pub(super) fn alloc_co_task_mem(bytes: usize) -> *mut u8 {
    // HEAP_ZERO_MEMORY = 0x08 on DEFAULT_PROCESS_HEAP_HANDLE so `CoTaskMemFree` reclaims it.
    HeapAlloc(DEFAULT_PROCESS_HEAP_HANDLE, 0x08, bytes).cast::<u8>()
}

// ============================================================================
// IMMDevice, IMMDeviceCollection, IMMDeviceEnumerator
// ============================================================================

#[repr(C)]
struct WasapiDevice {
    vtable: *const *const (),
    refs: AtomicU32,
    sink: Arc<Mutex<PipeWireAudioSink>>,
}

unsafe extern "win64" fn dev_qi(
    this: *mut WasapiDevice,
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
        if *req == IID_IUNKNOWN || *req == IID_IMM_DEVICE {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else if *req == IID_IMM_ENDPOINT {
            let ep = props_pacer::spawn_endpoint();
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(ep) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn dev_add_ref(this: *mut WasapiDevice) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn dev_release(this: *mut WasapiDevice) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `spawn_device`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn dev_activate(
    this: *mut WasapiDevice,
    iid: *const Guid,
    _dw_cls_ctx: u32,
    _params: *mut c_void,
    pp_interface: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_interface.is_null() || !pp_interface.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_interface.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if *req == IID_ISPATIAL_AUDIO_CLIENT || *req == IID_ISPATIAL_AUDIO_CLIENT2 {
            let spatial_client = spatial::spawn_spatial_client(Arc::clone(&obj.sink));
            // SAFETY: Validated non-null and aligned above.
            unsafe { pp_interface.write(spatial_client) };
            S_OK
        } else if *req == IID_IAUDIO_CLIENT
            || *req == IID_IAUDIO_CLIENT2
            || *req == IID_IAUDIO_CLIENT3
            || *req == IID_IUNKNOWN
        {
            let client = client::spawn_audio_client(Arc::clone(&obj.sink));
            // SAFETY: Validated non-null and aligned above.
            unsafe { pp_interface.write(client) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn dev_open_props(
    this: *mut WasapiDevice,
    access: u32,
    pp_props: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_props.is_null() || !pp_props.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_props.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        match access {
            0 => {
                let store = props_pacer::spawn_property_store(Arc::clone(&obj.sink));
                // SAFETY: Validated non-null and aligned above.
                unsafe { pp_props.write(store) };
                S_OK
            }
            1 | 2 => E_ACCESSDENIED,
            _ => E_INVALIDARG,
        }
    })
}

unsafe extern "win64" fn dev_get_id(_this: *mut WasapiDevice, ppstr_id: *mut *mut u16) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if ppstr_id.is_null() || !ppstr_id.is_aligned() {
            return E_POINTER;
        }
        let mut wide: Vec<u16> = "leonida-pipewire-default".encode_utf16().collect();
        wide.push(0);
        let raw = alloc_co_task_mem(wide.len() * 2).cast::<u16>();
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        // SAFETY: `raw` is a fresh heap allocation of `wide.len() * 2` bytes.
        unsafe { ptr::copy_nonoverlapping(wide.as_ptr(), raw, wide.len()) };
        // SAFETY: Validated non-null and aligned above.
        unsafe { ppstr_id.write(raw) };
        S_OK
    })
}

unsafe extern "win64" fn dev_get_state(_this: *mut WasapiDevice, out: *mut u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out, DEVICE_STATE_ACTIVE) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

static DEVICE_VTABLE: WasapiVtable<7> = WasapiVtable([
    dev_qi as *const (),
    dev_add_ref as *const (),
    dev_release as *const (),
    dev_activate as *const (),   // 3: Activate
    dev_open_props as *const (), // 4: OpenPropertyStore
    dev_get_id as *const (),     // 5: GetId
    dev_get_state as *const (),  // 6: GetState
]);

fn spawn_device(sink: Arc<Mutex<PipeWireAudioSink>>) -> *mut c_void {
    Box::into_raw(Box::new(WasapiDevice {
        vtable: DEVICE_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        sink,
    }))
    .cast()
}

#[repr(C)]
struct WasapiCollection {
    vtable: *const *const (),
    refs: AtomicU32,
    sink: Option<Arc<Mutex<PipeWireAudioSink>>>,
}

unsafe extern "win64" fn col_qi(
    this: *mut WasapiCollection,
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
        if *req == IID_IUNKNOWN || *req == IID_IMM_DEVICE_COLLECTION {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn col_add_ref(this: *mut WasapiCollection) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn col_release(this: *mut WasapiCollection) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `enum_audio_endpoints`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn col_get_count(this: *mut WasapiCollection, out: *mut u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let n = u32::from(obj.sink.is_some());
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out, n) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn col_item(
    this: *mut WasapiCollection,
    index: u32,
    out_dev: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_dev.is_null() || !out_dev.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_dev.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if index != 0 {
            return E_INVALIDARG;
        }
        let Some(ref sink) = obj.sink else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_dev.write(spawn_device(Arc::clone(sink))) };
        S_OK
    })
}

static COLLECTION_VTABLE: WasapiVtable<5> = WasapiVtable([
    col_qi as *const (),
    col_add_ref as *const (),
    col_release as *const (),
    col_get_count as *const (), // 3: GetCount
    col_item as *const (),      // 4: Item
]);

#[repr(C)]
struct WasapiEnumerator {
    vtable: *const *const (),
    refs: AtomicU32,
    sink: Arc<Mutex<PipeWireAudioSink>>,
}

unsafe extern "win64" fn enum_qi(
    this: *mut WasapiEnumerator,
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
        if *req == IID_IUNKNOWN || *req == IID_IMM_DEVICE_ENUMERATOR {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn enum_add_ref(this: *mut WasapiEnumerator) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn enum_release(this: *mut WasapiEnumerator) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated via `Box::into_raw` in `create_mm_device_enumerator`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn enum_audio_endpoints(
    this: *mut WasapiEnumerator,
    data_flow: u32,
    _state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_devices.is_null() || !pp_devices.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_devices.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let sink = if data_flow == E_CAPTURE {
            None
        } else {
            Some(Arc::clone(&obj.sink))
        };
        let col = Box::into_raw(Box::new(WasapiCollection {
            vtable: COLLECTION_VTABLE.0.as_ptr(),
            refs: AtomicU32::new(1),
            sink,
        }));
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_devices.write(col.cast()) };
        S_OK
    })
}

unsafe extern "win64" fn enum_get_default_endpoint(
    this: *mut WasapiEnumerator,
    data_flow: u32,
    _role: u32,
    pp_endpoint: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_endpoint.is_null() || !pp_endpoint.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_endpoint.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if data_flow == E_CAPTURE {
            return HRESULT_ERROR_NOT_FOUND;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_endpoint.write(spawn_device(Arc::clone(&obj.sink))) };
        S_OK
    })
}

unsafe extern "win64" fn enum_get_device(
    this: *mut WasapiEnumerator,
    _pwstr_id: *const u16,
    pp_device: *mut *mut c_void,
) -> HResult {
    // SAFETY: Delegates directly to default render endpoint creation.
    unsafe { enum_get_default_endpoint(this, 0, 0, pp_device) }
}

unsafe extern "win64" fn enum_noop_ok(_: *mut WasapiEnumerator, _: *mut c_void) -> HResult {
    S_OK
}

static ENUMERATOR_VTABLE: WasapiVtable<8> = WasapiVtable([
    enum_qi as *const (),
    enum_add_ref as *const (),
    enum_release as *const (),
    enum_audio_endpoints as *const (),      // 3: EnumAudioEndpoints
    enum_get_default_endpoint as *const (), // 4: GetDefaultAudioEndpoint
    enum_get_device as *const (),           // 5: GetDevice
    enum_noop_ok as *const (),              // 6: RegisterEndpointNotificationCallback
    enum_noop_ok as *const (),              // 7: UnregisterEndpointNotificationCallback
]);

/// Entry point invoked by [`crate::win32_com_misc::CoCreateInstance`] for WASAPI classes.
pub(crate) fn try_co_create_wasapi(
    rclsid: *const Win32Guid,
    riid: *const Win32Guid,
    ppv: *mut *mut c_void,
) -> Option<HResult> {
    // SAFETY: Validated non-null and aligned by `checked_ref`.
    let clsid = to_guid(unsafe { checked_ref(rclsid) }?);
    if clsid != CLSID_MM_DEVICE_ENUMERATOR {
        return None;
    }
    if ppv.is_null() || !ppv.is_aligned() {
        return Some(E_POINTER);
    }
    // SAFETY: Validated non-null and aligned by `checked_ref`.
    let Some(req) = (unsafe { checked_ref(riid) }).map(to_guid) else {
        return Some(E_INVALIDARG);
    };
    if req != IID_IUNKNOWN && req != IID_IMM_DEVICE_ENUMERATOR {
        return Some(E_NOINTERFACE);
    }
    Some(with_active_host(E_FAIL, |host| {
        let obj = Box::into_raw(Box::new(WasapiEnumerator {
            vtable: ENUMERATOR_VTABLE.0.as_ptr(),
            refs: AtomicU32::new(1),
            sink: Arc::clone(&host.audio_sink),
        }));
        // SAFETY: Validated non-null and aligned above.
        unsafe { ppv.write(obj.cast()) };
        S_OK
    }))
}

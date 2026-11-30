//! Xbox console DXGI COM chain reachable from `DeviceX::QueryInterface`:
//! `IDXGIDevice{,1,2}` -> `IDXGIAdapter{,1,2,3,4}` -> `IDXGIFactory{,1,2,4}` &
//! `IDXGIOutput{,1..=6}` (including Xbox console slot 21 `GetDisplayModeListX`).
//!
//! Strictly clean-room and vendor-neutral (reports generic virtual GPU metadata with zero
//! hardware vendor IDs or vendor names).

pub mod output;
pub use output::*;

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

use crate::abi::VtableBuilder;
use crate::com::{
    ComClass, ComObject, RawVtable, VtableSlot, com_add_ref, com_release, hand_out_com,
    matches_iid, object_get_private_data, object_set_private_data,
    object_set_private_data_interface,
};
use crate::d3d12_trace;
use crate::device::{DeviceVtable, DeviceXInner, DeviceXObject, hand_out_device_from_state};
use crate::ffi::{checked_ref, checked_write, ffi_guard};
use crate::state::DeviceState;
use crate::types::{
    DEVICE_IIDS, DXGI_ERROR_NOT_FOUND, E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, S_OK,
};

// ============================================================================
// Standard DXGI Interface GUIDs
// ============================================================================

pub const IID_IDXGI_OBJECT: Guid = Guid::new(
    0xaec2_22cb,
    0x1295,
    0x4148,
    [0xa0, 0x3b, 0x45, 0x5c, 0x7c, 0x5a, 0x5c, 0xa8],
);
pub const IID_IDXGI_DEVICE: Guid = Guid::new(
    0x54ec_77fa,
    0x1377,
    0x44e6,
    [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
);
pub const IID_IDXGI_DEVICE1: Guid = Guid::new(
    0x77db_970f,
    0x6276,
    0x48ba,
    [0xba, 0x28, 0x07, 0x01, 0x43, 0xb4, 0x39, 0x2c],
);
pub const IID_IDXGI_DEVICE2: Guid = Guid::new(
    0x0500_8617,
    0xfbfd,
    0x4051,
    [0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9],
);
pub const IID_IDXGI_ADAPTER: Guid = Guid::new(
    0x2411_e7e1,
    0x12ac,
    0x4ccf,
    [0xbd, 0x14, 0x97, 0x98, 0xe8, 0x53, 0x4d, 0xc0],
);
pub const IID_IDXGI_ADAPTER1: Guid = Guid::new(
    0x2903_8f61,
    0x3839,
    0x4626,
    [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
);
pub const IID_IDXGI_ADAPTER2: Guid = Guid::new(
    0x0aa1_ae0a,
    0xfa0e,
    0x4b84,
    [0x86, 0x44, 0xe0, 0x5f, 0xf8, 0xe5, 0xac, 0xb5],
);
pub const IID_IDXGI_ADAPTER3: Guid = Guid::new(
    0x6459_67a4,
    0x1392,
    0x4310,
    [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
);
pub const IID_IDXGI_ADAPTER4: Guid = Guid::new(
    0x3c8d_99d1,
    0x4fbf,
    0x4181,
    [0xa8, 0x2c, 0xaf, 0x66, 0xbf, 0x7b, 0xd2, 0x4e],
);
pub const IID_IDXGI_FACTORY: Guid = Guid::new(
    0x7b71_66ec,
    0x21c7,
    0x44ae,
    [0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69],
);
pub const IID_IDXGI_FACTORY1: Guid = Guid::new(
    0x770a_ae78,
    0xf26f,
    0x4dba,
    [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
);
pub const IID_IDXGI_FACTORY2: Guid = Guid::new(
    0x50c8_3a1c,
    0xe072,
    0x4c48,
    [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
);
pub const IID_IDXGI_FACTORY4: Guid = Guid::new(
    0x1bc6_ea02,
    0xef36,
    0x464f,
    [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
);
pub const IID_IDXGI_OUTPUT: Guid = Guid::new(
    0xae02_eedb,
    0xc735,
    0x4690,
    [0x8d, 0x52, 0x5a, 0x8d, 0xc2, 0x02, 0x13, 0xaa],
);
pub const IID_IDXGI_OUTPUT1: Guid = Guid::new(
    0x00cd_dea8,
    0x939b,
    0x4b83,
    [0xa3, 0x40, 0xa6, 0x85, 0x22, 0x66, 0x66, 0xcc],
);
pub const IID_IDXGI_OUTPUT6: Guid = Guid::new(
    0x0683_46e8,
    0xaaec,
    0x4b84,
    [0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1],
);

pub const DXGI_DEVICE_IIDS: &[Guid] = &[
    IID_IDXGI_DEVICE,
    IID_IDXGI_DEVICE1,
    IID_IDXGI_DEVICE2,
    IID_IDXGI_OBJECT,
];
pub const DXGI_ADAPTER_IIDS: &[Guid] = &[
    IID_IDXGI_ADAPTER,
    IID_IDXGI_ADAPTER1,
    IID_IDXGI_ADAPTER2,
    IID_IDXGI_ADAPTER3,
    IID_IDXGI_ADAPTER4,
    IID_IDXGI_OBJECT,
];
pub const DXGI_FACTORY_IIDS: &[Guid] = &[
    IID_IDXGI_FACTORY,
    IID_IDXGI_FACTORY1,
    IID_IDXGI_FACTORY2,
    IID_IDXGI_FACTORY4,
    IID_IDXGI_OBJECT,
];
pub const DXGI_OUTPUT_IIDS: &[Guid] = &[
    IID_IDXGI_OUTPUT,
    IID_IDXGI_OUTPUT1,
    IID_IDXGI_OUTPUT6,
    IID_IDXGI_OBJECT,
];

/// Returns `true` if `riid` names an `IDXGIDevice*` interface queried from `DeviceX`.
///
/// # Safety
/// `riid` must be null or point to a readable 16-byte [`Guid`].
pub(crate) unsafe fn is_dxgi_device_iid(riid: *const Guid) -> bool {
    // SAFETY: Caller guarantees `riid` is null or readable.
    let Some(g) = (unsafe { checked_ref(riid) }) else {
        return false;
    };
    *g == IID_IDXGI_DEVICE || *g == IID_IDXGI_DEVICE1 || *g == IID_IDXGI_DEVICE2
}

/// Custom `DeviceX::QueryInterface` (slot 0) supporting both `DEVICE_IIDS` and `IDXGIDevice*`.
pub(crate) unsafe extern "win64" fn device_query_interface(
    this: *mut DeviceXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if ppv_out.is_null() {
            return E_POINTER;
        }
        if !ppv_out.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        // SAFETY: Guest supplies valid `riid` when non-null.
        if unsafe { is_dxgi_device_iid(riid) } {
            d3d12_trace!("DeviceX::QueryInterface(IDXGIDevice) -> DxgiDeviceX");
            let obj = ComObject::new_boxed(
                &DXGI_DEVICE_VTABLE,
                DxgiDeviceXInner::new(Arc::clone(&dev.inner.state)),
            );
            // SAFETY: `riid` and `ppv_out` validated above.
            return unsafe { hand_out_com(obj, riid, ppv_out) };
        }
        // SAFETY: Delegates to generic COM `QueryInterface` with validated `this`, `riid`, `ppv_out`.
        unsafe { crate::com::com_query_interface::<DeviceVtable, DeviceXInner>(this, riid, ppv_out) }
    })
}

// ============================================================================
// Standard DXGI Layout Structs (Win64 ABI)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DxgiRational {
    pub numerator: u32,
    pub denominator: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DxgiModeDesc {
    pub width: u32,
    pub height: u32,
    pub refresh_rate: DxgiRational,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
}

/// 32-byte `DXGI_MODE_DESC1` / Xbox console `GetDisplayModeListX` entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DxgiModeDesc1 {
    pub width: u32,
    pub height: u32,
    pub refresh_rate: DxgiRational,
    pub format: u32,
    pub scanline_ordering: u32,
    pub scaling: u32,
    pub stereo: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiAdapterDesc {
    pub description: [u16; 128],
    pub vendor_id: u32,
    pub device_id: u32,
    pub sub_sys_id: u32,
    pub revision: u32,
    pub dedicated_video_memory: usize,
    pub dedicated_system_memory: usize,
    pub shared_system_memory: usize,
    pub adapter_luid_low: u32,
    pub adapter_luid_high: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiAdapterDesc1 {
    pub base: DxgiAdapterDesc,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgiOutputDesc {
    pub device_name: [u16; 32],
    pub desktop_left: i32,
    pub desktop_top: i32,
    pub desktop_right: i32,
    pub desktop_bottom: i32,
    pub attached_to_desktop: i32,
    pub rotation: u32,
    pub monitor: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DxgiQueryVideoMemoryInfo {
    pub budget: u64,
    pub current_usage: u64,
    pub available_for_reservation: u64,
    pub current_reservation: u64,
}

pub(crate) fn fill_utf16_fixed<const N: usize>(text: &str) -> [u16; N] {
    let mut buf = [0u16; N];
    for (dst, ch) in buf.iter_mut().take(N.saturating_sub(1)).zip(text.encode_utf16()) {
        *dst = ch;
    }
    buf
}

fn default_adapter_desc() -> DxgiAdapterDesc {
    DxgiAdapterDesc {
        description: fill_utf16_fixed("Leonida Virtual GPU"),
        vendor_id: 0,
        device_id: 0,
        sub_sys_id: 0,
        revision: 0,
        dedicated_video_memory: 10 * 1024 * 1024 * 1024,
        dedicated_system_memory: 0,
        shared_system_memory: 6 * 1024 * 1024 * 1024,
        adapter_luid_low: 1,
        adapter_luid_high: 0,
    }
}

pub(crate) fn default_mode_desc(format: u32) -> DxgiModeDesc {
    DxgiModeDesc {
        width: 3840,
        height: 2160,
        refresh_rate: DxgiRational {
            numerator: 60,
            denominator: 1,
        },
        format: if format == 0 { 28 } else { format },
        scanline_ordering: 1, // DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE
        scaling: 0,           // DXGI_MODE_SCALING_UNSPECIFIED
    }
}

// ============================================================================
// DxgiDeviceX (IDXGIDevice / IDXGIDevice1 / IDXGIDevice2)
// ============================================================================

pub type DxgiDeviceVtable = RawVtable<24>;
pub type DxgiDeviceXObject = ComObject<DxgiDeviceVtable, DxgiDeviceXInner>;

pub struct DxgiDeviceXInner {
    pub state: Arc<DeviceState>,
    gpu_thread_priority: AtomicI32,
    max_frame_latency: AtomicU32,
}

impl DxgiDeviceXInner {
    fn new(state: Arc<DeviceState>) -> Self {
        Self {
            state,
            gpu_thread_priority: AtomicI32::new(0),
            max_frame_latency: AtomicU32::new(3),
        }
    }
}

impl ComClass for DxgiDeviceXInner {
    const NAME: &'static str = "DxgiDeviceX";
    const IIDS: &'static [Guid] = DXGI_DEVICE_IIDS;
}

unsafe extern "win64" fn dxgi_dev_qi(
    this: *mut DxgiDeviceXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if ppv_out.is_null() {
            return E_POINTER;
        }
        if !ppv_out.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        // SAFETY: Guest supplies valid `riid` when non-null.
        if unsafe { matches_iid(riid, DEVICE_IIDS) } {
            // SAFETY: Delegates to `DeviceX` identity lookup with validated pointers.
            return unsafe {
                hand_out_device_from_state(Arc::clone(&obj.inner.state), riid, ppv_out)
            };
        }
        // SAFETY: Delegates to generic COM `QueryInterface`.
        unsafe { crate::com::com_query_interface(this, riid, ppv_out) }
    })
}

unsafe extern "win64" fn dxgi_dev_get_parent(
    this: *mut DxgiDeviceXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        d3d12_trace!("DxgiDeviceX::GetParent");
        let adapter = ComObject::new_boxed(
            &DXGI_ADAPTER_VTABLE,
            DxgiAdapterXInner {
                state: Arc::clone(&obj.inner.state),
            },
        );
        // SAFETY: Guest supplies valid `riid` and `ppv_out`.
        unsafe { hand_out_com(adapter, riid, ppv_out) }
    })
}

unsafe extern "win64" fn dxgi_dev_get_adapter(
    this: *mut DxgiDeviceXObject,
    pp_adapter: *mut *mut c_void,
) -> HResult {
    // SAFETY: Delegates to `dxgi_dev_get_parent` with static `IID_IDXGI_ADAPTER`.
    unsafe { dxgi_dev_get_parent(this, &IID_IDXGI_ADAPTER, pp_adapter) }
}

unsafe extern "win64" fn dxgi_dev_set_gpu_priority(
    this: *mut DxgiDeviceXObject,
    priority: i32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !(-7..=7).contains(&priority) {
            return E_INVALIDARG;
        }
        obj.inner
            .gpu_thread_priority
            .store(priority, Ordering::Relaxed);
        S_OK
    })
}

unsafe extern "win64" fn dxgi_dev_get_gpu_priority(
    this: *mut DxgiDeviceXObject,
    p_priority: *mut i32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let v = obj.inner.gpu_thread_priority.load(Ordering::Relaxed);
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_priority, v) } {
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_dev_set_max_latency(
    this: *mut DxgiDeviceXObject,
    latency: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if latency > 16 {
            return E_INVALIDARG;
        }
        obj.inner
            .max_frame_latency
            .store(if latency == 0 { 3 } else { latency }, Ordering::Relaxed);
        S_OK
    })
}

unsafe extern "win64" fn dxgi_dev_get_max_latency(
    this: *mut DxgiDeviceXObject,
    p_latency: *mut u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let v = obj.inner.max_frame_latency.load(Ordering::Relaxed);
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_latency, v) } {
            return E_POINTER;
        }
        S_OK
    })
}

pub(crate) const fn build_dxgi_object_base<const N: usize, T: ComClass>() -> VtableBuilder<N> {
    // Note: `IDXGIObject` has slots 3=SetPrivateData, 4=SetPrivateDataInterface, 5=GetPrivateData
    // (different order from `ID3D12Object` 3=Get, 4=Set, 5=SetInterface).
    VtableBuilder::<N>::new_d3d12_object::<T>()
        .with_slot(1, com_add_ref::<RawVtable<N>, T> as VtableSlot)
        .with_slot(2, com_release::<RawVtable<N>, T> as VtableSlot)
        .with_slot(3, object_set_private_data as VtableSlot)
        .with_slot(4, object_set_private_data_interface as VtableSlot)
        .with_slot(5, object_get_private_data as VtableSlot)
}

pub static DXGI_DEVICE_VTABLE: DxgiDeviceVtable = build_dxgi_object_base::<24, DxgiDeviceXInner>()
    .with_slot(0, dxgi_dev_qi as VtableSlot)
    .with_slot(6, dxgi_dev_get_parent as VtableSlot)
    .with_slot(7, dxgi_dev_get_adapter as VtableSlot)
    .with_slot(10, dxgi_dev_set_gpu_priority as VtableSlot)
    .with_slot(11, dxgi_dev_get_gpu_priority as VtableSlot)
    .with_slot(12, dxgi_dev_set_max_latency as VtableSlot)
    .with_slot(13, dxgi_dev_get_max_latency as VtableSlot)
    .build();

// ============================================================================
// DxgiAdapterX (IDXGIAdapter / 1 / 2 / 3 / 4)
// ============================================================================

pub type DxgiAdapterVtable = RawVtable<24>;
pub type DxgiAdapterXObject = ComObject<DxgiAdapterVtable, DxgiAdapterXInner>;

pub struct DxgiAdapterXInner {
    pub state: Arc<DeviceState>,
}

impl ComClass for DxgiAdapterXInner {
    const NAME: &'static str = "DxgiAdapterX";
    const IIDS: &'static [Guid] = DXGI_ADAPTER_IIDS;
}

unsafe extern "win64" fn dxgi_adapter_get_parent(
    this: *mut DxgiAdapterXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        d3d12_trace!("DxgiAdapterX::GetParent");
        let factory = ComObject::new_boxed(
            &DXGI_FACTORY_VTABLE,
            DxgiFactoryXInner {
                state: Arc::clone(&obj.inner.state),
            },
        );
        // SAFETY: Guest supplies valid `riid` and `ppv_out`.
        unsafe { hand_out_com(factory, riid, ppv_out) }
    })
}

unsafe extern "win64" fn dxgi_adapter_enum_outputs(
    this: *mut DxgiAdapterXObject,
    index: u32,
    pp_output: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if pp_output.is_null() {
            return E_POINTER;
        }
        if index != 0 {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(pp_output, std::ptr::null_mut()) };
            return DXGI_ERROR_NOT_FOUND;
        }
        d3d12_trace!("DxgiAdapterX::EnumOutputs(0) -> DxgiOutputX");
        let output = ComObject::new_boxed(
            &DXGI_OUTPUT_VTABLE,
            DxgiOutputXInner {
                state: Arc::clone(&obj.inner.state),
            },
        );
        // SAFETY: Guest supplies valid `pp_output`.
        unsafe { hand_out_com(output, &IID_IDXGI_OUTPUT, pp_output) }
    })
}

unsafe extern "win64" fn dxgi_adapter_get_desc(
    this: *mut DxgiAdapterXObject,
    p_desc: *mut DxgiAdapterDesc,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_desc, default_adapter_desc()) } {
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_adapter_get_desc1(
    this: *mut DxgiAdapterXObject,
    p_desc: *mut DxgiAdapterDesc1,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        let desc1 = DxgiAdapterDesc1 {
            base: default_adapter_desc(),
            flags: 0,
            _pad: 0,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_desc, desc1) } {
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_adapter_check_interface_support(
    this: *mut DxgiAdapterXObject,
    _guid: *const Guid,
    p_umd_version: *mut i64,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        if !p_umd_version.is_null() {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(p_umd_version, 1) };
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_adapter_query_video_memory_info(
    this: *mut DxgiAdapterXObject,
    _node_index: u32,
    _segment_group: u32,
    p_info: *mut DxgiQueryVideoMemoryInfo,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        let info = DxgiQueryVideoMemoryInfo {
            budget: 10 * 1024 * 1024 * 1024,
            current_usage: 0,
            available_for_reservation: 5 * 1024 * 1024 * 1024,
            current_reservation: 0,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_info, info) } {
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_adapter_set_video_memory_reservation(
    this: *mut DxgiAdapterXObject,
    _node_index: u32,
    _segment_group: u32,
    _reservation: u64,
) -> HResult {
    ffi_guard(E_FAIL, || if this.is_null() { E_INVALIDARG } else { S_OK })
}

pub static DXGI_ADAPTER_VTABLE: DxgiAdapterVtable =
    build_dxgi_object_base::<24, DxgiAdapterXInner>()
        .with_slot(6, dxgi_adapter_get_parent as VtableSlot)
        .with_slot(7, dxgi_adapter_enum_outputs as VtableSlot)
        .with_slot(8, dxgi_adapter_get_desc as VtableSlot)
        .with_slot(9, dxgi_adapter_check_interface_support as VtableSlot)
        .with_slot(10, dxgi_adapter_get_desc1 as VtableSlot)
        .with_slot(14, dxgi_adapter_query_video_memory_info as VtableSlot)
        .with_slot(15, dxgi_adapter_set_video_memory_reservation as VtableSlot)
        .build();


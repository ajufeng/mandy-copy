//! `DxgiFactoryX` (`IDXGIFactory{,1,2,4}`) and `DxgiOutputX` (`IDXGIOutput{,1,6}` + Xbox console
//! slot 21 `GetDisplayModeListX`).

use std::ffi::c_void;
use std::sync::Arc;

use crate::com::{ComClass, ComObject, RawVtable, VtableSlot, hand_out_com};
use crate::dxgi::{
    DXGI_ADAPTER_VTABLE, DXGI_FACTORY_IIDS, DXGI_OUTPUT_IIDS, DxgiAdapterXInner, DxgiModeDesc,
    DxgiModeDesc1, DxgiOutputDesc, IID_IDXGI_ADAPTER1, build_dxgi_object_base, default_mode_desc,
    fill_utf16_fixed,
};
use crate::ffi::{checked_mut, checked_ref, checked_write, ffi_guard};
use crate::state::DeviceState;
use crate::types::{
    DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER,
    Guid, HResult, S_OK,
};

// ============================================================================
// DxgiFactoryX (IDXGIFactory / 1 / 2 / 4)
// ============================================================================

pub type DxgiFactoryVtable = RawVtable<32>;
pub type DxgiFactoryXObject = ComObject<DxgiFactoryVtable, DxgiFactoryXInner>;

pub struct DxgiFactoryXInner {
    pub state: Arc<DeviceState>,
}

impl ComClass for DxgiFactoryXInner {
    const NAME: &'static str = "DxgiFactoryX";
    const IIDS: &'static [Guid] = DXGI_FACTORY_IIDS;
}

unsafe extern "win64" fn dxgi_factory_get_parent(
    _this: *mut DxgiFactoryXObject,
    _riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(ppv_out, std::ptr::null_mut()) };
        E_NOINTERFACE
    })
}

unsafe extern "win64" fn dxgi_factory_enum_adapters(
    this: *mut DxgiFactoryXObject,
    index: u32,
    pp_adapter: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if pp_adapter.is_null() {
            return E_POINTER;
        }
        if index != 0 {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(pp_adapter, std::ptr::null_mut()) };
            return DXGI_ERROR_NOT_FOUND;
        }
        let adapter = ComObject::new_boxed(
            &DXGI_ADAPTER_VTABLE,
            DxgiAdapterXInner {
                state: Arc::clone(&obj.inner.state),
            },
        );
        // SAFETY: Guest supplies valid `pp_adapter`.
        unsafe { hand_out_com(adapter, &IID_IDXGI_ADAPTER1, pp_adapter) }
    })
}

unsafe extern "win64" fn dxgi_factory_enum_adapter_by_luid(
    this: *mut DxgiFactoryXObject,
    _luid: u64,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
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

pub static DXGI_FACTORY_VTABLE: DxgiFactoryVtable =
    build_dxgi_object_base::<32, DxgiFactoryXInner>()
        .with_slot(6, dxgi_factory_get_parent as VtableSlot)
        .with_slot(7, dxgi_factory_enum_adapters as VtableSlot)
        .with_slot(12, dxgi_factory_enum_adapters as VtableSlot)
        .with_slot(26, dxgi_factory_enum_adapter_by_luid as VtableSlot)
        .build();

// ============================================================================
// DxgiOutputX (IDXGIOutput / 1 / 6 + Xbox console slot 21 GetDisplayModeListX)
// ============================================================================

pub type DxgiOutputVtable = RawVtable<32>;
pub type DxgiOutputXObject = ComObject<DxgiOutputVtable, DxgiOutputXInner>;

pub struct DxgiOutputXInner {
    pub state: Arc<DeviceState>,
}

impl ComClass for DxgiOutputXInner {
    const NAME: &'static str = "DxgiOutputX";
    const IIDS: &'static [Guid] = DXGI_OUTPUT_IIDS;
}

unsafe extern "win64" fn dxgi_output_get_parent(
    this: *mut DxgiOutputXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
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

unsafe extern "win64" fn dxgi_output_get_desc(
    this: *mut DxgiOutputXObject,
    p_desc: *mut DxgiOutputDesc,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        let desc = DxgiOutputDesc {
            device_name: fill_utf16_fixed("\\\\.\\DISPLAY1"),
            desktop_left: 0,
            desktop_top: 0,
            desktop_right: 3840,
            desktop_bottom: 2160,
            attached_to_desktop: 1,
            rotation: 1, // DXGI_MODE_ROTATION_IDENTITY
            monitor: 1,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_desc, desc) } {
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_output_get_display_mode_list(
    this: *mut DxgiOutputXObject,
    enum_format: u32,
    _flags: u32,
    p_num_modes: *mut u32,
    p_desc: *mut DxgiModeDesc,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(num_ref) = (unsafe { checked_mut(p_num_modes) }) else {
            return E_INVALIDARG;
        };
        if p_desc.is_null() {
            *num_ref = 1;
            return S_OK;
        }
        if *num_ref == 0 {
            return DXGI_ERROR_MORE_DATA;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_desc, default_mode_desc(enum_format)) } {
            return E_INVALIDARG;
        }
        *num_ref = 1;
        S_OK
    })
}

unsafe extern "win64" fn dxgi_output_get_display_mode_list1(
    this: *mut DxgiOutputXObject,
    enum_format: u32,
    _flags: u32,
    p_num_modes: *mut u32,
    p_desc: *mut DxgiModeDesc1,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(num_ref) = (unsafe { checked_mut(p_num_modes) }) else {
            return E_INVALIDARG;
        };
        if p_desc.is_null() {
            *num_ref = 1;
            return S_OK;
        }
        if *num_ref == 0 {
            return DXGI_ERROR_MORE_DATA;
        }
        let base = default_mode_desc(enum_format);
        let m1 = DxgiModeDesc1 {
            width: base.width,
            height: base.height,
            refresh_rate: base.refresh_rate,
            format: base.format,
            scanline_ordering: base.scanline_ordering,
            scaling: base.scaling,
            stereo: 0,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_desc, m1) } {
            return E_INVALIDARG;
        }
        *num_ref = 1;
        S_OK
    })
}

unsafe extern "win64" fn dxgi_output_find_closest_mode(
    this: *mut DxgiOutputXObject,
    p_mode_to_match: *const DxgiModeDesc,
    p_closest_match: *mut DxgiModeDesc,
    _concerned_device: *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let fmt = unsafe { checked_ref(p_mode_to_match) }.map_or(28, |m| m.format);
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_closest_match, default_mode_desc(fmt)) } {
            return E_POINTER;
        }
        S_OK
    })
}

unsafe extern "win64" fn dxgi_output_wait_for_vblank(this: *mut DxgiOutputXObject) -> HResult {
    ffi_guard(E_FAIL, || if this.is_null() { E_INVALIDARG } else { S_OK })
}

pub static DXGI_OUTPUT_VTABLE: DxgiOutputVtable = build_dxgi_object_base::<32, DxgiOutputXInner>()
    .with_slot(6, dxgi_output_get_parent as VtableSlot)
    .with_slot(7, dxgi_output_get_desc as VtableSlot)
    .with_slot(8, dxgi_output_get_display_mode_list as VtableSlot)
    .with_slot(9, dxgi_output_find_closest_mode as VtableSlot)
    .with_slot(10, dxgi_output_wait_for_vblank as VtableSlot)
    .with_slot(19, dxgi_output_get_display_mode_list1 as VtableSlot)
    .with_slot(21, dxgi_output_get_display_mode_list1 as VtableSlot)
    .build();

//! Clean-room local-only `IMFAttributes` and `IMFMediaType` COM objects (`extern "win64"`).

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_utf16_z};
use super::{
    E_NOTIMPL, IID_IMF_ATTRIBUTES, IID_IMF_MEDIA_TYPE, IID_IUNKNOWN, MAX_URL_UNITS,
    MF_E_ATTRIBUTENOTFOUND, MF_E_INVALIDTYPE, MF_MT_MAJOR_TYPE, MfVtable,
};

const MF_ATTRIBUTE_UINT32: u32 = 19;
const MF_ATTRIBUTE_UINT64: u32 = 21;
const MF_ATTRIBUTE_DOUBLE: u32 = 5;
const MF_ATTRIBUTE_GUID: u32 = 72;
const MF_ATTRIBUTE_STRING: u32 = 31;
const MF_ATTRIBUTE_BLOB: u32 = 0x1011;

// ============================================================================
// IMFAttributes & IMFMediaType
// ============================================================================

#[derive(Clone)]
enum MfAttrValue {
    Uint32(u32),
    Uint64(u64),
    Double(f64),
    Guid(Guid),
    String(Vec<u16>),
    Blob(Vec<u8>),
}

impl MfAttrValue {
    fn mf_type(&self) -> u32 {
        match self {
            Self::Uint32(_) => MF_ATTRIBUTE_UINT32,
            Self::Uint64(_) => MF_ATTRIBUTE_UINT64,
            Self::Double(_) => MF_ATTRIBUTE_DOUBLE,
            Self::Guid(_) => MF_ATTRIBUTE_GUID,
            Self::String(_) => MF_ATTRIBUTE_STRING,
            Self::Blob(_) => MF_ATTRIBUTE_BLOB,
        }
    }
}

#[repr(C)]
struct MfAttributesObject {
    vtable: *const *const (),
    refs: AtomicU32,
    is_media_type: bool,
    attrs: Mutex<FxHashMap<Guid, MfAttrValue>>,
}

unsafe extern "win64" fn attr_qi(
    this: *mut MfAttributesObject,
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
        let ok = *req == IID_IUNKNOWN
            || *req == IID_IMF_ATTRIBUTES
            || (obj.is_media_type && *req == IID_IMF_MEDIA_TYPE);
        if ok {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn attr_add_ref(this: *mut MfAttributesObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn attr_release(this: *mut MfAttributesObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Heap-allocated via `Box::into_raw` in `create_attributes_obj`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn attr_not_impl(_: *mut MfAttributesObject) -> HResult {
    E_NOTIMPL
}

unsafe extern "win64" fn attr_get_item_type(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out_type: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        let Some(v) = guard.get(k) else {
            return MF_E_ATTRIBUTENOTFOUND;
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_type, v.mf_type()) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn attr_get_u32(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        match guard.get(k) {
            Some(MfAttrValue::Uint32(v)) => {
                // SAFETY: `checked_write` validates non-null and alignment.
                if unsafe { checked_write(out, *v) } {
                    S_OK
                } else {
                    E_POINTER
                }
            }
            Some(_) => MF_E_INVALIDTYPE,
            None => MF_E_ATTRIBUTENOTFOUND,
        }
    })
}

unsafe extern "win64" fn attr_get_u64(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out: *mut u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        match guard.get(k) {
            Some(MfAttrValue::Uint64(v)) => {
                // SAFETY: `checked_write` validates non-null and alignment.
                if unsafe { checked_write(out, *v) } {
                    S_OK
                } else {
                    E_POINTER
                }
            }
            Some(_) => MF_E_INVALIDTYPE,
            None => MF_E_ATTRIBUTENOTFOUND,
        }
    })
}

unsafe extern "win64" fn attr_get_double(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out: *mut f64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        match guard.get(k) {
            Some(MfAttrValue::Double(v)) => {
                // SAFETY: `checked_write` validates non-null and alignment.
                if unsafe { checked_write(out, *v) } {
                    S_OK
                } else {
                    E_POINTER
                }
            }
            Some(_) => MF_E_INVALIDTYPE,
            None => MF_E_ATTRIBUTENOTFOUND,
        }
    })
}

unsafe extern "win64" fn attr_get_guid(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out: *mut Guid,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        match guard.get(k) {
            Some(MfAttrValue::Guid(v)) => {
                // SAFETY: `checked_write` validates non-null and alignment.
                if unsafe { checked_write(out, *v) } {
                    S_OK
                } else {
                    E_POINTER
                }
            }
            Some(_) => MF_E_INVALIDTYPE,
            None => MF_E_ATTRIBUTENOTFOUND,
        }
    })
}

unsafe extern "win64" fn attr_get_str_len(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out_len: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        match guard.get(k) {
            Some(MfAttrValue::String(v)) => {
                // SAFETY: `checked_write` validates non-null and alignment.
                if unsafe { checked_write(out_len, v.len() as u32) } {
                    S_OK
                } else {
                    E_POINTER
                }
            }
            Some(_) => MF_E_INVALIDTYPE,
            None => MF_E_ATTRIBUTENOTFOUND,
        }
    })
}

unsafe extern "win64" fn attr_get_str(
    this: *mut MfAttributesObject,
    key: *const Guid,
    buf: *mut u16,
    buf_cap: u32,
    out_len: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        if buf.is_null() || !buf.is_aligned() {
            return E_POINTER;
        }
        let guard = obj.attrs.lock();
        let Some(val) = guard.get(k) else {
            return MF_E_ATTRIBUTENOTFOUND;
        };
        let MfAttrValue::String(units) = val else {
            return MF_E_INVALIDTYPE;
        };
        if (buf_cap as usize) < units.len() + 1 {
            return crate::xgameruntime::HRESULT_INSUFFICIENT_BUFFER;
        }
        // SAFETY: `buf` is non-null, aligned, and holds `units.len() + 1` UTF-16 units.
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
            buf.add(units.len()).write(0);
        }
        if !out_len.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(out_len, units.len() as u32) };
        }
        S_OK
    })
}

unsafe extern "win64" fn attr_get_blob_size(
    this: *mut MfAttributesObject,
    key: *const Guid,
    out_size: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        let guard = obj.attrs.lock();
        match guard.get(k) {
            Some(MfAttrValue::Blob(b)) => {
                // SAFETY: `checked_write` validates non-null and alignment.
                if unsafe { checked_write(out_size, b.len() as u32) } {
                    S_OK
                } else {
                    E_POINTER
                }
            }
            Some(_) => MF_E_INVALIDTYPE,
            None => MF_E_ATTRIBUTENOTFOUND,
        }
    })
}

unsafe extern "win64" fn attr_get_blob(
    this: *mut MfAttributesObject,
    key: *const Guid,
    buf: *mut u8,
    buf_size: u32,
    out_size: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        if buf.is_null() {
            return E_POINTER;
        }
        let guard = obj.attrs.lock();
        let Some(val) = guard.get(k) else {
            return MF_E_ATTRIBUTENOTFOUND;
        };
        let MfAttrValue::Blob(b) = val else {
            return MF_E_INVALIDTYPE;
        };
        if (buf_size as usize) < b.len() {
            return crate::xgameruntime::HRESULT_INSUFFICIENT_BUFFER;
        }
        // SAFETY: `buf` is non-null with at least `b.len()` writable bytes.
        unsafe { ptr::copy_nonoverlapping(b.as_ptr(), buf, b.len()) };
        if !out_size.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(out_size, b.len() as u32) };
        }
        S_OK
    })
}

unsafe extern "win64" fn attr_delete_item(
    this: *mut MfAttributesObject,
    key: *const Guid,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        obj.attrs.lock().remove(k);
        S_OK
    })
}

unsafe extern "win64" fn attr_delete_all(this: *mut MfAttributesObject) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.attrs.lock().clear();
        S_OK
    })
}

unsafe extern "win64" fn attr_set_u32(
    this: *mut MfAttributesObject,
    key: *const Guid,
    value: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        obj.attrs.lock().insert(*k, MfAttrValue::Uint32(value));
        S_OK
    })
}

unsafe extern "win64" fn attr_set_u64(
    this: *mut MfAttributesObject,
    key: *const Guid,
    value: u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        obj.attrs.lock().insert(*k, MfAttrValue::Uint64(value));
        S_OK
    })
}

unsafe extern "win64" fn attr_set_double(
    this: *mut MfAttributesObject,
    key: *const Guid,
    value: f64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        obj.attrs.lock().insert(*k, MfAttrValue::Double(value));
        S_OK
    })
}

unsafe extern "win64" fn attr_set_guid(
    this: *mut MfAttributesObject,
    key: *const Guid,
    value: *const Guid,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k), Some(v)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(key) },
            unsafe { checked_ref(value) },
        ) else {
            return E_INVALIDARG;
        };
        obj.attrs.lock().insert(*k, MfAttrValue::Guid(*v));
        S_OK
    })
}

unsafe extern "win64" fn attr_set_str(
    this: *mut MfAttributesObject,
    key: *const Guid,
    value: *const u16,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        // SAFETY: Bounded NUL-terminated UTF-16 read.
        let Some(text) = (unsafe { read_utf16_z(value, MAX_URL_UNITS) }) else {
            return E_INVALIDARG;
        };
        obj.attrs
            .lock()
            .insert(*k, MfAttrValue::String(text.encode_utf16().collect()));
        S_OK
    })
}

unsafe extern "win64" fn attr_set_blob(
    this: *mut MfAttributesObject,
    key: *const Guid,
    buf: *const u8,
    size: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(k)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(key) })
        else {
            return E_INVALIDARG;
        };
        if buf.is_null() && size > 0 {
            return E_INVALIDARG;
        }
        let bytes = if size == 0 {
            Vec::new()
        } else {
            // SAFETY: Caller supplies `size` readable bytes at `buf`.
            unsafe { std::slice::from_raw_parts(buf, size as usize) }.to_vec()
        };
        obj.attrs.lock().insert(*k, MfAttrValue::Blob(bytes));
        S_OK
    })
}

unsafe extern "win64" fn attr_noop_ok(_: *mut MfAttributesObject) -> HResult {
    S_OK
}

unsafe extern "win64" fn attr_get_count(this: *mut MfAttributesObject, out: *mut u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let count = obj.attrs.lock().len() as u32;
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out, count) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn mt_get_major_type(
    this: *mut MfAttributesObject,
    out_guid: *mut Guid,
) -> HResult {
    // SAFETY: Delegates to `attr_get_guid` with static `MF_MT_MAJOR_TYPE` key.
    unsafe { attr_get_guid(this, &MF_MT_MAJOR_TYPE, out_guid) }
}

unsafe extern "win64" fn mt_is_compressed(
    _this: *mut MfAttributesObject,
    out_bool: *mut i32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_bool, 0) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

static MEDIA_TYPE_VTABLE: MfVtable<38> = MfVtable([
    attr_qi as *const (),             // 0: QueryInterface
    attr_add_ref as *const (),        // 1: AddRef
    attr_release as *const (),        // 2: Release
    attr_not_impl as *const (),       // 3: GetItem
    attr_get_item_type as *const (),  // 4: GetItemType
    attr_not_impl as *const (),       // 5: CompareItem
    attr_not_impl as *const (),       // 6: Compare
    attr_get_u32 as *const (),        // 7: GetUINT32
    attr_get_u64 as *const (),        // 8: GetUINT64
    attr_get_double as *const (),     // 9: GetDouble
    attr_get_guid as *const (),       // 10: GetGUID
    attr_get_str_len as *const (),    // 11: GetStringLength
    attr_get_str as *const (),        // 12: GetString
    attr_not_impl as *const (),       // 13: GetAllocatedString
    attr_get_blob_size as *const (),  // 14: GetBlobSize
    attr_get_blob as *const (),       // 15: GetBlob
    attr_not_impl as *const (),       // 16: GetAllocatedBlob
    attr_not_impl as *const (),       // 17: GetUnknown
    attr_not_impl as *const (),       // 18: SetItem
    attr_delete_item as *const (),    // 19: DeleteItem
    attr_delete_all as *const (),     // 20: DeleteAllItems
    attr_set_u32 as *const (),        // 21: SetUINT32
    attr_set_u64 as *const (),        // 22: SetUINT64
    attr_set_double as *const (),     // 23: SetDouble
    attr_set_guid as *const (),       // 24: SetGUID
    attr_set_str as *const (),        // 25: SetString
    attr_set_blob as *const (),       // 26: SetBlob
    attr_not_impl as *const (),       // 27: SetUnknown
    attr_noop_ok as *const (),        // 28: LockStore
    attr_noop_ok as *const (),        // 29: UnlockStore
    attr_get_count as *const (),      // 30: GetCount
    attr_not_impl as *const (),       // 31: GetItemByIndex
    attr_not_impl as *const (),       // 32: CopyAllItems
    mt_get_major_type as *const (),   // 33: IMFMediaType::GetMajorType
    mt_is_compressed as *const (),    // 34: IMFMediaType::IsCompressedFormat
    attr_not_impl as *const (),       // 35: IMFMediaType::IsEqual
    attr_not_impl as *const (),       // 36: IMFMediaType::GetRepresentation
    attr_not_impl as *const (),       // 37: IMFMediaType::FreeRepresentation
]);

pub(super) fn create_attributes_obj(is_media_type: bool, out: *mut *mut c_void) -> HResult {
    if out.is_null() || !out.is_aligned() {
        return E_POINTER;
    }
    let obj = Box::new(MfAttributesObject {
        vtable: MEDIA_TYPE_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        is_media_type,
        attrs: Mutex::new(FxHashMap::default()),
    });
    // SAFETY: Validated non-null and aligned above.
    unsafe { out.write(Box::into_raw(obj).cast()) };
    S_OK
}


//! Unversioned `D3D12SerializeRootSignature`, `D3D12CreateRootSignatureDeserializer`, and
//! `IID_ID3D12Device` data export backing [`super::d3d12_ext`] (`extern "win64"`).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;

use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, RawVtable, S_OK,
    VtableSlot, com_add_ref, com_query_interface, com_release,
};

use crate::abi::{checked_ref, hle_ffi_guard};
use crate::xbox_shims_dispatch::d3d12_ext::{
    D3D12SerializeVersionedRootSignature, D3d12VersionedRootSignatureDesc,
};

/// Standard `IID_ID3D12Device` data export (`{189819f1-1db6-4b57-be54-1821339b85f7}`).
pub static IID_ID3D12_DEVICE_DATA: Guid = vk_d3d12x::IID_ID3D12_DEVICE;

/// `ID3D12RootSignatureDeserializer` COM GUID (`{34AB647B-3CC8-46AC-841B-C0965645C046}`).
pub const IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER: Guid = Guid::new(
    0x34AB_647B,
    0x3CC8,
    0x46AC,
    [0x84, 0x1B, 0xC0, 0x96, 0x56, 0x45, 0xC0, 0x46],
);

/// Win64 ABI layout of unversioned `D3D12_ROOT_SIGNATURE_DESC` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12RootSignatureDesc {
    pub num_parameters: u32,
    pub _pad0: u32,
    pub p_parameters: *const c_void,
    pub num_static_samplers: u32,
    pub _pad1: u32,
    pub p_static_samplers: *const c_void,
    pub flags: u32,
    pub _pad2: u32,
}

impl Default for D3d12RootSignatureDesc {
    fn default() -> Self {
        Self {
            num_parameters: 0,
            _pad0: 0,
            p_parameters: ptr::null(),
            num_static_samplers: 0,
            _pad1: 0,
            p_static_samplers: ptr::null(),
            flags: 0,
            _pad2: 0,
        }
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature` (`extern "win64"`).
///
/// # Safety
/// `p_root_signature`, `pp_blob`, and optional `pp_error_blob` must obey Win64 COM pointer contracts.
pub unsafe extern "win64" fn D3D12SerializeRootSignature(
    p_root_signature: *const D3d12RootSignatureDesc,
    version: u32,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(desc) = (unsafe { checked_ref(p_root_signature) }) else {
            return E_INVALIDARG;
        };
        let versioned = D3d12VersionedRootSignatureDesc {
            version,
            _pad0: 0,
            num_parameters: desc.num_parameters,
            _pad1: 0,
            p_parameters: desc.p_parameters,
            num_static_samplers: desc.num_static_samplers,
            _pad2: 0,
            p_static_samplers: desc.p_static_samplers,
            flags: desc.flags,
            _pad3: 0,
        };
        // SAFETY: Delegates to `D3D12SerializeVersionedRootSignature` with stack-owned `versioned`.
        unsafe { D3D12SerializeVersionedRootSignature(&versioned, pp_blob, pp_error_blob) }
    })
}

struct RootSigDeserializerInner {
    desc: D3d12RootSignatureDesc,
}

impl ComClass for RootSigDeserializerInner {
    const NAME: &'static str = "ID3D12RootSignatureDeserializer";
    const IIDS: &'static [Guid] = &[IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER];
}

type RootSigDeserializerVtable = RawVtable<4>;
type RootSigDeserializerObject = ComObject<RootSigDeserializerVtable, RootSigDeserializerInner>;

unsafe extern "win64" fn rs_deser_get_desc(
    this: *mut RootSigDeserializerObject,
) -> *const D3d12RootSignatureDesc {
    hle_ffi_guard(ptr::null(), || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(ptr::null(), |obj| &raw const obj.inner.desc)
    })
}

static ROOT_SIG_DESER_VTABLE: RootSigDeserializerVtable = RawVtable([
    com_query_interface::<RootSigDeserializerVtable, RootSigDeserializerInner> as VtableSlot,
    com_add_ref::<RootSigDeserializerVtable, RootSigDeserializerInner> as VtableSlot,
    com_release::<RootSigDeserializerVtable, RootSigDeserializerInner> as VtableSlot,
    rs_deser_get_desc as VtableSlot, // 3: GetRootSignatureDesc
]);

fn parse_rts0_flags(blob: &[u8]) -> Option<u32> {
    if blob.len() < 24 {
        return None;
    }
    let rts0 = if &blob[0..4] == b"DXBC" && blob.len() >= 36 {
        let count = u32::from_le_bytes(blob[28..32].try_into().ok()?) as usize;
        let mut found = None;
        for i in 0..count.min(32) {
            let off_pos = 32 + i * 4;
            if off_pos + 4 > blob.len() {
                break;
            }
            let chunk_off = u32::from_le_bytes(blob[off_pos..off_pos + 4].try_into().ok()?) as usize;
            if chunk_off + 8 <= blob.len() && &blob[chunk_off..chunk_off + 4] == b"RTS0" {
                let len = u32::from_le_bytes(blob[chunk_off + 4..chunk_off + 8].try_into().ok()?) as usize;
                let start = chunk_off + 8;
                if start + len <= blob.len() {
                    found = Some(&blob[start..start + len]);
                }
                break;
            }
        }
        found?
    } else {
        blob
    };
    if rts0.len() < 24 {
        return None;
    }
    Some(u32::from_le_bytes(rts0[20..24].try_into().ok()?))
}

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer` (`extern "win64"`).
///
/// # Safety
/// `p_src_data` must be readable for `src_data_size_in_bytes`; `pp_deserializer` must be aligned.
pub unsafe extern "win64" fn D3D12CreateRootSignatureDeserializer(
    p_src_data: *const c_void,
    src_data_size_in_bytes: usize,
    p_root_signature_deserializer_interface: *const Guid,
    pp_root_signature_deserializer: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_root_signature_deserializer.is_null() {
            return E_POINTER;
        }
        if !pp_root_signature_deserializer.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_root_signature_deserializer.write(ptr::null_mut()) };
        const MAX_ROOT_SIG_BLOB_BYTES: usize = 64 * 1024 * 1024;
        if p_src_data.is_null() || !(24..=MAX_ROOT_SIG_BLOB_BYTES).contains(&src_data_size_in_bytes)
        {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and length >= 24; caller supplies serialized root signature blob.
        let bytes = unsafe {
            std::slice::from_raw_parts(p_src_data.cast::<u8>(), src_data_size_in_bytes)
        };
        let Some(flags) = parse_rts0_flags(bytes) else {
            return E_INVALIDARG;
        };
        let obj = Box::into_raw(ComObject::new_boxed(
            &ROOT_SIG_DESER_VTABLE,
            RootSigDeserializerInner {
                desc: D3d12RootSignatureDesc {
                    flags,
                    ..D3d12RootSignatureDesc::default()
                },
            },
        ));
        if !p_root_signature_deserializer_interface.is_null() {
            // SAFETY: `obj` is a valid freshly-allocated `RootSigDeserializerObject`.
            let hr = unsafe {
                com_query_interface(
                    obj,
                    p_root_signature_deserializer_interface,
                    pp_root_signature_deserializer,
                )
            };
            // SAFETY: Release initial ownership reference so caller owns the single QI ref (or frees on err).
            unsafe { com_release(obj) };
            return hr;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { pp_root_signature_deserializer.write(obj.cast()) };
        S_OK
    })
}

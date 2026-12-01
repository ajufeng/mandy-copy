//! Native Linux x86-64 **`extern "win64"`** `d3d12_x.dll` / `d3d12_xs.dll` and
//! `XboxBvhBuilder.dll` bridge forwarding directly to `vk-d3d12x`.
//!
//! Creates real `DeviceX` COM objects (`extern "win64"` vtable) callable directly from guest
//! Win64 machine code with zero intermediate C++ or Wine layers.

use std::ffi::c_void;

use vk_d3d12x::{
    D3d12BuildRaytracingAsDesc, D3d12BuildRaytracingAsInputs, D3d12RaytracingAsPostbuildInfoDesc,
    D3d12RaytracingAsPrebuildInfo, D3d12XboxBuildRaytracingAsBatchedDesc2,
    D3d12XboxCreateDeviceParameters, D3d12XboxXdxrStreamDesc, E_FAIL, Guid, HResult, ListXObject,
};

use crate::abi::hle_ffi_guard;

pub use vk_d3d12x::{
    D3D12XBOX_CHECKED_VERSION, D3D12XboxCreateDevice, IID_ID3D12_DEVICE, IID_IUNKNOWN, S_OK,
};
pub use crate::xbox_shims_dispatch::d3d12_ext::{
    D3D_BLOB_VTABLE, D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D_ROOT_SIGNATURE_VERSION_1_2, D3D12ConfigureVirtualMemoryX,
    D3D12CreateRootSignatureDeserializer, D3D12SerializeRootSignature,
    D3D12SerializeVersionedRootSignature, D3d12DescriptorRangeV10, D3d12DescriptorRangeV11,
    D3d12RootParameterRaw, D3d12RootSignatureDesc, D3d12StaticSamplerDesc, D3d12StaticSamplerDesc1,
    D3d12VersionedRootSignatureDesc, D3dBlobInner, D3dBlobObject, D3dBlobVtable, IID_ID3D10_BLOB,
    IID_ID3D12_DEVICE_DATA, IID_ID3D12_ROOT_SIGNATURE_DESERIALIZER, XBOX_VM_HIGHEST_VA,
    XBOX_VM_LOWEST_VA, XboxVirtualMemoryConfig, compute_dxbc_checksum, last_virtual_memory_config,
};

/// `d3d12_x!D3D12XboxCreateDevice` (`extern "win64"`): panic-guarded bridge forwarding directly
/// to [`vk_d3d12x::D3D12XboxCreateDevice`], returning a real `DeviceX` COM pointer.
///
/// # Safety
/// `params`, `riid`, and `ppv_device` may be null (validated safely by `vk-d3d12x`); when
/// non-null they must point to valid readable/writable guest memory matching the Xbox ABI.
pub unsafe extern "win64" fn d3d12_xbox_create_device(
    adapter: *const c_void,
    params: *const D3d12XboxCreateDeviceParameters,
    riid: *const Guid,
    ppv_device: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Direct pass-through to `vk_d3d12x::D3D12XboxCreateDevice` which validates all
        // guest pointers for null/alignment and guards its own FFI boundary.
        unsafe { vk_d3d12x::D3D12XboxCreateDevice(adapter, params, riid, ppv_device) }
    })
}

/// `XboxBvhBuilder!GetRaytracingAccelerationStructurePrebuildInfo` (`extern "win64"`).
///
/// # Safety
/// Guest pointers are validated by `vk-d3d12x`.
pub unsafe extern "win64" fn bvh_get_prebuild_info(
    p_inputs: *const D3d12BuildRaytracingAsInputs,
    p_stream_desc: *const D3d12XboxXdxrStreamDesc,
    p_out_info: *mut D3d12RaytracingAsPrebuildInfo,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Direct pass-through to `vk_d3d12x` validated FFI export.
        unsafe {
            vk_d3d12x::GetRaytracingAccelerationStructurePrebuildInfo(
                p_inputs,
                p_stream_desc,
                p_out_info,
            )
        }
    })
}

/// `XboxBvhBuilder!BuildRaytracingAccelerationStructure` (`extern "win64"`).
///
/// # Safety
/// Guest pointers are validated by `vk-d3d12x`.
pub unsafe extern "win64" fn bvh_build_as(
    list: *mut ListXObject,
    p_desc: *const D3d12BuildRaytracingAsDesc,
    num_postbuild_info_descs: u32,
    p_postbuild_info_descs: *const D3d12RaytracingAsPostbuildInfoDesc,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Direct pass-through to `vk_d3d12x` validated FFI export.
        unsafe {
            vk_d3d12x::BuildRaytracingAccelerationStructure(
                list,
                p_desc,
                num_postbuild_info_descs,
                p_postbuild_info_descs,
            )
        }
    })
}

/// `XboxBvhBuilder!BuildRaytracingAccelerationStructureBatched2X` (`extern "win64"`).
///
/// # Safety
/// Guest pointers are validated by `vk-d3d12x`.
pub unsafe extern "win64" fn bvh_build_as_batched_2x(
    list: *mut ListXObject,
    num_descs: u32,
    p_descs: *const D3d12XboxBuildRaytracingAsBatchedDesc2,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Direct pass-through to `vk_d3d12x` validated FFI export.
        unsafe {
            vk_d3d12x::BuildRaytracingAccelerationStructureBatched2X(list, num_descs, p_descs)
        }
    })
}

/// `XboxBvhBuilder::XboxBvhBuilder(ID3D12Device11*, bool)` (`extern "win64"` C++ constructor).
///
/// Win64 MSVC C++ constructors return `this` in `RAX`.
pub extern "win64" fn bvh_cpp_ctor(
    this: *mut c_void,
    _device: *mut c_void,
    _enable_option: u8,
) -> *mut c_void {
    this
}

/// `XboxBvhBuilder::~XboxBvhBuilder()` (`extern "win64"` C++ destructor).
pub extern "win64" fn bvh_cpp_dtor(_this: *mut c_void) {}

/// `XboxBvhBuilder::Set64BitMortonCodes(bool)` (`extern "win64"` C++ member function).
pub extern "win64" fn bvh_cpp_set_64bit_morton_codes(_this: *mut c_void, _enable: u8) {}

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(...)` (`extern "win64"` C++
/// `this`-taking member function).
///
/// # Safety
/// Guest pointers are validated by `vk-d3d12x`.
pub unsafe extern "win64" fn bvh_cpp_get_prebuild_info(
    this: *mut c_void,
    p_inputs: *const D3d12BuildRaytracingAsInputs,
    p_stream_desc: *const D3d12XboxXdxrStreamDesc,
    p_out_info: *mut D3d12RaytracingAsPrebuildInfo,
) {
    hle_ffi_guard((), || {
        // SAFETY: Drops C++ `this` and forwards to `vk_d3d12x` validated member thunk.
        let _ = unsafe {
            vk_d3d12x::XboxBvhBuilder_GetRaytracingAccelerationStructurePrebuildInfo(
                this,
                p_inputs,
                p_stream_desc,
                p_out_info,
            )
        };
    });
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(...)` (`extern "win64"` C++
/// `this`-taking member function).
///
/// # Safety
/// Guest pointers are validated by `vk-d3d12x`.
pub unsafe extern "win64" fn bvh_cpp_build_as_batched_2x(
    this: *mut c_void,
    list: *mut ListXObject,
    num_descs: u32,
    p_descs: *const D3d12XboxBuildRaytracingAsBatchedDesc2,
) {
    hle_ffi_guard((), || {
        // SAFETY: Drops C++ `this` and forwards to `vk_d3d12x` validated member thunk.
        let _ = unsafe {
            vk_d3d12x::XboxBvhBuilder_BuildRaytracingAccelerationStructureBatched2X(
                this, list, num_descs, p_descs,
            )
        };
    });
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure(...)` (`extern "win64"` C++ member).
pub extern "win64" fn bvh_cpp_copy_as(
    _this: *mut c_void,
    _list: *mut c_void,
    _dst_va: u64,
    _src_va: u64,
    _mode: u32,
) {
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(...)` (`extern "win64"` C++
/// member returning `HRESULT`).
pub extern "win64" fn bvh_cpp_rehydrate_as_batched_2x(
    _this: *mut c_void,
    _list: *mut c_void,
    _num_descs: u32,
    _p_descs: *const c_void,
    _p_src_vas: *const u64,
) -> HResult {
    S_OK
}

/// Returns the live `extern "win64"` address of [`d3d12_xbox_create_device`].
#[inline]
pub fn d3d12_xbox_create_device_addr() -> usize {
    d3d12_xbox_create_device as *const () as usize
}

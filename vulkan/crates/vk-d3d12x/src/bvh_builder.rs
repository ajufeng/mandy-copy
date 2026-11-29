//! `XboxBvhBuilder.dll` standalone `extern "win64"` exports (cleanly separated from
//! `DeviceX` and `ListX` vtables, matching `docs/xdxr.md` and `runtime/src/xdxr_descs.h`).
//!
//! ## Calling Conventions (Free C-ABI Exports + `this`-Taking Member Thunks)
//! - **Free C-ABI exports** (invoked directly by the PE loader's `XboxBvhBuilder.dll` shim
//!   forwarding layer or unit tests without a COM object):
//!   - [`GetRaytracingAccelerationStructurePrebuildInfo`]
//!   - [`BuildRaytracingAccelerationStructure`]
//!   - [`BuildRaytracingAccelerationStructureBatched2X`]
//! - **`this`-taking C++ member thunks** (for PE loader shims resolving C++ mangled
//!   `IXboxBvhBuilder::*` exports where `RCX = this` precedes the method arguments):
//!   - [`XboxBvhBuilder_GetRaytracingAccelerationStructurePrebuildInfo`]
//!   - [`XboxBvhBuilder_BuildRaytracingAccelerationStructure`]
//!   - [`XboxBvhBuilder_BuildRaytracingAccelerationStructureBatched2X`]
//!
//! All layouts match `runtime/src/xdxr_descs.h` to the byte (`BatchedDesc2` = `0x50` bytes,
//! `BuildInputs` = `0x18` bytes, `StreamDesc` = `0x10` bytes, `PostbuildInfoDesc` = `0x10` bytes).
//! Validation errors return `E_INVALIDARG` cleanly, batch calls pre-validate every element before
//! recording anything (atomic all-or-nothing), and every export is wrapped in `ffi_guard`.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

use vk_cmd_ir::{
    BuildRaytracingAsDesc, GpuVa, IndexFormat, RaytracingAsKind, RaytracingGeometryInput,
    SliceRef, XdxrBoxFormat,
};

use crate::ffi::{checked_ref, checked_slice, checked_write, ffi_guard};
use crate::list::ListXObject;
use crate::types::{E_FAIL, E_INVALIDARG, HResult, S_OK};

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL`.
pub const XDXR_AS_TYPE_TOP_LEVEL: u32 = 0;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL`.
pub const XDXR_AS_TYPE_BOTTOM_LEVEL: u32 = 1;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY`.
pub const XDXR_BUILD_FLAG_MINIMIZE_MEMORY: u32 = 0x10;
/// `D3D12XBOX_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_OFFLINE_STATISTICS` (rejected per `docs/xdxr.md` §4).
pub const XDXR_POSTBUILD_OFFLINE_STATISTICS: u32 = 0x10;

/// Mandatory 256-byte alignment for XDXR acceleration structure buffers.
pub const XDXR_AS_ALIGNMENT: u64 = 256;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (`0x18` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12BuildRaytracingAsInputs {
    /// `0` = Top-Level (TLAS), `1` = Bottom-Level (BLAS).
    pub as_type: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// `0` = Array, `1` = Array of pointers.
    pub descs_layout: u32,
    /// GPU VA of `InstanceDescs` (for TLAS) or CPU pointer to `D3d12RaytracingGeometryDesc` array (for BLAS).
    pub descs: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (`0x18` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12RaytracingAsPrebuildInfo {
    pub result_data_max_size_in_bytes: u64,
    pub scratch_data_size_in_bytes: u64,
    pub update_scratch_data_size_in_bytes: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (`0x10` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12RaytracingAsPostbuildInfoDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}

/// `D3D12XBOX_XDXR_STREAM_DESC` (`0x10` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12XboxXdxrStreamDesc {
    pub size_in_bytes: u64,
    pub p_stream: *const c_void,
}

/// Public `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (`0x30` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12BuildRaytracingAsDesc {
    pub dest_acceleration_structure_data: u64,
    pub inputs: D3d12BuildRaytracingAsInputs,
    pub source_acceleration_structure_data: u64,
    pub scratch_acceleration_structure_data: u64,
}

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (`0x50` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3d12XboxBuildRaytracingAsBatchedDesc2 {
    pub dest_acceleration_structure_data: u64,
    pub inputs: D3d12BuildRaytracingAsInputs,
    pub source_acceleration_structure_data: u64,
    pub scratch_acceleration_structure_data: u64,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub p_postbuild_info_descs: *const D3d12RaytracingAsPostbuildInfoDesc,
    pub stream: D3d12XboxXdxrStreamDesc,
}

/// `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC` (`0x30` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12RaytracingGeometryTrianglesDesc {
    pub transform3x4: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_buffer_va: u64,
    pub vertex_buffer_stride: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (`0x38` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12RaytracingGeometryDesc {
    pub geometry_type: u32,
    pub flags: u32,
    pub triangles: D3d12RaytracingGeometryTrianglesDesc,
}

// Compile-time assertions matching `runtime/src/xdxr_descs.h` to the exact byte.
const _: () = {
    assert!(size_of::<D3d12BuildRaytracingAsInputs>() == 0x18);
    assert!(size_of::<D3d12RaytracingAsPrebuildInfo>() == 0x18);
    assert!(size_of::<D3d12RaytracingAsPostbuildInfoDesc>() == 0x10);
    assert!(offset_of!(D3d12RaytracingAsPostbuildInfoDesc, info_type) == 0x08);
    assert!(size_of::<D3d12XboxXdxrStreamDesc>() == 0x10);
    assert!(offset_of!(D3d12XboxXdxrStreamDesc, p_stream) == 0x08);
    assert!(size_of::<D3d12BuildRaytracingAsDesc>() == 0x30);
    assert!(size_of::<D3d12XboxBuildRaytracingAsBatchedDesc2>() == 0x50);
    assert!(offset_of!(D3d12XboxBuildRaytracingAsBatchedDesc2, inputs) == 0x08);
    assert!(
        offset_of!(
            D3d12XboxBuildRaytracingAsBatchedDesc2,
            source_acceleration_structure_data
        ) == 0x20
    );
    assert!(
        offset_of!(
            D3d12XboxBuildRaytracingAsBatchedDesc2,
            scratch_acceleration_structure_data
        ) == 0x28
    );
    assert!(offset_of!(D3d12XboxBuildRaytracingAsBatchedDesc2, num_postbuild_info_descs) == 0x30);
    assert!(offset_of!(D3d12XboxBuildRaytracingAsBatchedDesc2, p_postbuild_info_descs) == 0x38);
    assert!(offset_of!(D3d12XboxBuildRaytracingAsBatchedDesc2, stream) == 0x40);
    assert!(size_of::<D3d12RaytracingGeometryDesc>() == 0x38);
};

/// Computes 256-byte-aligned XDXR BVH4 (BOX32 / BOX16) result and scratch sizes using strictly
/// checked arithmetic (returns `Err(E_INVALIDARG)` on invalid inputs or byte-size overflow).
pub fn compute_xdxr_prebuild_info(
    inputs: &D3d12BuildRaytracingAsInputs,
) -> Result<D3d12RaytracingAsPrebuildInfo, HResult> {
    if inputs.as_type > XDXR_AS_TYPE_BOTTOM_LEVEL || inputs.descs_layout > 1 {
        return Err(E_INVALIDARG);
    }
    let box_format = select_box_format(inputs.flags);
    let node_bytes: u64 = match box_format {
        XdxrBoxFormat::Box32 => 128,
        XdxrBoxFormat::Box16 => 64,
    };
    let elem_count = count_input_elements(inputs)?;
    let header_bytes: u64 = 256;
    let leaf_stride: u64 = match inputs.as_type {
        XDXR_AS_TYPE_TOP_LEVEL => 128,
        _ => 64,
    };
    let leaf_bytes = elem_count.checked_mul(leaf_stride).ok_or(E_INVALIDARG)?;
    let internal_nodes = elem_count.div_ceil(3).max(1);
    let internal_bytes = internal_nodes.checked_mul(node_bytes).ok_or(E_INVALIDARG)?;
    // BOX16 adds a 64 B trailing zero guard so traversal never reads unmapped memory past the last node.
    let trailing_guard: u64 = match box_format {
        XdxrBoxFormat::Box16 => 64,
        XdxrBoxFormat::Box32 => 0,
    };

    let raw_result = header_bytes
        .checked_add(internal_bytes)
        .and_then(|v| v.checked_add(leaf_bytes))
        .and_then(|v| v.checked_add(trailing_guard))
        .ok_or(E_INVALIDARG)?;
    let result_bytes = raw_result
        .checked_next_multiple_of(XDXR_AS_ALIGNMENT)
        .ok_or(E_INVALIDARG)?;
    let scratch_bytes = result_bytes
        .checked_mul(2)
        .ok_or(E_INVALIDARG)?
        .max(XDXR_AS_ALIGNMENT)
        .checked_next_multiple_of(XDXR_AS_ALIGNMENT)
        .ok_or(E_INVALIDARG)?;
    let update_scratch_bytes = result_bytes
        .max(XDXR_AS_ALIGNMENT)
        .checked_next_multiple_of(XDXR_AS_ALIGNMENT)
        .ok_or(E_INVALIDARG)?;

    Ok(D3d12RaytracingAsPrebuildInfo {
        result_data_max_size_in_bytes: result_bytes,
        scratch_data_size_in_bytes: scratch_bytes,
        update_scratch_data_size_in_bytes: update_scratch_bytes,
    })
}

fn select_box_format(flags: u32) -> XdxrBoxFormat {
    if (flags & XDXR_BUILD_FLAG_MINIMIZE_MEMORY) != 0 {
        XdxrBoxFormat::Box16
    } else {
        XdxrBoxFormat::Box32
    }
}

fn count_input_elements(inputs: &D3d12BuildRaytracingAsInputs) -> Result<u64, HResult> {
    if inputs.as_type == XDXR_AS_TYPE_TOP_LEVEL {
        return Ok(u64::from(inputs.num_descs));
    }
    if inputs.num_descs == 0 {
        return Ok(0);
    }
    if inputs.descs == 0 {
        return Err(E_INVALIDARG);
    }
    let mut total_tris = 0u64;
    for i in 0..inputs.num_descs as usize {
        let g = read_geometry_desc(inputs, i)?;
        let prims = if g.triangles.index_count > 0 {
            u64::from(g.triangles.index_count / 3)
        } else {
            u64::from(g.triangles.vertex_count / 3)
        };
        total_tris = total_tris
            .checked_add(prims.max(1))
            .ok_or(E_INVALIDARG)?;
    }
    Ok(total_tris)
}

fn read_geometry_desc(
    inputs: &D3d12BuildRaytracingAsInputs,
    idx: usize,
) -> Result<D3d12RaytracingGeometryDesc, HResult> {
    if inputs.descs == 0 {
        return Err(E_INVALIDARG);
    }
    let count = inputs.num_descs as usize;
    match inputs.descs_layout {
        0 => {
            if !(inputs.descs as usize).is_multiple_of(align_of::<D3d12RaytracingGeometryDesc>()) {
                return Err(E_INVALIDARG);
            }
            let base = inputs.descs as *const D3d12RaytracingGeometryDesc;
            // SAFETY: Validated non-null, alignment, and `isize::MAX` slice bounds.
            let slice = unsafe { checked_slice(base, count) }.ok_or(E_INVALIDARG)?;
            slice.get(idx).copied().ok_or(E_INVALIDARG)
        }
        1 => {
            if !(inputs.descs as usize).is_multiple_of(align_of::<usize>()) {
                return Err(E_INVALIDARG);
            }
            let ptrs = inputs.descs as *const *const D3d12RaytracingGeometryDesc;
            // SAFETY: Validated non-null, alignment, and `isize::MAX` slice bounds.
            let ptr_slice = unsafe { checked_slice(ptrs, count) }.ok_or(E_INVALIDARG)?;
            let elem_ptr = *ptr_slice.get(idx).ok_or(E_INVALIDARG)?;
            // SAFETY: Validated non-null and alignment via `checked_ref`.
            let desc = unsafe { checked_ref(elem_ptr) }.ok_or(E_INVALIDARG)?;
            Ok(*desc)
        }
        _ => Err(E_INVALIDARG),
    }
}

struct PreparedAsBuild {
    ir_desc: BuildRaytracingAsDesc,
    ir_inputs: Vec<RaytracingGeometryInput>,
}

/// Pure validation + IR lowering step for a single acceleration structure build (performs zero
/// mutations on `ListX`, enabling atomic pre-validation of entire `Batched2X` calls).
fn prepare_single_build(
    desc: &D3d12BuildRaytracingAsDesc,
    num_postbuild: u32,
    p_postbuild: *const D3d12RaytracingAsPostbuildInfoDesc,
) -> Result<PreparedAsBuild, HResult> {
    if desc.inputs.as_type > XDXR_AS_TYPE_BOTTOM_LEVEL || desc.inputs.descs_layout > 1 {
        return Err(E_INVALIDARG);
    }
    if desc.dest_acceleration_structure_data == 0
        || (desc.dest_acceleration_structure_data & (XDXR_AS_ALIGNMENT - 1)) != 0
    {
        return Err(E_INVALIDARG);
    }
    if desc.scratch_acceleration_structure_data != 0
        && (desc.scratch_acceleration_structure_data & (XDXR_AS_ALIGNMENT - 1)) != 0
    {
        return Err(E_INVALIDARG);
    }
    if desc.source_acceleration_structure_data != 0
        && (desc.source_acceleration_structure_data & (XDXR_AS_ALIGNMENT - 1)) != 0
    {
        return Err(E_INVALIDARG);
    }
    if num_postbuild > 0 {
        // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
        let postbuilds =
            unsafe { checked_slice(p_postbuild, num_postbuild as usize) }.ok_or(E_INVALIDARG)?;
        if postbuilds
            .iter()
            .any(|p| p.info_type == XDXR_POSTBUILD_OFFLINE_STATISTICS)
        {
            // Per `docs/xdxr.md` §4: offline statistics postbuild info is rejected for all builds.
            return Err(E_INVALIDARG);
        }
    }

    let kind = if desc.inputs.as_type == XDXR_AS_TYPE_TOP_LEVEL {
        RaytracingAsKind::Tlas
    } else {
        RaytracingAsKind::Blas
    };
    let mut ir_inputs = Vec::new();
    let mut element_count = 0u32;

    if kind == RaytracingAsKind::Tlas {
        if desc.inputs.num_descs > 0 && desc.inputs.descs == 0 {
            return Err(E_INVALIDARG);
        }
        element_count = desc.inputs.num_descs;
        if desc.inputs.num_descs > 0 {
            ir_inputs.push(RaytracingGeometryInput {
                vertex_or_instance_va: GpuVa(desc.inputs.descs),
                index_va: None,
                transform_va: None,
                count: desc.inputs.num_descs,
                vertex_stride: 64,
                index_count: 0,
                index_format: IndexFormat::U32,
                flags: desc.inputs.flags,
            });
        }
    } else {
        for i in 0..desc.inputs.num_descs as usize {
            let g = read_geometry_desc(&desc.inputs, i)?;
            let tris = if g.triangles.index_count > 0 {
                g.triangles.index_count / 3
            } else {
                g.triangles.vertex_count / 3
            };
            element_count = element_count.saturating_add(tris.max(1));
            ir_inputs.push(RaytracingGeometryInput {
                vertex_or_instance_va: GpuVa(g.triangles.vertex_buffer_va),
                index_va: (g.triangles.index_buffer != 0).then_some(GpuVa(g.triangles.index_buffer)),
                transform_va: (g.triangles.transform3x4 != 0)
                    .then_some(GpuVa(g.triangles.transform3x4)),
                count: g.triangles.vertex_count,
                vertex_stride: g.triangles.vertex_buffer_stride as u32,
                index_count: g.triangles.index_count,
                index_format: if g.triangles.index_format == 57 {
                    IndexFormat::U16
                } else {
                    IndexFormat::U32
                },
                flags: g.flags,
            });
        }
    }

    let ir_desc = BuildRaytracingAsDesc {
        dst_va: GpuVa(desc.dest_acceleration_structure_data),
        scratch_va: GpuVa(desc.scratch_acceleration_structure_data),
        src_va: (desc.source_acceleration_structure_data != 0)
            .then_some(GpuVa(desc.source_acceleration_structure_data)),
        kind,
        box_format: select_box_format(desc.inputs.flags),
        element_count,
        build_flags: desc.inputs.flags,
        inputs: SliceRef::EMPTY,
    };
    Ok(PreparedAsBuild { ir_desc, ir_inputs })
}

/// `XboxBvhBuilder.dll` free C-ABI export: `GetRaytracingAccelerationStructurePrebuildInfo`
/// (`extern "win64"`).
///
/// # Safety
/// `p_inputs`, `p_stream_desc`, and `p_out_info` may be null (validated safely).
#[unsafe(no_mangle)]
pub unsafe extern "win64" fn GetRaytracingAccelerationStructurePrebuildInfo(
    p_inputs: *const D3d12BuildRaytracingAsInputs,
    _p_stream_desc: *const D3d12XboxXdxrStreamDesc,
    p_out_info: *mut D3d12RaytracingAsPrebuildInfo,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(inputs) = (unsafe { checked_ref(p_inputs) }) else {
            return E_INVALIDARG;
        };
        if p_out_info.is_null() || !p_out_info.is_aligned() {
            return E_INVALIDARG;
        }
        match compute_xdxr_prebuild_info(inputs) {
            Ok(info) => {
                // SAFETY: Validated non-null and aligned output pointer.
                unsafe { checked_write(p_out_info, info) };
                S_OK
            }
            Err(hr) => hr,
        }
    })
}

/// `XboxBvhBuilder.dll` free C-ABI export: `BuildRaytracingAccelerationStructure`
/// (`extern "win64"`).
///
/// Validates inputs and records [`vk_cmd_ir::Command::BuildRaytracingAs`] directly into `list`.
///
/// # Safety
/// `list`, `p_desc`, and `p_postbuild_info_descs` may be null (validated safely).
#[unsafe(no_mangle)]
pub unsafe extern "win64" fn BuildRaytracingAccelerationStructure(
    list: *mut ListXObject,
    p_desc: *const D3d12BuildRaytracingAsDesc,
    num_postbuild_info_descs: u32,
    p_postbuild_info_descs: *const D3d12RaytracingAsPostbuildInfoDesc,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(list_obj), Some(desc)) =
            (unsafe { checked_ref(list) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let prepared =
            match prepare_single_build(desc, num_postbuild_info_descs, p_postbuild_info_descs) {
                Ok(p) => p,
                Err(hr) => return hr,
            };
        match list_obj
            .inner
            .recorder
            .lock()
            .build_raytracing_as(prepared.ir_desc, &prepared.ir_inputs)
        {
            Ok(()) => S_OK,
            Err(_) => E_INVALIDARG,
        }
    })
}

/// `XboxBvhBuilder.dll` free C-ABI export: `BuildRaytracingAccelerationStructureBatched2X`
/// (`extern "win64"`).
///
/// Pre-validates EVERY element in `p_descs` before mutating `list`'s recorder so any invalid
/// element (e.g., `XDXR_POSTBUILD_OFFLINE_STATISTICS = 0x10`) rejects the entire batch atomically.
///
/// # Safety
/// `list` and `p_descs` may be null (validated safely).
#[unsafe(no_mangle)]
pub unsafe extern "win64" fn BuildRaytracingAccelerationStructureBatched2X(
    list: *mut ListXObject,
    num_descs: u32,
    p_descs: *const D3d12XboxBuildRaytracingAsBatchedDesc2,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(list_obj) = (unsafe { checked_ref(list) }) else {
            return E_INVALIDARG;
        };
        if num_descs == 0 {
            return S_OK;
        }
        // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
        let Some(descs) = (unsafe { checked_slice(p_descs, num_descs as usize) }) else {
            return E_INVALIDARG;
        };
        // Stage 1: Pre-validate all entries without mutating the command list recorder.
        let mut prepared = Vec::with_capacity(descs.len());
        for b in descs {
            let single = D3d12BuildRaytracingAsDesc {
                dest_acceleration_structure_data: b.dest_acceleration_structure_data,
                inputs: b.inputs,
                source_acceleration_structure_data: b.source_acceleration_structure_data,
                scratch_acceleration_structure_data: b.scratch_acceleration_structure_data,
            };
            match prepare_single_build(&single, b.num_postbuild_info_descs, b.p_postbuild_info_descs)
            {
                Ok(p) => prepared.push(p),
                Err(hr) => return hr,
            }
        }
        // Stage 2: Record all validated builds atomically under a single recorder lock.
        let mut rec = list_obj.inner.recorder.lock();
        if !rec.is_open() {
            return E_INVALIDARG;
        }
        for p in &prepared {
            if rec.build_raytracing_as(p.ir_desc, &p.ir_inputs).is_err() {
                return E_INVALIDARG;
            }
        }
        S_OK
    })
}

/// `this`-taking C++ member thunk for `IXboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`
/// (`RCX = this`, `RDX = p_inputs`, `R8 = p_stream_desc`, `R9 = p_out_info`).
///
/// # Safety
/// Identical to [`GetRaytracingAccelerationStructurePrebuildInfo`]; `_this` may be any pointer.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "win64" fn XboxBvhBuilder_GetRaytracingAccelerationStructurePrebuildInfo(
    _this: *mut c_void,
    p_inputs: *const D3d12BuildRaytracingAsInputs,
    p_stream_desc: *const D3d12XboxXdxrStreamDesc,
    p_out_info: *mut D3d12RaytracingAsPrebuildInfo,
) -> HResult {
    // SAFETY: Drops C++ `this` and forwards to validated free C-ABI export.
    unsafe { GetRaytracingAccelerationStructurePrebuildInfo(p_inputs, p_stream_desc, p_out_info) }
}

/// `this`-taking C++ member thunk for `IXboxBvhBuilder::BuildRaytracingAccelerationStructure`
/// (`RCX = this`, `RDX = list`, `R8 = p_desc`, `R9 = num_postbuild`, `[RSP+0x28] = p_postbuild`).
///
/// # Safety
/// Identical to [`BuildRaytracingAccelerationStructure`]; `_this` may be any pointer.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "win64" fn XboxBvhBuilder_BuildRaytracingAccelerationStructure(
    _this: *mut c_void,
    list: *mut ListXObject,
    p_desc: *const D3d12BuildRaytracingAsDesc,
    num_postbuild_info_descs: u32,
    p_postbuild_info_descs: *const D3d12RaytracingAsPostbuildInfoDesc,
) -> HResult {
    // SAFETY: Drops C++ `this` and forwards to validated free C-ABI export.
    unsafe {
        BuildRaytracingAccelerationStructure(
            list,
            p_desc,
            num_postbuild_info_descs,
            p_postbuild_info_descs,
        )
    }
}

/// `this`-taking C++ member thunk for `IXboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`
/// (`RCX = this`, `RDX = list`, `R8 = num_descs`, `R9 = p_descs`).
///
/// # Safety
/// Identical to [`BuildRaytracingAccelerationStructureBatched2X`]; `_this` may be any pointer.
#[unsafe(no_mangle)]
#[allow(non_snake_case)]
pub unsafe extern "win64" fn XboxBvhBuilder_BuildRaytracingAccelerationStructureBatched2X(
    _this: *mut c_void,
    list: *mut ListXObject,
    num_descs: u32,
    p_descs: *const D3d12XboxBuildRaytracingAsBatchedDesc2,
) -> HResult {
    // SAFETY: Drops C++ `this` and forwards to validated free C-ABI export.
    unsafe { BuildRaytracingAccelerationStructureBatched2X(list, num_descs, p_descs) }
}

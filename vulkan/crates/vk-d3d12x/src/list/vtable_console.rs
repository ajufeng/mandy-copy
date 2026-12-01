//! Console-extended `extern "win64"` `ListX` vtable entrypoints (shifted slots `59+` / `61+`
//! and newer-only slots `142`, `146`, `148`) plus declarative `const` dual-era vtables.

use vk_cmd_ir::{
    CommandSignatureId, ExecuteIndirectDesc, GpuVa, IndirectCommandKind, SliceRef, ValueSize,
};

use crate::abi::{ConsoleAbiEra, VtableBuilder, list_slots};
use crate::com::VtableSlot;
use crate::ffi::{checked_ref, ffi_guard};
use crate::list::vtable_core;
use crate::list::{ListVtable, ListXInner, ListXObject};
use crate::objects::{AllocatorXObject, CmdSigXObject, PsoXObject, ResourceXObject};
use crate::types::{
    D3d12BarrierGroup, D3d12Box, D3d12TextureCopyLocation, E_FAIL, E_INVALIDARG, HResult,
};

/// Returns the static `ListX` vtable for `era`.
#[inline]
pub fn list_vtable_for_era(era: ConsoleAbiEra) -> &'static ListVtable {
    match era {
        ConsoleAbiEra::Newer => &LIST_VTABLE_NEWER,
        ConsoleAbiEra::Older => &LIST_VTABLE_OLDER,
    }
}

unsafe extern "win64" fn list_dispatch_x(
    this: *mut ListXObject,
    x: u32,
    y: u32,
    z: u32,
    flags: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_dispatch_x(x, y, z, flags);
        }
    });
}

unsafe extern "win64" fn list_execute_indirect(
    this: *mut ListXObject,
    cmd_sig: *mut CmdSigXObject,
    max_command_count: u32,
    arg_buffer: *mut ResourceXObject,
    arg_buffer_offset: u64,
    count_buffer: *mut ResourceXObject,
    count_buffer_offset: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_execute_indirect(
                cmd_sig,
                max_command_count,
                arg_buffer,
                arg_buffer_offset,
                count_buffer,
                count_buffer_offset,
            );
        }
    });
}

/// Slot 62 (Older 60): `CopyMemoryToMemoryX(dst_va, src_va, size_bytes, flags)`.
unsafe extern "win64" fn list_copy_memory_to_memory_x(
    this: *mut ListXObject,
    dst_va: u64,
    src_va: u64,
    size_bytes: u64,
    _flags: u32,
) {
    ffi_guard((), || {
        if size_bytes == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let _ = obj
                .inner
                .recorder
                .lock()
                .copy_memory(GpuVa(dst_va), GpuVa(src_va), size_bytes);
        }
    });
}

/// Slot 85 (Older 83): `CopyTextureRegionX(dst, dst_x, dst_y, dst_z, src, src_box, flags)`.
#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn list_copy_texture_region_x(
    this: *mut ListXObject,
    dst: *const D3d12TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const D3d12TextureCopyLocation,
    src_box: *const D3d12Box,
    _flags: u32,
) {
    // SAFETY: Delegates to `vtable_core::list_copy_texture_region` (which has `ffi_guard`).
    unsafe {
        vtable_core::list_copy_texture_region(this, dst, dst_x, dst_y, dst_z, src, src_box);
    }
}

/// Slot 86 (Older 84): `CopyResourceX(dst, src, flags)`.
unsafe extern "win64" fn list_copy_resource_x(
    this: *mut ListXObject,
    dst: *mut ResourceXObject,
    src: *mut ResourceXObject,
    _flags: u32,
) {
    // SAFETY: Delegates to `vtable_core::list_copy_resource` (which has `ffi_guard`).
    unsafe {
        vtable_core::list_copy_resource(this, dst, src);
    }
}

/// Slot 139 (Older 137): `ResetX(allocator, pso, flags)`.
unsafe extern "win64" fn list_reset_x(
    this: *mut ListXObject,
    allocator: *mut AllocatorXObject,
    pso: *mut PsoXObject,
    flags: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let hr = obj.inner.reset(allocator, pso);
        crate::d3d12_trace_v!(
            "ListX({this:p})::ResetX(alloc={allocator:p}, pso={pso:p}, flags={flags:#x}) -> hr={:#010x}",
            hr as u32
        );
        hr
    })
}

unsafe extern "win64" fn list_om_set_depth_bounds(this: *mut ListXObject, min: f32, max: f32) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let _ = obj.inner.recorder.lock().set_depth_bounds(min, max);
        }
    });
}

unsafe extern "win64" fn list_write_value_32(
    this: *mut ListXObject,
    va: u64,
    value: u32,
    _flush: u32,
    flags: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner
                .record_write_value(va, u64::from(value), ValueSize::U32, flags);
        }
    });
}

unsafe extern "win64" fn list_write_value_64(
    this: *mut ListXObject,
    va: u64,
    value: u64,
    _flush: u32,
    flags: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_write_value(va, value, ValueSize::U64, flags);
        }
    });
}

unsafe extern "win64" fn list_wait_value_32(
    this: *mut ListXObject,
    va: u64,
    comparison: u32,
    reference: u32,
    _reserved: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner
                .record_wait_value(va, comparison, u64::from(reference), ValueSize::U32);
        }
    });
}

unsafe extern "win64" fn list_wait_value_64(
    this: *mut ListXObject,
    va: u64,
    comparison: u32,
    reference: u64,
    _reserved: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner
                .record_wait_value(va, comparison, reference, ValueSize::U64);
        }
    });
}

/// Slot 129 (Older 127): `DispatchMesh(x, y, z)`.
unsafe extern "win64" fn list_dispatch_mesh(this: *mut ListXObject, x: u32, y: u32, z: u32) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let _ = obj.inner.recorder.lock().dispatch_mesh(x, y, z);
        }
    });
}

/// Slot 100 (Older 98): Retail Xbox `DispatchMeshX(this, x, flags, indirect, payload)`.
///
/// Direct calls (`indirect == 0`) dispatch `(x, 1, 1)`; indirect calls (`indirect != 0`) lower to
/// an `ExecuteIndirect` `DispatchMesh` command reading `(x, y, z)` (`12` bytes) from `GpuVa(indirect)`.
unsafe extern "win64" fn list_dispatch_mesh_x(
    this: *mut ListXObject,
    x: u32,
    _flags: u64,
    indirect: u64,
    _payload: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        if indirect != 0 {
            let desc = ExecuteIndirectDesc {
                signature: CommandSignatureId(0),
                kind: IndirectCommandKind::DispatchMesh,
                max_command_count: 1,
                arg_buffer_va: GpuVa(indirect),
                arg_stride_bytes: 12,
                draw_arg_offset_bytes: 0,
                count_buffer_va: None,
                root_args: SliceRef::EMPTY,
            };
            let _ = obj.inner.recorder.lock().execute_indirect(desc, &[]);
            return;
        }
        let _ = obj.inner.recorder.lock().dispatch_mesh(x, 1, 1);
    });
}

/// Slots 131–132 (Older 129–130): `FullPipelineSync(flags, control, address, size)`.
unsafe extern "win64" fn list_full_pipeline_sync<const SLOT_TAG: u32>(
    this: *mut ListXObject,
    flags: u32,
    _control: u32,
    _address: u64,
    _size: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let effective = if flags == 0 { SLOT_TAG } else { flags };
            obj.inner.record_full_pipeline_sync(effective);
        }
    });
}

/// Slot 142 (Newer-only): `OMSetSampleMaskX(mask64)` reducing 64-bit mask via `quad_pixels`.
unsafe extern "win64" fn list_om_set_sample_mask_x(this: *mut ListXObject, mask64: u64) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let _ = obj.inner.recorder.lock().set_sample_mask_raw(mask64);
        }
    });
}

/// Slot 146 (Newer-only): Enhanced `Barrier(num_groups, p_groups)`.
unsafe extern "win64" fn list_barrier(
    this: *mut ListXObject,
    num_groups: u32,
    p_groups: *const D3d12BarrierGroup,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!("ListX({this:p})::Barrier(groups={num_groups})");
            obj.inner.record_enhanced_barriers(num_groups, p_groups);
        }
    });
}

/// Slot 147 (Newer-only): `OMSetFrontAndBackStencilRef(front_stencil_ref, back_stencil_ref)`.
unsafe extern "win64" fn list_om_set_front_and_back_stencil_ref(
    this: *mut ListXObject,
    front_stencil_ref: u32,
    back_stencil_ref: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let _ = obj
                .inner
                .recorder
                .lock()
                .set_front_and_back_stencil_ref(front_stencil_ref, back_stencil_ref);
        }
    });
}

/// Console state/hint no-op slot (`SOSetTargets`, `EndEvent`, `PsDepthOrder`, `DriverHintX`,
/// `RSSetShadingRate`) returning `()`.
unsafe extern "win64" fn list_noop_void(
    _this: *mut ListXObject,
    _a0: usize,
    _a1: usize,
    _a2: usize,
) {
}

/// Slot 148 (Newer-only): `AllocateUploadMemory(size_bytes, alignment)` backed by the bound
/// `AllocatorX`'s `UploadSlabPool` (surviving `ListX::Reset` until `AllocatorX::Reset`).
unsafe extern "win64" fn list_allocate_upload_memory(
    this: *mut ListXObject,
    size_bytes: usize,
    alignment: usize,
) -> *mut u8 {
    ffi_guard(std::ptr::null_mut(), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return std::ptr::null_mut();
        };
        let ptr = obj.inner.allocate_upload_memory(size_bytes, alignment);
        crate::d3d12_trace_v!(
            "ListX({this:p})::AllocateUploadMemory(size={size_bytes:#x}, align={alignment:#x}) -> {ptr:p}"
        );
        ptr
    })
}

/// Declarative `const` builder generating both `Newer` and `Older` (`-2` at slot 59+) `ListX` vtables.
const fn build_list_vtable(era: ConsoleAbiEra) -> ListVtable {
    use vtable_core::*;
    let mut b = VtableBuilder::<{ list_slots::TABLE_LEN }>::new_d3d12_object::<ListXInner>()
        .with_slot(list_slots::GET_DEVICE, list_get_device as VtableSlot)
        .with_slot(list_slots::GET_TYPE, list_get_type as VtableSlot)
        .with_slot(list_slots::CLOSE, list_close as VtableSlot)
        .with_slot(list_slots::RESET, list_reset as VtableSlot)
        .with_slot(list_slots::CLEAR_STATE, list_clear_state as VtableSlot)
        .with_slot(list_slots::DRAW_INSTANCED, list_draw_instanced as VtableSlot)
        .with_slot(list_slots::DRAW_INDEXED_INSTANCED, list_draw_indexed_instanced as VtableSlot)
        .with_slot(list_slots::DISPATCH, list_dispatch as VtableSlot)
        .with_slot(list_slots::COPY_BUFFER_REGION, list_copy_buffer_region as VtableSlot)
        .with_slot(list_slots::COPY_TEXTURE_REGION, list_copy_texture_region as VtableSlot)
        .with_slot(list_slots::COPY_RESOURCE, list_copy_resource as VtableSlot)
        .with_slot(list_slots::RESOLVE_SUBRESOURCE, list_resolve_subresource as VtableSlot)
        .with_slot(list_slots::IA_SET_PRIMITIVE_TOPOLOGY, list_ia_set_primitive_topology as VtableSlot)
        .with_slot(list_slots::RS_SET_VIEWPORTS, list_rs_set_viewports as VtableSlot)
        .with_slot(list_slots::RS_SET_SCISSOR_RECTS, list_rs_set_scissor_rects as VtableSlot)
        .with_slot(list_slots::OM_SET_BLEND_FACTOR, list_om_set_blend_factor as VtableSlot)
        .with_slot(list_slots::OM_SET_STENCIL_REF, list_om_set_stencil_ref as VtableSlot)
        .with_slot(list_slots::SET_PIPELINE_STATE, list_set_pipeline_state as VtableSlot)
        .with_slot(list_slots::RESOURCE_BARRIER, list_resource_barrier as VtableSlot)
        .with_slot(list_slots::BEGIN_QUERY, list_begin_query as VtableSlot)
        .with_slot(list_slots::END_QUERY, list_end_query as VtableSlot)
        .with_slot(list_slots::RESOLVE_QUERY_DATA, list_resolve_query_data as VtableSlot)
        .with_slot(list_slots::EXECUTE_BUNDLE, list_execute_bundle as VtableSlot)
        .with_slot(list_slots::SET_DESCRIPTOR_HEAPS, list_set_descriptor_heaps as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_SIGNATURE, list_set_root_signature::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_SIGNATURE, list_set_root_signature::<false> as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_DESCRIPTOR_TABLE, list_set_root_table::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE, list_set_root_table::<false> as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_32BIT_CONSTANT, list_set_root_32bit_constant::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_32BIT_CONSTANT, list_set_root_32bit_constant::<false> as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_32BIT_CONSTANTS, list_set_root_32bit_constants::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_32BIT_CONSTANTS, list_set_root_32bit_constants::<false> as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_CBV, list_set_root_view::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_CBV, list_set_root_view::<false> as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_SRV, list_set_root_view::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_SRV, list_set_root_view::<false> as VtableSlot)
        .with_slot(list_slots::SET_COMPUTE_ROOT_UAV, list_set_root_view::<true> as VtableSlot)
        .with_slot(list_slots::SET_GRAPHICS_ROOT_UAV, list_set_root_view::<false> as VtableSlot)
        .with_slot(list_slots::IA_SET_INDEX_BUFFER, list_ia_set_index_buffer as VtableSlot)
        .with_slot(list_slots::IA_SET_VERTEX_BUFFERS, list_ia_set_vertex_buffers as VtableSlot)
        .with_slot(list_slots::SO_SET_TARGETS, list_noop_void as VtableSlot)
        .with_slot(list_slots::OM_SET_RENDER_TARGETS, list_om_set_render_targets as VtableSlot)
        .with_slot(list_slots::CLEAR_DEPTH_STENCIL_VIEW, list_clear_dsv as VtableSlot)
        .with_slot(list_slots::CLEAR_RENDER_TARGET_VIEW, list_clear_rtv as VtableSlot)
        .with_slot(list_slots::CLEAR_UAV_UINT, list_clear_uav_uint as VtableSlot)
        .with_slot(list_slots::CLEAR_UAV_FLOAT, list_clear_uav_float as VtableSlot)
        .with_slot(list_slots::DISCARD_RESOURCE, list_discard_resource as VtableSlot)
        // Shifted slots (>= 57 in Older -> +2 in Newer):
        .with_list_slot(era, list_slots::OLDER_SET_PREDICATION, list_set_predication as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_END_EVENT, list_noop_void as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_EXECUTE_INDIRECT, list_execute_indirect as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_COPY_MEMORY_TO_MEMORY_X, list_copy_memory_to_memory_x as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_OM_SET_DEPTH_BOUNDS, list_om_set_depth_bounds as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_WRITE_VALUE_32, list_write_value_32 as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_WRITE_VALUE_64, list_write_value_64 as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_WAIT_VALUE_32, list_wait_value_32 as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_WAIT_VALUE_64, list_wait_value_64 as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_PS_DEPTH_ORDER, list_noop_void as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_DISPATCH_X, list_dispatch_x as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_COPY_TEXTURE_REGION_X, list_copy_texture_region_x as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_COPY_RESOURCE_X, list_copy_resource_x as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_DISPATCH_MESH_X, list_dispatch_mesh_x as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_DRIVER_HINT_X, list_noop_void as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_RS_SET_SHADING_RATE, list_noop_void as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_DISPATCH_MESH, list_dispatch_mesh as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_FULL_PIPELINE_SYNC_0, list_full_pipeline_sync::<131> as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_FULL_PIPELINE_SYNC_1, list_full_pipeline_sync::<132> as VtableSlot)
        .with_list_slot(era, list_slots::OLDER_RESET_X, list_reset_x as VtableSlot);

    if era.is_newer() {
        b = b
            .with_slot(list_slots::NEWER_OM_SET_SAMPLE_MASK_X, list_om_set_sample_mask_x as VtableSlot)
            .with_slot(list_slots::NEWER_BARRIER, list_barrier as VtableSlot)
            .with_slot(
                list_slots::NEWER_OM_SET_FRONT_AND_BACK_STENCIL_REF,
                list_om_set_front_and_back_stencil_ref as VtableSlot,
            )
            .with_slot(list_slots::NEWER_ALLOCATE_UPLOAD_MEMORY, list_allocate_upload_memory as VtableSlot);
    }
    b.build()
}

/// Static `ListX` vtable for the newer Xbox Series ABI layout.
pub static LIST_VTABLE_NEWER: ListVtable = build_list_vtable(ConsoleAbiEra::Newer);
/// Static `ListX` vtable for the older 2020-era Xbox ABI layout (`-2` shift at slot 59+).
pub static LIST_VTABLE_OLDER: ListVtable = build_list_vtable(ConsoleAbiEra::Older);

//! Core `extern "win64"` `ListX` vtable entrypoints (unshifted slots `7..=55`).

use std::ffi::c_void;
use std::sync::Arc;

use vk_cmd_ir::{
    ClearDepthStencilFlags, DepthStencilView, GpuVa, PipelineBindPoint, RenderTargetView,
    ScissorRect,
};

use crate::ffi::{checked_ref, checked_slice, ffi_guard};
use crate::list::{ListXObject, convert_rect};
use crate::objects::{
    AllocatorXObject, HeapXObject, PsoXObject, QueryHeapXObject, ResourceXObject,
};
use crate::types::{
    D3d12Box, D3d12CpuDescriptorHandle, D3d12DiscardRegion, D3d12GpuDescriptorHandle,
    D3d12GpuVirtualAddress, D3d12IndexBufferView, D3d12Rect, D3d12ResourceBarrier,
    D3d12TextureCopyLocation, D3d12VertexBufferView, D3d12Viewport, E_FAIL, E_INVALIDARG, Guid,
    HResult,
};

pub(crate) unsafe extern "win64" fn list_get_device(
    this: *mut ListXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

pub(crate) unsafe extern "win64" fn list_get_type(this: *mut ListXObject) -> u32 {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner.list_type as u32
    })
}

pub(crate) unsafe extern "win64" fn list_close(this: *mut ListXObject) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let hr = obj.inner.close();
        crate::d3d12_trace_v!("ListX({this:p})::Close -> hr={:#010x}", hr as u32);
        hr
    })
}

pub(crate) unsafe extern "win64" fn list_reset(
    this: *mut ListXObject,
    allocator: *mut AllocatorXObject,
    pso: *mut PsoXObject,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let hr = obj.inner.reset(allocator, pso);
        crate::d3d12_trace_v!(
            "ListX({this:p})::Reset(alloc={allocator:p}, pso={pso:p}) -> hr={:#010x}",
            hr as u32
        );
        hr
    })
}

pub(crate) unsafe extern "win64" fn list_clear_state(this: *mut ListXObject, pso: *mut PsoXObject) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.clear_state(pso);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_draw_instanced(
    this: *mut ListXObject,
    vertex_count: u32,
    instance_count: u32,
    start_vertex: u32,
    start_instance: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!(
                "ListX({this:p})::DrawInstanced({vertex_count}, {instance_count}, {start_vertex}, {start_instance})"
            );
            let _ = obj.inner.recorder.lock().draw(
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
    });
}

pub(crate) unsafe extern "win64" fn list_draw_indexed_instanced(
    this: *mut ListXObject,
    index_count: u32,
    instance_count: u32,
    start_index: u32,
    base_vertex: i32,
    start_instance: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!(
                "ListX({this:p})::DrawIndexedInstanced({index_count}, {instance_count}, {start_index}, {base_vertex}, {start_instance})"
            );
            let _ = obj.inner.recorder.lock().draw_indexed(
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
    });
}

pub(crate) unsafe extern "win64" fn list_dispatch(this: *mut ListXObject, x: u32, y: u32, z: u32) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!("ListX({this:p})::Dispatch({x}, {y}, {z})");
            let _ = obj.inner.recorder.lock().dispatch(x, y, z);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_copy_buffer_region(
    this: *mut ListXObject,
    dst: *mut ResourceXObject,
    dst_offset: u64,
    src: *mut ResourceXObject,
    src_offset: u64,
    num_bytes: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner
                .record_copy_buffer_region(dst, dst_offset, src, src_offset, num_bytes);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_copy_texture_region(
    this: *mut ListXObject,
    dst: *const D3d12TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const D3d12TextureCopyLocation,
    src_box: *const D3d12Box,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner
                .record_copy_texture_region(dst, dst_x, dst_y, dst_z, src, src_box);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_copy_resource(
    this: *mut ListXObject,
    dst: *mut ResourceXObject,
    src: *mut ResourceXObject,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_copy_resource(dst, src);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_resolve_subresource(
    this: *mut ListXObject,
    dst: *mut ResourceXObject,
    dst_subresource: u32,
    src: *mut ResourceXObject,
    src_subresource: u32,
    format: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_resolve_subresource(
                dst,
                dst_subresource,
                src,
                src_subresource,
                format,
            );
        }
    });
}

pub(crate) unsafe extern "win64" fn list_ia_set_primitive_topology(
    this: *mut ListXObject,
    topology: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_topology(topology);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_rs_set_viewports(
    this: *mut ListXObject,
    count: u32,
    p_viewports: *const D3d12Viewport,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_viewports(count, p_viewports);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_rs_set_scissor_rects(
    this: *mut ListXObject,
    count: u32,
    p_rects: *const D3d12Rect,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_scissors(count, p_rects);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_om_set_blend_factor(
    this: *mut ListXObject,
    blend: *const [f32; 4],
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        // D3D12 spec (`ID3D12GraphicsCommandList::OMSetBlendFactor`): `BlendFactor == NULL`
        // restores the default `[1.0, 1.0, 1.0, 1.0]`. Reject non-null misaligned pointers without
        // clobbering existing state.
        let rgba = if blend.is_null() {
            [1.0; 4]
        } else {
            // SAFETY: `checked_ref` validates `blend` for non-null and alignment before reading.
            let Some(&vals) = (unsafe { checked_ref(blend) }) else {
                return;
            };
            vals
        };
        let _ = obj.inner.recorder.lock().set_blend_factor(rgba);
    });
}

pub(crate) unsafe extern "win64" fn list_om_set_stencil_ref(
    this: *mut ListXObject,
    stencil_ref: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            let _ = obj.inner.recorder.lock().set_stencil_ref(stencil_ref);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_set_pipeline_state(
    this: *mut ListXObject,
    pso: *mut PsoXObject,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!("ListX({this:p})::SetPipelineState(pso={pso:p})");
            obj.inner.record_set_pipeline(pso);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_resource_barrier(
    this: *mut ListXObject,
    num_barriers: u32,
    p_barriers: *const D3d12ResourceBarrier,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!("ListX({this:p})::ResourceBarrier(n={num_barriers})");
            obj.inner.record_legacy_barriers(num_barriers, p_barriers);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_execute_bundle(
    this: *mut ListXObject,
    bundle: *mut ListXObject,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!("ListX({this:p})::ExecuteBundle(bundle={bundle:p})");
            obj.inner.record_execute_bundle(bundle);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_begin_query(
    this: *mut ListXObject,
    heap: *mut QueryHeapXObject,
    query_type: u32,
    index: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_query_mark(true, heap, query_type, index);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_end_query(
    this: *mut ListXObject,
    heap: *mut QueryHeapXObject,
    query_type: u32,
    index: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_query_mark(false, heap, query_type, index);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_resolve_query_data(
    this: *mut ListXObject,
    heap: *mut QueryHeapXObject,
    query_type: u32,
    start_index: u32,
    num_queries: u32,
    dst_buffer: *mut ResourceXObject,
    aligned_offset: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_resolve_query_data(
                heap,
                query_type,
                start_index,
                num_queries,
                dst_buffer,
                aligned_offset,
            );
        }
    });
}

pub(crate) unsafe extern "win64" fn list_set_predication(
    this: *mut ListXObject,
    buffer: *mut ResourceXObject,
    aligned_offset: u64,
    op: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_set_predication(buffer, aligned_offset, op);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_set_descriptor_heaps(
    this: *mut ListXObject,
    num_heaps: u32,
    pp_heaps: *const *mut HeapXObject,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!("ListX({this:p})::SetDescriptorHeaps(n={num_heaps})");
            obj.inner.record_set_descriptor_heaps(num_heaps, pp_heaps);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_set_root_signature<const IS_COMPUTE: bool>(
    this: *mut ListXObject,
    root_sig: *mut c_void,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!(
                "ListX({this:p})::Set{}RootSignature(rs={root_sig:p})",
                if IS_COMPUTE { "Compute" } else { "Graphics" }
            );
            obj.inner
                .record_set_root_signature(IS_COMPUTE, root_sig.cast());
        }
    });
}

pub(crate) unsafe extern "win64" fn list_set_root_table<const IS_COMPUTE: bool>(
    this: *mut ListXObject,
    root_parameter_index: u32,
    base_descriptor: D3d12GpuDescriptorHandle,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let bp = if IS_COMPUTE {
            PipelineBindPoint::Compute
        } else {
            PipelineBindPoint::Graphics
        };
        let offset = obj
            .inner
            .resolve_root_param_offset(IS_COMPUTE, root_parameter_index);
        if obj
            .inner
            .device
            .console_extended_descriptor_heap
            .load(std::sync::atomic::Ordering::Acquire)
        {
            // Xbox Series console ABI: root descriptor tables occupy 1 user SGPR (`ptr32_lo`).
            let ptr32 = (base_descriptor.ptr & 0xFFFF_FFFF) as u32;
            let _ = obj.inner.recorder.lock().set_root_data(bp, offset, &[ptr32]);
        } else {
            let _ = obj
                .inner
                .recorder
                .lock()
                .set_root_gpu_va(bp, offset, GpuVa(base_descriptor.ptr));
        }
    });
}

pub(crate) unsafe extern "win64" fn list_set_root_32bit_constant<const IS_COMPUTE: bool>(
    this: *mut ListXObject,
    root_parameter_index: u32,
    src_data: u32,
    dest_offset_in_32bit_values: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let bp = if IS_COMPUTE {
            PipelineBindPoint::Compute
        } else {
            PipelineBindPoint::Graphics
        };
        let offset = obj
            .inner
            .resolve_root_param_offset(IS_COMPUTE, root_parameter_index)
            .saturating_add(dest_offset_in_32bit_values);
        let _ = obj
            .inner
            .recorder
            .lock()
            .set_root_data(bp, offset, &[src_data]);
    });
}

pub(crate) unsafe extern "win64" fn list_set_root_32bit_constants<const IS_COMPUTE: bool>(
    this: *mut ListXObject,
    root_parameter_index: u32,
    num_32bit_values: u32,
    p_src_data: *const u32,
    dest_offset_in_32bit_values: u32,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        // SAFETY: Validated for non-null (when count > 0), alignment, and bounds.
        let Some(words) = (unsafe { checked_slice(p_src_data, num_32bit_values as usize) }) else {
            return;
        };
        if words.is_empty() {
            return;
        }
        let bp = if IS_COMPUTE {
            PipelineBindPoint::Compute
        } else {
            PipelineBindPoint::Graphics
        };
        let offset = obj
            .inner
            .resolve_root_param_offset(IS_COMPUTE, root_parameter_index)
            .saturating_add(dest_offset_in_32bit_values);
        let _ = obj.inner.recorder.lock().set_root_data(bp, offset, words);
    });
}

pub(crate) unsafe extern "win64" fn list_set_root_view<const IS_COMPUTE: bool>(
    this: *mut ListXObject,
    root_parameter_index: u32,
    buffer_location: D3d12GpuVirtualAddress,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let bp = if IS_COMPUTE {
            PipelineBindPoint::Compute
        } else {
            PipelineBindPoint::Graphics
        };
        let offset = obj
            .inner
            .resolve_root_param_offset(IS_COMPUTE, root_parameter_index);
        let _ = obj
            .inner
            .recorder
            .lock()
            .set_root_gpu_va(bp, offset, GpuVa(buffer_location));
    });
}

pub(crate) unsafe extern "win64" fn list_ia_set_index_buffer(
    this: *mut ListXObject,
    view: *const D3d12IndexBufferView,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_index_buffer(view);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_ia_set_vertex_buffers(
    this: *mut ListXObject,
    start_slot: u32,
    num_views: u32,
    p_views: *const D3d12VertexBufferView,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_vertex_buffers(start_slot, num_views, p_views);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_om_set_render_targets(
    this: *mut ListXObject,
    num_rtvs: u32,
    p_rtvs: *const D3d12CpuDescriptorHandle,
    rts_single_handle: i32,
    p_dsv: *const D3d12CpuDescriptorHandle,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            crate::d3d12_trace_v!(
                "ListX({this:p})::OMSetRenderTargets(n={num_rtvs}, dsv={p_dsv:p})"
            );
            obj.inner
                .record_om_set_render_targets(num_rtvs, p_rtvs, rts_single_handle, p_dsv);
        }
    });
}

pub(crate) unsafe extern "win64" fn list_clear_dsv(
    this: *mut ListXObject,
    dsv_handle: D3d12CpuDescriptorHandle,
    clear_flags: u32,
    depth: f32,
    stencil: u8,
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let inner = &obj.inner;
        let dsv = inner
            .device
            .views
            .lock()
            .get_dsv(dsv_handle.ptr)
            .unwrap_or(DepthStencilView {
                base_va: GpuVa(dsv_handle.ptr),
                ..DepthStencilView::default()
            });
        let rects = read_rects(num_rects, p_rects);
        let flags = ClearDepthStencilFlags {
            clear_depth: (clear_flags & 1) != 0,
            clear_stencil: (clear_flags & 2) != 0,
        };
        let _ = inner
            .recorder
            .lock()
            .clear_depth_stencil(dsv, flags, depth, stencil, &rects);
    });
}

pub(crate) unsafe extern "win64" fn list_clear_rtv(
    this: *mut ListXObject,
    rtv_handle: D3d12CpuDescriptorHandle,
    color_rgba: *const [f32; 4],
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(obj), Some(&rgba)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(color_rgba) },
        ) else {
            return;
        };
        let inner = &obj.inner;
        let rtv = inner
            .device
            .views
            .lock()
            .get_rtv(rtv_handle.ptr)
            .unwrap_or(RenderTargetView {
                base_va: GpuVa(rtv_handle.ptr),
                ..RenderTargetView::default()
            });
        let rects = read_rects(num_rects, p_rects);
        let _ = inner
            .recorder
            .lock()
            .clear_render_target(rtv, rgba, &rects);
    });
}

pub(crate) unsafe extern "win64" fn list_clear_uav_uint(
    this: *mut ListXObject,
    gpu_handle: D3d12GpuDescriptorHandle,
    cpu_handle: D3d12CpuDescriptorHandle,
    resource: *mut ResourceXObject,
    values: *const [u32; 4],
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(obj), Some(res_obj), Some(&vals)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(resource) },
            unsafe { checked_ref(values) },
        ) else {
            return;
        };
        let rects = read_rects(num_rects, p_rects);
        let _ = obj.inner.recorder.lock().clear_uav_uint(
            res_obj.inner.id,
            GpuVa(gpu_handle.ptr),
            GpuVa(cpu_handle.ptr),
            vals,
            &rects,
        );
    });
}

pub(crate) unsafe extern "win64" fn list_clear_uav_float(
    this: *mut ListXObject,
    gpu_handle: D3d12GpuDescriptorHandle,
    cpu_handle: D3d12CpuDescriptorHandle,
    resource: *mut ResourceXObject,
    values: *const [f32; 4],
    num_rects: u32,
    p_rects: *const D3d12Rect,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(obj), Some(res_obj), Some(&vals)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(resource) },
            unsafe { checked_ref(values) },
        ) else {
            return;
        };
        let rects = read_rects(num_rects, p_rects);
        let _ = obj.inner.recorder.lock().clear_uav_float(
            res_obj.inner.id,
            GpuVa(gpu_handle.ptr),
            GpuVa(cpu_handle.ptr),
            vals,
            &rects,
        );
    });
}

pub(crate) unsafe extern "win64" fn list_discard_resource(
    this: *mut ListXObject,
    resource: *mut ResourceXObject,
    region: *const D3d12DiscardRegion,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.record_discard_resource(resource, region);
        }
    });
}

fn read_rects(num_rects: u32, p_rects: *const D3d12Rect) -> Vec<ScissorRect> {
    // SAFETY: Validated for non-null (when count > 0), alignment, and bounds.
    let Some(slice) = (unsafe { checked_slice(p_rects, num_rects as usize) }) else {
        return Vec::new();
    };
    slice.iter().map(convert_rect).collect()
}

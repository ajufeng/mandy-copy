//! `DeviceX` pipeline creation & Xbox `Serialize/Deserialize*PipelineStateX` methods
//! (slots 10, 11, 56, 57, 60, 62, 66, 67, 86), decoding Blob A via `vk-rdna-decode::blob_a`
//! and `vk-pipelines::BlobAPsoState`.
//!
//! Slots 57 & 67 match the exact 4-arg retail Xbox COM ABI `(this, p_desc, riid, ppv_out)`
//! verified against `runtime/shims/d3d12_xs_device.cpp:5405-5415, 5632-5646`.

use std::ffi::c_void;
use std::sync::Arc;

use vk_cmd_ir::PipelineBindPoint;
use vk_pipelines::BlobAPsoState;
use vk_rdna_decode::{decode_blob_a_blend, decode_blob_a_depth_raster};

use crate::com::{ComObject, hand_out_com};
use crate::device::DeviceXObject;
use crate::ffi::{checked_mut, checked_ref, checked_slice, ffi_guard};
use crate::objects::{PSO_VTABLE, PsoXInner, PsoXObject};
use crate::types::{
    D3d12ComputePipelineStateDescHead, D3d12GraphicsPipelineStateDescHead,
    D3d12PipelineStateStreamDesc, DXGI_ERROR_MORE_DATA, E_FAIL, E_INVALIDARG, Guid, HResult, S_OK,
    XboxNativeComputePipelineStateDesc, XboxNativeGraphicsPipelineStateDesc,
};

/// Validates a `(ptr, size)` native pipeline blob pair and returns its byte slice.
///
/// # Safety
/// Non-null `ptr` must point to at least `size` readable bytes.
unsafe fn validate_blob_pair<'a>(ptr: *const u8, size: u64) -> Option<&'a [u8]> {
    let len = usize::try_from(size).ok()?;
    if len == 0 {
        return Some(&[]);
    }
    // SAFETY: `checked_slice` verifies non-null, alignment, and `isize::MAX` bounds.
    unsafe { checked_slice(ptr, len) }
}

/// Slot 10 & 60: `CreateGraphicsPipelineState` / `CreateGraphicsPipelineStateX`.
pub(crate) unsafe extern "win64" fn dev_create_graphics_pso(
    this: *mut DeviceXObject,
    p_desc: *const D3d12GraphicsPipelineStateDescHead,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(_desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Graphics,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: Vec::new(),
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 11: `CreateComputePipelineState`.
pub(crate) unsafe extern "win64" fn dev_create_compute_pso(
    this: *mut DeviceXObject,
    p_desc: *const D3d12ComputePipelineStateDescHead,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(_desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Compute,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: Vec::new(),
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 62: Console `CreateComputePipelineStateX(desc, reserved0, reserved1, riid, ppv_out)`.
pub(crate) unsafe extern "win64" fn dev_create_compute_pso_x(
    this: *mut DeviceXObject,
    p_desc: *const D3d12ComputePipelineStateDescHead,
    _reserved0: *const c_void,
    _reserved1: *const c_void,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    // SAFETY: Forwards validated args to `dev_create_compute_pso`.
    unsafe { dev_create_compute_pso(this, p_desc, riid, ppv_out) }
}

/// Slot 86: `CreatePipelineState` (pipeline state subobject stream).
pub(crate) unsafe extern "win64" fn dev_create_pipeline_state_stream(
    this: *mut DeviceXObject,
    p_desc: *const D3d12PipelineStateStreamDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(stream)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated for non-null (when size > 0) and `isize::MAX` bounds.
        let Some(bytes) =
            (unsafe { checked_slice(stream.p_pipeline_state_subobject_stream, stream.size_in_bytes) })
        else {
            return E_INVALIDARG;
        };
        let mut bind_point = PipelineBindPoint::Graphics;
        if bytes.len() >= 4 {
            let first_tag = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if first_tag == 6 {
                bind_point = PipelineBindPoint::Compute;
            }
        }
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: Vec::new(),
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 56 & 66: `SerializeGraphicsPipelineStateX` / `SerializeComputePipelineStateX`.
pub(crate) unsafe extern "win64" fn dev_serialize_pso_x(
    this: *mut DeviceXObject,
    pso: *mut PsoXObject,
    p_size: *mut usize,
    p_buffer: *mut u8,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(_dev), Some(pso_obj), Some(size_ref)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(pso) },
            unsafe { checked_mut(p_size) },
        ) else {
            return E_INVALIDARG;
        };
        let blob = &pso_obj.inner.serialized_blob;
        let required = blob.len();
        let cap = std::mem::replace(size_ref, required);
        if p_buffer.is_null() {
            return S_OK;
        }
        if cap < required {
            return DXGI_ERROR_MORE_DATA;
        }
        if required > 0 {
            // SAFETY: Caller supplied `cap >= required` writable bytes.
            unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), p_buffer, required) };
        }
        S_OK
    })
}

/// Slot 57: `DeserializeGraphicsPipelineStateX(this, p_desc, riid, ppv_out)` (exact 4-arg retail
/// Xbox ABI, `d3d12_xs_device.cpp:5632-5646`).
///
/// Decodes `p_desc->p_state_blob` (`state_blob_size`) via `vk_rdna_decode::blob_a` and
/// `vk_pipelines::BlobAPsoState`, and validates every `(ptr, size)` pair in the descriptor.
pub(crate) unsafe extern "win64" fn dev_deserialize_graphics_pso_x(
    this: *mut DeviceXObject,
    p_desc: *const XboxNativeGraphicsPipelineStateDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        // Validate every `(ptr, size)` pair in the retail graphics descriptor.
        // SAFETY: Each pair is validated by `validate_blob_pair` for null and `isize::MAX`.
        let (
            Some(state_blob),
            Some(_pipeline_blob),
            Some(_prog_a),
            Some(_stage_a),
            Some(_prog_b),
            Some(_stage_b),
        ) = (
            unsafe { validate_blob_pair(desc.p_state_blob, desc.state_blob_size) },
            unsafe { validate_blob_pair(desc.p_pipeline_blob, desc.pipeline_blob_size) },
            unsafe { validate_blob_pair(desc.p_prog_a, desc.prog_a_size) },
            unsafe { validate_blob_pair(desc.p_stage_a, desc.stage_a_size) },
            unsafe { validate_blob_pair(desc.p_prog_b, desc.prog_b_size) },
            unsafe { validate_blob_pair(desc.p_stage_b, desc.stage_b_size) },
        )
        else {
            return E_INVALIDARG;
        };
        if state_blob.is_empty() && desc.pipeline_blob_size == 0 {
            return E_INVALIDARG;
        }
        let blend_regs = if state_blob.is_empty() {
            None
        } else {
            decode_blob_a_blend(state_blob)
        };
        let depth_raster_regs = if state_blob.is_empty() {
            None
        } else {
            decode_blob_a_depth_raster(state_blob)
        };
        let blob_a_state = if state_blob.is_empty() {
            None
        } else {
            BlobAPsoState::from_raw_blob_a(state_blob)
        };

        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Graphics,
            blob_a_state,
            blend_regs,
            depth_raster_regs,
            serialized_blob: state_blob.to_vec(),
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 67: `DeserializeComputePipelineStateX(this, p_desc, riid, ppv_out)` (exact 4-arg retail
/// Xbox ABI, `d3d12_xs_device.cpp:5405-5415`).
pub(crate) unsafe extern "win64" fn dev_deserialize_compute_pso_x(
    this: *mut DeviceXObject,
    p_desc: *const XboxNativeComputePipelineStateDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        // Validate every `(ptr, size)` pair in the retail compute descriptor.
        // SAFETY: Each pair is validated by `validate_blob_pair` for null and `isize::MAX`.
        let (Some(kind0), Some(kind1), Some(_kind6), Some(_kind7)) = (
            unsafe { validate_blob_pair(desc.p_kind0, desc.kind0_size) },
            unsafe { validate_blob_pair(desc.p_kind1, desc.kind1_size) },
            unsafe { validate_blob_pair(desc.p_kind6, desc.kind6_size) },
            unsafe { validate_blob_pair(desc.p_kind7, desc.kind7_size) },
        ) else {
            return E_INVALIDARG;
        };
        if kind0.is_empty() && kind1.is_empty() && desc.kind6_size == 0 && desc.kind7_size == 0 {
            return E_INVALIDARG;
        }
        let primary = if !kind0.is_empty() { kind0 } else { kind1 };
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Compute,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: primary.to_vec(),
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

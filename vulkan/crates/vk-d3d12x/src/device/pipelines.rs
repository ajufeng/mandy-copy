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
use vk_rdna_decode::{ShaderStage, decode_blob_a_blend, decode_blob_a_depth_raster, parse_programs};

/// Default compute local workgroup size fallback when shader metadata is absent or unrecognized.
pub(crate) const DEFAULT_COMPUTE_WORKGROUP_SIZE: [u32; 3] = [1, 1, 1];

/// SPIR-V binary magic word (`0x07230203`).
const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V `OpExecutionMode` opcode (`16`).
const SPIRV_OP_EXECUTION_MODE: u32 = 16;
/// SPIR-V `ExecutionMode::LocalSize` operand (`17`).
const SPIRV_EXEC_MODE_LOCAL_SIZE: u32 = 17;

/// Extracts a valid non-zero compute local workgroup size `[x, y, z]` from a shader blob
/// (supporting raw SPIR-V `OpExecutionMode LocalSize`, DXBC with `PSV0`/`FSSM`/`FSPX`/`XBCH`,
/// bare `FSSM`, and bare `FSPX`).
fn extract_compute_workgroup_size(blob: &[u8]) -> Option<[u32; 3]> {
    if blob.is_empty() {
        return None;
    }
    // 1. Raw SPIR-V binary (`OpExecutionMode <id> LocalSize <x> <y> <z>`).
    if blob.len() >= 20
        && blob.len().is_multiple_of(4)
        && u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) == SPIRV_MAGIC
    {
        let word_count = blob.len() / 4;
        let read_word = |idx: usize| -> u32 {
            let off = idx * 4;
            u32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]])
        };
        let mut pos = 5usize;
        while pos < word_count {
            let header = read_word(pos);
            let wc = (header >> 16) as usize;
            let op = header & 0xFFFF;
            if wc == 0 || pos + wc > word_count {
                break;
            }
            if op == SPIRV_OP_EXECUTION_MODE
                && wc >= 6
                && read_word(pos + 2) == SPIRV_EXEC_MODE_LOCAL_SIZE
            {
                let wg = [read_word(pos + 3), read_word(pos + 4), read_word(pos + 5)];
                if wg[0] > 0 && wg[1] > 0 && wg[2] > 0 {
                    return Some(wg);
                }
            }
            pos += wc;
        }
    }
    // 2. DXBC (`PSV0`/`FSSM`/`FSPX`/`XBCH`), bare `FSSM`, or bare `FSPX`.
    if let Ok(programs) = parse_programs(blob) {
        if let Some(cs) = programs
            .iter()
            .find(|p| p.stage == ShaderStage::Cs && p.num_threads.iter().all(|&t| t > 0))
        {
            return Some(cs.num_threads);
        }
        if let Some(any) = programs
            .iter()
            .find(|p| p.num_threads.iter().all(|&t| t > 0))
        {
            return Some(any.num_threads);
        }
    }
    None
}

/// Extracts compute local workgroup size `[x, y, z]` from a raw slot-67 `kind0` FSPX compute
/// packet (`[u16; 3]` at byte offset `0x0C..0x12`), falling back to [`extract_compute_workgroup_size`].
fn extract_kind0_workgroup_size(kind0: &[u8]) -> Option<[u32; 3]> {
    if let Some(wg) = extract_compute_workgroup_size(kind0) {
        return Some(wg);
    }
    if kind0.len() >= 0x1C {
        let x = u32::from(u16::from_le_bytes([kind0[0x0C], kind0[0x0D]]));
        let y = u32::from(u16::from_le_bytes([kind0[0x0E], kind0[0x0F]]));
        let z = u32::from(u16::from_le_bytes([kind0[0x10], kind0[0x11]]));
        if (1..=1024).contains(&x)
            && (1..=1024).contains(&y)
            && (1..=1024).contains(&z)
            && x.saturating_mul(y).saturating_mul(z) <= 1024
        {
            return Some([x, y, z]);
        }
    }
    None
}

use crate::com::{ComObject, hand_out_com};
use crate::device::DeviceXObject;
use crate::ffi::{checked_mut, checked_ref, checked_slice, ffi_guard};
use crate::hooks::{GuestComputePsoRequest, GuestGraphicsPsoRequest};
use crate::objects::{PSO_VTABLE, PsoXInner, PsoXObject};
use crate::types::{
    D3d12ComputePipelineStateDescHead, D3d12GraphicsPipelineStateDescHead,
    D3d12PipelineStateStreamDesc, D3d12ShaderBytecode, DXGI_ERROR_MORE_DATA, E_FAIL, E_INVALIDARG,
    Guid, HResult, S_OK, XboxNativeComputePipelineStateDesc, XboxNativeGraphicsPipelineStateDesc,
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

/// Extracts an optional `D3D12_SHADER_BYTECODE` blob if both pointer and length are non-empty.
///
/// # Safety
/// Non-null `bc.p_shader_bytecode` must point to at least `bc.byte_length` readable bytes.
unsafe fn extract_shader_bytecode(bc: D3d12ShaderBytecode) -> Option<Vec<u8>> {
    if bc.byte_length == 0 || bc.p_shader_bytecode.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees readable shader bytecode when non-null and non-empty.
    unsafe { checked_slice(bc.p_shader_bytecode, bc.byte_length) }.map(|s| s.to_vec())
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
        let (Some(dev), Some(desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        if let Some(ref hook) = state.pipeline_hook {
            let mut req = GuestGraphicsPsoRequest::new(id);
            // SAFETY: Guest descriptor carries valid bytecode pointers when lengths are non-zero.
            unsafe {
                req.vs = extract_shader_bytecode(desc.vs);
                req.ps = extract_shader_bytecode(desc.ps);
                req.ds = extract_shader_bytecode(desc.ds);
                req.hs = extract_shader_bytecode(desc.hs);
                req.gs = extract_shader_bytecode(desc.gs);
            }
            if req.vs.is_some()
                || req.ps.is_some()
                || req.ds.is_some()
                || req.hs.is_some()
                || req.gs.is_some()
            {
                hook.on_create_graphics_pso(req);
            }
        }
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Graphics,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: Vec::new(),
            compute_workgroup_size: DEFAULT_COMPUTE_WORKGROUP_SIZE,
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
        let (Some(dev), Some(desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        // SAFETY: Guest descriptor carries a valid CS bytecode pointer when length > 0.
        let cs = unsafe { extract_shader_bytecode(desc.cs) };
        let compute_workgroup_size = cs
            .as_deref()
            .and_then(extract_compute_workgroup_size)
            .unwrap_or(DEFAULT_COMPUTE_WORKGROUP_SIZE);
        if let Some(ref hook) = state.pipeline_hook
            && cs.is_some()
        {
            let mut req = GuestComputePsoRequest::new(id);
            req.cs = cs;
            hook.on_create_compute_pso(req);
        }
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Compute,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: Vec::new(),
            compute_workgroup_size,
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

/// Parses 8-byte aligned D3D12 pipeline-state subobject stream tags (`VS`/`PS`/`DS`/`HS`/`GS`/`CS`).
///
/// # Safety
/// Shader bytecode pointers embedded inside subobjects must be valid readable pointers when non-null.
unsafe fn parse_pso_subobject_stream(
    bytes: &[u8],
    id: vk_cmd_ir::PipelineId,
) -> (
    PipelineBindPoint,
    Option<GuestComputePsoRequest>,
    Option<GuestGraphicsPsoRequest>,
) {
    let mut bind_point = PipelineBindPoint::Graphics;
    let mut cs_req = GuestComputePsoRequest::new(id);
    let mut gfx_req = GuestGraphicsPsoRequest::new(id);
    let mut has_gfx = false;

    let mut off = 0usize;
    while off + 4 <= bytes.len() {
        let tag = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        if tag == 6 {
            bind_point = PipelineBindPoint::Compute;
        }
        match tag {
            // `ROOT_SIGNATURE` (0): 8-byte aligned tag + 8-byte pointer = 16 bytes
            0 => off = off.saturating_add(16),
            // Shader bytecode subobjects (`VS`=1, `PS`=2, `DS`=3, `HS`=4, `GS`=5, `CS`=6,
            // `AS`=24, `MS`=25): 8-byte aligned tag + 16-byte `D3D12_SHADER_BYTECODE` = 24 bytes.
            1..=6 | 24 | 25 => {
                if off + 24 > bytes.len() {
                    break;
                }
                let ptr_raw = usize::from_le_bytes(
                    bytes[off + 8..off + 16].try_into().unwrap_or([0; 8]),
                );
                let len_raw = usize::from_le_bytes(
                    bytes[off + 16..off + 24].try_into().unwrap_or([0; 8]),
                );
                let bc = D3d12ShaderBytecode {
                    p_shader_bytecode: ptr_raw as *const u8,
                    byte_length: len_raw,
                };
                // SAFETY: Caller guarantees embedded bytecode pointers are valid when non-null.
                let extracted = unsafe { extract_shader_bytecode(bc) };
                match tag {
                    1 => {
                        has_gfx |= extracted.is_some();
                        gfx_req.vs = extracted;
                    }
                    2 => {
                        has_gfx |= extracted.is_some();
                        gfx_req.ps = extracted;
                    }
                    3 => {
                        has_gfx |= extracted.is_some();
                        gfx_req.ds = extracted;
                    }
                    4 => {
                        has_gfx |= extracted.is_some();
                        gfx_req.hs = extracted;
                    }
                    5 => {
                        has_gfx |= extracted.is_some();
                        gfx_req.gs = extracted;
                    }
                    6 => {
                        bind_point = PipelineBindPoint::Compute;
                        cs_req.cs = extracted;
                    }
                    _ => {}
                }
                off = off.saturating_add(24);
            }
            // Exact Win64 x86-64 8-byte-aligned `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` strides:
            // `STREAM_OUTPUT` (7): tag(4)+pad(4)+32 = 40
            7 => off = off.saturating_add(40),
            // `BLEND` (8): tag(4)+328 = 332 -> 336
            8 => off = off.saturating_add(336),
            // 4-byte scalar subobjects (`SAMPLE_MASK`=9, `IB_STRIP_CUT`=13, `PRIMITIVE_TOPOLOGY`=14,
            // `DEPTH_STENCIL_FORMAT`=16, `NODE_MASK`=18, `FLAGS`=20): tag(4)+4 = 8
            9 | 13 | 14 | 16 | 18 | 20 => off = off.saturating_add(8),
            // `RASTERIZER` (10), `RASTERIZER1` (27), `RASTERIZER2` (28): tag(4)+40 = 44 -> 48
            10 | 27 | 28 => off = off.saturating_add(48),
            // `DEPTH_STENCIL` (11): tag(4)+52 = 56
            11 => off = off.saturating_add(56),
            // `INPUT_LAYOUT` (12), `CACHED_PSO` (19): tag(4)+pad(4)+16 = 24
            12 | 19 => off = off.saturating_add(24),
            // `RENDER_TARGET_FORMATS` (15): tag(4)+36 = 40
            15 => off = off.saturating_add(40),
            // `SAMPLE_DESC` (17): tag(4)+8 = 12 -> 16
            17 => off = off.saturating_add(16),
            // `DEPTH_STENCIL1` (21), `DEPTH_STENCIL2` (26): tag(4)+56/60 -> 64
            21 | 26 => off = off.saturating_add(64),
            // `VIEW_INSTANCING` (22): tag(4)+pad(4)+24 = 32
            22 => off = off.saturating_add(32),
            _ => break,
        }
    }

    let cs_out = cs_req.cs.is_some().then_some(cs_req);
    let gfx_out = has_gfx.then_some(gfx_req);
    (bind_point, cs_out, gfx_out)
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
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        // SAFETY: `bytes` was validated above; embedded shader pointers follow D3D12 stream ABI.
        let (bind_point, cs_req, gfx_req) = unsafe { parse_pso_subobject_stream(bytes, id) };
        let compute_workgroup_size = cs_req
            .as_ref()
            .and_then(|req| req.cs.as_deref())
            .and_then(extract_compute_workgroup_size)
            .unwrap_or(DEFAULT_COMPUTE_WORKGROUP_SIZE);
        if let Some(ref hook) = state.pipeline_hook {
            if let Some(req) = cs_req {
                hook.on_create_compute_pso(req);
            } else if let Some(req) = gfx_req {
                hook.on_create_graphics_pso(req);
            }
        }
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: Vec::new(),
            compute_workgroup_size,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

/// Xbox `CreateDerivedPipelineState` (device slot 55) record byte size (`0x14c` = 4-byte tag +
/// 328-byte payload).
const DERIVED_PSO_RECORD_SIZE: usize = 0x14c;
/// Maximum number of derived state override records accepted by Xbox slot 55.
const DERIVED_PSO_MAX_RECORDS: u32 = 4;

/// Slot 55: `CreateDerivedPipelineState(p_base_pso, count, p_records, riid, ppv_out)`.
///
/// Validates `count in 1..=4`, each `0x14c`-byte record header tag (`0` DepthStencil, `1`
/// Rasterizer, `2` Blend, `3` SampleMask, `5` StencilReadWriteMask), and clones the base PSO's
/// metadata into a fresh `PsoXObject` registered with `pipeline_hook`.
pub(crate) unsafe extern "win64" fn dev_create_derived_pso(
    this: *mut DeviceXObject,
    base_pso: *mut PsoXObject,
    count: u32,
    p_records: *const u8,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(base_obj)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(base_pso) })
        else {
            return E_INVALIDARG;
        };
        if count == 0 || count > DERIVED_PSO_MAX_RECORDS {
            return E_INVALIDARG;
        }
        let Some(total_bytes) = (count as usize).checked_mul(DERIVED_PSO_RECORD_SIZE) else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated non-null and bounded `count * 0x14c` readable bytes.
        let Some(records) = (unsafe { checked_slice(p_records, total_bytes) }) else {
            return E_INVALIDARG;
        };
        for i in 0..(count as usize) {
            let off = i * DERIVED_PSO_RECORD_SIZE;
            let tag = u32::from_le_bytes(
                records[off..off + 4].try_into().unwrap_or([0xFF; 4]),
            );
            if !matches!(tag, 0 | 1 | 2 | 3 | 5) {
                crate::d3d12_trace!(
                    "CreateDerivedPipelineState(slot 55) rejected unknown tag={tag}"
                );
                return E_INVALIDARG;
            }
        }
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        crate::d3d12_trace!(
            "CreateDerivedPipelineState(slot 55) base={:?} count={count} -> id={:?}",
            base_obj.inner.id,
            id
        );
        if let Some(ref hook) = state.pipeline_hook {
            hook.on_create_derived_pso(base_obj.inner.id, id);
        }
        let inner = PsoXInner {
            inline_record: base_obj.inner.inline_record,
            device: state,
            id,
            bind_point: base_obj.inner.bind_point,
            blob_a_state: base_obj.inner.blob_a_state,
            blend_regs: base_obj.inner.blend_regs,
            depth_raster_regs: base_obj.inner.depth_raster_regs,
            serialized_blob: base_obj.inner.serialized_blob.clone(),
            compute_workgroup_size: base_obj.inner.compute_workgroup_size,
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
        let (
            Some(state_blob),
            Some(pipeline_blob),
            Some(prog_a),
            Some(stage_a),
            Some(prog_b),
            Some(stage_b),
            Some(prog_ms),
            Some(stage_ms),
        ) = (
            // SAFETY: Each pair is validated by `validate_blob_pair` for null and `isize::MAX`.
            unsafe {
                (
                    validate_blob_pair(desc.p_state_blob, desc.state_blob_size),
                    validate_blob_pair(desc.p_pipeline_blob, desc.pipeline_blob_size),
                    validate_blob_pair(desc.p_prog_a, desc.prog_a_size),
                    validate_blob_pair(desc.p_stage_a, desc.stage_a_size),
                    validate_blob_pair(desc.p_prog_b, desc.prog_b_size),
                    validate_blob_pair(desc.p_stage_b, desc.stage_b_size),
                    validate_blob_pair(desc.stages_extra[0].p_code, desc.stages_extra[0].code_size),
                    validate_blob_pair(
                        desc.stages_extra[0].p_records,
                        desc.stages_extra[0].records_size,
                    ),
                )
            }
        )
        else {
            crate::d3d12_trace!("DeserializeGraphicsPipelineStateX(slot 57) FAILED validate_blob_pair");
            return E_INVALIDARG;
        };
        if state_blob.is_empty() && desc.pipeline_blob_size == 0 {
            crate::d3d12_trace!("DeserializeGraphicsPipelineStateX(slot 57) FAILED empty blobs");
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
        if let Some(ref hook) = state.pipeline_hook {
            let mut req = GuestGraphicsPsoRequest::new(id);
            req.state_blob = (!state_blob.is_empty()).then(|| state_blob.to_vec());
            req.pipeline_blob = (!pipeline_blob.is_empty()).then(|| pipeline_blob.to_vec());
            req.prog_a = (!prog_a.is_empty()).then(|| prog_a.to_vec());
            req.stage_a = (!stage_a.is_empty()).then(|| stage_a.to_vec());
            req.prog_b = (!prog_b.is_empty()).then(|| prog_b.to_vec());
            req.stage_b = (!stage_b.is_empty()).then(|| stage_b.to_vec());
            req.prog_ms = (!prog_ms.is_empty()).then(|| prog_ms.to_vec());
            req.stage_ms = (!stage_ms.is_empty()).then(|| stage_ms.to_vec());
            req.blob_a_state = blob_a_state;
            hook.on_create_graphics_pso(req);
        }
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Graphics,
            blob_a_state,
            blend_regs,
            depth_raster_regs,
            serialized_blob: state_blob.to_vec(),
            compute_workgroup_size: DEFAULT_COMPUTE_WORKGROUP_SIZE,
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
        let (Some(kind0), Some(kind1), Some(kind6), Some(kind7)) = (unsafe {
            (
                validate_blob_pair(desc.p_kind0, desc.kind0_size),
                validate_blob_pair(desc.p_kind1, desc.kind1_size),
                validate_blob_pair(desc.p_kind6, desc.kind6_size),
                validate_blob_pair(desc.p_kind7, desc.kind7_size),
            )
        }) else {
            crate::d3d12_trace!("DeserializeComputePipelineStateX(slot 67) FAILED validate_blob_pair");
            return E_INVALIDARG;
        };
        if kind0.is_empty() && kind1.is_empty() && desc.kind6_size == 0 && desc.kind7_size == 0 {
            crate::d3d12_trace!("DeserializeComputePipelineStateX(slot 67) FAILED empty blobs");
            return E_INVALIDARG;
        }
        let primary = if !kind0.is_empty() { kind0 } else { kind1 };
        let compute_workgroup_size = extract_kind0_workgroup_size(kind0)
            .or_else(|| extract_compute_workgroup_size(kind1))
            .unwrap_or(DEFAULT_COMPUTE_WORKGROUP_SIZE);
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_pipeline_id();
        if let Some(ref hook) = state.pipeline_hook {
            let mut req = GuestComputePsoRequest::new(id);
            req.kind0 = (!kind0.is_empty()).then(|| kind0.to_vec());
            req.kind1 = (!kind1.is_empty()).then(|| kind1.to_vec());
            req.kind6 = (!kind6.is_empty()).then(|| kind6.to_vec());
            req.kind7 = (!kind7.is_empty()).then(|| kind7.to_vec());
            hook.on_create_compute_pso(req);
        }
        let inner = PsoXInner {
            inline_record: [0; 8],
            device: state,
            id,
            bind_point: PipelineBindPoint::Compute,
            blob_a_state: None,
            blend_regs: None,
            depth_raster_regs: None,
            serialized_blob: primary.to_vec(),
            compute_workgroup_size,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&PSO_VTABLE, inner), riid, ppv_out) }
    })
}

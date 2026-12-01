//! D3D12 graphics PSO fixed-function decoder, subobject stream decoder (with Xbox console enum
//! remapping matching `runtime/shims/d3d12_xs_pso_stream.cpp`), and `CreateDerivedPipelineState`
//! (slot 55) override record decoder.

use std::mem::size_of;

use vk_cmd_ir::{PipelineBindPoint, PipelineId};
use vk_pipelines::{
    BlendStateSpec, ColorBlendAttachment, DepthStencilOverride, DepthStencilState,
    DerivedPsoOverride, GraphicsFixedState, RasterizerState, RawD3d12InputElement,
    build_d3d12_blend_attachment, build_d3d12_rasterizer_state, build_d3d12_rendering_formats,
    build_d3d12_stencil_face, build_d3d12_vertex_input, map_d3d12_compare_op, map_d3d12_dsv_format,
    map_d3d12_logic_op, map_d3d12_sample_count, map_d3d12_topology_type,
};

pub use super::pso_types::{
    D3d12BlendDesc, D3d12CachedPipelineState, D3d12DepthStencilDesc, D3d12DepthStencilDesc1,
    D3d12DepthStencilDesc2, D3d12DepthStencilOpDesc, D3d12DepthStencilOpDesc1,
    D3d12GraphicsPipelineStateDesc, D3d12InputElementDesc, D3d12InputLayoutDesc,
    D3d12RasterizerDesc, D3d12RasterizerDesc1, D3d12RasterizerDesc2, D3d12RenderTargetBlendDesc,
    D3d12RtFormatArray, D3d12StreamOutputDesc,
};
use crate::ffi::checked_slice;
use crate::hooks::{GuestComputePsoRequest, GuestGraphicsPsoRequest};
use crate::types::{D3d12ShaderBytecode, DxgiSampleDesc};

/// Maximum number of input elements read from a guest `D3D12_INPUT_LAYOUT_DESC`.
const MAX_INPUT_ELEMENTS: usize = 32;
/// Maximum PSO subobject stream byte size accepted (`64 KiB`, matching `d3d12_xs_pso_stream.cpp`).
const MAX_STREAM_BYTES: usize = 64 * 1024;
/// Xbox `CreateDerivedPipelineState` (device slot 55) record byte size (`0x14c`).
pub(crate) const DERIVED_PSO_RECORD_SIZE: usize = 0x14c;
/// Maximum number of derived state override records accepted by Xbox slot 55.
pub(crate) const DERIVED_PSO_MAX_RECORDS: u32 = 4;

#[inline]
fn read_pod<T: Copy>(bytes: &[u8]) -> Option<T> {
    if bytes.len() < size_of::<T>() {
        return None;
    }
    // SAFETY: `T` is a `#[repr(C)]` plain-old-data struct and `bytes.len() >= size_of::<T>()`.
    Some(unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) })
}

pub(crate) fn decode_blend_desc(d: &D3d12BlendDesc) -> BlendStateSpec {
    let mut attachments = [ColorBlendAttachment::default(); 8];
    for (dst, src) in attachments.iter_mut().zip(d.render_target.iter()) {
        *dst = build_d3d12_blend_attachment(
            src.blend_enable != 0,
            src.src_blend,
            src.dest_blend,
            src.blend_op,
            src.src_blend_alpha,
            src.dest_blend_alpha,
            src.blend_op_alpha,
            src.render_target_write_mask,
        );
    }
    BlendStateSpec {
        alpha_to_coverage_enable: d.alpha_to_coverage_enable != 0,
        independent_blend_enable: d.independent_blend_enable != 0,
        logic_op_enable: d.render_target[0].logic_op_enable != 0,
        logic_op: map_d3d12_logic_op(d.render_target[0].logic_op),
        attachments,
    }
}

pub(crate) fn decode_rasterizer_desc(d: &D3d12RasterizerDesc) -> RasterizerState {
    build_d3d12_rasterizer_state(
        d.fill_mode,
        d.cull_mode,
        d.front_counter_clockwise != 0,
        d.depth_bias as f32,
        d.depth_bias_clamp,
        d.slope_scaled_depth_bias,
        d.depth_clip_enable != 0,
        d.conservative_raster,
    )
}

fn decode_rasterizer_desc1(d: &D3d12RasterizerDesc1) -> RasterizerState {
    build_d3d12_rasterizer_state(
        d.fill_mode,
        d.cull_mode,
        d.front_counter_clockwise != 0,
        d.depth_bias,
        d.depth_bias_clamp,
        d.slope_scaled_depth_bias,
        d.depth_clip_enable != 0,
        d.conservative_raster,
    )
}

fn decode_rasterizer_desc2(d: &D3d12RasterizerDesc2) -> RasterizerState {
    build_d3d12_rasterizer_state(
        d.fill_mode,
        d.cull_mode,
        d.front_counter_clockwise != 0,
        d.depth_bias,
        d.depth_bias_clamp,
        d.slope_scaled_depth_bias,
        d.depth_clip_enable != 0,
        d.conservative_raster,
    )
}

pub(crate) fn decode_depth_stencil_desc(
    d: &D3d12DepthStencilDesc,
    depth_bounds_test_enable: bool,
) -> DepthStencilState {
    DepthStencilState {
        depth_test_enable: d.depth_enable != 0,
        depth_write_enable: d.depth_write_mask != 0,
        depth_compare_op: map_d3d12_compare_op(d.depth_func),
        depth_bounds_test_enable,
        stencil_test_enable: d.stencil_enable != 0,
        front: build_d3d12_stencil_face(
            d.front_face.stencil_fail_op,
            d.front_face.stencil_depth_fail_op,
            d.front_face.stencil_pass_op,
            d.front_face.stencil_func,
            d.stencil_read_mask,
            d.stencil_write_mask,
        ),
        back: build_d3d12_stencil_face(
            d.back_face.stencil_fail_op,
            d.back_face.stencil_depth_fail_op,
            d.back_face.stencil_pass_op,
            d.back_face.stencil_func,
            d.stencil_read_mask,
            d.stencil_write_mask,
        ),
    }
}

fn decode_depth_stencil_desc2(d: &D3d12DepthStencilDesc2) -> DepthStencilState {
    DepthStencilState {
        depth_test_enable: d.depth_enable != 0,
        depth_write_enable: d.depth_write_mask != 0,
        depth_compare_op: map_d3d12_compare_op(d.depth_func),
        depth_bounds_test_enable: d.depth_bounds_test_enable != 0,
        stencil_test_enable: d.stencil_enable != 0,
        front: build_d3d12_stencil_face(
            d.front_face.stencil_fail_op,
            d.front_face.stencil_depth_fail_op,
            d.front_face.stencil_pass_op,
            d.front_face.stencil_func,
            d.front_face.stencil_read_mask,
            d.front_face.stencil_write_mask,
        ),
        back: build_d3d12_stencil_face(
            d.back_face.stencil_fail_op,
            d.back_face.stencil_depth_fail_op,
            d.back_face.stencil_pass_op,
            d.back_face.stencil_func,
            d.back_face.stencil_read_mask,
            d.back_face.stencil_write_mask,
        ),
    }
}

/// Safely reads and decodes a guest `D3D12_INPUT_LAYOUT_DESC` (capped to [`MAX_INPUT_ELEMENTS`]).
///
/// # Safety
/// If `layout.num_elements > 0` and `layout.p_input_element_descs` is non-null, it must point to
/// at least `layout.num_elements` readable `D3d12InputElementDesc` values.
unsafe fn decode_input_layout(layout: D3d12InputLayoutDesc) -> vk_pipelines::VertexInputDesc {
    let count = (layout.num_elements as usize).min(MAX_INPUT_ELEMENTS);
    if count == 0 || layout.p_input_element_descs.is_null() {
        return vk_pipelines::VertexInputDesc::default();
    }
    // SAFETY: Caller guarantees readable element slice when non-null and non-empty.
    let Some(elems) = (unsafe { checked_slice(layout.p_input_element_descs, count) }) else {
        return vk_pipelines::VertexInputDesc::default();
    };
    let raw: Vec<RawD3d12InputElement> = elems
        .iter()
        .map(|e| RawD3d12InputElement {
            dxgi_format: e.format,
            input_slot: e.input_slot,
            aligned_byte_offset: e.aligned_byte_offset,
            input_slot_class: e.input_slot_class,
            instance_data_step_rate: e.instance_data_step_rate,
        })
        .collect();
    build_d3d12_vertex_input(&raw)
}

/// Decodes full fixed-function state from a Win64 `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
///
/// # Safety
/// `desc.input_layout.p_input_element_descs` must be readable when `num_elements > 0`.
pub(crate) unsafe fn decode_graphics_pso_desc(
    desc: &D3d12GraphicsPipelineStateDesc,
) -> GraphicsFixedState {
    // SAFETY: Caller guarantees readable `input_layout` element array when non-empty.
    let vertex_input = unsafe { decode_input_layout(desc.input_layout) };
    let has_explicit_formats = desc.num_render_targets > 0 || desc.dsv_format != 0;
    GraphicsFixedState {
        blend: decode_blend_desc(&desc.blend_state),
        sample_mask: if desc.sample_mask == 0 {
            u32::MAX
        } else {
            desc.sample_mask
        },
        rasterizer: decode_rasterizer_desc(&desc.rasterizer_state),
        depth_stencil: decode_depth_stencil_desc(&desc.depth_stencil_state, false),
        vertex_input,
        primitive_restart_enable: desc.ib_strip_cut_value != 0,
        topology: map_d3d12_topology_type(desc.primitive_topology_type),
        rendering: build_d3d12_rendering_formats(
            desc.num_render_targets,
            &desc.rtv_formats,
            desc.dsv_format,
        ),
        sample_count: map_d3d12_sample_count(desc.sample_desc.count),
        has_explicit_formats,
    }
}

/// Remaps Xbox console `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` values (`>= 23 && < 63`) to PC SDK
/// values (`raw + 1`), matching `runtime/shims/d3d12_xs_pso_stream.h::pc_stream_type`.
#[inline]
pub const fn pc_stream_type(raw: u32, console: bool) -> u32 {
    if console && raw >= 23 && raw < 63 {
        raw + 1
    } else {
        raw
    }
}

#[inline]
const fn align_up(value: usize, align: usize) -> Option<usize> {
    match value.checked_add(align - 1) {
        Some(v) => Some(v & !(align - 1)),
        None => None,
    }
}

/// `(payload_size, payload_align)` for each PC-canonical `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE`.
const fn subobject_layout(pc_type: u32) -> Option<(usize, usize)> {
    Some(match pc_type {
        0 => (8, 8),                                   // ROOT_SIGNATURE
        1..=6 | 24 | 25 => (16, 8),                    // VS, PS, DS, HS, GS, CS, AS, MS
        7 => (size_of::<D3d12StreamOutputDesc>(), 8),  // STREAM_OUTPUT
        8 => (size_of::<D3d12BlendDesc>(), 4),         // BLEND
        9 | 13 | 14 | 16 | 18 | 20 => (4, 4),          // SAMPLE_MASK, IB_STRIP_CUT, TOPO, DSV, NODE, FLAGS
        10 => (size_of::<D3d12RasterizerDesc>(), 4),   // RASTERIZER
        11 => (size_of::<D3d12DepthStencilDesc>(), 4), // DEPTH_STENCIL
        12 | 19 => (16, 8),                            // INPUT_LAYOUT, CACHED_PSO
        15 => (size_of::<D3d12RtFormatArray>(), 4),    // RENDER_TARGET_FORMATS
        17 => (size_of::<DxgiSampleDesc>(), 4),        // SAMPLE_DESC
        21 => (size_of::<D3d12DepthStencilDesc1>(), 4), // DEPTH_STENCIL1
        22 => (24, 8),                                 // VIEW_INSTANCING
        26 => (size_of::<D3d12DepthStencilDesc2>(), 4), // DEPTH_STENCIL2
        27 => (size_of::<D3d12RasterizerDesc1>(), 4),  // RASTERIZER1
        28 => (size_of::<D3d12RasterizerDesc2>(), 4),  // RASTERIZER2
        _ => return None,
    })
}

#[inline]
const fn subobject_family(pc_type: u32) -> u32 {
    match pc_type {
        21 | 26 => 11, // DEPTH_STENCIL{,1,2}
        27 | 28 => 10, // RASTERIZER{,1,2}
        other => other,
    }
}

/// Extracts shader bytecode and its guest code virtual address (`ptr as u64`) when non-empty.
///
/// # Safety
/// Non-null `bc.p_shader_bytecode` must point to at least `bc.byte_length` readable bytes.
unsafe fn extract_bytecode_with_va(bc: D3d12ShaderBytecode) -> Option<(Vec<u8>, u64)> {
    if bc.byte_length == 0 || bc.p_shader_bytecode.is_null() {
        return None;
    }
    let va = bc.p_shader_bytecode as usize as u64;
    // SAFETY: Caller guarantees readable shader bytecode when non-null and non-empty.
    let slice = unsafe { checked_slice(bc.p_shader_bytecode, bc.byte_length) }?;
    Some((slice.to_vec(), va))
}

/// Validated subobject slice produced by Phase 1 (`(pc_tag, payload_off, payload_end)`).
type StreamEntry = (u32, usize, usize);

/// Phase 1 pure structural walker: validates every subobject tag, duplicate family, alignment,
/// payload bounds, exact stream end, and stage consistency **without** dereferencing any guest
/// pointer embedded inside shader bytecode or input-layout subobjects.
///
/// Returns `(entries, has_as_without_ms)` where each entry is `(pc_tag, payload_off, payload_end)`.
fn walk_pso_stream(bytes: &[u8], console: bool) -> Option<(Vec<StreamEntry>, bool)> {
    if bytes.is_empty() || bytes.len() > MAX_STREAM_BYTES {
        return None;
    }
    let mut entries = Vec::with_capacity(12);
    let mut has_cs = false;
    let mut has_gfx = false;
    let mut has_vs_pipe = false;
    let mut has_as = false;
    let mut has_ms = false;
    let mut seen_mask = 0u64;
    let mut off = 0usize;

    while off < bytes.len() {
        if bytes.len() - off < 4 {
            return None;
        }
        let raw_tag = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let tag = pc_stream_type(raw_tag, console);
        let (payload_size, payload_align) = subobject_layout(tag)?;
        let family = subobject_family(tag);
        if family >= 64 || ((seen_mask >> family) & 1) != 0 {
            return None;
        }
        seen_mask |= 1u64 << family;

        let payload_off = align_up(off.checked_add(4)?, payload_align)?;
        let payload_end = payload_off.checked_add(payload_size)?;
        if payload_end > bytes.len() {
            return None;
        }
        let payload = &bytes[payload_off..payload_end];

        match tag {
            1..=6 | 24 | 25 => {
                let bc = read_pod::<D3d12ShaderBytecode>(payload)?;
                if bc.byte_length > 64 * 1024 * 1024 {
                    return None;
                }
                let present = bc.byte_length > 0 && !bc.p_shader_bytecode.is_null();
                if present {
                    match tag {
                        6 => has_cs = true,
                        24 => {
                            has_gfx = true;
                            has_as = true;
                        }
                        25 => {
                            has_gfx = true;
                            has_ms = true;
                        }
                        2 => has_gfx = true,
                        _ => {
                            has_gfx = true;
                            has_vs_pipe = true;
                        }
                    }
                }
            }
            15 => {
                let arr = read_pod::<D3d12RtFormatArray>(payload)?;
                if arr.num_render_targets > 8 {
                    return None;
                }
            }
            0 | 7..=14 | 16..=22 | 26..=28 => {}
            _ => return None,
        }

        entries.push((tag, payload_off, payload_end));
        if payload_end == bytes.len() {
            off = payload_end;
            break;
        }
        off = align_up(payload_end, 8)?;
    }

    if off != bytes.len() || (has_cs && has_gfx) || (has_vs_pipe && (has_as || has_ms)) {
        return None;
    }
    Some((entries, has_as && !has_ms))
}

/// Phase 2 materialization: decodes a structurally validated subobject list and dereferences
/// embedded shader bytecode / input-layout pointers only for the winning layout.
///
/// # Safety
/// Embedded shader bytecode and input-layout pointers in `entries` must be valid readable pointers
/// when non-null.
#[allow(clippy::type_complexity)]
unsafe fn materialize_pso_stream(
    bytes: &[u8],
    entries: &[StreamEntry],
    id: PipelineId,
) -> Option<(
    PipelineBindPoint,
    Option<GuestComputePsoRequest>,
    Option<GuestGraphicsPsoRequest>,
)> {
    let mut bind_point = PipelineBindPoint::Graphics;
    let mut cs_req = GuestComputePsoRequest::new(id);
    let mut gfx_req = GuestGraphicsPsoRequest::new(id);
    let mut fixed = GraphicsFixedState::default();
    let mut has_cs = false;
    let mut has_gfx = false;
    let mut vs_va: Option<u64> = None;
    let mut ms_va: Option<u64> = None;
    let mut ps_va: Option<u64> = None;

    for &(tag, payload_off, payload_end) in entries {
        let payload = &bytes[payload_off..payload_end];
        match tag {
            0 | 7 | 18 | 19 | 20 | 22 => {}
            1..=6 | 24 | 25 => {
                let bc = read_pod::<D3d12ShaderBytecode>(payload)?;
                // SAFETY: Stream passed Phase 1 structural validation; caller guarantees valid
                // bytecode pointers when non-null.
                let extracted = unsafe { extract_bytecode_with_va(bc) };
                match tag {
                    1 => {
                        if let Some((b, va)) = extracted {
                            has_gfx = true;
                            gfx_req.vs = Some(b);
                            vs_va = Some(va);
                        }
                    }
                    2 => {
                        if let Some((b, va)) = extracted {
                            has_gfx = true;
                            gfx_req.ps = Some(b);
                            ps_va = Some(va);
                        }
                    }
                    3 => {
                        if let Some((b, _)) = extracted {
                            has_gfx = true;
                            gfx_req.ds = Some(b);
                        }
                    }
                    4 => {
                        if let Some((b, _)) = extracted {
                            has_gfx = true;
                            gfx_req.hs = Some(b);
                        }
                    }
                    5 => {
                        if let Some((b, _)) = extracted {
                            has_gfx = true;
                            gfx_req.gs = Some(b);
                        }
                    }
                    6 => {
                        bind_point = PipelineBindPoint::Compute;
                        if let Some((b, va)) = extracted {
                            has_cs = true;
                            cs_req.cs = Some(b);
                            cs_req.code_base = va;
                        }
                    }
                    24 => {
                        if let Some((b, _)) = extracted {
                            has_gfx = true;
                            gfx_req.as_shader = Some(b);
                        }
                    }
                    25 => {
                        if let Some((b, va)) = extracted {
                            has_gfx = true;
                            gfx_req.ms_shader = Some(b);
                            ms_va = Some(va);
                        }
                    }
                    _ => {}
                }
            }
            8 => {
                let d = read_pod::<D3d12BlendDesc>(payload)?;
                fixed.blend = decode_blend_desc(&d);
            }
            9 => {
                let mask = read_pod::<u32>(payload)?;
                fixed.sample_mask = if mask == 0 { u32::MAX } else { mask };
            }
            10 => {
                let d = read_pod::<D3d12RasterizerDesc>(payload)?;
                fixed.rasterizer = decode_rasterizer_desc(&d);
            }
            27 => {
                let d = read_pod::<D3d12RasterizerDesc1>(payload)?;
                fixed.rasterizer = decode_rasterizer_desc1(&d);
            }
            28 => {
                let d = read_pod::<D3d12RasterizerDesc2>(payload)?;
                fixed.rasterizer = decode_rasterizer_desc2(&d);
            }
            11 => {
                let d = read_pod::<D3d12DepthStencilDesc>(payload)?;
                fixed.depth_stencil = decode_depth_stencil_desc(&d, false);
            }
            21 => {
                let d = read_pod::<D3d12DepthStencilDesc1>(payload)?;
                fixed.depth_stencil =
                    decode_depth_stencil_desc(&d.base, d.depth_bounds_test_enable != 0);
            }
            26 => {
                let d = read_pod::<D3d12DepthStencilDesc2>(payload)?;
                fixed.depth_stencil = decode_depth_stencil_desc2(&d);
            }
            12 => {
                let d = read_pod::<D3d12InputLayoutDesc>(payload)?;
                // SAFETY: Stream passed Phase 1 validation; caller guarantees valid pointer.
                fixed.vertex_input = unsafe { decode_input_layout(d) };
            }
            13 => {
                fixed.primitive_restart_enable = read_pod::<u32>(payload)? != 0;
            }
            14 => {
                fixed.topology = map_d3d12_topology_type(read_pod::<u32>(payload)?);
            }
            15 => {
                let arr = read_pod::<D3d12RtFormatArray>(payload)?;
                let prev_depth = fixed.rendering.depth_format;
                let prev_stencil = fixed.rendering.stencil_format;
                fixed.rendering = build_d3d12_rendering_formats(
                    arr.num_render_targets,
                    &arr.rt_formats,
                    0,
                );
                fixed.rendering.depth_format = prev_depth;
                fixed.rendering.stencil_format = prev_stencil;
                fixed.has_explicit_formats = true;
            }
            16 => {
                let dsv = read_pod::<u32>(payload)?;
                let (df, sf) = map_d3d12_dsv_format(dsv);
                fixed.rendering.depth_format = df;
                fixed.rendering.stencil_format = sf;
                if dsv != 0 {
                    fixed.has_explicit_formats = true;
                }
            }
            17 => {
                let sd = read_pod::<DxgiSampleDesc>(payload)?;
                fixed.sample_count = map_d3d12_sample_count(sd.count);
            }
            _ => return None,
        }
    }

    if has_cs && has_gfx {
        return None;
    }
    if has_gfx {
        gfx_req.code_base = vs_va.or(ms_va).or(ps_va).unwrap_or(0);
        gfx_req.fixed_state = Some(fixed);
    }
    let cs_out = has_cs.then_some(cs_req);
    let gfx_out = has_gfx.then_some(gfx_req);
    Some((bind_point, cs_out, gfx_out))
}

/// Parses a PC or Xbox console `D3D12_PIPELINE_STATE_STREAM_DESC` subobject stream.
///
/// Runs pure zero-dereference Phase 1 structural validation on PC numbering first; if that fails
/// or leaves an Amplification Shader (`AS`) without a Mesh Shader (`MS`, because Xbox console
/// streams place `MS` at tag 24), validates with console enum remapping (`pc_stream_type(raw,
/// true)`). Phase 2 pointer materialization runs strictly after the winning layout is validated.
///
/// # Safety
/// Embedded shader bytecode and input-layout pointers must be valid readable pointers when non-null.
#[allow(clippy::type_complexity)]
pub(crate) unsafe fn parse_pso_subobject_stream(
    bytes: &[u8],
    id: PipelineId,
) -> Option<(
    PipelineBindPoint,
    Option<GuestComputePsoRequest>,
    Option<GuestGraphicsPsoRequest>,
)> {
    let pc_walk = walk_pso_stream(bytes, false);
    let needs_console_retry = match &pc_walk {
        None => true,
        Some((_, has_as_without_ms)) => *has_as_without_ms,
    };
    let entries = if needs_console_retry {
        if let Some((console_entries, _)) = walk_pso_stream(bytes, true) {
            console_entries
        } else {
            pc_walk?.0
        }
    } else {
        pc_walk?.0
    };
    // SAFETY: `entries` came from the winning Phase 1 structural walk; caller guarantees valid
    // embedded pointers for the actual stream layout.
    unsafe { materialize_pso_stream(bytes, &entries, id) }
}

/// Decodes Xbox `CreateDerivedPipelineState` (slot 55) `0x14c`-byte override records
/// (tags `0` DepthStencil, `1` Rasterizer, `2` Blend, `3` SampleMask, `5` StencilMasks).
pub(crate) fn decode_derived_pso_records(
    records: &[u8],
    count: u32,
) -> Option<Vec<DerivedPsoOverride>> {
    if count == 0 || count > DERIVED_PSO_MAX_RECORDS {
        return None;
    }
    let total = (count as usize).checked_mul(DERIVED_PSO_RECORD_SIZE)?;
    if records.len() < total {
        return None;
    }
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..(count as usize) {
        let rec = &records[i * DERIVED_PSO_RECORD_SIZE..(i + 1) * DERIVED_PSO_RECORD_SIZE];
        let tag = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let payload = &rec[4..];
        let ov = match tag {
            0 => {
                let d = read_pod::<D3d12DepthStencilDesc>(payload)?;
                let full = decode_depth_stencil_desc(&d, false);
                DerivedPsoOverride::DepthStencil(DepthStencilOverride {
                    depth_test_enable: full.depth_test_enable,
                    depth_write_enable: full.depth_write_enable,
                    depth_compare_op: full.depth_compare_op,
                    stencil_test_enable: full.stencil_test_enable,
                    front: full.front,
                    back: full.back,
                })
            }
            1 => {
                let d = read_pod::<D3d12RasterizerDesc>(payload)?;
                DerivedPsoOverride::Rasterizer(decode_rasterizer_desc(&d))
            }
            2 => {
                let d = read_pod::<D3d12BlendDesc>(payload)?;
                DerivedPsoOverride::Blend(decode_blend_desc(&d))
            }
            3 => {
                let mask = read_pod::<u32>(payload)?;
                DerivedPsoOverride::SampleMask(mask)
            }
            5 => {
                // `d3d12_xs_pso_stream.cpp`: StencilReadMask at payload +0x10, StencilWriteMask at +0x11.
                let read_mask = *payload.get(0x10)?;
                let write_mask = *payload.get(0x11)?;
                DerivedPsoOverride::StencilMasks {
                    read_mask,
                    write_mask,
                }
            }
            _ => return None,
        };
        out.push(ov);
    }
    Some(out)
}

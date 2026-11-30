//! GPL per-subset dynamic-state builders and collision-free deterministic part digests.

use ash::vk;
use smallvec::SmallVec;
use vk_backend::DeviceCapabilities;
use vk_spv_ir::PsoSpecParams;

use crate::pso::GraphicsPsoDesc;

pub(crate) fn vertex_input_dynamic_states(
    caps: &DeviceCapabilities,
    use_vertex_input_dynamic: bool,
    has_vertex_bindings: bool,
) -> SmallVec<[vk::DynamicState; 4]> {
    let mut out = SmallVec::new();
    if caps.extended_dynamic_state {
        out.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
        if has_vertex_bindings && !(use_vertex_input_dynamic && caps.vertex_input_dynamic_state) {
            out.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
    }
    if caps.extended_dynamic_state2 {
        out.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
    }
    if use_vertex_input_dynamic && caps.vertex_input_dynamic_state {
        out.push(vk::DynamicState::VERTEX_INPUT_EXT);
    }
    out
}

pub(crate) fn pre_raster_dynamic_states(caps: &DeviceCapabilities) -> SmallVec<[vk::DynamicState; 12]> {
    let mut out = SmallVec::new();
    out.extend_from_slice(&[
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::DEPTH_BIAS,
    ]);
    if caps.extended_dynamic_state {
        out.extend_from_slice(&[vk::DynamicState::CULL_MODE, vk::DynamicState::FRONT_FACE]);
    }
    if caps.extended_dynamic_state2 {
        out.extend_from_slice(&[
            vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
        ]);
    }
    if caps.extended_dynamic_state3 {
        if caps.eds3_polygon_mode {
            out.push(vk::DynamicState::POLYGON_MODE_EXT);
        }
        if caps.eds3_depth_clamp_enable {
            out.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
        }
        if caps.eds3_depth_clip_enable {
            out.push(vk::DynamicState::DEPTH_CLIP_ENABLE_EXT);
        }
    }
    out
}

pub(crate) fn fragment_shader_dynamic_states(
    caps: &DeviceCapabilities,
) -> SmallVec<[vk::DynamicState; 12]> {
    let mut out = SmallVec::new();
    out.extend_from_slice(&[
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
    ]);
    if caps.depth_bounds {
        out.push(vk::DynamicState::DEPTH_BOUNDS);
    }
    if caps.extended_dynamic_state {
        out.extend_from_slice(&[
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
        ]);
        if caps.depth_bounds {
            out.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
        }
    }
    out
}

pub(crate) fn fragment_output_dynamic_states(
    caps: &DeviceCapabilities,
) -> SmallVec<[vk::DynamicState; 8]> {
    let mut out = SmallVec::new();
    out.push(vk::DynamicState::BLEND_CONSTANTS);
    if caps.extended_dynamic_state3 {
        if caps.eds3_color_write_mask {
            out.push(vk::DynamicState::COLOR_WRITE_MASK_EXT);
        }
        if caps.eds3_sample_mask {
            out.push(vk::DynamicState::SAMPLE_MASK_EXT);
        }
        if caps.eds3_color_blend_enable {
            out.push(vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
        }
        if caps.eds3_color_blend_equation {
            out.push(vk::DynamicState::COLOR_BLEND_EQUATION_EXT);
        }
    }
    out
}

fn hash_spec_params(h: &mut blake3::Hasher, params: Option<PsoSpecParams>) {
    if let Some(p) = params {
        h.update(&[1]);
        h.update(&p.depth_bias.to_bits().to_le_bytes());
        h.update(&p.depth_slope.to_bits().to_le_bytes());
        h.update(&p.depth_clamp.to_bits().to_le_bytes());
        h.update(&p.hdr_clamp_max.to_bits().to_le_bytes());
    } else {
        h.update(&[0]);
    }
}

pub(crate) fn vertex_input_part_digest(desc: &GraphicsPsoDesc, retain_lto: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"gpl-vi-v2\0");
    h.update(&[
        u8::from(retain_lto),
        desc.topology as u8,
        u8::from(desc.primitive_restart_enable),
        u8::from(desc.vertex_input.use_dynamic_vertex_input),
    ]);
    h.update(&(desc.vertex_input.bindings.len() as u32).to_le_bytes());
    for b in &desc.vertex_input.bindings {
        h.update(&b.binding.to_le_bytes());
        h.update(&b.stride.to_le_bytes());
        h.update(&b.input_rate.as_raw().to_le_bytes());
    }
    h.update(&(desc.vertex_input.attributes.len() as u32).to_le_bytes());
    for a in &desc.vertex_input.attributes {
        h.update(&a.location.to_le_bytes());
        h.update(&a.binding.to_le_bytes());
        h.update(&a.format.as_raw().to_le_bytes());
        h.update(&a.offset.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

pub(crate) fn pre_raster_part_digest(desc: &GraphicsPsoDesc, retain_lto: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"gpl-pr-v2\0");
    h.update(&[u8::from(retain_lto)]);
    for s in [
        &desc.vertex_shader,
        &desc.task_shader,
        &desc.mesh_shader,
        &desc.geometry_shader,
    ] {
        if let Some(st) = s {
            h.update(&[1]);
            h.update(&st.spirv_blake3);
            h.update(st.spec_digest.as_bytes());
            h.update(&(st.entry_point.len() as u32).to_le_bytes());
            h.update(st.entry_point.as_bytes());
            h.update(&st.required_subgroup_size.unwrap_or(0).to_le_bytes());
        } else {
            h.update(&[0]);
        }
    }
    hash_spec_params(&mut h, desc.spec_params);
    h.update(&desc.rendering.view_mask.to_le_bytes());
    h.update(&desc.rendering.depth_format.as_raw().to_le_bytes());
    h.update(&desc.rendering.stencil_format.as_raw().to_le_bytes());
    h.update(&(desc.rendering.color_formats.len() as u32).to_le_bytes());
    for f in &desc.rendering.color_formats {
        h.update(&f.as_raw().to_le_bytes());
    }
    h.update(&[
        u8::from(desc.rasterizer.depth_clamp_enable),
        u8::from(desc.rasterizer.rasterizer_discard_enable),
        u8::from(desc.rasterizer.depth_bias_enable),
    ]);
    h.update(&desc.rasterizer.polygon_mode.as_raw().to_le_bytes());
    h.update(&desc.rasterizer.cull_mode.as_raw().to_le_bytes());
    h.update(&desc.rasterizer.front_face.as_raw().to_le_bytes());
    h.update(&desc.rasterizer.depth_bias_constant_factor.to_bits().to_le_bytes());
    h.update(&desc.rasterizer.depth_bias_clamp.to_bits().to_le_bytes());
    h.update(&desc.rasterizer.depth_bias_slope_factor.to_bits().to_le_bytes());
    *h.finalize().as_bytes()
}

pub(crate) fn fragment_shader_part_digest(desc: &GraphicsPsoDesc, retain_lto: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"gpl-fs-v2\0");
    h.update(&[u8::from(retain_lto), u8::from(desc.rendering.read_only_dsv)]);
    if let Some(fs) = &desc.fragment_shader {
        h.update(&[1]);
        h.update(&fs.spirv_blake3);
        h.update(fs.spec_digest.as_bytes());
        h.update(&(fs.entry_point.len() as u32).to_le_bytes());
        h.update(fs.entry_point.as_bytes());
        h.update(&fs.required_subgroup_size.unwrap_or(0).to_le_bytes());
    } else {
        h.update(&[0]);
    }
    hash_spec_params(&mut h, desc.spec_params);
    h.update(&desc.sample_count.as_raw().to_le_bytes());
    h.update(&desc.rendering.view_mask.to_le_bytes());
    h.update(&desc.rendering.depth_format.as_raw().to_le_bytes());
    h.update(&desc.rendering.stencil_format.as_raw().to_le_bytes());
    h.update(&(desc.rendering.color_formats.len() as u32).to_le_bytes());
    for f in &desc.rendering.color_formats {
        h.update(&f.as_raw().to_le_bytes());
    }
    h.update(&[
        u8::from(desc.depth_stencil.depth_test_enable),
        u8::from(desc.depth_stencil.depth_write_enable),
        u8::from(desc.depth_stencil.depth_bounds_test_enable),
        u8::from(desc.depth_stencil.stencil_test_enable),
    ]);
    h.update(&desc.depth_stencil.depth_compare_op.as_raw().to_le_bytes());
    for face in [desc.depth_stencil.front, desc.depth_stencil.back] {
        h.update(&face.fail_op.as_raw().to_le_bytes());
        h.update(&face.pass_op.as_raw().to_le_bytes());
        h.update(&face.depth_fail_op.as_raw().to_le_bytes());
        h.update(&face.compare_op.as_raw().to_le_bytes());
        h.update(&face.compare_mask.to_le_bytes());
        h.update(&face.write_mask.to_le_bytes());
        h.update(&face.reference.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

pub(crate) fn fragment_output_part_digest(desc: &GraphicsPsoDesc, retain_lto: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"gpl-fo-v2\0");
    h.update(&[u8::from(retain_lto)]);
    h.update(&desc.sample_count.as_raw().to_le_bytes());
    h.update(&desc.rendering.view_mask.to_le_bytes());
    h.update(&desc.rendering.depth_format.as_raw().to_le_bytes());
    h.update(&desc.rendering.stencil_format.as_raw().to_le_bytes());
    h.update(&(desc.rendering.color_formats.len() as u32).to_le_bytes());
    for f in &desc.rendering.color_formats {
        h.update(&f.as_raw().to_le_bytes());
    }
    let normalized = desc.normalized_vk_blend_attachments();
    h.update(&(normalized.len() as u32).to_le_bytes());
    for att in &normalized {
        h.update(&att.blend_enable.to_le_bytes());
        h.update(&att.src_color_blend_factor.as_raw().to_le_bytes());
        h.update(&att.dst_color_blend_factor.as_raw().to_le_bytes());
        h.update(&att.color_blend_op.as_raw().to_le_bytes());
        h.update(&att.src_alpha_blend_factor.as_raw().to_le_bytes());
        h.update(&att.dst_alpha_blend_factor.as_raw().to_le_bytes());
        h.update(&att.alpha_blend_op.as_raw().to_le_bytes());
        h.update(&att.color_write_mask.as_raw().to_le_bytes());
    }
    *h.finalize().as_bytes()
}

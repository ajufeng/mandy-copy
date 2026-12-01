//! Monolithic Compute & Graphics Vulkan pipeline creation with `VkPipelineCreationFeedback`
//! and crash-safe per-pipeline disk caching.

use std::ffi::CString;
use std::sync::Arc;

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{DeviceCapabilities, UnifiedPipelineLayout, VulkanDevice};

use crate::cache::{
    OwnedPipelineCache, PipelineCacheKey, PipelineCacheStore, PipelineCacheTelemetry,
    PipelineCreationFeedbackInfo,
};
use crate::compile_gate::PipelineKind;
use crate::error::PipelineError;
use crate::pso::{
    CompiledPipeline, ComputePsoDesc, GraphicsPsoDesc, OwnedShaderModule, PipelineBuildMode,
    ShaderStageInput, SpecDataStorage, dynamic_states_for_caps, validated_required_subgroup_size,
};

fn is_depth_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::D16_UNORM
            | vk::Format::X8_D24_UNORM_PACK32
            | vk::Format::D32_SFLOAT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

fn is_stencil_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::S8_UINT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

/// Validates stage combinations, `VkPipelineRenderingCreateInfo` format aspects (VUID-06589),
/// sample count, and static device feature requirements before calling `vkCreateGraphicsPipelines`.
pub fn validate_graphics_pso_desc(
    caps: &DeviceCapabilities,
    desc: &GraphicsPsoDesc,
) -> Result<(), PipelineError> {
    let has_vs = desc.vertex_shader.is_some();
    let has_ms = desc.mesh_shader.is_some();
    let has_ts = desc.task_shader.is_some();
    let has_gs = desc.geometry_shader.is_some();

    if has_vs && has_ms {
        return Err(PipelineError::InvalidDescriptor(
            "graphics PSO cannot specify both vertex and mesh shaders".into(),
        ));
    }
    if !has_vs && !has_ms {
        return Err(PipelineError::InvalidDescriptor(
            "graphics PSO requires either a vertex shader or a mesh shader".into(),
        ));
    }
    if has_ts && !has_ms {
        return Err(PipelineError::InvalidDescriptor(
            "task shader requires a mesh shader stage".into(),
        ));
    }
    if has_ms && has_gs {
        return Err(PipelineError::InvalidDescriptor(
            "mesh shader pipeline cannot include a geometry shader stage".into(),
        ));
    }
    if has_ms && !caps.mesh_shader {
        return Err(PipelineError::UnsupportedCapability(
            "mesh shader stage requested but device lacks VK_EXT_mesh_shader::meshShader".into(),
        ));
    }
    if has_ts && !caps.task_shader {
        return Err(PipelineError::UnsupportedCapability(
            "task shader stage requested but device lacks VK_EXT_mesh_shader::taskShader".into(),
        ));
    }
    if has_gs && !caps.geometry_shader {
        return Err(PipelineError::UnsupportedCapability(
            "geometry shader stage requested but device lacks geometryShader".into(),
        ));
    }

    let df = desc.rendering.depth_format;
    let sf = desc.rendering.stencil_format;
    if df != vk::Format::UNDEFINED && !is_depth_format(df) {
        return Err(PipelineError::InvalidDescriptor(format!(
            "rendering depth_format {df:?} lacks a depth aspect"
        )));
    }
    if sf != vk::Format::UNDEFINED && !is_stencil_format(sf) {
        return Err(PipelineError::InvalidDescriptor(format!(
            "rendering stencil_format {sf:?} lacks a stencil aspect"
        )));
    }
    if df != vk::Format::UNDEFINED && sf != vk::Format::UNDEFINED && df != sf {
        return Err(PipelineError::InvalidDescriptor(format!(
            "VUID-06589: depth_format {df:?} != stencil_format {sf:?}"
        )));
    }
    for &cf in &desc.rendering.color_formats {
        if cf != vk::Format::UNDEFINED && (is_depth_format(cf) || is_stencil_format(cf)) {
            return Err(PipelineError::InvalidDescriptor(format!(
                "rendering color_format {cf:?} is a depth/stencil format"
            )));
        }
    }
    if desc.sample_count.as_raw().count_ones() != 1 {
        return Err(PipelineError::InvalidDescriptor(format!(
            "sample_count {:?} must be a single VkSampleCountFlagBits bit",
            desc.sample_count
        )));
    }

    if desc.rasterizer.polygon_mode != vk::PolygonMode::FILL && !caps.fill_mode_non_solid {
        return Err(PipelineError::UnsupportedCapability(
            "non-FILL polygon_mode requires fillModeNonSolid".into(),
        ));
    }

    if !caps.independent_blend {
        let atts = desc.normalized_vk_blend_attachments();
        if let Some((first, rest)) = atts.split_first() {
            for att in rest {
                if att.blend_enable != first.blend_enable
                    || att.src_color_blend_factor != first.src_color_blend_factor
                    || att.dst_color_blend_factor != first.dst_color_blend_factor
                    || att.color_blend_op != first.color_blend_op
                    || att.src_alpha_blend_factor != first.src_alpha_blend_factor
                    || att.dst_alpha_blend_factor != first.dst_alpha_blend_factor
                    || att.alpha_blend_op != first.alpha_blend_op
                    || att.color_write_mask != first.color_write_mask
                {
                    return Err(PipelineError::UnsupportedCapability(
                        "per-MRT distinct blend state requires independentBlend".into(),
                    ));
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn validated_binding_divisors(
    caps: &DeviceCapabilities,
    desc: &GraphicsPsoDesc,
) -> SmallVec<[vk::VertexInputBindingDivisorDescriptionKHR; 8]> {
    let mut out = SmallVec::new();
    if !caps.vertex_attribute_divisor || desc.vertex_input.binding_divisors.is_empty() {
        return out;
    }
    for &d in &desc.vertex_input.binding_divisors {
        // VUID-VkPipelineVertexInputDivisorStateCreateInfoKHR-pVertexBindingDivisors-01872:
        // binding MUST exist in `bindings` with `input_rate == INSTANCE`.
        let is_instance_binding = desc
            .vertex_input
            .bindings
            .iter()
            .any(|b| b.binding == d.binding && b.input_rate == vk::VertexInputRate::INSTANCE);
        if !is_instance_binding {
            continue;
        }
        if d.divisor == 0 && !caps.vertex_attribute_zero_divisor {
            continue;
        }
        let clamped = if d.divisor == 0 {
            0
        } else {
            d.divisor.min(caps.max_vertex_attrib_divisor.max(1))
        };
        if out.iter().all(|existing: &vk::VertexInputBindingDivisorDescriptionKHR| {
            existing.binding != d.binding
        }) {
            out.push(vk::VertexInputBindingDivisorDescriptionKHR {
                binding: d.binding,
                divisor: clamped,
            });
        }
    }
    out
}

pub(crate) fn build_rasterization_ci(
    caps: &DeviceCapabilities,
    desc: &GraphicsPsoDesc,
) -> vk::PipelineRasterizationStateCreateInfo<'static> {
    vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(caps.depth_clamp && desc.rasterizer.depth_clamp_enable)
        .rasterizer_discard_enable(desc.rasterizer.rasterizer_discard_enable)
        .polygon_mode(if caps.fill_mode_non_solid {
            desc.rasterizer.polygon_mode
        } else {
            vk::PolygonMode::FILL
        })
        .cull_mode(desc.rasterizer.cull_mode)
        .front_face(desc.rasterizer.front_face)
        .depth_bias_enable(desc.rasterizer.depth_bias_enable)
        .depth_bias_constant_factor(desc.rasterizer.depth_bias_constant_factor)
        .depth_bias_clamp(if caps.depth_bias_clamp {
            desc.rasterizer.depth_bias_clamp
        } else {
            0.0
        })
        .depth_bias_slope_factor(desc.rasterizer.depth_bias_slope_factor)
        .line_width(1.0)
}

pub(crate) fn conservative_raster_ci(
    caps: &DeviceCapabilities,
    desc: &GraphicsPsoDesc,
) -> Option<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'static>> {
    (caps.conservative_rasterization && desc.rasterizer.conservative_raster_enable).then(|| {
        vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
            .extra_primitive_overestimation_size(0.0)
    })
}

pub(crate) fn destroy_partial_pipelines(device: &VulkanDevice, partial: &[vk::Pipeline]) {
    for &p in partial {
        if p != vk::Pipeline::null() {
            // SAFETY: Non-null handles returned in a partial error Vec belong to `device`.
            unsafe { device.raw().destroy_pipeline(p, None) };
        }
    }
}

/// Opens a per-pipeline [`OwnedPipelineCache`] seeded from `cache_store` (if configured),
/// returning `(cache, loaded_bytes)` where `loaded_bytes` is `Some(non_empty_bytes)` when
/// seeded from disk.
pub(crate) fn open_vk_cache_with_bytes(
    device: Arc<VulkanDevice>,
    key: PipelineCacheKey,
    cache_store: Option<&PipelineCacheStore>,
) -> Result<(OwnedPipelineCache, Option<Vec<u8>>), PipelineError> {
    match cache_store {
        Some(store) => {
            let bytes = store.load_pipeline_bytes(key)?;
            let cache = OwnedPipelineCache::new(device, bytes.as_deref())?;
            let loaded = bytes.filter(|b| !b.is_empty());
            Ok((cache, loaded))
        }
        None => Ok((OwnedPipelineCache::new(device, None)?, None)),
    }
}

/// Returns `true` when the per-pipeline `.vkcache` file must be persisted atomically after
/// pipeline creation.
///
/// Genuine cache hits (`fb_info.cache_hit == true`) backed by an existing non-empty `.vkcache`
/// file skip `vkGetPipelineCacheData` and redundant atomic temp-write + `fsync` rewrites.
/// Cache misses, corrupt/empty on-disk files (which report `cache_hit == false`), or missing
/// files always persist atomically.
pub(crate) fn should_persist_vk_cache(
    store: &PipelineCacheStore,
    key: PipelineCacheKey,
    loaded_from_disk: bool,
    fb_info: PipelineCreationFeedbackInfo,
) -> bool {
    if !fb_info.valid || !fb_info.cache_hit || !loaded_from_disk {
        return true;
    }
    !std::fs::metadata(store.pipeline_cache_path(key)).is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// Compiles a compute `VkPipeline` using `UnifiedPipelineLayout`, per-pipeline disk cache
/// (if provided), and `VkPipelineCreationFeedbackCreateInfo`.
pub fn build_compute_pipeline(
    device: Arc<VulkanDevice>,
    layout: &UnifiedPipelineLayout,
    desc: &ComputePsoDesc,
    cache_store: Option<&PipelineCacheStore>,
    telemetry: &PipelineCacheTelemetry,
) -> Result<CompiledPipeline, PipelineError> {
    let key = PipelineCacheKey::compute_for_layout(
        device.cache_identity_hash(),
        layout.tier(),
        PipelineKind::Compute,
        &[desc.shader.spec_digest],
        desc.state_digest(),
    );
    let (owned_cache, loaded_bytes) =
        open_vk_cache_with_bytes(Arc::clone(&device), key, cache_store)?;

    let module = OwnedShaderModule::new(Arc::clone(&device), &desc.shader.spirv)?;
    let entry_c = CString::new(desc.shader.entry_point.as_str()).map_err(|_| {
        PipelineError::InvalidDescriptor("compute entry point contains interior NUL".into())
    })?;
    let spec_storage = desc.spec_params.map(SpecDataStorage::from_params);
    let spec_info = spec_storage.as_ref().map(SpecDataStorage::info);

    let mut req_sg = validated_required_subgroup_size(
        device.caps(),
        vk::ShaderStageFlags::COMPUTE,
        desc.shader.required_subgroup_size,
    )
    .map(|sz| {
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sz)
    });

    let mut stage_ci = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module.raw())
        .name(&entry_c);
    if let Some(ref si) = spec_info {
        stage_ci = stage_ci.specialization_info(si);
    }
    if let Some(ref mut sg) = req_sg {
        stage_ci = stage_ci.push_next(sg);
    }

    let mut pipeline_fb = vk::PipelineCreationFeedback::default();
    let mut stage_fbs = [vk::PipelineCreationFeedback::default(); 1];
    let mut fb_ci = vk::PipelineCreationFeedbackCreateInfo::default()
        .pipeline_creation_feedback(&mut pipeline_fb)
        .pipeline_stage_creation_feedbacks(&mut stage_fbs);

    let ci = vk::ComputePipelineCreateInfo::default()
        .stage(stage_ci)
        .layout(layout.pipeline_layout())
        .push_next(&mut fb_ci);

    // SAFETY: `device`, `owned_cache`, `module`, and `layout` are all valid and live across the call.
    let pipelines = unsafe {
        device
            .raw()
            .create_compute_pipelines(owned_cache.raw(), &[ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateComputePipelines", res)
            })?
    };

    let fb_info = PipelineCreationFeedbackInfo::from_vk(pipeline_fb);
    telemetry.record_feedback(fb_info);

    if let Some(store) = cache_store
        && should_persist_vk_cache(store, key, loaded_bytes.is_some(), fb_info)
    {
        let _ = store.persist_vk_cache_if_changed(key, &owned_cache, loaded_bytes.as_deref());
    }

    // SAFETY: `pipelines[0]` was just created from `device` and ownership transfers to `CompiledPipeline`.
    Ok(unsafe {
        CompiledPipeline::from_raw(
            device,
            pipelines[0],
            PipelineKind::Compute,
            key,
            fb_info,
            PipelineBuildMode::Monolithic,
            desc.side_effects,
            false,
        )
    })
}

/// Compiles a monolithic graphics (or mesh) `VkPipeline` using `UnifiedPipelineLayout`,
/// dynamic rendering (`VkPipelineRenderingCreateInfo`), capability-gated dynamic states,
/// per-pipeline disk cache, and `VkPipelineCreationFeedbackCreateInfo`.
pub fn build_monolithic_graphics_pipeline(
    device: Arc<VulkanDevice>,
    layout: &UnifiedPipelineLayout,
    desc: &GraphicsPsoDesc,
    cache_store: Option<&PipelineCacheStore>,
    telemetry: &PipelineCacheTelemetry,
) -> Result<CompiledPipeline, PipelineError> {
    let caps = device.caps();
    validate_graphics_pso_desc(caps, desc)?;
    let is_mesh = desc.mesh_shader.is_some();

    let spec_digests = desc.spec_digests();
    let key = PipelineCacheKey::compute_for_layout(
        device.cache_identity_hash(),
        layout.tier(),
        PipelineKind::GraphicsOrMesh,
        &spec_digests,
        desc.state_digest(),
    );
    let (owned_cache, loaded_bytes) =
        open_vk_cache_with_bytes(Arc::clone(&device), key, cache_store)?;

    let stage_specs: SmallVec<[(vk::ShaderStageFlags, &ShaderStageInput); 5]> = [
        (vk::ShaderStageFlags::VERTEX, &desc.vertex_shader),
        (vk::ShaderStageFlags::TASK_EXT, &desc.task_shader),
        (vk::ShaderStageFlags::MESH_EXT, &desc.mesh_shader),
        (vk::ShaderStageFlags::GEOMETRY, &desc.geometry_shader),
        (vk::ShaderStageFlags::FRAGMENT, &desc.fragment_shader),
    ]
    .into_iter()
    .filter_map(|(flag, opt)| opt.as_ref().map(|s| (flag, s)))
    .collect();

    let mut owned_modules: SmallVec<[OwnedShaderModule; 5]> = SmallVec::new();
    let mut entry_names: SmallVec<[CString; 5]> = SmallVec::new();
    let mut sg_infos: SmallVec<
        [Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>; 5],
    > = SmallVec::new();
    for &(flag, s) in &stage_specs {
        owned_modules.push(OwnedShaderModule::new(Arc::clone(&device), &s.spirv)?);
        let cname = CString::new(s.entry_point.as_str()).map_err(|_| {
            PipelineError::InvalidDescriptor("shader entry point contains interior NUL".into())
        })?;
        entry_names.push(cname);
        sg_infos.push(
            validated_required_subgroup_size(caps, flag, s.required_subgroup_size).map(|sz| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(sz)
            }),
        );
    }

    let spec_storage = desc.spec_params.map(SpecDataStorage::from_params);
    let spec_info = spec_storage.as_ref().map(SpecDataStorage::info);

    let mut stage_cis: SmallVec<[vk::PipelineShaderStageCreateInfo<'_>; 5]> = SmallVec::new();
    for ((idx, &(flag, _)), sg_slot) in stage_specs.iter().enumerate().zip(sg_infos.iter_mut()) {
        let mut st = vk::PipelineShaderStageCreateInfo::default()
            .stage(flag)
            .module(owned_modules[idx].raw())
            .name(&entry_names[idx]);
        if let Some(ref si) = spec_info {
            st = st.specialization_info(si);
        }
        if let Some(sg) = sg_slot.as_mut() {
            st = st.push_next(sg);
        }
        stage_cis.push(st);
    }

    let valid_divisors = validated_binding_divisors(caps, desc);
    let mut divisor_ci = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&valid_divisors);
    let mut vertex_input_ci = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&desc.vertex_input.bindings)
        .vertex_attribute_descriptions(&desc.vertex_input.attributes);
    if !valid_divisors.is_empty() {
        vertex_input_ci = vertex_input_ci.push_next(&mut divisor_ci);
    }
    let input_assembly_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(desc.topology.to_vk())
        .primitive_restart_enable(desc.primitive_restart_enable);
    // VUID-03379 / VUID-03380: when `VIEWPORT_WITH_COUNT` / `SCISSOR_WITH_COUNT` are dynamic,
    // `viewportCount` and `scissorCount` MUST be 0.
    let viewport_ci = if caps.extended_dynamic_state {
        vk::PipelineViewportStateCreateInfo::default()
    } else {
        vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1)
    };
    let mut conservative_ci = conservative_raster_ci(caps, desc);
    let mut raster_ci = build_rasterization_ci(caps, desc);
    if let Some(ref mut cons) = conservative_ci {
        raster_ci = raster_ci.push_next(cons);
    }
    let sample_mask_arr = [desc.sample_mask];
    let mut msaa_ci = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(desc.sample_count)
        .alpha_to_coverage_enable(desc.alpha_to_coverage_enable);
    if desc.sample_mask != u32::MAX {
        msaa_ci = msaa_ci.sample_mask(&sample_mask_arr);
    }

    let read_only = desc.rendering.read_only_dsv;
    let ds_ci = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.depth_stencil.depth_test_enable)
        .depth_write_enable(!read_only && desc.depth_stencil.depth_write_enable)
        .depth_compare_op(desc.depth_stencil.depth_compare_op)
        .depth_bounds_test_enable(caps.depth_bounds && desc.depth_stencil.depth_bounds_test_enable)
        .stencil_test_enable(desc.depth_stencil.stencil_test_enable)
        .front(desc.depth_stencil.front.to_vk(read_only))
        .back(desc.depth_stencil.back.to_vk(read_only));

    let vk_blend_attachments = desc.normalized_vk_blend_attachments();
    let blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(caps.logic_op && desc.logic_op_enable)
        .logic_op(desc.logic_op)
        .attachments(&vk_blend_attachments);

    let mut dyn_states =
        dynamic_states_for_caps(caps, desc.vertex_input.use_dynamic_vertex_input, is_mesh);
    if desc.vertex_input.bindings.is_empty() {
        // VUID-vkCmdDraw-pStrides-04913: only mark VERTEX_INPUT_BINDING_STRIDE dynamic when the
        // pipeline actually declares vertex input bindings (fullscreen / inline-VB shaders never
        // call `IASetVertexBuffers` / `vkCmdBindVertexBuffers2`).
        dyn_states.retain(|s| *s != vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    }
    let uses_dynamic_vertex_stride =
        dyn_states.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .view_mask(desc.rendering.view_mask)
        .color_attachment_formats(&desc.rendering.color_formats)
        .depth_attachment_format(desc.rendering.depth_format)
        .stencil_attachment_format(desc.rendering.stencil_format);

    let mut pipeline_fb = vk::PipelineCreationFeedback::default();
    let mut stage_fbs: SmallVec<[vk::PipelineCreationFeedback; 5]> =
        SmallVec::from_elem(vk::PipelineCreationFeedback::default(), stage_cis.len());
    let mut fb_ci = vk::PipelineCreationFeedbackCreateInfo::default()
        .pipeline_creation_feedback(&mut pipeline_fb)
        .pipeline_stage_creation_feedbacks(&mut stage_fbs);

    let mut gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stage_cis)
        .viewport_state(&viewport_ci)
        .rasterization_state(&raster_ci)
        .multisample_state(&msaa_ci)
        .depth_stencil_state(&ds_ci)
        .color_blend_state(&blend_ci)
        .dynamic_state(&dyn_ci)
        .layout(layout.pipeline_layout())
        .push_next(&mut rendering_ci)
        .push_next(&mut fb_ci);
    if !is_mesh {
        gp_ci = gp_ci
            .vertex_input_state(&vertex_input_ci)
            .input_assembly_state(&input_assembly_ci);
    }

    // SAFETY: All referenced slices, modules, layout, and cache outlive `create_graphics_pipelines`.
    let pipelines = unsafe {
        device
            .raw()
            .create_graphics_pipelines(owned_cache.raw(), &[gp_ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateGraphicsPipelines", res)
            })?
    };

    let fb_info = PipelineCreationFeedbackInfo::from_vk(pipeline_fb);
    telemetry.record_feedback(fb_info);

    if let Some(store) = cache_store
        && should_persist_vk_cache(store, key, loaded_bytes.is_some(), fb_info)
    {
        let _ = store.persist_vk_cache_if_changed(key, &owned_cache, loaded_bytes.as_deref());
    }

    let vertex_binding_mask = if is_mesh {
        0
    } else {
        desc.vertex_input
            .bindings
            .iter()
            .fold(0u32, |m, b| if b.binding < 32 { m | (1u32 << b.binding) } else { m })
    };

    // SAFETY: `pipelines[0]` was created from `device` and ownership transfers to `CompiledPipeline`.
    Ok(unsafe {
        CompiledPipeline::from_raw(
            device,
            pipelines[0],
            PipelineKind::GraphicsOrMesh,
            key,
            fb_info,
            PipelineBuildMode::Monolithic,
            desc.side_effects,
            desc.sample_mask_twin,
        )
    }
    .with_graphics_dynamic_flags(uses_dynamic_vertex_stride, desc.primitive_restart_enable)
    .with_vertex_binding_mask(vertex_binding_mask))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use vk_spv_ir::SpecKeyDigest;

    #[test]
    fn should_persist_vk_cache_skips_hit_with_valid_file_and_persists_miss_or_missing() {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "vk_pipelines_persist_skip_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let telemetry = Arc::new(PipelineCacheTelemetry::new());
        let store = PipelineCacheStore::open(&root, [0x42; 32], telemetry).expect("open store");
        let key = PipelineCacheKey::compute(
            [0x42; 32],
            PipelineKind::Compute,
            &[SpecKeyDigest::from_bytes([0x11; 32])],
            [0x22; 32],
        );

        let fb_miss = PipelineCreationFeedbackInfo {
            valid: true,
            cache_hit: false,
            base_pipeline_acceleration: false,
            duration_ns: 1_000,
        };
        let fb_hit = PipelineCreationFeedbackInfo {
            valid: true,
            cache_hit: true,
            base_pipeline_acceleration: false,
            duration_ns: 50,
        };

        // 1. Cold miss (no file) -> MUST persist.
        assert!(should_persist_vk_cache(&store, key, false, fb_miss));
        // 2. Spurious driver hit when file was never loaded -> MUST persist.
        assert!(should_persist_vk_cache(&store, key, false, fb_hit));

        // 3. Valid on-disk `.vkcache` + genuine hit -> MUST skip rewrite/fsync.
        store
            .save_pipeline_bytes(key, b"VALID_DRIVER_CACHE_BYTES")
            .expect("save cache");
        assert!(!should_persist_vk_cache(&store, key, true, fb_hit));

        // 3b. Invalid feedback (`valid: false`) must NEVER skip persistence even if `cache_hit` is set.
        let fb_invalid = PipelineCreationFeedbackInfo {
            valid: false,
            cache_hit: true,
            base_pipeline_acceleration: false,
            duration_ns: 0,
        };
        assert!(should_persist_vk_cache(&store, key, true, fb_invalid));

        // 4. Corrupt file rejected by driver (`cache_hit == false`) -> MUST overwrite atomically.
        assert!(should_persist_vk_cache(&store, key, true, fb_miss));

        // 5. File truncated or removed after load -> MUST re-persist even on hit.
        let path = store.pipeline_cache_path(key);
        fs::write(&path, b"").expect("truncate");
        assert!(should_persist_vk_cache(&store, key, true, fb_hit));
        fs::remove_file(&path).expect("remove");
        assert!(should_persist_vk_cache(&store, key, true, fb_hit));

        let _ = fs::remove_dir_all(&root);
    }
}

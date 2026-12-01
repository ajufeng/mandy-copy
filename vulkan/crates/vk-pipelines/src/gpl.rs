//! `VK_EXT_graphics_pipeline_library` (GPL) 4-part library builder, single-flight deduplicated
//! library cache, fast-link (`!LINK_TIME_OPTIMIZATION_BIT_EXT`), and optional LTO link builder.
//!
//! Zero vendor names or PCI IDs appear here: GPL fast-linking is enabled strictly from
//! `device.caps().graphics_pipeline_library && device.caps().graphics_pipeline_library_fast_linking`.

use std::ffi::CString;
use std::sync::Arc;

use ash::vk;
use parking_lot::{Condvar, Mutex, RwLock};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_backend::{UnifiedPipelineLayout, VulkanDevice};

use crate::cache::{
    PipelineCacheKey, PipelineCacheStore, PipelineCacheTelemetry, PipelineCreationFeedbackInfo,
};
use crate::compile_gate::PipelineKind;
use crate::error::PipelineError;
use crate::gpl_digest::{
    fragment_output_dynamic_states, fragment_output_part_digest, fragment_shader_dynamic_states,
    fragment_shader_part_digest, pre_raster_dynamic_states, pre_raster_part_digest,
    vertex_input_dynamic_states, vertex_input_part_digest,
};
use crate::pso::{
    CompiledPipeline, GraphicsPsoDesc, OwnedShaderModule, PipelineBuildMode, ShaderStageInput,
    SpecDataStorage, validated_required_subgroup_size,
};
use crate::pso_build::{
    build_rasterization_ci, conservative_raster_ci, destroy_partial_pipelines,
    open_vk_cache_with_bytes, should_persist_vk_cache, validate_graphics_pso_desc,
    validated_binding_divisors,
};

/// One of the four `VK_EXT_graphics_pipeline_library` interface subsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GplPartKind {
    VertexInput,
    PreRasterization,
    FragmentShader,
    FragmentOutput,
}

impl GplPartKind {
    #[inline]
    pub const fn to_vk_flags(self) -> vk::GraphicsPipelineLibraryFlagsEXT {
        match self {
            Self::VertexInput => vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE,
            Self::PreRasterization => {
                vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS
            }
            Self::FragmentShader => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER,
            Self::FragmentOutput => vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE,
        }
    }
}

/// RAII wrapper around a partial GPL `VkPipeline` (`VK_PIPELINE_CREATE_LIBRARY_BIT_KHR`).
pub struct OwnedPipelineLibrary {
    device: Arc<VulkanDevice>,
    handle: vk::Pipeline,
    part: GplPartKind,
    part_digest: [u8; 32],
    retains_lto_info: bool,
}

impl OwnedPipelineLibrary {
    #[inline]
    pub fn raw(&self) -> vk::Pipeline {
        self.handle
    }

    #[inline]
    pub const fn part(&self) -> GplPartKind {
        self.part
    }

    #[inline]
    pub const fn part_digest(&self) -> [u8; 32] {
        self.part_digest
    }

    #[inline]
    pub const fn retains_lto_info(&self) -> bool {
        self.retains_lto_info
    }
}

impl Drop for OwnedPipelineLibrary {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created from `self.device` and is destroyed before `device`.
        unsafe {
            self.device.raw().destroy_pipeline(self.handle, None);
        }
    }
}

struct InflightPart {
    outcome: Mutex<Option<Result<Arc<OwnedPipelineLibrary>, PipelineError>>>,
    done: Condvar,
}

impl InflightPart {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(None),
            done: Condvar::new(),
        })
    }

    fn complete(&self, res: Result<Arc<OwnedPipelineLibrary>, PipelineError>) {
        let mut g = self.outcome.lock();
        if g.is_none() {
            *g = Some(res);
            self.done.notify_all();
        }
    }

    fn wait(&self) -> Result<Arc<OwnedPipelineLibrary>, PipelineError> {
        let mut g = self.outcome.lock();
        while g.is_none() {
            self.done.wait(&mut g);
        }
        g.clone().expect("in-flight GPL part populated")
    }
}

enum PartEntry {
    Ready(Arc<OwnedPipelineLibrary>),
    Building(Arc<InflightPart>),
}

type PartMap = RwLock<FxHashMap<[u8; 32], PartEntry>>;

/// In-memory single-flight deduplicated cache of the 4 reusable GPL partial libraries.
#[derive(Default)]
pub struct GplLibraryCache {
    vertex_input: PartMap,
    pre_raster: PartMap,
    fragment_shader: PartMap,
    fragment_output: PartMap,
}

/// Counts of cached reusable GPL library parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GplCacheStats {
    pub vertex_input_parts: usize,
    pub pre_raster_parts: usize,
    pub fragment_shader_parts: usize,
    pub fragment_output_parts: usize,
}

fn count_ready(map: &PartMap) -> usize {
    map.read()
        .values()
        .filter(|e| matches!(e, PartEntry::Ready(_)))
        .count()
}

impl GplLibraryCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stats(&self) -> GplCacheStats {
        GplCacheStats {
            vertex_input_parts: count_ready(&self.vertex_input),
            pre_raster_parts: count_ready(&self.pre_raster),
            fragment_shader_parts: count_ready(&self.fragment_shader),
            fragment_output_parts: count_ready(&self.fragment_output),
        }
    }

    /// Clears all cached partial libraries (destroying their `VkPipeline` handles via `Drop`).
    pub fn clear(&self) {
        self.vertex_input.write().clear();
        self.pre_raster.write().clear();
        self.fragment_shader.write().clear();
        self.fragment_output.write().clear();
    }

    /// Gets or compiles the 4 GPL parts for `desc` and links them into an executable
    /// [`CompiledPipeline`] (`link_time_optimization = false` for fast-link, `true` for LTO).
    #[allow(clippy::too_many_arguments)]
    pub fn build_and_link(
        &self,
        device: Arc<VulkanDevice>,
        layout: &UnifiedPipelineLayout,
        desc: &GraphicsPsoDesc,
        retain_lto_info: bool,
        link_time_optimization: bool,
        cache_store: Option<&PipelineCacheStore>,
        telemetry: &PipelineCacheTelemetry,
    ) -> Result<CompiledPipeline, PipelineError> {
        ensure_gpl_supported(&device)?;
        validate_graphics_pso_desc(device.caps(), desc)?;

        let is_mesh = desc.mesh_shader.is_some();
        let mut parts: SmallVec<[Arc<OwnedPipelineLibrary>; 4]> = SmallVec::new();

        if !is_mesh {
            let vi_key = vertex_input_part_digest(desc, retain_lto_info);
            let vi_lib = self.get_or_build(&self.vertex_input, vi_key, || {
                build_vertex_input_library(Arc::clone(&device), desc, vi_key, retain_lto_info)
            })?;
            parts.push(vi_lib);
        }

        let pr_key = pre_raster_part_digest(desc, retain_lto_info);
        let pr_lib = self.get_or_build(&self.pre_raster, pr_key, || {
            build_pre_rasterization_library(
                Arc::clone(&device),
                layout,
                desc,
                pr_key,
                retain_lto_info,
            )
        })?;
        parts.push(pr_lib);

        let fs_key = fragment_shader_part_digest(desc, retain_lto_info);
        let fs_lib = self.get_or_build(&self.fragment_shader, fs_key, || {
            build_fragment_shader_library(
                Arc::clone(&device),
                layout,
                desc,
                fs_key,
                retain_lto_info,
            )
        })?;
        parts.push(fs_lib);

        let fo_key = fragment_output_part_digest(desc, retain_lto_info);
        let fo_lib = self.get_or_build(&self.fragment_output, fo_key, || {
            build_fragment_output_library(Arc::clone(&device), desc, fo_key, retain_lto_info)
        })?;
        parts.push(fo_lib);

        let part_refs: SmallVec<[&OwnedPipelineLibrary; 4]> =
            parts.iter().map(Arc::as_ref).collect();
        link_gpl_libraries(
            device,
            layout,
            &part_refs,
            desc,
            link_time_optimization,
            cache_store,
            telemetry,
        )
    }

    fn get_or_build<F>(
        &self,
        map: &PartMap,
        key: [u8; 32],
        build: F,
    ) -> Result<Arc<OwnedPipelineLibrary>, PipelineError>
    where
        F: FnOnce() -> Result<OwnedPipelineLibrary, PipelineError>,
    {
        // Fast read check: release read lock BEFORE waiting on an in-flight builder!
        let fast_hit = {
            let r = map.read();
            match r.get(&key) {
                Some(PartEntry::Ready(lib)) => Some(Ok(Arc::clone(lib))),
                Some(PartEntry::Building(inflight)) => Some(Err(Arc::clone(inflight))),
                None => None,
            }
        };
        if let Some(hit) = fast_hit {
            return match hit {
                Ok(lib) => Ok(lib),
                Err(wait_on) => wait_on.wait(),
            };
        }

        // Single-flight claim under write lock.
        let inflight = {
            let mut w = map.write();
            if let Some(entry) = w.get(&key) {
                match entry {
                    PartEntry::Ready(lib) => return Ok(Arc::clone(lib)),
                    PartEntry::Building(existing) => {
                        let wait_on = Arc::clone(existing);
                        drop(w);
                        return wait_on.wait();
                    }
                }
            }
            let inflight = InflightPart::new();
            w.insert(key, PartEntry::Building(Arc::clone(&inflight)));
            inflight
        };

        // Guard ensures waiters never hang if `build()` panics.
        struct PanicCleanup<'a> {
            map: &'a PartMap,
            key: [u8; 32],
            inflight: Arc<InflightPart>,
            armed: bool,
        }
        impl Drop for PanicCleanup<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.map.write().remove(&self.key);
                    self.inflight
                        .complete(Err(PipelineError::WorkerPanicked("GPL part builder panicked".into())));
                }
            }
        }
        let mut guard = PanicCleanup {
            map,
            key,
            inflight: Arc::clone(&inflight),
            armed: true,
        };

        let result = build().map(Arc::new);
        {
            let mut w = map.write();
            match &result {
                Ok(lib) => {
                    w.insert(key, PartEntry::Ready(Arc::clone(lib)));
                }
                Err(_) => {
                    w.remove(&key);
                }
            }
        }
        guard.armed = false;
        inflight.complete(result.clone());
        result
    }
}

fn ensure_gpl_supported(device: &VulkanDevice) -> Result<(), PipelineError> {
    if !device.caps().graphics_pipeline_library {
        return Err(PipelineError::UnsupportedCapability(
            "VK_EXT_graphics_pipeline_library is not supported on this device".into(),
        ));
    }
    Ok(())
}

fn gpl_library_create_flags(retain_lto_info: bool) -> vk::PipelineCreateFlags {
    let mut flags = vk::PipelineCreateFlags::LIBRARY_KHR;
    if retain_lto_info {
        flags |= vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
    }
    flags
}

/// Builds GPL Part 1: `VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT`.
pub fn build_vertex_input_library(
    device: Arc<VulkanDevice>,
    desc: &GraphicsPsoDesc,
    part_digest: [u8; 32],
    retain_lto_info: bool,
) -> Result<OwnedPipelineLibrary, PipelineError> {
    ensure_gpl_supported(&device)?;
    let caps = device.caps();
    let mut gpl_ci = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(GplPartKind::VertexInput.to_vk_flags());
    let valid_divisors = validated_binding_divisors(caps, desc);
    let mut divisor_ci = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&valid_divisors);
    let mut vi_ci = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&desc.vertex_input.bindings)
        .vertex_attribute_descriptions(&desc.vertex_input.attributes);
    if !valid_divisors.is_empty() {
        vi_ci = vi_ci.push_next(&mut divisor_ci);
    }
    let ia_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(desc.topology.to_vk())
        .primitive_restart_enable(desc.primitive_restart_enable);
    let dyn_states = vertex_input_dynamic_states(
        caps,
        desc.vertex_input.use_dynamic_vertex_input,
        !desc.vertex_input.bindings.is_empty(),
    );
    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let mut gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(gpl_library_create_flags(retain_lto_info))
        .vertex_input_state(&vi_ci)
        .input_assembly_state(&ia_ci)
        .push_next(&mut gpl_ci);
    if !dyn_states.is_empty() {
        gp_ci = gp_ci.dynamic_state(&dyn_ci);
    }

    // SAFETY: `device` has `graphics_pipeline_library` enabled and all structs outlive the call.
    let pipelines = unsafe {
        device
            .raw()
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateGraphicsPipelines(GPL:VertexInput)", res)
            })?
    };

    Ok(OwnedPipelineLibrary {
        device,
        handle: pipelines[0],
        part: GplPartKind::VertexInput,
        part_digest,
        retains_lto_info: retain_lto_info,
    })
}

/// Builds GPL Part 2: `VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT`.
pub fn build_pre_rasterization_library(
    device: Arc<VulkanDevice>,
    layout: &UnifiedPipelineLayout,
    desc: &GraphicsPsoDesc,
    part_digest: [u8; 32],
    retain_lto_info: bool,
) -> Result<OwnedPipelineLibrary, PipelineError> {
    ensure_gpl_supported(&device)?;
    validate_graphics_pso_desc(device.caps(), desc)?;
    let caps = device.caps();
    let stage_specs: SmallVec<[(vk::ShaderStageFlags, &ShaderStageInput); 4]> = [
        (vk::ShaderStageFlags::VERTEX, &desc.vertex_shader),
        (vk::ShaderStageFlags::TASK_EXT, &desc.task_shader),
        (vk::ShaderStageFlags::MESH_EXT, &desc.mesh_shader),
        (vk::ShaderStageFlags::GEOMETRY, &desc.geometry_shader),
    ]
    .into_iter()
    .filter_map(|(f, o)| o.as_ref().map(|s| (f, s)))
    .collect();

    let mut modules: SmallVec<[OwnedShaderModule; 4]> = SmallVec::new();
    let mut names: SmallVec<[CString; 4]> = SmallVec::new();
    let mut sg_infos: SmallVec<
        [Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>>; 4],
    > = SmallVec::new();
    for &(flag, s) in &stage_specs {
        modules.push(OwnedShaderModule::new(Arc::clone(&device), &s.spirv)?);
        names.push(CString::new(s.entry_point.as_str()).map_err(|_| {
            PipelineError::InvalidDescriptor("pre-raster entry point contains NUL".into())
        })?);
        sg_infos.push(
            validated_required_subgroup_size(caps, flag, s.required_subgroup_size).map(|sz| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(sz)
            }),
        );
    }

    let spec_storage = desc.spec_params.map(SpecDataStorage::from_params);
    let spec_info = spec_storage.as_ref().map(SpecDataStorage::info);

    let mut stage_cis: SmallVec<[vk::PipelineShaderStageCreateInfo<'_>; 4]> = SmallVec::new();
    for ((idx, &(flag, _)), sg_slot) in stage_specs.iter().enumerate().zip(sg_infos.iter_mut()) {
        let mut st = vk::PipelineShaderStageCreateInfo::default()
            .stage(flag)
            .module(modules[idx].raw())
            .name(&names[idx]);
        if let Some(ref si) = spec_info {
            st = st.specialization_info(si);
        }
        if let Some(sg) = sg_slot.as_mut() {
            st = st.push_next(sg);
        }
        stage_cis.push(st);
    }

    let mut gpl_ci = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(GplPartKind::PreRasterization.to_vk_flags());
    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .view_mask(desc.rendering.view_mask)
        .color_attachment_formats(&desc.rendering.color_formats)
        .depth_attachment_format(desc.rendering.depth_format)
        .stencil_attachment_format(desc.rendering.stencil_format);
    let vp_ci = if caps.extended_dynamic_state {
        vk::PipelineViewportStateCreateInfo::default()
    } else {
        vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1)
    };
    let mut conservative_ci = conservative_raster_ci(caps, desc);
    let mut rast_ci = build_rasterization_ci(caps, desc);
    if let Some(ref mut cons) = conservative_ci {
        rast_ci = rast_ci.push_next(cons);
    }
    let dyn_states = pre_raster_dynamic_states(caps);
    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(gpl_library_create_flags(retain_lto_info))
        .stages(&stage_cis)
        .viewport_state(&vp_ci)
        .rasterization_state(&rast_ci)
        .dynamic_state(&dyn_ci)
        .layout(layout.pipeline_layout())
        .push_next(&mut gpl_ci)
        .push_next(&mut rendering_ci);

    // SAFETY: All modules, layout, and create-info slices outlive `create_graphics_pipelines`.
    let pipelines = unsafe {
        device
            .raw()
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateGraphicsPipelines(GPL:PreRasterization)", res)
            })?
    };

    Ok(OwnedPipelineLibrary {
        device,
        handle: pipelines[0],
        part: GplPartKind::PreRasterization,
        part_digest,
        retains_lto_info: retain_lto_info,
    })
}

/// Builds GPL Part 3: `VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT`.
pub fn build_fragment_shader_library(
    device: Arc<VulkanDevice>,
    layout: &UnifiedPipelineLayout,
    desc: &GraphicsPsoDesc,
    part_digest: [u8; 32],
    retain_lto_info: bool,
) -> Result<OwnedPipelineLibrary, PipelineError> {
    ensure_gpl_supported(&device)?;
    let caps = device.caps();
    let owned_mod = match &desc.fragment_shader {
        Some(fs) => Some(OwnedShaderModule::new(Arc::clone(&device), &fs.spirv)?),
        None => None,
    };
    let entry_name = match &desc.fragment_shader {
        Some(fs) => Some(CString::new(fs.entry_point.as_str()).map_err(|_| {
            PipelineError::InvalidDescriptor("fragment entry point contains NUL".into())
        })?),
        None => None,
    };
    let mut sg_info = desc.fragment_shader.as_ref().and_then(|fs| {
        validated_required_subgroup_size(
            caps,
            vk::ShaderStageFlags::FRAGMENT,
            fs.required_subgroup_size,
        )
        .map(|sz| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(sz)
        })
    });
    let spec_storage = desc.spec_params.map(SpecDataStorage::from_params);
    let spec_info = spec_storage.as_ref().map(SpecDataStorage::info);

    let mut stage_cis: SmallVec<[vk::PipelineShaderStageCreateInfo<'_>; 1]> = SmallVec::new();
    if let (Some(m), Some(name)) = (&owned_mod, &entry_name) {
        let mut st = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(m.raw())
            .name(name);
        if let Some(ref si) = spec_info {
            st = st.specialization_info(si);
        }
        if let Some(ref mut sg) = sg_info {
            st = st.push_next(sg);
        }
        stage_cis.push(st);
    }

    let mut gpl_ci = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(GplPartKind::FragmentShader.to_vk_flags());
    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .view_mask(desc.rendering.view_mask)
        .color_attachment_formats(&desc.rendering.color_formats)
        .depth_attachment_format(desc.rendering.depth_format)
        .stencil_attachment_format(desc.rendering.stencil_format);
    let sample_mask_arr = [desc.sample_mask];
    let mut msaa_ci =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(desc.sample_count);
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
    let dyn_states = fragment_shader_dynamic_states(caps);
    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(gpl_library_create_flags(retain_lto_info))
        .stages(&stage_cis)
        .multisample_state(&msaa_ci)
        .depth_stencil_state(&ds_ci)
        .dynamic_state(&dyn_ci)
        .layout(layout.pipeline_layout())
        .push_next(&mut gpl_ci)
        .push_next(&mut rendering_ci);

    // SAFETY: All modules, layout, and create-info slices outlive `create_graphics_pipelines`.
    let pipelines = unsafe {
        device
            .raw()
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateGraphicsPipelines(GPL:FragmentShader)", res)
            })?
    };

    Ok(OwnedPipelineLibrary {
        device,
        handle: pipelines[0],
        part: GplPartKind::FragmentShader,
        part_digest,
        retains_lto_info: retain_lto_info,
    })
}

/// Builds GPL Part 4: `VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT`.
pub fn build_fragment_output_library(
    device: Arc<VulkanDevice>,
    desc: &GraphicsPsoDesc,
    part_digest: [u8; 32],
    retain_lto_info: bool,
) -> Result<OwnedPipelineLibrary, PipelineError> {
    ensure_gpl_supported(&device)?;
    let caps = device.caps();
    let mut gpl_ci = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(GplPartKind::FragmentOutput.to_vk_flags());
    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .view_mask(desc.rendering.view_mask)
        .color_attachment_formats(&desc.rendering.color_formats)
        .depth_attachment_format(desc.rendering.depth_format)
        .stencil_attachment_format(desc.rendering.stencil_format);
    let sample_mask_arr = [desc.sample_mask];
    let mut msaa_ci = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(desc.sample_count)
        .alpha_to_coverage_enable(desc.alpha_to_coverage_enable);
    if desc.sample_mask != u32::MAX {
        msaa_ci = msaa_ci.sample_mask(&sample_mask_arr);
    }
    let vk_blend = desc.normalized_vk_blend_attachments();
    let blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(caps.logic_op && desc.logic_op_enable)
        .logic_op(desc.logic_op)
        .attachments(&vk_blend);
    let dyn_states = fragment_output_dynamic_states(caps);
    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(gpl_library_create_flags(retain_lto_info))
        .multisample_state(&msaa_ci)
        .color_blend_state(&blend_ci)
        .dynamic_state(&dyn_ci)
        .push_next(&mut gpl_ci)
        .push_next(&mut rendering_ci);

    // SAFETY: All create-info slices outlive `create_graphics_pipelines`.
    let pipelines = unsafe {
        device
            .raw()
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateGraphicsPipelines(GPL:FragmentOutput)", res)
            })?
    };

    Ok(OwnedPipelineLibrary {
        device,
        handle: pipelines[0],
        part: GplPartKind::FragmentOutput,
        part_digest,
        retains_lto_info: retain_lto_info,
    })
}

/// Links 3 (mesh) or 4 (vertex) GPL partial libraries into an executable [`CompiledPipeline`].
pub fn link_gpl_libraries(
    device: Arc<VulkanDevice>,
    layout: &UnifiedPipelineLayout,
    parts: &[&OwnedPipelineLibrary],
    desc: &GraphicsPsoDesc,
    link_time_optimization: bool,
    cache_store: Option<&PipelineCacheStore>,
    telemetry: &PipelineCacheTelemetry,
) -> Result<CompiledPipeline, PipelineError> {
    ensure_gpl_supported(&device)?;
    if link_time_optimization && parts.iter().any(|p| !p.retains_lto_info()) {
        return Err(PipelineError::InvalidDescriptor(
            "GPL LTO link requires libraries created with RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT"
                .into(),
        ));
    }

    let handles: SmallVec<[vk::Pipeline; 4]> = parts.iter().map(|p| p.raw()).collect();
    let spec_digests = desc.spec_digests();
    let key = PipelineCacheKey::compute_for_layout(
        device.cache_identity_hash(),
        layout.tier(),
        PipelineKind::GraphicsOrMesh,
        &spec_digests,
        desc.state_digest(),
    );
    // GPL fast-link (`!link_time_optimization`) only links pre-compiled stage libraries without
    // compiling shaders; skip per-PSO disk `.vkcache` load/save/fsync churn in that mode.
    // GPL LTO (`link_time_optimization`) optimizes across stages and uses the per-PSO disk cache.
    let lto_cache = if link_time_optimization {
        Some(open_vk_cache_with_bytes(
            Arc::clone(&device),
            key,
            cache_store,
        )?)
    } else {
        None
    };
    let vk_cache_handle = lto_cache
        .as_ref()
        .map_or(vk::PipelineCache::null(), |(c, _)| c.raw());

    let mut lib_ci = vk::PipelineLibraryCreateInfoKHR::default().libraries(&handles);
    let mut pipeline_fb = vk::PipelineCreationFeedback::default();
    let mut fb_ci = vk::PipelineCreationFeedbackCreateInfo::default()
        .pipeline_creation_feedback(&mut pipeline_fb);

    let flags = if link_time_optimization {
        vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    };

    let gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(layout.pipeline_layout())
        .push_next(&mut lib_ci)
        .push_next(&mut fb_ci);

    // SAFETY: Every library in `handles` is a valid GPL library on `device`, and `lto_cache`
    // (when present) and `layout` remain alive for the duration of `create_graphics_pipelines`.
    let pipelines = unsafe {
        device
            .raw()
            .create_graphics_pipelines(vk_cache_handle, &[gp_ci], None)
            .map_err(|(partial, res)| {
                destroy_partial_pipelines(&device, &partial);
                PipelineError::vk("vkCreateGraphicsPipelines(GPL:Link)", res)
            })?
    };

    let fb_info = PipelineCreationFeedbackInfo::from_vk(pipeline_fb);
    telemetry.record_feedback(fb_info);

    if let (Some(store), Some((owned_cache, loaded_bytes))) = (cache_store, lto_cache.as_ref())
        && should_persist_vk_cache(store, key, loaded_bytes.is_some(), fb_info)
    {
        let _ = store.persist_vk_cache_if_changed(key, owned_cache, loaded_bytes.as_deref());
    }

    let mode = if link_time_optimization {
        PipelineBuildMode::GplLto
    } else {
        PipelineBuildMode::GplFastLink
    };

    let is_mesh = desc.mesh_shader.is_some();
    let uses_dynamic_vertex_stride = !is_mesh
        && !desc.vertex_input.bindings.is_empty()
        && device.caps().extended_dynamic_state
        && !(desc.vertex_input.use_dynamic_vertex_input
            && device.caps().vertex_input_dynamic_state);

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
            mode,
            desc.side_effects,
            desc.sample_mask_twin,
        )
    }
    .with_graphics_dynamic_flags(uses_dynamic_vertex_stride, desc.primitive_restart_enable)
    .with_vertex_binding_mask(vertex_binding_mask))
}

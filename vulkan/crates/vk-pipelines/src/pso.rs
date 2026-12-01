//! Compute & Graphics PSO descriptors, capability-gated EDS1/EDS2/EDS3 dynamic states,
//! strict stub safety classification, and RAII Vulkan shader/pipeline handles.
//!
//! Re-exports [`BlobAPsoState`] from [`crate::blob_a_state`] and monolithic pipeline builders
//! from [`crate::pso_build`].

use ash::vk;
use smallvec::SmallVec;
use vk_backend::DeviceCapabilities;
use vk_spv_ir::{
    PsoSpecParams, SPEC_ID_DEPTH_BIAS, SPEC_ID_DEPTH_CLAMP, SPEC_ID_DEPTH_SLOPE,
    SPEC_ID_HDR_CLAMP_MAX, SpecKeyDigest,
};

use crate::provider::hash_spirv_words;

pub use crate::blob_a_state::{
    BlobAPsoState, color_write_mask_from_nibble, compute_mrt_int_masks, decode_blob_b_to_vk,
    dxgi_format_component_type, dxgi_format_to_vk, is_integer_vk_format, is_sint_vk_format,
    is_uint_vk_format,
};
pub use crate::handles::{CompiledPipeline, OwnedShaderModule};
pub use crate::pso_build::{
    build_compute_pipeline, build_monolithic_graphics_pipeline, validate_graphics_pso_desc,
};

/// How a [`CompiledPipeline`] was constructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineBuildMode {
    /// Standard monolithic `vkCreateComputePipelines` / `vkCreateGraphicsPipelines`.
    Monolithic,
    /// `VK_EXT_graphics_pipeline_library` fast-link (`!LINK_TIME_OPTIMIZATION_BIT_EXT`).
    GplFastLink,
    /// `VK_EXT_graphics_pipeline_library` link-time-optimized upgrade.
    GplLto,
}

/// Side-effect classification governing whether a draw may safely use a cosmetic placeholder stub
/// while its real PSO compiles off-scheduler (Plan v5 §3.7 #5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PsoSideEffects {
    /// Pipeline writes depth buffer values.
    pub writes_depth: bool,
    /// Pipeline writes stencil buffer values.
    pub writes_stencil: bool,
    /// Any bound stage writes to UAV storage images, storage buffers, or BDA pointers.
    pub writes_uav_or_bda: bool,
    /// Pipeline generates indirect draw/dispatch arguments consumed by later commands.
    pub writes_indirect_args: bool,
    /// Draw participates in occlusion/statistics queries or GPU sync dependencies.
    pub has_query_or_sync_dependency: bool,
}

impl PsoSideEffects {
    /// Strict stub safety classifier: returns `true` **only** when the draw is guaranteed free of
    /// depth/stencil writes, UAV/BDA writes, indirect-arg writes, and query/sync dependencies.
    #[inline]
    pub const fn is_cosmetic_stub_safe(&self) -> bool {
        !self.writes_depth
            && !self.writes_stencil
            && !self.writes_uav_or_bda
            && !self.writes_indirect_args
            && !self.has_query_or_sync_dependency
    }
}

/// Shader binary payload for a single pipeline stage.
#[derive(Clone, Debug)]
pub struct ShaderStageInput {
    pub spirv: Vec<u32>,
    pub spirv_blake3: [u8; 32],
    pub spec_digest: SpecKeyDigest,
    pub entry_point: String,
    pub writes_buffer: bool,
    pub required_subgroup_size: Option<u32>,
}

impl ShaderStageInput {
    /// Creates a shader stage input with entry point `"main"` and computed BLAKE3 digest.
    pub fn new(spirv: Vec<u32>, spec_digest: SpecKeyDigest, writes_buffer: bool) -> Self {
        let spirv_blake3 = hash_spirv_words(&spirv);
        Self {
            spirv,
            spirv_blake3,
            spec_digest,
            entry_point: "main".to_owned(),
            writes_buffer,
            required_subgroup_size: None,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.spirv.len().saturating_mul(4)
    }
}

/// Compute PSO descriptor.
#[derive(Clone, Debug)]
pub struct ComputePsoDesc {
    pub shader: ShaderStageInput,
    pub spec_params: Option<PsoSpecParams>,
    pub side_effects: PsoSideEffects,
}

impl ComputePsoDesc {
    /// Computes the deterministic BLAKE3-256 PSO state digest.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"leonida-vk-compute-pso-v1\0");
        h.update(&self.shader.spirv_blake3);
        h.update(self.shader.spec_digest.as_bytes());
        h.update(self.shader.entry_point.as_bytes());
        h.update(&self.shader.required_subgroup_size.unwrap_or(0).to_le_bytes());
        if let Some(p) = self.spec_params {
            h.update(&[1]);
            h.update(&p.depth_bias.to_bits().to_le_bytes());
            h.update(&p.depth_slope.to_bits().to_le_bytes());
            h.update(&p.depth_clamp.to_bits().to_le_bytes());
            h.update(&p.hdr_clamp_max.to_bits().to_le_bytes());
        } else {
            h.update(&[0]);
        }
        *h.finalize().as_bytes()
    }
}

/// Input primitive topology (including Xbox `RECTLIST` topology 17 / PSO topology 19).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimitiveTopologyKind {
    PointList,
    LineList,
    LineStrip,
    #[default]
    TriangleList,
    TriangleStrip,
    TriangleListWithAdjacency,
    /// Xbox `RECTLIST` (input topology 17, PSO topology type 19).
    RectList,
}

impl PrimitiveTopologyKind {
    #[inline]
    pub const fn to_vk(self) -> vk::PrimitiveTopology {
        match self {
            Self::PointList => vk::PrimitiveTopology::POINT_LIST,
            Self::LineList => vk::PrimitiveTopology::LINE_LIST,
            Self::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
            Self::TriangleList | Self::RectList => vk::PrimitiveTopology::TRIANGLE_LIST,
            Self::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Self::TriangleListWithAdjacency => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        }
    }
}

/// Vertex input binding & attribute description.
#[derive(Clone, Debug, Default)]
pub struct VertexInputDesc {
    pub bindings: SmallVec<[vk::VertexInputBindingDescription; 8]>,
    pub attributes: SmallVec<[vk::VertexInputAttributeDescription; 16]>,
    /// Per-instance vertex binding divisors (`InstanceDataStepRate != 1`), chained via
    /// `VkPipelineVertexInputDivisorStateCreateInfoKHR` when `caps.vertex_attribute_divisor` is enabled.
    pub binding_divisors: SmallVec<[vk::VertexInputBindingDivisorDescriptionKHR; 8]>,
    pub use_dynamic_vertex_input: bool,
}

/// Rasterizer state for a graphics PSO.
#[derive(Clone, Copy, Debug)]
pub struct RasterizerState {
    pub depth_clamp_enable: bool,
    pub rasterizer_discard_enable: bool,
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_bias_enable: bool,
    pub depth_bias_constant_factor: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope_factor: f32,
    /// Enables `VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT` when
    /// `VK_EXT_conservative_rasterization` is enabled on the device.
    pub conservative_raster_enable: bool,
}

impl Default for RasterizerState {
    fn default() -> Self {
        Self {
            depth_clamp_enable: false,
            rasterizer_discard_enable: false,
            polygon_mode: vk::PolygonMode::FILL,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            depth_bias_enable: false,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            conservative_raster_enable: false,
        }
    }
}

/// Stencil face operation state.
#[derive(Clone, Copy, Debug)]
pub struct StencilOpState {
    pub fail_op: vk::StencilOp,
    pub pass_op: vk::StencilOp,
    pub depth_fail_op: vk::StencilOp,
    pub compare_op: vk::CompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

impl Default for StencilOpState {
    fn default() -> Self {
        Self {
            fail_op: vk::StencilOp::KEEP,
            pass_op: vk::StencilOp::KEEP,
            depth_fail_op: vk::StencilOp::KEEP,
            compare_op: vk::CompareOp::ALWAYS,
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        }
    }
}

impl StencilOpState {
    #[inline]
    pub fn to_vk(self, read_only_dsv: bool) -> vk::StencilOpState {
        vk::StencilOpState::default()
            .fail_op(self.fail_op)
            .pass_op(self.pass_op)
            .depth_fail_op(self.depth_fail_op)
            .compare_op(self.compare_op)
            .compare_mask(self.compare_mask)
            .write_mask(if read_only_dsv { 0 } else { self.write_mask })
            .reference(self.reference)
    }
}

/// Depth & stencil state for a graphics PSO.
#[derive(Clone, Copy, Debug)]
pub struct DepthStencilState {
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub depth_bounds_test_enable: bool,
    pub stencil_test_enable: bool,
    pub front: StencilOpState,
    pub back: StencilOpState,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        Self {
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::ALWAYS,
            depth_bounds_test_enable: false,
            stencil_test_enable: false,
            front: StencilOpState::default(),
            back: StencilOpState::default(),
        }
    }
}

/// Per-render-target blend state.
#[derive(Clone, Copy, Debug)]
pub struct ColorBlendAttachment {
    pub blend_enable: bool,
    pub src_color_blend_factor: vk::BlendFactor,
    pub dst_color_blend_factor: vk::BlendFactor,
    pub color_blend_op: vk::BlendOp,
    pub src_alpha_blend_factor: vk::BlendFactor,
    pub dst_alpha_blend_factor: vk::BlendFactor,
    pub alpha_blend_op: vk::BlendOp,
    pub color_write_mask: vk::ColorComponentFlags,
}

impl Default for ColorBlendAttachment {
    fn default() -> Self {
        Self {
            blend_enable: false,
            src_color_blend_factor: vk::BlendFactor::ONE,
            dst_color_blend_factor: vk::BlendFactor::ZERO,
            color_blend_op: vk::BlendOp::ADD,
            src_alpha_blend_factor: vk::BlendFactor::ONE,
            dst_alpha_blend_factor: vk::BlendFactor::ZERO,
            alpha_blend_op: vk::BlendOp::ADD,
            color_write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
}

impl ColorBlendAttachment {
    #[inline]
    pub fn to_vk(self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(self.blend_enable)
            .src_color_blend_factor(self.src_color_blend_factor)
            .dst_color_blend_factor(self.dst_color_blend_factor)
            .color_blend_op(self.color_blend_op)
            .src_alpha_blend_factor(self.src_alpha_blend_factor)
            .dst_alpha_blend_factor(self.dst_alpha_blend_factor)
            .alpha_blend_op(self.alpha_blend_op)
            .color_write_mask(self.color_write_mask)
    }
}

/// Dynamic rendering (`VkPipelineRenderingCreateInfo`) attachment format description.
#[derive(Clone, Debug)]
pub struct RenderingFormats {
    pub color_formats: SmallVec<[vk::Format; 8]>,
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
    /// When `true`, forces depth/stencil writes off for read-only DSV + bindless SRV safety.
    pub read_only_dsv: bool,
    pub view_mask: u32,
}

impl Default for RenderingFormats {
    fn default() -> Self {
        Self {
            color_formats: SmallVec::new(),
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            read_only_dsv: false,
            view_mask: 0,
        }
    }
}

/// Complete graphics (vertex or mesh) PSO descriptor.
#[derive(Clone, Debug)]
pub struct GraphicsPsoDesc {
    pub vertex_shader: Option<ShaderStageInput>,
    pub mesh_shader: Option<ShaderStageInput>,
    pub task_shader: Option<ShaderStageInput>,
    pub geometry_shader: Option<ShaderStageInput>,
    pub fragment_shader: Option<ShaderStageInput>,
    pub vertex_input: VertexInputDesc,
    pub topology: PrimitiveTopologyKind,
    pub primitive_restart_enable: bool,
    pub rect_list_gs_variant: bool,
    pub sample_mask_twin: bool,
    pub rasterizer: RasterizerState,
    pub depth_stencil: DepthStencilState,
    pub blend_attachments: SmallVec<[ColorBlendAttachment; 8]>,
    /// `D3D12_BLEND_DESC::AlphaToCoverageEnable`.
    pub alpha_to_coverage_enable: bool,
    /// `D3D12_RENDER_TARGET_BLEND_DESC::LogicOpEnable` (gated on `caps.logic_op`).
    pub logic_op_enable: bool,
    /// `D3D12_RENDER_TARGET_BLEND_DESC::LogicOp`.
    pub logic_op: vk::LogicOp,
    pub rendering: RenderingFormats,
    pub sample_count: vk::SampleCountFlags,
    /// Static multisample coverage mask (`D3D12_GRAPHICS_PIPELINE_STATE_DESC::SampleMask`;
    /// `u32::MAX` enables all samples).
    pub sample_mask: u32,
    pub spec_params: Option<PsoSpecParams>,
    pub side_effects: PsoSideEffects,
}

impl Default for GraphicsPsoDesc {
    fn default() -> Self {
        Self {
            vertex_shader: None,
            mesh_shader: None,
            task_shader: None,
            geometry_shader: None,
            fragment_shader: None,
            vertex_input: VertexInputDesc::default(),
            topology: PrimitiveTopologyKind::TriangleList,
            primitive_restart_enable: false,
            rect_list_gs_variant: false,
            sample_mask_twin: false,
            rasterizer: RasterizerState::default(),
            depth_stencil: DepthStencilState::default(),
            blend_attachments: SmallVec::new(),
            alpha_to_coverage_enable: false,
            logic_op_enable: false,
            logic_op: vk::LogicOp::COPY,
            rendering: RenderingFormats::default(),
            sample_count: vk::SampleCountFlags::TYPE_1,
            sample_mask: u32::MAX,
            spec_params: None,
            side_effects: PsoSideEffects::default(),
        }
    }
}

impl GraphicsPsoDesc {
    /// Applies decoded Xbox State Blob B (RTV/DSV formats, topology, MSAA sample count,
    /// sample mask, and vertex input layout) to this graphics PSO descriptor.
    pub fn apply_blob_b(&mut self, blob_b: &vk_rdna_decode::BlobBState) {
        let (rendering, topology, samples, vertex_input) = decode_blob_b_to_vk(blob_b);
        self.rendering = rendering;
        self.topology = topology;
        self.sample_count = samples;
        self.sample_mask = if blob_b.sample_mask == 0 {
            u32::MAX
        } else {
            blob_b.sample_mask
        };
        self.vertex_input = vertex_input;
        self.recompute_side_effects();
    }

    /// Applies decoded Xbox [`BlobAPsoState`] (including `effective_mask` into per-attachment
    /// `color_write_mask`) to this graphics PSO descriptor.
    pub fn apply_blob_a(&mut self, blob_a: &BlobAPsoState) {
        self.blend_attachments = blob_a.to_color_blend_attachments(&self.rendering.color_formats);
        let (rast, ds) = blob_a.to_raster_and_depth_stencil();
        self.rasterizer = rast;
        self.depth_stencil = ds;
        self.recompute_side_effects();
    }

    /// Recomputes `side_effects` conservatively from depth/stencil state and shader buffer writes.
    pub fn recompute_side_effects(&mut self) {
        let has_depth = self.rendering.depth_format != vk::Format::UNDEFINED;
        let has_stencil = self.rendering.stencil_format != vk::Format::UNDEFINED;
        self.side_effects.writes_depth =
            has_depth && !self.rendering.read_only_dsv && self.depth_stencil.depth_write_enable;
        self.side_effects.writes_stencil = has_stencil
            && !self.rendering.read_only_dsv
            && self.depth_stencil.stencil_test_enable
            && (self.depth_stencil.front.write_mask != 0 || self.depth_stencil.back.write_mask != 0);
        self.side_effects.writes_uav_or_bda = [
            &self.vertex_shader,
            &self.mesh_shader,
            &self.task_shader,
            &self.geometry_shader,
            &self.fragment_shader,
        ]
        .iter()
        .any(|s| s.as_ref().is_some_and(|st| st.writes_buffer));
    }

    pub fn total_spirv_bytes(&self) -> usize {
        [
            &self.vertex_shader,
            &self.mesh_shader,
            &self.task_shader,
            &self.geometry_shader,
            &self.fragment_shader,
        ]
        .iter()
        .filter_map(|s| s.as_ref().map(ShaderStageInput::byte_len))
        .sum()
    }

    pub fn spec_digests(&self) -> SmallVec<[SpecKeyDigest; 5]> {
        let mut out = SmallVec::new();
        for stage in [
            &self.vertex_shader,
            &self.task_shader,
            &self.mesh_shader,
            &self.geometry_shader,
            &self.fragment_shader,
        ]
        .into_iter()
        .flatten()
        {
            out.push(stage.spec_digest);
        }
        out
    }

    pub fn normalized_vk_blend_attachments(
        &self,
    ) -> SmallVec<[vk::PipelineColorBlendAttachmentState; 8]> {
        let mut out = SmallVec::with_capacity(self.rendering.color_formats.len());
        for (idx, &fmt) in self.rendering.color_formats.iter().enumerate() {
            let mut att = self.blend_attachments.get(idx).copied().unwrap_or_default();
            if is_integer_vk_format(fmt) {
                att.blend_enable = false;
            }
            out.push(att.to_vk());
        }
        out
    }

    /// Computes a deterministic BLAKE3-256 digest of the complete graphics PSO state.
    pub fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"leonida-vk-graphics-pso-v1\0");
        for stage in [
            &self.vertex_shader,
            &self.task_shader,
            &self.mesh_shader,
            &self.geometry_shader,
            &self.fragment_shader,
        ] {
            if let Some(s) = stage {
                h.update(&[1]);
                h.update(&s.spirv_blake3);
                h.update(s.spec_digest.as_bytes());
                h.update(s.entry_point.as_bytes());
                h.update(&s.required_subgroup_size.unwrap_or(0).to_le_bytes());
            } else {
                h.update(&[0]);
            }
        }
        h.update(&[
            self.topology as u8,
            u8::from(self.primitive_restart_enable),
            u8::from(self.rect_list_gs_variant),
            u8::from(self.sample_mask_twin),
            u8::from(self.vertex_input.use_dynamic_vertex_input),
            u8::from(self.rendering.read_only_dsv),
        ]);
        h.update(&self.sample_count.as_raw().to_le_bytes());
        h.update(&self.sample_mask.to_le_bytes());
        h.update(&self.rendering.view_mask.to_le_bytes());
        h.update(&self.rendering.depth_format.as_raw().to_le_bytes());
        h.update(&self.rendering.stencil_format.as_raw().to_le_bytes());
        h.update(&(self.rendering.color_formats.len() as u32).to_le_bytes());
        for f in &self.rendering.color_formats {
            h.update(&f.as_raw().to_le_bytes());
        }
        h.update(&(self.vertex_input.bindings.len() as u32).to_le_bytes());
        for b in &self.vertex_input.bindings {
            h.update(&b.binding.to_le_bytes());
            h.update(&b.stride.to_le_bytes());
            h.update(&b.input_rate.as_raw().to_le_bytes());
        }
        h.update(&(self.vertex_input.attributes.len() as u32).to_le_bytes());
        for a in &self.vertex_input.attributes {
            h.update(&a.location.to_le_bytes());
            h.update(&a.binding.to_le_bytes());
            h.update(&a.format.as_raw().to_le_bytes());
            h.update(&a.offset.to_le_bytes());
        }
        h.update(&(self.vertex_input.binding_divisors.len() as u32).to_le_bytes());
        for d in &self.vertex_input.binding_divisors {
            h.update(&d.binding.to_le_bytes());
            h.update(&d.divisor.to_le_bytes());
        }
        h.update(&[
            u8::from(self.rasterizer.depth_clamp_enable),
            u8::from(self.rasterizer.rasterizer_discard_enable),
            u8::from(self.rasterizer.depth_bias_enable),
            u8::from(self.rasterizer.conservative_raster_enable),
            u8::from(self.alpha_to_coverage_enable),
            u8::from(self.logic_op_enable),
        ]);
        h.update(&self.logic_op.as_raw().to_le_bytes());
        h.update(&self.rasterizer.polygon_mode.as_raw().to_le_bytes());
        h.update(&self.rasterizer.cull_mode.as_raw().to_le_bytes());
        h.update(&self.rasterizer.front_face.as_raw().to_le_bytes());
        h.update(&self.rasterizer.depth_bias_constant_factor.to_bits().to_le_bytes());
        h.update(&self.rasterizer.depth_bias_clamp.to_bits().to_le_bytes());
        h.update(&self.rasterizer.depth_bias_slope_factor.to_bits().to_le_bytes());
        h.update(&[
            u8::from(self.depth_stencil.depth_test_enable),
            u8::from(self.depth_stencil.depth_write_enable),
            u8::from(self.depth_stencil.depth_bounds_test_enable),
            u8::from(self.depth_stencil.stencil_test_enable),
        ]);
        h.update(&self.depth_stencil.depth_compare_op.as_raw().to_le_bytes());
        for face in [self.depth_stencil.front, self.depth_stencil.back] {
            h.update(&face.fail_op.as_raw().to_le_bytes());
            h.update(&face.pass_op.as_raw().to_le_bytes());
            h.update(&face.depth_fail_op.as_raw().to_le_bytes());
            h.update(&face.compare_op.as_raw().to_le_bytes());
            h.update(&face.compare_mask.to_le_bytes());
            h.update(&face.write_mask.to_le_bytes());
            h.update(&face.reference.to_le_bytes());
        }
        h.update(&(self.blend_attachments.len() as u32).to_le_bytes());
        for att in &self.blend_attachments {
            h.update(&[u8::from(att.blend_enable)]);
            h.update(&att.src_color_blend_factor.as_raw().to_le_bytes());
            h.update(&att.dst_color_blend_factor.as_raw().to_le_bytes());
            h.update(&att.color_blend_op.as_raw().to_le_bytes());
            h.update(&att.src_alpha_blend_factor.as_raw().to_le_bytes());
            h.update(&att.dst_alpha_blend_factor.as_raw().to_le_bytes());
            h.update(&att.alpha_blend_op.as_raw().to_le_bytes());
            h.update(&att.color_write_mask.as_raw().to_le_bytes());
        }
        if let Some(p) = self.spec_params {
            h.update(&[1]);
            h.update(&p.depth_bias.to_bits().to_le_bytes());
            h.update(&p.depth_slope.to_bits().to_le_bytes());
            h.update(&p.depth_clamp.to_bits().to_le_bytes());
            h.update(&p.hdr_clamp_max.to_bits().to_le_bytes());
        } else {
            h.update(&[0]);
        }
        *h.finalize().as_bytes()
    }
}

/// Builds the VUID-safe list of **true D3D12-dynamic** Vulkan states gated strictly on `caps`.
///
/// Static PSO fixed-function state (rasterizer cull/front-face/polygon-mode/depth-clamp/depth-bias,
/// depth-stencil test/write/compare/stencil-op/masks, color blend enable/equation/write-mask, and
/// sample mask) is deliberately NOT marked dynamic so Vulkan honors the exact static fields baked
/// into `VkGraphicsPipelineCreateInfo` (matching `vkd3d-proton` & Vulkan 1.3 spec).
pub fn dynamic_states_for_caps(
    caps: &DeviceCapabilities,
    use_vertex_input_dynamic: bool,
    is_mesh_pipeline: bool,
) -> SmallVec<[vk::DynamicState; 16]> {
    let mut list: SmallVec<[vk::DynamicState; 16]> = SmallVec::new();
    if caps.extended_dynamic_state {
        list.extend_from_slice(&[
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
        ]);
    } else {
        list.extend_from_slice(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    }
    list.extend_from_slice(&[
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::STENCIL_REFERENCE,
    ]);
    if caps.depth_bounds {
        list.push(vk::DynamicState::DEPTH_BOUNDS);
    }
    if !is_mesh_pipeline {
        if caps.extended_dynamic_state {
            list.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            if !(use_vertex_input_dynamic && caps.vertex_input_dynamic_state) {
                list.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
        }
        if caps.extended_dynamic_state2 {
            list.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
        }
        if use_vertex_input_dynamic && caps.vertex_input_dynamic_state {
            list.push(vk::DynamicState::VERTEX_INPUT_EXT);
        }
    }
    list
}

pub(crate) struct SpecDataStorage {
    entries: [vk::SpecializationMapEntry; 4],
    bytes: [u8; 16],
}

impl SpecDataStorage {
    pub(crate) fn from_params(p: PsoSpecParams) -> Self {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&p.depth_bias.to_le_bytes());
        bytes[4..8].copy_from_slice(&p.depth_slope.to_le_bytes());
        bytes[8..12].copy_from_slice(&p.depth_clamp.to_le_bytes());
        bytes[12..16].copy_from_slice(&p.hdr_clamp_max.to_le_bytes());
        Self {
            entries: [
                vk::SpecializationMapEntry::default()
                    .constant_id(SPEC_ID_DEPTH_BIAS)
                    .offset(0)
                    .size(4),
                vk::SpecializationMapEntry::default()
                    .constant_id(SPEC_ID_DEPTH_SLOPE)
                    .offset(4)
                    .size(4),
                vk::SpecializationMapEntry::default()
                    .constant_id(SPEC_ID_DEPTH_CLAMP)
                    .offset(8)
                    .size(4),
                vk::SpecializationMapEntry::default()
                    .constant_id(SPEC_ID_HDR_CLAMP_MAX)
                    .offset(12)
                    .size(4),
            ],
            bytes,
        }
    }

    pub(crate) fn info(&self) -> vk::SpecializationInfo<'_> {
        vk::SpecializationInfo::default()
            .map_entries(&self.entries)
            .data(&self.bytes)
    }
}

pub(crate) fn validated_required_subgroup_size(
    caps: &DeviceCapabilities,
    stage: vk::ShaderStageFlags,
    requested: Option<u32>,
) -> Option<u32> {
    let sz = requested?;
    if caps.subgroup_size_control
        && caps.required_subgroup_size_stages.contains(stage)
        && sz >= caps.min_subgroup_size
        && sz <= caps.max_subgroup_size
        && sz.is_power_of_two()
    {
        Some(sz)
    } else {
        None
    }
}

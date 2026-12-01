//! D3D12 fixed-function graphics PSO state & Xbox `CreateDerivedPipelineState` override
//! translation into `vk-pipelines` [`GraphicsPsoDesc`] structures.

use ash::vk;
use smallvec::SmallVec;

use crate::blob_a_state::{color_write_mask_from_nibble, dxgi_format_to_vk, is_integer_vk_format};
use crate::pso::{
    ColorBlendAttachment, DepthStencilState, GraphicsPsoDesc, PrimitiveTopologyKind,
    RasterizerState, RenderingFormats, StencilOpState, VertexInputDesc,
};

/// Decoded D3D12 `D3D12_BLEND_DESC` fixed-function state.
#[derive(Clone, Debug)]
pub struct BlendStateSpec {
    pub alpha_to_coverage_enable: bool,
    pub independent_blend_enable: bool,
    pub logic_op_enable: bool,
    pub logic_op: vk::LogicOp,
    pub attachments: [ColorBlendAttachment; 8],
}

impl Default for BlendStateSpec {
    fn default() -> Self {
        Self {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            logic_op_enable: false,
            logic_op: vk::LogicOp::COPY,
            attachments: [ColorBlendAttachment::default(); 8],
        }
    }
}

/// Decoded D3D12 `D3D12_DEPTH_STENCIL_DESC` override (tag 0 of `CreateDerivedPipelineState`),
/// intentionally preserving the base PSO's `depth_bounds_test_enable`.
#[derive(Clone, Copy, Debug)]
pub struct DepthStencilOverride {
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub stencil_test_enable: bool,
    pub front: StencilOpState,
    pub back: StencilOpState,
}

/// Decoded Xbox `CreateDerivedPipelineState` (device slot 55) state override record.
#[derive(Clone, Debug)]
pub enum DerivedPsoOverride {
    /// Tag `0`: `D3D12_DEPTH_STENCIL_DESC` (preserves base `depth_bounds_test_enable`).
    DepthStencil(DepthStencilOverride),
    /// Tag `1`: `D3D12_RASTERIZER_DESC`.
    Rasterizer(RasterizerState),
    /// Tag `2`: `D3D12_BLEND_DESC`.
    Blend(BlendStateSpec),
    /// Tag `3`: `UINT` sample mask.
    SampleMask(u32),
    /// Tag `5`: Stencil read & write masks (applied to both front and back faces).
    StencilMasks { read_mask: u8, write_mask: u8 },
}

/// Complete decoded D3D12 fixed-function graphics pipeline state from
/// `CreateGraphicsPipelineState` (slot 10/60) or `CreatePipelineState` stream (slot 86).
#[derive(Clone, Debug)]
pub struct GraphicsFixedState {
    pub blend: BlendStateSpec,
    pub sample_mask: u32,
    pub rasterizer: RasterizerState,
    pub depth_stencil: DepthStencilState,
    pub vertex_input: VertexInputDesc,
    pub primitive_restart_enable: bool,
    pub topology: PrimitiveTopologyKind,
    pub rendering: RenderingFormats,
    pub sample_count: vk::SampleCountFlags,
    /// `true` when RTV/DSV formats were explicitly specified (so depth-only `NumRenderTargets == 0`
    /// is preserved instead of injecting a fallback `R8G8B8A8_UNORM` color format).
    pub has_explicit_formats: bool,
}

impl Default for GraphicsFixedState {
    fn default() -> Self {
        // Matches D3D12 pipeline-state stream defaults (`d3d12_vulkan_device.cpp:17104-17123`).
        Self {
            blend: BlendStateSpec::default(),
            sample_mask: u32::MAX,
            rasterizer: RasterizerState {
                cull_mode: vk::CullModeFlags::BACK,
                front_face: vk::FrontFace::CLOCKWISE,
                ..RasterizerState::default()
            },
            depth_stencil: DepthStencilState {
                depth_test_enable: true,
                depth_write_enable: true,
                depth_compare_op: vk::CompareOp::LESS,
                ..DepthStencilState::default()
            },
            vertex_input: VertexInputDesc::default(),
            primitive_restart_enable: false,
            topology: PrimitiveTopologyKind::TriangleList,
            rendering: RenderingFormats::default(),
            sample_count: vk::SampleCountFlags::TYPE_1,
            has_explicit_formats: false,
        }
    }
}

/// Maps a D3D12 `D3D12_BLEND` enum (`1..=21`) to `vk::BlendFactor`.
#[inline]
pub const fn map_d3d12_blend_factor(raw: u32) -> vk::BlendFactor {
    match raw {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        20 => vk::BlendFactor::CONSTANT_ALPHA,
        21 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

/// Maps a D3D12 `D3D12_BLEND_OP` enum (`1..=5`) to `vk::BlendOp`.
#[inline]
pub const fn map_d3d12_blend_op(raw: u32) -> vk::BlendOp {
    match raw {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

/// Maps a D3D12 `D3D12_LOGIC_OP` enum (`0..=15`) to `vk::LogicOp`.
#[inline]
pub const fn map_d3d12_logic_op(raw: u32) -> vk::LogicOp {
    match raw {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::SET,
        2 => vk::LogicOp::COPY,
        3 => vk::LogicOp::COPY_INVERTED,
        4 => vk::LogicOp::NO_OP,
        5 => vk::LogicOp::INVERT,
        6 => vk::LogicOp::AND,
        7 => vk::LogicOp::NAND,
        8 => vk::LogicOp::OR,
        9 => vk::LogicOp::NOR,
        10 => vk::LogicOp::XOR,
        11 => vk::LogicOp::EQUIVALENT,
        12 => vk::LogicOp::AND_REVERSE,
        13 => vk::LogicOp::AND_INVERTED,
        14 => vk::LogicOp::OR_REVERSE,
        15 => vk::LogicOp::OR_INVERTED,
        _ => vk::LogicOp::COPY,
    }
}

/// Maps a D3D12 `D3D12_COMPARISON_FUNC` enum (`1..=8`) to `vk::CompareOp`.
#[inline]
pub const fn map_d3d12_compare_op(raw: u32) -> vk::CompareOp {
    match raw {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::ALWAYS,
    }
}

/// Maps a D3D12 `D3D12_STENCIL_OP` enum (`1..=8`) to `vk::StencilOp`.
#[inline]
pub const fn map_d3d12_stencil_op(raw: u32) -> vk::StencilOp {
    match raw {
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

/// Maps a D3D12 `D3D12_FILL_MODE` (`2=WIREFRAME`, `3=SOLID`) to `vk::PolygonMode`.
#[inline]
pub const fn map_d3d12_fill_mode(raw: u32) -> vk::PolygonMode {
    match raw {
        2 => vk::PolygonMode::LINE,
        _ => vk::PolygonMode::FILL,
    }
}

/// Maps a D3D12 `D3D12_CULL_MODE` (`1=NONE`, `2=FRONT`, `3=BACK`) to `vk::CullModeFlags`.
#[inline]
pub const fn map_d3d12_cull_mode(raw: u32) -> vk::CullModeFlags {
    match raw {
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => vk::CullModeFlags::NONE,
    }
}

/// Maps a D3D12 `D3D12_PRIMITIVE_TOPOLOGY_TYPE` (including Xbox `19=RECTLIST`) to
/// [`PrimitiveTopologyKind`].
#[inline]
pub const fn map_d3d12_topology_type(raw: u32) -> PrimitiveTopologyKind {
    match raw {
        1 => PrimitiveTopologyKind::PointList,
        2 => PrimitiveTopologyKind::LineList,
        19 => PrimitiveTopologyKind::RectList,
        _ => PrimitiveTopologyKind::TriangleList,
    }
}

/// Maps a D3D12 MSAA sample count (`1, 2, 4, 8, 16`) to `vk::SampleCountFlags`.
#[inline]
pub const fn map_d3d12_sample_count(count: u32) -> vk::SampleCountFlags {
    match count {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// Builds a [`ColorBlendAttachment`] from raw D3D12 `D3D12_RENDER_TARGET_BLEND_DESC` fields.
#[allow(clippy::too_many_arguments)]
pub fn build_d3d12_blend_attachment(
    blend_enable: bool,
    src_blend: u32,
    dest_blend: u32,
    blend_op: u32,
    src_blend_alpha: u32,
    dest_blend_alpha: u32,
    blend_op_alpha: u32,
    write_mask: u8,
) -> ColorBlendAttachment {
    ColorBlendAttachment {
        blend_enable,
        src_color_blend_factor: map_d3d12_blend_factor(src_blend),
        dst_color_blend_factor: map_d3d12_blend_factor(dest_blend),
        color_blend_op: map_d3d12_blend_op(blend_op),
        src_alpha_blend_factor: map_d3d12_blend_factor(src_blend_alpha),
        dst_alpha_blend_factor: map_d3d12_blend_factor(dest_blend_alpha),
        alpha_blend_op: map_d3d12_blend_op(blend_op_alpha),
        color_write_mask: color_write_mask_from_nibble(write_mask),
    }
}

/// Builds a [`RasterizerState`] from D3D12 `D3D12_RASTERIZER_DESC` / `DESC1` / `DESC2` fields.
#[allow(clippy::too_many_arguments)]
pub fn build_d3d12_rasterizer_state(
    fill_mode: u32,
    cull_mode: u32,
    front_counter_clockwise: bool,
    depth_bias: f32,
    depth_bias_clamp: f32,
    slope_scaled_depth_bias: f32,
    depth_clip_enable: bool,
    conservative_raster: u32,
) -> RasterizerState {
    let finite_bias = if depth_bias.is_finite() { depth_bias } else { 0.0 };
    let finite_clamp = if depth_bias_clamp.is_finite() {
        depth_bias_clamp
    } else {
        0.0
    };
    let finite_slope = if slope_scaled_depth_bias.is_finite() {
        slope_scaled_depth_bias
    } else {
        0.0
    };
    let depth_bias_enable = finite_bias != 0.0 || finite_slope != 0.0;
    RasterizerState {
        // D3D12 `DepthClipEnable == FALSE` means depth clamping is enabled in Vulkan.
        depth_clamp_enable: !depth_clip_enable,
        rasterizer_discard_enable: false,
        polygon_mode: map_d3d12_fill_mode(fill_mode),
        cull_mode: map_d3d12_cull_mode(cull_mode),
        // With negative-height viewport Y-flip, screen-space winding matches D3D12 directly.
        front_face: if front_counter_clockwise {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        },
        depth_bias_enable,
        depth_bias_constant_factor: finite_bias,
        depth_bias_clamp: finite_clamp,
        depth_bias_slope_factor: finite_slope,
        conservative_raster_enable: conservative_raster != 0,
    }
}

/// Builds a [`StencilOpState`] from D3D12 `D3D12_DEPTH_STENCILOP_DESC` fields + masks.
pub fn build_d3d12_stencil_face(
    fail_op: u32,
    depth_fail_op: u32,
    pass_op: u32,
    func: u32,
    read_mask: u8,
    write_mask: u8,
) -> StencilOpState {
    StencilOpState {
        fail_op: map_d3d12_stencil_op(fail_op),
        pass_op: map_d3d12_stencil_op(pass_op),
        depth_fail_op: map_d3d12_stencil_op(depth_fail_op),
        compare_op: map_d3d12_compare_op(func),
        compare_mask: u32::from(read_mask),
        write_mask: u32::from(write_mask),
        reference: 0,
    }
}

/// Maps a DXGI DSV format into `(depth_format, stencil_format)` Vulkan attachment formats.
pub const fn map_d3d12_dsv_format(dsv_dxgi: u32) -> (vk::Format, vk::Format) {
    match dsv_dxgi {
        19 | 20 => (vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT),
        39 | 40 => (vk::Format::D32_SFLOAT, vk::Format::UNDEFINED),
        44 | 45 => (vk::Format::D24_UNORM_S8_UINT, vk::Format::D24_UNORM_S8_UINT),
        53 | 55 => (vk::Format::D16_UNORM, vk::Format::UNDEFINED),
        118 => (vk::Format::D16_UNORM_S8_UINT, vk::Format::D16_UNORM_S8_UINT),
        _ => (vk::Format::UNDEFINED, vk::Format::UNDEFINED),
    }
}

/// Decodes D3D12 `NumRenderTargets`, `RTVFormats[8]`, and `DSVFormat` into [`RenderingFormats`].
pub fn build_d3d12_rendering_formats(
    num_render_targets: u32,
    rtv_formats: &[u32; 8],
    dsv_format: u32,
) -> RenderingFormats {
    let mut rendering = RenderingFormats::default();
    let count = (num_render_targets as usize).min(8);
    for &dxgi in &rtv_formats[..count] {
        rendering.color_formats.push(dxgi_format_to_vk(dxgi));
    }
    let (depth_fmt, stencil_fmt) = map_d3d12_dsv_format(dsv_format);
    rendering.depth_format = depth_fmt;
    rendering.stencil_format = stencil_fmt;
    rendering
}

/// Raw vertex input element metadata extracted from `D3D12_INPUT_ELEMENT_DESC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawD3d12InputElement {
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

fn dxgi_vertex_format_byte_size(dxgi: u32) -> u32 {
    match dxgi {
        2..=4 => 16,
        6..=8 => 12,
        10..=14 | 16..=18 => 8,
        24..=32 | 34..=38 | 41..=43 | 87..=93 => 4,
        49..=52 | 54..=59 | 85 | 86 | 115 => 2,
        61..=65 => 1,
        _ => 16,
    }
}

/// Builds a [`VertexInputDesc`] (including `binding_divisors` for `InstanceDataStepRate != 1`)
/// from decoded D3D12 input elements.
pub fn build_d3d12_vertex_input(elements: &[RawD3d12InputElement]) -> VertexInputDesc {
    let mut vi = VertexInputDesc::default();
    let mut slot_offsets = [0u32; 32];
    let mut seen_slots = [false; 32];
    for (idx, el) in elements.iter().take(32).enumerate() {
        let slot = el.input_slot as usize;
        if slot >= 32 {
            continue;
        }
        let fmt = dxgi_format_to_vk(el.dxgi_format);
        let vk_fmt = if fmt == vk::Format::UNDEFINED {
            vk::Format::R32G32B32A32_SFLOAT
        } else {
            fmt
        };
        let byte_size = dxgi_vertex_format_byte_size(el.dxgi_format);
        let offset = if el.aligned_byte_offset == u32::MAX {
            slot_offsets[slot]
        } else {
            el.aligned_byte_offset
        };
        slot_offsets[slot] = offset.saturating_add(byte_size);
        if !seen_slots[slot] {
            seen_slots[slot] = true;
            let is_instance = el.input_slot_class == 1;
            vi.bindings.push(vk::VertexInputBindingDescription {
                binding: el.input_slot,
                stride: 0,
                input_rate: if is_instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                },
            });
            if is_instance && el.instance_data_step_rate != 1 {
                vi.binding_divisors
                    .push(vk::VertexInputBindingDivisorDescriptionKHR {
                        binding: el.input_slot,
                        divisor: el.instance_data_step_rate,
                    });
            }
        }
        vi.attributes.push(vk::VertexInputAttributeDescription {
            location: idx as u32,
            binding: el.input_slot,
            format: vk_fmt,
            offset,
        });
    }
    vi.bindings.sort_by_key(|b| b.binding);
    vi.binding_divisors.sort_by_key(|d| d.binding);
    vi
}

impl GraphicsPsoDesc {
    /// Applies decoded D3D12 [`GraphicsFixedState`] (`CreateGraphicsPipelineState` /
    /// `CreatePipelineState` stream) to this graphics PSO descriptor.
    pub fn apply_fixed_state(&mut self, state: &GraphicsFixedState) {
        self.rendering = state.rendering.clone();
        self.topology = state.topology;
        self.primitive_restart_enable = state.primitive_restart_enable;
        self.sample_count = state.sample_count;
        self.sample_mask = if state.sample_mask == 0 {
            u32::MAX
        } else {
            state.sample_mask
        };
        self.vertex_input = state.vertex_input.clone();
        self.rasterizer = state.rasterizer;
        self.depth_stencil = state.depth_stencil;
        self.apply_blend_spec(&state.blend);
        self.recompute_side_effects();
    }

    /// Applies a [`BlendStateSpec`] across all active color attachments, broadcasting slot 0
    /// when `independent_blend_enable` is `false` and disabling blending on integer formats.
    pub fn apply_blend_spec(&mut self, blend: &BlendStateSpec) {
        self.alpha_to_coverage_enable = blend.alpha_to_coverage_enable;
        self.logic_op_enable = blend.logic_op_enable;
        self.logic_op = blend.logic_op;
        let rt_count = self.rendering.color_formats.len();
        let mut out = SmallVec::with_capacity(rt_count);
        for (idx, &fmt) in self.rendering.color_formats.iter().enumerate() {
            let src_idx = if blend.independent_blend_enable {
                idx.min(7)
            } else {
                0
            };
            let mut att = blend.attachments[src_idx];
            if is_integer_vk_format(fmt) {
                att.blend_enable = false;
            }
            out.push(att);
        }
        self.blend_attachments = out;
    }

    /// Applies one Xbox `CreateDerivedPipelineState` (slot 55) override record in place.
    pub fn apply_derived_override(&mut self, ov: &DerivedPsoOverride) {
        match ov {
            DerivedPsoOverride::DepthStencil(ds) => {
                // Preserve base PSO's `depth_bounds_test_enable` (matches `d3d12_xs_pso_stream.cpp`).
                let keep_bounds = self.depth_stencil.depth_bounds_test_enable;
                self.depth_stencil = DepthStencilState {
                    depth_test_enable: ds.depth_test_enable,
                    depth_write_enable: ds.depth_write_enable,
                    depth_compare_op: ds.depth_compare_op,
                    depth_bounds_test_enable: keep_bounds,
                    stencil_test_enable: ds.stencil_test_enable,
                    front: ds.front,
                    back: ds.back,
                };
            }
            DerivedPsoOverride::Rasterizer(rast) => {
                self.rasterizer = *rast;
            }
            DerivedPsoOverride::Blend(blend) => {
                self.apply_blend_spec(blend);
            }
            DerivedPsoOverride::SampleMask(mask) => {
                self.sample_mask = if *mask == 0 { u32::MAX } else { *mask };
            }
            DerivedPsoOverride::StencilMasks {
                read_mask,
                write_mask,
            } => {
                self.depth_stencil.front.compare_mask = u32::from(*read_mask);
                self.depth_stencil.front.write_mask = u32::from(*write_mask);
                self.depth_stencil.back.compare_mask = u32::from(*read_mask);
                self.depth_stencil.back.write_mask = u32::from(*write_mask);
            }
        }
        self.recompute_side_effects();
    }
}

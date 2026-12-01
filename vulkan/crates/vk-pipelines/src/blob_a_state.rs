//! Xbox native PSO State Blob A (`vk-rdna-decode::blob_a`) -> Vulkan state translation.

use ash::vk;
use smallvec::SmallVec;
use vk_rdna_decode::blob_a::{
    BlendRegisters, DepthRasterRegisters, decode_blob_a_blend, decode_blob_a_depth_raster,
    decode_blob_a_ps_input_addr,
};
use vk_rdna_decode::{BlobBState, ComponentType};

use crate::pso::{
    ColorBlendAttachment, DepthStencilState, PrimitiveTopologyKind, RasterizerState,
    RenderingFormats, StencilOpState, VertexInputDesc,
};

/// Decoded Xbox native PSO State Blob A registers (`vk-rdna-decode::blob_a`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlobAPsoState {
    pub blend: Option<BlendRegisters>,
    pub depth_raster: Option<DepthRasterRegisters>,
    /// Pixel-shader `SPI_PS_INPUT_ADDR` register (`+0x58` VS / `+0xAC` MS) controlling VGPR
    /// delivery order (`PERSP_*`, `LINEAR_*`, `POS_X/Y/Z/W`, `FRONT_FACE`, `ANCILLARY`,
    /// `SAMPLE_COVERAGE`, `POS_FIXED_PT`).
    pub spi_ps_input_addr: Option<u32>,
}

impl BlobAPsoState {
    /// Decodes State Blob A (`380..=420` B VS or `464..=520` B MS) via `vk-rdna-decode::blob_a`.
    pub fn from_raw_blob_a(blob: &[u8]) -> Option<Self> {
        let blend = decode_blob_a_blend(blob);
        let depth_raster = decode_blob_a_depth_raster(blob);
        let spi_ps_input_addr = decode_blob_a_ps_input_addr(blob);
        if blend.is_none() && depth_raster.is_none() && spi_ps_input_addr.is_none() {
            return None;
        }
        Some(Self {
            blend,
            depth_raster,
            spi_ps_input_addr,
        })
    }

    /// Constructs from pre-decoded register structs.
    pub const fn from_registers(
        blend: Option<BlendRegisters>,
        depth_raster: Option<DepthRasterRegisters>,
    ) -> Self {
        Self {
            blend,
            depth_raster,
            spi_ps_input_addr: None,
        }
    }

    /// Translates `BlendRegisters` (applying `effective_mask` = `target_mask`!) into Vulkan color
    /// blend attachment states for `color_formats`.
    pub fn to_color_blend_attachments(
        &self,
        color_formats: &[vk::Format],
    ) -> SmallVec<[ColorBlendAttachment; 8]> {
        let mut out = SmallVec::with_capacity(color_formats.len());
        let Some(reg) = self.blend else {
            for _ in color_formats {
                out.push(ColorBlendAttachment::default());
            }
            return out;
        };
        for (i, &fmt) in color_formats.iter().enumerate() {
            let nibble = reg.mrt_write_mask(i as u8);
            let write_mask = color_write_mask_from_nibble(nibble);
            let cb_word = if i < 8 { reg.blend[i] } else { 0 };
            let mut att = decode_cb_blend_word(cb_word, write_mask);
            if is_integer_vk_format(fmt) {
                att.blend_enable = false;
            }
            out.push(att);
        }
        out
    }

    /// Translates `DepthRasterRegisters` into `(RasterizerState, DepthStencilState)`.
    pub fn to_raster_and_depth_stencil(&self) -> (RasterizerState, DepthStencilState) {
        let Some(dr) = self.depth_raster else {
            return (RasterizerState::default(), DepthStencilState::default());
        };
        let mut rast = RasterizerState::default();
        let clip = dr.clip_cntl;
        let mode = dr.mode_cntl;
        rast.depth_clamp_enable = ((clip >> 26) & 1) != 0 && ((clip >> 27) & 1) != 0;
        rast.cull_mode = match mode & 3 {
            1 => vk::CullModeFlags::FRONT,
            2 => vk::CullModeFlags::BACK,
            3 => vk::CullModeFlags::FRONT_AND_BACK,
            _ => vk::CullModeFlags::NONE,
        };
        rast.front_face = if ((mode >> 2) & 1) != 0 {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
        };
        if ((mode >> 11) & 3) != 0 {
            let clamp_f = f32::from_bits(dr.poly_offset_clamp);
            let scale_f = f32::from_bits(dr.poly_offset_scale);
            let offset_f = f32::from_bits(dr.poly_offset_offset);
            if clamp_f.is_finite() && scale_f.is_finite() && offset_f.is_finite() {
                rast.depth_bias_enable = true;
                rast.depth_bias_constant_factor = offset_f;
                rast.depth_bias_clamp = clamp_f;
                rast.depth_bias_slope_factor = scale_f / 16.0;
            }
        }

        let d = dr.depth_control;
        let mut ds = DepthStencilState {
            depth_test_enable: ((d >> 1) & 1) != 0,
            depth_write_enable: ((d >> 2) & 1) != 0,
            depth_compare_op: rdna_compare_op((d >> 4) & 7),
            depth_bounds_test_enable: ((d >> 3) & 1) != 0,
            stencil_test_enable: (d & 1) != 0,
            front: StencilOpState::default(),
            back: StencilOpState::default(),
        };
        if ds.stencil_test_enable {
            let two_sided = ((d >> 7) & 1) != 0;
            let read_mask = (dr.stencil_ref_mask >> 8) & 0xFF;
            let write_mask = (dr.stencil_ref_mask >> 16) & 0xFF;
            let front = decode_stencil_face(dr.stencil_control, (d >> 8) & 7, read_mask, write_mask);
            let back = if two_sided {
                let bf_read = (dr.stencil_ref_mask_bf >> 8) & 0xFF;
                let bf_write = (dr.stencil_ref_mask_bf >> 16) & 0xFF;
                decode_stencil_face(dr.stencil_control >> 12, (d >> 20) & 7, bf_read, bf_write)
            } else {
                front
            };
            ds.front = front;
            ds.back = back;
        }
        (rast, ds)
    }
}

/// Converts a 4-bit RGBA nibble (`R=1, G=2, B=4, A=8`) into `vk::ColorComponentFlags`.
#[inline]
pub fn color_write_mask_from_nibble(nibble: u8) -> vk::ColorComponentFlags {
    let mut flags = vk::ColorComponentFlags::empty();
    if (nibble & 0x1) != 0 {
        flags |= vk::ColorComponentFlags::R;
    }
    if (nibble & 0x2) != 0 {
        flags |= vk::ColorComponentFlags::G;
    }
    if (nibble & 0x4) != 0 {
        flags |= vk::ColorComponentFlags::B;
    }
    if (nibble & 0x8) != 0 {
        flags |= vk::ColorComponentFlags::A;
    }
    flags
}

/// Returns `true` if `fmt` is an unsigned-integer (`*_UINT`) color attachment format.
pub fn is_uint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_UINT
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8B8_UINT
            | vk::Format::B8G8R8_UINT
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::B8G8R8A8_UINT
            | vk::Format::A8B8G8R8_UINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::R16_UINT
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16B16_UINT
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R32_UINT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R64_UINT
            | vk::Format::R64G64_UINT
            | vk::Format::R64G64B64_UINT
            | vk::Format::R64G64B64A64_UINT
    )
}

/// Returns `true` if `fmt` is a signed-integer (`*_SINT`) color attachment format.
pub fn is_sint_vk_format(fmt: vk::Format) -> bool {
    matches!(
        fmt,
        vk::Format::R8_SINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8_SINT
            | vk::Format::B8G8R8_SINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::B8G8R8A8_SINT
            | vk::Format::A8B8G8R8_SINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
            | vk::Format::A2B10G10R10_SINT_PACK32
            | vk::Format::R16_SINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16B16_SINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32_SINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R64_SINT
            | vk::Format::R64G64_SINT
            | vk::Format::R64G64B64_SINT
            | vk::Format::R64G64B64A64_SINT
    )
}

/// Returns `true` if `fmt` is an integer color attachment format (blending forbidden by Vulkan spec).
pub fn is_integer_vk_format(fmt: vk::Format) -> bool {
    is_uint_vk_format(fmt) || is_sint_vk_format(fmt)
}

/// Computes `(uint_mrt_mask, sint_mrt_mask)` bitmasks across up to 8 color attachment formats
/// (`bit i == 1` when MRT `i` has a `*_UINT` or `*_SINT` format respectively).
pub fn compute_mrt_int_masks(color_formats: &[vk::Format]) -> (u8, u8) {
    let mut uint_mask = 0u8;
    let mut sint_mask = 0u8;
    for (idx, &fmt) in color_formats.iter().take(8).enumerate() {
        if is_uint_vk_format(fmt) {
            uint_mask |= 1u8 << idx;
        } else if is_sint_vk_format(fmt) {
            sint_mask |= 1u8 << idx;
        }
    }
    (uint_mask, sint_mask)
}

fn rdna_blend_factor(f: u32, alpha: bool) -> vk::BlendFactor {
    let f = if alpha {
        match f {
            2 => 4,
            3 => 5,
            8 => 6,
            9 => 7,
            15 => 17,
            16 => 18,
            other => other,
        }
    } else {
        f
    };
    match f {
        0 => vk::BlendFactor::ZERO,
        1 => vk::BlendFactor::ONE,
        2 => vk::BlendFactor::SRC_COLOR,
        3 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        4 => vk::BlendFactor::SRC_ALPHA,
        5 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        6 => vk::BlendFactor::DST_ALPHA,
        7 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        8 => vk::BlendFactor::DST_COLOR,
        9 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        10 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        13 => vk::BlendFactor::CONSTANT_COLOR,
        14 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        15 => vk::BlendFactor::SRC1_COLOR,
        16 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        17 => vk::BlendFactor::SRC1_ALPHA,
        18 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        19 => vk::BlendFactor::CONSTANT_ALPHA,
        20 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

fn rdna_blend_op(c: u32) -> vk::BlendOp {
    match c {
        0 => vk::BlendOp::ADD,
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        _ => vk::BlendOp::ADD,
    }
}

fn decode_cb_blend_word(cb_blend: u32, write_mask: vk::ColorComponentFlags) -> ColorBlendAttachment {
    let enable = ((cb_blend >> 30) & 1) != 0;
    if !enable {
        return ColorBlendAttachment {
            blend_enable: false,
            color_write_mask: write_mask,
            ..ColorBlendAttachment::default()
        };
    }
    let separate = ((cb_blend >> 29) & 1) != 0;
    let cs = cb_blend & 31;
    let cf = (cb_blend >> 5) & 7;
    let cd = (cb_blend >> 8) & 31;
    let (as_, af, ad) = if separate {
        ((cb_blend >> 16) & 31, (cb_blend >> 21) & 7, (cb_blend >> 24) & 31)
    } else {
        (cs, cf, cd)
    };
    ColorBlendAttachment {
        blend_enable: true,
        src_color_blend_factor: rdna_blend_factor(cs, false),
        dst_color_blend_factor: rdna_blend_factor(cd, false),
        color_blend_op: rdna_blend_op(cf),
        src_alpha_blend_factor: rdna_blend_factor(as_, true),
        dst_alpha_blend_factor: rdna_blend_factor(ad, true),
        alpha_blend_op: rdna_blend_op(af),
        color_write_mask: write_mask,
    }
}

fn rdna_compare_op(c: u32) -> vk::CompareOp {
    match c & 7 {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

fn rdna_stencil_op(op_code: u32) -> vk::StencilOp {
    match op_code & 15 {
        0 => vk::StencilOp::KEEP,
        1 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        5 => vk::StencilOp::INCREMENT_AND_CLAMP,
        6 => vk::StencilOp::DECREMENT_AND_CLAMP,
        7 => vk::StencilOp::INVERT,
        8 => vk::StencilOp::INCREMENT_AND_WRAP,
        9 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

fn decode_stencil_face(ops: u32, func: u32, compare_mask: u32, write_mask: u32) -> StencilOpState {
    StencilOpState {
        fail_op: rdna_stencil_op(ops & 15),
        pass_op: rdna_stencil_op((ops >> 4) & 15),
        depth_fail_op: rdna_stencil_op((ops >> 8) & 15),
        compare_op: rdna_compare_op(func),
        compare_mask,
        write_mask,
        reference: 0,
    }
}

/// Maps standard DXGI render-target, depth-stencil, and vertex-attribute formats to `vk::Format`.
pub fn dxgi_format_to_vk(dxgi: u32) -> vk::Format {
    match dxgi {
        0 => vk::Format::UNDEFINED,
        2 => vk::Format::R32G32B32A32_SFLOAT,
        3 => vk::Format::R32G32B32A32_UINT,
        4 => vk::Format::R32G32B32A32_SINT,
        6 => vk::Format::R32G32B32_SFLOAT,
        7 => vk::Format::R32G32B32_UINT,
        8 => vk::Format::R32G32B32_SINT,
        10 => vk::Format::R16G16B16A16_SFLOAT,
        11 => vk::Format::R16G16B16A16_UNORM,
        12 => vk::Format::R16G16B16A16_UINT,
        13 => vk::Format::R16G16B16A16_SNORM,
        14 => vk::Format::R16G16B16A16_SINT,
        16 => vk::Format::R32G32_SFLOAT,
        17 => vk::Format::R32G32_UINT,
        18 => vk::Format::R32G32_SINT,
        20 => vk::Format::D32_SFLOAT_S8_UINT,
        24 => vk::Format::A2B10G10R10_UNORM_PACK32,
        25 => vk::Format::A2B10G10R10_UINT_PACK32,
        26 => vk::Format::B10G11R11_UFLOAT_PACK32,
        28 => vk::Format::R8G8B8A8_UNORM,
        29 => vk::Format::R8G8B8A8_SRGB,
        30 => vk::Format::R8G8B8A8_UINT,
        31 => vk::Format::R8G8B8A8_SNORM,
        32 => vk::Format::R8G8B8A8_SINT,
        34 => vk::Format::R16G16_SFLOAT,
        35 => vk::Format::R16G16_UNORM,
        36 => vk::Format::R16G16_UINT,
        37 => vk::Format::R16G16_SNORM,
        38 => vk::Format::R16G16_SINT,
        40 => vk::Format::D32_SFLOAT,
        41 => vk::Format::R32_SFLOAT,
        42 => vk::Format::R32_UINT,
        43 => vk::Format::R32_SINT,
        45 => vk::Format::D24_UNORM_S8_UINT,
        49 => vk::Format::R8G8_UNORM,
        50 => vk::Format::R8G8_UINT,
        51 => vk::Format::R8G8_SNORM,
        52 => vk::Format::R8G8_SINT,
        54 => vk::Format::R16_SFLOAT,
        55 => vk::Format::D16_UNORM,
        56 => vk::Format::R16_UNORM,
        57 => vk::Format::R16_UINT,
        58 => vk::Format::R16_SNORM,
        59 => vk::Format::R16_SINT,
        61 => vk::Format::R8_UNORM,
        62 => vk::Format::R8_UINT,
        63 => vk::Format::R8_SNORM,
        64 => vk::Format::R8_SINT,
        65 => vk::Format::A8_UNORM_KHR,
        85 => vk::Format::R5G6B5_UNORM_PACK16,
        86 => vk::Format::A1R5G5B5_UNORM_PACK16,
        87 | 88 => vk::Format::B8G8R8A8_UNORM,
        91 | 93 => vk::Format::B8G8R8A8_SRGB,
        115 => vk::Format::A4R4G4B4_UNORM_PACK16,
        118 => vk::Format::D16_UNORM_S8_UINT,
        _ => vk::Format::UNDEFINED,
    }
}

/// Returns the byte width of a vertex attribute DXGI format (for `D3D12_APPEND_ALIGNED_ELEMENT`).
fn dxgi_format_byte_size(dxgi: u32) -> u32 {
    match dxgi {
        2..=4 => 16,
        6..=8 => 12,
        10..=14 | 16..=18 => 8,
        24..=32 | 34..=38 | 41..=43 | 87..=93 => 4,
        49..=52 | 54..=59 | 85 | 86 | 115 => 2,
        61..=64 => 1,
        _ => 16,
    }
}

/// Maps a DXGI vertex-attribute format to its SPIR-V / DXBC [`ComponentType`].
pub fn dxgi_format_component_type(dxgi: u32) -> ComponentType {
    match dxgi {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => ComponentType::Uint,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => ComponentType::Sint,
        _ => ComponentType::Float,
    }
}

/// Decodes State Blob B into Vulkan rendering formats, topology, sample count, and vertex input.
pub fn decode_blob_b_to_vk(
    blob_b: &BlobBState,
) -> (
    RenderingFormats,
    PrimitiveTopologyKind,
    vk::SampleCountFlags,
    VertexInputDesc,
) {
    let mut rendering = RenderingFormats::default();
    let rt_count = usize::from(blob_b.rt_count).min(8);
    for &dxgi in &blob_b.rtv_formats[..rt_count] {
        rendering.color_formats.push(dxgi_format_to_vk(u32::from(dxgi)));
    }
    let dsv = u32::from(blob_b.dsv_format);
    let (depth_fmt, stencil_fmt) = match dsv {
        20 => (vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT),
        40 => (vk::Format::D32_SFLOAT, vk::Format::UNDEFINED),
        45 => (vk::Format::D24_UNORM_S8_UINT, vk::Format::D24_UNORM_S8_UINT),
        55 => (vk::Format::D16_UNORM, vk::Format::UNDEFINED),
        118 => (vk::Format::D16_UNORM_S8_UINT, vk::Format::D16_UNORM_S8_UINT),
        _ => (vk::Format::UNDEFINED, vk::Format::UNDEFINED),
    };
    rendering.depth_format = depth_fmt;
    rendering.stencil_format = stencil_fmt;

    let topology = match blob_b.topology_type {
        1 => PrimitiveTopologyKind::PointList,
        2 => PrimitiveTopologyKind::LineList,
        19 => PrimitiveTopologyKind::RectList,
        _ => PrimitiveTopologyKind::TriangleList,
    };
    let samples = match blob_b.sample_count {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        _ => vk::SampleCountFlags::TYPE_1,
    };

    let mut vertex_input = VertexInputDesc::default();
    let mut slot_offsets = [0u32; 32];
    let mut seen_slots = [false; 32];
    for (idx, el) in blob_b.elements.iter().enumerate() {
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
        let byte_size = dxgi_format_byte_size(el.dxgi_format);
        let offset = if el.aligned_byte_offset == u32::MAX {
            slot_offsets[slot]
        } else {
            el.aligned_byte_offset
        };
        slot_offsets[slot] = offset.saturating_add(byte_size);
        if !seen_slots[slot] {
            seen_slots[slot] = true;
            let is_instance = el.classification == 1;
            vertex_input.bindings.push(vk::VertexInputBindingDescription {
                binding: el.input_slot,
                stride: 0, // Runtime stride supplied via `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`
                input_rate: if is_instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                },
            });
            if is_instance && el.step_rate != 1 {
                vertex_input.binding_divisors.push(
                    vk::VertexInputBindingDivisorDescriptionKHR {
                        binding: el.input_slot,
                        divisor: el.step_rate,
                    },
                );
            }
        }
        vertex_input.attributes.push(vk::VertexInputAttributeDescription {
            location: idx as u32,
            binding: el.input_slot,
            format: vk_fmt,
            offset,
        });
    }
    vertex_input.bindings.sort_by_key(|b| b.binding);

    (rendering, topology, samples, vertex_input)
}

//! GFX10/RDNA2 `V#` / `T#` / `S#` hardware descriptor encoders for `DeviceX` descriptor creation.

use vk_textures::Gfx10ImageType;

use crate::types::D3d12SamplerDesc;

/// Maps common DXGI formats to canonical 9-bit GFX10 T# format codes matching
/// `vk_textures::gfx10_to_vk_format`.
pub(crate) const fn dxgi_to_gfx10_format(dxgi: u32) -> u32 {
    match dxgi {
        61 => 1,         // R8_UNORM
        63 => 2,         // R8_SNORM
        62 => 5,         // R8_UINT
        64 => 6,         // R8_SINT
        56 => 7,         // R16_UNORM
        58 => 8,         // R16_SNORM
        57 => 11,        // R16_UINT
        59 => 12,        // R16_SINT
        54 => 13,        // R16_FLOAT
        49 => 14,        // R8G8_UNORM
        51 => 15,        // R8G8_SNORM
        50 => 18,        // R8G8_UINT
        52 => 19,        // R8G8_SINT
        42 => 20,        // R32_UINT
        43 => 21,        // R32_SINT
        41 | 40 => 22,   // R32_FLOAT / D32_FLOAT
        35 => 23,        // R16G16_UNORM
        37 => 24,        // R16G16_SNORM
        36 => 27,        // R16G16_UINT
        38 => 28,        // R16G16_SINT
        34 => 29,        // R16G16_FLOAT
        26 => 36,        // R11G11B10_FLOAT
        24 => 50,        // R10G10B10A2_UNORM
        25 => 54,        // R10G10B10A2_UINT
        28 | 87 => 56,   // R8G8B8A8_UNORM / B8G8R8A8_UNORM
        31 => 57,        // R8G8B8A8_SNORM
        30 => 60,        // R8G8B8A8_UINT
        32 => 61,        // R8G8B8A8_SINT
        17 => 62,        // R32G32_UINT
        18 => 63,        // R32G32_SINT
        16 => 64,        // R32G32_FLOAT
        11 => 65,        // R16G16B16A16_UNORM
        13 => 66,        // R16G16B16A16_SNORM
        12 => 69,        // R16G16B16A16_UINT
        14 => 70,        // R16G16B16A16_SINT
        10 => 71,        // R16G16B16A16_FLOAT
        7 => 72,         // R32G32B32_UINT
        8 => 73,         // R32G32B32_SINT
        6 => 74,         // R32G32B32_FLOAT
        3 => 75,         // R32G32B32A32_UINT
        4 => 76,         // R32G32B32A32_SINT
        2 => 77,         // R32G32B32A32_FLOAT
        29 | 91 => 130,  // R8G8B8A8_UNORM_SRGB / B8G8R8A8_UNORM_SRGB
        67 => 132,       // R9G9B9E5_SHAREDEXP
        85 => 133,       // B5G6R5_UNORM
        86 => 134,       // B5G5R5A1_UNORM
        45 => 141,       // D24_UNORM_S8_UINT
        20 => 146,       // D32_FLOAT_S8X24_UINT
        71 => 169,       // BC1_UNORM
        72 => 170,       // BC1_UNORM_SRGB
        74 => 171,       // BC2_UNORM
        75 => 172,       // BC2_UNORM_SRGB
        77 => 173,       // BC3_UNORM
        78 => 174,       // BC3_UNORM_SRGB
        80 => 175,       // BC4_UNORM
        81 => 176,       // BC4_SNORM
        83 => 177,       // BC5_UNORM
        84 => 178,       // BC5_SNORM
        95 => 179,       // BC6H_UF16
        96 => 180,       // BC6H_SF16
        98 => 181,       // BC7_UNORM
        99 => 182,       // BC7_UNORM_SRGB
        _ => 56,         // Fallback: R8G8B8A8_UNORM
    }
}

/// Encodes a 4-dword GFX10 buffer descriptor (`V#`) padded to the 32-byte console CBV/SRV/UAV slot.
pub(crate) fn encode_vsharp(base_va: u64, num_bytes: u32, stride_bytes: u32) -> [u32; 8] {
    let w0 = (base_va & 0xFFFF_FFFF) as u32;
    let w1 = (((base_va >> 32) as u32) & 0xFFFF) | ((stride_bytes & 0x3FFF) << 16);
    let w2 = num_bytes;
    // DST_SEL = XYZW (4,5,6,7), FORMAT = 32_32_32_32_FLOAT (4), OOB_SELECT = 3.
    let w3 = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (4 << 12) | (0x3 << 28);
    [w0, w1, w2, w3, 0, 0, 0, 0]
}

/// Maps a 3-bit D3D12 `D3D12_SHADER_COMPONENT_MAPPING` entry (`0..=5`) to GFX10 `DST_SEL`.
const fn map_d3d12_component_sel(sel: u32, fallback: u32) -> u32 {
    match sel & 0x7 {
        0 => 4, // FROM_MEMORY_COMPONENT_0 -> SEL_X
        1 => 5, // FROM_MEMORY_COMPONENT_1 -> SEL_Y
        2 => 6, // FROM_MEMORY_COMPONENT_2 -> SEL_Z
        3 => 7, // FROM_MEMORY_COMPONENT_3 -> SEL_W
        4 => 0, // FORCE_VALUE_0 -> SEL_ZERO
        5 => 1, // FORCE_VALUE_1 -> SEL_ONE
        _ => fallback,
    }
}

/// Encodes an 8-dword GFX10 image descriptor (`T#`) matching `vk_textures::DecodedTsharp::decode`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tsharp(
    base_va: u64,
    dxgi_format: u32,
    image_type: Gfx10ImageType,
    width: u32,
    height: u32,
    depth: u32,
    first_mip: u32,
    mip_count: u32,
    resource_mips: u32,
    first_layer: u32,
    layer_count: u32,
    samples: u32,
    component_mapping: u32,
) -> [u32; 8] {
    let addr256 = base_va >> 8;
    let w0 = (addr256 & 0xFFFF_FFFF) as u32;
    let gfx10_fmt = dxgi_to_gfx10_format(dxgi_format);
    let w_m1 = width.clamp(1, 16_384) - 1;
    let h_m1 = height.clamp(1, 16_384) - 1;
    let w1 = (((addr256 >> 32) as u32) & 0xFF)
        | ((gfx10_fmt & 0x1FF) << 20)
        | ((w_m1 & 0x3) << 30);
    let w2 = ((w_m1 >> 2) & 0xFFF) | ((h_m1 & 0x3FFF) << 14);

    let (sx, sy, sz, sw) = if component_mapping == 0 {
        (4u32, 5u32, 6u32, 7u32)
    } else {
        (
            map_d3d12_component_sel(component_mapping, 4),
            map_d3d12_component_sel(component_mapping >> 3, 5),
            map_d3d12_component_sel(component_mapping >> 6, 6),
            map_d3d12_component_sel(component_mapping >> 9, 7),
        )
    };
    let (base_level, last_level) = if image_type.is_multisampled() {
        (0u32, samples.max(1).trailing_zeros().min(4))
    } else {
        let base = first_mip.min(15);
        let last = base.saturating_add(mip_count.max(1) - 1).min(15);
        (base, last)
    };
    let w3 = sx
        | (sy << 3)
        | (sz << 6)
        | (sw << 9)
        | ((base_level & 0xF) << 12)
        | ((last_level & 0xF) << 16)
        | ((image_type as u32) << 28);

    let (first_slice, last_slice) = match image_type {
        Gfx10ImageType::Image3d => (0u32, depth.clamp(1, 8_192) - 1),
        Gfx10ImageType::Image1d | Gfx10ImageType::Image2d | Gfx10ImageType::Image2dMsaa => (0, 0),
        Gfx10ImageType::Cube => {
            let count = (layer_count.max(6) / 6) * 6;
            (first_layer.min(8_191), first_layer.saturating_add(count - 1).min(8_191))
        }
        Gfx10ImageType::Image1dArray
        | Gfx10ImageType::Image2dArray
        | Gfx10ImageType::Image2dMsaaArray => (
            first_layer.min(8_191),
            first_layer
                .saturating_add(layer_count.max(1) - 1)
                .min(8_191),
        ),
    };
    let w4 = (last_slice & 0x1FFF) | ((first_slice & 0x1FFF) << 16);
    let w5 = (resource_mips.clamp(1, 16) - 1) << 4;
    [w0, w1, w2, w3, w4, w5, 0, 0]
}

/// Encodes a 4-dword GFX10 sampler descriptor (`S#`, 16 bytes).
pub(crate) fn encode_ssharp(desc: &D3d12SamplerDesc) -> [u32; 4] {
    let clamp = |mode: u32| -> u32 {
        match mode {
            1 => 0, // WRAP
            2 => 1, // MIRROR
            3 => 2, // CLAMP
            4 => 6, // BORDER
            5 => 3, // MIRROR_ONCE
            _ => 0,
        }
    };
    let aniso = desc.max_anisotropy.clamp(1, 16).ilog2().min(4);
    let cmp = desc.comparison_func.saturating_sub(1).min(7);
    let w0 = clamp(desc.address_u)
        | (clamp(desc.address_v) << 3)
        | (clamp(desc.address_w) << 6)
        | (aniso << 9)
        | (cmp << 12);
    let min_lod = (desc.min_lod.clamp(0.0, 15.996) * 256.0) as u32;
    let max_lod = (desc.max_lod.clamp(0.0, 15.996) * 256.0) as u32;
    let w1 = (min_lod & 0xFFF) | ((max_lod & 0xFFF) << 12);
    let bias = ((desc.mip_lod_bias.clamp(-16.0, 15.99) * 256.0) as i32 as u32) & 0x3FFF;
    let mag_linear = u32::from((desc.filter & 0x04) != 0);
    let min_linear = u32::from((desc.filter & 0x10) != 0);
    let mip_linear = u32::from((desc.filter & 0x01) != 0);
    let w2 = bias | (mag_linear << 20) | (min_linear << 22) | (mip_linear << 24);
    let uses_border = desc.address_u == 4 || desc.address_v == 4 || desc.address_w == 4;
    let border_tag = if uses_border {
        let mut h = 2_166_136_261u32;
        for c in desc.border_color {
            let bits = if c.is_nan() || c == 0.0 { 0 } else { c.to_bits() };
            h = (h ^ bits).wrapping_mul(16_777_619);
        }
        (h ^ (h >> 16)) & 0x7F_FFFF
    } else {
        0
    };
    let w3 = (desc.filter & 0x1FF) | (border_tag << 9);
    [w0, w1, w2, w3]
}

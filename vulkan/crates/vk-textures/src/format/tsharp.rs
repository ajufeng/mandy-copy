//! GFX10 T# descriptor decoding, dword-6 bindless index word encoding, zombie-T# detection,
//! hardware channel-order swizzle mapping, and GFX10 format code -> Vulkan format lookup
//! (matching `runtime/src/gfx10_descriptors.h`).

use ash::vk;
use vk_backend::ImageDimension;

/// Dword index inside an 8-dword T# carrying the runtime bindless index tag.
pub const TSHARP_INDEX_DWORD: usize = 6;
/// 4-bit tag in `words[6][31:28]` marking a populated bindless index word.
pub const TSHARP_INDEX_TAG: u32 = 0xA;
/// Exclusive upper bound on inline 16-bit bindless slot indices (`65536`).
pub const TSHARP_INDEX_LIMIT: u32 = 0x10000;

const SEL_ZERO: u8 = 0;
const SEL_ONE: u8 = 1;
const SEL_X: u8 = 4;
const SEL_Y: u8 = 5;
const SEL_Z: u8 = 6;
const SEL_W: u8 = 7;

/// Encodes a T# dword 6 bindless index word (`TAG[31:28] | storage_kind[27:23] | sampled_kind[22:16] | index[15:0]`).
///
/// Returns `0` (fallback slot 0) when `index == 0` or `index >= 65536`.
#[inline]
pub const fn tsharp_index_word(index: u32, kind: u32) -> u32 {
    if index == 0 || index >= TSHARP_INDEX_LIMIT {
        return 0;
    }
    (TSHARP_INDEX_TAG << 28) | (((kind >> 8) & 0x1F) << 23) | ((kind & 0x7F) << 16) | index
}

/// Returns `true` if `words[6]` carries the `0xA` bindless index tag.
#[inline]
pub const fn has_tsharp_index(words: &[u32; 8]) -> bool {
    (words[TSHARP_INDEX_DWORD] >> 28) == TSHARP_INDEX_TAG
}

/// Extracts the bindless index from `words` (`0` if untagged or not an image descriptor).
#[inline]
pub const fn tsharp_index_of(words: &[u32; 8]) -> u32 {
    if has_tsharp_index(words) && (words[3] >> 31) != 0 {
        words[TSHARP_INDEX_DWORD] & 0xFFFF
    } else {
        0
    }
}

/// Extracts the descriptor kind bits from `words` (`0` if untagged or not an image descriptor).
#[inline]
pub const fn tsharp_kind_of(words: &[u32; 8]) -> u32 {
    if !has_tsharp_index(words) || (words[3] >> 31) == 0 {
        return 0;
    }
    let w = words[TSHARP_INDEX_DWORD];
    ((w >> 16) & 0x7F) | (((w >> 23) & 0x1F) << 8)
}

/// Strips the runtime dword-6 index tag back to `0` for stable hash-table keying.
#[inline]
pub const fn tsharp_key(mut words: [u32; 8]) -> [u32; 8] {
    if has_tsharp_index(&words) {
        words[TSHARP_INDEX_DWORD] = 0;
    }
    words
}

/// Detects the known zero-offset CPU-window zombie T# pattern (`words[0] == 0 && (words[1] & 0xFF) == 0x10`,
/// plan §3.10 #3).
#[inline]
pub const fn is_zombie_tsharp(words: &[u32; 8]) -> bool {
    words[0] == 0 && (words[1] & 0xFF) == 0x10
}

/// GFX10 `SQ_RSRC_IMG_TYPE` (`WORD3[31:28]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum Gfx10ImageType {
    Image1d = 8,
    Image2d = 9,
    Image3d = 10,
    Cube = 11,
    Image1dArray = 12,
    Image2dArray = 13,
    Image2dMsaa = 14,
    Image2dMsaaArray = 15,
}

impl Gfx10ImageType {
    /// Decodes a 4-bit `WORD3.TYPE` field (`8..=15` are images; `0..=7` are reserved / V#).
    #[inline]
    pub const fn from_raw(v: u32) -> Option<Self> {
        Some(match v {
            8 => Self::Image1d,
            9 => Self::Image2d,
            10 => Self::Image3d,
            11 => Self::Cube,
            12 => Self::Image1dArray,
            13 => Self::Image2dArray,
            14 => Self::Image2dMsaa,
            15 => Self::Image2dMsaaArray,
            _ => return None,
        })
    }

    /// Returns `true` for multisampled image types.
    #[inline]
    pub const fn is_multisampled(self) -> bool {
        matches!(self, Self::Image2dMsaa | Self::Image2dMsaaArray)
    }

    /// Maps to the Set 0 bindless [`ImageDimension`].
    #[inline]
    pub const fn to_bindless_dimension(self) -> ImageDimension {
        match self {
            Self::Image1d => ImageDimension::Dim1d,
            Self::Image2d => ImageDimension::Dim2d,
            Self::Image3d => ImageDimension::Dim3d,
            Self::Cube | Self::Image2dArray => ImageDimension::Dim2dArray,
            Self::Image1dArray => ImageDimension::Dim1dArray,
            Self::Image2dMsaa => ImageDimension::Dim2dMs,
            Self::Image2dMsaaArray => ImageDimension::Dim2dMsArray,
        }
    }

    /// Maps to the Vulkan `VkImageViewType` used by translated shaders (cubes map to 2D array).
    #[inline]
    pub const fn to_vk_view_type(self) -> vk::ImageViewType {
        match self {
            Self::Image1d => vk::ImageViewType::TYPE_1D,
            Self::Image1dArray => vk::ImageViewType::TYPE_1D_ARRAY,
            Self::Image3d => vk::ImageViewType::TYPE_3D,
            Self::Cube | Self::Image2dArray | Self::Image2dMsaaArray => {
                vk::ImageViewType::TYPE_2D_ARRAY
            }
            Self::Image2d | Self::Image2dMsaa => vk::ImageViewType::TYPE_2D,
        }
    }
}

/// Decoded GFX10 T# descriptor fields (`SQ_IMG_RSRC_WORD0..7`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodedTsharp {
    /// Guest VA in bytes (`((word1[7:0] << 32) | word0) << 8`).
    pub address: u64,
    /// 9-bit `GFX10_FORMAT` code (`word1[28:20]`).
    pub gfx10_format: u32,
    /// Image dimension / MSAA type (`word3[31:28]`).
    pub image_type: Gfx10ImageType,
    /// Base mip width (`1..=16384`).
    pub width: u32,
    /// Base mip height (`1..=16384`).
    pub height: u32,
    /// Base mip depth (for 3D) or `1`.
    pub depth: u32,
    /// First array layer (`0` for non-array).
    pub first_layer: u32,
    /// Layer count (`1` for non-array / 3D).
    pub layer_count: u32,
    /// View first mip (`BASE_LEVEL`).
    pub first_mip: u32,
    /// View mip count (`LAST_LEVEL - BASE_LEVEL + 1`).
    pub mip_count: u32,
    /// Whole resource mip count (`MAX_MIP + 1`).
    pub resource_mips: u32,
    /// Sample count (`1` unless MSAA).
    pub samples: u32,
    /// `DST_SEL_X..W` raw 3-bit selectors.
    pub dst_sel: [u8; 4],
    /// Absolute `MIN_LOD` clamp (`4.8` unsigned fixed in `word1[19:8]`).
    pub min_lod: f32,
}

impl DecodedTsharp {
    /// Decodes an 8-dword GFX10 T# descriptor, validating reserved `DST_SEL` values,
    /// mip/layer ordering, and cube face multiples.
    pub fn decode(words: &[u32; 8]) -> Option<Self> {
        let get = |w: u32, lo: u32, bits: u32| (w >> lo) & ((1u32 << bits) - 1);
        let image_type = Gfx10ImageType::from_raw(get(words[3], 28, 4))?;
        let address = ((u64::from(get(words[1], 0, 8)) << 32) | u64::from(words[0])) << 8;
        let min_lod = (get(words[1], 8, 12) as f32) / 256.0;
        let gfx10_format = get(words[1], 20, 9);
        let width = (get(words[1], 30, 2) | (get(words[2], 0, 12) << 2)) + 1;
        let height = get(words[2], 14, 14) + 1;
        let mut dst_sel = [0u8; 4];
        for (i, slot) in dst_sel.iter_mut().enumerate() {
            let s = get(words[3], (i as u32) * 3, 3) as u8;
            if s == 2 || s == 3 {
                return None;
            }
            *slot = s;
        }

        let base_level = get(words[3], 12, 4);
        let last_level = get(words[3], 16, 4);
        let (first_mip, mip_count, resource_mips, samples) = if image_type.is_multisampled() {
            if base_level != 0 || last_level > 4 {
                return None;
            }
            (0, 1, 1, 1u32 << last_level)
        } else {
            if last_level < base_level {
                return None;
            }
            (base_level, last_level - base_level + 1, get(words[5], 4, 4) + 1, 1)
        };

        let last = get(words[4], 0, 13);
        let raw_first_layer = get(words[4], 16, 13);
        let (depth, first_layer, layer_count) = match image_type {
            Gfx10ImageType::Image3d => (last + 1, 0, 1),
            Gfx10ImageType::Image1d
            | Gfx10ImageType::Image2d
            | Gfx10ImageType::Image2dMsaa => (1, 0, 1),
            Gfx10ImageType::Image1dArray
            | Gfx10ImageType::Image2dArray
            | Gfx10ImageType::Image2dMsaaArray
            | Gfx10ImageType::Cube => {
                if last < raw_first_layer {
                    return None;
                }
                let count = last - raw_first_layer + 1;
                if image_type == Gfx10ImageType::Cube && !count.is_multiple_of(6) {
                    return None;
                }
                (1, raw_first_layer, count)
            }
        };

        Some(Self {
            address,
            gfx10_format,
            image_type,
            width,
            height,
            depth,
            first_layer,
            layer_count,
            first_mip,
            mip_count,
            resource_mips,
            samples,
            dst_sel,
            min_lod,
        })
    }

    /// Converts to `vk_memory::TextureShape` for Quirk #5 truncated-T# shape gating.
    #[inline]
    pub const fn to_memory_shape(self) -> vk_memory::TextureShape {
        vk_memory::TextureShape {
            width: self.width,
            height: self.height,
            samples: self.samples as u8,
            mip_levels: self.resource_mips as u8,
            array_layers: self.layer_count as u16,
        }
    }

    /// Maps `DST_SEL_X..W` to Vulkan component swizzles relative to `view_format`'s channel order
    /// (matching `gfx10::vulkan_swizzle(swizzle, view_format)` in `gfx10_descriptors.h`).
    #[inline]
    pub const fn vk_swizzle_for_format(self, view_format: vk::Format) -> [vk::ComponentSwizzle; 4] {
        let channels = format_channels(view_format);
        [
            map_dst_sel_with_channels(self.dst_sel[0], channels),
            map_dst_sel_with_channels(self.dst_sel[1], channels),
            map_dst_sel_with_channels(self.dst_sel[2], channels),
            map_dst_sel_with_channels(self.dst_sel[3], channels),
        ]
    }

    /// Maps `DST_SEL_X..W` for a hardware identity-order RGBA format (`X=R, Y=G, Z=B, W=A`).
    #[inline]
    pub const fn vk_swizzle(self) -> [vk::ComponentSwizzle; 4] {
        self.vk_swizzle_for_format(vk::Format::R8G8B8A8_UNORM)
    }
}

/// Returns the GFX10 hardware channel selectors `[R, G, B, A]` carried by `view_format`
/// (matching `gfx10::format_swizzle` in `runtime/src/gfx10_descriptors.h`).
pub const fn format_channels(view_format: vk::Format) -> [u8; 4] {
    use vk::Format as F;
    const CH_R: [u8; 4] = [SEL_X, SEL_ZERO, SEL_ZERO, SEL_ONE];
    const CH_A: [u8; 4] = [SEL_ZERO, SEL_ZERO, SEL_ZERO, SEL_X];
    const CH_RG: [u8; 4] = [SEL_X, SEL_Y, SEL_ZERO, SEL_ONE];
    const CH_RGB: [u8; 4] = [SEL_X, SEL_Y, SEL_Z, SEL_ONE];
    const CH_RGBA: [u8; 4] = [SEL_X, SEL_Y, SEL_Z, SEL_W];
    const CH_BGR: [u8; 4] = [SEL_Z, SEL_Y, SEL_X, SEL_ONE];
    const CH_BGRA: [u8; 4] = [SEL_Z, SEL_Y, SEL_X, SEL_W];
    const CH_ABGR: [u8; 4] = [SEL_W, SEL_Z, SEL_Y, SEL_X];
    match view_format {
        F::A8_UNORM_KHR => CH_A,
        F::R8_UNORM
        | F::R8_SNORM
        | F::R8_USCALED
        | F::R8_SSCALED
        | F::R8_UINT
        | F::R8_SINT
        | F::R8_SRGB
        | F::S8_UINT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_USCALED
        | F::R16_SSCALED
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::D16_UNORM
        | F::D16_UNORM_S8_UINT
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT
        | F::D32_SFLOAT
        | F::D24_UNORM_S8_UINT
        | F::X8_D24_UNORM_PACK32
        | F::D32_SFLOAT_S8_UINT
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => CH_R,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_USCALED
        | F::R8G8_SSCALED
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R8G8_SRGB
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_USCALED
        | F::R16G16_SSCALED
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK => CH_RG,
        F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::B5G6R5_UNORM_PACK16
        | F::R32G32B32_UINT
        | F::R32G32B32_SINT
        | F::R32G32B32_SFLOAT
        | F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK => CH_RGB,
        F::R5G6B5_UNORM_PACK16 => CH_BGR,
        F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2R10G10B10_UNORM_PACK32
        | F::A2R10G10B10_UINT_PACK32
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16 => CH_BGRA,
        F::R4G4B4A4_UNORM_PACK16 => CH_ABGR,
        _ => CH_RGBA,
    }
}

#[inline]
const fn map_dst_sel_with_channels(select: u8, channels: [u8; 4]) -> vk::ComponentSwizzle {
    const SWIZZLES: [vk::ComponentSwizzle; 4] = [
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::G,
        vk::ComponentSwizzle::B,
        vk::ComponentSwizzle::A,
    ];
    if select == SEL_ONE {
        return vk::ComponentSwizzle::ONE;
    }
    if select >= SEL_X && select <= SEL_W {
        let mut i = 0;
        while i < 4 {
            if channels[i] == select {
                return SWIZZLES[i];
            }
            i += 1;
        }
    }
    vk::ComponentSwizzle::ZERO
}

/// Maps common `GFX10_FORMAT` codes (`runtime/src/gfx10_descriptors.h`) to canonical hardware-order
/// Vulkan formats.
pub const fn gfx10_to_vk_format(gfx10: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match gfx10 {
        1 => F::R8_UNORM,
        2 => F::R8_SNORM,
        5 => F::R8_UINT,
        6 => F::R8_SINT,
        7 => F::R16_UNORM,
        8 => F::R16_SNORM,
        11 => F::R16_UINT,
        12 => F::R16_SINT,
        13 => F::R16_SFLOAT,
        14 => F::R8G8_UNORM,
        15 => F::R8G8_SNORM,
        18 => F::R8G8_UINT,
        19 => F::R8G8_SINT,
        20 => F::R32_UINT,
        21 => F::R32_SINT,
        22 => F::R32_SFLOAT,
        23 => F::R16G16_UNORM,
        24 => F::R16G16_SNORM,
        27 => F::R16G16_UINT,
        28 => F::R16G16_SINT,
        29 => F::R16G16_SFLOAT,
        36 => F::B10G11R11_UFLOAT_PACK32,
        50 => F::A2B10G10R10_UNORM_PACK32,
        54 => F::A2B10G10R10_UINT_PACK32,
        56 => F::R8G8B8A8_UNORM,
        57 => F::R8G8B8A8_SNORM,
        60 => F::R8G8B8A8_UINT,
        61 => F::R8G8B8A8_SINT,
        62 => F::R32G32_UINT,
        63 => F::R32G32_SINT,
        64 => F::R32G32_SFLOAT,
        65 => F::R16G16B16A16_UNORM,
        66 => F::R16G16B16A16_SNORM,
        69 => F::R16G16B16A16_UINT,
        70 => F::R16G16B16A16_SINT,
        71 => F::R16G16B16A16_SFLOAT,
        72 => F::R32G32B32_UINT,
        73 => F::R32G32B32_SINT,
        74 => F::R32G32B32_SFLOAT,
        75 => F::R32G32B32A32_UINT,
        76 => F::R32G32B32A32_SINT,
        77 => F::R32G32B32A32_SFLOAT,
        128 => F::R8_SRGB,
        129 => F::R8G8_SRGB,
        130 => F::R8G8B8A8_SRGB,
        132 => F::E5B9G9R9_UFLOAT_PACK32,
        133 => F::B5G6R5_UNORM_PACK16,
        134 => F::A1R5G5B5_UNORM_PACK16,
        136 => F::A4B4G4R4_UNORM_PACK16,
        141 => F::D24_UNORM_S8_UINT,
        146 => F::D32_SFLOAT_S8_UINT,
        169 => F::BC1_RGBA_UNORM_BLOCK,
        170 => F::BC1_RGBA_SRGB_BLOCK,
        171 => F::BC2_UNORM_BLOCK,
        172 => F::BC2_SRGB_BLOCK,
        173 => F::BC3_UNORM_BLOCK,
        174 => F::BC3_SRGB_BLOCK,
        175 => F::BC4_UNORM_BLOCK,
        176 => F::BC4_SNORM_BLOCK,
        177 => F::BC5_UNORM_BLOCK,
        178 => F::BC5_SNORM_BLOCK,
        179 => F::BC6H_UFLOAT_BLOCK,
        180 => F::BC6H_SFLOAT_BLOCK,
        181 => F::BC7_UNORM_BLOCK,
        182 => F::BC7_SRGB_BLOCK,
        _ => return None,
    })
}

/// Maps a Vulkan image format back to its canonical 9-bit `GFX10_FORMAT` code (`None` if unknown).
pub const fn vk_to_gfx10_format(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::A8_UNORM_KHR => 1,
        F::R8_SNORM => 2,
        F::R8_UINT | F::S8_UINT => 5,
        F::R8_SINT => 6,
        F::R16_UNORM | F::D16_UNORM | F::D16_UNORM_S8_UINT => 7,
        F::R16_SNORM => 8,
        F::R16_UINT => 11,
        F::R16_SINT => 12,
        F::R16_SFLOAT => 13,
        F::R8G8_UNORM => 14,
        F::R8G8_SNORM => 15,
        F::R8G8_UINT => 18,
        F::R8G8_SINT => 19,
        F::R32_UINT => 20,
        F::R32_SINT => 21,
        F::R32_SFLOAT | F::D32_SFLOAT => 22,
        F::R16G16_UNORM => 23,
        F::R16G16_SNORM => 24,
        F::R16G16_UINT => 27,
        F::R16G16_SINT => 28,
        F::R16G16_SFLOAT => 29,
        F::B10G11R11_UFLOAT_PACK32 => 36,
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => 50,
        F::A2B10G10R10_UINT_PACK32 | F::A2R10G10B10_UINT_PACK32 => 54,
        F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM => 56,
        F::R8G8B8A8_SNORM => 57,
        F::R8G8B8A8_UINT => 60,
        F::R8G8B8A8_SINT => 61,
        F::R32G32_UINT => 62,
        F::R32G32_SINT => 63,
        F::R32G32_SFLOAT => 64,
        F::R16G16B16A16_UNORM => 65,
        F::R16G16B16A16_SNORM => 66,
        F::R16G16B16A16_UINT => 69,
        F::R16G16B16A16_SINT => 70,
        F::R16G16B16A16_SFLOAT => 71,
        F::R32G32B32_UINT => 72,
        F::R32G32B32_SINT => 73,
        F::R32G32B32_SFLOAT => 74,
        F::R32G32B32A32_UINT => 75,
        F::R32G32B32A32_SINT => 76,
        F::R32G32B32A32_SFLOAT => 77,
        F::R8_SRGB => 128,
        F::R8G8_SRGB => 129,
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB => 130,
        F::E5B9G9R9_UFLOAT_PACK32 => 132,
        F::B5G6R5_UNORM_PACK16 | F::R5G6B5_UNORM_PACK16 => 133,
        F::A1R5G5B5_UNORM_PACK16 => 134,
        F::A4B4G4R4_UNORM_PACK16 | F::A4R4G4B4_UNORM_PACK16 | F::R4G4B4A4_UNORM_PACK16 => 136,
        F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => 141,
        F::D32_SFLOAT_S8_UINT => 146,
        F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGB_UNORM_BLOCK => 169,
        F::BC1_RGBA_SRGB_BLOCK | F::BC1_RGB_SRGB_BLOCK => 170,
        F::BC2_UNORM_BLOCK => 171,
        F::BC2_SRGB_BLOCK => 172,
        F::BC3_UNORM_BLOCK => 173,
        F::BC3_SRGB_BLOCK => 174,
        F::BC4_UNORM_BLOCK => 175,
        F::BC4_SNORM_BLOCK => 176,
        F::BC5_UNORM_BLOCK => 177,
        F::BC5_SNORM_BLOCK => 178,
        F::BC6H_UFLOAT_BLOCK => 179,
        F::BC6H_SFLOAT_BLOCK => 180,
        F::BC7_UNORM_BLOCK => 181,
        F::BC7_SRGB_BLOCK => 182,
        _ => return None,
    })
}

/// Resolves the Vulkan view format for a `T#` naming `gfx10_format` on an image of `image_format`,
/// preserving channel order (e.g. `A8_UNORM_KHR` for `8_UNORM`, `B8G8R8A8_SRGB` for `8_8_8_8_SRGB`
/// on a `B8G8R8A8_UNORM` image) matching `runtime/src/gfx10_descriptors.h::vulkan_view_format`.
pub const fn gfx10_view_format_for_image(
    image_format: vk::Format,
    gfx10_format: u32,
) -> Option<vk::Format> {
    if let Some(img_code) = vk_to_gfx10_format(image_format)
        && img_code == gfx10_format
    {
        return Some(image_format);
    }
    match (image_format, gfx10_format) {
        (vk::Format::B8G8R8A8_UNORM, 130) => Some(vk::Format::B8G8R8A8_SRGB),
        (vk::Format::B8G8R8A8_SRGB, 56) => Some(vk::Format::B8G8R8A8_UNORM),
        (vk::Format::A2R10G10B10_UNORM_PACK32, 54) => Some(vk::Format::A2R10G10B10_UINT_PACK32),
        (vk::Format::A2R10G10B10_UINT_PACK32, 50) => Some(vk::Format::A2R10G10B10_UNORM_PACK32),
        _ => gfx10_to_vk_format(gfx10_format),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsharp_index_word_roundtrip_and_zombie_detection() {
        let kind = 0x0503u32;
        let w6 = tsharp_index_word(1234, kind);
        assert_ne!(w6, 0);
        let mut words = [0u32; 8];
        words[3] = 9u32 << 28; // Image2d (bit 31 set)
        words[6] = w6;
        assert!(has_tsharp_index(&words));
        assert_eq!(tsharp_index_of(&words), 1234);
        assert_eq!(tsharp_kind_of(&words), kind);
        assert_eq!(tsharp_key(words)[6], 0);
        assert_eq!(tsharp_index_word(0, kind), 0);
        assert_eq!(tsharp_index_word(TSHARP_INDEX_LIMIT, kind), 0);

        let zombie = [0, 0x10, 0, 9 << 28, 0, 0, 0, 0];
        assert!(is_zombie_tsharp(&zombie));
    }

    #[test]
    fn gfx10_packed16_and_format_aware_swizzle() {
        assert_eq!(gfx10_to_vk_format(133), Some(vk::Format::B5G6R5_UNORM_PACK16));
        assert_eq!(gfx10_to_vk_format(136), Some(vk::Format::A4B4G4R4_UNORM_PACK16));

        // A BGRA8 T# encodes DST_SEL = [Z, Y, X, W] to read hardware channels as R, G, B, A.
        let mut words = [0u32; 8];
        words[3] = (9u32 << 28)
            | u32::from(SEL_Z)
            | (u32::from(SEL_Y) << 3)
            | (u32::from(SEL_X) << 6)
            | (u32::from(SEL_W) << 9);
        let decoded = DecodedTsharp::decode(&words).unwrap();
        // Viewing as B8G8R8A8_UNORM (which already swaps R/B) maps [Z, Y, X, W] -> [R, G, B, A]!
        assert_eq!(
            decoded.vk_swizzle_for_format(vk::Format::B8G8R8A8_UNORM),
            [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
            ]
        );
        // Viewing as R8G8B8A8_UNORM preserves explicit [B, G, R, A] swizzle.
        assert_eq!(
            decoded.vk_swizzle_for_format(vk::Format::R8G8B8A8_UNORM),
            [
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::A,
            ]
        );
    }

    #[test]
    fn a8_unorm_swizzle_and_gfx10_view_format_channel_preservation() {
        // An A8_UNORM T# encodes DST_SEL = [0, 0, 0, X] on GFX10_FORMAT_8_UNORM (1).
        let mut words = [0u32; 8];
        words[1] = 1u32 << 20;
        words[3] = (9u32 << 28)
            | u32::from(SEL_ZERO)
            | (u32::from(SEL_ZERO) << 3)
            | (u32::from(SEL_ZERO) << 6)
            | (u32::from(SEL_X) << 9);
        let decoded = DecodedTsharp::decode(&words).unwrap();
        // Viewing as A8_UNORM_KHR maps [0, 0, 0, X] to [ZERO, ZERO, ZERO, A] (alpha preserved!).
        assert_eq!(
            decoded.vk_swizzle_for_format(vk::Format::A8_UNORM_KHR),
            [
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::A,
            ]
        );
        // Preserves A8_UNORM_KHR and B8G8R8A8 channel order when resolving raw GFX10 codes.
        assert_eq!(
            gfx10_view_format_for_image(vk::Format::A8_UNORM_KHR, 1),
            Some(vk::Format::A8_UNORM_KHR)
        );
        assert_eq!(
            gfx10_view_format_for_image(vk::Format::B8G8R8A8_UNORM, 56),
            Some(vk::Format::B8G8R8A8_UNORM)
        );
        assert_eq!(
            gfx10_view_format_for_image(vk::Format::B8G8R8A8_UNORM, 130),
            Some(vk::Format::B8G8R8A8_SRGB)
        );
        assert_eq!(
            gfx10_view_format_for_image(vk::Format::R8G8B8A8_UNORM, 130),
            Some(vk::Format::R8G8B8A8_SRGB)
        );
    }
}

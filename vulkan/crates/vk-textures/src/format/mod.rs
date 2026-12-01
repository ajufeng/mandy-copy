//! DXGI <-> Vulkan format table, capability-driven depth/stencil selection,
//! UNORM/sRGB mutable format lists, and GFX10 T# descriptor helpers.
//!
//! Strictly capability-driven via `vk_backend::DeviceCapabilities` (zero vendor checks).

mod tsharp;

pub use tsharp::{
    DecodedTsharp, Gfx10ImageType, TSHARP_INDEX_DWORD, TSHARP_INDEX_LIMIT, TSHARP_INDEX_TAG,
    format_channels, gfx10_to_vk_format, gfx10_view_format_for_image, has_tsharp_index,
    is_zombie_tsharp, tsharp_index_of, tsharp_index_word, tsharp_key, tsharp_kind_of,
    vk_to_gfx10_format,
};

use ash::vk;
use smallvec::{SmallVec, smallvec};
use vk_backend::{ComponentClass, DeviceCapabilities};

use crate::error::TextureError;

// ============================================================================
// Common DXGI_FORMAT constants (including console extensions 118..=120)
// ============================================================================

pub const DXGI_FORMAT_UNKNOWN: u32 = 0;
pub const DXGI_FORMAT_R32G32B32A32_TYPELESS: u32 = 1;
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
pub const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
pub const DXGI_FORMAT_R32G32B32A32_SINT: u32 = 4;
pub const DXGI_FORMAT_R32G32B32_TYPELESS: u32 = 5;
pub const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
pub const DXGI_FORMAT_R32G32B32_UINT: u32 = 7;
pub const DXGI_FORMAT_R32G32B32_SINT: u32 = 8;
pub const DXGI_FORMAT_R16G16B16A16_TYPELESS: u32 = 9;
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
pub const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
pub const DXGI_FORMAT_R16G16B16A16_UINT: u32 = 12;
pub const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
pub const DXGI_FORMAT_R16G16B16A16_SINT: u32 = 14;
pub const DXGI_FORMAT_R32G32_TYPELESS: u32 = 15;
pub const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
pub const DXGI_FORMAT_R32G32_UINT: u32 = 17;
pub const DXGI_FORMAT_R32G32_SINT: u32 = 18;
pub const DXGI_FORMAT_R32G8X24_TYPELESS: u32 = 19;
pub const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
pub const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: u32 = 21;
pub const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: u32 = 22;
pub const DXGI_FORMAT_R10G10B10A2_TYPELESS: u32 = 23;
pub const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
pub const DXGI_FORMAT_R10G10B10A2_UINT: u32 = 25;
pub const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
pub const DXGI_FORMAT_R8G8B8A8_TYPELESS: u32 = 27;
pub const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
pub const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
pub const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
pub const DXGI_FORMAT_R8G8B8A8_SINT: u32 = 32;
pub const DXGI_FORMAT_R16G16_TYPELESS: u32 = 33;
pub const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
pub const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
pub const DXGI_FORMAT_R16G16_UINT: u32 = 36;
pub const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
pub const DXGI_FORMAT_R16G16_SINT: u32 = 38;
pub const DXGI_FORMAT_R32_TYPELESS: u32 = 39;
pub const DXGI_FORMAT_D32_FLOAT: u32 = 40;
pub const DXGI_FORMAT_R32_FLOAT: u32 = 41;
pub const DXGI_FORMAT_R32_UINT: u32 = 42;
pub const DXGI_FORMAT_R32_SINT: u32 = 43;
pub const DXGI_FORMAT_R24G8_TYPELESS: u32 = 44;
pub const DXGI_FORMAT_D24_UNORM_S8_UINT: u32 = 45;
pub const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: u32 = 46;
pub const DXGI_FORMAT_X24_TYPELESS_G8_UINT: u32 = 47;
pub const DXGI_FORMAT_R8G8_TYPELESS: u32 = 48;
pub const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
pub const DXGI_FORMAT_R8G8_UINT: u32 = 50;
pub const DXGI_FORMAT_R8G8_SNORM: u32 = 51;
pub const DXGI_FORMAT_R8G8_SINT: u32 = 52;
pub const DXGI_FORMAT_R16_TYPELESS: u32 = 53;
pub const DXGI_FORMAT_R16_FLOAT: u32 = 54;
pub const DXGI_FORMAT_D16_UNORM: u32 = 55;
pub const DXGI_FORMAT_R16_UNORM: u32 = 56;
pub const DXGI_FORMAT_R16_UINT: u32 = 57;
pub const DXGI_FORMAT_R16_SNORM: u32 = 58;
pub const DXGI_FORMAT_R16_SINT: u32 = 59;
pub const DXGI_FORMAT_R8_TYPELESS: u32 = 60;
pub const DXGI_FORMAT_R8_UNORM: u32 = 61;
pub const DXGI_FORMAT_R8_UINT: u32 = 62;
pub const DXGI_FORMAT_R8_SNORM: u32 = 63;
pub const DXGI_FORMAT_R8_SINT: u32 = 64;
pub const DXGI_FORMAT_A8_UNORM: u32 = 65;
pub const DXGI_FORMAT_R9G9B9E5_SHAREDEXP: u32 = 67;
pub const DXGI_FORMAT_BC1_TYPELESS: u32 = 70;
pub const DXGI_FORMAT_BC1_UNORM: u32 = 71;
pub const DXGI_FORMAT_BC1_UNORM_SRGB: u32 = 72;
pub const DXGI_FORMAT_BC2_TYPELESS: u32 = 73;
pub const DXGI_FORMAT_BC2_UNORM: u32 = 74;
pub const DXGI_FORMAT_BC2_UNORM_SRGB: u32 = 75;
pub const DXGI_FORMAT_BC3_TYPELESS: u32 = 76;
pub const DXGI_FORMAT_BC3_UNORM: u32 = 77;
pub const DXGI_FORMAT_BC3_UNORM_SRGB: u32 = 78;
pub const DXGI_FORMAT_BC4_TYPELESS: u32 = 79;
pub const DXGI_FORMAT_BC4_UNORM: u32 = 80;
pub const DXGI_FORMAT_BC4_SNORM: u32 = 81;
pub const DXGI_FORMAT_BC5_TYPELESS: u32 = 82;
pub const DXGI_FORMAT_BC5_UNORM: u32 = 83;
pub const DXGI_FORMAT_BC5_SNORM: u32 = 84;
pub const DXGI_FORMAT_B5G6R5_UNORM: u32 = 85;
pub const DXGI_FORMAT_B5G5R5A1_UNORM: u32 = 86;
pub const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
pub const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;
pub const DXGI_FORMAT_B8G8R8A8_TYPELESS: u32 = 90;
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;
pub const DXGI_FORMAT_B8G8R8X8_TYPELESS: u32 = 92;
pub const DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: u32 = 93;
pub const DXGI_FORMAT_BC6H_TYPELESS: u32 = 94;
pub const DXGI_FORMAT_BC6H_UF16: u32 = 95;
pub const DXGI_FORMAT_BC6H_SF16: u32 = 96;
pub const DXGI_FORMAT_BC7_TYPELESS: u32 = 97;
pub const DXGI_FORMAT_BC7_UNORM: u32 = 98;
pub const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;
pub const DXGI_FORMAT_B4G4R4A4_UNORM: u32 = 115;
/// Console `D16_UNORM_S8_UINT` combined depth/stencil format.
pub const DXGI_FORMAT_D16_UNORM_S8_UINT: u32 = 118;
/// Console `R16_UNORM_X8_TYPELESS` depth plane of `D16_UNORM_S8_UINT`.
pub const DXGI_FORMAT_R16_UNORM_X8_TYPELESS: u32 = 119;
/// Console `X16_TYPELESS_G8_UINT` stencil plane of `D16_UNORM_S8_UINT`.
pub const DXGI_FORMAT_X16_TYPELESS_G8_UINT: u32 = 120;

/// Format support flags used to choose depth/stencil and maintenance5 fallbacks without vendor branching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatSupport {
    /// Device natively supports `VK_FORMAT_D16_UNORM_S8_UINT` depth/stencil attachment.
    pub d16_unorm_s8_uint: bool,
    /// Device natively supports `VK_FORMAT_D24_UNORM_S8_UINT` depth/stencil attachment.
    pub d24_unorm_s8_uint: bool,
    /// Device supports `VK_FORMAT_R64_UINT` storage image atomics (Binding 29).
    pub r64_uint_atomic: bool,
    /// Device supports native `VK_FORMAT_A8_UNORM_KHR` render targets & sampled images
    /// (enabled via `VK_KHR_maintenance5` / Vulkan 1.4).
    pub a8_unorm: bool,
}

impl FormatSupport {
    /// Builds [`FormatSupport`] from probed [`DeviceCapabilities`] and `d24_unorm_s8_uint` probe.
    #[inline]
    pub const fn from_caps(caps: &DeviceCapabilities, d24_unorm_s8_uint: bool) -> Self {
        Self {
            d16_unorm_s8_uint: caps.d16_unorm_s8_uint_supported,
            d24_unorm_s8_uint,
            r64_uint_atomic: caps.shader_image_atomic_int64,
            a8_unorm: caps.a8_unorm_supported,
        }
    }

    /// Queries live format support on `physical_device` combined with `caps`.
    ///
    /// # Safety
    /// `physical_device` must be valid for `instance`.
    pub unsafe fn probe(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        caps: &DeviceCapabilities,
    ) -> Self {
        // SAFETY: Caller guarantees `physical_device` belongs to `instance`.
        let props = unsafe {
            instance.get_physical_device_format_properties(
                physical_device,
                vk::Format::D24_UNORM_S8_UINT,
            )
        };
        let d24 = props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);
        Self::from_caps(caps, d24)
    }
}

/// Classification of a DXGI format's Vulkan mapping and storage geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxgiFormatInfo {
    /// Original `DXGI_FORMAT` code.
    pub dxgi: u32,
    /// Selected Vulkan format for the image/view.
    pub vk_format: vk::Format,
    /// Bytes per element (1 texel for uncompressed, 1 `4x4` block for BC formats).
    pub element_bytes: u32,
    /// Block dimension in texels (`1` for uncompressed, `4` for BC1..BC7).
    pub block_dim: u32,
    /// Aspect mask of the Vulkan format (`COLOR`, `DEPTH`, or `DEPTH | STENCIL`).
    pub aspect: vk::ImageAspectFlags,
    /// Component class for typed storage and MSAA bindings.
    pub component_class: ComponentClass,
    /// Whether this DXGI code is a typeless family or sRGB/UNORM mutable pair.
    pub is_typeless: bool,
    /// Whether this format is sRGB-encoded.
    pub is_srgb: bool,
    /// Whether the chosen Vulkan format is a fallback (e.g. `D16S8 -> D24S8/D32S8`).
    pub is_fallback: bool,
}

impl DxgiFormatInfo {
    /// Returns `true` if the format has a depth or stencil aspect.
    #[inline]
    pub const fn is_depth_stencil(self) -> bool {
        self.aspect.contains(vk::ImageAspectFlags::DEPTH)
            || self.aspect.contains(vk::ImageAspectFlags::STENCIL)
    }

    /// Returns `true` if the format is block-compressed (`BC1`..`BC7`).
    #[inline]
    pub const fn is_block_compressed(self) -> bool {
        self.block_dim > 1
    }
}

/// Maps a `DXGI_FORMAT` code to its [`DxgiFormatInfo`] using capability-driven `support`.
///
/// - Native `VK_FORMAT_D16_UNORM_S8_UINT` is selected for DXGI 118..=120 when
///   `support.d16_unorm_s8_uint` is `true`, otherwise falling back to `D24_UNORM_S8_UINT`
///   (if `support.d24_unorm_s8_uint`) or `D32_SFLOAT_S8_UINT`.
/// - `D24_UNORM_S8_UINT` (DXGI 44..=47) falls back to `D32_SFLOAT_S8_UINT` when absent.
pub fn dxgi_to_vk(dxgi: u32, support: FormatSupport) -> Result<DxgiFormatInfo, TextureError> {
    use ComponentClass::{Float, Sint, Uint};
    use vk::Format as F;
    use vk::ImageAspectFlags as A;

    let ds = A::DEPTH | A::STENCIL;
    let info = |vk_format,
                element_bytes,
                block_dim,
                aspect,
                component_class,
                is_typeless,
                is_srgb,
                is_fallback| DxgiFormatInfo {
        dxgi,
        vk_format,
        element_bytes,
        block_dim,
        aspect,
        component_class,
        is_typeless,
        is_srgb,
        is_fallback,
    };

    let res = match dxgi {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => info(F::R32G32B32A32_UINT, 16, 1, A::COLOR, Uint, true, false, false),
        DXGI_FORMAT_R32G32B32A32_FLOAT => info(F::R32G32B32A32_SFLOAT, 16, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R32G32B32A32_UINT => info(F::R32G32B32A32_UINT, 16, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R32G32B32A32_SINT => info(F::R32G32B32A32_SINT, 16, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R32G32B32_TYPELESS => info(F::R32G32B32_UINT, 12, 1, A::COLOR, Uint, true, false, false),
        DXGI_FORMAT_R32G32B32_FLOAT => info(F::R32G32B32_SFLOAT, 12, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R32G32B32_UINT => info(F::R32G32B32_UINT, 12, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R32G32B32_SINT => info(F::R32G32B32_SINT, 12, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R16G16B16A16_TYPELESS => info(F::R16G16B16A16_UNORM, 8, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R16G16B16A16_FLOAT => info(F::R16G16B16A16_SFLOAT, 8, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16G16B16A16_UNORM => info(F::R16G16B16A16_UNORM, 8, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16G16B16A16_UINT => info(F::R16G16B16A16_UINT, 8, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R16G16B16A16_SNORM => info(F::R16G16B16A16_SNORM, 8, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16G16B16A16_SINT => info(F::R16G16B16A16_SINT, 8, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R32G32_TYPELESS => info(F::R32G32_UINT, 8, 1, A::COLOR, Uint, true, false, false),
        DXGI_FORMAT_R32G32_FLOAT => info(F::R32G32_SFLOAT, 8, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R32G32_UINT => info(F::R32G32_UINT, 8, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R32G32_SINT => info(F::R32G32_SINT, 8, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R32G8X24_TYPELESS => info(F::D32_SFLOAT_S8_UINT, 8, 1, ds, Float, true, false, false),
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT => info(F::D32_SFLOAT_S8_UINT, 8, 1, ds, Float, false, false, false),
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => info(F::D32_SFLOAT_S8_UINT, 8, 1, A::DEPTH, Float, true, false, false),
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT => info(F::D32_SFLOAT_S8_UINT, 8, 1, A::STENCIL, Uint, true, false, false),

        DXGI_FORMAT_R10G10B10A2_TYPELESS => info(F::A2B10G10R10_UNORM_PACK32, 4, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R10G10B10A2_UNORM => info(F::A2B10G10R10_UNORM_PACK32, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R10G10B10A2_UINT => info(F::A2B10G10R10_UINT_PACK32, 4, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R11G11B10_FLOAT => info(F::B10G11R11_UFLOAT_PACK32, 4, 1, A::COLOR, Float, false, false, false),

        DXGI_FORMAT_R8G8B8A8_TYPELESS => info(F::R8G8B8A8_UNORM, 4, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R8G8B8A8_UNORM => info(F::R8G8B8A8_UNORM, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => info(F::R8G8B8A8_SRGB, 4, 1, A::COLOR, Float, false, true, false),
        DXGI_FORMAT_R8G8B8A8_UINT => info(F::R8G8B8A8_UINT, 4, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R8G8B8A8_SNORM => info(F::R8G8B8A8_SNORM, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R8G8B8A8_SINT => info(F::R8G8B8A8_SINT, 4, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R16G16_TYPELESS => info(F::R16G16_UNORM, 4, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R16G16_FLOAT => info(F::R16G16_SFLOAT, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16G16_UNORM => info(F::R16G16_UNORM, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16G16_UINT => info(F::R16G16_UINT, 4, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R16G16_SNORM => info(F::R16G16_SNORM, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16G16_SINT => info(F::R16G16_SINT, 4, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R32_TYPELESS => info(F::R32_SFLOAT, 4, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_D32_FLOAT => info(F::D32_SFLOAT, 4, 1, A::DEPTH, Float, false, false, false),
        DXGI_FORMAT_R32_FLOAT => info(F::R32_SFLOAT, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R32_UINT => info(F::R32_UINT, 4, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R32_SINT => info(F::R32_SINT, 4, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        | DXGI_FORMAT_X24_TYPELESS_G8_UINT => {
            let (vk_fmt, fallback) = if support.d24_unorm_s8_uint {
                (F::D24_UNORM_S8_UINT, false)
            } else {
                (F::D32_SFLOAT_S8_UINT, true)
            };
            let aspect = match dxgi {
                DXGI_FORMAT_R24_UNORM_X8_TYPELESS => A::DEPTH,
                DXGI_FORMAT_X24_TYPELESS_G8_UINT => A::STENCIL,
                _ => ds,
            };
            let class = if dxgi == DXGI_FORMAT_X24_TYPELESS_G8_UINT { Uint } else { Float };
            info(vk_fmt, 4, 1, aspect, class, dxgi != DXGI_FORMAT_D24_UNORM_S8_UINT, false, fallback)
        }

        DXGI_FORMAT_D16_UNORM_S8_UINT
        | DXGI_FORMAT_R16_UNORM_X8_TYPELESS
        | DXGI_FORMAT_X16_TYPELESS_G8_UINT => {
            let (vk_fmt, fallback) = if support.d16_unorm_s8_uint {
                (F::D16_UNORM_S8_UINT, false)
            } else if support.d24_unorm_s8_uint {
                (F::D24_UNORM_S8_UINT, true)
            } else {
                (F::D32_SFLOAT_S8_UINT, true)
            };
            let aspect = match dxgi {
                DXGI_FORMAT_R16_UNORM_X8_TYPELESS => A::DEPTH,
                DXGI_FORMAT_X16_TYPELESS_G8_UINT => A::STENCIL,
                _ => ds,
            };
            let class = if dxgi == DXGI_FORMAT_X16_TYPELESS_G8_UINT { Uint } else { Float };
            info(vk_fmt, 3, 1, aspect, class, dxgi != DXGI_FORMAT_D16_UNORM_S8_UINT, false, fallback)
        }

        DXGI_FORMAT_R8G8_TYPELESS => info(F::R8G8_UNORM, 2, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R8G8_UNORM => info(F::R8G8_UNORM, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R8G8_UINT => info(F::R8G8_UINT, 2, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R8G8_SNORM => info(F::R8G8_SNORM, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R8G8_SINT => info(F::R8G8_SINT, 2, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R16_TYPELESS => info(F::R16_UNORM, 2, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R16_FLOAT => info(F::R16_SFLOAT, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_D16_UNORM => info(F::D16_UNORM, 2, 1, A::DEPTH, Float, false, false, false),
        DXGI_FORMAT_R16_UNORM => info(F::R16_UNORM, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16_UINT => info(F::R16_UINT, 2, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R16_SNORM => info(F::R16_SNORM, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R16_SINT => info(F::R16_SINT, 2, 1, A::COLOR, Sint, false, false, false),

        DXGI_FORMAT_R8_TYPELESS => info(F::R8_UNORM, 1, 1, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_R8_UNORM => info(F::R8_UNORM, 1, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R8_UINT => info(F::R8_UINT, 1, 1, A::COLOR, Uint, false, false, false),
        DXGI_FORMAT_R8_SNORM => info(F::R8_SNORM, 1, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_R8_SINT => info(F::R8_SINT, 1, 1, A::COLOR, Sint, false, false, false),
        DXGI_FORMAT_A8_UNORM => {
            if support.a8_unorm {
                info(F::A8_UNORM_KHR, 1, 1, A::COLOR, Float, false, false, false)
            } else {
                info(F::R8_UNORM, 1, 1, A::COLOR, Float, false, false, true)
            }
        }

        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => info(F::E5B9G9R9_UFLOAT_PACK32, 4, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_B5G6R5_UNORM => info(F::R5G6B5_UNORM_PACK16, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_B5G5R5A1_UNORM => info(F::A1R5G5B5_UNORM_PACK16, 2, 1, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_B4G4R4A4_UNORM => info(F::A4R4G4B4_UNORM_PACK16, 2, 1, A::COLOR, Float, false, false, false),

        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8X8_UNORM => {
            info(F::B8G8R8A8_UNORM, 4, 1, A::COLOR, Float, false, false, false)
        }
        DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8X8_TYPELESS => {
            info(F::B8G8R8A8_UNORM, 4, 1, A::COLOR, Float, true, false, false)
        }
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => {
            info(F::B8G8R8A8_SRGB, 4, 1, A::COLOR, Float, false, true, false)
        }

        DXGI_FORMAT_BC1_TYPELESS => info(F::BC1_RGBA_UNORM_BLOCK, 8, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC1_UNORM => info(F::BC1_RGBA_UNORM_BLOCK, 8, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC1_UNORM_SRGB => info(F::BC1_RGBA_SRGB_BLOCK, 8, 4, A::COLOR, Float, false, true, false),

        DXGI_FORMAT_BC2_TYPELESS => info(F::BC2_UNORM_BLOCK, 16, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC2_UNORM => info(F::BC2_UNORM_BLOCK, 16, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC2_UNORM_SRGB => info(F::BC2_SRGB_BLOCK, 16, 4, A::COLOR, Float, false, true, false),

        DXGI_FORMAT_BC3_TYPELESS => info(F::BC3_UNORM_BLOCK, 16, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC3_UNORM => info(F::BC3_UNORM_BLOCK, 16, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC3_UNORM_SRGB => info(F::BC3_SRGB_BLOCK, 16, 4, A::COLOR, Float, false, true, false),

        DXGI_FORMAT_BC4_TYPELESS => info(F::BC4_UNORM_BLOCK, 8, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC4_UNORM => info(F::BC4_UNORM_BLOCK, 8, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC4_SNORM => info(F::BC4_SNORM_BLOCK, 8, 4, A::COLOR, Float, false, false, false),

        DXGI_FORMAT_BC5_TYPELESS => info(F::BC5_UNORM_BLOCK, 16, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC5_UNORM => info(F::BC5_UNORM_BLOCK, 16, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC5_SNORM => info(F::BC5_SNORM_BLOCK, 16, 4, A::COLOR, Float, false, false, false),

        DXGI_FORMAT_BC6H_TYPELESS => info(F::BC6H_UFLOAT_BLOCK, 16, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC6H_UF16 => info(F::BC6H_UFLOAT_BLOCK, 16, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC6H_SF16 => info(F::BC6H_SFLOAT_BLOCK, 16, 4, A::COLOR, Float, false, false, false),

        DXGI_FORMAT_BC7_TYPELESS => info(F::BC7_UNORM_BLOCK, 16, 4, A::COLOR, Float, true, false, false),
        DXGI_FORMAT_BC7_UNORM => info(F::BC7_UNORM_BLOCK, 16, 4, A::COLOR, Float, false, false, false),
        DXGI_FORMAT_BC7_UNORM_SRGB => info(F::BC7_SRGB_BLOCK, 16, 4, A::COLOR, Float, false, true, false),

        other => return Err(TextureError::UnsupportedFormat(other)),
    };
    Ok(res)
}

/// Returns `(bytes_per_element, block_dim)` for supported single-plane Vulkan image formats
/// (`block_dim == 1` for uncompressed/depth, `block_dim == 4` for BC1..BC7).
pub const fn vk_format_element(format: vk::Format) -> Option<(u32, u32)> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM
        | F::R8_SNORM
        | F::R8_UINT
        | F::R8_SINT
        | F::R8_SRGB
        | F::S8_UINT
        | F::A8_UNORM_KHR => (1, 1),
        F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::D16_UNORM
        | F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R8G8_SRGB
        | F::R5G6B5_UNORM_PACK16
        | F::B5G6R5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16
        | F::A4B4G4R4_UNORM_PACK16
        | F::R4G4B4A4_UNORM_PACK16 => (2, 1),
        F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT
        | F::D32_SFLOAT
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::A2R10G10B10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32 => (4, 1),
        F::R64_UINT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT => (8, 1),
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => (12, 1),
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => (16, 1),
        F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => (8, 4),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => (16, 4),
        _ => return None,
    })
}

/// Returns the primary Vulkan format if `dxgi` is a 32-bit uncompressed color format
/// compatible with `VK_FORMAT_R32_UINT` (`VUID-VkImageCreateInfo-pNext-04737` 32-bit class).
const fn color_32bit_primary_vk(dxgi: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match dxgi {
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => {
            F::A2B10G10R10_UNORM_PACK32
        }
        DXGI_FORMAT_R10G10B10A2_UINT => F::A2B10G10R10_UINT_PACK32,
        DXGI_FORMAT_R11G11B10_FLOAT => F::B10G11R11_UFLOAT_PACK32,
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM => F::R8G8B8A8_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => F::R8G8B8A8_SRGB,
        DXGI_FORMAT_R8G8B8A8_UINT => F::R8G8B8A8_UINT,
        DXGI_FORMAT_R8G8B8A8_SNORM => F::R8G8B8A8_SNORM,
        DXGI_FORMAT_R8G8B8A8_SINT => F::R8G8B8A8_SINT,
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_UNORM => F::R16G16_UNORM,
        DXGI_FORMAT_R16G16_FLOAT => F::R16G16_SFLOAT,
        DXGI_FORMAT_R16G16_UINT => F::R16G16_UINT,
        DXGI_FORMAT_R16G16_SNORM => F::R16G16_SNORM,
        DXGI_FORMAT_R16G16_SINT => F::R16G16_SINT,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => F::R32_SFLOAT,
        DXGI_FORMAT_R32_UINT => F::R32_UINT,
        DXGI_FORMAT_R32_SINT => F::R32_SINT,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => F::E5B9G9R9_UFLOAT_PACK32,
        DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_TYPELESS => F::B8G8R8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => F::B8G8R8A8_SRGB,
        _ => return None,
    })
}

/// Returns the minimal `VkImageFormatListCreateInfo` view-format list for a mutable UNORM/sRGB
/// or typeless DXGI format (plan §3.4).
///
/// When `include_r32ui_alias` is `true`, appends `VK_FORMAT_R32_UINT` **strictly** for 32-bit
/// uncompressed color formats (`VUID-VkImageCreateInfo-pNext-04737` compliant) — never for
/// 8/16/64/96/128-bit, depth/stencil, or BC1–BC7 formats!
pub fn minimal_mutable_format_list(dxgi: u32, include_r32ui_alias: bool) -> SmallVec<[vk::Format; 6]> {
    use vk::Format as F;
    let mut list: SmallVec<[vk::Format; 6]> = match dxgi {
        DXGI_FORMAT_R8_TYPELESS => smallvec![F::R8_UNORM, F::R8_UINT, F::R8_SNORM, F::R8_SINT],
        DXGI_FORMAT_R8G8_TYPELESS => {
            smallvec![F::R8G8_UNORM, F::R8G8_UINT, F::R8G8_SNORM, F::R8G8_SINT]
        }
        DXGI_FORMAT_R10G10B10A2_TYPELESS => {
            smallvec![F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32]
        }
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
            smallvec![F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB]
        }
        DXGI_FORMAT_R8G8B8A8_TYPELESS => smallvec![
            F::R8G8B8A8_UNORM,
            F::R8G8B8A8_SRGB,
            F::R8G8B8A8_UINT,
            F::R8G8B8A8_SNORM,
            F::R8G8B8A8_SINT,
        ],
        DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_TYPELESS => smallvec![F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB],
        DXGI_FORMAT_BC1_TYPELESS | DXGI_FORMAT_BC1_UNORM | DXGI_FORMAT_BC1_UNORM_SRGB => {
            smallvec![F::BC1_RGBA_UNORM_BLOCK, F::BC1_RGBA_SRGB_BLOCK]
        }
        DXGI_FORMAT_BC2_TYPELESS | DXGI_FORMAT_BC2_UNORM | DXGI_FORMAT_BC2_UNORM_SRGB => {
            smallvec![F::BC2_UNORM_BLOCK, F::BC2_SRGB_BLOCK]
        }
        DXGI_FORMAT_BC3_TYPELESS | DXGI_FORMAT_BC3_UNORM | DXGI_FORMAT_BC3_UNORM_SRGB => {
            smallvec![F::BC3_UNORM_BLOCK, F::BC3_SRGB_BLOCK]
        }
        DXGI_FORMAT_BC4_TYPELESS => smallvec![F::BC4_UNORM_BLOCK, F::BC4_SNORM_BLOCK],
        DXGI_FORMAT_BC5_TYPELESS => smallvec![F::BC5_UNORM_BLOCK, F::BC5_SNORM_BLOCK],
        DXGI_FORMAT_BC6H_TYPELESS => smallvec![F::BC6H_UFLOAT_BLOCK, F::BC6H_SFLOAT_BLOCK],
        DXGI_FORMAT_BC7_TYPELESS | DXGI_FORMAT_BC7_UNORM | DXGI_FORMAT_BC7_UNORM_SRGB => {
            smallvec![F::BC7_UNORM_BLOCK, F::BC7_SRGB_BLOCK]
        }
        DXGI_FORMAT_R16_TYPELESS => {
            smallvec![F::R16_UNORM, F::R16_UINT, F::R16_SFLOAT, F::R16_SNORM, F::R16_SINT]
        }
        DXGI_FORMAT_R32_TYPELESS => smallvec![F::R32_SFLOAT, F::R32_UINT, F::R32_SINT],
        DXGI_FORMAT_R16G16_TYPELESS => smallvec![
            F::R16G16_UNORM,
            F::R16G16_SFLOAT,
            F::R16G16_UINT,
            F::R16G16_SNORM,
            F::R16G16_SINT,
        ],
        DXGI_FORMAT_R16G16B16A16_TYPELESS => smallvec![
            F::R16G16B16A16_SFLOAT,
            F::R16G16B16A16_UNORM,
            F::R16G16B16A16_UINT,
            F::R16G16B16A16_SNORM,
            F::R16G16B16A16_SINT,
        ],
        DXGI_FORMAT_R32G32_TYPELESS => smallvec![F::R32G32_SFLOAT, F::R32G32_UINT, F::R32G32_SINT],
        DXGI_FORMAT_R32G32B32_TYPELESS => {
            smallvec![F::R32G32B32_SFLOAT, F::R32G32B32_UINT, F::R32G32B32_SINT]
        }
        DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            smallvec![F::R32G32B32A32_SFLOAT, F::R32G32B32A32_UINT, F::R32G32B32A32_SINT]
        }
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => smallvec![F::E5B9G9R9_UFLOAT_PACK32, F::R32_UINT],
        _ => SmallVec::new(),
    };
    if include_r32ui_alias
        && let Some(primary) = color_32bit_primary_vk(dxgi)
    {
        if list.is_empty() && primary != F::R32_UINT {
            list.push(primary);
        }
        if !list.is_empty() && !list.contains(&F::R32_UINT) {
            list.push(F::R32_UINT);
        }
    }
    list
}

/// Computes `VkImageCreateFlags` for a format list: enables `MUTABLE_FORMAT | EXTENDED_USAGE`
/// whenever more than one compatible view format is requested (plan §3.4).
#[inline]
pub fn mutable_image_create_flags(format_list: &[vk::Format]) -> vk::ImageCreateFlags {
    if format_list.len() > 1 {
        vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
    } else {
        vk::ImageCreateFlags::empty()
    }
}

/// Returns `true` if `vk_format` is a 64-bit storage atomic format (`VK_FORMAT_R64_UINT`)
/// eligible for Bindless Set 0 Binding 29 when `caps.shader_image_atomic_int64` is `true`.
#[inline]
pub const fn is_r64ui_atomic_format(vk_format: vk::Format) -> bool {
    vk_format.as_raw() == vk::Format::R64_UINT.as_raw()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d16s8_selects_native_then_d24s8_then_d32s8() {
        let native = dxgi_to_vk(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            FormatSupport {
                d16_unorm_s8_uint: true,
                d24_unorm_s8_uint: true,
                r64_uint_atomic: true,
                a8_unorm: true,
            },
        )
        .unwrap();
        assert_eq!(native.vk_format, vk::Format::D16_UNORM_S8_UINT);
        assert!(!native.is_fallback);

        let fb_d24 = dxgi_to_vk(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            FormatSupport {
                d16_unorm_s8_uint: false,
                d24_unorm_s8_uint: true,
                r64_uint_atomic: false,
                a8_unorm: false,
            },
        )
        .unwrap();
        assert_eq!(fb_d24.vk_format, vk::Format::D24_UNORM_S8_UINT);
        assert!(fb_d24.is_fallback);

        let fb_d32 = dxgi_to_vk(
            DXGI_FORMAT_D16_UNORM_S8_UINT,
            FormatSupport {
                d16_unorm_s8_uint: false,
                d24_unorm_s8_uint: false,
                r64_uint_atomic: false,
                a8_unorm: false,
            },
        )
        .unwrap();
        assert_eq!(fb_d32.vk_format, vk::Format::D32_SFLOAT_S8_UINT);
        assert!(fb_d32.is_fallback);
    }

    #[test]
    fn bc_formats_and_mutable_pairs_and_r32ui_class_restriction() {
        let s = FormatSupport {
            d16_unorm_s8_uint: true,
            d24_unorm_s8_uint: true,
            r64_uint_atomic: true,
            a8_unorm: true,
        };
        let bc1 = dxgi_to_vk(DXGI_FORMAT_BC1_UNORM, s).unwrap();
        assert_eq!((bc1.element_bytes, bc1.block_dim), (8, 4));
        let bc7 = dxgi_to_vk(DXGI_FORMAT_BC7_UNORM_SRGB, s).unwrap();
        assert_eq!((bc7.element_bytes, bc7.block_dim, bc7.is_srgb), (16, 4, true));

        let rgba_list = minimal_mutable_format_list(DXGI_FORMAT_R8G8B8A8_UNORM, false);
        assert_eq!(
            rgba_list.as_slice(),
            &[vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]
        );
        assert_eq!(
            mutable_image_create_flags(&rgba_list),
            vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
        );

        // R32_UINT alias: allowed for 32-bit concrete & typeless color formats ONLY!
        assert_eq!(
            minimal_mutable_format_list(DXGI_FORMAT_R32_FLOAT, true).as_slice(),
            &[vk::Format::R32_SFLOAT, vk::Format::R32_UINT]
        );
        assert_eq!(
            minimal_mutable_format_list(DXGI_FORMAT_R16G16_FLOAT, true).as_slice(),
            &[vk::Format::R16G16_SFLOAT, vk::Format::R32_UINT]
        );
        assert_eq!(
            minimal_mutable_format_list(DXGI_FORMAT_R11G11B10_FLOAT, true).as_slice(),
            &[vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::R32_UINT]
        );
        assert_eq!(
            minimal_mutable_format_list(DXGI_FORMAT_R10G10B10A2_UNORM, true).as_slice(),
            &[vk::Format::A2B10G10R10_UNORM_PACK32, vk::Format::R32_UINT]
        );

        // Non-32-bit formats (16-bit, 64-bit, 128-bit, BC1..BC7, depth) MUST NOT get R32_UINT!
        for non32 in [
            DXGI_FORMAT_R8_TYPELESS,
            DXGI_FORMAT_R8G8_TYPELESS,
            DXGI_FORMAT_R16_TYPELESS,
            DXGI_FORMAT_R16G16B16A16_TYPELESS,
            DXGI_FORMAT_R32G32_TYPELESS,
            DXGI_FORMAT_R32G32B32_TYPELESS,
            DXGI_FORMAT_R32G32B32A32_TYPELESS,
            DXGI_FORMAT_BC1_TYPELESS,
            DXGI_FORMAT_BC7_UNORM,
            DXGI_FORMAT_D32_FLOAT,
        ] {
            let list = minimal_mutable_format_list(non32, true);
            assert!(
                !list.contains(&vk::Format::R32_UINT),
                "non-32-bit DXGI {non32} must not include R32_UINT (VUID-04737)"
            );
        }
        assert!(!minimal_mutable_format_list(DXGI_FORMAT_R8_TYPELESS, false).is_empty());
        assert!(!minimal_mutable_format_list(DXGI_FORMAT_R8G8_TYPELESS, false).is_empty());
        assert!(!minimal_mutable_format_list(DXGI_FORMAT_R10G10B10A2_TYPELESS, false).is_empty());
        assert!(!minimal_mutable_format_list(DXGI_FORMAT_R32G32B32_TYPELESS, false).is_empty());
    }
}

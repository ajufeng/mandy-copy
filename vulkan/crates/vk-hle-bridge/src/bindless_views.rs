//! Pure helper routines for decoding Bindless Set 0 image view parameters (`ImageDimension`,
//! `vk::ImageViewType`, `ComponentClass`, `kind` tag bits) and creating sanitized `VkSampler`
//! objects for [`crate::BridgeDescriptorManager`].

use ash::vk;
use vk_backend::{
    ComponentClass, EffectiveMinLod, ImageDimension, ViewKey, VulkanDevice,
    compute_effective_min_lod, sampled_binding, storage_binding,
};
use vk_cmd_ir::ResourceId;
use vk_textures::format::{
    DXGI_FORMAT_X16_TYPELESS_G8_UINT, DXGI_FORMAT_X24_TYPELESS_G8_UINT,
    DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
};
use vk_textures::{
    DecodedTsharp, FormatSupport, dxgi_to_vk, gfx10_to_vk_format, gfx10_view_format_for_image,
};

use crate::submitter::ImageDescriptorInfo;

/// Computes the Bindless Set 0 descriptor-table `kind` bitmask for `(dim, is_storage)` matching
/// `vk-shader-compiler/src/lower/mimg_desc.rs::mimg_dim_info().dim_tag_bit`.
#[inline]
pub const fn bindless_kind_bits(dim: ImageDimension, is_storage: bool) -> u32 {
    let dim_tag_bit: u32 = match dim {
        ImageDimension::Dim2d => 0,
        ImageDimension::Dim2dArray => 1,
        ImageDimension::Dim3d => 2,
        ImageDimension::Dim1d => 3,
        ImageDimension::Dim1dArray => 4,
        ImageDimension::Dim2dMs => 5,
        ImageDimension::Dim2dMsArray => 6,
    };
    1u32 << (dim_tag_bit + if is_storage { 8 } else { 0 })
}

/// Resolves the Set 0 `(ImageDimension, vk::ImageViewType)` compatible with `info.image_type`
/// and `info.samples`, honoring explicit `view_dimension` and decoded GFX10 `T#` metadata.
pub(crate) fn resolve_compatible_dimension(
    info: &ImageDescriptorInfo,
    view_dimension: u32,
    decoded: Option<DecodedTsharp>,
    is_storage: bool,
) -> Option<(ImageDimension, vk::ImageViewType)> {
    let mut dim = match view_dimension {
        2 => ImageDimension::Dim1d,
        3 => ImageDimension::Dim1dArray,
        4 => ImageDimension::Dim2d,
        5 | 9 | 10 => ImageDimension::Dim2dArray,
        6 => ImageDimension::Dim2dMs,
        7 => ImageDimension::Dim2dMsArray,
        8 => ImageDimension::Dim3d,
        _ => {
            if let Some(d) = decoded {
                d.image_type.to_bindless_dimension()
            } else if info.is_volume {
                ImageDimension::Dim3d
            } else if info.image_type == vk::ImageType::TYPE_1D {
                if info.array_layers > 1 {
                    ImageDimension::Dim1dArray
                } else {
                    ImageDimension::Dim1d
                }
            } else if info.samples != vk::SampleCountFlags::TYPE_1 {
                if info.array_layers > 1 {
                    ImageDimension::Dim2dMsArray
                } else {
                    ImageDimension::Dim2dMs
                }
            } else if info.array_layers > 1 {
                ImageDimension::Dim2dArray
            } else {
                ImageDimension::Dim2d
            }
        }
    };

    if info.image_type == vk::ImageType::TYPE_1D {
        dim = if (matches!(dim, ImageDimension::Dim1dArray) || info.array_layers > 1) && is_storage
        {
            ImageDimension::Dim1dArray
        } else {
            ImageDimension::Dim1d
        };
    } else if info.samples != vk::SampleCountFlags::TYPE_1 {
        if is_storage {
            return None;
        }
        dim = if matches!(dim, ImageDimension::Dim2dArray | ImageDimension::Dim2dMsArray)
            || info.array_layers > 1
        {
            ImageDimension::Dim2dMsArray
        } else {
            ImageDimension::Dim2dMs
        };
    } else {
        if dim == ImageDimension::Dim2dMs {
            dim = ImageDimension::Dim2d;
        } else if dim == ImageDimension::Dim2dMsArray {
            dim = ImageDimension::Dim2dArray;
        }
        if info.image_type == vk::ImageType::TYPE_2D
            && matches!(
                dim,
                ImageDimension::Dim1d | ImageDimension::Dim1dArray | ImageDimension::Dim3d
            )
        {
            dim = if info.array_layers > 1 {
                ImageDimension::Dim2dArray
            } else {
                ImageDimension::Dim2d
            };
        }
        if info.image_type == vk::ImageType::TYPE_3D {
            // VUID-VkDescriptorImageInfo-imageView-06712: descriptor sets cannot bind a
            // `TYPE_2D_ARRAY` view of a `TYPE_3D` image (and `TYPE_2D` requires
            // `VK_EXT_image_2d_view_of_3d`). Keep 3D descriptor views strictly `TYPE_3D`;
            // 2D/2DArray slice views of 3D images are used for RTV attachments via
            // `VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`.
            dim = ImageDimension::Dim3d;
        }
    }

    let view_type = match dim {
        ImageDimension::Dim1d => vk::ImageViewType::TYPE_1D,
        ImageDimension::Dim1dArray => vk::ImageViewType::TYPE_1D_ARRAY,
        ImageDimension::Dim2dArray | ImageDimension::Dim2dMsArray => {
            vk::ImageViewType::TYPE_2D_ARRAY
        }
        ImageDimension::Dim3d => vk::ImageViewType::TYPE_3D,
        ImageDimension::Dim2d | ImageDimension::Dim2dMs => vk::ImageViewType::TYPE_2D,
    };
    Some((dim, view_type))
}

/// Builds a validated Set 0 `(ViewKey, binding)` from image metadata, explicit DXGI format,
/// and optional decoded GFX10 `T#`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bindless_view_key(
    device: &VulkanDevice,
    resource_id: ResourceId,
    info: &ImageDescriptorInfo,
    dxgi_format: u32,
    view_dimension: u32,
    decoded: Option<DecodedTsharp>,
    is_storage: bool,
    supports_format: impl FnOnce(vk::Format, vk::ImageUsageFlags) -> bool,
) -> Option<(ViewKey, u32)> {
    let (dim, view_type) = resolve_compatible_dimension(info, view_dimension, decoded, is_storage)?;

    let requested_fmt = if dxgi_format != 0 {
        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let fmt_support = unsafe {
            FormatSupport::probe(
                device.instance().raw(),
                device.physical_device(),
                device.caps(),
            )
        };
        dxgi_to_vk(dxgi_format, fmt_support)
            .ok()
            .map(|fi| fi.vk_format)
            .filter(|&f| f != vk::Format::UNDEFINED)
    } else {
        decoded.and_then(|d| gfx10_view_format_for_image(info.format, d.gfx10_format))
    };
    let target_usage = if is_storage {
        vk::ImageUsageFlags::STORAGE
    } else {
        vk::ImageUsageFlags::SAMPLED
    };
    let view_format = match requested_fmt {
        Some(fmt) if supports_format(fmt, target_usage) => fmt,
        _ => info.format,
    };

    // Single-aspect enforcement for depth-stencil sampled views (`VUID-01976`).
    let aspect_mask = if info.aspects.contains(vk::ImageAspectFlags::DEPTH) {
        let wants_stencil = matches!(
            dxgi_format,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
                | DXGI_FORMAT_X24_TYPELESS_G8_UINT
                | DXGI_FORMAT_X16_TYPELESS_G8_UINT
        ) || decoded.and_then(|d| gfx10_to_vk_format(d.gfx10_format))
            == Some(vk::Format::S8_UINT);
        if wants_stencil && info.aspects.contains(vk::ImageAspectFlags::STENCIL) {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else {
        info.aspects
    };

    let comp_class = if aspect_mask == vk::ImageAspectFlags::STENCIL {
        ComponentClass::Uint
    } else {
        component_class_for_format(view_format)
    };
    let binding = if is_storage {
        storage_binding(dim, comp_class)?
    } else {
        sampled_binding(dim, comp_class)?
    };

    let max_mips = info.mip_levels.max(1);
    let base_mip_level = decoded.map(|d| d.first_mip.min(max_mips - 1)).unwrap_or(0);
    // VUID-VkImageViewCreateInfo-image-04972: 2D/2DArray views of 3D images MUST have levelCount == 1.
    let level_count = if is_storage
        || info.samples != vk::SampleCountFlags::TYPE_1
        || (info.is_volume && view_type != vk::ImageViewType::TYPE_3D)
    {
        1
    } else {
        decoded
            .map(|d| d.mip_count.clamp(1, max_mips - base_mip_level))
            .unwrap_or(max_mips - base_mip_level)
    };
    let (base_array_layer, layer_count) = if view_type == vk::ImageViewType::TYPE_3D {
        // VUID-VkImageViewCreateInfo-imageViewType-04970: 3D views require base=0, count=1.
        (0, 1)
    } else {
        // VUID-VkImageViewCreateInfo-image-02724: 2D/2DArray views of 3D images are bounded by
        // the selected mip level's depth (`depth >> base_mip_level`), not mip-0 depth.
        let max_layers = if info.is_volume {
            (info.extent.depth >> base_mip_level.min(31)).max(1)
        } else {
            info.array_layers.max(1)
        };
        let base = decoded
            .map(|d| d.first_layer.min(max_layers - 1))
            .unwrap_or(0);
        let count = if matches!(
            view_type,
            vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D
        ) {
            1
        } else {
            decoded
                .map(|d| d.layer_count.clamp(1, max_layers - base))
                .unwrap_or(max_layers - base)
        };
        (base, count)
    };

    // Storage views MUST use identity swizzle and zero minLod (`VUID-02691`).
    let (swizzle, min_lod_bits) = if is_storage {
        ([vk::ComponentSwizzle::IDENTITY; 4], 0.0f32.to_bits())
    } else {
        let sw = decoded
            .map(|d| d.vk_swizzle_for_format(view_format))
            .unwrap_or([vk::ComponentSwizzle::IDENTITY; 4]);
        let clamped_min_lod = decoded
            .map(|d| d.min_lod.min((base_mip_level + level_count - 1) as f32))
            .unwrap_or(0.0);
        let min_lod_opt = match compute_effective_min_lod(
            base_mip_level,
            level_count,
            clamped_min_lod,
            0,
        ) {
            Ok(EffectiveMinLod::Clamped(v)) => Some(v),
            _ => None,
        };
        (sw, ViewKey::canonical_min_lod_bits(base_mip_level, min_lod_opt))
    };

    let key = ViewKey {
        resource_id,
        image_raw: vk::Handle::as_raw(info.image),
        dimension: dim,
        view_type,
        format: view_format,
        aspect_mask,
        base_mip_level,
        level_count,
        base_array_layer,
        layer_count,
        swizzle,
        min_lod_bits,
        needs_storage_slot: is_storage,
    };
    Some((key, binding))
}

pub(crate) fn component_class_for_format(format: vk::Format) -> ComponentClass {
    match format {
        vk::Format::R8_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::R16_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R64_UINT => ComponentClass::Uint,
        vk::Format::R8_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R64_SINT => ComponentClass::Sint,
        _ => ComponentClass::Float,
    }
}

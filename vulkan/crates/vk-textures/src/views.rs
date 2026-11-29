//! Exact absolute `VkImageViewMinLodCreateInfoEXT::minLod`, fallback `baseMipLevel`
//! shifting, RAII `OwnedImageView`, and Set 0 sampled / `R32_UINT` / `R64_UINT` (Binding 29)
//! bindless views (plan §3.4).

use std::sync::Arc;

use ash::vk;
use vk_backend::{
    BINDING_STORAGE_2D_R64UI, BindlessAllocator, BindlessDescriptorSet, ComponentClass,
    DeviceCapabilities, EffectiveMinLod, ImageDimension, SlotHandle, ViewKey, VulkanDevice,
    compute_effective_min_lod, create_image_view_with_min_lod, r32ui_binding, r64ui_binding,
    sampled_binding, storage_binding,
};
use vk_cmd_ir::ResourceId;

use crate::error::TextureError;
use crate::format::is_r64ui_atomic_format;

/// Planned `minLod` clamping strategy for a sampled image view (`VUID-06456` compliant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MinLodStrategy {
    /// No clamp needed (`effective_min_lod <= base_mip`).
    Unclamped,
    /// Hardware `VK_EXT_image_view_min_lod` absolute clamp strictly in `(base_mip, last_mip]`.
    ExtImageViewMinLod(f32),
    /// Capability fallback when `!caps.image_view_min_lod`: integer `baseMipLevel` shift.
    FallbackBaseMipShift {
        /// Shifted `baseMipLevel` (`floor(effective_min_lod)`).
        shifted_base_mip: u32,
        /// Adjusted `levelCount` (`>= 1`).
        shifted_level_count: u32,
    },
    /// Accessible mip range is empty (`effective_min_lod > last_mip`): retain in `pending_stream`
    /// rather than producing an illegal `minLod`.
    PendingEmpty,
}

/// Plans the exact VUID-06456-safe `minLod` strategy in **absolute image mip space** for a
/// sampled image view.
pub fn plan_sampled_view_min_lod(
    caps: &DeviceCapabilities,
    base_mip: u32,
    level_count: u32,
    tsharp_min_lod: f32,
    lowest_resident_mip: u32,
) -> Result<MinLodStrategy, TextureError> {
    plan_min_lod_strategy(
        caps.image_view_min_lod,
        base_mip,
        level_count,
        tsharp_min_lod,
        lowest_resident_mip,
    )
}

/// Pure capability-flag implementation of [`plan_sampled_view_min_lod`].
pub fn plan_min_lod_strategy(
    supports_image_view_min_lod: bool,
    base_mip: u32,
    level_count: u32,
    tsharp_min_lod: f32,
    lowest_resident_mip: u32,
) -> Result<MinLodStrategy, TextureError> {
    let eff =
        compute_effective_min_lod(base_mip, level_count, tsharp_min_lod, lowest_resident_mip)?;
    Ok(match eff {
        EffectiveMinLod::Unclamped => MinLodStrategy::Unclamped,
        EffectiveMinLod::PendingEmpty => MinLodStrategy::PendingEmpty,
        EffectiveMinLod::Clamped(min_lod) => {
            if supports_image_view_min_lod {
                MinLodStrategy::ExtImageViewMinLod(min_lod)
            } else {
                let last_mip = base_mip + level_count - 1;
                let shifted_base_mip = (min_lod.floor() as u32).min(last_mip);
                let delta = shifted_base_mip.saturating_sub(base_mip);
                let shifted_level_count = level_count.saturating_sub(delta).max(1);
                MinLodStrategy::FallbackBaseMipShift {
                    shifted_base_mip,
                    shifted_level_count,
                }
            }
        }
    })
}

/// RAII owner of a `vk::ImageView` and its deduplication [`ViewKey`].
///
/// Automatically destroys the `vk::ImageView` on `Drop` so no Vulkan view handles leak.
pub struct OwnedImageView {
    device: Arc<VulkanDevice>,
    view: vk::ImageView,
    key: ViewKey,
}

impl OwnedImageView {
    /// Returns the raw `vk::ImageView` handle.
    #[inline]
    pub fn raw(&self) -> vk::ImageView {
        self.view
    }

    /// Returns the [`ViewKey`] used to create this view.
    #[inline]
    pub fn key(&self) -> &ViewKey {
        &self.key
    }
}

impl Drop for OwnedImageView {
    fn drop(&mut self) {
        // SAFETY: `self.view` was created from `self.device` and is destroyed once on Drop.
        unsafe {
            self.device.raw().destroy_image_view(self.view, None);
        }
    }
}

/// Parameters for creating a sampled [`OwnedImageView`] with exact absolute `minLod`.
#[derive(Clone, Copy, Debug)]
pub struct SampledViewDesc {
    /// Monotonic resource ID (prevents VA-reuse key collisions per §3.10 #7).
    pub resource_id: ResourceId,
    /// Target `vk::Image`.
    pub image: vk::Image,
    /// Bindless image dimension space.
    pub dimension: ImageDimension,
    /// Vulkan image view type.
    pub view_type: vk::ImageViewType,
    /// Vulkan view format.
    pub format: vk::Format,
    /// Subresource aspect mask.
    pub aspect_mask: vk::ImageAspectFlags,
    /// First mip level (`baseMipLevel`).
    pub base_mip_level: u32,
    /// Mip level count (`levelCount`, must be explicit and `> 0`).
    pub level_count: u32,
    /// First array layer (`baseArrayLayer`).
    pub base_array_layer: u32,
    /// Array layer count (`layerCount`, must be explicit and `> 0`).
    pub layer_count: u32,
    /// Component swizzle mapping `[r, g, b, a]`.
    pub swizzle: [vk::ComponentSwizzle; 4],
    /// T# absolute `MIN_LOD` clamp.
    pub tsharp_min_lod: f32,
    /// Lowest resident mip of the backing texture.
    pub lowest_resident_mip: u32,
    /// Whether this view will share a storage-capable bindless slot (`1..storage_capacity`).
    pub needs_storage_slot: bool,
}

/// Creates a sampled [`OwnedImageView`] honoring `VkImageViewMinLodCreateInfoEXT` (or integer
/// `baseMipLevel` fallback when `!caps.image_view_min_lod`).
///
/// Returns `Ok(None)` when the accessible mip range is empty (`PendingEmpty`), signaling the
/// caller to keep the descriptor slot in `texture_waiting` rather than issuing an invalid `minLod`.
///
/// # Safety
/// `desc.image` must be a live `VkImage` created from `device` whose mip/layer extents and
/// format/usage satisfy Vulkan image view creation rules.
pub unsafe fn create_sampled_view(
    device: Arc<VulkanDevice>,
    desc: SampledViewDesc,
) -> Result<Option<OwnedImageView>, TextureError> {
    let eff = compute_effective_min_lod(
        desc.base_mip_level,
        desc.level_count,
        desc.tsharp_min_lod,
        desc.lowest_resident_mip,
    )?;
    let min_lod_opt = match eff {
        EffectiveMinLod::PendingEmpty => return Ok(None),
        EffectiveMinLod::Unclamped => None,
        EffectiveMinLod::Clamped(v) => Some(v),
    };

    let key = ViewKey {
        resource_id: desc.resource_id,
        image_raw: vk::Handle::as_raw(desc.image),
        dimension: desc.dimension,
        view_type: desc.view_type,
        format: desc.format,
        aspect_mask: desc.aspect_mask,
        base_mip_level: desc.base_mip_level,
        level_count: desc.level_count,
        base_array_layer: desc.base_array_layer,
        layer_count: desc.layer_count,
        swizzle: desc.swizzle,
        min_lod_bits: ViewKey::canonical_min_lod_bits(desc.base_mip_level, min_lod_opt),
        needs_storage_slot: desc.needs_storage_slot,
    };

    // SAFETY: Caller guarantees `desc.image` is valid and matches `key`.
    let view = unsafe { create_image_view_with_min_lod(&device, desc.image, &key)? };
    Ok(Some(OwnedImageView { device, view, key }))
}

/// Creates a single-mip `VK_FORMAT_R32_UINT` storage image view for Set 0 Binding 4 (2D) or
/// Binding 7 (3D) 32-bit image atomics.
///
/// # Safety
/// `image` must be a live `VkImage` created from `device` with `STORAGE` usage and `R32_UINT`
/// format compatibility.
pub unsafe fn create_storage_r32ui_view(
    device: Arc<VulkanDevice>,
    resource_id: ResourceId,
    image: vk::Image,
    dimension: ImageDimension,
    mip_level: u32,
    base_array_layer: u32,
    layer_count: u32,
) -> Result<OwnedImageView, TextureError> {
    if r32ui_binding(dimension).is_none() {
        return Err(TextureError::InvalidView(format!(
            "R32_UINT atomic storage view only supports 2D/3D dimensions, got {dimension:?}"
        )));
    }
    if layer_count == 0 {
        return Err(TextureError::InvalidView(
            "storage view layer_count must be > 0".into(),
        ));
    }
    if dimension == ImageDimension::Dim3d && (base_array_layer != 0 || layer_count != 1) {
        return Err(TextureError::InvalidView(format!(
            "3D storage view requires base_array_layer == 0 && layer_count == 1 (got base={base_array_layer}, count={layer_count}, VUID-04970)"
        )));
    }
    let view_type = match dimension {
        ImageDimension::Dim2d => vk::ImageViewType::TYPE_2D,
        ImageDimension::Dim3d => vk::ImageViewType::TYPE_3D,
        _ => unreachable!(),
    };
    let key = ViewKey {
        resource_id,
        image_raw: vk::Handle::as_raw(image),
        dimension,
        view_type,
        format: vk::Format::R32_UINT,
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: mip_level,
        level_count: 1,
        base_array_layer,
        layer_count,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        min_lod_bits: 0.0f32.to_bits(),
        needs_storage_slot: true,
    };
    // SAFETY: Caller guarantees `image` is live and compatible with `R32_UINT` storage view.
    let view = unsafe { create_image_view_with_min_lod(&device, image, &key)? };
    Ok(OwnedImageView { device, view, key })
}

/// Creates a 2D `VK_FORMAT_R64_UINT` storage image view for Set 0 **Binding 29** (64-bit
/// image atomics), strictly gated on `device.caps().shader_image_atomic_int64`.
///
/// # Safety
/// `image` must be a live 2D `VkImage` created from `device` with `STORAGE` usage and
/// `VK_FORMAT_R64_UINT` format compatibility.
pub unsafe fn create_storage_r64ui_view(
    device: Arc<VulkanDevice>,
    resource_id: ResourceId,
    image: vk::Image,
    mip_level: u32,
) -> Result<OwnedImageView, TextureError> {
    if !device.caps().shader_image_atomic_int64 {
        return Err(TextureError::InvalidView(
            "R64_UINT Binding 29 storage view requires VK_EXT_shader_image_atomic_int64".into(),
        ));
    }
    debug_assert_eq!(
        r64ui_binding(ImageDimension::Dim2d),
        Some(BINDING_STORAGE_2D_R64UI)
    );
    let key = ViewKey {
        resource_id,
        image_raw: vk::Handle::as_raw(image),
        dimension: ImageDimension::Dim2d,
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R64_UINT,
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: mip_level,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        min_lod_bits: 0.0f32.to_bits(),
        needs_storage_slot: true,
    };
    // SAFETY: Caller guarantees `image` is a live 2D `R64_UINT` storage image.
    let view = unsafe { create_image_view_with_min_lod(&device, image, &key)? };
    Ok(OwnedImageView { device, view, key })
}

/// Allocates/deduplicates a Set 0 bindless slot and writes `view` into the matching sampled
/// image binding (`0`, `3`, `5`, `6`, or `20..=25`).
///
/// Always updates the sampled descriptor binding when `is_new || view.key.needs_storage_slot`
/// so shared sampled+storage views bound to both a sampled and storage binding never skip
/// the second descriptor write.
///
/// # Safety
/// `view` must remain alive while any submitted command buffer references the descriptor slot.
pub unsafe fn bind_sampled_view(
    allocator: &mut BindlessAllocator,
    set0: &BindlessDescriptorSet,
    view: &OwnedImageView,
    component_class: ComponentClass,
    image_layout: vk::ImageLayout,
    timeline_val: u64,
) -> Result<SlotHandle, TextureError> {
    let binding = sampled_binding(view.key.dimension, component_class).ok_or_else(|| {
        TextureError::InvalidView(format!(
            "dimension {:?} has no sampled binding in Set 0",
            view.key.dimension
        ))
    })?;
    let (slot, is_new) = allocator.acquire_view(view.key, timeline_val)?;
    if is_new || view.key.needs_storage_slot {
        // SAFETY: Caller upholds view lifetime and update-after-bind synchronization.
        unsafe {
            set0.write_sampled_image(binding, slot.index, view.raw(), image_layout)?;
        }
    }
    Ok(slot)
}

/// Allocates/deduplicates a Set 0 storage-capable slot and writes `view` into a `STORAGE_IMAGE`
/// binding (typed `8..=19`/`26..=28`, `r32ui` `4`/`7`, or `r64ui` `29`).
///
/// Validates `view.key.needs_storage_slot == true` (preventing OOB storage descriptor writes),
/// enforces exact format/dimension matching for `r32ui` (`R32_UINT`) and Binding 29 (`R64_UINT`,
/// `Dim2d`), and always performs the storage descriptor write even when sharing a slot already
/// bound to a sampled binding.
///
/// # Safety
/// - `view` must remain alive while any submitted command buffer references the descriptor slot.
/// - `binding` must be enabled in `set0`'s layout and accept `STORAGE_IMAGE` descriptors.
pub unsafe fn bind_storage_view(
    device: &VulkanDevice,
    allocator: &mut BindlessAllocator,
    set0: &BindlessDescriptorSet,
    view: &OwnedImageView,
    binding: u32,
    timeline_val: u64,
) -> Result<SlotHandle, TextureError> {
    if !view.key.needs_storage_slot {
        return Err(TextureError::InvalidView(
            "bind_storage_view requires ViewKey::needs_storage_slot == true to guarantee slot.index < storage_capacity".into(),
        ));
    }
    if binding == BINDING_STORAGE_2D_R64UI {
        if !device.caps().shader_image_atomic_int64 {
            return Err(TextureError::InvalidView(
                "cannot bind Binding 29 R64_UINT without shader_image_atomic_int64".into(),
            ));
        }
        if r64ui_binding(view.key.dimension) != Some(binding)
            || !is_r64ui_atomic_format(view.key.format)
        {
            return Err(TextureError::InvalidView(format!(
                "Binding 29 requires Dim2d + R64_UINT (got {:?}, {:?})",
                view.key.dimension, view.key.format
            )));
        }
    } else if r32ui_binding(view.key.dimension) == Some(binding) {
        if view.key.format != vk::Format::R32_UINT {
            return Err(TextureError::InvalidView(format!(
                "r32ui atomic binding {binding} requires VK_FORMAT_R32_UINT (got {:?})",
                view.key.format
            )));
        }
    } else {
        let valid_typed = [ComponentClass::Float, ComponentClass::Uint, ComponentClass::Sint]
            .into_iter()
            .any(|c| storage_binding(view.key.dimension, c) == Some(binding));
        if !valid_typed {
            return Err(TextureError::InvalidView(format!(
                "binding {binding} is not a valid Set 0 storage binding for {:?}",
                view.key.dimension
            )));
        }
    }

    let (slot, _is_new) = allocator.acquire_view(view.key, timeline_val)?;
    let img_info = [vk::DescriptorImageInfo::default()
        .image_view(view.raw())
        .image_layout(vk::ImageLayout::GENERAL)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(set0.set())
        .dst_binding(binding)
        .dst_array_element(slot.index)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(&img_info)];
    // SAFETY: `set0`, `binding`, `slot.index` (`< storage_capacity`), and `view` are valid and
    // synchronized by caller.
    unsafe {
        device.raw().update_descriptor_sets(&write, &[]);
    }
    Ok(slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_lod_absolute_coordinate_space_and_fallback_strategy() {
        // Unclamped when lowest_resident_mip <= base_mip and tsharp_min_lod <= base_mip.
        assert_eq!(
            plan_min_lod_strategy(true, 2, 4, 1.5, 1).unwrap(),
            MinLodStrategy::Unclamped
        );
        // Fractional clamp strictly inside (base_mip, last_mip] with EXT enabled.
        assert_eq!(
            plan_min_lod_strategy(true, 1, 5, 2.75, 2).unwrap(),
            MinLodStrategy::ExtImageViewMinLod(2.75)
        );
        // Same fractional clamp WITHOUT EXT -> integer baseMipLevel fallback (floor(2.75) = 2, count 4).
        assert_eq!(
            plan_min_lod_strategy(false, 1, 5, 2.75, 2).unwrap(),
            MinLodStrategy::FallbackBaseMipShift {
                shifted_base_mip: 2,
                shifted_level_count: 4,
            }
        );
        // Partial residency dominates smaller tsharp_min_lod.
        assert_eq!(
            plan_min_lod_strategy(true, 0, 7, 0.5, 4).unwrap(),
            MinLodStrategy::ExtImageViewMinLod(4.0)
        );
        // Top-only view (mips 0..=1) when lowest_resident_mip == 3 -> PendingEmpty!
        assert_eq!(
            plan_min_lod_strategy(true, 0, 2, 0.0, 3).unwrap(),
            MinLodStrategy::PendingEmpty
        );
    }
}

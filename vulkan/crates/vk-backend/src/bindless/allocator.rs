//! Generational `BindlessAllocator`, refcounted `ViewKey` deduplication, pressure GC,
//! and `VkImageViewMinLodCreateInfoEXT` absolute image mip clamping (plan §3.4 & §4.2).

use std::collections::VecDeque;

use ash::vk;
use rustc_hash::FxHashMap;
use vk_cmd_ir::ResourceId;

use super::{BindlessConfig, ImageDimension};
use crate::device::VulkanDevice;
use crate::error::{BackendError, VkResultExt};


/// Result of computing effective absolute `minLod` for a partially-resident image view
/// (`VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456`, plan §3.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EffectiveMinLod {
    /// No clamp needed (`effective_min_lod <= base_mip`).
    Unclamped,
    /// Absolute image mip index strictly in `(base_mip, base_mip + level_count - 1]`.
    Clamped(f32),
    /// Accessible mip range is empty (`effective_min_lod > base_mip + level_count - 1`):
    /// retain as `pending_stream` instead of clamping past `last_mip`.
    PendingEmpty,
}

/// Computes the VUID-06456-safe **absolute image mip index** for `VkImageViewMinLodCreateInfoEXT`.
///
/// All inputs are in absolute image mip space:
/// `effective = max(tsharp_min_lod, lowest_resident_mip as f32)`.
pub fn compute_effective_min_lod(
    base_mip: u32,
    level_count: u32,
    tsharp_min_lod: f32,
    lowest_resident_mip: u32,
) -> Result<EffectiveMinLod, BackendError> {
    if level_count == 0 {
        return Err(BackendError::Layout(
            "image view level_count must be > 0".into(),
        ));
    }
    if !tsharp_min_lod.is_finite() || tsharp_min_lod < 0.0 {
        return Err(BackendError::Layout(format!(
            "invalid tsharp_min_lod value: {tsharp_min_lod}"
        )));
    }
    let last_mip = base_mip
        .checked_add(level_count - 1)
        .ok_or_else(|| BackendError::Layout("base_mip + level_count overflow".into()))?;
    let effective = tsharp_min_lod.max(lowest_resident_mip as f32);
    if effective > last_mip as f32 {
        Ok(EffectiveMinLod::PendingEmpty)
    } else if effective > base_mip as f32 {
        Ok(EffectiveMinLod::Clamped(effective))
    } else {
        Ok(EffectiveMinLod::Unclamped)
    }
}

/// Deduplication key for a bindless `VkImageView` (preserving absolute `minLod`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewKey {
    /// Monotonic resource ID (prevents VA-reuse aliasing collisions per §3.10 #7).
    pub resource_id: ResourceId,
    /// Raw `VkImage` handle (`vk::Handle::as_raw(image)`).
    pub image_raw: u64,
    /// Bindless image dimension space.
    pub dimension: ImageDimension,
    /// Vulkan image view type.
    pub view_type: vk::ImageViewType,
    /// View format.
    pub format: vk::Format,
    /// Subresource aspect mask.
    pub aspect_mask: vk::ImageAspectFlags,
    /// First mip level of the view (`baseMipLevel`).
    pub base_mip_level: u32,
    /// Number of mip levels in the view (`levelCount`).
    pub level_count: u32,
    /// First array layer (`baseArrayLayer`).
    pub base_array_layer: u32,
    /// Number of array layers (`layerCount`).
    pub layer_count: u32,
    /// Component swizzle mapping `[r, g, b, a]`.
    pub swizzle: [vk::ComponentSwizzle; 4],
    /// Canonicalized `f32::to_bits()` of absolute `minLod` (`0.0f32.to_bits()` when unclamped).
    pub min_lod_bits: u32,
    /// Whether this slot must live inside `1..storage_capacity` to bind storage views.
    pub needs_storage_slot: bool,
}

impl ViewKey {
    /// Encodes a canonical `minLod` float (`<= base_mip` canonicalizes to `0.0`).
    #[inline]
    pub fn canonical_min_lod_bits(base_mip_level: u32, min_lod: Option<f32>) -> u32 {
        match min_lod {
            Some(v) if v.is_finite() && v > base_mip_level as f32 => v.to_bits(),
            _ => 0.0f32.to_bits(),
        }
    }

    /// Returns the absolute `minLod` value if clamped above `base_mip_level`.
    #[inline]
    pub fn min_lod(&self) -> Option<f32> {
        let v = f32::from_bits(self.min_lod_bits);
        (v > self.base_mip_level as f32).then_some(v)
    }
}

/// Creates a live `vk::ImageView` from `key`, chaining `VkImageViewMinLodCreateInfoEXT`
/// with absolute `minLod` when supported (`VUID-06456` validated), or falling back to
/// integer `baseMipLevel` shifting when `VK_EXT_image_view_min_lod` is absent.
///
/// Rejects `VK_REMAINING_MIP_LEVELS`, `VK_REMAINING_ARRAY_LAYERS`, and non-finite/negative
/// `min_lod_bits` so `VUID-06456` bounds are never silently bypassed.
///
/// # Safety
/// `image` must be a valid `VkImage` created from `device` with mip/layer extents covering
/// `key`'s subresource range and compatible format/usage.
pub unsafe fn create_image_view_with_min_lod(
    device: &VulkanDevice,
    image: vk::Image,
    key: &ViewKey,
) -> Result<vk::ImageView, BackendError> {
    if key.level_count == 0
        || key.level_count == vk::REMAINING_MIP_LEVELS
        || key.layer_count == 0
        || key.layer_count == vk::REMAINING_ARRAY_LAYERS
    {
        return Err(BackendError::Layout(
            "image view level_count and layer_count must be explicit non-zero counts (not REMAINING_*)".into(),
        ));
    }
    let last_mip = key
        .base_mip_level
        .checked_add(key.level_count - 1)
        .ok_or_else(|| BackendError::Layout("base_mip_level + level_count overflow".into()))?;

    let raw_min_lod = f32::from_bits(key.min_lod_bits);
    if !raw_min_lod.is_finite() || raw_min_lod < 0.0 {
        return Err(BackendError::Layout(format!(
            "invalid non-finite or negative ViewKey::min_lod_bits ({raw_min_lod})"
        )));
    }

    let mut base_mip = key.base_mip_level;
    let mut level_count = key.level_count;
    let mut min_lod_ci = vk::ImageViewMinLodCreateInfoEXT::default();
    let mut chain_min_lod = false;

    if raw_min_lod > key.base_mip_level as f32 {
        if raw_min_lod > last_mip as f32 {
            return Err(BackendError::Layout(format!(
                "minLod {raw_min_lod} exceeds last_mip {last_mip} (VUID-06456)"
            )));
        }
        if device.caps().image_view_min_lod {
            min_lod_ci = min_lod_ci.min_lod(raw_min_lod);
            chain_min_lod = true;
        } else {
            let shifted = (raw_min_lod.floor() as u32).min(last_mip);
            let delta = shifted.saturating_sub(base_mip);
            base_mip = shifted;
            level_count = level_count.saturating_sub(delta).max(1);
        }
    }

    let components = vk::ComponentMapping {
        r: key.swizzle[0],
        g: key.swizzle[1],
        b: key.swizzle[2],
        a: key.swizzle[3],
    };
    let subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(key.aspect_mask)
        .base_mip_level(base_mip)
        .level_count(level_count)
        .base_array_layer(key.base_array_layer)
        .layer_count(key.layer_count);

    let mut ci = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(key.view_type)
        .format(key.format)
        .components(components)
        .subresource_range(subresource_range);
    if chain_min_lod {
        ci = ci.push_next(&mut min_lod_ci);
    }

    // SAFETY: `image` is owned by caller; `min_lod_ci` is validated against `last_mip` and extension support.
    unsafe {
        device
            .raw()
            .create_image_view(&ci, None)
            .vk_ctx("vkCreateImageView")
    }
}

/// Generational handle to a bindless descriptor slot (`index == 0` is always reserved for fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotHandle {
    /// Descriptor array index (`>= 1`).
    pub index: u32,
    /// Monotonic slot generation preventing stale-index reuse races.
    pub generation: u32,
}

#[derive(Clone, Debug)]
struct DimensionPool {
    capacity: u32,
    storage_capacity: u32,
    generations: Vec<u32>,
    free_storage: Vec<u32>,
    free_sampled_only: Vec<u32>,
}

impl DimensionPool {
    fn new(capacity: u32, storage_capacity: u32) -> Self {
        let cap = capacity.max(1);
        let stor = storage_capacity.min(cap).max(1);
        let mut free_storage = Vec::with_capacity(stor.saturating_sub(1) as usize);
        for idx in (1..stor).rev() {
            free_storage.push(idx);
        }
        let mut free_sampled_only = Vec::with_capacity(cap.saturating_sub(stor) as usize);
        for idx in (stor..cap).rev() {
            free_sampled_only.push(idx);
        }
        Self {
            capacity: cap,
            storage_capacity: stor,
            generations: vec![1; cap as usize],
            free_storage,
            free_sampled_only,
        }
    }

    fn alloc(&mut self, needs_storage: bool) -> Option<SlotHandle> {
        let idx = if needs_storage {
            self.free_storage.pop()?
        } else {
            self.free_sampled_only
                .pop()
                .or_else(|| self.free_storage.pop())?
        };
        Some(SlotHandle {
            index: idx,
            generation: self.generations[idx as usize],
        })
    }

    fn recycle(&mut self, handle: SlotHandle) -> bool {
        let idx = handle.index as usize;
        if handle.index == 0 || idx >= self.generations.len() {
            return false;
        }
        if self.generations[idx] != handle.generation {
            return false;
        }
        self.generations[idx] = self.generations[idx].wrapping_add(1).max(1);
        if handle.index < self.storage_capacity {
            self.free_storage.push(handle.index);
        } else {
            self.free_sampled_only.push(handle.index);
        }
        true
    }

    fn free_count(&self) -> usize {
        self.free_storage.len() + self.free_sampled_only.len()
    }
}

#[derive(Clone, Copy, Debug)]
struct ViewEntry {
    slot: SlotHandle,
    ref_count: u32,
    last_used_timeline: u64,
}

#[derive(Clone, Copy, Debug)]
struct RetiredSlot {
    dimension: Option<ImageDimension>, // `None` => sampler pool
    handle: SlotHandle,
    retire_timeline: u64,
}

/// Generational bindless slot allocator with refcounted [`ViewKey`] deduplication and
/// timeline-safe pressure GC hooks (plan §4.2).
pub struct BindlessAllocator {
    dim_pools: [DimensionPool; 7],
    sampler_pool: DimensionPool,
    views: FxHashMap<ViewKey, ViewEntry>,
    retired: VecDeque<RetiredSlot>,
}

impl BindlessAllocator {
    /// Creates a [`BindlessAllocator`] sized to `config`'s per-dimension and sampler capacities.
    pub fn new(config: &BindlessConfig) -> Self {
        let dim_pools = std::array::from_fn(|i| {
            let dim = ImageDimension::ALL[i];
            DimensionPool::new(config.image_capacity(dim), config.storage_capacity(dim))
        });
        let sampler_pool = DimensionPool::new(config.sampler_capacity(), 1);
        Self {
            dim_pools,
            sampler_pool,
            views: FxHashMap::default(),
            retired: VecDeque::new(),
        }
    }

    /// Acquires or deduplicates a bindless slot for `key`, incrementing its refcount and
    /// recording `timeline_val`. Returns `(slot, is_newly_allocated)`.
    pub fn acquire_view(
        &mut self,
        key: ViewKey,
        timeline_val: u64,
    ) -> Result<(SlotHandle, bool), BackendError> {
        if let Some(entry) = self.views.get_mut(&key) {
            entry.ref_count = entry.ref_count.saturating_add(1);
            entry.last_used_timeline = entry.last_used_timeline.max(timeline_val);
            return Ok((entry.slot, false));
        }

        let pool = &mut self.dim_pools[key.dimension as usize];
        let slot = pool
            .alloc(key.needs_storage_slot)
            .ok_or(BackendError::BindlessExhausted {
                kind: "image_view",
                capacity: pool.capacity,
            })?;
        self.views.insert(
            key,
            ViewEntry {
                slot,
                ref_count: 1,
                last_used_timeline: timeline_val,
            },
        );
        Ok((slot, true))
    }

    /// Decrements `key`'s refcount and updates `last_used_timeline`.
    ///
    /// When refcount reaches `0`, the entry remains cached for deduplication until either
    /// [`Self::evict_view`] or [`Self::reclaim_under_pressure`] releases it after GPU completion.
    pub fn release_view(&mut self, key: &ViewKey, last_used_timeline: u64) -> Option<u32> {
        let entry = self.views.get_mut(key)?;
        entry.ref_count = entry.ref_count.saturating_sub(1);
        entry.last_used_timeline = entry.last_used_timeline.max(last_used_timeline);
        Some(entry.ref_count)
    }

    /// Explicitly removes a `0`-refcount `key` from the deduplication cache and schedules
    /// its slot for recycling once `completed_timeline >= retire_timeline`.
    pub fn evict_view(&mut self, key: &ViewKey, retire_timeline: u64) -> Option<SlotHandle> {
        let can_remove = self.views.get(key).is_some_and(|e| e.ref_count == 0);
        if !can_remove {
            return None;
        }
        let entry = self.views.remove(key)?;
        self.retired.push_back(RetiredSlot {
            dimension: Some(key.dimension),
            handle: entry.slot,
            retire_timeline: retire_timeline.max(entry.last_used_timeline),
        });
        Some(entry.slot)
    }

    /// Allocates a bindless sampler slot (`>= 1`).
    pub fn alloc_sampler(&mut self) -> Result<SlotHandle, BackendError> {
        self.sampler_pool
            .alloc(false)
            .ok_or(BackendError::BindlessExhausted {
                kind: "sampler",
                capacity: self.sampler_pool.capacity,
            })
    }

    /// Schedules a sampler slot for recycling after `retire_timeline` completes on GPU.
    pub fn retire_sampler(&mut self, handle: SlotHandle, retire_timeline: u64) {
        self.retired.push_back(RetiredSlot {
            dimension: None,
            handle,
            retire_timeline,
        });
    }

    /// Recycles all retired slots whose `retire_timeline <= completed_timeline`.
    pub fn gc_retired(&mut self, completed_timeline: u64) -> usize {
        let mut recycled = 0usize;
        let mut remaining = VecDeque::with_capacity(self.retired.len());
        while let Some(item) = self.retired.pop_front() {
            if item.retire_timeline <= completed_timeline {
                let ok = match item.dimension {
                    Some(dim) => self.dim_pools[dim as usize].recycle(item.handle),
                    None => self.sampler_pool.recycle(item.handle),
                };
                if ok {
                    recycled += 1;
                }
            } else {
                remaining.push_back(item);
            }
        }
        self.retired = remaining;
        recycled
    }

    /// Pressure-GC hook: first runs [`Self::gc_retired`], then evicts oldest zero-refcount
    /// cached views in `dimension` whose `last_used_timeline <= completed_timeline` until
    /// `target_free` slots are available.
    ///
    /// When `needs_storage` is `true`, tracks and evicts strictly from the storage-capable
    /// index range (`1..storage_capacity`) so storage exhaustion is reclaimed even when
    /// sampled-only slots remain free.
    pub fn reclaim_under_pressure(
        &mut self,
        dimension: ImageDimension,
        needs_storage: bool,
        target_free: usize,
        completed_timeline: u64,
    ) -> Vec<(ViewKey, SlotHandle)> {
        self.gc_retired(completed_timeline);
        let pool_idx = dimension as usize;
        let storage_cap = self.dim_pools[pool_idx].storage_capacity;
        let current_free = |pool: &DimensionPool| {
            if needs_storage {
                pool.free_storage.len()
            } else {
                pool.free_count()
            }
        };
        if current_free(&self.dim_pools[pool_idx]) >= target_free {
            return Vec::new();
        }

        let mut victims: Vec<(u64, ViewKey)> = self
            .views
            .iter()
            .filter(|(k, e)| {
                k.dimension == dimension
                    && e.ref_count == 0
                    && e.last_used_timeline <= completed_timeline
                    && (!needs_storage || e.slot.index < storage_cap)
            })
            .map(|(k, e)| (e.last_used_timeline, *k))
            .collect();
        victims.sort_unstable_by_key(|(tl, _)| *tl);

        let mut evicted = Vec::new();
        for (_, key) in victims {
            if current_free(&self.dim_pools[pool_idx]) >= target_free {
                break;
            }
            if let Some(entry) = self.views.remove(&key) {
                self.dim_pools[pool_idx].recycle(entry.slot);
                evicted.push((key, entry.slot));
            }
        }
        evicted
    }

    /// Returns the number of immediately available free storage-capable slots in `dimension`.
    #[inline]
    pub fn free_storage_slots(&self, dimension: ImageDimension) -> usize {
        self.dim_pools[dimension as usize].free_storage.len()
    }

    /// Returns the number of immediately available free slots in `dimension`.
    #[inline]
    pub fn free_image_slots(&self, dimension: ImageDimension) -> usize {
        self.dim_pools[dimension as usize].free_count()
    }

    /// Returns the number of active cached [`ViewKey`] entries.
    #[inline]
    pub fn cached_view_count(&self) -> usize {
        self.views.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindless::{
        BINDING_SAMPLED_2D, FIRST_TYPED_STORAGE_BINDING, default_binding_counts,
    };

    fn sample_view_key(res_id: u64, min_lod: Option<f32>, storage: bool) -> ViewKey {
        ViewKey {
            resource_id: ResourceId(res_id),
            image_raw: res_id * 0x100,
            dimension: ImageDimension::Dim2d,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 1,
            level_count: 4,
            base_array_layer: 0,
            layer_count: 1,
            swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            min_lod_bits: ViewKey::canonical_min_lod_bits(1, min_lod),
            needs_storage_slot: storage,
        }
    }

    #[test]
    fn effective_min_lod_enforces_absolute_mip_bounds() {
        // base_mip=2, level_count=4 => valid mip range [2..=5]
        assert_eq!(
            compute_effective_min_lod(2, 4, 0.0, 0).unwrap(),
            EffectiveMinLod::Unclamped
        );
        assert_eq!(
            compute_effective_min_lod(2, 4, 2.0, 1).unwrap(),
            EffectiveMinLod::Unclamped
        );
        assert_eq!(
            compute_effective_min_lod(2, 4, 2.5, 3).unwrap(),
            EffectiveMinLod::Clamped(3.0)
        );
        assert_eq!(
            compute_effective_min_lod(2, 4, 4.25, 3).unwrap(),
            EffectiveMinLod::Clamped(4.25)
        );
        assert_eq!(
            compute_effective_min_lod(2, 4, 5.0, 5).unwrap(),
            EffectiveMinLod::Clamped(5.0)
        );
        assert_eq!(
            compute_effective_min_lod(2, 4, 5.1, 2).unwrap(),
            EffectiveMinLod::PendingEmpty
        );
        assert_eq!(
            compute_effective_min_lod(2, 4, 0.0, 6).unwrap(),
            EffectiveMinLod::PendingEmpty
        );
    }

    #[test]
    fn allocator_dedups_view_keys_preserves_min_lod_and_reclaims_safely() {
        let mut cfg = BindlessConfig {
            update_after_bind: true,
            partially_bound: true,
            variable_descriptor_count: false,
            null_descriptor: true,
            shader_image_int64_atomics: true,
            ms_samples: [vk::SampleCountFlags::TYPE_1; 3],
            counts: default_binding_counts(),
        };
        cfg.counts[BINDING_SAMPLED_2D as usize] = 8;
        cfg.counts[FIRST_TYPED_STORAGE_BINDING as usize] = 4;

        let mut alloc = BindlessAllocator::new(&cfg);

        // Storage view gets index in 1..4; sampled-only prefers 4..8.
        let k_stor = sample_view_key(1, None, true);
        let (s_stor, is_new) = alloc.acquire_view(k_stor, 10).unwrap();
        assert!(is_new);
        assert!((1..4).contains(&s_stor.index));

        // Same key deduplicates.
        let (s_stor2, is_new2) = alloc.acquire_view(k_stor, 12).unwrap();
        assert!(!is_new2);
        assert_eq!(s_stor, s_stor2);

        // Distinct absolute minLod produces a distinct ViewKey & slot!
        let k_lod = sample_view_key(1, Some(2.5), false);
        let (s_lod, is_new_lod) = alloc.acquire_view(k_lod, 12).unwrap();
        assert!(is_new_lod);
        assert!((4..8).contains(&s_lod.index));
        assert_ne!(s_lod.index, s_stor.index);

        // Release k_lod and verify pressure GC respects completed_timeline.
        assert_eq!(alloc.release_view(&k_lod, 12), Some(0));
        assert!(
            alloc
                .reclaim_under_pressure(ImageDimension::Dim2d, false, 7, 11)
                .is_empty()
        );
        let evicted = alloc.reclaim_under_pressure(ImageDimension::Dim2d, false, 7, 12);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, k_lod);
        assert_eq!(evicted[0].1, s_lod);

        // Re-acquiring allocates same index with bumped generation!
        let (s_lod_reused, is_new_reused) = alloc.acquire_view(k_lod, 20).unwrap();
        assert!(is_new_reused);
        assert_eq!(s_lod_reused.index, s_lod.index);
        assert_eq!(s_lod_reused.generation, s_lod.generation + 1);
    }

    #[test]
    fn reclaim_under_pressure_reclaims_storage_slots_even_when_sampled_slots_are_free() {
        let mut cfg = BindlessConfig {
            update_after_bind: true,
            partially_bound: true,
            variable_descriptor_count: false,
            null_descriptor: true,
            shader_image_int64_atomics: false,
            ms_samples: [vk::SampleCountFlags::TYPE_1; 3],
            counts: default_binding_counts(),
        };
        cfg.counts[BINDING_SAMPLED_2D as usize] = 8; // 3..8 sampled-only (5 free)
        cfg.counts[FIRST_TYPED_STORAGE_BINDING as usize] = 3; // 1..3 storage (2 slots)

        let mut alloc = BindlessAllocator::new(&cfg);
        let s1 = sample_view_key(10, None, true);
        let s2 = sample_view_key(11, None, true);
        let samp = sample_view_key(12, None, false);

        alloc.acquire_view(s1, 5).unwrap();
        alloc.acquire_view(s2, 6).unwrap();
        alloc.acquire_view(samp, 1).unwrap();
        assert_eq!(alloc.free_storage_slots(ImageDimension::Dim2d), 0);

        assert_eq!(alloc.release_view(&samp, 1), Some(0));
        assert_eq!(alloc.release_view(&s1, 5), Some(0));

        // Even though sampled-only slots are free, requesting 1 free storage slot
        // MUST reclaim `s1` (index < 3) and NOT touch `samp`!
        let evicted = alloc.reclaim_under_pressure(ImageDimension::Dim2d, true, 1, 10);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, s1);
        assert_eq!(alloc.free_storage_slots(ImageDimension::Dim2d), 1);
    }
}

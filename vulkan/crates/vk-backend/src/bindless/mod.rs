//! Bindless Set 0 (`0..=29`), Unified `VkPipelineLayout` (`Full160` vs `TailUbo128`),
//! generational `BindlessAllocator`, `ViewKey` deduplication, and `VkImageViewMinLodCreateInfoEXT`
//! absolute mip clamping (plan §3.4, §3.5 & §4.2).

mod allocator;
mod pipeline_layout;

pub use allocator::{
    BindlessAllocator, EffectiveMinLod, SlotHandle, ViewKey, compute_effective_min_lod,
    create_image_view_with_min_lod,
};
pub use pipeline_layout::{
    BindlessDescriptorSet, PipelineLayoutMode, PipelineLayoutTier, UnifiedPipelineLayout,
    select_pipeline_layout_tier,
};

use ash::vk;

use crate::caps::{DescriptorLimits, DeviceCapabilities};
use crate::error::BackendError;

/// Total number of Set 0 bindless bindings (`0..=29`, matching `vulkan_bindless.h` & `docs/design.md`).
pub const SET0_BINDING_COUNT: usize = 30;
/// Binding 0: sampled 2D images.
pub const BINDING_SAMPLED_2D: u32 = 0;
/// Binding 1: samplers.
pub const BINDING_SAMPLER: u32 = 1;
/// Binding 2: device-local open-addressed descriptor hash table SSBO (count 1).
pub const BINDING_DESCRIPTOR_TABLE: u32 = 2;
/// Binding 3: sampled 2D-array images.
pub const BINDING_SAMPLED_2D_ARRAY: u32 = 3;
/// Binding 4: 2D `r32ui` storage images (32-bit image atomics).
pub const BINDING_STORAGE_2D_R32UI: u32 = 4;
/// Binding 5: sampled 1D images.
pub const BINDING_SAMPLED_1D: u32 = 5;
/// Binding 6: sampled 3D images.
pub const BINDING_SAMPLED_3D: u32 = 6;
/// Binding 7: 3D `r32ui` storage images (32-bit image atomics).
pub const BINDING_STORAGE_3D_R32UI: u32 = 7;
/// Bindings 8..=19: typed storage images (`8 + 3 * dim + class` for 2D, 2DArray, 3D, 1D).
pub const FIRST_TYPED_STORAGE_BINDING: u32 = 8;
/// Bindings 20..=25: sampled multisample 2D / 2D-array images by component class (`Float`, `Uint`, `Sint`).
pub const FIRST_MS_BINDING: u32 = 20;
/// Number of multisample bindings (`20..=25`).
pub const MS_BINDING_COUNT: u32 = 6;
/// Bindings 26..=28: storage-only 1D-array images by component class.
pub const FIRST_1D_ARRAY_STORAGE_BINDING: u32 = 26;
/// Binding 29: 2D `r64ui` storage images (optional with `VK_EXT_shader_image_atomic_int64`).
pub const BINDING_STORAGE_2D_R64UI: u32 = 29;

/// Standard unified push-constant byte range (`40` dwords; `user_pixel_mask` at offset `152`).
pub const PUSH_CONSTANT_BYTES_FULL: u32 = 160;
/// 128-byte `--pc-tail-ubo` push-constant byte range (`32` dwords).
pub const PUSH_CONSTANT_BYTES_TAIL_UBO: u32 = 128;
/// Size of Set 1 Binding 0 tail uniform block (`heap_base`, `code_base`, `mesh_out`, `user_pixel_mask`, `flags`).
pub const TAIL_UBO_BYTES: u64 = 32;
/// Byte offset of `user_pixel_mask` inside the 160 B push-constant block.
pub const FULL_PC_USER_PIXEL_MASK_OFFSET: u32 = 152;
/// Byte offset of `user_pixel_mask` inside the 32 B Set 1 Binding 0 tail UBO.
pub const TAIL_UBO_USER_PIXEL_MASK_OFFSET: u32 = 24;

/// Maximum per-dimension sampled image array capacity grown by [`BindlessConfig::size_bindings`].
pub const MAX_BINDLESS_IMAGES: u32 = 65_536;
/// Maximum per-dimension storage array capacity grown by [`BindlessConfig::size_bindings`].
pub const MAX_BINDLESS_STORAGE_INDICES: u32 = 4_096;
/// Maximum sampler array capacity (full 2048 D3D12 sampler heap + literal/static S# room).
pub const MAX_BINDLESS_SAMPLERS: u32 = 4_096;
/// Samplers reserved outside the bindless set (`maxSamplerAllocationCount - 64`).
pub const RESERVED_SAMPLERS: u32 = 64;
/// Descriptor headroom reserved for non-Set-0 descriptor sets (e.g. Set 1 tail UBO).
pub const GROWTH_HEADROOM: u32 = 64;

/// Environment variable forcing the 128 B `--pc-tail-ubo` pipeline layout tier.
pub const ENV_PC_TAIL_UBO: &str = "LEONIDA_VK_PC_TAIL_UBO";

/// Descriptor type + default count specification for one Set 0 binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Set0BindingSpec {
    /// Vulkan descriptor type.
    pub descriptor_type: vk::DescriptorType,
    /// Baseline default count (matching `vulkan_bindless.h`).
    pub default_count: u32,
}

const fn spec(descriptor_type: vk::DescriptorType, default_count: u32) -> Set0BindingSpec {
    Set0BindingSpec {
        descriptor_type,
        default_count,
    }
}

/// Static Set 0 binding table (`0..=29`), indexed by binding number.
pub const SET0_BINDINGS: [Set0BindingSpec; SET0_BINDING_COUNT] = {
    use vk::DescriptorType as T;
    [
        spec(T::SAMPLED_IMAGE, 4096),  // 0: 2D sampled
        spec(T::SAMPLER, 1024),        // 1: samplers
        spec(T::STORAGE_BUFFER, 1),    // 2: descriptor hash table
        spec(T::SAMPLED_IMAGE, 1024),  // 3: 2D array sampled
        spec(T::STORAGE_IMAGE, 1024),  // 4: 2D r32ui storage
        spec(T::SAMPLED_IMAGE, 256),   // 5: 1D sampled
        spec(T::SAMPLED_IMAGE, 256),   // 6: 3D sampled
        spec(T::STORAGE_IMAGE, 256),   // 7: 3D r32ui storage
        spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), // 8..=10: 2D
        spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), // 11..=13: 2D array
        spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), // 14..=16: 3D
        spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), // 17..=19: 1D
        spec(T::SAMPLED_IMAGE, 256), spec(T::SAMPLED_IMAGE, 256), spec(T::SAMPLED_IMAGE, 256), // 20..=22: 2D MS (float/uint/sint)
        spec(T::SAMPLED_IMAGE, 256), spec(T::SAMPLED_IMAGE, 256), spec(T::SAMPLED_IMAGE, 256), // 23..=25: 2D MS array (float/uint/sint)
        spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), spec(T::STORAGE_IMAGE, 256), // 26..=28: 1D array
        spec(T::STORAGE_IMAGE, 1024),  // 29: 2D r64ui storage
    ]
};

/// Image dimension index space inside Set 0 (first five match translator `STORE_DIMS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ImageDimension {
    Dim2d = 0,
    Dim2dArray = 1,
    Dim3d = 2,
    Dim1d = 3,
    Dim1dArray = 4,
    Dim2dMs = 5,
    Dim2dMsArray = 6,
}

impl ImageDimension {
    /// All 7 image dimensions in enum order.
    pub const ALL: [Self; 7] = [
        Self::Dim2d,
        Self::Dim2dArray,
        Self::Dim3d,
        Self::Dim1d,
        Self::Dim1dArray,
        Self::Dim2dMs,
        Self::Dim2dMsArray,
    ];

    /// Returns `true` for multisampled dimensions (`Dim2dMs`, `Dim2dMsArray`).
    #[inline]
    pub const fn is_multisampled(self) -> bool {
        matches!(self, Self::Dim2dMs | Self::Dim2dMsArray)
    }
}

/// Numeric component class selecting typed storage and MSAA sampled bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ComponentClass {
    Float = 0,
    Uint = 1,
    Sint = 2,
}

/// Returns the Set 0 sampled-image binding for `(dimension, component_class)`.
#[inline]
pub const fn sampled_binding(dimension: ImageDimension, class: ComponentClass) -> Option<u32> {
    match dimension {
        ImageDimension::Dim2d => Some(BINDING_SAMPLED_2D),
        ImageDimension::Dim2dArray => Some(BINDING_SAMPLED_2D_ARRAY),
        ImageDimension::Dim3d => Some(BINDING_SAMPLED_3D),
        ImageDimension::Dim1d => Some(BINDING_SAMPLED_1D),
        ImageDimension::Dim1dArray => None,
        ImageDimension::Dim2dMs => Some(FIRST_MS_BINDING + (class as u32)),
        ImageDimension::Dim2dMsArray => Some(FIRST_MS_BINDING + 3 + (class as u32)),
    }
}

/// Returns the Set 0 typed storage-image binding for `(dimension, component_class)`.
#[inline]
pub const fn storage_binding(dimension: ImageDimension, class: ComponentClass) -> Option<u32> {
    match dimension {
        ImageDimension::Dim1dArray => Some(FIRST_1D_ARRAY_STORAGE_BINDING + class as u32),
        ImageDimension::Dim2dMs | ImageDimension::Dim2dMsArray => None,
        _ => Some(FIRST_TYPED_STORAGE_BINDING + 3 * (dimension as u32) + class as u32),
    }
}

/// Returns the Set 0 `r32ui` atomic storage-image binding (`4` for 2D, `7` for 3D).
#[inline]
pub const fn r32ui_binding(dimension: ImageDimension) -> Option<u32> {
    match dimension {
        ImageDimension::Dim2d => Some(BINDING_STORAGE_2D_R32UI),
        ImageDimension::Dim3d => Some(BINDING_STORAGE_3D_R32UI),
        _ => None,
    }
}

/// Returns the Set 0 `r64ui` atomic storage-image binding (`29` for 2D only).
#[inline]
pub const fn r64ui_binding(dimension: ImageDimension) -> Option<u32> {
    match dimension {
        ImageDimension::Dim2d => Some(BINDING_STORAGE_2D_R64UI),
        _ => None,
    }
}

/// Returns `true` if `binding` is one of the 6 multisample bindings (`20..=25`).
#[inline]
pub const fn is_ms_binding(binding: u32) -> bool {
    binding >= FIRST_MS_BINDING && binding < FIRST_MS_BINDING + MS_BINDING_COUNT
}

/// Returns the default binding counts array matching `SET0_BINDINGS`.
#[inline]
pub const fn default_binding_counts() -> [u32; SET0_BINDING_COUNT] {
    let mut out = [0u32; SET0_BINDING_COUNT];
    let mut i = 0;
    while i < SET0_BINDING_COUNT {
        out[i] = SET0_BINDINGS[i].default_count;
        i += 1;
    }
    out
}

/// Feature and capacity configuration for Set 0 (`0..=29`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindlessConfig {
    /// Enable `VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT` + pool flag.
    pub update_after_bind: bool,
    /// Enable `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT`.
    pub partially_bound: bool,
    /// Enable `VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT` on the highest binding.
    pub variable_descriptor_count: bool,
    /// `VK_EXT_robustness2::nullDescriptor` is enabled.
    pub null_descriptor: bool,
    /// Include binding 29 (2D `r64ui` storage images).
    pub shader_image_int64_atomics: bool,
    /// Fallback sample counts for `[Float, Uint, Sint]` (`TYPE_1` omits that MS pair).
    pub ms_samples: [vk::SampleCountFlags; 3],
    /// Descriptor counts for bindings `0..=29`.
    pub counts: [u32; SET0_BINDING_COUNT],
}

impl BindlessConfig {
    /// Builds a [`BindlessConfig`] cleanly gated on probed [`DeviceCapabilities`] and sized
    /// within the device's descriptor-indexing limits.
    pub fn from_capabilities(caps: &DeviceCapabilities) -> Self {
        let mut cfg = Self {
            update_after_bind: caps.descriptor_update_after_bind,
            partially_bound: caps.descriptor_partially_bound,
            variable_descriptor_count: false,
            null_descriptor: caps.null_descriptor,
            shader_image_int64_atomics: caps.shader_image_atomic_int64,
            ms_samples: caps.ms_fallback_samples,
            counts: default_binding_counts(),
        };
        cfg.size_bindings(&caps.descriptor_limits, None);
        cfg
    }

    /// Returns `true` if `binding` (`0..30`) is included in the Set 0 layout.
    #[inline]
    pub fn binding_enabled(&self, binding: u32) -> bool {
        if binding == BINDING_STORAGE_2D_R64UI {
            return self.shader_image_int64_atomics;
        }
        if is_ms_binding(binding) {
            let class_idx = ((binding - FIRST_MS_BINDING) % 3) as usize;
            return self.ms_samples[class_idx] != vk::SampleCountFlags::TYPE_1;
        }
        (binding as usize) < SET0_BINDING_COUNT
    }

    /// Returns total image capacity (including fallback slot `0`) for `dimension`.
    ///
    /// For multisampled dimensions (`Dim2dMs`, `Dim2dMsArray`), inspects all three
    /// component classes (`Float`, `Uint`, `Sint`) so enabling `Uint`/`Sint` MS without
    /// `Float` still reports its live capacity.
    #[inline]
    pub fn image_capacity(&self, dimension: ImageDimension) -> u32 {
        if dimension.is_multisampled() {
            return [
                ComponentClass::Float,
                ComponentClass::Uint,
                ComponentClass::Sint,
            ]
            .into_iter()
            .filter_map(|class| sampled_binding(dimension, class))
            .filter(|&b| self.binding_enabled(b))
            .map(|b| self.counts[b as usize])
            .max()
            .unwrap_or(0);
        }
        match sampled_binding(dimension, ComponentClass::Float) {
            Some(b) if self.binding_enabled(b) => self.counts[b as usize],
            Some(_) => 0,
            None => self.storage_capacity(dimension),
        }
    }

    /// Returns `(binding_number, descriptor_count)` of the highest enabled Set 0 binding,
    /// used for `VkDescriptorSetVariableDescriptorCountAllocateInfo` when
    /// `variable_descriptor_count` is active.
    #[inline]
    pub fn highest_enabled_binding(&self) -> Option<(u32, u32)> {
        (0..SET0_BINDING_COUNT)
            .rev()
            .find(|&b| self.binding_enabled(b as u32))
            .map(|b| (b as u32, self.counts[b]))
    }

    /// Validates that all flags and optional bindings enabled in `self` are supported by `caps`.
    pub fn validate_against_caps(&self, caps: &DeviceCapabilities) -> Result<(), BackendError> {
        if self.update_after_bind && !caps.descriptor_update_after_bind {
            return Err(BackendError::Layout(
                "BindlessConfig::update_after_bind enabled but device lacks UPDATE_AFTER_BIND support".into(),
            ));
        }
        if self.partially_bound && !caps.descriptor_partially_bound {
            return Err(BackendError::Layout(
                "BindlessConfig::partially_bound enabled but device lacks PARTIALLY_BOUND support".into(),
            ));
        }
        if self.variable_descriptor_count && !caps.descriptor_variable_count {
            return Err(BackendError::Layout(
                "BindlessConfig::variable_descriptor_count enabled but device lacks VARIABLE_DESCRIPTOR_COUNT support".into(),
            ));
        }
        if self.shader_image_int64_atomics && !caps.shader_image_atomic_int64 {
            return Err(BackendError::Layout(
                "BindlessConfig::shader_image_int64_atomics enabled but device lacks R64ui atomic support".into(),
            ));
        }
        for b in 0..SET0_BINDING_COUNT {
            if self.binding_enabled(b as u32) && self.counts[b] == 0 {
                return Err(BackendError::Layout(format!(
                    "enabled Set 0 binding {b} has descriptor count 0"
                )));
            }
        }
        Ok(())
    }

    /// Returns storage-capable slot capacity (including fallback slot `0`) for `dimension`.
    #[inline]
    pub fn storage_capacity(&self, dimension: ImageDimension) -> u32 {
        match storage_binding(dimension, ComponentClass::Float) {
            Some(b) if self.binding_enabled(b) => self.counts[b as usize],
            _ => 0,
        }
    }

    /// Returns sampler array capacity (including fallback slot `0`).
    #[inline]
    pub fn sampler_capacity(&self) -> u32 {
        self.counts[BINDING_SAMPLER as usize]
    }

    /// Sizes all Set 0 descriptor arrays strictly within `limits` (and optional
    /// `vkGetDescriptorSetLayoutSupport` callback), returning `true` if all baseline
    /// default counts fit.
    pub fn size_bindings(
        &mut self,
        limits: &DescriptorLimits,
        layout_supported: Option<&dyn Fn(&BindlessConfig) -> bool>,
    ) -> bool {
        let uab = self.update_after_bind;
        let sampled_limit = if uab {
            limits
                .max_per_stage_uab_sampled_images
                .min(limits.max_set_uab_sampled_images)
        } else {
            limits
                .max_per_stage_sampled_images
                .min(limits.max_set_sampled_images)
        };
        let sampler_limit = if uab {
            limits
                .max_per_stage_uab_samplers
                .min(limits.max_set_uab_samplers)
        } else {
            limits
                .max_per_stage_samplers
                .min(limits.max_set_samplers)
        };
        let storage_limit = if uab {
            limits
                .max_per_stage_uab_storage_images
                .min(limits.max_set_uab_storage_images)
        } else {
            limits
                .max_per_stage_storage_images
                .min(limits.max_set_storage_images)
        };
        let base_resource_limit = if uab {
            limits.max_per_stage_uab_resources
        } else {
            limits.max_per_stage_resources
        };
        let resource_limit =
            base_resource_limit.saturating_sub(limits.max_color_attachments.min(8));
        let pool_limit = if uab {
            limits.max_uab_descriptors_in_all_pools
        } else {
            u32::MAX
        };

        self.counts = default_binding_counts();
        let mut images = 1u32;
        let mut samplers = 1u32;
        let mut storage = 1u32;
        let mut arrays = self.counts[BINDING_SAMPLED_2D_ARRAY as usize];
        let mut volumes = self.counts[BINDING_SAMPLED_3D as usize];
        let mut lines = self.counts[BINDING_SAMPLED_1D as usize];

        let apply = |cfg: &mut BindlessConfig,
                     images: u32,
                     arrays: u32,
                     volumes: u32,
                     lines: u32,
                     samplers: u32,
                     storage: u32,
                     final_cap: bool| {
            cfg.counts[BINDING_SAMPLED_2D as usize] = images;
            cfg.counts[BINDING_SAMPLED_2D_ARRAY as usize] = arrays;
            cfg.counts[BINDING_SAMPLED_3D as usize] = volumes;
            cfg.counts[BINDING_SAMPLED_1D as usize] = lines;
            cfg.counts[BINDING_SAMPLER as usize] = samplers;
            for dim in [
                ImageDimension::Dim2d,
                ImageDimension::Dim2dArray,
                ImageDimension::Dim3d,
                ImageDimension::Dim1d,
                ImageDimension::Dim1dArray,
            ] {
                let cap = match sampled_binding(dim, ComponentClass::Float) {
                    Some(b) => cfg.counts[b as usize],
                    None => SET0_BINDINGS[FIRST_1D_ARRAY_STORAGE_BINDING as usize].default_count,
                };
                let capped = final_cap || dim != ImageDimension::Dim2d;
                let held = if capped { storage.min(cap) } else { storage };
                for class in [
                    ComponentClass::Float,
                    ComponentClass::Uint,
                    ComponentClass::Sint,
                ] {
                    if let Some(sb) = storage_binding(dim, class) {
                        cfg.counts[sb as usize] = held;
                    }
                }
                if let Some(rb) = r32ui_binding(dim) {
                    cfg.counts[rb as usize] = held;
                }
                if dim == ImageDimension::Dim2d {
                    cfg.counts[BINDING_STORAGE_2D_R64UI as usize] = held;
                }
            }
        };

        let fits = |cfg: &BindlessConfig, headroom: u32, set_limit: u64| -> bool {
            let mut sampled = 0u64;
            let mut sampler = 0u64;
            let mut stored = 0u64;
            let mut buffers = 0u64;
            for b in 0..SET0_BINDING_COUNT {
                if !cfg.binding_enabled(b as u32) {
                    continue;
                }
                let c = u64::from(cfg.counts[b]);
                match SET0_BINDINGS[b].descriptor_type {
                    vk::DescriptorType::SAMPLED_IMAGE => sampled += c,
                    vk::DescriptorType::SAMPLER => sampler += c,
                    vk::DescriptorType::STORAGE_IMAGE => stored += c,
                    _ => buffers += c,
                }
            }
            let h = u64::from(headroom);
            let all = sampled + sampler + stored + buffers;
            sampled + h <= u64::from(sampled_limit)
                && sampler + h <= u64::from(sampler_limit)
                && stored + h <= u64::from(storage_limit)
                && sampled + stored + buffers + h <= u64::from(resource_limit)
                && all <= u64::from(pool_limit)
                && (all <= set_limit || layout_supported.is_some_and(|f| f(cfg)))
        };

        let saved_ms = self.ms_samples;
        self.ms_samples = [vk::SampleCountFlags::TYPE_1; 3];

        // Step 1: Grow to baseline default counts without headroom cap.
        let grow_one = |cfg: &mut BindlessConfig,
                        val: &mut u32,
                        high: u32,
                        headroom: u32,
                        set_limit: u64,
                        apply_fn: &dyn Fn(&mut BindlessConfig, u32)| {
            let mut low = *val;
            let mut hi = high;
            while low < hi {
                let mid = low + (hi - low).div_ceil(2);
                apply_fn(cfg, mid);
                if fits(cfg, headroom, set_limit) {
                    low = mid;
                } else {
                    hi = mid - 1;
                }
            }
            *val = low;
            apply_fn(cfg, low);
        };

        grow_one(
            self,
            &mut samplers,
            SET0_BINDINGS[BINDING_SAMPLER as usize].default_count,
            0,
            u64::MAX,
            &|c, v| apply(c, images, arrays, volumes, lines, v, storage, false),
        );
        grow_one(
            self,
            &mut storage,
            SET0_BINDINGS[FIRST_TYPED_STORAGE_BINDING as usize].default_count,
            0,
            u64::MAX,
            &|c, v| apply(c, images, arrays, volumes, lines, samplers, v, false),
        );
        grow_one(
            self,
            &mut images,
            SET0_BINDINGS[BINDING_SAMPLED_2D as usize].default_count,
            0,
            u64::MAX,
            &|c, v| apply(c, v, arrays, volumes, lines, samplers, storage, false),
        );
        apply(self, images, arrays, volumes, lines, samplers, storage, false);
        let full_defaults = images == SET0_BINDINGS[BINDING_SAMPLED_2D as usize].default_count
            && samplers == SET0_BINDINGS[BINDING_SAMPLER as usize].default_count
            && storage == SET0_BINDINGS[FIRST_TYPED_STORAGE_BINDING as usize].default_count;

        // Step 2: Re-enable MS pairs that fit within limits.
        self.ms_samples = saved_ms;
        self.limit_ms_bindings(
            sampled_limit,
            resource_limit.min(pool_limit.saturating_sub(samplers)),
        );

        // Step 3: Grow towards max caps respecting maxPerSetDescriptors & growth_headroom.
        let baseline_total: u64 = (0..SET0_BINDING_COUNT)
            .filter(|&b| self.binding_enabled(b as u32))
            .map(|b| u64::from(self.counts[b]))
            .sum();
        let set_limit = baseline_total.max(u64::from(limits.max_per_set_descriptors));
        let creatable_samplers = limits
            .max_sampler_allocation_count
            .saturating_sub(RESERVED_SAMPLERS);

        let samplers_hi = samplers.max(MAX_BINDLESS_SAMPLERS.min(creatable_samplers));
        grow_one(
            self,
            &mut samplers,
            samplers_hi,
            GROWTH_HEADROOM,
            set_limit,
            &|c, v| apply(c, images, arrays, volumes, lines, v, storage, false),
        );
        let images_hi = images.max(MAX_BINDLESS_IMAGES);
        grow_one(
            self,
            &mut images,
            images_hi,
            GROWTH_HEADROOM,
            set_limit,
            &|c, v| apply(c, v, arrays, volumes, lines, samplers, storage, false),
        );
        let storage_hi = storage.max(MAX_BINDLESS_STORAGE_INDICES);
        grow_one(
            self,
            &mut storage,
            storage_hi,
            GROWTH_HEADROOM,
            set_limit,
            &|c, v| apply(c, images, arrays, volumes, lines, samplers, v, false),
        );

        // Grow 2DArray, 3D, and 1D sampled arrays together.
        let (arr0, vol0, lin0) = (arrays, volumes, lines);
        let mut together = 0u32;
        let mut hi = MAX_BINDLESS_IMAGES;
        while together < hi {
            let mid = together + (hi - together).div_ceil(2);
            apply(
                self,
                images,
                arr0.max(mid),
                vol0.max(mid),
                lin0.max(mid),
                samplers,
                storage,
                false,
            );
            if fits(self, GROWTH_HEADROOM, set_limit) {
                together = mid;
            } else {
                hi = mid - 1;
            }
        }
        arrays = arr0.max(together);
        volumes = vol0.max(together);
        lines = lin0.max(together);
        apply(self, images, arrays, volumes, lines, samplers, storage, true);
        full_defaults
    }

    fn limit_ms_bindings(&mut self, sampled_limit: u32, resource_limit: u32) {
        let mut sampled = 0u32;
        let mut total = 0u32;
        for b in 0..SET0_BINDING_COUNT {
            if is_ms_binding(b as u32) || !self.binding_enabled(b as u32) {
                continue;
            }
            let ty = SET0_BINDINGS[b].descriptor_type;
            if ty == vk::DescriptorType::SAMPLED_IMAGE {
                sampled = sampled.saturating_add(self.counts[b]);
            }
            if ty != vk::DescriptorType::SAMPLER {
                total = total.saturating_add(self.counts[b]);
            }
        }
        for c in 0..3 {
            if self.ms_samples[c] == vk::SampleCountFlags::TYPE_1 {
                continue;
            }
            let b_2d = (FIRST_MS_BINDING as usize) + c;
            let b_arr = (FIRST_MS_BINDING as usize) + 3 + c;
            let pair = self.counts[b_2d].saturating_add(self.counts[b_arr]);
            if sampled.saturating_add(pair) > sampled_limit
                || total.saturating_add(pair) > resource_limit
            {
                self.ms_samples[c] = vk::SampleCountFlags::TYPE_1;
            } else {
                sampled = sampled.saturating_add(pair);
                total = total.saturating_add(pair);
            }
        }
    }

    /// Builds the descriptor-set layout bindings and binding flags arrays for Set 0.
    pub fn build_set0_bindings(
        &self,
    ) -> (
        Vec<vk::DescriptorSetLayoutBinding<'static>>,
        Vec<vk::DescriptorBindingFlags>,
    ) {
        let mut entries = Vec::with_capacity(SET0_BINDING_COUNT);
        let mut flags = Vec::with_capacity(SET0_BINDING_COUNT);
        let base_flags = (if self.update_after_bind {
            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        } else {
            vk::DescriptorBindingFlags::empty()
        }) | (if self.partially_bound {
            vk::DescriptorBindingFlags::PARTIALLY_BOUND
        } else {
            vk::DescriptorBindingFlags::empty()
        });

        for b in 0..SET0_BINDING_COUNT {
            if !self.binding_enabled(b as u32) {
                continue;
            }
            entries.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b as u32)
                    .descriptor_type(SET0_BINDINGS[b].descriptor_type)
                    .descriptor_count(self.counts[b])
                    .stage_flags(vk::ShaderStageFlags::ALL),
            );
            flags.push(base_flags);
        }

        if self.variable_descriptor_count
            && let Some(last) = flags.last_mut()
        {
            *last |= vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT;
        }
        (entries, flags)
    }

    /// Computes aggregated `VkDescriptorPoolSize` entries required to allocate one Set 0.
    pub fn pool_sizes(&self) -> Vec<vk::DescriptorPoolSize> {
        let mut counts = [0u32; 4];
        for b in 0..SET0_BINDING_COUNT {
            if !self.binding_enabled(b as u32) {
                continue;
            }
            let slot = match SET0_BINDINGS[b].descriptor_type {
                vk::DescriptorType::SAMPLED_IMAGE => 0,
                vk::DescriptorType::SAMPLER => 1,
                vk::DescriptorType::STORAGE_IMAGE => 2,
                vk::DescriptorType::STORAGE_BUFFER => 3,
                _ => continue,
            };
            counts[slot] += self.counts[b];
        }
        const TYPES: [vk::DescriptorType; 4] = [
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::SAMPLER,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_BUFFER,
        ];
        TYPES
            .into_iter()
            .zip(counts)
            .filter(|&(_, c)| c > 0)
            .map(|(ty, descriptor_count)| {
                vk::DescriptorPoolSize::default()
                    .ty(ty)
                    .descriptor_count(descriptor_count)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set0_binding_helpers_match_design_contract() {
        assert_eq!(sampled_binding(ImageDimension::Dim2d, ComponentClass::Float), Some(0));
        assert_eq!(sampled_binding(ImageDimension::Dim2dArray, ComponentClass::Float), Some(3));
        assert_eq!(sampled_binding(ImageDimension::Dim1d, ComponentClass::Float), Some(5));
        assert_eq!(sampled_binding(ImageDimension::Dim3d, ComponentClass::Float), Some(6));
        assert_eq!(sampled_binding(ImageDimension::Dim1dArray, ComponentClass::Float), None);
        assert_eq!(
            (0..3)
                .map(|c| {
                    let cls = [ComponentClass::Float, ComponentClass::Uint, ComponentClass::Sint][c];
                    (
                        sampled_binding(ImageDimension::Dim2dMs, cls),
                        sampled_binding(ImageDimension::Dim2dMsArray, cls),
                    )
                })
                .collect::<Vec<_>>(),
            vec![(Some(20), Some(23)), (Some(21), Some(24)), (Some(22), Some(25))]
        );
        assert_eq!(storage_binding(ImageDimension::Dim2d, ComponentClass::Float), Some(8));
        assert_eq!(storage_binding(ImageDimension::Dim1d, ComponentClass::Sint), Some(19));
        assert_eq!(storage_binding(ImageDimension::Dim1dArray, ComponentClass::Float), Some(26));
        assert_eq!(storage_binding(ImageDimension::Dim1dArray, ComponentClass::Sint), Some(28));
        assert_eq!(r32ui_binding(ImageDimension::Dim2d), Some(4));
        assert_eq!(r32ui_binding(ImageDimension::Dim3d), Some(7));
        assert_eq!(r64ui_binding(ImageDimension::Dim2d), Some(29));
        assert_eq!(r64ui_binding(ImageDimension::Dim3d), None);
    }

    #[test]
    fn size_bindings_clamps_gracefully_on_small_descriptor_limits() {
        let mut cfg = BindlessConfig {
            update_after_bind: true, partially_bound: true, variable_descriptor_count: false,
            null_descriptor: true, shader_image_int64_atomics: true,
            ms_samples: [vk::SampleCountFlags::TYPE_4; 3], counts: default_binding_counts(),
        };
        let tight = DescriptorLimits {
            max_per_stage_uab_sampled_images: 2048,
            max_set_uab_sampled_images: 2048,
            max_per_stage_uab_samplers: 512,
            max_set_uab_samplers: 512,
            max_per_stage_uab_storage_images: 1024,
            max_set_uab_storage_images: 1024,
            max_per_stage_uab_resources: 4096,
            max_uab_descriptors_in_all_pools: 4096,
            max_per_set_descriptors: 4096,
            ..DescriptorLimits::default()
        };
        let full = cfg.size_bindings(&tight, None);
        assert!(!full);
        assert!(cfg.sampler_capacity() <= 512);
        let total_sampled: u32 = (0..SET0_BINDING_COUNT)
            .filter(|&b| {
                cfg.binding_enabled(b as u32)
                    && SET0_BINDINGS[b].descriptor_type == vk::DescriptorType::SAMPLED_IMAGE
            })
            .map(|b| cfg.counts[b])
            .sum();
        assert!(total_sampled <= 2048);
    }

    #[test]
    fn ms_image_capacity_supports_uint_or_sint_without_float() {
        let cfg = BindlessConfig {
            update_after_bind: true, partially_bound: true, variable_descriptor_count: false,
            null_descriptor: true, shader_image_int64_atomics: false,
            ms_samples: [vk::SampleCountFlags::TYPE_1, vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_1],
            counts: default_binding_counts(),
        };
        assert_eq!(cfg.image_capacity(ImageDimension::Dim2dMs), 256);
        assert_eq!(cfg.image_capacity(ImageDimension::Dim2dMsArray), 256);
        assert_eq!(
            (20..=25).map(|b| cfg.binding_enabled(b)).collect::<Vec<_>>(),
            vec![false, true, false, false, true, false]
        );
        assert_eq!(cfg.highest_enabled_binding(), Some((28, 256)));
    }
}

//! Unified `VkPipelineLayout` (`Full160` vs `TailUbo128`) and Set 0 `BindlessDescriptorSet`.

use std::sync::Arc;

use ash::vk;

use super::{
    BindlessConfig, ENV_PC_TAIL_UBO, PUSH_CONSTANT_BYTES_FULL, PUSH_CONSTANT_BYTES_TAIL_UBO,
    SET0_BINDINGS, SET0_BINDING_COUNT, TAIL_UBO_BYTES,
};
use crate::caps::DeviceCapabilities;
use crate::device::VulkanDevice;
use crate::error::{BackendError, VkResultExt};


/// Selection override for the unified `VkPipelineLayout` push-constant tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PipelineLayoutMode {
    /// Use `Full160` if `maxPushConstantsSize >= 160` (unless `LEONIDA_VK_PC_TAIL_UBO=1`),
    /// otherwise `TailUbo128`.
    #[default]
    Auto,
    /// Require 160 B push constants (Set 0 only).
    ForceFull160,
    /// Force 128 B push constants + Set 1 Binding 0 tail UBO (`--pc-tail-ubo`).
    ForceTailUbo128,
}

/// Active push-constant & descriptor-set tier of [`UnifiedPipelineLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipelineLayoutTier {
    /// 160 B push-constant range (`0..160`), Set 0 only.
    Full160,
    /// 128 B push-constant range (`0..128`) + Set 1 Binding 0 (`UNIFORM_BUFFER_DYNAMIC`)
    /// with dynamic ring slot stride `align_up(32, minUniformBufferOffsetAlignment)`.
    TailUbo128 {
        /// Aligned byte stride between consecutive 32 B tail-UBO slots.
        tail_ubo_stride: u64,
    },
}

/// Selects [`PipelineLayoutTier`] from probed `DeviceCapabilities` and `mode`.
pub fn select_pipeline_layout_tier(
    caps: &DeviceCapabilities,
    mode: PipelineLayoutMode,
) -> Result<PipelineLayoutTier, BackendError> {
    let align = caps.min_uniform_buffer_offset_alignment.max(1);
    let stride = align_up(TAIL_UBO_BYTES, align).ok_or_else(|| {
        BackendError::Layout("minUniformBufferOffsetAlignment overflow computing tail UBO stride".into())
    })?;

    let env_force_tail = std::env::var(ENV_PC_TAIL_UBO)
        .ok()
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
        .unwrap_or(false);

    match mode {
        PipelineLayoutMode::ForceFull160 => {
            if caps.max_push_constants_size < PUSH_CONSTANT_BYTES_FULL {
                return Err(BackendError::Layout(format!(
                    "forced Full160 layout but device maxPushConstantsSize is {} (< 160)",
                    caps.max_push_constants_size
                )));
            }
            Ok(PipelineLayoutTier::Full160)
        }
        PipelineLayoutMode::ForceTailUbo128 => {
            if caps.max_push_constants_size < PUSH_CONSTANT_BYTES_TAIL_UBO {
                return Err(BackendError::Layout(format!(
                    "device maxPushConstantsSize is {} (< 128)",
                    caps.max_push_constants_size
                )));
            }
            Ok(PipelineLayoutTier::TailUbo128 {
                tail_ubo_stride: stride,
            })
        }
        PipelineLayoutMode::Auto => {
            if !env_force_tail && caps.max_push_constants_size >= PUSH_CONSTANT_BYTES_FULL {
                Ok(PipelineLayoutTier::Full160)
            } else if caps.max_push_constants_size >= PUSH_CONSTANT_BYTES_TAIL_UBO {
                Ok(PipelineLayoutTier::TailUbo128 {
                    tail_ubo_stride: stride,
                })
            } else {
                Err(BackendError::Layout(format!(
                    "device maxPushConstantsSize is {} (< 128)",
                    caps.max_push_constants_size
                )))
            }
        }
    }
}

/// Owned Set 0 layout, optional Set 1 tail-UBO layout, and unified `VkPipelineLayout`.
pub struct UnifiedPipelineLayout {
    device: Arc<VulkanDevice>,
    tier: PipelineLayoutTier,
    bindless_config: BindlessConfig,
    set0_layout: vk::DescriptorSetLayout,
    set1_tail_ubo_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layout: vk::PipelineLayout,
    push_constant_stages: vk::ShaderStageFlags,
    push_constant_bytes: u32,
}

impl UnifiedPipelineLayout {
    /// Creates the Set 0 bindless `VkDescriptorSetLayout`, optional Set 1 tail-UBO layout
    /// (`TailUbo128`), and unified `VkPipelineLayout`.
    pub fn new(
        device: Arc<VulkanDevice>,
        bindless_config: BindlessConfig,
        mode: PipelineLayoutMode,
    ) -> Result<Self, BackendError> {
        let caps = device.caps();
        bindless_config.validate_against_caps(caps)?;
        let tier = select_pipeline_layout_tier(caps, mode)?;
        let active_stages = caps.active_pipeline_stages();
        let raw = device.raw();

        let (entries, flags) = bindless_config.build_set0_bindings();
        let mut binding_flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut set0_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&entries)
            .push_next(&mut binding_flags_ci);
        if bindless_config.update_after_bind {
            set0_ci = set0_ci.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
        }
        // SAFETY: `entries` and `flags` have equal length and match enabled device features.
        let set0_layout = unsafe {
            raw.create_descriptor_set_layout(&set0_ci, None)
                .vk_ctx("vkCreateDescriptorSetLayout(Set0)")?
        };

        let set1_tail_ubo_layout = match tier {
            PipelineLayoutTier::Full160 => None,
            PipelineLayoutTier::TailUbo128 { .. } => {
                let tail_binding = [vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(active_stages)];
                let set1_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&tail_binding);
                // SAFETY: `tail_binding` uses valid VUID-checked `active_stages`.
                match unsafe { raw.create_descriptor_set_layout(&set1_ci, None) } {
                    Ok(layout) => Some(layout),
                    Err(res) => {
                        // SAFETY: Clean up `set0_layout` on error.
                        unsafe { raw.destroy_descriptor_set_layout(set0_layout, None) };
                        return Err(BackendError::vk("vkCreateDescriptorSetLayout(Set1)", res));
                    }
                }
            }
        };

        let push_constant_bytes = match tier {
            PipelineLayoutTier::Full160 => PUSH_CONSTANT_BYTES_FULL,
            PipelineLayoutTier::TailUbo128 { .. } => PUSH_CONSTANT_BYTES_TAIL_UBO,
        };
        let pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(active_stages)
            .offset(0)
            .size(push_constant_bytes)];

        let mut set_layouts = Vec::with_capacity(2);
        set_layouts.push(set0_layout);
        if let Some(s1) = set1_tail_ubo_layout {
            set_layouts.push(s1);
        }

        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_ranges);
        // SAFETY: All layouts and push-constant ranges were validated against device limits.
        let pipeline_layout = match unsafe { raw.create_pipeline_layout(&pl_ci, None) } {
            Ok(pl) => pl,
            Err(res) => {
                // SAFETY: Destroy created descriptor set layouts on failure.
                unsafe {
                    if let Some(s1) = set1_tail_ubo_layout {
                        raw.destroy_descriptor_set_layout(s1, None);
                    }
                    raw.destroy_descriptor_set_layout(set0_layout, None);
                }
                return Err(BackendError::vk("vkCreatePipelineLayout", res));
            }
        };

        Ok(Self {
            device,
            tier,
            bindless_config,
            set0_layout,
            set1_tail_ubo_layout,
            pipeline_layout,
            push_constant_stages: active_stages,
            push_constant_bytes,
        })
    }

    /// Returns the active [`PipelineLayoutTier`].
    #[inline]
    pub fn tier(&self) -> PipelineLayoutTier {
        self.tier
    }

    /// Returns the Set 0 [`BindlessConfig`].
    #[inline]
    pub fn bindless_config(&self) -> &BindlessConfig {
        &self.bindless_config
    }

    /// Returns Set 0's `VkDescriptorSetLayout`.
    #[inline]
    pub fn set0_layout(&self) -> vk::DescriptorSetLayout {
        self.set0_layout
    }

    /// Returns Set 1's `VkDescriptorSetLayout` when using `TailUbo128`, or `None` for `Full160`.
    #[inline]
    pub fn set1_tail_ubo_layout(&self) -> Option<vk::DescriptorSetLayout> {
        self.set1_tail_ubo_layout
    }

    /// Returns the unified `VkPipelineLayout`.
    #[inline]
    pub fn pipeline_layout(&self) -> vk::PipelineLayout {
        self.pipeline_layout
    }

    /// Returns the VUID-safe shader stages covered by push constants.
    #[inline]
    pub fn push_constant_stages(&self) -> vk::ShaderStageFlags {
        self.push_constant_stages
    }

    /// Returns push-constant range size (`160` or `128`).
    #[inline]
    pub fn push_constant_bytes(&self) -> u32 {
        self.push_constant_bytes
    }

    /// Allocates a dedicated `VkDescriptorPool` and Set 0 `VkDescriptorSet` matching this layout.
    pub fn allocate_set0(&self) -> Result<BindlessDescriptorSet, BackendError> {
        // SAFETY: `self.set0_layout` was created from `self.device` with `self.bindless_config`
        // and remains valid for the duration of allocation.
        unsafe {
            BindlessDescriptorSet::new(self.device.clone(), &self.bindless_config, self.set0_layout)
        }
    }
}

impl Drop for UnifiedPipelineLayout {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Child layouts and pipeline layout belong to `self.device` and are destroyed
        // before `self.device` drops.
        unsafe {
            raw.destroy_pipeline_layout(self.pipeline_layout, None);
            if let Some(s1) = self.set1_tail_ubo_layout {
                raw.destroy_descriptor_set_layout(s1, None);
            }
            raw.destroy_descriptor_set_layout(self.set0_layout, None);
        }
    }
}

/// Owned `VkDescriptorPool` + allocated Set 0 `VkDescriptorSet`.
pub struct BindlessDescriptorSet {
    device: Arc<VulkanDevice>,
    config: BindlessConfig,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl BindlessDescriptorSet {
    /// Allocates a pool and one Set 0 descriptor set from `set0_layout`.
    ///
    /// When `config.variable_descriptor_count` is `true`, automatically chains
    /// `VkDescriptorSetVariableDescriptorCountAllocateInfo` with the highest enabled
    /// binding's count so Vulkan allocates the full variable array rather than `0`.
    ///
    /// # Safety
    /// `set0_layout` must be a valid `VkDescriptorSetLayout` created from `device` whose
    /// bindings and flags match `config`.
    pub unsafe fn new(
        device: Arc<VulkanDevice>,
        config: &BindlessConfig,
        set0_layout: vk::DescriptorSetLayout,
    ) -> Result<Self, BackendError> {
        config.validate_against_caps(device.caps())?;
        let raw = device.raw();
        let pool_sizes = config.pool_sizes();
        let mut pool_flags = vk::DescriptorPoolCreateFlags::empty();
        if config.update_after_bind {
            pool_flags |= vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
        }
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(pool_flags)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `pool_sizes` matches `set0_layout`.
        let pool = unsafe {
            raw.create_descriptor_pool(&pool_ci, None)
                .vk_ctx("vkCreateDescriptorPool(Set0)")?
        };

        let layouts = [set0_layout];
        let var_counts = [config
            .highest_enabled_binding()
            .map(|(_, count)| count)
            .unwrap_or(0)];
        let mut var_count_ai = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
            .descriptor_counts(&var_counts);
        let mut alloc_ci = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        if config.variable_descriptor_count {
            alloc_ci = alloc_ci.push_next(&mut var_count_ai);
        }
        // SAFETY: `pool` was just created with sufficient capacities for `set0_layout`, and
        // `var_count_ai` supplies the exact highest-binding count when variable count is active.
        let set = match unsafe { raw.allocate_descriptor_sets(&alloc_ci) } {
            Ok(sets) => sets[0],
            Err(res) => {
                // SAFETY: Clean up `pool` on allocation failure.
                unsafe { raw.destroy_descriptor_pool(pool, None) };
                return Err(BackendError::vk("vkAllocateDescriptorSets(Set0)", res));
            }
        };

        Ok(Self {
            device,
            config: config.clone(),
            pool,
            set,
        })
    }

    /// Returns the owning `VkDescriptorPool`.
    #[inline]
    pub fn pool(&self) -> vk::DescriptorPool {
        self.pool
    }

    /// Returns the allocated Set 0 `VkDescriptorSet`.
    #[inline]
    pub fn set(&self) -> vk::DescriptorSet {
        self.set
    }

    /// Writes a single sampled image descriptor into `(binding, array_element)` after
    /// validating that `binding` is an enabled `SAMPLED_IMAGE` binding and `array_element`
    /// is within bounds.
    ///
    /// # Safety
    /// - `image_view` must be a valid `VkImageView` created from `self.device` (or
    ///   `VK_NULL_HANDLE` only when `null_descriptor` is enabled), and must remain alive
    ///   for as long as any submitted command buffer references this descriptor slot.
    /// - If `update_after_bind` is `false`, no pending command buffer may be using `self.set`.
    pub unsafe fn write_sampled_image(
        &self,
        binding: u32,
        array_element: u32,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<(), BackendError> {
        let b_idx = binding as usize;
        if b_idx >= SET0_BINDING_COUNT || !self.config.binding_enabled(binding) {
            return Err(BackendError::Layout(format!(
                "Set 0 binding {binding} is not enabled"
            )));
        }
        if SET0_BINDINGS[b_idx].descriptor_type != vk::DescriptorType::SAMPLED_IMAGE {
            return Err(BackendError::Layout(format!(
                "Set 0 binding {binding} is {:?}, not SAMPLED_IMAGE",
                SET0_BINDINGS[b_idx].descriptor_type
            )));
        }
        if array_element >= self.config.counts[b_idx] {
            return Err(BackendError::Layout(format!(
                "Set 0 binding {binding} array_element {array_element} >= capacity {}",
                self.config.counts[b_idx]
            )));
        }
        if image_view == vk::ImageView::null() && !self.config.null_descriptor {
            return Err(BackendError::Layout(
                "null VkImageView write requires VK_EXT_robustness2::nullDescriptor".into(),
            ));
        }

        let info = [vk::DescriptorImageInfo::default()
            .image_view(image_view)
            .image_layout(image_layout)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(array_element)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&info)];
        // SAFETY: `(binding, array_element)` validated above; `image_view` validity and
        // synchronization are upheld by the caller per `# Safety`.
        unsafe {
            self.device.raw().update_descriptor_sets(&write, &[]);
        }
        Ok(())
    }
}

impl Drop for BindlessDescriptorSet {
    fn drop(&mut self) {
        // SAFETY: Destroying `pool` frees `set` cleanly before `self.device` drops.
        unsafe {
            self.device.raw().destroy_descriptor_pool(self.pool, None);
        }
    }
}

#[inline]
fn align_up(value: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(value);
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}


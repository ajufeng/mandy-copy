//! Live Bindless Set 0 descriptor table manager (`BridgeDescriptorManager`) implementing
//! [`vk_d3d12x::DescriptorHook`].
//!
//! Allocates and binds the Set 0 `BINDING_DESCRIPTOR_TABLE` (`binding = 2`) SSBO, manages
//! generational sampled/storage/sampler bindless slots via [`vk_backend::BindlessAllocator`],
//! updates Set 0 descriptors via `vkUpdateDescriptorSets`, and returns `tsharp_index_word`
//! values stamped directly into guest `T#` dword 6.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_backend::{
    BINDING_DESCRIPTOR_TABLE, BINDING_SAMPLER, BindlessAllocator, BindlessConfig, ViewKey,
    VulkanDevice, r32ui_binding, r64ui_binding,
};
use vk_cmd_ir::ResourceId;
use vk_d3d12x::{DescriptorHook, DescriptorUpdate};
use vk_replay::{OwnedBdaBuffer, VulkanSubAllocator};
use vk_textures::{DecodedTsharp, Gfx10ImageType, tsharp_index_word, tsharp_key};

use crate::bindless_fallbacks::BindlessFallbacks;
pub use crate::bindless_views::bindless_kind_bits;
use crate::bindless_views::build_bindless_view_key;
use crate::error::BridgeError;
use crate::submitter::LiveVulkanSubmitter;

/// Open-addressed Set 0 `BINDING_DESCRIPTOR_TABLE` SSBO layout matching
/// `vk-shader-compiler/src/abi_bindless.rs` (`BindlessDescTable`) & `mimg_desc.rs`:
/// - Offset `0..4`: `mask: u32 = DESCRIPTOR_TABLE_SLOTS - 1` (power of two minus 1).
/// - Offset `4 + slot * 40`: 10 `u32`s (`key[0..8]`, `slot_index`, `kind`).
const DESCRIPTOR_TABLE_SLOTS: usize = 8_192;
const DESCRIPTOR_TABLE_MASK: u32 = (DESCRIPTOR_TABLE_SLOTS as u32) - 1;
const DESCRIPTOR_TABLE_HEADER_BYTES: u64 = 4;
const DESCRIPTOR_TABLE_ENTRY_BYTES: usize = 40;
const DESCRIPTOR_TABLE_BYTES: u64 =
    DESCRIPTOR_TABLE_HEADER_BYTES + (DESCRIPTOR_TABLE_SLOTS * DESCRIPTOR_TABLE_ENTRY_BYTES) as u64;
const DESCRIPTOR_TABLE_MAX_PROBES: u32 = 8;

/// FNV-1a 32-bit hash matching `vk-shader-compiler/src/lower/mimg_desc.rs` (`DescriptorHashMode::Fnv1a`).
#[inline]
fn fnv1a_desc_key(key: [u32; 8]) -> u32 {
    let mut h = 2_166_136_261u32;
    for w in key {
        h = (h ^ w).wrapping_mul(16_777_619);
    }
    h
}

struct DescTableState {
    buffer: Option<OwnedBdaBuffer>,
    keys: Vec<[u32; 8]>,
}

type SamplerCacheKey = ([u32; 4], [u32; 4]);

/// Live Bindless Set 0 descriptor manager wired into `DeviceX` via [`DescriptorHook`].
pub struct BridgeDescriptorManager {
    device: Arc<VulkanDevice>,
    set0: vk::DescriptorSet,
    config: BindlessConfig,
    max_sampler_anisotropy: f32,
    max_sampler_lod_bias: f32,
    table_buffer: Mutex<DescTableState>,
    allocator: Mutex<BindlessAllocator>,
    resource_views: Mutex<FxHashMap<ResourceId, Vec<ViewKey>>>,
    samplers: Mutex<FxHashMap<SamplerCacheKey, (u32, vk::Sampler)>>,
    custom_border_samplers: AtomicU32,
    fallbacks: Mutex<Option<BindlessFallbacks>>,
    submitter: Weak<LiveVulkanSubmitter>,
    updates_written: AtomicU64,
    destroyed: AtomicBool,
}

impl BridgeDescriptorManager {
    /// Allocates the Set 0 `BINDING_DESCRIPTOR_TABLE` SSBO, binds it at Set 0 binding 2, and
    /// initializes [`BindlessAllocator`].
    pub fn new(
        device: Arc<VulkanDevice>,
        suballoc: &Arc<VulkanSubAllocator>,
        set0: vk::DescriptorSet,
        config: BindlessConfig,
        submitter: Weak<LiveVulkanSubmitter>,
    ) -> Result<Self, BridgeError> {
        let mut table_buffer = OwnedBdaBuffer::new_suballocated(
            Arc::clone(&device),
            suballoc,
            DESCRIPTOR_TABLE_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let zero_init = vec![0u8; DESCRIPTOR_TABLE_BYTES as usize];
        let _ = table_buffer.write_bytes(0, &zero_init);
        let _ = table_buffer.write_bytes(0, &DESCRIPTOR_TABLE_MASK.to_le_bytes());

        if config.binding_enabled(BINDING_DESCRIPTOR_TABLE) {
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(table_buffer.raw())
                .offset(0)
                .range(table_buffer.size())];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set0)
                .dst_binding(BINDING_DESCRIPTOR_TABLE)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info)];
            // SAFETY: `set0` and `table_buffer` are valid live handles on `device` before any
            // command buffer has bound `set0`.
            unsafe {
                device.raw().update_descriptor_sets(&write, &[]);
            }
        }

        // SAFETY: `device.physical_device()` is valid for the lifetime of `device.instance()`.
        let limits = unsafe {
            device
                .instance()
                .raw()
                .get_physical_device_properties(device.physical_device())
                .limits
        };
        let max_sampler_anisotropy = limits.max_sampler_anisotropy.max(1.0);
        let max_sampler_lod_bias = limits.max_sampler_lod_bias.max(0.0);
        // Initialize index-0 fallback descriptors for every enabled sampled image, storage image,
        // and sampler array in Set 0 so any descriptor miss hits a valid zero/null descriptor.
        let fallbacks =
            BindlessFallbacks::create_and_bind(Arc::clone(&device), suballoc, set0, &config)?;
        let allocator = BindlessAllocator::new(&config);
        Ok(Self {
            device,
            set0,
            config,
            max_sampler_anisotropy,
            max_sampler_lod_bias,
            table_buffer: Mutex::new(DescTableState {
                buffer: Some(table_buffer),
                keys: vec![[0u32; 8]; DESCRIPTOR_TABLE_SLOTS],
            }),
            allocator: Mutex::new(allocator),
            resource_views: Mutex::new(FxHashMap::default()),
            samplers: Mutex::new(FxHashMap::default()),
            custom_border_samplers: AtomicU32::new(0),
            fallbacks: Mutex::new(Some(fallbacks)),
            submitter,
            updates_written: AtomicU64::new(0),
            destroyed: AtomicBool::new(false),
        })
    }

    /// Returns total descriptor updates processed through [`DescriptorHook`].
    #[inline]
    pub fn updates_written(&self) -> u64 {
        self.updates_written.load(Ordering::Relaxed)
    }

    /// Returns total samplers created using `VK_EXT_custom_border_color`.
    #[inline]
    pub fn custom_border_samplers_allocated(&self) -> u32 {
        self.custom_border_samplers.load(Ordering::Relaxed)
    }

    /// Returns the bindless Set 0 sampler slot allocated for `(words, border_color)`, if cached.
    pub fn lookup_sampler_slot(&self, words: [u32; 4], border_color: [f32; 4]) -> Option<u32> {
        let key = (words, border_color.map(f32::to_bits));
        self.samplers.lock().get(&key).map(|&(slot, _)| slot)
    }

    /// Destroys all cached `VkSampler`s and releases the descriptor table SSBO cleanly before
    /// `BindlessDescriptorSet` and `VulkanDevice` drop.
    pub fn destroy_resources(&self) {
        if self.destroyed.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut samplers = self.samplers.lock();
        for (_, (_, sampler)) in samplers.drain() {
            if sampler != vk::Sampler::null() {
                // SAFETY: Caller has waited for GPU idle before tearing down host resources.
                unsafe { self.device.raw().destroy_sampler(sampler, None) };
            }
        }
        self.custom_border_samplers.store(0, Ordering::Release);
        drop(samplers);
        if let Some(mut fb) = self.fallbacks.lock().take() {
            fb.destroy();
        }
        self.resource_views.lock().clear();
        let mut tbl = self.table_buffer.lock();
        tbl.buffer.take();
        tbl.keys.clear();
    }

    fn write_desc_table_entry(&self, key: [u32; 8], slot_index: u32, kind: u32) {
        if key == [0u32; 8] {
            return;
        }
        let mut guard = self.table_buffer.lock();
        if guard.buffer.is_none() || guard.keys.len() != DESCRIPTOR_TABLE_SLOTS {
            return;
        }
        let h = fnv1a_desc_key(key);
        let mut chosen = ((h.wrapping_add(DESCRIPTOR_TABLE_MAX_PROBES - 1)) & DESCRIPTOR_TABLE_MASK)
            as usize;
        for k in 0..DESCRIPTOR_TABLE_MAX_PROBES {
            let s = (h.wrapping_add(k) & DESCRIPTOR_TABLE_MASK) as usize;
            if guard.keys[s] == key || guard.keys[s] == [0u32; 8] {
                chosen = s;
                break;
            }
        }
        guard.keys[chosen] = key;
        let offset =
            DESCRIPTOR_TABLE_HEADER_BYTES + (chosen * DESCRIPTOR_TABLE_ENTRY_BYTES) as u64;
        let mut record = [0u8; DESCRIPTOR_TABLE_ENTRY_BYTES];
        for (i, &w) in key.iter().enumerate() {
            record[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        record[32..36].copy_from_slice(&slot_index.to_le_bytes());
        record[36..40].copy_from_slice(&kind.to_le_bytes());
        if let Some(ref mut buf) = guard.buffer {
            let _ = buf.write_bytes(offset, &record);
        }
    }

    /// Resolves a raw GFX10 `T#` descriptor (`words`) from either `CreatePlacedSRV`/`UAV` or
    /// dual-home filtered descriptor-heap scanning into a live Bindless Set 0 `VkImageView` slot,
    /// returning its encoded `dword 6` (`tsharp_index_word`) if a live texture matches.
    pub fn resolve_tsharp_for_filter(
        &self,
        _raw_slot_va: u64,
        words: [u32; 8],
        is_storage: bool,
    ) -> Option<u32> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        let clean_words = tsharp_key(words);
        let decoded = DecodedTsharp::decode(&clean_words)?;
        let submitter = self.submitter.upgrade()?;
        let expected_shape = vk_memory::TextureShape {
            width: decoded.width,
            height: decoded.height,
            samples: decoded.samples.clamp(1, u8::MAX as u32) as u8,
            mip_levels: decoded.mip_count.clamp(1, u8::MAX as u32) as u8,
            array_layers: decoded.layer_count.clamp(1, u16::MAX as u32) as u16,
        };
        let resource_id =
            submitter.lookup_texture_id_by_va(decoded.address, Some(expected_shape))?;
        let view_dim = match decoded.image_type {
            Gfx10ImageType::Image1d => 2,
            Gfx10ImageType::Image1dArray => 3,
            Gfx10ImageType::Image2d => 4,
            Gfx10ImageType::Image2dArray => 5,
            Gfx10ImageType::Image2dMsaa => 6,
            Gfx10ImageType::Image2dMsaaArray => 7,
            Gfx10ImageType::Image3d => 8,
            Gfx10ImageType::Cube => 9,
        };
        self.bind_image_descriptor(resource_id, 0, view_dim, is_storage, clean_words)
    }

    fn bind_placed_srv_descriptor(
        &self,
        dest_va: u64,
        placed_desc: &vk_d3d12x::D3d12ResourceDesc,
        dxgi_format: u32,
        view_dimension: u32,
        words: [u32; 8],
    ) -> Option<u32> {
        let clean_words = tsharp_key(words);
        let decoded = DecodedTsharp::decode(&clean_words)?;
        let submitter = self.submitter.upgrade()?;
        if let Some(resource_id) = submitter.ensure_placed_texture(decoded.address, placed_desc) {
            return self.bind_image_descriptor(
                resource_id,
                dxgi_format,
                view_dimension,
                false,
                clean_words,
            );
        }
        self.resolve_tsharp_for_filter(dest_va, clean_words, false)
    }

    fn bind_image_descriptor(
        &self,
        resource_id: ResourceId,
        dxgi_format: u32,
        view_dimension: u32,
        is_storage: bool,
        words: [u32; 8],
    ) -> Option<u32> {
        let submitter = self.submitter.upgrade()?;
        let info = submitter.lookup_image_descriptor_info(resource_id)?;
        if is_storage && !info.supports_storage {
            return None;
        }
        if !is_storage && !info.supports_sampled {
            return None;
        }

        let clean_words = tsharp_key(words);
        let decoded = DecodedTsharp::decode(&clean_words);
        let (key, binding) = build_bindless_view_key(
            &self.device,
            resource_id,
            &info,
            dxgi_format,
            view_dimension,
            decoded,
            is_storage,
            |fmt, usage| submitter.supports_image_view_format_for_usage(resource_id, fmt, usage),
        )?;
        if !self.config.binding_enabled(binding) {
            return None;
        }
        let dim = key.dimension;
        let view_format = key.format;

        let vk_view = submitter.get_or_create_bindless_image_view(resource_id, &key)?;

        let (cur_seq, completed_seq) = submitter.retire_seq_watermark();
        let (slot, newly_allocated) = {
            let mut alloc = self.allocator.lock();
            alloc.gc_retired(completed_seq);
            alloc.acquire_view(key, cur_seq).ok()?
        };
        let cap = self.config.counts[binding as usize];
        if slot.index == 0 || slot.index >= cap {
            let mut alloc = self.allocator.lock();
            alloc.release_view(&key, cur_seq);
            alloc.evict_view(&key, cur_seq);
            return None;
        }
        self.resource_views
            .lock()
            .entry(resource_id)
            .or_default()
            .push(key);

        if newly_allocated && self.config.update_after_bind {
            let layout = if is_storage {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            };
            let desc_type = if is_storage {
                vk::DescriptorType::STORAGE_IMAGE
            } else {
                vk::DescriptorType::SAMPLED_IMAGE
            };
            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(vk_view)
                .image_layout(layout)];
            let mut writes = vec![
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set0)
                    .dst_binding(binding)
                    .dst_array_element(slot.index)
                    .descriptor_type(desc_type)
                    .image_info(&img_info),
            ];
            // Also populate 32-bit / 64-bit atomic storage bindings (4, 7, 29) when applicable.
            if is_storage {
                if view_format == vk::Format::R32_UINT
                    && let Some(b_r32) = r32ui_binding(dim)
                    && self.config.binding_enabled(b_r32)
                    && slot.index < self.config.counts[b_r32 as usize]
                {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.set0)
                            .dst_binding(b_r32)
                            .dst_array_element(slot.index)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&img_info),
                    );
                }
                if view_format == vk::Format::R64_UINT
                    && let Some(b_r64) = r64ui_binding(dim)
                    && self.config.binding_enabled(b_r64)
                    && slot.index < self.config.counts[b_r64 as usize]
                {
                    writes.push(
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.set0)
                            .dst_binding(b_r64)
                            .dst_array_element(slot.index)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&img_info),
                    );
                }
            }
            // SAFETY: `self.set0` was created with `UPDATE_AFTER_BIND`, `binding` & `slot.index`
            // were validated in-bounds, and `vk_view` is owned by `submitter` until GPU retirement.
            unsafe {
                self.device.raw().update_descriptor_sets(&writes, &[]);
            }
        }

        let kind = bindless_kind_bits(dim, is_storage);
        self.write_desc_table_entry(clean_words, slot.index, kind);
        tracing::trace!(
            res_id = resource_id.0,
            slot = slot.index,
            binding,
            kind,
            is_storage,
            "bind_image_descriptor bound Set 0 view"
        );
        Some(tsharp_index_word(slot.index, kind))
    }

    fn bind_sampler_descriptor(&self, spec: SamplerSpec) -> Option<u32> {
        if !self.config.binding_enabled(BINDING_SAMPLER) {
            return None;
        }
        let sampler_key = [
            spec.words[0],
            spec.words[1],
            spec.words[2],
            spec.words[3],
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
        ];
        let sanitize_bc = |c: f32| if c.is_finite() { c } else { 0.0 };
        let bc = [
            sanitize_bc(spec.border_color[0]),
            sanitize_bc(spec.border_color[1]),
            sanitize_bc(spec.border_color[2]),
            sanitize_bc(spec.border_color[3]),
        ];
        let uses_border = spec.address_u == 4 || spec.address_v == 4 || spec.address_w == 4;
        let bc_key = if uses_border {
            bc.map(|c| if c == 0.0 { 0u32 } else { c.to_bits() })
        } else {
            [0u32; 4]
        };
        let cache_key = (spec.words, bc_key);
        let mut cache = self.samplers.lock();
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        if let Some(&(slot, _)) = cache.get(&cache_key) {
            self.write_desc_table_entry(sampler_key, slot, 0);
            return None;
        }

        let handle = {
            let mut alloc = self.allocator.lock();
            if let Some(sub) = self.submitter.upgrade() {
                let (_, completed) = sub.retire_seq_watermark();
                alloc.gc_retired(completed);
            }
            alloc.alloc_sampler().ok()?
        };
        let slot = handle.index;
        if slot == 0 || slot >= self.config.sampler_capacity() {
            let mut alloc = self.allocator.lock();
            alloc.retire_sampler(handle, 0);
            alloc.gc_retired(0);
            return None;
        }

        let caps = self.device.caps();
        // Use native `MIRROR_CLAMP_TO_EDGE` for D3D12 `MIRROR_ONCE` (5) when enabled on the
        // device; fall back safely to `CLAMP_TO_EDGE` otherwise (`VUID-VkSamplerCreateInfo-addressModeU-01079`).
        let mirror_once = if caps.sampler_mirror_clamp_to_edge {
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
        } else {
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        };
        let map_addr = |mode: u32| match mode {
            2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            5 => mirror_once,
            _ => vk::SamplerAddressMode::REPEAT,
        };
        let map_cmp = |func: u32| match func {
            2 => vk::CompareOp::LESS,
            3 => vk::CompareOp::EQUAL,
            4 => vk::CompareOp::LESS_OR_EQUAL,
            5 => vk::CompareOp::GREATER,
            6 => vk::CompareOp::NOT_EQUAL,
            7 => vk::CompareOp::GREATER_OR_EQUAL,
            8 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::NEVER,
        };
        let aniso_enable = spec.max_anisotropy > 1 && caps.sampler_anisotropy;
        let max_aniso = (spec.max_anisotropy.max(1) as f32).min(self.max_sampler_anisotropy);
        let reduction = (spec.filter >> 7) & 3;
        let compare_enable = reduction == 1;
        let mut reduction_ci = if caps.sampler_filter_minmax && (reduction == 2 || reduction == 3) {
            Some(vk::SamplerReductionModeCreateInfo::default().reduction_mode(
                if reduction == 2 {
                    vk::SamplerReductionMode::MIN
                } else {
                    vk::SamplerReductionMode::MAX
                },
            ))
        } else {
            None
        };
        let mag_filter = if (spec.filter & 0x04) != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let min_filter = if (spec.filter & 0x10) != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let mipmap_mode = if (spec.filter & 0x01) != 0 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        };
        let clamped_min = if spec.min_lod.is_finite() {
            spec.min_lod.max(0.0)
        } else {
            0.0
        };
        let clamped_max = if spec.max_lod.is_finite() {
            spec.max_lod.max(clamped_min)
        } else {
            vk::LOD_CLAMP_NONE
        };
        // VUID-VkSamplerCreateInfo-mipLodBias-01069: clamp strictly to device `maxSamplerLodBias`.
        let clamped_bias = if spec.mip_lod_bias.is_finite() {
            spec.mip_lod_bias
                .clamp(-self.max_sampler_lod_bias, self.max_sampler_lod_bias)
        } else {
            0.0
        };

        let (border_color, mut custom_border_ci) = if !uses_border || bc == [0.0, 0.0, 0.0, 0.0] {
            (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None)
        } else if bc == [0.0, 0.0, 0.0, 1.0] {
            (vk::BorderColor::FLOAT_OPAQUE_BLACK, None)
        } else if bc == [1.0, 1.0, 1.0, 1.0] {
            (vk::BorderColor::FLOAT_OPAQUE_WHITE, None)
        } else if caps.custom_border_color
            && caps.custom_border_color_without_format
            && self.custom_border_samplers.load(Ordering::Relaxed)
                < caps.max_custom_border_color_samplers
        {
            (
                vk::BorderColor::FLOAT_CUSTOM_EXT,
                Some(
                    vk::SamplerCustomBorderColorCreateInfoEXT::default()
                        .custom_border_color(vk::ClearColorValue { float32: bc })
                        .format(vk::Format::UNDEFINED),
                ),
            )
        } else if bc[0] >= 0.5 && bc[1] >= 0.5 && bc[2] >= 0.5 && bc[3] >= 0.5 {
            (vk::BorderColor::FLOAT_OPAQUE_WHITE, None)
        } else if bc[3] >= 0.5 {
            (vk::BorderColor::FLOAT_OPAQUE_BLACK, None)
        } else {
            (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None)
        };

        let mut ci = vk::SamplerCreateInfo::default()
            .mag_filter(mag_filter)
            .min_filter(min_filter)
            .mipmap_mode(mipmap_mode)
            .address_mode_u(map_addr(spec.address_u))
            .address_mode_v(map_addr(spec.address_v))
            .address_mode_w(map_addr(spec.address_w))
            .mip_lod_bias(clamped_bias)
            .anisotropy_enable(aniso_enable)
            .max_anisotropy(max_aniso)
            .compare_enable(compare_enable)
            .compare_op(map_cmp(spec.comparison_func))
            .min_lod(clamped_min)
            .max_lod(clamped_max)
            .border_color(border_color);
        if let Some(ref mut cb) = custom_border_ci {
            ci = ci.push_next(cb);
        }
        if let Some(ref mut red) = reduction_ci {
            ci = ci.push_next(red);
        }
        // SAFETY: `ci` fields were sanitized against probed device capabilities.
        let sampler = match unsafe { self.device.raw().create_sampler(&ci, None) } {
            Ok(s) => {
                if custom_border_ci.is_some() {
                    self.custom_border_samplers.fetch_add(1, Ordering::Relaxed);
                }
                s
            }
            Err(_) => {
                // Free the pre-allocated bindless sampler slot on `vkCreateSampler` failure.
                let mut alloc = self.allocator.lock();
                alloc.retire_sampler(handle, 0);
                alloc.gc_retired(0);
                return None;
            }
        };

        if self.config.update_after_bind {
            let img_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(self.set0)
                .dst_binding(BINDING_SAMPLER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&img_info)];
            // SAFETY: `self.set0` supports `UPDATE_AFTER_BIND` and `slot < sampler_capacity`.
            unsafe {
                self.device.raw().update_descriptor_sets(&write, &[]);
            }
        }

        cache.insert(cache_key, (slot, sampler));
        self.write_desc_table_entry(sampler_key, slot, 0);
        tracing::trace!(slot, words = ?spec.words, "bind_sampler_descriptor bound Set 0 sampler");
        // Never overwrite S# word 3 in guest memory: shaders resolve samplers via `%desc_lookup_fn`
        // hashing `[w0, w1, w2, w3, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]`.
        None
    }

    /// Decodes a raw 4-dword GFX10 hardware `S#` sampler descriptor (such as a shader-embedded
    /// literal static sampler from `ShaderArtifactManifest::literal_samplers`) into a Set 0
    /// `VkSampler`, binds it in `BINDING_SAMPLER`, and inserts `[w0..w3, u32::MAX*4] -> slot`
    /// into `BINDING_DESCRIPTOR_TABLE`.
    ///
    /// Bit layout follows AMD GFX10 `SQ_IMG_SAMP_WORD0..3`:
    /// - `WORD0`: `CLAMP_X[2:0]`, `CLAMP_Y[5:3]`, `CLAMP_Z[8:6]`, `MAX_ANISO_RATIO[11:9]`,
    ///   `DEPTH_COMPARE_FUNC[14:12]`, `FORCE_UNNORMALIZED[15]`, `FILTER_MODE[30:29]`.
    /// - `WORD1`: `MIN_LOD[11:0]`, `MAX_LOD[23:12]` (4.8 unsigned fixed-point).
    /// - `WORD2`: `LOD_BIAS[13:0]` (signed 5.8 fixed-point), `XY_MAG_FILTER[21:20]`,
    ///   `XY_MIN_FILTER[23:22]`, `MIP_FILTER[27:26]`.
    /// - `WORD3`: `BORDER_COLOR_PTR[11:0]`, `BORDER_COLOR_TYPE[31:30]`.
    pub fn register_literal_sampler(&self, words: [u32; 4]) -> Option<u32> {
        if self.destroyed.load(Ordering::Acquire) || !self.config.binding_enabled(BINDING_SAMPLER) {
            return None;
        }
        let sampler_key = [
            words[0],
            words[1],
            words[2],
            words[3],
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
        ];
        let cache_key = (words, [0u32; 4]);
        let mut cache = self.samplers.lock();
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        if let Some(&(slot, _)) = cache.get(&cache_key) {
            self.write_desc_table_entry(sampler_key, slot, 0);
            return Some(slot);
        }

        let handle = {
            let mut alloc = self.allocator.lock();
            if let Some(sub) = self.submitter.upgrade() {
                let (_, completed) = sub.retire_seq_watermark();
                alloc.gc_retired(completed);
            }
            alloc.alloc_sampler().ok()?
        };
        let slot = handle.index;
        if slot == 0 || slot >= self.config.sampler_capacity() {
            let mut alloc = self.allocator.lock();
            alloc.retire_sampler(handle, 0);
            alloc.gc_retired(0);
            return None;
        }

        let caps = self.device.caps();
        let mirror_once = if caps.sampler_mirror_clamp_to_edge {
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
        } else {
            vk::SamplerAddressMode::CLAMP_TO_EDGE
        };
        let map_gfx10_clamp = |mode: u32| match mode & 7 {
            0 => vk::SamplerAddressMode::REPEAT,
            1 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            6 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            3 | 5 | 7 => mirror_once,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        };
        let map_xy_filter = |f: u32| match f & 3 {
            1 | 3 => vk::Filter::LINEAR,
            _ => vk::Filter::NEAREST,
        };
        let map_gfx10_cmp = |func: u32| match func & 7 {
            1 => vk::CompareOp::LESS,
            2 => vk::CompareOp::EQUAL,
            3 => vk::CompareOp::LESS_OR_EQUAL,
            4 => vk::CompareOp::GREATER,
            5 => vk::CompareOp::NOT_EQUAL,
            6 => vk::CompareOp::GREATER_OR_EQUAL,
            7 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::NEVER,
        };

        let w0 = words[0];
        let w1 = words[1];
        let w2 = words[2];
        let w3 = words[3];

        let mut addr_u = map_gfx10_clamp(w0);
        let mut addr_v = map_gfx10_clamp(w0 >> 3);
        let addr_w = map_gfx10_clamp(w0 >> 6);
        let max_aniso_u = 1u32 << ((w0 >> 9) & 7).min(4);
        let cmp_raw = (w0 >> 12) & 7;
        let unnormalized = ((w0 >> 15) & 1) != 0;
        let filter_mode = (w0 >> 29) & 3;

        let mut min_lod = (w1 & 0xFFF) as f32 / 256.0;
        let mut max_lod = (((w1 >> 12) & 0xFFF) as f32 / 256.0).max(min_lod);

        let bias_raw = w2 & 0x3FFF;
        let mut lod_bias = (((bias_raw ^ 0x2000) as i32 - 0x2000) as f32 / 256.0)
            .clamp(-self.max_sampler_lod_bias, self.max_sampler_lod_bias);
        let mag_filter = map_xy_filter(w2 >> 20);
        let mut min_filter = map_xy_filter(w2 >> 22);
        let mip_raw = (w2 >> 26) & 3;
        let mut mipmap_mode = if mip_raw == 2 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        };
        if mip_raw == 0 {
            min_lod = 0.0;
            max_lod = 0.25;
        }

        let border_color = match (w3 >> 30) & 3 {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        };

        let mut reduction_ci = if caps.sampler_filter_minmax && !unnormalized {
            match filter_mode {
                1 => Some(
                    vk::SamplerReductionModeCreateInfo::default()
                        .reduction_mode(vk::SamplerReductionMode::MIN),
                ),
                2 => Some(
                    vk::SamplerReductionModeCreateInfo::default()
                        .reduction_mode(vk::SamplerReductionMode::MAX),
                ),
                _ => None,
            }
        } else {
            None
        };
        let mut aniso_enable =
            !unnormalized && reduction_ci.is_none() && max_aniso_u > 1 && caps.sampler_anisotropy;
        let max_aniso = (max_aniso_u as f32).min(self.max_sampler_anisotropy);
        let mut compare_enable = !unnormalized && reduction_ci.is_none() && cmp_raw != 0;

        if unnormalized {
            // VUID-VkSamplerCreateInfo-unnormalizedCoordinates-01072..01076.
            let clamp_or_border = |m: vk::SamplerAddressMode| {
                if m == vk::SamplerAddressMode::CLAMP_TO_BORDER {
                    m
                } else {
                    vk::SamplerAddressMode::CLAMP_TO_EDGE
                }
            };
            addr_u = clamp_or_border(addr_u);
            addr_v = clamp_or_border(addr_v);
            min_filter = mag_filter;
            mipmap_mode = vk::SamplerMipmapMode::NEAREST;
            lod_bias = 0.0;
            min_lod = 0.0;
            max_lod = 0.0;
            aniso_enable = false;
            compare_enable = false;
        }

        let mut ci = vk::SamplerCreateInfo::default()
            .mag_filter(mag_filter)
            .min_filter(min_filter)
            .mipmap_mode(mipmap_mode)
            .address_mode_u(addr_u)
            .address_mode_v(addr_v)
            .address_mode_w(addr_w)
            .mip_lod_bias(lod_bias)
            .anisotropy_enable(aniso_enable)
            .max_anisotropy(max_aniso)
            .compare_enable(compare_enable)
            .compare_op(map_gfx10_cmp(cmp_raw))
            .min_lod(min_lod)
            .max_lod(max_lod)
            .border_color(border_color)
            .unnormalized_coordinates(unnormalized);
        if let Some(ref mut red) = reduction_ci {
            ci = ci.push_next(red);
        }

        // SAFETY: `ci` fields were sanitized against probed device capabilities and Vulkan VUIDs.
        let sampler = match unsafe { self.device.raw().create_sampler(&ci, None) } {
            Ok(s) => s,
            Err(_) => {
                let mut alloc = self.allocator.lock();
                alloc.retire_sampler(handle, 0);
                alloc.gc_retired(0);
                return None;
            }
        };

        if self.config.update_after_bind {
            let img_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(self.set0)
                .dst_binding(BINDING_SAMPLER)
                .dst_array_element(slot)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&img_info)];
            // SAFETY: `self.set0` supports `UPDATE_AFTER_BIND` and `slot < sampler_capacity`.
            unsafe {
                self.device.raw().update_descriptor_sets(&write, &[]);
            }
        }

        cache.insert(cache_key, (slot, sampler));
        self.write_desc_table_entry(sampler_key, slot, 0);
        tracing::trace!(slot, words = ?words, "register_literal_sampler bound Set 0 literal S#");
        Some(slot)
    }
}

impl DescriptorHook for BridgeDescriptorManager {
    fn on_descriptor_write(&self, update: DescriptorUpdate) -> Option<u32> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        self.updates_written.fetch_add(1, Ordering::Relaxed);
        match update {
            DescriptorUpdate::Cbv { .. } => None,
            DescriptorUpdate::Srv {
                dest_va,
                resource_id,
                dxgi_format,
                view_dimension,
                is_buffer,
                words,
                placed_desc,
            } => {
                if is_buffer {
                    None
                } else if let Some(id) = resource_id {
                    self.bind_image_descriptor(id, dxgi_format, view_dimension, false, words)
                } else if let Some(desc) = placed_desc {
                    self.bind_placed_srv_descriptor(dest_va, &desc, dxgi_format, view_dimension, words)
                } else {
                    self.resolve_tsharp_for_filter(dest_va, words, false)
                }
            }
            DescriptorUpdate::Uav {
                dest_va,
                resource_id,
                dxgi_format,
                view_dimension,
                is_buffer,
                words,
            } => {
                if is_buffer {
                    None
                } else if let Some(id) = resource_id {
                    self.bind_image_descriptor(id, dxgi_format, view_dimension, true, words)
                } else {
                    self.resolve_tsharp_for_filter(dest_va, words, true)
                }
            }
            DescriptorUpdate::Sampler {
                dest_va: _,
                filter,
                address_u,
                address_v,
                address_w,
                mip_lod_bias,
                max_anisotropy,
                comparison_func,
                border_color,
                min_lod,
                max_lod,
                words,
            } => self.bind_sampler_descriptor(SamplerSpec {
                filter,
                address_u,
                address_v,
                address_w,
                mip_lod_bias,
                max_anisotropy,
                comparison_func,
                border_color,
                min_lod,
                max_lod,
                words,
            }),
        }
    }

    fn on_destroy_resource(&self, id: ResourceId) {
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        let Some(keys) = self.resource_views.lock().remove(&id) else {
            return;
        };
        let (retire_seq, completed_seq) = self
            .submitter
            .upgrade()
            .map_or((0, 0), |s| s.retire_seq_watermark());
        let mut alloc = self.allocator.lock();
        for key in keys {
            if alloc.release_view(&key, retire_seq) == Some(0) {
                alloc.evict_view(&key, retire_seq);
            }
        }
        alloc.gc_retired(completed_seq);
    }
}

struct SamplerSpec {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    comparison_func: u32,
    border_color: [f32; 4],
    min_lod: f32,
    max_lod: f32,
    words: [u32; 4],
}

impl Drop for BridgeDescriptorManager {
    fn drop(&mut self) {
        self.destroy_resources();
    }
}

//! Live Bindless Set 0 descriptor table manager (`BridgeDescriptorManager`) implementing
//! [`vk_d3d12x::DescriptorHook`].
//!
//! Allocates and binds the Set 0 `BINDING_DESCRIPTOR_TABLE` (`binding = 2`) SSBO, manages
//! generational sampled/storage/sampler bindless slots via [`vk_backend::BindlessAllocator`],
//! updates Set 0 descriptors via `vkUpdateDescriptorSets`, and returns `tsharp_index_word`
//! values stamped directly into guest `T#` dword 6.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_backend::{
    BINDING_DESCRIPTOR_TABLE, BINDING_SAMPLER, BindlessAllocator, BindlessConfig, ComponentClass,
    ImageDimension, ViewKey, VulkanDevice, sampled_binding, storage_binding,
};
use vk_cmd_ir::ResourceId;
use vk_d3d12x::{DescriptorHook, DescriptorUpdate};
use vk_replay::{OwnedBdaBuffer, VulkanSubAllocator};
use vk_textures::{DecodedTsharp, Gfx10ImageType, tsharp_index_word, tsharp_key};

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
    samplers: Mutex<FxHashMap<[u32; 4], (u32, vk::Sampler)>>,
    fallback_sampler: Mutex<Option<vk::Sampler>>,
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
        // Populate Set 0 `BINDING_SAMPLER` fallback slot 0 with a valid linear-clamp `VkSampler`
        // so shaders using inline literal samplers or unregistered S# descriptors never sample
        // through an uninitialized null descriptor.
        let fallback_sampler = if config.binding_enabled(BINDING_SAMPLER) {
            let sci = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .min_lod(0.0)
                .max_lod(vk::LOD_CLAMP_NONE);
            // SAFETY: `device` is valid and `sci` uses baseline Vulkan 1.0 sampler parameters.
            match unsafe { device.raw().create_sampler(&sci, None) } {
                Ok(s) => {
                    let img_info = [vk::DescriptorImageInfo::default().sampler(s)];
                    let write = [vk::WriteDescriptorSet::default()
                        .dst_set(set0)
                        .dst_binding(BINDING_SAMPLER)
                        .dst_array_element(0)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&img_info)];
                    // SAFETY: `set0` is live and `BINDING_SAMPLER` slot 0 is reserved for fallback.
                    unsafe { device.raw().update_descriptor_sets(&write, &[]) };
                    Some(s)
                }
                Err(_) => None,
            }
        } else {
            None
        };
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
            fallback_sampler: Mutex::new(fallback_sampler),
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
        drop(samplers);
        if let Some(s) = self.fallback_sampler.lock().take() {
            // SAFETY: Caller has waited for GPU idle before tearing down host resources.
            unsafe { self.device.raw().destroy_sampler(s, None) };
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
        let resource_id = submitter.lookup_texture_id_by_va(decoded.address, Some(expected_shape))?;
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
        self.bind_image_descriptor(resource_id, view_dim, is_storage, clean_words)
    }

    fn bind_image_descriptor(
        &self,
        resource_id: ResourceId,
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

        let dim = match view_dimension {
            2 => ImageDimension::Dim1d,
            3 => ImageDimension::Dim1dArray,
            5 | 9 | 10 => ImageDimension::Dim2dArray,
            6 => ImageDimension::Dim2dMs,
            7 => ImageDimension::Dim2dMsArray,
            8 => ImageDimension::Dim3d,
            _ if info.is_volume => ImageDimension::Dim3d,
            _ if info.array_layers > 1 => ImageDimension::Dim2dArray,
            _ => ImageDimension::Dim2d,
        };
        let view_type = match dim {
            ImageDimension::Dim1d => vk::ImageViewType::TYPE_1D,
            ImageDimension::Dim1dArray => vk::ImageViewType::TYPE_1D_ARRAY,
            ImageDimension::Dim2dArray | ImageDimension::Dim2dMsArray => {
                vk::ImageViewType::TYPE_2D_ARRAY
            }
            ImageDimension::Dim3d => vk::ImageViewType::TYPE_3D,
            ImageDimension::Dim2d | ImageDimension::Dim2dMs => vk::ImageViewType::TYPE_2D,
        };
        let comp_class = component_class_for_format(info.format);
        let binding = if is_storage {
            storage_binding(dim, comp_class)?
        } else {
            sampled_binding(dim, comp_class)?
        };
        if !self.config.binding_enabled(binding) {
            return None;
        }

        let key = ViewKey {
            resource_id,
            image_raw: vk::Handle::as_raw(info.image),
            dimension: dim,
            view_type,
            format: info.format,
            aspect_mask: info.aspects,
            base_mip_level: 0,
            level_count: info.mip_levels,
            base_array_layer: 0,
            layer_count: info.array_layers,
            swizzle: [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
            ],
            min_lod_bits: 0,
            needs_storage_slot: is_storage,
        };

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
                .image_view(info.view)
                .image_layout(layout)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(self.set0)
                .dst_binding(binding)
                .dst_array_element(slot.index)
                .descriptor_type(desc_type)
                .image_info(&img_info)];
            // SAFETY: `self.set0` was created with `UPDATE_AFTER_BIND`, `binding` & `slot.index`
            // were validated in-bounds, and `info.view` is owned by `submitter` until GPU idle.
            unsafe {
                self.device.raw().update_descriptor_sets(&write, &[]);
            }
        }

        let dim_tag_bit: u32 = match dim {
            ImageDimension::Dim2d => 0,
            ImageDimension::Dim2dArray => 1,
            ImageDimension::Dim3d => 2,
            ImageDimension::Dim1d => 3,
            ImageDimension::Dim1dArray => 4,
            ImageDimension::Dim2dMs => 5,
            ImageDimension::Dim2dMsArray => 6,
        };
        let kind = 1u32 << (dim_tag_bit + if is_storage { 8 } else { 0 });
        self.write_desc_table_entry(words, slot.index, kind);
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
        let mut cache = self.samplers.lock();
        if let Some(&(slot, _)) = cache.get(&spec.words) {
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

        // Use native `MIRROR_CLAMP_TO_EDGE` for D3D12 `MIRROR_ONCE` (5) when enabled on the
        // device; fall back safely to `CLAMP_TO_EDGE` otherwise (`VUID-VkSamplerCreateInfo-addressModeU-01079`).
        let mirror_once = if self.device.caps().sampler_mirror_clamp_to_edge {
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
        let aniso_enable = spec.max_anisotropy > 1 && self.device.caps().sampler_anisotropy;
        let max_aniso = (spec.max_anisotropy.max(1) as f32).min(self.max_sampler_anisotropy);
        let compare_enable = (spec.filter & 0x80) != 0;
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

        let ci = vk::SamplerCreateInfo::default()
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
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        // SAFETY: `ci` fields were sanitized against probed device capabilities.
        let sampler = match unsafe { self.device.raw().create_sampler(&ci, None) } {
            Ok(s) => s,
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

        cache.insert(spec.words, (slot, sampler));
        self.write_desc_table_entry(sampler_key, slot, 0);
        tracing::trace!(slot, words = ?spec.words, "bind_sampler_descriptor bound Set 0 sampler");
        // Never overwrite S# word 3 in guest memory: shaders resolve samplers via `%desc_lookup_fn`
        // hashing `[w0, w1, w2, w3, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]`.
        None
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
                view_dimension,
                is_buffer,
                words,
                ..
            } => {
                if is_buffer {
                    None
                } else if let Some(id) = resource_id {
                    self.bind_image_descriptor(id, view_dimension, false, words)
                } else {
                    self.resolve_tsharp_for_filter(dest_va, words, false)
                }
            }
            DescriptorUpdate::Uav {
                dest_va,
                resource_id,
                view_dimension,
                is_buffer,
                words,
                ..
            } => {
                if is_buffer {
                    None
                } else if let Some(id) = resource_id {
                    self.bind_image_descriptor(id, view_dimension, true, words)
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

fn component_class_for_format(format: vk::Format) -> ComponentClass {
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

struct SamplerSpec {
    filter: u32,
    address_u: u32,
    address_v: u32,
    address_w: u32,
    mip_lod_bias: f32,
    max_anisotropy: u32,
    comparison_func: u32,
    min_lod: f32,
    max_lod: f32,
    words: [u32; 4],
}

impl Drop for BridgeDescriptorManager {
    fn drop(&mut self) {
        self.destroy_resources();
    }
}

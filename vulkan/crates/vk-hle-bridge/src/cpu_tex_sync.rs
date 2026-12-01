//! Unified-memory CPU-owned (`TitleCpu`) texture synchronization bridging guest XMem writes
//! (Bink2 linear YUV planes, dynamic UI font atlases, DirectStorage-streamed BC1/BC5/BC7 swizzled
//! textures) into live optimal-tiling `VkImage`s before command-list replay.
//!
//! - **Fast Path A (`SwizzleMode::Linear` inside live sparse arena):** Zero-copy GPU
//!   `vkCmdCopyBufferToImage` directly from the sparse arena chunk `VkBuffer` after
//!   `record_sparse_pre_uploads`, eliminating CPU copies for 4K video and font atlases.
//! - **Path B (Swizzled `Sw256B*` / `Sw4Kb*` / `Sw64Kb*` or cross-chunk Linear):** Reads resident
//!   64 KiB pages from [`vk_memory::AddressSpace`], detiles via [`vk_textures::SurfaceLayout`],
//!   and stages into a sub-allocated [`vk_replay::OwnedBdaBuffer`] retired cleanly on `submit_seq`.

use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::{QueueRole, VulkanDevice};
use vk_cmd_ir::{GpuVa, ResourceId, dxgi_format_element};
use vk_d3d12x::D3d12ResourceDesc;
use vk_memory::{AddressSpace, PAGE_SIZE};
use vk_replay::{
    ImageLayoutOverlay, LayoutAccess, OwnedBdaBuffer, ReplayResourceTable, VulkanSubAllocator,
};
use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

/// Upper bound on CPU-detiled staging bytes for a single swizzled texture upload (64 MiB).
const MAX_CPU_DETILE_BYTES: u64 = 64 * 1024 * 1024;
const PAGE_MASK: u64 = !(PAGE_SIZE - 1);

#[derive(Clone)]
struct CpuTextureEntry {
    resource_id: ResourceId,
    guest_va: u64,
    layout: SurfaceLayout,
    image: vk::Image,
    aspects: vk::ImageAspectFlags,
    mip_levels: u32,
    array_layers: u32,
    supports_sampled: bool,
}

#[derive(Default)]
struct CpuTextureSyncState {
    entries: FxHashMap<ResourceId, CpuTextureEntry>,
    page_to_textures: FxHashMap<u64, Vec<ResourceId>>,
    dirty_set: FxHashSet<ResourceId>,
}

/// Prepared GPU copy descriptors for one CPU-owned texture upload.
pub(crate) struct PreparedCpuTextureUpload {
    pub(crate) resource_id: ResourceId,
    pub(crate) image: vk::Image,
    pub(crate) aspects: vk::ImageAspectFlags,
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) supports_sampled: bool,
    pub(crate) src_buffer: vk::Buffer,
    pub(crate) regions: Vec<vk::BufferImageCopy>,
}

/// Batch of prepared CPU-owned texture uploads ready to record at the start of a command buffer.
#[derive(Default)]
pub(crate) struct PreparedCpuTextureBatch {
    pub(crate) uploads: Vec<PreparedCpuTextureUpload>,
    pub(crate) staging_buffers: Vec<OwnedBdaBuffer>,
    pub(crate) has_sparse_arena_copy: bool,
}

impl PreparedCpuTextureBatch {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.uploads.is_empty()
    }
}

/// Resolves the GFX10 [`SwizzleMode`] for a `TitleCpu` texture description, matching
/// `vk-d3d12x/src/device/resource_layout.rs`.
#[inline]
fn resolve_cpu_texture_swizzle(desc: &D3d12ResourceDesc, dim: SurfaceDimension) -> Option<SwizzleMode> {
    match desc.layout {
        0 if dim == SurfaceDimension::Tex1d => Some(SwizzleMode::Linear),
        0 => Some(SwizzleMode::Sw4KbS),
        1 => Some(SwizzleMode::Linear),
        l if (l & !0xFF) == 0x100 => SwizzleMode::from_raw(l & 0xFF),
        _ => None,
    }
}

/// Tracks `TitleCpu` textures placed in unified guest memory and plans dirty GPU uploads on each
/// submission with O(dirty_pages) lookup overhead.
#[derive(Default)]
pub(crate) struct CpuTextureSyncManager {
    state: Mutex<CpuTextureSyncState>,
}

impl CpuTextureSyncManager {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Registers a newly created texture if it is CPU-owned (`TitleCpu`, no RTV/DSV/UAV flags)
    /// and placed at a non-null guest VA with an addressable GFX10 layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_texture(
        &self,
        resource_id: ResourceId,
        desc: &D3d12ResourceDesc,
        gpu_va: GpuVa,
        image: vk::Image,
        aspects: vk::ImageAspectFlags,
        mip_levels: u32,
        array_layers: u32,
        supports_transfer_dst: bool,
        supports_sampled: bool,
    ) {
        if !supports_transfer_dst
            || gpu_va.is_null()
            || (desc.flags & 0x7) != 0
            || desc.sample_desc.count > 1
            || aspects != vk::ImageAspectFlags::COLOR
        {
            return;
        }
        let dim = match desc.dimension {
            2 => SurfaceDimension::Tex1d,
            3 => SurfaceDimension::Tex2d,
            4 => SurfaceDimension::Tex3d,
            _ => return,
        };
        let Some((elem_bytes, block_dim)) = dxgi_format_element(desc.format) else {
            return;
        };
        let Some(swizzle) = resolve_cpu_texture_swizzle(desc, dim) else {
            return;
        };
        if !(elem_bytes as u32).is_power_of_two() || elem_bytes > 16 {
            return;
        }
        let Ok(width) = u32::try_from(desc.width.clamp(1, 16_384)) else {
            return;
        };
        let height = if dim == SurfaceDimension::Tex1d {
            1
        } else {
            desc.height.clamp(1, 16_384)
        };
        let depth_or_layers = if dim == SurfaceDimension::Tex3d {
            u32::from(desc.depth_or_array_size).clamp(1, 2_048)
        } else {
            array_layers.max(1)
        };
        let sdesc = SurfaceDesc {
            dimension: dim,
            width,
            height,
            depth_or_layers,
            mip_levels: mip_levels.clamp(1, 16),
            element_bytes: elem_bytes as u32,
            block_dim: block_dim as u32,
            samples: 1,
            swizzle,
        };
        let Ok(layout) = SurfaceLayout::compute(sdesc) else {
            return;
        };
        if layout.total_bytes == 0 || !layout.is_addressable() {
            return;
        }

        let entry = CpuTextureEntry {
            resource_id,
            guest_va: gpu_va.0,
            layout,
            image,
            aspects,
            mip_levels,
            array_layers,
            supports_sampled,
        };
        let mut st = self.state.lock();
        if let Some(old) = st.entries.remove(&resource_id) {
            remove_pages_locked(&mut st.page_to_textures, resource_id, old.guest_va, old.layout.total_bytes);
        }
        add_pages_locked(&mut st.page_to_textures, resource_id, entry.guest_va, entry.layout.total_bytes);
        st.dirty_set.insert(resource_id);
        st.entries.insert(resource_id, entry);
    }

    /// Removes `resource_id` from CPU texture tracking on resource destruction.
    pub(crate) fn unregister_texture(&self, resource_id: ResourceId) {
        let mut st = self.state.lock();
        st.dirty_set.remove(&resource_id);
        if let Some(old) = st.entries.remove(&resource_id) {
            remove_pages_locked(&mut st.page_to_textures, resource_id, old.guest_va, old.layout.total_bytes);
        }
    }

    /// Clears all tracked entries on submitter teardown.
    pub(crate) fn clear(&self) {
        let mut st = self.state.lock();
        st.entries.clear();
        st.page_to_textures.clear();
        st.dirty_set.clear();
    }

    fn mark_and_drain_dirty(
        &self,
        dirty_page_vas: &[u64],
        only_ids: Option<&FxHashSet<ResourceId>>,
    ) -> Vec<CpuTextureEntry> {
        let mut guard = self.state.lock();
        let st = &mut *guard;
        for &page_va in dirty_page_vas {
            let aligned = page_va & PAGE_MASK;
            if let Some(ids) = st.page_to_textures.get(&aligned) {
                for &id in ids {
                    st.dirty_set.insert(id);
                }
            }
        }
        if st.dirty_set.is_empty() {
            return Vec::new();
        }
        let drained_ids: Vec<ResourceId> = match only_ids {
            Some(filter) if filter.is_empty() => return Vec::new(),
            Some(filter) => {
                let mut matched = Vec::new();
                st.dirty_set.retain(|id| {
                    if filter.contains(id) {
                        matched.push(*id);
                        false
                    } else {
                        true
                    }
                });
                matched
            }
            None => st.dirty_set.drain().collect(),
        };
        drained_ids
            .into_iter()
            .filter_map(|id| st.entries.get(&id).cloned())
            .collect()
    }

    /// Marks any `TitleCpu` textures overlapping `dirty_page_vas` dirty, drains matching dirty
    /// entries (`only_ids == Some(filter)` drains only textures referenced by that segment so
    /// `AsyncCopy` never strands unrelated sampled textures in `TRANSFER_SRC_OPTIMAL`), and
    /// prepares zero-copy sparse-arena or staged detiled uploads outside `qpool`.
    pub(crate) fn prepare_uploads(
        &self,
        device: &Arc<VulkanDevice>,
        suballoc: &Arc<VulkanSubAllocator>,
        resources: &ReplayResourceTable,
        address_space: Option<&Arc<AddressSpace>>,
        dirty_page_vas: &[u64],
        only_ids: Option<&FxHashSet<ResourceId>>,
    ) -> PreparedCpuTextureBatch {
        let dirty_entries = self.mark_and_drain_dirty(dirty_page_vas, only_ids);
        if dirty_entries.is_empty() {
            return PreparedCpuTextureBatch::default();
        }

        let mut batch = PreparedCpuTextureBatch::default();
        for entry in dirty_entries {
            // Fast Path A: Linear texture fully bound inside a single sparse arena chunk -> zero-copy GPU DMA!
            if entry.layout.desc.swizzle == SwizzleMode::Linear
                && entry.layout.desc.dimension != SurfaceDimension::Tex3d
                && let Some(upload) = try_build_linear_sparse_upload(&entry, resources)
            {
                batch.has_sparse_arena_copy = true;
                batch.uploads.push(upload);
                continue;
            }
            // Path B: Swizzled texture (or linear fallback) read from AddressSpace & detiled into staging.
            let Some(aspace) = address_space else {
                continue;
            };
            if let Some((upload, staging)) =
                try_build_staged_detile_upload(&entry, device, suballoc, aspace)
            {
                batch.uploads.push(upload);
                batch.staging_buffers.push(staging);
            }
        }
        batch
    }
}

fn add_pages_locked(
    map: &mut FxHashMap<u64, Vec<ResourceId>>,
    id: ResourceId,
    guest_va: u64,
    total_bytes: u64,
) {
    let first = guest_va & PAGE_MASK;
    let last = guest_va.saturating_add(total_bytes.saturating_sub(1)) & PAGE_MASK;
    let mut p = first;
    while p <= last {
        let slot = map.entry(p).or_default();
        if !slot.contains(&id) {
            slot.push(id);
        }
        match p.checked_add(PAGE_SIZE) {
            Some(next) => p = next,
            None => break,
        }
    }
}

fn remove_pages_locked(
    map: &mut FxHashMap<u64, Vec<ResourceId>>,
    id: ResourceId,
    guest_va: u64,
    total_bytes: u64,
) {
    let first = guest_va & PAGE_MASK;
    let last = guest_va.saturating_add(total_bytes.saturating_sub(1)) & PAGE_MASK;
    let mut p = first;
    while p <= last {
        if let Some(slot) = map.get_mut(&p) {
            slot.retain(|&x| x != id);
            if slot.is_empty() {
                map.remove(&p);
            }
        }
        match p.checked_add(PAGE_SIZE) {
            Some(next) => p = next,
            None => break,
        }
    }
}

fn try_build_linear_sparse_upload(
    entry: &CpuTextureEntry,
    resources: &ReplayResourceTable,
) -> Option<PreparedCpuTextureUpload> {
    let total = entry.layout.total_bytes;
    let va = GpuVa(entry.guest_va);
    if !resources.is_sparse_range_bound(va, total) {
        return None;
    }
    let (src_buffer, base_off, _bda, remaining) = resources.resolve_va(va)?;
    if remaining < total {
        return None;
    }
    let elem_align = u64::from(entry.layout.desc.element_bytes.max(4));
    let mut regions = Vec::with_capacity((entry.mip_levels * entry.array_layers) as usize);
    for layer in 0..entry.array_layers {
        let slice_base = base_off.checked_add(u64::from(layer) * entry.layout.slice_bytes)?;
        for mip in 0..entry.mip_levels {
            let m = entry.layout.mips.get(mip as usize)?;
            let buf_off = slice_base.checked_add(m.slice_offset)?;
            if !buf_off.is_multiple_of(elem_align) {
                return None;
            }
            let tex_w = (entry.layout.desc.width >> mip).max(1);
            let tex_h = if entry.layout.desc.dimension == SurfaceDimension::Tex1d {
                1
            } else {
                (entry.layout.desc.height >> mip).max(1)
            };
            let row_texels = m.pitch.checked_mul(entry.layout.desc.block_dim)?;
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(buf_off)
                    .buffer_row_length(row_texels)
                    .buffer_image_height(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(entry.aspects)
                            .mip_level(mip)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D::default())
                    .image_extent(vk::Extent3D {
                        width: tex_w,
                        height: tex_h,
                        depth: 1,
                    }),
            );
        }
    }
    Some(PreparedCpuTextureUpload {
        resource_id: entry.resource_id,
        image: entry.image,
        aspects: entry.aspects,
        mip_levels: entry.mip_levels,
        array_layers: entry.array_layers,
        supports_sampled: entry.supports_sampled,
        src_buffer,
        regions,
    })
}

fn read_guest_surface_bytes(
    aspace: &AddressSpace,
    guest_va: u64,
    total_bytes: usize,
) -> Option<Vec<u8>> {
    let mut out = vec![0u8; total_bytes];
    let mut any_resident = false;
    let mut cursor = 0usize;
    while cursor < total_bytes {
        let va = guest_va.saturating_add(cursor as u64);
        let page_va = va & PAGE_MASK;
        let page_off = (va - page_va) as usize;
        let chunk = (PAGE_SIZE as usize - page_off).min(total_bytes - cursor);
        if aspace.read_mapped_page_slice(va, &mut out[cursor..cursor + chunk]) {
            any_resident = true;
        }
        cursor += chunk;
    }
    any_resident.then_some(out)
}

fn try_build_staged_detile_upload(
    entry: &CpuTextureEntry,
    device: &Arc<VulkanDevice>,
    suballoc: &Arc<VulkanSubAllocator>,
    aspace: &AddressSpace,
) -> Option<(PreparedCpuTextureUpload, OwnedBdaBuffer)> {
    if entry.layout.total_bytes > MAX_CPU_DETILE_BYTES {
        return None;
    }
    let total_src = usize::try_from(entry.layout.total_bytes).ok()?;
    let tiled_bytes = read_guest_surface_bytes(aspace, entry.guest_va, total_src)?;

    let is_3d = entry.layout.desc.dimension == SurfaceDimension::Tex3d;
    let layer_count = if is_3d { 1 } else { entry.array_layers.max(1) };

    // Calculate total 16-byte-aligned staging size across all mips and layers.
    let mut staging_bytes = 0u64;
    for _layer in 0..layer_count {
        for mip in 0..entry.mip_levels {
            let m = entry.layout.mips.get(mip as usize)?;
            let sz = m.linear_total_bytes(entry.layout.desc.element_bytes) as u64;
            staging_bytes = staging_bytes.checked_next_multiple_of(16)?.checked_add(sz)?;
        }
    }
    if staging_bytes == 0 {
        return None;
    }

    let mut staging = OwnedBdaBuffer::new_suballocated(
        Arc::clone(device),
        suballoc,
        staging_bytes.max(16),
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        true,
    )
    .ok()?;

    let mut regions = Vec::with_capacity((entry.mip_levels * layer_count) as usize);
    let mut linear_scratch = Vec::new();
    let mut dst_off = 0u64;
    for layer in 0..layer_count {
        for mip in 0..entry.mip_levels {
            let m = entry.layout.mips.get(mip as usize)?;
            let sz = m.linear_total_bytes(entry.layout.desc.element_bytes);
            dst_off = dst_off.checked_next_multiple_of(16)?;
            linear_scratch.resize(sz, 0);
            entry
                .layout
                .detile_subresource(&tiled_bytes, mip, layer, &mut linear_scratch)
                .ok()?;
            staging.write_bytes(dst_off, &linear_scratch).ok()?;

            let tex_w = (entry.layout.desc.width >> mip).max(1);
            let tex_h = if entry.layout.desc.dimension == SurfaceDimension::Tex1d {
                1
            } else {
                (entry.layout.desc.height >> mip).max(1)
            };
            let tex_d = if is_3d {
                (entry.layout.desc.depth_or_layers >> mip).max(1)
            } else {
                1
            };
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(dst_off)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(entry.aspects)
                            .mip_level(mip)
                            .base_array_layer(layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D::default())
                    .image_extent(vk::Extent3D {
                        width: tex_w,
                        height: tex_h,
                        depth: tex_d,
                    }),
            );
            dst_off = dst_off.checked_add(sz as u64)?;
        }
    }

    let upload = PreparedCpuTextureUpload {
        resource_id: entry.resource_id,
        image: entry.image,
        aspects: entry.aspects,
        mip_levels: entry.mip_levels,
        array_layers: entry.array_layers,
        supports_sampled: entry.supports_sampled,
        src_buffer: staging.raw(),
        regions,
    };
    Some((upload, staging))
}

/// Records all prepared CPU texture uploads into `cmd` BEFORE command-list replay, updating
/// `layout_overlay` so subsequent draws/copies observe the exact post-upload `VkImageLayout`.
///
/// # Safety
/// `cmd` must be recording on `role`'s queue family outside any dynamic rendering instance.
pub(crate) unsafe fn record_cpu_texture_uploads(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    role: QueueRole,
    resources: &ReplayResourceTable,
    layout_overlay: &mut ImageLayoutOverlay,
    batch: &PreparedCpuTextureBatch,
    has_sparse_pre_uploads: bool,
) {
    if batch.is_empty() {
        return;
    }
    let raw = device.raw();

    if has_sparse_pre_uploads && batch.has_sparse_arena_copy {
        let mem_barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem_barriers);
        // SAFETY: `cmd` is recording outside dynamic rendering.
        unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
    }

    let pre_src_stage_active = if role == QueueRole::AsyncCopy {
        vk::PipelineStageFlags2::ALL_TRANSFER
    } else {
        vk::PipelineStageFlags2::ALL_COMMANDS
    };

    let mut layouts = LayoutAccess::Overlay {
        base: resources,
        overlay: layout_overlay,
    };
    let mut pre_barriers = Vec::new();
    let mut post_barriers = Vec::new();
    let mut active_uploads: Vec<(usize, vk::ImageLayout)> = Vec::new();

    for (idx, upload) in batch.uploads.iter().enumerate() {
        // Verify resource was not destroyed concurrently between prepare and record.
        let Some(binding) = resources.image(upload.resource_id) else {
            continue;
        };
        if binding.image != upload.image || upload.regions.is_empty() {
            continue;
        }
        let (post_layout, post_stage, post_access) = if role == QueueRole::AsyncCopy {
            (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            )
        } else if !upload.supports_sampled
            || binding.simultaneous_access
            || binding.sampled_in_general
        {
            (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            )
        } else {
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ,
            )
        };
        active_uploads.push((idx, post_layout));
        let first_layout = layouts.get(upload.resource_id, 0, 0, upload.aspects);
        let mut uniform = true;
        'check: for layer in 0..upload.array_layers {
            for mip in 0..upload.mip_levels {
                if layouts.get(upload.resource_id, mip, layer, upload.aspects) != first_layout {
                    uniform = false;
                    break 'check;
                }
            }
        }
        if uniform {
            let (src_stage, src_access) = if first_layout == vk::ImageLayout::UNDEFINED {
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
            } else {
                (
                    pre_src_stage_active,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                )
            };
            pre_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(first_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(upload.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: upload.aspects,
                        base_mip_level: 0,
                        level_count: upload.mip_levels,
                        base_array_layer: 0,
                        layer_count: upload.array_layers,
                    }),
            );
        } else {
            for layer in 0..upload.array_layers {
                for mip in 0..upload.mip_levels {
                    let old = layouts.get(upload.resource_id, mip, layer, upload.aspects);
                    let (src_stage, src_access) = if old == vk::ImageLayout::UNDEFINED {
                        (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE)
                    } else {
                        (
                            pre_src_stage_active,
                            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        )
                    };
                    pre_barriers.push(
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .old_layout(old)
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(upload.image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: upload.aspects,
                                base_mip_level: mip,
                                level_count: 1,
                                base_array_layer: layer,
                                layer_count: 1,
                            }),
                    );
                }
            }
        }
        post_barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(post_stage)
                .dst_access_mask(post_access)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(post_layout)
                .image(upload.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: upload.aspects,
                    base_mip_level: 0,
                    level_count: upload.mip_levels,
                    base_array_layer: 0,
                    layer_count: upload.array_layers,
                }),
        );
    }

    if active_uploads.is_empty() {
        return;
    }

    let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
    // SAFETY: `cmd` is recording outside dynamic rendering; all images validated live in `resources`.
    unsafe { raw.cmd_pipeline_barrier2(cmd, &pre_dep) };

    for &(idx, post_layout) in &active_uploads {
        let upload = &batch.uploads[idx];
        // SAFETY: `upload.src_buffer` and `upload.image` are live and in `TRANSFER_DST_OPTIMAL`.
        unsafe {
            raw.cmd_copy_buffer_to_image(
                cmd,
                upload.src_buffer,
                upload.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &upload.regions,
            );
        }
        layouts.set_range(
            upload.resource_id,
            0,
            upload.mip_levels,
            0,
            upload.array_layers,
            upload.aspects,
            post_layout,
        );
    }

    let post_dep = vk::DependencyInfo::default().image_memory_barriers(&post_barriers);
    // SAFETY: `cmd` is recording outside dynamic rendering.
    unsafe { raw.cmd_pipeline_barrier2(cmd, &post_dep) };
}

#[cfg(test)]
#[path = "cpu_tex_sync_tests.rs"]
mod tests;

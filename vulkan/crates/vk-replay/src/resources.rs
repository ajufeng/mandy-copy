//! Replay resource bindings, per-subresource `ImageLayoutTracker`, and [`ReplayResourceTable`].
//!
//! Decouples `vk-replay` cleanly from COM/Win32 types so both `vk-d3d12x` and headless VVL tests
//! can register Vulkan buffers, images, views, pipelines, and query pools.

use std::sync::Arc;

use ash::vk;
use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::VulkanDevice;
use vk_cmd_ir::{GpuVa, PipelineId, QueryHeapId, ResourceId};

pub use crate::resources_views::{
    AttachmentViewKey, ReplayBufferBinding, ReplayImageBinding, ReplayImageView,
    ReplayPipelineEntry, ReplayQueryPool,
};
use crate::resources_views::{
    AttachmentViewProvider, AttachmentViewRequest, DeviceAttachmentViewCache,
    resolve_attachment_vk_format,
};

/// Subresource key `(resource, mip, layer, aspect_plane)` for [`ImageLayoutTracker`].
///
/// `aspect_plane`: `0` = color / combined depth-stencil / depth plane, `1` = separate stencil plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LayoutKey {
    resource: ResourceId,
    mip: u32,
    layer: u32,
    stencil_plane: bool,
}

/// Tracks the live `VkImageLayout` of every subresource (and separate depth/stencil plane when
/// `separateDepthStencilLayouts` is active) across barriers, clears, copies, and dynamic rendering.
#[derive(Clone, Debug, Default)]
pub struct ImageLayoutTracker {
    layouts: FxHashMap<LayoutKey, vk::ImageLayout>,
    separate_ds: bool,
}

impl ImageLayoutTracker {
    /// Creates an empty tracker.
    pub fn new(separate_ds: bool) -> Self {
        Self {
            layouts: FxHashMap::default(),
            separate_ds,
        }
    }

    #[inline]
    pub fn separate_depth_stencil(&self) -> bool {
        self.separate_ds
    }

    /// Returns the tracked layout for `(resource, mip, layer, aspect)` (defaulting to `UNDEFINED`).
    #[inline]
    pub fn get(
        &self,
        resource: ResourceId,
        mip: u32,
        layer: u32,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageLayout {
        let stencil_plane = self.separate_ds && aspect == vk::ImageAspectFlags::STENCIL;
        self.layouts
            .get(&LayoutKey {
                resource,
                mip,
                layer,
                stencil_plane,
            })
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED)
    }

    /// Updates the tracked layout for `(resource, mip, layer, aspect)`.
    #[inline]
    pub fn set(
        &mut self,
        resource: ResourceId,
        mip: u32,
        layer: u32,
        aspect: vk::ImageAspectFlags,
        layout: vk::ImageLayout,
    ) {
        if self.separate_ds
            && aspect.contains(vk::ImageAspectFlags::DEPTH)
            && aspect.contains(vk::ImageAspectFlags::STENCIL)
        {
            self.layouts.insert(
                LayoutKey {
                    resource,
                    mip,
                    layer,
                    stencil_plane: false,
                },
                layout,
            );
            self.layouts.insert(
                LayoutKey {
                    resource,
                    mip,
                    layer,
                    stencil_plane: true,
                },
                layout,
            );
        } else {
            let stencil_plane = self.separate_ds && aspect == vk::ImageAspectFlags::STENCIL;
            self.layouts.insert(
                LayoutKey {
                    resource,
                    mip,
                    layer,
                    stencil_plane,
                },
                layout,
            );
        }
    }

    /// Updates a full range of `(mip_levels, array_layers)`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_range(
        &mut self,
        resource: ResourceId,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        aspect: vk::ImageAspectFlags,
        layout: vk::ImageLayout,
    ) {
        for layer in base_layer..base_layer.saturating_add(layer_count) {
            for mip in base_mip..base_mip.saturating_add(mip_count) {
                self.set(resource, mip, layer, aspect, layout);
            }
        }
    }

    /// Marks discarded subresources as `UNDEFINED` (`DiscardResource`).
    pub fn mark_discarded(
        &mut self,
        resource: ResourceId,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        aspect: vk::ImageAspectFlags,
    ) {
        self.set_range(
            resource,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            aspect,
            vk::ImageLayout::UNDEFINED,
        );
    }

    /// Returns `true` if depth and stencil planes currently have identical tracked layouts (or
    /// when `separate_depth_stencil_layouts` is disabled).
    #[inline]
    pub fn depth_stencil_planes_match(&self, resource: ResourceId, mip: u32, layer: u32) -> bool {
        if !self.separate_ds {
            return true;
        }
        self.get(resource, mip, layer, vk::ImageAspectFlags::DEPTH)
            == self.get(resource, mip, layer, vk::ImageAspectFlags::STENCIL)
    }

    /// Removes all layout entries belonging to `resource`.
    pub fn remove_resource(&mut self, resource: ResourceId) {
        self.layouts.retain(|k, _| k.resource != resource);
    }
}

/// Per-queue mutable image-layout overlay recorded while holding only a shared
/// `&ReplayResourceTable` read lock, then merged cleanly into [`ReplayResourceTable::layouts`]
/// at the submit boundary.
#[derive(Clone, Debug, Default)]
pub struct ImageLayoutOverlay {
    overrides: FxHashMap<LayoutKey, (vk::Image, vk::ImageLayout)>,
    separate_ds: bool,
}

impl ImageLayoutOverlay {
    /// Creates an empty overlay matching `separate_ds`.
    pub fn new(separate_ds: bool) -> Self {
        Self {
            overrides: FxHashMap::default(),
            separate_ds,
        }
    }

    /// Returns `true` if no layout transitions were recorded in this overlay.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.overrides.is_empty()
    }

    /// Clears recorded layout overrides while retaining allocated map capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.overrides.clear();
    }

    /// Merges all recorded layout transitions into `table.layouts` strictly for images whose
    /// live `VkImage` handle still matches the handle recorded under that `ResourceId` (preventing
    /// a stale overlay from clobbering a destroyed-and-recreated image's `UNDEFINED` layout), then
    /// clears this overlay.
    pub fn apply_to(&mut self, table: &mut ReplayResourceTable) {
        for (key, (recorded_img, layout)) in self.overrides.drain() {
            if table
                .images
                .get(&key.resource)
                .is_some_and(|b| b.image == recorded_img)
            {
                table.layouts.layouts.insert(key, layout);
            }
        }
    }
}

/// Mutable image-layout accessor used during command-buffer replay, supporting either direct
/// mutation of [`ImageLayoutTracker`] or a per-queue [`ImageLayoutOverlay`] layered over a
/// shared `&ReplayResourceTable` read lock.
pub enum LayoutAccess<'a> {
    /// Direct mutable access to a [`ImageLayoutTracker`] (legacy single-threaded replay path).
    Direct(&'a mut ImageLayoutTracker),
    /// Per-queue overlay layered over a shared read-locked [`ReplayResourceTable`].
    Overlay {
        base: &'a ReplayResourceTable,
        overlay: &'a mut ImageLayoutOverlay,
    },
}

impl LayoutAccess<'_> {
    #[inline]
    pub fn separate_depth_stencil(&self) -> bool {
        match self {
            Self::Direct(t) => t.separate_depth_stencil(),
            Self::Overlay { base, .. } => base.layouts.separate_depth_stencil(),
        }
    }

    #[inline]
    pub fn get(
        &self,
        resource: ResourceId,
        mip: u32,
        layer: u32,
        aspect: vk::ImageAspectFlags,
    ) -> vk::ImageLayout {
        match self {
            Self::Direct(t) => t.get(resource, mip, layer, aspect),
            Self::Overlay { base, overlay } => {
                let stencil_plane = base.layouts.separate_depth_stencil()
                    && aspect == vk::ImageAspectFlags::STENCIL;
                let key = LayoutKey {
                    resource,
                    mip,
                    layer,
                    stencil_plane,
                };
                overlay
                    .overrides
                    .get(&key)
                    .map(|&(_, layout)| layout)
                    .unwrap_or_else(|| base.layouts.get(resource, mip, layer, aspect))
            }
        }
    }

    #[inline]
    pub fn set(
        &mut self,
        resource: ResourceId,
        mip: u32,
        layer: u32,
        aspect: vk::ImageAspectFlags,
        layout: vk::ImageLayout,
    ) {
        match self {
            Self::Direct(t) => t.set(resource, mip, layer, aspect, layout),
            Self::Overlay { base, overlay } => {
                let recorded_img = base.image(resource).map_or(vk::Image::null(), |b| b.image);
                let separate_ds = base.layouts.separate_depth_stencil();
                overlay.separate_ds = separate_ds;
                if separate_ds
                    && aspect.contains(vk::ImageAspectFlags::DEPTH)
                    && aspect.contains(vk::ImageAspectFlags::STENCIL)
                {
                    overlay.overrides.insert(
                        LayoutKey {
                            resource,
                            mip,
                            layer,
                            stencil_plane: false,
                        },
                        (recorded_img, layout),
                    );
                    overlay.overrides.insert(
                        LayoutKey {
                            resource,
                            mip,
                            layer,
                            stencil_plane: true,
                        },
                        (recorded_img, layout),
                    );
                } else {
                    let stencil_plane = separate_ds && aspect == vk::ImageAspectFlags::STENCIL;
                    overlay.overrides.insert(
                        LayoutKey {
                            resource,
                            mip,
                            layer,
                            stencil_plane,
                        },
                        (recorded_img, layout),
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_range(
        &mut self,
        resource: ResourceId,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        aspect: vk::ImageAspectFlags,
        layout: vk::ImageLayout,
    ) {
        for layer in base_layer..base_layer.saturating_add(layer_count) {
            for mip in base_mip..base_mip.saturating_add(mip_count) {
                self.set(resource, mip, layer, aspect, layout);
            }
        }
    }

    pub fn mark_discarded(
        &mut self,
        resource: ResourceId,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        aspect: vk::ImageAspectFlags,
    ) {
        self.set_range(
            resource,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
            aspect,
            vk::ImageLayout::UNDEFINED,
        );
    }

    #[inline]
    pub fn depth_stencil_planes_match(&self, resource: ResourceId, mip: u32, layer: u32) -> bool {
        if !self.separate_depth_stencil() {
            return true;
        }
        self.get(resource, mip, layer, vk::ImageAspectFlags::DEPTH)
            == self.get(resource, mip, layer, vk::ImageAspectFlags::STENCIL)
    }
}

/// Unified table mapping D3D12-X IDs and guest GPU VAs to live Vulkan objects during replay.
#[derive(Default)]
pub struct ReplayResourceTable {
    buffers: FxHashMap<ResourceId, ReplayBufferBinding>,
    /// Buffer bindings indexed by `ResourceId` for guest-VA and live-BDA lookup.
    va_buffers: Vec<(ResourceId, ReplayBufferBinding)>,
    /// Optional single sparse BDA arena (`heap_base` added to guest VA).
    sparse_arena: Option<ReplayBufferBinding>,
    /// Multi-chunk sparse BDA arena buffers (for `ChunkedCaptureReplayArena` / `ChunkTableArena`),
    /// sorted by `guest_va` when disjoint so VA lookups run in `O(log N)`.
    sparse_arena_chunks: Vec<ReplayBufferBinding>,
    /// Same multi-chunk arena entries sorted by `device_address` for `O(log N)` live-BDA lookup.
    sparse_arena_chunks_by_bda: Vec<ReplayBufferBinding>,
    /// True when `sparse_arena_chunks` has non-overlapping sorted `guest_va` ranges.
    sparse_chunks_guest_sorted: bool,
    /// True when `sparse_arena_chunks_by_bda` has non-overlapping sorted `device_address` ranges.
    sparse_chunks_bda_sorted: bool,
    /// Shared set of 64 KiB page-aligned guest VAs currently bound via `vkQueueBindSparse`.
    /// When `Some`, transfer/query commands skip unbound sparse pages so drivers whose CP DMA
    /// engine does not honor PRT discard on `vkCmdUpdateBuffer` cannot hang.
    bound_sparse_pages: Option<Arc<RwLock<FxHashSet<u64>>>>,
    images: FxHashMap<ResourceId, ReplayImageBinding>,
    views: FxHashMap<AttachmentViewKey, ReplayImageView>,
    default_views: FxHashMap<ResourceId, ReplayImageView>,
    view_provider: Option<Arc<dyn AttachmentViewProvider>>,
    pipelines: FxHashMap<PipelineId, ReplayPipelineEntry>,
    query_pools: FxHashMap<QueryHeapId, ReplayQueryPool>,
    /// Set 0 bindless descriptor set bound on graphics & compute pipelines.
    pub set0_descriptor_set: Option<vk::DescriptorSet>,
    /// `heap_base` GPU BDA pushed at push-constant offset 128 (or Tail UBO offset 0).
    pub heap_base: u64,
    /// `code_base` GPU BDA pushed at push-constant offset 136 (or Tail UBO offset 8).
    pub code_base: u64,
    /// Optional 4 KiB zero-initialized `VERTEX_BUFFER` bound to declared-but-unbound VB slots.
    zero_page_buffer: Option<vk::Buffer>,
    /// Per-subresource layout tracker.
    pub layouts: ImageLayoutTracker,
}

impl ReplayResourceTable {
    /// Creates an empty table with `separate_ds` matching `caps.separate_depth_stencil_layouts`.
    pub fn new(separate_ds: bool) -> Self {
        Self {
            layouts: ImageLayoutTracker::new(separate_ds),
            ..Self::default()
        }
    }

    /// Registers a single unified sparse BDA arena buffer covering guest VAs `[0..size)`.
    pub fn set_sparse_arena(&mut self, binding: ReplayBufferBinding) {
        self.heap_base = binding.device_address;
        self.sparse_arena = Some(binding);
        self.sparse_arena_chunks.clear();
        self.sparse_arena_chunks_by_bda.clear();
        self.sparse_chunks_guest_sorted = false;
        self.sparse_chunks_bda_sorted = false;
    }

    /// Registers a zero-initialized `VERTEX_BUFFER` used for PSO-declared unbound VB slots.
    #[inline]
    pub fn set_zero_page_buffer(&mut self, buffer: vk::Buffer) {
        self.zero_page_buffer = (buffer != vk::Buffer::null()).then_some(buffer);
    }

    /// Returns the registered zero-page `VERTEX_BUFFER`, if any.
    #[inline]
    pub fn zero_page_buffer(&self) -> Option<vk::Buffer> {
        self.zero_page_buffer
    }

    /// Registers a multi-chunk sparse BDA arena with contiguous `heap_base`.
    pub fn set_sparse_arena_chunks(&mut self, heap_base: u64, mut chunks: Vec<ReplayBufferBinding>) {
        self.heap_base = heap_base;
        self.sparse_arena = None;
        chunks.sort_unstable_by_key(|c| c.guest_va.0);
        self.sparse_chunks_guest_sorted = is_sorted_disjoint_guest_va(&chunks);
        let mut by_bda: Vec<ReplayBufferBinding> = chunks
            .iter()
            .copied()
            .filter(|c| c.device_address != 0)
            .collect();
        by_bda.sort_unstable_by_key(|c| c.device_address);
        self.sparse_chunks_bda_sorted = is_sorted_disjoint_bda(&by_bda);
        self.sparse_arena_chunks = chunks;
        self.sparse_arena_chunks_by_bda = by_bda;
    }

    /// Installs the live bound-page set updated by `LiveSparseBridge` after `vkQueueBindSparse`.
    pub fn set_bound_sparse_pages(&mut self, pages: Arc<RwLock<FxHashSet<u64>>>) {
        self.bound_sparse_pages = Some(pages);
    }

    #[inline]
    fn find_sparse_arena_binding(&self, va: GpuVa) -> Option<(vk::Buffer, u64, u64, u64)> {
        if let Some(arena) = self.sparse_arena
            && va.0 < arena.size
        {
            return Some((
                arena.buffer,
                arena.offset + va.0,
                arena.device_address + va.0,
                arena.size - va.0,
            ));
        }
        if self.sparse_arena_chunks.is_empty() {
            return None;
        }
        if self.sparse_chunks_guest_sorted {
            let idx = self
                .sparse_arena_chunks
                .partition_point(|c| c.guest_va.0 <= va.0);
            if idx > 0
                && let Some(hit) = match_guest_va(&self.sparse_arena_chunks[idx - 1], va, true)
            {
                return Some(hit);
            }
        } else {
            for c in &self.sparse_arena_chunks {
                if let Some(hit) = match_guest_va(c, va, true) {
                    return Some(hit);
                }
            }
        }
        if self.sparse_chunks_bda_sorted {
            let idx = self
                .sparse_arena_chunks_by_bda
                .partition_point(|c| c.device_address <= va.0);
            if idx > 0
                && let Some(hit) = match_bda(&self.sparse_arena_chunks_by_bda[idx - 1], va)
            {
                return Some(hit);
            }
        } else {
            for c in &self.sparse_arena_chunks_by_bda {
                if let Some(hit) = match_bda(c, va) {
                    return Some(hit);
                }
            }
        }
        None
    }

    /// Returns `true` if `va` falls within the configured sparse arena aperture.
    pub fn sparse_arena_contains(&self, va: GpuVa) -> bool {
        !va.is_null() && self.find_sparse_arena_binding(va).is_some()
    }

    /// Returns `true` if `va`'s 64 KiB page is bound in the live sparse arena (or untracked).
    #[inline]
    pub fn is_sparse_va_bound(&self, va: GpuVa) -> bool {
        self.is_sparse_range_bound(va, 1)
    }

    /// Returns `true` if every 64 KiB page touched by `[va, va + byte_len)` is bound in the live
    /// sparse arena (or if no live bound-page tracker is installed).
    pub fn is_sparse_range_bound(&self, va: GpuVa, byte_len: u64) -> bool {
        let Some(pages) = &self.bound_sparse_pages else { return true };
        if byte_len == 0 { return true; }
        let Some(last) = va.0.checked_add(byte_len - 1) else { return false };
        let mask = !(vk_memory::PAGE_SIZE - 1);
        let guard = pages.read();
        let (mut p, end_p) = (va.0 & mask, last & mask);
        loop {
            if !guard.contains(&p) { return false; }
            if p == end_p { return true; }
            p = p.saturating_add(vk_memory::PAGE_SIZE);
        }
    }

    /// Registers a buffer resource and indexes its guest VA range (keyed by `ResourceId` so
    /// multiple `GpuVa(0)` buffers never evict each other and re-insertion replaces stale VAs).
    pub fn insert_buffer(&mut self, id: ResourceId, binding: ReplayBufferBinding) {
        self.buffers.insert(id, binding);
        self.va_buffers.retain(|(existing_id, _)| *existing_id != id);
        self.va_buffers.push((id, binding));
    }

    /// Registers an image resource and initializes its subresources to `initial_layout`.
    pub fn insert_image(
        &mut self,
        id: ResourceId,
        binding: ReplayImageBinding,
        initial_layout: vk::ImageLayout,
    ) {
        self.layouts.set_range(
            id,
            0,
            binding.mip_levels.max(1),
            0,
            binding.array_layers.max(1),
            binding.aspects,
            initial_layout,
        );
        self.images.insert(id, binding);
    }

    /// Installs a custom on-demand attachment `VkImageView` provider (e.g. backed by `OwnedGpuImage`).
    pub fn set_attachment_view_provider(&mut self, provider: Arc<dyn AttachmentViewProvider>) {
        self.view_provider = Some(provider);
    }

    /// Enables standalone device-backed on-demand attachment `VkImageView` creation & caching.
    pub fn enable_on_demand_views(&mut self, device: Arc<VulkanDevice>) {
        self.view_provider = Some(Arc::new(DeviceAttachmentViewCache::new(device)));
    }

    /// Registers an RTV/DSV attachment view for `(resource, mip_slice, first_array_slice, array_size, format)`.
    pub fn insert_view(&mut self, view: ReplayImageView) {
        let key = AttachmentViewKey {
            resource: view.resource,
            mip_slice: view.mip_level,
            first_array_slice: view.base_array_layer,
            array_size: view.layer_count,
            format: view.format,
        };
        if view.mip_level == 0 && view.base_array_layer == 0 {
            self.default_views.insert(view.resource, view);
        }
        self.views.insert(key, view);
    }

    /// Removes all buffer, image, view, and layout entries for `id` so destroyed Vulkan handles
    /// are never re-referenced by subsequent command-buffer recordings.
    pub fn remove_resource(&mut self, id: ResourceId) {
        self.buffers.remove(&id);
        self.va_buffers.retain(|(existing_id, _)| *existing_id != id);
        self.images.remove(&id);
        self.default_views.remove(&id);
        self.views.retain(|k, _| k.resource != id);
        self.layouts.remove_resource(id);
    }

    /// Registers a graphics or compute pipeline entry.
    pub fn insert_pipeline(&mut self, id: PipelineId, entry: ReplayPipelineEntry) {
        self.pipelines.insert(id, entry);
    }

    /// Registers a Vulkan query pool for a D3D12-X [`QueryHeapId`].
    pub fn insert_query_pool(&mut self, id: QueryHeapId, pool: ReplayQueryPool) {
        self.query_pools.insert(id, pool);
    }

    #[inline]
    pub fn buffer(&self, id: ResourceId) -> Option<ReplayBufferBinding> {
        self.buffers.get(&id).copied()
    }

    #[inline]
    pub fn image(&self, id: ResourceId) -> Option<ReplayImageBinding> {
        self.images.get(&id).copied()
    }

    /// Resolves an attachment view by `(resource, mip, first_layer, layer_count)` using the
    /// resource's native format (convenience wrapper over [`Self::resolve_attachment_view`]).
    pub fn view(
        &self,
        resource: ResourceId,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
    ) -> Option<ReplayImageView> {
        self.resolve_attachment_view(resource, 0, mip_slice, first_array_slice, array_size)
    }

    /// Resolves (or lazily creates via `view_provider`) an attachment view matching
    /// `(resource, dxgi_format, mip_slice, first_array_slice, array_size)`.
    pub fn resolve_attachment_view(
        &self,
        resource: ResourceId,
        dxgi_format: u32,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
    ) -> Option<ReplayImageView> {
        let img = self.images.get(&resource);
        let fmt = img
            .map(|b| resolve_attachment_vk_format(dxgi_format, b))
            .unwrap_or(vk::Format::UNDEFINED);
        let key = AttachmentViewKey {
            resource,
            mip_slice,
            first_array_slice,
            array_size,
            format: fmt,
        };
        if let Some(&v) = self.views.get(&key) {
            return Some(v);
        }
        if array_size == 0
            && let Some(&v) = self.views.get(&AttachmentViewKey {
                array_size: 1,
                ..key
            })
        {
            return Some(v);
        }
        if let (Some(provider), Some(binding)) = (&self.view_provider, img)
            && let Some(v) = provider.resolve_attachment_view(
                AttachmentViewRequest {
                    resource,
                    dxgi_format,
                    mip_slice,
                    first_array_slice,
                    array_size,
                },
                binding,
            )
        {
            return Some(v);
        }
        if mip_slice == 0 && first_array_slice == 0 {
            if let Some(&v) = self.default_views.get(&resource)
                && (fmt == vk::Format::UNDEFINED || v.format == fmt)
                && (array_size == 0 || v.layer_count == array_size)
            {
                return Some(v);
            }
            if self.view_provider.is_none() {
                return self.default_views.get(&resource).copied();
            }
        }
        None
    }

    #[inline]
    pub fn pipeline(&self, id: PipelineId) -> Option<ReplayPipelineEntry> {
        self.pipelines.get(&id).copied()
    }

    #[inline]
    pub fn query_pool(&self, id: QueryHeapId) -> Option<ReplayQueryPool> {
        self.query_pools.get(&id).copied()
    }

    /// Resolves a guest GPU VA to `(vk::Buffer, byte_offset, device_address, remaining_bytes)`.
    pub fn resolve_va(&self, va: GpuVa) -> Option<(vk::Buffer, u64, u64, u64)> {
        self.resolve_va_bounded(va, u64::MAX)
    }

    /// Resolves a guest GPU VA to `(vk::Buffer, byte_offset, device_address, remaining_bytes)`,
    /// bounding sparse bound-page scanning to at most `max_bytes` so per-draw VB/IB/copy/write
    /// lookups never linearly walk gigabytes of 64 KiB sparse pages.
    ///
    /// When `bound_sparse_pages` is installed, returns `None` if `va`'s starting 64 KiB page is
    /// unbound, and otherwise guarantees the returned `remaining_bytes` is accurate up to at
    /// least `max_bytes` (never over-reporting unbound pages).
    pub fn resolve_va_bounded(
        &self,
        va: GpuVa,
        max_bytes: u64,
    ) -> Option<(vk::Buffer, u64, u64, u64)> {
        if va.is_null() {
            return None;
        }
        for (_, b) in &self.va_buffers {
            if let Some(hit) = match_buffer_binding(b, va, false) {
                return Some(hit);
            }
        }
        let (buf, off, bda, mut avail) = self.find_sparse_arena_binding(va)?;
        if let Some(pages) = &self.bound_sparse_pages {
            let page_sz = vk_memory::PAGE_SIZE;
            let first_page = va.0 & !(page_sz - 1);
            let guard = pages.read();
            if !guard.contains(&first_page) {
                return None;
            }
            let target = avail.min(max_bytes);
            let mut next_p = first_page.saturating_add(page_sz);
            let mut bound_avail = next_p.saturating_sub(va.0);
            while bound_avail < target && guard.contains(&next_p) {
                next_p = next_p.saturating_add(page_sz);
                bound_avail = bound_avail.saturating_add(page_sz);
            }
            avail = avail.min(bound_avail);
        }
        Some((buf, off, bda, avail))
    }

    /// Resolves a guest GPU VA directly to its 64-bit Vulkan `VkDeviceAddress`.
    pub fn resolve_bda(&self, va: GpuVa) -> Option<u64> {
        if va.is_null() {
            return None;
        }
        if let Some((_, _, bda, _)) = self.resolve_va_bounded(va, 1) {
            return Some(bda);
        }
        (self.heap_base != 0 && self.is_sparse_va_bound(va))
            .then(|| self.heap_base.checked_add(va.0))
            .flatten()
    }
}

#[inline]
fn is_sorted_disjoint_guest_va(chunks: &[ReplayBufferBinding]) -> bool {
    let mut prev_end = 0u64;
    for (i, c) in chunks.iter().enumerate() {
        let Some(end) = c.guest_va.0.checked_add(c.size) else {
            return false;
        };
        if i > 0 && c.guest_va.0 < prev_end {
            return false;
        }
        prev_end = end;
    }
    true
}

#[inline]
fn is_sorted_disjoint_bda(chunks: &[ReplayBufferBinding]) -> bool {
    let mut prev_end = 0u64;
    for (i, c) in chunks.iter().enumerate() {
        let Some(end) = c.device_address.checked_add(c.size) else {
            return false;
        };
        if i > 0 && c.device_address < prev_end {
            return false;
        }
        prev_end = end;
    }
    true
}

#[inline]
fn match_guest_va(
    b: &ReplayBufferBinding,
    va: GpuVa,
    allow_zero_guest_va: bool,
) -> Option<(vk::Buffer, u64, u64, u64)> {
    let start = b.guest_va.0;
    if (allow_zero_guest_va || !b.guest_va.is_null())
        && let Some(end) = start.checked_add(b.size)
        && va.0 >= start
        && va.0 < end
    {
        let rel = va.0 - start;
        return Some((
            b.buffer,
            b.offset + rel,
            b.device_address + rel,
            b.size - rel,
        ));
    }
    None
}

#[inline]
fn match_bda(b: &ReplayBufferBinding, va: GpuVa) -> Option<(vk::Buffer, u64, u64, u64)> {
    if b.device_address != 0
        && let Some(end) = b.device_address.checked_add(b.size)
        && va.0 >= b.device_address
        && va.0 < end
    {
        let rel = va.0 - b.device_address;
        return Some((
            b.buffer,
            b.offset + rel,
            b.device_address + rel,
            b.size - rel,
        ));
    }
    None
}

#[inline]
fn match_buffer_binding(
    b: &ReplayBufferBinding,
    va: GpuVa,
    allow_zero_guest_va: bool,
) -> Option<(vk::Buffer, u64, u64, u64)> {
    match_guest_va(b, va, allow_zero_guest_va).or_else(|| match_bda(b, va))
}

#[cfg(test)]
#[path = "resources_tests.rs"]
mod tests;

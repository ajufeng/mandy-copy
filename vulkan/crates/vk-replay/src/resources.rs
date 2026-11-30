//! Replay resource bindings, per-subresource `ImageLayoutTracker`, and [`ReplayResourceTable`].
//!
//! Decouples `vk-replay` cleanly from COM/Win32 types so both `vk-d3d12x` and headless VVL tests
//! can register Vulkan buffers, images, views, pipelines, and query pools.

use std::sync::Arc;

use ash::vk;
use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::UnifiedPipelineLayout;
use vk_cmd_ir::{GpuVa, PipelineId, QueryHeapId, QueryKind, ResourceId};
use vk_pipelines::CompiledPipeline;
use vk_textures::GpuTexture;

/// Resolved Vulkan buffer binding for a guest resource or BDA address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayBufferBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
    pub guest_va: GpuVa,
}

/// Resolved Vulkan image binding for a guest texture resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayImageBinding {
    pub image: vk::Image,
    pub format: vk::Format,
    pub dxgi_format: u32,
    pub aspects: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub is_volume: bool,
    pub simultaneous_access: bool,
    pub sampled_in_general: bool,
    pub presentable: bool,
}

impl ReplayImageBinding {
    /// Constructs a [`ReplayImageBinding`] directly from a [`vk_textures::GpuTexture`].
    pub fn from_gpu_texture(tex: &GpuTexture, dxgi_format: u32, is_volume: bool) -> Self {
        Self {
            image: tex.raw(),
            format: tex.format(),
            dxgi_format,
            aspects: tex.aspect_mask(),
            extent: tex.extent(),
            mip_levels: tex.mip_levels(),
            array_layers: tex.array_layers(),
            samples: tex.samples(),
            is_volume,
            simultaneous_access: false,
            sampled_in_general: false,
            presentable: false,
        }
    }

    /// Returns the mip extent `[w, h, d]` for `mip_level`.
    #[inline]
    pub const fn mip_extent(&self, mip_level: u32) -> vk::Extent3D {
        let shift = if mip_level >= 32 { 31 } else { mip_level };
        let w = self.extent.width >> shift;
        let h = self.extent.height >> shift;
        let d = if self.is_volume {
            self.extent.depth >> shift
        } else {
            1
        };
        vk::Extent3D {
            width: if w == 0 { 1 } else { w },
            height: if h == 0 { 1 } else { h },
            depth: if d == 0 { 1 } else { d },
        }
    }

    /// Decomposes a D3D12 subresource index into `(mip_level, array_layer)`.
    #[inline]
    pub const fn decompose_subresource(&self, subresource: u32) -> (u32, u32) {
        let mips = if self.mip_levels == 0 {
            1
        } else {
            self.mip_levels
        };
        (subresource % mips, subresource / mips)
    }
}

/// Resolved Vulkan image view for an RTV or DSV attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayImageView {
    pub resource: ResourceId,
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub extent: vk::Extent2D,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

/// Key uniquely identifying an attachment view for lookup in [`ReplayResourceTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachmentViewKey {
    pub resource: ResourceId,
    pub mip_slice: u32,
    pub first_array_slice: u32,
    pub array_size: u32,
}

/// Resolved pipeline entry supporting `OMSetSampleMaskX` masked twin switching and `RECTLIST` GS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayPipelineEntry {
    /// Base Vulkan pipeline (`VkPipeline`).
    pub base: vk::Pipeline,
    /// Optional masked twin graphics PSO (`OMSetSampleMaskX` when `quad_mask != 0x0F`).
    pub masked_twin: Option<vk::Pipeline>,
    /// Optional synthesized `RECTLIST` Geometry Shader variant for topology 17 / PSO 19.
    pub rect_list_gs: Option<vk::Pipeline>,
    /// Cached `sample_mask_failed` flag: when `true`, always falls back to `base`.
    pub sample_mask_failed: bool,
    /// `true` when this graphics PSO uses `VK_EXT_mesh_shader`.
    pub is_mesh: bool,
    /// `true` when the PSO declared `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`
    /// (`VUID-vkCmdDraw-None-08608`).
    pub dynamic_vertex_stride: bool,
    /// `true` when this graphics PSO's vertex shader uses Xbox inline `V#` table fetching via
    /// `s[0:1]` (`tail.mesh_out_va`) and needs `prepare_inline_vb_table` uploaded before draws.
    pub inline_vb_table: bool,
    /// Pipeline layout used for push constants and Set 0/1 binding.
    pub layout: vk::PipelineLayout,
    /// VUID-safe push constant stage flags matching `layout`.
    pub push_constant_stages: vk::ShaderStageFlags,
    /// Push constant byte size (`160` for `Full160`, `128` for `TailUbo128`).
    pub push_constant_bytes: u32,
}

impl ReplayPipelineEntry {
    /// Builds a [`ReplayPipelineEntry`] from `vk-pipelines` [`CompiledPipeline`] handles and
    /// [`UnifiedPipelineLayout`].
    pub fn from_compiled(
        base: &CompiledPipeline,
        masked_twin: Option<&CompiledPipeline>,
        rect_list_gs: Option<&CompiledPipeline>,
        sample_mask_failed: bool,
        is_mesh: bool,
        layout: &UnifiedPipelineLayout,
    ) -> Self {
        Self {
            base: base.raw(),
            masked_twin: masked_twin.map(CompiledPipeline::raw),
            rect_list_gs: rect_list_gs.map(CompiledPipeline::raw),
            sample_mask_failed,
            is_mesh,
            dynamic_vertex_stride: false,
            inline_vb_table: false,
            layout: layout.pipeline_layout(),
            push_constant_stages: layout.push_constant_stages(),
            push_constant_bytes: layout.push_constant_bytes(),
        }
    }
}

/// Resolved Vulkan query pool bound to a D3D12-X [`QueryHeapId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayQueryPool {
    pub pool: vk::QueryPool,
    pub kind: QueryKind,
    pub count: u32,
}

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
    /// Multi-chunk sparse BDA arena buffers (for `ChunkedCaptureReplayArena` / `ChunkTableArena`).
    sparse_arena_chunks: Vec<ReplayBufferBinding>,
    /// Shared set of 64 KiB page-aligned guest VAs currently bound via `vkQueueBindSparse`.
    /// When `Some`, transfer/query commands skip unbound sparse pages so drivers whose CP DMA
    /// engine does not honor PRT discard on `vkCmdUpdateBuffer` cannot hang.
    bound_sparse_pages: Option<Arc<RwLock<FxHashSet<u64>>>>,
    images: FxHashMap<ResourceId, ReplayImageBinding>,
    views: FxHashMap<AttachmentViewKey, ReplayImageView>,
    /// Default view fallback keyed only by `ResourceId` (for mip 0 / slice 0 convenience).
    default_views: FxHashMap<ResourceId, ReplayImageView>,
    pipelines: FxHashMap<PipelineId, ReplayPipelineEntry>,
    query_pools: FxHashMap<QueryHeapId, ReplayQueryPool>,
    /// Set 0 bindless descriptor set bound on graphics & compute pipelines.
    pub set0_descriptor_set: Option<vk::DescriptorSet>,
    /// `heap_base` GPU BDA pushed at push-constant offset 128 (or Tail UBO offset 0).
    pub heap_base: u64,
    /// `code_base` GPU BDA pushed at push-constant offset 136 (or Tail UBO offset 8).
    pub code_base: u64,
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
    }

    /// Registers a multi-chunk sparse BDA arena with contiguous `heap_base`.
    pub fn set_sparse_arena_chunks(&mut self, heap_base: u64, chunks: Vec<ReplayBufferBinding>) {
        self.heap_base = heap_base;
        self.sparse_arena = None;
        self.sparse_arena_chunks = chunks;
    }

    /// Installs the live bound-page set updated by `LiveSparseBridge` after `vkQueueBindSparse`.
    pub fn set_bound_sparse_pages(&mut self, pages: Arc<RwLock<FxHashSet<u64>>>) {
        self.bound_sparse_pages = Some(pages);
    }

    /// Returns `true` if `va` falls within the configured sparse arena aperture.
    pub fn sparse_arena_contains(&self, va: GpuVa) -> bool {
        !va.is_null()
            && (self.sparse_arena.is_some_and(|a| va.0 < a.size)
                || self.sparse_arena_chunks.iter().any(|c| match_buffer_binding(c, va, true).is_some()))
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

    /// Registers an RTV/DSV attachment view for `(resource, mip_slice, first_array_slice, array_size)`.
    pub fn insert_view(&mut self, view: ReplayImageView) {
        let key = AttachmentViewKey {
            resource: view.resource,
            mip_slice: view.mip_level,
            first_array_slice: view.base_array_layer,
            array_size: view.layer_count,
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

    /// Resolves an attachment view by exact `(resource, mip, first_layer, layer_count)`, falling
    /// back to the resource's default view when `array_size == 0` (D3D12 "all remaining" sentinel).
    pub fn view(
        &self,
        resource: ResourceId,
        mip_slice: u32,
        first_array_slice: u32,
        array_size: u32,
    ) -> Option<ReplayImageView> {
        let key = AttachmentViewKey {
            resource,
            mip_slice,
            first_array_slice,
            array_size,
        };
        if let Some(&v) = self.views.get(&key) {
            return Some(v);
        }
        if array_size == 0
            && let Some(&v) = self.views.get(&AttachmentViewKey {
                resource,
                mip_slice,
                first_array_slice,
                array_size: 1,
            })
        {
            return Some(v);
        }
        if mip_slice == 0 && first_array_slice == 0 {
            return self.default_views.get(&resource).copied();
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
        if va.is_null() { return None; }
        for (_, b) in &self.va_buffers {
            if let Some(hit) = match_buffer_binding(b, va, false) { return Some(hit); }
        }
        if !self.is_sparse_va_bound(va) { return None; }
        let hit = if let Some(arena) = self.sparse_arena && va.0 < arena.size {
            Some((arena.buffer, arena.offset + va.0, arena.device_address + va.0, arena.size - va.0))
        } else {
            self.sparse_arena_chunks.iter().find_map(|c| match_buffer_binding(c, va, true))
        };
        let (buf, off, bda, mut avail) = hit?;
        if let Some(pages) = &self.bound_sparse_pages {
            let guard = pages.read();
            let page_sz = vk_memory::PAGE_SIZE;
            let mut next_p = (va.0 & !(page_sz - 1)).saturating_add(page_sz);
            let mut bound_avail = next_p.saturating_sub(va.0);
            while bound_avail < avail && guard.contains(&next_p) {
                next_p = next_p.saturating_add(page_sz);
                bound_avail = bound_avail.saturating_add(page_sz);
            }
            avail = avail.min(bound_avail);
        }
        Some((buf, off, bda, avail))
    }

    /// Resolves a guest GPU VA directly to its 64-bit Vulkan `VkDeviceAddress`.
    pub fn resolve_bda(&self, va: GpuVa) -> Option<u64> {
        if va.is_null() { return None; }
        if let Some((_, _, bda, _)) = self.resolve_va(va) { return Some(bda); }
        (self.heap_base != 0 && self.is_sparse_va_bound(va))
            .then(|| self.heap_base.checked_add(va.0))
            .flatten()
    }
}

#[inline]
fn match_buffer_binding(
    b: &ReplayBufferBinding,
    va: GpuVa,
    allow_zero_guest_va: bool,
) -> Option<(vk::Buffer, u64, u64, u64)> {
    let start = b.guest_va.0;
    if (allow_zero_guest_va || !b.guest_va.is_null())
        && let Some(end) = start.checked_add(b.size)
        && va.0 >= start && va.0 < end
    {
        let rel = va.0 - start;
        return Some((b.buffer, b.offset + rel, b.device_address + rel, b.size - rel));
    }
    if b.device_address != 0
        && let Some(end) = b.device_address.checked_add(b.size)
        && va.0 >= b.device_address && va.0 < end
    {
        let rel = va.0 - b.device_address;
        return Some((b.buffer, b.offset + rel, b.device_address + rel, b.size - rel));
    }
    None
}

#[cfg(test)]
#[path = "resources_tests.rs"]
mod tests;

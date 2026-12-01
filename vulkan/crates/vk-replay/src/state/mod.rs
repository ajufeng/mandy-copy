//! Zero-allocation Vulkan dynamic-state cache (`ReplayStateCache`) and `OMSetSampleMaskX`
//! twin PSO switching.

mod flush;

use ash::vk;
use vk_backend::PipelineLayoutTier;
use vk_cmd_ir::{
    FULL_QUAD_SAMPLE_MASK, GpuVa, IndexBufferView, MAX_SCISSORS, MAX_VERTEX_BUFFERS,
    MAX_VIEWPORTS, PipelineBindPoint, PipelineId, PrimitiveTopology, RootSignatureId, ScissorRect,
    VertexBufferView, Viewport,
};

use crate::gpu_alloc::TailUboData;
use crate::resources::ReplayPipelineEntry;

/// Maximum user-SGPR root dwords mirrored in push constants (`s0..s31`, 128 bytes).
pub const USER_ROOT_DWORDS: usize = 32;

/// Cached sample positions state (for `VK_EXT_sample_locations` or software tracking).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SamplePositionsState {
    pub num_samples_per_pixel: u32,
    pub num_pixels: u32,
    pub positions_packed: [u32; 16],
}

/// Statistics tracking how many redundant Vulkan state calls were elided by [`ReplayStateCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateCacheStats {
    pub pipeline_binds: u64,
    pub pipeline_elided: u64,
    pub masked_twin_binds: u64,
    pub masked_twin_fallbacks: u64,
    pub viewport_sets: u64,
    pub viewport_elided: u64,
    pub scissor_sets: u64,
    pub scissor_elided: u64,
    pub sample_positions_elided: u64,
    pub push_constant_updates: u64,
    pub tail_ubo_updates: u64,
}

/// Cache key for the last emitted push-constant block:
/// `(pipeline_layout, stage_flags, push_bytes, heap_base, code_base)`.
pub(super) type PushConstantKey = (vk::PipelineLayout, vk::ShaderStageFlags, u32, u64, u64);

/// Tracks live Vulkan command-buffer state to eliminate redundant driver calls and implement
/// exact Xbox `OMSetSampleMaskX` twin PSO selection.
pub struct ReplayStateCache {
    pub(super) layout_tier: PipelineLayoutTier,

    // --- Logical guest bindings ---
    pub(super) graphics_pso_id: Option<PipelineId>,
    pub(super) compute_pso_id: Option<PipelineId>,
    pub(super) graphics_root_sig_id: Option<RootSignatureId>,
    pub(super) compute_root_sig_id: Option<RootSignatureId>,
    pub(super) quad_mask: u8,
    pub(super) topology: Option<PrimitiveTopology>,
    pub(super) viewports: [Viewport; MAX_VIEWPORTS],
    pub(super) viewport_count: usize,
    pub(super) scissors: [ScissorRect; MAX_SCISSORS],
    pub(super) scissor_count: usize,
    pub(super) blend_factor: Option<[f32; 4]>,
    pub(super) stencil_ref: Option<u32>,
    pub(super) depth_bounds: Option<(f32, f32)>,
    pub(super) sample_positions: Option<SamplePositionsState>,
    pub(super) index_buffer: Option<IndexBufferView>,
    pub(super) vertex_buffers: [Option<VertexBufferView>; MAX_VERTEX_BUFFERS],

    // --- Graphics & Compute user root dwords (s0..s31) + tail metadata ---
    pub(super) gfx_root: [u32; USER_ROOT_DWORDS],
    pub(super) cmp_root: [u32; USER_ROOT_DWORDS],
    pub(super) mesh_out_va: u64,
    pub(super) runtime_flags: u32,

    // --- Last emitted Vulkan state on the current VkCommandBuffer ---
    pub(super) emitted_gfx_pipeline: Option<vk::Pipeline>,
    pub(super) emitted_cmp_pipeline: Option<vk::Pipeline>,
    pub(super) emitted_gfx_set0: Option<(vk::PipelineLayout, vk::DescriptorSet)>,
    pub(super) emitted_cmp_set0: Option<(vk::PipelineLayout, vk::DescriptorSet)>,
    pub(super) emitted_gfx_tail: Option<(vk::PipelineLayout, TailUboData)>,
    pub(super) emitted_cmp_tail: Option<(vk::PipelineLayout, TailUboData)>,
    pub(super) emitted_gfx_pc_key: Option<PushConstantKey>,
    pub(super) emitted_cmp_pc_key: Option<PushConstantKey>,
    pub(super) emitted_viewports_dirty: bool,
    pub(super) emitted_scissors_dirty: bool,
    pub(super) emitted_viewport_count: usize,
    pub(super) emitted_scissor_count: usize,
    pub(super) emitted_zero_viewport_mask: u32,
    pub(super) emitted_blend_dirty: bool,
    pub(super) emitted_stencil_dirty: bool,
    pub(super) emitted_depth_bounds_dirty: bool,
    pub(super) emitted_sample_positions_dirty: bool,
    pub(super) emitted_topology: Option<vk::PrimitiveTopology>,
    pub(super) emitted_primitive_restart: Option<bool>,
    pub(super) emitted_index_buffer: Option<(vk::Buffer, u64, vk::IndexType)>,
    pub(super) emitted_vb_dirty_mask: u32,
    pub(super) emitted_vb_dynamic_stride: [Option<bool>; MAX_VERTEX_BUFFERS],

    /// Counters for state-cache hit/miss telemetry.
    pub stats: StateCacheStats,
}

impl ReplayStateCache {
    /// Creates a fresh cache for `layout_tier` (`Full160` or `TailUbo128`).
    pub fn new(layout_tier: PipelineLayoutTier) -> Self {
        const ZERO_VP: Viewport = Viewport {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        const ZERO_SC: ScissorRect = ScissorRect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        Self {
            layout_tier,
            graphics_pso_id: None,
            compute_pso_id: None,
            graphics_root_sig_id: None,
            compute_root_sig_id: None,
            quad_mask: FULL_QUAD_SAMPLE_MASK,
            topology: None,
            viewports: [ZERO_VP; MAX_VIEWPORTS],
            viewport_count: 0,
            scissors: [ZERO_SC; MAX_SCISSORS],
            scissor_count: 0,
            blend_factor: None,
            stencil_ref: None,
            depth_bounds: None,
            sample_positions: None,
            index_buffer: None,
            vertex_buffers: [None; MAX_VERTEX_BUFFERS],
            gfx_root: [0u32; USER_ROOT_DWORDS],
            cmp_root: [0u32; USER_ROOT_DWORDS],
            mesh_out_va: 0,
            runtime_flags: 0,
            emitted_gfx_pipeline: None,
            emitted_cmp_pipeline: None,
            emitted_gfx_set0: None,
            emitted_cmp_set0: None,
            emitted_gfx_tail: None,
            emitted_cmp_tail: None,
            emitted_gfx_pc_key: None,
            emitted_cmp_pc_key: None,
            emitted_viewports_dirty: false,
            emitted_scissors_dirty: false,
            emitted_viewport_count: 0,
            emitted_scissor_count: 0,
            emitted_zero_viewport_mask: 0,
            emitted_blend_dirty: true,
            emitted_stencil_dirty: true,
            emitted_depth_bounds_dirty: true,
            emitted_sample_positions_dirty: false,
            emitted_topology: None,
            emitted_primitive_restart: None,
            emitted_index_buffer: None,
            emitted_vb_dirty_mask: 0,
            emitted_vb_dynamic_stride: [None; MAX_VERTEX_BUFFERS],
            stats: StateCacheStats::default(),
        }
    }

    /// Resets all logical and emitted state for a fresh command buffer / segment.
    pub fn reset(&mut self) {
        self.graphics_pso_id = None;
        self.compute_pso_id = None;
        self.graphics_root_sig_id = None;
        self.compute_root_sig_id = None;
        self.quad_mask = FULL_QUAD_SAMPLE_MASK;
        self.topology = None;
        self.viewport_count = 0;
        self.scissor_count = 0;
        self.blend_factor = None;
        self.stencil_ref = None;
        self.depth_bounds = None;
        self.sample_positions = None;
        self.index_buffer = None;
        self.vertex_buffers = [None; MAX_VERTEX_BUFFERS];
        self.gfx_root.fill(0);
        self.cmp_root.fill(0);
        self.mesh_out_va = 0;
        self.runtime_flags = 0;
        self.stats = StateCacheStats::default();
        self.invalidate_all_emitted();
    }

    /// Marks all emitted Vulkan bindings dirty (used when starting a new `VkCommandBuffer`).
    pub fn invalidate_all_emitted(&mut self) {
        self.emitted_gfx_pipeline = None;
        self.emitted_cmp_pipeline = None;
        self.emitted_gfx_set0 = None;
        self.emitted_cmp_set0 = None;
        self.emitted_gfx_tail = None;
        self.emitted_cmp_tail = None;
        self.emitted_gfx_pc_key = None;
        self.emitted_cmp_pc_key = None;
        self.emitted_viewports_dirty = true;
        self.emitted_viewport_count = 0;
        self.emitted_scissor_count = 0;
        self.emitted_zero_viewport_mask = 0;
        self.emitted_scissors_dirty = true;
        self.emitted_blend_dirty = true;
        self.emitted_stencil_dirty = true;
        self.emitted_depth_bounds_dirty = true;
        self.emitted_sample_positions_dirty = self.sample_positions.is_some();
        self.emitted_topology = None;
        self.emitted_primitive_restart = None;
        self.emitted_index_buffer = None;
        self.emitted_vb_dirty_mask = 0;
        self.emitted_vb_dynamic_stride = [None; MAX_VERTEX_BUFFERS];
        for (i, vb) in self.vertex_buffers.iter().enumerate() {
            if vb.is_some() {
                self.emitted_vb_dirty_mask |= 1u32 << i;
            }
        }
    }

    /// Invalidates cached compute pipeline, descriptor-set, and push-constant bindings after an
    /// internal helper compute pass (`indirect_clamp`, `quad_index_expand`, `predicate_reduce`,
    /// `xdxr_build`, `statistics_sum`, `write_value`).
    #[inline]
    pub fn invalidate_compute_emitted(&mut self) {
        self.emitted_cmp_pipeline = None;
        self.emitted_cmp_set0 = None;
        self.emitted_cmp_tail = None;
        self.emitted_cmp_pc_key = None;
        // Push constants on compatible layouts can be clobbered by internal compute passes.
        self.emitted_gfx_pc_key = None;
    }

    /// Invalidates cached index buffer binding after a `QUADLIST` scratch index buffer override.
    #[inline]
    pub fn invalidate_index_buffer_emitted(&mut self) {
        self.emitted_index_buffer = None;
    }

    /// Invalidates cached vertex buffer slot 0 after a `RECTLIST` compute expansion override.
    #[inline]
    pub fn invalidate_vertex_buffer0_emitted(&mut self) {
        self.emitted_vb_dynamic_stride[0] = None;
        if self.vertex_buffers[0].is_some() {
            self.emitted_vb_dirty_mask |= 1;
        }
    }

    #[inline]
    pub fn layout_tier(&self) -> PipelineLayoutTier {
        self.layout_tier
    }

    #[inline]
    pub fn graphics_pso_id(&self) -> Option<PipelineId> {
        self.graphics_pso_id
    }

    #[inline]
    pub fn compute_pso_id(&self) -> Option<PipelineId> {
        self.compute_pso_id
    }

    #[inline]
    pub fn graphics_root_sig_id(&self) -> Option<RootSignatureId> {
        self.graphics_root_sig_id
    }

    #[inline]
    pub fn compute_root_sig_id(&self) -> Option<RootSignatureId> {
        self.compute_root_sig_id
    }

    #[inline]
    pub fn quad_mask(&self) -> u8 {
        self.quad_mask
    }

    #[inline]
    pub fn topology(&self) -> Option<PrimitiveTopology> {
        self.topology
    }

    #[inline]
    pub fn index_buffer(&self) -> Option<IndexBufferView> {
        self.index_buffer
    }

    #[inline]
    pub fn vertex_buffer(&self, slot: usize) -> Option<VertexBufferView> {
        self.vertex_buffers.get(slot).copied().flatten()
    }

    #[inline]
    pub fn vertex_buffers(&self) -> &[Option<VertexBufferView>] {
        &self.vertex_buffers
    }

    #[inline]
    pub fn sample_positions(&self) -> Option<SamplePositionsState> {
        self.sample_positions
    }

    /// Returns `true` (and clears the dirty flag) if `sample_positions` changed since last queried.
    #[inline]
    pub fn take_sample_positions_dirty(&mut self) -> bool {
        let was_dirty = self.emitted_sample_positions_dirty;
        self.emitted_sample_positions_dirty = false;
        was_dirty
    }

    /// Computes a fallback dynamic-rendering `Rect2D` from the active scissor or viewport
    /// (clamped to non-negative offset and at least `1x1` extent) for attachmentless draws.
    pub fn active_render_area(&self) -> vk::Rect2D {
        if self.scissor_count > 0 {
            let sc = self.scissors[0];
            let x = sc.left.max(0);
            let y = sc.top.max(0);
            let w = sc.right.saturating_sub(x).max(1) as u32;
            let h = sc.bottom.saturating_sub(y).max(1) as u32;
            return vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            };
        }
        if self.viewport_count > 0 {
            let vp = self.viewports[0];
            let x = vp.x.max(0.0) as i32;
            let y = vp.y.max(0.0) as i32;
            let w = (vp.width.abs().ceil() as u32).max(1);
            let h = (vp.height.abs().ceil() as u32).max(1);
            return vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            };
        }
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
        }
    }

    /// Binds a graphics PSO and resets `quad_mask` to `0x0F` per Xbox `OMSetSampleMaskX` contract.
    #[inline]
    pub fn set_graphics_pipeline(&mut self, pso: PipelineId) {
        self.graphics_pso_id = Some(pso);
        if self.quad_mask != FULL_QUAD_SAMPLE_MASK {
            self.quad_mask = FULL_QUAD_SAMPLE_MASK;
            self.emitted_gfx_pc_key = None;
        }
    }

    /// Binds a compute PSO while preserving the active graphics `quad_mask`.
    #[inline]
    pub fn set_compute_pipeline(&mut self, pso: PipelineId) {
        self.compute_pso_id = Some(pso);
    }

    /// Tracks the active graphics root signature (`RootSignatureId(0)` clears it).
    #[inline]
    pub fn set_graphics_root_signature(&mut self, root_sig: RootSignatureId) {
        self.graphics_root_sig_id = (root_sig.0 != 0).then_some(root_sig);
    }

    /// Tracks the active compute root signature (`RootSignatureId(0)` clears it).
    #[inline]
    pub fn set_compute_root_signature(&mut self, root_sig: RootSignatureId) {
        self.compute_root_sig_id = (root_sig.0 != 0).then_some(root_sig);
    }

    /// Updates the 4-bit 2x2 quad pixel mask (`OMSetSampleMaskX`).
    #[inline]
    pub fn set_sample_mask(&mut self, quad_mask: u8) {
        let masked = quad_mask & FULL_QUAD_SAMPLE_MASK;
        if self.quad_mask != masked {
            self.quad_mask = masked;
            self.emitted_gfx_pc_key = None;
        }
    }

    #[inline]
    pub fn set_topology(&mut self, topology: PrimitiveTopology) {
        self.topology = Some(topology);
    }

    pub fn set_viewports(&mut self, vps: &[Viewport]) {
        let count = vps.len().min(MAX_VIEWPORTS);
        if self.viewport_count == count && self.viewports[..count] == vps[..count] {
            self.stats.viewport_elided += 1;
            return;
        }
        self.viewports[..count].copy_from_slice(&vps[..count]);
        self.viewport_count = count;
        self.emitted_viewports_dirty = true;
    }

    pub fn set_scissors(&mut self, scs: &[ScissorRect]) {
        let count = scs.len().min(MAX_SCISSORS);
        if self.scissor_count == count && self.scissors[..count] == scs[..count] {
            self.stats.scissor_elided += 1;
            return;
        }
        self.scissors[..count].copy_from_slice(&scs[..count]);
        self.scissor_count = count;
        self.emitted_scissors_dirty = true;
    }

    #[inline]
    pub fn set_blend_factor(&mut self, rgba: [f32; 4]) {
        if self.blend_factor != Some(rgba) {
            self.blend_factor = Some(rgba);
            self.emitted_blend_dirty = true;
        }
    }

    #[inline]
    pub fn set_stencil_ref(&mut self, reference: u32) {
        if self.stencil_ref != Some(reference) {
            self.stencil_ref = Some(reference);
            self.emitted_stencil_dirty = true;
        }
    }

    #[inline]
    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        if self.depth_bounds != Some((min, max)) {
            self.depth_bounds = Some((min, max));
            self.emitted_depth_bounds_dirty = true;
        }
    }

    #[inline]
    pub fn set_sample_positions(&mut self, state: Option<SamplePositionsState>) {
        if self.sample_positions == state {
            self.stats.sample_positions_elided += 1;
            return;
        }
        self.sample_positions = state;
        self.emitted_sample_positions_dirty = true;
    }

    #[inline]
    pub fn set_index_buffer(&mut self, view: IndexBufferView) {
        self.index_buffer = Some(view);
    }

    pub fn set_vertex_buffers(&mut self, start_slot: u32, views: &[VertexBufferView]) {
        for (i, &view) in views.iter().enumerate() {
            if let Some(slot) = (start_slot as usize).checked_add(i)
                && slot < MAX_VERTEX_BUFFERS
                && self.vertex_buffers[slot] != Some(view)
            {
                self.vertex_buffers[slot] = Some(view);
                self.emitted_vb_dirty_mask |= 1u32 << slot;
            }
        }
    }

    pub fn set_root_data(
        &mut self,
        bind_point: PipelineBindPoint,
        offset_dwords: u32,
        values: &[u32],
    ) {
        let (dst, pc_key) = match bind_point {
            PipelineBindPoint::Graphics => (&mut self.gfx_root, &mut self.emitted_gfx_pc_key),
            PipelineBindPoint::Compute => (&mut self.cmp_root, &mut self.emitted_cmp_pc_key),
        };
        let mut changed = false;
        for (i, &val) in values.iter().enumerate() {
            if let Some(idx) = (offset_dwords as usize).checked_add(i)
                && idx < USER_ROOT_DWORDS
                && dst[idx] != val
            {
                dst[idx] = val;
                changed = true;
            }
        }
        if changed {
            *pc_key = None;
        }
    }

    #[inline]
    pub fn set_mesh_out_va(&mut self, va: u64) {
        if self.mesh_out_va != va {
            self.mesh_out_va = va;
            self.emitted_gfx_pc_key = None;
            self.emitted_cmp_pc_key = None;
        }
    }

    /// Selects the concrete Vulkan graphics `VkPipeline` for `entry`, honoring `OMSetSampleMaskX`
    /// twin selection (`quad_mask != 0x0F`, falling back to `base` when `sample_mask_failed`) and
    /// `RECTLIST` Geometry Shader override.
    pub fn select_graphics_pipeline(
        &mut self,
        entry: &ReplayPipelineEntry,
        use_rect_list_gs: bool,
    ) -> vk::Pipeline {
        if use_rect_list_gs && let Some(gs) = entry.rect_list_gs {
            return gs;
        }
        if self.quad_mask != FULL_QUAD_SAMPLE_MASK {
            if !entry.sample_mask_failed
                && let Some(twin) = entry.masked_twin
            {
                self.stats.masked_twin_binds += 1;
                return twin;
            }
            self.stats.masked_twin_fallbacks += 1;
        }
        entry.base
    }

    /// Direct helper to update a single root override dword from `ExecuteIndirect`.
    #[inline]
    pub fn apply_indirect_root_override(
        &mut self,
        bind_point: PipelineBindPoint,
        root_dword_offset: u32,
        words: &[u32],
    ) {
        self.set_root_data(bind_point, root_dword_offset, words);
    }

    /// Direct helper to bind an explicit vertex buffer override (e.g. `ExecuteIndirect` or
    /// `RECTLIST` compute expansion).
    #[inline]
    pub fn set_vertex_buffer_va(&mut self, slot: u32, va: GpuVa, size_bytes: u32, stride_bytes: u32) {
        let view = VertexBufferView {
            va,
            size_bytes,
            stride_bytes,
        };
        self.set_vertex_buffers(slot, &[view]);
    }
}

/// Returns `true` if `vp` has zero/negative/non-finite dimensions or origin (invalid in Vulkan
/// `VUID-VkViewport-width-01770`; D3D12 discards all primitives for such viewports).
#[inline]
pub(super) fn is_zero_viewport(vp: Viewport) -> bool {
    !vp.x.is_finite()
        || !vp.y.is_finite()
        || !vp.width.is_finite()
        || !vp.height.is_finite()
        || !(vp.y + vp.height).is_finite()
        || vp.width <= 0.0
        || vp.height <= 0.0
}

/// Clamps a depth value to `[0.0, 1.0]` when `VK_EXT_depth_range_unrestricted` is not enabled.
#[inline]
pub(super) fn clamp_depth(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

/// Translates a D3D12 Y-up clip-space [`Viewport`] to a Vulkan 1.1+ negative-height `vk::Viewport`
/// (matching `vkd3d-proton`), clamping depth to `[0.0, 1.0]` and replacing degenerate/zero-sized
/// viewports with a VUID-valid `1x1` placeholder (paired with an empty scissor during flush).
#[inline]
pub fn to_vk_viewport(vp: Viewport) -> vk::Viewport {
    let min_depth = clamp_depth(vp.min_depth, 0.0);
    let max_depth = clamp_depth(vp.max_depth, 1.0);
    if is_zero_viewport(vp) {
        vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
            min_depth,
            max_depth,
        }
    } else {
        vk::Viewport {
            x: vp.x,
            y: vp.y + vp.height,
            width: vp.width,
            height: -vp.height,
            min_depth,
            max_depth,
        }
    }
}

/// Maps a D3D12-X [`PrimitiveTopology`] to the Vulkan `vk::PrimitiveTopology` used for native
/// rasterization (Xbox-only `QuadList` and `RectList` expand to `TRIANGLE_LIST`).
#[inline]
pub const fn map_primitive_topology(topology: PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        PrimitiveTopology::PointList => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LineList | PrimitiveTopology::LineLoop => {
            vk::PrimitiveTopology::LINE_LIST
        }
        PrimitiveTopology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TriangleList
        | PrimitiveTopology::RectList
        | PrimitiveTopology::QuadList
        | PrimitiveTopology::QuadStrip
        | PrimitiveTopology::Undefined => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
        PrimitiveTopology::LineListAdj => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::LineStripAdj => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::TriangleListAdj => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::TriangleStripAdj => vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::PatchList(_) => vk::PrimitiveTopology::PATCH_LIST,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn sample_mask_twin_selection_and_fallback() {
        let mut cache = ReplayStateCache::new(PipelineLayoutTier::Full160);
        let base = vk::Pipeline::from_raw(10);
        let twin = vk::Pipeline::from_raw(20);
        let entry = ReplayPipelineEntry {
            base,
            masked_twin: Some(twin),
            rect_list_gs: None,
            sample_mask_failed: false,
            is_mesh: false,
            dynamic_vertex_stride: false,
            primitive_restart_enable: false,
            inline_vb_table: false,
            layout: vk::PipelineLayout::null(),
            push_constant_stages: vk::ShaderStageFlags::ALL_GRAPHICS,
            push_constant_bytes: 160,
        };

        // Default mask 0x0F selects base PSO.
        assert_eq!(cache.select_graphics_pipeline(&entry, false), base);
        // Non-full mask selects masked twin PSO.
        cache.set_sample_mask(0b0101);
        assert_eq!(cache.select_graphics_pipeline(&entry, false), twin);
        // Binding a compute PSO preserves active graphics sample mask.
        cache.set_compute_pipeline(PipelineId(99));
        assert_eq!(cache.quad_mask(), 0b0101);
        // Binding a graphics PSO resets sample mask back to 0x0F.
        cache.set_graphics_pipeline(PipelineId(1));
        assert_eq!(cache.quad_mask(), FULL_QUAD_SAMPLE_MASK);
        assert_eq!(cache.select_graphics_pipeline(&entry, false), base);

        // `sample_mask_failed` falls back cleanly to base PSO even when mask != 0x0F.
        cache.set_sample_mask(0b0011);
        let failed_entry = ReplayPipelineEntry {
            sample_mask_failed: true,
            ..entry
        };
        assert_eq!(cache.select_graphics_pipeline(&failed_entry, false), base);
        assert_eq!(cache.stats.masked_twin_fallbacks, 1);
    }

    #[test]
    fn redundant_viewport_and_scissor_sets_are_elided() {
        let mut cache = ReplayStateCache::new(PipelineLayoutTier::Full160);
        let vp = [Viewport {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let sc = [ScissorRect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        }];
        cache.set_viewports(&vp);
        cache.set_viewports(&vp);
        cache.set_scissors(&sc);
        cache.set_scissors(&sc);
        assert_eq!(cache.stats.viewport_elided, 1);
        assert_eq!(cache.stats.scissor_elided, 1);

        let sp = SamplePositionsState {
            num_samples_per_pixel: 4,
            num_pixels: 1,
            positions_packed: [0; 16],
        };
        cache.set_sample_positions(Some(sp));
        assert!(cache.take_sample_positions_dirty());
        assert!(!cache.take_sample_positions_dirty());
        cache.set_sample_positions(Some(sp));
        assert_eq!(cache.stats.sample_positions_elided, 1);
        assert!(!cache.take_sample_positions_dirty());
    }

    #[test]
    fn to_vk_viewport_flips_y_clamps_depth_and_handles_zero_size() {
        let flipped = to_vk_viewport(Viewport {
            x: 10.0,
            y: 20.0,
            width: 1280.0,
            height: 720.0,
            min_depth: -0.25,
            max_depth: 1.5,
        });
        assert_eq!(flipped.x, 10.0);
        assert_eq!(flipped.y, 740.0);
        assert_eq!(flipped.width, 1280.0);
        assert_eq!(flipped.height, -720.0);
        assert_eq!(flipped.min_depth, 0.0);
        assert_eq!(flipped.max_depth, 1.0);

        // Reversed-Z (`min_depth > max_depth`) must be preserved within `[0.0, 1.0]`.
        let rev_z = to_vk_viewport(Viewport {
            x: 0.0,
            y: 0.0,
            width: 640.0,
            height: 480.0,
            min_depth: 1.0,
            max_depth: 0.0,
        });
        assert_eq!(rev_z.min_depth, 1.0);
        assert_eq!(rev_z.max_depth, 0.0);

        // Zero-sized / negative viewports become a VUID-valid 1x1 placeholder.
        for bad in [
            Viewport {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            Viewport {
                x: 0.0,
                y: 0.0,
                width: -4.0,
                height: 8.0,
                min_depth: f32::NAN,
                max_depth: f32::INFINITY,
            },
            Viewport {
                x: 0.0,
                y: f32::MAX,
                width: 8.0,
                height: f32::MAX,
                min_depth: 0.0,
                max_depth: 1.0,
            },
        ] {
            let v = to_vk_viewport(bad);
            assert_eq!(v.x, 0.0);
            assert_eq!(v.y, 0.0);
            assert_eq!(v.width, 1.0);
            assert_eq!(v.height, 1.0);
            assert_eq!(v.min_depth, 0.0);
            assert_eq!(v.max_depth, 1.0);
        }
    }
}

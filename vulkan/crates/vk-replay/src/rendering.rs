//! Lazy Dynamic Rendering (`RenderingScope`) coalescing with suspend/resume (`LOAD_OP_LOAD`)
//! and open-query preservation across pre-passes, transfers, compute dispatches, and barriers.
//!
//! Invariants enforced:
//! 1. `vkCmdBeginRendering` is opened lazily only when a draw or in-scope `vkCmdClearAttachments`
//!    actually executes.
//! 2. Suspending before transfers, compute dispatches, helper pre-passes (`indirect_clamp`,
//!    `quad_index_expand`, `predicate_reduce`), barriers, `WriteValue`, or segment end calls
//!    `vkCmdEndRendering` cleanly.
//! 3. Any subsequent resume of the same bound render-target set ALWAYS uses
//!    `vk::AttachmentLoadOp::LOAD` — **NEVER `CLEAR` on resume!**
//! 4. Open queries (e.g., `Occlusion` / `PipelineStatistics`) are tracked across suspend/resume
//!    boundaries so they remain valid with zero VVL errors.

use ash::vk;
use smallvec::SmallVec;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{
    ActiveQuery, DepthStencilView, MAX_RENDER_TARGETS, QueryKind, RenderTargetView,
};

use crate::error::ReplayError;
use crate::resources::{LayoutAccess, ReplayImageView, ReplayResourceTable};
use crate::scratch::EmitScratch;

/// Pending deferred attachment clear folded into the FIRST open of a [`RenderingScope`] (cleared
/// immediately upon opening so a subsequent resume NEVER re-clears!).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeferredAttachmentClear {
    Color([f32; 4]),
    DepthStencil {
        clear_depth: bool,
        clear_stencil: bool,
        depth: f32,
        stencil: u8,
    },
}

/// Telemetry counters for dynamic rendering scope coalescing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderingScopeStats {
    pub begins: u64,
    pub resumes: u64,
    pub suspends: u64,
    pub draws_coalesced: u64,
}

/// Manages the active Vulkan 1.3 dynamic rendering pass (`vkCmdBeginRendering` / `vkCmdEndRendering`).
#[derive(Debug)]
pub struct RenderingScope {
    rtvs: SmallVec<[RenderTargetView; MAX_RENDER_TARGETS]>,
    dsv: Option<DepthStencilView>,
    pending_color_clears: [Option<[f32; 4]>; MAX_RENDER_TARGETS],
    pending_ds_clear: Option<(bool, bool, f32, u8)>,
    active: bool,
    has_opened_current_targets: bool,
    render_area: vk::Rect2D,
    fallback_render_area: vk::Rect2D,
    layer_count: u32,
    /// Open queries paused while the rendering scope is suspended (re-begun on resume).
    suspended_queries: SmallVec<[ActiveQuery; 8]>,
    /// Open queries started INSIDE the active rendering scope.
    active_queries: SmallVec<[ActiveQuery; 8]>,
    /// Open queries started OUTSIDE dynamic rendering (must be ended outside dynamic rendering
    /// per `VUID-vkCmdEndQuery-None-07007`).
    outside_queries: SmallVec<[ActiveQuery; 8]>,
    /// Coalescing statistics.
    pub stats: RenderingScopeStats,
}

impl Default for RenderingScope {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderingScope {
    /// Creates an inactive [`RenderingScope`].
    pub fn new() -> Self {
        Self {
            rtvs: SmallVec::new(),
            dsv: None,
            pending_color_clears: [None; MAX_RENDER_TARGETS],
            pending_ds_clear: None,
            active: false,
            has_opened_current_targets: false,
            render_area: vk::Rect2D::default(),
            fallback_render_area: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 1,
                    height: 1,
                },
            },
            layer_count: 1,
            suspended_queries: SmallVec::new(),
            active_queries: SmallVec::new(),
            outside_queries: SmallVec::new(),
            stats: RenderingScopeStats::default(),
        }
    }

    /// Resets all target bindings, scope state, and per-segment counters for a new command buffer.
    pub fn reset(&mut self) {
        self.rtvs.clear();
        self.dsv = None;
        self.pending_color_clears = [None; MAX_RENDER_TARGETS];
        self.pending_ds_clear = None;
        self.active = false;
        self.has_opened_current_targets = false;
        self.render_area = vk::Rect2D::default();
        self.fallback_render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
        };
        self.layer_count = 1;
        self.suspended_queries.clear();
        self.active_queries.clear();
        self.outside_queries.clear();
        self.stats = RenderingScopeStats::default();
    }

    /// Sets the fallback render area used when opening an attachmentless dynamic rendering scope
    /// (zero bound RTVs and no DSV, e.g. rasterizer-discard or UAV-only draws).
    #[inline]
    pub fn set_fallback_render_area(&mut self, area: vk::Rect2D) {
        self.fallback_render_area = vk::Rect2D {
            offset: vk::Offset2D {
                x: area.offset.x.max(0),
                y: area.offset.y.max(0),
            },
            extent: vk::Extent2D {
                width: area.extent.width.max(1),
                height: area.extent.height.max(1),
            },
        };
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn has_opened_current_targets(&self) -> bool {
        self.has_opened_current_targets
    }

    #[inline]
    pub fn rtvs(&self) -> &[RenderTargetView] {
        &self.rtvs
    }

    #[inline]
    pub fn dsv(&self) -> Option<DepthStencilView> {
        self.dsv
    }

    #[inline]
    pub fn render_area(&self) -> vk::Rect2D {
        self.render_area
    }

    #[inline]
    pub fn layer_count(&self) -> u32 {
        self.layer_count
    }

    #[inline]
    pub fn active_queries(&self) -> &[ActiveQuery] {
        &self.active_queries
    }

    /// Records a newly opened query started inside dynamic rendering.
    pub fn track_query_begin(&mut self, query: ActiveQuery) {
        if !self.active_queries.contains(&query) {
            self.active_queries.push(query);
        }
    }

    /// Records a newly opened query started outside dynamic rendering.
    pub fn track_outside_query_begin(&mut self, query: ActiveQuery) {
        if !self.outside_queries.contains(&query) {
            self.outside_queries.push(query);
        }
    }

    /// Returns `true` if `query` was opened outside dynamic rendering.
    #[inline]
    pub fn is_outside_query(&self, query: ActiveQuery) -> bool {
        self.outside_queries.contains(&query)
    }

    /// Removes a closed query from active tracking.
    pub fn track_query_end(&mut self, query: ActiveQuery) {
        self.active_queries.retain(|q| *q != query);
        self.outside_queries.retain(|q| *q != query);
        self.suspended_queries.retain(|q| *q != query);
    }

    /// Returns `true` if any folded color or depth/stencil clear is still waiting to execute.
    #[inline]
    pub fn has_pending_clears(&self) -> bool {
        self.pending_ds_clear.is_some()
            || self.pending_color_clears.iter().any(Option::is_some)
    }

    /// Flushes any pending deferred whole-target clears via a minimal dynamic rendering
    /// begin/end pass (`LOAD_OP_CLEAR` -> `STORE_OP_STORE`) so folded clears are never silently
    /// dropped on `OMSetRenderTargets` changes, non-rendering commands, or segment end.
    ///
    /// # Safety
    /// `cmd` must be recording outside any render pass (or already inside this scope).
    pub unsafe fn flush_pending_clears(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch: &mut EmitScratch,
    ) -> Result<(), ReplayError> {
        if !self.has_pending_clears() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `cmd` is recording; opening executes folded `LOAD_OP_CLEAR`
        // operations and immediately suspending leaves the targets in attachment layout with
        // `has_opened_current_targets = true` so subsequent draws resume with `LOAD_OP_LOAD`.
        unsafe {
            self.ensure_active(device, cmd, resources, layouts, scratch)?;
            self.suspend(device, cmd, resources);
        }
        Ok(())
    }

    /// Updates bound render targets. Flushes any pending deferred clears and suspends any active
    /// scope cleanly first so no folded clear is ever dropped.
    ///
    /// # Safety
    /// `cmd` must be recording.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn set_render_targets(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch: &mut EmitScratch,
        rtvs: &[RenderTargetView],
        dsv: Option<DepthStencilView>,
    ) -> Result<(), ReplayError> {
        let count = rtvs.len().min(MAX_RENDER_TARGETS);
        if self.rtvs.as_slice() == &rtvs[..count] && self.dsv == dsv {
            return Ok(());
        }
        // SAFETY: Caller guarantees `cmd` is recording.
        unsafe {
            self.flush_pending_clears(device, cmd, resources, layouts, scratch)?;
            self.suspend(device, cmd, resources);
        }
        self.rtvs.clear();
        self.rtvs.extend_from_slice(&rtvs[..count]);
        self.dsv = dsv;
        self.pending_color_clears = [None; MAX_RENDER_TARGETS];
        self.pending_ds_clear = None;
        self.has_opened_current_targets = false;
        Ok(())
    }

    /// Attempts to fold a whole-target color clear into the upcoming first `vkCmdBeginRendering`
    /// of this target set (returns `true` if folded; returns `false` if already opened or target
    /// isn't currently bound, in which case the caller executes an explicit clear).
    pub fn try_fold_color_clear(&mut self, rtv: RenderTargetView, rgba: [f32; 4]) -> bool {
        if self.active || self.has_opened_current_targets {
            return false;
        }
        if let Some(idx) = self.rtvs.iter().position(|r| *r == rtv) {
            self.pending_color_clears[idx] = Some(rgba);
            return true;
        }
        false
    }

    /// Attempts to fold a whole-target depth/stencil clear into the upcoming first open.
    pub fn try_fold_depth_stencil_clear(
        &mut self,
        dsv: DepthStencilView,
        clear_depth: bool,
        clear_stencil: bool,
        depth: f32,
        stencil: u8,
    ) -> bool {
        if self.active
            || self.has_opened_current_targets
            || (clear_depth && dsv.flags.read_only_depth)
            || (clear_stencil && dsv.flags.read_only_stencil)
        {
            return false;
        }
        if self.dsv == Some(dsv) {
            let (prev_d, prev_s, prev_dv, prev_sv) =
                self.pending_ds_clear.unwrap_or((false, false, 1.0, 0));
            self.pending_ds_clear = Some((
                prev_d || clear_depth,
                prev_s || clear_stencil,
                if clear_depth { depth } else { prev_dv },
                if clear_stencil { stencil } else { prev_sv },
            ));
            return true;
        }
        false
    }

    /// Ensures a Vulkan 1.3 dynamic rendering scope is currently open for the bound targets.
    ///
    /// - If already open, increments `draws_coalesced` and returns immediately (zero Vulkan calls).
    /// - If opening for the first time on these targets, applies any folded `LOAD_OP_CLEAR` and
    ///   clears the pending clear slots immediately.
    /// - If resuming after a suspend, **ALWAYS uses `VK_ATTACHMENT_LOAD_OP_LOAD`** (never `CLEAR`!).
    /// - Automatically emits `sync2` attachment layout transitions before `vkCmdBeginRendering`.
    ///
    /// # Safety
    /// `cmd` must be recording outside a render pass (or already inside this scope).
    pub unsafe fn ensure_active(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch: &mut EmitScratch,
    ) -> Result<(), ReplayError> {
        if self.active {
            self.stats.draws_coalesced += 1;
            return Ok(());
        }

        // Attachmentless dynamic rendering (zero RTVs and no DSV): still open a valid render pass
        // instance so `vkCmdDraw*` satisfies `VUID-vkCmdDraw-renderpass` (e.g. rasterizer-discard
        // or UAV-only shaders).
        if self.rtvs.is_empty() && self.dsv.is_none() {
            let area = self.fallback_render_area;
            let rendering_info = vk::RenderingInfo::default()
                .render_area(area)
                .layer_count(1)
                .color_attachments(&[]);
            // SAFETY: `cmd` is recording outside any render pass and `area` has non-zero extent.
            unsafe { device.raw().cmd_begin_rendering(cmd, &rendering_info) };
            let is_resume = self.has_opened_current_targets;
            self.active = true;
            self.has_opened_current_targets = true;
            self.render_area = area;
            self.layer_count = 1;
            if is_resume {
                self.stats.resumes += 1;
            } else {
                self.stats.begins += 1;
            }
            return Ok(());
        }

        // Resolve views & compute render area + layer count.
        let mut rtv_views: SmallVec<[ReplayImageView; MAX_RENDER_TARGETS]> = SmallVec::new();
        let mut min_w = u32::MAX;
        let mut min_h = u32::MAX;
        let mut min_layers = u32::MAX;

        for rtv in &self.rtvs {
            let view = resources
                .resolve_attachment_view(
                    rtv.resource,
                    rtv.dxgi_format,
                    rtv.mip_slice,
                    rtv.first_array_slice,
                    rtv.array_size,
                )
                .ok_or(ReplayError::MissingResource(rtv.resource))?;
            min_w = min_w.min(view.extent.width.max(1));
            min_h = min_h.min(view.extent.height.max(1));
            min_layers = min_layers.min(view.layer_count.max(1));
            rtv_views.push(view);
        }

        let dsv_view = if let Some(dsv) = self.dsv {
            let view = resources
                .resolve_attachment_view(
                    dsv.resource,
                    dsv.dxgi_format,
                    dsv.mip_slice,
                    dsv.first_array_slice,
                    dsv.array_size,
                )
                .ok_or(ReplayError::MissingResource(dsv.resource))?;
            min_w = min_w.min(view.extent.width.max(1));
            min_h = min_h.min(view.extent.height.max(1));
            min_layers = min_layers.min(view.layer_count.max(1));
            Some((dsv, view))
        } else {
            None
        };

        let is_resume = self.has_opened_current_targets;

        // Emit pre-rendering attachment layout transitions (and STORE -> LOAD barriers on resume)
        // cleanly outside `vkCmdBeginRendering`.
        scratch.clear_barriers();
        for (i, view) in rtv_views.iter().enumerate() {
            let img_meta = resources.image(view.resource);
            let is_volume = img_meta.is_some_and(|img| img.is_volume);
            let (bar_base_layer, bar_layer_count) = if is_volume {
                (0, 1)
            } else {
                (view.base_array_layer, view.layer_count.max(1))
            };
            let old_layout =
                layouts.get(view.resource, view.mip_level, bar_base_layer, view.aspects);
            let target_layout = if img_meta.is_some_and(|img| img.simultaneous_access) {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            let discarding = !is_resume && self.pending_color_clears[i].is_some();
            let subrange = vk::ImageSubresourceRange::default()
                .aspect_mask(view.aspects)
                .base_mip_level(view.mip_level)
                .level_count(1)
                .base_array_layer(bar_base_layer)
                .layer_count(bar_layer_count);
            let (src_stage, src_access, effective_old) = if old_layout != target_layout {
                layouts.set_range(
                    view.resource,
                    view.mip_level,
                    1,
                    bar_base_layer,
                    bar_layer_count,
                    view.aspects,
                    target_layout,
                );
                let eff = if discarding { vk::ImageLayout::UNDEFINED } else { old_layout };
                (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE, eff)
            } else if target_layout == vk::ImageLayout::GENERAL {
                (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE, target_layout)
            } else {
                (
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    target_layout,
                )
            };
            scratch.image_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(
                        vk::AccessFlags2::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    )
                    .old_layout(effective_old)
                    .new_layout(target_layout)
                    .image(view.image)
                    .subresource_range(subrange),
            );
        }

        let mut depth_target_layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        let mut stencil_target_layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        if let Some((dsv, view)) = dsv_view {
            let separate_ds = layouts.separate_depth_stencil()
                && view
                    .aspects
                    .contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
            if separate_ds {
                depth_target_layout = if dsv.flags.read_only_depth {
                    vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                };
                stencil_target_layout = if dsv.flags.read_only_stencil {
                    vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                };
                for (aspect, target, ro) in [
                    (
                        vk::ImageAspectFlags::DEPTH,
                        depth_target_layout,
                        dsv.flags.read_only_depth,
                    ),
                    (
                        vk::ImageAspectFlags::STENCIL,
                        stencil_target_layout,
                        dsv.flags.read_only_stencil,
                    ),
                ] {
                    push_dsv_plane_barrier(layouts, scratch, view, aspect, target, ro);
                }
            } else {
                let ro = dsv.flags.read_only_depth && dsv.flags.read_only_stencil;
                let combined_layout = if ro {
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                };
                depth_target_layout = combined_layout;
                stencil_target_layout = combined_layout;
                push_dsv_plane_barrier(
                    layouts,
                    scratch,
                    view,
                    view.aspects,
                    combined_layout,
                    ro,
                );
            }
        }

        let raw = device.raw();
        if !scratch.image_barriers.is_empty() {
            let dep = vk::DependencyInfo::default().image_memory_barriers(&scratch.image_barriers);
            // SAFETY: `cmd` is recording outside dynamic rendering and all images are live.
            unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
        }

        // Build `RenderingAttachmentInfo` into 0-alloc `EmitScratch`.
        scratch.color_attachments.clear();
        for (i, view) in rtv_views.iter().enumerate() {
            let layout_layer = if resources.image(view.resource).is_some_and(|img| img.is_volume) {
                0
            } else {
                view.base_array_layer
            };
            let layout = layouts.get(view.resource, view.mip_level, layout_layer, view.aspects);
            // CRITICAL INVARIANT: NEVER use CLEAR on resume!
            let clear = if is_resume {
                None
            } else {
                self.pending_color_clears[i].take()
            };
            let (load_op, clear_val) = match clear {
                Some(rgba) => (
                    vk::AttachmentLoadOp::CLEAR,
                    vk::ClearValue {
                        color: vk::ClearColorValue { float32: rgba },
                    },
                ),
                None => (vk::AttachmentLoadOp::LOAD, vk::ClearValue::default()),
            };
            scratch.color_attachments.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(view.view)
                    .image_layout(layout)
                    .load_op(load_op)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(clear_val),
            );
        }

        let ds_clear = if is_resume {
            None
        } else {
            self.pending_ds_clear.take()
        };

        let mut depth_attachment = None;
        let mut stencil_attachment = None;
        if let Some((dsv, view)) = dsv_view {
            let (cd, cs, dv, sv) = ds_clear.unwrap_or((false, false, 1.0, 0));
            if view.aspects.contains(vk::ImageAspectFlags::DEPTH) {
                let load_op = if cd {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                };
                let store_op = if dsv.flags.read_only_depth {
                    vk::AttachmentStoreOp::NONE
                } else {
                    vk::AttachmentStoreOp::STORE
                };
                depth_attachment = Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view.view)
                        .image_layout(depth_target_layout)
                        .load_op(load_op)
                        .store_op(store_op)
                        .clear_value(vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: dv,
                                stencil: u32::from(sv),
                            },
                        }),
                );
            }
            if view.aspects.contains(vk::ImageAspectFlags::STENCIL) {
                let load_op = if cs {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                };
                let store_op = if dsv.flags.read_only_stencil {
                    vk::AttachmentStoreOp::NONE
                } else {
                    vk::AttachmentStoreOp::STORE
                };
                stencil_attachment = Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view.view)
                        .image_layout(stencil_target_layout)
                        .load_op(load_op)
                        .store_op(store_op)
                        .clear_value(vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: dv,
                                stencil: u32::from(sv),
                            },
                        }),
                );
            }
        }

        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: if min_w == u32::MAX { 1 } else { min_w },
                height: if min_h == u32::MAX { 1 } else { min_h },
            },
        };
        let layers = if min_layers == u32::MAX { 1 } else { min_layers };

        let mut rendering_info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(layers)
            .color_attachments(&scratch.color_attachments);
        if let Some(ref d) = depth_attachment {
            rendering_info = rendering_info.depth_attachment(d);
        }
        if let Some(ref s) = stencil_attachment {
            rendering_info = rendering_info.stencil_attachment(s);
        }

        // SAFETY: All attachments are live and in their required layouts; `cmd` is outside any RP.
        unsafe { raw.cmd_begin_rendering(cmd, &rendering_info) };

        self.active = true;
        self.has_opened_current_targets = true;
        self.render_area = area;
        self.layer_count = layers;
        if is_resume {
            self.stats.resumes += 1;
        } else {
            self.stats.begins += 1;
        }

        // Note: any previously suspended queries that were ended before suspend cannot be re-begun
        // on the SAME Vulkan query index without a reset (which would discard prior counts).
        // Non-render-pass-scoped queries (e.g. occlusion started outside dynamic rendering) stay
        // live across dynamic rendering suspend/resume automatically in Vulkan 1.3; queries
        // started INSIDE dynamic rendering are ended at suspend and tracked in `suspended_queries`.
        Ok(())
    }

    /// Suspends the active dynamic rendering scope (if open) via `vkCmdEndRendering`.
    ///
    /// Preserves all bound target definitions so the next draw resumes with `LOAD_OP_LOAD`.
    ///
    /// # Safety
    /// `cmd` must be recording.
    pub unsafe fn suspend(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
    ) {
        if !self.active {
            return;
        }
        let raw = device.raw();
        // Close any active queries that were opened inside this rendering scope so
        // `vkCmdEndRendering` satisfies `VUID-vkCmdEndRendering-None-06161` (no queries may
        // remain active if started inside a render pass instance).
        for &q in &self.active_queries {
            if matches!(
                q.kind,
                QueryKind::Occlusion | QueryKind::BinaryOcclusion | QueryKind::PipelineStatistics
            ) && let Some(qp) = resources.query_pool(q.heap)
            {
                // SAFETY: `q` was opened on `qp.pool` at `q.index`.
                unsafe { raw.cmd_end_query(cmd, qp.pool, q.index) };
                if !self.suspended_queries.contains(&q) {
                    self.suspended_queries.push(q);
                }
            }
        }
        self.active_queries.clear();

        // SAFETY: `self.active == true` guarantees a matching `vkCmdBeginRendering` was emitted.
        unsafe { raw.cmd_end_rendering(cmd) };
        self.active = false;
        self.stats.suspends += 1;
    }

    /// Returns queries that had to be closed when suspending a dynamic rendering scope.
    #[inline]
    pub fn suspended_queries(&self) -> &[ActiveQuery] {
        &self.suspended_queries
    }
}

/// Pushes a layout-transition or same-layout (`STORE -> LOAD/CLEAR`) barrier for one DSV plane.
fn push_dsv_plane_barrier(
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    view: ReplayImageView,
    aspect: vk::ImageAspectFlags,
    target_layout: vk::ImageLayout,
    read_only: bool,
) {
    let old_layout = layouts.get(view.resource, view.mip_level, view.base_array_layer, aspect);
    let subrange = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(view.mip_level)
        .level_count(1)
        .base_array_layer(view.base_array_layer)
        .layer_count(view.layer_count.max(1));
    let dst_access = if read_only {
        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
    } else {
        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
    };
    let ds_stages = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    let (src_stage, src_access) = if old_layout != target_layout {
        layouts.set_range(
            view.resource,
            view.mip_level,
            1,
            view.base_array_layer,
            view.layer_count.max(1),
            aspect,
            target_layout,
        );
        (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE)
    } else if !read_only {
        (ds_stages, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
    } else {
        return;
    };
    scratch.image_barriers.push(
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(ds_stages)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(target_layout)
            .image(view.image)
            .subresource_range(subrange),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_cmd_ir::{GpuVa, ResourceId};

    #[test]
    fn deferred_clear_folds_only_before_first_open_never_on_resume() {
        let mut scope = RenderingScope::new();
        let rtv = RenderTargetView {
            resource: ResourceId(1),
            base_va: GpuVa(0x1000),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        scope.rtvs.push(rtv);
        assert!(scope.try_fold_color_clear(rtv, [1.0, 0.0, 0.0, 1.0]));

        // Simulate having opened once and suspended -> MUST refuse folding on resume!
        scope.has_opened_current_targets = true;
        scope.active = false;
        assert!(!scope.try_fold_color_clear(rtv, [0.0, 1.0, 0.0, 1.0]));
    }
}

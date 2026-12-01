//! Command dispatch router for transfers, clears, barriers, queries, and XDXR builds.

use ash::vk;
use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_cmd_ir::{Command, PipelineId};

use crate::breadcrumbs::BreadcrumbKind;
use crate::copies::{
    record_copy_buffer, record_copy_resource, record_copy_texture_region,
    record_discard_resource, record_resolve_subresource,
};
use crate::error::ReplayError;
use crate::gpu_alloc::{ScratchBatch, ScratchSlice, TailUboRing};
use crate::resources::{LayoutAccess, ReplayResourceTable};
use crate::sync::{RecordedWriteValue, emit_global_pipeline_sync, emit_resource_barriers};

use super::{ReplayPipelines, ReplayRecorder, ReplayStats};

impl ReplayRecorder {
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn replay_one_command(
        &mut self,
        ctx: &ReplayPipelines,
        tail_ubo_ring: Option<&mut TailUboRing>,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        list_gen: u64,
        cmd_index: u32,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        arena: &vk_cmd_ir::CommandArena,
        command: &Command,
        scratch_batch: &mut ScratchBatch,
        list_budget_slot: &mut Option<ScratchSlice>,
        recorded_writes: &mut SmallVec<[RecordedWriteValue; 4]>,
        stats: &mut ReplayStats,
        first_seq: &mut Option<u64>,
        last_seq: &mut Option<u64>,
    ) -> Result<(), ReplayError> {
        let mut note_seq = |seq: u64| {
            if first_seq.is_none() {
                *first_seq = Some(seq);
            }
            *last_seq = Some(seq);
        };

        tracing::trace!(?queue_role, cmd_index, ?command, "replay_one_command");
        match *command {
            // --- State-only commands ---
            Command::SetGraphicsPipeline { pso } => self.state.set_graphics_pipeline(pso),
            Command::SetComputePipeline { pso } => self.state.set_compute_pipeline(pso),
            Command::SetGraphicsRootSignature { root_sig } => {
                self.state.set_graphics_root_signature(root_sig);
            }
            Command::SetComputeRootSignature { root_sig } => {
                self.state.set_compute_root_signature(root_sig);
            }
            Command::SetSampleMask { quad_mask } => self.state.set_sample_mask(quad_mask),
            Command::SetDepthBounds { min, max } => self.state.set_depth_bounds(min, max),
            Command::SetBlendFactor { rgba } => self.state.set_blend_factor(rgba),
            Command::SetStencilRef { reference } => self.state.set_stencil_ref(reference),
            Command::SetFrontAndBackStencilRef { front, back } => {
                self.state.set_front_and_back_stencil_ref(front, back);
            }
            Command::SetViewports { viewports } => {
                self.state.set_viewports(arena.get(viewports));
            }
            Command::SetScissors { scissors } => {
                self.state.set_scissors(arena.get(scissors));
            }
            Command::SetPrimitiveTopology { topology } => self.state.set_topology(topology),
            Command::SetIndexBuffer { view } => self.state.set_index_buffer(view),
            Command::SetVertexBuffers { start_slot, views } => {
                self.state
                    .set_vertex_buffers(start_slot, arena.get(views));
            }
            Command::SetRenderTargets(binding_ref) => {
                let binding = arena.get_one(binding_ref);
                let rtvs = arena.get(binding.rtvs);
                // SAFETY: `cmd` is recording.
                unsafe {
                    self.rendering.set_render_targets(
                        &ctx.device,
                        cmd,
                        resources,
                        layouts,
                        &mut self.scratch,
                        rtvs,
                        binding.dsv,
                    )?;
                }
            }
            Command::SetRootData {
                bind_point,
                offset_dwords,
                values,
            } => {
                self.state
                    .set_root_data(bind_point, offset_dwords, arena.get(values));
            }
            Command::SetDescriptorHeaps(_) => {}
            Command::SetPredication { va, op } => {
                // Predication capture MUST run outside dynamic rendering AND outside any prior
                // conditional rendering scope.
                // SAFETY: `cmd` is recording.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                if va.is_null() {
                    self.active_predication = None;
                } else {
                    // SAFETY: Both dynamic rendering and conditional rendering are closed.
                    let pred = unsafe {
                        ctx.predication
                            .capture_predicate(cmd, resources, scratch_batch, va, op)?
                    };
                    self.state.invalidate_compute_emitted();
                    self.active_predication = Some(pred);
                }
            }

            Command::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                // SAFETY: Caller guarantees `cmd` is recording.
                unsafe {
                    self.replay_draw(
                        ctx, tail_ubo_ring, cmd, queue_role, list_gen, cmd_index, resources,
                        layouts, scratch_batch, vertex_count, instance_count, first_vertex,
                        first_instance, stats, &mut note_seq,
                    )?;
                }
            }
            Command::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                // SAFETY: Caller guarantees `cmd` is recording.
                unsafe {
                    self.replay_draw_indexed(
                        ctx, tail_ubo_ring, cmd, queue_role, list_gen, cmd_index, resources,
                        layouts, scratch_batch, index_count, instance_count, first_index,
                        vertex_offset, first_instance, stats, &mut note_seq,
                    )?;
                }
            }
            Command::Dispatch { x, y, z } => {
                // SAFETY: Suspend dynamic rendering before compute dispatch.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)? };
                // SAFETY: Outside dynamic rendering.
                unsafe { self.ensure_predication_open(ctx, cmd) };

                let pso_id = self.state.compute_pso_id().unwrap_or(PipelineId(0));
                // SAFETY: `cmd` is recording outside dynamic rendering.
                let seq = unsafe {
                    ctx.breadcrumbs.mark_begin(
                        cmd,
                        queue_role,
                        BreadcrumbKind::Dispatch,
                        list_gen,
                        cmd_index,
                        pso_id,
                        x,
                        y,
                    )
                };
                note_seq(seq);

                // SAFETY: Outside dynamic rendering.
                let _entry = unsafe {
                    self.state.flush_compute(
                        &ctx.device,
                        cmd,
                        resources,
                        &mut self.scratch,
                        tail_ubo_ring,
                    )?
                };
                // SAFETY: Compute pipeline and push constants are bound.
                unsafe { ctx.device.raw().cmd_dispatch(cmd, x, y, z) };
                // SAFETY: Outside dynamic rendering.
                unsafe { ctx.breadcrumbs.mark_end(cmd, queue_role, seq) };
                stats.dispatches += 1;
            }

            Command::DispatchMesh { x, y, z } => {
                let mesh_ext = ctx
                    .device
                    .extensions()
                    .mesh_shader
                    .clone()
                    .ok_or_else(|| {
                        ReplayError::UnsupportedFeature(
                            "DispatchMesh requires VK_EXT_mesh_shader".into(),
                        )
                    })?;

                if !self.rendering.is_active() {
                    // SAFETY: Outside dynamic rendering.
                    unsafe { self.ensure_predication_open(ctx, cmd) };
                }
                self.rendering
                    .set_fallback_render_area(self.state.active_render_area());
                // SAFETY: `cmd` is recording.
                unsafe {
                    self.rendering
                        .ensure_active(&ctx.device, cmd, resources, layouts, &mut self.scratch)?;
                }

                let pso_id = self.state.graphics_pso_id().unwrap_or(PipelineId(0));
                // SAFETY: `mark_begin` uses buffer markers / checkpoints / CPU ring, legal inside dynamic rendering.
                let seq = unsafe {
                    ctx.breadcrumbs.mark_begin(
                        cmd,
                        queue_role,
                        BreadcrumbKind::DispatchMesh,
                        list_gen,
                        cmd_index,
                        pso_id,
                        x,
                        y,
                    )
                };
                note_seq(seq);

                // SAFETY: Dynamic rendering is active.
                let _entry = unsafe {
                    self.state.flush_graphics(
                        &ctx.device,
                        cmd,
                        resources,
                        &mut self.scratch,
                        tail_ubo_ring,
                        false,
                        None,
                        true,
                        true,
                        Some(ctx.zero_page_vertex_buffer()),
                    )?
                };
                // SAFETY: `VK_EXT_mesh_shader` is enabled and mesh PSO is bound.
                unsafe { mesh_ext.cmd_draw_mesh_tasks(cmd, x, y, z) };
                // SAFETY: Legal inside dynamic rendering.
                unsafe { ctx.breadcrumbs.mark_end(cmd, queue_role, seq) };
                stats.mesh_dispatches += 1;
            }

            Command::ExecuteIndirect(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                let root_args = arena.get(desc.root_args);
                // SAFETY: `cmd` is recording.
                unsafe {
                    self.replay_execute_indirect(
                        ctx,
                        tail_ubo_ring,
                        cmd,
                        queue_role,
                        list_gen,
                        cmd_index,
                        resources,
                        layouts,
                        &desc,
                        root_args,
                        scratch_batch,
                        list_budget_slot,
                        &mut note_seq,
                    )?;
                }
                stats.indirect_calls += 1;
            }

            // --- Transfers, Resolves, Discards ---
            Command::CopyMemory {
                dst_va,
                src_va,
                size_bytes,
            } => {
                // SAFETY: Suspend dynamic rendering before transfer/compute copy.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)? };
                if self.active_predication.is_some() {
                    // SAFETY: Open conditional rendering around predicated compute copy.
                    unsafe {
                        self.ensure_predication_open(ctx, cmd);
                        ctx.predication.record_predicated_copy(
                            cmd,
                            resources,
                            scratch_batch,
                            dst_va,
                            src_va,
                            size_bytes,
                        )?;
                    }
                    self.state.invalidate_compute_emitted();
                } else {
                    // SAFETY: Outside dynamic rendering.
                    unsafe {
                        record_copy_buffer(
                            &ctx.device,
                            cmd,
                            resources,
                            scratch_batch,
                            dst_va,
                            src_va,
                            size_bytes,
                            true,
                        )?;
                    }
                }
                stats.copies += 1;
            }

            Command::CopyBufferRegion {
                dst_va,
                src_va,
                size_bytes,
            } => {
                // SAFETY: Suspend dynamic rendering before copy.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)? };
                if self.active_predication.is_some() {
                    // SAFETY: Open conditional rendering around predicated compute copy.
                    unsafe {
                        self.ensure_predication_open(ctx, cmd);
                        ctx.predication.record_predicated_copy(
                            cmd,
                            resources,
                            scratch_batch,
                            dst_va,
                            src_va,
                            size_bytes,
                        )?;
                    }
                    self.state.invalidate_compute_emitted();
                } else {
                    // SAFETY: Outside dynamic rendering.
                    unsafe {
                        record_copy_buffer(
                            &ctx.device,
                            cmd,
                            resources,
                            scratch_batch,
                            dst_va,
                            src_va,
                            size_bytes,
                            false,
                        )?;
                    }
                }
                stats.copies += 1;
            }

            Command::CopyTextureRegion(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                if self.active_predication.is_some() {
                    tracing::debug!(
                        "CopyTextureRegion under active predication: VK_EXT_conditional_rendering \
                         does not govern image transfers; executing unpredicated"
                    );
                }
                // SAFETY: Suspend dynamic rendering before texture copy.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: Outside dynamic rendering.
                let emitted = unsafe {
                    record_copy_texture_region(
                        &ctx.device,
                        cmd,
                        resources,
                        layouts,
                        &mut self.scratch,
                        &desc,
                        ctx.copy_clip_enabled(),
                    )?
                };
                if emitted {
                    stats.copies += 1;
                } else {
                    stats.copies_clipped_dropped += 1;
                }
            }

            Command::CopyResource { dst, src } => {
                if self.active_predication.is_some()
                    && let (Some(dst_buf), Some(src_buf)) =
                        (resources.buffer(dst), resources.buffer(src))
                {
                    let len = dst_buf.size.min(src_buf.size);
                    // SAFETY: Suspend dynamic rendering while preserving conditional rendering.
                    unsafe {
                        self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)?;
                        self.ensure_predication_open(ctx, cmd);
                        ctx.predication.record_predicated_copy_bda(
                            cmd,
                            scratch_batch,
                            dst_buf.device_address,
                            src_buf.device_address,
                            len,
                        )?;
                    }
                    self.state.invalidate_compute_emitted();
                } else {
                    if self.active_predication.is_some() {
                        tracing::debug!(
                            "CopyResource on image under active predication: \
                             VK_EXT_conditional_rendering does not govern image transfers; \
                             executing unpredicated"
                        );
                    }
                    // SAFETY: Suspend dynamic rendering before copy.
                    unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                    // SAFETY: Outside dynamic rendering.
                    unsafe {
                        record_copy_resource(
                            &ctx.device,
                            cmd,
                            resources,
                            layouts,
                            &mut self.scratch,
                            scratch_batch,
                            dst,
                            src,
                        )?;
                    }
                }
                stats.copies += 1;
            }

            Command::ResolveSubresource(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                if self.active_predication.is_some() {
                    tracing::debug!(
                        "ResolveSubresource under active predication: VK_EXT_conditional_rendering \
                         does not govern image resolves; executing unpredicated"
                    );
                }
                // SAFETY: Suspend dynamic rendering before `vkCmdResolveImage`.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: Outside dynamic rendering.
                unsafe {
                    record_resolve_subresource(
                        &ctx.device,
                        cmd,
                        resources,
                        layouts,
                        &mut self.scratch,
                        &desc,
                    )?;
                }
                stats.resolves += 1;
            }

            Command::DiscardResource(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                // SAFETY: Suspend dynamic rendering so discarded layout takes effect cleanly.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)? };
                record_discard_resource(resources, layouts, &desc);
                stats.discards += 1;
            }

            // --- Clears ---
            Command::ClearRenderTarget(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                let rects = arena.get(desc.rects);
                let pred = self.active_predication.is_some();
                if pred && !self.rendering.is_active() {
                    // SAFETY: Open conditional rendering before attachment clear.
                    unsafe { self.ensure_predication_open(ctx, cmd) };
                }
                // SAFETY: `cmd` is recording.
                unsafe {
                    ctx.clears_queries.record_clear_rtv(
                        cmd,
                        resources,
                        layouts,
                        &mut self.rendering,
                        &mut self.scratch,
                        &desc,
                        rects,
                        pred,
                    )?;
                }
                stats.clears += 1;
            }

            Command::ClearDepthStencil(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                let rects = arena.get(desc.rects);
                let pred = self.active_predication.is_some();
                if pred && !self.rendering.is_active() {
                    // SAFETY: Open conditional rendering before attachment clear.
                    unsafe { self.ensure_predication_open(ctx, cmd) };
                }
                // SAFETY: `cmd` is recording.
                unsafe {
                    ctx.clears_queries.record_clear_dsv(
                        cmd,
                        resources,
                        layouts,
                        &mut self.rendering,
                        &mut self.scratch,
                        &desc,
                        rects,
                        pred,
                    )?;
                }
                stats.clears += 1;
            }

            Command::ClearUavUint(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                // SAFETY: Suspend dynamic rendering before compute UAV clear.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)? };
                // SAFETY: Open conditional rendering so predicated UAV clears skip on GPU.
                unsafe {
                    self.ensure_predication_open(ctx, cmd);
                    if ctx
                        .clears_queries
                        .record_clear_uav_uint(cmd, resources, &desc)?
                    {
                        self.state.invalidate_compute_emitted();
                    }
                }
                stats.clears += 1;
            }

            Command::ClearUavFloat(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                // SAFETY: Suspend dynamic rendering before compute UAV clear.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, false)? };
                // SAFETY: Open conditional rendering so predicated UAV clears skip on GPU.
                unsafe {
                    self.ensure_predication_open(ctx, cmd);
                    if ctx
                        .clears_queries
                        .record_clear_uav_float(cmd, resources, &desc)?
                    {
                        self.state.invalidate_compute_emitted();
                    }
                }
                stats.clears += 1;
            }

            // --- Synchronization & WriteValue ---
            Command::ResourceBarrier { barriers } => {
                // SAFETY: Barriers must execute strictly outside dynamic rendering.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: Outside dynamic rendering.
                unsafe {
                    emit_resource_barriers(
                        &ctx.device,
                        cmd,
                        queue_role,
                        resources,
                        layouts,
                        &mut self.scratch,
                        arena.get(barriers),
                    );
                }
                stats.barriers += 1;
            }

            Command::GlobalPipelineSync { flags } => {
                // SAFETY: Global sync2 barrier must execute strictly outside dynamic rendering.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: Outside dynamic rendering.
                let synced = unsafe { emit_global_pipeline_sync(&ctx.device, cmd, flags) };
                if synced {
                    self.indirect_args_synced = true;
                }
                stats.global_syncs += 1;
            }

            Command::WriteValue {
                va,
                value,
                size,
                flags,
            } => {
                // SAFETY: In-stream `WriteValue` runs strictly outside dynamic rendering.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: Outside dynamic rendering.
                let (rec, clobbered_cmp) = unsafe {
                    ctx.write_value
                        .record_write_value(cmd, queue_role, resources, va, value, size, flags)?
                };
                if clobbered_cmp {
                    self.state.invalidate_compute_emitted();
                }
                recorded_writes.push(rec);
                stats.write_values += 1;
            }

            Command::WaitValue { .. } => {
                // Segments partition on `WaitValue`; hoisted to `Segment::entry_wait`.
            }

            // --- Queries ---
            Command::BeginQuery { heap, kind, index } => {
                // SAFETY: `cmd` is recording.
                unsafe {
                    ctx.clears_queries.record_begin_query(
                        cmd,
                        resources,
                        &mut self.rendering,
                        heap,
                        kind,
                        index,
                    )?;
                }
            }

            Command::EndQuery { heap, kind, index } => {
                // SAFETY: `cmd` is recording.
                unsafe {
                    ctx.clears_queries.record_end_query(
                        cmd,
                        resources,
                        &mut self.rendering,
                        heap,
                        kind,
                        index,
                    )?;
                }
            }

            Command::ResolveQueryData(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                // SAFETY: Query resolution runs strictly outside dynamic rendering.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: Outside dynamic rendering.
                let clobbered = unsafe {
                    ctx.clears_queries
                        .record_resolve_query_data(cmd, resources, scratch_batch, &desc)?
                };
                if clobbered {
                    self.state.invalidate_compute_emitted();
                }
            }

            // --- XDXR Raytracing BVH4 ---
            Command::BuildRaytracingAs(desc_ref) => {
                let desc = *arena.get_one(desc_ref);
                let inputs = arena.get(desc.inputs);
                // SAFETY: XDXR compute builder runs strictly outside dynamic rendering.
                unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                // SAFETY: `cmd` is recording outside dynamic rendering.
                let seq = unsafe {
                    ctx.breadcrumbs.mark_begin(
                        cmd,
                        queue_role,
                        BreadcrumbKind::XdxrBuild,
                        list_gen,
                        cmd_index,
                        PipelineId(0),
                        desc.element_count,
                        desc.kind as u32,
                    )
                };
                note_seq(seq);
                // SAFETY: Outside dynamic rendering.
                unsafe {
                    ctx.xdxr.record_ir_build(cmd, resources, &desc, inputs)?;
                }
                self.state.invalidate_compute_emitted();
                // SAFETY: Outside dynamic rendering.
                unsafe { ctx.breadcrumbs.mark_end(cmd, queue_role, seq) };
                stats.xdxr_builds += 1;
            }

            Command::DebugMarker { .. } => {}
        }

        Ok(())
    }

}

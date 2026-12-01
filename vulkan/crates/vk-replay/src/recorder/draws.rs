//! Graphics draw, `QUADLIST`/`RECTLIST` expansion, and `ExecuteIndirect` replay helpers.

use ash::vk;
use vk_backend::QueueRole;
use vk_cmd_ir::{
    ExecuteIndirectDesc, IndirectCommandKind, IndirectRootArg, PipelineId, PrimitiveTopology,
};

use crate::breadcrumbs::BreadcrumbKind;
use crate::error::ReplayError;
use crate::gpu_alloc::{ScratchBatch, ScratchSlice, TailUboRing};
use crate::resources::{LayoutAccess, ReplayResourceTable};
use crate::topology::ExpandedRectVertices;

use super::{ReplayPipelines, ReplayRecorder, ReplayStats};

impl ReplayRecorder {
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn replay_draw(
        &mut self,
        ctx: &ReplayPipelines,
        tail_ubo_ring: Option<&mut TailUboRing>,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        list_gen: u64,
        cmd_index: u32,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch_batch: &mut ScratchBatch,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
        stats: &mut ReplayStats,
        note_seq: &mut impl FnMut(u64),
    ) -> Result<(), ReplayError> {
                let topo = self.state.topology();
                let is_quad = topo == Some(PrimitiveTopology::QuadList);
                let is_rect = topo == Some(PrimitiveTopology::RectList);
                let has_rect_gs = is_rect
                    && self
                        .state
                        .graphics_pso_id()
                        .and_then(|id| resources.pipeline(id))
                        .is_some_and(|e| e.rect_list_gs.is_some());

                // Pre-passes for QUADLIST or compute-fallback RECTLIST MUST run strictly outside
                // dynamic rendering and outside conditional rendering!
                let quad_expanded = if is_quad {
                    // SAFETY: `cmd` is recording.
                    unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                    // SAFETY: Outside dynamic rendering and conditional rendering.
                    let exp = unsafe {
                        ctx.quad_expander.expand_non_indexed(
                            cmd,
                            scratch_batch,
                            vertex_count,
                            first_vertex,
                        )?
                    };
                    self.state.invalidate_compute_emitted();
                    exp
                } else {
                    None
                };

                let rect_expanded = if is_rect && !has_rect_gs {
                    if let Some(vb0) = self.state.vertex_buffer(0) {
                        // SAFETY: `cmd` is recording.
                        unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                        // SAFETY: Outside dynamic rendering and conditional rendering.
                        let exp = unsafe {
                            ctx.rect_expander.expand(
                                cmd,
                                resources,
                                scratch_batch,
                                vb0,
                                vertex_count,
                                first_vertex,
                                0,
                            )?
                        };
                        self.state.invalidate_compute_emitted();
                        exp
                    } else {
                        None
                    }
                } else {
                    None
                };

                if is_quad && quad_expanded.is_none() {
                    return Ok(());
                }
                if is_rect && !has_rect_gs && rect_expanded.is_none() {
                    return Ok(());
                }

                // SAFETY: Suspends dynamic rendering if needed before `vkCmdUpdateBuffer`.
                unsafe {
                    self.prepare_inline_vb_table(
                        ctx,
                        cmd,
                        resources,
                        layouts,
                        scratch_batch,
                        rect_expanded.as_ref(),
                    )?;
                }

                // Open conditional rendering BEFORE dynamic rendering (if not already active) so
                // conditional scope cleanly wraps the entire rendering pass.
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
                if self.rendering.is_active() {
                    // SAFETY: Inside dynamic rendering if predication wasn't opened yet.
                    unsafe { self.ensure_predication_open(ctx, cmd) };
                }

                let pso_id = self.state.graphics_pso_id().unwrap_or(PipelineId(0));
                // SAFETY: Legal both inside and outside dynamic rendering (`VK_AMD_buffer_marker`
                // / `VK_NV_device_diagnostic_checkpoints` / CPU ring).
                let seq = unsafe {
                    ctx.breadcrumbs.mark_begin(
                        cmd,
                        queue_role,
                        BreadcrumbKind::Draw,
                        list_gen,
                        cmd_index,
                        pso_id,
                        vertex_count,
                        instance_count,
                    )
                };
                note_seq(seq);

                // SAFETY: Dynamic rendering is active.
                let entry = unsafe {
                    self.state.flush_graphics(
                        &ctx.device,
                        cmd,
                        resources,
                        &mut self.scratch,
                        tail_ubo_ring,
                        has_rect_gs,
                        if is_quad || is_rect {
                            Some(vk::PrimitiveTopology::TRIANGLE_LIST)
                        } else {
                            None
                        },
                        quad_expanded.is_some(),
                        rect_expanded.is_some(),
                        Some(ctx.zero_page_vertex_buffer()),
                    )?
                };

                tracing::trace!(
                    pso_id = pso_id.0,
                    ?topo,
                    vertex_count,
                    instance_count,
                    rect_expanded = rect_expanded.is_some(),
                    "replay_draw issuing VkDraw"
                );
                let raw = ctx.device.raw();
                if let Some(exp) = quad_expanded {
                    // SAFETY: Dynamic rendering is active; expanded 32-bit index buffer is live.
                    unsafe {
                        raw.cmd_bind_index_buffer(
                            cmd,
                            exp.index_buffer.buffer,
                            exp.index_buffer.offset,
                            vk::IndexType::UINT32,
                        );
                        raw.cmd_draw_indexed(
                            cmd,
                            exp.triangle_index_count,
                            instance_count,
                            0,
                            0,
                            first_instance,
                        );
                    }
                    self.state.invalidate_index_buffer_emitted();
                } else if let Some(exp) = rect_expanded {
                    let stride = u64::from(
                        self.state
                            .vertex_buffer(0)
                            .map(|v| v.stride_bytes)
                            .unwrap_or(0),
                    );
                    let size = u64::from(exp.triangle_vertex_count).saturating_mul(stride);
                    // SAFETY: Dynamic rendering is active; expanded vertex buffer is live and
                    // passes `pStrides` when the PSO uses dynamic vertex stride (`VUID-vkCmdDraw-None-08608`).
                    unsafe {
                        if ctx.device.caps().extended_dynamic_state && entry.dynamic_vertex_stride {
                            let sizes = [size];
                            let strides = [stride];
                            let sizes_opt = if size > 0 { Some(&sizes[..]) } else { None };
                            raw.cmd_bind_vertex_buffers2(
                                cmd,
                                0,
                                &[exp.vertex_buffer.buffer],
                                &[exp.vertex_buffer.offset],
                                sizes_opt,
                                Some(&strides[..]),
                            );
                        } else {
                            raw.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[exp.vertex_buffer.buffer],
                                &[exp.vertex_buffer.offset],
                            );
                        }
                        raw.cmd_draw(
                            cmd,
                            exp.triangle_vertex_count,
                            instance_count,
                            0,
                            first_instance,
                        );
                    }
                    self.state.invalidate_vertex_buffer0_emitted();
                } else {
                    // SAFETY: Dynamic rendering is active and graphics state is flushed.
                    unsafe {
                        raw.cmd_draw(cmd, vertex_count, instance_count, first_vertex, first_instance);
                    }
                }

                // SAFETY: Legal inside dynamic rendering.
                unsafe { ctx.breadcrumbs.mark_end(cmd, queue_role, seq) };
                stats.draws += 1;
            
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn replay_draw_indexed(
        &mut self,
        ctx: &ReplayPipelines,
        tail_ubo_ring: Option<&mut TailUboRing>,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        list_gen: u64,
        cmd_index: u32,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch_batch: &mut ScratchBatch,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
        stats: &mut ReplayStats,
        note_seq: &mut impl FnMut(u64),
    ) -> Result<(), ReplayError> {
                let topo = self.state.topology();
                let is_quad = topo == Some(PrimitiveTopology::QuadList);
                let is_rect = topo == Some(PrimitiveTopology::RectList);
                let has_rect_gs = is_rect
                    && self
                        .state
                        .graphics_pso_id()
                        .and_then(|id| resources.pipeline(id))
                        .is_some_and(|e| e.rect_list_gs.is_some());

                let quad_expanded = if is_quad {
                    let ib = self.state.index_buffer().ok_or_else(|| {
                        ReplayError::InvalidArgument("QUADLIST DrawIndexed without index buffer".into())
                    })?;
                    // SAFETY: `cmd` is recording.
                    unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
                    // SAFETY: Outside dynamic rendering and conditional rendering.
                    let exp = unsafe {
                        ctx.quad_expander.expand_indexed(
                            cmd,
                            resources,
                            scratch_batch,
                            ib,
                            index_count,
                            first_index,
                        )?
                    };
                    self.state.invalidate_compute_emitted();
                    if exp.is_none() {
                        return Ok(());
                    }
                    exp
                } else {
                    None
                };

                if is_rect && !has_rect_gs {
                    if index_count < 3 {
                        return Ok(());
                    }
                    return Err(ReplayError::UnsupportedFeature(
                        "indexed RECTLIST requires a Geometry Shader PSO variant".into(),
                    ));
                }

                // SAFETY: Suspends dynamic rendering if needed before `vkCmdUpdateBuffer`.
                unsafe {
                    self.prepare_inline_vb_table(ctx, cmd, resources, layouts, scratch_batch, None)?;
                }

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
                if self.rendering.is_active() {
                    // SAFETY: Inside dynamic rendering.
                    unsafe { self.ensure_predication_open(ctx, cmd) };
                }

                let pso_id = self.state.graphics_pso_id().unwrap_or(PipelineId(0));
                // SAFETY: Legal inside dynamic rendering.
                let seq = unsafe {
                    ctx.breadcrumbs.mark_begin(
                        cmd,
                        queue_role,
                        BreadcrumbKind::DrawIndexed,
                        list_gen,
                        cmd_index,
                        pso_id,
                        index_count,
                        instance_count,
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
                        has_rect_gs,
                        if is_quad || is_rect {
                            Some(vk::PrimitiveTopology::TRIANGLE_LIST)
                        } else {
                            None
                        },
                        quad_expanded.is_some(),
                        false,
                        Some(ctx.zero_page_vertex_buffer()),
                    )?
                };

                let raw = ctx.device.raw();
                if let Some(exp) = quad_expanded {
                    // SAFETY: Dynamic rendering is active and scratch index buffer is live.
                    unsafe {
                        raw.cmd_bind_index_buffer(
                            cmd,
                            exp.index_buffer.buffer,
                            exp.index_buffer.offset,
                            vk::IndexType::UINT32,
                        );
                        raw.cmd_draw_indexed(
                            cmd,
                            exp.triangle_index_count,
                            instance_count,
                            0,
                            vertex_offset,
                            first_instance,
                        );
                    }
                    self.state.invalidate_index_buffer_emitted();
                } else {
                    // SAFETY: Dynamic rendering is active and graphics state is flushed.
                    unsafe {
                        raw.cmd_draw_indexed(
                            cmd,
                            index_count,
                            instance_count,
                            first_index,
                            vertex_offset,
                            first_instance,
                        );
                    }
                }

                // SAFETY: Legal inside dynamic rendering.
                unsafe { ctx.breadcrumbs.mark_end(cmd, queue_role, seq) };
                stats.draws += 1;
            
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn replay_execute_indirect(
        &mut self,
        ctx: &ReplayPipelines,
        tail_ubo_ring: Option<&mut TailUboRing>,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        list_gen: u64,
        cmd_index: u32,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        desc: &ExecuteIndirectDesc,
        root_args: &[IndirectRootArg],
        scratch_batch: &mut ScratchBatch,
        list_budget_slot: &mut Option<ScratchSlice>,
        note_seq: &mut impl FnMut(u64),
    ) -> Result<(), ReplayError> {
        // GPU-authored per-command root argument overrides require device-side command-buffer
        // generation or indirect descriptor updates; fail fast before suspending rendering or
        // allocating scratch / dispatching `indirect_clamp.comp`.
        if !root_args.is_empty() {
            return Err(ReplayError::UnsupportedFeature(
                "ExecuteIndirect with per-command root argument overrides is not yet supported"
                    .into(),
            ));
        }

        // 1. Suspend dynamic rendering AND conditional rendering before running `indirect_clamp.comp`
        //    (clamping MUST execute strictly outside dynamic rendering and unconditionally!).
        // SAFETY: `cmd` is recording.
        unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };

        // 2. Run GPU argument clamp pre-pass (or resolve raw buffers if `LEONIDA_VK_INDIRECT_CLAMP=0`).
        // SAFETY: Strictly outside dynamic rendering and conditional rendering.
        let prepared = unsafe {
            ctx.indirect.prepare_and_clamp(
                cmd,
                resources,
                scratch_batch,
                list_budget_slot,
                desc,
            )?
        };
        if prepared.clamped {
            self.state.invalidate_compute_emitted();
        }

        // 3. Re-open conditional rendering (if active) and resume dynamic rendering with
        //    `VK_ATTACHMENT_LOAD_OP_LOAD` (NEVER `CLEAR`!) for graphics/mesh indirect draws.
        if desc.kind == IndirectCommandKind::Dispatch {
            // SAFETY: Outside dynamic rendering.
            unsafe { self.ensure_predication_open(ctx, cmd) };
            let pso_id = self.state.compute_pso_id().unwrap_or(PipelineId(0));
            // SAFETY: `cmd` is recording outside dynamic rendering.
            let seq = unsafe {
                ctx.breadcrumbs.mark_begin(
                    cmd,
                    queue_role,
                    BreadcrumbKind::DispatchIndirect,
                    list_gen,
                    cmd_index,
                    pso_id,
                    desc.max_command_count,
                    desc.arg_stride_bytes,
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
            // SAFETY: Outside dynamic rendering, compute PSO is bound.
            unsafe {
                ctx.indirect.emit_indirect(cmd, &prepared)?;
                ctx.breadcrumbs.mark_end(cmd, queue_role, seq);
            }
        } else {
            if matches!(
                desc.kind,
                IndirectCommandKind::Draw | IndirectCommandKind::DrawIndexed
            ) {
                // SAFETY: Dynamic rendering is already suspended for indirect pre-passes.
                unsafe {
                    self.prepare_inline_vb_table(ctx, cmd, resources, layouts, scratch_batch, None)?;
                }
            }
            self.rendering
                .set_fallback_render_area(self.state.active_render_area());
            // SAFETY: Open conditional rendering BEFORE resuming dynamic rendering (`LOAD_OP_LOAD`).
            unsafe {
                self.ensure_predication_open(ctx, cmd);
                self.rendering
                    .ensure_active(&ctx.device, cmd, resources, layouts, &mut self.scratch)?;
            }
            let pso_id = self.state.graphics_pso_id().unwrap_or(PipelineId(0));
            // SAFETY: Legal inside dynamic rendering.
            let seq = unsafe {
                ctx.breadcrumbs.mark_begin(
                    cmd,
                    queue_role,
                    BreadcrumbKind::DrawIndirect,
                    list_gen,
                    cmd_index,
                    pso_id,
                    desc.max_command_count,
                    desc.arg_stride_bytes,
                )
            };
            note_seq(seq);
            let is_mesh = desc.kind == IndirectCommandKind::DispatchMesh;
            // SAFETY: Dynamic rendering is active (`LOAD_OP_LOAD`).
            let _entry = unsafe {
                self.state.flush_graphics(
                    &ctx.device,
                    cmd,
                    resources,
                    &mut self.scratch,
                    tail_ubo_ring,
                    false,
                    None,
                    is_mesh,
                    is_mesh,
                    Some(ctx.zero_page_vertex_buffer()),
                )?
            };
            // SAFETY: Dynamic rendering is active and graphics/mesh PSO is bound.
            unsafe {
                ctx.indirect.emit_indirect(cmd, &prepared)?;
                ctx.breadcrumbs.mark_end(cmd, queue_role, seq);
            }
        }

        Ok(())
    }

    /// Uploads a compact 16-byte-per-slot GFX10 `V#` vertex-buffer descriptor table into
    /// `scratch_batch` via `vkCmdUpdateBuffer` for Xbox pipeline-library vertex shaders whose
    /// inlined vertex fetch reads `V#` descriptors from `s[0:1]` (`tail.mesh_out_va`).
    ///
    /// # Safety
    /// `cmd` must be recording on a graphics-capable queue family; any active dynamic rendering
    /// pass is suspended before `vkCmdUpdateBuffer`.
    unsafe fn prepare_inline_vb_table(
        &mut self,
        ctx: &ReplayPipelines,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        layouts: &mut LayoutAccess<'_>,
        scratch_batch: &mut ScratchBatch,
        rect_expanded: Option<&ExpandedRectVertices>,
    ) -> Result<(), ReplayError> {
        let needs_inline_vb = self
            .state
            .graphics_pso_id()
            .and_then(|id| resources.pipeline(id))
            .is_some_and(|e| !e.is_mesh && e.inline_vb_table);
        if !needs_inline_vb {
            return Ok(());
        }
        let vbs = self.state.vertex_buffers();
        let last_slot = vbs
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, v)| v.filter(|vb| !vb.va.is_null()).map(|_| i));
        let Some(last_slot) = last_slot.or_else(|| rect_expanded.map(|_| 0)) else {
            return Ok(());
        };
        let slot_count = last_slot + 1;
        let mut table = vec![0u8; slot_count * 16];
        let heap_base = resources.heap_base;
        for slot in 0..slot_count {
            let (bda, size_bytes, stride_bytes) = if slot == 0
                && let Some(exp) = rect_expanded
            {
                let stride = vbs
                    .first()
                    .and_then(|v| *v)
                    .map_or(0, |v| v.stride_bytes);
                let size = exp.triangle_vertex_count.saturating_mul(stride);
                (exp.vertex_buffer.device_address, size, stride)
            } else if let Some(vb) = vbs.get(slot).copied().flatten()
                && !vb.va.is_null()
                && let Some(bda) = resources.resolve_bda(vb.va)
            {
                (bda, vb.size_bytes, vb.stride_bytes)
            } else {
                continue;
            };
            let guest_va = bda.wrapping_sub(heap_base);
            let w0 = guest_va as u32;
            let w1 = (((guest_va >> 32) as u32) & 0xFFFF) | ((stride_bytes & 0x3FFF) << 16);
            let w2 = size_bytes.checked_div(stride_bytes).unwrap_or(size_bytes);
            // Identity RGBA swizzle (`DST_SEL_XYZW = (4,5,6,7)`), non-zero `FORMAT` (`22` =
            // `GFX10_FORMAT_32_FLOAT`, required by `MTBUF` `vsharp_fmt != 0` bound-buffer check),
            // `TYPE = 0` (`SQ_RSRC_BUF`), `OOB_SELECT = 0`.
            const VSHARP_WORD3_IDENTITY: u32 = (22 << 12) | 0x0FAC;
            let off = slot * 16;
            table[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            table[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            table[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
            table[off + 12..off + 16].copy_from_slice(&VSHARP_WORD3_IDENTITY.to_le_bytes());
        }
        let slice = scratch_batch.alloc(table.len() as u64, 16)?;
        if self.rendering.is_active() {
            // SAFETY: `cmd` is recording; `vkCmdUpdateBuffer` must run outside dynamic rendering.
            unsafe { self.suspend_for_non_rendering(ctx, cmd, resources, layouts, true)? };
        }
        let raw = ctx.device.raw();
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
        // SAFETY: `cmd` is recording outside dynamic rendering; `slice` is a 16-byte-aligned
        // `TRANSFER_DST` scratch allocation whose length is a non-zero multiple of 4 <= 65536 B.
        unsafe {
            raw.cmd_update_buffer(cmd, slice.buffer, slice.offset, &table);
            raw.cmd_pipeline_barrier2(cmd, &dep);
        }
        self.state
            .set_mesh_out_va(slice.device_address.wrapping_sub(heap_base));
        tracing::trace!(
            vb_table_guest_va = format_args!("{:#x}", slice.device_address.wrapping_sub(heap_base)),
            slot_count,
            rect_expanded = rect_expanded.is_some(),
            "prepare_inline_vb_table uploaded V# table"
        );
        Ok(())
    }
}

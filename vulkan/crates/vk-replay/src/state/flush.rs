//! Graphics and compute state flushing onto `VkCommandBuffer` (`Full160` & `TailUbo128`).

use ash::vk;
use vk_backend::{
    FULL_PC_USER_PIXEL_MASK_OFFSET, PipelineLayoutTier, PUSH_CONSTANT_BYTES_FULL,
    PUSH_CONSTANT_BYTES_TAIL_UBO, VulkanDevice,
};
use vk_cmd_ir::{IndexFormat, MAX_SCISSORS};

use crate::error::ReplayError;
use crate::gpu_alloc::{TailUboData, TailUboRing};
use crate::resources::{ReplayPipelineEntry, ReplayResourceTable};
use crate::scratch::EmitScratch;

use super::{
    ReplayStateCache, USER_ROOT_DWORDS, is_zero_viewport, map_primitive_topology, sanitize_depth,
    to_vk_viewport_with_depth_range,
};

impl ReplayStateCache {
    /// Flushes all dirty graphics pipeline, descriptor-set, push-constant/tail-UBO, and dynamic
    /// state onto `cmd` before a draw call using zero heap allocations (`EmitScratch`).
    ///
    /// # Safety
    /// `cmd` must be recording inside an active dynamic rendering scope compatible with the bound
    /// graphics pipeline.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flush_graphics(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch: &mut EmitScratch,
        tail_ubo_ring: Option<&mut TailUboRing>,
        use_rect_list_gs: bool,
        override_topology: Option<vk::PrimitiveTopology>,
        skip_index_bind: bool,
        skip_vb0_bind: bool,
        fallback_zero_vb: Option<vk::Buffer>,
    ) -> Result<ReplayPipelineEntry, ReplayError> {
        let pso_id = self
            .graphics_pso_id
            .ok_or_else(|| ReplayError::InvalidArgument("draw without graphics pipeline".into()))?;
        let entry = resources
            .pipeline(pso_id)
            .ok_or(ReplayError::MissingPipeline(pso_id))?;
        let raw = device.raw();
        let caps = device.caps();

        // 1. Graphics pipeline (with OMSetSampleMaskX twin or RECTLIST GS variant).
        let vk_pipe = self.select_graphics_pipeline(&entry, use_rect_list_gs);
        if self.emitted_gfx_pipeline != Some(vk_pipe) {
            // SAFETY: `cmd` is recording and `vk_pipe` is a live graphics pipeline.
            unsafe {
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, vk_pipe);
            }
            self.emitted_gfx_pipeline = Some(vk_pipe);
            self.stats.pipeline_binds += 1;
        } else {
            self.stats.pipeline_elided += 1;
        }

        // 2. Bindless Set 0 descriptor set (if present and not already bound on this layout).
        if let Some(set0) = resources.set0_descriptor_set
            && self.emitted_gfx_set0 != Some((entry.layout, set0))
        {
            // SAFETY: `set0` matches Set 0 of `entry.layout`.
            unsafe {
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    entry.layout,
                    0,
                    &[set0],
                    &[],
                );
            }
            self.emitted_gfx_set0 = Some((entry.layout, set0));
        }

        // 3. Push constants + Set 1 dynamic tail UBO (`Full160` offset 152 vs `TailUbo128` offset 24).
        let code_base = if entry.code_base != 0 {
            entry.code_base
        } else {
            resources.code_base
        };
        let tail = TailUboData {
            heap_base: resources.heap_base,
            code_base,
            mesh_out_va: self.mesh_out_va,
            user_pixel_mask: u32::from(self.quad_mask),
            flags: self.runtime_flags,
        };
        // SAFETY: `cmd` is recording and `entry.layout` matches the active tier.
        unsafe {
            self.flush_root_and_tail(
                raw,
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                &entry,
                tail,
                scratch,
                tail_ubo_ring,
            )?;
        }

        // 4. Dynamic viewports (`VIEWPORT_WITH_COUNT` on Vulkan 1.3 / EDS1 so multi-viewport >1
        //    never hits `VUID-01223`; D3D12 clip-space Y-up -> Vulkan negative-height Y-flip,
        //    plus 1x1 placeholder + empty scissor for zero-sized viewports per VUID-01770).
        let max_vp = if caps.multi_viewport {
            MAX_SCISSORS
        } else {
            1
        };
        let target_vp_count = self.viewport_count.clamp(1, max_vp);
        let mut cur_zero_vp_mask = 0u32;
        for (i, &vp) in self.viewports[..self.viewport_count.min(max_vp)].iter().enumerate() {
            if is_zero_viewport(vp) {
                cur_zero_vp_mask |= 1u32 << i;
            }
        }
        if self.emitted_viewports_dirty || self.emitted_viewport_count != target_vp_count {
            scratch.viewports.clear();
            if self.viewport_count == 0 {
                scratch.viewports.push(vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: 1.0,
                    min_depth: 0.0,
                    max_depth: 1.0,
                });
            } else {
                for &vp in &self.viewports[..target_vp_count] {
                    scratch
                        .viewports
                        .push(to_vk_viewport_with_depth_range(vp, caps.depth_range_unrestricted));
                }
            }
            // SAFETY: `scratch.viewports` is non-empty (`1..=max_vp`), every viewport has positive
            // `width` (`VUID-VkViewport-width-01770`), and depth is finite (clamped to `[0.0, 1.0]`
            // unless `VK_EXT_depth_range_unrestricted` is enabled).
            unsafe {
                if caps.extended_dynamic_state {
                    raw.cmd_set_viewport_with_count(cmd, &scratch.viewports);
                } else {
                    raw.cmd_set_viewport(cmd, 0, &scratch.viewports[..1]);
                }
            }
            self.emitted_viewport_count = target_vp_count;
            self.emitted_viewports_dirty = false;
            self.stats.viewport_sets += 1;
            if cur_zero_vp_mask != self.emitted_zero_viewport_mask
                || self.emitted_scissor_count != target_vp_count
            {
                self.emitted_scissors_dirty = true;
            }
        }

        // 5. Dynamic scissors (`SCISSOR_WITH_COUNT` strictly matching `emitted_viewport_count` per
        //    `VUID-vkCmdDraw-viewportCount-03417`; empty scissor for zero-sized viewport slots).
        let target_sc_count = self.emitted_viewport_count.max(1);
        if self.emitted_scissors_dirty || self.emitted_scissor_count != target_sc_count {
            scratch.scissors.clear();
            for i in 0..target_sc_count {
                if (cur_zero_vp_mask & (1u32 << i)) != 0 {
                    scratch.scissors.push(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: 0,
                            height: 0,
                        },
                    });
                } else if i < self.scissor_count {
                    let sc = self.scissors[i];
                    let x = sc.left.max(0);
                    let y = sc.top.max(0);
                    let w = sc.right.saturating_sub(x).max(0) as u32;
                    let h = sc.bottom.saturating_sub(y).max(0) as u32;
                    scratch.scissors.push(vk::Rect2D {
                        offset: vk::Offset2D { x, y },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    });
                } else if self.scissor_count == 0 {
                    // Guest did not call RSSetScissorRects yet: use a non-clipping fallback rect.
                    scratch.scissors.push(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: 16_384,
                            height: 16_384,
                        },
                    });
                } else {
                    // D3D12 spec: scissor slots past `scissor_count` default to empty `(0,0,0,0)`.
                    scratch.scissors.push(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: 0,
                            height: 0,
                        },
                    });
                }
            }
            // SAFETY: `scratch.scissors` has length == `emitted_viewport_count` with valid extents.
            unsafe {
                if caps.extended_dynamic_state {
                    raw.cmd_set_scissor_with_count(cmd, &scratch.scissors);
                } else {
                    raw.cmd_set_scissor(cmd, 0, &scratch.scissors[..1]);
                }
            }
            self.emitted_scissor_count = target_sc_count;
            self.emitted_zero_viewport_mask = cur_zero_vp_mask;
            self.emitted_scissors_dirty = false;
            self.stats.scissor_sets += 1;
        }

        // 6. Blend constants, stencil ref, depth bounds (always initialized once per CB to match
        //    D3D12 command-list defaults so VVL never sees unset dynamic state).
        if self.emitted_blend_dirty {
            let rgba = self.blend_factor.unwrap_or([1.0, 1.0, 1.0, 1.0]);
            // SAFETY: `cmd` is recording.
            unsafe { raw.cmd_set_blend_constants(cmd, &rgba) };
            self.emitted_blend_dirty = false;
        }
        if self.emitted_stencil_dirty {
            let (front, back) = self.stencil_ref.unwrap_or((0, 0));
            // SAFETY: `cmd` is recording.
            unsafe {
                if front == back {
                    raw.cmd_set_stencil_reference(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        front,
                    );
                } else {
                    raw.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT, front);
                    raw.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::BACK, back);
                }
            }
            self.emitted_stencil_dirty = false;
        }
        if self.emitted_depth_bounds_dirty && caps.depth_bounds {
            let (min, max) = self.depth_bounds.unwrap_or((0.0, 1.0));
            let sanitized_min = sanitize_depth(min, 0.0, caps.depth_range_unrestricted);
            let sanitized_max = sanitize_depth(max, 1.0, caps.depth_range_unrestricted);
            // SAFETY: `caps.depth_bounds` is enabled on this device and bounds are finite
            // (clamped to `[0.0, 1.0]` unless `VK_EXT_depth_range_unrestricted` is enabled per
            // `VUID-vkCmdSetDepthBounds-minDepthBounds-00600`/`00601`).
            unsafe { raw.cmd_set_depth_bounds(cmd, sanitized_min, sanitized_max) };
            self.emitted_depth_bounds_dirty = false;
        }

        // 7. Primitive topology & primitive restart enable (skip for mesh pipelines).
        if !entry.is_mesh {
            let topo = override_topology
                .or_else(|| self.topology.map(map_primitive_topology))
                .unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST);
            if caps.extended_dynamic_state && self.emitted_topology != Some(topo) {
                // SAFETY: Vulkan 1.3 core `cmd_set_primitive_topology` is enabled.
                unsafe { raw.cmd_set_primitive_topology(cmd, topo) };
                self.emitted_topology = Some(topo);
            }
            if caps.extended_dynamic_state2 {
                // D3D12 `IBStripCutValue` only applies to strip topologies; list restart requires
                // `primitiveTopologyListRestart` in Vulkan.
                let effective_restart = entry.primitive_restart_enable
                    && matches!(
                        topo,
                        vk::PrimitiveTopology::LINE_STRIP
                            | vk::PrimitiveTopology::TRIANGLE_STRIP
                            | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
                            | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
                    );
                if self.emitted_primitive_restart != Some(effective_restart) {
                    // SAFETY: Vulkan 1.3 core `cmd_set_primitive_restart_enable` is enabled.
                    unsafe { raw.cmd_set_primitive_restart_enable(cmd, effective_restart) };
                    self.emitted_primitive_restart = Some(effective_restart);
                }
            }
        }

        // 8. Index buffer (unless overridden by QUADLIST expanded index buffer).
        if !skip_index_bind
            && !entry.is_mesh
            && let Some(ib) = self.index_buffer
            && !ib.va.is_null()
        {
            let max_ib_bytes = if ib.size_bytes > 0 {
                u64::from(ib.size_bytes)
            } else {
                u64::MAX
            };
            let (buf, offset, _, avail) = resources
                .resolve_va_bounded(ib.va, max_ib_bytes)
                .ok_or(ReplayError::UnresolvableVa(ib.va))?;
            let (idx_ty, elem_size) = match ib.format {
                IndexFormat::U16 => (vk::IndexType::UINT16, 2u64),
                IndexFormat::U32 => (vk::IndexType::UINT32, 4u64),
            };
            let bound_size = if ib.size_bytes > 0 {
                u64::from(ib.size_bytes).min(avail) & !(elem_size - 1)
            } else {
                vk::WHOLE_SIZE
            };
            if self.emitted_index_buffer != Some((buf, offset, bound_size, idx_ty)) {
                if let Some(ref m5) = device.extensions().maintenance5
                    && bound_size != 0
                {
                    // SAFETY: `VK_KHR_maintenance5` is enabled on `device`; `bound_size` is either
                    // `VK_WHOLE_SIZE` or a non-zero multiple of `elem_size` within buffer bounds.
                    unsafe { m5.cmd_bind_index_buffer2(cmd, buf, offset, bound_size, idx_ty) };
                } else {
                    // SAFETY: `buf` is a live index buffer and `offset` is aligned to `idx_ty`.
                    unsafe { raw.cmd_bind_index_buffer(cmd, buf, offset, idx_ty) };
                }
                self.emitted_index_buffer = Some((buf, offset, bound_size, idx_ty));
            }
        }

        // 9. Vertex buffers (dirty slots, dynamic-stride transitions, and zero-page binding for
        //    PSO-declared unbound/null VB slots per `VUID-vkCmdDraw-None-04007`).
        if !entry.is_mesh {
            let zero_vb = resources.zero_page_buffer().or(fallback_zero_vb);
            for (slot, maybe_vb) in self.vertex_buffers.iter().enumerate() {
                if skip_vb0_bind && slot == 0 {
                    continue;
                }
                let slot_bit = 1u32 << slot;
                if let Some(vb) = *maybe_vb
                    && !vb.va.is_null()
                {
                    let needs_bind = (self.emitted_vb_dirty_mask & slot_bit) != 0
                        || (self.emitted_vb_zero_mask & slot_bit) != 0
                        || self.emitted_vb_dynamic_stride[slot]
                            != Some(entry.dynamic_vertex_stride);
                    if needs_bind {
                        let max_vb_bytes = if vb.size_bytes > 0 {
                            u64::from(vb.size_bytes)
                        } else {
                            u64::MAX
                        };
                        let (buf, offset, _, avail) = resources
                            .resolve_va_bounded(vb.va, max_vb_bytes)
                            .ok_or(ReplayError::UnresolvableVa(vb.va))?;
                        let stride = u64::from(vb.stride_bytes);
                        let size = u64::from(vb.size_bytes).min(avail);
                        // SAFETY: `buf` is live; pass `pStrides` whenever the bound PSO declared
                        // `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE` (including `stride == 0`
                        // for constant/instanced attributes per `VUID-vkCmdDraw-None-08608`).
                        unsafe {
                            if caps.extended_dynamic_state && entry.dynamic_vertex_stride {
                                let sizes_arr = [size];
                                let strides_arr = [stride];
                                let sizes_opt = if size > 0 { Some(&sizes_arr[..]) } else { None };
                                raw.cmd_bind_vertex_buffers2(
                                    cmd,
                                    slot as u32,
                                    &[buf],
                                    &[offset],
                                    sizes_opt,
                                    Some(&strides_arr[..]),
                                );
                            } else {
                                raw.cmd_bind_vertex_buffers(cmd, slot as u32, &[buf], &[offset]);
                            }
                        }
                        self.emitted_vb_dynamic_stride[slot] = Some(entry.dynamic_vertex_stride);
                        self.emitted_vb_zero_mask &= !slot_bit;
                    }
                    self.emitted_vb_dirty_mask &= !slot_bit;
                } else if (entry.vertex_binding_mask & slot_bit) != 0 {
                    if let Some(zero_buf) = zero_vb {
                        let needs_zero_bind = (self.emitted_vb_zero_mask & slot_bit) == 0
                            || self.emitted_vb_dynamic_stride[slot]
                                != Some(entry.dynamic_vertex_stride);
                        if needs_zero_bind {
                            // SAFETY: `zero_buf` is a live zero-initialized `VERTEX_BUFFER`;
                            // binding with offset 0 and stride 0 satisfies `VUID-04007`.
                            unsafe {
                                if caps.extended_dynamic_state && entry.dynamic_vertex_stride {
                                    let strides_arr = [0u64];
                                    raw.cmd_bind_vertex_buffers2(
                                        cmd,
                                        slot as u32,
                                        &[zero_buf],
                                        &[0],
                                        None,
                                        Some(&strides_arr[..]),
                                    );
                                } else {
                                    raw.cmd_bind_vertex_buffers(
                                        cmd,
                                        slot as u32,
                                        &[zero_buf],
                                        &[0],
                                    );
                                }
                            }
                            self.emitted_vb_zero_mask |= slot_bit;
                            self.emitted_vb_dynamic_stride[slot] =
                                Some(entry.dynamic_vertex_stride);
                        }
                    }
                    self.emitted_vb_dirty_mask &= !slot_bit;
                } else {
                    self.emitted_vb_dirty_mask &= !slot_bit;
                }
            }
        }

        Ok(entry)
    }

    /// Flushes dirty compute pipeline, descriptor-set, and push-constant/tail-UBO state onto `cmd`.
    ///
    /// # Safety
    /// `cmd` must be recording outside any dynamic rendering scope.
    pub unsafe fn flush_compute(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch: &mut EmitScratch,
        tail_ubo_ring: Option<&mut TailUboRing>,
    ) -> Result<ReplayPipelineEntry, ReplayError> {
        let pso_id = self.compute_pso_id.ok_or_else(|| {
            ReplayError::InvalidArgument("dispatch without compute pipeline".into())
        })?;
        let entry = resources
            .pipeline(pso_id)
            .ok_or(ReplayError::MissingPipeline(pso_id))?;
        let raw = device.raw();

        if self.emitted_cmp_pipeline != Some(entry.base) {
            // SAFETY: `cmd` is recording and `entry.base` is a live compute pipeline.
            unsafe {
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, entry.base);
            }
            self.emitted_cmp_pipeline = Some(entry.base);
            self.stats.pipeline_binds += 1;
        } else {
            self.stats.pipeline_elided += 1;
        }

        if let Some(set0) = resources.set0_descriptor_set
            && self.emitted_cmp_set0 != Some((entry.layout, set0))
        {
            // SAFETY: `set0` matches Set 0 of `entry.layout`.
            unsafe {
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    entry.layout,
                    0,
                    &[set0],
                    &[],
                );
            }
            self.emitted_cmp_set0 = Some((entry.layout, set0));
        }

        let code_base = if entry.code_base != 0 {
            entry.code_base
        } else {
            resources.code_base
        };
        let tail = TailUboData {
            heap_base: resources.heap_base,
            code_base,
            mesh_out_va: self.mesh_out_va,
            user_pixel_mask: u32::from(self.quad_mask),
            flags: self.runtime_flags,
        };
        // SAFETY: `cmd` is recording outside dynamic rendering.
        unsafe {
            self.flush_root_and_tail(
                raw,
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                &entry,
                tail,
                scratch,
                tail_ubo_ring,
            )?;
        }

        Ok(entry)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn flush_root_and_tail(
        &mut self,
        raw: &ash::Device,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        entry: &ReplayPipelineEntry,
        tail: TailUboData,
        scratch: &mut EmitScratch,
        tail_ubo_ring: Option<&mut TailUboRing>,
    ) -> Result<(), ReplayError> {
        let is_gfx = bind_point == vk::PipelineBindPoint::GRAPHICS;
        let pc_key = (
            entry.layout,
            entry.push_constant_stages,
            entry.push_constant_bytes,
            tail.heap_base,
            tail.code_base,
        );
        let prev_pc_key = if is_gfx {
            self.emitted_gfx_pc_key
        } else {
            self.emitted_cmp_pc_key
        };

        if prev_pc_key != Some(pc_key) && entry.push_constant_bytes > 0 {
            let src = if is_gfx {
                &self.gfx_root
            } else {
                &self.cmp_root
            };
            scratch.push_constants[..USER_ROOT_DWORDS].copy_from_slice(src);
            scratch.push_constants[32] = tail.heap_base as u32;
            scratch.push_constants[33] = (tail.heap_base >> 32) as u32;
            scratch.push_constants[34] = tail.code_base as u32;
            scratch.push_constants[35] = (tail.code_base >> 32) as u32;
            scratch.push_constants[36] = tail.mesh_out_va as u32;
            scratch.push_constants[37] = (tail.mesh_out_va >> 32) as u32;
            // Offset 152 (dword 38): `user_pixel_mask` on Full160 tier!
            debug_assert_eq!(FULL_PC_USER_PIXEL_MASK_OFFSET, 38 * 4);
            scratch.push_constants[38] = tail.user_pixel_mask;
            scratch.push_constants[39] = tail.flags;

            let max_tier_bytes = match self.layout_tier {
                PipelineLayoutTier::Full160 => PUSH_CONSTANT_BYTES_FULL,
                PipelineLayoutTier::TailUbo128 { .. } => PUSH_CONSTANT_BYTES_TAIL_UBO,
            };
            let push_bytes = entry.push_constant_bytes.min(max_tier_bytes) as usize;
            if push_bytes > 0 {
                // SAFETY: `entry.layout`, `entry.push_constant_stages`, and `push_bytes` match
                // the pipeline layout's push-constant range.
                unsafe {
                    raw.cmd_push_constants(
                        cmd,
                        entry.layout,
                        entry.push_constant_stages,
                        0,
                        scratch.push_constant_bytes(push_bytes),
                    );
                }
                self.stats.push_constant_updates += 1;
                // Push-constant storage is shared across `VERTEX | FRAGMENT | COMPUTE` on
                // `UnifiedPipelineLayout`, so writing for one bind point clobbers the opposite
                // bind point's `code_base` and root dwords on interleaved Draw/Dispatch.
                if is_gfx {
                    self.emitted_gfx_pc_key = Some(pc_key);
                    self.emitted_cmp_pc_key = None;
                } else {
                    self.emitted_cmp_pc_key = Some(pc_key);
                    self.emitted_gfx_pc_key = None;
                }
            } else if is_gfx {
                self.emitted_gfx_pc_key = Some(pc_key);
            } else {
                self.emitted_cmp_pc_key = Some(pc_key);
            }
        }

        // On `TailUbo128`, bind Set 1 Binding 0 dynamic UBO whenever tail words (including
        // `user_pixel_mask` at offset 24) or pipeline layout changed.
        if matches!(self.layout_tier, PipelineLayoutTier::TailUbo128 { .. })
            && let Some(ring) = tail_ubo_ring
        {
            let emitted_tail = if is_gfx {
                &mut self.emitted_gfx_tail
            } else {
                &mut self.emitted_cmp_tail
            };
            if *emitted_tail != Some((entry.layout, tail)) {
                let dyn_offset = ring.push(tail)?;
                let set1 = ring.descriptor_set();
                // SAFETY: `set1` matches Set 1 Binding 0 (`UNIFORM_BUFFER_DYNAMIC`) of
                // `entry.layout`, and `dyn_offset` is aligned to `minUniformBufferOffsetAlignment`.
                unsafe {
                    raw.cmd_bind_descriptor_sets(
                        cmd,
                        bind_point,
                        entry.layout,
                        1,
                        &[set1],
                        &[dyn_offset],
                    );
                }
                *emitted_tail = Some((entry.layout, tail));
                self.stats.tail_ubo_updates += 1;
            }
        }

        Ok(())
    }

}

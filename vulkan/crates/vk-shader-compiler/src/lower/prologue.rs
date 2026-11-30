//! Stage entry prologues (`emit_entry_prologue`) for Compute, Mesh, Fragment, Vertex, and Geometry.

use vk_spv_ir::{InstFlags, MemoryAccess, Op, ShaderStage, WaveSize};

use super::{LowerCtx, NUM_SGPRS, gs_io, ps_io};

impl<'a> LowerCtx<'a> {
    pub(super) fn emit_entry_prologue(&mut self) {
        let c0 = self.b.const_u32(0);
        let c_false = self.b.const_bool(false);
        self.b.store(self.vcc_lo_var, c0, MemoryAccess::NONE);
        self.b.store(self.vcc_hi_var, c0, MemoryAccess::NONE);
        self.b.store(self.scc_var, c_false, MemoryAccess::NONE);
        self.b.store(self.m0_var, c0, MemoryAccess::NONE);
        self.vcc_lo_ssa = Some(c0);
        self.vcc_hi_ssa = Some(c0);
        self.scc_ssa = Some(c_false);
        self.m0_ssa = Some(c0);

        // Fragment OMSetSampleMaskX demote prologue (before active init so IsHelperInvocationEXT sees demote).
        if self.key.stage == ShaderStage::Fragment && self.key.sample_mask_demote {
            self.abi.emit_sample_mask_demote_prologue(&mut self.b);
        }

        // Initialize %active: Fragment with `s_wqm` uses `!is_helper`; otherwise `true`.
        let init_active = if self.key.stage == ShaderStage::Fragment && self.cfg.has_wqm {
            let is_helper = self.wave_state.load_is_helper(&mut self.b);
            let bool_ty = self.b.ty_bool();
            self.b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_helper))
        } else {
            self.b.const_bool(true)
        };
        self.write_active(init_active);

        let pc_init_count = usize::from(self.cfg.max_sgpr).min(32);
        match self.key.stage {
            ShaderStage::Mesh => self.emit_mesh_entry(pc_init_count, c0),
            ShaderStage::Compute => self.emit_compute_entry(pc_init_count, c0),
            ShaderStage::Fragment => {
                for r in 0..pc_init_count {
                    let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                    self.write_sgpr(r as u8, val);
                }
                ps_io::emit_ps_prologue(self);
            }
            ShaderStage::Vertex => self.emit_vertex_entry(pc_init_count),
            ShaderStage::Geometry => {
                for r in 0..pc_init_count {
                    let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                    self.write_sgpr(r as u8, val);
                }
                gs_io::emit_gs_prologue(self);
            }
        }
    }

    fn emit_mesh_entry(&mut self, pc_init_count: usize, c0: vk_spv_ir::ValueId) {
        self.abi.emit_mesh_prologue(&mut self.b);
        // Mesh ABI: s0..s7 <- pc[0..7] (skipping s3 = MERGED_WAVE_INFO),
        // s8..s15 <- 0, s16..s31 <- pc[8..23].
        for r in 0..pc_init_count {
            if r == 3 {
                continue;
            }
            let val = if r < 8 {
                self.abi.load_pc_dword(&mut self.b, r as u32)
            } else if r < 16 {
                c0
            } else {
                self.abi.load_pc_dword(&mut self.b, (r - 8) as u32)
            };
            self.write_sgpr(r as u8, val);
        }
        if let Some(lidx_var) = self.abi.local_invocation_index {
            let u32_ty = self.b.ty_u32();
            let lidx = self.b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
            self.write_vgpr_raw(0, lidx);

            // s3[27:24] = MERGED_WAVE_INFO wave ID (`LocalInvocationIndex / wave_lanes`).
            if self.cfg.max_sgpr > 3 {
                let w_shift = self
                    .b
                    .const_u32(if self.key.program_wave == WaveSize::Wave64 {
                        6
                    } else {
                        5
                    });
                let wave_id = self.b.shift_right_logical(lidx, w_shift);
                let c24 = self.b.const_u32(24);
                let mwi = self.b.shift_left(wave_id, c24);
                self.write_sgpr(3, mwi);
            }

            // v5 = g * NumThreads + lidx where g = wg.x + num_wg.x * (wg.y + num_wg.y * wg.z).
            if self.cfg.max_vgpr > 5
                && let (Some(wg_var), Some(nwg_var)) =
                    (self.abi.workgroup_id, self.abi.num_workgroups)
            {
                let v3u32_ty = self.b.ty_vec(u32_ty, 3);
                let wg = self.b.load(v3u32_ty, wg_var, MemoryAccess::NONE, InstFlags::NONE);
                let nwg = self.b.load(v3u32_ty, nwg_var, MemoryAccess::NONE, InstFlags::NONE);
                let wgx = self.b.composite_extract(u32_ty, wg, &[0]);
                let wgy = self.b.composite_extract(u32_ty, wg, &[1]);
                let wgz = self.b.composite_extract(u32_ty, wg, &[2]);
                let nwx = self.b.composite_extract(u32_ty, nwg, &[0]);
                let nwy = self.b.composite_extract(u32_ty, nwg, &[1]);
                let wyz = self.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(nwy, wgz));
                let y_yz = self.b.iadd(wgy, wyz);
                let xy = self.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(nwx, y_yz));
                let g = self.b.iadd(wgx, xy);
                let [tx, ty, tz] = self.abi.meta.num_threads;
                let nthreads = self
                    .b
                    .const_u32(tx.max(1).saturating_mul(ty.max(1)).saturating_mul(tz.max(1)));
                let g_base = self.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(g, nthreads));
                let v5 = self.b.iadd(g_base, lidx);
                self.write_vgpr_raw(5, v5);
            }
        }
    }

    fn emit_compute_entry(&mut self, pc_init_count: usize, c0: vk_spv_ir::ValueId) {
        let rsrc2 = self.abi.meta.compute_rsrc2.unwrap_or(0);
        let has_sys_sgpr = (rsrc2 & 0x0780) != 0;
        let has_user_field = ((rsrc2 >> 1) & 0x1F) != 0;
        let user_cnt = if has_sys_sgpr || has_user_field {
            usize::from(self.abi.meta.user_sgprs).min(pc_init_count)
        } else {
            pc_init_count
        };
        for r in 0..user_cnt {
            let val = self.abi.load_pc_dword(&mut self.b, r as u32);
            self.write_sgpr(r as u8, val);
        }
        if has_sys_sgpr {
            let mut next_s = usize::from(self.abi.meta.user_sgprs);
            if (rsrc2 & 0x380) != 0
                && next_s < usize::from(self.cfg.max_sgpr)
                && let Some(wg_var) = self.abi.workgroup_id
            {
                let u32_ty = self.b.ty_u32();
                let v3u32_ty = self.b.ty_vec(u32_ty, 3);
                let wg = self.b.load(v3u32_ty, wg_var, MemoryAccess::NONE, InstFlags::NONE);
                for (bit, comp) in [(7u32, 0u32), (8, 1), (9, 2)] {
                    if ((rsrc2 >> bit) & 1) != 0 {
                        if next_s < usize::from(self.cfg.max_sgpr) && next_s < NUM_SGPRS {
                            let c = self.b.composite_extract(u32_ty, wg, &[comp]);
                            self.write_sgpr(next_s as u8, c);
                        }
                        next_s += 1;
                    }
                }
            } else {
                next_s += ((rsrc2 >> 7) & 0x7).count_ones() as usize;
            }
            // TG_SIZE_EN (RSRC2 bit 10): [5:0]=num_waves, [11:6]=wave_id, [24:20]=wave_id, [31]=first_wave.
            if ((rsrc2 >> 10) & 1) != 0
                && next_s < usize::from(self.cfg.max_sgpr)
                && next_s < NUM_SGPRS
                && let Some(lidx_var) = self.abi.local_invocation_index
            {
                let u32_ty = self.b.ty_u32();
                let lidx = self.b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
                let w_lanes = self.key.program_wave.lanes();
                let w_shift = self.b.const_u32(if w_lanes == 64 { 6 } else { 5 });
                let wave_id = self.b.shift_right_logical(lidx, w_shift);
                let [tx, ty, tz] = self.abi.meta.num_threads;
                let total_t = tx.max(1).saturating_mul(ty.max(1)).saturating_mul(tz.max(1));
                let num_waves = self.b.const_u32(total_t.div_ceil(w_lanes) & 0x3F);
                let c6 = self.b.const_u32(6);
                let c20 = self.b.const_u32(20);
                let m6 = self.b.const_u32(0x3F);
                let m5 = self.b.const_u32(0x1F);
                let wave_lo_masked = self.b.bitwise_and(wave_id, m6);
                let wave_hi_masked = self.b.bitwise_and(wave_id, m5);
                let w_lo = self.b.shift_left(wave_lo_masked, c6);
                let w_hi = self.b.shift_left(wave_hi_masked, c20);
                let is_first = self.b.iequal(wave_id, c0);
                let c_msb = self.b.const_u32(0x8000_0000);
                let first_bit = self.b.select(is_first, c_msb, c0);
                let v0 = self.b.bitwise_or(num_waves, w_lo);
                let v1 = self.b.bitwise_or(v0, w_hi);
                let tg_size = self.b.bitwise_or(v1, first_bit);
                self.write_sgpr(next_s as u8, tg_size);
            }
        }
        if let Some(lid_var) = self.abi.local_invocation_id {
            let u32_ty = self.b.ty_u32();
            let v3u32_ty = self.b.ty_vec(u32_ty, 3);
            let lid = self.b.load(v3u32_ty, lid_var, MemoryAccess::NONE, InstFlags::NONE);
            let lx = self.b.composite_extract(u32_ty, lid, &[0]);
            let ly = self.b.composite_extract(u32_ty, lid, &[1]);
            let lz = self.b.composite_extract(u32_ty, lid, &[2]);
            self.write_vgpr_raw(0, lx);
            if self.cfg.max_vgpr > 1 || self.abi.meta.num_threads[1] > 1 {
                self.write_vgpr_raw(1, ly);
            }
            if self.cfg.max_vgpr > 2 || self.abi.meta.num_threads[2] > 1 {
                self.write_vgpr_raw(2, lz);
            }
        }
    }

    fn emit_vertex_entry(&mut self, pc_init_count: usize) {
        let u32_ty = self.b.ty_u32();
        let i32_ty = self.b.ty_i32();
        if self.abi.meta.inline_vb_table_abi {
            // Xbox native pipeline-library VS ABI:
            //   s[0:1] = 64-bit guest-relative VA of vertex-buffer V# table (16 B/slot)
            //   s2     = BaseVertex (first_vertex)
            //   s3     = BaseInstance (first_instance)
            //   s4..   = user root constants / descriptor pointers from push constants
            let (vb_lo, vb_hi) = self.abi.load_mesh_out_va_pair(&mut self.b);
            if pc_init_count > 0 {
                self.write_sgpr(0, vb_lo);
            }
            if pc_init_count > 1 {
                self.write_sgpr(1, vb_hi);
            }
            if pc_init_count > 2 {
                let bv = if let Some(bv_var) = self.abi.base_vertex {
                    let v = self.b.load(i32_ty, bv_var, MemoryAccess::NONE, InstFlags::NONE);
                    self.b.bitcast(u32_ty, v)
                } else {
                    self.b.const_u32(0)
                };
                self.write_sgpr(2, bv);
            }
            if pc_init_count > 3 {
                let bi = if let Some(bi_var) = self.abi.base_instance {
                    let v = self.b.load(i32_ty, bi_var, MemoryAccess::NONE, InstFlags::NONE);
                    self.b.bitcast(u32_ty, v)
                } else {
                    self.b.const_u32(0)
                };
                self.write_sgpr(3, bi);
            }
            for r in 4..pc_init_count {
                let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                self.write_sgpr(r as u8, val);
            }
        } else {
            for r in 0..pc_init_count {
                let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                self.write_sgpr(r as u8, val);
            }
        }
        if let (Some(vi), Some(bv)) = (self.abi.vertex_index, self.abi.base_vertex) {
            let v_idx = self.b.load(i32_ty, vi, MemoryAccess::NONE, InstFlags::NONE);
            let b_vtx = self.b.load(i32_ty, bv, MemoryAccess::NONE, InstFlags::NONE);
            let rel = self.b.isub(v_idx, b_vtx);
            let rel_u = self.b.bitcast(u32_ty, rel);
            self.write_vgpr_raw(0, rel_u);
        }
        if let (Some(ii), Some(bi)) = (self.abi.instance_index, self.abi.base_instance) {
            let i_idx = self.b.load(i32_ty, ii, MemoryAccess::NONE, InstFlags::NONE);
            let b_inst = self.b.load(i32_ty, bi, MemoryAccess::NONE, InstFlags::NONE);
            let rel = self.b.isub(i_idx, b_inst);
            let rel_u = self.b.bitcast(u32_ty, rel);
            if self.cfg.max_vgpr > 3 {
                self.write_vgpr_raw(3, rel_u);
            }
        }
    }
}

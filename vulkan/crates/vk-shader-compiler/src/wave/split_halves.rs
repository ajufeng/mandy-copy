//! Isolated `WaveLoweringMode::SplitHalves` wave lowering.
//!
//! Handles two capability-driven split-half configurations cleanly:
//! 1. **Wave32 program on 64-wide physical subgroup (`S > W`)**: partitions one 64-lane
//!    subgroup into two 32-lane logical halves (`lane = sgl & 31`, `half_base = sgl & 32`),
//!    extracting the half's 32-bit ballot word and masking shuffles to `half_base | (src & 31)`.
//! 2. **Wave64 compute/mesh program split into two 32-lane halves**: each 32-lane subgroup
//!    computes its 32-bit ballot/value and exchanges across the sibling half via `Workgroup`
//!    scratch + `OpControlBarrier`.
//!
//! In BOTH cases, `desc_uniform` returns `needs_non_uniform = true` so callers decorate dynamic
//! bindless descriptor indices with `OpDecorate %id NonUniform`.

use vk_rdna_decode::DsSwizzleMode;
use vk_spv_ir::{
    InstFlags, IrBuilder, MemoryAccess, MemorySemantics, Op, Scope, SelectionControl, ShaderStage,
    StorageClass, ValueId, WaveSize,
};

use super::{
    ExecMaskOp, LaneMask, WaveOps, WaveState, combine_mask_word, compute_dpp16_src_lane,
    compute_dpp8_src_lane, compute_swizzle_src_lane, emit_quad_local_swizzle,
    emit_subgroup_bpermute32, emit_subgroup_first_running_lane, emit_subgroup_permute32,
    extract_lane_bit, find_lsb_mask,
};

#[derive(Clone, Copy, Debug)]
pub struct SplitHalvesWave;

impl SplitHalvesWave {
    #[inline]
    fn is_wave64_workgroup_halves(st: &WaveState) -> bool {
        st.program_wave == WaveSize::Wave64 && st.xbuf_var.is_some()
    }

    fn xbuf_exchange(
        &self,
        b: &mut IrBuilder,
        st: &WaveState,
        val: ValueId,
        src_lane: ValueId,
    ) -> ValueId {
        let xbuf = st
            .xbuf_var
            .expect("SplitHalves Wave64 requires Workgroup x_buf");
        let u32_ty = b.ty_u32();
        let wg_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);

        let lidx = st.load_local_invocation_index(b);
        let c_not63 = b.const_u32(!63u32);
        let c63 = b.const_u32(63);
        let wave_base = b.bitwise_and(lidx, c_not63);
        let own_ptr = b.access_chain(wg_ptr_ty, xbuf, &[lidx], InstFlags::NONE);
        b.store(own_ptr, val, MemoryAccess::NONE);
        b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );

        let lane64 = b.bitwise_and(src_lane, c63);
        let target_idx = b.bitwise_or(wave_base, lane64);
        let c_wg = b.const_u32(st.wg_threads);
        let in_wg = b.uless_than(target_idx, c_wg);
        let hdr_blk = b.current_block();
        let ok_blk = b.create_block(Some("sh_xbuf_ok"));
        let end_blk = b.create_block(Some("sh_xbuf_end"));
        b.selection_merge(end_blk, SelectionControl::None);
        b.branch_cond(in_wg, ok_blk, end_blk);

        b.switch_to_block(ok_blk);
        let src_ptr = b.access_chain(wg_ptr_ty, xbuf, &[target_idx], InstFlags::NONE);
        let val_loaded = b.load(u32_ty, src_ptr, MemoryAccess::NONE, InstFlags::NONE);
        b.branch(end_blk);

        b.switch_to_block(end_blk);
        let c0 = b.const_u32(0);
        let loaded = b.phi(u32_ty, &[(val_loaded, ok_blk), (c0, hdr_blk)]);
        b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );
        loaded
    }
}

impl WaveOps for SplitHalvesWave {
    fn lane_id(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId {
        if Self::is_wave64_workgroup_halves(st) {
            let lidx = st.load_local_invocation_index(b);
            let c63 = b.const_u32(63);
            b.bitwise_and(lidx, c63)
        } else {
            let sgl = st.load_subgroup_local_id(b);
            let c31 = b.const_u32(31);
            b.bitwise_and(sgl, c31)
        }
    }

    fn active_exec_mask(&self, b: &mut IrBuilder, st: &mut WaveState, active: ValueId) -> LaneMask {
        self.ballot(b, st, active)
    }

    fn ballot(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> LaneMask {
        let u32_ty = b.ty_u32();
        let v4u32_ty = b.ty_vec(u32_ty, 4);
        let raw = b.emit_val(
            v4u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallot {
                scope: Scope::Subgroup,
                pred,
            },
        );
        let w0 = b.composite_extract(u32_ty, raw, &[0]);

        if Self::is_wave64_workgroup_halves(st) {
            let xbuf = st
                .xbuf_var
                .expect("SplitHalves Wave64 requires Workgroup x_buf");
            let wg_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);
            let lidx = st.load_local_invocation_index(b);
            let c0 = b.const_u32(0);
            let c1 = b.const_u32(1);
            let c5 = b.const_u32(5);
            let c6 = b.const_u32(6);
            let c31 = b.const_u32(31);
            let c32 = b.const_u32(32);
            let wave_idx = b.shift_right_logical(lidx, c6);
            let wave_base = b.shift_left(wave_idx, c6);
            let lidx_sh5 = b.shift_right_logical(lidx, c5);
            let half = b.bitwise_and(lidx_sh5, c1);
            let slot_base = b.shift_left(wave_idx, c1);
            let my_slot = b.bitwise_or(slot_base, half);

            // Guard store to lane 0 of each 32-lane half to prevent Workgroup write-write races.
            let in_half_lane = b.bitwise_and(lidx, c31);
            let is_half_leader = b.iequal(in_half_lane, c0);
            let wr_blk = b.create_block(Some("sh_bal_wr"));
            let wr_end = b.create_block(Some("sh_bal_wrend"));
            b.selection_merge(wr_end, SelectionControl::None);
            b.branch_cond(is_half_leader, wr_blk, wr_end);

            b.switch_to_block(wr_blk);
            let p_my = b.access_chain(wg_ptr_ty, xbuf, &[my_slot], InstFlags::NONE);
            b.store(p_my, w0, MemoryAccess::NONE);
            b.branch(wr_end);

            b.switch_to_block(wr_end);
            b.control_barrier(
                Scope::Workgroup,
                Scope::Workgroup,
                MemorySemantics::WORKGROUP_GLSL450,
            );

            let p_lo = b.access_chain(wg_ptr_ty, xbuf, &[slot_base], InstFlags::NONE);
            let lo = b.load(u32_ty, p_lo, MemoryAccess::NONE, InstFlags::NONE);

            // Partial-wave guard: if the upper half has no threads (`wave_base + 32 >= wg_threads`),
            // return 0 instead of reading an uninitialized `xbuf` slot.
            let hi_start = b.iadd(wave_base, c32);
            let c_wg = b.const_u32(st.wg_threads);
            let hi_exists = b.uless_than(hi_start, c_wg);
            let hi_hdr = b.current_block();
            let hi_ok = b.create_block(Some("sh_bal_hiok"));
            let hi_end = b.create_block(Some("sh_bal_hiend"));
            b.selection_merge(hi_end, SelectionControl::None);
            b.branch_cond(hi_exists, hi_ok, hi_end);

            b.switch_to_block(hi_ok);
            let slot_hi = b.bitwise_or(slot_base, c1);
            let p_hi = b.access_chain(wg_ptr_ty, xbuf, &[slot_hi], InstFlags::NONE);
            let hi_loaded = b.load(u32_ty, p_hi, MemoryAccess::NONE, InstFlags::NONE);
            b.branch(hi_end);

            b.switch_to_block(hi_end);
            let hi = b.phi(u32_ty, &[(hi_loaded, hi_ok), (c0, hi_hdr)]);
            b.control_barrier(
                Scope::Workgroup,
                Scope::Workgroup,
                MemorySemantics::WORKGROUP_GLSL450,
            );
            LaneMask { lo, hi: Some(hi) }
        } else {
            let w1 = b.composite_extract(u32_ty, raw, &[1]);
            let sgl = st.load_subgroup_local_id(b);
            let c32 = b.const_u32(32);
            let is_lo_half = b.uless_than(sgl, c32);
            let lo = b.select(is_lo_half, w0, w1);
            LaneMask { lo, hi: None }
        }
    }

    fn any(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> ValueId {
        let mask = self.ballot(b, st, pred);
        let c0 = b.const_u32(0);
        let combined = if let Some(hi) = mask.hi {
            b.bitwise_or(mask.lo, hi)
        } else {
            mask.lo
        };
        let bool_ty = b.ty_bool();
        b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(combined, c0))
    }

    fn readfirstlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> ValueId {
        let mask = self.ballot(b, st, active);
        let fallback = if Self::is_wave64_workgroup_halves(st) {
            let c0 = b.const_u32(0);
            let c_true = b.const_bool(true);
            let running = self.ballot(b, st, c_true);
            find_lsb_mask(b, running, c0)
        } else {
            let c31 = b.const_u32(31);
            let phys_first = emit_subgroup_first_running_lane(b);
            b.bitwise_and(phys_first, c31)
        };
        let first = find_lsb_mask(b, mask, fallback);
        let shuf = self.readlane(b, st, val, first);

        if st.stage == ShaderStage::Fragment {
            let bool_ty = b.ty_bool();
            let c0 = b.const_u32(0);
            let combined = if let Some(hi) = mask.hi {
                b.bitwise_or(mask.lo, hi)
            } else {
                mask.lo
            };
            let any_act = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(combined, c0));
            let is_helper = st.load_is_helper(b);
            let no_act = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(any_act));
            let keep_own = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(is_helper, no_act));
            b.select(keep_own, val, shuf)
        } else {
            shuf
        }
    }

    fn readlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lane: ValueId,
    ) -> ValueId {
        if Self::is_wave64_workgroup_halves(st) {
            self.xbuf_exchange(b, st, val, lane)
        } else {
            let sgl = st.load_subgroup_local_id(b);
            let c32 = b.const_u32(32);
            let c31 = b.const_u32(31);
            let half_base = b.bitwise_and(sgl, c32);
            let lane32 = b.bitwise_and(lane, c31);
            let phys = b.bitwise_or(half_base, lane32);
            let present = super::helpers::subgroup_present_mask(b);
            let is_pres = extract_lane_bit(b, phys, present);
            let first_running = find_lsb_mask(b, present, sgl);
            let safe_phys = b.select(is_pres, phys, first_running);
            let val_ty = b.module().value_ty(val);
            b.emit_val(
                val_ty,
                InstFlags::NONE,
                Op::GroupNonUniformShuffle {
                    scope: Scope::Subgroup,
                    value: val,
                    id: safe_phys,
                },
            )
        }
    }

    fn permute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        dst_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        let own_phys = st.load_subgroup_local_id(b);
        let half_base = if Self::is_wave64_workgroup_halves(st) {
            // Each 32-lane half of Wave64 runs in its own 32-wide physical subgroup.
            b.const_u32(0)
        } else {
            let c32 = b.const_u32(32);
            b.bitwise_and(own_phys, c32)
        };
        emit_subgroup_permute32(b, val, dst_lane, active, own_phys, half_base)
    }

    fn bpermute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        src_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        let own_phys = st.load_subgroup_local_id(b);
        let half_base = if Self::is_wave64_workgroup_halves(st) {
            b.const_u32(0)
        } else {
            let c32 = b.const_u32(32);
            b.bitwise_and(own_phys, c32)
        };
        emit_subgroup_bpermute32(b, val, src_lane, active, own_phys, half_base)
    }

    fn ds_swizzle(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        mode: DsSwizzleMode,
        active: ValueId,
    ) -> ValueId {
        let c0 = b.const_u32(0);
        let src_val = b.select(active, val, c0);
        let lane = self.lane_id(b, st);
        if st.stage == ShaderStage::Fragment
            && let Some(quad_res) = emit_quad_local_swizzle(b, src_val, mode, lane)
        {
            return quad_res;
        }
        let src_lane = compute_swizzle_src_lane(b, lane, mode, true);
        if Self::is_wave64_workgroup_halves(st) {
            self.readlane(b, st, src_val, src_lane)
        } else {
            let sgl = st.load_subgroup_local_id(b);
            let c32 = b.const_u32(32);
            let c31 = b.const_u32(31);
            let half_base = b.bitwise_and(sgl, c32);
            let lane32 = b.bitwise_and(src_lane, c31);
            let phys = b.bitwise_or(half_base, lane32);
            let (shuf, is_pres) = super::helpers::safe_subgroup_shuffle(b, src_val, phys, sgl);
            b.select(is_pres, shuf, c0)
        }
    }

    fn dpp16(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
        active: ValueId,
    ) -> (ValueId, ValueId) {
        let bool_ty = b.ty_bool();
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let lane = self.lane_id(b, st);
        let (src_lane, in_range, mask_ok) =
            compute_dpp16_src_lane(b, lane, ctrl, row_mask, bank_mask);
        if Self::is_wave64_workgroup_halves(st) {
            let src_valid = if fi {
                in_range
            } else {
                let act_u32 = b.select(active, c1, c0);
                let src_act_u = self.readlane(b, st, act_u32, src_lane);
                let src_act = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(src_act_u, c0));
                b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_range, src_act))
            };
            let shuf = self.readlane(b, st, val, src_lane);
            let src0_val = b.select(src_valid, shuf, c0);
            let base_en = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, mask_ok));
            let write_en = if bound_ctrl {
                base_en
            } else {
                b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(base_en, src_valid))
            };
            return (src0_val, write_en);
        }

        // Wave32 running inside a 64-lane subgroup: mirror `NativeWave::dpp16` using physical
        // lane presence (`present_mask`) and half-local ballot so absent lanes never redirect to
        // lane 0 or poison the shuffle!
        let sgl = st.load_subgroup_local_id(b);
        let c32 = b.const_u32(32);
        let c31 = b.const_u32(31);
        let half_base = b.bitwise_and(sgl, c32);
        let lane32 = b.bitwise_and(src_lane, c31);
        let phys = b.bitwise_or(half_base, lane32);
        let src_ok = if fi {
            let present = super::helpers::subgroup_present_mask(b);
            let is_pres = extract_lane_bit(b, phys, present);
            b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_range, is_pres))
        } else {
            let act_bal = self.ballot(b, st, active);
            let src_act = extract_lane_bit(b, lane32, act_bal);
            b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_range, src_act))
        };
        let safe_phys = b.select(src_ok, phys, sgl);
        let val_ty = b.module().value_ty(val);
        let shuf = b.emit_val(
            val_ty,
            InstFlags::NONE,
            Op::GroupNonUniformShuffle {
                scope: Scope::Subgroup,
                value: val,
                id: safe_phys,
            },
        );
        let src0_val = b.select(src_ok, shuf, c0);
        let base_en = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, mask_ok));
        let write_en = if bound_ctrl {
            base_en
        } else {
            b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(base_en, src_ok))
        };
        (src0_val, write_en)
    }

    fn dpp8(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lanes: [u8; 8],
        fi: bool,
        active: ValueId,
    ) -> ValueId {
        let c0 = b.const_u32(0);
        let lane = self.lane_id(b, st);
        let src_lane = compute_dpp8_src_lane(b, lane, lanes);
        if Self::is_wave64_workgroup_halves(st) {
            let src_val = if fi { val } else { b.select(active, val, c0) };
            return self.readlane(b, st, src_val, src_lane);
        }
        let sgl = st.load_subgroup_local_id(b);
        let c32 = b.const_u32(32);
        let c31 = b.const_u32(31);
        let half_base = b.bitwise_and(sgl, c32);
        let lane32 = b.bitwise_and(src_lane, c31);
        let phys = b.bitwise_or(half_base, lane32);
        let src_ok = if fi {
            let present = super::helpers::subgroup_present_mask(b);
            extract_lane_bit(b, phys, present)
        } else {
            let act_bal = self.ballot(b, st, active);
            extract_lane_bit(b, lane32, act_bal)
        };
        let safe_phys = b.select(src_ok, phys, sgl);
        let val_ty = b.module().value_ty(val);
        let shuf = b.emit_val(
            val_ty,
            InstFlags::NONE,
            Op::GroupNonUniformShuffle {
                scope: Scope::Subgroup,
                value: val,
                id: safe_phys,
            },
        );
        b.select(src_ok, shuf, c0)
    }

    fn cmp_to_mask(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        pred: ValueId,
        active: ValueId,
    ) -> LaneMask {
        let bool_ty = b.ty_bool();
        let masked = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, pred));
        self.ballot(b, st, masked)
    }

    fn exec_save_and_mask(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        active: ValueId,
        rhs: LaneMask,
        op: ExecMaskOp,
    ) -> (LaneMask, ValueId) {
        let old = self.active_exec_mask(b, st, active);
        let new_lo = combine_mask_word(b, old.lo, rhs.lo, op);
        let new_hi = match (old.hi, rhs.hi) {
            (Some(oh), Some(rh)) => Some(combine_mask_word(b, oh, rh, op)),
            (Some(oh), None) => Some(oh),
            _ => None,
        };
        let new_mask = LaneMask {
            lo: new_lo,
            hi: new_hi,
        };
        let new_active = self.exec_restore(b, st, new_mask);
        (old, new_active)
    }

    fn exec_restore(&self, b: &mut IrBuilder, st: &mut WaveState, mask: LaneMask) -> ValueId {
        let lane = self.lane_id(b, st);
        extract_lane_bit(b, lane, mask)
    }

    fn desc_uniform(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> (ValueId, bool) {
        let uni = self.readfirstlane(b, st, val, active);
        (uni, true)
    }
}

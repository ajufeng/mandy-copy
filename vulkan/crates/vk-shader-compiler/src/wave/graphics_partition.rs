//! Isolated `WaveLoweringMode::GraphicsPartition` wave lowering.
//!
//! Used for VS/PS/GS graphics shaders when the physical subgroup width is smaller than the
//! program wave width (`S < W`, e.g. Wave64 graphics partitioned into 32-lane subgroups).
//! Preserves exact `OpGroupNonUniformQuad*` fragment quad-local `ds_swizzle_b32` and safe
//! fragment helper-lane handling (`OpIsHelperInvocationEXT` when demote is active).

use vk_rdna_decode::DsSwizzleMode;
use vk_spv_ir::{InstFlags, IrBuilder, Op, Scope, ShaderStage, ValueId, WaveSize};

use super::{
    ExecMaskOp, LaneMask, WaveOps, WaveState, combine_mask_word, compute_dpp16_src_lane,
    compute_dpp8_src_lane, compute_swizzle_src_lane, emit_quad_local_swizzle,
    emit_subgroup_bpermute32, emit_subgroup_first_running_lane, emit_subgroup_permute32,
    extract_lane_bit,
};

#[derive(Clone, Copy, Debug)]
pub struct GraphicsPartitionWave;

impl WaveOps for GraphicsPartitionWave {
    fn lane_id(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId {
        let sgl = st.load_subgroup_local_id(b);
        let c31 = b.const_u32(31);
        b.bitwise_and(sgl, c31)
    }

    fn active_exec_mask(&self, b: &mut IrBuilder, st: &mut WaveState, active: ValueId) -> LaneMask {
        self.ballot(b, st, active)
    }

    fn ballot(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> LaneMask {
        let u32_ty = b.ty_u32();
        let v4u32_ty = b.ty_vec(u32_ty, 4);
        let bal = b.emit_val(
            v4u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallot {
                scope: Scope::Subgroup,
                pred,
            },
        );
        let lo = b.composite_extract(u32_ty, bal, &[0]);
        let hi = match st.program_wave {
            WaveSize::Wave32 => None,
            WaveSize::Wave64 => Some(b.const_u32(0)),
        };
        LaneMask { lo, hi }
    }

    fn any(&self, b: &mut IrBuilder, _st: &mut WaveState, pred: ValueId) -> ValueId {
        let bool_ty = b.ty_bool();
        b.emit_val(
            bool_ty,
            InstFlags::NONE,
            Op::GroupNonUniformAny {
                scope: Scope::Subgroup,
                pred,
            },
        )
    }

    fn readfirstlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        active: ValueId,
    ) -> ValueId {
        let bool_ty = b.ty_bool();
        let u32_ty = b.ty_u32();
        let v4u32_ty = b.ty_vec(u32_ty, 4);

        let bal = b.emit_val(
            v4u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallot {
                scope: Scope::Subgroup,
                pred: active,
            },
        );
        let any_act = b.emit_val(
            bool_ty,
            InstFlags::NONE,
            Op::GroupNonUniformAny {
                scope: Scope::Subgroup,
                pred: active,
            },
        );
        let lsb = b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallotFindLSB {
                scope: Scope::Subgroup,
                value: bal,
            },
        );
        let fallback = emit_subgroup_first_running_lane(b);
        let first = b.select(any_act, lsb, fallback);
        let val_ty = b.module().value_ty(val);
        let shuf = b.emit_val(
            val_ty,
            InstFlags::NONE,
            Op::GroupNonUniformShuffle {
                scope: Scope::Subgroup,
                value: val,
                id: first,
            },
        );

        if st.stage == ShaderStage::Fragment {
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
        let c31 = b.const_u32(31);
        let idx = b.bitwise_and(lane, c31);
        let own = st.load_subgroup_local_id(b);
        let present = super::helpers::subgroup_present_mask(b);
        let is_pres = extract_lane_bit(b, idx, present);
        let first_running = super::helpers::find_lsb_mask(b, present, own);
        let safe_idx = b.select(is_pres, idx, first_running);
        let val_ty = b.module().value_ty(val);
        b.emit_val(
            val_ty,
            InstFlags::NONE,
            Op::GroupNonUniformShuffle {
                scope: Scope::Subgroup,
                value: val,
                id: safe_idx,
            },
        )
    }

    fn permute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        dst_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        let own = st.load_subgroup_local_id(b);
        let c_not31 = b.const_u32(!31u32);
        let half_base = b.bitwise_and(own, c_not31);
        emit_subgroup_permute32(b, val, dst_lane, active, own, half_base)
    }

    fn bpermute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        src_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        let own = st.load_subgroup_local_id(b);
        let c_not31 = b.const_u32(!31u32);
        let half_base = b.bitwise_and(own, c_not31);
        emit_subgroup_bpermute32(b, val, src_lane, active, own, half_base)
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
        let src_lane = compute_swizzle_src_lane(b, lane, mode, false);
        let c31 = b.const_u32(31);
        let idx = b.bitwise_and(src_lane, c31);
        let own = st.load_subgroup_local_id(b);
        let (shuf, is_pres) = super::helpers::safe_subgroup_shuffle(b, src_val, idx, own);
        b.select(is_pres, shuf, c0)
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
        let lane = self.lane_id(b, st);
        let own = st.load_subgroup_local_id(b);
        let (src_lane, in_range, mask_ok) =
            compute_dpp16_src_lane(b, lane, ctrl, row_mask, bank_mask);
        let c31 = b.const_u32(31);
        let idx = b.bitwise_and(src_lane, c31);
        let src_ok = if fi {
            let present = super::helpers::subgroup_present_mask(b);
            extract_lane_bit(b, idx, present)
        } else {
            let act_bal = self.ballot(b, st, active);
            extract_lane_bit(b, idx, act_bal)
        };
        let src_valid = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_range, src_ok));
        let safe_idx = b.select(src_valid, idx, own);
        let val_ty = b.module().value_ty(val);
        let shuf = b.emit_val(
            val_ty,
            InstFlags::NONE,
            Op::GroupNonUniformShuffle {
                scope: Scope::Subgroup,
                value: val,
                id: safe_idx,
            },
        );
        let src0_val = b.select(src_valid, shuf, c0);
        let base_en = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, mask_ok));
        let write_en = if bound_ctrl {
            base_en
        } else {
            b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(base_en, src_valid))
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
        let own = st.load_subgroup_local_id(b);
        let src_lane = compute_dpp8_src_lane(b, lane, lanes);
        let c31 = b.const_u32(31);
        let idx = b.bitwise_and(src_lane, c31);
        let src_ok = if fi {
            let present = super::helpers::subgroup_present_mask(b);
            extract_lane_bit(b, idx, present)
        } else {
            let act_bal = self.ballot(b, st, active);
            extract_lane_bit(b, idx, act_bal)
        };
        let safe_idx = b.select(src_ok, idx, own);
        let val_ty = b.module().value_ty(val);
        let shuf = b.emit_val(
            val_ty,
            InstFlags::NONE,
            Op::GroupNonUniformShuffle {
                scope: Scope::Subgroup,
                value: val,
                id: safe_idx,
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
        extract_lane_bit(b, lane, LaneMask { lo: mask.lo, hi: None })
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

//! Isolated `WaveLoweringMode::Native` wave lowering (1:1 subgroup-to-wave lane mapping).
//!
//! Used whenever the stage subgroup size matches the program wave size (`S == W`, both Wave32
//! on 32-wide subgroups and Wave64 on 64-wide subgroups). Uses native `OpGroupNonUniform*`
//! and `OpGroupNonUniformQuad*` for fragment quad-local `ds_swizzle_b32`.

use vk_rdna_decode::DsSwizzleMode;
use vk_spv_ir::{
    ConstValue, InstFlags, IrBuilder, Op, Scope, ShaderStage, ValueDef, ValueId, WaveSize,
};

use super::{
    ExecMaskOp, LaneMask, WaveOps, WaveState, combine_mask_word, compute_dpp16_src_lane,
    compute_dpp8_src_lane, compute_swizzle_src_lane, emit_quad_local_swizzle,
    emit_subgroup_bpermute32, emit_subgroup_permute32, extract_lane_bit,
};

#[derive(Clone, Copy, Debug)]
pub struct NativeWave;

impl NativeWave {
    fn first_running_lane(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId {
        let bool_ty = b.ty_bool();
        let u32_ty = b.ty_u32();
        let v4u32_ty = b.ty_vec(u32_ty, 4);
        let c_true = b.const_bool(true);
        let bal_run = b.emit_val(
            v4u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallot {
                scope: Scope::Subgroup,
                pred: c_true,
            },
        );
        let lsb_run = b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallotFindLSB {
                scope: Scope::Subgroup,
                value: bal_run,
            },
        );
        if st.stage == ShaderStage::Fragment {
            let any_run = b.emit_val(
                bool_ty,
                InstFlags::NONE,
                Op::GroupNonUniformAny {
                    scope: Scope::Subgroup,
                    pred: c_true,
                },
            );
            let own = st.load_subgroup_local_id(b);
            b.select(any_run, lsb_run, own)
        } else {
            // Non-fragment stages have no helper invocations, so at least one physical lane is
            // always active when this instruction executes.
            lsb_run
        }
    }
}

impl WaveOps for NativeWave {
    fn lane_id(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId {
        st.load_subgroup_local_id(b)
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
            WaveSize::Wave64 => Some(b.composite_extract(u32_ty, bal, &[1])),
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
        if st.stage != ShaderStage::Fragment
            && matches!(b.module().value(active).def, ValueDef::Const(ConstValue::Bool(true)))
        {
            let val_ty = b.module().value_ty(val);
            return b.emit_val(
                val_ty,
                InstFlags::NONE,
                Op::GroupNonUniformBroadcastFirst {
                    scope: Scope::Subgroup,
                    value: val,
                },
            );
        }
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
        let fallback = self.first_running_lane(b, st);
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
        let mask = b.const_u32(st.program_wave.lanes() - 1);
        let idx = b.bitwise_and(lane, mask);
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
        let half_base = if st.program_wave == WaveSize::Wave64 {
            let c32 = b.const_u32(32);
            b.bitwise_and(own, c32)
        } else {
            b.const_u32(0)
        };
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
        let half_base = if st.program_wave == WaveSize::Wave64 {
            let c32 = b.const_u32(32);
            b.bitwise_and(own, c32)
        } else {
            b.const_u32(0)
        };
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
        // RDNA2 ISA: inactive *source* lanes contribute 0; inactive *destination* lanes preserve vdst
        // (enforced by caller's `write_op_u32`).
        let src_val = b.select(active, val, c0);
        let lane = st.load_subgroup_local_id(b);
        if st.stage == ShaderStage::Fragment
            && let Some(quad_res) = emit_quad_local_swizzle(b, src_val, mode, lane)
        {
            return quad_res;
        }
        let src_lane = compute_swizzle_src_lane(b, lane, mode, true);
        let mask = b.const_u32(st.program_wave.lanes() - 1);
        let idx = b.bitwise_and(src_lane, mask);
        let (shuf, is_pres) = super::helpers::safe_subgroup_shuffle(b, src_val, idx, lane);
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
        let lane = st.load_subgroup_local_id(b);
        let (src_lane, in_range, mask_ok) =
            compute_dpp16_src_lane(b, lane, ctrl, row_mask, bank_mask);
        let mask = b.const_u32(st.program_wave.lanes() - 1);
        let idx = b.bitwise_and(src_lane, mask);
        // Absent-lane safe: FI=1 checks present_bal (%true); FI=0 checks active ballot (which
        // is already false for unlaunched lanes).
        let src_ok = if fi {
            let present = super::helpers::subgroup_present_mask(b);
            extract_lane_bit(b, idx, present)
        } else {
            let act_bal = self.ballot(b, st, active);
            extract_lane_bit(b, idx, act_bal)
        };
        let src_valid = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_range, src_ok));
        let safe_idx = b.select(src_valid, idx, lane);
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
        let lane = st.load_subgroup_local_id(b);
        let src_lane = compute_dpp8_src_lane(b, lane, lanes);
        let mask = b.const_u32(st.program_wave.lanes() - 1);
        let idx = b.bitwise_and(src_lane, mask);
        let src_ok = if fi {
            let present = super::helpers::subgroup_present_mask(b);
            extract_lane_bit(b, idx, present)
        } else {
            let act_bal = self.ballot(b, st, active);
            extract_lane_bit(b, idx, act_bal)
        };
        let safe_idx = b.select(src_ok, idx, lane);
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
            // 32-bit `s_*_saveexec_b32` in Wave64 preserves `EXEC_HI` untouched.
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
        let lane = st.load_subgroup_local_id(b);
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
        (uni, false)
    }
}

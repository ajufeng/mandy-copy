//! Isolated `WaveLoweringMode::EmulatedXbuf` wave lowering.
//!
//! Full logical wave emulation (Wave64 or Wave32) over a `Workgroup` scratch buffer (`%x_buf`)
//! plus `OpControlBarrier` when physical subgroup width is smaller than the program wave or
//! unconstrained.
//!
//! **HARD INVARIANT:** Emits **ZERO** `OpGroupNonUniform*` instructions and **ZERO**
//! `SubgroupLocalInvocationId` reads (enforced by `vk-spv-ir::verify_module`).

use vk_rdna_decode::DsSwizzleMode;
use vk_spv_ir::{
    InstFlags, IrBuilder, LoopControl, MemoryAccess, MemorySemantics, Op, Scope, SelectionControl,
    StorageClass, ValueId, WaveSize,
};

use super::{
    ExecMaskOp, LaneMask, WaveOps, WaveState, combine_mask_word, compute_dpp16_src_lane,
    compute_dpp8_src_lane, compute_swizzle_src_lane, extract_lane_bit, find_lsb_mask,
};

#[derive(Clone, Copy, Debug)]
pub struct EmulatedXbufWave;

impl EmulatedXbufWave {
    fn wg_barrier(b: &mut IrBuilder) {
        b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );
    }

    fn wave_base_and_lane(b: &mut IrBuilder, st: &WaveState) -> (ValueId, ValueId, ValueId) {
        let lidx = st.load_local_invocation_index(b);
        let w = st.program_wave.lanes();
        let lane_mask = b.const_u32(w - 1);
        let base_mask = b.const_u32(!(w - 1));
        let lane = b.bitwise_and(lidx, lane_mask);
        let wave_base = b.bitwise_and(lidx, base_mask);
        (lidx, wave_base, lane)
    }

    fn reduce_ballot_32(
        b: &mut IrBuilder,
        xbuf: ValueId,
        start: ValueId,
        wg_threads: u32,
    ) -> ValueId {
        let u32_ty = b.ty_u32();
        let wg_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c32 = b.const_u32(32);
        let c_wg = b.const_u32(wg_threads);

        let cur_func = b.current_func();
        let (_, i_var) = b
            .module_mut()
            .add_local_var(cur_func, u32_ty, Some("xbuf_i".to_string()), Some(c0));
        let (_, acc_var) = b
            .module_mut()
            .add_local_var(cur_func, u32_ty, Some("xbuf_acc".to_string()), Some(c0));
        b.store(i_var, c0, MemoryAccess::NONE);
        b.store(acc_var, c0, MemoryAccess::NONE);

        let hdr_blk = b.create_block(Some("xbuf_bal_hdr"));
        let body_blk = b.create_block(Some("xbuf_bal_body"));
        let cont_blk = b.create_block(Some("xbuf_bal_cont"));
        let merge_blk = b.create_block(Some("xbuf_bal_merge"));
        b.branch(hdr_blk);

        b.switch_to_block(hdr_blk);
        let i_val = b.load(u32_ty, i_var, MemoryAccess::NONE, InstFlags::NONE);
        let cond = b.uless_than(i_val, c32);
        b.loop_merge(merge_blk, cont_blk, LoopControl::None);
        b.branch_cond(cond, body_blk, merge_blk);

        b.switch_to_block(body_blk);
        let idx = b.iadd(start, i_val);
        let in_wg = b.uless_than(idx, c_wg);
        let in_ok = b.create_block(Some("xbuf_bal_ok"));
        let in_end = b.create_block(Some("xbuf_bal_end"));
        b.selection_merge(in_end, SelectionControl::None);
        b.branch_cond(in_wg, in_ok, in_end);

        b.switch_to_block(in_ok);
        let ptr = b.access_chain(wg_ptr_ty, xbuf, &[idx], InstFlags::NONE);
        let loaded_bit = b.load(u32_ty, ptr, MemoryAccess::NONE, InstFlags::NONE);
        b.branch(in_end);

        b.switch_to_block(in_end);
        let bit = b.phi(u32_ty, &[(loaded_bit, in_ok), (c0, body_blk)]);
        let shifted = b.shift_left(bit, i_val);
        let old_acc = b.load(u32_ty, acc_var, MemoryAccess::NONE, InstFlags::NONE);
        let new_acc = b.bitwise_or(old_acc, shifted);
        b.store(acc_var, new_acc, MemoryAccess::NONE);
        b.branch(cont_blk);

        b.switch_to_block(cont_blk);
        let next_i = b.iadd(i_val, c1);
        b.store(i_var, next_i, MemoryAccess::NONE);
        b.branch(hdr_blk);

        b.switch_to_block(merge_blk);
        b.load(u32_ty, acc_var, MemoryAccess::NONE, InstFlags::NONE)
    }
}

impl WaveOps for EmulatedXbufWave {
    fn lane_id(&self, b: &mut IrBuilder, st: &mut WaveState) -> ValueId {
        let (_, _, lane) = Self::wave_base_and_lane(b, st);
        lane
    }

    fn active_exec_mask(&self, b: &mut IrBuilder, st: &mut WaveState, active: ValueId) -> LaneMask {
        self.ballot(b, st, active)
    }

    fn ballot(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> LaneMask {
        let xbuf = st.xbuf_var.expect("EmulatedXbuf requires Workgroup x_buf");
        let u32_ty = b.ty_u32();
        let wg_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);

        let (lidx, wave_base, _) = Self::wave_base_and_lane(b, st);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let bit_u32 = b.select(pred, c1, c0);
        let own_ptr = b.access_chain(wg_ptr_ty, xbuf, &[lidx], InstFlags::NONE);
        b.store(own_ptr, bit_u32, MemoryAccess::NONE);
        Self::wg_barrier(b);

        let lo = Self::reduce_ballot_32(b, xbuf, wave_base, st.wg_threads);
        let hi = match st.program_wave {
            WaveSize::Wave32 => None,
            WaveSize::Wave64 => {
                let c32 = b.const_u32(32);
                let hi_start = b.iadd(wave_base, c32);
                Some(Self::reduce_ballot_32(b, xbuf, hi_start, st.wg_threads))
            }
        };
        Self::wg_barrier(b);
        LaneMask { lo, hi }
    }

    fn any(&self, b: &mut IrBuilder, st: &mut WaveState, pred: ValueId) -> ValueId {
        let mask = self.ballot(b, st, pred);
        let combined = if let Some(hi) = mask.hi {
            b.bitwise_or(mask.lo, hi)
        } else {
            mask.lo
        };
        let bool_ty = b.ty_bool();
        let c0 = b.const_u32(0);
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
        let own = self.lane_id(b, st);
        let first = find_lsb_mask(b, mask, own);
        self.readlane(b, st, val, first)
    }

    fn readlane(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        lane: ValueId,
    ) -> ValueId {
        let xbuf = st.xbuf_var.expect("EmulatedXbuf requires Workgroup x_buf");
        let u32_ty = b.ty_u32();
        let wg_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);

        let (lidx, wave_base, _) = Self::wave_base_and_lane(b, st);
        let own_ptr = b.access_chain(wg_ptr_ty, xbuf, &[lidx], InstFlags::NONE);
        b.store(own_ptr, val, MemoryAccess::NONE);
        Self::wg_barrier(b);

        let c_mask = b.const_u32(st.program_wave.lanes() - 1);
        let masked = b.bitwise_and(lane, c_mask);
        let target = b.bitwise_or(wave_base, masked);
        let c_wg = b.const_u32(st.wg_threads);
        let in_wg = b.uless_than(target, c_wg);
        let hdr_blk = b.current_block();
        let ok_blk = b.create_block(Some("xbuf_rd_ok"));
        let end_blk = b.create_block(Some("xbuf_rd_end"));
        b.selection_merge(end_blk, SelectionControl::None);
        b.branch_cond(in_wg, ok_blk, end_blk);

        b.switch_to_block(ok_blk);
        let src_ptr = b.access_chain(wg_ptr_ty, xbuf, &[target], InstFlags::NONE);
        let loaded = b.load(u32_ty, src_ptr, MemoryAccess::NONE, InstFlags::NONE);
        b.branch(end_blk);

        b.switch_to_block(end_blk);
        let c0 = b.const_u32(0);
        let res = b.phi(u32_ty, &[(loaded, ok_blk), (c0, hdr_blk)]);
        Self::wg_barrier(b);
        res
    }

    fn permute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        dst_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        // Race-free 2-pass gather over `x_buf` (32-lane half-scoped, highest active source wins,
        // zero Workgroup write-write conflicts even when multiple lanes target the same dst_lane).
        let xbuf = st.xbuf_var.expect("EmulatedXbuf requires Workgroup x_buf");
        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let wg_ptr_ty = b.ty_ptr(StorageClass::Workgroup, u32_ty);

        let (lidx, wave_base, own) = Self::wave_base_and_lane(b, st);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c31 = b.const_u32(31);
        let c32 = b.const_u32(32);
        let c_wg = b.const_u32(st.wg_threads);
        let c_false = b.const_bool(false);

        let own_32 = b.bitwise_and(own, c31);
        let half_off = b.bitwise_and(own, c32);
        let half_base = b.bitwise_or(wave_base, half_off);
        let mine = b.iadd(own_32, c1);
        let dst_32 = b.bitwise_and(dst_lane, c31);
        let dst_p1 = b.iadd(dst_32, c1);
        let tp = b.select(active, dst_p1, c0);

        // Pass 1: publish active target + 1 (`0` = inactive).
        let own_ptr = b.access_chain(wg_ptr_ty, xbuf, &[lidx], InstFlags::NONE);
        b.store(own_ptr, tp, MemoryAccess::NONE);
        Self::wg_barrier(b);

        let cur_func = b.current_func();
        let (_, j_var) = b
            .module_mut()
            .add_local_var(cur_func, u32_ty, Some("xperm_j".to_string()), Some(c0));
        let (_, win_var) = b.module_mut().add_local_var(
            cur_func,
            u32_ty,
            Some("xperm_win".to_string()),
            Some(c0),
        );
        let (_, found_var) = b.module_mut().add_local_var(
            cur_func,
            bool_ty,
            Some("xperm_found".to_string()),
            Some(c_false),
        );
        b.store(j_var, c0, MemoryAccess::NONE);
        b.store(win_var, own_32, MemoryAccess::NONE);
        b.store(found_var, c_false, MemoryAccess::NONE);

        let hdr = b.create_block(Some("xperm_hdr"));
        let body = b.create_block(Some("xperm_body"));
        let cont = b.create_block(Some("xperm_cont"));
        let merge = b.create_block(Some("xperm_merge"));
        b.branch(hdr);

        b.switch_to_block(hdr);
        let j = b.load(u32_ty, j_var, MemoryAccess::NONE, InstFlags::NONE);
        let cond = b.uless_than(j, c32);
        b.loop_merge(merge, cont, LoopControl::None);
        b.branch_cond(cond, body, merge);

        b.switch_to_block(body);
        let slot = b.bitwise_or(half_base, j);
        let in_wg = b.uless_than(slot, c_wg);
        let ok_blk = b.create_block(Some("xperm_ok"));
        let end_blk = b.create_block(Some("xperm_end"));
        b.selection_merge(end_blk, SelectionControl::None);
        b.branch_cond(in_wg, ok_blk, end_blk);

        b.switch_to_block(ok_blk);
        let sp = b.access_chain(wg_ptr_ty, xbuf, &[slot], InstFlags::NONE);
        let tp_loaded = b.load(u32_ty, sp, MemoryAccess::NONE, InstFlags::NONE);
        b.branch(end_blk);

        b.switch_to_block(end_blk);
        let tp_j = b.phi(u32_ty, &[(tp_loaded, ok_blk), (c0, body)]);
        let hit = b.iequal(tp_j, mine);
        let cur_win = b.load(u32_ty, win_var, MemoryAccess::NONE, InstFlags::NONE);
        let new_win = b.select(hit, j, cur_win);
        b.store(win_var, new_win, MemoryAccess::NONE);
        let cur_found = b.load(bool_ty, found_var, MemoryAccess::NONE, InstFlags::NONE);
        let new_found = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(cur_found, hit));
        b.store(found_var, new_found, MemoryAccess::NONE);
        b.branch(cont);

        b.switch_to_block(cont);
        let next_j = b.iadd(j, c1);
        b.store(j_var, next_j, MemoryAccess::NONE);
        b.branch(hdr);

        b.switch_to_block(merge);
        Self::wg_barrier(b);

        // Pass 2: publish values and gather from winning source lane.
        let own_ptr2 = b.access_chain(wg_ptr_ty, xbuf, &[lidx], InstFlags::NONE);
        b.store(own_ptr2, val, MemoryAccess::NONE);
        Self::wg_barrier(b);

        let win = b.load(u32_ty, win_var, MemoryAccess::NONE, InstFlags::NONE);
        let found = b.load(bool_ty, found_var, MemoryAccess::NONE, InstFlags::NONE);
        let win_slot = b.bitwise_or(half_base, win);
        let win_in_wg = b.uless_than(win_slot, c_wg);
        let can_read = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(found, win_in_wg));
        let r_hdr = b.current_block();
        let r_ok = b.create_block(Some("xperm_rok"));
        let r_end = b.create_block(Some("xperm_rend"));
        b.selection_merge(r_end, SelectionControl::None);
        b.branch_cond(can_read, r_ok, r_end);

        b.switch_to_block(r_ok);
        let wp = b.access_chain(wg_ptr_ty, xbuf, &[win_slot], InstFlags::NONE);
        let wval = b.load(u32_ty, wp, MemoryAccess::NONE, InstFlags::NONE);
        b.branch(r_end);

        b.switch_to_block(r_end);
        let res = b.phi(u32_ty, &[(wval, r_ok), (c0, r_hdr)]);
        Self::wg_barrier(b);
        res
    }

    fn bpermute(
        &self,
        b: &mut IrBuilder,
        st: &mut WaveState,
        val: ValueId,
        src_lane: ValueId,
        active: ValueId,
    ) -> ValueId {
        let c0 = b.const_u32(0);
        let c31 = b.const_u32(31);
        let c32 = b.const_u32(32);
        let masked_val = b.select(active, val, c0);
        let (_, _, own) = Self::wave_base_and_lane(b, st);
        let half_off = b.bitwise_and(own, c32);
        let src_32 = b.bitwise_and(src_lane, c31);
        let full_src = b.bitwise_or(half_off, src_32);
        self.readlane(b, st, masked_val, full_src)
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
        let src_lane = compute_swizzle_src_lane(b, lane, mode, true);
        self.readlane(b, st, src_val, src_lane)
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
        let src_val = if fi { val } else { b.select(active, val, c0) };
        self.readlane(b, st, src_val, src_lane)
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
        _b: &mut IrBuilder,
        _st: &mut WaveState,
        val: ValueId,
        _active: ValueId,
    ) -> (ValueId, bool) {
        (val, true)
    }
}

//! Shared pure-IR wave lowering helpers (lane bit extraction, quad swizzle, DPP).

use vk_rdna_decode::DsSwizzleMode;
use vk_spv_ir::{GlslOp, InstFlags, IrBuilder, LoopControl, MemoryAccess, Op, Scope, ValueId};

use super::{ExecMaskOp, LaneMask};

// ---------------------------------------------------------------------------
// Shared pure-IR helpers used across wave strategies
// ---------------------------------------------------------------------------

/// Computes `OpGroupNonUniformBallot(Subgroup, true)` as a 64-bit `(lo, hi)` present-lane mask.
pub(crate) fn subgroup_present_mask(b: &mut IrBuilder) -> LaneMask {
    let u32_ty = b.ty_u32();
    let v4u32_ty = b.ty_vec(u32_ty, 4);
    let c_true = b.const_bool(true);
    let present_bal = b.emit_val(
        v4u32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformBallot {
            scope: Scope::Subgroup,
            pred: c_true,
        },
    );
    LaneMask {
        lo: b.composite_extract(u32_ty, present_bal, &[0]),
        hi: Some(b.composite_extract(u32_ty, present_bal, &[1])),
    }
}

/// Performs an absent-lane-safe `OpGroupNonUniformShuffle`, redirecting unlaunched `target_phys`
/// lanes to `fallback_phys` (which must be a running invocation). Returns `(shuffled_val, is_present)`.
pub(crate) fn safe_subgroup_shuffle(
    b: &mut IrBuilder,
    val: ValueId,
    target_phys: ValueId,
    fallback_phys: ValueId,
) -> (ValueId, ValueId) {
    let present_mask = subgroup_present_mask(b);
    let is_present = extract_lane_bit(b, target_phys, present_mask);
    let safe_idx = b.select(is_present, target_phys, fallback_phys);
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
    (shuf, is_present)
}

/// Extracts lane `lane_id`'s boolean bit from a 32-bit or 64-bit [`LaneMask`].
pub(crate) fn extract_lane_bit(b: &mut IrBuilder, lane: ValueId, mask: LaneMask) -> ValueId {
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c31 = b.const_u32(31);
    let bit_idx = b.bitwise_and(lane, c31);
    let word = if let Some(hi) = mask.hi {
        let c32 = b.const_u32(32);
        let is_lo = b.uless_than(lane, c32);
        b.select(is_lo, mask.lo, hi)
    } else {
        mask.lo
    };
    let shifted = b.shift_right_logical(word, bit_idx);
    let bit = b.bitwise_and(shifted, c1);
    let bool_ty = b.ty_bool();
    b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bit, c0))
}

/// Applies an [`ExecMaskOp`] bitwise on one 32-bit half.
///
/// RDNA2 `s_andn2_saveexec sdst, src0` computes `EXEC = src0 & ~EXEC` (and `s_orn2_saveexec`
/// computes `EXEC = src0 | ~EXEC`), where `old_exec` is the previous `EXEC` half and `src0` is
/// the instruction source half.
pub(crate) fn combine_mask_word(
    b: &mut IrBuilder,
    old_exec: ValueId,
    src0: ValueId,
    op: ExecMaskOp,
) -> ValueId {
    let u32_ty = b.ty_u32();
    match op {
        ExecMaskOp::And => b.bitwise_and(old_exec, src0),
        ExecMaskOp::Or => b.bitwise_or(old_exec, src0),
        ExecMaskOp::Xor => b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(old_exec, src0)),
        ExecMaskOp::AndN2 => {
            let not_old = b.emit_val(u32_ty, InstFlags::NONE, Op::Not(old_exec));
            b.bitwise_and(src0, not_old)
        }
        ExecMaskOp::OrN2 => {
            let not_old = b.emit_val(u32_ty, InstFlags::NONE, Op::Not(old_exec));
            b.bitwise_or(src0, not_old)
        }
        ExecMaskOp::Nand => {
            let t = b.bitwise_and(old_exec, src0);
            b.emit_val(u32_ty, InstFlags::NONE, Op::Not(t))
        }
        ExecMaskOp::Nor => {
            let t = b.bitwise_or(old_exec, src0);
            b.emit_val(u32_ty, InstFlags::NONE, Op::Not(t))
        }
        ExecMaskOp::Xnor => {
            let t = b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(old_exec, src0));
            b.emit_val(u32_ty, InstFlags::NONE, Op::Not(t))
        }
    }
}

/// Computes `first_set_bit` in `0..64` from `(lo, hi)` using `GLSL.std.450 FindILsb`.
pub(crate) fn find_lsb_mask(b: &mut IrBuilder, mask: LaneMask, fallback: ValueId) -> ValueId {
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();
    let c0 = b.const_u32(0);
    let lo_nz = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(mask.lo, c0));
    let lo_lsb = b.glsl(u32_ty, GlslOp::FindILsb, &[mask.lo], InstFlags::NONE);
    if let Some(hi) = mask.hi {
        let hi_nz = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(hi, c0));
        let hi_lsb_raw = b.glsl(u32_ty, GlslOp::FindILsb, &[hi], InstFlags::NONE);
        let c32 = b.const_u32(32);
        let hi_lsb = b.iadd(hi_lsb_raw, c32);
        let hi_or_fb = b.select(hi_nz, hi_lsb, fallback);
        b.select(lo_nz, lo_lsb, hi_or_fb)
    } else {
        b.select(lo_nz, lo_lsb, fallback)
    }
}

/// Computes source lane for non-quad `ds_swizzle_b32`.
pub(crate) fn compute_swizzle_src_lane(
    b: &mut IrBuilder,
    lane: ValueId,
    mode: DsSwizzleMode,
    preserve_hi_wave: bool,
) -> ValueId {
    let u32_ty = b.ty_u32();
    match mode {
        DsSwizzleMode::Bitmask {
            and_mask,
            or_mask,
            xor_mask,
        } => {
            let c_and = b.const_u32(u32::from(and_mask));
            let c_or = b.const_u32(u32::from(or_mask));
            let c_xor = b.const_u32(u32::from(xor_mask));
            if preserve_hi_wave {
                let c_hi = b.const_u32(!31u32);
                let c31 = b.const_u32(31);
                let hi_bits = b.bitwise_and(lane, c_hi);
                let lo5 = b.bitwise_and(lane, c31);
                let a = b.bitwise_and(lo5, c_and);
                let o = b.bitwise_or(a, c_or);
                let x = b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(o, c_xor));
                b.bitwise_or(hi_bits, x)
            } else {
                let a = b.bitwise_and(lane, c_and);
                let o = b.bitwise_or(a, c_or);
                b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(o, c_xor))
            }
        }
        DsSwizzleMode::QuadPerm(p) => {
            let c0 = b.const_u32(0);
            let c1 = b.const_u32(1);
            let c2 = b.const_u32(2);
            let c3 = b.const_u32(3);
            let c_not3 = b.const_u32(!3u32);
            let p0 = b.const_u32(u32::from(p[0]));
            let p1 = b.const_u32(u32::from(p[1]));
            let p2 = b.const_u32(u32::from(p[2]));
            let p3 = b.const_u32(u32::from(p[3]));
            let ql = b.bitwise_and(lane, c3);
            let qbase = b.bitwise_and(lane, c_not3);
            let is0 = b.iequal(ql, c0);
            let is1 = b.iequal(ql, c1);
            let is2 = b.iequal(ql, c2);
            let s23 = b.select(is2, p2, p3);
            let s123 = b.select(is1, p1, s23);
            let sel = b.select(is0, p0, s123);
            b.bitwise_or(qbase, sel)
        }
        DsSwizzleMode::Raw(_) => lane,
    }
}

/// Computes source lane for DPP8.
pub(crate) fn compute_dpp8_src_lane(b: &mut IrBuilder, lane: ValueId, lanes: [u8; 8]) -> ValueId {
    let c7 = b.const_u32(7);
    let c_not7 = b.const_u32(!7u32);
    let sub = b.bitwise_and(lane, c7);
    let base = b.bitwise_and(lane, c_not7);
    let mut sel = b.const_u32(u32::from(lanes[7] & 7));
    for idx in (0..7).rev() {
        let ci = b.const_u32(idx as u32);
        let eq = b.iequal(sub, ci);
        let cl = b.const_u32(u32::from(lanes[idx] & 7));
        sel = b.select(eq, cl, sel);
    }
    b.bitwise_or(base, sel)
}

/// Lowers quad-local `ds_swizzle_b32` in Fragment shaders via `OpGroupNonUniformQuad*`
/// so 2x2 helper lanes participate accurately.
pub(crate) fn emit_quad_local_swizzle(
    b: &mut IrBuilder,
    val: ValueId,
    mode: DsSwizzleMode,
    lane: ValueId,
) -> Option<ValueId> {
    match mode {
        DsSwizzleMode::QuadPerm(p) => {
            if p == [1, 0, 3, 2] {
                let d0 = b.const_u32(0); // Horizontal
                return Some(b.quad_swap(Scope::Subgroup, val, d0));
            }
            if p == [2, 3, 0, 1] {
                let d1 = b.const_u32(1); // Vertical
                return Some(b.quad_swap(Scope::Subgroup, val, d1));
            }
            if p == [3, 2, 1, 0] {
                let d2 = b.const_u32(2); // Diagonal
                return Some(b.quad_swap(Scope::Subgroup, val, d2));
            }
            if p[0] == p[1] && p[1] == p[2] && p[2] == p[3] {
                let idx = b.const_u32(u32::from(p[0] & 3));
                return Some(b.quad_broadcast(Scope::Subgroup, val, idx));
            }
            let c0 = b.const_u32(0);
            let c1 = b.const_u32(1);
            let c2 = b.const_u32(2);
            let c3 = b.const_u32(3);
            let i0 = b.const_u32(u32::from(p[0] & 3));
            let i1 = b.const_u32(u32::from(p[1] & 3));
            let i2 = b.const_u32(u32::from(p[2] & 3));
            let i3 = b.const_u32(u32::from(p[3] & 3));
            let q0 = b.quad_broadcast(Scope::Subgroup, val, i0);
            let q1 = b.quad_broadcast(Scope::Subgroup, val, i1);
            let q2 = b.quad_broadcast(Scope::Subgroup, val, i2);
            let q3 = b.quad_broadcast(Scope::Subgroup, val, i3);
            let qlane = b.bitwise_and(lane, c3);
            let is0 = b.iequal(qlane, c0);
            let is1 = b.iequal(qlane, c1);
            let is2 = b.iequal(qlane, c2);
            let r23 = b.select(is2, q2, q3);
            let r123 = b.select(is1, q1, r23);
            Some(b.select(is0, q0, r123))
        }
        DsSwizzleMode::Bitmask {
            and_mask,
            or_mask,
            xor_mask,
        } => {
            if (and_mask & 0x1C) == 0x1C && (or_mask & 0x1C) == 0 && (xor_mask & 0x1C) == 0 {
                let mut perm = [0u8; 4];
                for (q, slot) in perm.iter_mut().enumerate() {
                    *slot = (((q as u8) & (and_mask & 3)) | (or_mask & 3)) ^ (xor_mask & 3);
                }
                emit_quad_local_swizzle(b, val, DsSwizzleMode::QuadPerm(perm), lane)
            } else {
                None
            }
        }
        DsSwizzleMode::Raw(_) => None,
    }
}

/// Computes source lane, in-range validity, and `(row_mask && bank_mask)` destination enable
/// for a DPP16 control word.
///
/// RDNA2 semantics:
/// - `in_range` is false for OOB row shifts / row_bcast15/31 in row 0.
/// - `mask_ok` (`row_mask && bank_mask`) ALWAYS masks the destination write (preserving `old_vdst`).
pub(crate) fn compute_dpp16_src_lane(
    b: &mut IrBuilder,
    lane: ValueId,
    ctrl: u16,
    row_mask: u8,
    bank_mask: u8,
) -> (ValueId, ValueId, ValueId) {
    let bool_ty = b.ty_bool();
    let u32_ty = b.ty_u32();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c15 = b.const_u32(15);
    let c16 = b.const_u32(16);
    let c_not15 = b.const_u32(!15u32);

    let row_lane = b.bitwise_and(lane, c15);
    let row_base = b.bitwise_and(lane, c_not15);

    let (src_lane, in_range) = match ctrl {
        0x000..=0x0FF => {
            let p0 = b.const_u32((ctrl & 3) as u32);
            let p1 = b.const_u32(((ctrl >> 2) & 3) as u32);
            let p2 = b.const_u32(((ctrl >> 4) & 3) as u32);
            let p3 = b.const_u32(((ctrl >> 6) & 3) as u32);
            let c_not3 = b.const_u32(!3u32);
            let ql = b.bitwise_and(lane, c3);
            let qbase = b.bitwise_and(lane, c_not3);
            let is0 = b.iequal(ql, c0);
            let is1 = b.iequal(ql, c1);
            let is2 = b.iequal(ql, c2);
            let s23 = b.select(is2, p2, p3);
            let s123 = b.select(is1, p1, s23);
            let sel = b.select(is0, p0, s123);
            let sl = b.bitwise_or(qbase, sel);
            let tr = b.const_bool(true);
            (sl, tr)
        }
        0x101..=0x10F => {
            let k = b.const_u32((ctrl - 0x100) as u32);
            let target = b.iadd(row_lane, k);
            let valid = b.uless_than(target, c16);
            let clamped = b.select(valid, target, row_lane);
            let sl = b.bitwise_or(row_base, clamped);
            (sl, valid)
        }
        0x111..=0x11F => {
            let k = b.const_u32((ctrl - 0x110) as u32);
            let valid = b.emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(row_lane, k));
            let target = b.isub(row_lane, k);
            let clamped = b.select(valid, target, row_lane);
            let sl = b.bitwise_or(row_base, clamped);
            (sl, valid)
        }
        0x121..=0x12F => {
            let k = b.const_u32(16 - (ctrl - 0x120) as u32);
            let sum = b.iadd(row_lane, k);
            let wrapped = b.bitwise_and(sum, c15);
            let sl = b.bitwise_or(row_base, wrapped);
            let tr = b.const_bool(true);
            (sl, tr)
        }
        0x140 => {
            let rev = b.isub(c15, row_lane);
            let sl = b.bitwise_or(row_base, rev);
            let tr = b.const_bool(true);
            (sl, tr)
        }
        0x141 => {
            let c7 = b.const_u32(7);
            let x = b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(lane, c7));
            let tr = b.const_bool(true);
            (x, tr)
        }
        0x142 => {
            let is_r0 = b.uless_than(lane, c16);
            let prev15 = b.isub(row_base, c1);
            let valid = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_r0));
            let src = b.select(valid, prev15, lane);
            (src, valid)
        }
        0x143 => {
            let c32 = b.const_u32(32);
            let c31 = b.const_u32(31);
            let is_lo = b.uless_than(lane, c32);
            let valid = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_lo));
            let src = b.select(valid, c31, lane);
            (src, valid)
        }
        0x150..=0x15F => {
            let k = b.const_u32((ctrl & 0xF) as u32);
            let sl = b.bitwise_or(row_base, k);
            let tr = b.const_bool(true);
            (sl, tr)
        }
        0x160..=0x16F => {
            let k = b.const_u32((ctrl & 0xF) as u32);
            let x = b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(lane, k));
            let tr = b.const_bool(true);
            (x, tr)
        }
        _ => (lane, b.const_bool(true)),
    };

    let row_idx = b.shift_right_logical(lane, c4);
    let bank_idx = b.shift_right_logical(row_lane, c2);
    let c_rm = b.const_u32(u32::from(row_mask));
    let c_bm = b.const_u32(u32::from(bank_mask));
    let rm_sh = b.shift_right_logical(c_rm, row_idx);
    let bm_sh = b.shift_right_logical(c_bm, bank_idx);
    let rm_bit = b.bitwise_and(rm_sh, c1);
    let bm_bit = b.bitwise_and(bm_sh, c1);
    let rm_ok = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(rm_bit, c0));
    let bm_ok = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bm_bit, c0));
    let mask_ok = b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(rm_ok, bm_ok));
    (src_lane, in_range, mask_ok)
}

/// First running physical lane in the subgroup via `OpGroupNonUniformBallot(true)`.
///
/// Guards `BallotFindLSB` with `OpGroupNonUniformAny(true)` so all-helper fragment subgroups
/// cleanly fall back to lane `0` instead of passing an undefined lane index to `Shuffle`.
pub(crate) fn emit_subgroup_first_running_lane(b: &mut IrBuilder) -> ValueId {
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();
    let v4u32_ty = b.ty_vec(u32_ty, 4);
    let c_true = b.const_bool(true);
    let c0 = b.const_u32(0);
    let any_run = b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::GroupNonUniformAny {
            scope: Scope::Subgroup,
            pred: c_true,
        },
    );
    let bal = b.emit_val(
        v4u32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformBallot {
            scope: Scope::Subgroup,
            pred: c_true,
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
    b.select(any_run, lsb, c0)
}

/// RDNA2 32-lane-half forward scatter (`ds_permute_b32`) using subgroup shuffles.
///
/// Each active lane publishes `tp = (dst_lane & 31) + 1` (inactive = `0`). Every lane scans
/// `j = 0..32` in its own 32-lane half (`half_base | j`), guarding absent lanes via
/// `OpGroupNonUniformBallot(true)`. Highest-numbered active source lane wins on conflict;
/// lanes with no sender return `0`.
pub(crate) fn emit_subgroup_permute32(
    b: &mut IrBuilder,
    val: ValueId,
    dst_lane: ValueId,
    active: ValueId,
    own_phys: ValueId,
    half_base: ValueId,
) -> ValueId {
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();
    let v4u32_ty = b.ty_vec(u32_ty, 4);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c31 = b.const_u32(31);
    let c32 = b.const_u32(32);
    let c_true = b.const_bool(true);
    let c_false = b.const_bool(false);

    let own_32 = b.bitwise_and(own_phys, c31);
    let mine = b.iadd(own_32, c1);
    let dst_32 = b.bitwise_and(dst_lane, c31);
    let dst_p1 = b.iadd(dst_32, c1);
    let tp = b.select(active, dst_p1, c0);

    let present_bal = b.emit_val(
        v4u32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformBallot {
            scope: Scope::Subgroup,
            pred: c_true,
        },
    );
    let present_mask = LaneMask {
        lo: b.composite_extract(u32_ty, present_bal, &[0]),
        hi: Some(b.composite_extract(u32_ty, present_bal, &[1])),
    };

    let cur_func = b.current_func();
    let (_, j_var) = b
        .module_mut()
        .add_local_var(cur_func, u32_ty, Some("perm_j".to_string()), Some(c0));
    let (_, win_var) =
        b.module_mut()
            .add_local_var(cur_func, u32_ty, Some("perm_win".to_string()), Some(c0));
    let (_, found_var) = b.module_mut().add_local_var(
        cur_func,
        bool_ty,
        Some("perm_found".to_string()),
        Some(c_false),
    );
    b.store(j_var, c0, MemoryAccess::NONE);
    b.store(win_var, own_32, MemoryAccess::NONE);
    b.store(found_var, c_false, MemoryAccess::NONE);

    let hdr = b.create_block(Some("perm_hdr"));
    let body = b.create_block(Some("perm_body"));
    let cont = b.create_block(Some("perm_cont"));
    let merge = b.create_block(Some("perm_merge"));
    b.branch(hdr);

    b.switch_to_block(hdr);
    let j = b.load(u32_ty, j_var, MemoryAccess::NONE, InstFlags::NONE);
    let cond = b.uless_than(j, c32);
    b.loop_merge(merge, cont, LoopControl::None);
    b.branch_cond(cond, body, merge);

    b.switch_to_block(body);
    let phys_j = b.bitwise_or(half_base, j);
    let present = extract_lane_bit(b, phys_j, present_mask);
    let safe_j = b.select(present, phys_j, own_phys);
    let tp_j_raw = b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformShuffle {
            scope: Scope::Subgroup,
            value: tp,
            id: safe_j,
        },
    );
    let tp_j = b.select(present, tp_j_raw, c0);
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
    let win = b.load(u32_ty, win_var, MemoryAccess::NONE, InstFlags::NONE);
    let found = b.load(bool_ty, found_var, MemoryAccess::NONE, InstFlags::NONE);
    let win_phys = b.bitwise_or(half_base, win);
    let val_ty = b.module().value_ty(val);
    let win_val = b.emit_val(
        val_ty,
        InstFlags::NONE,
        Op::GroupNonUniformShuffle {
            scope: Scope::Subgroup,
            value: val,
            id: win_phys,
        },
    );
    b.select(found, win_val, c0)
}

/// RDNA2 32-lane-half backward permute (`ds_bpermute_b32`) using subgroup shuffle.
///
/// Reads from `half_base | (src_lane & 31)`, returning `0` if the source lane is inactive or absent.
pub(crate) fn emit_subgroup_bpermute32(
    b: &mut IrBuilder,
    val: ValueId,
    src_lane: ValueId,
    active: ValueId,
    own_phys: ValueId,
    half_base: ValueId,
) -> ValueId {
    let u32_ty = b.ty_u32();
    let v4u32_ty = b.ty_vec(u32_ty, 4);
    let c0 = b.const_u32(0);
    let c31 = b.const_u32(31);
    let c_true = b.const_bool(true);

    let masked_val = b.select(active, val, c0);
    let src_32 = b.bitwise_and(src_lane, c31);
    let phys_src = b.bitwise_or(half_base, src_32);
    let present_bal = b.emit_val(
        v4u32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformBallot {
            scope: Scope::Subgroup,
            pred: c_true,
        },
    );
    let present_mask = LaneMask {
        lo: b.composite_extract(u32_ty, present_bal, &[0]),
        hi: Some(b.composite_extract(u32_ty, present_bal, &[1])),
    };
    let present = extract_lane_bit(b, phys_src, present_mask);
    let safe_src = b.select(present, phys_src, own_phys);
    let val_ty = b.module().value_ty(val);
    let shuf = b.emit_val(
        val_ty,
        InstFlags::NONE,
        Op::GroupNonUniformShuffle {
            scope: Scope::Subgroup,
            value: masked_val,
            id: safe_src,
        },
    );
    b.select(present, shuf, c0)
}

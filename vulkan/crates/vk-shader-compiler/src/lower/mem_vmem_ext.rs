//! Extended FLAT/GLOBAL and MUBUF sub-dword loads/stores, D16 loads/stores,
//! 32-bit `cmpswap`/`fcmpswap`, and 64-bit bitwise (`_x2`) atomics.

use vk_rdna_decode::{MachineInst, Opcode, Operand};
use vk_spv_ir::{
    GlslOp, InstFlags, LoopControl, MemorySemantics, Op, Scope, SelectionControl, ValueId,
};

use super::LowerCtx;
use super::mem::{addr_plus_u64, combine_addr_guard, psb_load_u32};
use super::mem_ds_exp::emit_atomic_u32;
use crate::error::CompileError;

/// Emits an IEEE-754 `f32` atomic compare-and-swap CAS loop on a `u32` pointer (`Workgroup` or
/// `PhysicalStorageBuffer`). Returns the previous memory dword (`u32`).
pub(crate) fn emit_fcmpswap_loop(
    ctx: &mut LowerCtx<'_>,
    ptr: ValueId,
    scope: Scope,
    swap: ValueId,
    cmp: ValueId,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let cmp_f = ctx.b.bitcast(f32_ty, cmp);

    let init = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicLoad {
            ptr,
            scope,
            semantics: MemorySemantics::NONE,
        },
    );
    let entry_blk = ctx.b.current_block();
    let hdr_blk = ctx.b.create_block(Some("fcas_hdr"));
    let body_blk = ctx.b.create_block(Some("fcas_body"));
    let cont_blk = ctx.b.create_block(Some("fcas_cont"));
    let merge_blk = ctx.b.create_block(Some("fcas_end"));
    for blk in [hdr_blk, body_blk, cont_blk, merge_blk] {
        ctx.b.set_lane_divergent_guard(blk, true);
    }
    ctx.b.branch(hdr_blk);

    ctx.b.switch_to_block(hdr_blk);
    let cur_phi_inst = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Phi(smallvec::SmallVec::new()));
    let cur_f = ctx.b.bitcast(f32_ty, cur_phi_inst);
    let eq_f = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(cur_f, cmp_f));
    ctx.b.loop_merge(merge_blk, cont_blk, LoopControl::None);
    ctx.b.branch_cond(eq_f, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let got = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicCompareExchange {
            ptr,
            scope,
            equal_sem: MemorySemantics::NONE,
            unequal_sem: MemorySemantics::NONE,
            value: swap,
            comparator: cur_phi_inst,
        },
    );
    let ok = ctx.b.iequal(got, cur_phi_inst);
    ctx.b.branch_cond(ok, merge_blk, cont_blk);

    ctx.b.switch_to_block(cont_blk);
    ctx.b.branch(hdr_blk);

    // Patch the loop-header Phi operands now that `got` is defined.
    let func_id = ctx.b.current_func();
    let phi_id = ctx.b.module().func(func_id).block(hdr_blk).insts[0];
    ctx.b.module_mut().func_mut(func_id).inst_mut(phi_id).op =
        Op::Phi(smallvec::smallvec![(init, entry_blk), (got, cont_blk)]);

    ctx.b.switch_to_block(merge_blk);
    cur_phi_inst
}

fn psb_elem_ptr(ctx: &mut LowerCtx<'_>, addr_u64: ValueId) -> ValueId {
    let ptr_st = ctx.b.emit_val(
        ctx.abi.psb_u32_ptr_ty,
        InstFlags::NONE,
        Op::ConvertUToPtr(addr_u64),
    );
    let c0 = ctx.b.const_u32(0);
    ctx.b.access_chain(
        ctx.abi.psb_u32_elem_ptr_ty,
        ptr_st,
        &[c0],
        InstFlags::NONE,
    )
}

/// Race-free sub-dword RMW via `OpAtomicCompareExchange` CAS loop: atomically updates
/// `(*ptr & !mask) | (ins_val & mask)` so concurrent byte/short stores to adjacent lanes in the
/// same 32-bit dword cannot race or corrupt each other.
pub(crate) fn emit_atomic_masked_rmw_cas(
    ctx: &mut LowerCtx<'_>,
    ptr: ValueId,
    scope: Scope,
    mask: ValueId,
    ins_val: ValueId,
) {
    let u32_ty = ctx.b.ty_u32();
    let nmask = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mask));
    let masked_ins = ctx.b.bitwise_and(ins_val, mask);
    let init = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicLoad {
            ptr,
            scope,
            semantics: MemorySemantics::NONE,
        },
    );
    let entry_blk = ctx.b.current_block();
    let hdr_blk = ctx.b.create_block(Some("rmw_cas_hdr"));
    let body_blk = ctx.b.create_block(Some("rmw_cas_body"));
    let cont_blk = ctx.b.create_block(Some("rmw_cas_cont"));
    let end_blk = ctx.b.create_block(Some("rmw_cas_end"));
    for blk in [hdr_blk, body_blk, cont_blk, end_blk] {
        ctx.b.set_lane_divergent_guard(blk, true);
    }
    ctx.b.branch(hdr_blk);

    ctx.b.switch_to_block(hdr_blk);
    let cur_phi = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::Phi(smallvec::SmallVec::new()));
    ctx.b.loop_merge(end_blk, cont_blk, LoopControl::None);
    ctx.b.branch(body_blk);

    ctx.b.switch_to_block(body_blk);
    let kept = ctx.b.bitwise_and(cur_phi, nmask);
    let next = ctx.b.bitwise_or(kept, masked_ins);
    let got = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicCompareExchange {
            ptr,
            scope,
            equal_sem: MemorySemantics::NONE,
            unequal_sem: MemorySemantics::NONE,
            value: next,
            comparator: cur_phi,
        },
    );
    let ok = ctx.b.iequal(got, cur_phi);
    ctx.b.branch_cond(ok, end_blk, cont_blk);

    ctx.b.switch_to_block(cont_blk);
    ctx.b.branch(hdr_blk);

    let func_id = ctx.b.current_func();
    let phi_id = ctx.b.module().func(func_id).block(hdr_blk).insts[0];
    ctx.b.module_mut().func_mut(func_id).inst_mut(phi_id).op =
        Op::Phi(smallvec::smallvec![(init, entry_blk), (got, cont_blk)]);

    ctx.b.switch_to_block(end_blk);
}

fn psb_rmw_u32(
    ctx: &mut LowerCtx<'_>,
    aligned_addr: ValueId,
    mask: ValueId,
    ins_val: ValueId,
    cond: ValueId,
) {
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;
    let guard = combine_addr_guard(ctx, aligned_addr, Some(cond)).unwrap_or(cond);
    let body_blk = ctx.b.create_block(Some("psb_sub_wr"));
    let merge_blk = ctx.b.create_block(Some("psb_sub_end"));
    ctx.b.set_lane_divergent_guard(body_blk, true);
    ctx.b.selection_merge(merge_blk, SelectionControl::None);
    ctx.b.branch_cond(guard, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let ptr = psb_elem_ptr(ctx, aligned_addr);
    emit_atomic_masked_rmw_cas(ctx, ptr, Scope::Device, mask, ins_val);
    ctx.b.branch(merge_blk);
    ctx.b.switch_to_block(merge_blk);
}

fn psb_store_subdword(
    ctx: &mut LowerCtx<'_>,
    base_addr: ValueId,
    val_u32: ValueId,
    width_bits: u32,
    cond0: ValueId,
    cond1: ValueId,
) {
    let u64_ty = ctx.b.ty_u64();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let mask_not3 = ctx.b.const_u64(!3u64);
    let mask_3 = ctx.b.const_u64(3u64);
    let c0 = ctx.b.const_u32(0);
    let c3 = ctx.b.const_u32(3);
    let c8 = ctx.b.const_u32(8);
    let c24 = ctx.b.const_u32(24);
    let c_ff = ctx.b.const_u32(0xFF);
    let c_ffff = ctx.b.const_u32(0xFFFF);

    let aligned = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(base_addr, mask_not3));
    let byte_off64 = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(base_addr, mask_3));
    let byte_off = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(byte_off64));
    let bit_off = ctx.b.shift_left(byte_off, c3);

    if width_bits == 8 {
        let bval = ctx.b.bitwise_and(val_u32, c_ff);
        let mask = ctx.b.shift_left(c_ff, bit_off);
        let ins = ctx.b.shift_left(bval, bit_off);
        psb_rmw_u32(ctx, aligned, mask, ins, cond0);
    } else {
        let is_cross = ctx.b.iequal(byte_off, c3);
        let safe_bit = ctx.b.select(is_cross, c0, bit_off);
        let hval = ctx.b.bitwise_and(val_u32, c_ffff);
        let lo_b = ctx.b.bitwise_and(val_u32, c_ff);
        let hi_b_raw = ctx.b.shift_right_logical(val_u32, c8);
        let hi_b = ctx.b.bitwise_and(hi_b_raw, c_ff);

        let norm_mask = ctx.b.shift_left(c_ffff, safe_bit);
        let norm_ins = ctx.b.shift_left(hval, safe_bit);
        let cross_mask0 = ctx.b.const_u32(0xFF00_0000);
        let cross_ins0 = ctx.b.shift_left(lo_b, c24);
        let mask0 = ctx.b.select(is_cross, cross_mask0, norm_mask);
        let ins0 = ctx.b.select(is_cross, cross_ins0, norm_ins);
        psb_rmw_u32(ctx, aligned, mask0, ins0, cond0);

        let next_aligned = addr_plus_u64(ctx, aligned, 4);
        let do_hi = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(cond1, is_cross));
        psb_rmw_u32(ctx, next_aligned, c_ff, hi_b, do_hi);
    }
}

fn psb_load_subdword(
    ctx: &mut LowerCtx<'_>,
    base_addr: ValueId,
    width_bits: u32,
    signed: bool,
    cond0: ValueId,
    cond1: ValueId,
    glc_dlc: bool,
) -> ValueId {
    let u64_ty = ctx.b.ty_u64();
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();
    let mask_not3 = ctx.b.const_u64(!3u64);
    let mask_3 = ctx.b.const_u64(3u64);
    let c0 = ctx.b.const_u32(0);
    let c3 = ctx.b.const_u32(3);
    let c8 = ctx.b.const_u32(8);
    let c24 = ctx.b.const_u32(24);
    let c_ff = ctx.b.const_u32(0xFF);
    let cw = ctx.b.const_u32(width_bits);

    let aligned = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(base_addr, mask_not3));
    let byte_off64 = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(base_addr, mask_3));
    let byte_off = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(byte_off64));
    let bit_off = ctx.b.shift_left(byte_off, c3);
    let word = psb_load_u32(ctx, aligned, Some(cond0), glc_dlc);

    let raw = if width_bits == 16 {
        let is_cross = ctx.b.iequal(byte_off, c3);
        let safe_bit = ctx.b.select(is_cross, c0, bit_off);
        let norm = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: word,
                offset: safe_bit,
                count: cw,
            },
        );
        let next_addr = addr_plus_u64(ctx, aligned, 4);
        let load_next = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(cond1, is_cross));
        let next_word = psb_load_u32(ctx, next_addr, Some(load_next), glc_dlc);
        let lo_b = ctx.b.shift_right_logical(word, c24);
        let hi_b = ctx.b.bitwise_and(next_word, c_ff);
        let hi_sh = ctx.b.shift_left(hi_b, c8);
        let cross = ctx.b.bitwise_or(lo_b, hi_sh);
        ctx.b.select(is_cross, cross, norm)
    } else {
        ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: word,
                offset: bit_off,
                count: cw,
            },
        )
    };

    if signed {
        let ri = ctx.b.bitcast(i32_ty, raw);
        let ex = ctx.b.emit_val(
            i32_ty,
            InstFlags::NONE,
            Op::BitFieldSExtract {
                base: ri,
                offset: c0,
                count: cw,
            },
        );
        ctx.b.bitcast(u32_ty, ex)
    } else {
        raw
    }
}

fn write_vmem_d16_lane(ctx: &mut LowerCtx<'_>, dst: Operand, val: ValueId, hi: bool) {
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c_hi_mask = ctx.b.const_u32(0xFFFF_0000);
    let v16 = ctx.b.bitwise_and(val, c_ffff);
    let old = ctx.read_op_u32(dst);
    let merged = if hi {
        let keep = ctx.b.bitwise_and(old, c_ffff);
        let sh = ctx.b.shift_left(v16, c16);
        ctx.b.bitwise_or(keep, sh)
    } else {
        let keep = ctx.b.bitwise_and(old, c_hi_mask);
        ctx.b.bitwise_or(keep, v16)
    };
    ctx.write_op_u32(dst, merged);
}

fn emit_psb_cas(
    ctx: &mut LowerCtx<'_>,
    base_addr: ValueId,
    guard: ValueId,
    swap: ValueId,
    cmp: ValueId,
    is_float: bool,
    dst: Operand,
) {
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;
    let u32_ty = ctx.b.ty_u32();
    let full_guard = super::mem_bounds::atomic_aligned_guard(ctx, base_addr, guard, 3);
    let hdr_blk = ctx.b.current_block();
    let body_blk = ctx.b.create_block(Some("psb_cas_ok"));
    let merge_blk = ctx.b.create_block(Some("psb_cas_end"));
    ctx.b.set_lane_divergent_guard(body_blk, true);
    ctx.b.selection_merge(merge_blk, SelectionControl::None);
    ctx.b.branch_cond(full_guard, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let ptr = psb_elem_ptr(ctx, base_addr);
    let old = if is_float {
        emit_fcmpswap_loop(ctx, ptr, Scope::Device, swap, cmp)
    } else {
        ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::AtomicCompareExchange {
                ptr,
                scope: Scope::Device,
                equal_sem: MemorySemantics::NONE,
                unequal_sem: MemorySemantics::NONE,
                value: swap,
                comparator: cmp,
            },
        )
    };
    let exit_blk = ctx.b.current_block();
    ctx.b.branch(merge_blk);

    ctx.b.switch_to_block(merge_blk);
    let zero = ctx.b.const_u32(0);
    let merged = ctx.b.phi(u32_ty, &[(old, exit_blk), (zero, hdr_blk)]);
    if !dst.is_none() {
        ctx.write_op_u32_offset(dst, 0, merged);
    }
}

/// Emits an IEEE-754 `f32` atomic `fmin`/`fmax` CAS loop on a 4-byte-aligned
/// `PhysicalStorageBuffer` address using `OpAtomicCompareExchange` + `GLSL.std.450` `NMin`/`NMax`
/// (zero `ShaderAtomicFloat2EXT` dependency). Unaligned or guarded-out active lanes leave memory
/// untouched and receive `0` when `glc` sets a destination VGPR.
fn emit_psb_fminmax(
    ctx: &mut LowerCtx<'_>,
    base_addr: ValueId,
    guard: ValueId,
    val_u32: ValueId,
    is_max: bool,
    dst: Operand,
) {
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let full_guard = super::mem_bounds::atomic_aligned_guard(ctx, base_addr, guard, 3);

    let hdr_blk = ctx.b.current_block();
    let body_blk = ctx.b.create_block(Some("psb_fmm_ok"));
    let merge_blk = ctx.b.create_block(Some("psb_fmm_end"));
    ctx.b.set_lane_divergent_guard(body_blk, true);
    ctx.b.selection_merge(merge_blk, SelectionControl::None);
    ctx.b.branch_cond(full_guard, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let ptr = psb_elem_ptr(ctx, base_addr);
    let val_f = ctx.b.bitcast(f32_ty, val_u32);
    let init = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicLoad {
            ptr,
            scope: Scope::Device,
            semantics: MemorySemantics::NONE,
        },
    );
    let loop_entry = ctx.b.current_block();
    let loop_hdr = ctx.b.create_block(Some("fmm_hdr"));
    let loop_body = ctx.b.create_block(Some("fmm_body"));
    let loop_cont = ctx.b.create_block(Some("fmm_cont"));
    let loop_end = ctx.b.create_block(Some("fmm_end"));
    for blk in [loop_hdr, loop_body, loop_cont, loop_end] {
        ctx.b.set_lane_divergent_guard(blk, true);
    }
    ctx.b.branch(loop_hdr);

    ctx.b.switch_to_block(loop_hdr);
    let cur_phi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Phi(smallvec::SmallVec::new()));
    ctx.b.loop_merge(loop_end, loop_cont, LoopControl::None);
    ctx.b.branch(loop_body);

    ctx.b.switch_to_block(loop_body);
    let cur_f = ctx.b.bitcast(f32_ty, cur_phi);
    let glsl_op = if is_max { GlslOp::NMax } else { GlslOp::NMin };
    let next_f = ctx
        .b
        .glsl(f32_ty, glsl_op, &[cur_f, val_f], InstFlags::NO_CONTRACTION);
    let next_u = ctx.b.bitcast(u32_ty, next_f);
    let got = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicCompareExchange {
            ptr,
            scope: Scope::Device,
            equal_sem: MemorySemantics::NONE,
            unequal_sem: MemorySemantics::NONE,
            value: next_u,
            comparator: cur_phi,
        },
    );
    let ok = ctx.b.iequal(got, cur_phi);
    ctx.b.branch_cond(ok, loop_end, loop_cont);

    ctx.b.switch_to_block(loop_cont);
    ctx.b.branch(loop_hdr);

    let func_id = ctx.b.current_func();
    let phi_id = ctx.b.module().func(func_id).block(loop_hdr).insts[0];
    ctx.b.module_mut().func_mut(func_id).inst_mut(phi_id).op =
        Op::Phi(smallvec::smallvec![(init, loop_entry), (got, loop_cont)]);

    ctx.b.switch_to_block(loop_end);
    ctx.b.branch(merge_blk);

    ctx.b.switch_to_block(merge_blk);
    let zero = ctx.b.const_u32(0);
    let merged = ctx.b.phi(u32_ty, &[(cur_phi, loop_end), (zero, hdr_blk)]);
    if !dst.is_none() {
        ctx.write_op_u32_offset(dst, 0, merged);
    }
}

/// Emits a 64-bit PSB atomic RMW (`AndX2`/`OrX2`/`XorX2`/`SwapX2`) as two 32-bit `OpAtomic*`
/// operations with a natural 8-byte alignment guard (`(base_addr & 7) == 0`).
///
/// Tradeoff: avoids requiring Vulkan `shaderBufferInt64Atomics` (`Int64Atomics` capability) so
/// shaders remain portable across GPUs without 64-bit buffer atomics. Bitwise `And/Or/XorX2`
/// are lane-independent per 32-bit half, whereas `SwapX2` can tear between lo and hi dwords
/// under concurrent 64-bit contention.
fn emit_psb_bit_atomic_x2(
    ctx: &mut LowerCtx<'_>,
    base_addr: ValueId,
    guard: ValueId,
    val_lo: ValueId,
    val_hi: ValueId,
    op32: Opcode,
    dst: Operand,
) {
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;
    let u32_ty = ctx.b.ty_u32();
    // Natural 8-byte alignment required on GFX10.3 for 64-bit `_x2` atomics (`(addr & 7) == 0`).
    let base_guard = super::mem_bounds::atomic_aligned_guard(ctx, base_addr, guard, 7);
    let mut olds = [val_lo; 2];
    for (i, val) in [val_lo, val_hi].into_iter().enumerate() {
        let addr = addr_plus_u64(ctx, base_addr, (i as u64) * 4);
        let full_guard = combine_addr_guard(ctx, addr, Some(base_guard)).unwrap_or(base_guard);
        let hdr_blk = ctx.b.current_block();
        let body_blk = ctx.b.create_block(Some("psb_a64_ok"));
        let merge_blk = ctx.b.create_block(Some("psb_a64_end"));
        ctx.b.set_lane_divergent_guard(body_blk, true);
        ctx.b.selection_merge(merge_blk, SelectionControl::None);
        ctx.b.branch_cond(full_guard, body_blk, merge_blk);

        ctx.b.switch_to_block(body_blk);
        let ptr = psb_elem_ptr(ctx, addr);
        let old = emit_atomic_u32(ctx, op32, ptr, Scope::Device, val);
        ctx.b.branch(merge_blk);

        ctx.b.switch_to_block(merge_blk);
        let zero = ctx.b.const_u32(0);
        olds[i] = ctx.b.phi(u32_ty, &[(old, body_blk), (zero, hdr_blk)]);
    }
    if !dst.is_none() {
        ctx.write_op_u32_offset(dst, 0, olds[0]);
        ctx.write_op_u32_offset(dst, 1, olds[1]);
    }
}

/// Extended `FLAT` / `GLOBAL` lowering (D16 loads, byte/short stores, `cmpswap`/`fcmpswap`,
/// bitwise `_x2` atomics). Returns `Ok(true)` if handled.
pub(crate) fn try_lower_flat_global_ext(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    base_addr: ValueId,
    active: ValueId,
    glc_dlc: bool,
) -> Result<bool, CompileError> {
    match inst.opcode {
        Opcode::GlobalLoadUbyteD16
        | Opcode::GlobalLoadUbyteD16Hi
        | Opcode::GlobalLoadSbyteD16
        | Opcode::GlobalLoadSbyteD16Hi
        | Opcode::GlobalLoadShortD16
        | Opcode::GlobalLoadShortD16Hi
        | Opcode::FlatLoadUbyteD16
        | Opcode::FlatLoadUbyteD16Hi
        | Opcode::FlatLoadSbyteD16
        | Opcode::FlatLoadSbyteD16Hi
        | Opcode::FlatLoadShortD16
        | Opcode::FlatLoadShortD16Hi => {
            let width = match inst.opcode {
                Opcode::GlobalLoadShortD16
                | Opcode::GlobalLoadShortD16Hi
                | Opcode::FlatLoadShortD16
                | Opcode::FlatLoadShortD16Hi => 16,
                _ => 8,
            };
            let signed = matches!(
                inst.opcode,
                Opcode::GlobalLoadSbyteD16
                    | Opcode::GlobalLoadSbyteD16Hi
                    | Opcode::FlatLoadSbyteD16
                    | Opcode::FlatLoadSbyteD16Hi
            );
            let hi = matches!(
                inst.opcode,
                Opcode::GlobalLoadUbyteD16Hi
                    | Opcode::GlobalLoadSbyteD16Hi
                    | Opcode::GlobalLoadShortD16Hi
                    | Opcode::FlatLoadUbyteD16Hi
                    | Opcode::FlatLoadSbyteD16Hi
                    | Opcode::FlatLoadShortD16Hi
            );
            let val = psb_load_subdword(ctx, base_addr, width, signed, active, active, glc_dlc);
            write_vmem_d16_lane(ctx, inst.dst, val, hi);
        }
        Opcode::GlobalStoreByte
        | Opcode::GlobalStoreByteD16Hi
        | Opcode::GlobalStoreShort
        | Opcode::GlobalStoreShortD16Hi
        | Opcode::FlatStoreByte
        | Opcode::FlatStoreByteD16Hi
        | Opcode::FlatStoreShort
        | Opcode::FlatStoreShortD16Hi => {
            ctx.buf_write_dynamic = true;
            let mut val = ctx.read_op_u32(inst.src[1]);
            if matches!(
                inst.opcode,
                Opcode::GlobalStoreByteD16Hi
                    | Opcode::GlobalStoreShortD16Hi
                    | Opcode::FlatStoreByteD16Hi
                    | Opcode::FlatStoreShortD16Hi
            ) {
                let c16 = ctx.b.const_u32(16);
                val = ctx.b.shift_right_logical(val, c16);
            }
            let width = if matches!(
                inst.opcode,
                Opcode::GlobalStoreByte
                    | Opcode::GlobalStoreByteD16Hi
                    | Opcode::FlatStoreByte
                    | Opcode::FlatStoreByteD16Hi
            ) {
                8
            } else {
                16
            };
            psb_store_subdword(ctx, base_addr, val, width, active, active);
        }
        Opcode::GlobalAtomicCmpswap
        | Opcode::GlobalAtomicFcmpswap
        | Opcode::FlatAtomicCmpswap
        | Opcode::FlatAtomicFcmpswap => {
            ctx.buf_write_dynamic = true;
            let swap = ctx.read_op_u32_offset(inst.src[1], 0, false);
            let cmp = ctx.read_op_u32_offset(inst.src[1], 1, false);
            let is_f = matches!(
                inst.opcode,
                Opcode::GlobalAtomicFcmpswap | Opcode::FlatAtomicFcmpswap
            );
            emit_psb_cas(ctx, base_addr, active, swap, cmp, is_f, inst.dst);
        }
        Opcode::GlobalAtomicFmin
        | Opcode::GlobalAtomicFmax
        | Opcode::FlatAtomicFmin
        | Opcode::FlatAtomicFmax => {
            ctx.buf_write_dynamic = true;
            let val = ctx.read_op_u32(inst.src[1]);
            let is_max = matches!(
                inst.opcode,
                Opcode::GlobalAtomicFmax | Opcode::FlatAtomicFmax
            );
            emit_psb_fminmax(ctx, base_addr, active, val, is_max, inst.dst);
        }
        Opcode::GlobalAtomicAndX2
        | Opcode::GlobalAtomicOrX2
        | Opcode::GlobalAtomicXorX2
        | Opcode::GlobalAtomicSwapX2
        | Opcode::FlatAtomicAndX2
        | Opcode::FlatAtomicOrX2
        | Opcode::FlatAtomicXorX2
        | Opcode::FlatAtomicSwapX2 => {
            ctx.buf_write_dynamic = true;
            let v_lo = ctx.read_op_u32_offset(inst.src[1], 0, false);
            let v_hi = ctx.read_op_u32_offset(inst.src[1], 1, false);
            let op32 = match inst.opcode {
                Opcode::GlobalAtomicAndX2 | Opcode::FlatAtomicAndX2 => Opcode::GlobalAtomicAnd,
                Opcode::GlobalAtomicOrX2 | Opcode::FlatAtomicOrX2 => Opcode::GlobalAtomicOr,
                Opcode::GlobalAtomicSwapX2 | Opcode::FlatAtomicSwapX2 => Opcode::GlobalAtomicSwap,
                _ => Opcode::GlobalAtomicXor,
            };
            emit_psb_bit_atomic_x2(ctx, base_addr, active, v_lo, v_hi, op32, inst.dst);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Extended `MUBUF` lowering (sub-dword / D16 loads & stores, `cmpswap`/`fcmpswap`,
/// bitwise `_x2` atomics). Returns `Ok(true)` if handled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_lower_buffer_ext(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    base_addr: ValueId,
    off64: ValueId,
    total_bytes64: ValueId,
    act_buf: ValueId,
    glc_dlc: bool,
) -> Result<bool, CompileError> {
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        Opcode::BufferLoadUbyte
        | Opcode::BufferLoadSbyte
        | Opcode::BufferLoadUshort
        | Opcode::BufferLoadSshort
        | Opcode::BufferLoadUbyteD16
        | Opcode::BufferLoadUbyteD16Hi
        | Opcode::BufferLoadSbyteD16
        | Opcode::BufferLoadSbyteD16Hi
        | Opcode::BufferLoadShortD16
        | Opcode::BufferLoadShortD16Hi => {
            let width = match inst.opcode {
                Opcode::BufferLoadUshort
                | Opcode::BufferLoadSshort
                | Opcode::BufferLoadShortD16
                | Opcode::BufferLoadShortD16Hi => 16,
                _ => 8,
            };
            let signed = matches!(
                inst.opcode,
                Opcode::BufferLoadSbyte
                    | Opcode::BufferLoadSshort
                    | Opcode::BufferLoadSbyteD16
                    | Opcode::BufferLoadSbyteD16Hi
            );
            let (ok0, ok1) =
                super::mem_bounds::check_subdword_buf_bounds(ctx, off64, total_bytes64, act_buf);
            let val = psb_load_subdword(ctx, base_addr, width, signed, ok0, ok1, glc_dlc);
            match inst.opcode {
                Opcode::BufferLoadUbyteD16
                | Opcode::BufferLoadSbyteD16
                | Opcode::BufferLoadShortD16 => {
                    write_vmem_d16_lane(ctx, inst.dst, val, false);
                }
                Opcode::BufferLoadUbyteD16Hi
                | Opcode::BufferLoadSbyteD16Hi
                | Opcode::BufferLoadShortD16Hi => {
                    write_vmem_d16_lane(ctx, inst.dst, val, true);
                }
                _ => ctx.write_op_u32(inst.dst, val),
            }
        }
        Opcode::BufferStoreByte
        | Opcode::BufferStoreByteD16Hi
        | Opcode::BufferStoreShort
        | Opcode::BufferStoreShortD16Hi => {
            ctx.record_buffer_write_vsharp(inst.src[1]);
            let mut val = ctx.read_op_u32(inst.dst2);
            if matches!(
                inst.opcode,
                Opcode::BufferStoreByteD16Hi | Opcode::BufferStoreShortD16Hi
            ) {
                let c16 = ctx.b.const_u32(16);
                val = ctx.b.shift_right_logical(val, c16);
            }
            let width = if matches!(
                inst.opcode,
                Opcode::BufferStoreByte | Opcode::BufferStoreByteD16Hi
            ) {
                8
            } else {
                16
            };
            let (ok0, ok1) =
                super::mem_bounds::check_subdword_buf_bounds(ctx, off64, total_bytes64, act_buf);
            psb_store_subdword(ctx, base_addr, val, width, ok0, ok1);
        }
        Opcode::BufferAtomicCmpswap | Opcode::BufferAtomicFcmpswap => {
            ctx.record_buffer_write_vsharp(inst.src[1]);
            let in_b = super::mem_bounds::check_buf_bounds(ctx, off64, total_bytes64, 4);
            let ok = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));
            let swap = ctx.read_op_u32_offset(inst.dst2, 0, false);
            let cmp = ctx.read_op_u32_offset(inst.dst2, 1, false);
            let is_f = inst.opcode == Opcode::BufferAtomicFcmpswap;
            emit_psb_cas(ctx, base_addr, ok, swap, cmp, is_f, inst.dst);
        }
        Opcode::BufferAtomicFmin | Opcode::BufferAtomicFmax => {
            ctx.record_buffer_write_vsharp(inst.src[1]);
            let in_b = super::mem_bounds::check_buf_bounds(ctx, off64, total_bytes64, 4);
            let ok = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));
            let val = ctx.read_op_u32(inst.dst2);
            let is_max = inst.opcode == Opcode::BufferAtomicFmax;
            emit_psb_fminmax(ctx, base_addr, ok, val, is_max, inst.dst);
        }
        Opcode::BufferAtomicAndX2
        | Opcode::BufferAtomicOrX2
        | Opcode::BufferAtomicXorX2
        | Opcode::BufferAtomicSwapX2 => {
            ctx.record_buffer_write_vsharp(inst.src[1]);
            let in_b = super::mem_bounds::check_buf_bounds(ctx, off64, total_bytes64, 8);
            let ok = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));
            let v_lo = ctx.read_op_u32_offset(inst.dst2, 0, false);
            let v_hi = ctx.read_op_u32_offset(inst.dst2, 1, false);
            let op32 = match inst.opcode {
                Opcode::BufferAtomicAndX2 => Opcode::BufferAtomicAnd,
                Opcode::BufferAtomicOrX2 => Opcode::BufferAtomicOr,
                Opcode::BufferAtomicSwapX2 => Opcode::BufferAtomicSwap,
                _ => Opcode::BufferAtomicXor,
            };
            emit_psb_bit_atomic_x2(ctx, base_addr, ok, v_lo, v_hi, op32, inst.dst);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

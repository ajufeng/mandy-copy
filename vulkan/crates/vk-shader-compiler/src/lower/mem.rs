//! Memory lowering (`SMEM`, `FLAT`/`GLOBAL`/`SCRATCH`, `MUBUF`/`MTBUF`).
//!
//! Enforces every M1 memory contract:
//! - BDA 64-bit addressing via `PhysicalStorageBuffer` (`U64` lowered to `uvec2` by Pass 2)
//! - Optional `--address-guard` null/range check BEFORE `lower_addr64`
//! - `SQ_RSRC_BUF.TYPE == 0` guard (`w3 < 0x4000_0000`) on `MUBUF`/`MTBUF`/`s_buffer_load*`

use vk_rdna_decode::{Encoding, MachineInst, Opcode, OperandKind, SpecialReg};
use vk_spv_ir::{ConstValue, InstFlags, MemoryAccess, Op, Scope, SelectionControl, ValueDef, ValueId};

use super::LowerCtx;
use super::mem_ds_exp::{emit_atomic_u32, lower_ds, lower_exp};
use super::mem_format::{BufAddrCtx, is_formatted_buffer_op, lower_formatted_buffer};
use crate::error::CompileError;

/// Dispatches `SMEM`, `FLAT`/`GLOBAL`/`SCRATCH`, `MUBUF`/`MTBUF`, `DS`, and `EXP`.
pub fn lower_mem(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    match inst.encoding {
        Encoding::Smem => lower_smem(ctx, inst),
        Encoding::Flat | Encoding::Global | Encoding::Scratch => lower_flat_global(ctx, inst),
        Encoding::Mubuf | Encoding::Mtbuf => lower_buffer(ctx, inst),
        Encoding::Ds => lower_ds(ctx, inst),
        Encoding::Exp => lower_exp(ctx, inst),
        other => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: other,
            opcode: inst.opcode,
        }),
    }
}

// ---------------------------------------------------------------------------
// BDA 64-bit PhysicalStorageBuffer helpers (lowered by Pass 2 `lower_addr64`)
// ---------------------------------------------------------------------------

pub(crate) fn build_bda_u64(
    ctx: &mut LowerCtx<'_>,
    base_lo: ValueId,
    base_hi: ValueId,
    offset_u64: ValueId,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let u64_ty = ctx.b.ty_u64();
    // Sign-extend 48-bit GPU virtual address (`base_hi[15:0]` -> `sext16`) before adding `heap_base`.
    let c0 = ctx.b.const_u32(0);
    let c16 = ctx.b.const_u32(16);
    let hi_i32 = ctx.b.bitcast(i32_ty, base_hi);
    let hi_sext_i = ctx.b.emit_val(
        i32_ty,
        InstFlags::NONE,
        Op::BitFieldSExtract {
            base: hi_i32,
            offset: c0,
            count: c16,
        },
    );
    let hi_sext = ctx.b.bitcast(u32_ty, hi_sext_i);
    let base64 = ctx.pack_u64(base_lo, hi_sext);
    let addr = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(base64, offset_u64));
    let (hb_lo, hb_hi) = ctx.abi.load_heap_base_pair(&mut ctx.b);
    let hb64 = ctx.pack_u64(hb_lo, hb_hi);
    ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(addr, hb64))
}

/// Exact 64-bit unsigned product `a * stride` where `stride < 2^14` (14-bit `SQ_RSRC_BUF.STRIDE`),
/// computed strictly in 32-bit halves (`p0 = (a & 0xFFFF) * stride`, `p1 = (a >> 16) * stride`)
/// so neither partial product can overflow `u32` and zero `Int64` capability is required.
fn mul_u32_by_stride_u64(ctx: &mut LowerCtx<'_>, a: ValueId, stride: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c16 = ctx.b.const_u32(16);
    let a_lo = ctx.b.bitwise_and(a, c_ffff);
    let a_hi = ctx.b.shift_right_logical(a, c16);
    let p0 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a_lo, stride));
    let p1 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a_hi, stride));
    let p1_lo_sh = ctx.b.shift_left(p1, c16);
    let p1_hi = ctx.b.shift_right_logical(p1, c16);
    let pair_ty = ctx.abi.ensure_carry_pair_ty(&mut ctx.b);
    let sum_st = ctx
        .b
        .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(p0, p1_lo_sh));
    let lo = ctx.b.composite_extract(u32_ty, sum_st, &[0]);
    let carry = ctx.b.composite_extract(u32_ty, sum_st, &[1]);
    let hi = ctx.b.iadd(p1_hi, carry);
    ctx.pack_u64(lo, hi)
}

fn address_guard_ok(ctx: &mut LowerCtx<'_>, addr_u64: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let u64_ty = ctx.b.ty_u64();
    let zero64 = ctx.b.const_u64(0);
    let c48 = ctx.b.const_u32(48);
    let non_null = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(addr_u64, zero64));
    let top = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ShiftRightLogical(addr_u64, c48));
    let in_canon = ctx.b.iequal(top, zero64);
    ctx.b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(non_null, in_canon))
}

pub(crate) fn psb_load_u32(
    ctx: &mut LowerCtx<'_>,
    addr_u64: ValueId,
    guard: Option<ValueId>,
    glc_dlc: bool,
) -> ValueId {
    ctx.uses_psb = true;
    if glc_dlc {
        ctx.has_coherent_mem_op = true;
    }
    let u32_ty = ctx.b.ty_u32();
    let full_guard = combine_addr_guard(ctx, addr_u64, guard);
    let do_load = |ctx: &mut LowerCtx<'_>| -> ValueId {
        let ptr_struct = ctx.b.emit_val(
            ctx.abi.psb_u32_ptr_ty,
            InstFlags::NONE,
            Op::ConvertUToPtr(addr_u64),
        );
        let c0 = ctx.b.const_u32(0);
        let elem_ptr = ctx.b.access_chain(
            ctx.abi.psb_u32_elem_ptr_ty,
            ptr_struct,
            &[c0],
            InstFlags::NONE,
        );
        ctx.b
            .load(u32_ty, elem_ptr, MemoryAccess::aligned(4), InstFlags::NONE)
    };

    if let Some(cond) = full_guard {
        if matches!(
            ctx.b.module().value(cond).def,
            ValueDef::Const(ConstValue::Bool(true))
        ) {
            return do_load(ctx);
        }
        let hdr_blk = ctx.b.current_block();
        let body_blk = ctx.b.create_block(Some("psb_ld_ok"));
        let merge_blk = ctx.b.create_block(Some("psb_ld_end"));
        ctx.b.set_lane_divergent_guard(body_blk, true);
        ctx.b.selection_merge(merge_blk, SelectionControl::None);
        ctx.b.branch_cond(cond, body_blk, merge_blk);

        ctx.b.switch_to_block(body_blk);
        let loaded = do_load(ctx);
        ctx.b.branch(merge_blk);

        ctx.b.switch_to_block(merge_blk);
        let zero = ctx.b.const_u32(0);
        ctx.b.phi(u32_ty, &[(loaded, body_blk), (zero, hdr_blk)])
    } else {
        do_load(ctx)
    }
}

/// Loads `count` consecutive 32-bit dwords from a bounds-checked buffer (`s_buffer_load_dwordx*`
/// or `buffer_load_dwordx*`) under a SINGLE `if (ok_0)` diamond when `!address_guard` and
/// `count > 1`.
///
/// Exactness proof:
/// - `off64` is bounded below `2^48`, so `dword_i` (`i >= 1`) can only be in bounds if `dword_0`
///   is in bounds (`ok_0 = base_guard && off64 + 4 <= total_bytes64`).
/// - Inside `if (ok_0)`, `base_addr` is guaranteed valid and mapped, and `rem64 = total_bytes64 - off64 >= 4`
///   cannot underflow.
/// - For each `i = 1..count`, `in_i = rem64 >= 4 * (i + 1)`. We load from
///   `safe_addr_i = base_addr + (in_i ? 4*i : 0)` (which is either the valid `dword_i` address or
///   the already-proven-valid `base_addr`, never OOB) and select `in_i ? raw_i : 0`.
fn psb_load_buffer_dwords(
    ctx: &mut LowerCtx<'_>,
    base_addr: ValueId,
    off64: ValueId,
    total_bytes64: ValueId,
    base_guard: ValueId,
    count: u8,
    glc_dlc: bool,
) -> Vec<ValueId> {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    if count <= 1 || ctx.key.address_guard {
        let mut out = Vec::with_capacity(usize::from(count));
        for i in 0..count {
            let off_i64 = if i == 0 {
                off64
            } else {
                let ci64 = ctx.b.const_u64(u64::from(i) * 4);
                ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, ci64))
            };
            let in_b = super::mem_bounds::check_buf_bounds(ctx, off_i64, total_bytes64, 4);
            let ok = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(base_guard, in_b));
            let addr = addr_plus_u64(ctx, base_addr, u64::from(i) * 4);
            out.push(psb_load_u32(ctx, addr, Some(ok), glc_dlc));
        }
        return out;
    }

    let in_0 = super::mem_bounds::check_buf_bounds(ctx, off64, total_bytes64, 4);
    let ok_0 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(base_guard, in_0));

    let hdr_blk = ctx.b.current_block();
    let body_blk = ctx.b.create_block(Some("psb_bld_ok"));
    let merge_blk = ctx.b.create_block(Some("psb_bld_end"));
    ctx.b.set_lane_divergent_guard(body_blk, true);
    ctx.b.selection_merge(merge_blk, SelectionControl::None);
    ctx.b.branch_cond(ok_0, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let mut loaded = Vec::with_capacity(usize::from(count));
    let v0 = psb_load_u32(ctx, base_addr, None, glc_dlc);
    loaded.push(v0);

    let rem64 = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(total_bytes64, off64));
    let c0_u32 = ctx.b.const_u32(0);
    for i in 1..count {
        let need_i = ctx.b.const_u64(u64::from(i + 1) * 4);
        let in_i = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(rem64, need_i));
        let delta_c = ctx.b.const_u32(u32::from(i) * 4);
        let delta_u32 = ctx.b.select(in_i, delta_c, c0_u32);
        let delta_u64 = ctx.zext_u32_to_u64(delta_u32);
        let safe_addr = ctx
            .b
            .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(base_addr, delta_u64));
        let raw_i = psb_load_u32(ctx, safe_addr, None, glc_dlc);
        loaded.push(ctx.b.select(in_i, raw_i, c0_u32));
    }
    ctx.b.branch(merge_blk);

    ctx.b.switch_to_block(merge_blk);
    let zero = ctx.b.const_u32(0);
    let mut out = Vec::with_capacity(usize::from(count));
    for v in loaded {
        out.push(ctx.b.phi(u32_ty, &[(v, body_blk), (zero, hdr_blk)]));
    }
    out
}

pub(crate) fn psb_store_u32(
    ctx: &mut LowerCtx<'_>,
    addr_u64: ValueId,
    val: ValueId,
    guard: Option<ValueId>,
    glc_dlc: bool,
) {
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    if glc_dlc {
        ctx.has_coherent_mem_op = true;
    }
    let full_guard = combine_addr_guard(ctx, addr_u64, guard);
    let do_store = |ctx: &mut LowerCtx<'_>| {
        let ptr_struct = ctx.b.emit_val(
            ctx.abi.psb_u32_ptr_ty,
            InstFlags::NONE,
            Op::ConvertUToPtr(addr_u64),
        );
        let c0 = ctx.b.const_u32(0);
        let elem_ptr = ctx.b.access_chain(
            ctx.abi.psb_u32_elem_ptr_ty,
            ptr_struct,
            &[c0],
            InstFlags::NONE,
        );
        ctx.b.store(elem_ptr, val, MemoryAccess::aligned(4));
    };

    if let Some(cond) = full_guard {
        if matches!(
            ctx.b.module().value(cond).def,
            ValueDef::Const(ConstValue::Bool(true))
        ) {
            do_store(ctx);
            return;
        }
        let body_blk = ctx.b.create_block(Some("psb_st_ok"));
        let merge_blk = ctx.b.create_block(Some("psb_st_end"));
        ctx.b.set_lane_divergent_guard(body_blk, true);
        ctx.b.selection_merge(merge_blk, SelectionControl::None);
        ctx.b.branch_cond(cond, body_blk, merge_blk);

        ctx.b.switch_to_block(body_blk);
        do_store(ctx);
        ctx.b.branch(merge_blk);

        ctx.b.switch_to_block(merge_blk);
    } else {
        do_store(ctx);
    }
}

pub(crate) fn combine_addr_guard(
    ctx: &mut LowerCtx<'_>,
    addr_u64: ValueId,
    extra: Option<ValueId>,
) -> Option<ValueId> {
    let bool_ty = ctx.b.ty_bool();
    let ag = if ctx.key.address_guard {
        Some(address_guard_ok(ctx, addr_u64))
    } else {
        None
    };
    match (extra, ag) {
        (Some(a), Some(b)) => Some(ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(a, b))),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

pub(crate) fn addr_plus_u64(ctx: &mut LowerCtx<'_>, base: ValueId, byte_delta: u64) -> ValueId {
    if byte_delta == 0 {
        base
    } else {
        let u64_ty = ctx.b.ty_u64();
        let cd = ctx.b.const_u64(byte_delta);
        ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(base, cd))
    }
}

// ---------------------------------------------------------------------------
// SMEM (`s_load_dword*`, `s_buffer_load_dword*`)
// ---------------------------------------------------------------------------

fn lower_smem(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let glc_dlc = flags.glc || flags.dlc;
    let u64_ty = ctx.b.ty_u64();

    match inst.opcode {
        Opcode::SDcacheInv
        | Opcode::SDcacheWb
        | Opcode::SDcacheDiscard
        | Opcode::SDcacheDiscardX2
        | Opcode::SGl1Inv
        | Opcode::SAtcProbe
        | Opcode::SAtcProbeBuffer => Ok(()),
        Opcode::SMemtime | Opcode::SMemrealtime => {
            super::mem_bounds::emit_read_clock(ctx, inst.dst);
            Ok(())
        }

        Opcode::SLoadDword
        | Opcode::SLoadDwordx2
        | Opcode::SLoadDwordx4
        | Opcode::SLoadDwordx8
        | Opcode::SLoadDwordx16 => {
            let count = super::mem_bounds::smem_dword_count(inst.opcode);
            let (base_lo, base_hi) = ctx.read_op_pair(inst.src[0]);
            let soff = if matches!(
                inst.src[1].kind(),
                OperandKind::SpecialReg {
                    reg: SpecialReg::Null | SpecialReg::Off,
                    ..
                } | OperandKind::None
            ) {
                ctx.b.const_u32(0)
            } else {
                ctx.read_op_u32(inst.src[1])
            };
            let imm_off = inst.src[2].imm_i32().unwrap_or(0);
            let soff64 = ctx.zext_u32_to_u64(soff);
            let imm64 = ctx.b.const_u64(imm_off as i64 as u64);
            let off_u64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(soff64, imm64));
            let base_addr = build_bda_u64(ctx, base_lo, base_hi, off_u64);
            for i in 0..count {
                let addr = addr_plus_u64(ctx, base_addr, u64::from(i) * 4);
                let v = psb_load_u32(ctx, addr, None, glc_dlc);
                ctx.write_op_u32_offset(inst.dst, i, v);
            }
            Ok(())
        }

        Opcode::SBufferLoadDword
        | Opcode::SBufferLoadDwordx2
        | Opcode::SBufferLoadDwordx4
        | Opcode::SBufferLoadDwordx8
        | Opcode::SBufferLoadDwordx16 => {
            let count = super::mem_bounds::smem_dword_count(inst.opcode);
            let w0 = ctx.read_op_u32_offset(inst.src[0], 0, false);
            let w1 = ctx.read_op_u32_offset(inst.src[0], 1, false);
            let w2 = ctx.read_op_u32_offset(inst.src[0], 2, false);
            let w3 = ctx.read_op_u32_offset(inst.src[0], 3, false);

            let c_type_lim = ctx.b.const_u32(0x4000_0000);
            let c_ffff = ctx.b.const_u32(0xFFFF);
            let is_buf = ctx.b.uless_than(w3, c_type_lim);
            let base_hi = ctx.b.bitwise_and(w1, c_ffff);

            let soff = if matches!(
                inst.src[1].kind(),
                OperandKind::SpecialReg {
                    reg: SpecialReg::Null | SpecialReg::Off,
                    ..
                } | OperandKind::None
            ) {
                ctx.b.const_u32(0)
            } else {
                ctx.read_op_u32(inst.src[1])
            };
            let imm_off = ctx.b.const_u32(inst.src[2].imm_i32().unwrap_or(0) as u32);
            let soff64 = ctx.zext_u32_to_u64(soff);
            let imm64 = ctx.zext_u32_to_u64(imm_off);
            let u64_ty = ctx.b.ty_u64();
            let off64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(soff64, imm64));
            let w2_64 = ctx.zext_u32_to_u64(w2);
            let base_addr = build_bda_u64(ctx, w0, base_hi, off64);
            let vals = psb_load_buffer_dwords(ctx, base_addr, off64, w2_64, is_buf, count, glc_dlc);
            for (i, v) in vals.into_iter().enumerate() {
                ctx.write_op_u32_offset(inst.dst, i as u8, v);
            }
            Ok(())
        }

        _ => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: inst.encoding,
            opcode: inst.opcode,
        }),
    }
}

// ---------------------------------------------------------------------------
// FLAT / GLOBAL / SCRATCH
// ---------------------------------------------------------------------------

fn lower_flat_global(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let glc_dlc = flags.glc || flags.dlc;
    let u64_ty = ctx.b.ty_u64();
    let imm_off = inst.src[3].imm_i32().unwrap_or(0) as i64 as u64;
    let imm_u64 = ctx.b.const_u64(imm_off);

    let saddr_is_off = matches!(
        inst.src[2].kind(),
        OperandKind::None
            | OperandKind::SpecialReg {
                reg: SpecialReg::Off | SpecialReg::Null,
                ..
            }
    );

    let base_addr = if saddr_is_off {
        let (vlo, vhi) = ctx.read_op_pair(inst.src[0]);
        build_bda_u64(ctx, vlo, vhi, imm_u64)
    } else {
        let (slo, shi) = ctx.read_op_pair(inst.src[2]);
        let voff = ctx.read_op_u32(inst.src[0]);
        let voff64 = ctx.zext_u32_to_u64(voff);
        let tot_off = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(voff64, imm_u64));
        build_bda_u64(ctx, slo, shi, tot_off)
    };

    let active = ctx.read_active();
    if super::mem_vmem_ext::try_lower_flat_global_ext(ctx, inst, base_addr, active, glc_dlc)? {
        return Ok(());
    }
    match inst.opcode {
        Opcode::GlobalLoadDword
        | Opcode::GlobalLoadDwordx2
        | Opcode::GlobalLoadDwordx3
        | Opcode::GlobalLoadDwordx4
        | Opcode::FlatLoadDword
        | Opcode::FlatLoadDwordx2
        | Opcode::FlatLoadDwordx3
        | Opcode::FlatLoadDwordx4 => {
            let count = match inst.opcode {
                Opcode::GlobalLoadDword | Opcode::FlatLoadDword => 1u8,
                Opcode::GlobalLoadDwordx2 | Opcode::FlatLoadDwordx2 => 2,
                Opcode::GlobalLoadDwordx3 | Opcode::FlatLoadDwordx3 => 3,
                _ => 4,
            };
            let active_always_true = matches!(
                ctx.b.module().value(active).def,
                ValueDef::Const(ConstValue::Bool(true))
            );
            if count > 1 && !ctx.key.address_guard && !active_always_true {
                let u32_ty = ctx.b.ty_u32();
                let hdr_blk = ctx.b.current_block();
                let body_blk = ctx.b.create_block(Some("psb_gld_ok"));
                let merge_blk = ctx.b.create_block(Some("psb_gld_end"));
                ctx.b.set_lane_divergent_guard(body_blk, true);
                ctx.b.selection_merge(merge_blk, SelectionControl::None);
                ctx.b.branch_cond(active, body_blk, merge_blk);

                ctx.b.switch_to_block(body_blk);
                let mut loaded = Vec::with_capacity(usize::from(count));
                for i in 0..count {
                    let addr = addr_plus_u64(ctx, base_addr, u64::from(i) * 4);
                    loaded.push(psb_load_u32(ctx, addr, None, glc_dlc));
                }
                ctx.b.branch(merge_blk);

                ctx.b.switch_to_block(merge_blk);
                let zero = ctx.b.const_u32(0);
                let mut merged_vals = Vec::with_capacity(loaded.len());
                for v in loaded {
                    merged_vals.push(ctx.b.phi(u32_ty, &[(v, body_blk), (zero, hdr_blk)]));
                }
                for (i, merged) in merged_vals.into_iter().enumerate() {
                    ctx.write_op_u32_offset(inst.dst, i as u8, merged);
                }
            } else {
                for i in 0..count {
                    let addr = addr_plus_u64(ctx, base_addr, u64::from(i) * 4);
                    let val = psb_load_u32(ctx, addr, Some(active), glc_dlc);
                    ctx.write_op_u32_offset(inst.dst, i, val);
                }
            }
            Ok(())
        }
        Opcode::GlobalStoreDword
        | Opcode::GlobalStoreDwordx2
        | Opcode::GlobalStoreDwordx3
        | Opcode::GlobalStoreDwordx4
        | Opcode::FlatStoreDword
        | Opcode::FlatStoreDwordx2
        | Opcode::FlatStoreDwordx3
        | Opcode::FlatStoreDwordx4 => {
            ctx.buf_write_dynamic = true;
            let count = match inst.opcode {
                Opcode::GlobalStoreDword | Opcode::FlatStoreDword => 1u8,
                Opcode::GlobalStoreDwordx2 | Opcode::FlatStoreDwordx2 => 2,
                Opcode::GlobalStoreDwordx3 | Opcode::FlatStoreDwordx3 => 3,
                _ => 4,
            };
            let active_always_true = matches!(
                ctx.b.module().value(active).def,
                ValueDef::Const(ConstValue::Bool(true))
            );
            if count > 1 && !ctx.key.address_guard && !active_always_true {
                let mut vals = Vec::with_capacity(usize::from(count));
                for i in 0..count {
                    vals.push(ctx.read_op_u32_offset(inst.src[1], i, false));
                }
                let body_blk = ctx.b.create_block(Some("psb_gst_ok"));
                let merge_blk = ctx.b.create_block(Some("psb_gst_end"));
                ctx.b.set_lane_divergent_guard(body_blk, true);
                ctx.b.selection_merge(merge_blk, SelectionControl::None);
                ctx.b.branch_cond(active, body_blk, merge_blk);

                ctx.b.switch_to_block(body_blk);
                for (i, v) in vals.into_iter().enumerate() {
                    let addr = addr_plus_u64(ctx, base_addr, u64::from(i as u8) * 4);
                    psb_store_u32(ctx, addr, v, None, glc_dlc);
                }
                ctx.b.branch(merge_blk);
                ctx.b.switch_to_block(merge_blk);
            } else {
                for i in 0..count {
                    let addr = addr_plus_u64(ctx, base_addr, u64::from(i) * 4);
                    let v = ctx.read_op_u32_offset(inst.src[1], i, false);
                    psb_store_u32(ctx, addr, v, Some(active), glc_dlc);
                }
            }
            Ok(())
        }
        Opcode::GlobalLoadUbyte
        | Opcode::GlobalLoadSbyte
        | Opcode::GlobalLoadUshort
        | Opcode::GlobalLoadSshort
        | Opcode::FlatLoadUbyte
        | Opcode::FlatLoadSbyte
        | Opcode::FlatLoadUshort
        | Opcode::FlatLoadSshort => {
            let u32_ty = ctx.b.ty_u32();
            let i32_ty = ctx.b.ty_i32();
            let mask_not3 = ctx.b.const_u64(!3u64);
            let mask_3 = ctx.b.const_u64(3u64);
            let c3 = ctx.b.const_u32(3);
            let aligned_addr = ctx
                .b
                .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(base_addr, mask_not3));
            let byte_off64 = ctx
                .b
                .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(base_addr, mask_3));
            let byte_off = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(byte_off64));
            let bit_off = ctx.b.shift_left(byte_off, c3);
            let word = psb_load_u32(ctx, aligned_addr, Some(active), glc_dlc);
            let (width, signed) = match inst.opcode {
                Opcode::GlobalLoadUbyte | Opcode::FlatLoadUbyte => (8, false),
                Opcode::GlobalLoadSbyte | Opcode::FlatLoadSbyte => (8, true),
                Opcode::GlobalLoadUshort | Opcode::FlatLoadUshort => (16, false),
                _ => (16, true),
            };
            let cw = ctx.b.const_u32(width);
            let res = if width == 16 {
                // Handle byte offset 3 crossing into `aligned_addr + 4` without SPIR-V UB
                // (`offset + count > 32` is UB in OpBitField{U,S}Extract).
                let c0 = ctx.b.const_u32(0);
                let c8 = ctx.b.const_u32(8);
                let c24 = ctx.b.const_u32(24);
                let c_ff = ctx.b.const_u32(0xFF);
                let is_cross = ctx.b.iequal(byte_off, c3);
                let safe_off = ctx.b.select(is_cross, c0, bit_off);
                let normal_u16 = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldUExtract {
                        base: word,
                        offset: safe_off,
                        count: cw,
                    },
                );
                let next_addr = addr_plus_u64(ctx, aligned_addr, 4);
                let bool_ty = ctx.b.ty_bool();
                let load_next = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, is_cross));
                let next_word = psb_load_u32(ctx, next_addr, Some(load_next), glc_dlc);
                let lo_byte = ctx.b.shift_right_logical(word, c24);
                let hi_byte = ctx.b.bitwise_and(next_word, c_ff);
                let hi_sh = ctx.b.shift_left(hi_byte, c8);
                let cross_u16 = ctx.b.bitwise_or(lo_byte, hi_sh);
                let raw16 = ctx.b.select(is_cross, cross_u16, normal_u16);
                if signed {
                    let ri = ctx.b.bitcast(i32_ty, raw16);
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
                    raw16
                }
            } else if signed {
                let wi = ctx.b.bitcast(i32_ty, word);
                let ex = ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: wi,
                        offset: bit_off,
                        count: cw,
                    },
                );
                ctx.b.bitcast(u32_ty, ex)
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
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::GlobalAtomicAdd
        | Opcode::GlobalAtomicSub
        | Opcode::GlobalAtomicSwap
        | Opcode::GlobalAtomicSmin
        | Opcode::GlobalAtomicUmin
        | Opcode::GlobalAtomicSmax
        | Opcode::GlobalAtomicUmax
        | Opcode::GlobalAtomicAnd
        | Opcode::GlobalAtomicOr
        | Opcode::GlobalAtomicXor
        | Opcode::FlatAtomicAdd
        | Opcode::FlatAtomicSub
        | Opcode::FlatAtomicSwap
        | Opcode::FlatAtomicSmin
        | Opcode::FlatAtomicUmin
        | Opcode::FlatAtomicSmax
        | Opcode::FlatAtomicUmax
        | Opcode::FlatAtomicAnd
        | Opcode::FlatAtomicOr
        | Opcode::FlatAtomicXor => {
            ctx.uses_psb = true;
            ctx.has_mem_write = true;
            ctx.has_coherent_mem_op = true;
            ctx.buf_write_dynamic = true;
            let val = ctx.read_op_u32(inst.src[1]);
            let guard = super::mem_bounds::atomic_aligned_guard(ctx, base_addr, active, 3);
            let u32_ty = ctx.b.ty_u32();
            let hdr_blk = ctx.b.current_block();
            let body_blk = ctx.b.create_block(Some("gatom_ok"));
            let merge_blk = ctx.b.create_block(Some("gatom_end"));
            ctx.b.set_lane_divergent_guard(body_blk, true);
            ctx.b.selection_merge(merge_blk, SelectionControl::None);
            ctx.b.branch_cond(guard, body_blk, merge_blk);

            ctx.b.switch_to_block(body_blk);
            let ptr_st = ctx.b.emit_val(
                ctx.abi.psb_u32_ptr_ty,
                InstFlags::NONE,
                Op::ConvertUToPtr(base_addr),
            );
            let c0 = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.access_chain(
                ctx.abi.psb_u32_elem_ptr_ty,
                ptr_st,
                &[c0],
                InstFlags::NONE,
            );
            let atom_res = emit_atomic_u32(ctx, inst.opcode, elem_ptr, Scope::Device, val);
            ctx.b.branch(merge_blk);

            ctx.b.switch_to_block(merge_blk);
            let zero = ctx.b.const_u32(0);
            let merged = ctx.b.phi(u32_ty, &[(atom_res, body_blk), (zero, hdr_blk)]);
            if !inst.dst.is_none() {
                ctx.write_op_u32(inst.dst, merged);
            }
            Ok(())
        }
        _ => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: inst.encoding,
            opcode: inst.opcode,
        }),
    }
}

// ---------------------------------------------------------------------------
// MUBUF / MTBUF (with mandatory `SQ_RSRC_BUF.TYPE == 0` guard!)
// ---------------------------------------------------------------------------

fn lower_buffer(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let glc_dlc = flags.glc || flags.dlc;
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();

    let w0 = ctx.read_op_u32_offset(inst.src[1], 0, false);
    let w1 = ctx.read_op_u32_offset(inst.src[1], 1, false);
    let w2 = ctx.read_op_u32_offset(inst.src[1], 2, false);
    let w3 = ctx.read_op_u32_offset(inst.src[1], 3, false);

    // HARD INVARIANT: `SQ_RSRC_BUF.TYPE == 0` guard (`w3 < 0x4000_0000`).
    let c_type_lim = ctx.b.const_u32(0x4000_0000);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c16 = ctx.b.const_u32(16);
    let c_3fff = ctx.b.const_u32(0x3FFF);
    let is_buf = ctx.b.uless_than(w3, c_type_lim);
    let base_hi = ctx.b.bitwise_and(w1, c_ffff);
    let w1_hi = ctx.b.shift_right_logical(w1, c16);
    let stride = ctx.b.bitwise_and(w1_hi, c_3fff);

    let u64_ty = ctx.b.ty_u64();
    let mut off64 = ctx.b.const_u64(u64::from(inst.src[3].imm_i32().unwrap_or(0) as u32));
    if !matches!(
        inst.src[2].kind(),
        OperandKind::None
            | OperandKind::SpecialReg {
                reg: SpecialReg::Off | SpecialReg::Null,
                ..
            }
    ) {
        let soff = ctx.read_op_u32(inst.src[2]);
        let soff64 = ctx.zext_u32_to_u64(soff);
        off64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, soff64));
    }
    if flags.idxen && flags.offen {
        let vidx = ctx.read_op_u32_offset(inst.src[0], 0, false);
        let voff = ctx.read_op_u32_offset(inst.src[0], 1, false);
        let prod64 = mul_u32_by_stride_u64(ctx, vidx, stride);
        let voff64 = ctx.zext_u32_to_u64(voff);
        off64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, prod64));
        off64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, voff64));
    } else if flags.idxen {
        let vidx = ctx.read_op_u32(inst.src[0]);
        let prod64 = mul_u32_by_stride_u64(ctx, vidx, stride);
        off64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, prod64));
    } else if flags.offen {
        let voff = ctx.read_op_u32(inst.src[0]);
        let voff64 = ctx.zext_u32_to_u64(voff);
        off64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, voff64));
    }

    let active = ctx.read_active();
    let act_buf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, is_buf));

    let c0 = ctx.b.const_u32(0);
    let stride_zero = ctx.b.iequal(stride, c0);
    let w2_64 = ctx.zext_u32_to_u64(w2);
    let rec_x_stride64 = mul_u32_by_stride_u64(ctx, w2, stride);
    let total_bytes64 = ctx.b.select(stride_zero, w2_64, rec_x_stride64);

    let base_addr = build_bda_u64(ctx, w0, base_hi, off64);

    if is_formatted_buffer_op(inst.opcode) {
        let buf_ctx = BufAddrCtx {
            w3,
            off64,
            total_bytes64,
            base_addr,
            act_buf,
            glc_dlc,
        };
        return lower_formatted_buffer(ctx, inst, &buf_ctx);
    }

    if super::mem_vmem_ext::try_lower_buffer_ext(
        ctx,
        inst,
        base_addr,
        off64,
        total_bytes64,
        act_buf,
        glc_dlc,
    )? {
        return Ok(());
    }

    match inst.opcode {
        Opcode::BufferLoadDword
        | Opcode::BufferLoadDwordx2
        | Opcode::BufferLoadDwordx3
        | Opcode::BufferLoadDwordx4 => {
            let count = match inst.opcode {
                Opcode::BufferLoadDword => 1u8,
                Opcode::BufferLoadDwordx2 => 2,
                Opcode::BufferLoadDwordx3 => 3,
                _ => 4,
            };
            let vals = psb_load_buffer_dwords(
                ctx,
                base_addr,
                off64,
                total_bytes64,
                act_buf,
                count,
                glc_dlc,
            );
            for (i, val) in vals.into_iter().enumerate() {
                ctx.write_op_u32_offset(inst.dst, i as u8, val);
            }
            Ok(())
        }
        Opcode::BufferStoreDword
        | Opcode::BufferStoreDwordx2
        | Opcode::BufferStoreDwordx3
        | Opcode::BufferStoreDwordx4 => {
            ctx.record_buffer_write_vsharp(inst.src[1]);
            let count = match inst.opcode {
                Opcode::BufferStoreDword => 1u8,
                Opcode::BufferStoreDwordx2 => 2,
                Opcode::BufferStoreDwordx3 => 3,
                _ => 4,
            };
            for i in 0..count {
                let ci64 = ctx.b.const_u64(u64::from(i) * 4);
                let off_i64 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, ci64));
                let in_b = super::mem_bounds::check_buf_bounds(ctx, off_i64, total_bytes64, 4);
                let ok = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));
                let addr = addr_plus_u64(ctx, base_addr, u64::from(i) * 4);
                let val = ctx.read_op_u32_offset(inst.dst2, i, false);
                psb_store_u32(ctx, addr, val, Some(ok), glc_dlc);
            }
            Ok(())
        }
        Opcode::BufferAtomicAdd
        | Opcode::BufferAtomicSub
        | Opcode::BufferAtomicSwap
        | Opcode::BufferAtomicSmin
        | Opcode::BufferAtomicUmin
        | Opcode::BufferAtomicSmax
        | Opcode::BufferAtomicUmax
        | Opcode::BufferAtomicAnd
        | Opcode::BufferAtomicOr
        | Opcode::BufferAtomicXor => {
            ctx.uses_psb = true;
            ctx.has_mem_write = true;
            ctx.has_coherent_mem_op = true;
            ctx.record_buffer_write_vsharp(inst.src[1]);
            let in_b = super::mem_bounds::check_buf_bounds(ctx, off64, total_bytes64, 4);
            let ok = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));
            let guard = super::mem_bounds::atomic_aligned_guard(ctx, base_addr, ok, 3);
            let val = ctx.read_op_u32(inst.dst2);

            let hdr_blk = ctx.b.current_block();
            let body_blk = ctx.b.create_block(Some("batom_ok"));
            let merge_blk = ctx.b.create_block(Some("batom_end"));
            ctx.b.set_lane_divergent_guard(body_blk, true);
            ctx.b.selection_merge(merge_blk, SelectionControl::None);
            ctx.b.branch_cond(guard, body_blk, merge_blk);

            ctx.b.switch_to_block(body_blk);
            let ptr_st = ctx.b.emit_val(
                ctx.abi.psb_u32_ptr_ty,
                InstFlags::NONE,
                Op::ConvertUToPtr(base_addr),
            );
            let c0_idx = ctx.b.const_u32(0);
            let elem_ptr = ctx.b.access_chain(
                ctx.abi.psb_u32_elem_ptr_ty,
                ptr_st,
                &[c0_idx],
                InstFlags::NONE,
            );
            let atom_res = emit_atomic_u32(ctx, inst.opcode, elem_ptr, Scope::Device, val);
            ctx.b.branch(merge_blk);

            ctx.b.switch_to_block(merge_blk);
            let zero = ctx.b.const_u32(0);
            let merged = ctx.b.phi(u32_ty, &[(atom_res, body_blk), (zero, hdr_blk)]);
            if !inst.dst.is_none() {
                ctx.write_op_u32(inst.dst, merged);
            }
            Ok(())
        }
        Opcode::BufferGl0Inv | Opcode::BufferGl1Inv => Ok(()),
        _ => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: inst.encoding,
            opcode: inst.opcode,
        }),
    }
}

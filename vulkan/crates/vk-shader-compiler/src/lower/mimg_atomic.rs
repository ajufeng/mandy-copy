//! Image atomic lowering (`image_atomic_*`):
//! - 32-bit 2D (`R32ui`, Set 0 Binding 4) and 3D (`R32ui`, Set 0 Binding 7) atomics, including
//!   structured CAS loops for `inc`, `dec`, `fmin`, `fmax`, and `fcmpswap`.
//! - 64-bit 2D (`R64ui`, Set 0 Binding 29) atomics (`dmask:0x3` 2-VGPR or `cmpswap` `dmask:0xF`
//!   4-VGPR) via `OpImageTexelPointer` + 64-bit `OpAtomic*` (`Int64` + `Int64Atomics` + `Int64ImageEXT`).

use vk_rdna_decode::{MachineInst, Opcode};
use vk_spv_ir::{
    GlslOp, InstFlags, LoopControl, MemorySemantics, Op, Scope, SelectionControl, StorageClass,
    ValueId,
};

use super::LowerCtx;
use super::mimg::{read_mimg_addr_vgprs, unpack_a16_uints};
use super::mimg_desc::{desc_storage_index, lookup_tsharp, mimg_dim_info};
use crate::error::CompileError;

/// Lowers any `image_atomic_*` instruction (32-bit Binding 4/7 or 64-bit `R64ui` Binding 29).
pub fn lower_image_atomic(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let dim = mimg_dim_info(flags.dim);
    let is_3d = dim.raw_dim == 2;
    let is_2d = dim.raw_dim == 1;
    if !is_2d && !is_3d {
        return Err(CompileError::UnsupportedFeature {
            pc: inst.pc,
            detail: format!("image_atomic on unsupported dim {}", dim.raw_dim),
        });
    }

    let is_cmpswap = matches!(
        inst.opcode,
        Opcode::ImageAtomicCmpswap | Opcode::ImageAtomicFcmpswap
    );
    let dmask = if flags.dmask == 0 { 0x1 } else { flags.dmask };
    let is_64bit = (inst.opcode == Opcode::ImageAtomicCmpswap && dmask == 0xF)
        || (dmask == 0x3
            && !matches!(
                inst.opcode,
                Opcode::ImageAtomicCmpswap
                    | Opcode::ImageAtomicFcmpswap
                    | Opcode::ImageAtomicInc
                    | Opcode::ImageAtomicDec
                    | Opcode::ImageAtomicFmin
                    | Opcode::ImageAtomicFmax
            ));

    if is_64bit && is_3d {
        return Err(CompileError::UnsupportedFeature {
            pc: inst.pc,
            detail: "64-bit 3D image_atomic is unsupported".to_string(),
        });
    }

    let mut raw_coords = read_mimg_addr_vgprs(ctx, inst);
    if flags.a16 {
        raw_coords = unpack_a16_uints(ctx, &raw_coords);
    }
    let nc = if is_3d { 3usize } else { 2usize };
    if raw_coords.len() < nc {
        return Err(CompileError::Lowering {
            pc: inst.pc,
            detail: format!("image_atomic needs {nc} coordinate components, got {}", raw_coords.len()),
        });
    }

    let i32_ty = ctx.b.ty_i32();
    let coord_vec_ty = ctx.b.ty_vec(i32_ty, nc as u8);
    let coord_elems: Vec<ValueId> = raw_coords[..nc]
        .iter()
        .map(|&u| ctx.b.bitcast(i32_ty, u))
        .collect();
    let iv = ctx.b.composite_construct(coord_vec_ty, &coord_elems);

    let desc = lookup_tsharp(ctx, inst.src[1], flags.r128);
    let idx = desc_storage_index(ctx, desc, dim);

    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;

    if is_64bit {
        lower_image_atomic_64(ctx, inst, iv, idx, desc.non_uniform)
    } else {
        let binding = if is_3d { 7 } else { 4 };
        lower_image_atomic_32(ctx, inst, binding, iv, idx, desc.non_uniform, is_cmpswap)
    }
}

/// 64-bit 2D `R64ui` image atomic on Set 0 Binding 29 (`Int64` + `Int64Atomics` + `Int64ImageEXT`).
fn lower_image_atomic_64(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    iv: ValueId,
    idx: ValueId,
    non_uniform: bool,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let data_op = inst.src[2];
    let val_lo = ctx.read_op_u32_offset(data_op, 0, false);
    let val_hi = ctx.read_op_u32_offset(data_op, 1, false);
    let val64 = ctx.pack_u64(val_lo, val_hi);
    let cmp64 = if inst.opcode == Opcode::ImageAtomicCmpswap {
        let cmp_lo = ctx.read_op_u32_offset(data_op, 2, false);
        let cmp_hi = ctx.read_op_u32_offset(data_op, 3, false);
        Some(ctx.pack_u64(cmp_lo, cmp_hi))
    } else {
        None
    };

    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let img_ptr_u64 = ctx.b.ty_ptr(StorageClass::Image, u64_ty);
    let c0_u32 = ctx.b.const_u32(0);
    let c0_u64 = ctx.b.const_u64(0);
    let active = ctx.read_active();

    let hdr_blk = ctx.b.current_block();
    let do_blk = ctx.b.create_block(Some("img64_atom_do"));
    let end_blk = ctx.b.create_block(Some("img64_atom_end"));
    ctx.b.set_lane_divergent_guard(do_blk, true);
    ctx.b.selection_merge(end_blk, SelectionControl::None);
    ctx.b.branch_cond(active, do_blk, end_blk);

    ctx.b.switch_to_block(do_blk);
    let (img_arr_ptr, _) = ctx
        .abi
        .access_bindless_ptr(&mut ctx.b, 29, 0, idx, non_uniform);
    let tp_flags = if non_uniform {
        InstFlags::NON_UNIFORM
    } else {
        InstFlags::NONE
    };
    let tp = ctx.b.emit_val(
        img_ptr_u64,
        tp_flags,
        Op::ImageTexelPointer {
            image_ptr: img_arr_ptr,
            coord: iv,
            sample: c0_u32,
        },
    );
    let old64 = if let Some(cmp) = cmp64 {
        ctx.b.emit_val(
            u64_ty,
            InstFlags::NONE,
            Op::AtomicCompareExchange {
                ptr: tp,
                scope: Scope::Device,
                equal_sem: MemorySemantics::NONE,
                unequal_sem: MemorySemantics::NONE,
                value: val64,
                comparator: cmp,
            },
        )
    } else {
        emit_image_atomic_rmw(ctx, inst.opcode, u64_ty, tp, val64)?
    };
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
    let merged64 = ctx.b.phi(u64_ty, &[(old64, do_blk), (c0_u64, hdr_blk)]);
    if flags.glc && !inst.dst.is_none() {
        let c32 = ctx.b.const_u32(32);
        let olo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(merged64));
        let ohi64 = ctx
            .b
            .emit_val(u64_ty, InstFlags::NONE, Op::ShiftRightLogical(merged64, c32));
        let ohi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(ohi64));
        ctx.write_op_u32_offset(inst.dst, 0, olo);
        ctx.write_op_u32_offset(inst.dst, 1, ohi);
        if flags.tfe {
            ctx.write_op_u32_offset(inst.dst, 2, c0_u32);
        }
    }
    Ok(())
}

/// 32-bit 2D (Binding 4) or 3D (Binding 7) `R32ui` image atomic.
fn lower_image_atomic_32(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    binding: u32,
    iv: ValueId,
    idx: ValueId,
    non_uniform: bool,
    is_cmpswap: bool,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let data_op = inst.src[2];
    let val = ctx.read_op_u32_offset(data_op, 0, false);
    let cmpv = if is_cmpswap {
        Some(ctx.read_op_u32_offset(data_op, 1, false))
    } else {
        None
    };

    let u32_ty = ctx.b.ty_u32();
    let img_ptr_u32 = ctx.b.ty_ptr(StorageClass::Image, u32_ty);
    let c0 = ctx.b.const_u32(0);
    let active = ctx.read_active();

    let hdr_blk = ctx.b.current_block();
    let do_blk = ctx.b.create_block(Some("img32_atom_do"));
    let end_blk = ctx.b.create_block(Some("img32_atom_end"));
    ctx.b.set_lane_divergent_guard(do_blk, true);
    ctx.b.selection_merge(end_blk, SelectionControl::None);
    ctx.b.branch_cond(active, do_blk, end_blk);

    ctx.b.switch_to_block(do_blk);
    let (img_arr_ptr, _) = ctx
        .abi
        .access_bindless_ptr(&mut ctx.b, binding, 0, idx, non_uniform);
    let tp_flags = if non_uniform {
        InstFlags::NON_UNIFORM
    } else {
        InstFlags::NONE
    };
    let tp = ctx.b.emit_val(
        img_ptr_u32,
        tp_flags,
        Op::ImageTexelPointer {
            image_ptr: img_arr_ptr,
            coord: iv,
            sample: c0,
        },
    );

    let old = match inst.opcode {
        Opcode::ImageAtomicCmpswap => ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::AtomicCompareExchange {
                ptr: tp,
                scope: Scope::Device,
                equal_sem: MemorySemantics::NONE,
                unequal_sem: MemorySemantics::NONE,
                value: val,
                comparator: cmpv.unwrap_or(c0),
            },
        ),
        Opcode::ImageAtomicInc
        | Opcode::ImageAtomicDec
        | Opcode::ImageAtomicFmin
        | Opcode::ImageAtomicFmax => emit_image_cas_loop_32(ctx, inst.opcode, tp, val),
        Opcode::ImageAtomicFcmpswap => emit_image_fcmpswap_loop_32(ctx, tp, val, cmpv.unwrap_or(c0)),
        _ => emit_image_atomic_rmw(ctx, inst.opcode, u32_ty, tp, val)?,
    };
    let done_blk = ctx.b.current_block();
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
    let merged = ctx.b.phi(u32_ty, &[(old, done_blk), (c0, hdr_blk)]);
    if flags.glc && !inst.dst.is_none() {
        ctx.write_op_u32_offset(inst.dst, 0, merged);
        if flags.tfe {
            ctx.write_op_u32_offset(inst.dst, 1, c0);
        }
    }
    Ok(())
}

fn emit_image_atomic_rmw(
    ctx: &mut LowerCtx<'_>,
    opcode: Opcode,
    ty: vk_spv_ir::TypeId,
    ptr: ValueId,
    value: ValueId,
) -> Result<ValueId, CompileError> {
    let scope = Scope::Device;
    let semantics = MemorySemantics::NONE;
    let op = match opcode {
        Opcode::ImageAtomicSwap => Op::AtomicExchange {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicAdd => Op::AtomicIAdd {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicSub => Op::AtomicISub {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicSmin => Op::AtomicSMin {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicUmin => Op::AtomicUMin {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicSmax => Op::AtomicSMax {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicUmax => Op::AtomicUMax {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicAnd => Op::AtomicAnd {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicOr => Op::AtomicOr {
            ptr,
            scope,
            semantics,
            value,
        },
        Opcode::ImageAtomicXor => Op::AtomicXor {
            ptr,
            scope,
            semantics,
            value,
        },
        other => {
            return Err(CompileError::UnsupportedOpcode {
                pc: 0,
                encoding: vk_rdna_decode::Encoding::Mimg,
                opcode: other,
            });
        }
    };
    Ok(ctx.b.emit_val(ty, InstFlags::NONE, op))
}

fn emit_image_cas_loop_32(
    ctx: &mut LowerCtx<'_>,
    opcode: Opcode,
    tp: ValueId,
    val: ValueId,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);

    let init = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicLoad {
            ptr: tp,
            scope: Scope::Device,
            semantics: MemorySemantics::NONE,
        },
    );
    let (_, cur_var) = ctx.b.add_local_var(u32_ty, Some("img_cas_cur"));
    ctx.b.store(cur_var, init, vk_spv_ir::MemoryAccess::NONE);

    let hdr = ctx.b.create_block(Some("img_cas_hdr"));
    let body = ctx.b.create_block(Some("img_cas_body"));
    let cont = ctx.b.create_block(Some("img_cas_cont"));
    let exit = ctx.b.create_block(Some("img_cas_exit"));
    ctx.b.set_lane_divergent_guard(hdr, true);
    ctx.b.set_lane_divergent_guard(body, true);
    ctx.b.set_lane_divergent_guard(cont, true);
    ctx.b.set_lane_divergent_guard(exit, true);

    ctx.b.branch(hdr);
    ctx.b.switch_to_block(hdr);
    ctx.b.loop_merge(exit, cont, LoopControl::None);
    ctx.b.branch(body);

    ctx.b.switch_to_block(body);
    let cur = ctx
        .b
        .load(u32_ty, cur_var, vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
    let new_u = match opcode {
        Opcode::ImageAtomicInc => {
            let wrap = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(cur, val));
            let step = ctx.b.iadd(cur, c1);
            ctx.b.select(wrap, c0, step)
        }
        Opcode::ImageAtomicDec => {
            let is_z = ctx.b.iequal(cur, c0);
            let gt = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(cur, val));
            let wrap = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_z, gt));
            let step = ctx.b.isub(cur, c1);
            ctx.b.select(wrap, val, step)
        }
        Opcode::ImageAtomicFmin | Opcode::ImageAtomicFmax => {
            let cur_f = ctx.b.bitcast(f32_ty, cur);
            let val_f = ctx.b.bitcast(f32_ty, val);
            let glsl_op = if opcode == Opcode::ImageAtomicFmin {
                GlslOp::NMin
            } else {
                GlslOp::NMax
            };
            let new_f = ctx
                .b
                .glsl(f32_ty, glsl_op, &[cur_f, val_f], InstFlags::NONE);
            ctx.b.bitcast(u32_ty, new_f)
        }
        _ => cur,
    };

    let got = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicCompareExchange {
            ptr: tp,
            scope: Scope::Device,
            equal_sem: MemorySemantics::NONE,
            unequal_sem: MemorySemantics::NONE,
            value: new_u,
            comparator: cur,
        },
    );
    let done = ctx.b.iequal(got, cur);
    ctx.b.store(cur_var, got, vk_spv_ir::MemoryAccess::NONE);
    ctx.b.branch_cond(done, exit, cont);

    ctx.b.switch_to_block(cont);
    ctx.b.branch(hdr);

    ctx.b.switch_to_block(exit);
    ctx.b
        .load(u32_ty, cur_var, vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE)
}

fn emit_image_fcmpswap_loop_32(
    ctx: &mut LowerCtx<'_>,
    tp: ValueId,
    val: ValueId,
    cmpv: ValueId,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let c_inf = ctx.b.const_u32(0x7F80_0000);

    let abs_cmp = ctx.b.bitwise_and(cmpv, c_abs);
    let nan_cmp = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(abs_cmp, c_inf));

    let init = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicLoad {
            ptr: tp,
            scope: Scope::Device,
            semantics: MemorySemantics::NONE,
        },
    );
    let (_, cur_var) = ctx.b.add_local_var(u32_ty, Some("img_fcmp_cur"));
    ctx.b.store(cur_var, init, vk_spv_ir::MemoryAccess::NONE);

    let hdr = ctx.b.create_block(Some("img_fcmp_hdr"));
    let body = ctx.b.create_block(Some("img_fcmp_body"));
    let try_blk = ctx.b.create_block(Some("img_fcmp_try"));
    let cont = ctx.b.create_block(Some("img_fcmp_cont"));
    let exit = ctx.b.create_block(Some("img_fcmp_exit"));
    for b in [hdr, body, try_blk, cont, exit] {
        ctx.b.set_lane_divergent_guard(b, true);
    }

    ctx.b.branch(hdr);
    ctx.b.switch_to_block(hdr);
    ctx.b.loop_merge(exit, cont, LoopControl::None);
    ctx.b.branch(body);

    ctx.b.switch_to_block(body);
    let cur = ctx
        .b
        .load(u32_ty, cur_var, vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
    let abs_cur = ctx.b.bitwise_and(cur, c_abs);
    let nan_cur = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(abs_cur, c_inf));
    let any_nan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(nan_cur, nan_cmp));
    let not_nan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(any_nan));
    let same_bits = ctx.b.iequal(cur, cmpv);
    let or_abs = ctx.b.bitwise_or(abs_cur, abs_cmp);
    let both_zero = ctx.b.iequal(or_abs, c0);
    let eq_val = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(same_bits, both_zero));
    let eq_f = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(not_nan, eq_val));
    ctx.b.branch_cond(eq_f, try_blk, exit);

    ctx.b.switch_to_block(try_blk);
    let got = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicCompareExchange {
            ptr: tp,
            scope: Scope::Device,
            equal_sem: MemorySemantics::NONE,
            unequal_sem: MemorySemantics::NONE,
            value: val,
            comparator: cur,
        },
    );
    let done = ctx.b.iequal(got, cur);
    ctx.b.store(cur_var, got, vk_spv_ir::MemoryAccess::NONE);
    ctx.b.branch_cond(done, exit, cont);

    ctx.b.switch_to_block(cont);
    ctx.b.branch(hdr);

    ctx.b.switch_to_block(exit);
    ctx.b
        .load(u32_ty, cur_var, vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE)
}

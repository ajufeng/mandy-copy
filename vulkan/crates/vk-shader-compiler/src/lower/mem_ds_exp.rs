//! DS (LDS with unconditional CS & MS OOB bounds + cross-lane swizzle/permute) and EXP lowering.

use vk_rdna_decode::{
    ComponentType, DsSwizzleMode, ExportTargetKind, ExtMod, MachineInst, Opcode, OperandKind,
    SpecialReg,
};
use vk_spv_ir::{
    GlslOp, InstFlags, MemoryAccess, MemorySemantics, Op, Scope, SelectionControl, ShaderStage,
    StorageClass, ValueId,
};

use super::LowerCtx;
use crate::error::CompileError;
use crate::wave::WaveOps;

pub(crate) fn lower_ds(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    if ctx.key.stage == ShaderStage::Geometry
        && matches!(
            inst.opcode,
            Opcode::DsReadB32
                | Opcode::DsReadB64
                | Opcode::DsReadB96
                | Opcode::DsReadB128
                | Opcode::DsRead2B32
                | Opcode::DsRead2st64B32
                | Opcode::DsWriteB32
                | Opcode::DsWriteB64
                | Opcode::DsWriteB96
                | Opcode::DsWriteB128
                | Opcode::DsWrite2B32
                | Opcode::DsWrite2st64B32
        )
    {
        return super::gs_io::lower_gs_ds(ctx, inst);
    }

    let off16 = inst.src[3].imm_i32().unwrap_or(0) as u16;
    if super::mem_ds_ext::try_lower_ds_ext(ctx, inst, off16)? {
        return Ok(());
    }
    let c2 = ctx.b.const_u32(2);

    match inst.opcode {
        Opcode::DsSwizzleB32 => {
            let val = ctx.read_op_u32(inst.src[0]);
            let mode = DsSwizzleMode::decode(off16);
            let active = ctx.read_active();
            let res = ctx
                .wave
                .ds_swizzle(&mut ctx.b, &mut ctx.wave_state, val, mode, active);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::DsPermuteB32 => {
            let addr_bytes = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let total_bytes = ctx.b.iadd(addr_bytes, c_off);
            let dst_lane = ctx.b.shift_right_logical(total_bytes, c2);
            let val = ctx.read_op_u32(inst.src[1]);
            let active = ctx.read_active();
            let res = ctx
                .wave
                .permute(&mut ctx.b, &mut ctx.wave_state, val, dst_lane, active);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::DsBpermuteB32 => {
            let addr_bytes = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let total_bytes = ctx.b.iadd(addr_bytes, c_off);
            let src_lane = ctx.b.shift_right_logical(total_bytes, c2);
            let val = ctx.read_op_u32(inst.src[1]);
            let active = ctx.read_active();
            let res = ctx
                .wave
                .bpermute(&mut ctx.b, &mut ctx.wave_state, val, src_lane, active);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }

        Opcode::DsReadB32 | Opcode::DsReadB64 | Opcode::DsReadB96 | Opcode::DsReadB128 => {
            let count = match inst.opcode {
                Opcode::DsReadB32 => 1u8,
                Opcode::DsReadB64 => 2,
                Opcode::DsReadB96 => 3,
                _ => 4,
            };
            let addr = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let base_byte = ctx.b.iadd(addr, c_off);
            let base_dw = ctx.b.shift_right_logical(base_byte, c2);
            for i in 0..count {
                let dw = if i == 0 {
                    base_dw
                } else {
                    let ci = ctx.b.const_u32(u32::from(i));
                    ctx.b.iadd(base_dw, ci)
                };
                let val = lds_read_u32(ctx, dw, inst.pc)?;
                ctx.write_op_u32_offset(inst.dst, i, val);
            }
            Ok(())
        }
        Opcode::DsRead2B32 => {
            let (off0, off1) = match ctx.program.ext_mod(inst).copied() {
                Some(ExtMod::DsOffsets { offset0, offset1 }) => {
                    (u32::from(offset0), u32::from(offset1))
                }
                _ => (u32::from(off16 & 0xFF), u32::from(off16 >> 8)),
            };
            let addr = ctx.read_op_u32(inst.src[0]);
            let base_dw = ctx.b.shift_right_logical(addr, c2);
            let c_o0 = ctx.b.const_u32(off0);
            let c_o1 = ctx.b.const_u32(off1);
            let dw0 = ctx.b.iadd(base_dw, c_o0);
            let dw1 = ctx.b.iadd(base_dw, c_o1);
            let v0 = lds_read_u32(ctx, dw0, inst.pc)?;
            let v1 = lds_read_u32(ctx, dw1, inst.pc)?;
            ctx.write_op_u32_offset(inst.dst, 0, v0);
            ctx.write_op_u32_offset(inst.dst, 1, v1);
            Ok(())
        }
        Opcode::DsWriteB32 | Opcode::DsWriteB64 | Opcode::DsWriteB96 | Opcode::DsWriteB128 => {
            let count = match inst.opcode {
                Opcode::DsWriteB32 => 1u8,
                Opcode::DsWriteB64 => 2,
                Opcode::DsWriteB96 => 3,
                _ => 4,
            };
            let addr = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let base_byte = ctx.b.iadd(addr, c_off);
            let base_dw = ctx.b.shift_right_logical(base_byte, c2);
            for i in 0..count {
                let dw = if i == 0 {
                    base_dw
                } else {
                    let ci = ctx.b.const_u32(u32::from(i));
                    ctx.b.iadd(base_dw, ci)
                };
                let val = ctx.read_op_u32_offset(inst.src[1], i, false);
                lds_write_u32(ctx, dw, val, inst.pc)?;
            }
            Ok(())
        }
        Opcode::DsWrite2B32 => {
            let (off0, off1) = match ctx.program.ext_mod(inst).copied() {
                Some(ExtMod::DsOffsets { offset0, offset1 }) => {
                    (u32::from(offset0), u32::from(offset1))
                }
                _ => (u32::from(off16 & 0xFF), u32::from(off16 >> 8)),
            };
            let addr = ctx.read_op_u32(inst.src[0]);
            let base_dw = ctx.b.shift_right_logical(addr, c2);
            let c_o0 = ctx.b.const_u32(off0);
            let c_o1 = ctx.b.const_u32(off1);
            let dw0 = ctx.b.iadd(base_dw, c_o0);
            let dw1 = ctx.b.iadd(base_dw, c_o1);
            let v0 = ctx.read_op_u32(inst.src[1]);
            let v1 = ctx.read_op_u32(inst.src[2]);
            lds_write_u32(ctx, dw0, v0, inst.pc)?;
            lds_write_u32(ctx, dw1, v1, inst.pc)?;
            Ok(())
        }
        Opcode::DsAddU32
        | Opcode::DsAddRtnU32
        | Opcode::DsSubU32
        | Opcode::DsSubRtnU32
        | Opcode::DsAndB32
        | Opcode::DsAndRtnB32
        | Opcode::DsOrB32
        | Opcode::DsOrRtnB32
        | Opcode::DsXorB32
        | Opcode::DsXorRtnB32
        | Opcode::DsMinU32
        | Opcode::DsMinRtnU32
        | Opcode::DsMaxU32
        | Opcode::DsMaxRtnU32
        | Opcode::DsMinI32
        | Opcode::DsMinRtnI32
        | Opcode::DsMaxI32
        | Opcode::DsMaxRtnI32
        | Opcode::DsWrxchgRtnB32 => {
            let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
                pc: inst.pc,
                detail: "LDS atomic instruction emitted in shader without Workgroup LDS".to_string(),
            })?;
            ctx.has_mem_write = true;
            let addr = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let base_byte = ctx.b.iadd(addr, c_off);
            let dw = ctx.b.shift_right_logical(base_byte, c2);
            let val = ctx.read_op_u32(inst.src[1]);
            let active = ctx.read_active();
            let bool_ty = ctx.b.ty_bool();
            let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dw) {
                Some(in_b) => ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_b)),
                None => active,
            };

            let u32_ty = ctx.b.ty_u32();
            let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
            let hdr_blk = ctx.b.current_block();
            let body_blk = ctx.b.create_block(Some("lds_atom_ok"));
            let merge_blk = ctx.b.create_block(Some("lds_atom_end"));
            ctx.b.set_lane_divergent_guard(body_blk, true);
            ctx.b.selection_merge(merge_blk, SelectionControl::None);
            ctx.b.branch_cond(guard, body_blk, merge_blk);

            ctx.b.switch_to_block(body_blk);
            let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dw], InstFlags::NONE);
            let old = emit_atomic_u32(ctx, inst.opcode, ptr, Scope::Workgroup, val);
            ctx.b.branch(merge_blk);

            ctx.b.switch_to_block(merge_blk);
            let zero = ctx.b.const_u32(0);
            let merged = ctx.b.phi(u32_ty, &[(old, body_blk), (zero, hdr_blk)]);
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

/// Unconditional OOB-guarded LDS read (`dword_idx < lds_bound_dwords`, OOB -> `0`).
pub(crate) fn lds_read_u32(ctx: &mut LowerCtx<'_>, dword_idx: ValueId, pc: u32) -> Result<ValueId, CompileError> {
    let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
        pc,
        detail: "LDS read in shader without Workgroup LDS".to_string(),
    })?;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
    let active = ctx.read_active();
    let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dword_idx) {
        Some(in_b) => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_b)),
        None => active,
    };

    let hdr_blk = ctx.b.current_block();
    let body_blk = ctx.b.create_block(Some("lds_rd_ok"));
    let merge_blk = ctx.b.create_block(Some("lds_rd_end"));
    ctx.b.set_lane_divergent_guard(body_blk, true);
    ctx.b.selection_merge(merge_blk, SelectionControl::None);
    ctx.b.branch_cond(guard, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dword_idx], InstFlags::NONE);
    let loaded = ctx.b.load(u32_ty, ptr, MemoryAccess::NONE, InstFlags::NONE);
    ctx.b.branch(merge_blk);

    ctx.b.switch_to_block(merge_blk);
    let zero = ctx.b.const_u32(0);
    Ok(ctx.b.phi(u32_ty, &[(loaded, body_blk), (zero, hdr_blk)]))
}

/// Unconditional OOB-guarded LDS write (`dword_idx < lds_bound_dwords`, OOB dropped cleanly).
pub(crate) fn lds_write_u32(
    ctx: &mut LowerCtx<'_>,
    dword_idx: ValueId,
    val: ValueId,
    pc: u32,
) -> Result<(), CompileError> {
    let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
        pc,
        detail: "LDS write in shader without Workgroup LDS".to_string(),
    })?;
    ctx.has_mem_write = true;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
    let active = ctx.read_active();
    let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dword_idx) {
        Some(in_b) => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_b)),
        None => active,
    };

    let body_blk = ctx.b.create_block(Some("lds_wr_ok"));
    let merge_blk = ctx.b.create_block(Some("lds_wr_end"));
    ctx.b.set_lane_divergent_guard(body_blk, true);
    ctx.b.selection_merge(merge_blk, SelectionControl::None);
    ctx.b.branch_cond(guard, body_blk, merge_blk);

    ctx.b.switch_to_block(body_blk);
    let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dword_idx], InstFlags::NONE);
    ctx.b.store(ptr, val, MemoryAccess::NONE);
    ctx.b.branch(merge_blk);

    ctx.b.switch_to_block(merge_blk);
    Ok(())
}

// ---------------------------------------------------------------------------
// EXP (PS MRT / mrtz / null, VS pos/param, MS pos/prim)
// ---------------------------------------------------------------------------

/// Reads 4 integer MRT export lanes (`u32` when `!signed`, `i32` when `signed`) from an `EXP`
/// instruction, handling both uncompressed 32-bit exports (e.g. `R32G32_UINT`, treating `off`
/// channels as `0`) and compressed 2x16-bit packed integer exports (`compr`).
fn read_exp_int_lanes(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    compr: bool,
    signed: bool,
) -> [ValueId; 4] {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let read_raw = |ctx: &mut LowerCtx<'_>, op: vk_rdna_decode::Operand| -> ValueId {
        if matches!(
            op.kind(),
            OperandKind::SpecialReg {
                reg: SpecialReg::Off,
                ..
            } | OperandKind::None
        ) {
            ctx.b.const_u32(0)
        } else {
            ctx.read_op_u32(op)
        }
    };
    let raw_lanes = if compr {
        let p0 = read_raw(ctx, inst.src[0]);
        let p1 = read_raw(ctx, inst.src[2]);
        let c16 = ctx.b.const_u32(16);
        let mask = ctx.b.const_u32(0xFFFF);
        let lo0 = ctx.b.bitwise_and(p0, mask);
        let hi0 = ctx.b.shift_right_logical(p0, c16);
        let lo1 = ctx.b.bitwise_and(p1, mask);
        let hi1 = ctx.b.shift_right_logical(p1, c16);
        if signed {
            let sext = |ctx: &mut LowerCtx<'_>, u: ValueId| -> ValueId {
                let shl = ctx.b.shift_left(u, c16);
                let as_i = ctx.b.bitcast(i32_ty, shl);
                ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(as_i, c16))
            };
            return [
                sext(ctx, lo0),
                sext(ctx, hi0),
                sext(ctx, lo1),
                sext(ctx, hi1),
            ];
        }
        [lo0, hi0, lo1, hi1]
    } else {
        [
            read_raw(ctx, inst.src[0]),
            read_raw(ctx, inst.src[1]),
            read_raw(ctx, inst.src[2]),
            read_raw(ctx, inst.src[3]),
        ]
    };
    if signed {
        [
            ctx.b.bitcast(i32_ty, raw_lanes[0]),
            ctx.b.bitcast(i32_ty, raw_lanes[1]),
            ctx.b.bitcast(i32_ty, raw_lanes[2]),
            ctx.b.bitcast(i32_ty, raw_lanes[3]),
        ]
    } else {
        let _ = u32_ty;
        raw_lanes
    }
}

pub(crate) fn lower_exp(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let OperandKind::ExportTarget { target, .. } = inst.dst2.kind() else {
        return Ok(());
    };
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    let read_exp_f32s = |ctx: &mut LowerCtx<'_>| -> [ValueId; 4] {
        if flags.compr {
            let p0 = ctx.read_op_u32(inst.src[0]);
            let p1 = ctx.read_op_u32(inst.src[2]);
            let u0 = ctx
                .b
                .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[p0], InstFlags::NONE);
            let u1 = ctx
                .b
                .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[p1], InstFlags::NONE);
            [
                ctx.b.composite_extract(f32_ty, u0, &[0]),
                ctx.b.composite_extract(f32_ty, u0, &[1]),
                ctx.b.composite_extract(f32_ty, u1, &[0]),
                ctx.b.composite_extract(f32_ty, u1, &[1]),
            ]
        } else {
            let zero = ctx.b.const_f32(0.0);
            let mut ch = [zero; 4];
            for (i, slot) in ch.iter_mut().enumerate() {
                if !matches!(
                    inst.src[i].kind(),
                    OperandKind::SpecialReg {
                        reg: SpecialReg::Off,
                        ..
                    } | OperandKind::None
                ) {
                    let bits = ctx.read_op_u32(inst.src[i]);
                    *slot = ctx.b.bitcast(f32_ty, bits);
                }
            }
            ch
        }
    };

    match ExportTargetKind::from_raw(target) {
        ExportTargetKind::Mrt(mrt) if ctx.key.stage == ShaderStage::Fragment => {
            let (out_var, out_ty) = ctx.abi.ensure_mrt_output(&mut ctx.b, mrt);
            let ctype = ctx
                .abi
                .meta
                .osg1_targets
                .iter()
                .find(|t| t.0 == u32::from(mrt & 7))
                .map(|t| t.1)
                .unwrap_or(ComponentType::Float);
            let val = match ctype {
                ComponentType::Uint => {
                    let c = read_exp_int_lanes(ctx, inst, flags.compr, false);
                    ctx.b.composite_construct(out_ty, &c)
                }
                ComponentType::Sint => {
                    let c = read_exp_int_lanes(ctx, inst, flags.compr, true);
                    ctx.b.composite_construct(out_ty, &c)
                }
                _ => {
                    let ch = read_exp_f32s(ctx);
                    ctx.b.composite_construct(out_ty, &ch)
                }
            };
            if !super::ps_io::record_ps_mrt_export(ctx, mrt, val, flags.vm) {
                let active = ctx.read_active();
                let wr = ctx.b.create_block(Some("exp_mrt_wr"));
                let end = ctx.b.create_block(Some("exp_mrt_end"));
                ctx.b.selection_merge(end, SelectionControl::None);
                ctx.b.branch_cond(active, wr, end);
                ctx.b.switch_to_block(wr);
                ctx.b.store(out_var, val, MemoryAccess::NONE);
                ctx.b.branch(end);
                ctx.b.switch_to_block(end);
                if flags.vm && ctx.ps_analysis.has_vm_export {
                    super::ps_io::record_ps_vm_export(ctx);
                }
            }
        }
        ExportTargetKind::Mrtz if ctx.key.stage == ShaderStage::Fragment => {
            let z_var = ctx.abi.ensure_frag_depth_output(&mut ctx.b);
            let z_bits = ctx.read_op_u32(inst.src[0]);
            let z = ctx.b.bitcast(f32_ty, z_bits);
            let active = ctx.read_active();
            let wr = ctx.b.create_block(Some("exp_mrtz_wr"));
            let end = ctx.b.create_block(Some("exp_mrtz_end"));
            ctx.b.selection_merge(end, SelectionControl::None);
            ctx.b.branch_cond(active, wr, end);
            ctx.b.switch_to_block(wr);
            ctx.b.store(z_var, z, MemoryAccess::NONE);
            ctx.b.branch(end);
            ctx.b.switch_to_block(end);
            if flags.vm && ctx.ps_analysis.has_vm_export {
                super::ps_io::record_ps_vm_export(ctx);
            }
        }
        ExportTargetKind::Null if ctx.key.stage == ShaderStage::Fragment && flags.vm => {
            super::ps_io::record_ps_vm_export(ctx);
        }
        ExportTargetKind::Pos(0) if ctx.key.stage == ShaderStage::Vertex => {
            let pos_var = ctx.abi.ensure_pos_output(&mut ctx.b);
            let ch = read_exp_f32s(ctx);
            let vec = ctx.b.composite_construct(v4f32_ty, &ch);
            let active = ctx.read_active();
            let wr = ctx.b.create_block(Some("exp_vpos_wr"));
            let end = ctx.b.create_block(Some("exp_vpos_end"));
            ctx.b.selection_merge(end, SelectionControl::None);
            ctx.b.branch_cond(active, wr, end);
            ctx.b.switch_to_block(wr);
            ctx.b.store(pos_var, vec, MemoryAccess::NONE);
            ctx.b.branch(end);
            ctx.b.switch_to_block(end);
        }
        ExportTargetKind::Pos(p @ 1..=3) if ctx.key.stage == ShaderStage::Vertex => {
            let layout = ctx.abi.meta.pos_layout.clone();
            let has_slot = (0..4u8).any(|c| layout.slots.contains_key(&(p, c)));
            let write_misc = p == 1 && (layout.has_layer || layout.has_viewport);
            if has_slot || write_misc {
                let u32_ty = ctx.b.ty_u32();
                let i32_ty = ctx.b.ty_i32();
                let ch = read_exp_f32s(ctx);
                let z_bits = if write_misc {
                    Some(ctx.read_op_u32(inst.src[2]))
                } else {
                    None
                };
                let active = ctx.read_active();
                let wr = ctx.b.create_block(Some("exp_vpos_ext_wr"));
                let end = ctx.b.create_block(Some("exp_vpos_ext_end"));
                ctx.b.selection_merge(end, SelectionControl::None);
                ctx.b.branch_cond(active, wr, end);
                ctx.b.switch_to_block(wr);
                if let Some(zb) = z_bits {
                    if layout.has_layer {
                        let m = ctx.b.const_u32(0x7FF);
                        let lu = ctx.b.bitwise_and(zb, m);
                        let li = ctx.b.bitcast(i32_ty, lu);
                        let var = ctx.abi.ensure_vs_layer_output(&mut ctx.b);
                        ctx.b.store(var, li, MemoryAccess::NONE);
                    }
                    if layout.has_viewport {
                        let c16 = ctx.b.const_u32(16);
                        let m = ctx.b.const_u32(0xF);
                        let sh = ctx.b.shift_right_logical(zb, c16);
                        let vu = ctx.b.bitwise_and(sh, m);
                        let vi = ctx.b.bitcast(i32_ty, vu);
                        let var = ctx.abi.ensure_vs_viewport_output(&mut ctx.b);
                        ctx.b.store(var, vi, MemoryAccess::NONE);
                    }
                }
                let out_f32_ptr = ctx.b.ty_ptr(StorageClass::Output, f32_ty);
                let _ = u32_ty;
                for c in 0..4u8 {
                    if let Some(&target) = layout.slots.get(&(p, c)) {
                        match target {
                            crate::abi_mesh::PosSlotTarget::Clip(idx) => {
                                if let Some(var) = ctx.abi.ensure_vs_clip_output(&mut ctx.b) {
                                    let ci = ctx.b.const_u32(idx);
                                    let ptr =
                                        ctx.b.access_chain(out_f32_ptr, var, &[ci], InstFlags::NONE);
                                    ctx.b.store(ptr, ch[usize::from(c)], MemoryAccess::NONE);
                                }
                            }
                            crate::abi_mesh::PosSlotTarget::Cull(idx) => {
                                if let Some(var) = ctx.abi.ensure_vs_cull_output(&mut ctx.b) {
                                    let ci = ctx.b.const_u32(idx);
                                    let ptr =
                                        ctx.b.access_chain(out_f32_ptr, var, &[ci], InstFlags::NONE);
                                    ctx.b.store(ptr, ch[usize::from(c)], MemoryAccess::NONE);
                                }
                            }
                        }
                    }
                }
                ctx.b.branch(end);
                ctx.b.switch_to_block(end);
            }
        }
        ExportTargetKind::Param(p) if ctx.key.stage == ShaderStage::Vertex => {
            let param_var = ctx.abi.ensure_param_output(&mut ctx.b, p);
            let ch = read_exp_f32s(ctx);
            let vec = ctx.b.composite_construct(v4f32_ty, &ch);
            let active = ctx.read_active();
            let wr = ctx.b.create_block(Some("exp_vparam_wr"));
            let end = ctx.b.create_block(Some("exp_vparam_end"));
            ctx.b.selection_merge(end, SelectionControl::None);
            ctx.b.branch_cond(active, wr, end);
            ctx.b.switch_to_block(wr);
            ctx.b.store(param_var, vec, MemoryAccess::NONE);
            ctx.b.branch(end);
            ctx.b.switch_to_block(end);
        }
        ExportTargetKind::Pos(p @ 1..=3) if ctx.key.stage == ShaderStage::Mesh => {
            let layout = ctx.abi.meta.pos_layout.clone();
            let has_slot = (0..4u8).any(|c| layout.slots.contains_key(&(p, c)));
            let write_misc = p == 1 && (layout.has_layer || layout.has_viewport);
            if has_slot || write_misc {
                let i32_ty = ctx.b.ty_i32();
                let ch = read_exp_f32s(ctx);
                let z_bits = if write_misc {
                    Some(ctx.read_op_u32(inst.src[2]))
                } else {
                    None
                };
                let active = ctx.read_active();
                let wr = ctx.b.create_block(Some("ms_pos_ext_wr"));
                let end = ctx.b.create_block(Some("ms_pos_ext_end"));
                ctx.b.selection_merge(end, SelectionControl::None);
                ctx.b.branch_cond(active, wr, end);
                ctx.b.switch_to_block(wr);
                if let Some(zb) = z_bits {
                    if layout.has_layer {
                        let m = ctx.b.const_u32(0x7FF);
                        let lu = ctx.b.bitwise_and(zb, m);
                        let li = ctx.b.bitcast(i32_ty, lu);
                        let lv = ctx.abi.ensure_ms_layer_local(&mut ctx.b);
                        ctx.b.store(lv, li, MemoryAccess::NONE);
                    }
                    if layout.has_viewport {
                        let c16 = ctx.b.const_u32(16);
                        let m = ctx.b.const_u32(0xF);
                        let sh = ctx.b.shift_right_logical(zb, c16);
                        let vu = ctx.b.bitwise_and(sh, m);
                        let vi = ctx.b.bitcast(i32_ty, vu);
                        let lv = ctx.abi.ensure_ms_viewport_local(&mut ctx.b);
                        ctx.b.store(lv, vi, MemoryAccess::NONE);
                    }
                }
                for c in 0..4u8 {
                    if let Some(&target) = layout.slots.get(&(p, c)) {
                        match target {
                            crate::abi_mesh::PosSlotTarget::Clip(idx) => {
                                let lv = ctx.abi.ensure_ms_clip_local(&mut ctx.b, idx);
                                ctx.b.store(lv, ch[usize::from(c)], MemoryAccess::NONE);
                            }
                            crate::abi_mesh::PosSlotTarget::Cull(idx) => {
                                let lv = ctx.abi.ensure_ms_cull_local(&mut ctx.b, idx);
                                ctx.b.store(lv, ch[usize::from(c)], MemoryAccess::NONE);
                            }
                        }
                    }
                }
                ctx.b.branch(end);
                ctx.b.switch_to_block(end);
            }
        }
        ExportTargetKind::Param(p) if ctx.key.stage == ShaderStage::Mesh => {
            let slot = ctx.abi.ensure_ms_param_output(&mut ctx.b, p);
            let ch = read_exp_f32s(ctx);
            let vec = ctx.b.composite_construct(v4f32_ty, &ch);
            let active = ctx.read_active();
            let wr = ctx.b.create_block(Some("ms_param_wr"));
            let end = ctx.b.create_block(Some("ms_param_end"));
            ctx.b.selection_merge(end, SelectionControl::None);
            ctx.b.branch_cond(active, wr, end);
            ctx.b.switch_to_block(wr);
            ctx.b.store(slot.local_var, vec, MemoryAccess::NONE);
            ctx.b.branch(end);
            ctx.b.switch_to_block(end);
        }
        ExportTargetKind::Pos(0) if ctx.key.stage == ShaderStage::Mesh => {
            // Stage into Workgroup memory (guarded by `%active && lidx < max_vertices`);
            // `emit_mesh_epilogue` copies to `StorageClass::Output` AFTER `OpSetMeshOutputsEXT`.
            if let (Some(ms_vtx_wg), Some(lidx_var)) =
                (ctx.abi.ms_vtx_pos_wg, ctx.abi.local_invocation_index)
            {
                let u32_ty = ctx.b.ty_u32();
                let bool_ty = ctx.b.ty_bool();
                let lidx = ctx.b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
                let max_v = ctx.b.const_u32(ctx.abi.meta.max_vertices.max(1));
                let in_v = ctx.b.uless_than(lidx, max_v);
                let active = ctx.read_active();
                let guard = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_v));
                let ch = read_exp_f32s(ctx);
                let vec = ctx.b.composite_construct(v4f32_ty, &ch);

                let wr = ctx.b.create_block(Some("ms_pos_wr"));
                let end = ctx.b.create_block(Some("ms_pos_end"));
                ctx.b.selection_merge(end, SelectionControl::None);
                ctx.b.branch_cond(guard, wr, end);
                ctx.b.switch_to_block(wr);
                let wg_v4_ptr = ctx.b.ty_ptr(StorageClass::Workgroup, v4f32_ty);
                let ptr = ctx.b.access_chain(wg_v4_ptr, ms_vtx_wg, &[lidx], InstFlags::NONE);
                ctx.b.store(ptr, vec, MemoryAccess::NONE);
                ctx.b.branch(end);
                ctx.b.switch_to_block(end);
            }
        }
        ExportTargetKind::Prim if ctx.key.stage == ShaderStage::Mesh => {
            // Stage packed primitive + mark written in Workgroup memory (guarded by `%active && lidx < max_primitives`);
            // `emit_mesh_epilogue` unpacks to `StorageClass::Output` AFTER `OpSetMeshOutputsEXT`.
            if let (Some(ms_prim_wg), Some(ms_pw), Some(lidx_var)) = (
                ctx.abi.ms_prim_packed_wg,
                ctx.abi.ms_prim_written_wg,
                ctx.abi.local_invocation_index,
            ) {
                let u32_ty = ctx.b.ty_u32();
                let bool_ty = ctx.b.ty_bool();
                let c1 = ctx.b.const_u32(1);
                let lidx = ctx.b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
                let max_p = ctx.b.const_u32(ctx.abi.meta.max_primitives.max(1));
                let in_p = ctx.b.uless_than(lidx, max_p);
                let active = ctx.read_active();
                let guard = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_p));
                let packed = ctx.read_op_u32(inst.src[0]);

                let wr = ctx.b.create_block(Some("ms_prim_wr"));
                let end = ctx.b.create_block(Some("ms_prim_end"));
                ctx.b.selection_merge(end, SelectionControl::None);
                ctx.b.branch_cond(guard, wr, end);
                ctx.b.switch_to_block(wr);
                let wg_u32_ptr = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
                let pk_ptr = ctx
                    .b
                    .access_chain(wg_u32_ptr, ms_prim_wg, &[lidx], InstFlags::NONE);
                ctx.b.store(pk_ptr, packed, MemoryAccess::NONE);
                let pw_ptr = ctx.b.access_chain(wg_u32_ptr, ms_pw, &[lidx], InstFlags::NONE);
                ctx.b.store(pw_ptr, c1, MemoryAccess::NONE);
                ctx.b.branch(end);
                ctx.b.switch_to_block(end);
            }
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn emit_atomic_u32(
    ctx: &mut LowerCtx<'_>,
    opcode: Opcode,
    ptr: ValueId,
    scope: Scope,
    value: ValueId,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let sem = MemorySemantics::NONE;
    let op = match opcode {
        Opcode::GlobalAtomicAdd
        | Opcode::FlatAtomicAdd
        | Opcode::BufferAtomicAdd
        | Opcode::DsAddU32
        | Opcode::DsAddRtnU32 => Op::AtomicIAdd {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicSub
        | Opcode::FlatAtomicSub
        | Opcode::BufferAtomicSub
        | Opcode::DsSubU32
        | Opcode::DsSubRtnU32 => Op::AtomicISub {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicSwap
        | Opcode::FlatAtomicSwap
        | Opcode::BufferAtomicSwap
        | Opcode::DsWrxchgRtnB32 => Op::AtomicExchange {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicSmin
        | Opcode::FlatAtomicSmin
        | Opcode::BufferAtomicSmin
        | Opcode::DsMinI32
        | Opcode::DsMinRtnI32 => Op::AtomicSMin {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicUmin
        | Opcode::FlatAtomicUmin
        | Opcode::BufferAtomicUmin
        | Opcode::DsMinU32
        | Opcode::DsMinRtnU32 => Op::AtomicUMin {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicSmax
        | Opcode::FlatAtomicSmax
        | Opcode::BufferAtomicSmax
        | Opcode::DsMaxI32
        | Opcode::DsMaxRtnI32 => Op::AtomicSMax {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicUmax
        | Opcode::FlatAtomicUmax
        | Opcode::BufferAtomicUmax
        | Opcode::DsMaxU32
        | Opcode::DsMaxRtnU32 => Op::AtomicUMax {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicAnd
        | Opcode::FlatAtomicAnd
        | Opcode::BufferAtomicAnd
        | Opcode::DsAndB32
        | Opcode::DsAndRtnB32 => Op::AtomicAnd {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        Opcode::GlobalAtomicOr
        | Opcode::FlatAtomicOr
        | Opcode::BufferAtomicOr
        | Opcode::DsOrB32
        | Opcode::DsOrRtnB32 => Op::AtomicOr {
            ptr,
            scope,
            semantics: sem,
            value,
        },
        _ => Op::AtomicXor {
            ptr,
            scope,
            semantics: sem,
            value,
        },
    };
    ctx.b.emit_val(u32_ty, InstFlags::NONE, op)
}

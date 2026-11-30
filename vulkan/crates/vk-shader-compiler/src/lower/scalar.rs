//! Scalar ALU lowering (`SOP2`, `SOP1`, `SOPC`, `SOPK`, `SOPP`).

use vk_rdna_decode::{MachineInst, Opcode, SendMsg};
use vk_spv_ir::{
    GlslOp, InstFlags, MemoryAccess, MemorySemantics, Op, Scope, ShaderStage, StorageClass,
};

use super::LowerCtx;
use super::scalar_ops::{
    bitop_u32, iadd_carry_ty, lower_sopc_sopk, shift_left_64_pair, shift_right_logical_64_pair,
    wqm_word,
};
use crate::error::CompileError;
use crate::wave::{ExecMaskOp, LaneMask, WaveOps};

/// Lowers any `SOP2`, `SOP1`, `SOPC`, `SOPK`, or `SOPP` instruction.
pub fn lower_scalar(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    if lower_sopc_sopk(ctx, inst)? {
        return Ok(());
    }
    if super::scalar_ops::lower_scalar_ext(ctx, inst)? {
        return Ok(());
    }

    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        // --- SOPP Control / Sync / No-ops ---
        Opcode::SNop
        | Opcode::SWaitcnt
        | Opcode::SWaitcntVscnt
        | Opcode::SWaitcntVmcnt
        | Opcode::SWaitcntExpcnt
        | Opcode::SWaitcntLgkmcnt
        | Opcode::SWaitcntDepctr
        | Opcode::SWaitIdle
        | Opcode::SClause
        | Opcode::SSetprio
        | Opcode::SSethalt
        | Opcode::SSleep
        | Opcode::SIcacheInv
        | Opcode::SInstPrefetch
        | Opcode::SDenormMode
        | Opcode::SRoundMode
        | Opcode::SSetregB32
        | Opcode::SSetregImm32B32
        | Opcode::STtracedata
        | Opcode::SWakeup
        | Opcode::SVersion => Ok(()),

        Opcode::SBarrier => {
            ctx.has_barrier = true;
            ctx.b.control_barrier(
                Scope::Workgroup,
                Scope::Workgroup,
                MemorySemantics::WORKGROUP_GLSL450,
            );
            Ok(())
        }

        Opcode::SSendmsg | Opcode::SSendmsghalt => {
            let imm = inst.src[0].imm_i32().unwrap_or(0) as u16;
            let msg = SendMsg::decode(imm);
            if msg.msg_id == SendMsg::MSG_GS_ALLOC_REQ && ctx.key.stage == ShaderStage::Mesh {
                if let Some(ms_cnt) = ctx.abi.ms_counts_wg {
                    let m0 = ctx.read_m0();
                    let mask12 = ctx.b.const_u32(0xFFF);
                    let c12 = ctx.b.const_u32(12);
                    let verts = ctx.b.bitwise_and(m0, mask12);
                    let sh = ctx.b.shift_right_logical(m0, c12);
                    let prims = ctx.b.bitwise_and(sh, mask12);
                    let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
                    let c0 = ctx.b.const_u32(0);
                    let c1 = ctx.b.const_u32(1);
                    // Guard write to local_index == 0 to avoid VMM Workgroup write-write data races.
                    let lidx = if let Some(lv) = ctx.abi.local_invocation_index {
                        ctx.b.load(u32_ty, lv, MemoryAccess::NONE, InstFlags::NONE)
                    } else {
                        c0
                    };
                    let is_lane0 = ctx.b.iequal(lidx, c0);
                    let wr_blk = ctx.b.create_block(Some("ms_alloc_wr"));
                    let end_blk = ctx.b.create_block(Some("ms_alloc_end"));
                    ctx.b
                        .selection_merge(end_blk, vk_spv_ir::SelectionControl::None);
                    ctx.b.branch_cond(is_lane0, wr_blk, end_blk);

                    ctx.b.switch_to_block(wr_blk);
                    let p0 = ctx.b.access_chain(wg_ptr_ty, ms_cnt, &[c0], InstFlags::NONE);
                    let p1 = ctx.b.access_chain(wg_ptr_ty, ms_cnt, &[c1], InstFlags::NONE);
                    ctx.b.store(p0, verts, MemoryAccess::NONE);
                    ctx.b.store(p1, prims, MemoryAccess::NONE);
                    ctx.b.branch(end_blk);

                    ctx.b.switch_to_block(end_blk);
                }
            } else if ctx.key.stage == ShaderStage::Geometry
                && (msg.msg_id == SendMsg::MSG_GS || msg.msg_id == SendMsg::MSG_GS_DONE)
            {
                super::gs_io::lower_gs_sendmsg(ctx, msg);
            }
            Ok(())
        }

        // --- SOP1 Moves / Bitwise / Bit Counts / EXEC Save ---
        Opcode::SMovB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            ctx.write_op_u32(inst.dst, s0);
            Ok(())
        }
        Opcode::SMovB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            ctx.write_op_mask(inst.dst, LaneMask { lo, hi: Some(hi) });
            Ok(())
        }
        Opcode::SCmovB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let old = ctx.read_op_u32(inst.dst);
            let scc = ctx.read_scc();
            let res = ctx.b.select(scc, s0, old);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SCmovB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let (olo, ohi) = ctx.read_op_pair(inst.dst);
            let scc = ctx.read_scc();
            let rlo = ctx.b.select(scc, lo, olo);
            let rhi = ctx.b.select(scc, hi, ohi);
            ctx.write_op_mask(inst.dst, LaneMask { lo: rlo, hi: Some(rhi) });
            Ok(())
        }
        Opcode::SNotB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let res = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(s0));
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SNotB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let rlo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(lo));
            let rhi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(hi));
            ctx.write_op_mask(inst.dst, LaneMask { lo: rlo, hi: Some(rhi) });
            ctx.set_scc_nz_pair(rlo, rhi);
            Ok(())
        }
        Opcode::SWqmB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let res = wqm_word(ctx, s0);
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SWqmB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let rlo = wqm_word(ctx, lo);
            let rhi = wqm_word(ctx, hi);
            ctx.write_op_mask(inst.dst, LaneMask { lo: rlo, hi: Some(rhi) });
            ctx.set_scc_nz_pair(rlo, rhi);
            Ok(())
        }
        Opcode::SBrevB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let res = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitReverse(s0));
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SBrevB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let rlo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitReverse(hi));
            let rhi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitReverse(lo));
            ctx.write_op_mask(inst.dst, LaneMask { lo: rlo, hi: Some(rhi) });
            Ok(())
        }
        Opcode::SBcnt1I32B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let res = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(s0));
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SBcnt1I32B64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let c0 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(lo));
            let c1 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(hi));
            let res = ctx.b.iadd(c0, c1);
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SBcnt0I32B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let inv = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(s0));
            let res = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(inv));
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SFf1I32B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let res = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[s0], InstFlags::NONE);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SFf1I32B64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let c0 = ctx.b.const_u32(0);
            let c32 = ctx.b.const_u32(32);
            let neg1 = ctx.b.const_u32(u32::MAX);
            let lo_nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(lo, c0));
            let hi_nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(hi, c0));
            let lsb_lo = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[lo], InstFlags::NONE);
            let lsb_hi_raw = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[hi], InstFlags::NONE);
            let lsb_hi = ctx.b.iadd(lsb_hi_raw, c32);
            let hi_or = ctx.b.select(hi_nz, lsb_hi, neg1);
            let res = ctx.b.select(lo_nz, lsb_lo, hi_or);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SFf0I32B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let inv = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(s0));
            let res = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[inv], InstFlags::NONE);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SFlbitI32B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let msb = ctx.b.glsl(u32_ty, GlslOp::FindUMsb, &[s0], InstFlags::NONE);
            let c0 = ctx.b.const_u32(0);
            let c31 = ctx.b.const_u32(31);
            let neg1 = ctx.b.const_u32(u32::MAX);
            let is_z = ctx.b.iequal(s0, c0);
            let lz = ctx.b.isub(c31, msb);
            let res = ctx.b.select(is_z, neg1, lz);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SFlbitI32 => {
            let s0 = ctx.read_op_i32(inst.src[0]);
            let msb = ctx.b.glsl(i32_ty, GlslOp::FindSMsb, &[s0], InstFlags::NONE);
            let c31 = ctx.b.const_i32(31);
            let cm1 = ctx.b.const_i32(-1);
            let is_neg1 = ctx.b.iequal(msb, cm1);
            let diff = ctx.b.isub(c31, msb);
            let res = ctx.b.select(is_neg1, cm1, diff);
            ctx.write_op_i32(inst.dst, res);
            Ok(())
        }
        Opcode::SSextI32I8 | Opcode::SSextI32I16 => {
            let s0 = ctx.read_op_i32(inst.src[0]);
            let c0 = ctx.b.const_u32(0);
            let cw = ctx
                .b
                .const_u32(if inst.opcode == Opcode::SSextI32I8 { 8 } else { 16 });
            let res = ctx.b.emit_val(
                i32_ty,
                InstFlags::NONE,
                Op::BitFieldSExtract {
                    base: s0,
                    offset: c0,
                    count: cw,
                },
            );
            ctx.write_op_i32(inst.dst, res);
            Ok(())
        }
        Opcode::SAbsI32 => {
            let s0 = ctx.read_op_i32(inst.src[0]);
            let res = ctx.b.glsl(i32_ty, GlslOp::SAbs, &[s0], InstFlags::NONE);
            ctx.write_op_i32(inst.dst, res);
            let c0 = ctx.b.const_i32(0);
            let nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(res, c0));
            ctx.write_scc(nz);
            Ok(())
        }
        Opcode::SBitset0B32 | Opcode::SBitset1B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let c31 = ctx.b.const_u32(31);
            let c1 = ctx.b.const_u32(1);
            let bit = ctx.b.bitwise_and(s0, c31);
            let mask = ctx.b.shift_left(c1, bit);
            let old = ctx.read_op_u32(inst.dst);
            let res = if inst.opcode == Opcode::SBitset1B32 {
                ctx.b.bitwise_or(old, mask)
            } else {
                let inv = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mask));
                ctx.b.bitwise_and(old, inv)
            };
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SGetpcB64 => {
            ctx.write_pc_offset_to_reg(inst.dst, inst.next_pc());
            Ok(())
        }
        Opcode::SSwappcB64 => {
            // Unresolved `s_swappc_b64` in a Vertex Shader calls the driver-generated fetch program
            // (not present in the shader blob). Per the verified contract, input-signature register `r`
            // component `c` is fetched from Vulkan `Location(r)` into `v(4 + 4*r + c)`.
            if ctx.key.stage != ShaderStage::Vertex {
                return Err(CompileError::UnsupportedOpcode {
                    pc: inst.pc,
                    encoding: inst.encoding,
                    opcode: inst.opcode,
                });
            }
            let vs_inputs = ctx.abi.meta.vs_inputs.clone();
            for (reg, ctype) in vs_inputs {
                if reg >= 63 {
                    continue;
                }
                let (var, vec_ty, elem_ty) = ctx.abi.ensure_vs_input(&mut ctx.b, reg, ctype);
                let vec_val = ctx.b.load(vec_ty, var, MemoryAccess::NONE, InstFlags::NONE);
                for c in 0..4u32 {
                    let comp = ctx.b.composite_extract(elem_ty, vec_val, &[c]);
                    let bits = if elem_ty == u32_ty {
                        comp
                    } else {
                        ctx.b.bitcast(u32_ty, comp)
                    };
                    ctx.write_vgpr_raw((4 + 4 * reg + c) as u8, bits);
                }
            }
            ctx.write_pc_offset_to_reg(inst.dst, inst.next_pc());
            Ok(())
        }

        // --- EXEC Save-and-Modify (`s_*_saveexec_b32/b64`) ---
        Opcode::SAndSaveexecB32
        | Opcode::SAndSaveexecB64
        | Opcode::SOrSaveexecB32
        | Opcode::SOrSaveexecB64
        | Opcode::SXorSaveexecB32
        | Opcode::SXorSaveexecB64
        | Opcode::SAndn2SaveexecB32
        | Opcode::SAndn2SaveexecB64
        | Opcode::SOrn2SaveexecB32
        | Opcode::SOrn2SaveexecB64
        | Opcode::SNandSaveexecB32
        | Opcode::SNandSaveexecB64
        | Opcode::SNorSaveexecB32
        | Opcode::SNorSaveexecB64
        | Opcode::SXnorSaveexecB32
        | Opcode::SXnorSaveexecB64 => {
            let op = match inst.opcode {
                Opcode::SAndSaveexecB32 | Opcode::SAndSaveexecB64 => ExecMaskOp::And,
                Opcode::SOrSaveexecB32 | Opcode::SOrSaveexecB64 => ExecMaskOp::Or,
                Opcode::SXorSaveexecB32 | Opcode::SXorSaveexecB64 => ExecMaskOp::Xor,
                Opcode::SAndn2SaveexecB32 | Opcode::SAndn2SaveexecB64 => ExecMaskOp::AndN2,
                Opcode::SOrn2SaveexecB32 | Opcode::SOrn2SaveexecB64 => ExecMaskOp::OrN2,
                Opcode::SNandSaveexecB32 | Opcode::SNandSaveexecB64 => ExecMaskOp::Nand,
                Opcode::SNorSaveexecB32 | Opcode::SNorSaveexecB64 => ExecMaskOp::Nor,
                _ => ExecMaskOp::Xnor,
            };
            let is_b64 = matches!(
                inst.opcode,
                Opcode::SAndSaveexecB64
                    | Opcode::SOrSaveexecB64
                    | Opcode::SXorSaveexecB64
                    | Opcode::SAndn2SaveexecB64
                    | Opcode::SOrn2SaveexecB64
                    | Opcode::SNandSaveexecB64
                    | Opcode::SNorSaveexecB64
                    | Opcode::SXnorSaveexecB64
            );
            let rhs = if is_b64 {
                let (lo, hi) = ctx.read_op_pair(inst.src[0]);
                LaneMask { lo, hi: Some(hi) }
            } else {
                LaneMask {
                    lo: ctx.read_op_u32(inst.src[0]),
                    hi: None,
                }
            };
            let active = ctx.read_active();
            let (saved, new_active) =
                ctx.wave
                    .exec_save_and_mask(&mut ctx.b, &mut ctx.wave_state, active, rhs, op);
            if is_b64 {
                ctx.write_op_mask(inst.dst, saved);
            } else {
                // 32-bit `s_*_saveexec_b32` writes only the low 32-bit dword (`EXEC_LO`),
                // never clobbering `s[dst + 1]` in Wave64.
                ctx.write_op_u32(inst.dst, saved.lo);
            }
            ctx.write_active(new_active);
            if !is_b64 && ctx.key.program_wave == vk_spv_ir::WaveSize::Wave64 {
                let new_mask =
                    ctx.wave
                        .active_exec_mask(&mut ctx.b, &mut ctx.wave_state, new_active);
                ctx.set_scc_nz_u32(new_mask.lo);
            } else {
                let any_new = ctx.wave.any(&mut ctx.b, &mut ctx.wave_state, new_active);
                ctx.write_scc(any_new);
            }
            Ok(())
        }

        // --- SOP2 Arithmetic / Bitwise / Shifts / Select ---
        Opcode::SAddU32 | Opcode::SAddI32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let pair_ty = iadd_carry_ty(ctx);
            let st = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(a, b));
            let sum = ctx.b.composite_extract(u32_ty, st, &[0]);
            let carry = ctx.b.composite_extract(u32_ty, st, &[1]);
            ctx.write_op_u32(inst.dst, sum);
            if inst.opcode == Opcode::SAddU32 {
                ctx.set_scc_nz_u32(carry);
            } else {
                let ax = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, sum));
                let bx = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(b, sum));
                let anded = ctx.b.bitwise_and(ax, bx);
                let c31 = ctx.b.const_u32(31);
                let ov = ctx.b.shift_right_logical(anded, c31);
                ctx.set_scc_nz_u32(ov);
            }
            Ok(())
        }
        Opcode::SSubU32 | Opcode::SSubI32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let (diff, borrow) = if a == b {
                let c0 = ctx.b.const_u32(0);
                (c0, c0)
            } else {
                let pair_ty = iadd_carry_ty(ctx);
                let st = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::ISubBorrow(a, b));
                (
                    ctx.b.composite_extract(u32_ty, st, &[0]),
                    ctx.b.composite_extract(u32_ty, st, &[1]),
                )
            };
            ctx.write_op_u32(inst.dst, diff);
            if inst.opcode == Opcode::SSubU32 {
                ctx.set_scc_nz_u32(borrow);
            } else {
                let ab = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b));
                let ad = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, diff));
                let anded = ctx.b.bitwise_and(ab, ad);
                let c31 = ctx.b.const_u32(31);
                let ov = ctx.b.shift_right_logical(anded, c31);
                ctx.set_scc_nz_u32(ov);
            }
            Ok(())
        }
        Opcode::SAddcU32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let scc = ctx.read_scc();
            let c1 = ctx.b.const_u32(1);
            let c0 = ctx.b.const_u32(0);
            let cin = ctx.b.select(scc, c1, c0);
            let pair_ty = iadd_carry_ty(ctx);
            let st1 = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(a, b));
            let s1 = ctx.b.composite_extract(u32_ty, st1, &[0]);
            let cy1 = ctx.b.composite_extract(u32_ty, st1, &[1]);
            let st2 = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(s1, cin));
            let sum = ctx.b.composite_extract(u32_ty, st2, &[0]);
            let cy2 = ctx.b.composite_extract(u32_ty, st2, &[1]);
            ctx.write_op_u32(inst.dst, sum);
            let carry = ctx.b.bitwise_or(cy1, cy2);
            ctx.set_scc_nz_u32(carry);
            Ok(())
        }
        Opcode::SSubbU32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let scc = ctx.read_scc();
            let c1 = ctx.b.const_u32(1);
            let c0 = ctx.b.const_u32(0);
            let bin = ctx.b.select(scc, c1, c0);
            let pair_ty = iadd_carry_ty(ctx);
            let (d1, b1) = if a == b {
                (c0, c0)
            } else {
                let st1 = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::ISubBorrow(a, b));
                (
                    ctx.b.composite_extract(u32_ty, st1, &[0]),
                    ctx.b.composite_extract(u32_ty, st1, &[1]),
                )
            };
            let (diff, b2) = if d1 == bin {
                (c0, c0)
            } else {
                let st2 = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::ISubBorrow(d1, bin));
                (
                    ctx.b.composite_extract(u32_ty, st2, &[0]),
                    ctx.b.composite_extract(u32_ty, st2, &[1]),
                )
            };
            ctx.write_op_u32(inst.dst, diff);
            let borrow = ctx.b.bitwise_or(b1, b2);
            ctx.set_scc_nz_u32(borrow);
            Ok(())
        }
        Opcode::SMulI32 => {
            let a = ctx.read_op_i32(inst.src[0]);
            let b = ctx.read_op_i32(inst.src[1]);
            let res = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::IMul(a, b));
            ctx.write_op_i32(inst.dst, res);
            Ok(())
        }
        Opcode::SMinI32 | Opcode::SMaxI32 => {
            let a = ctx.read_op_i32(inst.src[0]);
            let b = ctx.read_op_i32(inst.src[1]);
            let cmp = if inst.opcode == Opcode::SMinI32 {
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(a, b))
            } else {
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SGreaterThan(a, b))
            };
            let res = ctx.b.select(cmp, a, b);
            ctx.write_op_i32(inst.dst, res);
            ctx.write_scc(cmp);
            Ok(())
        }
        Opcode::SMinU32 | Opcode::SMaxU32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let cmp = if inst.opcode == Opcode::SMinU32 {
                ctx.b.uless_than(a, b)
            } else {
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(a, b))
            };
            let res = ctx.b.select(cmp, a, b);
            ctx.write_op_u32(inst.dst, res);
            ctx.write_scc(cmp);
            Ok(())
        }
        Opcode::SCselectB32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let scc = ctx.read_scc();
            let res = ctx.b.select(scc, a, b);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SCselectB64 => {
            let (alo, ahi) = ctx.read_op_pair(inst.src[0]);
            let (blo, bhi) = ctx.read_op_pair(inst.src[1]);
            let scc = ctx.read_scc();
            let lo = ctx.b.select(scc, alo, blo);
            let hi = ctx.b.select(scc, ahi, bhi);
            ctx.write_op_mask(inst.dst, LaneMask { lo, hi: Some(hi) });
            Ok(())
        }
        Opcode::SAndB32
        | Opcode::SOrB32
        | Opcode::SXorB32
        | Opcode::SAndn2B32
        | Opcode::SOrn2B32
        | Opcode::SNandB32
        | Opcode::SNorB32
        | Opcode::SXnorB32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let res = bitop_u32(ctx, inst.opcode, a, b);
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SAndB64
        | Opcode::SOrB64
        | Opcode::SXorB64
        | Opcode::SAndn2B64
        | Opcode::SOrn2B64
        | Opcode::SNandB64
        | Opcode::SNorB64
        | Opcode::SXnorB64 => {
            let (alo, ahi) = ctx.read_op_pair(inst.src[0]);
            let (blo, bhi) = ctx.read_op_pair(inst.src[1]);
            let rlo = bitop_u32(ctx, inst.opcode, alo, blo);
            let rhi = bitop_u32(ctx, inst.opcode, ahi, bhi);
            ctx.write_op_mask(inst.dst, LaneMask { lo: rlo, hi: Some(rhi) });
            ctx.set_scc_nz_pair(rlo, rhi);
            Ok(())
        }
        Opcode::SLshlB32 | Opcode::SLshrB32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let raw_sh = ctx.read_op_u32(inst.src[1]);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let res = if inst.opcode == Opcode::SLshlB32 {
                ctx.b.shift_left(a, sh)
            } else {
                ctx.b.shift_right_logical(a, sh)
            };
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SAshrI32 => {
            let a = ctx.read_op_i32(inst.src[0]);
            let raw_sh = ctx.read_op_u32(inst.src[1]);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let res = ctx
                .b
                .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(a, sh));
            ctx.write_op_i32(inst.dst, res);
            let c0 = ctx.b.const_i32(0);
            let nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(res, c0));
            ctx.write_scc(nz);
            Ok(())
        }
        Opcode::SLshlB64 | Opcode::SLshrB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let raw_sh = ctx.read_op_u32(inst.src[1]);
            let c63 = ctx.b.const_u32(63);
            let sh = ctx.b.bitwise_and(raw_sh, c63);
            let (rlo, rhi) = if inst.opcode == Opcode::SLshlB64 {
                shift_left_64_pair(ctx, lo, hi, sh)
            } else {
                shift_right_logical_64_pair(ctx, lo, hi, sh)
            };
            ctx.write_op_mask(inst.dst, LaneMask { lo: rlo, hi: Some(rhi) });
            ctx.set_scc_nz_pair(rlo, rhi);
            Ok(())
        }
        Opcode::SBfeU32 | Opcode::SBfeI32 => {
            let base = ctx.read_op_u32(inst.src[0]);
            let ctrl = ctx.read_op_u32(inst.src[1]);
            let c0 = ctx.b.const_u32(0);
            let c16 = ctx.b.const_u32(16);
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let c7f = ctx.b.const_u32(0x7F);
            let offset = ctx.b.bitwise_and(ctrl, c31);
            let ctrl_hi = ctx.b.shift_right_logical(ctrl, c16);
            let width = ctx.b.bitwise_and(ctrl_hi, c7f);
            let is_zero = ctx.b.iequal(width, c0);
            let rem = ctx.b.isub(c32, offset);
            let clamped_w = ctx.b.glsl(u32_ty, GlslOp::UMin, &[width, rem], InstFlags::NONE);
            let res = if inst.opcode == Opcode::SBfeU32 {
                let ext = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldUExtract {
                        base,
                        offset,
                        count: clamped_w,
                    },
                );
                ctx.b.select(is_zero, c0, ext)
            } else {
                let base_i = ctx.b.bitcast(i32_ty, base);
                let ext = ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: base_i,
                        offset,
                        count: clamped_w,
                    },
                );
                let ext_u = ctx.b.bitcast(u32_ty, ext);
                ctx.b.select(is_zero, c0, ext_u)
            };
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(())
        }
        Opcode::SBfmB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let s1 = ctx.read_op_u32(inst.src[1]);
            let c31 = ctx.b.const_u32(31);
            let one = ctx.b.const_u32(1);
            let width = ctx.b.bitwise_and(s0, c31);
            let offset = ctx.b.bitwise_and(s1, c31);
            let pow = ctx.b.shift_left(one, width);
            let mask = ctx.b.isub(pow, one);
            let res = ctx.b.shift_left(mask, offset);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::SLshl1AddU32
        | Opcode::SLshl2AddU32
        | Opcode::SLshl3AddU32
        | Opcode::SLshl4AddU32 => {
            let sh_imm = match inst.opcode {
                Opcode::SLshl1AddU32 => 1,
                Opcode::SLshl2AddU32 => 2,
                Opcode::SLshl3AddU32 => 3,
                _ => 4,
            };
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let c_sh = ctx.b.const_u32(sh_imm);
            let shifted = ctx.b.shift_left(a, c_sh);
            let pair_ty = iadd_carry_ty(ctx);
            let st = ctx
                .b
                .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(shifted, b));
            let sum = ctx.b.composite_extract(u32_ty, st, &[0]);
            let carry = ctx.b.composite_extract(u32_ty, st, &[1]);
            ctx.write_op_u32(inst.dst, sum);
            ctx.set_scc_nz_u32(carry);
            Ok(())
        }

        _ => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: inst.encoding,
            opcode: inst.opcode,
        }),
    }
}

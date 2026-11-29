//! Vector comparison lowering (`v_cmp_*` and `v_cmpx_*` for f32/i32/u32).

use vk_rdna_decode::{MachineInst, Opcode, ValuMods};
use vk_spv_ir::{InstFlags, Op};

use super::LowerCtx;
use super::valu_helpers::{default_vcc_op, read_valu_src_f32, read_valu_src_u32};
use crate::error::CompileError;
use crate::wave::{LaneMask, WaveOps};

/// Lowers `v_cmp_*` and `v_cmpx_*` (f32/i32/u32). Returns `Ok(Some(()))` if handled.
pub(crate) fn try_lower_vcmp(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mods: ValuMods,
) -> Result<Option<()>, CompileError> {
    let bool_ty = ctx.b.ty_bool();
    let i32_ty = ctx.b.ty_i32();

    let read_i32_pair = |ctx: &mut LowerCtx<'_>| {
        let u0 = read_valu_src_u32(ctx, inst, 0);
        let u1 = read_valu_src_u32(ctx, inst, 1);
        (ctx.b.bitcast(i32_ty, u0), ctx.b.bitcast(i32_ty, u1))
    };

    let (pred, is_cmpx) = match inst.opcode {
        Opcode::VCmpFF32 | Opcode::VCmpxFF32 => (
            ctx.b.const_bool(false),
            matches!(inst.opcode, Opcode::VCmpxFF32),
        ),
        Opcode::VCmpTruF32 | Opcode::VCmpxTruF32 => (
            ctx.b.const_bool(true),
            matches!(inst.opcode, Opcode::VCmpxTruF32),
        ),
        Opcode::VCmpLtF32 | Opcode::VCmpxLtF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxLtF32),
            )
        }
        Opcode::VCmpEqF32 | Opcode::VCmpxEqF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxEqF32),
            )
        }
        Opcode::VCmpLeF32 | Opcode::VCmpxLeF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThanEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxLeF32),
            )
        }
        Opcode::VCmpGtF32 | Opcode::VCmpxGtF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxGtF32),
            )
        }
        Opcode::VCmpLgF32 | Opcode::VCmpxLgF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdNotEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxLgF32),
            )
        }
        Opcode::VCmpGeF32 | Opcode::VCmpxGeF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxGeF32),
            )
        }
        Opcode::VCmpOF32 | Opcode::VCmpxOF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            let na = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let nb = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(b));
            let either = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(na, nb));
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(either)),
                matches!(inst.opcode, Opcode::VCmpxOF32),
            )
        }
        Opcode::VCmpUF32 | Opcode::VCmpxUF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            let na = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let nb = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(b));
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(na, nb)),
                matches!(inst.opcode, Opcode::VCmpxUF32),
            )
        }
        Opcode::VCmpNgeF32 | Opcode::VCmpxNgeF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::FUnordLessThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxNgeF32),
            )
        }
        Opcode::VCmpNlgF32 | Opcode::VCmpxNlgF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            let ne = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdNotEqual(a, b));
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(ne)),
                matches!(inst.opcode, Opcode::VCmpxNlgF32),
            )
        }
        Opcode::VCmpNgtF32 | Opcode::VCmpxNgtF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            let gt = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(a, b));
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(gt)),
                matches!(inst.opcode, Opcode::VCmpxNgtF32),
            )
        }
        Opcode::VCmpNleF32 | Opcode::VCmpxNleF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::FUnordGreaterThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxNleF32),
            )
        }
        Opcode::VCmpNeqF32 | Opcode::VCmpxNeqF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::FUnordNotEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxNeqF32),
            )
        }
        Opcode::VCmpNltF32 | Opcode::VCmpxNltF32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            let lt = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(a, b));
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(lt)),
                matches!(inst.opcode, Opcode::VCmpxNltF32),
            )
        }

        // --- I32 compares ---
        Opcode::VCmpLtI32 | Opcode::VCmpxLtI32 => {
            let (a, b) = read_i32_pair(ctx);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxLtI32),
            )
        }
        Opcode::VCmpEqI32 | Opcode::VCmpxEqI32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (ctx.b.iequal(a, b), matches!(inst.opcode, Opcode::VCmpxEqI32))
        }
        Opcode::VCmpLeI32 | Opcode::VCmpxLeI32 => {
            let (a, b) = read_i32_pair(ctx);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::SLessThanEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxLeI32),
            )
        }
        Opcode::VCmpGtI32 | Opcode::VCmpxGtI32 => {
            let (a, b) = read_i32_pair(ctx);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SGreaterThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxGtI32),
            )
        }
        Opcode::VCmpNeI32 | Opcode::VCmpxNeI32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxNeI32),
            )
        }
        Opcode::VCmpGeI32 | Opcode::VCmpxGeI32 => {
            let (a, b) = read_i32_pair(ctx);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::SGreaterThanEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxGeI32),
            )
        }

        // --- U32 compares ---
        Opcode::VCmpLtU32 | Opcode::VCmpxLtU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (ctx.b.uless_than(a, b), matches!(inst.opcode, Opcode::VCmpxLtU32))
        }
        Opcode::VCmpEqU32 | Opcode::VCmpxEqU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (ctx.b.iequal(a, b), matches!(inst.opcode, Opcode::VCmpxEqU32))
        }
        Opcode::VCmpLeU32 | Opcode::VCmpxLeU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::ULessThanEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxLeU32),
            )
        }
        Opcode::VCmpGtU32 | Opcode::VCmpxGtU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(a, b)),
                matches!(inst.opcode, Opcode::VCmpxGtU32),
            )
        }
        Opcode::VCmpNeU32 | Opcode::VCmpxNeU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxNeU32),
            )
        }
        Opcode::VCmpGeU32 | Opcode::VCmpxGeU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            (
                ctx.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(a, b)),
                matches!(inst.opcode, Opcode::VCmpxGeU32),
            )
        }

        _ => return Ok(None),
    };

    let active = ctx.read_active();
    if is_cmpx {
        let new_act = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, pred));
        ctx.write_active(new_act);
        // On RDNA2 (GFX10+), `v_cmpx_*` writes ONLY `EXEC` (no SGPR dst).
        // `vk-rdna-decode` records `inst.dst = ExecLo/Exec`, so avoid a redundant
        // ballot + `exec_restore` (which would add 2 barriers under `EmulatedXbuf`).
        if !inst.dst.is_none()
            && !matches!(
                inst.dst.kind(),
                vk_rdna_decode::OperandKind::SpecialReg {
                    reg: vk_rdna_decode::SpecialReg::ExecLo
                        | vk_rdna_decode::SpecialReg::ExecHi
                        | vk_rdna_decode::SpecialReg::Exec,
                    ..
                }
            )
        {
            let mask: LaneMask = ctx
                .wave
                .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, pred, active);
            ctx.write_op_mask(inst.dst, mask);
        }
    } else {
        let mask = ctx
            .wave
            .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, pred, active);
        let dst = if !inst.dst.is_none() {
            inst.dst
        } else {
            default_vcc_op(ctx.key.program_wave)
        };
        ctx.write_op_mask(dst, mask);
    }

    Ok(Some(()))
}

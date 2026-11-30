//! `VINTRP` and `VOP3` pixel shader attribute interpolation lowering:
//! - `v_interp_p1_f32`, `v_interp_p2_f32`, `v_interp_mov_f32` (`p0`, `p10`, `p20`)
//! - `v_interp_p1ll_f16`, `v_interp_p1lv_f16`, `v_interp_p2_f16` (exact RTZ + high-16 preserve)
//! - `PerVertexKHR` barycentric evaluation (`P0 + i*(P1 - P0) + j*(P2 - P0)`)
//! - `--f16-interp-fallback` (decoded smooth half inputs + quad-derivative `ij_quad_eval`)
//! - `--bary-fallback` (smooth `vec3` input at descending `StageLinkMap` location)

use vk_rdna_decode::{MachineInst, Opcode, OperandKind, ValuMods};
use vk_spv_ir::{
    GlslOp, InstFlags, MemoryAccess, Op, Scope, ShaderStage, StorageClass, ValueId, VarDecorations,
};

use super::LowerCtx;
use super::mem_format_tables::{f16_bits, f16_widen_bits};
use super::ps_io::ensure_bary_input;
use crate::error::CompileError;

/// Lowers any `VINTRP` or VOP3 pixel interpolation instruction.
pub fn lower_vintrp(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    inst_idx: usize,
) -> Result<(), CompileError> {
    if ctx.key.stage != ShaderStage::Fragment {
        return Err(CompileError::UnsupportedFeature {
            pc: inst.pc,
            detail: format!("{} is only valid in Fragment shaders", inst.opcode.name()),
        });
    }
    let OperandKind::Attr { attr, chan, high } = inst.src[0].kind() else {
        return Err(CompileError::Lowering {
            pc: inst.pc,
            detail: format!("{} missing Attr operand", inst.opcode.name()),
        });
    };
    let mods = inst.valu_mods();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();

    match inst.opcode {
        Opcode::VInterpMovF32 => {
            let sel = match inst.src[1].kind() {
                OperandKind::InterpParam(s) => s,
                _ => 2,
            };
            let mut val_f = match sel {
                0 => eval_attribute(ctx, attr, chan, false, None, None, Some(1))?,
                1 => eval_attribute(ctx, attr, chan, false, None, None, Some(2))?,
                2 => eval_attribute(ctx, attr, chan, true, None, None, None)?,
                other => {
                    return Err(CompileError::UnsupportedFeature {
                        pc: inst.pc,
                        detail: format!("v_interp_mov_f32 unsupported vertex select {other}"),
                    });
                }
            };
            if is_fp16_ps_input(ctx, attr) && sel == 2 {
                val_f = roundtrip_f16_rne(ctx, val_f);
            }
            val_f = apply_f32_omod_clamp(ctx, val_f, mods);
            let bits = ctx.b.bitcast(u32_ty, val_f);
            ctx.write_op_u32(inst.dst, bits);
            Ok(())
        }
        Opcode::VInterpP1F32 | Opcode::VInterpP2F32 => {
            let is_p1 = inst.opcode == Opcode::VInterpP1F32;
            let ij = resolve_computed_ij(ctx, inst, inst_idx, attr, chan, false, is_p1);
            let mut val_f = eval_attribute(ctx, attr, chan, false, None, ij, None)?;
            if is_fp16_ps_input(ctx, attr) {
                val_f = roundtrip_f16_rne(ctx, val_f);
            }
            if !is_p1 {
                val_f = apply_f32_omod_clamp(ctx, val_f, mods);
            }
            let bits = ctx.b.bitcast(u32_ty, val_f);
            ctx.write_op_u32(inst.dst, bits);
            Ok(())
        }
        Opcode::VInterpP1llF16 | Opcode::VInterpP1lvF16 | Opcode::VInterpP2F16 => {
            let is_p1 = matches!(
                inst.opcode,
                Opcode::VInterpP1llF16 | Opcode::VInterpP1lvF16
            );
            let half = u8::from(high);
            let ij = resolve_computed_ij(ctx, inst, inst_idx, attr, chan, high, is_p1);
            let val_f = eval_attribute(ctx, attr, chan, false, Some(half), ij, None)?;
            if inst.opcode == Opcode::VInterpP2F16 {
                // DX10_CLAMP=1 (`IsNan -> +0.0`, `NClamp`) when VOP3 clamp bit is set; narrow RTZ;
                // preserve high 16 bits of vdst!
                let clamped = if mods.clamp {
                    let bool_ty = ctx.b.ty_bool();
                    let f0 = ctx.b.const_f32(0.0);
                    let f1 = ctx.b.const_f32(1.0);
                    let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(val_f));
                    let safe = ctx.b.select(is_nan, f0, val_f);
                    ctx.b.glsl(
                        f32_ty,
                        GlslOp::NClamp,
                        &[safe, f0, f1],
                        InstFlags::NO_CONTRACTION,
                    )
                } else {
                    val_f
                };
                let lo16 = f16_bits(ctx, clamped, true);
                let old = ctx.read_op_u32(inst.dst);
                let c0 = ctx.b.const_u32(0);
                let c16 = ctx.b.const_u32(16);
                let merged = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldInsert {
                        base: old,
                        insert: lo16,
                        offset: c0,
                        count: c16,
                    },
                );
                ctx.write_op_u32(inst.dst, merged);
            } else {
                let bits = ctx.b.bitcast(u32_ty, val_f);
                ctx.write_op_u32(inst.dst, bits);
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

fn is_fp16_ps_input(ctx: &LowerCtx<'_>, attr: u8) -> bool {
    if ctx
        .abi
        .meta
        .ps_inputs
        .iter()
        .any(|r| r.attr == attr && (r.is_fp16() || r.is_pack2()))
    {
        return true;
    }
    ctx.abi
        .meta
        .stage_link
        .as_ref()
        .and_then(|l| l.ps_entry(attr))
        .is_some_and(|e| e.fp16 || e.pack2)
}

fn resolve_computed_ij(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    inst_idx: usize,
    attr: u8,
    chan: u8,
    high: bool,
    is_p1: bool,
) -> Option<(ValueId, ValueId)> {
    if !ctx.ps_analysis.computed_ij_insts.contains_key(&inst_idx) {
        return None;
    }
    let f32_ty = ctx.b.ty_f32();
    let v_bits = ctx.read_op_u32(inst.src[1]);
    let v_f = ctx.b.bitcast(f32_ty, v_bits);
    let key = (attr, chan, high);
    if is_p1 {
        // Back computed I capture with a Function-scope local variable so `p1` and `p2` straddling
        // a CFG block or loop edge never violate SPIR-V SSA dominance.
        let slot = if let Some(&var) = ctx.ps_state.computed_i_capture.get(&key) {
            var
        } else {
            let name = format!("ij_i_{attr}_{chan}_{}", u8::from(high));
            let (_, var) = ctx.b.add_local_var(f32_ty, Some(&name));
            ctx.ps_state.computed_i_capture.insert(key, var);
            var
        };
        ctx.b.store(slot, v_f, MemoryAccess::NONE);
        let j_bits = ctx.read_vgpr(1);
        let j_f = ctx.b.bitcast(f32_ty, j_bits);
        Some((v_f, j_f))
    } else {
        let i_f = if let Some(&var) = ctx.ps_state.computed_i_capture.get(&key) {
            ctx.b.load(f32_ty, var, MemoryAccess::NONE, InstFlags::NONE)
        } else {
            let i_bits = ctx.read_vgpr(0);
            ctx.b.bitcast(f32_ty, i_bits)
        };
        Some((i_f, v_f))
    }
}

fn ensure_ps_attr_input(ctx: &mut LowerCtx<'_>, attr: u8) -> (ValueId, bool) {
    if let Some(&entry) = ctx.ps_state.attr_inputs.get(&attr) {
        return entry;
    }
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    let is_pv = ctx.ps_analysis.per_vertex_attrs.contains(&attr);
    let is_flat = !is_pv && ctx.ps_analysis.flat_attrs.contains(&attr);
    let (loc, per_prim) = if let Some(link) = &ctx.abi.meta.stage_link {
        let l = link.ps_location(attr);
        let pp = link.ps_entry(attr).is_some_and(|e| e.per_primitive);
        (l, pp)
    } else {
        (u32::from(attr), false)
    };

    let (var_ty, decos, name) = if is_pv {
        let c3 = ctx.b.const_u32(3);
        let arr_ty = ctx.b.ty_array(v4f32_ty, c3, None);
        (
            arr_ty,
            VarDecorations {
                location: Some(loc),
                per_vertex_khr: true,
                ..Default::default()
            },
            format!("in_pv_attr{attr}"),
        )
    } else {
        (
            v4f32_ty,
            VarDecorations {
                location: Some(loc),
                flat: is_flat || per_prim,
                per_primitive_ext: per_prim,
                ..Default::default()
            },
            format!("in_attr{attr}"),
        )
    };
    let (_, var) = ctx
        .b
        .add_global(StorageClass::Input, var_ty, decos, Some(&name));
    ctx.ps_state.attr_inputs.insert(attr, (var, is_pv));
    (var, is_pv)
}

fn ensure_f16_half_input(ctx: &mut LowerCtx<'_>, attr: u8, half: u8) -> ValueId {
    let key = (attr, half & 1);
    if let Some(&v) = ctx.ps_state.f16_half_inputs.get(&key) {
        return v;
    }
    let loc = if let Some(link) = &ctx.abi.meta.stage_link {
        link.f16_half_location(attr, half)
    } else {
        crate::stage_link::F16_HALF_TOP
            .saturating_sub(2 * u32::from(attr))
            .saturating_sub(1)
            .saturating_add(u32::from(half & 1))
    };
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    let name = format!("in_f16h{attr}_{}", half & 1);
    let (_, var) = ctx.b.add_global(
        StorageClass::Input,
        v4f32_ty,
        VarDecorations {
            location: Some(loc),
            ..Default::default()
        },
        Some(&name),
    );
    ctx.ps_state.f16_half_inputs.insert(key, var);
    var
}

fn eval_attribute(
    ctx: &mut LowerCtx<'_>,
    attr: u8,
    chan: u8,
    flat: bool,
    half: Option<u8>,
    ij: Option<(ValueId, ValueId)>,
    vertex_delta: Option<u32>,
) -> Result<ValueId, CompileError> {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let in_f32_ptr = ctx.b.ty_ptr(StorageClass::Input, f32_ty);
    let c_chan = ctx.b.const_u32(u32::from(chan & 3));

    // `--f16-interp-fallback`: smooth pre-decoded half inputs at descending locations.
    if let Some(h) = half
        && ctx.ps_analysis.f16_half_attrs.contains(&attr)
    {
        let var = ensure_f16_half_input(ctx, attr, h);
        let p = ctx
            .b
            .access_chain(in_f32_ptr, var, &[c_chan], InstFlags::NONE);
        let p_c = ctx.b.load(f32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
        if let Some(ij_pair) = ij {
            return Ok(ij_quad_eval(ctx, p_c, ij_pair));
        }
        return Ok(p_c);
    }

    let (var, is_pv) = ensure_ps_attr_input(ctx, attr);
    if !is_pv {
        if let Some(vd) = vertex_delta {
            return Err(CompileError::UnsupportedFeature {
                pc: 0,
                detail: format!("v_interp_mov_f32 p{vd}0 requires PerVertexKHR input"),
            });
        }
        if half.is_some() {
            return Err(CompileError::UnsupportedFeature {
                pc: 0,
                detail: "v_interp_*_f16 with --bary-fallback requires --f16-interp-fallback"
                    .to_string(),
            });
        }
        let p = ctx
            .b
            .access_chain(in_f32_ptr, var, &[c_chan], InstFlags::NONE);
        let p_c = ctx.b.load(f32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
        if let Some(ij_pair) = ij {
            return Ok(ij_quad_eval(ctx, p_c, ij_pair));
        }
        return Ok(p_c);
    }

    // PerVertexKHR path: load vertex 0 (flat) or vertices 0..=2.
    let count = if flat { 1usize } else { 3usize };
    let mut pv = [ctx.b.const_f32(0.0); 3];
    for (k, slot) in pv.iter_mut().enumerate().take(count) {
        let ck = ctx.b.const_u32(k as u32);
        let p = ctx
            .b
            .access_chain(in_f32_ptr, var, &[ck, c_chan], InstFlags::NONE);
        let raw_f = ctx.b.load(f32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
        *slot = if let Some(h) = half {
            let bits = ctx.b.bitcast(u32_ty, raw_f);
            let pair = ctx
                .b
                .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[bits], InstFlags::NONE);
            ctx.b
                .composite_extract(f32_ty, pair, &[u32::from(h & 1)])
        } else {
            raw_f
        };
    }

    if flat {
        return Ok(pv[0]);
    }
    if let Some(vd) = vertex_delta {
        let vk = pv[(vd as usize).min(2)];
        return Ok(ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(vk, pv[0])));
    }

    let (i_w, j_w) = if let Some(pair) = ij {
        pair
    } else {
        let bvar = ensure_bary_input(ctx);
        let bc = ctx
            .b
            .load(v3f32_ty, bvar, MemoryAccess::NONE, InstFlags::NONE);
        let bi = ctx.b.composite_extract(f32_ty, bc, &[1]);
        let bj = ctx.b.composite_extract(f32_ty, bc, &[2]);
        (bi, bj)
    };

    let mut d1 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(pv[1], pv[0]));
    let mut d2 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(pv[2], pv[0]));
    if half.is_some() {
        // SHADER-468: SPI stores f16 deltas rounded to f16 before f32 weighting.
        d1 = roundtrip_f16_rne(ctx, d1);
        d2 = roundtrip_f16_rne(ctx, d2);
    }
    let m1 = ctx.b.fmul_no_contraction(d1, i_w);
    let s = ctx.b.fadd_no_contraction(pv[0], m1);
    let m2 = ctx.b.fmul_no_contraction(d2, j_w);
    Ok(ctx.b.fadd_no_contraction(s, m2))
}

/// Evaluates `P(i, j)` from smooth `p_c` using 2×2 quad finite differences via
/// `OpGroupNonUniformQuadSwap` (`--f16-interp-fallback` / `--bary-fallback` computed-I/J path).
fn ij_quad_eval(ctx: &mut LowerCtx<'_>, p_c: ValueId, (i, j): (ValueId, ValueId)) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let bool_ty = ctx.b.ty_bool();
    let bvar = ensure_bary_input(ctx);
    let bc = ctx
        .b
        .load(v3f32_ty, bvar, MemoryAccess::NONE, InstFlags::NONE);
    let ic = ctx.b.composite_extract(f32_ty, bc, &[1]);
    let jc = ctx.b.composite_extract(f32_ty, bc, &[2]);

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let f0 = ctx.b.const_f32(0.0);
    let f1 = ctx.b.const_f32(1.0);

    // QuadSwapHorizontal (0) & QuadSwapVertical (1) give exact 2x2 finite differences!
    // Sign of (swap - self) flips between left/right and top/bottom lanes, which cancels cleanly
    // in both numerator and determinant `det = dix*djy - diy*djx`!
    let quad_diff = |ctx: &mut LowerCtx<'_>, v: ValueId| -> (ValueId, ValueId) {
        let vh = ctx.b.quad_swap(Scope::Subgroup, v, c0);
        let vv = ctx.b.quad_swap(Scope::Subgroup, v, c1);
        let dx = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(vh, v));
        let dy = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(vv, v));
        (dx, dy)
    };

    let (dix, diy) = quad_diff(ctx, ic);
    let (djx, djy) = quad_diff(ctx, jc);
    let (dpx, dpy) = quad_diff(ctx, p_c);

    let det0 = ctx.b.fmul_no_contraction(dix, djy);
    let det1 = ctx.b.fmul_no_contraction(diy, djx);
    let det = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(det0, det1));
    let abs_det = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[det], InstFlags::NONE);
    let min_norm = ctx.b.const_f32(f32::MIN_POSITIVE);
    let det_ok = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(abs_det, min_norm));
    let safe_det = ctx.b.select(det_ok, det, f1);
    let idet = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FDiv(f1, safe_det));

    let di = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(i, ic));
    let dj = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(j, jc));
    let na0 = ctx.b.fmul_no_contraction(di, djy);
    let na1 = ctx.b.fmul_no_contraction(dj, diy);
    let na = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(na0, na1));
    let alp = ctx.b.fmul_no_contraction(na, idet);

    let nb0 = ctx.b.fmul_no_contraction(dix, dj);
    let nb1 = ctx.b.fmul_no_contraction(djx, di);
    let nb = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(nb0, nb1));
    let bet = ctx.b.fmul_no_contraction(nb, idet);

    let mx = ctx.b.fmul_no_contraction(alp, dpx);
    let s = ctx.b.fadd_no_contraction(p_c, mx);
    let my = ctx.b.fmul_no_contraction(bet, dpy);
    let r0 = ctx.b.fadd_no_contraction(s, my);
    let _ = f0;
    ctx.b.select(det_ok, r0, p_c)
}

fn roundtrip_f16_rne(ctx: &mut LowerCtx<'_>, val_f: ValueId) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let h16 = f16_bits(ctx, val_f, false);
    let wide = f16_widen_bits(ctx, h16);
    ctx.b.bitcast(f32_ty, wide)
}

fn apply_f32_omod_clamp(ctx: &mut LowerCtx<'_>, mut val_f: ValueId, mods: ValuMods) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    match mods.omod {
        1 => {
            let f2 = ctx.b.const_f32(2.0);
            val_f = ctx.b.fmul_no_contraction(val_f, f2);
        }
        2 => {
            let f4 = ctx.b.const_f32(4.0);
            val_f = ctx.b.fmul_no_contraction(val_f, f4);
        }
        3 => {
            let fhalf = ctx.b.const_f32(0.5);
            val_f = ctx.b.fmul_no_contraction(val_f, fhalf);
        }
        _ => {}
    }
    if mods.clamp {
        let bool_ty = ctx.b.ty_bool();
        let f0 = ctx.b.const_f32(0.0);
        let f1 = ctx.b.const_f32(1.0);
        let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(val_f));
        let safe = ctx.b.select(is_nan, f0, val_f);
        val_f = ctx
            .b
            .glsl(f32_ty, GlslOp::NClamp, &[safe, f0, f1], InstFlags::NO_CONTRACTION);
    }
    val_f
}

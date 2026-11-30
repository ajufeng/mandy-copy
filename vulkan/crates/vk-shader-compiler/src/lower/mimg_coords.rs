//! Shared `MIMG` coordinate transforms (cube-map mapping, unnormalized scaling, texel-offset
//! decoding & folding, `S#` depth compare fallback) and image query ops (`image_get_resinfo`,
//! `image_get_lod`).

use smallvec::SmallVec;
use vk_rdna_decode::MachineInst;
use vk_spv_ir::{GlslOp, InstFlags, Op, Scope, ShaderStage, ValueId};

use super::LowerCtx;
use super::mimg::{
    D16PackMode, build_f32_coord, read_mimg_addr_vgprs, store_mimg_result, unpack_a16_floats,
};
use super::mimg_desc::{
    MimgDimInfo, desc_sampled_index, lookup_sampler, lookup_tsharp, mimg_dim_info,
};
use crate::error::CompileError;
use crate::wave::WaveOps;

/// Decodes a packed 3×6-bit signed texel offset VGPR into `i32` / `ivec2` / `ivec3`.
pub(crate) fn decode_texel_offset(ctx: &mut LowerCtx<'_>, raw_off: ValueId, spatial: u8) -> ValueId {
    let i32_ty = ctx.b.ty_i32();
    let raw_i = ctx.b.bitcast(i32_ty, raw_off);
    let c6 = ctx.b.const_u32(6);
    let mut comps: SmallVec<[ValueId; 3]> = SmallVec::new();
    for axis in 0..spatial {
        let off = ctx.b.const_u32(u32::from(axis) * 8);
        let c = ctx.b.emit_val(
            i32_ty,
            InstFlags::NONE,
            Op::BitFieldSExtract {
                base: raw_i,
                offset: off,
                count: c6,
            },
        );
        comps.push(c);
    }
    if spatial == 1 {
        comps[0]
    } else {
        let vec_ty = ctx.b.ty_vec(i32_ty, spatial);
        ctx.b.composite_construct(vec_ty, &comps)
    }
}

/// Transforms RDNA2 cube-map coordinates `(s, t, face)` into 6-layer 2D-array `(s-1, t-1, layer)`.
pub(crate) fn apply_cube_coords(ctx: &mut LowerCtx<'_>, coords: &mut [ValueId]) {
    if coords.len() < 3 {
        return;
    }
    let f32_ty = ctx.b.ty_f32();
    let f1 = ctx.b.const_f32(1.0);
    let f2 = ctx.b.const_f32(2.0);
    let f_eighth = ctx.b.const_f32(0.125);
    coords[0] = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(coords[0], f1));
    coords[1] = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(coords[1], f1));
    let q = ctx.b.emit_val(
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FMul(coords[2], f_eighth),
    );
    let fl = ctx.b.glsl(f32_ty, GlslOp::Floor, &[q], InstFlags::NONE);
    let d = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FMul(fl, f2));
    coords[2] = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(coords[2], d));
}

/// Scales spatial float coordinates by `1 / imageSize(img, 0)` when `unorm` (`unrm`) is set.
pub(crate) fn apply_unorm_scale(
    ctx: &mut LowerCtx<'_>,
    img: ValueId,
    coords: &mut [ValueId],
    dim: MimgDimInfo,
) {
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let c0_i = ctx.b.const_i32(0);
    let q_ty = match dim.sampled_coord_count {
        1 => i32_ty,
        2 => ctx.b.ty_vec(i32_ty, 2),
        _ => ctx.b.ty_vec(i32_ty, 3),
    };
    let sz = ctx.b.emit_val(
        q_ty,
        InstFlags::NONE,
        Op::ImageQuerySizeLod {
            image: img,
            lod: c0_i,
        },
    );
    let f1 = ctx.b.const_f32(1.0);
    for (axis, coord) in coords
        .iter_mut()
        .enumerate()
        .take(usize::from(dim.spatial_count))
    {
        let ext_i = if dim.sampled_coord_count == 1 {
            sz
        } else {
            ctx.b.composite_extract(i32_ty, sz, &[axis as u32])
        };
        let ext_f = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(ext_i));
        let safe_f = ctx
            .b
            .glsl(f32_ty, GlslOp::FMax, &[ext_f, f1], InstFlags::NONE);
        *coord = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FDiv(*coord, safe_f));
    }
}

/// Applies S# `DEPTH_COMPARE_FUNC` (`SQ_IMG_SAMP_WORD0[14:12]`) comparing `dref` against depth `d`.
///
/// Used when an explicit-LOD shadow gather (`image_gather4_c_l*`) cannot issue `OpImageDrefGather`
/// (which has no `Lod` operand in Vulkan SPIR-V).
pub(crate) fn apply_depth_compare(
    ctx: &mut LowerCtx<'_>,
    ssamp_w0: ValueId,
    dref: ValueId,
    depth: ValueId,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c12 = ctx.b.const_u32(12);
    let c3 = ctx.b.const_u32(3);
    let func = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: ssamp_w0,
            offset: c12,
            count: c3,
        },
    );

    let lt = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(dref, depth));
    let eq = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(dref, depth));
    let le = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThanEqual(dref, depth));
    let gt = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(dref, depth));
    let ne = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FUnordNotEqual(dref, depth));
    let ge = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(dref, depth));
    let c_false = ctx.b.const_bool(false);
    let c_true = ctx.b.const_bool(true);

    let cases = [
        (1u32, lt),
        (2u32, eq),
        (3u32, le),
        (4u32, gt),
        (5u32, ne),
        (6u32, ge),
        (7u32, c_true),
    ];
    let mut pass = c_false;
    for (code, pred) in cases {
        let cc = ctx.b.const_u32(code);
        let is_c = ctx.b.iequal(func, cc);
        pass = ctx.b.select(is_c, pred, pass);
    }
    let f1 = ctx.b.const_f32(1.0);
    let f0 = ctx.b.const_f32(0.0);
    ctx.b.select(pass, f1, f0)
}

/// Folds a dynamic texel offset into spatial float coordinates (`--texel-offset-fallback`).
///
/// For implicit-LOD fragment samples, also computes fine 2×2 quad gradients via
/// `OpGroupNonUniformQuadSwap` with odd-lane sign correction (and optional `exp2(bias)` scaling
/// for `image_sample_b_o`) so the folded sample uses explicit `Grad` derivatives.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_texel_offset(
    ctx: &mut LowerCtx<'_>,
    img: ValueId,
    coords: &mut [ValueId],
    off_vec: ValueId,
    dim: MimgDimInfo,
    lod_val: Option<ValueId>,
    bias: Option<ValueId>,
    implicit_ps: bool,
) -> Option<(ValueId, ValueId)> {
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let c0_i = ctx.b.const_i32(0);
    let level_i = if let Some(lf) = lod_val {
        let fl = ctx.b.glsl(f32_ty, GlslOp::Floor, &[lf], InstFlags::NONE);
        let li = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(fl));
        let lv = ctx
            .b
            .emit_val(i32_ty, InstFlags::NONE, Op::ImageQueryLevels { image: img });
        let c1_i = ctx.b.const_i32(1);
        let max_lv = ctx.b.isub(lv, c1_i);
        let clamped_hi = ctx
            .b
            .glsl(i32_ty, GlslOp::SMax, &[max_lv, c0_i], InstFlags::NONE);
        ctx.b
            .glsl(i32_ty, GlslOp::SClamp, &[li, c0_i, clamped_hi], InstFlags::NONE)
    } else {
        c0_i
    };

    let grads = if implicit_ps {
        let bool_ty = ctx.b.ty_bool();
        let c0_u = ctx.b.const_u32(0);
        let c1_u = ctx.b.const_u32(1);
        let c2_u = ctx.b.const_u32(2);
        let lid = ctx.wave.lane_id(&mut ctx.b, &mut ctx.wave_state);
        let odd_x_bits = ctx.b.bitwise_and(lid, c1_u);
        let is_odd_x = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(odd_x_bits, c0_u));
        let odd_y_bits = ctx.b.bitwise_and(lid, c2_u);
        let is_odd_y = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(odd_y_bits, c0_u));
        let bias_scale = bias.map(|b| ctx.b.glsl(f32_ty, GlslOp::Exp2, &[b], InstFlags::NONE));
        let mut dxs = SmallVec::<[ValueId; 3]>::new();
        let mut dys = SmallVec::<[ValueId; 3]>::new();
        for &c in &coords[..usize::from(dim.spatial_count)] {
            let hx = ctx.b.quad_swap(Scope::Subgroup, c, c0_u);
            let hy = ctx.b.quad_swap(Scope::Subgroup, c, c1_u);
            let dx_pos = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(hx, c));
            let dx_neg = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(c, hx));
            let mut dx = ctx.b.select(is_odd_x, dx_neg, dx_pos);
            let dy_pos = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(hy, c));
            let dy_neg = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(c, hy));
            let mut dy = ctx.b.select(is_odd_y, dy_neg, dy_pos);
            if let Some(sc) = bias_scale {
                dx = ctx
                    .b
                    .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FMul(dx, sc));
                dy = ctx
                    .b
                    .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FMul(dy, sc));
            }
            dxs.push(dx);
            dys.push(dy);
        }
        if dim.raw_dim == 4 {
            let f0 = ctx.b.const_f32(0.0);
            dxs.push(f0);
            dys.push(f0);
        }
        Some((build_f32_coord(ctx, &dxs), build_f32_coord(ctx, &dys)))
    } else {
        None
    };

    let q_ty = match dim.sampled_coord_count {
        1 => i32_ty,
        2 => ctx.b.ty_vec(i32_ty, 2),
        _ => ctx.b.ty_vec(i32_ty, 3),
    };
    let sz = ctx.b.emit_val(
        q_ty,
        InstFlags::NONE,
        Op::ImageQuerySizeLod {
            image: img,
            lod: level_i,
        },
    );
    let f1 = ctx.b.const_f32(1.0);
    for (axis, coord) in coords
        .iter_mut()
        .enumerate()
        .take(usize::from(dim.spatial_count))
    {
        let ext_i = if dim.sampled_coord_count == 1 {
            sz
        } else {
            ctx.b.composite_extract(i32_ty, sz, &[axis as u32])
        };
        let off_i = if dim.spatial_count == 1 {
            off_vec
        } else {
            ctx.b.composite_extract(i32_ty, off_vec, &[axis as u32])
        };
        let ext_f = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(ext_i));
        let safe_f = ctx
            .b
            .glsl(f32_ty, GlslOp::FMax, &[ext_f, f1], InstFlags::NONE);
        let off_f = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(off_i));
        let delta = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FDiv(off_f, safe_f));
        *coord = ctx.b.fadd_no_contraction(*coord, delta);
    }
    grads
}

/// Lowers `image_get_resinfo`.
pub(crate) fn lower_image_resinfo(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let dim = mimg_dim_info(flags.dim);
    let raw = read_mimg_addr_vgprs(ctx, inst);
    let level_u = raw.first().copied().unwrap_or_else(|| ctx.b.const_u32(0));

    let t_desc = lookup_tsharp(ctx, inst.src[1], flags.r128);
    let idx = desc_sampled_index(ctx, t_desc, dim);
    let (img, _) =
        ctx.abi
            .load_bindless_image(&mut ctx.b, dim.sampled_binding, 0, idx, t_desc.non_uniform);

    let i32_ty = ctx.b.ty_i32();
    let u32_ty = ctx.b.ty_u32();
    let c0_i = ctx.b.const_i32(0);
    let c0_u = ctx.b.const_u32(0);
    let c1_u = ctx.b.const_u32(1);

    let q_ty = match dim.sampled_coord_count {
        1 => i32_ty,
        2 => ctx.b.ty_vec(i32_ty, 2),
        _ => ctx.b.ty_vec(i32_ty, 3),
    };

    let (sz, ok, tail_u) = if dim.is_msaa {
        let s = ctx
            .b
            .emit_val(q_ty, InstFlags::NONE, Op::ImageQuerySize { image: img });
        let ok = ctx.b.iequal(level_u, c0_u);
        (s, ok, c1_u)
    } else {
        let levels_i = ctx
            .b
            .emit_val(i32_ty, InstFlags::NONE, Op::ImageQueryLevels { image: img });
        let levels_u = ctx.b.bitcast(u32_ty, levels_i);
        let ok = ctx.b.uless_than(level_u, levels_u);
        let lod_i = ctx.b.bitcast(i32_ty, level_u);
        let safe_lod = ctx.b.select(ok, lod_i, c0_i);
        let s = ctx.b.emit_val(
            q_ty,
            InstFlags::NONE,
            Op::ImageQuerySizeLod {
                image: img,
                lod: safe_lod,
            },
        );
        (s, ok, levels_u)
    };

    let mut comps = [c0_u; 4];
    for (axis, slot) in comps
        .iter_mut()
        .enumerate()
        .take(usize::from(dim.coord_count))
    {
        // For SQ_RSRC_IMG_1D_ARRAY bound on 2D-array Binding 3, extract width (0) & layers (2).
        let src_axis = if dim.raw_dim == 4 && axis == 1 {
            2u32
        } else {
            axis as u32
        };
        let ext_i = if dim.sampled_coord_count == 1 {
            sz
        } else {
            ctx.b.composite_extract(i32_ty, sz, &[src_axis])
        };
        let mut ext_u = ctx.b.bitcast(u32_ty, ext_i);
        if dim.raw_dim == 5 && axis == 2 {
            let w3 = ctx.read_op_u32_offset(inst.src[1], 3, false);
            let c12 = ctx.b.const_u32(12);
            let c4 = ctx.b.const_u32(4);
            let base = ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: w3,
                    offset: c12,
                    count: c4,
                },
            );
            let shift = ctx.b.iadd(base, level_u);
            // Clamp shift to [0, 31] to prevent SPIR-V UB on OOB mip queries (`shift >= 32`).
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let safe_shift = ctx
                .b
                .glsl(u32_ty, GlslOp::UMin, &[shift, c31], InstFlags::NONE);
            let mini_raw = ctx.b.shift_right_logical(ext_u, safe_shift);
            let bool_ty = ctx.b.ty_bool();
            let over = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(shift, c32));
            let mini = ctx.b.select(over, c0_u, mini_raw);
            ext_u = ctx.b.glsl(u32_ty, GlslOp::UMax, &[mini, c1_u], InstFlags::NONE);
        }
        *slot = ctx.b.select(ok, ext_u, c0_u);
    }
    comps[3] = tail_u;

    store_mimg_result(
        ctx,
        inst,
        comps,
        flags.dmask,
        false,
        flags.tfe,
        D16PackMode::Int,
    );
    Ok(())
}

/// Lowers `image_get_lod` (Fragment shaders only).
pub(crate) fn lower_image_get_lod(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
) -> Result<(), CompileError> {
    if ctx.key.stage != ShaderStage::Fragment {
        return Err(CompileError::UnsupportedFeature {
            pc: inst.pc,
            detail: "image_get_lod is only valid in Fragment shaders".to_string(),
        });
    }
    let flags = inst.mem_flags();
    let dim = mimg_dim_info(flags.dim);
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);

    let raw = read_mimg_addr_vgprs(ctx, inst);
    let coords: Vec<ValueId> = if flags.a16 {
        unpack_a16_floats(ctx, &raw)
    } else {
        raw.iter().map(|&u| ctx.b.bitcast(f32_ty, u)).collect()
    };
    let sc = usize::from(dim.spatial_count);
    let mut sp_coords = Vec::with_capacity(usize::from(dim.sampled_spatial_count));
    for i in 0..sc {
        let mut c = coords.get(i).copied().unwrap_or_else(|| ctx.b.const_f32(0.0));
        if dim.raw_dim == 3 {
            let f1 = ctx.b.const_f32(1.0);
            c = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(c, f1));
        }
        sp_coords.push(c);
    }
    if dim.raw_dim == 4 {
        sp_coords.push(ctx.b.const_f32(0.0));
    }
    let coord_val = build_f32_coord(ctx, &sp_coords);

    let t_desc = lookup_tsharp(ctx, inst.src[1], flags.r128);
    let s_desc = lookup_sampler(ctx, inst.dst2);
    let img_idx = desc_sampled_index(ctx, t_desc, dim);
    let (img, img_ty) =
        ctx.abi
            .load_bindless_image(&mut ctx.b, dim.sampled_binding, 0, img_idx, t_desc.non_uniform);
    let smp = ctx
        .abi
        .load_bindless_sampler(&mut ctx.b, s_desc.index, s_desc.non_uniform);
    let si_ty = ctx.b.ty_sampled_image(img_ty);
    let si_flags = if t_desc.non_uniform || s_desc.non_uniform {
        InstFlags::NON_UNIFORM
    } else {
        InstFlags::NONE
    };
    let si = ctx.b.sampled_image(si_ty, img, smp, si_flags);

    let lod = ctx.b.emit_val(
        v2f32_ty,
        InstFlags::NONE,
        Op::ImageQueryLod {
            sampled_image: si,
            coord: coord_val,
        },
    );
    let u32_ty = ctx.b.ty_u32();
    let c0 = ctx.b.const_u32(0);
    let l0_f = ctx.b.composite_extract(f32_ty, lod, &[0]);
    let l1_f = ctx.b.composite_extract(f32_ty, lod, &[1]);
    let l0 = ctx.b.bitcast(u32_ty, l0_f);
    let l1 = ctx.b.bitcast(u32_ty, l1_f);
    let dmask = if flags.dmask == 0 { 0x3 } else { flags.dmask & 0x3 };
    store_mimg_result(
        ctx,
        inst,
        [l0, l1, c0, c0],
        dmask,
        false,
        flags.tfe,
        D16PackMode::Float,
    );
    Ok(())
}

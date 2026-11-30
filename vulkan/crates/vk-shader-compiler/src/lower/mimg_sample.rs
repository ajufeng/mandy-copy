//! `image_sample*` and `image_gather4*` lowering, texel offset decoding/folding, unnormalized
//! coordinate scaling, and shadow depth comparison.

use smallvec::SmallVec;
use vk_rdna_decode::MachineInst;
use vk_spv_ir::{GlslOp, ImageOperands, InstFlags, Op, ShaderStage, ValueId};

use super::LowerCtx;
use super::mimg::{
    D16PackMode, build_f32_coord, read_mimg_addr_vgprs, store_mimg_result, unpack_a16_floats,
    vec4_to_u32_channels,
};
use super::mimg_coords::{
    apply_cube_coords, apply_depth_compare, apply_unorm_scale, decode_texel_offset,
    fold_texel_offset,
};
use super::mimg_desc::{desc_sampled_index, lookup_sampler, lookup_tsharp, mimg_dim_info};
use crate::error::CompileError;

struct SampleFlags {
    has_o: bool,
    has_b: bool,
    has_c: bool,
    has_d: bool,
    is_g16: bool,
    has_l: bool,
    has_lz: bool,
    has_cl: bool,
}

fn parse_sample_flags(name: &str) -> SampleFlags {
    let mut f = SampleFlags {
        has_o: false,
        has_b: false,
        has_c: false,
        has_d: false,
        is_g16: false,
        has_l: false,
        has_lz: false,
        has_cl: false,
    };
    for part in name.split('_').skip(2) {
        match part {
            "o" => f.has_o = true,
            "b" => f.has_b = true,
            "c" => f.has_c = true,
            "d" | "cd" => f.has_d = true,
            "g16" => f.is_g16 = true,
            "l" => f.has_l = true,
            "lz" => f.has_lz = true,
            "cl" => f.has_cl = true,
            _ => {}
        }
    }
    f
}

/// Lowers `image_sample*` (implicit/explicit LOD, bias, grad, compare, offset, lz, cl, a16, d16).
pub(crate) fn lower_image_sample(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let sf = parse_sample_flags(inst.opcode.name());
    let dim = mimg_dim_info(flags.dim);
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    let raw = read_mimg_addr_vgprs(ctx, inst);
    let mut pos = 0usize;
    let take_u32 = |pos: &mut usize, ctx: &mut LowerCtx<'_>| -> ValueId {
        let v = raw.get(*pos).copied().unwrap_or_else(|| ctx.b.const_u32(0));
        *pos += 1;
        v
    };

    let raw_off = sf.has_o.then(|| take_u32(&mut pos, ctx));
    let bias = sf.has_b.then(|| {
        let u = take_u32(&mut pos, ctx);
        if flags.a16 {
            // GFX10 A16: bias is an f16 stored in the low 16 bits of its VGPR.
            let v2f = ctx.b.ty_vec(f32_ty, 2);
            let pair = ctx
                .b
                .glsl(v2f, GlslOp::UnpackHalf2x16, &[u], InstFlags::NONE);
            ctx.b.composite_extract(f32_ty, pair, &[0])
        } else {
            ctx.b.bitcast(f32_ty, u)
        }
    });
    let z_cmp = sf.has_c.then(|| {
        let u = take_u32(&mut pos, ctx);
        ctx.b.bitcast(f32_ty, u)
    });

    let grad_pair = if sf.has_d {
        let g = usize::from(dim.spatial_count);
        let (mut dx_v, mut dy_v) = if sf.is_g16 {
            let per_axis = g.div_ceil(2);
            let mut dx_w = Vec::with_capacity(per_axis);
            let mut dy_w = Vec::with_capacity(per_axis);
            for _ in 0..per_axis {
                dx_w.push(take_u32(&mut pos, ctx));
            }
            for _ in 0..per_axis {
                dy_w.push(take_u32(&mut pos, ctx));
            }
            let ux = unpack_a16_floats(ctx, &dx_w);
            let uy = unpack_a16_floats(ctx, &dy_w);
            (ux[..g].to_vec(), uy[..g].to_vec())
        } else {
            let mut dx_v = Vec::with_capacity(g);
            let mut dy_v = Vec::with_capacity(g);
            for _ in 0..g {
                let u = take_u32(&mut pos, ctx);
                dx_v.push(ctx.b.bitcast(f32_ty, u));
            }
            for _ in 0..g {
                let u = take_u32(&mut pos, ctx);
                dy_v.push(ctx.b.bitcast(f32_ty, u));
            }
            (dx_v, dy_v)
        };
        if dim.raw_dim == 4 {
            // SQ_RSRC_IMG_1D_ARRAY bound on 2D-array Binding 3 needs 2-component gradients.
            let f0 = ctx.b.const_f32(0.0);
            dx_v.push(f0);
            dy_v.push(f0);
        }
        Some((build_f32_coord(ctx, &dx_v), build_f32_coord(ctx, &dy_v)))
    } else {
        None
    };

    let nc = usize::from(dim.coord_count);
    let tail_count = nc + usize::from(sf.has_l) + usize::from(sf.has_cl);
    let tail_floats: Vec<ValueId> = if flags.a16 {
        let n_words = tail_count.div_ceil(2);
        let mut ws = Vec::with_capacity(n_words);
        for _ in 0..n_words {
            ws.push(take_u32(&mut pos, ctx));
        }
        unpack_a16_floats(ctx, &ws)
    } else {
        let mut fs = Vec::with_capacity(tail_count);
        for _ in 0..tail_count {
            let u = take_u32(&mut pos, ctx);
            fs.push(ctx.b.bitcast(f32_ty, u));
        }
        fs
    };

    let mut coords: Vec<ValueId> = tail_floats[..nc].to_vec();
    let mut tpos = nc;
    let explicit_lod = if sf.has_l {
        let v = tail_floats[tpos];
        tpos += 1;
        Some(v)
    } else if sf.has_lz {
        Some(ctx.b.const_f32(0.0))
    } else {
        None
    };
    let min_lod = if sf.has_cl {
        Some(tail_floats[tpos])
    } else {
        None
    };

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

    if dim.raw_dim == 3 {
        apply_cube_coords(ctx, &mut coords);
    }
    if flags.unorm {
        apply_unorm_scale(ctx, img, &mut coords, dim);
    }

    let is_ps = ctx.key.stage == ShaderStage::Fragment;
    let wants_implicit = explicit_lod.is_none() && grad_pair.is_none() && is_ps;

    let mut operands = ImageOperands::NONE;
    if let Some(m) = min_lod {
        operands.min_lod = Some(m);
    }

    let mut final_grad = grad_pair;
    if let Some(off_raw) = raw_off {
        // Vulkan SPIR-V forbids non-constant ImageOperands::Offset on OpImageSample*
        // (only ConstOffset is legal; dynamic Offset is restricted to OpImageGather with
        // ImageGatherExtended), so fold dynamic VGPR offsets directly into coordinates.
        let off_vec = decode_texel_offset(ctx, off_raw, dim.spatial_count);
        let folded_grad = fold_texel_offset(
            ctx,
            img,
            &mut coords,
            off_vec,
            dim,
            explicit_lod,
            bias,
            wants_implicit,
        );
        if folded_grad.is_some() {
            final_grad = folded_grad;
        }
    }

    // SQ_RSRC_IMG_1D_ARRAY bound on 2D-array Binding 3 expects `(u, 0.0, layer)`.
    if dim.raw_dim == 4 && coords.len() == 2 {
        coords.insert(1, ctx.b.const_f32(0.0));
    }
    let coord_val = build_f32_coord(ctx, &coords);

    // HARD INVARIANT: Implicit-LOD sampling executes unconditionally in logical-wave-uniform CF
    // (never inside `if (%active)`), selecting destinations via `write_vgpr`.
    let channels = if let Some(dref) = z_cmp {
        let cmp_f = if let Some(grad) = final_grad {
            operands.grad = Some(grad);
            ctx.b.emit_val(
                f32_ty,
                InstFlags::NONE,
                Op::ImageSampleDrefExplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    dref,
                    operands,
                },
            )
        } else if let Some(lod) = explicit_lod {
            operands.lod = Some(lod);
            ctx.b.emit_val(
                f32_ty,
                InstFlags::NONE,
                Op::ImageSampleDrefExplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    dref,
                    operands,
                },
            )
        } else if is_ps {
            operands.bias = bias;
            ctx.b.emit_val(
                f32_ty,
                InstFlags::NONE,
                Op::ImageSampleDrefImplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    dref,
                    operands,
                },
            )
        } else {
            operands.lod = Some(bias.unwrap_or_else(|| ctx.b.const_f32(0.0)));
            ctx.b.emit_val(
                f32_ty,
                InstFlags::NONE,
                Op::ImageSampleDrefExplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    dref,
                    operands,
                },
            )
        };
        let u32_ty = ctx.b.ty_u32();
        let cmp_u = ctx.b.bitcast(u32_ty, cmp_f);
        let c0 = ctx.b.const_u32(0);
        [cmp_u, c0, c0, c0]
    } else {
        let texel = if let Some(grad) = final_grad {
            operands.grad = Some(grad);
            ctx.b.emit_val(
                v4f32_ty,
                InstFlags::NONE,
                Op::ImageSampleExplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    operands,
                },
            )
        } else if let Some(lod) = explicit_lod {
            operands.lod = Some(lod);
            ctx.b.emit_val(
                v4f32_ty,
                InstFlags::NONE,
                Op::ImageSampleExplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    operands,
                },
            )
        } else if is_ps {
            operands.bias = bias;
            ctx.b
                .image_sample_implicit_lod(v4f32_ty, si, coord_val, operands)
        } else {
            operands.lod = Some(bias.unwrap_or_else(|| ctx.b.const_f32(0.0)));
            ctx.b.emit_val(
                v4f32_ty,
                InstFlags::NONE,
                Op::ImageSampleExplicitLod {
                    sampled_image: si,
                    coord: coord_val,
                    operands,
                },
            )
        };
        vec4_to_u32_channels(ctx, texel)
    };

    store_mimg_result(
        ctx,
        inst,
        channels,
        flags.dmask,
        flags.d16,
        flags.tfe,
        D16PackMode::Float,
    );
    Ok(())
}

/// Lowers `image_gather4*`.
pub(crate) fn lower_image_gather(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let sf = parse_sample_flags(inst.opcode.name());
    let dim = mimg_dim_info(flags.dim);
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    let raw = read_mimg_addr_vgprs(ctx, inst);
    let mut pos = 0usize;
    let take_u32 = |pos: &mut usize, ctx: &mut LowerCtx<'_>| -> ValueId {
        let v = raw.get(*pos).copied().unwrap_or_else(|| ctx.b.const_u32(0));
        *pos += 1;
        v
    };

    let raw_off = sf.has_o.then(|| take_u32(&mut pos, ctx));
    let _bias = sf.has_b.then(|| take_u32(&mut pos, ctx));
    let z_cmp = sf.has_c.then(|| {
        let u = take_u32(&mut pos, ctx);
        ctx.b.bitcast(f32_ty, u)
    });

    let nc = usize::from(dim.coord_count);
    let tail_count = nc + usize::from(sf.has_l) + usize::from(sf.has_cl);
    let tail_floats: Vec<ValueId> = if flags.a16 {
        let n_words = tail_count.div_ceil(2);
        let mut ws = Vec::with_capacity(n_words);
        for _ in 0..n_words {
            ws.push(take_u32(&mut pos, ctx));
        }
        unpack_a16_floats(ctx, &ws)
    } else {
        let mut fs = Vec::with_capacity(tail_count);
        for _ in 0..tail_count {
            let u = take_u32(&mut pos, ctx);
            fs.push(ctx.b.bitcast(f32_ty, u));
        }
        fs
    };

    let mut coords: Vec<ValueId> = tail_floats[..nc].to_vec();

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

    if dim.raw_dim == 3 {
        apply_cube_coords(ctx, &mut coords);
    }
    if flags.unorm {
        apply_unorm_scale(ctx, img, &mut coords, dim);
    }

    let is_explicit_shadow_gather = z_cmp.is_some() && sf.has_l;
    let mut operands = ImageOperands::NONE;
    if !is_explicit_shadow_gather
        && let Some(off_raw) = raw_off
    {
        let off_vec = decode_texel_offset(ctx, off_raw, dim.spatial_count);
        if ctx.key.texel_offset_fallback {
            let _ = fold_texel_offset(ctx, img, &mut coords, off_vec, dim, None, None, false);
        } else {
            let padded_off = if dim.raw_dim == 4 {
                let i32_ty = ctx.b.ty_i32();
                let v2i = ctx.b.ty_vec(i32_ty, 2);
                let c0_i = ctx.b.const_i32(0);
                ctx.b.composite_construct(v2i, &[off_vec, c0_i])
            } else {
                off_vec
            };
            operands.offset = Some(padded_off);
        }
    }

    if dim.raw_dim == 4 && coords.len() == 2 {
        coords.insert(1, ctx.b.const_f32(0.0));
    }
    let coord_val = build_f32_coord(ctx, &coords);
    let comp_idx = if flags.dmask == 0 {
        0u32
    } else {
        flags.dmask.trailing_zeros().min(3)
    };

    let channels = if let Some(dref) = z_cmp {
        if sf.has_l {
            // Explicit-LOD shadow gather (`image_gather4_c_l[_o]`): Vulkan `OpImageDrefGather` has
            // no `Lod` operand, so emulate the 2x2 gather footprint via clamped `OpImageFetch` at
            // the rounded/clamped explicit mip and apply S# `DEPTH_COMPARE_FUNC[14:12]` per tap.
            let lod_f = tail_floats
                .get(nc)
                .copied()
                .unwrap_or_else(|| ctx.b.const_f32(0.0));
            let i32_ty = ctx.b.ty_i32();
            let u32_ty = ctx.b.ty_u32();
            let c0_i = ctx.b.const_i32(0);
            let c1_i = ctx.b.const_i32(1);
            let levels = ctx
                .b
                .emit_val(i32_ty, InstFlags::NONE, Op::ImageQueryLevels { image: img });
            let levels_m1 = ctx.b.isub(levels, c1_i);
            let max_mip = ctx
                .b
                .glsl(i32_ty, GlslOp::SMax, &[levels_m1, c0_i], InstFlags::NONE);
            // Clamp float LOD into a finite range before `ConvertFToS` (NClamp maps NaN -> -1.0,
            // preventing SPIR-V `ConvertFToS` UB on huge/inf/NaN LODs) while preserving exact
            // RDNA2 8-bit fractional rounding `(RoundEven(lod * 256.0) + 128) >> 8`.
            let c_lod_lo = ctx.b.const_f32(-1.0);
            let c_lod_hi = ctx.b.const_f32(32.0);
            let lod_safe = ctx.b.glsl(
                f32_ty,
                GlslOp::NClamp,
                &[lod_f, c_lod_lo, c_lod_hi],
                InstFlags::NONE,
            );
            let c256 = ctx.b.const_f32(256.0);
            let sc = ctx.b.fmul_no_contraction(lod_safe, c256);
            let q = ctx.b.glsl(f32_ty, GlslOp::RoundEven, &[sc], InstFlags::NONE);
            let qi = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(q));
            let c128 = ctx.b.const_i32(128);
            let biased = ctx.b.iadd(qi, c128);
            let c8 = ctx.b.const_u32(8);
            let mi = ctx
                .b
                .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(biased, c8));
            let lod_clamped = ctx
                .b
                .glsl(i32_ty, GlslOp::SClamp, &[mi, c0_i, max_mip], InstFlags::NONE);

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
                    lod: lod_clamped,
                },
            );
            let ssamp_w0 = ctx.read_op_u32_offset(inst.dst2, 0, false);
            let mut fops = ImageOperands::NONE;
            fops.lod = Some(lod_clamped);

            if dim.sampled_spatial_count >= 2 && coords.len() >= 2 {
                let szx = ctx.b.composite_extract(i32_ty, sz, &[0]);
                let szy = ctx.b.composite_extract(i32_ty, sz, &[1]);
                let szx_m1 = ctx.b.isub(szx, c1_i);
                let szy_m1 = ctx.b.isub(szy, c1_i);
                let max_x = ctx
                    .b
                    .glsl(i32_ty, GlslOp::SMax, &[szx_m1, c0_i], InstFlags::NONE);
                let max_y = ctx
                    .b
                    .glsl(i32_ty, GlslOp::SMax, &[szy_m1, c0_i], InstFlags::NONE);
                let layer = if dim.sampled_coord_count >= 3 && coords.len() >= 3 {
                    let szl = ctx.b.composite_extract(i32_ty, sz, &[2]);
                    let szl_m1 = ctx.b.isub(szl, c1_i);
                    let max_l = ctx
                        .b
                        .glsl(i32_ty, GlslOp::SMax, &[szl_m1, c0_i], InstFlags::NONE);
                    let rl = ctx
                        .b
                        .glsl(f32_ty, GlslOp::RoundEven, &[coords[2]], InstFlags::NONE);
                    let il = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(rl));
                    Some(
                        ctx.b
                            .glsl(i32_ty, GlslOp::SClamp, &[il, c0_i, max_l], InstFlags::NONE),
                    )
                } else {
                    None
                };
                let szxf = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(szx));
                let szyf = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(szy));
                let half = ctx.b.const_f32(0.5);
                let st_x = ctx.b.fmul_no_contraction(coords[0], szxf);
                let st_y = ctx.b.fmul_no_contraction(coords[1], szyf);
                let sub_x = ctx
                    .b
                    .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(st_x, half));
                let sub_y = ctx
                    .b
                    .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(st_y, half));
                let fl_x = ctx.b.glsl(f32_ty, GlslOp::Floor, &[sub_x], InstFlags::NONE);
                let fl_y = ctx.b.glsl(f32_ty, GlslOp::Floor, &[sub_y], InstFlags::NONE);
                let mut i0_x = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(fl_x));
                let mut i0_y = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(fl_y));
                if let Some(off_raw) = raw_off {
                    let c0_u = ctx.b.const_u32(0);
                    let c6_u = ctx.b.const_u32(6);
                    let c8_u = ctx.b.const_u32(8);
                    let off_i = ctx.b.bitcast(i32_ty, off_raw);
                    let gx = ctx.b.emit_val(
                        i32_ty,
                        InstFlags::NONE,
                        Op::BitFieldSExtract {
                            base: off_i,
                            offset: c0_u,
                            count: c6_u,
                        },
                    );
                    let gy = ctx.b.emit_val(
                        i32_ty,
                        InstFlags::NONE,
                        Op::BitFieldSExtract {
                            base: off_i,
                            offset: c8_u,
                            count: c6_u,
                        },
                    );
                    i0_x = ctx.b.iadd(i0_x, gx);
                    i0_y = ctx.b.iadd(i0_y, gy);
                }
                let i1_x = ctx.b.iadd(i0_x, c1_i);
                let i1_y = ctx.b.iadd(i0_y, c1_i);
                let x0 = ctx
                    .b
                    .glsl(i32_ty, GlslOp::SClamp, &[i0_x, c0_i, max_x], InstFlags::NONE);
                let x1 = ctx
                    .b
                    .glsl(i32_ty, GlslOp::SClamp, &[i1_x, c0_i, max_x], InstFlags::NONE);
                let y0 = ctx
                    .b
                    .glsl(i32_ty, GlslOp::SClamp, &[i0_y, c0_i, max_y], InstFlags::NONE);
                let y1 = ctx
                    .b
                    .glsl(i32_ty, GlslOp::SClamp, &[i1_y, c0_i, max_y], InstFlags::NONE);

                // Vulkan/RDNA2 gather tap order: (x0, y1), (x1, y1), (x1, y0), (x0, y0).
                let tap_pairs = [(x0, y1), (x1, y1), (x1, y0), (x0, y0)];
                let coord_ty = if layer.is_some() {
                    ctx.b.ty_vec(i32_ty, 3)
                } else {
                    ctx.b.ty_vec(i32_ty, 2)
                };
                let mut taps = [ctx.b.const_u32(0); 4];
                for (ti, (tx, ty)) in tap_pairs.into_iter().enumerate() {
                    let iv = if let Some(l) = layer {
                        ctx.b.composite_construct(coord_ty, &[tx, ty, l])
                    } else {
                        ctx.b.composite_construct(coord_ty, &[tx, ty])
                    };
                    let fetched = ctx.b.emit_val(
                        v4f32_ty,
                        InstFlags::NONE,
                        Op::ImageFetch {
                            image: img,
                            coord: iv,
                            operands: fops,
                        },
                    );
                    let d = ctx.b.composite_extract(f32_ty, fetched, &[0]);
                    let r = apply_depth_compare(ctx, ssamp_w0, dref, d);
                    taps[ti] = ctx.b.bitcast(u32_ty, r);
                }
                taps
            } else {
                let mut icoords = SmallVec::<[ValueId; 3]>::new();
                for (axis, &cf) in coords.iter().enumerate() {
                    let ext_i = if dim.sampled_coord_count == 1 {
                        sz
                    } else {
                        ctx.b.composite_extract(i32_ty, sz, &[axis as u32])
                    };
                    let ext_m1 = ctx.b.isub(ext_i, c1_i);
                    let max_i = ctx
                        .b
                        .glsl(i32_ty, GlslOp::SMax, &[ext_m1, c0_i], InstFlags::NONE);
                    let is_spatial = axis < usize::from(dim.sampled_spatial_count);
                    let raw_ci = if is_spatial {
                        let ext_f = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(ext_i));
                        let scaled = ctx.b.fmul_no_contraction(cf, ext_f);
                        let floored = ctx.b.glsl(f32_ty, GlslOp::Floor, &[scaled], InstFlags::NONE);
                        ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(floored))
                    } else {
                        let r = ctx.b.glsl(f32_ty, GlslOp::RoundEven, &[cf], InstFlags::NONE);
                        ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(r))
                    };
                    let ci = ctx
                        .b
                        .glsl(i32_ty, GlslOp::SClamp, &[raw_ci, c0_i, max_i], InstFlags::NONE);
                    icoords.push(ci);
                }
                let iv = if icoords.len() == 1 {
                    icoords[0]
                } else {
                    let vty = ctx.b.ty_vec(i32_ty, icoords.len() as u8);
                    ctx.b.composite_construct(vty, &icoords)
                };
                let fetched = ctx.b.emit_val(
                    v4f32_ty,
                    InstFlags::NONE,
                    Op::ImageFetch {
                        image: img,
                        coord: iv,
                        operands: fops,
                    },
                );
                let d = ctx.b.composite_extract(f32_ty, fetched, &[0]);
                let r = apply_depth_compare(ctx, ssamp_w0, dref, d);
                let ru = ctx.b.bitcast(u32_ty, r);
                [ru, ru, ru, ru]
            }
        } else {
            let gathered = ctx.b.emit_val(
                v4f32_ty,
                InstFlags::NONE,
                Op::ImageDrefGather {
                    sampled_image: si,
                    coord: coord_val,
                    dref,
                    operands,
                },
            );
            vec4_to_u32_channels(ctx, gathered)
        }
    } else {
        let comp_const = ctx.b.const_u32(comp_idx);
        let gathered = ctx.b.emit_val(
            v4f32_ty,
            InstFlags::NONE,
            Op::ImageGather {
                sampled_image: si,
                coord: coord_val,
                component: comp_const,
                operands,
            },
        );
        vec4_to_u32_channels(ctx, gathered)
    };

    store_mimg_result(
        ctx,
        inst,
        channels,
        0xF,
        flags.d16,
        flags.tfe,
        D16PackMode::Float,
    );
    Ok(())
}

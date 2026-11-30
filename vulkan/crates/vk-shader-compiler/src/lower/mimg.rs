//! `MIMG` texture instruction lowering:
//! - Dispatches `image_sample*` / `image_gather4*` to `super::mimg_sample`,
//!   `image_atomic_*` to `super::mimg_atomic`, and `image_bvh*_intersect_ray` to `super::bvh`.
//! - Lowers `image_load*` / `image_load_mip*` / `image_msaa_load`, `image_store*` /
//!   `image_store_mip*` (including partial `dmask` RMW), `image_get_resinfo`, and `image_get_lod`.

use smallvec::SmallVec;
use vk_rdna_decode::{MachineInst, Opcode, OperandKind};
use vk_spv_ir::{GlslOp, ImageOperands, InstFlags, Op, SelectionControl, ValueId};

use super::LowerCtx;
use super::bvh::lower_bvh_intersect;
use super::mimg_atomic::lower_image_atomic;
use super::mimg_coords::{lower_image_get_lod, lower_image_resinfo};
use super::mimg_desc::{
    desc_sampled_index, desc_storage_index, lookup_tsharp, mimg_dim_info, tsharp_int_flags,
};
use super::mimg_sample::{lower_image_gather, lower_image_sample};
use crate::error::CompileError;

/// Top-level `Encoding::Mimg` instruction dispatcher.
pub fn lower_mimg(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    inst_idx: usize,
) -> Result<(), CompileError> {
    if inst.opcode.is_bvh_intersect() {
        return lower_bvh_intersect(ctx, inst);
    }
    let name = inst.opcode.name();
    if name.starts_with("image_atomic_") {
        return lower_image_atomic(ctx, inst);
    }
    if inst.opcode == Opcode::ImageGetResinfo {
        return lower_image_resinfo(ctx, inst);
    }
    if inst.opcode == Opcode::ImageGetLod {
        return lower_image_get_lod(ctx, inst);
    }
    if name.starts_with("image_store") {
        return lower_image_store(ctx, inst);
    }
    if name.starts_with("image_load") || inst.opcode == Opcode::ImageMsaaLoad {
        return lower_image_load(ctx, inst, inst_idx);
    }
    if name.starts_with("image_gather4") {
        return lower_image_gather(ctx, inst);
    }
    if name.starts_with("image_sample") {
        return lower_image_sample(ctx, inst);
    }
    Err(CompileError::UnsupportedOpcode {
        pc: inst.pc,
        encoding: inst.encoding,
        opcode: inst.opcode,
    })
}

/// Reads all address VGPRs of an `MIMG` instruction (both contiguous `Vgpr` and NSA `NsaSlice`).
pub(crate) fn read_mimg_addr_vgprs(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Vec<ValueId> {
    match inst.src[0].kind() {
        OperandKind::NsaSlice { .. } => {
            let regs: Vec<u8> = ctx.program.nsa_slice(inst.src[0]).unwrap_or(&[]).to_vec();
            regs.into_iter().map(|r| ctx.read_vgpr(r)).collect()
        }
        OperandKind::Vgpr { reg, dwords } => (0..dwords.max(1))
            .map(|i| ctx.read_vgpr(reg.wrapping_add(i)))
            .collect(),
        _ => Vec::new(),
    }
}

/// Unpacks packed 16-bit unsigned integer coordinates (two per VGPR, low half first).
pub(crate) fn unpack_a16_uints(ctx: &mut LowerCtx<'_>, words: &[ValueId]) -> Vec<ValueId> {
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c16 = ctx.b.const_u32(16);
    let mut out = Vec::with_capacity(words.len() * 2);
    for &w in words {
        let lo = ctx.b.bitwise_and(w, c_ffff);
        let hi = ctx.b.shift_right_logical(w, c16);
        out.push(lo);
        out.push(hi);
    }
    out
}

/// Unpacks packed f16 coordinates (two per VGPR, low half first) into `f32` values.
pub(crate) fn unpack_a16_floats(ctx: &mut LowerCtx<'_>, words: &[ValueId]) -> Vec<ValueId> {
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let mut out = Vec::with_capacity(words.len() * 2);
    for &w in words {
        let pair = ctx
            .b
            .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[w], InstFlags::NONE);
        out.push(ctx.b.composite_extract(f32_ty, pair, &[0]));
        out.push(ctx.b.composite_extract(f32_ty, pair, &[1]));
    }
    out
}

/// Builds a coordinate scalar/vector (`f32` / `v2f32` / `v3f32`) from float components.
pub(crate) fn build_f32_coord(ctx: &mut LowerCtx<'_>, comps: &[ValueId]) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    if comps.len() == 1 {
        comps[0]
    } else {
        let vty = ctx.b.ty_vec(f32_ty, comps.len() as u8);
        ctx.b.composite_construct(vty, comps)
    }
}

/// Extracts 4 `u32` channel bit patterns from a `vec4<f32|u32|i32>` result.
pub(crate) fn vec4_to_u32_channels(ctx: &mut LowerCtx<'_>, vec4: ValueId) -> [ValueId; 4] {
    let u32_ty = ctx.b.ty_u32();
    let elem_ty = match ctx.b.module().ty(ctx.b.module().value_ty(vec4)) {
        vk_spv_ir::IrType::Vec { elem, .. } => *elem,
        _ => u32_ty,
    };
    let mut out = [ctx.b.const_u32(0); 4];
    for c in 0..4u32 {
        let comp = ctx.b.composite_extract(elem_ty, vec4, &[c]);
        out[c as usize] = if elem_ty == u32_ty {
            comp
        } else {
            ctx.b.bitcast(u32_ty, comp)
        };
    }
    out
}

/// Writes 4-channel `v4` result (float/uint/sint bits) into `dst` according to `dmask`, `d16`, and `tfe`.
/// Packing mode for `d16` image loads/samples.
#[derive(Clone, Copy)]
pub(crate) enum D16PackMode {
    Float,
    Int,
    Dynamic(ValueId),
}

pub(crate) fn store_mimg_result(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    channels_u32: [ValueId; 4],
    dmask: u8,
    d16: bool,
    tfe: bool,
    pack_mode: D16PackMode,
) {
    if inst.dst.is_none() {
        return;
    }
    let effective_mask = if dmask == 0 { 0x1 } else { dmask & 0xF };
    let mut enabled: SmallVec<[ValueId; 4]> = SmallVec::new();
    for c in 0..4u8 {
        if ((effective_mask >> c) & 1) != 0 {
            enabled.push(channels_u32[usize::from(c)]);
        }
    }

    let c0 = ctx.b.const_u32(0);
    if d16 {
        let f32_ty = ctx.b.ty_f32();
        let u32_ty = ctx.b.ty_u32();
        let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
        let c16 = ctx.b.const_u32(16);
        let c_ffff = ctx.b.const_u32(0xFFFF);
        let mut reg_off = 0u8;
        let mut i = 0usize;
        while i < enabled.len() {
            let lo_u = enabled[i];
            let hi_u = if i + 1 < enabled.len() {
                enabled[i + 1]
            } else {
                c0
            };
            let pack_int = |ctx: &mut LowerCtx<'_>| {
                let lo16 = ctx.b.bitwise_and(lo_u, c_ffff);
                let hi16 = ctx.b.bitwise_and(hi_u, c_ffff);
                let hi_sh = ctx.b.shift_left(hi16, c16);
                ctx.b.bitwise_or(lo16, hi_sh)
            };
            let pack_f16 = |ctx: &mut LowerCtx<'_>| {
                let lo_f = ctx.b.bitcast(f32_ty, lo_u);
                let hi_f = ctx.b.bitcast(f32_ty, hi_u);
                let pair = ctx.b.composite_construct(v2f32_ty, &[lo_f, hi_f]);
                ctx.b
                    .glsl(u32_ty, GlslOp::PackHalf2x16, &[pair], InstFlags::NONE)
            };
            let packed = match pack_mode {
                D16PackMode::Int => pack_int(ctx),
                D16PackMode::Float => pack_f16(ctx),
                D16PackMode::Dynamic(is_int) => {
                    let pi = pack_int(ctx);
                    let pf = pack_f16(ctx);
                    ctx.b.select(is_int, pi, pf)
                }
            };
            ctx.write_op_u32_offset(inst.dst, reg_off, packed);
            reg_off += 1;
            i += 2;
        }
        if tfe {
            ctx.write_op_u32_offset(inst.dst, reg_off, c0);
        }
    } else {
        for (i, &val) in enabled.iter().enumerate() {
            ctx.write_op_u32_offset(inst.dst, i as u8, val);
        }
        if tfe {
            ctx.write_op_u32_offset(inst.dst, enabled.len() as u8, c0);
        }
    }
}

// ---------------------------------------------------------------------------
// image_load* / image_load_mip* / image_msaa_load
// ---------------------------------------------------------------------------

fn lower_image_load(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    inst_idx: usize,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let dim = mimg_dim_info(flags.dim);
    let is_mip = inst.opcode.name().contains("_mip");
    let is_msaa = dim.is_msaa || inst.opcode == Opcode::ImageMsaaLoad;
    let float_only = ctx.float_only_image_loads.contains(&inst_idx)
        || matches!(
            inst.opcode,
            Opcode::ImageLoadPck
                | Opcode::ImageLoadPckSgn
                | Opcode::ImageLoadMipPck
                | Opcode::ImageLoadMipPckSgn
        );

    let mut raw = read_mimg_addr_vgprs(ctx, inst);
    if flags.a16 {
        raw = unpack_a16_uints(ctx, &raw);
    }

    let nc = usize::from(dim.coord_count);
    let i32_ty = ctx.b.ty_i32();
    let c0_i = ctx.b.const_i32(0);
    let mut coord_elems: SmallVec<[ValueId; 3]> = SmallVec::new();
    for i in 0..nc {
        let u = raw.get(i).copied().unwrap_or_else(|| ctx.b.const_u32(0));
        coord_elems.push(ctx.b.bitcast(i32_ty, u));
    }
    let iv = if nc == 1 {
        coord_elems[0]
    } else {
        let vty = ctx.b.ty_vec(i32_ty, nc as u8);
        ctx.b.composite_construct(vty, &coord_elems)
    };

    let sample_or_lod = raw.get(nc).copied().map(|u| ctx.b.bitcast(i32_ty, u));

    let t_desc = lookup_tsharp(ctx, inst.src[1], flags.r128);
    let t1 = ctx.read_op_u32_offset(inst.src[1], 1, false);
    let active = ctx.read_active();

    if flags.glc && !is_mip && !is_msaa
        && let Some(base_binding) = dim.storage_base_binding
    {
        ctx.has_coherent_mem_op = true;
        let idx = desc_storage_index(ctx, t_desc, dim);
        let (channels, is_int) = emit_typed_image_read(
            ctx,
            t1,
            base_binding,
            idx,
            t_desc.non_uniform,
            iv,
            None,
            true,
            float_only,
            active,
        );
        let pm = is_int.map_or(D16PackMode::Float, D16PackMode::Dynamic);
        store_mimg_result(ctx, inst, channels, flags.dmask, flags.d16, flags.tfe, pm);
        return Ok(());
    }

    // SQ_RSRC_IMG_1D_ARRAY sampled binding (Binding 3) is Dim2D arrayed: pad `(x, 0, layer)`.
    let sampled_iv = if dim.raw_dim == 4 {
        let v3i = ctx.b.ty_vec(i32_ty, 3);
        ctx.b
            .composite_construct(v3i, &[coord_elems[0], c0_i, coord_elems[1]])
    } else {
        iv
    };

    let idx = desc_sampled_index(ctx, t_desc, dim);
    let mut operands = ImageOperands::NONE;
    if is_msaa {
        operands.sample = Some(sample_or_lod.unwrap_or(c0_i));
    } else {
        operands.lod = Some(if is_mip {
            sample_or_lod.unwrap_or(c0_i)
        } else {
            c0_i
        });
    }

    let (channels, is_int) = emit_typed_image_read(
        ctx,
        t1,
        dim.sampled_binding,
        idx,
        t_desc.non_uniform,
        sampled_iv,
        Some(operands),
        false,
        float_only,
        active,
    );
    let pm = is_int.map_or(D16PackMode::Float, D16PackMode::Dynamic);
    store_mimg_result(ctx, inst, channels, flags.dmask, flags.d16, flags.tfe, pm);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_typed_image_read(
    ctx: &mut LowerCtx<'_>,
    t1: ValueId,
    base_binding: u32,
    idx: ValueId,
    non_uniform: bool,
    iv: ValueId,
    fetch_ops: Option<ImageOperands>,
    is_storage: bool,
    float_only: bool,
    active: ValueId,
) -> ([ValueId; 4], Option<ValueId>) {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let v4i32_ty = ctx.b.ty_vec(i32_ty, 4);
    let c0 = ctx.b.const_u32(0);
    // Clamp inactive descriptor index to 0 and skip OpImageRead/OpImageFetch when `!active`
    // so inactive lanes (especially in EmulatedXbuf) cannot OOB-index the bindless array.
    let safe_idx = ctx.b.select(active, idx, c0);
    let zero_v4u = ctx.b.const_composite(v4u32_ty, &[c0, c0, c0, c0]);

    let read_class = |ctx: &mut LowerCtx<'_>, cls: u8| -> ValueId {
        let (binding, alias_cls, vec_ty) = if is_storage {
            (
                base_binding + u32::from(cls),
                0,
                match cls {
                    1 => v4u32_ty,
                    2 => v4i32_ty,
                    _ => v4f32_ty,
                },
            )
        } else {
            let (b, ac) = if matches!(base_binding, 20 | 23) {
                (base_binding + u32::from(cls), 0)
            } else {
                (base_binding, cls)
            };
            let vt = match cls {
                1 => v4u32_ty,
                2 => v4i32_ty,
                _ => v4f32_ty,
            };
            (b, ac, vt)
        };
        let (img, _) =
            ctx.abi
                .load_bindless_image(&mut ctx.b, binding, alias_cls, safe_idx, non_uniform);
        let raw = if is_storage {
            ctx.b.emit_val(
                vec_ty,
                InstFlags::NONE,
                Op::ImageRead {
                    image: img,
                    coord: iv,
                    operands: ImageOperands::NONE,
                },
            )
        } else {
            ctx.b.emit_val(
                vec_ty,
                InstFlags::NONE,
                Op::ImageFetch {
                    image: img,
                    coord: iv,
                    operands: fetch_ops.unwrap_or(ImageOperands::NONE),
                },
            )
        };
        if vec_ty == v4u32_ty {
            raw
        } else {
            ctx.b.bitcast(v4u32_ty, raw)
        }
    };

    if float_only {
        let hdr_blk = ctx.b.current_block();
        let act_blk = ctx.b.create_block(Some("imgrd_act"));
        let done_blk = ctx.b.create_block(Some("imgrd_done"));
        ctx.b.set_lane_divergent_guard(act_blk, true);
        ctx.b.selection_merge(done_blk, SelectionControl::None);
        ctx.b.branch_cond(active, act_blk, done_blk);
        ctx.b.switch_to_block(act_blk);
        let v = read_class(ctx, 0);
        let act_exit = ctx.b.current_block();
        ctx.b.branch(done_blk);
        ctx.b.switch_to_block(done_blk);
        let merged = ctx.b.phi(v4u32_ty, &[(v, act_exit), (zero_v4u, hdr_blk)]);
        return (vec4_to_u32_channels(ctx, merged), None);
    }

    let (is_u, is_s) = tsharp_int_flags(ctx, t1);
    let bool_ty = ctx.b.ty_bool();
    let is_int = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_u, is_s));

    let hdr_blk = ctx.b.current_block();
    let act_blk = ctx.b.create_block(Some("imgrd_act"));
    let done_blk = ctx.b.create_block(Some("imgrd_done"));
    ctx.b.set_lane_divergent_guard(act_blk, true);
    ctx.b.selection_merge(done_blk, SelectionControl::None);
    ctx.b.branch_cond(active, act_blk, done_blk);

    ctx.b.switch_to_block(act_blk);
    let s_blk = ctx.b.create_block(Some("imgrd_s"));
    let rest_blk = ctx.b.create_block(Some("imgrd_rest"));
    let u_blk = ctx.b.create_block(Some("imgrd_u"));
    let f_blk = ctx.b.create_block(Some("imgrd_f"));
    let e2_blk = ctx.b.create_block(Some("imgrd_e2"));
    let end_blk = ctx.b.create_block(Some("imgrd_end"));
    for b in [s_blk, rest_blk, u_blk, f_blk, e2_blk, end_blk] {
        ctx.b.set_lane_divergent_guard(b, true);
    }

    ctx.b.selection_merge(end_blk, SelectionControl::None);
    ctx.b.branch_cond(is_s, s_blk, rest_blk);

    ctx.b.switch_to_block(s_blk);
    let vs = read_class(ctx, 2);
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(rest_blk);
    ctx.b.selection_merge(e2_blk, SelectionControl::None);
    ctx.b.branch_cond(is_u, u_blk, f_blk);

    ctx.b.switch_to_block(u_blk);
    let vu = read_class(ctx, 1);
    ctx.b.branch(e2_blk);

    ctx.b.switch_to_block(f_blk);
    let vf = read_class(ctx, 0);
    ctx.b.branch(e2_blk);

    ctx.b.switch_to_block(e2_blk);
    let vuf = ctx.b.phi(v4u32_ty, &[(vu, u_blk), (vf, f_blk)]);
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
    let act_res = ctx.b.phi(v4u32_ty, &[(vs, s_blk), (vuf, e2_blk)]);
    ctx.b.branch(done_blk);

    ctx.b.switch_to_block(done_blk);
    let merged = ctx
        .b
        .phi(v4u32_ty, &[(act_res, end_blk), (zero_v4u, hdr_blk)]);
    (vec4_to_u32_channels(ctx, merged), Some(is_int))
}

// ---------------------------------------------------------------------------
// image_store* / image_store_mip* (with partial `dmask` RMW)
// ---------------------------------------------------------------------------

fn lower_image_store(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let dim = mimg_dim_info(flags.dim);
    let Some(base_binding) = dim.storage_base_binding else {
        return Err(CompileError::UnsupportedFeature {
            pc: inst.pc,
            detail: format!("image_store unsupported on dim {}", dim.raw_dim),
        });
    };

    if flags.glc || flags.dlc {
        ctx.has_coherent_mem_op = true;
    }
    ctx.has_mem_write = true;

    let dmask = if flags.dmask == 0 { 0xF } else { flags.dmask & 0xF };
    let partial_rmw = !matches!(dmask, 0x0 | 0x1 | 0x3 | 0x7 | 0xF);

    let mut raw_coords = read_mimg_addr_vgprs(ctx, inst);
    if flags.a16 {
        raw_coords = unpack_a16_uints(ctx, &raw_coords);
    }
    let nc = usize::from(dim.coord_count);
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let v4i32_ty = ctx.b.ty_vec(i32_ty, 4);

    let mut coord_elems: SmallVec<[ValueId; 3]> = SmallVec::new();
    for i in 0..nc {
        let u = raw_coords
            .get(i)
            .copied()
            .unwrap_or_else(|| ctx.b.const_u32(0));
        coord_elems.push(ctx.b.bitcast(i32_ty, u));
    }
    let iv = if nc == 1 {
        coord_elems[0]
    } else {
        let vty = ctx.b.ty_vec(i32_ty, nc as u8);
        ctx.b.composite_construct(vty, &coord_elems)
    };

    let c0_u = ctx.b.const_u32(0);
    let c0_i = ctx.b.const_i32(0);
    let c0_f = ctx.b.const_f32(0.0);
    let mut fv = [c0_f; 4];
    let mut uv = [c0_u; 4];
    let mut sv = [c0_i; 4];
    let data_op = inst.src[2];

    if flags.d16 {
        let n_en = dmask.count_ones() as usize;
        let n_regs = n_en.div_ceil(2);
        let mut regs = Vec::with_capacity(n_regs);
        for i in 0..n_regs {
            regs.push(ctx.read_op_u32_offset(data_op, i as u8, false));
        }
        let unpacked_f = unpack_a16_floats(ctx, &regs);
        let unpacked_u = unpack_a16_uints(ctx, &regs);
        let c16 = ctx.b.const_u32(16);
        let mut pos = 0usize;
        for c in 0..4usize {
            if ((dmask >> c) & 1) != 0 {
                fv[c] = unpacked_f[pos];
                uv[c] = unpacked_u[pos];
                let raw_i = ctx.b.bitcast(i32_ty, unpacked_u[pos]);
                sv[c] = ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: raw_i,
                        offset: c0_u,
                        count: c16,
                    },
                );
                pos += 1;
            }
        }
    } else {
        let mut reg_off = 0u8;
        for c in 0..4usize {
            if ((dmask >> c) & 1) != 0 {
                let u = ctx.read_op_u32_offset(data_op, reg_off, false);
                reg_off += 1;
                uv[c] = u;
                fv[c] = ctx.b.bitcast(f32_ty, u);
                sv[c] = ctx.b.bitcast(i32_ty, u);
            }
        }
    }

    let v4f = ctx.b.composite_construct(v4f32_ty, &fv);
    let v4u = ctx.b.composite_construct(v4u32_ty, &uv);
    let v4s = ctx.b.composite_construct(v4i32_ty, &sv);

    let t_desc = lookup_tsharp(ctx, inst.src[1], flags.r128);
    let idx = desc_storage_index(ctx, t_desc, dim);
    let t1 = ctx.read_op_u32_offset(inst.src[1], 1, false);
    let (is_u, is_s) = tsharp_int_flags(ctx, t1);
    let active = ctx.read_active();

    let rmw_comps: SmallVec<[u32; 4]> = (0..4u32)
        .map(|c| if ((dmask >> c) & 1) != 0 { c } else { 4 + c })
        .collect();

    let do_blk = ctx.b.create_block(Some("imgst_do"));
    let s_blk = ctx.b.create_block(Some("imgst_s"));
    let rest_blk = ctx.b.create_block(Some("imgst_rest"));
    let u_blk = ctx.b.create_block(Some("imgst_u"));
    let f_blk = ctx.b.create_block(Some("imgst_f"));
    let e3_blk = ctx.b.create_block(Some("imgst_e3"));
    let e2_blk = ctx.b.create_block(Some("imgst_e2"));
    let end_blk = ctx.b.create_block(Some("imgst_end"));
    for b in [do_blk, s_blk, rest_blk, u_blk, f_blk, e3_blk, e2_blk] {
        ctx.b.set_lane_divergent_guard(b, true);
    }

    let emit_write = |ctx: &mut LowerCtx<'_>, cls: u8, texel: ValueId, vec_ty: vk_spv_ir::TypeId| {
        let (img, _) = ctx.abi.load_bindless_image(
            &mut ctx.b,
            base_binding + u32::from(cls),
            0,
            idx,
            t_desc.non_uniform,
        );
        let final_texel = if partial_rmw {
            let old = ctx.b.emit_val(
                vec_ty,
                InstFlags::NONE,
                Op::ImageRead {
                    image: img,
                    coord: iv,
                    operands: ImageOperands::NONE,
                },
            );
            ctx.b.emit_val(
                vec_ty,
                InstFlags::NONE,
                Op::VectorShuffle {
                    v1: texel,
                    v2: old,
                    components: rmw_comps.clone(),
                },
            )
        } else {
            texel
        };
        ctx.b.emit_void(
            InstFlags::NONE,
            Op::ImageWrite {
                image: img,
                coord: iv,
                texel: final_texel,
                operands: ImageOperands::NONE,
            },
        );
    };

    ctx.b.selection_merge(end_blk, SelectionControl::None);
    ctx.b.branch_cond(active, do_blk, end_blk);

    ctx.b.switch_to_block(do_blk);
    ctx.b.selection_merge(e2_blk, SelectionControl::None);
    ctx.b.branch_cond(is_s, s_blk, rest_blk);

    ctx.b.switch_to_block(s_blk);
    emit_write(ctx, 2, v4s, v4i32_ty);
    ctx.b.branch(e2_blk);

    ctx.b.switch_to_block(rest_blk);
    ctx.b.selection_merge(e3_blk, SelectionControl::None);
    ctx.b.branch_cond(is_u, u_blk, f_blk);

    ctx.b.switch_to_block(u_blk);
    emit_write(ctx, 1, v4u, v4u32_ty);
    ctx.b.branch(e3_blk);

    ctx.b.switch_to_block(f_blk);
    emit_write(ctx, 0, v4f, v4f32_ty);
    ctx.b.branch(e3_blk);

    ctx.b.switch_to_block(e3_blk);
    ctx.b.branch(e2_blk);

    ctx.b.switch_to_block(e2_blk);
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
    Ok(())
}

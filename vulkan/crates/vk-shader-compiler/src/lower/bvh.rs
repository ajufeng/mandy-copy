//! Ray-tracing BVH4 traversal lowering (`image_bvh_intersect_ray` and `image_bvh64_intersect_ray`).
//!
//! Hardware-exact RDNA2 BVH4 node intersection over `PhysicalStorageBuffer`:
//! - 4-SGPR descriptor (`base40 << 8`, `box_sort_enable = desc[1] >> 31`)
//! - Node types `0..=3`: watertight TRI0..TRI3 (`(0,1,2)`, `(1,3,2)`, `(2,3,4)`, `(2,4,0)`) with
//!   RDNA2 edge tie-break, `+60` triangle-ID byte barycentric selector, canonical `+0`/`0xFFC00000`,
//!   miss `copysign(inf, k*det)`, and bad-ray `(inf, 1, 0, 0)`
//! - Node types `4` (BOX16) and `5` (BOX32): exact RTZ slab intersection (TwoSum `f32_sub_rtz` +
//!   Dekker-split `f32_mul_rtz`), NaN-safe near/far, and 4-way sorting network when `box_sort_enable`
//! - Other node types: return `(0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF)`.

use vk_rdna_decode::{MachineInst, Opcode};
use vk_spv_ir::{GlslOp, InstFlags, MemoryAccess, Op, SelectionControl, ValueId};

use super::LowerCtx;
use super::bvh_rtz::{f32_mul_rtz, f32_sub_rtz};
use super::mem::{addr_plus_u64, build_bda_u64, psb_load_u32};
use super::mimg::read_mimg_addr_vgprs;
use crate::error::CompileError;

/// Lowers `image_bvh_intersect_ray` (11-VGPR addr) and `image_bvh64_intersect_ray` (12-VGPR addr).
pub fn lower_bvh_intersect(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    if flags.a16 {
        return Err(CompileError::UnsupportedFeature {
            pc: inst.pc,
            detail: "image_bvh*_intersect_ray a16 is unsupported".to_string(),
        });
    }
    let is64 = inst.opcode == Opcode::ImageBvh64IntersectRay;
    let regs = read_mimg_addr_vgprs(ctx, inst);
    let need = if is64 { 12usize } else { 11usize };
    if regs.len() < need {
        return Err(CompileError::Lowering {
            pc: inst.pc,
            detail: format!("image_bvh requires {need} address VGPRs, got {}", regs.len()),
        });
    }

    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c7 = ctx.b.const_u32(7);
    let c31 = ctx.b.const_u32(31);
    let c_ff = ctx.b.const_u32(0xFF);
    let c_miss = ctx.b.const_u32(u32::MAX);

    // 4-SGPR descriptor: base = ((desc[1][7:0] << 32) | desc[0]) << 8; sort = desc[1][31] != 0.
    let d0 = ctx.read_op_u32_offset(inst.src[1], 0, false);
    let d1 = ctx.read_op_u32_offset(inst.src[1], 1, false);
    let bhi = ctx.b.bitwise_and(d1, c_ff);
    let base40 = ctx.pack_u64(d0, bhi);
    let c8 = ctx.b.const_u32(8);
    let base_u64 = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ShiftLeftLogical(base40, c8));
    let sort_bit = ctx.b.shift_right_logical(d1, c31);
    let sort_en = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sort_bit, c0));

    // Node id -> node type + byte offset `(node & ~7) << 3`.
    let (node_u64, node_lo, rest) = if is64 {
        let nlo = regs[0];
        let nhi = regs[1];
        (ctx.pack_u64(nlo, nhi), nlo, &regs[2..])
    } else {
        let nlo = regs[0];
        (ctx.zext_u32_to_u64(nlo), nlo, &regs[1..])
    };
    let ntype = ctx.b.bitwise_and(node_lo, c7);
    let mask_not7 = ctx.b.const_u64(!7u64);
    let c3_u = ctx.b.const_u32(3);
    let node_aligned = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(node_u64, mask_not7));
    let byte_off = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ShiftLeftLogical(node_aligned, c3_u));
    let total_off = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(base_u64, byte_off));
    let node_addr = build_bda_u64(ctx, c0, c0, total_off);

    let tmax = ctx.b.bitcast(f32_ty, rest[0]);
    let org = [
        ctx.b.bitcast(f32_ty, rest[1]),
        ctx.b.bitcast(f32_ty, rest[2]),
        ctx.b.bitcast(f32_ty, rest[3]),
    ];
    let dir = [
        ctx.b.bitcast(f32_ty, rest[4]),
        ctx.b.bitcast(f32_ty, rest[5]),
        ctx.b.bitcast(f32_ty, rest[6]),
    ];
    let inv = [
        ctx.b.bitcast(f32_ty, rest[7]),
        ctx.b.bitcast(f32_ty, rest[8]),
        ctx.b.bitcast(f32_ty, rest[9]),
    ];

    let active = ctx.read_active();
    let c4 = ctx.b.const_u32(4);
    let c5 = ctx.b.const_u32(5);
    let is_tri = ctx.b.uless_than(ntype, c4);
    let is_b16 = ctx.b.iequal(ntype, c4);
    let is_b32 = ctx.b.iequal(ntype, c5);
    let is_box = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_b16, is_b32));

    // Store 4 output words into Function locals across the tri/box/other selection branches.
    let out_vars: [ValueId; 4] = [
        ctx.b.add_local_var(u32_ty, Some("bvh_out0")).1,
        ctx.b.add_local_var(u32_ty, Some("bvh_out1")).1,
        ctx.b.add_local_var(u32_ty, Some("bvh_out2")).1,
        ctx.b.add_local_var(u32_ty, Some("bvh_out3")).1,
    ];

    let tri_blk = ctx.b.create_block(Some("bvh_tri"));
    let nt_blk = ctx.b.create_block(Some("bvh_not_tri"));
    let box_blk = ctx.b.create_block(Some("bvh_box"));
    let oth_blk = ctx.b.create_block(Some("bvh_oth"));
    let end2_blk = ctx.b.create_block(Some("bvh_end2"));
    let end1_blk = ctx.b.create_block(Some("bvh_end1"));
    for b in [tri_blk, nt_blk, box_blk, oth_blk, end2_blk] {
        ctx.b.set_lane_divergent_guard(b, true);
    }

    ctx.b.selection_merge(end1_blk, SelectionControl::None);
    ctx.b.branch_cond(is_tri, tri_blk, nt_blk);

    // ---------------- Triangle Node (types 0..=3) ----------------
    ctx.b.switch_to_block(tri_blk);
    let tri_res = lower_bvh_tri(ctx, node_addr, ntype, active, tmax, org, dir, inv);
    for k in 0..4 {
        ctx.b.store(out_vars[k], tri_res[k], MemoryAccess::NONE);
    }
    ctx.b.branch(end1_blk);

    // ---------------- Box16 / Box32 / Other ----------------
    ctx.b.switch_to_block(nt_blk);
    ctx.b.selection_merge(end2_blk, SelectionControl::None);
    ctx.b.branch_cond(is_box, box_blk, oth_blk);

    ctx.b.switch_to_block(box_blk);
    let box_res = lower_bvh_box(ctx, node_addr, is_b16, sort_en, active, tmax, org, inv);
    for k in 0..4 {
        ctx.b.store(out_vars[k], box_res[k], MemoryAccess::NONE);
    }
    ctx.b.branch(end2_blk);

    ctx.b.switch_to_block(oth_blk);
    for &ov in &out_vars {
        ctx.b.store(ov, c_miss, MemoryAccess::NONE);
    }
    ctx.b.branch(end2_blk);

    ctx.b.switch_to_block(end2_blk);
    ctx.b.branch(end1_blk);

    ctx.b.switch_to_block(end1_blk);
    if !inst.dst.is_none() {
        for (k, &ov) in out_vars.iter().enumerate() {
            let v = ctx
                .b
                .load(u32_ty, ov, MemoryAccess::NONE, InstFlags::NONE);
            ctx.write_op_u32_offset(inst.dst, k as u8, v);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_bvh_tri(
    ctx: &mut LowerCtx<'_>,
    node_addr: ValueId,
    ntype: ValueId,
    active: ValueId,
    tmax: ValueId,
    org: [ValueId; 3],
    dir: [ValueId; 3],
    inv: [ValueId; 3],
) -> [ValueId; 4] {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let f32_ty = ctx.b.ty_f32();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let f0 = ctx.b.const_f32(0.0);
    let f1 = ctx.b.const_f32(1.0);
    let f_neg1 = ctx.b.const_f32(-1.0);

    // Load the 3 triangle vertices from slots selected by `ntype`:
    // TRI0 (0,1,2), TRI1 (1,3,2), TRI2 (2,3,4), TRI3 (2,4,0).
    let nsh = ctx.b.shift_left(ntype, c2);
    let mut verts = [[f0; 3]; 3];
    for (vi, &table) in [0x2210u32, 0x4331u32, 0x0422u32].iter().enumerate() {
        let c_tab = ctx.b.const_u32(table);
        let slot = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: c_tab,
                offset: nsh,
                count: c4,
            },
        );
        let w0 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(slot, c3));
        for c in 0..3u32 {
            let wc = if c == 0 {
                w0
            } else {
                let cc = ctx.b.const_u32(c);
                ctx.b.iadd(w0, cc)
            };
            let byte_off = ctx.b.shift_left(wc, c2);
            let off64 = ctx.zext_u32_to_u64(byte_off);
            let w_addr = ctx
                .b
                .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(node_addr, off64));
            let bits = psb_load_u32(ctx, w_addr, Some(active), false);
            verts[vi][c as usize] = ctx.b.bitcast(f32_ty, bits);
        }
    }

    // Dominant axis permutation `(kx, ky, kz)`.
    let ad = [
        ctx.b.glsl(f32_ty, GlslOp::FAbs, &[dir[0]], InstFlags::NONE),
        ctx.b.glsl(f32_ty, GlslOp::FAbs, &[dir[1]], InstFlags::NONE),
        ctx.b.glsl(f32_ty, GlslOp::FAbs, &[dir[2]], InstFlags::NONE),
    ];
    let c01 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ad[0], ad[1]));
    let c02 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ad[0], ad[2]));
    let c12 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ad[1], ad[2]));
    let p_x = ctx.b.const_u32((2 << 2) | 1); // kz=0, kx=2, ky=1
    let p_y = ctx.b.const_u32((1 << 4) | 2); // kz=1, kx=0, ky=2
    let p_z = ctx.b.const_u32((2 << 4) | (1 << 2)); // kz=2, kx=1, ky=0
    let k_a = ctx.b.select(c02, p_x, p_z);
    let k_b = ctx.b.select(c12, p_y, p_z);
    let pk = ctx.b.select(c01, k_a, k_b);
    let kx0 = ctx.b.bitwise_and(pk, c3);
    let ky0 = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: pk,
            offset: c2,
            count: c2,
        },
    );
    let kz = ctx.b.shift_right_logical(pk, c4);

    let dvec = ctx.b.composite_construct(v3f32_ty, &dir);
    let dkz = ctx
        .b
        .emit_val(f32_ty, InstFlags::NONE, Op::VectorExtractDynamic { vec: dvec, idx: kz });
    let neg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(dkz, f0));
    let kx = ctx.b.select(neg, ky0, kx0);
    let ky = ctx.b.select(neg, kx0, ky0);

    let adz = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[dkz], InstFlags::NONE);
    let sgz = ctx.b.select(neg, f_neg1, f1);
    let dkx = ctx
        .b
        .emit_val(f32_ty, InstFlags::NONE, Op::VectorExtractDynamic { vec: dvec, idx: kx });
    let dky = ctx
        .b
        .emit_val(f32_ty, InstFlags::NONE, Op::VectorExtractDynamic { vec: dvec, idx: ky });
    let sx = ctx.b.fmul_no_contraction(sgz, dkx);
    let sy = ctx.b.fmul_no_contraction(sgz, dky);

    let mut sheared = [(f0, f0, f0); 3];
    for j in 0..3 {
        let rx = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(verts[j][0], org[0]));
        let ry = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(verts[j][1], org[1]));
        let rz = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(verts[j][2], org[2]));
        let rv = ctx.b.composite_construct(v3f32_ty, &[rx, ry, rz]);
        let vx = ctx
            .b
            .emit_val(f32_ty, InstFlags::NONE, Op::VectorExtractDynamic { vec: rv, idx: kx });
        let vy = ctx
            .b
            .emit_val(f32_ty, InstFlags::NONE, Op::VectorExtractDynamic { vec: rv, idx: ky });
        let vz = ctx
            .b
            .emit_val(f32_ty, InstFlags::NONE, Op::VectorExtractDynamic { vec: rv, idx: kz });
        let vx_adz = ctx.b.fmul_no_contraction(vx, adz);
        let sx_vz = ctx.b.fmul_no_contraction(sx, vz);
        let sh_x = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(vx_adz, sx_vz));
        let vy_adz = ctx.b.fmul_no_contraction(vy, adz);
        let sy_vz = ctx.b.fmul_no_contraction(sy, vz);
        let sh_y = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(vy_adz, sy_vz));
        sheared[j] = (sh_x, sh_y, vz);
    }

    let (ax, ay, az0) = sheared[0];
    let (bx, by, bz0) = sheared[1];
    let (cx, cy, cz0) = sheared[2];

    let cx_by = ctx.b.fmul_no_contraction(cx, by);
    let cy_bx = ctx.b.fmul_no_contraction(cy, bx);
    let uu = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(cx_by, cy_bx));

    let ax_cy = ctx.b.fmul_no_contraction(ax, cy);
    let ay_cx = ctx.b.fmul_no_contraction(ay, cx);
    let vv = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(ax_cy, ay_cx));

    let bx_ay = ctx.b.fmul_no_contraction(bx, ay);
    let by_ax = ctx.b.fmul_no_contraction(by, ax);
    let ww = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(bx_ay, by_ax));

    let vw = ctx.b.fadd_no_contraction(vv, ww);
    let det = ctx.b.fadd_no_contraction(uu, vw);
    let t0 = ctx.b.fmul_no_contraction(uu, az0);
    let t1 = ctx.b.fmul_no_contraction(vv, bz0);
    let t2 = ctx.b.fmul_no_contraction(ww, cz0);
    let t01 = ctx.b.fadd_no_contraction(t0, t1);
    let tt = ctx.b.fadd_no_contraction(t01, t2);
    let tk = ctx.b.fmul_no_contraction(sgz, tt);

    // Watertight edge test with exact RDNA2 tie-break rule.
    let dpos = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(det, f0));
    let dneg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(det, f0));
    let sd = ctx.b.select(dpos, f1, f_neg1);
    let sdz = ctx.b.fmul_no_contraction(sgz, sd);

    let det_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(dpos, dneg));
    let sd_tk = ctx.b.fmul_no_contraction(sd, tk);
    let front = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(sd_tk, f0));

    let mut edge_inside = |edge: ValueId, p: (ValueId, ValueId), q: (ValueId, ValueId)| -> ValueId {
        let tx0 = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(q.0, p.0));
        let ty0 = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(q.1, p.1));
        let tx = ctx.b.select(neg, ty0, tx0);
        let ty = ctx.b.select(neg, tx0, ty0);
        let ty_eq0 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(ty, f0));
        let sd_tx = ctx.b.fmul_no_contraction(sd, tx);
        let sdz_ty = ctx.b.fmul_no_contraction(sdz, ty);
        let tx_pos = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(sd_tx, f0));
        let ty_pos = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(sdz_ty, f0));
        let tie = ctx.b.select(ty_eq0, tx_pos, ty_pos);
        let e_eq0 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(edge, f0));
        let sd_e = ctx.b.fmul_no_contraction(sd, edge);
        let e_pos = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(sd_e, f0));
        ctx.b.select(e_eq0, tie, e_pos)
    };

    let in_u = edge_inside(uu, (bx, by), (cx, cy));
    let in_v = edge_inside(vv, (cx, cy), (ax, ay));
    let in_w = edge_inside(ww, (ax, ay), (bx, by));
    let in_uv = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_u, in_v));
    let in_det_uv = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(det_nz, in_uv));
    let in_wf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_w, front));
    let hit = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_det_uv, in_wf));

    // +60 (dword 15) triangle-ID byte selection for `(b_i, b_j)`.
    let tid_addr = addr_plus_u64(ctx, node_addr, 60);
    let tid_word = psb_load_u32(ctx, tid_addr, Some(active), false);
    let tsh = ctx.b.shift_left(ntype, c3);
    let tid_shifted = ctx.b.shift_right_logical(tid_word, tsh);
    let c_f = ctx.b.const_u32(0xF);
    let tby = ctx.b.bitwise_and(tid_shifted, c_f);

    let mut pick_bary = |shift: u32| -> ValueId {
        let cs = ctx.b.const_u32(shift);
        let sel_idx = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: tby,
                offset: cs,
                count: c2,
            },
        );
        let c1 = ctx.b.const_u32(1);
        let is1 = ctx.b.iequal(sel_idx, c1);
        let is2 = ctx.b.iequal(sel_idx, c2);
        let uv_sel = ctx.b.select(is1, vv, uu);
        ctx.b.select(is2, ww, uv_sel)
    };
    let bi = pick_bary(0);
    let bj = pick_bary(2);

    let k_det = ctx.b.fmul_no_contraction(adz, det);
    let k_bi = ctx.b.fmul_no_contraction(adz, bi);
    let k_bj = ctx.b.fmul_no_contraction(adz, bj);

    // Canonicalize zero to +0.0 and NaN to 0xFFC0_0000.
    let c_nan = ctx.b.const_u32(0xFFC0_0000);
    let mut canon = |x: ValueId| -> ValueId {
        let u = ctx.b.bitcast(u32_ty, x);
        let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(x));
        let is_z = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(x, f0));
        let no_neg0 = ctx.b.select(is_z, c0, u);
        ctx.b.select(is_nan, c_nan, no_neg0)
    };

    let mut w = [canon(tk), canon(k_det), canon(k_bi), canon(k_bj)];

    // Miss replaces word 0 with `copysign(inf, w[1])`.
    let c_sign = ctx.b.const_u32(0x8000_0000);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let sgn = ctx.b.bitwise_and(w[1], c_sign);
    let minf = ctx.b.bitwise_or(sgn, c_inf);
    w[0] = ctx.b.select(hit, w[0], minf);

    // Bad ray (NaN in tmax/org/dir/inv, or Inf in org) -> `(inf, 1.0, 0, 0)`.
    let mut bad = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(tmax));
    for &x in org.iter().chain(dir.iter()).chain(inv.iter()) {
        let n = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(x));
        bad = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(bad, n));
    }
    for &x in &org {
        let inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(x));
        bad = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(bad, inf));
    }
    let bad_vals = [
        c_inf,
        ctx.b.const_u32(0x3F80_0000),
        c0,
        c0,
    ];
    [
        ctx.b.select(bad, bad_vals[0], w[0]),
        ctx.b.select(bad, bad_vals[1], w[1]),
        ctx.b.select(bad, bad_vals[2], w[2]),
        ctx.b.select(bad, bad_vals[3], w[3]),
    ]
}

#[allow(clippy::too_many_arguments)]
fn lower_bvh_box(
    ctx: &mut LowerCtx<'_>,
    node_addr: ValueId,
    is_b16: ValueId,
    sort_en: ValueId,
    active: ValueId,
    tmax: ValueId,
    org: [ValueId; 3],
    inv: [ValueId; 3],
) -> [ValueId; 4] {
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let bool_ty = ctx.b.ty_bool();
    let f0 = ctx.b.const_f32(0.0);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let c_ninf = ctx.b.const_u32(0xFF80_0000);
    let inf = ctx.b.bitcast(f32_ty, c_inf);
    let neg_inf = ctx.b.bitcast(f32_ty, c_ninf);
    let c_miss = ctx.b.const_u32(u32::MAX);

    let mut dist = [inf; 4];
    let mut idx = [c_miss; 4];

    for i in 0..4usize {
        let child_addr = addr_plus_u64(ctx, node_addr, (i as u64) * 4);
        let child = psb_load_u32(ctx, child_addr, Some(active), false);

        // Load BOX32 (6 f32s at dword 4 + 6*i) and BOX16 (3 packed half pairs at dword 4 + 3*i).
        // Guard BOX32 upper dwords (>= 16) with `!is_b16` so BOX16 (64 B node) never reads OOB!
        let not_b16 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_b16));
        let act_b32 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, not_b16));
        let mut m32 = [f0; 6];
        for (c, slot) in m32.iter_mut().enumerate() {
            let dw = 4 + 6 * i + c;
            let guard = if dw >= 16 { act_b32 } else { active };
            let a = addr_plus_u64(ctx, node_addr, (dw as u64) * 4);
            let w = psb_load_u32(ctx, a, Some(guard), false);
            *slot = ctx.b.bitcast(f32_ty, w);
        }

        let mut m16 = [f0; 6];
        for c in 0..3usize {
            let dw = 4 + 3 * i + c;
            let a = addr_plus_u64(ctx, node_addr, (dw as u64) * 4);
            let w = psb_load_u32(ctx, a, Some(active), false);
            let pair = ctx
                .b
                .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[w], InstFlags::NONE);
            m16[2 * c] = ctx.b.composite_extract(f32_ty, pair, &[0]);
            m16[2 * c + 1] = ctx.b.composite_extract(f32_ty, pair, &[1]);
        }

        let mut mm = [f0; 6];
        for c in 0..6 {
            mm[c] = ctx.b.select(is_b16, m16[c], m32[c]);
        }

        let mut near = [neg_inf; 3];
        let mut far = [inf; 3];
        let mut nnan = [ctx.b.const_bool(false); 3];
        let mut fnan = [ctx.b.const_bool(false); 3];
        for c in 0..3 {
            let d0 = f32_sub_rtz(ctx, mm[c], org[c]);
            let d1 = f32_sub_rtz(ctx, mm[3 + c], org[c]);
            let b0 = f32_mul_rtz(ctx, d0, inv[c]);
            let b1 = f32_mul_rtz(ctx, d1, inv[c]);
            let pos = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(inv[c], f0));
            let n_raw = ctx.b.select(pos, b0, b1);
            let f_raw = ctx.b.select(pos, b1, b0);
            let nn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(n_raw));
            let fn_ = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(f_raw));
            near[c] = ctx.b.select(nn, neg_inf, n_raw);
            far[c] = ctx.b.select(fn_, inf, f_raw);
            nnan[c] = nn;
            fnan[c] = fn_;
        }

        let tmin01 = ctx
            .b
            .glsl(f32_ty, GlslOp::FMax, &[near[0], near[1]], InstFlags::NONE);
        let tmin = ctx
            .b
            .glsl(f32_ty, GlslOp::FMax, &[tmin01, near[2]], InstFlags::NONE);
        let tmx01 = ctx
            .b
            .glsl(f32_ty, GlslOp::FMin, &[far[0], far[1]], InstFlags::NONE);
        let tmx = ctx
            .b
            .glsl(f32_ty, GlslOp::FMin, &[tmx01, far[2]], InstFlags::NONE);

        let nn01 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(nnan[0], nnan[1]));
        let all_nn = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(nn01, nnan[2]));
        let fn01 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(fnan[0], fnan[1]));
        let all_fn = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(fn01, fnan[2]));
        let any_all_nan = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(all_nn, all_fn));
        let nonan = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(any_all_nan));

        let tnear = ctx
            .b
            .glsl(f32_ty, GlslOp::FMax, &[f0, tmin], InstFlags::NONE);
        let h1 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(tmx, tnear));
        let h2 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(tmin, tmax));
        let h12 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(h1, h2));
        let hit_box = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(nonan, h12));

        dist[i] = ctx.b.select(hit_box, tnear, inf);
        idx[i] = ctx.b.select(hit_box, child, c_miss);
    }

    // 4-way sorting network gated by `box_sort_enable`.
    for (p, q) in [(0usize, 2usize), (1, 3), (0, 1), (2, 3), (1, 2)] {
        let lt = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(dist[q], dist[p]));
        let sw = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(sort_en, lt));
        let dp = ctx.b.select(sw, dist[q], dist[p]);
        let dq = ctx.b.select(sw, dist[p], dist[q]);
        let ip = ctx.b.select(sw, idx[q], idx[p]);
        let iq = ctx.b.select(sw, idx[p], idx[q]);
        dist[p] = dp;
        dist[q] = dq;
        idx[p] = ip;
        idx[q] = iq;
    }

    idx
}

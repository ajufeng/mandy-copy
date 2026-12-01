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

use smallvec::SmallVec;
use vk_rdna_decode::{MachineInst, Opcode};
use vk_spv_ir::{FuncId, GlslOp, InstFlags, Op, SelectionControl, ValueId};

use super::LowerCtx;
use super::bvh_rtz::{f32_mul_rtz, f32_sub_rtz};
use super::mem::{addr_plus_u64, build_bda_u64, psb_load_u32};
use super::mimg::read_mimg_addr_vgprs;
use crate::error::CompileError;

/// Lowers `image_bvh_intersect_ray` (11-VGPR addr) and `image_bvh64_intersect_ray` (12-VGPR addr)
/// via a single module-shared outlined SPIR-V helper function (`%bvh_intersect`).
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

    ctx.uses_psb = true;
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let f32_ty = ctx.b.ty_f32();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c7 = ctx.b.const_u32(7);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let c_ff = ctx.b.const_u32(0xFF);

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
    let (node_u64, node_lo_raw, rest) = if is64 {
        let nlo = regs[0];
        let nhi = regs[1];
        (ctx.pack_u64(nlo, nhi), nlo, &regs[2..])
    } else {
        let nlo = regs[0];
        (ctx.zext_u32_to_u64(nlo), nlo, &regs[1..])
    };
    let ntype = ctx.b.bitwise_and(node_lo_raw, c7);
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

    // Split `node_addr` into `(u32, u32)` so `%bvh_intersect` takes zero `u64` params
    // (preserving 100% `lower_addr64` zero-`Int64` elimination).
    let addr_lo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(node_addr));
    let addr_hi64 = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ShiftRightLogical(node_addr, c32));
    let addr_hi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(addr_hi64));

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
    let org_vec = ctx.b.composite_construct(v3f32_ty, &org);
    let dir_vec = ctx.b.composite_construct(v3f32_ty, &dir);
    let inv_vec = ctx.b.composite_construct(v3f32_ty, &inv);

    let active = ctx.read_active();
    let bvh_fn = ensure_bvh_intersect_fn(ctx);
    let out_vec = ctx.b.emit_val(
        v4u32_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: bvh_fn,
            args: SmallVec::from_slice(&[
                addr_lo, addr_hi, ntype, sort_en, active, tmax, org_vec, dir_vec, inv_vec,
            ]),
        },
    );

    if !inst.dst.is_none() {
        for k in 0..4u8 {
            let v = ctx.b.composite_extract(u32_ty, out_vec, &[u32::from(k)]);
            ctx.write_op_u32_offset(inst.dst, k, v);
        }
    }
    Ok(())
}

/// Outlines `%bvh_intersect(addr_lo, addr_hi, ntype, sort_en, active, tmax, org, dir, inv) -> v4u32`
/// once per module so ray-tracing shaders with dozens of BVH calls never inline duplicate copies.
fn ensure_bvh_intersect_fn(ctx: &mut LowerCtx<'_>) -> FuncId {
    if let Some(fid) = ctx.abi.bvh_intersect_fn {
        return fid;
    }

    let saved_fn = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);

    let fid = ctx.b.add_function(
        "bvh_intersect",
        v4u32_ty,
        &[
            u32_ty, u32_ty, u32_ty, bool_ty, bool_ty, f32_ty, v3f32_ty, v3f32_ty, v3f32_ty,
        ],
    );
    ctx.b.switch_to_func(fid);

    let params = ctx.b.module().func(fid).params.clone();
    let addr_lo = params[0];
    let addr_hi = params[1];
    let ntype = params[2];
    let sort_en = params[3];
    let active = params[4];
    let tmax = params[5];
    let org_vec = params[6];
    let dir_vec = params[7];
    let inv_vec = params[8];

    let node_addr = ctx.pack_u64(addr_lo, addr_hi);
    let org = [
        ctx.b.composite_extract(f32_ty, org_vec, &[0]),
        ctx.b.composite_extract(f32_ty, org_vec, &[1]),
        ctx.b.composite_extract(f32_ty, org_vec, &[2]),
    ];
    let dir = [
        ctx.b.composite_extract(f32_ty, dir_vec, &[0]),
        ctx.b.composite_extract(f32_ty, dir_vec, &[1]),
        ctx.b.composite_extract(f32_ty, dir_vec, &[2]),
    ];
    let inv = [
        ctx.b.composite_extract(f32_ty, inv_vec, &[0]),
        ctx.b.composite_extract(f32_ty, inv_vec, &[1]),
        ctx.b.composite_extract(f32_ty, inv_vec, &[2]),
    ];

    let c0 = ctx.b.const_u32(0);
    let c4 = ctx.b.const_u32(4);
    let c5 = ctx.b.const_u32(5);
    let c_miss = ctx.b.const_u32(u32::MAX);
    let v4_zero = ctx.b.composite_construct(v4u32_ty, &[c0, c0, c0, c0]);
    let v4_miss = ctx
        .b
        .composite_construct(v4u32_ty, &[c_miss, c_miss, c_miss, c_miss]);

    // Guard the entire intersection body once by `active` so inactive lanes perform zero PSB loads
    // and return `(0, 0, 0, 0)` (which the caller's EXEC-masked VGPR write discards).
    let entry_blk = ctx.b.current_block();
    let act_blk = ctx.b.create_block(Some("bvh_act"));
    let tri_blk = ctx.b.create_block(Some("bvh_tri"));
    let nt_blk = ctx.b.create_block(Some("bvh_not_tri"));
    let box_blk = ctx.b.create_block(Some("bvh_box"));
    let oth_blk = ctx.b.create_block(Some("bvh_oth"));
    let end2_blk = ctx.b.create_block(Some("bvh_end2"));
    let end1_blk = ctx.b.create_block(Some("bvh_end1"));
    let act_merge = ctx.b.create_block(Some("bvh_act_end"));
    for b in [
        act_blk, tri_blk, nt_blk, box_blk, oth_blk, end2_blk, end1_blk,
    ] {
        ctx.b.set_lane_divergent_guard(b, true);
    }

    ctx.b.selection_merge(act_merge, SelectionControl::None);
    ctx.b.branch_cond(active, act_blk, act_merge);

    ctx.b.switch_to_block(act_blk);
    let is_tri = ctx.b.uless_than(ntype, c4);
    let is_b16 = ctx.b.iequal(ntype, c4);
    let is_b32 = ctx.b.iequal(ntype, c5);
    let is_box = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_b16, is_b32));

    ctx.b.selection_merge(end1_blk, SelectionControl::None);
    ctx.b.branch_cond(is_tri, tri_blk, nt_blk);

    // ---------------- Triangle Node (types 0..=3) ----------------
    ctx.b.switch_to_block(tri_blk);
    let tri_res = lower_bvh_tri(ctx, node_addr, ntype, tmax, org, dir, inv);
    let tri_vec = ctx.b.composite_construct(v4u32_ty, &tri_res);
    let tri_end = ctx.b.current_block();
    ctx.b.branch(end1_blk);

    // ---------------- Box16 / Box32 / Other ----------------
    ctx.b.switch_to_block(nt_blk);
    ctx.b.selection_merge(end2_blk, SelectionControl::None);
    ctx.b.branch_cond(is_box, box_blk, oth_blk);

    ctx.b.switch_to_block(box_blk);
    let box_res = lower_bvh_box(ctx, node_addr, is_b16, sort_en, tmax, org, inv);
    let box_vec = ctx.b.composite_construct(v4u32_ty, &box_res);
    let box_end = ctx.b.current_block();
    ctx.b.branch(end2_blk);

    ctx.b.switch_to_block(oth_blk);
    ctx.b.branch(end2_blk);

    ctx.b.switch_to_block(end2_blk);
    let nt_vec = ctx.b.phi(v4u32_ty, &[(box_vec, box_end), (v4_miss, oth_blk)]);
    ctx.b.branch(end1_blk);

    ctx.b.switch_to_block(end1_blk);
    let act_vec = ctx.b.phi(v4u32_ty, &[(tri_vec, tri_end), (nt_vec, end2_blk)]);
    ctx.b.branch(act_merge);

    ctx.b.switch_to_block(act_merge);
    let final_vec = ctx
        .b
        .phi(v4u32_ty, &[(act_vec, end1_blk), (v4_zero, entry_blk)]);
    ctx.b.ret_val(final_vec);

    ctx.b.switch_to_func(saved_fn);
    ctx.b.switch_to_block(saved_blk);
    ctx.abi.bvh_intersect_fn = Some(fid);
    fid
}

#[allow(clippy::too_many_arguments)]
fn lower_bvh_tri(
    ctx: &mut LowerCtx<'_>,
    node_addr: ValueId,
    ntype: ValueId,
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
            let bits = psb_load_u32(ctx, w_addr, None, false);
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
    let tid_word = psb_load_u32(ctx, tid_addr, None, false);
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
    tmax: ValueId,
    org: [ValueId; 3],
    inv: [ValueId; 3],
) -> [ValueId; 4] {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let c6 = ctx.b.const_u32(6);
    let f0 = ctx.b.const_f32(0.0);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let c_ninf = ctx.b.const_u32(0xFF80_0000);
    let inf = ctx.b.bitcast(f32_ty, c_inf);
    let neg_inf = ctx.b.bitcast(f32_ty, c_ninf);
    let c_miss = ctx.b.const_u32(u32::MAX);

    // Rolled 4-child BVH4 box traversal loop (`DontUnroll`) so inlining `%bvh_intersect`
    // emits 1 copy of software RTZ slab math instead of 4 unrolled copies + 12 BOX32 guards.
    let (_, i_var) = ctx.b.add_local_var(u32_ty, Some("bvh_bi"));
    ctx.b.store(i_var, c0, vk_spv_ir::MemoryAccess::NONE);
    let mut dist_vars = [c0; 4];
    let mut idx_vars = [c0; 4];
    for k in 0..4usize {
        dist_vars[k] = ctx.b.add_local_var(f32_ty, Some("bvh_d")).1;
        idx_vars[k] = ctx.b.add_local_var(u32_ty, Some("bvh_x")).1;
        ctx.b.store(dist_vars[k], inf, vk_spv_ir::MemoryAccess::NONE);
        ctx.b.store(idx_vars[k], c_miss, vk_spv_ir::MemoryAccess::NONE);
    }

    let loop_hdr = ctx.b.create_block(Some("bvh_box_hdr"));
    let loop_body = ctx.b.create_block(Some("bvh_box_body"));
    let b16_blk = ctx.b.create_block(Some("bvh_b16"));
    let b32_blk = ctx.b.create_block(Some("bvh_b32"));
    let box_eval = ctx.b.create_block(Some("bvh_box_eval"));
    let loop_cont = ctx.b.create_block(Some("bvh_box_cont"));
    let loop_end = ctx.b.create_block(Some("bvh_box_end"));

    ctx.b.branch(loop_hdr);

    ctx.b.switch_to_block(loop_hdr);
    ctx.b.loop_merge(loop_end, loop_cont, vk_spv_ir::LoopControl::DontUnroll);
    let i_val = ctx
        .b
        .load(u32_ty, i_var, vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
    let in_loop = ctx.b.uless_than(i_val, c4);
    ctx.b.branch_cond(in_loop, loop_body, loop_end);

    ctx.b.switch_to_block(loop_body);
    let i_byte = ctx.b.shift_left(i_val, c2);
    let i_off64 = ctx.zext_u32_to_u64(i_byte);
    let child_addr = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(node_addr, i_off64));
    let child = psb_load_u32(ctx, child_addr, None, false);

    // Load BOX16 (3 packed half pairs at dword `4 + 3*i`) OR BOX32 (6 f32s at dword `4 + 6*i`)
    // in one branch so BOX16 (64 B node) never reads upper BOX32 dwords (>= 16).
    ctx.b.selection_merge(box_eval, SelectionControl::None);
    ctx.b.branch_cond(is_b16, b16_blk, b32_blk);

    ctx.b.switch_to_block(b16_blk);
    let mul16 = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::IMul(i_val, c3));
    let base16 = ctx.b.iadd(c4, mul16);
    let mut m16 = [f0; 6];
    for c in 0..3u32 {
        let dw = if c == 0 {
            base16
        } else {
            let cc = ctx.b.const_u32(c);
            ctx.b.iadd(base16, cc)
        };
        let dw_bytes = ctx.b.shift_left(dw, c2);
        let dw_off64 = ctx.zext_u32_to_u64(dw_bytes);
        let a = ctx
            .b
            .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(node_addr, dw_off64));
        let w = psb_load_u32(ctx, a, None, false);
        let pair = ctx
            .b
            .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[w], InstFlags::NONE);
        m16[2 * (c as usize)] = ctx.b.composite_extract(f32_ty, pair, &[0]);
        m16[2 * (c as usize) + 1] = ctx.b.composite_extract(f32_ty, pair, &[1]);
    }
    let b16_end = ctx.b.current_block();
    ctx.b.branch(box_eval);

    ctx.b.switch_to_block(b32_blk);
    let mul32 = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::IMul(i_val, c6));
    let base32 = ctx.b.iadd(c4, mul32);
    let mut m32 = [f0; 6];
    for c in 0..6u32 {
        let dw = if c == 0 {
            base32
        } else {
            let cc = ctx.b.const_u32(c);
            ctx.b.iadd(base32, cc)
        };
        let dw_bytes = ctx.b.shift_left(dw, c2);
        let dw_off64 = ctx.zext_u32_to_u64(dw_bytes);
        let a = ctx
            .b
            .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(node_addr, dw_off64));
        let w = psb_load_u32(ctx, a, None, false);
        m32[c as usize] = ctx.b.bitcast(f32_ty, w);
    }
    let b32_end = ctx.b.current_block();
    ctx.b.branch(box_eval);

    ctx.b.switch_to_block(box_eval);
    let mut mm = [f0; 6];
    for c in 0..6usize {
        mm[c] = ctx
            .b
            .phi(f32_ty, &[(m16[c], b16_end), (m32[c], b32_end)]);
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

    let cur_dist = ctx.b.select(hit_box, tnear, inf);
    let cur_idx = ctx.b.select(hit_box, child, c_miss);
    for k in 0..4usize {
        let ck = ctx.b.const_u32(k as u32);
        let is_k = ctx.b.iequal(i_val, ck);
        let old_d =
            ctx.b
                .load(f32_ty, dist_vars[k], vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
        let old_x =
            ctx.b
                .load(u32_ty, idx_vars[k], vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
        let new_d = ctx.b.select(is_k, cur_dist, old_d);
        let new_x = ctx.b.select(is_k, cur_idx, old_x);
        ctx.b
            .store(dist_vars[k], new_d, vk_spv_ir::MemoryAccess::NONE);
        ctx.b
            .store(idx_vars[k], new_x, vk_spv_ir::MemoryAccess::NONE);
    }
    ctx.b.branch(loop_cont);

    ctx.b.switch_to_block(loop_cont);
    let i_next = ctx.b.iadd(i_val, c1);
    ctx.b.store(i_var, i_next, vk_spv_ir::MemoryAccess::NONE);
    ctx.b.branch(loop_hdr);

    ctx.b.switch_to_block(loop_end);
    let mut dist = [inf; 4];
    let mut idx = [c_miss; 4];
    for k in 0..4usize {
        dist[k] =
            ctx.b
                .load(f32_ty, dist_vars[k], vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
        idx[k] =
            ctx.b
                .load(u32_ty, idx_vars[k], vk_spv_ir::MemoryAccess::NONE, InstFlags::NONE);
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

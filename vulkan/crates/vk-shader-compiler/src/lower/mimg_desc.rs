//! Bindless Set 0 (`0..=29`) descriptor lookup, `dword 6` `0xA` fast path, `DontUnroll`
//! early-break `desc_probe`, 16 B sampler stride, `NonUniform` indexing, and T# format
//! classification helpers for `MIMG` lowering.

use smallvec::SmallVec;
use vk_rdna_decode::{Operand, gfx10_format_name};
use vk_spv_ir::{
    DescriptorHashMode, DescriptorTableMode, FuncId, InstFlags, LoopControl, MemoryAccess, Op,
    SPEC_ID_LITERAL_SAMPLER_BASE, SelectionControl, SpecConstDefault, StorageClass, StructMember,
    TsharpIndexMode, TypeId, ValueId, VarDecorations,
};

use super::LowerCtx;
use crate::wave::WaveOps;

/// Inline `T#` `dword 6` tag nibble (`0xA`) and descriptor table tag bit offsets.
const TSHARP_INDEX_DWORD: usize = 6;
const TSHARP_INDEX_TAG: u32 = 0xA;
const DESC_SAMPLED_BIT: u32 = 0;
const DESC_STORAGE_BIT: u32 = 8;
const MAX_PROBES: u32 = 8;

/// Resolved bindless descriptor handle ready for Set 0 indexing.
#[derive(Clone, Copy, Debug)]
pub struct ResolvedDesc {
    pub index: ValueId,
    pub kind: Option<ValueId>,
    pub non_uniform: bool,
}

/// Bindless Set 0 layout & coordinate metadata for a 3-bit RDNA2 `SQ_RSRC_IMG_*` `dim`.
#[derive(Clone, Copy, Debug)]
pub struct MimgDimInfo {
    /// Raw 3-bit `SQ_RSRC_IMG_*` dim (`0..=7`).
    pub raw_dim: u8,
    /// Set 0 sampled binding (`0`=2D, `3`=2DArray/Cube, `5`=1D, `6`=3D, `20`=2DMsaa, `23`=2DMsaaArray).
    pub sampled_binding: u32,
    /// Set 0 storage base binding (`8`=2D, `11`=2DArray/Cube, `14`=3D, `17`=1D, `26`=1DArray; `None` for MSAA).
    pub storage_base_binding: Option<u32>,
    /// Number of coordinate components `(x[, y[, z/layer]])` excluding MSAA sample index.
    pub coord_count: u8,
    /// Number of coordinate components expected by `sampled_binding` (`3` for `1D_ARRAY` bound on 2D-array Binding 3).
    pub sampled_coord_count: u8,
    /// Number of spatial coordinate components (excluding array layer; used for gradients & offsets).
    pub spatial_count: u8,
    /// Number of spatial coordinate components expected by `sampled_binding` (`2` for `1D_ARRAY`).
    pub sampled_spatial_count: u8,
    /// `true` for 2D/1D MSAA dimensions (`6` or `7`) which carry a trailing sample index VGPR.
    pub is_msaa: bool,
    /// Dimension bit index in the descriptor table `kind` mask (`0`=2D, `1`=2DArray/Cube, `2`=3D, `3`=1D, `4`=1DArray, `5`=2DMsaa, `6`=2DMsaaArray).
    pub dim_tag_bit: u32,
}

/// Maps RDNA2 3-bit `dim` (`SQ_RSRC_IMG_*`) to Bindless Set 0 bindings and coordinate counts.
pub const fn mimg_dim_info(dim: u8) -> MimgDimInfo {
    match dim & 7 {
        0 => MimgDimInfo {
            // SQ_RSRC_IMG_1D
            raw_dim: 0,
            sampled_binding: 5,
            storage_base_binding: Some(17),
            coord_count: 1,
            sampled_coord_count: 1,
            spatial_count: 1,
            sampled_spatial_count: 1,
            is_msaa: false,
            dim_tag_bit: 3,
        },
        1 => MimgDimInfo {
            // SQ_RSRC_IMG_2D
            raw_dim: 1,
            sampled_binding: 0,
            storage_base_binding: Some(8),
            coord_count: 2,
            sampled_coord_count: 2,
            spatial_count: 2,
            sampled_spatial_count: 2,
            is_msaa: false,
            dim_tag_bit: 0,
        },
        2 => MimgDimInfo {
            // SQ_RSRC_IMG_3D
            raw_dim: 2,
            sampled_binding: 6,
            storage_base_binding: Some(14),
            coord_count: 3,
            sampled_coord_count: 3,
            spatial_count: 3,
            sampled_spatial_count: 3,
            is_msaa: false,
            dim_tag_bit: 2,
        },
        3 => MimgDimInfo {
            // SQ_RSRC_IMG_CUBE (bound as 6-layer 2D array)
            raw_dim: 3,
            sampled_binding: 3,
            storage_base_binding: Some(11),
            coord_count: 3,
            sampled_coord_count: 3,
            spatial_count: 2,
            sampled_spatial_count: 2,
            is_msaa: false,
            dim_tag_bit: 1,
        },
        4 => MimgDimInfo {
            // SQ_RSRC_IMG_1D_ARRAY (storage Binding 26 is Dim1D arrayed=2 coords; sampled Binding 3 is Dim2D arrayed=3 coords)
            raw_dim: 4,
            sampled_binding: 3,
            storage_base_binding: Some(26),
            coord_count: 2,
            sampled_coord_count: 3,
            spatial_count: 1,
            sampled_spatial_count: 2,
            is_msaa: false,
            dim_tag_bit: 4,
        },
        5 => MimgDimInfo {
            // SQ_RSRC_IMG_2D_ARRAY
            raw_dim: 5,
            sampled_binding: 3,
            storage_base_binding: Some(11),
            coord_count: 3,
            sampled_coord_count: 3,
            spatial_count: 2,
            sampled_spatial_count: 2,
            is_msaa: false,
            dim_tag_bit: 1,
        },
        6 => MimgDimInfo {
            // SQ_RSRC_IMG_2D_MSAA
            raw_dim: 6,
            sampled_binding: 20,
            storage_base_binding: None,
            coord_count: 2,
            sampled_coord_count: 2,
            spatial_count: 2,
            sampled_spatial_count: 2,
            is_msaa: true,
            dim_tag_bit: 5,
        },
        _ => MimgDimInfo {
            // SQ_RSRC_IMG_2D_MSAA_ARRAY (7)
            raw_dim: 7,
            sampled_binding: 23,
            storage_base_binding: None,
            coord_count: 3,
            sampled_coord_count: 3,
            spatial_count: 2,
            sampled_spatial_count: 2,
            is_msaa: true,
            dim_tag_bit: 6,
        },
    }
}

/// Resolves an 8-SGPR (or 4-SGPR `r128`) `T#` image descriptor to a bindless Set 0 index + kind.
///
/// Fast path (`TsharpIndexMode::Dword6Tag0xA` when `!r128`): checks BOTH
/// `(w6 >> 28) == 0xA` AND `(w3 >> 31) != 0` (`TYPE >= 8`), avoiding any Set 0 Binding 2 hash
/// probe for heap-tagged descriptors; falls back to outlined `%desc_lookup_fn` (`DontUnroll` +
/// early break) when untagged.
pub fn lookup_tsharp(ctx: &mut LowerCtx<'_>, srsrc: Operand, r128: bool) -> ResolvedDesc {
    let mut words = [ctx.b.const_u32(0); 8];
    let n = if r128 { 4u8 } else { 8u8 };
    for i in 0..n {
        words[usize::from(i)] = ctx.read_op_u32_offset(srsrc, i, false);
    }

    let tagged = ctx.key.descriptor_table != DescriptorTableMode::Plain;
    let use_d6 = ctx.key.tsharp_index == TsharpIndexMode::Dword6Tag0xA && !r128;

    let (raw_idx, raw_kind) = if use_d6 {
        let u32_ty = ctx.b.ty_u32();
        let bool_ty = ctx.b.ty_bool();
        let c0 = ctx.b.const_u32(0);
        let c28 = ctx.b.const_u32(28);
        let c31 = ctx.b.const_u32(31);
        let c_tag = ctx.b.const_u32(TSHARP_INDEX_TAG);

        let w3 = words[3];
        let w6 = words[TSHARP_INDEX_DWORD];
        let tag = ctx.b.shift_right_logical(w6, c28);
        let tag_ok = ctx.b.iequal(tag, c_tag);
        let img_bit = ctx.b.shift_right_logical(w3, c31);
        let img_ok = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(img_bit, c0));
        let ok = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(tag_ok, img_ok));

        let c_ffff = ctx.b.const_u32(0xFFFF);
        let direct_idx = ctx.b.bitwise_and(w6, c_ffff);
        let direct_kind = if tagged {
            let c16 = ctx.b.const_u32(16);
            let c7 = ctx.b.const_u32(7);
            let c23 = ctx.b.const_u32(23);
            let c5 = ctx.b.const_u32(5);
            let c_st_bit = ctx.b.const_u32(DESC_STORAGE_BIT);
            let sampled_k = ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: w6,
                    offset: c16,
                    count: c7,
                },
            );
            let storage_k = ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: w6,
                    offset: c23,
                    count: c5,
                },
            );
            let storage_hi = ctx.b.shift_left(storage_k, c_st_bit);
            Some(ctx.b.bitwise_or(sampled_k, storage_hi))
        } else {
            None
        };

        let pre_blk = ctx.b.current_block();
        let probe_blk = ctx.b.create_block(Some("tsharp_probe"));
        let end_blk = ctx.b.create_block(Some("tsharp_end"));
        ctx.b.selection_merge(end_blk, SelectionControl::None);
        ctx.b.branch_cond(ok, end_blk, probe_blk);

        ctx.b.switch_to_block(probe_blk);
        let (p_idx, p_kind) = call_desc_lookup(ctx, &words);
        let probe_end = ctx.b.current_block();
        ctx.b.branch(end_blk);

        ctx.b.switch_to_block(end_blk);
        let idx = ctx.b.phi(u32_ty, &[(direct_idx, pre_blk), (p_idx, probe_end)]);
        let kind = match (direct_kind, p_kind) {
            (Some(dk), Some(pk)) => Some(ctx.b.phi(u32_ty, &[(dk, pre_blk), (pk, probe_end)])),
            _ => None,
        };
        (idx, kind)
    } else {
        call_desc_lookup(ctx, &words)
    };

    finalize_uniform_desc(ctx, raw_idx, raw_kind)
}

/// Resolves a 4-SGPR `S#` sampler descriptor (16-byte console sampler stride) via `%desc_lookup_fn`.
///
/// Pads the 4 sampler dwords with 4× `0xFFFF_FFFF` to form the 8-dword lookup key matching the
/// runtime descriptor hash table.
pub fn lookup_sampler(ctx: &mut LowerCtx<'_>, ssamp: Operand) -> ResolvedDesc {
    let pad = ctx.b.const_u32(u32::MAX);
    let mut words = [pad; 8];
    let mut lit_words = [None::<u32>; 4];
    for i in 0..4u8 {
        let w = ctx.read_op_u32_offset(ssamp, i, false);
        words[usize::from(i)] = w;
        lit_words[usize::from(i)] = match ctx.b.module().value(w).def {
            vk_spv_ir::ValueDef::Const(vk_spv_ir::ConstValue::Int(k)) => Some(k as u32),
            vk_spv_ir::ValueDef::Const(vk_spv_ir::ConstValue::Null) => Some(0),
            _ => match ssamp.kind() {
                vk_rdna_decode::OperandKind::Sgpr { reg, .. } => {
                    let idx = usize::from(reg.wrapping_add(i));
                    ctx.single_const_sgprs.get(idx).copied().flatten()
                }
                _ => None,
            },
        };
    }
    if let [Some(w0), Some(w1), Some(w2), Some(w3)] = lit_words {
        let desc = [w0, w1, w2, w3];
        let slot = match ctx.literal_samplers.iter().position(|d| *d == desc) {
            Some(idx) => idx as u32,
            None => {
                let idx = ctx.literal_samplers.len() as u32;
                ctx.literal_samplers.push(desc);
                idx
            }
        };
        let u32_ty = ctx.b.ty_u32();
        let bool_ty = ctx.b.ty_bool();
        let spec_val = *ctx.abi.literal_sampler_specs.entry(slot).or_insert_with(|| {
            ctx.b.module_mut().add_spec_const(
                u32_ty,
                SPEC_ID_LITERAL_SAMPLER_BASE + slot,
                SpecConstDefault::Scalar32(u32::MAX),
                Some(format!("lit_smp_{slot}")),
            )
        });
        let is_spec = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(spec_val, pad));
        let pre_blk = ctx.b.current_block();
        let fb_blk = ctx.b.create_block(Some("lit_smp_fb"));
        let end_blk = ctx.b.create_block(Some("lit_smp_end"));
        ctx.b.selection_merge(end_blk, SelectionControl::None);
        ctx.b.branch_cond(is_spec, end_blk, fb_blk);

        ctx.b.switch_to_block(fb_blk);
        let (fb_idx, _) = call_desc_lookup(ctx, &words);
        let fb_exit = ctx.b.current_block();
        ctx.b.branch(end_blk);

        ctx.b.switch_to_block(end_blk);
        let idx = ctx
            .b
            .phi(u32_ty, &[(spec_val, pre_blk), (fb_idx, fb_exit)]);
        return finalize_uniform_desc(ctx, idx, None);
    }
    let (raw_idx, raw_kind) = call_desc_lookup(ctx, &words);
    finalize_uniform_desc(ctx, raw_idx, raw_kind)
}

/// Makes a resolved descriptor index/kind wave-uniform and sets `non_uniform = true` on all
/// dynamic / split-halves paths (mandatory invocation-group dynamic uniformity rule).
fn finalize_uniform_desc(
    ctx: &mut LowerCtx<'_>,
    idx: ValueId,
    kind: Option<ValueId>,
) -> ResolvedDesc {
    let active = ctx.read_active();
    let (u_idx, wave_needs_nu) = ctx
        .wave
        .desc_uniform(&mut ctx.b, &mut ctx.wave_state, idx, active);
    let u_kind = kind.map(|k| {
        ctx.wave
            .desc_uniform(&mut ctx.b, &mut ctx.wave_state, k, active)
            .0
    });
    // Conservative dynamic-uniformity contract: any runtime-looked-up descriptor index (and ALWAYS
    // under SplitHalves) carries OpDecorate NonUniform so multi-wave / split-half draws never
    // silently cross-sample another invocation group's descriptor.
    let _ = wave_needs_nu;
    let non_uniform = true;
    ResolvedDesc {
        index: u_idx,
        kind: u_kind,
        non_uniform,
    }
}

/// Masks a bindless descriptor index to `0` (fallback image) if the descriptor table `kind` tag
/// does not mark it bound in `dim`'s sampled array.
pub fn desc_sampled_index(
    ctx: &mut LowerCtx<'_>,
    desc: ResolvedDesc,
    dim: MimgDimInfo,
) -> ValueId {
    let Some(kind) = desc.kind else {
        return desc.index;
    };
    let ok = test_kind_bit(ctx, kind, DESC_SAMPLED_BIT + dim.dim_tag_bit);
    let c0 = ctx.b.const_u32(0);
    ctx.b.select(ok, desc.index, c0)
}

/// Masks a bindless descriptor index to `0` (fallback storage image) if the descriptor table
/// `kind` tag does not mark it bound in `dim`'s storage array.
pub fn desc_storage_index(
    ctx: &mut LowerCtx<'_>,
    desc: ResolvedDesc,
    dim: MimgDimInfo,
) -> ValueId {
    let Some(kind) = desc.kind else {
        return desc.index;
    };
    let ok = test_kind_bit(ctx, kind, DESC_STORAGE_BIT + dim.dim_tag_bit);
    let c0 = ctx.b.const_u32(0);
    ctx.b.select(ok, desc.index, c0)
}

fn test_kind_bit(ctx: &mut LowerCtx<'_>, kind: ValueId, bit_pos: u32) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let cb = ctx.b.const_u32(bit_pos);
    let bit = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: kind,
            offset: cb,
            count: c1,
        },
    );
    ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bit, c0))
}

fn call_desc_lookup(ctx: &mut LowerCtx<'_>, words: &[ValueId; 8]) -> (ValueId, Option<ValueId>) {
    let (fn_id, ret_ty) = ensure_desc_lookup_fn(ctx);
    let tagged = ctx.key.descriptor_table != DescriptorTableMode::Plain;
    let res = ctx.b.emit_val(
        ret_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: fn_id,
            args: SmallVec::from_slice(words),
        },
    );
    if tagged {
        let u32_ty = ctx.b.ty_u32();
        let idx = ctx.b.composite_extract(u32_ty, res, &[0]);
        let kind = ctx.b.composite_extract(u32_ty, res, &[1]);
        (idx, Some(kind))
    } else {
        (res, None)
    }
}

/// Lazily builds the outlined `%desc_lookup_fn` helper probing Set 0 Binding 2 (`BindlessDescTable`)
/// with `LoopControl::DontUnroll` and direct early break to `%dl_end` on match.
fn ensure_desc_lookup_fn(ctx: &mut LowerCtx<'_>) -> (FuncId, TypeId) {
    if let Some(cached) = ctx.abi.desc_lookup_fn {
        return cached;
    }
    let (table_var, _) = ctx.abi.ensure_bindless_binding(&mut ctx.b, 2);
    let tagged = ctx.key.descriptor_table != DescriptorTableMode::Plain;
    let hash_mode = ctx.key.descriptor_hash;

    let saved_func = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let sb_u32_ptr = ctx.b.ty_ptr(StorageClass::StorageBuffer, u32_ty);

    let ret_ty = if tagged {
        ctx.b.ty_struct(
            Some("DescHit"),
            vec![StructMember::plain(u32_ty), StructMember::plain(u32_ty)],
            false,
        )
    } else {
        u32_ty
    };

    let param_tys = [u32_ty; 8];
    let fn_id = ctx.b.add_function("desc_lookup_fn", ret_ty, &param_tys);
    ctx.b.switch_to_func(fn_id);

    let params: [ValueId; 8] = {
        let ps = ctx.b.module().func(fn_id).params.clone();
        [ps[0], ps[1], ps[2], ps[3], ps[4], ps[5], ps[6], ps[7]]
    };

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c10 = ctx.b.const_u32(10);
    let c_probes = ctx.b.const_u32(MAX_PROBES);
    let c_true = ctx.b.const_bool(true);

    // Local variables declared in entry block.
    let (_, k_var) = ctx.b.add_local_var(u32_ty, Some("dl_k"));
    let (_, idx_var) = ctx.b.add_local_var(u32_ty, Some("dl_idx"));
    let kind_var = if tagged {
        Some(ctx.b.add_local_var(u32_ty, Some("dl_kind")).1)
    } else {
        None
    };

    ctx.b.store(k_var, c0, MemoryAccess::NONE);
    ctx.b.store(idx_var, c0, MemoryAccess::NONE);
    if let Some(kv) = kind_var {
        ctx.b.store(kv, c0, MemoryAccess::NONE);
    }

    // FNV-1a (plus optional MurmurHash3 fmix32) over the 8 descriptor words.
    let mut h = ctx.b.const_u32(2_166_136_261u32);
    let fnv_prime = ctx.b.const_u32(16_777_619u32);
    for &w in &params {
        let x = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(h, w));
        h = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(x, fnv_prime));
    }
    if hash_mode == DescriptorHashMode::Fnv1aFmix32 {
        for (sh, mult) in [(16u32, 0x85eb_ca6bu32), (13u32, 0xc2b2_ae35u32)] {
            let csh = ctx.b.const_u32(sh);
            let cm = ctx.b.const_u32(mult);
            let up = ctx.b.shift_right_logical(h, csh);
            let x = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(h, up));
            h = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(x, cm));
        }
        let c16 = ctx.b.const_u32(16);
        let up = ctx.b.shift_right_logical(h, c16);
        h = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(h, up));
    }

    // Load table mask (`BindlessDescTable.member[0]`).
    let mask_ptr = ctx
        .b
        .access_chain(sb_u32_ptr, table_var, &[c0], InstFlags::NONE);
    let mask = ctx
        .b
        .load(u32_ty, mask_ptr, MemoryAccess::NONE, InstFlags::NONE);

    // Loop with `DontUnroll` and direct early break to `%dl_end` on a match.
    let dl_head = ctx.b.create_block(Some("dl_head"));
    let dl_body = ctx.b.create_block(Some("dl_body"));
    let dl_hit = ctx.b.create_block(Some("dl_hit"));
    let dl_next = ctx.b.create_block(Some("dl_next"));
    let dl_cont = ctx.b.create_block(Some("dl_cont"));
    let dl_end = ctx.b.create_block(Some("dl_end"));

    ctx.b.branch(dl_head);

    ctx.b.switch_to_block(dl_head);
    ctx.b.loop_merge(dl_end, dl_cont, LoopControl::DontUnroll);
    ctx.b.branch(dl_body);

    ctx.b.switch_to_block(dl_body);
    let k = ctx.b.load(u32_ty, k_var, MemoryAccess::NONE, InstFlags::NONE);
    let s = ctx.b.iadd(h, k);
    let slot = ctx.b.bitwise_and(s, mask);
    let base = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(slot, c10));

    // Entry layout inside BindlessDescTable.entries (member 1, runtime array of u32):
    // `entries[base + 0..8]` = 8-dword key, `entries[base + 8]` = index, `entries[base + 9]` = kind.
    let mut matched = c_true;
    for (j, &w) in params.iter().enumerate() {
        let cj = ctx.b.const_u32(j as u32);
        let off = ctx.b.iadd(base, cj);
        let ep = ctx
            .b
            .access_chain(sb_u32_ptr, table_var, &[c1, off], InstFlags::NONE);
        let v = ctx.b.load(u32_ty, ep, MemoryAccess::NONE, InstFlags::NONE);
        let eq = ctx.b.iequal(v, w);
        matched = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(matched, eq));
    }

    ctx.b.selection_merge(dl_next, SelectionControl::None);
    ctx.b.branch_cond(matched, dl_hit, dl_next);

    // Direct early break to `%dl_end` on match (prevents phi-hoist driver miscompiles).
    ctx.b.switch_to_block(dl_hit);
    let c8 = ctx.b.const_u32(8);
    let idx_off = ctx.b.iadd(base, c8);
    let idx_p = ctx
        .b
        .access_chain(sb_u32_ptr, table_var, &[c1, idx_off], InstFlags::NONE);
    let found_idx = ctx
        .b
        .load(u32_ty, idx_p, MemoryAccess::NONE, InstFlags::NONE);
    ctx.b.store(idx_var, found_idx, MemoryAccess::NONE);
    if let Some(kv) = kind_var {
        let c9 = ctx.b.const_u32(9);
        let kind_off = ctx.b.iadd(base, c9);
        let kind_p = ctx
            .b
            .access_chain(sb_u32_ptr, table_var, &[c1, kind_off], InstFlags::NONE);
        let found_kind = ctx
            .b
            .load(u32_ty, kind_p, MemoryAccess::NONE, InstFlags::NONE);
        ctx.b.store(kv, found_kind, MemoryAccess::NONE);
    }
    ctx.b.branch(dl_end);

    ctx.b.switch_to_block(dl_next);
    ctx.b.branch(dl_cont);

    ctx.b.switch_to_block(dl_cont);
    let k_next = ctx.b.iadd(k, c1);
    ctx.b.store(k_var, k_next, MemoryAccess::NONE);
    let more = ctx.b.uless_than(k_next, c_probes);
    ctx.b.branch_cond(more, dl_head, dl_end);

    ctx.b.switch_to_block(dl_end);
    let out_idx = ctx
        .b
        .load(u32_ty, idx_var, MemoryAccess::NONE, InstFlags::NONE);
    let ret_val = if let Some(kv) = kind_var {
        let out_kind = ctx.b.load(u32_ty, kv, MemoryAccess::NONE, InstFlags::NONE);
        ctx.b.composite_construct(ret_ty, &[out_idx, out_kind])
    } else {
        out_idx
    };
    ctx.b.ret_val(ret_val);

    ctx.b.switch_to_func(saved_func);
    ctx.b.switch_to_block(saved_blk);

    ctx.abi.desc_lookup_fn = Some((fn_id, ret_ty));
    (fn_id, ret_ty)
}

/// Computes `(is_uint, is_sint)` booleans from `T#` word 1 (`FORMAT` field bits `[28:20]`)
/// using lazily-declared 512-bit `Private` format classification tables.
pub fn tsharp_int_flags(ctx: &mut LowerCtx<'_>, t1: ValueId) -> (ValueId, ValueId) {
    let (uint_var, sint_var) = ensure_int_format_mask_vars(ctx);
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let priv_u32_ptr = ctx.b.ty_ptr(StorageClass::Private, u32_ty);

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c5 = ctx.b.const_u32(5);
    let c9 = ctx.b.const_u32(9);
    let c20 = ctx.b.const_u32(20);
    let c31 = ctx.b.const_u32(31);

    let fmt = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: t1,
            offset: c20,
            count: c9,
        },
    );
    let word = ctx.b.shift_right_logical(fmt, c5);
    let bit = ctx.b.bitwise_and(fmt, c31);

    let mut test = |table_var: ValueId| -> ValueId {
        let p = ctx
            .b
            .access_chain(priv_u32_ptr, table_var, &[word], InstFlags::NONE);
        let w = ctx.b.load(u32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
        let b = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: w,
                offset: bit,
                count: c1,
            },
        );
        ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(b, c0))
    };

    let is_u = test(uint_var);
    let is_s = test(sint_var);
    (is_u, is_s)
}

fn ensure_int_format_mask_vars(ctx: &mut LowerCtx<'_>) -> (ValueId, ValueId) {
    if let Some(vars) = ctx.abi.fmt_int_mask_vars {
        return vars;
    }
    let mut uint_bits = [0u32; 16];
    let mut sint_bits = [0u32; 16];
    for code in 0..512u16 {
        if let Some(name) = gfx10_format_name(code) {
            if name.ends_with("_UINT") {
                uint_bits[(code >> 5) as usize] |= 1u32 << (code & 31);
            } else if name.ends_with("_SINT") {
                sint_bits[(code >> 5) as usize] |= 1u32 << (code & 31);
            }
        }
    }

    let u32_ty = ctx.b.ty_u32();
    let len16 = ctx.b.const_u32(16);
    let arr_ty = ctx.b.ty_array(u32_ty, len16, None);

    let u_elems: Vec<ValueId> = uint_bits.iter().map(|&w| ctx.b.const_u32(w)).collect();
    let u_init = ctx.b.const_composite(arr_ty, &u_elems);
    let (_, u_var) = ctx.b.module_mut().add_global(
        StorageClass::Private,
        arr_ty,
        VarDecorations::default(),
        Some("fmt_uint_mask".to_string()),
        Some(u_init),
    );

    let s_elems: Vec<ValueId> = sint_bits.iter().map(|&w| ctx.b.const_u32(w)).collect();
    let s_init = ctx.b.const_composite(arr_ty, &s_elems);
    let (_, s_var) = ctx.b.module_mut().add_global(
        StorageClass::Private,
        arr_ty,
        VarDecorations::default(),
        Some("fmt_sint_mask".to_string()),
        Some(s_init),
    );

    ctx.abi.fmt_int_mask_vars = Some((u_var, s_var));
    (u_var, s_var)
}

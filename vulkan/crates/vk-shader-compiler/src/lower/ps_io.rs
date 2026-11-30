//! Pixel Shader (Fragment) pre-lowering analysis, `SPI_PS_INPUT_ADDR` VGPR prologue,
//! `vm`/`col` export latches, and epilogue finalization (`EarlyFragmentTests` stripping).

use rustc_hash::{FxHashMap, FxHashSet};
use vk_rdna_decode::{
    DecodedProgram, Encoding, ExportTargetKind, Opcode, OperandKind, SpecialReg,
};
use vk_spv_ir::{
    BuiltIn, InstFlags, MemoryAccess, Op, ShaderStage, SpecializationKey, StorageClass, TypeId,
    ValueId, VarDecorations,
};

use super::LowerCtx;
pub use super::ps_io_epilogue::{emit_ps_epilogue, record_ps_mrt_export, record_ps_vm_export};
use crate::abi::ProgramMeta;
use crate::stage_link::F16_HALF_TOP;

/// Pre-lowering Fragment shader analysis results.
#[derive(Clone, Debug, Default)]
pub struct PsAnalysis {
    /// True if the PS contains any `v_interp_*` instructions.
    pub uses_interp: bool,
    /// True if the PS has any `exp ... vm` export (requires `OpIsHelperInvocationEXT` & demote).
    pub has_vm_export: bool,
    /// True if the PS has any `exp mrtz` depth export.
    pub has_depth_export: bool,
    /// Attributes read ONLY through `v_interp_mov_f32 p0` (declared `Flat`).
    pub flat_attrs: FxHashSet<u8>,
    /// Attributes requiring `PerVertexKHR` (`vec4[3]`) input declarations.
    pub per_vertex_attrs: FxHashSet<u8>,
    /// Attributes read through `*_f16` under `--f16-interp-fallback` (decoded smooth half inputs).
    pub f16_half_attrs: FxHashSet<u8>,
    /// SHADER-177 plain `v_mov_b32` copy chains rooted at hardware `v0` (I) or `v1` (J):
    /// `dst_vgpr -> (root_vgpr in {0, 1}, first_def_inst_idx)`.
    pub interp_copy_root: FxHashMap<u8, (u8, usize)>,
    /// Instructions using computed (non-hardware-`v0`/`v1`) `I`/`J` weights:
    /// `inst_idx -> (is_p1, pair_key, vgpr_i_or_j)`.
    pub computed_ij_insts: FxHashMap<usize, bool>,
    /// MRT indices (`0..8`) exported by this PS.
    pub mrt_exports: FxHashSet<u8>,
    /// True if `vm`/`col` export latches are active (when `has_vm_export` is true).
    pub uses_export_latches: bool,
}

impl PsAnalysis {
    /// Scans a decoded Fragment program to classify interpolation attributes, SHADER-177 copy
    /// chains, `PerVertexKHR` requirements, and `vm`/`col` export latches.
    pub fn analyze(
        program: &DecodedProgram,
        meta: &ProgramMeta,
        key: &SpecializationKey,
    ) -> Self {
        let mut out = Self::default();
        if key.stage != ShaderStage::Fragment {
            return out;
        }

        let mut mov_p0_attrs = FxHashSet::default();
        let mut interp_attrs = FxHashSet::default();
        let mut modified_vgprs: FxHashSet<u8> = FxHashSet::default();
        let mut exec_modified = false;

        for (idx, inst) in program.insts.iter().enumerate() {
            if matches!(
                inst.dst.kind(),
                OperandKind::SpecialReg {
                    reg: SpecialReg::Exec | SpecialReg::ExecLo | SpecialReg::ExecHi,
                    ..
                }
            ) || matches!(
                inst.dst2.kind(),
                OperandKind::SpecialReg {
                    reg: SpecialReg::Exec | SpecialReg::ExecLo | SpecialReg::ExecHi,
                    ..
                }
            ) || inst.opcode.name().contains("saveexec")
                || inst.opcode.name().starts_with("v_cmpx_")
            {
                exec_modified = true;
            }
            // Track plain `v_mov_b32 vD, vS` chains from hardware v0/v1 before overwrite.
            if inst.opcode == Opcode::VMovB32
                && let (OperandKind::Vgpr { reg: d, .. }, OperandKind::Vgpr { reg: s, .. }) =
                    (inst.dst.kind(), inst.src[0].kind())
            {
                if (s == 0 || s == 1) && !modified_vgprs.contains(&s) && !modified_vgprs.contains(&d)
                {
                    out.interp_copy_root.entry(d).or_insert((s, idx));
                } else if let Some(&(root, _)) = out.interp_copy_root.get(&s)
                    && !modified_vgprs.contains(&d)
                {
                    out.interp_copy_root.entry(d).or_insert((root, idx));
                }
            }

            if is_interp_opcode(inst.opcode) {
                out.uses_interp = true;
                if let OperandKind::Attr { attr, .. } = inst.src[0].kind() {
                    let is_f16 = matches!(
                        inst.opcode,
                        Opcode::VInterpP1llF16 | Opcode::VInterpP1lvF16 | Opcode::VInterpP2F16
                    );
                    if inst.opcode == Opcode::VInterpMovF32 {
                        let sel = match inst.src[1].kind() {
                            OperandKind::InterpParam(s) => s,
                            _ => 2,
                        };
                        if sel == 2 {
                            mov_p0_attrs.insert(attr);
                        } else {
                            // p10 / p20 deltas require PerVertexKHR.
                            out.per_vertex_attrs.insert(attr);
                            interp_attrs.insert(attr);
                        }
                    } else {
                        interp_attrs.insert(attr);
                        if is_f16 {
                            if key.f16_interp_fallback {
                                out.f16_half_attrs.insert(attr);
                            } else if !key.bary_fallback {
                                out.per_vertex_attrs.insert(attr);
                            }
                        }

                        // Check whether I/J source VGPR is unmodified v0/v1 (or plain copy).
                        let want = if matches!(
                            inst.opcode,
                            Opcode::VInterpP1F32
                                | Opcode::VInterpP1llF16
                                | Opcode::VInterpP1lvF16
                        ) {
                            0u8
                        } else {
                            1u8
                        };
                        let is_hw_ij = if let OperandKind::Vgpr { reg: s, .. } = inst.src[1].kind()
                        {
                            (s == want && !modified_vgprs.contains(&want))
                                || out
                                    .interp_copy_root
                                    .get(&s)
                                    .is_some_and(|&(r, def_i)| r == want && def_i < idx)
                        } else {
                            false
                        };
                        if !is_hw_ij {
                            out.computed_ij_insts.insert(idx, want == 0);
                            if !key.f16_interp_fallback && !key.bary_fallback {
                                out.per_vertex_attrs.insert(attr);
                            }
                        }
                    }
                }
            }

            if inst.encoding == Encoding::Exp {
                let flags = inst.mem_flags();
                if let OperandKind::ExportTarget { target, .. } = inst.dst2.kind() {
                    match ExportTargetKind::from_raw(target) {
                        ExportTargetKind::Mrt(m) => {
                            out.mrt_exports.insert(m & 7);
                            if flags.vm && exec_modified {
                                out.has_vm_export = true;
                            }
                        }
                        ExportTargetKind::Mrtz => {
                            out.has_depth_export = true;
                            if flags.vm && exec_modified {
                                out.has_vm_export = true;
                            }
                        }
                        ExportTargetKind::Null if flags.vm => {
                            out.has_vm_export = true;
                        }
                        _ => {}
                    }
                }
            }

            if let OperandKind::Vgpr { reg, dwords } = inst.dst.kind() {
                for off in 0..dwords.max(1) {
                    modified_vgprs.insert(reg.wrapping_add(off));
                }
            }
        }

        for &a in &mov_p0_attrs {
            if !interp_attrs.contains(&a) {
                out.flat_attrs.insert(a);
            }
        }
        // Honor explicit FSSM `PsInputRecord::is_flat()` & `StageLinkMap` flat hints.
        for rec in &meta.ps_inputs {
            if rec.is_flat() && !interp_attrs.contains(&rec.attr) {
                out.flat_attrs.insert(rec.attr);
            }
        }
        if let Some(link) = &meta.stage_link {
            for (&attr, entry) in &link.ps_attr_to_loc {
                if entry.flat && !interp_attrs.contains(&attr) {
                    out.flat_attrs.insert(attr);
                }
            }
        }

        out.uses_export_latches = out.has_vm_export;
        out
    }
}

/// Returns `true` if `op` is any `VINTRP` or VOP3 pixel interpolation opcode.
#[inline]
pub const fn is_interp_opcode(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::VInterpP1F32
            | Opcode::VInterpP2F32
            | Opcode::VInterpMovF32
            | Opcode::VInterpP1llF16
            | Opcode::VInterpP1lvF16
            | Opcode::VInterpP2F16
    )
}

/// Runtime Function-local state for PS `vm`/`col` export latches and interpolation caches.
#[derive(Default)]
pub struct PsRuntimeState {
    pub bary_var: Option<ValueId>,
    pub bary_nopersp_var: Option<ValueId>,
    pub front_facing_var: Option<ValueId>,
    pub sample_id_var: Option<ValueId>,
    pub layer_var: Option<ValueId>,
    pub sample_mask_var: Option<ValueId>,
    /// Declared PS input variables: `attr -> (var_id, is_per_vertex)`.
    pub attr_inputs: FxHashMap<u8, (ValueId, bool)>,
    /// Declared `--f16-interp-fallback` smooth half input variables: `(attr, half) -> var_id`.
    pub f16_half_inputs: FxHashMap<(u8, u8), ValueId>,
    /// Captured computed-I register value for `(attr, chan, high)`.
    pub computed_i_capture: FxHashMap<(u8, u8, bool), ValueId>,
    /// Export latch locals (when `PsAnalysis::uses_export_latches` is true).
    pub vm_set_var: Option<ValueId>,
    pub vm_mask_var: Option<ValueId>,
    pub col_latches: [Option<(ValueId, ValueId, ValueId, TypeId)>; 8],
    /// True if any `OpDemoteToHelperInvocation` was emitted during lowering.
    pub emitted_demote: bool,
}

/// Lazily declares and returns the barycentric input (`BuiltIn::BaryCoordKHR` or smooth `vec3`
/// fallback at `bary_fallback_loc` / `F16_HALF_TOP`).
pub fn ensure_bary_input(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.ps_state.bary_var {
        return v;
    }
    let f32_ty = ctx.b.ty_f32();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let (decos, name) = if ctx.key.bary_fallback {
        let loc = ctx
            .abi
            .meta
            .stage_link
            .as_ref()
            .and_then(|l| l.bary_fallback_loc)
            .unwrap_or(F16_HALF_TOP);
        (
            VarDecorations {
                location: Some(loc),
                ..Default::default()
            },
            "in_bary_fallback",
        )
    } else {
        (
            VarDecorations {
                builtin: Some(BuiltIn::BaryCoordKHR),
                ..Default::default()
            },
            "gl_BaryCoordEXT",
        )
    };
    let (_, v) = ctx
        .b
        .add_global(StorageClass::Input, v3f32_ty, decos, Some(name));
    ctx.ps_state.bary_var = Some(v);
    v
}

/// Lazily declares and returns the perspective or linear (`nopersp`) barycentric input,
/// applying optional `Centroid` / `Sample` decorations (single BuiltIn var per kind to satisfy
/// `VUID-StandaloneSpirv-OpEntryPoint-09658`).
fn ensure_bary_input_qualified(
    ctx: &mut LowerCtx<'_>,
    nopersp: bool,
    centroid: bool,
    sample: bool,
) -> ValueId {
    if ctx.key.bary_fallback {
        return ensure_bary_input(ctx);
    }
    let slot = if nopersp {
        ctx.ps_state.bary_nopersp_var
    } else {
        ctx.ps_state.bary_var
    };
    if let Some(v) = slot {
        return v;
    }
    let f32_ty = ctx.b.ty_f32();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let (bi, name) = if nopersp {
        (BuiltIn::BaryCoordNoPerspKHR, "gl_BaryCoordNoPerspEXT")
    } else {
        (BuiltIn::BaryCoordKHR, "gl_BaryCoordEXT")
    };
    let (_, v) = ctx.b.add_global(
        StorageClass::Input,
        v3f32_ty,
        VarDecorations {
            builtin: Some(bi),
            centroid,
            sample,
            ..Default::default()
        },
        Some(name),
    );
    if nopersp {
        ctx.ps_state.bary_nopersp_var = Some(v);
    } else {
        ctx.ps_state.bary_var = Some(v);
    }
    v
}

/// Lazily declares and returns `BuiltIn::FrontFacing`.
fn ensure_front_facing_input(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.ps_state.front_facing_var {
        return v;
    }
    let bool_ty = ctx.b.ty_bool();
    let (_, v) = ctx.b.add_global(
        StorageClass::Input,
        bool_ty,
        VarDecorations {
            builtin: Some(BuiltIn::FrontFacing),
            ..Default::default()
        },
        Some("gl_FrontFacing"),
    );
    ctx.ps_state.front_facing_var = Some(v);
    v
}

/// Lazily declares and returns `BuiltIn::SampleId` (`i32`, `Flat`).
fn ensure_sample_id_input(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.ps_state.sample_id_var {
        return v;
    }
    let i32_ty = ctx.b.ty_i32();
    let (_, v) = ctx.b.add_global(
        StorageClass::Input,
        i32_ty,
        VarDecorations {
            builtin: Some(BuiltIn::SampleId),
            flat: true,
            ..Default::default()
        },
        Some("gl_SampleID"),
    );
    ctx.ps_state.sample_id_var = Some(v);
    v
}

/// Lazily declares and returns `BuiltIn::Layer` (`i32`, `Flat`).
fn ensure_layer_input(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.ps_state.layer_var {
        return v;
    }
    let i32_ty = ctx.b.ty_i32();
    let (_, v) = ctx.b.add_global(
        StorageClass::Input,
        i32_ty,
        VarDecorations {
            builtin: Some(BuiltIn::Layer),
            flat: true,
            ..Default::default()
        },
        Some("gl_Layer"),
    );
    ctx.ps_state.layer_var = Some(v);
    v
}

/// Lazily declares and returns `BuiltIn::SampleMask` (`[u32; 1]`).
fn ensure_sample_mask_input(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.ps_state.sample_mask_var {
        return v;
    }
    let u32_ty = ctx.b.ty_u32();
    let c1 = ctx.b.const_u32(1);
    let arr_ty = ctx.b.ty_array(u32_ty, c1, None);
    let (_, v) = ctx.b.add_global(
        StorageClass::Input,
        arr_ty,
        VarDecorations {
            builtin: Some(BuiltIn::SampleMask),
            ..Default::default()
        },
        Some("gl_SampleMaskIn"),
    );
    ctx.ps_state.sample_mask_var = Some(v);
    v
}

/// Emits the Fragment shader VGPR input prologue (`SPI_PS_INPUT_ADDR` / barycentrics / `FragCoord`)
/// and initializes `vm`/`col` export latch locals when needed.
pub fn emit_ps_prologue(ctx: &mut LowerCtx<'_>) {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    if let Some(spi_addr) = ctx.abi.meta.spi_ps_input_addr {
        let mut vreg = 0u8;
        let max_v = ctx.cfg.max_vgpr;
        #[inline]
        fn push_vgpr(ctx: &mut LowerCtx<'_>, vreg: &mut u8, max_v: u16, bits: ValueId) {
            if u16::from(*vreg) < max_v {
                ctx.write_vgpr_raw(*vreg, bits);
            }
            *vreg = vreg.saturating_add(1);
        }

        // GFX10 SPI_PS_INPUT_ADDR hardware order (bits 0..=15):
        // 0: PERSP_SAMPLE (2), 1: PERSP_CENTER (2), 2: PERSP_CENTROID (2),
        // 3: PERSP_PULL_MODEL (3: I/W, J/W, 1/W),
        // 4: LINEAR_SAMPLE (2), 5: LINEAR_CENTER (2), 6: LINEAR_CENTROID (2),
        // 7: LINE_STIPPLE_TEX (1),
        // 8..11: POS_X/Y/Z/W_FLOAT (1 each), 12: FRONT_FACE (1),
        // 13: ANCILLARY (1), 14: SAMPLE_COVERAGE (1), 15: POS_FIXED_PT (1).
        let persp_sample = (spi_addr & 0x1) != 0 && (spi_addr & 0x2) == 0;
        let persp_centroid = !persp_sample && (spi_addr & 0x4) != 0 && (spi_addr & 0x2) == 0;
        let mut cached_persp: Option<(ValueId, ValueId, ValueId, ValueId)> = None;
        let mut load_persp = |ctx: &mut LowerCtx<'_>| -> (ValueId, ValueId, ValueId, ValueId) {
            if let Some(t) = cached_persp {
                return t;
            }
            let bvar = ensure_bary_input_qualified(ctx, false, persp_centroid, persp_sample);
            let bc = ctx
                .b
                .load(v3f32_ty, bvar, MemoryAccess::NONE, InstFlags::NONE);
            let bi = ctx.b.composite_extract(f32_ty, bc, &[1]);
            let bj = ctx.b.composite_extract(f32_ty, bc, &[2]);
            let ib = ctx.b.bitcast(u32_ty, bi);
            let jb = ctx.b.bitcast(u32_ty, bj);
            let t = (bi, bj, ib, jb);
            cached_persp = Some(t);
            t
        };

        // Bits 0, 1, 2: PERSP_SAMPLE, PERSP_CENTER, PERSP_CENTROID (2 VGPRs each).
        for bit in [0u32, 1, 2] {
            if ((spi_addr >> bit) & 1) != 0 {
                let (_, _, ib, jb) = load_persp(ctx);
                push_vgpr(ctx, &mut vreg, max_v, ib);
                push_vgpr(ctx, &mut vreg, max_v, jb);
            }
        }

        // Bit 3: PERSP_PULL_MODEL_ENA (3 VGPRs: I/W, J/W, 1/W).
        let mut cached_fc: Option<ValueId> = None;
        if ((spi_addr >> 3) & 1) != 0 {
            if u16::from(vreg) < max_v {
                let (bi, bj, _, _) = load_persp(ctx);
                let inv_w = if let Some(fc_var) = ctx.abi.frag_coord {
                    let fc = ctx
                        .b
                        .load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
                    cached_fc = Some(fc);
                    ctx.b.composite_extract(f32_ty, fc, &[3])
                } else {
                    ctx.b.const_f32(1.0)
                };
                let iw = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FMul(bi, inv_w));
                let jw = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FMul(bj, inv_w));
                let iw_u = ctx.b.bitcast(u32_ty, iw);
                let jw_u = ctx.b.bitcast(u32_ty, jw);
                let w_u = ctx.b.bitcast(u32_ty, inv_w);
                push_vgpr(ctx, &mut vreg, max_v, iw_u);
                push_vgpr(ctx, &mut vreg, max_v, jw_u);
                push_vgpr(ctx, &mut vreg, max_v, w_u);
            } else {
                vreg = vreg.saturating_add(3);
            }
        }

        // Bits 4, 5, 6: LINEAR_SAMPLE, LINEAR_CENTER, LINEAR_CENTROID (BaryCoordNoPerspKHR, 2 VGPRs each).
        let lin_sample = (spi_addr & (1 << 4)) != 0 && (spi_addr & (1 << 5)) == 0;
        let lin_centroid = !lin_sample && (spi_addr & (1 << 6)) != 0 && (spi_addr & (1 << 5)) == 0;
        let mut cached_lin: Option<(ValueId, ValueId)> = None;
        for bit in [4u32, 5, 6] {
            if ((spi_addr >> bit) & 1) != 0 {
                let (ib, jb) = if let Some(pair) = cached_lin {
                    pair
                } else {
                    let bvar = ensure_bary_input_qualified(ctx, true, lin_centroid, lin_sample);
                    let bc = ctx
                        .b
                        .load(v3f32_ty, bvar, MemoryAccess::NONE, InstFlags::NONE);
                    let bi = ctx.b.composite_extract(f32_ty, bc, &[1]);
                    let bj = ctx.b.composite_extract(f32_ty, bc, &[2]);
                    let pair = (ctx.b.bitcast(u32_ty, bi), ctx.b.bitcast(u32_ty, bj));
                    cached_lin = Some(pair);
                    pair
                };
                push_vgpr(ctx, &mut vreg, max_v, ib);
                push_vgpr(ctx, &mut vreg, max_v, jb);
            }
        }

        // Bit 7: LINE_STIPPLE_TEX_ENA (1 VGPR).
        if ((spi_addr >> 7) & 1) != 0 {
            let c0 = ctx.b.const_u32(0);
            push_vgpr(ctx, &mut vreg, max_v, c0);
        }

        // Bits 8..=11: FragCoord.{x,y,z,w}.
        if (spi_addr & 0x0F00) != 0
            && let Some(fc_var) = ctx.abi.frag_coord
        {
            let fc = if let Some(v) = cached_fc {
                v
            } else {
                let v = ctx
                    .b
                    .load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
                cached_fc = Some(v);
                v
            };
            for c in 0..4u32 {
                if ((spi_addr >> (8 + c)) & 1) != 0 {
                    let comp = ctx.b.composite_extract(f32_ty, fc, &[c]);
                    let bits = ctx.b.bitcast(u32_ty, comp);
                    push_vgpr(ctx, &mut vreg, max_v, bits);
                }
            }
        }

        // Bit 12: FRONT_FACE_ENA (1 VGPR).
        if ((spi_addr >> 12) & 1) != 0 {
            if u16::from(vreg) < max_v {
                let ff_var = ensure_front_facing_input(ctx);
                let ff = ctx
                    .b
                    .load(bool_ty, ff_var, MemoryAccess::NONE, InstFlags::NONE);
                let c1 = ctx.b.const_u32(1);
                let c0 = ctx.b.const_u32(0);
                let bits = ctx.b.select(ff, c1, c0);
                push_vgpr(ctx, &mut vreg, max_v, bits);
            } else {
                vreg = vreg.saturating_add(1);
            }
        }

        // Bit 13: ANCILLARY_ENA (1 VGPR: [11:8]=SampleId, [26:16]=Layer).
        if ((spi_addr >> 13) & 1) != 0 {
            if u16::from(vreg) < max_v {
                let sid_var = ensure_sample_id_input(ctx);
                let lay_var = ensure_layer_input(ctx);
                let sid_i = ctx
                    .b
                    .load(i32_ty, sid_var, MemoryAccess::NONE, InstFlags::NONE);
                let lay_i = ctx
                    .b
                    .load(i32_ty, lay_var, MemoryAccess::NONE, InstFlags::NONE);
                let sid_u = ctx.b.bitcast(u32_ty, sid_i);
                let lay_u = ctx.b.bitcast(u32_ty, lay_i);
                let m4 = ctx.b.const_u32(0xF);
                let m11 = ctx.b.const_u32(0x7FF);
                let c8 = ctx.b.const_u32(8);
                let c16 = ctx.b.const_u32(16);
                let sid_m = ctx.b.bitwise_and(sid_u, m4);
                let sid_s = ctx.b.shift_left(sid_m, c8);
                let lay_m = ctx.b.bitwise_and(lay_u, m11);
                let lay_s = ctx.b.shift_left(lay_m, c16);
                let anc = ctx.b.bitwise_or(sid_s, lay_s);
                push_vgpr(ctx, &mut vreg, max_v, anc);
            } else {
                vreg = vreg.saturating_add(1);
            }
        }

        // Bit 14: SAMPLE_COVERAGE_ENA (1 VGPR: SampleMask[0]).
        if ((spi_addr >> 14) & 1) != 0 {
            if u16::from(vreg) < max_v {
                let sm_var = ensure_sample_mask_input(ctx);
                let in_u32_ptr = ctx.b.ty_ptr(StorageClass::Input, u32_ty);
                let c0 = ctx.b.const_u32(0);
                let sm_ptr = ctx
                    .b
                    .access_chain(in_u32_ptr, sm_var, &[c0], InstFlags::NONE);
                let cov = ctx
                    .b
                    .load(u32_ty, sm_ptr, MemoryAccess::NONE, InstFlags::NONE);
                push_vgpr(ctx, &mut vreg, max_v, cov);
            } else {
                vreg = vreg.saturating_add(1);
            }
        }

        // Bit 15: POS_FIXED_PT_ENA (1 VGPR: [15:0]=u16(FragCoord.x), [31:16]=u16(FragCoord.y)).
        if ((spi_addr >> 15) & 1) != 0 {
            if u16::from(vreg) < max_v
                && let Some(fc_var) = ctx.abi.frag_coord
            {
                let fc = if let Some(v) = cached_fc {
                    v
                } else {
                    ctx.b
                        .load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE)
                };
                let fx = ctx.b.composite_extract(f32_ty, fc, &[0]);
                let fy = ctx.b.composite_extract(f32_ty, fc, &[1]);
                let ux = ctx.b.convert_f_to_u(u32_ty, fx);
                let uy = ctx.b.convert_f_to_u(u32_ty, fy);
                let m16 = ctx.b.const_u32(0xFFFF);
                let c16 = ctx.b.const_u32(16);
                let x16 = ctx.b.bitwise_and(ux, m16);
                let y16 = ctx.b.bitwise_and(uy, m16);
                let y_hi = ctx.b.shift_left(y16, c16);
                let pos_fp = ctx.b.bitwise_or(x16, y_hi);
                push_vgpr(ctx, &mut vreg, max_v, pos_fp);
            } else {
                vreg = vreg.saturating_add(1);
            }
        }
        let _ = vreg;
    } else if ctx.ps_analysis.uses_interp {
        // Synthetic PS with v_interp_* but no SPI_PS_INPUT_ADDR: v0 = I, v1 = J, v2..v5 = FragCoord.
        let bvar = ensure_bary_input(ctx);
        let bc = ctx
            .b
            .load(v3f32_ty, bvar, MemoryAccess::NONE, InstFlags::NONE);
        let bi = ctx.b.composite_extract(f32_ty, bc, &[1]);
        let bj = ctx.b.composite_extract(f32_ty, bc, &[2]);
        let ib = ctx.b.bitcast(u32_ty, bi);
        let jb = ctx.b.bitcast(u32_ty, bj);
        ctx.write_vgpr_raw(0, ib);
        if ctx.cfg.max_vgpr > 1 {
            ctx.write_vgpr_raw(1, jb);
        }
        if let Some(fc_var) = ctx.abi.frag_coord {
            let fc = ctx
                .b
                .load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
            for c in 0..4u8 {
                let dst_v = 2 + c;
                if u16::from(dst_v) < ctx.cfg.max_vgpr {
                    let comp = ctx.b.composite_extract(f32_ty, fc, &[u32::from(c)]);
                    let bits = ctx.b.bitcast(u32_ty, comp);
                    ctx.write_vgpr_raw(dst_v, bits);
                }
            }
        }
    } else if let Some(fc_var) = ctx.abi.frag_coord {
        // Legacy synthetic PS without v_interp_*: v0..v3 = FragCoord.{x,y,z,w}.
        let fc = ctx
            .b
            .load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
        for c in 0..4u8 {
            if u16::from(c) < ctx.cfg.max_vgpr {
                let comp = ctx.b.composite_extract(f32_ty, fc, &[u32::from(c)]);
                let bits = ctx.b.bitcast(u32_ty, comp);
                ctx.write_vgpr_raw(c, bits);
            }
        }
    }

    // Initialize `vm`/`col` export latches if this PS uses `vm` exports.
    if ctx.ps_analysis.uses_export_latches {
        let c_false = ctx.b.const_bool(false);
        let (_, vm_set) = ctx.b.add_local_var(bool_ty, Some("vm_set"));
        let (_, vm_mask) = ctx.b.add_local_var(bool_ty, Some("vm_mask"));
        ctx.b.store(vm_set, c_false, MemoryAccess::NONE);
        ctx.b.store(vm_mask, c_false, MemoryAccess::NONE);
        ctx.ps_state.vm_set_var = Some(vm_set);
        ctx.ps_state.vm_mask_var = Some(vm_mask);

        let mrts: Vec<u8> = {
            let mut v: Vec<u8> = ctx.ps_analysis.mrt_exports.iter().copied().collect();
            v.sort_unstable();
            v
        };
        for mrt in mrts {
            let (_, out_ty) = ctx.abi.ensure_mrt_output(&mut ctx.b, mrt);
            let (_, c_set) = ctx.b.add_local_var(bool_ty, Some(&format!("col_set_{mrt}")));
            let (_, c_mask) = ctx
                .b
                .add_local_var(bool_ty, Some(&format!("col_mask_{mrt}")));
            let (_, c_val) = ctx
                .b
                .add_local_var(out_ty, Some(&format!("col_val_{mrt}")));
            ctx.b.store(c_set, c_false, MemoryAccess::NONE);
            ctx.b.store(c_mask, c_false, MemoryAccess::NONE);
            let zero_v = ctx
                .b
                .module_mut()
                .intern_const(out_ty, vk_spv_ir::ConstValue::Null);
            ctx.b.store(c_val, zero_v, MemoryAccess::NONE);
            ctx.ps_state.col_latches[usize::from(mrt)] = Some((c_set, c_mask, c_val, out_ty));
        }
    }
}

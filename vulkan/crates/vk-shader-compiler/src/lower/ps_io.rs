//! Pixel Shader (Fragment) pre-lowering analysis, `SPI_PS_INPUT_ADDR` VGPR prologue,
//! `vm`/`col` export latches, and epilogue finalization (`EarlyFragmentTests` stripping).

use rustc_hash::{FxHashMap, FxHashSet};
use vk_rdna_decode::{
    DecodedProgram, Encoding, ExportTargetKind, Opcode, OperandKind, SpecialReg,
};
use vk_spv_ir::{
    BuiltIn, ExecutionMode, InstFlags, MemoryAccess, Op, SelectionControl, ShaderStage,
    SpecializationKey, StorageClass, TypeId, ValueId, VarDecorations,
};

use super::LowerCtx;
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
    pub front_facing_var: Option<ValueId>,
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

/// Emits the Fragment shader VGPR input prologue (`SPI_PS_INPUT_ADDR` / barycentrics / `FragCoord`)
/// and initializes `vm`/`col` export latch locals when needed.
pub fn emit_ps_prologue(ctx: &mut LowerCtx<'_>) {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let v3f32_ty = ctx.b.ty_vec(f32_ty, 3);
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    if let Some(spi_addr) = ctx.abi.meta.spi_ps_input_addr {
        let mut vreg = 0u8;
        let max_v = ctx.cfg.max_vgpr;
        let mut push_vgpr = |ctx: &mut LowerCtx<'_>, bits: ValueId| {
            if u16::from(vreg) < max_v {
                ctx.write_vgpr_raw(vreg, bits);
            }
            vreg = vreg.saturating_add(1);
        };

        // Barycentric (I, J) pairs: bits 0, 1, 2 (persp), 4, 5, 6 (linear).
        let bary_bits = [0u32, 1, 2, 4, 5, 6];
        let mut cached_ij: Option<(ValueId, ValueId)> = None;
        for bit in bary_bits {
            if ((spi_addr >> bit) & 1) != 0 {
                let (ib, jb) = if let Some(pair) = cached_ij {
                    pair
                } else {
                    let bvar = ensure_bary_input(ctx);
                    let bc = ctx
                        .b
                        .load(v3f32_ty, bvar, MemoryAccess::NONE, InstFlags::NONE);
                    let bi = ctx.b.composite_extract(f32_ty, bc, &[1]);
                    let bj = ctx.b.composite_extract(f32_ty, bc, &[2]);
                    let pair = (ctx.b.bitcast(u32_ty, bi), ctx.b.bitcast(u32_ty, bj));
                    cached_ij = Some(pair);
                    pair
                };
                push_vgpr(ctx, ib);
                push_vgpr(ctx, jb);
            }
        }

        // FragCoord.{x,y,z,w}: bits 8..=11.
        if (spi_addr & 0x0F00) != 0
            && let Some(fc_var) = ctx.abi.frag_coord
        {
            let fc = ctx
                .b
                .load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
            for c in 0..4u32 {
                if ((spi_addr >> (8 + c)) & 1) != 0 {
                    let comp = ctx.b.composite_extract(f32_ty, fc, &[c]);
                    let bits = ctx.b.bitcast(u32_ty, comp);
                    push_vgpr(ctx, bits);
                }
            }
        }

        // FrontFacing: bit 12.
        if ((spi_addr >> 12) & 1) != 0 {
            let ff_var = ensure_front_facing_input(ctx);
            let ff = ctx
                .b
                .load(bool_ty, ff_var, MemoryAccess::NONE, InstFlags::NONE);
            let c1 = ctx.b.const_u32(1);
            let c0 = ctx.b.const_u32(0);
            let bits = ctx.b.select(ff, c1, c0);
            push_vgpr(ctx, bits);
        }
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

/// Records an `exp mrtK` (with optional `vm`) into PS export latches when active.
///
/// Accumulates selectively (`col_mask |= active`, `col_val = select(active, val, old_val)`) so
/// multi-branch MRT exports never clobber sibling lanes that already exported in another branch.
pub fn record_ps_mrt_export(
    ctx: &mut LowerCtx<'_>,
    mrt: u8,
    val: ValueId,
    vm: bool,
) -> bool {
    let idx = usize::from(mrt & 7);
    let Some((c_set, c_mask, c_val, out_ty)) = ctx.ps_state.col_latches[idx] else {
        return false;
    };
    let bool_ty = ctx.b.ty_bool();
    let active = ctx.read_active();
    let c_true = ctx.b.const_bool(true);
    let old_mask = ctx
        .b
        .load(bool_ty, c_mask, MemoryAccess::NONE, InstFlags::NONE);
    let new_mask = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(old_mask, active));
    let old_val = ctx
        .b
        .load(out_ty, c_val, MemoryAccess::NONE, InstFlags::NONE);
    let new_val = ctx.b.select(active, val, old_val);
    ctx.b.store(c_set, c_true, MemoryAccess::NONE);
    ctx.b.store(c_mask, new_mask, MemoryAccess::NONE);
    ctx.b.store(c_val, new_val, MemoryAccess::NONE);
    if vm {
        record_ps_vm_export(ctx);
    }
    true
}

/// Records an `exp ... vm` latch (`vm_set = true; vm_mask |= active;`).
///
/// Defers `OpDemoteToHelperInvocation` to [`emit_ps_epilogue`] whenever `vm` latches are active so
/// sibling branches reaching their own `exp ... vm` are not prematurely killed.
pub fn record_ps_vm_export(ctx: &mut LowerCtx<'_>) {
    let active = ctx.read_active();
    let bool_ty = ctx.b.ty_bool();
    if let (Some(vm_set), Some(vm_mask)) = (ctx.ps_state.vm_set_var, ctx.ps_state.vm_mask_var) {
        let c_true = ctx.b.const_bool(true);
        let old_mask = ctx
            .b
            .load(bool_ty, vm_mask, MemoryAccess::NONE, InstFlags::NONE);
        let new_mask = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(old_mask, active));
        ctx.b.store(vm_set, c_true, MemoryAccess::NONE);
        ctx.b.store(vm_mask, new_mask, MemoryAccess::NONE);
        return;
    }
    // Defensive fallback if `record_ps_vm_export` is ever called without latches allocated.
    let inactive = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(active));
    let dem_blk = ctx.b.create_block(Some("ps_vm_demote"));
    let cont_blk = ctx.b.create_block(Some("ps_vm_cont"));
    ctx.b.selection_merge(cont_blk, SelectionControl::None);
    ctx.b.branch_cond(inactive, dem_blk, cont_blk);
    ctx.b.switch_to_block(dem_blk);
    ctx.b.demote_to_helper();
    ctx.b.branch(cont_blk);
    ctx.b.switch_to_block(cont_blk);
    ctx.ps_state.emitted_demote = true;
}

/// Flushes latched PS `vm`/`col` exports before `OpReturn` and strips `EarlyFragmentTests`
/// whenever `OpDemoteToHelperInvocation` or `ExecutionMode::DepthReplacing` was emitted.
pub fn emit_ps_epilogue(ctx: &mut LowerCtx<'_>) {
    if ctx.key.stage != ShaderStage::Fragment {
        return;
    }
    let bool_ty = ctx.b.ty_bool();

    if let (Some(vm_set), Some(vm_mask)) = (ctx.ps_state.vm_set_var, ctx.ps_state.vm_mask_var) {
        let was_set = ctx
            .b
            .load(bool_ty, vm_set, MemoryAccess::NONE, InstFlags::NONE);
        let mask_ok = ctx
            .b
            .load(bool_ty, vm_mask, MemoryAccess::NONE, InstFlags::NONE);
        let not_ok = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(mask_ok));
        let kill = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(was_set, not_ok));
        let d_blk = ctx.b.create_block(Some("ps_epi_demote"));
        let c_blk = ctx.b.create_block(Some("ps_epi_cont"));
        ctx.b.selection_merge(c_blk, SelectionControl::None);
        ctx.b.branch_cond(kill, d_blk, c_blk);
        ctx.b.switch_to_block(d_blk);
        ctx.b.demote_to_helper();
        ctx.b.branch(c_blk);
        ctx.b.switch_to_block(c_blk);
        ctx.ps_state.emitted_demote = true;
    }

    for mrt in 0..8usize {
        if let Some((c_set, c_mask, c_val, out_ty)) = ctx.ps_state.col_latches[mrt] {
            let (out_var, _) = ctx.abi.ensure_mrt_output(&mut ctx.b, mrt as u8);
            let was_set = ctx
                .b
                .load(bool_ty, c_set, MemoryAccess::NONE, InstFlags::NONE);
            let mask_ok = ctx
                .b
                .load(bool_ty, c_mask, MemoryAccess::NONE, InstFlags::NONE);
            let do_wr = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(was_set, mask_ok));
            let w_blk = ctx.b.create_block(Some("ps_epi_mrt_wr"));
            let e_blk = ctx.b.create_block(Some("ps_epi_mrt_end"));
            ctx.b.selection_merge(e_blk, SelectionControl::None);
            ctx.b.branch_cond(do_wr, w_blk, e_blk);
            ctx.b.switch_to_block(w_blk);
            let v = ctx.b.load(out_ty, c_val, MemoryAccess::NONE, InstFlags::NONE);
            ctx.b.store(out_var, v, MemoryAccess::NONE);
            ctx.b.branch(e_blk);
            ctx.b.switch_to_block(e_blk);
        }
    }

    // Strip EarlyFragmentTests cleanly on Demote or DepthReplacing.
    let has_depth = ctx.abi.frag_depth_out.is_some();
    if ctx.ps_state.emitted_demote || ctx.key.sample_mask_demote || has_depth {
        ctx.b
            .module_mut()
            .execution_modes
            .retain(|m| *m != ExecutionMode::EarlyFragmentTests);
    }
}

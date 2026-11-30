//! Pre-lowering monotone forward dataflow analysis identifying provably float-only `image_load*`
//! / `image_msaa_load` instructions (`docs/design.md:575`).
//!
//! When every reachable consumer of an image load's destination VGPRs (including transitive pure
//! `v_mov_b32` / `v_cndmask_b32` copies) is a pure IEEE float op (with at least one float
//! consumer), `emit_typed_image_read` elides the dead `uint`/`sint` runtime branches, format-mask
//! lookups, and `%itx1`/`%itx2` bindless aliases.

use rustc_hash::FxHashSet;
use vk_rdna_decode::{
    ComponentType, DecodedProgram, Encoding, ExportTargetKind, ExtMod, MachineInst, Opcode,
    Operand, OperandKind, SpecialReg,
};

use crate::abi::ProgramMeta;
use crate::cfg::CfgAnalysis;

/// Compact 256-bit VGPR set (zero heap allocation during dataflow).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct VgprSet([u64; 4]);

impl VgprSet {
    #[inline]
    fn set(&mut self, reg: u8) {
        self.0[(reg >> 6) as usize] |= 1u64 << (reg & 63);
    }

    #[inline]
    fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    fn intersects(self, other: Self) -> bool {
        ((self.0[0] & other.0[0])
            | (self.0[1] & other.0[1])
            | (self.0[2] & other.0[2])
            | (self.0[3] & other.0[3]))
            != 0
    }

    #[inline]
    fn and(self, other: Self) -> Self {
        Self([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    #[inline]
    fn or(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    #[inline]
    fn diff(self, other: Self) -> Self {
        Self([
            self.0[0] & !other.0[0],
            self.0[1] & !other.0[1],
            self.0[2] & !other.0[2],
            self.0[3] & !other.0[3],
        ])
    }

    #[inline]
    fn is_subset_of(self, other: Self) -> bool {
        self.diff(other).is_empty()
    }
}

fn op_vgprs(program: &DecodedProgram, op: Operand) -> VgprSet {
    let mut s = VgprSet::default();
    match op.kind() {
        OperandKind::Vgpr { reg, dwords } => {
            for off in 0..dwords.max(1) {
                s.set(reg.wrapping_add(off));
            }
        }
        OperandKind::NsaSlice { .. } => {
            if let Some(regs) = program.nsa_slice(op) {
                for &r in regs {
                    s.set(r);
                }
            }
        }
        _ => {}
    }
    s
}

/// Returns the set of `program.insts` indices for `image_load*`/`image_msaa_load` ops whose
/// destination VGPRs are provably consumed exclusively by float ops.
pub(crate) fn analyze_float_only_image_loads(
    program: &DecodedProgram,
    cfg: &CfgAnalysis,
    meta: &ProgramMeta,
) -> FxHashSet<usize> {
    let mut out = FxHashSet::default();
    let nb = cfg.blocks.len();
    if nb == 0 {
        return out;
    }

    // Track which MRTs are integer (UINT/SINT) so `exp mrtK` on integer targets never elides.
    let mut int_mrt_mask = 0u8;
    for &(mrt, ctype, _) in &meta.osg1_targets {
        if mrt < 8 && matches!(ctype, ComponentType::Uint | ComponentType::Sint) {
            int_mrt_mask |= 1u8 << mrt;
        }
    }

    let mut in_live: Vec<Option<VgprSet>> = vec![None; nb];
    let mut in_exec_sup: Vec<bool> = vec![false; nb];
    let mut work: Vec<usize> = Vec::with_capacity(nb);

    for (b_idx, blk) in cfg.blocks.iter().enumerate() {
        for i_idx in blk.body_range.clone() {
            let inst = &program.insts[i_idx];
            if inst.encoding != Encoding::Mimg {
                continue;
            }
            if matches!(
                inst.opcode,
                Opcode::ImageLoadPck
                    | Opcode::ImageLoadPckSgn
                    | Opcode::ImageLoadMipPck
                    | Opcode::ImageLoadMipPckSgn
            ) {
                out.insert(i_idx);
                continue;
            }
            let name = inst.opcode.name();
            if !name.starts_with("image_load") && inst.opcode != Opcode::ImageMsaaLoad {
                continue;
            }
            let OperandKind::Vgpr { reg: dst_base, .. } = inst.dst.kind() else {
                continue;
            };
            let flags = inst.mem_flags();
            if flags.tfe {
                continue;
            }
            let d16 = flags.d16;
            let eff_mask = if flags.dmask == 0 { 0x1 } else { flags.dmask & 0xF };
            let ncomp = eff_mask.count_ones() as u8;
            let nregs = if d16 { ncomp.div_ceil(2) } else { ncomp };
            if nregs == 0 {
                continue;
            }

            let mut dst_regs = VgprSet::default();
            for off in 0..nregs {
                dst_regs.set(dst_base.wrapping_add(off));
            }

            in_live.fill(None);
            work.clear();

            let mut saw_float = false;
            let mut ok = true;

            scan_block(
                program,
                cfg,
                int_mrt_mask,
                d16,
                b_idx,
                i_idx + 1,
                dst_regs,
                true,
                &mut in_live,
                &mut in_exec_sup,
                &mut work,
                &mut saw_float,
                &mut ok,
            );

            while ok {
                let Some(cb) = work.pop() else {
                    break;
                };
                if let Some(live) = in_live[cb] {
                    let exec_sup = in_exec_sup[cb];
                    scan_block(
                        program,
                        cfg,
                        int_mrt_mask,
                        d16,
                        cb,
                        cfg.blocks[cb].inst_range.start,
                        live,
                        exec_sup,
                        &mut in_live,
                        &mut in_exec_sup,
                        &mut work,
                        &mut saw_float,
                        &mut ok,
                    );
                }
            }

            if ok && saw_float {
                out.insert(i_idx);
            }
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn scan_block(
    program: &DecodedProgram,
    cfg: &CfgAnalysis,
    int_mrt_mask: u8,
    d16: bool,
    cb: usize,
    start_idx: usize,
    mut live: VgprSet,
    mut exec_sup: bool,
    in_live: &mut [Option<VgprSet>],
    in_exec_sup: &mut [bool],
    work: &mut Vec<usize>,
    saw_float: &mut bool,
    ok: &mut bool,
) {
    let mut ended = false;
    let end_idx = cfg.blocks[cb].inst_range.end;
    for idx in start_idx..end_idx {
        let u = &program.insts[idx];
        if u.opcode.is_endpgm() {
            ended = true;
            break;
        }
        if matches!(
            u.opcode,
            Opcode::VMovrelsB32
                | Opcode::VMovreldB32
                | Opcode::VMovrelsdB32
                | Opcode::VMovrelsd2B32
                | Opcode::VSwaprelB32
                | Opcode::SSwappcB64
                | Opcode::SSetpcB64
                | Opcode::SCallB64
        ) {
            *ok = false;
            return;
        }

        let r_used = live.and(vgpr_reads_of(program, u));
        let mut copied_dst = None;
        if !r_used.is_empty() {
            if is_float_consumer_of(program, u, r_used, d16, int_mrt_mask) {
                *saw_float = true;
            } else {
                copied_dst = copy_prop_dst(program, u, r_used, d16);
                if copied_dst.is_none() {
                    *ok = false;
                    return;
                }
            }
        }

        if writes_exec(u) && !is_exec_monotone_widen(u) {
            exec_sup = false;
        }

        if let Some(cd) = copied_dst {
            live.set(cd);
        } else if exec_sup {
            live = live.diff(vgpr_full_writes_of(program, u));
            if live.is_empty() {
                ended = true;
                break;
            }
        }
    }

    if *ok && !ended && !live.is_empty() {
        for &nxt in &cfg.blocks[cb].succs {
            match in_live[nxt] {
                None => {
                    in_live[nxt] = Some(live);
                    in_exec_sup[nxt] = exec_sup;
                    work.push(nxt);
                }
                Some(prev) => {
                    let merged_live = prev.or(live);
                    let merged_sup = in_exec_sup[nxt] && exec_sup;
                    if merged_live != prev || merged_sup != in_exec_sup[nxt] {
                        in_live[nxt] = Some(merged_live);
                        in_exec_sup[nxt] = merged_sup;
                        work.push(nxt);
                    }
                }
            }
        }
    }
}

fn is_partial_d16_mem_load(op: Opcode) -> bool {
    use Opcode::*;
    matches!(
        op,
        BufferLoadFormatD16X | BufferLoadFormatD16Xyz | BufferLoadFormatD16HiX
            | TbufferLoadFormatD16X | TbufferLoadFormatD16Xyz
            | GlobalLoadUbyteD16 | GlobalLoadUbyteD16Hi | GlobalLoadSbyteD16
            | GlobalLoadSbyteD16Hi | GlobalLoadShortD16 | GlobalLoadShortD16Hi
            | FlatLoadUbyteD16 | FlatLoadUbyteD16Hi | FlatLoadSbyteD16
            | FlatLoadSbyteD16Hi | FlatLoadShortD16 | FlatLoadShortD16Hi
            | BufferLoadUbyteD16 | BufferLoadUbyteD16Hi | BufferLoadSbyteD16
            | BufferLoadSbyteD16Hi | BufferLoadShortD16 | BufferLoadShortD16Hi
            | DsReadU8D16 | DsReadU8D16Hi | DsReadI8D16 | DsReadI8D16Hi
            | DsReadU16D16 | DsReadU16D16Hi
            | ScratchLoadUbyteD16 | ScratchLoadUbyteD16Hi | ScratchLoadSbyteD16
            | ScratchLoadSbyteD16Hi | ScratchLoadShortD16 | ScratchLoadShortD16Hi
    )
}

fn is_scalar_16bit_dst_valu(op: Opcode) -> bool {
    use Opcode::*;
    matches!(
        op,
        VAddF16 | VSubF16 | VSubrevF16 | VMulF16 | VMinF16 | VMaxF16
            | VFmaF16 | VFmacF16 | VMin3F16 | VMax3F16 | VMed3F16 | VFractF16
            | VFloorF16 | VCeilF16 | VTruncF16 | VRndneF16 | VSqrtF16 | VRsqF16
            | VExpF16 | VLogF16 | VRcpF16 | VSinF16 | VCosF16 | VLdexpF16
            | VCvtF16F32 | VCvtU16F16 | VCvtI16F16 | VCvtF16U16 | VCvtF16I16
            | VFrexpMantF16 | VFrexpExpI16F16 | VAddNcU16 | VSubNcU16 | VMulLoU16
            | VMinU16 | VMaxU16 | VMinI16 | VMaxI16 | VLshlrevB16 | VLshrrevB16
            | VAshrrevI16 | VSatPkU8I16 | VFmaMixloF16 | VFmaMixhiF16 | VInterpP2F16
    )
}

fn vgpr_reads_of(program: &DecodedProgram, inst: &MachineInst) -> VgprSet {
    let mut s = VgprSet::default();
    for src in inst.src {
        s = s.or(op_vgprs(program, src));
    }
    // `dst2` holds store/atomic data for MUBUF/MTBUF and store data is in `src[2]` for MIMG.
    if matches!(inst.encoding, Encoding::Mubuf | Encoding::Mtbuf) {
        s = s.or(op_vgprs(program, inst.dst2));
    }
    // Instructions that also read their `dst` VGPR (accumulate, swap, writelane, partial d16/SDWA).
    let reads_dst = is_partial_d16_mem_load(inst.opcode)
        || matches!(
            inst.opcode,
            Opcode::VFmacF32
                | Opcode::VMacF32
                | Opcode::VMacLegacyF32
                | Opcode::VFmacF16
                | Opcode::VDot2cF32F16
                | Opcode::VDot4cI32I8
                | Opcode::VSwapB32
                | Opcode::VWritelaneB32
                | Opcode::VPermlane16B32
                | Opcode::VPermlanex16B32
                | Opcode::VInterpP2F32
                | Opcode::VInterpP2F16
        )
        || matches!(
            program.ext_mod(inst),
            Some(ExtMod::Sdwa {
                dst_sel: 0..=5,
                dst_unused: 2,
                ..
            })
        )
        || inst.encoding == Encoding::Exp;
    if reads_dst {
        s = s.or(op_vgprs(program, inst.dst));
    }
    s
}

fn vgpr_full_writes_of(program: &DecodedProgram, inst: &MachineInst) -> VgprSet {
    if matches!(
        inst.encoding,
        Encoding::Exp
            | Encoding::Sop1
            | Encoding::Sop2
            | Encoding::Sopc
            | Encoding::Sopk
            | Encoding::Sopp
            | Encoding::Smem
    ) {
        return VgprSet::default();
    }
    if inst.opcode == Opcode::VWritelaneB32 {
        return VgprSet::default();
    }
    // Partial writes (SDWA sub-dword preserve, DPP masked write, d16 single-half load,
    // scalar 16-bit-dst VALU, or odd-component d16 MIMG) do not overwrite all 32 bits.
    if matches!(
        program.ext_mod(inst),
        Some(ExtMod::Sdwa { dst_sel: 0..=5, .. }) | Some(ExtMod::Dpp16 { .. })
    ) {
        return VgprSet::default();
    }
    if is_partial_d16_mem_load(inst.opcode) || is_scalar_16bit_dst_valu(inst.opcode) {
        return VgprSet::default();
    }
    if inst.encoding == Encoding::Mimg
        && inst.mem_flags().d16
        && (inst.mem_flags().dmask.count_ones() & 1) == 1
    {
        return VgprSet::default();
    }
    op_vgprs(program, inst.dst)
}

fn writes_exec(inst: &MachineInst) -> bool {
    let is_exec = |op: Operand| {
        matches!(
            op.kind(),
            OperandKind::SpecialReg {
                reg: SpecialReg::Exec | SpecialReg::ExecLo | SpecialReg::ExecHi,
                ..
            }
        )
    };
    is_exec(inst.dst)
        || inst.opcode.name().starts_with("v_cmpx_")
        || inst.opcode.name().contains("_saveexec_")
        || inst.opcode.name().contains("_wrexec_")
}

fn is_exec_monotone_widen(inst: &MachineInst) -> bool {
    let OperandKind::SpecialReg { reg: dst_reg, .. } = inst.dst.kind() else {
        return false;
    };
    if !matches!(
        dst_reg,
        SpecialReg::Exec | SpecialReg::ExecLo | SpecialReg::ExecHi
    ) {
        return false;
    }
    let matches_dst = |op: Operand| {
        matches!(
            op.kind(),
            OperandKind::SpecialReg { reg, .. } if reg == dst_reg
        )
    };
    match inst.opcode {
        Opcode::SWqmB32 | Opcode::SWqmB64 => matches_dst(inst.src[0]),
        Opcode::SOrB32 | Opcode::SOrB64 => matches_dst(inst.src[0]) || matches_dst(inst.src[1]),
        _ => false,
    }
}

fn is_float_consumer_of(
    program: &DecodedProgram,
    inst: &MachineInst,
    r_used: VgprSet,
    d16: bool,
    int_mrt_mask: u8,
) -> bool {
    let op = inst.opcode;
    let mods = inst.valu_mods();

    if inst.encoding == Encoding::Exp {
        let OperandKind::ExportTarget { target, .. } = inst.dst2.kind() else {
            return false;
        };
        let compr = inst.mem_flags().compr;
        return match ExportTargetKind::from_raw(target) {
            ExportTargetKind::Mrt(m) => {
                let is_float_mrt = ((int_mrt_mask >> m) & 1) == 0;
                is_float_mrt && (d16 == compr)
            }
            ExportTargetKind::Mrtz | ExportTargetKind::Pos(_) => !d16 && !compr,
            ExportTargetKind::Param(_)
            | ExportTargetKind::Prim
            | ExportTargetKind::Null
            | ExportTargetKind::Unknown(_) => false,
        };
    }

    if d16 {
        let pure_f16 = matches!(
            op,
            Opcode::VAddF16
                | Opcode::VSubF16
                | Opcode::VSubrevF16
                | Opcode::VMulF16
                | Opcode::VFmaF16
                | Opcode::VFmacF16
                | Opcode::VMinF16
                | Opcode::VMaxF16
                | Opcode::VMin3F16
                | Opcode::VMax3F16
                | Opcode::VMed3F16
                | Opcode::VRcpF16
                | Opcode::VRsqF16
                | Opcode::VSqrtF16
                | Opcode::VExpF16
                | Opcode::VLogF16
                | Opcode::VSinF16
                | Opcode::VCosF16
                | Opcode::VFloorF16
                | Opcode::VCeilF16
                | Opcode::VTruncF16
                | Opcode::VFractF16
                | Opcode::VRndneF16
                | Opcode::VCvtF32F16
                | Opcode::VCvtI16F16
                | Opcode::VCvtU16F16
                | Opcode::VPkAddF16
                | Opcode::VPkMulF16
                | Opcode::VPkFmaF16
                | Opcode::VPkMinF16
                | Opcode::VPkMaxF16
                | Opcode::VFrexpMantF16
                | Opcode::VFrexpExpI16F16
        );
        if pure_f16 {
            return true;
        }
        let name = op.name();
        if (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")) && name.ends_with("_f16") {
            if !name.contains("_class_") {
                return true;
            }
            let s0 = op_vgprs(program, inst.src[0]);
            let s1 = op_vgprs(program, inst.src[1]);
            return r_used.is_subset_of(s0) && !r_used.intersects(s1);
        }
        if op == Opcode::VLdexpF16 {
            let s0 = op_vgprs(program, inst.src[0]);
            let s1 = op_vgprs(program, inst.src[1]);
            return r_used.is_subset_of(s0) && !r_used.intersects(s1);
        }
        if matches!(op, Opcode::VDot2F32F16 | Opcode::VDot2cF32F16) {
            let f16_srcs = op_vgprs(program, inst.src[0]).or(op_vgprs(program, inst.src[1]));
            let acc = if op == Opcode::VDot2F32F16 {
                op_vgprs(program, inst.src[2])
            } else {
                op_vgprs(program, inst.dst)
            };
            return r_used.is_subset_of(f16_srcs) && !r_used.intersects(acc);
        }
        if matches!(
            op,
            Opcode::VFmaMixF32 | Opcode::VFmaMixloF16 | Opcode::VFmaMixhiF16
        ) {
            // Every touched source must have its `op_sel_hi` bit set (meaning f16 input).
            let mut any = false;
            for (i, &src) in inst.src.iter().take(3).enumerate() {
                let sv = op_vgprs(program, src);
                if sv.intersects(r_used) {
                    any = true;
                    if ((mods.op_sel_hi >> i) & 1) == 0 {
                        return false;
                    }
                }
            }
            return any;
        }
        if op == Opcode::VPackB32F16 && !matches!(program.ext_mod(inst), Some(ExtMod::Dpp16 { .. } | ExtMod::Dpp8 { .. })) {
            let mut any = false;
            for (i, &src) in inst.src.iter().take(2).enumerate() {
                let sv = op_vgprs(program, src);
                if sv.intersects(r_used) {
                    any = true;
                    let has_mod = (((mods.neg | mods.abs) >> i) & 1) != 0;
                    if !has_mod {
                        return false;
                    }
                }
            }
            return any;
        }
        return false;
    }

    // `!d16` (32-bit f32 consumers)
    let pure_f32 = matches!(
        op,
        Opcode::VAddF32
            | Opcode::VSubF32
            | Opcode::VSubrevF32
            | Opcode::VMulF32
            | Opcode::VMulLegacyF32
            | Opcode::VFmaF32
            | Opcode::VFmacF32
            | Opcode::VMadF32
            | Opcode::VMacF32
            | Opcode::VMadLegacyF32
            | Opcode::VFmaLegacyF32
            | Opcode::VMacLegacyF32
            | Opcode::VMadmkF32
            | Opcode::VFmamkF32
            | Opcode::VMadakF32
            | Opcode::VFmaakF32
            | Opcode::VMinF32
            | Opcode::VMaxF32
            | Opcode::VMin3F32
            | Opcode::VMax3F32
            | Opcode::VMed3F32
            | Opcode::VRcpF32
            | Opcode::VRcpIflagF32
            | Opcode::VRsqF32
            | Opcode::VSqrtF32
            | Opcode::VExpF32
            | Opcode::VLogF32
            | Opcode::VSinF32
            | Opcode::VCosF32
            | Opcode::VFloorF32
            | Opcode::VCeilF32
            | Opcode::VTruncF32
            | Opcode::VFractF32
            | Opcode::VRndneF32
            | Opcode::VCvtF16F32
            | Opcode::VCvtPkrtzF16F32
            | Opcode::VCvtI32F32
            | Opcode::VCvtU32F32
            | Opcode::VCvtF64F32
            | Opcode::VCubeidF32
            | Opcode::VCubescF32
            | Opcode::VCubetcF32
            | Opcode::VCubemaF32
            | Opcode::VDivFixupF32
            | Opcode::VDivScaleF32
            | Opcode::VDivFmasF32
            | Opcode::VFrexpMantF32
            | Opcode::VFrexpExpI32F32
    );
    if pure_f32 {
        return true;
    }
    let name = op.name();
    if (name.starts_with("v_cmp_") || name.starts_with("v_cmpx_")) && name.ends_with("_f32") {
        if !name.contains("_class_") {
            return true;
        }
        let s0 = op_vgprs(program, inst.src[0]);
        let s1 = op_vgprs(program, inst.src[1]);
        return r_used.is_subset_of(s0) && !r_used.intersects(s1);
    }
    if op == Opcode::VLdexpF32 {
        let s0 = op_vgprs(program, inst.src[0]);
        let s1 = op_vgprs(program, inst.src[1]);
        return r_used.is_subset_of(s0) && !r_used.intersects(s1);
    }
    if op == Opcode::VCvtPkU8F32 {
        let s0 = op_vgprs(program, inst.src[0]);
        let other = op_vgprs(program, inst.src[1]).or(op_vgprs(program, inst.src[2]));
        return r_used.is_subset_of(s0) && !r_used.intersects(other);
    }
    if matches!(op, Opcode::VDot2F32F16 | Opcode::VDot2cF32F16) {
        let acc = if op == Opcode::VDot2F32F16 {
            op_vgprs(program, inst.src[2])
        } else {
            op_vgprs(program, inst.dst)
        };
        let f16_srcs = op_vgprs(program, inst.src[0]).or(op_vgprs(program, inst.src[1]));
        return r_used.is_subset_of(acc) && !r_used.intersects(f16_srcs);
    }
    if matches!(
        op,
        Opcode::VFmaMixF32 | Opcode::VFmaMixloF16 | Opcode::VFmaMixhiF16
    ) {
        // Every touched source must have its `op_sel_hi` bit clear (meaning f32 input).
        let mut any = false;
        for (i, &src) in inst.src.iter().take(3).enumerate() {
            let sv = op_vgprs(program, src);
            if sv.intersects(r_used) {
                any = true;
                if ((mods.op_sel_hi >> i) & 1) != 0 {
                    return false;
                }
            }
        }
        return any;
    }
    if program.ext_mod(inst).is_none() && !mods.clamp && mods.omod == 0 {
        if op == Opcode::VMovB32 && op_vgprs(program, inst.src[0]).intersects(r_used) {
            return ((mods.neg | mods.abs) & 1) != 0;
        }
        if op == Opcode::VCndmaskB32 {
            let mut any = false;
            for (i, &src) in inst.src.iter().take(2).enumerate() {
                if op_vgprs(program, src).intersects(r_used) {
                    any = true;
                    if (((mods.neg | mods.abs) >> i) & 1) == 0 {
                        return false;
                    }
                }
            }
            return any;
        }
    }
    false
}

fn copy_prop_dst(
    program: &DecodedProgram,
    inst: &MachineInst,
    r_used: VgprSet,
    d16: bool,
) -> Option<u8> {
    if program.ext_mod(inst).is_some() {
        return None;
    }
    let OperandKind::Vgpr { reg, dwords: 1 } = inst.dst.kind() else {
        return None;
    };
    let mods = inst.valu_mods();
    if mods.clamp || mods.omod != 0 {
        return None;
    }
    match inst.opcode {
        Opcode::VMovB32 => {
            if matches!(inst.src[0].kind(), OperandKind::Vgpr { dwords: 1, .. })
                && ((mods.neg | mods.abs) & 1) == 0
            {
                Some(reg)
            } else {
                None
            }
        }
        Opcode::VCndmaskB32 => {
            if d16 {
                for (i, &src) in inst.src.iter().take(2).enumerate() {
                    if op_vgprs(program, src).intersects(r_used)
                        && (((mods.neg | mods.abs) >> i) & 1) != 0
                    {
                        return None;
                    }
                }
            }
            Some(reg)
        }
        Opcode::VPackB32F16 if d16 => Some(reg),
        _ => None,
    }
}

//! SSA register file, generic operand I/O, ValuMods, and 64-bit packing helpers for [`LowerCtx`].

use vk_rdna_decode::{
    Operand, OperandKind, SpecialReg, ValuMods, inline_const_f16_bits, inline_const_f32,
    inline_const_i32,
};
use vk_spv_ir::{ConstValue, GlslOp, InstFlags, MemoryAccess, Op, ValueDef, ValueId, WaveSize};

use super::{LowerCtx, NUM_SGPRS};
use crate::wave::{LaneMask, WaveOps};

impl LowerCtx<'_> {
    // -----------------------------------------------------------------------
    // Register File (SSA cache + Function-scope LocalVars)
    // -----------------------------------------------------------------------

    pub fn invalidate_ssa_cache(&mut self) {
        self.sgpr_ssa.clear();
        self.vgpr_ssa.clear();
        self.vcc_lo_ssa = None;
        self.vcc_hi_ssa = None;
        self.active_ssa = None;
        self.scc_ssa = None;
        self.m0_ssa = None;
        self.ssa_cache_block = None;
    }

    /// Ensures the intra-block SSA register cache belongs to the current SPIR-V block,
    /// preventing any value defined in another block from violating SSA dominance.
    #[inline]
    fn sync_ssa_cache_block(&mut self) {
        let cur = (self.b.current_func(), self.b.current_block());
        if self.ssa_cache_block != Some(cur) {
            self.invalidate_ssa_cache();
            self.ssa_cache_block = Some(cur);
        }
    }

    fn ensure_sgpr_var(&mut self, reg: u8) -> ValueId {
        let idx = usize::from(reg);
        if let Some(v) = self.sgpr_vars[idx] {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        let cur_func = self.b.current_func();
        let name = format!("s{reg}");
        let (_, v) = self
            .b
            .module_mut()
            .add_local_var(cur_func, u32_ty, Some(name), Some(c0));
        self.sgpr_vars[idx] = Some(v);
        v
    }

    fn ensure_vgpr_var(&mut self, reg: u8) -> ValueId {
        let idx = usize::from(reg);
        if let Some(v) = self.vgpr_vars[idx] {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        let cur_func = self.b.current_func();
        let name = format!("v{reg}");
        let (_, v) = self
            .b
            .module_mut()
            .add_local_var(cur_func, u32_ty, Some(name), Some(c0));
        self.vgpr_vars[idx] = Some(v);
        v
    }

    fn ensure_ttmp_var(&mut self, idx: u8) -> ValueId {
        let i = usize::from(idx & 15);
        if let Some(v) = self.ttmp_vars[i] {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let c0 = self.b.const_u32(0);
        let cur_func = self.b.current_func();
        let name = format!("ttmp{i}");
        let (_, v) = self
            .b
            .module_mut()
            .add_local_var(cur_func, u32_ty, Some(name), Some(c0));
        self.ttmp_vars[i] = Some(v);
        v
    }

    pub fn read_sgpr(&mut self, reg: u8) -> ValueId {
        if reg == 106 {
            return self.read_vcc_lo();
        }
        if reg == 107 {
            return self.read_vcc_hi();
        }
        if usize::from(reg) >= NUM_SGPRS {
            return self.b.const_u32(0);
        }
        self.sync_ssa_cache_block();
        if let Some(&v) = self.sgpr_ssa.get(&reg) {
            return v;
        }
        let var = self.ensure_sgpr_var(reg);
        let u32_ty = self.b.ty_u32();
        let v = self.b.load(u32_ty, var, MemoryAccess::NONE, InstFlags::NONE);
        self.sgpr_ssa.insert(reg, v);
        v
    }

    pub fn write_sgpr(&mut self, reg: u8, val: ValueId) {
        if reg == 106 {
            self.write_vcc_lo(val);
            return;
        }
        if reg == 107 {
            self.write_vcc_hi(val);
            return;
        }
        if usize::from(reg) >= NUM_SGPRS {
            return;
        }
        self.sync_ssa_cache_block();
        let var = self.ensure_sgpr_var(reg);
        self.b.store(var, val, MemoryAccess::NONE);
        self.sgpr_ssa.insert(reg, val);
    }

    pub fn read_vgpr(&mut self, reg: u8) -> ValueId {
        self.sync_ssa_cache_block();
        if let Some(&v) = self.vgpr_ssa.get(&reg) {
            return v;
        }
        let var = self.ensure_vgpr_var(reg);
        let u32_ty = self.b.ty_u32();
        let v = self.b.load(u32_ty, var, MemoryAccess::NONE, InstFlags::NONE);
        self.vgpr_ssa.insert(reg, v);
        v
    }

    /// Writes a VGPR unconditionally (used in entry prologue).
    pub fn write_vgpr_raw(&mut self, reg: u8, val: ValueId) {
        self.sync_ssa_cache_block();
        let var = self.ensure_vgpr_var(reg);
        self.b.store(var, val, MemoryAccess::NONE);
        self.vgpr_ssa.insert(reg, val);
    }

    /// Returns the lane's effective destination write-enable predicate (`dpp_write_en` when set,
    /// otherwise `%active` EXEC).
    pub fn effective_write_active(&mut self) -> ValueId {
        self.dpp_write_en.unwrap_or_else(|| self.read_active())
    }

    /// Writes a VGPR masked by the lane's `%active` EXEC predicate (and any active DPP16
    /// `row_mask`/`bank_mask`/`bound_ctrl:0` write-enable override).
    pub fn write_vgpr(&mut self, reg: u8, val: ValueId) {
        let active = self.effective_write_active();
        if matches!(
            self.b.module().value(active).def,
            ValueDef::Const(ConstValue::Bool(true))
        ) {
            self.write_vgpr_raw(reg, val);
            return;
        }
        let old = self.read_vgpr(reg);
        let merged = self.b.select(active, val, old);
        self.write_vgpr_raw(reg, merged);
    }

    pub fn read_vcc_lo(&mut self) -> ValueId {
        self.sync_ssa_cache_block();
        if let Some(v) = self.vcc_lo_ssa {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let v = self
            .b
            .load(u32_ty, self.vcc_lo_var, MemoryAccess::NONE, InstFlags::NONE);
        self.vcc_lo_ssa = Some(v);
        v
    }

    pub fn write_vcc_lo(&mut self, val: ValueId) {
        self.sync_ssa_cache_block();
        self.b.store(self.vcc_lo_var, val, MemoryAccess::NONE);
        self.vcc_lo_ssa = Some(val);
    }

    pub fn read_vcc_hi(&mut self) -> ValueId {
        self.sync_ssa_cache_block();
        if let Some(v) = self.vcc_hi_ssa {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let v = self
            .b
            .load(u32_ty, self.vcc_hi_var, MemoryAccess::NONE, InstFlags::NONE);
        self.vcc_hi_ssa = Some(v);
        v
    }

    pub fn write_vcc_hi(&mut self, val: ValueId) {
        self.sync_ssa_cache_block();
        self.b.store(self.vcc_hi_var, val, MemoryAccess::NONE);
        self.vcc_hi_ssa = Some(val);
    }

    pub fn read_active(&mut self) -> ValueId {
        self.sync_ssa_cache_block();
        if let Some(v) = self.active_ssa {
            return v;
        }
        let bool_ty = self.b.ty_bool();
        let v = self
            .b
            .load(bool_ty, self.active_var, MemoryAccess::NONE, InstFlags::NONE);
        self.active_ssa = Some(v);
        v
    }

    pub fn write_active(&mut self, val: ValueId) {
        self.sync_ssa_cache_block();
        self.b.store(self.active_var, val, MemoryAccess::NONE);
        self.active_ssa = Some(val);
    }

    pub fn read_scc(&mut self) -> ValueId {
        self.sync_ssa_cache_block();
        if let Some(v) = self.scc_ssa {
            return v;
        }
        let bool_ty = self.b.ty_bool();
        let v = self
            .b
            .load(bool_ty, self.scc_var, MemoryAccess::NONE, InstFlags::NONE);
        self.scc_ssa = Some(v);
        v
    }

    pub fn write_scc(&mut self, val: ValueId) {
        self.sync_ssa_cache_block();
        self.b.store(self.scc_var, val, MemoryAccess::NONE);
        self.scc_ssa = Some(val);
    }

    pub fn read_m0(&mut self) -> ValueId {
        self.sync_ssa_cache_block();
        if let Some(v) = self.m0_ssa {
            return v;
        }
        let u32_ty = self.b.ty_u32();
        let v = self
            .b
            .load(u32_ty, self.m0_var, MemoryAccess::NONE, InstFlags::NONE);
        self.m0_ssa = Some(v);
        v
    }

    pub fn write_m0(&mut self, val: ValueId) {
        self.sync_ssa_cache_block();
        self.b.store(self.m0_var, val, MemoryAccess::NONE);
        self.m0_ssa = Some(val);
    }

    // -----------------------------------------------------------------------
    // Generic Operand Read / Write Helpers
    // -----------------------------------------------------------------------

    /// Reads a 32-bit operand as `U32`.
    pub fn read_op_u32(&mut self, op: Operand) -> ValueId {
        self.read_op_u32_offset(op, 0, false)
    }

    /// Reads dword `offset` (`0` = lo, `1` = hi, ...) of a multi-dword operand as `U32`.
    pub fn read_op_u32_offset(&mut self, op: Operand, offset: u8, is_f16: bool) -> ValueId {
        match op.kind() {
            OperandKind::Sgpr { reg, .. } => self.read_sgpr(reg.wrapping_add(offset)),
            OperandKind::Vgpr { reg, .. } => self.read_vgpr(reg.wrapping_add(offset)),
            OperandKind::SpecialReg { reg, .. } => match (reg, offset) {
                (SpecialReg::VccLo, _) | (SpecialReg::Vcc, 0) => self.read_vcc_lo(),
                (SpecialReg::VccHi, _) | (SpecialReg::Vcc, 1) => self.read_vcc_hi(),
                (SpecialReg::ExecLo, _) | (SpecialReg::Exec, 0) => {
                    let active = self.read_active();
                    self.wave
                        .active_exec_mask(&mut self.b, &mut self.wave_state, active)
                        .lo
                }
                (SpecialReg::ExecHi, _) | (SpecialReg::Exec, 1) => {
                    let active = self.read_active();
                    self.wave
                        .active_exec_mask(&mut self.b, &mut self.wave_state, active)
                        .hi
                        .unwrap_or_else(|| self.b.const_u32(0))
                }
                (SpecialReg::M0, _) => self.read_m0(),
                (SpecialReg::Scc, _) => {
                    let scc = self.read_scc();
                    let c1 = self.b.const_u32(1);
                    let c0 = self.b.const_u32(0);
                    self.b.select(scc, c1, c0)
                }
                (SpecialReg::VccZ, _) => {
                    let nz = self.vcc_is_nonzero();
                    let c0 = self.b.const_u32(0);
                    let c1 = self.b.const_u32(1);
                    self.b.select(nz, c0, c1)
                }
                (SpecialReg::ExecZ, _) => {
                    let active = self.read_active();
                    let any_act = self.wave.any(&mut self.b, &mut self.wave_state, active);
                    let c0 = self.b.const_u32(0);
                    let c1 = self.b.const_u32(1);
                    self.b.select(any_act, c0, c1)
                }
                (
                    SpecialReg::Ttmp0
                    | SpecialReg::Ttmp1
                    | SpecialReg::Ttmp2
                    | SpecialReg::Ttmp3
                    | SpecialReg::Ttmp4
                    | SpecialReg::Ttmp5
                    | SpecialReg::Ttmp6
                    | SpecialReg::Ttmp7
                    | SpecialReg::Ttmp8
                    | SpecialReg::Ttmp9
                    | SpecialReg::Ttmp10
                    | SpecialReg::Ttmp11
                    | SpecialReg::Ttmp12
                    | SpecialReg::Ttmp13
                    | SpecialReg::Ttmp14
                    | SpecialReg::Ttmp15,
                    _,
                ) => {
                    let base = (reg as u8) - (SpecialReg::Ttmp0 as u8);
                    let var = self.ensure_ttmp_var(base.wrapping_add(offset));
                    let u32_ty = self.b.ty_u32();
                    self.b.load(u32_ty, var, MemoryAccess::NONE, InstFlags::NONE)
                }
                (
                    SpecialReg::SharedBase
                    | SpecialReg::SharedLimit
                    | SpecialReg::PrivateBase
                    | SpecialReg::PrivateLimit
                    | SpecialReg::PopsExitingWaveId
                    | SpecialReg::Null
                    | SpecialReg::Off,
                    _,
                ) => {
                    // Aperture base/limit registers, POPS exiting wave ID, and `null`/`off`
                    // architectural zero sources lower to 0.
                    self.b.const_u32(0)
                }
                _ => {
                    self.warn_unhandled_special_reg("read", reg, offset);
                    self.b.const_u32(0)
                }
            },
            OperandKind::InlineConst { code } => {
                if offset > 0 {
                    // Sign-extend negative integer inline constants to 64-bit hi word.
                    if let Some(iv) = inline_const_i32(code) {
                        return self.b.const_u32(if iv < 0 { u32::MAX } else { 0 });
                    }
                    return self.b.const_u32(0);
                }
                if let Some(iv) = inline_const_i32(code) {
                    self.b.const_u32(iv as u32)
                } else if is_f16 {
                    let bits = inline_const_f16_bits(code).unwrap_or(0);
                    self.b.const_u32(u32::from(bits))
                } else {
                    let bits = inline_const_f32(code).map(f32::to_bits).unwrap_or(0);
                    self.b.const_u32(bits)
                }
            }
            OperandKind::LiteralIdx { idx } => {
                if offset > 0 {
                    self.b.const_u32(0)
                } else {
                    let lit = self.program.literals.get(idx as usize).copied().unwrap_or(0);
                    self.b.const_u32(lit)
                }
            }
            OperandKind::Imm16 { .. } | OperandKind::Imm21 { .. } => {
                let iv = op.imm_i32().unwrap_or(0);
                if offset > 0 {
                    self.b.const_u32(if iv < 0 { u32::MAX } else { 0 })
                } else {
                    self.b.const_u32(iv as u32)
                }
            }
            _ => self.b.const_u32(0),
        }
    }

    /// Reads a 64-bit operand (or lane mask) as `(lo: U32, hi: U32)`.
    pub fn read_op_pair(&mut self, op: Operand) -> (ValueId, ValueId) {
        if let OperandKind::SpecialReg {
            reg: SpecialReg::Exec,
            ..
        } = op.kind()
        {
            let active = self.read_active();
            let mask = self
                .wave
                .active_exec_mask(&mut self.b, &mut self.wave_state, active);
            let hi = mask.hi.unwrap_or_else(|| self.b.const_u32(0));
            return (mask.lo, hi);
        }
        (
            self.read_op_u32_offset(op, 0, false),
            self.read_op_u32_offset(op, 1, false),
        )
    }

    /// Reads an operand as a [`LaneMask`] respecting `program_wave`.
    pub fn read_op_mask(&mut self, op: Operand) -> LaneMask {
        if let OperandKind::SpecialReg {
            reg: SpecialReg::Exec,
            ..
        } = op.kind()
        {
            let active = self.read_active();
            return self
                .wave
                .active_exec_mask(&mut self.b, &mut self.wave_state, active);
        }
        let lo = self.read_op_u32_offset(op, 0, false);
        let hi = match self.key.program_wave {
            WaveSize::Wave32 => None,
            WaveSize::Wave64 => Some(self.read_op_u32_offset(op, 1, false)),
        };
        LaneMask { lo, hi }
    }

    /// Writes a 32-bit `U32` value to a scalar or vector destination operand.
    pub fn write_op_u32(&mut self, op: Operand, val: ValueId) {
        self.write_op_u32_offset(op, 0, val);
    }

    pub fn write_op_u32_offset(&mut self, op: Operand, offset: u8, val: ValueId) {
        match op.kind() {
            OperandKind::Sgpr { reg, .. } => self.write_sgpr(reg.wrapping_add(offset), val),
            OperandKind::Vgpr { reg, .. } => self.write_vgpr(reg.wrapping_add(offset), val),
            OperandKind::SpecialReg { reg, .. } => match (reg, offset) {
                (SpecialReg::VccLo, _) | (SpecialReg::Vcc, 0) => self.write_vcc_lo(val),
                (SpecialReg::VccHi, _) | (SpecialReg::Vcc, 1) => self.write_vcc_hi(val),
                (SpecialReg::ExecLo, _) | (SpecialReg::Exec, 0) => {
                    let hi = match self.key.program_wave {
                        WaveSize::Wave32 => None,
                        WaveSize::Wave64 => {
                            let act = self.read_active();
                            self.wave
                                .active_exec_mask(&mut self.b, &mut self.wave_state, act)
                                .hi
                        }
                    };
                    let new_act =
                        self.wave
                            .exec_restore(&mut self.b, &mut self.wave_state, LaneMask { lo: val, hi });
                    self.write_active(new_act);
                }
                (SpecialReg::ExecHi, _) | (SpecialReg::Exec, 1) => {
                    let act = self.read_active();
                    let lo = self
                        .wave
                        .active_exec_mask(&mut self.b, &mut self.wave_state, act)
                        .lo;
                    let new_act = self.wave.exec_restore(
                        &mut self.b,
                        &mut self.wave_state,
                        LaneMask { lo, hi: Some(val) },
                    );
                    self.write_active(new_act);
                }
                (SpecialReg::M0, _) => self.write_m0(val),
                (
                    SpecialReg::Ttmp0
                    | SpecialReg::Ttmp1
                    | SpecialReg::Ttmp2
                    | SpecialReg::Ttmp3
                    | SpecialReg::Ttmp4
                    | SpecialReg::Ttmp5
                    | SpecialReg::Ttmp6
                    | SpecialReg::Ttmp7
                    | SpecialReg::Ttmp8
                    | SpecialReg::Ttmp9
                    | SpecialReg::Ttmp10
                    | SpecialReg::Ttmp11
                    | SpecialReg::Ttmp12
                    | SpecialReg::Ttmp13
                    | SpecialReg::Ttmp14
                    | SpecialReg::Ttmp15,
                    _,
                ) => {
                    let base = (reg as u8) - (SpecialReg::Ttmp0 as u8);
                    let var = self.ensure_ttmp_var(base.wrapping_add(offset));
                    self.b.store(var, val, MemoryAccess::NONE);
                }
                (SpecialReg::Null | SpecialReg::Off, _) => {}
                (SpecialReg::Scc, _) => {
                    self.set_scc_nz_u32(val);
                }
                _ => {
                    self.warn_unhandled_special_reg("write", reg, offset);
                }
            },
            _ => {}
        }
    }

    fn warn_unhandled_special_reg(&mut self, access: &str, reg: SpecialReg, offset: u8) {
        let msg = format!(
            "unhandled SpecialReg {access}: {reg:?} (offset {offset}); falling back to 0/no-op"
        );
        if !self.warnings.iter().any(|w| w == &msg) {
            tracing::warn!("{msg}");
            self.warnings.push(msg);
        }
    }

    /// Writes a 64-bit `(lo, hi)` pair (or [`LaneMask`]) to a destination operand.
    pub fn write_op_mask(&mut self, op: Operand, mask: LaneMask) {
        match op.kind() {
            OperandKind::SpecialReg {
                reg: SpecialReg::Exec | SpecialReg::ExecLo,
                ..
            } => {
                let new_act = self.wave.exec_restore(&mut self.b, &mut self.wave_state, mask);
                self.write_active(new_act);
            }
            _ => {
                self.write_op_u32_offset(op, 0, mask.lo);
                if let Some(hi) = mask.hi {
                    self.write_op_u32_offset(op, 1, hi);
                }
            }
        }
    }

    /// Reads an `f32` operand and applies `ValuMods` `abs` and `neg` for source slot `src_idx`.
    pub fn read_f32_mod(&mut self, op: Operand, mods: ValuMods, src_idx: u8) -> ValueId {
        let bits = self.read_op_u32(op);
        let f32_ty = self.b.ty_f32();
        let mut val = self.b.bitcast(f32_ty, bits);
        if ((mods.abs >> src_idx) & 1) != 0 {
            val = self.b.glsl(f32_ty, GlslOp::FAbs, &[val], InstFlags::NONE);
        }
        if ((mods.neg >> src_idx) & 1) != 0 {
            val = self.b.emit_val(f32_ty, InstFlags::NONE, Op::FNegate(val));
        }
        val
    }

    /// Applies `ValuMods` `omod` (`mul:2`, `mul:4`, `div:2`) and `clamp` (`[0.0, 1.0]`) to an `f32` result.
    pub fn apply_f32_out_mods(&mut self, mut val: ValueId, mods: ValuMods) -> ValueId {
        let f32_ty = self.b.ty_f32();
        match mods.omod {
            1 => {
                let c = self.b.const_f32(2.0);
                val = self.b.fmul_no_contraction(val, c);
            }
            2 => {
                let c = self.b.const_f32(4.0);
                val = self.b.fmul_no_contraction(val, c);
            }
            3 => {
                let c = self.b.const_f32(0.5);
                val = self.b.fmul_no_contraction(val, c);
            }
            _ => {}
        }
        if mods.clamp {
            let bool_ty = self.b.ty_bool();
            let c0 = self.b.const_f32(0.0);
            let c1 = self.b.const_f32(1.0);
            let is_nan = self.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(val));
            let safe = self.b.select(is_nan, c0, val);
            val = self
                .b
                .glsl(f32_ty, GlslOp::NClamp, &[safe, c0, c1], InstFlags::NO_CONTRACTION);
        }
        val
    }

    /// Bitcasts an `f32` value to `u32` and writes it to `dst` (with `omod`/`clamp`).
    pub fn write_f32_mod(&mut self, dst: Operand, val: ValueId, mods: ValuMods) {
        let modded = self.apply_f32_out_mods(val, mods);
        let u32_ty = self.b.ty_u32();
        let bits = self.b.bitcast(u32_ty, modded);
        self.write_op_u32(dst, bits);
    }

    /// Reads a 32-bit operand as `I32`.
    pub fn read_op_i32(&mut self, op: Operand) -> ValueId {
        let u = self.read_op_u32(op);
        let i32_ty = self.b.ty_i32();
        self.b.bitcast(i32_ty, u)
    }

    /// Writes an `I32` value to `dst` via `Bitcast -> U32`.
    pub fn write_op_i32(&mut self, dst: Operand, val: ValueId) {
        let u32_ty = self.b.ty_u32();
        let u = self.b.bitcast(u32_ty, val);
        self.write_op_u32(dst, u);
    }

    /// Sets SCC to `val != 0` (`u32`).
    pub fn set_scc_nz_u32(&mut self, val: ValueId) {
        let c0 = self.b.const_u32(0);
        let bool_ty = self.b.ty_bool();
        let nz = self.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(val, c0));
        self.write_scc(nz);
    }

    /// Sets SCC to `(lo | hi) != 0`.
    pub fn set_scc_nz_pair(&mut self, lo: ValueId, hi: ValueId) {
        let comb = self.b.bitwise_or(lo, hi);
        self.set_scc_nz_u32(comb);
    }

    /// Converts a `(lo: U32, hi: U32)` pair into `U64` (to be lowered later by Pass 2 `lower_addr64`).
    pub fn pack_u64(&mut self, lo: ValueId, hi: ValueId) -> ValueId {
        let u64_ty = self.b.ty_u64();
        let lo64 = self.b.emit_val(u64_ty, InstFlags::NONE, Op::UConvert(lo));
        let hi64 = self.b.emit_val(u64_ty, InstFlags::NONE, Op::UConvert(hi));
        let c32 = self.b.const_u32(32);
        let hi_sh = self
            .b
            .emit_val(u64_ty, InstFlags::NONE, Op::ShiftLeftLogical(hi64, c32));
        self.b
            .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseOr(lo64, hi_sh))
    }

    /// Sign-extends an `i32` (stored as `u32` bits) into `U64`.
    pub fn sext_u32_to_u64(&mut self, val_u32: ValueId) -> ValueId {
        let i32_ty = self.b.ty_i32();
        let i64_ty = self.b.ty_i64();
        let u64_ty = self.b.ty_u64();
        let as_i32 = self.b.bitcast(i32_ty, val_u32);
        let as_i64 = self.b.emit_val(i64_ty, InstFlags::NONE, Op::SConvert(as_i32));
        self.b.bitcast(u64_ty, as_i64)
    }

    /// Zero-extends a `u32` into `U64`.
    pub fn zext_u32_to_u64(&mut self, val_u32: ValueId) -> ValueId {
        let u64_ty = self.b.ty_u64();
        self.b.emit_val(u64_ty, InstFlags::NONE, Op::UConvert(val_u32))
    }
}

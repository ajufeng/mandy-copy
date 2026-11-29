//! Function body instruction & terminator encoding for `vk-spv-emit`.

use vk_spv_ir::{
    FuncId, ImageOperands, IrFunction, IrInst, MemoryAccess, MemorySemantics, Op, Scope,
    Terminator, ValueId,
};

use crate::constants::{emit_inst, op};
use crate::encode::{EmitError, Encoder};

impl<'a> Encoder<'a> {
    pub(crate) fn emit_terminator(
        &mut self,
        func_id: FuncId,
        term: &Terminator,
    ) -> Result<(), EmitError> {
        match term {
            Terminator::Branch(target) => {
                let t = self.spv_block(func_id, *target);
                emit_inst(&mut self.sec_funcs, op::BRANCH, &[t]);
            }
            Terminator::BranchConditional {
                cond,
                true_block,
                false_block,
            } => {
                let c = self.spv_val(*cond)?;
                let t = self.spv_block(func_id, *true_block);
                let f = self.spv_block(func_id, *false_block);
                emit_inst(&mut self.sec_funcs, op::BRANCH_CONDITIONAL, &[c, t, f]);
            }
            Terminator::Switch {
                selector,
                default,
                targets,
            } => {
                let sel = self.spv_val(*selector)?;
                let def = self.spv_block(func_id, *default);
                let mut ops = Vec::with_capacity(2 + targets.len() * 2);
                ops.push(sel);
                ops.push(def);
                for &(lit, blk) in targets {
                    ops.push(lit);
                    ops.push(self.spv_block(func_id, blk));
                }
                emit_inst(&mut self.sec_funcs, op::SWITCH, &ops);
            }
            Terminator::Return => {
                emit_inst(&mut self.sec_funcs, op::RETURN, &[]);
            }
            Terminator::ReturnValue(val) => {
                let v = self.spv_val(*val)?;
                emit_inst(&mut self.sec_funcs, op::RETURN_VALUE, &[v]);
            }
            Terminator::Kill => {
                emit_inst(&mut self.sec_funcs, op::KILL, &[]);
            }
            Terminator::Unreachable => {
                emit_inst(&mut self.sec_funcs, op::UNREACHABLE, &[]);
            }
        }
        Ok(())
    }

    fn append_mem_access(&mut self, access: MemoryAccess, ops: &mut Vec<u32>) {
        let mask = access.mask_bits();
        if mask == 0 {
            return;
        }
        ops.push(mask);
        if let Some(align) = access.aligned {
            ops.push(align);
        }
        if let Some(scope) = access.make_pointer_available {
            ops.push(self.intern_const_u32(scope.to_word()));
        }
        if let Some(scope) = access.make_pointer_visible {
            ops.push(self.intern_const_u32(scope.to_word()));
        }
    }

    fn append_image_operands(
        &mut self,
        img_ops: &ImageOperands,
        ops: &mut Vec<u32>,
    ) -> Result<(), EmitError> {
        let mask = img_ops.mask_bits();
        if mask == 0 {
            return Ok(());
        }
        ops.push(mask);
        if let Some(v) = img_ops.bias {
            ops.push(self.spv_val(v)?);
        }
        if let Some(v) = img_ops.lod {
            ops.push(self.spv_val(v)?);
        }
        if let Some((dx, dy)) = img_ops.grad {
            ops.push(self.spv_val(dx)?);
            ops.push(self.spv_val(dy)?);
        }
        if let Some(v) = img_ops.const_offset {
            ops.push(self.spv_val(v)?);
        }
        if let Some(v) = img_ops.offset {
            ops.push(self.spv_val(v)?);
        }
        if let Some(v) = img_ops.sample {
            ops.push(self.spv_val(v)?);
        }
        if let Some(v) = img_ops.min_lod {
            ops.push(self.spv_val(v)?);
        }
        if let Some(scope) = img_ops.make_texel_available {
            ops.push(self.intern_const_u32(scope.to_word()));
        }
        if let Some(scope) = img_ops.make_texel_visible {
            ops.push(self.intern_const_u32(scope.to_word()));
        }
        Ok(())
    }

    fn res_ty_and_id(&mut self, inst: &IrInst) -> Result<(u32, u32), EmitError> {
        let val = inst
            .result
            .ok_or_else(|| EmitError::Encode(format!("inst {:?} missing result", inst.id)))?;
        let rty = self.emit_type(self.module.value_ty(val))?;
        let rid = self.spv_val(val)?;
        Ok((rty, rid))
    }

    fn emit_un(&mut self, inst: &IrInst, opc: u16, a: ValueId) -> Result<(), EmitError> {
        let (rt, rid) = self.res_ty_and_id(inst)?;
        let av = self.spv_val(a)?;
        emit_inst(&mut self.sec_funcs, opc, &[rt, rid, av]);
        Ok(())
    }

    fn emit_bin(
        &mut self,
        inst: &IrInst,
        opc: u16,
        a: ValueId,
        b: ValueId,
    ) -> Result<(), EmitError> {
        let (rt, rid) = self.res_ty_and_id(inst)?;
        let av = self.spv_val(a)?;
        let bv = self.spv_val(b)?;
        emit_inst(&mut self.sec_funcs, opc, &[rt, rid, av, bv]);
        Ok(())
    }

    fn emit_atomic_rmw(
        &mut self,
        inst: &IrInst,
        opc: u16,
        ptr: ValueId,
        scope: Scope,
        sem: MemorySemantics,
        value: ValueId,
    ) -> Result<(), EmitError> {
        let (rt, rid) = self.res_ty_and_id(inst)?;
        let p = self.spv_val(ptr)?;
        let sc = self.intern_const_u32(scope.to_word());
        let sm = self.intern_const_u32(sem.bits());
        let v = self.spv_val(value)?;
        emit_inst(&mut self.sec_funcs, opc, &[rt, rid, p, sc, sm, v]);
        Ok(())
    }

    pub(crate) fn emit_inst_node(
        &mut self,
        func: &IrFunction,
        inst: &IrInst,
    ) -> Result<(), EmitError> {
        match &inst.op {
            Op::Phi(incoming) => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = Vec::with_capacity(2 + incoming.len() * 2);
                ops.push(rt);
                ops.push(rid);
                for &(val, blk) in incoming {
                    ops.push(self.spv_val(val)?);
                    ops.push(self.spv_block(func.id, blk));
                }
                emit_inst(&mut self.sec_funcs, op::PHI, &ops);
            }
            Op::Select {
                cond,
                true_val,
                false_val,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (c, t, f) = (
                    self.spv_val(*cond)?,
                    self.spv_val(*true_val)?,
                    self.spv_val(*false_val)?,
                );
                emit_inst(&mut self.sec_funcs, op::SELECT, &[rt, rid, c, t, f]);
            }
            Op::CompositeConstruct(vals) => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = Vec::with_capacity(2 + vals.len());
                ops.push(rt);
                ops.push(rid);
                for &v in vals {
                    ops.push(self.spv_val(v)?);
                }
                emit_inst(&mut self.sec_funcs, op::COMPOSITE_CONSTRUCT, &ops);
            }
            Op::CompositeExtract { composite, indices } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let c = self.spv_val(*composite)?;
                let mut ops = Vec::with_capacity(3 + indices.len());
                ops.extend_from_slice(&[rt, rid, c]);
                ops.extend_from_slice(indices);
                emit_inst(&mut self.sec_funcs, op::COMPOSITE_EXTRACT, &ops);
            }
            Op::CompositeInsert {
                object,
                composite,
                indices,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (o, c) = (self.spv_val(*object)?, self.spv_val(*composite)?);
                let mut ops = Vec::with_capacity(4 + indices.len());
                ops.extend_from_slice(&[rt, rid, o, c]);
                ops.extend_from_slice(indices);
                emit_inst(&mut self.sec_funcs, op::COMPOSITE_INSERT, &ops);
            }
            Op::VectorShuffle { v1, v2, components } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (a, b) = (self.spv_val(*v1)?, self.spv_val(*v2)?);
                let mut ops = Vec::with_capacity(4 + components.len());
                ops.extend_from_slice(&[rt, rid, a, b]);
                ops.extend_from_slice(components);
                emit_inst(&mut self.sec_funcs, op::VECTOR_SHUFFLE, &ops);
            }
            Op::VectorExtractDynamic { vec, idx } => {
                self.emit_bin(inst, op::VECTOR_EXTRACT_DYNAMIC, *vec, *idx)?;
            }
            Op::VectorInsertDynamic {
                vec,
                component,
                idx,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (v, c, i) = (
                    self.spv_val(*vec)?,
                    self.spv_val(*component)?,
                    self.spv_val(*idx)?,
                );
                emit_inst(
                    &mut self.sec_funcs,
                    op::VECTOR_INSERT_DYNAMIC,
                    &[rt, rid, v, c, i],
                );
            }

            Op::IAdd(a, b) => self.emit_bin(inst, op::I_ADD, *a, *b)?,
            Op::ISub(a, b) => self.emit_bin(inst, op::I_SUB, *a, *b)?,
            Op::IMul(a, b) => self.emit_bin(inst, op::I_MUL, *a, *b)?,
            Op::UDiv(a, b) => self.emit_bin(inst, op::U_DIV, *a, *b)?,
            Op::SDiv(a, b) => self.emit_bin(inst, op::S_DIV, *a, *b)?,
            Op::UMod(a, b) => self.emit_bin(inst, op::U_MOD, *a, *b)?,
            Op::SMod(a, b) => self.emit_bin(inst, op::S_MOD, *a, *b)?,
            Op::SRem(a, b) => self.emit_bin(inst, op::S_REM, *a, *b)?,
            Op::SNegate(a) => self.emit_un(inst, op::S_NEGATE, *a)?,
            Op::IAddCarry(a, b) => self.emit_bin(inst, op::I_ADD_CARRY, *a, *b)?,
            Op::ISubBorrow(a, b) => self.emit_bin(inst, op::I_SUB_BORROW, *a, *b)?,
            Op::BitwiseAnd(a, b) => self.emit_bin(inst, op::BITWISE_AND, *a, *b)?,
            Op::BitwiseOr(a, b) => self.emit_bin(inst, op::BITWISE_OR, *a, *b)?,
            Op::BitwiseXor(a, b) => self.emit_bin(inst, op::BITWISE_XOR, *a, *b)?,
            Op::Not(a) => self.emit_un(inst, op::NOT, *a)?,
            Op::ShiftLeftLogical(a, b) => self.emit_bin(inst, op::SHIFT_LEFT_LOGICAL, *a, *b)?,
            Op::ShiftRightLogical(a, b) => self.emit_bin(inst, op::SHIFT_RIGHT_LOGICAL, *a, *b)?,
            Op::ShiftRightArithmetic(a, b) => {
                self.emit_bin(inst, op::SHIFT_RIGHT_ARITHMETIC, *a, *b)?;
            }
            Op::BitFieldUExtract {
                base,
                offset,
                count,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (b, o, c) = (
                    self.spv_val(*base)?,
                    self.spv_val(*offset)?,
                    self.spv_val(*count)?,
                );
                emit_inst(
                    &mut self.sec_funcs,
                    op::BIT_FIELD_U_EXTRACT,
                    &[rt, rid, b, o, c],
                );
            }
            Op::BitFieldSExtract {
                base,
                offset,
                count,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (b, o, c) = (
                    self.spv_val(*base)?,
                    self.spv_val(*offset)?,
                    self.spv_val(*count)?,
                );
                emit_inst(
                    &mut self.sec_funcs,
                    op::BIT_FIELD_S_EXTRACT,
                    &[rt, rid, b, o, c],
                );
            }
            Op::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (b, ins, o, c) = (
                    self.spv_val(*base)?,
                    self.spv_val(*insert)?,
                    self.spv_val(*offset)?,
                    self.spv_val(*count)?,
                );
                emit_inst(
                    &mut self.sec_funcs,
                    op::BIT_FIELD_INSERT,
                    &[rt, rid, b, ins, o, c],
                );
            }
            Op::BitCount(a) => self.emit_un(inst, op::BIT_COUNT, *a)?,
            Op::BitReverse(a) => self.emit_un(inst, op::BIT_REVERSE, *a)?,
            Op::LogicalEqual(a, b) => self.emit_bin(inst, op::LOGICAL_EQUAL, *a, *b)?,
            Op::LogicalNotEqual(a, b) => self.emit_bin(inst, op::LOGICAL_NOT_EQUAL, *a, *b)?,
            Op::LogicalOr(a, b) => self.emit_bin(inst, op::LOGICAL_OR, *a, *b)?,
            Op::LogicalAnd(a, b) => self.emit_bin(inst, op::LOGICAL_AND, *a, *b)?,
            Op::LogicalNot(a) => self.emit_un(inst, op::LOGICAL_NOT, *a)?,
            Op::IEqual(a, b) => self.emit_bin(inst, op::I_EQUAL, *a, *b)?,
            Op::INotEqual(a, b) => self.emit_bin(inst, op::I_NOT_EQUAL, *a, *b)?,
            Op::ULessThan(a, b) => self.emit_bin(inst, op::U_LESS_THAN, *a, *b)?,
            Op::ULessThanEqual(a, b) => self.emit_bin(inst, op::U_LESS_THAN_EQUAL, *a, *b)?,
            Op::UGreaterThan(a, b) => self.emit_bin(inst, op::U_GREATER_THAN, *a, *b)?,
            Op::UGreaterThanEqual(a, b) => self.emit_bin(inst, op::U_GREATER_THAN_EQUAL, *a, *b)?,
            Op::SLessThan(a, b) => self.emit_bin(inst, op::S_LESS_THAN, *a, *b)?,
            Op::SLessThanEqual(a, b) => self.emit_bin(inst, op::S_LESS_THAN_EQUAL, *a, *b)?,
            Op::SGreaterThan(a, b) => self.emit_bin(inst, op::S_GREATER_THAN, *a, *b)?,
            Op::SGreaterThanEqual(a, b) => self.emit_bin(inst, op::S_GREATER_THAN_EQUAL, *a, *b)?,

            Op::FAdd(a, b) => self.emit_bin(inst, op::F_ADD, *a, *b)?,
            Op::FSub(a, b) => self.emit_bin(inst, op::F_SUB, *a, *b)?,
            Op::FMul(a, b) => self.emit_bin(inst, op::F_MUL, *a, *b)?,
            Op::FDiv(a, b) => self.emit_bin(inst, op::F_DIV, *a, *b)?,
            Op::FRem(a, b) => self.emit_bin(inst, op::F_REM, *a, *b)?,
            Op::FNegate(a) => self.emit_un(inst, op::F_NEGATE, *a)?,
            Op::FOrdEqual(a, b) => self.emit_bin(inst, op::F_ORD_EQUAL, *a, *b)?,
            Op::FOrdNotEqual(a, b) => self.emit_bin(inst, op::F_ORD_NOT_EQUAL, *a, *b)?,
            Op::FUnordNotEqual(a, b) => self.emit_bin(inst, op::F_UNORD_NOT_EQUAL, *a, *b)?,
            Op::FOrdLessThan(a, b) => self.emit_bin(inst, op::F_ORD_LESS_THAN, *a, *b)?,
            Op::FUnordLessThan(a, b) => self.emit_bin(inst, op::F_UNORD_LESS_THAN, *a, *b)?,
            Op::FOrdLessThanEqual(a, b) => self.emit_bin(inst, op::F_ORD_LESS_THAN_EQUAL, *a, *b)?,
            Op::FOrdGreaterThan(a, b) => self.emit_bin(inst, op::F_ORD_GREATER_THAN, *a, *b)?,
            Op::FUnordGreaterThan(a, b) => self.emit_bin(inst, op::F_UNORD_GREATER_THAN, *a, *b)?,
            Op::FOrdGreaterThanEqual(a, b) => {
                self.emit_bin(inst, op::F_ORD_GREATER_THAN_EQUAL, *a, *b)?;
            }
            Op::IsNan(a) => self.emit_un(inst, op::IS_NAN, *a)?,
            Op::IsInf(a) => self.emit_un(inst, op::IS_INF, *a)?,

            Op::Bitcast(a) => self.emit_un(inst, op::BITCAST, *a)?,
            Op::ConvertFToU(a) => self.emit_un(inst, op::CONVERT_F_TO_U, *a)?,
            Op::ConvertFToS(a) => self.emit_un(inst, op::CONVERT_F_TO_S, *a)?,
            Op::ConvertUToF(a) => self.emit_un(inst, op::CONVERT_U_TO_F, *a)?,
            Op::ConvertSToF(a) => self.emit_un(inst, op::CONVERT_S_TO_F, *a)?,
            Op::UConvert(a) => self.emit_un(inst, op::U_CONVERT, *a)?,
            Op::SConvert(a) => self.emit_un(inst, op::S_CONVERT, *a)?,
            Op::FConvert(a) => self.emit_un(inst, op::F_CONVERT, *a)?,
            Op::ConvertUToPtr(a) => self.emit_un(inst, op::CONVERT_U_TO_PTR, *a)?,
            Op::ConvertPtrToU(a) => self.emit_un(inst, op::CONVERT_PTR_TO_U, *a)?,

            Op::GlslExt { op: glsl_op, args } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let ext_id = self
                    .glsl_ext_id
                    .ok_or_else(|| EmitError::Encode("GLSL.std.450 not imported".to_string()))?;
                let mut ops = Vec::with_capacity(4 + args.len());
                ops.extend_from_slice(&[rt, rid, ext_id, glsl_op.to_word()]);
                for &a in args {
                    ops.push(self.spv_val(a)?);
                }
                emit_inst(&mut self.sec_funcs, op::EXT_INST, &ops);
            }

            Op::AccessChain { base, indices } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let b = self.spv_val(*base)?;
                let mut ops = Vec::with_capacity(3 + indices.len());
                ops.extend_from_slice(&[rt, rid, b]);
                for &i in indices {
                    ops.push(self.spv_val(i)?);
                }
                emit_inst(&mut self.sec_funcs, op::ACCESS_CHAIN, &ops);
            }
            Op::PtrAccessChain {
                base,
                element,
                indices,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (b, e) = (self.spv_val(*base)?, self.spv_val(*element)?);
                let mut ops = Vec::with_capacity(4 + indices.len());
                ops.extend_from_slice(&[rt, rid, b, e]);
                for &i in indices {
                    ops.push(self.spv_val(i)?);
                }
                emit_inst(&mut self.sec_funcs, op::PTR_ACCESS_CHAIN, &ops);
            }
            Op::Load { ptr, access } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let p = self.spv_val(*ptr)?;
                let mut ops = vec![rt, rid, p];
                self.append_mem_access(*access, &mut ops);
                emit_inst(&mut self.sec_funcs, op::LOAD, &ops);
            }
            Op::Store { ptr, value, access } => {
                let (p, v) = (self.spv_val(*ptr)?, self.spv_val(*value)?);
                let mut ops = vec![p, v];
                self.append_mem_access(*access, &mut ops);
                emit_inst(&mut self.sec_funcs, op::STORE, &ops);
            }

            Op::AtomicLoad {
                ptr,
                scope,
                semantics,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let p = self.spv_val(*ptr)?;
                let sc = self.intern_const_u32(scope.to_word());
                let sm = self.intern_const_u32(semantics.bits());
                emit_inst(&mut self.sec_funcs, op::ATOMIC_LOAD, &[rt, rid, p, sc, sm]);
            }
            Op::AtomicStore {
                ptr,
                scope,
                semantics,
                value,
            } => {
                let (p, v) = (self.spv_val(*ptr)?, self.spv_val(*value)?);
                let sc = self.intern_const_u32(scope.to_word());
                let sm = self.intern_const_u32(semantics.bits());
                emit_inst(&mut self.sec_funcs, op::ATOMIC_STORE, &[p, sc, sm, v]);
            }
            Op::AtomicExchange {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_EXCHANGE, *ptr, *scope, *semantics, *value)?,
            Op::AtomicCompareExchange {
                ptr,
                scope,
                equal_sem,
                unequal_sem,
                value,
                comparator,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (p, v, cmp) = (
                    self.spv_val(*ptr)?,
                    self.spv_val(*value)?,
                    self.spv_val(*comparator)?,
                );
                let sc = self.intern_const_u32(scope.to_word());
                let eq = self.intern_const_u32(equal_sem.bits());
                let uneq = self.intern_const_u32(unequal_sem.bits());
                emit_inst(
                    &mut self.sec_funcs,
                    op::ATOMIC_COMPARE_EXCHANGE,
                    &[rt, rid, p, sc, eq, uneq, v, cmp],
                );
            }
            Op::AtomicIAdd {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_I_ADD, *ptr, *scope, *semantics, *value)?,
            Op::AtomicISub {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_I_SUB, *ptr, *scope, *semantics, *value)?,
            Op::AtomicSMin {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_S_MIN, *ptr, *scope, *semantics, *value)?,
            Op::AtomicUMin {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_U_MIN, *ptr, *scope, *semantics, *value)?,
            Op::AtomicSMax {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_S_MAX, *ptr, *scope, *semantics, *value)?,
            Op::AtomicUMax {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_U_MAX, *ptr, *scope, *semantics, *value)?,
            Op::AtomicAnd {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_AND, *ptr, *scope, *semantics, *value)?,
            Op::AtomicOr {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_OR, *ptr, *scope, *semantics, *value)?,
            Op::AtomicXor {
                ptr,
                scope,
                semantics,
                value,
            } => self.emit_atomic_rmw(inst, op::ATOMIC_XOR, *ptr, *scope, *semantics, *value)?,

            Op::ControlBarrier {
                exec_scope,
                mem_scope,
                semantics,
            } => {
                let ex = self.intern_const_u32(exec_scope.to_word());
                let mem = self.intern_const_u32(mem_scope.to_word());
                let sem = self.intern_const_u32(semantics.bits());
                emit_inst(&mut self.sec_funcs, op::CONTROL_BARRIER, &[ex, mem, sem]);
            }
            Op::MemoryBarrier {
                mem_scope,
                semantics,
            } => {
                let mem = self.intern_const_u32(mem_scope.to_word());
                let sem = self.intern_const_u32(semantics.bits());
                emit_inst(&mut self.sec_funcs, op::MEMORY_BARRIER, &[mem, sem]);
            }

            Op::GroupNonUniformElect { scope } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                emit_inst(&mut self.sec_funcs, op::GROUP_NON_UNIFORM_ELECT, &[rt, rid, sc]);
            }
            Op::GroupNonUniformAll { scope, pred } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let p = self.spv_val(*pred)?;
                emit_inst(&mut self.sec_funcs, op::GROUP_NON_UNIFORM_ALL, &[rt, rid, sc, p]);
            }
            Op::GroupNonUniformAny { scope, pred } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let p = self.spv_val(*pred)?;
                emit_inst(&mut self.sec_funcs, op::GROUP_NON_UNIFORM_ANY, &[rt, rid, sc, p]);
            }
            Op::GroupNonUniformBallot { scope, pred } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let p = self.spv_val(*pred)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BALLOT,
                    &[rt, rid, sc, p],
                );
            }
            Op::GroupNonUniformBallotBitCount {
                scope,
                op: gop,
                value,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    &[rt, rid, sc, gop.to_word(), v],
                );
            }
            Op::GroupNonUniformBallotFindLSB { scope, value } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
                    &[rt, rid, sc, v],
                );
            }
            Op::GroupNonUniformBroadcastFirst { scope, value } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    &[rt, rid, sc, v],
                );
            }
            Op::GroupNonUniformBroadcast { scope, value, id } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, idx) = (self.spv_val(*value)?, self.spv_val(*id)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BROADCAST,
                    &[rt, rid, sc, v, idx],
                );
            }
            Op::GroupNonUniformShuffle { scope, value, id } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, idx) = (self.spv_val(*value)?, self.spv_val(*id)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_SHUFFLE,
                    &[rt, rid, sc, v, idx],
                );
            }
            Op::GroupNonUniformQuadBroadcast {
                scope,
                value,
                index,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, idx) = (self.spv_val(*value)?, self.spv_val(*index)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[rt, rid, sc, v, idx],
                );
            }
            Op::GroupNonUniformQuadSwap {
                scope,
                value,
                direction,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, dir) = (self.spv_val(*value)?, self.spv_val(*direction)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[rt, rid, sc, v, dir],
                );
            }
            Op::GroupNonUniformIAdd {
                scope,
                op: gop,
                value,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_I_ADD,
                    &[rt, rid, sc, gop.to_word(), v],
                );
            }
            Op::GroupNonUniformFAdd {
                scope,
                op: gop,
                value,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_F_ADD,
                    &[rt, rid, sc, gop.to_word(), v],
                );
            }

            Op::DemoteToHelperInvocation => {
                emit_inst(&mut self.sec_funcs, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            Op::IsHelperInvocationEXT => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::IS_HELPER_INVOCATION_EXT,
                    &[rt, rid],
                );
            }

            Op::SampledImage { image, sampler } => {
                self.emit_bin(inst, op::SAMPLED_IMAGE, *image, *sampler)?;
            }
            Op::ImageSampleImplicitLod {
                sampled_image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*sampled_image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_SAMPLE_IMPLICIT_LOD, &ops);
            }
            Op::ImageSampleExplicitLod {
                sampled_image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*sampled_image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_SAMPLE_EXPLICIT_LOD, &ops);
            }
            Op::ImageSampleDrefImplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*dref)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                    &ops,
                );
            }
            Op::ImageSampleDrefExplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*dref)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                    &ops,
                );
            }
            Op::ImageFetch {
                image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_FETCH, &ops);
            }
            Op::ImageRead {
                image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_READ, &ops);
            }
            Op::ImageWrite {
                image,
                coord,
                texel,
                operands,
            } => {
                let mut ops = vec![
                    self.spv_val(*image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*texel)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_WRITE, &ops);
            }
            Op::ImageTexelPointer {
                image_ptr,
                coord,
                sample,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (ip, c, s) = (
                    self.spv_val(*image_ptr)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*sample)?,
                );
                emit_inst(
                    &mut self.sec_funcs,
                    op::IMAGE_TEXEL_POINTER,
                    &[rt, rid, ip, c, s],
                );
            }
            Op::ImageQuerySizeLod { image, lod } => {
                self.emit_bin(inst, op::IMAGE_QUERY_SIZE_LOD, *image, *lod)?;
            }
            Op::ImageQuerySize { image } => self.emit_un(inst, op::IMAGE_QUERY_SIZE, *image)?,
            Op::ImageQueryLevels { image } => self.emit_un(inst, op::IMAGE_QUERY_LEVELS, *image)?,
            Op::ImageQueryLod {
                sampled_image,
                coord,
            } => self.emit_bin(inst, op::IMAGE_QUERY_LOD, *sampled_image, *coord)?,
            Op::ImageGather {
                sampled_image,
                coord,
                component,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*component)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_GATHER, &ops);
            }
            Op::ImageDrefGather {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*dref)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_DREF_GATHER, &ops);
            }

            Op::SetMeshOutputsEXT {
                vertex_count,
                primitive_count,
            } => {
                let (vc, pc) = (self.spv_val(*vertex_count)?, self.spv_val(*primitive_count)?);
                emit_inst(&mut self.sec_funcs, op::SET_MESH_OUTPUTS_EXT, &[vc, pc]);
            }
            Op::EmitVertex => emit_inst(&mut self.sec_funcs, op::EMIT_VERTEX, &[]),
            Op::EndPrimitive => emit_inst(&mut self.sec_funcs, op::END_PRIMITIVE, &[]),

            Op::FunctionCall { func: callee, args } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let cf = self.func_ids[callee.index()];
                let mut ops = Vec::with_capacity(3 + args.len());
                ops.extend_from_slice(&[rt, rid, cf]);
                for &a in args {
                    ops.push(self.spv_val(a)?);
                }
                emit_inst(&mut self.sec_funcs, op::FUNCTION_CALL, &ops);
            }
            Op::SDot {
                a,
                b,
                packed_format,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (av, bv) = (self.spv_val(*a)?, self.spv_val(*b)?);
                if let Some(fmt) = packed_format {
                    emit_inst(&mut self.sec_funcs, op::S_DOT, &[rt, rid, av, bv, *fmt]);
                } else {
                    emit_inst(&mut self.sec_funcs, op::S_DOT, &[rt, rid, av, bv]);
                }
            }
            Op::UDot {
                a,
                b,
                packed_format,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (av, bv) = (self.spv_val(*a)?, self.spv_val(*b)?);
                if let Some(fmt) = packed_format {
                    emit_inst(&mut self.sec_funcs, op::U_DOT, &[rt, rid, av, bv, *fmt]);
                } else {
                    emit_inst(&mut self.sec_funcs, op::U_DOT, &[rt, rid, av, bv]);
                }
            }
            Op::FmaKHR { a, b, c } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (av, bv, cv) = (self.spv_val(*a)?, self.spv_val(*b)?, self.spv_val(*c)?);
                emit_inst(&mut self.sec_funcs, op::FMA_KHR, &[rt, rid, av, bv, cv]);
            }
            Op::ReadClockKHR { scope } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                emit_inst(&mut self.sec_funcs, op::READ_CLOCK_KHR, &[rt, rid, sc]);
            }
        }
        Ok(())
    }
}

//! Ergonomic cursor-based builder for constructing typed SSA [`IrModule`]s.

use smallvec::SmallVec;

use crate::caps::{ShaderStage, SpirvVersion, WaveLoweringMode};
use crate::ir::{
    ConstValue, InstFlags, IrModule, MergeInfo, Op, SpecConstDefault, Terminator, VarDecorations,
};
use crate::types::{
    AddressingModel, BlockId, ExecutionMode, FuncId, GlslOp, ImageOperands,
    ImageType, InstId, IrType, LoopControl, MemoryAccess, MemoryModel, MemorySemantics, Scope,
    SelectionControl, StorageClass, StructMember, StructType, TypeId, ValueId, VarId,
};

/// Cursor-based SSA IR builder owning an [`IrModule`].
pub struct IrBuilder {
    module: IrModule,
    cur_func: FuncId,
    cur_block: BlockId,
}

impl IrBuilder {
    /// Creates a new builder positioned at the entry block of the module's entry function.
    pub fn new(stage: ShaderStage, entry_name: impl Into<String>) -> Self {
        let module = IrModule::new(stage, entry_name);
        let entry_func = module.entry_func;
        Self {
            module,
            cur_func: entry_func,
            cur_block: BlockId(0),
        }
    }

    #[inline]
    pub fn module(&self) -> &IrModule {
        &self.module
    }

    #[inline]
    pub fn module_mut(&mut self) -> &mut IrModule {
        &mut self.module
    }

    #[inline]
    pub fn finish(self) -> IrModule {
        self.module
    }

    #[inline]
    pub fn current_func(&self) -> FuncId {
        self.cur_func
    }

    #[inline]
    pub fn current_block(&self) -> BlockId {
        self.cur_block
    }

    pub fn set_spirv_version(&mut self, ver: SpirvVersion) {
        self.module.spirv_version = ver;
    }

    pub fn set_memory_model(&mut self, addressing: AddressingModel, memory: MemoryModel) {
        self.module.addressing_model = addressing;
        self.module.memory_model = memory;
    }

    pub fn set_wave_lowering_mode(&mut self, mode: WaveLoweringMode) {
        self.module.wave_lowering_mode = mode;
    }

    pub fn add_execution_mode(&mut self, mode: ExecutionMode) {
        if !self.module.execution_modes.contains(&mode) {
            self.module.execution_modes.push(mode);
        }
    }

    // -----------------------------------------------------------------------
    // Types
    // -----------------------------------------------------------------------

    pub fn ty_void(&mut self) -> TypeId {
        self.module.intern_type(IrType::Void)
    }

    pub fn ty_bool(&mut self) -> TypeId {
        self.module.intern_type(IrType::Bool)
    }

    pub fn ty_i8(&mut self) -> TypeId {
        self.module.intern_type(IrType::I8)
    }

    pub fn ty_u8(&mut self) -> TypeId {
        self.module.intern_type(IrType::U8)
    }

    pub fn ty_i16(&mut self) -> TypeId {
        self.module.intern_type(IrType::I16)
    }

    pub fn ty_u16(&mut self) -> TypeId {
        self.module.intern_type(IrType::U16)
    }

    pub fn ty_i32(&mut self) -> TypeId {
        self.module.intern_type(IrType::I32)
    }

    pub fn ty_u32(&mut self) -> TypeId {
        self.module.intern_type(IrType::U32)
    }

    pub fn ty_i64(&mut self) -> TypeId {
        self.module.intern_type(IrType::I64)
    }

    pub fn ty_u64(&mut self) -> TypeId {
        self.module.intern_type(IrType::U64)
    }

    pub fn ty_f16(&mut self) -> TypeId {
        self.module.intern_type(IrType::F16)
    }

    pub fn ty_f32(&mut self) -> TypeId {
        self.module.intern_type(IrType::F32)
    }

    pub fn ty_f64(&mut self) -> TypeId {
        self.module.intern_type(IrType::F64)
    }

    pub fn ty_vec(&mut self, elem: TypeId, len: u8) -> TypeId {
        debug_assert!((2..=4).contains(&len));
        self.module.intern_type(IrType::Vec { elem, len })
    }

    pub fn ty_array(&mut self, elem: TypeId, len: ValueId, stride: Option<u32>) -> TypeId {
        self.module
            .intern_type(IrType::Array { elem, len, stride })
    }

    pub fn ty_runtime_array(&mut self, elem: TypeId, stride: Option<u32>) -> TypeId {
        self.module
            .intern_type(IrType::RuntimeArray { elem, stride })
    }

    pub fn ty_struct(
        &mut self,
        name: Option<&str>,
        members: Vec<StructMember>,
        is_block: bool,
    ) -> TypeId {
        self.module.add_struct_type(StructType {
            name: name.map(ToOwned::to_owned),
            members: members.into(),
            is_block,
        })
    }

    pub fn ty_ptr(&mut self, storage_class: StorageClass, pointee: TypeId) -> TypeId {
        self.module.intern_type(IrType::Pointer {
            storage_class,
            pointee,
            stride: None,
        })
    }

    pub fn ty_ptr_stride(
        &mut self,
        storage_class: StorageClass,
        pointee: TypeId,
        stride: u32,
    ) -> TypeId {
        self.module.intern_type(IrType::Pointer {
            storage_class,
            pointee,
            stride: Some(stride),
        })
    }

    pub fn ty_image(&mut self, desc: ImageType) -> TypeId {
        self.module.intern_type(IrType::Image(desc))
    }

    pub fn ty_sampler(&mut self) -> TypeId {
        self.module.intern_type(IrType::Sampler)
    }

    pub fn ty_sampled_image(&mut self, image: TypeId) -> TypeId {
        self.module.intern_type(IrType::SampledImage { image })
    }

    // -----------------------------------------------------------------------
    // Constants & Specialization Constants
    // -----------------------------------------------------------------------

    pub fn const_bool(&mut self, v: bool) -> ValueId {
        let ty = self.ty_bool();
        self.module.intern_const(ty, ConstValue::Bool(v))
    }

    pub fn const_i8(&mut self, v: i8) -> ValueId {
        let ty = self.ty_i8();
        self.module.intern_const(ty, ConstValue::Int(v as u8 as u64))
    }

    pub fn const_u8(&mut self, v: u8) -> ValueId {
        let ty = self.ty_u8();
        self.module.intern_const(ty, ConstValue::Int(v as u64))
    }

    pub fn const_i16(&mut self, v: i16) -> ValueId {
        let ty = self.ty_i16();
        self.module
            .intern_const(ty, ConstValue::Int(v as u16 as u64))
    }

    pub fn const_u16(&mut self, v: u16) -> ValueId {
        let ty = self.ty_u16();
        self.module.intern_const(ty, ConstValue::Int(v as u64))
    }

    pub fn const_f16_bits(&mut self, bits: u16) -> ValueId {
        let ty = self.ty_f16();
        self.module
            .intern_const(ty, ConstValue::Float(bits as u64))
    }

    pub fn const_u32(&mut self, v: u32) -> ValueId {
        let ty = self.ty_u32();
        self.module.intern_const(ty, ConstValue::Int(v as u64))
    }

    pub fn const_i32(&mut self, v: i32) -> ValueId {
        let ty = self.ty_i32();
        self.module
            .intern_const(ty, ConstValue::Int(v as u32 as u64))
    }

    pub fn const_u64(&mut self, v: u64) -> ValueId {
        let ty = self.ty_u64();
        self.module.intern_const(ty, ConstValue::Int(v))
    }

    pub fn const_f32(&mut self, v: f32) -> ValueId {
        let ty = self.ty_f32();
        self.module
            .intern_const(ty, ConstValue::Float(v.to_bits() as u64))
    }

    pub fn const_f64_bits(&mut self, bits: u64) -> ValueId {
        let ty = self.ty_f64();
        self.module.intern_const(ty, ConstValue::Float(bits))
    }

    pub fn const_composite(&mut self, ty: TypeId, elements: &[ValueId]) -> ValueId {
        self.module
            .intern_const(ty, ConstValue::Composite(SmallVec::from_slice(elements)))
    }

    pub fn const_null(&mut self, ty: TypeId) -> ValueId {
        self.module.intern_const(ty, ConstValue::Null)
    }

    pub fn spec_const_f32(&mut self, spec_id: u32, default: f32, name: Option<&str>) -> ValueId {
        let ty = self.ty_f32();
        self.module.add_spec_const(
            ty,
            spec_id,
            SpecConstDefault::Scalar32(default.to_bits()),
            name.map(ToOwned::to_owned),
        )
    }

    pub fn spec_const_u32(&mut self, spec_id: u32, default: u32, name: Option<&str>) -> ValueId {
        let ty = self.ty_u32();
        self.module.add_spec_const(
            ty,
            spec_id,
            SpecConstDefault::Scalar32(default),
            name.map(ToOwned::to_owned),
        )
    }

    pub fn spec_const_bool(&mut self, spec_id: u32, default: bool, name: Option<&str>) -> ValueId {
        let ty = self.ty_bool();
        self.module.add_spec_const(
            ty,
            spec_id,
            SpecConstDefault::Bool(default),
            name.map(ToOwned::to_owned),
        )
    }

    // -----------------------------------------------------------------------
    // Variables, Functions & Blocks
    // -----------------------------------------------------------------------

    pub fn add_global(
        &mut self,
        storage_class: StorageClass,
        pointee_ty: TypeId,
        decorations: VarDecorations,
        name: Option<&str>,
    ) -> (VarId, ValueId) {
        self.module.add_global(
            storage_class,
            pointee_ty,
            decorations,
            name.map(ToOwned::to_owned),
            None,
        )
    }

    pub fn add_local_var(&mut self, pointee_ty: TypeId, name: Option<&str>) -> (VarId, ValueId) {
        self.module
            .add_local_var(self.cur_func, pointee_ty, name.map(ToOwned::to_owned), None)
    }

    pub fn add_function(
        &mut self,
        name: impl Into<String>,
        ret_ty: TypeId,
        param_tys: &[TypeId],
    ) -> FuncId {
        self.module.add_function(name, ret_ty, param_tys, false)
    }

    pub fn switch_to_func(&mut self, func: FuncId) {
        self.cur_func = func;
        self.cur_block = BlockId(0);
    }

    pub fn create_block(&mut self, name: Option<&str>) -> BlockId {
        self.module
            .add_block(self.cur_func, name.map(ToOwned::to_owned))
    }

    pub fn switch_to_block(&mut self, block: BlockId) {
        self.cur_block = block;
    }

    pub fn set_lane_divergent_guard(&mut self, block: BlockId, is_guard: bool) {
        self.module.func_mut(self.cur_func).block_mut(block).is_lane_divergent_guard = is_guard;
    }

    pub fn selection_merge(&mut self, merge: BlockId, control: SelectionControl) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .merge = Some(MergeInfo::Selection { merge, control });
    }

    pub fn loop_merge(&mut self, merge: BlockId, cont: BlockId, control: LoopControl) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .merge = Some(MergeInfo::Loop {
            merge,
            cont,
            control,
        });
    }

    pub fn branch(&mut self, target: BlockId) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::Branch(target));
    }

    pub fn branch_cond(&mut self, cond: ValueId, true_block: BlockId, false_block: BlockId) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::BranchConditional {
            cond,
            true_block,
            false_block,
        });
    }

    pub fn switch(&mut self, selector: ValueId, default: BlockId, targets: &[(u32, BlockId)]) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::Switch {
            selector,
            default,
            targets: SmallVec::from_slice(targets),
        });
    }

    pub fn ret(&mut self) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::Return);
    }

    pub fn ret_val(&mut self, val: ValueId) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::ReturnValue(val));
    }

    pub fn kill(&mut self) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::Kill);
    }

    pub fn unreachable(&mut self) {
        self.module
            .func_mut(self.cur_func)
            .block_mut(self.cur_block)
            .terminator = Some(Terminator::Unreachable);
    }

    // -----------------------------------------------------------------------
    // Instruction Emitters
    // -----------------------------------------------------------------------

    pub fn emit_val(&mut self, ty: TypeId, flags: InstFlags, op: Op) -> ValueId {
        let (_, res) = self
            .module
            .push_inst(self.cur_func, self.cur_block, Some(ty), flags, op);
        res.expect("value-producing instruction must allocate a ValueId")
    }

    pub fn emit_void(&mut self, flags: InstFlags, op: Op) -> InstId {
        let (id, _) = self
            .module
            .push_inst(self.cur_func, self.cur_block, None, flags, op);
        id
    }

    pub fn set_inst_flags(&mut self, val: ValueId, flags: InstFlags) {
        if let crate::ir::ValueDef::Inst { func, inst, .. } = self.module.value(val).def {
            let cur = self.module.func_mut(func).inst_mut(inst).flags;
            self.module.func_mut(func).inst_mut(inst).flags = cur.union(flags);
        }
    }

    pub fn phi(&mut self, ty: TypeId, incoming: &[(ValueId, BlockId)]) -> ValueId {
        self.emit_val(ty, InstFlags::NONE, Op::Phi(SmallVec::from_slice(incoming)))
    }

    pub fn select(&mut self, cond: ValueId, true_val: ValueId, false_val: ValueId) -> ValueId {
        let ty = self.module.value_ty(true_val);
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::Select {
                cond,
                true_val,
                false_val,
            },
        )
    }

    pub fn composite_construct(&mut self, ty: TypeId, vals: &[ValueId]) -> ValueId {
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::CompositeConstruct(SmallVec::from_slice(vals)),
        )
    }

    pub fn composite_extract(&mut self, ty: TypeId, composite: ValueId, indices: &[u32]) -> ValueId {
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::CompositeExtract {
                composite,
                indices: SmallVec::from_slice(indices),
            },
        )
    }

    pub fn iadd(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NONE, Op::IAdd(a, b))
    }

    pub fn isub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NONE, Op::ISub(a, b))
    }

    pub fn bitwise_and(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NONE, Op::BitwiseAnd(a, b))
    }

    pub fn bitwise_or(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NONE, Op::BitwiseOr(a, b))
    }

    pub fn shift_left(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NONE, Op::ShiftLeftLogical(a, b))
    }

    pub fn shift_right_logical(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NONE, Op::ShiftRightLogical(a, b))
    }

    pub fn iequal(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let bool_ty = self.ty_bool();
        self.emit_val(bool_ty, InstFlags::NONE, Op::IEqual(a, b))
    }

    pub fn uless_than(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let bool_ty = self.ty_bool();
        self.emit_val(bool_ty, InstFlags::NONE, Op::ULessThan(a, b))
    }

    pub fn fadd_no_contraction(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NO_CONTRACTION, Op::FAdd(a, b))
    }

    pub fn fmul_no_contraction(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.module.value_ty(a);
        self.emit_val(ty, InstFlags::NO_CONTRACTION, Op::FMul(a, b))
    }

    pub fn bitcast(&mut self, dst_ty: TypeId, val: ValueId) -> ValueId {
        self.emit_val(dst_ty, InstFlags::NONE, Op::Bitcast(val))
    }

    pub fn convert_f_to_u(&mut self, dst_ty: TypeId, val: ValueId) -> ValueId {
        self.emit_val(dst_ty, InstFlags::NONE, Op::ConvertFToU(val))
    }

    pub fn convert_u_to_f(&mut self, dst_ty: TypeId, val: ValueId) -> ValueId {
        self.emit_val(dst_ty, InstFlags::NONE, Op::ConvertUToF(val))
    }

    pub fn glsl(&mut self, ty: TypeId, op: GlslOp, args: &[ValueId], flags: InstFlags) -> ValueId {
        self.emit_val(
            ty,
            flags,
            Op::GlslExt {
                op,
                args: SmallVec::from_slice(args),
            },
        )
    }

    pub fn access_chain(
        &mut self,
        result_ptr_ty: TypeId,
        base: ValueId,
        indices: &[ValueId],
        flags: InstFlags,
    ) -> ValueId {
        self.emit_val(
            result_ptr_ty,
            flags,
            Op::AccessChain {
                base,
                indices: SmallVec::from_slice(indices),
            },
        )
    }

    pub fn load(&mut self, ty: TypeId, ptr: ValueId, access: MemoryAccess, flags: InstFlags) -> ValueId {
        self.emit_val(ty, flags, Op::Load { ptr, access })
    }

    pub fn store(&mut self, ptr: ValueId, value: ValueId, access: MemoryAccess) -> InstId {
        self.emit_void(InstFlags::NONE, Op::Store { ptr, value, access })
    }

    pub fn control_barrier(
        &mut self,
        exec_scope: Scope,
        mem_scope: Scope,
        semantics: MemorySemantics,
    ) -> InstId {
        self.emit_void(
            InstFlags::NONE,
            Op::ControlBarrier {
                exec_scope,
                mem_scope,
                semantics,
            },
        )
    }

    pub fn atomic_iadd(
        &mut self,
        ty: TypeId,
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    ) -> ValueId {
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::AtomicIAdd {
                ptr,
                scope,
                semantics,
                value,
            },
        )
    }

    pub fn image_texel_pointer(
        &mut self,
        ptr_ty: TypeId,
        image_ptr: ValueId,
        coord: ValueId,
        sample: ValueId,
    ) -> ValueId {
        self.emit_val(
            ptr_ty,
            InstFlags::NONE,
            Op::ImageTexelPointer {
                image_ptr,
                coord,
                sample,
            },
        )
    }

    pub fn sampled_image(&mut self, ty: TypeId, image: ValueId, sampler: ValueId, flags: InstFlags) -> ValueId {
        self.emit_val(ty, flags, Op::SampledImage { image, sampler })
    }

    pub fn image_sample_implicit_lod(
        &mut self,
        ty: TypeId,
        sampled_image: ValueId,
        coord: ValueId,
        operands: ImageOperands,
    ) -> ValueId {
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::ImageSampleImplicitLod {
                sampled_image,
                coord,
                operands,
            },
        )
    }

    pub fn quad_swap(&mut self, scope: Scope, value: ValueId, direction: ValueId) -> ValueId {
        let ty = self.module.value_ty(value);
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::GroupNonUniformQuadSwap {
                scope,
                value,
                direction,
            },
        )
    }

    pub fn quad_broadcast(&mut self, scope: Scope, value: ValueId, index: ValueId) -> ValueId {
        let ty = self.module.value_ty(value);
        self.emit_val(
            ty,
            InstFlags::NONE,
            Op::GroupNonUniformQuadBroadcast {
                scope,
                value,
                index,
            },
        )
    }

    pub fn demote_to_helper(&mut self) -> InstId {
        self.emit_void(InstFlags::NONE, Op::DemoteToHelperInvocation)
    }

    pub fn is_helper_invocation(&mut self) -> ValueId {
        let bool_ty = self.ty_bool();
        self.emit_val(bool_ty, InstFlags::NONE, Op::IsHelperInvocationEXT)
    }

    pub fn set_mesh_outputs(&mut self, vertex_count: ValueId, primitive_count: ValueId) -> InstId {
        self.emit_void(
            InstFlags::NONE,
            Op::SetMeshOutputsEXT {
                vertex_count,
                primitive_count,
            },
        )
    }
}

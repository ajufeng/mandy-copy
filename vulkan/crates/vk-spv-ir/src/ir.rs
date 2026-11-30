//! Arena-indexed typed SSA IR for the Leonida Vulkan SPIR-V 1.5 shader recompiler.
//!
//! All types, values, globals, blocks, and instructions live in dense `Vec` arenas addressed by
//! `u32` handle newtypes (`TypeId`, `ValueId`, `BlockId`, `InstId`, `VarId`, `FuncId`) with zero
//! `Box` allocations per instruction.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::caps::{ShaderStage, SpirvVersion, WaveLoweringMode};
pub use crate::op::Op;
use crate::types::{
    AddressingModel, BlockId, BuiltIn, ExecutionMode, FuncId, InstId, IrType, LoopControl,
    MemoryModel, SelectionControl, StorageClass, StructType, TypeId, ValueId, VarId,
};

/// Per-instruction decoration flags baked directly into the IR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct InstFlags(pub u8);

impl InstFlags {
    pub const NONE: Self = Self(0);
    /// Emits `OpDecorate %id NoContraction` (per-op arithmetic preservation; NEVER `ContractionOff`).
    pub const NO_CONTRACTION: Self = Self(1 << 0);
    /// Emits `OpDecorate %id NonUniform` (for non-invocation-group-uniform bindless descriptors/indices).
    pub const NON_UNIFORM: Self = Self(1 << 1);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Compile-time constant value stored in `ValueDef::Const`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstValue {
    Bool(bool),
    /// Raw bit pattern for integer scalars (`width` from `ValueInfo::ty`).
    Int(u64),
    /// Raw IEEE-754 bit pattern for floating-point scalars (`f16` in low 16, `f32` in low 32, `f64` in 64).
    Float(u64),
    /// Composite constant (vector, array, struct) referencing constituent constant `ValueId`s.
    Composite(SmallVec<[ValueId; 4]>),
    /// `OpConstantNull` of any type.
    Null,
}

/// Default value for an `OpSpecConstant*` (`SpecId`-decorated runtime specialization constant).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpecConstDefault {
    Bool(bool),
    /// Raw 32-bit or 64-bit scalar word pattern (`f32::to_bits()`, `u32`, `i32`, etc.).
    Scalar32(u32),
    Scalar64(u64),
}

/// Definition provenance for every `ValueId` in `IrModule::values`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueDef {
    Const(ConstValue),
    SpecConst {
        spec_id: u32,
        default: SpecConstDefault,
    },
    GlobalVar(VarId),
    LocalVar {
        func: FuncId,
        var: VarId,
    },
    FuncParam {
        func: FuncId,
        index: u32,
    },
    Inst {
        func: FuncId,
        block: BlockId,
        inst: InstId,
    },
    Undef,
}

/// Arena entry for every SSA value in an [`IrModule`].
#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub ty: TypeId,
    pub def: ValueDef,
    pub name: Option<String>,
}

/// Decorations attached to a global [`GlobalVar`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VarDecorations {
    pub descriptor_set: Option<u32>,
    pub binding: Option<u32>,
    pub location: Option<u32>,
    pub component: Option<u32>,
    pub builtin: Option<BuiltIn>,
    pub flat: bool,
    pub centroid: bool,
    pub sample: bool,
    pub per_vertex_khr: bool,
    pub per_primitive_ext: bool,
    pub non_writable: bool,
    pub coherent: bool,
    pub non_uniform: bool,
}

/// Module-scope `OpVariable` (`Input`, `Output`, `UniformConstant`, `Uniform`, `StorageBuffer`,
/// `PushConstant`, `Workgroup`, `Private`).
#[derive(Clone, Debug)]
pub struct GlobalVar {
    pub id: VarId,
    /// `ValueId` of this variable (has type `IrType::Pointer { storage_class, pointee }`).
    pub value: ValueId,
    pub storage_class: StorageClass,
    pub pointee_ty: TypeId,
    pub name: Option<String>,
    pub decorations: VarDecorations,
    pub initializer: Option<ValueId>,
}

/// Function-scope `OpVariable` (`StorageClass::Function`, emitted at top of function entry block).
#[derive(Clone, Debug)]
pub struct LocalVar {
    pub id: VarId,
    pub value: ValueId,
    pub pointee_ty: TypeId,
    pub name: Option<String>,
    pub initializer: Option<ValueId>,
}

/// Structured CFG merge header metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeInfo {
    Selection {
        merge: BlockId,
        control: SelectionControl,
    },
    Loop {
        merge: BlockId,
        cont: BlockId,
        control: LoopControl,
    },
}

/// Basic block terminator instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Terminator {
    Branch(BlockId),
    BranchConditional {
        cond: ValueId,
        true_block: BlockId,
        false_block: BlockId,
    },
    Switch {
        selector: ValueId,
        default: BlockId,
        targets: SmallVec<[(u32, BlockId); 4]>,
    },
    Return,
    ReturnValue(ValueId),
    Kill,
    Unreachable,
}

impl Terminator {
    /// Invokes `f` on every CFG successor block referenced by this terminator.
    pub fn for_each_successor(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Self::Branch(b) => f(*b),
            Self::BranchConditional {
                true_block,
                false_block,
                ..
            } => {
                f(*true_block);
                f(*false_block);
            }
            Self::Switch {
                default, targets, ..
            } => {
                f(*default);
                for &(_, b) in targets {
                    f(b);
                }
            }
            Self::Return | Self::ReturnValue(_) | Self::Kill | Self::Unreachable => {}
        }
    }

    /// Invokes `f` on every `ValueId` operand read by this terminator.
    pub fn for_each_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::BranchConditional { cond, .. } => f(*cond),
            Self::Switch { selector, .. } => f(*selector),
            Self::ReturnValue(v) => f(*v),
            Self::Branch(_) | Self::Return | Self::Kill | Self::Unreachable => {}
        }
    }
}

/// Arena-stored SSA instruction.
#[derive(Clone, Debug)]
pub struct IrInst {
    pub id: InstId,
    pub result: Option<ValueId>,
    pub flags: InstFlags,
    pub op: Op,
}

/// Arena-stored basic block.
#[derive(Clone, Debug)]
pub struct IrBlock {
    pub id: BlockId,
    pub name: Option<String>,
    pub insts: Vec<InstId>,
    pub merge: Option<MergeInfo>,
    /// Marks Active-Run Coalescing or leaf memory/OOB guard blocks where subgroup/quad, barrier,
    /// and implicit-LOD ops are forbidden by the Logical-Wave-Uniform CF invariant.
    pub is_lane_divergent_guard: bool,
    pub terminator: Option<Terminator>,
}

/// Arena-stored function.
#[derive(Clone, Debug)]
pub struct IrFunction {
    pub id: FuncId,
    pub name: String,
    pub ret_ty: TypeId,
    pub params: SmallVec<[ValueId; 4]>,
    pub local_vars: Vec<LocalVar>,
    pub blocks: Vec<IrBlock>,
    pub insts: Vec<IrInst>,
    pub is_entry: bool,
}

impl IrFunction {
    #[inline]
    pub fn block(&self, id: BlockId) -> &IrBlock {
        &self.blocks[id.index()]
    }

    #[inline]
    pub fn block_mut(&mut self, id: BlockId) -> &mut IrBlock {
        &mut self.blocks[id.index()]
    }

    #[inline]
    pub fn inst(&self, id: InstId) -> &IrInst {
        &self.insts[id.index()]
    }

    #[inline]
    pub fn inst_mut(&mut self, id: InstId) -> &mut IrInst {
        &mut self.insts[id.index()]
    }
}

/// Complete typed SSA shader module ready for verification and SPIR-V 1.5 binary emission.
#[derive(Clone, Debug)]
pub struct IrModule {
    pub spirv_version: SpirvVersion,
    pub stage: ShaderStage,
    pub entry_name: String,
    pub entry_func: FuncId,
    pub addressing_model: AddressingModel,
    pub memory_model: MemoryModel,
    pub wave_lowering_mode: WaveLoweringMode,
    pub execution_modes: Vec<ExecutionMode>,
    pub types: Vec<IrType>,
    pub(crate) type_intern: FxHashMap<IrType, TypeId>,
    pub values: Vec<ValueInfo>,
    pub(crate) const_intern: FxHashMap<(TypeId, ConstValue), ValueId>,
    pub globals: Vec<GlobalVar>,
    pub functions: Vec<IrFunction>,
}

impl IrModule {
    /// Creates an empty module for the given shader stage and entry point name.
    pub fn new(stage: ShaderStage, entry_name: impl Into<String>) -> Self {
        let mut m = Self {
            spirv_version: SpirvVersion::Spv1_5,
            stage,
            entry_name: entry_name.into(),
            entry_func: FuncId(0),
            addressing_model: AddressingModel::Logical,
            memory_model: MemoryModel::Glsl450,
            wave_lowering_mode: WaveLoweringMode::Native,
            execution_modes: Vec::new(),
            types: Vec::new(),
            type_intern: FxHashMap::default(),
            values: Vec::new(),
            const_intern: FxHashMap::default(),
            globals: Vec::new(),
            functions: Vec::new(),
        };
        let void_ty = m.intern_type(IrType::Void);
        let entry_name = m.entry_name.clone();
        let entry_id = m.add_function(entry_name, void_ty, &[], true);
        m.entry_func = entry_id;
        m
    }

    /// Interns a structural [`IrType`], returning a deduplicated [`TypeId`].
    pub fn intern_type(&mut self, ty: IrType) -> TypeId {
        if let Some(&existing) = self.type_intern.get(&ty) {
            return existing;
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(ty.clone());
        self.type_intern.insert(ty, id);
        id
    }

    /// Adds a nominal struct type without colliding with other distinct struct declarations.
    pub fn add_struct_type(&mut self, st: StructType) -> TypeId {
        let id = TypeId(self.types.len() as u32);
        self.types.push(IrType::Struct(st));
        id
    }

    #[inline]
    pub fn ty(&self, id: TypeId) -> &IrType {
        &self.types[id.index()]
    }

    #[inline]
    pub fn value(&self, id: ValueId) -> &ValueInfo {
        &self.values[id.index()]
    }

    #[inline]
    pub fn value_ty(&self, id: ValueId) -> TypeId {
        self.values[id.index()].ty
    }

    #[inline]
    pub fn global(&self, id: VarId) -> &GlobalVar {
        &self.globals[id.index()]
    }

    #[inline]
    pub fn func(&self, id: FuncId) -> &IrFunction {
        &self.functions[id.index()]
    }

    #[inline]
    pub fn func_mut(&mut self, id: FuncId) -> &mut IrFunction {
        &mut self.functions[id.index()]
    }

    /// Interns a constant value of type `ty`, returning a module-global [`ValueId`].
    pub fn intern_const(&mut self, ty: TypeId, val: ConstValue) -> ValueId {
        let key = (ty, val.clone());
        if let Some(&existing) = self.const_intern.get(&key) {
            return existing;
        }
        let id = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty,
            def: ValueDef::Const(val),
            name: None,
        });
        self.const_intern.insert(key, id);
        id
    }

    /// Adds an `OpSpecConstant*` decorated with `SpecId(spec_id)`.
    pub fn add_spec_const(
        &mut self,
        ty: TypeId,
        spec_id: u32,
        default: SpecConstDefault,
        name: Option<String>,
    ) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty,
            def: ValueDef::SpecConst { spec_id, default },
            name,
        });
        id
    }

    /// Adds an `OpUndef` value of type `ty`.
    pub fn add_undef(&mut self, ty: TypeId) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty,
            def: ValueDef::Undef,
            name: None,
        });
        id
    }

    /// Adds a module-global variable and returns `(VarId, ValueId)`.
    pub fn add_global(
        &mut self,
        storage_class: StorageClass,
        pointee_ty: TypeId,
        decorations: VarDecorations,
        name: Option<String>,
        initializer: Option<ValueId>,
    ) -> (VarId, ValueId) {
        let ptr_ty = self.intern_type(IrType::Pointer {
            storage_class,
            pointee: pointee_ty,
            stride: None,
        });
        let var_id = VarId(self.globals.len() as u32);
        let val_id = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty: ptr_ty,
            def: ValueDef::GlobalVar(var_id),
            name: name.clone(),
        });
        self.globals.push(GlobalVar {
            id: var_id,
            value: val_id,
            storage_class,
            pointee_ty,
            name,
            decorations,
            initializer,
        });
        (var_id, val_id)
    }

    /// Adds a function (with an initial entry basic block `BlockId(0)`) and returns its [`FuncId`].
    pub fn add_function(
        &mut self,
        name: impl Into<String>,
        ret_ty: TypeId,
        param_tys: &[TypeId],
        is_entry: bool,
    ) -> FuncId {
        let func_id = FuncId(self.functions.len() as u32);
        let mut params = SmallVec::with_capacity(param_tys.len());
        for (idx, &pty) in param_tys.iter().enumerate() {
            let val_id = ValueId(self.values.len() as u32);
            self.values.push(ValueInfo {
                ty: pty,
                def: ValueDef::FuncParam {
                    func: func_id,
                    index: idx as u32,
                },
                name: None,
            });
            params.push(val_id);
        }
        let entry_block = IrBlock {
            id: BlockId(0),
            name: Some("entry".to_string()),
            insts: Vec::new(),
            merge: None,
            is_lane_divergent_guard: false,
            terminator: None,
        };
        self.functions.push(IrFunction {
            id: func_id,
            name: name.into(),
            ret_ty,
            params,
            local_vars: Vec::new(),
            blocks: vec![entry_block],
            insts: Vec::new(),
            is_entry,
        });
        func_id
    }

    /// Adds a Function-scope local variable to `func` and returns `(VarId, ValueId)`.
    pub fn add_local_var(
        &mut self,
        func: FuncId,
        pointee_ty: TypeId,
        name: Option<String>,
        initializer: Option<ValueId>,
    ) -> (VarId, ValueId) {
        let ptr_ty = self.intern_type(IrType::Pointer {
            storage_class: StorageClass::Function,
            pointee: pointee_ty,
            stride: None,
        });
        let var_id = VarId(self.functions[func.index()].local_vars.len() as u32);
        let val_id = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty: ptr_ty,
            def: ValueDef::LocalVar { func, var: var_id },
            name: name.clone(),
        });
        self.functions[func.index()].local_vars.push(LocalVar {
            id: var_id,
            value: val_id,
            pointee_ty,
            name,
            initializer,
        });
        (var_id, val_id)
    }

    /// Adds a new basic block to `func` and returns its [`BlockId`].
    pub fn add_block(&mut self, func: FuncId, name: Option<String>) -> BlockId {
        let f = &mut self.functions[func.index()];
        let id = BlockId(f.blocks.len() as u32);
        f.blocks.push(IrBlock {
            id,
            name,
            insts: Vec::new(),
            merge: None,
            is_lane_divergent_guard: false,
            terminator: None,
        });
        id
    }

    /// Appends an instruction to `block` in `func`, returning `(InstId, Option<ValueId>)`.
    pub fn push_inst(
        &mut self,
        func: FuncId,
        block: BlockId,
        result_ty: Option<TypeId>,
        flags: InstFlags,
        op: Op,
    ) -> (InstId, Option<ValueId>) {
        let inst_id = InstId(self.functions[func.index()].insts.len() as u32);
        let result = result_ty.map(|ty| {
            let val_id = ValueId(self.values.len() as u32);
            self.values.push(ValueInfo {
                ty,
                def: ValueDef::Inst {
                    func,
                    block,
                    inst: inst_id,
                },
                name: None,
            });
            val_id
        });
        let f = &mut self.functions[func.index()];
        f.insts.push(IrInst {
            id: inst_id,
            result,
            flags,
            op,
        });
        f.blocks[block.index()].insts.push(inst_id);
        (inst_id, result)
    }

    /// Returns the total bit width of a scalar, vector, or `PhysicalStorageBuffer` pointer type.
    pub fn type_bit_width(&self, ty: TypeId) -> Option<u32> {
        match self.ty(ty) {
            IrType::Vec { elem, len } => self.ty(*elem).scalar_bit_width().map(|w| w * (*len as u32)),
            other => other.scalar_bit_width(),
        }
    }
}

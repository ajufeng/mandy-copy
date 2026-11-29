//! Core SSA instruction opcode enum (`Op`) and operand traversal helpers.

use smallvec::SmallVec;

use crate::types::{
    BlockId, FuncId, GlslOp, GroupOperation, ImageOperands, MemoryAccess, MemorySemantics, Scope,
    ValueId,
};

/// Core SSA instruction payload stored flat in `IrFunction::insts`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    // --- SSA & Aggregates ---
    Phi(SmallVec<[(ValueId, BlockId); 4]>),
    Select {
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
    },
    CompositeConstruct(SmallVec<[ValueId; 4]>),
    CompositeExtract {
        composite: ValueId,
        indices: SmallVec<[u32; 2]>,
    },
    CompositeInsert {
        object: ValueId,
        composite: ValueId,
        indices: SmallVec<[u32; 2]>,
    },
    VectorShuffle {
        v1: ValueId,
        v2: ValueId,
        components: SmallVec<[u32; 4]>,
    },
    VectorExtractDynamic {
        vec: ValueId,
        idx: ValueId,
    },
    VectorInsertDynamic {
        vec: ValueId,
        component: ValueId,
        idx: ValueId,
    },

    // --- Integer / Bitwise / Logical / Compare ---
    IAdd(ValueId, ValueId),
    ISub(ValueId, ValueId),
    IMul(ValueId, ValueId),
    UDiv(ValueId, ValueId),
    SDiv(ValueId, ValueId),
    UMod(ValueId, ValueId),
    SMod(ValueId, ValueId),
    SRem(ValueId, ValueId),
    SNegate(ValueId),
    IAddCarry(ValueId, ValueId),
    ISubBorrow(ValueId, ValueId),
    BitwiseAnd(ValueId, ValueId),
    BitwiseOr(ValueId, ValueId),
    BitwiseXor(ValueId, ValueId),
    Not(ValueId),
    ShiftLeftLogical(ValueId, ValueId),
    ShiftRightLogical(ValueId, ValueId),
    ShiftRightArithmetic(ValueId, ValueId),
    BitFieldUExtract {
        base: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    BitFieldSExtract {
        base: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    BitFieldInsert {
        base: ValueId,
        insert: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    BitCount(ValueId),
    BitReverse(ValueId),
    LogicalEqual(ValueId, ValueId),
    LogicalNotEqual(ValueId, ValueId),
    LogicalOr(ValueId, ValueId),
    LogicalAnd(ValueId, ValueId),
    LogicalNot(ValueId),
    IEqual(ValueId, ValueId),
    INotEqual(ValueId, ValueId),
    ULessThan(ValueId, ValueId),
    ULessThanEqual(ValueId, ValueId),
    UGreaterThan(ValueId, ValueId),
    UGreaterThanEqual(ValueId, ValueId),
    SLessThan(ValueId, ValueId),
    SLessThanEqual(ValueId, ValueId),
    SGreaterThan(ValueId, ValueId),
    SGreaterThanEqual(ValueId, ValueId),

    // --- Floating-Point Arithmetic & Compare ---
    FAdd(ValueId, ValueId),
    FSub(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FDiv(ValueId, ValueId),
    FRem(ValueId, ValueId),
    FNegate(ValueId),
    FOrdEqual(ValueId, ValueId),
    FOrdNotEqual(ValueId, ValueId),
    FUnordNotEqual(ValueId, ValueId),
    FOrdLessThan(ValueId, ValueId),
    FUnordLessThan(ValueId, ValueId),
    FOrdLessThanEqual(ValueId, ValueId),
    FOrdGreaterThan(ValueId, ValueId),
    FUnordGreaterThan(ValueId, ValueId),
    FOrdGreaterThanEqual(ValueId, ValueId),
    IsNan(ValueId),
    IsInf(ValueId),

    // --- Conversions & Bitcasts ---
    Bitcast(ValueId),
    ConvertFToU(ValueId),
    ConvertFToS(ValueId),
    ConvertUToF(ValueId),
    ConvertSToF(ValueId),
    UConvert(ValueId),
    SConvert(ValueId),
    FConvert(ValueId),
    ConvertUToPtr(ValueId),
    ConvertPtrToU(ValueId),

    // --- GLSL.std.450 ---
    GlslExt {
        op: GlslOp,
        args: SmallVec<[ValueId; 3]>,
    },

    // --- Memory & Pointers ---
    AccessChain {
        base: ValueId,
        indices: SmallVec<[ValueId; 4]>,
    },
    PtrAccessChain {
        base: ValueId,
        element: ValueId,
        indices: SmallVec<[ValueId; 2]>,
    },
    Load {
        ptr: ValueId,
        access: MemoryAccess,
    },
    Store {
        ptr: ValueId,
        value: ValueId,
        access: MemoryAccess,
    },

    // --- Atomics (buffer, LDS, and R32ui/R64ui storage image texel pointers) ---
    AtomicLoad {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
    },
    AtomicStore {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicExchange {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicCompareExchange {
        ptr: ValueId,
        scope: Scope,
        equal_sem: MemorySemantics,
        unequal_sem: MemorySemantics,
        value: ValueId,
        comparator: ValueId,
    },
    AtomicIAdd {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicISub {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicSMin {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicUMin {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicSMax {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicUMax {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicAnd {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicOr {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },
    AtomicXor {
        ptr: ValueId,
        scope: Scope,
        semantics: MemorySemantics,
        value: ValueId,
    },

    // --- Synchronization Barriers ---
    ControlBarrier {
        exec_scope: Scope,
        mem_scope: Scope,
        semantics: MemorySemantics,
    },
    MemoryBarrier {
        mem_scope: Scope,
        semantics: MemorySemantics,
    },

    // --- Subgroup / Quad Operations ---
    GroupNonUniformElect {
        scope: Scope,
    },
    GroupNonUniformAll {
        scope: Scope,
        pred: ValueId,
    },
    GroupNonUniformAny {
        scope: Scope,
        pred: ValueId,
    },
    GroupNonUniformBallot {
        scope: Scope,
        pred: ValueId,
    },
    GroupNonUniformBallotBitCount {
        scope: Scope,
        op: GroupOperation,
        value: ValueId,
    },
    GroupNonUniformBallotFindLSB {
        scope: Scope,
        value: ValueId,
    },
    GroupNonUniformBroadcastFirst {
        scope: Scope,
        value: ValueId,
    },
    GroupNonUniformBroadcast {
        scope: Scope,
        value: ValueId,
        id: ValueId,
    },
    GroupNonUniformShuffle {
        scope: Scope,
        value: ValueId,
        id: ValueId,
    },
    GroupNonUniformQuadBroadcast {
        scope: Scope,
        value: ValueId,
        index: ValueId,
    },
    /// `direction`: `0` = Horizontal, `1` = Vertical, `2` = Diagonal.
    GroupNonUniformQuadSwap {
        scope: Scope,
        value: ValueId,
        direction: ValueId,
    },
    GroupNonUniformIAdd {
        scope: Scope,
        op: GroupOperation,
        value: ValueId,
    },
    GroupNonUniformFAdd {
        scope: Scope,
        op: GroupOperation,
        value: ValueId,
    },

    // --- Fragment Helper Invocation / Demote ---
    DemoteToHelperInvocation,
    IsHelperInvocationEXT,

    // --- Images & Samplers ---
    SampledImage {
        image: ValueId,
        sampler: ValueId,
    },
    ImageSampleImplicitLod {
        sampled_image: ValueId,
        coord: ValueId,
        operands: ImageOperands,
    },
    ImageSampleExplicitLod {
        sampled_image: ValueId,
        coord: ValueId,
        operands: ImageOperands,
    },
    ImageSampleDrefImplicitLod {
        sampled_image: ValueId,
        coord: ValueId,
        dref: ValueId,
        operands: ImageOperands,
    },
    ImageSampleDrefExplicitLod {
        sampled_image: ValueId,
        coord: ValueId,
        dref: ValueId,
        operands: ImageOperands,
    },
    ImageFetch {
        image: ValueId,
        coord: ValueId,
        operands: ImageOperands,
    },
    ImageRead {
        image: ValueId,
        coord: ValueId,
        operands: ImageOperands,
    },
    ImageWrite {
        image: ValueId,
        coord: ValueId,
        texel: ValueId,
        operands: ImageOperands,
    },
    ImageTexelPointer {
        image_ptr: ValueId,
        coord: ValueId,
        sample: ValueId,
    },
    ImageQuerySizeLod {
        image: ValueId,
        lod: ValueId,
    },
    ImageQuerySize {
        image: ValueId,
    },
    ImageQueryLevels {
        image: ValueId,
    },
    ImageQueryLod {
        sampled_image: ValueId,
        coord: ValueId,
    },
    ImageGather {
        sampled_image: ValueId,
        coord: ValueId,
        component: ValueId,
        operands: ImageOperands,
    },
    ImageDrefGather {
        sampled_image: ValueId,
        coord: ValueId,
        dref: ValueId,
        operands: ImageOperands,
    },

    // --- MeshEXT & Geometry Outputs ---
    SetMeshOutputsEXT {
        vertex_count: ValueId,
        primitive_count: ValueId,
    },
    EmitVertex,
    EndPrimitive,

    // --- Function Calls & Extension Ops ---
    FunctionCall {
        func: FuncId,
        args: SmallVec<[ValueId; 4]>,
    },
    SDot {
        a: ValueId,
        b: ValueId,
        packed_format: Option<u32>,
    },
    UDot {
        a: ValueId,
        b: ValueId,
        packed_format: Option<u32>,
    },
    FmaKHR {
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    ReadClockKHR {
        scope: Scope,
    },
}

fn visit_img_ops(ops: &ImageOperands, f: &mut impl FnMut(ValueId)) {
    if let Some(v) = ops.bias {
        f(v);
    }
    if let Some(v) = ops.lod {
        f(v);
    }
    if let Some((dx, dy)) = ops.grad {
        f(dx);
        f(dy);
    }
    if let Some(v) = ops.const_offset {
        f(v);
    }
    if let Some(v) = ops.offset {
        f(v);
    }
    if let Some(v) = ops.sample {
        f(v);
    }
    if let Some(v) = ops.min_lod {
        f(v);
    }
}

impl Op {
    /// Returns `true` if this instruction is any `OpGroupNonUniform*` subgroup/quad operation.
    #[inline]
    pub const fn is_subgroup_op(&self) -> bool {
        matches!(
            self,
            Self::GroupNonUniformElect { .. }
                | Self::GroupNonUniformAll { .. }
                | Self::GroupNonUniformAny { .. }
                | Self::GroupNonUniformBallot { .. }
                | Self::GroupNonUniformBallotBitCount { .. }
                | Self::GroupNonUniformBallotFindLSB { .. }
                | Self::GroupNonUniformBroadcastFirst { .. }
                | Self::GroupNonUniformBroadcast { .. }
                | Self::GroupNonUniformShuffle { .. }
                | Self::GroupNonUniformQuadBroadcast { .. }
                | Self::GroupNonUniformQuadSwap { .. }
                | Self::GroupNonUniformIAdd { .. }
                | Self::GroupNonUniformFAdd { .. }
        )
    }

    /// Returns `true` if this instruction requires implicit 2x2 derivatives.
    #[inline]
    pub const fn is_implicit_lod_op(&self) -> bool {
        matches!(
            self,
            Self::ImageSampleImplicitLod { .. }
                | Self::ImageSampleDrefImplicitLod { .. }
                | Self::ImageQueryLod { .. }
        )
    }

    /// Returns `true` if this instruction is a workgroup/subgroup execution barrier.
    #[inline]
    pub const fn is_control_barrier(&self) -> bool {
        matches!(self, Self::ControlBarrier { .. })
    }

    /// Invokes `f` on every `ValueId` operand read by this instruction (excluding `OpPhi` pairs).
    pub fn for_each_non_phi_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Phi(_)
            | Self::ControlBarrier { .. }
            | Self::MemoryBarrier { .. }
            | Self::GroupNonUniformElect { .. }
            | Self::DemoteToHelperInvocation
            | Self::IsHelperInvocationEXT
            | Self::EmitVertex
            | Self::EndPrimitive
            | Self::ReadClockKHR { .. } => {}

            Self::Select {
                cond,
                true_val,
                false_val,
            } => {
                f(*cond);
                f(*true_val);
                f(*false_val);
            }
            Self::CompositeConstruct(vals) => {
                for &v in vals {
                    f(v);
                }
            }
            Self::CompositeExtract { composite, .. } => f(*composite),
            Self::CompositeInsert {
                object, composite, ..
            } => {
                f(*object);
                f(*composite);
            }
            Self::VectorShuffle { v1, v2, .. } => {
                f(*v1);
                f(*v2);
            }
            Self::VectorExtractDynamic { vec, idx } => {
                f(*vec);
                f(*idx);
            }
            Self::VectorInsertDynamic {
                vec,
                component,
                idx,
            } => {
                f(*vec);
                f(*component);
                f(*idx);
            }

            Self::IAdd(a, b)
            | Self::ISub(a, b)
            | Self::IMul(a, b)
            | Self::UDiv(a, b)
            | Self::SDiv(a, b)
            | Self::UMod(a, b)
            | Self::SMod(a, b)
            | Self::SRem(a, b)
            | Self::IAddCarry(a, b)
            | Self::ISubBorrow(a, b)
            | Self::BitwiseAnd(a, b)
            | Self::BitwiseOr(a, b)
            | Self::BitwiseXor(a, b)
            | Self::ShiftLeftLogical(a, b)
            | Self::ShiftRightLogical(a, b)
            | Self::ShiftRightArithmetic(a, b)
            | Self::LogicalEqual(a, b)
            | Self::LogicalNotEqual(a, b)
            | Self::LogicalOr(a, b)
            | Self::LogicalAnd(a, b)
            | Self::IEqual(a, b)
            | Self::INotEqual(a, b)
            | Self::ULessThan(a, b)
            | Self::ULessThanEqual(a, b)
            | Self::UGreaterThan(a, b)
            | Self::UGreaterThanEqual(a, b)
            | Self::SLessThan(a, b)
            | Self::SLessThanEqual(a, b)
            | Self::SGreaterThan(a, b)
            | Self::SGreaterThanEqual(a, b)
            | Self::FAdd(a, b)
            | Self::FSub(a, b)
            | Self::FMul(a, b)
            | Self::FDiv(a, b)
            | Self::FRem(a, b)
            | Self::FOrdEqual(a, b)
            | Self::FOrdNotEqual(a, b)
            | Self::FUnordNotEqual(a, b)
            | Self::FOrdLessThan(a, b)
            | Self::FUnordLessThan(a, b)
            | Self::FOrdLessThanEqual(a, b)
            | Self::FOrdGreaterThan(a, b)
            | Self::FUnordGreaterThan(a, b)
            | Self::FOrdGreaterThanEqual(a, b)
            | Self::SDot { a, b, .. }
            | Self::UDot { a, b, .. } => {
                f(*a);
                f(*b);
            }

            Self::SNegate(v)
            | Self::Not(v)
            | Self::BitCount(v)
            | Self::BitReverse(v)
            | Self::LogicalNot(v)
            | Self::FNegate(v)
            | Self::IsNan(v)
            | Self::IsInf(v)
            | Self::Bitcast(v)
            | Self::ConvertFToU(v)
            | Self::ConvertFToS(v)
            | Self::ConvertUToF(v)
            | Self::ConvertSToF(v)
            | Self::UConvert(v)
            | Self::SConvert(v)
            | Self::FConvert(v)
            | Self::ConvertUToPtr(v)
            | Self::ConvertPtrToU(v)
            | Self::Load { ptr: v, .. }
            | Self::AtomicLoad { ptr: v, .. }
            | Self::GroupNonUniformAll { pred: v, .. }
            | Self::GroupNonUniformAny { pred: v, .. }
            | Self::GroupNonUniformBallot { pred: v, .. }
            | Self::GroupNonUniformBallotBitCount { value: v, .. }
            | Self::GroupNonUniformBallotFindLSB { value: v, .. }
            | Self::GroupNonUniformBroadcastFirst { value: v, .. }
            | Self::GroupNonUniformIAdd { value: v, .. }
            | Self::GroupNonUniformFAdd { value: v, .. }
            | Self::ImageQuerySize { image: v }
            | Self::ImageQueryLevels { image: v } => f(*v),

            Self::BitFieldUExtract {
                base,
                offset,
                count,
            }
            | Self::BitFieldSExtract {
                base,
                offset,
                count,
            } => {
                f(*base);
                f(*offset);
                f(*count);
            }
            Self::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => {
                f(*base);
                f(*insert);
                f(*offset);
                f(*count);
            }
            Self::GlslExt { args, .. } => {
                for &v in args {
                    f(v);
                }
            }
            Self::FunctionCall { args, .. } => {
                for &v in args {
                    f(v);
                }
            }
            Self::AccessChain { base, indices } => {
                f(*base);
                for &idx in indices {
                    f(idx);
                }
            }
            Self::PtrAccessChain {
                base,
                element,
                indices,
            } => {
                f(*base);
                f(*element);
                for &idx in indices {
                    f(idx);
                }
            }
            Self::Store { ptr, value, .. }
            | Self::AtomicStore { ptr, value, .. }
            | Self::AtomicExchange { ptr, value, .. }
            | Self::AtomicIAdd { ptr, value, .. }
            | Self::AtomicISub { ptr, value, .. }
            | Self::AtomicSMin { ptr, value, .. }
            | Self::AtomicUMin { ptr, value, .. }
            | Self::AtomicSMax { ptr, value, .. }
            | Self::AtomicUMax { ptr, value, .. }
            | Self::AtomicAnd { ptr, value, .. }
            | Self::AtomicOr { ptr, value, .. }
            | Self::AtomicXor { ptr, value, .. } => {
                f(*ptr);
                f(*value);
            }
            Self::AtomicCompareExchange {
                ptr,
                value,
                comparator,
                ..
            } => {
                f(*ptr);
                f(*value);
                f(*comparator);
            }
            Self::GroupNonUniformBroadcast { value, id, .. }
            | Self::GroupNonUniformShuffle { value, id, .. } => {
                f(*value);
                f(*id);
            }
            Self::GroupNonUniformQuadBroadcast { value, index, .. } => {
                f(*value);
                f(*index);
            }
            Self::GroupNonUniformQuadSwap {
                value, direction, ..
            } => {
                f(*value);
                f(*direction);
            }
            Self::SampledImage { image, sampler } => {
                f(*image);
                f(*sampler);
            }
            Self::ImageSampleImplicitLod {
                sampled_image,
                coord,
                operands,
            }
            | Self::ImageSampleExplicitLod {
                sampled_image,
                coord,
                operands,
            } => {
                f(*sampled_image);
                f(*coord);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageSampleDrefImplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            }
            | Self::ImageSampleDrefExplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            }
            | Self::ImageDrefGather {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                f(*sampled_image);
                f(*coord);
                f(*dref);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageFetch {
                image,
                coord,
                operands,
            }
            | Self::ImageRead {
                image,
                coord,
                operands,
            } => {
                f(*image);
                f(*coord);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageWrite {
                image,
                coord,
                texel,
                operands,
            } => {
                f(*image);
                f(*coord);
                f(*texel);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageTexelPointer {
                image_ptr,
                coord,
                sample,
            } => {
                f(*image_ptr);
                f(*coord);
                f(*sample);
            }
            Self::ImageQuerySizeLod { image, lod } => {
                f(*image);
                f(*lod);
            }
            Self::ImageQueryLod {
                sampled_image,
                coord,
            } => {
                f(*sampled_image);
                f(*coord);
            }
            Self::ImageGather {
                sampled_image,
                coord,
                component,
                operands,
            } => {
                f(*sampled_image);
                f(*coord);
                f(*component);
                visit_img_ops(operands, &mut f);
            }
            Self::SetMeshOutputsEXT {
                vertex_count,
                primitive_count,
            } => {
                f(*vertex_count);
                f(*primitive_count);
            }
            Self::FmaKHR { a, b, c } => {
                f(*a);
                f(*b);
                f(*c);
            }
        }
    }
}

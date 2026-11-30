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

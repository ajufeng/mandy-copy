//! Arena-indexed typed SSA IR, capability-driven specialization keys, and structural verifier
//! for the Leonida Rust Vulkan SPIR-V 1.5 shader recompiler.

#![forbid(unsafe_code)]

pub mod builder;
pub mod caps;
pub mod hash;
pub mod ir;
pub mod op;
pub mod types;
pub mod verify;
mod verify_cfg;
mod verify_types;

pub use builder::IrBuilder;
pub use caps::{
    COMPILER_ABI_VERSION, DepthQuantMode, DescriptorHashMode, DescriptorTableMode, FmaMode,
    FloatControlsConfig, PsoSpecParams, PushConstantTier, SPEC_ID_DEPTH_BIAS, SPEC_ID_DEPTH_CLAMP,
    SPEC_ID_DEPTH_SLOPE, SPEC_ID_HDR_CLAMP_MAX, ScheduleMode, ShaderClockMode, ShaderStage,
    SpecKeyDigest, SpecializationKey, SpirvVersion, StageLinkEntry, StageLinkMap,
    StageSubgroupGuarantee, TargetCaps, TargetCapsError, TsharpIndexMode, Wave64GraphicsPolicy,
    WaveLoweringMode, WaveSize,
};
pub use hash::blake3_hash;
pub use ir::{
    ConstValue, GlobalVar, InstFlags, IrBlock, IrFunction, IrInst, IrModule, LocalVar, MergeInfo,
    Op, SpecConstDefault, Terminator, ValueDef, ValueInfo, VarDecorations,
};
pub use types::{
    AddressingModel, BlockId, BuiltIn, ExecutionMode, FuncId, GlslOp, GroupOperation, ImageDim,
    ImageFormat, ImageOperands, ImageType, InstId, IrType, LoopControl, MemoryAccess, MemoryModel,
    MemorySemantics, Scope, SelectionControl, StorageClass, StructMember, StructType, TypeId,
    ValueId, VarId,
};
pub use verify::{VerifyError, verify_module};

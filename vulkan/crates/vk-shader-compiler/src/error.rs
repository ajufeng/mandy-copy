//! Error types for the RDNA2 -> SPIR-V 1.5 shader compiler.

use thiserror::Error;
use vk_rdna_decode::{ContainerError, DecodeError, Encoding, Opcode};
use vk_spv_emit::EmitError;
use vk_spv_ir::{TargetCapsError, VerifyError};

/// Every failure mode produced by [`crate::compile_program`] or [`crate::compile_bytes`].
///
/// Unsupported opcodes and forms always fail loudly with an explicit diagnostic rather than
/// being silently skipped.
#[derive(Debug, Error)]
pub enum CompileError {
    #[error("container parse error: {0}")]
    Container(#[from] ContainerError),

    #[error("RDNA2 ISA decode error: {0}")]
    Decode(#[from] DecodeError),

    #[error("capability/specialization error: {0}")]
    Caps(#[from] TargetCapsError),

    #[error("decoded shader program contains zero instructions")]
    EmptyProgram,

    #[error("CFG error at pc {pc:#x}: {detail}")]
    InvalidCfg { pc: u32, detail: String },

    #[error("unsupported RDNA2 opcode {opcode:?} ({encoding:?}) at pc {pc:#x}")]
    UnsupportedOpcode {
        pc: u32,
        encoding: Encoding,
        opcode: Opcode,
    },

    #[error("unsupported feature at pc {pc:#x}: {detail}")]
    UnsupportedFeature { pc: u32, detail: String },

    #[error("shared memory requirement ({required_bytes} B) exceeds device limit ({limit_bytes} B)")]
    SharedMemoryExceeded {
        required_bytes: u32,
        limit_bytes: u32,
    },

    #[error("incompatible specialization: {0}")]
    IncompatibleSpecialization(String),

    #[error("lowering error at pc {pc:#x}: {detail}")]
    Lowering { pc: u32, detail: String },

    #[error("IR verification failed: {0}")]
    IrVerify(#[from] VerifyError),

    #[error("SPIR-V binary emission/verification failed: {0}")]
    Emit(#[from] EmitError),
}

//! Stage 4 — Mandatory ordered IR passes.
//!
//! Strict pass order invariant:
//! 1. [`vmm_coherency`] — MUST run BEFORE [`lower_addr64`] so `MemoryModel::Vulkan`,
//!    `NonPrivatePointer`/`NonPrivateTexel`, and `0x6948` barrier semantics are attached before
//!    64-bit address lowering rewrites pointers.
//! 2. [`lower_addr64`] — Eliminates `U64` address arithmetic into `uvec2` (`OpIAddCarry` /
//!    `OpISubBorrow` + `OpBitcast` to `PhysicalStorageBuffer`) so ordinary shaders emit 0 `Int64`.
//! 3. [`peephole_dce`] — Safe integer/boolean/bitcast folding (NEVER float arithmetic) + DCE.

pub mod lower_addr64;
pub mod peephole_dce;
pub(crate) mod remap;
pub mod vmm_coherency;

use vk_spv_ir::{IrModule, SpecializationKey};

pub use vmm_coherency::VmmReport;

/// Summary produced by running all Stage 4 ordered IR passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassSummary {
    pub vmm: VmmReport,
    pub addr64_lowered: bool,
    pub dce_removed_insts: usize,
}

/// Runs all mandatory Stage 4 IR passes in strict order:
/// `vmm_coherency` -> `lower_addr64` -> `peephole_dce`.
pub fn run_all_passes(
    module: &mut IrModule,
    key: &SpecializationKey,
    has_coherent_mem_op: bool,
) -> PassSummary {
    // Pass 1: VMM coherency & 0x6948 barrier upgrade (STRICTLY BEFORE lower_addr64!).
    let vmm = vmm_coherency::run_vmm_coherency(module, has_coherent_mem_op);

    // Pass 2: 64-bit address lowering to uvec2 (eliminates Int64 capability on address DAGs).
    let addr64_lowered = if key.lower_addr64 {
        lower_addr64::run_lower_addr64(module)
    } else {
        false
    };

    // Pass 3: Safe integer/bitcast peephole folding & dead code elimination.
    let dce_removed_insts = peephole_dce::run_peephole_dce(module);

    PassSummary {
        vmm,
        addr64_lowered,
        dce_removed_insts,
    }
}

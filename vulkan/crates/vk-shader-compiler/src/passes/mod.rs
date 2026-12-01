//! Stage 4 — Mandatory ordered IR passes.
//!
//! Strict pass order invariant:
//! 1. [`vmm_coherency`] — MUST run BEFORE [`lower_addr64`] so `MemoryModel::Vulkan`,
//!    `NonPrivatePointer`/`NonPrivateTexel`, and `0x6948` barrier semantics are attached before
//!    64-bit address lowering rewrites pointers.
//! 2. [`lower_addr64`] — Eliminates `U64` address arithmetic into `uvec2` (`OpIAddCarry` /
//!    `OpISubBorrow` + `OpBitcast` to `PhysicalStorageBuffer`) so ordinary shaders emit 0 `Int64`.
//! 3. [`peephole_dce`] — Safe integer/boolean/bitcast folding (NEVER float arithmetic) + DCE.

pub mod cfg_simplify;
pub mod hoist_invariant;
pub mod local_mem_opt;
pub mod lower_addr64;
pub mod peephole_dce;
pub(crate) mod remap;
pub mod vmm_coherency;

use vk_spv_ir::{IrModule, SpecializationKey};

pub use cfg_simplify::CfgSimplifyStats;
pub use local_mem_opt::LocalMemOptStats;
pub use vmm_coherency::VmmReport;

/// Summary produced by running all Stage 4 ordered IR passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassSummary {
    pub vmm: VmmReport,
    pub hoisted_invariant_loads: usize,
    pub addr64_lowered: bool,
    pub local_mem: LocalMemOptStats,
    pub dce_removed_insts: usize,
    pub cfg_simplify: CfgSimplifyStats,
}

/// Runs all mandatory Stage 4 IR passes in strict order:
/// `vmm_coherency` -> `hoist_invariant` -> `lower_addr64` -> `local_mem_opt` -> `peephole_dce` -> `cfg_simplify`.
pub fn run_all_passes(
    module: &mut IrModule,
    key: &SpecializationKey,
    has_coherent_mem_op: bool,
) -> PassSummary {
    // Pass 1: VMM coherency & 0x6948 barrier upgrade (STRICTLY BEFORE lower_addr64!).
    let vmm = vmm_coherency::run_vmm_coherency(module, has_coherent_mem_op);

    // Pass 1.5: Hoist & deduplicate invocation-invariant PushConstant/Uniform/Input loads.
    let hoisted_invariant_loads = hoist_invariant::run_hoist_invariant(module);

    // Pass 2: 64-bit address lowering to uvec2 (eliminates Int64 capability on address DAGs).
    let addr64_lowered = if key.lower_addr64 {
        lower_addr64::run_lower_addr64(module)
    } else {
        false
    };

    // Pass 2.5: Function LocalVar load forwarding, global liveness DSE, pruned mem2reg, and pruning.
    let local_mem = local_mem_opt::run_local_mem_opt(module);

    // Pass 3: Safe integer/bitcast peephole folding & dead code elimination.
    let mut dce_removed_insts = peephole_dce::run_peephole_dce(module);

    // Pass 4: Structured CFG simplification (empty selection collapse, straight-line fusion, compaction).
    let cfg_simplify = cfg_simplify::run_cfg_simplify(module);
    if cfg_simplify.collapsed_selections > 0 || cfg_simplify.fused_blocks > 0 {
        dce_removed_insts += peephole_dce::run_peephole_dce(module);
    }

    PassSummary {
        vmm,
        hoisted_invariant_loads,
        addr64_lowered,
        local_mem,
        dce_removed_insts,
        cfg_simplify,
    }
}

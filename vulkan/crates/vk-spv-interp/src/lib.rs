//! Pure-Rust SPIR-V 1.5 binary execution VM for zero-GPU semantic & differential testing.
//!
//! Features:
//! - Binary SPIR-V 1.5 decoding with zero panics on malformed input ([`decode::ParsedModule`])
//! - Multi-invocation lockstep execution across structured CFG (`OpPhi`, `OpFunctionCall`,
//!   `OpControlBarrier`, `OpMemoryBarrier`)
//! - Configurable wave size (`32` | `64`), partial-wave absent-lane Poisoning, 2x2 pixel quads,
//!   and BOTH helper-lane ballot policies ([`HelperBallotPolicy::StrictNonHelperZero`] and
//!   [`HelperBallotPolicy::RadvHelperOne`])
//! - Simulated GPU memory spaces (`PhysicalStorageBuffer`, `StorageBuffer`, `Workgroup` LDS
//!   with optional race/barrier checking, `PushConstant`, `Uniform` / `TailUbo128`, `ImageData`
//!   incl. `R64ui` Binding 29 64-bit atomics, and `MeshOutput`)

#![forbid(unsafe_code)]

pub mod alu;
pub mod alu_extra;
pub mod decode;
pub mod decode_layout;
pub mod exec;
pub mod exec_atomic;
pub mod exec_mem;
pub mod exec_step;
pub mod glsl;
pub mod image;
pub mod memory;
pub mod spv_const;
pub mod subgroup;
pub mod value;
pub mod workgroup;

use rustc_hash::FxHashMap;
use thiserror::Error;

pub use decode::{ParsedModule, SpecOverride};
pub use exec::LaunchInvocation;
pub use memory::{DispatchEnv, FlatBuffer, GeometryOutput, ImageData, MemoryState, MeshOutput};
pub use subgroup::HelperBallotPolicy;
pub use value::{Addr, ImageRef, PointerVal, SamplerRef, Scalar, Value, f16_to_f32, f32_to_f16};

/// Errors produced by binary decoding or shader execution in `vk-spv-interp`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum InterpError {
    #[error("SPIR-V decode error: {0}")]
    Decode(String),
    #[error("unsupported SPIR-V opcode {opcode} at word {word_offset}")]
    UnsupportedOpcode { opcode: u16, word_offset: usize },
    #[error("unsupported extended instruction {ext}#{op}")]
    UnsupportedExtInst { ext: String, op: u32 },
    #[error("type mismatch in {context}: {detail}")]
    TypeMismatch { context: &'static str, detail: String },
    #[error("missing entry point '{0}'")]
    MissingEntryPoint(String),
    #[error("missing SPIR-V ID %{0}")]
    MissingId(u32),
    #[error("out-of-bounds access in {space} at 0x{addr:X} (size {size}, limit {limit})")]
    OutOfBounds {
        space: &'static str,
        addr: u64,
        size: usize,
        limit: usize,
    },
    #[error("misaligned access in {space} at 0x{addr:X} (required alignment {align})")]
    MisalignedAccess {
        space: &'static str,
        addr: u64,
        align: u32,
    },
    #[error("poison value trapped in {context} on lane {lane}")]
    PoisonTrap { context: &'static str, lane: u32 },
    #[error("workgroup memory race at offset 0x{addr:X} between lane {writer_lane} and lane {reader_lane}")]
    WorkgroupRace {
        addr: u64,
        writer_lane: u32,
        reader_lane: u32,
    },
    #[error("step fuel exhausted ({steps} > limit {limit})")]
    FuelExhausted { steps: u64, limit: u64 },
    #[error("divergent control barrier ({arrived} arrived, {expected} expected)")]
    BarrierDivergence { arrived: usize, expected: usize },
    #[error("invalid interpreter configuration: {0}")]
    InvalidConfig(String),
    #[error("OpUnreachable executed on lane {lane}")]
    UnreachableExecuted { lane: u32 },
}

/// Execution configuration for `vk-spv-interp`.
#[derive(Clone, Debug)]
pub struct InterpConfig {
    /// Physical subgroup width (`32` or `64`).
    pub subgroup_size: u32,
    /// Helper-lane ballot / vote / reduction participation policy.
    pub helper_ballot_policy: HelperBallotPolicy,
    /// Optional explicit active-lane count for partial-wave testing (e.g. `Some(5)` in wave32/64).
    /// When `None`, launches the full workgroup `local_size.x * local_size.y * local_size.z`.
    pub active_lanes: Option<u32>,
    /// Maximum lockstep instruction steps before returning [`InterpError::FuelExhausted`].
    pub fuel_limit: u64,
    /// Enable Workgroup (LDS) data-race detection across `OpControlBarrier` epochs.
    pub check_workgroup_races: bool,
    /// If `true`, storing `Value::Poison` into flat memory traps immediately instead of
    /// propagating per-byte poison flags.
    pub trap_on_poison_store: bool,
    /// Optional entry-point name (defaults to the first `OpEntryPoint`).
    pub entry_point: Option<String>,
}

impl Default for InterpConfig {
    fn default() -> Self {
        Self {
            subgroup_size: 32,
            helper_ballot_policy: HelperBallotPolicy::StrictNonHelperZero,
            active_lanes: None,
            fuel_limit: 1_000_000,
            check_workgroup_races: false,
            trap_on_poison_store: false,
            entry_point: None,
        }
    }
}

/// Per-invocation execution summary returned inside [`ExecResult`].
#[derive(Clone, Debug)]
pub struct InvocationResult {
    pub index: usize,
    pub lane_id: u32,
    pub subgroup_id: u32,
    pub local_id: [u32; 3],
    pub global_id: [u32; 3],
    pub is_helper: bool,
    pub killed: bool,
    pub location_outputs: FxHashMap<u32, Value>,
    pub frag_depth: Option<f32>,
    pub final_values: FxHashMap<u32, Value>,
}

/// Complete output of a shader dispatch execution.
#[derive(Clone, Debug)]
pub struct ExecResult {
    pub steps: u64,
    pub invocations: Vec<InvocationResult>,
    pub memory: MemoryState,
}

/// Executes a binary SPIR-V compute shader workgroup (supporting partial waves via
/// `config.active_lanes`).
pub fn run_compute(
    spv_words: &[u32],
    config: &InterpConfig,
    env: &DispatchEnv,
) -> Result<ExecResult, InterpError> {
    let module = ParsedModule::parse(spv_words)?;
    let ep = module.find_entry_point(config.entry_point.as_deref())?;
    let local_size = module.local_size(ep.func_id);
    let full_count = local_size[0]
        .saturating_mul(local_size[1])
        .saturating_mul(local_size[2]);
    let launch_count = config.active_lanes.unwrap_or(full_count);
    let launches = build_workgroup_launches(local_size, launch_count, config.subgroup_size, env.workgroup_id);
    exec::execute_module(&module, config.entry_point.as_deref(), config, env, &launches)
}

/// Executes a binary SPIR-V fragment shader on a 2x2 pixel quad with configurable per-pixel
/// helper mask (`helper_mask[i] == true` marks pixel `i` in `[(0,0), (1,0), (0,1), (1,1)]` as
/// an initial helper invocation).
pub fn run_fragment_quad(
    spv_words: &[u32],
    config: &InterpConfig,
    env: &DispatchEnv,
    helper_mask: [bool; 4],
) -> Result<ExecResult, InterpError> {
    let module = ParsedModule::parse(spv_words)?;
    let mut launches = Vec::with_capacity(4);
    for q in 0..4u32 {
        let px = (q & 1) as f32 + 0.5;
        let py = ((q >> 1) & 1) as f32 + 0.5;
        let frag_coord = env
            .frag_coords
            .get(&q)
            .copied()
            .unwrap_or([px, py, 0.5, 1.0]);
        launches.push(LaunchInvocation {
            lane_id: q,
            subgroup_id: 0,
            local_id: [q, 0, 0],
            global_id: [q, 0, 0],
            local_index: q,
            frag_coord,
            is_helper: helper_mask[q as usize],
        });
    }
    exec::execute_module(&module, config.entry_point.as_deref(), config, env, &launches)
}

/// Executes a binary SPIR-V `MeshEXT` shader workgroup, capturing `OpSetMeshOutputsEXT`,
/// `CullPrimitiveEXT`, vertex positions/outputs, and primitive indices in `result.memory.mesh_output`.
pub fn run_mesh(
    spv_words: &[u32],
    config: &InterpConfig,
    env: &DispatchEnv,
) -> Result<ExecResult, InterpError> {
    let module = ParsedModule::parse(spv_words)?;
    let ep = module.find_entry_point(config.entry_point.as_deref())?;
    let local_size = module.local_size(ep.func_id);
    let full_count = local_size[0]
        .saturating_mul(local_size[1])
        .saturating_mul(local_size[2]);
    let launch_count = config.active_lanes.unwrap_or(full_count);
    let launches = build_workgroup_launches(local_size, launch_count, config.subgroup_size, env.workgroup_id);
    exec::execute_module(&module, config.entry_point.as_deref(), config, env, &launches)
}

fn build_workgroup_launches(
    local_size: [u32; 3],
    launch_count: u32,
    subgroup_size: u32,
    workgroup_id: [u32; 3],
) -> Vec<LaunchInvocation> {
    let lx = local_size[0].max(1);
    let ly = local_size[1].max(1);
    let sg = subgroup_size.max(1);
    let mut launches = Vec::with_capacity(launch_count as usize);
    for idx in 0..launch_count {
        let x = idx % lx;
        let y = (idx / lx) % ly;
        let z = idx / (lx * ly);
        let gx = workgroup_id[0] * lx + x;
        let gy = workgroup_id[1] * ly + y;
        let gz = workgroup_id[2] * local_size[2].max(1) + z;
        launches.push(LaunchInvocation {
            lane_id: idx % sg,
            subgroup_id: idx / sg,
            local_id: [x, y, z],
            global_id: [gx, gy, gz],
            local_index: idx,
            frag_coord: [0.0; 4],
            is_helper: false,
        });
    }
    launches
}

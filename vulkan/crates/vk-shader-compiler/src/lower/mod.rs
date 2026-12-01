//! Stage 3 — Typed SSA lowering driver (`LowerCtx`), register file, operand helpers,
//! `ValuMods`, structured CFG emission, and dispatch into `scalar`, `valu`, and `mem`.

pub mod bvh;
mod bvh_rtz;
mod gs_io;
pub mod mem;
mod mem_bounds;
mod mem_ds_exp;
mod mem_ds_ext;
mod mem_format;
mod mem_format_fns;
mod mem_format_ops;
mod mem_format_tables;
mod mem_vmem_ext;
pub mod mimg;
mod mimg_atomic;
mod mimg_coords;
mod mimg_desc;
mod mimg_float;
mod mimg_sample;
mod prologue;
pub mod ps_io;
mod ps_io_epilogue;
mod regfile;
mod rounds;
pub mod scalar;
mod scalar_ops;
pub mod valu;
mod valu_cmp;
mod valu_div;
mod valu_ext;
mod valu_f16;
mod valu_f64;
mod valu_helpers;
mod valu_int;
mod valu_packed;
pub mod vintrp;

use rustc_hash::{FxHashMap, FxHashSet};
use vk_rdna_decode::{
    DecodedProgram, Encoding, MachineInst,
};
use vk_spv_ir::{
    AddressingModel, InstFlags, IrBuilder, LoopControl, MemoryAccess, Op, ScheduleMode,
    SelectionControl, ShaderStage, SpecializationKey, ValueId, WaveSize,
};

use crate::abi::ShaderAbi;
use crate::cfg::{BranchCond, CfgAnalysis, CfgTerm, RegionNode};
use crate::error::CompileError;
use crate::wave::{WaveLowering, WaveOps, WaveState};

const NUM_SGPRS: usize = 106;
const NUM_VGPRS: usize = 256;

#[derive(Clone, Copy)]
struct LoopTargets {
    header: usize,
    exit: Option<usize>,
    cont_blk: vk_spv_ir::BlockId,
    merge_blk: vk_spv_ir::BlockId,
}

/// Mutable SSA lowering context shared across `scalar`, `valu`, and `mem`.
pub struct LowerCtx<'a> {
    pub program: &'a DecodedProgram,
    pub cfg: &'a CfgAnalysis,
    pub key: &'a SpecializationKey,
    pub b: IrBuilder,
    pub abi: ShaderAbi,
    pub wave: WaveLowering,
    pub wave_state: WaveState,
    /// Set to `true` whenever a `PhysicalStorageBuffer` access is emitted.
    pub uses_psb: bool,
    /// Tracks whether `glc`/`dlc` memory accesses were emitted (consumed by `vmm_coherency`).
    pub has_coherent_mem_op: bool,
    /// Tracks whether any buffer/global/storage-image/LDS write was emitted.
    pub has_mem_write: bool,
    /// Optional per-instruction DPP16 destination write enable (`row_mask && bank_mask && bound_ctrl`).
    pub dpp_write_en: Option<ValueId>,
    /// Tracks whether any `s_barrier` or workgroup barrier was emitted.
    pub has_barrier: bool,
    /// Constant-propagated compile-time literal `S#` sampler descriptors seen during lowering.
    pub literal_samplers: Vec<[u32; 4]>,
    /// Pre-lowering set of `image_load*`/`image_msaa_load` instruction indices proven float-only.
    pub(crate) float_only_image_loads: FxHashSet<usize>,
    /// Diagnostics/warnings emitted during lowering (e.g., unhandled `SpecialReg` fallbacks).
    pub warnings: Vec<String>,
    /// SGPRs written exactly once in the entire program by a constant `s_mov_b32`.
    pub(crate) single_const_sgprs: [Option<u32>; NUM_SGPRS],
    /// SGPRs written by any instruction in the program (for root user-SGPR write-slot tracing).
    pub(crate) written_sgprs: [bool; NUM_SGPRS],
    /// Statically traced root user-SGPR byte offsets of buffer writes.
    pub buf_write_slots: Vec<u32>,
    /// Set to `true` if any buffer/global/flat write cannot be statically traced to a root slot.
    pub buf_write_dynamic: bool,
    /// Pre-lowering Fragment shader analysis (`PerVertexKHR`, `Flat`, `vm`/`col` latches).
    pub ps_analysis: ps_io::PsAnalysis,
    /// Runtime Fragment shader state (inputs, barycentrics, `vm`/`col` export latches).
    pub ps_state: ps_io::PsRuntimeState,
    /// Runtime Geometry shader state (`%gs_stage`, `%gs_emitted`, input/output vars).
    pub gs_state: gs_io::GsRuntimeState,
    /// Backing `StorageClass::Function` locals allocated lazily for cross-block registers.
    sgpr_vars: Vec<Option<ValueId>>,
    vgpr_vars: Vec<Option<ValueId>>,
    /// Lazily allocated function-local mirror `(arr_var, arr_len, max_used_vgpr)` for relative VGPR indexing.
    pub(crate) vgpr_rel_arr: Option<(ValueId, u32, u8)>,
    ttmp_vars: [Option<ValueId>; 16],
    vcc_lo_var: ValueId,
    vcc_hi_var: ValueId,
    active_var: ValueId,
    scc_var: ValueId,
    m0_var: ValueId,
    /// Intra-block SSA register caches (flushed & invalidated at CFG join/loop boundaries).
    ssa_cache_block: Option<(vk_spv_ir::FuncId, vk_spv_ir::BlockId)>,
    sgpr_ssa: FxHashMap<u8, ValueId>,
    vgpr_ssa: FxHashMap<u8, ValueId>,
    vcc_lo_ssa: Option<ValueId>,
    vcc_hi_ssa: Option<ValueId>,
    active_ssa: Option<ValueId>,
    scc_ssa: Option<ValueId>,
    m0_ssa: Option<ValueId>,
}

impl<'a> LowerCtx<'a> {
    /// Constructs a fresh lowering context and emits the stage entry prologue.
    pub fn new(
        program: &'a DecodedProgram,
        cfg: &'a CfgAnalysis,
        key: &'a SpecializationKey,
        abi_meta: crate::abi::ProgramMeta,
    ) -> Result<Self, CompileError> {
        let mut b = IrBuilder::new(key.stage, "main");
        let ps_analysis = ps_io::PsAnalysis::analyze(program, &abi_meta, key);
        let float_only_image_loads =
            mimg_float::analyze_float_only_image_loads(program, cfg, &abi_meta);
        let abi = ShaderAbi::init(&mut b, abi_meta, key, cfg)?;
        let wave = WaveLowering::from_mode(key.wave_mode);
        let mut wave_state = WaveState::init(&mut b, &abi, key)?;
        if ps_analysis.has_vm_export {
            wave_state.uses_demote = true;
        }

        let u32_ty = b.ty_u32();
        let bool_ty = b.ty_bool();
        let (_, vcc_lo_var) = b.add_local_var(u32_ty, Some("vcc_lo"));
        let (_, vcc_hi_var) = b.add_local_var(u32_ty, Some("vcc_hi"));
        let (_, active_var) = b.add_local_var(bool_ty, Some("active"));
        let (_, scc_var) = b.add_local_var(bool_ty, Some("scc"));
        let (_, m0_var) = b.add_local_var(u32_ty, Some("m0"));

        let (single_const_sgprs, written_sgprs) = scan_sgpr_const_defs(program);
        let literal_samplers = prescan_literal_samplers(program, &single_const_sgprs);

        let mut ctx = Self {
            program,
            cfg,
            key,
            b,
            abi,
            wave,
            wave_state,
            uses_psb: false,
            has_coherent_mem_op: false,
            has_mem_write: false,
            dpp_write_en: None,
            has_barrier: cfg.has_barrier,
            literal_samplers,
            float_only_image_loads,
            warnings: Vec::new(),
            single_const_sgprs,
            written_sgprs,
            buf_write_slots: Vec::new(),
            buf_write_dynamic: false,
            ps_analysis,
            ps_state: ps_io::PsRuntimeState::default(),
            gs_state: gs_io::GsRuntimeState::default(),
            sgpr_vars: vec![None; NUM_SGPRS],
            vgpr_vars: vec![None; NUM_VGPRS],
            vgpr_rel_arr: None,
            ttmp_vars: [None; 16],
            vcc_lo_var,
            vcc_hi_var,
            active_var,
            scc_var,
            m0_var,
            ssa_cache_block: None,
            sgpr_ssa: FxHashMap::default(),
            vgpr_ssa: FxHashMap::default(),
            vcc_lo_ssa: None,
            vcc_hi_ssa: None,
            active_ssa: None,
            scc_ssa: None,
            m0_ssa: None,
        };

        ctx.emit_entry_prologue();
        Ok(ctx)
    }

    /// Records a buffer write target for `ShaderManifest::buffer_write_slots`, validating
    /// against each stage's user-SGPR push-constant layout (Mesh `s3` / `s[8..15]` / `s[16..31]`
    /// and Compute `COMPUTE_PGM_RSRC2` system SGPRs).
    pub(crate) fn record_buffer_write_vsharp(&mut self, vsharp_op: vk_rdna_decode::Operand) {
        if let vk_rdna_decode::OperandKind::Sgpr { reg, .. } = vsharp_op.kind() {
            let r = usize::from(reg);
            if r + 4 <= 32 && (r..r + 4).all(|i| !self.written_sgprs[i]) {
                let pc_byte_off = match self.key.stage {
                    ShaderStage::Mesh => {
                        // Mesh prologue (`lower/prologue.rs`): `s0..s2` & `s4..s7` map to `pc[r]`
                        // (`s3` is `MERGED_WAVE_INFO`), `s8..s15` are zero-initialized, and
                        // `s16..s31` map to `pc[r - 8]`.
                        if r + 4 <= 8 && !(r..r + 4).contains(&3) {
                            Some(u32::from(reg) * 4)
                        } else if (16..=28).contains(&r) {
                            Some((u32::from(reg) - 8) * 4)
                        } else {
                            None
                        }
                    }
                    ShaderStage::Compute => {
                        let user_limit = if let Some(rsrc2) = self.abi.meta.compute_rsrc2 {
                            let has_sys = (rsrc2 & 0x0780) != 0;
                            let has_user = ((rsrc2 >> 1) & 0x1F) != 0;
                            if has_sys || has_user {
                                usize::from(self.abi.meta.user_sgprs).min(32)
                            } else {
                                32
                            }
                        } else {
                            32
                        };
                        if r + 4 <= user_limit {
                            Some(u32::from(reg) * 4)
                        } else {
                            None
                        }
                    }
                    _ => Some(u32::from(reg) * 4),
                };
                if let Some(byte_off) = pc_byte_off {
                    self.buf_write_slots.push(byte_off);
                    return;
                }
            }
        }
        self.buf_write_dynamic = true;
    }

    /// Lowers the entire structured CFG according to the pre-lowering [`ScheduleMode`] and
    /// emits the stage epilogue.
    pub fn lower_program(&mut self) -> Result<(), CompileError> {
        match self.cfg.schedule_mode {
            ScheduleMode::BarrierRounds => {
                self.lower_barrier_rounds()?;
            }
            ScheduleMode::Wave64EmulateRounds => {
                if self.cfg.blocks.len() > 1 {
                    self.lower_barrier_rounds()?;
                } else {
                    let tree = self.cfg.region_tree.clone();
                    self.lower_region_list(&tree, None)?;
                }
            }
            ScheduleMode::DirectStructured => {
                let tree = self.cfg.region_tree.clone();
                self.lower_region_list(&tree, None)?;
            }
        }

        // Ensure the final block has a valid terminator and stage epilogue.
        let cur = self.b.current_block();
        if self.b.module().func(self.b.current_func()).block(cur).terminator.is_none() {
            if self.key.stage == ShaderStage::Mesh {
                self.abi.emit_mesh_epilogue(&mut self.b);
            } else if self.key.stage == ShaderStage::Fragment {
                ps_io::emit_ps_epilogue(self);
            }
            self.b.ret();
        }
        if self.uses_psb {
            let mem_model = self.b.module().memory_model;
            self.b
                .set_memory_model(AddressingModel::PhysicalStorageBuffer64, mem_model);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Structured CFG Lowering
    // -----------------------------------------------------------------------

    fn lower_region_list(
        &mut self,
        nodes: &[RegionNode],
        enclosing_loop: Option<LoopTargets>,
    ) -> Result<(), CompileError> {
        for node in nodes {
            if self.cur_block_terminated() {
                break;
            }
            match node {
                RegionNode::Block(bid) => {
                    self.lower_basic_block_body(*bid)?;
                    match self.cfg.blocks[*bid].term {
                        CfgTerm::EndPgm => {
                            if self.key.stage == ShaderStage::Mesh {
                                self.abi.emit_mesh_epilogue(&mut self.b);
                            } else if self.key.stage == ShaderStage::Fragment {
                                ps_io::emit_ps_epilogue(self);
                            }
                            self.b.ret();
                        }
                        CfgTerm::CondBranch {
                            cond,
                            taken,
                            fallthrough,
                        } => {
                            if let Some(lt) = enclosing_loop {
                                let cond_val = self.eval_branch_cond(cond);
                                self.invalidate_ssa_cache();
                                let t_blk = if taken == lt.header {
                                    lt.cont_blk
                                } else {
                                    lt.merge_blk
                                };
                                let f_blk = if fallthrough == lt.header {
                                    lt.cont_blk
                                } else {
                                    lt.merge_blk
                                };
                                self.b.branch_cond(cond_val, t_blk, f_blk);
                            }
                        }
                        CfgTerm::Fallthrough(next) | CfgTerm::Jump(next) => {
                            if let Some(lt) = enclosing_loop {
                                if lt.exit == Some(next) {
                                    self.invalidate_ssa_cache();
                                    self.b.branch(lt.merge_blk);
                                } else if next == lt.header {
                                    self.invalidate_ssa_cache();
                                    self.b.branch(lt.cont_blk);
                                }
                            }
                        }
                        CfgTerm::Call { .. } | CfgTerm::IndirectReturn { .. } => {}
                    }
                }
                RegionNode::Selection {
                    header,
                    cond,
                    then_region,
                    else_region,
                } => {
                    self.lower_basic_block_body(*header)?;
                    if then_region.is_empty() && else_region.is_empty() {
                        continue;
                    }
                    // Flush SSA cache before branching so both arms see consistent Function vars
                    // and no value defined inside an arm escapes across OpSelectionMerge.
                    if then_region.is_empty() {
                        // Invert `cond` when `then` is empty so `s_cbranch_execz` / `scc0` / `vccz`
                        // avoids an extra `OpLogicalNot` and jumps directly to `merge_blk`.
                        let inv_cond = match *cond {
                            BranchCond::Scc0 => BranchCond::Scc1,
                            BranchCond::Scc1 => BranchCond::Scc0,
                            BranchCond::VccZ => BranchCond::VccNz,
                            BranchCond::VccNz => BranchCond::VccZ,
                            BranchCond::ExecZ => BranchCond::ExecNz,
                            BranchCond::ExecNz => BranchCond::ExecZ,
                        };
                        let run_else = self.eval_branch_cond(inv_cond);
                        self.invalidate_ssa_cache();

                        let else_blk = self.b.create_block(Some("sel_else"));
                        let merge_blk = self.b.create_block(Some("sel_merge"));
                        self.b.selection_merge(merge_blk, SelectionControl::None);
                        self.b.branch_cond(run_else, else_blk, merge_blk);

                        self.b.switch_to_block(else_blk);
                        self.invalidate_ssa_cache();
                        self.lower_region_list(else_region, enclosing_loop)?;
                        if !self.cur_block_terminated() {
                            self.b.branch(merge_blk);
                        }
                        self.invalidate_ssa_cache();

                        self.b.switch_to_block(merge_blk);
                        self.invalidate_ssa_cache();
                    } else if else_region.is_empty() {
                        let cond_val = self.eval_branch_cond(*cond);
                        self.invalidate_ssa_cache();

                        let then_blk = self.b.create_block(Some("sel_then"));
                        let merge_blk = self.b.create_block(Some("sel_merge"));
                        self.b.selection_merge(merge_blk, SelectionControl::None);
                        self.b.branch_cond(cond_val, then_blk, merge_blk);

                        self.b.switch_to_block(then_blk);
                        self.invalidate_ssa_cache();
                        self.lower_region_list(then_region, enclosing_loop)?;
                        if !self.cur_block_terminated() {
                            self.b.branch(merge_blk);
                        }
                        self.invalidate_ssa_cache();

                        self.b.switch_to_block(merge_blk);
                        self.invalidate_ssa_cache();
                    } else {
                        let cond_val = self.eval_branch_cond(*cond);
                        self.invalidate_ssa_cache();

                        let then_blk = self.b.create_block(Some("sel_then"));
                        let else_blk = self.b.create_block(Some("sel_else"));
                        let merge_blk = self.b.create_block(Some("sel_merge"));

                        self.b.selection_merge(merge_blk, SelectionControl::None);
                        self.b.branch_cond(cond_val, then_blk, else_blk);

                        let mut merge_has_pred = false;
                        self.b.switch_to_block(then_blk);
                        self.invalidate_ssa_cache();
                        self.lower_region_list(then_region, enclosing_loop)?;
                        if !self.cur_block_terminated() {
                            self.b.branch(merge_blk);
                            merge_has_pred = true;
                        }
                        self.invalidate_ssa_cache();

                        self.b.switch_to_block(else_blk);
                        self.lower_region_list(else_region, enclosing_loop)?;
                        if !self.cur_block_terminated() {
                            self.b.branch(merge_blk);
                            merge_has_pred = true;
                        }
                        self.invalidate_ssa_cache();

                        self.b.switch_to_block(merge_blk);
                        self.invalidate_ssa_cache();
                        if !merge_has_pred {
                            self.b.unreachable();
                        }
                    }
                }
                RegionNode::Loop { header, exit, body } => {
                    self.invalidate_ssa_cache();
                    let u32_ty = self.b.ty_u32();
                    let trip_var = if self.key.loop_limit > 0 {
                        let c0 = self.b.const_u32(0);
                        let cur_func = self.b.current_func();
                        let (_, v) = self.b.module_mut().add_local_var(
                            cur_func,
                            u32_ty,
                            Some("loop_trip".to_string()),
                            Some(c0),
                        );
                        self.b.store(v, c0, MemoryAccess::NONE);
                        Some(v)
                    } else {
                        None
                    };

                    let hdr_blk = self.b.create_block(Some("loop_hdr"));
                    let body_blk = self.b.create_block(Some("loop_body"));
                    let cont_blk = self.b.create_block(Some("loop_cont"));
                    let merge_blk = self.b.create_block(Some("loop_merge"));

                    self.b.branch(hdr_blk);

                    self.b.switch_to_block(hdr_blk);
                    self.b.loop_merge(merge_blk, cont_blk, LoopControl::None);
                    if let Some(tv) = trip_var {
                        let cur_trip = self.b.load(u32_ty, tv, MemoryAccess::NONE, InstFlags::NONE);
                        let lim = self.b.const_u32(self.key.loop_limit);
                        let ok = self.b.uless_than(cur_trip, lim);
                        self.b.branch_cond(ok, body_blk, merge_blk);
                    } else {
                        self.b.branch(body_blk);
                    }

                    self.b.switch_to_block(body_blk);
                    self.invalidate_ssa_cache();
                    let lt = LoopTargets {
                        header: *header,
                        exit: *exit,
                        cont_blk,
                        merge_blk,
                    };
                    self.lower_region_list(body, Some(lt))?;
                    if !self.cur_block_terminated() {
                        self.invalidate_ssa_cache();
                        self.b.branch(cont_blk);
                    }

                    self.b.switch_to_block(cont_blk);
                    if let Some(tv) = trip_var {
                        let cur_trip = self.b.load(u32_ty, tv, MemoryAccess::NONE, InstFlags::NONE);
                        let c1 = self.b.const_u32(1);
                        let next_trip = self.b.iadd(cur_trip, c1);
                        self.b.store(tv, next_trip, MemoryAccess::NONE);
                    }
                    self.b.branch(hdr_blk);

                    self.b.switch_to_block(merge_blk);
                    self.invalidate_ssa_cache();
                }
                RegionNode::LoopBreak => {
                    if let Some(lt) = enclosing_loop {
                        self.invalidate_ssa_cache();
                        self.b.branch(lt.merge_blk);
                    }
                }
                RegionNode::LoopContinue => {
                    if let Some(lt) = enclosing_loop {
                        self.invalidate_ssa_cache();
                        self.b.branch(lt.cont_blk);
                    }
                }
                RegionNode::DispatchLoop { blocks } => {
                    self.lower_dispatch_loop(blocks)?;
                }
                RegionNode::LocalDispatchLoop {
                    entry,
                    blocks,
                    exits,
                } => {
                    self.lower_local_dispatch_loop(*entry, blocks, exits, enclosing_loop)?;
                }
            }
        }
        Ok(())
    }

    fn lower_dispatch_loop(&mut self, blocks: &[usize]) -> Result<(), CompileError> {
        self.invalidate_ssa_cache();
        let u32_ty = self.b.ty_u32();
        let (_, pc_var) = self.b.add_local_var(u32_ty, Some("disp_pc"));
        let (_, trip_var) = self.b.add_local_var(u32_ty, Some("disp_trip"));
        let c0 = self.b.const_u32(0);
        let c_done = self.b.const_u32(u32::MAX);
        self.b.store(pc_var, c0, MemoryAccess::NONE);
        self.b.store(trip_var, c0, MemoryAccess::NONE);

        let hdr_blk = self.b.create_block(Some("disp_hdr"));
        let body_blk = self.b.create_block(Some("disp_body"));
        let cont_blk = self.b.create_block(Some("disp_cont"));
        let merge_blk = self.b.create_block(Some("disp_merge"));
        let sw_merge = self.b.create_block(Some("disp_sw_merge"));
        let sw_default = self.b.create_block(Some("disp_sw_default"));

        self.b.branch(hdr_blk);

        self.b.switch_to_block(hdr_blk);
        let cur_pc = self.b.load(u32_ty, pc_var, MemoryAccess::NONE, InstFlags::NONE);
        let bool_ty = self.b.ty_bool();
        let not_done = self
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(cur_pc, c_done));
        let keep_going = if self.key.loop_limit > 0 {
            let cur_trip = self.b.load(u32_ty, trip_var, MemoryAccess::NONE, InstFlags::NONE);
            let lim = self.b.const_u32(self.key.loop_limit);
            let under_lim = self.b.uless_than(cur_trip, lim);
            self.b.emit_val(
                bool_ty,
                InstFlags::NONE,
                Op::LogicalAnd(not_done, under_lim),
            )
        } else {
            not_done
        };
        self.b.loop_merge(merge_blk, cont_blk, LoopControl::None);
        self.b.branch_cond(keep_going, body_blk, merge_blk);

        let mut case_targets = Vec::with_capacity(blocks.len());
        let mut case_blks = Vec::with_capacity(blocks.len());
        for &bid in blocks {
            let name = format!("disp_b{bid}");
            let cb = self.b.create_block(Some(&name));
            case_targets.push((bid as u32, cb));
            case_blks.push((bid, cb));
        }

        self.b.switch_to_block(body_blk);
        self.b.selection_merge(sw_merge, SelectionControl::None);
        self.b.switch(cur_pc, sw_default, &case_targets);

        for (bid, cb) in case_blks {
            self.b.switch_to_block(cb);
            self.invalidate_ssa_cache();
            self.lower_basic_block_body(bid)?;
            let next_pc = match self.cfg.blocks[bid].term {
                CfgTerm::Fallthrough(s) | CfgTerm::Jump(s) => self.b.const_u32(s as u32),
                CfgTerm::CondBranch {
                    cond,
                    taken,
                    fallthrough,
                } => {
                    let cv = self.eval_branch_cond(cond);
                    let t = self.b.const_u32(taken as u32);
                    let f = self.b.const_u32(fallthrough as u32);
                    self.b.select(cv, t, f)
                }
                CfgTerm::Call {
                    target,
                    ret_pc,
                    link_dst,
                    ..
                } => {
                    self.write_pc_offset_to_reg(link_dst, ret_pc);
                    self.b.const_u32(target as u32)
                }
                CfgTerm::IndirectReturn { src } => self.resolve_indirect_return_pc(src, c_done),
                CfgTerm::EndPgm => c_done,
            };
            self.b.store(pc_var, next_pc, MemoryAccess::NONE);
            self.invalidate_ssa_cache();
            self.b.branch(sw_merge);
        }

        self.b.switch_to_block(sw_default);
        self.b.store(pc_var, c_done, MemoryAccess::NONE);
        self.b.branch(sw_merge);

        self.b.switch_to_block(sw_merge);
        self.b.branch(cont_blk);

        self.b.switch_to_block(cont_blk);
        let cur_trip = self.b.load(u32_ty, trip_var, MemoryAccess::NONE, InstFlags::NONE);
        let c1 = self.b.const_u32(1);
        let next_trip = self.b.iadd(cur_trip, c1);
        self.b.store(trip_var, next_trip, MemoryAccess::NONE);
        self.b.branch(hdr_blk);

        self.b.switch_to_block(merge_blk);
        self.invalidate_ssa_cache();
        Ok(())
    }

    fn lower_local_dispatch_loop(
        &mut self,
        entry: usize,
        blocks: &[usize],
        exits: &[(usize, Vec<RegionNode>)],
        enclosing_loop: Option<LoopTargets>,
    ) -> Result<(), CompileError> {
        self.invalidate_ssa_cache();
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let (_, pc_var) = self.b.add_local_var(u32_ty, Some("ldisp_pc"));
        let (_, done_var) = self.b.add_local_var(bool_ty, Some("ldisp_done"));
        let (_, trip_var) = self.b.add_local_var(u32_ty, Some("ldisp_trip"));
        let c0 = self.b.const_u32(0);
        let c_entry = self.b.const_u32(entry as u32);
        let c_done = self.b.const_u32(u32::MAX);
        let c_false = self.b.const_bool(false);
        let c_true = self.b.const_bool(true);
        self.b.store(pc_var, c_entry, MemoryAccess::NONE);
        self.b.store(done_var, c_false, MemoryAccess::NONE);
        self.b.store(trip_var, c0, MemoryAccess::NONE);

        let in_loop: FxHashSet<usize> = blocks.iter().copied().collect();
        let has_endpgm = blocks
            .iter()
            .any(|&b| matches!(self.cfg.blocks[b].term, CfgTerm::EndPgm));

        let hdr_blk = self.b.create_block(Some("ldisp_hdr"));
        let body_blk = self.b.create_block(Some("ldisp_body"));
        let cont_blk = self.b.create_block(Some("ldisp_cont"));
        let merge_blk = self.b.create_block(Some("ldisp_merge"));
        let sw_merge = self.b.create_block(Some("ldisp_sw_merge"));
        let sw_default = self.b.create_block(Some("ldisp_sw_default"));

        self.b.branch(hdr_blk);

        self.b.switch_to_block(hdr_blk);
        let cur_pc = self
            .b
            .load(u32_ty, pc_var, MemoryAccess::NONE, InstFlags::NONE);
        let is_done = self
            .b
            .load(bool_ty, done_var, MemoryAccess::NONE, InstFlags::NONE);
        let not_done = self
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_done));
        let keep_going = if self.key.loop_limit > 0 {
            let cur_trip = self
                .b
                .load(u32_ty, trip_var, MemoryAccess::NONE, InstFlags::NONE);
            let lim = self.b.const_u32(self.key.loop_limit);
            let under_lim = self.b.uless_than(cur_trip, lim);
            self.b.emit_val(
                bool_ty,
                InstFlags::NONE,
                Op::LogicalAnd(not_done, under_lim),
            )
        } else {
            not_done
        };
        self.b.loop_merge(merge_blk, cont_blk, LoopControl::None);
        self.b.branch_cond(keep_going, body_blk, merge_blk);

        let mut case_targets = Vec::with_capacity(blocks.len());
        let mut case_blks = Vec::with_capacity(blocks.len());
        for &bid in blocks {
            let name = format!("ldisp_b{bid}");
            let cb = self.b.create_block(Some(&name));
            case_targets.push((bid as u32, cb));
            case_blks.push((bid, cb));
        }

        self.b.switch_to_block(body_blk);
        self.b.selection_merge(sw_merge, SelectionControl::None);
        self.b.switch(cur_pc, sw_default, &case_targets);

        for (bid, cb) in case_blks {
            self.b.switch_to_block(cb);
            self.invalidate_ssa_cache();
            self.lower_basic_block_body(bid)?;
            match self.cfg.blocks[bid].term {
                CfgTerm::Fallthrough(s) | CfgTerm::Jump(s) => {
                    let ns = self.b.const_u32(s as u32);
                    self.b.store(pc_var, ns, MemoryAccess::NONE);
                    if !in_loop.contains(&s) {
                        self.b.store(done_var, c_true, MemoryAccess::NONE);
                    }
                }
                CfgTerm::CondBranch {
                    cond,
                    taken,
                    fallthrough,
                } => {
                    let cv = self.eval_branch_cond(cond);
                    let t = self.b.const_u32(taken as u32);
                    let f = self.b.const_u32(fallthrough as u32);
                    let next_pc = self.b.select(cv, t, f);
                    self.b.store(pc_var, next_pc, MemoryAccess::NONE);
                    let t_in = in_loop.contains(&taken);
                    let f_in = in_loop.contains(&fallthrough);
                    match (t_in, f_in) {
                        (true, true) => {}
                        (false, false) => {
                            self.b.store(done_var, c_true, MemoryAccess::NONE);
                        }
                        (true, false) => {
                            let leaving = self
                                .b
                                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(cv));
                            self.b.store(done_var, leaving, MemoryAccess::NONE);
                        }
                        (false, true) => {
                            self.b.store(done_var, cv, MemoryAccess::NONE);
                        }
                    }
                }
                CfgTerm::EndPgm => {
                    self.b.store(pc_var, c_done, MemoryAccess::NONE);
                    self.b.store(done_var, c_true, MemoryAccess::NONE);
                }
                CfgTerm::Call { .. } | CfgTerm::IndirectReturn { .. } => {
                    self.b.store(pc_var, c_done, MemoryAccess::NONE);
                    self.b.store(done_var, c_true, MemoryAccess::NONE);
                }
            }
            self.invalidate_ssa_cache();
            self.b.branch(sw_merge);
        }

        self.b.switch_to_block(sw_default);
        self.b.store(done_var, c_true, MemoryAccess::NONE);
        self.b.branch(sw_merge);

        self.b.switch_to_block(sw_merge);
        self.b.branch(cont_blk);

        self.b.switch_to_block(cont_blk);
        if self.key.loop_limit > 0 {
            let cur_trip = self
                .b
                .load(u32_ty, trip_var, MemoryAccess::NONE, InstFlags::NONE);
            let c1 = self.b.const_u32(1);
            let next_trip = self.b.iadd(cur_trip, c1);
            self.b.store(trip_var, next_trip, MemoryAccess::NONE);
        }
        self.b.branch(hdr_blk);

        self.b.switch_to_block(merge_blk);
        self.invalidate_ssa_cache();

        // Dispatch to any non-empty exit continuations (or early `s_endpgm`).
        let needs_dispatch = has_endpgm || exits.iter().any(|(_, reg)| !reg.is_empty());
        if needs_dispatch {
            let final_pc = self
                .b
                .load(u32_ty, pc_var, MemoryAccess::NONE, InstFlags::NONE);
            let exit_merge = self.b.create_block(Some("ldisp_exit_merge"));
            let exit_default = self.b.create_block(Some("ldisp_exit_def"));
            let mut exit_targets: Vec<(u32, vk_spv_ir::BlockId)> = Vec::new();
            let mut exit_bodies: Vec<(vk_spv_ir::BlockId, &[RegionNode])> = Vec::new();
            for (ex_id, ex_reg) in exits {
                if !ex_reg.is_empty() {
                    let eb = self.b.create_block(Some(&format!("ldisp_ex{ex_id}")));
                    exit_targets.push((*ex_id as u32, eb));
                    exit_bodies.push((eb, ex_reg.as_slice()));
                }
            }
            let endpgm_blk = if has_endpgm {
                let eb = self.b.create_block(Some("ldisp_endpgm"));
                exit_targets.push((u32::MAX, eb));
                Some(eb)
            } else {
                None
            };

            self.invalidate_ssa_cache();
            self.b.selection_merge(exit_merge, SelectionControl::None);
            self.b.switch(final_pc, exit_default, &exit_targets);

            for (eb, ex_reg) in exit_bodies {
                self.b.switch_to_block(eb);
                self.invalidate_ssa_cache();
                self.lower_region_list(ex_reg, enclosing_loop)?;
                if !self.cur_block_terminated() {
                    self.b.branch(exit_merge);
                }
                self.invalidate_ssa_cache();
            }

            if let Some(eb) = endpgm_blk {
                self.b.switch_to_block(eb);
                self.invalidate_ssa_cache();
                if self.key.stage == ShaderStage::Mesh {
                    self.abi.emit_mesh_epilogue(&mut self.b);
                } else if self.key.stage == ShaderStage::Fragment {
                    ps_io::emit_ps_epilogue(self);
                }
                self.b.ret();
                self.invalidate_ssa_cache();
            }

            self.b.switch_to_block(exit_default);
            self.b.branch(exit_merge);

            self.b.switch_to_block(exit_merge);
            self.invalidate_ssa_cache();
        }
        Ok(())
    }

    fn lower_basic_block_body(&mut self, bid: usize) -> Result<(), CompileError> {
        let range = self.cfg.blocks[bid].body_range.clone();
        for idx in range {
            let inst = self.program.insts[idx];
            self.lower_inst(&inst, idx)?;
        }
        Ok(())
    }

    fn lower_inst(&mut self, inst: &MachineInst, inst_idx: usize) -> Result<(), CompileError> {
        if inst.encoding == Encoding::Vintrp || ps_io::is_interp_opcode(inst.opcode) {
            return vintrp::lower_vintrp(self, inst, inst_idx);
        }
        match inst.encoding {
            Encoding::Sop2 | Encoding::Sop1 | Encoding::Sopc | Encoding::Sopk | Encoding::Sopp => {
                scalar::lower_scalar(self, inst)
            }
            Encoding::Vop2
            | Encoding::Vop1
            | Encoding::Vopc
            | Encoding::Vop3
            | Encoding::Vop3b
            | Encoding::Vop3p => valu::lower_valu(self, inst),
            Encoding::Smem
            | Encoding::Flat
            | Encoding::Global
            | Encoding::Scratch
            | Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Ds
            | Encoding::Exp => mem::lower_mem(self, inst),
            Encoding::Mimg => mimg::lower_mimg(self, inst, inst_idx),
            other => Err(CompileError::UnsupportedOpcode {
                pc: inst.pc,
                encoding: other,
                opcode: inst.opcode,
            }),
        }
    }

    fn eval_branch_cond(&mut self, cond: BranchCond) -> ValueId {
        let bool_ty = self.b.ty_bool();
        match cond {
            BranchCond::Scc0 => {
                let scc = self.read_scc();
                self.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(scc))
            }
            BranchCond::Scc1 => self.read_scc(),
            BranchCond::VccZ => {
                let nz = self.vcc_is_nonzero();
                self.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(nz))
            }
            BranchCond::VccNz => self.vcc_is_nonzero(),
            BranchCond::ExecZ => {
                let active = self.read_active();
                let any_act = self.wave.any(&mut self.b, &mut self.wave_state, active);
                self.b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(any_act))
            }
            BranchCond::ExecNz => {
                let active = self.read_active();
                self.wave.any(&mut self.b, &mut self.wave_state, active)
            }
        }
    }

    fn vcc_is_nonzero(&mut self) -> ValueId {
        let lo = self.read_vcc_lo();
        let combined = match self.key.program_wave {
            WaveSize::Wave32 => lo,
            WaveSize::Wave64 => {
                let hi = self.read_vcc_hi();
                self.b.bitwise_or(lo, hi)
            }
        };
        let c0 = self.b.const_u32(0);
        let bool_ty = self.b.ty_bool();
        self.b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(combined, c0))
    }

    /// Writes `code_base + pc_offset` (64-bit) into a 2-dword SGPR pair destination (`s_getpc_b64` / `s_swappc_b64`).
    pub(crate) fn write_pc_offset_to_reg(
        &mut self,
        dst: vk_rdna_decode::Operand,
        pc_offset: u32,
    ) {
        let u32_ty = self.b.ty_u32();
        let (cb_lo, cb_hi) = self.abi.load_code_base_pair(&mut self.b);
        let next_pc = self.b.const_u32(pc_offset);
        let pair_ty = scalar_ops::iadd_carry_ty(self);
        let sum_st = self
            .b
            .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(cb_lo, next_pc));
        let lo = self.b.composite_extract(u32_ty, sum_st, &[0]);
        let carry = self.b.composite_extract(u32_ty, sum_st, &[1]);
        let hi = self.b.iadd(cb_hi, carry);
        self.write_op_mask(dst, crate::wave::LaneMask { lo, hi: Some(hi) });
    }

    /// Resolves `s_setpc_b64 s[src:src+1]` against [`CfgAnalysis::call_return_sites`].
    pub(crate) fn resolve_indirect_return_pc(
        &mut self,
        src: vk_rdna_decode::Operand,
        c_done: ValueId,
    ) -> ValueId {
        let (src_lo, _) = self.read_op_pair(src);
        let (cb_lo, _) = self.abi.load_code_base_pair(&mut self.b);
        let rel_pc = self.b.isub(src_lo, cb_lo);
        let mut next = c_done;
        for &(ret_pc, ret_bid) in &self.cfg.call_return_sites {
            let c_rpc = self.b.const_u32(ret_pc);
            let hit = self.b.iequal(rel_pc, c_rpc);
            let tgt = self.b.const_u32(ret_bid as u32);
            next = self.b.select(hit, tgt, next);
        }
        next
    }

    #[inline]
    pub fn cur_block_terminated(&self) -> bool {
        let cur = self.b.current_block();
        self.b
            .module()
            .func(self.b.current_func())
            .block(cur)
            .terminator
            .is_some()
    }
}

/// Scans `program.insts` once to find SGPRs written by any instruction (`written`) and SGPRs
/// written exclusively by a single constant `s_mov_b32` (`single_const`, used to detect
/// cross-block literal `S#` sampler descriptors).
fn scan_sgpr_const_defs(program: &DecodedProgram) -> ([Option<u32>; NUM_SGPRS], [bool; NUM_SGPRS]) {
    use vk_rdna_decode::{Encoding, Opcode, OperandKind};
    let mut def_count = [0u32; NUM_SGPRS];
    let mut const_val = [None::<u32>; NUM_SGPRS];
    let mut written = [false; NUM_SGPRS];

    for inst in &program.insts {
        let dst2_is_write = !matches!(
            inst.encoding,
            Encoding::Mimg | Encoding::Mubuf | Encoding::Mtbuf | Encoding::Exp
        );
        let dsts = if dst2_is_write {
            [inst.dst, inst.dst2]
        } else {
            [inst.dst, vk_rdna_decode::Operand::NONE]
        };
        for dst in dsts {
            if let OperandKind::Sgpr { reg, dwords } = dst.kind() {
                for off in 0..dwords.max(1) {
                    let idx = usize::from(reg.wrapping_add(off));
                    if idx < NUM_SGPRS {
                        written[idx] = true;
                        def_count[idx] = def_count[idx].saturating_add(1);
                    }
                }
            }
        }
        if matches!(inst.opcode, Opcode::SMovB32 | Opcode::SMovkI32)
            && let OperandKind::Sgpr { reg, .. } = inst.dst.kind()
            && usize::from(reg) < NUM_SGPRS
        {
            let imm = match inst.src[0].kind() {
                OperandKind::LiteralIdx { idx } => program.literals.get(idx as usize).copied(),
                OperandKind::InlineConst { code } => match code {
                    128..=192 => Some(u32::from(code - 128)),
                    193..=208 => Some((-(i32::from(code - 192))) as u32),
                    240 => Some(0.5f32.to_bits()),
                    241 => Some((-0.5f32).to_bits()),
                    242 => Some(1.0f32.to_bits()),
                    243 => Some((-1.0f32).to_bits()),
                    244 => Some(2.0f32.to_bits()),
                    245 => Some((-2.0f32).to_bits()),
                    246 => Some(4.0f32.to_bits()),
                    247 => Some((-4.0f32).to_bits()),
                    248 => Some(0x3E22_F983u32), // 1/(2*pi)
                    _ => None,
                },
                OperandKind::Imm16 { val, signed } => Some(if signed {
                    i32::from(val as i16) as u32
                } else {
                    u32::from(val)
                }),
                _ => None,
            };
            const_val[usize::from(reg)] = imm;
        }
    }

    let mut single_const = [None; NUM_SGPRS];
    for i in 0..NUM_SGPRS {
        if def_count[i] == 1 {
            single_const[i] = const_val[i];
        }
    }
    (single_const, written)
}

/// Pre-scans `MIMG` sampler operands to collect and sort compile-time literal `S#` descriptors
/// so `OpSpecConstant` `SpecId` slots (`SPEC_ID_LITERAL_SAMPLER_BASE + i`) match sorted order.
fn prescan_literal_samplers(
    program: &DecodedProgram,
    single_const_sgprs: &[Option<u32>; NUM_SGPRS],
) -> Vec<[u32; 4]> {
    use vk_rdna_decode::OperandKind;
    let mut out = Vec::new();
    for inst in &program.insts {
        if inst.encoding != Encoding::Mimg || inst.dst2.is_none() {
            continue;
        }
        let name = inst.opcode.name();
        if !name.starts_with("image_sample")
            && !name.starts_with("image_gather4")
            && inst.opcode != vk_rdna_decode::Opcode::ImageGetLod
        {
            continue;
        }
        let OperandKind::Sgpr { reg, .. } = inst.dst2.kind() else {
            continue;
        };
        let mut w = [0u32; 4];
        let mut ok = true;
        for (i, slot) in w.iter_mut().enumerate() {
            let idx = usize::from(reg.wrapping_add(i as u8));
            if let Some(Some(v)) = single_const_sgprs.get(idx) {
                *slot = *v;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(w);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

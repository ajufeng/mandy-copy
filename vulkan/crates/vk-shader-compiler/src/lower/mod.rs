//! Stage 3 — Typed SSA lowering driver (`LowerCtx`), register file, operand helpers,
//! `ValuMods`, structured CFG emission, and dispatch into `scalar`, `valu`, and `mem`.

pub mod bvh;
mod bvh_rtz;
mod gs_io;
pub mod mem;
mod mem_ds_exp;
mod mem_ds_ext;
mod mem_format;
mod mem_format_fns;
mod mem_format_tables;
mod mem_vmem_ext;
pub mod mimg;
mod mimg_atomic;
mod mimg_coords;
mod mimg_desc;
mod mimg_sample;
pub mod ps_io;
mod regfile;
mod rounds;
pub mod scalar;
mod scalar_ops;
pub mod valu;
mod valu_cmp;
mod valu_ext;
mod valu_f16;
mod valu_f64;
mod valu_helpers;
mod valu_int;
mod valu_packed;
pub mod vintrp;

use rustc_hash::FxHashMap;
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
    /// Pre-lowering Fragment shader analysis (`PerVertexKHR`, `Flat`, `vm`/`col` latches).
    pub ps_analysis: ps_io::PsAnalysis,
    /// Runtime Fragment shader state (inputs, barycentrics, `vm`/`col` export latches).
    pub ps_state: ps_io::PsRuntimeState,
    /// Runtime Geometry shader state (`%gs_stage`, `%gs_emitted`, input/output vars).
    pub gs_state: gs_io::GsRuntimeState,
    /// Backing `StorageClass::Function` locals allocated lazily for cross-block registers.
    sgpr_vars: Vec<Option<ValueId>>,
    vgpr_vars: Vec<Option<ValueId>>,
    /// Lazily allocated `[u32; 256]` function-local mirror for relative VGPR indexing (`v_movrel*`/`v_swaprel`).
    pub(crate) vgpr_rel_arr: Option<ValueId>,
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

    fn emit_entry_prologue(&mut self) {
        let c0 = self.b.const_u32(0);
        let c_false = self.b.const_bool(false);
        self.b.store(self.vcc_lo_var, c0, MemoryAccess::NONE);
        self.b.store(self.vcc_hi_var, c0, MemoryAccess::NONE);
        self.b.store(self.scc_var, c_false, MemoryAccess::NONE);
        self.b.store(self.m0_var, c0, MemoryAccess::NONE);
        self.vcc_lo_ssa = Some(c0);
        self.vcc_hi_ssa = Some(c0);
        self.scc_ssa = Some(c_false);
        self.m0_ssa = Some(c0);

        // Fragment OMSetSampleMaskX demote prologue (before active init so IsHelperInvocationEXT sees demote).
        if self.key.stage == ShaderStage::Fragment && self.key.sample_mask_demote {
            self.abi.emit_sample_mask_demote_prologue(&mut self.b);
        }

        // Initialize %active: Fragment with `s_wqm` uses `!is_helper`; otherwise `true`.
        let init_active = if self.key.stage == ShaderStage::Fragment && self.cfg.has_wqm {
            let is_helper = self.wave_state.load_is_helper(&mut self.b);
            let bool_ty = self.b.ty_bool();
            self.b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_helper))
        } else {
            self.b.const_bool(true)
        };
        self.write_active(init_active);

        // Initialize user SGPRs from push constants (up to max_sgpr capped at 32).
        let pc_init_count = usize::from(self.cfg.max_sgpr).min(32);
        match self.key.stage {
            ShaderStage::Mesh => {
                self.abi.emit_mesh_prologue(&mut self.b);
                // Mesh ABI: s0..s7 <- pc[0..7], s8..s15 <- 0, s16..s31 <- pc[8..23].
                for r in 0..pc_init_count {
                    let val = if r < 8 {
                        self.abi.load_pc_dword(&mut self.b, r as u32)
                    } else if r < 16 {
                        c0
                    } else {
                        self.abi.load_pc_dword(&mut self.b, (r - 8) as u32)
                    };
                    self.write_sgpr(r as u8, val);
                }
                if let Some(lidx_var) = self.abi.local_invocation_index {
                    let u32_ty = self.b.ty_u32();
                    let lidx = self.b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
                    self.write_vgpr_raw(0, lidx);
                }
            }
            ShaderStage::Compute => {
                for r in 0..pc_init_count {
                    let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                    self.write_sgpr(r as u8, val);
                }
                if let Some(lid_var) = self.abi.local_invocation_id {
                    let u32_ty = self.b.ty_u32();
                    let v3u32_ty = self.b.ty_vec(u32_ty, 3);
                    let lid = self.b.load(v3u32_ty, lid_var, MemoryAccess::NONE, InstFlags::NONE);
                    let lx = self.b.composite_extract(u32_ty, lid, &[0]);
                    let ly = self.b.composite_extract(u32_ty, lid, &[1]);
                    let lz = self.b.composite_extract(u32_ty, lid, &[2]);
                    self.write_vgpr_raw(0, lx);
                    if self.cfg.max_vgpr > 1 {
                        self.write_vgpr_raw(1, ly);
                    }
                    if self.cfg.max_vgpr > 2 {
                        self.write_vgpr_raw(2, lz);
                    }
                }
            }
            ShaderStage::Fragment => {
                for r in 0..pc_init_count {
                    let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                    self.write_sgpr(r as u8, val);
                }
                ps_io::emit_ps_prologue(self);
            }
            ShaderStage::Vertex => {
                for r in 0..pc_init_count {
                    let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                    self.write_sgpr(r as u8, val);
                }
                if let (Some(vi), Some(bv)) = (self.abi.vertex_index, self.abi.base_vertex) {
                    let i32_ty = self.b.ty_i32();
                    let u32_ty = self.b.ty_u32();
                    let v_idx = self.b.load(i32_ty, vi, MemoryAccess::NONE, InstFlags::NONE);
                    let b_vtx = self.b.load(i32_ty, bv, MemoryAccess::NONE, InstFlags::NONE);
                    let rel = self.b.isub(v_idx, b_vtx);
                    let rel_u = self.b.bitcast(u32_ty, rel);
                    self.write_vgpr_raw(0, rel_u);
                }
                if let (Some(ii), Some(bi)) = (self.abi.instance_index, self.abi.base_instance) {
                    let i32_ty = self.b.ty_i32();
                    let u32_ty = self.b.ty_u32();
                    let i_idx = self.b.load(i32_ty, ii, MemoryAccess::NONE, InstFlags::NONE);
                    let b_inst = self.b.load(i32_ty, bi, MemoryAccess::NONE, InstFlags::NONE);
                    let rel = self.b.isub(i_idx, b_inst);
                    let rel_u = self.b.bitcast(u32_ty, rel);
                    if self.cfg.max_vgpr > 3 {
                        self.write_vgpr_raw(3, rel_u);
                    }
                }
            }
            ShaderStage::Geometry => {
                for r in 0..pc_init_count {
                    let val = self.abi.load_pc_dword(&mut self.b, r as u32);
                    self.write_sgpr(r as u8, val);
                }
                gs_io::emit_gs_prologue(self);
            }
        }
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
                        CfgTerm::CondBranch { cond, taken, .. } => {
                            if let Some(lt) = enclosing_loop {
                                let cond_val = self.eval_branch_cond(cond);
                                self.invalidate_ssa_cache();
                                if taken == lt.header {
                                    self.b.branch_cond(cond_val, lt.cont_blk, lt.merge_blk);
                                } else {
                                    self.b.branch_cond(cond_val, lt.merge_blk, lt.cont_blk);
                                }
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
                    let cond_val = self.eval_branch_cond(*cond);
                    // Flush SSA cache before branching so both arms see consistent Function vars
                    // and no value defined inside an arm escapes across OpSelectionMerge.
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
                RegionNode::DispatchLoop { blocks } => {
                    self.lower_dispatch_loop(blocks)?;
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
            Encoding::Mimg => mimg::lower_mimg(self, inst),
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

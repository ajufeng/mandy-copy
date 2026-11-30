//! Direct binary SPIR-V 1.5 (`0x00010500`) §2.4 `Vec<u32>` encoder.

use rustc_hash::FxHashMap;
use thiserror::Error;

use vk_spv_ir::{
    BlockId, ExecutionMode, FuncId, InstFlags, IrModule, MergeInfo, StorageClass, ValueId,
    VerifyError, verify_module,
};

use crate::constants::{
    GENERATOR_ID, SPIRV_MAGIC, addressing_model_word, builtin_word, dec, emit_inst,
    emit_inst_with_string, encode_literal_string, exec_mode, execution_model_word,
    memory_model_word, op, storage_class_word,
};
use crate::encode_types::NonStructTypeKey;
use crate::sections::{CollectedMeta, collect_module_meta};
use crate::verify::verify_spirv_words;

/// Options controlling SPIR-V binary emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmitOptions {
    /// Emit `OpName` / `OpMemberName` debug instructions (default: `false` for lean release output).
    pub emit_debug_names: bool,
    /// Run `vk_spv_ir::verify_module` prior to encoding (default: `true`).
    pub verify_ir: bool,
    /// Run in-process binary §2.4 sanity verification after encoding (default: `true`).
    pub verify_binary: bool,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            emit_debug_names: false,
            verify_ir: true,
            verify_binary: true,
        }
    }
}

/// Errors produced during SPIR-V emission or in-process binary verification.
#[derive(Debug, Error)]
pub enum EmitError {
    #[error("IR verification failed: {0}")]
    IrVerify(#[from] VerifyError),

    #[error("encoder internal error: {0}")]
    Encode(String),

    #[error("SPIR-V binary verification failed: {0}")]
    BinaryVerify(String),
}

/// Encodes an [`IrModule`] into a deterministic binary SPIR-V `Vec<u32>` with default options.
pub fn emit_module(module: &IrModule) -> Result<Vec<u32>, EmitError> {
    emit_module_with_options(module, EmitOptions::default())
}

/// Encodes an [`IrModule`] into a deterministic binary SPIR-V `Vec<u32>` with custom options.
pub fn emit_module_with_options(
    module: &IrModule,
    opts: EmitOptions,
) -> Result<Vec<u32>, EmitError> {
    emit_module_with_meta(module, opts).map(|(words, _)| words)
}

/// Encodes an [`IrModule`] into deterministic binary SPIR-V words and returns the collected
/// module metadata from the single emission pass (eliminating redundant verification/meta walks).
pub fn emit_module_with_meta(
    module: &IrModule,
    opts: EmitOptions,
) -> Result<(Vec<u32>, CollectedMeta), EmitError> {
    if opts.verify_ir {
        verify_module(module)?;
    }

    let mut enc = Encoder::new(module, opts);
    let (words, meta) = enc.encode()?;

    if opts.verify_binary {
        verify_spirv_words(&words)?;
    }
    Ok((words, meta))
}

pub(crate) struct Encoder<'a> {
    pub(crate) module: &'a IrModule,
    opts: EmitOptions,
    next_id: u32,
    pub(crate) glsl_ext_id: Option<u32>,

    sec_cap: Vec<u32>,
    sec_ext: Vec<u32>,
    sec_ext_inst: Vec<u32>,
    sec_mem_model: Vec<u32>,
    sec_entry: Vec<u32>,
    sec_exec_mode: Vec<u32>,
    sec_debug: Vec<u32>,
    pub(crate) sec_annot: Vec<u32>,
    pub(crate) sec_types_consts: Vec<u32>,
    sec_globals: Vec<u32>,
    pub(crate) sec_funcs: Vec<u32>,

    pub(crate) type_ids: Vec<Option<u32>>,
    pub(crate) type_cache: FxHashMap<NonStructTypeKey, u32>,
    pub(crate) value_ids: Vec<Option<u32>>,
    pub(crate) const_u32_cache: FxHashMap<u32, u32>,
    pub(crate) func_ids: Vec<u32>,
    block_ids: Vec<Vec<u32>>,
}

impl<'a> Encoder<'a> {
    fn new(module: &'a IrModule, opts: EmitOptions) -> Self {
        let num_types = module.types.len();
        let num_values = module.values.len();
        let num_funcs = module.functions.len();
        Self {
            module,
            opts,
            next_id: 1,
            glsl_ext_id: None,
            sec_cap: Vec::new(),
            sec_ext: Vec::new(),
            sec_ext_inst: Vec::new(),
            sec_mem_model: Vec::new(),
            sec_entry: Vec::new(),
            sec_exec_mode: Vec::new(),
            sec_debug: Vec::new(),
            sec_annot: Vec::new(),
            sec_types_consts: Vec::new(),
            sec_globals: Vec::new(),
            sec_funcs: Vec::new(),
            type_ids: vec![None; num_types],
            type_cache: FxHashMap::default(),
            value_ids: vec![None; num_values],
            const_u32_cache: FxHashMap::default(),
            func_ids: vec![0; num_funcs],
            block_ids: Vec::with_capacity(num_funcs),
        }
    }

    #[inline]
    pub(crate) fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    #[inline]
    pub(crate) fn spv_block(&self, func_id: FuncId, b: BlockId) -> u32 {
        self.block_ids[func_id.index()][b.index()]
    }

    #[inline]
    pub(crate) fn spv_val(&self, v: ValueId) -> Result<u32, EmitError> {
        self.value_ids[v.index()]
            .ok_or_else(|| EmitError::Encode(format!("unallocated SPIR-V ID for {:?}", v)))
    }

    pub(crate) fn emit_name(&mut self, id: u32, name: Option<&str>) {
        if self.opts.emit_debug_names
            && let Some(n) = name
        {
            emit_inst_with_string(&mut self.sec_debug, op::NAME, &[id], n);
        }
    }

    pub(crate) fn emit_member_name(&mut self, struct_id: u32, member_idx: u32, name: Option<&str>) {
        if self.opts.emit_debug_names
            && let Some(n) = name
        {
            emit_inst_with_string(
                &mut self.sec_debug,
                op::MEMBER_NAME,
                &[struct_id, member_idx],
                n,
            );
        }
    }

    fn encode(&mut self) -> Result<(Vec<u32>, CollectedMeta), EmitError> {
        let meta = collect_module_meta(self.module);

        for &cap_word in &meta.capabilities {
            emit_inst(&mut self.sec_cap, op::CAPABILITY, &[cap_word]);
        }
        for &ext_name in &meta.extensions {
            emit_inst_with_string(&mut self.sec_ext, op::EXTENSION, &[], ext_name);
        }
        if meta.uses_glsl_ext {
            let ext_id = self.alloc_id();
            self.glsl_ext_id = Some(ext_id);
            emit_inst_with_string(
                &mut self.sec_ext_inst,
                op::EXT_INST_IMPORT,
                &[ext_id],
                "GLSL.std.450",
            );
        }
        emit_inst(
            &mut self.sec_mem_model,
            op::MEMORY_MODEL,
            &[
                addressing_model_word(self.module.addressing_model),
                memory_model_word(self.module.memory_model),
            ],
        );

        // Allocate function & reachable block IDs deterministically (RPO order, unreachable skipped).
        self.block_ids = self
            .module
            .functions
            .iter()
            .map(|f| vec![0u32; f.blocks.len()])
            .collect();
        for &fid in &meta.reachable_funcs {
            let f = self.module.func(fid);
            let spv_fid = self.alloc_id();
            self.func_ids[fid.index()] = spv_fid;
            self.emit_name(spv_fid, Some(&f.name));
            for &bid in &meta.func_rpo_blocks[fid.index()] {
                let spv_bid = self.alloc_id();
                self.block_ids[fid.index()][bid.index()] = spv_bid;
                self.emit_name(spv_bid, f.block(bid).name.as_deref());
            }
        }

        // Emit ONLY reachable types, module constants/spec-consts, and globals (zero dead leakage!).
        for &tid in &meta.reachable_types {
            self.emit_type(tid)?;
        }
        for &vid in &meta.reachable_module_values {
            self.emit_module_value(vid)?;
        }
        for &var_id in &meta.entry_interface {
            self.emit_global_var(var_id.index())?;
        }

        let entry_spv_id = self.func_ids[self.module.entry_func.index()];
        let entry_start = self.sec_entry.len();
        self.sec_entry.push(0);
        self.sec_entry.push(execution_model_word(self.module.stage));
        self.sec_entry.push(entry_spv_id);
        encode_literal_string(&self.module.entry_name, &mut self.sec_entry);
        for &var_id in &meta.entry_interface {
            let val_id = self.module.global(var_id).value;
            let spv_id = self.value_ids[val_id.index()].ok_or_else(|| {
                EmitError::Encode(format!("missing SPIR-V ID for global {:?}", var_id))
            })?;
            self.sec_entry.push(spv_id);
        }
        let entry_words = self.sec_entry.len() - entry_start;
        if entry_words > 0xFFFF {
            return Err(EmitError::Encode(format!(
                "OpEntryPoint exceeds 65535-word limit ({entry_words} words)"
            )));
        }
        self.sec_entry[entry_start] = ((entry_words as u32) << 16) | (op::ENTRY_POINT as u32);

        for &mode in &self.module.execution_modes {
            self.emit_execution_mode(entry_spv_id, mode);
        }

        for &fid in &meta.reachable_funcs {
            let rpo = &meta.func_rpo_blocks[fid.index()];
            self.emit_function(fid, rpo)?;
        }

        let total_len = 5
            + self.sec_cap.len()
            + self.sec_ext.len()
            + self.sec_ext_inst.len()
            + self.sec_mem_model.len()
            + self.sec_entry.len()
            + self.sec_exec_mode.len()
            + self.sec_debug.len()
            + self.sec_annot.len()
            + self.sec_types_consts.len()
            + self.sec_globals.len()
            + self.sec_funcs.len();

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&[
            SPIRV_MAGIC,
            self.module.spirv_version.to_word(),
            GENERATOR_ID,
            self.next_id,
            0,
        ]);
        out.extend_from_slice(&self.sec_cap);
        out.extend_from_slice(&self.sec_ext);
        out.extend_from_slice(&self.sec_ext_inst);
        out.extend_from_slice(&self.sec_mem_model);
        out.extend_from_slice(&self.sec_entry);
        out.extend_from_slice(&self.sec_exec_mode);
        out.extend_from_slice(&self.sec_debug);
        out.extend_from_slice(&self.sec_annot);
        out.extend_from_slice(&self.sec_types_consts);
        out.extend_from_slice(&self.sec_globals);
        out.extend_from_slice(&self.sec_funcs);
        Ok((out, meta))
    }

    fn emit_execution_mode(&mut self, entry_id: u32, mode: ExecutionMode) {
        let mut emit = |ops: &[u32]| emit_inst(&mut self.sec_exec_mode, op::EXECUTION_MODE, ops);
        match mode {
            ExecutionMode::OriginUpperLeft => emit(&[entry_id, exec_mode::ORIGIN_UPPER_LEFT]),
            ExecutionMode::EarlyFragmentTests => emit(&[entry_id, exec_mode::EARLY_FRAGMENT_TESTS]),
            ExecutionMode::DepthReplacing => emit(&[entry_id, exec_mode::DEPTH_REPLACING]),
            ExecutionMode::PostDepthCoverage => emit(&[entry_id, exec_mode::POST_DEPTH_COVERAGE]),
            ExecutionMode::LocalSize(x, y, z) => {
                emit(&[entry_id, exec_mode::LOCAL_SIZE, x, y, z]);
            }
            ExecutionMode::Triangles => emit(&[entry_id, exec_mode::TRIANGLES]),
            ExecutionMode::OutputVertices(n) => emit(&[entry_id, exec_mode::OUTPUT_VERTICES, n]),
            ExecutionMode::OutputPoints => emit(&[entry_id, exec_mode::OUTPUT_POINTS]),
            ExecutionMode::OutputTriangleStrip => {
                emit(&[entry_id, exec_mode::OUTPUT_TRIANGLE_STRIP]);
            }
            ExecutionMode::OutputLinesEXT => emit(&[entry_id, exec_mode::OUTPUT_LINES_EXT]),
            ExecutionMode::OutputPrimitivesEXT(n) => {
                emit(&[entry_id, exec_mode::OUTPUT_PRIMITIVES_EXT, n]);
            }
            ExecutionMode::OutputTrianglesEXT => emit(&[entry_id, exec_mode::OUTPUT_TRIANGLES_EXT]),
            ExecutionMode::DenormPreserve(w) => emit(&[entry_id, exec_mode::DENORM_PRESERVE, w]),
            ExecutionMode::DenormFlushToZero(w) => {
                emit(&[entry_id, exec_mode::DENORM_FLUSH_TO_ZERO, w]);
            }
            ExecutionMode::SignedZeroInfNanPreserve(w) => {
                emit(&[entry_id, exec_mode::SIGNED_ZERO_INF_NAN_PRESERVE, w]);
            }
        }
    }

    fn emit_global_var(&mut self, idx: usize) -> Result<(), EmitError> {
        let g = &self.module.globals[idx];
        let ptr_ty_spv = self.emit_type(self.module.value_ty(g.value))?;
        let init_spv = match g.initializer {
            Some(init) => Some(self.emit_module_value(init)?),
            None => None,
        };
        let id = self.alloc_id();
        self.value_ids[g.value.index()] = Some(id);
        self.emit_name(id, g.name.as_deref());

        let sc_word = storage_class_word(g.storage_class);
        if let Some(init_id) = init_spv {
            emit_inst(
                &mut self.sec_globals,
                op::VARIABLE,
                &[ptr_ty_spv, id, sc_word, init_id],
            );
        } else {
            emit_inst(&mut self.sec_globals, op::VARIABLE, &[ptr_ty_spv, id, sc_word]);
        }

        let d = &g.decorations;
        if let Some(set) = d.descriptor_set {
            emit_inst(
                &mut self.sec_annot,
                op::DECORATE,
                &[id, dec::DESCRIPTOR_SET, set],
            );
        }
        if let Some(binding) = d.binding {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::BINDING, binding]);
        }
        if let Some(loc) = d.location {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::LOCATION, loc]);
        }
        if let Some(comp) = d.component {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::COMPONENT, comp]);
        }
        if let Some(bi) = d.builtin {
            emit_inst(
                &mut self.sec_annot,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin_word(bi)],
            );
        }
        if d.flat {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::FLAT]);
        }
        if d.centroid {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::CENTROID]);
        }
        if d.sample {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::SAMPLE]);
        }
        if d.per_vertex_khr {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::PER_VERTEX_KHR]);
        }
        if d.per_primitive_ext {
            emit_inst(
                &mut self.sec_annot,
                op::DECORATE,
                &[id, dec::PER_PRIMITIVE_EXT],
            );
        }
        if d.non_writable {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::NON_WRITABLE]);
        }
        if d.coherent {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::COHERENT]);
        }
        if d.non_uniform {
            emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::NON_UNIFORM]);
        }
        Ok(())
    }

    fn emit_function(&mut self, func_id: FuncId, rpo_blocks: &[BlockId]) -> Result<(), EmitError> {
        let func = self.module.func(func_id);
        let spv_fid = self.func_ids[func_id.index()];
        let ret_ty_spv = self.emit_type(func.ret_ty)?;

        let mut param_ty_spvs = Vec::with_capacity(func.params.len());
        for &p in &func.params {
            param_ty_spvs.push(self.emit_type(self.module.value_ty(p))?);
        }
        let fn_ty_spv = self.intern_spv_type(NonStructTypeKey::Function {
            ret: ret_ty_spv,
            params: param_ty_spvs.clone(),
        });

        for &p in &func.params {
            let pid = self.alloc_id();
            self.value_ids[p.index()] = Some(pid);
        }
        for lv in &func.local_vars {
            let lid = self.alloc_id();
            self.value_ids[lv.value.index()] = Some(lid);
            self.emit_name(lid, lv.name.as_deref());
        }
        // Allocate IDs & decorations ONLY over reachable RPO blocks (unreachable blocks excluded).
        for &bid in rpo_blocks {
            let blk = func.block(bid);
            for &inst_id in &blk.insts {
                let inst = func.inst(inst_id);
                if let Some(res_val) = inst.result {
                    let rid = self.alloc_id();
                    self.value_ids[res_val.index()] = Some(rid);
                    self.emit_name(rid, self.module.value(res_val).name.as_deref());
                    if inst.flags.contains(InstFlags::NO_CONTRACTION) {
                        emit_inst(&mut self.sec_annot, op::DECORATE, &[rid, dec::NO_CONTRACTION]);
                    }
                    if inst.flags.contains(InstFlags::NON_UNIFORM) {
                        emit_inst(&mut self.sec_annot, op::DECORATE, &[rid, dec::NON_UNIFORM]);
                    }
                }
            }
        }

        emit_inst(
            &mut self.sec_funcs,
            op::FUNCTION,
            &[ret_ty_spv, spv_fid, 0, fn_ty_spv],
        );
        for (&p, &pty) in func.params.iter().zip(param_ty_spvs.iter()) {
            let pid = self.spv_val(p)?;
            emit_inst(&mut self.sec_funcs, op::FUNCTION_PARAMETER, &[pty, pid]);
        }

        // Emit reachable blocks in Reverse Post-Order (BlockId(0) is always first in RPO).
        for (rpo_pos, &bid) in rpo_blocks.iter().enumerate() {
            let blk = func.block(bid);
            let blk_spv = self.spv_block(func_id, bid);
            emit_inst(&mut self.sec_funcs, op::LABEL, &[blk_spv]);

            if rpo_pos == 0 {
                debug_assert_eq!(bid, BlockId(0));
                for lv in &func.local_vars {
                    let ptr_ty = self.emit_type(self.module.value_ty(lv.value))?;
                    let var_spv = self.spv_val(lv.value)?;
                    let sc = storage_class_word(StorageClass::Function);
                    if let Some(init) = lv.initializer {
                        let init_spv = self.spv_val(init)?;
                        emit_inst(
                            &mut self.sec_funcs,
                            op::VARIABLE,
                            &[ptr_ty, var_spv, sc, init_spv],
                        );
                    } else {
                        emit_inst(&mut self.sec_funcs, op::VARIABLE, &[ptr_ty, var_spv, sc]);
                    }
                }
            }

            for &inst_id in &blk.insts {
                self.emit_inst_node(func, func.inst(inst_id))?;
            }

            if let Some(merge) = blk.merge {
                match merge {
                    MergeInfo::Selection { merge, control } => {
                        let m_spv = self.spv_block(func_id, merge);
                        emit_inst(
                            &mut self.sec_funcs,
                            op::SELECTION_MERGE,
                            &[m_spv, control as u32],
                        );
                    }
                    MergeInfo::Loop {
                        merge,
                        cont,
                        control,
                    } => {
                        let m_spv = self.spv_block(func_id, merge);
                        let c_spv = self.spv_block(func_id, cont);
                        emit_inst(
                            &mut self.sec_funcs,
                            op::LOOP_MERGE,
                            &[m_spv, c_spv, control as u32],
                        );
                    }
                }
            }

            let term = blk.terminator.as_ref().ok_or_else(|| {
                EmitError::Encode(format!(
                    "function {:?} block {:?} missing terminator",
                    func_id, blk.id
                ))
            })?;
            self.emit_terminator(func_id, term)?;
        }

        emit_inst(&mut self.sec_funcs, op::FUNCTION_END, &[]);
        Ok(())
    }
}

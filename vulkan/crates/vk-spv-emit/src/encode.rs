//! Direct binary SPIR-V 1.5 (`0x00010500`) §2.4 `Vec<u32>` encoder.

use rustc_hash::FxHashMap;
use thiserror::Error;

use vk_spv_ir::{
    BlockId, ConstValue, ExecutionMode, FuncId, InstFlags, IrModule, IrType, MergeInfo,
    SpecConstDefault, StorageClass, TypeId, ValueDef, ValueId, VerifyError, verify_module,
};

use crate::constants::{
    GENERATOR_ID, SPIRV_MAGIC, addressing_model_word, builtin_word, dec, dim_word, emit_inst,
    emit_inst_with_string, encode_literal_string, exec_mode, execution_model_word,
    image_format_word, memory_model_word, op, storage_class_word,
};
use crate::sections::collect_module_meta;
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
    if opts.verify_ir {
        verify_module(module)?;
    }

    let mut enc = Encoder::new(module, opts);
    let words = enc.encode()?;

    if opts.verify_binary {
        verify_spirv_words(&words)?;
    }
    Ok(words)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum NonStructTypeKey {
    Void,
    Bool,
    Int {
        width: u8,
        signed: bool,
    },
    Float {
        width: u8,
    },
    Vec {
        elem: u32,
        len: u8,
    },
    Array {
        elem: u32,
        len: u32,
        stride: Option<u32>,
    },
    RuntimeArray {
        elem: u32,
        stride: Option<u32>,
    },
    Pointer {
        sc: StorageClass,
        pointee: u32,
        stride: Option<u32>,
    },
    Image {
        sampled_type: u32,
        dim: u32,
        depth: u8,
        arrayed: bool,
        ms: bool,
        sampled: u8,
        fmt: u32,
    },
    Sampler,
    SampledImage {
        image: u32,
    },
    Function {
        ret: u32,
        params: Vec<u32>,
    },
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
    sec_annot: Vec<u32>,
    sec_types_consts: Vec<u32>,
    sec_globals: Vec<u32>,
    pub(crate) sec_funcs: Vec<u32>,

    type_ids: Vec<Option<u32>>,
    type_cache: FxHashMap<NonStructTypeKey, u32>,
    value_ids: Vec<Option<u32>>,
    const_u32_cache: FxHashMap<u32, u32>,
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
    fn alloc_id(&mut self) -> u32 {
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

    fn emit_name(&mut self, id: u32, name: Option<&str>) {
        if self.opts.emit_debug_names
            && let Some(n) = name
        {
            emit_inst_with_string(&mut self.sec_debug, op::NAME, &[id], n);
        }
    }

    fn emit_member_name(&mut self, struct_id: u32, member_idx: u32, name: Option<&str>) {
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

    fn encode(&mut self) -> Result<Vec<u32>, EmitError> {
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
        Ok(out)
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

    fn intern_spv_type(&mut self, key: NonStructTypeKey) -> u32 {
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        match &key {
            NonStructTypeKey::Void => emit_inst(&mut self.sec_types_consts, op::TYPE_VOID, &[id]),
            NonStructTypeKey::Bool => emit_inst(&mut self.sec_types_consts, op::TYPE_BOOL, &[id]),
            NonStructTypeKey::Int { width, signed } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_INT,
                &[id, *width as u32, u32::from(*signed)],
            ),
            NonStructTypeKey::Float { width } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_FLOAT,
                &[id, *width as u32],
            ),
            NonStructTypeKey::Vec { elem, len } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_VECTOR,
                &[id, *elem, *len as u32],
            ),
            NonStructTypeKey::Array { elem, len, stride } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_ARRAY,
                    &[id, *elem, *len],
                );
                if let Some(s) = stride {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::ARRAY_STRIDE, *s]);
                }
            }
            NonStructTypeKey::RuntimeArray { elem, stride } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_RUNTIME_ARRAY,
                    &[id, *elem],
                );
                if let Some(s) = stride {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::ARRAY_STRIDE, *s]);
                }
            }
            NonStructTypeKey::Pointer {
                sc,
                pointee,
                stride,
            } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_POINTER,
                    &[id, storage_class_word(*sc), *pointee],
                );
                if let Some(s) = stride {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::ARRAY_STRIDE, *s]);
                }
            }
            NonStructTypeKey::Image {
                sampled_type,
                dim,
                depth,
                arrayed,
                ms,
                sampled,
                fmt,
            } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_IMAGE,
                &[
                    id,
                    *sampled_type,
                    *dim,
                    *depth as u32,
                    u32::from(*arrayed),
                    u32::from(*ms),
                    *sampled as u32,
                    *fmt,
                ],
            ),
            NonStructTypeKey::Sampler => {
                emit_inst(&mut self.sec_types_consts, op::TYPE_SAMPLER, &[id]);
            }
            NonStructTypeKey::SampledImage { image } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_SAMPLED_IMAGE,
                    &[id, *image],
                );
            }
            NonStructTypeKey::Function { ret, params } => {
                let mut ops = Vec::with_capacity(2 + params.len());
                ops.extend_from_slice(&[id, *ret]);
                ops.extend_from_slice(params);
                emit_inst(&mut self.sec_types_consts, op::TYPE_FUNCTION, &ops);
            }
        }
        self.type_cache.insert(key, id);
        id
    }

    pub(crate) fn emit_type(&mut self, ty_id: TypeId) -> Result<u32, EmitError> {
        if let Some(id) = self.type_ids[ty_id.index()] {
            return Ok(id);
        }
        let spv_id = match self.module.ty(ty_id) {
            IrType::Void => self.intern_spv_type(NonStructTypeKey::Void),
            IrType::Bool => self.intern_spv_type(NonStructTypeKey::Bool),
            IrType::Int { width, signed } => self.intern_spv_type(NonStructTypeKey::Int {
                width: *width,
                signed: *signed,
            }),
            IrType::Float { width } => {
                self.intern_spv_type(NonStructTypeKey::Float { width: *width })
            }
            IrType::Vec { elem, len } => {
                let elem_id = self.emit_type(*elem)?;
                self.intern_spv_type(NonStructTypeKey::Vec {
                    elem: elem_id,
                    len: *len,
                })
            }
            IrType::Array { elem, len, stride } => {
                let elem_id = self.emit_type(*elem)?;
                let len_id = self.emit_module_value(*len)?;
                self.intern_spv_type(NonStructTypeKey::Array {
                    elem: elem_id,
                    len: len_id,
                    stride: *stride,
                })
            }
            IrType::RuntimeArray { elem, stride } => {
                let elem_id = self.emit_type(*elem)?;
                self.intern_spv_type(NonStructTypeKey::RuntimeArray {
                    elem: elem_id,
                    stride: *stride,
                })
            }
            IrType::Struct(st) => {
                let mut member_type_ids = Vec::with_capacity(st.members.len());
                for m in &st.members {
                    member_type_ids.push(self.emit_type(m.ty)?);
                }
                let id = self.alloc_id();
                self.emit_name(id, st.name.as_deref());
                let mut ops = Vec::with_capacity(1 + member_type_ids.len());
                ops.push(id);
                ops.extend_from_slice(&member_type_ids);
                emit_inst(&mut self.sec_types_consts, op::TYPE_STRUCT, &ops);
                if st.is_block {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::BLOCK]);
                }
                for (idx, m) in st.members.iter().enumerate() {
                    let midx = idx as u32;
                    self.emit_member_name(id, midx, m.name.as_deref());
                    if let Some(off) = m.offset {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::OFFSET, off],
                        );
                    }
                    if let Some(bi) = m.builtin {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::BUILT_IN, builtin_word(bi)],
                        );
                    }
                    if m.per_primitive {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::PER_PRIMITIVE_EXT],
                        );
                    }
                    if m.non_writable {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::NON_WRITABLE],
                        );
                    }
                    if m.flat {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::FLAT],
                        );
                    }
                }
                id
            }
            IrType::Pointer {
                storage_class,
                pointee,
                stride,
            } => {
                let pointee_id = self.emit_type(*pointee)?;
                self.intern_spv_type(NonStructTypeKey::Pointer {
                    sc: *storage_class,
                    pointee: pointee_id,
                    stride: *stride,
                })
            }
            IrType::Image(img) => {
                let sampled_type = self.emit_type(img.sampled_type)?;
                self.intern_spv_type(NonStructTypeKey::Image {
                    sampled_type,
                    dim: dim_word(img.dim),
                    depth: img.depth,
                    arrayed: img.arrayed,
                    ms: img.multisampled,
                    sampled: img.sampled,
                    fmt: image_format_word(img.format),
                })
            }
            IrType::Sampler => self.intern_spv_type(NonStructTypeKey::Sampler),
            IrType::SampledImage { image } => {
                let image_id = self.emit_type(*image)?;
                self.intern_spv_type(NonStructTypeKey::SampledImage { image: image_id })
            }
            IrType::Function { ret, params } => {
                let ret_id = self.emit_type(*ret)?;
                let mut param_ids = Vec::with_capacity(params.len());
                for &p in params {
                    param_ids.push(self.emit_type(p)?);
                }
                self.intern_spv_type(NonStructTypeKey::Function {
                    ret: ret_id,
                    params: param_ids,
                })
            }
        };
        self.type_ids[ty_id.index()] = Some(spv_id);
        Ok(spv_id)
    }

    pub(crate) fn intern_const_u32(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.const_u32_cache.get(&value) {
            return id;
        }
        let u32_ty = self.intern_spv_type(NonStructTypeKey::Int {
            width: 32,
            signed: false,
        });
        let id = self.alloc_id();
        emit_inst(
            &mut self.sec_types_consts,
            op::CONSTANT,
            &[u32_ty, id, value],
        );
        self.const_u32_cache.insert(value, id);
        id
    }

    fn emit_module_value(&mut self, val_id: ValueId) -> Result<u32, EmitError> {
        if let Some(id) = self.value_ids[val_id.index()] {
            return Ok(id);
        }
        let info = self.module.value(val_id);
        let ty_spv = self.emit_type(info.ty)?;
        let ir_ty = self.module.ty(info.ty);

        let spv_id = match &info.def {
            ValueDef::Const(cv) => match cv {
                ConstValue::Bool(b) => {
                    let id = self.alloc_id();
                    let opc = if *b {
                        op::CONSTANT_TRUE
                    } else {
                        op::CONSTANT_FALSE
                    };
                    emit_inst(&mut self.sec_types_consts, opc, &[ty_spv, id]);
                    id
                }
                ConstValue::Int(v) => {
                    if *ir_ty == IrType::U32 {
                        let lo = *v as u32;
                        if let Some(&existing) = self.const_u32_cache.get(&lo) {
                            existing
                        } else {
                            let id = self.alloc_id();
                            emit_inst(&mut self.sec_types_consts, op::CONSTANT, &[ty_spv, id, lo]);
                            self.const_u32_cache.insert(lo, id);
                            id
                        }
                    } else {
                        let id = self.alloc_id();
                        match ir_ty {
                            IrType::Int { width: 64, .. } => emit_inst(
                                &mut self.sec_types_consts,
                                op::CONSTANT,
                                &[ty_spv, id, *v as u32, (*v >> 32) as u32],
                            ),
                            _ => {
                                // SPIR-V 1.5 §3.32.6: sign-extend signed <32b ints, zero-extend unsigned.
                                let lit = normalize_sub32_literal(ir_ty, *v as u32);
                                emit_inst(
                                    &mut self.sec_types_consts,
                                    op::CONSTANT,
                                    &[ty_spv, id, lit],
                                );
                            }
                        }
                        id
                    }
                }
                ConstValue::Float(bits) => {
                    let id = self.alloc_id();
                    match ir_ty {
                        IrType::Float { width: 64 } => emit_inst(
                            &mut self.sec_types_consts,
                            op::CONSTANT,
                            &[ty_spv, id, *bits as u32, (*bits >> 32) as u32],
                        ),
                        _ => {
                            // SPIR-V 1.5 §3.32.6: zero-extend upper 16 bits for Float 16.
                            let lit = normalize_sub32_literal(ir_ty, *bits as u32);
                            emit_inst(
                                &mut self.sec_types_consts,
                                op::CONSTANT,
                                &[ty_spv, id, lit],
                            );
                        }
                    }
                    id
                }
                ConstValue::Composite(elems) => {
                    let mut elem_ids = Vec::with_capacity(elems.len());
                    for &e in elems {
                        elem_ids.push(self.emit_module_value(e)?);
                    }
                    let id = self.alloc_id();
                    let mut ops = Vec::with_capacity(2 + elem_ids.len());
                    ops.extend_from_slice(&[ty_spv, id]);
                    ops.extend_from_slice(&elem_ids);
                    emit_inst(&mut self.sec_types_consts, op::CONSTANT_COMPOSITE, &ops);
                    id
                }
                ConstValue::Null => {
                    let id = self.alloc_id();
                    emit_inst(&mut self.sec_types_consts, op::CONSTANT_NULL, &[ty_spv, id]);
                    id
                }
            },
            ValueDef::SpecConst { spec_id, default } => {
                let id = self.alloc_id();
                match *default {
                    SpecConstDefault::Bool(b) => {
                        let opc = if b {
                            op::SPEC_CONSTANT_TRUE
                        } else {
                            op::SPEC_CONSTANT_FALSE
                        };
                        emit_inst(&mut self.sec_types_consts, opc, &[ty_spv, id]);
                    }
                    SpecConstDefault::Scalar32(w) => {
                        let lit = normalize_sub32_literal(ir_ty, w);
                        emit_inst(
                            &mut self.sec_types_consts,
                            op::SPEC_CONSTANT,
                            &[ty_spv, id, lit],
                        );
                    }
                    SpecConstDefault::Scalar64(w) => emit_inst(
                        &mut self.sec_types_consts,
                        op::SPEC_CONSTANT,
                        &[ty_spv, id, w as u32, (w >> 32) as u32],
                    ),
                }
                emit_inst(
                    &mut self.sec_annot,
                    op::DECORATE,
                    &[id, dec::SPEC_ID, *spec_id],
                );
                self.emit_name(id, info.name.as_deref());
                id
            }
            ValueDef::Undef => {
                let id = self.alloc_id();
                emit_inst(&mut self.sec_types_consts, op::UNDEF, &[ty_spv, id]);
                id
            }
            other => {
                return Err(EmitError::Encode(format!(
                    "expected module-scope value, found {:?}",
                    other
                )));
            }
        };

        self.value_ids[val_id.index()] = Some(spv_id);
        Ok(spv_id)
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

/// Normalizes a <= 32-bit SPIR-V literal constant word per SPIR-V 1.5 §3.32.6:
/// - Signed 8/16-bit integers MUST sign-extend into bits `[width..32)`.
/// - Unsigned 8/16-bit integers and 16-bit floats MUST zero-extend into bits `[width..32)`.
#[inline]
const fn normalize_sub32_literal(ty: &IrType, raw: u32) -> u32 {
    match ty {
        IrType::Int {
            width: 8,
            signed: true,
        } => (raw as i8) as i32 as u32,
        IrType::Int {
            width: 8,
            signed: false,
        } => raw & 0x0000_00FF,
        IrType::Int {
            width: 16,
            signed: true,
        } => (raw as i16) as i32 as u32,
        IrType::Int {
            width: 16,
            signed: false,
        }
        | IrType::Float { width: 16 } => raw & 0x0000_FFFF,
        _ => raw,
    }
}

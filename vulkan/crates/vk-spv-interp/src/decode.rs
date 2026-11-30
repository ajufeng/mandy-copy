//! Lightweight binary SPIR-V 1.5 module parser with zero panics on malformed input.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::InterpError;
use crate::decode_layout::compute_rpo_ranks;
pub use crate::spv_const as spv;

/// Specialization constant runtime override value keyed by `SpecId`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpecOverride {
    Bool(bool),
    I32(i32),
    U32(u32),
    F32(f32),
    U64(u64),
    F64(f64),
}

/// Parsed SPIR-V decoration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decoration {
    SpecId(u32),
    Block,
    ArrayStride(u32),
    BuiltIn(u32),
    Flat,
    Coherent,
    NonWritable,
    Location(u32),
    Component(u32),
    Binding(u32),
    DescriptorSet(u32),
    Offset(u32),
    NoContraction,
    PerPrimitiveEXT,
    PerVertexKHR,
    NonUniform,
    Other(u32, SmallVec<[u32; 2]>),
}

/// Parsed SPIR-V type definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpvType {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        elem: u32,
        count: u32,
    },
    Matrix {
        col: u32,
        cols: u32,
    },
    Image {
        sampled_type: u32,
        dim: u32,
        depth: u32,
        arrayed: bool,
        ms: bool,
        sampled: u32,
        format: u32,
    },
    Sampler,
    SampledImage {
        image_type: u32,
    },
    Array {
        elem: u32,
        len_id: u32,
    },
    RuntimeArray {
        elem: u32,
    },
    Struct {
        members: Vec<u32>,
    },
    Pointer {
        storage_class: u32,
        pointee: u32,
    },
    Function {
        ret: u32,
        params: Vec<u32>,
    },
}

/// Parsed SPIR-V constant / spec-constant / undef definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstDef {
    Bool { ty: u32, val: bool },
    Scalar { ty: u32, words: SmallVec<[u32; 2]> },
    Composite { ty: u32, constituents: Vec<u32> },
    Null { ty: u32 },
    Undef { ty: u32 },
    SpecBool { ty: u32, default: bool },
    SpecScalar { ty: u32, default_words: SmallVec<[u32; 2]> },
    SpecComposite { ty: u32, constituents: Vec<u32> },
}

/// Parsed module-scope global variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalDef {
    pub id: u32,
    pub ptr_ty: u32,
    pub pointee_ty: u32,
    pub storage_class: u32,
    pub initializer: Option<u32>,
}

/// Parsed `OpEntryPoint` record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryPoint {
    pub exec_model: u32,
    pub func_id: u32,
    pub name: String,
    pub interface: Vec<u32>,
}

/// Parsed `OpExecutionMode` record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedExecMode {
    pub mode: u32,
    pub literals: SmallVec<[u32; 3]>,
}

/// Decoded instruction inside a basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpvInst {
    pub opcode: u16,
    pub word_offset: usize,
    pub operands: SmallVec<[u32; 6]>,
}

/// Decoded basic block inside a function.
#[derive(Clone, Debug)]
pub struct SpvBlock {
    pub label_id: u32,
    pub insts: Vec<SpvInst>,
}

/// Decoded function with precomputed Reverse Post-Order block ranks for lockstep reconvergence.
#[derive(Clone, Debug)]
pub struct SpvFunction {
    pub id: u32,
    pub ret_ty: u32,
    pub func_ty: u32,
    pub params: Vec<(u32, u32)>,
    pub blocks: Vec<SpvBlock>,
    pub block_index: FxHashMap<u32, usize>,
    pub rpo_rank: FxHashMap<u32, usize>,
}

/// Complete parsed binary SPIR-V 1.5 module.
#[derive(Clone, Debug)]
pub struct ParsedModule {
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub capabilities: Vec<u32>,
    pub extensions: Vec<String>,
    pub ext_inst_imports: FxHashMap<u32, String>,
    pub addressing_model: u32,
    pub memory_model: u32,
    pub entry_points: Vec<EntryPoint>,
    pub execution_modes: FxHashMap<u32, Vec<DecodedExecMode>>,
    pub names: FxHashMap<u32, String>,
    pub member_names: FxHashMap<(u32, u32), String>,
    pub decorations: FxHashMap<u32, Vec<Decoration>>,
    pub member_decorations: FxHashMap<(u32, u32), Vec<Decoration>>,
    pub types: FxHashMap<u32, SpvType>,
    pub constants: FxHashMap<u32, ConstDef>,
    pub globals: FxHashMap<u32, GlobalDef>,
    pub functions: FxHashMap<u32, SpvFunction>,
}

fn decode_literal_string(words: &[u32]) -> Result<(String, usize), InterpError> {
    let mut bytes = Vec::new();
    for (i, &w) in words.iter().enumerate() {
        let b = w.to_le_bytes();
        if let Some(nul) = b.iter().position(|&c| c == 0) {
            bytes.extend_from_slice(&b[..nul]);
            let s = String::from_utf8(bytes)
                .map_err(|e| InterpError::Decode(format!("invalid UTF-8 string: {e}")))?;
            return Ok((s, i + 1));
        }
        bytes.extend_from_slice(&b);
    }
    Err(InterpError::Decode("unterminated literal string".to_string()))
}

fn parse_decoration(dec: u32, extra: &[u32]) -> Result<Decoration, InterpError> {
    let need1 = |name: &str| -> Result<u32, InterpError> {
        extra
            .first()
            .copied()
            .ok_or_else(|| InterpError::Decode(format!("decoration {name} missing literal")))
    };
    Ok(match dec {
        spv::dec::SPEC_ID => Decoration::SpecId(need1("SpecId")?),
        spv::dec::BLOCK => Decoration::Block,
        spv::dec::ARRAY_STRIDE => Decoration::ArrayStride(need1("ArrayStride")?),
        spv::dec::BUILT_IN => Decoration::BuiltIn(need1("BuiltIn")?),
        spv::dec::FLAT => Decoration::Flat,
        spv::dec::COHERENT => Decoration::Coherent,
        spv::dec::NON_WRITABLE => Decoration::NonWritable,
        spv::dec::LOCATION => Decoration::Location(need1("Location")?),
        spv::dec::COMPONENT => Decoration::Component(need1("Component")?),
        spv::dec::BINDING => Decoration::Binding(need1("Binding")?),
        spv::dec::DESCRIPTOR_SET => Decoration::DescriptorSet(need1("DescriptorSet")?),
        spv::dec::OFFSET => Decoration::Offset(need1("Offset")?),
        spv::dec::NO_CONTRACTION => Decoration::NoContraction,
        spv::dec::PER_PRIMITIVE_EXT => Decoration::PerPrimitiveEXT,
        spv::dec::PER_VERTEX_KHR => Decoration::PerVertexKHR,
        spv::dec::NON_UNIFORM => Decoration::NonUniform,
        other => Decoration::Other(other, SmallVec::from_slice(extra)),
    })
}

impl ParsedModule {
    /// Parses a binary SPIR-V word stream into a [`ParsedModule`] without panicking on bad input.
    pub fn parse(words: &[u32]) -> Result<Self, InterpError> {
        if words.len() < 5 {
            return Err(InterpError::Decode(format!(
                "SPIR-V binary too short: {} words (need >= 5)",
                words.len()
            )));
        }
        if words[0] != spv::MAGIC {
            return Err(InterpError::Decode(format!(
                "invalid SPIR-V magic 0x{:08X} (expected 0x{:08X})",
                words[0],
                spv::MAGIC
            )));
        }
        if words[3] == 0 {
            return Err(InterpError::Decode("SPIR-V bound must be >= 1".to_string()));
        }

        let mut m = Self {
            version: words[1],
            generator: words[2],
            bound: words[3],
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_inst_imports: FxHashMap::default(),
            addressing_model: 0,
            memory_model: 1,
            entry_points: Vec::new(),
            execution_modes: FxHashMap::default(),
            names: FxHashMap::default(),
            member_names: FxHashMap::default(),
            decorations: FxHashMap::default(),
            member_decorations: FxHashMap::default(),
            types: FxHashMap::default(),
            constants: FxHashMap::default(),
            globals: FxHashMap::default(),
            functions: FxHashMap::default(),
        };

        let mut cur_func: Option<SpvFunction> = None;
        let mut pos = 5usize;

        while pos < words.len() {
            let hdr = words[pos];
            let wc = (hdr >> 16) as usize;
            let opc = (hdr & 0xFFFF) as u16;
            if wc == 0 || pos + wc > words.len() {
                return Err(InterpError::Decode(format!(
                    "truncated instruction at word {pos}: word_count={wc}, total={}",
                    words.len()
                )));
            }
            let ops = &words[pos + 1..pos + wc];
            let check = |min: usize, name: &str| -> Result<(), InterpError> {
                if ops.len() < min {
                    Err(InterpError::Decode(format!(
                        "{name} at word {pos} needs >= {min} operands, got {}",
                        ops.len()
                    )))
                } else {
                    Ok(())
                }
            };

            if let Some(func) = cur_func.as_mut() {
                match opc {
                    spv::op::FUNCTION_END => {
                        if let Some(mut finished) = cur_func.take() {
                            finished.rpo_rank =
                                compute_rpo_ranks(&finished.blocks, &finished.block_index);
                            m.functions.insert(finished.id, finished);
                        }
                    }
                    spv::op::FUNCTION_PARAMETER => {
                        check(2, "OpFunctionParameter")?;
                        func.params.push((ops[1], ops[0]));
                    }
                    spv::op::LABEL => {
                        check(1, "OpLabel")?;
                        let lbl = ops[0];
                        let idx = func.blocks.len();
                        func.block_index.insert(lbl, idx);
                        func.blocks.push(SpvBlock {
                            label_id: lbl,
                            insts: Vec::new(),
                        });
                    }
                    spv::op::LINE | spv::op::NO_LINE | spv::op::NOP => {}
                    _ => {
                        let min_ops = spv::min_body_operands(opc);
                        if ops.len() < min_ops {
                            return Err(InterpError::Decode(format!(
                                "body opcode {opc} at word {pos} needs >= {min_ops} operands, got {}",
                                ops.len()
                            )));
                        }
                        let blk = func.blocks.last_mut().ok_or_else(|| {
                            InterpError::Decode(format!(
                                "instruction opcode {opc} at word {pos} before OpLabel"
                            ))
                        })?;
                        blk.insts.push(SpvInst {
                            opcode: opc,
                            word_offset: pos,
                            operands: SmallVec::from_slice(ops),
                        });
                    }
                }
                pos += wc;
                continue;
            }

            m.parse_module_inst(opc, pos, ops, &mut cur_func)?;
            pos += wc;
        }

        if let Some(f) = cur_func {
            return Err(InterpError::Decode(format!(
                "unterminated OpFunction %{} (missing OpFunctionEnd)",
                f.id
            )));
        }

        Ok(m)
    }

    fn parse_module_inst(
        &mut self,
        opc: u16,
        pos: usize,
        ops: &[u32],
        cur_func: &mut Option<SpvFunction>,
    ) -> Result<(), InterpError> {
        let check = |min: usize, name: &str| -> Result<(), InterpError> {
            if ops.len() < min {
                Err(InterpError::Decode(format!(
                    "{name} at word {pos} needs >= {min} operands, got {}",
                    ops.len()
                )))
            } else {
                Ok(())
            }
        };

        match opc {
            spv::op::NOP | spv::op::SOURCE | spv::op::SOURCE_EXTENSION | spv::op::STRING
            | spv::op::LINE | spv::op::NO_LINE => {}
            spv::op::CAPABILITY => {
                check(1, "OpCapability")?;
                self.capabilities.push(ops[0]);
            }
            spv::op::EXTENSION => {
                check(1, "OpExtension")?;
                let (ext, _) = decode_literal_string(ops)?;
                self.extensions.push(ext);
            }
            spv::op::EXT_INST_IMPORT => {
                check(2, "OpExtInstImport")?;
                let (name, _) = decode_literal_string(&ops[1..])?;
                self.ext_inst_imports.insert(ops[0], name);
            }
            spv::op::MEMORY_MODEL => {
                check(2, "OpMemoryModel")?;
                self.addressing_model = ops[0];
                self.memory_model = ops[1];
            }
            spv::op::ENTRY_POINT => {
                check(3, "OpEntryPoint")?;
                let (name, str_words) = decode_literal_string(&ops[2..])?;
                let iface = ops[2 + str_words..].to_vec();
                self.entry_points.push(EntryPoint {
                    exec_model: ops[0],
                    func_id: ops[1],
                    name,
                    interface: iface,
                });
            }
            spv::op::EXECUTION_MODE | spv::op::EXECUTION_MODE_ID => {
                check(2, "OpExecutionMode")?;
                self.execution_modes
                    .entry(ops[0])
                    .or_default()
                    .push(DecodedExecMode {
                        mode: ops[1],
                        literals: SmallVec::from_slice(&ops[2..]),
                    });
            }
            spv::op::NAME => {
                check(2, "OpName")?;
                let (name, _) = decode_literal_string(&ops[1..])?;
                self.names.insert(ops[0], name);
            }
            spv::op::MEMBER_NAME => {
                check(3, "OpMemberName")?;
                let (name, _) = decode_literal_string(&ops[2..])?;
                self.member_names.insert((ops[0], ops[1]), name);
            }
            spv::op::DECORATE => {
                check(2, "OpDecorate")?;
                let d = parse_decoration(ops[1], &ops[2..])?;
                self.decorations.entry(ops[0]).or_default().push(d);
            }
            spv::op::MEMBER_DECORATE => {
                check(3, "OpMemberDecorate")?;
                let d = parse_decoration(ops[2], &ops[3..])?;
                self.member_decorations
                    .entry((ops[0], ops[1]))
                    .or_default()
                    .push(d);
            }
            spv::op::TYPE_VOID => {
                check(1, "OpTypeVoid")?;
                self.types.insert(ops[0], SpvType::Void);
            }
            spv::op::TYPE_BOOL => {
                check(1, "OpTypeBool")?;
                self.types.insert(ops[0], SpvType::Bool);
            }
            spv::op::TYPE_INT => {
                check(3, "OpTypeInt")?;
                if !matches!(ops[1], 8 | 16 | 32 | 64) {
                    return Err(InterpError::Decode(format!(
                        "unsupported OpTypeInt width {} at word {pos}",
                        ops[1]
                    )));
                }
                self.types.insert(
                    ops[0],
                    SpvType::Int {
                        width: ops[1],
                        signed: ops[2] != 0,
                    },
                );
            }
            spv::op::TYPE_FLOAT => {
                check(2, "OpTypeFloat")?;
                if !matches!(ops[1], 16 | 32 | 64) {
                    return Err(InterpError::Decode(format!(
                        "unsupported OpTypeFloat width {} at word {pos}",
                        ops[1]
                    )));
                }
                self.types.insert(ops[0], SpvType::Float { width: ops[1] });
            }
            spv::op::TYPE_VECTOR => {
                check(3, "OpTypeVector")?;
                if !(2..=4).contains(&ops[2]) {
                    return Err(InterpError::Decode(format!(
                        "unsupported OpTypeVector count {} at word {pos}",
                        ops[2]
                    )));
                }
                self.types.insert(
                    ops[0],
                    SpvType::Vector {
                        elem: ops[1],
                        count: ops[2],
                    },
                );
            }
            spv::op::TYPE_MATRIX => {
                check(3, "OpTypeMatrix")?;
                self.types.insert(
                    ops[0],
                    SpvType::Matrix {
                        col: ops[1],
                        cols: ops[2],
                    },
                );
            }
            spv::op::TYPE_IMAGE => {
                check(8, "OpTypeImage")?;
                self.types.insert(
                    ops[0],
                    SpvType::Image {
                        sampled_type: ops[1],
                        dim: ops[2],
                        depth: ops[3],
                        arrayed: ops[4] != 0,
                        ms: ops[5] != 0,
                        sampled: ops[6],
                        format: ops[7],
                    },
                );
            }
            spv::op::TYPE_SAMPLER => {
                check(1, "OpTypeSampler")?;
                self.types.insert(ops[0], SpvType::Sampler);
            }
            spv::op::TYPE_SAMPLED_IMAGE => {
                check(2, "OpTypeSampledImage")?;
                self.types
                    .insert(ops[0], SpvType::SampledImage { image_type: ops[1] });
            }
            spv::op::TYPE_ARRAY => {
                check(3, "OpTypeArray")?;
                self.types.insert(
                    ops[0],
                    SpvType::Array {
                        elem: ops[1],
                        len_id: ops[2],
                    },
                );
            }
            spv::op::TYPE_RUNTIME_ARRAY => {
                check(2, "OpTypeRuntimeArray")?;
                self.types
                    .insert(ops[0], SpvType::RuntimeArray { elem: ops[1] });
            }
            spv::op::TYPE_STRUCT => {
                check(1, "OpTypeStruct")?;
                self.types.insert(
                    ops[0],
                    SpvType::Struct {
                        members: ops[1..].to_vec(),
                    },
                );
            }
            spv::op::TYPE_POINTER => {
                check(3, "OpTypePointer")?;
                self.types.insert(
                    ops[0],
                    SpvType::Pointer {
                        storage_class: ops[1],
                        pointee: ops[2],
                    },
                );
            }
            spv::op::TYPE_FUNCTION => {
                check(2, "OpTypeFunction")?;
                self.types.insert(
                    ops[0],
                    SpvType::Function {
                        ret: ops[1],
                        params: ops[2..].to_vec(),
                    },
                );
            }
            spv::op::CONSTANT_TRUE => {
                check(2, "OpConstantTrue")?;
                self.constants
                    .insert(ops[1], ConstDef::Bool { ty: ops[0], val: true });
            }
            spv::op::CONSTANT_FALSE => {
                check(2, "OpConstantFalse")?;
                self.constants
                    .insert(ops[1], ConstDef::Bool { ty: ops[0], val: false });
            }
            spv::op::CONSTANT => {
                check(3, "OpConstant")?;
                self.constants.insert(
                    ops[1],
                    ConstDef::Scalar {
                        ty: ops[0],
                        words: SmallVec::from_slice(&ops[2..]),
                    },
                );
            }
            spv::op::CONSTANT_COMPOSITE => {
                check(2, "OpConstantComposite")?;
                self.constants.insert(
                    ops[1],
                    ConstDef::Composite {
                        ty: ops[0],
                        constituents: ops[2..].to_vec(),
                    },
                );
            }
            spv::op::CONSTANT_NULL => {
                check(2, "OpConstantNull")?;
                self.constants.insert(ops[1], ConstDef::Null { ty: ops[0] });
            }
            spv::op::UNDEF => {
                check(2, "OpUndef")?;
                self.constants.insert(ops[1], ConstDef::Undef { ty: ops[0] });
            }
            spv::op::SPEC_CONSTANT_TRUE => {
                check(2, "OpSpecConstantTrue")?;
                self.constants.insert(
                    ops[1],
                    ConstDef::SpecBool {
                        ty: ops[0],
                        default: true,
                    },
                );
            }
            spv::op::SPEC_CONSTANT_FALSE => {
                check(2, "OpSpecConstantFalse")?;
                self.constants.insert(
                    ops[1],
                    ConstDef::SpecBool {
                        ty: ops[0],
                        default: false,
                    },
                );
            }
            spv::op::SPEC_CONSTANT => {
                check(3, "OpSpecConstant")?;
                self.constants.insert(
                    ops[1],
                    ConstDef::SpecScalar {
                        ty: ops[0],
                        default_words: SmallVec::from_slice(&ops[2..]),
                    },
                );
            }
            spv::op::SPEC_CONSTANT_COMPOSITE => {
                check(2, "OpSpecConstantComposite")?;
                self.constants.insert(
                    ops[1],
                    ConstDef::SpecComposite {
                        ty: ops[0],
                        constituents: ops[2..].to_vec(),
                    },
                );
            }
            spv::op::VARIABLE => {
                check(3, "OpVariable")?;
                let ptr_ty = ops[0];
                let pointee_ty = match self.types.get(&ptr_ty) {
                    Some(SpvType::Pointer { pointee, .. }) => *pointee,
                    _ => {
                        return Err(InterpError::Decode(format!(
                            "global OpVariable %{} pointer type %{ptr_ty} invalid",
                            ops[1]
                        )));
                    }
                };
                self.globals.insert(
                    ops[1],
                    GlobalDef {
                        id: ops[1],
                        ptr_ty,
                        pointee_ty,
                        storage_class: ops[2],
                        initializer: ops.get(3).copied(),
                    },
                );
            }
            spv::op::FUNCTION => {
                check(4, "OpFunction")?;
                *cur_func = Some(SpvFunction {
                    id: ops[1],
                    ret_ty: ops[0],
                    func_ty: ops[3],
                    params: Vec::new(),
                    blocks: Vec::new(),
                    block_index: FxHashMap::default(),
                    rpo_rank: FxHashMap::default(),
                });
            }
            _ => {
                return Err(InterpError::Decode(format!(
                    "unexpected module-level opcode {opc} at word {pos}"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_binaries_without_panicking() {
        assert!(ParsedModule::parse(&[]).is_err());
        assert!(ParsedModule::parse(&[0, 0, 0, 1, 0]).is_err());
        assert!(ParsedModule::parse(&[spv::MAGIC, 0x0001_0500, 0, 0, 0]).is_err());
        assert!(
            ParsedModule::parse(&[spv::MAGIC, 0x0001_0500, 0, 2, 0, (4 << 16) | 17]).is_err()
        );
        assert!(ParsedModule::parse(&[spv::MAGIC, 0x0001_0500, 0, 2, 0, 17]).is_err());
        assert!(
            ParsedModule::parse(&[spv::MAGIC, 0x0001_0500, 0, 2, 0, (2 << 16) | 10, 0x4141_4141])
                .is_err()
        );
    }
}

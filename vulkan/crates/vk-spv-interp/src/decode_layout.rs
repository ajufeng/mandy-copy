//! Type layout, decoration query, and constant/spec-constant resolution for [`ParsedModule`].

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::InterpError;
use crate::decode::{ConstDef, Decoration, EntryPoint, ParsedModule, SpecOverride, SpvBlock, SpvType, spv};
use crate::value::{Scalar, Value};

pub(crate) fn compute_rpo_ranks(
    blocks: &[SpvBlock],
    block_index: &FxHashMap<u32, usize>,
) -> FxHashMap<u32, usize> {
    let mut ranks = FxHashMap::default();
    if blocks.is_empty() {
        return ranks;
    }
    let mut visited = vec![false; blocks.len()];
    let mut postorder = Vec::with_capacity(blocks.len());
    let mut stack: Vec<(usize, usize, SmallVec<[usize; 4]>)> = Vec::new();

    visited[0] = true;
    let succs0: SmallVec<[usize; 4]> = block_successors(&blocks[0])
        .into_iter()
        .filter_map(|lbl| block_index.get(&lbl).copied())
        .collect();
    stack.push((0, 0, succs0));

    while let Some((bidx, cursor, succs)) = stack.last_mut() {
        if *cursor < succs.len() {
            let next = succs[*cursor];
            *cursor += 1;
            if !visited[next] {
                visited[next] = true;
                let nsuccs: SmallVec<[usize; 4]> = block_successors(&blocks[next])
                    .into_iter()
                    .filter_map(|lbl| block_index.get(&lbl).copied())
                    .collect();
                stack.push((next, 0, nsuccs));
            }
        } else {
            let finished = *bidx;
            stack.pop();
            postorder.push(finished);
        }
    }
    postorder.reverse();
    for (rank, &bidx) in postorder.iter().enumerate() {
        ranks.insert(blocks[bidx].label_id, rank);
    }
    for (bidx, blk) in blocks.iter().enumerate() {
        if !visited[bidx] {
            ranks.insert(blk.label_id, usize::MAX);
        }
    }
    ranks
}

fn block_successors(block: &SpvBlock) -> SmallVec<[u32; 4]> {
    let mut succs = SmallVec::new();
    // Visit structured merge targets FIRST in DFS so they finish first in postorder and
    // receive strictly HIGHER RPO ranks than loop body/continue and selection arms.
    if block.insts.len() >= 2 {
        let merge_inst = &block.insts[block.insts.len() - 2];
        match merge_inst.opcode {
            spv::op::LOOP_MERGE if merge_inst.operands.len() >= 2 => {
                succs.push(merge_inst.operands[0]);
            }
            spv::op::SELECTION_MERGE if !merge_inst.operands.is_empty() => {
                succs.push(merge_inst.operands[0]);
            }
            _ => {}
        }
    }
    let Some(last) = block.insts.last() else {
        return succs;
    };
    let mut push_unique = |t: u32| {
        if !succs.contains(&t) {
            succs.push(t);
        }
    };
    match last.opcode {
        spv::op::BRANCH => {
            if let Some(&t) = last.operands.first() {
                push_unique(t);
            }
        }
        spv::op::BRANCH_CONDITIONAL => {
            if last.operands.len() >= 3 {
                push_unique(last.operands[1]);
                push_unique(last.operands[2]);
            }
        }
        spv::op::SWITCH if last.operands.len() >= 2 => {
            push_unique(last.operands[1]);
            let mut i = 3;
            while i < last.operands.len() {
                push_unique(last.operands[i]);
                i += 2;
            }
        }
        _ => {}
    }
    succs
}

impl ParsedModule {
    pub fn find_entry_point(&self, name: Option<&str>) -> Result<&EntryPoint, InterpError> {
        match name {
            Some(n) => self
                .entry_points
                .iter()
                .find(|ep| ep.name == n)
                .ok_or_else(|| InterpError::MissingEntryPoint(n.to_string())),
            None => self
                .entry_points
                .first()
                .ok_or_else(|| InterpError::MissingEntryPoint("<default>".to_string())),
        }
    }

    pub fn local_size(&self, entry_func: u32) -> [u32; 3] {
        if let Some(modes) = self.execution_modes.get(&entry_func) {
            for m in modes {
                if m.mode == spv::exec_mode::LOCAL_SIZE && m.literals.len() >= 3 {
                    return [m.literals[0].max(1), m.literals[1].max(1), m.literals[2].max(1)];
                }
            }
        }
        [1, 1, 1]
    }

    pub fn get_spec_id(&self, id: u32) -> Option<u32> {
        self.decorations.get(&id)?.iter().find_map(|d| match *d {
            Decoration::SpecId(s) => Some(s),
            _ => None,
        })
    }

    pub fn get_builtin(&self, id: u32) -> Option<u32> {
        self.decorations.get(&id)?.iter().find_map(|d| match *d {
            Decoration::BuiltIn(b) => Some(b),
            _ => None,
        })
    }

    pub fn get_member_builtin(&self, struct_ty: u32, member: u32) -> Option<u32> {
        self.member_decorations
            .get(&(struct_ty, member))?
            .iter()
            .find_map(|d| match *d {
                Decoration::BuiltIn(b) => Some(b),
                _ => None,
            })
    }

    pub fn get_location(&self, id: u32) -> Option<u32> {
        self.decorations.get(&id)?.iter().find_map(|d| match *d {
            Decoration::Location(l) => Some(l),
            _ => None,
        })
    }

    pub fn get_set_binding(&self, id: u32) -> Option<(u32, u32)> {
        let decs = self.decorations.get(&id)?;
        let set = decs.iter().find_map(|d| match *d {
            Decoration::DescriptorSet(s) => Some(s),
            _ => None,
        });
        let binding = decs.iter().find_map(|d| match *d {
            Decoration::Binding(b) => Some(b),
            _ => None,
        });
        match (set, binding) {
            (Some(s), Some(b)) => Some((s, b)),
            (None, Some(b)) => Some((0, b)),
            _ => None,
        }
    }

    pub fn get_array_stride(&self, ty_id: u32) -> Option<u64> {
        self.decorations.get(&ty_id)?.iter().find_map(|d| match *d {
            Decoration::ArrayStride(s) => Some(s as u64),
            _ => None,
        })
    }

    pub fn get_member_offset(&self, struct_ty: u32, member: u32) -> Option<u64> {
        self.member_decorations
            .get(&(struct_ty, member))?
            .iter()
            .find_map(|d| match *d {
                Decoration::Offset(o) => Some(o as u64),
                _ => None,
            })
    }

    /// Resolves a module constant / spec-constant / undef into a runtime [`Value`].
    pub fn resolve_const(
        &self,
        id: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
    ) -> Result<Value, InterpError> {
        self.resolve_const_depth(id, spec_overrides, 0)
    }

    fn resolve_const_depth(
        &self,
        id: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
        depth: usize,
    ) -> Result<Value, InterpError> {
        if depth > 64 {
            return Err(InterpError::Decode(format!(
                "cyclic constant definition at %{id}"
            )));
        }
        let def = self.constants.get(&id).ok_or(InterpError::MissingId(id))?;
        match def {
            ConstDef::Bool { val, .. } => Ok(Value::Bool(*val)),
            ConstDef::Scalar { ty, words } => self.decode_scalar_words(*ty, words),
            ConstDef::Composite { ty, constituents }
            | ConstDef::SpecComposite { ty, constituents } => {
                let mut elems = Vec::with_capacity(constituents.len());
                for &c in constituents {
                    elems.push(self.resolve_const_depth(c, spec_overrides, depth + 1)?);
                }
                if matches!(self.types.get(ty), Some(SpvType::Vector { .. })) {
                    let mut scalars = SmallVec::with_capacity(elems.len());
                    for e in elems {
                        scalars.push(e.as_scalar().unwrap_or(Scalar::Poison));
                    }
                    Ok(Value::Vec(scalars))
                } else {
                    Ok(Value::Composite(elems))
                }
            }
            ConstDef::Null { ty } => self.zero_value(*ty, spec_overrides),
            ConstDef::Undef { .. } => Ok(Value::Poison),
            ConstDef::SpecBool { default, .. } => {
                if let Some(sid) = self.get_spec_id(id)
                    && let Some(SpecOverride::Bool(b)) = spec_overrides.get(&sid)
                {
                    return Ok(Value::Bool(*b));
                }
                Ok(Value::Bool(*default))
            }
            ConstDef::SpecScalar { ty, default_words } => {
                if let Some(sid) = self.get_spec_id(id)
                    && let Some(&ov) = spec_overrides.get(&sid)
                {
                    return self.apply_spec_override(*ty, ov);
                }
                self.decode_scalar_words(*ty, default_words)
            }
        }
    }

    fn apply_spec_override(&self, ty_id: u32, ov: SpecOverride) -> Result<Value, InterpError> {
        match (self.types.get(&ty_id), ov) {
            (Some(SpvType::Bool), SpecOverride::Bool(b)) => Ok(Value::Bool(b)),
            (Some(SpvType::Int { width: 32, signed: false }), SpecOverride::U32(v)) => {
                Ok(Value::U32(v))
            }
            (Some(SpvType::Int { width: 32, signed: true }), SpecOverride::I32(v)) => {
                Ok(Value::I32(v))
            }
            (Some(SpvType::Int { width: 32, signed: true }), SpecOverride::U32(v)) => {
                Ok(Value::I32(v as i32))
            }
            (Some(SpvType::Int { width: 64, signed: false }), SpecOverride::U64(v)) => {
                Ok(Value::U64(v))
            }
            (Some(SpvType::Float { width: 32 }), SpecOverride::F32(v)) => Ok(Value::F32(v)),
            (Some(SpvType::Float { width: 64 }), SpecOverride::F64(v)) => Ok(Value::F64(v)),
            _ => Err(InterpError::TypeMismatch {
                context: "SpecOverride",
                detail: format!("override {ov:?} does not match type %{ty_id}"),
            }),
        }
    }

    fn decode_scalar_words(&self, ty_id: u32, words: &[u32]) -> Result<Value, InterpError> {
        let ty = self.types.get(&ty_id).ok_or(InterpError::MissingId(ty_id))?;
        let lo = words.first().copied().unwrap_or(0);
        let hi = words.get(1).copied().unwrap_or(0);
        let bits64 = (lo as u64) | ((hi as u64) << 32);
        match *ty {
            SpvType::Int { width, signed } => Scalar::from_int_bits(width, signed, bits64)
                .map(Scalar::into_value)
                .ok_or_else(|| InterpError::Decode(format!("unsupported int width {width}"))),
            SpvType::Float { width: 16 } => Ok(Value::F16(lo as u16)),
            SpvType::Float { width: 32 } => Ok(Value::F32(f32::from_bits(lo))),
            SpvType::Float { width: 64 } => Ok(Value::F64(f64::from_bits(bits64))),
            _ => Err(InterpError::TypeMismatch {
                context: "OpConstant",
                detail: format!("non-scalar constant type %{ty_id}"),
            }),
        }
    }

    /// Constructs a shape-preserving `Poison` value for `ty_id` (preserves vector lane counts!).
    pub fn poison_for_type(&self, ty_id: u32) -> Value {
        match self.types.get(&ty_id) {
            Some(SpvType::Vector { count, .. }) if (2..=4).contains(count) => {
                Value::Vec(smallvec::smallvec![Scalar::Poison; *count as usize])
            }
            _ => Value::Poison,
        }
    }

    /// Creates a zero-initialized value of `ty_id` (for `OpConstantNull` and default variables).
    pub fn zero_value(
        &self,
        ty_id: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
    ) -> Result<Value, InterpError> {
        self.zero_value_depth(ty_id, spec_overrides, 0)
    }

    fn zero_value_depth(
        &self,
        ty_id: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
        depth: usize,
    ) -> Result<Value, InterpError> {
        if depth > 32 {
            return Err(InterpError::Decode(format!("cyclic type %{ty_id}")));
        }
        let ty = self.types.get(&ty_id).ok_or(InterpError::MissingId(ty_id))?;
        Ok(match ty {
            SpvType::Bool => Value::Bool(false),
            SpvType::Int { width, signed } => Scalar::from_int_bits(*width, *signed, 0)
                .ok_or_else(|| InterpError::Decode(format!("unsupported int width {width}")))?
                .into_value(),
            SpvType::Float { width: 16 } => Value::F16(0),
            SpvType::Float { width: 32 } => Value::F32(0.0),
            SpvType::Float { width: 64 } => Value::F64(0.0),
            SpvType::Vector { elem, count } => {
                if !(2..=4).contains(count) {
                    return Err(InterpError::Decode(format!("invalid vector count {count}")));
                }
                let z = self
                    .zero_value_depth(*elem, spec_overrides, depth + 1)?
                    .as_scalar()
                    .unwrap_or(Scalar::U32(0));
                let mut lanes = SmallVec::with_capacity(*count as usize);
                for _ in 0..*count {
                    lanes.push(z);
                }
                Value::Vec(lanes)
            }
            SpvType::Matrix { col, cols } => {
                if !(2..=4).contains(cols) {
                    return Err(InterpError::Decode(format!("invalid matrix cols {cols}")));
                }
                let mut v = Vec::with_capacity(*cols as usize);
                for _ in 0..*cols {
                    v.push(self.zero_value_depth(*col, spec_overrides, depth + 1)?);
                }
                Value::Composite(v)
            }
            SpvType::Array { elem, len_id } => {
                let len = self
                    .resolve_const(*len_id, spec_overrides)?
                    .as_u64()
                    .unwrap_or(0);
                if len > 65_536 {
                    return Err(InterpError::Decode(format!(
                        "OpTypeArray length {len} exceeds interpreter limit 65536"
                    )));
                }
                let len = len as usize;
                let mut v = Vec::with_capacity(len);
                for _ in 0..len {
                    v.push(self.zero_value_depth(*elem, spec_overrides, depth + 1)?);
                }
                Value::Composite(v)
            }
            SpvType::Struct { members } => {
                let mut v = Vec::with_capacity(members.len());
                for &m in members {
                    v.push(self.zero_value_depth(m, spec_overrides, depth + 1)?);
                }
                Value::Composite(v)
            }
            _ => Value::Poison,
        })
    }

    /// Computes natural byte size of a type (respecting `Offset` and `ArrayStride` decorations).
    pub fn type_byte_size(
        &self,
        ty_id: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
    ) -> Option<u64> {
        self.type_byte_size_depth(ty_id, spec_overrides, 0)
    }

    fn type_byte_size_depth(
        &self,
        ty_id: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
        depth: usize,
    ) -> Option<u64> {
        if depth > 32 {
            return None;
        }
        match self.types.get(&ty_id)? {
            SpvType::Bool => Some(4),
            SpvType::Int { width, .. } | SpvType::Float { width } => {
                Some((*width as u64).div_ceil(8))
            }
            SpvType::Vector { elem, count } => self
                .type_byte_size_depth(*elem, spec_overrides, depth + 1)?
                .checked_mul(*count as u64),
            SpvType::Matrix { col, cols } => self
                .type_byte_size_depth(*col, spec_overrides, depth + 1)?
                .checked_mul(*cols as u64),
            SpvType::Array { elem, len_id } => {
                let len = self.resolve_const(*len_id, spec_overrides).ok()?.as_u64()?;
                let stride = self
                    .get_array_stride(ty_id)
                    .or_else(|| self.type_byte_size_depth(*elem, spec_overrides, depth + 1))?;
                len.checked_mul(stride)
            }
            SpvType::Struct { members } => {
                let mut total = 0u64;
                for (i, &m) in members.iter().enumerate() {
                    let off = self.get_member_offset(ty_id, i as u32).unwrap_or(total);
                    let msz = self.type_byte_size_depth(m, spec_overrides, depth + 1)?;
                    total = total.max(off.checked_add(msz)?);
                }
                Some(total)
            }
            SpvType::Pointer {
                storage_class: spv::sc::PHYSICAL_STORAGE_BUFFER,
                ..
            } => Some(8),
            _ => None,
        }
    }

    /// Computes member offset inside a struct (explicit `Offset` decoration or tightly packed sum).
    pub fn struct_member_offset(
        &self,
        struct_ty: u32,
        member_idx: u32,
        spec_overrides: &FxHashMap<u32, SpecOverride>,
    ) -> Option<u64> {
        if let Some(off) = self.get_member_offset(struct_ty, member_idx) {
            return Some(off);
        }
        let SpvType::Struct { members } = self.types.get(&struct_ty)? else {
            return None;
        };
        let mut off = 0u64;
        for (i, &m) in members.iter().enumerate() {
            if i as u32 == member_idx {
                return Some(off);
            }
            let sz = self.type_byte_size(m, spec_overrides)?;
            off = off.checked_add(sz)?;
        }
        None
    }

    /// Returns whether `var_id` or `struct_ty`'s member has `PerPrimitiveEXT`.
    pub fn is_per_primitive(&self, var_id: u32, struct_ty: u32, member_idx: Option<u32>) -> bool {
        if let Some(decs) = self.decorations.get(&var_id)
            && decs.iter().any(|d| matches!(d, Decoration::PerPrimitiveEXT))
        {
            return true;
        }
        if let Some(m) = member_idx
            && let Some(decs) = self.member_decorations.get(&(struct_ty, m))
            && decs.iter().any(|d| matches!(d, Decoration::PerPrimitiveEXT))
        {
            return true;
        }
        false
    }
}

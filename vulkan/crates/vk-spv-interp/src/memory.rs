//! Simulated GPU memory spaces: PSB/SSBO flat buffers, Workgroup LDS with optional race check,
//! PushConstant & Uniform (`TailUbo128`), plus [`DispatchEnv`] and [`MemoryState`].

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::InterpError;
use crate::decode::{ParsedModule, SpecOverride, SpvType, spv};
pub use crate::image::{GeometryOutput, ImageData, MeshOutput};
use crate::value::{Addr, PointerVal, Scalar, Value};
pub use crate::workgroup::WorkgroupVarMem;

/// Atomic read-modify-write operation kind for buffers, LDS, and storage images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Exchange,
    IAdd,
    ISub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
}

pub(crate) fn apply_atomic_u32(op: AtomicOp, old: u32, operand: u32) -> u32 {
    match op {
        AtomicOp::Exchange => operand,
        AtomicOp::IAdd => old.wrapping_add(operand),
        AtomicOp::ISub => old.wrapping_sub(operand),
        AtomicOp::SMin => (old as i32).min(operand as i32) as u32,
        AtomicOp::UMin => old.min(operand),
        AtomicOp::SMax => (old as i32).max(operand as i32) as u32,
        AtomicOp::UMax => old.max(operand),
        AtomicOp::And => old & operand,
        AtomicOp::Or => old | operand,
        AtomicOp::Xor => old ^ operand,
    }
}

pub(crate) fn apply_atomic_u64(op: AtomicOp, old: u64, operand: u64) -> u64 {
    match op {
        AtomicOp::Exchange => operand,
        AtomicOp::IAdd => old.wrapping_add(operand),
        AtomicOp::ISub => old.wrapping_sub(operand),
        AtomicOp::SMin => (old as i64).min(operand as i64) as u64,
        AtomicOp::UMin => old.min(operand),
        AtomicOp::SMax => (old as i64).max(operand as i64) as u64,
        AtomicOp::UMax => old.max(operand),
        AtomicOp::And => old & operand,
        AtomicOp::Or => old | operand,
        AtomicOp::Xor => old ^ operand,
    }
}

/// Byte-addressable flat GPU memory buffer with per-byte poison tracking, strict OOB detection,
/// and alignment checks.
#[derive(Clone, Debug)]
pub struct FlatBuffer {
    pub base_addr: u64,
    pub data: Vec<u8>,
    pub poison: Vec<bool>,
}

fn bytes_to_array<const N: usize>(
    bytes: &[u8],
    context: &'static str,
) -> Result<[u8; N], InterpError> {
    bytes.try_into().map_err(|_| InterpError::TypeMismatch {
        context,
        detail: format!("expected {N} bytes, got {}", bytes.len()),
    })
}

impl FlatBuffer {
    pub fn new(base_addr: u64, data: Vec<u8>) -> Self {
        let len = data.len();
        Self {
            base_addr,
            data,
            poison: vec![false; len],
        }
    }

    pub fn zeroed(base_addr: u64, size: usize) -> Self {
        Self {
            base_addr,
            data: vec![0; size],
            poison: vec![false; size],
        }
    }

    #[inline]
    pub fn contains_range(&self, addr: u64, size: usize) -> bool {
        let Some(rel) = addr.checked_sub(self.base_addr) else {
            return false;
        };
        let Some(end) = rel.checked_add(size as u64) else {
            return false;
        };
        end <= self.data.len() as u64
    }

    pub fn check_bounds(
        &self,
        space: &'static str,
        addr: u64,
        size: usize,
        align: u32,
    ) -> Result<(), InterpError> {
        let _ = self.checked_slice_range(space, addr, size, align)?;
        Ok(())
    }

    fn checked_slice_range(
        &self,
        space: &'static str,
        addr: u64,
        size: usize,
        align: u32,
    ) -> Result<(usize, usize), InterpError> {
        if align > 1 && !addr.is_multiple_of(align as u64) {
            return Err(InterpError::MisalignedAccess { space, addr, align });
        }
        let rel = addr.checked_sub(self.base_addr).ok_or(InterpError::OutOfBounds {
            space,
            addr,
            size,
            limit: self.data.len(),
        })?;
        let end = rel.checked_add(size as u64).ok_or(InterpError::OutOfBounds {
            space,
            addr,
            size,
            limit: self.data.len(),
        })?;
        if end > self.data.len() as u64 {
            return Err(InterpError::OutOfBounds {
                space,
                addr,
                size,
                limit: self.data.len(),
            });
        }
        Ok((rel as usize, end as usize))
    }

    pub fn is_range_poisoned(&self, addr: u64, size: usize) -> bool {
        let Some(rel) = addr.checked_sub(self.base_addr) else {
            return false;
        };
        let Some(end) = rel.checked_add(size as u64) else {
            return false;
        };
        if end > self.poison.len() as u64 {
            return false;
        }
        self.poison[rel as usize..end as usize].iter().any(|&p| p)
    }

    pub fn read_bytes(
        &self,
        space: &'static str,
        addr: u64,
        size: usize,
        align: u32,
    ) -> Result<(&[u8], bool), InterpError> {
        let (start, end) = self.checked_slice_range(space, addr, size, align)?;
        let poisoned = self.poison[start..end].iter().any(|&p| p);
        Ok((&self.data[start..end], poisoned))
    }

    pub fn write_bytes(
        &mut self,
        space: &'static str,
        addr: u64,
        bytes: &[u8],
        poison_mask: bool,
        align: u32,
    ) -> Result<(), InterpError> {
        let (start, end) = self.checked_slice_range(space, addr, bytes.len(), align)?;
        self.data[start..end].copy_from_slice(bytes);
        for p in &mut self.poison[start..end] {
            *p = poison_mask;
        }
        Ok(())
    }

    pub fn read_u32(&self, offset: usize) -> Option<u32> {
        let slice = self.data.get(offset..offset + 4)?;
        Some(u32::from_le_bytes(slice.try_into().ok()?))
    }

    pub fn read_f32(&self, offset: usize) -> Option<f32> {
        Some(f32::from_bits(self.read_u32(offset)?))
    }

    pub fn read_u64(&self, offset: usize) -> Option<u64> {
        let slice = self.data.get(offset..offset + 8)?;
        Some(u64::from_le_bytes(slice.try_into().ok()?))
    }

    pub fn read_value(
        &self,
        module: &ParsedModule,
        spec: &FxHashMap<u32, SpecOverride>,
        space: &'static str,
        ty_id: u32,
        addr: u64,
        align: u32,
    ) -> Result<Value, InterpError> {
        let ty = module.types.get(&ty_id).ok_or(InterpError::MissingId(ty_id))?;
        match ty {
            SpvType::Bool => {
                let (b, p) = self.read_bytes(space, addr, 4, align)?;
                if p {
                    return Ok(Value::Poison);
                }
                Ok(Value::Bool(
                    u32::from_le_bytes(bytes_to_array(b, "FlatBuffer::read_value")?) != 0,
                ))
            }
            SpvType::Int { width, signed } => {
                let n = (*width as usize).div_ceil(8);
                if n == 0 || n > 8 {
                    return Err(InterpError::Decode(format!("unsupported int width {width}")));
                }
                let (b, p) = self.read_bytes(space, addr, n, align)?;
                if p {
                    return Ok(Value::Poison);
                }
                let mut buf = [0u8; 8];
                buf[..n].copy_from_slice(b);
                let bits = u64::from_le_bytes(buf);
                Ok(Scalar::from_int_bits(*width, *signed, bits)
                    .ok_or_else(|| InterpError::Decode(format!("unsupported int width {width}")))?
                    .into_value())
            }
            SpvType::Float { width } => {
                let n = (*width as usize).div_ceil(8);
                if !matches!(width, 16 | 32 | 64) {
                    return Err(InterpError::Decode(format!("unsupported float width {width}")));
                }
                let (b, p) = self.read_bytes(space, addr, n, align)?;
                if p {
                    return Ok(Value::Poison);
                }
                Ok(match width {
                    16 => Value::F16(u16::from_le_bytes(bytes_to_array(
                        b,
                        "FlatBuffer::read_value",
                    )?)),
                    32 => Value::F32(f32::from_le_bytes(bytes_to_array(
                        b,
                        "FlatBuffer::read_value",
                    )?)),
                    64 => Value::F64(f64::from_le_bytes(bytes_to_array(
                        b,
                        "FlatBuffer::read_value",
                    )?)),
                    _ => unreachable!(),
                })
            }
            SpvType::Vector { elem, count } => {
                let elem_sz = module.type_byte_size(*elem, spec).unwrap_or(4);
                let total_u64 = elem_sz
                    .checked_mul(*count as u64)
                    .ok_or(InterpError::OutOfBounds {
                        space,
                        addr,
                        size: usize::MAX,
                        limit: self.data.len(),
                    })?;
                let total_sz = usize::try_from(total_u64).map_err(|_| InterpError::OutOfBounds {
                    space,
                    addr,
                    size: usize::MAX,
                    limit: self.data.len(),
                })?;
                let _ = self.checked_slice_range(space, addr, total_sz, align)?;
                let mut lanes = SmallVec::with_capacity((*count as usize).min(4));
                for i in 0..*count {
                    let v = self.read_value(module, spec, space, *elem, addr + i as u64 * elem_sz, 1)?;
                    lanes.push(v.as_scalar().unwrap_or(Scalar::Poison));
                }
                Ok(Value::Vec(lanes))
            }
            SpvType::Struct { members } => {
                let sz_u64 = module.type_byte_size(ty_id, spec).unwrap_or(0);
                let sz = usize::try_from(sz_u64).map_err(|_| InterpError::OutOfBounds {
                    space,
                    addr,
                    size: usize::MAX,
                    limit: self.data.len(),
                })?;
                let _ = self.checked_slice_range(space, addr, sz, align)?;
                let mut fields = Vec::with_capacity(members.len());
                for (i, &m) in members.iter().enumerate() {
                    let off = module.struct_member_offset(ty_id, i as u32, spec).unwrap_or(0);
                    fields.push(self.read_value(module, spec, space, m, addr + off, 1)?);
                }
                Ok(Value::Composite(fields))
            }
            SpvType::Array { elem, len_id } => {
                let len = module.resolve_const(*len_id, spec)?.as_u64().unwrap_or(0);
                let stride = module
                    .get_array_stride(ty_id)
                    .or_else(|| module.type_byte_size(*elem, spec))
                    .unwrap_or(4);
                let total_u64 = len.checked_mul(stride).ok_or(InterpError::OutOfBounds {
                    space,
                    addr,
                    size: usize::MAX,
                    limit: self.data.len(),
                })?;
                let total_sz = usize::try_from(total_u64).map_err(|_| InterpError::OutOfBounds {
                    space,
                    addr,
                    size: usize::MAX,
                    limit: self.data.len(),
                })?;
                let _ = self.checked_slice_range(space, addr, total_sz, align)?;
                if len > 65_536 {
                    return Err(InterpError::OutOfBounds {
                        space,
                        addr,
                        size: total_sz,
                        limit: 65_536,
                    });
                }
                let mut elems = Vec::with_capacity(len as usize);
                for i in 0..len {
                    elems.push(self.read_value(module, spec, space, *elem, addr + i * stride, 1)?);
                }
                Ok(Value::Composite(elems))
            }
            SpvType::Pointer {
                storage_class: spv::sc::PHYSICAL_STORAGE_BUFFER,
                pointee,
            } => {
                let (b, p) = self.read_bytes(space, addr, 8, align)?;
                if p {
                    return Ok(Value::Poison);
                }
                let raw = u64::from_le_bytes(bytes_to_array(b, "FlatBuffer::read_value")?);
                Ok(Value::Pointer(PointerVal {
                    storage_class: spv::sc::PHYSICAL_STORAGE_BUFFER,
                    ptr_ty: ty_id,
                    base_id: 0,
                    pointee_ty: *pointee,
                    frame_idx: 0,
                    addr: Addr::ByteOffset(raw),
                }))
            }
            _ => Err(InterpError::TypeMismatch {
                context: "FlatBuffer::read_value",
                detail: format!("cannot load type %{ty_id} from {space}"),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_value(
        &mut self,
        module: &ParsedModule,
        spec: &FxHashMap<u32, SpecOverride>,
        space: &'static str,
        ty_id: u32,
        addr: u64,
        align: u32,
        val: &Value,
        trap_on_poison: bool,
        lane: u32,
    ) -> Result<(), InterpError> {
        if matches!(val, Value::Poison) {
            if trap_on_poison {
                return Err(InterpError::PoisonTrap { context: space, lane });
            }
            let sz = module.type_byte_size(ty_id, spec).unwrap_or(4) as usize;
            return self.write_bytes(space, addr, &vec![0u8; sz], true, align);
        }

        let ty = module.types.get(&ty_id).ok_or(InterpError::MissingId(ty_id))?;
        match ty {
            SpvType::Bool => {
                let b = val.as_bool().unwrap_or(false);
                self.write_bytes(space, addr, &(u32::from(b)).to_le_bytes(), false, align)
            }
            SpvType::Int { width, .. } | SpvType::Float { width } => {
                let n = (*width as usize).div_ceil(8);
                let mut bytes = Vec::with_capacity(n);
                match val.as_scalar() {
                    Some(Scalar::Poison) => {
                        if trap_on_poison {
                            return Err(InterpError::PoisonTrap { context: space, lane });
                        }
                        self.write_bytes(space, addr, &vec![0u8; n], true, align)
                    }
                    Some(s) => {
                        s.write_le_bytes(&mut bytes);
                        bytes.resize(n, 0);
                        self.write_bytes(space, addr, &bytes[..n], false, align)
                    }
                    None => Err(InterpError::TypeMismatch {
                        context: "FlatBuffer::write_value",
                        detail: format!("expected scalar for %{ty_id}, got {val:?}"),
                    }),
                }
            }
            SpvType::Vector { elem, count } => {
                let elem_sz = module.type_byte_size(*elem, spec).unwrap_or(4);
                let total_sz = elem_sz
                    .checked_mul(*count as u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or(InterpError::OutOfBounds {
                        space,
                        addr,
                        size: usize::MAX,
                        limit: self.data.len(),
                    })?;
                let _ = self.checked_slice_range(space, addr, total_sz, align)?;
                let Value::Vec(lanes) = val else {
                    return Err(InterpError::TypeMismatch {
                        context: "FlatBuffer::write_value",
                        detail: format!("expected vector for %{ty_id}, got {val:?}"),
                    });
                };
                for (i, &s) in lanes.iter().enumerate() {
                    self.write_value(
                        module,
                        spec,
                        space,
                        *elem,
                        addr + i as u64 * elem_sz,
                        1,
                        &s.into_value(),
                        trap_on_poison,
                        lane,
                    )?;
                }
                Ok(())
            }
            SpvType::Struct { members } => {
                let sz = module
                    .type_byte_size(ty_id, spec)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or(InterpError::OutOfBounds {
                        space,
                        addr,
                        size: usize::MAX,
                        limit: self.data.len(),
                    })?;
                let _ = self.checked_slice_range(space, addr, sz, align)?;
                let Value::Composite(fields) = val else {
                    return Err(InterpError::TypeMismatch {
                        context: "FlatBuffer::write_value",
                        detail: format!("expected composite for struct %{ty_id}"),
                    });
                };
                for (i, (&m, fv)) in members.iter().zip(fields.iter()).enumerate() {
                    let off = module.struct_member_offset(ty_id, i as u32, spec).unwrap_or(0);
                    self.write_value(module, spec, space, m, addr + off, 1, fv, trap_on_poison, lane)?;
                }
                Ok(())
            }
            SpvType::Array { elem, len_id } => {
                let len = module.resolve_const(*len_id, spec)?.as_u64().unwrap_or(0);
                let stride = module
                    .get_array_stride(ty_id)
                    .or_else(|| module.type_byte_size(*elem, spec))
                    .unwrap_or(4);
                let total_sz = len
                    .checked_mul(stride)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or(InterpError::OutOfBounds {
                        space,
                        addr,
                        size: usize::MAX,
                        limit: self.data.len(),
                    })?;
                let _ = self.checked_slice_range(space, addr, total_sz, align)?;
                let Value::Composite(elems) = val else {
                    return Err(InterpError::TypeMismatch {
                        context: "FlatBuffer::write_value",
                        detail: format!("expected composite for array %{ty_id}"),
                    });
                };
                for (i, ev) in elems.iter().enumerate() {
                    self.write_value(
                        module,
                        spec,
                        space,
                        *elem,
                        addr + i as u64 * stride,
                        1,
                        ev,
                        trap_on_poison,
                        lane,
                    )?;
                }
                Ok(())
            }
            SpvType::Pointer {
                storage_class: spv::sc::PHYSICAL_STORAGE_BUFFER,
                ..
            } => {
                let Value::Pointer(p) = val else {
                    return Err(InterpError::TypeMismatch {
                        context: "FlatBuffer::write_value",
                        detail: "expected PSB pointer value".to_string(),
                    });
                };
                let Addr::ByteOffset(raw) = p.addr else {
                    return Err(InterpError::TypeMismatch {
                        context: "FlatBuffer::write_value",
                        detail: "expected byte-offset PSB pointer".to_string(),
                    });
                };
                self.write_bytes(space, addr, &raw.to_le_bytes(), false, align)
            }
            _ => Err(InterpError::TypeMismatch {
                context: "FlatBuffer::write_value",
                detail: format!("cannot store type %{ty_id} to {space}"),
            }),
        }
    }

    pub fn atomic_rmw_u32(
        &mut self,
        space: &'static str,
        addr: u64,
        op: AtomicOp,
        operand: u32,
        lane: u32,
    ) -> Result<u32, InterpError> {
        let (start, end) = self.checked_slice_range(space, addr, 4, 4)?;
        if self.poison[start..end].iter().any(|&p| p) {
            return Err(InterpError::PoisonTrap { context: space, lane });
        }
        let old = u32::from_le_bytes(bytes_to_array(&self.data[start..end], "atomic_rmw_u32")?);
        let new = apply_atomic_u32(op, old, operand);
        self.data[start..end].copy_from_slice(&new.to_le_bytes());
        Ok(old)
    }

    pub fn atomic_rmw_u64(
        &mut self,
        space: &'static str,
        addr: u64,
        op: AtomicOp,
        operand: u64,
        lane: u32,
    ) -> Result<u64, InterpError> {
        let (start, end) = self.checked_slice_range(space, addr, 8, 8)?;
        if self.poison[start..end].iter().any(|&p| p) {
            return Err(InterpError::PoisonTrap { context: space, lane });
        }
        let old = u64::from_le_bytes(bytes_to_array(&self.data[start..end], "atomic_rmw_u64")?);
        let new = apply_atomic_u64(op, old, operand);
        self.data[start..end].copy_from_slice(&new.to_le_bytes());
        Ok(old)
    }

    pub fn atomic_cmpxchg_u32(
        &mut self,
        space: &'static str,
        addr: u64,
        comparator: u32,
        value: u32,
        lane: u32,
    ) -> Result<u32, InterpError> {
        let (start, end) = self.checked_slice_range(space, addr, 4, 4)?;
        if self.poison[start..end].iter().any(|&p| p) {
            return Err(InterpError::PoisonTrap { context: space, lane });
        }
        let old = u32::from_le_bytes(bytes_to_array(
            &self.data[start..end],
            "atomic_cmpxchg_u32",
        )?);
        if old == comparator {
            self.data[start..end].copy_from_slice(&value.to_le_bytes());
        }
        Ok(old)
    }

    pub fn atomic_cmpxchg_u64(
        &mut self,
        space: &'static str,
        addr: u64,
        comparator: u64,
        value: u64,
        lane: u32,
    ) -> Result<u64, InterpError> {
        let (start, end) = self.checked_slice_range(space, addr, 8, 8)?;
        if self.poison[start..end].iter().any(|&p| p) {
            return Err(InterpError::PoisonTrap { context: space, lane });
        }
        let old = u64::from_le_bytes(bytes_to_array(
            &self.data[start..end],
            "atomic_cmpxchg_u64",
        )?);
        if old == comparator {
            self.data[start..end].copy_from_slice(&value.to_le_bytes());
        }
        Ok(old)
    }
}

/// Bound image/storage/uniform/PSB/push-constant environment for a shader dispatch.
#[derive(Clone, Debug, Default)]
pub struct DispatchEnv {
    pub push_constants: Vec<u8>,
    pub psb_buffers: Vec<FlatBuffer>,
    pub uniform_buffers: FxHashMap<(u32, u32), FlatBuffer>,
    pub storage_buffers: FxHashMap<(u32, u32), FlatBuffer>,
    pub images: FxHashMap<(u32, u32, u32), ImageData>,
    pub spec_overrides: FxHashMap<u32, SpecOverride>,
    /// Per-lane input overrides keyed by `(lane_index, location)`.
    pub location_inputs: FxHashMap<(u32, u32), Value>,
    /// Per-lane `FragCoord` overrides for fragment dispatches.
    pub frag_coords: FxHashMap<u32, [f32; 4]>,
    pub workgroup_id: [u32; 3],
    pub num_workgroups: [u32; 3],
    pub base_vertex: u32,
    pub base_instance: u32,
    pub draw_index: u32,
}

impl DispatchEnv {
    pub fn new() -> Self {
        Self {
            push_constants: vec![0u8; 160],
            num_workgroups: [1, 1, 1],
            ..Self::default()
        }
    }

    pub fn with_push_constants(mut self, bytes: Vec<u8>) -> Self {
        self.push_constants = bytes;
        self
    }

    pub fn with_psb(mut self, base_addr: u64, data: Vec<u8>) -> Self {
        self.psb_buffers.push(FlatBuffer::new(base_addr, data));
        self
    }

    pub fn with_uniform(mut self, set: u32, binding: u32, data: Vec<u8>) -> Self {
        self.uniform_buffers
            .insert((set, binding), FlatBuffer::new(0, data));
        self
    }

    pub fn with_storage_buffer(mut self, set: u32, binding: u32, data: Vec<u8>) -> Self {
        self.storage_buffers
            .insert((set, binding), FlatBuffer::new(0, data));
        self
    }

    pub fn with_image(mut self, set: u32, binding: u32, array_idx: u32, img: ImageData) -> Self {
        self.images.insert((set, binding, array_idx), img);
        self
    }

    pub fn with_spec_override(mut self, spec_id: u32, val: SpecOverride) -> Self {
        self.spec_overrides.insert(spec_id, val);
        self
    }

    pub fn with_location_input(mut self, lane: u32, location: u32, val: Value) -> Self {
        self.location_inputs.insert((lane, location), val);
        self
    }
}

/// Live mutable memory state during and after shader execution.
#[derive(Clone, Debug)]
pub struct MemoryState {
    pub push_constants: FlatBuffer,
    pub psb_buffers: Vec<FlatBuffer>,
    pub uniform_buffers: FxHashMap<(u32, u32), FlatBuffer>,
    pub storage_buffers: FxHashMap<(u32, u32), FlatBuffer>,
    pub workgroup: FxHashMap<u32, WorkgroupVarMem>,
    pub images: FxHashMap<(u32, u32, u32), ImageData>,
    pub mesh_output: MeshOutput,
    pub geometry_output: GeometryOutput,
}

impl MemoryState {
    pub fn from_env(env: &DispatchEnv, module: &ParsedModule) -> Self {
        let mut workgroup = FxHashMap::default();
        for g in module.globals.values() {
            if g.storage_class == spv::sc::WORKGROUP {
                let sz = module
                    .type_byte_size(g.pointee_ty, &env.spec_overrides)
                    .unwrap_or(4) as usize;
                workgroup.insert(g.id, WorkgroupVarMem::new(sz));
            }
        }
        Self {
            push_constants: FlatBuffer::new(0, env.push_constants.clone()),
            psb_buffers: env.psb_buffers.clone(),
            uniform_buffers: env.uniform_buffers.clone(),
            storage_buffers: env.storage_buffers.clone(),
            workgroup,
            images: env.images.clone(),
            mesh_output: MeshOutput::default(),
            geometry_output: GeometryOutput::default(),
        }
    }

    pub fn find_psb(&self, addr: u64, size: usize) -> Result<&FlatBuffer, InterpError> {
        self.psb_buffers
            .iter()
            .find(|b| b.contains_range(addr, size))
            .ok_or(InterpError::OutOfBounds {
                space: "PhysicalStorageBuffer",
                addr,
                size,
                limit: 0,
            })
    }

    pub fn find_psb_mut(&mut self, addr: u64, size: usize) -> Result<&mut FlatBuffer, InterpError> {
        self.psb_buffers
            .iter_mut()
            .find(|b| b.contains_range(addr, size))
            .ok_or(InterpError::OutOfBounds {
                space: "PhysicalStorageBuffer",
                addr,
                size,
                limit: 0,
            })
    }

    pub fn clear_workgroup_barrier_epochs(&mut self) {
        for wg in self.workgroup.values_mut() {
            wg.clear_barrier_epoch();
        }
    }
}

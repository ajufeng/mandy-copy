//! Simulated GPU images (1D/1DArray/2D/2DArray/3D/R64ui), MeshEXT outputs, and Geometry outputs.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_spv_ir::ImageFormat;

use crate::InterpError;
use crate::decode::{ParsedModule, SpvType};
use crate::memory::{AtomicOp, apply_atomic_u32, apply_atomic_u64};
use crate::value::{Scalar, Value, f16_to_f32, f32_to_f16};

/// Normalizes SPIR-V integer texel coordinates to `(x, y, z_or_layer, 0)`.
/// In particular, 1DArray (`dim == 0, arrayed == true`) carries `(x, layer)` in components 0..1.
#[inline]
pub const fn normalize_texel_coord(coord: [i32; 4], dim: u32, arrayed: bool) -> [i32; 4] {
    if dim == 0 && arrayed {
        [coord[0], 0, coord[1], 0]
    } else {
        coord
    }
}

/// Simulated 1D / 1DArray / 2D / 2DArray / 3D / R64ui storage or sampled image with per-texel
/// poison tracking.
#[derive(Clone, Debug)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub mip_levels: u32,
    pub samples: u32,
    pub format: ImageFormat,
    /// Per-texel `[ch0, ch1, ch2, ch3]` raw bit representation (`f32::to_bits() as u64`,
    /// `u32 as u64`, or full `u64` in `ch0` for `R64ui`/`R64i`).
    pub texels: Vec<[u64; 4]>,
    pub poison: Vec<bool>,
}

impl ImageData {
    pub fn new(width: u32, height: u32, depth_or_layers: u32, format: ImageFormat) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let d = depth_or_layers.max(1);
        let count = (w as usize) * (h as usize) * (d as usize);
        Self {
            width: w,
            height: h,
            depth_or_layers: d,
            mip_levels: 1,
            samples: 1,
            format,
            texels: vec![[0u64; 4]; count],
            poison: vec![false; count],
        }
    }

    pub fn new_1d_rgba32f(width: u32) -> Self {
        Self::new(width, 1, 1, ImageFormat::Rgba32f)
    }

    pub fn new_1d_array_rgba32f(width: u32, layers: u32) -> Self {
        Self::new(width, 1, layers, ImageFormat::Rgba32f)
    }

    pub fn new_2d_rgba32f(width: u32, height: u32) -> Self {
        Self::new(width, height, 1, ImageFormat::Rgba32f)
    }

    pub fn new_2d_array_rgba32f(width: u32, height: u32, layers: u32) -> Self {
        Self::new(width, height, layers, ImageFormat::Rgba32f)
    }

    pub fn new_3d_rgba32f(width: u32, height: u32, depth: u32) -> Self {
        Self::new(width, height, depth, ImageFormat::Rgba32f)
    }

    pub fn new_2d_r32ui(width: u32, height: u32) -> Self {
        Self::new(width, height, 1, ImageFormat::R32ui)
    }

    pub fn new_2d_r64ui(width: u32, height: u32) -> Self {
        Self::new(width, height, 1, ImageFormat::R64ui)
    }

    fn texel_index(&self, coord: [i32; 4]) -> Option<usize> {
        let (x, y, z) = (coord[0], coord[1], coord[2]);
        if x < 0
            || y < 0
            || z < 0
            || (x as u32) >= self.width
            || (y as u32) >= self.height
            || (z as u32) >= self.depth_or_layers
        {
            return None;
        }
        Some(
            (z as usize) * (self.width as usize) * (self.height as usize)
                + (y as usize) * (self.width as usize)
                + (x as usize),
        )
    }

    pub fn is_texel_poisoned(&self, x: u32, y: u32, z: u32) -> bool {
        self.texel_index([x as i32, y as i32, z as i32, 0])
            .is_some_and(|idx| self.poison[idx])
    }

    pub fn set_rgba32f(&mut self, x: u32, y: u32, z: u32, rgba: [f32; 4]) {
        if let Some(idx) = self.texel_index([x as i32, y as i32, z as i32, 0]) {
            self.texels[idx] = [
                rgba[0].to_bits() as u64,
                rgba[1].to_bits() as u64,
                rgba[2].to_bits() as u64,
                rgba[3].to_bits() as u64,
            ];
            self.poison[idx] = false;
        }
    }

    pub fn get_rgba32f(&self, x: u32, y: u32, z: u32) -> Option<[f32; 4]> {
        let idx = self.texel_index([x as i32, y as i32, z as i32, 0])?;
        if self.poison[idx] {
            return None;
        }
        let t = self.texels[idx];
        Some([
            f32::from_bits(t[0] as u32),
            f32::from_bits(t[1] as u32),
            f32::from_bits(t[2] as u32),
            f32::from_bits(t[3] as u32),
        ])
    }

    pub fn set_r64ui(&mut self, x: u32, y: u32, val: u64) {
        if let Some(idx) = self.texel_index([x as i32, y as i32, 0, 0]) {
            self.texels[idx] = [val, 0, 0, 0];
            self.poison[idx] = false;
        }
    }

    pub fn get_r64ui(&self, x: u32, y: u32) -> Option<u64> {
        let idx = self.texel_index([x as i32, y as i32, 0, 0])?;
        (!self.poison[idx]).then_some(self.texels[idx][0])
    }

    pub fn get_r32ui(&self, x: u32, y: u32) -> Option<u32> {
        let idx = self.texel_index([x as i32, y as i32, 0, 0])?;
        (!self.poison[idx]).then_some(self.texels[idx][0] as u32)
    }

    pub fn read_texel_typed(
        &self,
        coord: [i32; 4],
        result_ty_id: u32,
        result_ty: &SpvType,
        module: &ParsedModule,
    ) -> Value {
        if let Some(idx) = self.texel_index(coord) {
            if self.poison[idx] {
                return module.poison_for_type(result_ty_id);
            }
            decode_texel_for_type(self.texels[idx], result_ty, module)
        } else {
            decode_texel_for_type([0; 4], result_ty, module)
        }
    }

    pub fn write_texel(&mut self, coord: [i32; 4], val: &Value) {
        let Some(idx) = self.texel_index(coord) else {
            return;
        };
        if val.is_poison() {
            self.texels[idx] = [0; 4];
            self.poison[idx] = true;
            return;
        }
        let mut raw = [0u64; 4];
        if let Some(scalars) = val.to_scalars() {
            for (i, s) in scalars.iter().take(4).enumerate() {
                raw[i] = match *s {
                    Scalar::F32(f) => f.to_bits() as u64,
                    Scalar::F16(h) => f16_to_f32(h).to_bits() as u64,
                    Scalar::F64(f) => f.to_bits(),
                    other => other.as_u64_bits().unwrap_or(0),
                };
            }
        }
        self.texels[idx] = raw;
        self.poison[idx] = false;
    }

    pub fn sample_nearest(
        &self,
        uv: [f32; 4],
        dim: u32,
        arrayed: bool,
        result_ty_id: u32,
        result_ty: &SpvType,
        module: &ParsedModule,
    ) -> Value {
        let clamp_coord = |c: f32, max: u32| -> i32 {
            let scaled = (c * max as f32).floor() as i32;
            scaled.clamp(0, max.saturating_sub(1) as i32)
        };
        let x = clamp_coord(uv[0], self.width);
        let y = if dim >= 1 {
            clamp_coord(uv[1], self.height)
        } else {
            0
        };
        let z = if dim == 2 {
            clamp_coord(uv[2], self.depth_or_layers)
        } else if arrayed {
            let layer_idx = if dim == 0 { uv[1] } else { uv[2] };
            (layer_idx.round() as i32).clamp(0, self.depth_or_layers.saturating_sub(1) as i32)
        } else {
            0
        };
        self.read_texel_typed([x, y, z, 0], result_ty_id, result_ty, module)
    }

    pub fn sample_dref_nearest(
        &self,
        uv: [f32; 4],
        dim: u32,
        arrayed: bool,
        dref: f32,
    ) -> f32 {
        let clamp_coord = |c: f32, max: u32| -> i32 {
            let scaled = (c * max as f32).floor() as i32;
            scaled.clamp(0, max.saturating_sub(1) as i32)
        };
        let x = clamp_coord(uv[0], self.width);
        let y = if dim >= 1 {
            clamp_coord(uv[1], self.height)
        } else {
            0
        };
        let z = if dim == 2 {
            clamp_coord(uv[2], self.depth_or_layers)
        } else if arrayed {
            let layer_idx = if dim == 0 { uv[1] } else { uv[2] };
            (layer_idx.round() as i32).clamp(0, self.depth_or_layers.saturating_sub(1) as i32)
        } else {
            0
        };
        let Some(idx) = self.texel_index([x, y, z, 0]) else {
            return 0.0;
        };
        let depth = f32::from_bits(self.texels[idx][0] as u32);
        if dref <= depth { 1.0 } else { 0.0 }
    }

    pub fn atomic_rmw_u64(
        &mut self,
        coord: [i32; 4],
        op: AtomicOp,
        operand: u64,
        lane: u32,
    ) -> Result<u64, InterpError> {
        let Some(idx) = self.texel_index(coord) else {
            return Ok(0);
        };
        if self.poison[idx] {
            return Err(InterpError::PoisonTrap {
                context: "ImageAtomic",
                lane,
            });
        }
        let old = self.texels[idx][0];
        self.texels[idx][0] = apply_atomic_u64(op, old, operand);
        Ok(old)
    }

    pub fn atomic_cmpxchg_u64(
        &mut self,
        coord: [i32; 4],
        comparator: u64,
        value: u64,
        lane: u32,
    ) -> Result<u64, InterpError> {
        let Some(idx) = self.texel_index(coord) else {
            return Ok(0);
        };
        if self.poison[idx] {
            return Err(InterpError::PoisonTrap {
                context: "ImageAtomic",
                lane,
            });
        }
        let old = self.texels[idx][0];
        if old == comparator {
            self.texels[idx][0] = value;
        }
        Ok(old)
    }

    pub fn atomic_rmw_u32(
        &mut self,
        coord: [i32; 4],
        op: AtomicOp,
        operand: u32,
        lane: u32,
    ) -> Result<u32, InterpError> {
        let Some(idx) = self.texel_index(coord) else {
            return Ok(0);
        };
        if self.poison[idx] {
            return Err(InterpError::PoisonTrap {
                context: "ImageAtomic",
                lane,
            });
        }
        let old = self.texels[idx][0] as u32;
        self.texels[idx][0] = apply_atomic_u32(op, old, operand) as u64;
        Ok(old)
    }

    pub fn atomic_cmpxchg_u32(
        &mut self,
        coord: [i32; 4],
        comparator: u32,
        value: u32,
        lane: u32,
    ) -> Result<u32, InterpError> {
        let Some(idx) = self.texel_index(coord) else {
            return Ok(0);
        };
        if self.poison[idx] {
            return Err(InterpError::PoisonTrap {
                context: "ImageAtomic",
                lane,
            });
        }
        let old = self.texels[idx][0] as u32;
        if old == comparator {
            self.texels[idx][0] = value as u64;
        }
        Ok(old)
    }
}

fn decode_texel_for_type(raw: [u64; 4], result_ty: &SpvType, module: &ParsedModule) -> Value {
    match result_ty {
        SpvType::Int { width, signed } => Scalar::from_int_bits(*width, *signed, raw[0])
            .unwrap_or(Scalar::U32(raw[0] as u32))
            .into_value(),
        SpvType::Float { width: 16 } => Value::F16(f32_to_f16(f32::from_bits(raw[0] as u32))),
        SpvType::Float { width: 32 } => Value::F32(f32::from_bits(raw[0] as u32)),
        SpvType::Float { width: 64 } => Value::F64(f64::from_bits(raw[0])),
        SpvType::Vector { elem, count } => {
            let elem_ty = module.types.get(elem);
            let mut lanes = SmallVec::with_capacity(*count as usize);
            for &val in raw.iter().take((*count as usize).min(4)) {
                let s = match elem_ty {
                    Some(SpvType::Float { width: 32 }) => Scalar::F32(f32::from_bits(val as u32)),
                    Some(SpvType::Float { width: 16 }) => {
                        Scalar::F16(f32_to_f16(f32::from_bits(val as u32)))
                    }
                    Some(SpvType::Int { width, signed }) => {
                        Scalar::from_int_bits(*width, *signed, val).unwrap_or(Scalar::U32(0))
                    }
                    _ => Scalar::U32(val as u32),
                };
                lanes.push(s);
            }
            Value::Vec(lanes)
        }
        _ => Value::uvec4([raw[0] as u32, raw[1] as u32, raw[2] as u32, raw[3] as u32]),
    }
}

/// Captured `MeshEXT` workgroup outputs (`OpSetMeshOutputsEXT`, `CullPrimitiveEXT`, vertices, primitives).
#[derive(Clone, Debug, Default)]
pub struct MeshOutput {
    pub set_mesh_outputs_called: bool,
    pub vertex_count: Option<u32>,
    pub primitive_count: Option<u32>,
    pub vertex_positions: FxHashMap<u32, [f32; 4]>,
    pub vertex_outputs: FxHashMap<(u32, u32), Value>,
    pub primitive_indices: FxHashMap<u32, Vec<u32>>,
    pub cull_primitive: FxHashMap<u32, bool>,
    pub primitive_layers: FxHashMap<u32, i32>,
    pub primitive_viewports: FxHashMap<u32, i32>,
    pub primitive_outputs: FxHashMap<(u32, u32), Value>,
}

/// Captured Geometry shader outputs (`OpEmitVertex` / `OpEndPrimitive`).
#[derive(Clone, Debug, Default)]
pub struct GeometryOutput {
    pub vertices: Vec<FxHashMap<u32, Value>>,
    pub primitive_ends: Vec<usize>,
}

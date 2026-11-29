//! Typed runtime values, IEEE-754 binary16 conversions, and strict Poison propagation.

use smallvec::{SmallVec, smallvec};

/// Logical or physical pointer address inside simulated GPU memory.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Addr {
    /// Byte offset inside a flat buffer (`PhysicalStorageBuffer`, `PushConstant`, `Uniform`,
    /// `StorageBuffer`, or `Workgroup` LDS).
    ByteOffset(u64),
    /// Logical access-chain index path into a structured variable (`Function`, `Private`,
    /// `Input`, `Output`, `UniformConstant`).
    Path(SmallVec<[u32; 4]>),
    /// Texel address produced by `OpImageTexelPointer` (`StorageClass::Image`).
    Texel {
        set: u32,
        binding: u32,
        array_idx: u32,
        coord: [i32; 4],
        sample: u32,
    },
}

/// Pointer value carrying SPIR-V storage class word, pointer type ID, optional base variable ID,
/// pointee type ID, owning call-frame index (for `StorageClass::Function`), and address payload.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PointerVal {
    pub storage_class: u32,
    pub ptr_ty: u32,
    pub base_id: u32,
    pub pointee_ty: u32,
    pub frame_idx: usize,
    pub addr: Addr,
}

/// Handle to a bound image descriptor (`(set, binding, array_idx)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageRef {
    pub set: u32,
    pub binding: u32,
    pub array_idx: u32,
    pub image_ty: u32,
}

/// Handle to a bound sampler descriptor (`(set, binding, array_idx)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerRef {
    pub set: u32,
    pub binding: u32,
    pub array_idx: u32,
}

/// Typed scalar element (used both standalone and as `Value::Vec` lanes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Poison,
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    /// IEEE-754 binary16 stored as raw 16-bit representation.
    F16(u16),
    F32(f32),
    F64(f64),
}

impl Scalar {
    #[inline]
    pub const fn is_poison(self) -> bool {
        matches!(self, Self::Poison)
    }

    #[inline]
    pub const fn bit_width(self) -> Option<u32> {
        match self {
            Self::Poison => None,
            Self::Bool(_) => Some(1),
            Self::I8(_) | Self::U8(_) => Some(8),
            Self::I16(_) | Self::U16(_) | Self::F16(_) => Some(16),
            Self::I32(_) | Self::U32(_) | Self::F32(_) => Some(32),
            Self::I64(_) | Self::U64(_) | Self::F64(_) => Some(64),
        }
    }

    #[inline]
    pub const fn byte_size(self) -> Option<usize> {
        match self {
            Self::Poison => None,
            Self::Bool(_) | Self::I8(_) | Self::U8(_) => Some(1),
            Self::I16(_) | Self::U16(_) | Self::F16(_) => Some(2),
            Self::I32(_) | Self::U32(_) | Self::F32(_) => Some(4),
            Self::I64(_) | Self::U64(_) | Self::F64(_) => Some(8),
        }
    }

    /// Converts scalar into a standalone [`Value`].
    #[inline]
    pub const fn into_value(self) -> Value {
        match self {
            Self::Poison => Value::Poison,
            Self::Bool(v) => Value::Bool(v),
            Self::I8(v) => Value::I8(v),
            Self::U8(v) => Value::U8(v),
            Self::I16(v) => Value::I16(v),
            Self::U16(v) => Value::U16(v),
            Self::I32(v) => Value::I32(v),
            Self::U32(v) => Value::U32(v),
            Self::I64(v) => Value::I64(v),
            Self::U64(v) => Value::U64(v),
            Self::F16(v) => Value::F16(v),
            Self::F32(v) => Value::F32(v),
            Self::F64(v) => Value::F64(v),
        }
    }

    /// Extracts an unsigned integer value up to 64 bits (bit-preserving for signed integers).
    #[inline]
    pub const fn as_u64_bits(self) -> Option<u64> {
        match self {
            Self::I8(v) => Some(v as u8 as u64),
            Self::U8(v) => Some(v as u64),
            Self::I16(v) => Some(v as u16 as u64),
            Self::U16(v) => Some(v as u64),
            Self::I32(v) => Some(v as u32 as u64),
            Self::U32(v) => Some(v as u64),
            Self::I64(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a sign-extended `i64` from any integer scalar.
    #[inline]
    pub const fn as_i64_sext(self) -> Option<i64> {
        match self {
            Self::I8(v) => Some(v as i64),
            Self::U8(v) => Some(v as i8 as i64),
            Self::I16(v) => Some(v as i64),
            Self::U16(v) => Some(v as i16 as i64),
            Self::I32(v) => Some(v as i64),
            Self::U32(v) => Some(v as i32 as i64),
            Self::I64(v) => Some(v),
            Self::U64(v) => Some(v as i64),
            _ => None,
        }
    }

    /// Extracts an `f64` from any floating-point scalar (`f16` promoted via [`f16_to_f32`]).
    #[inline]
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F16(bits) => Some(f16_to_f32(bits) as f64),
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    /// Constructs a typed integer scalar from raw bits (`width` in `{8, 16, 32, 64}`).
    #[inline]
    pub const fn from_int_bits(width: u32, signed: bool, bits: u64) -> Option<Self> {
        match (width, signed) {
            (8, true) => Some(Self::I8(bits as u8 as i8)),
            (8, false) => Some(Self::U8(bits as u8)),
            (16, true) => Some(Self::I16(bits as u16 as i16)),
            (16, false) => Some(Self::U16(bits as u16)),
            (32, true) => Some(Self::I32(bits as u32 as i32)),
            (32, false) => Some(Self::U32(bits as u32)),
            (64, true) => Some(Self::I64(bits as i64)),
            (64, false) => Some(Self::U64(bits)),
            _ => None,
        }
    }

    /// Constructs a typed float scalar from `f64` (`width` in `{16, 32, 64}`).
    #[inline]
    pub fn from_f64(width: u32, v: f64) -> Option<Self> {
        match width {
            16 => Some(Self::F16(f32_to_f16(v as f32))),
            32 => Some(Self::F32(v as f32)),
            64 => Some(Self::F64(v)),
            _ => None,
        }
    }

    /// Encodes a non-poison scalar into little-endian bytes.
    pub fn write_le_bytes(self, out: &mut Vec<u8>) -> bool {
        match self {
            Self::Poison => return false,
            Self::Bool(b) => out.push(u8::from(b)),
            Self::I8(v) => out.push(v as u8),
            Self::U8(v) => out.push(v),
            Self::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
        }
        true
    }

    /// Ordered equality matching SPIR-V `OpIEqual` / `OpLogicalEqual` / `OpFOrdEqual`
    /// (`-0.0 == +0.0`, `NaN != NaN`), used by `OpGroupNonUniformAllEqual`.
    pub fn ord_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::F16(a), Self::F16(b)) => f16_to_f32(a) == f16_to_f32(b),
            (Self::F32(a), Self::F32(b)) => a == b,
            (Self::F64(a), Self::F64(b)) => a == b,
            _ => false,
        }
    }

    /// Bit-exact comparison (distinguishes `-0.0` vs `+0.0`, treats identical NaN bit patterns equal).
    pub fn bit_eq(self, other: Self) -> bool {
        match (self, other) {
            (Self::Poison, Self::Poison) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::F16(a), Self::F16(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => a.to_bits() == b.to_bits(),
            (Self::F64(a), Self::F64(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

/// Typed SSA / memory value in `vk-spv-interp`.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Poison,
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F16(u16),
    F32(f32),
    F64(f64),
    Vec(SmallVec<[Scalar; 4]>),
    Composite(Vec<Value>),
    Pointer(PointerVal),
    Image(ImageRef),
    Sampler(SamplerRef),
    SampledImage(ImageRef, SamplerRef),
}

impl Value {
    /// Returns `true` if this value is `Value::Poison` or recursively contains any `Poison` lane.
    pub fn is_poison(&self) -> bool {
        match self {
            Self::Poison => true,
            Self::Vec(lanes) => lanes.iter().any(|s| s.is_poison()),
            Self::Composite(elems) => elems.iter().any(Self::is_poison),
            _ => false,
        }
    }

    /// Converts a scalar [`Value`] into [`Scalar`], returning `None` for vectors/composites/pointers.
    #[inline]
    pub fn as_scalar(&self) -> Option<Scalar> {
        match *self {
            Self::Poison => Some(Scalar::Poison),
            Self::Bool(v) => Some(Scalar::Bool(v)),
            Self::I8(v) => Some(Scalar::I8(v)),
            Self::U8(v) => Some(Scalar::U8(v)),
            Self::I16(v) => Some(Scalar::I16(v)),
            Self::U16(v) => Some(Scalar::U16(v)),
            Self::I32(v) => Some(Scalar::I32(v)),
            Self::U32(v) => Some(Scalar::U32(v)),
            Self::I64(v) => Some(Scalar::I64(v)),
            Self::U64(v) => Some(Scalar::U64(v)),
            Self::F16(v) => Some(Scalar::F16(v)),
            Self::F32(v) => Some(Scalar::F32(v)),
            Self::F64(v) => Some(Scalar::F64(v)),
            _ => None,
        }
    }

    /// Views a scalar or vector value as a slice-like `SmallVec<[Scalar; 4]>`.
    pub fn to_scalars(&self) -> Option<SmallVec<[Scalar; 4]>> {
        match self {
            Self::Vec(v) => Some(v.clone()),
            other => other.as_scalar().map(|s| smallvec![s]),
        }
    }

    /// Reconstructs a scalar or vector [`Value`] from scalar lanes (`len == 1` -> scalar).
    pub fn from_scalars(lanes: SmallVec<[Scalar; 4]>, is_vector: bool) -> Self {
        if !is_vector && lanes.len() == 1 {
            lanes[0].into_value()
        } else {
            Self::Vec(lanes)
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) => Some(v as u32),
            Self::U16(v) => Some(v as u32),
            Self::U8(v) => Some(v as u32),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        self.as_scalar().and_then(Scalar::as_u64_bits)
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_scalar().and_then(Scalar::as_i64_sext)
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F16(bits) => Some(f16_to_f32(bits)),
            _ => None,
        }
    }

    pub fn as_uvec4(&self) -> Option<[u32; 4]> {
        match self {
            Self::Vec(v) if v.len() == 4 => {
                let mut out = [0u32; 4];
                for (i, s) in v.iter().enumerate() {
                    out[i] = s.as_u64_bits()? as u32;
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn uvec4(words: [u32; 4]) -> Self {
        Self::Vec(smallvec![
            Scalar::U32(words[0]),
            Scalar::U32(words[1]),
            Scalar::U32(words[2]),
            Scalar::U32(words[3]),
        ])
    }

    pub fn uvec3(words: [u32; 3]) -> Self {
        Self::Vec(smallvec![
            Scalar::U32(words[0]),
            Scalar::U32(words[1]),
            Scalar::U32(words[2]),
        ])
    }

    pub fn uvec2(words: [u32; 2]) -> Self {
        Self::Vec(smallvec![Scalar::U32(words[0]), Scalar::U32(words[1])])
    }

    pub fn vec4(vals: [f32; 4]) -> Self {
        Self::Vec(smallvec![
            Scalar::F32(vals[0]),
            Scalar::F32(vals[1]),
            Scalar::F32(vals[2]),
            Scalar::F32(vals[3]),
        ])
    }

    /// Ordered equality matching SPIR-V `OpGroupNonUniformAllEqual` (`-0.0 == +0.0`, `NaN != NaN`).
    pub fn ord_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Vec(a), Self::Vec(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x.ord_eq(y))
            }
            (Self::Composite(a), Self::Composite(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.ord_eq(y))
            }
            (Self::Pointer(a), Self::Pointer(b)) => a == b,
            _ => match (self.as_scalar(), other.as_scalar()) {
                (Some(a), Some(b)) => a.ord_eq(b),
                _ => false,
            },
        }
    }

    /// Bit-exact equality for differential tests.
    pub fn bit_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Vec(a), Self::Vec(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x.bit_eq(y))
            }
            (Self::Composite(a), Self::Composite(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.bit_eq(y))
            }
            (Self::Pointer(a), Self::Pointer(b)) => a == b,
            (Self::Image(a), Self::Image(b)) => a == b,
            (Self::Sampler(a), Self::Sampler(b)) => a == b,
            (Self::SampledImage(a1, a2), Self::SampledImage(b1, b2)) => a1 == b1 && a2 == b2,
            _ => match (self.as_scalar(), other.as_scalar()) {
                (Some(a), Some(b)) => a.bit_eq(b),
                _ => false,
            },
        }
    }

    /// Extracts an element at a logical access-chain path from a composite/vector value.
    pub fn extract_path(&self, indices: &[u32]) -> Option<Value> {
        let mut cur = self;
        for (pos, &idx) in indices.iter().enumerate() {
            match cur {
                Self::Poison => return Some(Self::Poison),
                Self::Vec(lanes) => {
                    let s = *lanes.get(idx as usize)?;
                    return if pos + 1 == indices.len() {
                        Some(s.into_value())
                    } else {
                        None
                    };
                }
                Self::Composite(elems) => {
                    cur = elems.get(idx as usize)?;
                }
                _ => return None,
            }
        }
        Some(cur.clone())
    }

    /// Updates an element at a logical access-chain path inside a composite/vector value.
    pub fn insert_path(&mut self, indices: &[u32], val: Value) -> bool {
        if indices.is_empty() {
            *self = val;
            return true;
        }
        let idx = indices[0] as usize;
        match self {
            Self::Vec(lanes) => {
                if indices.len() != 1 || idx >= lanes.len() {
                    return false;
                }
                if let Some(s) = val.as_scalar() {
                    lanes[idx] = s;
                    true
                } else {
                    false
                }
            }
            Self::Composite(elems) => {
                if idx >= elems.len() {
                    return false;
                }
                elems[idx].insert_path(&indices[1..], val)
            }
            _ => false,
        }
    }
}

/// Bit-exact IEEE-754 binary16 -> binary32 conversion.
///
/// Preserves signed zero, converts subnormals accurately, maps infinities, and preserves
/// NaN sign and payload bits (promoting to quiet NaN if payload is non-zero).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal binary16: normalize by shifting mantissa left until bit 10 is set.
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let exp32 = ((e + 127) as u32) << 23;
            sign | exp32 | (m << 13)
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            // Quiet NaN preserving payload bits in upper mantissa.
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let exp32 = (exp + (127 - 15)) << 23;
        sign | exp32 | (frac << 13)
    };

    f32::from_bits(f32_bits)
}

/// Bit-exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even (RTE).
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00; // +-Inf
        }
        // NaN: preserve top 10 payload bits, guarantee quiet NaN bit is set.
        let payload = ((frac >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow -> +-Inf
    }

    if unbiased < -14 {
        // Subnormal or underflow to signed zero.
        if unbiased < -25 {
            return sign;
        }
        // Full 24-bit significand with implicit leading 1.
        let sig = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13; // in 14..=24
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = sig & rem_mask;
        let mut mant = sig >> shift;
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        return sign | (mant as u16);
    }

    // Normal binary16 range (-14..=15).
    let mut exp16 = (unbiased + 15) as u32;
    let mut mant = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            mant = 0;
            exp16 += 1;
            if exp16 >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((exp16 as u16) << 10) | (mant as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_and_edge_cases() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());

        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f32_to_f16(65536.0), 0x7C00); // overflow -> +Inf
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);

        // Smallest positive subnormal: 2^-24
        let smallest_sub = f16_to_f32(0x0001);
        assert_eq!(smallest_sub, 2.0f32.powi(-24));
        assert_eq!(f32_to_f16(smallest_sub), 0x0001);

        // Largest subnormal: 1023 * 2^-24
        let largest_sub = f16_to_f32(0x03FF);
        assert_eq!(f32_to_f16(largest_sub), 0x03FF);

        // Round-to-nearest-even tie: 1.0 + 0.5 ULP (at 1.0, 1 ULP = 2^-10) -> rounds to even (1.0)
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 1.5 ULP -> rounds to even (0x3C02)
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0f32.powi(-11)), 0x3C02);

        // NaN preservation
        let qnan = f32_to_f16(f32::NAN);
        assert_eq!(qnan & 0x7C00, 0x7C00);
        assert_ne!(qnan & 0x03FF, 0);
        assert!(f16_to_f32(qnan).is_nan());
    }

    #[test]
    fn poison_detection_recursive() {
        assert!(Value::Poison.is_poison());
        assert!(Value::Vec(smallvec![Scalar::U32(1), Scalar::Poison]).is_poison());
        assert!(Value::Composite(vec![Value::U32(0), Value::Poison]).is_poison());
        assert!(!Value::uvec4([1, 2, 3, 4]).is_poison());
    }
}

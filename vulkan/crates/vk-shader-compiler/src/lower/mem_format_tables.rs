//! Complete 77-entry `GFX10_FORMAT` descriptor tables and `Private` constant array helpers
//! for formatted `MUBUF` / `MTBUF` lowering, plus bit-exact f16/ufloat conversion routines.

use vk_spv_ir::{GlslOp, InstFlags, MemoryAccess, Op, StorageClass, ValueId, VarDecorations};

use super::LowerCtx;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmtKind {
    F32,
    U32,
    I32,
    Uint,
    Sint,
    Uscaled,
    Sscaled,
    Unorm,
    Snorm,
    F16,
    Ufloat,
}

#[derive(Clone, Copy, Debug)]
pub struct FormatEntry {
    pub size: u8,
    pub kind: FmtKind,
    pub ncomp: u8,
    pub widths: [u8; 4],
}

impl FormatEntry {
    const fn new(size: u8, kind: FmtKind, ncomp: u8, widths: [u8; 4]) -> Self {
        Self {
            size,
            kind,
            ncomp,
            widths,
        }
    }

    pub const fn is_float_dst1(self) -> bool {
        matches!(
            self.kind,
            FmtKind::F32
                | FmtKind::F16
                | FmtKind::Ufloat
                | FmtKind::Unorm
                | FmtKind::Snorm
                | FmtKind::Uscaled
                | FmtKind::Sscaled
        )
    }

    pub const fn is_signed_int(self) -> bool {
        matches!(self.kind, FmtKind::I32 | FmtKind::Sint)
    }

    pub const fn is_norm(self) -> bool {
        matches!(self.kind, FmtKind::Unorm | FmtKind::Snorm)
    }
}

pub const DEC_RAW: u32 = 0;
pub const DEC_SINT: u32 = 1;
pub const DEC_USCALED: u32 = 2;
pub const DEC_SSCALED: u32 = 3;
pub const DEC_UNORM: u32 = 4;
pub const DEC_SNORM: u32 = 5;
pub const DEC_F16: u32 = 6;
pub const DEC_UFLOAT: u32 = 7;
pub const DEC_NONE: u32 = 8;

pub const ENC_NONE: u32 = 0;
pub const ENC_F32: u32 = 1;
pub const ENC_U32: u32 = 2;
pub const ENC_I32: u32 = 3;
pub const ENC_UINT: u32 = 4;
pub const ENC_SINT: u32 = 5;
pub const ENC_UNORM: u32 = 6;
pub const ENC_SNORM: u32 = 7;
pub const ENC_F16: u32 = 8;
pub const ENC_UFLOAT: u32 = 9;

/// Looks up one of the 77 valid `GFX10_FORMAT` buffer codes (`1..=77`).
pub const fn format_entry(code: u8) -> Option<FormatEntry> {
    use FmtKind::*;
    let e = match code {
        1 => FormatEntry::new(1, Unorm, 1, [8, 0, 0, 0]),
        2 => FormatEntry::new(1, Snorm, 1, [8, 0, 0, 0]),
        3 => FormatEntry::new(1, Uscaled, 1, [8, 0, 0, 0]),
        4 => FormatEntry::new(1, Sscaled, 1, [8, 0, 0, 0]),
        5 => FormatEntry::new(1, Uint, 1, [8, 0, 0, 0]),
        6 => FormatEntry::new(1, Sint, 1, [8, 0, 0, 0]),
        7 => FormatEntry::new(2, Unorm, 1, [16, 0, 0, 0]),
        8 => FormatEntry::new(2, Snorm, 1, [16, 0, 0, 0]),
        9 => FormatEntry::new(2, Uscaled, 1, [16, 0, 0, 0]),
        10 => FormatEntry::new(2, Sscaled, 1, [16, 0, 0, 0]),
        11 => FormatEntry::new(2, Uint, 1, [16, 0, 0, 0]),
        12 => FormatEntry::new(2, Sint, 1, [16, 0, 0, 0]),
        13 => FormatEntry::new(2, F16, 1, [16, 0, 0, 0]),
        14 => FormatEntry::new(2, Unorm, 2, [8, 8, 0, 0]),
        15 => FormatEntry::new(2, Snorm, 2, [8, 8, 0, 0]),
        16 => FormatEntry::new(2, Uscaled, 2, [8, 8, 0, 0]),
        17 => FormatEntry::new(2, Sscaled, 2, [8, 8, 0, 0]),
        18 => FormatEntry::new(2, Uint, 2, [8, 8, 0, 0]),
        19 => FormatEntry::new(2, Sint, 2, [8, 8, 0, 0]),
        20 => FormatEntry::new(4, U32, 1, [32, 0, 0, 0]),
        21 => FormatEntry::new(4, I32, 1, [32, 0, 0, 0]),
        22 => FormatEntry::new(4, F32, 1, [32, 0, 0, 0]),
        23 => FormatEntry::new(4, Unorm, 2, [16, 16, 0, 0]),
        24 => FormatEntry::new(4, Snorm, 2, [16, 16, 0, 0]),
        25 => FormatEntry::new(4, Uscaled, 2, [16, 16, 0, 0]),
        26 => FormatEntry::new(4, Sscaled, 2, [16, 16, 0, 0]),
        27 => FormatEntry::new(4, Uint, 2, [16, 16, 0, 0]),
        28 => FormatEntry::new(4, Sint, 2, [16, 16, 0, 0]),
        29 => FormatEntry::new(4, F16, 2, [16, 16, 0, 0]),
        30 => FormatEntry::new(4, Unorm, 3, [11, 11, 10, 0]),
        31 => FormatEntry::new(4, Snorm, 3, [11, 11, 10, 0]),
        32 => FormatEntry::new(4, Uscaled, 3, [11, 11, 10, 0]),
        33 => FormatEntry::new(4, Sscaled, 3, [11, 11, 10, 0]),
        34 => FormatEntry::new(4, Uint, 3, [11, 11, 10, 0]),
        35 => FormatEntry::new(4, Sint, 3, [11, 11, 10, 0]),
        36 => FormatEntry::new(4, Ufloat, 3, [11, 11, 10, 0]),
        37 => FormatEntry::new(4, Unorm, 3, [10, 11, 11, 0]),
        38 => FormatEntry::new(4, Snorm, 3, [10, 11, 11, 0]),
        39 => FormatEntry::new(4, Uscaled, 3, [10, 11, 11, 0]),
        40 => FormatEntry::new(4, Sscaled, 3, [10, 11, 11, 0]),
        41 => FormatEntry::new(4, Uint, 3, [10, 11, 11, 0]),
        42 => FormatEntry::new(4, Sint, 3, [10, 11, 11, 0]),
        43 => FormatEntry::new(4, Ufloat, 3, [10, 11, 11, 0]),
        44 => FormatEntry::new(4, Unorm, 4, [2, 10, 10, 10]),
        45 => FormatEntry::new(4, Snorm, 4, [2, 10, 10, 10]),
        46 => FormatEntry::new(4, Uscaled, 4, [2, 10, 10, 10]),
        47 => FormatEntry::new(4, Sscaled, 4, [2, 10, 10, 10]),
        48 => FormatEntry::new(4, Uint, 4, [2, 10, 10, 10]),
        49 => FormatEntry::new(4, Sint, 4, [2, 10, 10, 10]),
        50 => FormatEntry::new(4, Unorm, 4, [10, 10, 10, 2]),
        51 => FormatEntry::new(4, Snorm, 4, [10, 10, 10, 2]),
        52 => FormatEntry::new(4, Uscaled, 4, [10, 10, 10, 2]),
        53 => FormatEntry::new(4, Sscaled, 4, [10, 10, 10, 2]),
        54 => FormatEntry::new(4, Uint, 4, [10, 10, 10, 2]),
        55 => FormatEntry::new(4, Sint, 4, [10, 10, 10, 2]),
        56 => FormatEntry::new(4, Unorm, 4, [8, 8, 8, 8]),
        57 => FormatEntry::new(4, Snorm, 4, [8, 8, 8, 8]),
        58 => FormatEntry::new(4, Uscaled, 4, [8, 8, 8, 8]),
        59 => FormatEntry::new(4, Sscaled, 4, [8, 8, 8, 8]),
        60 => FormatEntry::new(4, Uint, 4, [8, 8, 8, 8]),
        61 => FormatEntry::new(4, Sint, 4, [8, 8, 8, 8]),
        62 => FormatEntry::new(8, U32, 2, [32, 32, 0, 0]),
        63 => FormatEntry::new(8, I32, 2, [32, 32, 0, 0]),
        64 => FormatEntry::new(8, F32, 2, [32, 32, 0, 0]),
        65 => FormatEntry::new(8, Unorm, 4, [16, 16, 16, 16]),
        66 => FormatEntry::new(8, Snorm, 4, [16, 16, 16, 16]),
        67 => FormatEntry::new(8, Uscaled, 4, [16, 16, 16, 16]),
        68 => FormatEntry::new(8, Sscaled, 4, [16, 16, 16, 16]),
        69 => FormatEntry::new(8, Uint, 4, [16, 16, 16, 16]),
        70 => FormatEntry::new(8, Sint, 4, [16, 16, 16, 16]),
        71 => FormatEntry::new(8, F16, 4, [16, 16, 16, 16]),
        72 => FormatEntry::new(12, U32, 3, [32, 32, 32, 0]),
        73 => FormatEntry::new(12, I32, 3, [32, 32, 32, 0]),
        74 => FormatEntry::new(12, F32, 3, [32, 32, 32, 0]),
        75 => FormatEntry::new(16, U32, 4, [32, 32, 32, 32]),
        76 => FormatEntry::new(16, I32, 4, [32, 32, 32, 32]),
        77 => FormatEntry::new(16, F32, 4, [32, 32, 32, 32]),
        _ => return std::option::Option::None,
    };
    Some(e)
}

pub const fn float_fmt_masks() -> [u32; 4] {
    let mut masks = [0u32; 4];
    let mut code = 0u8;
    while code < 128 {
        if let Some(e) = format_entry(code)
            && e.is_float_dst1()
        {
            masks[(code >> 5) as usize] |= 1u32 << (code & 31);
        }
        code += 1;
    }
    masks
}

pub const fn signed_int_fmt_masks() -> [u32; 4] {
    let mut masks = [0u32; 4];
    let mut code = 0u8;
    while code < 128 {
        if let Some(e) = format_entry(code)
            && e.is_signed_int()
        {
            masks[(code >> 5) as usize] |= 1u32 << (code & 31);
        }
        code += 1;
    }
    masks
}

pub const fn norm_fmt_masks() -> [u32; 4] {
    let mut masks = [0u32; 4];
    let mut code = 0u8;
    while code < 128 {
        if let Some(e) = format_entry(code)
            && e.is_norm()
        {
            masks[(code >> 5) as usize] |= 1u32 << (code & 31);
        }
        code += 1;
    }
    masks
}

pub const fn f32_fmt_masks() -> [u32; 4] {
    let mut masks = [0u32; 4];
    let mut code = 0u8;
    while code < 128 {
        if let Some(e) = format_entry(code)
            && matches!(e.kind, FmtKind::F32)
        {
            masks[(code >> 5) as usize] |= 1u32 << (code & 31);
        }
        code += 1;
    }
    masks
}

pub fn test_fmt_bitmask(ctx: &mut LowerCtx<'_>, fmt: ValueId, masks: [u32; 4]) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c5 = ctx.b.const_u32(5);
    let c31 = ctx.b.const_u32(31);
    let grp = ctx.b.shift_right_logical(fmt, c5);
    let bit = ctx.b.bitwise_and(fmt, c31);
    let mut w = ctx.b.const_u32(masks[0]);
    for (g, &m) in masks.iter().enumerate().skip(1) {
        if m != 0 {
            let cg = ctx.b.const_u32(g as u32);
            let eq = ctx.b.iequal(grp, cg);
            let cm = ctx.b.const_u32(m);
            w = ctx.b.select(eq, cm, w);
        }
    }
    let sh = ctx.b.shift_right_logical(w, bit);
    let b = ctx.b.bitwise_and(sh, c1);
    ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(b, c0))
}

fn add_priv_u32_table(ctx: &mut LowerCtx<'_>, name: &str, data: &[u32]) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let len = ctx.b.const_u32(data.len() as u32);
    let arr_ty = ctx.b.ty_array(u32_ty, len, None);
    let elems: Vec<ValueId> = data.iter().map(|&v| ctx.b.const_u32(v)).collect();
    let init = ctx.b.const_composite(arr_ty, &elems);
    ctx.b
        .module_mut()
        .add_global(
            StorageClass::Private,
            arr_ty,
            VarDecorations::default(),
            Some(name.to_string()),
            Some(init),
        )
        .1
}

pub fn load_priv_u32_table(ctx: &mut LowerCtx<'_>, table: ValueId, idx: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let ptr_ty = ctx.b.ty_ptr(StorageClass::Private, u32_ty);
    let p = ctx.b.access_chain(ptr_ty, table, &[idx], InstFlags::NONE);
    ctx.b.load(u32_ty, p, MemoryAccess::NONE, InstFlags::NONE)
}

pub fn ensure_fmt_size_tab(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.abi.fmt_size_tab_var {
        return v;
    }
    let mut data = [0u32; 128];
    for (code, slot) in data.iter_mut().enumerate() {
        if let Some(e) = format_entry(code as u8) {
            *slot = u32::from(e.size);
        }
    }
    let v = add_priv_u32_table(ctx, "fmt_size_tab", &data);
    ctx.abi.fmt_size_tab_var = Some(v);
    v
}

pub fn ensure_fmt_desc_tab(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.abi.fmt_desc_tab_var {
        return v;
    }
    let mut data = [0u32; 128];
    for (code, slot) in data.iter_mut().enumerate() {
        let word = if let Some(e) = format_entry(code as u8) {
            let kind = match e.kind {
                FmtKind::F32 | FmtKind::U32 | FmtKind::I32 | FmtKind::Uint => DEC_RAW,
                FmtKind::Sint => DEC_SINT,
                FmtKind::Uscaled => DEC_USCALED,
                FmtKind::Sscaled => DEC_SSCALED,
                FmtKind::Unorm => DEC_UNORM,
                FmtKind::Snorm => DEC_SNORM,
                FmtKind::F16 => DEC_F16,
                FmtKind::Ufloat => DEC_UFLOAT,
            };
            let mut w = kind | (u32::from(e.ncomp) << 4);
            for (i, &cw) in e.widths.iter().enumerate() {
                w |= u32::from(cw) << (7 + 6 * i);
            }
            w
        } else {
            DEC_NONE
        };
        *slot = word;
    }
    let v = add_priv_u32_table(ctx, "fmt_desc_tab", &data);
    ctx.abi.fmt_desc_tab_var = Some(v);
    v
}

pub fn ensure_fmt_enc_tab(ctx: &mut LowerCtx<'_>) -> ValueId {
    if let Some(v) = ctx.abi.fmt_enc_tab_var {
        return v;
    }
    let mut data = [0u32; 128];
    for (code, slot) in data.iter_mut().enumerate() {
        let word = if let Some(e) = format_entry(code as u8) {
            let kind = match e.kind {
                FmtKind::F32 => ENC_F32,
                FmtKind::U32 => ENC_U32,
                FmtKind::I32 => ENC_I32,
                FmtKind::Uint => ENC_UINT,
                FmtKind::Sint => ENC_SINT,
                FmtKind::Unorm | FmtKind::Uscaled => ENC_UNORM,
                FmtKind::Snorm | FmtKind::Sscaled => ENC_SNORM,
                FmtKind::F16 => ENC_F16,
                FmtKind::Ufloat => ENC_UFLOAT,
            };
            let mut w = kind | (u32::from(e.ncomp) << 4);
            for (i, &cw) in e.widths.iter().enumerate() {
                w |= u32::from(cw) << (7 + 6 * i);
            }
            if code == 50 || code == 56 {
                w |= 1u32 << 31;
            }
            w
        } else {
            ENC_NONE
        };
        *slot = word;
    }
    let v = add_priv_u32_table(ctx, "fmt_enc_tab", &data);
    ctx.abi.fmt_enc_tab_var = Some(v);
    v
}

pub fn ensure_fmt_norm_rep_tabs(ctx: &mut LowerCtx<'_>) -> (ValueId, ValueId) {
    if let (Some(lo), Some(hi)) = (ctx.abi.fmt_norm_rep_lo_var, ctx.abi.fmt_norm_rep_hi_var) {
        return (lo, hi);
    }
    let mut lo_arr = [0u32; 17];
    let mut hi_arr = [0u32; 17];
    for n in 1..=16usize {
        let mut rep = 0u64;
        for k in 0..(64 / n) {
            rep |= 1u64 << (64 - n * (k + 1));
        }
        lo_arr[n] = rep as u32;
        hi_arr[n] = (rep >> 32) as u32;
    }
    let lo_v = add_priv_u32_table(ctx, "fmt_norm_rep_lo", &lo_arr);
    let hi_v = add_priv_u32_table(ctx, "fmt_norm_rep_hi", &hi_arr);
    ctx.abi.fmt_norm_rep_lo_var = Some(lo_v);
    ctx.abi.fmt_norm_rep_hi_var = Some(hi_v);
    (lo_v, hi_v)
}

/// Widens a 16-bit IEEE half in low 16 bits of `f` to f32 bits, preserving NaN payload unquieted.
pub fn f16_widen_bits(ctx: &mut LowerCtx<'_>, f: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let v2 = ctx
        .b
        .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[f], InstFlags::NONE);
    let x = ctx.b.composite_extract(f32_ty, v2, &[0]);
    let xb = ctx.b.bitcast(u32_ty, x);
    let c_7fff = ctx.b.const_u32(0x7FFF);
    let c_7c00 = ctx.b.const_u32(0x7C00);
    let c_8000 = ctx.b.const_u32(0x8000);
    let c_3ff = ctx.b.const_u32(0x03FF);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let c13 = ctx.b.const_u32(13);
    let c16 = ctx.b.const_u32(16);
    let mag = ctx.b.bitwise_and(f, c_7fff);
    let is_nan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(mag, c_7c00));
    let sg = ctx.b.bitwise_and(f, c_8000);
    let sgsh = ctx.b.shift_left(sg, c16);
    let fr = ctx.b.bitwise_and(f, c_3ff);
    let mant = ctx.b.shift_left(fr, c13);
    let n0 = ctx.b.bitwise_or(sgsh, c_inf);
    let nan_bits = ctx.b.bitwise_or(n0, mant);
    ctx.b.select(is_nan, nan_bits, xb)
}

/// Exact integer-only f32 -> f16 bits (`rtz = true`: round toward zero + finite overflow -> ±65504;
/// `rtz = false`: round-to-nearest-even).
pub fn f16_bits(ctx: &mut LowerCtx<'_>, f: ValueId, rtz: bool) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    if !rtz {
        let f0 = ctx.b.const_f32(0.0);
        let pair = ctx.b.composite_construct(v2f32_ty, &[f, f0]);
        let pk = ctx
            .b
            .glsl(u32_ty, GlslOp::PackHalf2x16, &[pair], InstFlags::NONE);
        let c_ffff = ctx.b.const_u32(0xFFFF);
        return ctx.b.bitwise_and(pk, c_ffff);
    }
    let x = ctx.b.bitcast(u32_ty, f);
    let c_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let c_8000 = ctx.b.const_u32(0x8000);
    let c_7bff = ctx.b.const_u32(0x7BFF);
    let c_7c00 = ctx.b.const_u32(0x7C00);
    let c_7e00 = ctx.b.const_u32(0x7E00);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let c_max_f16 = ctx.b.const_u32(0x4780_0000);
    let c_min_norm = ctx.b.const_u32(0x3880_0000);
    let c_min_sub = ctx.b.const_u32(0x3380_0000);
    let c_bias = ctx.b.const_u32(112 << 23);
    let c_mant = ctx.b.const_u32(0x007F_FFFF);
    let c_hid = ctx.b.const_u32(0x0080_0000);
    let c13 = ctx.b.const_u32(13);
    let c16 = ctx.b.const_u32(16);
    let c23 = ctx.b.const_u32(23);
    let c31 = ctx.b.const_u32(31);
    let c126 = ctx.b.const_u32(126);
    let c0 = ctx.b.const_u32(0);

    let mag = ctx.b.bitwise_and(x, c_abs);
    let sg_raw = ctx.b.shift_right_logical(x, c16);
    let sg = ctx.b.bitwise_and(sg_raw, c_8000);

    let n0 = ctx.b.isub(mag, c_bias);
    let norm_h = ctx.b.shift_right_logical(n0, c13);

    let exp = ctx.b.shift_right_logical(mag, c23);
    let sh0 = ctx.b.isub(c126, exp);
    let shc = ctx.b.glsl(u32_ty, GlslOp::UMin, &[sh0, c31], InstFlags::NONE);
    let mant = ctx.b.bitwise_and(mag, c_mant);
    let sig = ctx.b.bitwise_or(mant, c_hid);
    let sub_h = ctx.b.shift_right_logical(sig, shc);

    let is_sub = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(mag, c_min_sub));
    let is_norm = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::UGreaterThanEqual(mag, c_min_norm),
    );
    let is_ovf = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::UGreaterThanEqual(mag, c_max_f16),
    );
    let is_inf = ctx.b.iequal(mag, c_inf);
    let is_nan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(mag, c_inf));

    let r0 = ctx.b.select(is_sub, sub_h, c0);
    let r1 = ctx.b.select(is_norm, norm_h, r0);
    let r2 = ctx.b.select(is_ovf, c_7bff, r1);
    let r3 = ctx.b.select(is_inf, c_7c00, r2);
    let r4 = ctx.b.select(is_nan, c_7e00, r3);
    ctx.b.bitwise_or(sg, r4)
}

/// RDNA2 buffer-unit f32 -> f16 narrowing: RTZ, finite overflow -> ±65504, NaN preserves top 10 payload bits.
pub fn mem_f16(ctx: &mut LowerCtx<'_>, f: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let h = f16_bits(ctx, f, true);
    let x = ctx.b.bitcast(u32_ty, f);
    let c_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let c_8000 = ctx.b.const_u32(0x8000);
    let c_7c00 = ctx.b.const_u32(0x7C00);
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c10 = ctx.b.const_u32(10);
    let c13 = ctx.b.const_u32(13);
    let c16 = ctx.b.const_u32(16);

    let mag = ctx.b.bitwise_and(x, c_abs);
    let is_nan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(mag, c_inf));
    let top = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: x,
            offset: c13,
            count: c10,
        },
    );
    let is_zero_top = ctx.b.iequal(top, c0);
    let keep = ctx.b.select(is_zero_top, c1, top);
    let sg_raw = ctx.b.shift_right_logical(x, c16);
    let sgm = ctx.b.bitwise_and(sg_raw, c_8000);
    let kn = ctx.b.bitwise_or(keep, c_7c00);
    let nb = ctx.b.bitwise_or(sgm, kn);
    ctx.b.select(is_nan, nb, h)
}

/// Decodes a runtime `w`-bit unsigned float (`w` in `{10, 11}`) in low bits of `f` to f32 bits.
pub fn ufloat_decode_bits(ctx: &mut LowerCtx<'_>, f: ValueId, w: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c5 = ctx.b.const_u32(5);
    let c23 = ctx.b.const_u32(23);
    let c31 = ctx.b.const_u32(31);
    let c112 = ctx.b.const_u32(112);
    let c113 = ctx.b.const_u32(113);
    let c_mant = ctx.b.const_u32(0x007F_FFFF);
    let c_inf = ctx.b.const_u32(0x7F80_0000);

    let mb0 = ctx.b.isub(w, c5);
    let hi = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(mb0, c23));
    let mb = ctx.b.select(hi, c23, mb0);

    let e_sh = ctx.b.shift_right_logical(f, mb);
    let e = ctx.b.bitwise_and(e_sh, c31);
    let mb_mask_one = ctx.b.shift_left(c1, mb);
    let mb_mask = ctx.b.isub(mb_mask_one, c1);
    let m = ctx.b.bitwise_and(f, mb_mask);

    let eb = ctx.b.iadd(e, c112);
    let es = ctx.b.shift_left(eb, c23);
    let sh = ctx.b.isub(c23, mb);
    let ms = ctx.b.shift_left(m, sh);
    let nrm = ctx.b.bitwise_or(es, ms);

    let pi = ctx.b.glsl(i32_ty, GlslOp::FindUMsb, &[m], InstFlags::NONE);
    let p = ctx.b.bitcast(u32_ty, pi);
    let pb2 = ctx.b.isub(c113, mb);
    let pb = ctx.b.iadd(p, pb2);
    let db = ctx.b.shift_left(pb, c23);
    let dsh = ctx.b.isub(c23, p);
    let dm = ctx.b.shift_left(m, dsh);
    let dmk = ctx.b.bitwise_and(dm, c_mant);
    let dn = ctx.b.bitwise_or(db, dmk);
    let mz = ctx.b.iequal(m, c0);
    let dres = ctx.b.select(mz, c0, dn);
    let isz = ctx.b.iequal(e, c0);
    let r0 = ctx.b.select(isz, dres, nrm);
    let inf = ctx.b.iequal(e, c31);
    let r1 = ctx.b.bitwise_or(ms, c_inf);
    ctx.b.select(inf, r1, r0)
}

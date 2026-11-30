//! Shared overflow-proof buffer bounds checking and natural atomic alignment guards.

use vk_rdna_decode::{Opcode, Operand};
use vk_spv_ir::{InstFlags, Op, Scope, ShaderClockMode, ValueId};

use super::LowerCtx;
use super::mem::combine_addr_guard;

/// Overflow-proof buffer range check: `total_bytes64 >= byte_width && off64 <= total_bytes64 - byte_width`.
///
/// Guarantees `[off64, off64 + byte_width)` lies strictly inside `[0, total_bytes64)` without
/// `u64` addition wrap-around.
pub(crate) fn check_buf_bounds(
    ctx: &mut LowerCtx<'_>,
    off64: ValueId,
    total_bytes64: ValueId,
    byte_width: u64,
) -> ValueId {
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let width = ctx.b.const_u64(byte_width);
    let ge_w = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::UGreaterThanEqual(total_bytes64, width),
    );
    let max_off = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(total_bytes64, width));
    let le_max = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::ULessThanEqual(off64, max_off),
    );
    ctx.b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(ge_w, le_max))
}

/// Overflow-proof dynamic element-width bounds check: `elem_size <= total_bytes64 && off64 <= total_bytes64 - elem_size`.
pub(crate) fn check_buf_bounds_dyn(
    ctx: &mut LowerCtx<'_>,
    off64: ValueId,
    total_bytes64: ValueId,
    elem_size_u32: ValueId,
) -> ValueId {
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let sz64 = ctx.zext_u32_to_u64(elem_size_u32);
    let fits = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::ULessThanEqual(sz64, total_bytes64),
    );
    let lim = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(total_bytes64, sz64));
    let in_lim = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::ULessThanEqual(off64, lim));
    ctx.b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(fits, in_lim))
}

/// Overflow-proof 1-byte and 2-byte sub-dword buffer bounds check, returning `(ok0, ok1)` where
/// `ok0 = act_buf && off64 < total_bytes64` and `ok1 = ok0 && (off64 + 1) < total_bytes64`.
/// Gating `ok1` on `ok0` ensures `off64 < total_bytes64 <= u64::MAX`, preventing `off64 + 1` wrap.
pub(crate) fn check_subdword_buf_bounds(
    ctx: &mut LowerCtx<'_>,
    off64: ValueId,
    total_bytes64: ValueId,
    act_buf: ValueId,
) -> (ValueId, ValueId) {
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let in0 = ctx.b.uless_than(off64, total_bytes64);
    let ok0 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in0));
    let c1 = ctx.b.const_u64(1);
    let off1 = ctx.b.emit_val(u64_ty, InstFlags::NONE, Op::IAdd(off64, c1));
    let in1_raw = ctx.b.uless_than(off1, total_bytes64);
    let ok1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(ok0, in1_raw));
    (ok0, ok1)
}

/// Enforces RDNA2/GFX10.3 natural alignment on `PhysicalStorageBuffer` atomics (`align_mask = 3`
/// for 32-bit atomics, `7` for 64-bit `_x2` atomics) combined with `guard` and null-pointer safety.
pub(crate) fn atomic_aligned_guard(
    ctx: &mut LowerCtx<'_>,
    addr: ValueId,
    guard: ValueId,
    align_mask: u64,
) -> ValueId {
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let mask = ctx.b.const_u64(align_mask);
    let c0_64 = ctx.b.const_u64(0);
    let low_bits = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::BitwiseAnd(addr, mask));
    let aligned = ctx.b.iequal(low_bits, c0_64);
    let g_al = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(guard, aligned));
    combine_addr_guard(ctx, addr, Some(g_al)).unwrap_or(g_al)
}

/// Lowers `s_memtime` / `s_memrealtime` to `OpReadClockKHR(Subgroup)` when `ShaderClockMode::Khr`
/// is enabled, or writes an explicit `(0, 0)` pair so destination SGPRs are never left stale.
pub(crate) fn emit_read_clock(ctx: &mut LowerCtx<'_>, dst: Operand) {
    let u32_ty = ctx.b.ty_u32();
    let (lo, hi) = if ctx.key.shader_clock == ShaderClockMode::Khr {
        let v2u32_ty = ctx.b.ty_vec(u32_ty, 2);
        let clk = ctx.b.emit_val(
            v2u32_ty,
            InstFlags::NONE,
            Op::ReadClockKHR {
                scope: Scope::Subgroup,
            },
        );
        (
            ctx.b.composite_extract(u32_ty, clk, &[0]),
            ctx.b.composite_extract(u32_ty, clk, &[1]),
        )
    } else {
        let c0 = ctx.b.const_u32(0);
        (c0, c0)
    };
    ctx.write_op_u32_offset(dst, 0, lo);
    ctx.write_op_u32_offset(dst, 1, hi);
}

pub(crate) fn smem_dword_count(op: Opcode) -> u8 {
    match op {
        Opcode::SLoadDword | Opcode::SBufferLoadDword => 1,
        Opcode::SLoadDwordx2 | Opcode::SBufferLoadDwordx2 => 2,
        Opcode::SLoadDwordx4 | Opcode::SBufferLoadDwordx4 => 4,
        Opcode::SLoadDwordx8 | Opcode::SBufferLoadDwordx8 => 8,
        Opcode::SLoadDwordx16 | Opcode::SBufferLoadDwordx16 => 16,
        _ => 1,
    }
}

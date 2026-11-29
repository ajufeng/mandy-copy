//! Geometry Shader (`ShaderStage::Geometry`) native lowering:
//! - ES/GS input vertex ring offsets (`v0 = (64 << 16) | 0`, `v1 = 128`)
//! - Input vertex arrays (`gl_Position[3]` + `gs_in{reg}[3]`) read via `ds_read*`
//! - Per-invocation Function-scoped `%gs_stage: [vec4<f32>; maxv * nreg]` written via `ds_write*`
//! - `s_sendmsg(MSG_GS / MSG_GS_DONE)` flushing staged outputs -> `OpEmitVertex` / `OpEndPrimitive`.

use rustc_hash::FxHashMap;
use vk_rdna_decode::{ExtMod, MachineInst, Opcode, SendMsg};
use vk_spv_ir::{
    BuiltIn, InstFlags, MemoryAccess, Op, SelectionControl, StorageClass, ValueId, VarDecorations,
};

use super::LowerCtx;
use crate::error::CompileError;

/// Hardware dword stride per input vertex in the ES/GS LDS ring (`64` dwords = `256` bytes).
const GS_VTX_DW: u32 = 64;

/// Per-module Geometry Shader lowering state.
#[derive(Default)]
pub struct GsRuntimeState {
    pub nreg: u32,
    pub maxv: u32,
    pub stage_var: Option<ValueId>,
    pub emitted_var: Option<ValueId>,
    pub in_pos_var: Option<ValueId>,
    pub in_attr_vars: FxHashMap<u8, ValueId>,
    pub out_pos_var: Option<ValueId>,
    pub out_attr_vars: FxHashMap<u8, ValueId>,
    /// Output signature list `(reg_idx, system_value)` (`sv == 1` => `SV_Position`).
    pub out_regs: Vec<(u8, u32)>,
    /// Input signature map `reg_idx -> system_value` (`sv == 1` => `SV_Position`).
    pub in_regs: FxHashMap<u8, u32>,
}

/// Initializes GS input ring VGPRs (`v0`, `v1`), `%gs_stage` array, `%gs_emitted` counter,
/// and input/output register tables.
pub fn emit_gs_prologue(ctx: &mut LowerCtx<'_>) {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    let maxv = ctx.abi.meta.max_vertices.max(3);
    let mut in_regs = FxHashMap::default();
    for &(reg, sv) in &ctx.abi.meta.gs_inputs {
        in_regs.insert(reg, sv);
    }
    if in_regs.is_empty() {
        // Default minimal GS input layout: reg 0 = SV_Position, reg 1 = attr 0.
        in_regs.insert(0, 1);
        in_regs.insert(1, 0);
    }

    let mut out_regs = ctx.abi.meta.gs_outputs.clone();
    if out_regs.is_empty() {
        // Default minimal GS output layout: reg 0 = SV_Position, reg 1 = attr 0.
        out_regs.push((0, 1));
        out_regs.push((1, 0));
    }
    out_regs.sort_by_key(|&(r, _)| r);
    let nreg = out_regs
        .iter()
        .map(|&(r, _)| u32::from(r) + 1)
        .max()
        .unwrap_or(1)
        .max(1);

    let total_slots = maxv.saturating_mul(nreg).max(1);
    let len_c = ctx.b.const_u32(total_slots);
    let stage_arr_ty = ctx.b.ty_array(v4f32_ty, len_c, None);
    let (_, stage_var) = ctx.b.add_local_var(stage_arr_ty, Some("gs_stage"));
    let (_, emitted_var) = ctx.b.add_local_var(u32_ty, Some("gs_emitted"));
    let c0 = ctx.b.const_u32(0);
    ctx.b.store(emitted_var, c0, MemoryAccess::NONE);

    // Hardware ES/GS ring vertex offsets: v0 = (64*1 << 16) | (64*0), v1 = 64*2.
    let v0_val = ctx.b.const_u32(GS_VTX_DW << 16);
    let v1_val = ctx.b.const_u32(GS_VTX_DW * 2);
    ctx.write_vgpr_raw(0, v0_val);
    if ctx.cfg.max_vgpr > 1 {
        ctx.write_vgpr_raw(1, v1_val);
    }

    ctx.gs_state.nreg = nreg;
    ctx.gs_state.maxv = maxv;
    ctx.gs_state.stage_var = Some(stage_var);
    ctx.gs_state.emitted_var = Some(emitted_var);
    ctx.gs_state.in_regs = in_regs;
    ctx.gs_state.out_regs = out_regs;
}

fn ensure_gs_input_var(ctx: &mut LowerCtx<'_>, reg: u8, sv: u32) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    let c3 = ctx.b.const_u32(3);
    let arr_ty = ctx.b.ty_array(v4f32_ty, c3, None);
    if sv == 1 {
        if let Some(v) = ctx.gs_state.in_pos_var {
            return v;
        }
        let (_, v) = ctx.b.add_global(
            StorageClass::Input,
            arr_ty,
            VarDecorations {
                builtin: Some(BuiltIn::Position),
                ..Default::default()
            },
            Some("gs_in_pos"),
        );
        ctx.gs_state.in_pos_var = Some(v);
        v
    } else {
        if let Some(&v) = ctx.gs_state.in_attr_vars.get(&reg) {
            return v;
        }
        let loc = u32::from(reg.saturating_sub(1));
        let name = format!("gs_in{reg}");
        let (_, v) = ctx.b.add_global(
            StorageClass::Input,
            arr_ty,
            VarDecorations {
                location: Some(loc),
                ..Default::default()
            },
            Some(&name),
        );
        ctx.gs_state.in_attr_vars.insert(reg, v);
        v
    }
}

fn ensure_gs_output_var(ctx: &mut LowerCtx<'_>, reg: u8, sv: u32) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    if sv == 1 {
        if let Some(v) = ctx.gs_state.out_pos_var {
            return v;
        }
        let (_, v) = ctx.b.add_global(
            StorageClass::Output,
            v4f32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::Position),
                ..Default::default()
            },
            Some("gs_out_pos"),
        );
        ctx.gs_state.out_pos_var = Some(v);
        v
    } else {
        if let Some(&v) = ctx.gs_state.out_attr_vars.get(&reg) {
            return v;
        }
        let param = reg.saturating_sub(1);
        let loc = ctx
            .abi
            .meta
            .stage_link
            .as_ref()
            .map_or(u32::from(param), |l| l.producer_location(param));
        let name = format!("gs_out{reg}");
        let (_, v) = ctx.b.add_global(
            StorageClass::Output,
            v4f32_ty,
            VarDecorations {
                location: Some(loc),
                ..Default::default()
            },
            Some(&name),
        );
        ctx.gs_state.out_attr_vars.insert(reg, v);
        v
    }
}

/// Lowers `ds_read*` / `ds_write*` inside a Geometry Shader against input vertex arrays and `%gs_stage`.
pub fn lower_gs_ds(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let off16 = inst.src[3].imm_i32().unwrap_or(0) as u16;
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);

    match inst.opcode {
        Opcode::DsReadB32
        | Opcode::DsReadB64
        | Opcode::DsReadB96
        | Opcode::DsReadB128
        | Opcode::DsRead2B32
        | Opcode::DsRead2st64B32 => {
            let dws: Vec<u32> = match inst.opcode {
                Opcode::DsRead2B32 | Opcode::DsRead2st64B32 => {
                    let stride = if inst.opcode == Opcode::DsRead2st64B32 {
                        64u32
                    } else {
                        1u32
                    };
                    let (o0, o1) = match ctx.program.ext_mod(inst).copied() {
                        Some(ExtMod::DsOffsets { offset0, offset1 }) => {
                            (u32::from(offset0) * stride, u32::from(offset1) * stride)
                        }
                        _ => (
                            u32::from(off16 & 0xFF) * stride,
                            u32::from(off16 >> 8) * stride,
                        ),
                    };
                    vec![o0, o1]
                }
                _ => {
                    let count = match inst.opcode {
                        Opcode::DsReadB32 => 1u32,
                        Opcode::DsReadB64 => 2,
                        Opcode::DsReadB96 => 3,
                        _ => 4,
                    };
                    let base = u32::from(off16) / 4;
                    (0..count).map(|k| base + k).collect()
                }
            };

            let addr = ctx.read_op_u32(inst.src[0]);
            let c0 = ctx.b.const_u32(0);
            let c2 = ctx.b.const_u32(2);
            let c3 = ctx.b.const_u32(3);
            let c8 = ctx.b.const_u32(8);
            let c_ff = ctx.b.const_u32(0xFF);
            let c_vtx_dw = ctx.b.const_u32(GS_VTX_DW);
            let vtx_base = ctx.b.shift_right_logical(addr, c8);
            let lo_byte = ctx.b.bitwise_and(addr, c_ff);
            let dyn_dw = ctx.b.shift_right_logical(lo_byte, c2);
            let in_v4_ptr = ctx.b.ty_ptr(StorageClass::Input, v4f32_ty);
            let in_regs: Vec<_> = ctx
                .gs_state
                .in_regs
                .iter()
                .map(|(&r, &sv)| (r, sv))
                .collect();

            for (k, raw_dw) in dws.into_iter().enumerate() {
                let c_raw = ctx.b.const_u32(raw_dw);
                let total_dw = ctx.b.iadd(dyn_dw, c_raw);
                let vtx_delta = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::UDiv(total_dw, c_vtx_dw));
                let dw_in_vtx = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::UMod(total_dw, c_vtx_dw));
                let vertex = ctx.b.iadd(vtx_base, vtx_delta);
                let dyn_reg = ctx.b.shift_right_logical(dw_in_vtx, c2);
                let dyn_comp = ctx.b.bitwise_and(dw_in_vtx, c3);
                let mut val = c0;
                for &(reg, sv) in &in_regs {
                    let var = ensure_gs_input_var(ctx, reg, sv);
                    let p = ctx
                        .b
                        .access_chain(in_v4_ptr, var, &[vertex], InstFlags::NONE);
                    let v4 = ctx.b.load(v4f32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
                    let c = ctx.b.emit_val(
                        f32_ty,
                        InstFlags::NONE,
                        Op::VectorExtractDynamic {
                            vec: v4,
                            idx: dyn_comp,
                        },
                    );
                    let bits = ctx.b.bitcast(u32_ty, c);
                    let c_reg = ctx.b.const_u32(u32::from(reg));
                    let is_r = ctx.b.iequal(dyn_reg, c_reg);
                    val = ctx.b.select(is_r, bits, val);
                }
                ctx.write_op_u32_offset(inst.dst, k as u8, val);
            }
            Ok(())
        }

        Opcode::DsWriteB32
        | Opcode::DsWriteB64
        | Opcode::DsWriteB96
        | Opcode::DsWriteB128
        | Opcode::DsWrite2B32
        | Opcode::DsWrite2st64B32 => {
            let Some(stage_var) = ctx.gs_state.stage_var else {
                return Err(CompileError::Lowering {
                    pc: inst.pc,
                    detail: "GS ds_write without %gs_stage".to_string(),
                });
            };
            let nreg = ctx.gs_state.nreg.max(1);
            let maxv = ctx.gs_state.maxv.max(1);
            let fn_v4_ptr = ctx.b.ty_ptr(StorageClass::Function, v4f32_ty);
            let bool_ty = ctx.b.ty_bool();

            let vaddr = ctx.read_op_u32(inst.src[0]);
            let c2 = ctx.b.const_u32(2);
            let c3 = ctx.b.const_u32(3);
            let base_dw = ctx.b.shift_right_logical(vaddr, c2);
            let c_stride = ctx.b.const_u32(4 * nreg);
            let c_nreg = ctx.b.const_u32(nreg);
            let c_maxv = ctx.b.const_u32(maxv);

            let items: Vec<(u32, ValueId)> = match inst.opcode {
                Opcode::DsWrite2B32 | Opcode::DsWrite2st64B32 => {
                    let stride = if inst.opcode == Opcode::DsWrite2st64B32 {
                        64u32
                    } else {
                        1u32
                    };
                    let (o0, o1) = match ctx.program.ext_mod(inst).copied() {
                        Some(ExtMod::DsOffsets { offset0, offset1 }) => {
                            (u32::from(offset0) * stride, u32::from(offset1) * stride)
                        }
                        _ => (
                            u32::from(off16 & 0xFF) * stride,
                            u32::from(off16 >> 8) * stride,
                        ),
                    };
                    vec![
                        (o0, ctx.read_op_u32(inst.src[1])),
                        (o1, ctx.read_op_u32(inst.src[2])),
                    ]
                }
                _ => {
                    let count = match inst.opcode {
                        Opcode::DsWriteB32 => 1u32,
                        Opcode::DsWriteB64 => 2,
                        Opcode::DsWriteB96 => 3,
                        _ => 4,
                    };
                    let base = u32::from(off16) / 4;
                    (0..count)
                        .map(|k| (base + k, ctx.read_op_u32_offset(inst.src[1], k as u8, false)))
                        .collect()
                }
            };

            let active = ctx.read_active();
            for (imm_dw, val_u) in items {
                let c_imm = ctx.b.const_u32(imm_dw);
                let total_dw = ctx.b.iadd(base_dw, c_imm);
                let slot = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::UDiv(total_dw, c_stride));
                let in_b = ctx.b.uless_than(slot, c_maxv);
                let do_wr = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_b));
                let wr_blk = ctx.b.create_block(Some("gs_dswr_do"));
                let end_blk = ctx.b.create_block(Some("gs_dswr_end"));
                ctx.b.set_lane_divergent_guard(wr_blk, true);
                ctx.b.selection_merge(end_blk, SelectionControl::None);
                ctx.b.branch_cond(do_wr, wr_blk, end_blk);

                ctx.b.switch_to_block(wr_blk);
                let rem = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::UMod(total_dw, c_stride));
                let reg = ctx.b.shift_right_logical(rem, c2);
                let comp = ctx.b.bitwise_and(rem, c3);
                let slot_base = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::IMul(slot, c_nreg));
                let arr_idx = ctx.b.iadd(slot_base, reg);
                let p = ctx
                    .b
                    .access_chain(fn_v4_ptr, stage_var, &[arr_idx], InstFlags::NONE);
                let old = ctx
                    .b
                    .load(v4f32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
                let val_f = ctx.b.bitcast(f32_ty, val_u);
                let new_v = ctx.b.emit_val(
                    v4f32_ty,
                    InstFlags::NONE,
                    Op::VectorInsertDynamic {
                        vec: old,
                        component: val_f,
                        idx: comp,
                    },
                );
                ctx.b.store(p, new_v, MemoryAccess::NONE);
                ctx.b.branch(end_blk);

                ctx.b.switch_to_block(end_blk);
            }
            Ok(())
        }

        _ => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: inst.encoding,
            opcode: inst.opcode,
        }),
    }
}

/// Lowers `s_sendmsg(MSG_GS / MSG_GS_DONE)` inside a Geometry Shader, flushing staged outputs
/// from `%gs_stage` to `gl_Position` + `gs_out{reg}` before `OpEmitVertex` / `OpEndPrimitive`.
pub fn lower_gs_sendmsg(ctx: &mut LowerCtx<'_>, msg: SendMsg) {
    let active = ctx.read_active();
    match msg.msg_id {
        SendMsg::MSG_GS | SendMsg::MSG_GS_DONE => match msg.op {
            1 => {
                // CUT (OpEndPrimitive)
                let do_blk = ctx.b.create_block(Some("gs_cut_do"));
                let end_blk = ctx.b.create_block(Some("gs_cut_end"));
                ctx.b.selection_merge(end_blk, SelectionControl::None);
                ctx.b.branch_cond(active, do_blk, end_blk);
                ctx.b.switch_to_block(do_blk);
                ctx.b.emit_void(InstFlags::NONE, Op::EndPrimitive);
                ctx.b.branch(end_blk);
                ctx.b.switch_to_block(end_blk);
            }
            2 | 3 => {
                // EMIT (2) or EMIT_CUT (3) — valid for both MSG_GS and MSG_GS_DONE.
                let end_prim = msg.op == 3;
                emit_gs_vertex(ctx, active, end_prim);
            }
            _ => {}
        },
        _ => {}
    }
}

fn emit_gs_vertex(ctx: &mut LowerCtx<'_>, active: ValueId, end_primitive: bool) {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let v4f32_ty = ctx.b.ty_vec(f32_ty, 4);
    let fn_v4_ptr = ctx.b.ty_ptr(StorageClass::Function, v4f32_ty);

    let do_blk = ctx.b.create_block(Some("gs_emit_do"));
    let end_blk = ctx.b.create_block(Some("gs_emit_end"));
    ctx.b.selection_merge(end_blk, SelectionControl::None);
    ctx.b.branch_cond(active, do_blk, end_blk);

    ctx.b.switch_to_block(do_blk);
    if let (Some(stage_var), Some(emitted_var)) = (ctx.gs_state.stage_var, ctx.gs_state.emitted_var)
    {
        let nreg = ctx.gs_state.nreg.max(1);
        let maxv = ctx.gs_state.maxv.max(1);
        let k = ctx
            .b
            .load(u32_ty, emitted_var, MemoryAccess::NONE, InstFlags::NONE);
        let c_maxv = ctx.b.const_u32(maxv);
        let k_ok = ctx.b.uless_than(k, c_maxv);
        let inner_blk = ctx.b.create_block(Some("gs_emit_inb"));
        let inner_end = ctx.b.create_block(Some("gs_emit_inb_end"));
        ctx.b.selection_merge(inner_end, SelectionControl::None);
        ctx.b.branch_cond(k_ok, inner_blk, inner_end);

        ctx.b.switch_to_block(inner_blk);
        let c_nreg = ctx.b.const_u32(nreg);
        let base = ctx
            .b
            .emit_val(u32_ty, InstFlags::NONE, Op::IMul(k, c_nreg));
        let out_regs = ctx.gs_state.out_regs.clone();
        for (reg, sv) in out_regs {
            let out_var = ensure_gs_output_var(ctx, reg, sv);
            let cr = ctx.b.const_u32(u32::from(reg));
            let idx = ctx.b.iadd(base, cr);
            let p = ctx
                .b
                .access_chain(fn_v4_ptr, stage_var, &[idx], InstFlags::NONE);
            let v = ctx.b.load(v4f32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
            ctx.b.store(out_var, v, MemoryAccess::NONE);
        }
        ctx.b.emit_void(InstFlags::NONE, Op::EmitVertex);
        if end_primitive {
            ctx.b.emit_void(InstFlags::NONE, Op::EndPrimitive);
        }
        let c1 = ctx.b.const_u32(1);
        let k2 = ctx.b.iadd(k, c1);
        ctx.b.store(emitted_var, k2, MemoryAccess::NONE);
        ctx.b.branch(inner_end);

        ctx.b.switch_to_block(inner_end);
    } else {
        ctx.b.emit_void(InstFlags::NONE, Op::EmitVertex);
        if end_primitive {
            ctx.b.emit_void(InstFlags::NONE, Op::EndPrimitive);
        }
    }
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
}

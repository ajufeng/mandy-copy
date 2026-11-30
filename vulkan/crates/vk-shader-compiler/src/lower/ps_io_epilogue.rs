//! Fragment shader `vm`/`col` export latches and epilogue finalization (`EarlyFragmentTests` stripping).

use vk_spv_ir::{ExecutionMode, InstFlags, MemoryAccess, Op, SelectionControl, ShaderStage, ValueId};

use super::LowerCtx;

/// Records an `exp mrtK` (with optional `vm`) into PS export latches when active.
///
/// Accumulates selectively (`col_mask |= active`, `col_val = select(active, val, old_val)`) so
/// multi-branch MRT exports never clobber sibling lanes that already exported in another branch.
pub fn record_ps_mrt_export(
    ctx: &mut LowerCtx<'_>,
    mrt: u8,
    val: ValueId,
    vm: bool,
) -> bool {
    let idx = usize::from(mrt & 7);
    let Some((c_set, c_mask, c_val, out_ty)) = ctx.ps_state.col_latches[idx] else {
        return false;
    };
    let bool_ty = ctx.b.ty_bool();
    let active = ctx.read_active();
    let c_true = ctx.b.const_bool(true);
    let old_mask = ctx
        .b
        .load(bool_ty, c_mask, MemoryAccess::NONE, InstFlags::NONE);
    let new_mask = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(old_mask, active));
    let old_val = ctx
        .b
        .load(out_ty, c_val, MemoryAccess::NONE, InstFlags::NONE);
    let new_val = ctx.b.select(active, val, old_val);
    ctx.b.store(c_set, c_true, MemoryAccess::NONE);
    ctx.b.store(c_mask, new_mask, MemoryAccess::NONE);
    ctx.b.store(c_val, new_val, MemoryAccess::NONE);
    if vm {
        record_ps_vm_export(ctx);
    }
    true
}

/// Records an `exp ... vm` latch (`vm_set = true; vm_mask |= active;`).
///
/// Defers `OpDemoteToHelperInvocation` to [`emit_ps_epilogue`] whenever `vm` latches are active so
/// sibling branches reaching their own `exp ... vm` are not prematurely killed.
pub fn record_ps_vm_export(ctx: &mut LowerCtx<'_>) {
    let active = ctx.read_active();
    let bool_ty = ctx.b.ty_bool();
    if let (Some(vm_set), Some(vm_mask)) = (ctx.ps_state.vm_set_var, ctx.ps_state.vm_mask_var) {
        let c_true = ctx.b.const_bool(true);
        let old_mask = ctx
            .b
            .load(bool_ty, vm_mask, MemoryAccess::NONE, InstFlags::NONE);
        let new_mask = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(old_mask, active));
        ctx.b.store(vm_set, c_true, MemoryAccess::NONE);
        ctx.b.store(vm_mask, new_mask, MemoryAccess::NONE);
        return;
    }
    // Defensive fallback if `record_ps_vm_export` is ever called without latches allocated.
    let inactive = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(active));
    let dem_blk = ctx.b.create_block(Some("ps_vm_demote"));
    let cont_blk = ctx.b.create_block(Some("ps_vm_cont"));
    ctx.b.selection_merge(cont_blk, SelectionControl::None);
    ctx.b.branch_cond(inactive, dem_blk, cont_blk);
    ctx.b.switch_to_block(dem_blk);
    ctx.b.demote_to_helper();
    ctx.b.branch(cont_blk);
    ctx.b.switch_to_block(cont_blk);
    ctx.ps_state.emitted_demote = true;
}

/// Flushes latched PS `vm`/`col` exports before `OpReturn` and strips `EarlyFragmentTests`
/// whenever `OpDemoteToHelperInvocation` or `ExecutionMode::DepthReplacing` was emitted.
pub fn emit_ps_epilogue(ctx: &mut LowerCtx<'_>) {
    if ctx.key.stage != ShaderStage::Fragment {
        return;
    }
    let bool_ty = ctx.b.ty_bool();

    if let (Some(vm_set), Some(vm_mask)) = (ctx.ps_state.vm_set_var, ctx.ps_state.vm_mask_var) {
        let was_set = ctx
            .b
            .load(bool_ty, vm_set, MemoryAccess::NONE, InstFlags::NONE);
        let mask_ok = ctx
            .b
            .load(bool_ty, vm_mask, MemoryAccess::NONE, InstFlags::NONE);
        let not_ok = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(mask_ok));
        let kill = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(was_set, not_ok));
        let d_blk = ctx.b.create_block(Some("ps_epi_demote"));
        let c_blk = ctx.b.create_block(Some("ps_epi_cont"));
        ctx.b.selection_merge(c_blk, SelectionControl::None);
        ctx.b.branch_cond(kill, d_blk, c_blk);
        ctx.b.switch_to_block(d_blk);
        ctx.b.demote_to_helper();
        ctx.b.branch(c_blk);
        ctx.b.switch_to_block(c_blk);
        ctx.ps_state.emitted_demote = true;
    }

    for mrt in 0..8usize {
        if let Some((c_set, c_mask, c_val, out_ty)) = ctx.ps_state.col_latches[mrt] {
            let (out_var, _) = ctx.abi.ensure_mrt_output(&mut ctx.b, mrt as u8);
            let was_set = ctx
                .b
                .load(bool_ty, c_set, MemoryAccess::NONE, InstFlags::NONE);
            let mask_ok = ctx
                .b
                .load(bool_ty, c_mask, MemoryAccess::NONE, InstFlags::NONE);
            let do_wr = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(was_set, mask_ok));
            let w_blk = ctx.b.create_block(Some("ps_epi_mrt_wr"));
            let e_blk = ctx.b.create_block(Some("ps_epi_mrt_end"));
            ctx.b.selection_merge(e_blk, SelectionControl::None);
            ctx.b.branch_cond(do_wr, w_blk, e_blk);
            ctx.b.switch_to_block(w_blk);
            let v = ctx.b.load(out_ty, c_val, MemoryAccess::NONE, InstFlags::NONE);
            ctx.b.store(out_var, v, MemoryAccess::NONE);
            ctx.b.branch(e_blk);
            ctx.b.switch_to_block(e_blk);
        }
    }

    // Strip EarlyFragmentTests cleanly on Demote or DepthReplacing.
    let has_depth = ctx.abi.frag_depth_out.is_some();
    if ctx.ps_state.emitted_demote || ctx.key.sample_mask_demote || has_depth {
        ctx.b
            .module_mut()
            .execution_modes
            .retain(|m| *m != ExecutionMode::EarlyFragmentTests);
    }
}

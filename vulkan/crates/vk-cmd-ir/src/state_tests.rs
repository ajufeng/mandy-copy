use super::*;

#[test]
fn graphics_vs_compute_pso_sample_mask_lifecycle() {
    let mut arena = CommandArena::new();
    let mut state = TrackedState::new();

    // Starts at full quad mask 0x0F.
    assert_eq!(state.sample_mask(), 0x0F);
    assert!(!state.sample_mask_after_graphics_pso());

    // Graphics PSO -> SetSampleMask(0x5) activates masked state.
    state.apply(
        &Command::SetGraphicsPipeline { pso: PipelineId(1) },
        &arena,
    );
    assert_eq!(state.sample_mask(), 0x0F);

    state.apply(&Command::SetSampleMask { quad_mask: 0x5 }, &arena);
    assert_eq!(state.sample_mask(), 0x5);
    assert!(state.sample_mask_after_graphics_pso());

    // Compute PSO MUST preserve active sample mask.
    state.apply(
        &Command::SetComputePipeline {
            pso: PipelineId(100),
        },
        &arena,
    );
    assert_eq!(state.sample_mask(), 0x5);
    assert!(state.sample_mask_after_graphics_pso());

    let snap_after_cs = state.snapshot(&mut arena);
    let mut ops = Vec::new();
    snap_after_cs.emit_restore_ops(&arena, |op| ops.push(op));
    let gfx_pos = ops
        .iter()
        .position(|op| matches!(op, RestoreOp::SetGraphicsPipeline(PipelineId(1))))
        .expect("graphics PSO restored");
    let mask_pos = ops
        .iter()
        .position(|op| matches!(op, RestoreOp::SetSampleMask(0x5)))
        .expect("sample mask restored");
    assert!(
        gfx_pos < mask_pos,
        "SetGraphicsPipeline must be emitted strictly before SetSampleMask"
    );

    // Next Graphics PSO MUST reset sample mask back to 0x0F.
    state.apply(
        &Command::SetGraphicsPipeline { pso: PipelineId(2) },
        &arena,
    );
    assert_eq!(state.sample_mask(), 0x0F);
    assert!(!state.sample_mask_after_graphics_pso());

    let snap_after_gfx2 = state.snapshot(&mut arena);
    let mut ops2 = Vec::new();
    snap_after_gfx2.emit_restore_ops(&arena, |op| ops2.push(op));
    assert!(
        ops2.iter()
            .any(|op| matches!(op, RestoreOp::SetGraphicsPipeline(PipelineId(2))))
    );
    assert!(
        !ops2
            .iter()
            .any(|op| matches!(op, RestoreOp::SetSampleMask(_))),
        "reset graphics PSO should not emit stale SetSampleMask override"
    );
}

#[test]
fn reset_zeroes_stale_root_dwords_in_snapshot_gaps() {
    let mut arena = CommandArena::new();
    let mut state = TrackedState::new();

    let vals = arena.push_slice(&[0xDEAD_BEEF, 0xCAFE_BABE]);
    state.apply(
        &Command::SetRootData {
            bind_point: PipelineBindPoint::Graphics,
            offset_dwords: 0,
            values: vals,
        },
        &arena,
    );

    state.reset();
    let vals2 = arena.push_slice(&[0x1234_5678]);
    state.apply(
        &Command::SetRootData {
            bind_point: PipelineBindPoint::Graphics,
            offset_dwords: 3,
            values: vals2,
        },
        &arena,
    );

    let snap = state.snapshot(&mut arena);
    assert_eq!(
        arena.get(snap.graphics_root_dwords),
        &[0, 0, 0, 0x1234_5678]
    );
    assert_eq!(snap.graphics_root_dword(&arena, 0), None);
    assert_eq!(snap.graphics_root_dword(&arena, 3), Some(0x1234_5678));
}

#[test]
fn separate_front_and_back_stencil_ref_snapshot_and_restore() {
    let mut arena = CommandArena::new();
    let mut state = TrackedState::new();

    // Equal front/back via SetStencilRef emits unified RestoreOp::SetStencilRef.
    state.apply(&Command::SetStencilRef { reference: 0x2A }, &arena);
    let snap1 = state.snapshot(&mut arena);
    assert_eq!(snap1.stencil_ref, Some(0x2A));
    assert_eq!(snap1.back_stencil_ref, Some(0x2A));
    let mut ops1 = Vec::new();
    snap1.emit_restore_ops(&arena, |op| ops1.push(op));
    assert!(ops1.contains(&RestoreOp::SetStencilRef(0x2A)));

    // Independent front/back emits RestoreOp::SetFrontAndBackStencilRef.
    state.apply(
        &Command::SetFrontAndBackStencilRef {
            front: 0x11,
            back: 0x77,
        },
        &arena,
    );
    let snap2 = state.snapshot(&mut arena);
    assert_eq!(snap2.stencil_ref, Some(0x11));
    assert_eq!(snap2.back_stencil_ref, Some(0x77));
    let mut ops2 = Vec::new();
    snap2.emit_restore_ops(&arena, |op| ops2.push(op));
    assert!(ops2.contains(&RestoreOp::SetFrontAndBackStencilRef {
        front: 0x11,
        back: 0x77,
    }));
}

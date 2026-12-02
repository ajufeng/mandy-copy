use super::*;

/// The two arms compute different values. One reaches a live phi through a
/// chain of empty branches, each with an optional unread phi.
fn diamond(chain: bool) -> Module {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let source_ty = m.func_ty(i32t, vec![]);
    let source = m.function("input", source_ty, Some(Attr::NoUnwind), false);
    let sink_ty = m.func_ty(void, vec![i32t]);
    let sink = m.function("output", sink_ty, Some(Attr::NoUnwind), false);
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let [entry, left, right, pad, tail, join] = std::array::from_fn(|_| m.new_block());
    let (one, zero) = (m.i32(1), m.i32(0));
    let input = m.call(entry, source, vec![]);
    let cond = m.cmp(entry, pred::IULT, input, one);
    m.terminate(entry, Term::CondBr(cond, left, right));
    let a = m.bin(left, Bin::Add, input, one);
    let b = m.bin(right, Bin::Xor, input, one);
    m.terminate(left, Term::Br(if chain { pad } else { join }));
    m.terminate(right, Term::Br(join));
    let dead = m.phi(pad, i32t);
    m.set_phi(dead, vec![(zero, left)]);
    m.terminate(pad, Term::Br(tail));
    m.terminate(tail, Term::Br(join));
    let result = m.phi(join, i32t);
    m.set_phi(result, vec![(a, if chain { tail } else { left }), (b, right)]);
    m.call(join, sink, vec![result]);
    m.terminate(join, Term::Ret);
    m
}

#[test]
fn empty_forward_chain_emits_the_direct_branch_and_phi_predecessor() {
    let chain = diamond(true);
    let direct = diamond(false).write();
    assert_ne!(chain.write(), direct);
    assert_eq!(chain.write_with_forward_blocks(true), direct);
}

#[test]
fn empty_forward_selection_only_changes_compute_output() {
    use crate::emit::{TranslationForms, shader::Shader, with_translation_forms};

    fn emit(compute: bool, empty_forward: bool, through_pad: bool) -> Vec<u8> {
        let mut shader = Shader::new(!compute);
        shader.threads = compute.then_some([1, 1, 1]);
        let pad = shader.m.new_block();
        let end = shader.m.new_block();
        shader.m.terminate(shader.entry, Term::Br(if through_pad { pad } else { end }));
        shader.m.terminate(pad, Term::Br(end));
        shader.m.terminate(end, Term::Ret);
        with_translation_forms(TranslationForms { empty_forward, ..Default::default() }, || shader.finish())
    }

    for compute in [true, false] {
        let padded = emit(compute, false, true);
        let direct = emit(compute, false, false);
        assert_ne!(padded, direct);
        assert_eq!(emit(compute, true, true), if compute { direct } else { padded });
    }
}

#[test]
fn empty_forward_keeps_distinct_phi_inputs_and_live_phis() {
    let mut m = diamond(true);
    let i32t = m.int(32);
    let [left, right, pad, tail, join] = [1, 2, 3, 4, 5];
    let zero = m.i32(0);
    let one = m.i32(1);
    let cond = m.cmp(left, pred::IULT, zero, one);
    // Left has two paths into join. Their incoming values differ.
    m.terminate(left, Term::CondBr(cond, pad, join));
    let live = m.phi(pad, i32t);
    m.set_phi(live, vec![(one, left)]);
    let joined = V::Inst(m.blocks[join].phis[0]);
    m.set_phi(joined, vec![(zero, left), (live, tail), (one, right)]);
    let order: Vec<usize> = (0..m.blocks.len()).collect();
    let pos: Vec<u64> = order.iter().map(|&i| i as u64).collect();
    let edges = m.forward_blocks(&order, &pos, &vec![None; order.len()], &m.live());
    assert_eq!(edges.to[pad], pad, "a live phi is a computation");
    assert_eq!(edges.to[tail], join);
    assert_eq!(edges.from[tail], pad);
    // Even when the arm contains no live phi, the two incoming values must
    // still come from distinct predecessor labels.
    m.set_phi(joined, vec![(zero, left), (one, tail), (one, right)]);
    let edges = m.forward_blocks(&order, &pos, &vec![None; order.len()], &m.live());
    assert_ne!(edges.from[tail], left);
}

#[test]
fn empty_forward_leaves_a_backward_incoming_or_outgoing_edge() {
    let m = diamond(true);
    let order = [0, 3, 1, 2, 5, 4];
    let mut pos = vec![0; order.len()];
    for (n, &b) in order.iter().enumerate() { pos[b] = n as u64; }
    let edges = m.forward_blocks(&order, &pos, &vec![None; order.len()], &m.live());
    assert_eq!(edges.to[3], 3, "the predecessor reaches this block by a backward edge");
    assert_eq!(edges.to[4], 4, "the branch leads backward to the join");
}

//! The program's `s_barrier`s and the order of its LDS accesses, in a console wave split in two
//! host waves and paired in one. Programs both forms take run through `differential`; the ones
//! the paired form refuses are only translated; the program named as using memory past its
//! header runs in the paired form alone, named and not.

use super::*;

const BARRIER: u32 = sopp(0x0A, 0);
const WAIT_LDS: u32 = 0xBF8C_C07F; // s_waitcnt lgkmcnt(0), not a group rendezvous
const TAG: u32 = 0x400;

fn write_lds(words: &mut Vec<u32>, addr: u32, data: u32) {
    words.extend(ds_raw(0x0D, 0, addr, data, 0, 0, 0)); // ds_write_b32
    words.push(WAIT_LDS);
}

fn read_lds(words: &mut Vec<u32>, dst: u32, addr: u32) {
    words.extend(ds_raw(0x36, dst, addr, 0, 0, 0, 0)); // ds_read_b32
    words.push(WAIT_LDS);
}

#[test]
fn cross_half_lds_rounds_restore_exec_before_the_next_barrier() {
    // A countdown of 1 to 4 rounds in a scalar, the same for the whole group. Neither the
    // program's barriers nor the split form's LDS meetings are in the branch EXEC may leave
    // empty, and both ways restore the whole EXEC before the loop's next round.
    let mut w = vec![
        vop2(0x1A, 1, k(2), 0),  // own byte address
        vop2(0x1D, 2, k(37), 0), // opposite half and a different host lane
        vop2(0x1A, 2, k(2), 2),
        vop2(0x25, 3, k(17), 0), // initial value = 17 + t
        vop2(0x1D, 5, 1, 0),     // t ^ s1
        vop1(1, 7, k(0)),        // tagged visits
        sop1(4, 12, EXEC),       // s_mov_b64 s[12:13], exec
        sop2(0x0E, 6, 1, k(3)),  // s_and_b32 s6, s1, 3
        sop2(0, 6, 6, k(1)),     // s_add_u32 s6, s6, 1
    ];
    let top = w.len();
    write_lds(&mut w, 1, 3);
    w.push(BARRIER); // publish all 64 slots
    read_lds(&mut w, 4, 2);
    w.push(BARRIER); // finish reading before the next round reuses the very same slots
    w.extend([
        vop2(0x25, 3, 6, 4), // v3 = peer's value + remaining rounds
        vopc(0xD4, 0, 5),    // v_cmpx_gt_u32 exec, s0, (t ^ s1)
        sopp(8, 3),          // s_cbranch_execz to the restore
        vop2(0x25, 3, LIT, 3),
        TAG,
        vop2(0x25, 7, k(1), 7), // only these lanes count a visit
        sop1(4, EXEC, 12),
        sop2(1, 6, 6, k(1)), // s_sub_u32 s6, s6, 1
        0xBF07_8006,         // s_cmp_lg_u32 s6, 0
    ]);
    w.push(sopp(5, -((w.len() + 1 - top) as i16))); // s_cbranch_scc1 top
    w.extend(stores([3, 4, 7, 0]));

    // No lane, the lower half, the upper half, lane 63 alone, the lower half and lane 34, all.
    let cases = [[0, 3], [32, 0], [32, 33], [1, 63], [33, 2], [64, 3]];
    differential(&program(&w, 64, true), &cases, |[limit, xor]| {
        let n = (xor & 3) + 1;
        let active = |lane: u32| u32::from((lane ^ xor) < limit);
        (0..64u32)
            .flat_map(|t| {
                // The value goes back through the involution t ^ 37: its tags alternate between
                // this lane and the peer, and its scalar increments sum to the triangular number.
                let peer = t ^ 37;
                let seed = 17 + if n % 2 == 0 { t } else { peer };
                let tags = n.div_ceil(2) * active(t) + (n / 2) * active(peer);
                let final_value = seed + n * (n + 1) / 2 + TAG * tags;
                let last_read = final_value - 1 - TAG * active(t);
                [final_value, last_read, n * active(t), t]
            })
            .collect()
    });
}

#[test]
fn two_waves_exchange_lds_snapshots_across_reconverged_group_barriers() {
    // Two waves, 128 distinct dwords written first. The only work a lane may skip is one
    // vector add: every wave reaches every LDS access, the lane read and the three barriers.
    let mut w = vec![
        vop2(0x1A, 1, k(2), 0),
        vop2(0x1D, 2, k(35), 0), // partner in the other half of the same console wave
        vop2(0x1A, 2, k(2), 2),
        vop2(0x1D, 3, k(64), 0), // counterpart in the other console wave
        vop2(0x1A, 3, k(2), 3),
        vop2(0x25, 4, k(17), 0),
    ];
    write_lds(&mut w, 1, 4);
    read_lds(&mut w, 5, 2); // a lane reads what another lane of its wave wrote: no barrier
    w.push(BARRIER); // publish the first snapshot to the other wave
    read_lds(&mut w, 6, 3);
    // v_readlane_b32 s7, v6, 43: the split form's halves exchange an upper lane through LDS
    w.extend(vop3(0x360, 7, v(6), k(43)));
    w.extend([
        vop1(1, 10, 7),
        vop1(1, 8, v(5)),
        vop2(0x1D, 9, 1, 0),
        sop1(4, 12, EXEC),
        vopc(0xD4, 0, 9), // (t ^ s1) < s0
        sopp(8, 2),
        vop2(0x25, 8, LIT, 8),
        TAG,
        sop1(4, EXEC, 12),
        BARRIER, // both waves are done reading, even if one skipped the add
        vop2(0x1A, 8, k(16), 8),
        vop2(0x1C, 8, v(6), 8), // (tagged intra-wave read << 16) | inter-wave read
    ]);
    write_lds(&mut w, 1, 8);
    w.push(BARRIER); // publish the second snapshot before the other wave reads it
    read_lds(&mut w, 11, 3);
    w.extend(stores([5, 6, 11, 10]));

    differential(
        &program(&w, 128, true),
        &[[0, 0], [64, 0], [1, 109], [128, 0]],
        |[limit, xor]| {
            (0..128u32)
                .flat_map(|t| {
                    let sender = t ^ 64;
                    let tagged = 17 + (sender ^ 35) + TAG * u32::from((sender ^ xor) < limit);
                    let second_snapshot = (tagged << 16) | (17 + t);
                    let lane43 = (t & !63) + 43;
                    [
                        17 + (t ^ 35),
                        17 + sender,
                        second_snapshot,
                        17 + (lane43 ^ 64),
                    ]
                })
                .collect()
        },
    );
}

#[test]
fn two_waves_use_the_last_dword_of_a_full_32_kib_lds_allocation() {
    const THREADS: u32 = 128;
    const LDS_BYTES: u32 = 32 * 1024;
    const BASE: u32 = LDS_BYTES - THREADS * 4;
    // Straight-line group: each dword 0x7e00..=0x7ffc has exactly one writer.
    // The half-local swizzle requires wave32 in split form but no LDS exchange scratch.
    let mut w = vec![
        vop2(0x1A, 1, k(2), 0),
        vop2(0x25, 1, LIT, 1),
        BASE, // byte address of t at the top of LDS
        vop2(0x1D, 2, LIT, 1),
        256,                 // toggle the address bit for t ^ 64
        vop2(0x25, 3, 0, 0), // payload = s0 + t
    ];
    w.extend(ds_raw(0x35, 4, 3, 0, 0, 0x1F, 0x04)); // ds_swizzle_b32: AND 31, OR 0, XOR 1
    w.push(WAIT_LDS);
    write_lds(&mut w, 1, 4);
    w.push(BARRIER);
    read_lds(&mut w, 5, 2);
    w.extend(stores([4, 5, 1, 3]));
    let mut native = program(&w, THREADS, false);
    let StageIo::Cs(cs) = &mut native.io else {
        unreachable!()
    };
    cs.rsrc2 |= (LDS_BYTES / 512) << 15;
    differential(&native, &[[0xA500_0000, 0]], |[seed, _]| {
        (0..THREADS)
            .flat_map(|t| [seed + (t ^ 1), seed + (t ^ 64 ^ 1), BASE + 4 * t, seed + t])
            .collect()
    });
}

/// A program named as using group memory past the size its header gives
/// (`FormsFor::lds_unbounded`: the face programs, whose LDS the other forms leave unbounded)
/// has that memory in the paired form too. The header gives 512 bytes; every lane stores at
/// the top of the group's 32 KiB, up to its last dword, and reads the dword of lane `t ^ 37`
/// back (in the same console wave, in another host thread). Not named, the program is held to
/// its header as before: the stores are dropped and the reads give 0. Named or not, what lies
/// past the 32 KiB is not there: a store is dropped and a read gives 0.
#[test]
fn a_program_named_for_lds_past_its_header_has_the_groups_memory_in_the_paired_form() {
    const TOP: u32 = 32 * 1024;
    const SEED: u32 = 0x5A00_0000;
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let hosts = wave32_hosts();
    for threads in [64u32, 128] {
        let base = TOP - 4 * threads;
        // (from a lane's dword to the one as far past the 32 KiB: offset0 and offset1 of a
        // byte offset of `4 * threads`)
        let (past0, past1) = ((4 * threads) & 0xFF, (4 * threads) >> 8);
        let mut w = vec![
            vop2(0x1A, 1, k(2), 0), // v_lshlrev_b32 v1, 2, v0
            vop2(0x25, 1, LIT, 1),  // v_add_nc_u32 v1, base, v1: the lane's own dword
            base,
            vop2(0x1D, 2, k(37), 0), // v_xor_b32 v2, 37, v0
            vop2(0x1A, 2, k(2), 2),  // v_lshlrev_b32 v2, 2, v2
            vop2(0x25, 2, LIT, 2),   // v_add_nc_u32 v2, base, v2: the dword of lane t ^ 37
            base,
            vop2(0x25, 3, 0, 0), // v_add_nc_u32 v3, s0, v0
        ];
        w.extend(ds_raw(0x0D, 0, 1, 3, 0, past0, past1)); // ds_write_b32 v1, v3 offset:past
        w.push(WAIT_LDS);
        write_lds(&mut w, 1, 3);
        read_lds(&mut w, 4, 2);
        w.extend(ds_raw(0x36, 5, 1, 0, 0, past0, past1)); // ds_read_b32 v5, v1 offset:past
        w.push(WAIT_LDS);
        w.extend(stores([4, 5, 1, 3]));
        let native = program(&w, threads, true);
        for named in [true, false] {
            let forms = crate::emit::FormsFor {
                lds_unbounded: named,
                ..Default::default()
            };
            let shader = crate::emit::with_forms_for(forms, || paired(&native));
            assert_eq!(host_threads(&shader), threads / 2);
            let want: Vec<u32> = (0..threads)
                .flat_map(|t| {
                    let read = if named { SEED + (t ^ 37) } else { 0 };
                    [read, 0, base + 4 * t, SEED + t]
                })
                .collect();
            for (device, host) in &hosts {
                let cases = [[SEED, 0]];
                let outs = match on_host_each(device, host, &shader, &cases, 4 * threads, [1, 1, 1])
                {
                    Ok(outs) => outs,
                    Err(e) if *device == "hardware" => {
                        panic!("the hardware device does not take the program: {e}")
                    }
                    Err(_) => continue,
                };
                assert_eq!(
                    outs[0], want,
                    "{device}, {threads} threads, named {named}: four dwords a thread"
                );
                eprintln!(
                    "ran on {device}: {threads} threads in the paired form, named {named}, read \
                     what the group's memory holds"
                );
            }
        }
    }
}

/// Translation only: the paired form refuses `native` for `what`. Such a program is never sent
/// through a selection chain or to a device.
#[track_caller]
fn expect_refusal(native: &NativeProgram, what: &str) {
    let p = crate::spill::build(native).expect("build");
    let bytes = dxbc::build(&[]);
    let c = dxbc::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let result = crate::emit::paired(&c, native, &p, false).map(|(_, wave)| wave);
    lower::TEST_HOST_WAVE.set(was);
    assert!(
        matches!(&result, Err(crate::ShaderError::Unsupported { what: why, .. }) if *why == what),
        "expected the refusal \"{what}\", got {result:?}"
    );
}

/// [`expect_refusal`] of a two-wave group whose waves would not meet at the same barriers.
#[track_caller]
fn expect_barrier_refusal(body: &[u32]) {
    let native = program(body, 128, false);
    expect_refusal(
        &native,
        "the paired form where host waves would have to meet",
    );
}

/// A header that gives more LDS than the group's 32 KiB (a console group has 64) is refused,
/// also for a program named as using memory past its header: the paired form would give it
/// less memory than its header asks for, not more.
#[test]
fn a_header_past_32_kib_is_refused_named_or_not() {
    let mut w = vec![vop2(0x1A, 1, k(2), 0)]; // v_lshlrev_b32 v1, 2, v0
    write_lds(&mut w, 1, 0);
    read_lds(&mut w, 2, 1);
    w.extend(stores([2, 1, 0, 0]));
    let mut native = program(&w, 64, true);
    if let StageIo::Cs(cs) = &mut native.io {
        cs.rsrc2 = cs.rsrc2 & !(0x1FF << 15) | 65 << 15; // 65 granules of 512 bytes
    }
    for named in [true, false] {
        let forms = crate::emit::FormsFor {
            lds_unbounded: named,
            ..Default::default()
        };
        crate::emit::with_forms_for(forms, || {
            expect_refusal(
                &native,
                "the paired form past the group's 32 KiB of shared memory",
            )
        });
    }
}

#[test]
fn a_barrier_skipped_by_one_of_two_waves_is_refused_without_dispatch() {
    expect_barrier_refusal(&[
        sop1(4, 12, EXEC),
        vopc(0xD4, k(64), 0), // only the first wave has any lane with t < 64
        sopp(8, 1),           // the second wave skips the first barrier
        BARRIER,
        sop1(4, EXEC, 12),
        BARRIER, // a subsequent common barrier does not repair the mismatch
    ]);
}

#[test]
fn a_barrier_in_a_loop_two_waves_leave_apart_is_refused_without_dispatch() {
    // The first wave would pass the barrier once and end; the second would wait at it again.
    expect_barrier_refusal(&[
        vop2(0x16, 1, k(6), 0), // v_lshrrev_b32 v1, 6, v0: the console wave's index
        vop1(2, 6, v(1)),       // v_readfirstlane_b32 s6, v1
        sop2(0, 6, 6, k(1)),    // s_add_u32 s6, s6, 1: one round for wave 0, two for wave 1
        BARRIER,                // top
        sop2(1, 6, 6, k(1)),    // s_sub_u32 s6, s6, 1
        0xBF07_8006,            // s_cmp_lg_u32 s6, 0
        sopp(5, -4),            // s_cbranch_scc1 top
    ]);
}

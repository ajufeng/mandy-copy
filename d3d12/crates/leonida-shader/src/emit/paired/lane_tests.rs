//! Hand-written wave64 programs of lane reads and writes, ballots and prefix sums, each against
//! what the console's 64 lanes store. Every lane stores after EXEC is restored, so a write lost
//! in one half (or made to the wrong lane) shows in the UAV.

use super::*;

/// The wave's prefix sums of v7 over the lanes of EXEC, as the compiler expands them (the
/// sequence of `wave.rs`'s own fixture): every lane takes part, those outside the saved EXEC
/// (s[4:5]) with 0. Each row of 16 lanes adds what the lanes 1, 2, 4 and 8 below hold
/// (`row_shr`), then each later row the total of the rows before it (the last lane before it,
/// read into s7). That is the inclusive sum, left in v1; moved up a lane (0 in lane 0) it is
/// the exclusive one, left in v2. v10 and s7 are scratch.
pub(super) fn prefix_sums_of_v7() -> Vec<u32> {
    let mut w = vec![
        0xBE84_25C1, // s_or_saveexec_b64 s[4:5], -1
        0xD501_0001,
        0x0012_0E80, // v_cndmask_b32 v1, 0, v7, s[4:5]
    ];
    for by in [1, 2, 4, 8] {
        // v_add_nc_u32 v1, v1, v1 row_shr:by
        w.extend([vop2(0x25, 1, 0xFA, 1), 0xFF01_1001 | by << 8]);
    }
    w.extend(vop3(0x360, 7, v(1), k(15))); // v_readlane_b32 s7, v1, 15
    w.extend([
        sop1(0x04, EXEC, LIT), // s_mov_b64 exec, 0xffff0000: lanes 16-31
        0xFFFF_0000,
        vop2(0x25, 1, 7, 1), // v_add_nc_u32 v1, s7, v1
    ]);
    w.extend(vop3(0x360, 7, v(1), k(31))); // v_readlane_b32 s7, v1, 31
    w.extend([
        sop1(0x03, EXEC, k(0)),    // s_mov_b32 exec_lo, 0
        sop1(0x03, EXEC + 1, LIT), // s_mov_b32 exec_hi, 0xffff: lanes 32-47
        0x0000_FFFF,
        vop2(0x25, 1, 7, 1),
    ]);
    w.extend(vop3(0x360, 7, v(1), k(47))); // v_readlane_b32 s7, v1, 47
    w.extend([
        sop1(0x03, EXEC, k(0)),
        sop1(0x03, EXEC + 1, LIT), // s_mov_b32 exec_hi, 0xffff0000: lanes 48-63
        0xFFFF_0000,
        vop2(0x25, 1, 7, 1),
        sop1(0x04, EXEC, 193), // s_mov_b64 exec, -1
        vop1(0x01, 10, v(1)),  // v_mov_b32 v10, v1
        vop1(0x01, 10, 0xFA),  // v_mov_b32 v10, v1 row_shr:1
        0xFF01_1101,
    ]);
    w.extend(vop3(0x360, 7, v(1), k(15)));
    w.extend([
        sop1(0x04, EXEC, LIT), // s_mov_b64 exec, 0x10000: lane 16
        0x0001_0000,
        vop1(0x01, 10, 7), // v_mov_b32 v10, s7
    ]);
    w.extend(vop3(0x360, 7, v(1), k(31)));
    w.extend([
        sop1(0x03, EXEC, k(0)),
        sop1(0x03, EXEC + 1, k(1)), // s_mov_b32 exec_hi, 1: lane 32
        vop1(0x01, 10, 7),
    ]);
    w.extend(vop3(0x360, 7, v(1), k(47)));
    w.extend([
        sop1(0x03, EXEC, k(0)),
        sop1(0x03, EXEC + 1, LIT), // s_mov_b32 exec_hi, 0x10000: lane 48
        0x0001_0000,
        vop1(0x01, 10, 7),
        sop1(0x04, EXEC, 193), // s_mov_b64 exec, -1
        vop1(0x01, 2, k(0)),   // v_mov_b32 v2, 0
        sop1(0x04, EXEC, 194), // s_mov_b64 exec, -2: every lane but the first
        vop1(0x01, 2, v(10)),  // v_mov_b32 v2, v10
        0xBEFE_0404,           // s_mov_b64 exec, s[4:5]
    ]);
    w
}

/// The wave's prefix sums ([`prefix_sums_of_v7`]) over the lanes `(t ^ s1) < s0`: in the
/// upper lanes they go on from the lower lanes' total, and every lane holds its sums, in EXEC
/// or not. A lane's term counts it in the high half and adds `t + 1` in the low one.
#[test]
fn prefix_sums_over_the_lanes_of_exec_go_on_into_the_upper_half() {
    const TERM: u32 = 0x0001_0001;
    let mut body = vec![
        vop2(0x1D, 5, 1, 0),   // v_xor_b32 v5, s1, v0
        vop2(0x25, 7, LIT, 0), // v_add_nc_u32 v7, 0x10001, v0
        TERM,
        sop1(0x04, 12, EXEC), // s_mov_b64 s[12:13], exec
        vopc(0xD4, 0, 5),     // v_cmpx_gt_u32 exec, s0, v5
    ];
    body.extend(prefix_sums_of_v7());
    body.extend([
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        vop1(0x01, 3, v(1)),  // v_mov_b32 v3, v1
        vop1(0x01, 4, v(2)),  // v_mov_b32 v4, v2
    ]);
    body.extend(stores([3, 4, 7, 0]));
    // No lane, all, each half, the last lane alone, the lower half and lane 34, a mix.
    let cases = [
        [0, 0],
        [64, 0],
        [32, 0],
        [32, 32],
        [1, 63],
        [33, 2],
        [40, 21],
    ];
    differential(&program(&body, 64, false), &cases, |[limit, xor]| {
        let mut sum = 0;
        (0..64u32)
            .flat_map(|t| {
                let before = sum;
                if (t ^ xor) < limit {
                    sum += TERM + t;
                }
                [sum, before, TERM + t, t]
            })
            .collect()
    });
}

/// A ballot into VCC under an EXEC of the two root constants: both of its dwords, and each
/// lane's `v_mbcnt_lo_u32_b32` and `v_mbcnt_hi_u32_b32` ranks from a seed that depends on the
/// dwords' order. Lanes outside EXEC keep the old values of the ranks' registers.
#[test]
fn asymmetric_ballot_words_and_both_prefix_counts_under_exec() {
    const VCC: u32 = 106;
    const KEEP_LO: u32 = 0xBAD0_0001;
    const KEEP_BOTH: u32 = 0xBAD0_0002;
    let mut body = vec![
        vop2(0x1B, 2, k(3), 0), // v2 = lane & 3
        vop1(0x01, 4, LIT),
        KEEP_LO,
        vop1(0x01, 5, LIT),
        KEEP_BOTH,
        sop1(0x04, 12, EXEC),         // save EXEC in s[12:13]
        sop1(0x04, EXEC, 0),          // s_mov_b64 exec, s[0:1] (the two root constants)
        vopc(0xC5, k(2), 2),          // v_cmp_ne_u32 vcc, 2, v2
        sop2(0x01, 20, VCC + 1, VCC), // s_sub_u32 s20, vcc_hi, vcc_lo
        vop2(0x25, 3, 20, 0),         // v3 = s20 + lane
    ];
    body.extend(vop3(0x365, 4, VCC, v(3))); // v_mbcnt_lo_u32_b32 v4, vcc_lo, v3
    body.extend(vop3(0x366, 5, VCC + 1, v(4))); // v_mbcnt_hi_u32_b32 v5, vcc_hi, v4
    body.extend([
        sop1(0x04, EXEC, 12), // restore all lanes before recording their registers
        vop1(0x01, 6, VCC),
        vop1(0x01, 7, VCC + 1),
    ]);
    body.extend(stores([6, 7, 4, 5]));
    let cases = [
        [0, 0],
        [0x8000_0000, 0],           // lane 31 only
        [0, 0x8000_0001],           // lanes 32 and 63 only
        [0x8000_0003, 0x1008_0020], // equal popcounts, different bit positions
        [0xCA37_513D, 0x346E_82F2], // both passing and failing comparisons in each half
        [u32::MAX, u32::MAX],
    ];
    differential(&program(&body, 64, false), &cases, |[lo, hi]| {
        let exec = u64::from(lo) | u64::from(hi) << 32;
        let ballot = (0..64).fold(0u64, |bits, t| {
            let bit = 1u64 << t;
            if exec & bit != 0 && t % 4 != 2 {
                bits | bit
            } else {
                bits
            }
        });
        let (lo, hi) = (ballot as u32, (ballot >> 32) as u32);
        (0..64u32)
            .flat_map(|lane| {
                let bit = 1u64 << lane;
                let (low_count, total_count) = if exec & bit != 0 {
                    let below = ballot & (bit - 1);
                    let seed = lane.wrapping_add(hi.wrapping_sub(lo));
                    (
                        seed.wrapping_add((below as u32).count_ones()),
                        seed.wrapping_add(below.count_ones()),
                    )
                } else {
                    (KEEP_LO, KEEP_BOTH)
                };
                [lo, hi, low_count, total_count]
            })
            .collect()
    });
}

/// Lane `target` and its partner (`target ^ 32`) are the two lanes of one host thread in the
/// paired form. The wave reads the partner's VGPR (`v_readlane_b32`), writes it, tagged, into
/// the target's (`v_writelane_b32`), then reads the target back and the first lane of EXEC.
/// Both lane selects are SGPRs (no constant of a spill or a restore), and every lane's VGPR is
/// stored.
#[test]
fn dynamic_sibling_lane_reads_writes_and_first_lane_under_exec() {
    const BASE: u32 = 0x1234_0000;
    const ACTIVE: u32 = 0x0100_0000;
    const WRITE_TAG: u32 = 0x8000_0241;
    let mut body = vec![
        vop2(0x25, 3, LIT, 0),
        BASE,                     // v3 = BASE + lane
        sop2(0x12, 20, 1, k(32)), // s20 = target ^ 32
        vop2(0x1D, 4, 1, 0),      // v4 = target ^ lane
        sop1(0x04, 12, EXEC),
        vopc(0xD4, 0, 4), // EXEC = (target ^ lane) < count
        vop2(0x1C, 3, LIT, 3),
        ACTIVE, // mark only active lanes in v3
    ];
    body.extend(vop3(0x360, 6, v(3), 20)); // v_readlane_b32 s6, v3, s20 (even an inactive source)
    body.extend([
        sop2(0x12, 21, 6, LIT),
        WRITE_TAG,     // s21 = s6 ^ WRITE_TAG
        0xBF06_8000,   // s_cmp_eq_u32 s0, 0
        sopp(0x05, 2), // empty EXEC: skip the two-dword writelane
    ]);
    // If count is nonzero the target is in EXEC (target ^ target == 0), even when its partner
    // isn't. This keeps the split comparison independent of writes to disabled destinations.
    body.extend(vop3(0x361, 3, 21, 1)); // v_writelane_b32 v3, s21, s1
    body.extend(vop3(0x360, 7, v(3), 1)); // v_readlane_b32 s7, v3, s1
    body.extend([
        vop1(0x02, 16, v(3)), // v_readfirstlane_b32 s16, v3, with EXEC still narrowed
        sop1(0x04, EXEC, 12),
        vop1(0x01, 4, 6),
        vop1(0x01, 5, 7),
        vop1(0x01, 6, 16),
    ]);
    body.extend(stores([3, 4, 5, 6]));
    let cases = [
        [0, 37],  // empty EXEC: firstlane returns the value of console lane 0
        [1, 63],  // only the upper target is active; it supplies the first value after the write
        [7, 37],  // upper-half lanes only; the first is not the target
        [9, 14],  // lower-half lanes only; the partner still supplies its old value
        [33, 63], // first is lane 31, not lane 32 (host index 0)
        [64, 0],  // the partner and the target are both active
    ];
    differential(&program(&body, 64, false), &cases, |[count, target]| {
        let active = |lane: u32| (lane ^ target) < count;
        let mut values: [u32; 64] = std::array::from_fn(|i| {
            let lane = i as u32;
            (BASE + lane) | if active(lane) { ACTIVE } else { 0 }
        });
        let partner = values[(target ^ 32) as usize];
        if count != 0 {
            values[target as usize] = partner ^ WRITE_TAG;
        }
        let selected = values[target as usize];
        let first = values[(0..64).find(|&lane| active(lane)).unwrap_or(0) as usize];
        values
            .into_iter()
            .flat_map(|v| [v, partner, selected, first])
            .collect()
    });
}

/// `v_writelane_b32` writes the lane it names whatever EXEC is (`docs/design.md`, "Lane
/// select"); the split form guards it by EXEC (`d3d12/docs/findings.md`), so this runs the
/// paired form alone, against the console's values. The lane select is an SGPR, its low six
/// bits the lane, and every lane's VGPR is stored.
#[test]
fn paired_writelane_updates_an_exec_disabled_destination() {
    const BASE: u32 = 0x1234_0000;
    const TAG: u32 = 0xB17E_0000;
    let mut body = vec![
        vop2(0x25, 3, LIT, 0),
        BASE,                    // v3 = BASE + lane
        vop2(0x1A, 15, k(2), 0), // v15 = lane's byte offset
        sop2(0x10, 6, 0, LIT),
        TAG, // s6 = TAG | s0
        sop1(0x04, 12, EXEC),
        vopc(0xD2, 0, 0), // EXEC = (lane == s0), empty for s0 == 64
    ];
    body.extend(vop3(0x361, 3, 6, 1)); // v_writelane_b32 v3, s6, s1
    body.push(sop1(0x04, EXEC, 12));
    body.extend(store(3, 15, 0));
    let shader = paired(&program(&body, 64, false));
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut runs = 0;
    // A live partner in the same paired host thread, a live nonpartner, no live lane at all, and
    // lane selects past 63 (lanes 32 and 63).
    for [live, target] in [[63, 31], [0, 32], [31, 32], [64, 63], [31, 96], [0, 127]] {
        let expected: Vec<u32> = (0..64)
            .map(|lane| {
                if lane == target & 63 {
                    TAG | live
                } else {
                    BASE + lane
                }
            })
            .collect();
        for (device, out) in on_hosts(&shader, [live, target], 64, [1, 1, 1]) {
            assert_eq!(
                out, expected,
                "paired/{device}: EXEC lane {live}, writelane {target}"
            );
            eprintln!(
                "ran on {device}: paired EXEC selector {live}, writelane {target}, all 64 dwords \
                 match"
            );
            runs += 1;
        }
    }
    if runs == 0 {
        eprintln!("no compatible wave32 device ran the disabled-destination writelane fixture");
    }
}

/// EXEC itself as a number, from the two root constants: `s_bcnt1_i32_b64` and
/// `s_ff1_i32_b64` of it (-1 for none), SCC of the count stored through `s_cselect_b32` and
/// steering `s_cbranch_scc0` around an add the lanes of EXEC make.
#[test]
fn exec_counts_its_lanes_and_steers_a_scalar_branch() {
    let mut w = vec![
        vop1(0x01, 3, v(0)),        // v_mov_b32 v3, v0
        sop1(0x04, 12, EXEC),       // s_mov_b64 s[12:13], exec
        sop1(0x04, EXEC, 0),        // s_mov_b64 exec, s[0:1]
        sop1(0x10, 16, EXEC),       // s_bcnt1_i32_b64 s16, exec
        sop2(0x0A, 17, k(1), k(2)), // s_cselect_b32 s17, 1, 2
        sop1(0x14, 18, EXEC),       // s_ff1_i32_b64 s18, exec
        sop1(0x10, 19, EXEC),       // s_bcnt1_i32_b64 s19, exec: SCC again
        sopp(0x04, 2),              // s_cbranch_scc0 past the add
        vop2(0x25, 3, LIT, 3),      // v_add_nc_u32 v3, 0x100, v3
        0x100,
        sop1(0x04, EXEC, 12), // s_mov_b64 exec, s[12:13]
        vop1(0x01, 4, 16),
        vop1(0x01, 5, 17),
        vop1(0x01, 6, 18),
    ];
    w.extend(stores([3, 4, 5, 6]));
    // No lane, lane 31, lanes 32 and 63, lanes 0 and 32, a mix, all.
    let cases = [
        [0, 0],
        [0x8000_0000, 0],
        [0, 0x8000_0001],
        [1, 1],
        [0xCA37_513D, 0x346E_82F2],
        [u32::MAX, u32::MAX],
    ];
    differential(&program(&w, 64, false), &cases, |[lo, hi]| {
        let exec = u64::from(lo) | u64::from(hi) << 32;
        let n = exec.count_ones();
        let first = if exec == 0 {
            u32::MAX
        } else {
            exec.trailing_zeros()
        };
        (0..64u32)
            .flat_map(|t| {
                let v3 = if exec >> t & 1 != 0 { t + 0x100 } else { t };
                [v3, n, if n != 0 { 1 } else { 2 }, first]
            })
            .collect()
    });
}

/// `v_permlane16_b32` and `v_permlanex16_b32` (a row read backwards, from the lane's own row
/// and from the other row of its 32) under an EXEC of the two root constants. They write only
/// the lanes of EXEC; a source lane outside it keeps the lane's old value with FI 0 and is
/// read as it is with FI 1 (`tools/crosslane_fuzz.py`, measured on RDNA 2).
#[test]
fn permlanes_keep_or_fetch_a_source_outside_exec_as_fi_says() {
    // v_permlane(x)16_b32 vD, v7, s20, s21, FI in op_sel bit 0
    let perm = |op: u32, d: u32, fi: u32| {
        [
            0xD400_0000 | op << 16 | fi << 11 | d,
            v(7) | 20 << 9 | 21 << 18,
        ]
    };
    let mut w = vec![
        vop2(0x25, 7, LIT, 0), // v_add_nc_u32 v7, 0x1000, v0
        0x1000,
        vop2(0x1C, 3, LIT, 0), // v_or_b32 v3, 0xa0000, v0: the old values
        0xA_0000,
        vop2(0x1C, 4, LIT, 0),
        0xB_0000,
        vop2(0x1C, 5, LIT, 0),
        0xC_0000,
        sop1(0x03, 20, LIT), // s_mov_b32 s20: lane i of a row reads lane 15 - i
        0x89AB_CDEF,
        sop1(0x03, 21, LIT),
        0x0123_4567,
        sop1(0x04, 12, EXEC), // s_mov_b64 s[12:13], exec
        sop1(0x04, EXEC, 0),  // s_mov_b64 exec, s[0:1]
    ];
    w.extend(perm(0x377, 3, 0)); // v_permlane16_b32, FI 0
    w.extend(perm(0x377, 4, 1)); // v_permlane16_b32, FI 1
    w.extend(perm(0x378, 5, 0)); // v_permlanex16_b32, FI 0
    w.push(sop1(0x04, EXEC, 12));
    w.extend(stores([3, 4, 5, 7]));
    // Every other lane, the first lane of each bank and the second row, the two middle rows,
    // all, a mix.
    let cases = [
        [0x5555_5555, 0x5555_5555],
        [0xEEEE_EEEE, 0x0000_EEEE],
        [0xFFFF_0000, 0x0000_FFFF],
        [u32::MAX, u32::MAX],
        [0x1234_5678, 0x9ABC_DEF0],
    ];
    differential(&program(&w, 64, false), &cases, |[lo, hi]| {
        let exec = u64::from(lo) | u64::from(hi) << 32;
        let on = |l: u32| exec >> l & 1 != 0;
        (0..64u32)
            .flat_map(|t| {
                let sel = 15 - (t & 15);
                let row = (t & !15) | sel;
                let other = (t & !31) | ((t & 16) ^ 16) | sel;
                let mut out = [0xA_0000 | t, 0xB_0000 | t, 0xC_0000 | t, 0x1000 + t];
                if on(t) {
                    if on(row) {
                        out[0] = 0x1000 + row;
                    }
                    out[1] = 0x1000 + row;
                    if on(other) {
                        out[2] = 0x1000 + other;
                    }
                }
                out
            })
            .collect()
    });
}

/// A DPP `row_shr:1` whose row mask writes rows 0 and 2 only: in the paired form row 2 is the
/// lower row of the upper lanes, and the lanes of rows 1 and 3 keep their old values, as do the
/// first lanes of rows 0 and 2, whose source is out of the row (`bound_ctrl` 0).
#[test]
fn a_dpp_row_mask_writes_its_rows_in_both_halves() {
    let mut w = vec![
        vop2(0x25, 7, LIT, 0), // v_add_nc_u32 v7, 0x1000, v0
        0x1000,
        vop2(0x1C, 3, LIT, 0), // v_or_b32 v3, 0xa0000, v0: the old values
        0xA_0000,
        vop1(0x01, 3, 0xFA), // v_mov_b32 v3, v7 row_shr:1 row_mask:0x5 bank_mask:0xf
        0x5F00_0000 | 0x111 << 8 | 7,
    ];
    w.extend(stores([3, 0, 7, 0]));
    differential(&program(&w, 64, false), &[[0, 0]], |_| {
        (0..64u32)
            .flat_map(|t| {
                let written = t >> 4 & 1 == 0 && t & 15 != 0;
                let x = if written {
                    0x1000 + t - 1
                } else {
                    0xA_0000 | t
                };
                [x, t, 0x1000 + t, t]
            })
            .collect()
    });
}

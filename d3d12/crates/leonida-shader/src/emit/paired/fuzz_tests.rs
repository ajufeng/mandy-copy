//! Seeded random console wave64 programs of the operations whose answer needs the other half
//! of the wave (a ballot's lane count, first lane and ranks, first-lane and lane reads, lane
//! writes, wave reductions and prefix sums), under per-lane branches, scalar branches and a
//! loop the lanes leave apart: what the split form exchanges between its two host waves at a
//! group barrier and the paired form asks its one host wave. One program in three also reads
//! the ballot's dwords as numbers and takes it through the wave's 64-bit scalar operations
//! (shifted by lanes, combined with numbers), to use the result as a lane mask again. Half of
//! the programs are groups of several console waves, which share nothing: two, and for the
//! paired form alone up to sixteen. Every program runs in the paired form, and the half held
//! to what the split form keeps ([`Rng::split`]) in the split form too; each must store what a
//! 64-lane model of the console's wave stores. The model's rules are the ones
//! `tools/crosslane_fuzz.py` lists (checked there against RDNA 2 hardware).

use super::*;

const VCC: u32 = 106;
/// The VGPR of the lane's last round of a loop, `(t ^ s1) & 3`.
const TRIP: u32 = 9;
/// Where a per-lane branch keeps EXEC, by depth.
const SAVED: [u32; 2] = [20, 22];
/// The SGPR of a computed lane number.
const LANE: u32 = 24;
/// The SGPRs of a number of two scalars.
const PAIR: u32 = 26;
const DATA: [u32; 4] = [3, 4, 5, 6];
const SCALARS: [u32; 4] = [16, 17, 18, 19];
/// The reductions (VOP2 opcodes): OR, AND, XOR, sum, unsigned minimum and maximum.
const REDUCTIONS: [u32; 6] = [0x1C, 0x1B, 0x1D, 0x25, 0x13, 0x14];

struct Rng {
    state: u64,
    /// Whether the program takes VCC through the wave's 64-bit scalar operations.
    masks: bool,
    /// Whether the split form is to store the console's dwords too: then the program has
    /// nothing that form does not keep (a finding each, none of them the paired form's).
    /// It writes the lane a `v_writelane_b32` names only where EXEC has it; it takes a
    /// lane number past 63 as it is, not its low six bits; a lane that went its own way in
    /// a branch or a loop has its own value of a scalar written there ([`again`]); and its
    /// prefix sums come out wrong inside a loop the lanes leave apart and, in a group of
    /// several waves, inside a branch in a branch.
    split: bool,
}

impl Rng {
    fn next(&mut self) -> u32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    fn of(&mut self, set: &[u32]) -> u32 {
        set[self.below(set.len() as u32) as usize]
    }

    /// A VGPR to read: the thread index or a data register.
    fn vector(&mut self) -> u32 {
        self.of(&[0, 3, 4, 5, 6])
    }

    /// An SGPR to read: a root constant, the last reduction or a scalar; in the loop
    /// (`looped`) its round too.
    fn scalar(&mut self, looped: bool) -> u32 {
        self.of(&[0, 1, 7, 16, 17, 18, 19, 6][..7 + usize::from(looped)])
    }

    /// A lane select: a scalar (any number; the console takes its low six bits) or a lane.
    fn lane(&mut self, looped: bool) -> Src {
        match self.below(2) {
            0 => Src::S(self.scalar(looped)),
            _ => Src::K(self.below(64)),
        }
    }

    fn number(&mut self, looped: bool) -> Src {
        match self.below(2) {
            0 => Src::S(self.scalar(looped)),
            _ => Src::K(self.below(65)),
        }
    }

    fn any(&mut self, looped: bool) -> Src {
        match self.below(3) {
            0 => Src::V(self.vector()),
            _ => self.number(looped),
        }
    }

    fn compare(&mut self, looped: bool) -> Op {
        Op::Cmp(0xC1 + self.below(6), self.any(looped), self.vector())
    }

    /// `n` operations inside `depth` branches; `looped`: inside the loop; `all`: every lane
    /// is in EXEC there.
    fn block(&mut self, n: u32, depth: usize, looped: bool, all: bool) -> Vec<Op> {
        (0..n).map(|_| self.op(depth, looped, all)).collect()
    }

    fn op(&mut self, depth: usize, looped: bool, all: bool) -> Op {
        loop {
            let nested = 1 + self.below(4);
            return match self.below(if self.masks { 26 } else { 22 }) {
                0..=2 => {
                    let op = self.of(&[0x25, 0x26, 0x1B, 0x1C, 0x1D, 0x13, 0x14]);
                    Op::Valu(op, self.of(&DATA), self.any(looped), self.vector())
                }
                3 => {
                    let (op, by) = (self.of(&[0x1A, 0x16]), Src::K(self.below(9)));
                    Op::Valu(op, self.of(&DATA), by, self.vector())
                }
                4 => Op::Mul(self.of(&DATA), self.vector(), self.vector()),
                5..=7 => self.compare(looped),
                8 => Op::Select(self.of(&DATA), self.vector(), self.vector()),
                9 => Op::Count(self.of(&SCALARS)),
                10 => Op::First(self.of(&SCALARS)),
                11 => Op::Rank(self.of(&DATA), self.vector()),
                12 => Op::FirstLane(self.of(&SCALARS), self.vector()),
                13 => {
                    let lane = self.lane(looped);
                    Op::ReadLane(self.of(&SCALARS), self.vector(), lane)
                }
                14 if all || !self.split => {
                    let lane = self.lane(looped);
                    Op::WriteLane(self.of(&DATA), self.scalar(looped), lane)
                }
                15 | 16 => Op::Reduce(self.of(&REDUCTIONS), self.vector()),
                17 => {
                    let op = self.of(&[0x00, 0x01, 0x0E, 0x10, 0x12, 0x07, 0x09]);
                    let (a, b) = (self.number(looped), self.number(looped));
                    Op::Salu(op, self.of(&SCALARS), a, b)
                }
                18 if depth < SAVED.len() => Op::If(self.block(nested, depth + 1, looped, false)),
                19 if depth < SAVED.len() => {
                    let op = self.of(&[6, 7, 8, 0x0A]);
                    let (a, b) = (self.number(looped), self.number(looped));
                    Op::IfScalar(op, a, b, self.block(nested, depth + 1, looped, all))
                }
                20 if !looped => Op::Loop(self.block(nested, depth, true, false)),
                21 if !self.split || !looped && depth < 2 => {
                    Op::Prefix(self.of(&DATA), self.vector(), self.below(2) == 0)
                }
                22 => Op::Ballot(self.of(&SCALARS), self.below(2)),
                23 => Op::MaskShift(self.below(2) == 0, self.number(looped)),
                24 => {
                    let op = self.of(&[0x0F, 0x11, 0x13, 0x15]);
                    Op::MaskLogic(op, self.of(&[16, 18]), self.below(64))
                }
                25 => Op::MaskNot,
                _ => continue,
            };
        }
    }
}

/// The scalars `ops` write, and whether they write VCC.
fn written(ops: &[Op], scalars: &mut std::collections::BTreeSet<u32>, vcc: &mut bool) {
    for op in ops {
        match op {
            &Op::Count(d)
            | &Op::First(d)
            | &Op::FirstLane(d, _)
            | &Op::ReadLane(d, ..)
            | &Op::Ballot(d, _)
            | &Op::Salu(_, d, ..) => {
                scalars.insert(d);
            }
            Op::Reduce(..) | Op::Prefix(..) => {
                scalars.insert(7);
            }
            Op::Cmp(..) | Op::MaskShift(..) | Op::MaskLogic(..) | Op::MaskNot => *vcc = true,
            Op::If(body) | Op::IfScalar(.., body) | Op::Loop(body) => written(body, scalars, vcc),
            _ => {}
        }
    }
}

/// What a branch or a loop of the lanes' own ends with where the split form is to keep the
/// program ([`Rng::split`]): the wave's scalars its `body` wrote, and VCC if it wrote that,
/// set again before anything reads them. The console's wave has one value of each, a lane
/// that went its own way (as the split form's lanes may) has its own, and compiled code
/// keeps per lane what it reads behind them.
fn again(body: &[Op]) -> Vec<Op> {
    let (mut scalars, mut vcc) = (std::collections::BTreeSet::new(), false);
    written(body, &mut scalars, &mut vcc);
    let n = body.len() as u32;
    let set = |d: u32| Op::Salu(0x10, d, Src::K((7 * d + 3 * n) % 65), Src::K(0));
    let mut ops: Vec<Op> = scalars.into_iter().map(set).collect();
    if vcc {
        ops.push(Op::Cmp(0xC5, Src::K(n % 4), TRIP)); // v_cmp_ne_u32 vcc, n % 4, v9
    }
    ops
}

#[derive(Clone, Copy, Debug)]
enum Src {
    V(u32),
    S(u32),
    /// An inline constant, 0 to 64.
    K(u32),
}

#[derive(Clone, Debug)]
enum Op {
    /// VOP2 `op vD, src0, vB`, in the lanes of EXEC.
    Valu(u32, u32, Src, u32),
    /// `v_mul_lo_u32 vD, vA, vB`.
    Mul(u32, u32, u32),
    /// VOPC `op vcc, src0, vB`: the lanes of EXEC the relation holds in.
    Cmp(u32, Src, u32),
    /// `v_cndmask_b32 vD, vA, vB`: vB where VCC has the lane.
    Select(u32, u32, u32),
    /// `s_bcnt1_i32_b64 sD, vcc`.
    Count(u32),
    /// `s_ff1_i32_b64 sD, vcc`.
    First(u32),
    /// `v_mbcnt_lo_u32_b32 vD, vcc_lo, vA` and `v_mbcnt_hi_u32_b32 vD, vcc_hi, vD`.
    Rank(u32, u32),
    /// `v_readfirstlane_b32 sD, vA`.
    FirstLane(u32, u32),
    /// `v_readlane_b32 sD, vA, lane`.
    ReadLane(u32, u32, Src),
    /// `v_writelane_b32 vD, sA, lane`.
    WriteLane(u32, u32, Src),
    /// The wave's reduction of vA by a VOP2 opcode, into s7 (the compiler's DPP tree).
    Reduce(u32, u32),
    /// The wave's prefix sums of vA over the lanes of EXEC into vD, the lane's own term in
    /// (inclusive) or not ([`super::lane_tests::prefix_sums_of_v7`]); s7 is 0 behind it.
    Prefix(u32, u32, bool),
    /// `s_mov_b32 sD, vcc_lo` (0) or `vcc_hi` (1): a dword of the ballot as a number.
    Ballot(u32, u32),
    /// `s_lshl_b64 vcc, vcc, src1` (up) or `s_lshr_b64`: the ballot moved by lanes.
    MaskShift(bool, Src),
    /// `s_lshl_b64 s[26:27], s[P:P+1], by` and SOP2 `op vcc, vcc, s[26:27]`: AND, OR, XOR or
    /// AND-NOT with the number of two scalars, moved up. (Through one 64-bit instruction: a
    /// lane takes its bit of a number from the two dwords one instruction wrote. Of dwords
    /// written apart the lanes of the upper half take the low one's, in either form:
    /// `structure.rs`'s shortcut in `mask`.)
    MaskLogic(u32, u32, u32),
    /// `s_not_b64 vcc, vcc`.
    MaskNot,
    /// SOP2 `op sD, src0, src1`.
    Salu(u32, u32, Src, Src),
    /// `if (VCC) { .. }`, each lane's.
    If(Vec<Op>),
    /// `if (src0 <SOPC op> src1) { .. }`, the wave's.
    IfScalar(u32, Src, Src, Vec<Op>),
    /// A loop lane t goes round `TRIP + 1` times, the round in s6.
    Loop(Vec<Op>),
}

fn code(src: Src) -> u32 {
    match src {
        Src::V(n) => v(n),
        Src::S(n) => n,
        Src::K(n) => k(n),
    }
}

/// [`crate::emit::wave::WAVE_OR_V7_TO_S7`] for another operation, with its identity in the
/// lanes outside EXEC (-1 for AND and the minimum).
fn reduction(op: u32) -> impl Iterator<Item = u32> {
    let identity = if matches!(op, 0x1B | 0x13) { 193 } else { k(0) };
    let tree = crate::emit::wave::WAVE_OR_V7_TO_S7.iter().enumerate();
    tree.map(move |(n, &w)| match n {
        2 => w & !0x1FF | identity, // v_cndmask_b32 v1, <identity>, v7, s[4:5]
        _ if w >> 25 == 0x1C => w & 0x01FF_FFFF | op << 25,
        _ => w,
    })
}

/// The operand of lane select `lane`. The console takes the low six bits of a scalar's number;
/// where the split form is to keep the program (`split`, [`Rng::split`]), which takes the
/// number as it is, the code takes those bits first.
fn lane_select(lane: Src, split: bool, w: &mut Vec<u32>) -> u32 {
    match lane {
        Src::S(n) if split => {
            w.push(sop2(0x0E, LANE, n, k(63))); // s_and_b32 s24, sN, 63
            LANE
        }
        lane => code(lane),
    }
}

/// `ops` as code, inside `depth` branches; `split`: [`Rng::split`].
fn encode(ops: &[Op], depth: usize, split: bool, w: &mut Vec<u32>) {
    for op in ops {
        match op {
            &Op::Valu(op, d, a, b) => w.push(vop2(op, d, code(a), b)),
            &Op::Mul(d, a, b) => w.extend(vop3(0x169, d, v(a), v(b))),
            &Op::Cmp(op, a, b) => w.push(vopc(op, code(a), b)),
            &Op::Select(d, a, b) => w.push(vop2(0x01, d, v(a), b)),
            &Op::Count(d) => w.push(sop1(0x10, d, VCC)),
            &Op::First(d) => w.push(sop1(0x14, d, VCC)),
            &Op::Rank(d, a) => {
                w.extend(vop3(0x365, d, VCC, v(a)));
                w.extend(vop3(0x366, d, VCC + 1, v(d)));
            }
            &Op::FirstLane(d, a) => w.push(vop1(0x02, d, v(a))),
            &Op::ReadLane(d, a, lane) => {
                let lane = lane_select(lane, split, w);
                w.extend(vop3(0x360, d, v(a), lane));
            }
            &Op::WriteLane(d, a, lane) => {
                let lane = lane_select(lane, split, w);
                w.extend(vop3(0x361, d, a, lane));
            }
            &Op::Reduce(op, a) => {
                w.push(vop1(0x01, 7, v(a))); // v_mov_b32 v7, vA
                w.extend(reduction(op));
            }
            &Op::Prefix(d, a, inclusive) => {
                w.push(vop1(0x01, 7, v(a))); // v_mov_b32 v7, vA
                w.extend(super::lane_tests::prefix_sums_of_v7());
                w.extend([
                    sop1(0x03, 7, k(0)), // s_mov_b32 s7, 0: the section's scratch a number again
                    vop1(0x01, d, v(if inclusive { 1 } else { 2 })), // v_mov_b32 vD, v1 or v2
                ]);
            }
            &Op::Ballot(d, half) => w.push(sop1(0x03, d, VCC + half)),
            &Op::MaskShift(up, by) => {
                w.push(sop2(if up { 0x1F } else { 0x21 }, VCC, VCC, code(by)));
            }
            &Op::MaskLogic(op, pair, by) => w.extend([
                sop2(0x1F, PAIR, pair, k(by)), // s_lshl_b64 s[26:27], s[P:P+1], by
                sop2(op, VCC, VCC, PAIR),
            ]),
            Op::MaskNot => w.push(sop1(0x08, VCC, VCC)),
            &Op::Salu(op, d, a, b) => w.push(sop2(op, d, code(a), code(b))),
            Op::If(body) => {
                w.push(sop1(0x24, SAVED[depth], VCC)); // s_and_saveexec_b64 saved, vcc
                let skip = w.len();
                w.push(0);
                encode(body, depth + 1, split, w);
                w[skip] = sopp(0x08, (w.len() - skip - 1) as i16); // s_cbranch_execz
                w.push(sop1(0x04, EXEC, SAVED[depth])); // s_mov_b64 exec, saved
                if split {
                    encode(&again(body), depth, split, w);
                }
            }
            Op::IfScalar(op, a, b, body) => {
                w.push(0xBF00_0000 | *op << 16 | code(*b) << 8 | code(*a)); // s_cmp_<op>_u32
                let skip = w.len();
                w.push(0);
                encode(body, depth + 1, split, w);
                w[skip] = sopp(0x04, (w.len() - skip - 1) as i16); // s_cbranch_scc0
            }
            // (the compiler's loop of `after_loop_program`)
            Op::Loop(body) => {
                w.extend([
                    sop1(0x03, 6, k(0)),  // s_mov_b32 s6, 0: the round
                    sop1(0x04, 2, EXEC),  // s_mov_b64 s[2:3], exec
                    sop1(0x04, 12, EXEC), // s_mov_b64 s[12:13], exec: the lanes still going round
                    sop1(0x04, 14, EXEC), // s_mov_b64 s[14:15], exec
                ]);
                let top = w.len();
                w.push(sop2(0x0F, EXEC, 14, 12)); // s_and_b64 exec, s[14:15], s[12:13]
                encode(body, depth, split, w);
                w.extend([
                    sop1(0x04, EXEC, 14),   // s_mov_b64 exec, s[14:15]
                    sop2(0x02, 6, 6, k(1)), // s_add_i32 s6, s6, 1
                ]);
                w.extend(vop3(0xC4, 14, 6, v(TRIP))); // v_cmp_gt_u32 s[14:15], s6, v9: done
                w.extend([
                    sop1(0x24, 14, 14),       // s_and_saveexec_b64 s[14:15], s[14:15]
                    sop2(0x15, 12, 12, EXEC), // s_andn2_b64 s[12:13], s[12:13], exec
                ]);
                w.push(sopp(0x05, -((w.len() + 1 - top) as i16))); // s_cbranch_scc1 loop
                w.push(sop1(0x04, EXEC, 2)); // s_mov_b64 exec, s[2:3]
                if split {
                    encode(&again(body), depth, split, w);
                }
            }
        }
    }
}

/// The program of `ops`: every register they read set first; at the end each thread stores
/// its four data registers, with the scalars added in. `split`: [`Rng::split`].
fn words(ops: &[Op], split: bool) -> Vec<u32> {
    let mut w = vec![
        vop2(0x25, 3, 0, 0),    // v_add_nc_u32 v3, s0, v0
        vop2(0x1D, 4, 1, 0),    // v_xor_b32 v4, s1, v0
        vop2(0x1A, 5, k(5), 0), // v_lshlrev_b32 v5, 5, v0
        vop2(0x25, 5, v(3), 5), // v_add_nc_u32 v5, v3, v5
    ];
    w.extend(vop3(0x169, 6, v(0), v(0))); // v_mul_lo_u32 v6, v0, v0
    w.extend([
        vop2(0x1D, TRIP, 1, 0),       // v_xor_b32 v9, s1, v0
        vop2(0x1B, TRIP, k(3), TRIP), // v_and_b32 v9, 3, v9
        sop2(0x0E, 16, 0, k(63)),     // s_and_b32 s16, s0, 63
        sop1(0x03, 17, 1),            // s_mov_b32 s17, s1
        sop1(0x03, 18, k(5)),         // s_mov_b32 s18, 5
        sop1(0x03, 19, k(0)),         // s_mov_b32 s19, 0
        sop1(0x03, 6, k(0)),          // s_mov_b32 s6, 0
        sop1(0x03, 7, k(0)),          // s_mov_b32 s7, 0
        vopc(0xC4, k(32), 0),         // v_cmp_gt_u32 vcc, 32, v0
    ]);
    encode(ops, 0, split, &mut w);
    w.extend([
        vop2(0x25, 3, 16, 3), // v_add_nc_u32 v3, s16, v3
        vop2(0x1D, 4, 17, 4), // v_xor_b32 v4, s17, v4
        vop2(0x25, 5, 18, 5), // v_add_nc_u32 v5, s18, v5
        vop2(0x1D, 6, 19, 6), // v_xor_b32 v6, s19, v6
        vop2(0x25, 5, 7, 5),  // v_add_nc_u32 v5, s7, v5
    ]);
    w.extend(stores(DATA));
    w
}

fn lanes(mask: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |l| mask >> l & 1 != 0)
}

fn valu(op: u32, a: u32, b: u32) -> u32 {
    match op {
        0x25 => a.wrapping_add(b),
        0x26 => a.wrapping_sub(b),
        0x1B => a & b,
        0x1C => a | b,
        0x1D => a ^ b,
        0x13 => a.min(b),
        0x14 => a.max(b),
        0x1A => b << (a & 31),
        0x16 => b >> (a & 31),
        _ => unreachable!(),
    }
}

/// The console's wave of 64 lanes.
struct Wave {
    v: [[u32; 64]; 16],
    s: [u32; 128],
    vcc: u64,
    exec: u64,
    /// [`Rng::split`].
    split: bool,
}

impl Wave {
    fn src(&self, src: Src, lane: usize) -> u32 {
        match src {
            Src::V(n) => self.v[n as usize][lane],
            Src::S(n) => self.s[n as usize],
            Src::K(n) => n,
        }
    }

    fn run(&mut self, ops: &[Op]) {
        for op in ops {
            let exec = self.exec;
            match op {
                &Op::Valu(op, d, a, b) => {
                    for l in lanes(exec) {
                        self.v[d as usize][l] = valu(op, self.src(a, l), self.v[b as usize][l]);
                    }
                }
                &Op::Mul(d, a, b) => {
                    for l in lanes(exec) {
                        self.v[d as usize][l] =
                            self.v[a as usize][l].wrapping_mul(self.v[b as usize][l]);
                    }
                }
                &Op::Cmp(op, a, b) => {
                    let holds = |l: &usize| {
                        let (a, b) = (self.src(a, *l), self.v[b as usize][*l]);
                        match op {
                            0xC1 => a < b,
                            0xC2 => a == b,
                            0xC3 => a <= b,
                            0xC4 => a > b,
                            0xC5 => a != b,
                            _ => a >= b,
                        }
                    };
                    // (a lane outside EXEC has no bit)
                    self.vcc = lanes(exec).filter(holds).fold(0, |m, l| m | 1 << l);
                }
                &Op::Select(d, a, b) => {
                    for l in lanes(exec) {
                        let from = if self.vcc >> l & 1 != 0 { b } else { a };
                        self.v[d as usize][l] = self.v[from as usize][l];
                    }
                }
                &Op::Count(d) => self.s[d as usize] = self.vcc.count_ones(),
                // (-1 without a lane)
                &Op::First(d) => {
                    self.s[d as usize] = match self.vcc {
                        0 => u32::MAX,
                        m => m.trailing_zeros(),
                    }
                }
                &Op::Rank(d, a) => {
                    for l in lanes(exec) {
                        let below = (self.vcc & ((1 << l) - 1)).count_ones();
                        self.v[d as usize][l] = self.v[a as usize][l].wrapping_add(below);
                    }
                }
                // (lane 0 without a lane in EXEC)
                &Op::FirstLane(d, a) => {
                    self.s[d as usize] = self.v[a as usize][lanes(exec).next().unwrap_or(0)]
                }
                // (any lane of the 64, in EXEC or not, for both)
                &Op::ReadLane(d, a, lane) => {
                    self.s[d as usize] = self.v[a as usize][(self.src(lane, 0) & 63) as usize]
                }
                &Op::WriteLane(d, a, lane) => {
                    self.v[d as usize][(self.src(lane, 0) & 63) as usize] = self.s[a as usize]
                }
                &Op::Reduce(op, a) => {
                    let identity = if matches!(op, 0x1B | 0x13) {
                        u32::MAX
                    } else {
                        0
                    };
                    let over = lanes(exec).map(|l| self.v[a as usize][l]);
                    self.s[7] = over.fold(identity, |r, x| valu(op, r, x));
                }
                &Op::Prefix(d, a, inclusive) => {
                    let mut sum = 0u32;
                    for l in lanes(exec) {
                        let before = sum;
                        sum = sum.wrapping_add(self.v[a as usize][l]);
                        self.v[d as usize][l] = if inclusive { sum } else { before };
                    }
                    self.s[7] = 0;
                }
                &Op::Ballot(d, half) => self.s[d as usize] = (self.vcc >> (32 * half)) as u32,
                // (the low six bits of the count)
                &Op::MaskShift(up, by) => {
                    let by = self.src(by, 0) & 63;
                    self.vcc = if up { self.vcc << by } else { self.vcc >> by };
                }
                &Op::MaskLogic(op, pair, by) => {
                    let pair = pair as usize;
                    let m = (u64::from(self.s[pair + 1]) << 32 | u64::from(self.s[pair])) << by;
                    self.vcc = match op {
                        0x0F => self.vcc & m,
                        0x11 => self.vcc | m,
                        0x13 => self.vcc ^ m,
                        _ => self.vcc & !m,
                    };
                }
                Op::MaskNot => self.vcc = !self.vcc,
                &Op::Salu(op, d, a, b) => {
                    let (a, b) = (self.src(a, 0), self.src(b, 0));
                    self.s[d as usize] = match op {
                        0x00 => a.wrapping_add(b),
                        0x01 => a.wrapping_sub(b),
                        0x0E => a & b,
                        0x10 => a | b,
                        0x12 => a ^ b,
                        0x07 => a.min(b),
                        _ => a.max(b),
                    };
                }
                // (the wave skips the body when no lane is left for it)
                Op::If(body) => {
                    self.exec &= self.vcc;
                    if self.exec != 0 {
                        self.run(body);
                    }
                    self.exec = exec;
                    if self.split {
                        self.run(&again(body));
                    }
                }
                Op::IfScalar(op, a, b, body) => {
                    let (a, b) = (self.src(*a, 0), self.src(*b, 0));
                    let holds = match *op {
                        6 => a == b,
                        7 => a != b,
                        8 => a > b,
                        _ => a < b,
                    };
                    if holds {
                        self.run(body);
                    }
                }
                // (a lane goes round while the round is not past its last one; the wave
                // goes round while a lane does)
                Op::Loop(body) => {
                    let mut going = exec;
                    self.s[6] = 0;
                    while going != 0 {
                        self.exec = going;
                        self.run(body);
                        self.s[6] += 1;
                        let round = self.s[6];
                        going &= !lanes(exec)
                            .filter(|&l| round > self.v[TRIP as usize][l])
                            .fold(0, |m, l| m | 1 << l);
                    }
                    self.exec = exec;
                    if self.split {
                        self.run(&again(body));
                    }
                }
            }
        }
    }
}

/// What the console's lanes store (four dwords a lane) after [`words`] of `ops`: each wave of
/// the group's `threads` by itself. `split`: [`Rng::split`].
fn console(ops: &[Op], [s0, s1]: [u32; 2], threads: u32, split: bool) -> Vec<u32> {
    let wave = |first: u32| {
        let mut w = Wave {
            v: [[0; 64]; 16],
            s: [0; 128],
            vcc: 0,
            exec: u64::MAX,
            split,
        };
        (w.s[0], w.s[1], w.s[16], w.s[17], w.s[18]) = (s0, s1, s0 & 63, s1, 5);
        for l in 0..64 {
            let t = first + l as u32;
            w.v[0][l] = t;
            w.v[3][l] = s0.wrapping_add(t);
            w.v[4][l] = s1 ^ t;
            w.v[5][l] = (t << 5).wrapping_add(w.v[3][l]);
            w.v[6][l] = t * t;
            w.v[TRIP as usize][l] = (s1 ^ t) & 3;
            w.vcc |= u64::from(32 > t) << l;
        }
        w.run(ops);
        (0..64).flat_map(move |l| {
            [
                w.v[3][l].wrapping_add(w.s[16]),
                w.v[4][l] ^ w.s[17],
                w.v[5][l].wrapping_add(w.s[18]).wrapping_add(w.s[7]),
                w.v[6][l] ^ w.s[19],
            ]
        })
    };
    (0..threads).step_by(64).flat_map(wave).collect()
}

/// `ops` with one operation less, each way there is: an operation gone, or one of a branch's
/// or a loop's body.
fn smaller(ops: &[Op]) -> Vec<Vec<Op>> {
    let mut out = Vec::new();
    for i in 0..ops.len() {
        out.push([&ops[..i], &ops[i + 1..]].concat());
        if let Op::If(body) | Op::IfScalar(.., body) | Op::Loop(body) = &ops[i] {
            for less in smaller(body) {
                let mut with = ops.to_vec();
                let (Op::If(b) | Op::IfScalar(.., b) | Op::Loop(b)) = &mut with[i] else {
                    unreachable!()
                };
                *b = less;
                out.push(with);
            }
        }
    }
    out
}

/// The devices and the validator of a run.
struct Run {
    hosts: Vec<(&'static str, Host)>,
    validator: Option<validator::Validator>,
}

impl Run {
    /// The program of `ops` in a group of `threads`, in the paired form and, when `split`
    /// ([`Rng::split`]), in the split form too. Ok: why the split form did not translate it
    /// (refused, or still in need of waves of 64 lanes), None when that form stored the
    /// console's dwords or was not asked. An error: the paired form not taking the program (it
    /// takes every program of these operations), or the first thing a form stores that the
    /// console does not.
    fn forms(
        &mut self,
        ops: &[Op],
        cases: &[[u32; 2]],
        threads: u32,
        split: bool,
    ) -> Result<Option<String>, String> {
        let native = program(&words(ops, split), threads, false);
        let mut refused = None;
        for (form, result, group) in super::differential_tests::forms(&native, split) {
            let shader = match result {
                // (None: nothing in it needs a wave of one size)
                Ok((shader, Some(32) | None)) => shader,
                Ok(_) if form == "split" => {
                    refused = Some("waves of 64 lanes".to_string());
                    continue;
                }
                Err(e) if form == "split" => {
                    refused = Some(e.to_string());
                    continue;
                }
                Ok(_) => return Err(format!("the {form} form still needs waves of 64 lanes")),
                Err(e) => return Err(format!("the {form} form refuses the program: {e}")),
            };
            if host_threads(&shader) != group {
                return Err(format!(
                    "the {form} form's host group is not of {group} threads"
                ));
            }
            if let Some(v) = &mut self.validator {
                v.validate(&mut shader.dxil.clone())
                    .map_err(|e| format!("the {form} form: DXIL validation failed: {e:?}"))?;
            }
            for (device, host) in &self.hosts {
                let outs = match on_host_each(device, host, &shader, cases, 4 * threads, [1, 1, 1])
                {
                    Ok(outs) => outs,
                    Err(e) if *device == "hardware" => {
                        return Err(format!("the card does not take the {form} form: {e}"));
                    }
                    Err(_) => continue,
                };
                for (case, got) in cases.iter().zip(&outs) {
                    let want = console(ops, *case, threads, split);
                    if let Some(at) = got.iter().zip(&want).position(|(a, b)| a != b) {
                        return Err(format!(
                            "the {form} form on {device}, s0 {:#x}, s1 {:#x}: thread {} dword {} \
                             is {:#x}, the console's {:#x}",
                            case[0],
                            case[1],
                            at / 4,
                            at % 4,
                            got[at],
                            want[at]
                        ));
                    }
                }
            }
        }
        Ok(refused)
    }
}

/// The suite's programs are the first of a sweep, which is this with `PROGRAMS` raised (300
/// take three minutes on an RTX 3090). A program that goes wrong is given again with every
/// operation left out that it goes wrong without.
#[test]
fn random_cross_half_programs_store_the_console_waves_dwords() {
    const PROGRAMS: u64 = 36;
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut run = Run {
        hosts: wave32_hosts(),
        validator: validator::Validator::load(validator::Validator::default_path().as_deref()).ok(),
    };
    let (mut asked, mut stored) = (0u32, 0u32);
    let mut refused = std::collections::BTreeMap::<String, u32>::new();
    for n in 0..PROGRAMS {
        let mut rng = Rng {
            state: 0x9E37_79B9_7F4A_7C15 ^ (n + 1).wrapping_mul(0xD1B5_4A32_D192_ED03),
            masks: n % 3 == 2,
            split: n % 2 == 0,
        };
        // (one console wave, two, and for the paired form alone up to a full group's 16)
        let threads = match n % 4 {
            0 | 1 => 64,
            2 => 128,
            _ => [128, 256, 512, 1024][(n / 4 % 4) as usize],
        };
        let split = rng.split;
        let mut ops = rng.block(10, 0, false, true);
        let cases = [0; 3].map(|_| [rng.below(97), rng.next()]);
        match run.forms(&ops, &cases, threads, split) {
            Ok(why) => {
                asked += u32::from(split);
                match why {
                    Some(why) => *refused.entry(why).or_default() += 1,
                    None => stored += u32::from(split),
                }
            }
            Err(first) => {
                // (the same with operations left out, while a form still goes wrong)
                let mut last = first.clone();
                'less: loop {
                    for less in smaller(&ops) {
                        if let Err(e) = run.forms(&less, &cases, threads, split) {
                            (ops, last) = (less, e);
                            continue 'less;
                        }
                    }
                    break;
                }
                panic!(
                    "program {n}, {threads} threads, split {split}: {first}\nwith operations \
                     left out: {last}\n{ops:?}"
                );
            }
        }
    }
    let devices: Vec<&str> = run.hosts.iter().map(|h| h.0).collect();
    eprintln!(
        "{PROGRAMS} programs store the console wave's dwords in the paired form on {devices:?}; \
         {stored} of the {asked} asked of the split form too, which refused: {refused:#?}"
    );
}

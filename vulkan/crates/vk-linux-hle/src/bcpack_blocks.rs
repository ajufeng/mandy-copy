//! BC1, BC3, BC4, BC5, BC6H, and BC7 block reconstruction & bitstream packing for
//! [`crate::bcpack`] (100% safe Rust, zero `unsafe`).

use std::thread;

use crate::bcpack::{Bc6Ep, Bc6Ix, Bc7Ep, Bc7Ix, BcPackError, BcPackTables, HISTORY, Plain};

/// Minimum block count above which bit-packing fans out across parallel worker chunks.
const PARALLEL_PACK_THRESHOLD: usize = 512;

fn parallel_worker_count(blocks: usize) -> usize {
    if blocks < PARALLEL_PACK_THRESHOLD {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get().clamp(2, 4))
        .unwrap_or(2)
}

fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let interleave = |a: u8, b: u8| {
        let spread = |v: u8| (0..4).fold(0, |acc, k| acc | (v >> k & 1) << (2 * k));
        spread(a) | spread(b) << 1
    };
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

fn pick<'a, T>(i: usize, r: usize, history: &'a [T], dict: &'a [T], zero: &'a T) -> &'a T {
    match r {
        0 => zero,
        r if r <= i => &history[(i - r) % HISTORY],
        r => &dict[r - i - 1],
    }
}

fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

pub(crate) struct Widths {
    ep: [u8; 8],
    ix: [u8; 32],
    paired: bool,
}

const fn widths(ep: [u8; 8], ix3: usize, ix2: usize, paired: bool) -> Widths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    Widths { ep, ix, paired }
}

pub(crate) const BC1: Widths = widths([5, 6, 5, 5, 6, 5, 0, 0], 0, 16, false);
pub(crate) const BC3: Widths = widths([5, 6, 5, 5, 6, 5, 8, 8], 16, 16, true);
pub(crate) const BC4: Widths = widths([8, 8, 0, 0, 0, 0, 0, 0], 16, 0, false);
pub(crate) const BC5: Widths = widths([8, 8, 8, 8, 0, 0, 0, 0], 32, 0, true);

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_plain(
    records: &[u8],
    stride: usize,
    out: &mut [u8],
    block_bytes: usize,
    dict: &[Plain],
    w: &Widths,
    residual: impl Fn(&[u8]) -> Plain,
    pack: fn(&Plain, &mut [u8]),
) -> Result<(), BcPackError> {
    let blocks = out.len() / block_bytes;
    let workers = parallel_worker_count(blocks);
    let mut history = vec![Plain::default(); HISTORY];
    let zero = Plain::default();
    if workers <= 1 {
        for (i, (s, block)) in records
            .chunks_exact(stride)
            .zip(out.chunks_exact_mut(block_bytes))
            .enumerate()
        {
            let (ep_ref, ix_ref) = references(s, w.paired);
            let ep_r = &pick(i, ep_ref, &history, dict, &zero).ep;
            let ix_r = &pick(i, ix_ref, &history, dict, &zero).ix;
            let mut v = residual(s);
            for ((v, r), bits) in v.ep.iter_mut().zip(ep_r).zip(w.ep) {
                *v = v.wrapping_add(*r) & ((1u16 << bits) - 1) as u8;
            }
            for ((v, r), bits) in v.ix.iter_mut().zip(ix_r).zip(w.ix) {
                *v = v.wrapping_add(*r) & ((1u8 << bits) - 1);
            }
            history[i % HISTORY] = v;
            pack(&v, block);
        }
        return Ok(());
    }

    let mut resolved = Vec::with_capacity(blocks);
    for (i, s) in records.chunks_exact(stride).take(blocks).enumerate() {
        let (ep_ref, ix_ref) = references(s, w.paired);
        let ep_r = &pick(i, ep_ref, &history, dict, &zero).ep;
        let ix_r = &pick(i, ix_ref, &history, dict, &zero).ix;
        let mut v = residual(s);
        for ((v, r), bits) in v.ep.iter_mut().zip(ep_r).zip(w.ep) {
            *v = v.wrapping_add(*r) & ((1u16 << bits) - 1) as u8;
        }
        for ((v, r), bits) in v.ix.iter_mut().zip(ix_r).zip(w.ix) {
            *v = v.wrapping_add(*r) & ((1u8 << bits) - 1);
        }
        history[i % HISTORY] = v;
        resolved.push(v);
    }

    let chunk_blocks = blocks.div_ceil(workers);
    thread::scope(|scope| {
        for (res_chunk, out_chunk) in resolved
            .chunks(chunk_blocks)
            .zip(out.chunks_mut(chunk_blocks * block_bytes))
        {
            scope.spawn(move || {
                for (v, blk) in res_chunk.iter().zip(out_chunk.chunks_exact_mut(block_bytes)) {
                    pack(v, blk);
                }
            });
        }
    });
    Ok(())
}

fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, p) in [0, 1, 4, 5].into_iter().enumerate() {
            ix[base + p] = v >> (2 * k) & 3;
        }
    }
}

fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = v >> 4 & 7;
    }
}

pub(crate) fn bc1_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for (k, bits) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
        v.ep[k] = zz(s[2 + k], bits);
    }
    quads(&t.rank1, &s[8..12], &mut v.ix);
    v
}

pub(crate) fn bc3_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain {
        ep: [
            zz(s[14], 5), zz(s[16], 6), zz(s[18], 5), zz(s[15], 5),
            zz(s[17], 6), zz(s[19], 5), zz(s[4], 8), zz(s[5], 8),
        ],
        ..Default::default()
    };
    pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
    quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
    v
}

pub(crate) fn bc4_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    v.ep[..2].copy_from_slice(&[zz(s[2], 8), zz(s[3], 8)]);
    pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
    v
}

pub(crate) fn bc5_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for k in 0..4 {
        v.ep[k] = zz(s[4 + k], 8);
    }
    pairs(&t.rank5, &s[8..24], &mut v.ix);
    v
}

const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let bits = (0..16).fold(0, |acc, p| acc | BC1_CODE[usize::from(ix[p] & 3)] << (2 * p));
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let bits = (0..16).fold(0u64, |acc, p| {
        acc | BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p)
    });
    let v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn bc1_pack(v: &Plain, out: &mut [u8]) { bc1_color(&v.ep, &v.ix, out); }
pub(crate) fn bc3_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut out[..8]);
    bc1_color(&v.ep, &v.ix[16..], &mut out[8..]);
}
pub(crate) fn bc4_pack(v: &Plain, out: &mut [u8]) { bc4_alpha(v.ep[0], v.ep[1], &v.ix, out); }
pub(crate) fn bc5_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut out[..8]);
    bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut out[8..]);
}

fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> (2 * k) & 1) << k);
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)), z(half(b >> 1)));
    if odd_first { [odd, even] } else { [even, odd] }
}

fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| if b == 0 || b > 16 { 0 } else { (v as u16) << (16 - b) };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0], [6, 6, 6, 0], [5, 5, 5, 0], [7, 7, 7, 0],
    [5, 5, 5, 6], [7, 7, 7, 8], [7, 7, 7, 7], [5, 5, 5, 5],
];
const BC7_INDEX: [[u8; 2]; 8] = [[3, 0], [3, 0], [2, 0], [2, 0], [3, 2], [2, 2], [4, 0], [2, 0]];

fn bc7_pbits(mode: u16) -> bool { matches!(mode, 0 | 1 | 3 | 6 | 7) }

fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if bc7_pbits(mode) {
        p[0] += 1;
    }
    p
}

pub(crate) fn decode_bc7(
    records: &[u8],
    stride: usize,
    out: &mut [u8],
    t: &BcPackTables,
) -> Result<(), BcPackError> {
    let blocks = out.len() / 16;
    let workers = parallel_worker_count(blocks);
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    let mut resolved = if workers > 1 {
        Vec::with_capacity(blocks)
    } else {
        Vec::new()
    };
    let mut out_iter = out.as_chunks_mut::<16>().0.iter_mut();
    for (i, s) in records.chunks_exact(stride).take(blocks).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(BcPackError("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [s[12], s[13], s[14], s[15], s[16], s[17], or0(s[18]), or0(s[19])],
            [s[20], s[21], if3(s[10]), if3(s[11]), if3(s[18]), if3(s[19]), 0, 0],
        ];
        let r = &pick(i, ep_ref, &history, &t.bc7, &zero).0;
        let mut ep = Bc7Ep { ctrl, ..Default::default() };
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 { continue; }
            let mask = 0xffffu16 << (16 - p);
            for (row, st) in stored.iter().enumerate().take(subsets) {
                let v = st[c];
                let residual = (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(residual);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ix_ref, &history, &t.bc7, &zero).1;
        let mut ix = Bc7Ix { bits, ..Default::default() };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 { continue; }
            for (k, o) in offsets.into_iter().enumerate() {
                for (b, &byte) in s[o..o + 2].iter().enumerate() {
                    for (h, &v) in nibbles(byte, k < 3).iter().enumerate() {
                        let p = 4 * k + 2 * b + h;
                        ix.ix[set][p] = add_index(v, bits[set], rx.ix[set][p], rx.bits[set]);
                    }
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        if workers <= 1 {
            if let Some(block) = out_iter.next() {
                bc7_pack(&ep, &ix, prec, block);
            }
        } else {
            resolved.push((ep, ix, prec));
        }
    }
    if workers > 1 {
        let chunk_blocks = blocks.div_ceil(workers);
        thread::scope(|scope| {
            for (res_chunk, out_chunk) in resolved
                .chunks(chunk_blocks)
                .zip(out.chunks_mut(chunk_blocks * 16))
            {
                scope.spawn(move || {
                    for ((ep, ix, prec), blk) in
                        res_chunk.iter().zip(out_chunk.as_chunks_mut::<16>().0.iter_mut())
                    {
                        bc7_pack(ep, ix, *prec, blk);
                    }
                });
            }
        });
    }
    Ok(())
}

fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & 63);
    let rot = usize::from(ctrl >> 3 & 3);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => { w.put(rot as u64, 2); w.put(u64::from(ctrl >> 5 & 1), 1); }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 { order.swap(3, rot - 1); }
    for ch in order {
        let p = prec[ch];
        if p == 0 { continue; }
        let drop = u32::from(ch == 0 && bc7_pbits(mode));
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    match mode {
        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
        m if bc7_pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
        _ => {}
    }
    let anchors: &[u8] = match subsets {
        2 => &[0, ANCHOR2[part]],
        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
        _ => &[0],
    };
    let mut indices = |set: usize| {
        let bits = ix.bits[set];
        for (p, &v) in ix.ix[set].iter().enumerate() {
            let n = u32::from(bits) - u32::from(anchors.contains(&(p as u8)));
            w.put(u64::from(v as u16), n);
        }
    };
    match mode {
        4 => { indices(1); indices(0); }
        5 => { indices(0); indices(1); }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4], [10, 5, 5, 5], [7, 6, 6, 6], [11, 5, 4, 4], [11, 4, 5, 4], [11, 4, 4, 5],
    [9, 5, 5, 5], [8, 6, 5, 5], [8, 5, 6, 5], [8, 5, 5, 6], [6, 6, 6, 6],
    [10, 10, 10, 10], [11, 9, 9, 9], [12, 8, 8, 8], [16, 4, 4, 4],
];
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0), (0, 2), (1, 2), (2, 5), (6, 5), (10, 5), (14, 5), (18, 5),
    (22, 5), (26, 5), (30, 5), (3, 5), (7, 5), (11, 5), (15, 5),
];

#[derive(Clone, Copy)]
struct Run { ch: u8, ep: u8, first: u8, len: u8 }
const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run { Run { ch, ep, first, len } }
const R: u8 = 0; const G: u8 = 1; const B: u8 = 2; const D: Run = r(3, 0, 0, 5);

#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[r(G,2,4,1),r(B,2,4,1),r(B,3,4,1),r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,5),r(G,3,4,1),r(G,2,0,4),r(G,1,0,5),r(B,3,0,1),r(G,3,0,4),r(B,1,0,5),r(B,3,1,1),r(B,2,0,4),r(R,2,0,5),r(B,3,2,1),r(R,3,0,5),r(B,3,3,1),D],
    &[r(G,2,5,1),r(G,3,4,1),r(G,3,5,1),r(R,0,0,7),r(B,3,0,1),r(B,3,1,1),r(B,2,4,1),r(G,0,0,7),r(B,2,5,1),r(B,3,2,1),r(G,2,4,1),r(B,0,0,7),r(B,3,3,1),r(B,3,5,1),r(B,3,4,1),r(R,1,0,6),r(G,2,0,4),r(G,1,0,6),r(G,3,0,4),r(B,1,0,6),r(B,2,0,4),r(R,2,0,6),r(R,3,0,6),D],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,5),r(R,0,10,1),r(G,2,0,4),r(G,1,0,4),r(G,0,10,1),r(B,3,0,1),r(G,3,0,4),r(B,1,0,4),r(B,0,10,1),r(B,3,1,1),r(B,2,0,4),r(R,2,0,5),r(B,3,2,1),r(R,3,0,5),r(B,3,3,1),D],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,4),r(R,0,10,1),r(G,3,4,1),r(G,2,0,4),r(G,1,0,5),r(G,0,10,1),r(G,3,0,4),r(B,1,0,4),r(B,0,10,1),r(B,3,1,1),r(B,2,0,4),r(R,2,0,4),r(B,3,0,1),r(B,3,2,1),r(R,3,0,4),r(G,2,4,1),r(B,3,3,1),D],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,4),r(R,0,10,1),r(B,2,4,1),r(G,2,0,4),r(G,1,0,4),r(G,0,10,1),r(B,3,0,1),r(G,3,0,4),r(B,1,0,5),r(B,0,10,1),r(B,2,0,4),r(R,2,0,4),r(B,3,1,1),r(B,3,2,1),r(R,3,0,4),r(B,3,4,1),r(B,3,3,1),D],
    &[r(R,0,0,9),r(B,2,4,1),r(G,0,0,9),r(G,2,4,1),r(B,0,0,9),r(B,3,4,1),r(R,1,0,5),r(G,3,4,1),r(G,2,0,4),r(G,1,0,5),r(B,3,0,1),r(G,3,0,4),r(B,1,0,5),r(B,3,1,1),r(B,2,0,4),r(R,2,0,5),r(B,3,2,1),r(R,3,0,5),r(B,3,3,1),D],
    &[r(R,0,0,8),r(G,3,4,1),r(B,2,4,1),r(G,0,0,8),r(B,3,2,1),r(G,2,4,1),r(B,0,0,8),r(B,3,3,1),r(B,3,4,1),r(R,1,0,6),r(G,2,0,4),r(G,1,0,5),r(B,3,0,1),r(G,3,0,4),r(B,1,0,5),r(B,3,1,1),r(B,2,0,4),r(R,2,0,6),r(R,3,0,6),D],
    &[r(R,0,0,8),r(B,3,0,1),r(B,2,4,1),r(G,0,0,8),r(G,2,5,1),r(G,2,4,1),r(B,0,0,8),r(G,3,5,1),r(B,3,4,1),r(R,1,0,5),r(G,3,4,1),r(G,2,0,4),r(G,1,0,6),r(G,3,0,4),r(B,1,0,5),r(B,3,1,1),r(B,2,0,4),r(R,2,0,5),r(B,3,2,1),r(R,3,0,5),r(B,3,3,1),D],
    &[r(R,0,0,8),r(B,3,1,1),r(B,2,4,1),r(G,0,0,8),r(B,2,5,1),r(G,2,4,1),r(B,0,0,8),r(B,3,5,1),r(B,3,4,1),r(R,1,0,5),r(G,3,4,1),r(G,2,0,4),r(G,1,0,5),r(B,3,0,1),r(G,3,0,4),r(B,1,0,6),r(B,2,0,4),r(R,2,0,5),r(B,3,2,1),r(R,3,0,5),r(B,3,3,1),D],
    &[r(R,0,0,6),r(G,3,4,1),r(B,3,0,1),r(B,3,1,1),r(B,2,4,1),r(G,0,0,6),r(G,2,5,1),r(B,2,5,1),r(B,3,2,1),r(G,2,4,1),r(B,0,0,6),r(G,3,5,1),r(B,3,3,1),r(B,3,5,1),r(B,3,4,1),r(R,1,0,6),r(G,2,0,4),r(G,1,0,6),r(G,3,0,4),r(B,1,0,6),r(B,2,0,4),r(R,2,0,6),r(R,3,0,6),D],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,10),r(G,1,0,10),r(B,1,0,10)],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,9),r(R,0,10,1),r(G,1,0,9),r(G,0,10,1),r(B,1,0,9),r(B,0,10,1)],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,8),r(R,0,10,2),r(G,1,0,8),r(G,0,10,2),r(B,1,0,8),r(B,0,10,2)],
    &[r(R,0,0,10),r(G,0,0,10),r(B,0,0,10),r(R,1,0,4),r(R,0,10,6),r(G,1,0,4),r(G,0,10,6),r(B,1,0,4),r(B,0,10,6)],
];

fn bc6_index_bits(mode: u8) -> u8 { match mode { 1..=10 => 3, 11..=14 => 4, _ => 0 } }

fn bc6_pack(ep: &Bc6Ep, ix: &Bc6Ix, mode: u8, part: u8, out: &mut [u8]) {
    let two = mode < 11;
    let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
    let bits = bc6_index_bits(mode);
    let field = |k: usize, c: usize| {
        let sh = if k == 0 { shift[0] } else { shift[1 + c] };
        u64::from((ep.e[k][c] ^ 0x8000) >> sh)
    };
    let mut w = Bits::default();
    let (code, n) = BC6_CODE[usize::from(mode)];
    w.put(code, n);
    for run in BC6_LAYOUT[usize::from(mode)] {
        if run.ch == 3 {
            w.put(part.into(), 5);
        } else {
            w.put(field(run.ep.into(), run.ch.into()) >> run.first, run.len.into());
        }
    }
    let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
    for (p, &v) in ix.ix.iter().enumerate() {
        let short = p == 0 || p == usize::from(anchor);
        let v = (v as u16).wrapping_add(1 << (bits - 1));
        w.put(v.into(), u32::from(bits) - u32::from(short));
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

pub(crate) fn decode_bc6(
    records: &[u8],
    stride: usize,
    out: &mut [u8],
    dict: &[(Bc6Ep, Bc6Ix)],
) -> Result<(), BcPackError> {
    let blocks = out.len() / 16;
    let workers = parallel_worker_count(blocks);
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    let zero = (Bc6Ep::default(), Bc6Ix { mode: 11, ..Default::default() });
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| {
        (0..8).fold(0u16, |acc, k| {
            acc | u16::from(a >> k & 1) << (2 * k) | u16::from(b >> k & 1) << (2 * k + 1)
        })
    };
    let mut resolved = if workers > 1 {
        Vec::with_capacity(blocks)
    } else {
        Vec::new()
    };
    let mut out_iter = out.as_chunks_mut::<16>().0.iter_mut();
    for (i, s) in records.chunks_exact(stride).take(blocks).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) { return Err(BcPackError("BC6H mode out of range")); }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            ([s[16], s[18], s[20]].map(|v| z(v.into())), [s[17], s[19], s[21]].map(|v| z(v.into())))
        } else {
            (e0, e1)
        };
        let r = &pick(i, ep_ref, &history, dict, &zero).0;
        let mut ep = Bc6Ep::default();
        let mask = |sh: u32| 0xffffu16 << sh;
        for ((e, &r), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
            *e = r.wrapping_add(res << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3].iter().enumerate().take(if two { 3 } else { 1 }) {
            for c in 0..3 {
                ep.e[k + 1][c] = r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 { ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1]; }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, &history, dict, &zero).1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix { mode, ..Default::default() };
        for k in 0..8 {
            for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                let p = 2 * k + h;
                ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
            }
        }
        history[i % HISTORY] = (ep, ix);
        let part = s[31] & 31;
        if workers <= 1 {
            if let Some(block) = out_iter.next() {
                bc6_pack(&ep, &ix, mode, part, block);
            }
        } else {
            resolved.push((ep, ix, mode, part));
        }
    }
    if workers > 1 {
        let chunk_blocks = blocks.div_ceil(workers);
        thread::scope(|scope| {
            for (res_chunk, out_chunk) in resolved
                .chunks(chunk_blocks)
                .zip(out.chunks_mut(chunk_blocks * 16))
            {
                scope.spawn(move || {
                    for ((ep, ix, mode, part), blk) in
                        res_chunk.iter().zip(out_chunk.as_chunks_mut::<16>().0.iter_mut())
                    {
                        bc6_pack(ep, ix, *mode, *part, blk);
                    }
                });
            }
        });
    }
    Ok(())
}

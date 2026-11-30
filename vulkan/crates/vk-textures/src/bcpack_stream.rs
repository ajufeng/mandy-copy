//! Clean-room BCPack 256-block sliding-window history & dictionary resolver writing tightly
//! packed 32-bit GPU descriptor words for [`crate::bcpack_gpu::GpuBcpackPipeline`].

pub use crate::bcpack_tables::{BCPACK_TABLES_SIZE, BcPackFormat};
use crate::bcpack_tables::{
    Bc6Ep, Bc6Ix, Bc7Ep, Bc7Ix, BcPackTables, HISTORY, Plain, decode_lanes,
};
use crate::error::TextureError;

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

struct PlainWidths {
    ep: [u8; 8],
    ix: [u8; 32],
    paired: bool,
}

const fn make_widths(ep: [u8; 8], ix3: usize, ix2: usize, paired: bool) -> PlainWidths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    PlainWidths { ep, ix, paired }
}

const BC1_W: PlainWidths = make_widths([5, 6, 5, 5, 6, 5, 0, 0], 0, 16, false);
const BC3_W: PlainWidths = make_widths([5, 6, 5, 5, 6, 5, 8, 8], 16, 16, true);
const BC4_W: PlainWidths = make_widths([8, 8, 0, 0, 0, 0, 0, 0], 16, 0, false);
const BC5_W: PlainWidths = make_widths([8, 8, 8, 8, 0, 0, 0, 0], 32, 0, true);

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

fn bc1_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for (k, bits) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
        v.ep[k] = zz(s[2 + k], bits);
    }
    quads(&t.rank1, &s[8..12], &mut v.ix);
    v
}

fn bc3_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain {
        ep: [
            zz(s[14], 5),
            zz(s[16], 6),
            zz(s[18], 5),
            zz(s[15], 5),
            zz(s[17], 6),
            zz(s[19], 5),
            zz(s[4], 8),
            zz(s[5], 8),
        ],
        ..Default::default()
    };
    pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
    quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
    v
}

fn bc4_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    v.ep[..2].copy_from_slice(&[zz(s[2], 8), zz(s[3], 8)]);
    pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
    v
}

fn bc5_res(t: &BcPackTables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for k in 0..4 {
        v.ep[k] = zz(s[4 + k], 8);
    }
    pairs(&t.rank5, &s[8..24], &mut v.ix);
    v
}

fn write_plain_words(v: &Plain, out: &mut [u32]) {
    out[0] = u32::from_le_bytes([v.ep[0], v.ep[1], v.ep[2], v.ep[3]]);
    out[1] = u32::from_le_bytes([v.ep[4], v.ep[5], v.ep[6], v.ep[7]]);
    for k in 0..8 {
        let base = k * 4;
        out[2 + k] = u32::from_le_bytes([v.ix[base], v.ix[base + 1], v.ix[base + 2], v.ix[base + 3]]);
    }
}

fn resolve_plain(
    records: &[u8],
    stride: usize,
    blocks: usize,
    dict: &[Plain],
    w: &PlainWidths,
    residual: impl Fn(&[u8]) -> Plain,
    out_words: &mut [u32],
) {
    let mut history = [Plain::default(); HISTORY];
    let zero = Plain::default();
    for (i, (s, dst)) in records
        .chunks_exact(stride)
        .take(blocks)
        .zip(out_words.as_chunks_mut::<10>().0.iter_mut())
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
        write_plain_words(&v, dst);
    }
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

const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn resolve_bc6(
    records: &[u8],
    stride: usize,
    blocks: usize,
    dict: &[(Bc6Ep, Bc6Ix)],
    out_words: &mut [u32],
) -> Result<(), TextureError> {
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    let zero = (
        Bc6Ep::default(),
        Bc6Ix {
            mode: 11,
            ..Default::default()
        },
    );
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| {
        (0..8).fold(0u16, |acc, k| {
            acc | u16::from(a >> k & 1) << (2 * k) | u16::from(b >> k & 1) << (2 * k + 1)
        })
    };
    for (i, (s, dst)) in records
        .chunks_exact(stride)
        .take(blocks)
        .zip(out_words.as_chunks_mut::<16>().0.iter_mut())
        .enumerate()
    {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(TextureError::InvalidLayout(
                "BCPack BC6H mode out of range".into(),
            ));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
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
                ep.e[k + 1][c] =
                    r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, &history, dict, &zero).1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix {
            mode,
            ..Default::default()
        };
        for k in 0..8 {
            for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                let p = 2 * k + h;
                ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
            }
        }
        history[i % HISTORY] = (ep, ix);
        let part = s[31] & 31;
        dst[0] = u32::from(mode) | (u32::from(part) << 8);
        let flat_ep = ep.e.as_flattened();
        for k in 0..6 {
            dst[1 + k] = u32::from(flat_ep[2 * k]) | (u32::from(flat_ep[2 * k + 1]) << 16);
        }
        for k in 0..8 {
            let a = ix.ix[2 * k] as u16;
            let b = ix.ix[2 * k + 1] as u16;
            dst[7 + k] = u32::from(a) | (u32::from(b) << 16);
        }
        dst[15] = 0;
    }
    Ok(())
}

const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if matches!(mode, 0 | 1 | 3 | 6 | 7) {
        p[0] += 1;
    }
    p
}

fn resolve_bc7(
    records: &[u8],
    stride: usize,
    blocks: usize,
    t: &BcPackTables,
    out_words: &mut [u32],
) -> Result<(), TextureError> {
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    for (i, (s, dst)) in records
        .chunks_exact(stride)
        .take(blocks)
        .zip(out_words.as_chunks_mut::<32>().0.iter_mut())
        .enumerate()
    {
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(TextureError::InvalidLayout(
                "BCPack unused BC7 control code".into(),
            ));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [s[20], s[21], if3(s[10]), if3(s[11]), if3(s[18]), if3(s[19]), 0, 0],
        ];
        let r = &pick(i, ep_ref, &history, &t.bc7, &zero).0;
        let mut ep = Bc7Ep {
            ctrl,
            ..Default::default()
        };
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 {
                continue;
            }
            let mask = 0xffffu16 << (16 - p);
            for (row, st) in stored.iter().enumerate().take(subsets) {
                let v = st[c];
                let residual =
                    (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(residual);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ix_ref, &history, &t.bc7, &zero).1;
        let mut ix = Bc7Ix {
            bits,
            ..Default::default()
        };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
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
        dst[0] = u32::from(ctrl) | (u32::from(prec[0]) << 16) | (u32::from(prec[1]) << 24);
        dst[1] = u32::from(prec[2])
            | (u32::from(prec[3]) << 8)
            | (u32::from(bits[0]) << 16)
            | (u32::from(bits[1]) << 24);
        let flat_rows = ep.rows.as_flattened();
        for k in 0..12 {
            dst[2 + k] = u32::from(flat_rows[2 * k]) | (u32::from(flat_rows[2 * k + 1]) << 16);
        }
        let flat_ix = ix.ix.as_flattened();
        for k in 0..16 {
            let a = flat_ix[2 * k] as u16;
            let b = flat_ix[2 * k + 1] as u16;
            dst[14 + k] = u32::from(a) | (u32::from(b) << 16);
        }
        dst[30] = 0;
        dst[31] = 0;
    }
    Ok(())
}

/// Decodes a BCPack stream's rANS lanes and 256-block sliding-window history/dictionary
/// references directly into tightly-packed 32-bit GPU descriptor words (`out_words`).
pub(crate) fn resolve_stream_to_gpu_words(
    fmt: BcPackFormat,
    src: &[u8],
    blocks: usize,
    records_scratch: &mut Vec<u8>,
    out_words: &mut [u32],
) -> Result<(), TextureError> {
    let expected_words = blocks
        .checked_mul(fmt.gpu_descriptor_words())
        .ok_or_else(|| TextureError::InvalidLayout("BCPack descriptor size overflow".into()))?;
    if out_words.len() < expected_words {
        return Err(TextureError::BufferTooSmall {
            required: expected_words * 4,
            actual: out_words.len() * 4,
        });
    }
    let tables = BcPackTables::builtin_cached()?;
    let (widths, per) = fmt.lane_schedule();
    let stride = widths.len() * per;
    let total_records = blocks
        .checked_mul(stride)
        .ok_or_else(|| TextureError::InvalidLayout("BCPack record size overflow".into()))?;
    records_scratch.clear();
    records_scratch
        .try_reserve(total_records)
        .map_err(|_| TextureError::OutOfMemory("BCPack rANS record scratch OOM".into()))?;
    records_scratch.resize(total_records, 0u8);

    decode_lanes(tables, widths, per, blocks, src, records_scratch)?;

    let out = &mut out_words[..expected_words];
    match fmt {
        BcPackFormat::Bc1 => resolve_plain(
            records_scratch,
            stride,
            blocks,
            &tables.bc1,
            &BC1_W,
            |s| bc1_res(tables, s),
            out,
        ),
        BcPackFormat::Bc3 => resolve_plain(
            records_scratch,
            stride,
            blocks,
            &tables.bc3,
            &BC3_W,
            |s| bc3_res(tables, s),
            out,
        ),
        BcPackFormat::Bc4 => resolve_plain(
            records_scratch,
            stride,
            blocks,
            &tables.bc4,
            &BC4_W,
            |s| bc4_res(tables, s),
            out,
        ),
        BcPackFormat::Bc5 => resolve_plain(
            records_scratch,
            stride,
            blocks,
            &tables.bc5,
            &BC5_W,
            |s| bc5_res(tables, s),
            out,
        ),
        BcPackFormat::Bc6H => resolve_bc6(records_scratch, stride, blocks, &tables.bc6, out)?,
        BcPackFormat::Bc7 => resolve_bc7(records_scratch, stride, blocks, tables, out)?,
    }
    Ok(())
}

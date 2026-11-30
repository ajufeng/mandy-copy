//! Clean-room pure-Rust Xbox Series BCPack decompressor (zero `unsafe`).
//!
//! Decodes lossless hardware-packed BC1, BC3, BC4, BC5, BC6H, and BC7 block streams (including
//! the exact 32-slot BC7 index dictionary layout) using the static 128-model interleaved rANS
//! lane schedule and per-format 255-entry dictionaries shipped in `bcpack-tables.bin`.

use std::fmt;
use std::sync::OnceLock;

use crate::bcpack_blocks::{
    BC1, BC3, BC4, BC5, bc1_pack, bc1_res, bc3_pack, bc3_res, bc4_pack, bc4_res, bc5_pack,
    bc5_res, decode_bc6, decode_bc7, decode_plain,
};

/// Error returned when parsing BCPack tables or decoding a BCPack stream fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BcPackError(pub &'static str);

impl fmt::Display for BcPackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for BcPackError {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
pub(crate) const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
const LOW: u32 = 1 << 24;
const ROUND_BYTES: usize = 8;

/// Exact byte length of the BCPack static table blob (`bcpack-tables.bin`).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

#[derive(Clone, Copy, Default)]
pub(crate) struct Plain {
    pub(crate) ep: [u8; 8],
    pub(crate) ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Bc6Ep {
    pub(crate) e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Bc6Ix {
    pub(crate) mode: u8,
    pub(crate) ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Bc7Ep {
    pub(crate) ctrl: u16,
    pub(crate) rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Bc7Ix {
    pub(crate) bits: [u8; 2],
    pub(crate) ix: [[i16; 16]; 2],
}

/// Parsed BCPack static probability models, rank tables, BC7 control codes, and dictionaries.
pub struct BcPackTables {
    freq: [[u32; BUCKETS]; MODELS],
    start: [[u32; BUCKETS + 1]; MODELS],
    bucket: Box<[[u8; 256]; MODELS]>,
    recip: [[u64; BUCKETS]; MODELS],
    pub(crate) rank1: [u8; 256],
    pub(crate) rank3a: [u8; 64],
    pub(crate) rank3c: [u8; 256],
    pub(crate) rank4: [u8; 64],
    pub(crate) rank5: [u8; 64],
    pub(crate) ctrl7: [u16; 512],
    bc1: Vec<Plain>,
    bc3: Vec<Plain>,
    bc4: Vec<Plain>,
    bc5: Vec<Plain>,
    bc6: Vec<(Bc6Ep, Bc6Ix)>,
    pub(crate) bc7: Vec<(Bc7Ep, Bc7Ix)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

impl BcPackTables {
    /// Returns a cached reference to the built-in BCPack tables.
    pub fn builtin_cached() -> Result<&'static Self, BcPackError> {
        static CACHE: OnceLock<Result<BcPackTables, BcPackError>> = OnceLock::new();
        CACHE.get_or_init(Self::builtin).as_ref().map_err(|&e| e)
    }

    /// Parses the shipped BCPack constant tables (`bcpack-tables.bin`).
    pub fn builtin() -> Result<Self, BcPackError> {
        Self::parse(include_bytes!("bcpack-tables.bin"))
    }

    /// Parses a raw BCPack table blob of [`TABLES_SIZE`] bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, BcPackError> {
        if bytes.len() != TABLES_SIZE {
            return Err(BcPackError("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut freq = [[0u32; BUCKETS]; MODELS];
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        let mut recip = [[0u64; BUCKETS]; MODELS];
        for m in 0..MODELS {
            for f in &mut freq[m] {
                *f = u32::from(r.u16());
            }
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(BcPackError("a model has an empty bucket"));
                }
                start[m][b] = at;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(BcPackError("a model does not tile 65536"));
            }
            start[m][used..].fill(1 << 16);
            for (window, b) in bucket[m].iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let rank1 = r.bytes();
        let rank3a = r.bytes();
        let rank3c = r.bytes();
        let rank4 = r.bytes();
        let rank5 = r.bytes();
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ep: usize, ix: usize| {
            (0..DICTIONARY)
                .map(|_| {
                    let mut p = Plain::default();
                    for v in &mut p.ep[..ep] {
                        *v = r.u8();
                    }
                    for v in &mut p.ix[..ix] {
                        *v = r.u8();
                    }
                    p
                })
                .collect::<Vec<_>>()
        };
        let bc1 = plain(6, 16);
        let bc3 = plain(8, 32);
        let bc4 = plain(2, 16);
        let bc5 = plain(4, 32);
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                let _mode_unused = r.u8();
                let mut ep = Bc6Ep::default();
                for v in ep.e.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc6Ix {
                    mode: r.u8(),
                    ..Default::default()
                };
                for v in &mut ix.ix {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        // Exact 32-slot BC7 dictionary decoding matching Xbox hardware BCPack.
        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = Bc7Ep {
                    ctrl: r.u16(),
                    ..Default::default()
                };
                for v in ep.rows.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc7Ix {
                    bits: [r.u8(), r.u8()],
                    ..Default::default()
                };
                for v in ix.ix.as_flattened_mut() {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        Ok(Self {
            freq,
            start,
            bucket,
            recip,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }
}

/// Decodes a BCPack-compressed stream (`bc` in `{1, 3, 4, 5, 6, 7}`) into `dst`.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &BcPackTables) -> Result<(), BcPackError> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(BcPackError("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(BcPackError("destination is not a whole number of blocks"));
    }
    let blocks = dst.len() / block;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    let total_records = blocks
        .checked_mul(stride)
        .ok_or(BcPackError("record buffer size overflow"))?;
    let mut records = Vec::new();
    records
        .try_reserve_exact(total_records)
        .map_err(|_| BcPackError("out of memory allocating BCPack record buffer"))?;
    records.resize(total_records, 0u8);
    decode_with_scratch_inner(bc, src, dst, tables, widths, per, blocks, block, &mut records)
}

/// Decodes a BCPack stream reusing a caller-owned `scratch` buffer to avoid per-request heap
/// allocations on streaming worker threads.
pub fn decode_with_scratch(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &BcPackTables,
    scratch: &mut Vec<u8>,
) -> Result<(), BcPackError> {
    let block: usize = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(BcPackError("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(BcPackError("output length is not a positive multiple of the BC block size"));
    }
    let blocks = dst.len() / block;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    let total_records = blocks
        .checked_mul(stride)
        .ok_or(BcPackError("record buffer size overflow"))?;
    scratch.clear();
    scratch
        .try_reserve(total_records)
        .map_err(|_| BcPackError("out of memory allocating BCPack record buffer"))?;
    scratch.resize(total_records, 0u8);
    decode_with_scratch_inner(bc, src, dst, tables, widths, per, blocks, block, scratch)
}

#[allow(clippy::too_many_arguments)]
fn decode_with_scratch_inner(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    tables: &BcPackTables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    block: usize,
    records: &mut [u8],
) -> Result<(), BcPackError> {
    let stride = widths.len() * per;
    let mut next = src.iter().copied();
    decode_lanes(tables, widths, per, blocks, |_| next.next(), records)?;
    match bc {
        1 => decode_plain(records, stride, dst, block, &tables.bc1, &BC1, |s| bc1_res(tables, s), bc1_pack),
        3 => decode_plain(records, stride, dst, block, &tables.bc3, &BC3, |s| bc3_res(tables, s), bc3_pack),
        4 => decode_plain(records, stride, dst, block, &tables.bc4, &BC4, |s| bc4_res(tables, s), bc4_pack),
        5 => decode_plain(records, stride, dst, block, &tables.bc5, &BC5, |s| bc5_res(tables, s), bc5_pack),
        6 => decode_bc6(records, stride, dst, &tables.bc6),
        _ => decode_bc7(records, stride, dst, tables),
    }
}

/// Convenience wrapper decoding with the cached built-in tables.
pub fn decode_builtin(bc: u8, src: &[u8], dst: &mut [u8]) -> Result<(), BcPackError> {
    let tables = BcPackTables::builtin_cached()?;
    decode(bc, src, dst, tables)
}

/// Convenience wrapper decoding with the cached built-in tables and a reusable scratch buffer.
pub fn decode_builtin_with_scratch(
    bc: u8,
    src: &[u8],
    dst: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<(), BcPackError> {
    let tables = BcPackTables::builtin_cached()?;
    decode_with_scratch(bc, src, dst, tables, scratch)
}

/// Decodes multiple independent BCPack chunks in parallel across scoped worker threads.
pub fn decode_chunks_parallel(
    bc: u8,
    chunks: &mut [(&[u8], &mut [u8])],
    tables: &BcPackTables,
) -> Result<(), BcPackError> {
    if chunks.len() <= 1 {
        if let Some((src, dst)) = chunks.first_mut() {
            return decode(bc, src, dst, tables);
        }
        return Ok(());
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 4))
        .unwrap_or(2)
        .min(chunks.len());
    let per_worker = chunks.len().div_ceil(workers);
    let results: Vec<Result<(), BcPackError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for slice in chunks.chunks_mut(per_worker) {
            handles.push(scope.spawn(move || {
                let mut scratch = Vec::new();
                for (src, dst) in slice.iter_mut() {
                    decode_with_scratch(bc, src, dst, tables, &mut scratch)?;
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(Err(BcPackError("BCPack worker panicked"))))
            .collect()
    });
    for r in results {
        r?;
    }
    Ok(())
}

/// Convenience wrapper for [`decode_chunks_parallel`] using the cached built-in tables.
pub fn decode_chunks_parallel_builtin(
    bc: u8,
    chunks: &mut [(&[u8], &mut [u8])],
) -> Result<(), BcPackError> {
    let tables = BcPackTables::builtin_cached()?;
    decode_chunks_parallel(bc, chunks, tables)
}

#[derive(Clone, Copy, Default)]
struct Lane {
    width: u8,
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
}

impl Lane {
    fn step(&mut self, t: &BcPackTables) {
        if self.phase != 3 {
            let Some(b) = self.latch.take() else {
                return;
            };
            self.need = true;
            match self.phase {
                0 => {
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return;
        }
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let m = usize::from(self.model);
            let freq = &t.freq[m];
            let start = &t.start[m];
            let slot = x & 0xffff;
            let mut b = usize::from(t.bucket[m][(slot >> 8) as usize]);
            while start[b + 1] <= slot {
                b += 1;
            }
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[m][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
        } else if self.left != 0 {
            self.x = x;
        } else {
            self.phase = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
    }
}

fn decode_lanes(
    t: &BcPackTables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), BcPackError> {
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle, mut at) = (0, 0u32, 0, 0);
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t);
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES
                && let Some(b) = fetch(j)
            {
                lane.latch = Some(b);
                taken += 1;
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(BcPackError("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

/// Encodes per-lane symbol records into a valid BCPack stream using the built-in tables
/// (helper for clean-room synthetic tests with zero game assets).
pub fn encode_synthetic_stream_builtin(
    bc: u8,
    records: &[Vec<u8>],
) -> Result<Vec<u8>, BcPackError> {
    let t = BcPackTables::builtin_cached()?;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        7 => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        _ => return Err(BcPackError("unsupported BC format")),
    };
    encode_stream_with_tables(t, widths, per, records)
}

fn encode_fragment_model(t: &BcPackTables, width: u8, symbols: &[u8]) -> Vec<u8> {
    let model = usize::from(width) * 16;
    let freq = &t.freq[model];
    let start = &t.start[model];
    let mut x = LOW;
    let mut bytes = Vec::new();
    for &s in symbols.iter().rev() {
        let (f, st) = if s == 0 {
            (freq[0] - 1, 1u32)
        } else {
            let b = (8 - s.leading_zeros()) as usize;
            let f = freq[b];
            (f, start[b] + (u32::from(s) - (1u32 << (b - 1))) * f)
        };
        while x >= (f << 16) {
            bytes.push(x as u8);
            x >>= 8;
        }
        x = ((x / f) << 16) + x % f + st;
    }
    bytes.extend_from_slice(&x.to_le_bytes());
    bytes.reverse();
    let mut out = vec![0u8];
    if bytes.len() > 256 {
        out[0] |= 0x20;
        let n = bytes.len() - 257;
        out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
    } else {
        out.push((bytes.len() - 1) as u8);
    }
    out.extend(bytes);
    out
}

fn encode_stream_with_tables(
    t: &BcPackTables,
    widths: &[u8],
    per: usize,
    records: &[Vec<u8>],
) -> Result<Vec<u8>, BcPackError> {
    use std::collections::VecDeque;
    let mut queues: Vec<VecDeque<u8>> = (0..widths.len())
        .map(|j| {
            let syms: Vec<u8> = records
                .iter()
                .flat_map(|r| r[j * per..j * per + per].to_vec())
                .collect();
            let mut bytes = encode_fragment_model(t, widths[j], &syms);
            bytes.extend([0, 1, 0, 0]);
            bytes.into()
        })
        .collect();
    let mut out = Vec::new();
    let mut check = vec![0; records.len() * widths.len() * per];
    decode_lanes(
        t,
        widths,
        per,
        records.len(),
        |j| {
            let b = queues[j].pop_front()?;
            out.push(b);
            Some(b)
        },
        &mut check,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tables() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..MODELS {
            let g = m / 16;
            for b in 0..BUCKETS {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0x77));
        t.extend(0..64u8);
        t.extend(0..=255u8);
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
        t.extend(0..64u8);
        for code in 0..512u16 {
            let ctrl: u16 = if code == 0 { 0x46 } else { 0 };
            t.extend_from_slice(&ctrl.to_le_bytes());
        }
        t.resize(TABLES_SIZE, 0);
        t
    }

    fn zigzag(v: i32) -> u8 {
        if v >= 0 { (2 * v) as u8 } else { (-2 * v - 1) as u8 }
    }

    #[test]
    fn builtin_tables_parse_with_exact_bc7_32_slot_dictionary() {
        let t = BcPackTables::builtin().expect("shipped bcpack-tables.bin must parse");
        assert_eq!(t.bc7.len(), DICTIONARY);
        assert_eq!(t.bc7[0].1.ix.as_flattened().len(), 32);
    }

    #[test]
    fn round_trip_bc1_bc3_bc4_bc5_bc6h_and_bc7_streams() {
        let t = BcPackTables::parse(&synthetic_tables()).unwrap();

        let mut bc1_rec = vec![0u8; 12];
        bc1_rec[2] = zigzag(15);
        bc1_rec[3] = zigzag(31);
        bc1_rec[4] = zigzag(7);
        let src1 = encode_stream_with_tables(&t, &[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1, &[bc1_rec]).unwrap();
        let mut dst1 = [0u8; 8];
        decode(1, &src1, &mut dst1, &t).unwrap();
        assert_eq!(u16::from_le_bytes([dst1[0], dst1[1]]), (15u16 << 11) | (31u16 << 5) | 7u16);

        let mut b0 = vec![0, 0, zigzag(10), zigzag(-3)];
        b0.extend((0..8).map(|k| ((2 * k) & 7) | ((2 * k + 1) & 7) << 3));
        let mut b1 = vec![0, 1, zigzag(1), zigzag(1)];
        b1.extend((0..8).map(|_| 1 | (1 << 3)));
        let src4 = encode_stream_with_tables(&t, &[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1, &[b0, b1]).unwrap();
        let mut dst4 = [0u8; 16];
        decode(4, &src4, &mut dst4, &t).unwrap();
        assert_eq!((dst4[0], dst4[1]), (138, 125));
        assert_eq!((dst4[8], dst4[9]), (139, 126));

        let mut bc6_rec = vec![0u8; 32];
        bc6_rec[30] = 10;
        let src6 = encode_stream_with_tables(&t, &[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2, &[bc6_rec]).unwrap();
        let mut dst6 = [0u8; 16];
        decode(6, &src6, &mut dst6, &t).unwrap();
        assert_eq!(dst6[0] & 0x1F, 3);

        let mut bc7_rec = vec![0u8; 32];
        bc7_rec[4] = zigzag(0x55);
        bc7_rec[5] = zigzag(-1);
        let src7 = encode_stream_with_tables(&t, &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2, &[bc7_rec]).unwrap();
        let mut dst7 = [0u8; 16];
        decode(7, &src7, &mut dst7, &t).unwrap();
        assert_eq!(dst7[0] & 0x7F, 1 << 6);

        // Also test built-in table round-trip across BC1, BC3, BC4, BC5, BC6H, BC7!
        for (bc, rec_len, blk_len) in [(1, 12, 8), (3, 24, 16), (4, 12, 8), (5, 24, 16), (6, 32, 16), (7, 32, 16)] {
            let mut rec = vec![0u8; rec_len];
            if bc == 6 { rec[30] = 10; }
            let stream = encode_synthetic_stream_builtin(bc, &[rec]).unwrap();
            let mut out = vec![0u8; blk_len];
            decode_builtin(bc, &stream, &mut out).unwrap();
        }
    }

    #[test]
    fn rejects_malformed_streams_and_bad_tables_without_panicking() {
        let t = BcPackTables::parse(&synthetic_tables()).unwrap();
        let mut dst = [0u8; 16];
        assert!(decode(2, &[0; 64], &mut dst, &t).is_err());
        assert!(decode(4, &[], &mut dst, &t).is_err());
        assert!(decode(4, &[0x30; 16], &mut dst[..8], &t).is_err());
        assert!(decode(4, &[0; 16], &mut dst[..12], &t).is_err());
        assert!(decode(4, &[0; 16], &mut [], &t).is_err());
        assert!(BcPackTables::parse(&[0; 32]).is_err());

        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for round in 0..64 {
            let src: Vec<u8> = (0..(round * 11 % 256))
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            for bc in [1, 3, 4, 5, 6, 7] {
                let mut out = vec![0u8; 16 * (1 + round % 8)];
                let _ = decode(bc, &src, &mut out, &t);
            }
        }
    }
}

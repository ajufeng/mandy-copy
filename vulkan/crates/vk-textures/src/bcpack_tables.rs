//! Static BCPack probability models, 255-entry dictionaries, and interleaved rANS lane decoder
//! backing [`crate::bcpack_gpu`].

use std::sync::OnceLock;

use crate::error::TextureError;

const MODELS: usize = 128;
const BUCKETS: usize = 9;
pub(crate) const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
const LOW: u32 = 1 << 24;
const ROUND_BYTES: usize = 8;

/// Exact byte length of the static BCPack constant table blob (`bcpack-tables.bin`).
pub const BCPACK_TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Supported Xbox Series BCPack block-compressed formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BcPackFormat {
    /// BC1 (`8` bytes/block).
    Bc1 = 1,
    /// BC3 (`16` bytes/block).
    Bc3 = 3,
    /// BC4 (`8` bytes/block).
    Bc4 = 4,
    /// BC5 (`16` bytes/block).
    Bc5 = 5,
    /// BC6H (`16` bytes/block).
    Bc6H = 6,
    /// BC7 (`16` bytes/block).
    Bc7 = 7,
}

impl BcPackFormat {
    /// Converts a DirectStorage `DSTORAGE_BCPACK_MODE_*` numeric value (`1, 3, 4, 5, 6, 7`).
    #[inline]
    pub const fn from_mode(mode: u8) -> Option<Self> {
        match mode {
            1 => Some(Self::Bc1),
            3 => Some(Self::Bc3),
            4 => Some(Self::Bc4),
            5 => Some(Self::Bc5),
            6 => Some(Self::Bc6H),
            7 => Some(Self::Bc7),
            _ => None,
        }
    }

    /// Output BC block size in bytes (`8` for BC1/BC4, `16` for BC3/BC5/BC6H/BC7).
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc4 => 8,
            Self::Bc3 | Self::Bc5 | Self::Bc6H | Self::Bc7 => 16,
        }
    }

    /// Number of 32-bit input descriptor words consumed per block by
    /// [`crate::bcpack_gpu_spv::GPU_BCPACK_SPIRV`].
    #[inline]
    pub const fn gpu_descriptor_words(self) -> usize {
        match self {
            Self::Bc1 | Self::Bc3 | Self::Bc4 | Self::Bc5 => 10,
            Self::Bc6H => 16,
            Self::Bc7 => 32,
        }
    }

    /// Byte size of one resolved block descriptor passed to the GPU compute shader.
    #[inline]
    pub const fn gpu_descriptor_bytes(self) -> usize {
        self.gpu_descriptor_words() * 4
    }

    pub(crate) const fn lane_schedule(self) -> (&'static [u8], usize) {
        match self {
            Self::Bc1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            Self::Bc3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            Self::Bc4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
            Self::Bc5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            Self::Bc6H => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            Self::Bc7 => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        }
    }
}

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

pub(crate) struct BcPackTables {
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
    pub(crate) bc1: Vec<Plain>,
    pub(crate) bc3: Vec<Plain>,
    pub(crate) bc4: Vec<Plain>,
    pub(crate) bc5: Vec<Plain>,
    pub(crate) bc6: Vec<(Bc6Ep, Bc6Ix)>,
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
    pub(crate) fn builtin_cached() -> Result<&'static Self, TextureError> {
        static CACHE: OnceLock<Result<BcPackTables, &'static str>> = OnceLock::new();
        CACHE
            .get_or_init(|| Self::parse(include_bytes!("../../vk-linux-hle/src/bcpack-tables.bin")))
            .as_ref()
            .map_err(|msg| TextureError::InvalidLayout(format!("BCPack tables: {msg}")))
    }

    fn parse(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != BCPACK_TABLES_SIZE {
            return Err("table file has the wrong size");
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
                    return Err("a model has an empty bucket");
                }
                start[m][b] = at;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err("a model does not tile 65536");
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

pub(crate) fn decode_lanes(
    t: &BcPackTables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), TextureError> {
    let mut next = src.iter().copied();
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
            if lane.need
                && !waiting
                && taken < ROUND_BYTES
                && let Some(b) = next.next()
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
            return Err(TextureError::InvalidLayout(
                "BCPack stream ends early or is corrupt".into(),
            ));
        }
    }
    Ok(())
}

//! SIMD-accelerated RFC 1950 (zlib) + RFC 1951 (DEFLATE) decompressor backed by workspace
//! `zlib-rs` (AVX2 / SSE4.2, zero `unsafe` in this crate).
//!
//! Validates RFC 1950 CMF/FLG headers and Adler-32 trailers strictly, mapping errors cleanly to
//! Xbox DirectStorage `E_DSTORAGE_ZLIB_*` error codes while preserving 100% public API
//! compatibility for `vk-bench` and `dstorage_queue`.

use std::fmt;

use zlib_rs::{InflateConfig, ReturnCode};

/// Error returned by [`zlib_decompress`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZlibError {
    /// Invalid RFC 1950 zlib header (bad CMF/FLG, FCHECK failure, or unsupported preset dict).
    BadHeader,
    /// Corrupt or truncated RFC 1951 DEFLATE stream.
    BadData,
    /// Trailing Adler-32 checksum did not match the decompressed payload.
    ParityFail,
    /// Decompressed output exceeded caller destination capacity.
    OutputTooSmall,
}

impl fmt::Display for ZlibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadHeader => write!(f, "invalid zlib header"),
            Self::BadData => write!(f, "corrupt DEFLATE stream"),
            Self::ParityFail => write!(f, "zlib Adler-32 checksum mismatch"),
            Self::OutputTooSmall => write!(f, "zlib output exceeds destination buffer"),
        }
    }
}

impl std::error::Error for ZlibError {}

/// Computes RFC 1950 Adler-32 checksum using SIMD-accelerated `zlib-rs`.
#[inline]
pub fn adler32(data: &[u8]) -> u32 {
    zlib_rs::adler32::adler32(1, data)
}

/// Decompresses an RFC 1950 zlib stream `src` into `dst`, returning the number of bytes written.
///
/// Uses SIMD-accelerated `zlib-rs` (`InflateConfig { window_bits: 15 }`) on the fast path, and
/// disambiguates `BadHeader`, `ParityFail`, `OutputTooSmall`, and `BadData` deterministically.
pub fn zlib_decompress(src: &[u8], dst: &mut [u8]) -> Result<usize, ZlibError> {
    if src.len() < 6 {
        return Err(ZlibError::BadHeader);
    }
    let cmf = src[0];
    let flg = src[1];
    let cm = cmf & 0x0F;
    let cinfo = cmf >> 4;
    let fdict = (flg >> 5) & 1;
    let header_word = (u16::from(cmf) << 8) | u16::from(flg);
    if cm != 8 || cinfo > 7 || fdict != 0 || !header_word.is_multiple_of(31) {
        return Err(ZlibError::BadHeader);
    }

    let dst_cap = dst.len();
    let (out, rc) = zlib_rs::decompress_slice(dst, src, InflateConfig { window_bits: 15 });
    match rc {
        ReturnCode::Ok | ReturnCode::StreamEnd => Ok(out.len()),
        ReturnCode::NeedDict => Err(ZlibError::BadHeader),
        ReturnCode::BufError => {
            if out.len() >= dst_cap {
                // Disambiguate true `OutputTooSmall` from a truncated stream that filled `dst_cap`
                // bytes before missing its trailing Adler-32 checksum.
                inflate_rfc1951_fallback(src, dst)
            } else {
                Err(ZlibError::BadData)
            }
        }
        ReturnCode::DataError => {
            // 1. Fast SIMD check to disambiguate Adler-32 checksum mismatch (`ParityFail`) from
            //    corrupt DEFLATE data without running the scalar fallback on large buffers.
            let raw_payload = &src[2..src.len() - 4];
            let (raw_out, raw_rc) =
                zlib_rs::decompress_slice(dst, raw_payload, InflateConfig { window_bits: -15 });
            if matches!(raw_rc, ReturnCode::Ok | ReturnCode::StreamEnd) {
                let trailer = u32::from_be_bytes([
                    src[src.len() - 4],
                    src[src.len() - 3],
                    src[src.len() - 2],
                    src[src.len() - 1],
                ]);
                if adler32(raw_out) != trailer {
                    return Err(ZlibError::ParityFail);
                }
            }
            // 2. RFC 1951 compatibility fallback: `zlib-rs` strictly rejects dynamic blocks with
            //    `HDIST` in 31..=32 even when distance symbols 30..=31 have code length 0.
            inflate_rfc1951_fallback(src, dst)
        }
        ReturnCode::MemError | ReturnCode::StreamError | ReturnCode::ErrNo | ReturnCode::VersionError => {
            Err(ZlibError::BadData)
        }
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }

    fn ensure(&mut self, n: u32) -> Result<(), ZlibError> {
        while self.bit_cnt < n {
            let b = *self.data.get(self.pos).ok_or(ZlibError::BadData)?;
            self.pos += 1;
            self.bit_buf |= u64::from(b) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, ZlibError> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u8_aligned(&mut self) -> Result<u8, ZlibError> {
        if self.bit_cnt >= 8 {
            let v = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            Ok(v)
        } else {
            let b = *self.data.get(self.pos).ok_or(ZlibError::BadData)?;
            self.pos += 1;
            Ok(b)
        }
    }

    fn read_u16_le_aligned(&mut self) -> Result<u16, ZlibError> {
        let lo = self.read_u8_aligned()?;
        let hi = self.read_u8_aligned()?;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn read_u32_be_aligned(&mut self) -> Result<u32, ZlibError> {
        self.align_byte();
        let b = [
            self.read_u8_aligned()?,
            self.read_u8_aligned()?,
            self.read_u8_aligned()?,
            self.read_u8_aligned()?,
        ];
        Ok(u32::from_be_bytes(b))
    }
}

const MAX_BITS: usize = 15;
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

struct Huffman {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl Huffman {
    fn build(lengths: &[u8]) -> Result<Self, ZlibError> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            if usize::from(len) > MAX_BITS {
                return Err(ZlibError::BadData);
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(ZlibError::BadData);
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        for bits in 1..MAX_BITS {
            offsets[bits + 1] = offsets[bits] + counts[bits];
        }
        let total = usize::from(offsets[MAX_BITS] + counts[MAX_BITS]);
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[usize::from(len)]);
                offsets[usize::from(len)] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, r: &mut BitReader<'_>) -> Result<u16, ZlibError> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0usize);
        for len in 1..=MAX_BITS {
            code |= r.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self
                    .symbols
                    .get(index + (code - first) as usize)
                    .copied()
                    .ok_or(ZlibError::BadData);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(ZlibError::BadData)
    }
}

fn fixed_trees() -> (Huffman, Huffman) {
    let mut lit = [0u8; 288];
    lit[..144].fill(8);
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    lit[280..288].fill(8);
    let dist = [5u8; 32];
    (Huffman::build(&lit).expect("fixed lit"), Huffman::build(&dist).expect("fixed dist"))
}

fn read_dynamic_trees(r: &mut BitReader<'_>) -> Result<(Huffman, Huffman), ZlibError> {
    let hlit = r.read_bits(5)? as usize + 257;
    let hdist = r.read_bits(5)? as usize + 1;
    let hclen = r.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 32 {
        return Err(ZlibError::BadData);
    }
    let mut cl_lens = [0u8; 19];
    for &idx in CL_ORDER.iter().take(hclen) {
        cl_lens[idx] = r.read_bits(3)? as u8;
    }
    let cl_tree = Huffman::build(&cl_lens)?;
    let total = hlit + hdist;
    let mut lens = Vec::with_capacity(total);
    while lens.len() < total {
        let sym = cl_tree.decode(r)?;
        match sym {
            0..=15 => lens.push(sym as u8),
            16 => {
                let prev = *lens.last().ok_or(ZlibError::BadData)?;
                let rep = r.read_bits(2)? as usize + 3;
                if lens.len() + rep > total {
                    return Err(ZlibError::BadData);
                }
                lens.resize(lens.len() + rep, prev);
            }
            17 => {
                let rep = r.read_bits(3)? as usize + 3;
                if lens.len() + rep > total {
                    return Err(ZlibError::BadData);
                }
                lens.resize(lens.len() + rep, 0);
            }
            18 => {
                let rep = r.read_bits(7)? as usize + 11;
                if lens.len() + rep > total {
                    return Err(ZlibError::BadData);
                }
                lens.resize(lens.len() + rep, 0);
            }
            _ => return Err(ZlibError::BadData),
        }
    }
    Ok((Huffman::build(&lens[..hlit])?, Huffman::build(&lens[hlit..])?))
}

fn decode_block(
    r: &mut BitReader<'_>,
    lit_tree: &Huffman,
    dist_tree: &Huffman,
    dst: &mut [u8],
    out_pos: &mut usize,
) -> Result<(), ZlibError> {
    loop {
        let sym = lit_tree.decode(r)?;
        match sym {
            0..=255 => {
                if *out_pos >= dst.len() {
                    return Err(ZlibError::OutputTooSmall);
                }
                dst[*out_pos] = sym as u8;
                *out_pos += 1;
            }
            256 => return Ok(()),
            257..=285 => {
                let li = usize::from(sym - 257);
                let length =
                    usize::from(LEN_BASE[li]) + r.read_bits(u32::from(LEN_EXTRA[li]))? as usize;
                let di = usize::from(dist_tree.decode(r)?);
                if di >= DIST_BASE.len() {
                    return Err(ZlibError::BadData);
                }
                let dist =
                    usize::from(DIST_BASE[di]) + r.read_bits(u32::from(DIST_EXTRA[di]))? as usize;
                if dist == 0 || dist > *out_pos {
                    return Err(ZlibError::BadData);
                }
                if out_pos.checked_add(length).is_none_or(|e| e > dst.len()) {
                    return Err(ZlibError::OutputTooSmall);
                }
                for _ in 0..length {
                    dst[*out_pos] = dst[*out_pos - dist];
                    *out_pos += 1;
                }
            }
            _ => return Err(ZlibError::BadData),
        }
    }
}

fn inflate_rfc1951_fallback(src: &[u8], dst: &mut [u8]) -> Result<usize, ZlibError> {
    let mut r = BitReader::new(&src[2..]);
    let mut out_pos = 0usize;
    loop {
        let bfinal = r.read_bits(1)?;
        let btype = r.read_bits(2)?;
        match btype {
            0 => {
                r.align_byte();
                let len = r.read_u16_le_aligned()?;
                let nlen = r.read_u16_le_aligned()?;
                if len != !nlen {
                    return Err(ZlibError::BadData);
                }
                let len = usize::from(len);
                if out_pos.checked_add(len).is_none_or(|e| e > dst.len()) {
                    return Err(ZlibError::OutputTooSmall);
                }
                for _ in 0..len {
                    dst[out_pos] = r.read_u8_aligned()?;
                    out_pos += 1;
                }
            }
            1 => {
                let (lt, dt) = fixed_trees();
                decode_block(&mut r, &lt, &dt, dst, &mut out_pos)?;
            }
            2 => {
                let (lt, dt) = read_dynamic_trees(&mut r)?;
                decode_block(&mut r, &lt, &dt, dst, &mut out_pos)?;
            }
            _ => return Err(ZlibError::BadData),
        }
        if bfinal != 0 {
            break;
        }
    }
    let expected = r.read_u32_be_aligned()?;
    if adler32(&dst[..out_pos]) != expected {
        return Err(ZlibError::ParityFail);
    }
    Ok(out_pos)
}

/// Encodes `data` into a valid RFC 1950 zlib stream using uncompressed stored DEFLATE blocks
/// (useful for deterministic unit & integration tests with zero external dependencies).
pub fn zlib_encode_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend_from_slice(&[0x78, 0x01]); // CM=8, CINFO=7, FCHECK valid
    if data.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let chunks: Vec<&[u8]> = data.chunks(u16::MAX as usize).collect();
        for (i, chunk) in chunks.iter().enumerate() {
            let bfinal = u8::from(i + 1 == chunks.len());
            out.push(bfinal);
            let len = chunk.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompresses_stored_fixed_and_dynamic_zlib_streams() {
        // 1. Stored block round-trip
        let payload = b"Leonida DirectStorage ZLIB stored test payload 1234567890!";
        let stored = zlib_encode_stored(payload);
        let mut out = vec![0u8; payload.len()];
        assert_eq!(zlib_decompress(&stored, &mut out).unwrap(), payload.len());
        assert_eq!(&out, payload);

        // 2. Fixed-Huffman compressed zlib stream for b"hello hello hello!"
        let fixed_hello: &[u8] = &[
            120, 156, 203, 72, 205, 201, 201, 87, 200, 64, 144, 138, 0, 64, 204, 6, 158,
        ];
        let mut out2 = vec![0u8; 32];
        let n = zlib_decompress(fixed_hello, &mut out2).unwrap();
        assert_eq!(&out2[..n], b"hello hello hello!");

        // 3. Dynamic-Huffman compressed zlib stream
        let dyn_stream: &[u8] = &[
            120, 218, 243, 73, 205, 207, 203, 76, 73, 84, 112, 201, 44, 74, 77, 46, 9, 46, 201, 47,
            74, 76, 79, 85, 72, 169, 204, 75, 204, 205, 76, 86, 240, 40, 77, 75, 203, 77, 204, 83,
            136, 242, 241, 116, 82, 40, 73, 45, 46, 81, 84, 240, 25, 213, 48, 170, 1, 187, 6, 6,
            70, 38, 102, 22, 86, 54, 118, 14, 78, 46, 110, 30, 94, 62, 126, 1, 65, 33, 97, 17, 81,
            49, 113, 9, 73, 41, 105, 25, 89, 57, 121, 5, 69, 37, 101, 21, 85, 53, 117, 13, 77, 45,
            109, 29, 93, 61, 125, 3, 67, 35, 99, 19, 83, 51, 115, 11, 75, 43, 107, 27, 91, 59, 123,
            0, 26, 74, 216, 193,
        ];
        let mut expected_dyn = Vec::new();
        for _ in 0..12 {
            expected_dyn.extend_from_slice(b"Leonida DirectStorage dynamic Huffman ZLIB test! ");
        }
        expected_dyn.extend(0u8..64u8);
        let mut out3 = vec![0u8; expected_dyn.len()];
        let n3 = zlib_decompress(dyn_stream, &mut out3).unwrap();
        assert_eq!(&out3[..n3], expected_dyn.as_slice());

        // 4. Error mapping: bad header, Adler-32 parity fail, truncated data, output too small
        assert_eq!(
            zlib_decompress(&[0x78, 0x00, 0, 0, 0, 0], &mut out),
            Err(ZlibError::BadHeader)
        );
        let mut bad_crc = stored.clone();
        *bad_crc.last_mut().unwrap() ^= 0xFF;
        assert_eq!(zlib_decompress(&bad_crc, &mut out), Err(ZlibError::ParityFail));
        assert_eq!(zlib_decompress(&stored[..5], &mut out), Err(ZlibError::BadHeader));
        assert_eq!(zlib_decompress(&stored, &mut out[..4]), Err(ZlibError::OutputTooSmall));
    }
}

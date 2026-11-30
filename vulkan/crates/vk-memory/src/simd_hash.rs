//! Optional `x86_64-v3` (AVX2) SIMD acceleration for 256-byte piece hashing and
//! exact byte-subrange diffing, paired with bit-exact portable scalar fallbacks.
//!
//! Runtime dispatch uses `std::arch::is_x86_feature_detected!("avx2")` so standard
//! `x86-64` builds automatically use AVX2 when present while maintaining 100%
//! bit-exact equivalence with the scalar implementation.

use std::sync::OnceLock;

use smallvec::SmallVec;

use crate::va_map::{PAGE_SIZE_USIZE, PIECE_SIZE, PIECES_PER_PAGE};

/// Exact contiguous byte sub-range within a 256-byte piece (or 64 KiB page).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteSubRange {
    /// Start byte offset.
    pub offset: u32,
    /// Non-zero byte length.
    pub len: u32,
}

/// 8 per-chunk 64-bit mixing constants (odd, high-entropy digits of pi / golden ratio).
const CHUNK_SECRETS: [u64; 8] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0x517c_c1b7_2722_0a95,
    0x2545_f491_4f6c_dd1d,
    0xd6e8_feb8_6659_fd93,
    0xa076_1d64_78bd_642f,
    0xe703_7ed1_a0b4_28db,
];

/// Initial 4-lane accumulator seeds (distinct per lane so lane swaps are never collisions).
const INIT_ACC: [u64; 4] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
];

/// Low 32-bit mixing constants for the 32x32->64 `vpmuludq` product step.
const MUL_MASK_LO: u64 = 0x85eb_ca6b;
const MUL_MASK_HI: u64 = 0xc2b2_ae35;

/// Folds the 4 64-bit lane accumulators into one avalanched 64-bit piece hash.
#[inline(always)]
fn finalize_lanes(acc: [u64; 4]) -> u64 {
    let mut h = acc[0]
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ acc[1].rotate_left(17).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ acc[2].rotate_left(31).wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ acc[3].rotate_left(47).wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Portable scalar 256-byte piece hash. Guaranteed bit-exact with [`hash_piece_256_avx2`].
pub fn hash_piece_256_scalar(piece: &[u8; PIECE_SIZE]) -> u64 {
    let mut acc = INIT_ACC;
    for (chunk_idx, &secret) in CHUNK_SECRETS.iter().enumerate() {
        let base = chunk_idx * 32;
        for (lane, acc_lane) in acc.iter_mut().enumerate() {
            let off = base + lane * 8;
            let word = u64::from_le_bytes([
                piece[off],
                piece[off + 1],
                piece[off + 2],
                piece[off + 3],
                piece[off + 4],
                piece[off + 5],
                piece[off + 6],
                piece[off + 7],
            ]);
            let x = word ^ secret;
            let lo = (x & 0xFFFF_FFFF) ^ MUL_MASK_LO;
            let hi = (x >> 32) ^ MUL_MASK_HI;
            let prod = lo.wrapping_mul(hi);
            let next = acc_lane.wrapping_add(x).wrapping_add(prod);
            *acc_lane = next ^ (next >> 29);
        }
    }
    finalize_lanes(acc)
}

/// AVX2-accelerated 256-byte piece hash, bit-exact with [`hash_piece_256_scalar`].
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx2` instruction set
/// (e.g., via `std::arch::is_x86_feature_detected!("avx2")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn hash_piece_256_avx2(piece: &[u8; PIECE_SIZE]) -> u64 {
    use core::arch::x86_64::*;

    let ptr = piece.as_ptr();
    // SAFETY: `INIT_ACC` is a 4-element `[u64; 4]` (32 bytes); unaligned load reads 32 bytes.
    let mut acc = unsafe { _mm256_loadu_si256(INIT_ACC.as_ptr() as *const __m256i) };
    let mask_lo = _mm256_set1_epi64x(MUL_MASK_LO as i64);
    let mask_hi = _mm256_set1_epi64x(MUL_MASK_HI as i64);

    for (chunk_idx, &secret_val) in CHUNK_SECRETS.iter().enumerate() {
        // SAFETY: `chunk_idx < 8`, so `ptr.add(chunk_idx * 32)` reads 32 bytes within `[u8; 256]`.
        let data = unsafe { _mm256_loadu_si256(ptr.add(chunk_idx * 32) as *const __m256i) };
        let secret = _mm256_set1_epi64x(secret_val as i64);
        let x = _mm256_xor_si256(data, secret);
        // `_mm256_mul_epu32` multiplies the low 32 bits of each 64-bit lane as unsigned u32 -> u64.
        let lo = _mm256_xor_si256(x, mask_lo);
        let hi = _mm256_xor_si256(_mm256_srli_epi64::<32>(x), mask_hi);
        let prod = _mm256_mul_epu32(lo, hi);
        let sum = _mm256_add_epi64(_mm256_add_epi64(acc, x), prod);
        acc = _mm256_xor_si256(sum, _mm256_srli_epi64::<29>(sum));
    }

    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` is 32 bytes wide; unaligned store writes all 4 `u64` lanes.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    }
    finalize_lanes(lanes)
}

/// Computes the 64-bit hash of a 256-byte piece using AVX2 if available at runtime,
/// otherwise falling back to the bit-exact portable scalar implementation.
#[inline]
pub fn hash_piece_256(piece: &[u8; PIECE_SIZE]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support on this CPU.
            return unsafe { hash_piece_256_avx2(piece) };
        }
    }
    hash_piece_256_scalar(piece)
}

/// Hashes all 256 pieces of a 64 KiB page into `out_hashes`.
pub fn hash_page_64k(page: &[u8; PAGE_SIZE_USIZE], out_hashes: &mut [u64; PIECES_PER_PAGE]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            for (i, slot) in out_hashes.iter_mut().enumerate() {
                let start = i * PIECE_SIZE;
                // SAFETY: `start + PIECE_SIZE <= PAGE_SIZE_USIZE` for `i < 256`.
                let piece: &[u8; PIECE_SIZE] =
                    unsafe { &*(page.as_ptr().add(start) as *const [u8; PIECE_SIZE]) };
                // SAFETY: Runtime feature check confirmed AVX2 support.
                *slot = unsafe { hash_piece_256_avx2(piece) };
            }
            return;
        }
    }

    for (i, slot) in out_hashes.iter_mut().enumerate() {
        let start = i * PIECE_SIZE;
        let piece: &[u8; PIECE_SIZE] = page[start..start + PIECE_SIZE]
            .try_into()
            .expect("256-byte piece slice");
        *slot = hash_piece_256_scalar(piece);
    }
}

/// Returns the cached 64-bit hash of an all-zero 256-byte piece.
#[inline]
pub fn zero_piece_256_hash() -> u64 {
    static ZERO_HASH: OnceLock<u64> = OnceLock::new();
    *ZERO_HASH.get_or_init(|| hash_piece_256_scalar(&[0u8; PIECE_SIZE]))
}

/// Portable scalar all-zero check for a 256-byte piece.
#[inline]
pub fn is_all_zero_256_scalar(piece: &[u8; PIECE_SIZE]) -> bool {
    let mut acc = 0u64;
    let (chunks, _) = piece.as_chunks::<8>();
    for c in chunks {
        acc |= u64::from_le_bytes(*c);
    }
    acc == 0
}

/// AVX2-accelerated all-zero check for a 256-byte piece (`8 x 32 B` `vpor` + `vptest`).
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx2` instruction set.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn is_all_zero_256_avx2(piece: &[u8; PIECE_SIZE]) -> bool {
    use core::arch::x86_64::*;

    let ptr = piece.as_ptr();
    // SAFETY: `piece` has 256 bytes (`8 x 32 B`); all offsets `0..=224` are in bounds.
    unsafe {
        let v0 = _mm256_loadu_si256(ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(ptr.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(ptr.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(ptr.add(96) as *const __m256i);
        let v4 = _mm256_loadu_si256(ptr.add(128) as *const __m256i);
        let v5 = _mm256_loadu_si256(ptr.add(160) as *const __m256i);
        let v6 = _mm256_loadu_si256(ptr.add(192) as *const __m256i);
        let v7 = _mm256_loadu_si256(ptr.add(224) as *const __m256i);
        let or01 = _mm256_or_si256(v0, v1);
        let or23 = _mm256_or_si256(v2, v3);
        let or45 = _mm256_or_si256(v4, v5);
        let or67 = _mm256_or_si256(v6, v7);
        let all = _mm256_or_si256(_mm256_or_si256(or01, or23), _mm256_or_si256(or45, or67));
        _mm256_testz_si256(all, all) != 0
    }
}

/// Returns `true` iff every byte in the 256-byte `piece` is zero.
#[inline]
pub fn is_all_zero_256(piece: &[u8; PIECE_SIZE]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 support on this CPU.
            return unsafe { is_all_zero_256_avx2(piece) };
        }
    }
    is_all_zero_256_scalar(piece)
}

/// Returns `true` iff every byte in the 64 KiB `page` is zero (early-exiting on the first
/// non-zero 256-byte piece).
pub fn is_all_zero_64k(page: &[u8; PAGE_SIZE_USIZE]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            for i in 0..PIECES_PER_PAGE {
                let start = i * PIECE_SIZE;
                // SAFETY: `start + PIECE_SIZE <= PAGE_SIZE_USIZE` for `i < 256`.
                let piece: &[u8; PIECE_SIZE] =
                    unsafe { &*(page.as_ptr().add(start) as *const [u8; PIECE_SIZE]) };
                // SAFETY: Runtime feature check confirmed AVX2 support.
                if !unsafe { is_all_zero_256_avx2(piece) } {
                    return false;
                }
            }
            return true;
        }
    }
    for i in 0..PIECES_PER_PAGE {
        let start = i * PIECE_SIZE;
        let piece: &[u8; PIECE_SIZE] = page[start..start + PIECE_SIZE]
            .try_into()
            .expect("256-byte piece slice");
        if !is_all_zero_256_scalar(piece) {
            return false;
        }
    }
    true
}

/// Computes 8 per-32-byte inequality bitmasks (1 bit per byte where `a[i] != b[i]`), scalar.
pub fn diff_piece_masks_scalar(a: &[u8; PIECE_SIZE], b: &[u8; PIECE_SIZE]) -> [u32; 8] {
    let mut masks = [0u32; 8];
    for (chunk_idx, mask_slot) in masks.iter_mut().enumerate() {
        let base = chunk_idx * 32;
        let mut mask = 0u32;
        for bit in 0..32 {
            if a[base + bit] != b[base + bit] {
                mask |= 1u32 << bit;
            }
        }
        *mask_slot = mask;
    }
    masks
}

/// Computes 8 per-32-byte inequality bitmasks using AVX2 (`vpcmpeqb` + `vpmovmskb`).
///
/// # Safety
/// Caller must ensure the current CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn diff_piece_masks_avx2(a: &[u8; PIECE_SIZE], b: &[u8; PIECE_SIZE]) -> [u32; 8] {
    use core::arch::x86_64::*;

    let mut masks = [0u32; 8];
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    for (chunk_idx, mask_slot) in masks.iter_mut().enumerate() {
        let off = chunk_idx * 32;
        // SAFETY: `off + 32 <= 256` for `chunk_idx < 8`.
        let va = unsafe { _mm256_loadu_si256(pa.add(off) as *const __m256i) };
        // SAFETY: `off + 32 <= 256` for `chunk_idx < 8`.
        let vb = unsafe { _mm256_loadu_si256(pb.add(off) as *const __m256i) };
        let eq = _mm256_cmpeq_epi8(va, vb);
        let eq_mask = _mm256_movemask_epi8(eq) as u32;
        *mask_slot = !eq_mask;
    }
    masks
}

/// Computes exact maximal contiguous changed byte sub-ranges between two 256-byte pieces,
/// adding `base_offset` to each emitted [`ByteSubRange::offset`].
pub fn diff_piece_bytes(
    current: &[u8; PIECE_SIZE],
    baseline: &[u8; PIECE_SIZE],
    base_offset: u32,
    out: &mut SmallVec<[ByteSubRange; 8]>,
) {
    let masks = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime feature check confirmed AVX2 support.
                unsafe { diff_piece_masks_avx2(current, baseline) }
            } else {
                diff_piece_masks_scalar(current, baseline)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            diff_piece_masks_scalar(current, baseline)
        }
    };

    masks_to_subranges(&masks, base_offset, out);
}

/// Converts 8 per-32-byte difference bitmasks into maximal contiguous [`ByteSubRange`] runs.
pub fn masks_to_subranges(
    masks: &[u32; 8],
    base_offset: u32,
    out: &mut SmallVec<[ByteSubRange; 8]>,
) {
    let mut run_start: Option<u32> = None;

    for (chunk_idx, &chunk_mask) in masks.iter().enumerate() {
        let chunk_base = (chunk_idx as u32) * 32;
        if chunk_mask == 0 {
            if let Some(start) = run_start.take() {
                out.push(ByteSubRange {
                    offset: base_offset + start,
                    len: chunk_base - start,
                });
            }
            continue;
        }
        if chunk_mask == u32::MAX {
            if run_start.is_none() {
                run_start = Some(chunk_base);
            }
            continue;
        }

        let mut bit = 0u32;
        while bit < 32 {
            let shifted = chunk_mask >> bit;
            if shifted == 0 {
                if let Some(start) = run_start.take() {
                    out.push(ByteSubRange {
                        offset: base_offset + start,
                        len: chunk_base + bit - start,
                    });
                }
                break;
            }
            let zeros = shifted.trailing_zeros();
            if zeros > 0 {
                if let Some(start) = run_start.take() {
                    out.push(ByteSubRange {
                        offset: base_offset + start,
                        len: chunk_base + bit - start,
                    });
                }
                bit += zeros;
            }
            let ones = (!(chunk_mask >> bit)).trailing_zeros().min(32 - bit);
            if run_start.is_none() {
                run_start = Some(chunk_base + bit);
            }
            bit += ones;
        }
    }

    if let Some(start) = run_start {
        out.push(ByteSubRange {
            offset: base_offset + start,
            len: (PIECE_SIZE as u32) - start,
        });
    }
}

/// Cryptographic content digest (`blake3`) for page diagnostics & verification tooling.
#[inline]
pub fn page_content_digest(page: &[u8]) -> blake3::Hash {
    blake3::hash(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG for property tests (no external crate needed).
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn fill_bytes(&mut self, buf: &mut [u8]) {
            for chunk in buf.chunks_mut(8) {
                let v = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
        }
    }

    #[test]
    fn avx2_and_scalar_hash_and_diff_are_bit_exact() {
        let mut rng = Rng(0xdead_beef_cafe_babe);
        let mut a = [0u8; PIECE_SIZE];
        let mut b = [0u8; PIECE_SIZE];

        // Zero block and all-0xFF block edge cases first.
        for pattern in [0x00u8, 0xFFu8, 0xA5u8] {
            a.fill(pattern);
            let scalar = hash_piece_256_scalar(&a);
            assert_eq!(hash_piece_256(&a), scalar);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Feature check confirmed AVX2.
                let avx2 = unsafe { hash_piece_256_avx2(&a) };
                assert_eq!(avx2, scalar);
            }
        }

        // 512 randomized differential cases covering hashes and partial diffs across boundaries.
        for case in 0..512 {
            rng.fill_bytes(&mut a);
            b.copy_from_slice(&a);

            // Mutate between 0 and 12 random spans (including cross-32B boundaries).
            let num_edits = (rng.next_u64() % 13) as usize;
            for _ in 0..num_edits {
                let start = (rng.next_u64() as usize) % PIECE_SIZE;
                let max_len = (PIECE_SIZE - start).min(48);
                let len = 1 + ((rng.next_u64() as usize) % max_len);
                for byte in &mut b[start..start + len] {
                    *byte ^= ((rng.next_u64() & 0xFF) as u8).max(1);
                }
            }

            let h_a_scalar = hash_piece_256_scalar(&a);
            let h_b_scalar = hash_piece_256_scalar(&b);
            assert_eq!(hash_piece_256(&a), h_a_scalar);
            assert_eq!(hash_piece_256(&b), h_b_scalar);

            let masks_scalar = diff_piece_masks_scalar(&a, &b);

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: Feature check confirmed AVX2.
                unsafe {
                    assert_eq!(hash_piece_256_avx2(&a), h_a_scalar, "case {case} a");
                    assert_eq!(hash_piece_256_avx2(&b), h_b_scalar, "case {case} b");
                    assert_eq!(diff_piece_masks_avx2(&a, &b), masks_scalar, "case {case} diff");
                }
            }

            // Reconstruct `b` from `a` using only the emitted ByteSubRanges and verify exact equality.
            let mut ranges = SmallVec::<[ByteSubRange; 8]>::new();
            diff_piece_bytes(&b, &a, 0, &mut ranges);
            let mut recon = a;
            for r in &ranges {
                let s = r.offset as usize;
                let e = s + r.len as usize;
                recon[s..e].copy_from_slice(&b[s..e]);
            }
            assert_eq!(recon, b, "case {case} subrange reconstruction mismatch");
        }
    }

    #[test]
    fn single_bit_flip_changes_piece_hash() {
        let mut a = [0u8; PIECE_SIZE];
        let base_h = hash_piece_256(&a);
        for byte_idx in [0usize, 7, 31, 32, 127, 128, 255] {
            a[byte_idx] ^= 1;
            assert_ne!(hash_piece_256(&a), base_h, "byte {byte_idx} collision");
            a[byte_idx] ^= 1;
        }
        assert_ne!(page_content_digest(&a), page_content_digest(&[1u8; PIECE_SIZE]));
    }
}

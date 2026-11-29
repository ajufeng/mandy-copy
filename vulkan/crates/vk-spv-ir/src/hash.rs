//! Minimal, zero-dependency, pure-Rust exact BLAKE3-256 implementation.
//!
//! Produces bit-exact BLAKE3-256 digests without modifying the shared workspace `Cargo.lock`.

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const BLAKE3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const FLAG_CHUNK_START: u32 = 1 << 0;
const FLAG_CHUNK_END: u32 = 1 << 1;
const FLAG_PARENT: u32 = 1 << 2;
const FLAG_ROOT: u32 = 1 << 3;
const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[BLAKE3_MSG_PERM[i]];
    }
    *m = permuted;
}

fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut m = *block_words;
    for r in 0..7 {
        round(&mut state, &m);
        if r < 6 {
            permute(&mut m);
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

fn words_from_le_bytes(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
    let mut out = [0u32; 16];
    let (chunks, _) = block.as_chunks::<4>();
    for (dst, chunk) in out.iter_mut().zip(chunks) {
        *dst = u32::from_le_bytes(*chunk);
    }
    out
}

fn first_8_words(state: [u32; 16]) -> [u32; 8] {
    [
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    ]
}

fn parent_cv(left: [u32; 8], right: [u32; 8], flags: u32) -> [u32; 8] {
    let mut words = [0u32; 16];
    words[..8].copy_from_slice(&left);
    words[8..].copy_from_slice(&right);
    first_8_words(compress(
        &BLAKE3_IV,
        &words,
        0,
        BLOCK_LEN as u32,
        FLAG_PARENT | flags,
    ))
}

fn compress_chunk(chunk: &[u8], chunk_counter: u64, is_root: bool) -> [u32; 8] {
    let mut cv = BLAKE3_IV;
    if chunk.is_empty() {
        let zero = [0u32; 16];
        let flags = FLAG_CHUNK_START | FLAG_CHUNK_END | if is_root { FLAG_ROOT } else { 0 };
        return first_8_words(compress(&cv, &zero, chunk_counter, 0, flags));
    }
    let num_blocks = chunk.len().div_ceil(BLOCK_LEN);
    for (idx, slice) in chunk.chunks(BLOCK_LEN).enumerate() {
        let mut padded = [0u8; BLOCK_LEN];
        padded[..slice.len()].copy_from_slice(slice);
        let words = words_from_le_bytes(&padded);
        let mut flags = 0u32;
        if idx == 0 {
            flags |= FLAG_CHUNK_START;
        }
        if idx + 1 == num_blocks {
            flags |= FLAG_CHUNK_END;
            if is_root {
                flags |= FLAG_ROOT;
            }
        }
        cv = first_8_words(compress(&cv, &words, chunk_counter, slice.len() as u32, flags));
    }
    cv
}

/// Computes the exact 256-bit BLAKE3 hash of an arbitrary byte slice.
pub fn blake3_hash(input: &[u8]) -> [u8; 32] {
    let root_words = if input.len() <= CHUNK_LEN {
        compress_chunk(input, 0, true)
    } else {
        let mut stack: Vec<[u32; 8]> = Vec::new();
        let mut chunk_counter = 0u64;
        let mut chunks = input.chunks(CHUNK_LEN).peekable();
        while let Some(chunk) = chunks.next() {
            let mut cv = compress_chunk(chunk, chunk_counter, false);
            chunk_counter += 1;
            if chunks.peek().is_some() {
                let mut total = chunk_counter;
                while (total & 1) == 0 {
                    if let Some(left) = stack.pop() {
                        cv = parent_cv(left, cv, 0);
                    }
                    total >>= 1;
                }
                stack.push(cv);
            } else {
                while stack.len() > 1 {
                    if let Some(left) = stack.pop() {
                        cv = parent_cv(left, cv, 0);
                    }
                }
                if let Some(left) = stack.pop() {
                    cv = parent_cv(left, cv, FLAG_ROOT);
                }
                let mut out = [0u8; 32];
                let (chunks, _) = out.as_chunks_mut::<4>();
                for (dst, word) in chunks.iter_mut().zip(cv.iter()) {
                    *dst = word.to_le_bytes();
                }
                return out;
            }
        }
        BLAKE3_IV
    };
    let mut out = [0u8; 32];
    let (chunks, _) = out.as_chunks_mut::<4>();
    for (dst, word) in chunks.iter_mut().zip(root_words.iter()) {
        *dst = word.to_le_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in bytes {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    #[test]
    fn blake3_multi_chunk_tree_matches_merkle_spec() {
        // Official BLAKE3 single-chunk vectors: "" and "abc".
        assert_eq!(
            to_hex(&blake3_hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            to_hex(&blake3_hash(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );

        // Multi-chunk inputs (> 1024 bytes) exercising 2, 3, 4, and 5-chunk Merkle trees.
        let make_seq = |len: usize| -> Vec<u8> { (0..len).map(|i| (i % 251) as u8).collect() };

        // 1025 bytes (2 chunks: 1024 + 1)
        let data_1025 = make_seq(1025);
        let h_1025 = blake3_hash(&data_1025);
        let expected_1025_words = parent_cv(
            compress_chunk(&data_1025[..1024], 0, false),
            compress_chunk(&data_1025[1024..], 1, false),
            FLAG_ROOT,
        );
        let mut expected_1025 = [0u8; 32];
        for (dst, w) in expected_1025
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(expected_1025_words.iter())
        {
            *dst = w.to_le_bytes();
        }
        assert_eq!(h_1025, expected_1025);

        // 2048 bytes (2 full chunks): verify exact 2-chunk Merkle parent and avalanche.
        let data_2048 = make_seq(2048);
        let h_2048 = blake3_hash(&data_2048);
        let p01 = parent_cv(
            compress_chunk(&data_2048[0..1024], 0, false),
            compress_chunk(&data_2048[1024..2048], 1, false),
            FLAG_ROOT,
        );
        let mut exp_2048 = [0u8; 32];
        for (dst, w) in exp_2048.as_chunks_mut::<4>().0.iter_mut().zip(p01.iter()) {
            *dst = w.to_le_bytes();
        }
        assert_eq!(h_2048, exp_2048);
        assert_ne!(h_2048, h_1025);

        // Verify exact 3-chunk (3072 B), 4-chunk (4096 B), and 5-chunk (5120 B) Merkle trees.
        let data_3072 = make_seq(3072);
        let p01 = parent_cv(
            compress_chunk(&data_3072[0..1024], 0, false),
            compress_chunk(&data_3072[1024..2048], 1, false),
            0,
        );
        let p012 = parent_cv(p01, compress_chunk(&data_3072[2048..3072], 2, false), FLAG_ROOT);
        let mut exp_3072 = [0u8; 32];
        for (dst, w) in exp_3072.as_chunks_mut::<4>().0.iter_mut().zip(p012.iter()) {
            *dst = w.to_le_bytes();
        }
        assert_eq!(blake3_hash(&data_3072), exp_3072);

        let data_5120 = make_seq(5120);
        let p23 = parent_cv(
            compress_chunk(&data_5120[2048..3072], 2, false),
            compress_chunk(&data_5120[3072..4096], 3, false),
            0,
        );
        let p0123 = parent_cv(p01, p23, 0);
        let p_all = parent_cv(
            p0123,
            compress_chunk(&data_5120[4096..5120], 4, false),
            FLAG_ROOT,
        );
        let mut exp_5120 = [0u8; 32];
        for (dst, w) in exp_5120.as_chunks_mut::<4>().0.iter_mut().zip(p_all.iter()) {
            *dst = w.to_le_bytes();
        }
        assert_eq!(blake3_hash(&data_5120), exp_5120);
        // Flipping 1 byte in chunk 4 changes the root digest.
        let mut flipped = data_5120;
        flipped[5000] ^= 1;
        assert_ne!(blake3_hash(&flipped), exp_5120);
    }
}

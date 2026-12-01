//! A fast hasher for the translator's tables.
//!
//! The standard library's maps hash with SipHash, which is made to resist keys chosen by an
//! attacker and costs a few dozen cycles a key. The keys here are numbers the translator made
//! (values, blocks, types) of a program it is reading from the user's own files, so nothing
//! gains by that; in a sampling profile of the whole archive's translation SipHash was under a
//! frame of the translator in a fifth of the samples. [`crate::structure`] has long had its own
//! multiply-rotate hasher for the same reason; this is the one the other tables share.
//!
//! The hash is a multiplication per word, then a rotation that brings the best mixed bits (the
//! high ones, since a product only carries upward) to where the table takes its bucket from.
//! A table's iteration order depends on the hasher: use these for tables that are looked up, or
//! walked for a result that is the same in any order (`Lower::read_phis` is, a closure); a table
//! whose order reaches the output is sorted or kept in a `Vec` or a `BTreeMap`.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// [`HashMap`] with [`FxHasher`]; made with `FxHashMap::default()`, not `new()`.
pub(crate) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
/// [`HashSet`] with [`FxHasher`]; made with `FxHashSet::default()`, not `new()`.
pub(crate) type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

/// An odd constant with about as many ones as zeros, scattered (the golden ratio's bits would do
/// as well).
const K: u64 = 0xf135_7aea_2e62_a9c5;

#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = self.0.wrapping_add(word).wrapping_mul(K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            // The tail's length goes in with it, so that "a" and "a\0" differ.
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(word) ^ (rest.len() as u64) << 56);
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, Hash};

    fn hash_of<T: Hash + ?Sized>(x: &T) -> u64 {
        BuildHasherDefault::<FxHasher>::default().hash_one(x)
    }

    #[test]
    fn the_same_key_hashes_the_same_and_near_keys_differ() {
        assert_eq!(hash_of(&(1u32, 2u32)), hash_of(&(1u32, 2u32)));
        assert_ne!(hash_of(&(1u32, 2u32)), hash_of(&(2u32, 1u32)));
        assert_ne!(hash_of(&0u32), hash_of(&1u32));
        // A string is its bytes and a terminator: neither a prefix of another nor one with
        // zeros after it hashes alike.
        let names = ["", "a", "a\0", "a\0\0", "ab", "abcdefgh", "abcdefgh\0", "abcdefghi", "abcdefgh12345678"];
        for (i, a) in names.iter().enumerate() {
            for b in &names[i + 1..] {
                assert_ne!(hash_of(*a), hash_of(*b), "{a:?} and {b:?}");
            }
        }
        // Slices of numbers of unequal length (their length is hashed first).
        assert_ne!(hash_of(&[1u32, 2][..]), hash_of(&[1u32, 2, 0][..]));
        assert_ne!(hash_of(&Vec::<u32>::new()), hash_of(&vec![0u32]));
    }

    /// The tables take a bucket from the low bits and a tag from the top seven: keys that are
    /// small numbers, a number and a multiple of a power of two (the cases a product's weak low
    /// bits would clump), pairs and triples, spread over both as a hash of random words does:
    /// no bucket of 4,096 holds more than 3 times the mean, and every tag is used about as
    /// often as the others.
    #[test]
    fn small_number_keys_spread_over_buckets_and_tags() {
        fn check(name: &str, hashes: &[u64]) {
            let n = hashes.len();
            let mut buckets = vec![0u32; 4096];
            let mut tags = vec![0u32; 128];
            for &h in hashes {
                buckets[(h & 4095) as usize] += 1;
                tags[(h >> 57) as usize] += 1;
            }
            let mean = n as f64 / 4096.0;
            let most = f64::from(*buckets.iter().max().unwrap());
            assert!(most <= 3.0 * mean, "{name}: a bucket of {most} against a mean of {mean}");
            let (low, high) = (*tags.iter().min().unwrap(), *tags.iter().max().unwrap());
            let tag_mean = n as f64 / 128.0;
            assert!(
                f64::from(low) >= tag_mean / 2.0 && f64::from(high) <= tag_mean * 2.0,
                "{name}: tags from {low} to {high} against a mean of {tag_mean}"
            );
        }
        let n = 1u32 << 17;
        check("0..n", &(0..n).map(|i| hash_of(&i)).collect::<Vec<_>>());
        check("i * 4096", &(0..n).map(|i| hash_of(&(i << 12))).collect::<Vec<_>>());
        check("i * 65536 as u64", &(0..n).map(|i| hash_of(&(u64::from(i) << 16))).collect::<Vec<_>>());
        check(
            "(i % 512, i / 512)",
            &(0..n).map(|i| hash_of(&(i % 512, i / 512))).collect::<Vec<_>>(),
        );
        check(
            "(tag, i)",
            &(0..n).map(|i| hash_of(&(u8::try_from(i % 5).unwrap(), i / 5))).collect::<Vec<_>>(),
        );
        check(
            "(u8, i, i + 1)",
            &(0..n).map(|i| hash_of(&(1u8, i, i + 1))).collect::<Vec<_>>(),
        );
    }

    /// The maps behave as std's do (the hasher only chooses where an entry goes): a few
    /// thousand random inserts, lookups and removals against a `BTreeMap`.
    #[test]
    fn a_map_with_the_hasher_agrees_with_an_ordered_one() {
        use std::collections::BTreeMap;
        let mut fx = FxHashMap::<(u32, u8), u32>::default();
        let mut reference = BTreeMap::new();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for step in 0..20_000u32 {
            let r = next();
            let key = ((r % 1500) as u32, ((r >> 20) % 3) as u8);
            match (r >> 40) % 3 {
                0 => assert_eq!(fx.insert(key, step), reference.insert(key, step)),
                1 => assert_eq!(fx.remove(&key), reference.remove(&key)),
                _ => assert_eq!(fx.get(&key), reference.get(&key)),
            }
        }
        assert_eq!(fx.len(), reference.len());
        let mut set = FxHashSet::<String>::default();
        assert!(set.insert("x".to_owned()) && !set.insert("x".to_owned()) && set.contains("x"));
    }
}

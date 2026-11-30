//! Level 3 `PieceHashStore` (64 MiB default LRU-capped 256-byte piece hashes +
//! synchronized 64 KiB baselines for mixed GPU/CPU pages).
//!
//! Protected exclusively by `SubmitSnapshotLock` (Level 3). Evicts hashes of cold
//! `SharedClean` frames when memory exceeds `lru_cap_bytes` (default 64 MiB), while
//! preserving synchronized 64 KiB baselines for pages receiving partial GPU
//! `WriteValue` mirrors or GPU write-backs so neighboring CPU edits in the same
//! 256-byte piece are never clobbered.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::error::MemoryError;
use crate::simd_hash::{
    ByteSubRange, diff_piece_bytes, hash_page_64k, hash_piece_256, is_all_zero_256,
    is_all_zero_64k, zero_piece_256_hash,
};
use crate::va_map::{FrameHandle, PAGE_SIZE_USIZE, PIECE_SIZE, PIECES_PER_PAGE};

/// Default LRU memory cap for stored 256-byte piece hashes (64 MiB = 32,768 frames).
pub const DEFAULT_PIECE_HASH_LRU_CAP_BYTES: usize = 64 * 1024 * 1024;

/// Size in bytes of one per-frame piece-hash table (`256 * 8 = 2 KiB`).
pub const HASH_TABLE_BYTES_PER_FRAME: usize = PIECES_PER_PAGE * core::mem::size_of::<u64>();

struct HashEntry {
    hashes: Box<[u64; PIECES_PER_PAGE]>,
    stamp: u64,
}

/// Level 3 store of per-frame 256-byte piece hashes and synchronized mixed-page baselines.
pub struct PieceHashStore {
    hashes: FxHashMap<FrameHandle, HashEntry>,
    baselines: FxHashMap<FrameHandle, Box<[u8; PAGE_SIZE_USIZE]>>,
    /// Frames that have ever had non-zero data uploaded or GPU-written (never LRU-evicted;
    /// purged strictly when the `FrameHandle` itself is freed/recycled). Ensures lazy
    /// zero-page elision ONLY applies to brand-new never-populated frames, never to frames
    /// whose hash table was LRU-evicted after earlier non-zero writes.
    ever_nonzero: FxHashSet<FrameHandle>,
    lru_queue: VecDeque<(FrameHandle, u64)>,
    next_stamp: u64,
    lru_cap_bytes: usize,
    evictions: u64,
}

impl PieceHashStore {
    /// Creates a new `PieceHashStore` with the given hash-table memory cap in bytes.
    pub fn new(lru_cap_bytes: usize) -> Self {
        Self {
            hashes: FxHashMap::default(),
            baselines: FxHashMap::default(),
            ever_nonzero: FxHashSet::default(),
            lru_queue: VecDeque::new(),
            next_stamp: 1,
            lru_cap_bytes: lru_cap_bytes.max(HASH_TABLE_BYTES_PER_FRAME),
            evictions: 0,
        }
    }

    /// Creates a `PieceHashStore` with the default 64 MiB LRU cap.
    pub fn with_default_cap() -> Self {
        Self::new(DEFAULT_PIECE_HASH_LRU_CAP_BYTES)
    }

    /// Returns the bytes currently consumed by piece-hash tables (`hashes.len() * 2048`).
    #[inline]
    pub fn hash_bytes_used(&self) -> usize {
        self.hashes.len() * HASH_TABLE_BYTES_PER_FRAME
    }

    /// Returns the bytes currently consumed by synchronized 64 KiB mixed-page baselines.
    #[inline]
    pub fn baseline_bytes_used(&self) -> usize {
        self.baselines.len() * PAGE_SIZE_USIZE
    }

    /// Returns total bytes consumed by BOTH piece-hash tables AND 64 KiB baselines.
    #[inline]
    pub fn total_bytes_used(&self) -> usize {
        self.hash_bytes_used() + self.baseline_bytes_used()
    }

    /// Returns the current length of the internal LRU queue (for diagnostics/tests).
    #[inline]
    pub fn lru_queue_len(&self) -> usize {
        self.lru_queue.len()
    }

    /// Returns the configured LRU cap for hash tables.
    #[inline]
    pub fn lru_cap_bytes(&self) -> usize {
        self.lru_cap_bytes
    }

    /// Returns the number of cached piece-hash tables.
    #[inline]
    pub fn hash_entry_count(&self) -> usize {
        self.hashes.len()
    }

    /// Returns the number of cached synchronized baselines.
    #[inline]
    pub fn baseline_entry_count(&self) -> usize {
        self.baselines.len()
    }

    /// Returns total LRU evictions performed so far.
    #[inline]
    pub fn eviction_count(&self) -> u64 {
        self.evictions
    }

    /// Returns `true` if `handle` currently has a synchronized mixed-page baseline.
    #[inline]
    pub fn has_baseline(&self, handle: FrameHandle) -> bool {
        self.baselines.contains_key(&handle)
    }

    /// Returns a reference to `handle`'s baseline image if present.
    #[inline]
    pub fn baseline(&self, handle: FrameHandle) -> Option<&[u8; PAGE_SIZE_USIZE]> {
        self.baselines.get(&handle).map(|b| b.as_ref())
    }

    /// Returns `true` if `handle` has ever had non-zero data uploaded or GPU-written.
    #[inline]
    pub fn was_ever_nonzero(&self, handle: FrameHandle) -> bool {
        self.ever_nonzero.contains(&handle)
    }

    /// Returns the number of tracked frames that have ever carried non-zero data.
    #[inline]
    pub fn ever_nonzero_count(&self) -> usize {
        self.ever_nonzero.len()
    }

    /// Removes all hash and baseline state for a freed/reused physical frame.
    pub fn remove_frame(&mut self, handle: FrameHandle) {
        self.hashes.remove(&handle);
        self.baselines.remove(&handle);
        self.ever_nonzero.remove(&handle);
    }

    /// Installs (or replaces) the synchronized 64 KiB baseline for a mixed GPU/CPU frame
    /// and computes its frontier 256-byte piece hashes strictly from `page`.
    pub fn install_baseline(&mut self, handle: FrameHandle, page: &[u8; PAGE_SIZE_USIZE]) {
        let mut baseline = Box::new([0u8; PAGE_SIZE_USIZE]);
        baseline.copy_from_slice(page);
        let mut h = Box::new([0u64; PIECES_PER_PAGE]);
        hash_page_64k(&baseline, &mut h);
        let stamp = self.bump_stamp(handle);
        self.ever_nonzero.insert(handle);
        self.baselines.insert(handle, baseline);
        self.hashes.insert(handle, HashEntry { hashes: h, stamp });
    }

    /// Patches ONLY `offset..offset+gpu_bytes.len()` inside `baselines[handle]` when a
    /// GPU `WriteValue` or readback retires, and recomputes affected piece hashes strictly
    /// from `baselines` (never from live CPU memory) so concurrent CPU edits to neighboring
    /// words in the same 256-byte piece remain visible to the next submission diff.
    pub fn patch_baseline_from_gpu(
        &mut self,
        handle: FrameHandle,
        offset: usize,
        gpu_bytes: &[u8],
    ) -> Result<(), MemoryError> {
        let end = offset
            .checked_add(gpu_bytes.len())
            .ok_or(MemoryError::RangeOutOfBounds {
                offset,
                len: gpu_bytes.len(),
                limit: PAGE_SIZE_USIZE,
            })?;
        if end > PAGE_SIZE_USIZE {
            return Err(MemoryError::RangeOutOfBounds {
                offset,
                len: gpu_bytes.len(),
                limit: PAGE_SIZE_USIZE,
            });
        }
        if gpu_bytes.is_empty() {
            return Ok(());
        }

        self.ever_nonzero.insert(handle);
        let baseline = self
            .baselines
            .entry(handle)
            .or_insert_with(|| Box::new([0u8; PAGE_SIZE_USIZE]));
        baseline[offset..end].copy_from_slice(gpu_bytes);

        let first_piece = offset / PIECE_SIZE;
        let last_piece = (end - 1) / PIECE_SIZE;

        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1).max(1);
        self.lru_queue.push_back((handle, stamp));

        let entry = self.hashes.entry(handle).or_insert_with(|| {
            let mut h = Box::new([0u64; PIECES_PER_PAGE]);
            hash_page_64k(baseline, &mut h);
            HashEntry { hashes: h, stamp }
        });
        entry.stamp = stamp;

        for p in first_piece..=last_piece {
            let p_start = p * PIECE_SIZE;
            let piece: &[u8; PIECE_SIZE] = baseline[p_start..p_start + PIECE_SIZE]
                .try_into()
                .expect("256-byte piece slice");
            entry.hashes[p] = hash_piece_256(piece);
        }

        Ok(())
    }

    /// Diffs `live_page` against `PieceHashStore`, appending exact changed sub-ranges to
    /// `out_ranges` and updating frontier hashes (and `baselines` if present) to match
    /// the submission-time bytes.
    ///
    /// - If `handle` has a synchronized `baseline`, emits **exact changed byte sub-ranges**
    ///   (preserving any un-edited bytes in the same 256-byte piece!).
    /// - Otherwise, emits coalesced changed 256-byte piece runs.
    /// - If `handle` has no cached hash table (first touch or previously evicted), hashes
    ///   the full page and emits `0..65536`.
    pub fn diff_frame_and_update(
        &mut self,
        handle: FrameHandle,
        live_page: &[u8; PAGE_SIZE_USIZE],
        out_ranges: &mut Vec<ByteSubRange>,
    ) {
        // Path 1: Synchronized mixed GPU/CPU baseline -> exact changed byte sub-ranges.
        if self.baselines.contains_key(&handle) {
            let stamp = self.bump_stamp(handle);
            let baseline = self.baselines.get_mut(&handle).expect("checked baseline");
            let entry = self.hashes.entry(handle).or_insert_with(|| {
                let mut h = Box::new([0u64; PIECES_PER_PAGE]);
                hash_page_64k(baseline, &mut h);
                HashEntry { hashes: h, stamp }
            });
            entry.stamp = stamp;

            let mut piece_ranges = SmallVec::<[ByteSubRange; 8]>::new();
            for p in 0..PIECES_PER_PAGE {
                let p_start = p * PIECE_SIZE;
                let live_piece: &[u8; PIECE_SIZE] = live_page[p_start..p_start + PIECE_SIZE]
                    .try_into()
                    .expect("256-byte live piece");
                let base_piece: &[u8; PIECE_SIZE] = baseline[p_start..p_start + PIECE_SIZE]
                    .try_into()
                    .expect("256-byte baseline piece");

                let live_h = hash_piece_256(live_piece);
                if live_h == entry.hashes[p] && live_piece == base_piece {
                    continue;
                }

                piece_ranges.clear();
                diff_piece_bytes(live_piece, base_piece, p_start as u32, &mut piece_ranges);
                for range in &piece_ranges {
                    push_coalesced(out_ranges, *range);
                    let s = range.offset as usize;
                    let e = s + range.len as usize;
                    baseline[s..e].copy_from_slice(&live_page[s..e]);
                }
                entry.hashes[p] = live_h;
            }
            return;
        }

        // Path 2: Existing piece-hash table -> emit coalesced changed 256-byte pieces.
        if self.hashes.contains_key(&handle) {
            let stamp = self.bump_stamp(handle);
            let entry = self.hashes.get_mut(&handle).expect("checked hash entry");
            entry.stamp = stamp;
            for p in 0..PIECES_PER_PAGE {
                let p_start = p * PIECE_SIZE;
                let live_piece: &[u8; PIECE_SIZE] = live_page[p_start..p_start + PIECE_SIZE]
                    .try_into()
                    .expect("256-byte live piece");
                let live_h = hash_piece_256(live_piece);
                if live_h != entry.hashes[p] {
                    entry.hashes[p] = live_h;
                    push_coalesced(
                        out_ranges,
                        ByteSubRange {
                            offset: p_start as u32,
                            len: PIECE_SIZE as u32,
                        },
                    );
                }
            }
            return;
        }

        // Path 3a: Brand-new frame that has NEVER had non-zero data uploaded or GPU-written.
        // Freshly bound sparse BackingSlots start zeroed, so elide all-zero pages and all-zero
        // 256-byte pieces without allocating hash tables or staging bytes.
        if !self.ever_nonzero.contains(&handle) {
            if is_all_zero_64k(live_page) {
                return;
            }
            self.ever_nonzero.insert(handle);
            let stamp = self.bump_stamp(handle);
            let zero_h = zero_piece_256_hash();
            let mut h = Box::new([zero_h; PIECES_PER_PAGE]);
            for p in 0..PIECES_PER_PAGE {
                let p_start = p * PIECE_SIZE;
                let live_piece: &[u8; PIECE_SIZE] = live_page[p_start..p_start + PIECE_SIZE]
                    .try_into()
                    .expect("256-byte live piece");
                if !is_all_zero_256(live_piece) {
                    h[p] = hash_piece_256(live_piece);
                    push_coalesced(
                        out_ranges,
                        ByteSubRange {
                            offset: p_start as u32,
                            len: PIECE_SIZE as u32,
                        },
                    );
                }
            }
            self.hashes.insert(handle, HashEntry { hashes: h, stamp });
            return;
        }

        // Path 3b: Previously populated frame whose hash entry was LRU-evicted -> conservatively
        // hash all 256 pieces and emit full 64 KiB page so zero-overwrites are never skipped.
        let stamp = self.bump_stamp(handle);
        let mut h = Box::new([0u64; PIECES_PER_PAGE]);
        hash_page_64k(live_page, &mut h);
        self.hashes.insert(handle, HashEntry { hashes: h, stamp });
        out_ranges.push(ByteSubRange {
            offset: 0,
            len: PAGE_SIZE_USIZE as u32,
        });
    }

    /// Performs CPU-wins conflict merge of a completed GPU readback against `baselines[handle]`
    /// (§3.10 Quirk #8).
    ///
    /// For every byte where `gpu_readback[i] != baseline[i]`:
    /// - If CPU did NOT concurrently modify byte `i` (`live_cpu[i] == baseline[i]`), writes
    ///   `gpu_readback[i]` into `live_cpu[i]` and updates `baseline[i] = gpu_readback[i]`.
    /// - If CPU DID concurrently modify byte `i` (`live_cpu[i] != baseline[i]`), CPU wins:
    ///   `live_cpu[i]` is preserved untouched, while `baseline[i]` is updated to
    ///   `gpu_readback[i]` so the next submission diff detects and uploads CPU's edit!
    ///
    /// Recomputes affected piece hashes strictly from `baselines` and returns the exact
    /// byte ranges written into `live_cpu`.
    pub fn merge_gpu_readback_cpu_wins(
        &mut self,
        handle: FrameHandle,
        gpu_readback: &[u8; PAGE_SIZE_USIZE],
        live_cpu: &mut [u8; PAGE_SIZE_USIZE],
    ) -> Vec<ByteSubRange> {
        let mut merged_to_cpu = Vec::new();
        self.ever_nonzero.insert(handle);
        let baseline = self.baselines.entry(handle).or_insert_with(|| {
            let mut b = Box::new([0u8; PAGE_SIZE_USIZE]);
            b.copy_from_slice(live_cpu);
            b
        });

        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1).max(1);
        self.lru_queue.push_back((handle, stamp));

        let entry = self.hashes.entry(handle).or_insert_with(|| {
            let mut h = Box::new([0u64; PIECES_PER_PAGE]);
            hash_page_64k(baseline, &mut h);
            HashEntry { hashes: h, stamp }
        });
        entry.stamp = stamp;

        let mut piece_diffs = SmallVec::<[ByteSubRange; 8]>::new();
        for p in 0..PIECES_PER_PAGE {
            let p_start = p * PIECE_SIZE;
            let gpu_piece: &[u8; PIECE_SIZE] = gpu_readback[p_start..p_start + PIECE_SIZE]
                .try_into()
                .expect("256-byte gpu piece");
            let base_piece: &[u8; PIECE_SIZE] = baseline[p_start..p_start + PIECE_SIZE]
                .try_into()
                .expect("256-byte baseline piece");

            piece_diffs.clear();
            diff_piece_bytes(gpu_piece, base_piece, p_start as u32, &mut piece_diffs);
            if piece_diffs.is_empty() {
                continue;
            }

            for range in &piece_diffs {
                let s = range.offset as usize;
                let e = s + range.len as usize;
                let mut run_start: Option<usize> = None;
                for i in s..e {
                    if live_cpu[i] == baseline[i] {
                        live_cpu[i] = gpu_readback[i];
                        if run_start.is_none() {
                            run_start = Some(i);
                        }
                    } else if let Some(rs) = run_start.take() {
                        push_coalesced(
                            &mut merged_to_cpu,
                            ByteSubRange {
                                offset: rs as u32,
                                len: (i - rs) as u32,
                            },
                        );
                    }
                    // Always advance baseline to what the GPU wrote so any CPU-wins byte
                    // still differs (`live_cpu[i] != baseline[i]`) on the next submission.
                    baseline[i] = gpu_readback[i];
                }
                if let Some(rs) = run_start {
                    push_coalesced(
                        &mut merged_to_cpu,
                        ByteSubRange {
                            offset: rs as u32,
                            len: (e - rs) as u32,
                        },
                    );
                }
            }

            let updated_base: &[u8; PIECE_SIZE] = baseline[p_start..p_start + PIECE_SIZE]
                .try_into()
                .expect("256-byte updated baseline piece");
            entry.hashes[p] = hash_piece_256(updated_base);
        }

        merged_to_cpu
    }

    /// Purges all dead or stale-generation frames (BOTH piece hashes AND 64 KiB baselines)
    /// for which `is_live(handle)` returns `false`.
    pub fn purge_dead_frames<F>(&mut self, mut is_live: F)
    where
        F: FnMut(FrameHandle) -> bool,
    {
        self.hashes.retain(|&h, _| is_live(h));
        self.baselines.retain(|&h, _| is_live(h));
        self.ever_nonzero.retain(|&h| is_live(h));
        self.compact_lru_queue_if_needed();
    }

    /// Enforces `lru_cap_bytes` across total memory (piece hashes + 64 KiB baselines)
    /// in LRU order, and compacts stale `lru_queue` records even when below cap.
    ///
    /// Eviction order:
    /// 1. Cold `SharedClean` non-baseline hash tables;
    /// 2. Oldest non-baseline hash tables;
    /// 3. Cold `SharedClean` baselines (plus their hashes) if baselines alone exceed cap;
    /// 4. Oldest remaining baselines as last resort to enforce strict bounded memory.
    pub fn evict_to_cap<F>(&mut self, mut is_cold_clean: F)
    where
        F: FnMut(FrameHandle) -> bool,
    {
        if self.total_bytes_used() <= self.lru_cap_bytes {
            self.compact_lru_queue_if_needed();
            return;
        }

        // Pass 1: evict cold SharedClean frames without active baselines.
        let mut deferred = VecDeque::new();
        while self.total_bytes_used() > self.lru_cap_bytes {
            let Some((handle, stamp)) = self.lru_queue.pop_front() else {
                break;
            };
            let Some(entry) = self.hashes.get(&handle) else {
                continue;
            };
            if entry.stamp != stamp {
                continue;
            }
            if !self.baselines.contains_key(&handle) && is_cold_clean(handle) {
                self.hashes.remove(&handle);
                self.evictions += 1;
            } else {
                deferred.push_back((handle, stamp));
            }
        }

        // Pass 2: evict oldest deferred non-baseline hash entries.
        let mut baseline_deferred = VecDeque::new();
        while self.total_bytes_used() > self.lru_cap_bytes {
            let Some((handle, stamp)) = deferred.pop_front() else {
                break;
            };
            let Some(entry) = self.hashes.get(&handle) else {
                continue;
            };
            if entry.stamp != stamp {
                continue;
            }
            if !self.baselines.contains_key(&handle) {
                self.hashes.remove(&handle);
                self.evictions += 1;
            } else {
                baseline_deferred.push_back((handle, stamp));
            }
        }

        // Pass 3: if baselines themselves exceed `lru_cap_bytes`, evict cold SharedClean
        // baselines first, then oldest baselines to strictly bound total memory.
        let mut hot_baselines = VecDeque::new();
        while self.total_bytes_used() > self.lru_cap_bytes {
            let Some((handle, stamp)) = baseline_deferred.pop_front() else {
                break;
            };
            if !self.baselines.contains_key(&handle) {
                continue;
            }
            if is_cold_clean(handle) {
                self.baselines.remove(&handle);
                self.hashes.remove(&handle);
                self.evictions += 1;
            } else {
                hot_baselines.push_back((handle, stamp));
            }
        }

        while self.total_bytes_used() > self.lru_cap_bytes {
            let Some((handle, _)) = hot_baselines.pop_front() else {
                break;
            };
            if self.baselines.remove(&handle).is_some() {
                self.hashes.remove(&handle);
                self.evictions += 1;
            }
        }

        // Restore surviving deferred entries in order.
        while let Some(item) = hot_baselines.pop_back() {
            self.lru_queue.push_front(item);
        }
        while let Some(item) = baseline_deferred.pop_back() {
            self.lru_queue.push_front(item);
        }
        while let Some(item) = deferred.pop_back() {
            self.lru_queue.push_front(item);
        }

        self.compact_lru_queue_if_needed();
    }

    fn compact_lru_queue_if_needed(&mut self) {
        let live_entries = self.hashes.len().max(self.baselines.len());
        let limit = live_entries.saturating_mul(4).max(256);
        if self.lru_queue.len() > limit {
            self.lru_queue
                .retain(|(h, s)| self.hashes.get(h).is_some_and(|e| e.stamp == *s));
        }
    }

    fn bump_stamp(&mut self, handle: FrameHandle) -> u64 {
        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1).max(1);
        self.lru_queue.push_back((handle, stamp));
        stamp
    }
}

#[inline]
fn push_coalesced(out: &mut Vec<ByteSubRange>, next: ByteSubRange) {
    if let Some(last) = out.last_mut()
        && last.offset + last.len == next.offset
    {
        last.len += next.len;
        return;
    }
    out.push(next);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::va_map::PhysFrameId;

    #[test]
    fn synchronized_baseline_preserves_neighbor_cpu_edits_and_gpu_writes() {
        let mut store = PieceHashStore::with_default_cap();
        let h = FrameHandle::new(PhysFrameId(3), 1);

        let mut live = [0u8; PAGE_SIZE_USIZE];
        store.install_baseline(h, &live);

        // Concurrent CPU writes bytes 16..20 while GPU WriteValue writes bytes 0..8
        // in the SAME 256-byte piece (piece 0).
        live[16..20].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());

        // GPU WriteValue retires: mirror 0..8 into live memory AND patch ONLY 0..8 in baseline.
        let gpu_val = 0x1122_3344_5566_7788u64.to_le_bytes();
        live[0..8].copy_from_slice(&gpu_val);
        store.patch_baseline_from_gpu(h, 0, &gpu_val).unwrap();

        // Next submission diff MUST emit ONLY bytes 16..20 (never clobbering 0..8!).
        let mut ranges = Vec::new();
        store.diff_frame_and_update(h, &live, &mut ranges);
        assert_eq!(ranges, vec![ByteSubRange { offset: 16, len: 4 }]);

        // Subsequent diff with no edits emits nothing.
        ranges.clear();
        store.diff_frame_and_update(h, &live, &mut ranges);
        assert!(ranges.is_empty());
    }

    #[test]
    fn cpu_wins_gpu_readback_merge() {
        let mut store = PieceHashStore::with_default_cap();
        let h = FrameHandle::new(PhysFrameId(9), 2);

        let initial = [0x10u8; PAGE_SIZE_USIZE];
        store.install_baseline(h, &initial);

        let mut live_cpu = initial;
        let mut gpu_readback = initial;

        // GPU modified bytes 4..8 and 10..14; CPU concurrently modified bytes 10..12.
        gpu_readback[4..8].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
        gpu_readback[10..14].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
        live_cpu[10..12].copy_from_slice(&[0xFE, 0xED]);

        let merged = store.merge_gpu_readback_cpu_wins(h, &gpu_readback, &mut live_cpu);
        assert_eq!(
            merged,
            vec![
                ByteSubRange { offset: 4, len: 4 },
                ByteSubRange { offset: 12, len: 2 }
            ]
        );
        assert_eq!(&live_cpu[4..8], &[0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(&live_cpu[10..12], &[0xFE, 0xED]); // CPU won!
        assert_eq!(&live_cpu[12..14], &[0x03, 0x04]); // GPU won!

        // Next submission diff emits ONLY CPU's winning bytes 10..12 to upload back to GPU.
        let mut next_upload = Vec::new();
        store.diff_frame_and_update(h, &live_cpu, &mut next_upload);
        assert_eq!(next_upload, vec![ByteSubRange { offset: 10, len: 2 }]);
    }

    #[test]
    fn lru_cap_evicts_cold_frames_strictly_within_budget() {
        // Cap to 4 frames (8 KiB).
        let mut store = PieceHashStore::new(4 * HASH_TABLE_BYTES_PER_FRAME);
        let page = [0x42u8; PAGE_SIZE_USIZE];
        let mut ranges = Vec::new();

        for i in 0..10u32 {
            let h = FrameHandle::new(PhysFrameId(i), 1);
            ranges.clear();
            store.diff_frame_and_update(h, &page, &mut ranges);
            store.evict_to_cap(|_| true);
            assert!(store.hash_bytes_used() <= store.lru_cap_bytes());
        }
        assert_eq!(store.hash_entry_count(), 4);
        assert_eq!(store.eviction_count(), 6);
    }
}

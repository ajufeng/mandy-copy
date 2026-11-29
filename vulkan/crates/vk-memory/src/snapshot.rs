//! Submission-point async snapshot engine (`capture_submission_snapshot`),
//! batched cold page arming (`arm_cold_mapped_frames`), and hot/cold `TitleWritePolicy`
//! (`kPromote = 6/8`, `kProbe = 32`) with exact clean-interval decay.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::address_space::{AddressSpace, PrivateRegion};
use crate::error::MemoryError;
use crate::lock::{ProtectStripeGuard, SubmitCreditPermit};
use crate::piece_hash::PieceHashStore;
use crate::radix::{FrameState, VaLeaf, WATCH_FLAG_IS_HOT};
use crate::section::SectionView;
use crate::snapshot_ring::{
    DeltaSpan, SnapshotDelta, SnapshotPayload, SnapshotRing, SubmissionSnapshot,
};
use crate::va_map::{
    FrameHandle, MappingLease, PAGE_SIZE, PAGE_SIZE_USIZE, PhysFrameId, align_down_page,
    va_stripe_index,
};

/// Maximum cold dirty `MEM_MAPPED` frames armed in a single submission pass.
pub const MAX_COLD_ARM_FRAMES_PER_SUBMIT: usize = 64;

/// Maximum contiguous pages in a single coalesced `VirtualProtect` batch (512 KiB = 8 stripes).
pub const MAX_ARM_RUN_PAGES: usize = 8;

/// Default rolling 8-interval write threshold for promoting a `MEM_MAPPED` frame to `IS_HOT`.
pub const DEFAULT_HOT_PROMOTE_THRESHOLD: u8 = 6;

/// Default interval between hot-page cold-demotion probes (`kProbe = 32`).
pub const DEFAULT_HOT_PROBE_INTERVAL: u32 = 32;

/// Default maximum intra-frame hot set before adaptively tightening `kPromote` from 6/8 to 7/8.
pub const DEFAULT_HOT_SET_SOFT_CAP: usize = 24;

/// Telemetry counters recorded by the submission-snapshot & coherence engine (§3.3, §4.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoherenceTelemetry {
    /// Number of fast clean submissions (`has_pending_work == false`).
    pub clean_submits: u64,
    /// Number of submissions that scanned dirty or hot frames.
    pub dirty_submits: u64,
    /// Total 64 KiB page scans performed across submissions.
    pub page_scans: u64,
    /// Total coalesced `VirtualProtect(RO)` batch calls issued.
    pub batched_protect_calls: u64,
    /// Total failed `VirtualProtect(RO)` attempts (frames left dirty, never falsely guarded).
    pub arm_failures: u64,
    /// Total bytes written into `SnapshotRing`.
    pub snapshot_ring_bytes_written: u64,
    /// Count of fallback heap allocations when `SnapshotRing` was saturated.
    pub snapshot_overflow_count: u64,
    /// Current number of promoted intra-frame hot mapped frames.
    pub active_hot_frames: usize,
}

/// Hot/cold `MEM_MAPPED` classification policy (`kPromote = 6/8`, `kProbe = 32`) with
/// adaptive tightening when the intra-frame hot set exceeds `hot_set_soft_cap`.
#[derive(Clone, Debug)]
pub struct TitleWritePolicy {
    /// Base popcount threshold over 8-bit `hot_history` (default 6 of 8; >8 disables promotion).
    pub k_promote: u8,
    /// Probe interval in submissions for demoting inactive hot frames (default 32).
    pub k_probe: u32,
    /// Soft cap on promoted hot frames before tightening threshold to `7/8`.
    pub hot_set_soft_cap: usize,
    /// Cap on cold dirty frames armed per submission (default 64).
    pub max_cold_arm_per_submit: usize,
    /// Current submission counter.
    pub submit_index: u64,
}

impl Default for TitleWritePolicy {
    fn default() -> Self {
        Self {
            k_promote: DEFAULT_HOT_PROMOTE_THRESHOLD,
            k_probe: DEFAULT_HOT_PROBE_INTERVAL,
            hot_set_soft_cap: DEFAULT_HOT_SET_SOFT_CAP,
            max_cold_arm_per_submit: MAX_COLD_ARM_FRAMES_PER_SUBMIT,
            submit_index: 0,
        }
    }
}

impl TitleWritePolicy {
    /// Effective promotion threshold, tightening `6/8 -> 7/8` if hot set exceeds soft cap.
    /// Values `> 8` explicitly disable promotion (useful for forcing cold-arming stress tests).
    #[inline]
    pub fn effective_promote_threshold(&self, current_hot_count: usize) -> u8 {
        if self.k_promote > 8 {
            return self.k_promote;
        }
        if current_hot_count > self.hot_set_soft_cap {
            self.k_promote.saturating_add(1).min(8)
        } else {
            self.k_promote
        }
    }

    /// Updates a frame's 8-bit rolling `hot_history` bitmap across `elapsed_intervals`
    /// (`>= 1`) submissions, decaying `elapsed_intervals - 1` clean intervals as `0` bits
    /// before shifting in `was_written`.
    #[inline]
    pub fn record_interval_with_decay(
        &self,
        prev_history: u8,
        elapsed_intervals: u64,
        was_written: bool,
        current_hot_count: usize,
    ) -> (u8, bool) {
        let gap_zeros = elapsed_intervals.saturating_sub(1);
        let decayed = if gap_zeros >= 8 {
            0u8
        } else {
            prev_history.wrapping_shl(gap_zeros as u32)
        };
        let next = (decayed << 1) | u8::from(was_written);
        let threshold = self.effective_promote_threshold(current_hot_count);
        let should_be_hot = (next.count_ones() as u8) >= threshold;
        (next, should_be_hot)
    }

    /// Convenience single-interval update (`elapsed_intervals = 1`).
    #[inline]
    pub fn record_interval(
        &self,
        prev_history: u8,
        was_written: bool,
        current_hot_count: usize,
    ) -> (u8, bool) {
        self.record_interval_with_decay(prev_history, 1, was_written, current_hot_count)
    }

    /// Returns `true` if this submission is a periodic hot-page probe interval (`kProbe = 32`).
    #[inline]
    pub fn is_probe_interval(&self) -> bool {
        self.k_probe > 0 && self.submit_index.is_multiple_of(self.k_probe as u64)
    }
}

/// Level 3 state owned under `AddressSpace::snapshot` (`SubmitSnapshotLock`).
pub(crate) struct SnapshotState {
    pub piece_hashes: PieceHashStore,
    pub ring: SnapshotRing,
    pub policy: TitleWritePolicy,
    pub last_submitted_space_seq: u64,
    pub telemetry: CoherenceTelemetry,
    /// Per-frame last `submit_index` at which `hot_history` was updated (enables exact
    /// clean-interval decay without scanning cold untouched frames).
    last_history_submit: FxHashMap<FrameHandle, u64>,
    /// Reusable 64 KiB scratch buffer avoiding per-submit heap allocations.
    page_buf: Box<[u8; PAGE_SIZE_USIZE]>,
    staging_scratch: Vec<u8>,
}

impl SnapshotState {
    pub fn try_new(lru_cap_bytes: usize, ring_bytes: usize) -> Result<Self, MemoryError> {
        Ok(Self {
            piece_hashes: PieceHashStore::new(lru_cap_bytes),
            ring: SnapshotRing::try_new(ring_bytes)?,
            policy: TitleWritePolicy::default(),
            last_submitted_space_seq: 0,
            telemetry: CoherenceTelemetry::default(),
            last_history_submit: FxHashMap::default(),
            page_buf: Box::new([0u8; PAGE_SIZE_USIZE]),
            staging_scratch: Vec::new(),
        })
    }
}

/// Alias metadata snapshotted atomically under the Level 5 read lock so `mapping_gen`
/// and `reservation_id` always match (never coalescing across disjoint reservations).
#[derive(Clone, Copy)]
struct SnapshottedAlias {
    va: u64,
    reservation_id: u32,
    mapping_gen: u32,
    orig_exec: bool,
    leaf_matched: bool,
}

struct CandidateFrame {
    handle: FrameHandle,
    section: Option<Arc<SectionView>>,
    aliases: SmallVec<[SnapshottedAlias; 2]>,
    is_mem_mapped: bool,
    was_dirty: bool,
    was_hot: bool,
}

#[derive(Clone, Copy)]
struct AliasArmItem {
    va: u64,
    reservation_id: u32,
    orig_exec: bool,
    frame_idx_in_batch: usize,
    frame_id: PhysFrameId,
    expected_gen: u32,
}

impl AddressSpace {
    /// Returns a snapshot of current Level 3 coherence telemetry counters.
    pub fn coherence_telemetry(&self) -> CoherenceTelemetry {
        self.snapshot.lock().telemetry
    }

    /// Configures the hot/cold [`TitleWritePolicy`] under Level 3.
    pub fn set_write_policy(&self, policy: TitleWritePolicy) {
        self.snapshot.lock().policy = policy;
    }

    /// Installs a synchronized 64 KiB baseline for a mixed GPU/CPU frame (`HAS_WRITE_VALUE` /
    /// `GpuPreferred`) under Level 3.
    pub fn install_mixed_page_baseline(&self, handle: FrameHandle) -> Result<(), MemoryError> {
        let mut snap = self.snapshot.lock();
        let section = {
            let meta = self.meta.read();
            let frame = meta
                .frames
                .get(handle.id.index())
                .and_then(|f| f.as_ref())
                .filter(|f| f.frame_gen == handle.frame_gen)
                .ok_or(MemoryError::InvalidFrame {
                    frame_id: handle.id.0,
                    frame_gen: handle.frame_gen,
                })?;
            frame.host_section.clone()
        };
        let snap_ref = &mut *snap;
        snap_ref.page_buf.fill(0);
        if let Some(sec) = section {
            sec.read_page_snapshot(&mut snap_ref.page_buf);
        }
        snap_ref
            .piece_hashes
            .install_baseline(handle, &snap_ref.page_buf);
        Ok(())
    }

    /// Mirrors retired GPU `WriteValue` / readback bytes through the always-writable
    /// internal `SectionView` and patches ONLY those exact bytes in `PieceHashStore::baselines`,
    /// recomputing piece hashes strictly from `baselines` (§3.3).
    ///
    /// Returns `Ok(false)` if `lease` is stale (remapped or physical page reused).
    pub fn mirror_gpu_write_and_patch_baseline(
        &self,
        lease: MappingLease,
        page_offset: usize,
        gpu_bytes: &[u8],
    ) -> Result<bool, MemoryError> {
        let mut snap = self.snapshot.lock();
        let section = {
            let meta = self.meta.read();
            let Some(leaf) = self.radix.load(lease.va) else {
                return Ok(false);
            };
            if leaf.frame_id != lease.frame_id.0 || leaf.mapping_gen != lease.mapping_gen {
                return Ok(false);
            }
            let Some(frame) = meta
                .frames
                .get(lease.frame_id.index())
                .and_then(|f| f.as_ref())
            else {
                return Ok(false);
            };
            if frame.frame_gen != lease.frame_gen {
                return Ok(false);
            }
            frame.host_section.clone()
        };

        let snap_ref = &mut *snap;
        let handle = FrameHandle::new(lease.frame_id, lease.frame_gen);
        if let Some(sec) = section {
            if !snap_ref.piece_hashes.has_baseline(handle) {
                sec.read_page_snapshot(&mut snap_ref.page_buf);
                snap_ref
                    .piece_hashes
                    .install_baseline(handle, &snap_ref.page_buf);
            }
            sec.write_bytes(page_offset, gpu_bytes)?;
        }
        snap_ref
            .piece_hashes
            .patch_baseline_from_gpu(handle, page_offset, gpu_bytes)?;
        Ok(true)
    }

    /// Captures an immutable host-RAM [`SubmissionSnapshot`] synchronously at
    /// `ExecuteCommandLists` with zero GPU waits and zero Vulkan calls (§3.3).
    pub fn capture_submission_snapshot(
        &self,
        credit: SubmitCreditPermit,
    ) -> Result<SubmissionSnapshot, MemoryError> {
        let mut snap = self.snapshot.lock();
        snap.policy.submit_index += 1;
        let cur_submit_idx = snap.policy.submit_index;

        let has_private = self.tracked_private_regions.load(Ordering::Acquire) > 0;
        let has_hot = self.hot_frame_count_atomic.load(Ordering::Acquire) > 0;
        let published_seq = self.published_space_seq.load(Ordering::Acquire);
        let dirty_empty = self.dirty.is_empty();

        // Fast clean-submit path (< 25 us).
        if dirty_empty
            && !has_hot
            && !has_private
            && published_seq == snap.last_submitted_space_seq
        {
            snap.telemetry.clean_submits += 1;
            return Ok(SubmissionSnapshot {
                submit_space_seq: published_seq,
                delta: SnapshotDelta::empty(),
                _credit: credit,
            });
        }

        // Drain `MEM_PRIVATE` write-watch regions before reading bytes.
        let mut private_dirty_vas = Vec::new();
        if has_private {
            let regions: SmallVec<[PrivateRegion; 8]> = {
                let meta = self.meta.read();
                meta.private_regions.iter().copied().collect()
            };
            for r in regions {
                let _ = self
                    .os_protect
                    .get_write_watch_reset(r.base_va, r.byte_len, &mut private_dirty_vas);
            }
            for va in &private_dirty_vas {
                if let Some(leaf) = self.radix.load(align_down_page(*va))
                    && leaf.is_mapped()
                {
                    let fid = PhysFrameId(leaf.frame_id);
                    if let Some(w) = self.watch.get(fid.index()) {
                        w.set_state(FrameState::CpuDirty);
                    }
                    self.dirty.set(fid);
                }
            }
        }

        // Reload `published_space_seq` AFTER private write-watch drain to avoid stale seq check!
        let refreshed_seq = self.published_space_seq.load(Ordering::Acquire);
        if self.dirty.is_empty()
            && !has_hot
            && refreshed_seq == snap.last_submitted_space_seq
        {
            snap.telemetry.clean_submits += 1;
            return Ok(SubmissionSnapshot {
                submit_space_seq: refreshed_seq,
                delta: SnapshotDelta::empty(),
                _credit: credit,
            });
        }

        // L3 -> L5 read: capture `submit_space_seq`, collect dirty bits INSIDE L5 read lock
        // (eliminating map_va race between collect_dirty and meta.read()), AND snapshot
        // `(va, reservation_id, mapping_gen, orig_exec)` atomically together under L5 read!
        let (submit_space_seq, candidates, current_hot_count, live_frame_gens) = {
            let meta = self.meta.read();
            let seq = meta.space_seq;
            let hot_count = meta.hot_frames.len();
            let mut dirty_ids = Vec::new();
            self.dirty.collect_dirty(&mut dirty_ids);

            let mut seen = FxHashSet::default();
            let mut list = Vec::with_capacity(dirty_ids.len() + hot_count);

            let snapshot_aliases = |aliases: &[(u64, u32)], fid: PhysFrameId| {
                let mut snapped = SmallVec::<[SnapshottedAlias; 2]>::new();
                for &(va, res_id) in aliases {
                    if let Some(leaf) = self.radix.load(va)
                        && leaf.frame_id == fid.0
                    {
                        snapped.push(SnapshottedAlias {
                            va,
                            reservation_id: res_id,
                            mapping_gen: leaf.mapping_gen,
                            orig_exec: leaf.is_orig_exec(),
                            leaf_matched: true,
                        });
                    } else {
                        snapped.push(SnapshottedAlias {
                            va,
                            reservation_id: res_id,
                            mapping_gen: 0,
                            orig_exec: false,
                            leaf_matched: false,
                        });
                    }
                }
                snapped
            };

            for fid in &dirty_ids {
                if !seen.insert(*fid) {
                    continue;
                }
                if let Some(fmeta) = meta.frames.get(fid.index()).and_then(|f| f.as_ref()) {
                    list.push(CandidateFrame {
                        handle: FrameHandle::new(*fid, fmeta.frame_gen),
                        section: fmeta.host_section.clone(),
                        aliases: snapshot_aliases(&fmeta.aliased_vas, *fid),
                        is_mem_mapped: fmeta.is_mem_mapped,
                        was_dirty: true,
                        was_hot: meta.hot_frames.contains(fid),
                    });
                }
            }

            for &fid in &meta.hot_frames {
                if !seen.insert(fid) {
                    continue;
                }
                if let Some(fmeta) = meta.frames.get(fid.index()).and_then(|f| f.as_ref()) {
                    list.push(CandidateFrame {
                        handle: FrameHandle::new(fid, fmeta.frame_gen),
                        section: fmeta.host_section.clone(),
                        aliases: snapshot_aliases(&fmeta.aliased_vas, fid),
                        is_mem_mapped: fmeta.is_mem_mapped,
                        was_dirty: false,
                        was_hot: true,
                    });
                }
            }

            // Snapshot live `(id -> Some(frame_gen))` only when PieceHashStore needs cleanup.
            let gens = if snap.piece_hashes.hash_entry_count() > 0
                || snap.piece_hashes.baseline_entry_count() > 0
            {
                let mut g = Vec::with_capacity(meta.frames.len());
                for f in &meta.frames {
                    g.push(f.as_ref().map_or(0, |m| m.frame_gen));
                }
                Some(g)
            } else {
                None
            };

            (seq, list, hot_count, gens)
        };
        // L5 read lock dropped!

        // Clear dirty bits on `MEM_PRIVATE` frames before reading bytes.
        for cand in &candidates {
            if !cand.is_mem_mapped && cand.was_dirty {
                self.dirty.clear(cand.handle.id);
            }
        }

        // Arm-before-copy freeze for cold dirty `MEM_MAPPED` frames (L6 ascending stripes).
        let (protect_calls, arm_failures) =
            self.arm_cold_mapped_frames(&candidates, snap.policy.max_cold_arm_per_submit);
        snap.telemetry.batched_protect_calls += protect_calls;
        snap.telemetry.arm_failures += arm_failures;

        // Host-RAM AVX2 piece-diff into 64 MiB `SnapshotRing` + single post-diff hot/cold update!
        let snap_ref = &mut *snap;
        snap_ref.staging_scratch.clear();
        let mut spans = Vec::new();
        let mut frame_ranges = Vec::new();

        let is_probe = snap_ref.policy.is_probe_interval();
        let mut effective_hot_count = current_hot_count;
        let mut hot_promotions = SmallVec::<[PhysFrameId; 8]>::new();
        let mut hot_demotions = SmallVec::<[PhysFrameId; 8]>::new();

        for cand in &candidates {
            let Some(sec) = cand.section.as_ref() else {
                continue;
            };
            sec.read_page_snapshot(&mut snap_ref.page_buf);
            snap_ref.telemetry.page_scans += 1;

            frame_ranges.clear();
            snap_ref
                .piece_hashes
                .diff_frame_and_update(cand.handle, &snap_ref.page_buf, &mut frame_ranges);

            let had_actual_write = !frame_ranges.is_empty();

            for r in &frame_ranges {
                let payload_offset = snap_ref.staging_scratch.len();
                let s = r.offset as usize;
                let e = s + (r.len as usize);
                snap_ref
                    .staging_scratch
                    .extend_from_slice(&snap_ref.page_buf[s..e]);
                spans.push(DeltaSpan {
                    frame: cand.handle,
                    page_offset: r.offset,
                    len: r.len,
                    payload_offset,
                });
            }

            // Update `hot_history` ONCE per submit with exact clean-interval zero decay!
            if cand.is_mem_mapped {
                let watch = &self.watch[cand.handle.id.index()];
                let prev_submit = snap_ref
                    .last_history_submit
                    .get(&cand.handle)
                    .copied()
                    .unwrap_or(cur_submit_idx.saturating_sub(1));
                let elapsed = cur_submit_idx.saturating_sub(prev_submit).max(1);
                let prev_hist = watch.hot_history.load(Ordering::Acquire);

                if !cand.was_hot {
                    // Only count actual mutations (ignoring >64-cap arm carryovers with zero diff!).
                    if had_actual_write {
                        let (next_hist, promote) = snap_ref.policy.record_interval_with_decay(
                            prev_hist,
                            elapsed,
                            true,
                            effective_hot_count,
                        );
                        watch.hot_history.store(next_hist, Ordering::Release);
                        snap_ref
                            .last_history_submit
                            .insert(cand.handle, cur_submit_idx);
                        if promote {
                            watch.set_flags(WATCH_FLAG_IS_HOT);
                            hot_promotions.push(cand.handle.id);
                            effective_hot_count += 1;
                            self.dirty.clear(cand.handle.id);
                        }
                    }
                } else {
                    // Hot frame: updated every submit with actual diff observation;
                    // demoted on `kProbe` intervals if rolling write density fell below threshold.
                    let (next_hist, keep_hot) = snap_ref.policy.record_interval_with_decay(
                        prev_hist,
                        elapsed,
                        had_actual_write,
                        effective_hot_count,
                    );
                    watch.hot_history.store(next_hist, Ordering::Release);
                    snap_ref
                        .last_history_submit
                        .insert(cand.handle, cur_submit_idx);
                    if is_probe && !keep_hot {
                        watch.clear_flags(WATCH_FLAG_IS_HOT);
                        hot_demotions.push(cand.handle.id);
                        effective_hot_count = effective_hot_count.saturating_sub(1);
                        // Re-mark dirty so the next submit re-arms this demoted cold page!
                        self.dirty.set(cand.handle.id);
                    }
                }
            }
        }

        if !hot_promotions.is_empty() || !hot_demotions.is_empty() {
            let mut meta = self.meta.write();
            for fid in hot_promotions {
                meta.hot_frames.insert(fid);
            }
            for fid in hot_demotions {
                meta.hot_frames.remove(&fid);
            }
            let new_hot_len = meta.hot_frames.len();
            self.hot_frame_count_atomic
                .store(new_hot_len, Ordering::Release);
            snap_ref.telemetry.active_hot_frames = new_hot_len;
        } else {
            snap_ref.telemetry.active_hot_frames = current_hot_count;
        }

        let payload = if snap_ref.staging_scratch.is_empty() {
            SnapshotPayload::Empty
        } else {
            let p = snap_ref.ring.alloc_copy(&snap_ref.staging_scratch);
            if p.is_overflow() {
                snap_ref.telemetry.snapshot_overflow_count += 1;
            } else {
                snap_ref.telemetry.snapshot_ring_bytes_written +=
                    snap_ref.staging_scratch.len() as u64;
            }
            p
        };

        // Purge dead/stale-generation frames (both hashes and baselines) and enforce LRU cap!
        if let Some(ref gens) = live_frame_gens {
            let is_live = |h: FrameHandle| {
                gens.get(h.id.index())
                    .is_some_and(|&live_gen| live_gen != 0 && live_gen == h.frame_gen)
            };
            snap_ref.piece_hashes.purge_dead_frames(is_live);
            snap_ref.last_history_submit.retain(|&h, _| is_live(h));
        }

        let watch_ref = &self.watch;
        snap_ref.piece_hashes.evict_to_cap(|h| {
            let live_ok = live_frame_gens.as_ref().is_none_or(|gens| {
                gens.get(h.id.index())
                    .is_some_and(|&g| g != 0 && g == h.frame_gen)
            });
            !live_ok
                || watch_ref.get(h.id.index()).is_some_and(|w| {
                    !w.is_hot(Ordering::Acquire)
                        && w.load_state(Ordering::Acquire) == FrameState::SharedClean
                })
        });

        snap_ref.last_submitted_space_seq = submit_space_seq;
        snap_ref.telemetry.dirty_submits += 1;

        Ok(SubmissionSnapshot {
            submit_space_seq,
            delta: SnapshotDelta { spans, payload },
            _credit: credit,
        })
    }

    /// Batched cold page arming (`arm_cold_mapped_frames`, Draft v5 §3.3 item 5).
    ///
    /// Strictly zero `tracing` / `std::alloc` while holding Level 6 stripe locks!
    fn arm_cold_mapped_frames(
        &self,
        candidates: &[CandidateFrame],
        max_frames: usize,
    ) -> (u64, u64) {
        let mut cold_indices: SmallVec<[usize; 64]> = SmallVec::new();
        let mut seq_before: SmallVec<[u32; 64]> = SmallVec::new();
        let mut frame_arm_failed: SmallVec<[bool; 64]> = SmallVec::new();
        let mut alias_items: Vec<AliasArmItem> = Vec::new();

        for (cand_idx, cand) in candidates.iter().enumerate() {
            if cold_indices.len() >= max_frames {
                break;
            }
            if !cand.is_mem_mapped || !cand.was_dirty {
                continue;
            }
            let watch = &self.watch[cand.handle.id.index()];
            if watch.is_hot(Ordering::Acquire) {
                continue;
            }
            let batch_idx = cold_indices.len();
            cold_indices.push(cand_idx);
            seq_before.push(watch.write_seq.load(Ordering::Acquire));
            frame_arm_failed.push(false);
            self.dirty.clear(cand.handle.id);

            for alias in &cand.aliases {
                if alias.leaf_matched {
                    alias_items.push(AliasArmItem {
                        va: alias.va,
                        reservation_id: alias.reservation_id,
                        orig_exec: alias.orig_exec,
                        frame_idx_in_batch: batch_idx,
                        frame_id: cand.handle.id,
                        expected_gen: alias.mapping_gen,
                    });
                } else {
                    frame_arm_failed[batch_idx] = true;
                }
            }
        }

        if cold_indices.is_empty() {
            return (0, 0);
        }

        alias_items.sort_unstable_by_key(|a| (a.reservation_id, a.orig_exec, a.va));

        let mut protect_calls = 0u64;
        let mut arm_failures = 0u64;
        let mut failed_logs = SmallVec::<[(u64, u64); 8]>::new();

        let mut i = 0usize;
        while i < alias_items.len() {
            let run_start = i;
            let res_id = alias_items[i].reservation_id;
            let orig_exec = alias_items[i].orig_exec;
            i += 1;
            while i < alias_items.len() && (i - run_start) < MAX_ARM_RUN_PAGES {
                let prev = alias_items[i - 1];
                let cur = alias_items[i];
                if cur.reservation_id == res_id
                    && cur.orig_exec == orig_exec
                    && cur.va == prev.va + PAGE_SIZE
                {
                    i += 1;
                } else {
                    break;
                }
            }

            let run = &alias_items[run_start..i];

            let mut stripes = SmallVec::<[usize; MAX_ARM_RUN_PAGES]>::new();
            for item in run {
                let s = va_stripe_index(item.va);
                if !stripes.contains(&s) {
                    stripes.push(s);
                }
            }
            stripes.sort_unstable();

            let mut guards = SmallVec::<[ProtectStripeGuard<'_, ()>; MAX_ARM_RUN_PAGES]>::new();
            for &s in &stripes {
                guards.push(self.protect_stripes[s].lock());
            }

            let mut surviving = SmallVec::<[(usize, VaLeaf); MAX_ARM_RUN_PAGES]>::new();
            for (offset_in_run, item) in run.iter().enumerate() {
                let watch = &self.watch[item.frame_id.index()];
                let pinned = watch.kernel_pin_count.load(Ordering::Acquire) != 0;
                let hot = watch.is_hot(Ordering::Acquire);
                match self.radix.load(item.va) {
                    Some(leaf)
                        if leaf.frame_id == item.frame_id.0
                            && leaf.mapping_gen == item.expected_gen =>
                    {
                        if pinned || hot {
                            frame_arm_failed[item.frame_idx_in_batch] = true;
                        } else if !leaf.is_guarded() {
                            surviving.push((offset_in_run, leaf));
                        }
                    }
                    _ => {
                        frame_arm_failed[item.frame_idx_in_batch] = true;
                    }
                }
            }

            let mut s_idx = 0usize;
            while s_idx < surviving.len() {
                let sub_start = s_idx;
                s_idx += 1;
                while s_idx < surviving.len()
                    && surviving[s_idx].0 == surviving[s_idx - 1].0 + 1
                {
                    s_idx += 1;
                }
                let sub = &surviving[sub_start..s_idx];
                let first_va = run[sub[0].0].va;
                let sub_bytes = (sub.len() as u64) * PAGE_SIZE;

                protect_calls += 1;
                match self
                    .os_protect
                    .protect_read_only(first_va, sub_bytes, orig_exec)
                {
                    Ok(()) => {
                        for &(pos, leaf) in sub {
                            let item = run[pos];
                            if self
                                .radix
                                .compare_exchange_leaf(item.va, leaf, leaf.with_guarded(true))
                                .is_err()
                            {
                                frame_arm_failed[item.frame_idx_in_batch] = true;
                            }
                        }
                    }
                    Err(_) => {
                        arm_failures += 1;
                        // Record for deferred logging strictly AFTER releasing L6 stripes!
                        if failed_logs.len() < 8 {
                            failed_logs.push((first_va, sub_bytes));
                        }
                        for &(pos, _) in sub {
                            frame_arm_failed[run[pos].frame_idx_in_batch] = true;
                        }
                    }
                }
            }

            drop(guards);

            // Safe to log now that zero Level 6 stripes are held!
            for (va, bytes) in failed_logs.drain(..) {
                tracing::warn!(
                    va = format_args!("0x{va:016x}"),
                    bytes,
                    "arm_cold_mapped_frames: VirtualProtect(RO) failed; leaving frames dirty"
                );
            }
        }

        for (batch_idx, &cand_idx) in cold_indices.iter().enumerate() {
            let fid = candidates[cand_idx].handle.id;
            let watch = &self.watch[fid.index()];
            let failed = frame_arm_failed[batch_idx];
            let still_pinned = watch.kernel_pin_count.load(Ordering::Acquire) != 0;
            let seq_changed = watch.write_seq.load(Ordering::Acquire) != seq_before[batch_idx];

            if failed || still_pinned || seq_changed {
                self.dirty.set(fid);
            } else {
                let _ = watch.compare_exchange_state(FrameState::CpuDirty, FrameState::SharedClean);
            }
        }

        (protect_calls, arm_failures)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::address_space::{AddressSpaceConfig, WritePolicy};
    use crate::protect::{PageProtectOps, VirtualPageProtectOps};
    use crate::radix::MAP_FLAG_IS_MEM_MAPPED;

    #[test]
    fn arm_cold_mapped_frames_coalesces_by_reservation_max8_and_splits_pinned() {
        let os = Arc::new(VirtualPageProtectOps::new());
        let space = AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                piece_hash_lru_cap_bytes: 1024 * 1024,
                snapshot_ring_bytes: 1024 * 1024,
                ..Default::default()
            },
            Arc::clone(&os) as Arc<dyn PageProtectOps>,
        )
        .unwrap();

        let base_va = 0x2_0000_0000u64;
        let mut handles = Vec::new();
        for i in 0..12u64 {
            let va = base_va + i * PAGE_SIZE;
            let res_id = if i < 10 { 1 } else { 2 };
            os.register_page(va, res_id, false);
            let sec = SectionView::try_new_zeroed().unwrap();
            sec.write_bytes(0, &(i as u32).to_le_bytes()).unwrap();
            let h = space
                .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
                .unwrap();
            space.map_va(va, h, res_id, MAP_FLAG_IS_MEM_MAPPED).unwrap();
            handles.push(h);
        }

        let pin = space
            .begin_kernel_write(base_va + 3 * PAGE_SIZE, PAGE_SIZE)
            .unwrap();

        let credit = space.submit_credits().acquire().unwrap();
        let snap = space.capture_submission_snapshot(credit).unwrap();
        assert_eq!(snap.delta.spans.len(), 12);

        let batches = os.take_ro_batches();
        assert_eq!(
            batches,
            vec![
                (base_va, 3),
                (base_va + 4 * PAGE_SIZE, 4),
                (base_va + 8 * PAGE_SIZE, 2),
                (base_va + 10 * PAGE_SIZE, 2),
            ]
        );

        assert!(!space.is_va_guarded(base_va + 3 * PAGE_SIZE));
        assert!(space.dirty_bitset().contains(handles[3].id));
        assert!(space.is_va_guarded(base_va));
        assert_eq!(
            space
                .watch_entry(handles[0].id)
                .unwrap()
                .load_state(Ordering::Acquire),
            FrameState::SharedClean
        );

        pin.finish(false);
    }

    #[test]
    fn hot_cold_policy_promotes_at_6_of_8_and_decays_cold_writes() {
        let policy = TitleWritePolicy::default();
        let mut hist = 0u8;
        for step in 1..=5 {
            let (next, hot) = policy.record_interval(hist, true, 0);
            hist = next;
            assert!(!hot, "should not promote at {step}/8");
        }
        let (next, hot) = policy.record_interval(hist, true, 0);
        assert_eq!(next.count_ones(), 6);
        assert!(hot, "must promote at 6/8");

        let (_, hot_under_pressure) = policy.record_interval(hist, true, 25);
        assert!(!hot_under_pressure, "must tighten to 7/8 above soft cap");

        // Cold page written once every 10 submissions decays cleanly and NEVER promotes!
        let mut cold_hist = 0u8;
        for _ in 0..20 {
            let (next, is_hot) = policy.record_interval_with_decay(cold_hist, 10, true, 0);
            cold_hist = next;
            assert!(!is_hot);
            assert_eq!(cold_hist, 1);
        }
    }
}

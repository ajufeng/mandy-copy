//! Batched cold page arming (`arm_cold_mapped_frames`) and snapshot unit tests.

use std::sync::atomic::Ordering;

use smallvec::SmallVec;

use crate::address_space::AddressSpace;
use crate::lock::ProtectStripeGuard;
use crate::protect::ProtectRoOutcome;
use crate::radix::{FrameState, VaLeaf};
use crate::va_map::{PAGE_SIZE, va_stripe_index};

use super::{AliasArmItem, CandidateFrame, MAX_ARM_RUN_PAGES};

impl AddressSpace {
    /// Batched cold page arming (`arm_cold_mapped_frames`, Draft v5 §3.3 item 5).
    ///
    /// Strictly zero `tracing` / `std::alloc` while holding Level 6 stripe locks!
    pub(super) fn arm_cold_mapped_frames(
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

        let max_run_pages = usize::try_from(self.os_protect.max_protect_run_bytes() / PAGE_SIZE)
            .unwrap_or(MAX_ARM_RUN_PAGES)
            .clamp(1, MAX_ARM_RUN_PAGES);

        let mut i = 0usize;
        while i < alias_items.len() {
            let run_start = i;
            let res_id = alias_items[i].reservation_id;
            let orig_exec = alias_items[i].orig_exec;
            i += 1;
            while i < alias_items.len() && (i - run_start) < max_run_pages {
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

                // Publish `IS_GUARDED` (atomically clearing per-VA `MAP_FLAG_VEH_UNPROTECTED`)
                // in the radix tree *before* calling `protect_read_only` while holding all Level 6
                // stripe locks for `run`. Any concurrent guest thread faulting during or right
                // after `protect_read_only` observes `is_guarded() == true` and serializes on the
                // stripe lock instead of escaping to an unhandled SIGSEGV.
                let mut armed_leaves =
                    SmallVec::<[(usize, VaLeaf, VaLeaf); MAX_ARM_RUN_PAGES]>::new();
                for &(pos, leaf) in sub {
                    let item = run[pos];
                    let guarded = leaf.with_guarded(true);
                    if self
                        .radix
                        .compare_exchange_leaf(item.va, leaf, guarded)
                        .is_ok()
                    {
                        armed_leaves.push((pos, leaf, guarded));
                    } else {
                        frame_arm_failed[item.frame_idx_in_batch] = true;
                    }
                }
                if armed_leaves.len() != sub.len() {
                    for &(pos, orig_leaf, guarded) in &armed_leaves {
                        let item = run[pos];
                        let _ = self
                            .radix
                            .compare_exchange_leaf(item.va, guarded, orig_leaf);
                        frame_arm_failed[item.frame_idx_in_batch] = true;
                    }
                    continue;
                }

                protect_calls += 1;
                match self
                    .os_protect
                    .protect_read_only_checked(first_va, sub_bytes, orig_exec)
                {
                    Ok(ProtectRoOutcome::Protected) => {}
                    Ok(ProtectRoOutcome::NotCpuCommitted) => {
                        // GPU-only uncommitted (`MEM_RESERVE`/`MEM_FREE`) alias: clear `IS_GUARDED`
                        // under the L6 stripe lock without marking the physical frame dirty/failed.
                        for &(pos, orig_leaf, guarded) in &armed_leaves {
                            let item = run[pos];
                            let _ = self
                                .radix
                                .compare_exchange_leaf(item.va, guarded, orig_leaf);
                        }
                    }
                    Err(_) => {
                        arm_failures += 1;
                        // Roll back to exact pre-arm leaf strictly while still holding the Level 6 stripe lock.
                        for &(pos, orig_leaf, guarded) in &armed_leaves {
                            let item = run[pos];
                            let _ = self
                                .radix
                                .compare_exchange_leaf(item.va, guarded, orig_leaf);
                            frame_arm_failed[item.frame_idx_in_batch] = true;
                        }
                        // Record for deferred logging strictly AFTER releasing L6 stripes!
                        if failed_logs.len() < 8 {
                            failed_logs.push((first_va, sub_bytes));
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
    use std::sync::Arc;

    use super::super::TitleWritePolicy;
    use super::*;
    use crate::section::SectionView;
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
            sec.write_bytes(0, &((i as u32) + 1).to_le_bytes()).unwrap();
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

    #[test]
    fn arm_cold_mapped_frames_respects_per_view_64k_cap_without_cross_view_calls() {
        let os = Arc::new(VirtualPageProtectOps::new_per_view_64k());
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

        let base_va = 0x3_0000_0000u64;
        let mut handles = Vec::new();
        for i in 0..12u64 {
            let va = base_va + i * PAGE_SIZE;
            os.register_page(va, 1, false);
            let sec = SectionView::try_new_zeroed().unwrap();
            sec.write_bytes(0, &((i as u32) + 100).to_le_bytes()).unwrap();
            let h = space
                .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
                .unwrap();
            space.map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
            handles.push(h);
        }

        let credit = space.submit_credits().acquire().unwrap();
        let snap = space.capture_submission_snapshot(credit).unwrap();
        assert_eq!(snap.delta.spans.len(), 12);

        let batches = os.take_ro_batches();
        assert_eq!(batches.len(), 12, "per-view 64 KiB cap must emit one RO call per view");
        for (i, &(va, pages)) in batches.iter().enumerate() {
            assert_eq!(va, base_va + (i as u64) * PAGE_SIZE);
            assert_eq!(pages, 1, "no VirtualProtect call may cross a 64 KiB view boundary");
            assert!(space.is_va_guarded(va));
            assert_eq!(
                space
                    .watch_entry(handles[i].id)
                    .unwrap()
                    .load_state(Ordering::Acquire),
                FrameState::SharedClean
            );
        }
        let (ro_calls, _, max_batch_pages) = os.stats();
        assert_eq!(ro_calls, 12);
        assert_eq!(max_batch_pages, 1);
    }
}

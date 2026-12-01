//! Mapping leases, mapping-delta drain, RAII `KernelWritePin`, and lock-free Level 6 VEH
//! write-fault handling for [`AddressSpace`].

use std::sync::atomic::Ordering;

use smallvec::SmallVec;

use crate::error::MemoryError;
use crate::radix::{FrameState, MAP_FLAG_IS_MEM_MAPPED, MAP_FLAG_ORIG_EXEC};
use crate::va_map::{
    FrameHandle, MAX_GUEST_VA, MappingLease, PAGE_SIZE, PhysFrameId, align_down_page,
    va_stripe_index,
};

use super::{AddressSpace, MappingDelta, VehAction};

impl AddressSpace {
    /// Creates a [`MappingLease`] for `va` validating that it is currently mapped.
    pub fn capture_lease(&self, va: u64) -> Option<MappingLease> {
        let page_va = align_down_page(va);
        let meta = self.meta.read();
        let leaf = self.radix.load(page_va)?;
        if !leaf.is_mapped() {
            return None;
        }
        let frame_meta = meta.frames.get(leaf.frame_id as usize)?.as_ref()?;
        Some(MappingLease {
            va: page_va,
            frame_id: PhysFrameId(leaf.frame_id),
            frame_gen: frame_meta.frame_gen,
            mapping_gen: leaf.mapping_gen,
        })
    }

    /// Resolves `va` to its canonical `(PhysFrameId, page_offset)` when currently mapped.
    pub fn resolve_canonical_va(&self, va: u64) -> Option<(PhysFrameId, u32)> {
        let page_va = align_down_page(va);
        let leaf = self.radix.load(page_va)?;
        if !leaf.is_mapped() {
            return None;
        }
        Some((PhysFrameId(leaf.frame_id), (va & (PAGE_SIZE - 1)) as u32))
    }

    /// Returns all currently mapped guest 64 KiB page VAs aliased to `handle`, or empty if the
    /// frame was freed/recycled or has no active virtual aliases.
    pub fn mapped_vas_for_frame(&self, handle: FrameHandle) -> SmallVec<[u64; 2]> {
        let meta = self.meta.read();
        let Some(frame) = meta
            .frames
            .get(handle.id.index())
            .and_then(|f| f.as_ref())
            .filter(|f| f.frame_gen == handle.frame_gen)
        else {
            return SmallVec::new();
        };
        frame.aliased_vas.iter().map(|&(va, _)| va).collect()
    }

    /// Enables or disables mapping brand-new all-zero `XMem` pages as read-only guarded so
    /// untouched pages skip initial dirty scanning and trigger VEH only on actual CPU writes.
    #[inline]
    pub fn set_initial_guard_enabled(&self, enabled: bool) {
        self.initial_guard_enabled.store(enabled, Ordering::Release);
    }

    /// Returns whether brand-new all-zero `XMem` pages should be mapped initially guarded.
    #[inline]
    pub fn initial_guard_enabled(&self) -> bool {
        self.initial_guard_enabled.load(Ordering::Acquire)
    }

    /// Reads `dst.len()` bytes starting at mapped guest `va` (within a single 64 KiB page) via
    /// its internal always-readable `SectionView`, returning `true` if the page is mapped and read.
    pub fn read_mapped_page_slice(&self, va: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off.checked_add(dst.len()).is_none_or(|end| end > PAGE_SIZE as usize) {
            return false;
        }
        let sec = {
            let page_va = align_down_page(va);
            let Some(leaf) = self.radix.load(page_va) else {
                return false;
            };
            if !leaf.is_mapped() {
                return false;
            }
            let meta = self.meta.read();
            let Some(frame) = meta.frames.get(leaf.frame_id as usize).and_then(|f| f.as_ref()) else {
                return false;
            };
            let Some(sec) = frame.host_section.clone() else {
                return false;
            };
            sec
        };
        sec.read_bytes(page_off, dst).is_ok()
    }

    /// Reads a 4-byte or 8-byte little-endian word from a mapped guest `va` via its internal
    /// always-readable `SectionView` (never triggers VEH faults or races with `mprotect`).
    pub fn read_mapped_word(&self, va: u64, byte_len: usize) -> Option<u64> {
        if !matches!(byte_len, 4 | 8) {
            return None;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off + byte_len > PAGE_SIZE as usize {
            return None;
        }
        let sec = {
            let page_va = align_down_page(va);
            let leaf = self.radix.load(page_va)?;
            if !leaf.is_mapped() {
                return None;
            }
            let meta = self.meta.read();
            let frame = meta.frames.get(leaf.frame_id as usize)?.as_ref()?;
            frame.host_section.clone()?
        };
        let mut buf = [0u8; 8];
        sec.read_bytes(page_off, &mut buf[..byte_len]).ok()?;
        Some(if byte_len == 4 {
            u64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
        } else {
            u64::from_le_bytes(buf)
        })
    }

    /// Writes a 4-byte or 8-byte little-endian word into a mapped guest `va` via its internal
    /// `SectionView` and marks the backing physical frame dirty for subsequent GPU uploads.
    pub fn write_mapped_word(&self, va: u64, value: u64, byte_len: usize) -> bool {
        if !matches!(byte_len, 4 | 8) {
            return false;
        }
        let page_off = (va & (PAGE_SIZE - 1)) as usize;
        if page_off + byte_len > PAGE_SIZE as usize {
            return false;
        }
        let (frame_id, sec) = {
            let page_va = align_down_page(va);
            let Some(leaf) = self.radix.load(page_va) else {
                return false;
            };
            if !leaf.is_mapped() {
                return false;
            }
            let meta = self.meta.read();
            let Some(frame) = meta.frames.get(leaf.frame_id as usize).and_then(|f| f.as_ref())
            else {
                return false;
            };
            let Some(sec) = frame.host_section.clone() else {
                return false;
            };
            (PhysFrameId(leaf.frame_id), sec)
        };
        let bytes = value.to_le_bytes();
        if sec.write_bytes(page_off, &bytes[..byte_len]).is_err() {
            return false;
        }
        self.dirty_bitset().set(frame_id);
        true
    }

    /// Validates that `lease` still points to the exact same `(frame_id, frame_gen, mapping_gen)`.
    pub fn validate_lease(&self, lease: MappingLease) -> bool {
        let meta = self.meta.read();
        let Some(leaf) = self.radix.load(lease.va) else {
            return false;
        };
        if leaf.frame_id != lease.frame_id.0 || leaf.mapping_gen != lease.mapping_gen {
            return false;
        }
        meta.frames
            .get(lease.frame_id.index())
            .and_then(|f| f.as_ref())
            .is_some_and(|f| f.frame_gen == lease.frame_gen)
    }

    /// Drains all logged [`MappingDelta`] entries with `space_seq <= submit_space_seq`
    /// in strict FIFO order (called by `QueueScheduler` on dequeue).
    pub fn drain_mapping_deltas_up_to(&self, submit_space_seq: u64) -> Vec<MappingDelta> {
        let mut meta = self.meta.write();
        let mut out = Vec::new();
        while let Some(front) = meta.mapping_delta_log.front() {
            if front.space_seq <= submit_space_seq {
                if let Some(d) = meta.mapping_delta_log.pop_front() {
                    out.push(d);
                }
            } else {
                break;
            }
        }
        out
    }

    /// Handles a Vectored Exception Handler / Linux `SIGSEGV` write fault at `fault_va`
    /// (Level 6 ONLY: strictly zero heap allocations, zero L0–L5 locks, zero Vulkan calls).
    pub fn handle_veh_write_fault(&self, fault_va: u64) -> VehAction {
        const MAX_VEH_CAS_RETRIES: usize = 8;

        let page_va = align_down_page(fault_va);
        let Some(initial) = self.radix.load(page_va) else {
            return VehAction::ContinueSearch;
        };
        if !initial.is_mapped() {
            return VehAction::ContinueSearch;
        }
        // Do NOT short-circuit `ContinueSearch` on `!initial.is_guarded()` before taking the
        // Level 6 stripe lock: two threads can fault concurrently on the same guarded page while
        // the first thread restores RW and clears `IS_GUARDED` before the second reaches here.
        let initial_was_guarded = initial.is_guarded();

        let _veh_guard = crate::lock::VehContextGuard::enter();
        let stripe = va_stripe_index(page_va);
        let _stripe_guard = self.protect_stripes[stripe].lock();

        // Retry CAS under the stripe lock if a concurrent update changed the leaf:
        // - unmapped -> ContinueSearch
        // - already unprotected by a racing thread -> ContinueExecution
        // - remapped to a new guarded leaf -> retry unprotect + CAS cleanly
        for _ in 0..MAX_VEH_CAS_RETRIES {
            let Some(current) = self.radix.load(page_va) else {
                return VehAction::ContinueSearch;
            };
            if !current.is_mapped() {
                return VehAction::ContinueSearch;
            }
            if !current.is_guarded() {
                return if initial_was_guarded || current.was_veh_unprotected() {
                    // Another thread already unprotected this live VA mapping cleanly.
                    VehAction::ContinueExecution
                } else {
                    VehAction::ContinueSearch
                };
            }

            if !self
                .os_protect
                .protect_read_write_in_fault(page_va, PAGE_SIZE, current.is_orig_exec())
            {
                return VehAction::ContinueSearch;
            }

            let unguarded = current.with_guarded(false).with_veh_unprotected(true);
            match self.radix.compare_exchange_leaf(page_va, current, unguarded) {
                Ok(_) => {
                    if let Some(watch) = self.watch.get(current.frame_id as usize) {
                        watch.bump_write_seq();
                        watch.set_state(FrameState::CpuDirty);
                        self.dirty.set(PhysFrameId(current.frame_id));
                    }
                    self.veh_fault_count.fetch_add(1, Ordering::Relaxed);
                    return VehAction::ContinueExecution;
                }
                Err(actual) => {
                    if !actual.is_mapped() {
                        return VehAction::ContinueSearch;
                    }
                    if !actual.is_guarded() {
                        // A racing thread already unprotected the live page cleanly.
                        return VehAction::ContinueExecution;
                    }
                    // Still mapped and guarded (concurrent remap): retry under the stripe.
                }
            }
        }

        // Bounded remap-storm fallback: if the VA is still tracked and mapped, resume execution
        // so the faulting instruction re-evaluates against the live mapping instead of crashing.
        if self.radix.load(page_va).is_some_and(|l| l.is_mapped()) {
            VehAction::ContinueExecution
        } else {
            VehAction::ContinueSearch
        }
    }

    /// Pins every mapped 64 KiB page in `[va_start, va_start + byte_len)` for host kernel
    /// writes (`ReadFile` / DirectStorage), bumping BOTH `kernel_pin_count` AND `write_seq`
    /// and unprotecting any guarded mapping under its Level 6 stripe.
    pub fn begin_kernel_write(
        &self,
        va_start: u64,
        byte_len: u64,
    ) -> Result<KernelWritePin<'_>, MemoryError> {
        if byte_len == 0 {
            return Ok(KernelWritePin {
                space: self,
                pinned: SmallVec::new(),
                finished: false,
            });
        }
        let first_page = align_down_page(va_start);
        let end_va = va_start
            .checked_add(byte_len)
            .ok_or(MemoryError::VaOutOfBounds {
                va: va_start,
                limit: MAX_GUEST_VA,
            })?;
        if end_va > MAX_GUEST_VA {
            return Err(MemoryError::VaOutOfBounds {
                va: end_va,
                limit: MAX_GUEST_VA,
            });
        }
        let last_page = align_down_page(end_va - 1);
        let mut pinned = SmallVec::<[PinnedPage; 8]>::new();

        let mut page_va = first_page;
        while page_va <= last_page {
            let stripe = va_stripe_index(page_va);
            let _stripe_guard = self.protect_stripes[stripe].lock();

            if let Some(leaf) = self.radix.load(page_va)
                && leaf.is_mapped()
                && let Some(watch) = self.watch.get(leaf.frame_id as usize)
            {
                watch.inc_kernel_pin();
                watch.bump_write_seq();

                let mut unprotected = false;
                if leaf.is_guarded() {
                    if let Err(err) = self.os_protect.protect_read_write(
                        page_va,
                        PAGE_SIZE,
                        leaf.is_orig_exec(),
                    ) {
                        watch.dec_kernel_pin();
                        drop(_stripe_guard);
                        let mut rollback = KernelWritePin {
                            space: self,
                            pinned,
                            finished: false,
                        };
                        rollback.finish_internal(false);
                        return Err(err);
                    }
                    let _ = self.radix.compare_exchange_leaf(
                        page_va,
                        leaf,
                        leaf.with_guarded(false).with_veh_unprotected(true),
                    );
                    unprotected = true;
                }

                pinned.push(PinnedPage {
                    va: page_va,
                    frame_id: PhysFrameId(leaf.frame_id),
                    unprotected,
                });
            }

            if page_va == last_page {
                break;
            }
            page_va += PAGE_SIZE;
        }

        Ok(KernelWritePin {
            space: self,
            pinned,
            finished: false,
        })
    }

    /// Convenience helper for mapping `MAP_FLAG_IS_MEM_MAPPED | orig_exec`.
    #[inline]
    pub const fn mapped_flags(orig_exec: bool) -> u8 {
        if orig_exec {
            MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_ORIG_EXEC
        } else {
            MAP_FLAG_IS_MEM_MAPPED
        }
    }

    /// Returns whether `va` is currently mapped with `MAP_FLAG_IS_GUARDED`.
    #[inline]
    pub fn is_va_guarded(&self, va: u64) -> bool {
        self.radix
            .load(align_down_page(va))
            .is_some_and(|l| l.is_mapped() && l.is_guarded())
    }
}

#[derive(Clone, Copy, Debug)]
struct PinnedPage {
    va: u64,
    frame_id: PhysFrameId,
    /// True if `begin_kernel_write` cleared `MAP_FLAG_IS_GUARDED` and restored RW protection.
    /// Even if the caller finishes with `written == false` (e.g., EOF/failed `ReadFile` or
    /// partial DirectStorage error), the page is now RW and unguarded so it must stay `CpuDirty`
    /// in `dirty` to prevent silent permanent loss of subsequent guest CPU writes.
    unprotected: bool,
}

/// RAII guard for host kernel writes (`ReadFile` / DirectStorage) into tracked guest pages.
pub struct KernelWritePin<'a> {
    space: &'a AddressSpace,
    pinned: SmallVec<[PinnedPage; 8]>,
    finished: bool,
}

impl<'a> KernelWritePin<'a> {
    /// Returns the number of mapped 64 KiB pages pinned by this guard.
    #[inline]
    pub fn pinned_page_count(&self) -> usize {
        self.pinned.len()
    }

    /// Explicitly finishes the kernel write, releasing all pins and bumping `write_seq`.
    pub fn finish(mut self, written: bool) {
        self.finish_internal(written);
    }

    fn finish_internal(&mut self, written: bool) {
        if self.finished {
            return;
        }
        self.finished = true;

        for entry in &self.pinned {
            let stripe = va_stripe_index(entry.va);
            let _stripe_guard = self.space.protect_stripes[stripe].lock();

            if let Some(watch) = self.space.watch.get(entry.frame_id.index()) {
                watch.dec_kernel_pin();
                watch.bump_write_seq();
                if written || entry.unprotected {
                    watch.set_state(FrameState::CpuDirty);
                    self.space.dirty.set(entry.frame_id);
                }
            }
        }
    }
}

impl Drop for KernelWritePin<'_> {
    fn drop(&mut self) {
        self.finish_internal(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::address_space::{AddressSpaceConfig, WritePolicy};
    use crate::protect::VirtualPageProtectOps;
    use crate::section::SectionView;
    use std::sync::Arc;

    #[test]
    fn read_mapped_page_slice_reads_resident_bytes_and_rejects_unmapped_or_cross_page() {
        let space = AddressSpace::try_new(
            AddressSpaceConfig::default(),
            Arc::new(VirtualPageProtectOps::new()),
        )
        .expect("address space");
        let sec = SectionView::try_new_zeroed().expect("section view");
        let payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        sec.write_bytes(128, &payload).expect("write payload");
        let frame = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .expect("frame");
        let base_va = 0x0000_000E_0010_0000u64;
        space.map_va(base_va, frame, 1, 0).expect("map page");

        let mut dst = [0u8; 8];
        assert!(space.read_mapped_page_slice(base_va + 128, &mut dst));
        assert_eq!(dst, payload);

        // Empty slice on mapped page succeeds trivially.
        assert!(space.read_mapped_page_slice(base_va, &mut []));
        // Cross-page slice is rejected safely.
        assert!(!space.read_mapped_page_slice(base_va + PAGE_SIZE - 4, &mut dst));
        // Unmapped VA returns false.
        assert!(!space.read_mapped_page_slice(base_va + PAGE_SIZE, &mut dst));
    }

    #[test]
    fn kernel_write_pin_finish_false_keeps_unprotected_cold_page_dirty_for_rearm() {
        let prot = Arc::new(VirtualPageProtectOps::new());
        let base_va = 0x0000_000E_0020_0000u64;
        prot.register_page(base_va, 1, false);
        let space = AddressSpace::try_new(AddressSpaceConfig::default(), prot).expect("space");
        let sec = SectionView::try_new_zeroed().expect("section view");
        sec.write_bytes(0, &[0xAB; 64]).expect("seed bytes");
        let frame = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .expect("frame");
        space
            .map_va(base_va, frame, 1, AddressSpace::mapped_flags(false))
            .expect("map page");

        // Snapshot transitions the cold page to `SharedClean` and arms `IS_GUARDED` (RO).
        let credit1 = space.submit_credits().acquire().expect("submit credit 1");
        let snap1 = space
            .capture_submission_snapshot(credit1)
            .expect("capture snapshot 1");
        assert_eq!(snap1.delta.spans.len(), 1);
        assert!(space.is_va_guarded(base_va), "cold page should be guarded after first submit");
        assert_eq!(
            space.watch_entry(frame.id).unwrap().load_state(Ordering::Acquire),
            FrameState::SharedClean
        );

        // Pinning for a kernel write clears `IS_GUARDED` and unprotects to RW.
        let pin = space
            .begin_kernel_write(base_va, 64)
            .expect("begin_kernel_write");
        assert_eq!(pin.pinned_page_count(), 1);
        assert!(!space.is_va_guarded(base_va), "pin must unprotect guarded page");

        // Even when the host syscall fails / hits EOF (`written = false`), the page is now RW
        // and unguarded, so it must remain `CpuDirty` in `dirty` and be re-armed on next submit.
        pin.finish(false);
        assert_eq!(
            space.watch_entry(frame.id).unwrap().load_state(Ordering::Acquire),
            FrameState::CpuDirty
        );

        let credit2 = space.submit_credits().acquire().expect("submit credit 2");
        let snap2 = space
            .capture_submission_snapshot(credit2)
            .expect("capture snapshot 2");
        assert!(
            space.is_va_guarded(base_va),
            "unprotected page finished with written=false must be re-armed on next submit"
        );
        assert_eq!(
            space.watch_entry(frame.id).unwrap().load_state(Ordering::Acquire),
            FrameState::SharedClean
        );
        drop(snap2);
        drop(snap1);
    }
}


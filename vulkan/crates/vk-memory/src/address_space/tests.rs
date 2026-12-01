use super::*;
use crate::radix::{MAP_FLAG_IS_MEM_MAPPED, MAP_FLAG_ORIG_EXEC};
    use crate::protect::VirtualPageProtectOps;
    use crate::radix::MAP_FLAG_IS_GUARDED;

    #[test]
    fn quirk4_guest_page_reuse_decoupled_from_live_view_and_leases() {
        let os = Arc::new(VirtualPageProtectOps::new());
        let space = AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                piece_hash_lru_cap_bytes: 1024 * 1024,
                snapshot_ring_bytes: 1024 * 1024,
                ..Default::default()
            },
            os,
        )
        .unwrap();

        let guest_pn = GuestPageNumber(16);
        let va_old = 0x2_0000_0000u64;
        let va_new = 0x2_0001_0000u64;

        let sec1 = SectionView::try_new_zeroed().unwrap();
        let h1 = space
            .allocate_guest_page(guest_pn, sec1, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(va_old, h1, 1, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        let lease1 = space.capture_lease(va_old).unwrap();
        assert!(space.validate_lease(lease1));

        // Free guest page number 16 while va_old is STILL mapped -> old view keeps h1!
        let freed = space.free_guest_page(guest_pn).unwrap();
        assert_eq!(freed, h1);
        assert!(space.validate_lease(lease1));

        // Reallocate guest page number 16 -> gets a brand-new (PhysFrameId, frame_gen)!
        let sec2 = SectionView::try_new_zeroed().unwrap();
        let h2 = space
            .allocate_guest_page(guest_pn, sec2, WritePolicy::CpuPreferred)
            .unwrap();
        assert_ne!(h1, h2);
        space
            .map_va(va_new, h2, 2, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();

        // Unmapping va_old recycles detached h1 and invalidates lease1.
        space.unmap_va(va_old).unwrap();
        assert!(!space.validate_lease(lease1));

        space
            .map_va(va_old, h2, 1, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        assert!(!space.validate_lease(lease1));
    }

    #[test]
    fn veh_and_kernel_write_pin_decouple_multi_alias_protection() {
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

        let va_a = 0x2_0000_0000u64;
        let va_b = 0x2_0040_0000u64;
        os.register_page(va_a, 1, false);
        os.register_page(va_b, 2, true);
        os.protect_read_only(va_a, PAGE_SIZE, false).unwrap();
        os.protect_read_only(va_b, PAGE_SIZE, true).unwrap();

        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(va_a, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        space
            .map_va(
                va_b,
                h,
                2,
                MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED | MAP_FLAG_ORIG_EXEC,
            )
            .unwrap();

        let pin = space.begin_kernel_write(va_a, PAGE_SIZE).unwrap();
        assert_eq!(pin.pinned_page_count(), 1);
        assert!(!space.is_va_guarded(va_a));
        assert!(space.is_va_guarded(va_b));
        assert_eq!(
            space
                .watch_entry(h.id)
                .unwrap()
                .kernel_pin_count
                .load(Ordering::Acquire),
            1
        );

        assert_eq!(
            space.handle_veh_write_fault(va_b + 128),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va_b));
        assert_eq!(
            space
                .watch_entry(h.id)
                .unwrap()
                .kernel_pin_count
                .load(Ordering::Acquire),
            1
        );
        assert!(space.dirty_bitset().contains(h.id));

        pin.finish(true);
        assert_eq!(
            space
                .watch_entry(h.id)
                .unwrap()
                .kernel_pin_count
                .load(Ordering::Acquire),
            0
        );
        assert_eq!(
            space.handle_veh_write_fault(0x3_0000_0000),
            VehAction::ContinueSearch
        );
    }

    #[test]
    fn veh_cas_retry_returns_continue_execution_when_racing_thread_unprotects() {
        use std::sync::Mutex;

        type HookFn = Box<dyn FnMut(u64) + Send>;

        struct RacingProtectOps {
            inner: VirtualPageProtectOps,
            on_fault_protect: Mutex<Option<HookFn>>,
        }

        impl PageProtectOps for RacingProtectOps {
            fn protect_read_only(
                &self,
                va: u64,
                byte_len: u64,
                orig_exec: bool,
            ) -> Result<(), MemoryError> {
                self.inner.protect_read_only(va, byte_len, orig_exec)
            }
            fn protect_read_write(
                &self,
                va: u64,
                byte_len: u64,
                orig_exec: bool,
            ) -> Result<(), MemoryError> {
                self.inner.protect_read_write(va, byte_len, orig_exec)
            }
            fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, orig_exec: bool) -> bool {
                let ok = self
                    .inner
                    .protect_read_write_in_fault(va, byte_len, orig_exec);
                if let Some(hook) = self.on_fault_protect.lock().unwrap().as_mut() {
                    hook(va);
                }
                ok
            }
            fn get_write_watch_reset(
                &self,
                base_va: u64,
                byte_len: u64,
                out_pages: &mut Vec<u64>,
            ) -> Result<(), MemoryError> {
                self.inner
                    .get_write_watch_reset(base_va, byte_len, out_pages)
            }
        }

        let ops = Arc::new(RacingProtectOps {
            inner: VirtualPageProtectOps::new(),
            on_fault_protect: Mutex::new(None),
        });
        let space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 16,
                    ..Default::default()
                },
                Arc::clone(&ops) as Arc<dyn PageProtectOps>,
            )
            .unwrap(),
        );

        let va = 0x2_0000_0000u64;
        ops.inner.register_page(va, 1, false);
        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();

        // Case 1: Racing thread clears IS_GUARDED right before CAS -> MUST return ContinueExecution!
        {
            let sp = Arc::clone(&space);
            *ops.on_fault_protect.lock().unwrap() = Some(Box::new(move |page_va| {
                if let Some(cur) = sp.radix().load(page_va) {
                    let _ = sp
                        .radix()
                        .compare_exchange_leaf(page_va, cur, cur.with_guarded(false));
                }
            }));
        }
        assert_eq!(
            space.handle_veh_write_fault(va + 64),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va));

        // Case 2: Racing thread remaps to a fresh guarded leaf once -> CAS retries and succeeds!
        space.unmap_va(va).unwrap();
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        {
            let sp = Arc::clone(&space);
            let mut fired = false;
            *ops.on_fault_protect.lock().unwrap() = Some(Box::new(move |page_va| {
                if !fired {
                    fired = true;
                    if let Some(cur) = sp.radix().load(page_va) {
                        let bumped = VaLeaf::new(
                            cur.frame_id,
                            cur.mapping_gen.wrapping_add(1),
                            cur.map_flags,
                        );
                        let _ = sp.radix().compare_exchange_leaf(page_va, cur, bumped);
                    }
                }
            }));
        }
        assert_eq!(
            space.handle_veh_write_fault(va + 128),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va));

        // Case 3: Racing thread unmaps the page before CAS -> returns ContinueSearch.
        space.unmap_va(va).unwrap();
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        {
            let sp = Arc::clone(&space);
            *ops.on_fault_protect.lock().unwrap() = Some(Box::new(move |page_va| {
                if let Some(cur) = sp.radix().load(page_va) {
                    let _ = sp
                        .radix()
                        .compare_exchange_leaf(page_va, cur, VaLeaf::UNMAPPED);
                }
            }));
        }
        assert_eq!(
            space.handle_veh_write_fault(va + 256),
            VehAction::ContinueSearch
        );
    }

    #[test]
    fn veh_returns_continue_execution_on_concurrent_post_unprotect_fault() {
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
        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_guest_page(GuestPageNumber(9), sec, WritePolicy::GpuPreferred)
            .unwrap();
        let va = 0x2_0000_0000u64;
        os.register_page(va, 1, false);
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        os.protect_read_only(va, PAGE_SIZE, false).unwrap();

        // Thread 1 handles the write fault, restores RW, clears IS_GUARDED, and bumps write_seq.
        assert_eq!(
            space.handle_veh_write_fault(va + 32),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va));

        // Thread 2 arrives late from a simultaneous SIGSEGV on the same page after Thread 1
        // already cleared IS_GUARDED and restored RW -> must STILL return ContinueExecution!
        assert_eq!(
            space.handle_veh_write_fault(va + 64),
            VehAction::ContinueExecution
        );

        // Multi-alias frame isolation: arming a second alias `va_alias` of the SAME physical
        // frame `h` must NOT clear `MAP_FLAG_VEH_UNPROTECTED` on `va`.
        let va_alias = 0x2_0002_0000u64;
        os.register_page(va_alias, 1, false);
        space
            .map_va(va_alias, h, 3, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        let alias_leaf = space.radix().load(va_alias).unwrap();
        assert!(
            space
                .radix()
                .compare_exchange_leaf(va_alias, alias_leaf, alias_leaf.with_guarded(true))
                .is_ok()
        );
        assert_eq!(
            space.handle_veh_write_fault(va + 96),
            VehAction::ContinueExecution
        );

        // By contrast, a fresh never-guarded page returns ContinueSearch.
        let sec2 = SectionView::try_new_zeroed().unwrap();
        let h2 = space
            .allocate_guest_page(GuestPageNumber(10), sec2, WritePolicy::CpuPreferred)
            .unwrap();
        let va2 = 0x2_0001_0000u64;
        space.map_va(va2, h2, 2, MAP_FLAG_IS_MEM_MAPPED).unwrap();
        assert_eq!(
            space.handle_veh_write_fault(va2 + 16),
            VehAction::ContinueSearch
        );
    }

    #[test]
    fn mapped_vas_for_frame_tracks_aliases_and_rejects_stale_gen() {
        let os = Arc::new(VirtualPageProtectOps::new());
        let space = AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                piece_hash_lru_cap_bytes: 1024 * 1024,
                snapshot_ring_bytes: 1024 * 1024,
                ..Default::default()
            },
            os,
        )
        .unwrap();
        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        assert!(space.mapped_vas_for_frame(h).is_empty());

        let va1 = 0x2_0010_0000u64;
        let va2 = 0x2_0020_0000u64;
        space.map_va(va1, h, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
        space.map_va(va2, h, 2, MAP_FLAG_IS_MEM_MAPPED).unwrap();
        let vas = space.mapped_vas_for_frame(h);
        assert_eq!(vas.as_slice(), &[va1, va2]);

        let stale = crate::va_map::FrameHandle::new(h.id, h.frame_gen.wrapping_add(1));
        assert!(space.mapped_vas_for_frame(stale).is_empty());

        space.unmap_va(va1).unwrap();
        assert_eq!(space.mapped_vas_for_frame(h).as_slice(), &[va2]);
    }

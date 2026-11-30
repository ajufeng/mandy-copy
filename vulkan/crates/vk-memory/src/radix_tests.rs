use super::*;

#[test]
fn va_radix_bounds_and_two_alias_mapping() {
    let table = VaRadixTable::try_new().unwrap();

    // Out-of-bounds 47-bit check.
    assert_eq!(table.load(MAX_GUEST_VA), None);
    assert_eq!(table.load(u64::MAX), None);
    assert!(table.map_page(MAX_GUEST_VA, PhysFrameId(1), 0).is_err());

    // Highest valid 47-bit page is in bounds and initially UNMAPPED.
    let top_va = MAX_GUEST_VA - 65_536;
    assert_eq!(table.load(top_va), Some(VaLeaf::UNMAPPED));

    // Map two distinct VAs (alias A and alias B) to the same physical frame 7.
    let va_a = 0x2_0000_0000u64;
    let va_b = 0x2_4000_0000u64;
    let (_, leaf_a) = table
        .map_page(
            va_a,
            PhysFrameId(7),
            MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED,
        )
        .unwrap();
    let (_, leaf_b) = table
        .map_page(
            va_b,
            PhysFrameId(7),
            MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED,
        )
        .unwrap();

    assert_eq!(leaf_a.frame_id, 7);
    assert_eq!(leaf_a.mapping_gen, 1);
    assert!(leaf_a.is_guarded());
    assert_eq!(leaf_b.frame_id, 7);
    assert_eq!(leaf_b.mapping_gen, 1);
    assert!(leaf_b.is_guarded());

    // Clearing IS_GUARDED on alias A leaves alias B guarded!
    let unguarded_a = leaf_a.with_guarded(false);
    assert!(table.compare_exchange_leaf(va_a, leaf_a, unguarded_a).is_ok());
    assert!(!table.load(va_a).unwrap().is_guarded());
    assert!(table.load(va_b).unwrap().is_guarded());
}

#[test]
fn va_radix_mapping_gen_prevents_aba_on_unmap_remap() {
    let table = VaRadixTable::try_new().unwrap();
    let va = 0x2_0010_0000u64;

    let (_, first) = table
        .map_page(va, PhysFrameId(10), MAP_FLAG_IS_MEM_MAPPED)
        .unwrap();
    assert_eq!(first.mapping_gen, 1);

    // Unmap bumps mapping_gen to 2 and sets INVALID_FRAME.
    let (_, unmapped) = table.unmap_page(va).unwrap();
    assert_eq!(unmapped.frame_id, INVALID_FRAME);
    assert_eq!(unmapped.mapping_gen, 2);

    // Remap to the SAME frame_id 10 bumps mapping_gen to 3 -> stale CAS with `first` fails!
    let (_, remapped) = table
        .map_page(va, PhysFrameId(10), MAP_FLAG_IS_MEM_MAPPED)
        .unwrap();
    assert_eq!(remapped.frame_id, 10);
    assert_eq!(remapped.mapping_gen, 3);

    assert!(
        table
            .compare_exchange_leaf(va, first, first.with_guarded(true))
            .is_err()
    );
}

#[test]
fn frame_watch_entry_decouples_pin_from_state_and_flags() {
    let table = HostVec::<FrameWatchEntry>::try_new_zeroed(4).unwrap();
    let entry = &table[0];
    entry.set_flags(WATCH_FLAG_HAS_WRITE_VALUE);
    entry.inc_kernel_pin();
    entry.set_state(FrameState::CpuDirty);

    assert_eq!(entry.load_state(Ordering::Acquire), FrameState::CpuDirty);
    assert!(entry.has_write_value(Ordering::Acquire));
    assert_eq!(entry.kernel_pin_count.load(Ordering::Acquire), 1);

    assert!(
        entry
            .compare_exchange_state(FrameState::CpuDirty, FrameState::SharedClean)
            .is_ok()
    );
    assert!(entry.has_write_value(Ordering::Acquire));
    assert_eq!(entry.kernel_pin_count.load(Ordering::Acquire), 1);
}

#[test]
fn dirty_bitset_set_collect_clear_drain() {
    let bs = AtomicDirtyBitset::try_new(200).unwrap();
    assert!(bs.is_empty());
    assert!(!bs.set(PhysFrameId(0)));
    assert!(!bs.set(PhysFrameId(63)));
    assert!(!bs.set(PhysFrameId(64)));
    assert!(!bs.set(PhysFrameId(199)));
    assert!(bs.set(PhysFrameId(64)));

    let mut list = Vec::new();
    bs.collect_dirty(&mut list);
    assert_eq!(
        list,
        vec![
            PhysFrameId(0),
            PhysFrameId(63),
            PhysFrameId(64),
            PhysFrameId(199)
        ]
    );

    assert!(bs.clear(PhysFrameId(63)));
    list.clear();
    bs.drain_dirty(&mut list);
    assert_eq!(list, vec![PhysFrameId(0), PhysFrameId(64), PhysFrameId(199)]);
    assert!(bs.is_empty());
}

//! Live Linux host integration tests and portable PAL verification suite for `vk-os-pal`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(target_os = "linux")]
use vk_os_pal::{PAGE_GRANULARITY, PageProt, VirtualMemoryPal};
use vk_os_pal::{
    AudioFormat, AudioSink, DisplaySurfaceKind, GamepadButtons, GuestPeb, GuestTeb,
    HeadlessWindowHost, InputSource, NtSyncDriver, NtWaitResult, NullInputSource, PalError,
    SilentAudioSink, WaitResult, WindowHost, wait_on_address_u64, wake_by_address_all,
    wake_by_address_single,
};

#[test]
fn portable_wait_on_address_upper32_and_device_lost_stress() {
    let fence = Arc::new(AtomicU64::new(0x0000_0000_0000_0042));

    // Immediate non-blocking return when value already differs.
    assert_eq!(
        wait_on_address_u64(&fence, 0, Some(Duration::from_millis(50))),
        WaitResult::ValueChanged
    );

    // Finite timeout expires cleanly when value stays equal to undesired.
    assert_eq!(
        wait_on_address_u64(&fence, 0x42, Some(Duration::from_millis(10))),
        WaitResult::TimedOut
    );

    // Upper-32-bit-only transition: low 32 bits STAY `0x42`, only upper 32 bits change!
    let f_writer = Arc::clone(&fence);
    let writer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        f_writer.store(0x0000_0001_0000_0042, Ordering::Release);
        wake_by_address_all(&f_writer);
    });
    let res = wait_on_address_u64(&fence, 0x0000_0000_0000_0042, Some(Duration::from_secs(2)));
    assert!(matches!(res, WaitResult::Woken | WaitResult::ValueChanged));
    assert_eq!(fence.load(Ordering::Acquire), 0x0000_0001_0000_0042);
    writer.join().unwrap();

    // Multi-threaded stress: 8 waiters woken by `u64::MAX` device-lost broadcast + single wakes.
    for round in 0..8u64 {
        let base_val = (round << 32) | 0xDEAD_BEEF;
        fence.store(base_val, Ordering::Release);

        let mut handles = Vec::new();
        for _ in 0..8 {
            let f = Arc::clone(&fence);
            handles.push(std::thread::spawn(move || {
                let outcome = wait_on_address_u64(&f, base_val, Some(Duration::from_secs(5)));
                assert!(matches!(
                    outcome,
                    WaitResult::Woken | WaitResult::ValueChanged
                ));
                assert_eq!(f.load(Ordering::Acquire), u64::MAX);
            }));
        }

        std::thread::sleep(Duration::from_millis(3));
        fence.store(u64::MAX, Ordering::Release);
        wake_by_address_all(&fence);

        for h in handles {
            h.join().unwrap();
        }
    }

    // Single-wake test.
    fence.store(100, Ordering::Release);
    let f_single = Arc::clone(&fence);
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        f_single.store(101, Ordering::Release);
        wake_by_address_single(&f_single);
    });
    let r = wait_on_address_u64(&fence, 100, Some(Duration::from_secs(2)));
    assert!(matches!(r, WaitResult::Woken | WaitResult::ValueChanged));
    assert_eq!(fence.load(Ordering::Acquire), 101);
    t.join().unwrap();
}

fn exercise_ntsync_driver(driver: &NtSyncDriver) {
    // 1. Semaphore create / wait_any / release / timeout.
    let sem = driver.create_semaphore(1, 3).unwrap();
    assert_eq!(
        driver
            .wait_any(&[&sem], 1, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );
    assert_eq!(
        driver
            .wait_any(&[&sem], 1, Some(Duration::from_millis(5)))
            .unwrap(),
        NtWaitResult::TimedOut
    );
    assert_eq!(sem.release_semaphore(2).unwrap(), 0);
    assert_eq!(
        driver
            .wait_any(&[&sem], 1, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );
    assert_eq!(
        driver
            .wait_any(&[&sem], 1, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );

    // 2. Manual-reset and auto-reset events (plus huge Duration::MAX checked-add safety).
    let ev_manual = driver.create_event(true, false).unwrap();
    let ev_auto = driver.create_event(false, false).unwrap();
    assert_eq!(
        driver
            .wait_any(&[&ev_manual, &ev_auto], 1, Some(Duration::from_millis(5)))
            .unwrap(),
        NtWaitResult::TimedOut
    );
    assert!(!ev_auto.set_event().unwrap());
    assert_eq!(
        driver
            .wait_any(&[&ev_manual, &ev_auto], 1, Some(Duration::MAX))
            .unwrap(),
        NtWaitResult::Signaled(1)
    );
    // Auto-reset event consumed automatically.
    assert_eq!(
        driver
            .wait_any(&[&ev_auto], 1, Some(Duration::from_millis(5)))
            .unwrap(),
        NtWaitResult::TimedOut
    );

    // 3. Atomic `wait_all`: must NOT consume `ev_auto` while `ev_manual` is still unsignaled.
    ev_auto.set_event().unwrap();
    assert_eq!(
        driver
            .wait_all(&[&ev_manual, &ev_auto], 1, Some(Duration::from_millis(5)))
            .unwrap(),
        NtWaitResult::TimedOut
    );
    // Now signal `ev_manual` too -> both are ready and `wait_all` succeeds!
    ev_manual.set_event().unwrap();
    assert_eq!(
        driver
            .wait_all(&[&ev_manual, &ev_auto], 1, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );
    // Manual event stays signaled, auto event was atomically reset.
    assert_eq!(
        driver
            .wait_any(&[&ev_manual], 1, Some(Duration::from_millis(10)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );
    assert_eq!(
        driver
            .wait_any(&[&ev_auto], 1, Some(Duration::from_millis(5)))
            .unwrap(),
        NtWaitResult::TimedOut
    );

    // 4. Mutex recursive acquire, unlock, invalid kill checks, and kill -> Abandoned.
    let mtx = driver.create_mutex(0, 0).unwrap();
    assert!(mtx.kill_mutex(0).is_err());
    assert!(mtx.kill_mutex(10).is_err());
    assert_eq!(
        driver
            .wait_any(&[&mtx], 10, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );
    // Recursive re-acquire by same owner succeeds immediately.
    assert_eq!(
        driver
            .wait_any(&[&mtx], 10, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Signaled(0)
    );
    // Different owner times out while owner 10 holds it and cannot kill it.
    assert!(mtx.kill_mutex(20).is_err());
    assert_eq!(
        driver
            .wait_any(&[&mtx], 20, Some(Duration::from_millis(5)))
            .unwrap(),
        NtWaitResult::TimedOut
    );
    assert_eq!(mtx.unlock_mutex(10).unwrap(), 2);
    // Kill owner 10 while count == 1 -> owner 20 observes `Abandoned(0)`.
    mtx.kill_mutex(10).unwrap();
    assert_eq!(
        driver
            .wait_any(&[&mtx], 20, Some(Duration::from_millis(50)))
            .unwrap(),
        NtWaitResult::Abandoned(0)
    );
    assert_eq!(mtx.unlock_mutex(20).unwrap(), 1);
}

#[test]
fn portable_ntsync_fallback_cross_driver_rejection_and_host_io_traits() {
    let fallback_a = NtSyncDriver::new_fallback();
    let fallback_b = NtSyncDriver::new_fallback();
    exercise_ntsync_driver(&fallback_a);

    // Cross-driver fallback object mixing MUST be rejected cleanly!
    let ev_a = fallback_a.create_event(true, true).unwrap();
    assert!(matches!(
        fallback_b.wait_any(&[&ev_a], 1, Some(Duration::from_millis(1))),
        Err(PalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        fallback_b.wait_all(&[&ev_a], 1, Some(Duration::from_millis(1))),
        Err(PalError::InvalidArgument { .. })
    ));

    // Verify GuestTeb / GuestPeb layout helpers and Wayland-only/headless host I/O traits.
    let peb = GuestPeb::new_boxed();
    let mut teb = GuestTeb::new_boxed();
    teb.set_peb(&*peb as *const GuestPeb);
    teb.set_last_error(0xDEAD_BEEF);
    teb.set_tls_slot(63, 0x1234_5678_9ABC_DEF0).unwrap();
    assert!(teb.set_tls_slot(64, 0).is_err());
    assert_eq!(teb.last_error(), 0xDEAD_BEEF);
    assert_eq!(teb.tls_slot(63), Some(0x1234_5678_9ABC_DEF0));

    let mut win = HeadlessWindowHost::new(1280, 720);
    assert_eq!(win.surface_kind(), DisplaySurfaceKind::Headless);
    assert!(win.required_vulkan_instance_extensions().is_empty());
    win.set_title("test");

    let mut audio = SilentAudioSink::new(AudioFormat::console_spatial_71());
    audio.start().unwrap();
    assert_eq!(audio.write_interleaved_f32(&[0.0; 16]).unwrap(), 2);
    audio.stop().unwrap();

    let mut input = NullInputSource;
    input.poll();
    assert_eq!(input.gamepad_count(), 0);
    assert_eq!(input.take_mouse_delta(), (0.0, 0.0));
    assert!(GamepadButtons(GamepadButtons::A | GamepadButtons::B).contains(GamepadButtons::A));
}

#[cfg(target_os = "linux")]
mod linux_live {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::AtomicUsize;

    use vk_memory::{
        AddressSpace, AddressSpaceConfig, MAP_FLAG_IS_GUARDED, MAP_FLAG_IS_MEM_MAPPED, PAGE_SIZE,
        PageProtectOps, WritePolicy,
    };
    use vk_os_pal::{
        HostPageProtectOps, HostVirtualMemory, NtSyncBackendKind, PageRegion, SigAltStackGuard,
        SigsegvGuard, UffdPagemapWatcher, WriteWatchMode, decode_pagemap_regions_to_64k_pages,
        map_section_shadow_view, probe_uffd_pagemap_scan, probe_write_watch_capabilities,
    };

    /// 1. 64 KiB `memfd_create` multi-VA aliasing, independent protections, and `va + len` overflow checks.
    #[test]
    fn linux_memfd_64k_multi_va_aliasing_and_overflow_rejection() {
        let vmem = HostVirtualMemory::new();

        // Reject `va == 0` and `va + len` overflow before touching any kernel syscall!
        let overflow_va = usize::MAX - PAGE_GRANULARITY + 1;
        let overflow_len = 2 * PAGE_GRANULARITY;
        let probe_section = vmem.create_section(2 * PAGE_GRANULARITY).unwrap();
        assert!(vmem.reserve_placeholder(Some(overflow_va), overflow_len).is_err());
        assert!(vmem.commit_private(Some(overflow_va), overflow_len, PageProt::ReadWrite, false).is_err());
        // SAFETY: All calls below fail argument validation before invoking any OS syscall.
        unsafe {
            assert!(vmem.split_placeholder(overflow_va, PAGE_GRANULARITY, overflow_len).is_err());
            assert!(vmem.coalesce_placeholders(overflow_va, overflow_len).is_err());
            assert!(vmem.release_placeholder(overflow_va, overflow_len).is_err());
            assert!(vmem.release_placeholder(0, PAGE_GRANULARITY).is_err());
            assert!(vmem.map_section_view(&probe_section, 0, overflow_va, overflow_len, PageProt::ReadWrite).is_err());
            assert!(vmem.unmap_view(overflow_va, overflow_len, true).is_err());
            assert!(vmem.protect_range(overflow_va, overflow_len, PageProt::ReadOnly).is_err());
            assert!(vmem.decommit(overflow_va, overflow_len).is_err());
            assert!(vmem.discard_pages(overflow_va, overflow_len).is_err());
            assert!(vmem.release_private(overflow_va, overflow_len).is_err());
        }

        // Reserve a 256 KiB placeholder, split into 64 KiB + 192 KiB, then split second into 64 + 128.
        let ph_all = vmem.reserve_placeholder(None, 4 * PAGE_GRANULARITY).unwrap();
        assert_eq!(ph_all.base_va % PAGE_GRANULARITY, 0);
        assert_eq!(ph_all.checked_end_va(), Some(ph_all.base_va + ph_all.byte_len));

        // SAFETY: `ph_all` is a live 256 KiB placeholder exclusively owned by this test.
        let (ph_a, ph_rest) = unsafe {
            vmem.split_placeholder(ph_all.base_va, PAGE_GRANULARITY, ph_all.byte_len)
                .unwrap()
        };
        // SAFETY: `ph_rest` is a live 192 KiB placeholder exclusively owned by this test.
        let (ph_b, ph_tail) = unsafe {
            vmem.split_placeholder(ph_rest.base_va, PAGE_GRANULARITY, ph_rest.byte_len)
                .unwrap()
        };

        let section = vmem.create_section(2 * PAGE_GRANULARITY).unwrap();
        // SAFETY: `ph_a` and `ph_b` are disjoint 64 KiB placeholders owned by this test.
        let (view_a, view_b) = unsafe {
            (
                vmem.map_section_view(&section, 0, ph_a.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
                    .unwrap(),
                vmem.map_section_view(&section, 0, ph_b.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
                    .unwrap(),
            )
        };
        let shadow = map_section_shadow_view(&section, 0, PAGE_GRANULARITY).unwrap();

        assert_ne!(view_a.base_va, view_b.base_va);
        assert_eq!(view_a.base_va % PAGE_GRANULARITY, 0);
        assert_eq!(view_b.base_va % PAGE_GRANULARITY, 0);

        // Write pattern through alias A -> verify immediate visibility through alias B and shadow.
        let pattern_a = 0x55AA_1234_9876_FEDC_u64;
        // SAFETY: `view_a` is a valid 64 KiB `ReadWrite` mapping.
        unsafe {
            ptr::write_volatile(view_a.base_va as *mut u64, pattern_a);
            ptr::write_volatile((view_a.base_va + 4096) as *mut u64, !pattern_a);
        }
        // SAFETY: `view_b` aliases the same physical `memfd` offset 0.
        let read_b0 = unsafe { ptr::read_volatile(view_b.base_va as *const u64) };
        // SAFETY: `view_b + 4096` is in bounds of the 64 KiB view.
        let read_b1 = unsafe { ptr::read_volatile((view_b.base_va + 4096) as *const u64) };
        assert_eq!(read_b0, pattern_a);
        assert_eq!(read_b1, !pattern_a);

        let mut shadow_bytes = [0u8; 8];
        shadow.read_bytes(0, &mut shadow_bytes).unwrap();
        assert_eq!(u64::from_le_bytes(shadow_bytes), pattern_a);

        // Protect alias A ReadOnly while alias B stays ReadWrite!
        // SAFETY: `view_a` is a live 64 KiB mapping owned by this test with no live Rust references.
        unsafe {
            vmem.protect_range(view_a.base_va, PAGE_GRANULARITY, PageProt::ReadOnly)
                .unwrap();
        }
        let pattern_b = 0xCAFE_BABE_DEAD_BEEF_u64;
        // SAFETY: `view_b` remains `ReadWrite` independently of alias A's `mprotect(PROT_READ)`.
        unsafe {
            ptr::write_volatile(view_b.base_va as *mut u64, pattern_b);
        }
        // Reading through ReadOnly alias A immediately observes alias B's write!
        // SAFETY: `view_a` is `ReadOnly` and readable.
        let read_a = unsafe { ptr::read_volatile(view_a.base_va as *const u64) };
        assert_eq!(read_a, pattern_b);

        // Unmap preserving placeholder, coalesce back, and release cleanly.
        let _ = ph_tail;
        // SAFETY: All views/placeholders belong exclusively to this test and have no live refs.
        unsafe {
            vmem.unmap_view(view_a.base_va, PAGE_GRANULARITY, true)
                .unwrap();
            vmem.unmap_view(view_b.base_va, PAGE_GRANULARITY, true)
                .unwrap();
            let coalesced = vmem
                .coalesce_placeholders(ph_all.base_va, ph_all.byte_len)
                .unwrap();
            assert_eq!(coalesced, ph_all);
            vmem.release_placeholder(coalesced.base_va, coalesced.byte_len)
                .unwrap();
        }

        // Private commit + discard_pages (zero-fill) + decommit + release.
        let priv_va = vmem
            .commit_private(None, PAGE_GRANULARITY, PageProt::ReadWrite, false)
            .unwrap();
        assert_eq!(priv_va % PAGE_GRANULARITY, 0);
        // SAFETY: `priv_va` is a committed 64 KiB `ReadWrite` anonymous page owned by this test.
        unsafe {
            ptr::write_volatile(priv_va as *mut u64, 0x1122_3344_5566_7788);
            vmem.discard_pages(priv_va, PAGE_GRANULARITY).unwrap();
            let after_discard = ptr::read_volatile(priv_va as *const u64);
            assert_eq!(after_discard, 0);
            vmem.decommit(priv_va, PAGE_GRANULARITY).unwrap();
            vmem.release_private(priv_va, PAGE_GRANULARITY).unwrap();
        }

        // Hole punch on the memfd releases physical backing pages cleanly.
        section.punch_hole(0, PAGE_GRANULARITY).unwrap();
    }

    static FOREIGN_PAGE_VA: AtomicUsize = AtomicUsize::new(0);
    static FOREIGN_CHAIN_HITS: AtomicUsize = AtomicUsize::new(0);
    static MAPERR_PAGE_VA: AtomicUsize = AtomicUsize::new(0);
    static MAPERR_CHAIN_HITS: AtomicUsize = AtomicUsize::new(0);

    /// Sentinel previous `SIGSEGV` handler verifying that `SigsegvGuard` chains cleanly on
    /// `ContinueSearch` for foreign `SEGV_ACCERR` pages AND unmapped `SEGV_MAPERR` pages.
    unsafe extern "C" fn sentinel_prev_sigsegv(
        _sig: libc::c_int,
        info: *mut libc::siginfo_t,
        _uctx: *mut c_void,
    ) {
        if info.is_null() {
            return;
        }
        // SAFETY: Kernel passes a valid `siginfo_t`.
        let (fault_va, si_code) = unsafe { ((*info).si_addr() as usize, (*info).si_code) };

        let expected_foreign = FOREIGN_PAGE_VA.load(Ordering::Acquire);
        if si_code == vk_os_pal::watch::linux_sigsegv::SEGV_ACCERR
            && expected_foreign != 0
            && fault_va >= expected_foreign
            && fault_va < expected_foreign + PAGE_GRANULARITY
        {
            FOREIGN_CHAIN_HITS.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `expected_foreign` is our test's private 64 KiB page.
            unsafe {
                let _ = libc::mprotect(
                    expected_foreign as *mut c_void,
                    PAGE_GRANULARITY,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
            }
            return;
        }

        let expected_maperr = MAPERR_PAGE_VA.load(Ordering::Acquire);
        if si_code == vk_os_pal::watch::linux_sigsegv::SEGV_MAPERR
            && expected_maperr != 0
            && fault_va >= expected_maperr
            && fault_va < expected_maperr + PAGE_GRANULARITY
        {
            MAPERR_CHAIN_HITS.fetch_add(1, Ordering::AcqRel);
            // Map a real RW anonymous page at `expected_maperr` so the faulting instruction can
            // resume cleanly after verifying `SEGV_MAPERR` bypassed `AddressSpace` and chained!
            // SAFETY: `expected_maperr` was reserved and unmapped solely for this `SEGV_MAPERR` test.
            unsafe {
                let _ = libc::mmap(
                    expected_maperr as *mut c_void,
                    PAGE_GRANULARITY,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                );
            }
        }
    }

    /// 2. Live `SIGSEGV(SA_SIGINFO | SA_ONSTACK)` write-fault recovery wired to
    ///    `vk_memory::AddressSpace`, `errno` preservation, `SEGV_MAPERR` chaining,
    ///    foreign-page chaining, and nested `SigAltStackGuard` rejection.
    #[test]
    fn linux_sigsegv_live_fault_recovery_errno_and_maperr_chaining() {
        let vmem = HostVirtualMemory::new();
        let os_protect = Arc::new(HostPageProtectOps::new());
        let space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 64,
                    piece_hash_lru_cap_bytes: 1024 * 1024,
                    snapshot_ring_bytes: 1024 * 1024,
                    ..Default::default()
                },
                Arc::clone(&os_protect) as Arc<dyn PageProtectOps>,
            )
            .unwrap(),
        );

        // Install a per-thread 64 KiB `sigaltstack` and verify nested install & overflow are rejected.
        let _alt_stack = SigAltStackGuard::install(65_536).unwrap();
        assert!(matches!(
            SigAltStackGuard::install(65_536),
            Err(PalError::AlreadyActive { .. })
        ));
        assert!(SigAltStackGuard::install(usize::MAX).is_err());

        // Install our sentinel previous `SIGSEGV` handler BEFORE installing `SigsegvGuard`!
        // SAFETY: `libc::sigaction` is a plain C struct safe to zero-initialize.
        let mut prev_before_test: libc::sigaction =
            unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
        // SAFETY: `libc::sigaction` is a plain C struct safe to zero-initialize.
        let mut sentinel_sa: libc::sigaction =
            unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
        sentinel_sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        sentinel_sa.sa_sigaction = sentinel_prev_sigsegv as *const () as usize;
        // SAFETY: Initialize empty signal mask and install sentinel handler.
        unsafe {
            libc::sigemptyset(&mut sentinel_sa.sa_mask);
            assert_eq!(
                libc::sigaction(libc::SIGSEGV, &sentinel_sa, &mut prev_before_test),
                0
            );
        }

        // Reserve a real 64 KiB guest VA strictly below `vk_memory::MAX_GUEST_VA` (1 TiB).
        let guest_hint = 0x0000_0028_0000_0000usize; // 160 GiB
        let ph = vmem
            .reserve_placeholder(Some(guest_hint), PAGE_GRANULARITY)
            .unwrap();
        assert!((ph.base_va as u64) < vk_memory::MAX_GUEST_VA);

        let section = vmem.create_section(PAGE_GRANULARITY).unwrap();
        // SAFETY: `ph` is a fresh 64 KiB placeholder exclusively owned by this test.
        let view = unsafe {
            vmem.map_section_view(&section, 0, ph.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
                .unwrap()
        };
        let shadow = map_section_shadow_view(&section, 0, PAGE_GRANULARITY).unwrap();

        let frame = space
            .allocate_physical_frame(Some(Arc::clone(&shadow)), true, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(
                view.base_va as u64,
                frame,
                1,
                MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED,
            )
            .unwrap();
        os_protect
            .protect_read_only(view.base_va as u64, PAGE_SIZE, false)
            .unwrap();
        assert!(space.is_va_guarded(view.base_va as u64));

        // Untracked foreign `ReadOnly` page (`SEGV_ACCERR` -> `ContinueSearch` -> chain).
        let foreign_va = vmem
            .commit_private(None, PAGE_GRANULARITY, PageProt::ReadOnly, false)
            .unwrap();
        FOREIGN_CHAIN_HITS.store(0, Ordering::Release);
        FOREIGN_PAGE_VA.store(foreign_va, Ordering::Release);

        // Unmapped address (`SEGV_MAPERR` -> bypasses write-guard callback -> chain).
        let maperr_ph = vmem.reserve_placeholder(None, PAGE_GRANULARITY).unwrap();
        let maperr_va = maperr_ph.base_va;
        // SAFETY: Releasing our own fresh placeholder creates a genuinely unmapped VA (`SEGV_MAPERR`).
        unsafe {
            vmem.release_placeholder(maperr_va, PAGE_GRANULARITY)
                .unwrap();
        }
        MAPERR_CHAIN_HITS.store(0, Ordering::Release);
        MAPERR_PAGE_VA.store(maperr_va, Ordering::Release);

        // Install `SigsegvGuard` wired directly to `AddressSpace::handle_veh_write_fault`.
        let guard = SigsegvGuard::install_for_address_space(Arc::clone(&space)).unwrap();

        // A. Trigger a REAL hardware write fault on the guarded `AddressSpace` page AND verify
        //    thread-local `errno` is preserved verbatim across the fault handler!
        let sentinel_errno = libc::EACCES;
        let magic = 0x4C45_4F4E_4944_4121_u64;
        // SAFETY: Sets thread-local `errno`, triggers a guarded write fault recovered by
        // `sigsegv_trampoline`, and reads `errno` immediately afterward.
        let errno_after = unsafe {
            *libc::__errno_location() = sentinel_errno;
            ptr::write_volatile((view.base_va + 256) as *mut u64, magic);
            *libc::__errno_location()
        };
        assert_eq!(
            errno_after, sentinel_errno,
            "SIGSEGV handler must preserve thread-local errno"
        );
        assert_eq!(space.veh_fault_count(), 1);
        assert!(!space.is_va_guarded(view.base_va as u64));
        assert!(space.dirty_bitset().contains(frame.id));
        let mut check_bytes = [0u8; 8];
        shadow.read_bytes(256, &mut check_bytes).unwrap();
        assert_eq!(u64::from_le_bytes(check_bytes), magic);

        // B. Trigger a write fault on the UNTRACKED foreign `ReadOnly` page -> MUST chain!
        let foreign_magic = 0xBEEF_CAFE_0102_0304_u64;
        // SAFETY: `SigsegvGuard` returns `ContinueSearch` and chains to `sentinel_prev_sigsegv`.
        unsafe {
            ptr::write_volatile(foreign_va as *mut u64, foreign_magic);
        }
        assert_eq!(FOREIGN_CHAIN_HITS.load(Ordering::Acquire), 1);
        // SAFETY: `foreign_va` was unprotected by `sentinel_prev_sigsegv`.
        let foreign_read = unsafe { ptr::read_volatile(foreign_va as *const u64) };
        assert_eq!(foreign_read, foreign_magic);

        // C. Trigger a `SEGV_MAPERR` fault on the unmapped VA -> MUST bypass callback and chain!
        let maperr_magic = 0x0BAD_F00D_1234_5678_u64;
        // SAFETY: `si_code == SEGV_MAPERR` bypasses `AddressSpace` and chains to `sentinel_prev_sigsegv`,
        // which maps an RW page at `maperr_va` so the store completes cleanly.
        unsafe {
            ptr::write_volatile(maperr_va as *mut u64, maperr_magic);
        }
        assert_eq!(MAPERR_CHAIN_HITS.load(Ordering::Acquire), 1);
        assert_eq!(space.veh_fault_count(), 1);
        // SAFETY: `maperr_va` was mapped RW by `sentinel_prev_sigsegv`.
        let maperr_read = unsafe { ptr::read_volatile(maperr_va as *const u64) };
        assert_eq!(maperr_read, maperr_magic);

        // Teardown in strict reverse order.
        drop(guard);
        FOREIGN_PAGE_VA.store(0, Ordering::Release);
        MAPERR_PAGE_VA.store(0, Ordering::Release);
        // SAFETY: Restore the original process `SIGSEGV` action and unmap test pages.
        unsafe {
            assert_eq!(
                libc::sigaction(libc::SIGSEGV, &prev_before_test, ptr::null_mut()),
                0
            );
            space.unmap_va(view.base_va as u64).unwrap();
            vmem.unmap_view(view.base_va, PAGE_GRANULARITY, false)
                .unwrap();
            vmem.release_private(foreign_va, PAGE_GRANULARITY).unwrap();
            vmem.release_private(maperr_va, PAGE_GRANULARITY).unwrap();
        }
    }

    /// 3. Live `UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` probe & dirty-page harvest on `MEM_MAPPED`.
    #[test]
    fn linux_uffd_pagemap_scan_probe_and_mem_mapped_harvest() {
        let report = probe_uffd_pagemap_scan();
        let caps = probe_write_watch_capabilities();

        // Validate 64 KiB coalescing state logic unconditionally (works even in seccomp sandboxes).
        let base = 0x4_0000_0000u64;
        let synthetic = [
            PageRegion {
                start: base,
                end: base + 4096,
                categories: vk_os_pal::watch::linux_uffd::PAGE_IS_WRITTEN,
            },
            PageRegion {
                start: base + 0x2_0000,
                end: base + 0x2_8000,
                categories: vk_os_pal::watch::linux_uffd::PAGE_IS_WRITTEN,
            },
        ];
        let mut decoded = Vec::new();
        assert_eq!(
            decode_pagemap_regions_to_64k_pages(&synthetic, &mut decoded),
            2
        );
        assert_eq!(decoded, vec![base, base + 0x2_0000]);

        match UffdPagemapWatcher::try_new() {
            Ok(watcher) => {
                assert_eq!(caps.best_mode, WriteWatchMode::UffdPagemapScan);
                let vmem = HostVirtualMemory::new();
                let len = 3 * PAGE_GRANULARITY;
                let ph = vmem.reserve_placeholder(None, len).unwrap();
                let section = vmem.create_section(len).unwrap();
                // SAFETY: `ph` is a fresh 3-page placeholder owned by this test.
                let view = unsafe {
                    vmem.map_section_view(&section, 0, ph.base_va, len, PageProt::ReadWrite)
                        .unwrap()
                };

                for i in 0..3 {
                    // SAFETY: `view` is a live `ReadWrite` 3-page `memfd` mapping.
                    unsafe {
                        ptr::write_volatile(
                            (view.base_va + i * PAGE_GRANULARITY) as *mut u64,
                            i as u64,
                        );
                    }
                }

                if watcher.supports_shmem() {
                    watcher.register_range(view.base_va, len).unwrap();
                    watcher.write_protect(view.base_va, len, true).unwrap();

                    // SAFETY: `UFFD_FEATURE_WP_ASYNC` resolves WP transparently in kernel space.
                    unsafe {
                        ptr::write_volatile(view.base_va as *mut u64, 0xAA);
                        ptr::write_volatile((view.base_va + 2 * PAGE_GRANULARITY) as *mut u64, 0xCC);
                    }

                    let mut dirty = Vec::new();
                    watcher
                        .harvest_dirty_pages(view.base_va, len, true, &mut dirty)
                        .unwrap();
                    assert_eq!(
                        dirty,
                        vec![
                            view.base_va as u64,
                            (view.base_va + 2 * PAGE_GRANULARITY) as u64
                        ]
                    );

                    let mut dirty2 = Vec::new();
                    watcher
                        .harvest_dirty_pages(view.base_va, len, true, &mut dirty2)
                        .unwrap();
                    assert!(dirty2.is_empty());

                    watcher.unregister_range(view.base_va, len).unwrap();
                }

                // SAFETY: `view` belongs exclusively to this test.
                unsafe {
                    vmem.unmap_view(view.base_va, len, false).unwrap();
                }
            }
            Err(PalError::Unsupported { feature, reason }) => {
                assert_eq!(caps.best_mode, WriteWatchMode::SigsegvGuard);
                assert!(!report.detail.is_empty());
                eprintln!(
                    "note: UFFD_FEATURE_WP_ASYNC unavailable in this sandbox ({feature}: {reason}); \
                     pagemap_scan_supported={}, cleanly fell back to SigsegvGuard",
                    report.pagemap_scan_supported
                );
            }
            Err(other) => panic!("unexpected UffdPagemapWatcher error: {other}"),
        }
    }

    /// 4. Live `/dev/ntsync` probe + kernel ioctl test (with graceful fallback check).
    #[test]
    fn linux_ntsync_kernel_probe_and_fallback() {
        let driver = NtSyncDriver::open_or_fallback();
        match NtSyncDriver::open_kernel_only() {
            Ok(kernel_drv) => {
                assert_eq!(kernel_drv.backend_kind(), NtSyncBackendKind::KernelNtSync);
                assert_eq!(driver.backend_kind(), NtSyncBackendKind::KernelNtSync);
                exercise_ntsync_driver(&kernel_drv);
            }
            Err(err) => {
                assert_eq!(driver.backend_kind(), NtSyncBackendKind::UserspaceFallback);
                exercise_ntsync_driver(&driver);
                eprintln!("note: /dev/ntsync unavailable ({err}); verified UserspaceFallback");
            }
        }
    }

    /// 5. Live x86-64 `ScopedGuestGs` executing real inline `mov rax, gs:[0x30]` & `gs:[0x68]`,
    ///    verifying exact `GuestTeb` self-pointer, PEB, `LastErrorValue`, TLS slot, nested restore,
    ///    and non-canonical LA48 `GS:` rejection via `arch_prctl` without `#GP`!
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn linux_x64_scoped_guest_gs_inline_asm_teb_access_and_non_canonical_rejection() {
        use core::arch::asm;
        use vk_os_pal::teb::write_gs_base;
        use vk_os_pal::{ScopedGuestGs, active_gs_mechanism, read_gs_base};

        let orig_gs = read_gs_base();

        // Non-canonical LA48 address (`>= 1 << 47`) MUST delegate to `arch_prctl` and return
        // `Err(...)` cleanly instead of raising `#GP` in `wrgsbase`!
        let non_canonical_la48 = 0x0000_8000_0000_0000_u64;
        // SAFETY: `write_gs_base` delegates addresses `>= 1 << 47` to `arch_prctl(ARCH_SET_GS)`,
        // which safely rejects non-canonical/kernel addresses with `EPERM`/`EINVAL`.
        let bad_res = unsafe { write_gs_base(non_canonical_la48) };
        assert!(
            bad_res.is_err(),
            "non-canonical LA48 GS base 0x{non_canonical_la48:x} must be rejected without #GP"
        );
        assert_eq!(read_gs_base(), orig_gs);

        let peb = GuestPeb::new_boxed();
        let mut teb_a = GuestTeb::new_boxed();
        teb_a.set_peb(&*peb as *const GuestPeb);
        teb_a.set_client_id(0x1111, 0x2222);
        teb_a.set_last_error(0x1337_BEEF);
        teb_a.set_tls_slot(7, 0xCAFE_BABE_DEAD_F00D).unwrap();

        let mut teb_b = GuestTeb::new_boxed();
        teb_b.set_last_error(0x4242_9999);

        let teb_a_ptr = (&*teb_a as *const GuestTeb) as usize as u64;
        let teb_b_ptr = (&*teb_b as *const GuestTeb) as usize as u64;
        let peb_ptr = (&*peb as *const GuestPeb) as usize as u64;

        {
            let guard_a = ScopedGuestGs::enter(&teb_a).unwrap();
            assert_eq!(guard_a.previous_gs(), orig_gs);
            assert_eq!(guard_a.active_gs(), teb_a_ptr);
            assert_eq!(guard_a.mechanism(), active_gs_mechanism());

            let gs_self: u64;
            let gs_peb: u64;
            let gs_last_err: u32;
            let gs_tls7: u64;
            // SAFETY: `guard_a` installed pinned `teb_a` in `GS:` for this thread.
            unsafe {
                asm!(
                    "mov {self_out}, gs:[0x30]",
                    "mov {peb_out}, gs:[0x60]",
                    "mov {err_out:e}, dword ptr gs:[0x68]",
                    "mov {tls_out}, gs:[0x14B8]",
                    self_out = out(reg) gs_self,
                    peb_out = out(reg) gs_peb,
                    err_out = out(reg) gs_last_err,
                    tls_out = out(reg) gs_tls7,
                    options(nostack, readonly, preserves_flags),
                );
            }
            assert_eq!(gs_self, teb_a_ptr);
            assert_eq!(gs_peb, peb_ptr);
            assert_eq!(gs_last_err, 0x1337_BEEF);
            assert_eq!(gs_tls7, 0xCAFE_BABE_DEAD_F00D);

            // Nested `ScopedGuestGs` swaps to `teb_b` and restores `teb_a` on LIFO drop.
            {
                let guard_b = ScopedGuestGs::enter(&teb_b).unwrap();
                assert_eq!(guard_b.previous_gs(), teb_a_ptr);
                assert_eq!(guard_b.active_gs(), teb_b_ptr);

                let inner_self: u64;
                let inner_err: u32;
                // SAFETY: `guard_b` installed pinned `teb_b` in `GS:`.
                unsafe {
                    asm!(
                        "mov {self_out}, gs:[0x30]",
                        "mov {err_out:e}, dword ptr gs:[0x68]",
                        self_out = out(reg) inner_self,
                        err_out = out(reg) inner_err,
                        options(nostack, readonly, preserves_flags),
                    );
                }
                assert_eq!(inner_self, teb_b_ptr);
                assert_eq!(inner_err, 0x4242_9999);
            }

            // Outer `teb_a` must be restored cleanly after `guard_b` dropped.
            assert_eq!(read_gs_base(), teb_a_ptr);
            let restored_err: u32;
            // SAFETY: `guard_a` is still active and `teb_a` is restored in `GS:`.
            unsafe {
                asm!(
                    "mov {err_out:e}, dword ptr gs:[0x68]",
                    err_out = out(reg) restored_err,
                    options(nostack, readonly, preserves_flags),
                );
            }
            assert_eq!(restored_err, 0x1337_BEEF);
        }

        // Original `GS:` base restored cleanly on outer drop!
        assert_eq!(read_gs_base(), orig_gs);
    }
}

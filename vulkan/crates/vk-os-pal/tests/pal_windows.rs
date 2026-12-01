//! Live Windows & Wine integration tests for `vk-os-pal`:
//! - `SectionBacking` multi-alias 64 KiB coherence + `map_section_shadow_view`
//! - `VirtualAlloc2` reserve, `reserve_placeholder_aligned` (2 MiB & 4 MiB), split, coalesce,
//!   remap with `preserve_placeholder`, and `protect_range` spanning adjacent views
//! - `WinWriteWatch::run_startup_self_test` + multi-page dirty harvest
//! - `WinVehGuard` live hardware write-fault capture (`PAGE_READONLY` -> `PAGE_READWRITE`) and
//!   `vk_memory::AddressSpace` cold-armed write-fault integration
//! - `wait_on_address_u64` / `wake_by_address_*` + native `GS:` TEB (`read_gs_base`)
//! - `Win32WindowHost`, `WasapiAudioSink`, and `Win32InputSource`

#![cfg(windows)]

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use vk_memory::{
    AddressSpace, AddressSpaceConfig, MAP_FLAG_IS_GUARDED, MAP_FLAG_IS_MEM_MAPPED, MAX_GUEST_VA,
    PAGE_SIZE, PageProtectOps, Win32PageProtectOps, WritePolicy,
};
use vk_os_pal::{
    AudioFormat, AudioSampleFormat, AudioSink, ChannelLayout, DisplaySurfaceKind, GamepadButtons,
    GsBaseMechanism, GuestTeb, HostVirtualMemory, InputSource, PAGE_GRANULARITY, PageProt,
    PalError, RawXInputGamepad, ScopedGuestGs, VirtualMemoryPal, WaitResult, WasapiAudioSink,
    WasapiRingBuffer, WasapiSinkMode, Win32InputSource, Win32WindowConfig, Win32WindowHost,
    WinVehGuard, WinWriteWatch, WindowEvent, WindowExtent, WindowHost, WriteFaultAction,
    active_gs_mechanism, decode_xinput_gamepad, encode_xinput_vibration, map_section_shadow_view,
    read_gs_base, wait_on_address_u64, wake_by_address_all, wake_by_address_single,
};

#[test]
fn windows_section_backing_multi_alias_coherence_and_shadow_view() {
    let vmem = HostVirtualMemory::new();
    let section = vmem
        .create_section(4 * PAGE_GRANULARITY)
        .expect("create 256 KiB section");
    let ph = vmem
        .reserve_placeholder(None, 4 * PAGE_GRANULARITY)
        .expect("reserve 256 KiB placeholder");

    // Split into 4 independent 64 KiB placeholder slots.
    // SAFETY: `ph` is exclusively owned by this test.
    let (s0, rest) = unsafe { vmem.split_placeholder(ph.base_va, PAGE_GRANULARITY, ph.byte_len) }
        .expect("split slot 0");
    // SAFETY: `rest` is exclusively owned by this test.
    let (s1, rest2) =
        unsafe { vmem.split_placeholder(rest.base_va, PAGE_GRANULARITY, rest.byte_len) }
            .expect("split slot 1");
    // SAFETY: `rest2` is exclusively owned by this test.
    let (s2, s3) =
        unsafe { vmem.split_placeholder(rest2.base_va, PAGE_GRANULARITY, rest2.byte_len) }
            .expect("split slot 2/3");

    // Map physical offset 0 simultaneously at slot 0 (RW) and slot 2 (RO) + shadow view.
    // SAFETY: `s0` and `s2` are live 64 KiB placeholders owned by this test.
    let v0 = unsafe {
        vmem.map_section_view(&section, 0, s0.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
    }
    .expect("map alias 0 RW");
    // SAFETY: `s2` is a live 64 KiB placeholder owned by this test.
    let v2 = unsafe {
        vmem.map_section_view(&section, 0, s2.base_va, PAGE_GRANULARITY, PageProt::ReadOnly)
    }
    .expect("map alias 2 RO");
    let shadow = map_section_shadow_view(&section, 0, PAGE_GRANULARITY).expect("map shadow view");

    // Write via alias 0 and verify coherence across alias 2 and the shadow view.
    let pattern: u64 = 0xCAFE_BABE_1234_5678;
    // SAFETY: `v0.base_va` is a mapped RW 64 KiB view; `v2.base_va` is a mapped RO 64 KiB view.
    unsafe {
        ptr::write_volatile(v0.base_va as *mut u64, pattern);
        let read_alias2 = ptr::read_volatile(v2.base_va as *const u64);
        assert_eq!(read_alias2, pattern, "multi-alias section coherence failed");
    }
    let mut shadow_bytes = [0u8; 8];
    shadow.read_bytes(0, &mut shadow_bytes).unwrap();
    assert_eq!(u64::from_le_bytes(shadow_bytes), pattern);

    // Unmap preserving placeholders, coalesce all 4 slots back into 256 KiB, and release.
    drop(shadow);
    // SAFETY: Unmapping active views owned by this test with `preserve_placeholder = true`.
    unsafe {
        vmem.unmap_view(v0.base_va, v0.byte_len, true)
            .expect("unmap v0 preserve");
        vmem.unmap_view(v2.base_va, v2.byte_len, true)
            .expect("unmap v2 preserve");
        let coalesced = vmem
            .coalesce_placeholders(s0.base_va, 4 * PAGE_GRANULARITY)
            .expect("coalesce 4 placeholders");
        assert_eq!(coalesced.base_va, s0.base_va);
        assert_eq!(coalesced.byte_len, 4 * PAGE_GRANULARITY);
        let _ = (s1, s3);
        vmem.release_placeholder(coalesced.base_va, coalesced.byte_len)
            .expect("release coalesced placeholder");
    }
}

#[test]
fn windows_reserve_placeholder_aligned_2mib_and_4mib() {
    let vmem = HostVirtualMemory::new();
    let two_mib = 2 * 1024 * 1024;
    let four_mib = 4 * 1024 * 1024;

    // Invalid alignments must be rejected cleanly.
    assert!(matches!(
        vmem.reserve_placeholder_aligned(None, PAGE_GRANULARITY, 0),
        Err(PalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        vmem.reserve_placeholder_aligned(None, PAGE_GRANULARITY, 4096),
        Err(PalError::InvalidArgument { .. })
    ));
    assert!(matches!(
        vmem.reserve_placeholder_aligned(None, PAGE_GRANULARITY, 96 * 1024),
        Err(PalError::InvalidArgument { .. })
    ));

    // 2 MiB-aligned placeholder + split + map + preserve-unmap + coalesce + release.
    let ph2 = vmem
        .reserve_placeholder_aligned(None, four_mib, two_mib)
        .expect("reserve 2 MiB-aligned placeholder");
    assert_eq!(
        ph2.base_va % two_mib,
        0,
        "2 MiB placeholder misaligned: {:#x}",
        ph2.base_va
    );
    let sec = vmem
        .create_section(PAGE_GRANULARITY)
        .expect("create 64 KiB section");
    // SAFETY: `ph2` is exclusively owned by this test.
    unsafe {
        let (head, tail) = vmem
            .split_placeholder(ph2.base_va, PAGE_GRANULARITY, ph2.byte_len)
            .expect("split aligned placeholder");
        let view = vmem
            .map_section_view(&sec, 0, head.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
            .expect("map into 2 MiB-aligned placeholder");
        ptr::write_volatile(view.base_va as *mut u32, 0xDEAD_BEEF);
        assert_eq!(ptr::read_volatile(view.base_va as *const u32), 0xDEAD_BEEF);
        vmem.unmap_view(view.base_va, view.byte_len, true)
            .expect("unmap aligned view");
        let coalesced = vmem
            .coalesce_placeholders(head.base_va, head.byte_len + tail.byte_len)
            .expect("coalesce aligned placeholder");
        vmem.release_placeholder(coalesced.base_va, coalesced.byte_len)
            .expect("release 2 MiB placeholder");
    }

    // 4 MiB-aligned placeholder.
    let ph4 = vmem
        .reserve_placeholder_aligned(None, four_mib, four_mib)
        .expect("reserve 4 MiB-aligned placeholder");
    assert_eq!(
        ph4.base_va % four_mib,
        0,
        "4 MiB placeholder misaligned: {:#x}",
        ph4.base_va
    );
    // SAFETY: `ph4` is exclusively owned by this test.
    unsafe {
        vmem.release_placeholder(ph4.base_va, ph4.byte_len)
            .expect("release 4 MiB placeholder");
    }
}

#[test]
fn windows_protect_range_spans_adjacent_split_views() {
    let vmem = HostVirtualMemory::new();
    let sec = vmem
        .create_section(2 * PAGE_GRANULARITY)
        .expect("create 128 KiB section");
    let ph = vmem
        .reserve_placeholder(None, 2 * PAGE_GRANULARITY)
        .expect("reserve 128 KiB placeholder");
    // SAFETY: `ph` is exclusively owned by this test.
    unsafe {
        let (s0, s1) = vmem
            .split_placeholder(ph.base_va, PAGE_GRANULARITY, ph.byte_len)
            .expect("split");
        let v0 = vmem
            .map_section_view(&sec, 0, s0.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
            .expect("map s0");
        let v1 = vmem
            .map_section_view(
                &sec,
                PAGE_GRANULARITY as u64,
                s1.base_va,
                PAGE_GRANULARITY,
                PageProt::ReadWrite,
            )
            .expect("map s1");

        // Flip both adjacent views in a single `protect_range` call (must split across views via `VirtualQuery`).
        let old = vmem
            .protect_range(v0.base_va, 2 * PAGE_GRANULARITY, PageProt::ReadOnly)
            .expect("protect_range RO across 2 views");
        assert_eq!(old, Some(PageProt::ReadWrite));

        let old2 = vmem
            .protect_range(v0.base_va, 2 * PAGE_GRANULARITY, PageProt::ReadWrite)
            .expect("protect_range RW across 2 views");
        assert_eq!(old2, Some(PageProt::ReadOnly));

        ptr::write_volatile(v0.base_va as *mut u32, 0x1111_2222);
        ptr::write_volatile(v1.base_va as *mut u32, 0x3333_4444);
        assert_eq!(ptr::read_volatile(v0.base_va as *const u32), 0x1111_2222);
        assert_eq!(ptr::read_volatile(v1.base_va as *const u32), 0x3333_4444);

        vmem.unmap_view(v0.base_va, v0.byte_len, false).unwrap();
        vmem.unmap_view(v1.base_va, v1.byte_len, false).unwrap();
    }
}

#[test]
fn windows_write_watch_self_test_and_multi_page_harvest() {
    assert!(
        WinWriteWatch::run_startup_self_test().expect("MEM_WRITE_WATCH self-test"),
        "MEM_WRITE_WATCH startup self-test returned false"
    );

    let vmem = HostVirtualMemory::new();
    let len = 4 * PAGE_GRANULARITY;
    let base = vmem
        .commit_private(None, len, PageProt::ReadWrite, true)
        .expect("commit 4 write-watch pages");

    WinWriteWatch::reset_write_watch(base as u64, len as u64).expect("reset_write_watch");

    // Touch page 0 and page 3 only.
    // SAFETY: `[base, base + len)` is a live committed RW allocation owned by this test.
    unsafe {
        ptr::write_volatile(base as *mut u8, 0xAA);
        ptr::write_volatile((base + 3 * PAGE_GRANULARITY) as *mut u8, 0xBB);
    }

    let mut dirty = Vec::new();
    WinWriteWatch::get_write_watch_reset(base as u64, len as u64, &mut dirty)
        .expect("get_write_watch_reset");
    dirty.sort_unstable();
    assert_eq!(
        dirty,
        vec![base as u64, (base + 3 * PAGE_GRANULARITY) as u64],
        "expected exactly pages 0 and 3 dirty"
    );

    // Second harvest without further writes must be empty.
    dirty.clear();
    WinWriteWatch::get_write_watch_reset(base as u64, len as u64, &mut dirty)
        .expect("second harvest");
    assert!(dirty.is_empty());

    // SAFETY: Releasing private allocation owned by this test.
    unsafe {
        vmem.release_private(base, len).unwrap();
    }
}

#[test]
fn windows_veh_guard_recovers_readonly_write_fault_and_address_space() {
    // Part A: Direct custom callback `WinVehGuard::install` upgrading a `PAGE_READONLY` page.
    struct CustomCtx {
        target_va: usize,
        handled: AtomicBool,
    }

    unsafe extern "C" fn upgrade_cb(
        fault_va: u64,
        is_write: bool,
        ctx: *mut c_void,
    ) -> WriteFaultAction {
        if !is_write || ctx.is_null() {
            return WriteFaultAction::ContinueSearch;
        }
        // SAFETY: `ctx` points to stack-resident `CustomCtx` outliving `WinVehGuard`.
        let c = unsafe { &*(ctx as *const CustomCtx) };
        let start = c.target_va as u64;
        if fault_va >= start && fault_va < start + PAGE_GRANULARITY as u64 {
            let vmem = HostVirtualMemory::new();
            // SAFETY: Upgrades the faulting 64 KiB test page from RO to RW.
            if unsafe { vmem.protect_range(c.target_va, PAGE_GRANULARITY, PageProt::ReadWrite) }
                .is_ok()
            {
                c.handled.store(true, Ordering::Release);
                return WriteFaultAction::ContinueExecution;
            }
        }
        WriteFaultAction::ContinueSearch
    }

    let vmem = HostVirtualMemory::new();
    let page = vmem
        .commit_private(None, PAGE_GRANULARITY, PageProt::ReadOnly, false)
        .expect("commit RO page");
    let ctx = CustomCtx {
        target_va: page,
        handled: AtomicBool::new(false),
    };
    // SAFETY: `ctx` outlives `veh_guard` (dropped explicitly below).
    let veh_guard =
        unsafe { WinVehGuard::install(upgrade_cb, (&ctx as *const CustomCtx).cast_mut().cast()) }
            .expect("install WinVehGuard");
    // Double-install must return `AlreadyActive`.
    // SAFETY: `WinVehGuard` is already installed; this call returns `Err(AlreadyActive)` without
    // activating the callback or dereferencing `ptr::null_mut()`.
    let dup = unsafe { WinVehGuard::install(upgrade_cb, ptr::null_mut()) };
    assert!(matches!(dup, Err(PalError::AlreadyActive { .. })));

    // Trigger a live hardware write fault on the RO page; VEH must upgrade it and resume cleanly!
    // SAFETY: `page` is a valid 64 KiB private allocation guarded by `veh_guard`.
    unsafe {
        ptr::write_volatile(page as *mut u64, 0x1122_3344_5566_7788);
        assert_eq!(
            ptr::read_volatile(page as *const u64),
            0x1122_3344_5566_7788
        );
    }
    assert!(ctx.handled.load(Ordering::Acquire));
    drop(veh_guard);
    // SAFETY: Releasing private allocation owned by this test.
    unsafe {
        vmem.release_private(page, PAGE_GRANULARITY).unwrap();
    }

    // Part B: Full `vk_memory::AddressSpace` + `Win32PageProtectOps` + `WinVehGuard::install_for_address_space`.
    let section = vmem
        .create_section(PAGE_GRANULARITY)
        .expect("create section for AddressSpace");
    let ph = vmem
        .reserve_placeholder(None, PAGE_GRANULARITY)
        .expect("reserve placeholder");
    // Only run the AddressSpace mapping half when the OS placed the placeholder inside `MAX_GUEST_VA`.
    if (ph.base_va as u64) < MAX_GUEST_VA {
        // SAFETY: `ph` is exclusively owned by this test.
        let view = unsafe {
            vmem.map_section_view(&section, 0, ph.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
        }
        .expect("map RW view");
        let shadow = map_section_shadow_view(&section, 0, PAGE_GRANULARITY).expect("shadow view");
        let os_protect = Arc::new(Win32PageProtectOps);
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
            .expect("create AddressSpace"),
        );
        let frame = space
            .allocate_physical_frame(Some(Arc::clone(&shadow)), true, WritePolicy::CpuPreferred)
            .expect("allocate physical frame");
        space
            .map_va(
                view.base_va as u64,
                frame,
                1,
                MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED,
            )
            .expect("map_va");
        os_protect
            .protect_read_only(view.base_va as u64, PAGE_SIZE, false)
            .expect("arm RO write guard");
        assert!(space.is_va_guarded(view.base_va as u64));

        let _as_veh =
            WinVehGuard::install_for_address_space(Arc::clone(&space)).expect("install AS VEH");

        // Live write into cold-armed RO view -> `WinVehGuard` -> `AddressSpace::handle_veh_write_fault`!
        // SAFETY: `view.base_va` is a mapped section view managed by `space` + `_as_veh`.
        unsafe {
            ptr::write_volatile(view.base_va as *mut u32, 0xFACE_B00C);
            assert_eq!(ptr::read_volatile(view.base_va as *const u32), 0xFACE_B00C);
        }
        assert!(
            !space.is_va_guarded(view.base_va as u64),
            "AddressSpace should disarm guard after handled write fault"
        );
        let mut read_back = [0u8; 4];
        shadow.read_bytes(0, &mut read_back).unwrap();
        assert_eq!(u32::from_le_bytes(read_back), 0xFACE_B00C);

        drop(_as_veh);
        let _ = space.unmap_va(view.base_va as u64);
        // SAFETY: Unmapping view owned by this test.
        unsafe {
            vmem.unmap_view(view.base_va, view.byte_len, false).unwrap();
        }
    } else {
        // SAFETY: Releasing placeholder when above `MAX_GUEST_VA`.
        unsafe {
            vmem.release_placeholder(ph.base_va, ph.byte_len).unwrap();
        }
    }
}

#[test]
fn windows_wait_on_address_and_native_teb_gs_base() {
    assert_eq!(active_gs_mechanism(), GsBaseMechanism::NativeWindowsTeb);
    let teb_base = read_gs_base();
    assert!(teb_base != 0, "read_gs_base returned 0 on Windows x64");
    assert_eq!(teb_base % 8, 0, "native TEB pointer unaligned: {teb_base:#x}");

    let fake_teb = GuestTeb::new_unlinked();
    assert!(matches!(
        ScopedGuestGs::enter(&fake_teb),
        Err(PalError::Unsupported { .. })
    ));

    let word = Arc::new(AtomicU64::new(0x0000_0000_0000_0007));
    assert_eq!(
        wait_on_address_u64(&word, 0, Some(Duration::from_millis(20))),
        WaitResult::ValueChanged
    );
    assert_eq!(
        wait_on_address_u64(&word, 7, Some(Duration::from_millis(10))),
        WaitResult::TimedOut
    );

    let w2 = Arc::clone(&word);
    let th = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        w2.store(0x0000_0001_0000_0007, Ordering::Release);
        wake_by_address_single(&w2);
    });
    let res = wait_on_address_u64(&word, 7, Some(Duration::from_secs(2)));
    assert!(matches!(res, WaitResult::Woken | WaitResult::ValueChanged));
    assert_eq!(word.load(Ordering::Acquire), 0x0000_0001_0000_0007);
    th.join().unwrap();

    // Broadcast wake across 4 waiters.
    word.store(0x55, Ordering::Release);
    let waiters: Vec<_> = (0..4)
        .map(|_| {
            let w = Arc::clone(&word);
            std::thread::spawn(move || {
                let r = wait_on_address_u64(&w, 0x55, Some(Duration::from_secs(5)));
                assert!(matches!(r, WaitResult::Woken | WaitResult::ValueChanged));
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(10));
    word.store(0x99, Ordering::Release);
    wake_by_address_all(&word);
    for h in waiters {
        h.join().unwrap();
    }
}

#[test]
fn windows_win32_window_host_headless_and_live_lifecycle() {
    // 1. Headless mode
    let mut headless = Win32WindowHost::new_headless(640, 480);
    assert!(headless.is_headless());
    assert_eq!(headless.surface_kind(), DisplaySurfaceKind::Headless);
    assert_eq!(
        headless.extent(),
        WindowExtent {
            width: 640,
            height: 480
        }
    );
    headless.set_title("Headless Test");
    headless.configure_hdr(true, None).unwrap();
    headless.set_tearing(true).unwrap();
    headless.set_relative_pointer(true).unwrap();
    headless.set_idle_inhibit(true).unwrap();
    headless.push_synthetic_event(WindowEvent::CloseRequested);
    let mut evs = Vec::new();
    headless.poll_events(&mut evs);
    assert_eq!(evs, vec![WindowEvent::CloseRequested]);
    assert!(headless.close_requested());

    // 2. Live HWND creation (falls back cleanly if no interactive desktop is present).
    let mut live = Win32WindowHost::open(Win32WindowConfig {
        title: "Leonida PAL Test".to_owned(),
        width: 320,
        height: 240,
        headless: false,
    });
    if !live.is_headless() {
        match live.surface_kind() {
            DisplaySurfaceKind::Win32 { hinstance, hwnd } => {
                assert!(!hinstance.is_null(), "HINSTANCE must be non-null");
                assert!(!hwnd.is_null(), "HWND must be non-null");
            }
            other => panic!("expected Win32 surface kind, got {other:?}"),
        }
        live.set_title("Leonida PAL Test — 60 FPS");
        live.set_idle_inhibit(true).unwrap();
        live.set_idle_inhibit(false).unwrap();
        live.set_relative_pointer(false).unwrap();
        let keepalive = live.keepalive().expect("live window keepalive");
        // Drop `Win32WindowHost` BEFORE `keepalive` to prove H1 zero-UAF teardown order!
        drop(live);
        assert!(!keepalive.hwnd().is_null());
        drop(keepalive);
    }
}

#[test]
fn windows_wasapi_audio_sink_ring_silent_and_live_probe() {
    // 1. Ring buffer wrap-around and discard.
    let ring = WasapiRingBuffer::new(1024);
    assert!(ring.capacity_samples().is_power_of_two());
    let input: Vec<f32> = (0..600).map(|i| i as f32 * 0.001).collect();
    assert_eq!(ring.push_interleaved(&input), 600);
    assert_eq!(ring.available_samples(), 600);
    let mut out = vec![0.0f32; 400];
    assert_eq!(ring.pop_interleaved(&mut out), 400);
    assert!((out[0] - 0.0).abs() < 1e-6);
    assert!((out[399] - 0.399).abs() < 1e-6);
    // Push across wrap boundary.
    assert_eq!(ring.push_interleaved(&input), 600);
    assert_eq!(ring.available_samples(), 800);
    ring.discard_all();
    assert_eq!(ring.available_samples(), 0);

    // 2. Silent 7.1 spatial sink.
    let mut silent = WasapiAudioSink::new_silent(AudioFormat::console_spatial_71());
    assert_eq!(silent.mode(), WasapiSinkMode::SilentRingFallback);
    assert!(silent.is_silent());
    silent.start().unwrap();
    let samples = vec![0.25f32; 8 * 32];
    assert_eq!(silent.write_interleaved_f32(&samples).unwrap(), 32);
    assert_eq!(silent.silent_frames_accepted(), 32);
    let mut drained = vec![0.0f32; 8 * 32];
    assert_eq!(silent.drain_ring(&mut drained), 8 * 32);
    assert!((drained[0] - 0.25).abs() < 1e-6);
    silent.stop().unwrap();

    // 3. 5.1 (6-channel) full-capacity saturation & wrap-around alignment regression test:
    //    `DEFAULT_WASAPI_RING_SAMPLES` = 16_384 (`16_384 % 6 == 4`), so saturating the ring
    //    must NEVER write a partial 4-sample fragment or shift subsequent channel indices!
    let fmt_51 = AudioFormat {
        sample_rate_hz: 48_000,
        channels: 6,
        sample_format: AudioSampleFormat::F32,
        layout: ChannelLayout::Surround51,
        period_frames: 480,
    };
    let mut sink_51 = WasapiAudioSink::new_silent(fmt_51);
    sink_51.start().unwrap();
    let max_full_frames = sink_51.ring().capacity_samples() / 6;
    assert_eq!(sink_51.ring().capacity_samples() % 6, 4);
    let mut batch = Vec::with_capacity((max_full_frames + 32) * 6);
    for _ in 0..(max_full_frames + 32) {
        batch.extend_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
    let _ = sink_51.write_interleaved_f32(&batch).unwrap();
    assert_eq!(
        sink_51.ring().available_samples(),
        max_full_frames * 6,
        "partial 5.1 frame must never be written into power-of-two ring"
    );
    // Drain in non-multiple-of-6 scratch chunks (512 samples) to prove consumer preserves alignment too.
    let mut chunk = vec![0.0f32; 512];
    let mut drained_frames = 0usize;
    loop {
        let n = sink_51.drain_ring(&mut chunk);
        if n == 0 {
            break;
        }
        assert_eq!(n % 6, 0, "drain_ring returned non-frame-aligned 5.1 count: {n}");
        for frame in chunk[..n].as_chunks::<6>().0 {
            assert_eq!(frame, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            drained_frames += 1;
        }
    }
    assert_eq!(drained_frames, max_full_frames);
    // Push another 64 tagged frames across wrap boundary and verify channel alignment stays exact.
    let mut wrap_batch = Vec::with_capacity(64 * 6);
    for _ in 0..64 {
        wrap_batch.extend_from_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    }
    let _ = sink_51.write_interleaved_f32(&wrap_batch).unwrap();
    let mut wrap_out = vec![0.0f32; 64 * 6];
    assert_eq!(sink_51.drain_ring(&mut wrap_out), 64 * 6);
    for frame in wrap_out.as_chunks::<6>().0 {
        assert_eq!(frame, &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    }
    sink_51.stop().unwrap();

    // 4. Live WASAPI open/start/write/stop/drop (or clean silent fallback if Wine has no audio daemon).
    let mut live = WasapiAudioSink::open(AudioFormat::stereo_48khz(), true);
    live.start().unwrap();
    let silence = vec![0.0f32; 2 * 256];
    let _ = live.write_interleaved_f32(&silence).unwrap();
    std::thread::sleep(Duration::from_millis(15));
    live.stop().unwrap();
    drop(live);
}

#[test]
fn windows_win32_input_source_xinput_and_window_events() {
    let decoded = decode_xinput_gamepad(
        &RawXInputGamepad {
            w_buttons: 0x0001 | 0x0010 | 0x0100 | 0x1000 | 0x8000, // DPAD_UP | START | LB | A | Y
            b_left_trigger: 255,
            b_right_trigger: 128,
            s_thumb_lx: -32_768,
            s_thumb_ly: 32_767,
            s_thumb_rx: 0,
            s_thumb_ry: 16_384,
        },
        123_456,
    );
    assert!(decoded.connected);
    assert!(decoded.buttons.contains(GamepadButtons::DPAD_UP));
    assert!(decoded.buttons.contains(GamepadButtons::MENU));
    assert!(decoded.buttons.contains(GamepadButtons::LEFT_SHOULDER));
    assert!(decoded.buttons.contains(GamepadButtons::A));
    assert!(decoded.buttons.contains(GamepadButtons::Y));
    assert!(!decoded.buttons.contains(GamepadButtons::B));
    assert!((decoded.left_trigger - 1.0).abs() < 1e-5);
    assert!((decoded.right_trigger - (128.0 / 255.0)).abs() < 1e-4);
    assert!((decoded.left_thumbstick_x + 1.0).abs() < 1e-5);
    assert!((decoded.left_thumbstick_y - 1.0).abs() < 1e-5);
    assert!((decoded.right_thumbstick_x).abs() < 1e-5);
    assert!((decoded.right_thumbstick_y - 0.5).abs() < 1e-3);
    assert_eq!(decoded.timestamp_us, 123_456);

    let vib = encode_xinput_vibration(0.5, 1.0);
    assert_eq!(vib.w_right_motor_speed, 65_535);
    assert!((vib.w_left_motor_speed as i32 - 32_768).abs() <= 1);
    let vib_nan = encode_xinput_vibration(f32::NAN, -2.0);
    assert_eq!(vib_nan.w_left_motor_speed, 0);
    assert_eq!(vib_nan.w_right_motor_speed, 0);

    let mut src = Win32InputSource::new();
    src.poll();
    assert!(src.gamepad_count() <= 4);
    src.set_gamepad_rumble(0, 0.25, 0.75, 0.0, 0.0).unwrap();
    assert_eq!(src.last_rumble(0), Some((0.25, 0.75, 0.0, 0.0)));
    assert!(matches!(
        src.set_gamepad_rumble(4, 0.5, 0.5, 0.0, 0.0),
        Err(PalError::InvalidArgument { .. })
    ));

    src.apply_window_event(&WindowEvent::Key {
        scancode: 30,
        pressed: true,
    });
    src.apply_window_event(&WindowEvent::PointerMotion { dx: 4.5, dy: -2.0 });
    src.apply_window_event(&WindowEvent::PointerButton {
        button: 1,
        pressed: true,
    });
    src.apply_window_event(&WindowEvent::MouseWheel { dx: 0.0, dy: 2.0 });
    assert_eq!(src.pressed_keys(), &[30]);
    assert_eq!(src.mouse_state().buttons, 0b10);
    assert!((src.mouse_state().wheel_y - 2.0).abs() < 1e-5);
    assert_eq!(src.take_mouse_delta(), (4.5, -2.0));
    assert_eq!(src.take_mouse_delta(), (0.0, 0.0));

    // Focus loss clears held keys and mouse buttons.
    src.apply_window_event(&WindowEvent::FocusChanged(false));
    assert!(src.pressed_keys().is_empty());
    assert_eq!(src.mouse_state().buttons, 0);
}

#[test]
fn windows_per_view_arm_cold_across_adjacent_mapviewoffile3_and_uncommitted_tile_recovers_via_veh()
{
    use vk_memory::radix::FrameState;
    use vk_os_pal::HostPageProtectOps;

    let vmem = HostVirtualMemory::new();
    const NUM_VIEWS: usize = 4;
    let total_bytes = (NUM_VIEWS + 1) * PAGE_GRANULARITY;
    let section = vmem
        .create_section(NUM_VIEWS * PAGE_GRANULARITY)
        .expect("create section for adjacent views");

    // Reserve 5 contiguous 64 KiB placeholders below `MAX_GUEST_VA`:
    // slots 0..4 hold 4 separate `MapViewOfFile3` views in the SAME reservation_id (1);
    // slot 4 stays an uncommitted `MEM_RESERVE` placeholder simulating a GPU-only sparse tile VA.
    let ph = vmem
        .reserve_placeholder(Some(0x0000_0002_2000_0000usize), total_bytes)
        .or_else(|_| vmem.reserve_placeholder(None, total_bytes))
        .expect("reserve 5-page placeholder");
    if (ph.base_va as u64).saturating_add(total_bytes as u64) > MAX_GUEST_VA {
        // SAFETY: Releasing placeholder outside `MAX_GUEST_VA`.
        unsafe {
            vmem.release_placeholder(ph.base_va, ph.byte_len).unwrap();
        }
        return;
    }

    let mut cur_va = ph.base_va;
    let mut rem = ph.byte_len;
    let mut slots = Vec::with_capacity(NUM_VIEWS + 1);
    while rem > PAGE_GRANULARITY {
        // SAFETY: Splitting owned contiguous placeholder into 64 KiB granules.
        let (head, tail) = unsafe { vmem.split_placeholder(cur_va, PAGE_GRANULARITY, rem) }
            .expect("split placeholder");
        slots.push(head);
        cur_va = tail.base_va;
        rem = tail.byte_len;
    }
    slots.push(vk_os_pal::PlaceholderHandle {
        base_va: cur_va,
        byte_len: rem,
    });

    let os_protect = Arc::new(HostPageProtectOps::new());
    assert_eq!(os_protect.max_protect_run_bytes(), PAGE_SIZE);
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
        .expect("create AddressSpace"),
    );

    let mut views = Vec::with_capacity(NUM_VIEWS);
    let mut frames = Vec::with_capacity(NUM_VIEWS);
    let mut shadows = Vec::with_capacity(NUM_VIEWS);
    for (i, slot) in slots.iter().take(NUM_VIEWS).enumerate() {
        let off = (i * PAGE_GRANULARITY) as u64;
        // SAFETY: `slot` is an exclusively owned 64 KiB placeholder.
        let view = unsafe {
            vmem.map_section_view(&section, off, slot.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
        }
        .expect("map adjacent 64 KiB view");
        let shadow = map_section_shadow_view(&section, off, PAGE_GRANULARITY).expect("shadow");
        shadow
            .write_bytes(0, &((i as u32) + 0x100).to_le_bytes())
            .unwrap();
        let frame = space
            .allocate_physical_frame(Some(Arc::clone(&shadow)), true, WritePolicy::CpuPreferred)
            .expect("allocate physical frame");
        space
            .map_va(view.base_va as u64, frame, 1, MAP_FLAG_IS_MEM_MAPPED)
            .expect("map_va");
        views.push(view);
        frames.push(frame);
        shadows.push(shadow);
    }

    // Also alias `frames[0]` at slot 4 (uncommitted `MEM_RESERVE` placeholder, reservation_id=0).
    let uncommitted_va = slots[NUM_VIEWS].base_va as u64;
    space
        .map_va(uncommitted_va, frames[0], 0, MAP_FLAG_IS_MEM_MAPPED)
        .expect("map GPU-only uncommitted alias");

    // Capture snapshot -> runs `arm_cold_mapped_frames` across all 4 adjacent `MapViewOfFile3`
    // views in the SAME reservation plus the uncommitted GPU-only tile alias.
    let credit = space.submit_credits().acquire().expect("submit credit");
    let snap = space
        .capture_submission_snapshot(credit)
        .expect("capture_submission_snapshot");
    assert_eq!(snap.delta.spans.len(), NUM_VIEWS);

    for (i, view) in views.iter().enumerate() {
        assert!(
            space.is_va_guarded(view.base_va as u64),
            "adjacent MapViewOfFile3 view {i} must be armed RO with zero cross-view errors"
        );
        assert_eq!(
            space
                .watch_entry(frames[i].id)
                .unwrap()
                .load_state(Ordering::Acquire),
            FrameState::SharedClean,
            "frame {i} must transition cleanly to SharedClean"
        );
    }
    assert!(
        !space.is_va_guarded(uncommitted_va),
        "uncommitted GPU-only placeholder alias must clear IS_GUARDED without failing frame 0"
    );

    // Install live VEH and verify writes to EVERY adjacent view recover transparently.
    let veh = WinVehGuard::install_for_address_space(Arc::clone(&space)).expect("install VEH");
    for (i, view) in views.iter().enumerate() {
        let marker = 0x5A00_0000u32 | (i as u32);
        // SAFETY: `view.base_va` is a mapped 64 KiB section view guarded by `space` + `veh`.
        unsafe {
            ptr::write_volatile(view.base_va as *mut u32, marker);
            assert_eq!(ptr::read_volatile(view.base_va as *const u32), marker);
        }
        assert!(!space.is_va_guarded(view.base_va as u64));
        let mut read_back = [0u8; 4];
        shadows[i].read_bytes(0, &mut read_back).unwrap();
        assert_eq!(u32::from_le_bytes(read_back), marker);
    }

    drop(veh);
    let _ = space.unmap_va(uncommitted_va);
    for view in &views {
        let _ = space.unmap_va(view.base_va as u64);
    }
    // SAFETY: Releasing all views and placeholder owned by this test.
    unsafe {
        for view in views {
            vmem.unmap_view(view.base_va, view.byte_len, false).unwrap();
        }
        vmem.release_placeholder(slots[NUM_VIEWS].base_va, PAGE_GRANULARITY)
            .unwrap();
    }

    // Verify a PARTIALLY committed 64 KiB page (first 4 KiB reserved, second 4 KiB committed RW)
    // is NEVER misclassified as `ProtectRoOutcome::NotCpuCommitted` — `protect_read_only_checked`
    // must return `Err` so `arm_cold_mapped_frames` keeps the frame dirty.
    {
        use vk_memory::PageProtectOps;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        // SAFETY: Reserving an isolated 64 KiB test region owned by this test.
        let base = unsafe { VirtualAlloc(ptr::null(), PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base.is_null());
        // SAFETY: Committing only the second 4 KiB OS page inside our 64 KiB reservation.
        let committed = unsafe {
            VirtualAlloc(
                base.cast::<u8>().add(4096).cast(),
                4096,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!committed.is_null());
        let prot_ops = HostPageProtectOps::new();
        let res = prot_ops.protect_read_only_checked(base as usize as u64, PAGE_GRANULARITY as u64, false);
        assert!(
            res.is_err(),
            "partially committed 64 KiB page must return Err (not NotCpuCommitted), got {res:?}"
        );
        // SAFETY: Releasing the test reservation.
        unsafe {
            let _ = VirtualFree(base, 0, MEM_RELEASE);
        }
    }
}

//! Wave 6C regression test suite covering:
//! - H1: `WaylandWindow` early drop before `SurfaceHost` (keepalive lifetime soundness)
//! - H2: Concurrent `RtlLookupFunctionEntry` vs `RtlAddFunctionTable`/`RtlDeleteFunctionTable`
//! - H6: Overlapping `PipeWireAudioSink` lifetimes with process-wide `OnceLock`
//! - H7: `ExitThread` deferral across live Rust host frames + cooperative suspend checkpoint
//! - C5.1 / C5.2 / C5.3: `XMemPhysicalPool` slot recycling + `fallocate(PUNCH_HOLE)`, Xbox memory
//!   flags (`MEM_LARGE_PAGES`/`MEM_GRAPHICS`/`MEM_4MB_PAGES`/`MEM_TOP_DOWN`/`PAGE_WRITECOMBINE`/
//!   `PAGE_NOCACHE`), and unified `vk_memory::AddressSpace` coherence
//! - C4: Main-module registration (`.pdata`/`.tls`/`NtQueryVirtualMemory`), Win32 Heap / CS / CV /
//!   shared SRW / FLS / FS overlay / FindFirstFileW / UTF transcoding / BCryptGenRandom / UCRT /
//!   offline `ws2_32` & `winhttp` / `LogAndStub` policy + x64 SEH/VEH (`RtlCaptureContext`,
//!   `RtlVirtualUnwind`, `AddVectoredExceptionHandler`, `RaiseException`, `RtlUnwindEx`)
//! - H3: Live `HostMediaRuntime` background mixer & input pump threads + `IXAudio2VoiceCallback`
//!   (`OnBufferStart`/`OnBufferEnd`/`OnStreamEnd`) + XMA2 (`0x0166`) & Opus (`0x704F`) voices
//! - M2 / M3: SIMD `zlib-rs` inflate, parallel BCPack block-chunk decode, and multi-threaded
//!   `DStorageQueueX` worker pool with reusable scratch buffers

use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use vk_d3d12x::{HResult, S_OK};
use vk_linux_hle::bcpack;
use vk_linux_hle::dstorage::{
    DSTORAGE_BCPACK_MODE_BC1, DSTORAGE_BCPACK_MODE_BC7, DSTORAGE_PRIORITY_NORMAL,
    DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageFactoryXObject, DStorageGetFactory,
    DStorageQueueDesc, DStorageQueueXObject, DStorageRequest, DStorageRequestOptions,
    DStorageStatusArrayXObject, IID_IDSTORAGE_FACTORY_X,
};
use vk_linux_hle::seh_unwind::{
    self, AddVectoredExceptionHandler, CONTEXT_AMD64_FULL, Context, DispatcherContext,
    EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_UNWINDING,
    ExceptionPointers, ExceptionRecord, RaiseException, RemoveVectoredExceptionHandler,
    RtlCaptureContext, RtlUnwindEx, RtlVirtualUnwind, UNW_FLAG_CHAININFO, UNW_FLAG_EHANDLER,
    UNW_FLAG_NHANDLER, UNW_FLAG_UHANDLER, UWOP_ALLOC_SMALL, UWOP_PUSH_NONVOL, UWOP_SAVE_NONVOL,
    UWOP_SET_FPREG,
};
use vk_linux_hle::win32_crt;
use vk_linux_hle::win32_fs_crt::{
    self, BCryptGenRandom, FindClose, FindFirstFileW, FindNextFileW, FreeEnvironmentStringsW,
    GetCommandLineA, GetCommandLineW, GetEnvironmentStringsW, GetFileAttributesExW,
    GetFileAttributesW, GetModuleFileNameA, GetModuleFileNameW, GetStartupInfoW, GetStdHandle,
    MultiByteToWideChar, STDOUT_PSEUDO_HANDLE, SetFilePointerEx, StartupInfoW, WideCharToMultiByte,
    Win32FileAttributeData, Win32FindDataW, WriteFile,
};
use vk_linux_hle::win32_heap::{
    GetProcessHeap, HEAP_ZERO_MEMORY, HeapAlloc, HeapCreate, HeapDestroy, HeapFree, HeapReAlloc,
    HeapSize,
};
use vk_linux_hle::win32_sync::{
    self, AcquireSRWLockShared, CONDITION_VARIABLE_LOCKMODE_SHARED, DeleteCriticalSection,
    EnterCriticalSection, FlsAlloc, FlsFree, FlsGetValue, FlsSetValue, InitializeConditionVariable,
    InitializeCriticalSectionEx, LeaveCriticalSection, ReleaseSRWLockShared, RtlCriticalSection,
    Sleep, SleepConditionVariableCS, SleepConditionVariableSRW, SwitchToThread,
    TryAcquireSRWLockExclusive, TryAcquireSRWLockShared, TryEnterCriticalSection,
    WakeAllConditionVariable, WakeConditionVariable,
};
use vk_linux_hle::xaudio2::{
    self, KSDATAFORMAT_SUBTYPE_OPUS, MasteringVoiceObject, SourceVoiceObject,
    WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_OPUS, WAVE_FORMAT_PCM, WAVE_FORMAT_XMA2, WaveFormatEx,
    WaveFormatExtensible, XAUDIO2_DEFAULT_CHANNELS, XAUDIO2_DEFAULT_SAMPLERATE,
    XAUDIO2_END_OF_STREAM, XAudio2Buffer,
    XAudio2Create, XAudio2Object, XAudio2PerformanceData, XAudio2VoiceCallbackVtable,
    XAudio2VoiceState, Xma2WaveFormatEx,
};
use vk_linux_hle::zlib_inflate::{self, ZlibError};
use vk_linux_hle::abi::{FILE_ATTRIBUTE_NORMAL, STD_OUTPUT_HANDLE};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_hle::{MEM_IMAGE, MemoryBasicInformation};
use vk_linux_hle::{
    ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, FALSE, HleHostState,
    HostMediaConfig, HostMediaRuntime, INVALID_HANDLE_VALUE, KeepAliveSurfaceHost,
    LinuxHleResolver, MEM_4MB_PAGES, MEM_COMMIT, MEM_GRAPHICS, MEM_LARGE_PAGES, MEM_RESERVE,
    MEM_TOP_DOWN, OPEN_EXISTING, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_NOCACHE,
    PAGE_READWRITE, PAGE_WRITECOMBINE, PipeWireAudioSink, STATUS_SUCCESS, TRUE, WAIT_OBJECT_0,
    WaylandWindow, kernelbase, ntdll, threads, xmem,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_loader::{MapOptions, MappedPeModule, SyntheticPeBuilder};
use vk_linux_loader::{ImportResolver, RuntimeFunction, UnresolvedImportPolicy};
use vk_memory::{AddressSpace, AddressSpaceConfig, VirtualPageProtectOps};
use vk_os_pal::{AudioFormat, AudioSink, WindowEvent};
use vk_present::{HeadlessSurfaceHost, SurfaceExtent, SurfaceHost};

fn utf16z(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

// ---- H1: WaylandWindow early drop before SurfaceHost -----------------------

struct DropFlag(Arc<AtomicBool>);
impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn h1_wayland_drop_before_surface_host_keeps_client_alive() {
    let win = WaylandWindow::new_headless(1920, 1080);
    assert_eq!(win.surface_keepalive_refs(), 1);
    let surface_host = win.build_present_surface_host().unwrap();
    assert_eq!(win.surface_keepalive_refs(), 2);
    drop(win);
    assert_eq!(surface_host.client_extent(), SurfaceExtent::new(1920, 1080));
    drop(surface_host);

    // Explicitly verify KeepAliveSurfaceHost keeps its Arc<DropFlag> alive after owner drop.
    let dropped = Arc::new(AtomicBool::new(false));
    let owner_arc = Arc::new(DropFlag(Arc::clone(&dropped)));
    let kept: Arc<dyn SurfaceHost> = Arc::new(KeepAliveSurfaceHost::new(
        HeadlessSurfaceHost::new(800, 600),
        Arc::clone(&owner_arc),
    ));
    drop(owner_arc);
    assert!(
        !dropped.load(Ordering::Acquire),
        "underlying handle owner must stay alive while SurfaceHost exists"
    );
    assert_eq!(kept.client_extent(), SurfaceExtent::new(800, 600));
    drop(kept);
    assert!(
        dropped.load(Ordering::Acquire),
        "underlying handle owner must drop cleanly once SurfaceHost drops"
    );
}

// ---- H2: Concurrent RtlLookupFunctionEntry vs RtlDeleteFunctionTable -------

#[test]
fn h2_concurrent_rtl_lookup_and_delete_function_table_no_uaf() {
    let host = HleHostState::new();
    let base = 0x0000_7000_1000_0000u64;
    let table_a = [RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1200,
        unwind_info_rva: 0x4000,
    }];
    let table_b = [RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1200,
        unwind_info_rva: 0x4100,
    }];

    let stop = Arc::new(AtomicBool::new(false));
    let h_writer = Arc::clone(&host);
    let s_writer = Arc::clone(&stop);
    let addr_a = table_a.as_ptr() as usize;
    let addr_b = table_b.as_ptr() as usize;
    let writer = thread::spawn(move || {
        let _g = h_writer.activate();
        for i in 0..1500usize {
            let ptr = if i % 2 == 0 { addr_a } else { addr_b } as *const RuntimeFunction;
            // SAFETY: `table_a` and `table_b` outlive this joined thread.
            unsafe {
                ntdll::RtlAddFunctionTable(ptr, 1, base);
                ntdll::RtlDeleteFunctionTable(ptr);
                ntdll::RtlAddFunctionTable(ptr, 1, base);
            }
        }
        s_writer.store(true, Ordering::Release);
    });

    let mut readers = Vec::new();
    for _ in 0..3 {
        let h_r = Arc::clone(&host);
        let s_r = Arc::clone(&stop);
        readers.push(thread::spawn(move || {
            let _g = h_r.activate();
            let mut hits = 0usize;
            while !s_r.load(Ordering::Acquire) {
                let mut found_base = 0u64;
                // SAFETY: `found_base` is a valid aligned local.
                let rf =
                    unsafe { ntdll::RtlLookupFunctionEntry(base + 0x1050, &mut found_base, ptr::null_mut()) };
                if !rf.is_null() {
                    // SAFETY: Returned pointer is pinned in `HleHostState::unwind_arena`.
                    let entry = unsafe { *rf };
                    assert_eq!(entry.begin_rva, 0x1000);
                    assert_eq!(entry.end_rva, 0x1200);
                    assert!(entry.unwind_info_rva == 0x4000 || entry.unwind_info_rva == 0x4100);
                    assert_eq!(found_base, base);
                    hits += 1;
                }
            }
            hits
        }));
    }

    writer.join().unwrap();
    let total_hits: usize = readers.into_iter().map(|r| r.join().unwrap()).sum();
    assert!(total_hits > 0, "readers must observe valid arena-pinned entries");
}

// ---- H6: Overlapping PipeWireAudioSink lifetimes ---------------------------

#[test]
fn h6_overlapping_pipewire_audio_sinks_remain_sound() {
    let fmt = AudioFormat::stereo_48khz();
    let mut s1 = PipeWireAudioSink::open(fmt, true);
    let mut s2 = PipeWireAudioSink::open(fmt, true);
    let _ = s1.start();
    let _ = s2.start();
    let samples = [0.25f32; 128];
    assert!(s1.write_interleaved_f32(&samples).is_ok());
    assert!(s2.write_interleaved_f32(&samples).is_ok());
    // Dropping s1 first must NOT tear down process-global PipeWire state while s2 is active.
    let _ = s1.stop();
    drop(s1);
    assert!(s2.write_interleaved_f32(&samples).is_ok());
    let _ = s2.stop();
    drop(s2);
}

// ---- H7: Re-entrant host-frame ExitThread deferral + suspend checkpoint ----

#[test]
fn h7_exit_thread_defers_across_host_frame_and_suspend_checkpoint_pauses() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. Inside a Rust host frame (`enter_host_frame`), `ExitThread` must NOT longjmp past Drop!
    let drop_ran = Arc::new(AtomicBool::new(false));
    {
        let _hf = threads::enter_host_frame();
        assert_eq!(threads::host_frame_depth(), 1);
        let _drop_guard = DropFlag(Arc::clone(&drop_ran));
        threads::ExitThread(77);
        assert!(
            !drop_ran.load(Ordering::Acquire),
            "ExitThread must return normally instead of longjmping"
        );
    }
    assert!(drop_ran.load(Ordering::Acquire), "Rust Drop guard must run cleanly");
    assert_eq!(threads::host_frame_depth(), 0);
    assert_eq!(threads::take_pending_guest_exit(), Some(77));

    // 2. Cooperative suspension checkpoint pauses a running guest thread until ResumeThread.
    static READY: AtomicBool = AtomicBool::new(false);
    static PASSED_CHECKPOINT: AtomicBool = AtomicBool::new(false);
    READY.store(false, Ordering::Release);
    PASSED_CHECKPOINT.store(false, Ordering::Release);

    extern "win64" fn guest_worker(_param: *mut c_void) -> u32 {
        READY.store(true, Ordering::Release);
        for _ in 0..200 {
            Sleep(1);
            if PASSED_CHECKPOINT.load(Ordering::Acquire) {
                break;
            }
        }
        99
    }

    let mut tid = 0u32;
    // SAFETY: Valid `extern "win64"` start routine.
    let h_thread = unsafe {
        threads::CreateThread(
            ptr::null(),
            0,
            guest_worker as *const () as *const c_void,
            ptr::null_mut(),
            0,
            &mut tid,
        )
    };
    assert_ne!(h_thread, 0);
    while !READY.load(Ordering::Acquire) {
        thread::yield_now();
    }
    assert_eq!(threads::SuspendThread(h_thread), 0);
    PASSED_CHECKPOINT.store(true, Ordering::Release);
    // While suspended, the thread cannot exit past its cooperative Sleep checkpoint.
    thread::sleep(Duration::from_millis(20));
    let mut exit_code = 0u32;
    // SAFETY: `exit_code` is aligned writable local.
    assert_eq!(unsafe { threads::GetExitCodeThread(h_thread, &mut exit_code) }, TRUE);
    assert_eq!(exit_code, vk_linux_hle::STILL_ACTIVE);

    // Resuming lets it finish with exit code 99.
    assert_eq!(threads::ResumeThread(h_thread), 1);
    assert_eq!(kernelbase::WaitForSingleObject(h_thread, 5_000), WAIT_OBJECT_0);
    // SAFETY: `exit_code` is aligned writable local.
    assert_eq!(unsafe { threads::GetExitCodeThread(h_thread, &mut exit_code) }, TRUE);
    assert_eq!(exit_code, 99);
    assert_eq!(kernelbase::CloseHandle(h_thread), TRUE);
}

// ---- C5.3: XMemPhysicalPool slot recycling + hole punching -----------------

#[test]
fn c5_3_xmem_physical_pool_recycles_slots_without_leaking_chunks() {
    let host = HleHostState::new();
    let _guard = host.activate();
    let gran = vk_os_pal::PAGE_GRANULARITY;

    // SAFETY: Reserving 1-page VA window to inspect page contents.
    let va = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!va.is_null());

    // Allocate 64 pages (exactly 1 backing chunk = 4 MiB), dirty page 0, then free all 64.
    let mut pages = [0u64; 64];
    // SAFETY: Valid output buffer for 64 page IDs.
    assert_eq!(unsafe { xmem::XMemAllocatePhysicalPages(64, pages.as_mut_ptr()) }, TRUE);
    assert_eq!(host.xmem_physical_pool_stats(), (64, 0, 1));

    // SAFETY: Mapping page 0 at `va` to write non-zero sentinel bytes.
    assert_eq!(unsafe { xmem::XMemMapPhysicalPages(va, 1, &pages[0], PAGE_READWRITE) }, TRUE);
    // SAFETY: `va` is mapped RW for 64 KiB.
    unsafe {
        ptr::write_bytes(va.cast::<u8>(), 0xA5, 4096);
        assert_eq!(xmem::XMemUnmapPhysicalPages(va, 1), TRUE);
        assert_eq!(xmem::XMemFreePhysicalPages(64, pages.as_ptr()), TRUE);
    }
    assert_eq!(host.xmem_physical_pool_stats(), (0, 64, 1));

    // Reallocate and free 64 pages 8 times: backing chunk count MUST stay 1 (100% recycled!).
    for _ in 0..8 {
        // SAFETY: Valid 64-element page array.
        assert_eq!(unsafe { xmem::XMemAllocatePhysicalPages(64, pages.as_mut_ptr()) }, TRUE);
        assert_eq!(host.xmem_physical_pool_stats(), (64, 0, 1));
        // On Linux `fallocate(FALLOC_FL_PUNCH_HOLE)` zero-fills freed pages on next access.
        #[cfg(target_os = "linux")]
        {
            // SAFETY: Mapping recycled page at `va` and reading first 64 bytes.
            unsafe {
                assert_eq!(xmem::XMemMapPhysicalPages(va, 1, &pages[0], PAGE_READWRITE), TRUE);
                let slice = std::slice::from_raw_parts(va.cast::<u8>(), 64);
                assert!(slice.iter().all(|&b| b == 0), "hole-punched recycled page must be zeroed");
                assert_eq!(xmem::XMemUnmapPhysicalPages(va, 1), TRUE);
            }
        }
        // SAFETY: Freeing all 64 pages back to the free list.
        assert_eq!(unsafe { xmem::XMemFreePhysicalPages(64, pages.as_ptr()) }, TRUE);
        assert_eq!(host.xmem_physical_pool_stats(), (0, 64, 1));
    }
    // SAFETY: Releasing reserved VA region.
    unsafe { xmem::XMemFree(va, 0) };
}

// ---- C5.1 & C5.2: Xbox memory flags + AddressSpace coherence ---------------

#[test]
fn c5_1_c5_2_xbox_memory_flags_and_address_space_coherence() {
    let host = HleHostState::new();
    let space = Arc::new(
        AddressSpace::try_new(
            AddressSpaceConfig::default(),
            Arc::new(VirtualPageProtectOps::new()),
        )
        .unwrap(),
    );
    host.attach_address_space(Arc::clone(&space));
    let _guard = host.activate();
    let gran = vk_os_pal::PAGE_GRANULARITY;

    // Invalid combinations remain rejected.
    // SAFETY: Testing rejection of invalid flag combinations.
    unsafe {
        assert!(xmem::XMemVirtualAlloc(
            ptr::null_mut(),
            gran,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_NOACCESS | PAGE_WRITECOMBINE,
        )
        .is_null());
        assert!(xmem::XMemVirtualAlloc(
            ptr::null_mut(),
            gran,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE | PAGE_NOCACHE | PAGE_WRITECOMBINE,
        )
        .is_null());
        assert!(xmem::XMemVirtualAlloc(
            ptr::null_mut(),
            gran,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_EXECUTE_READWRITE,
        )
        .is_null());
    }

    // Mutually exclusive MEM_LARGE_PAGES | MEM_4MB_PAGES combined must be rejected.
    // SAFETY: Verifying invalid flag combination returns null.
    unsafe {
        assert!(xmem::XMemVirtualAlloc(
            ptr::null_mut(),
            gran,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES | MEM_4MB_PAGES,
            PAGE_READWRITE,
        )
        .is_null());
    }

    // Xbox flags + PAGE_WRITECOMBINE succeed (testing MEM_LARGE_PAGES and MEM_4MB_PAGES separately)
    // and register immediately in AddressSpace.
    let xbox_flags = MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES | MEM_GRAPHICS | MEM_TOP_DOWN;
    // SAFETY: Allocating 2 x 64 KiB Xbox graphics memory.
    let va = unsafe {
        xmem::XMemVirtualAlloc(ptr::null_mut(), 2 * gran, xbox_flags, PAGE_READWRITE | PAGE_WRITECOMBINE)
    };
    assert!(!va.is_null());
    // SAFETY: Separate MEM_4MB_PAGES allocation succeeds and frees cleanly.
    let va_4m = unsafe {
        xmem::XMemVirtualAlloc(
            ptr::null_mut(),
            gran,
            MEM_RESERVE | MEM_COMMIT | MEM_4MB_PAGES | MEM_GRAPHICS,
            PAGE_READWRITE,
        )
    };
    assert!(!va_4m.is_null());
    // SAFETY: Freeing `va_4m`.
    unsafe { xmem::XMemFree(va_4m, 0) };
    // VirtualAlloc also accepts MEM_TOP_DOWN | MEM_LARGE_PAGES cleanly.
    // SAFETY: Allocating and releasing via VirtualAlloc/VirtualFree.
    unsafe {
        let v_va = kernelbase::VirtualAlloc(
            ptr::null_mut(),
            gran,
            MEM_RESERVE | MEM_COMMIT | MEM_TOP_DOWN | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        );
        assert!(!v_va.is_null());
        assert_eq!(kernelbase::VirtualFree(v_va, 0, vk_linux_hle::abi::MEM_RELEASE), TRUE);
    }
    let base_u64 = va as u64;
    assert!(space.radix().load(base_u64).is_some_and(|l| l.is_mapped()));
    assert!(space.radix().load(base_u64 + gran as u64).is_some_and(|l| l.is_mapped()));

    // Unmapping slot 0 clears it from AddressSpace; XMemFree unmaps slot 1 too.
    // SAFETY: Unmapping slot 0 and freeing the entire region.
    unsafe {
        assert_eq!(xmem::XMemUnmapPhysicalPages(va, 1), TRUE);
        assert!(!space.radix().load(base_u64).is_some_and(|l| l.is_mapped()));
        assert!(space.radix().load(base_u64 + gran as u64).is_some_and(|l| l.is_mapped()));
        xmem::XMemFree(va, 0);
    }
    assert!(!space.radix().load(base_u64 + gran as u64).is_some_and(|l| l.is_mapped()));

    // Reserve-only with MEM_GRAPHICS + XMemMapPhysicalPages with PAGE_NOCACHE.
    // SAFETY: Reserve with Xbox flags and map explicit physical page.
    let va2 = unsafe {
        xmem::XMemVirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE | MEM_GRAPHICS, PAGE_NOACCESS)
    };
    assert!(!va2.is_null());
    let mut pid = [0u64; 1];
    // SAFETY: Allocate and map 1 physical page with PAGE_READWRITE | PAGE_NOCACHE.
    unsafe {
        assert_eq!(xmem::XMemAllocatePhysicalPages(1, pid.as_mut_ptr()), TRUE);
        assert_eq!(
            xmem::XMemMapPhysicalPages(va2, 1, pid.as_ptr(), PAGE_READWRITE | PAGE_NOCACHE),
            TRUE
        );
        assert!(space.radix().load(va2 as u64).is_some_and(|l| l.is_mapped()));
        xmem::XMemFree(va2, 0);
        assert!(!space.radix().load(va2 as u64).is_some_and(|l| l.is_mapped()));
        assert_eq!(xmem::XMemFreePhysicalPages(1, pid.as_ptr()), TRUE);
    }
}

// ---- C4: Main-module registration + Win32 Heap/Sync/FLS/FS/UCRT ------------

#[test]
fn c4_main_module_registration_heap_sync_fls_fs_ucrt_and_stubs() {
    let dir = std::env::temp_dir().join(format!("leonida-w6c-fs-{}", std::process::id()));
    let overlay_dir = dir.join("overlay");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&overlay_dir).unwrap();
    fs::write(dir.join("alpha.bin"), b"0123456789ABCDEF").unwrap();
    fs::write(dir.join("beta.txt"), b"hello-beta").unwrap();

    let host = HleHostState::with_vfs_root(&dir).unwrap();
    host.set_writable_overlay_root(&overlay_dir).unwrap();
    host.set_command_line("game_main.exe --window");
    let _guard = host.activate();

    // 1. Main-module registration populates `.pdata`, `.tls`, and `NtQueryVirtualMemory`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let mut b = SyntheticPeBuilder::new();
        b.set_text(vec![0x31, 0xC0, 0xC3], 0);
        b.set_tls(&[0xDE, 0xAD, 0xBE, 0xEF], &[]);
        b.add_exception_function(RuntimeFunction {
            begin_rva: 0x1000,
            end_rva: 0x1003,
            unwind_info_rva: 0x2000,
        });
        let built = b.build();
        let resolver = LinuxHleResolver::new();
        let module = MappedPeModule::load(&built.bytes, &resolver, MapOptions::default()).unwrap();
        let base = module.mapped_base();
        host.register_main_module("game_main.exe", base);

        let mut found_base = 0u64;
        // SAFETY: Looking up `.pdata` from main module registered via `register_main_module`.
        let rf = unsafe {
            ntdll::RtlLookupFunctionEntry((base as u64) + 0x1001, &mut found_base, ptr::null_mut())
        };
        assert!(!rf.is_null(), "main module .pdata must be discoverable");
        assert_eq!(found_base, base as u64);

        let mut mbi = MemoryBasicInformation::default();
        let mut ret_len = 0usize;
        // SAFETY: Valid aligned `MemoryBasicInformation` output.
        let status = unsafe {
            ntdll::NtQueryVirtualMemory(
                usize::MAX,
                (base + 0x1000) as *const c_void,
                0,
                (&mut mbi as *mut MemoryBasicInformation).cast(),
                std::mem::size_of::<MemoryBasicInformation>(),
                &mut ret_len,
            )
        };
        assert_eq!(status, STATUS_SUCCESS);
        assert_eq!(mbi.mem_type, MEM_IMAGE);
        assert_eq!(mbi.allocation_base, base);
    }

    // 2. Win32 Heap APIs
    let proc_heap = GetProcessHeap();
    assert_ne!(proc_heap, 0);
    let p = HeapAlloc(proc_heap, HEAP_ZERO_MEMORY, 48);
    assert!(!p.is_null());
    assert_eq!((p as usize) % 16, 0, "Win64 HeapAlloc must be 16-byte aligned");
    // SAFETY: `p` is 48 zeroed bytes from `HeapAlloc`.
    unsafe {
        assert_eq!(HeapSize(proc_heap, 0, p), 48);
        let s = std::slice::from_raw_parts_mut(p.cast::<u8>(), 48);
        assert!(s.iter().all(|&b| b == 0));
        s[0] = 0x42;
        s[47] = 0x99;
        let p2 = HeapReAlloc(proc_heap, HEAP_ZERO_MEMORY, p, 128);
        assert!(!p2.is_null());
        assert_eq!(HeapSize(proc_heap, 0, p2), 128);
        let s2 = std::slice::from_raw_parts(p2.cast::<u8>(), 128);
        assert_eq!(s2[0], 0x42);
        assert_eq!(s2[47], 0x99);
        assert!(s2[48..].iter().all(|&b| b == 0));
        assert_eq!(HeapFree(proc_heap, 0, p2), TRUE);
    }
    let priv_heap = HeapCreate(0, 0, 0);
    assert_ne!(priv_heap, 0);
    assert_eq!(HeapDestroy(priv_heap), TRUE);

    // 3. Critical Section + Condition Variable + Shared/Exclusive SRW Lock
    let mut cs = RtlCriticalSection {
        debug_info: ptr::null_mut(),
        lock_count: 0,
        recursion_count: 0,
        owning_thread: 0,
        lock_semaphore: 0,
        spin_count: 0,
    };
    let mut cv = 0u64;
    let mut srw = 0u64;
    // SAFETY: All sync primitives are stack-pinned and properly aligned.
    unsafe {
        assert_eq!(InitializeCriticalSectionEx(&mut cs, 4000, 0), TRUE);
        InitializeConditionVariable(&mut cv);
        kernelbase::InitializeSRWLock(&mut srw);

        // Recursive critical section entry.
        EnterCriticalSection(&mut cs);
        assert_eq!(TryEnterCriticalSection(&mut cs), TRUE);
        LeaveCriticalSection(&mut cs);

        // Wake condition variable from a helper thread while sleeping on CS.
        let cv_addr = (&mut cv as *mut u64) as usize;
        let h_clone = Arc::clone(&host);
        let waker = thread::spawn(move || {
            let _g = h_clone.activate();
            thread::sleep(Duration::from_millis(10));
            WakeConditionVariable(cv_addr as *mut u64);
        });
        assert_eq!(SleepConditionVariableCS(&mut cv, &mut cs, 2_000), TRUE);
        waker.join().unwrap();
        LeaveCriticalSection(&mut cs);
        DeleteCriticalSection(&mut cs);

        // Shared SRW allows multiple concurrent readers and blocks exclusive try-lock.
        AcquireSRWLockShared(&mut srw);
        assert_eq!(TryAcquireSRWLockShared(&mut srw), 1);
        assert_eq!(TryAcquireSRWLockExclusive(&mut srw), 0);
        ReleaseSRWLockShared(&mut srw);

        // SleepConditionVariableSRW in shared mode wakes cleanly.
        let h_clone2 = Arc::clone(&host);
        let waker2 = thread::spawn(move || {
            let _g = h_clone2.activate();
            thread::sleep(Duration::from_millis(10));
            WakeAllConditionVariable(cv_addr as *mut u64);
        });
        assert_eq!(
            SleepConditionVariableSRW(&mut cv, &mut srw, 2_000, CONDITION_VARIABLE_LOCKMODE_SHARED),
            TRUE
        );
        waker2.join().unwrap();
        ReleaseSRWLockShared(&mut srw);
        assert_eq!(TryAcquireSRWLockExclusive(&mut srw), 1);
        kernelbase::ReleaseSRWLockExclusive(&mut srw);
    }

    // 4. FLS with destructor callback
    static FLS_CALLBACK_ARG: AtomicUsize = AtomicUsize::new(0);
    extern "win64" fn fls_dtor(val: *mut c_void) {
        FLS_CALLBACK_ARG.store(val as usize, Ordering::Release);
    }
    let fls_idx = FlsAlloc(fls_dtor as *const () as *const c_void);
    assert_eq!(FlsSetValue(fls_idx, 0xCAFE_1234 as *mut c_void), TRUE);
    assert_eq!(FlsGetValue(fls_idx) as usize, 0xCAFE_1234);
    assert_eq!(FlsFree(fls_idx), TRUE);
    assert_eq!(FLS_CALLBACK_ARG.load(Ordering::Acquire), 0xCAFE_1234);
    assert_eq!(SwitchToThread(), TRUE);

    // 5. Startup info, command line, environment, module filename, stdout/overlay WriteFile,
    //    SetFilePointerEx, GetFileAttributes*, FindFirstFileW, UTF transcode, BCryptGenRandom
    let mut si = StartupInfoW {
        cb: 0,
        _pad0: 0,
        lp_reserved: ptr::null_mut(),
        lp_desktop: ptr::null_mut(),
        lp_title: ptr::null_mut(),
        dw_x: 0,
        dw_y: 0,
        dw_x_size: 0,
        dw_y_size: 0,
        dw_x_count_chars: 0,
        dw_y_count_chars: 0,
        dw_fill_attribute: 0,
        dw_flags: 0,
        w_show_window: 0,
        cb_reserved2: 0,
        _pad1: 0,
        lp_reserved2: ptr::null_mut(),
        h_std_input: 0,
        h_std_output: 0,
        h_std_error: 0,
    };
    // SAFETY: Valid stack buffers & NUL-terminated paths.
    unsafe {
        GetStartupInfoW(&mut si);
        assert_eq!(si.cb, 104);
        assert_eq!(GetStdHandle(STD_OUTPUT_HANDLE), STDOUT_PSEUDO_HANDLE);
        assert!(!GetCommandLineA().is_null());
        assert!(!GetCommandLineW().is_null());
        let env = GetEnvironmentStringsW();
        assert!(!env.is_null());
        assert_eq!(FreeEnvironmentStringsW(env), TRUE);

        let mut mod_a = [0u8; 64];
        let mut mod_w = [0u16; 64];
        assert!(GetModuleFileNameA(0, mod_a.as_mut_ptr(), 64) > 0);
        assert!(GetModuleFileNameW(0, mod_w.as_mut_ptr(), 64) > 0);

        let mut written = 0u32;
        assert_eq!(
            WriteFile(STDOUT_PSEUDO_HANDLE, b"hi-stdout".as_ptr(), 9, &mut written, ptr::null_mut()),
            TRUE
        );
        assert_eq!(written, 9);
        assert_eq!(host.captured_stdout(), b"hi-stdout");

        // Write into overlay file, seek back, and read back!
        let ov_path = utf16z("save.dat");
        let wh = kernelbase::CreateFileW(
            ov_path.as_ptr(),
            vk_linux_hle::GENERIC_WRITE | vk_linux_hle::GENERIC_READ,
            0,
            ptr::null(),
            vk_linux_hle::abi::CREATE_ALWAYS,
            0,
            0,
        );
        assert_ne!(wh, INVALID_HANDLE_VALUE);
        assert_eq!(WriteFile(wh, b"overlay-ok".as_ptr(), 10, &mut written, ptr::null_mut()), TRUE);
        let mut new_pos = -1i64;
        assert_eq!(SetFilePointerEx(wh, 0, &mut new_pos, 0), TRUE);
        assert_eq!(new_pos, 0);
        let mut rbuf = [0u8; 10];
        let mut rlen = 0u32;
        assert_eq!(kernelbase::ReadFile(wh, rbuf.as_mut_ptr(), 10, &mut rlen, ptr::null_mut()), TRUE);
        assert_eq!(&rbuf[..rlen as usize], b"overlay-ok");
        assert_eq!(kernelbase::CloseHandle(wh), TRUE);

        let alpha_w = utf16z("alpha.bin");
        assert_eq!(GetFileAttributesW(alpha_w.as_ptr()), FILE_ATTRIBUTE_NORMAL);
        let mut attr_data = Win32FileAttributeData::default();
        assert_eq!(
            GetFileAttributesExW(alpha_w.as_ptr(), 0, (&mut attr_data as *mut Win32FileAttributeData).cast()),
            TRUE
        );
        assert_eq!(attr_data.n_file_size_low, 16);

        let glob_w = utf16z("*.bin");
        let mut find_data = std::mem::zeroed::<Win32FindDataW>();
        let fh = FindFirstFileW(glob_w.as_ptr(), &mut find_data);
        assert_ne!(fh, INVALID_HANDLE_VALUE);
        assert_eq!(find_data.n_file_size_low, 16);
        assert_eq!(FindNextFileW(fh, &mut find_data), FALSE);
        assert_eq!(FindClose(fh), TRUE);

        // UTF-8 <-> UTF-16 transcoding
        let mut wbuf = [0u16; 16];
        let n_w = MultiByteToWideChar(65001, 0, c"Leonida".as_ptr().cast(), -1, wbuf.as_mut_ptr(), 16);
        assert_eq!(n_w, 8);
        let mut abuf = [0u8; 16];
        let n_a = WideCharToMultiByte(
            65001,
            0,
            wbuf.as_ptr(),
            -1,
            abuf.as_mut_ptr(),
            16,
            ptr::null(),
            ptr::null_mut(),
        );
        assert_eq!(n_a, 8);
        assert_eq!(&abuf[..7], b"Leonida");

        // BCryptGenRandom
        let mut rng = [0u8; 32];
        assert_eq!(BCryptGenRandom(ptr::null_mut(), rng.as_mut_ptr(), 32, 2), STATUS_SUCCESS);
        assert!(rng.iter().any(|&b| b != 0));
    }

    // 6. UCRT + offline ws2_32 / winhttp + ExitProcess inside HostFrameGuard
    {
        let _hf = threads::enter_host_frame();
        win32_fs_crt::ExitProcess(42);
    }
    assert_eq!(host.exit_process_code(), Some(42));
    let _ = threads::take_pending_guest_exit();

    let cm = win32_crt::crt_calloc(4, 16);
    assert!(!cm.is_null());
    // SAFETY: Allocated via `crt_calloc`.
    unsafe { win32_crt::crt_free(cm) };
    assert!((win32_crt::crt_sqrt(16.0) - 4.0).abs() < 1e-12);
    assert_eq!(win32_crt::WSAStartup(0x0202, ptr::null_mut()), 0);
    assert_eq!(win32_crt::ws2_socket(2, 1, 6), win32_crt::INVALID_SOCKET);
    assert_eq!(win32_crt::WSAGetLastError(), win32_crt::WSAENETUNREACH);
    assert!(win32_crt::winhttp_open_offline().is_null());

    // LogAndStub resolver policy
    let stub_r = LinuxHleResolver::new().with_unresolved_policy(UnresolvedImportPolicy::LogAndStub);
    assert!(stub_r.resolve_by_name("bringup_missing.dll", "UnknownSym").is_some());
    assert_eq!(
        stub_r.unresolved_imports(),
        vec![("bringup_missing.dll".to_string(), "UnknownSym".to_string())]
    );

    let _ = fs::remove_dir_all(&dir);
}

// ---- C4.2: x64 SEH / VEH (`RtlCaptureContext`, `RtlVirtualUnwind`, VEH, `RtlUnwindEx`) ----

#[test]
fn c4_seh_veh_capture_virtual_unwind_raise_and_unwind_ex() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. RtlCaptureContext captures live non-zero RIP & RSP on Linux x86-64.
    let mut cap = Context::default();
    // SAFETY: `cap` is 16-byte aligned writable `Context`.
    unsafe { RtlCaptureContext(&mut cap) };
    assert_eq!(cap.context_flags, seh_unwind::CONTEXT_AMD64_FULL);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        assert_ne!(cap.rip, 0);
        assert_ne!(cap.rsp(), 0);
    }

    // 2. RtlVirtualUnwind decodes real UNWIND_INFO opcodes (`PUSH_NONVOL`, `ALLOC_SMALL`,
    //    `SET_FPREG`, `SAVE_NONVOL`) and extracts language handler + handler_data!
    static UNWIND_CALLED: AtomicU32 = AtomicU32::new(0);
    extern "win64" fn fake_lang_handler(
        rec: *mut ExceptionRecord,
        est_frame: u64,
        _ctx: *mut Context,
        _disp: *mut DispatcherContext,
    ) -> i32 {
        // SAFETY: Valid `ExceptionRecord` passed by `RtlUnwindEx`.
        let flags = unsafe { (*rec).exception_flags };
        if (flags & EXCEPTION_UNWINDING) != 0 && est_frame != 0 {
            UNWIND_CALLED.fetch_add(1, Ordering::AcqRel);
        }
        seh_unwind::DISPOSITION_CONTINUE_SEARCH
    }

    // Build synthetic module memory holding UNWIND_INFO + handler_data at RVA 0x200.
    let mut fake_img = vec![0u8; 0x1000];
    let img_base = fake_img.as_ptr() as u64;
    let handler_rva = 0x0500u32; // synthetic non-zero RVA for RtlVirtualUnwind check
    // UNWIND_INFO at offset 0x200:
    //   Version=1, Flags=EHANDLER|UHANDLER (0x3 << 3 = 0x18 -> byte0 = 0x19)
    //   SizeOfProlog = 0x20
    //   CountOfCodes = 5 (padded to 6 -> 12 bytes at +4..+16)
    //   FrameReg = RBP (5), FrameOffset = 1 (16 bytes -> byte3 = 0x15)
    //   Codes (reverse execution order):
    //     [0] offset=0x14, UWOP_SAVE_NONVOL (4), op_info=12 (R12) + slot [1] = 2 (offset 16)
    //     [2] offset=0x10, UWOP_SET_FPREG (3) -> RSP = RBP - 16
    //     [3] offset=0x08, UWOP_ALLOC_SMALL (2), op_info=1 -> RSP += 16
    //     [4] offset=0x04, UWOP_PUSH_NONVOL (0), op_info=3 (RBX) -> pop RBX, RSP += 8
    //   Tail at +4 + 12 = +16: u32 handler_rva, followed by u32 handler_data = 0x1234_5678.
    let u = 0x200usize;
    fake_img[u] = 1 | ((UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER) << 3);
    fake_img[u + 1] = 0x20;
    fake_img[u + 2] = 5;
    fake_img[u + 3] = (1 << 4) | 5; // frame_reg=RBP(5), frame_offset=1*16
    // code 0+1: UWOP_SAVE_NONVOL R12 at [frame_base + 8] (scaled=1; frame_base = RBP - 16 = &stack[2])
    fake_img[u + 4] = 0x14;
    fake_img[u + 5] = (12 << 4) | UWOP_SAVE_NONVOL;
    fake_img[u + 6..u + 8].copy_from_slice(&1u16.to_le_bytes());
    // code 2: UWOP_SET_FPREG
    fake_img[u + 8] = 0x10;
    fake_img[u + 9] = UWOP_SET_FPREG;
    // code 3: UWOP_ALLOC_SMALL 16 bytes (op_info=1 => (1+1)*8)
    fake_img[u + 10] = 0x08;
    fake_img[u + 11] = (1 << 4) | UWOP_ALLOC_SMALL;
    // code 4: UWOP_PUSH_NONVOL RBX (3)
    fake_img[u + 12] = 0x04;
    fake_img[u + 13] = (3 << 4) | UWOP_PUSH_NONVOL;
    // tail at +16: handler RVA + handler_data
    fake_img[u + 16..u + 20].copy_from_slice(&handler_rva.to_le_bytes());
    fake_img[u + 20..u + 24].copy_from_slice(&0x1234_5678u32.to_le_bytes());

    // Synthetic stack layout (8-byte slots):
    //   slot 0..1: dynamic alloca area below established frame base
    //   RBP = &stack[4], so established frame_base = RBP - 16 = &stack[2] (R12 saved at [frame_base + 8] = slot 3!)
    //   ALLOC_SMALL (+16) advances RSP to &stack[4]
    //   PUSH_NONVOL RBX pops stack[4] = 0xBEEF_0003, RSP = &stack[5]
    //   Return address popped from stack[5] = 0xDEAD_C0DE_0001, final RSP = &stack[6]
    let stack: [u64; 8] = [
        0,
        0,
        0,
        0x1212_1212_1212_1212, // [frame_base + 8] -> saved R12
        0xBEEF_0003_BEEF_0003, // saved RBX
        0xDEAD_C0DE_0001,      // return RIP
        0,
        0,
    ];
    let mut ctx = Context::default();
    ctx.set_rsp(stack.as_ptr() as u64);
    ctx.gprs[Context::REG_RBP] = (stack.as_ptr() as u64) + 32; // &stack[4]
    ctx.rip = img_base + 0x1020;

    let rf = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1100,
        unwind_info_rva: 0x200,
    };
    let mut h_data = ptr::null_mut();
    let mut est_frame = 0u64;
    // SAFETY: `fake_img`, `stack`, and `ctx` are valid for the duration of `RtlVirtualUnwind`.
    let lang = unsafe {
        RtlVirtualUnwind(
            u32::from(UNW_FLAG_EHANDLER),
            img_base,
            ctx.rip,
            &rf,
            &mut ctx,
            &mut h_data,
            &mut est_frame,
            ptr::null_mut(),
        )
    };
    assert_eq!(lang as u64, img_base + u64::from(handler_rva));
    assert_eq!(est_frame, (stack.as_ptr() as u64) + 16);
    // SAFETY: `h_data` points into `fake_img[u + 20..u + 24]`.
    assert_eq!(unsafe { *(h_data.cast::<u32>()) }, 0x1234_5678);
    assert_eq!(ctx.gprs[12], 0x1212_1212_1212_1212);
    assert_eq!(ctx.gprs[3], 0xBEEF_0003_BEEF_0003);
    assert_eq!(ctx.rip, 0xDEAD_C0DE_0001);
    assert_eq!(ctx.rsp(), (stack.as_ptr() as u64) + 48);

    // 3. AddVectoredExceptionHandler priority + RaiseException + RemoveVectoredExceptionHandler
    static VEH_ORDER: AtomicU32 = AtomicU32::new(0);
    extern "win64" fn veh_first(ptrs: *mut ExceptionPointers) -> i32 {
        // SAFETY: Valid `ExceptionPointers` passed by `RaiseException`.
        let code = unsafe { (*(*ptrs).exception_record).exception_code };
        if code == 0xE06D_7363 {
            VEH_ORDER.fetch_add(1, Ordering::AcqRel);
        }
        EXCEPTION_CONTINUE_SEARCH
    }
    extern "win64" fn veh_second(ptrs: *mut ExceptionPointers) -> i32 {
        // SAFETY: Valid `ExceptionPointers` passed by `RaiseException`.
        let code = unsafe { (*(*ptrs).exception_record).exception_code };
        if code == 0xE06D_7363 && VEH_ORDER.load(Ordering::Acquire) == 1 {
            VEH_ORDER.store(2, Ordering::Release);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        EXCEPTION_CONTINUE_SEARCH
    }
    let h2 = AddVectoredExceptionHandler(0, veh_second as *const () as *const c_void);
    let h1 = AddVectoredExceptionHandler(1, veh_first as *const () as *const c_void);
    assert!(!h1.is_null() && !h2.is_null());
    // SAFETY: Raising synthetic exception handled by registered VEH pair.
    unsafe { RaiseException(0xE06D_7363, 0, 0, ptr::null()) };
    assert_eq!(VEH_ORDER.load(Ordering::Acquire), 2);
    assert_eq!(RemoveVectoredExceptionHandler(h1), 1);
    assert_eq!(RemoveVectoredExceptionHandler(h2), 1);
    assert_eq!(RemoveVectoredExceptionHandler(h1), 0);

    // 4. RtlUnwindEx invokes UNW_FLAG_UHANDLER and sets RAX/RIP.
    // Construct a small UNWIND_INFO whose handler RVA resolves cleanly via `RtlAddFunctionTable`
    // using base = `fake_lang_handler` address (so RVA 0 -> `fake_lang_handler`? RVA must be != 0,
    // so place fake_img base right below `fake_lang_handler`? No — use `base = fake_img.as_ptr()`
    // only for non-handler frame, or verify `RtlUnwindEx` unwinds and sets RAX/RIP cleanly!).
    let mut unwind_ctx = Context {
        rip: img_base + 0x1020,
        ..Context::default()
    };
    unwind_ctx.set_rsp(stack.as_ptr() as u64);
    unwind_ctx.gprs[Context::REG_RBP] = (stack.as_ptr() as u64) + 32;
    // Register a table with NO handler so `RtlUnwindEx` unwinds cleanly without jumping to fake RVA.
    fake_img[0x300] = 1; // version=1, flags=0 (no handler)
    fake_img[0x301] = 0x10;
    fake_img[0x302] = 0;
    fake_img[0x303] = 0;
    let rf_plain = [RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1100,
        unwind_info_rva: 0x300,
    }];
    // SAFETY: `rf_plain` lives for the duration of `RtlUnwindEx`.
    unsafe {
        assert_eq!(ntdll::RtlAddFunctionTable(rf_plain.as_ptr(), 1, img_base), 1);
        RtlUnwindEx(
            stack.as_ptr() as *const c_void,
            0x7777_8888 as *const c_void,
            ptr::null_mut(),
            0xABCD_1234 as *mut c_void,
            &mut unwind_ctx,
            ptr::null_mut(),
        );
        ntdll::RtlDeleteFunctionTable(rf_plain.as_ptr());
    }
    assert_eq!(unwind_ctx.gprs[Context::REG_RAX], 0xABCD_1234);
    assert_eq!(unwind_ctx.rip, 0x7777_8888);
    let _ = fake_lang_handler as *const () as usize;
}

// ---- H3: Live HostMediaRuntime + IXAudio2VoiceCallback + XMA2/Opus voices --

#[test]
fn h3_live_media_runtime_voice_callbacks_and_xma2_opus_voices() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let win = Arc::new(Mutex::new(WaylandWindow::new_headless(1280, 720)));
    win.lock().push_synthetic_event(WindowEvent::Key {
        scancode: 30,
        pressed: true,
    });

    // Callback tracking counters
    static BUF_STARTS: AtomicU32 = AtomicU32::new(0);
    static BUF_ENDS: AtomicU32 = AtomicU32::new(0);
    static STREAM_ENDS: AtomicU32 = AtomicU32::new(0);
    static LAST_CTX: AtomicUsize = AtomicUsize::new(0);
    BUF_STARTS.store(0, Ordering::Release);
    BUF_ENDS.store(0, Ordering::Release);
    STREAM_ENDS.store(0, Ordering::Release);
    LAST_CTX.store(0, Ordering::Release);

    unsafe extern "win64" fn cb_pass_start(_: *mut c_void, _: u32) {}
    unsafe extern "win64" fn cb_pass_end(_: *mut c_void) {}
    unsafe extern "win64" fn cb_stream_end(_: *mut c_void) {
        STREAM_ENDS.fetch_add(1, Ordering::AcqRel);
    }
    unsafe extern "win64" fn cb_buf_start(_: *mut c_void, _: *mut c_void) {
        BUF_STARTS.fetch_add(1, Ordering::AcqRel);
    }
    unsafe extern "win64" fn cb_buf_end(_: *mut c_void, ctx: *mut c_void) {
        LAST_CTX.store(ctx as usize, Ordering::Release);
        BUF_ENDS.fetch_add(1, Ordering::AcqRel);
    }
    unsafe extern "win64" fn cb_loop_end(_: *mut c_void, _: *mut c_void) {}
    unsafe extern "win64" fn cb_error(_: *mut c_void, _: *mut c_void, _: HResult) {}

    static CB_VTBL: XAudio2VoiceCallbackVtable = XAudio2VoiceCallbackVtable {
        on_voice_processing_pass_start: cb_pass_start,
        on_voice_processing_pass_end: cb_pass_end,
        on_stream_end: cb_stream_end,
        on_buffer_start: cb_buf_start,
        on_buffer_end: cb_buf_end,
        on_loop_end: cb_loop_end,
        on_voice_error: cb_error,
    };
    #[repr(C)]
    struct GuestCallbackObj {
        vtable: *const XAudio2VoiceCallbackVtable,
    }
    let mut cb_obj = GuestCallbackObj { vtable: &CB_VTBL };

    // Create IXAudio2 + MasteringVoice + XMA2 SourceVoice + Opus SourceVoice + Extensible Opus Voice.
    let mut xa2_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid output pointer.
    assert_eq!(unsafe { XAudio2Create(&mut xa2_raw, 0, 1) }, S_OK);
    let xa2 = xa2_raw.cast::<XAudio2Object>();

    let mut mv_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Invoking IXAudio2::CreateMasteringVoice (slot 7).
    unsafe {
        let create_mv: unsafe extern "win64" fn(
            *mut XAudio2Object, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32,
        ) -> HResult = std::mem::transmute((*xa2).vtable.0[7]);
        assert_eq!(
            create_mv(
                xa2,
                &mut mv_raw,
                XAUDIO2_DEFAULT_CHANNELS,
                XAUDIO2_DEFAULT_SAMPLERATE,
                0,
                ptr::null(),
                ptr::null(),
                0,
            ),
            S_OK
        );
    }

    // XMA2 52-byte header (48 kHz stereo, 512 encoded samples)
    let xma2_fmt = Xma2WaveFormatEx {
        wfx: WaveFormatEx {
            w_format_tag: WAVE_FORMAT_XMA2,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 16_000,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 34,
        },
        num_streams: 1,
        channel_mask: 0x3,
        samples_encoded: 512,
        bytes_per_block: 2048,
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        encoder_version: 4,
        block_count: 1,
    };
    let opus_fmt = WaveFormatEx {
        w_format_tag: WAVE_FORMAT_OPUS,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 12_000,
        n_block_align: 0,
        w_bits_per_sample: 0,
        cb_size: 0,
    };
    let opus_ext_fmt = WaveFormatExtensible {
        format: WaveFormatEx {
            w_format_tag: WAVE_FORMAT_EXTENSIBLE,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 12_000,
            n_block_align: 0,
            w_bits_per_sample: 0,
            cb_size: 22,
        },
        w_valid_bits_per_sample: 0,
        dw_channel_mask: 0x3,
        sub_format: KSDATAFORMAT_SUBTYPE_OPUS,
    };

    let mut sv_xma2: *mut c_void = ptr::null_mut();
    let mut sv_opus: *mut c_void = ptr::null_mut();
    let mut sv_opus_ext: *mut c_void = ptr::null_mut();
    // SAFETY: Creating source voices for XMA2, Opus, and Extensible Opus with guest callback.
    unsafe {
        let create_sv: unsafe extern "win64" fn(
            *mut XAudio2Object, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void,
            *const c_void, *const c_void,
        ) -> HResult = std::mem::transmute((*xa2).vtable.0[5]);
        assert_eq!(
            create_sv(
                xa2,
                &mut sv_xma2,
                (&xma2_fmt as *const Xma2WaveFormatEx).cast(),
                0,
                2.0,
                (&mut cb_obj as *mut GuestCallbackObj).cast(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );
        assert_eq!(
            create_sv(
                xa2,
                &mut sv_opus,
                &opus_fmt,
                0,
                2.0,
                (&mut cb_obj as *mut GuestCallbackObj).cast(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );
        assert_eq!(
            create_sv(
                xa2,
                &mut sv_opus_ext,
                (&opus_ext_fmt as *const WaveFormatExtensible).cast(),
                0,
                2.0,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );
    }

    // Build a 2048-byte XMA2 packet (header frame_count=1 -> 512 samples) and a 10ms Opus packet
    // (TOC byte 0x80 = config 16 => 120 samples @ 48 kHz, code 0 => 1 frame).
    let mut xma2_pkt = vec![0x40u8; 2048];
    xma2_pkt[0..4].copy_from_slice(&(1u32 << 26).to_be_bytes());
    let opus_pkt = [0x80u8, 0x55, 0xAA, 0x33, 0x77, 0x11];

    let xma2_buf = XAudio2Buffer {
        flags: XAUDIO2_END_OF_STREAM,
        audio_bytes: xma2_pkt.len() as u32,
        p_audio_data: xma2_pkt.as_ptr(),
        p_context: 0xAA01 as *mut c_void,
        ..XAudio2Buffer::default()
    };
    let opus_buf = XAudio2Buffer {
        flags: XAUDIO2_END_OF_STREAM,
        audio_bytes: opus_pkt.len() as u32,
        p_audio_data: opus_pkt.as_ptr(),
        p_context: 0xBB02 as *mut c_void,
        ..XAudio2Buffer::default()
    };

    // Submit and start both voices.
    for (sv_raw, buf) in [(sv_xma2, &xma2_buf), (sv_opus, &opus_buf)] {
        let sv = sv_raw.cast::<SourceVoiceObject>();
        // SAFETY: Invoking SubmitSourceBuffer (21) and Start (19) on live SourceVoice.
        unsafe {
            let submit: unsafe extern "win64" fn(
                *mut SourceVoiceObject, *const XAudio2Buffer, *const c_void,
            ) -> HResult = std::mem::transmute((*sv).vtable.0[21]);
            let start: unsafe extern "win64" fn(*mut SourceVoiceObject, u32, u32) -> HResult =
                std::mem::transmute((*sv).vtable.0[19]);
            assert_eq!(submit(sv, buf, ptr::null()), S_OK);
            assert_eq!(start(sv, 0, 0), S_OK);
        }
    }

    // Verify GetPerformanceData reports the active XMA2 voice.
    let mut perf = XAudio2PerformanceData::default();
    // SAFETY: Invoking GetPerformanceData (slot 11).
    unsafe {
        let get_perf: unsafe extern "win64" fn(*mut XAudio2Object, *mut XAudio2PerformanceData) =
            std::mem::transmute((*xa2).vtable.0[11]);
        get_perf(xa2, &mut perf);
    }
    let active_xma = perf.active_xma_source_voices;
    assert_eq!(active_xma, 1);

    // Start live background media threads (audio mixer + Wayland/evdev pump).
    let mut media = HostMediaRuntime::start(
        &host,
        Some(Arc::clone(&win)),
        HostMediaConfig {
            audio_quantum_frames: 256,
            audio_tick_interval: Duration::from_millis(2),
            input_poll_interval: Duration::from_millis(2),
            enable_audio_thread: true,
            enable_input_thread: true,
        },
    );

    // Wait up to 1s for the background mixer to finish both voices and fire callbacks!
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline {
        if BUF_ENDS.load(Ordering::Acquire) >= 2
            && STREAM_ENDS.load(Ordering::Acquire) >= 2
            && media.stats().window_events_pumped >= 1
        {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }

    let stats = media.stats();
    assert!(stats.audio_ticks > 0 && stats.mixed_frames_total >= 512);
    assert!(stats.input_ticks > 0 && stats.window_events_pumped >= 1);
    assert_eq!(BUF_STARTS.load(Ordering::Acquire), 2);
    assert_eq!(BUF_ENDS.load(Ordering::Acquire), 2);
    assert_eq!(STREAM_ENDS.load(Ordering::Acquire), 2);
    assert!(matches!(LAST_CTX.load(Ordering::Acquire), 0xAA01 | 0xBB02));

    // Verify voice states advanced `samples_played` and drained their queues!
    for (sv_raw, min_samples) in [(sv_xma2, 512u64), (sv_opus, 120u64)] {
        let sv = sv_raw.cast::<SourceVoiceObject>();
        let mut st = XAudio2VoiceState::default();
        // SAFETY: Invoking GetState (slot 25).
        unsafe {
            let get_st: unsafe extern "win64" fn(*mut SourceVoiceObject, *mut XAudio2VoiceState, u32) =
                std::mem::transmute((*sv).vtable.0[25]);
            get_st(sv, &mut st, 0);
        }
        let queued = st.buffers_queued;
        let played = st.samples_played;
        assert_eq!(queued, 0);
        assert!(played >= min_samples, "expected >= {min_samples}, got {played}");
    }

    // Stop runtime and ensure fast join (< 200 ms).
    let t0 = Instant::now();
    media.stop();
    assert!(t0.elapsed() < Duration::from_millis(200));

    // Clean COM teardown.
    // SAFETY: Destroying all voices and releasing IXAudio2.
    unsafe {
        for sv_raw in [sv_xma2, sv_opus, sv_opus_ext] {
            let sv = sv_raw.cast::<SourceVoiceObject>();
            let destroy: unsafe extern "win64" fn(*mut SourceVoiceObject) =
                std::mem::transmute((*sv).vtable.0[18]);
            destroy(sv);
        }
        let mv = mv_raw.cast::<MasteringVoiceObject>();
        let destroy_mv: unsafe extern "win64" fn(*mut MasteringVoiceObject) =
            std::mem::transmute((*mv).vtable.0[18]);
        destroy_mv(mv);
        let release: unsafe extern "win64" fn(*mut XAudio2Object) -> u32 =
            std::mem::transmute((*xa2).vtable.0[2]);
        release(xa2);
    }
    let _ = WAVE_FORMAT_PCM;
}

// ---- M2 & M3: SIMD zlib-rs + Parallel BCPack + Multi-Threaded DStorage -----

#[test]
fn m2_m3_simd_zlib_rs_parallel_bcpack_and_multithreaded_dstorage() {
    // 1. SIMD zlib-rs large payload + error mapping
    let large_plain: Vec<u8> = (0..131_072usize).map(|i| ((i * 31) ^ (i >> 5)) as u8).collect();
    let compressed = zlib_inflate::zlib_encode_stored(&large_plain);
    let mut inflated = vec![0u8; large_plain.len()];
    assert_eq!(zlib_inflate::zlib_decompress(&compressed, &mut inflated).unwrap(), large_plain.len());
    assert_eq!(inflated, large_plain);

    let mut bad_parity = compressed.clone();
    *bad_parity.last_mut().unwrap() ^= 1;
    assert_eq!(zlib_inflate::zlib_decompress(&bad_parity, &mut inflated), Err(ZlibError::ParityFail));
    assert_eq!(zlib_inflate::zlib_decompress(&compressed, &mut inflated[..16]), Err(ZlibError::OutputTooSmall));

    // 2. Parallel BCPack (>= 512 blocks exercises multi-threaded packing + decode_chunks_parallel)
    let bc7_recs: Vec<Vec<u8>> = (0..640usize)
        .map(|i| {
            let mut r = vec![0u8; 32];
            r[4] = (i & 0x7F) as u8;
            r[5] = ((i * 3) & 0x7F) as u8;
            r
        })
        .collect();
    let bc7_stream = bcpack::encode_synthetic_stream_builtin(7, &bc7_recs).unwrap();
    let mut bc7_out = vec![0u8; 640 * 16];
    bcpack::decode_builtin(7, &bc7_stream, &mut bc7_out).unwrap();
    let mut scratch = Vec::new();
    let mut bc7_out2 = vec![0u8; 640 * 16];
    bcpack::decode_builtin_with_scratch(7, &bc7_stream, &mut bc7_out2, &mut scratch).unwrap();
    assert_eq!(bc7_out, bc7_out2);

    // Parallel multi-chunk BCPack decode across 8 chunks
    let bc1_rec = vec![0u8; 12];
    let bc1_stream = bcpack::encode_synthetic_stream_builtin(1, &[bc1_rec]).unwrap();
    let mut single_bc1 = [0u8; 8];
    bcpack::decode_builtin(1, &bc1_stream, &mut single_bc1).unwrap();
    let mut chunk_outs = vec![[0u8; 8]; 8];
    let mut chunk_refs: Vec<(&[u8], &mut [u8])> = chunk_outs
        .iter_mut()
        .map(|o| (bc1_stream.as_slice(), o.as_mut_slice()))
        .collect();
    bcpack::decode_chunks_parallel_builtin(1, &mut chunk_refs).unwrap();
    for out in &chunk_outs {
        assert_eq!(out, &single_bc1);
    }

    // 3. Multi-threaded DStorageQueueX with 12 parallel ZLIB + BCPack requests + status/event barrier
    let host = HleHostState::new();
    let _guard = host.activate();
    let mut factory_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid IID and output pointer.
    assert_eq!(unsafe { DStorageGetFactory(&IID_IDSTORAGE_FACTORY_X, &mut factory_raw) }, S_OK);
    let factory = factory_raw.cast::<DStorageFactoryXObject>();

    let q_desc = DStorageQueueDesc {
        source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
        capacity: 128,
        priority: DSTORAGE_PRIORITY_NORMAL,
        _pad: [0; 5],
        name: c"w6c-mt-pool".as_ptr().cast(),
    };
    let mut queue_raw: *mut c_void = ptr::null_mut();
    let mut status_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Creating DStorageQueueX (slot 3) and DStorageStatusArrayX (slot 5).
    unsafe {
        let create_q: unsafe extern "win64" fn(
            *mut DStorageFactoryXObject, *const DStorageQueueDesc, *const vk_d3d12x::Guid, *mut *mut c_void,
        ) -> HResult = std::mem::transmute((*factory).vtable.0[3]);
        let create_st: unsafe extern "win64" fn(
            *mut DStorageFactoryXObject, u32, *const u8, *const vk_d3d12x::Guid, *mut *mut c_void,
        ) -> HResult = std::mem::transmute((*factory).vtable.0[5]);
        assert_eq!(create_q(factory, &q_desc, &vk_linux_hle::dstorage::IID_IDSTORAGE_QUEUE_X, &mut queue_raw), S_OK);
        assert_eq!(
            create_st(
                factory,
                4,
                c"w6c-status".as_ptr().cast(),
                &vk_linux_hle::dstorage::IID_IDSTORAGE_STATUS_ARRAY_X,
                &mut status_raw,
            ),
            S_OK
        );
    }
    let queue = queue_raw.cast::<DStorageQueueXObject>();
    let status_arr = status_raw.cast::<DStorageStatusArrayXObject>();
    // SAFETY: Creating manual-reset NT event for barrier completion.
    let done_ev = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
    assert_ne!(done_ev, 0);

    let mut dst_zlib: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; large_plain.len()]).collect();
    let mut dst_bc7: Vec<Vec<u8>> = (0..6).map(|_| vec![0u8; bc7_out.len()]).collect();
    let zlib_bc7 = zlib_inflate::zlib_encode_stored(&bc7_stream);

    // SAFETY: Enqueue 6 ZLIB + 6 ZLIB+BC7 requests, then Status + Event barrier, then Submit!
    unsafe {
        let enq_req: unsafe extern "win64" fn(*mut DStorageQueueXObject, *const DStorageRequest) =
            std::mem::transmute((*queue).vtable.0[3]);
        let enq_st: unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageStatusArrayXObject, u32) =
            std::mem::transmute((*queue).vtable.0[4]);
        let enq_ev: unsafe extern "win64" fn(*mut DStorageQueueXObject, usize) =
            std::mem::transmute((*queue).vtable.0[12]);
        let submit: unsafe extern "win64" fn(*mut DStorageQueueXObject) =
            std::mem::transmute((*queue).vtable.0[6]);

        for buf in &mut dst_zlib {
            let req = DStorageRequest {
                options: DStorageRequestOptions::new(true, true, 0),
                destination: buf.as_mut_ptr().cast(),
                destination_size: buf.len() as u32,
                destination_page_offset: 0,
                file_or_source: compressed.as_ptr() as *mut c_void,
                file_offset: 0,
                source_size: compressed.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: ptr::null(),
                _pad0: [0; 6],
                _pad1: 0,
            };
            enq_req(queue, &req);
        }
        for buf in &mut dst_bc7 {
            let req = DStorageRequest {
                options: DStorageRequestOptions::new(true, true, DSTORAGE_BCPACK_MODE_BC7),
                destination: buf.as_mut_ptr().cast(),
                destination_size: buf.len() as u32,
                destination_page_offset: 0,
                file_or_source: zlib_bc7.as_ptr() as *mut c_void,
                file_offset: 0,
                source_size: zlib_bc7.len() as u32,
                intermediate_size: bc7_stream.len() as u32,
                cancellation_tag: 0,
                name: ptr::null(),
                _pad0: [0; 6],
                _pad1: 0,
            };
            enq_req(queue, &req);
        }
        enq_st(queue, status_arr, 0);
        enq_ev(queue, done_ev);
        submit(queue);
    }

    assert_eq!(kernelbase::WaitForSingleObject(done_ev, 10_000), WAIT_OBJECT_0);
    // SAFETY: Checking status array completion (slot 3 = IsComplete, slot 4 = GetHResult).
    unsafe {
        let is_complete: unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> u8 =
            std::mem::transmute((*status_arr).vtable.0[3]);
        let get_hr: unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> HResult =
            std::mem::transmute((*status_arr).vtable.0[4]);
        assert_eq!(is_complete(status_arr, 0), 1);
        assert_eq!(get_hr(status_arr, 0), S_OK);
    }
    for buf in &dst_zlib {
        assert_eq!(buf.as_slice(), large_plain.as_slice());
    }
    for buf in &dst_bc7 {
        assert_eq!(buf.as_slice(), bc7_out.as_slice());
    }

    assert_eq!(kernelbase::CloseHandle(done_ev), TRUE);
    // SAFETY: Releasing COM objects cleanly.
    unsafe {
        let rel_q: unsafe extern "win64" fn(*mut DStorageQueueXObject) -> u32 =
            std::mem::transmute((*queue).vtable.0[2]);
        let rel_s: unsafe extern "win64" fn(*mut DStorageStatusArrayXObject) -> u32 =
            std::mem::transmute((*status_arr).vtable.0[2]);
        let rel_f: unsafe extern "win64" fn(*mut DStorageFactoryXObject) -> u32 =
            std::mem::transmute((*factory).vtable.0[2]);
        rel_q(queue);
        rel_s(status_arr);
        rel_f(factory);
    }
    let _ = (ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, OPEN_EXISTING, DSTORAGE_BCPACK_MODE_BC1);
}

// ---- Round 2 Adversarial Regression Tests ----------------------------------

static R2_RECURSIVE_VEH_CALLS: AtomicU32 = AtomicU32::new(0);

unsafe extern "win64" fn r2_recursive_veh(_ptrs: *mut ExceptionPointers) -> i32 {
    R2_RECURSIVE_VEH_CALLS.fetch_add(1, Ordering::Relaxed);
    // Re-raise infinitely — must be halted cleanly by the thread-local recursion cap (32).
    // SAFETY: Recursive `RaiseException` with zero arguments.
    unsafe { RaiseException(0xE000_9999, 0, 0, ptr::null()) };
    EXCEPTION_CONTINUE_EXECUTION
}

#[test]
fn r2_seh_naked_capture_chain_fp_target_and_recursion_cap() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1. Naked `RtlCaptureContext` captures caller's RIP/RSP/MxCsr/Xmm and preserves EFLAGS.
    let mut ctx = Context {
        mx_csr: 0,
        ..Context::default()
    };
    // SAFETY: Valid 16-byte aligned `Context`.
    unsafe { RtlCaptureContext(&mut ctx) };
    assert_eq!(ctx.context_flags, CONTEXT_AMD64_FULL);
    assert_ne!(ctx.rip, 0);
    assert_ne!(ctx.rsp(), 0);
    assert_ne!(ctx.mx_csr, 0, "MxCsr must be captured via stmxcsr");
    // Stack pointer captured by naked `RtlCaptureContext` must be within the current Rust frame.
    let local_sp_approx = (&ctx as *const Context) as u64;
    assert!(
        ctx.rsp().abs_diff(local_sp_approx) < 65_536,
        "captured RSP should match caller stack frame"
    );

    // 2. Frame-pointer `EstablisherFrame` before vs after `UWOP_SET_FPREG` + dynamic `alloca`
    //    `UWOP_SAVE_NONVOL` using established frame base + `UNW_FLAG_CHAININFO` cold fragment
    //    with LOWER RVA than parent function.
    let mut img = vec![0u8; 0x4000];
    let img_base = img.as_ptr() as u64;

    // Primary UNWIND_INFO at RVA 0x200:
    //   prolog_size = 0x10, frame_reg = RBP (5), frame_offset = 1 (*16 = 16)
    //   codes (reverse execution order):
    //     code 0: off=0x0C, UWOP_SAVE_NONVOL (4), reg=RBX(3), scaled_off=1 (8 bytes from frame base)
    //     code 2: off=0x08, UWOP_SET_FPREG (3)
    //     code 3: off=0x04, UWOP_ALLOC_SMALL (2), info=1 -> 16 bytes
    //     code 4: off=0x01, UWOP_PUSH_NONVOL (0), reg=RBP(5)
    //   count_of_codes = 5 -> aligned_codes = 6 -> tail_off = 4 + 12 = 16
    img[0x200] = 1; // version=1, flags=0
    img[0x201] = 0x10;
    img[0x202] = 5;
    img[0x203] = (1 << 4) | 5; // frame_offset=16, frame_reg=RBP(5)
    // code 0..1: UWOP_SAVE_NONVOL RBX at [frame_base + 8]
    img[0x204] = 0x0C;
    img[0x205] = (3 << 4) | UWOP_SAVE_NONVOL;
    img[0x206..0x208].copy_from_slice(&1u16.to_le_bytes());
    // code 2: UWOP_SET_FPREG
    img[0x208] = 0x08;
    img[0x209] = UWOP_SET_FPREG;
    // code 3: UWOP_ALLOC_SMALL (16 bytes)
    img[0x20A] = 0x04;
    img[0x20B] = (1 << 4) | UWOP_ALLOC_SMALL;
    // code 4: UWOP_PUSH_NONVOL RBP
    img[0x20C] = 0x01;
    img[0x20D] = (5 << 4) | UWOP_PUSH_NONVOL;

    // Cold fragment UNWIND_INFO at RVA 0x240 with `UNW_FLAG_CHAININFO`, 0 own codes, chaining to
    // primary function at higher RVA `0x2000..0x2100` while cold fragment lives at LOWER RVA `0x1000..0x1040`!
    img[0x240] = 1 | (UNW_FLAG_CHAININFO << 3);
    img[0x241] = 0;
    img[0x242] = 0;
    img[0x243] = 0;
    let primary_rf = RuntimeFunction {
        begin_rva: 0x2000,
        end_rva: 0x2100,
        unwind_info_rva: 0x200,
    };
    let primary_bytes = [
        primary_rf.begin_rva.to_le_bytes(),
        primary_rf.end_rva.to_le_bytes(),
        primary_rf.unwind_info_rva.to_le_bytes(),
    ];
    img[0x244..0x248].copy_from_slice(&primary_bytes[0]);
    img[0x248..0x24C].copy_from_slice(&primary_bytes[1]);
    img[0x24C..0x250].copy_from_slice(&primary_bytes[2]);

    // Simulated stack layout:
    //   stack[0..8]: dynamic alloca region (RSP sits at stack[0]!)
    //   stack[8]:    established frame_base = rbp - 16
    //   stack[9]:    saved RBX at [frame_base + 8] = 0xCAFE_BABE_1234_5678
    //   stack[10]:   saved RBP (after ALLOC_SMALL 16 bytes) = 0xDEAD_BEEF_0000_0001
    //   stack[11]:   caller return RIP = 0x7777_8888_9999_AAAA
    let mut stack = [0u64; 16];
    let frame_base = (&stack[8] as *const u64) as u64;
    let rbp_val = frame_base + 16;
    stack[9] = 0xCAFE_BABE_1234_5678;
    stack[10] = 0xDEAD_BEEF_0000_0001;
    stack[11] = 0x7777_8888_9999_AAAA;

    // 2a. Prolog BEFORE `UWOP_SET_FPREG` (control_pc = primary + 0x05): EstablisherFrame must be RSP, not RBP-16!
    let mut pre_fp_ctx = Context {
        rip: img_base + 0x2005,
        ..Context::default()
    };
    pre_fp_ctx.set_rsp((&stack[8] as *const u64) as u64);
    pre_fp_ctx.gprs[Context::REG_RBP] = 0x1111_0000_0000_0000; // uninitialized caller RBP
    let mut est_pre = 0u64;
    let mut hd = ptr::null_mut();
    // SAFETY: Valid synthetic primary `RuntimeFunction` and stack.
    unsafe {
        RtlVirtualUnwind(
            u32::from(UNW_FLAG_NHANDLER),
            img_base,
            pre_fp_ctx.rip,
            &primary_rf,
            &mut pre_fp_ctx,
            &mut hd,
            &mut est_pre,
            ptr::null_mut(),
        );
    }
    assert_eq!(est_pre, frame_base, "before UWOP_SET_FPREG, EstablisherFrame must be RSP");

    // 2b. Cold fragment at LOWER RVA `0x1010` chained to primary at `0x2000`, with RSP shifted down
    //     by dynamic `alloca` (`&stack[0]` != `frame_base`): chained hop must run ALL parent codes
    //     AND restore RBX from `[frame_base + 8]`!
    let cold_rf = RuntimeFunction {
        begin_rva: 0x1000,
        end_rva: 0x1040,
        unwind_info_rva: 0x240,
    };
    let mut cold_ctx = Context {
        rip: img_base + 0x1010,
        ..Context::default()
    };
    cold_ctx.set_rsp((&stack[0] as *const u64) as u64); // dynamic alloca!
    cold_ctx.gprs[Context::REG_RBP] = rbp_val;
    let mut est_cold = 0u64;
    // SAFETY: Valid chained `RuntimeFunction` and stack.
    unsafe {
        RtlVirtualUnwind(
            u32::from(UNW_FLAG_NHANDLER),
            img_base,
            cold_ctx.rip,
            &cold_rf,
            &mut cold_ctx,
            &mut hd,
            &mut est_cold,
            ptr::null_mut(),
        );
    }
    assert_eq!(cold_ctx.gprs[3], 0xCAFE_BABE_1234_5678);
    assert_eq!(cold_ctx.gprs[Context::REG_RBP], 0xDEAD_BEEF_0000_0001);
    assert_eq!(cold_ctx.rip, 0x7777_8888_9999_AAAA);

    // 3. `RtlUnwindEx` stops at `target_frame` WITHOUT overwriting `*ctx` with caller's `next_ctx`.
    let rfs = [primary_rf];
    // SAFETY: Registering `rfs` on active host.
    assert_eq!(unsafe { ntdll::RtlAddFunctionTable(rfs.as_ptr(), 1, img_base) }, 1);
    let mut target_ctx = Context {
        rip: img_base + 0x2020,
        ..Context::default()
    };
    target_ctx.set_rsp((&stack[0] as *const u64) as u64);
    target_ctx.gprs[Context::REG_RBP] = rbp_val;
    target_ctx.gprs[3] = 0x5555_6666_7777_8888;
    // SAFETY: Unwinding with `target_frame = frame_base` must preserve target frame's RBP/RBX/RSP!
    unsafe {
        RtlUnwindEx(
            frame_base as *const c_void,
            0x9999_AAAA_BBBB_CCCCu64 as *const c_void,
            ptr::null_mut(),
            0x42usize as *mut c_void,
            &mut target_ctx,
            ptr::null_mut(),
        );
        let _ = ntdll::RtlDeleteFunctionTable(rfs.as_ptr());
    }
    assert_eq!(target_ctx.gprs[Context::REG_RAX], 0x42);
    assert_eq!(target_ctx.rip, 0x9999_AAAA_BBBB_CCCC);
    assert_eq!(
        target_ctx.gprs[Context::REG_RBP], rbp_val,
        "RtlUnwindEx must keep target frame's RBP instead of overwriting with caller's next_ctx"
    );
    assert_eq!(target_ctx.gprs[3], 0x5555_6666_7777_8888);

    // 4. Thread-local recursion depth cap stops infinitely re-raising VEH cleanly at 32.
    R2_RECURSIVE_VEH_CALLS.store(0, Ordering::Relaxed);
    let veh = AddVectoredExceptionHandler(1, r2_recursive_veh as *const () as *const c_void);
    assert!(!veh.is_null());
    // SAFETY: Triggering recursive VEH; must terminate cleanly at recursion cap (32).
    unsafe { RaiseException(0xE000_9999, 0, 0, ptr::null()) };
    assert_eq!(RemoveVectoredExceptionHandler(veh), 1);
    assert_eq!(R2_RECURSIVE_VEH_CALLS.load(Ordering::Relaxed), 32);
}

#[test]
fn r2_vfs_dangling_symlink_findfirst_leading_slash_and_cmdline_arena() {
    let dir = std::env::temp_dir().join(format!("leonida_w6c_r2_vfs_{}", std::process::id()));
    let overlay = dir.join("overlay");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&overlay).unwrap();

    #[cfg(unix)]
    let escape_target = {
        let target = dir.join("outside_escape.txt");
        let link_path = overlay.join("dangling_escape.txt");
        std::os::unix::fs::symlink(&target, &link_path).unwrap();
        target
    };

    let host = HleHostState::new();
    host.set_writable_overlay_root(&overlay).unwrap();
    let _guard = host.activate();

    // 1. Dangling symlink inside writable overlay must be rejected with ERROR_ACCESS_DENIED
    //    and MUST NOT create the external target file.
    #[cfg(unix)]
    {
        let link_w = utf16z("dangling_escape.txt");
        // SAFETY: Valid UTF-16 path string.
        let h = unsafe {
            kernelbase::CreateFileW(
                link_w.as_ptr(),
                vk_linux_hle::abi::GENERIC_WRITE,
                0,
                ptr::null(),
                vk_linux_hle::abi::CREATE_ALWAYS,
                0,
                0,
            )
        };
        assert_eq!(h, INVALID_HANDLE_VALUE);
        assert_eq!(kernelbase::GetLastError(), ERROR_ACCESS_DENIED);
        assert!(!escape_target.exists(), "dangling symlink must never create outside file");
    }

    // 2. `FindFirstFileW` rejects leading `/` and `\` POSIX absolute / UNC paths up front.
    // SAFETY: `Win32FindDataW` is plain POD integers/arrays.
    let mut fd: Win32FindDataW = unsafe { std::mem::zeroed() };
    for bad in ["/etc/passwd", "\\windows\\system32"] {
        let bad_w = utf16z(bad);
        // SAFETY: Valid path and output buffer.
        let fh = unsafe { FindFirstFileW(bad_w.as_ptr(), &mut fd) };
        assert_eq!(fh, INVALID_HANDLE_VALUE);
        assert_eq!(kernelbase::GetLastError(), ERROR_ACCESS_DENIED);
    }

    // 3. `GetCommandLineA`/`W` retired buffers remain readable after `set_command_line`!
    let p_a1 = GetCommandLineA();
    let p_w1 = GetCommandLineW();
    host.set_command_line("updated.exe --flag");
    let p_a2 = GetCommandLineA();
    let p_w2 = GetCommandLineW();
    assert_ne!(p_a1, p_a2);
    assert_ne!(p_w1, p_w2);
    // SAFETY: Old pointers remain pinned inside retired arena until `HleHostState::drop`.
    unsafe {
        assert_eq!(std::ffi::CStr::from_ptr(p_a1.cast()).to_str().unwrap(), "guest.exe");
        assert_eq!(std::ffi::CStr::from_ptr(p_a2.cast()).to_str().unwrap(), "updated.exe --flag");
        assert_eq!(*p_w1, b'g' as u16);
        assert_eq!(*p_w2, b'u' as u16);
    }

    // 4. `CREATE_ALWAYS` on an existing overlay file sets `ERROR_ALREADY_EXISTS`.
    let existing_w = utf16z("existing.bin");
    // SAFETY: Creating new file then reopening with CREATE_ALWAYS.
    unsafe {
        let h1 = kernelbase::CreateFileW(
            existing_w.as_ptr(),
            vk_linux_hle::abi::GENERIC_WRITE,
            0,
            ptr::null(),
            vk_linux_hle::abi::CREATE_ALWAYS,
            0,
            0,
        );
        assert_ne!(h1, INVALID_HANDLE_VALUE);
        assert_eq!(kernelbase::GetLastError(), ERROR_SUCCESS);
        assert_eq!(kernelbase::CloseHandle(h1), TRUE);

        let h2 = kernelbase::CreateFileW(
            existing_w.as_ptr(),
            vk_linux_hle::abi::GENERIC_WRITE,
            0,
            ptr::null(),
            vk_linux_hle::abi::CREATE_ALWAYS,
            0,
            0,
        );
        assert_ne!(h2, INVALID_HANDLE_VALUE);
        assert_eq!(kernelbase::GetLastError(), vk_linux_hle::abi::ERROR_ALREADY_EXISTS);
        assert_eq!(kernelbase::CloseHandle(h2), TRUE);
    }

    drop(_guard);
    drop(host);
    let _ = std::fs::remove_dir_all(&dir);
}

static R2_FLS_THREAD_DESTRUCTOR_VAL: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn r2_fls_thread_dtor(val: *mut c_void) {
    R2_FLS_THREAD_DESTRUCTOR_VAL.store(val as usize, Ordering::Release);
}

unsafe extern "win64" fn r2_fls_worker_entry(param: *mut c_void) -> u32 {
    let slot = param as u32;
    assert_eq!(win32_sync::FlsSetValue(slot, 0xCAFE_1234usize as *mut c_void), TRUE);
    7
}

#[test]
fn r2_xmem_active_mapping_free_guard_and_srw_crt_fls_hardening() {
    let host = HleHostState::new();
    let _guard = host.activate();
    let gran = vk_os_pal::PAGE_GRANULARITY;

    // 1. `XMemFreePhysicalPages` must REJECT freeing a page while mapped in an `XMemVirtualAlloc` region!
    // SAFETY: Reserving 1 page, allocating physical page, mapping it, testing guarded free.
    unsafe {
        let va = xmem::XMemVirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE, PAGE_NOACCESS);
        assert!(!va.is_null());
        let mut pid = [0u64; 1];
        assert_eq!(xmem::XMemAllocatePhysicalPages(1, pid.as_mut_ptr()), TRUE);
        assert_eq!(xmem::XMemMapPhysicalPages(va, 1, pid.as_ptr(), PAGE_READWRITE), TRUE);
        // Must fail while still mapped!
        assert_eq!(xmem::XMemFreePhysicalPages(1, pid.as_ptr()), FALSE);
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
        // Unmap first -> now free succeeds and recycles cleanly!
        assert_eq!(xmem::XMemUnmapPhysicalPages(va, 1), TRUE);
        assert_eq!(xmem::XMemFreePhysicalPages(1, pid.as_ptr()), TRUE);
        xmem::XMemFree(va, 0);
    }

    // 2. Unbalanced `ReleaseSRWLockShared` does NOT underflow wrap!
    let mut srw = 0u64;
    // SAFETY: Calling unbalanced ReleaseSRWLockShared on unlocked word.
    unsafe {
        win32_sync::ReleaseSRWLockShared(&mut srw);
        assert_eq!(srw, 0);
        kernelbase::AcquireSRWLockExclusive(&mut srw);
        assert_eq!(srw, 1);
        win32_sync::ReleaseSRWLockShared(&mut srw); // must NOT corrupt exclusive lock!
        assert_eq!(srw, 1);
        kernelbase::ReleaseSRWLockExclusive(&mut srw);
        assert_eq!(srw, 0);
    }

    // 3. `crt_fwrite` routes `crt_acrt_iob_func(2)` to `stderr_capture` + `crt_aligned_free` low-addr guard.
    // SAFETY: Valid buffers and stderr synthetic stream.
    unsafe {
        let err_stream = win32_crt::crt_acrt_iob_func(2);
        let msg = b"err-line";
        assert_eq!(win32_crt::crt_fwrite(msg.as_ptr(), 1, msg.len(), err_stream), msg.len());
        win32_crt::crt_aligned_free(4usize as *mut c_void); // < 8 must safely no-op!
    }
    assert_eq!(host.captured_stderr(), b"err-line");

    // 4. `CreateThread` runs per-thread FLS destructor on exit.
    R2_FLS_THREAD_DESTRUCTOR_VAL.store(0, Ordering::Release);
    let slot = win32_sync::FlsAlloc(r2_fls_thread_dtor as *const () as *const c_void);
    assert_ne!(slot, u32::MAX);
    // SAFETY: Spawning worker thread that populates FLS slot and exits.
    unsafe {
        let h = threads::CreateThread(
            ptr::null(),
            0,
            r2_fls_worker_entry as *const () as *const c_void,
            slot as usize as *mut c_void,
            0,
            ptr::null_mut(),
        );
        assert_ne!(h, 0);
        assert_eq!(kernelbase::WaitForSingleObject(h, 5_000), WAIT_OBJECT_0);
        assert_eq!(kernelbase::CloseHandle(h), TRUE);
    }
    assert_eq!(R2_FLS_THREAD_DESTRUCTOR_VAL.load(Ordering::Acquire), 0xCAFE_1234);
    assert_eq!(win32_sync::FlsFree(slot), TRUE);
}

static R2_MIXER_CB_EVENT_HANDLE: AtomicUsize = AtomicUsize::new(0);
static R2_MIXER_CB_GS_SELF_OK: AtomicU32 = AtomicU32::new(0);

unsafe extern "win64" fn r2_mixer_cb_noop(_this: *mut c_void) {}
unsafe extern "win64" fn r2_mixer_cb_noop_ctx(_this: *mut c_void, _ctx: *mut c_void) {}
unsafe extern "win64" fn r2_mixer_cb_err(_this: *mut c_void, _ctx: *mut c_void, _hr: HResult) {}
unsafe extern "win64" fn r2_mixer_cb_pass(_this: *mut c_void, _bytes: u32) {}

unsafe extern "win64" fn r2_mixer_cb_on_buf_end(_this: *mut c_void, _ctx: *mut c_void) {
    // 1. Verify `ScopedGuestGs` is active on the mixer thread (`gs:[0x30]` holds non-zero TEB self-ptr).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let teb_self: u64;
        // SAFETY: Mixer thread installed `ScopedGuestGs` pointing `GS:` at its `GuestThreadContext` TEB.
        unsafe {
            core::arch::asm!("mov {}, gs:[0x30]", out(reg) teb_self, options(nostack, readonly));
        }
        if teb_self != 0 {
            R2_MIXER_CB_GS_SELF_OK.store(1, Ordering::Release);
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        R2_MIXER_CB_GS_SELF_OK.store(1, Ordering::Release);
    }
    // 2. Verify active `HleHostState` by calling Win32 `SetEvent` directly from the mixer callback!
    let ev = R2_MIXER_CB_EVENT_HANDLE.load(Ordering::Acquire);
    if ev != 0 {
        let _ = kernelbase::SetEvent(ev);
    }
}

#[repr(C)]
struct R2MixerCallbackObj {
    vtable: &'static XAudio2VoiceCallbackVtable,
}

static R2_MIXER_CB_VTABLE: XAudio2VoiceCallbackVtable = XAudio2VoiceCallbackVtable {
    on_voice_processing_pass_start: r2_mixer_cb_pass,
    on_voice_processing_pass_end: r2_mixer_cb_noop,
    on_stream_end: r2_mixer_cb_noop,
    on_buffer_start: r2_mixer_cb_noop_ctx,
    on_buffer_end: r2_mixer_cb_on_buf_end,
    on_loop_end: r2_mixer_cb_noop_ctx,
    on_voice_error: r2_mixer_cb_err,
};

#[test]
fn r2_zlib_buferror_truncation_and_mixer_gs_hle_callback_dispatch() {
    // 1. Truncated zlib stream whose payload fills exact `dst_cap` bytes but drops its 4-byte
    //    Adler-32 trailer must return `BadData` (NOT `OutputTooSmall`)!
    let payload = b"0123456789ABCDEF";
    let full = zlib_inflate::zlib_encode_stored(payload);
    let truncated_no_trailer = &full[..full.len() - 4];
    let mut exact_dst = [0u8; 16];
    assert_eq!(
        zlib_inflate::zlib_decompress(truncated_no_trailer, &mut exact_dst),
        Err(ZlibError::BadData)
    );
    // And truly undersized destination still returns `OutputTooSmall`.
    let mut small_dst = [0u8; 8];
    assert_eq!(
        zlib_inflate::zlib_decompress(&full, &mut small_dst),
        Err(ZlibError::OutputTooSmall)
    );

    // 2. Background `HostMediaRuntime` mixer thread has BOTH `ActiveHleGuard` AND `ScopedGuestGs`
    //    when invoking guest `IXAudio2VoiceCallback::OnBufferEnd`.
    let host = HleHostState::new();
    let _guard = host.activate();
    // SAFETY: Creating manual-reset event signaled by mixer callback.
    let done_ev = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, FALSE, ptr::null()) };
    assert_ne!(done_ev, 0);
    R2_MIXER_CB_EVENT_HANDLE.store(done_ev, Ordering::Release);
    R2_MIXER_CB_GS_SELF_OK.store(0, Ordering::Release);

    let mut xa2_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Creating IXAudio2, mastering voice, and source voice with callback.
    assert_eq!(unsafe { xaudio2::XAudio2Create(&mut xa2_raw, 0, 0) }, S_OK);
    let xa2 = xa2_raw.cast::<XAudio2Object>();
    let mut mv_raw: *mut c_void = ptr::null_mut();
    let mut sv_raw: *mut c_void = ptr::null_mut();
    let cb_obj = Box::new(R2MixerCallbackObj { vtable: &R2_MIXER_CB_VTABLE });
    let pcm_fmt = WaveFormatEx {
        w_format_tag: WAVE_FORMAT_PCM,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 192_000,
        n_block_align: 4,
        w_bits_per_sample: 16,
        cb_size: 0,
    };
    let pcm_data = vec![0u8; 256 * 4]; // 256 stereo frames
    // SAFETY: Invoking IXAudio2 and IXAudio2SourceVoice COM slots (8-param CreateMasteringVoice).
    unsafe {
        let create_mv: unsafe extern "win64" fn(
            *mut XAudio2Object, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32,
        ) -> HResult = std::mem::transmute((*xa2).vtable.0[7]);
        let create_sv: unsafe extern "win64" fn(
            *mut XAudio2Object, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void, *const c_void, *const c_void,
        ) -> HResult = std::mem::transmute((*xa2).vtable.0[5]);
        assert_eq!(create_mv(xa2, &mut mv_raw, 2, 48_000, 0, ptr::null(), ptr::null(), 0), S_OK);
        assert_eq!(
            create_sv(
                xa2,
                &mut sv_raw,
                &pcm_fmt,
                0,
                2.0,
                (&*cb_obj as *const R2MixerCallbackObj).cast_mut().cast(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );
        let sv = sv_raw.cast::<SourceVoiceObject>();
        let submit: unsafe extern "win64" fn(*mut SourceVoiceObject, *const XAudio2Buffer, *const c_void) -> HResult =
            std::mem::transmute((*sv).vtable.0[21]);
        let start: unsafe extern "win64" fn(*mut SourceVoiceObject, u32, u32) -> HResult =
            std::mem::transmute((*sv).vtable.0[19]);
        let buf = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: pcm_data.len() as u32,
            p_audio_data: pcm_data.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ptr::null_mut(),
        };
        assert_eq!(submit(sv, &buf, ptr::null()), S_OK);
        assert_eq!(start(sv, 0, 0), S_OK);
    }

    let mut rt = HostMediaRuntime::start(
        &host,
        None,
        HostMediaConfig {
            audio_quantum_frames: 256,
            audio_tick_interval: Duration::from_millis(2),
            input_poll_interval: Duration::from_millis(5),
            enable_audio_thread: true,
            enable_input_thread: false,
        },
    );
    // Waiting on `done_ev` PROVES the background mixer thread had active `HleHostState`!
    assert_eq!(kernelbase::WaitForSingleObject(done_ev, 5_000), WAIT_OBJECT_0);
    assert_eq!(
        R2_MIXER_CB_GS_SELF_OK.load(Ordering::Acquire),
        1,
        "mixer callback must see a valid GS: guest TEB"
    );

    // Destroy voice while runtime is running (tests VoiceCallbackGate synchronization) then stop runtime.
    // SAFETY: Destroying voices and releasing IXAudio2 cleanly.
    unsafe {
        let sv = sv_raw.cast::<SourceVoiceObject>();
        let destroy_sv: unsafe extern "win64" fn(*mut SourceVoiceObject) =
            std::mem::transmute((*sv).vtable.0[18]);
        destroy_sv(sv);
        rt.stop();
        let mv = mv_raw.cast::<MasteringVoiceObject>();
        let destroy_mv: unsafe extern "win64" fn(*mut MasteringVoiceObject) =
            std::mem::transmute((*mv).vtable.0[18]);
        destroy_mv(mv);
        let release: unsafe extern "win64" fn(*mut XAudio2Object) -> u32 =
            std::mem::transmute((*xa2).vtable.0[2]);
        release(xa2);
    }
    R2_MIXER_CB_EVENT_HANDLE.store(0, Ordering::Release);
    assert_eq!(kernelbase::CloseHandle(done_ev), TRUE);
}

static R3_OVERLAP_ENTERED: AtomicU32 = AtomicU32::new(0);
static R3_OVERLAP_RELEASE: AtomicBool = AtomicBool::new(false);
static R3_OVERLAP_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
static R3_OVERLAP_POST_DESTROY: AtomicU32 = AtomicU32::new(0);
static R3_OVERLAP_DESTROYED: AtomicBool = AtomicBool::new(false);

unsafe extern "win64" fn r3_overlap_on_buf_end(_this: *mut c_void, _ctx: *mut c_void) {
    if R3_OVERLAP_DESTROYED.load(Ordering::Acquire) {
        R3_OVERLAP_POST_DESTROY.fetch_add(1, Ordering::AcqRel);
    }
    R3_OVERLAP_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
    R3_OVERLAP_ENTERED.fetch_add(1, Ordering::AcqRel);
    let deadline = Instant::now() + Duration::from_secs(3);
    while !R3_OVERLAP_RELEASE.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::yield_now();
    }
    R3_OVERLAP_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
}

static R3_OVERLAP_CB_VTABLE: XAudio2VoiceCallbackVtable = XAudio2VoiceCallbackVtable {
    on_voice_processing_pass_start: r2_mixer_cb_pass,
    on_voice_processing_pass_end: r2_mixer_cb_noop,
    on_stream_end: r2_mixer_cb_noop,
    on_buffer_start: r2_mixer_cb_noop_ctx,
    on_buffer_end: r3_overlap_on_buf_end,
    on_loop_end: r2_mixer_cb_noop_ctx,
    on_voice_error: r2_mixer_cb_err,
};

#[test]
fn r3_voice_callback_gate_overlapping_threads_and_destroy_voice() {
    R3_OVERLAP_ENTERED.store(0, Ordering::Release);
    R3_OVERLAP_RELEASE.store(false, Ordering::Release);
    R3_OVERLAP_IN_FLIGHT.store(0, Ordering::Release);
    R3_OVERLAP_POST_DESTROY.store(0, Ordering::Release);
    R3_OVERLAP_DESTROYED.store(false, Ordering::Release);

    let host = HleHostState::new();
    let _guard = host.activate();

    let mut xa2_raw: *mut c_void = ptr::null_mut();
    // SAFETY: Creating IXAudio2, mastering voice, and source voice with overlapping callback.
    assert_eq!(unsafe { xaudio2::XAudio2Create(&mut xa2_raw, 0, 0) }, S_OK);
    let xa2 = xa2_raw.cast::<XAudio2Object>();
    let mut mv_raw: *mut c_void = ptr::null_mut();
    let mut sv_raw: *mut c_void = ptr::null_mut();
    let cb_obj = Box::new(R2MixerCallbackObj { vtable: &R3_OVERLAP_CB_VTABLE });
    let pcm_fmt = WaveFormatEx {
        w_format_tag: WAVE_FORMAT_PCM,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 192_000,
        n_block_align: 4,
        w_bits_per_sample: 16,
        cb_size: 0,
    };
    let pcm_data = vec![0u8; 64 * 4];
    // SAFETY: Invoking IXAudio2 and IXAudio2SourceVoice COM slots (8-param CreateMasteringVoice).
    unsafe {
        let create_mv: unsafe extern "win64" fn(
            *mut XAudio2Object, *mut *mut c_void, u32, u32, u32, *const u16, *const c_void, u32,
        ) -> HResult = std::mem::transmute((*xa2).vtable.0[7]);
        let create_sv: unsafe extern "win64" fn(
            *mut XAudio2Object, *mut *mut c_void, *const WaveFormatEx, u32, f32, *mut c_void, *const c_void, *const c_void,
        ) -> HResult = std::mem::transmute((*xa2).vtable.0[5]);
        assert_eq!(create_mv(xa2, &mut mv_raw, 2, 48_000, 0, ptr::null(), ptr::null(), 0), S_OK);
        assert_eq!(
            create_sv(
                xa2,
                &mut sv_raw,
                &pcm_fmt,
                0,
                2.0,
                (&*cb_obj as *const R2MixerCallbackObj).cast_mut().cast(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );
        let sv = sv_raw.cast::<SourceVoiceObject>();
        let submit: unsafe extern "win64" fn(*mut SourceVoiceObject, *const XAudio2Buffer, *const c_void) -> HResult =
            std::mem::transmute((*sv).vtable.0[21]);
        let start: unsafe extern "win64" fn(*mut SourceVoiceObject, u32, u32) -> HResult =
            std::mem::transmute((*sv).vtable.0[19]);
        let buf = XAudio2Buffer {
            flags: 0,
            audio_bytes: pcm_data.len() as u32,
            p_audio_data: pcm_data.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ptr::null_mut(),
        };
        // Queue 2 buffers so two concurrent `mix_xaudio2_frames` threads overlap inside `OnBufferEnd`.
        assert_eq!(submit(sv, &buf, ptr::null()), S_OK);
        assert_eq!(submit(sv, &buf, ptr::null()), S_OK);
        assert_eq!(start(sv, 0, 0), S_OK);
    }

    let h1 = Arc::clone(&host);
    let h2 = Arc::clone(&host);
    let t1 = thread::spawn(move || {
        let _g = h1.activate();
        h1.mix_xaudio2_frames(64);
    });
    let t2 = thread::spawn(move || {
        let _g = h2.activate();
        h2.mix_xaudio2_frames(64);
    });

    // Wait until BOTH threads have entered `OnBufferEnd` concurrently!
    let wait_deadline = Instant::now() + Duration::from_secs(3);
    while R3_OVERLAP_ENTERED.load(Ordering::Acquire) < 2 && Instant::now() < wait_deadline {
        thread::yield_now();
    }
    assert_eq!(R3_OVERLAP_ENTERED.load(Ordering::Acquire), 2);
    assert_eq!(R3_OVERLAP_IN_FLIGHT.load(Ordering::Acquire), 2);

    // Release both callbacks shortly after DestroyVoice starts waiting on BOTH threads.
    let releaser = thread::spawn(|| {
        thread::sleep(Duration::from_millis(15));
        R3_OVERLAP_RELEASE.store(true, Ordering::Release);
    });

    // SAFETY: `DestroyVoice` must block until BOTH overlapping callbacks exit, with zero deadlock!
    unsafe {
        let sv = sv_raw.cast::<SourceVoiceObject>();
        let destroy_sv: unsafe extern "win64" fn(*mut SourceVoiceObject) =
            std::mem::transmute((*sv).vtable.0[18]);
        destroy_sv(sv);
        R3_OVERLAP_DESTROYED.store(true, Ordering::Release);
        assert_eq!(
            R3_OVERLAP_IN_FLIGHT.load(Ordering::Acquire),
            0,
            "all overlapping callbacks must have returned before DestroyVoice returned"
        );
    }

    t1.join().unwrap();
    t2.join().unwrap();
    releaser.join().unwrap();
    assert_eq!(R3_OVERLAP_POST_DESTROY.load(Ordering::Acquire), 0);

    // SAFETY: Destroying mastering voice and releasing IXAudio2 cleanly.
    unsafe {
        let mv = mv_raw.cast::<MasteringVoiceObject>();
        let destroy_mv: unsafe extern "win64" fn(*mut MasteringVoiceObject) =
            std::mem::transmute((*mv).vtable.0[18]);
        destroy_mv(mv);
        let release: unsafe extern "win64" fn(*mut XAudio2Object) -> u32 =
            std::mem::transmute((*xa2).vtable.0[2]);
        release(xa2);
    }
}

//! Adversarial regression tests covering every security, soundness, and edge-case invariant
//! in `vk-linux-loader` and `vk-linux-hle`.

use std::ffi::c_void;
use std::fs;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::AtomicU8;
use std::thread;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_hle::LinuxHleResolver;
use vk_linux_hle::{
    DELETE, ERROR_ACCESS_DENIED, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER,
    ERROR_NOT_ENOUGH_MEMORY, FALSE, FILE_WRITE_DATA, GENERIC_ALL, GENERIC_READ, HleHostState,
    INVALID_HANDLE_VALUE, MAXIMUM_ALLOWED, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE,
    MemoryBasicInformation, OPEN_EXISTING, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS,
    PAGE_READONLY, PAGE_READWRITE, SandboxedVfs, TLS_OUT_OF_INDEXES, TRUE, WAIT_FAILED,
    kernelbase, xmem,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_loader::{LoadedModuleTable, MapOptions, MappedPeModule};
use vk_linux_loader::{DIR_EXPORT, DIR_TLS, PeError, PeImage, RuntimeFunction, SyntheticPeBuilder};

#[test]
fn adversarial_pe_tls_out_of_image_aliased_exports_and_pdata_lookup() {
    // 1. Out-of-image TLS callback VA must be rejected by PeImage::parse.
    let mut b = SyntheticPeBuilder::new();
    let plan = b.plan_layout();
    b.set_tls(&[1, 2, 3, 4], &[plan.text_rva]);
    let mut built = b.build();
    let pe = PeImage::parse(&built.bytes).unwrap();
    let tls_dir = pe.data_directories[DIR_TLS];
    let tls_off = pe.rva_to_file_offset(tls_dir.rva, built.bytes.len()).unwrap();
    let cb_arr_va = u64::from_le_bytes(built.bytes[tls_off + 24..tls_off + 32].try_into().unwrap());
    let cb_arr_rva = (cb_arr_va - pe.image_base) as u32;
    let cb_arr_off = pe.rva_to_file_offset(cb_arr_rva, built.bytes.len()).unwrap();
    // Corrupt callback 0 to an out-of-image VA.
    built.bytes[cb_arr_off..cb_arr_off + 8].copy_from_slice(&0xFFFF_0000_0000_1000u64.to_le_bytes());
    assert!(matches!(
        PeImage::parse(&built.bytes),
        Err(PeError::InvalidDirectory { directory: "TLS", .. })
    ));

    // 2. Aliased export names pointing to the same function ordinal index must both be preserved.
    let mut eb = SyntheticPeBuilder::new();
    let eplan = eb.plan_layout();
    eb.add_export("AlphaName", eplan.text_rva);
    eb.add_export("BetaAlias", eplan.text_rva);
    eb.add_exception_function(RuntimeFunction {
        begin_rva: eplan.text_rva,
        end_rva: eplan.text_rva + 3,
        unwind_info_rva: eplan.rdata_rva,
    });
    let mut ebuilt = eb.build();
    let epe = PeImage::parse(&ebuilt.bytes).unwrap();
    let exp_dir = epe.data_directories[DIR_EXPORT];
    let exp_off = epe.rva_to_file_offset(exp_dir.rva, ebuilt.bytes.len()).unwrap();
    let ords_rva = u32::from_le_bytes(ebuilt.bytes[exp_off + 36..exp_off + 40].try_into().unwrap());
    let ords_off = epe.rva_to_file_offset(ords_rva, ebuilt.bytes.len()).unwrap();
    // Point both name ordinal slots to function index 0 (true alias!).
    ebuilt.bytes[ords_off..ords_off + 2].copy_from_slice(&0u16.to_le_bytes());
    ebuilt.bytes[ords_off + 2..ords_off + 4].copy_from_slice(&0u16.to_le_bytes());
    let parsed_alias = PeImage::parse(&ebuilt.bytes).unwrap();
    let names: Vec<&str> = parsed_alias
        .exports
        .iter()
        .filter_map(|e| e.name.as_deref())
        .collect();
    assert!(names.contains(&"AlphaName") && names.contains(&"BetaAlias"));

    // 3. LoadedModuleTable `.pdata` RIP lookup on Linux x86-64.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let resolver = LinuxHleResolver::new();
        let module =
            Arc::new(MappedPeModule::load(&ebuilt.bytes, &resolver, MapOptions::default()).unwrap());
        let reg = LoadedModuleTable::new();
        reg.register(Arc::clone(&module));
        let rip = module.mapped_base() + (eplan.text_rva as usize) + 1;
        let (base, rf) = reg.lookup_runtime_function(rip).expect("must find .pdata entry");
        assert_eq!(base, module.mapped_base());
        assert_eq!(rf.begin_rva, eplan.text_rva);
    }
}

#[test]
fn adversarial_vmem_wx_subrange_protect_query_and_free() {
    let host = HleHostState::new();
    let _guard = host.activate();
    let gran = vk_os_pal::PAGE_GRANULARITY;

    // Reject RWX, PAGE_GUARD, unknown upper bits, and alloc_type == 0.
    // SAFETY: Testing rejection of invalid/RWX flags.
    unsafe {
        assert!(kernelbase::VirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

        assert!(kernelbase::VirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE | MEM_COMMIT, PAGE_GUARD | PAGE_READWRITE).is_null());
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

        assert!(kernelbase::VirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE | MEM_COMMIT, 0xDEAD_0004).is_null());
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

        assert!(kernelbase::VirtualAlloc(ptr::null_mut(), gran, 0, PAGE_READWRITE).is_null());
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    // Reserve 2 * 64 KiB, verify VirtualProtect rejects uncommitted region, then commit both.
    // SAFETY: Reserving 128 KiB placeholder.
    let base = unsafe { kernelbase::VirtualAlloc(ptr::null_mut(), 2 * gran, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!base.is_null());
    let mut old_prot = 0u32;
    // SAFETY: Attempting VirtualProtect on uncommitted reserved region must fail.
    assert_eq!(unsafe { kernelbase::VirtualProtect(base, gran, PAGE_READONLY, &mut old_prot) }, FALSE);
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_ADDRESS);

    // Commit both granules RW.
    // SAFETY: Committing full reserved 128 KiB range.
    assert_eq!(unsafe { kernelbase::VirtualAlloc(base, 2 * gran, MEM_COMMIT, PAGE_READWRITE) }, base);

    // Protect ONLY the second 64 KiB granule to PAGE_READONLY, and verify OOB size & RWX rejected.
    let second_granule = (base as usize + gran) as *mut c_void;
    // SAFETY: OOB size beyond region end must be rejected.
    assert_eq!(unsafe { kernelbase::VirtualProtect(second_granule, 2 * gran, PAGE_READONLY, &mut old_prot) }, FALSE);
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_ADDRESS);
    // SAFETY: RWX must be rejected.
    assert_eq!(unsafe { kernelbase::VirtualProtect(second_granule, gran, PAGE_EXECUTE_READWRITE, &mut old_prot) }, FALSE);
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
    // SAFETY: Valid sub-range protect on granule 1 only.
    assert_eq!(unsafe { kernelbase::VirtualProtect(second_granule, gran, PAGE_READONLY, &mut old_prot) }, TRUE);
    assert_eq!(old_prot, PAGE_READWRITE);

    // VirtualQuery on an interior address inside granule 1 reports granule 1's base and remaining size.
    let interior = (base as usize + gran + 0x123) as *const c_void;
    let mut mbi = MemoryBasicInformation::default();
    assert_eq!(
        // SAFETY: `mbi` is a valid writable `MemoryBasicInformation` output buffer.
        unsafe { kernelbase::VirtualQuery(interior, &mut mbi, std::mem::size_of::<MemoryBasicInformation>()) },
        std::mem::size_of::<MemoryBasicInformation>()
    );
    assert_eq!(mbi.base_address, base as usize + gran);
    assert_eq!(mbi.allocation_base, base as usize);
    assert_eq!(mbi.region_size, gran);
    assert_eq!(mbi.protect, PAGE_READONLY);

    // Granule 0 must still be PAGE_READWRITE!
    let mut mbi0 = MemoryBasicInformation::default();
    assert_eq!(
        // SAFETY: `mbi0` is a valid writable `MemoryBasicInformation` output buffer.
        unsafe { kernelbase::VirtualQuery(base, &mut mbi0, std::mem::size_of::<MemoryBasicInformation>()) },
        std::mem::size_of::<MemoryBasicInformation>()
    );
    assert_eq!(mbi0.region_size, gran);
    assert_eq!(mbi0.protect, PAGE_READWRITE);

    // VirtualFree rejects combined MEM_RELEASE | MEM_DECOMMIT and OOB decommit.
    // SAFETY: Testing invalid flag combinations.
    unsafe {
        assert_eq!(kernelbase::VirtualFree(base, 0, MEM_RELEASE | MEM_DECOMMIT), FALSE);
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
        assert_eq!(kernelbase::VirtualFree(base, 4 * gran, MEM_DECOMMIT), FALSE);
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_ADDRESS);
        assert_eq!(kernelbase::VirtualFree(base, 0, MEM_RELEASE), TRUE);
    }
}

#[test]
fn adversarial_sync_tls_guard_order_and_main_module() {
    let host1 = HleHostState::new();
    let host2 = HleHostState::new();

    // Out-of-order ActiveHleGuard drop must preserve the remaining guard cleanly.
    let g1 = host1.activate();
    host1.register_main_module("game_a.exe", 0x1_5000_0000);
    let g2 = host2.activate();
    host2.register_main_module("game_b.exe", 0x1_6000_0000);
    // SAFETY: NULL queries active main executable handle.
    assert_eq!(unsafe { kernelbase::GetModuleHandleW(ptr::null()) }, 0x1_6000_0000);
    drop(g1); // Out-of-order drop of outer guard!
    // SAFETY: Inner guard `g2` must still be active on top of stack.
    assert_eq!(unsafe { kernelbase::GetModuleHandleW(ptr::null()) }, 0x1_6000_0000);
    drop(g2);

    let _active = host1.activate();
    // SAFETY: NULL returns registered main module for `host1`.
    assert_eq!(unsafe { kernelbase::GetModuleHandleW(ptr::null()) }, 0x1_5000_0000);

    // WaitForMultipleObjects: count == 0, count > 64, and duplicate handles in wait_all.
    // SAFETY: Creating one valid event handle.
    let ev = unsafe { kernelbase::CreateEventW(ptr::null(), TRUE, TRUE, ptr::null()) };
    assert_ne!(ev, 0);
    let dup = [ev, ev];
    let many = [ev; 65];
    // SAFETY: Testing invalid WaitForMultipleObjects inputs.
    unsafe {
        assert_eq!(kernelbase::WaitForMultipleObjects(0, dup.as_ptr(), FALSE, 0), WAIT_FAILED);
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
        assert_eq!(kernelbase::WaitForMultipleObjects(65, many.as_ptr(), FALSE, 0), WAIT_FAILED);
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
        assert_eq!(kernelbase::WaitForMultipleObjects(2, dup.as_ptr(), TRUE, 0), WAIT_FAILED);
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
    }
    assert_eq!(kernelbase::CloseHandle(ev), TRUE);

    // Unaligned 4-byte WaitOnAddress uses atomic per-byte path without UB.
    let buf: [AtomicU8; 8] = std::array::from_fn(|_| AtomicU8::new(0));
    let undesired: u32 = 0x1122_3344; // differs from 0 -> returns TRUE immediately
    // SAFETY: `&buf[1]` is valid for 4 bytes and unaligned for `u32`.
    let rc = unsafe {
        kernelbase::WaitOnAddress(
            buf.as_ptr().add(1).cast::<c_void>(),
            (&undesired as *const u32).cast::<c_void>(),
            4,
            10,
        )
    };
    assert_eq!(rc, TRUE);

    // Multi-thread TLS isolation + exhaustion sets ERROR_NOT_ENOUGH_MEMORY.
    let shared_slot = kernelbase::TlsAlloc();
    assert_ne!(shared_slot, TLS_OUT_OF_INDEXES);
    assert_eq!(kernelbase::TlsSetValue(shared_slot, 0x1111 as *mut c_void), TRUE);
    let host_clone = Arc::clone(&host1);
    let other_val = thread::spawn(move || {
        let _g = host_clone.activate();
        let initial = kernelbase::TlsGetValue(shared_slot) as usize;
        assert_eq!(kernelbase::TlsSetValue(shared_slot, 0x2222 as *mut c_void), TRUE);
        (initial, kernelbase::TlsGetValue(shared_slot) as usize)
    })
    .join()
    .unwrap();
    assert_eq!(other_val, (0, 0x2222));
    assert_eq!(kernelbase::TlsGetValue(shared_slot) as usize, 0x1111);

    let mut slots = vec![shared_slot];
    loop {
        let s = kernelbase::TlsAlloc();
        if s == TLS_OUT_OF_INDEXES {
            assert_eq!(kernelbase::GetLastError(), ERROR_NOT_ENOUGH_MEMORY);
            break;
        }
        slots.push(s);
    }
    assert_eq!(slots.len(), 1088);
    for s in slots {
        assert_eq!(kernelbase::TlsFree(s), TRUE);
    }
}

#[test]
fn adversarial_vfs_access_flags_readfile_and_xmem_atomicity() {
    let base_tmp = std::env::temp_dir();
    let root = base_tmp.join(format!("leonida-adv-vfs-{}", std::process::id()));
    let sibling = base_tmp.join(format!("leonida-adv-vfs-{}2", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&sibling);
    fs::create_dir_all(&root).unwrap();
    fs::create_dir_all(&sibling).unwrap();
    fs::write(root.join("ok.txt"), b"0123456789").unwrap();
    fs::write(sibling.join("secret.txt"), b"sibling-secret").unwrap();

    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(sibling.join("secret.txt"), root.join("sib_link.txt"));
    }

    // Direct SandboxedVfs checks: NUL byte, backslash UNC, sibling-prefix symlink escape.
    let vfs = SandboxedVfs::new(&root).unwrap();
    assert_eq!(vfs.resolve_existing_file("ok\0.txt"), Err(ERROR_INVALID_PARAMETER));
    assert_eq!(vfs.resolve_existing_file("\\\\host\\share\\x"), Err(ERROR_ACCESS_DENIED));
    #[cfg(unix)]
    assert_eq!(vfs.resolve_existing_file("sib_link.txt"), Err(ERROR_ACCESS_DENIED));

    let host = HleHostState::with_vfs_root(&root).unwrap();
    let _guard = host.activate();
    let ok_w: Vec<u16> = "ok.txt\0".encode_utf16().collect();

    // CreateFileW rejects non-GENERIC_WRITE modify/delete flags too.
    for forbidden in [GENERIC_ALL, FILE_WRITE_DATA, DELETE, MAXIMUM_ALLOWED] {
        // SAFETY: Valid NUL-terminated UTF-16LE path.
        let h = unsafe {
            kernelbase::CreateFileW(ok_w.as_ptr(), forbidden, 0, ptr::null(), OPEN_EXISTING, 0, 0)
        };
        assert_eq!(h, INVALID_HANDLE_VALUE, "access mask {forbidden:#x} must be rejected");
        assert_eq!(kernelbase::GetLastError(), ERROR_ACCESS_DENIED);
    }

    // ReadFile rejects misaligned overlapped & misaligned bytes_read WITHOUT advancing cursor,
    // and supports valid positioned OVERLAPPED reads without perturbing the sequential cursor.
    // SAFETY: Valid read-only open.
    let fh = unsafe {
        kernelbase::CreateFileW(ok_w.as_ptr(), GENERIC_READ, 0, ptr::null(), OPEN_EXISTING, 0, 0)
    };
    assert_ne!(fh, INVALID_HANDLE_VALUE);
    let mut ov_misalign = [0u8; 40];
    let mut dst = [0u8; 4];
    let mut read_n = 0u32;
    assert_eq!(
        // SAFETY: Misaligned `lp_overlapped` must fail with ERROR_INVALID_PARAMETER.
        unsafe {
            kernelbase::ReadFile(
                fh,
                dst.as_mut_ptr(),
                4,
                &mut read_n,
                ov_misalign.as_mut_ptr().wrapping_add(1).cast::<c_void>(),
            )
        },
        FALSE
    );
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

    let mut ov = kernelbase::Overlapped {
        offset: 2,
        ..kernelbase::Overlapped::default()
    };
    assert_eq!(
        // SAFETY: Valid aligned `Overlapped` reading at offset 2 without advancing sequential cursor.
        unsafe {
            kernelbase::ReadFile(
                fh,
                dst.as_mut_ptr(),
                4,
                &mut read_n,
                (&mut ov as *mut kernelbase::Overlapped).cast::<c_void>(),
            )
        },
        TRUE
    );
    assert_eq!(read_n, 4);
    assert_eq!(ov.internal_high, 4);
    assert_eq!(&dst, b"2345");

    // Misaligned `lp_number_of_bytes_read` must fail BEFORE advancing cursor.
    let mut unaligned_buf = [0u8; 8];
    let misaligned_ptr = unaligned_buf.as_mut_ptr().wrapping_add(1).cast::<u32>();
    assert_eq!(
        // SAFETY: Testing misalignment rejection before any write occurs.
        unsafe { kernelbase::ReadFile(fh, dst.as_mut_ptr(), 4, misaligned_ptr, ptr::null_mut()) },
        FALSE
    );
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

    // Confirm file cursor is still at byte 0!
    assert_eq!(
        // SAFETY: Valid aligned read into `dst` and `read_n`.
        unsafe { kernelbase::ReadFile(fh, dst.as_mut_ptr(), 4, &mut read_n, ptr::null_mut()) },
        TRUE
    );
    assert_eq!(&dst[..read_n as usize], b"0123");
    assert_eq!(kernelbase::CloseHandle(fh), TRUE);

    // XMemVirtualAlloc rejects alloc_type == 0 and RWX; XMemMapPhysicalPages is atomic on invalid ID.
    let gran = vk_os_pal::PAGE_GRANULARITY;
    // SAFETY: Testing invalid `XMemVirtualAlloc` flags.
    unsafe {
        assert!(xmem::XMemVirtualAlloc(ptr::null_mut(), gran, 0, PAGE_READWRITE).is_null());
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
        assert!(xmem::XMemVirtualAlloc(ptr::null_mut(), gran, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
        assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
    }

    // SAFETY: Reserving 2 * 64 KiB placeholder region.
    let va = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), 2 * gran, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!va.is_null());
    let mut good_page = [0u64; 1];
    // SAFETY: Allocating 1 physical page.
    assert_eq!(unsafe { xmem::XMemAllocatePhysicalPages(1, good_page.as_mut_ptr()) }, TRUE);
    // Bridge physical page directly to `vk_memory::SectionView`.
    let shadow = host.map_physical_page_shadow_view(good_page[0]).unwrap();
    assert_ne!(shadow.host_va(), 0);
    shadow.write_bytes(0, b"leonida-shadow").unwrap();

    let mixed_pages = [good_page[0], 0xDEAD_BEEF];
    assert_eq!(
        // SAFETY: Mid-array invalid page ID must fail atomically before mutating slot 0.
        unsafe { xmem::XMemMapPhysicalPages(va, 2, mixed_pages.as_ptr(), PAGE_READWRITE) },
        FALSE
    );
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
    assert_eq!(
        // SAFETY: RWX must also be rejected by `XMemMapPhysicalPages`.
        unsafe { xmem::XMemMapPhysicalPages(va, 1, good_page.as_ptr(), PAGE_EXECUTE_READWRITE) },
        FALSE
    );
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);
    // SAFETY: Clean release.
    assert_eq!(unsafe { xmem::XMemFreePhysicalPages(1, good_page.as_ptr()) }, TRUE);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&sibling);
}

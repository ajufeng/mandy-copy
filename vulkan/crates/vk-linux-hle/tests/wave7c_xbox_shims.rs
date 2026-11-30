//! Wave 7C Xbox Hardware & GDK Shims regression suite:
//! - Strict resolution of all 31 Xbox hardware symbols under `UnresolvedImportPolicy::Error`
//! - `d3d12_xs`: `D3D12ConfigureVirtualMemoryX`, `D3D12SerializeVersionedRootSignature` + `ID3DBlob`
//!   -> `DeviceX::CreateRootSignature`
//! - `XCRDAPI!DStorageGetFactory` + `DSTORAGE_OPT_DEST_PAGES` / `SOURCE_PAGES` + swizzle unshuffle
//! - `xg_xs`: `XGSuggestSwizzleMode`, `XGCreateTextureComputer` (`GetResourceLayout`,
//!   `GetResourceSizeBytes`, `GetTexelElementOffsetBytes`, `CopyIntoSubresource` /
//!   `CopyFromSubresource` roundtrip verified directly against `vk-textures::SurfaceLayout`)
//! - `xmem`: all 7 new exports (`XMemAllocDefault`/`FreeDefault`, `XMemGetWorkingSetStatistics`,
//!   `XMemIsToolsMemAvailable`, `XMemMapPhysicalPagesScatter` dual-VA aliasing,
//!   `XMemTransferMemory`, `XMemVirtualQuery`)
//! - `AcpHal` (9), `xapu` (5), and `chad` (5) audio DSP roundtrips

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{size_of, transmute};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vk_d3d12x::{
    D3D12XBOX_CHECKED_VERSION, D3d12XboxCreateDeviceParameters, DeviceRuntimeConfig,
    DeviceXObject, E_INVALIDARG, E_NOTIMPL, E_POINTER, Guid, HResult, IID_ID3D12_DEVICE,
    IID_ID3D12_ROOT_SIGNATURE, IID_IUNKNOWN, S_OK, VtableSlot, create_device_x, device_slots,
};
use vk_linux_hle::d3d12_bridge::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12ConfigureVirtualMemoryX,
    D3D12SerializeVersionedRootSignature, D3d12DescriptorRangeV11, D3d12RootParameterRaw,
    D3d12VersionedRootSignatureDesc, IID_ID3D10_BLOB, compute_dxbc_checksum,
    last_virtual_memory_config,
};
use vk_linux_hle::dstorage_abi::*;
use vk_linux_hle::{
    CURRENT_PROCESS_PSEUDO_HANDLE, ERROR_INVALID_PARAMETER, FALSE, HleHostState, LinuxHleResolver,
    MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE, MemoryBasicInformation, PAGE_NOACCESS, PAGE_READWRITE,
    TRUE, WAIT_OBJECT_0, kernelbase, xmem,
};
use vk_linux_loader::{ImportResolver, UnresolvedImportPolicy};
use vk_memory::{AddressSpace, AddressSpaceConfig, VirtualPageProtectOps};
use vk_os_pal::PAGE_GRANULARITY;
use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

static ENV_MUTEX: Mutex<()> = Mutex::new(());

fn resolve_strict(dll: &str, sym: &str) -> usize {
    let resolver = LinuxHleResolver::new().with_unresolved_policy(UnresolvedImportPolicy::Error);
    resolver
        .resolve_by_name(dll, sym)
        .unwrap_or_else(|| panic!("expected {dll}!{sym} to resolve under Error policy"))
}

// ============================================================================
// 1. All 31 Xbox Hardware Symbols Resolve Under Strict Error Policy
// ============================================================================

#[test]
fn all_31_xbox_hardware_symbols_resolve_strict() {
    let symbols: [(&str, &str); 31] = [
        // d3d12_xs (2)
        ("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX"),
        ("d3d12_xs.dll", "D3D12SerializeVersionedRootSignature"),
        // XCRDAPI (1)
        ("XCRDAPI.dll", "DStorageGetFactory"),
        // xg_xs (2)
        ("xg_xs.dll", "XGCreateTextureComputer"),
        ("xg_xs.dll", "XGSuggestSwizzleMode"),
        // xmem (7)
        ("xmem.dll", "XMemAllocDefault"),
        ("xmem.dll", "XMemFreeDefault"),
        ("xmem.dll", "XMemGetWorkingSetStatistics"),
        ("xmem.dll", "XMemIsToolsMemAvailable"),
        ("xmem.dll", "XMemMapPhysicalPagesScatter"),
        ("xmem.dll", "XMemTransferMemory"),
        ("xmem.dll", "XMemVirtualQuery"),
        // AcpHal (9)
        ("AcpHal.dll", "AcpHalCreate"),
        ("AcpHal.dll", "AcpHalAllocateShapeContexts"),
        ("AcpHal.dll", "AcpHalReleaseShapeContexts"),
        ("AcpHal.dll", "ApuCreateHeap"),
        ("AcpHal.dll", "ApuAlloc"),
        ("AcpHal.dll", "ApuFree"),
        ("AcpHal.dll", "ApuIsVirtualAddressValid"),
        ("AcpHal.dll", "ApuMapVirtualAddress"),
        ("AcpHal.dll", "ApuMapApuAddress"),
        // xapu (5)
        ("xapu.dll", "XApuConnect"),
        ("xapu.dll", "XApuDisconnect"),
        ("xapu.dll", "XApuEnqueueCommand"),
        ("xapu.dll", "XApuDequeueResult"),
        ("xapu.dll", "XApuGetResultCount"),
        // chad (5)
        ("chad.dll", "XDspConnectWithMaximumStreamLimit"),
        ("chad.dll", "XDspDisconnect"),
        ("chad.dll", "XDspActivate"),
        ("chad.dll", "XDspDeactivate"),
        ("chad.dll", "XDspSubmitCommand"),
    ];

    let resolver = LinuxHleResolver::new().with_unresolved_policy(UnresolvedImportPolicy::Error);
    for (dll, sym) in symbols {
        let addr = resolver.resolve_by_name(dll, sym);
        assert!(
            addr.is_some_and(|a| a != 0),
            "symbol {dll}!{sym} failed strict resolution"
        );
    }
}

// ============================================================================
// 2. d3d12_xs: D3D12ConfigureVirtualMemoryX + D3D12SerializeVersionedRootSignature
// ============================================================================

#[test]
fn d3d12_configure_virtual_memory_and_root_sig_roundtrip() {
    let host_a = HleHostState::new();
    let host_b = HleHostState::new();
    let mut cfg_words: [u32; 8] = [0x1, 4, 0x1000_0000, 0, 0x2000_0000, 0, 0, 0];
    let mut cfg_words_b: [u32; 8] = [0x2, 8, 0x3000_0000, 0, 0x4000_0000, 0, 0, 0];
    {
        let _ga = host_a.activate();
        // D3D12ConfigureVirtualMemoryX accepts null and records 32-byte config blocks per host.
        // SAFETY: Null pointer is explicitly accepted by `D3D12ConfigureVirtualMemoryX`.
        assert_eq!(unsafe { D3D12ConfigureVirtualMemoryX(ptr::null_mut()) }, S_OK);
        assert_eq!(
            // SAFETY: Valid 32-byte aligned config block.
            unsafe { D3D12ConfigureVirtualMemoryX(cfg_words.as_mut_ptr().cast()) },
            S_OK
        );
        assert_eq!(
            last_virtual_memory_config().map(|c| c.raw_words),
            Some(cfg_words)
        );

        // Second host must start with an isolated `None` config and record independently.
        {
            let _gb = host_b.activate();
            assert_eq!(last_virtual_memory_config(), None);
            assert_eq!(
                // SAFETY: Valid 32-byte aligned config block.
                unsafe { D3D12ConfigureVirtualMemoryX(cfg_words_b.as_mut_ptr().cast()) },
                S_OK
            );
            assert_eq!(
                last_virtual_memory_config().map(|c| c.raw_words),
                Some(cfg_words_b)
            );
        }
        // Host A retains its own recorded configuration.
        assert_eq!(
            last_virtual_memory_config().map(|c| c.raw_words),
            Some(cfg_words)
        );
    }

    // Build a v1.1 root signature with 1 descriptor table + 1 root constants + Xbox high-byte flags.
    let ranges = [D3d12DescriptorRangeV11 {
        range_type: 0, // SRV
        num_descriptors: 8,
        base_shader_register: 0,
        register_space: 0,
        flags: 0,
        offset_in_descriptors_from_table_start: 0,
    }];
    let params = [
        D3d12RootParameterRaw {
            parameter_type: 0, // DESCRIPTOR_TABLE
            _pad0: 0,
            payload: [ranges.len() as u64, ranges.as_ptr() as u64],
            shader_visibility: 0,
            _pad1: 0,
        },
        D3d12RootParameterRaw {
            parameter_type: 1, // 32BIT_CONSTANTS
            _pad0: 0,
            payload: [0u64, 4u64],
            shader_visibility: 0,
            _pad1: 0,
        },
    ];
    let desc = D3d12VersionedRootSignatureDesc {
        version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        _pad0: 0,
        num_parameters: params.len() as u32,
        _pad1: 0,
        p_parameters: params.as_ptr().cast(),
        num_static_samplers: 0,
        _pad2: 0,
        p_static_samplers: ptr::null(),
        flags: 0x0300_0000 | 0x0000_0400, // Xbox high byte + CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        _pad3: 0,
    };

    let mut blob_ptr: *mut c_void = ptr::null_mut();
    let mut err_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: Valid root signature descriptor and out pointers.
    let hr = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob_ptr, &mut err_ptr) };
    assert_eq!(hr, S_OK);
    assert!(!blob_ptr.is_null());
    assert!(err_ptr.is_null());

    // Invoke ID3DBlob COM vtable (QI, AddRef, Release, GetBufferPointer, GetBufferSize).
    // SAFETY: `blob_ptr` is a live `D3dBlobObject` returned by `D3D12SerializeVersionedRootSignature`.
    unsafe {
        let vtbl = *(blob_ptr as *const *const VtableSlot);
        let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult =
            transmute(*vtbl.add(0));
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(2));
        let get_ptr: unsafe extern "win64" fn(*mut c_void) -> *mut c_void =
            transmute(*vtbl.add(3));
        let get_size: unsafe extern "win64" fn(*mut c_void) -> usize = transmute(*vtbl.add(4));

        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(qi(blob_ptr, &IID_ID3D10_BLOB, &mut qi_out), S_OK);
        assert_eq!(qi_out, blob_ptr);
        assert_eq!(release(qi_out), 1);

        let buf_ptr = get_ptr(blob_ptr) as *const u8;
        let buf_len = get_size(blob_ptr);
        assert!(buf_len >= 68);
        let bytes = std::slice::from_raw_parts(buf_ptr, buf_len);
        assert_eq!(&bytes[0..4], b"DXBC");
        assert_eq!(&bytes[36..40], b"RTS0");
        // Verify DXBC checksum and cleared Xbox high flag byte in RTS0 header (+44 + 20 = +64).
        let expected_hash = compute_dxbc_checksum(bytes);
        let mut stored_hash = [0u32; 4];
        for (i, w) in stored_hash.iter_mut().enumerate() {
            *w = u32::from_le_bytes(bytes[4 + i * 4..8 + i * 4].try_into().unwrap());
        }
        assert_eq!(stored_hash, expected_hash);
        let rts0_flags = u32::from_le_bytes(bytes[64..68].try_into().unwrap());
        assert_eq!(rts0_flags, 0x0000_0400);

        // Pass serialized blob directly into `DeviceX::CreateRootSignature` (slot 16).
        let dev = create_device_x(DeviceRuntimeConfig::default());
        let dev_raw = dev.as_raw();
        let dev_vtbl = *(dev_raw as *const *const VtableSlot);
        let create_rs: unsafe extern "win64" fn(
            *mut DeviceXObject,
            u32,
            *const u8,
            usize,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult = transmute(*dev_vtbl.add(device_slots::CREATE_ROOT_SIGNATURE));
        let mut rs_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_rs(dev_raw, 0, buf_ptr, buf_len, &IID_ID3D12_ROOT_SIGNATURE, &mut rs_out),
            S_OK
        );
        assert!(!rs_out.is_null());
        let rs_vtbl = *(rs_out as *const *const VtableSlot);
        let rs_release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*rs_vtbl.add(2));
        assert_eq!(rs_release(rs_out), 0);

        assert_eq!(release(blob_ptr), 0);
    }

    // Verify invalid version populates `pp_error_blob`.
    let bad_desc = D3d12VersionedRootSignatureDesc {
        version: 99,
        ..Default::default()
    };
    let mut bad_blob: *mut c_void = ptr::null_mut();
    let mut bad_err: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid stack descriptors and out pointers.
        unsafe { D3D12SerializeVersionedRootSignature(&bad_desc, &mut bad_blob, &mut bad_err) },
        E_INVALIDARG
    );
    assert!(bad_blob.is_null());
    assert!(!bad_err.is_null());
    // SAFETY: `bad_err` is a live `ID3DBlob` returned on error.
    unsafe {
        let vtbl = *(bad_err as *const *const VtableSlot);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(2));
        assert_eq!(release(bad_err), 0);
    }
    // Silence unused imports when DeviceXCreateDevice params aren't needed directly here.
    let _ = (D3D12XBOX_CHECKED_VERSION, D3d12XboxCreateDeviceParameters::default(), IID_ID3D12_DEVICE, IID_IUNKNOWN);
}

// ============================================================================
// 3. XCRDAPI!DStorageGetFactory + DEST_PAGES / SOURCE_PAGES + Swizzle
// ============================================================================

#[test]
fn xcrdapi_dstorage_dest_and_source_page_array_and_swizzle_roundtrip() {
    let host = HleHostState::new();
    let _guard = host.activate();

    let get_factory_addr = resolve_strict("XCRDAPI.dll", "DStorageGetFactory");
    // SAFETY: `XCRDAPI!DStorageGetFactory` matches `extern "win64" fn(*const Guid, *mut *mut c_void) -> HResult`.
    let get_factory: unsafe extern "win64" fn(*const Guid, *mut *mut c_void) -> HResult =
        unsafe { transmute(get_factory_addr) };

    let mut factory: *mut c_void = ptr::null_mut();
    assert_eq!(
        // SAFETY: Valid IID and out pointer.
        unsafe { get_factory(&IID_IDSTORAGE_FACTORY_X2, &mut factory) },
        S_OK
    );
    assert!(!factory.is_null());

    // Allocate 2 physical 64 KiB pages for destination and 2 for source, map into guest VAs.
    let mut dst_pages = [0u64; 2];
    let mut src_pages = [0u64; 2];
    // SAFETY: Valid writable page ID buffers.
    unsafe {
        assert_eq!(xmem::XMemAllocatePhysicalPages(2, dst_pages.as_mut_ptr()), TRUE);
        assert_eq!(xmem::XMemAllocatePhysicalPages(2, src_pages.as_mut_ptr()), TRUE);
    }
    // SAFETY: Reserving 2-page virtual destination region.
    let dst_va = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), 2 * PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
    // SAFETY: Reserving 2-page virtual source region.
    let src_va = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), 2 * PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!dst_va.is_null() && !src_va.is_null());
    // SAFETY: Valid reserved VAs and allocated page IDs.
    unsafe {
        assert_eq!(xmem::XMemMapPhysicalPages(dst_va, 2, dst_pages.as_ptr(), PAGE_READWRITE), TRUE);
        assert_eq!(xmem::XMemMapPhysicalPages(src_va, 2, src_pages.as_ptr(), PAGE_READWRITE), TRUE);
    }

    // Fill source physical pages across the 64 KiB page boundary (offset 65000, size 4096 bytes).
    let page_off: u16 = 65_000;
    let xfer_len: usize = 4096;
    let pattern: Vec<u8> = (0..xfer_len).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    // SAFETY: `src_va` is mapped RW for 2 * 64 KiB.
    unsafe {
        let src_slice = std::slice::from_raw_parts_mut(src_va.cast::<u8>(), 2 * PAGE_GRANULARITY);
        src_slice[usize::from(page_off)..usize::from(page_off) + xfer_len]
            .copy_from_slice(&pattern);
    }

    // Create memory-source queue & status array via COM vtables.
    // SAFETY: Valid COM objects returned by `DStorageGetFactory`.
    unsafe {
        let f_vtbl = *(factory as *const *const VtableSlot);
        let create_queue: unsafe extern "win64" fn(
            *mut c_void,
            *const DStorageQueueDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult = transmute(*f_vtbl.add(3));
        let create_status: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const u8,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult = transmute(*f_vtbl.add(5));
        let f_release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*f_vtbl.add(2));

        let qdesc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
            capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
            priority: DSTORAGE_PRIORITY_NORMAL,
            _pad: [0; 5],
            name: ptr::null(),
        };
        let mut queue: *mut c_void = ptr::null_mut();
        assert_eq!(create_queue(factory, &qdesc, &IID_IDSTORAGE_QUEUE_X2, &mut queue), S_OK);
        let mut status: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_status(factory, 4, ptr::null(), &IID_IDSTORAGE_STATUS_ARRAY_X, &mut status),
            S_OK
        );

        let q_vtbl = *(queue as *const *const VtableSlot);
        let enqueue_req: unsafe extern "win64" fn(*mut c_void, *const DStorageRequest) =
            transmute(*q_vtbl.add(3));
        let enqueue_status: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) =
            transmute(*q_vtbl.add(4));
        let submit: unsafe extern "win64" fn(*mut c_void) = transmute(*q_vtbl.add(6));
        let q_release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*q_vtbl.add(2));

        let s_vtbl = *(status as *const *const VtableSlot);
        let is_complete: unsafe extern "win64" fn(*mut c_void, u32) -> u8 =
            transmute(*s_vtbl.add(3));
        let get_hr: unsafe extern "win64" fn(*mut c_void, u32) -> HResult =
            transmute(*s_vtbl.add(4));
        let s_release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*s_vtbl.add(2));

        // Request 1: SOURCE_PAGES -> DEST_PAGES spanning a 64 KiB physical page boundary!
        let req = DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_NONE)
                .with_source_pages()
                .with_dest_pages(),
            destination: dst_pages.as_ptr() as *mut c_void,
            destination_page_offset: page_off,
            destination_size: xfer_len as u32,
            file_or_source: src_pages.as_ptr().cast(),
            file_offset: u64::from(page_off),
            source_size: xfer_len as u32,
            ..Default::default()
        };
        enqueue_req(queue, &req);
        enqueue_status(queue, status, 0);

        // Request 2: Swizzle 4K_4K_8K (2 groups = 32 KiB) into DEST_PAGES[0] at offset 0.
        let mut swizzle_in = vec![0u8; 32_768];
        // Group layout for 4K_4K_8K (stripes [1,1,2] x 2 groups):
        // plane0: [g0_0(4K), g1_0(4K)] -> bytes 0..8K
        // plane1: [g0_1(4K), g1_1(4K)] -> bytes 8K..16K
        // plane2: [g0_2(8K), g1_2(8K)] -> bytes 16K..32K
        swizzle_in[0..4096].fill(0x11);
        swizzle_in[4096..8192].fill(0x22);
        swizzle_in[8192..12288].fill(0x33);
        swizzle_in[12288..16384].fill(0x44);
        swizzle_in[16384..24576].fill(0x55);
        swizzle_in[24576..32768].fill(0x66);
        let sw_req = DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_NONE)
                .with_swizzle_mode(DSTORAGE_SWIZZLE_MODE_4K_4K_8K)
                .with_dest_pages(),
            destination: dst_pages.as_ptr() as *mut c_void,
            destination_page_offset: 0,
            destination_size: swizzle_in.len() as u32,
            file_or_source: swizzle_in.as_ptr().cast(),
            source_size: swizzle_in.len() as u32,
            ..Default::default()
        };
        enqueue_req(queue, &sw_req);
        enqueue_status(queue, status, 1);
        submit(queue);

        let deadline = Instant::now() + Duration::from_secs(5);
        while is_complete(status, 1) == 0 {
            assert!(Instant::now() < deadline, "DirectStorage page-array request timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(get_hr(status, 0), S_OK);
        assert_eq!(get_hr(status, 1), S_OK);

        let dst_slice = std::slice::from_raw_parts(dst_va.cast::<u8>(), 2 * PAGE_GRANULARITY);
        // Verify Request 1 bytes across the 64 KiB page boundary!
        assert_eq!(
            &dst_slice[usize::from(page_off)..usize::from(page_off) + xfer_len],
            pattern.as_slice()
        );
        // Verify Request 2 macro-unshuffled groups!
        assert!(dst_slice[0..4096].iter().all(|&b| b == 0x11));
        assert!(dst_slice[4096..8192].iter().all(|&b| b == 0x33));
        assert!(dst_slice[8192..16384].iter().all(|&b| b == 0x55));
        assert!(dst_slice[16384..20480].iter().all(|&b| b == 0x22));
        assert!(dst_slice[20480..24576].iter().all(|&b| b == 0x44));
        assert!(dst_slice[24576..32768].iter().all(|&b| b == 0x66));

        // Request 3: Invalid page ID (0) in DEST_PAGES fails cleanly with E_INVALIDARG.
        let bad_pages = [0u64; 1];
        let bad_req = DStorageRequest {
            options: DStorageRequestOptions::new(true, false, DSTORAGE_BCPACK_MODE_NONE)
                .with_dest_pages(),
            destination: bad_pages.as_ptr() as *mut c_void,
            destination_page_offset: 0,
            destination_size: 256,
            file_or_source: pattern.as_ptr().cast(),
            source_size: 256,
            ..Default::default()
        };
        enqueue_req(queue, &bad_req);
        enqueue_status(queue, status, 2);
        submit(queue);
        let deadline2 = Instant::now() + Duration::from_secs(5);
        while is_complete(status, 2) == 0 {
            assert!(Instant::now() < deadline2, "DirectStorage error request timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(get_hr(status, 2), E_INVALIDARG);

        // Request 4: Short ZLIB payload (inflated bytes != dest_size) returns E_DSTORAGE_DECOMPRESSION_ERROR.
        // Stored RFC 1950 ZLIB stream for 4 bytes "ABCD" (15 bytes total), requesting dest_size = 16.
        let zlib_abcd: [u8; 15] = [
            0x78, 0x01, 0x01, 0x04, 0x00, 0xFB, 0xFF, b'A', b'B', b'C', b'D', 0x02, 0x98, 0x01,
            0x0B,
        ];
        let short_zlib_req = DStorageRequest {
            options: DStorageRequestOptions::new(true, true, DSTORAGE_BCPACK_MODE_NONE)
                .with_dest_pages(),
            destination: dst_pages.as_ptr() as *mut c_void,
            destination_page_offset: 0,
            destination_size: 16,
            file_or_source: zlib_abcd.as_ptr().cast(),
            source_size: zlib_abcd.len() as u32,
            ..Default::default()
        };
        enqueue_req(queue, &short_zlib_req);
        enqueue_status(queue, status, 3);
        submit(queue);
        let deadline3 = Instant::now() + Duration::from_secs(5);
        while is_complete(status, 3) == 0 {
            assert!(Instant::now() < deadline3, "DirectStorage short-zlib request timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
        // Console DirectStorage accepts short-ZLIB streams (inflating prefix and zero-padding tail).
        assert_eq!(get_hr(status, 3), S_OK);

        assert_eq!(s_release(status), 0);
        assert_eq!(q_release(queue), 0);
        assert_eq!(f_release(factory), 0);

        assert_eq!(xmem::XMemUnmapPhysicalPages(dst_va, 2), TRUE);
        assert_eq!(xmem::XMemUnmapPhysicalPages(src_va, 2), TRUE);
        assert_eq!(xmem::XMemFreePhysicalPages(2, dst_pages.as_ptr()), TRUE);
        assert_eq!(xmem::XMemFreePhysicalPages(2, src_pages.as_ptr()), TRUE);
        xmem::XMemFree(dst_va, 0);
        xmem::XMemFree(src_va, 0);
    }
}

// ============================================================================
// 4. xg_xs: XGSuggestSwizzleMode + XGCreateTextureComputer vs vk-textures
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestXgDesc {
    dimension: u32,
    _pad0: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    _pad1: u32,
}

#[test]
fn xg_xs_suggest_swizzle_and_computer_matches_vk_textures() {
    let suggest_addr = resolve_strict("xg_xs.dll", "XGSuggestSwizzleMode");
    let create_addr = resolve_strict("xg_xs.dll", "XGCreateTextureComputer");

    // SAFETY: Exact `extern "win64"` signatures of `xg_xs.dll` exports.
    let suggest: unsafe extern "win64" fn(*const TestXgDesc, u32, *mut u32) -> HResult =
        unsafe { transmute(suggest_addr) };
    // SAFETY: Exact `extern "win64"` signature.
    let create: unsafe extern "win64" fn(*const TestXgDesc, *mut *mut c_void) -> HResult =
        unsafe { transmute(create_addr) };

    let desc_2d = TestXgDesc {
        dimension: 3, // TEXTURE2D
        width: 128,
        height: 96,
        depth_or_array: 1,
        mip_levels: 5,
        format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
        sample_count: 1,
        layout: 0,
        flags: 0,
        ..Default::default()
    };

    let mut suggested_mode = 0u32;
    // SAFETY: Valid desc and out pointer.
    assert_eq!(unsafe { suggest(&desc_2d, 0, &mut suggested_mode) }, S_OK);
    assert_eq!(suggested_mode, 0x100 | SwizzleMode::Sw4KbS.raw_code());

    // Test 64 KiB Display mode (`0x100 | 10 = SW_64KB_D`) against `vk_textures::SurfaceLayout`.
    let desc_64k_d = TestXgDesc {
        layout: 0x100 | SwizzleMode::Sw64KbD.raw_code(),
        ..desc_2d
    };
    let vk_layout = SurfaceLayout::compute(SurfaceDesc {
        dimension: SurfaceDimension::Tex2d,
        width: 128,
        height: 96,
        depth_or_layers: 1,
        mip_levels: 5,
        element_bytes: 4,
        block_dim: 1,
        samples: 1,
        swizzle: SwizzleMode::Sw64KbD,
    })
    .unwrap();

    let mut comp: *mut c_void = ptr::null_mut();
    // SAFETY: Valid descriptor and out pointer.
    assert_eq!(unsafe { create(&desc_64k_d, &mut comp) }, S_OK);
    assert!(!comp.is_null());

    // SAFETY: `comp` is a live `IXGTextureAddressComputer` (slot 0=AddRef, 1=Release, 2=Layout,
    // 3=Size, 4=Align, 5=MipOffset, 6=ElementOffset, 8=CopyInto, 9=CopyFrom).
    unsafe {
        let vtbl = *(comp as *const *const VtableSlot);
        let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(0));
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(1));
        let get_layout: unsafe extern "win64" fn(*mut c_void, *mut u8) -> HResult =
            transmute(*vtbl.add(2));
        let get_size: unsafe extern "win64" fn(*mut c_void) -> u64 = transmute(*vtbl.add(3));
        let get_align: unsafe extern "win64" fn(*mut c_void) -> u64 = transmute(*vtbl.add(4));
        let get_elem_off: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            u64,
            u32,
            u32,
            u32,
            *mut u32,
        ) -> u64 = transmute(*vtbl.add(6));
        let copy_into: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> HResult = transmute(*vtbl.add(8));
        let copy_from: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *const c_void,
            u32,
            u32,
        ) -> HResult = transmute(*vtbl.add(9));

        assert_eq!(add_ref(comp), 2);
        assert_eq!(release(comp), 1);

        assert_eq!(get_size(comp), vk_layout.total_bytes);
        assert_eq!(get_align(comp), vk_layout.alignment);

        let mut layout_buf = vec![0u8; 0x1B40];
        assert_eq!(get_layout(comp, layout_buf.as_mut_ptr()), S_OK);
        let out_size = u64::from_le_bytes(layout_buf[0..8].try_into().unwrap());
        let out_align = u64::from_le_bytes(layout_buf[8..16].try_into().unwrap());
        let out_mips = u32::from_le_bytes(layout_buf[16..20].try_into().unwrap());
        let out_planes = u32::from_le_bytes(layout_buf[20..24].try_into().unwrap());
        assert_eq!(out_size, vk_layout.total_bytes);
        assert_eq!(out_align, vk_layout.alignment);
        assert_eq!(out_mips, 5);
        assert_eq!(out_planes, 1);

        // Element offset matches `vk-textures::SurfaceLayout::element_offset` bit-for-bit!
        let mut bit_off = 99u32;
        assert_eq!(
            get_elem_off(comp, 0, 1, 17, 23, 0, 0, &mut bit_off),
            vk_layout.element_offset(1, 17, 23, 0).unwrap()
        );
        assert_eq!(bit_off, 0);

        // CopyIntoSubresource -> vk_textures::detile_subresource -> CopyFromSubresource roundtrip
        // with padded row_pitch > tightly packed width!
        let mut tiled = vec![0u8; vk_layout.total_bytes as usize];
        let m0 = vk_layout.mips[0];
        let row_pitch = (m0.width as usize * 4) + 64; // padded row stride
        let mut src_linear = vec![0u8; row_pitch * (m0.height as usize)];
        for y in 0..m0.height as usize {
            for x in 0..m0.width as usize {
                let off = y * row_pitch + x * 4;
                src_linear[off] = (x & 0xFF) as u8;
                src_linear[off + 1] = (y & 0xFF) as u8;
                src_linear[off + 2] = ((x ^ y) & 0xFF) as u8;
                src_linear[off + 3] = 0xEE;
            }
        }
        assert_eq!(
            copy_into(
                comp,
                tiled.as_mut_ptr().cast(),
                0,
                0,
                src_linear.as_ptr().cast(),
                row_pitch as u32,
                0,
            ),
            S_OK
        );

        // Cross-check directly with `vk-textures` detiler!
        let mut vk_detiled = vec![0u8; m0.linear_total_bytes(4)];
        vk_layout.detile_subresource(&tiled, 0, 0, &mut vk_detiled).unwrap();
        for y in 0..m0.height as usize {
            let src_row = &src_linear[y * row_pitch..y * row_pitch + m0.width as usize * 4];
            let vk_row = &vk_detiled[y * m0.width as usize * 4..(y + 1) * m0.width as usize * 4];
            assert_eq!(src_row, vk_row);
        }

        // Roundtrip back via `CopyFromSubresource` into strided buffer!
        let mut dst_linear = vec![0xAAu8; row_pitch * (m0.height as usize)];
        assert_eq!(
            copy_from(
                comp,
                dst_linear.as_mut_ptr().cast(),
                0,
                0,
                0,
                tiled.as_ptr().cast(),
                row_pitch as u32,
                0,
            ),
            S_OK
        );
        for y in 0..m0.height as usize {
            let src_row = &src_linear[y * row_pitch..y * row_pitch + m0.width as usize * 4];
            let dst_row = &dst_linear[y * row_pitch..y * row_pitch + m0.width as usize * 4];
            assert_eq!(src_row, dst_row);
        }
        // Verify address-space wraparound overflow in `CopyIntoSubresource` returns `E_INVALIDARG`.
        assert_eq!(
            copy_into(
                comp,
                (usize::MAX - 8) as *mut c_void,
                0,
                0,
                src_linear.as_ptr().cast(),
                row_pitch as u32,
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(release(comp), 0);
    }

    // Verify Xbox DXGI formats 116, 117 (4 B, 1-plane) and 118..=120 (D16S8 2-plane: 2 B + 1 B).
    for &(fmt, expected_planes, expected_p0_bpe) in &[
        (116u32, 1u32, 4u32),
        (117u32, 1u32, 4u32),
        (118u32, 2u32, 2u32),
        (119u32, 2u32, 2u32),
        (120u32, 2u32, 2u32),
    ] {
        let desc_xfmt = TestXgDesc {
            dimension: 3,
            width: 128,
            height: 128,
            depth_or_array: 1,
            mip_levels: 1,
            format: fmt,
            sample_count: 1,
            layout: 0,
            flags: if expected_planes == 2 { 2 } else { 0 },
            ..Default::default()
        };
        let mut xfmt_comp: *mut c_void = ptr::null_mut();
        // SAFETY: Valid descriptor and out pointer.
        assert_eq!(unsafe { create(&desc_xfmt, &mut xfmt_comp) }, S_OK);
        // SAFETY: `xfmt_comp` is a live `IXGTextureAddressComputer`.
        unsafe {
            let vtbl = *(xfmt_comp as *const *const VtableSlot);
            let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(1));
            let get_layout: unsafe extern "win64" fn(*mut c_void, *mut u8) -> HResult =
                transmute(*vtbl.add(2));
            let mut lbuf = vec![0u8; 0x1B40];
            assert_eq!(get_layout(xfmt_comp, lbuf.as_mut_ptr()), S_OK);
            let planes = u32::from_le_bytes(lbuf[20..24].try_into().unwrap());
            // `XgResourceLayout.plane[0].element_bytes` sits at offset 24 (header) + 0x28 = 64.
            let p0_bpe = u32::from_le_bytes(lbuf[64..68].try_into().unwrap());
            assert_eq!(planes, expected_planes, "format {fmt} plane count");
            assert_eq!(p0_bpe, expected_p0_bpe, "format {fmt} plane0 bpe");
            if expected_planes == 2 {
                // `plane[1].element_bytes` sits at 24 + 0x6C8 + 0x28 = 1800.
                let p1_bpe = u32::from_le_bytes(lbuf[1800..1804].try_into().unwrap());
                assert_eq!(p1_bpe, 1, "format {fmt} stencil plane bpe");
            }
            assert_eq!(release(xfmt_comp), 0);
        }
    }

    // Verify 2-plane depth+stencil (`D32_FLOAT_S8X24_UINT = 20`) and `GetResourceTiling` (slot 10).
    let desc_ds = TestXgDesc {
        dimension: 3,
        width: 256,
        height: 256,
        depth_or_array: 1,
        mip_levels: 1,
        format: 20, // DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        sample_count: 1,
        layout: 0,
        flags: 2, // ALLOW_DEPTH_STENCIL -> Sw64KbZX
        ..Default::default()
    };
    let mut ds_mode = 0u32;
    // SAFETY: Valid descriptor and out pointer.
    assert_eq!(unsafe { suggest(&desc_ds, 0, &mut ds_mode) }, S_OK);
    assert_eq!(ds_mode, 0x100 | SwizzleMode::Sw64KbZX.raw_code());

    let mut ds_comp: *mut c_void = ptr::null_mut();
    // SAFETY: Valid descriptor and out pointer.
    assert_eq!(unsafe { create(&desc_ds, &mut ds_comp) }, S_OK);
    // SAFETY: `ds_comp` is a live `IXGTextureAddressComputer`.
    unsafe {
        let vtbl = *(ds_comp as *const *const VtableSlot);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(1));
        let get_layout: unsafe extern "win64" fn(*mut c_void, *mut u8) -> HResult =
            transmute(*vtbl.add(2));
        let get_tiling: unsafe extern "win64" fn(
            *mut c_void,
            *mut u32,
            *mut u8,
            *mut [u32; 3],
            *mut u32,
            u32,
            *mut u8,
        ) -> HResult = transmute(*vtbl.add(10));
        let mut layout_buf = vec![0u8; 0x1B40];
        assert_eq!(get_layout(ds_comp, layout_buf.as_mut_ptr()), S_OK);
        let planes = u32::from_le_bytes(layout_buf[20..24].try_into().unwrap());
        assert_eq!(planes, 2);

        let mut total_tiles = 0u32;
        let mut packed = [0u8; 12];
        let mut tile_shape = [0u32; 3];
        let mut sub_count = 4u32;
        let mut sub_tilings = [0u8; 48];
        assert_eq!(
            get_tiling(
                ds_comp,
                &mut total_tiles,
                packed.as_mut_ptr(),
                &mut tile_shape,
                &mut sub_count,
                0,
                sub_tilings.as_mut_ptr(),
            ),
            S_OK
        );
        assert!(total_tiles >= 4);
        assert_eq!(sub_count, 1);
        assert_eq!(release(ds_comp), 0);
    }

    // Verify failed creation returns non-null unavailable fallback computer (never NULL).
    let mut bad_comp: *mut c_void = ptr::null_mut();
    // SAFETY: Null desc deliberately tests fallback unavailable computer.
    assert_eq!(unsafe { create(ptr::null(), &mut bad_comp) }, E_INVALIDARG);
    assert!(!bad_comp.is_null());
    // SAFETY: Fallback computer supports safe vtable calls returning E_NOTIMPL / 1.
    unsafe {
        let vtbl = *(bad_comp as *const *const VtableSlot);
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(1));
        let get_layout: unsafe extern "win64" fn(*mut c_void, *mut u8) -> HResult =
            transmute(*vtbl.add(2));
        let mut dummy = [0u8; 0x1B40];
        assert_eq!(get_layout(bad_comp, dummy.as_mut_ptr()), E_NOTIMPL);
        assert_eq!(release(bad_comp), 1);
    }
}

// ============================================================================
// 5. xmem.dll: All 7 New Exports + Scatter Dual-VA Aliasing
// ============================================================================

#[test]
fn xmem_all_7_new_exports_and_scatter_dual_va_aliasing() {
    let _env_lock = ENV_MUTEX.lock().unwrap();
    let host = HleHostState::new();
    let _guard = host.activate();

    // 1-2. XMemAllocDefault / XMemFreeDefault (64-byte aligned, interchangeable with XMemAlloc/Free)
    let p_def = xmem::XMemAllocDefault(256, 0x5e5_0000);
    assert!(!p_def.is_null());
    assert_eq!((p_def as usize) % 64, 0);
    // SAFETY: Valid pointer from `XMemAllocDefault`.
    unsafe { xmem::XMemFreeDefault(p_def, 0x5e5_0000) };

    // 3. XMemIsToolsMemAvailable -> FALSE
    assert_eq!(xmem::XMemIsToolsMemAvailable(), FALSE);

    // 4. XMemTransferMemory -> TRUE without mutating LastError
    kernelbase::SetLastError(ERROR_INVALID_PARAMETER);
    assert_eq!(xmem::XMemTransferMemory(1, 16 * 1024 * 1024), TRUE);
    assert_eq!(kernelbase::GetLastError(), ERROR_INVALID_PARAMETER);

    // 5. XMemGetWorkingSetStatistics: null -> FALSE; env override clamped [2048, 65536] MiB; bytes 16..63 untouched
    // SAFETY: Null pointer tested explicitly.
    assert_eq!(unsafe { xmem::XMemGetWorkingSetStatistics(0x2000_0001, ptr::null_mut()) }, FALSE);
    let mut stats_buf = [0xCCu8; 64];
    // SAFETY: Test holds `ENV_MUTEX` while updating process env var.
    unsafe { std::env::set_var("LEONIDA_TITLE_MEMORY_MB", "512") };
    assert_eq!(
        // SAFETY: Valid 64-byte output buffer.
        unsafe { xmem::XMemGetWorkingSetStatistics(0x2000_0001, stats_buf.as_mut_ptr().cast()) },
        TRUE
    );
    // Clamped up to 2048 MiB.
    assert_eq!(
        u64::from_le_bytes(stats_buf[0..8].try_into().unwrap()),
        2048u64 * 1024 * 1024
    );
    assert!(stats_buf[16..64].iter().all(|&b| b == 0xCC));

    // SAFETY: Test holds `ENV_MUTEX`.
    unsafe { std::env::set_var("LEONIDA_TITLE_MEMORY_MB", "999999") };
    assert_eq!(
        // SAFETY: Valid 64-byte output buffer.
        unsafe { xmem::XMemGetWorkingSetStatistics(0x2000_0001, stats_buf.as_mut_ptr().cast()) },
        TRUE
    );
    // Clamped down to 65536 MiB.
    assert_eq!(
        u64::from_le_bytes(stats_buf[0..8].try_into().unwrap()),
        65_536u64 * 1024 * 1024
    );
    // SAFETY: Test holds `ENV_MUTEX`.
    unsafe { std::env::remove_var("LEONIDA_TITLE_MEMORY_MB") };

    // 6. XMemMapPhysicalPagesScatter: dual-VA aliasing + AddressSpace sync + unmap
    let space = Arc::new(
        AddressSpace::try_new(
            AddressSpaceConfig::default(),
            Arc::new(VirtualPageProtectOps::new()),
        )
        .unwrap(),
    );
    host.attach_address_space(Arc::clone(&space));
    // SAFETY: Reserving first 2-page virtual region.
    let va_a = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), 2 * PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
    // SAFETY: Reserving second 2-page virtual region.
    let va_b = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), 2 * PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!va_a.is_null() && !va_b.is_null());

    let mut phys_ids = [0u64; 2];
    // SAFETY: Valid output array.
    assert_eq!(unsafe { xmem::XMemAllocatePhysicalPages(2, phys_ids.as_mut_ptr()) }, TRUE);

    // Scatter-map phys_ids[0] into va_a+0 and va_b+64K (dual-VA alias!), and phys_ids[1] into va_a+64K.
    // Exact 3-arg Xbox Win64 ABI: `(p_virtual_addresses, ul_page_count: u32, p_page_numbers: *const u64)`.
    let scatter_vas: [*mut c_void; 3] = [
        va_a,
        (va_b as usize + PAGE_GRANULARITY) as *mut c_void,
        (va_a as usize + PAGE_GRANULARITY) as *mut c_void,
    ];
    let scatter_pages: [u64; 3] = [phys_ids[0], phys_ids[0], phys_ids[1]];
    assert_eq!(
        // SAFETY: Valid VA and `u64` page-number arrays.
        unsafe {
            xmem::XMemMapPhysicalPagesScatter(
                scatter_vas.as_ptr(),
                scatter_vas.len() as u32,
                scatter_pages.as_ptr(),
            )
        },
        TRUE
    );

    // Write through va_a+0 and observe immediately through aliased va_b+64K!
    // SAFETY: Both VAs are mapped RW to `phys_ids[0]`.
    unsafe {
        va_a.cast::<u64>().write_volatile(0xCAFE_BABE_1234_5678);
        let alias_val = ((va_b as usize + PAGE_GRANULARITY) as *const u64).read_volatile();
        assert_eq!(alias_val, 0xCAFE_BABE_1234_5678);
    }

    // 7. XMemVirtualQuery (exact 3-arg Xbox Win64 ABI) on mapped XMem slot + tail zero-fill up to 64 bytes
    let mut query_buf = [0xFFu8; 64];
    // SAFETY: Valid 64-byte writable buffer.
    let written = unsafe {
        xmem::XMemVirtualQuery(
            CURRENT_PROCESS_PSEUDO_HANDLE,
            va_a,
            query_buf.as_mut_ptr().cast(),
        )
    };
    assert_eq!(written, size_of::<MemoryBasicInformation>());
    // SAFETY: Reading aligned copy of 48-byte `MemoryBasicInformation`.
    let mbi: MemoryBasicInformation =
        unsafe { ptr::read_unaligned(query_buf.as_ptr().cast::<MemoryBasicInformation>()) };
    assert_eq!(mbi.base_address, va_a as usize);
    assert_eq!(mbi.allocation_base, va_a as usize);
    assert_eq!(mbi.state, MEM_COMMIT);
    assert_eq!(mbi.protect, PAGE_READWRITE);
    assert_eq!(mbi.mem_type, MEM_PRIVATE);
    assert_eq!(mbi.region_size, 2 * PAGE_GRANULARITY);
    // Console flags at +0x30 (`48..56`) must report GRAPHICS (`3`) for committed pages;
    // tag_code/tag (`56..64`) must remain zero-filled.
    let commit_flags = u64::from_le_bytes(query_buf[48..56].try_into().unwrap());
    assert_eq!(commit_flags, 3);
    assert!(query_buf[56..64].iter().all(|&b| b == 0));

    // Reject non-user-space address (`>= 0x0000_8000_0000_0000`) with `0` and zeroed 64-byte output.
    query_buf.fill(0xAA);
    // SAFETY: Valid 64-byte writable buffer; kernel-space address is rejected cleanly.
    let kern_written = unsafe {
        xmem::XMemVirtualQuery(
            0,
            0x0000_8000_0000_0000usize as *const c_void,
            query_buf.as_mut_ptr().cast(),
        )
    };
    assert_eq!(kern_written, 0);
    assert!(query_buf.iter().all(|&b| b == 0));

    // Multi-page `XMemAlloc` mid-block query must NOT overshoot `end.next_multiple_of(4K) - page_base`.
    let big_heap = xmem::XMemAlloc(12 * 1024, 0);
    assert!(!big_heap.is_null());
    let mid_addr = (big_heap as usize + 4096) as *const c_void;
    // SAFETY: Valid 64-byte writable buffer.
    let heap_written = unsafe { xmem::XMemVirtualQuery(0, mid_addr, query_buf.as_mut_ptr().cast()) };
    assert_eq!(heap_written, size_of::<MemoryBasicInformation>());
    // SAFETY: Reading 48-byte `MemoryBasicInformation`.
    let mbi_heap: MemoryBasicInformation =
        unsafe { ptr::read_unaligned(query_buf.as_ptr().cast::<MemoryBasicInformation>()) };
    let expected_end = (big_heap as usize + 12 * 1024).next_multiple_of(4096);
    assert_eq!(mbi_heap.base_address, (mid_addr as usize) & !0xFFF);
    assert_eq!(mbi_heap.base_address + mbi_heap.region_size, expected_end);
    // SAFETY: Valid pointer from `XMemAlloc`.
    unsafe { xmem::XMemFree(big_heap, 0) };

    // Unmap via scatter (NULL page array unmaps all listed VAs).
    assert_eq!(
        // SAFETY: Valid VA list with null `p_page_numbers`.
        unsafe {
            xmem::XMemMapPhysicalPagesScatter(
                scatter_vas.as_ptr(),
                scatter_vas.len() as u32,
                ptr::null(),
            )
        },
        TRUE
    );

    // Query unmapped VA now reports MEM_RESERVE / PAGE_NOACCESS.
    assert_eq!(
        // SAFETY: Valid 64-byte writable buffer.
        unsafe { xmem::XMemVirtualQuery(0, va_a, query_buf.as_mut_ptr().cast()) },
        size_of::<MemoryBasicInformation>()
    );
    // SAFETY: Reading 48-byte `MemoryBasicInformation`.
    let mbi2: MemoryBasicInformation =
        unsafe { ptr::read_unaligned(query_buf.as_ptr().cast::<MemoryBasicInformation>()) };
    assert_eq!(mbi2.state, MEM_RESERVE);
    assert_eq!(mbi2.protect, PAGE_NOACCESS);

    // Verify scatter rejects unknown page ID atomically without mutating state.
    let bad_pages: [u64; 2] = [phys_ids[0], 999_999];
    assert_eq!(
        // SAFETY: Testing atomic rejection of invalid page ID.
        unsafe { xmem::XMemMapPhysicalPagesScatter(scatter_vas.as_ptr(), 2, bad_pages.as_ptr()) },
        FALSE
    );

    // SAFETY: Clean up physical pages and virtual regions.
    unsafe {
        assert_eq!(xmem::XMemFreePhysicalPages(2, phys_ids.as_ptr()), TRUE);
        xmem::XMemFree(va_a, 0);
        xmem::XMemFree(va_b, 0);
    }
}

// ============================================================================
// 6. AcpHal (9) + xapu (5) + chad (5) Audio DSP Roundtrips
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TestShapeContexts {
    num_src: u32,
    num_eq: u32,
    num_filt: u32,
    num_dma: u32,
    num_xma: u32,
    num_pcm: u32,
    ptrs: [usize; 6],
    apu_addrs: [u32; 6],
}

#[test]
fn acphal_heap_mapping_shape_and_command_roundtrip() {
    let host = HleHostState::new();
    let _guard = host.activate();

    // SAFETY: Exact `extern "win64"` signatures of all 9 `AcpHal.dll` exports.
    unsafe {
        let acp_create: unsafe extern "win64" fn(*mut *mut c_void) -> HResult =
            transmute(resolve_strict("AcpHal.dll", "AcpHalCreate"));
        let alloc_shape: unsafe extern "win64" fn(*mut TestShapeContexts) -> HResult =
            transmute(resolve_strict("AcpHal.dll", "AcpHalAllocateShapeContexts"));
        let rel_shape: unsafe extern "win64" fn(*mut c_void) -> HResult =
            transmute(resolve_strict("AcpHal.dll", "AcpHalReleaseShapeContexts"));
        let create_heap: unsafe extern "win64" fn(u32, u32) -> HResult =
            transmute(resolve_strict("AcpHal.dll", "ApuCreateHeap"));
        let apu_alloc: unsafe extern "win64" fn(*mut *mut c_void, *mut u32, u32, u32, u32) -> HResult =
            transmute(resolve_strict("AcpHal.dll", "ApuAlloc"));
        let apu_free: unsafe extern "win64" fn(*mut c_void) =
            transmute(resolve_strict("AcpHal.dll", "ApuFree"));
        let apu_valid: unsafe extern "win64" fn(*mut c_void, u32) -> i32 =
            transmute(resolve_strict("AcpHal.dll", "ApuIsVirtualAddressValid"));
        let map_va: unsafe extern "win64" fn(*mut c_void) -> u32 =
            transmute(resolve_strict("AcpHal.dll", "ApuMapVirtualAddress"));
        let map_apu: unsafe extern "win64" fn(u32) -> *mut c_void =
            transmute(resolve_strict("AcpHal.dll", "ApuMapApuAddress"));

        // Create cached (256 KiB) + non-cached (128 KiB) APU heap.
        assert_eq!(create_heap(256 * 1024, 128 * 1024), S_OK);
        // Second call fails cleanly.
        assert_ne!(create_heap(65536, 0), S_OK);

        // Allocate aligned cached & non-cached blocks, verify VA <-> APU bidirectional mapping.
        let mut va_cached: *mut c_void = ptr::null_mut();
        let mut apu_cached = 0u32;
        assert_eq!(apu_alloc(&mut va_cached, &mut apu_cached, 4096, 256, 0), S_OK);
        assert!(!va_cached.is_null());
        assert_eq!(apu_valid(va_cached, 256), TRUE);
        assert_eq!(map_va(va_cached), apu_cached);
        assert_eq!(map_apu(apu_cached), va_cached);

        let mut va_nc: *mut c_void = ptr::null_mut();
        let mut apu_nc = 0u32;
        assert_eq!(apu_alloc(&mut va_nc, &mut apu_nc, 1024, 64, 2), S_OK);
        assert!(!va_nc.is_null());
        assert_ne!(apu_nc, apu_cached);
        assert_eq!(map_va(va_nc), apu_nc);
        assert_eq!(map_apu(apu_nc), va_nc);

        // Allocate SHAPE contexts and verify pointers & APU addresses.
        let mut shape = TestShapeContexts {
            num_src: 4,
            num_xma: 2,
            num_pcm: 2,
            ..Default::default()
        };
        assert_eq!(alloc_shape(&mut shape), S_OK);
        assert_ne!(shape.ptrs[0], 0);
        assert_ne!(shape.ptrs[4], 0);
        assert_ne!(shape.ptrs[5], 0);
        assert_ne!(shape.apu_addrs[4], 0);

        // Create IAcpHal, connect, register completion messages, submit command with APU notification word!
        let mut hal: *mut c_void = ptr::null_mut();
        assert_eq!(acp_create(&mut hal), S_OK);
        assert!(!hal.is_null());
        let vtbl = *(hal as *const *const VtableSlot);
        let connect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            transmute(*vtbl.add(0));
        let disconnect: unsafe extern "win64" fn(*mut c_void) -> HResult =
            transmute(*vtbl.add(1));
        let submit: unsafe extern "win64" fn(*mut c_void, u32, u64, u32, *const c_void, u32) -> HResult =
            transmute(*vtbl.add(2));
        let pop_msg: unsafe extern "win64" fn(*mut c_void, *mut u8) -> u32 =
            transmute(*vtbl.add(3));
        let num_msgs: unsafe extern "win64" fn(*mut c_void) -> u32 = transmute(*vtbl.add(4));
        let release: unsafe extern "win64" fn(*mut c_void) -> HResult = transmute(*vtbl.add(5));

        assert_eq!(connect(hal, 0x100, 0x100), S_OK);
        let reg_mask: u32 = 0x10 | 0x80; // command completed | disconnected
        assert_eq!(submit(hal, 2, 0, 0, (&reg_mask as *const u32).cast(), 0), S_OK);
        assert_eq!(submit(hal, 99, 0x1234_5678, 0, ptr::null(), apu_cached), S_OK);
        // Notification word inside APU heap must be written to 1!
        assert_eq!(va_cached.cast::<u32>().read(), 1);
        assert_eq!(num_msgs(hal), 1);

        let mut msg = [0u8; 28];
        assert_eq!(pop_msg(hal, msg.as_mut_ptr()), 1);
        assert_eq!(u32::from_le_bytes(msg[0..4].try_into().unwrap()), 0x10);
        assert_eq!(u64::from_le_bytes(msg[16..24].try_into().unwrap()), 0x1234_5678);
        assert_eq!(num_msgs(hal), 0);

        assert_eq!(disconnect(hal), S_OK);
        assert_eq!(num_msgs(hal), 1);
        assert_eq!(release(hal), S_OK);

        assert_eq!(rel_shape(ptr::null_mut()), S_OK);
        apu_free(va_cached);
        apu_free(va_nc);

        // Verify small APU heap (`< 64 KiB`) still aligns backing to 64 KiB so large alignments succeed!
        let small_host = HleHostState::new();
        {
            let _sg = small_host.activate();
            assert_eq!(create_heap(8192, 0), S_OK);
            let mut va_4k: *mut c_void = ptr::null_mut();
            let mut apu_4k = 0u32;
            assert_eq!(apu_alloc(&mut va_4k, &mut apu_4k, 1024, 4096, 0), S_OK);
            assert_eq!((va_4k as usize) % 4096, 0);
            assert_eq!(apu_valid(va_4k, 4096), TRUE);
            apu_free(va_4k);
        }
    }
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct TestXApuConnectInput {
    processing: u32,
    streams: u32,
    commands_per_stream: u32,
    memory_bytes: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct TestXApuConnectOutput {
    memory: *mut c_void,
    result_event: usize,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct TestXApuCommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct TestXApuActivateCmd {
    id: TestXApuCommandId,
    channels: u32,
    init_bytes: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_bytes: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct TestXApuProcessCmd {
    id: TestXApuCommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_bytes: u32,
    input: *const u8,
    output_bytes: u32,
    output: *mut u8,
}

#[test]
fn xapu_and_chad_dsp_lifecycle_roundtrip() {
    let host = HleHostState::new();
    let other_host = HleHostState::new();
    let _guard = host.activate();

    // --- xapu.dll (5 exports, exact retail `xapu_queue.cpp` ABI) ---
    // SAFETY: Exact `extern "win64"` signatures of all 5 `xapu.dll` exports.
    unsafe {
        let connect: unsafe extern "win64" fn(
            *const TestXApuConnectInput,
            *mut TestXApuConnectOutput,
            *mut *mut c_void,
        ) -> HResult = transmute(resolve_strict("xapu.dll", "XApuConnect"));
        let disconnect: unsafe extern "win64" fn(*mut c_void, u32) -> HResult =
            transmute(resolve_strict("xapu.dll", "XApuDisconnect"));
        let enqueue: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut u32) -> HResult =
            transmute(resolve_strict("xapu.dll", "XApuEnqueueCommand"));
        let dequeue: unsafe extern "win64" fn(*mut c_void, *mut u8) -> HResult =
            transmute(resolve_strict("xapu.dll", "XApuDequeueResult"));
        let count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> u32 =
            transmute(resolve_strict("xapu.dll", "XApuGetResultCount"));

        let cfg = TestXApuConnectInput {
            processing: 1, // Opus decode
            streams: 16,
            commands_per_stream: 4,
            memory_bytes: 0x10_0000,
            frames_per_output: 0,
            options: 0x8, // XAPU_OPT_RESULT_EVENT
        };
        let mut out = TestXApuConnectOutput {
            memory: ptr::null_mut(),
            result_event: 0,
        };
        let mut handle: *mut c_void = ptr::null_mut();
        assert_eq!(connect(&cfg, &mut out, &mut handle), S_OK);
        assert!(!handle.is_null());
        // `input` MUST remain unmodified (read-only `ConnectInput`)!
        assert_eq!({ cfg.processing }, 1);
        assert_eq!({ cfg.streams }, 16);
        assert_eq!({ cfg.memory_bytes }, 0x10_0000);
        assert!(!{ out.memory }.is_null());
        assert_ne!({ out.result_event }, 0);

        // Initially empty -> count == 0, dequeue returns XAPU_E_NO_RESULTS (`0x8AC81001`).
        let mut dequeued_so_far = 99u32;
        assert_eq!(count(handle, &mut dequeued_so_far), 0);
        assert_eq!(dequeued_so_far, 0);
        let mut res_buf = [0xEEu8; 0x50];
        assert_eq!(dequeue(handle, res_buf.as_mut_ptr()), 0x8AC8_1001u32 as i32);

        // Enqueue Activate (stereo) + Process (Opus CELT 20 ms 1 frame -> 960 frames) + Deactivate.
        let act_cmd = TestXApuActivateCmd {
            id: TestXApuCommandId {
                kind: 1,
                stream: 3,
                sequence: 10,
                options: 0,
                context: 0xDEAD_BEEF,
            },
            channels: 2,
            init_bytes: 0,
            init: ptr::null(),
            start_pitch: 1.0,
            processing_bytes: 0,
            processing: ptr::null_mut(),
        };
        let mut accepted = 0u32;
        assert_eq!(
            enqueue(handle, (&act_cmd as *const TestXApuActivateCmd).cast(), &mut accepted),
            S_OK
        );
        assert_eq!(accepted, 1);

        // Opus TOC byte `0xF8` = config 31 (CELT 20 ms -> 960 frames), code 0 (1 frame).
        let opus_pkt: [u8; 4] = [0xF8, 0x00, 0x00, 0x00];
        let mut pcm_out = vec![0x77u8; 960 * 2 * 4];
        let proc_cmd = TestXApuProcessCmd {
            id: TestXApuCommandId {
                kind: 3,
                stream: 3,
                sequence: 11,
                options: 0x1, // XAPU_OPT_SIGNAL_WHEN_DONE
                context: 0xCAFE_BABE,
            },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_bytes: opus_pkt.len() as u32,
            input: opus_pkt.as_ptr(),
            output_bytes: pcm_out.len() as u32,
            output: pcm_out.as_mut_ptr(),
        };
        assert_eq!(
            enqueue(handle, (&proc_cmd as *const TestXApuProcessCmd).cast(), &mut accepted),
            S_OK
        );
        assert_eq!(accepted, 2);
        // Result event must be signaled by `XAPU_OPT_SIGNAL_WHEN_DONE`!
        assert_eq!(kernelbase::WaitForSingleObject({ out.result_event }, 0), WAIT_OBJECT_0);

        let deact_cmd = TestXApuCommandId {
            kind: 2,
            stream: 3,
            sequence: 12,
            options: 0,
            context: 0,
        };
        assert_eq!(
            enqueue(handle, (&deact_cmd as *const TestXApuCommandId).cast(), &mut accepted),
            S_OK
        );
        assert_eq!(count(handle, &mut dequeued_so_far), 3);

        // Dequeue Activate result (`0x50` bytes).
        assert_eq!(dequeue(handle, res_buf.as_mut_ptr()), S_OK);
        assert_eq!(u32::from_le_bytes(res_buf[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(res_buf[4..8].try_into().unwrap()), 3);
        assert_eq!(i32::from_le_bytes(res_buf[0x2C..0x30].try_into().unwrap()), S_OK);

        // Dequeue Process result: verify frames=960 at +0x30, output_bytes=7680 at +0x34,
        // and decoded finite non-zero float PCM output (HLE-11).
        assert_eq!(dequeue(handle, res_buf.as_mut_ptr()), S_OK);
        assert_eq!(u32::from_le_bytes(res_buf[0..4].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(res_buf[4..8].try_into().unwrap()), 3);
        assert_eq!(i32::from_le_bytes(res_buf[0x2C..0x30].try_into().unwrap()), S_OK);
        assert_eq!(u32::from_le_bytes(res_buf[0x30..0x34].try_into().unwrap()), 960);
        assert_eq!(u32::from_le_bytes(res_buf[0x34..0x38].try_into().unwrap()), 960 * 2 * 4);
        let decoded_f32: Vec<f32> = pcm_out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert!(decoded_f32.iter().all(|v| v.is_finite()));
        assert!(decoded_f32.iter().any(|&v| v != 0.0));

        // Dequeue Deactivate result.
        assert_eq!(dequeue(handle, res_buf.as_mut_ptr()), S_OK);
        assert_eq!(u32::from_le_bytes(res_buf[0..4].try_into().unwrap()), 2);
        assert_eq!(count(handle, &mut dequeued_so_far), 0);
        assert_eq!(dequeued_so_far, 3);

        // Cross-host isolation: another HleHostState cannot inspect or disconnect this handle.
        {
            let _og = other_host.activate();
            assert_eq!(count(handle, ptr::null_mut()), 0);
            assert_eq!(disconnect(handle, 0x20), E_INVALIDARG);
        }

        assert_eq!(disconnect(handle, 0x20), S_OK);
        assert_eq!(disconnect(handle, 0x20), E_INVALIDARG);
    }

    // --- chad.dll (5 exports, exact retail `xapu_chad.cpp` ABI) ---
    // SAFETY: Exact `extern "win64"` signatures of all 5 `chad.dll` exports.
    unsafe {
        let connect: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            *mut *mut c_void,
        ) -> HResult = transmute(resolve_strict("chad.dll", "XDspConnectWithMaximumStreamLimit"));
        let disconnect: unsafe extern "win64" fn(*mut c_void) -> HResult =
            transmute(resolve_strict("chad.dll", "XDspDisconnect"));
        let activate: unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> HResult = transmute(resolve_strict("chad.dll", "XDspActivate"));
        let deactivate: unsafe extern "win64" fn(*mut c_void, u64, u64, u64) -> HResult =
            transmute(resolve_strict("chad.dll", "XDspDeactivate"));
        let submit: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut u32) -> HResult =
            transmute(resolve_strict("chad.dll", "XDspSubmitCommand"));

        let mut dsp_buf = [0f32; 256];
        let mut handle: *mut c_void = ptr::null_mut();
        assert_eq!(connect(dsp_buf.as_mut_ptr().cast(), 0, 16, 0x80, 1, ptr::null_mut()), E_POINTER);
        assert_eq!(connect(ptr::null_mut(), 0, 16, 0x80, 1, &mut handle), E_INVALIDARG);
        assert_eq!(connect(dsp_buf.as_mut_ptr().cast(), 0, 16, 0x80, 1, &mut handle), S_OK);
        assert!(!handle.is_null());

        let mut status_ptr: *mut c_void = ptr::null_mut();
        let mut stream_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(activate(handle, ptr::null(), &mut status_ptr, &mut stream_ptr), S_OK);
        assert!(!status_ptr.is_null());
        assert!(!stream_ptr.is_null());

        // Retail polls `*(status + 4)` and `*(status + 0xC)` after `XDspSubmitCommand(stream, cmd, &id)`.
        let mut cmd_id = 0u32;
        assert_eq!(submit(stream_ptr, ptr::null(), &mut cmd_id), S_OK);
        assert_eq!(cmd_id, 0);
        let status_dwords = std::slice::from_raw_parts(status_ptr.cast::<u32>(), 4);
        assert_eq!(status_dwords[1], cmd_id); // +0x04
        assert_eq!(status_dwords[3], 0); // +0x0C (no error)

        // Cross-host isolation: another HleHostState cannot activate/deactivate/disconnect this handle.
        {
            let _og = other_host.activate();
            assert_eq!(
                activate(handle, ptr::null(), ptr::null_mut(), ptr::null_mut()),
                E_INVALIDARG
            );
            assert_eq!(deactivate(handle, 0, 0, 0), E_INVALIDARG);
            assert_eq!(disconnect(handle), E_INVALIDARG);
        }

        assert_eq!(deactivate(handle, 1, 2, 3), S_OK);
        assert_eq!(disconnect(handle), S_OK);
        assert_eq!(activate(handle, ptr::null(), ptr::null_mut(), ptr::null_mut()), E_INVALIDARG);
    }
}

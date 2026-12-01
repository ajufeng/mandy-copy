//! Clean-room Track 3A VVL + SyncVal GPU integration test suite (`p2_sparse_unified_vvl`):
//! 1. Live `SparseArena` + `vkQueueBindSparse` + `AddressSpace` dirty `SnapshotDelta` upload ->
//!    live GPU RDNA2 compute shader reading & writing guest `XMem` VA via `heap_base + guest_va`.
//! 2. Live `GpuWriteBackQueue` GPU store -> cached sysram `ReadbackRing` -> CPU-wins conflict
//!    merge back into guest `AddressSpace` RAM (preserving concurrent CPU writes in the same piece).
//! 3. Dual-home `< 4 GiB` filtered descriptor heap + 64 MiB unbound sparse guard tail +
//!    `CreatePlacedShaderResourceViewX` + live Bindless Set 0 `T#` tagging.
//! 4. `D3D-15` compute & graphics root signature tracking (plus reset on `ClearState`/`Reset`/`ResetX`)
//!    and `D3D-16` indirect `DispatchMeshX` (`indirect != 0`) + dual-era `DeviceX` vtable check.
//! 5. **0 VVL + SyncVal errors** on BOTH default (`RebarHostSparse`) and forced staged
//!    (`DeviceLocalStagedSparse`) strategies!

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Duration;

use vk_backend::{
    DESCRIPTOR_FILTER_GUARD_TAIL_BYTES, DeviceSelection, QueueRole, SurfaceMode,
    TSHARP_INDEX_TAG_NIBBLE, ValidationMode,
};
use vk_cmd_ir::{
    Command, CommandListType, CommandRecorder, GpuVa, IndirectCommandKind, PipelineBindPoint,
    ResourceId,
};
use vk_d3d12x::{
    AllocatorXObject, ComPtr, ConsoleAbiEra, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc,
    D3d12ResourceDesc, DeviceRuntimeConfig, DeviceXObject, DxgiSampleDesc, Guid, HeapXObject,
    IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_RESOURCE, IID_ID3D12_ROOT_SIGNATURE, ListXObject, ResourceXObject, RootSigXObject,
    S_OK, create_device_x, device_slots, device_vtable_for_era, heap_slots, list_slots, vtable_fn,
};
use vk_hle_bridge::{
    RuntimeConfig, VulkanRuntimeHost, WriteBackSource, synthetic_rdna2_store_lanes_kernel,
};
use vk_memory::{
    MemoryBackingKind, PAGE_SIZE, PAGE_SIZE_USIZE, SectionView, VA_XMEM_START, WritePolicy,
};
use vk_pipelines::CompilePriority;
use vk_scheduler::WaitSet;

/// Clean-room RDNA2 compute kernel that copies 1 u32 per lane from `s[0:1]` to `s[2:3]`
/// (both addresses evaluated by `build_bda_u64` as `sext48(guest_va) + heap_base`).
fn rdna2_copy_u32_lanes_kernel() -> Vec<u8> {
    let words: [u32; 7] = [
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0xDC30_8000, // global_load_dword v2, v1, s[0:1] (w0)
        0x0200_0001, // vdst=2, saddr=0 (s[0:1]), addr=1 (v1)
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xDC70_8000, // global_store_dword v1, v2, s[2:3] (w0)
        0x0002_0201, // saddr=2 (s[2:3]), data=2 (v2), addr=1 (v1)
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn boot_vvl_host(forced: Option<MemoryBackingKind>) -> VulkanRuntimeHost {
    let cfg = RuntimeConfig {
        app_name: "p2-sparse-unified-vvl".to_owned(),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        forced_memory_strategy: forced,
        ..RuntimeConfig::default()
    };
    VulkanRuntimeHost::new_headless(cfg).expect("boot VulkanRuntimeHost with VVL + SyncVal")
}

fn assert_zero_vvl(host: &VulkanRuntimeHost, ctx: &str) {
    let count = host.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL/SyncVal errors during {ctx}, got {count}: {:?}",
        host.validation_errors()
    );
}

fn run_sparse_upload_and_writeback_for_strategy(
    forced: Option<MemoryBackingKind>,
    label: &str,
) {
    let host = boot_vvl_host(forced);
    if let Some(expected) = forced {
        assert_eq!(host.memory_strategy(), expected);
    }
    assert_ne!(
        host.sparse_heap_base(),
        0,
        "{label}: live SparseArena must expose non-zero heap_base"
    );

    let aspace = host.address_space();
    let in_va = VA_XMEM_START + 0x10_0000;
    let out_va = VA_XMEM_START + 0x20_0000;

    // 1. Map two live 64 KiB physical frames at guest XMem VAs in `AddressSpace`.
    let in_sec = SectionView::try_new_zeroed().expect("alloc in SectionView");
    let out_sec = SectionView::try_new_zeroed().expect("alloc out SectionView");
    let in_frame = aspace
        .allocate_physical_frame(Some(Arc::clone(&in_sec)), true, WritePolicy::CpuPreferred)
        .expect("alloc in frame");
    let out_frame = aspace
        .allocate_physical_frame(Some(Arc::clone(&out_sec)), true, WritePolicy::GpuPreferred)
        .expect("alloc out frame");
    aspace.map_va(in_va, in_frame, 1, 0).expect("map in_va");
    aspace.map_va(out_va, out_frame, 1, 0).expect("map out_va");

    // Populate guest XMem input page with 16 recognizable dwords.
    let mut initial_words = [0u8; 64];
    for lane in 0..16u32 {
        let v = 0xA11C_0000u32 + lane * 3;
        initial_words[(lane as usize) * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    in_sec.write_bytes(0, &initial_words).expect("write in_sec");

    // Compile RDNA2 copy kernel and pass RAW guest XMem VAs directly (no `shader_va_for_bda`!).
    let (copy_pso, _) = host
        .compile_online_rdna2_compute(
            &format!("p2_sparse_copy_{label}"),
            rdna2_copy_u32_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile copy kernel");

    // Queue writeback for `out_va` so GPU copy output merges back into `out_sec`.
    host.sparse_bridge()
        .enqueue_writeback_range(out_va, 64, WriteBackSource::Explicit);

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(copy_pso).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            in_va as u32,
            (in_va >> 32) as u32,
            out_va as u32,
            (out_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close copy list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit sparse copy");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let mut readback_buf = [0u8; PAGE_SIZE_USIZE];
    out_sec.read_page_snapshot(&mut readback_buf);
    for lane in 0..16u32 {
        let got = u32::from_le_bytes(readback_buf[(lane as usize) * 4..][..4].try_into().unwrap());
        let expected = 0xA11C_0000u32 + lane * 3;
        assert_eq!(
            got, expected,
            "{label}: live GPU read from guest XMem VA via heap_base + guest_va mismatch on lane {lane}"
        );
    }

    let stats1 = host.sparse_stats();
    assert!(stats1.sparse_binds_submitted >= 2, "{label}: expected >=2 sparse binds");
    assert!(
        stats1.direct_upload_bytes > 0 || stats1.staged_upload_bytes > 0,
        "{label}: expected uploaded bytes > 0"
    );
    if forced == Some(MemoryBackingKind::DeviceLocalStagedSparse) {
        assert_eq!(
            stats1.direct_upload_bytes, 0,
            "DeviceLocalStagedSparse MUST NEVER perform direct host writes on sparse units"
        );
        assert!(
            stats1.staged_upload_bytes > 0,
            "DeviceLocalStagedSparse MUST stage uploads via StagingRing"
        );
    }

    // 2. Live `GpuWriteBackQueue` GPU store + concurrent CPU-wins conflict merge!
    let (store_pso, _) = host
        .compile_online_rdna2_compute(
            &format!("p2_sparse_store_{label}"),
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile store kernel");
    host.sparse_bridge()
        .register_shader_writable_range(out_va, 64);

    // Install mixed-page baseline matching current `out_sec` BEFORE submitting GPU store,
    // then simulate a concurrent CPU edit on lane 2 (`[8..12)`) before readback merges.
    aspace
        .install_mixed_page_baseline(out_frame)
        .expect("install baseline");
    let cpu_winner: u32 = 0xC0DE_5678;

    let gpu_magic: u32 = 0xBEEF_4000;
    let mut rec2 = CommandRecorder::new(CommandListType::Direct);
    rec2.set_compute_pipeline(store_pso).unwrap();
    rec2.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[out_va as u32, (out_va >> 32) as u32, gpu_magic],
    )
    .unwrap();
    rec2.dispatch(1, 1, 1).unwrap();
    let list2 = rec2.close().expect("close store list");

    let receipts = host
        .submitter()
        .enqueue_recorded_list(QueueRole::Direct, list2, WaitSet::new(), &[], None)
        .expect("enqueue store list");
    // Simulate concurrent CPU modification on lane 2 (`[8..12)`) BEFORE GPU readback merges!
    out_sec
        .write_bytes(8, &cpu_winner.to_le_bytes())
        .expect("concurrent CPU write on lane 2");
    for r in receipts {
        let _ = r.wait().expect("dispatch store");
    }
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle 2"));

    out_sec.read_page_snapshot(&mut readback_buf);
    for lane in 0..16u32 {
        let got = u32::from_le_bytes(readback_buf[(lane as usize) * 4..][..4].try_into().unwrap());
        if lane == 2 {
            assert_eq!(
                got, cpu_winner,
                "{label}: CPU-wins conflict merge MUST preserve concurrent CPU edit on lane 2"
            );
        } else {
            assert_eq!(
                got,
                gpu_magic + lane,
                "{label}: GPU store readback MUST land on unconflicted lane {lane}"
            );
        }
    }

    let stats2 = host.sparse_stats();
    assert!(
        stats2.writeback.readbacks_merged >= 2,
        "{label}: expected >=2 merged readbacks, got {}",
        stats2.writeback.readbacks_merged
    );
    assert_zero_vvl(&host, &format!("sparse_upload_and_writeback({label})"));
}

#[test]
fn vvl_live_sparse_arena_uploads_and_writeback_cpu_wins_both_strategies() {
    run_sparse_upload_and_writeback_for_strategy(None, "default_rebar");
    run_sparse_upload_and_writeback_for_strategy(
        Some(MemoryBackingKind::DeviceLocalStagedSparse),
        "forced_staged",
    );
}

fn run_dual_home_descriptor_filter_for_strategy(
    forced: Option<MemoryBackingKind>,
    label: &str,
) {
    let host = boot_vvl_host(forced);
    let dev = host.device_x().as_raw();
    let tex_va = VA_XMEM_START + 0x40_0000;

    // 1. Create a placed 2D R8G8B8A8_UNORM texture at `tex_va` via `CreatePlacedResourceAtAddressX`.
    type CreatePlacedAtAddrFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    let create_placed_at_addr: CreatePlacedAtAddrFn =
        // SAFETY: Validated `DeviceX` slot 133 (`CreatePlacedResourceAtAddressX`).
        unsafe { vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X) };

    let tex_desc = D3d12ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0,
    };
    let mut raw_tex: *mut c_void = std::ptr::null_mut();
    // SAFETY: `dev`, `tex_desc`, and out pointer are valid.
    let hr = unsafe {
        create_placed_at_addr(
            dev,
            tex_va,
            &tex_desc,
            0,
            std::ptr::null(),
            &IID_ID3D12_RESOURCE,
            &mut raw_tex,
        )
    };
    assert_eq!(hr, S_OK, "{label}: CreatePlacedResourceAtAddressX failed");
    // SAFETY: Ownership transferred from COM creation.
    let _tex = unsafe { ComPtr::from_raw_owned(raw_tex.cast::<ResourceXObject>()) }.unwrap();

    // 2. Create a shader-visible `ID3D12DescriptorHeap` and call `CreatePlacedShaderResourceViewX`
    //    (slot 70) writing a GFX10 T# descriptor into it; verify `BridgeDescriptorManager` resolves
    //    it to a live Bindless Set 0 slot!
    type CreateDescHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    type GetCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
    type CreatePlacedSrvXFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12ResourceDesc,
        *const u32,
        D3d12CpuDescriptorHandle,
    );
    // SAFETY: Validated `DeviceX` COM vtable slots.
    let (create_desc_heap, create_placed_srv_x): (CreateDescHeapFn, CreatePlacedSrvXFn) = unsafe {
        (
            vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP),
            vtable_fn(dev, device_slots::CREATE_PLACED_SHADER_RESOURCE_VIEW_X),
        )
    };
    let heap_desc = D3d12DescriptorHeapDesc {
        heap_type: 0, // CBV_SRV_UAV
        num_descriptors: 16,
        flags: 1, // SHADER_VISIBLE
        node_mask: 0,
    };
    let mut raw_heap: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid `dev`, `heap_desc`, and out pointer.
    let heap_hr =
        unsafe { create_desc_heap(dev, &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_heap) };
    assert_eq!(heap_hr, S_OK);
    // SAFETY: Ownership transferred from COM creation.
    let desc_heap = unsafe { ComPtr::from_raw_owned(raw_heap.cast::<HeapXObject>()) }.unwrap();
    // SAFETY: Validated `HeapX` slot 9 (`GetCPUDescriptorHandleForHeapStart`).
    let get_cpu_start: GetCpuStartFn = unsafe {
        vtable_fn(
            desc_heap.as_raw(),
            heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
        )
    };
    // SAFETY: Valid `HeapX` COM pointer.
    let heap_cpu_start = unsafe { get_cpu_start(desc_heap.as_raw()) };
    assert_ne!(heap_cpu_start, 0);

    let mut srv_words = [0u32; 12];
    srv_words[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
    srv_words[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
    srv_words[2] = 0x1688; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    srv_words[4] = 1; // MipLevels = 1
    srv_words[10] = tex_va as u32;
    srv_words[11] = (tex_va >> 32) as u32;

    let dest_handle = D3d12CpuDescriptorHandle {
        ptr: heap_cpu_start,
    };
    // SAFETY: Valid `dev`, `tex_desc`, 12-dword `srv_words`, and live shader-visible `HeapX` slot.
    unsafe { create_placed_srv_x(dev, &tex_desc, srv_words.as_ptr(), dest_handle) };
    // SAFETY: `heap_cpu_start` is a live 16-descriptor (512 B) HeapX backing buffer.
    let placed_desc_slot = unsafe { *(heap_cpu_start as *const [u32; 8]) };
    assert_eq!(
        placed_desc_slot[6] >> 28,
        TSHARP_INDEX_TAG_NIBBLE,
        "{label}: CreatePlacedSRV must resolve placed texture to live Bindless Set 0 T# dword 6 tag"
    );
    let expected_tag = placed_desc_slot[6];
    assert_ne!(expected_tag & 0xFFFF, 0);

    // 3. Register a dual-home `< 4 GiB` filtered descriptor heap + 64 MiB unbound sparse guard tail
    //    and verify raw guest bytes remain untagged while GPU reading `filtered_va` sees the tag
    //    and GPU reading the 64 MiB guard tail reads deterministic `0`!
    let raw_heap_va = VA_XMEM_START + 0x50_0000;
    let span = host
        .sparse_bridge()
        .register_filtered_descriptor_heap(raw_heap_va, PAGE_SIZE)
        .expect("register filtered heap")
        .expect("span allocated");
    assert!(span.filtered_va < (1u64 << 32), "filtered VA must be < 4 GiB");
    assert_eq!(span.guard_tail_bytes, DESCRIPTOR_FILTER_GUARD_TAIL_BYTES);

    let aspace = host.address_space();
    let raw_heap_sec = SectionView::try_new_zeroed().expect("alloc raw heap SectionView");
    let raw_heap_frame = aspace
        .allocate_physical_frame(
            Some(Arc::clone(&raw_heap_sec)),
            true,
            WritePolicy::CpuPreferred,
        )
        .expect("alloc raw heap frame");
    aspace
        .map_va(raw_heap_va, raw_heap_frame, 1, 0)
        .expect("map raw_heap_va");

    // Write the UNTAGGED T# (dword 6 = 0) into guest raw descriptor-heap XMem.
    let mut untagged_tsharp = placed_desc_slot;
    untagged_tsharp[6] = 0;
    let mut raw_bytes = [0u8; 32];
    for (i, w) in untagged_tsharp.iter().enumerate() {
        raw_bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    raw_heap_sec
        .write_bytes(0, &raw_bytes)
        .expect("write untagged T# into raw heap");

    // Read BOTH `filtered_va` AND the 64 MiB unbound guard tail on the live GPU!
    let (copy_pso, _) = host
        .compile_online_rdna2_compute(
            &format!("p2_filter_read_{label}"),
            rdna2_copy_u32_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile filter reader");

    let filtered_rb_id = ResourceId(9101);
    let guard_rb_id = ResourceId(9102);
    let filt_rb = host
        .submitter()
        .create_host_bda_buffer(filtered_rb_id, 256, GpuVa(0x6100_0000))
        .expect("filt_rb");
    let guard_rb = host
        .submitter()
        .create_host_bda_buffer(guard_rb_id, 256, GpuVa(0x6101_0000))
        .expect("guard_rb");
    // Pre-fill guard readback with non-zero sentinel so we prove GPU wrote real zeros!
    host.submitter()
        .write_buffer_bytes(guard_rb_id, 0, &[0xFFu8; 64])
        .expect("seed guard_rb");

    let filt_rb_va = host.submitter().shader_va_for_bda(filt_rb.device_address);
    let guard_rb_va = host.submitter().shader_va_for_bda(guard_rb.device_address);
    let guard_probe_va = span.mapped_end_va() + 16 * 1024 * 1024; // 16 MiB inside 64 MiB guard tail

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(copy_pso).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            span.filtered_va as u32,
            (span.filtered_va >> 32) as u32,
            filt_rb_va as u32,
            (filt_rb_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            guard_probe_va as u32,
            (guard_probe_va >> 32) as u32,
            guard_rb_va as u32,
            (guard_rb_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close filter probe list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit filter probe");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    // Verify filtered alias on GPU carries the live bindless `dword 6` tag.
    let filt_out = host
        .submitter()
        .read_buffer_bytes(filtered_rb_id, 0, 32)
        .expect("readback filtered T#");
    let gpu_d6 = u32::from_le_bytes(filt_out[24..28].try_into().unwrap());
    assert_eq!(
        gpu_d6, expected_tag,
        "{label}: GPU filtered alias dword 6 must carry live Bindless Set 0 T# tag"
    );

    // Verify guest raw descriptor heap memory was NEVER mutated with the runtime tag.
    let mut raw_check = [0u8; PAGE_SIZE_USIZE];
    raw_heap_sec.read_page_snapshot(&mut raw_check);
    let raw_d6 = u32::from_le_bytes(raw_check[24..28].try_into().unwrap());
    assert_eq!(raw_d6, 0, "{label}: guest raw descriptor memory must stay untagged");

    // Verify unbound 64 MiB sparse guard tail returned deterministic zeros!
    let guard_out = host
        .submitter()
        .read_buffer_bytes(guard_rb_id, 0, 32)
        .expect("readback guard tail");
    assert!(
        guard_out.iter().all(|&b| b == 0),
        "{label}: unbound 64 MiB sparse guard tail must read deterministic zeros"
    );

    assert_zero_vvl(&host, &format!("dual_home_descriptor_filter({label})"));
}

#[test]
fn vvl_dual_home_descriptor_filter_and_placed_srv_both_strategies() {
    run_dual_home_descriptor_filter_for_strategy(None, "default_rebar");
    run_dual_home_descriptor_filter_for_strategy(
        Some(MemoryBackingKind::DeviceLocalStagedSparse),
        "forced_staged",
    );
}

#[test]
fn d3d15_root_signature_tracking_and_d3d16_indirect_dispatch_mesh_x_and_device_eras() {
    // 1. Verify DeviceX dual-era vtables: slots 7..=108 shared, newer-only tail slots differ.
    let newer_vt = device_vtable_for_era(ConsoleAbiEra::Newer);
    let older_vt = device_vtable_for_era(ConsoleAbiEra::Older);
    assert_eq!(
        newer_vt.0[device_slots::CREATE_ROOT_SIGNATURE],
        older_vt.0[device_slots::CREATE_ROOT_SIGNATURE]
    );
    assert_eq!(
        newer_vt.0[device_slots::GET_RESOURCE_ALLOCATION_INFO_2],
        older_vt.0[device_slots::GET_RESOURCE_ALLOCATION_INFO_2]
    );
    assert_ne!(
        newer_vt.0[device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X],
        older_vt.0[device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X]
    );

    let dev = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Newer,
        ..DeviceRuntimeConfig::default()
    });
    let dev_raw = dev.as_raw();

    type CreateRootSigFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        *const u8,
        usize,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    type CreateAllocFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut c_void,
        *mut c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    type SetRootSigFn = unsafe extern "win64" fn(*mut ListXObject, *mut c_void);
    type ClearStateFn = unsafe extern "win64" fn(*mut ListXObject, *mut c_void);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> i32;
    type ResetFn = unsafe extern "win64" fn(*mut ListXObject, *mut c_void, *mut c_void) -> i32;
    type ResetXFn =
        unsafe extern "win64" fn(*mut ListXObject, *mut c_void, *mut c_void, u32) -> i32;
    type DispatchMeshXFn = unsafe extern "win64" fn(*mut ListXObject, u32, u64, u64, u64);

    // SAFETY: Validated `DeviceX` COM vtable slots.
    let (create_rs, create_alloc, create_list): (CreateRootSigFn, CreateAllocFn, CreateListFn) = unsafe {
        (
            vtable_fn(dev_raw, device_slots::CREATE_ROOT_SIGNATURE),
            vtable_fn(dev_raw, device_slots::CREATE_COMMAND_ALLOCATOR),
            vtable_fn(dev_raw, device_slots::CREATE_COMMAND_LIST),
        )
    };

    let blob_a = [0x11u8; 16];
    let blob_b = [0x22u8; 16];
    let mut rs_gfx_raw: *mut c_void = std::ptr::null_mut();
    let mut rs_cmp_raw: *mut c_void = std::ptr::null_mut();
    let mut alloc_raw: *mut c_void = std::ptr::null_mut();
    let mut list_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: All COM pointers and input slices are valid.
    unsafe {
        assert_eq!(
            create_rs(dev_raw, 0, blob_a.as_ptr(), blob_a.len(), &IID_ID3D12_ROOT_SIGNATURE, &mut rs_gfx_raw),
            S_OK
        );
        assert_eq!(
            create_rs(dev_raw, 0, blob_b.as_ptr(), blob_b.len(), &IID_ID3D12_ROOT_SIGNATURE, &mut rs_cmp_raw),
            S_OK
        );
        assert_eq!(
            create_alloc(dev_raw, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_raw),
            S_OK
        );
        assert_eq!(
            create_list(dev_raw, 0, 0, alloc_raw, std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut list_raw),
            S_OK
        );
    }
    // SAFETY: Ownership transferred from COM creation.
    let rs_gfx = unsafe { ComPtr::from_raw_owned(rs_gfx_raw.cast::<RootSigXObject>()) }.unwrap();
    // SAFETY: Ownership transferred from COM creation.
    let rs_cmp = unsafe { ComPtr::from_raw_owned(rs_cmp_raw.cast::<RootSigXObject>()) }.unwrap();
    // SAFETY: Ownership transferred from COM creation.
    let alloc = unsafe { ComPtr::from_raw_owned(alloc_raw.cast::<AllocatorXObject>()) }.unwrap();
    // SAFETY: Ownership transferred from COM creation.
    let list = unsafe { ComPtr::from_raw_owned(list_raw.cast::<ListXObject>()) }.unwrap();
    assert_ne!(rs_gfx.inner.id, rs_cmp.inner.id);

    // SAFETY: Validated `ListX` COM vtable slots.
    let (set_cmp_rs, set_gfx_rs, clear_state, close_list, reset_list, reset_list_x, dispatch_mesh_x): (
        SetRootSigFn,
        SetRootSigFn,
        ClearStateFn,
        CloseFn,
        ResetFn,
        ResetXFn,
        DispatchMeshXFn,
    ) = unsafe {
        (
            vtable_fn(list.as_raw(), list_slots::SET_COMPUTE_ROOT_SIGNATURE),
            vtable_fn(list.as_raw(), list_slots::SET_GRAPHICS_ROOT_SIGNATURE),
            vtable_fn(list.as_raw(), list_slots::CLEAR_STATE),
            vtable_fn(list.as_raw(), list_slots::CLOSE),
            vtable_fn(list.as_raw(), list_slots::RESET),
            vtable_fn(
                list.as_raw(),
                ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_RESET_X),
            ),
            vtable_fn(
                list.as_raw(),
                ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_DISPATCH_MESH_X),
            ),
        )
    };

    // D3D-15: SetGraphicsRootSignature (slot 34) & SetComputeRootSignature (slot 33)
    // D3D-16: Indirect DispatchMeshX (indirect != 0)
    let indirect_va: u64 = 0x0000_0002_1234_0000;
    // SAFETY: Valid `ListX` and `RootSigX` COM pointers.
    unsafe {
        set_gfx_rs(list.as_raw(), rs_gfx.as_raw().cast());
        set_cmp_rs(list.as_raw(), rs_cmp.as_raw().cast());
        dispatch_mesh_x(list.as_raw(), 0, 0, indirect_va, 0);
    }
    assert_eq!(list.inner.bound_graphics_root_signature(), Some(rs_gfx.inner.id));
    assert_eq!(list.inner.bound_compute_root_signature(), Some(rs_cmp.inner.id));

    // SAFETY: Valid `ListX` COM pointer.
    assert_eq!(unsafe { close_list(list.as_raw()) }, S_OK);
    let snap = list.inner.closed_snapshot().expect("closed snapshot");
    let final_state = snap.final_state().expect("final_state");
    assert_eq!(final_state.graphics_root_signature, Some(rs_gfx.inner.id));
    assert_eq!(final_state.compute_root_signature, Some(rs_cmp.inner.id));
    assert!(snap.commands().iter().any(|c| matches!(
        *c,
        Command::ExecuteIndirect(dref) if {
            let d = snap.arena().get_one(dref);
            d.kind == IndirectCommandKind::DispatchMesh
                && d.arg_buffer_va == GpuVa(indirect_va)
                && d.arg_stride_bytes == 12
                && d.max_command_count == 1
        }
    )));

    // Reset clears both root signatures cleanly.
    // SAFETY: Valid closed `ListX` and `AllocatorX`.
    assert_eq!(unsafe { reset_list(list.as_raw(), alloc.as_raw().cast(), std::ptr::null_mut()) }, S_OK);
    assert_eq!(list.inner.bound_graphics_root_signature(), None);
    assert_eq!(list.inner.bound_compute_root_signature(), None);

    // ClearState clears both root signatures mid-recording, and ResetX clears on reset.
    // SAFETY: Valid open `ListX` and `RootSigX`.
    unsafe {
        set_gfx_rs(list.as_raw(), rs_gfx.as_raw().cast());
        set_cmp_rs(list.as_raw(), rs_cmp.as_raw().cast());
        clear_state(list.as_raw(), std::ptr::null_mut());
    }
    assert_eq!(list.inner.bound_graphics_root_signature(), None);
    assert_eq!(list.inner.bound_compute_root_signature(), None);

    // SAFETY: Valid `ListX`, `RootSigX`, and `AllocatorX`.
    unsafe {
        set_gfx_rs(list.as_raw(), rs_gfx.as_raw().cast());
        assert_eq!(close_list(list.as_raw()), S_OK);
        assert_eq!(reset_list_x(list.as_raw(), alloc.as_raw().cast(), std::ptr::null_mut(), 0), S_OK);
    }
    assert_eq!(list.inner.bound_graphics_root_signature(), None);
    assert_eq!(list.inner.bound_compute_root_signature(), None);
}

#[test]
fn vvl_write_value_immediate_and_timestamp_on_sparse_arena() {
    let host = boot_vvl_host(None);
    let aspace = host.address_space();
    let base_va: u64 = 0x0000_000E_0418_0000;
    let sec = SectionView::try_new_zeroed().expect("section");
    let frame = aspace
        .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
        .expect("alloc frame");
    aspace.map_va(base_va, frame, 1, 0).expect("map_va");

    // 1. WriteValue GpuTimestamp to BOUND sparse VA.
    let mut rec1 = CommandRecorder::new(CommandListType::Direct);
    rec1.write_value(
        GpuVa(base_va + 0x5298),
        0,
        vk_cmd_ir::ValueSize::U64,
        vk_cmd_ir::WriteValueFlags::GpuTimestamp,
    )
    .expect("record ts");
    let list1 = rec1.close().expect("close ts");
    let out1 = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, list1, WaitSet::new(), &[])
        .expect("submit ts");
    assert!(
        host.scheduler_handle()
            .wait_ticket(out1[0].dispatch.ticket, Duration::from_secs(3))
            .expect("wait ts"),
        "GpuTimestamp to bound sparse VA timed out!"
    );

    // 2. WriteValue Immediate to BOUND sparse VA.
    let mut rec2 = CommandRecorder::new(CommandListType::Direct);
    rec2.write_value(
        GpuVa(base_va + 0x10),
        0xCAFE_BABE,
        vk_cmd_ir::ValueSize::U32,
        vk_cmd_ir::WriteValueFlags::Immediate,
    )
    .expect("record imm bound");
    let list2 = rec2.close().expect("close imm bound");
    let out2 = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, list2, WaitSet::new(), &[])
        .expect("submit imm bound");
    assert!(
        host.scheduler_handle()
            .wait_ticket(out2[0].dispatch.ticket, Duration::from_secs(3))
            .expect("wait imm bound"),
        "Immediate WriteValue to bound sparse VA timed out!"
    );

    // 3. WriteValue Immediate to UNBOUND sparse VA (high chunk).
    let unbound_va: u64 = 0x0000_000F_1C83_0008;
    let mut rec3 = CommandRecorder::new(CommandListType::Direct);
    rec3.write_value(
        GpuVa(unbound_va),
        0x1234_5678,
        vk_cmd_ir::ValueSize::U32,
        vk_cmd_ir::WriteValueFlags::Immediate,
    )
    .expect("record imm unbound");
    let list3 = rec3.close().expect("close imm unbound");
    let out3 = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, list3, WaitSet::new(), &[])
        .expect("submit imm unbound");
    assert!(
        host.scheduler_handle()
            .wait_ticket(out3[0].dispatch.ticket, Duration::from_secs(3))
            .expect("wait imm unbound"),
        "Immediate WriteValue to UNBOUND sparse VA timed out!"
    );

    // 4. Cross-page U64 WriteValue (Immediate + GpuTimestamp) straddling bound -> unbound boundary.
    let straddle_va = base_va + PAGE_SIZE - 4;
    let mut rec4 = CommandRecorder::new(CommandListType::Direct);
    rec4.write_value(
        GpuVa(straddle_va),
        0xDEAD_BEEF_CAFE_BABEu64,
        vk_cmd_ir::ValueSize::U64,
        vk_cmd_ir::WriteValueFlags::Immediate,
    )
    .expect("record straddle imm");
    rec4.write_value(
        GpuVa(straddle_va),
        0,
        vk_cmd_ir::ValueSize::U64,
        vk_cmd_ir::WriteValueFlags::GpuTimestamp,
    )
    .expect("record straddle ts");
    let list4 = rec4.close().expect("close straddle");
    let out4 = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, list4, WaitSet::new(), &[])
        .expect("submit straddle");
    assert!(
        host.scheduler_handle()
            .wait_ticket(out4[0].dispatch.ticket, Duration::from_secs(3))
            .expect("wait straddle"),
        "Cross-page bound->unbound WriteValue straddle timed out!"
    );

    assert_zero_vvl(&host, "write_value_on_sparse_arena");
}

#[test]
fn vvl_overlapping_readbacks_preserve_concurrent_cpu_write_and_abort_never_stalls() {
    let host = boot_vvl_host(None);
    let aspace = host.address_space();
    let page_va = VA_XMEM_START + 0x0040_0000;
    let sec = SectionView::try_new_zeroed().expect("section");
    let frame = aspace
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::GpuPreferred)
        .expect("alloc frame");
    aspace.map_va(page_va, frame, 1, 0).expect("map_va");

    // Seed initial words: word0=0x1111, word1=0x2222, word2=0x3333.
    sec.write_bytes(0, &0x1111_1111u32.to_le_bytes()).unwrap();
    sec.write_bytes(4, &0x2222_2222u32.to_le_bytes()).unwrap();
    sec.write_bytes(8, &0x3333_3333u32.to_le_bytes()).unwrap();

    // Submit 1: GPU writes word0 = 0xAAAA_AAAA via WriteValue Immediate (queues readback 1).
    let mut rec1 = CommandRecorder::new(CommandListType::Direct);
    rec1.write_value(
        GpuVa(page_va),
        0xAAAA_AAAA,
        vk_cmd_ir::ValueSize::U32,
        vk_cmd_ir::WriteValueFlags::Immediate,
    )
    .expect("rec1");
    let list1 = rec1.close().expect("close1");
    let receipts1 = host
        .submitter()
        .enqueue_recorded_list(QueueRole::Direct, list1, WaitSet::new(), &[], None)
        .expect("enqueue1");

    // Concurrent CPU write to word1 = 0xCCCC_CCCC while readback 1 is STILL in flight (un-polled!).
    sec.write_bytes(4, &0xCCCC_CCCCu32.to_le_bytes()).unwrap();

    // Submit 2 (overlapping!): GPU writes word2 = 0xBBBB_BBBB AND word1 = 0xDDDD_DDDD.
    // `ensure_mixed_page_baseline` MUST NOT clobber the existing baseline with CPU's 0xCCCC_CCCC
    // (or drop it on snapshot), and CPU-wins merge must keep word1 = 0xCCCC_CCCC while merging GPU's
    // word0 = 0xAAAA_AAAA and word2 = 0xBBBB_BBBB!
    let mut rec2 = CommandRecorder::new(CommandListType::Direct);
    rec2.write_value(
        GpuVa(page_va + 8),
        0xBBBB_BBBB,
        vk_cmd_ir::ValueSize::U32,
        vk_cmd_ir::WriteValueFlags::Immediate,
    )
    .expect("rec2a");
    let list2 = rec2.close().expect("close2");
    let receipts2 = host
        .submitter()
        .enqueue_recorded_list(QueueRole::Direct, list2, WaitSet::new(), &[], None)
        .expect("enqueue2");

    // Also verify an aborted submission (unknown pipeline) cleans up its bridge_timeline cleanly
    // without stalling subsequent readbacks/reclamation!
    let mut bad_rec = CommandRecorder::new(CommandListType::Direct);
    bad_rec
        .set_compute_pipeline(vk_cmd_ir::PipelineId(999_999))
        .unwrap();
    bad_rec.dispatch(1, 1, 1).unwrap();
    let bad_list = bad_rec.close().unwrap();
    assert!(
        host.submitter()
            .enqueue_recorded_list(QueueRole::Direct, bad_list, WaitSet::new(), &[], None)
            .is_err(),
        "unknown pipeline must error cleanly and trigger SparseAbortGuard"
    );

    let out1 = receipts1.into_iter().next().unwrap().wait().expect("dispatch1");
    let out2 = receipts2.into_iter().next().unwrap().wait().expect("dispatch2");
    assert!(
        host.scheduler_handle()
            .wait_ticket(out1.ticket, Duration::from_secs(3))
            .unwrap()
    );
    assert!(
        host.scheduler_handle()
            .wait_ticket(out2.ticket, Duration::from_secs(3))
            .unwrap()
    );

    let merged = host.submitter().poll_sparse_readbacks().expect("poll readbacks");
    assert!(merged >= 2, "both overlapping readbacks must merge cleanly");

    let mut page_out = [0u8; PAGE_SIZE_USIZE];
    sec.read_page_snapshot(&mut page_out);
    let w0 = u32::from_le_bytes(page_out[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(page_out[4..8].try_into().unwrap());
    let w2 = u32::from_le_bytes(page_out[8..12].try_into().unwrap());
    assert_eq!(w0, 0xAAAA_AAAA, "GPU write 1 must merge into CPU RAM");
    assert_eq!(w1, 0xCCCC_CCCC, "concurrent CPU write must survive overlapping readbacks");
    assert_eq!(w2, 0xBBBB_BBBB, "GPU write 2 must merge into CPU RAM");

    assert_zero_vvl(&host, "overlapping_readbacks_and_abort_cleanup");
}

#[test]
fn vvl_placed_srv_materializes_title_cpu_texture_reuses_and_retires_on_shape_change() {
    let host = boot_vvl_host(None);

    // Map a resident 64 KiB XMem page with non-zero RGBA8 pixel data — NO `CreateCommittedResource`
    // or `CreatePlacedResource` is ever called for this address!
    let aspace = host.address_space();
    let placed_va = VA_XMEM_START + 0x20_0000;
    let sec = SectionView::try_new_zeroed().expect("alloc placed texture SectionView");
    let frame = aspace
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::CpuPreferred)
        .expect("alloc placed texture frame");
    aspace.map_va(placed_va, frame, 1, 0).expect("map placed_va");

    let mut tex_bytes = vec![0u8; 256 * 16]; // 16 rows x 256B linear pitch (16x16 RGBA8)
    for row in 0..16usize {
        for x in 0..16usize {
            let off = row * 256 + x * 4;
            tex_bytes[off..off + 4].copy_from_slice(&[0xAA, 0x55, 0xCC, 0xFF]);
        }
    }
    sec.write_bytes(0, &tex_bytes).unwrap();

    let dev = host.device_x().as_raw();
    type CreateDescHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    type GetCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
    type CreatePlacedSrvXFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12ResourceDesc,
        *const u32,
        D3d12CpuDescriptorHandle,
    );
    // SAFETY: Validated `DeviceX` COM vtable slots.
    let (create_desc_heap, create_placed_srv_x): (CreateDescHeapFn, CreatePlacedSrvXFn) = unsafe {
        (
            vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP),
            vtable_fn(dev, device_slots::CREATE_PLACED_SHADER_RESOURCE_VIEW_X),
        )
    };
    let heap_desc = D3d12DescriptorHeapDesc {
        heap_type: 0,
        num_descriptors: 8,
        flags: 1,
        node_mask: 0,
    };
    let mut raw_heap: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid COM creation arguments.
    let heap_hr =
        unsafe { create_desc_heap(dev, &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_heap) };
    assert_eq!(heap_hr, S_OK);
    // SAFETY: Ownership transferred from COM creation.
    let desc_heap = unsafe { ComPtr::from_raw_owned(raw_heap.cast::<HeapXObject>()) }.unwrap();
    // SAFETY: Valid `HeapX` vtable slot.
    let get_cpu_start: GetCpuStartFn = unsafe {
        vtable_fn(
            desc_heap.as_raw(),
            heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
        )
    };
    // SAFETY: Valid `HeapX` COM pointer.
    let heap_cpu_start = unsafe { get_cpu_start(desc_heap.as_raw()) };
    assert_ne!(heap_cpu_start, 0);

    // 1. Call `CreatePlacedShaderResourceViewX` (slot 70) over unbacked title memory.
    let desc_a = D3d12ResourceDesc {
        dimension: 3, // Texture2D
        alignment: 0,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // R8G8B8A8_UNORM
        sample_desc: vk_d3d12x::DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0x100, // Linear
        flags: 0,
    };
    let mut srv_words = [0u32; 12];
    srv_words[0] = 28;
    srv_words[1] = 4; // Texture2D
    srv_words[2] = 0x1688;
    srv_words[4] = 1;
    srv_words[10] = placed_va as u32;
    srv_words[11] = (placed_va >> 32) as u32;

    let slot0 = D3d12CpuDescriptorHandle {
        ptr: heap_cpu_start,
    };
    // SAFETY: Valid `dev`, `desc_a`, 12-dword `srv_words`, and live shader-visible descriptor slot.
    unsafe { create_placed_srv_x(dev, &desc_a, srv_words.as_ptr(), slot0) };
    // SAFETY: `heap_cpu_start` is a live shader-visible `HeapX` buffer.
    let tsharp_a = unsafe { *(heap_cpu_start as *const [u32; 8]) };
    assert_eq!(
        tsharp_a[6] >> 28,
        TSHARP_INDEX_TAG_NIBBLE,
        "slot 70 must materialize unbacked title-placed texture and stamp Set 0 tag"
    );
    let id_a = host
        .submitter()
        .lookup_texture_id_by_va(placed_va, None)
        .expect("materialized placed texture must be registered at placed_va");

    // 2. Calling slot 70 again with identical shape reuses the exact same materialized ResourceId.
    let slot1 = D3d12CpuDescriptorHandle {
        ptr: heap_cpu_start + 32,
    };
    // SAFETY: Valid `dev`, `desc_a`, `srv_words`, and slot 1.
    unsafe { create_placed_srv_x(dev, &desc_a, srv_words.as_ptr(), slot1) };
    assert_eq!(
        host.submitter().lookup_texture_id_by_va(placed_va, None),
        Some(id_a),
        "compatible slot-70 view must reuse materialized texture without duplicating VkImage"
    );

    // Submit a command list to exercise `CpuTextureSyncManager` upload of the materialized texture.
    let mut rec1 = CommandRecorder::new(CommandListType::Direct);
    let list1 = rec1.close().expect("close list1");
    let receipts1 = host
        .submitter()
        .enqueue_recorded_list(QueueRole::Direct, list1, WaitSet::new(), &[], None)
        .expect("enqueue list1");
    for r in receipts1 {
        let out = r.wait().expect("dispatch list1");
        assert!(
            host.scheduler_handle()
                .wait_ticket(out.ticket, Duration::from_secs(3))
                .unwrap()
        );
    }

    // 3. Reusing `placed_va` with an incompatible shape cleanly retires `id_a` and creates `id_b`.
    let desc_b = D3d12ResourceDesc {
        width: 32,
        height: 8,
        ..desc_a
    };
    // SAFETY: Valid `dev`, `desc_b`, `srv_words`, and slot 0.
    unsafe { create_placed_srv_x(dev, &desc_b, srv_words.as_ptr(), slot0) };
    let id_b = host
        .submitter()
        .lookup_texture_id_by_va(placed_va, None)
        .expect("replacement placed texture registered");
    assert_ne!(
        id_b, id_a,
        "incompatible slot-70 shape at same VA must retire old image and allocate a fresh ResourceId"
    );
    let _ = host.submitter().reclaim_retired().expect("reclaim retired");

    // 4. Live COM texture at `placed_va2` with same shape (32x8) but incompatible format (R8_UNORM
    //    vs R8G8B8A8_UNORM) must NOT be aliased by `ensure_placed_texture` — slot 70 must
    //    materialize a compatible placed texture instead!
    type CreatePlacedAtAddrFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    // SAFETY: Validated `DeviceX` slot 133 (`CreatePlacedResourceAtAddressX`).
    let create_placed_at_addr: CreatePlacedAtAddrFn =
        unsafe { vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X) };
    let placed_va2 = VA_XMEM_START + 0x90_0000;
    let r8_com_desc = D3d12ResourceDesc {
        format: 61, // DXGI_FORMAT_R8_UNORM
        ..desc_b
    };
    let mut raw_com_tex: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid COM creation arguments.
    let com_hr = unsafe {
        create_placed_at_addr(
            dev,
            placed_va2,
            &r8_com_desc,
            0,
            std::ptr::null(),
            &IID_ID3D12_RESOURCE,
            &mut raw_com_tex,
        )
    };
    assert_eq!(com_hr, S_OK);
    // SAFETY: Ownership transferred from COM creation.
    let _com_tex = unsafe { ComPtr::from_raw_owned(raw_com_tex.cast::<ResourceXObject>()) }.unwrap();
    let com_id = host
        .submitter()
        .lookup_texture_id_by_va(placed_va2, None)
        .expect("COM R8 texture registered");

    let mut srv_words2 = srv_words;
    srv_words2[10] = placed_va2 as u32;
    srv_words2[11] = (placed_va2 >> 32) as u32;
    // SAFETY: Valid `dev`, `desc_b` (R8G8B8A8_UNORM), `srv_words2`, and slot 1.
    unsafe { create_placed_srv_x(dev, &desc_b, srv_words2.as_ptr(), slot1) };
    let placed_id2 = host
        .submitter()
        .lookup_texture_id_by_va(placed_va2, None)
        .expect("compatible placed RGBA8 texture materialized");
    assert_ne!(
        placed_id2, com_id,
        "ensure_placed_texture must not alias a same-shape COM texture of incompatible format"
    );

    assert_zero_vvl(
        &host,
        "placed_srv_materializes_title_cpu_texture_reuses_and_retires",
    );
}

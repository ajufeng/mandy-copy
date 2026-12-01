//! Live Vulkan 1.3/1.4 + VVL + SyncVal integration test for unified-memory CPU-owned (`TitleCpu`)
//! texture synchronization (`CpuTextureSyncManager`) in `vk-hle-bridge`:
//! 1. **Linear `0x100`**: `CreatePlacedResourceAtAddressX` linear `R8_UNORM` texture placed in
//!    guest XMem -> GPU upload (Fast Path A zero-copy sparse-arena DMA when `SparseArena` is
//!    mounted, staged Path B otherwise) -> `CopyTextureRegion` into host-mapped readback buffer ->
//!    exact pixel verification (plus live dirty-page re-upload when `SparseArena` is mounted),
//!    **0 VVL/SyncVal errors**.
//! 2. **Swizzled `0x10a` (`Sw64KbD`)**: `CreatePlacedResourceAtAddressX` swizzled `R8G8B8A8_UNORM`
//!    texture populated in tiled layout in `AddressSpace` -> detiled staged upload -> exact
//!    byte-for-byte RGBA pixel verification, **0 VVL/SyncVal errors**.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use vk_backend::{DeviceSelection, QueueRole, SurfaceMode, ValidationMode};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, CopyTextureRegionDesc, GpuVa, ResourceId,
    TextureCopyLocation, TextureShape, TextureSubresourceFootprint,
};
use vk_d3d12x::{
    D3d12ResourceDesc, DeviceXObject, DxgiSampleDesc, Guid, HResult, IID_ID3D12_RESOURCE,
    ResourceXObject, S_OK, device_slots, resource_slots, vtable_fn,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_memory::{PAGE_SIZE_USIZE, SectionView, VA_XMEM_START, WritePolicy};
use vk_scheduler::WaitSet;
use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

type FnCreatePlacedAtAddrX = unsafe extern "win64" fn(
    *mut DeviceXObject,
    u64,
    *const D3d12ResourceDesc,
    u32,
    *const c_void,
    *const Guid,
    *mut *mut c_void,
) -> HResult;

type FnResourceMap =
    unsafe extern "win64" fn(*mut ResourceXObject, u32, *const c_void, *mut *mut c_void) -> HResult;

fn boot_vvl_host() -> VulkanRuntimeHost {
    let cfg = RuntimeConfig {
        app_name: "step2-cpu-tex-sync-vvl".to_owned(),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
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

fn create_placed_at_va(
    dev_ptr: *mut DeviceXObject,
    va: u64,
    desc: &D3d12ResourceDesc,
) -> (*mut ResourceXObject, ResourceId) {
    // SAFETY: `dev_ptr` is a live `ID3D12DeviceX` COM object from `VulkanRuntimeHost`.
    let create_fn: FnCreatePlacedAtAddrX = unsafe {
        vtable_fn(
            dev_ptr,
            device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X,
        )
    };
    let mut raw: *mut c_void = ptr::null_mut();
    // SAFETY: Valid COM pointer, descriptor, and IID.
    let hr = unsafe {
        create_fn(
            dev_ptr,
            va,
            desc,
            0,
            ptr::null(),
            &IID_ID3D12_RESOURCE,
            &mut raw,
        )
    };
    assert_eq!(hr, S_OK, "CreatePlacedResourceAtAddressX must succeed");
    assert!(!raw.is_null());
    let res = raw.cast::<ResourceXObject>();
    // SAFETY: `res` was just created by `CreatePlacedResourceAtAddressX`.
    let id = unsafe { (*res).inner.id };
    (res, id)
}

fn read_mapped_resource(res: *mut ResourceXObject, len: usize) -> Vec<u8> {
    // SAFETY: Standard `ID3D12Resource::Map` vtable slot.
    let map_fn: FnResourceMap = unsafe { vtable_fn(res, resource_slots::MAP) };
    let mut mapped: *mut c_void = ptr::null_mut();
    // SAFETY: `res` is a live host-visible buffer resource.
    let hr = unsafe { map_fn(res, 0, ptr::null(), &mut mapped) };
    assert_eq!(hr, S_OK, "ID3D12Resource::Map must succeed");
    assert!(!mapped.is_null(), "readback buffer must be host-mapped");
    // SAFETY: Caller ensures `len <= buffer_size` and GPU is idle before readback.
    unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), len).to_vec() }
}

fn release_resource(res: *mut ResourceXObject) {
    if res.is_null() {
        return;
    }
    // SAFETY: Standard COM slot 2 `IUnknown::Release`.
    let rel: unsafe extern "win64" fn(*mut ResourceXObject) -> u32 = unsafe { vtable_fn(res, 2) };
    // SAFETY: `res` is a live COM object owned by the test.
    unsafe {
        let _ = rel(res);
    }
}

#[test]
fn vvl_cpu_texture_sync_linear_fast_path_and_swizzled_detile() {
    let host = boot_vvl_host();
    let aspace = host.address_space();
    let dev_ptr = host.device_x().as_void_ptr().cast::<DeviceXObject>();

    let linear_va = VA_XMEM_START + 0x10_0000;
    let swizzled_va = VA_XMEM_START + 0x20_0000;
    let readback_va = VA_XMEM_START + 0x30_0000;

    let linear_sec = SectionView::try_new_zeroed().expect("linear sec");
    let swizzled_sec = SectionView::try_new_zeroed().expect("swizzled sec");
    let readback_sec = SectionView::try_new_zeroed().expect("readback sec");

    let linear_frame = aspace
        .allocate_physical_frame(Some(Arc::clone(&linear_sec)), true, WritePolicy::CpuPreferred)
        .expect("linear frame");
    let swizzled_frame = aspace
        .allocate_physical_frame(
            Some(Arc::clone(&swizzled_sec)),
            true,
            WritePolicy::CpuPreferred,
        )
        .expect("swizzled frame");
    let readback_frame = aspace
        .allocate_physical_frame(
            Some(Arc::clone(&readback_sec)),
            true,
            WritePolicy::CpuPreferred,
        )
        .expect("readback frame");

    aspace.map_va(linear_va, linear_frame, 1, 0).expect("map linear");
    aspace
        .map_va(swizzled_va, swizzled_frame, 1, 0)
        .expect("map swizzled");
    aspace
        .map_va(readback_va, readback_frame, 1, 0)
        .expect("map readback");

    // Host-mapped readback buffer at `readback_va` (`CopyTextureRegion` resolves `footprint.buffer_va`).
    let rb_desc = D3d12ResourceDesc {
        dimension: 1, // BUFFER
        alignment: 0x10000,
        width: PAGE_SIZE_USIZE as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1, // ROW_MAJOR
        flags: 0,
    };
    let (rb_res, rb_id) = create_placed_at_va(dev_ptr, readback_va, &rb_desc);

    // -------------------------------------------------------------------------
    // 1. Linear `0x100` TitleCpu R8_UNORM texture (64x16)
    // -------------------------------------------------------------------------
    let lin_layout = SurfaceLayout::compute(SurfaceDesc {
        dimension: SurfaceDimension::Tex2d,
        width: 64,
        height: 16,
        depth_or_layers: 1,
        mip_levels: 1,
        element_bytes: 1,
        block_dim: 1,
        samples: 1,
        swizzle: SwizzleMode::Linear,
    })
    .expect("linear layout");
    let lin_pitch = lin_layout.mips[0].pitch as usize;
    let mut lin_initial = vec![0u8; lin_layout.total_bytes as usize];
    for y in 0..16usize {
        for x in 0..64usize {
            lin_initial[y * lin_pitch + x] = ((x * 3 + y * 11 + 7) & 0xFF) as u8;
        }
    }
    linear_sec.write_bytes(0, &lin_initial).expect("write linear v1");

    let lin_tex_desc = D3d12ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0x10000,
        width: 64,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 61,     // DXGI_FORMAT_R8_UNORM
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0x100,  // D3D12XBOX_TEXTURE_LAYOUT_LINEAR
        flags: 0,       // TitleCpu
    };
    let (lin_res, lin_id) = create_placed_at_va(dev_ptr, linear_va, &lin_tex_desc);

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: rb_id,
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(readback_va),
                dxgi_format: 61,
                width: 64,
                height: 16,
                depth: 1,
                row_pitch: 256,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: lin_id,
            subresource_index: 0,
            shape: TextureShape {
                dxgi_format: 61,
                width: 64,
                height: 16,
                depth_or_array: 1,
                mip_levels: 1,
                is_volume: false,
            },
        },
        src_box: None,
    })
    .expect("record linear copy");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, rec.close().unwrap(), WaitSet::new(), &[])
        .expect("submit linear copy");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let snap = read_mapped_resource(rb_res, 256 * 16);
    for y in 0..16usize {
        for x in 0..64usize {
            let expected = ((x * 3 + y * 11 + 7) & 0xFF) as u8;
            let got = snap[y * 256 + x];
            assert_eq!(got, expected, "Linear initial sync mismatch at ({x},{y})");
        }
    }
    assert_zero_vvl(&host, "CpuTextureSync linear initial upload");

    // When live SparseArena is mounted (real sparse-capable GPU), also verify automatic dirty-page
    // re-upload via `AddressSpace::dirty_bitset()`.
    if host.sparse_heap_base() != 0 {
        let mut lin_updated = vec![0u8; lin_layout.total_bytes as usize];
        for y in 0..16usize {
            for x in 0..64usize {
                lin_updated[y * lin_pitch + x] = ((x ^ (y * 17) ^ 0x5A) & 0xFF) as u8;
            }
        }
        linear_sec.write_bytes(0, &lin_updated).expect("write linear v2");
        aspace.dirty_bitset().set(linear_frame.id);

        let mut rec_upd = CommandRecorder::new(CommandListType::Direct);
        rec_upd
            .copy_texture_region(CopyTextureRegionDesc {
                dst: TextureCopyLocation::PlacedFootprint {
                    resource: rb_id,
                    footprint: TextureSubresourceFootprint {
                        buffer_va: GpuVa(readback_va),
                        dxgi_format: 61,
                        width: 64,
                        height: 16,
                        depth: 1,
                        row_pitch: 256,
                    },
                },
                dst_origin: [0, 0, 0],
                src: TextureCopyLocation::Subresource {
                    resource: lin_id,
                    subresource_index: 0,
                    shape: TextureShape {
                        dxgi_format: 61,
                        width: 64,
                        height: 16,
                        depth_or_array: 1,
                        mip_levels: 1,
                        is_volume: false,
                    },
                },
                src_box: None,
            })
            .expect("record updated linear copy");
        host.submitter()
            .submit_recorded_list(
                QueueRole::Direct,
                rec_upd.close().unwrap(),
                WaitSet::new(),
                &[],
            )
            .expect("submit updated linear copy");
        assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

        let snap2 = read_mapped_resource(rb_res, 256 * 16);
        for y in 0..16usize {
            for x in 0..64usize {
                let expected = ((x ^ (y * 17) ^ 0x5A) & 0xFF) as u8;
                let got = snap2[y * 256 + x];
                assert_eq!(got, expected, "Linear dirty re-upload mismatch at ({x},{y})");
            }
        }
        assert_zero_vvl(&host, "CpuTextureSync linear live dirty update");
    }

    // -------------------------------------------------------------------------
    // 2. Swizzled `0x10a` (Sw64KbD) TitleCpu R8G8B8A8_UNORM texture (64x64)
    // -------------------------------------------------------------------------
    let sw_layout = SurfaceLayout::compute(SurfaceDesc {
        dimension: SurfaceDimension::Tex2d,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        mip_levels: 1,
        element_bytes: 4,
        block_dim: 1,
        samples: 1,
        swizzle: SwizzleMode::Sw64KbD,
    })
    .expect("sw64kb_d layout");
    let mut linear_rgba = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let off = (y * 64 + x) * 4;
            linear_rgba[off] = (x * 4) as u8;
            linear_rgba[off + 1] = (y * 4) as u8;
            linear_rgba[off + 2] = ((x ^ y) * 3) as u8;
            linear_rgba[off + 3] = 0xFF;
        }
    }
    let mut tiled_rgba = vec![0u8; sw_layout.total_bytes as usize];
    sw_layout
        .tile_subresource(&linear_rgba, 0, 0, &mut tiled_rgba)
        .expect("tile sw64kb_d");
    swizzled_sec
        .write_bytes(0, &tiled_rgba)
        .expect("write swizzled bytes");

    let sw_tex_desc = D3d12ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0x10000,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,     // DXGI_FORMAT_R8G8B8A8_UNORM
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0x10a,  // D3D12XBOX_TEXTURE_LAYOUT_64KB_D_SWIZZLE
        flags: 0,       // TitleCpu
    };
    let (sw_res, sw_id) = create_placed_at_va(dev_ptr, swizzled_va, &sw_tex_desc);

    let mut rec_sw = CommandRecorder::new(CommandListType::Direct);
    rec_sw
        .copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(readback_va),
                    dxgi_format: 28,
                    width: 64,
                    height: 64,
                    depth: 1,
                    row_pitch: 256,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: sw_id,
                subresource_index: 0,
                shape: TextureShape {
                    dxgi_format: 28,
                    width: 64,
                    height: 64,
                    depth_or_array: 1,
                    mip_levels: 1,
                    is_volume: false,
                },
            },
            src_box: None,
        })
        .expect("record swizzled copy");
    host.submitter()
        .submit_recorded_list(
            QueueRole::Direct,
            rec_sw.close().unwrap(),
            WaitSet::new(),
            &[],
        )
        .expect("submit swizzled copy");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let snap_sw = read_mapped_resource(rb_res, 64 * 64 * 4);
    assert_eq!(
        &snap_sw[..],
        &linear_rgba[..],
        "Sw64KbD detiled pixels must match original linear RGBA image byte-for-byte"
    );
    assert_zero_vvl(&host, "CpuTextureSync Sw64KbD detiled upload");

    release_resource(sw_res);
    release_resource(lin_res);
    release_resource(rb_res);
    assert!(host.wait_idle(Duration::from_secs(5)).expect("final idle"));
    assert_zero_vvl(&host, "CpuTextureSync teardown");
}

#[test]
fn vvl_cpu_texture_sync_in_aperture_fast_path_and_async_copy_isolation() {
    let host = boot_vvl_host();
    let aspace = host.address_space();
    let dev_ptr = host.device_x().as_void_ptr().cast::<DeviceXObject>();

    // In-aperture guest VAs (`256 MiB`, strictly inside Lavapipe's 2 GiB sparse arena as well
    // as 512 GiB desktop arenas) so Fast Path A (`try_build_linear_sparse_upload`) executes live.
    let fast_a_va = 0x1000_0000u64;
    let fast_b_va = 0x1010_0000u64;
    let rb_va = VA_XMEM_START + 0x40_0000;

    let sec_a = SectionView::try_new_zeroed().expect("sec_a");
    let sec_b = SectionView::try_new_zeroed().expect("sec_b");
    let sec_rb = SectionView::try_new_zeroed().expect("sec_rb");

    let frame_a = aspace
        .allocate_physical_frame(Some(Arc::clone(&sec_a)), true, WritePolicy::CpuPreferred)
        .expect("frame_a");
    let frame_b = aspace
        .allocate_physical_frame(Some(Arc::clone(&sec_b)), true, WritePolicy::CpuPreferred)
        .expect("frame_b");
    let frame_rb = aspace
        .allocate_physical_frame(Some(Arc::clone(&sec_rb)), true, WritePolicy::CpuPreferred)
        .expect("frame_rb");

    aspace.map_va(fast_a_va, frame_a, 1, 0).expect("map fast_a");
    aspace.map_va(fast_b_va, frame_b, 1, 0).expect("map fast_b");
    aspace.map_va(rb_va, frame_rb, 1, 0).expect("map rb");

    let rb_desc = D3d12ResourceDesc {
        dimension: 1,
        alignment: 0x10000,
        width: PAGE_SIZE_USIZE as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0,
    };
    let (rb_res, rb_id) = create_placed_at_va(dev_ptr, rb_va, &rb_desc);

    let layout = SurfaceLayout::compute(SurfaceDesc {
        dimension: SurfaceDimension::Tex2d,
        width: 64,
        height: 16,
        depth_or_layers: 1,
        mip_levels: 1,
        element_bytes: 1,
        block_dim: 1,
        samples: 1,
        swizzle: SwizzleMode::Linear,
    })
    .expect("linear layout");
    let pitch = layout.mips[0].pitch as usize;

    let mut data_a_v1 = vec![0u8; layout.total_bytes as usize];
    let mut data_b = vec![0u8; layout.total_bytes as usize];
    for y in 0..16usize {
        for x in 0..64usize {
            data_a_v1[y * pitch + x] = ((x + y * 5 + 1) & 0xFF) as u8;
            data_b[y * pitch + x] = ((x * 7 + y * 3 + 0x20) & 0xFF) as u8;
        }
    }
    sec_a.write_bytes(0, &data_a_v1).expect("write a v1");
    sec_b.write_bytes(0, &data_b).expect("write b");

    let tex_desc = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0x10000,
        width: 64,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 61, // DXGI_FORMAT_R8_UNORM
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0x100,
        flags: 0,
    };
    let (res_a, id_a) = create_placed_at_va(dev_ptr, fast_a_va, &tex_desc);
    let (res_b, id_b) = create_placed_at_va(dev_ptr, fast_b_va, &tex_desc);

    // 1. AsyncCopy referencing ONLY `id_a` must sync `id_a` (via Fast Path A) and leave `id_b`
    //    untouched (NOT stranded in `TRANSFER_SRC_OPTIMAL`).
    let mut rec_copy = CommandRecorder::new(CommandListType::Copy);
    rec_copy
        .copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(rb_va),
                    dxgi_format: 61,
                    width: 64,
                    height: 16,
                    depth: 1,
                    row_pitch: 256,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: id_a,
                subresource_index: 0,
                shape: TextureShape {
                    dxgi_format: 61,
                    width: 64,
                    height: 16,
                    depth_or_array: 1,
                    mip_levels: 1,
                    is_volume: false,
                },
            },
            src_box: None,
        })
        .expect("record async copy a");
    host.submitter()
        .submit_recorded_list(
            QueueRole::AsyncCopy,
            rec_copy.close().unwrap(),
            WaitSet::new(),
            &[],
        )
        .expect("submit async copy a");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle 1"));

    let snap_a1 = read_mapped_resource(rb_res, 256 * 16);
    assert_eq!(snap_a1[0], 1, "AsyncCopy Fast Path A initial pixel mismatch");
    assert_zero_vvl(&host, "AsyncCopy Fast Path A");

    // 2. Direct submit referencing `id_b` verifies `id_b` remained dirty after `AsyncCopy`
    //    and uploads cleanly via Fast Path A.
    let mut rec_b = CommandRecorder::new(CommandListType::Direct);
    rec_b
        .copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(rb_va),
                    dxgi_format: 61,
                    width: 64,
                    height: 16,
                    depth: 1,
                    row_pitch: 256,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: id_b,
                subresource_index: 0,
                shape: TextureShape {
                    dxgi_format: 61,
                    width: 64,
                    height: 16,
                    depth_or_array: 1,
                    mip_levels: 1,
                    is_volume: false,
                },
            },
            src_box: None,
        })
        .expect("record direct copy b");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, rec_b.close().unwrap(), WaitSet::new(), &[])
        .expect("submit direct copy b");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle 2"));

    let snap_b = read_mapped_resource(rb_res, 256 * 16);
    assert_eq!(
        snap_b[0], 0x20,
        "unrelated texture B must remain dirty after AsyncCopy and upload cleanly on Direct"
    );
    assert_zero_vvl(&host, "Direct Fast Path A after AsyncCopy");

    // 3. Mutate `frame_a` in place and verify live Fast Path A dirty re-upload via `SparseArena`.
    let mut data_a_v2 = vec![0u8; layout.total_bytes as usize];
    for y in 0..16usize {
        for x in 0..64usize {
            data_a_v2[y * pitch + x] = (((x * 2) ^ y ^ 0xA5) & 0xFF) as u8;
        }
    }
    sec_a.write_bytes(0, &data_a_v2).expect("write a v2");
    aspace.dirty_bitset().set(frame_a.id);

    let mut rec_a2 = CommandRecorder::new(CommandListType::Direct);
    rec_a2
        .copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(rb_va),
                    dxgi_format: 61,
                    width: 64,
                    height: 16,
                    depth: 1,
                    row_pitch: 256,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: id_a,
                subresource_index: 0,
                shape: TextureShape {
                    dxgi_format: 61,
                    width: 64,
                    height: 16,
                    depth_or_array: 1,
                    mip_levels: 1,
                    is_volume: false,
                },
            },
            src_box: None,
        })
        .expect("record direct copy a v2");
    host.submitter()
        .submit_recorded_list(
            QueueRole::Direct,
            rec_a2.close().unwrap(),
            WaitSet::new(),
            &[],
        )
        .expect("submit direct copy a v2");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle 3"));

    let snap_a2 = read_mapped_resource(rb_res, 256 * 16);
    assert_eq!(snap_a2[0], 0xA5, "Fast Path A dirty re-upload mismatch");
    assert_zero_vvl(&host, "Fast Path A live dirty re-upload");

    release_resource(res_b);
    release_resource(res_a);
    release_resource(rb_res);
    assert!(host.wait_idle(Duration::from_secs(5)).expect("final idle 2"));
    assert_zero_vvl(&host, "Fast Path A + AsyncCopy teardown");
}

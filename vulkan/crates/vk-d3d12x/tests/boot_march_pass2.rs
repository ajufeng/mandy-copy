//! Clean-room regression tests for Boot-Driven Bring-Up Pass 2 (`vk-d3d12x`):
//! - `DeviceX` slot 61 (`CreateSamplerX`): 108-byte 27-dword console sampler ABI when
//!   `console_extended_descriptor_heap` is active vs 52-byte PC `D3D12_SAMPLER_DESC` fallback
//! - `DeviceX` slot 13 (`CheckFeatureSupport`): P1 feature tags `5..=40` (`FORMAT_INFO`,
//!   `GPU_VIRTUAL_ADDRESS_SUPPORT`, `SHADER_MODEL`, `OPTIONS1..11`, `ARCHITECTURE1`,
//!   `ROOT_SIGNATURE`, `SHADER_CACHE`, `COMMAND_QUEUE_PRIORITY`, `EXISTING_HEAPS`,
//!   `SERIALIZATION`, `CROSS_NODE`, `DISPLAYABLE`, `PROTECTED_RESOURCE_SESSION_*`)

use std::ffi::c_void;

use vk_d3d12x::abi::{device_slots, heap_slots, vtable_fn};
use vk_d3d12x::com::ComPtr;
use vk_d3d12x::device::{DeviceXObject, create_device_x};
use vk_d3d12x::objects::HeapXObject;
use vk_d3d12x::state::DeviceRuntimeConfig;
use vk_d3d12x::types::{
    D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc, D3d12SamplerDesc, E_INVALIDARG, E_NOTIMPL,
    Guid, HResult, IID_ID3D12_DESCRIPTOR_HEAP, S_OK,
};
use vk_d3d12x::decode_console_sampler_desc;

#[test]
fn create_sampler_x_decodes_108b_console_struct_and_preserves_52b_pc_mode() {
    type CreateHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type HeapStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
    type CreateSamplerFn =
        unsafe extern "win64" fn(*mut DeviceXObject, *const c_void, D3d12CpuDescriptorHandle);

    // 1. Direct unit verification of 27-dword (108-byte) console sampler decoder.
    let mut console_words = [0u32; 27];
    console_words[0] = 0;
    console_words[1] = 2; // mag anisotropic
    console_words[2] = 2; // min anisotropic
    console_words[3] = 2; // mip linear
    console_words[5] = 0; // standard comparison reduction when compare in 2..=7
    console_words[6] = 3; // address U = CLAMP
    console_words[7] = 2; // address V = MIRROR
    console_words[8] = 1; // address W = WRAP
    console_words[9] = 1.0f32.to_bits();
    console_words[10] = 8.0f32.to_bits();
    console_words[11] = 0.5f32.to_bits();
    console_words[13] = 4; // max_anisotropy = 4
    console_words[16] = 4; // LESS_EQUAL
    console_words[17] = 1.0f32.to_bits();
    console_words[18] = 0.5f32.to_bits();
    console_words[19] = 0.25f32.to_bits();
    console_words[20] = 1.0f32.to_bits();

    let decoded = decode_console_sampler_desc(&console_words);
    assert_eq!(decoded.address_u, 3);
    assert_eq!(decoded.address_v, 2);
    assert_eq!(decoded.address_w, 1);
    assert_eq!(decoded.max_anisotropy, 4);
    assert_eq!(decoded.comparison_func, 4);
    assert!((decoded.min_lod - 1.0).abs() < 1e-6);
    assert!((decoded.max_lod - 8.0).abs() < 1e-6);
    assert!((decoded.mip_lod_bias - 0.5).abs() < 1e-6);

    // Non-anisotropic linear filter clamps max_anisotropy to 1.
    let mut linear_words = console_words;
    linear_words[1] = 1;
    linear_words[2] = 1;
    assert_eq!(decode_console_sampler_desc(&linear_words).max_anisotropy, 1);

    // 2. Console-extended mode via slot 61 writes the exact same 16-byte S# as PC CreateSampler.
    let dev_console = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_console.as_raw();
    dev_console
        .inner
        .state
        .set_console_extended_descriptor_heap(true);

    let heap_desc = D3d12DescriptorHeapDesc {
        heap_type: 1, // SAMPLER
        num_descriptors: 8,
        flags: 1,
        node_mask: 0,
    };
    let mut heap_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: Exercising `DeviceX` vtable slot 14 on valid stack descriptor.
    unsafe {
        let create_heap: CreateHeapFn = vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP);
        assert_eq!(
            create_heap(dev, &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut heap_raw),
            S_OK
        );
    }
    // SAFETY: `create_heap` returned `S_OK` with a freshly owned `HeapXObject`.
    let heap = unsafe { ComPtr::from_raw_owned(heap_raw.cast::<HeapXObject>()) }.expect("heap");
    // SAFETY: Calling scalar console slot 9 (`GetCPUDescriptorHandleForHeapStart`).
    let start_va = unsafe {
        let get_start: HeapStartFn =
            vtable_fn(heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        get_start(heap.as_raw())
    };
    assert_ne!(start_va, 0);

    // SAFETY: `console_words` is a 108-byte console sampler descriptor for console-extended device.
    unsafe {
        let create_sampler_x: CreateSamplerFn = vtable_fn(dev, device_slots::CREATE_SAMPLER_X);
        create_sampler_x(
            dev,
            console_words.as_ptr().cast(),
            D3d12CpuDescriptorHandle { ptr: start_va },
        );
        let create_sampler_pc: CreateSamplerFn = vtable_fn(dev, device_slots::CREATE_SAMPLER);
        create_sampler_pc(
            dev,
            (&raw const decoded).cast(),
            D3d12CpuDescriptorHandle { ptr: start_va + 16 },
        );
    }
    // SAFETY: Both 16-byte S# slots lie inside the live host-backed sampler heap.
    let (slot0, slot1) = unsafe {
        let s0 = (start_va as *const [u32; 4]).read_unaligned();
        let s1 = ((start_va + 16) as *const [u32; 4]).read_unaligned();
        (s0, s1)
    };
    assert_ne!(slot0, [0u32; 4]);
    assert_eq!(slot0, slot1);

    // 3. Non-console (PC) mode: slot 61 safely reads a 52-byte `D3d12SamplerDesc` without over-read.
    let dev_pc = create_device_x(DeviceRuntimeConfig::default());
    let mut pc_heap_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: Exercising PC-mode `CreateDescriptorHeap` + slot 61 on 52-byte `D3d12SamplerDesc`.
    unsafe {
        let create_heap: CreateHeapFn =
            vtable_fn(dev_pc.as_raw(), device_slots::CREATE_DESCRIPTOR_HEAP);
        assert_eq!(
            create_heap(
                dev_pc.as_raw(),
                &heap_desc,
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut pc_heap_raw
            ),
            S_OK
        );
    }
    // SAFETY: `create_heap` returned `S_OK`.
    let pc_heap =
        unsafe { ComPtr::from_raw_owned(pc_heap_raw.cast::<HeapXObject>()) }.expect("pc heap");
    // SAFETY: Valid `HeapXObject`.
    let pc_start = unsafe {
        let get_start: HeapStartFn = vtable_fn(
            pc_heap.as_raw(),
            heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
        );
        get_start(pc_heap.as_raw())
    };
    let pc_desc = D3d12SamplerDesc {
        filter: 0x15, // MIN_MAG_MIP_LINEAR
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: -0.25,
        max_anisotropy: 8,
        comparison_func: 2,
        border_color: [0.0, 0.0, 0.0, 1.0],
        min_lod: 0.0,
        max_lod: 12.0,
    };
    // SAFETY: PC mode reads exactly `size_of::<D3d12SamplerDesc>()` (52 bytes).
    unsafe {
        let create_sampler_x: CreateSamplerFn =
            vtable_fn(dev_pc.as_raw(), device_slots::CREATE_SAMPLER_X);
        create_sampler_x(
            dev_pc.as_raw(),
            (&raw const pc_desc).cast(),
            D3d12CpuDescriptorHandle { ptr: pc_start },
        );
        let create_sampler_pc: CreateSamplerFn =
            vtable_fn(dev_pc.as_raw(), device_slots::CREATE_SAMPLER);
        create_sampler_pc(
            dev_pc.as_raw(),
            (&raw const pc_desc).cast(),
            D3d12CpuDescriptorHandle { ptr: pc_start + 16 },
        );
    }
    // SAFETY: Both 16-byte S# slots lie inside the live host-backed sampler heap.
    let (pc0, pc1) = unsafe {
        let s0 = (pc_start as *const [u32; 4]).read_unaligned();
        let s1 = ((pc_start + 16) as *const [u32; 4]).read_unaligned();
        (s0, s1)
    };
    assert_ne!(pc0, [0u32; 4]);
    assert_eq!(pc0, pc1);
}

#[test]
fn check_feature_support_covers_p1_tags_5_through_40() {
    type CheckFeatFn =
        unsafe extern "win64" fn(*mut DeviceXObject, u32, *mut c_void, u32) -> HResult;

    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();
    // SAFETY: Reading slot 13 (`CheckFeatureSupport`) from valid `DeviceXObject`.
    let check_feat: CheckFeatFn = unsafe { vtable_fn(dev, device_slots::CHECK_FEATURE_SUPPORT) };

    // FORMAT_INFO (5): RGBA8 (28) -> 1 plane, D24S8 (45) -> 2 planes.
    let mut fmt_info = [28u32, 0u32];
    // SAFETY: 8-byte stack buffer matches `D3D12_FEATURE_DATA_FORMAT_INFO`.
    assert_eq!(unsafe { check_feat(dev, 5, fmt_info.as_mut_ptr().cast(), 8) }, S_OK);
    assert_eq!(fmt_info[1] & 0xFF, 1);
    fmt_info = [45, 0];
    // SAFETY: Valid 8-byte stack buffer.
    assert_eq!(unsafe { check_feat(dev, 5, fmt_info.as_mut_ptr().cast(), 8) }, S_OK);
    assert_eq!(fmt_info[1] & 0xFF, 2);

    // GPU_VIRTUAL_ADDRESS_SUPPORT (6): 40-bit per-resource & per-process.
    let mut va_sup = [0u32; 2];
    // SAFETY: Valid 8-byte stack buffer.
    assert_eq!(unsafe { check_feat(dev, 6, va_sup.as_mut_ptr().cast(), 8) }, S_OK);
    assert_eq!(va_sup, [40, 40]);

    // SHADER_MODEL (7): clamps requested SM 6.8 down to SM 6.6 (0x66).
    let mut sm = 0x68u32;
    // SAFETY: Valid 4-byte stack buffer.
    assert_eq!(unsafe { check_feat(dev, 7, (&raw mut sm).cast(), 4) }, S_OK);
    assert_eq!(sm, 0x66);

    // D3D12_OPTIONS1 (8): WaveOps=1, WaveLaneCountMin=32, WaveLaneCountMax=64.
    let mut opts1 = [0u32; 6];
    // SAFETY: Valid 24-byte stack buffer.
    assert_eq!(unsafe { check_feat(dev, 8, opts1.as_mut_ptr().cast(), 24) }, S_OK);
    assert_eq!(opts1[0], 1);
    assert_eq!(opts1[1], 32);
    assert_eq!(opts1[2], 64);

    // ROOT_SIGNATURE (12): clamps v1.2 (3) to v1.1 (2).
    let mut rs_ver = 3u32;
    // SAFETY: Valid 4-byte stack buffer.
    assert_eq!(unsafe { check_feat(dev, 12, (&raw mut rs_ver).cast(), 4) }, S_OK);
    assert_eq!(rs_ver, 2);

    // ARCHITECTURE1 (16): node 0 reports UMA=1, CacheCoherentUMA=1; node 1 rejected.
    let mut arch1 = [0u32; 5];
    // SAFETY: Valid 20-byte stack buffer.
    assert_eq!(unsafe { check_feat(dev, 16, arch1.as_mut_ptr().cast(), 20) }, S_OK);
    assert_eq!(arch1[2], 1);
    assert_eq!(arch1[3], 1);
    arch1[0] = 1;
    assert_eq!(
        // SAFETY: Valid 20-byte stack buffer with non-zero node index.
        unsafe { check_feat(dev, 16, arch1.as_mut_ptr().cast(), 20) },
        E_INVALIDARG
    );

    // OPTIONS2..11 + SHADER_CACHE + EXISTING_HEAPS + SERIALIZATION + CROSS_NODE + DISPLAYABLE.
    for &(tag, bytes) in &[
        (10u32, 8u32),
        (18, 8),
        (19, 4),
        (20, 12),
        (21, 20),
        (22, 4),
        (23, 12),
        (24, 8),
        (25, 8),
        (27, 12),
        (28, 8),
        (30, 20),
        (31, 16),
        (32, 8),
        (33, 8),
        (34, 16),
        (36, 4),
        (37, 24),
        (39, 8),
        (40, 4),
    ] {
        let mut buf = [0u32; 8];
        assert_eq!(
            // SAFETY: `buf` is 32 bytes >= `bytes`.
            unsafe { check_feat(dev, tag, buf.as_mut_ptr().cast(), bytes) },
            S_OK,
            "feature tag {tag} must succeed"
        );
    }

    // Unknown feature tag still returns E_NOTIMPL.
    let mut scratch = [0u32; 4];
    assert_eq!(
        // SAFETY: Valid 16-byte buffer.
        unsafe { check_feat(dev, 999, scratch.as_mut_ptr().cast(), 16) },
        E_NOTIMPL
    );
}

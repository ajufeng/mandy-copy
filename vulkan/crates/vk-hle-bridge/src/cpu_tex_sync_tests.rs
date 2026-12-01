//! Clean-room unit tests for [`super::CpuTextureSyncManager`]:
//! - `resolve_va` remaining-bytes bounds guard (must NOT mistake 48-bit BDA for remaining span).
//! - `AsyncCopy` filtered dirty drain (leaves unrelated sampled textures queued for `Direct`).

use super::*;
use ash::vk::Handle;
use vk_d3d12x::DxgiSampleDesc;
use vk_replay::ReplayBufferBinding;

fn linear_tex_desc(width: u64, height: u32) -> D3d12ResourceDesc {
    D3d12ResourceDesc {
        dimension: 3,
        alignment: 0x10000,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 61, // R8_UNORM
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0x100, // Linear
        flags: 0,      // TitleCpu
    }
}

#[test]
fn linear_sparse_upload_rejects_short_remaining_bytes_even_with_large_bda() {
    let mut resources = ReplayResourceTable::new(true);
    let guest_va = 0x0000_000E_1000_0000u64;
    // Bind a small buffer span (512 bytes) with a large 48-bit BDA (0xFFFF_FF7F_0000_0000).
    // A 64x16 linear R8_UNORM surface needs >= 4096 bytes; `try_build_linear_sparse_upload`
    // MUST reject it (forcing Path B) rather than mistaking the BDA for `remaining_bytes`.
    resources.insert_buffer(
        ResourceId(99),
        ReplayBufferBinding {
            buffer: vk::Buffer::from_raw(1),
            offset: 0,
            size: 512,
            device_address: 0xFFFF_FF7F_0000_0000,
            guest_va: GpuVa(guest_va),
        },
    );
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
    .expect("layout");
    assert!(layout.total_bytes > 512);
    let entry = CpuTextureEntry {
        resource_id: ResourceId(1),
        guest_va,
        layout,
        image: vk::Image::from_raw(2),
        aspects: vk::ImageAspectFlags::COLOR,
        mip_levels: 1,
        array_layers: 1,
        supports_sampled: true,
    };
    assert!(
        try_build_linear_sparse_upload(&entry, &resources).is_none(),
        "short remaining_bytes must fall back to Path B despite large 48-bit BDA"
    );
}

#[test]
fn async_copy_filtered_drain_preserves_unrelated_dirty_textures_for_direct() {
    let mgr = CpuTextureSyncManager::new();
    let desc = linear_tex_desc(64, 16);
    let va_a = 0x0000_000E_2000_0000u64;
    let va_b = 0x0000_000E_2001_0000u64;
    mgr.register_texture(
        ResourceId(10),
        &desc,
        GpuVa(va_a),
        vk::Image::from_raw(10),
        vk::ImageAspectFlags::COLOR,
        1,
        1,
        true,
        true,
    );
    mgr.register_texture(
        ResourceId(20),
        &desc,
        GpuVa(va_b),
        vk::Image::from_raw(20),
        vk::ImageAspectFlags::COLOR,
        1,
        1,
        true,
        true,
    );

    // AsyncCopy referencing only ResourceId(10) drains 10 and leaves 20 queued for Direct.
    let mut only_a = FxHashSet::default();
    only_a.insert(ResourceId(10));
    let drained_copy = mgr.mark_and_drain_dirty(&[va_a, va_b], Some(&only_a));
    assert_eq!(drained_copy.len(), 1);
    assert_eq!(drained_copy[0].resource_id, ResourceId(10));

    // Subsequent Direct submission drains remaining ResourceId(20) even with empty dirty_pages.
    let drained_direct = mgr.mark_and_drain_dirty(&[], None);
    assert_eq!(drained_direct.len(), 1);
    assert_eq!(drained_direct[0].resource_id, ResourceId(20));
}

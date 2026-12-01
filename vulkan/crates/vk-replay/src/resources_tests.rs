use super::*;
use ash::vk::Handle;

#[test]
fn layout_overlay_ignores_recreated_image_under_same_resource_id() {
    let id = ResourceId(42);
    let mk = |raw| ReplayImageBinding {
        image: vk::Image::from_raw(raw),
        format: vk::Format::R8G8B8A8_UNORM,
        dxgi_format: 28,
        aspects: vk::ImageAspectFlags::COLOR,
        extent: vk::Extent3D {
            width: 64,
            height: 64,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        is_volume: false,
        simultaneous_access: false,
        sampled_in_general: false,
        presentable: false,
    };
    let mut table = ReplayResourceTable::new(false);
    table.insert_image(id, mk(0x1001), vk::ImageLayout::UNDEFINED);
    let mut overlay = ImageLayoutOverlay::new(false);
    {
        let mut acc = LayoutAccess::Overlay {
            base: &table,
            overlay: &mut overlay,
        };
        acc.set(
            id,
            0,
            0,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        );
        assert_eq!(
            acc.get(id, 0, 0, vk::ImageAspectFlags::COLOR),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        );
    }
    table.remove_resource(id);
    table.insert_image(id, mk(0x2002), vk::ImageLayout::UNDEFINED);
    overlay.apply_to(&mut table);
    assert_eq!(
        table.layouts.get(id, 0, 0, vk::ImageAspectFlags::COLOR),
        vk::ImageLayout::UNDEFINED,
        "stale overlay from destroyed VkImage must not clobber recreated image layout"
    );
}

#[test]
fn resolve_va_bounded_and_bda_use_binary_search_and_bound_sparse_page_walk() {
    let page_sz = vk_memory::PAGE_SIZE;
    let chunk_sz = 16 * page_sz;
    let heap_base = 0x1_0000_0000u64;

    // Insert 8 chunks intentionally out of order to verify sorting + O(log N) binary search.
    let mut chunks = Vec::new();
    for i in [5u64, 1, 7, 0, 3, 6, 2, 4] {
        let guest_start = i * chunk_sz;
        chunks.push(ReplayBufferBinding {
            buffer: vk::Buffer::from_raw(0x100 + i),
            offset: 0,
            size: chunk_sz,
            guest_va: GpuVa(guest_start),
            device_address: heap_base + guest_start,
        });
    }

    let mut pages_set = FxHashSet::default();
    // Bind pages 0..16 in chunk 0 and pages 0..16 in chunk 3 (chunk 3 starts at 3 * chunk_sz).
    for p in 0..16u64 {
        pages_set.insert(p * page_sz);
        pages_set.insert(3 * chunk_sz + p * page_sz);
    }
    let pages = Arc::new(RwLock::new(pages_set));

    let mut table = ReplayResourceTable::new(false);
    table.set_sparse_arena_chunks(heap_base, chunks);
    table.set_bound_sparse_pages(Arc::clone(&pages));

    // Bounded lookup for 1 byte stops at the end of the first page (never walks all 16 pages).
    let va0 = GpuVa(3 * chunk_sz + 128);
    let (buf, off, bda, avail) = table
        .resolve_va_bounded(va0, 1)
        .expect("bound chunk 3 VA must resolve");
    assert_eq!(buf, vk::Buffer::from_raw(0x103));
    assert_eq!(off, 128);
    assert_eq!(bda, heap_base + va0.0);
    assert_eq!(avail, page_sz - 128);

    // Cross-page bounded lookup walks only as many pages as needed to cover `max_bytes`.
    let va_edge = GpuVa(3 * chunk_sz + page_sz - 16);
    let (_, _, _, avail_edge) = table
        .resolve_va_bounded(va_edge, 64)
        .expect("cross-page bound VA must resolve");
    assert_eq!(avail_edge, 16 + page_sz);

    // Full `resolve_va` still reports the full contiguous bound span inside the chunk.
    let (_, _, _, full_avail) = table
        .resolve_va(va0)
        .expect("full resolve_va must resolve");
    assert_eq!(full_avail, chunk_sz - 128);

    // `resolve_bda` resolves bound pages and rejects unbound pages cleanly.
    assert_eq!(table.resolve_bda(va0), Some(heap_base + va0.0));
    let unbound_va = GpuVa(2 * chunk_sz + 64);
    assert!(table.sparse_arena_contains(unbound_va));
    assert_eq!(table.resolve_va_bounded(unbound_va, 64), None);
    assert_eq!(table.resolve_bda(unbound_va), None);
}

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

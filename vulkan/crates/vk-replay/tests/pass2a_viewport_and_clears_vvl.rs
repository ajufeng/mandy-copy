//! Live Vulkan 1.3 + VVL + SyncVal tests for Pass 2A:
//! 1. D3D12 clip-space Y-up viewport negative-height flip, zero-size viewport 1×1 + empty scissor
//!    clamping, scissor recovery, and depth-bounds `[0.0, 1.0]` clamping.
//! 2. Deferred whole-target RTV + DSV clears with NO intervening draw landing in VRAM across
//!    `OMSetRenderTargets` switches, `CopyTextureRegion`, and command-segment end.

mod common;

use std::sync::Arc;

use ash::vk;
use vk_backend::{PipelineLayoutMode, QueueRole};
use vk_cmd_ir::{
    ClearDepthStencilFlags, CommandListType, CommandRecorder, CopyTextureRegionDesc,
    DepthStencilView, DepthStencilViewFlags, GpuVa, PipelineBindPoint, PipelineId,
    PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, VertexBufferView, Viewport,
};
use vk_pipelines::VertexInputDesc;
use vk_replay::{ReplayContext, ReplayRecorder, ReplayResourceTable};

use common::{
    LiveTestEnv, TEST_VB_VS_SPIRV, TestCmdBuffer, TestGraphicsBundle, TestImage,
    make_host_bda_buffer,
};

#[test]
fn vvl_viewport_y_flip_renders_d3d_yup_triangle_right_side_up_and_zero_viewport_is_clean() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };

    let vi = VertexInputDesc {
        bindings: vec![vk::VertexInputBindingDescription {
            binding: 0,
            stride: 16,
            input_rate: vk::VertexInputRate::VERTEX,
        }]
        .into(),
        attributes: vec![vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 0,
        }]
        .into(),
        binding_divisors: Default::default(),
        use_dynamic_vertex_input: false,
    };
    let bundle = TestGraphicsBundle::build(
        Arc::clone(&env.device),
        PipelineLayoutMode::Auto,
        TEST_VB_VS_SPIRV,
        vi,
    );
    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        bundle.unified_layout.tier(),
        Some(&bundle.unified_layout),
    )
    .unwrap();

    // 3 triangles in D3D clip space (Y-up: +1 = top of framebuffer, -1 = bottom):
    // - verts 0..3: TOP half (`y in [+0.25, +1.0]`) -> RED
    // - verts 3..6: fullscreen (`y in [-1.0, +1.0]`) -> drawn with ZERO-SIZE viewport (must be discarded!)
    // - verts 6..9: BOTTOM half (`y in [-1.0, -0.25]`) -> BLUE (after restoring valid viewport!)
    let verts: [[f32; 4]; 9] = [
        // Top half (D3D +Y -> framebuffer top rows y=0..2)
        [-1.0, 0.25, 0.5, 1.0],
        [1.0, 0.25, 0.5, 1.0],
        [0.0, 1.0, 0.5, 1.0],
        // Fullscreen (for zero-size viewport draw — must rasterize 0 pixels!)
        [-1.0, -1.0, 0.5, 1.0],
        [3.0, -1.0, 0.5, 1.0],
        [-1.0, 3.0, 0.5, 1.0],
        // Bottom half (D3D -Y -> framebuffer bottom rows y=5..7)
        [-1.0, -0.25, 0.5, 1.0],
        [1.0, -0.25, 0.5, 1.0],
        [0.0, -1.0, 0.5, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let (mut vb_buf, vb_binding) =
        make_host_bda_buffer(Arc::clone(&env.device), vb_bytes.len() as u64, 0x10_0000);
    vb_buf.write_bytes(0, &vb_bytes).unwrap();

    let rtv_img = TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let (readback, rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x20_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), vb_binding);
    resources.insert_buffer(ResourceId(3), rb_b);
    resources.insert_pipeline(PipelineId(1), bundle.entry());

    let rtv = RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let full_vp = Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let zero_vp = Viewport {
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
        min_depth: -0.5,
        max_depth: 2.0,
    };

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_viewports(&[full_vp]).unwrap();
    rec.set_scissors(&[ScissorRect {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    }])
    .unwrap();
    // Exercise out-of-range depth bounds clamping to `[0.0, 1.0]` (`VUID-00600`/`00601`).
    rec.set_depth_bounds(-0.5, 1.5).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x10_0000),
            size_bytes: vb_bytes.len() as u32,
            stride_bytes: 16,
        }],
    )
    .unwrap();

    // Draw 1: Top-half D3D Y-up triangle in RED.
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // Draw 2: Fullscreen GREEN triangle under ZERO-SIZE viewport (must NOT emit VVL error or paint!).
    rec.set_viewports(&[zero_vp]).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 3, 0).unwrap();

    // Draw 3: Restore valid 8×8 viewport WITHOUT calling `set_scissors` again; draw bottom-half BLUE.
    rec.set_viewports(&[full_vp]).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Graphics,
        0,
        &[0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
    )
    .unwrap();
    rec.draw(3, 1, 6, 0).unwrap();

    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(3),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x20_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(1),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();

    let list = rec.close().unwrap();
    let mut replay = ReplayRecorder::new(bundle.unified_layout.tier());
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb.cmd` is recording and all resources are live.
    let _segs = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb.cmd, QueueRole::Direct, &mut resources, &list)
            .unwrap()
    };
    cb.end();
    env.submit_and_wait(cb.cmd);

    let pixels = readback.read_bytes(0, 8 * 8 * 4).unwrap();
    let px = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 8 + x) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
    };

    // Row 1 (top of framebuffer, y=1, x=4) MUST be RED (D3D Y-up +Y landed at top!).
    assert_eq!(px(4, 1), [255, 0, 0, 255], "D3D +Y triangle must render at top of framebuffer");
    // Row 6 (bottom of framebuffer, y=6, x=4) MUST be BLUE (D3D -Y landed at bottom, scissor recovered!).
    assert_eq!(
        px(4, 6),
        [0, 0, 255, 255],
        "D3D -Y triangle must render at bottom after zero-viewport scissor recovery"
    );
    // Middle band (y=3..=4, x=4) MUST remain BLACK (proving zero-size GREEN draw rasterized 0 pixels!).
    assert_eq!(px(4, 3), [0, 0, 0, 255], "zero-size viewport draw must not paint pixels");
    assert_eq!(px(4, 4), [0, 0, 0, 255], "zero-size viewport draw must not paint pixels");

    env.assert_zero_vvl_errors("viewport Y-flip, zero-size viewport clamping, and depth-bounds clamping");
}

#[test]
fn vvl_deferred_clear_without_draw_lands_on_rt_switch_copy_and_segment_end() {
    let Some(env) = LiveTestEnv::try_create() else {
        return;
    };

    let mut ctx = ReplayContext::new(
        Arc::clone(&env.device),
        vk_backend::PipelineLayoutTier::Full160,
        None,
    )
    .unwrap();

    let rtv_a_img =
        TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let rtv_b_img =
        TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let dsv_a_img = TestImage::new_depth_stencil(Arc::clone(&env.device), 8, 8);

    let (color_rb, color_rb_b) = make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x30_0000);
    let (color_b_rb, color_b_rb_b) =
        make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x31_0000);
    let (depth_rb, _depth_rb_b) =
        make_host_bda_buffer(Arc::clone(&env.device), 8 * 8 * 4, 0x32_0000);
    let (stencil_rb, _stencil_rb_b) =
        make_host_bda_buffer(Arc::clone(&env.device), 8 * 8, 0x33_0000);

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(10), rtv_a_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_a_img.view_binding(ResourceId(10)));
    resources.insert_image(ResourceId(11), rtv_b_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_b_img.view_binding(ResourceId(11)));
    resources.insert_image(ResourceId(12), dsv_a_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(dsv_a_img.view_binding(ResourceId(12)));
    resources.insert_buffer(ResourceId(20), color_rb_b);
    resources.insert_buffer(ResourceId(21), color_b_rb_b);

    let rtv_a = RenderTargetView {
        resource: ResourceId(10),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let rtv_b = RenderTargetView {
        resource: ResourceId(11),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let dsv_a = DepthStencilView {
        resource: ResourceId(12),
        base_va: GpuVa(0),
        dxgi_format: 20,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags::default(),
    };

    let readback_ds = |img: &TestImage, res: &mut ReplayResourceTable| -> (Vec<f32>, Vec<u8>) {
        let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
        let raw = env.device.raw();
        let d_old = res
            .layouts
            .get(ResourceId(12), 0, 0, vk::ImageAspectFlags::DEPTH);
        let s_old = res
            .layouts
            .get(ResourceId(12), 0, 0, vk::ImageAspectFlags::STENCIL);
        let barriers = if res.layouts.separate_depth_stencil() && d_old != s_old {
            vec![
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(d_old)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(img.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    ),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(s_old)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(img.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::STENCIL)
                            .level_count(1)
                            .layer_count(1),
                    ),
            ]
        } else {
            vec![
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(d_old)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(img.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                            .level_count(1)
                            .layer_count(1),
                    ),
            ]
        };
        res.layouts.set_range(
            ResourceId(12),
            0,
            1,
            0,
            1,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        let d_reg = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::DEPTH)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: 8,
                height: 8,
                depth: 1,
            })];
        let s_reg = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::STENCIL)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: 8,
                height: 8,
                depth: 1,
            })];
        // SAFETY: `cb.cmd` is recording outside dynamic rendering and buffers are host-visible.
        unsafe {
            raw.cmd_pipeline_barrier2(cb.cmd, &dep);
            raw.cmd_copy_image_to_buffer(
                cb.cmd,
                img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_rb.raw(),
                &d_reg,
            );
            raw.cmd_copy_image_to_buffer(
                cb.cmd,
                img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                stencil_rb.raw(),
                &s_reg,
            );
        }
        cb.end();
        env.submit_and_wait(cb.cmd);

        let d_bytes = depth_rb.read_bytes(0, 8 * 8 * 4).unwrap();
        let depths: Vec<f32> = d_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let stencils = stencil_rb.read_bytes(0, 8 * 8).unwrap();
        (depths, stencils)
    };

    // --- Sub-case A & C: RTV + DSV clear with NO draw -> immediate OMSetRenderTargets switch,
    //     followed by RTV_B clear with NO draw -> immediate CopyTextureRegion! ---
    let mut rec1 = CommandRecorder::new(CommandListType::Direct);
    rec1.set_render_targets(&[rtv_a], Some(dsv_a)).unwrap();
    rec1.clear_render_target(rtv_a, [0.0, 1.0, 0.0, 1.0], &[]).unwrap();
    rec1.clear_depth_stencil(
        dsv_a,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: true,
        },
        0.25,
        0x5A,
        &[],
    )
    .unwrap();
    // Immediate RT switch without any draw — MUST flush rtv_a + dsv_a clears!
    rec1.set_render_targets(&[rtv_b], None).unwrap();
    // Folded clear on rtv_b followed immediately by CopyTextureRegion (NO draw!) — MUST flush!
    rec1.clear_render_target(rtv_b, [1.0, 0.0, 1.0, 1.0], &[]).unwrap();
    rec1.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(21),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x31_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(11),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();
    rec1.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(20),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x30_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(10),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();

    let list1 = rec1.close().unwrap();
    let mut replay = ReplayRecorder::new(vk_backend::PipelineLayoutTier::Full160);
    let cb1 = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb1.cmd` is recording and all resources are live.
    let _ = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb1.cmd, QueueRole::Direct, &mut resources, &list1)
            .unwrap()
    };
    cb1.end();
    env.submit_and_wait(cb1.cmd);

    let rgba_a = color_rb.read_bytes(0, 8 * 8 * 4).unwrap();
    for &chunk in rgba_a.as_chunks::<4>().0 {
        assert_eq!(chunk, [0, 255, 0, 255], "RTV_A deferred clear must land on RT switch");
    }
    let rgba_b = color_b_rb.read_bytes(0, 8 * 8 * 4).unwrap();
    for &chunk in rgba_b.as_chunks::<4>().0 {
        assert_eq!(chunk, [255, 0, 255, 255], "RTV_B deferred clear must land before CopyTextureRegion");
    }
    let (depths1, stencils1) = readback_ds(&dsv_a_img, &mut resources);
    assert!(depths1.iter().all(|&d| (d - 0.25).abs() < 1e-6), "DSV_A depth clear 0.25 must land");
    assert!(stencils1.iter().all(|&s| s == 0x5A), "DSV_A stencil clear 0x5A must land");

    // --- Sub-case B: RTV + DSV clear with NO draw and NO RT switch -> immediate segment end! ---
    let mut rec2 = CommandRecorder::new(CommandListType::Direct);
    rec2.set_render_targets(&[rtv_a], Some(dsv_a)).unwrap();
    rec2.clear_render_target(rtv_a, [0.0, 0.0, 1.0, 1.0], &[]).unwrap();
    rec2.clear_depth_stencil(
        dsv_a,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: true,
        },
        0.75,
        0xA5,
        &[],
    )
    .unwrap();
    let list2 = rec2.close().unwrap();

    let cb2 = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb2.cmd` is recording and all resources are live.
    let _ = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb2.cmd, QueueRole::Direct, &mut resources, &list2)
            .unwrap()
    };
    cb2.end();
    env.submit_and_wait(cb2.cmd);

    // Read back `rtv_a` via a separate command list to confirm segment-end flushed the clear.
    let mut rec3 = CommandRecorder::new(CommandListType::Direct);
    rec3.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(20),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(0x30_0000),
                dxgi_format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 8 * 4,
            },
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(10),
            subresource_index: 0,
            shape: TextureShape::flat_2d(28, 8, 8, 1),
        },
        src_box: None,
    })
    .unwrap();
    let list3 = rec3.close().unwrap();
    let cb3 = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb3.cmd` is recording.
    let _ = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb3.cmd, QueueRole::Direct, &mut resources, &list3)
            .unwrap()
    };
    cb3.end();
    env.submit_and_wait(cb3.cmd);

    let rgba_a2 = color_rb.read_bytes(0, 8 * 8 * 4).unwrap();
    for &chunk in rgba_a2.as_chunks::<4>().0 {
        assert_eq!(chunk, [0, 0, 255, 255], "RTV_A deferred clear must land at segment end");
    }
    let (depths2, stencils2) = readback_ds(&dsv_a_img, &mut resources);
    assert!(depths2.iter().all(|&d| (d - 0.75).abs() < 1e-6), "DSV_A depth clear 0.75 must land at segment end");
    assert!(stencils2.iter().all(|&s| s == 0xA5), "DSV_A stencil clear 0xA5 must land at segment end");

    // --- Sub-case D: Depth-only deferred clear (NO draw) -> RT switch preserves stencil `0xA5`! ---
    let mut rec4 = CommandRecorder::new(CommandListType::Direct);
    rec4.set_render_targets(&[rtv_a], Some(dsv_a)).unwrap();
    rec4.clear_depth_stencil(
        dsv_a,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: false,
        },
        0.125,
        0xFF, // ignored because clear_stencil=false
        &[],
    )
    .unwrap();
    rec4.set_render_targets(&[rtv_b], None).unwrap();
    let list4 = rec4.close().unwrap();
    let cb4 = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb4.cmd` is recording and all resources are live.
    let _ = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb4.cmd, QueueRole::Direct, &mut resources, &list4)
            .unwrap()
    };
    cb4.end();
    env.submit_and_wait(cb4.cmd);

    let (depths3, stencils3) = readback_ds(&dsv_a_img, &mut resources);
    assert!(
        depths3.iter().all(|&d| (d - 0.125).abs() < 1e-6),
        "depth-only deferred clear 0.125 must land on RT switch"
    );
    assert!(
        stencils3.iter().all(|&s| s == 0xA5),
        "depth-only deferred clear must preserve existing stencil 0xA5"
    );

    // --- Sub-case E: Stencil-only deferred clear (NO draw) -> segment end preserves depth `0.125`! ---
    let mut rec5 = CommandRecorder::new(CommandListType::Direct);
    rec5.set_render_targets(&[rtv_a], Some(dsv_a)).unwrap();
    rec5.clear_depth_stencil(
        dsv_a,
        ClearDepthStencilFlags {
            clear_depth: false,
            clear_stencil: true,
        },
        0.99, // ignored because clear_depth=false
        0x3C,
        &[],
    )
    .unwrap();
    let list5 = rec5.close().unwrap();
    let cb5 = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb5.cmd` is recording and all resources are live.
    let _ = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb5.cmd, QueueRole::Direct, &mut resources, &list5)
            .unwrap()
    };
    cb5.end();
    env.submit_and_wait(cb5.cmd);

    let (depths4, stencils4) = readback_ds(&dsv_a_img, &mut resources);
    assert!(
        depths4.iter().all(|&d| (d - 0.125).abs() < 1e-6),
        "stencil-only deferred clear must preserve existing depth 0.125"
    );
    assert!(
        stencils4.iter().all(|&s| s == 0x3C),
        "stencil-only deferred clear 0x3C must land at segment end"
    );

    env.assert_zero_vvl_errors(
        "deferred RTV/DSV (combined, depth-only, stencil-only) clears flushed on RT switch, copy, and segment end",
    );
}

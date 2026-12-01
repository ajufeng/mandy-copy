//! Live Vulkan 1.3/1.4 + VVL + SyncVal test for `VK_EXT_depth_range_unrestricted` conditional
//! depth clamping in `vk-replay` (`SetViewports` + `OMSetDepthBounds`).

mod common;

use std::sync::Arc;

use ash::vk;
use vk_backend::{PipelineLayoutMode, QueueRole};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineId, PrimitiveTopology, RenderTargetView,
    ResourceId, ScissorRect, VertexBufferView, Viewport,
};
use vk_pipelines::VertexInputDesc;
use vk_replay::{
    ReplayContext, ReplayRecorder, ReplayResourceTable, sanitize_depth,
    to_vk_viewport_with_depth_range,
};

use common::{
    LiveTestEnv, TEST_VB_VS_SPIRV, TestCmdBuffer, TestGraphicsBundle, TestImage,
    make_host_bda_buffer,
};

#[test]
fn vvl_depth_range_unrestricted_viewport_and_depth_bounds_replay() {
    // Pure conditional clamping checks (unrestricted vs restricted + NaN/Inf rejection).
    let ext_vp = Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: -0.5,
        max_depth: 1.5,
    };
    let vk_unrestricted = to_vk_viewport_with_depth_range(ext_vp, true);
    assert_eq!(vk_unrestricted.min_depth, -0.5);
    assert_eq!(vk_unrestricted.max_depth, 1.5);
    let vk_restricted = to_vk_viewport_with_depth_range(ext_vp, false);
    assert_eq!(vk_restricted.min_depth, 0.0);
    assert_eq!(vk_restricted.max_depth, 1.0);
    assert_eq!(sanitize_depth(f32::NAN, 0.0, true), 0.0);
    assert_eq!(sanitize_depth(f32::INFINITY, 1.0, true), 1.0);
    assert_eq!(sanitize_depth(f32::NEG_INFINITY, 0.0, false), 0.0);

    // Live VVL + SyncVal replay on Raphael with extended viewport depth `[-0.5, 1.5]` and
    // extended depth bounds `[-0.25, 1.25]` plus non-finite inputs.
    let env = LiveTestEnv::try_create().expect("Raphael VVL test device available");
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

    let verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.5, 1.0],
        [3.0, -1.0, 0.5, 1.0],
        [-1.0, 3.0, 0.5, 1.0],
    ];
    let vb_bytes: Vec<u8> = verts
        .iter()
        .flat_map(|v| v.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let (mut vb_buf, vb_binding) =
        make_host_bda_buffer(Arc::clone(&env.device), vb_bytes.len() as u64, 0x10_0000);
    vb_buf.write_bytes(0, &vb_bytes).unwrap();

    let rtv_img =
        TestImage::new_color(Arc::clone(&env.device), 8, 8, 1, vk::SampleCountFlags::TYPE_1);
    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    resources.insert_image(ResourceId(1), rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(ResourceId(1)));
    resources.insert_buffer(ResourceId(2), vb_binding);
    resources.insert_pipeline(PipelineId(1), bundle.entry());

    let rtv = RenderTargetView {
        resource: ResourceId(1),
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.set_graphics_pipeline(PipelineId(1)).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList)
        .unwrap();
    rec.set_vertex_buffers(
        0,
        &[VertexBufferView {
            va: GpuVa(0x10_0000),
            size_bytes: vb_bytes.len() as u32,
            stride_bytes: 16,
        }],
    )
    .unwrap();
    rec.set_viewports(&[ext_vp]).unwrap();
    rec.set_scissors(&[ScissorRect {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    }])
    .unwrap();
    rec.set_depth_bounds(-0.25, 1.25).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();

    // Non-finite viewport depth & depth bounds must be sanitized safely without VVL errors.
    rec.set_viewports(&[Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: f32::NAN,
        max_depth: f32::INFINITY,
    }])
    .unwrap();
    rec.set_depth_bounds(f32::NEG_INFINITY, f32::NAN).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    let list = rec.close().expect("close list");

    let mut replay = ReplayRecorder::new(bundle.unified_layout.tier());
    let cb = TestCmdBuffer::begin(Arc::clone(&env.device));
    // SAFETY: `cb.cmd` is recording and all resources in `resources` remain alive until submit retires.
    let _segs = unsafe {
        replay
            .replay_list_into_raw_cmd(&mut ctx, cb.cmd, QueueRole::Direct, &mut resources, &list)
            .expect("replay extended depth range list")
    };
    cb.end();
    env.submit_and_wait(cb.cmd);

    assert_eq!(
        env.instance.validation_error_count(),
        0,
        "expected 0 VVL errors for depth_range_unrestricted={} replay: {:?}",
        env.device.caps().depth_range_unrestricted,
        env.instance.validation_errors()
    );
}

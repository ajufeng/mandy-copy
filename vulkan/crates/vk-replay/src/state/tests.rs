use super::*;
use ash::vk::Handle;

#[test]
fn sample_mask_twin_selection_and_fallback() {
    let mut cache = ReplayStateCache::new(PipelineLayoutTier::Full160);
    let base = vk::Pipeline::from_raw(10);
    let twin = vk::Pipeline::from_raw(20);
    let entry = ReplayPipelineEntry {
        base,
        masked_twin: Some(twin),
        rect_list_gs: None,
        sample_mask_failed: false,
        is_mesh: false,
        dynamic_vertex_stride: false,
        primitive_restart_enable: false,
        inline_vb_table: false,
        vertex_binding_mask: 0,
        code_base: 0,
        layout: vk::PipelineLayout::null(),
        push_constant_stages: vk::ShaderStageFlags::ALL_GRAPHICS,
        push_constant_bytes: 160,
    };

    // Default mask 0x0F selects base PSO.
    assert_eq!(cache.select_graphics_pipeline(&entry, false), base);
    // Non-full mask selects masked twin PSO.
    cache.set_sample_mask(0b0101);
    assert_eq!(cache.select_graphics_pipeline(&entry, false), twin);
    // Binding a compute PSO preserves active graphics sample mask.
    cache.set_compute_pipeline(PipelineId(99));
    assert_eq!(cache.quad_mask(), 0b0101);
    // Binding a graphics PSO resets sample mask back to 0x0F.
    cache.set_graphics_pipeline(PipelineId(1));
    assert_eq!(cache.quad_mask(), FULL_QUAD_SAMPLE_MASK);
    assert_eq!(cache.select_graphics_pipeline(&entry, false), base);

    // `sample_mask_failed` falls back cleanly to base PSO even when mask != 0x0F.
    cache.set_sample_mask(0b0011);
    let failed_entry = ReplayPipelineEntry {
        sample_mask_failed: true,
        ..entry
    };
    assert_eq!(cache.select_graphics_pipeline(&failed_entry, false), base);
    assert_eq!(cache.stats.masked_twin_fallbacks, 1);
}

#[test]
fn redundant_viewport_and_scissor_sets_are_elided() {
    let mut cache = ReplayStateCache::new(PipelineLayoutTier::Full160);
    let vp = [Viewport {
        x: 0.0,
        y: 0.0,
        width: 1280.0,
        height: 720.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc = [ScissorRect {
        left: 0,
        top: 0,
        right: 1280,
        bottom: 720,
    }];
    cache.set_viewports(&vp);
    cache.set_viewports(&vp);
    cache.set_scissors(&sc);
    cache.set_scissors(&sc);
    assert_eq!(cache.stats.viewport_elided, 1);
    assert_eq!(cache.stats.scissor_elided, 1);

    let sp = SamplePositionsState {
        num_samples_per_pixel: 4,
        num_pixels: 1,
        positions_packed: [0; 16],
    };
    cache.set_sample_positions(Some(sp));
    assert!(cache.take_sample_positions_dirty());
    assert!(!cache.take_sample_positions_dirty());
    cache.set_sample_positions(Some(sp));
    assert_eq!(cache.stats.sample_positions_elided, 1);
    assert!(!cache.take_sample_positions_dirty());
}

#[test]
fn to_vk_viewport_flips_y_clamps_depth_and_handles_zero_size() {
    let flipped = to_vk_viewport(Viewport {
        x: 10.0,
        y: 20.0,
        width: 1280.0,
        height: 720.0,
        min_depth: -0.25,
        max_depth: 1.5,
    });
    assert_eq!(flipped.x, 10.0);
    assert_eq!(flipped.y, 740.0);
    assert_eq!(flipped.width, 1280.0);
    assert_eq!(flipped.height, -720.0);
    assert_eq!(flipped.min_depth, 0.0);
    assert_eq!(flipped.max_depth, 1.0);

    // Reversed-Z (`min_depth > max_depth`) must be preserved within `[0.0, 1.0]`.
    let rev_z = to_vk_viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 640.0,
        height: 480.0,
        min_depth: 1.0,
        max_depth: 0.0,
    });
    assert_eq!(rev_z.min_depth, 1.0);
    assert_eq!(rev_z.max_depth, 0.0);

    // Zero-sized / negative viewports become a VUID-valid 1x1 placeholder.
    for bad in [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: -4.0,
            height: 8.0,
            min_depth: f32::NAN,
            max_depth: f32::INFINITY,
        },
        Viewport {
            x: 0.0,
            y: f32::MAX,
            width: 8.0,
            height: f32::MAX,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    ] {
        let v = to_vk_viewport(bad);
        assert_eq!(v.x, 0.0);
        assert_eq!(v.y, 0.0);
        assert_eq!(v.width, 1.0);
        assert_eq!(v.height, 1.0);
        assert_eq!(v.min_depth, 0.0);
        assert_eq!(v.max_depth, 1.0);
    }
}

#[test]
fn separate_front_back_stencil_ref_tracks_dirty_state() {
    let mut cache = ReplayStateCache::new(PipelineLayoutTier::Full160);
    assert!(cache.emitted_stencil_dirty);
    cache.emitted_stencil_dirty = false;

    cache.set_stencil_ref(0x33);
    assert_eq!(cache.stencil_ref, Some((0x33, 0x33)));
    assert!(cache.emitted_stencil_dirty);
    cache.emitted_stencil_dirty = false;

    // Redundant same value stays clean.
    cache.set_front_and_back_stencil_ref(0x33, 0x33);
    assert!(!cache.emitted_stencil_dirty);

    // Divergent front/back marks dirty.
    cache.set_front_and_back_stencil_ref(0x12, 0xAB);
    assert_eq!(cache.stencil_ref, Some((0x12, 0xAB)));
    assert!(cache.emitted_stencil_dirty);
}

#[test]
fn depth_range_unrestricted_allows_extended_bounds_and_rejects_non_finite() {
    let ext_vp = Viewport {
        x: 0.0,
        y: 0.0,
        width: 800.0,
        height: 600.0,
        min_depth: -0.5,
        max_depth: 1.5,
    };
    let unrestricted = to_vk_viewport_with_depth_range(ext_vp, true);
    assert_eq!(unrestricted.min_depth, -0.5);
    assert_eq!(unrestricted.max_depth, 1.5);

    let restricted = to_vk_viewport_with_depth_range(ext_vp, false);
    assert_eq!(restricted.min_depth, 0.0);
    assert_eq!(restricted.max_depth, 1.0);

    // Non-finite depth values MUST always be rejected regardless of `depth_range_unrestricted`.
    for unrestricted_flag in [false, true] {
        assert_eq!(sanitize_depth(f32::NAN, 0.0, unrestricted_flag), 0.0);
        assert_eq!(sanitize_depth(f32::INFINITY, 1.0, unrestricted_flag), 1.0);
        assert_eq!(
            sanitize_depth(f32::NEG_INFINITY, 0.0, unrestricted_flag),
            0.0
        );
    }
    assert_eq!(sanitize_depth(-0.5, 0.0, true), -0.5);
    assert_eq!(sanitize_depth(1.5, 1.0, true), 1.5);
    assert_eq!(sanitize_depth(-0.5, 0.0, false), 0.0);
    assert_eq!(sanitize_depth(1.5, 1.0, false), 1.0);
}

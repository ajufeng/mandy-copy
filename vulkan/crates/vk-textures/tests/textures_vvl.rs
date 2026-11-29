//! Live Vulkan 1.3/1.4 + Khronos Validation Layers + Synchronization Validation tests for
//! `vk-textures`.
//!
//! ALWAYS pin Raphael iGPU (NEVER run on RX 7900 XTX):
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-textures --offline -- --nocapture`

use std::sync::Arc;

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{
    BINDING_STORAGE_2D_R32UI, BINDING_STORAGE_2D_R64UI, BindlessAllocator, BindlessConfig,
    ComponentClass, DeviceConfig, EffectiveMinLod, ImageDimension, InstanceConfig,
    PipelineLayoutMode, SurfaceMode, UnifiedPipelineLayout, ValidationMode, VulkanDevice,
    VulkanInstance,
};
use vk_cmd_ir::ResourceId;
use vk_memory::{TextureShape, make_synthetic_texture_key};
use vk_scheduler::{QueueScheduler, SchedulerConfig};
use vk_textures::format::{
    DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
    FormatSupport, dxgi_to_vk, minimal_mutable_format_list, tsharp_index_of,
};
use vk_textures::{
    D16R16ShadowTracker, GpuTexture, GpuTextureCreateInfo, ReadOnlyDsvPolicy, SampledViewDesc,
    ShadowCoherence, ShadowSyncDirection, StreamManager, SurfaceDesc, SurfaceDimension,
    SurfaceLayout, SwizzleMode, TextureError, TextureOwnership, TextureRegistration,
    TextureRegistry, TsharpBindDecision, TsharpSlotRequest, bind_sampled_view, bind_storage_view,
    create_sampled_view, create_storage_r32ui_view, create_storage_r64ui_view, readback_mip,
    select_read_only_dsv_policy, sync_d16_r16_subresource, upload_linear_mip, upload_tiled_mip,
};

fn try_create_vvl_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-textures-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = match VulkanInstance::new(&inst_cfg) {
        Ok(i) => Arc::new(i),
        Err(err) => {
            eprintln!("SKIP: VulkanInstance unavailable: {err}");
            return None;
        }
    };
    if instance.is_validation_active() {
        assert!(
            instance.is_sync_validation_active(),
            "VK_EXT_validation_features Synchronization Validation must be active"
        );
    }
    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        ..DeviceConfig::default()
    };
    let device = match VulkanDevice::new(Arc::clone(&instance), &dev_cfg) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            eprintln!("SKIP: VulkanDevice unavailable: {err}");
            return None;
        }
    };
    eprintln!(
        "vk-textures VVL device: {} (min_lod={}, r64ui={}, hic={}, maint7_sep_ds={}, d16s8={})",
        device.caps().identity.device_name,
        device.caps().image_view_min_lod,
        device.caps().shader_image_atomic_int64,
        device.caps().host_image_copy,
        device.caps().separate_depth_stencil_attachment_access,
        device.caps().d16_unorm_s8_uint_supported,
    );
    Some((instance, device))
}

fn assert_zero_vvl_errors(instance: &VulkanInstance, context: &str) {
    let count = instance.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL / SyncVal errors during {context}, got {count}: {:?}",
        instance.validation_errors()
    );
}

fn make_colored_mip_rgba8(mip: u32, width: u32, height: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            bytes.push(((mip * 37 + 17) & 0xFF) as u8);
            bytes.push(((x * 3 + mip * 11) & 0xFF) as u8);
            bytes.push(((y * 5 + mip * 23) & 0xFF) as u8);
            bytes.push(0xFF);
        }
    }
    bytes
}

#[test]
fn vvl_multi_mip_upload_min_lod_streaming_refill_and_readback() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();

        // Set up Set 0 bindless layout + descriptor set + allocator.
        let bindless_cfg = BindlessConfig::from_capabilities(device.caps());
        let pipeline_layout = UnifiedPipelineLayout::new(
            Arc::clone(&device),
            bindless_cfg.clone(),
            PipelineLayoutMode::Auto,
        )
        .expect("UnifiedPipelineLayout::new");
        let set0 = pipeline_layout.allocate_set0().expect("allocate_set0");
        let mut allocator = BindlessAllocator::new(&bindless_cfg);

        // Create a 64x64 7-mip RGBA8 texture on GPU.
        let mip_levels = 7u32;
        let mut tex = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                mip_levels,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                mutable_formats: SmallVec::new(),
                usage: vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                allow_host_image_copy: true,
            },
        )
        .expect("create 64x64 7-mip GpuTexture");

        // Prepare distinct colored bytes for every mip 0..=6.
        let mip_data: Vec<Vec<u8>> = (0..mip_levels)
            .map(|m| {
                let ext = tex.mip_extent(m);
                make_colored_mip_rgba8(m, ext.width, ext.height)
            })
            .collect();

        // Register in TextureRegistry as pending_stream in a known console heap (no WC-BAR scans).
        let xmem_base = 0x0000_2300_0000_0000u64;
        let mut registry = TextureRegistry::new(xmem_base);
        let mut stream = StreamManager::new();
        let synth_va = make_synthetic_texture_key(0x0008_0000).unwrap();
        let truncated_7f = (0x7fu64 << 40) | 0x0008_0000;
        let shape = TextureShape {
            width: 64,
            height: 64,
            samples: 1,
            mip_levels: mip_levels as u8,
            array_layers: 1,
        };
        let (tex_id, _) = registry.register(TextureRegistration {
            resource_id: ResourceId(101),
            guest_va: synth_va,
            other_view_va: None,
            active_span: (synth_va, synth_va + 65536),
            gpu_owned_span: None,
            in_known_heap: true,
            dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
            shape,
            total_mips: mip_levels,
            initial_uploaded_mip_mask: 0,
            pending_stream: true,
            ownership: TextureOwnership::TitleCpu,
            allow_depth_stencil: false,
            allow_render_target: false,
            allow_uav: false,
            is_live_gpu_target: false,
        });
        assert!(!StreamManager::should_scan_wc_bar_vram(
            registry.get(tex_id).unwrap()
        ));

        // Phase 1: Upload coarse mips 3..=6 only (partial residency, lowest_resident_mip = 3).
        for m in 3..mip_levels {
            let _path = upload_linear_mip(
                &device,
                &handle,
                &mut tex,
                m,
                0,
                &mip_data[m as usize],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .expect("upload coarse mip");
        }
        let coarse_mask = 0b111_1000u32;
        assert_eq!(registry.mark_mips_uploaded(tex_id, coarse_mask), Some(3));

        // Top-only view (mips 0..=1) while lowest_resident_mip == 3 MUST stay in texture_waiting!
        let top_only_slot_va = 0x2000u64;
        let dec = stream
            .evaluate_tsharp_slot(
                &registry,
                TsharpSlotRequest {
                    slot_va: top_only_slot_va,
                    raw_addr: truncated_7f,
                    other_view_addr: None,
                    view_first_mip: 0,
                    view_mip_count: 2,
                    tsharp_min_lod: 0.0,
                    expected_shape: shape,
                    descriptor_kind: 1,
                },
                |_, _| panic!("must not bind top-only view when mips 0..=1 are non-resident"),
            )
            .expect("evaluate_tsharp_slot");
        assert_eq!(
            dec,
            TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key: synth_va,
            }
        );

        // Creating a sampled view for mips 0..=1 with lowest_resident_mip=3 returns Ok(None) (PendingEmpty).
        // SAFETY: `tex.raw()` is a live 7-mip image matching the view description.
        let empty_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(101),
                    image: tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 2,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.0,
                    lowest_resident_mip: 3,
                    needs_storage_slot: false,
                },
            )
        }
        .expect("create_sampled_view empty");
        assert!(empty_view.is_none());

        // Create a live partially-resident VkImageViewMinLodCreateInfoEXT view (mips 0..=6, minLod=3.0)
        // and bind it into Set 0.
        // SAFETY: `tex.raw()` is a live 7-mip image; VUID-06456 satisfied (`0 < 3.0 <= 6`).
        let partial_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(101),
                    image: tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: mip_levels,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.5,
                    lowest_resident_mip: 3,
                    needs_storage_slot: false,
                },
            )
        }
        .expect("create partial minLod view")
        .expect("partial view must be resident");
        assert_eq!(partial_view.key().min_lod(), Some(3.0));
        // SAFETY: `partial_view` stays live until after test cleanup.
        let partial_slot = unsafe {
            bind_sampled_view(
                &mut allocator,
                &set0,
                &partial_view,
                ComponentClass::Float,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                1,
            )
        }
        .expect("bind partial view");
        assert!(partial_slot.index >= 1);

        // Phase 2: Upgrade to full residency by uploading fine mips 0..=2!
        for m in 0..3 {
            let _path = upload_linear_mip(
                &device,
                &handle,
                &mut tex,
                m,
                0,
                &mip_data[m as usize],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .expect("upload fine mip");
        }

        // Create the full-residency top-only view (mips 0..=1, lowest_resident_mip = 0) and publish!
        // SAFETY: `tex.raw()` is live with all 7 mips uploaded.
        let full_top_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(101),
                    image: tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 2,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.0,
                    lowest_resident_mip: 0,
                    needs_storage_slot: false,
                },
            )
        }
        .expect("create full top-only view")
        .expect("top-only view now resident");
        assert_eq!(full_top_view.key().min_lod(), None);

        // SAFETY: `full_top_view` stays live through test.
        let full_slot = unsafe {
            bind_sampled_view(
                &mut allocator,
                &set0,
                &full_top_view,
                ComponentClass::Float,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                2,
            )
        }
        .expect("bind full top view");

        let patches = stream
            .publish_streamed_texture(&mut registry, tex_id, 0b000_0111, |_, slot, eff| {
                assert_eq!(slot.slot_va, top_only_slot_va);
                assert_eq!(eff, EffectiveMinLod::Unclamped);
                Some(full_slot.index)
            })
            .expect("publish_streamed_texture");
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].slot_va, top_only_slot_va);
        assert_eq!(patches[0].bindless_index, full_slot.index);
        let mut tsharp_words = [0u32; 8];
        tsharp_words[3] = 9 << 28;
        tsharp_words[6] = patches[0].new_dword6;
        assert_eq!(tsharp_index_of(&tsharp_words), full_slot.index);
        assert_eq!(stream.waiting_slot_count(), 0);

        // Phase 3: Read back ALL 7 mips via vkCmdCopyImageToBuffer and verify exact colored bytes!
        for m in 0..mip_levels {
            let expected = &mip_data[m as usize];
            let got = readback_mip(&device, &handle, &mut tex, m, 0, expected.len())
                .expect("readback mip");
            assert_eq!(got, *expected, "readback mismatch on mip {m}");
        }

        // Drop all child Vulkan resources cleanly before checking VVL leak count.
        drop(full_top_view);
        drop(partial_view);
        drop(tex);
        drop(set0);
        drop(pipeline_layout);
        drop(scheduler);
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "multi-mip upload + minLod + refill + readback");
}

#[test]
fn vvl_tiled_sw4kb_sw64kb_s_d_upload_and_readback() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();

        for (swizzle, w, h, mips) in [
            (SwizzleMode::Sw4KbS, 65u32, 37u32, 7u32),
            (SwizzleMode::Sw64KbS, 128u32, 96u32, 8u32),
            (SwizzleMode::Sw64KbD, 64u32, 64u32, 7u32),
        ] {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: w,
                height: h,
                depth_or_layers: 1,
                mip_levels: mips,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle,
            })
            .expect("SurfaceLayout::compute");

            let mut tiled_surface = vec![0u8; layout.total_bytes as usize];
            let mut expected_mips = Vec::with_capacity(mips as usize);
            for m in 0..mips {
                let ml = layout.mips[m as usize];
                let linear = make_colored_mip_rgba8(m, ml.width, ml.height);
                layout
                    .tile_subresource(&linear, m, 0, &mut tiled_surface)
                    .expect("tile_subresource");
                expected_mips.push(linear);
            }

            let mut tex = GpuTexture::new(
                Arc::clone(&device),
                &GpuTextureCreateInfo {
                    dimension: SurfaceDimension::Tex2d,
                    width: w,
                    height: h,
                    depth_or_layers: 1,
                    mip_levels: mips,
                    samples: vk::SampleCountFlags::TYPE_1,
                    format: vk::Format::R8G8B8A8_UNORM,
                    mutable_formats: SmallVec::new(),
                    usage: vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    allow_host_image_copy: true,
                },
            )
            .expect("create tiled GpuTexture");

            for m in 0..mips {
                upload_tiled_mip(
                    &device,
                    &handle,
                    &layout,
                    &tiled_surface,
                    &mut tex,
                    m,
                    0,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
                .expect("upload_tiled_mip");
            }
            for m in 0..mips {
                let expected = &expected_mips[m as usize];
                let got = readback_mip(&device, &handle, &mut tex, m, 0, expected.len())
                    .expect("readback tiled mip");
                assert_eq!(got, *expected, "mismatch for {swizzle:?} mip {m}");
            }
        }

        drop(scheduler);
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "tiled SW_4KB_S / SW_64KB_S / SW_64KB_D upload + readback");
}

#[test]
fn vvl_r64ui_binding29_and_unorm_srgb_mutable_image() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();

        let bindless_cfg = BindlessConfig::from_capabilities(device.caps());
        let pipeline_layout = UnifiedPipelineLayout::new(
            Arc::clone(&device),
            bindless_cfg.clone(),
            PipelineLayoutMode::Auto,
        )
        .expect("UnifiedPipelineLayout::new");
        let set0 = pipeline_layout.allocate_set0().expect("allocate_set0");
        let mut allocator = BindlessAllocator::new(&bindless_cfg);

        // 1. Live format support probe for D16_UNORM_S8_UINT.
        // SAFETY: `physical_device` belongs to `instance`.
        let fmt_support = unsafe {
            FormatSupport::probe(instance.raw(), device.physical_device(), device.caps())
        };
        let d16s8 = dxgi_to_vk(DXGI_FORMAT_D16_UNORM_S8_UINT, fmt_support).unwrap();
        assert!(matches!(
            d16s8.vk_format,
            vk::Format::D16_UNORM_S8_UINT
                | vk::Format::D24_UNORM_S8_UINT
                | vk::Format::D32_SFLOAT_S8_UINT
        ));

        // 2. R32_UINT storage image + Binding 4 view.
        let r32_tex = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 32,
                height: 32,
                depth_or_layers: 1,
                mip_levels: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R32_UINT,
                mutable_formats: SmallVec::new(),
                usage: vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                allow_host_image_copy: false,
            },
        )
        .expect("create R32_UINT storage image");
        // SAFETY: `r32_tex` is a live 2D R32_UINT storage image.
        let r32_view = unsafe {
            create_storage_r32ui_view(
                Arc::clone(&device),
                ResourceId(201),
                r32_tex.raw(),
                ImageDimension::Dim2d,
                0,
                0,
                1,
            )
        }
        .expect("create R32_UINT view");
        // SAFETY: `r32_view` stays live until after descriptor set drops.
        let r32_slot = unsafe {
            bind_storage_view(
                &device,
                &mut allocator,
                &set0,
                &r32_view,
                BINDING_STORAGE_2D_R32UI,
                1,
            )
        }
        .expect("bind R32_UINT Binding 4");
        assert!(r32_slot.index >= 1);

        // 3. R64_UINT Binding 29 storage image + view (when shader_image_atomic_int64 supported).
        let _r64_resources = if device.caps().shader_image_atomic_int64 {
            let r64_tex = GpuTexture::new(
                Arc::clone(&device),
                &GpuTextureCreateInfo {
                    dimension: SurfaceDimension::Tex2d,
                    width: 32,
                    height: 32,
                    depth_or_layers: 1,
                    mip_levels: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    format: vk::Format::R64_UINT,
                    mutable_formats: SmallVec::new(),
                    usage: vk::ImageUsageFlags::STORAGE
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    allow_host_image_copy: false,
                },
            )
            .expect("create R64_UINT Binding 29 image");
            // SAFETY: `r64_tex` is a live 2D R64_UINT storage image.
            let r64_view = unsafe {
                create_storage_r64ui_view(Arc::clone(&device), ResourceId(202), r64_tex.raw(), 0)
            }
            .expect("create R64_UINT Binding 29 view");
            // SAFETY: `r64_view` stays live while bound.
            let r64_slot = unsafe {
                bind_storage_view(
                    &device,
                    &mut allocator,
                    &set0,
                    &r64_view,
                    BINDING_STORAGE_2D_R64UI,
                    2,
                )
            }
            .expect("bind R64_UINT Binding 29");
            assert!(r64_slot.index >= 1);
            Some((r64_tex, r64_view))
        } else {
            None
        };

        // 4. UNORM/sRGB mutable image with minimal VkImageFormatListCreateInfo + both views!
        let mutable_list = minimal_mutable_format_list(DXGI_FORMAT_R8G8B8A8_UNORM, false);
        let mut mutable_tex = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 16,
                height: 16,
                depth_or_layers: 1,
                mip_levels: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                mutable_formats: mutable_list,
                usage: vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                allow_host_image_copy: false,
            },
        )
        .expect("create UNORM/sRGB mutable image");

        let pixels = make_colored_mip_rgba8(0, 16, 16);
        upload_linear_mip(
            &device,
            &handle,
            &mut mutable_tex,
            0,
            0,
            &pixels,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("upload mutable image");
        let got = readback_mip(&device, &handle, &mut mutable_tex, 0, 0, pixels.len())
            .expect("readback mutable image");
        assert_eq!(got, pixels);

        // Create both UNORM and SRGB views over the same mutable image.
        // SAFETY: `mutable_tex` was created with `[R8G8B8A8_UNORM, R8G8B8A8_SRGB]` format list.
        let unorm_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(203),
                    image: mutable_tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.0,
                    lowest_resident_mip: 0,
                    needs_storage_slot: false,
                },
            )
        }
        .expect("UNORM view")
        .unwrap();
        // SAFETY: `mutable_tex` lists `R8G8B8A8_SRGB` in its `VkImageFormatListCreateInfo`.
        let srgb_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(203),
                    image: mutable_tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_SRGB,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.0,
                    lowest_resident_mip: 0,
                    needs_storage_slot: false,
                },
            )
        }
        .expect("SRGB view")
        .unwrap();

        drop(srgb_view);
        drop(unorm_view);
        drop(mutable_tex);
        drop(_r64_resources);
        drop(r32_view);
        drop(r32_tex);
        drop(set0);
        drop(pipeline_layout);
        drop(scheduler);
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "R64_UINT Binding 29 + UNORM/sRGB mutable image");
}

#[test]
fn vvl_d16_r16_per_subresource_shadow_roundtrip_and_maintenance7_policy() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();

        // Check VK_KHR_maintenance7 read-only DSV policy against live capabilities.
        let policy = select_read_only_dsv_policy(device.caps(), vk::ImageAspectFlags::DEPTH, true);
        if device.caps().separate_depth_stencil_attachment_access {
            assert!(matches!(policy, ReadOnlyDsvPolicy::GeneralLayoutInPlace { .. }));
        } else {
            assert_eq!(policy, ReadOnlyDsvPolicy::IsolatedSampledCopy);
        }

        // Create 2-mip, 2-layer D16_UNORM depth image and matching R16_UNORM shadow image.
        let mut depth_tex = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 32,
                height: 32,
                depth_or_layers: 2,
                mip_levels: 2,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::D16_UNORM,
                mutable_formats: SmallVec::new(),
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                allow_host_image_copy: false,
            },
        )
        .expect("create D16_UNORM image");

        let mut color_tex = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 32,
                height: 32,
                depth_or_layers: 2,
                mip_levels: 2,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16_UNORM,
                mutable_formats: SmallVec::from_slice(&[vk::Format::R16_UNORM, vk::Format::R16_UINT]),
                usage: vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                allow_host_image_copy: false,
            },
        )
        .expect("create R16_UNORM shadow image");

        let mut tracker = D16R16ShadowTracker::new(2, 2, 1).expect("D16R16ShadowTracker");

        // Build distinct 16-bit bit patterns for (mip=0, layer=0) and (mip=1, layer=1).
        let pattern_l0: Vec<u8> = (0..(32 * 32))
            .flat_map(|i| (((i * 257 + 0x1357) & 0xFFFF) as u16).to_le_bytes())
            .collect();
        let pattern_m1_l1: Vec<u8> = (0..(16 * 16))
            .flat_map(|i| (((i * 521 + 0x9ABC) & 0xFFFF) as u16).to_le_bytes())
            .collect();

        // 1. Write (mip=0, layer=0) into R16_UNORM color shadow; mark ColorCurrent.
        upload_linear_mip(
            &device,
            &handle,
            &mut color_tex,
            0,
            0,
            &pattern_l0,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("upload color (0, 0)");
        tracker.mark_color_written(0, 0).unwrap();

        // 2. Write (mip=1, layer=1) into D16_UNORM depth image; mark DepthCurrent.
        upload_linear_mip(
            &device,
            &handle,
            &mut depth_tex,
            1,
            1,
            &pattern_m1_l1,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        )
        .expect("upload depth (1, 1)");
        tracker.mark_depth_written(1, 1).unwrap();

        // Sibling coherence states must be strictly independent!
        assert_eq!(tracker.coherence(0, 0), ShadowCoherence::ColorCurrent);
        assert_eq!(tracker.coherence(1, 1), ShadowCoherence::DepthCurrent);
        assert_eq!(tracker.coherence(0, 1), ShadowCoherence::BothSynced);

        // 3. Sync (mip=0, layer=0) Color -> Depth, then verify bit-exact depth readback AND
        //    verify (mip=1, layer=1) is STILL DepthCurrent!
        let plan_c2d = tracker.plan_sync_for_depth_read(0, 0).unwrap().unwrap();
        assert_eq!(plan_c2d.direction, ShadowSyncDirection::ColorToDepth);
        sync_d16_r16_subresource(
            &device,
            &handle,
            &mut depth_tex,
            &mut color_tex,
            &mut tracker,
            0,
            0,
            plan_c2d.direction,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("sync ColorToDepth (0, 0)");
        assert_eq!(tracker.coherence(0, 0), ShadowCoherence::BothSynced);
        assert_eq!(tracker.coherence(1, 1), ShadowCoherence::DepthCurrent);

        let depth_l0_readback = readback_mip(&device, &handle, &mut depth_tex, 0, 0, pattern_l0.len())
            .expect("readback depth (0, 0)");
        assert_eq!(depth_l0_readback, pattern_l0, "ColorToDepth bit-exact roundtrip failed");

        // 4. Sync (mip=1, layer=1) Depth -> Color, then verify bit-exact color readback!
        let plan_d2c = tracker.plan_sync_for_color_read(1, 1).unwrap().unwrap();
        assert_eq!(plan_d2c.direction, ShadowSyncDirection::DepthToColor);
        sync_d16_r16_subresource(
            &device,
            &handle,
            &mut depth_tex,
            &mut color_tex,
            &mut tracker,
            1,
            1,
            plan_d2c.direction,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("sync DepthToColor (1, 1)");
        assert_eq!(tracker.coherence(1, 1), ShadowCoherence::BothSynced);

        let color_m1_l1_readback =
            readback_mip(&device, &handle, &mut color_tex, 1, 1, pattern_m1_l1.len())
                .expect("readback color (1, 1)");
        assert_eq!(
            color_m1_l1_readback, pattern_m1_l1,
            "DepthToColor bit-exact roundtrip failed"
        );

        drop(color_tex);
        drop(depth_tex);
        drop(scheduler);
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "D16/R16 per-subresource shadow roundtrip");
}

#[test]
fn vvl_bounds_guards_r32ui_mutable_and_dual_sampled_storage_binding() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();

        let bindless_cfg = BindlessConfig::from_capabilities(device.caps());
        let pipeline_layout = UnifiedPipelineLayout::new(
            Arc::clone(&device),
            bindless_cfg.clone(),
            PipelineLayoutMode::Auto,
        )
        .expect("UnifiedPipelineLayout::new");
        let set0 = pipeline_layout.allocate_set0().expect("allocate_set0");
        let mut allocator = BindlessAllocator::new(&bindless_cfg);

        // 1. GpuTexture::new rejects mutable_formats missing primary format (VUID-00991).
        let bad_mutable = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 16,
                height: 16,
                depth_or_layers: 1,
                mip_levels: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                mutable_formats: SmallVec::from_slice(&[
                    vk::Format::R8G8B8A8_SRGB,
                    vk::Format::R32_UINT,
                ]),
                usage: vk::ImageUsageFlags::SAMPLED,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                allow_host_image_copy: false,
            },
        );
        assert!(matches!(bad_mutable, Err(TextureError::InvalidLayout(_))));

        // 2. Concrete 32-bit R32_FLOAT with include_r32ui_alias=true builds valid mutable image!
        let r32f_list = minimal_mutable_format_list(DXGI_FORMAT_R32_FLOAT, true);
        assert_eq!(r32f_list.as_slice(), &[vk::Format::R32_SFLOAT, vk::Format::R32_UINT]);
        let mut r32_tex = GpuTexture::new(
            Arc::clone(&device),
            &GpuTextureCreateInfo {
                dimension: SurfaceDimension::Tex2d,
                width: 16,
                height: 16,
                depth_or_layers: 1,
                mip_levels: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R32_SFLOAT,
                mutable_formats: r32f_list,
                usage: vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                aspect_mask: vk::ImageAspectFlags::COLOR,
                allow_host_image_copy: true,
            },
        )
        .expect("create R32_SFLOAT/R32_UINT mutable image");

        // 3. Short-slice upload_linear_mip & readback_mip MUST reject before any host/GPU copy!
        let short_data = vec![0xAAu8; 64]; // need 16 * 16 * 4 = 1024 bytes!
        assert!(matches!(
            upload_linear_mip(
                &device,
                &handle,
                &mut r32_tex,
                0,
                0,
                &short_data,
                vk::ImageLayout::GENERAL,
            ),
            Err(TextureError::BufferTooSmall {
                required: 1024,
                actual: 64
            })
        ));
        assert!(matches!(
            readback_mip(&device, &handle, &mut r32_tex, 0, 0, 512),
            Err(TextureError::BufferTooSmall {
                required: 1024,
                actual: 512
            })
        ));

        // Upload valid 1024-byte slice cleanly.
        let valid_data = vec![0x3Fu8; 1024];
        upload_linear_mip(
            &device,
            &handle,
            &mut r32_tex,
            0,
            0,
            &valid_data,
            vk::ImageLayout::GENERAL,
        )
        .expect("valid R32 upload");
        assert_eq!(
            readback_mip(&device, &handle, &mut r32_tex, 0, 0, 1024).unwrap(),
            valid_data
        );

        // 4. Dual sampled + storage binding on a shared `needs_storage_slot: true` R32_UINT view:
        //    must return the same slot index AND write both sampled Binding 0 and storage Binding 4!
        // SAFETY: `r32_tex` is a live mutable R32_SFLOAT/R32_UINT image with SAMPLED|STORAGE.
        let shared_r32_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(301),
                    image: r32_tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R32_UINT,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.0,
                    lowest_resident_mip: 0,
                    needs_storage_slot: true,
                },
            )
        }
        .expect("create shared R32_UINT view")
        .unwrap();

        // SAFETY: `shared_r32_view` remains alive until teardown.
        let s_slot = unsafe {
            bind_sampled_view(
                &mut allocator,
                &set0,
                &shared_r32_view,
                ComponentClass::Uint,
                vk::ImageLayout::GENERAL,
                1,
            )
        }
        .expect("bind sampled Binding 0");
        // SAFETY: `shared_r32_view` has `needs_storage_slot == true` and `R32_UINT` format.
        let u_slot = unsafe {
            bind_storage_view(
                &device,
                &mut allocator,
                &set0,
                &shared_r32_view,
                BINDING_STORAGE_2D_R32UI,
                1,
            )
        }
        .expect("bind storage Binding 4 on same shared slot");
        assert_eq!(s_slot.index, u_slot.index);

        // Sampled-only view (`needs_storage_slot == false`) MUST be rejected by bind_storage_view!
        // SAFETY: `r32_tex` is live.
        let sampled_only_view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(302),
                    image: r32_tex.raw(),
                    dimension: ImageDimension::Dim2d,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R32_UINT,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                    swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    tsharp_min_lod: 0.0,
                    lowest_resident_mip: 0,
                    needs_storage_slot: false,
                },
            )
        }
        .expect("create sampled-only view")
        .unwrap();
        // SAFETY: Testing error rejection path before any descriptor write occurs.
        let err = unsafe {
            bind_storage_view(
                &device,
                &mut allocator,
                &set0,
                &sampled_only_view,
                BINDING_STORAGE_2D_R32UI,
                1,
            )
        };
        assert!(matches!(err, Err(TextureError::InvalidView(_))));

        // Binding wrong format (R32_UINT) to R64_UINT Binding 29 MUST be rejected!
        if device.caps().shader_image_atomic_int64 {
            // SAFETY: Testing error rejection path before any descriptor write occurs.
            let err64 = unsafe {
                bind_storage_view(
                    &device,
                    &mut allocator,
                    &set0,
                    &shared_r32_view,
                    BINDING_STORAGE_2D_R64UI,
                    1,
                )
            };
            assert!(matches!(err64, Err(TextureError::InvalidView(_))));
        }

        drop(sampled_only_view);
        drop(shared_r32_view);
        drop(r32_tex);
        drop(set0);
        drop(pipeline_layout);
        drop(scheduler);
    }

    drop(device);
    assert_zero_vvl_errors(
        &instance,
        "bounds guards + R32_UINT mutable + dual sampled/storage binding",
    );
}

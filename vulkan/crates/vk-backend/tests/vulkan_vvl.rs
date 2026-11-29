//! Live Vulkan 1.3/1.4 + Khronos Validation Layers (VVL) integration tests for `vk-backend`.
//!
//! Run pinned to Raphael iGPU:
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-backend --offline`
//!
//! Tests skip cleanly ONLY if `libvulkan` cannot be loaded or no physical device is exposed
//! inside a restricted sandbox environment.

use std::sync::Arc;

use ash::vk::{self, Handle};
use vk_backend::{
    BINDING_SAMPLED_2D, BindlessAllocator, BindlessConfig, EffectiveMinLod, ImageDimension,
    InstanceConfig, PipelineLayoutMode, PipelineLayoutTier, QuirkOverride, QuirkOverrides,
    SparseRange, SparseUnbindMode, SurfaceMode, UnifiedPipelineLayout, ValidationMode, ViewKey,
    VulkanDevice, VulkanInstance, ZERO_PAGE_BYTES, ZeroPage, build_sparse_bind,
    build_sparse_unbind_binds, compute_effective_min_lod, create_image_view_with_min_lod,
    DeviceConfig,
};
use vk_cmd_ir::ResourceId;
use vk_memory::{
    MemoryBackingKind, arena_buffer_create_flags, arena_buffer_usage_flags, select_arena_kind,
    select_backing_kind, select_memory_type, vk_memory_allocate_flags_info,
};

fn try_create_headless_device(
    quirk_overrides: QuirkOverrides,
) -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = match VulkanInstance::new(&inst_cfg) {
        Ok(i) => Arc::new(i),
        Err(err) => {
            eprintln!("SKIP: VulkanInstance::new unavailable in environment: {err}");
            return None;
        }
    };
    let devs = match instance.enumerate_physical_devices() {
        Ok(d) if !d.is_empty() => d,
        Ok(_) => {
            eprintln!("SKIP: no Vulkan physical devices exposed in environment");
            return None;
        }
        Err(err) => {
            eprintln!("SKIP: enumerate_physical_devices failed: {err}");
            return None;
        }
    };
    let _ = devs;

    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        quirk_overrides,
        ..DeviceConfig::default()
    };
    let device = match VulkanDevice::new(instance.clone(), &dev_cfg) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            eprintln!("SKIP: VulkanDevice::new found no Vulkan 1.3+ adapter: {err}");
            return None;
        }
    };
    Some((instance, device))
}

fn assert_zero_vvl_errors(instance: &VulkanInstance, context: &str) {
    let count = instance.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL errors during {context}, got {count}: {:?}",
        instance.validation_errors()
    );
}

#[test]
fn vvl_headless_init_probe_and_clean_teardown() {
    let Some((instance, device)) = try_create_headless_device(QuirkOverrides::default()) else {
        return;
    };

    let caps = device.caps();
    eprintln!(
        "VVL test device: {} (api={}.{}.{}, driver={:?}, tier={:?}, vvl_active={}, sync_val_active={}, maint7={}, sep_ds_access={}, eds3={})",
        caps.identity.device_name,
        vk::api_version_major(caps.identity.api_version),
        vk::api_version_minor(caps.identity.api_version),
        vk::api_version_patch(caps.identity.api_version),
        caps.identity.driver_id,
        caps.tier,
        instance.is_validation_active(),
        instance.is_sync_validation_active(),
        caps.maintenance7,
        caps.separate_depth_stencil_attachment_access,
        caps.extended_dynamic_state3,
    );
    if instance.is_validation_active() {
        assert!(
            instance.is_sync_validation_active(),
            "VK_EXT_validation_features (Synchronization Validation) must be active when VVL is enabled"
        );
    }
    assert!(caps.identity.api_version >= vk::API_VERSION_1_3);
    assert!(caps.dynamic_rendering);
    assert!(caps.synchronization2);
    assert!(caps.timeline_semaphore);
    assert!(caps.buffer_device_address);
    assert!(caps.descriptor_indexing);
    assert!(caps.sparse_binding);
    assert!(caps.sparse_residency_buffer);
    assert!(caps.sparse_residency_aliased);
    assert!(caps.max_push_constants_size >= 128);

    // Optional budget query should succeed without VVL error if extension is enabled.
    if caps.memory_budget {
        let budget = device
            .query_memory_budget()
            .expect("memory_budget snapshot");
        assert_eq!(budget.heaps.len(), caps.memory_heaps.len());
    }

    // Verify clean device drop leaves 0 VVL errors (catches any leaked device child handles!).
    device.wait_idle().expect("wait_idle");
    drop(device);

    // Also verify `enable_capture_replay = false` normalizes `caps()` & `arena_capabilities()`.
    let dev_no_cr = VulkanDevice::new(
        instance.clone(),
        &DeviceConfig {
            allow_bring_up_tier: true,
            enable_capture_replay: false,
            ..DeviceConfig::default()
        },
    )
    .expect("device with capture_replay disabled");
    assert!(!dev_no_cr.caps().buffer_device_address_capture_replay);
    assert!(!dev_no_cr.arena_capabilities().supports_capture_replay);
    assert!(!dev_no_cr.caps().swapchain);
    drop(dev_no_cr);

    assert_zero_vvl_errors(&instance, "headless init/probe/teardown");
}

#[test]
fn vvl_unified_pipeline_layouts_bindless_and_min_lod_view() {
    let Some((instance, device)) = try_create_headless_device(QuirkOverrides::default()) else {
        return;
    };

    let bindless_cfg = BindlessConfig::from_capabilities(device.caps());

    // 1. Test Full160 mode (when maxPushConstantsSize >= 160).
    if device.caps().max_push_constants_size >= 160 {
        let layout_160 = UnifiedPipelineLayout::new(
            device.clone(),
            bindless_cfg.clone(),
            PipelineLayoutMode::ForceFull160,
        )
        .expect("Full160 UnifiedPipelineLayout");
        assert_eq!(layout_160.tier(), PipelineLayoutTier::Full160);
        assert_eq!(layout_160.push_constant_bytes(), 160);
        assert!(layout_160.set1_tail_ubo_layout().is_none());
        drop(layout_160);
    }

    // 2. Test forced TailUbo128 mode (`--pc-tail-ubo`) + Set 0 allocation.
    let layout_128 = UnifiedPipelineLayout::new(
        device.clone(),
        bindless_cfg.clone(),
        PipelineLayoutMode::ForceTailUbo128,
    )
    .expect("TailUbo128 UnifiedPipelineLayout");
    match layout_128.tier() {
        PipelineLayoutTier::TailUbo128 { tail_ubo_stride } => {
            assert!(tail_ubo_stride >= 32);
            assert_eq!(
                tail_ubo_stride % device.caps().min_uniform_buffer_offset_alignment,
                0
            );
        }
        other => panic!("expected TailUbo128 tier, got {other:?}"),
    }
    assert_eq!(layout_128.push_constant_bytes(), 128);
    assert!(layout_128.set1_tail_ubo_layout().is_some());

    let set0 = layout_128.allocate_set0().expect("allocate Set 0");
    let mut allocator = BindlessAllocator::new(&bindless_cfg);

    // 3. Create a 4-mip 2D image and a view with absolute `VkImageViewMinLodCreateInfoEXT`.
    let raw = device.raw();
    let img_ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: 32,
            height: 32,
            depth: 1,
        })
        .mip_levels(4)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: `raw` is a valid device and `img_ci` is spec-compliant.
    let image = unsafe { raw.create_image(&img_ci, None) }.expect("create test image");
    // SAFETY: `image` was just created.
    let img_req = unsafe { raw.get_image_memory_requirements(image) };
    let mem_type = select_memory_type(
        device.vulkan_memory_facts(),
        img_req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        img_req.size,
    )
    .or_else(|| {
        select_memory_type(
            device.vulkan_memory_facts(),
            img_req.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::empty(),
            img_req.size,
        )
    })
    .expect("memory type for test image");
    let alloc_ci = vk::MemoryAllocateInfo::default()
        .allocation_size(img_req.size)
        .memory_type_index(mem_type);
    // SAFETY: Valid allocation info.
    let img_mem = unsafe { raw.allocate_memory(&alloc_ci, None) }.expect("alloc test image mem");
    // SAFETY: Memory matches `img_req`.
    unsafe { raw.bind_image_memory(image, img_mem, 0) }.expect("bind test image mem");

    // base_mip=1, level_count=3 (mips 1..=3), lowest_resident_mip=2, tsharp_min_lod=2.25 => absolute 2.25
    let eff = compute_effective_min_lod(1, 3, 2.25, 2).expect("compute_effective_min_lod");
    assert_eq!(eff, EffectiveMinLod::Clamped(2.25));
    let min_lod_opt = match eff {
        EffectiveMinLod::Clamped(v) => Some(v),
        _ => None,
    };

    let view_key = ViewKey {
        resource_id: ResourceId(42),
        image_raw: image.as_raw(),
        dimension: ImageDimension::Dim2d,
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 1,
        level_count: 3,
        base_array_layer: 0,
        layer_count: 1,
        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
        min_lod_bits: ViewKey::canonical_min_lod_bits(1, min_lod_opt),
        needs_storage_slot: false,
    };
    // SAFETY: `image` is a live 4-mip 2D R8G8B8A8_UNORM image created on `device`.
    let view = unsafe { create_image_view_with_min_lod(&device, image, &view_key) }
        .expect("create_image_view_with_min_lod");
    let (slot, is_new) = allocator.acquire_view(view_key, 1).expect("acquire_view");
    assert!(is_new);
    assert!(slot.index >= 1);

    // SAFETY: `view` is live and `set0` is not referenced by any in-flight GPU work.
    unsafe {
        set0.write_sampled_image(
            BINDING_SAMPLED_2D,
            slot.index,
            view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }
    .expect("write_sampled_image");

    // Verify bounds and descriptor-type validation rejects invalid writes safely.
    // SAFETY: `view` is live and `set0` is idle; expected to fail validation before FFI call.
    let bad_write = unsafe {
        set0.write_sampled_image(
            vk_backend::BINDING_SAMPLER,
            1,
            view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    };
    assert!(bad_write.is_err());

    // Also test `variable_descriptor_count = true` allocation when supported by device!
    if device.caps().descriptor_variable_count {
        let mut var_cfg = bindless_cfg.clone();
        var_cfg.variable_descriptor_count = true;
        let var_layout = UnifiedPipelineLayout::new(
            device.clone(),
            var_cfg,
            PipelineLayoutMode::ForceTailUbo128,
        )
        .expect("variable_descriptor_count UnifiedPipelineLayout");
        let var_set0 = var_layout
            .allocate_set0()
            .expect("variable_descriptor_count allocate_set0");
        // SAFETY: `view` is live and `var_set0` is idle.
        unsafe {
            var_set0.write_sampled_image(
                BINDING_SAMPLED_2D,
                slot.index,
                view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
        }
        .expect("write_sampled_image on variable-count set");
        drop(var_set0);
        drop(var_layout);
    }

    // Clean teardown in strict reverse order.
    // SAFETY: No GPU submission uses `view`, `image`, or `img_mem`.
    unsafe {
        raw.destroy_image_view(view, None);
        raw.destroy_image(image, None);
        raw.free_memory(img_mem, None);
    }
    drop(set0);
    drop(layout_128);
    drop(device);
    assert_zero_vvl_errors(&instance, "pipeline layout + bindless + minLod view");
}

#[test]
fn vvl_sparse_buffer_zero_page_rebind_and_null_unbind() {
    let Some((instance, device)) = try_create_headless_device(QuirkOverrides {
        sparse_unbind_zero_page: QuirkOverride::ForceOn,
        ..QuirkOverrides::default()
    }) else {
        return;
    };

    assert!(device.quirks().sparse_unbind_zero_page);
    let zero_page = ZeroPage::for_device(device.clone(), false).expect("ZeroPage must allocate");
    assert_eq!(zero_page.size(), ZERO_PAGE_BYTES);

    let raw = device.raw();
    let arena_caps = device.arena_capabilities();
    let sparse_ci = vk::BufferCreateInfo::default()
        .flags(arena_buffer_create_flags(false))
        .size(4 * ZERO_PAGE_BYTES)
        .usage(arena_buffer_usage_flags(&arena_caps))
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `sparse_ci` uses probed supported sparse buffer flags.
    let sparse_buf = unsafe { raw.create_buffer(&sparse_ci, None) }.expect("create sparse buffer");
    // SAFETY: `sparse_buf` is valid.
    let sparse_req = unsafe { raw.get_buffer_memory_requirements(sparse_buf) };

    // Allocate one 64 KiB backing page with DEVICE_ADDRESS flag.
    let mem_type = select_memory_type(
        device.vulkan_memory_facts(),
        sparse_req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ZERO_PAGE_BYTES,
    )
    .expect("sparse backing memory type");
    let mut alloc_flags = vk_memory_allocate_flags_info(false);
    let alloc_ci = vk::MemoryAllocateInfo::default()
        .allocation_size(ZERO_PAGE_BYTES)
        .memory_type_index(mem_type)
        .push_next(&mut alloc_flags);
    // SAFETY: Valid sparse-compatible memory allocation with DEVICE_ADDRESS.
    let backing_mem = unsafe { raw.allocate_memory(&alloc_ci, None) }.expect("alloc backing page");

    let sparse_q = &device.queues().sparse_bind;
    let fence_ci = vk::FenceCreateInfo::default();
    // SAFETY: Valid device.
    let fence = unsafe { raw.create_fence(&fence_ci, None) }.expect("create fence");

    let submit_sparse = |binds: &[vk::SparseMemoryBind]| {
        let buf_bind = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(sparse_buf)
            .binds(binds)];
        let bind_info = [vk::BindSparseInfo::default().buffer_binds(&buf_bind)];
        sparse_q
            .with_exec_lock(|q| {
                // SAFETY: Queue serialized by Level 1 exec lock; buffer, memory, and fence are live.
                unsafe { raw.queue_bind_sparse(q, &bind_info, fence) }
            })
            .expect("vkQueueBindSparse");
        // SAFETY: `fence` was just submitted.
        unsafe {
            raw.wait_for_fences(&[fence], true, u64::MAX)
                .expect("wait_for_fences");
            raw.reset_fences(&[fence]).expect("reset_fences");
        }
    };

    // Step 1: Bind real backing memory to page 0.
    let real_bind = [build_sparse_bind(0, ZERO_PAGE_BYTES, backing_mem, 0, sparse_req.alignment)
        .expect("build_sparse_bind")];
    submit_sparse(&real_bind);

    // Step 2: Rebind pages 0..2 to shared 64 KiB ZeroPage (`sparse_unbind_zero_page = true`).
    let rebind_zero = build_sparse_unbind_binds(
        &[SparseRange::new(0, 2 * ZERO_PAGE_BYTES)],
        zero_page.unbind_mode(),
        sparse_req.alignment,
        Some(4 * ZERO_PAGE_BYTES),
    )
    .expect("build RebindToZeroPage binds");
    assert_eq!(rebind_zero.len(), 2);
    submit_sparse(&rebind_zero);

    // Step 3: Unbind pages 0..2 with `VK_NULL_HANDLE` (`sparse_unbind_zero_page = false` path).
    let unbind_null = build_sparse_unbind_binds(
        &[SparseRange::new(0, 2 * ZERO_PAGE_BYTES)],
        SparseUnbindMode::UnbindNull,
        sparse_req.alignment,
        Some(4 * ZERO_PAGE_BYTES),
    )
    .expect("build UnbindNull binds");
    assert_eq!(unbind_null.len(), 1);
    submit_sparse(&unbind_null);

    // Clean teardown: destroy sparse buffer BEFORE freeing backing & zero-page memory.
    // SAFETY: All sparse binds completed on `fence` and queue is idle.
    unsafe {
        raw.destroy_fence(fence, None);
        raw.destroy_buffer(sparse_buf, None);
        raw.free_memory(backing_mem, None);
    }
    drop(zero_page);
    drop(device);
    assert_zero_vvl_errors(&instance, "sparse buffer ZeroPage rebind + null unbind");
}

#[test]
fn vvl_vulkan_memory_facts_rebar_and_forced_device_local_staged() {
    let Some((instance, device)) = try_create_headless_device(QuirkOverrides::default()) else {
        return;
    };

    let facts = device.vulkan_memory_facts();
    let arena_caps = device.arena_capabilities();

    assert_ne!(facts.sparse_memory_type_bits, 0);
    assert_ne!(facts.linear_memory_type_bits, 0);
    assert!(facts.sparse_block_size > 0);
    assert!(!facts.memory_types.is_empty());
    assert!(!facts.memory_heaps.is_empty());

    // Auto-select strategy from live hardware facts.
    let auto_backing = select_backing_kind(facts, None).expect("auto select_backing_kind");
    let auto_arena = select_arena_kind(&arena_caps, None).expect("auto select_arena_kind");

    // Verify DeviceLocalStagedSparse can be forced on any GPU with DEVICE_LOCAL sparse memory.
    let forced_staged = select_backing_kind(facts, Some(MemoryBackingKind::DeviceLocalStagedSparse))
        .expect("forced DeviceLocalStagedSparse must succeed on hardware with DEVICE_LOCAL sparse");
    assert_eq!(forced_staged, MemoryBackingKind::DeviceLocalStagedSparse);

    // If hardware supports host-visible sparse (e.g., AMD RADV / Raphael APU ReBAR),
    // verify RebarHostSparse succeeds too!
    let has_host_sparse = select_memory_type(
        facts,
        facts.sparse_memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk_memory::SPARSE_UNIT_BYTES,
    )
    .is_some();
    if has_host_sparse {
        let forced_rebar = select_backing_kind(facts, Some(MemoryBackingKind::RebarHostSparse))
            .expect("forced RebarHostSparse");
        assert_eq!(forced_rebar, MemoryBackingKind::RebarHostSparse);
    }

    // Also verify synthetic NVIDIA-like DEVICE_LOCAL-only facts cleanly select DeviceLocalStagedSparse
    // and reject forced RebarHostSparse.
    let mut staged_only_facts = facts.clone();
    staged_only_facts.residency_non_resident_strict = true;
    let device_local_only_mask: u32 = staged_only_facts
        .memory_types
        .iter()
        .filter(|mt| {
            mt.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !mt.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .fold(0u32, |acc, mt| acc | (1u32 << mt.index));
    if device_local_only_mask != 0 {
        staged_only_facts.sparse_memory_type_bits = device_local_only_mask;
        assert_eq!(
            select_backing_kind(&staged_only_facts, None).expect("staged-only auto"),
            MemoryBackingKind::DeviceLocalStagedSparse
        );
        assert!(select_backing_kind(&staged_only_facts, Some(MemoryBackingKind::RebarHostSparse)).is_err());
    }

    let _ = (auto_backing, auto_arena);
    drop(device);
    assert_zero_vvl_errors(&instance, "VulkanMemoryFacts ReBAR & DeviceLocalStagedSparse");
}

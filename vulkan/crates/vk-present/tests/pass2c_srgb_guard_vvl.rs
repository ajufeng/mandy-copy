//! Unit + live Vulkan 1.3 VVL/SyncVal GPU tests for the `_SRGB` swapchain double-gamma guard.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{
    DeviceConfig, InstanceConfig, SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance,
};
use vk_present::{
    ComposeParams, ComposeRing, FramePacer, HeadlessSurfaceHost, ManualClock, PlaneDesc,
    PresentComposer, PresentWorker, PresentWorkerConfig, ScalingMode, SurfaceExtent,
    SwapchainConfig, TransferFunction, effective_output_transfer,
};

fn try_create_vvl_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-present-pass2c-srgb-guard".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg).ok()?);
    if instance.enumerate_physical_devices().ok()?.is_empty() {
        return None;
    }
    let device = Arc::new(
        VulkanDevice::new(
            Arc::clone(&instance),
            &DeviceConfig {
                allow_bring_up_tier: true,
                ..DeviceConfig::default()
            },
        )
        .ok()?,
    );
    Some((instance, device))
}

#[test]
fn effective_output_transfer_guards_srgb_swapchain_against_double_gamma() {
    // `_SRGB` targets emit linear so hardware `vkCmdBlitImage` performs the single sRGB encode.
    assert_eq!(
        effective_output_transfer(TransferFunction::SdrSrgb, vk::Format::B8G8R8A8_SRGB),
        TransferFunction::LinearPassThrough
    );
    assert_eq!(
        effective_output_transfer(TransferFunction::SdrGamma22, vk::Format::R8G8B8A8_SRGB),
        TransferFunction::LinearPassThrough
    );
    // `_UNORM` and HDR10 targets preserve software encoding unchanged.
    assert_eq!(
        effective_output_transfer(TransferFunction::SdrSrgb, vk::Format::B8G8R8A8_UNORM),
        TransferFunction::SdrSrgb
    );
    assert_eq!(
        effective_output_transfer(TransferFunction::SdrSrgb, vk::Format::R8G8B8A8_UNORM),
        TransferFunction::SdrSrgb
    );
    assert_eq!(
        effective_output_transfer(
            TransferFunction::Hdr10St2084,
            vk::Format::A2B10G10R10_UNORM_PACK32
        ),
        TransferFunction::Hdr10St2084
    );
}

fn find_mem_type(
    device: &VulkanDevice,
    bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> u32 {
    // SAFETY: `physical_device()` belongs to `instance()`.
    let props = unsafe {
        device
            .instance()
            .raw()
            .get_physical_device_memory_properties(device.physical_device())
    };
    for i in 0..props.memory_type_count {
        if (bits & (1 << i)) != 0
            && props.memory_types[i as usize].property_flags.contains(flags)
        {
            return i;
        }
    }
    panic!("no matching memory type");
}

fn run_single_frame_to_format(
    device: Arc<VulkanDevice>,
    target_format: vk::Format,
    src_rgba: [u8; 4],
) -> [u8; 4] {
    let ext = SurfaceExtent::new(16, 16);
    let host = Arc::new(HeadlessSurfaceHost::new(ext.width, ext.height));
    let ring = Arc::new(ComposeRing::new(Arc::clone(&device), ext).unwrap());
    let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
    let worker = PresentWorker::spawn(
        Arc::clone(&device),
        host.clone(),
        Arc::clone(&ring),
        pacer,
        PresentWorkerConfig {
            swapchain: SwapchainConfig {
                vsync: true,
                enable_readback: true,
                headless_format: target_format,
            },
            poll_interval: Duration::from_millis(2),
            ..PresentWorkerConfig::default()
        },
    )
    .unwrap();
    let handle = worker.handle();
    assert_eq!(handle.target_format(), target_format);

    let composer = PresentComposer::new(Arc::clone(&device)).unwrap();
    let raw = device.raw();

    // Create a 16x16 R8G8B8A8_UNORM source image filled with `src_rgba`.
    let img_ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: ext.width,
            height: ext.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    // SAFETY: Valid `VkImageCreateInfo` on live `device`.
    let src_img = unsafe { raw.create_image(&img_ci, None).unwrap() };
    // SAFETY: `src_img` belongs to `device`.
    let req = unsafe { raw.get_image_memory_requirements(src_img) };
    let mem_ty = find_mem_type(&device, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_ty);
    // SAFETY: Valid allocation matching `req`.
    let src_mem = unsafe { raw.allocate_memory(&alloc, None).unwrap() };
    // SAFETY: Binding `src_mem` at offset 0.
    unsafe { raw.bind_image_memory(src_img, src_mem, 0).unwrap() };
    let view_ci = vk::ImageViewCreateInfo::default()
        .image(src_img)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `src_img` is bound.
    let src_view = unsafe { raw.create_image_view(&view_ci, None).unwrap() };

    let pixels: Vec<u8> = (0..(ext.width * ext.height) as usize)
        .flat_map(|_| src_rgba)
        .collect();
    let buf_ci = vk::BufferCreateInfo::default()
        .size(pixels.len() as u64)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: Valid staging buffer creation.
    let stg_buf = unsafe { raw.create_buffer(&buf_ci, None).unwrap() };
    // SAFETY: `stg_buf` belongs to `device`.
    let breq = unsafe { raw.get_buffer_memory_requirements(stg_buf) };
    let bmem_ty = find_mem_type(
        &device,
        breq.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    );
    let balloc = vk::MemoryAllocateInfo::default()
        .allocation_size(breq.size)
        .memory_type_index(bmem_ty);
    // SAFETY: Valid staging memory allocation.
    let stg_mem = unsafe { raw.allocate_memory(&balloc, None).unwrap() };
    // SAFETY: Binding & uploading staging bytes.
    unsafe {
        raw.bind_buffer_memory(stg_buf, stg_mem, 0).unwrap();
        let ptr = raw
            .map_memory(stg_mem, 0, pixels.len() as u64, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u8>();
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr, pixels.len());
        raw.unmap_memory(stg_mem);
    }

    let slot = ring.try_acquire_compose_slot(ext).unwrap().expect("slot");
    let q = &device.queues().direct;
    let pool_ci = vk::CommandPoolCreateInfo::default()
        .queue_family_index(q.family_index);
    // SAFETY: Valid command pool & buffer on `direct` family.
    let pool = unsafe { raw.create_command_pool(&pool_ci, None).unwrap() };
    let cb_ci = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: Valid allocation.
    let cmd = unsafe { raw.allocate_command_buffers(&cb_ci).unwrap()[0] };

    let out_tf = effective_output_transfer(TransferFunction::SdrSrgb, handle.target_format());
    let params = ComposeParams::single_plane(
        PlaneDesc {
            image: src_img,
            view: src_view,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: ext,
            layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            source_rect: None,
            scaling: ScalingMode::Stretch,
            point_filter: true,
            input_transfer: TransferFunction::SdrSrgb,
            straight_alpha: false,
        },
        out_tf,
    );

    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    // SAFETY: Recording upload + compose + submitting onto `direct` queue.
    unsafe {
        raw.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .unwrap();
        let to_dst = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(src_img)
            .subresource_range(range)];
        raw.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: ext.width,
                height: ext.height,
                depth: 1,
            });
        raw.cmd_copy_buffer_to_image(
            cmd,
            stg_buf,
            src_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
        composer
            .record_compose(cmd, slot.slot_index, slot.image, slot.view, slot.extent, &params)
            .unwrap();
        raw.end_command_buffer(cmd).unwrap();

        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sig_infos = [vk::SemaphoreSubmitInfo::default()
            .semaphore(slot.compose_timeline)
            .value(slot.compose_signal_value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&sig_infos);
        q.with_exec_lock(|vk_q| raw.queue_submit2(vk_q, &[submit], vk::Fence::null()))
            .unwrap();
    }

    ring.publish_compose_slot(&slot, 1, true, false).unwrap();
    handle.notify_frame_ready().unwrap();
    let _ = handle.flush().unwrap();
    let frame = host.last_captured_frame().expect("captured frame");
    assert_eq!(frame.format, target_format);
    let out = [
        frame.pixels[0],
        frame.pixels[1],
        frame.pixels[2],
        frame.pixels[3],
    ];

    worker.shutdown();
    device.wait_idle().unwrap();
    // SAFETY: Device is idle and worker has shut down.
    unsafe {
        raw.destroy_command_pool(pool, None);
        raw.destroy_buffer(stg_buf, None);
        raw.free_memory(stg_mem, None);
        raw.destroy_image_view(src_view, None);
        raw.destroy_image(src_img, None);
        raw.free_memory(src_mem, None);
    }
    out
}

#[test]
fn vvl_srgb_swapchain_fallback_matches_unorm_without_double_gamma() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };
    let mid_gray = [128u8, 128, 128, 255];
    let unorm_px = run_single_frame_to_format(
        Arc::clone(&device),
        vk::Format::R8G8B8A8_UNORM,
        mid_gray,
    );
    let srgb_px = run_single_frame_to_format(
        Arc::clone(&device),
        vk::Format::R8G8B8A8_SRGB,
        mid_gray,
    );

    // Without the `_SRGB` guard, mid-gray 128 would be double-encoded to ~187!
    for ch in 0..3 {
        assert!(
            unorm_px[ch].abs_diff(128) <= 2,
            "UNORM target ch {ch} got {}, expected ~128",
            unorm_px[ch]
        );
        assert!(
            srgb_px[ch].abs_diff(128) <= 2,
            "SRGB target ch {ch} got {}, expected ~128 (double-gamma would be ~187!)",
            srgb_px[ch]
        );
    }

    let errs = instance.validation_errors();
    assert!(
        errs.is_empty(),
        "expected 0 VVL/SyncVal errors, got {}: {errs:?}",
        errs.len()
    );
}

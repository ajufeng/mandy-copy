//! Live Vulkan 1.3 + Khronos Validation Layers (VVL + SyncVal) integration tests for `vk-present`.
//!
//! Run pinned to the integrated GPU:
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-present --offline`

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use ash::vk;
use vk_backend::{
    DeviceConfig, InstanceConfig, QueueHandle, SurfaceMode, ValidationMode, VulkanDevice,
    VulkanInstance,
};
use vk_present::{
    COMPOSE_SLOT_COUNT, ComposeParams, ComposeRing, FrameEventKind, FramePacer, FrameWaitFlags,
    HeadlessSurfaceHost, INFINITE_TIMEOUT_MS, ManualClock, PacerStatus, PlaneDesc, PresentComposer,
    PresentWorker, PresentWorkerConfig, ScalingMode, SimulatedWsiFault, SlotState,
    SurfaceColorSpace, SurfaceExtent, SwapchainConfig, TransferFunction, nits_to_pq_f32,
    srgb_decode_f32, srgb_encode_f32,
};

fn try_create_headless_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-present-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = match VulkanInstance::new(&inst_cfg) {
        Ok(i) => Arc::new(i),
        Err(err) => {
            eprintln!("SKIP: VulkanInstance::new unavailable: {err}");
            return None;
        }
    };
    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        ..DeviceConfig::default()
    };
    let device = match VulkanDevice::new(instance.clone(), &dev_cfg) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            eprintln!("SKIP: VulkanDevice::new unavailable: {err}");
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
        "expected 0 VVL/SyncVal errors during {context}, got {count}: {:?}",
        instance.validation_errors()
    );
}

fn find_mem_type(
    device: &VulkanDevice,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> u32 {
    device
        .caps()
        .memory_types
        .iter()
        .find(|mt| (type_bits & (1u32 << mt.index)) != 0 && mt.property_flags.contains(flags))
        .map(|mt| mt.index)
        .expect("matching memory type")
}

/// Owned test RGBA8 color texture initialized with solid or per-pixel bytes via transfer copy.
struct TestTexture {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    extent: SurfaceExtent,
    format: vk::Format,
}

impl TestTexture {
    fn new_rgba8(
        device: Arc<VulkanDevice>,
        cmd_pool: vk::CommandPool,
        queue: &QueueHandle,
        extent: SurfaceExtent,
        rgba: [u8; 4],
    ) -> Self {
        let pixel_count = (extent.width as usize) * (extent.height as usize);
        let mut pixels = Vec::with_capacity(pixel_count * 4);
        for _ in 0..pixel_count {
            pixels.extend_from_slice(&rgba);
        }
        Self::new_rgba8_pixels(device, cmd_pool, queue, extent, &pixels)
    }

    fn new_rgba8_pixels(
        device: Arc<VulkanDevice>,
        cmd_pool: vk::CommandPool,
        queue: &QueueHandle,
        extent: SurfaceExtent,
        pixels: &[u8],
    ) -> Self {
        let format = vk::Format::R8G8B8A8_UNORM;
        assert_eq!(
            pixels.len(),
            (extent.width as usize) * (extent.height as usize) * 4
        );

        // Create optimal sampled + transfer_dst image.
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid device and image parameters.
        let image = unsafe { device.raw().create_image(&img_ci, None).expect("create_image") };
        // SAFETY: `image` was just created.
        let img_req = unsafe { device.raw().get_image_memory_requirements(image) };
        let img_mt = find_mem_type(
            &device,
            img_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        let img_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(img_req.size)
            .memory_type_index(img_mt);
        // SAFETY: Valid allocation matching `img_req`.
        let memory = unsafe {
            device
                .raw()
                .allocate_memory(&img_alloc, None)
                .expect("alloc image memory")
        };
        // SAFETY: Bind allocated memory to `image`.
        unsafe {
            device
                .raw()
                .bind_image_memory(image, memory, 0)
                .expect("bind_image_memory")
        };

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` has bound memory.
        let view = unsafe {
            device
                .raw()
                .create_image_view(&view_ci, None)
                .expect("create_image_view")
        };

        // Upload pixel bytes through a temporary staging buffer.
        let byte_len = pixels.len() as u64;
        let buf_ci = vk::BufferCreateInfo::default()
            .size(byte_len)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid device and buffer size.
        let staging_buf = unsafe {
            device
                .raw()
                .create_buffer(&buf_ci, None)
                .expect("create staging buf")
        };
        // SAFETY: `staging_buf` was just created.
        let buf_req = unsafe { device.raw().get_buffer_memory_requirements(staging_buf) };
        let buf_mt = find_mem_type(
            &device,
            buf_req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let buf_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(buf_req.size)
            .memory_type_index(buf_mt);
        // SAFETY: Valid allocation matching `buf_req`.
        let staging_mem = unsafe {
            device
                .raw()
                .allocate_memory(&buf_alloc, None)
                .expect("alloc staging mem")
        };
        // SAFETY: Bind and map host-coherent staging memory.
        unsafe {
            device
                .raw()
                .bind_buffer_memory(staging_buf, staging_mem, 0)
                .expect("bind staging");
            let ptr = device
                .raw()
                .map_memory(staging_mem, 0, byte_len, vk::MemoryMapFlags::empty())
                .expect("map staging")
                .cast::<u8>();
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), ptr, pixels.len());
            device.raw().unmap_memory(staging_mem);
        }

        // Record & submit one-shot upload + transition to SHADER_READ_ONLY_OPTIMAL.
        let alloc_cmd = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` belongs to `queue.family_index`.
        let cmd = unsafe {
            device
                .raw()
                .allocate_command_buffers(&alloc_cmd)
                .expect("alloc upload cmd")[0]
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Recording one-time upload command buffer on `cmd`.
        unsafe {
            device
                .raw()
                .begin_command_buffer(cmd, &begin)
                .expect("begin upload");
            let b0 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(image)
                .subresource_range(range)];
            device
                .raw()
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b0));

            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            device.raw().cmd_copy_buffer_to_image(
                cmd,
                staging_buf,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );

            let b1 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(image)
                .subresource_range(range)];
            device
                .raw()
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b1));
            device.raw().end_command_buffer(cmd).expect("end upload");
        }

        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: Create fence to wait for upload completion before freeing staging buffer.
        let fence = unsafe { device.raw().create_fence(&fence_ci, None).expect("fence") };
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
        queue.with_exec_lock(|vk_q| {
            // SAFETY: Unified queue lock held across `vkQueueSubmit2`.
            unsafe {
                device
                    .raw()
                    .queue_submit2(vk_q, &submit, fence)
                    .expect("submit upload");
            }
        });
        // SAFETY: Wait for upload fence, then clean up temporary staging resources and cmd buffer.
        unsafe {
            device
                .raw()
                .wait_for_fences(&[fence], true, 5_000_000_000)
                .expect("wait upload");
            device.raw().destroy_fence(fence, None);
            device.raw().free_command_buffers(cmd_pool, &[cmd]);
            device.raw().destroy_buffer(staging_buf, None);
            device.raw().free_memory(staging_mem, None);
        }

        Self {
            device,
            image,
            memory,
            view,
            extent,
            format,
        }
    }

    fn as_plane(
        &self,
        scaling: ScalingMode,
        input_transfer: TransferFunction,
        straight_alpha: bool,
    ) -> PlaneDesc {
        PlaneDesc {
            image: self.image,
            view: self.view,
            format: self.format,
            extent: self.extent,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            source_rect: None,
            scaling,
            point_filter: true,
            input_transfer,
            straight_alpha,
        }
    }
}

impl Drop for TestTexture {
    fn drop(&mut self) {
        // SAFETY: Callers drain GPU queues before dropping test textures.
        unsafe {
            self.device.raw().destroy_image_view(self.view, None);
            self.device.raw().destroy_image(self.image, None);
            self.device.raw().free_memory(self.memory, None);
        }
    }
}

struct DirectComposePool {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    cmds: [vk::CommandBuffer; COMPOSE_SLOT_COUNT],
}

impl DirectComposePool {
    fn new(device: Arc<VulkanDevice>) -> Self {
        let family = device.queues().direct.family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(family);
        // SAFETY: Valid device and direct queue family.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .expect("create direct cmd pool")
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(COMPOSE_SLOT_COUNT as u32);
        // SAFETY: Allocate one command buffer per compose mailbox slot.
        let v = unsafe {
            device
                .raw()
                .allocate_command_buffers(&alloc_ci)
                .expect("alloc direct cmds")
        };
        Self {
            device,
            pool,
            cmds: [v[0], v[1], v[2]],
        }
    }

    fn submit_compose(
        &self,
        ring: &ComposeRing,
        composer: &PresentComposer,
        desired_extent: SurfaceExtent,
        params: &ComposeParams,
        frame_token: u64,
    ) -> bool {
        let Some(slot) = ring
            .try_acquire_compose_slot(desired_extent)
            .expect("try_acquire_compose_slot")
        else {
            return false;
        };

        let cmd = self.cmds[slot.slot_index];
        // SAFETY: `slot` is guaranteed GPU-retired by `try_acquire_compose_slot`.
        unsafe {
            self.device
                .raw()
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .expect("reset compose cmd");
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .raw()
                .begin_command_buffer(cmd, &begin)
                .expect("begin compose cmd");
            composer
                .record_compose(
                    cmd,
                    slot.slot_index,
                    slot.image,
                    slot.view,
                    slot.extent,
                    params,
                )
                .expect("record_compose");
            self.device
                .raw()
                .end_command_buffer(cmd)
                .expect("end compose cmd");
        }

        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(slot.compose_timeline)
            .value(slot.compose_signal_value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = [vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signals)];

        self.device.queues().direct.with_exec_lock(|vk_q| {
            // SAFETY: Unified queue lock held across `vkQueueSubmit2`.
            unsafe {
                self.device
                    .raw()
                    .queue_submit2(vk_q, &submit, vk::Fence::null())
                    .expect("submit compose");
            }
        });

        let hdr10 = params.output_transfer == TransferFunction::Hdr10St2084;
        ring.publish_compose_slot(&slot, frame_token, false, hdr10)
            .expect("publish_compose_slot");
        true
    }
}

impl Drop for DirectComposePool {
    fn drop(&mut self) {
        // SAFETY: Callers drain GPU work before dropping the pool.
        unsafe { self.device.raw().destroy_command_pool(self.pool, None) };
    }
}

fn pixel_rgba8(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y as usize) * (width as usize) + (x as usize)) * 4;
    [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]]
}

#[test]
fn vvl_compose_1_and_2_plane_sdr_hdr_and_linear_readback() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };
    if instance.is_validation_active() {
        assert!(
            instance.is_sync_validation_active(),
            "Synchronization Validation must be active"
        );
    }
    eprintln!(
        "vk-present VVL test device: {} (vvl_active={}, sync_val_active={}, present_dedicated={})",
        device.caps().identity.device_name,
        instance.is_validation_active(),
        instance.is_sync_validation_active(),
        device.queues().present.dedicated,
    );

    {
        let host = Arc::new(HeadlessSurfaceHost::new(64, 48));
        let ring = Arc::new(ComposeRing::new(device.clone(), SurfaceExtent::new(64, 48)).unwrap());
        let composer = PresentComposer::new(device.clone()).unwrap();
        let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
        let worker = PresentWorker::spawn(
            device.clone(),
            host.clone(),
            ring.clone(),
            pacer.clone(),
            PresentWorkerConfig {
                swapchain: SwapchainConfig {
                    vsync: true,
                    enable_readback: true,
                    headless_format: vk::Format::R8G8B8A8_UNORM,
                },
                ..PresentWorkerConfig::default()
            },
        )
        .unwrap();
        let handle = worker.handle();
        let direct_pool = DirectComposePool::new(device.clone());
        let direct_q = device.queues().direct.clone();

        // Plane 0: 16:9 red-ish SDR texture (64x36), RGBA = (200, 50, 20, 255).
        let tex_game = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            SurfaceExtent::new(64, 36),
            [200, 50, 20, 255],
        );
        // Plane 1: 16:9 blue UI overlay (64x36), straight alpha 50% (RGBA = 0, 100, 255, 128).
        let tex_ui = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            SurfaceExtent::new(64, 36),
            [0, 100, 255, 128],
        );
        // Plane 2: pure SDR white (255, 255, 255, 255) for HDR10 PQ verification.
        let tex_white = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            SurfaceExtent::new(32, 32),
            [255, 255, 255, 255],
        );

        // 1. Single-plane PreserveAspectFit (16:9 inside 64x48 -> 6 px letterbox top & bottom).
        let p1 = ComposeParams::single_plane(
            tex_game.as_plane(ScalingMode::PreserveAspectFit, TransferFunction::SdrSrgb, false),
            TransferFunction::SdrSrgb,
        );
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(64, 48), &p1, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();

        let cap1 = host.last_captured_frame().expect("captured frame 1");
        assert_eq!(cap1.extent, SurfaceExtent::new(64, 48));
        // Top letterbox bar at y=1 must be solid black.
        assert_eq!(pixel_rgba8(&cap1.pixels, 64, 32, 1), [0, 0, 0, 255]);
        // Center pixel at (32, 24) must match plane 0 RGB (within +-2 LSB for f16/sRGB roundtrip).
        let c1 = pixel_rgba8(&cap1.pixels, 64, 32, 24);
        assert!(
            (c1[0] as i32 - 200).abs() <= 2
                && (c1[1] as i32 - 50).abs() <= 2
                && (c1[2] as i32 - 20).abs() <= 2,
            "unexpected 1-plane center pixel: {c1:?}"
        );

        // 2. Two-plane linear-light alpha blend (UI overlay over game plane).
        let p2 = ComposeParams::two_plane(
            tex_game.as_plane(ScalingMode::Stretch, TransferFunction::SdrSrgb, false),
            tex_ui.as_plane(ScalingMode::Stretch, TransferFunction::SdrSrgb, true),
            TransferFunction::SdrSrgb,
        );
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(64, 48), &p2, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();

        let cap2 = host.last_captured_frame().expect("captured frame 2");
        let c2 = pixel_rgba8(&cap2.pixels, 64, 32, 24);
        let alpha = 128.0f32 / 255.0;
        let expected_r =
            (srgb_encode_f32((1.0 - alpha) * srgb_decode_f32(200.0 / 255.0)) * 255.0).round() as i32;
        let expected_b = (srgb_encode_f32(
            alpha * srgb_decode_f32(1.0) + (1.0 - alpha) * srgb_decode_f32(20.0 / 255.0),
        ) * 255.0)
            .round() as i32;
        assert!(
            (c2[0] as i32 - expected_r).abs() <= 3 && (c2[2] as i32 - expected_b).abs() <= 3,
            "linear-light 2-plane blend mismatch: got {c2:?}, expected R~{expected_r}, B~{expected_b}"
        );

        // 3. LinearPassThrough verification (128/255 linear -> ~128/255 output without sRGB lift!).
        let tex_mid = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            SurfaceExtent::new(32, 32),
            [128, 64, 32, 255],
        );
        let p_lin = ComposeParams::single_plane(
            tex_mid.as_plane(ScalingMode::Stretch, TransferFunction::LinearPassThrough, false),
            TransferFunction::LinearPassThrough,
        );
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(64, 48), &p_lin, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();
        let cap_lin = host.last_captured_frame().expect("linear capture");
        let c_lin = pixel_rgba8(&cap_lin.pixels, 64, 16, 16);
        assert!(
            (c_lin[0] as i32 - 128).abs() <= 2 && (c_lin[1] as i32 - 64).abs() <= 2,
            "LinearPassThrough mismatch: got {c_lin:?}"
        );

        // 4. HDR10 ST.2084 output verification (SDR white 203 nits -> ~0.5807 PQ -> ~148/255 in 8-bit or ~594/1023 in 10-bit).
        host.set_color_space(SurfaceColorSpace::Hdr10St2084);
        let p_hdr = ComposeParams::single_plane(
            tex_white.as_plane(ScalingMode::Stretch, TransferFunction::SdrSrgb, false),
            TransferFunction::Hdr10St2084,
        );
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(64, 48), &p_hdr, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();
        let cap_hdr = host.last_captured_frame().expect("hdr10 capture");
        assert_eq!(cap_hdr.format, vk::Format::A2B10G10R10_UNORM_PACK32);
        assert_eq!(cap_hdr.color_space, SurfaceColorSpace::Hdr10St2084);
        let word = u32::from_le_bytes(pixel_rgba8(&cap_hdr.pixels, 64, 32, 24));
        let r10 = (word & 0x3FF) as f32 / 1023.0;
        let expected_pq = nits_to_pq_f32(203.0);
        assert!(
            (r10 - expected_pq).abs() < 0.02,
            "HDR10 ST.2084 white mismatch: got {r10:.4}, expected ~{expected_pq:.4}"
        );

        worker.shutdown();
        ring.wait_all_idle(5_000_000_000).unwrap();
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "1-2 plane SDR/HDR/Linear composition & readback");
}

#[test]
fn vvl_present_worker_mailbox_burst_supersede_and_readback() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };

    {
        let extent = SurfaceExtent::new(64, 64);
        let host = Arc::new(HeadlessSurfaceHost::new(extent.width, extent.height));
        let ring = Arc::new(ComposeRing::new(device.clone(), extent).unwrap());
        let composer = PresentComposer::new(device.clone()).unwrap();
        let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
        let worker = PresentWorker::spawn(
            device.clone(),
            host.clone(),
            ring.clone(),
            pacer.clone(),
            PresentWorkerConfig {
                swapchain: SwapchainConfig {
                    vsync: false,
                    enable_readback: true,
                    headless_format: vk::Format::R8G8B8A8_UNORM,
                },
                poll_interval: Duration::from_millis(5),
                ..PresentWorkerConfig::default()
            },
        )
        .unwrap();
        let handle = worker.handle();
        let direct_pool = DirectComposePool::new(device.clone());
        let direct_q = device.queues().direct.clone();

        let tex_burst = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            extent,
            [240, 20, 20, 255],
        );
        let tex_final = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            extent,
            [20, 230, 60, 255],
        );

        let p_burst = ComposeParams::single_plane(
            tex_burst.as_plane(ScalingMode::Stretch, TransferFunction::LinearPassThrough, false),
            TransferFunction::LinearPassThrough,
        );
        let p_final = ComposeParams::single_plane(
            tex_final.as_plane(ScalingMode::Stretch, TransferFunction::LinearPassThrough, false),
            TransferFunction::LinearPassThrough,
        );

        // Rapidly publish a burst without notifying until mid-burst so mailbox superseding occurs!
        let mut published = 0u64;
        for i in 0..24u64 {
            if direct_pool.submit_compose(&ring, &composer, extent, &p_burst, 0) {
                published += 1;
            }
            if i % 6 == 0 {
                handle.notify_frame_ready().unwrap();
            }
        }
        assert!(published >= 2, "burst should publish multiple frames");

        // Wait briefly for worker to drain active slot, then submit the sentinel green frame.
        handle.flush().unwrap();
        ring.wait_all_idle(5_000_000_000).unwrap();
        assert!(direct_pool.submit_compose(&ring, &composer, extent, &p_final, 0));
        handle.notify_frame_ready().unwrap();
        let stats = handle.flush().unwrap();
        assert!(stats.swapchain.presented_frames >= 1);

        let mb_stats = ring.stats();
        assert!(
            mb_stats.frames_superseded > 0 || mb_stats.frames_busy_skipped > 0,
            "rapid burst must exercise non-blocking mailbox supersede or busy-skip: {mb_stats:?}"
        );

        let cap = host.last_captured_frame().expect("sentinel frame captured");
        let px = pixel_rgba8(&cap.pixels, extent.width, 32, 32);
        assert!(
            (px[0] as i32 - 20).abs() <= 2
                && (px[1] as i32 - 230).abs() <= 2
                && (px[2] as i32 - 60).abs() <= 2,
            "final sentinel pixel mismatch: {px:?}"
        );

        worker.shutdown();
        ring.wait_all_idle(5_000_000_000).unwrap();
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "mailbox burst supersede & readback");
}

#[test]
fn vvl_wsi_lifecycle_resize_minimize_hdr_switch_faults_and_drain_recovery() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };

    {
        let host = Arc::new(HeadlessSurfaceHost::new(64, 48));
        let ring = Arc::new(ComposeRing::new(device.clone(), SurfaceExtent::new(64, 48)).unwrap());
        let composer = PresentComposer::new(device.clone()).unwrap();
        let clock = Arc::new(ManualClock::new());
        let pacer = Arc::new(FramePacer::new(clock.clone(), None, false));
        assert_eq!(pacer.set_frame_interval(16_000, 2), PacerStatus::Ok);
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );

        let worker = PresentWorker::spawn(
            device.clone(),
            host.clone(),
            ring.clone(),
            pacer.clone(),
            PresentWorkerConfig {
                swapchain: SwapchainConfig {
                    vsync: true,
                    enable_readback: true,
                    headless_format: vk::Format::R8G8B8A8_UNORM,
                },
                want_pointer_capture_when_focused: true,
                ..PresentWorkerConfig::default()
            },
        )
        .unwrap();
        let handle = worker.handle();
        let direct_pool = DirectComposePool::new(device.clone());
        let direct_q = device.queues().direct.clone();

        let tex = TestTexture::new_rgba8(
            device.clone(),
            direct_pool.pool,
            &direct_q,
            SurfaceExtent::new(32, 32),
            [40, 120, 220, 255],
        );
        let params = ComposeParams::single_plane(
            tex.as_plane(ScalingMode::Stretch, TransferFunction::LinearPassThrough, false),
            TransferFunction::LinearPassThrough,
        );

        // 1. Focus loss & regain pointer-capture policy.
        handle.set_want_pointer_capture(true).unwrap();
        handle.flush().unwrap();
        assert!(host.pointer_captured());
        host.set_focused(false);
        handle.flush().unwrap();
        assert!(!host.pointer_captured());
        host.set_focused(true);
        handle.flush().unwrap();
        assert!(host.pointer_captured());

        // 2. Resize 64x48 -> 96x64.
        host.set_extent(96, 64);
        ring.wait_all_idle(5_000_000_000).unwrap();
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(96, 64), &params, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();
        assert_eq!(
            host.last_captured_frame().unwrap().extent,
            SurfaceExtent::new(96, 64)
        );

        // 3. Minimize to 0x0 -> composed frame triggers clean drain recovery & pacer ticks!
        host.set_extent(0, 0);
        clock.advance_us(16_000);
        ring.wait_all_idle(5_000_000_000).unwrap();
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(96, 64), &params, 0));
        handle.notify_frame_ready().unwrap();
        let min_stats = handle.flush().unwrap();
        assert!(min_stats.swapchain.minimized_skips >= 1);
        assert!(min_stats.drain_recoveries >= 1);
        assert!(pacer.minimized_ticks() >= 1);

        // 4. Restore extent to 80x60.
        host.set_extent(80, 60);
        ring.wait_all_idle(5_000_000_000).unwrap();
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(80, 60), &params, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();
        assert_eq!(
            host.last_captured_frame().unwrap().extent,
            SurfaceExtent::new(80, 60)
        );

        // 5. Simulated SUBOPTIMAL, OUT_OF_DATE, SURFACE_LOST, and FULL_SCREEN_EXCLUSIVE_MODE_LOST!
        for fault in [
            SimulatedWsiFault::Suboptimal,
            SimulatedWsiFault::OutOfDate,
            SimulatedWsiFault::SurfaceLost,
            SimulatedWsiFault::FullScreenExclusiveModeLost,
        ] {
            handle.inject_acquire_fault(fault).unwrap();
            ring.wait_all_idle(5_000_000_000).unwrap();
            assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(80, 60), &params, 0));
            handle.notify_frame_ready().unwrap();
            handle.flush().unwrap();
        }

        // 6. Final recovery frame verifies zero leaked slots and intact pixel readback!
        ring.wait_all_idle(5_000_000_000).unwrap();
        assert!(direct_pool.submit_compose(&ring, &composer, SurfaceExtent::new(80, 60), &params, 0));
        handle.notify_frame_ready().unwrap();
        let final_stats = handle.flush().unwrap();

        assert!(final_stats.swapchain.suboptimal_count >= 1);
        assert!(final_stats.swapchain.out_of_date_count >= 1);
        assert!(final_stats.swapchain.surface_lost_count >= 1);
        assert!(final_stats.swapchain.fse_lost_count >= 1);
        assert!(host.surface_create_count() >= 2, "SURFACE_LOST must invoke SurfaceHost::create_vk_surface");
        assert!(final_stats.drain_recoveries >= 4);

        // Verify all 3 compose slots returned cleanly to Free (zero leaked slots!).
        for slot in ring.slots_snapshot() {
            assert_eq!(slot.state, SlotState::Free, "leaked slot: {slot:?}");
        }

        let cap = host.last_captured_frame().expect("post-recovery readback");
        let px = pixel_rgba8(&cap.pixels, 80, 40, 30);
        assert!(
            (px[0] as i32 - 40).abs() <= 2
                && (px[1] as i32 - 120).abs() <= 2
                && (px[2] as i32 - 220).abs() <= 2,
            "post-recovery pixel mismatch: {px:?}"
        );

        worker.shutdown();
        ring.wait_all_idle(5_000_000_000).unwrap();
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "WSI lifecycle faults, resize, minimize & drain recovery");
}

#[test]
fn vvl_device_lost_unblocks_waiters_and_shuts_down_cleanly() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };

    {
        let extent = SurfaceExtent::new(32, 32);
        let host = Arc::new(HeadlessSurfaceHost::new(extent.width, extent.height));
        let ring = Arc::new(ComposeRing::new(device.clone(), extent).unwrap());
        let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
        assert_eq!(pacer.set_frame_interval(16_000, 1), PacerStatus::Ok);
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );

        let worker = PresentWorker::spawn(
            device.clone(),
            host.clone(),
            ring.clone(),
            pacer.clone(),
            PresentWorkerConfig::default(),
        )
        .unwrap();
        let handle = worker.handle();

        // Spawn a title thread blocked on WaitFrameEventX.
        let pacer_bg = pacer.clone();
        let waiter = thread::spawn(move || {
            pacer_bg.wait_frame_event(
                FrameEventKind::Origin,
                INFINITE_TIMEOUT_MS,
                FrameWaitFlags::NONE,
            )
        });
        thread::sleep(Duration::from_millis(10));

        handle.inject_device_lost("simulated GPU hang");
        assert!(handle.is_device_lost());
        assert!(handle.flush().is_err());

        let outcome = waiter.join().expect("pacer waiter must unblock");
        assert_eq!(outcome.status, PacerStatus::DeviceLost);

        worker.shutdown();
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "DeviceLost injection & clean shutdown");
}

#[test]
fn vvl_compose_abort_never_orphans_timeline_and_swapchain_non_thrash_and_sem_tracking() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };

    {
        let extent = SurfaceExtent::new(64, 64);
        let ring = Arc::new(ComposeRing::new(device.clone(), extent).unwrap());

        // 1. Acquire a compose slot, then abort BEFORE any GPU submit (reserving compose_signal_value=1
        // without signaling it on any queue). `wait_all_idle` and `Drop` MUST return immediately
        // instead of stalling 5s on an orphaned timeline reservation!
        let aborted = ring
            .try_acquire_compose_slot(extent)
            .unwrap()
            .expect("slot available");
        assert_eq!(aborted.compose_signal_value, 1);
        ring.abort_compose_slot(aborted.slot_index);

        let t0 = std::time::Instant::now();
        assert!(ring.wait_all_idle(5_000_000_000).unwrap());
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "wait_all_idle stalled on aborted compose reservation: {:?}",
            t0.elapsed()
        );

        // Also verify reserving a present timeline value that is never submitted does not stall wait_all_idle.
        let _unused_present_val = ring.reserve_present_signal_value();
        let t1 = std::time::Instant::now();
        assert!(ring.wait_all_idle(5_000_000_000).unwrap());
        assert!(
            t1.elapsed() < Duration::from_millis(500),
            "wait_all_idle stalled on unsubmitted present reservation: {:?}",
            t1.elapsed()
        );

        // 2. Verify SwapchainManager requested_* vs negotiated non-thrash + acquire_sem tracking.
        let host = Arc::new(HeadlessSurfaceHost::new(64, 64));
        let mut mgr = vk_present::SwapchainManager::new(
            device.clone(),
            host.clone(),
            SwapchainConfig::default(),
        )
        .unwrap();
        let initial_recreates = mgr.stats().recreate_count;
        assert_eq!(initial_recreates, 1);

        // Repeated ensure_ready calls with unchanged host request MUST NOT recreate.
        for _ in 0..5 {
            assert!(mgr.ensure_ready(true).unwrap());
        }
        assert_eq!(
            mgr.stats().recreate_count,
            initial_recreates,
            "ensure_ready must not thrash swapchain recreation when host request is unchanged"
        );

        // Verify acquire_sem_last_present_val tracking helper is monotonic and bounds-safe.
        mgr.record_acquire_sem_present_val(Some(0), 7);
        assert_eq!(mgr.acquire_sem_last_present_val(0), 0); // headless has 0 WSI acquire_sems
        assert_eq!(mgr.acquire_sem_last_present_val(99), 0);

        drop(mgr);
        drop(ring);
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "abort non-orphan timeline & swapchain non-thrash");
}

#[test]
fn vvl_fps_overlay_renders_top_left_pill_and_digits_preserving_exterior() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };

    {
        let extent = SurfaceExtent::new(160, 64);
        let host = Arc::new(HeadlessSurfaceHost::new(extent.width, extent.height));
        let ring = Arc::new(ComposeRing::new(device.clone(), extent).unwrap());
        let composer = PresentComposer::new(device.clone()).unwrap();
        let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
        let direct_q = device.queues().direct.clone();
        let direct_pool = DirectComposePool::new(device.clone());
        let worker = PresentWorker::spawn(
            device.clone(),
            host.clone(),
            ring.clone(),
            pacer,
            PresentWorkerConfig::default(),
        )
        .unwrap();
        let handle = worker.handle();

        // Uniform mid-blue background so dark pill + bright digits both stand out cleanly.
        let bg = [40u8, 90, 170, 255];
        let tex_bg = TestTexture::new_rgba8(device.clone(), direct_pool.pool, &direct_q, extent, bg);

        // 1. Compose WITHOUT FPS overlay: top-left region matches background verbatim.
        let p_off = ComposeParams::single_plane(
            tex_bg.as_plane(ScalingMode::Stretch, TransferFunction::SdrSrgb, false),
            TransferFunction::SdrSrgb,
        );
        assert!(direct_pool.submit_compose(&ring, &composer, extent, &p_off, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();
        let cap_off = host.last_captured_frame().expect("captured frame without overlay");
        let off_tl = pixel_rgba8(&cap_off.pixels, extent.width, 20, 16);
        assert!(
            (off_tl[0] as i32 - bg[0] as i32).abs() <= 2
                && (off_tl[1] as i32 - bg[1] as i32).abs() <= 2
                && (off_tl[2] as i32 - bg[2] as i32).abs() <= 2,
            "disabled overlay must not modify top-left pixels: {off_tl:?}"
        );

        // 2. Compose WITH FPS overlay (`60.0 FPS`): top-left pill draws both dark background
        //    and crisp bright glyph pixels while exterior pixels remain untouched.
        let p_on = ComposeParams::single_plane(
            tex_bg.as_plane(ScalingMode::Stretch, TransferFunction::SdrSrgb, false),
            TransferFunction::SdrSrgb,
        )
        .with_fps_overlay(Some(60.0));
        assert!(direct_pool.submit_compose(&ring, &composer, extent, &p_on, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();
        let cap_on = host.last_captured_frame().expect("captured frame with overlay");

        let mut dark_pill_pixels = 0usize;
        let mut bright_glyph_pixels = 0usize;
        for y in 6..28u32 {
            for x in 10..118u32 {
                let px = pixel_rgba8(&cap_on.pixels, extent.width, x, y);
                if px[2] < 100 && px[0] < 70 && px[1] < 80 {
                    dark_pill_pixels += 1;
                }
                if px[0] >= 180 && px[1] >= 190 && px[2] >= 190 {
                    bright_glyph_pixels += 1;
                }
            }
        }
        assert!(
            dark_pill_pixels >= 400,
            "expected semi-transparent dark pill pixels in top-left corner, got {dark_pill_pixels}"
        );
        assert!(
            bright_glyph_pixels >= 120,
            "expected crisp bright bitmap glyph pixels for '60.0 FPS', got {bright_glyph_pixels}"
        );

        // Exterior bottom-right pixel must remain identical to the background color.
        let ext_px = pixel_rgba8(&cap_on.pixels, extent.width, 150, 56);
        assert!(
            (ext_px[0] as i32 - bg[0] as i32).abs() <= 2
                && (ext_px[1] as i32 - bg[1] as i32).abs() <= 2
                && (ext_px[2] as i32 - bg[2] as i32).abs() <= 2,
            "exterior pixels outside FPS pill must be untouched: {ext_px:?}"
        );

        worker.shutdown();
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "top-left GPU FPS overlay readback");
}

#[test]
fn vvl_box_downscale_3x_integrates_thin_vertical_lines_without_aliasing() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };

    {
        let src_ext = SurfaceExtent::new(192, 96);
        let dst_ext = SurfaceExtent::new(64, 32);
        let host = Arc::new(HeadlessSurfaceHost::new(dst_ext.width, dst_ext.height));
        let ring = Arc::new(ComposeRing::new(device.clone(), dst_ext).unwrap());
        let composer = PresentComposer::new(device.clone()).unwrap();
        let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
        let direct_q = device.queues().direct.clone();
        let direct_pool = DirectComposePool::new(device.clone());
        let worker = PresentWorker::spawn(
            device.clone(),
            host.clone(),
            ring.clone(),
            pacer,
            PresentWorkerConfig::default(),
        )
        .unwrap();
        let handle = worker.handle();

        // 1-texel-wide vertical white lines on every 3rd column (`x % 3 == 2`) — the exact
        // pattern dropped by a 2x2 bilinear tap at 3.0x downscale (e.g. 4K -> 720p UI text).
        let mut pixels = vec![0u8; (src_ext.width * src_ext.height * 4) as usize];
        for y in 0..src_ext.height {
            for x in 0..src_ext.width {
                let off = ((y * src_ext.width + x) * 4) as usize;
                let v = if x % 3 == 2 { 255u8 } else { 0u8 };
                pixels[off] = v;
                pixels[off + 1] = v;
                pixels[off + 2] = v;
                pixels[off + 3] = 255;
            }
        }
        let tex_stripes =
            TestTexture::new_rgba8_pixels(device.clone(), direct_pool.pool, &direct_q, src_ext, &pixels);
        let mut plane = tex_stripes.as_plane(ScalingMode::Stretch, TransferFunction::SdrSrgb, false);
        plane.point_filter = false;

        let params = ComposeParams::single_plane(plane, TransferFunction::SdrSrgb);
        assert!(direct_pool.submit_compose(&ring, &composer, dst_ext, &params, 0));
        handle.notify_frame_ready().unwrap();
        handle.flush().unwrap();

        let cap = host.last_captured_frame().expect("captured 3x downscale frame");
        let expected_srgb = (srgb_encode_f32(1.0 / 3.0) * 255.0).round() as i32;
        for x in 0..dst_ext.width {
            let px = pixel_rgba8(&cap.pixels, dst_ext.width, x, dst_ext.height / 2);
            assert!(
                (px[0] as i32 - expected_srgb).abs() <= 4
                    && (px[1] as i32 - expected_srgb).abs() <= 4
                    && (px[2] as i32 - expected_srgb).abs() <= 4,
                "3x box downscale at x={x} must integrate 1/3 coverage (~{expected_srgb}), got {px:?}"
            );
        }

        worker.shutdown();
        device.wait_idle().unwrap();
    }

    drop(device);
    assert_zero_vvl_errors(&instance, "3x linear-light box downscale filter");
}

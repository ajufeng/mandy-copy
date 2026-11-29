//! Suite 4: Textures & Present CPU/GPU Benchmarks (`vk-textures`, `vk-present`).
//!
//! Measures:
//! - `vk-textures`: XG surface sizing (`SurfaceLayout::compute`), `SW_64KB_S` & `SW_64KB_D`
//!   tile/detile throughput (MiB/s), `TextureRegistry::on_frames_mutated` zero-polling invalidation
//!   and `StreamManager::publish_streamed_texture` refill (us), plus live GPU multi-mip upload and
//!   `minLod` view creation (ms).
//! - `vk-present`: `FramePacer` tick/schedule latency (ns) and live headless 3-slot mailbox
//!   compose throughput (ms/frame & FPS).

use std::hint::black_box;
use std::sync::Arc;

use ash::vk;
use vk_backend::{ImageDimension, VulkanDevice};
use vk_cmd_ir::ResourceId;
use vk_memory::{FrameHandle, PhysFrameId, TextureShape, make_synthetic_texture_key};
use vk_present::{
    COMPOSE_SLOT_COUNT, ComposeParams, ComposeRing, FrameEventKind, FramePacer, FrameWaitFlags,
    HeadlessSurfaceHost, ManualClock, PlaneDesc, PresentComposer, PresentSync, PresentWorker,
    PresentWorkerConfig, ScalingMode, SurfaceExtent, SwapchainConfig, TransferFunction,
};
use vk_scheduler::{QueueScheduler, SchedulerConfig};
use vk_textures::format::DXGI_FORMAT_R8G8B8A8_UNORM;
use vk_textures::{
    GpuTexture, GpuTextureCreateInfo, SampledViewDesc, StreamManager, SurfaceDesc,
    SurfaceDimension, SurfaceLayout, SwizzleMode, TextureOwnership, TextureRegistration,
    TextureRegistry, TsharpSlotRequest, create_sampled_view, upload_linear_mip,
};

use crate::stats::{
    BenchConfig, BenchResult, GpuContext, TargetSpec, Throughput, measure_samples,
    measure_with_setup,
};

const SUITE_TEX: &str = "textures";
const SUITE_PRES: &str = "present";

fn bench_textures_cpu(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    // 1. XG surface sizing (`SurfaceLayout::compute`).
    if cfg.matches(SUITE_TEX, "xg_surface_sizing") {
        let descs = [
            SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 1024,
                height: 1024,
                depth_or_layers: 1,
                mip_levels: 11,
                element_bytes: 16,
                block_dim: 4,
                samples: 1,
                swizzle: SwizzleMode::Sw64KbS,
            },
            SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 1920,
                height: 1080,
                depth_or_layers: 1,
                mip_levels: 1,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: SwizzleMode::Sw64KbD,
            },
            SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 512,
                height: 512,
                depth_or_layers: 6,
                mip_levels: 10,
                element_bytes: 8,
                block_dim: 4,
                samples: 1,
                swizzle: SwizzleMode::Sw64KbS,
            },
            SurfaceDesc {
                dimension: SurfaceDimension::Tex3d,
                width: 128,
                height: 128,
                depth_or_layers: 64,
                mip_levels: 8,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: SwizzleMode::Sw64KbS,
            },
        ];

        const REPS: usize = 64;
        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_samples(warmup, iters, (REPS * descs.len()) as f64, || {
            let mut acc = 0u64;
            for _ in 0..REPS {
                for &d in &descs {
                    let layout = SurfaceLayout::compute(black_box(d)).expect("compute layout");
                    acc = acc.wrapping_add(layout.total_bytes);
                }
            }
            acc
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_TEX,
            "xg_surface_sizing",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            "mix of 2D BC7/RGBA8/cube/3D SW_64KB_S & _D",
        ));
    }

    // 2. SW_64KB_S & SW_64KB_D tile + detile throughput (MiB/s).
    for (name, swizzle) in [
        ("sw64kb_s_tile_detile", SwizzleMode::Sw64KbS),
        ("sw64kb_d_tile_detile", SwizzleMode::Sw64KbD),
    ] {
        if !cfg.matches(SUITE_TEX, name) {
            continue;
        }
        let layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: 256,
            height: 256,
            depth_or_layers: 1,
            mip_levels: 1,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle,
        })
        .expect("compute 256x256 RGBA8 layout");
        let linear_bytes = 256 * 256 * 4;
        let src_linear: Vec<u8> = (0..linear_bytes).map(|i| ((i * 19) & 0xFF) as u8).collect();
        let mut tiled = vec![0u8; layout.total_bytes as usize];
        let mut dst_linear = vec![0u8; linear_bytes];

        // Round-trip sanity check before timing.
        layout.tile_subresource(&src_linear, 0, 0, &mut tiled).unwrap();
        layout.detile_subresource(&tiled, 0, 0, &mut dst_linear).unwrap();
        assert_eq!(src_linear, dst_linear, "{name} tile/detile roundtrip mismatch");

        let (warmup, iters) = cfg.resolve_counts(3, 50);
        let stats = measure_samples(warmup, iters, 1.0, || {
            layout
                .tile_subresource(black_box(&src_linear), 0, 0, &mut tiled)
                .unwrap();
            let n = layout
                .detile_subresource(black_box(&tiled), 0, 0, &mut dst_linear)
                .unwrap();
            let _ = black_box(&dst_linear);
            n ^ usize::from(dst_linear[0])
        });
        // Two passes (256 KiB tile + 256 KiB detile = 512 KiB processed per iter).
        let bytes_moved = (linear_bytes * 2) as f64;
        let mib_per_sec = if stats.mean_ns > 0.0 {
            (bytes_moved / (1024.0 * 1024.0)) * 1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_TEX,
            name,
            stats,
            Throughput::MiBPerSec(mib_per_sec),
            TargetSpec::Info,
            "256x256 RGBA8 tile + detile (512 KiB/iter)",
        ));
    }

    // 3. TextureRegistry `on_frames_mutated` zero-polling invalidation + `publish_streamed_texture` refill.
    if cfg.matches(SUITE_TEX, "registry_inval_and_refill") {
        const NUM_TEX: usize = 64;
        let xmem_base = 0x0000_2300_0000_0000u64;
        let shape = TextureShape {
            width: 128,
            height: 128,
            samples: 1,
            mip_levels: 8,
            array_layers: 1,
        };

        let make_state = || {
            let mut registry = TextureRegistry::new(xmem_base);
            let mut tex_ids = Vec::with_capacity(NUM_TEX);
            let mut frame_ids = Vec::with_capacity(NUM_TEX);
            let mut synth_vas = Vec::with_capacity(NUM_TEX);

            for i in 0..NUM_TEX {
                let off = ((i as u32) + 1) * 0x0004_0000;
                let synth_va = make_synthetic_texture_key(off).expect("synthetic key");
                let (tid, _) = registry.register(TextureRegistration {
                    resource_id: ResourceId(1000 + i as u64),
                    guest_va: synth_va,
                    other_view_va: None,
                    active_span: (synth_va, synth_va + 0x4_0000),
                    gpu_owned_span: None,
                    in_known_heap: true,
                    dxgi_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    shape,
                    total_mips: 8,
                    initial_uploaded_mip_mask: 0,
                    pending_stream: true,
                    ownership: TextureOwnership::TitleCpu,
                    allow_depth_stencil: false,
                    allow_render_target: false,
                    allow_uav: false,
                    is_live_gpu_target: false,
                });
                let fid = PhysFrameId((i + 1) as u32);
                registry.attach_frames(tid, &[FrameHandle::new(fid, 1)]);
                tex_ids.push(tid);
                frame_ids.push(fid);
                synth_vas.push(synth_va);
            }

            let mut stream = StreamManager::new();
            for (i, &va) in synth_vas.iter().take(16).enumerate() {
                let _ = stream
                    .evaluate_tsharp_slot(
                        &registry,
                        TsharpSlotRequest {
                            slot_va: 0x4000 + (i as u64) * 32,
                            raw_addr: va,
                            other_view_addr: None,
                            view_first_mip: 0,
                            view_mip_count: 8,
                            tsharp_min_lod: 0.0,
                            expected_shape: shape,
                            descriptor_kind: 1,
                        },
                        |_, _| None,
                    )
                    .unwrap();
            }
            (registry, stream, tex_ids, frame_ids)
        };

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_with_setup(
            warmup,
            iters,
            1.0,
            |_| make_state(),
            |(registry, stream, tex_ids, frame_ids)| {
                // Zero-polling invalidation across 16 mutated 64 KiB frames + 16 streamed refills.
                let invalidated = registry.on_frames_mutated(&frame_ids[..16]);
                let drained = registry.drain_dirty_textures();
                let mut patched = 0usize;
                for &tid in &tex_ids[..16] {
                    let patches = stream
                        .publish_streamed_texture(registry, tid, 0xFF, |id, _, _| {
                            Some((id.0 as u32) + 1)
                        })
                        .unwrap();
                    patched += patches.len();
                }
                debug_assert_eq!(patched, 16);
                invalidated.len() + drained.len() + patched
            },
        );
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_TEX,
            "registry_inval_and_refill",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            "16 mutated frames -> invalidation + 16 T# dword6 refills",
        ));
    }
}

fn bench_textures_gpu(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_TEX, "gpu_multi_mip_upload_minlod") {
        return;
    }
    let Some(gpu) = gpu else {
        results.push(BenchResult::skipped(
            SUITE_TEX,
            "gpu_multi_mip_upload_minlod",
            "GPU disabled (--no-gpu)",
        ));
        return;
    };

    let device = Arc::clone(&gpu.device);
    let scheduler =
        QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default()).expect("spawn sched");
    let handle = scheduler.handle();

    let mip_levels = 9u32; // 256x256 down to 1x1
    let mut tex = GpuTexture::new(
        Arc::clone(&device),
        &GpuTextureCreateInfo {
            dimension: SurfaceDimension::Tex2d,
            width: 256,
            height: 256,
            depth_or_layers: 1,
            mip_levels,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            mutable_formats: Default::default(),
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            allow_host_image_copy: true,
        },
    )
    .expect("create 256x256 9-mip GpuTexture");

    let mip_bytes: Vec<Vec<u8>> = (0..mip_levels)
        .map(|m| {
            let ext = tex.mip_extent(m);
            vec![((m * 29 + 7) & 0xFF) as u8; (ext.width * ext.height * 4) as usize]
        })
        .collect();
    let total_upload_bytes: usize = mip_bytes.iter().map(Vec::len).sum();

    let (warmup, iters) = cfg.resolve_counts(2, 20);
    let stats = measure_samples(warmup, iters, 1.0, || {
        for m in 0..mip_levels {
            let _ = upload_linear_mip(
                &device,
                &handle,
                &mut tex,
                m,
                0,
                &mip_bytes[m as usize],
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .expect("upload_linear_mip");
        }
        // SAFETY: `tex.raw()` is a live 9-mip 2D RGBA8 image matching `SampledViewDesc`.
        let view = unsafe {
            create_sampled_view(
                Arc::clone(&device),
                SampledViewDesc {
                    resource_id: ResourceId(500),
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
                    tsharp_min_lod: 1.5,
                    lowest_resident_mip: 0,
                    needs_storage_slot: false,
                },
            )
            .expect("create_sampled_view")
        };
        let raw_view = view.as_ref().map(|v| v.raw());
        drop(view);
        raw_view
    });

    drop(tex);
    scheduler.shutdown();

    let mib_per_sec = if stats.mean_ns > 0.0 {
        ((total_upload_bytes as f64) / (1024.0 * 1024.0)) * 1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_TEX,
        "gpu_multi_mip_upload_minlod",
        stats,
        Throughput::MiBPerSec(mib_per_sec),
        TargetSpec::Info,
        format!(
            "256x256 9-mip ({} KiB) upload + minLod view (hic={})",
            total_upload_bytes / 1024,
            device.caps().host_image_copy
        ),
    ));
}

fn bench_present_cpu(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_PRES, "frame_pacer_tick_schedule") {
        return;
    }
    let clock = Arc::new(ManualClock::new());
    let pacer = FramePacer::new(Arc::clone(&clock), None, true);
    let _ = pacer.set_frame_interval(16_667, 2);
    let _ = pacer.schedule_frame_event(FrameEventKind::Origin, 0);

    const BATCH: usize = 64;
    let (warmup, iters) = cfg.resolve_counts(5, 200);
    let stats = measure_samples(warmup, iters, BATCH as f64, || {
        let mut last_tok = 0u64;
        for _ in 0..BATCH {
            clock.advance_us(16_667);
            let out = pacer.wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::CURRENT_TOKEN);
            if let Some(tok) = out.token {
                let _ = pacer.check_present_token(tok);
                pacer.commit_present_token(tok, PresentSync::default());
                last_tok = tok;
            }
        }
        last_tok
    });
    let ops = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_PRES,
        "frame_pacer_tick_schedule",
        stats,
        Throughput::OpsPerSec(ops),
        TargetSpec::max_p50_ns(2_000.0),
        "FramePacer wait_event + check + commit_present_token",
    ));
}

struct DirectComposeHelper {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    cmds: [vk::CommandBuffer; COMPOSE_SLOT_COUNT],
}

impl DirectComposeHelper {
    fn new(device: Arc<VulkanDevice>) -> Self {
        let family = device.queues().direct.family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(family);
        // SAFETY: `device` and `family` are valid.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .expect("create direct compose pool")
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(COMPOSE_SLOT_COUNT as u32);
        // SAFETY: `pool` was just created on `device`.
        let v = unsafe {
            device
                .raw()
                .allocate_command_buffers(&alloc_ci)
                .expect("alloc compose cmds")
        };
        Self {
            device,
            pool,
            cmds: [v[0], v[1], v[2]],
        }
    }

    fn submit_one(
        &self,
        ring: &ComposeRing,
        composer: &PresentComposer,
        extent: SurfaceExtent,
        params: &ComposeParams,
        token: u64,
    ) -> bool {
        let Some(slot) = ring
            .try_acquire_compose_slot(extent)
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
                .expect("reset cmd");
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .raw()
                .begin_command_buffer(cmd, &begin)
                .expect("begin cmd");
            composer
                .record_compose(cmd, slot.slot_index, slot.image, slot.view, slot.extent, params)
                .expect("record_compose");
            self.device.raw().end_command_buffer(cmd).expect("end cmd");
        }
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(slot.compose_timeline)
            .value(slot.compose_signal_value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submits = [vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signals)];
        self.device.queues().direct.with_exec_lock(|q| {
            // SAFETY: Direct queue exec lock held across `vkQueueSubmit2`.
            unsafe {
                self.device
                    .raw()
                    .queue_submit2(q, &submits, vk::Fence::null())
                    .expect("queue_submit2 compose");
            }
        });
        ring.publish_compose_slot(&slot, token, false, false)
            .expect("publish_compose_slot");
        true
    }
}

impl Drop for DirectComposeHelper {
    fn drop(&mut self) {
        // Ensure all submitted compose work on this command pool has completed even on unwind.
        let _ = self.device.wait_idle();
        // SAFETY: `device.wait_idle()` completed above so no command buffer in `self.pool` is pending.
        unsafe {
            self.device.raw().destroy_command_pool(self.pool, None);
        }
    }
}

fn bench_present_gpu(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_PRES, "gpu_mailbox_compose_3slot") {
        return;
    }
    let Some(gpu) = gpu else {
        results.push(BenchResult::skipped(
            SUITE_PRES,
            "gpu_mailbox_compose_3slot",
            "GPU disabled (--no-gpu)",
        ));
        return;
    };

    let device = Arc::clone(&gpu.device);
    let extent = SurfaceExtent::new(256, 256);
    let host = Arc::new(HeadlessSurfaceHost::new(extent.width, extent.height));
    let ring = Arc::new(ComposeRing::new(Arc::clone(&device), extent).expect("ComposeRing::new"));
    let composer = PresentComposer::new(Arc::clone(&device)).expect("PresentComposer::new");
    let pacer = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
    let worker = PresentWorker::spawn(
        Arc::clone(&device),
        host.clone(),
        Arc::clone(&ring),
        Arc::clone(&pacer),
        PresentWorkerConfig {
            swapchain: SwapchainConfig {
                vsync: false,
                enable_readback: false,
                headless_format: vk::Format::R8G8B8A8_UNORM,
            },
            ..PresentWorkerConfig::default()
        },
    )
    .expect("PresentWorker::spawn");
    let present_handle = worker.handle();
    let direct_helper = DirectComposeHelper::new(Arc::clone(&device));

    // Create and upload one 256x256 RGBA8 source plane via `GpuTexture` + `QueueScheduler`.
    let sched = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
        .expect("spawn temp upload scheduler");
    let mut src_tex = GpuTexture::new(
        Arc::clone(&device),
        &GpuTextureCreateInfo {
            dimension: SurfaceDimension::Tex2d,
            width: extent.width,
            height: extent.height,
            depth_or_layers: 1,
            mip_levels: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            mutable_formats: Default::default(),
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            allow_host_image_copy: true,
        },
    )
    .expect("create compose source texture");
    let src_pixels = vec![0x80u8; (extent.width * extent.height * 4) as usize];
    let _ = upload_linear_mip(
        &device,
        &sched.handle(),
        &mut src_tex,
        0,
        0,
        &src_pixels,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("upload compose plane");
    sched.shutdown();

    // SAFETY: `src_tex` is a live 1-mip RGBA8 2D image.
    let src_view = unsafe {
        create_sampled_view(
            Arc::clone(&device),
            SampledViewDesc {
                resource_id: ResourceId(501),
                image: src_tex.raw(),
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
        .expect("create src view")
        .expect("non-empty src view")
    };

    let params = ComposeParams::single_plane(
        PlaneDesc {
            image: src_tex.raw(),
            view: src_view.raw(),
            format: vk::Format::R8G8B8A8_UNORM,
            extent,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            source_rect: None,
            scaling: ScalingMode::Stretch,
            point_filter: false,
            input_transfer: TransferFunction::SdrSrgb,
            straight_alpha: false,
        },
        TransferFunction::SdrSrgb,
    );

    let (warmup, iters) = cfg.resolve_counts(3, 30);
    let stats = measure_samples(warmup, iters, 1.0, || {
        while !direct_helper.submit_one(&ring, &composer, extent, &params, 0) {
            present_handle.flush().expect("flush mailbox");
        }
        present_handle.notify_frame_ready().expect("notify ready");
        present_handle.flush().expect("flush present");
        1usize
    });

    // Drain GPU before tearing down worker, command pool, composer, ring, and source image.
    present_handle.flush().expect("final flush");
    worker.shutdown();
    device.wait_idle().expect("wait_idle after present bench");
    drop(src_view);
    drop(src_tex);
    drop(direct_helper);
    drop(composer);
    drop(ring);

    let fps = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_PRES,
        "gpu_mailbox_compose_3slot",
        stats,
        Throughput::Fps(fps),
        TargetSpec::Info,
        "256x256 headless 3-slot mailbox compose + flush",
    ));
}

pub fn run(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    bench_textures_cpu(cfg, results);
    bench_textures_gpu(cfg, gpu, results);
    bench_present_cpu(cfg, results);
    bench_present_gpu(cfg, gpu, results);
}

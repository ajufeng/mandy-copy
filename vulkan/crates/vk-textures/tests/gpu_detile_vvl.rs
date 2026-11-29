//! Bit-exact live Vulkan 1.3/1.4 + Khronos Validation Layers + Synchronization Validation
//! differential tests for pure-BDA GPU Async-Compute Xbox texture detiling (`GpuDetilePipeline`,
//! `GpuDetileHelper`, `upload_tiled_subresource_gpu`).
//!
//! ALWAYS pin Raphael iGPU:
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-textures --test gpu_detile_vvl --offline -- --nocapture`

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{
    DeviceConfig, InstanceConfig, QueueRole, SurfaceMode, ValidationMode, VulkanDevice,
    VulkanInstance,
};
use vk_scheduler::{QueueScheduler, SchedulerConfig, SubmitWork};
use vk_textures::{
    BdaStagingBuffer, GPU_DETILE_SPIRV, GpuDetileBarrier, GpuDetileDispatch, GpuDetileHelper,
    GpuDetileParams, GpuDetilePipeline, GpuDetileSubresource, GpuTexture, GpuTextureCreateInfo,
    SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode, TextureError, readback_mip,
};

fn try_create_vvl_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-textures-gpu-detile-vvl".to_owned(),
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
        "gpu-detile VVL device: {} (direct_fam={}, compute_fam={}, max_wg_x={})",
        device.caps().identity.device_name,
        device.queues().direct.family_index,
        device.queues().async_compute.family_index,
        GpuDetilePipeline::new(Arc::clone(&device))
            .map(|p| p.max_workgroup_count_x())
            .unwrap_or(0),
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

/// Deterministic non-trivial synthetic pattern covering every byte position uniquely.
fn make_synthetic_linear(seed: u32, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
    for i in 0..len {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let b = ((state >> 24) as u8) ^ ((i as u32).wrapping_mul(31) as u8);
        out.push(b);
    }
    out
}

/// Builds a tiled surface filled with deterministic distinct data across every `(mip, layer)`.
fn build_tiled_surface(layout: &SurfaceLayout, seed: u32) -> Vec<u8> {
    let mut tiled = vec![0xCCu8; layout.total_bytes as usize];
    let layers = if layout.desc.dimension == SurfaceDimension::Tex3d {
        1
    } else {
        layout.slices
    };
    for layer in 0..layers {
        for mip in 0..layout.desc.mip_levels {
            let m = layout.mips[mip as usize];
            let linear = make_synthetic_linear(
                seed ^ (layer * 997) ^ (mip * 131),
                m.linear_total_bytes(layout.desc.element_bytes),
            );
            layout
                .tile_subresource(&linear, mip, layer, &mut tiled)
                .expect("tile_subresource");
        }
    }
    tiled
}

#[test]
fn spirv_val_validates_gpu_detile_spirv_vulkan13() {
    assert!(GPU_DETILE_SPIRV.len() > 5);
    assert_eq!(GPU_DETILE_SPIRV[0], 0x0723_0203, "SPIR-V magic");
    assert_eq!(GPU_DETILE_SPIRV[1], 0x0001_0500, "SPIR-V version 1.5");

    let validator = Path::new("/usr/bin/spirv-val");
    if !validator.exists() {
        eprintln!("SKIP: /usr/bin/spirv-val not present on this host");
        return;
    }

    let mut spv_bytes = Vec::with_capacity(GPU_DETILE_SPIRV.len() * 4);
    for &w in GPU_DETILE_SPIRV {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }

    let mut child = Command::new(validator)
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn /usr/bin/spirv-val");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&spv_bytes)
        .expect("write SPIR-V to spirv-val stdin");
    let output = child.wait_with_output().expect("wait spirv-val");
    assert!(
        output.status.success(),
        "spirv-val failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn vvl_gpu_detile_differential_all_swizzles_bpes_and_odd_extents() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();
        let helper = GpuDetileHelper::new(Arc::clone(&device)).expect("GpuDetileHelper::new");

        let swizzles = [
            SwizzleMode::Sw4KbS,
            SwizzleMode::Sw64KbS,
            SwizzleMode::Sw64KbD,
            SwizzleMode::Sw4KbD,
            SwizzleMode::Sw256BS,
            SwizzleMode::Sw256BD,
            SwizzleMode::Linear,
        ];
        let bpes_and_blocks = [
            (1u32, 1u32),  // R8
            (2u32, 1u32),  // R16
            (4u32, 1u32),  // RGBA8
            (8u32, 4u32),  // BC1/BC4
            (8u32, 1u32),  // RG32F
            (16u32, 4u32), // BC7
            (16u32, 1u32), // RGBA32F
        ];
        let extents = [(13u32, 7u32), (37, 19), (129, 65), (256, 256)];

        let mut cases_checked = 0u32;
        for &swizzle in &swizzles {
            for &(bpe, block_dim) in &bpes_and_blocks {
                for &(w, h) in &extents {
                    let layout = SurfaceLayout::compute(SurfaceDesc {
                        dimension: SurfaceDimension::Tex2d,
                        width: w,
                        height: h,
                        depth_or_layers: 1,
                        mip_levels: 1,
                        element_bytes: bpe,
                        block_dim,
                        samples: 1,
                        swizzle,
                    })
                    .expect("SurfaceLayout::compute");
                    let tiled = build_tiled_surface(&layout, cases_checked + 1);

                    let mut cpu_out = vec![0u8; layout.mips[0].linear_total_bytes(bpe)];
                    layout
                        .detile_subresource(&tiled, 0, 0, &mut cpu_out)
                        .expect("CPU detile_subresource");

                    let gpu_out = helper
                        .detile_subresource_gpu(
                            &handle,
                            &layout,
                            &tiled,
                            GpuDetileSubresource::new(0, 0),
                        )
                        .expect("GPU detile_subresource_gpu");

                    assert_eq!(
                        gpu_out, cpu_out,
                        "GPU vs CPU mismatch for swizzle={swizzle:?} bpe={bpe} block_dim={block_dim} extent={w}x{h}"
                    );
                    cases_checked += 1;
                }
            }
        }
        eprintln!("verified {cases_checked} GPU vs CPU differential cases (0 mismatches)");
        assert_zero_vvl_errors(&instance, "differential swizzle/bpe/odd-extent matrix");
        drop(helper);
        scheduler.shutdown();
    }

    assert_zero_vvl_errors(&instance, "differential teardown");
}

#[test]
fn vvl_gpu_detile_multi_mip_chains_tail_mips_and_partial_prefix_buffers() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();
        let helper = GpuDetileHelper::new(Arc::clone(&device)).expect("GpuDetileHelper::new");

        let cases = [
            (SwizzleMode::Sw4KbS, 129u32, 65u32, 8u32, 1u32, 1u32),
            (SwizzleMode::Sw64KbS, 256, 256, 9, 2, 1),
            (SwizzleMode::Sw64KbD, 130, 99, 8, 4, 1),
            (SwizzleMode::Sw4KbS, 128, 64, 8, 8, 4),
            (SwizzleMode::Sw64KbS, 256, 128, 9, 16, 4),
            (SwizzleMode::Sw64KbD, 65, 37, 7, 16, 1),
        ];

        for (idx, &(swizzle, w, h, mips, bpe, block_dim)) in cases.iter().enumerate() {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: w,
                height: h,
                depth_or_layers: 1,
                mip_levels: mips,
                element_bytes: bpe,
                block_dim,
                samples: 1,
                swizzle,
            })
            .expect("SurfaceLayout::compute");
            assert!(
                layout.first_tail_mip < mips,
                "expected smallest-first tail mips for {swizzle:?} {w}x{h} mips={mips}"
            );

            let full_tiled = build_tiled_surface(&layout, 0x5000 + idx as u32);
            for mip in 0..mips {
                let mut cpu_out = vec![0u8; layout.mips[mip as usize].linear_total_bytes(bpe)];
                layout
                    .detile_subresource(&full_tiled, mip, 0, &mut cpu_out)
                    .expect("CPU detile mip");
                let gpu_out = helper
                    .detile_subresource_gpu(
                        &handle,
                        &layout,
                        &full_tiled,
                        GpuDetileSubresource::new(mip, 0),
                    )
                    .expect("GPU detile mip");
                assert_eq!(
                    gpu_out, cpu_out,
                    "mip {mip} mismatch for {swizzle:?} {w}x{h} bpe={bpe} tail={:?}",
                    layout.mips[mip as usize].tail
                );
            }

            // Partial smallest-first streaming buffer: truncate to `bytes_from(2)`!
            let partial_len = layout.bytes_from(2) as usize;
            if partial_len < full_tiled.len() {
                let partial_tiled = &full_tiled[..partial_len];
                for mip in 2..mips {
                    let mut cpu_out =
                        vec![0u8; layout.mips[mip as usize].linear_total_bytes(bpe)];
                    layout
                        .detile_subresource(partial_tiled, mip, 0, &mut cpu_out)
                        .expect("CPU partial detile");
                    let gpu_out = helper
                        .detile_subresource_gpu(
                            &handle,
                            &layout,
                            partial_tiled,
                            GpuDetileSubresource::new(mip, 0),
                        )
                        .expect("GPU partial detile");
                    assert_eq!(
                        gpu_out, cpu_out,
                        "partial prefix mip {mip} mismatch for {swizzle:?} {w}x{h} bpe={bpe}"
                    );
                }
                // Mip 0 must be rejected with BufferTooSmall on the truncated buffer.
                assert!(matches!(
                    helper.detile_subresource_gpu(
                        &handle,
                        &layout,
                        partial_tiled,
                        GpuDetileSubresource::new(0, 0),
                    ),
                    Err(TextureError::BufferTooSmall { .. })
                ));
            }
        }

        assert_zero_vvl_errors(&instance, "multi-mip chains & partial prefix buffers");
        drop(helper);
        scheduler.shutdown();
    }

    assert_zero_vvl_errors(&instance, "multi-mip teardown");
}

#[test]
fn vvl_gpu_detile_arrays_thick_3d_chunking_and_destroy_lifecycle() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();
        let helper = GpuDetileHelper::new(Arc::clone(&device)).expect("GpuDetileHelper::new");

        // 1. Multi-layer 2D array with multi-mip chain.
        let arr_layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: 65,
            height: 37,
            depth_or_layers: 4,
            mip_levels: 7,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: SwizzleMode::Sw64KbS,
        })
        .expect("array layout");
        let arr_tiled = build_tiled_surface(&arr_layout, 0xA001);
        for layer in 0..4u32 {
            for mip in 0..7u32 {
                let mut cpu_out = vec![0u8; arr_layout.mips[mip as usize].linear_total_bytes(4)];
                arr_layout
                    .detile_subresource(&arr_tiled, mip, layer, &mut cpu_out)
                    .expect("CPU array detile");
                let gpu_out = helper
                    .detile_subresource_gpu(
                        &handle,
                        &arr_layout,
                        &arr_tiled,
                        GpuDetileSubresource::new(mip, layer),
                    )
                    .expect("GPU array detile");
                assert_eq!(gpu_out, cpu_out, "array mismatch layer={layer} mip={mip}");
            }
        }

        // 2. Thick 3D textures across Sw4KbS & Sw64KbS and all element widths (1, 2, 4, 8, 16 B).
        for swizzle in [SwizzleMode::Sw4KbS, SwizzleMode::Sw64KbS] {
            for bpe in [1u32, 2, 4, 8, 16] {
                let vol_layout = SurfaceLayout::compute(SurfaceDesc {
                    dimension: SurfaceDimension::Tex3d,
                    width: 23,
                    height: 15,
                    depth_or_layers: 11,
                    mip_levels: 4,
                    element_bytes: bpe,
                    block_dim: 1,
                    samples: 1,
                    swizzle,
                })
                .expect("3D layout");
                assert!(vol_layout.thick);
                let vol_tiled = build_tiled_surface(&vol_layout, 0x3D00 + bpe);
                for mip in 0..4u32 {
                    let mut cpu_out =
                        vec![0u8; vol_layout.mips[mip as usize].linear_total_bytes(bpe)];
                    vol_layout
                        .detile_subresource(&vol_tiled, mip, 0, &mut cpu_out)
                        .expect("CPU 3D detile");
                    let gpu_out = helper
                        .detile_subresource_gpu(
                            &handle,
                            &vol_layout,
                            &vol_tiled,
                            GpuDetileSubresource::new(mip, 0),
                        )
                        .expect("GPU 3D detile");
                    assert_eq!(
                        gpu_out, cpu_out,
                        "3D thick mismatch swizzle={swizzle:?} bpe={bpe} mip={mip}"
                    );
                }
            }
        }

        // 3. Forced `limits.maxComputeWorkGroupCount` chunking (`max_groups_x = 2`) on RGBA8 & R8.
        for (w, h, bpe, swizzle) in [
            (256u32, 256u32, 4u32, SwizzleMode::Sw64KbS),
            (129, 65, 1, SwizzleMode::Sw4KbS),
            (129, 65, 2, SwizzleMode::Sw64KbD),
        ] {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: w,
                height: h,
                depth_or_layers: 1,
                mip_levels: 1,
                element_bytes: bpe,
                block_dim: 1,
                samples: 1,
                swizzle,
            })
            .expect("chunk layout");
            let tiled = build_tiled_surface(&layout, 0xC000 + bpe);
            let mut cpu_out = vec![0u8; layout.mips[0].linear_total_bytes(bpe)];
            layout
                .detile_subresource(&tiled, 0, 0, &mut cpu_out)
                .expect("CPU chunk detile");
            let gpu_out = helper
                .detile_subresource_gpu_with_max_groups(
                    &handle,
                    &layout,
                    &tiled,
                    GpuDetileSubresource::new(0, 0),
                    2,
                )
                .expect("GPU chunked detile");
            assert_eq!(gpu_out, cpu_out, "chunked mismatch {w}x{h} bpe={bpe}");
        }

        // 4. XOR modes cleanly return `UnsupportedSwizzle`.
        for xor in [SwizzleMode::Sw64KbRX, SwizzleMode::Sw64KbZX] {
            let xor_layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                mip_levels: 1,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: xor,
            })
            .expect("xor layout");
            let buf = vec![0u8; xor_layout.total_bytes as usize];
            assert!(matches!(
                helper.detile_subresource_gpu(
                    &handle,
                    &xor_layout,
                    &buf,
                    GpuDetileSubresource::new(0, 0),
                ),
                Err(TextureError::UnsupportedSwizzle(m)) if m == xor
            ));
        }

        // 4b. `BdaStagingBuffer::new` rejects 4-byte alignment overflow cleanly (no panic/wrap).
        assert!(matches!(
            BdaStagingBuffer::new(
                Arc::clone(&device),
                u64::MAX,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            ),
            Err(TextureError::InvalidLayout(_))
        ));

        // 5. Explicit `destroy()` is idempotent and cleanly rejects subsequent recording.
        let mut standalone = GpuDetilePipeline::new(Arc::clone(&device)).expect("standalone pipe");
        assert_ne!(standalone.raw_pipeline(), vk::Pipeline::null());
        assert_ne!(standalone.raw_pipeline_layout(), vk::PipelineLayout::null());
        assert_ne!(standalone.raw_shader_module(), vk::ShaderModule::null());
        standalone.destroy();
        standalone.destroy();
        assert_eq!(standalone.raw_pipeline(), vk::Pipeline::null());
        assert_eq!(standalone.raw_pipeline_layout(), vk::PipelineLayout::null());
        assert_eq!(standalone.raw_shader_module(), vk::ShaderModule::null());
        let dummy_layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: 16,
            height: 16,
            depth_or_layers: 1,
            mip_levels: 1,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: SwizzleMode::Sw4KbS,
        })
        .unwrap();
        let dummy_params = GpuDetileParams::from_subresource(
            &dummy_layout,
            GpuDetileSubresource::new(0, 0),
            0x1000,
            dummy_layout.total_bytes,
            0x2000,
            1024,
        )
        .unwrap();
        // SAFETY: `record_detile` immediately checks destroyed pipeline state before touching `cmd`.
        let post_destroy = unsafe {
            standalone.record_detile(vk::CommandBuffer::null(), &GpuDetileDispatch::new(dummy_params))
        };
        assert!(matches!(post_destroy, Err(TextureError::InvalidLayout(_))));
        drop(standalone);

        assert_zero_vvl_errors(&instance, "arrays/3D/chunking/destroy");
        drop(helper);
        scheduler.shutdown();
    }

    assert_zero_vvl_errors(&instance, "arrays/3D/chunking/destroy teardown");
}

#[test]
fn vvl_gpu_detile_end_to_end_copy_to_image_and_readback_matches_cpu() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };

    {
        let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
            .expect("spawn QueueScheduler");
        let handle = scheduler.handle();
        let helper = GpuDetileHelper::new(Arc::clone(&device)).expect("GpuDetileHelper::new");

        // End-to-end AsyncCompute GPU detile -> timeline semaphore -> Direct vkCmdCopyBufferToImage
        // -> readback_mip across R8, R16, RGBA8, BC1 (8 B), BC7 (16 B), RGBA32F (16 B), odd + PoT!
        let image_cases = [
            (
                vk::Format::R8_UNORM,
                SwizzleMode::Sw4KbS,
                37u32,
                19u32,
                6u32,
                1u32,
                1u32,
                1u32,
            ),
            (
                vk::Format::R16_UINT,
                SwizzleMode::Sw64KbD,
                129,
                65,
                8,
                2,
                1,
                1,
            ),
            (
                vk::Format::R8G8B8A8_UNORM,
                SwizzleMode::Sw64KbS,
                256,
                256,
                9,
                4,
                1,
                2,
            ),
            (
                vk::Format::BC1_RGBA_UNORM_BLOCK,
                SwizzleMode::Sw4KbS,
                128,
                64,
                7,
                8,
                4,
                1,
            ),
            (
                vk::Format::BC7_UNORM_BLOCK,
                SwizzleMode::Sw64KbS,
                128,
                128,
                8,
                16,
                4,
                1,
            ),
            (
                vk::Format::R32G32B32A32_SFLOAT,
                SwizzleMode::Sw64KbD,
                37,
                19,
                6,
                16,
                1,
                1,
            ),
        ];

        for (idx, &(format, swizzle, w, h, mips, bpe, block_dim, layers)) in
            image_cases.iter().enumerate()
        {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: w,
                height: h,
                depth_or_layers: layers,
                mip_levels: mips,
                element_bytes: bpe,
                block_dim,
                samples: 1,
                swizzle,
            })
            .expect("SurfaceLayout::compute");
            let tiled = build_tiled_surface(&layout, 0xE000 + idx as u32);

            let mut tex = GpuTexture::new(
                Arc::clone(&device),
                &GpuTextureCreateInfo {
                    dimension: SurfaceDimension::Tex2d,
                    width: w,
                    height: h,
                    depth_or_layers: layers,
                    mip_levels: mips,
                    samples: vk::SampleCountFlags::TYPE_1,
                    format,
                    mutable_formats: SmallVec::new(),
                    usage: vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    allow_host_image_copy: false,
                },
            )
            .expect("GpuTexture::new");

            for layer in 0..layers {
                for mip in 0..mips {
                    helper
                        .upload_tiled_subresource_gpu(
                            &handle,
                            &layout,
                            &tiled,
                            &mut tex,
                            GpuDetileSubresource::new(mip, layer),
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .expect("upload_tiled_subresource_gpu");

                    let byte_len = layout.mips[mip as usize].linear_total_bytes(bpe);
                    let mut cpu_ref = vec![0u8; byte_len];
                    layout
                        .detile_subresource(&tiled, mip, layer, &mut cpu_ref)
                        .expect("CPU reference detile");
                    let gpu_readback = readback_mip(&device, &handle, &mut tex, mip, layer, byte_len)
                        .expect("readback_mip");
                    assert_eq!(
                        gpu_readback, cpu_ref,
                        "end-to-end GPU upload/readback mismatch for {format:?} {swizzle:?} {w}x{h} layer={layer} mip={mip}"
                    );
                }
            }
        }

        // Also explicitly verify single-CB `record_detile` with `GpuDetileBarrier::TransferRead`
        // followed immediately by `vkCmdCopyBufferToImage` on `QueueRole::Direct` (0 SyncVal hazards).
        {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 65,
                height: 37,
                depth_or_layers: 1,
                mip_levels: 1,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: SwizzleMode::Sw64KbS,
            })
            .expect("single-cb layout");
            let tiled = build_tiled_surface(&layout, 0xFACE);
            let mut src_buf = BdaStagingBuffer::new(
                Arc::clone(&device),
                tiled.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .expect("src BDA buffer");
            src_buf.write_bytes(&tiled).expect("write src");

            let req_dst = GpuDetileParams::required_dst_bytes(&layout, 0).expect("req_dst");
            let dst_buf = BdaStagingBuffer::new(
                Arc::clone(&device),
                req_dst,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .expect("dst BDA buffer");

            let mut tex = GpuTexture::new(
                Arc::clone(&device),
                &GpuTextureCreateInfo {
                    dimension: SurfaceDimension::Tex2d,
                    width: 65,
                    height: 37,
                    depth_or_layers: 1,
                    mip_levels: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    format: vk::Format::R8G8B8A8_UNORM,
                    mutable_formats: SmallVec::new(),
                    usage: vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::SAMPLED,
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    allow_host_image_copy: false,
                },
            )
            .expect("single-cb GpuTexture");

            let params = GpuDetileParams::from_subresource(
                &layout,
                GpuDetileSubresource::new(0, 0),
                src_buf.device_address(),
                tiled.len() as u64,
                dst_buf.device_address(),
                dst_buf.size(),
            )
            .expect("params");
            let dispatch = GpuDetileDispatch::new(params);
            assert_eq!(dispatch.post_barrier, GpuDetileBarrier::TransferRead);

            let raw = device.raw();
            let pool_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(device.queues().direct.family_index)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            // SAFETY: `direct.family_index` is valid for `device`.
            let pool = unsafe { raw.create_command_pool(&pool_ci, None).unwrap() };
            let alloc_ci = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: `pool` is valid.
            let cmd = unsafe { raw.allocate_command_buffers(&alloc_ci).unwrap()[0] };
            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` is newly allocated.
            unsafe {
                raw.begin_command_buffer(cmd, &begin_ci).unwrap();
                let chunks = helper.pipeline().record_detile(cmd, &dispatch).unwrap();
                assert_eq!(chunks, 1);

                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1);
                let to_dst = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(tex.raw())
                    .subresource_range(range)];
                raw.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
                );
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(0)
                            .base_array_layer(0)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: 65,
                        height: 37,
                        depth: 1,
                    })];
                raw.cmd_copy_buffer_to_image(
                    cmd,
                    dst_buf.raw(),
                    tex.raw(),
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
                let to_read = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(tex.raw())
                    .subresource_range(range)];
                raw.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_read),
                );
                raw.end_command_buffer(cmd).unwrap();
            }

            // SAFETY: `cmd` is executable on `Direct` and buffers/pool stay alive until wait_ticket.
            let receipt = unsafe {
                handle
                    .submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmd))
                    .unwrap()
            };
            let outcome = receipt.wait().unwrap();
            assert!(
                handle
                    .wait_ticket(outcome.ticket, std::time::Duration::from_secs(10))
                    .unwrap()
            );
            // SAFETY: GPU submission retired; destroying `pool` frees `cmd`.
            unsafe { raw.destroy_command_pool(pool, None) };
            tex.set_subresource_layout(0, 0, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .unwrap();

            let byte_len = layout.mips[0].linear_total_bytes(4);
            let mut cpu_ref = vec![0u8; byte_len];
            layout
                .detile_subresource(&tiled, 0, 0, &mut cpu_ref)
                .unwrap();
            let gpu_readback = readback_mip(&device, &handle, &mut tex, 0, 0, byte_len).unwrap();
            assert_eq!(gpu_readback, cpu_ref);
        }

        assert_zero_vvl_errors(&instance, "end-to-end GPU detile -> copy -> readback");
        drop(helper);
        scheduler.shutdown();
    }

    assert_zero_vvl_errors(&instance, "end-to-end teardown");
}

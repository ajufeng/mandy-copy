//! Live Vulkan 1.3/1.4 + VVL + SyncVal integration tests for [`BridgeDetileDispatcher`]:
//! - `DetileDispatchPolicy::Auto` -> GPU Async-Compute path (`gpu_detile_dispatches >= 1`,
//!   bit-exact output) across `Sw64KbS`, `Sw64KbD`, and `Sw4KbS`, plus automatic CPU fallback
//!   for `SwizzleMode::Linear`.
//! - `DetileDispatchPolicy::ForceCpu` -> CPU `SurfaceLayout::detile_subresource` fallback
//!   (`cpu_detile_fallbacks >= 1`, bit-exact output matching GPU).
//! - `DetileDispatchPolicy::ForceGpu` -> strict GPU Async-Compute path + error rejections.
//! - End-to-end `upload_tiled_subresource` (pre-poisoned `SHADER_READ_ONLY_OPTIMAL` targets) and
//!   `upload_tiled_subresource_from_bda` GPU vs CPU texture upload + readback verification.
//! - Zero Khronos Validation Layer + Synchronization Validation errors on teardown.

use std::sync::Arc;

use ash::vk;
use vk_backend::{DeviceSelection, SurfaceMode, ValidationMode};
use vk_hle_bridge::{
    BridgeDetileDispatcher, BridgeError, DetileDispatchPolicy, DetilePath, RuntimeConfig,
    VulkanRuntimeHost, run_detile_self_test,
};
use vk_textures::{
    BdaStagingBuffer, GpuDetileSubresource, GpuTexture, GpuTextureCreateInfo, SurfaceDesc,
    SurfaceDimension, SurfaceLayout, SwizzleMode, TextureError, readback_mip, upload_linear_mip,
};

fn try_boot_vvl_host(policy: DetileDispatchPolicy) -> Option<VulkanRuntimeHost> {
    let cfg = RuntimeConfig {
        app_name: "vk-hle-bridge-detile-vvl".to_owned(),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        detile_policy: policy,
        ..RuntimeConfig::default()
    };
    match VulkanRuntimeHost::new_headless(cfg) {
        Ok(host) => Some(host),
        Err(BridgeError::Backend(err)) => {
            eprintln!("SKIP: Vulkan backend unavailable on this host: {err}");
            None
        }
        Err(err) => panic!("VulkanRuntimeHost boot failed unexpectedly: {err}"),
    }
}

fn build_tiled_fixture(
    swizzle: SwizzleMode,
    width: u32,
    height: u32,
    seed: usize,
) -> (SurfaceLayout, Vec<u8>, Vec<u8>) {
    let layout = SurfaceLayout::compute(SurfaceDesc {
        dimension: SurfaceDimension::Tex2d,
        width,
        height,
        depth_or_layers: 1,
        mip_levels: 2,
        element_bytes: 4,
        block_dim: 1,
        samples: 1,
        swizzle,
    })
    .expect("compute SurfaceLayout");
    let mip0_bytes = layout.mips[0].linear_total_bytes(layout.desc.element_bytes);
    // Strictly non-zero pattern (`1..=255`) with `0xA5` padding poison so zero coincidence is impossible.
    let expected: Vec<u8> = (0..mip0_bytes)
        .map(|i| (((i.wrapping_mul(29)).wrapping_add(seed * 71 + 13) % 255) + 1) as u8)
        .collect();
    let mut tiled = vec![0xA5u8; layout.total_bytes as usize];
    layout
        .tile_subresource(&expected, 0, 0, &mut tiled)
        .expect("tile_subresource");
    (layout, expected, tiled)
}

#[test]
fn bridge_detile_auto_gpu_and_force_cpu_bit_exact_with_vvl_syncval() {
    let Some(host) = try_boot_vvl_host(DetileDispatchPolicy::Auto) else {
        return;
    };
    let scheduler = host.scheduler_handle();
    let auto_disp = host.detile_dispatcher();
    assert_eq!(auto_disp.policy(), DetileDispatchPolicy::Auto);
    assert!(
        auto_disp.is_gpu_pipeline_ready(),
        "Vulkan 1.3 BDA device must initialize GpuDetilePipeline under Auto policy"
    );
    assert!(auto_disp.gpu_pipeline().is_some());

    let cpu_disp = BridgeDetileDispatcher::new(
        Arc::clone(host.device()),
        DetileDispatchPolicy::ForceCpu,
    )
    .expect("ForceCpu dispatcher");
    assert!(!cpu_disp.is_gpu_pipeline_ready());

    let force_gpu_disp = BridgeDetileDispatcher::new(
        Arc::clone(host.device()),
        DetileDispatchPolicy::ForceGpu,
    )
    .expect("ForceGpu dispatcher");
    assert!(force_gpu_disp.is_gpu_pipeline_ready());

    let mut expected_total_bytes = 0u64;
    let sub = GpuDetileSubresource::new(0, 0);

    for (idx, swizzle) in [
        SwizzleMode::Sw64KbS,
        SwizzleMode::Sw64KbD,
        SwizzleMode::Sw4KbS,
    ]
    .into_iter()
    .enumerate()
    {
        let (layout, expected, tiled) = build_tiled_fixture(swizzle, 64, 64, idx);
        expected_total_bytes += expected.len() as u64;

        let auto_out = auto_disp
            .detile_subresource(&scheduler, &layout, &tiled, sub)
            .expect("Auto GPU detile must succeed");
        assert_eq!(auto_out.path, DetilePath::GpuAsyncCompute);
        assert_eq!(
            auto_out.linear_bytes, expected,
            "Auto GPU detile mismatch for {swizzle:?}"
        );

        let cpu_out = cpu_disp
            .detile_subresource(&scheduler, &layout, &tiled, sub)
            .expect("ForceCpu detile must succeed");
        assert_eq!(cpu_out.path, DetilePath::CpuFallback);
        assert_eq!(
            cpu_out.linear_bytes, auto_out.linear_bytes,
            "ForceCpu output must match GPU output bit-for-bit for {swizzle:?}"
        );

        let gpu_out = force_gpu_disp
            .detile_subresource(&scheduler, &layout, &tiled, sub)
            .expect("ForceGpu detile must succeed");
        assert_eq!(gpu_out.path, DetilePath::GpuAsyncCompute);
        assert_eq!(gpu_out.linear_bytes, expected);
    }

    let auto_metrics_before_linear = auto_disp.metrics();
    assert_eq!(auto_metrics_before_linear.gpu_detile_dispatches, 3);
    assert_eq!(auto_metrics_before_linear.cpu_detile_fallbacks, 0);
    assert_eq!(auto_metrics_before_linear.bytes_detiled, expected_total_bytes);

    let cpu_metrics = cpu_disp.metrics();
    assert_eq!(cpu_metrics.gpu_detile_dispatches, 0);
    assert_eq!(cpu_metrics.cpu_detile_fallbacks, 3);
    assert_eq!(cpu_metrics.bytes_detiled, expected_total_bytes);

    // Linear swizzle under Auto automatically falls back to CPU without GPU dispatch overhead.
    let (lin_layout, lin_expected, lin_tiled) = build_tiled_fixture(SwizzleMode::Linear, 32, 32, 9);
    let lin_out = auto_disp
        .detile_subresource(&scheduler, &lin_layout, &lin_tiled, sub)
        .expect("Auto Linear fallback must succeed");
    assert_eq!(lin_out.path, DetilePath::CpuFallback);
    assert_eq!(lin_out.linear_bytes, lin_expected);

    let auto_metrics_after_linear = auto_disp.metrics();
    assert_eq!(auto_metrics_after_linear.gpu_detile_dispatches, 3);
    assert_eq!(auto_metrics_after_linear.cpu_detile_fallbacks, 1);
    assert_eq!(
        auto_metrics_after_linear.bytes_detiled,
        expected_total_bytes + lin_expected.len() as u64
    );

    // Unsupported XOR swizzle, truncated slices, and out-of-bounds mip/layer surface TextureError
    // cleanly without mutating metrics across Auto, ForceGpu, and ForceCpu.
    let xor_layout = SurfaceLayout::compute(SurfaceDesc {
        dimension: SurfaceDimension::Tex2d,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        mip_levels: 1,
        element_bytes: 4,
        block_dim: 1,
        samples: 1,
        swizzle: SwizzleMode::Sw64KbRX,
    })
    .expect("XOR layout sizing");
    let xor_buf = vec![0xA5u8; xor_layout.total_bytes as usize];
    let (valid_layout, _, valid_tiled) = build_tiled_fixture(SwizzleMode::Sw64KbS, 64, 64, 7);
    let truncated = &valid_tiled[..64];
    let oob_mip = GpuDetileSubresource::new(9, 0);
    let oob_layer = GpuDetileSubresource::new(0, 3);

    let gpu_metrics_before = force_gpu_disp.metrics();
    let cpu_metrics_before = cpu_disp.metrics();

    for disp in [auto_disp.as_ref(), &force_gpu_disp, &cpu_disp] {
        assert!(matches!(
            disp.detile_subresource(&scheduler, &xor_layout, &xor_buf, sub),
            Err(BridgeError::Texture(TextureError::UnsupportedSwizzle(
                SwizzleMode::Sw64KbRX
            )))
        ));
        assert!(matches!(
            disp.detile_subresource(&scheduler, &valid_layout, truncated, sub),
            Err(BridgeError::Texture(TextureError::BufferTooSmall { .. }))
        ));
        assert!(matches!(
            disp.detile_subresource(&scheduler, &valid_layout, &valid_tiled, oob_mip),
            Err(BridgeError::Texture(TextureError::InvalidSubresource(_)))
        ));
        assert!(matches!(
            disp.detile_subresource(&scheduler, &valid_layout, &valid_tiled, oob_layer),
            Err(BridgeError::Texture(TextureError::InvalidSubresource(_)))
        ));
    }
    assert_eq!(auto_disp.metrics(), auto_metrics_after_linear);
    assert_eq!(force_gpu_disp.metrics(), gpu_metrics_before);
    assert_eq!(cpu_disp.metrics(), cpu_metrics_before);

    // Self-test helper also passes cleanly under VVL+SyncVal.
    let self_test =
        run_detile_self_test(Arc::clone(host.device()), &scheduler).expect("detile self-test");
    assert!(self_test.passed, "details: {:?}", self_test.details);
    assert!(self_test.gpu_detile_dispatches >= 2);
    assert!(self_test.cpu_detile_fallbacks >= 2);
    assert!(self_test.bytes_detiled > 0);

    drop(force_gpu_disp);
    drop(cpu_disp);
    let inst = Arc::clone(host.instance());
    drop(host);
    assert_eq!(
        inst.validation_error_count(),
        0,
        "VVL+SyncVal errors: {:?}",
        inst.validation_errors()
    );
}

#[test]
fn bridge_detile_upload_tiled_subresource_gpu_cpu_and_bda_readback_vvl() {
    let Some(host) = try_boot_vvl_host(DetileDispatchPolicy::Auto) else {
        return;
    };
    let scheduler = host.scheduler_handle();
    let device = Arc::clone(host.device());
    let (layout, expected, tiled) = build_tiled_fixture(SwizzleMode::Sw64KbD, 64, 64, 42);
    let sub = GpuDetileSubresource::new(0, 0);
    let poison_linear = vec![0xA5u8; expected.len()];

    let tex_ci = GpuTextureCreateInfo {
        dimension: SurfaceDimension::Tex2d,
        width: 64,
        height: 64,
        depth_or_layers: 1,
        mip_levels: 2,
        samples: vk::SampleCountFlags::TYPE_1,
        format: vk::Format::R8G8B8A8_UNORM,
        mutable_formats: Vec::new().into(),
        usage: vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED,
        aspect_mask: vk::ImageAspectFlags::COLOR,
        allow_host_image_copy: false,
    };

    // Pre-poison `gpu_tex`, `cpu_tex`, and `bda_tex` in `SHADER_READ_ONLY_OPTIMAL` so zero-vs-zero
    // coincidence is impossible and non-`UNDEFINED` SyncVal layout transitions are exercised.
    let mut gpu_tex = GpuTexture::new(Arc::clone(&device), &tex_ci).expect("gpu target texture");
    upload_linear_mip(
        &device,
        &scheduler,
        &mut gpu_tex,
        0,
        0,
        &poison_linear,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("poison gpu_tex");

    let gpu_outcome = host
        .detile_dispatcher()
        .upload_tiled_subresource(
            &scheduler,
            &layout,
            &tiled,
            &mut gpu_tex,
            sub,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("Auto GPU tiled upload must succeed");
    assert_eq!(gpu_outcome.path, DetilePath::GpuAsyncCompute);
    assert_eq!(gpu_outcome.bytes_detiled, expected.len() as u64);

    let gpu_readback = readback_mip(&device, &scheduler, &mut gpu_tex, 0, 0, expected.len())
        .expect("readback GPU texture");
    assert_eq!(gpu_readback, expected);

    // Direct live GPU BDA upload path (`upload_tiled_subresource_from_bda`) + error rejections.
    let mut bda_src = BdaStagingBuffer::new(
        Arc::clone(&device),
        tiled.len() as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )
    .expect("BDA tiled source buffer");
    bda_src.write_bytes(&tiled).expect("write tiled BDA");

    let mut bda_tex = GpuTexture::new(Arc::clone(&device), &tex_ci).expect("bda target texture");
    upload_linear_mip(
        &device,
        &scheduler,
        &mut bda_tex,
        0,
        0,
        &poison_linear,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("poison bda_tex");

    let bda_outcome = host
        .detile_dispatcher()
        .upload_tiled_subresource_from_bda(
            &scheduler,
            &layout,
            bda_src.device_address(),
            tiled.len() as u64,
            &mut bda_tex,
            sub,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("direct BDA GPU detile upload must succeed");
    assert_eq!(bda_outcome.path, DetilePath::GpuAsyncCompute);
    assert_eq!(bda_outcome.bytes_detiled, expected.len() as u64);

    let bda_readback = readback_mip(&device, &scheduler, &mut bda_tex, 0, 0, expected.len())
        .expect("readback BDA texture");
    assert_eq!(bda_readback, expected);

    let host_metrics_before_err = host.detile_dispatcher().metrics();
    assert_eq!(host_metrics_before_err.gpu_detile_dispatches, 2);

    // Invalid BDA (null / unaligned) rejected without mutating metrics.
    for bad_bda in [0u64, 0x1003u64] {
        assert!(matches!(
            host.detile_dispatcher().upload_tiled_subresource_from_bda(
                &scheduler,
                &layout,
                bad_bda,
                tiled.len() as u64,
                &mut bda_tex,
                sub,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ),
            Err(BridgeError::Texture(TextureError::InvalidLayout(_)))
        ));
    }
    assert_eq!(host.detile_dispatcher().metrics(), host_metrics_before_err);

    let cpu_disp =
        BridgeDetileDispatcher::new(Arc::clone(&device), DetileDispatchPolicy::ForceCpu)
            .expect("ForceCpu dispatcher");
    let mut cpu_tex = GpuTexture::new(Arc::clone(&device), &tex_ci).expect("cpu target texture");
    upload_linear_mip(
        &device,
        &scheduler,
        &mut cpu_tex,
        0,
        0,
        &poison_linear,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("poison cpu_tex");

    // ForceCpu rejects direct BDA upload cleanly without mutating counters.
    assert!(matches!(
        cpu_disp.upload_tiled_subresource_from_bda(
            &scheduler,
            &layout,
            bda_src.device_address(),
            tiled.len() as u64,
            &mut cpu_tex,
            sub,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ),
        Err(BridgeError::InvalidArgument(_))
    ));
    assert_eq!(cpu_disp.metrics().cpu_detile_fallbacks, 0);

    let cpu_outcome = cpu_disp
        .upload_tiled_subresource(
            &scheduler,
            &layout,
            &tiled,
            &mut cpu_tex,
            sub,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
        .expect("ForceCpu tiled upload must succeed");
    assert_eq!(cpu_outcome.path, DetilePath::CpuFallback);
    assert_eq!(cpu_outcome.bytes_detiled, expected.len() as u64);

    let cpu_readback = readback_mip(&device, &scheduler, &mut cpu_tex, 0, 0, expected.len())
        .expect("readback CPU texture");
    assert_eq!(cpu_readback, gpu_readback);

    drop(cpu_tex);
    drop(bda_tex);
    drop(bda_src);
    drop(gpu_tex);
    drop(cpu_disp);
    drop(device);
    let inst = Arc::clone(host.instance());
    drop(host);
    assert_eq!(
        inst.validation_error_count(),
        0,
        "VVL+SyncVal errors: {:?}",
        inst.validation_errors()
    );
}

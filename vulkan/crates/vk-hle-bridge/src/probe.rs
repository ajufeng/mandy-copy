//! Hardware & OS PAL capability probing ([`probe_system`]) and headless end-to-end GPU
//! self-test ([`run_headless_self_test`]) shared by `vk-hle-bridge` and the `leonida-vk` CLI.
//!
//! Zero PCI vendor IDs or vendor names appear in this module: all strategy decisions and
//! reports are derived strictly from probed Vulkan capabilities and `vk-os-pal` probes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use serde::{Deserialize, Serialize};
use vk_backend::{
    DeviceConfig, DeviceSelection, InstanceConfig, PipelineLayoutMode, QueueRole, QueueSlotPlan,
    QuirkOverrides, SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance,
    select_pipeline_layout_tier,
};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, RenderTargetView, ResourceId,
};
use vk_memory::{select_arena_kind, select_backing_kind};
use vk_os_pal::{
    HostVirtualMemory, NtSyncDriver, PAGE_GRANULARITY, VirtualMemoryPal,
    probe_write_watch_capabilities,
};
use vk_pipelines::CompilePriority;
use vk_present::{PresentSync, SurfaceExtent};
use vk_scheduler::{FenceId, WaitSet};

use crate::detile_bridge::run_detile_self_test;
use crate::error::BridgeError;
use crate::runtime_host::{RuntimeConfig, VulkanRuntimeHost};

/// Serializable summary of one logical queue slot in [`QueuePlanReport`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueueSlotReport {
    pub family_index: u32,
    pub queue_index: u32,
    pub dedicated: bool,
    pub supports_sparse: bool,
}

impl From<&QueueSlotPlan> for QueueSlotReport {
    fn from(s: &QueueSlotPlan) -> Self {
        Self {
            family_index: s.family_index,
            queue_index: s.queue_index,
            dedicated: s.dedicated,
            supports_sparse: s.supports_sparse,
        }
    }
}

/// Serializable queue topology across all 5 logical roles.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueuePlanReport {
    pub direct: QueueSlotReport,
    pub async_compute: QueueSlotReport,
    pub async_copy: QueueSlotReport,
    pub sparse_bind: QueueSlotReport,
    pub present: QueueSlotReport,
}

/// Serializable Vulkan device capabilities & strategy summary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VulkanProbeReport {
    pub device_name: String,
    pub api_version: String,
    pub driver_name: String,
    pub driver_info: String,
    pub device_tier: String,
    pub memory_strategy: String,
    pub arena_strategy: String,
    pub pipeline_layout_tier: String,
    pub is_unified_memory: bool,
    pub rebar_heap_bytes: u64,
    pub total_device_local_bytes: u64,
    pub max_push_constants_size: u32,
    pub subgroup_size: u32,
    pub gpl: bool,
    pub gpl_fast_linking: bool,
    pub extended_dynamic_state3: bool,
    pub maintenance7: bool,
    pub separate_depth_stencil_attachment_access: bool,
    pub mesh_shader: bool,
    pub barycentric: bool,
    pub host_image_copy: bool,
    pub shader_image_atomic_int64: bool,
    pub timeline_semaphore: bool,
    pub synchronization2: bool,
    pub dynamic_rendering: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub queues: QueuePlanReport,
    pub validation_active: bool,
    pub validation_errors: u64,
}

/// Serializable OS PAL capability report (`memfd`, `/dev/ntsync`, `FSGSBASE`, `PAGEMAP_SCAN`, etc.).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlatformProbeReport {
    pub os: String,
    pub arch: String,
    pub section_backing_ok: bool,
    pub ntsync_backend: String,
    pub gs_base_mechanism: String,
    pub write_watch_mode: String,
    pub uffd_wp_async: bool,
    pub uffd_wp_shmem: bool,
    pub pagemap_scan: bool,
    pub win_write_watch_verified: bool,
    pub fallback_reason: Option<String>,
}

/// Combined Vulkan + OS PAL probe output.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProbeReport {
    pub vulkan: VulkanProbeReport,
    pub platform: PlatformProbeReport,
}

/// Structured headless GPU self-test report.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelfTestReport {
    pub passed: bool,
    pub device_name: String,
    pub memory_strategy: String,
    pub compute_shader_ok: bool,
    pub clear_copy_ok: bool,
    pub timeline_fence_ok: bool,
    pub mailbox_compose_ok: bool,
    pub gpu_detile_ok: bool,
    pub gpu_detile_dispatches: u64,
    pub cpu_detile_fallbacks: u64,
    pub detile_bytes: u64,
    pub validation_errors: u64,
    pub elapsed_ms: u64,
    pub details: Vec<String>,
}

/// Probes the selected Vulkan adapter and OS PAL capabilities without allocating runtime pools.
pub fn probe_system(
    selection: DeviceSelection,
    validation: ValidationMode,
) -> Result<ProbeReport, BridgeError> {
    let inst_cfg = InstanceConfig {
        app_name: "leonida-vk-probe".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation,
        synchronization_validation: false,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg)?);
    let dev_cfg = DeviceConfig {
        selection,
        allow_bring_up_tier: true,
        quirk_overrides: QuirkOverrides::from_env(),
        ..DeviceConfig::default()
    };
    let device = VulkanDevice::new(Arc::clone(&instance), &dev_cfg)?;
    let caps = device.caps();
    let mem_strategy = select_backing_kind(device.vulkan_memory_facts(), None)?;
    let arena_strategy = select_arena_kind(&device.arena_capabilities(), None)?;
    let layout_tier = select_pipeline_layout_tier(caps, PipelineLayoutMode::Auto)?;

    let q = device.queues();
    let slot_from_handle = |h: &vk_backend::QueueHandle| QueueSlotReport {
        family_index: h.family_index,
        queue_index: h.queue_index,
        dedicated: h.dedicated,
        supports_sparse: h.supports_sparse,
    };

    let api_ver = caps.identity.api_version;
    let api_version = format!(
        "{}.{}.{}",
        vk::api_version_major(api_ver),
        vk::api_version_minor(api_ver),
        vk::api_version_patch(api_ver),
    );

    let vulkan_report = VulkanProbeReport {
        device_name: caps.identity.device_name.clone(),
        api_version,
        driver_name: caps.identity.driver_name.clone(),
        driver_info: caps.identity.driver_info.clone(),
        device_tier: format!("{:?}", caps.tier),
        memory_strategy: format!("{mem_strategy:?}"),
        arena_strategy: format!("{arena_strategy:?}"),
        pipeline_layout_tier: format!("{layout_tier:?}"),
        is_unified_memory: caps.is_unified_memory,
        rebar_heap_bytes: caps.rebar_heap_bytes,
        total_device_local_bytes: caps.total_device_local_bytes,
        max_push_constants_size: caps.max_push_constants_size,
        subgroup_size: caps.subgroup_size,
        gpl: caps.graphics_pipeline_library,
        gpl_fast_linking: caps.graphics_pipeline_library_fast_linking,
        extended_dynamic_state3: caps.extended_dynamic_state3,
        maintenance7: caps.maintenance7,
        separate_depth_stencil_attachment_access: caps.separate_depth_stencil_attachment_access,
        mesh_shader: caps.mesh_shader,
        barycentric: caps.barycentric,
        host_image_copy: caps.host_image_copy,
        shader_image_atomic_int64: caps.shader_image_atomic_int64,
        timeline_semaphore: caps.timeline_semaphore,
        synchronization2: caps.synchronization2,
        dynamic_rendering: caps.dynamic_rendering,
        vulkan_memory_model_device_scope: caps.vulkan_memory_model_device_scope,
        queues: QueuePlanReport {
            direct: slot_from_handle(&q.direct),
            async_compute: slot_from_handle(&q.async_compute),
            async_copy: slot_from_handle(&q.async_copy),
            sparse_bind: slot_from_handle(&q.sparse_bind),
            present: slot_from_handle(&q.present),
        },
        validation_active: instance.is_validation_active(),
        validation_errors: instance.validation_error_count(),
    };

    drop(device);
    let final_vvl = instance.validation_error_count();
    let mut vulkan_report = vulkan_report;
    vulkan_report.validation_errors = final_vvl;

    let platform = probe_platform_pal();
    Ok(ProbeReport {
        vulkan: vulkan_report,
        platform,
    })
}

fn probe_platform_pal() -> PlatformProbeReport {
    let vmem = HostVirtualMemory::new();
    let section_backing_ok = vmem.create_section(PAGE_GRANULARITY).is_ok();

    let ntsync = NtSyncDriver::open_or_fallback();
    let ntsync_backend = format!("{:?}", ntsync.backend_kind());

    let gs_base_mechanism = {
        #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
        {
            format!("{:?}", vk_os_pal::active_gs_mechanism())
        }
        #[cfg(not(any(all(target_os = "linux", target_arch = "x86_64"), windows)))]
        {
            "Unsupported".to_owned()
        }
    };

    let watch = probe_write_watch_capabilities();
    PlatformProbeReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        section_backing_ok,
        ntsync_backend,
        gs_base_mechanism,
        write_watch_mode: format!("{:?}", watch.best_mode),
        uffd_wp_async: watch.uffd_wp_async,
        uffd_wp_shmem: watch.uffd_wp_shmem,
        pagemap_scan: watch.pagemap_scan,
        win_write_watch_verified: watch.win_write_watch_verified,
        fallback_reason: watch.fallback_reason,
    }
}

/// Hand-written clean-room 20-byte RDNA2 Wave32 compute kernel:
/// ```text
/// v_lshlrev_b32_e32 v1, 2, v0          ; byte offset = lane * 4
/// v_add_nc_u32_e32  v2, s2, v0         ; val = push_const[2] + lane
/// global_store_dword v1, v2, s[0:1]    ; *(u32*)(bda + lane*4) = val
/// s_endpgm
/// ```
pub fn synthetic_rdna2_store_lanes_kernel() -> Vec<u8> {
    let words: [u32; 5] = [
        0x3402_0082, // v_lshlrev_b32_e32 v1, 2, v0
        0x4A04_0002, // v_add_nc_u32_e32 v2, s2, v0
        0xDC70_8000, // global_store_dword v1, v2, s[0:1] (word 0)
        0x0000_0201, // global_store_dword v1, v2, s[0:1] (word 1)
        0xBF81_0000, // s_endpgm
    ];
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Boots [`VulkanRuntimeHost`] in headless mode and executes a real live GPU self-test:
/// 1. Online RDNA2 -> SPIR-V compute shader compile & GPU dispatch + BDA readback.
/// 2. GPU `ClearRenderTargetView` + `CopyBufferRegion` replay + exact readback.
/// 3. Timeline fence signal & wait retirement (Console Fence Slot 12).
/// 4. 3-slot `ComposeRing` + `PresentComposer` + `PresentWorker` headless mailbox compose readback.
/// 5. Wave 4C GPU Async-Compute detile vs CPU fallback bit-exact verification via `BridgeDetileDispatcher`.
pub fn run_headless_self_test(
    selection: DeviceSelection,
    validation: ValidationMode,
) -> Result<SelfTestReport, BridgeError> {
    let start = Instant::now();
    let cfg = RuntimeConfig {
        app_name: "leonida-vk-self-test".to_owned(),
        surface_mode: SurfaceMode::Headless,
        surface_extent: SurfaceExtent::new(32, 32),
        validation,
        synchronization_validation: true,
        device_selection: selection,
        enable_capture_readback: true,
        ..RuntimeConfig::default()
    };
    let host = VulkanRuntimeHost::new_headless(cfg)?;
    let device_name = host.device().caps().identity.device_name.clone();
    let memory_strategy = format!("{:?}", host.memory_strategy());
    let mut details = Vec::new();

    // 1. Online RDNA2 compute compile + GPU dispatch + BDA readback.
    let (cs_pso_id, _cs_pso) = host.compile_online_rdna2_compute(
        "self_test_rdna2_store_lanes",
        synthetic_rdna2_store_lanes_kernel(),
        CompilePriority::Foreground,
    )?;
    let cs_out_id = ResourceId(10);
    let cs_out_binding = host
        .submitter()
        .create_host_bda_buffer(cs_out_id, 256, GpuVa(0x10_0000))?;
    let base_magic: u32 = 0xCAFE_1000;
    let bda = host.submitter().shader_va_for_bda(cs_out_binding.device_address);
    let pc_words = [bda as u32, (bda >> 32) as u32, base_magic];

    let mut cs_rec = CommandRecorder::new(CommandListType::Direct);
    cs_rec
        .set_compute_pipeline(cs_pso_id)
        .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    cs_rec
        .set_root_data(PipelineBindPoint::Compute, 0, &pc_words)
        .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    cs_rec
        .dispatch(1, 1, 1)
        .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    let cs_list = cs_rec
        .close()
        .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, cs_list, WaitSet::new(), &[])?;
    let cs_idle = host.wait_idle(Duration::from_secs(5))?;
    let mut compute_shader_ok = cs_idle;
    if !cs_idle {
        details.push("compute shader wait_idle timed out after 5s".to_owned());
    } else {
        let cs_bytes = host.submitter().read_buffer_bytes(cs_out_id, 0, 32 * 4)?;
        for lane in 0..32u32 {
            let off = (lane as usize) * 4;
            let got = u32::from_le_bytes(cs_bytes[off..off + 4].try_into().unwrap());
            if got != base_magic + lane {
                compute_shader_ok = false;
                details.push(format!(
                    "compute lane {lane} mismatch: got {got:#x}, expected {:#x}",
                    base_magic + lane
                ));
                break;
            }
        }
    }

    // 2. GPU ClearRenderTargetView + CopyBufferRegion + Timeline Fence Slot 12.
    let src_buf_id = ResourceId(20);
    let dst_buf_id = ResourceId(21);
    let rtv_id = ResourceId(22);
    host.submitter()
        .create_host_bda_buffer(src_buf_id, 128, GpuVa(0x20_0000))?;
    host.submitter()
        .create_host_bda_buffer(dst_buf_id, 128, GpuVa(0x30_0000))?;
    let pattern: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3).wrapping_add(7)).collect();
    host.submitter().write_buffer_bytes(src_buf_id, 0, &pattern)?;
    host.submitter().create_render_target_texture(
        rtv_id,
        32,
        32,
        vk::Format::R8G8B8A8_UNORM,
        28,
    )?;

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.clear_render_target(
        RenderTargetView {
            resource: rtv_id,
            base_va: GpuVa::NULL,
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        },
        [0.0, 1.0, 0.0, 1.0],
        &[],
    )
    .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    rec.copy_buffer_region(GpuVa(0x30_0000), GpuVa(0x20_0000), 64)
        .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    let list = rec
        .close()
        .map_err(|e| BridgeError::InvalidArgument(e.to_string()))?;
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])?;

    // 3. Timeline fence signal & retirement check via FenceRegistry Slot 12 word.
    let fence_id = FenceId(77);
    let fence_word = host.scheduler_handle().register_fence(fence_id, 0);
    let sig_outcome = host
        .submitter()
        .signal_fence_on_queue(QueueRole::Direct, fence_id, 99)?;
    let fence_retired = host
        .scheduler_handle()
        .wait_ticket(sig_outcome.ticket, Duration::from_secs(5))?;
    let _ = host.scheduler_handle().stats()?;
    let fence_val = fence_word.load(std::sync::atomic::Ordering::Acquire);
    let timeline_fence_ok = fence_retired && fence_val == 99;
    if !fence_retired {
        details.push("timeline fence wait_ticket timed out after 5s".to_owned());
    } else if fence_val != 99 {
        details.push(format!("timeline fence word got {fence_val}, expected 99"));
    }

    let copied = host.submitter().read_buffer_bytes(dst_buf_id, 0, 64)?;
    let clear_copy_ok = fence_retired && copied == pattern;
    if fence_retired && !clear_copy_ok {
        details.push("CopyBufferRegion GPU readback bytes did not match pattern".to_owned());
    }

    // 4. Headless 3-slot mailbox compose via `DeviceState::on_present` callback.
    if let Some(ref on_present) = host.device_x().inner.state.on_present {
        on_present(vk_d3d12x::PresentEvent {
            plane_count: 1,
            primary_resource: Some(rtv_id),
            primary_plane: None,
            overlay_plane: None,
            frame_token: 1,
            sync: PresentSync::Immediate,
        });
    }
    let _ = host.flush_present()?;
    let mailbox_compose_ok = host
        .headless_host()
        .and_then(|h| h.last_captured_frame())
        .is_some_and(|frame| {
            frame.extent == SurfaceExtent::new(32, 32)
                && frame.pixels.len() == 32 * 32 * 4
                && frame.pixels[0] <= 2
                && frame.pixels[1] >= 250
                && frame.pixels[2] <= 2
                && frame.pixels[3] >= 250
        });
    if !mailbox_compose_ok {
        details.push("mailbox compose captured frame missing or green pixel mismatch".to_owned());
    }

    // 5. Wave 4C GPU Async-Compute detile vs CPU fallback bit-exact verification.
    let detile_summary = run_detile_self_test(Arc::clone(host.device()), &host.scheduler_handle())?;
    let gpu_detile_ok = detile_summary.passed;
    let gpu_detile_dispatches = detile_summary.gpu_detile_dispatches;
    let cpu_detile_fallbacks = detile_summary.cpu_detile_fallbacks;
    let detile_bytes = detile_summary.bytes_detiled;
    for msg in detile_summary.details {
        details.push(format!("detile: {msg}"));
    }

    let inst = Arc::clone(host.instance());
    drop(host);
    let validation_errors = inst.validation_error_count();
    if validation_errors > 0 {
        for msg in inst.validation_errors() {
            details.push(format!("VVL: {msg}"));
        }
    }

    let passed = compute_shader_ok
        && clear_copy_ok
        && timeline_fence_ok
        && mailbox_compose_ok
        && gpu_detile_ok
        && validation_errors == 0;

    Ok(SelfTestReport {
        passed,
        device_name,
        memory_strategy,
        compute_shader_ok,
        clear_copy_ok,
        timeline_fence_ok,
        mailbox_compose_ok,
        gpu_detile_ok,
        gpu_detile_dispatches,
        cpu_detile_fallbacks,
        detile_bytes,
        validation_errors,
        elapsed_ms: start.elapsed().as_millis() as u64,
        details,
    })
}

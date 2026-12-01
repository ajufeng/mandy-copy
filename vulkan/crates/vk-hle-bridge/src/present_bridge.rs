//! [`PresentBridge`]: Connects `DeviceX`'s `QueueX::PresentX` callback into `PresentComposer`,
//! 3-slot `ComposeRing`, and `PresentWorker` with timeline-synchronized per-slot command buffers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;
use vk_backend::VulkanDevice;
use vk_d3d12x::{PresentEvent, PresentPlaneInfo};
use vk_pipelines::PipelineLibrary;
use vk_present::{
    COMPOSE_SLOT_COUNT, ComposeParams, ComposeRing, PackageSplashImage, PlaneDesc,
    PresentComposer, PresentHandle, PresentSync, ScalingMode, SurfaceHost, TexelRect,
    TransferFunction, effective_output_transfer,
};
use vk_scheduler::SubmitGate;

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::error::BridgeError;
use crate::splash_bridge::StartupSplash;
use crate::submitter::{LiveVulkanSubmitter, PresentSourceInfo};

const DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709: i32 = 10;
const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: i32 = 12;
const XBOX_SCALE_FILTER_POINT: i32 = 1;
const XBOX_PLANE_FLAG_OVERLAY: u32 = 1 << 0;
const XBOX_PLANE_FLAG_STRAIGHT_ALPHA: u32 = 1 << 1;

fn compose_plane1_by_default() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LEONIDA_PRESENT_PLANE1")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

fn fps_overlay_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LEONIDA_FPS_OVERLAY")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

fn default_sdr_input_transfer() -> TransferFunction {
    static TF: OnceLock<TransferFunction> = OnceLock::new();
    *TF.get_or_init(|| match std::env::var("LEONIDA_SDR_EOTF") {
        Ok(v) if v.eq_ignore_ascii_case("gamma22") || v.trim() == "2.2" => {
            TransferFunction::SdrGamma22
        }
        _ => TransferFunction::SdrSrgb,
    })
}

fn build_plane_desc(src: PresentSourceInfo, info: PresentPlaneInfo) -> PlaneDesc {
    let source_rect = info.source_rect.and_then(|[l, t, r, b]| {
        if l >= 0
            && t >= 0
            && l < r
            && t < b
            && (r as u32) <= src.extent.width
            && (b as u32) <= src.extent.height
        {
            Some(TexelRect {
                left: l as u32,
                top: t as u32,
                right: r as u32,
                bottom: b as u32,
            })
        } else {
            None
        }
    });
    let scaling = match info.dest_rect {
        Some(r)
            if r[0] >= 0.0
                && r[0] < r[2]
                && r[2] <= 1.0
                && r[1] >= 0.0
                && r[1] < r[3]
                && r[3] <= 1.0 =>
        {
            ScalingMode::NormalizedRect(r)
        }
        _ => ScalingMode::Stretch,
    };
    let input_transfer = match info.color_space {
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 => TransferFunction::Hdr10St2084,
        DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 => TransferFunction::LinearPassThrough,
        _ => default_sdr_input_transfer(),
    };
    PlaneDesc {
        image: src.image,
        view: src.view,
        format: src.format,
        extent: src.extent,
        layout: src.layout,
        source_rect,
        scaling,
        point_filter: info.scale_filter == XBOX_SCALE_FILTER_POINT,
        input_transfer,
        straight_alpha: (info.flags & XBOX_PLANE_FLAG_STRAIGHT_ALPHA) != 0,
    }
}

fn map_vk_err(op: &str, r: vk::Result) -> BridgeError {
    if r == vk::Result::ERROR_DEVICE_LOST {
        BridgeError::DeviceLost(format!("{op}: {r:?}"))
    } else {
        BridgeError::InvalidArgument(format!("{op}: {r:?}"))
    }
}

/// Per-slot command pool used by [`PresentBridge`] to record `PresentComposer` compute passes.
pub(crate) struct ComposeCommandPool {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    cmd_bufs: [vk::CommandBuffer; COMPOSE_SLOT_COUNT],
    last_slot_compose_sem: [vk::Semaphore; COMPOSE_SLOT_COUNT],
    last_slot_compose_val: [u64; COMPOSE_SLOT_COUNT],
}

impl ComposeCommandPool {
    pub(crate) fn new(device: Arc<VulkanDevice>, queue_family: u32) -> Result<Self, BridgeError> {
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        // SAFETY: `device` is valid and `queue_family` belongs to `direct` queue.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .map_err(|r| map_vk_err("vkCreateCommandPool", r))?
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(COMPOSE_SLOT_COUNT as u32);
        // SAFETY: `pool` was just created from `device`.
        let vec = match unsafe { device.raw().allocate_command_buffers(&alloc_ci) } {
            Ok(v) => v,
            Err(r) => {
                // SAFETY: Clean up `pool` on allocation failure.
                unsafe { device.raw().destroy_command_pool(pool, None) };
                return Err(map_vk_err("vkAllocateCommandBuffers(compose)", r));
            }
        };
        Ok(Self {
            device,
            pool,
            cmd_bufs: [vec[0], vec[1], vec[2]],
            last_slot_compose_sem: [vk::Semaphore::null(); COMPOSE_SLOT_COUNT],
            last_slot_compose_val: [0; COMPOSE_SLOT_COUNT],
        })
    }
}

impl Drop for ComposeCommandPool {
    fn drop(&mut self) {
        if self.pool != vk::CommandPool::null() {
            // SAFETY: Caller drains `ComposeRing` & device idle before dropping.
            unsafe { self.device.raw().destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

/// Bridge connecting `DeviceX`'s `QueueX::PresentX` callback into `PresentComposer` +
/// 3-slot `ComposeRing` + `PresentWorker` (referenced via `Weak` from `DeviceX::on_present`
/// to prevent teardown reference cycles).
pub(crate) struct PresentBridge {
    pub(crate) device: Arc<VulkanDevice>,
    pub(crate) surface_host: Arc<dyn SurfaceHost>,
    // Declared BEFORE `compose_ring` so `StartupSplash::drop` waits on live `compose_timeline`.
    pub(crate) startup_splash: Mutex<Option<StartupSplash>>,
    pub(crate) compose_ring: Arc<ComposeRing>,
    pub(crate) composer: PresentComposer,
    pub(crate) compose_pool: Mutex<ComposeCommandPool>,
    pub(crate) present_handle: PresentHandle,
    pub(crate) submit_gate: Arc<PipelineSubmitGate>,
    pub(crate) pipeline_library: Arc<PipelineLibrary>,
    pub(crate) submitter: Weak<LiveVulkanSubmitter>,
    pub(crate) composed_presents: AtomicU64,
}

impl PresentBridge {
    /// Uploads an Xbox package splash image (`RGBA8`) and immediately presents an initial splash
    /// frame so the window shows splash art before the title issues its first non-black `PresentX`.
    pub(crate) fn install_package_splash(
        &self,
        image: &PackageSplashImage,
    ) -> Result<bool, BridgeError> {
        let splash = StartupSplash::upload(Arc::clone(&self.device), &self.submit_gate, image)?;
        let presented = {
            let mut pool = self.compose_pool.lock();
            let mut guard = self.startup_splash.lock();
            *guard = Some(splash);
            if let Some(ref mut active) = *guard {
                self.present_initial_splash_locked(&mut pool, active)?
            } else {
                false
            }
        };
        Ok(presented)
    }

    /// Returns `true` while the startup package splash handoff is still active (awaiting the
    /// title's first non-black composed frame).
    pub(crate) fn is_package_splash_active(&self) -> bool {
        self.startup_splash.lock().is_some()
    }

    fn present_initial_splash_locked(
        &self,
        pool: &mut ComposeCommandPool,
        splash: &mut StartupSplash,
    ) -> Result<bool, BridgeError> {
        let target_extent = self.surface_host.client_extent();
        if target_extent.is_minimized() {
            return Ok(false);
        }
        let Some(slot) = self.compose_ring.try_acquire_compose_slot(target_extent)? else {
            return Ok(false);
        };
        let output_cs = self.surface_host.color_space();
        let target_format = self.present_handle.target_format();
        let output_transfer = effective_output_transfer(
            TransferFunction::from_surface_color_space(output_cs),
            target_format,
        );
        let params =
            ComposeParams::single_plane(splash.plane_desc(), output_transfer).with_fps_overlay(None);

        let submit_res: Result<(), BridgeError> = (|| {
            let prev_val = pool.last_slot_compose_val[slot.slot_index];
            if prev_val > 0 {
                let sems = [slot.compose_timeline];
                let vals = [prev_val];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&vals);
                // SAFETY: `compose_timeline` is live and owned by `self.compose_ring`.
                unsafe {
                    self.device
                        .raw()
                        .wait_semaphores(&wait_info, 5_000_000_000)
                        .map_err(|r| map_vk_err("vkWaitSemaphores(splash_init)", r))?;
                }
            }
            let cmd = pool.cmd_bufs[slot.slot_index];
            // SAFETY: Previous GPU work using `cmd` retired above.
            unsafe {
                self.device
                    .raw()
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|r| map_vk_err("vkResetCommandBuffer(splash_init)", r))?;
            }
            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` was reset above on `direct` queue family.
            unsafe {
                self.device
                    .raw()
                    .begin_command_buffer(cmd, &begin_ci)
                    .map_err(|r| map_vk_err("vkBeginCommandBuffer(splash_init)", r))?;
                self.composer.record_compose(
                    cmd,
                    slot.slot_index,
                    slot.image,
                    slot.view,
                    slot.extent,
                    &params,
                )?;
                self.device
                    .raw()
                    .end_command_buffer(cmd)
                    .map_err(|r| map_vk_err("vkEndCommandBuffer(splash_init)", r))?;
            }
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let signal_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(slot.compose_timeline)
                .value(slot.compose_signal_value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit_info = vk::SubmitInfo2::default()
                .command_buffer_infos(&cmd_infos)
                .signal_semaphore_infos(&signal_infos);
            let _gate_guard = self.submit_gate.enter_submit();
            let direct_q = &self.device.queues().direct;
            direct_q
                .with_exec_lock(|vk_q| {
                    // SAFETY: Synchronized via `SubmitGate` + `exec_lock`; splash image stays alive
                    // until `compose_timeline >= slot.compose_signal_value`.
                    unsafe {
                        self.device
                            .raw()
                            .queue_submit2(vk_q, &[submit_info], vk::Fence::null())
                    }
                })
                .map_err(|r| map_vk_err("vkQueueSubmit2(splash_init)", r))?;

            pool.last_slot_compose_sem[slot.slot_index] = slot.compose_timeline;
            pool.last_slot_compose_val[slot.slot_index] = slot.compose_signal_value;
            splash.note_splash_submitted(slot.compose_timeline, slot.compose_signal_value);
            Ok(())
        })();

        if let Err(err) = submit_res {
            self.compose_ring.abort_compose_slot(slot.slot_index);
            return Err(err);
        }

        let hdr10 = output_cs.is_hdr10();
        if let Err(err) = self.compose_ring.publish_compose_slot(&slot, 0, false, hdr10) {
            let sems = [slot.compose_timeline];
            let vals = [slot.compose_signal_value];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            // SAFETY: `compose_timeline` is live and owned by `self.compose_ring`.
            let _ = unsafe { self.device.raw().wait_semaphores(&wait_info, 5_000_000_000) };
            self.compose_ring.abort_compose_slot(slot.slot_index);
            return Err(BridgeError::Present(err));
        }
        self.present_handle.notify_frame_ready()?;
        tracing::info!(
            splash_width = splash.plane_desc().extent.width,
            splash_height = splash.plane_desc().extent.height,
            target_width = target_extent.width,
            target_height = target_extent.height,
            "presented initial Xbox package splash screen"
        );
        Ok(true)
    }

    pub(crate) fn compose_and_present(&self, event: PresentEvent) -> Result<bool, BridgeError> {
        let p0_info = event.primary_plane.unwrap_or(PresentPlaneInfo {
            resource: event.primary_resource,
            ..Default::default()
        });
        let Some(res_id) = p0_info.resource.or(event.primary_resource) else {
            return Ok(false);
        };
        let Some(submitter) = self.submitter.upgrade() else {
            return Ok(false);
        };
        let target_extent = self.surface_host.client_extent();
        if target_extent.is_minimized() {
            return Ok(false);
        }

        // Capture a GPU-side timeline semaphore wait chained onto all preceding Direct/Async work
        // (zero CPU `scheduler.wait_idle()` stall, preserving full CPU/GPU frame pipelining!).
        let (chain_sem, chain_val) = submitter.capture_direct_chain_wait(Duration::from_secs(5))?;

        // Pin `src` handles BEFORE `lookup_present_source` so concurrent `on_destroy_resource` +
        // `reclaim_retired` cannot free `src.image`/`src.view` before compose submits.
        let compose_pin = submitter.begin_present_compose();
        let Some(src) = submitter.lookup_present_source(res_id) else {
            tracing::debug!(res_id = res_id.0, "PresentBridge primary resource not registered");
            return Ok(false);
        };
        let overlay_src = event.overlay_plane.and_then(|p1_info| {
            let compose_p1 =
                compose_plane1_by_default() || (p1_info.flags & XBOX_PLANE_FLAG_OVERLAY) != 0;
            if !compose_p1 {
                return None;
            }
            let p1_id = p1_info.resource?;
            let src1 = submitter.lookup_present_source(p1_id)?;
            Some((p1_id, p1_info, src1))
        });
        tracing::debug!(
            res_id = res_id.0,
            extent = ?src.extent,
            format = ?src.format,
            layout = ?src.layout,
            overlay = overlay_src.map(|(id, _, _)| id.0),
            target_extent = ?target_extent,
            "PresentBridge composing surface"
        );
        let Some(slot) = self.compose_ring.try_acquire_compose_slot(target_extent)? else {
            return Ok(false);
        };

        let output_cs = self.surface_host.color_space();
        let target_format = self.present_handle.target_format();
        let output_transfer = effective_output_transfer(
            TransferFunction::from_surface_color_space(output_cs),
            target_format,
        );
        let plane0 = build_plane_desc(src, p0_info);
        let fps_overlay = (fps_overlay_enabled()
            && target_extent.width >= 256
            && target_extent.height >= 128)
            .then(|| {
                self.present_handle
                    .latest_fps()
                    .map_or(0.0, |(_, snap)| snap.fps as f32)
            });
        let params = match overlay_src {
            Some((_, p1_info, src1)) => {
                let plane1 = build_plane_desc(src1, p1_info);
                ComposeParams::two_plane(plane0, plane1, output_transfer)
            }
            None => ComposeParams::single_plane(plane0, output_transfer),
        }
        .with_fps_overlay(fps_overlay);
        let needs_mem_barrier = matches!(
            src.layout,
            vk::ImageLayout::GENERAL | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        ) || overlay_src.is_some_and(|(_, _, src1)| {
            matches!(
                src1.layout,
                vk::ImageLayout::GENERAL | vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            )
        });

        let mut src_layout_transitioned = false;
        let record_and_submit: Result<(), BridgeError> = (|| {
            let mut pool = self.compose_pool.lock();
            let mut splash_guard = self.startup_splash.lock();
            let prev_val = pool.last_slot_compose_val[slot.slot_index];
            if prev_val > 0 {
                let sems = [slot.compose_timeline];
                let vals = [prev_val];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&vals);
                // SAFETY: `compose_timeline` is live and owned by `self.compose_ring`.
                unsafe {
                    self.device
                        .raw()
                        .wait_semaphores(&wait_info, 5_000_000_000)
                        .map_err(|r| map_vk_err("vkWaitSemaphores(compose)", r))?;
                }
            }

            let cmd = pool.cmd_bufs[slot.slot_index];
            // SAFETY: Previous GPU work using `cmd` retired above.
            unsafe {
                self.device
                    .raw()
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|r| map_vk_err("vkResetCommandBuffer(compose)", r))?;
            }
            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` was reset above and belongs to `direct` queue family.
            unsafe {
                self.device
                    .raw()
                    .begin_command_buffer(cmd, &begin_ci)
                    .map_err(|r| map_vk_err("vkBeginCommandBuffer(compose)", r))?;
            }
            // If `src.layout` is already `GENERAL` or `SHADER_READ_ONLY_OPTIMAL`,
            // `PresentComposer::record_compose` skips the layout-transition barrier; emit an
            // explicit Sync2 memory barrier so preceding UAV/transfer writes are visible to the
            // compose compute shader with 0 SyncVal RAW hazards.
            if needs_mem_barrier {
                let mem_barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
                // SAFETY: `cmd` is recording outside any render pass.
                unsafe {
                    self.device.raw().cmd_pipeline_barrier2(cmd, &dep);
                }
            }

            if let Some(ref mut splash) = *splash_guard {
                // Startup package splash handoff active:
                // 1) Compose the title frame WITHOUT the FPS overlay so the FPS HUD pill cannot
                //    falsely trigger non-black detection on all-black startup frames.
                let inspect_params = params.with_fps_overlay(None);
                let needed_bytes = (slot.extent.width as usize)
                    .saturating_mul(slot.extent.height as usize)
                    .saturating_mul(8);
                let inspect_buf = splash.ensure_inspect_buffer(needed_bytes)?;
                // SAFETY: `cmd` is recording; `src`, `slot`, and `inspect_buf` remain live until
                // `inspect_fence` signals below.
                unsafe {
                    self.composer.record_compose(
                        cmd,
                        slot.slot_index,
                        slot.image,
                        slot.view,
                        slot.extent,
                        &inspect_params,
                    )?;
                    splash.record_copy_slot_for_inspect(cmd, slot.image, slot.extent, inspect_buf);
                    self.device
                        .raw()
                        .end_command_buffer(cmd)
                        .map_err(|r| map_vk_err("vkEndCommandBuffer(compose_inspect)", r))?;
                }

                let wait_infos = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(chain_sem)
                    .value(chain_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let inspect_submit = vk::SubmitInfo2::default()
                    .wait_semaphore_infos(&wait_infos)
                    .command_buffer_infos(&cmd_infos);
                let inspect_fence = splash.inspect_fence();
                {
                    let _gate_guard = self.submit_gate.enter_submit();
                    let direct_q = &self.device.queues().direct;
                    direct_q
                        .with_exec_lock(|vk_q| {
                            // SAFETY: Synchronized via `SubmitGate` + `exec_lock`; waited on
                            // `inspect_fence` immediately below before touching `cmd`/`inspect_buf`.
                            unsafe {
                                self.device
                                    .raw()
                                    .queue_submit2(vk_q, &[inspect_submit], inspect_fence)
                            }
                        })
                        .map_err(|r| map_vk_err("vkQueueSubmit2(compose_inspect)", r))?;
                }
                src_layout_transitioned = true;
                splash.note_inspect_fence_submitted();
                splash.wait_and_reset_inspect_fence()?;

                // SAFETY: `inspect_fence` signaled and `COPY -> HOST` barrier retired above.
                let show_title = unsafe { splash.inspect_buffer_has_nonzero_rgb(slot.extent) };
                let signal_infos = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(slot.compose_timeline)
                    .value(slot.compose_signal_value)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];

                if show_title {
                    // Title produced its first visible non-black frame. `slot.image` already holds
                    // the composed title pixels in `TRANSFER_SRC_OPTIMAL` — signal `compose_timeline`
                    // so `PresentWorker` displays it, then permanently free splash GPU resources.
                    let signal_submit =
                        vk::SubmitInfo2::default().signal_semaphore_infos(&signal_infos);
                    {
                        let _gate_guard = self.submit_gate.enter_submit();
                        let direct_q = &self.device.queues().direct;
                        direct_q
                            .with_exec_lock(|vk_q| {
                                // SAFETY: Synchronized via `SubmitGate` + `exec_lock`; signals
                                // `slot.compose_timeline` after Submit 1 retired on `direct_q`.
                                unsafe {
                                    self.device.raw().queue_submit2(
                                        vk_q,
                                        &[signal_submit],
                                        vk::Fence::null(),
                                    )
                                }
                            })
                            .map_err(|r| map_vk_err("vkQueueSubmit2(splash_handoff)", r))?;
                    }
                    pool.last_slot_compose_sem[slot.slot_index] = slot.compose_timeline;
                    pool.last_slot_compose_val[slot.slot_index] = slot.compose_signal_value;
                    *splash_guard = None;
                    tracing::info!(
                        composed_presents = self.composed_presents.load(Ordering::Relaxed) + 1,
                        "dismissed Xbox package splash screen on first non-black title frame"
                    );
                } else {
                    // Title frame is still all-black; overwrite `slot.image` with package splash art.
                    let splash_params =
                        ComposeParams::single_plane(splash.plane_desc(), output_transfer)
                            .with_fps_overlay(None);
                    // SAFETY: Submit 1 retired on `inspect_fence`, so `cmd` and `slot` are idle.
                    unsafe {
                        self.device
                            .raw()
                            .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                            .map_err(|r| map_vk_err("vkResetCommandBuffer(splash_hold)", r))?;
                        self.device
                            .raw()
                            .begin_command_buffer(cmd, &begin_ci)
                            .map_err(|r| map_vk_err("vkBeginCommandBuffer(splash_hold)", r))?;
                        self.composer.record_compose(
                            cmd,
                            slot.slot_index,
                            slot.image,
                            slot.view,
                            slot.extent,
                            &splash_params,
                        )?;
                        self.device
                            .raw()
                            .end_command_buffer(cmd)
                            .map_err(|r| map_vk_err("vkEndCommandBuffer(splash_hold)", r))?;
                    }
                    let splash_cmd_infos =
                        [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                    let splash_submit = vk::SubmitInfo2::default()
                        .command_buffer_infos(&splash_cmd_infos)
                        .signal_semaphore_infos(&signal_infos);
                    {
                        let _gate_guard = self.submit_gate.enter_submit();
                        let direct_q = &self.device.queues().direct;
                        direct_q
                            .with_exec_lock(|vk_q| {
                                // SAFETY: Synchronized via `SubmitGate` + `exec_lock`; splash texture
                                // stays alive until `compose_timeline >= slot.compose_signal_value`.
                                unsafe {
                                    self.device.raw().queue_submit2(
                                        vk_q,
                                        &[splash_submit],
                                        vk::Fence::null(),
                                    )
                                }
                            })
                            .map_err(|r| map_vk_err("vkQueueSubmit2(splash_hold)", r))?;
                    }
                    pool.last_slot_compose_sem[slot.slot_index] = slot.compose_timeline;
                    pool.last_slot_compose_val[slot.slot_index] = slot.compose_signal_value;
                    splash.note_splash_submitted(slot.compose_timeline, slot.compose_signal_value);
                }
                return Ok(());
            }
            drop(splash_guard);

            // SAFETY: `cmd` is recording; `src` and `slot` handles are valid and live until
            // `slot.compose_signal_value` retires on `compose_timeline`.
            unsafe {
                self.composer.record_compose(
                    cmd,
                    slot.slot_index,
                    slot.image,
                    slot.view,
                    slot.extent,
                    &params,
                )?;
            }
            // SAFETY: Matching `begin_command_buffer` succeeded above.
            unsafe {
                self.device
                    .raw()
                    .end_command_buffer(cmd)
                    .map_err(|r| map_vk_err("vkEndCommandBuffer(compose)", r))?;
            }

            let wait_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(chain_sem)
                .value(chain_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let signal_infos = [vk::SemaphoreSubmitInfo::default()
                .semaphore(slot.compose_timeline)
                .value(slot.compose_signal_value)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let submit_info = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait_infos)
                .command_buffer_infos(&cmd_infos)
                .signal_semaphore_infos(&signal_infos);

            // Honor `AdaptiveCompileGate` serialization before acquiring Level 1 `exec_lock`,
            // matching `vk-scheduler`'s queue-owner lock order (`SubmitGate` -> `exec_lock`).
            let _gate_guard = self.submit_gate.enter_submit();
            let direct_q = &self.device.queues().direct;
            direct_q
                .with_exec_lock(|vk_q| {
                    // SAFETY: Synchronized via `SubmitGate` + Level 1 `exec_lock`; all handles
                    // remain live until `compose_timeline >= slot.compose_signal_value`.
                    unsafe {
                        self.device
                            .raw()
                            .queue_submit2(vk_q, &[submit_info], vk::Fence::null())
                    }
                })
                .map_err(|r| map_vk_err("vkQueueSubmit2(compose)", r))?;
            src_layout_transitioned = true;

            pool.last_slot_compose_sem[slot.slot_index] = slot.compose_timeline;
            pool.last_slot_compose_val[slot.slot_index] = slot.compose_signal_value;
            Ok(())
        })();

        // Whenever a compose submission ran on `direct_q` (including Submit 1 of startup splash
        // inspection even if Submit 2 failed), sync tracked layouts for `src` and `overlay_src`.
        if src_layout_transitioned {
            let post_layout = match src.layout {
                vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
                _ => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            };
            submitter.update_image_layout(res_id, post_layout);
            if let Some((p1_id, _, src1)) = overlay_src
                && p1_id != res_id
            {
                let post_layout1 = match src1.layout {
                    vk::ImageLayout::GENERAL => vk::ImageLayout::GENERAL,
                    _ => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                };
                submitter.update_image_layout(p1_id, post_layout1);
            }
        }

        if let Err(err) = record_and_submit {
            drop(compose_pin);
            self.compose_ring.abort_compose_slot(slot.slot_index);
            return Err(err);
        }
        compose_pin.finish_with_timeline(slot.compose_timeline, slot.compose_signal_value);

        let tear = event.sync == PresentSync::Immediate;
        let hdr10 = output_cs.is_hdr10();
        if let Err(err) = self
            .compose_ring
            .publish_compose_slot(&slot, event.frame_token, tear, hdr10)
        {
            // Ensure GPU compose work finishes before releasing the slot back out of `Composing`.
            let sems = [slot.compose_timeline];
            let vals = [slot.compose_signal_value];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            // SAFETY: `compose_timeline` is live and owned by `self.compose_ring`.
            let _ = unsafe { self.device.raw().wait_semaphores(&wait_info, 5_000_000_000) };
            self.compose_ring.abort_compose_slot(slot.slot_index);
            return Err(BridgeError::Present(err));
        }
        self.present_handle.notify_frame_ready()?;
        self.pipeline_library.note_frame_presented();
        self.composed_presents.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Waits for all in-flight `PresentComposer` submissions across the 3 `ComposeRing` slots to
    /// complete on the GPU.
    pub(crate) fn wait_compose_idle(&self, timeout: Duration) -> Result<bool, BridgeError> {
        let pending: Vec<(vk::Semaphore, u64)> = {
            let pool = self.compose_pool.lock();
            pool.last_slot_compose_sem
                .iter()
                .copied()
                .zip(pool.last_slot_compose_val.iter().copied())
                .filter(|&(sem, val)| sem != vk::Semaphore::null() && val > 0)
                .collect()
        };
        if pending.is_empty() {
            return Ok(true);
        }
        let sems: Vec<vk::Semaphore> = pending.iter().map(|&(s, _)| s).collect();
        let vals: Vec<u64> = pending.iter().map(|&(_, v)| v).collect();
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        let timeout_ns = timeout.as_nanos().min(u64::MAX as u128) as u64;
        // SAFETY: Every timeline semaphore in `sems` is owned by `self.compose_ring` which stays
        // alive for the entire lifetime of `self`.
        match unsafe { self.device.raw().wait_semaphores(&wait_info, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(r) => Err(map_vk_err("vkWaitSemaphores(compose_idle)", r)),
        }
    }
}

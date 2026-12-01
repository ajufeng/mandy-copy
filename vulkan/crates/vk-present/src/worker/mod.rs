//! Dedicated presentation worker thread (`PresentWorker`) wrapped in `catch_unwind`.

mod handle;

pub use handle::{PresentHandle, PresentWorkerConfig, PresentWorkerStats};

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ash::vk;
use crossbeam_channel::RecvTimeoutError;
use smallvec::SmallVec;
use vk_backend::{QueueHandle, VulkanDevice};

use crate::composer::record_blit_present_target;
use crate::error::{PresentError, VkResultExt};
use crate::fps::FpsTracker;
use crate::mailbox::{
    COMPOSE_SLOT_COUNT, ComposeRing, DrainRecoveryReason, PoppedPresentSlot, submit_on_queue,
};
use crate::pacer::{Clock, FramePacer, PresentSync};
use crate::surface::{CapturedFrame, SurfaceEvent, SurfaceHost};
use crate::swapchain::{SimulatedWsiFault, SwapchainManager, bytes_per_pixel};

use handle::{PresentCommandPool, SharedWorkerState, WorkerMsg};

pub struct PresentWorker {
    handle: PresentHandle,
    join: Option<JoinHandle<()>>,
}

impl PresentWorker {
    /// Spawns the dedicated `"vk-present-worker"` thread managing `host`, `ring`, and `pacer`.
    pub fn spawn<C: Clock + 'static>(
        device: Arc<VulkanDevice>,
        host: Arc<dyn SurfaceHost>,
        ring: Arc<ComposeRing>,
        pacer: Arc<FramePacer<C>>,
        config: PresentWorkerConfig,
    ) -> Result<Self, PresentError> {
        let swapchain = SwapchainManager::new(device.clone(), host.clone(), config.swapchain)?;
        let present_queue = device.queues().present.clone();
        let cmd_resources = PresentCommandPool::new(device.clone(), present_queue.family_index)?;

        let (tx, rx) = crossbeam_channel::unbounded();
        let shared = Arc::new(SharedWorkerState::new(swapchain.format()));
        let worker_shared = shared.clone();

        let join = thread::Builder::new()
            .name("vk-present-worker".into())
            .spawn(move || {
                let pacer_for_panic = pacer.clone();
                let shared_for_panic = worker_shared.clone();
                // Keep `rx` outside `catch_unwind` so on panic `latch_device_lost` runs BEFORE
                // `rx` drops (preventing blocked `flush()`/`stats()` callers from seeing `Shutdown`
                // instead of `DeviceLost`).
                let res = catch_unwind(AssertUnwindSafe(|| {
                    let mut runner = WorkerRunner {
                        device,
                        host,
                        ring,
                        pacer,
                        swapchain,
                        present_queue,
                        cmd_resources,
                        shared: worker_shared,
                        config,
                        vsync: config.swapchain.vsync,
                        want_pointer_capture: config.want_pointer_capture_when_focused,
                        next_acquire_fault: None,
                        next_present_fault: None,
                        slot_cmd_last_present_val: [0; COMPOSE_SLOT_COUNT],
                        frames_processed: 0,
                        drain_recoveries: 0,
                        focus_transitions: 0,
                        fps_tracker: FpsTracker::default(),
                    };
                    runner.run(&rx);
                }));
                if let Err(payload) = res {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_owned()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        String::from("unknown panic payload")
                    };
                    tracing::error!(
                        panic = %msg,
                        "PresentWorker panicked; latching DeviceLost and unblocking pacer"
                    );
                    shared_for_panic.latch_device_lost(format!("PresentWorker panicked: {msg}"));
                    pacer_for_panic.mark_device_lost();
                }
                drop(rx);
            })
            .map_err(|e| PresentError::InvalidArgument(format!("failed to spawn worker: {e}")))?;

        Ok(Self {
            handle: PresentHandle { tx, shared },
            join: Some(join),
        })
    }

    /// Returns a cloneable [`PresentHandle`].
    #[inline]
    pub fn handle(&self) -> PresentHandle {
        self.handle.clone()
    }

    /// Cleanly shuts down the presentation worker thread and waits for it to join.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.handle.shared.shutdown.store(true, Ordering::Release);
        let _ = self.handle.tx.send(WorkerMsg::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for PresentWorker {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}


struct WorkerRunner<C: Clock + 'static> {
    device: Arc<VulkanDevice>,
    host: Arc<dyn SurfaceHost>,
    ring: Arc<ComposeRing>,
    pacer: Arc<FramePacer<C>>,
    swapchain: SwapchainManager,
    present_queue: QueueHandle,
    cmd_resources: PresentCommandPool,
    shared: Arc<SharedWorkerState>,
    config: PresentWorkerConfig,
    vsync: bool,
    want_pointer_capture: bool,
    next_acquire_fault: Option<SimulatedWsiFault>,
    next_present_fault: Option<SimulatedWsiFault>,
    slot_cmd_last_present_val: [u64; COMPOSE_SLOT_COUNT],
    frames_processed: u64,
    drain_recoveries: u64,
    focus_transitions: u64,
    fps_tracker: FpsTracker,
}

impl<C: Clock + 'static> WorkerRunner<C> {
    fn run(&mut self, rx: &crossbeam_channel::Receiver<WorkerMsg>) {
        loop {
            match rx.recv_timeout(self.config.poll_interval) {
                Ok(msg) => {
                    if self.handle_msg(msg) {
                        break;
                    }
                    // Drain any immediately queued control messages before presenting.
                    let mut should_break = false;
                    while let Ok(next_msg) = rx.try_recv() {
                        if self.handle_msg(next_msg) {
                            should_break = true;
                            break;
                        }
                    }
                    if should_break {
                        break;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }

            if self.shared.device_lost.load(Ordering::Acquire) {
                continue;
            }

            self.process_host_events();
            self.pump_mailbox();
        }

        // Clean shutdown: drain present queue before dropping SwapchainManager & CommandPool.
        self.swapchain.drain_present_queue_idle();
        let _ = self.ring.wait_all_idle(5_000_000_000);
    }

    fn handle_msg(&mut self, msg: WorkerMsg) -> bool {
        match msg {
            WorkerMsg::WakePresent => {}
            WorkerMsg::SetVsync(v) => {
                self.vsync = v;
            }
            WorkerMsg::SetWantPointerCapture(want) => {
                self.want_pointer_capture = want;
                if self.host.is_focused() {
                    self.host.set_pointer_capture(want);
                }
            }
            WorkerMsg::InjectAcquireFault(f) => {
                self.next_acquire_fault = Some(f);
            }
            WorkerMsg::InjectPresentFault(f) => {
                self.next_present_fault = Some(f);
            }
            WorkerMsg::InjectDeviceLost(detail) => {
                self.latch_device_lost(detail);
            }
            WorkerMsg::Flush { reply } => {
                if let Some(err) = self.shared.current_error() {
                    let _ = reply.send(Err(err));
                } else {
                    self.process_host_events();
                    self.pump_mailbox();
                    if let Some(err) = self.shared.current_error() {
                        let _ = reply.send(Err(err));
                    } else {
                        let _ = reply.send(Ok(self.snapshot_stats()));
                    }
                }
            }
            WorkerMsg::QueryStats { reply } => {
                let _ = reply.send(self.snapshot_stats());
            }
            WorkerMsg::Shutdown => return true,
        }
        false
    }

    fn snapshot_stats(&self) -> PresentWorkerStats {
        PresentWorkerStats {
            swapchain_state: Some(self.swapchain.state()),
            swapchain: self.swapchain.stats(),
            frames_processed: self.frames_processed,
            drain_recoveries: self.drain_recoveries,
            focus_transitions: self.focus_transitions,
            dedicated_present_queue: self.swapchain.is_present_queue_dedicated(),
            device_lost: self.shared.device_lost.load(Ordering::Acquire),
        }
    }

    fn latch_device_lost(&mut self, detail: String) {
        self.swapchain.mark_device_lost();
        self.shared.latch_device_lost(detail);
        self.pacer.mark_device_lost();
    }

    fn process_host_events(&mut self) {
        for ev in self.host.drain_events() {
            match ev {
                SurfaceEvent::Resized(ext) => {
                    self.pacer.tick_minimized(ext.is_minimized());
                    self.swapchain.mark_needs_recreate();
                }
                SurfaceEvent::FocusChanged(focused) => {
                    self.focus_transitions += 1;
                    if !focused {
                        self.host.set_pointer_capture(false);
                    } else if self.want_pointer_capture {
                        self.host.set_pointer_capture(true);
                    }
                }
                SurfaceEvent::PointerCaptureChanged(_) => {}
                SurfaceEvent::ColorSpaceChanged(_) => {
                    self.swapchain.mark_needs_recreate();
                }
                SurfaceEvent::SurfaceInvalidated => {
                    self.swapchain.handle_surface_lost();
                }
            }
        }
        if self.host.is_minimized() {
            self.pacer.tick_minimized(true);
        }
    }

    fn pump_mailbox(&mut self) {
        if self.shared.device_lost.load(Ordering::Acquire) {
            return;
        }
        if let Some(slot) = self.ring.pop_for_present() {
            self.present_active_slot(slot);
        } else if self.host.is_minimized() {
            // Even when no frame is ready, ensure swapchain transitions to Minimized cleanly.
            let _ = self.swapchain.ensure_ready(self.vsync);
        }
    }

    fn drain_slot_and_record(
        &mut self,
        slot: &PoppedPresentSlot,
        acquire_sem: Option<vk::Semaphore>,
        acquire_sem_index: Option<usize>,
        reason: DrainRecoveryReason,
    ) {
        // SAFETY: `self.present_queue` belongs to `self.device` and is exclusively driven by
        // `PresentWorker` when `dedicated == true`; if `acquire_sem` is `Some`, it was just
        // signaled by `vkAcquireNextImageKHR` on `self.swapchain` and remains alive until
        // swapchain teardown (which drains `present_queue` idle first).
        let drain_res = unsafe {
            self.ring
                .drain_active_slot_recovery(&self.present_queue, slot, acquire_sem, reason)
        };
        match drain_res {
            Ok(drain_val) => {
                self.slot_cmd_last_present_val[slot.meta.index] =
                    self.slot_cmd_last_present_val[slot.meta.index].max(drain_val);
                self.swapchain
                    .record_acquire_sem_present_val(acquire_sem_index, drain_val);
                self.drain_recoveries += 1;
            }
            Err(err) => {
                if err.is_device_lost() {
                    self.latch_device_lost(err.to_string());
                } else {
                    tracing::warn!(?err, ?reason, "compose-slot drain recovery returned error");
                }
            }
        }
        // If a WSI swapchain image was acquired and abandoned without `vkQueuePresentKHR`,
        // force swapchain recreation so that image index is returned cleanly instead of leaked.
        if acquire_sem.is_some() {
            self.swapchain.mark_needs_recreate();
        }
    }

    fn wait_present_timeline_value(&self, value: u64) -> Result<(), PresentError> {
        if value == 0 {
            return Ok(());
        }
        let sems = [self.ring.present_timeline()];
        let vals = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: `present_timeline` is live and owned by `self.ring`.
        unsafe {
            self.device
                .raw()
                .wait_semaphores(&wait_info, 5_000_000_000)
                .vk_ctx("vkWaitSemaphores(present_timeline)")
        }
    }

    fn present_active_slot(&mut self, slot: PoppedPresentSlot) {
        self.frames_processed += 1;

        // 1. Ensure swapchain / surface is ready for current extent & color space.
        match self.swapchain.ensure_ready(self.vsync) {
            Ok(true) => {
                self.shared
                    .target_format
                    .store(self.swapchain.format().as_raw(), Ordering::Release);
            }
            Ok(false) => {
                // Minimized (0x0): drain compose slot cleanly and keep pacer alive.
                self.pacer.tick_minimized(true);
                self.drain_slot_and_record(&slot, None, None, DrainRecoveryReason::Minimized);
                return;
            }
            Err(PresentError::DeviceLost(msg)) => {
                self.latch_device_lost(msg);
                let _ = self.ring.complete_present_slot(slot.meta.index, 0);
                return;
            }
            Err(PresentError::SurfaceLost) => {
                self.drain_slot_and_record(&slot, None, None, DrainRecoveryReason::SurfaceLost);
                return;
            }
            Err(_) => {
                self.drain_slot_and_record(
                    &slot,
                    None,
                    None,
                    DrainRecoveryReason::SwapchainOutOfDate,
                );
                return;
            }
        }

        // 2. Acquire next swapchain / offscreen image (never holds QueueHandle exec_lock!).
        let acquire_fault = self.next_acquire_fault.take();
        let target = match self.swapchain.acquire_next_target(
            self.config.acquire_timeout_ns,
            self.ring.present_timeline(),
            acquire_fault,
        ) {
            Ok(t) => t,
            Err(PresentError::Minimized) => {
                self.pacer.tick_minimized(true);
                self.drain_slot_and_record(&slot, None, None, DrainRecoveryReason::Minimized);
                return;
            }
            Err(PresentError::OutOfDate) => {
                self.drain_slot_and_record(
                    &slot,
                    None,
                    None,
                    DrainRecoveryReason::SwapchainOutOfDate,
                );
                let _ = self.swapchain.ensure_ready(self.vsync);
                return;
            }
            Err(PresentError::SurfaceLost) => {
                self.drain_slot_and_record(&slot, None, None, DrainRecoveryReason::SurfaceLost);
                let _ = self.swapchain.ensure_ready(self.vsync);
                return;
            }
            Err(PresentError::FullScreenExclusiveModeLost) => {
                self.drain_slot_and_record(
                    &slot,
                    None,
                    None,
                    DrainRecoveryReason::FullScreenExclusiveModeLost,
                );
                let _ = self.swapchain.ensure_ready(self.vsync);
                return;
            }
            Err(PresentError::DeviceLost(msg)) => {
                self.latch_device_lost(msg);
                let _ = self.ring.complete_present_slot(slot.meta.index, 0);
                return;
            }
            Err(err) => {
                tracing::warn!(?err, "acquire_next_target failed; draining compose slot");
                self.drain_slot_and_record(&slot, None, None, DrainRecoveryReason::SubmitFailed);
                return;
            }
        };

        // 3. Ensure this slot's command buffer has retired before reset & recording.
        let prev_cmd_val = self.slot_cmd_last_present_val[slot.meta.index];
        if let Err(err) = self.wait_present_timeline_value(prev_cmd_val) {
            if err.is_device_lost() {
                self.latch_device_lost(err.to_string());
                let _ = self.ring.complete_present_slot(slot.meta.index, 0);
            } else {
                self.drain_slot_and_record(
                    &slot,
                    target.acquire_sem,
                    target.acquire_sem_index,
                    DrainRecoveryReason::SubmitFailed,
                );
            }
            return;
        }

        // 4. Record blit (+ optional readback copy) into per-slot command buffer.
        let cmd = self.cmd_resources.cmd_bufs[slot.meta.index];
        let readback_buf = self.swapchain.readback_buffer().map(|b| b.raw());
        let record_res: Result<(), PresentError> = (|| {
            // SAFETY: Previous GPU submission using `cmd` retired above.
            unsafe {
                self.device
                    .raw()
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .vk_ctx("vkResetCommandBuffer(PresentWorker)")?;
            }
            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` was just reset and is valid on `present_queue.family_index`.
            unsafe {
                self.device
                    .raw()
                    .begin_command_buffer(cmd, &begin_ci)
                    .vk_ctx("vkBeginCommandBuffer(PresentWorker)")?;
            }
            // SAFETY: `slot.image` is in `TRANSFER_SRC_OPTIMAL` after compose pass; `target.image`
            // and optional `readback_buf` are valid and live until `present_val` retires.
            unsafe {
                record_blit_present_target(
                    &self.device,
                    cmd,
                    slot.image,
                    slot.meta.extent,
                    target.image,
                    target.extent,
                    target.final_layout,
                    readback_buf,
                );
            }
            // SAFETY: Matching `begin_command_buffer` succeeded above.
            unsafe {
                self.device
                    .raw()
                    .end_command_buffer(cmd)
                    .vk_ctx("vkEndCommandBuffer(PresentWorker)")?;
            }
            Ok(())
        })();

        if let Err(err) = record_res {
            tracing::warn!(?err, "failed to record present blit; draining compose slot");
            self.drain_slot_and_record(
                &slot,
                target.acquire_sem,
                target.acquire_sem_index,
                DrainRecoveryReason::SubmitFailed,
            );
            return;
        }

        // 5. Reserve `present_timeline` value ONLY now that we are committing the blit!
        let present_val = self.ring.reserve_present_signal_value();

        let mut waits = SmallVec::<[vk::SemaphoreSubmitInfo<'_>; 2]>::new();
        if slot.meta.compose_done_val > 0 {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(slot.compose_timeline)
                    .value(slot.meta.compose_done_val)
                    .stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COPY),
            );
        }
        if let Some(acq) = target.acquire_sem {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(acq)
                    .stage_mask(vk::PipelineStageFlags2::BLIT),
            );
        }

        let mut signals = SmallVec::<[vk::SemaphoreSubmitInfo<'_>; 2]>::new();
        signals.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(slot.present_timeline)
                .value(present_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        if let Some(ready) = target.present_ready_sem {
            signals.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(ready)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signals);

        if let Err(err) = submit_on_queue(&self.device, &self.present_queue, &[submit]) {
            if err.is_device_lost() {
                self.latch_device_lost(err.to_string());
                let _ = self.ring.complete_present_slot(slot.meta.index, 0);
            } else {
                self.drain_slot_and_record(
                    &slot,
                    target.acquire_sem,
                    target.acquire_sem_index,
                    DrainRecoveryReason::SubmitFailed,
                );
            }
            return;
        }

        self.slot_cmd_last_present_val[slot.meta.index] = present_val;
        self.swapchain
            .record_acquire_sem_present_val(target.acquire_sem_index, present_val);
        if let Err(err) = self.ring.complete_present_slot(slot.meta.index, present_val) {
            tracing::warn!(?err, "complete_present_slot failed");
        }

        // 6. Queue WSI present (or account headless frame) and handle post-present WSI faults.
        let present_fault = self.next_present_fault.take();
        match self.swapchain.queue_present(&target, present_fault) {
            Ok(_suboptimal) => {
                let sync = if slot.meta.tear {
                    PresentSync::Immediate
                } else {
                    PresentSync::Vblank
                };
                if slot.meta.frame_token != 0 {
                    self.pacer.commit_present_token(slot.meta.frame_token, sync);
                } else {
                    self.pacer.note_untokened_present();
                }

                let fps_upd = self.fps_tracker.record_frame(Instant::now());
                if let Some(snap) = fps_upd.window_snapshot {
                    self.shared.publish_fps(snap);
                    if fps_upd.should_log {
                        tracing::info!(
                            fps = format_args!("{:.1}", snap.fps),
                            avg_frame_ms = format_args!("{:.1}", snap.avg_frame_ms),
                            sample_frames = snap.sample_frames,
                            total_frames = snap.total_frames,
                            "present FPS"
                        );
                    }
                }

                // 7. If capture readback is active, wait for `present_val` and deliver pixels.
                if readback_buf.is_some()
                    && self.wait_present_timeline_value(present_val).is_ok()
                    && let Some(rb) = self.swapchain.readback_buffer()
                {
                    let byte_len = (target.extent.width as usize)
                        * (target.extent.height as usize)
                        * (bytes_per_pixel(target.format) as usize);
                    // SAFETY: `present_val` just retired above; `vkCmdCopyImageToBuffer` finished.
                    let pixels = unsafe { rb.read_bytes(byte_len) };
                    self.host.on_frame_captured(CapturedFrame {
                        frame_index: self.swapchain.stats().presented_frames,
                        extent: target.extent,
                        format: target.format,
                        color_space: target.color_space,
                        pixels,
                    });
                }
            }
            Err(PresentError::OutOfDate)
            | Err(PresentError::SurfaceLost)
            | Err(PresentError::FullScreenExclusiveModeLost) => {
                // Swapchain already drained & marked for recreate; rebuild proactively.
                let _ = self.swapchain.ensure_ready(self.vsync);
            }
            Err(PresentError::DeviceLost(msg)) => {
                self.latch_device_lost(msg);
            }
            Err(err) => {
                tracing::warn!(?err, "queue_present returned error");
                self.swapchain.mark_needs_recreate();
            }
        }
    }
}

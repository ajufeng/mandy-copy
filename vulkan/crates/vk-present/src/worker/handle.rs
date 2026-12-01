//! Cloneable [`PresentHandle`], worker configuration/statistics, and per-slot command pool.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use crossbeam_channel::Sender;
use parking_lot::Mutex;
use vk_backend::VulkanDevice;

use crate::error::{PresentError, VkResultExt};
use crate::fps::FpsSnapshot;
use crate::mailbox::COMPOSE_SLOT_COUNT;
use crate::swapchain::{SimulatedWsiFault, SwapchainConfig, SwapchainState, SwapchainStats};

/// Configuration for [`crate::worker::PresentWorker::spawn`].
#[derive(Clone, Copy, Debug)]
pub struct PresentWorkerConfig {
    /// Initial swapchain configuration (vsync, readback capture, headless format).
    pub swapchain: SwapchainConfig,
    /// Periodic worker poll interval when idle (used to drain host events and tick minimize).
    pub poll_interval: Duration,
    /// Timeout for `vkAcquireNextImageKHR` in nanoseconds (default 50 ms so shutdown/suspend
    /// never hangs on an occluded surface).
    pub acquire_timeout_ns: u64,
    /// Whether the title wants pointer capture active while the window is focused.
    pub want_pointer_capture_when_focused: bool,
}

impl Default for PresentWorkerConfig {
    fn default() -> Self {
        Self {
            swapchain: SwapchainConfig::default(),
            poll_interval: Duration::from_millis(8),
            acquire_timeout_ns: 50_000_000,
            want_pointer_capture_when_focused: false,
        }
    }
}

/// Snapshot of [`crate::PresentWorker`] runtime and WSI statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentWorkerStats {
    /// Current swapchain lifecycle state.
    pub swapchain_state: Option<SwapchainState>,
    /// Underlying swapchain counters.
    pub swapchain: SwapchainStats,
    /// Total frames popped & processed by the worker (presented + drained).
    pub frames_processed: u64,
    /// Total compose-slot drain recoveries triggered by the worker.
    pub drain_recoveries: u64,
    /// Total focus loss/regain transitions observed.
    pub focus_transitions: u64,
    /// `true` if `present_queue` is dedicated (lock-free) rather than shared with graphics.
    pub dedicated_present_queue: bool,
    /// `true` if device loss or worker panic has latched.
    pub device_lost: bool,
}

pub(super) enum WorkerMsg {
    WakePresent,
    SetVsync(bool),
    SetWantPointerCapture(bool),
    InjectAcquireFault(SimulatedWsiFault),
    InjectPresentFault(SimulatedWsiFault),
    InjectDeviceLost(String),
    Flush {
        reply: Sender<Result<PresentWorkerStats, PresentError>>,
    },
    QueryStats {
        reply: Sender<PresentWorkerStats>,
    },
    Shutdown,
}

pub(super) struct SharedWorkerState {
    pub(super) device_lost: AtomicBool,
    pub(super) shutdown: AtomicBool,
    pub(super) target_format: AtomicI32,
    /// Packed `(fps_tenths: u32) | ((avg_frame_ms_tenths: u32) << 32)` for lock-free reads.
    fps_packed: AtomicU64,
    fps_sample_frames: AtomicU32,
    fps_total_frames: AtomicU64,
    /// Monotonically incremented each time a rolling FPS window completes (`0` = none yet).
    fps_generation: AtomicU64,
    loss_reason: Mutex<Option<String>>,
}

impl SharedWorkerState {
    pub(super) fn new(initial_format: vk::Format) -> Self {
        Self {
            device_lost: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            target_format: AtomicI32::new(initial_format.as_raw()),
            fps_packed: AtomicU64::new(0),
            fps_sample_frames: AtomicU32::new(0),
            fps_total_frames: AtomicU64::new(0),
            fps_generation: AtomicU64::new(0),
            loss_reason: Mutex::new(None),
        }
    }

    /// Publishes a completed rolling-window [`FpsSnapshot`] lock-free without allocating using an
    /// odd/even seqlock on `fps_generation` so concurrent readers never observe torn fields.
    pub(super) fn publish_fps(&self, snap: FpsSnapshot) {
        let fps_tenths = (snap.fps.clamp(0.0, 999_999.9) * 10.0).round() as u32;
        let ms_tenths = (snap.avg_frame_ms.clamp(0.0, 999_999.9) * 10.0).round() as u32;
        let packed = u64::from(fps_tenths) | (u64::from(ms_tenths) << 32);
        let seq = self.fps_generation.load(Ordering::Relaxed);
        // Transition even -> odd (writer active).
        self.fps_generation.store(seq.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.fps_packed.store(packed, Ordering::Relaxed);
        self.fps_sample_frames
            .store(snap.sample_frames.min(u64::from(u32::MAX)) as u32, Ordering::Relaxed);
        self.fps_total_frames.store(snap.total_frames, Ordering::Relaxed);
        // Transition odd -> next even (snapshot consistent).
        self.fps_generation.store(seq.wrapping_add(2), Ordering::Release);
    }

    /// Reads the latest published `(generation, FpsSnapshot)` without locking, allocating, or
    /// tearing across concurrent rolling-window publications.
    pub(super) fn latest_fps(&self) -> Option<(u64, FpsSnapshot)> {
        loop {
            let seq1 = self.fps_generation.load(Ordering::Acquire);
            if seq1 == 0 {
                return None;
            }
            if (seq1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let packed = self.fps_packed.load(Ordering::Relaxed);
            let sample_frames = u64::from(self.fps_sample_frames.load(Ordering::Relaxed));
            let total_frames = self.fps_total_frames.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let seq2 = self.fps_generation.load(Ordering::Relaxed);
            if seq1 == seq2 {
                let fps_tenths = packed as u32;
                let ms_tenths = (packed >> 32) as u32;
                return Some((
                    seq1 >> 1,
                    FpsSnapshot {
                        fps: f64::from(fps_tenths) / 10.0,
                        avg_frame_ms: f64::from(ms_tenths) / 10.0,
                        sample_frames,
                        total_frames,
                    },
                ));
            }
            std::hint::spin_loop();
        }
    }

    pub(super) fn latch_device_lost(&self, reason: String) {
        let mut guard = self.loss_reason.lock();
        if guard.is_none() {
            *guard = Some(reason);
        }
        self.device_lost.store(true, Ordering::Release);
    }

    pub(super) fn current_error(&self) -> Option<PresentError> {
        if self.device_lost.load(Ordering::Acquire) {
            let detail = self
                .loss_reason
                .lock()
                .clone()
                .unwrap_or_else(|| "presentation device lost".into());
            return Some(PresentError::DeviceLost(detail));
        }
        if self.shutdown.load(Ordering::Acquire) {
            return Some(PresentError::Shutdown);
        }
        None
    }
}

/// Cloneable `Send + Sync` control handle to a running [`crate::PresentWorker`].
#[derive(Clone)]
pub struct PresentHandle {
    pub(super) tx: Sender<WorkerMsg>,
    pub(super) shared: Arc<SharedWorkerState>,
}

impl PresentHandle {
    /// Non-blocking nudge telling `PresentWorker` a new `LatestReady` slot is available.
    pub fn notify_frame_ready(&self) -> Result<(), PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.tx
            .send(WorkerMsg::WakePresent)
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))
    }

    /// Updates the desired vsync mode (`FIFO` vs `MAILBOX`/`IMMEDIATE`).
    pub fn set_vsync(&self, vsync: bool) -> Result<(), PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.tx
            .send(WorkerMsg::SetVsync(vsync))
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))
    }

    /// Updates whether the title desires pointer capture whenever the window has focus.
    pub fn set_want_pointer_capture(&self, want: bool) -> Result<(), PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.tx
            .send(WorkerMsg::SetWantPointerCapture(want))
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))
    }

    /// Injects a one-shot simulated WSI fault into the next `acquire_next_target` call.
    pub fn inject_acquire_fault(&self, fault: SimulatedWsiFault) -> Result<(), PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.tx
            .send(WorkerMsg::InjectAcquireFault(fault))
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))
    }

    /// Injects a one-shot simulated WSI fault into the next `queue_present` call.
    pub fn inject_present_fault(&self, fault: SimulatedWsiFault) -> Result<(), PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        self.tx
            .send(WorkerMsg::InjectPresentFault(fault))
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))
    }

    /// Injects a simulated `VK_ERROR_DEVICE_LOST` immediately without hanging callers.
    pub fn inject_device_lost(&self, detail: impl Into<String>) {
        let msg = detail.into();
        self.shared.latch_device_lost(msg.clone());
        let _ = self.tx.send(WorkerMsg::InjectDeviceLost(msg));
    }

    /// Drains any pending mailbox slot and host events, returning up-to-date statistics.
    pub fn flush(&self) -> Result<PresentWorkerStats, PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.tx
            .send(WorkerMsg::Flush { reply })
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))?;
        rx.recv()
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))?
    }

    /// Queries a point-in-time [`PresentWorkerStats`] snapshot from the worker.
    pub fn stats(&self) -> Result<PresentWorkerStats, PresentError> {
        if let Some(err) = self.shared.current_error() {
            return Err(err);
        }
        let (reply, rx) = crossbeam_channel::bounded(1);
        self.tx
            .send(WorkerMsg::QueryStats { reply })
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))?;
        rx.recv()
            .map_err(|_| self.shared.current_error().unwrap_or(PresentError::Shutdown))
    }

    /// Returns `true` if `VK_ERROR_DEVICE_LOST` or worker panic has latched.
    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.shared.device_lost.load(Ordering::Acquire)
    }

    /// Returns the active swapchain or headless offscreen target [`vk::Format`] negotiated by the
    /// presentation worker (used to avoid double-gamma when WSI selects an `_SRGB` format).
    #[inline]
    pub fn target_format(&self) -> vk::Format {
        vk::Format::from_raw(self.shared.target_format.load(Ordering::Acquire))
    }

    /// Returns the latest rolling-window `(generation, FpsSnapshot)` published by `PresentWorker`,
    /// or `None` until the first rolling window completes (lock-free, zero allocations).
    #[inline]
    pub fn latest_fps(&self) -> Option<(u64, FpsSnapshot)> {
        self.shared.latest_fps()
    }
}

pub(super) struct PresentCommandPool {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    pub(super) cmd_bufs: [vk::CommandBuffer; COMPOSE_SLOT_COUNT],
}

impl PresentCommandPool {
    pub(super) fn new(device: Arc<VulkanDevice>, queue_family: u32) -> Result<Self, PresentError> {
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        // SAFETY: `device` is valid and `queue_family` belongs to `present_queue`.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .vk_ctx("vkCreateCommandPool(PresentWorker)")?
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(COMPOSE_SLOT_COUNT as u32);
        // SAFETY: `pool` was just created from `device`.
        let vec = match unsafe { device.raw().allocate_command_buffers(&alloc_ci) } {
            Ok(v) => v,
            Err(res) => {
                // SAFETY: Clean up `pool` on allocation failure.
                unsafe { device.raw().destroy_command_pool(pool, None) };
                return Err(PresentError::vk(
                    "vkAllocateCommandBuffers(PresentWorker)",
                    res,
                ));
            }
        };
        Ok(Self {
            device,
            pool,
            cmd_bufs: [vec[0], vec[1], vec[2]],
        })
    }
}

impl Drop for PresentCommandPool {
    fn drop(&mut self) {
        if self.pool != vk::CommandPool::null() {
            // SAFETY: `WorkerRunner` drains `present_queue` idle before dropping `cmd_resources`.
            unsafe { self.device.raw().destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}


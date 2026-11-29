//! 3-slot timeline mailbox compose ring (`ComposeRing`) and compose-slot drain recovery.

mod state;

pub use state::{
    AcquireComposeOutcome, COMPOSE_SLOT_COUNT, COMPOSE_SLOT_FORMAT, DrainRecoveryReason,
    MailboxStateMachine, MailboxStats, SlotMeta, SlotState,
};

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use parking_lot::Mutex;
use vk_backend::{QueueHandle, VulkanDevice};

use crate::error::{PresentError, VkResultExt};
use crate::surface::SurfaceExtent;

/// Vulkan image + memory + view owned by one slot of [`ComposeRing`].
#[derive(Clone, Copy, Debug)]
pub struct ComposeSlotImage {
    /// `RGBA16F` optimal image (`STORAGE | TRANSFER_SRC | TRANSFER_DST | SAMPLED`).
    pub image: vk::Image,
    /// Dedicated device-local `VkDeviceMemory`.
    pub memory: vk::DeviceMemory,
    /// 2D color `VkImageView`.
    pub view: vk::ImageView,
    /// Allocated image dimensions.
    pub extent: SurfaceExtent,
}

impl ComposeSlotImage {
    const fn null() -> Self {
        Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            extent: SurfaceExtent::new(0, 0),
        }
    }
}

/// Checked-out compose slot handle returned to the producer / scheduler side.
#[derive(Clone, Copy, Debug)]
pub struct AcquiredComposeSlot {
    /// Slot index in `0..COMPOSE_SLOT_COUNT`.
    pub slot_index: usize,
    /// Backing `RGBA16F` Vulkan image handle.
    pub image: vk::Image,
    /// Backing `RGBA16F` `VkImageView` handle.
    pub view: vk::ImageView,
    /// Allocated image extent.
    pub extent: SurfaceExtent,
    /// Timeline semaphore signaled when compose finishes.
    pub compose_timeline: vk::Semaphore,
    /// Allocated monotonic `compose_timeline` signal value for this compose submission.
    pub compose_signal_value: u64,
    /// If `Some(seq)`, an unpopped `LatestReady` frame was superseded to obtain this slot.
    pub superseded_frame_seq: Option<u64>,
}

/// Active slot popped by `PresentWorker` for acquire/blit/present.
#[derive(Clone, Copy, Debug)]
pub struct PoppedPresentSlot {
    /// Slot metadata (including `compose_done_val`, `frame_token`, `tear`, `hdr10`).
    pub meta: SlotMeta,
    /// Backing `RGBA16F` Vulkan image handle.
    pub image: vk::Image,
    /// Backing `RGBA16F` `VkImageView` handle.
    pub view: vk::ImageView,
    /// Timeline semaphore to wait on before reading `image` (`value = meta.compose_done_val`).
    pub compose_timeline: vk::Semaphore,
    /// Timeline semaphore signaled ONLY when `PresentWorker` commits its blit/drain.
    pub present_timeline: vk::Semaphore,
}

/// Live Vulkan 3-slot `RGBA16F` timeline mailbox compose ring.
///
/// Owns all 3 `RGBA16F` images, views, device-local allocations, and both timeline semaphores
/// (`compose_timeline` and `present_timeline`), with clean RAII `Drop`.
pub struct ComposeRing {
    device: Arc<VulkanDevice>,
    compose_timeline: vk::Semaphore,
    present_timeline: vk::Semaphore,
    next_compose_val: AtomicU64,
    next_present_val: AtomicU64,
    last_submitted_compose_val: AtomicU64,
    last_submitted_present_val: AtomicU64,
    cached_compose_done: AtomicU64,
    cached_present_done: AtomicU64,
    inner: Mutex<ComposeRingInner>,
}

struct ComposeRingInner {
    state: MailboxStateMachine,
    images: [ComposeSlotImage; COMPOSE_SLOT_COUNT],
}

impl ComposeRing {
    /// Allocates a 3-slot `RGBA16F` compose ring at `initial_extent` plus both timeline semaphores.
    pub fn new(
        device: Arc<VulkanDevice>,
        initial_extent: SurfaceExtent,
    ) -> Result<Self, PresentError> {
        if initial_extent.is_minimized() {
            return Err(PresentError::InvalidArgument(
                "ComposeRing initial extent must be non-zero".into(),
            ));
        }
        let compose_timeline = create_timeline_semaphore(&device)?;
        let present_timeline = match create_timeline_semaphore(&device) {
            Ok(sem) => sem,
            Err(err) => {
                // SAFETY: `compose_timeline` was just created and never submitted.
                unsafe { device.raw().destroy_semaphore(compose_timeline, None) };
                return Err(err);
            }
        };

        let mut images = [ComposeSlotImage::null(); COMPOSE_SLOT_COUNT];
        for slot in &mut images {
            match allocate_compose_slot_image(&device, initial_extent) {
                Ok(img) => *slot = img,
                Err(err) => {
                    for created in &mut images {
                        destroy_compose_slot_image(&device, created);
                    }
                    // SAFETY: Both semaphores were just created and never submitted.
                    unsafe {
                        device.raw().destroy_semaphore(present_timeline, None);
                        device.raw().destroy_semaphore(compose_timeline, None);
                    }
                    return Err(err);
                }
            }
        }

        Ok(Self {
            device,
            compose_timeline,
            present_timeline,
            next_compose_val: AtomicU64::new(1),
            next_present_val: AtomicU64::new(1),
            last_submitted_compose_val: AtomicU64::new(0),
            last_submitted_present_val: AtomicU64::new(0),
            cached_compose_done: AtomicU64::new(0),
            cached_present_done: AtomicU64::new(0),
            inner: Mutex::new(ComposeRingInner {
                state: MailboxStateMachine::new(),
                images,
            }),
        })
    }

    /// Returns the `compose_timeline` `VkSemaphore` handle.
    #[inline]
    pub fn compose_timeline(&self) -> vk::Semaphore {
        self.compose_timeline
    }

    /// Returns the `present_timeline` `VkSemaphore` handle.
    #[inline]
    pub fn present_timeline(&self) -> vk::Semaphore {
        self.present_timeline
    }

    /// Polls `vkGetSemaphoreCounterValue` on both timeline semaphores and updates the lock-free caches.
    pub fn poll_timelines(&self) -> Result<(u64, u64), PresentError> {
        // SAFETY: Both timeline semaphores are live and owned by `self.device`.
        let c = unsafe {
            self.device
                .raw()
                .get_semaphore_counter_value(self.compose_timeline)
                .vk_ctx("vkGetSemaphoreCounterValue(compose_timeline)")?
        };
        // SAFETY: `self.present_timeline` is live and owned by `self.device`.
        let p = unsafe {
            self.device
                .raw()
                .get_semaphore_counter_value(self.present_timeline)
                .vk_ctx("vkGetSemaphoreCounterValue(present_timeline)")?
        };
        let c = self.cached_compose_done.fetch_max(c, Ordering::AcqRel).max(c);
        let p = self.cached_present_done.fetch_max(p, Ordering::AcqRel).max(p);
        Ok((c, p))
    }

    /// Non-blocking scheduler acquisition of a compose slot at `desired_extent`.
    ///
    /// If the acquired slot's image extent differs from `desired_extent`, it is reallocated
    /// cleanly (safe because the slot is already guaranteed GPU-retired before acquisition!).
    pub fn try_acquire_compose_slot(
        &self,
        desired_extent: SurfaceExtent,
    ) -> Result<Option<AcquiredComposeSlot>, PresentError> {
        if desired_extent.is_minimized() {
            return Ok(None);
        }
        let (compose_done, present_done) = self.poll_timelines()?;
        let mut inner = self.inner.lock();
        let (slot_index, superseded_frame_seq) =
            match inner.state.try_acquire_for_compose(compose_done, present_done) {
                AcquireComposeOutcome::AcquiredFree { slot_index } => (slot_index, None),
                AcquireComposeOutcome::AcquiredSuperseded {
                    slot_index,
                    dropped_frame_seq,
                } => (slot_index, Some(dropped_frame_seq)),
                AcquireComposeOutcome::BusySkip => return Ok(None),
            };

        if inner.images[slot_index].extent != desired_extent {
            match allocate_compose_slot_image(&self.device, desired_extent) {
                Ok(new_img) => {
                    destroy_compose_slot_image(&self.device, &mut inner.images[slot_index]);
                    inner.images[slot_index] = new_img;
                }
                Err(err) => {
                    inner.state.abort_composing(slot_index);
                    return Err(err);
                }
            }
        }

        let compose_signal_value = self.next_compose_val.fetch_add(1, Ordering::AcqRel);
        let img = inner.images[slot_index];
        Ok(Some(AcquiredComposeSlot {
            slot_index,
            image: img.image,
            view: img.view,
            extent: img.extent,
            compose_timeline: self.compose_timeline,
            compose_signal_value,
            superseded_frame_seq,
        }))
    }

    /// Publishes an acquired slot into `LatestReady` after the compose pass is submitted.
    pub fn publish_compose_slot(
        &self,
        slot: &AcquiredComposeSlot,
        frame_token: u64,
        tear: bool,
        hdr10: bool,
    ) -> Result<(u64, Option<u64>), PresentError> {
        let mut inner = self.inner.lock();
        let res = inner.state.publish_composed(
            slot.slot_index,
            slot.compose_signal_value,
            slot.extent,
            frame_token,
            tear,
            hdr10,
        )?;
        self.last_submitted_compose_val
            .fetch_max(slot.compose_signal_value, Ordering::Release);
        Ok(res)
    }

    /// Returns an acquired slot back to `Free` if compose recording/submission failed before GPU submit.
    pub fn abort_compose_slot(&self, slot_index: usize) {
        self.inner.lock().state.abort_composing(slot_index);
    }

    /// Pops `LatestReady` -> `Active` for `PresentWorker`.
    pub fn pop_for_present(&self) -> Option<PoppedPresentSlot> {
        let mut inner = self.inner.lock();
        let meta = inner.state.pop_latest_for_present()?;
        let img = inner.images[meta.index];
        Some(PoppedPresentSlot {
            meta,
            image: img.image,
            view: img.view,
            compose_timeline: self.compose_timeline,
            present_timeline: self.present_timeline,
        })
    }

    /// Reserves the next monotonic `present_timeline` signal value.
    ///
    /// Must be called ONLY right before committing a blit or drain recovery submission!
    #[inline]
    pub fn reserve_present_signal_value(&self) -> u64 {
        self.next_present_val.fetch_add(1, Ordering::AcqRel)
    }

    /// Releases an `Active` slot back to `Free` after a committed present submission signaled `present_done_val`.
    pub fn complete_present_slot(
        &self,
        slot_index: usize,
        present_done_val: u64,
    ) -> Result<(), PresentError> {
        if present_done_val > 0 {
            self.last_submitted_present_val
                .fetch_max(present_done_val, Ordering::Release);
        }
        self.inner
            .lock()
            .state
            .complete_active(slot_index, present_done_val)
    }

    /// **Compose-slot drain recovery (v4.1 §1.9):**
    ///
    /// When an `Active` compose slot cannot be blitted/presented (e.g. swapchain `OUT_OF_DATE`,
    /// `SURFACE_LOST`, `FULL_SCREEN_EXCLUSIVE_MODE_LOST`, or minimize mid-flight), submits an
    /// empty semaphore-waiting `vkQueueSubmit2` batch on `present_queue` that waits on
    /// `compose_timeline >= slot.meta.compose_done_val` (and optionally drains an acquired WSI
    /// binary `acquire_sem`!) and signals `present_timeline = drain_val`, then returns the slot
    /// to `Free` so it is never leaked and no semaphore is ever orphaned.
    ///
    /// # Safety
    /// - `present_queue` must belong to the same `VulkanDevice` as `self`; if
    ///   `present_queue.dedicated == true`, the caller must uphold single-owner host access.
    /// - If `acquire_sem` is `Some(sem)` and non-null, `sem` must be a valid, live binary
    ///   `VkSemaphore` owned by `self.device` with a pending or completed signal operation
    ///   (from `vkAcquireNextImageKHR`), and must remain alive until the returned `drain_val`
    ///   retires on `present_timeline`.
    pub unsafe fn drain_active_slot_recovery(
        &self,
        present_queue: &QueueHandle,
        slot: &PoppedPresentSlot,
        acquire_sem: Option<vk::Semaphore>,
        reason: DrainRecoveryReason,
    ) -> Result<u64, PresentError> {
        let drain_val = self.reserve_present_signal_value();

        let mut waits = smallvec::SmallVec::<[vk::SemaphoreSubmitInfo<'_>; 2]>::new();
        if slot.meta.compose_done_val > 0 {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.compose_timeline)
                    .value(slot.meta.compose_done_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        if let Some(acq) = acquire_sem
            && acq != vk::Semaphore::null()
        {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(acq)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let signals = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.present_timeline)
            .value(drain_val)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];

        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .signal_semaphore_infos(&signals);

        let submit_res = submit_on_queue(&self.device, present_queue, &[submit_info]);
        if let Err(err) = submit_res {
            // Even on device-lost failure, release the slot state without recording an unsignaled
            // timeline value so shutdown never hangs.
            let _ = self
                .inner
                .lock()
                .state
                .complete_active_drained(slot.meta.index, 0);
            return Err(err);
        }

        self.last_submitted_present_val
            .fetch_max(drain_val, Ordering::Release);
        tracing::debug!(
            slot = slot.meta.index,
            compose_val = slot.meta.compose_done_val,
            drain_val,
            ?reason,
            "compose-slot drain recovery submitted"
        );
        self.inner
            .lock()
            .state
            .complete_active_drained(slot.meta.index, drain_val)?;
        Ok(drain_val)
    }

    /// Waits for all actually-submitted compose and present timeline work to retire cleanly
    /// (aborted or failed-before-submit reservations are never waited on).
    pub fn wait_all_idle(&self, timeout_ns: u64) -> Result<bool, PresentError> {
        let last_c = self.last_submitted_compose_val.load(Ordering::Acquire);
        let last_p = self.last_submitted_present_val.load(Ordering::Acquire);
        let mut sems = smallvec::SmallVec::<[vk::Semaphore; 2]>::new();
        let mut vals = smallvec::SmallVec::<[u64; 2]>::new();
        if last_c > 0 {
            sems.push(self.compose_timeline);
            vals.push(last_c);
        }
        if last_p > 0 {
            sems.push(self.present_timeline);
            vals.push(last_p);
        }
        if sems.is_empty() {
            return Ok(true);
        }
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: Both timeline semaphores are live and owned by `self.device`.
        match unsafe { self.device.raw().wait_semaphores(&wait_info, timeout_ns) } {
            Ok(()) => {
                if last_c > 0 {
                    self.cached_compose_done.fetch_max(last_c, Ordering::AcqRel);
                }
                if last_p > 0 {
                    self.cached_present_done.fetch_max(last_p, Ordering::AcqRel);
                }
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(res) => Err(PresentError::vk("vkWaitSemaphores(ComposeRing)", res)),
        }
    }

    /// Returns a snapshot of mailbox counters.
    pub fn stats(&self) -> MailboxStats {
        self.inner.lock().state.stats()
    }

    /// Returns a snapshot of all 3 slot metadata entries.
    pub fn slots_snapshot(&self) -> [SlotMeta; COMPOSE_SLOT_COUNT] {
        self.inner.lock().state.slots()
    }
}

impl Drop for ComposeRing {
    fn drop(&mut self) {
        // Ensure all in-flight GPU work referencing compose images/semaphores finishes before destroy.
        let _ = self.wait_all_idle(5_000_000_000);
        let inner = self.inner.get_mut();
        for img in &mut inner.images {
            destroy_compose_slot_image(&self.device, img);
        }
        if self.present_timeline != vk::Semaphore::null() {
            // SAFETY: GPU work referencing `present_timeline` has retired above.
            unsafe { self.device.raw().destroy_semaphore(self.present_timeline, None) };
            self.present_timeline = vk::Semaphore::null();
        }
        if self.compose_timeline != vk::Semaphore::null() {
            // SAFETY: GPU work referencing `compose_timeline` has retired above.
            unsafe { self.device.raw().destroy_semaphore(self.compose_timeline, None) };
            self.compose_timeline = vk::Semaphore::null();
        }
    }
}

/// Executes `vkQueueSubmit2` on `queue`, acquiring the unified Level 1 `exec_lock` only
/// when `queue` shares an underlying `VkQueue` with another logical role (lock-free when dedicated!).
pub(crate) fn submit_on_queue(
    device: &VulkanDevice,
    queue: &QueueHandle,
    submits: &[vk::SubmitInfo2<'_>],
) -> Result<(), PresentError> {
    if queue.dedicated {
        // SAFETY: `queue.dedicated == true` guarantees exclusive ownership of `queue.queue`
        // by this single role; caller ensures all referenced handles stay live until retirement.
        unsafe {
            device
                .raw()
                .queue_submit2(queue.queue, submits, vk::Fence::null())
                .vk_ctx("vkQueueSubmit2")
        }
    } else {
        queue.with_exec_lock(|vk_queue| {
            // SAFETY: Level 1 unified per-`VkQueue` host lock is held exclusively across
            // `vkQueueSubmit2`; caller ensures all referenced handles stay live until retirement.
            unsafe {
                device
                    .raw()
                    .queue_submit2(vk_queue, submits, vk::Fence::null())
                    .vk_ctx("vkQueueSubmit2")
            }
        })
    }
}

fn create_timeline_semaphore(device: &VulkanDevice) -> Result<vk::Semaphore, PresentError> {
    let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);
    // SAFETY: `device` has `timelineSemaphore` enabled.
    unsafe {
        device
            .raw()
            .create_semaphore(&ci, None)
            .vk_ctx("vkCreateSemaphore(TIMELINE)")
    }
}

pub(crate) fn find_memory_type(
    device: &VulkanDevice,
    type_bits: u32,
    required_flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    device
        .caps()
        .memory_types
        .iter()
        .find(|mt| {
            (type_bits & (1u32 << mt.index)) != 0 && mt.property_flags.contains(required_flags)
        })
        .map(|mt| mt.index)
}

fn allocate_compose_slot_image(
    device: &VulkanDevice,
    extent: SurfaceExtent,
) -> Result<ComposeSlotImage, PresentError> {
    let direct_fam = device.queues().direct.family_index;
    let present_fam = device.queues().present.family_index;
    let family_indices = [direct_fam, present_fam];
    let mut img_ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(COMPOSE_SLOT_FORMAT)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
        )
        .initial_layout(vk::ImageLayout::UNDEFINED);
    if direct_fam != present_fam {
        img_ci = img_ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&family_indices);
    } else {
        img_ci = img_ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }

    // SAFETY: `device` is valid and all create-info fields are within spec bounds.
    let image = unsafe {
        device
            .raw()
            .create_image(&img_ci, None)
            .vk_ctx("vkCreateImage(ComposeSlot)")?
    };
    // SAFETY: `image` was just created from `device`.
    let req = unsafe { device.raw().get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .or_else(|| find_memory_type(device, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
    .ok_or_else(|| {
        // SAFETY: Clean up `image` before returning error.
        unsafe { device.raw().destroy_image(image, None) };
        PresentError::UnsupportedFormat("no compatible memory type for RGBA16F compose slot".into())
    })?;

    let alloc_ci = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    // SAFETY: `alloc_ci` uses queried size and valid `mem_type`.
    let memory = match unsafe { device.raw().allocate_memory(&alloc_ci, None) } {
        Ok(m) => m,
        Err(res) => {
            // SAFETY: Clean up `image` before returning error.
            unsafe { device.raw().destroy_image(image, None) };
            return Err(PresentError::vk("vkAllocateMemory(ComposeSlot)", res));
        }
    };

    // SAFETY: `memory` was allocated matching `image`'s requirements and is bound at offset 0.
    if let Err(res) = unsafe { device.raw().bind_image_memory(image, memory, 0) } {
        // SAFETY: Clean up `image` and `memory` before returning error.
        unsafe {
            device.raw().destroy_image(image, None);
            device.raw().free_memory(memory, None);
        }
        return Err(PresentError::vk("vkBindImageMemory(ComposeSlot)", res));
    }

    let view_ci = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(COMPOSE_SLOT_FORMAT)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: `image` has bound memory and `view_ci` matches its format and subresource.
    let view = match unsafe { device.raw().create_image_view(&view_ci, None) } {
        Ok(v) => v,
        Err(res) => {
            // SAFETY: Clean up `image` and `memory` before returning error.
            unsafe {
                device.raw().destroy_image(image, None);
                device.raw().free_memory(memory, None);
            }
            return Err(PresentError::vk("vkCreateImageView(ComposeSlot)", res));
        }
    };

    Ok(ComposeSlotImage {
        image,
        memory,
        view,
        extent,
    })
}

fn destroy_compose_slot_image(device: &VulkanDevice, slot: &mut ComposeSlotImage) {
    if slot.view != vk::ImageView::null() {
        // SAFETY: Caller verified GPU work referencing this view has retired.
        unsafe { device.raw().destroy_image_view(slot.view, None) };
        slot.view = vk::ImageView::null();
    }
    if slot.image != vk::Image::null() {
        // SAFETY: Caller verified GPU work referencing this image has retired.
        unsafe { device.raw().destroy_image(slot.image, None) };
        slot.image = vk::Image::null();
    }
    if slot.memory != vk::DeviceMemory::null() {
        // SAFETY: `image` has already been destroyed.
        unsafe { device.raw().free_memory(slot.memory, None) };
        slot.memory = vk::DeviceMemory::null();
    }
    slot.extent = SurfaceExtent::new(0, 0);
}


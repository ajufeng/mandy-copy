//! [`vk_d3d12x::CommandReplayHook`], [`vk_d3d12x::ResourceCreationHook`], per-queue command
//! pool management (`QueueCommandPool`), and GPU-side timeline chaining helpers for
//! [`LiveVulkanSubmitter`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_backend::{QueueRole, UnifiedPipelineLayout, ViewKey, VulkanDevice};
use vk_cmd_ir::{GpuVa, PipelineId, RecordedCommandList, ResourceId};
use vk_d3d12x::{
    CommandReplayHook, D3d12HeapProperties, D3d12ResourceDesc, LiveResourceResult,
    ResourceCreationHook,
};
use vk_memory::SubmissionSnapshot;
use vk_replay::{
    AttachmentViewProvider, AttachmentViewRequest, ImageLayoutOverlay, OwnedBdaBuffer,
    ReplayImageBinding, ReplayImageView, ReplayPipelines, ReplayRecorder, ScratchBatch,
    TailUboRing,
};
use vk_scheduler::{
    QueueTicket, SchedulerError, SchedulerHandle, SubmissionReceipt, SubmitGate, SubmitWork,
    WaitSet, queue_role_index,
};

use crate::error::BridgeError;
use crate::submitter::{LiveVulkanSubmitter, PlacedTextureRecord, map_vk_err};
use crate::submitter_helpers::OwnedGpuImage;

/// Lock-safe [`AttachmentViewProvider`] backed by [`LiveVulkanSubmitter::owned_textures`].
///
/// Resolves per-`(mip_slice, first_layer, layer_count, format, aspect)` RTV/DSV views on demand
/// during command-list replay without mutating [`vk_replay::ReplayResourceTable`] while keeping
/// every created `VkImageView` owned by its parent [`OwnedGpuImage`] until GPU retirement.
pub(crate) struct SubmitterAttachmentViewProvider {
    owned_textures: Weak<RwLock<FxHashMap<ResourceId, OwnedGpuImage>>>,
}

impl SubmitterAttachmentViewProvider {
    pub(crate) fn new(
        owned_textures: Weak<RwLock<FxHashMap<ResourceId, OwnedGpuImage>>>,
    ) -> Self {
        Self { owned_textures }
    }
}

impl AttachmentViewProvider for SubmitterAttachmentViewProvider {
    fn resolve_attachment_view(
        &self,
        req: AttachmentViewRequest,
        binding: &ReplayImageBinding,
    ) -> Option<ReplayImageView> {
        let map = self.owned_textures.upgrade()?;
        let guard = map.read();
        guard
            .get(&req.resource)?
            .get_or_create_attachment_view(req, binding)
    }
}

impl LiveVulkanSubmitter {
    /// Creates or returns a cached per-`T#` bindless `VkImageView` owned by `id`'s [`OwnedGpuImage`].
    pub(crate) fn get_or_create_bindless_image_view(
        &self,
        id: ResourceId,
        key: &ViewKey,
    ) -> Option<vk::ImageView> {
        let textures = self.owned_textures.read();
        textures.get(&id)?.get_or_create_bindless_view(key)
    }

    /// Returns `true` if `fmt` is legal for creating a `VkImageView` with `usage` on image `id`.
    pub(crate) fn supports_image_view_format_for_usage(
        &self,
        id: ResourceId,
        fmt: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> bool {
        let textures = self.owned_textures.read();
        textures
            .get(&id)
            .is_some_and(|tex| tex.supports_view_format_for_usage(fmt, usage))
    }

    /// Aliases a compiled pipeline registered under `base_id` to `derived_id` in both
    /// `owned_pipelines` and `ReplayResourceTable` so Xbox `CreateDerivedPipelineState` draws
    /// resolve to a live `VkPipeline`. Returns `true` if `base_id` was already compiled.
    pub fn alias_compiled_pipeline(&self, base_id: PipelineId, derived_id: PipelineId) -> bool {
        let base_pso = {
            let owned = self.owned_pipelines.read();
            owned.get(&base_id).cloned()
        };
        let base_entry = self.resources.read().pipeline(base_id);
        let (Some(pso), Some(entry)) = (base_pso, base_entry) else {
            return false;
        };
        {
            let mut owned = self.owned_pipelines.write();
            if self.destroyed.load(Ordering::Acquire) {
                return false;
            }
            owned.insert(derived_id, pso);
        }
        self.resources.write().insert_pipeline(derived_id, entry);
        self.submit_gate.mark_ready(derived_id);
        true
    }

    /// Resolves an existing compatible live texture at `placed_va` or materializes a `TitleCpu`
    /// optimal-tiling [`OwnedGpuImage`] on demand for Xbox `CreatePlacedShaderResourceViewX`
    /// (slot 70), registering it for automatic dirty-page CPU-to-GPU upload in `cpu_tex_sync`.
    pub(crate) fn ensure_placed_texture(
        &self,
        placed_va: u64,
        desc: &D3d12ResourceDesc,
    ) -> Option<ResourceId> {
        if self.destroyed.load(Ordering::Acquire)
            || placed_va == 0
            || !(2..=4).contains(&desc.dimension)
        {
            return None;
        }
        let width = u32::try_from(desc.width.clamp(1, 16_384)).ok()?;
        let height = if desc.dimension == 2 {
            1
        } else {
            desc.height.clamp(1, 16_384)
        };
        let (depth, array_layers) = if desc.dimension == 4 {
            (u32::from(desc.depth_or_array_size).clamp(1, 2_048), 1)
        } else {
            (1, u32::from(desc.depth_or_array_size).clamp(1, 2_048))
        };
        let max_dim = width.max(height).max(depth);
        let max_mips = 32 - max_dim.leading_zeros();
        let eff_mips = if desc.mip_levels == 0 {
            max_mips
        } else {
            u32::from(desc.mip_levels).clamp(1, max_mips)
        };
        let expected_type = match desc.dimension {
            2 => vk::ImageType::TYPE_1D,
            4 => vk::ImageType::TYPE_3D,
            _ => vk::ImageType::TYPE_2D,
        };
        let expected_samples = if expected_type == vk::ImageType::TYPE_2D && eff_mips == 1 {
            match desc.sample_desc.count {
                2 => vk::SampleCountFlags::TYPE_2,
                4 => vk::SampleCountFlags::TYPE_4,
                8 => vk::SampleCountFlags::TYPE_8,
                _ => vk::SampleCountFlags::TYPE_1,
            }
        } else {
            vk::SampleCountFlags::TYPE_1
        };

        // Fast read-only path: compatible materialized placed texture or live COM texture at `placed_va`.
        if let Some(rec) = self.placed_textures.read().get(&placed_va).copied()
            && placed_desc_matches(&rec.desc, desc, width, height, depth, array_layers, eff_mips)
        {
            return Some(rec.id);
        }
        if let Some(&existing_id) = self.texture_va_to_id.read().get(&placed_va)
            && !self.placed_textures.read().contains_key(&placed_va)
            && let Some(info) = self.lookup_image_descriptor_info(existing_id)
            && self.com_texture_compatible_for_placed_srv(
                existing_id,
                &info,
                desc,
                expected_type,
                width,
                height,
                depth,
                eff_mips,
                array_layers,
                expected_samples,
            )
        {
            return Some(existing_id);
        }

        // Slow serialized materialization path so concurrent slot-70 calls on the same VA never race.
        let _guard = self.placed_tex_lock.lock();
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        let stale_placed = {
            let guard = self.placed_textures.read();
            match guard.get(&placed_va).copied() {
                Some(rec)
                    if placed_desc_matches(
                        &rec.desc,
                        desc,
                        width,
                        height,
                        depth,
                        array_layers,
                        eff_mips,
                    ) =>
                {
                    return Some(rec.id);
                }
                other => other,
            }
        };
        if stale_placed.is_none()
            && let Some(&existing_id) = self.texture_va_to_id.read().get(&placed_va)
            && let Some(info) = self.lookup_image_descriptor_info(existing_id)
            && self.com_texture_compatible_for_placed_srv(
                existing_id,
                &info,
                desc,
                expected_type,
                width,
                height,
                depth,
                eff_mips,
                array_layers,
                expected_samples,
            )
        {
            return Some(existing_id);
        }

        // Strip RTV/DSV/UAV bits for newly materialized CPU-owned placed textures so compressed
        // and read-only sampled surfaces register cleanly in `CpuTextureSyncManager`.
        let mut mat_desc = *desc;
        mat_desc.flags &= !0x7;

        let tex = match OwnedGpuImage::from_d3d12_desc(
            Arc::clone(&self.device),
            &self.suballoc,
            &mat_desc,
        ) {
            Ok(t) => t,
            Err(err) => {
                tracing::debug!(
                    placed_va = format_args!("{placed_va:#x}"),
                    dimension = desc.dimension,
                    format = desc.format,
                    width,
                    height,
                    error = %err,
                    "ensure_placed_texture skipped unsupported texture format/dimension"
                );
                return None;
            }
        };

        if let Some(stale) = stale_placed {
            self.retire_placed_texture_entry(placed_va, stale);
        }

        let id = ResourceId(self.next_placed_resource_id.fetch_add(1, Ordering::Relaxed));
        let binding = tex.replay_binding();
        let view = tex.replay_view(id);
        let supports_transfer_dst = tex.supports_transfer_dst();
        let supports_sampled = tex.supports_sampled();
        {
            let mut owned = self.owned_textures.write();
            if self.destroyed.load(Ordering::Acquire) {
                return None;
            }
            owned.insert(id, tex);
        }
        {
            let mut res = self.resources.write();
            res.insert_image(id, binding, vk::ImageLayout::UNDEFINED);
            if let Some(view) = view {
                res.insert_view(view);
            }
        }
        self.texture_va_to_id.write().insert(placed_va, id);

        if let Some(reg) = self.texture_registry.read().as_ref() {
            let entry = vk_textures::TextureRegistration {
                resource_id: id,
                guest_va: placed_va,
                other_view_va: None,
                active_span: (placed_va, placed_va.saturating_add(4096)),
                gpu_owned_span: None,
                in_known_heap: true,
                dxgi_format: mat_desc.format,
                shape: vk_memory::TextureShape {
                    width,
                    height,
                    samples: desc.sample_desc.count.clamp(1, 16) as u8,
                    mip_levels: binding.mip_levels.min(16) as u8,
                    array_layers: binding.array_layers.min(u32::from(u16::MAX)) as u16,
                },
                total_mips: binding.mip_levels,
                initial_uploaded_mip_mask: 0,
                pending_stream: false,
                ownership: vk_textures::TextureOwnership::TitleCpu,
                allow_render_target: false,
                allow_depth_stencil: false,
                allow_uav: false,
                is_live_gpu_target: false,
            };
            reg.lock().register(entry);
        }

        self.cpu_tex_sync.register_texture(
            id,
            &mat_desc,
            GpuVa(placed_va),
            binding.image,
            binding.aspects,
            binding.mip_levels,
            binding.array_layers,
            supports_transfer_dst,
            supports_sampled,
        );
        self.placed_textures.write().insert(
            placed_va,
            PlacedTextureRecord { id, desc: mat_desc },
        );
        Some(id)
    }

    #[allow(clippy::too_many_arguments)]
    fn com_texture_compatible_for_placed_srv(
        &self,
        existing_id: ResourceId,
        info: &crate::submitter::ImageDescriptorInfo,
        desc: &D3d12ResourceDesc,
        expected_type: vk::ImageType,
        width: u32,
        height: u32,
        depth: u32,
        eff_mips: u32,
        array_layers: u32,
        expected_samples: vk::SampleCountFlags,
    ) -> bool {
        if !info.supports_sampled
            || info.image_type != expected_type
            || info.extent.width != width
            || info.extent.height != height
            || info.extent.depth != depth
            || info.mip_levels != eff_mips
            || info.array_layers != array_layers
            || info.samples != expected_samples
        {
            return false;
        }
        if desc.format == 0 {
            return true;
        }
        let ds_family_match = match desc.format {
            // R32_TYPELESS / D32_FLOAT / R32_FLOAT
            39..=41 => matches!(
                info.format,
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::R32_SFLOAT
            ),
            // R16_TYPELESS / R16_FLOAT / D16_UNORM / R16_UNORM
            53..=56 => matches!(
                info.format,
                vk::Format::D16_UNORM
                    | vk::Format::D16_UNORM_S8_UINT
                    | vk::Format::R16_UNORM
                    | vk::Format::R16_SFLOAT
            ),
            // R32G8X24_TYPELESS / D32_FLOAT_S8X24_UINT / R32_FLOAT_X8X24 / X32_TYPELESS_G8X24
            19..=22 => info.format == vk::Format::D32_SFLOAT_S8_UINT,
            // R24G8_TYPELESS / D24_UNORM_S8_UINT / R24_UNORM_X8 / X24_TYPELESS_G8
            44..=47 => matches!(
                info.format,
                vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
            ),
            // Xbox D16_UNORM_S8_UINT family
            118..=120 => matches!(
                info.format,
                vk::Format::D16_UNORM_S8_UINT
                    | vk::Format::D24_UNORM_S8_UINT
                    | vk::Format::D32_SFLOAT_S8_UINT
            ),
            _ => false,
        };
        if ds_family_match {
            return true;
        }
        // SAFETY: `self.device.physical_device()` belongs to `self.device.instance()`.
        let fmt_support = unsafe {
            vk_textures::FormatSupport::probe(
                self.device.instance().raw(),
                self.device.physical_device(),
                self.device.caps(),
            )
        };
        let Ok(fi) = vk_textures::dxgi_to_vk(desc.format, fmt_support) else {
            return false;
        };
        let req_vk = fi.vk_format;
        req_vk != vk::Format::UNDEFINED
            && (req_vk == info.format
                || self.supports_image_view_format_for_usage(
                    existing_id,
                    req_vk,
                    vk::ImageUsageFlags::SAMPLED,
                ))
    }

    fn retire_placed_texture_entry(&self, placed_va: u64, rec: PlacedTextureRecord) {
        self.placed_textures.write().remove(&placed_va);
        if let Some(reg) = self.texture_registry.read().as_ref() {
            reg.lock().release_resource(placed_va, rec.id);
        }
        self.texture_va_to_id
            .write()
            .retain(|_, v| *v != rec.id);
        self.cpu_tex_sync.unregister_texture(rec.id);
        let tex = self.owned_textures.write().remove(&rec.id);
        let pe = self.capture_present_retire_epoch();
        let seq = {
            let mut res = self.resources.write();
            res.remove_resource(rec.id);
            self.global_submit_seq.load(Ordering::Acquire)
        };
        if let Some(tex) = tex {
            self.retired_textures.lock().push_back((seq, pe, tex));
        }
        // Retire Set 0 bindless slots strictly AFTER `rec.id` is removed from `texture_va_to_id`,
        // `owned_textures`, and `resources` so `dm` always snapshots `retire_seq >= seq`.
        if let Some(dm) = self.descriptor_mgr.read().as_ref().and_then(Weak::upgrade) {
            vk_d3d12x::DescriptorHook::on_destroy_resource(dm.as_ref(), rec.id);
        }
    }
}

fn placed_desc_matches(
    existing: &D3d12ResourceDesc,
    incoming: &D3d12ResourceDesc,
    width: u32,
    height: u32,
    depth: u32,
    array_layers: u32,
    eff_mips: u32,
) -> bool {
    let ew = u32::try_from(existing.width.clamp(1, 16_384)).unwrap_or(1);
    let eh = if existing.dimension == 2 {
        1
    } else {
        existing.height.clamp(1, 16_384)
    };
    let (ed, el) = if existing.dimension == 4 {
        (u32::from(existing.depth_or_array_size).clamp(1, 2_048), 1)
    } else {
        (1, u32::from(existing.depth_or_array_size).clamp(1, 2_048))
    };
    let emax = ew.max(eh).max(ed);
    let emips = if existing.mip_levels == 0 {
        32 - emax.leading_zeros()
    } else {
        u32::from(existing.mip_levels).clamp(1, 32 - emax.leading_zeros())
    };
    existing.dimension == incoming.dimension
        && ew == width
        && eh == height
        && ed == depth
        && el == array_layers
        && emips == eff_mips
        && existing.format == incoming.format
        && existing.layout == incoming.layout
        && existing.sample_desc.count.max(1) == incoming.sample_desc.count.max(1)
}

#[derive(Default)]
pub(crate) struct PresentRetireState {
    epoch: u64,
    active_epochs: Vec<u64>,
    pending: Vec<(u64, vk::Semaphore, u64)>,
}

impl PresentRetireState {
    pub(crate) fn clear(&mut self) {
        self.pending.clear();
        self.active_epochs.clear();
    }

    pub(crate) fn begin_pin(&mut self) -> u64 {
        self.epoch = self.epoch.saturating_add(1);
        let pin_epoch = self.epoch;
        self.active_epochs.push(pin_epoch);
        pin_epoch
    }

    pub(crate) fn finish_pin(&mut self, pin_epoch: u64, timeline: vk::Semaphore, value: u64) {
        if let Some(pos) = self.active_epochs.iter().position(|&e| e == pin_epoch) {
            self.active_epochs.swap_remove(pos);
        }
        if timeline != vk::Semaphore::null() && value > 0 {
            self.pending.push((pin_epoch, timeline, value));
        }
    }

    pub(crate) fn abort_pin(&mut self, pin_epoch: u64) {
        if let Some(pos) = self.active_epochs.iter().position(|&e| e == pin_epoch) {
            self.active_epochs.swap_remove(pos);
        }
    }

    #[inline]
    pub(crate) fn capture_retire_epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn safe_retire_epoch<F: FnMut(vk::Semaphore) -> u64>(
        &mut self,
        mut query_counter: F,
    ) -> u64 {
        self.pending
            .retain(|&(_, sem, val)| query_counter(sem) < val);
        let min_active = self.active_epochs.iter().copied().min();
        let min_pending = self.pending.iter().map(|&(e, _, _)| e).min();
        match (min_active, min_pending) {
            (Some(a), Some(p)) => a.min(p).saturating_sub(1),
            (Some(a), None) => a.saturating_sub(1),
            (None, Some(p)) => p.saturating_sub(1),
            (None, None) => u64::MAX,
        }
    }
}

/// RAII pin guarding raw `VkImage`/`VkImageView` handles across `PresentBridge` composition
/// until the compose pass either submits its timeline signal or aborts cleanly.
pub(crate) struct PresentComposePin {
    submitter: Arc<LiveVulkanSubmitter>,
    pin_epoch: u64,
    finished: bool,
}

impl PresentComposePin {
    /// Atomically binds the submitted `PresentComposer` timeline signal and releases the pin.
    pub(crate) fn finish_with_timeline(mut self, timeline: vk::Semaphore, value: u64) {
        let mut st = self.submitter.present_retire.lock();
        if self.submitter.destroyed.load(Ordering::Acquire) {
            st.abort_pin(self.pin_epoch);
        } else {
            st.finish_pin(self.pin_epoch, timeline, value);
        }
        self.finished = true;
    }
}

impl Drop for PresentComposePin {
    fn drop(&mut self) {
        if !self.finished {
            self.submitter.present_retire.lock().abort_pin(self.pin_epoch);
        }
    }
}

pub(crate) struct InFlightBatch {
    pub(crate) cmd: vk::CommandBuffer,
    pub(crate) submit_seq: u64,
    /// `0` = still queued/held in scheduler; `u64::MAX` = abandoned; else GPU `QueueTicket::value`.
    pub(crate) dispatched_ticket: Arc<AtomicU64>,
    pub(crate) _scratch_batch: ScratchBatch,
    pub(crate) _recorded_list: Option<Arc<RecordedCommandList>>,
}

pub(crate) struct AbandonedBatch {
    pub(crate) _scratch_batch: ScratchBatch,
    pub(crate) _recorded_list: Option<Arc<RecordedCommandList>>,
}

pub(crate) struct QueueCommandPool {
    role: QueueRole,
    family_index: u32,
    pool: vk::CommandPool,
    pub(crate) free_cmds: Vec<vk::CommandBuffer>,
    pub(crate) in_flight: VecDeque<InFlightBatch>,
    abandoned_batches: Vec<AbandonedBatch>,
    pub(crate) recorder: ReplayRecorder,
    pub(crate) tail_ubo_ring: Option<TailUboRing>,
    pub(crate) layout_overlay: ImageLayoutOverlay,
}

impl QueueCommandPool {
    pub(crate) fn new(
        role: QueueRole,
        family_index: u32,
        layout: &UnifiedPipelineLayout,
        pipelines: &ReplayPipelines,
        separate_ds: bool,
    ) -> Result<Self, BridgeError> {
        let tail_ubo_ring = pipelines.create_tail_ubo_ring(Some(layout))?;
        Ok(Self {
            role,
            family_index,
            pool: vk::CommandPool::null(),
            free_cmds: Vec::new(),
            in_flight: VecDeque::new(),
            abandoned_batches: Vec::new(),
            recorder: ReplayRecorder::new(layout.tier()),
            tail_ubo_ring,
            layout_overlay: ImageLayoutOverlay::new(separate_ds),
        })
    }

    fn ensure_pool(&mut self, device: &VulkanDevice) -> Result<vk::CommandPool, BridgeError> {
        if self.pool != vk::CommandPool::null() {
            return Ok(self.pool);
        }
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(self.family_index);
        // SAFETY: `device` is valid and `self.family_index` is the queue family of `self.role`.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&ci, None)
                .map_err(|r| map_vk_err(&format!("vkCreateCommandPool({:?})", self.role), r))?
        };
        self.pool = pool;
        Ok(pool)
    }

    pub(crate) fn reclaim_retired(
        &mut self,
        scheduler: &SchedulerHandle,
    ) -> Result<usize, BridgeError> {
        let mut reclaimed = 0usize;
        while let Some(front) = self.in_flight.front() {
            let val = front.dispatched_ticket.load(Ordering::Acquire);
            if val == 0 {
                break;
            }
            if val == u64::MAX {
                if let Some(batch) = self.in_flight.pop_front() {
                    self.abandoned_batches.push(AbandonedBatch {
                        _scratch_batch: batch._scratch_batch,
                        _recorded_list: batch._recorded_list,
                    });
                }
                continue;
            }
            let ticket = QueueTicket::new(self.role, val);
            let done = scheduler.wait_ticket(ticket, Duration::ZERO)?;
            if !done {
                break;
            }
            if let Some(batch) = self.in_flight.pop_front() {
                self.free_cmds.push(batch.cmd);
                reclaimed += 1;
            }
        }
        if self.in_flight.is_empty()
            && let Some(ref mut ring) = self.tail_ubo_ring
        {
            ring.reset_epoch();
        }
        Ok(reclaimed)
    }

    pub(crate) fn oldest_in_flight_seq(&self) -> Option<u64> {
        self.in_flight.front().map(|b| b.submit_seq)
    }

    pub(crate) fn remove_unsubmitted_batch(&mut self, device: &VulkanDevice, submit_seq: u64) {
        if let Some(pos) = self.in_flight.iter().position(|b| b.submit_seq == submit_seq)
            && let Some(batch) = self.in_flight.remove(pos)
        {
            self.reset_and_return_unsubmitted(device, batch.cmd);
        }
    }

    pub(crate) fn acquire_cmd(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<vk::CommandBuffer, BridgeError> {
        let pool = self.ensure_pool(device)?;
        if let Some(cmd) = self.free_cmds.pop() {
            // SAFETY: `cmd` was reclaimed strictly after its `QueueTicket` retired on GPU.
            unsafe {
                device
                    .raw()
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|r| map_vk_err("vkResetCommandBuffer", r))?;
            }
            return Ok(cmd);
        }
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` is valid and owned exclusively by `self`.
        let cmds = unsafe {
            device
                .raw()
                .allocate_command_buffers(&alloc_ci)
                .map_err(|r| map_vk_err("vkAllocateCommandBuffers", r))?
        };
        Ok(cmds[0])
    }

    pub(crate) fn reset_and_return_unsubmitted(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
    ) {
        // SAFETY: `cmd` was never submitted to any queue and belongs to `self.pool`.
        let reset_ok = unsafe {
            device
                .raw()
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .is_ok()
        };
        if reset_ok {
            self.free_cmds.push(cmd);
        }
    }

    pub(crate) fn destroy(&mut self, device: &VulkanDevice) {
        self.in_flight.clear();
        self.abandoned_batches.clear();
        self.free_cmds.clear();
        self.layout_overlay.clear();
        self.tail_ubo_ring.take();
        if self.pool != vk::CommandPool::null() {
            // SAFETY: Caller has waited for GPU idle before destroying per-queue command pools.
            unsafe { device.raw().destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

impl LiveVulkanSubmitter {
    /// Returns the highest `submit_seq` guaranteed retired across all 5 queue pools (`u64::MAX`
    /// when all queues are completely idle), plus the current `global_submit_seq`.
    pub(crate) fn retire_seq_watermark(&self) -> (u64, u64) {
        let current = self.global_submit_seq.load(Ordering::Acquire);
        let mut oldest: Option<u64> = None;
        for slot in &self.queue_pools {
            let qpool = slot.lock();
            if let Some(seq) = qpool.oldest_in_flight_seq() {
                oldest = Some(oldest.map_or(seq, |cur| cur.min(seq)));
            }
        }
        let completed = oldest.map_or(current, |seq| seq.saturating_sub(1));
        (current, completed)
    }

    /// Pins active `PresentBridge` texture handles before `lookup_present_source` so concurrent
    /// `on_destroy_resource` + `reclaim_retired` cannot destroy an image/view mid-compose.
    pub(crate) fn begin_present_compose(self: &Arc<Self>) -> PresentComposePin {
        let pin_epoch = self.present_retire.lock().begin_pin();
        PresentComposePin {
            submitter: Arc::clone(self),
            pin_epoch,
            finished: false,
        }
    }

    /// Captures the retirement present-epoch barrier for a texture being retired now.
    pub(crate) fn capture_present_retire_epoch(&self) -> u64 {
        self.present_retire.lock().capture_retire_epoch()
    }

    /// Polls pending `PresentComposer` timeline semaphores (non-blocking O(1) GPU counter check)
    /// and returns the highest present epoch guaranteed safe to destroy.
    pub(crate) fn poll_present_retire_epoch(&self) -> u64 {
        let mut st = self.present_retire.lock();
        st.safe_retire_epoch(|sem| {
            // SAFETY: `sem` belongs to `ComposeRing` which outlives `LiveVulkanSubmitter`.
            unsafe { self.device.raw().get_semaphore_counter_value(sem) }.unwrap_or(0)
        })
    }

    /// Captures a GPU-side timeline semaphore wait point `(VkSemaphore, value)` strictly ordered
    /// after all preceding `Direct`, `AsyncCompute`, and `AsyncCopy` submissions without calling
    /// `scheduler.wait_idle()`.
    ///
    /// Allocates `chain_val` strictly under the `Direct` physical queue's `exec_lock` so timeline
    /// signal values are guaranteed monotonically increasing in exact submission order
    /// (`VUID-vkQueueSubmit2-value-03280`) and propagates any `vkQueueSubmit2` error.
    pub(crate) fn capture_direct_chain_wait(
        &self,
        timeout: Duration,
    ) -> Result<(vk::Semaphore, u64), BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost(
                "LiveVulkanSubmitter shut down".into(),
            ));
        }
        let _ = self.reclaim_retired();

        let chain_sem = *self.direct_chain_timeline.lock();
        if chain_sem == vk::Semaphore::null() {
            return Err(BridgeError::DeviceLost(
                "direct_chain_timeline already destroyed".into(),
            ));
        }

        let mut cross_waits = WaitSet::new();
        for role in [QueueRole::AsyncCompute, QueueRole::AsyncCopy] {
            let val = self.latest_dispatched[queue_role_index(role)].load(Ordering::Acquire);
            if val > 0 {
                cross_waits.add_all_commands(QueueTicket::new(role, val));
            }
        }

        let next_val = Arc::clone(&self.next_chain_val);
        let dev = Arc::clone(&self.device);
        let gate = Arc::clone(&self.submit_gate);
        let submit_result: Arc<Mutex<Option<Result<u64, vk::Result>>>> =
            Arc::new(Mutex::new(None));
        let res_cell = Arc::clone(&submit_result);

        let mut work = SubmitWork::new();
        work.extra_waits = cross_waits;
        work.on_dispatched = Some(Box::new(move |_ticket, _, _| {
            let _gate_guard = gate.enter_submit();
            let direct_q = &dev.queues().direct;
            let res = direct_q.with_exec_lock(|vk_q| {
                // Allocated strictly inside Direct `exec_lock` so timeline signal values are
                // monotonically increasing across concurrent callers (`VUID-vkQueueSubmit2-value-03280`).
                let val = next_val.fetch_add(1, Ordering::AcqRel);
                let signal_infos = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(chain_sem)
                    .value(val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                let submit_info =
                    vk::SubmitInfo2::default().signal_semaphore_infos(&signal_infos);
                // SAFETY: Runs on the `Direct` physical queue owner thread immediately after the
                // preceding `vkQueueSubmit2` under `SubmitGate -> exec_lock`; `chain_sem` remains
                // alive until `drain_and_destroy_pools()` waits device idle.
                unsafe {
                    dev.raw()
                        .queue_submit2(vk_q, &[submit_info], vk::Fence::null())
                }
                .map(|()| val)
            });
            *res_cell.lock() = Some(res);
        }));

        // SAFETY: `work` contains zero raw command buffers; `on_dispatched` stores `submit_result`
        // strictly before `receipt.wait_timeout` returns `Some(_)`.
        let receipt = unsafe { self.scheduler.submit(QueueRole::Direct, work)? };
        match receipt.wait_timeout(timeout)? {
            Some(_) => match submit_result.lock().take() {
                Some(Ok(val)) => Ok((chain_sem, val)),
                Some(Err(vk_err)) => Err(map_vk_err("vkQueueSubmit2(direct_chain)", vk_err)),
                None => Err(BridgeError::DeviceLost(
                    "direct chain signal callback did not execute".into(),
                )),
            },
            None => {
                let sched_stats = self.scheduler.stats().ok();
                tracing::warn!(
                    replayed_segments = self.total_replayed_segments(),
                    direct_latest = self.latest_dispatched[queue_role_index(QueueRole::Direct)]
                        .load(Ordering::Relaxed),
                    compute_latest = self.latest_dispatched[queue_role_index(QueueRole::AsyncCompute)]
                        .load(Ordering::Relaxed),
                    copy_latest = self.latest_dispatched[queue_role_index(QueueRole::AsyncCopy)]
                        .load(Ordering::Relaxed),
                    ?sched_stats,
                    "capture_direct_chain_wait timed out"
                );
                Err(BridgeError::InvalidArgument(
                    "direct queue dispatch timed out before PresentComposer".into(),
                ))
            }
        }
    }
}

impl CommandReplayHook for LiveVulkanSubmitter {
    fn submit_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError> {
        self.submit_recorded_list_on_lane(role, vk_scheduler::LogicalQueueId::DEFAULT, list, snapshot)
    }

    fn submit_recorded_list_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: vk_scheduler::LogicalQueueId,
        list: Arc<RecordedCommandList>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError> {
        self.enqueue_recorded_list_on_lane(
            role,
            logical_queue_id,
            list,
            WaitSet::new(),
            &[],
            snapshot,
        )
        .map_err(|err| {
            tracing::warn!(?role, ?logical_queue_id, error = %err, "LiveVulkanSubmitter::submit_recorded_list failed");
            match err {
                BridgeError::Scheduler(s) => s,
                BridgeError::DeviceLost(msg) => SchedulerError::device_lost(msg, None),
                other => SchedulerError::InvalidArgument(other.to_string()),
            }
        })
    }

    fn query_clock_calibration(&self) -> Option<(u64, u64)> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        self.device
            .query_calibrated_timestamps()
            .ok()
            .flatten()
            .map(|sample| (sample.gpu_timestamp, sample.host_timestamp))
    }
}

impl ResourceCreationHook for LiveVulkanSubmitter {
    fn on_create_resource(
        &self,
        id: ResourceId,
        desc: &D3d12ResourceDesc,
        _heap_properties: &D3d12HeapProperties,
        _heap_flags: u32,
        gpu_va: GpuVa,
        size_bytes: u64,
        _placed_on_heap: bool,
    ) -> Option<LiveResourceResult> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        if desc.dimension == 1 {
            // If this placed buffer lives on live `AddressSpace` XMem inside the sparse arena,
            // let the unified `LiveSparseBridge` back `gpu_va` directly without shadow duplication.
            if _placed_on_heap && self.is_live_sparse_xmem_va(gpu_va.0) {
                return None;
            }
            // Buffer resource: sub-allocate host-visible BDA buffer from `VulkanSubAllocator`.
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let buf = match OwnedBdaBuffer::new_suballocated(
                Arc::clone(&self.device),
                &self.suballoc,
                size_bytes.max(16),
                usage,
                required,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                true,
            ) {
                Ok(b) => b,
                Err(err) => {
                    tracing::warn!(
                        resource_id = id.0,
                        size_bytes,
                        error = %err,
                        "ResourceCreationHook failed to sub-allocate Vulkan buffer"
                    );
                    return None;
                }
            };
            let bda = buf.device_address();
            let mapped_ptr = buf.mapped_ptr().map(|p| p as usize);
            let shader_va = if _placed_on_heap && !gpu_va.is_null() {
                gpu_va.0
            } else {
                self.shader_va_for_bda(bda)
            };
            let binding = vk_replay::ReplayBufferBinding {
                buffer: buf.raw(),
                offset: 0,
                size: buf.size(),
                device_address: bda,
                guest_va: GpuVa(shader_va),
            };
            let prev = {
                let mut owned = self.owned_buffers.write();
                if self.destroyed.load(Ordering::Acquire) {
                    return None;
                }
                owned.insert(id, buf)
            };
            let seq = {
                let mut res = self.resources.write();
                res.insert_buffer(id, binding);
                self.global_submit_seq.load(Ordering::Acquire)
            };
            if let Some(prev) = prev {
                self.retired_buffers.lock().push_back((seq, prev));
            }
            return Some(LiveResourceResult {
                device_address: Some(shader_va),
                mapped_ptr,
            });
        }

        // Texture resource (1D / 2D / 3D): sub-allocate optimal Vulkan image + view.
        let tex = match OwnedGpuImage::from_d3d12_desc(
            Arc::clone(&self.device),
            &self.suballoc,
            desc,
        ) {
            Ok(t) => t,
            Err(err) => {
                tracing::debug!(
                    resource_id = id.0,
                    dimension = desc.dimension,
                    format = desc.format,
                    error = %err,
                    "ResourceCreationHook skipped unsupported texture format/dimension"
                );
                return None;
            }
        };
        let binding = tex.replay_binding();
        let view = tex.replay_view(id);
        let supports_transfer_dst = tex.supports_transfer_dst();
        let supports_sampled = tex.supports_sampled();
        let prev = {
            let mut owned = self.owned_textures.write();
            if self.destroyed.load(Ordering::Acquire) {
                return None;
            }
            owned.insert(id, tex)
        };
        let pe = self.capture_present_retire_epoch();
        let seq = {
            let mut res = self.resources.write();
            res.insert_image(id, binding, vk::ImageLayout::UNDEFINED);
            if let Some(view) = view {
                res.insert_view(view);
            }
            self.global_submit_seq.load(Ordering::Acquire)
        };
        if !gpu_va.is_null() {
            // Serialize with `ensure_placed_texture` (`placed_tex_lock` -> inner maps) so a
            // concurrent slot-70 placed SRV cannot overwrite this COM resource's VA mapping or
            // race with placed-entry retirement.
            let _placed_guard = self.placed_tex_lock.lock();
            let stale_placed = self.placed_textures.read().get(&gpu_va.0).copied();
            if let Some(stale) = stale_placed {
                self.retire_placed_texture_entry(gpu_va.0, stale);
            }
            self.texture_va_to_id.write().insert(gpu_va.0, id);
            self.cpu_tex_sync.register_texture(
                id,
                desc,
                gpu_va,
                binding.image,
                binding.aspects,
                binding.mip_levels,
                binding.array_layers,
                supports_transfer_dst,
                supports_sampled,
            );
        }
        if let Some(prev) = prev {
            self.retired_textures.lock().push_back((seq, pe, prev));
        }
        Some(LiveResourceResult::default())
    }

    fn on_destroy_resource(&self, id: ResourceId) {
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        self.texture_va_to_id.write().retain(|_, v| *v != id);
        self.cpu_tex_sync.unregister_texture(id);
        // Remove from `owned_*` BEFORE capturing `pe`, and purge from `ReplayResourceTable`
        // + snapshot `global_submit_seq` under the SAME `resources.write()` lock that
        // `enqueue_recorded_segment` holds across replay+bump so neither `PresentBridge` nor
        // any concurrent recorder can observe `id` after retirement snapshots.
        let buf = self.owned_buffers.write().remove(&id);
        let tex = self.owned_textures.write().remove(&id);
        let pe = self.capture_present_retire_epoch();
        let seq = {
            let mut res = self.resources.write();
            res.remove_resource(id);
            self.global_submit_seq.load(Ordering::Acquire)
        };
        if let Some(buf) = buf {
            self.retired_buffers.lock().push_back((seq, buf));
        }
        if let Some(tex) = tex {
            self.retired_textures.lock().push_back((seq, pe, tex));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn overlapping_present_composers_never_prematurely_reclaim_retired_texture() {
        let mut st = PresentRetireState::default();
        let sem1 = vk::Semaphore::from_raw(0x101);
        let sem2 = vk::Semaphore::from_raw(0x202);

        // Two overlapping PresentX composers both active before either submits.
        let pin1 = st.begin_pin();
        let pin2 = st.begin_pin();
        assert_eq!((pin1, pin2), (1, 2));

        // Texture owned by Composer 2 is retired while Composer 2 is still recording.
        let tex2_retire_epoch = st.capture_retire_epoch();
        assert_eq!(tex2_retire_epoch, 2);

        // Composer 1 submits and its GPU timeline retires BEFORE Composer 2 finishes.
        st.finish_pin(pin1, sem1, 1);
        let safe_while_c2_active = st.safe_retire_epoch(|s| if s == sem1 { 1 } else { 0 });
        assert!(
            tex2_retire_epoch > safe_while_c2_active,
            "tex2 (epoch {tex2_retire_epoch}) must stay pinned while Composer 2 is active (safe={safe_while_c2_active})"
        );

        // Composer 2 submits, still executing on GPU (counter=0 < val=1).
        st.finish_pin(pin2, sem2, 1);
        let safe_while_c2_gpu = st.safe_retire_epoch(|s| if s == sem1 { 1 } else { 0 });
        assert!(
            tex2_retire_epoch > safe_while_c2_gpu,
            "tex2 (epoch {tex2_retire_epoch}) must stay pinned while Composer 2 is in flight on GPU (safe={safe_while_c2_gpu})"
        );

        // Once Composer 2's timeline completes on GPU, tex2 becomes safe to reclaim.
        let safe_after_c2_done = st.safe_retire_epoch(|_| 1);
        assert!(tex2_retire_epoch <= safe_after_c2_done);

        // Aborted pin cleans up without leaking.
        let pin3 = st.begin_pin();
        let tex3_epoch = st.capture_retire_epoch();
        assert!(tex3_epoch > st.safe_retire_epoch(|_| 1));
        st.abort_pin(pin3);
        assert!(tex3_epoch <= st.safe_retire_epoch(|_| 1));
    }
}

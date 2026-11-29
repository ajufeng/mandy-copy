//! 64-bit `SetPredication` reduction (`predicate_reduce.comp` -> `VK_EXT_conditional_rendering`)
//! and predicated compute buffer copy (`predicated_copy.comp`).
//!
//! D3D12 predicates are **64-bit** (`u64`), whereas Vulkan `VkConditionalRenderingBeginInfoEXT`
//! reads a **32-bit** (`u32`) word. Before opening `vkCmdBeginConditionalRenderingEXT`,
//! [`PredicateEngine`] executes `predicate_reduce.comp` (strictly outside dynamic rendering) to
//! reduce `(lo, hi)` -> `u32((lo | hi) != 0)` into a per-batch scratch slot — correctly handling
//! zero low half + nonzero high half (`0x0000_0001_0000_0000`) and both `EqualZero` /
//! `NotEqualZero` comparison modes!
//!
//! Because Vulkan conditional rendering does not govern `vkCmdCopyBuffer` transfer commands,
//! [`PredicateEngine::record_predicated_copy`] dispatches `predicated_copy.comp` inside the
//! active conditional rendering scope so predicated copies are skipped cleanly on the GPU.

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{GpuVa, PredicationOp};

use crate::error::ReplayError;
use crate::gpu_alloc::{InternalComputePipeline, ScratchBatch, ScratchSlice, align_up, as_bytes};
use crate::resources::ReplayResourceTable;
use crate::shaders::{PREDICATED_COPY_SPIRV, PREDICATE_REDUCE_SPIRV};

#[derive(Clone, Copy)]
#[repr(C)]
struct PredicateReducePush {
    src: u64,
    dst: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct PredicatedCopyPush {
    src: u64,
    dst: u64,
    src_byte_offset: u32,
    dst_byte_offset: u32,
    byte_count: u32,
    word_count: u32,
}

/// Active captured conditional-rendering state on the current command buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivePredication {
    /// Reduced 32-bit predicate scratch slot (`0` or `1`).
    pub condition_slot: ScratchSlice,
    /// D3D12 comparison mode (`EqualZero` = skip if 0; `NotEqualZero` = skip if nonzero).
    pub op: PredicationOp,
    /// `true` while `vkCmdBeginConditionalRenderingEXT` is currently open on `cmd`.
    pub scope_open: bool,
}

/// 64-bit D3D12 predication engine + predicated compute buffer copier.
pub struct PredicateEngine {
    device: Arc<VulkanDevice>,
    conditional_ext: Option<ash::ext::conditional_rendering::Device>,
    reduce_pipeline: InternalComputePipeline,
    copy_pipeline: InternalComputePipeline,
    max_workgroup_count_x: u32,
}

impl PredicateEngine {
    /// Initializes the 64-bit predicate reducer, predicated buffer copier, and (when enabled)
    /// the `VK_EXT_conditional_rendering` extension function loader.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let conditional_ext = if device.caps().conditional_rendering {
            Some(ash::ext::conditional_rendering::Device::new(
                device.instance().raw(),
                device.raw(),
            ))
        } else {
            None
        };
        let reduce_pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            PREDICATE_REDUCE_SPIRV,
            std::mem::size_of::<PredicateReducePush>() as u32,
        )?;
        let copy_pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            PREDICATED_COPY_SPIRV,
            std::mem::size_of::<PredicatedCopyPush>() as u32,
        )?;
        let max_workgroup_count_x = crate::gpu_alloc::query_max_compute_workgroup_count(&device)[0];
        Ok(Self {
            device,
            conditional_ext,
            reduce_pipeline,
            copy_pipeline,
            max_workgroup_count_x,
        })
    }

    #[inline]
    pub fn supports_conditional_rendering(&self) -> bool {
        self.conditional_ext.is_some()
    }

    /// Captures and reduces the 64-bit predicate at `va` into a 32-bit scratch slot (`0` or `1`)
    /// using `predicate_reduce.comp`.
    ///
    /// **MUST be called strictly outside dynamic rendering AND outside any open conditional
    /// rendering scope** (because the reduction dispatch itself must execute unconditionally!).
    ///
    /// # Safety
    /// `cmd` must be recording outside dynamic rendering and outside conditional rendering.
    pub unsafe fn capture_predicate(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch_batch: &mut ScratchBatch,
        va: GpuVa,
        op: PredicationOp,
    ) -> Result<ActivePredication, ReplayError> {
        let src_bda = resources
            .resolve_bda(va)
            .ok_or(ReplayError::UnresolvableVa(va))?;
        let slot = scratch_batch.alloc(16, 16)?;
        let raw = self.device.raw();

        // Ensure any prior writes to `va` are visible before reading the 64-bit predicate.
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);

        let push = PredicateReducePush {
            src: src_bda,
            dst: slot.device_address,
        };

        let mut dst_stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        let mut dst_access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        if self.conditional_ext.is_some() {
            dst_stage |= vk::PipelineStageFlags2::CONDITIONAL_RENDERING_EXT;
            dst_access |= vk::AccessFlags2::CONDITIONAL_RENDERING_READ_EXT;
        }
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);

        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering and conditional rendering.
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
            self.reduce_pipeline.dispatch(cmd, as_bytes(&push), 1, 1, 1);
            raw.cmd_pipeline_barrier2(cmd, &post_dep);
        }

        Ok(ActivePredication {
            condition_slot: slot,
            op,
            scope_open: false,
        })
    }

    /// Opens `vkCmdBeginConditionalRenderingEXT` for `active` if not already open.
    ///
    /// D3D12 semantics:
    /// - `PredicationOp::EqualZero`: **skip** subsequent ops when value `== 0` -> execute when
    ///   reduced `u32 != 0` -> Vulkan `flags = empty()`.
    /// - `PredicationOp::NotEqualZero`: **skip** subsequent ops when value `!= 0` -> execute when
    ///   reduced `u32 == 0` -> Vulkan `flags = INVERTED`.
    ///
    /// # Safety
    /// `cmd` must be recording; conditional rendering must not already be active on `cmd`.
    pub unsafe fn begin_scope(&self, cmd: vk::CommandBuffer, active: &mut ActivePredication) {
        if active.scope_open {
            return;
        }
        let Some(ext) = &self.conditional_ext else {
            return;
        };
        let flags = match active.op {
            PredicationOp::EqualZero => vk::ConditionalRenderingFlagsEXT::empty(),
            PredicationOp::NotEqualZero => vk::ConditionalRenderingFlagsEXT::INVERTED,
        };
        let info = vk::ConditionalRenderingBeginInfoEXT::default()
            .buffer(active.condition_slot.buffer)
            .offset(active.condition_slot.offset)
            .flags(flags);
        // SAFETY: `condition_slot.buffer` has `CONDITIONAL_RENDERING_BIT_EXT`, `offset` is
        // 16-byte aligned (multiple of 4), and caller guarantees no nested scope is open.
        unsafe {
            (ext.fp().cmd_begin_conditional_rendering_ext)(cmd, &info);
        }
        active.scope_open = true;
    }

    /// Closes `vkCmdEndConditionalRenderingEXT` for `active` if currently open.
    ///
    /// # Safety
    /// `cmd` must be recording inside the matching conditional rendering scope.
    pub unsafe fn end_scope(&self, cmd: vk::CommandBuffer, active: &mut ActivePredication) {
        if !active.scope_open {
            return;
        }
        if let Some(ext) = &self.conditional_ext {
            // SAFETY: `active.scope_open == true` guarantees a matching begin call on `cmd`.
            unsafe {
                (ext.fp().cmd_end_conditional_rendering_ext)(cmd);
            }
        }
        active.scope_open = false;
    }

    /// Executes a byte-granular compute copy on resolved BDA addresses governed by the currently
    /// active conditional rendering scope.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering; `src_bda` and `dst_bda` must point
    /// to live GPU buffers of at least `size_bytes` bytes.
    pub unsafe fn record_predicated_copy_bda(
        &self,
        cmd: vk::CommandBuffer,
        scratch_batch: &mut ScratchBatch,
        dst_bda: u64,
        src_bda: u64,
        size_bytes: u64,
    ) -> Result<(), ReplayError> {
        if size_bytes == 0 || dst_bda == src_bda {
            return Ok(());
        }
        // If ranges overlap in BDA space, bounce through a scratch slice first so concurrent
        // compute threads never race on overlapping bytes.
        let overlaps = src_bda < dst_bda.saturating_add(size_bytes)
            && dst_bda < src_bda.saturating_add(size_bytes);
        if overlaps {
            // Allocate rounded up to 4 bytes so `predicated_copy.comp`'s dword store on the tail
            // byte of an unaligned `size_bytes` never writes past the bounce slice.
            let bounce = scratch_batch.alloc(align_up(size_bytes, 4).max(4), 16)?;
            // SAFETY: `bounce` is disjoint from both `src_bda` and `dst_bda`.
            unsafe {
                self.dispatch_copy_chunks(cmd, src_bda, bounce.device_address, size_bytes)?;
                self.dispatch_copy_chunks(cmd, bounce.device_address, dst_bda, size_bytes)?;
            }
        } else {
            // SAFETY: Non-overlapping BDA ranges; `cmd` is outside dynamic rendering.
            unsafe {
                self.dispatch_copy_chunks(cmd, src_bda, dst_bda, size_bytes)?;
            }
        }
        Ok(())
    }

    /// Executes a byte-granular compute copy governed by the currently active conditional
    /// rendering scope (since Vulkan conditional rendering does not skip `vkCmdCopyBuffer`).
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering (and may be inside conditional rendering).
    pub unsafe fn record_predicated_copy(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch_batch: &mut ScratchBatch,
        dst_va: GpuVa,
        src_va: GpuVa,
        size_bytes: u64,
    ) -> Result<(), ReplayError> {
        if size_bytes == 0 || dst_va == src_va {
            return Ok(());
        }
        let src_bda = resources
            .resolve_bda(src_va)
            .ok_or(ReplayError::UnresolvableVa(src_va))?;
        let dst_bda = resources
            .resolve_bda(dst_va)
            .ok_or(ReplayError::UnresolvableVa(dst_va))?;
        // SAFETY: Caller guarantees `cmd` is outside dynamic rendering and resolved BDAs are live.
        unsafe { self.record_predicated_copy_bda(cmd, scratch_batch, dst_bda, src_bda, size_bytes) }
    }

    unsafe fn dispatch_copy_chunks(
        &self,
        cmd: vk::CommandBuffer,
        src_bda: u64,
        dst_bda: u64,
        size_bytes: u64,
    ) -> Result<(), ReplayError> {
        let raw = self.device.raw();
        // Bound each chunk so `word_count.div_ceil(64) <= maxComputeWorkGroupCount[0]` even with
        // up to 3 bytes of `dst_byte_offset` padding.
        let max_bytes_by_limit = u64::from(self.max_workgroup_count_x)
            .saturating_mul(64)
            .saturating_mul(4)
            .saturating_sub(4)
            .max(4);
        let max_chunk: u64 = max_bytes_by_limit.min(8 * 1024 * 1024);
        let mut done = 0u64;
        while done < size_bytes {
            let chunk = (size_bytes - done).min(max_chunk);
            let s = src_bda + done;
            let d = dst_bda + done;
            let s_base = s & !3u64;
            let d_base = d & !3u64;
            let s_off = (s & 3u64) as u32;
            let d_off = (d & 3u64) as u32;
            let byte_count = chunk as u32;
            let word_count = (d_off + byte_count).div_ceil(4);
            let groups = word_count.div_ceil(64);

            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);

            let push = PredicatedCopyPush {
                src: s_base,
                dst: d_base,
                src_byte_offset: s_off,
                dst_byte_offset: d_off,
                byte_count,
                word_count,
            };

            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            let post_dep = vk::DependencyInfo::default().memory_barriers(&post);

            // SAFETY: `cmd` is recording outside dynamic rendering.
            unsafe {
                raw.cmd_pipeline_barrier2(cmd, &pre_dep);
                self.copy_pipeline.dispatch(cmd, as_bytes(&push), groups, 1, 1);
                raw.cmd_pipeline_barrier2(cmd, &post_dep);
            }
            done += chunk;
        }
        Ok(())
    }
}

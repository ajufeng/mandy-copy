//! In-stream Xbox `WriteValue32/64` (`Immediate`, `GpuTimestamp`, `QpcTimestamp`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;
use vk_backend::{QueueRole, VulkanDevice};
use vk_cmd_ir::{GpuVa, ValueSize, WriteValueFlags};

use crate::error::{ReplayError, VkResultCtx};
use crate::gpu_alloc::{InternalComputePipeline, OwnedBdaBuffer, as_bytes};
use crate::resources::ReplayResourceTable;
use crate::shaders::WRITE_VALUE_BDA_SPIRV;

const TIMESTAMP_POOL_CAPACITY: u32 = 1024;

/// Record of an in-stream `WriteValue32/64` emitted during segment replay (for CPU baseline
/// mirroring on timeline retirement and GPU-to-GPU relay tracking).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordedWriteValue {
    pub va: GpuVa,
    pub value: u64,
    pub size: ValueSize,
    pub flags: WriteValueFlags,
    /// Optional host-readback slot index for `WriteValueFlags::GpuTimestamp`.
    pub timestamp_slot: Option<u32>,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct WriteValuePush {
    dst: u64,
    lo: u32,
    hi: u32,
    is_u64: u32,
    reserved: u32,
}

/// Helper engine supporting BDA `WriteValue32/64` (`Immediate` compute fallback + `GpuTimestamp`
/// query pool & host readback ring).
pub struct WriteValueEngine {
    device: Arc<VulkanDevice>,
    bda_pipeline: InternalComputePipeline,
    timestamp_pool: vk::QueryPool,
    timestamp_readback: OwnedBdaBuffer,
    next_timestamp_slot: AtomicU32,
}

impl WriteValueEngine {
    /// Initializes the `WriteValue` compute BDA writer and timestamp query pool.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let bda_pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            WRITE_VALUE_BDA_SPIRV,
            std::mem::size_of::<WriteValuePush>() as u32,
        )?;
        let raw = device.raw();
        let qp_ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(TIMESTAMP_POOL_CAPACITY);
        // SAFETY: Timestamp query pools are core Vulkan 1.0.
        let timestamp_pool = unsafe {
            raw.create_query_pool(&qp_ci, None)
                .vk_ctx("vkCreateQueryPool(WriteValueTimestamp)")?
        };
        if device.caps().host_query_reset {
            // SAFETY: `hostQueryReset` is enabled on this device.
            unsafe { raw.reset_query_pool(timestamp_pool, 0, TIMESTAMP_POOL_CAPACITY) };
        }
        let timestamp_readback = match OwnedBdaBuffer::new(
            Arc::clone(&device),
            u64::from(TIMESTAMP_POOL_CAPACITY) * 8,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        ) {
            Ok(b) => b,
            Err(err) => {
                // SAFETY: Clean up `timestamp_pool` on error.
                unsafe { raw.destroy_query_pool(timestamp_pool, None) };
                return Err(err);
            }
        };
        Ok(Self {
            device,
            bda_pipeline,
            timestamp_pool,
            timestamp_readback,
            next_timestamp_slot: AtomicU32::new(0),
        })
    }

    /// Reads back the 64-bit GPU timestamp recorded into `slot` after GPU completion.
    pub fn read_timestamp_slot(&self, slot: u32) -> Result<u64, ReplayError> {
        let idx = slot % TIMESTAMP_POOL_CAPACITY;
        let bytes = self.timestamp_readback.read_bytes(u64::from(idx) * 8, 8)?;
        Ok(u64::from_le_bytes(bytes.try_into().unwrap_or([0u8; 8])))
    }

    /// Records an in-stream `WriteValue32/64` strictly outside dynamic rendering.
    ///
    /// Returns `(RecordedWriteValue, clobbered_compute_pipeline)`.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** any dynamic rendering instance.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_write_value(
        &self,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        resources: &ReplayResourceTable,
        va: GpuVa,
        value: u64,
        size: ValueSize,
        flags: WriteValueFlags,
    ) -> Result<(RecordedWriteValue, bool), ReplayError> {
        let raw = self.device.raw();
        let byte_len = match size {
            ValueSize::U32 => 4u64,
            ValueSize::U64 => 8u64,
        };

        match flags {
            WriteValueFlags::Immediate => {
                if !va.0.is_multiple_of(4) {
                    return Err(ReplayError::InvalidArgument(format!(
                        "WriteValue Immediate VA {va:?} must be 4-byte aligned"
                    )));
                }
                // Pre-write barrier: ensure earlier work targeting `va` completes before write.
                // Note: `vkCmdUpdateBuffer` executes in `VK_PIPELINE_STAGE_2_CLEAR_BIT` under sync2;
                // omit `COMPUTE_SHADER` on transfer-only queues (`VUID-09674`).
                let (pre_dst_stage, pre_dst_access) = match queue_role {
                    QueueRole::AsyncCopy | QueueRole::SparseBind => (
                        vk::PipelineStageFlags2::CLEAR,
                        vk::AccessFlags2::TRANSFER_WRITE,
                    ),
                    QueueRole::Direct | QueueRole::Present | QueueRole::AsyncCompute => (
                        vk::PipelineStageFlags2::CLEAR | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE,
                    ),
                };
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(pre_dst_stage)
                    .dst_access_mask(pre_dst_access)];
                let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);
                // SAFETY: `cmd` is recording outside dynamic rendering.
                unsafe { raw.cmd_pipeline_barrier2(cmd, &pre_dep) };

                let mut used_compute = false;
                if let Some((buf, off, _bda, avail)) = resources.resolve_va_bounded(va, byte_len)
                    && off.is_multiple_of(4)
                    && avail >= byte_len
                {
                    let bytes8 = value.to_le_bytes();
                    let payload = &bytes8[..byte_len as usize];
                    // SAFETY: `buf` is live, `off` is 4-byte aligned, `payload.len()` is 4 or 8.
                    unsafe { raw.cmd_update_buffer(cmd, buf, off, payload) };
                } else if resources.sparse_arena_contains(va)
                    && !resources.is_sparse_range_bound(va, byte_len)
                {
                    // Per Vulkan §19.4.2 (`sparseResidencyBuffer`), writes touching any unbound
                    // sparse page (including cross-page straddles) are discarded; skipping
                    // `vkCmdUpdateBuffer` honors that contract without triggering driver CP-DMA faults.
                    return Ok((
                        RecordedWriteValue {
                            va,
                            value,
                            size,
                            flags,
                            timestamp_slot: None,
                        },
                        false,
                    ));
                } else if matches!(queue_role, QueueRole::AsyncCopy | QueueRole::SparseBind) {
                    return Err(ReplayError::InvalidArgument(format!(
                        "WriteValue Immediate BDA compute fallback at {va:?} is unsupported on transfer-only queue {queue_role:?}"
                    )));
                } else if let Some(bda) = resources.resolve_bda(va) {
                    if !bda.is_multiple_of(4) {
                        return Err(ReplayError::InvalidArgument(format!(
                            "WriteValue Immediate resolved BDA {bda:#x} must be 4-byte aligned"
                        )));
                    }
                    let push = WriteValuePush {
                        dst: bda,
                        lo: value as u32,
                        hi: (value >> 32) as u32,
                        is_u64: u32::from(size == ValueSize::U64),
                        reserved: 0,
                    };
                    // SAFETY: `cmd` is recording outside dynamic rendering and `bda` is 4-byte aligned.
                    unsafe { self.bda_pipeline.dispatch(cmd, as_bytes(&push), 1, 1, 1) };
                    used_compute = true;
                } else {
                    // Host-only / non-sparse title memory VA (no GPU VkBuffer or BDA backing):
                    // `vk-scheduler`'s `GateEngine` still relays in-flight writes across queues
                    // and mirrors the immediate value into `AddressSpaceValueMemory` on retirement.
                    return Ok((
                        RecordedWriteValue {
                            va,
                            value,
                            size,
                            flags,
                            timestamp_slot: None,
                        },
                        false,
                    ));
                }

                // Post-write `sync2` barrier making the written value visible to all commands.
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(if used_compute {
                        vk::PipelineStageFlags2::COMPUTE_SHADER
                    } else {
                        vk::PipelineStageFlags2::CLEAR
                    })
                    .src_access_mask(if used_compute {
                        vk::AccessFlags2::SHADER_WRITE
                    } else {
                        vk::AccessFlags2::TRANSFER_WRITE
                    })
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    )];
                let post_dep = vk::DependencyInfo::default().memory_barriers(&post);
                // SAFETY: `cmd` is recording outside dynamic rendering.
                unsafe { raw.cmd_pipeline_barrier2(cmd, &post_dep) };

                Ok((
                    RecordedWriteValue {
                        va,
                        value,
                        size,
                        flags,
                        timestamp_slot: None,
                    },
                    used_compute,
                ))
            }
            WriteValueFlags::GpuTimestamp => {
                let raw_slot = self.next_timestamp_slot.fetch_add(1, Ordering::Relaxed);
                let wrapped = raw_slot >= TIMESTAMP_POOL_CAPACITY;
                let slot = raw_slot % TIMESTAMP_POOL_CAPACITY;
                if wrapped {
                    // Synchronize before reusing a readback ring slot in the same command buffer.
                    let wrap_barrier = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(
                            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                        )
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                    let wrap_dep = vk::DependencyInfo::default().memory_barriers(&wrap_barrier);
                    // SAFETY: `cmd` is recording outside dynamic rendering.
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &wrap_dep) };
                }
                // SAFETY: `cmd` is outside dynamic rendering and `slot < TIMESTAMP_POOL_CAPACITY`.
                unsafe {
                    raw.cmd_reset_query_pool(cmd, self.timestamp_pool, slot, 1);
                    raw.cmd_write_timestamp2(
                        cmd,
                        vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                        self.timestamp_pool,
                        slot,
                    );
                    // Copy 64-bit timestamp into host-visible readback ring.
                    raw.cmd_copy_query_pool_results(
                        cmd,
                        self.timestamp_pool,
                        slot,
                        1,
                        self.timestamp_readback.raw(),
                        u64::from(slot) * 8,
                        8,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    );
                }
                // Deliver timestamp into the target VA buffer when requested (`!va.is_null()`).
                if !va.is_null() {
                    if let Some((buf, off, _, avail)) = resources.resolve_va_bounded(va, byte_len)
                        && avail >= byte_len
                    {
                        let (q_flags, stride, align) = match size {
                            ValueSize::U64 => (
                                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                                8u64,
                                8u64,
                            ),
                            ValueSize::U32 => (vk::QueryResultFlags::WAIT, 4u64, 4u64),
                        };
                        let pre = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            )
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(
                                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                            )];
                        let post = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COPY)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .dst_access_mask(
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            )];
                        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);
                        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);
                        // SAFETY: `cmd` is outside dynamic rendering and target buffer range is in-bounds.
                        unsafe {
                            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
                            if off.is_multiple_of(align) {
                                raw.cmd_copy_query_pool_results(
                                    cmd,
                                    self.timestamp_pool,
                                    slot,
                                    1,
                                    buf,
                                    off,
                                    stride,
                                    q_flags,
                                );
                            } else {
                                // Offset is not natively aligned for `vkCmdCopyQueryPoolResults`
                                // (e.g. 4-byte aligned U64): copy from the host-visible readback ring.
                                let region = [vk::BufferCopy {
                                    src_offset: u64::from(slot) * 8,
                                    dst_offset: off,
                                    size: byte_len,
                                }];
                                raw.cmd_copy_buffer(
                                    cmd,
                                    self.timestamp_readback.raw(),
                                    buf,
                                    &region,
                                );
                            }
                            raw.cmd_pipeline_barrier2(cmd, &post_dep);
                        }
                    } else if resources.sparse_arena_contains(va)
                        && !resources.is_sparse_range_bound(va, byte_len)
                    {
                        // Unbound sparse page (or bound -> unbound page straddle): discard per §19.4.2.
                    } else if let Some((_, _, _, avail)) = resources.resolve_va_bounded(va, byte_len) {
                        return Err(ReplayError::InvalidArgument(format!(
                            "WriteValue GpuTimestamp VA {va:?} has only {avail} bytes, need {byte_len}"
                        )));
                    } else {
                        return Err(ReplayError::UnresolvableVa(va));
                    }
                }
                Ok((
                    RecordedWriteValue {
                        va,
                        value: 0,
                        size,
                        flags,
                        timestamp_slot: Some(slot),
                    },
                    false,
                ))
            }
            WriteValueFlags::QpcTimestamp => Ok((
                RecordedWriteValue {
                    va,
                    value: 0,
                    size,
                    flags,
                    timestamp_slot: None,
                },
                false,
            )),
        }
    }
}

impl Drop for WriteValueEngine {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: `self.timestamp_pool` belongs to `self.device`.
        unsafe {
            raw.destroy_query_pool(self.timestamp_pool, None);
        }
    }
}


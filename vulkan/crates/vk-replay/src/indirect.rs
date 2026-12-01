//! `ExecuteIndirect` + GPU Argument Clamping (`indirect_clamp.comp`, plan §3.6 #2).
//!
//! Supports `Draw`, `DrawIndexed`, `Dispatch`, `DispatchMesh`, `*Count` variants, and
//! `IndirectRootArg` overrides.
//!
//! Clamping runs **strictly outside dynamic rendering** with:
//! 1. A pre-pass `sync2` barrier (`ALL_COMMANDS MEMORY_WRITE -> COMPUTE SHADER_READ`) ensuring
//!    earlier GPU writes in the same command list are visible.
//! 2. Zero-filling the per-call stats + per-list work budget (`2^27` units) inside a
//!    timeline-recycled [`ScratchBatch`].
//! 3. Dispatching `indirect_clamp.comp` over `max_command_count` records.
//! 4. A post-pass `sync2` barrier (`COMPUTE SHADER_WRITE -> DRAW_INDIRECT INDIRECT_COMMAND_READ`)
//!    so the subsequent indirect draw/dispatch reads the clamped scratch buffer cleanly.
//!
//! Respects `LEONIDA_VK_INDIRECT_CLAMP=0` to bypass clamping (reading the application's raw
//! argument and count buffers directly).

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{ExecuteIndirectDesc, IndirectCommandKind};

use crate::error::ReplayError;
use crate::gpu_alloc::{InternalComputePipeline, ScratchBatch, ScratchSlice, as_bytes};
use crate::resources::ReplayResourceTable;
use crate::shaders::INDIRECT_CLAMP_SPIRV;

/// Environment variable disabling GPU indirect argument clamping when set to `"0"`.
pub const ENV_INDIRECT_CLAMP: &str = "LEONIDA_VK_INDIRECT_CLAMP";

/// Maximum work units per command list (`2^27`, matching `indirect_clamp.comp`).
pub const INDIRECT_LIST_BUDGET: u32 = 1u32 << 27;
/// Maximum vertices/indices per draw record before clamping (`2^24`).
pub const INDIRECT_MAX_VERTICES: u32 = 1u32 << 24;
/// Unfilled draw sentinel threshold (`2^23` vertices/indices -> zeroed free).
pub const INDIRECT_UNFILLED_DRAW: u32 = 1u32 << 23;
/// Maximum `vertex_count * instance_count` per draw record (`2^26`).
pub const INDIRECT_MAX_VERTEX_INSTANCES: u32 = 1u32 << 26;
/// Maximum groups per dispatch or mesh dispatch (`2^20`).
pub const INDIRECT_MAX_GROUPS: u32 = 1u32 << 20;

/// Returns `true` when GPU indirect argument clamping is enabled (default `true`; disabled only
/// when `LEONIDA_VK_INDIRECT_CLAMP=0`).
pub fn indirect_clamp_enabled() -> bool {
    std::env::var(ENV_INDIRECT_CLAMP)
        .ok()
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Compact output record byte size for each [`IndirectCommandKind`].
#[inline]
pub const fn indirect_record_bytes(kind: IndirectCommandKind) -> u32 {
    match kind {
        IndirectCommandKind::Draw => 16,        // 4 u32s
        IndirectCommandKind::DrawIndexed => 20, // 5 u32s
        IndirectCommandKind::Dispatch | IndirectCommandKind::DispatchMesh => 12, // 3 u32s
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct IndirectClampPush {
    arguments: u64,
    count: u64,
    records_out: u64,
    count_out: u64,
    stats: u64,
    list_budget: u64,
    kind: u32,
    stride_words: u32,
    records: u32,
    first_record: u32,
    max_records: u32,
    flags: u32,
    max_x: u32,
    max_y: u32,
    max_z: u32,
    reserved: u32,
}

const _: () = {
    assert!(std::mem::size_of::<IndirectClampPush>() == 88);
};

/// Prepared indirect execution target (either clamped scratch slices or raw application buffers).
#[derive(Clone, Copy, Debug)]
pub struct PreparedIndirect {
    pub kind: IndirectCommandKind,
    pub arg_buffer: vk::Buffer,
    pub arg_offset: u64,
    pub arg_stride: u32,
    pub max_command_count: u32,
    pub count_buffer: Option<(vk::Buffer, u64)>,
    /// Device-local 64-byte counter slot written by `indirect_clamp.comp` (if clamped).
    pub stats_slice: Option<ScratchSlice>,
    /// `true` if `indirect_clamp.comp` was dispatched (clobbered compute pipeline state).
    pub clamped: bool,
}

/// Maximum per-call clamped output buffer allocation (`64 MiB`).
const MAX_INDIRECT_CLAMP_BYTES: u64 = 64 * 1024 * 1024;

/// GPU indirect-argument clamping and dispatch engine.
pub struct IndirectClampEngine {
    device: Arc<VulkanDevice>,
    pipeline: InternalComputePipeline,
    max_workgroup_count: [u32; 3],
    max_mesh_workgroup_count: [u32; 3],
    clamp_enabled: bool,
}

impl IndirectClampEngine {
    /// Initializes the `indirect_clamp.comp` compute pipeline and queries device dispatch limits
    /// (including `VkPhysicalDeviceMeshShaderPropertiesEXT` when `VK_EXT_mesh_shader` is active).
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            INDIRECT_CLAMP_SPIRV,
            std::mem::size_of::<IndirectClampPush>() as u32,
        )?;
        let max_workgroup_count = crate::gpu_alloc::query_max_compute_workgroup_count(&device);
        let max_mesh_workgroup_count = if device.caps().mesh_shader {
            let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut mesh_props);
            // SAFETY: `VK_EXT_mesh_shader` is enabled on `device`, so chaining
            // `PhysicalDeviceMeshShaderPropertiesEXT` into `get_physical_device_properties2` is valid.
            unsafe {
                device
                    .instance()
                    .raw()
                    .get_physical_device_properties2(device.physical_device(), &mut props2);
            }
            let mesh_lim = mesh_props.max_mesh_work_group_count;
            let task_lim = mesh_props.max_task_work_group_count;
            let clamp_dim = |m: u32, t: u32, fallback: u32| -> u32 {
                let eff_m = if m > 0 { m } else { fallback };
                if device.caps().task_shader && t > 0 {
                    eff_m.min(t).max(1)
                } else {
                    eff_m.max(1)
                }
            };
            [
                clamp_dim(mesh_lim[0], task_lim[0], max_workgroup_count[0]),
                clamp_dim(mesh_lim[1], task_lim[1], max_workgroup_count[1]),
                clamp_dim(mesh_lim[2], task_lim[2], max_workgroup_count[2]),
            ]
        } else {
            max_workgroup_count
        };
        Ok(Self {
            device,
            pipeline,
            max_workgroup_count,
            max_mesh_workgroup_count,
            clamp_enabled: indirect_clamp_enabled(),
        })
    }

    #[inline]
    pub fn is_clamp_enabled(&self) -> bool {
        self.clamp_enabled
    }

    /// Overrides the clamp enable toggle (primarily for tests comparing clamped vs unclamped).
    #[inline]
    pub fn set_clamp_enabled(&mut self, enabled: bool) {
        self.clamp_enabled = enabled;
    }

    /// Runs the `indirect_clamp.comp` pre-pass **strictly outside dynamic rendering** (or resolves
    /// raw buffers when clamping is disabled), returning a [`PreparedIndirect`] ready to emit.
    ///
    /// `list_budget_slot` is lazily allocated once per recorded command list from `scratch_batch`
    /// and shared across all `ExecuteIndirect` calls in that list to bound cumulative work to `2^27`.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** any dynamic rendering instance and outside any
    /// conditional rendering scope (clamping must run unconditionally).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_and_clamp(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch_batch: &mut ScratchBatch,
        list_budget_slot: &mut Option<ScratchSlice>,
        desc: &ExecuteIndirectDesc,
    ) -> Result<PreparedIndirect, ReplayError> {
        let record_bytes = indirect_record_bytes(desc.kind);
        let eff_stride = desc.arg_stride_bytes.max(record_bytes);
        if !eff_stride.is_multiple_of(4) {
            return Err(ReplayError::InvalidArgument(format!(
                "ExecuteIndirect arg_stride_bytes ({eff_stride}) must be a multiple of 4"
            )));
        }

        let arg_va = vk_cmd_ir::GpuVa(
            desc.arg_buffer_va
                .0
                .saturating_add(u64::from(desc.draw_arg_offset_bytes)),
        );
        let max_arg_bytes = u64::from(eff_stride)
            .saturating_mul(u64::from(desc.max_command_count.max(1)));
        let (raw_buf, raw_off, raw_bda, _) = resources
            .resolve_va_bounded(arg_va, max_arg_bytes)
            .ok_or(ReplayError::UnresolvableVa(arg_va))?;

        let raw_count = match desc.count_buffer_va {
            Some(cva) if !cva.is_null() => {
                let (cb, co, cbda, _) = resources
                    .resolve_va_bounded(cva, 4)
                    .ok_or(ReplayError::UnresolvableVa(cva))?;
                Some((cb, co, cbda))
            }
            _ => None,
        };

        if !self.clamp_enabled || desc.max_command_count == 0 {
            return Ok(PreparedIndirect {
                kind: desc.kind,
                arg_buffer: raw_buf,
                arg_offset: raw_off,
                arg_stride: eff_stride,
                max_command_count: desc.max_command_count,
                count_buffer: raw_count.map(|(b, o, _)| (b, o)),
                stats_slice: None,
                clamped: false,
            });
        }

        let out_bytes = u64::from(desc.max_command_count).saturating_mul(u64::from(record_bytes));
        if out_bytes > MAX_INDIRECT_CLAMP_BYTES {
            return Err(ReplayError::InvalidArgument(format!(
                "ExecuteIndirect max_command_count ({}) exceeds {} MiB clamp scratch cap",
                desc.max_command_count,
                MAX_INDIRECT_CLAMP_BYTES / (1024 * 1024)
            )));
        }

        let raw = self.device.raw();

        // Lazily allocate and zero-initialize the per-list budget atomic counter (`u32`).
        let budget_slice = if let Some(existing) = *list_budget_slot {
            existing
        } else {
            let s = scratch_batch.alloc(16, 16)?;
            // SAFETY: `cmd` is outside dynamic rendering and `s.offset`/`16` are 4-byte aligned.
            unsafe { raw.cmd_fill_buffer(cmd, s.buffer, s.offset, 16, 0) };
            *list_budget_slot = Some(s);
            s
        };

        let records_out = scratch_batch.alloc(out_bytes.max(16), 16)?;
        let count_out = if raw_count.is_some() {
            Some(scratch_batch.alloc(16, 16)?)
        } else {
            None
        };
        let stats_slice = scratch_batch.alloc(64, 16)?;

        // Zero stats slot (and count_out when counted) before dispatch.
        // SAFETY: `cmd` is recording outside dynamic rendering.
        unsafe {
            raw.cmd_fill_buffer(cmd, stats_slice.buffer, stats_slice.offset, 64, 0);
            if let Some(co) = count_out {
                raw.cmd_fill_buffer(cmd, co.buffer, co.offset, 16, 0);
            }
        }

        // Pre-pass barrier: order both prior GPU writes to app indirect buffers AND our fill clears
        // before `indirect_clamp.comp` reads/writes them.
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);

        let kind_u32 = match desc.kind {
            IndirectCommandKind::Draw => 0u32,
            IndirectCommandKind::DrawIndexed => 1u32,
            IndirectCommandKind::Dispatch => 2u32,
            IndirectCommandKind::DispatchMesh => 3u32,
        };
        let [clamp_max_x, clamp_max_y, clamp_max_z] =
            if desc.kind == IndirectCommandKind::DispatchMesh {
                self.max_mesh_workgroup_count
            } else {
                self.max_workgroup_count
            };
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::ALL_TRANSFER,
            )
            .dst_access_mask(
                vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::TRANSFER_READ,
            )];
        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);

        let max_chunk_records = (u64::from(self.max_workgroup_count[0]) * 64)
            .min(u64::from(u32::MAX))
            .max(64) as u32;
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
            let mut done = 0u32;
            while done < desc.max_command_count {
                let chunk = (desc.max_command_count - done).min(max_chunk_records);
                let push = IndirectClampPush {
                    arguments: raw_bda.saturating_add(u64::from(done) * u64::from(eff_stride)),
                    count: raw_count.map(|(_, _, bda)| bda).unwrap_or(0),
                    records_out: records_out
                        .device_address
                        .saturating_add(u64::from(done) * u64::from(record_bytes)),
                    count_out: count_out.map(|s| s.device_address).unwrap_or(0),
                    stats: stats_slice.device_address,
                    list_budget: budget_slice.device_address,
                    kind: kind_u32,
                    stride_words: eff_stride / 4,
                    records: chunk,
                    first_record: done,
                    max_records: desc.max_command_count,
                    flags: u32::from(raw_count.is_some()),
                    max_x: clamp_max_x,
                    max_y: clamp_max_y,
                    max_z: clamp_max_z,
                    reserved: 0,
                };
                self.pipeline
                    .dispatch(cmd, as_bytes(&push), chunk.div_ceil(64), 1, 1);
                done += chunk;
            }
            raw.cmd_pipeline_barrier2(cmd, &post_dep);
        }

        Ok(PreparedIndirect {
            kind: desc.kind,
            arg_buffer: records_out.buffer,
            arg_offset: records_out.offset,
            arg_stride: record_bytes,
            max_command_count: desc.max_command_count,
            count_buffer: count_out.map(|s| (s.buffer, s.offset)),
            stats_slice: Some(stats_slice),
            clamped: true,
        })
    }

    /// Emits the Vulkan indirect draw/dispatch command corresponding to `prepared`.
    ///
    /// - For `Draw` / `DrawIndexed` / `DispatchMesh`, `cmd` MUST be inside an active dynamic
    ///   rendering scope (`LOAD_OP_LOAD` resumed after `prepare_and_clamp`).
    /// - For `Dispatch`, `cmd` MUST be outside any dynamic rendering scope.
    ///
    /// # Safety
    /// Caller must uphold the render-pass scope requirement for `prepared.kind`.
    pub unsafe fn emit_indirect(
        &self,
        cmd: vk::CommandBuffer,
        prepared: &PreparedIndirect,
    ) -> Result<(), ReplayError> {
        if prepared.max_command_count == 0 {
            return Ok(());
        }
        let raw = self.device.raw();
        let caps = self.device.caps();

        match prepared.kind {
            IndirectCommandKind::Draw => {
                if let Some((cb, co)) = prepared.count_buffer
                    && caps.draw_indirect_count
                {
                    // SAFETY: `cmd` is inside dynamic rendering; `draw_indirect_count` is enabled.
                    unsafe {
                        raw.cmd_draw_indirect_count(
                            cmd,
                            prepared.arg_buffer,
                            prepared.arg_offset,
                            cb,
                            co,
                            prepared.max_command_count,
                            prepared.arg_stride,
                        );
                    }
                } else if prepared.max_command_count > 1 && !caps.multi_draw_indirect {
                    // `VUID-vkCmdDrawIndirect-drawCount-02718`: emit 1 draw per slot without `multiDrawIndirect`.
                    for i in 0..prepared.max_command_count {
                        let off = prepared.arg_offset + u64::from(i) * u64::from(prepared.arg_stride);
                        // SAFETY: `cmd` is inside dynamic rendering and `off` is 4-byte aligned.
                        unsafe {
                            raw.cmd_draw_indirect(cmd, prepared.arg_buffer, off, 1, prepared.arg_stride);
                        }
                    }
                } else {
                    // SAFETY: `cmd` is inside dynamic rendering.
                    unsafe {
                        raw.cmd_draw_indirect(
                            cmd,
                            prepared.arg_buffer,
                            prepared.arg_offset,
                            prepared.max_command_count,
                            prepared.arg_stride,
                        );
                    }
                }
            }
            IndirectCommandKind::DrawIndexed => {
                if let Some((cb, co)) = prepared.count_buffer
                    && caps.draw_indirect_count
                {
                    // SAFETY: `cmd` is inside dynamic rendering; `draw_indirect_count` is enabled.
                    unsafe {
                        raw.cmd_draw_indexed_indirect_count(
                            cmd,
                            prepared.arg_buffer,
                            prepared.arg_offset,
                            cb,
                            co,
                            prepared.max_command_count,
                            prepared.arg_stride,
                        );
                    }
                } else if prepared.max_command_count > 1 && !caps.multi_draw_indirect {
                    // `VUID-vkCmdDrawIndexedIndirect-drawCount-02718`: single-draw loop fallback.
                    for i in 0..prepared.max_command_count {
                        let off = prepared.arg_offset + u64::from(i) * u64::from(prepared.arg_stride);
                        // SAFETY: `cmd` is inside dynamic rendering and `off` is 4-byte aligned.
                        unsafe {
                            raw.cmd_draw_indexed_indirect(
                                cmd,
                                prepared.arg_buffer,
                                off,
                                1,
                                prepared.arg_stride,
                            );
                        }
                    }
                } else {
                    // SAFETY: `cmd` is inside dynamic rendering.
                    unsafe {
                        raw.cmd_draw_indexed_indirect(
                            cmd,
                            prepared.arg_buffer,
                            prepared.arg_offset,
                            prepared.max_command_count,
                            prepared.arg_stride,
                        );
                    }
                }
            }
            IndirectCommandKind::Dispatch => {
                // Vulkan has no multi-dispatch indirect; emit one dispatch per slot up to
                // `max_command_count` (clamped slots past `count` are zeroed `(0,0,0)`!).
                for i in 0..prepared.max_command_count {
                    let off = prepared.arg_offset + u64::from(i) * u64::from(prepared.arg_stride);
                    // SAFETY: `cmd` is outside dynamic rendering and `off` is 4-byte aligned.
                    unsafe { raw.cmd_dispatch_indirect(cmd, prepared.arg_buffer, off) };
                }
            }
            IndirectCommandKind::DispatchMesh => {
                let Some(mesh_ext) = self.device.extensions().mesh_shader.as_ref() else {
                    return Err(ReplayError::UnsupportedFeature(
                        "ExecuteIndirect(DispatchMesh) requires VK_EXT_mesh_shader".into(),
                    ));
                };
                if let Some((cb, co)) = prepared.count_buffer
                    && caps.draw_indirect_count
                {
                    // SAFETY: `cmd` is inside dynamic rendering and `VK_EXT_mesh_shader` is active.
                    unsafe {
                        mesh_ext.cmd_draw_mesh_tasks_indirect_count(
                            cmd,
                            prepared.arg_buffer,
                            prepared.arg_offset,
                            cb,
                            co,
                            prepared.max_command_count,
                            prepared.arg_stride,
                        );
                    }
                } else if prepared.max_command_count > 1 && !caps.multi_draw_indirect {
                    for i in 0..prepared.max_command_count {
                        let off = prepared.arg_offset + u64::from(i) * u64::from(prepared.arg_stride);
                        // SAFETY: `cmd` is inside dynamic rendering and `VK_EXT_mesh_shader` is active.
                        unsafe {
                            mesh_ext.cmd_draw_mesh_tasks_indirect(
                                cmd,
                                prepared.arg_buffer,
                                off,
                                1,
                                prepared.arg_stride,
                            );
                        }
                    }
                } else {
                    // SAFETY: `cmd` is inside dynamic rendering and `VK_EXT_mesh_shader` is active.
                    unsafe {
                        mesh_ext.cmd_draw_mesh_tasks_indirect(
                            cmd,
                            prepared.arg_buffer,
                            prepared.arg_offset,
                            prepared.max_command_count,
                            prepared.arg_stride,
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

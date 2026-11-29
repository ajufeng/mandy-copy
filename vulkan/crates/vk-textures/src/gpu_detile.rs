//! Pure-BDA GPU Async-Compute Xbox texture detiling (`SW_4KB_S`, `SW_64KB_S`, `SW_64KB_D`,
//! plus `Linear`, `Sw256B*`, `Sw4KbD`, thin 1D/2D/array and thick 3D) via SPIR-V 1.5 compute
//! shader with zero descriptor sets and `synchronization2` barriers.

use std::ffi::c_void;
use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;

use crate::error::{TextureError, VkResultCtx};
use crate::gpu_detile_spv::{
    GPU_DETILE_PUSH_CONSTANT_BYTES, GPU_DETILE_SPIRV, GPU_DETILE_WORKGROUP_SIZE_X,
};
use crate::layout::{SurfaceDimension, SurfaceLayout, SwizzleMode};

pub use crate::gpu_detile_helper::{
    BdaStagingBuffer, GpuDetileHelper, upload_tiled_subresource_gpu,
    upload_tiled_subresource_gpu_from_bda,
};

/// Subresource coordinates `(mip, array_layer)` for GPU texture detiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuDetileSubresource {
    /// Mip level index (`0..layout.desc.mip_levels`).
    pub mip: u32,
    /// Array layer index (`0` for 3D textures; `0..layout.slices` for 1D/2D).
    pub array_layer: u32,
}

impl GpuDetileSubresource {
    /// Creates a new [`GpuDetileSubresource`].
    #[inline]
    pub const fn new(mip: u32, array_layer: u32) -> Self {
        Self { mip, array_layer }
    }
}

/// Exact 112-byte push-constant layout consumed by [`GPU_DETILE_SPIRV`].
///
/// Matches the `std430` `PushConstants` block byte-for-byte with zero implicit padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetilePushConstants {
    /// Guest tiled surface BDA (must be 4-byte aligned).
    pub src_bda: u64,
    /// Linear output buffer BDA (must be 4-byte aligned).
    pub dst_bda: u64,
    /// Valid byte length of the source tiled buffer (full or smallest-first prefix).
    pub src_size_bytes: u64,
    /// Valid byte length of the linear destination buffer (4-byte aligned).
    pub dst_size_bytes: u64,
    /// Byte offset of this mip within a slice (`m.slice_offset`, `0` for tail mips).
    pub mip_offset: u64,
    /// Byte stride of one slice's full mip chain (`layout.slice_bytes`).
    pub slice_stride: u64,
    /// Active mip width in elements (texels or compressed blocks).
    pub width: u32,
    /// Active mip height in elements.
    pub height: u32,
    /// Active depth slices to detile (`1` for 1D/2D, `m.depth` for 3D).
    pub depth: u32,
    /// Bytes per element (`1`, `2`, `4`, `8`, or `16`).
    pub element_bytes: u32,
    /// GFX10 `ADDR_SW_*` numeric swizzle mode code.
    pub swizzle_mode: u32,
    /// Packed flags: bit `0` = `thick` (3D thick tiling), bits `8..16` = `block_log2`.
    pub flags: u32,
    /// Padded pitch in tile blocks (`m.pitch / block_w`) for tiled modes, or `m.pitch` for `Linear`.
    pub tiled_pitch_blocks: u32,
    /// Tile block width in elements (`block_extent[0]`).
    pub block_w: u32,
    /// Tile block height in elements (`block_extent[1]`).
    pub block_h: u32,
    /// Tile block depth in elements (`block_extent[2]`).
    pub block_d: u32,
    /// Mip-tail X origin in elements (`0` for non-tail mips).
    pub tail_origin_x: u32,
    /// Mip-tail Y origin in elements (`0` for non-tail mips).
    pub tail_origin_y: u32,
    /// Base array layer slice (`array_layer` for 1D/2D, `0` for 3D).
    pub base_slice: u32,
    /// Starting work-item offset for `limits.maxComputeWorkGroupCount` chunking.
    pub item_offset: u32,
    /// Number of work items processed by this dispatch chunk.
    pub item_count: u32,
    /// Reserved alignment padding (always `0`).
    pub _pad: u32,
}

const _: () = assert!(
    std::mem::size_of::<GpuDetilePushConstants>() == GPU_DETILE_PUSH_CONSTANT_BYTES as usize
);

/// Validated GPU detile dispatch parameters derived from a [`SurfaceLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetileParams {
    /// Base push-constant payload (`item_offset` and `item_count` are updated per chunk).
    pub push_constants: GpuDetilePushConstants,
    /// Total compute work items across all dispatch chunks.
    pub total_items: u32,
    /// Exact tightly-packed linear byte length (`width * height * depth * element_bytes`).
    pub linear_bytes: u64,
}

impl GpuDetileParams {
    /// Returns the minimum 4-byte-aligned linear destination buffer size required for GPU detiling
    /// of `mip` (`linear_total_bytes` rounded up to a multiple of 4 bytes for 32-bit BDA stores).
    pub fn required_dst_bytes(layout: &SurfaceLayout, mip: u32) -> Result<u64, TextureError> {
        let m = layout
            .mips
            .get(mip as usize)
            .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
        let linear = m.linear_total_bytes(layout.desc.element_bytes) as u64;
        linear
            .checked_next_multiple_of(4)
            .ok_or_else(|| TextureError::InvalidLayout("aligned destination size overflow".into()))
    }

    /// Validates swizzle mode, element width, subresource bounds, and source buffer length
    /// without allocating GPU resources, returning `(linear_bytes, required_dst_bytes)`.
    pub(crate) fn validate_subresource_input(
        layout: &SurfaceLayout,
        subresource: GpuDetileSubresource,
        src_size_bytes: u64,
    ) -> Result<(u64, u64), TextureError> {
        let swizzle = layout.desc.swizzle;
        let bpe = layout.desc.element_bytes;
        if !layout.is_addressable()
            || layout.desc.samples != 1
            || !matches!(bpe, 1 | 2 | 4 | 8 | 16)
        {
            return Err(TextureError::UnsupportedSwizzle(swizzle));
        }

        let m = layout.mips.get(subresource.mip as usize).ok_or_else(|| {
            TextureError::InvalidSubresource(format!("mip {} out of range", subresource.mip))
        })?;

        let depth = if layout.desc.dimension == SurfaceDimension::Tex3d {
            if subresource.array_layer != 0 {
                return Err(TextureError::InvalidSubresource(
                    "3D textures only have array_layer == 0".into(),
                ));
            }
            m.depth
        } else {
            if subresource.array_layer >= layout.slices {
                return Err(TextureError::InvalidSubresource(format!(
                    "array_layer {} >= {}",
                    subresource.array_layer, layout.slices
                )));
            }
            1u32
        };

        let required_src = layout.bytes_from(subresource.mip);
        if src_size_bytes < required_src {
            return Err(TextureError::BufferTooSmall {
                required: required_src as usize,
                actual: src_size_bytes as usize,
            });
        }

        let total_elems = u64::from(m.width)
            .checked_mul(u64::from(m.height))
            .and_then(|v| v.checked_mul(u64::from(depth)))
            .ok_or_else(|| TextureError::InvalidLayout("element count overflow".into()))?;
        if total_elems > u64::from(u32::MAX) - 4 {
            return Err(TextureError::InvalidLayout(format!(
                "subresource element count {total_elems} exceeds GPU detile u32 index limit"
            )));
        }

        let linear_bytes = total_elems
            .checked_mul(u64::from(bpe))
            .ok_or_else(|| TextureError::InvalidLayout("linear byte size overflow".into()))?;
        let required_dst = linear_bytes
            .checked_next_multiple_of(4)
            .ok_or_else(|| TextureError::InvalidLayout("aligned destination size overflow".into()))?;
        Ok((linear_bytes, required_dst))
    }

    /// Computes validated GPU detile parameters for `subresource` of `layout`.
    ///
    /// Returns:
    /// - [`TextureError::UnsupportedSwizzle`] for XOR modes (`Sw64KbRX`, `Sw64KbZX`, `OtherXor`),
    ///   MSAA surfaces (`samples != 1`), or unsupported element byte widths outside
    ///   `{1, 2, 4, 8, 16}`.
    /// - [`TextureError::InvalidSubresource`] for out-of-range `mip` or `array_layer`.
    /// - [`TextureError::InvalidLayout`] for null or non-4-byte-aligned BDA addresses.
    /// - [`TextureError::BufferTooSmall`] if `src_size_bytes < layout.bytes_from(mip)` or
    ///   `dst_size_bytes < Self::required_dst_bytes(layout, mip)`.
    pub fn from_subresource(
        layout: &SurfaceLayout,
        subresource: GpuDetileSubresource,
        src_bda: u64,
        src_size_bytes: u64,
        dst_bda: u64,
        dst_size_bytes: u64,
    ) -> Result<Self, TextureError> {
        let (linear_bytes, required_dst) =
            Self::validate_subresource_input(layout, subresource, src_size_bytes)?;

        if src_bda == 0 || (src_bda & 3) != 0 {
            return Err(TextureError::InvalidLayout(format!(
                "src_bda {src_bda:#x} must be non-zero and 4-byte aligned"
            )));
        }
        if dst_bda == 0 || (dst_bda & 3) != 0 {
            return Err(TextureError::InvalidLayout(format!(
                "dst_bda {dst_bda:#x} must be non-zero and 4-byte aligned"
            )));
        }
        if dst_size_bytes < required_dst {
            return Err(TextureError::BufferTooSmall {
                required: required_dst as usize,
                actual: dst_size_bytes as usize,
            });
        }

        let swizzle = layout.desc.swizzle;
        let bpe = layout.desc.element_bytes;
        let m = layout.mips[subresource.mip as usize];
        let (base_slice, depth) = if layout.desc.dimension == SurfaceDimension::Tex3d {
            (0u32, m.depth)
        } else {
            (subresource.array_layer, 1u32)
        };
        let total_elems = linear_bytes / u64::from(bpe);
        let total_items = match bpe {
            1 => total_elems.div_ceil(4) as u32,
            2 => total_elems.div_ceil(2) as u32,
            _ => total_elems as u32,
        };

        let [block_w, block_h, block_d] = layout.block_extent;
        let tiled_pitch_blocks = if swizzle == SwizzleMode::Linear {
            m.pitch
        } else {
            m.pitch / block_w
        };
        let block_log2 = swizzle.block_log2();
        let flags = u32::from(layout.thick) | ((block_log2 & 0xFF) << 8);
        let (tail_origin_x, tail_origin_y) = m.tail.map_or((0, 0), |t| (t.origin_x, t.origin_y));

        Ok(Self {
            push_constants: GpuDetilePushConstants {
                src_bda,
                dst_bda,
                src_size_bytes,
                dst_size_bytes,
                mip_offset: m.slice_offset,
                slice_stride: layout.slice_bytes,
                width: m.width,
                height: m.height,
                depth,
                element_bytes: bpe,
                swizzle_mode: swizzle.raw_code(),
                flags,
                tiled_pitch_blocks,
                block_w,
                block_h,
                block_d,
                tail_origin_x,
                tail_origin_y,
                base_slice,
                item_offset: 0,
                item_count: total_items,
                _pad: 0,
            },
            total_items,
            linear_bytes,
        })
    }
}

/// Post-dispatch `synchronization2` memory barrier policy emitted by
/// [`GpuDetilePipeline::record_detile`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuDetileBarrier {
    /// Emit `COMPUTE_SHADER` (`SHADER_STORAGE_WRITE`) -> `COPY` (`TRANSFER_READ`).
    /// Use when `vkCmdCopyBufferToImage` follows on the same queue.
    #[default]
    TransferRead,
    /// Emit `COMPUTE_SHADER` (`SHADER_STORAGE_WRITE`) -> `HOST` (`HOST_READ`).
    /// Use before host readback of a host-visible linear destination buffer.
    HostRead,
    /// Emit `COMPUTE_SHADER` (`SHADER_STORAGE_WRITE`) -> `COPY | HOST`
    /// (`TRANSFER_READ | HOST_READ`).
    TransferAndHostRead,
    /// Emit a custom `COMPUTE_SHADER` (`SHADER_STORAGE_WRITE`) -> `(dst_stage_mask, dst_access_mask)`
    /// barrier.
    Custom {
        /// Destination `synchronization2` pipeline stage mask.
        dst_stage_mask: vk::PipelineStageFlags2,
        /// Destination `synchronization2` access mask.
        dst_access_mask: vk::AccessFlags2,
    },
    /// Emit no pipeline barrier (caller handles cross-queue semaphore signaling or external sync).
    None,
}

/// Dispatch configuration for [`GpuDetilePipeline::record_detile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetileDispatch {
    /// Validated detile parameters.
    pub params: GpuDetileParams,
    /// Post-dispatch `synchronization2` memory barrier policy.
    pub post_barrier: GpuDetileBarrier,
}

impl GpuDetileDispatch {
    /// Creates a dispatch with the default [`GpuDetileBarrier::TransferRead`] post-barrier.
    #[inline]
    pub const fn new(params: GpuDetileParams) -> Self {
        Self {
            params,
            post_barrier: GpuDetileBarrier::TransferRead,
        }
    }

    /// Creates a dispatch with an explicit [`GpuDetileBarrier`] policy.
    #[inline]
    pub const fn with_barrier(params: GpuDetileParams, post_barrier: GpuDetileBarrier) -> Self {
        Self {
            params,
            post_barrier,
        }
    }
}

/// Push-constant-only pure-BDA Vulkan compute pipeline for Xbox texture detiling.
///
/// Owns its `VkShaderModule`, `VkPipelineLayout` (zero descriptor sets), and `VkPipeline`
/// with idempotent [`Self::destroy`] and leak-free [`Drop`].
pub struct GpuDetilePipeline {
    device: Arc<VulkanDevice>,
    shader_module: vk::ShaderModule,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    max_workgroup_count_x: u32,
}

impl GpuDetilePipeline {
    /// Creates the push-constant-only pure-BDA detile compute pipeline on `device`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, TextureError> {
        if !device.caps().buffer_device_address {
            return Err(TextureError::InvalidLayout(
                "GpuDetilePipeline requires Vulkan 1.2 bufferDeviceAddress".into(),
            ));
        }
        if device.caps().max_push_constants_size < GPU_DETILE_PUSH_CONSTANT_BYTES {
            return Err(TextureError::InvalidLayout(format!(
                "device maxPushConstantsSize {} < required {}",
                device.caps().max_push_constants_size,
                GPU_DETILE_PUSH_CONSTANT_BYTES
            )));
        }

        let raw = device.raw();
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(GPU_DETILE_PUSH_CONSTANT_BYTES)];
        let layout_ci = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range);
        // SAFETY: `layout_ci` specifies a valid compute push-constant range within device limits.
        let pipeline_layout = unsafe {
            raw.create_pipeline_layout(&layout_ci, None)
                .vk_ctx("vkCreatePipelineLayout(gpu_detile)")?
        };

        let module_ci = vk::ShaderModuleCreateInfo::default().code(GPU_DETILE_SPIRV);
        // SAFETY: `GPU_DETILE_SPIRV` is a validated Vulkan 1.3 / SPIR-V 1.5 compute shader.
        let shader_module = match unsafe { raw.create_shader_module(&module_ci, None) } {
            Ok(m) => m,
            Err(result) => {
                // SAFETY: Clean up `pipeline_layout` on failure to avoid VVL handle leaks.
                unsafe { raw.destroy_pipeline_layout(pipeline_layout, None) };
                return Err(TextureError::Vulkan {
                    op: "vkCreateShaderModule(gpu_detile)",
                    result,
                });
            }
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipe_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        // SAFETY: `shader_module` and `pipeline_layout` are valid and match `main`'s interface.
        let pipeline = match unsafe {
            raw.create_compute_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
        } {
            Ok(mut pipes) => match pipes.pop() {
                Some(p) => p,
                None => {
                    // SAFETY: Clean up created handles before returning error.
                    unsafe {
                        raw.destroy_shader_module(shader_module, None);
                        raw.destroy_pipeline_layout(pipeline_layout, None);
                    }
                    return Err(TextureError::Vulkan {
                        op: "vkCreateComputePipelines(gpu_detile)",
                        result: vk::Result::ERROR_UNKNOWN,
                    });
                }
            },
            Err((_, result)) => {
                // SAFETY: Clean up created handles on pipeline compile failure.
                unsafe {
                    raw.destroy_shader_module(shader_module, None);
                    raw.destroy_pipeline_layout(pipeline_layout, None);
                }
                return Err(TextureError::Vulkan {
                    op: "vkCreateComputePipelines(gpu_detile)",
                    result,
                });
            }
        };

        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let props = unsafe {
            device
                .instance()
                .raw()
                .get_physical_device_properties(device.physical_device())
        };
        let max_workgroup_count_x = props.limits.max_compute_work_group_count[0].max(1);

        Ok(Self {
            device,
            shader_module,
            pipeline_layout,
            pipeline,
            max_workgroup_count_x,
        })
    }

    /// Returns the raw `vk::Pipeline` handle.
    #[inline]
    pub fn raw_pipeline(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// Returns the raw `vk::PipelineLayout` handle.
    #[inline]
    pub fn raw_pipeline_layout(&self) -> vk::PipelineLayout {
        self.pipeline_layout
    }

    /// Returns the raw `vk::ShaderModule` handle.
    #[inline]
    pub fn raw_shader_module(&self) -> vk::ShaderModule {
        self.shader_module
    }

    /// Returns the probed `limits.maxComputeWorkGroupCount[0]` used for dispatch chunking.
    #[inline]
    pub fn max_workgroup_count_x(&self) -> u32 {
        self.max_workgroup_count_x
    }

    /// Records the chunked GPU detile compute dispatch(es) and configured `synchronization2`
    /// post-barrier onto `cmd`, returning the number of `vkCmdDispatch` chunks recorded.
    ///
    /// # Safety
    /// - `cmd` must be a valid primary or secondary command buffer in the recording state on a
    ///   compute-capable queue family of the same `VulkanDevice`.
    /// - `dispatch.params.push_constants.src_bda` and `dst_bda` must reference live device
    ///   allocations covering at least `src_size_bytes` and `dst_size_bytes` until GPU execution
    ///   retires.
    pub unsafe fn record_detile(
        &self,
        cmd: vk::CommandBuffer,
        dispatch: &GpuDetileDispatch,
    ) -> Result<u32, TextureError> {
        // SAFETY: Caller upholds `record_detile` preconditions.
        unsafe { self.record_detile_with_max_groups(cmd, dispatch, self.max_workgroup_count_x) }
    }

    /// Records the chunked GPU detile compute dispatch(es) with an explicit per-dispatch
    /// workgroup cap `max_groups_x` (clamped to `1..=self.max_workgroup_count_x()`).
    ///
    /// # Safety
    /// Same safety contract as [`Self::record_detile`].
    pub unsafe fn record_detile_with_max_groups(
        &self,
        cmd: vk::CommandBuffer,
        dispatch: &GpuDetileDispatch,
        max_groups_x: u32,
    ) -> Result<u32, TextureError> {
        if self.pipeline == vk::Pipeline::null() || self.pipeline_layout == vk::PipelineLayout::null()
        {
            return Err(TextureError::InvalidLayout(
                "GpuDetilePipeline has already been destroyed".into(),
            ));
        }

        let raw = self.device.raw();
        let total_items = u64::from(dispatch.params.total_items);
        if total_items == 0 {
            return Ok(0);
        }

        // SAFETY: `cmd` is recording and `self.pipeline` is a valid compute pipeline on `raw`.
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
        }

        let capped_groups = max_groups_x.min(self.max_workgroup_count_x).max(1);
        let max_items_per_chunk =
            u64::from(capped_groups) * u64::from(GPU_DETILE_WORKGROUP_SIZE_X);
        let mut pc = dispatch.params.push_constants;
        let mut offset = 0u64;
        let mut chunks = 0u32;

        while offset < total_items {
            let chunk_items = (total_items - offset).min(max_items_per_chunk) as u32;
            let groups_x = chunk_items.div_ceil(GPU_DETILE_WORKGROUP_SIZE_X);
            pc.item_offset = offset as u32;
            pc.item_count = chunk_items;

            // SAFETY: `pc` is a 112-byte `#[repr(C)]` POD struct matching the pipeline layout
            // push-constant range, and `groups_x <= limits.maxComputeWorkGroupCount[0]`.
            unsafe {
                raw.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants_as_bytes(&pc),
                );
                raw.cmd_dispatch(cmd, groups_x, 1, 1);
            }
            offset += u64::from(chunk_items);
            chunks += 1;
        }

        let dst_sync = match dispatch.post_barrier {
            GpuDetileBarrier::TransferRead => Some((
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            )),
            GpuDetileBarrier::HostRead => Some((
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            )),
            GpuDetileBarrier::TransferAndHostRead => Some((
                vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::HOST_READ,
            )),
            GpuDetileBarrier::Custom {
                dst_stage_mask,
                dst_access_mask,
            } => Some((dst_stage_mask, dst_access_mask)),
            GpuDetileBarrier::None => None,
        };

        if let Some((dst_stage_mask, dst_access_mask)) = dst_sync {
            let mem_barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(dst_stage_mask)
                .dst_access_mask(dst_access_mask)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
            // SAFETY: `cmd` is recording and `synchronization2` is enabled on `VulkanDevice`.
            unsafe {
                raw.cmd_pipeline_barrier2(cmd, &dep);
            }
        }

        Ok(chunks)
    }

    /// Destroys all owned Vulkan handles (`VkPipeline`, `VkPipelineLayout`, `VkShaderModule`).
    ///
    /// Safe to call multiple times; also invoked automatically on [`Drop`].
    pub fn destroy(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Handles belong to `self.device` and are nulled immediately after destruction.
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                raw.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                raw.destroy_pipeline_layout(self.pipeline_layout, None);
                self.pipeline_layout = vk::PipelineLayout::null();
            }
            if self.shader_module != vk::ShaderModule::null() {
                raw.destroy_shader_module(self.shader_module, None);
                self.shader_module = vk::ShaderModule::null();
            }
        }
    }
}

impl Drop for GpuDetilePipeline {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// Views a [`GpuDetilePushConstants`] (`#[repr(C)]`, 112 bytes, zero implicit padding) as raw
/// bytes for `vkCmdPushConstants`.
#[inline]
fn push_constants_as_bytes(val: &GpuDetilePushConstants) -> &[u8] {
    // SAFETY: `GpuDetilePushConstants` is `#[repr(C)]` with exclusively `u64`/`u32` fields
    // explicitly packed to 112 bytes with zero uninitialized padding bytes.
    unsafe {
        std::slice::from_raw_parts(
            (val as *const GpuDetilePushConstants)
                .cast::<c_void>()
                .cast::<u8>(),
            std::mem::size_of::<GpuDetilePushConstants>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::SurfaceDesc;

    #[test]
    fn push_constant_offsets_match_spirv_std430() {
        assert_eq!(std::mem::size_of::<GpuDetilePushConstants>(), 112);
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, src_bda), 0);
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, dst_bda), 8);
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, src_size_bytes),
            16
        );
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, dst_size_bytes),
            24
        );
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, mip_offset), 32);
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, slice_stride),
            40
        );
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, width), 48);
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, height), 52);
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, depth), 56);
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, element_bytes),
            60
        );
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, swizzle_mode),
            64
        );
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, flags), 68);
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, tiled_pitch_blocks),
            72
        );
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, block_w), 76);
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, block_h), 80);
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, block_d), 84);
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, tail_origin_x),
            88
        );
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, tail_origin_y),
            92
        );
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, base_slice),
            96
        );
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, item_offset),
            100
        );
        assert_eq!(
            std::mem::offset_of!(GpuDetilePushConstants, item_count),
            104
        );
        assert_eq!(std::mem::offset_of!(GpuDetilePushConstants, _pad), 108);
    }

    #[test]
    fn params_reject_xor_modes_unsupported_bpe_and_small_buffers() {
        for xor in [SwizzleMode::Sw64KbRX, SwizzleMode::Sw64KbZX] {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 128,
                height: 128,
                depth_or_layers: 1,
                mip_levels: 1,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: xor,
            })
            .unwrap();
            let err = GpuDetileParams::from_subresource(
                &layout,
                GpuDetileSubresource::new(0, 0),
                0x1000,
                layout.total_bytes,
                0x2000,
                65536,
            )
            .unwrap_err();
            assert!(matches!(err, TextureError::UnsupportedSwizzle(m) if m == xor));
        }

        let mut layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: 13,
            height: 7,
            depth_or_layers: 1,
            mip_levels: 1,
            element_bytes: 1,
            block_dim: 1,
            samples: 1,
            swizzle: SwizzleMode::Sw4KbS,
        })
        .unwrap();
        assert_eq!(GpuDetileParams::required_dst_bytes(&layout, 0).unwrap(), 92);
        assert!(matches!(
            GpuDetileParams::from_subresource(
                &layout,
                GpuDetileSubresource::new(0, 0),
                0x1000,
                layout.total_bytes,
                0x2000,
                91,
            ),
            Err(TextureError::BufferTooSmall {
                required: 92,
                actual: 91
            })
        ));

        let params = GpuDetileParams::from_subresource(
            &layout,
            GpuDetileSubresource::new(0, 0),
            0x1000,
            layout.total_bytes,
            0x2000,
            92,
        )
        .unwrap();
        assert_eq!(params.total_items, 23);
        assert_eq!(params.linear_bytes, 91);

        layout.desc.element_bytes = 3;
        assert!(matches!(
            GpuDetileParams::from_subresource(
                &layout,
                GpuDetileSubresource::new(0, 0),
                0x1000,
                layout.total_bytes,
                0x2000,
                92,
            ),
            Err(TextureError::UnsupportedSwizzle(SwizzleMode::Sw4KbS))
        ));
    }
}

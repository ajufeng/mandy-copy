//! Xbox non-Vulkan primitive topologies: `QUADLIST` (input topology 19) and `RECTLIST`
//! (input topology 17, PSO topology type 19).
//!
//! - **`QUADLIST`:** [`QuadIndexExpander`] runs `quad_index_expand.comp` strictly outside dynamic
//!   rendering (with pre/post `sync2` barriers) to expand 4-vertex quads (16-bit indexed, 32-bit
//!   indexed, or unindexed sequential vertices) into 6-index 32-bit triangle lists `(i0, i1, i2,
//!   i0, i2, i3)` preserving flat-provoking vertex `i0` on both triangles.
//! - **`RECTLIST`:**
//!   1. [`synthesize_rect_list_geometry_spirv`] dynamically builds a valid Vulkan 1.3 / SPIR-V 1.5
//!      Geometry Shader from a vertex shader's SPIR-V outputs (`Position` + all `vec4` `Location`
//!      outputs), detecting the right-angle corner opposite the longest 2D side among `(v1, v2,
//!      v3)`, synthesizing `v4 = v1 + v2 + v3 - 2 * corner` (equivalently `v2 + v3 - v1` when
//!      the corner is at `v1`), and emitting two triangles with consistent winding and provoking
//!      vertex `v1`.
//!   2. [`RectListComputeExpander`] provides a compute fallback (`rect_list_expand.comp`) when
//!      `!caps.geometry_shader` or no GS PSO variant was compiled, expanding 3-vertex rectangles
//!      in a vertex buffer into 6-vertex triangles in scratch memory.

use std::sync::Arc;

use ash::vk;
use rustc_hash::FxHashMap;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{GpuVa, IndexBufferView, IndexFormat, VertexBufferView};

use crate::error::ReplayError;
use crate::gpu_alloc::{InternalComputePipeline, ScratchBatch, ScratchSlice, as_bytes};
use crate::resources::ReplayResourceTable;
use crate::shaders::{QUAD_INDEX_EXPAND_SPIRV, RECT_LIST_EXPAND_SPIRV};

/// Raw D3D12-X `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` code (`17`).
pub const TOPOLOGY_RECT_LIST: u32 = 17;
/// Raw D3D12-X `D3D_PRIMITIVE_TOPOLOGY_QUADLIST` code (`19`).
pub const TOPOLOGY_QUAD_LIST: u32 = 19;
/// Raw D3D12-X PSO topology type code for rectangle lists (`19`).
pub const PSO_TOPOLOGY_TYPE_RECT_LIST: u32 = 19;

#[derive(Clone, Copy)]
#[repr(C)]
struct QuadExpandPush {
    source: u64,
    triangles: u64,
    first_half_or_base: u32,
    index_bits: u32,
    limit: u32,
    quads: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct RectExpandPush {
    src_verts: u64,
    dst_verts: u64,
    rect_count: u32,
    stride_dwords: u32,
    pos_offset_dwords: u32,
    reserved: u32,
}

/// Result of expanding a `QUADLIST` draw into a 32-bit triangle-list index buffer in scratch.
#[derive(Clone, Copy, Debug)]
pub struct ExpandedQuadIndices {
    pub index_buffer: ScratchSlice,
    pub triangle_index_count: u32,
}

/// GPU compute expander for Xbox `QUADLIST` (input topology 19).
pub struct QuadIndexExpander {
    device: Arc<VulkanDevice>,
    pipeline: InternalComputePipeline,
    max_workgroup_count_x: u32,
}

impl QuadIndexExpander {
    /// Creates the `quad_index_expand.comp` compute pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            QUAD_INDEX_EXPAND_SPIRV,
            std::mem::size_of::<QuadExpandPush>() as u32,
        )?;
        let max_workgroup_count_x = crate::gpu_alloc::query_max_compute_workgroup_count(&device)[0];
        Ok(Self {
            device,
            pipeline,
            max_workgroup_count_x,
        })
    }

    /// Expands `index_count` indexed quad indices (starting at `first_index` in `ib`) into
    /// `(index_count / 4) * 6` 32-bit triangle-list indices strictly outside dynamic rendering.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** any dynamic rendering instance.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn expand_indexed(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch_batch: &mut ScratchBatch,
        ib: IndexBufferView,
        index_count: u32,
        first_index: u32,
    ) -> Result<Option<ExpandedQuadIndices>, ReplayError> {
        let quads = index_count / 4;
        if quads == 0 {
            return Ok(None);
        }
        let elem_bytes: u64 = match ib.format {
            IndexFormat::U16 => 2,
            IndexFormat::U32 => 4,
        };
        let byte_start = u64::from(first_index) * elem_bytes;
        let ib_total_indices = u64::from(ib.size_bytes) / elem_bytes;
        let avail_indices = ib_total_indices.saturating_sub(u64::from(first_index));
        let limit = avail_indices.min(u64::from(u32::MAX)) as u32;

        let start_va = GpuVa(ib.va.0.saturating_add(byte_start));
        let start_bda = resources
            .resolve_bda(start_va)
            .ok_or(ReplayError::UnresolvableVa(start_va))?;

        let tri_indices = quads
            .checked_mul(6)
            .ok_or_else(|| ReplayError::InvalidArgument("QUADLIST index count overflow".into()))?;
        let out_slice = scratch_batch.alloc(u64::from(tri_indices) * 4, 16)?;

        let max_chunk_quads = (u64::from(self.max_workgroup_count_x) * 64)
            .min(u64::from(u32::MAX))
            .max(64) as u32;
        let index_bits = if ib.format == IndexFormat::U16 { 16 } else { 32 };
        // SAFETY: Caller guarantees `cmd` is outside dynamic rendering.
        unsafe {
            self.begin_expand_barrier(cmd);
            let mut done = 0u32;
            while done < quads {
                let chunk = (quads - done).min(max_chunk_quads);
                let chunk_src = start_bda.saturating_add(u64::from(done) * 4 * elem_bytes);
                let aligned_bda = chunk_src & !3u64;
                let first_half =
                    u32::from(ib.format == IndexFormat::U16 && (chunk_src & 2) != 0);
                let push = QuadExpandPush {
                    source: aligned_bda,
                    triangles: out_slice
                        .device_address
                        .saturating_add(u64::from(done) * 6 * 4),
                    first_half_or_base: first_half,
                    index_bits,
                    limit: limit.saturating_sub(done.saturating_mul(4)),
                    quads: chunk,
                };
                self.pipeline
                    .dispatch(cmd, as_bytes(&push), chunk.div_ceil(64), 1, 1);
                done += chunk;
            }
            self.end_expand_barrier(cmd);
        }
        Ok(Some(ExpandedQuadIndices {
            index_buffer: out_slice,
            triangle_index_count: tri_indices,
        }))
    }

    /// Expands `vertex_count` unindexed quad vertices (starting at `first_vertex`) into
    /// `(vertex_count / 4) * 6` 32-bit triangle-list indices `(v0, v1, v2, v0, v2, v3)`.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** any dynamic rendering instance.
    pub unsafe fn expand_non_indexed(
        &self,
        cmd: vk::CommandBuffer,
        scratch_batch: &mut ScratchBatch,
        vertex_count: u32,
        first_vertex: u32,
    ) -> Result<Option<ExpandedQuadIndices>, ReplayError> {
        let quads = vertex_count / 4;
        if quads == 0 {
            return Ok(None);
        }
        let tri_indices = quads
            .checked_mul(6)
            .ok_or_else(|| ReplayError::InvalidArgument("QUADLIST vertex count overflow".into()))?;
        let out_slice = scratch_batch.alloc(u64::from(tri_indices) * 4, 16)?;
        let max_chunk_quads = (u64::from(self.max_workgroup_count_x) * 64)
            .min(u64::from(u32::MAX))
            .max(64) as u32;
        // SAFETY: Caller guarantees `cmd` is outside dynamic rendering.
        unsafe {
            self.begin_expand_barrier(cmd);
            let mut done = 0u32;
            while done < quads {
                let chunk = (quads - done).min(max_chunk_quads);
                let push = QuadExpandPush {
                    source: 0,
                    triangles: out_slice
                        .device_address
                        .saturating_add(u64::from(done) * 6 * 4),
                    first_half_or_base: first_vertex.saturating_add(done.saturating_mul(4)),
                    index_bits: 0,
                    limit: chunk.saturating_mul(4),
                    quads: chunk,
                };
                self.pipeline
                    .dispatch(cmd, as_bytes(&push), chunk.div_ceil(64), 1, 1);
                done += chunk;
            }
            self.end_expand_barrier(cmd);
        }
        Ok(Some(ExpandedQuadIndices {
            index_buffer: out_slice,
            triangle_index_count: tri_indices,
        }))
    }

    unsafe fn begin_expand_barrier(&self, cmd: vk::CommandBuffer) {
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.device.raw().cmd_pipeline_barrier2(cmd, &pre_dep) };
    }

    unsafe fn end_expand_barrier(&self, cmd: vk::CommandBuffer) {
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::INDEX_INPUT | vk::PipelineStageFlags2::ALL_TRANSFER,
            )
            .dst_access_mask(vk::AccessFlags2::INDEX_READ | vk::AccessFlags2::TRANSFER_READ)];
        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.device.raw().cmd_pipeline_barrier2(cmd, &post_dep) };
    }
}

/// Result of compute-expanding a `RECTLIST` vertex buffer into 6-vertex triangles in scratch.
#[derive(Clone, Copy, Debug)]
pub struct ExpandedRectVertices {
    pub vertex_buffer: ScratchSlice,
    pub triangle_vertex_count: u32,
}

/// Compute fallback expander for Xbox `RECTLIST` (input topology 17 / PSO topology type 19)
/// when `!caps.geometry_shader` or no GS PSO variant is available.
pub struct RectListComputeExpander {
    device: Arc<VulkanDevice>,
    pipeline: InternalComputePipeline,
    max_workgroup_count_x: u32,
}

impl RectListComputeExpander {
    /// Creates the `rect_list_expand.comp` compute pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            RECT_LIST_EXPAND_SPIRV,
            std::mem::size_of::<RectExpandPush>() as u32,
        )?;
        let max_workgroup_count_x = crate::gpu_alloc::query_max_compute_workgroup_count(&device)[0];
        Ok(Self {
            device,
            pipeline,
            max_workgroup_count_x,
        })
    }

    /// Expands `vertex_count` vertices (`vertex_count / 3` rectangles) from `vb` starting at
    /// `first_vertex` into `(vertex_count / 3) * 6` triangle vertices in scratch memory.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** any dynamic rendering instance.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn expand(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch_batch: &mut ScratchBatch,
        vb: VertexBufferView,
        vertex_count: u32,
        first_vertex: u32,
        pos_offset_dwords: u32,
    ) -> Result<Option<ExpandedRectVertices>, ReplayError> {
        let rect_count = vertex_count / 3;
        if rect_count == 0 || vb.stride_bytes == 0 || !vb.stride_bytes.is_multiple_of(4) {
            return Ok(None);
        }
        let stride_dwords = vb.stride_bytes / 4;
        if pos_offset_dwords + 2 > stride_dwords {
            return Err(ReplayError::InvalidArgument(
                "RECTLIST position offset exceeds vertex stride".into(),
            ));
        }
        let src_va = GpuVa(
            vb.va
                .0
                .saturating_add(u64::from(first_vertex) * u64::from(vb.stride_bytes)),
        );
        let src_bda = resources
            .resolve_bda(src_va)
            .ok_or(ReplayError::UnresolvableVa(src_va))?;

        let tri_verts = rect_count
            .checked_mul(6)
            .ok_or_else(|| ReplayError::InvalidArgument("RECTLIST vertex count overflow".into()))?;
        let out_bytes = u64::from(tri_verts) * u64::from(vb.stride_bytes);
        let out_slice = scratch_batch.alloc(out_bytes, 16)?;

        let raw = self.device.raw();
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);

        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
                    | vk::PipelineStageFlags2::VERTEX_SHADER
                    | vk::PipelineStageFlags2::ALL_TRANSFER,
            )
            .dst_access_mask(
                vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
                    | vk::AccessFlags2::SHADER_READ
                    | vk::AccessFlags2::TRANSFER_READ,
            )];
        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);

        let max_chunk_rects = (u64::from(self.max_workgroup_count_x) * 64)
            .min(u64::from(u32::MAX))
            .max(64) as u32;
        let stride_u64 = u64::from(vb.stride_bytes);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
            let mut done = 0u32;
            while done < rect_count {
                let chunk = (rect_count - done).min(max_chunk_rects);
                let push = RectExpandPush {
                    src_verts: src_bda.saturating_add(u64::from(done) * 3 * stride_u64),
                    dst_verts: out_slice
                        .device_address
                        .saturating_add(u64::from(done) * 6 * stride_u64),
                    rect_count: chunk,
                    stride_dwords,
                    pos_offset_dwords,
                    reserved: 0,
                };
                self.pipeline
                    .dispatch(cmd, as_bytes(&push), chunk.div_ceil(64), 1, 1);
                done += chunk;
            }
            raw.cmd_pipeline_barrier2(cmd, &post_dep);
        }

        Ok(Some(ExpandedRectVertices {
            vertex_buffer: out_slice,
            triangle_vertex_count: tri_verts,
        }))
    }
}

/// Synthesizes a Vulkan 1.3 / SPIR-V 1.5 Geometry Shader module matching `vertex_words`'s
/// `Position` + `vec4` `Location` outputs for Xbox `RECTLIST` (input topology 17 / PSO 19).
///
/// Finds the right-angle corner opposite the longest 2D edge `(x, y)` of `(v1, v2, v3)`
/// (defaulting to `v1` for degenerate triangles), computes `v4 = v1 + v2 + v3 - 2 * corner`
/// (i.e. `v2 + v3 - v1` when the corner is at `v1`), and emits 2 triangles (`MaxVertices = 6`)
/// preserving winding and flat provoking vertex `v1`.
pub fn synthesize_rect_list_geometry_spirv(vertex_words: &[u32]) -> Result<Vec<u32>, ReplayError> {
    synthesize_rect_list_geometry_spirv_with_bary(vertex_words, None)
}

/// Variant of [`synthesize_rect_list_geometry_spirv`] that additionally emits per-triangle
/// barycentric coordinates `(1,0,0), (0,1,0), (0,0,1)` as a `vec3<f32>` output at
/// `bary_fallback_loc` when the target device lacks `VK_KHR_fragment_shader_barycentric`.
pub fn synthesize_rect_list_geometry_spirv_with_bary(
    vertex_words: &[u32],
    bary_fallback_loc: Option<u32>,
) -> Result<Vec<u32>, ReplayError> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_FADD: u32 = 129;
    const OP_FSUB: u32 = 131;
    const OP_FMUL: u32 = 133;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_LOGICAL_NOT: u32 = 168;
    const OP_SELECT: u32 = 169;
    const OP_FORD_GTE: u32 = 190;
    const OP_EMIT_VERTEX: u32 = 218;
    const OP_END_PRIMITIVE: u32 = 219;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;
    const DECO_BUILTIN: u32 = 11;
    const DECO_LOCATION: u32 = 30;
    const BUILTIN_POSITION: u32 = 0;
    const BUILTIN_POINT_SIZE: u32 = 1;
    const STORAGE_INPUT: u32 = 1;
    const STORAGE_OUTPUT: u32 = 3;

    if vertex_words.len() < 6 || vertex_words[0] != SPIRV_MAGIC {
        return Err(ReplayError::Shader(
            "vertex shader is not a valid SPIR-V module".into(),
        ));
    }

    #[derive(Clone, Copy, Default)]
    struct TypeInfo {
        op: u32,
        comp: u32,
        count: u32,
        width: u32,
    }
    let mut types: FxHashMap<u32, TypeInfo> = FxHashMap::default();
    let mut var_type: FxHashMap<u32, u32> = FxHashMap::default();
    let mut locations: FxHashMap<u32, u32> = FxHashMap::default();
    let mut builtins: FxHashMap<u32, u32> = FxHashMap::default();
    let mut member_builtins: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut int_consts: FxHashMap<u32, u32> = FxHashMap::default();
    let mut accessed_members: Vec<(u32, u32)> = Vec::new();
    let mut outputs: Vec<u32> = Vec::new();

    let mut i = 5usize;
    while i < vertex_words.len() {
        let word = vertex_words[i];
        let op = word & 0xFFFF;
        let wc = (word >> 16) as usize;
        if wc == 0 || i + wc > vertex_words.len() {
            return Err(ReplayError::Shader("truncated vertex SPIR-V".into()));
        }
        let w = &vertex_words[i..i + wc];
        match op {
            OP_TYPE_INT if wc >= 4 => {
                types.insert(w[1], TypeInfo { op, comp: 0, count: 0, width: w[2] });
            }
            OP_TYPE_FLOAT if wc >= 3 => {
                types.insert(w[1], TypeInfo { op, comp: 0, count: 0, width: w[2] });
            }
            OP_TYPE_VECTOR if wc >= 4 => {
                types.insert(w[1], TypeInfo { op, comp: w[2], count: w[3], width: 0 });
            }
            OP_TYPE_POINTER if wc >= 4 => {
                types.insert(w[1], TypeInfo { op, comp: w[3], count: w[2], width: 0 });
            }
            OP_CONSTANT if wc >= 4 => {
                if types.get(&w[1]).is_some_and(|t| t.op == OP_TYPE_INT && t.width == 32) {
                    int_consts.insert(w[2], w[3]);
                }
            }
            OP_VARIABLE if wc >= 4 && w[3] == STORAGE_OUTPUT => {
                outputs.push(w[2]);
                var_type.insert(w[2], w[1]);
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if wc >= 5 => {
                // Record `(base_var, member_index_const_id)` to detect accessed `gl_PerVertex`
                // members (e.g. `ClipDistance`, `CullDistance`, `Layer`, `ViewportIndex`).
                accessed_members.push((w[3], w[4]));
            }
            OP_DECORATE if wc >= 4 && w[2] == DECO_LOCATION => {
                locations.insert(w[1], w[3]);
            }
            OP_DECORATE if wc >= 4 && w[2] == DECO_BUILTIN => {
                builtins.insert(w[1], w[3]);
            }
            OP_MEMBER_DECORATE if wc >= 5 && w[3] == DECO_BUILTIN => {
                member_builtins.insert((w[1], w[2]), w[4]);
                if w[4] == BUILTIN_POSITION {
                    builtins.insert(w[1], BUILTIN_POSITION);
                }
            }
            _ => {}
        }
        i += wc;
    }

    let mut has_position = builtins.values().any(|&b| b == BUILTIN_POSITION);
    let mut params: Vec<u32> = Vec::new();
    for id in outputs {
        if let Some(&b) = builtins.get(&id) {
            if b == BUILTIN_POSITION {
                has_position = true;
            } else if b != BUILTIN_POINT_SIZE {
                return Err(ReplayError::Shader(
                    "RECTLIST GS does not support ClipDistance/CullDistance/Layer/ViewportIndex"
                        .into(),
                ));
            }
            continue;
        }
        // Check `gl_PerVertex` / struct output BuiltIn members actually written via `OpAccessChain`.
        let pointee = var_type
            .get(&id)
            .and_then(|t| types.get(t))
            .map(|p| p.comp)
            .unwrap_or(0);
        if pointee != 0 {
            let mut is_builtin_struct = false;
            for &(struct_ty, _member) in member_builtins.keys() {
                if struct_ty == pointee {
                    is_builtin_struct = true;
                    break;
                }
            }
            if is_builtin_struct {
                for &(base_var, member_const_id) in &accessed_members {
                    if base_var == id
                        && let Some(&member_idx) = int_consts.get(&member_const_id)
                        && let Some(&b) = member_builtins.get(&(pointee, member_idx))
                    {
                        if b == BUILTIN_POSITION {
                            has_position = true;
                        } else if b != BUILTIN_POINT_SIZE {
                            return Err(ReplayError::Shader(
                                "RECTLIST GS does not support ClipDistance/CullDistance/Layer/ViewportIndex"
                                    .into(),
                            ));
                        }
                    }
                }
                continue;
            }
        }
        if let Some(&loc) = locations.get(&id) {
            let ptr = var_type
                .get(&id)
                .and_then(|t| types.get(t))
                .copied()
                .unwrap_or_default();
            let vec = types.get(&ptr.comp).copied().unwrap_or_default();
            let scalar = types.get(&vec.comp).copied().unwrap_or_default();
            if vec.op != OP_TYPE_VECTOR
                || vec.count != 4
                || scalar.op != OP_TYPE_FLOAT
                || scalar.width != 32
            {
                return Err(ReplayError::Shader(
                    "RECTLIST GS requires vec4 float vertex Location outputs".into(),
                ));
            }
            params.push(loc);
        }
    }
    if !has_position {
        return Err(ReplayError::Shader(
            "vertex shader writes no BuiltIn Position for RECTLIST GS".into(),
        ));
    }
    params.sort_unstable();
    params.dedup();
    if let Some(bary_loc) = bary_fallback_loc
        && params.contains(&bary_loc)
    {
        return Err(ReplayError::Shader(format!(
            "RECTLIST GS bary_fallback_loc {bary_loc} collides with VS output Location"
        )));
    }

    let mut next_id = 1u32;
    let mut fresh = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let emit = |buf: &mut Vec<u32>, op: u32, args: &[u32]| {
        buf.push((((args.len() as u32) + 1) << 16) | op);
        buf.extend_from_slice(args);
    };

    let mut annotations = Vec::new();
    let mut globals = Vec::new();
    let mut body = Vec::new();

    let t_void = fresh();
    let t_fn = fresh();
    let t_uint = fresh();
    let t_float = fresh();
    let t_v4 = fresh();
    let t_bool = fresh();
    let t_bv4 = fresh();
    let c0 = fresh();
    let c1 = fresh();
    let c2 = fresh();
    let c3 = fresh();
    let t_arr = fresh();
    let t_pin_arr = fresh();
    let t_pin_v4 = fresh();
    let t_pout_v4 = fresh();

    emit(&mut globals, OP_TYPE_VOID, &[t_void]);
    emit(&mut globals, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    emit(&mut globals, OP_TYPE_INT, &[t_uint, 32, 0]);
    emit(&mut globals, OP_TYPE_FLOAT, &[t_float, 32]);
    emit(&mut globals, OP_TYPE_VECTOR, &[t_v4, t_float, 4]);
    emit(&mut globals, OP_TYPE_BOOL, &[t_bool]);
    emit(&mut globals, OP_TYPE_VECTOR, &[t_bv4, t_bool, 4]);
    emit(&mut globals, OP_CONSTANT, &[t_uint, c0, 0]);
    emit(&mut globals, OP_CONSTANT, &[t_uint, c1, 1]);
    emit(&mut globals, OP_CONSTANT, &[t_uint, c2, 2]);
    emit(&mut globals, OP_CONSTANT, &[t_uint, c3, 3]);
    emit(&mut globals, OP_TYPE_ARRAY, &[t_arr, t_v4, c3]);
    emit(&mut globals, OP_TYPE_POINTER, &[t_pin_arr, STORAGE_INPUT, t_arr]);
    emit(&mut globals, OP_TYPE_POINTER, &[t_pin_v4, STORAGE_INPUT, t_v4]);
    emit(&mut globals, OP_TYPE_POINTER, &[t_pout_v4, STORAGE_OUTPUT, t_v4]);

    let mut vars: Vec<(u32, u32)> = Vec::with_capacity(1 + params.len());
    vars.push((fresh(), fresh()));
    for _ in &params {
        vars.push((fresh(), fresh()));
    }

    emit(&mut annotations, OP_DECORATE, &[vars[0].0, DECO_BUILTIN, BUILTIN_POSITION]);
    emit(&mut annotations, OP_DECORATE, &[vars[0].1, DECO_BUILTIN, BUILTIN_POSITION]);
    for (idx, &loc) in params.iter().enumerate() {
        emit(&mut annotations, OP_DECORATE, &[vars[idx + 1].0, DECO_LOCATION, loc]);
        emit(&mut annotations, OP_DECORATE, &[vars[idx + 1].1, DECO_LOCATION, loc]);
    }

    let mut io_vars = Vec::with_capacity(vars.len() * 2 + usize::from(bary_fallback_loc.is_some()));
    for &(vin, vout) in &vars {
        emit(&mut globals, OP_VARIABLE, &[t_pin_arr, vin, STORAGE_INPUT]);
        emit(&mut globals, OP_VARIABLE, &[t_pout_v4, vout, STORAGE_OUTPUT]);
        io_vars.push(vin);
        io_vars.push(vout);
    }

    let bary_out = bary_fallback_loc.map(|bary_loc| {
        let t_v3 = fresh();
        let t_pout_v3 = fresh();
        let cf0 = fresh();
        let cf1 = fresh();
        let b0 = fresh();
        let b1 = fresh();
        let b2 = fresh();
        let vout_bary = fresh();
        emit(&mut globals, OP_TYPE_VECTOR, &[t_v3, t_float, 3]);
        emit(&mut globals, OP_TYPE_POINTER, &[t_pout_v3, STORAGE_OUTPUT, t_v3]);
        emit(&mut globals, OP_CONSTANT, &[t_float, cf0, 0.0f32.to_bits()]);
        emit(&mut globals, OP_CONSTANT, &[t_float, cf1, 1.0f32.to_bits()]);
        emit(&mut globals, OP_CONSTANT_COMPOSITE, &[t_v3, b0, cf1, cf0, cf0]);
        emit(&mut globals, OP_CONSTANT_COMPOSITE, &[t_v3, b1, cf0, cf1, cf0]);
        emit(&mut globals, OP_CONSTANT_COMPOSITE, &[t_v3, b2, cf0, cf0, cf1]);
        emit(&mut annotations, OP_DECORATE, &[vout_bary, DECO_LOCATION, bary_loc]);
        emit(&mut globals, OP_VARIABLE, &[t_pout_v3, vout_bary, STORAGE_OUTPUT]);
        io_vars.push(vout_bary);
        (vout_bary, [b0, b1, b2])
    });

    let main_fn = fresh();
    let entry_lbl = fresh();
    emit(&mut body, OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    emit(&mut body, OP_LABEL, &[entry_lbl]);

    let cs = [c0, c1, c2];
    let mut corners: Vec<[u32; 3]> = Vec::with_capacity(vars.len());
    for &(vin, _) in &vars {
        let mut c = [0u32; 3];
        for k in 0..3 {
            let ptr = fresh();
            c[k] = fresh();
            emit(&mut body, OP_ACCESS_CHAIN, &[t_pin_v4, ptr, vin, cs[k]]);
            emit(&mut body, OP_LOAD, &[t_v4, c[k], ptr]);
        }
        corners.push(c);
    }

    let mut length2 = |a: u32, b: u32| -> u32 {
        let d = fresh();
        let x = fresh();
        let y = fresh();
        let xx = fresh();
        let yy = fresh();
        let sum = fresh();
        emit(&mut body, OP_FSUB, &[t_v4, d, a, b]);
        emit(&mut body, OP_COMPOSITE_EXTRACT, &[t_float, x, d, 0]);
        emit(&mut body, OP_COMPOSITE_EXTRACT, &[t_float, y, d, 1]);
        emit(&mut body, OP_FMUL, &[t_float, xx, x, x]);
        emit(&mut body, OP_FMUL, &[t_float, yy, y, y]);
        emit(&mut body, OP_FADD, &[t_float, sum, xx, yy]);
        sum
    };

    let p = corners[0];
    let l12 = length2(p[0], p[1]);
    let l23 = length2(p[1], p[2]);
    let l31 = length2(p[2], p[0]);

    let g1 = fresh();
    let g2 = fresh();
    let at_v1 = fresh();
    let not_v1 = fresh();
    let g3 = fresh();
    let at_v2 = fresh();
    let c_v1 = fresh();
    let c_v2 = fresh();
    emit(&mut body, OP_FORD_GTE, &[t_bool, g1, l23, l12]);
    emit(&mut body, OP_FORD_GTE, &[t_bool, g2, l23, l31]);
    emit(&mut body, OP_LOGICAL_AND, &[t_bool, at_v1, g1, g2]);
    emit(&mut body, OP_LOGICAL_NOT, &[t_bool, not_v1, at_v1]);
    emit(&mut body, OP_FORD_GTE, &[t_bool, g3, l31, l12]);
    emit(&mut body, OP_LOGICAL_AND, &[t_bool, at_v2, not_v1, g3]);
    emit(&mut body, OP_COMPOSITE_CONSTRUCT, &[t_bv4, c_v1, at_v1, at_v1, at_v1, at_v1]);
    emit(&mut body, OP_COMPOSITE_CONSTRUCT, &[t_bv4, c_v2, at_v2, at_v2, at_v2, at_v2]);

    let mut emitted: Vec<[u32; 6]> = Vec::with_capacity(corners.len());
    for c in &corners {
        let pick23 = fresh();
        let corner = fresh();
        let s12 = fresh();
        let s123 = fresh();
        let less = fresh();
        let fourth = fresh();
        let e2 = fresh();
        let e4 = fresh();
        let e5a = fresh();
        let e5 = fresh();
        emit(&mut body, OP_SELECT, &[t_v4, pick23, c_v2, c[1], c[2]]);
        emit(&mut body, OP_SELECT, &[t_v4, corner, c_v1, c[0], pick23]);
        emit(&mut body, OP_FADD, &[t_v4, s12, c[0], c[1]]);
        emit(&mut body, OP_FADD, &[t_v4, s123, s12, c[2]]);
        emit(&mut body, OP_FSUB, &[t_v4, less, s123, corner]);
        emit(&mut body, OP_FSUB, &[t_v4, fourth, less, corner]);
        emit(&mut body, OP_SELECT, &[t_v4, e2, c_v1, fourth, c[2]]);
        emit(&mut body, OP_SELECT, &[t_v4, e4, c_v2, c[2], fourth]);
        emit(&mut body, OP_SELECT, &[t_v4, e5a, c_v2, fourth, c[1]]);
        emit(&mut body, OP_SELECT, &[t_v4, e5, c_v1, c[2], e5a]);
        emitted.push([c[0], c[1], e2, c[0], e4, e5]);
    }

    for tri in 0..2 {
        for k in 0..3 {
            for (vi, &(_, vout)) in vars.iter().enumerate() {
                emit(&mut body, OP_STORE, &[vout, emitted[vi][tri * 3 + k]]);
            }
            if let Some((vout_bary, bary_consts)) = bary_out {
                emit(&mut body, OP_STORE, &[vout_bary, bary_consts[k]]);
            }
            emit(&mut body, OP_EMIT_VERTEX, &[]);
        }
        emit(&mut body, OP_END_PRIMITIVE, &[]);
    }
    emit(&mut body, OP_RETURN, &[]);
    emit(&mut body, OP_FUNCTION_END, &[]);

    let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_5, 0, next_id, 0];
    emit(&mut out, OP_CAPABILITY, &[2]); // Geometry
    emit(&mut out, OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
    let mut entry_args = vec![3, main_fn, 0x6e69_616d, 0]; // Geometry, %main, "main\0"
    entry_args.extend_from_slice(&io_vars);
    emit(&mut out, OP_ENTRY_POINT, &entry_args);
    emit(&mut out, OP_EXECUTION_MODE, &[main_fn, 22]); // Triangles
    emit(&mut out, OP_EXECUTION_MODE, &[main_fn, 0, 1]); // Invocations 1
    emit(&mut out, OP_EXECUTION_MODE, &[main_fn, 29]); // OutputTriangleStrip
    emit(&mut out, OP_EXECUTION_MODE, &[main_fn, 26, 6]); // OutputVertices 6
    out.extend_from_slice(&annotations);
    out.extend_from_slice(&globals);
    out.extend_from_slice(&body);
    Ok(out)
}

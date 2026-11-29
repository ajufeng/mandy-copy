//! XDXR BVH4 raytracing acceleration structure layout & GPU compute builder (`xdxr_build.comp`,
//! plan §3.6 #1).

mod layout;

pub use layout::{
    XDXR_AS_ALIGNMENT, XDXR_BOX16_BYTES, XDXR_BOX32_BYTES, XDXR_HEADER_BYTES,
    XDXR_MAX_BLAS_ADDRESS, XDXR_UNIT_BYTES, XdxrBlasTable, XdxrLayout, XdxrTriangles,
};

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{
    BuildRaytracingAsDesc, IndexFormat, RaytracingAsKind, RaytracingGeometryInput, XdxrBoxFormat,
};

use crate::error::ReplayError;
use crate::gpu_alloc::{InternalComputePipeline, as_bytes};
use crate::resources::ReplayResourceTable;
use crate::shaders::XDXR_BUILD_SPIRV;

const MODE_INIT: u32 = 0;
const MODE_TRIANGLES: u32 = 1;
const MODE_INSTANCES: u32 = 2;
const MODE_MORTON: u32 = 3;
const MODE_KARRAS: u32 = 4;
const MODE_NODES: u32 = 5;
const MODE_HEADER: u32 = 6;
const MODE_RADIX_COUNT: u32 = 7;
const MODE_RADIX_SCAN: u32 = 8;
const MODE_RADIX_SCATTER: u32 = 9;
const MODE_SMALL_SORT: u32 = 10;
const MODE_COPY_AS: u32 = 12;
const MODE_POSTBUILD: u32 = 13;
const MODE_KEPT: u32 = 14;
const MODE_KEPT_SCAN: u32 = 15;
const MODE_KEPT_INDEX: u32 = 16;
const MODE_PROPAGATE: u32 = 17;
const MODE_CLEAR: u32 = 18;
const MODE_CHECK: u32 = 19;

const FLAG_TLAS: u32 = 1;
const FLAG_BOX16: u32 = 2;
const FLAG_PAIR: u32 = 4;
const FLAG_TRANSLATE: u32 = 8;
const FLAG_IF_REFIT: u32 = 16;
const FLAG_IF_BUILD: u32 = 32;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Addr {
    lo: u32,
    hi: u32,
}

impl Addr {
    #[inline]
    const fn split(a: u64) -> Self {
        Self {
            lo: a as u32,
            hi: (a >> 32) as u32,
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct XdxrPush {
    dst: Addr,
    scratch: Addr,
    src0: Addr,
    src1: Addr,
    src2: Addr,
    bias: Addr,
    mode: u32,
    count: u32,
    first: u32,
    arg0: u32,
    arg1: u32,
    arg2: u32,
    geometry: u32,
    elements: u32,
    sort_size: u32,
    elements_off: u32,
    nodes_off: u32,
    parents_off: u32,
    total_size: u32,
    flags: u32,
    vertex_count: u32,
}

const _: () = {
    assert!(std::mem::size_of::<XdxrPush>() == 108);
};

/// GPU compute XDXR BVH4 builder backed by embedded `xdxr_build.comp`.
pub struct XdxrBuilder {
    device: Arc<VulkanDevice>,
    pipeline: InternalComputePipeline,
}

impl XdxrBuilder {
    /// Creates the `xdxr_build.comp` compute pipeline on `device`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let pipeline = InternalComputePipeline::new(
            Arc::clone(&device),
            XDXR_BUILD_SPIRV,
            std::mem::size_of::<XdxrPush>() as u32,
        )?;
        Ok(Self { device, pipeline })
    }

    /// Replays a `vk_cmd_ir::BuildRaytracingAsDesc` directly from the replay resource table.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** any dynamic rendering instance.
    pub unsafe fn record_ir_build(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        desc: &BuildRaytracingAsDesc,
        inputs: &[RaytracingGeometryInput],
    ) -> Result<(), ReplayError> {
        let is_tlas = desc.kind == RaytracingAsKind::Tlas;
        let box16 = desc.box_format == XdxrBoxFormat::Box16;
        let layout = XdxrLayout::compute(desc.element_count, is_tlas, box16).ok_or_else(|| {
            ReplayError::InvalidArgument(format!(
                "XDXR layout overflow for element_count={}",
                desc.element_count
            ))
        })?;
        let dst_bda = resources
            .resolve_bda(desc.dst_va)
            .ok_or(ReplayError::UnresolvableVa(desc.dst_va))?;
        let scratch_bda = resources
            .resolve_bda(desc.scratch_va)
            .ok_or(ReplayError::UnresolvableVa(desc.scratch_va))?;
        let update_from = match desc.src_va {
            Some(va) if !va.is_null() => resources
                .resolve_bda(va)
                .ok_or(ReplayError::UnresolvableVa(va))?,
            _ => 0,
        };

        if is_tlas {
            let inst_va = inputs
                .first()
                .map(|g| g.vertex_or_instance_va)
                .unwrap_or_default();
            let inst_bda = if layout.elements > 0 {
                resources
                    .resolve_bda(inst_va)
                    .ok_or(ReplayError::UnresolvableVa(inst_va))?
            } else {
                0
            };
            // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
            unsafe {
                self.record_tlas(
                    cmd,
                    layout,
                    inst_bda,
                    dst_bda,
                    scratch_bda,
                    resources.heap_base,
                    update_from,
                    None,
                )
            }
        } else {
            let mut geos = Vec::with_capacity(inputs.len());
            for g in inputs {
                let v_bda = resources
                    .resolve_bda(g.vertex_or_instance_va)
                    .ok_or(ReplayError::UnresolvableVa(g.vertex_or_instance_va))?;
                let (i_bda, i_type) = match g.index_va {
                    Some(iva) if !iva.is_null() => {
                        let bda = resources
                            .resolve_bda(iva)
                            .ok_or(ReplayError::UnresolvableVa(iva))?;
                        let ty = match g.index_format {
                            IndexFormat::U16 => 1,
                            IndexFormat::U32 => 2,
                        };
                        (bda, ty)
                    }
                    _ => (0, 0),
                };
                let t_bda = match g.transform_va {
                    Some(tva) if !tva.is_null() => resources
                        .resolve_bda(tva)
                        .ok_or(ReplayError::UnresolvableVa(tva))?,
                    _ => 0,
                };
                let tri_count = if i_type != 0 && g.index_count > 0 {
                    g.index_count / 3
                } else {
                    g.count / 3
                };
                geos.push(XdxrTriangles {
                    vertices_bda: v_bda,
                    vertex_stride: g.vertex_stride.max(12),
                    xy_only: false,
                    indices_bda: i_bda,
                    index_type: i_type,
                    triangle_count: tri_count,
                    transform_bda: t_bda,
                    flags: g.flags,
                    vertex_count: if g.count > 0 { g.count } else { u32::MAX },
                });
            }
            let allow_update = (desc.build_flags & 1) != 0;
            // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
            unsafe {
                self.record_blas(
                    cmd,
                    layout,
                    &geos,
                    dst_bda,
                    scratch_bda,
                    update_from,
                    !allow_update,
                )
            }
        }
    }

    /// Records a bottom-level BVH4 build (or refit when `update_from != 0`) strictly outside
    /// dynamic rendering.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering; `dst_bda` and `scratch_bda` must
    /// point to live device buffers of at least `layout.size` and `layout.scratch` bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_blas(
        &self,
        cmd: vk::CommandBuffer,
        layout: XdxrLayout,
        geometries: &[XdxrTriangles],
        dst_bda: u64,
        scratch_bda: u64,
        update_from: u64,
        pair: bool,
    ) -> Result<(), ReplayError> {
        if layout.is_tlas || layout.size == 0 || dst_bda == 0 || scratch_bda == 0 {
            return Err(ReplayError::InvalidArgument(
                "invalid BLAS layout or zero BDA".into(),
            ));
        }
        let total: u64 = geometries.iter().map(|g| u64::from(g.triangle_count)).sum();
        if total != u64::from(layout.elements) {
            return Err(ReplayError::InvalidArgument(format!(
                "BLAS triangle count {total} != layout.elements {}",
                layout.elements
            )));
        }

        let mut p = base_push(layout, dst_bda, scratch_bda);
        if pair && update_from == 0 {
            p.flags |= FLAG_PAIR;
        }
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.pre_build_barrier(cmd);
            if update_from != 0 {
                self.refit_begin(cmd, layout, p, update_from);
            } else {
                self.begin_init(cmd, layout, p);
            }
            let mut first = 0u32;
            for (g_idx, geo) in geometries.iter().enumerate() {
                if geo.triangle_count == 0 {
                    continue;
                }
                let mut t = p;
                t.mode = MODE_TRIANGLES;
                t.count = geo.triangle_count;
                t.first = first;
                t.src0 = Addr::split(geo.vertices_bda);
                t.src1 = Addr::split(geo.indices_bda);
                t.src2 = Addr::split(geo.transform_bda);
                t.arg0 = geo.vertex_stride;
                t.arg1 = u32::from(geo.xy_only);
                t.arg2 = geo.index_type;
                t.vertex_count = geo.vertex_count;
                t.geometry = ((g_idx as u32) << 8) | (geo.flags & 0xFF);
                self.dispatch_threads(cmd, &t, t.count, true);
                first += geo.triangle_count;
            }
            if update_from != 0 {
                self.update_finish(cmd, layout, p);
            } else {
                self.finish_build(cmd, layout, p);
            }
        }
        Ok(())
    }

    /// Records a top-level BVH4 build (or refit when `update_from != 0`) from 64-byte
    /// `D3D12_RAYTRACING_INSTANCE_DESC` records at `instances_bda`.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering; `dst_bda` and `scratch_bda` must
    /// point to live device buffers of at least `layout.size` and `layout.scratch` bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_tlas(
        &self,
        cmd: vk::CommandBuffer,
        layout: XdxrLayout,
        instances_bda: u64,
        dst_bda: u64,
        scratch_bda: u64,
        bias: u64,
        update_from: u64,
        blases: Option<XdxrBlasTable>,
    ) -> Result<(), ReplayError> {
        if !layout.is_tlas
            || layout.size == 0
            || dst_bda == 0
            || scratch_bda == 0
            || (layout.elements > 0 && instances_bda == 0)
        {
            return Err(ReplayError::InvalidArgument(
                "invalid TLAS layout or zero BDA".into(),
            ));
        }

        let mut p = base_push(layout, dst_bda, scratch_bda);
        p.bias = Addr::split(bias);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.pre_build_barrier(cmd);
            if update_from != 0 {
                self.refit_begin(cmd, layout, p, update_from);
            } else {
                self.begin_init(cmd, layout, p);
            }
            if layout.elements > 0 {
                let mut t = p;
                t.mode = MODE_INSTANCES;
                t.count = layout.elements;
                t.src0 = Addr::split(instances_bda);
                if let Some(table) = blases
                    && table.translate
                {
                    t.flags |= FLAG_TRANSLATE;
                    t.src1 = Addr::split(if table.count > 0 { table.address_bda } else { 0 });
                    t.arg1 = if table.address_bda != 0 {
                        table.count
                    } else {
                        0
                    };
                    t.src2 = Addr::split(table.bound);
                }
                self.dispatch_threads(cmd, &t, t.count, true);
            }
            if update_from != 0 {
                self.update_finish(cmd, layout, p);
            } else {
                self.finish_build(cmd, layout, p);
            }
        }
        Ok(())
    }

    /// Copies or compacts an XDXR acceleration structure (`CLONE` / `COMPACT`).
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering.
    pub unsafe fn record_copy(
        &self,
        cmd: vk::CommandBuffer,
        src_bda: u64,
        dst_bda: u64,
        max_bytes: u64,
    ) -> Result<(), ReplayError> {
        if src_bda == 0 || dst_bda == 0 || max_bytes < u64::from(XDXR_HEADER_BYTES) {
            return Err(ReplayError::InvalidArgument("invalid XDXR copy args".into()));
        }
        if src_bda == dst_bda {
            return Ok(());
        }
        let p = XdxrPush {
            mode: MODE_COPY_AS,
            src0: Addr::split(src_bda),
            dst: Addr::split(dst_bda),
            count: (max_bytes.min(u64::from(u32::MAX)) / 4) as u32,
            ..XdxrPush::default()
        };
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.pre_build_barrier(cmd);
            self.dispatch_threads(cmd, &p, p.count, false);
        }
        Ok(())
    }

    /// Writes the 8-byte `CURRENT_SIZE` / `COMPACTED_SIZE` postbuild info of `src_bda` to `dst_bda`.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering.
    pub unsafe fn record_postbuild(
        &self,
        cmd: vk::CommandBuffer,
        src_bda: u64,
        dst_bda: u64,
    ) -> Result<(), ReplayError> {
        if src_bda == 0 || dst_bda == 0 {
            return Err(ReplayError::InvalidArgument(
                "invalid XDXR postbuild BDA".into(),
            ));
        }
        let p = XdxrPush {
            mode: MODE_POSTBUILD,
            src0: Addr::split(src_bda),
            dst: Addr::split(dst_bda),
            count: 1,
            ..XdxrPush::default()
        };
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.compute_barrier(cmd);
            self.dispatch_threads(cmd, &p, 1, false);
        }
        Ok(())
    }

    unsafe fn pre_build_barrier(&self, cmd: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        let dep = vk::DependencyInfo::default().memory_barriers(&b);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.device.raw().cmd_pipeline_barrier2(cmd, &dep) };
    }

    unsafe fn compute_barrier(&self, cmd: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        let dep = vk::DependencyInfo::default().memory_barriers(&b);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.device.raw().cmd_pipeline_barrier2(cmd, &dep) };
    }

    unsafe fn dispatch_groups(&self, cmd: vk::CommandBuffer, p: &XdxrPush, groups: u32, barrier: bool) {
        if groups == 0 {
            return;
        }
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.pipeline.dispatch(cmd, as_bytes(p), groups, 1, 1);
            if barrier {
                self.compute_barrier(cmd);
            }
        }
    }

    unsafe fn dispatch_threads(&self, cmd: vk::CommandBuffer, p: &XdxrPush, threads: u32, barrier: bool) {
        if threads == 0 {
            return;
        }
        let groups = threads.div_ceil(64);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.dispatch_groups(cmd, p, groups, barrier) };
    }

    unsafe fn begin_init(&self, cmd: vk::CommandBuffer, l: XdxrLayout, p: XdxrPush) {
        let mut init = p;
        init.mode = MODE_INIT;
        init.count = l.parent_entries.max(16);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.dispatch_threads(cmd, &init, init.count, true) };
    }

    unsafe fn refit_begin(&self, cmd: vk::CommandBuffer, l: XdxrLayout, p: XdxrPush, source: u64) {
        let dst = (u64::from(p.dst.hi) << 32) | u64::from(p.dst.lo);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            if source != dst {
                let mut c = p;
                c.mode = MODE_COPY_AS;
                c.count = l.size / 4;
                c.src0 = Addr::split(source);
                self.dispatch_threads(cmd, &c, c.count, true);
            }
            let mut k = p;
            k.mode = MODE_CHECK;
            k.count = 1;
            self.dispatch_threads(cmd, &k, 1, true);
            let mut init = p;
            init.flags |= FLAG_IF_BUILD;
            init.mode = MODE_INIT;
            init.count = l.parent_entries.max(16);
            self.dispatch_threads(cmd, &init, init.count, true);
        }
    }

    unsafe fn update_finish(&self, cmd: vk::CommandBuffer, l: XdxrLayout, p: XdxrPush) {
        let mut r = p;
        r.flags |= FLAG_IF_REFIT;
        let mut b = p;
        b.flags |= FLAG_IF_BUILD;
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.refit_finish(cmd, l, r, true);
            self.finish_build(cmd, l, b);
        }
    }

    unsafe fn refit_finish(
        &self,
        cmd: vk::CommandBuffer,
        l: XdxrLayout,
        p: XdxrPush,
        barrier_after: bool,
    ) {
        let mut c = p;
        c.mode = MODE_CLEAR;
        c.count = l.nodes;
        let mut h = p;
        h.mode = MODE_HEADER;
        h.count = 1;
        h.arg2 = 1;
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            self.dispatch_threads(cmd, &c, c.count, true);
            self.propagate(cmd, l, p, true);
            self.dispatch_threads(cmd, &h, 1, barrier_after);
        }
    }

    unsafe fn propagate(&self, cmd: vk::CommandBuffer, l: XdxrLayout, p: XdxrPush, update: bool) {
        if l.elements == 0 {
            return;
        }
        let mut b = p;
        b.mode = MODE_PROPAGATE;
        b.count = l.elements;
        b.arg2 = u32::from(update);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { self.dispatch_threads(cmd, &b, b.count, true) };
    }

    unsafe fn finish_build(&self, cmd: vk::CommandBuffer, l: XdxrLayout, p: XdxrPush) {
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            if l.sort_size > 0 {
                let mut m = p;
                m.mode = MODE_MORTON;
                m.count = l.sort_size;
                self.dispatch_threads(cmd, &m, m.count, true);
            }
            if l.sort_size > 1 && l.sort_size <= XdxrLayout::SMALL_SORT_MAX {
                let mut s = p;
                s.mode = MODE_SMALL_SORT;
                self.dispatch_groups(cmd, &s, 1, true);
            } else if l.sort_size > 1 {
                let sort_tiles = l.tiles();
                for pass in 0..XdxrLayout::RADIX_PASSES {
                    let mut s = p;
                    s.first = pass;
                    s.mode = MODE_RADIX_COUNT;
                    self.dispatch_groups(cmd, &s, sort_tiles, true);
                    s.mode = MODE_RADIX_SCAN;
                    self.dispatch_groups(cmd, &s, 1, true);
                    s.mode = MODE_RADIX_SCATTER;
                    self.dispatch_groups(cmd, &s, sort_tiles, true);
                }
            }
            if l.inner() > 0 {
                let inner_tiles = l.kept_tiles();
                let mut t = p;
                t.mode = MODE_KARRAS;
                t.count = l.inner();
                self.dispatch_threads(cmd, &t, t.count, true);
                t.mode = MODE_KEPT;
                self.dispatch_groups(cmd, &t, inner_tiles, true);
                t.mode = MODE_KEPT_SCAN;
                self.dispatch_groups(cmd, &t, 1, true);
                t.mode = MODE_KEPT_INDEX;
                self.dispatch_groups(cmd, &t, inner_tiles, true);
            }
            let mut n = p;
            n.mode = MODE_NODES;
            n.count = l.inner().max(1);
            self.dispatch_threads(cmd, &n, n.count, true);
            self.propagate(cmd, l, p, false);
            let mut h = p;
            h.mode = MODE_HEADER;
            h.count = 1;
            self.dispatch_threads(cmd, &h, 1, false);
        }
    }
}

fn base_push(l: XdxrLayout, dst: u64, scratch: u64) -> XdxrPush {
    XdxrPush {
        dst: Addr::split(dst),
        scratch: Addr::split(scratch),
        elements: l.elements,
        sort_size: l.sort_size,
        elements_off: l.elements_off,
        nodes_off: l.nodes_off,
        parents_off: l.parents_off,
        total_size: l.size,
        flags: (if l.is_tlas { FLAG_TLAS } else { 0 }) | (if l.box16 { FLAG_BOX16 } else { 0 }),
        arg0: l.nodes,
        ..XdxrPush::default()
    }
}


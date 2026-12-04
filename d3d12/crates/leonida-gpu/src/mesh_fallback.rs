//! `D3D12-MESH-COMPUTE-FALLBACK` as it is recorded on a command list: the
//! mesh program as compute writing each group's outputs to the mesh buffer
//! (`leonida_shader::emit::MESH_OUT_BYTES`), then a triangle list drawn
//! from them through the pass-through vertex shader
//! (`leonida_shader::emit::mesh_vs`). The draw path binds the pipelines and
//! the title's root arguments (`crate::draw`); what is recorded between and
//! after them is here, so a test records the same commands on a device of
//! its own.
//!
//! The buffer starts and ends each run in the common state, so every list,
//! and every run in one list, finds it there.

use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, ID3D12CommandSignature, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList2, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::transition;

/// One run of a mesh pipeline as compute and a triangle list.
pub(crate) struct MeshRun<'a> {
    pub(crate) list: &'a ID3D12GraphicsCommandList,
    /// The mesh buffer, in the common state.
    pub(crate) buffer: &'a ID3D12Resource,
    /// The compute pipeline's root UAV the groups write to.
    pub(crate) out_param: u32,
    /// The graphics pipeline's root SRV the vertex shader reads.
    pub(crate) in_param: u32,
    pub(crate) max_primitives: u32,
    /// Instances from this one on would read the sink slot
    /// (`MeshOut::groups_cap`).
    pub(crate) groups_cap: u32,
    /// The topology the list has again after the draw (the title's, for its
    /// next draw); `None` leaves the triangle list.
    pub(crate) restore: Option<D3D_PRIMITIVE_TOPOLOGY>,
}

impl MeshRun<'_> {
    /// `x` groups, the compute pipeline and its root arguments bound:
    /// dispatches them, then `graphics` binds the graphics pipeline and its
    /// root arguments (false: nothing is drawn) and the groups are drawn,
    /// one instance a group up to the cap. Whether it drew.
    ///
    /// # Safety
    /// An open list with the compute pipeline bound; live resources.
    pub(crate) unsafe fn direct(&self, x: u32, graphics: impl FnOnce() -> bool) -> bool {
        let n = x.min(65_535);
        if n == 0 {
            return true;
        }
        let (l, buffer) = (self.list, self.buffer);
        // SAFETY: as the caller promises.
        unsafe {
            l.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            l.SetComputeRootUnorderedAccessView(self.out_param, buffer.GetGPUVirtualAddress());
            l.Dispatch(n, 1, 1);
            l.ResourceBarrier(&[transition(
                buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        let drawn = graphics();
        // SAFETY: as above, the graphics pipeline bound when `drawn`.
        unsafe {
            if drawn {
                self.draw_from_buffer(|l| l.DrawInstanced(self.max_primitives * 3, n.min(self.groups_cap), 0, 0));
            }
            l.ResourceBarrier(&[transition(
                buffer,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        drawn
    }

    /// One indirect record, the compute pipeline and its root arguments
    /// bound: the record at `arguments` (a dispatch's `(x, y, z)` with the
    /// title's stride, in `dispatch`) runs as recorded, or not at all when
    /// the count at `count` is 0. Each group raises the instance count in
    /// the buffer's header, which is written first ([3 * max_primitives, 0,
    /// 0, 0]), and the draw (`draw`, of 16-byte records) reads the header.
    /// `graphics` as for [`Self::direct`]. Whether it drew; `None` on a
    /// list without `WriteBufferImmediate`.
    ///
    /// # Safety
    /// As [`Self::direct`]; the argument and count buffers in the indirect
    /// argument state.
    pub(crate) unsafe fn indirect(
        &self,
        dispatch: &ID3D12CommandSignature,
        draw: &ID3D12CommandSignature,
        (arguments, at): (&ID3D12Resource, u64),
        count: Option<(&ID3D12Resource, u64)>,
        graphics: impl FnOnce() -> bool,
    ) -> Option<bool> {
        let (l, buffer) = (self.list, self.buffer);
        let l2 = l.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        // SAFETY: as the caller promises.
        unsafe {
            let va = buffer.GetGPUVirtualAddress();
            l.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            let header = [self.max_primitives * 3, 0, 0, 0];
            let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = header
                .iter()
                .enumerate()
                .map(|(k, &value)| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: va + 4 * k as u64, Value: value })
                .collect();
            l2.WriteBufferImmediate(params.len() as u32, params.as_ptr(), None);
            l.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            l.SetComputeRootUnorderedAccessView(self.out_param, va);
            l.ExecuteIndirect(dispatch, 1, arguments, at, count.map(|c| c.0), count.map_or(0, |c| c.1));
            l.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read)]);
        }
        let drawn = graphics();
        // SAFETY: as above, the graphics pipeline bound when `drawn`.
        unsafe {
            if drawn {
                self.draw_from_buffer(|l| l.ExecuteIndirect(draw, 1, buffer, 0, None, 0));
            }
            l.ResourceBarrier(&[transition(buffer, read, D3D12_RESOURCE_STATE_COMMON)]);
        }
        Some(drawn)
    }

    /// The draw itself: the buffer as the vertex shader's root SRV, a
    /// triangle list, then the topology to restore.
    unsafe fn draw_from_buffer(&self, draw: impl FnOnce(&ID3D12GraphicsCommandList)) {
        let l = self.list;
        // SAFETY: an open list with the graphics pipeline bound.
        unsafe {
            l.SetGraphicsRootShaderResourceView(self.in_param, self.buffer.GetGPUVirtualAddress());
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            draw(l);
            if let Some(t) = self.restore {
                l.IASetPrimitiveTopology(t);
            }
        }
    }
}

#[cfg(test)]
mod tests;

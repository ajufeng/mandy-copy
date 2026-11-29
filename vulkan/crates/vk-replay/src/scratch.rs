//! Zero-allocation steady-state reusable scratch storage (`EmitScratch`) for Vulkan command
//! replay.
//!
//! All temporary slices required when encoding `vkCmdBeginRendering`, `vkCmdSetViewport`,
//! `vkCmdSetScissor`, `vkCmdBindVertexBuffers`, `vkCmdPipelineBarrier2`, and
//! `vkCmdClearAttachments` are pre-allocated and cleared in place via `Vec::clear()`, avoiding
//! per-draw or per-command heap allocations in steady state.

use ash::vk;
use vk_cmd_ir::{MAX_RENDER_TARGETS, MAX_SCISSORS, MAX_VERTEX_BUFFERS, MAX_VIEWPORTS};

/// Reusable per-recorder scratch buffers for zero-allocation steady-state Vulkan encoding.
#[derive(Debug)]
pub struct EmitScratch {
    /// Dynamic rendering color attachment array (up to `MAX_RENDER_TARGETS`).
    pub color_attachments: Vec<vk::RenderingAttachmentInfo<'static>>,
    /// Viewport conversion buffer (up to `MAX_VIEWPORTS`).
    pub viewports: Vec<vk::Viewport>,
    /// Scissor rect conversion buffer (up to `MAX_SCISSORS`).
    pub scissors: Vec<vk::Rect2D>,
    /// Vertex buffer handle scratch (up to `MAX_VERTEX_BUFFERS`).
    pub vb_buffers: Vec<vk::Buffer>,
    /// Vertex buffer offset scratch (up to `MAX_VERTEX_BUFFERS`).
    pub vb_offsets: Vec<vk::DeviceSize>,
    /// Vertex buffer size scratch for `vkCmdBindVertexBuffers2`.
    pub vb_sizes: Vec<vk::DeviceSize>,
    /// Vertex buffer stride scratch for `vkCmdBindVertexBuffers2`.
    pub vb_strides: Vec<vk::DeviceSize>,
    /// `sync2` global memory barrier scratch.
    pub memory_barriers: Vec<vk::MemoryBarrier2<'static>>,
    /// `sync2` buffer memory barrier scratch.
    pub buffer_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    /// `sync2` image memory barrier scratch.
    pub image_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// `vkCmdClearAttachments` attachment descriptors.
    pub clear_attachments: Vec<vk::ClearAttachment>,
    /// `vkCmdClearAttachments` clear rects.
    pub clear_rects: Vec<vk::ClearRect>,
    /// Reusable push-constant staging buffer (up to 160 bytes = 40 dwords).
    pub push_constants: [u32; 40],
}

impl Default for EmitScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl EmitScratch {
    /// Pre-allocates all scratch vectors to standard D3D12-X hardware limits so steady-state
    /// replay executes with zero heap allocations.
    pub fn new() -> Self {
        Self {
            color_attachments: Vec::with_capacity(MAX_RENDER_TARGETS),
            viewports: Vec::with_capacity(MAX_VIEWPORTS),
            scissors: Vec::with_capacity(MAX_SCISSORS),
            vb_buffers: Vec::with_capacity(MAX_VERTEX_BUFFERS),
            vb_offsets: Vec::with_capacity(MAX_VERTEX_BUFFERS),
            vb_sizes: Vec::with_capacity(MAX_VERTEX_BUFFERS),
            vb_strides: Vec::with_capacity(MAX_VERTEX_BUFFERS),
            memory_barriers: Vec::with_capacity(16),
            buffer_barriers: Vec::with_capacity(16),
            image_barriers: Vec::with_capacity(32),
            clear_attachments: Vec::with_capacity(MAX_RENDER_TARGETS + 1),
            clear_rects: Vec::with_capacity(16),
            push_constants: [0u32; 40],
        }
    }

    /// Clears all scratch slices while preserving their allocated capacity.
    #[inline]
    pub fn clear_all(&mut self) {
        self.color_attachments.clear();
        self.viewports.clear();
        self.scissors.clear();
        self.vb_buffers.clear();
        self.vb_offsets.clear();
        self.vb_sizes.clear();
        self.vb_strides.clear();
        self.memory_barriers.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
        self.clear_attachments.clear();
        self.clear_rects.clear();
    }

    /// Clears only the `sync2` barrier vectors while preserving capacity.
    #[inline]
    pub fn clear_barriers(&mut self) {
        self.memory_barriers.clear();
        self.buffer_barriers.clear();
        self.image_barriers.clear();
    }

    /// Clears only vertex-buffer binding scratch vectors while preserving capacity.
    #[inline]
    pub fn clear_vertex_buffers(&mut self) {
        self.vb_buffers.clear();
        self.vb_offsets.clear();
        self.vb_sizes.clear();
        self.vb_strides.clear();
    }

    /// Returns push-constant staging bytes for `byte_len` (clamped to `<= 160`).
    #[inline]
    pub fn push_constant_bytes(&self, byte_len: usize) -> &[u8] {
        let len = byte_len.min(std::mem::size_of_val(&self.push_constants));
        // SAFETY: `[u32; 40]` is initialized, contiguous, and valid to view as `u8` bytes.
        unsafe { std::slice::from_raw_parts(self.push_constants.as_ptr().cast::<u8>(), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emit_scratch_retains_capacity_across_clears() {
        let mut s = EmitScratch::new();
        let vp_cap = s.viewports.capacity();
        let bar_cap = s.image_barriers.capacity();
        assert!(vp_cap >= MAX_VIEWPORTS);
        assert!(bar_cap >= 32);

        for _ in 0..100 {
            s.clear_all();
            s.viewports.push(vk::Viewport::default());
            s.scissors.push(vk::Rect2D::default());
            s.color_attachments
                .push(vk::RenderingAttachmentInfo::default());
            s.memory_barriers.push(vk::MemoryBarrier2::default());
            s.image_barriers.push(vk::ImageMemoryBarrier2::default());
            s.clear_attachments.push(vk::ClearAttachment::default());
            s.clear_rects.push(vk::ClearRect::default());
        }
        assert_eq!(s.viewports.capacity(), vp_cap);
        assert_eq!(s.image_barriers.capacity(), bar_cap);
    }
}

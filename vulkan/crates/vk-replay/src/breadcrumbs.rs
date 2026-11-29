//! Legal diagnostic breadcrumbs for GPU hang & fault post-mortem (v4.1 §1.6).
//!
//! Strictly capability-driven via enabled Vulkan device extensions (ZERO PCI vendor IDs or
//! vendor names anywhere in `src/`):
//! - Uses `VK_AMD_buffer_marker` (`vkCmdWriteBufferMarker2AMD`, falling back to
//!   `vkCmdWriteBufferMarkerAMD`) when enabled on the device.
//! - Uses `VK_NV_device_diagnostic_checkpoints` (`vkCmdSetCheckpointNV`) when enabled.
//! - Both extensions are explicitly **legal inside dynamic rendering** (`renderpass="both"` in
//!   the Vulkan specification) — **NEVER uses `vkCmdFillBuffer` inside dynamic rendering!**
//! - Always maintains a lock-free fixed-capacity CPU ring buffer (`BreadcrumbRing`) recording
//!   recent dispatches and draws as a portable fallback and sequence-number lookup table.

use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use vk_backend::{QueueRole, VulkanDevice};
use vk_cmd_ir::PipelineId;

use crate::error::ReplayError;
use crate::gpu_alloc::OwnedBdaBuffer;

/// Number of entries in the lock-free CPU diagnostic ring buffer (power of two).
pub const BREADCRUMB_RING_CAPACITY: usize = 4096;
/// Number of queue marker slots (`started`, `finished` u32 pair per queue role).
const MARKER_SLOT_COUNT: usize = 8;
/// Byte size of one marker slot (`started: u32`, `finished: u32`).
const MARKER_SLOT_BYTES: u64 = 8;

/// Kind of recorded GPU work item tracked by [`BreadcrumbTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BreadcrumbKind {
    Empty = 0,
    Draw = 1,
    DrawIndexed = 2,
    DrawIndirect = 3,
    Dispatch = 4,
    DispatchMesh = 5,
    DispatchIndirect = 6,
    Copy = 7,
    Clear = 8,
    XdxrBuild = 9,
}

impl BreadcrumbKind {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Draw,
            2 => Self::DrawIndexed,
            3 => Self::DrawIndirect,
            4 => Self::Dispatch,
            5 => Self::DispatchMesh,
            6 => Self::DispatchIndirect,
            7 => Self::Copy,
            8 => Self::Clear,
            9 => Self::XdxrBuild,
            _ => Self::Empty,
        }
    }
}

/// Snapshot of a single entry from the lock-free CPU breadcrumb ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BreadcrumbEntry {
    pub seq: u64,
    pub queue_index: u8,
    pub kind: BreadcrumbKind,
    pub list_generation: u64,
    pub command_index: u32,
    pub pipeline_id: PipelineId,
    pub arg0: u32,
    pub arg1: u32,
}

/// Lock-free seqlock slot in [`BreadcrumbRing`]: `version` is odd while a write is in progress
/// and even when quiescent, preventing torn reads on concurrent wraparound.
struct AtomicBreadcrumbSlot {
    /// Seqlock generation counter (odd = writer active, even = quiescent).
    version: AtomicU64,
    seq: AtomicU64,
    list_generation: AtomicU64,
    pipeline_id: AtomicU64,
    /// Packed `(command_index << 16) | (kind << 8) | queue_index`.
    meta: AtomicU64,
    args: AtomicU64,
}

impl AtomicBreadcrumbSlot {
    const fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            list_generation: AtomicU64::new(0),
            pipeline_id: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            args: AtomicU64::new(0),
        }
    }
}

/// Lock-free fixed-capacity CPU ring buffer recording the most recent GPU draws and dispatches.
pub struct BreadcrumbRing {
    next_seq: AtomicU64,
    slots: Box<[AtomicBreadcrumbSlot]>,
}

impl Default for BreadcrumbRing {
    fn default() -> Self {
        Self::new()
    }
}

impl BreadcrumbRing {
    /// Creates an empty lock-free ring buffer of [`BREADCRUMB_RING_CAPACITY`] entries.
    pub fn new() -> Self {
        let mut slots = Vec::with_capacity(BREADCRUMB_RING_CAPACITY);
        for _ in 0..BREADCRUMB_RING_CAPACITY {
            slots.push(AtomicBreadcrumbSlot::new());
        }
        Self {
            next_seq: AtomicU64::new(1),
            slots: slots.into_boxed_slice(),
        }
    }

    /// Records an entry lock-freely and returns its unique monotonic sequence number (`>= 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &self,
        queue_role: QueueRole,
        kind: BreadcrumbKind,
        list_generation: u64,
        command_index: u32,
        pipeline_id: PipelineId,
        arg0: u32,
        arg1: u32,
    ) -> u64 {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let idx = (seq as usize) & (BREADCRUMB_RING_CAPACITY - 1);
        let slot = &self.slots[idx];
        let q_idx = queue_role_slot(queue_role) as u64;
        let meta = (u64::from(command_index) << 16) | ((kind as u64) << 8) | (q_idx & 0xFF);
        let args = u64::from(arg0) | (u64::from(arg1) << 32);

        // Acquire the seqlock by advancing an even version to odd.
        let v = loop {
            let cur = slot.version.load(Ordering::Acquire);
            if (cur & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if slot
                .version
                .compare_exchange_weak(cur, cur.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break cur;
            }
        };
        std::sync::atomic::fence(Ordering::Release);
        slot.seq.store(seq, Ordering::Relaxed);
        slot.list_generation.store(list_generation, Ordering::Relaxed);
        slot.pipeline_id.store(pipeline_id.0, Ordering::Relaxed);
        slot.meta.store(meta, Ordering::Relaxed);
        slot.args.store(args, Ordering::Relaxed);
        // Publish completed write by advancing version to the next even number.
        slot.version.store(v.wrapping_add(2), Ordering::Release);
        seq
    }

    /// Reads the latest sequence number issued (`0` if empty).
    #[inline]
    pub fn latest_seq(&self) -> u64 {
        self.next_seq.load(Ordering::Acquire).saturating_sub(1)
    }

    /// Reads the ring slot corresponding to `seq` via seqlock validation (returns `None` if
    /// overwritten or concurrently being updated, guaranteeing zero torn reads).
    pub fn get(&self, seq: u64) -> Option<BreadcrumbEntry> {
        if seq == 0 {
            return None;
        }
        let idx = (seq as usize) & (BREADCRUMB_RING_CAPACITY - 1);
        let slot = &self.slots[idx];
        let v1 = slot.version.load(Ordering::Acquire);
        if (v1 & 1) != 0 {
            return None;
        }
        let stored_seq = slot.seq.load(Ordering::Relaxed);
        let list_generation = slot.list_generation.load(Ordering::Relaxed);
        let pipeline_id = PipelineId(slot.pipeline_id.load(Ordering::Relaxed));
        let meta = slot.meta.load(Ordering::Relaxed);
        let args = slot.args.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        let v2 = slot.version.load(Ordering::Relaxed);
        if v1 != v2 || stored_seq != seq {
            return None;
        }
        Some(BreadcrumbEntry {
            seq,
            queue_index: (meta & 0xFF) as u8,
            kind: BreadcrumbKind::from_u8(((meta >> 8) & 0xFF) as u8),
            list_generation,
            command_index: (meta >> 16) as u32,
            pipeline_id,
            arg0: args as u32,
            arg1: (args >> 32) as u32,
        })
    }

    /// Collects up to `limit` most recent entries in newest-first order.
    pub fn recent(&self, limit: usize) -> Vec<BreadcrumbEntry> {
        let latest = self.latest_seq();
        let count = (limit.min(BREADCRUMB_RING_CAPACITY) as u64).min(latest);
        let mut out = Vec::with_capacity(count as usize);
        for offset in 0..count {
            if let Some(entry) = self.get(latest - offset) {
                out.push(entry);
            }
        }
        out
    }
}

/// Active GPU-side breadcrumb mechanism selected strictly from enabled device extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBreadcrumbBackend {
    /// `VK_AMD_buffer_marker` (`vkCmdWriteBufferMarker2AMD` / `vkCmdWriteBufferMarkerAMD`).
    BufferMarker,
    /// `VK_NV_device_diagnostic_checkpoints` (`vkCmdSetCheckpointNV`).
    DiagnosticCheckpoints,
    /// Portable lock-free CPU ring buffer only (no GPU marker extension enabled).
    CpuRingOnly,
}

/// Readback pair `(started_seq_lo32, finished_seq_lo32)` from the GPU marker buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueMarkerPair {
    pub started: u32,
    pub finished: u32,
}

struct BufferMarkerFns {
    write_marker2: Option<vk::PFN_vkCmdWriteBufferMarker2AMD>,
    write_marker: Option<vk::PFN_vkCmdWriteBufferMarkerAMD>,
}

/// Legal diagnostic breadcrumb recorder usable **both inside and outside dynamic rendering**.
pub struct BreadcrumbTracker {
    backend: GpuBreadcrumbBackend,
    buffer_marker: Option<BufferMarkerFns>,
    marker_buffer: Option<OwnedBdaBuffer>,
    set_checkpoint: Option<vk::PFN_vkCmdSetCheckpointNV>,
    ring: BreadcrumbRing,
}

// SAFETY: Vulkan function pointers and `OwnedBdaBuffer` are thread-safe to share; marker writes
// record into caller-owned `VkCommandBuffer`s.
unsafe impl Send for BreadcrumbTracker {}
// SAFETY: Shared access only reads immutable handles/function pointers and uses atomics.
unsafe impl Sync for BreadcrumbTracker {}

impl BreadcrumbTracker {
    /// Probes enabled extensions on `device` (never checking PCI vendor IDs or names) and
    /// initializes the highest-fidelity legal breadcrumb backend available.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, ReplayError> {
        let enabled = device.enabled_extensions();
        let has_buffer_marker = enabled
            .iter()
            .any(|e| e == cstr_to_str(vk::AMD_BUFFER_MARKER_NAME));
        let has_checkpoints = enabled
            .iter()
            .any(|e| e == cstr_to_str(vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME));

        let instance = device.instance().raw();
        let raw_dev = device.raw().handle();

        let mut backend = GpuBreadcrumbBackend::CpuRingOnly;
        let mut buffer_marker = None;
        let mut marker_buffer = None;
        let mut set_checkpoint = None;

        if has_buffer_marker {
            // SAFETY: Extension `VK_AMD_buffer_marker` is enabled on `raw_dev`.
            let pfn2 = unsafe {
                instance.get_device_proc_addr(raw_dev, c"vkCmdWriteBufferMarker2AMD".as_ptr())
            };
            // SAFETY: Extension `VK_AMD_buffer_marker` is enabled on `raw_dev`.
            let pfn1 = unsafe {
                instance.get_device_proc_addr(raw_dev, c"vkCmdWriteBufferMarkerAMD".as_ptr())
            };
            let write_marker2: Option<vk::PFN_vkCmdWriteBufferMarker2AMD> = pfn2.map(|f| {
                // SAFETY: Vulkan spec defines `vkCmdWriteBufferMarker2AMD` with this signature.
                unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn(),
                        vk::PFN_vkCmdWriteBufferMarker2AMD,
                    >(f)
                }
            });
            let write_marker: Option<vk::PFN_vkCmdWriteBufferMarkerAMD> = pfn1.map(|f| {
                // SAFETY: Vulkan spec defines `vkCmdWriteBufferMarkerAMD` with this signature.
                unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn(),
                        vk::PFN_vkCmdWriteBufferMarkerAMD,
                    >(f)
                }
            });
            if write_marker2.is_some() || write_marker.is_some() {
                let mut buf = OwnedBdaBuffer::new(
                    Arc::clone(&device),
                    MARKER_SLOT_COUNT as u64 * MARKER_SLOT_BYTES,
                    vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                )?;
                let zeros = [0u8; MARKER_SLOT_COUNT * MARKER_SLOT_BYTES as usize];
                buf.write_bytes(0, &zeros)?;
                buffer_marker = Some(BufferMarkerFns {
                    write_marker2,
                    write_marker,
                });
                marker_buffer = Some(buf);
                backend = GpuBreadcrumbBackend::BufferMarker;
            }
        }
        if backend == GpuBreadcrumbBackend::CpuRingOnly && has_checkpoints {
            // SAFETY: Extension `VK_NV_device_diagnostic_checkpoints` is enabled on `raw_dev`.
            let pfn =
                unsafe { instance.get_device_proc_addr(raw_dev, c"vkCmdSetCheckpointNV".as_ptr()) };
            if let Some(f) = pfn {
                // SAFETY: Vulkan spec defines `vkCmdSetCheckpointNV` with this signature.
                set_checkpoint = Some(unsafe {
                    std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdSetCheckpointNV>(
                        f,
                    )
                });
                backend = GpuBreadcrumbBackend::DiagnosticCheckpoints;
            }
        }

        Ok(Self {
            backend,
            buffer_marker,
            marker_buffer,
            set_checkpoint,
            ring: BreadcrumbRing::new(),
        })
    }

    #[inline]
    pub fn backend(&self) -> GpuBreadcrumbBackend {
        self.backend
    }

    #[inline]
    pub fn ring(&self) -> &BreadcrumbRing {
        &self.ring
    }

    /// Marks the START of a GPU work item (legal **both inside and outside dynamic rendering**).
    ///
    /// Returns the monotonic breadcrumb sequence number `seq`.
    ///
    /// # Safety
    /// `cmd` must be recording (either inside or outside dynamic rendering).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mark_begin(
        &self,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        kind: BreadcrumbKind,
        list_generation: u64,
        command_index: u32,
        pipeline_id: PipelineId,
        arg0: u32,
        arg1: u32,
    ) -> u64 {
        let seq = self.ring.push(
            queue_role,
            kind,
            list_generation,
            command_index,
            pipeline_id,
            arg0,
            arg1,
        );
        // SAFETY: Caller guarantees `cmd` is recording; both marker extensions are legal inside
        // and outside dynamic rendering (`renderpass="both"`).
        unsafe {
            self.emit_gpu_marker(cmd, queue_role, seq, false);
        }
        seq
    }

    /// Marks the END of a GPU work item (legal **both inside and outside dynamic rendering**).
    ///
    /// # Safety
    /// `cmd` must be recording (either inside or outside dynamic rendering).
    pub unsafe fn mark_end(&self, cmd: vk::CommandBuffer, queue_role: QueueRole, seq: u64) {
        // SAFETY: Caller guarantees `cmd` is recording; both marker extensions are legal inside
        // and outside dynamic rendering.
        unsafe {
            self.emit_gpu_marker(cmd, queue_role, seq, true);
        }
    }

    unsafe fn emit_gpu_marker(
        &self,
        cmd: vk::CommandBuffer,
        queue_role: QueueRole,
        seq: u64,
        finished: bool,
    ) {
        let seq_lo = seq as u32;
        match self.backend {
            GpuBreadcrumbBackend::BufferMarker => {
                if let (Some(fns), Some(buf)) = (&self.buffer_marker, &self.marker_buffer) {
                    let slot = queue_role_slot(queue_role) as u64;
                    let offset = slot * MARKER_SLOT_BYTES + if finished { 4 } else { 0 };
                    if let Some(write2) = fns.write_marker2 {
                        let stage = if finished {
                            vk::PipelineStageFlags2::BOTTOM_OF_PIPE
                        } else {
                            vk::PipelineStageFlags2::TOP_OF_PIPE
                        };
                        // SAFETY: `buf.raw()` is live, `offset` is 4-byte aligned and in-bounds,
                        // and `vkCmdWriteBufferMarker2AMD` is legal inside and outside dynamic rendering.
                        unsafe { write2(cmd, stage, buf.raw(), offset, seq_lo) };
                    } else if let Some(write1) = fns.write_marker {
                        let stage = if finished {
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE
                        } else {
                            vk::PipelineStageFlags::TOP_OF_PIPE
                        };
                        // SAFETY: `buf.raw()` is live, `offset` is 4-byte aligned and in-bounds,
                        // and `vkCmdWriteBufferMarkerAMD` is legal inside and outside dynamic rendering.
                        unsafe { write1(cmd, stage, buf.raw(), offset, seq_lo) };
                    }
                }
            }
            GpuBreadcrumbBackend::DiagnosticCheckpoints => {
                if let Some(set_cp) = self.set_checkpoint {
                    // Encode `(seq << 1) | finished` directly as an opaque non-null marker token
                    // (Vulkan spec: `pCheckpointMarker` is an opaque application value never
                    // dereferenced by the driver), keeping begin and end strictly distinct!
                    let encoded = (seq << 1) | u64::from(finished);
                    let ptr = encoded as usize as *const c_void;
                    // SAFETY: `pCheckpointMarker` is opaque and `vkCmdSetCheckpointNV` is legal
                    // both inside and outside dynamic rendering.
                    unsafe { set_cp(cmd, ptr) };
                }
            }
            GpuBreadcrumbBackend::CpuRingOnly => {}
        }
    }

    /// Reads the latest `(started, finished)` GPU marker values for `queue_role` when
    /// `GpuBreadcrumbBackend::BufferMarker` is active.
    pub fn read_queue_markers(&self, queue_role: QueueRole) -> Option<QueueMarkerPair> {
        let buf = self.marker_buffer.as_ref()?;
        let offset = queue_role_slot(queue_role) as u64 * MARKER_SLOT_BYTES;
        let bytes = buf.read_bytes(offset, 8).ok()?;
        let started = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
        let finished = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        Some(QueueMarkerPair { started, finished })
    }
}

#[inline]
fn queue_role_slot(role: QueueRole) -> usize {
    match role {
        QueueRole::Direct => 0,
        QueueRole::AsyncCompute => 1,
        QueueRole::AsyncCopy => 2,
        QueueRole::SparseBind => 3,
        QueueRole::Present => 4,
    }
}

#[inline]
fn cstr_to_str(c: &CStr) -> &str {
    c.to_str().unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_free_breadcrumb_ring_records_and_wraps_cleanly() {
        let ring = BreadcrumbRing::new();
        assert_eq!(ring.latest_seq(), 0);
        let s1 = ring.push(
            QueueRole::Direct,
            BreadcrumbKind::Draw,
            7,
            42,
            PipelineId(11),
            3,
            1,
        );
        assert_eq!(s1, 1);
        let e1 = ring.get(s1).expect("entry must exist");
        assert_eq!(e1.kind, BreadcrumbKind::Draw);
        assert_eq!(e1.list_generation, 7);
        assert_eq!(e1.command_index, 42);
        assert_eq!(e1.pipeline_id, PipelineId(11));
        assert_eq!(e1.arg0, 3);
        assert_eq!(e1.arg1, 1);

        // Wrap past capacity and verify old entry is evicted while newest stays intact.
        for i in 0..(BREADCRUMB_RING_CAPACITY + 10) {
            ring.push(
                QueueRole::AsyncCompute,
                BreadcrumbKind::Dispatch,
                9,
                i as u32,
                PipelineId(22),
                64,
                1,
            );
        }
        assert!(ring.get(s1).is_none(), "overwritten entry must return None");
        let latest = ring.latest_seq();
        let last = ring.get(latest).expect("latest entry must exist");
        assert_eq!(last.kind, BreadcrumbKind::Dispatch);
        assert_eq!(ring.recent(4).len(), 4);
    }
}

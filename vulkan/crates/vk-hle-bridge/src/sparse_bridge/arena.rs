//! Live capability-probed sparse BDA arena (`SingleBufferArena`, `ChunkedCaptureReplayArena`,
//! or `ChunkTableArena`).
//!
//! Zero vendor IDs or vendor names; arena strategy and chunking come strictly from probed Vulkan
//! capabilities (`maxBufferSize`, `sparseAddressSpaceSize`, `bufferDeviceAddressCaptureReplay`).
//! All sparse arena chunk `VkBuffer`s use `CONCURRENT` sharing across
//! `device.queues().unique_family_indices()` (when `> 1` family exists) for zero VVL ownership
//! transfer hazards across `Direct`, `AsyncCompute`, `AsyncCopy`, and `SparseBind`.

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::GpuVa;
use vk_memory::arena::chunk_table::ChunkTableArena;
use vk_memory::arena::chunked_capture_replay::ChunkedCaptureReplayArena;
use vk_memory::arena::single_buffer::SingleBufferArena;
use vk_memory::{
    ArenaAddressingKind, ArenaAddressingStrategy, ArenaCapabilities, ArenaChunkDesc,
    ArenaTranslation, MemoryError, select_arena_kind,
};
use vk_replay::ReplayBufferBinding;

use crate::error::BridgeError;

/// Minimum acceptable single-buffer sparse aperture during OOM halving (16 GiB).
const MIN_SPARSE_APERTURE_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// One live sparse `VkBuffer` chunk owned by [`LiveSparseArena`].
pub struct LiveSparseChunk {
    pub buffer: vk::Buffer,
    pub desc: ArenaChunkDesc,
}

/// Live capability-probed unified sparse BDA arena (`SingleBuffer`, `ChunkedCaptureReplay`, or `ChunkTable`).
pub struct LiveSparseArena {
    strategy: Box<dyn ArenaAddressingStrategy>,
    chunks: Vec<LiveSparseChunk>,
    capture_replay: bool,
}

impl LiveSparseArena {
    /// Creates a live sparse BDA arena on `device` from probed [`ArenaCapabilities`].
    pub fn new(
        device: &VulkanDevice,
        forced_arena_kind: Option<ArenaAddressingKind>,
    ) -> Result<Self, BridgeError> {
        let base_caps = device.arena_capabilities();
        let selected = select_arena_kind(&base_caps, forced_arena_kind)?;
        let families = device.queues().unique_family_indices();

        match selected {
            ArenaAddressingKind::SingleBuffer => {
                Self::create_single_buffer(device, &base_caps, &families)
            }
            ArenaAddressingKind::ChunkedCaptureReplay => {
                // Attempt capture-replay placement, halving aperture down to 16 GiB on collision,
                // then falling back cleanly to `ChunkTableArena` if the driver refuses placement.
                let mut attempt_caps = base_caps;
                for _ in 0..3 {
                    match Self::create_chunked_capture_replay(device, &attempt_caps, &families) {
                        Ok(arena) => return Ok(arena),
                        Err(err) => {
                            tracing::warn!(
                                aperture_gib = attempt_caps.target_aperture_bytes >> 30,
                                "ChunkedCaptureReplayArena attempt failed ({err}); retrying smaller/fallback"
                            );
                            let next = (attempt_caps.target_aperture_bytes / 2)
                                .max(MIN_SPARSE_APERTURE_BYTES);
                            if next == attempt_caps.target_aperture_bytes {
                                break;
                            }
                            attempt_caps.target_aperture_bytes = next;
                        }
                    }
                }
                if forced_arena_kind == Some(ArenaAddressingKind::ChunkedCaptureReplay) {
                    return Err(BridgeError::Memory(MemoryError::IncompatibleCapabilities(
                        "forced ChunkedCaptureReplayArena failed on this device".into(),
                    )));
                }
                Self::create_chunk_table(device, &base_caps, &families)
            }
            ArenaAddressingKind::ChunkTable => {
                Self::create_chunk_table(device, &base_caps, &families)
            }
        }
    }

    fn create_single_buffer(
        device: &VulkanDevice,
        caps: &ArenaCapabilities,
        families: &[u32],
    ) -> Result<Self, BridgeError> {
        let mut created: Vec<vk::Buffer> = Vec::new();
        let min_ap = MIN_SPARSE_APERTURE_BYTES.min(caps.target_aperture_bytes);
        let res = SingleBufferArena::try_create_with_probe(caps, min_ap, |size, usage, flags| {
            // Destroy any failed larger attempt before retrying halved size.
            for buf in created.drain(..) {
                // SAFETY: Unbound temporary sparse buffer created on `device`.
                unsafe { device.raw().destroy_buffer(buf, None) };
            }
            let (buf, bda) = create_sparse_chunk_buffer(device, size, usage, flags, None, families)?;
            created.push(buf);
            Ok(bda)
        });
        let arena = match res {
            Ok(a) => a,
            Err(err) => {
                for buf in created {
                    // SAFETY: Failed init cleanup on `device`.
                    unsafe { device.raw().destroy_buffer(buf, None) };
                }
                return Err(BridgeError::Memory(err));
            }
        };
        let chunks = created
            .into_iter()
            .zip(arena.chunks().iter().copied())
            .map(|(buffer, desc)| LiveSparseChunk { buffer, desc })
            .collect();
        Ok(Self {
            strategy: Box::new(arena),
            chunks,
            capture_replay: false,
        })
    }

    fn create_chunked_capture_replay(
        device: &VulkanDevice,
        caps: &ArenaCapabilities,
        families: &[u32],
    ) -> Result<Self, BridgeError> {
        let chunk_size = ChunkedCaptureReplayArena::compute_chunk_size(caps.max_buffer_size)?;
        let usable_sparse = caps
            .sparse_address_space_size
            .saturating_sub(caps.sparse_headroom_bytes);
        let desired = if caps.target_aperture_bytes > 0 {
            caps.target_aperture_bytes.min(usable_sparse)
        } else {
            usable_sparse
        };
        let total_bytes = (desired / chunk_size).max(1) * chunk_size;

        // Pass 1: try bottom-up placement (chunk 0 auto-placed, chunks 1..N ascending).
        let mut first_probe_bda = 0u64;
        match Self::try_chunked_with_base(device, caps, families, None, &mut first_probe_bda) {
            Ok(arena) => return Ok(arena),
            Err(err) => {
                tracing::debug!(
                    probe_bda = format_args!("{first_probe_bda:#x}"),
                    total_gib = total_bytes >> 30,
                    "ascending capture-replay placement collided ({err}); probing top-down aligned bases"
                );
            }
        }

        // Pass 2: top-down VA allocators (e.g. RADV) hand out the highest free slot for chunk 0,
        // so `probe_bda + chunk_size` hits the ceiling or prior allocations. Probe clean
        // `chunk_size`-aligned bases below `first_probe_bda`.
        let mut candidates: Vec<u64> = Vec::new();
        if first_probe_bda > total_bytes {
            let b1 = (first_probe_bda - total_bytes) & !(chunk_size - 1);
            if b1 >= chunk_size {
                candidates.push(b1);
            }
            if first_probe_bda > total_bytes.saturating_mul(2) {
                let b2 = (first_probe_bda - total_bytes.saturating_mul(2)) & !(chunk_size - 1);
                if b2 >= chunk_size && !candidates.contains(&b2) {
                    candidates.push(b2);
                }
            }
            let b3 = (first_probe_bda / 2) & !(chunk_size - 1);
            if b3 >= chunk_size && !candidates.contains(&b3) {
                candidates.push(b3);
            }
        }
        // Fallback well-aligned 64 GiB / 128 GiB / 256 GiB candidate bases inside 40-bit VA space.
        for fallback in [0x0020_0000_0000u64, 0x0040_0000_0000u64, 0x0010_0000_0000u64] {
            let aligned = fallback & !(chunk_size - 1);
            if aligned >= chunk_size
                && aligned.saturating_add(total_bytes) <= caps.sparse_address_space_size
                && !candidates.contains(&aligned)
            {
                candidates.push(aligned);
            }
        }

        let mut last_err: Option<BridgeError> = None;
        for base in candidates {
            let mut dummy = 0u64;
            match Self::try_chunked_with_base(device, caps, families, Some(base), &mut dummy) {
                Ok(arena) => return Ok(arena),
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err.unwrap_or(BridgeError::Memory(
            MemoryError::CaptureReplayMismatch {
                expected: first_probe_bda,
                actual: 0,
            },
        )))
    }

    fn try_chunked_with_base(
        device: &VulkanDevice,
        caps: &ArenaCapabilities,
        families: &[u32],
        base_override: Option<u64>,
        first_bda_out: &mut u64,
    ) -> Result<Self, BridgeError> {
        let mut created: Vec<vk::Buffer> = Vec::new();
        let res = ChunkedCaptureReplayArena::try_create(caps, None, |size, usage, flags, cap| {
            let effective_cap = cap.or(base_override);
            let (buf, bda) =
                create_sparse_chunk_buffer(device, size, usage, flags, effective_cap, families)?;
            if *first_bda_out == 0 {
                *first_bda_out = bda;
            }
            created.push(buf);
            Ok(bda)
        });
        let arena = match res {
            Ok(a) => a,
            Err(err) => {
                for buf in created {
                    // SAFETY: Destroys partially-created chunks after capture-replay failure.
                    unsafe { device.raw().destroy_buffer(buf, None) };
                }
                return Err(BridgeError::Memory(err));
            }
        };
        let chunks = created
            .into_iter()
            .zip(arena.chunks().iter().copied())
            .map(|(buffer, desc)| LiveSparseChunk { buffer, desc })
            .collect();
        Ok(Self {
            strategy: Box::new(arena),
            chunks,
            capture_replay: true,
        })
    }

    fn create_chunk_table(
        device: &VulkanDevice,
        caps: &ArenaCapabilities,
        families: &[u32],
    ) -> Result<Self, BridgeError> {
        let mut created: Vec<vk::Buffer> = Vec::new();
        let res = ChunkTableArena::try_create(caps, None, |size, usage, flags| {
            let (buf, bda) = create_sparse_chunk_buffer(device, size, usage, flags, None, families)?;
            created.push(buf);
            Ok(bda)
        });
        let arena = match res {
            Ok(a) => a,
            Err(err) => {
                for buf in created {
                    // SAFETY: Failed init cleanup on `device`.
                    unsafe { device.raw().destroy_buffer(buf, None) };
                }
                return Err(BridgeError::Memory(err));
            }
        };
        let chunks = created
            .into_iter()
            .zip(arena.chunks().iter().copied())
            .map(|(buffer, desc)| LiveSparseChunk { buffer, desc })
            .collect();
        Ok(Self {
            strategy: Box::new(arena),
            chunks,
            capture_replay: false,
        })
    }

    #[inline]
    pub fn kind(&self) -> ArenaAddressingKind {
        self.strategy.kind()
    }

    #[inline]
    pub fn heap_base(&self) -> u64 {
        self.strategy.heap_base()
    }

    #[inline]
    pub fn aperture_bytes(&self) -> u64 {
        self.strategy.aperture_bytes()
    }

    #[inline]
    pub fn capture_replay(&self) -> bool {
        self.capture_replay
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Translates `guest_va` into `(vk::Buffer, buffer_offset, device_address, chunk_size)`.
    pub fn translate(&self, guest_va: u64) -> Option<(vk::Buffer, ArenaTranslation, u64)> {
        let tr = self.strategy.translate_va(guest_va)?;
        let chunk = self.chunks.get(tr.chunk_index as usize)?;
        Some((chunk.buffer, tr, chunk.desc.size_bytes))
    }

    /// Exports all chunk bindings for [`vk_replay::ReplayResourceTable::set_sparse_arena_chunks`].
    pub fn replay_bindings(&self) -> Vec<ReplayBufferBinding> {
        self.chunks
            .iter()
            .map(|c| ReplayBufferBinding {
                buffer: c.buffer,
                offset: 0,
                size: c.desc.size_bytes,
                device_address: c.desc.device_address,
                guest_va: GpuVa(c.desc.guest_va_start),
            })
            .collect()
    }

    /// Destroys all sparse chunk `VkBuffer` handles (caller guarantees device idle).
    pub fn destroy(&mut self, device: &VulkanDevice) {
        for chunk in self.chunks.drain(..) {
            if chunk.buffer != vk::Buffer::null() {
                // SAFETY: Caller guarantees device idle and no live command buffers reference chunk.
                unsafe { device.raw().destroy_buffer(chunk.buffer, None) };
            }
        }
    }
}

fn create_sparse_chunk_buffer(
    device: &VulkanDevice,
    size: u64,
    usage: vk::BufferUsageFlags,
    flags: vk::BufferCreateFlags,
    capture_addr: Option<u64>,
    families: &[u32],
) -> Result<(vk::Buffer, u64), MemoryError> {
    let mut ci = vk::BufferCreateInfo::default()
        .flags(flags)
        .size(size)
        .usage(usage);
    if families.len() > 1 {
        ci = ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(families);
    } else {
        ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    let mut cap_info = vk::BufferOpaqueCaptureAddressCreateInfo::default();
    if let Some(addr) = capture_addr {
        cap_info = cap_info.opaque_capture_address(addr);
        ci = ci.push_next(&mut cap_info);
    }
    // SAFETY: `ci` is fully initialized with valid sparse buffer flags and queue family slice.
    let buf = unsafe { device.raw().create_buffer(&ci, None) }.map_err(|res| {
        if res == vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS {
            MemoryError::CaptureReplayMismatch {
                expected: capture_addr.unwrap_or(0),
                actual: 0,
            }
        } else {
            MemoryError::OutOfMemory("vkCreateBuffer(sparse_arena_chunk)")
        }
    })?;
    let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buf);
    // SAFETY: `buf` was created with `SHADER_DEVICE_ADDRESS` on `device`.
    let bda = unsafe { device.raw().get_buffer_device_address(&addr_info) };
    if bda == 0 {
        // SAFETY: Clean up invalid buffer before returning error.
        unsafe { device.raw().destroy_buffer(buf, None) };
        return Err(MemoryError::IncompatibleCapabilities(
            "vkGetBufferDeviceAddress returned 0 for sparse arena chunk".into(),
        ));
    }
    Ok((buf, bda))
}

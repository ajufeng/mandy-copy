//! Texture entry metadata, monotonic console-heap flag, residency bitmask helpers,
//! and eviction compatibility predicates (plan §3.4 & §3.10 #6–#7).

use smallvec::SmallVec;
use vk_cmd_ir::ResourceId;
use vk_memory::{FrameHandle, TextureId, TextureShape};

/// Computes the smallest mip index `m` such that every mip in `m..total_mips` is set
/// in `uploaded_mip_mask`. Returns `total_mips` when the coarsest mip is not yet resident.
#[inline]
pub const fn compute_lowest_resident_mip(total_mips: u32, uploaded_mip_mask: u32) -> u32 {
    if total_mips == 0 {
        return 0;
    }
    let mut lowest = total_mips;
    let mut m = total_mips;
    while m > 0 {
        let candidate = m - 1;
        if candidate < 32 && (uploaded_mip_mask & (1u32 << candidate)) != 0 {
            lowest = candidate;
            m = candidate;
        } else {
            break;
        }
    }
    lowest
}

/// Returns the bitmask of all valid mip indices `0..total_mips`.
#[inline]
pub const fn full_mip_mask(total_mips: u32) -> u32 {
    if total_mips == 0 {
        0
    } else if total_mips >= 32 {
        u32::MAX
    } else {
        (1u32 << total_mips) - 1
    }
}

/// Placement role of a registered texture entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureOwnership {
    /// CPU-authored / streamed title texture backed by guest memory pages.
    TitleCpu,
    /// GPU render target, depth/stencil target, UAV, or GPU copy destination.
    GpuOwned,
}

/// Notification emitted when VA ownership changes so descriptor filtering can refresh T#s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotChange {
    /// A new texture replaced the active binding at `guest_va`.
    TextureReplaced { guest_va: u64, new_id: TextureId },
    /// A live GPU target was released and the underlying CPU title texture was restored.
    CpuTextureRestored { guest_va: u64, restored_id: TextureId },
    /// A texture was removed with no replacement remaining at `guest_va`.
    TextureRemoved { guest_va: u64, removed_id: TextureId },
}

/// Outcome of [`super::TextureRegistry::mark_title_texture_gpu_written`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuWriteMipOutcome {
    /// Updated `lowest_resident_mip` after merging the GPU-written mip subset.
    pub lowest_resident_mip: u32,
    /// Updated total `uploaded_mip_mask` (union of CPU-uploaded and GPU-written mips).
    pub uploaded_mip_mask: u32,
    /// Bitmask of unwritten mips (`full_mask & !uploaded_mip_mask`) that should still be
    /// uploaded from readable title memory rather than left zero (plan §3.4 Round 9).
    pub unwritten_cpu_mip_mask: u32,
}

/// Parameters for registering a new [`TextureEntry`].
#[derive(Clone, Copy, Debug)]
pub struct TextureRegistration {
    /// Monotonic resource ID independent of VA (§3.10 #7).
    pub resource_id: ResourceId,
    /// Canonical guest VA (or synthetic `(1 << 32) | low32` key).
    pub guest_va: u64,
    /// Optional dual-view alias VA (e.g. cached/write-combined mirror VA).
    pub other_view_va: Option<u64>,
    /// Watched byte span `[start, end)` in guest VA space.
    pub active_span: (u64, u64),
    /// Optional GPU-owned byte span `[start, end)` when GPU render/copy owns the backing.
    pub gpu_owned_span: Option<(u64, u64)>,
    /// Whether this texture resides inside a known console heap (tracked monotonically).
    pub in_known_heap: bool,
    /// DXGI format code.
    pub dxgi_format: u32,
    /// Shape used for Quirk #5 truncated-T# matching & compatibility checks.
    pub shape: TextureShape,
    /// Total mip count (`>= 1`).
    pub total_mips: u32,
    /// Initial uploaded mip bitmask.
    pub initial_uploaded_mip_mask: u32,
    /// Whether the texture is initially awaiting streaming arrival (`pending_stream`).
    pub pending_stream: bool,
    /// Ownership kind (`TitleCpu` vs `GpuOwned`).
    pub ownership: TextureOwnership,
    /// Resource allows depth/stencil attachment usage (never auto-evicted).
    pub allow_depth_stencil: bool,
    /// Resource allows render-target usage.
    pub allow_render_target: bool,
    /// Resource allows unordered-access view writes.
    pub allow_uav: bool,
    /// `true` while this GPU resource is actively live as a render/copy target.
    pub is_live_gpu_target: bool,
}

/// Tracked metadata for one title or GPU-placed texture inside [`super::TextureRegistry`].
#[derive(Clone, Debug)]
pub struct TextureEntry {
    /// Unique registry texture ID (`vk_memory::TextureId`).
    pub id: TextureId,
    /// Monotonic resource ID preventing VA-reuse ABA on out-of-order release (§3.10 #7).
    pub resource_id: ResourceId,
    /// Canonical guest virtual address.
    pub guest_va: u64,
    /// Optional alternate view VA aliasing the same allocation.
    pub other_view_va: Option<u64>,
    /// Watched byte span `[start, end)` in guest VA space.
    pub active_span: (u64, u64),
    /// Byte span `[start, end)` when GPU-owned (`None` for pure CPU textures).
    pub gpu_owned_span: Option<(u64, u64)>,
    /// Monotonic console-heap membership flag: once `true`, NEVER regresses to `false`,
    /// guaranteeing `write_tsharp_index_words()` never scans uncached WC-BAR VRAM.
    pub(super) in_known_heap: bool,
    /// DXGI format code.
    pub dxgi_format: u32,
    /// Texture dimensions, sample count, mip count, and layer count.
    pub shape: TextureShape,
    /// Total mip levels (`>= 1`).
    pub total_mips: u32,
    /// Smallest `m` where all mips `m..total_mips` are resident (`total_mips` if none).
    pub lowest_resident_mip: u32,
    /// Bitmask of resident mips (`bit m == 1` => mip `m` is uploaded on GPU).
    pub uploaded_mip_mask: u32,
    /// Bitmask of mips authored by GPU copies/renders (preserved across partial CPU refreshes).
    pub gpu_written_mip_mask: u32,
    /// `true` while awaiting initial/required pages; T# slots must stay in `texture_waiting`.
    pub pending_stream: bool,
    /// Ownership classification (`TitleCpu` or `GpuOwned`).
    pub ownership: TextureOwnership,
    /// `ALLOW_DEPTH_STENCIL` flag (protects against eviction).
    pub allow_depth_stencil: bool,
    /// `ALLOW_RENDER_TARGET` flag.
    pub allow_render_target: bool,
    /// `ALLOW_UNORDERED_ACCESS` flag.
    pub allow_uav: bool,
    /// `true` while actively bound/used as a live GPU render or copy target.
    pub is_live_gpu_target: bool,
    /// If a live GPU target was placed over this CPU texture, its `TextureId` is recorded here.
    pub suspended_by: Option<TextureId>,
    /// Physical 64 KiB frame handles watched for zero-polling invalidation.
    pub watched_frames: SmallVec<[FrameHandle; 8]>,
}

impl TextureEntry {
    /// Returns whether this texture is monotonically known to belong to a console heap.
    #[inline]
    pub const fn in_known_heap(&self) -> bool {
        self.in_known_heap
    }

    /// Monotonically marks this texture as residing in a known console heap (cannot revert).
    #[inline]
    pub fn mark_in_known_heap(&mut self) {
        self.in_known_heap = true;
    }

    /// Returns `true` only if scanning host/WC-BAR memory for T# index words would be allowed.
    ///
    /// Always `false` once `in_known_heap` is `true`, enforcing the zero WC-BAR scan invariant.
    #[inline]
    pub const fn may_scan_vram_for_tsharp(&self) -> bool {
        !self.in_known_heap
    }

    /// Returns `true` if `incoming` covers the same base extent and is a compatible mip-subset
    /// RT/UAV placement over this entry (never evicted by stale-entry checks).
    #[inline]
    pub const fn is_compatible_mip_subset_target(&self, incoming: TextureShape) -> bool {
        (self.allow_render_target || self.allow_uav)
            && self.shape.width == incoming.width
            && self.shape.height == incoming.height
            && self.shape.samples == incoming.samples
            && self.shape.array_layers == incoming.array_layers
            && incoming.mip_levels <= self.shape.mip_levels
    }

    /// Returns `true` if `self` can be safely evicted when a non-GPU single-sample texture
    /// is placed at an overlapping base VA.
    #[inline]
    pub const fn is_evictable_gpu_owned(&self, incoming_shape: TextureShape) -> bool {
        if !matches!(self.ownership, TextureOwnership::GpuOwned) {
            return false;
        }
        if self.allow_depth_stencil || self.is_live_gpu_target {
            return false;
        }
        if self.is_compatible_mip_subset_target(incoming_shape) {
            return false;
        }
        true
    }
}

/// Resolution result returned by [`super::TextureRegistry::resolve_tsharp_key`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedTexture {
    /// Canonical registry key matched (exact VA, `other_view_va`, or canonical `(1 << 32) | low32`).
    pub canonical_key: u64,
    /// Matched texture identifier.
    pub texture_id: TextureId,
    /// `true` if resolved via truncated 32-bit T# canonicalization rather than exact VA match.
    pub via_truncated_canonicalization: bool,
}

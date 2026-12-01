//! `vk-memory`: Stage A Memory Core of the Leonida Rust Vulkan runtime.
//!
//! Provides:
//! - Strict lock hierarchy (`L0 < L1 < L2 < L3 < L4 < L5 < L6`) via [`lock`], including
//!   pre-lock [`SubmitCredits`] and zero-alloc [`HostSrwLock`] / [`ProtectStripeLock`].
//! - Non-reallocating private host heap ([`HostBox`] and fixed-capacity [`HostVec`]).
//! - Unified SoA 64 KiB [`AddressSpace`] with lock-free 3-level [`VaRadixTable`], 8-byte
//!   [`FrameWatchEntry`], fixed-capacity [`AtomicDirtyBitset`], Level 5 [`FrameMeta`],
//!   Level 0 [`FrameQueueUseTable`], 64 MiB LRU-capped [`PieceHashStore`], and optional
//!   runtime-dispatched AVX2 [`simd_hash`].
//! - Submission-point async snapshotting ([`SubmissionSnapshot`], [`SnapshotRing`],
//!   `arm_cold_mapped_frames`, `KernelWritePin`, and `TitleWritePolicy`).
//! - Strictly vendor-isolated capability-driven [`backing::MemoryBackingStrategy`] and
//!   [`arena::ArenaAddressingStrategy`] traits plus O(1) [`TlsfAllocator`].

pub mod address_space;
pub mod arena;
pub mod backing;
pub mod error;
pub mod host_alloc;
pub mod lock;
pub mod piece_hash;
pub mod protect;
pub mod radix;
pub mod section;
pub mod simd_hash;
pub mod snapshot;
pub mod snapshot_ring;
pub mod tlsf;
pub mod va_map;

pub use address_space::{
    AddressSpace, AddressSpaceConfig, DEFAULT_MAX_FRAMES, FrameMeta, FrameQueueUseTable,
    KernelWritePin, MAX_QUEUES, MappingDelta, PrivateRegion, VehAction, WritePolicy,
};
pub use arena::{
    ArenaAddressingKind, ArenaAddressingStrategy, ArenaCapabilities, ArenaChunkDesc,
    ArenaTranslation, arena_buffer_create_flags, arena_buffer_usage_flags, select_arena_kind,
};
pub use backing::{
    BackingStats, BackingUnitInfo, DEFAULT_STAGING_RING_BYTES, DescriptorPatchPlan, EvictedSlot,
    MAX_STAGING_BURST_CHUNK_BYTES, MemoryBackingKind, MemoryBackingStrategy, MemoryCapabilities,
    MemoryHeapInfo, MemoryTypeInfo, ReadbackPlan, ReadbackRing, SLOTS_PER_SPARSE_UNIT,
    SPARSE_UNIT_BYTES, SlotResidencyState, StagingChunk, StagingRing, UploadPlan,
    select_backing_kind, select_memory_type, vk_memory_allocate_flags_info,
};
pub use error::MemoryError;
pub use host_alloc::{HostBox, HostVec, Zeroable};
pub use lock::{
    DEFAULT_SUBMIT_CREDITS, HostSrwLock, LEVEL_ADDRESS_SPACE, LEVEL_PIPELINE,
    LEVEL_PROTECT_STRIPE, LEVEL_RESOURCE_REGISTRY, LEVEL_SCHEDULER, LEVEL_SUBMIT_SNAPSHOT,
    LEVEL_SWAPCHAIN, LeveledLock, LeveledLockGuard, LeveledRwLock, LeveledRwLockReadGuard,
    LeveledRwLockWriteGuard, ProtectStripeGuard, ProtectStripeLock, SubmitCreditPermit,
    SubmitCredits, VehContextGuard, abort_on_veh_lock_violation, debug_held_l6_lock_count,
    debug_held_lock_count, is_in_veh_context, set_abort_on_veh_lock_violation,
};
pub use piece_hash::{
    DEFAULT_PIECE_HASH_LRU_CAP_BYTES, HASH_TABLE_BYTES_PER_FRAME, PieceHashStore,
};
pub use protect::{PageProtectOps, ProtectRoOutcome, VirtualPageProtectOps};
#[cfg(windows)]
pub use protect::Win32PageProtectOps;
pub use radix::{
    AtomicDirtyBitset, FrameState, FrameWatchEntry, MAP_FLAG_GPU_READ_ONLY, MAP_FLAG_IS_GUARDED,
    MAP_FLAG_IS_MEM_MAPPED, MAP_FLAG_ORIG_EXEC, MAP_FLAG_RESERVATION_HEAD, MAPPING_GEN_MASK,
    VaLeaf, VaRadixTable, WATCH_FLAG_GPU_READ_ONLY, WATCH_FLAG_HAS_WRITE_VALUE, WATCH_FLAG_IS_HOT,
};
pub use section::SectionView;
pub use simd_hash::{
    ByteSubRange, diff_piece_bytes, hash_page_64k, hash_piece_256, hash_piece_256_scalar,
    page_content_digest,
};
pub use snapshot::{
    CoherenceTelemetry, DEFAULT_HOT_PROBE_INTERVAL, DEFAULT_HOT_PROMOTE_THRESHOLD,
    DEFAULT_HOT_SET_SOFT_CAP, MAX_ARM_RUN_PAGES, MAX_COLD_ARM_FRAMES_PER_SUBMIT, TitleWritePolicy,
};
pub use snapshot_ring::{
    DEFAULT_SNAPSHOT_RING_BYTES, DeltaSpan, RingSlice, SnapshotDelta, SnapshotPayload,
    SnapshotRing, SubmissionSnapshot,
};
pub use tlsf::{MemoryBudgetTracker, TLSF_MIN_BLOCK_SIZE, TlsfAllocation, TlsfAllocator};
pub use va_map::{
    BackingSlot, FrameHandle, GuestPageNumber, GuestVaRegion, INVALID_FRAME, MAX_GUEST_VA,
    MappingLease, NUM_PROTECT_STRIPES, PAGE_SHIFT, PAGE_SIZE, PAGE_SIZE_USIZE, PIECE_SIZE,
    PIECES_PER_PAGE, PhysFrameId, SYNTHETIC_TEX_KEY_ALIGN, TextureId, TextureShape, VA_BITS,
    VA_LOW32_END, VA_LOW32_START, VA_PE_IMAGE_END, VA_PE_IMAGE_START, VA_SYNTHETIC_TEX_END,
    VA_SYNTHETIC_TEX_START, VA_XMEM_MAX_END, VA_XMEM_START, align_down_page,
    canonicalize_truncated_tsharp_va, classify_guest_va, make_synthetic_texture_key,
    resolve_tsharp_key, va_stripe_index, xmem_va_end,
};

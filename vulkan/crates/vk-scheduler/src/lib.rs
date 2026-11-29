//! `vk-scheduler`: Single-owner Level 0 Vulkan 1.3 Queue Scheduler actor.
//!
//! Coordinates all 5 logical queues (`Direct`, `AsyncCompute`, `AsyncCopy`, `SparseBind`,
//! `Present`) with:
//! - Monotonic per-queue Vulkan timeline semaphores ([`TimelinePool`], [`QueueTicket`],
//!   deduplicated [`WaitSet`]).
//! - 4-step cross-queue sparse bind/unbind protocol ([`SparseCoordinator`]) backed by L0
//!   `FrameQueueUseTable` and `vk-backend`'s `ZeroPage` (`RebindToZeroPage` / `UnbindNull`).
//! - Non-blocking Xbox `WriteValue` / `WaitValue` gate engine ([`GateEngine`]) with
//!   Tier 2 GPU-to-GPU relay, Wait-before-Signal fences, deferred `CopyPageMappingsBatchX`
//!   ordering, deterministic cycle detection, present-blocked release, and stall watchdog.
//! - Pre-lock [`vk_memory::SubmitCredits`] backpressure, `VK_ERROR_DEVICE_LOST` poison +
//!   `VK_EXT_device_fault` diagnostics, and deadlock-free graceful shutdown.
//!
//! Platform-clean across Linux and Windows with zero mandatory OS dependencies.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod actor;
pub mod error;
pub mod gates;
pub mod sparse;
pub mod timeline;

pub use actor::{
    DEFAULT_SHUTDOWN_WAIT_TIMEOUT, DeferredPageMappingOp, DispatchOutcome, OnDispatchedCallback,
    QueueScheduler, SchedulerConfig, SchedulerHandle, SchedulerStats, SubmissionReceipt,
    SubmitWork,
};
pub use error::SchedulerError;
pub use gates::{
    AtomicValueMemory, CanonicalValueKey, DEFAULT_POLL_INTERVAL_MAX, DEFAULT_POLL_INTERVAL_MIN,
    DEFAULT_PRESENT_BLOCKED_GRACE, DEFAULT_STALL_WATCHDOG_TIMEOUT, FENCE_DEVICE_LOST_VALUE,
    FenceId, FenceRegistry, GateCompareOp, GateConfig, GateEngine, GateOpKind, GatePredicate,
    GateResolution, GateStats, NullValueMemory, ReadyGateItem, UnmetReleaseReason, ValueMemory,
    WriteValueSpec, extract_segment_writes,
};
pub use sparse::{SparseBatch, SparseBindOp, SparseBindPlan, SparseCoordinator};
pub use timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitEntry, WaitSet,
    queue_role_from_index, queue_role_index,
};

//! `vk-scheduler`: Single-owner Level 0 Vulkan 1.3 Queue Scheduler actor with
//! deduplicated per-physical-`VkQueue` owner threads and acyclic [`SubmitGate`] seam.
//!
//! Coordinates all 5 logical queues (`Direct`, `AsyncCompute`, `AsyncCopy`, `SparseBind`,
//! `Present`) with:
//! - Pure Level 0 state-machine [`QueueScheduler`] (zero `vkQueueSubmit2` / `vkQueueBindSparse`
//!   calls, zero locks held across driver calls, never blocks on compile/submit gates).
//! - Deduplicated per-physical-`VkQueue` owner threads with bounded depth-2 handoff channels,
//!   owner `ThreadId` assertions, `std::panic::catch_unwind` device-loss poisoning, and
//!   acyclic [`SubmitGate`] enforcement strictly around driver queue calls.
//! - Monotonic per-queue Vulkan timeline semaphores ([`TimelinePool`], [`QueueTicket`],
//!   deduplicated [`WaitSet`]).
//! - 4-step cross-queue sparse bind/unbind protocol ([`SparseCoordinator`]) backed by L0
//!   `FrameQueueUseTable` and `vk-backend`'s `ZeroPage` (`RebindToZeroPage` / `UnbindNull`).
//! - Non-blocking Xbox `WriteValue` / `WaitValue` gate engine ([`GateEngine`]) with
//!   Tier 2 GPU-to-GPU relay, Wait-before-Signal fences, Console Fence Slot 12 addressable
//!   words, deferred `CopyPageMappingsBatchX` ordering, deterministic cycle detection,
//!   present-blocked release, stall watchdog, and optional retail [`ValueWaitBudgetConfig`].
//! - Pre-lock [`vk_memory::SubmitCredits`] backpressure, `VK_ERROR_DEVICE_LOST` poison +
//!   `VK_EXT_device_fault` diagnostics, and 4-stage deadlock-free graceful shutdown.
//!
//! Platform-clean across Linux and Windows with zero mandatory OS dependencies.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod actor;
pub mod error;
pub mod gates;
pub mod sparse;
pub mod submit_gate;
pub mod timeline;

pub use actor::{
    DEFAULT_SHUTDOWN_WAIT_TIMEOUT, DeferredPageMappingOp, DispatchOutcome, OnDispatchedCallback,
    QUEUE_OWNER_HANDOFF_DEPTH, QueueScheduler, SchedulerConfig, SchedulerHandle, SchedulerStats,
    SubmissionActivityGuard, SubmissionReceipt, SubmitWork,
};
pub use error::SchedulerError;
pub use gates::{
    AtomicValueMemory, CanonicalValueKey, DEFAULT_POLL_INTERVAL_MAX, DEFAULT_POLL_INTERVAL_MIN,
    DEFAULT_PRESENT_BLOCKED_GRACE, DEFAULT_STALL_WATCHDOG_TIMEOUT,
    DEFAULT_VALUE_WAIT_DEMOTED_BUDGET, DEFAULT_VALUE_WAIT_DEMOTE_THRESHOLD,
    DEFAULT_VALUE_WAIT_IDLE_BUDGET, DEFAULT_VALUE_WAIT_PAUSE_CAP, FENCE_DEVICE_LOST_VALUE, FenceId,
    FenceRegistry, GateCompareOp, GateConfig, GateEngine, GateOpKind, GatePredicate,
    GateResolution, GateStats, LogicalQueueId, NullValueMemory, ReadyGateItem, UnmetReleaseReason,
    ValueMemory, ValueWaitBudgetConfig, WriteValueSpec, extract_segment_writes,
};
pub use sparse::{SparseBatch, SparseBindOp, SparseBindPlan, SparseCoordinator};
pub use submit_gate::{NoopSubmitGate, SubmitGate, SubmitGateGuard};
pub use timeline::{
    ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, QueueTicket, TimelinePool, WaitEntry, WaitSet,
    queue_role_from_index, queue_role_index,
};

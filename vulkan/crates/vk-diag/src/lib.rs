//! `vk-diag`: Opt-in diagnostics, crash/hang bundle dumper, binary-search bisect env switches,
//! BLAKE3-verified frame-IR capture/replay/bisect harness, and lock-free live telemetry for the
//! Leonida Rust Vulkan runtime (Plan v5.1 §4.4D).
//!
//! Zero PCI vendor checks, zero window-system dependencies, and zero game data.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod api_ring;
pub mod capture;
pub mod config;
pub mod crash_bundle;
pub mod error;
pub mod telemetry;

pub use api_ring::{
    ApiEvent, ApiEventKind, ApiTraceRing, DEFAULT_API_RING_CAPACITY, DiagQueueRole,
};
pub use capture::{
    BisectPlan, BisectProbeRecord, BisectSession, BisectStep, CapturedCommand,
    CapturedDiscardRegion, CapturedListType, CommandList, F32Bits, FRAME_CAPTURE_MAGIC,
    FRAME_CAPTURE_VERSION, FrameCapture, FrameCaptureMeta, PayloadSpan, capture_command_list,
    capture_command_list_with_meta, reconstruct_command_list, slice_draw_range,
};
pub use config::{
    DiagConfig, DiagConfigWarning, ENV_BISECT_RANGE, ENV_CAPTURE_FRAME, ENV_CRASH_DIR,
    ENV_DUMP_SHADER, ENV_FORCE_MONO_PSO, ENV_FORCE_STRATEGY, ENV_LOG_SUBMITS, ENV_SYNC_EVERY_DRAW,
    ForcedStrategy, ShaderDumpFilter,
};
pub use crash_bundle::{
    BreadcrumbSnapshot, CapturedBreadcrumbEntry, CapturedBreadcrumbKind, CrashBundle,
    CrashBundlePaths, CrashBundleWriter, CrashReason, DeviceFaultAddressSummary,
    DeviceFaultSummary, DeviceFaultVendorSummary, GateStatsSummary, PendingGateSummary,
    QueueBreadcrumbStatus, SchedulerSummary, ShaderDumpEntry, ShaderStage, is_device_lost_result,
};
pub use error::DiagError;
pub use telemetry::{
    DEFAULT_FRAME_TIME_WINDOW, FrameTimeStats, TelemetryRecorder, TelemetrySnapshot,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_regression;

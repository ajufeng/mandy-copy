//! `vk-present`: Dedicated presentation worker, 3-slot timeline mailbox compose ring,
//! Wayland-only (Linux) / Win32 (Windows) / headless surface hosts, clock-model frame
//! pacer, and 1-2 plane HDR10/SDR composer (Plan v5 §3.8–§3.9 & v4.1 Triage §1.9).

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod compose_spv;
pub mod composer;
pub mod error;
pub mod fps;
pub mod frame_dump;
pub mod mailbox;
pub mod pacer;
pub mod package_splash;
pub mod surface;
pub mod swapchain;
pub mod worker;

pub use compose_spv::COMPOSE_SHADER_SPV;
pub use composer::{
    COMPOSE_FLAG_GAMMA22_INPUT, COMPOSE_FLAG_HDR10_INPUT, COMPOSE_FLAG_LINEAR_INPUT,
    COMPOSE_FLAG_OPAQUE, COMPOSE_FLAG_POINT, COMPOSE_FLAG_SRGB_VIEW, COMPOSE_FLAG_STRAIGHT_ALPHA,
    ComposeParams, ComposePushConstants, FPS_OVERLAY_ENABLE_BIT, PlaneDesc, PresentComposer,
    ReadbackBuffer, ScalingMode, TexelRect, TransferFunction, build_compose_push_constants,
    compute_dest_rect, effective_output_transfer, encode_fps_overlay, is_srgb_format,
    nits_to_pq_f32, srgb_decode_f32, srgb_encode_f32,
};
pub use error::PresentError;
pub use fps::{
    DEFAULT_FPS_LOG_INTERVAL, DEFAULT_FPS_WINDOW, FpsSnapshot, FpsTracker, FpsUpdate,
    format_window_title, format_window_title_owned,
};
pub use frame_dump::{
    ENV_DUMP_FRAMES_DIR, ENV_DUMP_FRAMES_MAX, ENV_DUMP_FRAMES_NONZERO, ENV_DUMP_FRAMES_STRIDE,
    encode_rgba8_png, write_captured_frame_png,
};
pub use mailbox::{
    AcquireComposeOutcome, AcquiredComposeSlot, COMPOSE_SLOT_COUNT, COMPOSE_SLOT_FORMAT,
    ComposeRing, ComposeSlotImage, DrainRecoveryReason, MailboxStateMachine, MailboxStats,
    PoppedPresentSlot, SlotMeta, SlotState,
};
pub use pacer::{
    Clock, FRAME_PACING_WINDOW, FrameEventKind, FramePacer, FramePacingSummary, FrameStatMask,
    FrameStatistic, FrameTokenSource, FrameWaitFlags, FrameWaitOutcome, INFINITE_TIMEOUT_MS,
    ManualClock, NO_DEADLINE_US, PacerInner, PacerStatus, PresentSync, PresentTiming,
    PresentWaitStats, SteadyClock, TokenIssue, decide_present_sync, scan_percent,
};
pub use package_splash::{
    ENV_PACKAGE_SPLASH, PackageSplashImage, decode_splash_image_bytes,
    discover_package_splash_path, discover_package_splash_path_unchecked, load_package_splash,
    package_splash_enabled,
};
#[cfg(target_os = "linux")]
pub use surface::WaylandSurfaceHost;
#[cfg(windows)]
pub use surface::Win32SurfaceHost;
pub use surface::{
    CapturedFrame, HeadlessSurfaceHost, SurfaceColorSpace, SurfaceEvent, SurfaceExtent,
    SurfaceHost,
};
pub use swapchain::{
    AcquiredTarget, SimulatedWsiFault, SwapchainConfig, SwapchainManager, SwapchainState,
    SwapchainStats, bytes_per_pixel, can_switch_present_mode_inline,
    negotiate_compatible_present_modes,
};
pub use worker::{PresentHandle, PresentWorker, PresentWorkerConfig, PresentWorkerStats};

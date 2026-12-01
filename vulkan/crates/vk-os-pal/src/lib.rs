//! Cross-platform OS Platform Abstraction Layer (PAL) for Windows and Native Linux x86-64
//! (Wayland-only):
//! - Unified 64 KiB aliased virtual memory ([`vmem`]: `memfd_create` + `mmap(MAP_SHARED | MAP_FIXED)`
//!   on Linux; `VirtualAlloc2` / `CreateFileMappingW` / `MapViewOfFile3` on Windows).
//! - Coherent page-write tracking ([`watch`]: `UFFD_FEATURE_WP_ASYNC` + `PAGEMAP_SCAN` and
//!   async-signal-safe `SIGSEGV(SA_SIGINFO | SA_ONSTACK)` on Linux; `MEM_WRITE_WATCH` and VEH on Windows).
//! - Wait-on-address (`AtomicU64`) & NT synchronization ([`sync`]: raw `SYS_futex` + `/dev/ntsync`
//!   with userspace fallback on Linux; `WaitOnAddress` / `WakeByAddressAll` on Windows).
//! - Guest x64 `GS:` TEB / PEB layout and `ScopedGuestGs` ([`teb`]: `FSGSBASE` / `arch_prctl`).
//! - Wayland-only window/input and PipeWire/WASAPI audio host traits ([`host_io`]).

pub mod error;
pub mod host_io;
pub mod sync;
pub mod teb;
pub mod vmem;
#[cfg(windows)]
pub mod wasapi_audio;
pub mod watch;
#[cfg(windows)]
pub mod win32_input;
#[cfg(windows)]
pub mod win32_window;

pub use error::PalError;
/// Re-exported fast userspace mutex (`parking_lot::Mutex`) shared across PAL/host crates.
pub use parking_lot::Mutex as PalMutex;
pub use host_io::{
    AudioFormat, AudioSampleFormat, AudioSink, ChannelLayout, DisplaySurfaceKind, GamepadButtons,
    GamepadState, HdrMetadata, HeadlessWindowHost, InputSource, MouseState, NullInputSource,
    SilentAudioSink, WAYLAND_VK_INSTANCE_EXTENSIONS, WIN32_VK_INSTANCE_EXTENSIONS, WindowEvent,
    WindowExtent, WindowHost,
};
pub use sync::{
    MAX_WAIT_OBJECTS, NtSyncBackendKind, NtSyncDriver, NtSyncObject, NtWaitResult, WaitResult,
    set_native_last_error, signal_native_event_handle, wait_on_address_u64, wake_by_address_all,
    wake_by_address_single,
};
pub use teb::{
    GsBaseMechanism, GuestClientId, GuestPeb, GuestTeb, TEB_INLINE_TLS_SLOTS,
    query_current_thread_stack_bounds,
};
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
pub use teb::{ScopedGuestGs, active_gs_mechanism, read_gs_base};
pub use vmem::{
    HostVirtualMemory, MappedView, PAGE_GRANULARITY, PageProt, PlaceholderHandle, SectionBacking,
    VirtualMemoryPal, map_section_shadow_view,
};
pub use watch::{
    FaultCallback, GuestTrapAction, GuestTrapCallback, GuestTrapContext, HostPageProtectOps,
    STATUS_ACCESS_VIOLATION, STATUS_BREAKPOINT, STATUS_ILLEGAL_INSTRUCTION,
    STATUS_INTEGER_DIVIDE_BY_ZERO, WriteFaultAction, WriteWatchCapabilities, WriteWatchMode,
    probe_write_watch_capabilities,
};
#[cfg(target_os = "linux")]
pub use watch::{
    PageRegion, PmScanArg, SigAltStackGuard, SigsegvGuard, UffdPagemapWatcher, UffdProbeReport,
    decode_pagemap_regions_to_64k_pages, probe_uffd_pagemap_scan,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use watch::{GuestTrapGuard, guest_trap_stats, register_guest_trap_handler};
#[cfg(windows)]
pub use wasapi_audio::{
    DEFAULT_WASAPI_RING_SAMPLES, WasapiAudioSink, WasapiRingBuffer, WasapiSinkMode,
};
#[cfg(windows)]
pub use watch::{WinVehGuard, WinWriteWatch};
#[cfg(windows)]
pub use win32_input::{
    MAX_XINPUT_CONTROLLERS, RawXInputGamepad, RawXInputState, RawXInputVibration, Win32InputSource,
    decode_xinput_gamepad, encode_xinput_vibration, normalize_xinput_thumb,
    normalize_xinput_trigger,
};
#[cfg(windows)]
pub use win32_window::{
    FocusCallback, ResizeCallback, Win32WindowConfig, Win32WindowHost, Win32WindowKeepalive,
};

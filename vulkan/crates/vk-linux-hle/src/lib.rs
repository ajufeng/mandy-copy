//! Native Linux x86-64 Win64-ABI HLE host (`kernelbase`, `ntdll`, `xmem`, `d3d12_x` bridge,
//! `dstorage`, `bcpack`, `xgameruntime`, Wayland-only surface & PipeWire audio adapters) backed
//! by `vk-os-pal`.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod abi;
pub mod api_trace;
#[forbid(unsafe_code)]
pub mod bcpack;
#[forbid(unsafe_code)]
mod bcpack_blocks;
pub mod d3d12_bridge;
pub mod dstorage;
pub mod dstorage_abi;
pub mod dstorage_queue;
mod dstorage_worker;
pub mod gameinput_abi;
mod gameinput_com;
pub mod gameinput_evdev;
mod gameinput_history;
pub mod gameinput_script;
pub mod host_state;
mod host_tables;
pub mod kernelbase;
mod kernelbase_sys;
pub mod media_runtime;
pub mod mf_local;
pub mod ntdll;
pub mod pipewire_audio;
pub mod resolver;
mod seh_abi;
pub mod seh_unwind;
pub mod threads;
pub mod trap_bridge;
mod trap_state;
pub mod vfs;
pub mod wasapi_bridge;
pub mod win32_com_misc;
pub mod win32_core_fs;
pub mod win32_core_locale;
pub mod win32_core_sys;
pub mod win32_core_time;
pub mod win32_crt;
pub mod win32_crt_fd;
pub mod win32_crt_fmt;
pub mod win32_crt_locale;
pub mod win32_crt_math;
pub mod win32_crt_printf;
pub mod win32_crt_runtime;
pub mod win32_crt_scanf;
pub mod win32_crt_stdio;
pub mod win32_crt_string;
pub mod win32_crt_time;
mod win32_encoding;
pub mod win32_ext_state;
pub mod win32_fs_crt;
pub mod win32_heap;
pub mod win32_net_offline;
pub mod win32_ntuser_mf;
pub mod win32_proc_thread;
mod win32_resolve_tables;
pub mod win32_sync;
pub mod win32_threadpool;
#[cfg(target_os = "linux")]
mod wayland_client;
#[cfg(target_os = "linux")]
mod wayland_ffi;
pub mod wayland_pipewire;
pub mod wayland_window;
pub mod xaudio2;
pub mod xaudio2_abi;
pub mod xaudio2_codecs;
pub mod xaudio2_submix;
pub mod rpcrt4;
mod xbox_shims_dispatch;
pub mod xgameruntime;
pub mod xgameruntime_api;
pub mod xmem;
mod xmem_vmem;
mod xtaskqueue;
#[forbid(unsafe_code)]
pub mod zlib_inflate;

pub use abi::{
    CREATE_SUSPENDED, CURRENT_PROCESS_PSEUDO_HANDLE, CURRENT_THREAD_PSEUDO_HANDLE,
    ConsoleDeviceType, DELETE, E_HANDLE, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND,
    ERROR_INVALID_ADDRESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND,
    ERROR_NOT_ENOUGH_MEMORY, ERROR_NOT_SUPPORTED, ERROR_PROC_NOT_FOUND, ERROR_SIGNAL_REFUSED,
    ERROR_SUCCESS, ERROR_TIMEOUT, FALSE, FILE_APPEND_DATA, FILE_READ_ATTRIBUTES, FILE_READ_DATA,
    FILE_READ_EA, FILE_WRITE_DATA, GENERIC_ALL, GENERIC_READ, GENERIC_WRITE, HleError, INFINITE,
    INVALID_HANDLE_VALUE, MAXIMUM_ALLOWED, MAXIMUM_SUSPEND_COUNT, MEM_4MB_PAGES, MEM_COMMIT,
    MEM_DECOMMIT, MEM_FREE, MEM_GRAPHICS, MEM_IMAGE, MEM_LARGE_PAGES, MEM_PRIVATE, MEM_RELEASE,
    MEM_RESERVE, MEM_TOP_DOWN, MemoryBasicInformation, MemoryStatusEx, OPEN_EXISTING,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE,
    PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, READ_CONTROL, READ_ONLY_ACCESS_MASK,
    STATUS_INFO_LENGTH_MISMATCH, STATUS_INVALID_HANDLE, STATUS_INVALID_INFO_CLASS,
    STATUS_INVALID_PARAMETER, STATUS_SUCCESS, STILL_ACTIVE, SYNCHRONIZE, SystemInfo,
    TLS_OUT_OF_INDEXES, TRUE, WAIT_ABANDONED_0, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
    hle_ffi_guard,
};
pub use api_trace::{
    HLE_TRACE_RING_LEN, HleTraceEntry, clear_hle_trace_ring, live_api_trace_enabled,
    record_hle_call, refresh_live_api_trace_from_env, set_live_api_trace_enabled,
    snapshot_recent_hle_calls,
};
pub use d3d12_bridge::{
    D3D12XBOX_CHECKED_VERSION, D3D12XboxCreateDevice, IID_ID3D12_DEVICE, IID_IUNKNOWN, S_OK,
    d3d12_xbox_create_device, d3d12_xbox_create_device_addr,
};
pub use gameinput_evdev::{EvdevGamepadManager, EvdevInputEvent};
pub use host_state::{ActiveHleGuard, HleHostState, ProcessActiveHleGuard, normalize_dll_name};
pub use pipewire_audio::{AudioRingBuffer, PipeWireAudioSink, PipeWireSinkMode};
pub use resolver::{
    LinuxHleResolver, is_ntuser_dll, is_offline_net_dll, is_xbox_only_dll, resolve_ntuser_export,
    resolve_offline_net_export, resolve_offline_net_ordinal, resolve_xbox_only_export,
    resolve_xbox_only_ordinal,
};
pub use trap_bridge::{GuestTrapBridgeGuard, TrapBridgeStats};
pub use vfs::SandboxedVfs;
pub use wayland_pipewire::{
    PipeWireAudioAdapter, PipeWireBackendKind, WaylandRuntimeProbe, WaylandSurfaceAdapter,
    WaylandSurfaceMode, probe_wayland_runtime,
};
pub use media_runtime::{
    FpsTitlePoller, HostMediaConfig, HostMediaRuntime, HostMediaStatsSnapshot,
};
pub use wayland_window::{KeepAliveSurfaceHost, WaylandWindow, WaylandWindowConfig};
pub use xaudio2::mix_host_xaudio2_frames;

//! Native Linux x86-64 Win64-ABI HLE host (`kernelbase`, `xmem`, `d3d12_x` bridge,
//! Wayland-only surface & PipeWire audio adapters) backed by `vk-os-pal`.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod abi;
pub mod d3d12_bridge;
pub mod host_state;
pub mod kernelbase;
mod kernelbase_sys;
pub mod resolver;
pub mod vfs;
pub mod wayland_pipewire;
pub mod xmem;

pub use abi::{
    DELETE, ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_ADDRESS,
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_NOT_SUPPORTED, ERROR_PROC_NOT_FOUND, ERROR_SUCCESS, ERROR_TIMEOUT, FALSE,
    FILE_APPEND_DATA, FILE_READ_ATTRIBUTES, FILE_READ_DATA, FILE_READ_EA, FILE_WRITE_DATA,
    GENERIC_ALL, GENERIC_READ, GENERIC_WRITE, HleError, INFINITE, INVALID_HANDLE_VALUE,
    MAXIMUM_ALLOWED, MEM_COMMIT, MEM_DECOMMIT, MEM_FREE, MEM_PRIVATE, MEM_RELEASE, MEM_RESERVE,
    MemoryBasicInformation, OPEN_EXISTING, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_GUARD,
    PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, READ_CONTROL, READ_ONLY_ACCESS_MASK,
    SYNCHRONIZE, TLS_OUT_OF_INDEXES, TRUE, WAIT_ABANDONED_0, WAIT_FAILED, WAIT_OBJECT_0,
    WAIT_TIMEOUT, hle_ffi_guard,
};
pub use d3d12_bridge::{
    D3D12XBOX_CHECKED_VERSION, D3D12XboxCreateDevice, IID_ID3D12_DEVICE, IID_IUNKNOWN, S_OK,
    d3d12_xbox_create_device, d3d12_xbox_create_device_addr,
};
pub use host_state::{ActiveHleGuard, HleHostState, normalize_dll_name};
pub use resolver::LinuxHleResolver;
pub use vfs::SandboxedVfs;
pub use wayland_pipewire::{
    PipeWireAudioAdapter, PipeWireBackendKind, WaylandRuntimeProbe, WaylandSurfaceAdapter,
    WaylandSurfaceMode, probe_wayland_runtime,
};

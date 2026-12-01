//! Windows & Wine PE32+ guest execution loader (`vk-win-loader`).
//!
//! Combines:
//! - Pure-Rust prepared-copy PE32+ patching ([`prepare`]): sets `IMAGE_FILE_DLL`, clears entry
//!   point/checksum/`FORCE_INTEGRITY`, points `DIR_IMPORT` at its 20-byte null terminator so
//!   Windows 10/11 & Wine allocate native static TLS without running OS import loading, and clears
//!   `TLS.AddressOfCallBacks` + neutralizes its `DIR64` base relocation so Wine ASLR rebasing
//!   never corrupts it.
//! - EXE static TLS index-0 redirection ([`tls_redirect`]): rewrites `mov r64, gs:[0x58]` sites
//!   to near register-preserving thunks when Windows assigns a non-zero `_tls_index`.
//! - Hybrid import resolution ([`hybrid_resolver`]): routes Xbox / console-only DLLs and offline
//!   network guards to portable Rust `extern "win64"` shims via
//!   [`vk_linux_hle::resolve_xbox_only_export`], selectively hooks console `kernelbase` extensions,
//!   and passes all standard Win32 / NT / UCRT / VCRuntime / COM DLLs straight through to native
//!   Windows/Wine `LoadLibraryW` + `GetProcAddress`.
//! - Prepared-copy `LoadLibraryExW` + recursive sidecar DLL loading & RAII lifecycle ([`loader`]).

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod error;
pub mod hybrid_resolver;
pub mod loader;
pub mod prepare;
pub mod tls_redirect;

pub use error::WinLoaderError;
pub use hybrid_resolver::{
    HybridResolution, ImportProvenance, ScopedWinGuestContext, VfsAccessMode, VfsPathResolution,
    WindowsHybridResolver, is_kernel_dll, translate_guest_vfs_path,
    translate_guest_vfs_path_with_overlay,
};
pub use loader::BindReport;
#[cfg(windows)]
pub use loader::{WinLoadedModule, WinPeImageSet};
pub use prepare::{
    DELAY_IMPORT_DESCRIPTOR_SIZE, DIR_BOUND_IMPORT, DIR_DELAY_IMPORT,
    IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY, IMAGE_FILE_DLL, IMPORT_DESCRIPTOR_SIZE, PreparedPe,
    TLS64_ADDRESS_OF_CALLBACKS_OFFSET, TLS64_ADDRESS_OF_INDEX_OFFSET, default_cache_dir,
    ensure_outside_repo, parse_delay_imports, prepare_pe, publish_if_changed,
};
pub use tls_redirect::{GS58_LOAD_LEN, TLS_THUNK_STRIDE, encode_tls_thunk, patch_gs58_loads};
#[cfg(windows)]
pub use tls_redirect::{TlsRedirectResult, TlsThunkBlock, redirect_exe_static_tls};

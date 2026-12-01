//! Error types returned by [`crate::prepare`], [`crate::tls_redirect`],
//! [`crate::hybrid_resolver`], and [`crate::loader`].

use std::path::PathBuf;

use thiserror::Error;

/// Errors produced while preparing, mapping, binding, or executing a PE32+ image on Windows.
#[derive(Debug, Error)]
pub enum WinLoaderError {
    /// PE32+ structural parse or bounds validation failure.
    #[error("PE32+ parse error: {0}")]
    Pe(#[from] vk_linux_loader::PeError),

    /// Header/directory patching error while building a prepared DLL copy.
    #[error("failed to prepare PE32+ copy: {0}")]
    Prepare(&'static str),

    /// Host filesystem error while reading a guest PE or publishing a prepared copy.
    #[error("I/O error ({context}): {source}")]
    Io {
        /// Short operation description.
        context: &'static str,
        /// Underlying OS I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Safety guard rejecting a prepared-copy cache path inside the source repository.
    #[error("refusing to publish prepared PE copy inside repository: {}", .0.display())]
    CacheDirInsideRepo(PathBuf),

    /// Native Windows `LoadLibraryExW` failure.
    #[error("LoadLibraryExW({}) failed: {message}", path.display())]
    LoadLibrary {
        /// Prepared copy path passed to `LoadLibraryExW`.
        path: PathBuf,
        /// Formatted OS error string.
        message: String,
    },

    /// Native Windows `VirtualProtect` failure while patching IAT or TLS sites.
    #[error("VirtualProtect({context}) failed with Win32 error {code:#x}")]
    VirtualProtect {
        /// Operation description.
        context: &'static str,
        /// Win32 `GetLastError()` code.
        code: u32,
    },

    /// Failure allocating near TLS thunks or redirecting EXE static TLS index 0.
    #[error("EXE static TLS index-0 redirection failed: {0}")]
    TlsRedirect(String),

    /// Strict-mode unresolved import encountered during IAT binding.
    #[error("unresolved PE import `{dll}!{symbol}`")]
    UnresolvedImport {
        /// Imported DLL name.
        dll: String,
        /// Imported symbol name or `#ordinal`.
        symbol: String,
    },

    /// Entry point or TLS callback RVA is zero or does not reside in an executable section.
    #[error("invalid or non-executable guest RVA {rva:#010x}")]
    InvalidEntryPoint {
        /// Invalid target RVA.
        rva: u32,
    },

    /// Sidecar DLL `DllMain(DLL_PROCESS_ATTACH)` returned `FALSE` (`0`).
    #[error("sidecar DllMain(DLL_PROCESS_ATTACH) returned FALSE for `{module}`")]
    DllMainFailed {
        /// Sidecar module filename.
        module: String,
    },
}

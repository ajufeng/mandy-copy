//! Unified error types for `vk-os-pal`.

use thiserror::Error;

/// Error returned by OS Platform Abstraction Layer operations.
#[derive(Debug, Error)]
pub enum PalError {
    /// An address, offset, or byte length violated the required alignment (typically 64 KiB).
    #[error("unaligned {what}: value=0x{value:x}, required alignment=0x{alignment:x}")]
    Unaligned {
        /// Human-readable name of the parameter.
        what: &'static str,
        /// Misaligned value.
        value: u64,
        /// Required alignment in bytes.
        alignment: u64,
    },

    /// A length, range, or parameter was invalid or out of bounds.
    #[error("invalid argument: {detail}")]
    InvalidArgument {
        /// Description of the invalid argument.
        detail: &'static str,
    },

    /// An operating-system syscall or API call failed with an OS error code.
    #[error("OS call `{op}` failed (code={code}): {detail}")]
    OsCallFailed {
        /// Name of the failing OS primitive.
        op: &'static str,
        /// Platform errno (Linux) or Win32 error code (Windows).
        code: i32,
        /// Human-readable error message.
        detail: String,
    },

    /// The requested capability is not supported on this platform, kernel, or sandbox.
    #[error("unsupported OS capability `{feature}`: {reason}")]
    Unsupported {
        /// Name of the requested capability.
        feature: &'static str,
        /// Reason it is unavailable.
        reason: String,
    },

    /// A global singleton resource (such as the active fault guard) is already installed.
    #[error("resource already active: {what}")]
    AlreadyActive {
        /// Name of the singleton resource.
        what: &'static str,
    },
}

impl PalError {
    /// Constructs a [`PalError::OsCallFailed`] from `std::io::Error`.
    #[inline]
    pub fn from_io(op: &'static str, err: std::io::Error) -> Self {
        let code = err.raw_os_error().unwrap_or(-1);
        Self::OsCallFailed {
            op,
            code,
            detail: err.to_string(),
        }
    }

    /// Constructs a [`PalError::OsCallFailed`] from a raw platform error code.
    #[inline]
    pub fn from_os_code(op: &'static str, code: i32) -> Self {
        let err = std::io::Error::from_raw_os_error(code);
        Self::OsCallFailed {
            op,
            code,
            detail: err.to_string(),
        }
    }
}

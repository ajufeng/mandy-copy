//! Error types for `vk-diag`.

use std::path::PathBuf;

use thiserror::Error;
use vk_cmd_ir::IrError;

/// Errors returned by `vk-diag` capture, replay/bisect, serialization, and crash-bundle APIs.
#[derive(Debug, Error)]
pub enum DiagError {
    /// Capture header magic did not match `"LVKC"`.
    #[error("invalid frame capture magic: expected LVKC, got {got:?}")]
    InvalidCaptureMagic { got: [u8; 4] },

    /// Capture format version is unsupported by this build.
    #[error("unsupported frame capture version {version} (supported: {supported})")]
    UnsupportedCaptureVersion { version: u32, supported: u32 },

    /// BLAKE3 integrity digest did not match the capture payload (corrupted or tampered).
    #[error("frame capture BLAKE3 integrity mismatch (expected {expected}, computed {computed})")]
    IntegrityMismatch { expected: String, computed: String },

    /// Binary capture stream ended prematurely or had an invalid length prefix.
    #[error("truncated or malformed frame capture stream: {reason}")]
    MalformedCapture { reason: String },

    /// A command payload span referenced bytes outside `payload_bytes`.
    #[error("payload span [{offset}..{end}] exceeds payload buffer length {payload_len}")]
    PayloadOutOfBounds {
        offset: usize,
        end: usize,
        payload_len: usize,
    },

    /// A debug marker payload was not valid UTF-8.
    #[error("debug marker payload is not valid UTF-8: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),

    /// An invalid or empty draw/dispatch bisection range was supplied.
    #[error("invalid bisect draw range: {reason}")]
    InvalidBisectRange { reason: String },

    /// Reconstructing a captured command list via `vk-cmd-ir` failed.
    #[error("command IR reconstruction failed: {0}")]
    CommandIr(#[from] IrError),

    /// A path failed safety / path-traversal validation.
    #[error("rejected unsafe path {path:?}: {reason}")]
    InvalidPath { path: PathBuf, reason: String },

    /// JSON serialization or deserialization failed.
    #[error("JSON codec error: {0}")]
    Json(#[from] serde_json::Error),

    /// Filesystem I/O failed during capture or crash-bundle write.
    #[error("I/O error at {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

//! Error types for pure-Rust PE32+ parsing and native Linux x86-64 image loading.

use thiserror::Error;
use vk_os_pal::PalError;

/// Errors produced by the pure-Rust PE32+ parser ([`crate::pe::PeImage::parse`]).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PeError {
    /// Input buffer ended before a required header or structure could be read.
    #[error("truncated PE32+ image while reading {context} at offset {offset:#x}")]
    Truncated {
        /// Structure or field being read.
        context: &'static str,
        /// Byte offset where truncation occurred.
        offset: usize,
    },
    /// DOS header did not start with `MZ` (`0x5A4D`).
    #[error("invalid DOS magic: expected 0x5A4D ('MZ'), found {0:#06x}")]
    InvalidDosMagic(u16),
    /// NT header did not start with `PE\0\0` (`0x00004550`).
    #[error("invalid PE signature: expected 0x00004550 ('PE\\0\\0'), found {0:#010x}")]
    InvalidPeSignature(u32),
    /// COFF `Machine` field was not `IMAGE_FILE_MACHINE_AMD64` (`0x8664`).
    #[error("unsupported COFF machine {0:#06x} (only AMD64 0x8664 is supported)")]
    UnsupportedMachine(u16),
    /// Optional header magic was not PE32+ (`0x020B`).
    #[error("unsupported Optional Header magic {0:#06x} (only PE32+ 0x020B is supported)")]
    UnsupportedOptionalMagic(u16),
    /// Optional header is smaller than the minimum PE32+ header size (`0x70`).
    #[error("optional header too small: {0} bytes")]
    OptionalHeaderTooSmall(u16),
    /// Checked arithmetic overflowed while computing an offset, RVA, or size.
    #[error("integer overflow while computing {0}")]
    ArithmeticOverflow(&'static str),
    /// Invalid image header parameter (e.g. zero `SizeOfImage` or `SectionAlignment`).
    #[error("invalid PE32+ header field: {0}")]
    InvalidHeader(&'static str),
    /// A section's raw or virtual span exceeded the image or file bounds.
    #[error("section '{name}' out of bounds: {detail}")]
    SectionOutOfBounds {
        /// Section name.
        name: String,
        /// Reason bounds validation failed.
        detail: &'static str,
    },
    /// An RVA did not map to a valid file offset inside headers or any section.
    #[error("RVA {rva:#x} could not be mapped to a file offset ({context})")]
    UnmappedRva {
        /// Directory or table being parsed.
        context: &'static str,
        /// Unmapped RVA.
        rva: u32,
    },
    /// Malformed `.reloc` base relocation block.
    #[error("invalid base relocation block at offset {offset:#x}: {detail}")]
    InvalidRelocationBlock {
        /// Offset within the relocation directory.
        offset: usize,
        /// Reason the block was rejected.
        detail: &'static str,
    },
    /// Malformed import, export, TLS, or exception directory.
    #[error("invalid {directory} directory: {detail}")]
    InvalidDirectory {
        /// Name of the data directory.
        directory: &'static str,
        /// Validation failure detail.
        detail: &'static str,
    },
    /// Unterminated or excessively long ASCII C-string in PE metadata.
    #[error("invalid C-string at file offset {offset:#x} ({context})")]
    InvalidCString {
        /// Field containing the string.
        context: &'static str,
        /// File offset where scanning started.
        offset: usize,
    },
}

/// Errors produced by [`crate::mapper::MappedPeModule`] during mapping, relocation,
/// import resolution, page protection, or guest entry execution.
#[derive(Debug, Error)]
pub enum LoadError {
    /// Underlying PE32+ parser failure.
    #[error("PE32+ parse error: {0}")]
    Pe(#[from] PeError),
    /// Underlying OS PAL failure (e.g. `ScopedGuestGs`).
    #[error("OS PAL error: {0}")]
    Pal(#[from] PalError),
    /// A section or page requested simultaneous write and execute permissions without `allow_rwx`.
    #[error("W^X violation: section '{section}' requests simultaneous WRITE and EXECUTE")]
    RwxSectionRejected {
        /// Offending section name.
        section: String,
    },
    /// A required imported DLL symbol could not be resolved by the supplied `ImportResolver`.
    #[error("unresolved import {dll}!{symbol}")]
    UnresolvedImport {
        /// Imported DLL name.
        dll: String,
        /// Imported function name or `#ordinal`.
        symbol: String,
    },
    /// A relocation target fell outside the mapped image.
    #[error("relocation target RVA {rva:#x} out of mapped image bounds")]
    RelocationOutOfBounds {
        /// Out-of-bounds target RVA.
        rva: u32,
    },
    /// A 32-bit `HIGHLOW` relocation delta overflowed `i32` / `u32` range.
    #[error("relocation overflow at RVA {rva:#x} (delta {delta:#x})")]
    RelocationOverflow {
        /// Relocation target RVA.
        rva: u32,
        /// Signed 64-bit relocation delta.
        delta: i64,
    },
    /// Unsupported PE base relocation type encountered during relocation.
    #[error("unsupported PE base relocation type {0}")]
    UnsupportedRelocationType(u16),
    /// IAT slot fell outside the mapped image.
    #[error("IAT slot RVA {rva:#x} out of mapped image bounds")]
    IatOutOfBounds {
        /// Out-of-bounds IAT RVA.
        rva: u32,
    },
    /// Entry point RVA is zero or outside mapped executable bounds.
    #[error("invalid PE entry point RVA {0:#x}")]
    InvalidEntryPoint(u32),
    /// Native OS mapping or page-protection syscall failed.
    #[error("OS memory operation '{op}' failed with errno {code}")]
    OsMemoryFailed {
        /// Syscall name.
        op: &'static str,
        /// Raw OS error code.
        code: i32,
    },
    /// Requested native loader operation is not supported on this host OS/architecture.
    #[error("unsupported host platform for native PE execution: {0}")]
    UnsupportedPlatform(&'static str),
    /// A sibling DLL's `DllMain(DLL_PROCESS_ATTACH)` returned `FALSE` (`0`).
    #[error("DLL '{name}' initialization (DllMain) returned FALSE")]
    DllInitFailed {
        /// DLL module name.
        name: String,
    },
    /// Attempted to run a [`crate::PeImageSet`] before loading a main executable.
    #[error("no main executable loaded in PeImageSet")]
    NoMainModule,
    /// Attempted to load a module whose normalized DLL name is already present in [`crate::PeImageSet`].
    #[error("duplicate module '{name}' already loaded in PeImageSet")]
    DuplicateModule {
        /// Duplicate module name.
        name: String,
    },
    /// Failed to read a PE executable or sidecar DLL from disk.
    #[error("I/O error reading '{path}': {detail}")]
    Io {
        /// Filesystem path being accessed.
        path: String,
        /// Underlying OS I/O error description.
        detail: String,
    },
}

/// Alias for [`LoadError`] used by multi-DLL sidecar loading APIs.
pub type LoaderError = LoadError;

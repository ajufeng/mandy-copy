//! Native (no-Wine) Linux x86-64 PE32+ parser, mapper, relocator, import resolver,
//! and guest `GS:` TEB/TLS0 host.

#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unused_must_use)]
#![warn(clippy::undocumented_unsafe_blocks)]

pub mod builder;
pub mod error;
pub mod image_set;
pub mod mapper;
mod mapper_stage;
mod mapper_sys;
pub mod pe;
mod pe_dirs;
pub mod peb_ldr;
mod sidecar;
pub mod teb;

pub use builder::{BuiltPe, PeLayoutPlan, SyntheticPeBuilder};
pub use error::{LoadError, LoaderError, PeError};
pub use image_set::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, DLL_THREAD_ATTACH, DLL_THREAD_DETACH, PeImageSet,
};
pub use mapper::{
    ImportResolver, LoadedModuleTable, MapOptions, MappedPeMetadata, MappedPeModule,
    SectionProtection, UnresolvedImportPolicy, lookup_live_module_metadata,
    unresolved_import_stub_thunk,
};
pub use pe::{
    BaseRelocation, DIR_BASERELOC, DIR_EXCEPTION, DIR_EXPORT, DIR_IMPORT, DIR_TLS, DOS_MAGIC,
    DataDirectory, ExportEntry, IMAGE_FILE_MACHINE_AMD64, IMAGE_NUMBEROF_DIRECTORY_ENTRIES,
    IMAGE_REL_BASED_ABSOLUTE, IMAGE_REL_BASED_DIR64, IMAGE_REL_BASED_HIGHLOW, IMAGE_SCN_CNT_CODE,
    IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_CNT_UNINITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, ImportModule, ImportSymbol, ImportThunk,
    PE_SIGNATURE, PE32_PLUS_OPTIONAL_MAGIC, PeImage, RelocationKind, RuntimeFunction,
    SectionHeader, TlsDirectory,
};
pub use peb_ldr::{LdrDataTableEntry, ListEntry, PebLdrData, UnicodeString};
pub use teb::{
    GsBaseMechanism, GuestClientId, GuestPeb, GuestTeb, GuestThreadContext, MIN_STATIC_TLS_ALIGN,
    StaticTlsTemplate, TEB_INLINE_TLS_SLOTS, decode_pe_tls_alignment,
    query_current_thread_stack_bounds,
};
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
pub use teb::{ScopedGuestGs, active_gs_mechanism, read_gs_base};

//! Native Linux x86-64 PE32+ image mapper, relocator, IAT resolver, W^X protector,
//! and live `GS:` guest execution host.
//!
//! Compiles cleanly on non-Linux/Windows targets with portable stubs returning
//! [`LoadError::UnsupportedPlatform`].

use crate::error::LoadError;
use crate::mapper_stage::StagedPeModule;
use crate::mapper_sys::PERM_EXEC;
use crate::pe::{ExportEntry, RuntimeFunction};
use crate::teb::{GuestTeb, StaticTlsTemplate};

pub use crate::mapper_sys::{
    LoadedModuleTable, MappedPeMetadata, UnresolvedImportPolicy, lookup_live_module_metadata,
    unresolved_import_stub_thunk,
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_os_pal::ScopedGuestGs;

/// Resolves imported DLL symbols to live `extern "win64"` host entrypoint addresses.
pub trait ImportResolver {
    /// Resolves `dll!name` to a host function address (`usize`).
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize>;

    /// Resolves `dll!#ordinal` to a host function address (`usize`).
    fn resolve_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize>;
}

/// Configuration knobs for [`MappedPeModule::load`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapOptions {
    /// Optional explicit preferred virtual address hint overriding `OptionalHeader.ImageBase`.
    pub preferred_base_override: Option<usize>,
    /// When `true`, guarantees the image is mapped at an address different from `ImageBase`.
    pub force_relocate: bool,
    /// Strict **W^X** enforcement is enabled by default (`false`).
    pub allow_rwx: bool,
    /// Policy for unresolved PE imports (strict [`UnresolvedImportPolicy::Error`] by default).
    pub unresolved_import_policy: UnresolvedImportPolicy,
}

/// Page-aligned protection snapshot recorded for one mapped PE section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionProtection {
    /// Section name.
    pub name: String,
    /// Page-aligned starting RVA (`(sec.virtual_address / 4096) * 4096`).
    pub virtual_address: u32,
    /// Page-aligned protected span in bytes (`[virtual_address, virtual_address + mapped_len)`).
    pub mapped_len: usize,
    /// Section readable flag.
    pub read: bool,
    /// Section writable flag.
    pub write: bool,
    /// Section executable flag.
    pub execute: bool,
}

/// A PE32+ image mapped into the process virtual address space with relocations applied,
/// imports resolved, and strict per-page W^X protections installed.
pub struct MappedPeModule {
    mapped_base: usize,
    mapped_len: usize,
    preferred_base: u64,
    relocated: bool,
    entry_point_rva: u32,
    tls_callback_rvas: Vec<u32>,
    tls_callback_vas: Vec<u64>,
    tls_template: Vec<u8>,
    tls_zero_fill: usize,
    tls_align: usize,
    tls_index: Option<u32>,
    exception_functions: Vec<RuntimeFunction>,
    exports: Vec<ExportEntry>,
    section_protections: Vec<SectionProtection>,
    page_perms: Vec<u8>,
    unresolved_imports: Vec<(String, String)>,
}

// Compile-time check: all fields of `MappedPeModule` are naturally `Send + Sync` (no unsafe impl).
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MappedPeModule>();
};

impl MappedPeModule {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_finalized(
        mapped_base: usize,
        mapped_len: usize,
        preferred_base: u64,
        relocated: bool,
        entry_point_rva: u32,
        tls_callback_rvas: Vec<u32>,
        tls_callback_vas: Vec<u64>,
        tls_template: Vec<u8>,
        tls_zero_fill: usize,
        tls_align: usize,
        tls_index: Option<u32>,
        exception_functions: Vec<RuntimeFunction>,
        exports: Vec<ExportEntry>,
        section_protections: Vec<SectionProtection>,
        page_perms: Vec<u8>,
        unresolved_imports: Vec<(String, String)>,
    ) -> Self {
        Self {
            mapped_base,
            mapped_len,
            preferred_base,
            relocated,
            entry_point_rva,
            tls_callback_rvas,
            tls_callback_vas,
            tls_template,
            tls_zero_fill,
            tls_align,
            tls_index,
            exception_functions,
            exports,
            section_protections,
            page_perms,
            unresolved_imports,
        }
    }

    /// Parses, maps, relocates, resolves imports, and W^X-protects a PE32+ image in memory
    /// using static TLS slot index `0`.
    pub fn load(
        bytes: &[u8],
        resolver: &dyn ImportResolver,
        opts: MapOptions,
    ) -> Result<Self, LoadError> {
        Self::load_with_tls_index(bytes, resolver, opts, 0)
    }

    /// Parses, maps, relocates, resolves imports, and W^X-protects a PE32+ image in memory,
    /// assigning `tls_index` to its `IMAGE_TLS_DIRECTORY64::AddressOfIndex` when a `.tls`
    /// directory is present.
    pub fn load_with_tls_index(
        bytes: &[u8],
        resolver: &dyn ImportResolver,
        opts: MapOptions,
        tls_index: u32,
    ) -> Result<Self, LoadError> {
        let mut staged = StagedPeModule::stage(bytes, opts, tls_index)?;
        staged.resolve_imports(resolver, opts.unresolved_import_policy)?;
        staged.finalize_wx()
    }

    /// Returns `true` if `rva` lies within mapped bounds on an executable (`PROT_EXEC`) page.
    #[inline]
    pub fn is_rva_executable(&self, rva: u32) -> bool {
        let off = rva as usize;
        if off >= self.mapped_len {
            return false;
        }
        self.page_perms
            .get(off / 4096)
            .is_some_and(|&bits| (bits & PERM_EXEC) != 0)
    }

    /// Returns the actual base virtual address where this PE image is mapped.
    #[inline]
    pub const fn mapped_base(&self) -> usize {
        self.mapped_base
    }

    /// Returns the total mapped image byte length (4 KiB aligned).
    #[inline]
    pub const fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    /// Returns the preferred `ImageBase` from the PE Optional Header.
    #[inline]
    pub const fn preferred_base(&self) -> u64 {
        self.preferred_base
    }

    /// Returns `true` if the image was mapped away from `preferred_base` and relocated.
    #[inline]
    pub const fn is_relocated(&self) -> bool {
        self.relocated
    }

    /// Returns the entry point RVA.
    #[inline]
    pub const fn entry_point_rva(&self) -> u32 {
        self.entry_point_rva
    }

    /// Returns relocated TLS callback VAs.
    #[inline]
    pub fn tls_callback_vas(&self) -> &[u64] {
        &self.tls_callback_vas
    }

    /// Returns validated TLS callback RVAs.
    #[inline]
    pub fn tls_callback_rvas(&self) -> &[u32] {
        &self.tls_callback_rvas
    }

    /// Returns the static `.tls` template bytes copied from the image.
    #[inline]
    pub fn tls_template(&self) -> &[u8] {
        &self.tls_template
    }

    /// Returns the `.tls` zero-fill byte count.
    #[inline]
    pub const fn tls_zero_fill(&self) -> usize {
        self.tls_zero_fill
    }

    /// Returns the assigned static TLS index (`gs:[0x58][idx]`) if this module has a `.tls` dir.
    #[inline]
    pub const fn tls_index(&self) -> Option<u32> {
        self.tls_index
    }

    /// Returns a cloned [`StaticTlsTemplate`] for this module's `.tls` section (honoring PE
    /// `Characteristics` alignment, minimum 16 bytes).
    pub fn tls_template_spec(&self) -> StaticTlsTemplate {
        StaticTlsTemplate::with_align(self.tls_template.clone(), self.tls_zero_fill, self.tls_align)
    }

    /// Returns the decoded static TLS alignment in bytes (`>= 16`, up to `4096`).
    #[inline]
    pub const fn tls_align(&self) -> usize {
        self.tls_align
    }

    /// Returns parsed `.pdata` exception functions.
    #[inline]
    pub fn exception_functions(&self) -> &[RuntimeFunction] {
        &self.exception_functions
    }

    /// Returns parsed exports.
    #[inline]
    pub fn exports(&self) -> &[ExportEntry] {
        &self.exports
    }

    /// Returns page-aligned section protection descriptors applied to this mapped image.
    #[inline]
    pub fn section_protections(&self) -> &[SectionProtection] {
        &self.section_protections
    }

    /// Returns `(dll, symbol)` pairs bound to diagnostic stub thunks under `LogAndStub` mode.
    #[inline]
    pub fn unresolved_imports(&self) -> &[(String, String)] {
        &self.unresolved_imports
    }

    /// Resolves an exported function name to its live virtual address strictly inside this image.
    pub fn resolve_export(&self, name: &str) -> Option<usize> {
        self.exports
            .iter()
            .find(|e| {
                e.name.as_deref() == Some(name)
                    && e.forwarder.is_none()
                    && e.rva != 0
                    && (e.rva as usize) < self.mapped_len
            })
            .and_then(|e| self.mapped_base.checked_add(e.rva as usize))
    }

    /// Resolves an exported function ordinal to its live virtual address strictly inside this image.
    pub fn resolve_export_by_ordinal(&self, ordinal: u16) -> Option<usize> {
        self.exports
            .iter()
            .find(|e| {
                e.ordinal == u32::from(ordinal)
                    && e.forwarder.is_none()
                    && e.rva != 0
                    && (e.rva as usize) < self.mapped_len
            })
            .and_then(|e| self.mapped_base.checked_add(e.rva as usize))
    }

    /// Invokes the PE entry point (`extern "win64" fn(usize, u32, usize) -> i32`) with `teb`
    /// installed into the calling thread's `GS:` segment base via [`vk_os_pal::ScopedGuestGs`].
    ///
    /// # Safety
    /// - Executes native x86-64 machine code from this mapped PE image in the current process.
    /// - Caller must ensure the loaded PE image is trusted and its entry point obeys the
    ///   Microsoft Win64 calling convention without corrupting host Rust state.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub unsafe fn call_entry_point(
        &self,
        teb: &mut GuestTeb,
        reason: u32,
    ) -> Result<i32, LoadError> {
        if self.entry_point_rva == 0 || !self.is_rva_executable(self.entry_point_rva) {
            return Err(LoadError::InvalidEntryPoint(self.entry_point_rva));
        }
        if teb.self_ptr == 0 {
            teb.init_self_ptr();
        }
        let entry_addr = self.mapped_base + (self.entry_point_rva as usize);
        let _gs = ScopedGuestGs::enter(teb)?;
        // SAFETY: `entry_addr` was verified to lie on a mapped `PROT_EXEC` page inside this
        // image; caller guarantees the PE entry code obeys the Win64 ABI. `ScopedGuestGs` keeps
        // `GS:` pointed at `teb` for the duration of the call and restores it on drop.
        let entry_fn: unsafe extern "win64" fn(usize, u32, usize) -> i32 =
            unsafe { std::mem::transmute(entry_addr) };
        // SAFETY: Invoking validated executable Win64 entry point under caller's safety contract.
        let rc = unsafe { entry_fn(self.mapped_base, reason, 0) };
        Ok(rc)
    }

    /// Portable non-Linux-x86_64 stub.
    ///
    /// # Safety
    /// Same as Linux x86-64 implementation; always returns [`LoadError::UnsupportedPlatform`].
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub unsafe fn call_entry_point(
        &self,
        _teb: &mut GuestTeb,
        _reason: u32,
    ) -> Result<i32, LoadError> {
        Err(LoadError::UnsupportedPlatform(
            "native Linux x86-64 guest execution requires target_os=linux and target_arch=x86_64",
        ))
    }

    /// Pre-validates and invokes every relocated TLS callback (`PIMAGE_TLS_CALLBACK`,
    /// `extern "win64"`) with `teb` installed into `GS:`, returning the number invoked.
    ///
    /// # Safety
    /// - Executes native x86-64 TLS callback machine code from this mapped PE image.
    /// - Caller must ensure every TLS callback obeys the Microsoft Win64 ABI without corrupting
    ///   host Rust memory.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub unsafe fn call_tls_callbacks(
        &self,
        teb: &mut GuestTeb,
        reason: u32,
    ) -> Result<usize, LoadError> {
        if self.tls_callback_rvas.is_empty() {
            return Ok(0);
        }
        // Pre-validate ALL TLS callback RVAs for mapped executable permission BEFORE entering
        // `ScopedGuestGs` or invoking callback 0.
        for &cb_rva in &self.tls_callback_rvas {
            if !self.is_rva_executable(cb_rva) {
                return Err(LoadError::InvalidEntryPoint(cb_rva));
            }
        }
        if teb.self_ptr == 0 {
            teb.init_self_ptr();
        }
        let _gs = ScopedGuestGs::enter(teb)?;
        let mut invoked = 0usize;
        for &cb_rva in &self.tls_callback_rvas {
            let cb_addr = self.mapped_base + (cb_rva as usize);
            // SAFETY: `cb_addr` lies on a verified `PROT_EXEC` page inside this mapped image and
            // caller guarantees the callback obeys `PIMAGE_TLS_CALLBACK` (`extern "win64"`).
            let cb: unsafe extern "win64" fn(usize, u32, usize) =
                unsafe { std::mem::transmute(cb_addr) };
            // SAFETY: Invoking pre-validated executable TLS callback under live `ScopedGuestGs`.
            unsafe { cb(self.mapped_base, reason, 0) };
            invoked += 1;
        }
        Ok(invoked)
    }

    /// Portable non-Linux-x86_64 stub.
    ///
    /// # Safety
    /// Same as Linux x86-64 implementation; always returns [`LoadError::UnsupportedPlatform`].
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub unsafe fn call_tls_callbacks(
        &self,
        _teb: &mut GuestTeb,
        _reason: u32,
    ) -> Result<usize, LoadError> {
        Err(LoadError::UnsupportedPlatform(
            "native Linux x86-64 TLS execution requires target_os=linux and target_arch=x86_64",
        ))
    }
}

impl Drop for MappedPeModule {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if self.mapped_base != 0 && self.mapped_len != 0 {
            crate::mapper_sys::unregister_live_module_metadata(self.mapped_base);
            // SAFETY: `[mapped_base, mapped_base + mapped_len)` was returned by `libc::mmap` in
            // `RawMapping::allocate` and is unmapped exactly once here.
            unsafe {
                let _ = libc::munmap(self.mapped_base as *mut libc::c_void, self.mapped_len);
            }
            self.mapped_base = 0;
            self.mapped_len = 0;
        }
    }
}

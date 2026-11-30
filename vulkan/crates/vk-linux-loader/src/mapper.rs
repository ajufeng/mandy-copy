//! Native Linux x86-64 PE32+ image mapper, relocator, IAT resolver, W^X protector,
//! and live `GS:` guest execution host.
//!
//! Compiles cleanly on non-Linux/Windows targets with portable stubs returning
//! [`LoadError::UnsupportedPlatform`].

use crate::error::LoadError;
use crate::mapper_sys::PERM_EXEC;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::mapper_sys::{
    PAGE_SIZE, PERM_READ, PERM_WRITE, RawMapping, align_up, perm_bits_to_linux,
};
use crate::pe::{ExportEntry, PeImage, RuntimeFunction};
use crate::teb::{GuestTeb, StaticTlsTemplate};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::teb::{MIN_STATIC_TLS_ALIGN, decode_pe_tls_alignment};

pub use crate::mapper_sys::LoadedModuleTable;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::pe::{ImportSymbol, RelocationKind};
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
    /// When `true`, guarantees the image is mapped at an address different from `ImageBase`
    /// so `.reloc` base relocations are unconditionally exercised.
    pub force_relocate: bool,
    /// Strict **W^X** enforcement is enabled by default (`false`). Setting `true` permits
    /// mapping PE sections that request simultaneous `WRITE | EXECUTE`.
    pub allow_rwx: bool,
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
}

// Compile-time check: all fields of `MappedPeModule` are naturally `Send + Sync` (no unsafe impl).
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MappedPeModule>();
};

impl MappedPeModule {
    /// Parses, maps, relocates, resolves imports, and W^X-protects a PE32+ image in memory
    /// using static TLS slot index `0`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn load_with_tls_index(
        bytes: &[u8],
        resolver: &dyn ImportResolver,
        opts: MapOptions,
        tls_index: u32,
    ) -> Result<Self, LoadError> {
        let pe = PeImage::parse(bytes)?;

        // 1. Up-front section W^X validation.
        if !opts.allow_rwx {
            for sec in &pe.sections {
                if sec.is_rwx() {
                    return Err(LoadError::RwxSectionRejected {
                        section: sec.name.clone(),
                    });
                }
            }
        }

        // 2. Reserve + commit RW anonymous pages for the full image.
        let mapped_len = align_up(pe.size_of_image as usize, PAGE_SIZE).ok_or(
            LoadError::OsMemoryFailed {
                op: "size_of_image align overflow",
                code: libc::ENOMEM,
            },
        )?;
        let preferred_hint = if opts.force_relocate {
            None
        } else {
            Some(opts.preferred_base_override.unwrap_or(pe.image_base as usize))
        };
        let mapping = RawMapping::allocate(
            mapped_len,
            preferred_hint,
            pe.image_base as usize,
            opts.force_relocate,
        )?;
        let mapped_base = mapping.base;
        let relocated = (mapped_base as u64) != pe.image_base;

        // 3. Copy PE headers & section raw payloads (clamped to `virtual_size` when non-zero).
        let hdr_copy_len = (pe.size_of_headers as usize)
            .min(bytes.len())
            .min(mapped_len);
        // SAFETY: `mapping` owns `[mapped_base, mapped_base + mapped_len)` with RW permissions,
        // and `hdr_copy_len <= bytes.len()` and `<= mapped_len`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped_base as *mut u8, hdr_copy_len);
        }

        for sec in &pe.sections {
            let copy_len = sec.raw_copy_size() as usize;
            if copy_len == 0 {
                continue;
            }
            let src_start = sec.raw_offset as usize;
            let dst_start = sec.virtual_address as usize;
            let src_end = src_start.checked_add(copy_len).ok_or(LoadError::OsMemoryFailed {
                op: "section source copy overflow",
                code: libc::EINVAL,
            })?;
            let dst_end = dst_start.checked_add(copy_len).ok_or(LoadError::OsMemoryFailed {
                op: "section destination copy overflow",
                code: libc::EINVAL,
            })?;
            if dst_end > mapped_len || src_end > bytes.len() {
                return Err(LoadError::OsMemoryFailed {
                    op: "section copy bounds",
                    code: libc::EINVAL,
                });
            }
            // SAFETY: Source and destination ranges were bounds-checked against `bytes` and `mapping`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(src_start),
                    (mapped_base + dst_start) as *mut u8,
                    copy_len,
                );
            }
        }

        // 4. Apply base relocations when mapped_base != ImageBase.
        let delta_u64 = (mapped_base as u64).wrapping_sub(pe.image_base);
        let delta_i64 = delta_u64 as i64;
        if relocated {
            for rel in &pe.relocations {
                let off = rel.rva as usize;
                match rel.kind {
                    RelocationKind::Absolute => {}
                    RelocationKind::Dir64 => {
                        let end = off
                            .checked_add(8)
                            .ok_or(LoadError::RelocationOutOfBounds { rva: rel.rva })?;
                        if end > mapped_len {
                            return Err(LoadError::RelocationOutOfBounds { rva: rel.rva });
                        }
                        let ptr = (mapped_base + off) as *mut u64;
                        // SAFETY: `[off, off + 8)` is inside our exclusively owned RW mapping.
                        unsafe {
                            let cur = ptr.read_unaligned();
                            ptr.write_unaligned(cur.wrapping_add(delta_u64));
                        }
                    }
                    RelocationKind::HighLow => {
                        if delta_i64 < i64::from(i32::MIN) || delta_i64 > i64::from(i32::MAX) {
                            return Err(LoadError::RelocationOverflow {
                                rva: rel.rva,
                                delta: delta_i64,
                            });
                        }
                        let end = off
                            .checked_add(4)
                            .ok_or(LoadError::RelocationOutOfBounds { rva: rel.rva })?;
                        if end > mapped_len {
                            return Err(LoadError::RelocationOutOfBounds { rva: rel.rva });
                        }
                        let ptr = (mapped_base + off) as *mut u32;
                        // SAFETY: `[off, off + 4)` is inside our exclusively owned RW mapping.
                        let cur = unsafe { ptr.read_unaligned() };
                        let next_i64 = i64::from(cur) + delta_i64;
                        let Ok(next_u32) = u32::try_from(next_i64) else {
                            return Err(LoadError::RelocationOverflow {
                                rva: rel.rva,
                                delta: delta_i64,
                            });
                        };
                        // SAFETY: `[off, off + 4)` is inside our exclusively owned RW mapping.
                        unsafe {
                            ptr.write_unaligned(next_u32);
                        }
                    }
                    RelocationKind::Unknown(kind) => {
                        return Err(LoadError::UnsupportedRelocationType(kind));
                    }
                }
            }
        }

        // 5. Resolve every Import Address Table (IAT) slot.
        for imp_mod in &pe.imports {
            for thunk in &imp_mod.thunks {
                let resolved = match &thunk.symbol {
                    ImportSymbol::ByName { name, .. } => resolver
                        .resolve_by_name(&imp_mod.dll_name, name)
                        .ok_or_else(|| LoadError::UnresolvedImport {
                            dll: imp_mod.dll_name.clone(),
                            symbol: name.clone(),
                        })?,
                    ImportSymbol::ByOrdinal(ord) => resolver
                        .resolve_by_ordinal(&imp_mod.dll_name, *ord)
                        .ok_or_else(|| LoadError::UnresolvedImport {
                            dll: imp_mod.dll_name.clone(),
                            symbol: format!("#{ord}"),
                        })?,
                };
                let off = thunk.iat_rva as usize;
                let end = off
                    .checked_add(8)
                    .ok_or(LoadError::IatOutOfBounds { rva: thunk.iat_rva })?;
                if end > mapped_len {
                    return Err(LoadError::IatOutOfBounds { rva: thunk.iat_rva });
                }
                let slot = (mapped_base + off) as *mut u64;
                // SAFETY: `[off, off + 8)` is inside our exclusively owned RW mapping.
                unsafe {
                    slot.write_unaligned(resolved as u64);
                }
            }
        }

        // 6. Capture TLS metadata using checked RVAs (never wrapping out-of-image VAs).
        let mut tls_callback_rvas = Vec::new();
        let mut tls_callback_vas = Vec::new();
        let mut tls_template = Vec::new();
        let mut tls_zero_fill = 0usize;
        let mut tls_align = MIN_STATIC_TLS_ALIGN;
        let mut assigned_tls_index = None;
        if let Some(ref tls) = pe.tls {
            assigned_tls_index = Some(tls_index);
            tls_zero_fill = tls.size_of_zero_fill as usize;
            tls_align = decode_pe_tls_alignment(tls.characteristics);
            if tls.raw_data_end_va > tls.raw_data_start_va {
                let tpl_len = (tls.raw_data_end_va - tls.raw_data_start_va) as usize;
                if let Some(rel_start) = tls.raw_data_start_va.checked_sub(pe.image_base) {
                    let start = rel_start as usize;
                    if start.checked_add(tpl_len).is_some_and(|e| e <= mapped_len) {
                        tls_template.resize(tpl_len, 0);
                        // SAFETY: `[start, start + tpl_len)` is within our owned mapping.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (mapped_base + start) as *const u8,
                                tls_template.as_mut_ptr(),
                                tpl_len,
                            );
                        }
                    }
                }
            }
            if let Some(idx_off) = tls.address_of_index_va.checked_sub(pe.image_base) {
                let idx_off = idx_off as usize;
                if idx_off.checked_add(4).is_some_and(|e| e <= mapped_len) {
                    // Assign this module's static TLS slot index (`gs:[0x58][tls_index]`).
                    // SAFETY: `[idx_off, idx_off + 4)` is inside our owned RW mapping.
                    unsafe {
                        ((mapped_base + idx_off) as *mut u32).write_unaligned(tls_index);
                    }
                }
            }
            for &cb_va in &tls.callback_vas {
                let Some(cb_rva) = pe.va_to_rva(cb_va) else {
                    return Err(LoadError::InvalidEntryPoint(0));
                };
                if (cb_rva as usize) >= mapped_len {
                    return Err(LoadError::InvalidEntryPoint(cb_rva));
                }
                tls_callback_rvas.push(cb_rva);
                tls_callback_vas.push((mapped_base as u64) + u64::from(cb_rva));
            }
        }

        // 7. Apply strict per-page W^X protections via `mprotect`.
        let num_pages = mapped_len / PAGE_SIZE;
        let mut page_perms = vec![0u8; num_pages];
        let hdr_pages = align_up(pe.size_of_headers as usize, PAGE_SIZE)
            .unwrap_or(PAGE_SIZE)
            .min(mapped_len)
            / PAGE_SIZE;
        for p in page_perms.iter_mut().take(hdr_pages) {
            *p |= PERM_READ;
        }

        let mut section_protections = Vec::with_capacity(pe.sections.len());
        for sec in &pe.sections {
            let span = sec.mapped_size() as usize;
            if span == 0 {
                continue;
            }
            let start_page = (sec.virtual_address as usize) / PAGE_SIZE;
            let end_byte = (sec.virtual_address as usize)
                .saturating_add(span)
                .min(mapped_len);
            let end_page = align_up(end_byte, PAGE_SIZE).unwrap_or(mapped_len) / PAGE_SIZE;

            let mut perm_bits = 0u8;
            if sec.is_readable() {
                perm_bits |= PERM_READ;
            }
            if sec.is_writable() {
                perm_bits |= PERM_WRITE;
            }
            if sec.is_executable() {
                perm_bits |= PERM_EXEC;
            }
            for p in &mut page_perms[start_page..end_page.min(num_pages)] {
                *p |= perm_bits;
                if !opts.allow_rwx && (*p & (PERM_WRITE | PERM_EXEC)) == (PERM_WRITE | PERM_EXEC) {
                    return Err(LoadError::RwxSectionRejected {
                        section: sec.name.clone(),
                    });
                }
            }
            section_protections.push(SectionProtection {
                name: sec.name.clone(),
                virtual_address: (start_page * PAGE_SIZE) as u32,
                mapped_len: (end_page.saturating_sub(start_page)) * PAGE_SIZE,
                read: sec.is_readable(),
                write: sec.is_writable(),
                execute: sec.is_executable(),
            });
        }

        // Coalesce contiguous pages with identical protection and invoke `mprotect`.
        let mut idx = 0usize;
        while idx < num_pages {
            let bits = page_perms[idx];
            let run_start = idx;
            while idx < num_pages && page_perms[idx] == bits {
                idx += 1;
            }
            let prot = perm_bits_to_linux(bits);
            let addr = mapped_base + run_start * PAGE_SIZE;
            let len = (idx - run_start) * PAGE_SIZE;
            // SAFETY: `[addr, addr + len)` is a page-aligned subrange of our owned mapping.
            let rc = unsafe { libc::mprotect(addr as *mut libc::c_void, len, prot) };
            if rc != 0 {
                let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                return Err(LoadError::OsMemoryFailed {
                    op: "mprotect",
                    code,
                });
            }
        }

        tracing::debug!(
            mapped_base = format_args!("{mapped_base:#x}"),
            preferred_base = format_args!("{:#x}", pe.image_base),
            mapped_len,
            relocated,
            sections = pe.sections.len(),
            imports = pe.imports.len(),
            "mapped PE32+ image natively with W^X protections"
        );

        let (base, len) = mapping.into_raw();
        Ok(Self {
            mapped_base: base,
            mapped_len: len,
            preferred_base: pe.image_base,
            relocated,
            entry_point_rva: pe.entry_point_rva,
            tls_callback_rvas,
            tls_callback_vas,
            tls_template,
            tls_zero_fill,
            tls_align,
            tls_index: assigned_tls_index,
            exception_functions: pe.exception_functions,
            exports: pe.exports,
            section_protections,
            page_perms,
        })
    }

    /// Portable non-Linux-x86_64 stub returning [`LoadError::UnsupportedPlatform`].
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub fn load(
        bytes: &[u8],
        resolver: &dyn ImportResolver,
        opts: MapOptions,
    ) -> Result<Self, LoadError> {
        Self::load_with_tls_index(bytes, resolver, opts, 0)
    }

    /// Portable non-Linux-x86_64 stub returning [`LoadError::UnsupportedPlatform`].
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    pub fn load_with_tls_index(
        bytes: &[u8],
        _resolver: &dyn ImportResolver,
        _opts: MapOptions,
        _tls_index: u32,
    ) -> Result<Self, LoadError> {
        let pe = PeImage::parse(bytes)?;
        tracing::debug!(
            size_of_image = pe.size_of_image,
            "PE32+ parsed on non-Linux-x86_64 host; native mapping unsupported"
        );
        Err(LoadError::UnsupportedPlatform(
            "native Linux x86-64 PE mapping requires target_os=linux and target_arch=x86_64",
        ))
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

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::builder::SyntheticPeBuilder;

    struct EmptyResolver;
    impl ImportResolver for EmptyResolver {
        fn resolve_by_name(&self, _dll: &str, _name: &str) -> Option<usize> {
            None
        }
        fn resolve_by_ordinal(&self, _dll: &str, _ordinal: u16) -> Option<usize> {
            None
        }
    }

    #[test]
    fn rejects_rwx_section_by_default() {
        let built = SyntheticPeBuilder::new().with_rwx_text(true).build();
        let err = MappedPeModule::load(&built.bytes, &EmptyResolver, MapOptions::default())
            .err()
            .expect("RWX section must be rejected under default W^X policy");
        assert!(matches!(err, LoadError::RwxSectionRejected { .. }));
    }

    #[test]
    fn returns_structured_unresolved_import_error() {
        let mut b = SyntheticPeBuilder::new();
        b.add_import("missing.dll", "MissingProc");
        let built = b.build();
        let err = MappedPeModule::load(&built.bytes, &EmptyResolver, MapOptions::default())
            .err()
            .expect("missing import must error");
        assert!(matches!(
            err,
            LoadError::UnresolvedImport { ref dll, ref symbol }
            if dll == "missing.dll" && symbol == "MissingProc"
        ));
    }

    #[test]
    fn rejects_non_executable_entry_point_and_tls_callback() {
        let mut b = SyntheticPeBuilder::new();
        b.add_rodata("not_code", 8, &[0xC3; 8]);
        let plan = b.plan_layout();
        // Point TLS callback at `.rdata` (non-executable) and corrupt entry point to `.rdata`.
        b.set_tls(&[1, 2, 3, 4], &[plan.rodata_rvas["not_code"]]);
        let mut built = b.build();
        let opt_off = 0x80 + 4 + 20;
        built.bytes[opt_off + 0x10..opt_off + 0x14]
            .copy_from_slice(&plan.rodata_rvas["not_code"].to_le_bytes());

        let module = MappedPeModule::load(&built.bytes, &EmptyResolver, MapOptions::default())
            .expect("load succeeds");
        let mut teb = GuestTeb::new_boxed();
        assert!(matches!(
            // SAFETY: Testing rejection before any jump occurs.
            unsafe { module.call_entry_point(&mut teb, 1) },
            Err(LoadError::InvalidEntryPoint(_))
        ));
        assert!(matches!(
            // SAFETY: Testing pre-validation rejection before any TLS callback executes.
            unsafe { module.call_tls_callbacks(&mut teb, 1) },
            Err(LoadError::InvalidEntryPoint(_))
        ));
    }

    #[test]
    fn executes_minimal_win64_pe_reading_gs_teb_self_ptr() {
        let code = vec![
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x0F, 0x95,
            0xC0, 0x0F, 0xB6, 0xC0, 0xC3,
        ];
        let mut b = SyntheticPeBuilder::new();
        b.set_text(code, 0);
        let built = b.build();
        let module = MappedPeModule::load(
            &built.bytes,
            &EmptyResolver,
            MapOptions {
                force_relocate: true,
                ..MapOptions::default()
            },
        )
        .expect("load must succeed");
        assert!(module.is_relocated());

        let mut teb = GuestTeb::new_boxed();
        // SAFETY: Trusted hand-assembled 19-byte Win64 test stub.
        let rc = unsafe { module.call_entry_point(&mut teb, 1) }
            .expect("entry point must execute natively");
        assert_eq!(rc, 1);
    }
}

//! Two-phase native PE32+ image staging ([`StagedPeModule`]) enabling circular multi-DLL
//! import resolution with strict per-page W^X enforcement.
//!
//! - **Phase 1 (`stage`)**: validates W^X, allocates RW anonymous pages, copies PE headers and
//!   sections, applies base relocations, and initializes static `.tls` metadata + `_tls_index`.
//!   Exports (`mapped_base + rva`) are already final and queryable immediately after Phase 1.
//! - **Phase 2a (`resolve_imports`)**: patches every IAT slot once all sibling modules in a
//!   load batch have completed Phase 1.
//! - **Phase 2b (`finalize_wx`)**: applies coalesced strict per-page W^X `mprotect` protections,
//!   registers live module metadata, and transfers ownership to [`MappedPeModule`].

use crate::error::LoadError;
use crate::mapper::{ImportResolver, MapOptions, MappedPeModule};
use crate::mapper_sys::UnresolvedImportPolicy;
use crate::pe::PeImage;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::mapper::SectionProtection;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::mapper_sys::{
    MappedPeMetadata, PAGE_SIZE, PERM_EXEC, PERM_READ, PERM_WRITE, RawMapping, align_up,
    perm_bits_to_linux, register_live_module_metadata, unresolved_import_stub_thunk,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::pe::{ExportEntry, ImportSymbol, RelocationKind};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::teb::{MIN_STATIC_TLS_ALIGN, StaticTlsTemplate, decode_pe_tls_alignment};

/// A PE32+ image that has completed Phase 1 (mapped + relocated in RW memory) and is ready for
/// cross-module IAT resolution followed by final W^X `mprotect`.
///
/// Automatically unmaps its [`RawMapping`] on drop if any later step in a multi-DLL batch fails.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct StagedPeModule {
    pe: PeImage,
    mapping: RawMapping,
    relocated: bool,
    tls_callback_rvas: Vec<u32>,
    tls_callback_vas: Vec<u64>,
    tls_template: Vec<u8>,
    tls_zero_fill: usize,
    tls_align: usize,
    assigned_tls_index: Option<u32>,
    allow_rwx: bool,
    unresolved_imports: Vec<(String, String)>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl StagedPeModule {
    /// Phase 1: parses, validates W^X, maps RW pages, copies headers/sections, applies base
    /// relocations, and captures `.tls` metadata + `_tls_index`.
    pub(crate) fn stage(
        bytes: &[u8],
        opts: MapOptions,
        tls_index: u32,
    ) -> Result<Self, LoadError> {
        let pe = PeImage::parse(bytes)?;
        Self::stage_parsed(bytes, pe, opts, tls_index)
    }

    /// Phase 1 variant accepting an already-parsed [`PeImage`] to avoid double-parsing during
    /// sidecar discovery.
    pub(crate) fn stage_parsed(
        bytes: &[u8],
        pe: PeImage,
        opts: MapOptions,
        tls_index: u32,
    ) -> Result<Self, LoadError> {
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

        // 5. Capture TLS metadata using checked RVAs (never wrapping out-of-image VAs).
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

        Ok(Self {
            pe,
            mapping,
            relocated,
            tls_callback_rvas,
            tls_callback_vas,
            tls_template,
            tls_zero_fill,
            tls_align,
            assigned_tls_index,
            allow_rwx: opts.allow_rwx,
            unresolved_imports: Vec::new(),
        })
    }

    #[inline]
    pub(crate) const fn mapped_base(&self) -> usize {
        self.mapping.base
    }

    #[inline]
    pub(crate) const fn mapped_len(&self) -> usize {
        self.mapping.len
    }

    #[inline]
    pub(crate) fn exports(&self) -> &[ExportEntry] {
        &self.pe.exports
    }

    /// Phase 2a: patches every IAT slot in this staged mapping using `resolver`.
    pub(crate) fn resolve_imports(
        &mut self,
        resolver: &dyn ImportResolver,
        policy: UnresolvedImportPolicy,
    ) -> Result<(), LoadError> {
        let mapped_base = self.mapping.base;
        let mapped_len = self.mapping.len;
        for imp_mod in &self.pe.imports {
            for thunk in &imp_mod.thunks {
                let (sym_label, maybe_addr) = match &thunk.symbol {
                    ImportSymbol::ByName { name, .. } => {
                        (name.clone(), resolver.resolve_by_name(&imp_mod.dll_name, name))
                    }
                    ImportSymbol::ByOrdinal(ord) => (
                        format!("#{ord}"),
                        resolver.resolve_by_ordinal(&imp_mod.dll_name, *ord),
                    ),
                };
                let resolved = match (maybe_addr, policy) {
                    (Some(addr), _) => addr,
                    (None, UnresolvedImportPolicy::Error) => {
                        return Err(LoadError::UnresolvedImport {
                            dll: imp_mod.dll_name.clone(),
                            symbol: sym_label,
                        });
                    }
                    (None, UnresolvedImportPolicy::LogAndStub) => {
                        tracing::warn!(
                            dll = %imp_mod.dll_name,
                            symbol = %sym_label,
                            "binding unresolved PE import to diagnostic stub thunk"
                        );
                        self.unresolved_imports
                            .push((imp_mod.dll_name.clone(), sym_label));
                        unresolved_import_stub_thunk as *const () as usize
                    }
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
        Ok(())
    }

    /// Phase 2b: applies strict per-page W^X protections via `mprotect`, registers live metadata,
    /// and transfers ownership to a live [`MappedPeModule`].
    pub(crate) fn finalize_wx(self) -> Result<MappedPeModule, LoadError> {
        let mapped_base = self.mapping.base;
        let mapped_len = self.mapping.len;
        let num_pages = mapped_len / PAGE_SIZE;
        let mut page_perms = vec![0u8; num_pages];
        let hdr_pages = align_up(self.pe.size_of_headers as usize, PAGE_SIZE)
            .unwrap_or(PAGE_SIZE)
            .min(mapped_len)
            / PAGE_SIZE;
        for p in page_perms.iter_mut().take(hdr_pages) {
            *p |= PERM_READ;
        }

        let mut section_protections = Vec::with_capacity(self.pe.sections.len());
        for sec in &self.pe.sections {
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
                if !self.allow_rwx
                    && (*p & (PERM_WRITE | PERM_EXEC)) == (PERM_WRITE | PERM_EXEC)
                {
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
            preferred_base = format_args!("{:#x}", self.pe.image_base),
            mapped_len,
            relocated = self.relocated,
            sections = self.pe.sections.len(),
            imports = self.pe.imports.len(),
            "mapped PE32+ image natively with W^X protections"
        );

        let (base, len) = self.mapping.into_raw();
        let module = MappedPeModule::from_finalized(
            base,
            len,
            self.pe.image_base,
            self.relocated,
            self.pe.entry_point_rva,
            self.tls_callback_rvas,
            self.tls_callback_vas,
            self.tls_template,
            self.tls_zero_fill,
            self.tls_align,
            self.assigned_tls_index,
            self.pe.exception_functions,
            self.pe.exports,
            section_protections,
            page_perms,
            self.unresolved_imports,
        );
        let static_tls_template = module.tls_index().map(|_| StaticTlsTemplate {
            raw_data: module.tls_template().to_vec(),
            zero_fill: module.tls_zero_fill(),
            align: module.tls_align(),
        });
        register_live_module_metadata(MappedPeMetadata {
            mapped_base: module.mapped_base(),
            mapped_len: module.mapped_len(),
            section_protections: module.section_protections().to_vec(),
            exception_functions: module.exception_functions().to_vec(),
            static_tls_template,
            tls_callback_vas: module.tls_callback_vas().to_vec(),
            tls_callback_rvas: module.tls_callback_rvas().to_vec(),
        });
        Ok(module)
    }
}

/// Portable non-Linux-x86_64 stub for [`StagedPeModule`].
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) struct StagedPeModule;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl StagedPeModule {
    pub(crate) fn stage(
        bytes: &[u8],
        _opts: MapOptions,
        _tls_index: u32,
    ) -> Result<Self, LoadError> {
        let pe = PeImage::parse(bytes)?;
        Self::stage_parsed(bytes, pe, _opts, _tls_index)
    }

    pub(crate) fn stage_parsed(
        _bytes: &[u8],
        pe: PeImage,
        _opts: MapOptions,
        _tls_index: u32,
    ) -> Result<Self, LoadError> {
        tracing::debug!(
            size_of_image = pe.size_of_image,
            "PE32+ parsed on non-Linux-x86_64 host; native mapping unsupported"
        );
        Err(LoadError::UnsupportedPlatform(
            "native Linux x86-64 PE mapping requires target_os=linux and target_arch=x86_64",
        ))
    }

    pub(crate) fn resolve_imports(
        &mut self,
        _resolver: &dyn ImportResolver,
        _policy: UnresolvedImportPolicy,
    ) -> Result<(), LoadError> {
        Err(LoadError::UnsupportedPlatform(
            "native Linux x86-64 PE mapping requires target_os=linux and target_arch=x86_64",
        ))
    }

    pub(crate) fn finalize_wx(self) -> Result<MappedPeModule, LoadError> {
        Err(LoadError::UnsupportedPlatform(
            "native Linux x86-64 PE mapping requires target_os=linux and target_arch=x86_64",
        ))
    }
}

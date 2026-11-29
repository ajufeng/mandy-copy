//! PE32+ Data Directory parsers (relocations, imports, exports, TLS, `.pdata` exceptions).
//!
//! Pure-Rust, zero `unsafe`, strict checked arithmetic, single-section raw containment, and
//! bounded iteration with mandatory terminator checks.

use crate::error::PeError;
use crate::pe::{
    BaseRelocation, DIR_BASERELOC, DIR_EXCEPTION, DIR_EXPORT, DIR_IMPORT, DIR_TLS, ExportEntry,
    ImportModule, ImportSymbol, ImportThunk, PeImage, RelocationKind, RuntimeFunction,
    TlsDirectory,
};

const MAX_CSTRING_LEN: usize = 512;
const MAX_IMPORT_MODULES: usize = 4096;
const MAX_IMPORT_THUNKS_PER_MODULE: usize = 65_536;
const MAX_TLS_CALLBACKS: usize = 1024;
const MAX_EXPORTS: usize = 131_072;

impl PeImage {
    pub(crate) fn parse_relocations(&self, bytes: &[u8]) -> Result<Vec<BaseRelocation>, PeError> {
        let dir = self.data_directories[DIR_BASERELOC];
        if !dir.is_present() {
            return Ok(Vec::new());
        }
        let table = self.rva_slice(bytes, dir.rva, dir.size as usize, "base relocations")?;
        let mut out = Vec::new();
        let mut cursor = 0usize;

        while cursor < table.len() {
            let rem = table.len() - cursor;
            if rem < 8 {
                return Err(PeError::InvalidRelocationBlock {
                    offset: cursor,
                    detail: "trailing bytes smaller than 8-byte relocation block header",
                });
            }
            let page_rva = read_u32(table, cursor, "reloc.PageRVA")?;
            let block_size = read_u32(table, cursor + 4, "reloc.BlockSize")? as usize;
            if block_size < 8 || block_size > rem || !block_size.is_multiple_of(2) {
                return Err(PeError::InvalidRelocationBlock {
                    offset: cursor,
                    detail: "invalid relocation block size",
                });
            }
            let mut entry_off = cursor + 8;
            let block_end = cursor + block_size;
            while entry_off < block_end {
                let raw = read_u16(table, entry_off, "reloc.entry")?;
                let kind = RelocationKind::from_raw(raw >> 12);
                let offset = u32::from(raw & 0x0FFF);
                let rva = page_rva
                    .checked_add(offset)
                    .ok_or(PeError::ArithmeticOverflow("relocation target RVA"))?;
                if kind != RelocationKind::Absolute {
                    out.push(BaseRelocation { rva, kind });
                }
                entry_off += 2;
            }
            cursor = block_end;
        }
        Ok(out)
    }

    pub(crate) fn parse_imports(&self, bytes: &[u8]) -> Result<Vec<ImportModule>, PeError> {
        let dir = self.data_directories[DIR_IMPORT];
        if !dir.is_present() {
            return Ok(Vec::new());
        }
        let (start, avail_bytes) =
            self.rva_raw_span(dir.rva, bytes.len())
                .ok_or(PeError::UnmappedRva {
                    context: "import directory",
                    rva: dir.rva,
                })?;
        let desc_end_limit = checked_add(start, avail_bytes, "import directory section end")?;

        let mut modules = Vec::new();
        let mut terminated = false;
        for idx in 0..MAX_IMPORT_MODULES {
            let rel_off = idx
                .checked_mul(20)
                .ok_or(PeError::ArithmeticOverflow("import descriptor offset"))?;
            let desc_off = checked_add(start, rel_off, "import descriptor offset")?;
            let desc_end = checked_add(desc_off, 20, "import descriptor end")?;
            if desc_end > desc_end_limit {
                return Err(PeError::Truncated {
                    context: "import descriptor",
                    offset: desc_off,
                });
            }
            let oft = read_u32(bytes, desc_off, "Import.OriginalFirstThunk")?;
            let name_rva = read_u32(bytes, desc_off + 12, "Import.Name")?;
            let ft = read_u32(bytes, desc_off + 16, "Import.FirstThunk")?;
            if oft == 0 && name_rva == 0 && ft == 0 {
                terminated = true;
                break;
            }
            if name_rva == 0 || ft == 0 {
                return Err(PeError::InvalidDirectory {
                    directory: "import",
                    detail: "descriptor has zero Name or FirstThunk RVA",
                });
            }
            let dll_name = self.rva_cstring(bytes, name_rva, "import DLL name")?;

            let lookup_rva = if oft != 0 { oft } else { ft };
            let (lookup_off, lookup_avail) =
                self.rva_raw_span(lookup_rva, bytes.len())
                    .ok_or(PeError::UnmappedRva {
                        context: "import lookup table",
                        rva: lookup_rva,
                    })?;
            let lookup_end_limit =
                checked_add(lookup_off, lookup_avail, "import lookup table section end")?;

            let mut thunks = Vec::new();
            let mut thunk_terminated = false;
            for t_idx in 0..MAX_IMPORT_THUNKS_PER_MODULE {
                let t_rel = t_idx
                    .checked_mul(8)
                    .ok_or(PeError::ArithmeticOverflow("import thunk offset"))?;
                let entry_off = checked_add(lookup_off, t_rel, "import thunk offset")?;
                let entry_end = checked_add(entry_off, 8, "import thunk end")?;
                if entry_end > lookup_end_limit {
                    return Err(PeError::Truncated {
                        context: "IMAGE_THUNK_DATA64",
                        offset: entry_off,
                    });
                }
                let val = read_u64(bytes, entry_off, "IMAGE_THUNK_DATA64")?;
                if val == 0 {
                    thunk_terminated = true;
                    break;
                }
                let iat_offset_bytes = u32::try_from(t_idx)
                    .ok()
                    .and_then(|i| i.checked_mul(8))
                    .ok_or(PeError::ArithmeticOverflow("IAT slot offset"))?;
                let iat_rva = ft
                    .checked_add(iat_offset_bytes)
                    .ok_or(PeError::ArithmeticOverflow("IAT slot RVA"))?;

                let symbol = if (val & (1u64 << 63)) != 0 {
                    ImportSymbol::ByOrdinal((val & 0xFFFF) as u16)
                } else {
                    let hint_name_rva = u32::try_from(val & 0x7FFF_FFFF_FFFF_FFFF).map_err(
                        |_| PeError::InvalidDirectory {
                            directory: "import",
                            detail: "IMAGE_IMPORT_BY_NAME RVA exceeds 32-bit range",
                        },
                    )?;
                    let hn_hdr = self.rva_slice(bytes, hint_name_rva, 2, "IMAGE_IMPORT_BY_NAME")?;
                    let hint = read_u16(hn_hdr, 0, "IMAGE_IMPORT_BY_NAME.Hint")?;
                    let sym_name_rva = hint_name_rva
                        .checked_add(2)
                        .ok_or(PeError::ArithmeticOverflow("IMAGE_IMPORT_BY_NAME.Name RVA"))?;
                    let sym_name = self.rva_cstring(bytes, sym_name_rva, "import symbol name")?;
                    ImportSymbol::ByName {
                        hint,
                        name: sym_name,
                    }
                };
                thunks.push(ImportThunk { iat_rva, symbol });
            }
            if !thunk_terminated {
                return Err(PeError::InvalidDirectory {
                    directory: "import",
                    detail: "unterminated import thunk array or exceeds safety limit",
                });
            }

            modules.push(ImportModule {
                dll_name,
                original_first_thunk: oft,
                first_thunk: ft,
                thunks,
            });
        }
        if !terminated {
            return Err(PeError::InvalidDirectory {
                directory: "import",
                detail: "unterminated import descriptor table or exceeds safety limit",
            });
        }
        Ok(modules)
    }

    pub(crate) fn parse_exports(&self, bytes: &[u8]) -> Result<Vec<ExportEntry>, PeError> {
        let dir = self.data_directories[DIR_EXPORT];
        if !dir.is_present() {
            return Ok(Vec::new());
        }
        let exp_hdr = self.rva_slice(bytes, dir.rva, 40, "export directory header")?;
        let ordinal_base = read_u32(exp_hdr, 16, "Export.Base")?;
        let num_functions = read_u32(exp_hdr, 20, "Export.NumberOfFunctions")? as usize;
        let num_names = read_u32(exp_hdr, 24, "Export.NumberOfNames")? as usize;
        let funcs_rva = read_u32(exp_hdr, 28, "Export.AddressOfFunctions")?;
        let names_rva = read_u32(exp_hdr, 32, "Export.AddressOfNames")?;
        let ords_rva = read_u32(exp_hdr, 36, "Export.AddressOfNameOrdinals")?;

        if num_functions > MAX_EXPORTS || num_names > MAX_EXPORTS {
            return Err(PeError::InvalidDirectory {
                directory: "export",
                detail: "export table count exceeds safety limit",
            });
        }
        if num_functions == 0 {
            return Ok(Vec::new());
        }

        let funcs_len = num_functions
            .checked_mul(4)
            .ok_or(PeError::ArithmeticOverflow("export AddressOfFunctions"))?;
        let funcs_slice = self.rva_slice(bytes, funcs_rva, funcs_len, "export functions")?;

        let mut names_by_index: Vec<Vec<String>> = vec![Vec::new(); num_functions];
        if num_names > 0 {
            let names_len = num_names
                .checked_mul(4)
                .ok_or(PeError::ArithmeticOverflow("export AddressOfNames"))?;
            let ords_len = num_names
                .checked_mul(2)
                .ok_or(PeError::ArithmeticOverflow("export AddressOfNameOrdinals"))?;
            let names_slice = self.rva_slice(bytes, names_rva, names_len, "export names")?;
            let ords_slice = self.rva_slice(bytes, ords_rva, ords_len, "export name ordinals")?;

            for i in 0..num_names {
                let name_rva = read_u32(names_slice, i * 4, "export name RVA")?;
                let func_idx = usize::from(read_u16(ords_slice, i * 2, "export name ordinal")?);
                if func_idx >= num_functions {
                    return Err(PeError::InvalidDirectory {
                        directory: "export",
                        detail: "name ordinal index out of range",
                    });
                }
                let sym = self.rva_cstring(bytes, name_rva, "export symbol name")?;
                names_by_index[func_idx].push(sym);
            }
        }

        let dir_end = dir
            .rva
            .checked_add(dir.size)
            .ok_or(PeError::ArithmeticOverflow("export directory end"))?;
        let mut entries = Vec::with_capacity(num_functions.max(num_names));
        for (i, aliases) in names_by_index.into_iter().enumerate() {
            let rva = read_u32(funcs_slice, i * 4, "export function RVA")?;
            if rva == 0 && aliases.is_empty() {
                continue;
            }
            let forwarder = if rva >= dir.rva && rva < dir_end {
                Some(self.rva_cstring(bytes, rva, "export forwarder")?)
            } else {
                if rva != 0 && rva >= self.size_of_image {
                    return Err(PeError::InvalidDirectory {
                        directory: "export",
                        detail: "export function RVA exceeds SizeOfImage",
                    });
                }
                None
            };
            let ordinal = ordinal_base
                .checked_add(i as u32)
                .ok_or(PeError::ArithmeticOverflow("export ordinal"))?;
            if aliases.is_empty() {
                entries.push(ExportEntry {
                    ordinal,
                    name: None,
                    rva,
                    forwarder,
                });
            } else {
                for alias in aliases {
                    entries.push(ExportEntry {
                        ordinal,
                        name: Some(alias),
                        rva,
                        forwarder: forwarder.clone(),
                    });
                }
            }
        }
        Ok(entries)
    }

    pub(crate) fn parse_tls(&self, bytes: &[u8]) -> Result<Option<TlsDirectory>, PeError> {
        let dir = self.data_directories[DIR_TLS];
        if !dir.is_present() {
            return Ok(None);
        }
        let tls_bytes = self.rva_slice(bytes, dir.rva, 40, "TLS directory")?;
        let raw_data_start_va = read_u64(tls_bytes, 0, "Tls.StartAddressOfRawData")?;
        let raw_data_end_va = read_u64(tls_bytes, 8, "Tls.EndAddressOfRawData")?;
        let address_of_index_va = read_u64(tls_bytes, 16, "Tls.AddressOfIndex")?;
        let address_of_callbacks_va = read_u64(tls_bytes, 24, "Tls.AddressOfCallBacks")?;
        let size_of_zero_fill = read_u32(tls_bytes, 32, "Tls.SizeOfZeroFill")?;
        let characteristics = read_u32(tls_bytes, 36, "Tls.Characteristics")?;

        let img_end_va = self
            .image_base
            .checked_add(u64::from(self.size_of_image))
            .ok_or(PeError::ArithmeticOverflow("image_base + SizeOfImage"))?;

        if raw_data_end_va < raw_data_start_va {
            return Err(PeError::InvalidDirectory {
                directory: "TLS",
                detail: "EndAddressOfRawData precedes StartAddressOfRawData",
            });
        }
        if (raw_data_start_va != 0 || raw_data_end_va != 0)
            && (raw_data_start_va < self.image_base || raw_data_end_va > img_end_va)
        {
            return Err(PeError::InvalidDirectory {
                directory: "TLS",
                detail: "raw TLS template VA range falls outside image bounds",
            });
        }
        if address_of_index_va != 0 {
            let idx_end = address_of_index_va
                .checked_add(4)
                .ok_or(PeError::ArithmeticOverflow("TLS index VA end"))?;
            if address_of_index_va < self.image_base || idx_end > img_end_va {
                return Err(PeError::InvalidDirectory {
                    directory: "TLS",
                    detail: "AddressOfIndex VA falls outside image bounds",
                });
            }
        }

        let mut callback_vas = Vec::new();
        if address_of_callbacks_va != 0 {
            let cb_rva = self
                .va_to_rva(address_of_callbacks_va)
                .ok_or(PeError::InvalidDirectory {
                    directory: "TLS",
                    detail: "AddressOfCallBacks VA outside image bounds",
                })?;
            let (cb_off, cb_avail) =
                self.rva_raw_span(cb_rva, bytes.len())
                    .ok_or(PeError::UnmappedRva {
                        context: "TLS callbacks array",
                        rva: cb_rva,
                    })?;
            let cb_end_limit = checked_add(cb_off, cb_avail, "TLS callbacks section end")?;

            let mut terminated = false;
            for i in 0..MAX_TLS_CALLBACKS {
                let rel = i
                    .checked_mul(8)
                    .ok_or(PeError::ArithmeticOverflow("TLS callback entry offset"))?;
                let off = checked_add(cb_off, rel, "TLS callback entry")?;
                let entry_end = checked_add(off, 8, "TLS callback entry end")?;
                if entry_end > cb_end_limit {
                    return Err(PeError::Truncated {
                        context: "TLS callback VA",
                        offset: off,
                    });
                }
                let cb_va = read_u64(bytes, off, "TLS callback VA")?;
                if cb_va == 0 {
                    terminated = true;
                    break;
                }
                if self.va_to_rva(cb_va).is_none() {
                    return Err(PeError::InvalidDirectory {
                        directory: "TLS",
                        detail: "TLS callback VA falls outside image bounds",
                    });
                }
                callback_vas.push(cb_va);
            }
            if !terminated {
                return Err(PeError::InvalidDirectory {
                    directory: "TLS",
                    detail: "unterminated TLS callback array or exceeds safety limit",
                });
            }
        }

        Ok(Some(TlsDirectory {
            raw_data_start_va,
            raw_data_end_va,
            address_of_index_va,
            address_of_callbacks_va,
            size_of_zero_fill,
            characteristics,
            callback_vas,
        }))
    }

    pub(crate) fn parse_exceptions(&self, bytes: &[u8]) -> Result<Vec<RuntimeFunction>, PeError> {
        let dir = self.data_directories[DIR_EXCEPTION];
        if !dir.is_present() {
            return Ok(Vec::new());
        }
        if !(dir.size as usize).is_multiple_of(12) {
            return Err(PeError::InvalidDirectory {
                directory: "exception (.pdata)",
                detail: "directory size is not a multiple of 12-byte RUNTIME_FUNCTION",
            });
        }
        let table = self.rva_slice(bytes, dir.rva, dir.size as usize, "exception (.pdata)")?;
        let count = table.len() / 12;
        let mut funcs = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * 12;
            let begin_rva = read_u32(table, off, "RuntimeFunction.BeginAddress")?;
            let end_rva = read_u32(table, off + 4, "RuntimeFunction.EndAddress")?;
            let unwind_info_rva = read_u32(table, off + 8, "RuntimeFunction.UnwindInfoAddress")?;
            if end_rva < begin_rva {
                return Err(PeError::InvalidDirectory {
                    directory: "exception (.pdata)",
                    detail: "RuntimeFunction EndAddress precedes BeginAddress",
                });
            }
            funcs.push(RuntimeFunction {
                begin_rva,
                end_rva,
                unwind_info_rva,
            });
        }
        Ok(funcs)
    }

    /// Converts a preferred image VA inside `[image_base, image_base + size_of_image)` to an RVA.
    #[inline]
    pub(crate) fn va_to_rva(&self, va: u64) -> Option<u32> {
        let delta = va.checked_sub(self.image_base)?;
        let rva = u32::try_from(delta).ok()?;
        (rva < self.size_of_image).then_some(rva)
    }

    /// Reads a NUL-terminated ASCII C-string strictly within its containing header/section span.
    fn rva_cstring(
        &self,
        bytes: &[u8],
        rva: u32,
        context: &'static str,
    ) -> Result<String, PeError> {
        let (offset, avail) = self
            .rva_raw_span(rva, bytes.len())
            .ok_or(PeError::UnmappedRva { context, rva })?;
        let limit = avail.min(MAX_CSTRING_LEN);
        let end = checked_add(offset, limit, context)?;
        let window = bytes
            .get(offset..end)
            .ok_or(PeError::Truncated { context, offset })?;
        let nul_pos = window
            .iter()
            .position(|&b| b == 0)
            .ok_or(PeError::InvalidCString { context, offset })?;
        Ok(String::from_utf8_lossy(&window[..nul_pos]).into_owned())
    }
}

#[inline]
pub(crate) fn checked_add(a: usize, b: usize, context: &'static str) -> Result<usize, PeError> {
    a.checked_add(b).ok_or(PeError::ArithmeticOverflow(context))
}

#[inline]
pub(crate) fn read_u16(bytes: &[u8], offset: usize, context: &'static str) -> Result<u16, PeError> {
    let end = checked_add(offset, 2, context)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(PeError::Truncated { context, offset })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
pub(crate) fn read_u32(bytes: &[u8], offset: usize, context: &'static str) -> Result<u32, PeError> {
    let end = checked_add(offset, 4, context)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(PeError::Truncated { context, offset })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub(crate) fn read_u64(bytes: &[u8], offset: usize, context: &'static str) -> Result<u64, PeError> {
    let end = checked_add(offset, 8, context)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(PeError::Truncated { context, offset })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

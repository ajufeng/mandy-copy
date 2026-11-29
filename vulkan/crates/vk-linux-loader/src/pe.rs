//! Pure-Rust PE32+ (x86-64) binary parser.
//!
//! Portable across Linux and Windows, uses **zero `unsafe`**, and enforces strict checked
//! arithmetic and bounds validation on every header, section, relocation block, import/export
//! table, TLS directory, and `.pdata` exception table.

use crate::error::PeError;
use crate::pe_dirs::{checked_add, read_u16, read_u32, read_u64};

/// DOS header magic (`"MZ"` in little-endian).
pub const DOS_MAGIC: u16 = 0x5A4D;
/// NT PE signature (`"PE\0\0"` in little-endian).
pub const PE_SIGNATURE: u32 = 0x0000_4550;
/// COFF machine constant for x86-64 (`IMAGE_FILE_MACHINE_AMD64`).
pub const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
/// Optional Header magic for 64-bit PE32+ images.
pub const PE32_PLUS_OPTIONAL_MAGIC: u16 = 0x020B;

/// Number of standard PE data directory entries.
pub const IMAGE_NUMBEROF_DIRECTORY_ENTRIES: usize = 16;

/// Data directory index 0: Export Table.
pub const DIR_EXPORT: usize = 0;
/// Data directory index 1: Import Table.
pub const DIR_IMPORT: usize = 1;
/// Data directory index 3: Exception Table (`.pdata`).
pub const DIR_EXCEPTION: usize = 3;
/// Data directory index 5: Base Relocation Table (`.reloc`).
pub const DIR_BASERELOC: usize = 5;
/// Data directory index 9: TLS Table.
pub const DIR_TLS: usize = 9;

/// Section contains executable code.
pub const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
/// Section contains initialized data.
pub const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
/// Section contains uninitialized data.
pub const IMAGE_SCN_CNT_UNINITIALIZED_DATA: u32 = 0x0000_0080;
/// Section can be executed as code.
pub const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
/// Section can be read.
pub const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
/// Section can be written to.
pub const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

/// Base relocation skipped (padding).
pub const IMAGE_REL_BASED_ABSOLUTE: u16 = 0;
/// Base relocation adds low 32 bits of delta to a 32-bit field.
pub const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
/// Base relocation adds 64-bit delta to a 64-bit field.
pub const IMAGE_REL_BASED_DIR64: u16 = 10;

/// PE32+ Data Directory entry (`IMAGE_DATA_DIRECTORY`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DataDirectory {
    /// Relative Virtual Address of the table (`0` if absent).
    pub rva: u32,
    /// Size of the table in bytes (`0` if absent).
    pub size: u32,
}

impl DataDirectory {
    /// Returns `true` if this directory is present (both `rva` and `size` are non-zero).
    #[inline]
    pub const fn is_present(self) -> bool {
        self.rva != 0 && self.size != 0
    }
}

/// Parsed PE32+ Section Header (`IMAGE_SECTION_HEADER`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionHeader {
    /// UTF-8 section name trimmed at the first NUL byte.
    pub name: String,
    /// Raw 8-byte COFF section name field.
    pub raw_name: [u8; 8],
    /// Size of the section in memory (`Misc.VirtualSize`).
    pub virtual_size: u32,
    /// RVA of the section in memory (`VirtualAddress`).
    pub virtual_address: u32,
    /// Size of initialized data on disk (`SizeOfRawData`).
    pub raw_size: u32,
    /// File offset of raw data (`PointerToRawData`).
    pub raw_offset: u32,
    /// COFF section characteristic flags (`IMAGE_SCN_*`).
    pub characteristics: u32,
}

impl SectionHeader {
    /// Returns `true` if `IMAGE_SCN_MEM_READ` is set.
    #[inline]
    pub const fn is_readable(&self) -> bool {
        (self.characteristics & IMAGE_SCN_MEM_READ) != 0
    }

    /// Returns `true` if `IMAGE_SCN_MEM_WRITE` is set.
    #[inline]
    pub const fn is_writable(&self) -> bool {
        (self.characteristics & IMAGE_SCN_MEM_WRITE) != 0
    }

    /// Returns `true` if `IMAGE_SCN_MEM_EXECUTE` is set.
    #[inline]
    pub const fn is_executable(&self) -> bool {
        (self.characteristics & IMAGE_SCN_MEM_EXECUTE) != 0
    }

    /// Returns `true` if both `WRITE` and `EXECUTE` are set (W^X violation).
    #[inline]
    pub const fn is_rwx(&self) -> bool {
        self.is_writable() && self.is_executable()
    }

    /// Effective mapped span in memory (`max(virtual_size, raw_size)`).
    #[inline]
    pub const fn mapped_size(&self) -> u32 {
        if self.virtual_size >= self.raw_size {
            self.virtual_size
        } else {
            self.raw_size
        }
    }

    /// Number of raw bytes backed on disk that belong inside this section's virtual span.
    #[inline]
    pub const fn raw_copy_size(&self) -> u32 {
        if self.virtual_size > 0 && self.virtual_size < self.raw_size {
            self.virtual_size
        } else {
            self.raw_size
        }
    }
}

/// Kind of PE32+ base relocation entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocationKind {
    /// `IMAGE_REL_BASED_ABSOLUTE` (`0`) — padding no-op.
    Absolute,
    /// `IMAGE_REL_BASED_HIGHLOW` (`3`) — 32-bit relocation.
    HighLow,
    /// `IMAGE_REL_BASED_DIR64` (`10`) — 64-bit relocation.
    Dir64,
    /// Any other relocation type code.
    Unknown(u16),
}

impl RelocationKind {
    pub(crate) const fn from_raw(raw: u16) -> Self {
        match raw {
            IMAGE_REL_BASED_ABSOLUTE => Self::Absolute,
            IMAGE_REL_BASED_HIGHLOW => Self::HighLow,
            IMAGE_REL_BASED_DIR64 => Self::Dir64,
            other => Self::Unknown(other),
        }
    }
}

/// Single parsed base relocation entry from directory 5 (`.reloc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseRelocation {
    /// Target RVA within the mapped image.
    pub rva: u32,
    /// Relocation type.
    pub kind: RelocationKind,
}

/// Symbol identity in an import lookup entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportSymbol {
    /// Imported by name (`IMAGE_IMPORT_BY_NAME`).
    ByName {
        /// Hint ordinal into the target export table.
        hint: u16,
        /// Exported ASCII symbol name.
        name: String,
    },
    /// Imported strictly by 16-bit ordinal (`bit 63 == 1`).
    ByOrdinal(u16),
}

/// Single resolved import slot belonging to an [`ImportModule`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportThunk {
    /// RVA of the 8-byte IAT entry to patch (`FirstThunk + index * 8`).
    pub iat_rva: u32,
    /// Symbol to resolve.
    pub symbol: ImportSymbol,
}

/// Parsed import descriptor (`IMAGE_IMPORT_DESCRIPTOR`) and its thunk list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportModule {
    /// Imported DLL name (e.g. `"kernelbase.dll"`).
    pub dll_name: String,
    /// RVA of the Import Lookup Table (`OriginalFirstThunk`, `0` if absent).
    pub original_first_thunk: u32,
    /// RVA of the Import Address Table (`FirstThunk`).
    pub first_thunk: u32,
    /// Individual imported symbols and their target IAT RVAs.
    pub thunks: Vec<ImportThunk>,
}

/// Parsed export directory entry (directory 0).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportEntry {
    /// 1-based biased ordinal (`ordinal_base + index`).
    pub ordinal: u32,
    /// Optional exported ASCII symbol name (`None` for ordinal-only exports).
    pub name: Option<String>,
    /// Exported target RVA (or forwarder string RVA if `forwarder` is `Some`).
    pub rva: u32,
    /// Optional forwarder string (`"DLL.Symbol"`) when `rva` falls inside the export directory.
    pub forwarder: Option<String>,
}

/// Parsed 64-bit TLS directory (`IMAGE_TLS_DIRECTORY64`, directory 9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsDirectory {
    /// Preferred VA of the start of the `.tls` template data.
    pub raw_data_start_va: u64,
    /// Preferred VA of the end (exclusive) of the `.tls` template data.
    pub raw_data_end_va: u64,
    /// Preferred VA of the 32-bit TLS index variable (`_tls_index`).
    pub address_of_index_va: u64,
    /// Preferred VA of the NUL-terminated array of `PIMAGE_TLS_CALLBACK` pointers.
    pub address_of_callbacks_va: u64,
    /// Number of zero-initialized bytes appended after the raw TLS template.
    pub size_of_zero_fill: u32,
    /// TLS alignment/characteristics flags.
    pub characteristics: u32,
    /// Parsed preferred VAs of each TLS callback (excluding the terminating `0`), all validated
    /// inside `[image_base, image_base + size_of_image)`.
    pub callback_vas: Vec<u64>,
}

/// Parsed x86-64 `.pdata` exception table entry (`RUNTIME_FUNCTION`, directory 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeFunction {
    /// Start RVA of the function.
    pub begin_rva: u32,
    /// End RVA (exclusive) of the function.
    pub end_rva: u32,
    /// RVA of the corresponding `UNWIND_INFO` structure.
    pub unwind_info_rva: u32,
}

/// Fully parsed, validated PE32+ (AMD64) executable/DLL image metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeImage {
    /// COFF machine (`IMAGE_FILE_MACHINE_AMD64 = 0x8664`).
    pub machine: u16,
    /// COFF file characteristics.
    pub characteristics: u16,
    /// Entry point RVA (`AddressOfEntryPoint`).
    pub entry_point_rva: u32,
    /// Preferred 64-bit load base (`ImageBase`).
    pub image_base: u64,
    /// In-memory section alignment (`SectionAlignment`).
    pub section_alignment: u32,
    /// On-disk file alignment (`FileAlignment`).
    pub file_alignment: u32,
    /// Total virtual size of the mapped image (`SizeOfImage`).
    pub size_of_image: u32,
    /// Size of all headers on disk (`SizeOfHeaders`).
    pub size_of_headers: u32,
    /// Target Windows subsystem (`Subsystem`).
    pub subsystem: u16,
    /// DLL characteristics (`DllCharacteristics`).
    pub dll_characteristics: u16,
    /// Standard 16 PE32+ data directories.
    pub data_directories: [DataDirectory; IMAGE_NUMBEROF_DIRECTORY_ENTRIES],
    /// Parsed section headers in file order.
    pub sections: Vec<SectionHeader>,
    /// Parsed base relocations (directory 5).
    pub relocations: Vec<BaseRelocation>,
    /// Parsed import descriptors and thunks (directory 1).
    pub imports: Vec<ImportModule>,
    /// Parsed export entries (directory 0).
    pub exports: Vec<ExportEntry>,
    /// Optional parsed TLS directory (directory 9).
    pub tls: Option<TlsDirectory>,
    /// Parsed `.pdata` exception table entries (directory 3).
    pub exception_functions: Vec<RuntimeFunction>,
}

impl PeImage {
    /// Parses and validates a PE32+ (x86-64) image from raw bytes with strict checked arithmetic.
    pub fn parse(bytes: &[u8]) -> Result<Self, PeError> {
        if bytes.len() < 0x40 {
            return Err(PeError::Truncated {
                context: "DOS header",
                offset: 0,
            });
        }
        let dos_magic = read_u16(bytes, 0, "DOS magic")?;
        if dos_magic != DOS_MAGIC {
            return Err(PeError::InvalidDosMagic(dos_magic));
        }

        let pe_off = read_u32(bytes, 0x3C, "e_lfanew")? as usize;
        let pe_sig = read_u32(bytes, pe_off, "PE signature")?;
        if pe_sig != PE_SIGNATURE {
            return Err(PeError::InvalidPeSignature(pe_sig));
        }

        let coff_off = checked_add(pe_off, 4, "COFF header offset")?;
        let machine = read_u16(bytes, coff_off, "COFF Machine")?;
        if machine != IMAGE_FILE_MACHINE_AMD64 {
            return Err(PeError::UnsupportedMachine(machine));
        }
        let num_sections = read_u16(
            bytes,
            checked_add(coff_off, 2, "NumberOfSections")?,
            "NumberOfSections",
        )?;
        let size_of_optional = read_u16(
            bytes,
            checked_add(coff_off, 16, "SizeOfOptionalHeader")?,
            "SizeOfOptionalHeader",
        )?;
        let characteristics = read_u16(
            bytes,
            checked_add(coff_off, 18, "Characteristics")?,
            "Characteristics",
        )?;

        if size_of_optional < 0x70 {
            return Err(PeError::OptionalHeaderTooSmall(size_of_optional));
        }

        let opt_off = checked_add(coff_off, 20, "OptionalHeader offset")?;
        let opt_end = checked_add(opt_off, usize::from(size_of_optional), "OptionalHeader end")?;
        if opt_end > bytes.len() {
            return Err(PeError::Truncated {
                context: "Optional Header",
                offset: opt_off,
            });
        }

        let opt_magic = read_u16(bytes, opt_off, "OptionalHeader Magic")?;
        if opt_magic != PE32_PLUS_OPTIONAL_MAGIC {
            return Err(PeError::UnsupportedOptionalMagic(opt_magic));
        }

        let entry_point_rva = read_u32(bytes, opt_off + 0x10, "AddressOfEntryPoint")?;
        let image_base = read_u64(bytes, opt_off + 0x18, "ImageBase")?;
        let section_alignment = read_u32(bytes, opt_off + 0x20, "SectionAlignment")?;
        let file_alignment = read_u32(bytes, opt_off + 0x24, "FileAlignment")?;
        let size_of_image = read_u32(bytes, opt_off + 0x38, "SizeOfImage")?;
        let size_of_headers = read_u32(bytes, opt_off + 0x3C, "SizeOfHeaders")?;
        let subsystem = read_u16(bytes, opt_off + 0x44, "Subsystem")?;
        let dll_characteristics = read_u16(bytes, opt_off + 0x46, "DllCharacteristics")?;
        let num_rva_and_sizes = read_u32(bytes, opt_off + 0x6C, "NumberOfRvaAndSizes")?;

        if size_of_image == 0 {
            return Err(PeError::InvalidHeader("SizeOfImage must be non-zero"));
        }
        if section_alignment == 0 || !section_alignment.is_power_of_two() {
            return Err(PeError::InvalidHeader(
                "SectionAlignment must be a non-zero power of two",
            ));
        }
        if file_alignment == 0 || !file_alignment.is_power_of_two() {
            return Err(PeError::InvalidHeader(
                "FileAlignment must be a non-zero power of two",
            ));
        }
        if size_of_headers > size_of_image {
            return Err(PeError::InvalidHeader("SizeOfHeaders exceeds SizeOfImage"));
        }

        let dir_count = usize::min(
            num_rva_and_sizes as usize,
            IMAGE_NUMBEROF_DIRECTORY_ENTRIES,
        );
        let dirs_byte_len = dir_count
            .checked_mul(8)
            .ok_or(PeError::ArithmeticOverflow("data directory table size"))?;
        let dirs_end = checked_add(0x70, dirs_byte_len, "data directory table end")?;
        if dirs_end > usize::from(size_of_optional) {
            return Err(PeError::InvalidHeader(
                "NumberOfRvaAndSizes exceeds SizeOfOptionalHeader",
            ));
        }

        let mut data_directories = [DataDirectory::default(); IMAGE_NUMBEROF_DIRECTORY_ENTRIES];
        for (i, dir) in data_directories.iter_mut().enumerate().take(dir_count) {
            let entry_off = opt_off + 0x70 + i * 8;
            dir.rva = read_u32(bytes, entry_off, "DataDirectory.VirtualAddress")?;
            dir.size = read_u32(bytes, entry_off + 4, "DataDirectory.Size")?;
        }

        let sections_bytes = usize::from(num_sections)
            .checked_mul(40)
            .ok_or(PeError::ArithmeticOverflow("section table size"))?;
        let sections_end = checked_add(opt_end, sections_bytes, "section table end")?;
        if sections_end > bytes.len() {
            return Err(PeError::Truncated {
                context: "section table",
                offset: opt_end,
            });
        }

        let mut sections = Vec::with_capacity(usize::from(num_sections));
        let mut virtual_spans: Vec<(u32, u32, String)> = Vec::with_capacity(usize::from(num_sections));
        for i in 0..usize::from(num_sections) {
            let off = opt_end + i * 40;
            let raw_name: [u8; 8] = bytes
                .get(off..off + 8)
                .ok_or(PeError::Truncated {
                    context: "section name",
                    offset: off,
                })?
                .try_into()
                .map_err(|_| PeError::Truncated {
                    context: "section name",
                    offset: off,
                })?;
            let name_len = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            let name = String::from_utf8_lossy(&raw_name[..name_len]).into_owned();
            let virtual_size = read_u32(bytes, off + 8, "Section.VirtualSize")?;
            let virtual_address = read_u32(bytes, off + 12, "Section.VirtualAddress")?;
            let raw_size = read_u32(bytes, off + 16, "Section.SizeOfRawData")?;
            let raw_offset = read_u32(bytes, off + 20, "Section.PointerToRawData")?;
            let sec_chars = read_u32(bytes, off + 36, "Section.Characteristics")?;

            let mapped_span = virtual_size.max(raw_size);
            if mapped_span > 0 && virtual_address < size_of_headers {
                return Err(PeError::SectionOutOfBounds {
                    name,
                    detail: "section virtual address overlaps PE headers",
                });
            }
            let va_end = virtual_address.checked_add(mapped_span).ok_or_else(|| {
                PeError::SectionOutOfBounds {
                    name: name.clone(),
                    detail: "virtual address + span overflow",
                }
            })?;
            if va_end > size_of_image {
                return Err(PeError::SectionOutOfBounds {
                    name,
                    detail: "virtual span exceeds SizeOfImage",
                });
            }
            if raw_size > 0 {
                let raw_end = (raw_offset as usize)
                    .checked_add(raw_size as usize)
                    .ok_or_else(|| PeError::SectionOutOfBounds {
                        name: name.clone(),
                        detail: "raw offset + size overflow",
                    })?;
                if raw_end > bytes.len() {
                    return Err(PeError::SectionOutOfBounds {
                        name,
                        detail: "raw data exceeds file length",
                    });
                }
            }

            if mapped_span > 0 {
                virtual_spans.push((virtual_address, va_end, name.clone()));
            }
            sections.push(SectionHeader {
                name,
                raw_name,
                virtual_size,
                virtual_address,
                raw_size,
                raw_offset,
                characteristics: sec_chars,
            });
        }

        // Reject pairwise overlapping virtual section ranges.
        virtual_spans.sort_unstable_by_key(|(start, end, _)| (*start, *end));
        for pair in virtual_spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(PeError::SectionOutOfBounds {
                    name: pair[1].2.clone(),
                    detail: "section virtual range overlaps another section",
                });
            }
        }

        let mut image = Self {
            machine,
            characteristics,
            entry_point_rva,
            image_base,
            section_alignment,
            file_alignment,
            size_of_image,
            size_of_headers,
            subsystem,
            dll_characteristics,
            data_directories,
            sections,
            relocations: Vec::new(),
            imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            exception_functions: Vec::new(),
        };

        image.relocations = image.parse_relocations(bytes)?;
        image.imports = image.parse_imports(bytes)?;
        image.exports = image.parse_exports(bytes)?;
        image.tls = image.parse_tls(bytes)?;
        image.exception_functions = image.parse_exceptions(bytes)?;

        Ok(image)
    }

    /// Maps `rva` to `(file_offset, max_contiguous_bytes)` strictly bounded by the single
    /// containing PE header region or section's raw data (and `file_len`).
    pub(crate) fn rva_raw_span(&self, rva: u32, file_len: usize) -> Option<(usize, usize)> {
        if rva < self.size_of_headers {
            let start = rva as usize;
            let hdr_end = (self.size_of_headers as usize).min(file_len);
            if start < hdr_end {
                return Some((start, hdr_end - start));
            }
            return None;
        }
        for sec in &self.sections {
            if rva >= sec.virtual_address {
                let delta = rva - sec.virtual_address;
                let raw_limit = sec.raw_copy_size();
                if delta < raw_limit {
                    let start = (sec.raw_offset as usize).checked_add(delta as usize)?;
                    let sec_end = (sec.raw_offset as usize)
                        .checked_add(raw_limit as usize)?
                        .min(file_len);
                    if start < sec_end {
                        return Some((start, sec_end - start));
                    }
                }
            }
        }
        None
    }

    /// Converts an RVA to a file byte offset within `bytes`, returning `None` if unmapped.
    pub fn rva_to_file_offset(&self, rva: u32, file_len: usize) -> Option<usize> {
        self.rva_raw_span(rva, file_len).map(|(off, _)| off)
    }

    /// Returns a contiguous file slice corresponding to `[rva, rva + len)` strictly inside one
    /// containing header or section's raw bounds and within `size_of_image`.
    pub(crate) fn rva_slice<'a>(
        &self,
        bytes: &'a [u8],
        rva: u32,
        len: usize,
        context: &'static str,
    ) -> Result<&'a [u8], PeError> {
        let len_u32 = u32::try_from(len).map_err(|_| PeError::ArithmeticOverflow(context))?;
        let rva_end = rva
            .checked_add(len_u32)
            .ok_or(PeError::ArithmeticOverflow(context))?;
        if rva_end > self.size_of_image {
            return Err(PeError::UnmappedRva { context, rva });
        }
        let (start, avail) = self
            .rva_raw_span(rva, bytes.len())
            .ok_or(PeError::UnmappedRva { context, rva })?;
        if len > avail {
            return Err(PeError::Truncated {
                context,
                offset: start,
            });
        }
        let end = checked_add(start, len, context)?;
        bytes.get(start..end).ok_or(PeError::Truncated {
            context,
            offset: start,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::SyntheticPeBuilder;

    #[test]
    fn rejects_truncated_and_bad_magic_images() {
        assert!(matches!(PeImage::parse(&[]), Err(PeError::Truncated { .. })));
        assert!(matches!(
            PeImage::parse(&[0u8; 0x3F]),
            Err(PeError::Truncated { .. })
        ));

        let mut bad_dos = vec![0u8; 0x200];
        bad_dos[0..2].copy_from_slice(b"NO");
        assert!(matches!(
            PeImage::parse(&bad_dos),
            Err(PeError::InvalidDosMagic(_))
        ));

        let mut bad_pe = vec![0u8; 0x200];
        bad_pe[0..2].copy_from_slice(b"MZ");
        bad_pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        bad_pe[0x80..0x84].copy_from_slice(b"BAD!");
        assert!(matches!(
            PeImage::parse(&bad_pe),
            Err(PeError::InvalidPeSignature(_))
        ));
    }

    #[test]
    fn rejects_32bit_pe32_and_non_amd64_machine() {
        let mut buf = vec![0u8; 0x200];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        buf[0x84..0x86].copy_from_slice(&0x014Cu16.to_le_bytes());
        assert!(matches!(
            PeImage::parse(&buf),
            Err(PeError::UnsupportedMachine(0x014C))
        ));

        buf[0x84..0x86].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        buf[0x84 + 16..0x84 + 18].copy_from_slice(&0xF0u16.to_le_bytes());
        buf[0x84 + 20..0x84 + 22].copy_from_slice(&0x010Bu16.to_le_bytes());
        assert!(matches!(
            PeImage::parse(&buf),
            Err(PeError::UnsupportedOptionalMagic(0x010B))
        ));
    }

    #[test]
    fn rejects_overlapping_and_header_overlapping_sections() {
        let mut b = SyntheticPeBuilder::new();
        b.add_rodata("blob", 8, &[1u8; 16]);
        let mut bytes = b.build().bytes;
        // Section headers start at 0x80 + 4 + 20 + 0xF0 = 0x188.
        let sec0 = 0x80 + 4 + 20 + 0xF0;
        let sec1 = sec0 + 40;

        // Overlap sec1 onto sec0's virtual address (0x1000).
        let mut overlap = bytes.clone();
        overlap[sec1 + 12..sec1 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        assert!(matches!(
            PeImage::parse(&overlap),
            Err(PeError::SectionOutOfBounds { .. })
        ));

        // Overlap sec0 onto PE headers (VirtualAddress = 0x100 < SizeOfHeaders 0x400).
        bytes[sec0 + 12..sec0 + 16].copy_from_slice(&0x100u32.to_le_bytes());
        assert!(matches!(
            PeImage::parse(&bytes),
            Err(PeError::SectionOutOfBounds { .. })
        ));
    }

    #[test]
    fn rejects_malformed_reloc_block_size_less_than_8() {
        let mut b = SyntheticPeBuilder::new();
        b.add_rodata("m", 8, &0u64.to_le_bytes());
        let plan = b.plan_layout();
        b.add_relocated_data_ptr("p", plan.rodata_rvas["m"]);
        let mut built = b.build();
        let pe = PeImage::parse(&built.bytes).unwrap();
        let reloc_dir = pe.data_directories[DIR_BASERELOC];
        let reloc_off = pe.rva_to_file_offset(reloc_dir.rva, built.bytes.len()).unwrap();
        // Corrupt BlockSize to 4 (< 8) to verify zero infinite loop and clean error.
        built.bytes[reloc_off + 4..reloc_off + 8].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            PeImage::parse(&built.bytes),
            Err(PeError::InvalidRelocationBlock { .. })
        ));
    }
}

//! Clean-room synthetic PE32+ (x86-64) image builder for unit & integration tests.
//!
//! Constructs valid minimal x86-64 PE32+ byte images strictly in memory (DOS + NT64 + `.text` +
//! `.rdata` with IAT/ILT/exports + optional `.data` + `.reloc` + optional `.pdata`) with zero
//! external binaries or game assets.

use rustc_hash::FxHashMap;

use crate::pe::{
    DIR_BASERELOC, DIR_EXCEPTION, DIR_EXPORT, DIR_IMPORT, DIR_TLS, DOS_MAGIC,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_REL_BASED_DIR64, IMAGE_SCN_CNT_CODE,
    IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_READ,
    IMAGE_SCN_MEM_WRITE, PE_SIGNATURE, PE32_PLUS_OPTIONAL_MAGIC, RuntimeFunction,
};

const SECTION_ALIGNMENT: u32 = 0x1000;
const FILE_ALIGNMENT: u32 = 0x200;
const HEADER_SIZE: u32 = 0x400;

/// Result of [`SyntheticPeBuilder::build`], providing both the raw PE32+ bytes and exact RVAs
/// of every section, IAT slot, and embedded data symbol.
#[derive(Clone, Debug)]
pub struct BuiltPe {
    /// Complete PE32+ binary image bytes.
    pub bytes: Vec<u8>,
    /// Preferred `ImageBase` encoded in the Optional Header.
    pub image_base: u64,
    /// RVA of `.text`.
    pub text_rva: u32,
    /// RVA of `.rdata`.
    pub rdata_rva: u32,
    /// RVA of `.data` (`0` if absent).
    pub data_rva: u32,
    /// RVA of `_tls_index` inside `.data` (`0` if no TLS directory was configured).
    pub tls_index_rva: u32,
    /// Exact IAT slot RVAs keyed by `(dll_name, symbol_name)`.
    pub iat_rvas: FxHashMap<(String, String), u32>,
    /// Exact `.rdata` RVAs for named read-only blobs.
    pub rodata_rvas: FxHashMap<String, u32>,
    /// Exact `.data` RVAs for named read-write blobs.
    pub data_rvas: FxHashMap<String, u32>,
}

/// Planned layout computed before `.text` machine code is emitted so callers can assemble
/// exact RIP-relative references to IAT slots and `.rdata`/`.data` blobs.
#[derive(Clone, Debug)]
pub struct PeLayoutPlan {
    /// Preferred `ImageBase`.
    pub image_base: u64,
    /// RVA of `.text` (always `0x1000`).
    pub text_rva: u32,
    /// RVA of `.rdata`.
    pub rdata_rva: u32,
    /// RVA of `.data` (`0` if empty).
    pub data_rva: u32,
    /// RVA of `_tls_index` inside `.data` (`0` if no TLS directory was configured).
    pub tls_index_rva: u32,
    /// Exact IAT slot RVAs keyed by `(dll_name, symbol_name)`.
    pub iat_rvas: FxHashMap<(String, String), u32>,
    /// Exact `.rdata` RVAs for named read-only blobs.
    pub rodata_rvas: FxHashMap<String, u32>,
    /// Exact `.data` RVAs for named read-write blobs.
    pub data_rvas: FxHashMap<String, u32>,
}

#[derive(Clone, Debug)]
struct PlannedImportModule {
    dll: String,
    symbols: Vec<String>,
}

#[derive(Clone, Debug)]
struct NamedBlob {
    label: String,
    align: usize,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct PlannedExport {
    name: String,
    rva: u32,
    forwarder: Option<String>,
}

struct RdataImage {
    bytes: Vec<u8>,
    iat_rvas: FxHashMap<(String, String), u32>,
    rodata_rvas: FxHashMap<String, u32>,
    dirs: [(u32, u32); 16],
}

#[derive(Clone, Debug)]
struct RawSectionSpec {
    name: [u8; 8],
    rva: u32,
    characteristics: u32,
    data: Vec<u8>,
}

/// Clean-room builder for minimal valid x86-64 PE32+ images.
#[derive(Clone, Debug)]
pub struct SyntheticPeBuilder {
    image_base: u64,
    text_reserved_pages: u32,
    text_bytes: Vec<u8>,
    entry_offset_in_text: u32,
    text_rwx: bool,
    imports: Vec<PlannedImportModule>,
    rodata_blobs: Vec<NamedBlob>,
    data_blobs: Vec<NamedBlob>,
    dir64_reloc_rvas: Vec<u32>,
    exports: Vec<PlannedExport>,
    exception_functions: Vec<RuntimeFunction>,
    tls_template: Option<Vec<u8>>,
    tls_callback_rvas: Vec<u32>,
}

impl Default for SyntheticPeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SyntheticPeBuilder {
    /// Creates a new builder with default preferred `ImageBase = 0x0000_0001_4000_0000`
    /// and a 1-page (4 KiB) `.text` reservation.
    pub fn new() -> Self {
        Self {
            image_base: 0x0000_0001_4000_0000,
            text_reserved_pages: 1,
            text_bytes: vec![0x31, 0xC0, 0xC3], // xor eax, eax; ret
            entry_offset_in_text: 0,
            text_rwx: false,
            imports: Vec::new(),
            rodata_blobs: Vec::new(),
            data_blobs: Vec::new(),
            dir64_reloc_rvas: Vec::new(),
            exports: Vec::new(),
            exception_functions: Vec::new(),
            tls_template: None,
            tls_callback_rvas: Vec::new(),
        }
    }

    /// Sets the preferred 64-bit `ImageBase`.
    pub fn image_base(mut self, base: u64) -> Self {
        self.image_base = base;
        self
    }

    /// Reserves `pages` 4 KiB pages for `.text` (default `1`).
    pub fn text_pages(mut self, pages: u32) -> Self {
        self.text_reserved_pages = pages.max(1);
        self
    }

    /// Marks `.text` as `RWX` (exclusively for testing W^X rejection in the loader).
    pub fn with_rwx_text(mut self, rwx: bool) -> Self {
        self.text_rwx = rwx;
        self
    }

    /// Adds an imported symbol `(dll, symbol)` to the PE's Import Directory / IAT / ILT.
    pub fn add_import(&mut self, dll: &str, symbol: &str) -> &mut Self {
        if let Some(m) = self
            .imports
            .iter_mut()
            .find(|m| m.dll.eq_ignore_ascii_case(dll))
        {
            if !m.symbols.iter().any(|s| s == symbol) {
                m.symbols.push(symbol.to_string());
            }
        } else {
            self.imports.push(PlannedImportModule {
                dll: dll.to_string(),
                symbols: vec![symbol.to_string()],
            });
        }
        self
    }

    /// Appends a named read-only blob to `.rdata` with power-of-two `align` bytes.
    pub fn add_rodata(&mut self, label: &str, align: usize, bytes: &[u8]) -> &mut Self {
        assert!(
            align.is_power_of_two(),
            "SyntheticPeBuilder::add_rodata requires power-of-two alignment, got {align}"
        );
        self.rodata_blobs.push(NamedBlob {
            label: label.to_string(),
            align,
            bytes: bytes.to_vec(),
        });
        self
    }

    /// Appends a named read-write blob to `.data` with power-of-two `align` bytes.
    pub fn add_data(&mut self, label: &str, align: usize, bytes: &[u8]) -> &mut Self {
        assert!(
            align.is_power_of_two(),
            "SyntheticPeBuilder::add_data requires power-of-two alignment, got {align}"
        );
        self.data_blobs.push(NamedBlob {
            label: label.to_string(),
            align,
            bytes: bytes.to_vec(),
        });
        self
    }

    /// Appends an 8-byte pointer inside `.data` initialized to `image_base + target_rva` and
    /// registers a `DIR64` relocation entry for it automatically.
    pub fn add_relocated_data_ptr(&mut self, label: &str, target_rva: u32) -> u32 {
        let plan = self.plan_layout();
        let data_base = if plan.data_rva != 0 {
            plan.data_rva
        } else {
            let rdata = self.build_rdata_image(plan.rdata_rva);
            plan.rdata_rva + align_up_u32(rdata.bytes.len().max(1) as u32, SECTION_ALIGNMENT)
        };
        let mut cur = 0usize;
        for b in &self.data_blobs {
            cur = align_up_usize(cur, b.align);
            cur += b.bytes.len();
        }
        cur = align_up_usize(cur, 8);
        let ptr_rva = data_base + cur as u32;
        let preferred_va = self.image_base.wrapping_add(u64::from(target_rva));
        self.add_data(label, 8, &preferred_va.to_le_bytes());
        self.dir64_reloc_rvas.push(ptr_rva);
        ptr_rva
    }

    /// Registers a `DIR64` base relocation targeting `rva`.
    pub fn add_dir64_reloc(&mut self, rva: u32) -> &mut Self {
        self.dir64_reloc_rvas.push(rva);
        self
    }

    /// Adds a named export pointing to `rva`.
    pub fn add_export(&mut self, name: &str, rva: u32) -> &mut Self {
        self.exports.push(PlannedExport {
            name: name.to_string(),
            rva,
            forwarder: None,
        });
        self
    }

    /// Adds a forwarded export (`name` -> `"target_dll.Symbol"`).
    pub fn add_forwarded_export(&mut self, name: &str, forwarder: &str) -> &mut Self {
        self.exports.push(PlannedExport {
            name: name.to_string(),
            rva: 0,
            forwarder: Some(forwarder.to_string()),
        });
        self
    }

    /// Adds a `.pdata` `RUNTIME_FUNCTION` entry.
    pub fn add_exception_function(&mut self, func: RuntimeFunction) -> &mut Self {
        self.exception_functions.push(func);
        self
    }

    /// Adds a TLS template and optional TLS callback RVAs (within `.text`).
    pub fn set_tls(&mut self, template: &[u8], callback_rvas: &[u32]) -> &mut Self {
        self.tls_template = Some(template.to_vec());
        self.tls_callback_rvas = callback_rvas.to_vec();
        self
    }

    /// Sets the `.text` machine code bytes and entry point offset within `.text`.
    pub fn set_text(&mut self, code: Vec<u8>, entry_offset: u32) -> &mut Self {
        self.text_bytes = code;
        self.entry_offset_in_text = entry_offset;
        self
    }

    /// Computes exact section, IAT, `.rdata`, and `.data` RVAs before emitting `.text`.
    pub fn plan_layout(&self) -> PeLayoutPlan {
        let text_rva = SECTION_ALIGNMENT;
        let rdata_rva = text_rva + self.text_reserved_pages * SECTION_ALIGNMENT;
        let rdata = self.build_rdata_image(rdata_rva);
        let rdata_span = align_up_u32(rdata.bytes.len().max(1) as u32, SECTION_ALIGNMENT);

        let mut data_rvas = FxHashMap::default();
        let mut tls_index_rva = 0u32;
        let data_rva = if !self.data_blobs.is_empty() || self.tls_template.is_some() {
            let base = rdata_rva + rdata_span;
            let mut cur = 0usize;
            for blob in &self.data_blobs {
                cur = align_up_usize(cur, blob.align);
                data_rvas.insert(blob.label.clone(), base + cur as u32);
                cur += blob.bytes.len();
            }
            if self.tls_template.is_some() {
                cur = align_up_usize(cur, 8);
                tls_index_rva = base + cur as u32;
            }
            base
        } else {
            0
        };

        PeLayoutPlan {
            image_base: self.image_base,
            text_rva,
            rdata_rva,
            data_rva,
            tls_index_rva,
            iat_rvas: rdata.iat_rvas,
            rodata_rvas: rdata.rodata_rvas,
            data_rvas,
        }
    }

    /// Serializes the complete PE32+ image bytes.
    pub fn build(&self) -> BuiltPe {
        let text_rva = SECTION_ALIGNMENT;
        let text_limit = (self.text_reserved_pages * SECTION_ALIGNMENT) as usize;
        assert!(
            self.text_bytes.len() <= text_limit,
            "SyntheticPeBuilder: .text exceeds reserved text_pages"
        );
        let rdata_rva = text_rva + self.text_reserved_pages * SECTION_ALIGNMENT;
        let RdataImage {
            bytes: mut rdata_bytes,
            iat_rvas,
            rodata_rvas,
            mut dirs,
        } = self.build_rdata_image(rdata_rva);
        let rdata_span = align_up_u32(rdata_bytes.len().max(1) as u32, SECTION_ALIGNMENT);

        let mut sections = Vec::new();
        let mut text_chars = IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ;
        if self.text_rwx {
            text_chars |= IMAGE_SCN_MEM_WRITE;
        }
        sections.push(RawSectionSpec {
            name: *b".text\0\0\0",
            rva: text_rva,
            characteristics: text_chars,
            data: self.text_bytes.clone(),
        });

        let mut next_rva = rdata_rva + rdata_span;
        let mut data_rvas = FxHashMap::default();
        let mut data_rva = 0u32;
        let mut relocs = self.dir64_reloc_rvas.clone();

        // Build optional `.data` (also holds `_tls_index` when TLS is configured).
        let mut data_bytes = Vec::new();
        let mut tls_index_rva = 0u32;
        if !self.data_blobs.is_empty() || self.tls_template.is_some() {
            data_rva = next_rva;
            for blob in &self.data_blobs {
                pad_vec(&mut data_bytes, blob.align);
                data_rvas.insert(blob.label.clone(), data_rva + data_bytes.len() as u32);
                data_bytes.extend_from_slice(&blob.bytes);
            }
            if let Some(ref tls_tpl) = self.tls_template {
                pad_vec(&mut data_bytes, 8);
                tls_index_rva = data_rva + data_bytes.len() as u32;
                data_bytes.extend_from_slice(&0u32.to_le_bytes());

                pad_vec(&mut rdata_bytes, 8);
                let tpl_start_rva = rdata_rva + rdata_bytes.len() as u32;
                rdata_bytes.extend_from_slice(tls_tpl);
                let tpl_end_rva = rdata_rva + rdata_bytes.len() as u32;

                pad_vec(&mut rdata_bytes, 8);
                let cb_array_rva = rdata_rva + rdata_bytes.len() as u32;
                for &cb_rva in &self.tls_callback_rvas {
                    let entry_rva = rdata_rva + rdata_bytes.len() as u32;
                    let cb_va = self.image_base.wrapping_add(u64::from(cb_rva));
                    rdata_bytes.extend_from_slice(&cb_va.to_le_bytes());
                    relocs.push(entry_rva);
                }
                rdata_bytes.extend_from_slice(&0u64.to_le_bytes());

                pad_vec(&mut rdata_bytes, 8);
                let tls_dir_rva = rdata_rva + rdata_bytes.len() as u32;
                let mut emit_va = |buf: &mut Vec<u8>, target_rva: u32| {
                    let field_rva = rdata_rva + buf.len() as u32;
                    buf.extend_from_slice(
                        &self.image_base.wrapping_add(u64::from(target_rva)).to_le_bytes(),
                    );
                    relocs.push(field_rva);
                };
                emit_va(&mut rdata_bytes, tpl_start_rva);
                emit_va(&mut rdata_bytes, tpl_end_rva);
                emit_va(&mut rdata_bytes, tls_index_rva);
                emit_va(&mut rdata_bytes, cb_array_rva);
                rdata_bytes.extend_from_slice(&0u32.to_le_bytes()); // SizeOfZeroFill
                rdata_bytes.extend_from_slice(&0u32.to_le_bytes()); // Characteristics
                dirs[DIR_TLS] = (tls_dir_rva, 40);
            }
            let data_span = align_up_u32(data_bytes.len().max(1) as u32, SECTION_ALIGNMENT);
            // Recompute next_rva if rdata grew due to TLS metadata.
            let final_rdata_span =
                align_up_u32(rdata_bytes.len().max(1) as u32, SECTION_ALIGNMENT);
            assert_eq!(
                final_rdata_span, rdata_span,
                "SyntheticPeBuilder: TLS metadata overflowed planned .rdata page"
            );
            next_rva = data_rva + data_span;
        }

        sections.push(RawSectionSpec {
            name: *b".rdata\0\0",
            rva: rdata_rva,
            characteristics: IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
            data: rdata_bytes,
        });

        if data_rva != 0 {
            sections.push(RawSectionSpec {
                name: *b".data\0\0\0",
                rva: data_rva,
                characteristics: IMAGE_SCN_CNT_INITIALIZED_DATA
                    | IMAGE_SCN_MEM_READ
                    | IMAGE_SCN_MEM_WRITE,
                data: data_bytes,
            });
        }

        if !self.exception_functions.is_empty() {
            let pdata_rva = next_rva;
            let mut pdata = Vec::with_capacity(self.exception_functions.len() * 12);
            for f in &self.exception_functions {
                pdata.extend_from_slice(&f.begin_rva.to_le_bytes());
                pdata.extend_from_slice(&f.end_rva.to_le_bytes());
                pdata.extend_from_slice(&f.unwind_info_rva.to_le_bytes());
            }
            dirs[DIR_EXCEPTION] = (pdata_rva, pdata.len() as u32);
            let span = align_up_u32(pdata.len().max(1) as u32, SECTION_ALIGNMENT);
            sections.push(RawSectionSpec {
                name: *b".pdata\0\0",
                rva: pdata_rva,
                characteristics: IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
                data: pdata,
            });
            next_rva += span;
        }

        if !relocs.is_empty() {
            let reloc_rva = next_rva;
            let reloc_bytes = encode_dir64_relocs(&mut relocs);
            dirs[DIR_BASERELOC] = (reloc_rva, reloc_bytes.len() as u32);
            let span = align_up_u32(reloc_bytes.len().max(1) as u32, SECTION_ALIGNMENT);
            sections.push(RawSectionSpec {
                name: *b".reloc\0\0",
                rva: reloc_rva,
                characteristics: IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
                data: reloc_bytes,
            });
            next_rva += span;
        }

        let size_of_image = next_rva;
        let bytes = serialize_pe(
            self.image_base,
            text_rva + self.entry_offset_in_text,
            size_of_image,
            &dirs,
            &sections,
        );

        BuiltPe {
            bytes,
            image_base: self.image_base,
            text_rva,
            rdata_rva,
            data_rva,
            tls_index_rva,
            iat_rvas,
            rodata_rvas,
            data_rvas,
        }
    }

    fn build_rdata_image(&self, rdata_rva: u32) -> RdataImage {
        let mut buf = Vec::new();
        let mut iat_rvas = FxHashMap::default();
        let mut rodata_rvas = FxHashMap::default();
        let mut dirs = [(0u32, 0u32); 16];

        // 1. Named read-only blobs first (stable RVAs).
        for blob in &self.rodata_blobs {
            pad_vec(&mut buf, blob.align);
            rodata_rvas.insert(blob.label.clone(), rdata_rva + buf.len() as u32);
            buf.extend_from_slice(&blob.bytes);
        }

        // 2. Import directory (descriptors + DLL strings + hint/name + ILT + IAT).
        if !self.imports.is_empty() {
            pad_vec(&mut buf, 8);
            let mut dll_name_rvas = Vec::with_capacity(self.imports.len());
            let mut sym_name_rvas: Vec<Vec<u32>> = Vec::with_capacity(self.imports.len());

            for m in &self.imports {
                let dll_rva = rdata_rva + buf.len() as u32;
                buf.extend_from_slice(m.dll.as_bytes());
                buf.push(0);
                dll_name_rvas.push(dll_rva);

                let mut s_rvas = Vec::with_capacity(m.symbols.len());
                for sym in &m.symbols {
                    pad_vec(&mut buf, 2);
                    let hn_rva = rdata_rva + buf.len() as u32;
                    buf.extend_from_slice(&0u16.to_le_bytes()); // hint = 0
                    buf.extend_from_slice(sym.as_bytes());
                    buf.push(0);
                    s_rvas.push(hn_rva);
                }
                sym_name_rvas.push(s_rvas);
            }

            let mut ilt_rvas = Vec::with_capacity(self.imports.len());
            let mut ft_rvas = Vec::with_capacity(self.imports.len());
            for (m_idx, m) in self.imports.iter().enumerate() {
                pad_vec(&mut buf, 8);
                let ilt_rva = rdata_rva + buf.len() as u32;
                for &hn_rva in &sym_name_rvas[m_idx] {
                    buf.extend_from_slice(&u64::from(hn_rva).to_le_bytes());
                }
                buf.extend_from_slice(&0u64.to_le_bytes());
                ilt_rvas.push(ilt_rva);

                pad_vec(&mut buf, 8);
                let ft_rva = rdata_rva + buf.len() as u32;
                for (s_idx, sym) in m.symbols.iter().enumerate() {
                    let slot_rva = rdata_rva + buf.len() as u32;
                    iat_rvas.insert((m.dll.clone(), sym.clone()), slot_rva);
                    buf.extend_from_slice(&u64::from(sym_name_rvas[m_idx][s_idx]).to_le_bytes());
                }
                buf.extend_from_slice(&0u64.to_le_bytes());
                ft_rvas.push(ft_rva);
            }

            pad_vec(&mut buf, 4);
            let import_dir_rva = rdata_rva + buf.len() as u32;
            for i in 0..self.imports.len() {
                buf.extend_from_slice(&ilt_rvas[i].to_le_bytes()); // OriginalFirstThunk
                buf.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
                buf.extend_from_slice(&0u32.to_le_bytes()); // ForwarderChain
                buf.extend_from_slice(&dll_name_rvas[i].to_le_bytes()); // Name
                buf.extend_from_slice(&ft_rvas[i].to_le_bytes()); // FirstThunk
            }
            // Null-terminating import descriptor (20 bytes).
            buf.extend_from_slice(&[0u8; 20]);
            let import_dir_size = (self.imports.len() as u32 + 1) * 20;
            dirs[DIR_IMPORT] = (import_dir_rva, import_dir_size);
        }

        // 3. Optional export directory.
        if !self.exports.is_empty() {
            pad_vec(&mut buf, 4);
            let exp_dir_start = buf.len();
            let exp_dir_rva = rdata_rva + exp_dir_start as u32;
            // Reserve 40-byte IMAGE_EXPORT_DIRECTORY header.
            buf.extend_from_slice(&[0u8; 40]);

            let dll_name_rva = rdata_rva + buf.len() as u32;
            buf.extend_from_slice(b"synthetic.dll\0");

            let mut name_rvas = Vec::with_capacity(self.exports.len());
            let mut fwd_rvas = Vec::with_capacity(self.exports.len());
            for exp in &self.exports {
                name_rvas.push(rdata_rva + buf.len() as u32);
                buf.extend_from_slice(exp.name.as_bytes());
                buf.push(0);
                if let Some(ref fwd) = exp.forwarder {
                    fwd_rvas.push(Some(rdata_rva + buf.len() as u32));
                    buf.extend_from_slice(fwd.as_bytes());
                    buf.push(0);
                } else {
                    fwd_rvas.push(None);
                }
            }

            pad_vec(&mut buf, 4);
            let funcs_rva = rdata_rva + buf.len() as u32;
            for (exp, fwd_rva) in self.exports.iter().zip(fwd_rvas) {
                buf.extend_from_slice(&fwd_rva.unwrap_or(exp.rva).to_le_bytes());
            }

            let names_tbl_rva = rdata_rva + buf.len() as u32;
            for &nrva in &name_rvas {
                buf.extend_from_slice(&nrva.to_le_bytes());
            }

            let ords_tbl_rva = rdata_rva + buf.len() as u32;
            for i in 0..self.exports.len() {
                buf.extend_from_slice(&(i as u16).to_le_bytes());
            }

            let count = self.exports.len() as u32;
            write_u32_at(&mut buf, exp_dir_start + 12, dll_name_rva);
            write_u32_at(&mut buf, exp_dir_start + 16, 1); // Base = 1
            write_u32_at(&mut buf, exp_dir_start + 20, count);
            write_u32_at(&mut buf, exp_dir_start + 24, count);
            write_u32_at(&mut buf, exp_dir_start + 28, funcs_rva);
            write_u32_at(&mut buf, exp_dir_start + 32, names_tbl_rva);
            write_u32_at(&mut buf, exp_dir_start + 36, ords_tbl_rva);

            dirs[DIR_EXPORT] = (exp_dir_rva, (buf.len() - exp_dir_start) as u32);
        }

        RdataImage {
            bytes: buf,
            iat_rvas,
            rodata_rvas,
            dirs,
        }
    }
}

fn encode_dir64_relocs(rvas: &mut [u32]) -> Vec<u8> {
    rvas.sort_unstable();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < rvas.len() {
        let page = rvas[i] & !0x0FFF;
        let start = i;
        while i < rvas.len() && (rvas[i] & !0x0FFF) == page {
            i += 1;
        }
        let mut entries: Vec<u16> = rvas[start..i]
            .iter()
            .map(|&rva| (IMAGE_REL_BASED_DIR64 << 12) | ((rva & 0x0FFF) as u16))
            .collect();
        if !entries.len().is_multiple_of(2) {
            entries.push(0); // IMAGE_REL_BASED_ABSOLUTE padding for 4-byte block alignment
        }
        let block_size = (8 + entries.len() * 2) as u32;
        out.extend_from_slice(&page.to_le_bytes());
        out.extend_from_slice(&block_size.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    out
}

fn serialize_pe(
    image_base: u64,
    entry_rva: u32,
    size_of_image: u32,
    dirs: &[(u32, u32); 16],
    sections: &[RawSectionSpec],
) -> Vec<u8> {
    let mut out = vec![0u8; HEADER_SIZE as usize];
    // DOS header
    out[0..2].copy_from_slice(&DOS_MAGIC.to_le_bytes());
    let pe_off = 0x80usize;
    write_u32_at(&mut out, 0x3C, pe_off as u32);

    // PE signature
    write_u32_at(&mut out, pe_off, PE_SIGNATURE);

    // COFF header (20 bytes)
    let coff = pe_off + 4;
    let opt_size = 0xF0u16; // 0x70 + 16 * 8
    write_u16_at(&mut out, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16_at(&mut out, coff + 2, sections.len() as u16);
    write_u16_at(&mut out, coff + 16, opt_size);
    write_u16_at(&mut out, coff + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // Optional Header PE32+ (240 bytes)
    let opt = coff + 20;
    write_u16_at(&mut out, opt, PE32_PLUS_OPTIONAL_MAGIC);
    write_u32_at(&mut out, opt + 0x10, entry_rva);
    write_u64_at(&mut out, opt + 0x18, image_base);
    write_u32_at(&mut out, opt + 0x20, SECTION_ALIGNMENT);
    write_u32_at(&mut out, opt + 0x24, FILE_ALIGNMENT);
    write_u16_at(&mut out, opt + 0x28, 6); // MajorOSVersion
    write_u16_at(&mut out, opt + 0x30, 6); // MajorSubsystemVersion
    write_u32_at(&mut out, opt + 0x38, size_of_image);
    write_u32_at(&mut out, opt + 0x3C, HEADER_SIZE);
    write_u16_at(&mut out, opt + 0x44, 3); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    write_u16_at(&mut out, opt + 0x46, 0x0160); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
    write_u32_at(&mut out, opt + 0x6C, 16); // NumberOfRvaAndSizes

    for (idx, &(rva, size)) in dirs.iter().enumerate() {
        write_u32_at(&mut out, opt + 0x70 + idx * 8, rva);
        write_u32_at(&mut out, opt + 0x70 + idx * 8 + 4, size);
    }

    // Section headers + raw payloads
    let sec_tbl = opt + usize::from(opt_size);
    let mut file_cursor = HEADER_SIZE;
    for (idx, sec) in sections.iter().enumerate() {
        let raw_size = align_up_u32(sec.data.len() as u32, FILE_ALIGNMENT);
        let raw_offset = if raw_size > 0 { file_cursor } else { 0 };
        let hdr = sec_tbl + idx * 40;
        out[hdr..hdr + 8].copy_from_slice(&sec.name);
        write_u32_at(&mut out, hdr + 8, sec.data.len() as u32);
        write_u32_at(&mut out, hdr + 12, sec.rva);
        write_u32_at(&mut out, hdr + 16, raw_size);
        write_u32_at(&mut out, hdr + 20, raw_offset);
        write_u32_at(&mut out, hdr + 36, sec.characteristics);

        if raw_size > 0 {
            let start = raw_offset as usize;
            let end = start + raw_size as usize;
            if out.len() < end {
                out.resize(end, 0);
            }
            out[start..start + sec.data.len()].copy_from_slice(&sec.data);
            file_cursor += raw_size;
        }
    }

    out
}

#[inline]
fn align_up_usize(val: usize, align: usize) -> usize {
    let mask = align - 1;
    (val + mask) & !mask
}

#[inline]
fn align_up_u32(val: u32, align: u32) -> u32 {
    let mask = align - 1;
    (val + mask) & !mask
}

#[inline]
fn pad_vec(buf: &mut Vec<u8>, align: usize) {
    let aligned = align_up_usize(buf.len(), align);
    buf.resize(aligned, 0);
}

#[inline]
fn write_u16_at(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_u32_at(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_u64_at(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pe::{ImportSymbol, PeImage, RelocationKind};

    #[test]
    fn builder_round_trips_through_pe_parser() {
        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernelbase.dll", "QueryPerformanceCounter");
        b.add_import("xmem.dll", "XMemAlloc");
        b.add_rodata("magic", 8, &0x1122_3344_5566_7788u64.to_le_bytes());
        let plan = b.plan_layout();
        let magic_rva = plan.rodata_rvas["magic"];
        let reloc_ptr_rva = b.add_relocated_data_ptr("ptr_to_magic", magic_rva);
        b.add_export("TestEntry", plan.text_rva);
        b.add_exception_function(RuntimeFunction {
            begin_rva: plan.text_rva,
            end_rva: plan.text_rva + 3,
            unwind_info_rva: plan.rdata_rva,
        });
        b.set_tls(&[1, 2, 3, 4], &[plan.text_rva]);

        let built = b.build();
        let pe = PeImage::parse(&built.bytes).expect("synthetic PE must parse cleanly");
        assert_eq!(pe.image_base, 0x0000_0001_4000_0000);
        assert_eq!(pe.entry_point_rva, 0x1000);
        assert_eq!(pe.imports.len(), 2);
        assert_eq!(pe.imports[0].dll_name, "kernelbase.dll");
        assert!(matches!(
            &pe.imports[0].thunks[0].symbol,
            ImportSymbol::ByName { name, .. } if name == "QueryPerformanceCounter"
        ));
        assert_eq!(pe.exports.len(), 1);
        assert_eq!(pe.exports[0].name.as_deref(), Some("TestEntry"));
        assert_eq!(pe.exception_functions.len(), 1);
        assert!(pe.relocations.iter().any(|r| r.rva == reloc_ptr_rva && r.kind == RelocationKind::Dir64));
        let tls = pe.tls.as_ref().expect("TLS directory must parse");
        assert_eq!(tls.callback_vas, vec![0x0000_0001_4000_1000]);
    }
}

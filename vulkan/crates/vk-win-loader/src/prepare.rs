//! Pure-Rust PE32+ image preparer for Windows `LoadLibraryExW` hosting.
//!
//! Converts any x86-64 PE32+ executable or sidecar DLL into a derived DLL copy that the Windows /
//! Wine loader maps with native W^X section protections, `.pdata` SEH unwind tables, `PEB.Ldr`
//! registration, and cross-thread static TLS — without running OS import resolution, TLS
//! callbacks, or `DllMain` until our hybrid resolver binds the IAT.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use vk_linux_loader::{
    DIR_BASERELOC, DIR_IMPORT, DIR_TLS, IMAGE_REL_BASED_DIR64, ImportModule, ImportSymbol,
    ImportThunk, PeImage,
};

use crate::error::WinLoaderError;

/// COFF `IMAGE_FILE_DLL` characteristic bit.
pub const IMAGE_FILE_DLL: u16 = 0x2000;
/// Optional-header `IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY` bit.
pub const IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY: u16 = 0x0080;
/// Data directory index 11: Bound Import Table.
pub const DIR_BOUND_IMPORT: usize = 11;
/// Data directory index 13: Delay-Load Import Table.
pub const DIR_DELAY_IMPORT: usize = 13;
/// Byte size of one `IMAGE_IMPORT_DESCRIPTOR`.
pub const IMPORT_DESCRIPTOR_SIZE: u32 = 20;
/// Byte size of one `ImgDelayDescr` (delay-load import descriptor).
pub const DELAY_IMPORT_DESCRIPTOR_SIZE: usize = 32;
/// Byte offset of `AddressOfIndex` in `IMAGE_TLS_DIRECTORY64`.
pub const TLS64_ADDRESS_OF_INDEX_OFFSET: usize = 16;
/// Byte offset of `AddressOfCallBacks` in `IMAGE_TLS_DIRECTORY64`.
pub const TLS64_ADDRESS_OF_CALLBACKS_OFFSET: usize = 24;

const MAX_DELAY_MODULES: usize = 1024;
const MAX_DELAY_THUNKS: usize = 65_536;
const MAX_CSTRING_LEN: usize = 512;

static NEXT_STAGING_SEQ: AtomicU64 = AtomicU64::new(1);

/// A prepared PE32+ image ready to be published to an out-of-repo cache directory and mapped with
/// `LoadLibraryExW`.
#[derive(Clone, Debug)]
pub struct PreparedPe {
    /// Parsed metadata from the **original** unpatched image (entry point, imports, exports, TLS
    /// callbacks, `.pdata`, characteristics).
    pub image: PeImage,
    /// Delay-load import descriptors (directory 13) parsed from the **original** image so we bind
    /// their `.didat` slots eagerly alongside standard imports.
    pub delay_imports: Vec<ImportModule>,
    /// Patched PE bytes to hand to `LoadLibraryExW`.
    pub bytes: Vec<u8>,
    /// BLAKE3 digest of the original unpatched PE bytes.
    pub original_hash: blake3::Hash,
    /// `true` iff the original PE had `IMAGE_FILE_DLL` set (i.e. a sidecar DLL, not an EXE).
    pub is_original_dll: bool,
}

impl PreparedPe {
    /// Stable cache filename derived from the BLAKE3 hash of the original PE bytes.
    pub fn cache_file_name(&self) -> String {
        format!("leonida-vk-pe-{}.dll", &self.original_hash.to_hex()[..16])
    }

    /// Total number of standard + delay-load import thunk slots in the original image.
    pub fn total_import_slots(&self) -> usize {
        self.image
            .imports
            .iter()
            .chain(self.delay_imports.iter())
            .map(|m| m.thunks.len())
            .sum()
    }
}

/// Prepares a PE32+ byte buffer for passive mapping by Windows/Wine `LoadLibraryExW`.
///
/// Exact header transformations applied to the derived copy:
/// 1. Set `IMAGE_FILE_DLL` and clear `AddressOfEntryPoint` so `LoadLibraryExW` runs zero guest
///    code on map.
/// 2. Clear `CheckSum` and `IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY`.
/// 3. Point `DIR_IMPORT` at its 20-byte null terminator (`Size = 20`) when imports exist, so
///    Windows 10/11 & Wine still allocate static TLS while skipping OS import loading.
/// 4. Clear `DIR_BOUND_IMPORT` and `DIR_DELAY_IMPORT` (we bind all standard + delay IAT slots
///    ourselves after mapping).
/// 5. Clear `IMAGE_TLS_DIRECTORY64::AddressOfCallBacks` and neutralize any
///    `IMAGE_REL_BASED_DIR64` base relocation targeting that field so Wine/ASLR rebasing never
///    turns `0` into `delta`.
pub fn prepare_pe(original: &[u8]) -> Result<PreparedPe, WinLoaderError> {
    let image = PeImage::parse(original)?;
    let delay_imports = parse_delay_imports(&image, original)?;
    let is_original_dll = (image.characteristics & IMAGE_FILE_DLL) != 0;
    let mut bytes = original.to_vec();

    let pe_off = read_u32(&bytes, 0x3C)? as usize;
    let coff_off = pe_off
        .checked_add(4)
        .ok_or(WinLoaderError::Prepare("COFF header offset overflow"))?;
    let opt_off = coff_off
        .checked_add(20)
        .ok_or(WinLoaderError::Prepare("optional header offset overflow"))?;
    let num_rva_and_sizes = read_u32(&bytes, opt_off + 0x6C)? as usize;

    // 1. Mark as DLL and zero AddressOfEntryPoint.
    write_u16(&mut bytes, coff_off + 18, image.characteristics | IMAGE_FILE_DLL)?;
    write_u32(&mut bytes, opt_off + 0x10, 0)?;

    // 2. Zero PE CheckSum and clear FORCE_INTEGRITY.
    write_u32(&mut bytes, opt_off + 0x40, 0)?;
    write_u16(
        &mut bytes,
        opt_off + 0x46,
        image.dll_characteristics & !IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY,
    )?;

    // 3. Point Import Directory at its 20-byte null terminator (preserving static TLS allocation).
    // Only activate when `DIR_IMPORT` is actually present (`rva != 0 && size != 0`, validated by
    // `PeImage::parse`); if `rva != 0 && size == 0`, clear both fields so an unvalidated RVA is
    // never exposed to the OS loader.
    if DIR_IMPORT < num_rva_and_sizes {
        let dir_off = opt_off
            .checked_add(0x70 + DIR_IMPORT * 8)
            .ok_or(WinLoaderError::Prepare("import directory offset overflow"))?;
        let import_dir = image.data_directories[DIR_IMPORT];
        if import_dir.is_present() {
            let term_rva = u32::try_from(image.imports.len())
                .ok()
                .and_then(|n| n.checked_mul(IMPORT_DESCRIPTOR_SIZE))
                .and_then(|delta| import_dir.rva.checked_add(delta))
                .ok_or(WinLoaderError::Prepare("import terminator RVA overflow"))?;
            write_u32(&mut bytes, dir_off, term_rva)?;
            write_u32(&mut bytes, dir_off + 4, IMPORT_DESCRIPTOR_SIZE)?;
        } else {
            write_slice(&mut bytes, dir_off, &[0u8; 8])?;
        }
    }

    // 4. Zero Bound Import and Delay-Load Import directories.
    for dir_idx in [DIR_BOUND_IMPORT, DIR_DELAY_IMPORT] {
        if dir_idx < num_rva_and_sizes {
            let dir_off = opt_off
                .checked_add(0x70 + dir_idx * 8)
                .ok_or(WinLoaderError::Prepare("data directory offset overflow"))?;
            write_slice(&mut bytes, dir_off, &[0u8; 8])?;
        }
    }

    // 5. Clear TLS.AddressOfCallBacks and ALWAYS neutralize any DIR64 base relocation targeting
    // that field whenever a TLS directory is present (even if `address_of_callbacks_va == 0`, so
    // a crafted PE with `0` + a DIR64 reloc cannot rebase into garbage `delta`).
    if image.tls.is_some() {
        let tls_dir = image.data_directories[DIR_TLS];
        let tls_file_off = image
            .rva_to_file_offset(tls_dir.rva, bytes.len())
            .ok_or(WinLoaderError::Prepare("TLS directory is not file-backed"))?;
        let cb_file_off = tls_file_off
            .checked_add(TLS64_ADDRESS_OF_CALLBACKS_OFFSET)
            .ok_or(WinLoaderError::Prepare("TLS callbacks file offset overflow"))?;
        write_u64(&mut bytes, cb_file_off, 0)?;

        let callbacks_field_rva = tls_dir
            .rva
            .checked_add(TLS64_ADDRESS_OF_CALLBACKS_OFFSET as u32)
            .ok_or(WinLoaderError::Prepare("TLS callbacks field RVA overflow"))?;
        neutralize_dir64_reloc(&mut bytes, &image, callbacks_field_rva)?;
    }

    Ok(PreparedPe {
        image,
        delay_imports,
        bytes,
        original_hash: blake3::hash(original),
        is_original_dll,
    })
}

/// Neutralizes every `IMAGE_REL_BASED_DIR64` relocation entry whose target RVA equals `target_rva`
/// by rewriting its 16-bit entry to `IMAGE_REL_BASED_ABSOLUTE` (`0`).
fn neutralize_dir64_reloc(
    bytes: &mut [u8],
    image: &PeImage,
    target_rva: u32,
) -> Result<(), WinLoaderError> {
    let reloc_dir = image.data_directories[DIR_BASERELOC];
    if !reloc_dir.is_present() {
        return Ok(());
    }
    let Some(start) = image.rva_to_file_offset(reloc_dir.rva, bytes.len()) else {
        return Ok(());
    };
    let end = start
        .checked_add(reloc_dir.size as usize)
        .filter(|&e| e <= bytes.len())
        .ok_or(WinLoaderError::Prepare("base relocation directory out of file bounds"))?;

    let mut cursor = start;
    while cursor + 8 <= end {
        let page_rva = read_u32(bytes, cursor)?;
        let block_size = read_u32(bytes, cursor + 4)? as usize;
        if block_size < 8 || cursor + block_size > end {
            break;
        }
        let mut entry_off = cursor + 8;
        let block_end = cursor + block_size;
        while entry_off + 2 <= block_end {
            let raw = read_u16(bytes, entry_off)?;
            let kind = raw >> 12;
            let offset = u32::from(raw & 0x0FFF);
            if kind == IMAGE_REL_BASED_DIR64
                && page_rva.checked_add(offset) == Some(target_rva)
            {
                write_u16(bytes, entry_off, 0)?;
            }
            entry_off += 2;
        }
        cursor = block_end;
    }
    Ok(())
}

/// Returns `(file_offset, section_raw_end)` for `rva` strictly within a single containing
/// section's raw bounds (or PE headers when `rva < size_of_headers`).
fn rva_raw_bounds(image: &PeImage, file_len: usize, rva: u32) -> Option<(usize, usize)> {
    if rva < image.size_of_headers {
        let start = rva as usize;
        let end = (image.size_of_headers as usize).min(file_len);
        return (start < end).then_some((start, end));
    }
    for sec in &image.sections {
        let raw_limit = sec.raw_copy_size();
        if rva >= sec.virtual_address {
            let delta = rva - sec.virtual_address;
            if delta < raw_limit {
                let start = (sec.raw_offset as usize).checked_add(delta as usize)?;
                let sec_end = (sec.raw_offset as usize)
                    .checked_add(raw_limit as usize)?
                    .min(file_len);
                if start < sec_end {
                    return Some((start, sec_end));
                }
            }
        }
    }
    None
}

/// Parses the optional Delay-Load Import Directory (directory 13) into [`ImportModule`] descriptors.
pub fn parse_delay_imports(
    image: &PeImage,
    bytes: &[u8],
) -> Result<Vec<ImportModule>, WinLoaderError> {
    let dir = image.data_directories[DIR_DELAY_IMPORT];
    if !dir.is_present() {
        return Ok(Vec::new());
    }
    let Some((start, sec_raw_end)) = rva_raw_bounds(image, bytes.len(), dir.rva) else {
        return Ok(Vec::new());
    };
    let desc_table_end = start
        .checked_add(dir.size as usize)
        .map_or(sec_raw_end, |e| e.min(sec_raw_end));
    let mut modules = Vec::new();
    for idx in 0..MAX_DELAY_MODULES {
        let Some(rel_off) = idx.checked_mul(DELAY_IMPORT_DESCRIPTOR_SIZE) else {
            break;
        };
        let Some(desc_off) = start.checked_add(rel_off) else {
            break;
        };
        let Some(desc_end) = desc_off.checked_add(DELAY_IMPORT_DESCRIPTOR_SIZE) else {
            break;
        };
        if desc_end > desc_table_end {
            break;
        }
        let attrs = read_u32(bytes, desc_off)?;
        let raw_name = read_u32(bytes, desc_off + 4)?;
        let raw_iat = read_u32(bytes, desc_off + 12)?;
        let raw_int = read_u32(bytes, desc_off + 16)?;
        if raw_name == 0 && raw_iat == 0 && raw_int == 0 {
            break;
        }
        // `attrs & 1 != 0` indicates RVA-based delay descriptors (standard for PE32+);
        // `attrs & 1 == 0` indicates legacy VA-based descriptors relative to `image_base`.
        let to_rva_u32 = |field: u32| -> Option<u32> {
            if (attrs & 1) != 0 {
                Some(field)
            } else {
                u64::from(field)
                    .checked_sub(image.image_base)
                    .and_then(|d| u32::try_from(d).ok())
            }
        };
        let to_rva_u64 = |field: u64| -> Option<u32> {
            if (attrs & 1) != 0 {
                u32::try_from(field).ok()
            } else {
                field
                    .checked_sub(image.image_base)
                    .and_then(|d| u32::try_from(d).ok())
            }
        };
        let (Some(name_rva), Some(iat_rva), Some(int_rva)) = (
            to_rva_u32(raw_name),
            to_rva_u32(raw_iat),
            to_rva_u32(raw_int),
        ) else {
            continue;
        };
        if name_rva == 0 || iat_rva == 0 {
            continue;
        }
        let Some(dll_name) = read_rva_cstring(image, bytes, name_rva) else {
            continue;
        };
        let lookup_rva = if int_rva != 0 { int_rva } else { iat_rva };
        let Some((lookup_off, lookup_end)) = rva_raw_bounds(image, bytes.len(), lookup_rva) else {
            continue;
        };

        let mut thunks = Vec::new();
        for t_idx in 0..MAX_DELAY_THUNKS {
            let Some(t_rel) = t_idx.checked_mul(8) else {
                break;
            };
            let Some(entry_off) = lookup_off.checked_add(t_rel) else {
                break;
            };
            let Some(entry_end) = entry_off.checked_add(8) else {
                break;
            };
            if entry_end > lookup_end {
                break;
            }
            let raw = read_u64(bytes, entry_off)?;
            if raw == 0 {
                break;
            }
            let slot_delta = u32::try_from(t_rel)
                .map_err(|_| WinLoaderError::Prepare("delay-import IAT slot RVA overflow"))?;
            let slot_rva = iat_rva
                .checked_add(slot_delta)
                .ok_or(WinLoaderError::Prepare("delay-import IAT slot RVA overflow"))?;
            let symbol = if (raw & (1u64 << 63)) != 0 {
                ImportSymbol::ByOrdinal((raw & 0xFFFF) as u16)
            } else {
                let Some(ibn_rva) = to_rva_u64(raw) else {
                    continue;
                };
                let Some((ibn_off, ibn_sec_end)) = rva_raw_bounds(image, bytes.len(), ibn_rva)
                else {
                    continue;
                };
                if ibn_off.checked_add(2).is_none_or(|e| e > ibn_sec_end) {
                    continue;
                }
                let hint = read_u16(bytes, ibn_off)?;
                let Some(name_rva) = ibn_rva.checked_add(2) else {
                    continue;
                };
                let Some(name) = read_rva_cstring(image, bytes, name_rva) else {
                    continue;
                };
                ImportSymbol::ByName { hint, name }
            };
            thunks.push(ImportThunk {
                iat_rva: slot_rva,
                symbol,
            });
        }
        modules.push(ImportModule {
            dll_name,
            original_first_thunk: int_rva,
            first_thunk: iat_rva,
            thunks,
        });
    }
    Ok(modules)
}

/// Returns the default out-of-repo cache directory for prepared PE copies
/// (`$LEONIDA_VK_PE_CACHE_DIR` or `%TEMP%\leonida-vk-pe-cache`).
pub fn default_cache_dir() -> PathBuf {
    if let Some(env_dir) = std::env::var_os("LEONIDA_VK_PE_CACHE_DIR")
        && !env_dir.is_empty()
    {
        return PathBuf::from(env_dir);
    }
    std::env::temp_dir().join("leonida-vk-pe-cache")
}

/// Lexically normalizes `.` and `..` path components without touching the filesystem.
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => {
                out.push(p.as_os_str());
            }
            Component::RootDir => {
                // On Windows, `PathBuf::push("\\")` after a `Prefix("Z:")` replaces the prefix
                // with a drive-relative root `\`. Append the separator directly so `Z:\` stays
                // rooted on its original drive.
                if out.as_os_str().is_empty() {
                    out.push(comp.as_os_str());
                } else {
                    let mut raw = out.into_os_string();
                    raw.push(comp.as_os_str());
                    out = PathBuf::from(raw);
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !matches!(
                    out.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

/// Canonicalizes the deepest existing ancestor of `path` and re-appends any non-existent
/// normalized tail components so symlinks into a repository are always resolved.
fn resolve_canonical_with_tail(abs: &Path) -> PathBuf {
    let norm = normalize_lexical(abs);
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut probe = norm.as_path();
    loop {
        if probe.exists() {
            if let Ok(canon) = std::fs::canonicalize(probe) {
                let mut resolved = canon;
                for seg in tail.into_iter().rev() {
                    resolved.push(seg);
                }
                return resolved;
            }
            break;
        }
        match (probe.file_name(), probe.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_os_string());
                probe = parent;
            }
            _ => break,
        }
    }
    norm
}

/// Rejects any cache directory located inside a git repository (including via symlinks or
/// non-existent `..` paths) so derived PE copies can never accidentally land inside the source tree.
pub fn ensure_outside_repo(dir: &Path) -> Result<(), WinLoaderError> {
    let abs = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|source| WinLoaderError::Io {
                context: "resolving current working directory",
                source,
            })?
            .join(dir)
    };
    let resolved = resolve_canonical_with_tail(&abs);
    let mut cur: Option<&Path> = Some(resolved.as_path());
    while let Some(ancestor) = cur {
        if ancestor.join(".git").exists() {
            return Err(WinLoaderError::CacheDirInsideRepo(resolved));
        }
        cur = ancestor.parent();
    }
    Ok(())
}

/// Atomically publishes `bytes` to `path` unless an identical copy already exists there.
///
/// Uses a process-and-sequence-unique sibling staging file so concurrent processes never corrupt
/// or truncate each other's cached DLLs, and removes the staging file on any write or rename error.
pub fn publish_if_changed(path: &Path, bytes: &[u8]) -> Result<(), WinLoaderError> {
    if let Ok(meta) = std::fs::metadata(path)
        && meta.len() == bytes.len() as u64
        && let Ok(existing) = std::fs::read(path)
        && existing == bytes
    {
        return Ok(());
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("prepared.dll");
    let seq = NEXT_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = path.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    if let Err(source) = std::fs::write(&staging, bytes) {
        let _ = std::fs::remove_file(&staging);
        return Err(WinLoaderError::Io {
            context: "writing prepared PE staging file",
            source,
        });
    }
    if let Err(err) = std::fs::rename(&staging, path) {
        let _ = std::fs::remove_file(&staging);
        // On Windows/Wine, if another process already mapped the identical destination DLL,
        // `rename` can fail with sharing violation; accept it if destination bytes already match.
        if std::fs::read(path).is_ok_and(|existing| existing == bytes) {
            return Ok(());
        }
        return Err(WinLoaderError::Io {
            context: "publishing prepared PE copy",
            source: err,
        });
    }
    Ok(())
}

fn read_rva_cstring(image: &PeImage, bytes: &[u8], rva: u32) -> Option<String> {
    let (off, sec_end) = rva_raw_bounds(image, bytes.len(), rva)?;
    let limit = off
        .checked_add(MAX_CSTRING_LEN)
        .map_or(sec_end, |l| l.min(sec_end));
    let slice = bytes.get(off..limit)?;
    let nul = slice.iter().position(|&b| b == 0)?;
    Some(String::from_utf8_lossy(&slice[..nul]).into_owned())
}

fn read_u16(bytes: &[u8], off: usize) -> Result<u16, WinLoaderError> {
    let end = off
        .checked_add(2)
        .ok_or(WinLoaderError::Prepare("u16 read offset overflow"))?;
    let s: [u8; 2] = bytes
        .get(off..end)
        .ok_or(WinLoaderError::Prepare("u16 read outside file"))?
        .try_into()
        .map_err(|_| WinLoaderError::Prepare("u16 read outside file"))?;
    Ok(u16::from_le_bytes(s))
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32, WinLoaderError> {
    let end = off
        .checked_add(4)
        .ok_or(WinLoaderError::Prepare("u32 read offset overflow"))?;
    let s: [u8; 4] = bytes
        .get(off..end)
        .ok_or(WinLoaderError::Prepare("u32 read outside file"))?
        .try_into()
        .map_err(|_| WinLoaderError::Prepare("u32 read outside file"))?;
    Ok(u32::from_le_bytes(s))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64, WinLoaderError> {
    let end = off
        .checked_add(8)
        .ok_or(WinLoaderError::Prepare("u64 read offset overflow"))?;
    let s: [u8; 8] = bytes
        .get(off..end)
        .ok_or(WinLoaderError::Prepare("u64 read outside file"))?
        .try_into()
        .map_err(|_| WinLoaderError::Prepare("u64 read outside file"))?;
    Ok(u64::from_le_bytes(s))
}

fn write_u16(bytes: &mut [u8], off: usize, v: u16) -> Result<(), WinLoaderError> {
    write_slice(bytes, off, &v.to_le_bytes())
}

fn write_u32(bytes: &mut [u8], off: usize, v: u32) -> Result<(), WinLoaderError> {
    write_slice(bytes, off, &v.to_le_bytes())
}

fn write_u64(bytes: &mut [u8], off: usize, v: u64) -> Result<(), WinLoaderError> {
    write_slice(bytes, off, &v.to_le_bytes())
}

fn write_slice(bytes: &mut [u8], off: usize, src: &[u8]) -> Result<(), WinLoaderError> {
    let end = off
        .checked_add(src.len())
        .ok_or(WinLoaderError::Prepare("header field offset overflow"))?;
    bytes
        .get_mut(off..end)
        .ok_or(WinLoaderError::Prepare("header field outside file"))?
        .copy_from_slice(src);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_linux_loader::{RelocationKind, SyntheticPeBuilder};

    #[test]
    fn prepare_pe_patches_synthetic_exe_with_imports_and_tls() {
        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetCurrentThreadId");
        b.add_import("xmem.dll", "XMemAlloc");
        let plan = b.plan_layout();
        // Minimal `ret` entry point and TLS callback.
        b.set_text(vec![0xC3, 0xC3], 0);
        b.set_tls(&[0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0], &[plan.text_rva + 1]);
        let built = b.build();

        let prepared = prepare_pe(&built.bytes).expect("prepare_pe should succeed");
        assert!(!prepared.is_original_dll);
        assert_eq!(prepared.image.imports.len(), 2);
        assert_eq!(prepared.total_import_slots(), 2);
        assert!(prepared.image.entry_point_rva != 0);
        assert!(prepared.image.tls.as_ref().is_some_and(|t| t.callback_vas.len() == 1));

        let patched = PeImage::parse(&prepared.bytes).expect("patched copy must remain valid PE32+");
        assert_ne!(patched.characteristics & IMAGE_FILE_DLL, 0);
        assert_eq!(patched.entry_point_rva, 0);
        assert_eq!(
            patched.dll_characteristics & IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY,
            0
        );
        assert!(patched.imports.is_empty(), "OS import list must be empty");
        // Import directory must still point to the 20-byte null terminator for static TLS.
        assert_eq!(patched.data_directories[DIR_IMPORT].size, IMPORT_DESCRIPTOR_SIZE);
        assert_ne!(patched.data_directories[DIR_IMPORT].rva, 0);
        // TLS callbacks must be cleared AND have no DIR64 relocation targeting AddressOfCallBacks.
        let tls = patched.tls.as_ref().expect("TLS directory preserved");
        assert_eq!(tls.address_of_callbacks_va, 0);
        let cb_field_rva = patched.data_directories[DIR_TLS].rva
            + TLS64_ADDRESS_OF_CALLBACKS_OFFSET as u32;
        assert!(
            patched
                .relocations
                .iter()
                .all(|r| !(r.kind == RelocationKind::Dir64 && r.rva == cb_field_rva)),
            "DIR64 relocation on TLS.AddressOfCallBacks must be neutralized"
        );
        // Same byte size & section count as original.
        assert_eq!(prepared.bytes.len(), built.bytes.len());
        assert_eq!(patched.sections.len(), prepared.image.sections.len());
        assert!(prepared.cache_file_name().starts_with("leonida-vk-pe-"));
        assert!(prepared.cache_file_name().ends_with(".dll"));
    }

    #[test]
    fn publish_if_changed_is_idempotent_and_cleans_staging() {
        let dir = std::env::temp_dir().join(format!(
            "leonida-vk-win-loader-pub-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("sample.dll");

        publish_if_changed(&target, b"hello prepared pe").unwrap();
        publish_if_changed(&target, b"hello prepared pe").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"hello prepared pe");

        let extras: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path() != target)
            .collect();
        assert!(extras.is_empty(), "no staging leftovers: {extras:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_pe_clears_zero_size_import_dir_and_neutralizes_zero_cb_tls_reloc() {
        let mut b = SyntheticPeBuilder::new();
        b.add_import("kernel32.dll", "GetCurrentThreadId");
        b.set_text(vec![0xC3], 0);
        // Empty callback list (AddressOfCallBacks points to a 0-entry array; we then zero it
        // while keeping its DIR64 relocation to test that `prepare_pe` still neutralizes it).
        b.set_tls(&[1, 2, 3, 4, 0, 0, 0, 0], &[]);
        let mut built = b.build();

        let orig = PeImage::parse(&built.bytes).unwrap();
        let pe_off = read_u32(&built.bytes, 0x3C).unwrap() as usize;
        let opt_off = pe_off + 4 + 20;
        // Craft `DIR_IMPORT` with non-zero RVA and `size == 0`.
        let imp_dir_off = opt_off + 0x70 + DIR_IMPORT * 8;
        write_u32(&mut built.bytes, imp_dir_off, 0xDEAD_0000).unwrap();
        write_u32(&mut built.bytes, imp_dir_off + 4, 0).unwrap();

        // Craft `TLS.AddressOfCallBacks == 0` while leaving its `DIR64` relocation intact.
        let tls_dir = orig.data_directories[DIR_TLS];
        let tls_file_off = orig.rva_to_file_offset(tls_dir.rva, built.bytes.len()).unwrap();
        write_u64(
            &mut built.bytes,
            tls_file_off + TLS64_ADDRESS_OF_CALLBACKS_OFFSET,
            0,
        )
        .unwrap();

        let prepared = prepare_pe(&built.bytes).expect("prepare_pe should handle crafted PE");
        let patched = PeImage::parse(&prepared.bytes).unwrap();
        assert_eq!(patched.data_directories[DIR_IMPORT].rva, 0);
        assert_eq!(patched.data_directories[DIR_IMPORT].size, 0);

        let cb_field_rva = tls_dir.rva + TLS64_ADDRESS_OF_CALLBACKS_OFFSET as u32;
        assert!(
            patched
                .relocations
                .iter()
                .all(|r| !(r.kind == RelocationKind::Dir64 && r.rva == cb_field_rva)),
            "DIR64 reloc on TLS.AddressOfCallBacks must be neutralized even when callbacks_va == 0"
        );
    }

    #[test]
    fn ensure_outside_repo_rejects_dotdot_and_symlink_into_repo() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        // Cross-compiled Windows binaries running under Wine receive a Linux `CARGO_MANIFEST_DIR`
        // that does not exist in the Win32 namespace; fall back to `current_dir()` when it lies
        // inside the repo so the test exercises real filesystem canonicalization under Wine too.
        let repo_dir = if manifest_dir.is_absolute() && manifest_dir.exists() {
            manifest_dir
        } else {
            std::env::current_dir().expect("current_dir")
        };
        let leaf = repo_dir.file_name().expect("repo_dir leaf");
        let dotdot = repo_dir.join("..").join(leaf).join("nonexistent-cache");
        let res = ensure_outside_repo(&dotdot);
        assert!(
            matches!(res, Err(WinLoaderError::CacheDirInsideRepo(_))),
            "non-existent path with `..` inside repo must be rejected (dotdot={dotdot:?}, res={res:?})"
        );

        #[cfg(unix)]
        {
            let link_parent = std::env::temp_dir().join(format!(
                "leonida-vk-symlink-guard-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&link_parent);
            std::fs::create_dir_all(&link_parent).unwrap();
            let link = link_parent.join("repo-link");
            std::os::unix::fs::symlink(&repo_dir, &link).unwrap();
            let through_link = link.join("nested-nonexistent");
            assert!(
                matches!(
                    ensure_outside_repo(&through_link),
                    Err(WinLoaderError::CacheDirInsideRepo(_))
                ),
                "symlink pointing into repository must be rejected"
            );
            let _ = std::fs::remove_dir_all(&link_parent);
        }
    }
}

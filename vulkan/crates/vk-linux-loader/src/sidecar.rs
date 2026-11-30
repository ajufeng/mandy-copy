//! Recursive multi-DLL sidecar discovery, topological dependency ordering (with cycle handling),
//! and two-phase map-then-resolve-IAT loading for [`crate::PeImageSet`].

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::LoadError;
use crate::image_set::{LoadedEntry, PeImageSet};
use crate::mapper::{ImportResolver, MapOptions};
use crate::mapper_stage::StagedPeModule;
use crate::mapper_sys::{LoadedModuleTable, normalize_module_name};
use crate::pe::PeImage;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MAX_FORWARDER_DEPTH: usize = 16;

struct DiscoveredDll {
    file_name: String,
    full_path: String,
    normalized_name: String,
    bytes: Vec<u8>,
    pe: PeImage,
    sidecar_deps: Vec<String>,
}

/// Case-insensitive file index over `[exe_dir, ...search_dirs]` (first directory match wins).
struct SearchDirIndex {
    files_by_lower_name: FxHashMap<String, PathBuf>,
}

impl SearchDirIndex {
    fn build(exe_path: &Path, search_dirs: &[PathBuf]) -> Self {
        let mut dirs: Vec<PathBuf> = Vec::with_capacity(search_dirs.len() + 1);
        if let Some(parent) = exe_path.parent()
            && !parent.as_os_str().is_empty()
        {
            dirs.push(parent.to_path_buf());
        }
        for d in search_dirs {
            if !dirs.iter().any(|existing| existing == d) {
                dirs.push(d.clone());
            }
        }

        let mut files_by_lower_name = FxHashMap::default();
        for dir in dirs {
            let Ok(read_dir) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in read_dir.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    let lower = name.to_ascii_lowercase();
                    files_by_lower_name.entry(lower).or_insert(path);
                }
            }
        }
        Self {
            files_by_lower_name,
        }
    }

    fn find_dll(&self, raw_dll_name: &str) -> Option<PathBuf> {
        // Reject empty names, current-directory marker, path separators, NUL bytes, and any
        // `..` traversal segments rather than silently stripping directory components.
        if raw_dll_name.is_empty()
            || raw_dll_name == "."
            || raw_dll_name.contains("..")
            || raw_dll_name.contains('/')
            || raw_dll_name.contains('\\')
            || raw_dll_name.contains('\0')
        {
            return None;
        }
        let lower = raw_dll_name.to_ascii_lowercase();
        if let Some(p) = self.files_by_lower_name.get(&lower) {
            return Some(p.clone());
        }
        if !lower.ends_with(".dll") {
            let with_ext = format!("{lower}.dll");
            if let Some(p) = self.files_by_lower_name.get(&with_ext) {
                return Some(p.clone());
            }
        }
        None
    }
}

fn read_pe_file(path: &Path) -> Result<(Vec<u8>, PeImage), LoadError> {
    let bytes = fs::read(path).map_err(|e| LoadError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    let pe = PeImage::parse(&bytes)?;
    Ok((bytes, pe))
}

fn extract_referenced_dlls(pe: &PeImage) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = FxHashSet::default();
    for imp in &pe.imports {
        let norm = normalize_module_name(&imp.dll_name);
        if seen.insert(norm) {
            out.push(imp.dll_name.clone());
        }
    }
    for exp in &pe.exports {
        if let Some(ref fwd) = exp.forwarder
            && let Some((target_dll, _)) = fwd.rsplit_once('.')
            && !target_dll.is_empty()
        {
            let norm = normalize_module_name(target_dll);
            if seen.insert(norm) {
                out.push(target_dll.to_string());
            }
        }
    }
    out
}

/// Computes topological dependency order (dependencies before dependents) via DFS post-order,
/// breaking circular DLL import cycles cleanly without infinite recursion.
fn compute_topological_order(
    roots: &[String],
    discovered: &FxHashMap<String, DiscoveredDll>,
) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Visiting,
        Visited,
    }

    fn visit(
        node: &str,
        discovered: &FxHashMap<String, DiscoveredDll>,
        states: &mut FxHashMap<String, State>,
        out: &mut Vec<String>,
    ) {
        if states.contains_key(node) {
            return;
        }
        states.insert(node.to_string(), State::Visiting);
        if let Some(dll) = discovered.get(node) {
            for dep in &dll.sidecar_deps {
                if !states.contains_key(dep.as_str()) {
                    visit(dep, discovered, states, out);
                }
            }
        }
        states.insert(node.to_string(), State::Visited);
        out.push(node.to_string());
    }

    let mut states = FxHashMap::default();
    let mut order = Vec::with_capacity(discovered.len());
    for root in roots {
        if discovered.contains_key(root.as_str()) {
            visit(root, discovered, &mut states, &mut order);
        }
    }
    for key in discovered.keys() {
        visit(key, discovered, &mut states, &mut order);
    }
    order
}

/// Immutable Phase-1 export snapshot across EVERY staged module (including the module currently
/// having its IAT patched) so circular forwarders (`A -> B!Fwd -> A!Sym`) and self-imports resolve
/// cleanly during Phase 2a.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct StagedExportSnapshot {
    normalized_name: String,
    mapped_base: usize,
    mapped_len: usize,
    exports: Vec<crate::pe::ExportEntry>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl StagedExportSnapshot {
    fn resolve_direct_export(&self, name: &str) -> Option<usize> {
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

    fn resolve_direct_export_by_ordinal(&self, ordinal: u16) -> Option<usize> {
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
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct StagedBatchResolver<'a> {
    modules: &'a [StagedExportSnapshot],
    fallback: &'a dyn ImportResolver,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl<'a> StagedBatchResolver<'a> {
    fn find_module(&self, dll: &str) -> Option<&StagedExportSnapshot> {
        let norm = normalize_module_name(dll);
        self.modules.iter().find(|m| m.normalized_name == norm)
    }

    fn resolve_chain_name(&self, dll: &str, sym: &str, depth: usize) -> Option<usize> {
        if depth >= MAX_FORWARDER_DEPTH {
            return None;
        }
        if let Some(staged) = self.find_module(dll) {
            if let Some(addr) = staged.resolve_direct_export(sym) {
                return Some(addr);
            }
            if let Some(fwd) = staged
                .exports
                .iter()
                .find(|e| e.name.as_deref() == Some(sym) && e.forwarder.is_some())
                .and_then(|e| e.forwarder.as_deref())
            {
                return self.follow_forwarder(fwd, depth + 1);
            }
        }
        self.fallback.resolve_by_name(dll, sym)
    }

    fn resolve_chain_ordinal(&self, dll: &str, ordinal: u16, depth: usize) -> Option<usize> {
        if depth >= MAX_FORWARDER_DEPTH {
            return None;
        }
        if let Some(staged) = self.find_module(dll) {
            if let Some(addr) = staged.resolve_direct_export_by_ordinal(ordinal) {
                return Some(addr);
            }
            if let Some(fwd) = staged
                .exports
                .iter()
                .find(|e| e.ordinal == u32::from(ordinal) && e.forwarder.is_some())
                .and_then(|e| e.forwarder.as_deref())
            {
                return self.follow_forwarder(fwd, depth + 1);
            }
        }
        self.fallback.resolve_by_ordinal(dll, ordinal)
    }

    fn follow_forwarder(&self, forwarder: &str, next_depth: usize) -> Option<usize> {
        let (target_dll, target_sym) = forwarder.rsplit_once('.')?;
        if target_dll.is_empty() || target_sym.is_empty() {
            return None;
        }
        if let Some(ord_str) = target_sym.strip_prefix('#') {
            let ord = ord_str.parse::<u16>().ok()?;
            self.resolve_chain_ordinal(target_dll, ord, next_depth)
        } else {
            self.resolve_chain_name(target_dll, target_sym, next_depth)
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl ImportResolver for StagedBatchResolver<'_> {
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        self.resolve_chain_name(dll, name, 0)
    }

    fn resolve_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        self.resolve_chain_ordinal(dll, ordinal, 0)
    }
}

struct PendingModule {
    name: String,
    full_path: String,
    normalized_name: String,
    is_main: bool,
    has_tls: bool,
    tls_index: u32,
    staged: StagedPeModule,
}

/// Discovers sidecar DLLs recursively, computes topological dependency order (handling cycles),
/// maps all images in Phase 1, resolves all cross-DLL + HLE IAT slots in Phase 2a, and applies
/// strict W^X protections in Phase 2b.
pub(crate) fn load_executable_with_sidecars_impl(
    exe_path: &Path,
    search_dirs: &[PathBuf],
    resolver: &dyn ImportResolver,
    opts: MapOptions,
) -> Result<PeImageSet, LoadError> {
    let (exe_bytes, exe_pe) = read_pe_file(exe_path)?;
    let exe_file_name = exe_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("guest.exe")
        .to_string();
    let exe_full_path = exe_path
        .canonicalize()
        .unwrap_or_else(|_| exe_path.to_path_buf())
        .display()
        .to_string();
    let exe_norm = normalize_module_name(&exe_file_name);

    let index = SearchDirIndex::build(exe_path, search_dirs);

    // 1. Recursive BFS discovery of all sidecar DLLs reachable from main EXE imports/forwarders.
    let mut discovered: FxHashMap<String, DiscoveredDll> = FxHashMap::default();
    let mut queue: VecDeque<(String, PathBuf)> = VecDeque::new();
    let mut main_direct_sidecars: Vec<String> = Vec::new();

    for ref_dll in extract_referenced_dlls(&exe_pe) {
        let norm = normalize_module_name(&ref_dll);
        if norm == exe_norm {
            continue;
        }
        if let Some(found_path) = index.find_dll(&ref_dll) {
            if !main_direct_sidecars.iter().any(|n| n == &norm) {
                main_direct_sidecars.push(norm.clone());
            }
            if !discovered.contains_key(&norm) {
                queue.push_back((norm, found_path));
            }
        }
    }

    while let Some((norm, dll_path)) = queue.pop_front() {
        if discovered.contains_key(&norm) {
            continue;
        }
        let (bytes, pe) = read_pe_file(&dll_path)?;
        let file_name = dll_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&norm)
            .to_string();
        let full_path = dll_path
            .canonicalize()
            .unwrap_or_else(|_| dll_path.clone())
            .display()
            .to_string();

        let mut sidecar_deps = Vec::new();
        for ref_dll in extract_referenced_dlls(&pe) {
            let dep_norm = normalize_module_name(&ref_dll);
            if dep_norm == norm || dep_norm == exe_norm {
                continue;
            }
            if let Some(dep_path) = index.find_dll(&ref_dll) {
                if !sidecar_deps.iter().any(|d| d == &dep_norm) {
                    sidecar_deps.push(dep_norm.clone());
                }
                if !discovered.contains_key(&dep_norm) {
                    queue.push_back((dep_norm, dep_path));
                }
            }
        }

        discovered.insert(
            norm.clone(),
            DiscoveredDll {
                file_name,
                full_path,
                normalized_name: norm,
                bytes,
                pe,
                sidecar_deps,
            },
        );
    }

    // 2. Topological dependency order (dependencies before dependents; cycles broken cleanly).
    let topo_order = compute_topological_order(&main_direct_sidecars, &discovered);

    // 3. Phase 1: Stage all sidecars in dependency order + main EXE.
    //    Windows `ntdll!LdrpInitializeProcess` ALWAYS assigns static TLS slot 0 (`gs:[0x58][0]`)
    //    to the main executable so MSVC `/GA` binaries work alongside sidecar DLLs that have
    //    their own `.tls` sections (assigned slots 1, 2, ...).
    let main_has_tls = exe_pe.tls.is_some();
    let main_tls_index = 0u32;
    let mut next_tls_index = if main_has_tls { 1u32 } else { 0u32 };
    let mut pending: Vec<PendingModule> = Vec::with_capacity(topo_order.len() + 1);

    for norm in topo_order {
        if let Some(dll) = discovered.remove(&norm) {
            let has_tls = dll.pe.tls.is_some();
            let tls_index = if has_tls {
                let idx = next_tls_index;
                next_tls_index += 1;
                idx
            } else {
                0
            };
            let staged = StagedPeModule::stage_parsed(&dll.bytes, dll.pe, opts, tls_index)?;
            pending.push(PendingModule {
                name: dll.file_name,
                full_path: dll.full_path,
                normalized_name: dll.normalized_name,
                is_main: false,
                has_tls,
                tls_index,
                staged,
            });
        }
    }

    let main_staged = StagedPeModule::stage_parsed(&exe_bytes, exe_pe, opts, main_tls_index)?;
    pending.push(PendingModule {
        name: exe_file_name,
        full_path: exe_full_path,
        normalized_name: exe_norm,
        is_main: true,
        has_tls: main_has_tls,
        tls_index: main_tls_index,
        staged: main_staged,
    });
    let total_tls_slots = next_tls_index as usize;

    // 4. Phase 2a: Pre-snapshot immutable export tables across ALL staged modules (including
    //    each module itself) so circular forwarders (`A -> B!Fwd -> A!Sym`) and self-imports
    //    resolve cleanly before finalizing W^X protections.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let snapshots: Vec<StagedExportSnapshot> = pending
            .iter()
            .map(|m| StagedExportSnapshot {
                normalized_name: m.normalized_name.clone(),
                mapped_base: m.staged.mapped_base(),
                mapped_len: m.staged.mapped_len(),
                exports: m.staged.exports().to_vec(),
            })
            .collect();
        let batch_resolver = StagedBatchResolver {
            modules: &snapshots,
            fallback: resolver,
        };
        for target in &mut pending {
            target
                .staged
                .resolve_imports(&batch_resolver, opts.unresolved_import_policy)?;
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = resolver;
    }

    // 5. Phase 2b: Apply strict W^X `mprotect` on every staged module and assemble `PeImageSet`.
    let module_table = Arc::new(LoadedModuleTable::new());
    let mut tls_templates = vec![crate::teb::StaticTlsTemplate::default(); total_tls_slots];
    let mut entries = Vec::with_capacity(pending.len());

    for item in pending {
        let mapped = Arc::new(item.staged.finalize_wx()?);
        if item.has_tls {
            tls_templates[item.tls_index as usize] = mapped.tls_template_spec();
        }
        module_table.register_named(&item.name, Arc::clone(&mapped));
        entries.push(LoadedEntry {
            name: item.name,
            full_path: item.full_path,
            normalized_name: item.normalized_name,
            module: mapped,
            is_main: item.is_main,
            initialized: false,
        });
    }

    Ok(PeImageSet::from_loaded_entries(
        entries,
        module_table,
        tls_templates,
    ))
}

//! OS mapping helpers and thread-safe `.pdata` runtime-function registry for [`crate::mapper`].

use std::sync::{Arc, OnceLock};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::error::LoadError;
use crate::mapper::{ImportResolver, MappedPeModule, SectionProtection};
use crate::pe::RuntimeFunction;
use crate::teb::StaticTlsTemplate;

/// Policy controlling how [`MappedPeModule::load`] handles unresolved PE imports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnresolvedImportPolicy {
    /// Strict default: fail PE loading on the first unresolved import.
    #[default]
    Error,
    /// Opt-in diagnostic bring-up mode: log each unresolved import and bind its IAT slot to
    /// [`unresolved_import_stub_thunk`] (`extern "win64" fn() -> usize` returning `0`) so initial
    /// PE bring-up can report all missing imports without crashing at load time.
    LogAndStub,
}

/// Safe `extern "win64"` diagnostic stub thunk bound to unresolved IAT slots when
/// [`UnresolvedImportPolicy::LogAndStub`] is enabled. Returns `0` (`NULL` / `FALSE` / `S_OK`).
pub extern "win64" fn unresolved_import_stub_thunk() -> usize {
    0
}

/// Lightweight metadata snapshot of a live [`MappedPeModule`] registered automatically while the
/// image is mapped and removed cleanly in [`MappedPeModule::drop`].
#[derive(Clone, Debug)]
pub struct MappedPeMetadata {
    /// Mapped image base virtual address.
    pub mapped_base: usize,
    /// Page-aligned mapped byte length.
    pub mapped_len: usize,
    /// Page-aligned section protections applied to the image.
    pub section_protections: Vec<SectionProtection>,
    /// Parsed `.pdata` exception function entries.
    pub exception_functions: Vec<RuntimeFunction>,
    /// Optional `.tls` template metadata for child thread creation.
    pub static_tls_template: Option<StaticTlsTemplate>,
    /// Relocated absolute TLS callback addresses (pre-validated executable RVAs).
    pub tls_callback_vas: Vec<u64>,
    /// TLS callback RVAs inside the image.
    pub tls_callback_rvas: Vec<u32>,
}

fn live_metadata_registry() -> &'static RwLock<FxHashMap<usize, MappedPeMetadata>> {
    static REGISTRY: OnceLock<RwLock<FxHashMap<usize, MappedPeMetadata>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(FxHashMap::default()))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn register_live_module_metadata(meta: MappedPeMetadata) {
    live_metadata_registry()
        .write()
        .insert(meta.mapped_base, meta);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn unregister_live_module_metadata(mapped_base: usize) {
    live_metadata_registry().write().remove(&mapped_base);
}

/// Looks up the live [`MappedPeMetadata`] for a mapped PE base address, if that [`MappedPeModule`]
/// is currently mapped in this process.
pub fn lookup_live_module_metadata(mapped_base: usize) -> Option<MappedPeMetadata> {
    live_metadata_registry().read().get(&mapped_base).cloned()
}

const MAX_FORWARDER_DEPTH: usize = 16;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const PAGE_SIZE: usize = 4096;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const PERM_READ: u8 = 1;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) const PERM_WRITE: u8 = 2;
pub(crate) const PERM_EXEC: u8 = 4;

/// Entry in [`LoadedModuleTable`] pairing an optional normalized DLL name with its mapped module.
struct RegisteredModule {
    normalized_name: Option<String>,
    module: Arc<MappedPeModule>,
}

/// Normalizes a DLL/module name for case-insensitive lookup (strips directory prefix and `.dll`).
pub(crate) fn normalize_module_name(raw: &str) -> String {
    let base = raw.rsplit(['\\', '/']).next().unwrap_or(raw);
    let lower = base.to_ascii_lowercase();
    lower.strip_suffix(".dll").unwrap_or(&lower).to_string()
}

/// Thread-safe registry of live mapped PE modules supporting `.pdata` exception lookup by guest RIP,
/// named module lookup, and cross-DLL export resolution.
#[derive(Default)]
pub struct LoadedModuleTable {
    modules: RwLock<Vec<RegisteredModule>>,
}

impl LoadedModuleTable {
    /// Creates an empty module registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an anonymous mapped PE module for `.pdata` unwind lookup.
    pub fn register(&self, module: Arc<MappedPeModule>) {
        self.modules.write().push(RegisteredModule {
            normalized_name: None,
            module,
        });
    }

    /// Registers a named mapped PE module for `.pdata` unwind lookup and cross-DLL export resolution.
    pub fn register_named(&self, name: &str, module: Arc<MappedPeModule>) {
        let norm = normalize_module_name(name);
        let mut guard = self.modules.write();
        guard.retain(|m| m.normalized_name.as_deref() != Some(norm.as_str()));
        guard.push(RegisteredModule {
            normalized_name: Some(norm),
            module,
        });
    }

    /// Returns a mapped PE module by name (case-insensitive, optional `.dll` suffix).
    pub fn lookup_by_name(&self, name: &str) -> Option<Arc<MappedPeModule>> {
        let norm = normalize_module_name(name);
        let guard = self.modules.read();
        guard
            .iter()
            .find(|m| m.normalized_name.as_deref() == Some(norm.as_str()))
            .map(|m| Arc::clone(&m.module))
    }

    /// Returns the mapped PE module containing `addr` (if any).
    pub fn lookup_by_addr(&self, addr: usize) -> Option<Arc<MappedPeModule>> {
        let guard = self.modules.read();
        guard
            .iter()
            .find(|m| {
                addr >= m.module.mapped_base()
                    && addr < m.module.mapped_base().saturating_add(m.module.mapped_len())
            })
            .map(|m| Arc::clone(&m.module))
    }

    /// Resolves an export by name from a registered named sibling DLL, following forwarded
    /// export chains (`"TARGET.Symbol"` or `"TARGET.#Ordinal"`) up to `MAX_FORWARDER_DEPTH`.
    pub fn resolve_export(&self, dll: &str, symbol: &str) -> Option<usize> {
        self.resolve_export_with_fallback(dll, symbol, None)
    }

    /// Resolves an export by ordinal from a registered named sibling DLL, following forwarded
    /// export chains up to `MAX_FORWARDER_DEPTH`.
    pub fn resolve_export_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        self.resolve_export_by_ordinal_with_fallback(dll, ordinal, None)
    }

    /// Resolves an export by name, following sibling forwarders and optionally delegating
    /// forwarder targets to `fallback`.
    pub fn resolve_export_with_fallback(
        &self,
        dll: &str,
        symbol: &str,
        fallback: Option<&dyn ImportResolver>,
    ) -> Option<usize> {
        self.resolve_chain_name(dll, symbol, fallback, 0)
    }

    /// Resolves an export by ordinal, following sibling forwarders and optionally delegating
    /// forwarder targets to `fallback`.
    pub fn resolve_export_by_ordinal_with_fallback(
        &self,
        dll: &str,
        ordinal: u16,
        fallback: Option<&dyn ImportResolver>,
    ) -> Option<usize> {
        self.resolve_chain_ordinal(dll, ordinal, fallback, 0)
    }

    fn resolve_chain_name(
        &self,
        dll: &str,
        symbol: &str,
        fallback: Option<&dyn ImportResolver>,
        depth: usize,
    ) -> Option<usize> {
        if depth >= MAX_FORWARDER_DEPTH {
            return None;
        }
        if let Some(module) = self.lookup_by_name(dll) {
            if let Some(addr) = module.resolve_export(symbol) {
                return Some(addr);
            }
            if let Some(fwd) = module
                .exports()
                .iter()
                .find(|e| e.name.as_deref() == Some(symbol) && e.forwarder.is_some())
                .and_then(|e| e.forwarder.as_deref())
            {
                return self.follow_forwarder(fwd, fallback, depth + 1);
            }
        }
        if depth > 0 {
            fallback.and_then(|fb| fb.resolve_by_name(dll, symbol))
        } else {
            None
        }
    }

    fn resolve_chain_ordinal(
        &self,
        dll: &str,
        ordinal: u16,
        fallback: Option<&dyn ImportResolver>,
        depth: usize,
    ) -> Option<usize> {
        if depth >= MAX_FORWARDER_DEPTH {
            return None;
        }
        if let Some(module) = self.lookup_by_name(dll) {
            if let Some(addr) = module.resolve_export_by_ordinal(ordinal) {
                return Some(addr);
            }
            if let Some(fwd) = module
                .exports()
                .iter()
                .find(|e| e.ordinal == u32::from(ordinal) && e.forwarder.is_some())
                .and_then(|e| e.forwarder.as_deref())
            {
                return self.follow_forwarder(fwd, fallback, depth + 1);
            }
        }
        if depth > 0 {
            fallback.and_then(|fb| fb.resolve_by_ordinal(dll, ordinal))
        } else {
            None
        }
    }

    fn follow_forwarder(
        &self,
        forwarder: &str,
        fallback: Option<&dyn ImportResolver>,
        next_depth: usize,
    ) -> Option<usize> {
        let (target_dll, target_sym) = forwarder.rsplit_once('.')?;
        if target_dll.is_empty() || target_sym.is_empty() {
            return None;
        }
        if let Some(ord_str) = target_sym.strip_prefix('#') {
            let ord = ord_str.parse::<u16>().ok()?;
            self.resolve_chain_ordinal(target_dll, ord, fallback, next_depth)
        } else {
            self.resolve_chain_name(target_dll, target_sym, fallback, next_depth)
        }
    }

    /// Returns a snapshot of all currently registered mapped PE modules.
    pub fn snapshot_modules(&self) -> Vec<Arc<MappedPeModule>> {
        self.modules
            .read()
            .iter()
            .map(|e| Arc::clone(&e.module))
            .collect()
    }

    /// Returns a snapshot of all currently registered `(name, module)` pairs.
    pub fn snapshot_named_modules(&self) -> Vec<(String, Arc<MappedPeModule>)> {
        self.modules
            .read()
            .iter()
            .map(|e| {
                let name = e
                    .normalized_name
                    .clone()
                    .unwrap_or_else(|| format!("mod_{:#x}", e.module.mapped_base()));
                (name, Arc::clone(&e.module))
            })
            .collect()
    }

    /// Looks up the owning module base and [`RuntimeFunction`] covering absolute guest `rip`.
    pub fn lookup_runtime_function(&self, rip: usize) -> Option<(usize, RuntimeFunction)> {
        let guard = self.modules.read();
        for entry in guard.iter() {
            let module = &entry.module;
            if rip >= module.mapped_base()
                && rip < module.mapped_base().saturating_add(module.mapped_len())
            {
                let rva = u32::try_from(rip - module.mapped_base()).ok()?;
                if let Some(rf) = module
                    .exception_functions()
                    .iter()
                    .find(|f| rva >= f.begin_rva && rva < f.end_rva)
                {
                    return Some((module.mapped_base(), *rf));
                }
            }
        }
        None
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct RawMapping {
    pub(crate) base: usize,
    pub(crate) len: usize,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl RawMapping {
    pub(crate) fn allocate(
        len: usize,
        preferred_hint: Option<usize>,
        preferred_image_base: usize,
        force_relocate: bool,
    ) -> Result<Self, LoadError> {
        let rw = libc::PROT_READ | libc::PROT_WRITE;
        let anon = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

        if let Some(hint) = preferred_hint
            && hint != 0
            && hint.is_multiple_of(PAGE_SIZE)
            && (hint as u64) < (1u64 << 47)
        {
            // SAFETY: Non-clobbering `MAP_FIXED_NOREPLACE` anonymous private mapping.
            let p = unsafe {
                libc::mmap(
                    hint as *mut libc::c_void,
                    len,
                    rw,
                    anon | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p != libc::MAP_FAILED {
                let addr = p as usize;
                if addr == hint {
                    return Ok(Self { base: addr, len });
                }
                // SAFETY: Defensive unmap if kernel ignored `MAP_FIXED_NOREPLACE`.
                unsafe {
                    let _ = libc::munmap(p, len);
                }
            }
        }

        // SAFETY: OS-chosen anonymous private RW mapping of `len` bytes.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, rw, anon, -1, 0) };
        if p == libc::MAP_FAILED {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            return Err(LoadError::OsMemoryFailed { op: "mmap", code });
        }
        let first = Self {
            base: p as usize,
            len,
        };
        if force_relocate && first.base == preferred_image_base {
            // SAFETY: OS-chosen anonymous private RW mapping while holding `first`.
            let p2 = unsafe { libc::mmap(std::ptr::null_mut(), len, rw, anon, -1, 0) };
            if p2 == libc::MAP_FAILED {
                let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                return Err(LoadError::OsMemoryFailed { op: "mmap", code });
            }
            return Ok(Self {
                base: p2 as usize,
                len,
            });
        }
        Ok(first)
    }

    pub(crate) fn into_raw(mut self) -> (usize, usize) {
        let pair = (self.base, self.len);
        self.base = 0;
        self.len = 0;
        pair
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for RawMapping {
    fn drop(&mut self) {
        if self.base != 0 && self.len != 0 {
            // SAFETY: Unmaps mapping still owned by this error guard on early return.
            unsafe {
                let _ = libc::munmap(self.base as *mut libc::c_void, self.len);
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline]
pub(crate) fn align_up(val: usize, align: usize) -> Option<usize> {
    let mask = align.checked_sub(1)?;
    val.checked_add(mask).map(|v| v & !mask)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline]
pub(crate) const fn perm_bits_to_linux(bits: u8) -> libc::c_int {
    let mut prot = 0;
    if (bits & PERM_READ) != 0 {
        prot |= libc::PROT_READ;
    }
    if (bits & PERM_WRITE) != 0 {
        prot |= libc::PROT_WRITE;
    }
    if (bits & PERM_EXEC) != 0 {
        prot |= libc::PROT_EXEC;
    }
    if prot == 0 { libc::PROT_NONE } else { prot }
}

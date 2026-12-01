//! [`WindowsHybridResolver`] routing PE32+ imports cleanly between:
//! 1. **Xbox / console-only DLLs** (`d3d12_xs`, `d3d12_x`, `d3d12`, `xmem`, `dstorage`,
//!    `dstorage_xs`, `xcrdapi`, `xg_xs`, `xgameruntime`, `gameplatformservices`,
//!    `xboxbvhbuilder`, `xapu`, `acphal`, `chad`, `xaudio2_9`, `xaudio2_9redist`, `gameinput`)
//!    -> portable Rust `extern "win64"` shims via [`vk_linux_hle::resolve_xbox_only_export`].
//! 2. **Offline network guard DLLs** (`ws2_32`, `winhttp`, `wininet`) -> strictly offline Rust
//!    stubs via [`vk_linux_hle::resolve_offline_net_export`] (zero host network I/O).
//! 3. **Selectively hooked `kernelbase` / `kernel32` console APIs** (`VirtualAlloc*` with
//!    `MEM_GRAPHICS`/`MEM_4MB_PAGES`, `LoadLibrary*` / `GetModuleHandle*` / `GetProcAddress` for
//!    Xbox shims & sidecars, and optional `--vfs-root` path translation on `CreateFile*` /
//!    `GetFileAttributes*` / `FindFirstFile*`).
//! 4. **Loaded guest sidecar DLLs** mapped by `crate::loader::WinPeImageSet`.
//! 5. **Standard Win32 / NT / UCRT / VCRuntime / COM / bcrypt / shell / Media Foundation / XInput
//!    DLLs** -> native Windows/Wine `LoadLibraryW` + `GetProcAddress` passthrough!

use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_linux_hle::{
    is_offline_net_dll, is_xbox_only_dll, normalize_dll_name, resolve_offline_net_export,
    resolve_offline_net_ordinal, resolve_xbox_only_export, resolve_xbox_only_ordinal,
};
use vk_linux_loader::{ImportResolver, ImportSymbol, UnresolvedImportPolicy, unresolved_import_stub_thunk};

/// Provenance tag explaining which backend satisfied a bound PE import slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportProvenance {
    /// Explicit caller override registered via [`WindowsHybridResolver::register_override`].
    Override,
    /// Portable Rust Xbox / console-only shim (`d3d12_xs`, `xmem`, `xgameruntime`, `xapu`, etc.).
    XboxShim,
    /// Strictly offline network guard stub (`ws2_32`, `winhttp`, `wininet`).
    OfflineNet,
    /// Thin `kernelbase`/`kernel32` console bridge delegating standard calls to native Win32.
    KernelHook,
    /// Export from a loaded guest sidecar DLL.
    Sidecar,
    /// Direct native Windows / Wine `LoadLibraryW` + `GetProcAddress` passthrough.
    NativeHost,
    /// Diagnostic stub thunk bound under [`UnresolvedImportPolicy::LogAndStub`].
    Stub,
}

/// Resolution outcome produced by [`WindowsHybridResolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridResolution {
    /// Bound to a live `extern "win64"` function or data export address.
    Found {
        /// Target virtual address written into the guest IAT slot.
        address: usize,
        /// Which subsystem supplied `address`.
        provenance: ImportProvenance,
    },
    /// Unresolved under strict [`UnresolvedImportPolicy::Error`].
    Missing,
}

/// Process-scoped guest module & VFS metadata consulted by thin `kernelbase`/`kernel32` hooks on
/// Windows (`GetModuleHandleW(NULL)`, sidecar `LoadLibraryW`, and `--vfs-root` path translation).
#[derive(Default)]
struct GuestRuntimeContext {
    main_module_handle: usize,
    main_module_path: Option<PathBuf>,
    sidecars: FxHashMap<String, usize>,
    vfs_root: Option<PathBuf>,
    #[cfg(windows)]
    synthetic_dlls: Vec<String>,
}

static GUEST_CONTEXT: RwLock<GuestRuntimeContext> = RwLock::new(GuestRuntimeContext {
    main_module_handle: 0,
    main_module_path: None,
    sidecars: FxHashMap::with_hasher(rustc_hash::FxBuildHasher),
    vfs_root: None,
    #[cfg(windows)]
    synthetic_dlls: Vec::new(),
});

/// Stride per synthetic `HMODULE` slot inside the OS-reserved `PAGE_NOACCESS` guard arena.
#[cfg(windows)]
const SYNTHETIC_HMODULE_STRIDE: usize = 0x1_0000;
/// Maximum number of distinct synthetic Xbox / offline-net `HMODULE` handles (`64 * 64 KiB = 4 MiB`).
#[cfg(windows)]
const MAX_SYNTHETIC_HMODULES: usize = 64;

/// RAII guard registering the active guest main module handle, logical executable path, loaded
/// sidecars, and optional VFS root for the thin Windows `kernelbase` hooks, restoring previous
/// state on drop.
pub struct ScopedWinGuestContext {
    prev_main: usize,
    prev_main_path: Option<PathBuf>,
    prev_sidecars: FxHashMap<String, usize>,
    prev_vfs: Option<PathBuf>,
}

impl ScopedWinGuestContext {
    /// Installs guest module & VFS metadata until the returned guard is dropped.
    pub fn install(
        main_module_handle: usize,
        main_module_path: Option<PathBuf>,
        sidecars: FxHashMap<String, usize>,
        vfs_root: Option<PathBuf>,
    ) -> Self {
        let mut ctx = GUEST_CONTEXT.write();
        let prev_main = std::mem::replace(&mut ctx.main_module_handle, main_module_handle);
        let prev_main_path = std::mem::replace(&mut ctx.main_module_path, main_module_path);
        let prev_sidecars = std::mem::replace(&mut ctx.sidecars, sidecars);
        let prev_vfs = std::mem::replace(&mut ctx.vfs_root, vfs_root);
        Self {
            prev_main,
            prev_main_path,
            prev_sidecars,
            prev_vfs,
        }
    }
}

impl Drop for ScopedWinGuestContext {
    fn drop(&mut self) {
        let mut ctx = GUEST_CONTEXT.write();
        ctx.main_module_handle = self.prev_main;
        ctx.main_module_path = self.prev_main_path.take();
        ctx.sidecars = std::mem::take(&mut self.prev_sidecars);
        ctx.vfs_root = self.prev_vfs.take();
    }
}

/// Result of translating a guest path against `--vfs-root`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VfsPathResolution {
    /// Guest console (`G:`/`D:`/`T:`) or relative path mapped safely inside `vfs_root`.
    Mapped(PathBuf),
    /// Legitimate host path (`C:\...`, `Z:\...`, `\\.\...`) that should pass through to Win32.
    PassThrough,
    /// Path attempted `..` traversal and MUST be rejected with `ERROR_ACCESS_DENIED` (never
    /// passed through to native Win32).
    RejectedTraversal,
}

/// Translates a guest Xbox console path (`G:\...`, `G:...`, `D:\...`, `T:\...`, or relative path)
/// into a real host path inside `vfs_root`, distinguishing legitimate host passthrough from
/// rejected `..` path traversal.
pub fn translate_guest_vfs_path(vfs_root: &Path, raw: &str) -> VfsPathResolution {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with(r"\\") {
        return VfsPathResolution::PassThrough;
    }
    let rel_part = if let Some(rest) = strip_console_drive(trimmed) {
        rest
    } else if has_any_windows_drive(trimmed) || trimmed.starts_with('/') {
        // Explicit host path (e.g., `C:\Windows\...` or `Z:\...`): leave native.
        return VfsPathResolution::PassThrough;
    } else {
        trimmed
    };

    let mut out = vfs_root.to_path_buf();
    for comp in rel_part.split(['\\', '/']) {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp == ".." {
            return VfsPathResolution::RejectedTraversal;
        }
        out.push(comp);
    }
    VfsPathResolution::Mapped(out)
}

fn strip_console_drive(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' {
        let drive = bytes[0].to_ascii_uppercase();
        if matches!(drive, b'G' | b'D' | b'T') {
            let rest = &path[2..];
            return Some(rest.trim_start_matches(['\\', '/']));
        }
    }
    None
}

fn has_any_windows_drive(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Returns `true` if `dll` belongs to the standard Win32 `kernel32` / `kernelbase` / core API-set
/// family where selective console hooks apply.
pub fn is_kernel_dll(dll: &str) -> bool {
    let norm = normalize_dll_name(dll);
    norm == "kernel32"
        || norm == "kernelbase"
        || norm.starts_with("api-ms-win-core-memory-")
        || norm.starts_with("api-ms-win-core-libraryloader-")
        || norm.starts_with("api-ms-win-core-file-")
}

/// Hybrid Windows PE32+ import resolver combining portable Rust Xbox shims with native Win32/Wine
/// DLL passthrough.
pub struct WindowsHybridResolver {
    overrides: FxHashMap<(String, String), usize>,
    sidecars: RwLock<FxHashMap<String, usize>>,
    unresolved_policy: UnresolvedImportPolicy,
    unresolved_log: Arc<Mutex<Vec<(String, String)>>>,
    vfs_enabled: bool,
    #[cfg(windows)]
    native_modules: Mutex<FxHashMap<String, usize>>,
}

impl Default for WindowsHybridResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsHybridResolver {
    /// Creates a new [`WindowsHybridResolver`] with strict [`UnresolvedImportPolicy::Error`].
    pub fn new() -> Self {
        Self {
            overrides: FxHashMap::default(),
            sidecars: RwLock::new(FxHashMap::default()),
            unresolved_policy: UnresolvedImportPolicy::Error,
            unresolved_log: Arc::new(Mutex::new(Vec::new())),
            vfs_enabled: false,
            #[cfg(windows)]
            native_modules: Mutex::new(FxHashMap::default()),
        }
    }

    /// Configures unresolved import handling (`Error` strict default vs `LogAndStub`).
    pub fn with_unresolved_policy(mut self, policy: UnresolvedImportPolicy) -> Self {
        self.unresolved_policy = policy;
        self
    }

    /// Enables or disables optional `--vfs-root` translation hooks on `CreateFile*` /
    /// `GetFileAttributes*` / `FindFirstFile*`.
    pub fn with_vfs_hooks(mut self, enabled: bool) -> Self {
        self.vfs_enabled = enabled;
        self
    }

    /// Registers an explicit `extern "win64"` override for `(dll, symbol)`.
    pub fn register_override(&mut self, dll: &str, symbol: &str, addr: usize) -> &mut Self {
        self.overrides
            .insert((normalize_dll_name(dll), symbol.to_string()), addr);
        self
    }

    /// Registers a mapped guest sidecar DLL (`dll_name` -> `HMODULE` base address) so imports from
    /// sibling modules bind to the sidecar's exports.
    pub fn register_sidecar(&self, dll: &str, hmodule: usize) {
        self.sidecars
            .write()
            .insert(normalize_dll_name(dll), hmodule);
    }

    /// Returns a snapshot of registered sidecar `(normalized_name -> hmodule)` entries.
    pub fn sidecar_map(&self) -> FxHashMap<String, usize> {
        self.sidecars.read().clone()
    }

    /// Returns every `(dll, symbol)` bound to a diagnostic stub under `LogAndStub` mode.
    pub fn unresolved_imports(&self) -> Vec<(String, String)> {
        self.unresolved_log.lock().clone()
    }

    /// Resolves an import thunk symbol (`ByName` or `ByOrdinal`) from `dll`.
    pub fn resolve_symbol(&self, dll: &str, symbol: &ImportSymbol) -> HybridResolution {
        match symbol {
            ImportSymbol::ByName { name, .. } => self.resolve_named(dll, name),
            ImportSymbol::ByOrdinal(ord) => self.resolve_ordinal(dll, *ord),
        }
    }

    /// Resolves a named import `(dll, name)` according to the hybrid routing policy.
    pub fn resolve_named(&self, dll: &str, name: &str) -> HybridResolution {
        let norm_dll = normalize_dll_name(dll);
        if let Some(&address) = self.overrides.get(&(norm_dll.clone(), name.to_string())) {
            return HybridResolution::Found {
                address,
                provenance: ImportProvenance::Override,
            };
        }

        // 1. Offline network guard (strictly NEVER falls through to native Windows networking!).
        if is_offline_net_dll(&norm_dll) {
            if let Some(address) = resolve_offline_net_export(&norm_dll, name) {
                return HybridResolution::Found {
                    address,
                    provenance: ImportProvenance::OfflineNet,
                };
            }
            return self.handle_unresolved(dll, name);
        }

        // 2. Xbox / console-only DLLs (strictly NEVER falls through to system DLLs!).
        if is_xbox_only_dll(&norm_dll) {
            if let Some(address) = resolve_xbox_only_export(&norm_dll, name) {
                return HybridResolution::Found {
                    address,
                    provenance: ImportProvenance::XboxShim,
                };
            }
            return self.handle_unresolved(dll, name);
        }

        // 3. Selective console kernelbase/kernel32 hooks on Windows.
        #[cfg(windows)]
        if is_kernel_dll(&norm_dll)
            && let Some(address) = win_hooks::resolve_kernel_hook(name, self.vfs_enabled)
        {
            return HybridResolution::Found {
                address,
                provenance: ImportProvenance::KernelHook,
            };
        }

        // 4. Loaded guest sidecar DLL exports.
        #[cfg(windows)]
        if let Some(&sidecar_hmod) = self.sidecars.read().get(&norm_dll)
            && let Some(address) = win_native::get_proc_address_by_name(sidecar_hmod, name)
        {
            return HybridResolution::Found {
                address,
                provenance: ImportProvenance::Sidecar,
            };
        }

        // 5. Native Windows / Wine DLL passthrough (`LoadLibraryW` + `GetProcAddress`).
        #[cfg(windows)]
        if let Some(address) = self.resolve_native_by_name(dll, &norm_dll, name) {
            return HybridResolution::Found {
                address,
                provenance: ImportProvenance::NativeHost,
            };
        }

        self.handle_unresolved(dll, name)
    }

    /// Resolves an ordinal import `(dll, ordinal)` according to the hybrid routing policy.
    pub fn resolve_ordinal(&self, dll: &str, ordinal: u16) -> HybridResolution {
        let norm_dll = normalize_dll_name(dll);
        let ord_label = format!("#{ordinal}");

        if is_offline_net_dll(&norm_dll) {
            if let Some(address) = resolve_offline_net_ordinal(&norm_dll, ordinal) {
                return HybridResolution::Found {
                    address,
                    provenance: ImportProvenance::OfflineNet,
                };
            }
            return self.handle_unresolved(dll, &ord_label);
        }

        if is_xbox_only_dll(&norm_dll) {
            if let Some(address) = resolve_xbox_only_ordinal(&norm_dll, ordinal) {
                return HybridResolution::Found {
                    address,
                    provenance: ImportProvenance::XboxShim,
                };
            }
            return self.handle_unresolved(dll, &ord_label);
        }

        #[cfg(windows)]
        if let Some(&sidecar_hmod) = self.sidecars.read().get(&norm_dll)
            && let Some(address) = win_native::get_proc_address_by_ordinal(sidecar_hmod, ordinal)
        {
            return HybridResolution::Found {
                address,
                provenance: ImportProvenance::Sidecar,
            };
        }

        #[cfg(windows)]
        if let Some(address) = self.resolve_native_by_ordinal(dll, &norm_dll, ordinal) {
            return HybridResolution::Found {
                address,
                provenance: ImportProvenance::NativeHost,
            };
        }

        self.handle_unresolved(dll, &ord_label)
    }

    fn handle_unresolved(&self, dll: &str, symbol: &str) -> HybridResolution {
        if self.unresolved_policy == UnresolvedImportPolicy::LogAndStub {
            tracing::warn!(
                dll = %dll,
                symbol = %symbol,
                "WindowsHybridResolver binding unresolved import to diagnostic stub thunk"
            );
            self.unresolved_log
                .lock()
                .push((dll.to_string(), symbol.to_string()));
            HybridResolution::Found {
                address: unresolved_import_stub_thunk as *const () as usize,
                provenance: ImportProvenance::Stub,
            }
        } else {
            HybridResolution::Missing
        }
    }

    #[cfg(windows)]
    fn load_native_module(&self, raw_dll: &str, norm_dll: &str) -> Option<usize> {
        {
            let cache = self.native_modules.lock();
            if let Some(&hmod) = cache.get(norm_dll) {
                return (hmod != 0).then_some(hmod);
            }
        }
        let hmod = win_native::load_native_dll(raw_dll).unwrap_or(0);
        self.native_modules.lock().insert(norm_dll.to_string(), hmod);
        (hmod != 0).then_some(hmod)
    }

    #[cfg(windows)]
    fn resolve_native_by_name(&self, raw_dll: &str, norm_dll: &str, name: &str) -> Option<usize> {
        let hmod = self.load_native_module(raw_dll, norm_dll)?;
        win_native::get_proc_address_by_name(hmod, name)
    }

    #[cfg(windows)]
    fn resolve_native_by_ordinal(
        &self,
        raw_dll: &str,
        norm_dll: &str,
        ordinal: u16,
    ) -> Option<usize> {
        let hmod = self.load_native_module(raw_dll, norm_dll)?;
        win_native::get_proc_address_by_ordinal(hmod, ordinal)
    }
}

impl ImportResolver for WindowsHybridResolver {
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        match self.resolve_named(dll, name) {
            HybridResolution::Found { address, .. } => Some(address),
            HybridResolution::Missing => None,
        }
    }

    fn resolve_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        match self.resolve_ordinal(dll, ordinal) {
            HybridResolution::Found { address, .. } => Some(address),
            HybridResolution::Missing => None,
        }
    }
}

#[cfg(windows)]
mod win_native {
    use std::ffi::{CString, OsStr};
    use std::os::windows::ffi::OsStrExt;

    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    pub(super) fn load_native_dll(dll: &str) -> Option<usize> {
        let wide: Vec<u16> = OsStr::new(dll)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 DLL name passed to Win32 `LoadLibraryW`.
        let hmod = unsafe { LoadLibraryW(wide.as_ptr()) };
        if hmod.is_null() {
            None
        } else {
            Some(hmod as usize)
        }
    }

    pub(super) fn get_proc_address_by_name(hmodule: usize, name: &str) -> Option<usize> {
        let cname = CString::new(name).ok()?;
        // SAFETY: `hmodule` is a live `HMODULE` and `cname` is a NUL-terminated ASCII symbol name.
        unsafe { GetProcAddress(hmodule as HMODULE, cname.as_ptr().cast::<u8>()) }
            .map(|f| f as *const () as usize)
    }

    pub(super) fn get_proc_address_by_ordinal(hmodule: usize, ordinal: u16) -> Option<usize> {
        // SAFETY: `hmodule` is a live `HMODULE`; `ordinal` is passed in the low 16 bits
        // (`MAKEINTRESOURCEA` convention) as required by Win32 `GetProcAddress`.
        unsafe { GetProcAddress(hmodule as HMODULE, usize::from(ordinal) as *const u8) }
            .map(|f| f as *const () as usize)
    }
}

#[cfg(windows)]
mod win_hooks {
    use std::ffi::{OsStr, c_char, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use std::sync::OnceLock;

    use vk_linux_hle::abi::{
        MEM_4MB_PAGES, MEM_GRAPHICS, MEM_PHYSICAL, MemoryBasicInformation, hle_ffi_guard,
    };
    use vk_linux_hle::host_state::with_active_host;
    use vk_linux_hle::{
        is_offline_net_dll, is_xbox_only_dll, normalize_dll_name, resolve_xbox_only_export,
        resolve_xbox_only_ordinal,
    };
    use windows_sys::Win32::Foundation::{
        ERROR_ACCESS_DENIED, ERROR_INSUFFICIENT_BUFFER, FreeLibrary, HANDLE, HMODULE,
        INVALID_HANDLE_VALUE, SetLastError,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileA, CreateFileW, FindFirstFileA, FindFirstFileExW, FindFirstFileW,
        GetFileAttributesA, GetFileAttributesExW, GetFileAttributesW, WIN32_FIND_DATAA,
        WIN32_FIND_DATAW,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameA, GetModuleFileNameW, GetModuleHandleA, GetModuleHandleExA,
        GetModuleHandleExW, GetModuleHandleW, GetProcAddress, LoadLibraryA, LoadLibraryExA,
        LoadLibraryExW, LoadLibraryW,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        VirtualProtect, VirtualQuery,
    };

    use super::{
        GUEST_CONTEXT, MAX_SYNTHETIC_HMODULES, SYNTHETIC_HMODULE_STRIDE, VfsPathResolution,
        translate_guest_vfs_path,
    };

    const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x0000_0001;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const MAX_GUEST_STRING_LEN: usize = 32_768;

    static SYNTHETIC_ARENA_BASE: OnceLock<usize> = OnceLock::new();
    static KERNEL_HMODULES: OnceLock<(usize, usize)> = OnceLock::new();

    /// Reserves a process-lifetime `PAGE_NOACCESS` guard arena via `VirtualAlloc(MEM_RESERVE)` so
    /// the OS VAD guarantees zero ASLR collision between real system DLLs and synthetic Xbox /
    /// offline-network `HMODULE` handles.
    fn synthetic_arena_base() -> usize {
        *SYNTHETIC_ARENA_BASE.get_or_init(|| {
            let bytes = MAX_SYNTHETIC_HMODULES * SYNTHETIC_HMODULE_STRIDE;
            // SAFETY: Reserving a `PAGE_NOACCESS` address band once for synthetic HMODULE tokens.
            let ptr = unsafe { VirtualAlloc(ptr::null(), bytes, MEM_RESERVE, PAGE_NOACCESS) };
            ptr as usize
        })
    }

    fn native_kernel_hmodules() -> (usize, usize) {
        *KERNEL_HMODULES.get_or_init(|| {
            let k32_w = to_wide_nul(OsStr::new("kernel32.dll"));
            let kb_w = to_wide_nul(OsStr::new("kernelbase.dll"));
            // SAFETY: Valid NUL-terminated UTF-16 DLL names passed to `GetModuleHandleW`.
            let k32 = unsafe { GetModuleHandleW(k32_w.as_ptr()) } as usize;
            // SAFETY: Valid NUL-terminated UTF-16 DLL name passed to `GetModuleHandleW`.
            let kb = unsafe { GetModuleHandleW(kb_w.as_ptr()) } as usize;
            (k32, kb)
        })
    }

    fn is_native_kernel_hmodule(hmod: HMODULE) -> bool {
        let raw = hmod as usize;
        if raw == 0 {
            return false;
        }
        let (k32, kb) = native_kernel_hmodules();
        raw == k32 || raw == kb
    }

    fn propagate_hle_last_error() {
        let err = with_active_host(0, |host| host.last_error());
        if err != 0 {
            // SAFETY: `SetLastError` is always safe to call on the current thread.
            unsafe { SetLastError(err) };
        }
    }

    pub(super) fn resolve_kernel_hook(name: &str, vfs_enabled: bool) -> Option<usize> {
        let addr = match name {
            "VirtualAlloc" => hybrid_virtual_alloc as *const () as usize,
            "VirtualFree" => hybrid_virtual_free as *const () as usize,
            "VirtualProtect" => hybrid_virtual_protect as *const () as usize,
            "VirtualQuery" => hybrid_virtual_query as *const () as usize,
            "LoadLibraryA" => hybrid_load_library_a as *const () as usize,
            "LoadLibraryW" => hybrid_load_library_w as *const () as usize,
            "LoadLibraryExA" => hybrid_load_library_ex_a as *const () as usize,
            "LoadLibraryExW" => hybrid_load_library_ex_w as *const () as usize,
            "FreeLibrary" => hybrid_free_library as *const () as usize,
            "GetModuleHandleA" => hybrid_get_module_handle_a as *const () as usize,
            "GetModuleHandleW" => hybrid_get_module_handle_w as *const () as usize,
            "GetModuleHandleExA" => hybrid_get_module_handle_ex_a as *const () as usize,
            "GetModuleHandleExW" => hybrid_get_module_handle_ex_w as *const () as usize,
            "GetModuleFileNameW" => hybrid_get_module_file_name_w as *const () as usize,
            "GetModuleFileNameA" => hybrid_get_module_file_name_a as *const () as usize,
            "GetProcAddress" => hybrid_get_proc_address as *const () as usize,
            "CreateFileW" if vfs_enabled => hybrid_create_file_w as *const () as usize,
            "CreateFileA" if vfs_enabled => hybrid_create_file_a as *const () as usize,
            "GetFileAttributesW" if vfs_enabled => hybrid_get_file_attributes_w as *const () as usize,
            "GetFileAttributesA" if vfs_enabled => hybrid_get_file_attributes_a as *const () as usize,
            "GetFileAttributesExW" if vfs_enabled => {
                hybrid_get_file_attributes_ex_w as *const () as usize
            }
            "FindFirstFileW" if vfs_enabled => hybrid_find_first_file_w as *const () as usize,
            "FindFirstFileA" if vfs_enabled => hybrid_find_first_file_a as *const () as usize,
            "FindFirstFileExW" if vfs_enabled => hybrid_find_first_file_ex_w as *const () as usize,
            _ => return None,
        };
        Some(addr)
    }

    enum InterceptedModule {
        Synthetic(HMODULE),
        Sidecar(HMODULE),
    }

    fn alloc_or_get_synthetic_hmodule(norm_dll: &str) -> HMODULE {
        let base = synthetic_arena_base();
        if base == 0 {
            return ptr::null_mut();
        }
        let mut ctx = GUEST_CONTEXT.write();
        if let Some(idx) = ctx.synthetic_dlls.iter().position(|d| d == norm_dll) {
            return (base + idx * SYNTHETIC_HMODULE_STRIDE) as HMODULE;
        }
        if ctx.synthetic_dlls.len() >= MAX_SYNTHETIC_HMODULES {
            return ptr::null_mut();
        }
        let idx = ctx.synthetic_dlls.len();
        ctx.synthetic_dlls.push(norm_dll.to_string());
        (base + idx * SYNTHETIC_HMODULE_STRIDE) as HMODULE
    }

    fn lookup_synthetic_hmodule(hmodule: HMODULE) -> Option<String> {
        let base = *SYNTHETIC_ARENA_BASE.get()?;
        if base == 0 {
            return None;
        }
        let raw = hmodule as usize;
        let end = base.checked_add(MAX_SYNTHETIC_HMODULES * SYNTHETIC_HMODULE_STRIDE)?;
        if raw < base || raw >= end {
            return None;
        }
        let delta = raw - base;
        if !delta.is_multiple_of(SYNTHETIC_HMODULE_STRIDE) {
            return None;
        }
        let idx = delta / SYNTHETIC_HMODULE_STRIDE;
        GUEST_CONTEXT.read().synthetic_dlls.get(idx).cloned()
    }

    /// Increments the OS loader refcount on an already-mapped real guest/sidecar `HMODULE` so a
    /// matching guest `FreeLibrary(h)` cannot prematurely unmap `WinPeImageSet`'s module.
    fn bump_real_module_refcount(hmod: HMODULE, pin: bool) -> HMODULE {
        let mut out: HMODULE = ptr::null_mut();
        let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
            | if pin {
                GET_MODULE_HANDLE_EX_FLAG_PIN
            } else {
                0
            };
        // SAFETY: `hmod` is a live `HMODULE` mapped in this process; `FROM_ADDRESS` resolves it
        // and atomically increments its OS loader refcount (and optionally pins it).
        let ok = unsafe { GetModuleHandleExW(flags, hmod.cast::<u16>(), &mut out) };
        if ok != 0 { out } else { ptr::null_mut() }
    }

    fn resolve_intercepted_module(name: &str) -> Option<InterceptedModule> {
        let file_name = name.rsplit(['\\', '/']).next().unwrap_or(name);
        let norm = normalize_dll_name(file_name);
        if is_xbox_only_dll(&norm) || is_offline_net_dll(&norm) {
            return Some(InterceptedModule::Synthetic(alloc_or_get_synthetic_hmodule(
                &norm,
            )));
        }
        if let Some(&hmod) = GUEST_CONTEXT.read().sidecars.get(&norm) {
            return Some(InterceptedModule::Sidecar(hmod as HMODULE));
        }
        None
    }

    fn read_wide_string(ptr: *const u16) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let mut buf = Vec::new();
        for len in 0..MAX_GUEST_STRING_LEN {
            // SAFETY: Guest-supplied NUL-terminated UTF-16 string; `read_unaligned` prevents UB on
            // misaligned guest pointers and loop is strictly bounded at `MAX_GUEST_STRING_LEN`.
            let ch = unsafe { ptr::read_unaligned(ptr.add(len)) };
            if ch == 0 {
                break;
            }
            buf.push(ch);
        }
        Some(String::from_utf16_lossy(&buf))
    }

    fn read_ansi_string(ptr: *const c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let byte_ptr = ptr.cast::<u8>();
        let mut buf = Vec::new();
        for len in 0..MAX_GUEST_STRING_LEN {
            // SAFETY: Guest-supplied NUL-terminated byte string strictly bounded at 32 KiB.
            let b = unsafe { ptr::read_unaligned(byte_ptr.add(len)) };
            if b == 0 {
                break;
            }
            buf.push(b);
        }
        Some(String::from_utf8_lossy(&buf).into_owned())
    }

    fn to_wide_nul(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    enum WideVfsAction {
        Mapped(Vec<u16>),
        PassThrough,
        RejectedTraversal,
    }

    fn resolve_wide_vfs(raw: *const u16) -> WideVfsAction {
        let Some(s) = read_wide_string(raw) else {
            return WideVfsAction::PassThrough;
        };
        let Some(root) = GUEST_CONTEXT.read().vfs_root.clone() else {
            return WideVfsAction::PassThrough;
        };
        match translate_guest_vfs_path(&root, &s) {
            VfsPathResolution::Mapped(p) => WideVfsAction::Mapped(to_wide_nul(p.as_os_str())),
            VfsPathResolution::PassThrough => WideVfsAction::PassThrough,
            VfsPathResolution::RejectedTraversal => WideVfsAction::RejectedTraversal,
        }
    }

    fn resolve_ansi_vfs_wide(raw: *const c_char) -> WideVfsAction {
        let Some(s) = read_ansi_string(raw) else {
            return WideVfsAction::PassThrough;
        };
        let Some(root) = GUEST_CONTEXT.read().vfs_root.clone() else {
            return WideVfsAction::PassThrough;
        };
        match translate_guest_vfs_path(&root, &s) {
            VfsPathResolution::Mapped(p) => WideVfsAction::Mapped(to_wide_nul(p.as_os_str())),
            VfsPathResolution::PassThrough => WideVfsAction::PassThrough,
            VfsPathResolution::RejectedTraversal => WideVfsAction::RejectedTraversal,
        }
    }

    fn reject_traversal_error() {
        // SAFETY: `SetLastError` is always safe to call on the current thread.
        unsafe { SetLastError(ERROR_ACCESS_DENIED) };
    }

    fn host_owns_va(addr: *const c_void) -> bool {
        if addr.is_null() {
            return false;
        }
        with_active_host(false, |host| host.owns_virtual_address(addr as usize))
    }

    unsafe extern "win64" fn hybrid_virtual_alloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void {
        hle_ffi_guard(ptr::null_mut(), || {
            let is_console_flags =
                (fl_allocation_type & (MEM_GRAPHICS | MEM_4MB_PAGES | MEM_PHYSICAL)) != 0;
            if is_console_flags || host_owns_va(lp_address) {
                // SAFETY: Delegating console-flagged or HLE-owned `VirtualAlloc` to portable HLE.
                let res = unsafe {
                    vk_linux_hle::kernelbase::VirtualAlloc(
                        lp_address,
                        dw_size,
                        fl_allocation_type,
                        fl_protect,
                    )
                };
                if res.is_null() {
                    propagate_hle_last_error();
                }
                return res;
            }
            // SAFETY: Standard Win32 `VirtualAlloc` passthrough.
            unsafe { VirtualAlloc(lp_address, dw_size, fl_allocation_type, fl_protect) }
        })
    }

    unsafe extern "win64" fn hybrid_virtual_free(
        lp_address: *mut c_void,
        dw_size: usize,
        dw_free_type: u32,
    ) -> i32 {
        hle_ffi_guard(0, || {
            if host_owns_va(lp_address) {
                // SAFETY: Freeing an HLE-owned virtual region.
                let ok = unsafe {
                    vk_linux_hle::kernelbase::VirtualFree(lp_address, dw_size, dw_free_type)
                };
                if ok == 0 {
                    propagate_hle_last_error();
                }
                return ok;
            }
            // SAFETY: Standard Win32 `VirtualFree` passthrough.
            unsafe { VirtualFree(lp_address, dw_size, dw_free_type) }
        })
    }

    unsafe extern "win64" fn hybrid_virtual_protect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32 {
        hle_ffi_guard(0, || {
            if host_owns_va(lp_address) {
                // SAFETY: Protecting an HLE-owned virtual region.
                let ok = unsafe {
                    vk_linux_hle::kernelbase::VirtualProtect(
                        lp_address,
                        dw_size,
                        fl_new_protect,
                        lpfl_old_protect,
                    )
                };
                if ok == 0 {
                    propagate_hle_last_error();
                }
                return ok;
            }
            // SAFETY: Standard Win32 `VirtualProtect` passthrough.
            unsafe { VirtualProtect(lp_address, dw_size, fl_new_protect, lpfl_old_protect) }
        })
    }

    unsafe extern "win64" fn hybrid_virtual_query(
        lp_address: *const c_void,
        lp_buffer: *mut MEMORY_BASIC_INFORMATION,
        dw_length: usize,
    ) -> usize {
        hle_ffi_guard(0, || {
            if host_owns_va(lp_address) {
                // SAFETY: `MemoryBasicInformation` has identical Win64 ABI layout to
                // `MEMORY_BASIC_INFORMATION`.
                let written = unsafe {
                    vk_linux_hle::kernelbase::VirtualQuery(
                        lp_address,
                        lp_buffer.cast::<MemoryBasicInformation>(),
                        dw_length,
                    )
                };
                if written == 0 {
                    propagate_hle_last_error();
                }
                return written;
            }
            // SAFETY: Standard Win32 `VirtualQuery` passthrough.
            unsafe { VirtualQuery(lp_address, lp_buffer, dw_length) }
        })
    }

    unsafe extern "win64" fn hybrid_free_library(h_module: HMODULE) -> i32 {
        hle_ffi_guard(0, || {
            if lookup_synthetic_hmodule(h_module).is_some() {
                return 1;
            }
            // SAFETY: Standard Win32 `FreeLibrary` passthrough for real OS modules (whose refcount
            // was bumped by `hybrid_load_library_*` / `hybrid_get_module_handle_ex_*`).
            unsafe { FreeLibrary(h_module) }
        })
    }

    unsafe extern "win64" fn hybrid_load_library_w(lp_lib_file_name: *const u16) -> HMODULE {
        hle_ffi_guard(ptr::null_mut(), || {
            if let Some(name) = read_wide_string(lp_lib_file_name)
                && let Some(found) = resolve_intercepted_module(&name)
            {
                return match found {
                    InterceptedModule::Synthetic(h) => h,
                    InterceptedModule::Sidecar(h) => bump_real_module_refcount(h, false),
                };
            }
            // SAFETY: Standard Win32 `LoadLibraryW` passthrough.
            unsafe { LoadLibraryW(lp_lib_file_name) }
        })
    }

    unsafe extern "win64" fn hybrid_load_library_a(lp_lib_file_name: *const c_char) -> HMODULE {
        hle_ffi_guard(ptr::null_mut(), || {
            if let Some(name) = read_ansi_string(lp_lib_file_name)
                && let Some(found) = resolve_intercepted_module(&name)
            {
                return match found {
                    InterceptedModule::Synthetic(h) => h,
                    InterceptedModule::Sidecar(h) => bump_real_module_refcount(h, false),
                };
            }
            // SAFETY: Standard Win32 `LoadLibraryA` passthrough.
            unsafe { LoadLibraryA(lp_lib_file_name.cast::<u8>()) }
        })
    }

    unsafe extern "win64" fn hybrid_load_library_ex_w(
        lp_lib_file_name: *const u16,
        h_file: HANDLE,
        dw_flags: u32,
    ) -> HMODULE {
        hle_ffi_guard(ptr::null_mut(), || {
            if let Some(name) = read_wide_string(lp_lib_file_name)
                && let Some(found) = resolve_intercepted_module(&name)
            {
                return match found {
                    InterceptedModule::Synthetic(h) => h,
                    InterceptedModule::Sidecar(h) => bump_real_module_refcount(h, false),
                };
            }
            // SAFETY: Standard Win32 `LoadLibraryExW` passthrough.
            unsafe { LoadLibraryExW(lp_lib_file_name, h_file, dw_flags) }
        })
    }

    unsafe extern "win64" fn hybrid_load_library_ex_a(
        lp_lib_file_name: *const c_char,
        h_file: HANDLE,
        dw_flags: u32,
    ) -> HMODULE {
        hle_ffi_guard(ptr::null_mut(), || {
            if let Some(name) = read_ansi_string(lp_lib_file_name)
                && let Some(found) = resolve_intercepted_module(&name)
            {
                return match found {
                    InterceptedModule::Synthetic(h) => h,
                    InterceptedModule::Sidecar(h) => bump_real_module_refcount(h, false),
                };
            }
            // SAFETY: Standard Win32 `LoadLibraryExA` passthrough.
            unsafe { LoadLibraryExA(lp_lib_file_name.cast::<u8>(), h_file, dw_flags) }
        })
    }

    unsafe extern "win64" fn hybrid_get_module_handle_w(lp_module_name: *const u16) -> HMODULE {
        hle_ffi_guard(ptr::null_mut(), || {
            if lp_module_name.is_null() {
                let main = GUEST_CONTEXT.read().main_module_handle;
                if main != 0 {
                    return main as HMODULE;
                }
            } else if let Some(name) = read_wide_string(lp_module_name)
                && let Some(found) = resolve_intercepted_module(&name)
            {
                return match found {
                    InterceptedModule::Synthetic(h) | InterceptedModule::Sidecar(h) => h,
                };
            }
            // SAFETY: Standard Win32 `GetModuleHandleW` passthrough.
            unsafe { GetModuleHandleW(lp_module_name) }
        })
    }

    unsafe extern "win64" fn hybrid_get_module_handle_a(lp_module_name: *const c_char) -> HMODULE {
        hle_ffi_guard(ptr::null_mut(), || {
            if lp_module_name.is_null() {
                let main = GUEST_CONTEXT.read().main_module_handle;
                if main != 0 {
                    return main as HMODULE;
                }
            } else if let Some(name) = read_ansi_string(lp_module_name)
                && let Some(found) = resolve_intercepted_module(&name)
            {
                return match found {
                    InterceptedModule::Synthetic(h) | InterceptedModule::Sidecar(h) => h,
                };
            }
            // SAFETY: Standard Win32 `GetModuleHandleA` passthrough.
            unsafe { GetModuleHandleA(lp_module_name.cast::<u8>()) }
        })
    }

    unsafe extern "win64" fn hybrid_get_module_handle_ex_w(
        dw_flags: u32,
        lp_module_name: *const u16,
        ph_module: *mut HMODULE,
    ) -> i32 {
        hle_ffi_guard(0, || {
            if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) == 0 && !ph_module.is_null() {
                let want_ref = (dw_flags & GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT) == 0;
                let pin = (dw_flags & GET_MODULE_HANDLE_EX_FLAG_PIN) != 0;
                if lp_module_name.is_null() {
                    let main = GUEST_CONTEXT.read().main_module_handle;
                    if main != 0 {
                        let out = if want_ref {
                            bump_real_module_refcount(main as HMODULE, pin)
                        } else {
                            main as HMODULE
                        };
                        if out.is_null() {
                            return 0;
                        }
                        // SAFETY: Caller supplied writable `ph_module`; `write_unaligned` avoids alignment UB.
                        unsafe { ptr::write_unaligned(ph_module, out) };
                        return 1;
                    }
                } else if let Some(name) = read_wide_string(lp_module_name)
                    && let Some(found) = resolve_intercepted_module(&name)
                {
                    let out = match found {
                        InterceptedModule::Synthetic(h) => h,
                        InterceptedModule::Sidecar(h) => {
                            if want_ref {
                                bump_real_module_refcount(h, pin)
                            } else {
                                h
                            }
                        }
                    };
                    if out.is_null() {
                        return 0;
                    }
                    // SAFETY: Caller supplied writable `ph_module`; `write_unaligned` avoids alignment UB.
                    unsafe { ptr::write_unaligned(ph_module, out) };
                    return 1;
                }
            }
            // SAFETY: Standard Win32 `GetModuleHandleExW` passthrough.
            unsafe { GetModuleHandleExW(dw_flags, lp_module_name, ph_module) }
        })
    }

    unsafe extern "win64" fn hybrid_get_module_handle_ex_a(
        dw_flags: u32,
        lp_module_name: *const c_char,
        ph_module: *mut HMODULE,
    ) -> i32 {
        hle_ffi_guard(0, || {
            if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) == 0 && !ph_module.is_null() {
                let want_ref = (dw_flags & GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT) == 0;
                let pin = (dw_flags & GET_MODULE_HANDLE_EX_FLAG_PIN) != 0;
                if lp_module_name.is_null() {
                    let main = GUEST_CONTEXT.read().main_module_handle;
                    if main != 0 {
                        let out = if want_ref {
                            bump_real_module_refcount(main as HMODULE, pin)
                        } else {
                            main as HMODULE
                        };
                        if out.is_null() {
                            return 0;
                        }
                        // SAFETY: Caller supplied writable `ph_module`; `write_unaligned` avoids alignment UB.
                        unsafe { ptr::write_unaligned(ph_module, out) };
                        return 1;
                    }
                } else if let Some(name) = read_ansi_string(lp_module_name)
                    && let Some(found) = resolve_intercepted_module(&name)
                {
                    let out = match found {
                        InterceptedModule::Synthetic(h) => h,
                        InterceptedModule::Sidecar(h) => {
                            if want_ref {
                                bump_real_module_refcount(h, pin)
                            } else {
                                h
                            }
                        }
                    };
                    if out.is_null() {
                        return 0;
                    }
                    // SAFETY: Caller supplied writable `ph_module`; `write_unaligned` avoids alignment UB.
                    unsafe { ptr::write_unaligned(ph_module, out) };
                    return 1;
                }
            }
            // SAFETY: Standard Win32 `GetModuleHandleExA` passthrough.
            unsafe { GetModuleHandleExA(dw_flags, lp_module_name.cast::<u8>(), ph_module) }
        })
    }

    unsafe extern "win64" fn hybrid_get_module_file_name_w(
        h_module: HMODULE,
        lp_filename: *mut u16,
        n_size: u32,
    ) -> u32 {
        hle_ffi_guard(0, || {
            let main_path = {
                let ctx = GUEST_CONTEXT.read();
                let is_main = h_module.is_null()
                    || (ctx.main_module_handle != 0 && h_module as usize == ctx.main_module_handle);
                is_main.then(|| ctx.main_module_path.clone()).flatten()
            };
            if let Some(path) = main_path
                && !lp_filename.is_null()
                && n_size > 0
            {
                let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
                let cap = n_size as usize;
                let copy_len = wide.len().min(cap.saturating_sub(1));
                // SAFETY: `lp_filename` is a guest-supplied writable UTF-16 buffer of `n_size` u16s;
                // byte-wise copy + `write_unaligned` avoids alignment UB on unaligned pointers.
                unsafe {
                    ptr::copy_nonoverlapping(
                        wide.as_ptr().cast::<u8>(),
                        lp_filename.cast::<u8>(),
                        copy_len * std::mem::size_of::<u16>(),
                    );
                    ptr::write_unaligned(lp_filename.add(copy_len), 0);
                }
                if wide.len() >= cap {
                    // SAFETY: `SetLastError` is always safe on the calling thread.
                    unsafe { SetLastError(ERROR_INSUFFICIENT_BUFFER) };
                    return n_size;
                }
                return copy_len as u32;
            }
            // SAFETY: Standard Win32 `GetModuleFileNameW` passthrough.
            unsafe { GetModuleFileNameW(h_module, lp_filename, n_size) }
        })
    }

    unsafe extern "win64" fn hybrid_get_module_file_name_a(
        h_module: HMODULE,
        lp_filename: *mut c_char,
        n_size: u32,
    ) -> u32 {
        hle_ffi_guard(0, || {
            let main_path = {
                let ctx = GUEST_CONTEXT.read();
                let is_main = h_module.is_null()
                    || (ctx.main_module_handle != 0 && h_module as usize == ctx.main_module_handle);
                is_main.then(|| ctx.main_module_path.clone()).flatten()
            };
            if let Some(path) = main_path
                && !lp_filename.is_null()
                && n_size > 0
            {
                let text = path.to_string_lossy();
                let bytes = text.as_bytes();
                let cap = n_size as usize;
                let copy_len = bytes.len().min(cap.saturating_sub(1));
                // SAFETY: `lp_filename` is a guest-supplied writable byte buffer of `n_size` bytes.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), lp_filename.cast::<u8>(), copy_len);
                    ptr::write_unaligned(lp_filename.add(copy_len), 0);
                }
                if bytes.len() >= cap {
                    // SAFETY: `SetLastError` is always safe on the calling thread.
                    unsafe { SetLastError(ERROR_INSUFFICIENT_BUFFER) };
                    return n_size;
                }
                return copy_len as u32;
            }
            // SAFETY: Standard Win32 `GetModuleFileNameA` passthrough.
            unsafe { GetModuleFileNameA(h_module, lp_filename.cast::<u8>(), n_size) }
        })
    }

    unsafe extern "win64" fn hybrid_get_proc_address(
        h_module: HMODULE,
        lp_proc_name: *const c_char,
    ) -> *mut c_void {
        hle_ffi_guard(ptr::null_mut(), || {
            if let Some(norm_dll) = lookup_synthetic_hmodule(h_module) {
                let raw = lp_proc_name as usize;
                let resolved = if raw <= 0xFFFF {
                    resolve_xbox_only_ordinal(&norm_dll, raw as u16)
                } else {
                    read_ansi_string(lp_proc_name)
                        .and_then(|sym| resolve_xbox_only_export(&norm_dll, &sym))
                };
                return resolved.unwrap_or(0) as *mut c_void;
            }
            // Prevent dynamic `GetProcAddress(GetModuleHandleW("kernel32"), "LoadLibraryW")`
            // from bypassing our offline network guard, refcount hooks, console VirtualAlloc, or
            // VFS hooks!
            if is_native_kernel_hmodule(h_module) && (lp_proc_name as usize) > 0xFFFF {
                let vfs_enabled = GUEST_CONTEXT.read().vfs_root.is_some();
                if let Some(sym) = read_ansi_string(lp_proc_name)
                    && let Some(hooked) = resolve_kernel_hook(&sym, vfs_enabled)
                {
                    return hooked as *mut c_void;
                }
            }
            // SAFETY: Standard Win32 `GetProcAddress` passthrough.
            unsafe { GetProcAddress(h_module, lp_proc_name.cast::<u8>()) }
                .map_or(ptr::null_mut(), |f| f as *mut c_void)
        })
    }

    unsafe extern "win64" fn hybrid_create_file_w(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *const c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: HANDLE,
    ) -> HANDLE {
        hle_ffi_guard(INVALID_HANDLE_VALUE, || match resolve_wide_vfs(lp_file_name) {
            WideVfsAction::RejectedTraversal => {
                reject_traversal_error();
                INVALID_HANDLE_VALUE
            }
            WideVfsAction::Mapped(wide) => {
                // SAFETY: Passing translated VFS UTF-16 path to native `CreateFileW`.
                unsafe {
                    CreateFileW(
                        wide.as_ptr(),
                        dw_desired_access,
                        dw_share_mode,
                        lp_security_attributes.cast(),
                        dw_creation_disposition,
                        dw_flags_and_attributes,
                        h_template_file,
                    )
                }
            }
            WideVfsAction::PassThrough => {
                // SAFETY: Standard Win32 `CreateFileW` passthrough.
                unsafe {
                    CreateFileW(
                        lp_file_name,
                        dw_desired_access,
                        dw_share_mode,
                        lp_security_attributes.cast(),
                        dw_creation_disposition,
                        dw_flags_and_attributes,
                        h_template_file,
                    )
                }
            }
        })
    }

    unsafe extern "win64" fn hybrid_create_file_a(
        lp_file_name: *const c_char,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *const c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: HANDLE,
    ) -> HANDLE {
        hle_ffi_guard(
            INVALID_HANDLE_VALUE,
            || match resolve_ansi_vfs_wide(lp_file_name) {
                WideVfsAction::RejectedTraversal => {
                    reject_traversal_error();
                    INVALID_HANDLE_VALUE
                }
                WideVfsAction::Mapped(wide) => {
                    // SAFETY: Passing translated VFS UTF-16 path to native `CreateFileW`.
                    unsafe {
                        CreateFileW(
                            wide.as_ptr(),
                            dw_desired_access,
                            dw_share_mode,
                            lp_security_attributes.cast(),
                            dw_creation_disposition,
                            dw_flags_and_attributes,
                            h_template_file,
                        )
                    }
                }
                WideVfsAction::PassThrough => {
                    // SAFETY: Standard Win32 `CreateFileA` passthrough.
                    unsafe {
                        CreateFileA(
                            lp_file_name.cast::<u8>(),
                            dw_desired_access,
                            dw_share_mode,
                            lp_security_attributes.cast(),
                            dw_creation_disposition,
                            dw_flags_and_attributes,
                            h_template_file,
                        )
                    }
                }
            },
        )
    }

    unsafe extern "win64" fn hybrid_get_file_attributes_w(lp_file_name: *const u16) -> u32 {
        hle_ffi_guard(u32::MAX, || match resolve_wide_vfs(lp_file_name) {
            WideVfsAction::RejectedTraversal => {
                reject_traversal_error();
                u32::MAX
            }
            WideVfsAction::Mapped(wide) => {
                // SAFETY: Passing translated VFS UTF-16 path to native `GetFileAttributesW`.
                unsafe { GetFileAttributesW(wide.as_ptr()) }
            }
            WideVfsAction::PassThrough => {
                // SAFETY: Standard Win32 `GetFileAttributesW` passthrough.
                unsafe { GetFileAttributesW(lp_file_name) }
            }
        })
    }

    unsafe extern "win64" fn hybrid_get_file_attributes_a(lp_file_name: *const c_char) -> u32 {
        hle_ffi_guard(u32::MAX, || match resolve_ansi_vfs_wide(lp_file_name) {
            WideVfsAction::RejectedTraversal => {
                reject_traversal_error();
                u32::MAX
            }
            WideVfsAction::Mapped(wide) => {
                // SAFETY: Passing translated VFS UTF-16 path to native `GetFileAttributesW`.
                unsafe { GetFileAttributesW(wide.as_ptr()) }
            }
            WideVfsAction::PassThrough => {
                // SAFETY: Standard Win32 `GetFileAttributesA` passthrough.
                unsafe { GetFileAttributesA(lp_file_name.cast::<u8>()) }
            }
        })
    }

    unsafe extern "win64" fn hybrid_get_file_attributes_ex_w(
        lp_file_name: *const u16,
        f_info_level_id: i32,
        lp_file_information: *mut c_void,
    ) -> i32 {
        hle_ffi_guard(0, || match resolve_wide_vfs(lp_file_name) {
            WideVfsAction::RejectedTraversal => {
                reject_traversal_error();
                0
            }
            WideVfsAction::Mapped(wide) => {
                // SAFETY: Passing translated VFS UTF-16 path to native `GetFileAttributesExW`.
                unsafe {
                    GetFileAttributesExW(wide.as_ptr(), f_info_level_id, lp_file_information)
                }
            }
            WideVfsAction::PassThrough => {
                // SAFETY: Standard Win32 `GetFileAttributesExW` passthrough.
                unsafe { GetFileAttributesExW(lp_file_name, f_info_level_id, lp_file_information) }
            }
        })
    }

    unsafe extern "win64" fn hybrid_find_first_file_w(
        lp_file_name: *const u16,
        lp_find_file_data: *mut WIN32_FIND_DATAW,
    ) -> HANDLE {
        hle_ffi_guard(
            INVALID_HANDLE_VALUE,
            || match resolve_wide_vfs(lp_file_name) {
                WideVfsAction::RejectedTraversal => {
                    reject_traversal_error();
                    INVALID_HANDLE_VALUE
                }
                WideVfsAction::Mapped(wide) => {
                    // SAFETY: Passing translated VFS UTF-16 pattern to native `FindFirstFileW`.
                    unsafe { FindFirstFileW(wide.as_ptr(), lp_find_file_data) }
                }
                WideVfsAction::PassThrough => {
                    // SAFETY: Standard Win32 `FindFirstFileW` passthrough.
                    unsafe { FindFirstFileW(lp_file_name, lp_find_file_data) }
                }
            },
        )
    }

    unsafe extern "win64" fn hybrid_find_first_file_a(
        lp_file_name: *const c_char,
        lp_find_file_data: *mut WIN32_FIND_DATAA,
    ) -> HANDLE {
        hle_ffi_guard(INVALID_HANDLE_VALUE, || {
            if let Some(s) = read_ansi_string(lp_file_name)
                && let Some(root) = GUEST_CONTEXT.read().vfs_root.clone()
            {
                match translate_guest_vfs_path(&root, &s) {
                    VfsPathResolution::RejectedTraversal => {
                        reject_traversal_error();
                        return INVALID_HANDLE_VALUE;
                    }
                    VfsPathResolution::Mapped(mapped) => {
                        if let Ok(cstr) = std::ffi::CString::new(mapped.to_string_lossy().as_bytes())
                        {
                            // SAFETY: Passing translated VFS ANSI path to native `FindFirstFileA`.
                            return unsafe {
                                FindFirstFileA(cstr.as_ptr().cast::<u8>(), lp_find_file_data)
                            };
                        }
                        reject_traversal_error();
                        return INVALID_HANDLE_VALUE;
                    }
                    VfsPathResolution::PassThrough => {}
                }
            }
            // SAFETY: Standard Win32 `FindFirstFileA` passthrough.
            unsafe { FindFirstFileA(lp_file_name.cast::<u8>(), lp_find_file_data) }
        })
    }

    unsafe extern "win64" fn hybrid_find_first_file_ex_w(
        lp_file_name: *const u16,
        f_info_level_id: i32,
        lp_find_file_data: *mut c_void,
        f_search_op: i32,
        lp_search_filter: *const c_void,
        dw_additional_flags: u32,
    ) -> HANDLE {
        hle_ffi_guard(
            INVALID_HANDLE_VALUE,
            || match resolve_wide_vfs(lp_file_name) {
                WideVfsAction::RejectedTraversal => {
                    reject_traversal_error();
                    INVALID_HANDLE_VALUE
                }
                WideVfsAction::Mapped(wide) => {
                    // SAFETY: Passing translated VFS UTF-16 pattern to native `FindFirstFileExW`.
                    unsafe {
                        FindFirstFileExW(
                            wide.as_ptr(),
                            f_info_level_id,
                            lp_find_file_data,
                            f_search_op,
                            lp_search_filter,
                            dw_additional_flags,
                        )
                    }
                }
                WideVfsAction::PassThrough => {
                    // SAFETY: Standard Win32 `FindFirstFileExW` passthrough.
                    unsafe {
                        FindFirstFileExW(
                            lp_file_name,
                            f_info_level_id,
                            lp_find_file_data,
                            f_search_op,
                            lp_search_filter,
                            dw_additional_flags,
                        )
                    }
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_resolver_routes_xbox_and_offline_net_without_leaking_to_native() {
        let r = WindowsHybridResolver::new();
        assert!(matches!(
            r.resolve_named("d3d12_xs.dll", "D3D12XboxCreateDevice"),
            HybridResolution::Found {
                provenance: ImportProvenance::XboxShim,
                ..
            }
        ));
        assert!(matches!(
            r.resolve_named("xmem.dll", "XMemAlloc"),
            HybridResolution::Found {
                provenance: ImportProvenance::XboxShim,
                ..
            }
        ));
        assert!(matches!(
            r.resolve_named("xgameruntime.dll", "XSystemGetDeviceType"),
            HybridResolution::Found {
                provenance: ImportProvenance::XboxShim,
                ..
            }
        ));
        assert!(matches!(
            r.resolve_named("xapu.dll", "XApuConnect"),
            HybridResolution::Found {
                provenance: ImportProvenance::XboxShim,
                ..
            }
        ));
        assert!(matches!(
            r.resolve_named("xaudio2_9.dll", "XAudio2Create"),
            HybridResolution::Found {
                provenance: ImportProvenance::XboxShim,
                ..
            }
        ));
        assert!(matches!(
            r.resolve_named("ws2_32.dll", "WSAStartup"),
            HybridResolution::Found {
                provenance: ImportProvenance::OfflineNet,
                ..
            }
        ));
        assert!(matches!(
            r.resolve_named("winhttp.dll", "WinHttpOpen"),
            HybridResolution::Found {
                provenance: ImportProvenance::OfflineNet,
                ..
            }
        ));
        // Unknown export on an offline-net DLL must stay Missing in strict mode (never native!).
        assert_eq!(
            r.resolve_named("ws2_32.dll", "NonExistentNetworkFn"),
            HybridResolution::Missing
        );
    }

    #[test]
    fn vfs_path_translation_maps_console_drives_and_blocks_traversal() {
        let root = Path::new("/tmp/pkg-root");
        assert_eq!(
            translate_guest_vfs_path(root, r"G:\data\levels\test.bin"),
            VfsPathResolution::Mapped(root.join("data").join("levels").join("test.bin"))
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"G:relative\asset.dat"),
            VfsPathResolution::Mapped(root.join("relative").join("asset.dat"))
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"d:/common/cfg.xml"),
            VfsPathResolution::Mapped(root.join("common").join("cfg.xml"))
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"update\patch.rpf"),
            VfsPathResolution::Mapped(root.join("update").join("patch.rpf"))
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"G:\..\secret.txt"),
            VfsPathResolution::RejectedTraversal
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"..\..\Windows\System32\cmd.exe"),
            VfsPathResolution::RejectedTraversal
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"C:\Windows\System32\ntdll.dll"),
            VfsPathResolution::PassThrough
        );
        assert_eq!(
            translate_guest_vfs_path(root, r"\\.\PIPE\foo"),
            VfsPathResolution::PassThrough
        );
    }
}

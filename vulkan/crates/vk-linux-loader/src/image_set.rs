//! Multi-DLL PE32+ image set loader (`PeImageSet`) with cross-DLL import resolution,
//! sequential static TLS slot allocation (`gs:[0x58][tls_index]`), sibling `DllMain` / TLS
//! callback execution, and unified `.pdata` exception lookup.

use std::sync::Arc;

use crate::error::LoadError;
use crate::mapper::{ImportResolver, MapOptions, MappedPeModule};
use crate::mapper_sys::{LoadedModuleTable, normalize_module_name};
use crate::pe::PeImage;
use crate::teb::{GuestTeb, GuestThreadContext, StaticTlsTemplate};

/// Win32 `DLL_PROCESS_ATTACH` notification reason.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// Win32 `DLL_THREAD_ATTACH` notification reason.
pub const DLL_THREAD_ATTACH: u32 = 2;
/// Win32 `DLL_THREAD_DETACH` notification reason.
pub const DLL_THREAD_DETACH: u32 = 3;
/// Win32 `DLL_PROCESS_DETACH` notification reason.
pub const DLL_PROCESS_DETACH: u32 = 0;

struct LoadedEntry {
    name: String,
    normalized_name: String,
    module: Arc<MappedPeModule>,
    is_main: bool,
    initialized: bool,
}

/// Composite resolver checking already-loaded sibling DLL exports BEFORE delegating to an HLE
/// fallback [`ImportResolver`].
struct SiblingFirstResolver<'a> {
    table: &'a LoadedModuleTable,
    fallback: &'a dyn ImportResolver,
}

impl ImportResolver for SiblingFirstResolver<'_> {
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        self.table
            .resolve_export_with_fallback(dll, name, Some(self.fallback))
            .or_else(|| self.fallback.resolve_by_name(dll, name))
    }

    fn resolve_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        self.table
            .resolve_export_by_ordinal_with_fallback(dll, ordinal, Some(self.fallback))
            .or_else(|| self.fallback.resolve_by_ordinal(dll, ordinal))
    }
}

/// Multi-DLL PE32+ loader owning a main executable plus any number of sibling DLLs.
///
/// Resolves cross-DLL imports against already-loaded sibling DLL exports before falling back to
/// the HLE [`ImportResolver`], assigns sequential per-module static TLS indices (`_tls_index` ->
/// `gs:[0x58][i]`), and invokes sibling DLL TLS callbacks and `DllMain(DLL_PROCESS_ATTACH)` cleanly
/// before transferring control to the main executable.
pub struct PeImageSet {
    entries: Vec<LoadedEntry>,
    module_table: Arc<LoadedModuleTable>,
    tls_templates: Vec<StaticTlsTemplate>,
}

impl Default for PeImageSet {
    fn default() -> Self {
        Self::new()
    }
}

impl PeImageSet {
    /// Creates an empty [`PeImageSet`].
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            module_table: Arc::new(LoadedModuleTable::new()),
            tls_templates: Vec::new(),
        }
    }

    /// Loads a sibling DLL (`name`, e.g. `"helper.dll"`), resolving its imports from previously
    /// loaded sibling DLL exports BEFORE falling back to `fallback`.
    pub fn load_dll(
        &mut self,
        name: &str,
        bytes: &[u8],
        fallback: &dyn ImportResolver,
        opts: MapOptions,
    ) -> Result<Arc<MappedPeModule>, LoadError> {
        self.load_module_internal(name, bytes, fallback, opts, false)
    }

    /// Loads the main executable (`name`, e.g. `"app.exe"`), resolving its imports from loaded
    /// sibling DLL exports BEFORE falling back to `fallback`.
    pub fn load_main(
        &mut self,
        name: &str,
        bytes: &[u8],
        fallback: &dyn ImportResolver,
        opts: MapOptions,
    ) -> Result<Arc<MappedPeModule>, LoadError> {
        self.load_module_internal(name, bytes, fallback, opts, true)
    }

    fn load_module_internal(
        &mut self,
        name: &str,
        bytes: &[u8],
        fallback: &dyn ImportResolver,
        opts: MapOptions,
        is_main: bool,
    ) -> Result<Arc<MappedPeModule>, LoadError> {
        let normalized_name = normalize_module_name(name);
        if self.entries.iter().any(|e| e.normalized_name == normalized_name) {
            return Err(LoadError::DuplicateModule {
                name: name.to_string(),
            });
        }

        // Peek TLS presence before allocating a static TLS slot index so modules without `.tls`
        // do not consume slots unnecessarily.
        let has_tls = PeImage::parse(bytes)?.tls.is_some();
        let tls_index = if has_tls {
            self.tls_templates.len() as u32
        } else {
            0
        };

        let composite = SiblingFirstResolver {
            table: &self.module_table,
            fallback,
        };
        let mapped = Arc::new(MappedPeModule::load_with_tls_index(
            bytes, &composite, opts, tls_index,
        )?);

        if has_tls {
            self.tls_templates.push(mapped.tls_template_spec());
        }
        self.module_table.register_named(name, Arc::clone(&mapped));

        if is_main {
            for e in &mut self.entries {
                e.is_main = false;
            }
        }
        self.entries.push(LoadedEntry {
            name: name.to_string(),
            normalized_name,
            module: Arc::clone(&mapped),
            is_main,
            initialized: false,
        });
        Ok(mapped)
    }

    /// Returns the shared [`LoadedModuleTable`] containing every mapped module in this set.
    #[inline]
    pub fn module_table(&self) -> &Arc<LoadedModuleTable> {
        &self.module_table
    }

    /// Returns all collected per-module static TLS templates in `tls_index` order.
    #[inline]
    pub fn tls_templates(&self) -> &[StaticTlsTemplate] {
        &self.tls_templates
    }

    /// Returns the main executable module, if loaded.
    pub fn main_module(&self) -> Option<Arc<MappedPeModule>> {
        self.entries
            .iter()
            .find(|e| e.is_main)
            .map(|e| Arc::clone(&e.module))
    }

    /// Returns all `(name, module)` pairs in load order.
    pub fn modules(&self) -> Vec<(String, Arc<MappedPeModule>)> {
        self.entries
            .iter()
            .map(|e| (e.name.clone(), Arc::clone(&e.module)))
            .collect()
    }

    /// Looks up a loaded module by name (case-insensitive, optional `.dll` suffix).
    pub fn module_by_name(&self, name: &str) -> Option<Arc<MappedPeModule>> {
        let norm = normalize_module_name(name);
        self.entries
            .iter()
            .find(|e| e.normalized_name == norm)
            .map(|e| Arc::clone(&e.module))
    }

    /// Resolves a named export from any loaded module matching `dll`.
    pub fn resolve_export(&self, dll: &str, symbol: &str) -> Option<usize> {
        self.module_table.resolve_export(dll, symbol)
    }

    /// Resolves an ordinal export from any loaded module matching `dll`.
    pub fn resolve_export_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        self.module_table.resolve_export_by_ordinal(dll, ordinal)
    }

    /// Allocates a [`GuestThreadContext`] pre-populated with static TLS blocks for every loaded
    /// module in exact `tls_index` order (`gs:[0x58][tls_index]`).
    pub fn create_thread_context(&self, pid: u64, tid: u64) -> GuestThreadContext {
        let image_base = self
            .main_module()
            .or_else(|| self.entries.first().map(|e| Arc::clone(&e.module)))
            .map_or(0, |m| m.mapped_base() as u64);
        GuestThreadContext::new_with_tls_modules(image_base, pid, tid, &self.tls_templates)
    }

    /// Runs TLS callbacks and `DllMain(DLL_PROCESS_ATTACH)` for every uninitialized sibling DLL
    /// in load order, returning the count of DLLs initialized.
    ///
    /// # Safety
    /// Executes native x86-64 Win64 machine code from every loaded sibling DLL.
    pub unsafe fn initialize_dlls(&mut self, teb: &mut GuestTeb) -> Result<usize, LoadError> {
        let mut count = 0usize;
        for entry in &mut self.entries {
            if entry.is_main || entry.initialized {
                continue;
            }
            // SAFETY: Caller guarantees trusted sibling DLL TLS callbacks obey Win64 ABI.
            unsafe {
                let _ = entry.module.call_tls_callbacks(teb, DLL_PROCESS_ATTACH)?;
            }
            if entry.module.entry_point_rva() != 0 {
                // SAFETY: Caller guarantees trusted sibling `DllMain` obeys Win64 ABI.
                let rc = unsafe { entry.module.call_entry_point(teb, DLL_PROCESS_ATTACH)? };
                if rc == 0 {
                    return Err(LoadError::DllInitFailed {
                        name: entry.name.clone(),
                    });
                }
            }
            entry.initialized = true;
            count += 1;
        }
        Ok(count)
    }

    /// Initializes all pending sibling DLLs, runs the main executable's TLS callbacks, and
    /// invokes the main executable's entry point.
    ///
    /// # Safety
    /// Executes native x86-64 Win64 machine code from all loaded modules in this set.
    pub unsafe fn run_main(&mut self, teb: &mut GuestTeb) -> Result<i32, LoadError> {
        // SAFETY: Propagates caller's safety guarantee to sibling DLL initialization.
        unsafe {
            self.initialize_dlls(teb)?;
        }
        let main = self.main_module().ok_or(LoadError::NoMainModule)?;
        // SAFETY: Caller guarantees trusted main executable TLS callbacks and entry point.
        unsafe {
            let _ = main.call_tls_callbacks(teb, DLL_PROCESS_ATTACH)?;
            main.call_entry_point(teb, DLL_PROCESS_ATTACH)
        }
    }

    /// Runs `DLL_THREAD_ATTACH` TLS callbacks for every loaded module on a newly spawned thread.
    ///
    /// # Safety
    /// Executes native x86-64 Win64 TLS callbacks on the calling thread under `teb`.
    pub unsafe fn call_thread_attach_tls_callbacks(
        &self,
        teb: &mut GuestTeb,
    ) -> Result<usize, LoadError> {
        let mut total = 0usize;
        for entry in &self.entries {
            // SAFETY: Caller guarantees trusted TLS callbacks obey Win64 ABI.
            total += unsafe { entry.module.call_tls_callbacks(teb, DLL_THREAD_ATTACH)? };
        }
        Ok(total)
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
    fn loads_sibling_dll_and_resolves_cross_dll_import_and_multi_tls() {
        // helper.dll: DllMain writes 1 to `.data` and returns 1; exported `GetHelperTlsVal`
        // reads its own `_tls_index` -> `gs:[0x58][idx]` -> first u32 (`0x11223344`).
        let mut dll_b = SyntheticPeBuilder::new();
        dll_b.add_data("dllmain_ran", 4, &0u32.to_le_bytes());
        dll_b.set_tls(&0x1122_3344u32.to_le_bytes(), &[]);
        let dll_plan = dll_b.plan_layout();

        let mut dll_code = Vec::new();
        // DllMain at offset 0: mov dword ptr [rip + dllmain_ran], 1; mov eax, 1; ret
        let flag_disp =
            (i64::from(dll_plan.data_rvas["dllmain_ran"]) - i64::from(dll_plan.text_rva + 10)) as i32;
        dll_code.extend_from_slice(&[0xC7, 0x05]);
        dll_code.extend_from_slice(&flag_disp.to_le_bytes());
        dll_code.extend_from_slice(&1u32.to_le_bytes());
        dll_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);

        // Exported `GetHelperTlsVal` at offset 16:
        let export_off = dll_code.len() as u32;
        let idx_disp = (i64::from(dll_plan.tls_index_rva)
            - i64::from(dll_plan.text_rva + export_off + 6)) as i32;
        dll_code.extend_from_slice(&[0x8B, 0x05]); // mov eax, dword ptr [rip + _tls_index]
        dll_code.extend_from_slice(&idx_disp.to_le_bytes());
        dll_code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x58]
        dll_code.extend_from_slice(&[0x48, 0x8B, 0x0C, 0xC1]); // mov rcx, [rcx + rax*8]
        dll_code.extend_from_slice(&[0x8B, 0x01, 0xC3]); // mov eax, [rcx]; ret

        dll_b.set_text(dll_code, 0);
        dll_b.add_export("GetHelperTlsVal", dll_plan.text_rva + export_off);
        let dll_built = dll_b.build();

        // app.exe: has its own TLS (`0x0000_0005`), imports `helper.dll!GetHelperTlsVal`,
        // returns `GetHelperTlsVal() + app_tls_val`.
        let mut exe_b = SyntheticPeBuilder::new();
        exe_b.add_import("helper.dll", "GetHelperTlsVal");
        exe_b.set_tls(&5u32.to_le_bytes(), &[]);
        let exe_plan = exe_b.plan_layout();
        let iat_rva = exe_plan.iat_rvas[&("helper.dll".to_string(), "GetHelperTlsVal".to_string())];

        let mut exe_code = Vec::new();
        exe_code.extend_from_slice(&[0x53, 0x48, 0x83, 0xEC, 0x20]); // push rbx; sub rsp, 0x20
        let iat_disp =
            (i64::from(iat_rva) - i64::from(exe_plan.text_rva + exe_code.len() as u32 + 6)) as i32;
        exe_code.extend_from_slice(&[0xFF, 0x15]); // call [rip + iat]
        exe_code.extend_from_slice(&iat_disp.to_le_bytes());
        exe_code.extend_from_slice(&[0x89, 0xC3]); // mov ebx, eax
        let exe_idx_disp = (i64::from(exe_plan.tls_index_rva)
            - i64::from(exe_plan.text_rva + exe_code.len() as u32 + 6)) as i32;
        exe_code.extend_from_slice(&[0x8B, 0x05]); // mov eax, [rip + _tls_index]
        exe_code.extend_from_slice(&exe_idx_disp.to_le_bytes());
        exe_code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]);
        exe_code.extend_from_slice(&[0x48, 0x8B, 0x0C, 0xC1]);
        exe_code.extend_from_slice(&[0x03, 0x19]); // add ebx, dword ptr [rcx]
        exe_code.extend_from_slice(&[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]); // mov eax, ebx; epilogue

        exe_b.set_text(exe_code, 0);
        let exe_built = exe_b.build();

        let mut set = PeImageSet::new();
        let opts = MapOptions {
            force_relocate: true,
            ..MapOptions::default()
        };
        let dll_mod = set
            .load_dll("helper.dll", &dll_built.bytes, &EmptyResolver, opts)
            .expect("load helper.dll");
        let exe_mod = set
            .load_main("app.exe", &exe_built.bytes, &EmptyResolver, opts)
            .expect("load app.exe");
        assert_eq!(dll_mod.tls_index(), Some(0));
        assert_eq!(exe_mod.tls_index(), Some(1));

        let mut ctx = set.create_thread_context(100, 200);
        assert_eq!(ctx.tls_slot_count(), 2);
        // SAFETY: Both synthetic PEs were constructed in-test with verified Win64 assembly.
        let result = unsafe { set.run_main(ctx.teb_mut()) }.expect("run_main must succeed");
        assert_eq!(result as u32, 0x1122_3344 + 5);

        // Verify helper.dll's DllMain actually ran and mutated `.data`.
        let flag_ptr = (dll_mod.mapped_base() + dll_plan.data_rvas["dllmain_ran"] as usize) as *const u32;
        // SAFETY: `flag_ptr` is inside `dll_mod`'s live `.data` section.
        assert_eq!(unsafe { flag_ptr.read_unaligned() }, 1);
    }
}

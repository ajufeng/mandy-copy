//! Prepared-copy Windows `LoadLibraryExW` guest PE32+ loader, recursive sidecar DLL mapper,
//! IAT/delay-IAT binder, and RAII execution lifecycle (`WinLoadedModule` + `WinPeImageSet`).

/// Summary of bound IAT and delay-IAT slots for one or more guest PE32+ modules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindReport {
    /// Imports bound to explicit caller overrides.
    pub overrides: usize,
    /// Imports bound to portable Rust Xbox / console-only shims.
    pub xbox_shims: usize,
    /// Imports bound to strictly offline network guard stubs (`ws2_32`, `winhttp`).
    pub offline_net: usize,
    /// Imports bound to thin `kernelbase`/`kernel32` console hooks.
    pub kernel_hooks: usize,
    /// Imports bound to loaded guest sidecar DLLs.
    pub sidecars: usize,
    /// Imports passed straight through to native Windows/Wine DLLs.
    pub native_host: usize,
    /// Imports bound to diagnostic stub thunks under `LogAndStub`.
    pub stubbed: usize,
    /// Deduplicated `"dll!symbol"` labels for stubbed unresolved imports.
    pub stubbed_labels: Vec<String>,
}

impl BindReport {
    /// Merges `other` into `self`.
    pub fn merge(&mut self, other: BindReport) {
        self.overrides += other.overrides;
        self.xbox_shims += other.xbox_shims;
        self.offline_net += other.offline_net;
        self.kernel_hooks += other.kernel_hooks;
        self.sidecars += other.sidecars;
        self.native_host += other.native_host;
        self.stubbed += other.stubbed;
        for label in other.stubbed_labels {
            if !self.stubbed_labels.contains(&label) {
                self.stubbed_labels.push(label);
            }
        }
    }

    /// Total bound slots across all provenances.
    #[inline]
    pub const fn total_bound(&self) -> usize {
        self.overrides
            + self.xbox_shims
            + self.offline_net
            + self.kernel_hooks
            + self.sidecars
            + self.native_host
            + self.stubbed
    }
}

#[cfg(windows)]
mod win_impl {
    use std::collections::HashSet;
    use std::ffi::{CString, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};

    use vk_linux_hle::{is_offline_net_dll, is_xbox_only_dll, normalize_dll_name};
    use vk_linux_loader::{
        DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportModule, ImportSymbol, PeImage,
    };
    use windows_sys::Win32::Foundation::{FreeLibrary, GetLastError, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    use super::BindReport;
    use crate::error::WinLoaderError;
    use crate::hybrid_resolver::{
        HybridResolution, ImportProvenance, ScopedWinGuestContext, WindowsHybridResolver,
    };
    use crate::prepare::{
        PreparedPe, ensure_outside_repo, prepare_pe, publish_if_changed,
    };
    use crate::tls_redirect::{
        TlsThunkBlock, redirect_exe_static_tls, restore_exe_tls_index,
    };

    /// A prepared PE32+ image mapped into the current Windows/Wine process via `LoadLibraryExW`
    /// with RAII cleanup (`FreeLibrary` followed by freeing any near TLS thunk page).
    pub struct WinLoadedModule {
        name: String,
        hmodule: HMODULE,
        prepared_path: PathBuf,
        image: PeImage,
        delay_imports: Vec<ImportModule>,
        is_original_dll: bool,
        tls_assigned_index: u32,
        tls_index_slot_va: usize,
        tls_redirected_sites: usize,
        // Declared strictly AFTER `hmodule` so `FreeLibrary` runs before freeing the thunk page!
        _tls_thunks: Option<TlsThunkBlock>,
        attached: bool,
    }

    // SAFETY: Windows `HMODULE` is a process-wide mapping base address; RAII drop unmaps once.
    unsafe impl Send for WinLoadedModule {}
    // SAFETY: `WinLoadedModule` exposes read-only accessors after load; mutable lifecycle methods
    // require `&mut self`.
    unsafe impl Sync for WinLoadedModule {}

    impl WinLoadedModule {
        /// Publishes `prepared` into `cache_dir` (strictly outside the repository), maps it via
        /// `LoadLibraryExW`, and redirects static TLS index-0 loads if the image was originally an
        /// executable.
        pub fn load(
            name: impl Into<String>,
            prepared: &PreparedPe,
            cache_dir: &Path,
        ) -> Result<Self, WinLoaderError> {
            ensure_outside_repo(cache_dir)?;
            std::fs::create_dir_all(cache_dir).map_err(|source| WinLoaderError::Io {
                context: "creating prepared PE cache directory",
                source,
            })?;
            let path = cache_dir.join(prepared.cache_file_name());
            publish_if_changed(&path, &prepared.bytes)?;

            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `wide` is a NUL-terminated UTF-16 path to a prepared DLL copy with zero entry
            // point, empty import list, and zeroed TLS callbacks, so `LoadLibraryExW` executes zero
            // guest code.
            let hmodule = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
            if hmodule.is_null() {
                let err = std::io::Error::last_os_error();
                return Err(WinLoaderError::LoadLibrary {
                    path,
                    message: err.to_string(),
                });
            }

            let base = hmodule as usize;
            let (tls_assigned_index, tls_index_slot_va, tls_redirected_sites, tls_thunks) =
                if !prepared.is_original_dll {
                    // SAFETY: Image was just mapped by `LoadLibraryExW` and zero guest code has run.
                    match unsafe { redirect_exe_static_tls(base, &prepared.image) } {
                        Ok(Some(res)) => (
                            res.assigned_index,
                            res.index_slot_va,
                            res.patched_sites,
                            Some(res.thunk_block),
                        ),
                        Ok(None) => (0, 0, 0, None),
                        Err(err) => {
                            // SAFETY: Unmap module cleanly on TLS redirect failure.
                            unsafe {
                                let _ = FreeLibrary(hmodule);
                            }
                            return Err(err);
                        }
                    }
                } else {
                    (0, 0, 0, None)
                };

            let name = name.into();
            tracing::info!(
                module = %name,
                base = format_args!("{base:#x}"),
                preferred = format_args!("{:#x}", prepared.image.image_base),
                relocated = (base as u64 != prepared.image.image_base),
                tls_assigned_index,
                tls_redirected_sites,
                "mapped prepared PE32+ via LoadLibraryExW"
            );

            Ok(Self {
                name,
                hmodule,
                prepared_path: path,
                image: prepared.image.clone(),
                delay_imports: prepared.delay_imports.clone(),
                is_original_dll: prepared.is_original_dll,
                tls_assigned_index,
                tls_index_slot_va,
                tls_redirected_sites,
                _tls_thunks: tls_thunks,
                attached: false,
            })
        }

        /// Logical module filename (e.g. `"guest.exe"` or `"sidecar.dll"`).
        #[inline]
        pub fn name(&self) -> &str {
            &self.name
        }

        /// Raw Win32 `HMODULE` (identical to [`Self::mapped_base`]).
        #[inline]
        pub fn hmodule(&self) -> HMODULE {
            self.hmodule
        }

        /// Live mapped base virtual address of this module.
        #[inline]
        pub fn mapped_base(&self) -> usize {
            self.hmodule as usize
        }

        /// Virtual span of the mapped image (`SizeOfImage`).
        #[inline]
        pub fn mapped_len(&self) -> usize {
            self.image.size_of_image as usize
        }

        /// `true` iff Windows/Wine mapped the image away from its preferred `ImageBase`.
        #[inline]
        pub fn is_relocated(&self) -> bool {
            self.mapped_base() as u64 != self.image.image_base
        }

        /// Original `AddressOfEntryPoint` RVA parsed from the unpatched PE.
        #[inline]
        pub fn entry_point_rva(&self) -> u32 {
            self.image.entry_point_rva
        }

        /// Parsed original [`PeImage`] metadata.
        #[inline]
        pub fn image(&self) -> &PeImage {
            &self.image
        }

        /// Delay-load import descriptors parsed from the original image.
        #[inline]
        pub fn delay_imports(&self) -> &[ImportModule] {
            &self.delay_imports
        }

        /// Path of the cached prepared DLL file on disk.
        #[inline]
        pub fn prepared_path(&self) -> &Path {
            &self.prepared_path
        }

        /// OS-assigned TLS index redirected to slot 0 (`0` if none).
        #[inline]
        pub fn tls_assigned_index(&self) -> u32 {
            self.tls_assigned_index
        }

        /// Count of `mov r64, gs:[0x58]` sites rewritten for EXE static TLS index-0 redirection.
        #[inline]
        pub fn tls_redirected_sites(&self) -> usize {
            self.tls_redirected_sites
        }

        /// Returns `true` iff `rva` lies inside an executable (`IMAGE_SCN_MEM_EXECUTE`) section.
        pub fn is_rva_executable(&self, rva: u32) -> bool {
            if rva == 0 || rva >= self.image.size_of_image {
                return false;
            }
            self.image.sections.iter().any(|sec| {
                sec.is_executable()
                    && rva >= sec.virtual_address
                    && rva < sec.virtual_address.saturating_add(sec.mapped_size())
            })
        }

        /// Resolves an exported symbol of this module by ASCII name via native `GetProcAddress`,
        /// falling back to the parsed PE export table (handling non-forwarded data exports cleanly).
        pub fn resolve_export(&self, name: &str) -> Option<usize> {
            if let Ok(cname) = CString::new(name) {
                // SAFETY: `self.hmodule` is a live mapped module and `cname` is NUL-terminated.
                let proc_opt = unsafe { GetProcAddress(self.hmodule, cname.as_ptr().cast::<u8>()) };
                if let Some(proc_fn) = proc_opt {
                    return Some(proc_fn as *const () as usize);
                }
            }
            self.image
                .exports
                .iter()
                .find(|e| e.forwarder.is_none() && e.name.as_deref() == Some(name))
                .and_then(|e| self.mapped_base().checked_add(e.rva as usize))
        }

        /// Resolves and patches every standard IAT and delay-load IAT slot using `resolver`.
        pub fn bind_imports(
            &self,
            resolver: &WindowsHybridResolver,
        ) -> Result<BindReport, WinLoaderError> {
            let mut report = BindReport::default();
            let mut patches: Vec<(u32, usize)> = Vec::new();

            for module in self.image.imports.iter().chain(self.delay_imports.iter()) {
                for thunk in &module.thunks {
                    match resolver.resolve_symbol(&module.dll_name, &thunk.symbol) {
                        HybridResolution::Found {
                            address,
                            provenance,
                        } => {
                            match provenance {
                                ImportProvenance::Override => report.overrides += 1,
                                ImportProvenance::XboxShim => report.xbox_shims += 1,
                                ImportProvenance::OfflineNet => report.offline_net += 1,
                                ImportProvenance::KernelHook => report.kernel_hooks += 1,
                                ImportProvenance::Sidecar => report.sidecars += 1,
                                ImportProvenance::NativeHost => report.native_host += 1,
                                ImportProvenance::Stub => {
                                    report.stubbed += 1;
                                    let sym = match &thunk.symbol {
                                        ImportSymbol::ByName { name, .. } => name.clone(),
                                        ImportSymbol::ByOrdinal(o) => format!("#{o}"),
                                    };
                                    let label = format!("{}!{sym}", module.dll_name);
                                    if !report.stubbed_labels.contains(&label) {
                                        report.stubbed_labels.push(label);
                                    }
                                }
                            }
                            patches.push((thunk.iat_rva, address));
                        }
                        HybridResolution::Missing => {
                            let symbol = match &thunk.symbol {
                                ImportSymbol::ByName { name, .. } => name.clone(),
                                ImportSymbol::ByOrdinal(o) => format!("#{o}"),
                            };
                            return Err(WinLoaderError::UnresolvedImport {
                                dll: module.dll_name.clone(),
                                symbol,
                            });
                        }
                    }
                }
            }

            let base = self.mapped_base();
            let img_len = self.mapped_len();
            for &(rva, address) in &patches {
                let slot_off = rva as usize;
                let in_section = rva >= self.image.size_of_headers
                    && self.image.sections.iter().any(|sec| {
                        rva >= sec.virtual_address
                            && rva
                                .checked_add(8)
                                .is_some_and(|e| e <= sec.virtual_address.saturating_add(sec.mapped_size()))
                    });
                if !in_section || slot_off.checked_add(8).is_none_or(|end| end > img_len) {
                    return Err(WinLoaderError::Prepare(
                        "IAT slot RVA outside mapped PE sections",
                    ));
                }
                let slot_va = base
                    .checked_add(slot_off)
                    .ok_or(WinLoaderError::Prepare("IAT slot VA overflow"))?;
                let slot_ptr = slot_va as *mut u64;
                let mut old_prot = 0u32;
                // SAFETY: `[slot_ptr, slot_ptr + 8)` is verified inside a mapped section of `self`.
                if unsafe {
                    VirtualProtect(slot_ptr.cast::<c_void>(), 8, PAGE_READWRITE, &mut old_prot)
                } == 0
                {
                    // SAFETY: `GetLastError` is valid immediately after failed `VirtualProtect`.
                    let code = unsafe { GetLastError() };
                    return Err(WinLoaderError::VirtualProtect {
                        context: "IAT slot write",
                        code,
                    });
                }
                // SAFETY: Slot is now `PAGE_READWRITE` and inside our mapped module.
                unsafe { slot_ptr.write_unaligned(address as u64) };
                let mut ignored = 0u32;
                // SAFETY: Restoring original protection on the patched IAT slot.
                unsafe {
                    let _ = VirtualProtect(slot_ptr.cast::<c_void>(), 8, old_prot, &mut ignored);
                }
            }

            tracing::info!(
                module = %self.name,
                xbox_shims = report.xbox_shims,
                offline_net = report.offline_net,
                kernel_hooks = report.kernel_hooks,
                sidecars = report.sidecars,
                native_host = report.native_host,
                stubbed = report.stubbed,
                "bound guest PE imports"
            );
            Ok(report)
        }

        /// Executes all original TLS callbacks (`PIMAGE_TLS_CALLBACK`) with `reason`.
        ///
        /// # Safety
        /// Transfers control to guest Win64 machine code. All imports must be bound first.
        pub unsafe fn call_tls_callbacks(&self, reason: u32) -> Result<usize, WinLoaderError> {
            let Some(ref tls) = self.image.tls else {
                return Ok(0);
            };
            let base = self.mapped_base();
            let mut invoked = 0usize;
            for &cb_va in &tls.callback_vas {
                let Some(cb_rva) = cb_va
                    .checked_sub(self.image.image_base)
                    .and_then(|d| u32::try_from(d).ok())
                else {
                    return Err(WinLoaderError::InvalidEntryPoint { rva: 0 });
                };
                if !self.is_rva_executable(cb_rva) {
                    return Err(WinLoaderError::InvalidEntryPoint { rva: cb_rva });
                }
                let target = base + cb_rva as usize;
                type TlsCallbackFn =
                    unsafe extern "win64" fn(*mut c_void, u32, *mut c_void);
                // SAFETY: `cb_rva` was validated inside an executable section of `self`.
                let func: TlsCallbackFn = unsafe { std::mem::transmute(target) };
                // SAFETY: Caller guarantees imports are bound and Win64 ABI trust boundary holds.
                unsafe { func(self.hmodule, reason, std::ptr::null_mut()) };
                invoked += 1;
            }
            Ok(invoked)
        }

        /// Runs TLS callbacks followed by `DllMain(DLL_PROCESS_ATTACH)` for a sidecar DLL.
        ///
        /// # Safety
        /// Transfers control to guest Win64 machine code. Dependencies and imports must be bound.
        pub unsafe fn attach_dll(&mut self) -> Result<bool, WinLoaderError> {
            // SAFETY: Forwarded from caller.
            unsafe { self.call_tls_callbacks(DLL_PROCESS_ATTACH) }?;
            if !self.is_original_dll || self.image.entry_point_rva == 0 {
                self.attached = true;
                return Ok(true);
            }
            let rva = self.image.entry_point_rva;
            if !self.is_rva_executable(rva) {
                return Err(WinLoaderError::InvalidEntryPoint { rva });
            }
            let target = self.mapped_base() + rva as usize;
            type DllMainFn = unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32;
            // SAFETY: `rva` was validated inside an executable section of `self`.
            let dll_main: DllMainFn = unsafe { std::mem::transmute(target) };
            // SAFETY: Forwarded from caller.
            let ok = unsafe { dll_main(self.hmodule, DLL_PROCESS_ATTACH, std::ptr::null_mut()) };
            if ok == 0 {
                return Err(WinLoaderError::DllMainFailed {
                    module: self.name.clone(),
                });
            }
            self.attached = true;
            Ok(true)
        }

        /// Executes the main executable's original Win64 entry point and returns its `i32` exit code.
        ///
        /// # Safety
        /// Transfers control to guest Win64 machine code. All sidecars, imports, and TLS callbacks
        /// must have been initialized first.
        pub unsafe fn call_entry_point(&self) -> Result<i32, WinLoaderError> {
            let rva = self.image.entry_point_rva;
            if rva == 0 || !self.is_rva_executable(rva) {
                return Err(WinLoaderError::InvalidEntryPoint { rva });
            }
            let target = self.mapped_base() + rva as usize;
            type EntryFn = unsafe extern "win64" fn(*mut c_void) -> i32;
            // SAFETY: `rva` was validated non-zero and inside an executable section of `self`.
            let entry: EntryFn = unsafe { std::mem::transmute(target) };
            // SAFETY: Caller guarantees imports, TLS callbacks, and sidecar DLLs are ready.
            Ok(unsafe { entry(std::ptr::null_mut()) })
        }
    }

    impl Drop for WinLoadedModule {
        fn drop(&mut self) {
            if self.attached && self.is_original_dll && self.image.entry_point_rva != 0 {
                let rva = self.image.entry_point_rva;
                if self.is_rva_executable(rva) {
                    let target = self.mapped_base() + rva as usize;
                    type DllMainFn =
                        unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32;
                    // SAFETY: Best-effort `DLL_PROCESS_DETACH` before `FreeLibrary`.
                    unsafe {
                        let dll_main: DllMainFn = std::mem::transmute(target);
                        let _ = dll_main(self.hmodule, DLL_PROCESS_DETACH, std::ptr::null_mut());
                    }
                }
            }
            if !self.hmodule.is_null() {
                if self.tls_index_slot_va != 0 && self.tls_assigned_index != 0 {
                    // SAFETY: Module is still mapped; restoring the OS-assigned `_tls_index`
                    // ensures `FreeLibrary` releases the module's real TLS slot rather than slot 0.
                    unsafe {
                        restore_exe_tls_index(self.tls_index_slot_va, self.tls_assigned_index);
                    }
                }
                // SAFETY: `self.hmodule` was returned by `LoadLibraryExW` and is unmapped once.
                unsafe {
                    let _ = FreeLibrary(self.hmodule);
                }
                self.hmodule = std::ptr::null_mut();
            }
        }
    }

    /// Complete loaded Windows guest PE32+ executable plus dependency-ordered sidecar DLLs.
    pub struct WinPeImageSet {
        // Declared strictly in teardown order: drop guest context first, then main EXE, then
        // sidecar DLLs (dropped in reverse order in `Drop`).
        _guest_ctx: ScopedWinGuestContext,
        main: Option<WinLoadedModule>,
        sidecars: Vec<WinLoadedModule>,
        bind_report: BindReport,
    }

    impl WinPeImageSet {
        /// Loads a main PE32+ executable (and optionally recursive sidecar DLLs from `search_dirs`)
        /// into `cache_dir` using prepared-copy `LoadLibraryExW`, redirects EXE static TLS index 0,
        /// and binds all imports through `resolver`.
        #[allow(clippy::too_many_arguments)]
        pub fn load_executable(
            pe_name: &str,
            pe_bytes: &[u8],
            search_dirs: &[PathBuf],
            cache_dir: &Path,
            resolver: &WindowsHybridResolver,
            vfs_root: Option<PathBuf>,
            load_sidecars: bool,
        ) -> Result<Self, WinLoaderError> {
            Self::load_executable_with_overlay(
                pe_name,
                pe_bytes,
                search_dirs,
                cache_dir,
                resolver,
                vfs_root,
                None,
                load_sidecars,
            )
        }

        /// Loads a main PE32+ executable with both a read-only `--vfs-root` and a scoped writable
        /// `vfs_overlay_root` so guest mutations (`T:`, `S:`, or writable relative paths) are
        /// isolated inside `vfs_overlay_root` and never modify `vfs_root`.
        #[allow(clippy::too_many_arguments)]
        pub fn load_executable_with_overlay(
            pe_name: &str,
            pe_bytes: &[u8],
            search_dirs: &[PathBuf],
            cache_dir: &Path,
            resolver: &WindowsHybridResolver,
            vfs_root: Option<PathBuf>,
            vfs_overlay_root: Option<PathBuf>,
            load_sidecars: bool,
        ) -> Result<Self, WinLoaderError> {
            let prepared_main = prepare_pe(pe_bytes)?;
            let main = WinLoadedModule::load(pe_name, &prepared_main, cache_dir)?;

            let mut sidecars = Vec::new();
            if load_sidecars && !search_dirs.is_empty() {
                let mut seen: HashSet<String> = HashSet::new();
                seen.insert(normalize_dll_name(pe_name));
                discover_and_load_sidecars(
                    main.image(),
                    main.delay_imports(),
                    search_dirs,
                    cache_dir,
                    &mut seen,
                    &mut sidecars,
                )?;
            }

            for sc in &sidecars {
                resolver.register_sidecar(sc.name(), sc.mapped_base());
            }

            let logical_main_path = vfs_root
                .as_ref()
                .map(|root| root.join(pe_name))
                .or_else(|| search_dirs.first().map(|dir| dir.join(pe_name)));
            let guest_ctx = ScopedWinGuestContext::install_with_overlay(
                main.mapped_base(),
                logical_main_path,
                resolver.sidecar_map(),
                vfs_root,
                vfs_overlay_root,
            );

            let mut total_report = BindReport::default();
            for sc in &sidecars {
                total_report.merge(sc.bind_imports(resolver)?);
            }
            total_report.merge(main.bind_imports(resolver)?);

            Ok(Self {
                _guest_ctx: guest_ctx,
                main: Some(main),
                sidecars,
                bind_report: total_report,
            })
        }

        /// Reference to the loaded main executable module.
        pub fn main_module(&self) -> &WinLoadedModule {
            self.main
                .as_ref()
                .expect("WinPeImageSet always holds main module until Drop")
        }

        /// Names of all loaded sidecar DLLs in initialization (dependency-first) order.
        pub fn sidecar_names(&self) -> Vec<String> {
            self.sidecars.iter().map(|s| s.name().to_owned()).collect()
        }

        /// Aggregate import binding telemetry across main executable and sidecars.
        #[inline]
        pub fn bind_report(&self) -> &BindReport {
            &self.bind_report
        }

        /// Runs TLS callbacks and `DllMain(DLL_PROCESS_ATTACH)` for all loaded sidecar DLLs in
        /// dependency order, returning the number of initialized DLLs.
        ///
        /// # Safety
        /// Executes guest Win64 code inside each sidecar DLL.
        pub unsafe fn initialize_sidecars(&mut self) -> Result<usize, WinLoaderError> {
            let mut count = 0usize;
            for sc in &mut self.sidecars {
                // SAFETY: Forwarded from caller; all imports are already bound.
                unsafe { sc.attach_dll() }?;
                count += 1;
            }
            Ok(count)
        }

        /// Executes the main executable's original TLS callbacks with `DLL_PROCESS_ATTACH`.
        ///
        /// # Safety
        /// Executes guest Win64 code.
        pub unsafe fn call_main_tls_callbacks(&self) -> Result<usize, WinLoaderError> {
            // SAFETY: Forwarded from caller.
            unsafe { self.main_module().call_tls_callbacks(DLL_PROCESS_ATTACH) }
        }

        /// Executes the main executable's original entry point and returns its exit code.
        ///
        /// # Safety
        /// Executes guest Win64 code.
        pub unsafe fn call_main_entry_point(&self) -> Result<i32, WinLoaderError> {
            // SAFETY: Forwarded from caller.
            unsafe { self.main_module().call_entry_point() }
        }
    }

    impl Drop for WinPeImageSet {
        fn drop(&mut self) {
            // Unload main EXE first, then sidecar DLLs in reverse initialization order.
            drop(self.main.take());
            while let Some(sc) = self.sidecars.pop() {
                drop(sc);
            }
        }
    }

    fn discover_and_load_sidecars(
        image: &PeImage,
        delay_imports: &[ImportModule],
        search_dirs: &[PathBuf],
        cache_dir: &Path,
        seen: &mut HashSet<String>,
        loaded: &mut Vec<WinLoadedModule>,
    ) -> Result<(), WinLoaderError> {
        for imp in image.imports.iter().chain(delay_imports.iter()) {
            let norm = normalize_dll_name(&imp.dll_name);
            if !seen.insert(norm.clone()) {
                continue;
            }
            // Never load a disk DLL that belongs to our Xbox shims or offline network guards.
            if is_xbox_only_dll(&norm) || is_offline_net_dll(&norm) {
                continue;
            }
            let Some(disk_path) = find_sidecar_case_insensitive(search_dirs, &imp.dll_name) else {
                continue;
            };
            let raw = std::fs::read(&disk_path).map_err(|source| WinLoaderError::Io {
                context: "reading sidecar DLL",
                source,
            })?;
            let prepared = prepare_pe(&raw)?;
            let mod_name = disk_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&imp.dll_name)
                .to_owned();
            let module = WinLoadedModule::load(mod_name, &prepared, cache_dir)?;
            // Recurse before pushing so dependencies initialize before dependents.
            discover_and_load_sidecars(
                module.image(),
                module.delay_imports(),
                search_dirs,
                cache_dir,
                seen,
                loaded,
            )?;
            loaded.push(module);
        }
        Ok(())
    }

    fn find_sidecar_case_insensitive(search_dirs: &[PathBuf], dll_name: &str) -> Option<PathBuf> {
        for dir in search_dirs {
            let direct = dir.join(dll_name);
            if direct.is_file() {
                return Some(direct);
            }
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file()
                        && let Some(fname) = path.file_name().and_then(|n| n.to_str())
                        && fname.eq_ignore_ascii_case(dll_name)
                    {
                        return Some(path);
                    }
                }
            }
        }
        None
    }
}

#[cfg(windows)]
pub use win_impl::{WinLoadedModule, WinPeImageSet};

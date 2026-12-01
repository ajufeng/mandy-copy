//! Native x86-64 PE32+ & multi-DLL sidecar execution host:
//! - On Linux: zero-Wine `vk-linux-loader::PeImageSet` + `vk-linux-hle::LinuxHleResolver` +
//!   `SigsegvGuard` + `VulkanRuntimeHost`.
//! - On Windows / Wine: prepared-copy `LoadLibraryExW` (`vk-win-loader::WinPeImageSet`) +
//!   `WindowsHybridResolver` + `WinVehGuard` + `Win32PageProtectOps` + `VulkanRuntimeHost`.

use std::path::Path;

use vk_diag::{ApiTraceRing, TelemetryRecorder};
use vk_linux_loader::UnresolvedImportPolicy;

use crate::interactive::{InteractiveBackends, InteractiveSession};

/// Default retail physical-frame capacity for live Xbox guest PE execution
/// (`262,144` x 64 KiB = `16 GiB`, configurable via `LEONIDA_VK_MAX_FRAMES`).
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
const DEFAULT_RETAIL_MAX_FRAMES: usize = 262_144;

/// Resolves the physical-frame capacity for live retail execution from `LEONIDA_VK_MAX_FRAMES`,
/// defaulting to [`DEFAULT_RETAIL_MAX_FRAMES`] (16 GiB) while preserving lean unit-test defaults
/// in [`vk_hle_bridge::RuntimeConfig::default`].
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
fn retail_max_frames_from_env() -> usize {
    const MIN_FRAMES: usize = 4_096;
    const MAX_FRAMES: usize = 524_288; // 32 GiB ceiling
    match std::env::var("LEONIDA_VK_MAX_FRAMES") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(v) if v >= MIN_FRAMES => v.min(MAX_FRAMES),
            _ => DEFAULT_RETAIL_MAX_FRAMES,
        },
        Err(_) => DEFAULT_RETAIL_MAX_FRAMES,
    }
}

/// Parameters controlling native x86-64 PE execution.
#[cfg_attr(
    not(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(windows, target_arch = "x86_64")
    )),
    allow(dead_code)
)]
pub(crate) struct NativeExecParams<'a> {
    pub pe_path: &'a Path,
    pub bytes: &'a [u8],
    pub vfs_root: Option<&'a Path>,
    pub unresolved_imports: UnresolvedImportPolicy,
    pub no_sidecars: bool,
}

/// Metrics and telemetry returned after native PE execution completes cleanly.
pub(crate) struct NativeExecOutcome {
    pub entry_exit_code: i32,
    pub tls_callbacks_invoked: usize,
    pub dlls_initialized: usize,
    pub sidecars_loaded: Vec<String>,
    pub stubbed_imports: Vec<String>,
    pub mapped_base: usize,
    pub relocated: bool,
    pub ntsync_backend: String,
    pub backends: InteractiveBackends,
    pub vulkan_runtime_active: bool,
    pub replayed_segments: u64,
    pub composed_presents: u64,
    pub runtime_validation_errors: u64,
    pub media_audio_ticks: u64,
    pub media_input_ticks: u64,
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
struct ScopedGpuBcpackGuard {
    host_state: std::sync::Arc<vk_linux_hle::HleHostState>,
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl ScopedGpuBcpackGuard {
    fn install(
        host_state: &std::sync::Arc<vk_linux_hle::HleHostState>,
        vk_host: &vk_hle_bridge::VulkanRuntimeHost,
    ) -> Option<Self> {
        let helper = std::sync::Arc::clone(vk_host.bcpack_helper()?);
        let sched = vk_host.scheduler_handle();
        let hook: vk_linux_hle::dstorage_queue::GpuBcpackHook =
            std::sync::Arc::new(move |bc_mode, src, dst| {
                match helper.try_decompress_gpu(&sched, bc_mode, src, dst) {
                    Ok(Some(_)) => Some(Ok(())),
                    Ok(None) => None,
                    Err(err) => {
                        tracing::debug!(
                            bc_mode,
                            src_len = src.len(),
                            dst_len = dst.len(),
                            error = %err,
                            "GPU BCPack decode declined/errored; falling back to CPU decoder"
                        );
                        None
                    }
                }
            });
        vk_linux_hle::dstorage_queue::register_gpu_bcpack_hook(host_state, hook);
        Some(Self {
            host_state: std::sync::Arc::clone(host_state),
        })
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl Drop for ScopedGpuBcpackGuard {
    fn drop(&mut self) {
        let _ = vk_linux_hle::dstorage_queue::unregister_gpu_bcpack_hook(&self.host_state);
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
struct ScopedXMemAllocHooksGuard {
    device_state: std::sync::Arc<vk_hle_bridge::DeviceState>,
    host_state: std::sync::Arc<vk_linux_hle::HleHostState>,
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl ScopedXMemAllocHooksGuard {
    fn install_at(
        vk_host: &vk_hle_bridge::VulkanRuntimeHost,
        host_state: &std::sync::Arc<vk_linux_hle::HleHostState>,
        addr: usize,
        base: usize,
        mapped_len: usize,
    ) -> Option<Self> {
        let end = base.checked_add(mapped_len)?;
        let table_end =
            addr.checked_add(std::mem::size_of::<vk_hle_bridge::XMemAllocationHooksTable>())?;
        if addr < base || table_end > end {
            return None;
        }
        let table_ptr = addr as *const vk_hle_bridge::XMemAllocationHooksTable;
        let device_state = std::sync::Arc::clone(&vk_host.device_x().inner.state);
        // SAFETY: `table_ptr` lies inside the mapped main image (which outlives `vk_host`,
        // `host_state`, and this guard), and this RAII guard clears both pointers before teardown.
        unsafe {
            device_state.set_xmem_allocation_hooks(table_ptr);
            host_state.set_xmem_allocation_hooks(table_ptr);
        }
        tracing::info!(
            hooks_va = format_args!("{addr:#x}"),
            "registered title-exported __XMemAllocationHooks__ for D3D12-X & XMem"
        );
        Some(Self {
            device_state,
            host_state: std::sync::Arc::clone(host_state),
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn install(
        vk_host: &vk_hle_bridge::VulkanRuntimeHost,
        host_state: &std::sync::Arc<vk_linux_hle::HleHostState>,
        main_module: &vk_linux_loader::MappedPeModule,
    ) -> Option<Self> {
        let addr = main_module.resolve_export("__XMemAllocationHooks__")?;
        Self::install_at(
            vk_host,
            host_state,
            addr,
            main_module.mapped_base(),
            main_module.mapped_len(),
        )
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    fn install_win(
        vk_host: &vk_hle_bridge::VulkanRuntimeHost,
        host_state: &std::sync::Arc<vk_linux_hle::HleHostState>,
        main_module: &vk_win_loader::WinLoadedModule,
    ) -> Option<Self> {
        let addr = main_module.resolve_export("__XMemAllocationHooks__")?;
        Self::install_at(
            vk_host,
            host_state,
            addr,
            main_module.mapped_base(),
            main_module.mapped_len(),
        )
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl Drop for ScopedXMemAllocHooksGuard {
    fn drop(&mut self) {
        self.device_state.clear_xmem_allocation_hooks();
        self.host_state.clear_xmem_allocation_hooks();
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
struct ScopedOverlayDirGuard {
    path: std::path::PathBuf,
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl Drop for ScopedOverlayDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
struct ScopedMediaRuntimeGuard<'a> {
    interactive: &'a mut InteractiveSession,
    active: bool,
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl<'a> ScopedMediaRuntimeGuard<'a> {
    fn start(
        interactive: &'a mut InteractiveSession,
        host_state: &std::sync::Arc<vk_linux_hle::HleHostState>,
        fps_poller: Option<vk_linux_hle::FpsTitlePoller>,
    ) -> Self {
        interactive.start_media_runtime_with_fps(host_state, fps_poller);
        Self {
            interactive,
            active: true,
        }
    }

    fn stop_and_take_stats(mut self) -> vk_linux_hle::HostMediaStatsSnapshot {
        self.active = false;
        self.interactive.stop_media_runtime()
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
impl Drop for ScopedMediaRuntimeGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.interactive.stop_media_runtime();
        }
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
fn build_retail_runtime_config(interactive: &InteractiveSession) -> vk_hle_bridge::RuntimeConfig {
    use std::fs;
    use std::path::PathBuf;
    use vk_backend::{DeviceSelection, ValidationMode};
    use vk_hle_bridge::RuntimeConfig;

    let half_cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        / 2;
    let avail_ram = vk_pipelines::query_available_host_memory_bytes().unwrap_or(0);
    // On high-RAM hosts (>= 24 GiB available), relax the conservative 512x SPIR-V RAM multiplier
    // (~4x headroom) so multi-core shader compilation saturates up to `half_cores` workers.
    let large_budget = (avail_ram >= 24 * 1024 * 1024 * 1024)
        .then(|| avail_ram.saturating_mul(2));
    let mut rt_cfg = RuntimeConfig {
        app_name: "leonida-vk".to_owned(),
        surface_extent: interactive.surface_extent(),
        validation: ValidationMode::Auto,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        enable_capture_readback: interactive.is_headless()
            || std::env::var(vk_present::ENV_DUMP_FRAMES_DIR)
                .is_ok_and(|v| !v.trim().is_empty()),
        max_frames: retail_max_frames_from_env(),
        compiler_workers: Some(half_cores.clamp(2, 16)),
        large_module_max_inflight: Some(half_cores.clamp(4, 16)),
        large_module_ram_budget_bytes: large_budget,
        ..RuntimeConfig::default()
    };
    if let Some(dir) = std::env::var_os("LEONIDA_VK_CACHE_DIR")
        && !dir.is_empty()
    {
        rt_cfg.cache_root_dir = Some(PathBuf::from(dir));
    }
    if let Some(dir) = std::env::var_os("LEONIDA_SHADERS") {
        let p = PathBuf::from(dir);
        let idx = p.join("index.json");
        if idx.is_file() {
            let is_offline_manifest = fs::read_to_string(&idx)
                .ok()
                .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                .is_some_and(|v| v.get("manifest_version").is_some());
            if is_offline_manifest {
                rt_cfg.offline_spirv_dir = Some(p);
            } else {
                eprintln!(
                    "warning: LEONIDA_SHADERS `{}` is not an OfflineShaderIndex manifest; using OnlineRustSpirvProvider",
                    idx.display()
                );
            }
        }
    }
    rt_cfg
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn execute_native_pe(
    params: &NativeExecParams<'_>,
    interactive: &mut InteractiveSession,
    api_ring: &ApiTraceRing,
    telemetry: &TelemetryRecorder,
) -> Result<NativeExecOutcome, String> {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

    use vk_backend::QueueRole;
    use vk_diag::ApiEventKind;
    use vk_hle_bridge::VulkanRuntimeHost;
    use vk_linux_hle::host_state::current_tid_u32;
    use vk_linux_hle::win32_heap::DEFAULT_PROCESS_HEAP_HANDLE;
    use vk_linux_hle::{HleHostState, LinuxHleResolver};
    use vk_linux_loader::{DLL_PROCESS_ATTACH, MapOptions, PeImageSet};

    static OVERLAY_RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let overlay_seq = OVERLAY_RUN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let overlay_dir = std::env::temp_dir().join(format!(
        "leonida-vk-overlay-{}-{overlay_seq}",
        std::process::id()
    ));
    let _overlay_guard = if fs::create_dir_all(&overlay_dir).is_ok() {
        Some(ScopedOverlayDirGuard { path: overlay_dir })
    } else {
        None
    };

    let host_state = match params.vfs_root {
        Some(root) => HleHostState::with_vfs_root(root)
            .map_err(|e| format!("failed to initialize HleHostState with VFS root: {e}"))?,
        None => HleHostState::new(),
    };
    if let Some(ref guard) = _overlay_guard {
        let _ = host_state.set_writable_overlay_root(&guard.path);
    }
    let ntsync_backend = format!("{:?}", host_state.ntsync_backend());
    let backends = interactive.attach_to_hle_host(&host_state);
    let _hle_guard = host_state.activate();

    let resolver = LinuxHleResolver::new()
        .with_unresolved_policy(params.unresolved_imports)
        .with_api_tracing(true);
    let map_opts = MapOptions {
        unresolved_import_policy: params.unresolved_imports,
        ..MapOptions::default()
    };

    let main_mod_name = params
        .pe_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("guest.exe");

    let mut image_set = if !params.no_sidecars && params.pe_path.is_file() {
        let mut search_dirs: Vec<PathBuf> = Vec::new();
        if let Some(root) = params.vfs_root {
            search_dirs.push(root.to_path_buf());
        }
        PeImageSet::load_executable_with_sidecars_with_options(
            params.pe_path,
            &search_dirs,
            &resolver,
            map_opts,
        )
        .map_err(|e| format!("failed to map PE32+ image set: {e}"))?
    } else {
        let mut set = PeImageSet::new();
        set.load_main(main_mod_name, params.bytes, &resolver, map_opts)
            .map_err(|e| format!("failed to map PE32+ image: {e}"))?;
        set
    };

    let main_module = image_set
        .main_module()
        .ok_or_else(|| "PeImageSet missing main executable after load".to_owned())?;

    // Collect deduplicated summary of any imports bound to diagnostic stub thunks.
    let mut stubbed_imports: Vec<String> = Vec::new();
    for (dll, sym) in resolver
        .unresolved_imports()
        .into_iter()
        .chain(image_set.unresolved_imports())
    {
        let label = format!("{dll}!{sym}");
        if !stubbed_imports.contains(&label) {
            stubbed_imports.push(label);
        }
    }
    if !stubbed_imports.is_empty() {
        tracing::warn!(
            count = stubbed_imports.len(),
            imports = %stubbed_imports.join(", "),
            "bound unresolved PE imports to diagnostic stub thunks (--unresolved-imports=log-and-stub)"
        );
    }

    // Pre-validate entry point executability BEFORE booting Vulkan, starting media threads,
    // or running DllMain/TLS callbacks so malformed PEs fail fast with zero side effects.
    let entry_rva = main_module.entry_point_rva();
    if entry_rva == 0 || !main_module.is_rva_executable(entry_rva) {
        return Err(format!(
            "invalid or non-executable PE entry point RVA {entry_rva:#010x}"
        ));
    }

    // Boot live `VulkanRuntimeHost` attached to the Wayland/Headless `SurfaceHost` and route
    // guest `d3d12_x!D3D12XboxCreateDevice` calls to `vk_host.device_x()`.
    let rt_cfg = build_retail_runtime_config(interactive);
    let vk_host = if interactive.is_headless() {
        VulkanRuntimeHost::new_headless(rt_cfg)
    } else {
        let surface_host = interactive.take_surface_host()?;
        VulkanRuntimeHost::new_with_surface(rt_cfg, surface_host)
    }
    .map_err(|e| format!("failed to boot VulkanRuntimeHost: {e}"))?;

    // Display the package's declared startup splash screen (from `MicrosoftGame.Config` or
    // `appxmanifest.xml`) immediately before guest code runs, holding it across initial all-black
    // title `PresentX` frames until the title draws its first non-black frame.
    if let Some(pkg_dir) = params.vfs_root.or_else(|| params.pe_path.parent())
        && let Some(splash) = vk_present::load_package_splash(pkg_dir)
        && let Err(err) = vk_host.install_package_splash(&splash)
    {
        tracing::warn!(
            pkg_dir = %pkg_dir.display(),
            error = %err,
            "failed to upload/present startup package splash screen"
        );
    }

    // Unify `XMem` physical page tracking with `VulkanRuntimeHost`'s `AddressSpace`.
    // Arm up to 4,096 cold pages per submit so multi-GiB retail XMem heaps settle rapidly into
    // clean `< 25 us` submits instead of rescanning cold pages for thousands of submissions.
    vk_host
        .address_space()
        .set_write_policy(vk_hle_bridge::TitleWritePolicy {
            max_cold_arm_per_submit: 4_096,
            ..vk_hle_bridge::TitleWritePolicy::default()
        });
    host_state.attach_address_space(Arc::clone(vk_host.address_space()));
    // Install async-signal-safe `AddressSpace` write-watch `SIGSEGV` guard BEFORE guest code runs
    // so cold-armed XMem pages restore RW transparently on guest writes (composes cleanly with
    // `_trap_guard` via `vk-os-pal`'s shared refcounted `SIGSEGV` trampoline).
    let _write_watch_guard =
        vk_os_pal::SigsegvGuard::install_for_address_space(Arc::clone(vk_host.address_space()))
            .map_err(|e| format!("failed to install AddressSpace SIGSEGV write-watch guard: {e}"))?;
    vk_host.address_space().set_initial_guard_enabled(true);
    // Register main EXE + all sidecar DLLs (TLS templates, `.pdata`, exports, module handles).
    host_state.register_image_set(&image_set);
    // Install RAII POSIX signal -> Win64 VEH/SEH guest trap bridge (drains in-flight handlers
    // cleanly on drop before `host_state` or `vk_host` tear down).
    let _trap_guard = host_state
        .install_guest_trap_bridge()
        .map_err(|e| format!("failed to install guest trap bridge: {e}"))?;
    // Enable 32-byte Xbox console-extended `CreateDescriptorHeap` tail support for live guest PEs.
    vk_host
        .device_x()
        .inner
        .state
        .set_console_extended_descriptor_heap(true);
    // Route D3D12-X descriptor-heap backing through title-exported `__XMemAllocationHooks__` when
    // present (cleared on drop BEFORE `vk_host` and `image_set` tear down).
    let _xmem_hooks_guard = ScopedXMemAllocHooksGuard::install(&vk_host, &host_state, &main_module);
    // Register Wave 8B GPU Async-Compute BCPack decompression hook for DirectStorage (unregistered
    // on drop BEFORE `vk_host` tears down).
    let _gpu_bcpack_guard = ScopedGpuBcpackGuard::install(&host_state, &vk_host);
    let _d3d12_guard = vk_host.activate_d3d12_device();

    // Create pinned guest thread context with multi-DLL static TLS, real OS stack bounds,
    // `PEB.Ldr` circular module lists (populated by `create_thread_context`), and `PEB.ProcessHeap`.
    let mut thread_ctx = image_set.create_thread_context(
        u64::from(std::process::id()),
        u64::from(current_tid_u32()),
    );
    thread_ctx.set_process_heap(DEFAULT_PROCESS_HEAP_HANDLE as u64);

    // Start live Wave 6C `HostMediaRuntime` background threads under a local panic-safe RAII
    // guard declared strictly AFTER `vk_host`, `_d3d12_guard`, and `thread_ctx` so even on
    // panic unwind the background threads stop & join BEFORE `VulkanRuntimeHost` / `WaylandWindow`
    // tear down.
    let present_handle = vk_host.present_handle().clone();
    let fps_poller: vk_linux_hle::FpsTitlePoller =
        Arc::new(move || present_handle.latest_fps());
    let media_guard = ScopedMediaRuntimeGuard::start(interactive, &host_state, Some(fps_poller));

    let guest_result: Result<(usize, usize, i32), String> = (|| {
        // SAFETY: Native guest execution was explicitly requested via `--execute`, establishing
        // the caller trust boundary that loaded sidecar DLLs obey the Win64 ABI without
        // corrupting host memory. All modules are relocated, IAT-resolved, and strictly W^X.
        let dlls_initialized = unsafe { image_set.initialize_dlls(thread_ctx.teb_mut()) }
            .map_err(|e| format!("sidecar DllMain initialization failed: {e}"))?;

        // SAFETY: Same Win64-ABI trust boundary; `call_tls_callbacks` pre-validates every
        // callback RVA as `PROT_EXEC` and `_hle_guard`, `_d3d12_guard`, `vk_host`, `image_set`,
        // and pinned `thread_ctx` outlive the call.
        let tls_callbacks_invoked = unsafe {
            main_module.call_tls_callbacks(thread_ctx.teb_mut(), DLL_PROCESS_ATTACH)
        }
        .map_err(|e| format!("TLS callback execution failed: {e}"))?;

        // SAFETY: Same Win64-ABI trust boundary; `entry_rva` was pre-validated non-zero and
        // mapped `PROT_EXEC` above while `ScopedGuestGs` installs and restores `GS:`.
        let entry_exit_code = unsafe {
            main_module.call_entry_point(thread_ctx.teb_mut(), DLL_PROCESS_ATTACH)
        }
        .map_err(|e| format!("entry point execution failed: {e}"))?;

        Ok((dlls_initialized, tls_callbacks_invoked, entry_exit_code))
    })();

    // Stop & join `HostMediaRuntime` background threads strictly BEFORE tearing down
    // `VulkanRuntimeHost` and `InteractiveSession` (`WaylandWindow`) so zero UAF can occur.
    let media_stats = media_guard.stop_and_take_stats();

    // Drain live GPU queues & flush any queued `PresentX` frames before collecting metrics.
    let _ = vk_host.wait_idle(Duration::from_secs(5));
    let composed_presents = vk_host.composed_present_count();
    if composed_presents > 0 {
        let _ = vk_host.flush_present();
    }
    let replayed_segments = vk_host.submitter().total_replayed_segments();
    let runtime_validation_errors = vk_host.validation_error_count();
    if runtime_validation_errors > 0 {
        for msg in vk_host.instance().validation_errors() {
            eprintln!("VVL: {msg}");
        }
    }
    drop(_d3d12_guard);
    drop(_gpu_bcpack_guard);
    drop(_xmem_hooks_guard);
    drop(_trap_guard);
    drop(_write_watch_guard);
    drop(vk_host);

    interactive.pump_and_stop(&host_state);

    let (dlls_initialized, tls_callbacks_invoked, entry_exit_code) = guest_result?;
    let sidecars_loaded = image_set.sidecar_names();

    telemetry.inc_submits(replayed_segments.max(1));
    api_ring.push(
        ApiEventKind::SignalFence,
        Some(QueueRole::Direct),
        2,
        [entry_exit_code as u64, tls_callbacks_invoked as u64],
    );

    Ok(NativeExecOutcome {
        entry_exit_code,
        tls_callbacks_invoked,
        dlls_initialized,
        sidecars_loaded,
        stubbed_imports,
        mapped_base: main_module.mapped_base(),
        relocated: main_module.is_relocated(),
        ntsync_backend,
        backends,
        vulkan_runtime_active: true,
        replayed_segments,
        composed_presents,
        runtime_validation_errors,
        media_audio_ticks: media_stats.audio_ticks,
        media_input_ticks: media_stats.input_ticks,
    })
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) fn execute_native_pe(
    params: &NativeExecParams<'_>,
    interactive: &mut InteractiveSession,
    api_ring: &ApiTraceRing,
    telemetry: &TelemetryRecorder,
) -> Result<NativeExecOutcome, String> {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

    use vk_backend::QueueRole;
    use vk_diag::ApiEventKind;
    use vk_hle_bridge::VulkanRuntimeHost;
    use vk_linux_hle::HleHostState;
    use vk_win_loader::{WinPeImageSet, WindowsHybridResolver, default_cache_dir};

    static OVERLAY_RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let overlay_seq = OVERLAY_RUN_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let overlay_dir = std::env::temp_dir().join(format!(
        "leonida-vk-overlay-{}-{overlay_seq}",
        std::process::id()
    ));
    let _overlay_guard = if fs::create_dir_all(&overlay_dir).is_ok() {
        Some(ScopedOverlayDirGuard { path: overlay_dir })
    } else {
        None
    };

    let host_state = match params.vfs_root {
        Some(root) => HleHostState::with_vfs_root(root)
            .map_err(|e| format!("failed to initialize HleHostState with VFS root: {e}"))?,
        None => HleHostState::new(),
    };
    if let Some(ref guard) = _overlay_guard {
        let _ = host_state.set_writable_overlay_root(&guard.path);
    }
    let ntsync_backend = format!("{:?}", host_state.ntsync_backend());
    let backends = interactive.attach_to_hle_host(&host_state);
    let win_ext = interactive.surface_extent();
    host_state.set_display_extent(win_ext.width, win_ext.height);
    tracing::info!(
        presentation = backends.presentation_mode.as_str(),
        audio = backends.audio_backend.as_str(),
        input = backends.input_backend.as_str(),
        width = win_ext.width,
        height = win_ext.height,
        "attached Windows interactive host backends"
    );
    // Activate both thread-local and process-wide weak host bindings so native Win32
    // `CreateThread` workers spawned by the guest also reach `host_state` in Xbox shims.
    let _hle_guard = host_state.activate();
    let _proc_hle_guard = host_state.activate_process_wide();

    let resolver = WindowsHybridResolver::new()
        .with_unresolved_policy(params.unresolved_imports)
        .with_vfs_hooks(params.vfs_root.is_some());

    let main_mod_name = params
        .pe_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("guest.exe");

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(parent) = params.pe_path.parent()
        && !parent.as_os_str().is_empty()
    {
        search_dirs.push(parent.to_path_buf());
    }
    if let Some(root) = params.vfs_root {
        let root_buf = root.to_path_buf();
        if !search_dirs.contains(&root_buf) {
            search_dirs.push(root_buf);
        }
    }

    let cache_dir = default_cache_dir();
    let mut image_set = WinPeImageSet::load_executable_with_overlay(
        main_mod_name,
        params.bytes,
        &search_dirs,
        &cache_dir,
        &resolver,
        params.vfs_root.map(Path::to_path_buf),
        _overlay_guard.as_ref().map(|g| g.path.clone()),
        !params.no_sidecars,
    )
    .map_err(|e| format!("failed to map Windows PE32+ image set: {e}"))?;

    let stubbed_imports = image_set.bind_report().stubbed_labels.clone();
    if !stubbed_imports.is_empty() {
        tracing::warn!(
            count = stubbed_imports.len(),
            imports = %stubbed_imports.join(", "),
            "bound unresolved PE imports to diagnostic stub thunks (--unresolved-imports=log-and-stub)"
        );
    }

    // Pre-validate entry point executability BEFORE booting Vulkan or running guest code.
    let entry_rva = image_set.main_module().entry_point_rva();
    if entry_rva == 0 || !image_set.main_module().is_rva_executable(entry_rva) {
        return Err(format!(
            "invalid or non-executable PE entry point RVA {entry_rva:#010x}"
        ));
    }

    // Boot live `VulkanRuntimeHost` (`Win32SurfaceHost` or headless; uses `Win32PageProtectOps`
    // via `vk_os_pal::HostPageProtectOps` inside `AddressSpace`).
    let rt_cfg = build_retail_runtime_config(interactive);
    let vk_host = if interactive.is_headless() {
        VulkanRuntimeHost::new_headless(rt_cfg)
    } else {
        let surface_host = interactive.take_surface_host()?;
        VulkanRuntimeHost::new_with_surface(rt_cfg, surface_host)
    }
    .map_err(|e| format!("failed to boot VulkanRuntimeHost: {e}"))?;

    // Display the package's declared startup splash screen before guest code runs.
    if let Some(pkg_dir) = params.vfs_root.or_else(|| params.pe_path.parent())
        && let Some(splash) = vk_present::load_package_splash(pkg_dir)
        && let Err(err) = vk_host.install_package_splash(&splash)
    {
        tracing::warn!(
            pkg_dir = %pkg_dir.display(),
            error = %err,
            "failed to upload/present startup package splash screen"
        );
    }

    vk_host
        .address_space()
        .set_write_policy(vk_hle_bridge::TitleWritePolicy {
            max_cold_arm_per_submit: 4_096,
            ..vk_hle_bridge::TitleWritePolicy::default()
        });
    host_state.attach_address_space(Arc::clone(vk_host.address_space()));
    let _write_watch_guard =
        vk_os_pal::WinVehGuard::install_for_address_space(Arc::clone(vk_host.address_space()))
            .map_err(|e| format!("failed to install Windows VEH AddressSpace write-watch guard: {e}"))?;
    vk_host.address_space().set_initial_guard_enabled(true);

    // Enable 32-byte Xbox console-extended `CreateDescriptorHeap` tail support for live guest PEs.
    vk_host
        .device_x()
        .inner
        .state
        .set_console_extended_descriptor_heap(true);
    let _xmem_hooks_guard =
        ScopedXMemAllocHooksGuard::install_win(&vk_host, &host_state, image_set.main_module());
    let _gpu_bcpack_guard = ScopedGpuBcpackGuard::install(&host_state, &vk_host);
    let _d3d12_guard = vk_host.activate_d3d12_device();

    // Start live Win32 window + XInput + 48 kHz XAudio2 -> WASAPI background threads under a
    // panic-safe RAII guard declared after `vk_host` and `_d3d12_guard`.
    let present_handle = vk_host.present_handle().clone();
    let fps_poller: vk_linux_hle::FpsTitlePoller =
        Arc::new(move || present_handle.latest_fps());
    let media_guard = ScopedMediaRuntimeGuard::start(interactive, &host_state, Some(fps_poller));

    let guest_result: Result<(usize, usize, i32), String> = (|| {
        // SAFETY: Native guest execution was explicitly requested via `--execute`; all sidecars
        // and the main EXE are mapped via prepared-copy `LoadLibraryExW` with bound IATs.
        let dlls_initialized = unsafe { image_set.initialize_sidecars() }
            .map_err(|e| format!("sidecar DllMain initialization failed: {e}"))?;

        // SAFETY: Same Win64-ABI trust boundary; TLS callbacks are pre-validated executable.
        let tls_callbacks_invoked = unsafe { image_set.call_main_tls_callbacks() }
            .map_err(|e| format!("TLS callback execution failed: {e}"))?;

        // SAFETY: Same Win64-ABI trust boundary; entry point RVA was pre-validated executable.
        let entry_exit_code = unsafe { image_set.call_main_entry_point() }
            .map_err(|e| format!("entry point execution failed: {e}"))?;

        Ok((dlls_initialized, tls_callbacks_invoked, entry_exit_code))
    })();

    let media_stats = media_guard.stop_and_take_stats();

    let _ = vk_host.wait_idle(Duration::from_secs(5));
    let composed_presents = vk_host.composed_present_count();
    if composed_presents > 0 {
        let _ = vk_host.flush_present();
    }
    let replayed_segments = vk_host.submitter().total_replayed_segments();
    let runtime_validation_errors = vk_host.validation_error_count();
    if runtime_validation_errors > 0 {
        for msg in vk_host.instance().validation_errors() {
            eprintln!("VVL: {msg}");
        }
    }
    drop(_d3d12_guard);
    drop(_gpu_bcpack_guard);
    drop(_xmem_hooks_guard);
    drop(_write_watch_guard);
    drop(vk_host);

    interactive.pump_and_stop(&host_state);

    let (dlls_initialized, tls_callbacks_invoked, entry_exit_code) = guest_result?;
    let sidecars_loaded = image_set.sidecar_names();
    let mapped_base = image_set.main_module().mapped_base();
    let relocated = image_set.main_module().is_relocated();

    telemetry.inc_submits(replayed_segments.max(1));
    api_ring.push(
        ApiEventKind::SignalFence,
        Some(QueueRole::Direct),
        2,
        [entry_exit_code as u64, tls_callbacks_invoked as u64],
    );

    Ok(NativeExecOutcome {
        entry_exit_code,
        tls_callbacks_invoked,
        dlls_initialized,
        sidecars_loaded,
        stubbed_imports,
        mapped_base,
        relocated,
        ntsync_backend,
        backends,
        vulkan_runtime_active: true,
        replayed_segments,
        composed_presents,
        runtime_validation_errors,
        media_audio_ticks: media_stats.audio_ticks,
        media_input_ticks: media_stats.input_ticks,
    })
}

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
)))]
pub(crate) fn execute_native_pe(
    _params: &NativeExecParams<'_>,
    _interactive: &mut InteractiveSession,
    _api_ring: &ApiTraceRing,
    _telemetry: &TelemetryRecorder,
) -> Result<NativeExecOutcome, String> {
    Err(
        "native PE execution (`--execute`) requires Linux x86-64 or Windows x86-64".to_owned(),
    )
}

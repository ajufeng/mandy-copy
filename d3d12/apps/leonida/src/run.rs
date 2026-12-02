use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "LEONIDA_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use leonida_hle::{HleResolver, HostPolicy};
    use leonida_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    if execute {
        check_cpu_features()?;
    }
    // A title that relaunched itself: the old process must be gone first.
    leonida_hle::modules::lifecycle::wait_for_previous();
    let cfg = leonida_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = leonida_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    match leonida_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let images = cfg.cache_subdir("images")?;
    leonida_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = leonida_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let image_name = prepared.file_name();
    drop(prepared);
    drop(original);
    leonida_hle::runtime::set_main_image(image.base());
    // Where the Lua mods' memory scan looks (`LEONIDA_LUA=0`: nothing reads it).
    leonida_lua::set_image(image.base(), image.info().size_of_image as usize);
    leonida_hle::runtime::set_image_path(image.base(), exe);
    // The Teleport page and `leonida.teleport` (player.rs).
    crate::player::install(image.base(), image.info().size_of_image as usize);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = leonida_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    leonida_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    leonida_hle::modules::files::mount_at('T', &temp);
    leonida_hle::runtime::set_title(leonida_hle::runtime::Title { storage, ..title });
    leonida_hle::console::set(match console {
        Console::SeriesX => leonida_hle::console::Console::SeriesX,
        Console::SeriesS => leonida_hle::console::Console::SeriesS,
    });
    println!("console        {}", leonida_hle::console::current().name());
    let dlls = leonida_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        if name.eq_ignore_ascii_case(leonida_hle::modules::ffx::LOADER)
            && let Some(real) = dll.export("ffxDispatch")
        {
            leonida_hle::modules::ffx::set_real_dispatch(real);
        }
        if name.eq_ignore_ascii_case(leonida_hle::modules::ffx::LOADER)
            && let Some(real) = dll.export("ffxCreateContext")
        {
            leonida_hle::modules::ffx::set_real_create(real);
        }
        println!("title dll      {name} at {:#x}", dll.base());
        leonida_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor Leonida provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (Grand Theft Auto VI 1.0.2.1 at +0x2237178 during
        // System Init, #930) with nothing saying why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // `LEONIDA_SKIP_BINK=1|all`: the title's Bink exports go through the
    // movie skipper (`leonida_hle::modules::bink`); unset, they are bound as
    // before. Beneath `TakeDispatch`, which only looks at the FidelityFX DLL.
    let with_dlls = leonida_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    // `LEONIDA_UPSCALE=stretch|dlss`: the upscale dispatch is ours
    // (`leonida_hle::modules::ffx`: DLSS, or a plain stretch) instead of the title's
    // own FidelityFX passes, which are slow translated on 32-lane hosts; the
    // rest of that DLL stays the title's. Unset: the title's own, as before.
    // The title upscales with FidelityFX on Series S, and on the other consoles
    // when the loader makes it (`LEONIDA_FSR_UPSCALER=1`, leonida-loader's hooks.rs).
    struct TakeDispatch<'a>(&'a dyn leonida_loader::ImportResolver, bool, bool);
    impl leonida_loader::ImportResolver for TakeDispatch<'_> {
        fn resolve(&self, dll: &str, symbol: &leonida_pe::ImportSymbol) -> leonida_loader::Resolution {
            let named = |wanted: &str| {
                dll.eq_ignore_ascii_case(leonida_hle::modules::ffx::LOADER)
                    && matches!(symbol, leonida_pe::ImportSymbol::Name { name, .. } if name == wanted)
            };
            if self.1 && named("ffxDispatch") {
                return leonida_loader::Resolution::Found {
                    address: leonida_hle::modules::ffx::dispatch_address(),
                    provenance: leonida_loader::Provenance::Hle,
                };
            }
            // With the dispatch ours, the context is only asked its queries: made of the sizes
            // the title's upscaler ships (`ffx::create`).
            if self.1 && self.2 && named("ffxCreateContext") {
                return leonida_loader::Resolution::Found {
                    address: leonida_hle::modules::ffx::create_address(),
                    provenance: leonida_loader::Provenance::Hle,
                };
            }
            self.0.resolve(dll, symbol)
        }
    }
    let fsr_asked = std::env::var_os("LEONIDA_FSR_UPSCALER").is_some_and(|v| v == "1")
        && std::env::var_os("LEONIDA_OWN_UPSCALER").is_none_or(|v| v == "0");
    let take = (leonida_hle::console::current() == leonida_hle::console::Console::SeriesS || fsr_asked)
        && std::env::var_os("LEONIDA_UPSCALE").is_some_and(|v| v == "stretch" || v == "dlss");
    if take {
        println!("upscale        the title's ffxDispatch is ours (LEONIDA_UPSCALE=stretch|dlss)");
    }
    let has_create = dlls.iter().any(|(name, dll)| {
        name.eq_ignore_ascii_case(leonida_hle::modules::ffx::LOADER) && dll.export("ffxCreateContext").is_some()
    });
    show(&exe_name, image.bind_imports(&TakeDispatch(&with_dlls, take, has_create), policy)?);
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { leonida_loader::write_sites::apply_asked(&image_name, image.base(), size) };
    }
    // The trainer menu's game actions (`LEONIDA_GAME_ACTIONS=1`, game_actions.rs): the title's cheat update,
    // once a frame, goes through the runtime, which does there what the menu asks.
    // What the player is in, for the keyboard and mouse layout (player_context.rs): read only, with or without
    // the game actions.
    if execute {
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        let found = unsafe { crate::game_actions::install(image.base(), image.info()) };
        // SAFETY: as above.
        unsafe { crate::player_context::install(image.base(), image.info(), found.as_ref()) };
    }
    // Renderer port #2 (LEONIDA_PORT_DESCRIPTORS=1): the title's stores of descriptor records tell the layer their
    // slots. Only the 1.0.2.1 executable, each store's bytes checked as well.
    #[cfg(windows)]
    if execute && leonida_gpu::port_descriptors::wanted() {
        use leonida_loader::descriptor_sites::{Hooked, SITES, apply};
        if image.is_build_1_0_2_1() {
            let size = image.info().size_of_image as usize;
            // SAFETY: the image stays mapped, nothing of it has run yet, and the marks are a static.
            let done = unsafe { apply(image.base(), size, leonida_gpu::port_descriptors::marks_address(), &SITES) };
            let patched = done.iter().filter(|d| **d == Hooked::Done).count();
            println!("renderer port 2: {patched} of {} descriptor record stores of the title patched", SITES.len());
            // A store left unpatched is a writer nothing tells of: then the page route stays, as before.
            if patched == SITES.len() {
                leonida_gpu::port_descriptors::hooked(image.base(), size, patched);
            } else {
                println!("renderer port 2: not every store was patched; the heap's changed pages are looked at as before");
            }
        } else {
            println!("renderer port 2: not the 1.0.2.1 executable; no descriptor record store patched");
        }
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    leonida_loader::report_crashes();
    leonida_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    leonida_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    leonida_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // Experimental: native mod DLLs (a script hook, say) are told where the title is mapped, before
    // any title code runs.
    load_native_mods(image.base(), image.info().size_of_image as u64, exe);
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The folder native mod DLLs are loaded from: the one `LEONIDA_NATIVE_MODS` names, else
/// `%LOCALAPPDATA%\leonida\native-mods`, else none. The title's own folder is never a default: its
/// DLLs are the title's, not mods. That is why this is given no path to the exe.
#[cfg(any(windows, test))]
fn native_mods_dir(
    from_env: Option<std::ffi::OsString>,
    local_app_data: Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    from_env.map(std::path::PathBuf::from).or_else(|| {
        local_app_data.map(|d| std::path::PathBuf::from(d).join("leonida").join("native-mods"))
    })
}

/// Whether a path is named like a native mod: a `.dll`, in any case.
#[cfg(any(windows, test))]
fn is_native_mod_dll(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("dll"))
}

/// The mod DLLs of `dir` (files only, not its sub-folders), in name order. No folder, or one that
/// cannot be read, is no mods.
#[cfg(any(windows, test))]
fn native_mod_paths(dir: Option<&Path>) -> Vec<std::path::PathBuf> {
    let mut dlls: Vec<std::path::PathBuf> = dir
        .and_then(|dir| std::fs::read_dir(dir).ok())
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && is_native_mod_dll(path))
        .collect();
    dlls.sort();
    dlls
}

/// Experimental, may change between releases. Loads every `.dll` of
/// `%LOCALAPPDATA%\leonida\native-mods` (or of the folder `LEONIDA_NATIVE_MODS` names), by name,
/// and calls `victory_on_title_mapped(&TitleInfo)` in each one that exports it, once the title is
/// mapped and before any title code runs. A DLL that does not load is logged and left out. One that
/// loads but has no such export stays loaded (its `DllMain` has run) and is not called; one whose
/// callback returns nonzero stays loaded too, with the value logged. The title runs on in every
/// case. A mod runs inside the process with full access: only put DLLs there that you trust, and
/// say so when you report a crash.
#[cfg(windows)]
fn load_native_mods(base: usize, size: u64, exe: &Path) {
    use std::os::windows::ffi::OsStrExt;

    /// Experimental: this struct and the callback may change between releases.
    #[repr(C)]
    struct TitleInfo {
        struct_size: u32,
        version: u32,
        image_base: *mut core::ffi::c_void,
        image_size: u64,
        exe_path: *const u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut core::ffi::c_void;
        fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> *mut core::ffi::c_void;
    }
    let dir = native_mods_dir(
        std::env::var_os("LEONIDA_NATIVE_MODS"),
        std::env::var_os("LOCALAPPDATA"),
    );
    let dlls = native_mod_paths(dir.as_deref());
    // An absolute path, so a mod can find files beside the title's exe. Kept for the whole run.
    let exe_abs = std::path::absolute(exe).unwrap_or_else(|_| exe.to_path_buf());
    let exe_w: &'static [u16] = Vec::leak(exe_abs.as_os_str().encode_wide().chain([0]).collect());
    let mut report = Vec::new();
    let mut loaded = Vec::new();
    for dll in dlls {
        let name = dll.file_name().map_or_else(
            || dll.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        let path_w: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
        // The mod itself is found by its full path; what it imports is found by the standard search
        // order (the runtime's own folder, the system folders, the current folder, PATH), not in the
        // mod's folder. docs/native-mods.md says so.
        // SAFETY: a NUL-terminated path that outlives the call.
        let module = unsafe { LoadLibraryW(path_w.as_ptr()) };
        if module.is_null() {
            let why = std::io::Error::last_os_error();
            report.push(format!("Mod {name} did not load ({why}): running without it."));
            continue;
        }
        loaded.push(name.clone());
        // SAFETY: a NUL-terminated name and a loaded module.
        let entry = unsafe { GetProcAddress(module, c"victory_on_title_mapped".as_ptr().cast()) };
        if entry.is_null() {
            report.push(format!(
                "Mod {name} loaded; it has no victory_on_title_mapped export, so it was not called."
            ));
            continue;
        }
        let info = TitleInfo {
            struct_size: size_of::<TitleInfo>() as u32,
            version: 1,
            image_base: base as *mut _,
            image_size: size,
            exe_path: exe_w.as_ptr(),
        };
        // SAFETY: the export's documented signature; `info` outlives the call.
        let entry: unsafe extern "C" fn(*const TitleInfo) -> i32 =
            unsafe { std::mem::transmute(entry) };
        let rc = unsafe { entry(&info) };
        report.push(format!("Mod {name} loaded, told of the mapped title: returned {rc}."));
    }
    // Reports from a modded run have to say so.
    println!(
        "Mods: {}",
        if loaded.is_empty() { "none".to_owned() } else { loaded.join(", ") }
    );
    for line in report {
        println!("{line}");
    }
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &leonida_loader::LoadedImage, cfg: &leonida_core::Config) {
    leonida_loader::dump_stacks_on_schedule();
    leonida_loader::profile_on_schedule(leonida_hle::frame_phase);
    leonida_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    // `LEONIDA_NATIVE_SCAN=<seconds>`: looks for the script engine's handler tables (docs/mod-menu.md).
    crate::native_scan::start(image.base(), image.info());
    // `LEONIDA_FIND_PLAYER=<start s>,<seconds>`: finds the player's position in memory (player_find.rs).
    crate::player_find::start(image.base(), image.info());
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `LEONIDA_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("LEONIDA_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    leonida_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `LEONIDA_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("LEONIDA_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva + 4 <= size)
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("Leonida: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `LEONIDA_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (Grand Theft Auto VI: 30 s) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("LEONIDA_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &leonida_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !leonida_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: leonida_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: leonida_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, leonida_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, leonida_loader::BindReport),
    ) -> Result<Option<usize>> {
        use leonida_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = leonida_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = leonida_hle::HleResolver::new(self.host.clone());
                let old = leonida_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = leonida_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: the Bink imports of DLLs loaded later go
                // through the movie skipper too (`LEONIDA_SKIP_BINK`).
                let resolver = leonida_hle::modules::bink::SkipMovies { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod native_mod_tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    use super::{is_native_mod_dll, native_mod_paths, native_mods_dir};

    fn os(s: &str) -> Option<OsString> {
        Some(OsString::from(s))
    }

    /// A scratch folder that goes away with the test, even a failing one.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("leonida-native-mods-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn the_default_folder_is_leonida_native_mods_under_local_app_data() {
        let expected = PathBuf::from("LOCAL").join("leonida").join("native-mods");
        assert_eq!(native_mods_dir(None, os("LOCAL")), Some(expected));
    }

    #[test]
    fn the_environment_override_wins_over_the_default() {
        assert_eq!(
            native_mods_dir(os("elsewhere"), os("LOCAL")),
            Some(PathBuf::from("elsewhere"))
        );
        // Without a LOCALAPPDATA to fall back on, the override still names the folder.
        assert_eq!(native_mods_dir(os("elsewhere"), None), Some(PathBuf::from("elsewhere")));
    }

    #[test]
    fn no_override_and_no_local_app_data_is_no_folder() {
        assert_eq!(native_mods_dir(None, None), None);
    }

    #[test]
    fn the_titles_folder_is_never_the_default() {
        // The helper is given no path to the exe, so the title's folder cannot be a fallback: a change
        // that wants one has to change this signature, and with it these tests. What it can return is
        // what the environment names, or the folder under LOCALAPPDATA, and nothing for neither.
        let title_dir = PathBuf::from("C:/Games/Title");
        for (from_env, local) in [(None, None), (None, os("C:/Users/me/AppData/Local"))] {
            let dir = native_mods_dir(from_env, local);
            assert!(
                dir.as_deref().is_none_or(|d| !d.starts_with(&title_dir)),
                "{dir:?}"
            );
        }
        assert_eq!(native_mods_dir(None, None), None);
    }

    #[test]
    fn only_dll_names_count_in_any_case() {
        for yes in ["a.dll", "A.DLL", "mod.Dll", "dir/with.dots.dll"] {
            assert!(is_native_mod_dll(Path::new(yes)), "{yes}");
        }
        for no in ["a.exe", "a.dll.bak", "a.dll.txt", "dll", ".dll", "a.dl", "a"] {
            assert!(!is_native_mod_dll(Path::new(no)), "{no}");
        }
    }

    #[test]
    fn an_absent_folder_or_none_is_no_mods() {
        assert!(native_mod_paths(None).is_empty());
        let scratch = Scratch::new("absent");
        assert!(native_mod_paths(Some(&scratch.0.join("not-there"))).is_empty());
        // A path that is a file, not a folder, cannot be listed either.
        let file = scratch.0.join("file.dll");
        std::fs::write(&file, b"").unwrap();
        assert!(native_mod_paths(Some(&file)).is_empty());
    }

    #[test]
    fn the_folder_lists_its_dlls_by_name_and_nothing_else() {
        let scratch = Scratch::new("listing");
        for name in ["b.dll", "a.dll", "notes.txt", "c.exe", "d.dll.bak"] {
            std::fs::write(scratch.0.join(name), b"").unwrap();
        }
        // A folder named like a DLL is not one, and a DLL below the folder is not looked at.
        std::fs::create_dir(scratch.0.join("folder.dll")).unwrap();
        std::fs::write(scratch.0.join("folder.dll").join("inner.dll"), b"").unwrap();
        let names: Vec<_> = native_mod_paths(Some(&scratch.0))
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["a.dll", "b.dll"]);
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}

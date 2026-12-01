//! [`LinuxHleResolver`] implementing [`vk_linux_loader::ImportResolver`] to bind PE32+
//! imports (`kernelbase`, `kernel32`, `ntdll`, `xmem`, `d3d12_x`, `dstorage`, `dstorage_xs`,
//! `xgameruntime`, `xboxbvhbuilder`, `xinput*`, `gameinput`, `xaudio2*`, `ucrtbase`,
//! `api-ms-win-crt-*`, `vcruntime140`, `bcrypt`, offline `ws2_32` / `winhttp`) directly to native
//! `extern "win64"` Rust shims, with optional [`UnresolvedImportPolicy::LogAndStub`] bring-up mode.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_linux_loader::{ImportResolver, UnresolvedImportPolicy, unresolved_import_stub_thunk};

use crate::d3d12_bridge;
use crate::dstorage;
use crate::gameinput_evdev;
use crate::host_state::normalize_dll_name;
use crate::kernelbase;
use crate::ntdll;
use crate::seh_unwind;
use crate::threads;
use crate::win32_crt;
use crate::win32_fs_crt;
use crate::win32_heap;
use crate::win32_net_offline;
use crate::win32_resolve_tables;
use crate::win32_sync;
use crate::xaudio2;
use crate::xgameruntime;
use crate::xmem;

/// `xgameruntime!XSystemGetDeviceType` (`extern "win64"`).
pub use crate::xgameruntime::XSystemGetDeviceType as xsystem_get_device_type;
/// `xgameruntime!XGameRuntimeInitialize` (`extern "win64"`).
pub use crate::xgameruntime::XGameRuntimeInitialize as xgame_runtime_initialize;
/// `xgameruntime!XGameRuntimeUninitialize` (`extern "win64"`).
pub use crate::xgameruntime::XGameRuntimeUninitialize as xgame_runtime_uninitialize;

/// Native Linux x86-64 PE import resolver binding Win32/Xbox/UCRT DLLs to `extern "win64"` shims.
#[derive(Default)]
pub struct LinuxHleResolver {
    overrides: FxHashMap<(String, String), usize>,
    unresolved_policy: UnresolvedImportPolicy,
    unresolved_log: Arc<Mutex<Vec<(String, String)>>>,
    api_tracing: bool,
}

impl LinuxHleResolver {
    /// Creates a new [`LinuxHleResolver`] with strict default [`UnresolvedImportPolicy::Error`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures how unresolved imports are handled (`Error` strict default vs `LogAndStub`).
    pub fn with_unresolved_policy(mut self, policy: UnresolvedImportPolicy) -> Self {
        self.unresolved_policy = policy;
        self
    }

    /// Enables or disables pure-`.text` W^X tail-call API tracing stubs that record every
    /// resolved HLE import call into [`crate::api_trace`] (and emit stderr trace lines when
    /// `LEONIDA_VK_TRACE_API=1`).
    pub fn with_api_tracing(mut self, enabled: bool) -> Self {
        self.api_tracing = enabled;
        self
    }

    /// Returns all `(dll, symbol)` pairs bound to diagnostic stub thunks under `LogAndStub` mode.
    pub fn unresolved_imports(&self) -> Vec<(String, String)> {
        self.unresolved_log.lock().clone()
    }

    /// Registers a custom `extern "win64"` override for `(dll, symbol)`.
    pub fn register_override(&mut self, dll: &str, symbol: &str, addr: usize) -> &mut Self {
        self.overrides
            .insert((normalize_dll_name(dll), symbol.to_string()), addr);
        self
    }

    /// Resolves `(dll, name)` (case-insensitive DLL, optional `.dll` suffix) to a live
    /// `extern "win64"` entrypoint address.
    pub fn resolve_export_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        let norm_dll = normalize_dll_name(dll);
        if let Some(&addr) = self.overrides.get(&(norm_dll.clone(), name.to_string())) {
            return Some(addr);
        }

        let found = if norm_dll == "kernelbase"
            || norm_dll == "kernel32"
            || norm_dll.starts_with("api-ms-win-core-")
            || norm_dll.starts_with("api-ms-win-appmodel-")
            || norm_dll.starts_with("ext-ms-win-kernel32-")
        {
            resolve_kernelbase(name)
        } else if norm_dll == "ucrtbase"
            || norm_dll == "vcruntime140"
            || norm_dll == "vcruntime140_1"
            || norm_dll == "msvcp140"
            || norm_dll.starts_with("api-ms-win-crt-")
        {
            resolve_crt(name)
        } else if norm_dll == "user32"
            || norm_dll.starts_with("ext-ms-win-rtcore-ntuser-")
            || norm_dll.starts_with("api-ms-win-rtcore-ntuser-")
        {
            win32_resolve_tables::resolve_ntuser(name)
        } else if norm_dll == "advapi32"
            || norm_dll == "sechost"
            || norm_dll.starts_with("api-ms-win-eventing-")
        {
            win32_resolve_tables::resolve_advapi32(name)
        } else if norm_dll == "crypt32" || norm_dll.starts_with("api-ms-win-security-cryptoapi-") {
            win32_resolve_tables::resolve_crypt32(name)
        } else {
            match norm_dll.as_str() {
                "ntdll" => resolve_ntdll(name),
                "ole32" | "combase" => win32_resolve_tables::resolve_com(name),
                "mfplat" => win32_resolve_tables::resolve_mfplat(name),
                "mfreadwrite" => win32_resolve_tables::resolve_mfreadwrite(name),
                "wer" => resolve_kernelbase(name),
                "xmem" => resolve_xmem(name),
                "d3d12_x" | "d3d12_xs" | "d3d12" => resolve_d3d12(name),
                "dstorage" | "dstorage_xs" => resolve_dstorage(name),
                "xgameruntime" | "gameplatformservices" => resolve_xgameruntime(name),
                "xboxbvhbuilder" => resolve_bvh_builder(name),
                "xinput1_4" | "xinput9_1_0" | "xinput1_3" => resolve_xinput(name),
                "gameinput" => resolve_gameinput(name),
                "xaudio2_9" | "xaudio2_9redist" => resolve_xaudio2(name),
                "bcrypt" | "bcryptprimitives" => resolve_bcrypt(name),
                "rpcrt4" => resolve_rpcrt4(name),
                "ws2_32" => resolve_ws2_32(name),
                "winhttp" => resolve_winhttp(name),
                _ => None,
            }
        };

        let found = found.or_else(|| crate::xbox_shims_dispatch::resolve_xbox_ext(&norm_dll, name));
        if let Some(addr) = found {
            if self.api_tracing {
                return Some(crate::api_trace::wrap_resolved_export(&norm_dll, name, addr));
            }
            return Some(addr);
        }
        if self.unresolved_policy == UnresolvedImportPolicy::LogAndStub {
            tracing::warn!(
                dll = %dll,
                symbol = %name,
                "LinuxHleResolver binding unresolved import to diagnostic stub thunk"
            );
            self.unresolved_log
                .lock()
                .push((dll.to_string(), name.to_string()));
            return Some(unresolved_import_stub_thunk as *const () as usize);
        }
        None
    }
}

/// Returns `true` if `dll` (case-insensitive, optional `.dll` suffix) is an Xbox / console-only
/// DLL whose exports must be routed to our portable Rust `extern "win64"` shims on both Linux and
/// Windows (`d3d12_xs`, `d3d12_x`, `d3d12`, `xmem`, `dstorage`, `dstorage_xs`, `xcrdapi`,
/// `xg_xs`, `xgameruntime`, `gameplatformservices`, `xboxbvhbuilder`, `xapu`, `acphal`, `chad`,
/// `xaudio2_9`, `xaudio2_9redist`, `gameinput`).
pub fn is_xbox_only_dll(dll: &str) -> bool {
    matches!(
        normalize_dll_name(dll).as_str(),
        "d3d12_xs"
            | "d3d12_x"
            | "d3d12"
            | "xmem"
            | "dstorage"
            | "dstorage_xs"
            | "xcrdapi"
            | "xg_xs"
            | "xgameruntime"
            | "gameplatformservices"
            | "xboxbvhbuilder"
            | "xapu"
            | "acphal"
            | "chad"
            | "xaudio2_9"
            | "xaudio2_9redist"
            | "gameinput"
    )
}

/// Returns `true` if `dll` (case-insensitive, optional `.dll` suffix) is a Windows networking DLL
/// intercepted by our strictly offline network guard stubs (`ws2_32`, `winhttp`, `wininet`).
pub fn is_offline_net_dll(dll: &str) -> bool {
    matches!(
        normalize_dll_name(dll).as_str(),
        "ws2_32" | "winhttp" | "wininet"
    )
}

/// Returns `true` if `dll` belongs to the Win32 `user32` / `ext-ms-win-rtcore-ntuser-*` /
/// `api-ms-win-rtcore-ntuser-*` family intercepted for single-window guest hosting.
pub fn is_ntuser_dll(dll: &str) -> bool {
    let norm = normalize_dll_name(dll);
    norm == "user32"
        || norm.starts_with("ext-ms-win-rtcore-ntuser-")
        || norm.starts_with("api-ms-win-rtcore-ntuser-")
}

/// Resolves a single-window synthetic NTUser (`user32` / `ext-ms-win-rtcore-ntuser-*`) export to
/// its portable `extern "win64"` Rust implementation so guest `CreateWindowEx*` / `ShowWindow`
/// calls never open a duplicate blank OS window alongside the host presentation window.
pub fn resolve_ntuser_export(name: &str) -> Option<usize> {
    win32_resolve_tables::resolve_ntuser(name)
}

/// Resolves an offline-safe network guard export (`ws2_32`, `winhttp`, `wininet`) to a portable
/// `extern "win64"` Rust stub that never performs host network I/O.
pub fn resolve_offline_net_export(dll: &str, name: &str) -> Option<usize> {
    let norm_dll = normalize_dll_name(dll);
    match norm_dll.as_str() {
        "ws2_32" => resolve_ws2_32(name),
        "winhttp" | "wininet" => resolve_winhttp(name),
        _ => None,
    }
}

/// Resolves an offline-safe network guard export by ordinal (`ws2_32`).
pub fn resolve_offline_net_ordinal(dll: &str, ordinal: u16) -> Option<usize> {
    if normalize_dll_name(dll) == "ws2_32" {
        win32_net_offline::resolve_ws2_32_ordinal(ordinal)
    } else {
        None
    }
}

/// Resolves an Xbox / console-only DLL export — plus strictly offline `ws2_32` / `winhttp` /
/// `wininet` network guard stubs — to a portable `extern "win64"` Rust shim address.
///
/// Standard Win32 / NT / UCRT / VCRuntime / COM / bcrypt / shell DLLs return `None` so Windows
/// hosts (`vk-win-loader::WindowsHybridResolver`) pass them directly through to native Windows/Wine
/// DLLs via `LoadLibraryW` + `GetProcAddress`.
pub fn resolve_xbox_only_export(dll: &str, name: &str) -> Option<usize> {
    let norm_dll = normalize_dll_name(dll);
    let primary = match norm_dll.as_str() {
        "xmem" => resolve_xmem(name),
        "d3d12_x" | "d3d12_xs" | "d3d12" => resolve_d3d12(name),
        "dstorage" | "dstorage_xs" => resolve_dstorage(name),
        "xgameruntime" | "gameplatformservices" => resolve_xgameruntime(name),
        "xboxbvhbuilder" => resolve_bvh_builder(name),
        "gameinput" => resolve_gameinput(name),
        "xaudio2_9" | "xaudio2_9redist" => resolve_xaudio2(name),
        "ws2_32" => resolve_ws2_32(name),
        "winhttp" | "wininet" => resolve_winhttp(name),
        _ => None,
    };
    primary.or_else(|| crate::xbox_shims_dispatch::resolve_xbox_ext(&norm_dll, name))
}

/// Resolves an Xbox / console-only or offline-network DLL export by ordinal (`ws2_32`,
/// `gameinput`, `xaudio2_9`, `xaudio2_9redist`).
pub fn resolve_xbox_only_ordinal(dll: &str, ordinal: u16) -> Option<usize> {
    let norm_dll = normalize_dll_name(dll);
    match (norm_dll.as_str(), ordinal) {
        ("ws2_32", ord) => win32_net_offline::resolve_ws2_32_ordinal(ord),
        ("gameinput", 1) => Some(gameinput_evdev::GameInputCreate as *const () as usize),
        ("xaudio2_9" | "xaudio2_9redist", 1) => {
            Some(xaudio2::XAudio2Create as *const () as usize)
        }
        _ => None,
    }
}

/// Resolves known HLE DLL exports by ordinal (shared by static IAT resolution and `GetProcAddress`).
pub(crate) fn resolve_hle_ordinal_export(dll: &str, ordinal: u16) -> Option<usize> {
    let norm_dll = normalize_dll_name(dll);
    if let Some(addr) = resolve_xbox_only_ordinal(&norm_dll, ordinal) {
        return Some(addr);
    }
    match (norm_dll.as_str(), ordinal) {
        ("xinput1_4" | "xinput9_1_0" | "xinput1_3", 2) => {
            Some(gameinput_evdev::XInputGetState as *const () as usize)
        }
        ("xinput1_4" | "xinput9_1_0" | "xinput1_3", 3) => {
            Some(gameinput_evdev::XInputSetState as *const () as usize)
        }
        ("xinput1_4" | "xinput9_1_0" | "xinput1_3", 4) => {
            Some(gameinput_evdev::XInputGetCapabilities as *const () as usize)
        }
        _ => None,
    }
}

impl ImportResolver for LinuxHleResolver {
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        self.resolve_export_by_name(dll, name)
    }

    fn resolve_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        let norm_dll = normalize_dll_name(dll);
        let found = resolve_hle_ordinal_export(&norm_dll, ordinal);
        if let Some(addr) = found {
            if self.api_tracing {
                let sym = format!("#{ordinal}");
                return Some(crate::api_trace::wrap_resolved_export(&norm_dll, &sym, addr));
            }
            return Some(addr);
        }
        if self.unresolved_policy == UnresolvedImportPolicy::LogAndStub {
            let sym = format!("#{ordinal}");
            tracing::warn!(
                dll = %dll,
                symbol = %sym,
                "LinuxHleResolver binding unresolved ordinal import to diagnostic stub thunk"
            );
            self.unresolved_log.lock().push((dll.to_string(), sym));
            return Some(unresolved_import_stub_thunk as *const () as usize);
        }
        None
    }
}

fn resolve_kernelbase(name: &str) -> Option<usize> {
    let addr = match name {
        // Virtual memory
        "VirtualAlloc" => kernelbase::VirtualAlloc as *const () as usize,
        "VirtualFree" => kernelbase::VirtualFree as *const () as usize,
        "VirtualProtect" => kernelbase::VirtualProtect as *const () as usize,
        "VirtualQuery" => kernelbase::VirtualQuery as *const () as usize,
        // Heap
        "GetProcessHeap" => win32_heap::GetProcessHeap as *const () as usize,
        "HeapCreate" => win32_heap::HeapCreate as *const () as usize,
        "HeapDestroy" => win32_heap::HeapDestroy as *const () as usize,
        "HeapAlloc" => win32_heap::HeapAlloc as *const () as usize,
        "HeapReAlloc" => win32_heap::HeapReAlloc as *const () as usize,
        "HeapFree" => win32_heap::HeapFree as *const () as usize,
        "HeapSize" => win32_heap::HeapSize as *const () as usize,
        // Events, WaitOnAddress, SRWLock, CriticalSection, ConditionVariable
        "CreateEventW" => kernelbase::CreateEventW as *const () as usize,
        "SetEvent" => kernelbase::SetEvent as *const () as usize,
        "ResetEvent" => kernelbase::ResetEvent as *const () as usize,
        "WaitForSingleObject" => kernelbase::WaitForSingleObject as *const () as usize,
        "WaitForMultipleObjects" => kernelbase::WaitForMultipleObjects as *const () as usize,
        "CloseHandle" => kernelbase::CloseHandle as *const () as usize,
        "WaitOnAddress" => kernelbase::WaitOnAddress as *const () as usize,
        "WakeByAddressSingle" => kernelbase::WakeByAddressSingle as *const () as usize,
        "WakeByAddressAll" => kernelbase::WakeByAddressAll as *const () as usize,
        "InitializeSRWLock" => kernelbase::InitializeSRWLock as *const () as usize,
        "AcquireSRWLockExclusive" => kernelbase::AcquireSRWLockExclusive as *const () as usize,
        "TryAcquireSRWLockExclusive" => win32_sync::TryAcquireSRWLockExclusive as *const () as usize,
        "ReleaseSRWLockExclusive" => kernelbase::ReleaseSRWLockExclusive as *const () as usize,
        "AcquireSRWLockShared" => win32_sync::AcquireSRWLockShared as *const () as usize,
        "TryAcquireSRWLockShared" => win32_sync::TryAcquireSRWLockShared as *const () as usize,
        "ReleaseSRWLockShared" => win32_sync::ReleaseSRWLockShared as *const () as usize,
        "InitializeCriticalSection" => win32_sync::InitializeCriticalSection as *const () as usize,
        "InitializeCriticalSectionAndSpinCount" => {
            win32_sync::InitializeCriticalSectionAndSpinCount as *const () as usize
        }
        "InitializeCriticalSectionEx" => {
            win32_sync::InitializeCriticalSectionEx as *const () as usize
        }
        "EnterCriticalSection" => win32_sync::EnterCriticalSection as *const () as usize,
        "TryEnterCriticalSection" => win32_sync::TryEnterCriticalSection as *const () as usize,
        "LeaveCriticalSection" => win32_sync::LeaveCriticalSection as *const () as usize,
        "DeleteCriticalSection" => win32_sync::DeleteCriticalSection as *const () as usize,
        "InitializeConditionVariable" => {
            win32_sync::InitializeConditionVariable as *const () as usize
        }
        "SleepConditionVariableCS" => win32_sync::SleepConditionVariableCS as *const () as usize,
        "SleepConditionVariableSRW" => win32_sync::SleepConditionVariableSRW as *const () as usize,
        "WakeConditionVariable" => win32_sync::WakeConditionVariable as *const () as usize,
        "WakeAllConditionVariable" => win32_sync::WakeAllConditionVariable as *const () as usize,
        // Time, IDs, TLS, FLS, Errors, Sleep
        "QueryPerformanceCounter" => kernelbase::QueryPerformanceCounter as *const () as usize,
        "QueryPerformanceFrequency" => kernelbase::QueryPerformanceFrequency as *const () as usize,
        "GetCurrentThreadId" => kernelbase::GetCurrentThreadId as *const () as usize,
        "GetCurrentProcessId" => kernelbase::GetCurrentProcessId as *const () as usize,
        "TlsAlloc" => kernelbase::TlsAlloc as *const () as usize,
        "TlsGetValue" => kernelbase::TlsGetValue as *const () as usize,
        "TlsSetValue" => kernelbase::TlsSetValue as *const () as usize,
        "TlsFree" => kernelbase::TlsFree as *const () as usize,
        "FlsAlloc" => win32_sync::FlsAlloc as *const () as usize,
        "FlsGetValue" => win32_sync::FlsGetValue as *const () as usize,
        "FlsSetValue" => win32_sync::FlsSetValue as *const () as usize,
        "FlsFree" => win32_sync::FlsFree as *const () as usize,
        "Sleep" => win32_sync::Sleep as *const () as usize,
        "SleepEx" => win32_sync::SleepEx as *const () as usize,
        "SwitchToThread" => win32_sync::SwitchToThread as *const () as usize,
        "GetLastError" => kernelbase::GetLastError as *const () as usize,
        "SetLastError" => kernelbase::SetLastError as *const () as usize,
        // Modules, Process Startup, File I/O, Encoding
        "GetModuleHandleW" => kernelbase::GetModuleHandleW as *const () as usize,
        "GetProcAddress" => kernelbase::GetProcAddress as *const () as usize,
        "GetStartupInfoW" => win32_fs_crt::GetStartupInfoW as *const () as usize,
        "GetCommandLineA" => win32_fs_crt::GetCommandLineA as *const () as usize,
        "GetCommandLineW" => win32_fs_crt::GetCommandLineW as *const () as usize,
        "GetEnvironmentStringsW" => win32_fs_crt::GetEnvironmentStringsW as *const () as usize,
        "FreeEnvironmentStringsW" => win32_fs_crt::FreeEnvironmentStringsW as *const () as usize,
        "GetModuleFileNameA" => win32_fs_crt::GetModuleFileNameA as *const () as usize,
        "GetModuleFileNameW" => win32_fs_crt::GetModuleFileNameW as *const () as usize,
        "GetStdHandle" => win32_fs_crt::GetStdHandle as *const () as usize,
        "ExitProcess" => win32_fs_crt::ExitProcess as *const () as usize,
        "CreateFileW" => kernelbase::CreateFileW as *const () as usize,
        "ReadFile" => kernelbase::ReadFile as *const () as usize,
        "GetOverlappedResult" => kernelbase::GetOverlappedResult as *const () as usize,
        "GetOverlappedResultEx" => kernelbase::GetOverlappedResultEx as *const () as usize,
        "WriteFile" => win32_fs_crt::WriteFile as *const () as usize,
        "SetFilePointerEx" => win32_fs_crt::SetFilePointerEx as *const () as usize,
        "GetFileSizeEx" => kernelbase::GetFileSizeEx as *const () as usize,
        "GetFileAttributesW" => win32_fs_crt::GetFileAttributesW as *const () as usize,
        "GetFileAttributesExW" => win32_fs_crt::GetFileAttributesExW as *const () as usize,
        "FindFirstFileW" => win32_fs_crt::FindFirstFileW as *const () as usize,
        "FindNextFileW" => win32_fs_crt::FindNextFileW as *const () as usize,
        "FindClose" => win32_fs_crt::FindClose as *const () as usize,
        "MultiByteToWideChar" => win32_fs_crt::MultiByteToWideChar as *const () as usize,
        "WideCharToMultiByte" => win32_fs_crt::WideCharToMultiByte as *const () as usize,
        // Threads
        "CreateThread" => threads::CreateThread as *const () as usize,
        "ExitThread" => threads::ExitThread as *const () as usize,
        "GetExitCodeThread" => threads::GetExitCodeThread as *const () as usize,
        "ResumeThread" => threads::ResumeThread as *const () as usize,
        "SuspendThread" => threads::SuspendThread as *const () as usize,
        "GetCurrentThread" => threads::GetCurrentThread as *const () as usize,
        "SetThreadDescription" => threads::SetThreadDescription as *const () as usize,
        // System & SEH / VEH
        "GetSystemInfo" => ntdll::GetSystemInfo as *const () as usize,
        "GlobalMemoryStatusEx" => ntdll::GlobalMemoryStatusEx as *const () as usize,
        "RtlAddFunctionTable" => ntdll::RtlAddFunctionTable as *const () as usize,
        "RtlDeleteFunctionTable" => ntdll::RtlDeleteFunctionTable as *const () as usize,
        "RtlLookupFunctionEntry" => ntdll::RtlLookupFunctionEntry as *const () as usize,
        "AddVectoredExceptionHandler" => {
            seh_unwind::AddVectoredExceptionHandler as *const () as usize
        }
        "RemoveVectoredExceptionHandler" => {
            seh_unwind::RemoveVectoredExceptionHandler as *const () as usize
        }
        "RaiseException" => seh_unwind::RaiseException as *const () as usize,
        "RtlCaptureContext" => seh_unwind::RtlCaptureContext as *const () as usize,
        "RtlVirtualUnwind" => seh_unwind::RtlVirtualUnwind as *const () as usize,
        "RtlUnwindEx" => seh_unwind::RtlUnwindEx as *const () as usize,
        _ => return win32_resolve_tables::resolve_kernelbase_wave7b(name),
    };
    Some(addr)
}

fn resolve_ntdll(name: &str) -> Option<usize> {
    let addr = match name {
        "NtQueryVirtualMemory" => ntdll::NtQueryVirtualMemory as *const () as usize,
        "RtlAddFunctionTable" => ntdll::RtlAddFunctionTable as *const () as usize,
        "RtlDeleteFunctionTable" => ntdll::RtlDeleteFunctionTable as *const () as usize,
        "RtlLookupFunctionEntry" => ntdll::RtlLookupFunctionEntry as *const () as usize,
        "RtlAddVectoredExceptionHandler" => {
            seh_unwind::AddVectoredExceptionHandler as *const () as usize
        }
        "RtlRemoveVectoredExceptionHandler" => {
            seh_unwind::RemoveVectoredExceptionHandler as *const () as usize
        }
        "RtlCaptureContext" => seh_unwind::RtlCaptureContext as *const () as usize,
        "RtlVirtualUnwind" => seh_unwind::RtlVirtualUnwind as *const () as usize,
        "RtlUnwindEx" => seh_unwind::RtlUnwindEx as *const () as usize,
        "RtlInitializeCriticalSection" => {
            win32_sync::InitializeCriticalSection as *const () as usize
        }
        "RtlEnterCriticalSection" => win32_sync::EnterCriticalSection as *const () as usize,
        "RtlTryEnterCriticalSection" => win32_sync::TryEnterCriticalSection as *const () as usize,
        "RtlLeaveCriticalSection" => win32_sync::LeaveCriticalSection as *const () as usize,
        "RtlDeleteCriticalSection" => win32_sync::DeleteCriticalSection as *const () as usize,
        "RtlInitializeSRWLock" => kernelbase::InitializeSRWLock as *const () as usize,
        "RtlAcquireSRWLockExclusive" => kernelbase::AcquireSRWLockExclusive as *const () as usize,
        "RtlReleaseSRWLockExclusive" => kernelbase::ReleaseSRWLockExclusive as *const () as usize,
        "RtlAcquireSRWLockShared" => win32_sync::AcquireSRWLockShared as *const () as usize,
        "RtlReleaseSRWLockShared" => win32_sync::ReleaseSRWLockShared as *const () as usize,
        _ => return win32_resolve_tables::resolve_ntdll_wave7b(name),
    };
    Some(addr)
}

fn resolve_crt(name: &str) -> Option<usize> {
    let addr = match name {
        "malloc" => win32_crt::crt_malloc as *const () as usize,
        "calloc" => win32_crt::crt_calloc as *const () as usize,
        "realloc" => win32_crt::crt_realloc as *const () as usize,
        "free" => win32_crt::crt_free as *const () as usize,
        "_aligned_malloc" => win32_crt::crt_aligned_malloc as *const () as usize,
        "_aligned_free" => win32_crt::crt_aligned_free as *const () as usize,
        "_msize" => win32_crt::crt_msize as *const () as usize,
        "memcpy" => win32_crt::crt_memcpy as *const () as usize,
        "memmove" => win32_crt::crt_memmove as *const () as usize,
        "memset" => win32_crt::crt_memset as *const () as usize,
        "memcmp" => win32_crt::crt_memcmp as *const () as usize,
        "strlen" => win32_crt::crt_strlen as *const () as usize,
        "strnlen" => win32_crt::crt_strnlen as *const () as usize,
        "strcmp" => win32_crt::crt_strcmp as *const () as usize,
        "strncmp" => win32_crt::crt_strncmp as *const () as usize,
        "wcslen" => win32_crt::crt_wcslen as *const () as usize,
        "wcscmp" => win32_crt::crt_wcscmp as *const () as usize,
        "_initterm" => win32_crt::crt_initterm as *const () as usize,
        "_initterm_e" => win32_crt::crt_initterm_e as *const () as usize,
        "_initialize_onexit_table" => win32_crt::crt_initialize_onexit_table as *const () as usize,
        "_register_onexit_function" => win32_crt::crt_register_onexit_function as *const () as usize,
        "_execute_onexit_table" => win32_crt::crt_execute_onexit_table as *const () as usize,
        "_crt_atexit" | "atexit" => win32_crt::crt_atexit as *const () as usize,
        "_cexit" | "_c_exit" => win32_crt::crt_noop as *const () as usize,
        "_set_app_type"
        | "_configure_narrow_argv"
        | "_configure_wide_argv"
        | "_initialize_narrow_environment"
        | "_initialize_wide_environment" => win32_crt::crt_return_zero as *const () as usize,
        "exit" | "_exit" => win32_crt::crt_exit as *const () as usize,
        "abort" | "terminate" => win32_crt::crt_abort as *const () as usize,
        "_errno" => win32_crt::crt_errno as *const () as usize,
        "__p___argc" => win32_crt::crt_p_argc as *const () as usize,
        "__p___argv" => win32_crt::crt_p_argv as *const () as usize,
        "__acrt_iob_func" => win32_crt::crt_acrt_iob_func as *const () as usize,
        "_seh_filter_exe" | "_seh_filter_dll" => win32_crt::crt_seh_filter as *const () as usize,
        "puts" => win32_crt::crt_puts as *const () as usize,
        "fwrite" => win32_crt::crt_fwrite as *const () as usize,
        "fflush" => win32_crt::crt_fflush as *const () as usize,
        "_time64" => win32_crt::crt_time64 as *const () as usize,
        "sin" => win32_crt::crt_sin as *const () as usize,
        "cos" => win32_crt::crt_cos as *const () as usize,
        "tan" => win32_crt::crt_tan as *const () as usize,
        "asin" => win32_crt::crt_asin as *const () as usize,
        "acos" => win32_crt::crt_acos as *const () as usize,
        "atan" => win32_crt::crt_atan as *const () as usize,
        "atan2" => win32_crt::crt_atan2 as *const () as usize,
        "sqrt" => win32_crt::crt_sqrt as *const () as usize,
        "pow" => win32_crt::crt_pow as *const () as usize,
        "exp" => win32_crt::crt_exp as *const () as usize,
        "log" => win32_crt::crt_log as *const () as usize,
        "log10" => win32_crt::crt_log10 as *const () as usize,
        "floor" => win32_crt::crt_floor as *const () as usize,
        "ceil" => win32_crt::crt_ceil as *const () as usize,
        "fmod" => win32_crt::crt_fmod as *const () as usize,
        "fabs" => win32_crt::crt_fabs as *const () as usize,
        "sinf" => win32_crt::crt_sinf as *const () as usize,
        "cosf" => win32_crt::crt_cosf as *const () as usize,
        "tanf" => win32_crt::crt_tanf as *const () as usize,
        "sqrtf" => win32_crt::crt_sqrtf as *const () as usize,
        "powf" => win32_crt::crt_powf as *const () as usize,
        "expf" => win32_crt::crt_expf as *const () as usize,
        "logf" => win32_crt::crt_logf as *const () as usize,
        "floorf" => win32_crt::crt_floorf as *const () as usize,
        "ceilf" => win32_crt::crt_ceilf as *const () as usize,
        "fmodf" => win32_crt::crt_fmodf as *const () as usize,
        _ => return win32_resolve_tables::resolve_crt_wave7b(name),
    };
    Some(addr)
}

fn resolve_bcrypt(name: &str) -> Option<usize> {
    match name {
        "BCryptGenRandom" => Some(win32_fs_crt::BCryptGenRandom as *const () as usize),
        _ => win32_resolve_tables::resolve_bcrypt_wave7b(name),
    }
}

fn resolve_ws2_32(name: &str) -> Option<usize> {
    let addr = match name {
        "WSAStartup" => win32_net_offline::WSAStartup as *const () as usize,
        "WSACleanup" => win32_net_offline::WSACleanup as *const () as usize,
        "WSAGetLastError" => win32_net_offline::WSAGetLastError as *const () as usize,
        "socket" => win32_net_offline::ws2_socket as *const () as usize,
        "connect" | "send" | "recv" | "sendto" | "recvfrom" | "select" | "ioctlsocket"
        | "setsockopt" | "getsockopt" => win32_net_offline::ws2_socket_error as *const () as usize,
        "closesocket" => win32_net_offline::ws2_closesocket as *const () as usize,
        "getaddrinfo" => win32_net_offline::ws2_getaddrinfo as *const () as usize,
        "freeaddrinfo" => win32_net_offline::ws2_freeaddrinfo as *const () as usize,
        "htons" => win32_net_offline::ws2_htons as *const () as usize,
        "htonl" => win32_net_offline::ws2_htonl as *const () as usize,
        "ntohs" => win32_net_offline::ws2_ntohs as *const () as usize,
        "ntohl" => win32_net_offline::ws2_ntohl as *const () as usize,
        _ => return win32_resolve_tables::resolve_ws2_32_wave7b(name),
    };
    Some(addr)
}

fn resolve_winhttp(name: &str) -> Option<usize> {
    let addr = match name {
        "WinHttpOpen" | "WinHttpConnect" | "WinHttpOpenRequest" => {
            win32_net_offline::winhttp_open_offline as *const () as usize
        }
        "WinHttpSendRequest" | "WinHttpReceiveResponse" | "WinHttpQueryHeaders"
        | "WinHttpReadData" => win32_net_offline::winhttp_fail_offline as *const () as usize,
        "WinHttpCloseHandle" => win32_net_offline::winhttp_close_handle as *const () as usize,
        _ => return win32_resolve_tables::resolve_winhttp_wave7b(name),
    };
    Some(addr)
}

fn resolve_dstorage(name: &str) -> Option<usize> {
    match name {
        "DStorageGetFactory" => Some(dstorage::DStorageGetFactory as *const () as usize),
        _ => None,
    }
}

fn resolve_xmem(name: &str) -> Option<usize> {
    let addr = match name {
        "XMemAlloc" => xmem::XMemAlloc as *const () as usize,
        "XMemFree" => xmem::XMemFree as *const () as usize,
        "XMemVirtualAlloc" => xmem::XMemVirtualAllocXbox as *const () as usize,
        "XMemAllocatePhysicalPages" => xmem::XMemAllocatePhysicalPagesXbox as *const () as usize,
        "XMemFreePhysicalPages" => xmem::XMemFreePhysicalPages as *const () as usize,
        "XMemMapPhysicalPages" => xmem::XMemMapPhysicalPagesXbox as *const () as usize,
        "XMemUnmapPhysicalPages" => xmem::XMemUnmapPhysicalPages as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

fn resolve_d3d12(name: &str) -> Option<usize> {
    match name {
        "D3D12XboxCreateDevice" => Some(d3d12_bridge::d3d12_xbox_create_device_addr()),
        _ => None,
    }
}

fn resolve_xgameruntime(name: &str) -> Option<usize> {
    let addr = match name {
        "InitializeApiImpl" => crate::xgameruntime_api::InitializeApiImpl as *const () as usize,
        "InitializeApiImplEx" => crate::xgameruntime_api::InitializeApiImplEx as *const () as usize,
        "InitializeApiImplEx2" => {
            crate::xgameruntime_api::InitializeApiImplEx2 as *const () as usize
        }
        "UninitializeApiImpl" => {
            crate::xgameruntime_api::UninitializeApiImpl as *const () as usize
        }
        "QueryApiImpl" => crate::xgameruntime_api::QueryApiImpl as *const () as usize,
        "GetApiVersionImpl" => crate::xgameruntime_api::GetApiVersionImpl as *const () as usize,
        "XErrorReport" => crate::xgameruntime_api::XErrorReport as *const () as usize,
        "XSystemGetDeviceType" => xgameruntime::XSystemGetDeviceType as *const () as usize,
        "XSystemGetAnalyticsInfo" => xgameruntime::XSystemGetAnalyticsInfo as *const () as usize,
        "XGameRuntimeInitialize" => xgameruntime::XGameRuntimeInitialize as *const () as usize,
        "XGameRuntimeUninitialize" => xgameruntime::XGameRuntimeUninitialize as *const () as usize,
        "XTaskQueueCreate" => xgameruntime::XTaskQueueCreate as *const () as usize,
        "XTaskQueueDuplicateHandle" => {
            xgameruntime::XTaskQueueDuplicateHandle as *const () as usize
        }
        "XTaskQueueCloseHandle" => xgameruntime::XTaskQueueCloseHandle as *const () as usize,
        "XTaskQueueSubmitCallback" => xgameruntime::XTaskQueueSubmitCallback as *const () as usize,
        "XTaskQueueSubmitDelayedCallback" => {
            xgameruntime::XTaskQueueSubmitDelayedCallback as *const () as usize
        }
        "XTaskQueueDispatch" => xgameruntime::XTaskQueueDispatch as *const () as usize,
        "XTaskQueueTerminate" => xgameruntime::XTaskQueueTerminate as *const () as usize,
        "XUserAddAsync" => xgameruntime::XUserAddAsync as *const () as usize,
        "XUserAddResult" => xgameruntime::XUserAddResult as *const () as usize,
        "XUserGetGamertag" => xgameruntime::XUserGetGamertag as *const () as usize,
        "XUserGetLocalId" => xgameruntime::XUserGetLocalId as *const () as usize,
        "XUserCloseHandle" => xgameruntime::XUserCloseHandle as *const () as usize,
        "GameInputCreate" => gameinput_evdev::GameInputCreate as *const () as usize,
        "XMemAlloc" => xmem::XMemAlloc as *const () as usize,
        "XMemFree" => xmem::XMemFree as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

fn resolve_xinput(name: &str) -> Option<usize> {
    let addr = match name {
        "XInputGetState" => gameinput_evdev::XInputGetState as *const () as usize,
        "XInputSetState" => gameinput_evdev::XInputSetState as *const () as usize,
        "XInputGetCapabilities" => gameinput_evdev::XInputGetCapabilities as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

fn resolve_gameinput(name: &str) -> Option<usize> {
    match name {
        "GameInputCreate" => Some(gameinput_evdev::GameInputCreate as *const () as usize),
        _ => None,
    }
}

fn resolve_xaudio2(name: &str) -> Option<usize> {
    let addr = match name {
        "XAudio2Create" => xaudio2::XAudio2Create as *const () as usize,
        "XAudio2CreateWithVersionInfo" => {
            xaudio2::XAudio2CreateWithVersionInfo as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}

fn resolve_rpcrt4(name: &str) -> Option<usize> {
    let addr = match name {
        "UuidCreate" => crate::rpcrt4::UuidCreate as *const () as usize,
        "UuidCreateSequential" => crate::rpcrt4::UuidCreateSequential as *const () as usize,
        "UuidFromStringA" => crate::rpcrt4::UuidFromStringA as *const () as usize,
        "UuidFromStringW" => crate::rpcrt4::UuidFromStringW as *const () as usize,
        "UuidToStringA" => crate::rpcrt4::UuidToStringA as *const () as usize,
        "UuidToStringW" => crate::rpcrt4::UuidToStringW as *const () as usize,
        "RpcStringFreeA" => crate::rpcrt4::RpcStringFreeA as *const () as usize,
        "RpcStringFreeW" => crate::rpcrt4::RpcStringFreeW as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

fn resolve_bvh_builder(name: &str) -> Option<usize> {
    let addr = match name {
        "GetRaytracingAccelerationStructurePrebuildInfo" => {
            d3d12_bridge::bvh_get_prebuild_info as *const () as usize
        }
        "BuildRaytracingAccelerationStructure" => d3d12_bridge::bvh_build_as as *const () as usize,
        "BuildRaytracingAccelerationStructureBatched2X" => {
            d3d12_bridge::bvh_build_as_batched_2x as *const () as usize
        }
        // Standard Xbox GDK MSVC C++ member exports of `XboxBvhBuilder.dll`.
        "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z" => {
            d3d12_bridge::bvh_cpp_ctor as *const () as usize
        }
        "??1XboxBvhBuilder@@QEAA@XZ" => d3d12_bridge::bvh_cpp_dtor as *const () as usize,
        "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z" => {
            d3d12_bridge::bvh_cpp_set_64bit_morton_codes as *const () as usize
        }
        "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z" => {
            d3d12_bridge::bvh_cpp_get_prebuild_info as *const () as usize
        }
        "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z" => {
            d3d12_bridge::bvh_cpp_build_as_batched_2x as *const () as usize
        }
        "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z" => {
            d3d12_bridge::bvh_cpp_copy_as as *const () as usize
        }
        "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z" => {
            d3d12_bridge::bvh_cpp_rehydrate_as_batched_2x as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_dll_names_case_insensitively_with_or_without_suffix() {
        let r = LinuxHleResolver::new();
        assert!(r.resolve_by_name("KERNELBASE.DLL", "QueryPerformanceCounter").is_some());
        assert!(r.resolve_by_name("kernel32", "CreateEventW").is_some());
        assert!(r.resolve_by_name("kernel32", "HeapAlloc").is_some());
        assert!(r.resolve_by_name("kernel32", "InitializeCriticalSection").is_some());
        assert!(r.resolve_by_name("kernel32", "FlsAlloc").is_some());
        assert!(r.resolve_by_name("kernel32", "RaiseException").is_some());
        assert!(r.resolve_by_name("ntdll", "RtlVirtualUnwind").is_some());
        assert!(r.resolve_by_name("ntdll", "RtlUnwindEx").is_some());
        assert!(r.resolve_by_name("ucrtbase.dll", "malloc").is_some());
        assert!(r.resolve_by_name("api-ms-win-crt-math-l1-1-0.dll", "sin").is_some());
        assert!(r.resolve_by_name("bcrypt.dll", "BCryptGenRandom").is_some());
        assert!(r.resolve_by_name("ws2_32.dll", "WSAStartup").is_some());
        assert!(r.resolve_by_name("winhttp.dll", "WinHttpOpen").is_some());
        assert!(r.resolve_by_name("XMEM.dll", "XMemMapPhysicalPages").is_some());
        assert!(r.resolve_by_name("D3D12_X.DLL", "D3D12XboxCreateDevice").is_some());
        assert!(r.resolve_by_name("d3d12_xs", "D3D12XboxCreateDevice").is_some());
        assert!(r.resolve_by_name("xgameruntime.dll", "XSystemGetDeviceType").is_some());
        assert!(r.resolve_by_name("unknown.dll", "Missing").is_none());

        let stub_r = LinuxHleResolver::new()
            .with_unresolved_policy(UnresolvedImportPolicy::LogAndStub);
        assert!(stub_r.resolve_by_name("unknown.dll", "MissingBringupFn").is_some());
        assert_eq!(
            stub_r.unresolved_imports(),
            vec![("unknown.dll".to_string(), "MissingBringupFn".to_string())]
        );
    }

    #[test]
    fn resolve_xbox_only_export_routes_console_and_offline_net_but_excludes_standard_win32() {
        assert!(is_xbox_only_dll("d3d12_xs.dll"));
        assert!(is_xbox_only_dll("XMEM"));
        assert!(is_xbox_only_dll("xcrdapi.dll"));
        assert!(is_xbox_only_dll("xg_xs.dll"));
        assert!(is_xbox_only_dll("xapu.dll"));
        assert!(is_xbox_only_dll("acphal.dll"));
        assert!(is_xbox_only_dll("chad.dll"));
        assert!(is_xbox_only_dll("xaudio2_9.dll"));
        assert!(is_xbox_only_dll("gameinput.dll"));
        assert!(!is_xbox_only_dll("kernel32.dll"));
        assert!(!is_xbox_only_dll("ucrtbase.dll"));
        assert!(is_offline_net_dll("WS2_32.DLL"));
        assert!(is_offline_net_dll("winhttp.dll"));
        assert!(!is_offline_net_dll("kernelbase.dll"));

        assert!(resolve_xbox_only_export("d3d12_xs.dll", "D3D12XboxCreateDevice").is_some());
        assert!(resolve_xbox_only_export("d3d12_xs.dll", "D3D12SerializeRootSignature").is_some());
        assert!(resolve_xbox_only_export("xmem.dll", "XMemAlloc").is_some());
        assert!(resolve_xbox_only_export("xmem.dll", "XMemAllocDefault").is_some());
        assert!(resolve_xbox_only_export("dstorage_xs.dll", "DStorageGetFactory").is_some());
        assert!(resolve_xbox_only_export("xcrdapi.dll", "DStorageGetFactory").is_some());
        assert!(resolve_xbox_only_export("xgameruntime.dll", "XSystemGetDeviceType").is_some());
        assert!(resolve_xbox_only_export("xapu.dll", "XApuConnect").is_some());
        assert!(resolve_xbox_only_export("acphal.dll", "AcpHalCreate").is_some());
        assert!(resolve_xbox_only_export("chad.dll", "XDspConnectWithMaximumStreamLimit").is_some());
        assert!(resolve_xbox_only_export("xg_xs.dll", "XGCreateTextureComputer").is_some());
        assert!(resolve_xbox_only_export("gameinput.dll", "GameInputCreate").is_some());
        assert!(resolve_xbox_only_export("xaudio2_9.dll", "XAudio2Create").is_some());
        assert!(resolve_xbox_only_export("xboxbvhbuilder.dll", "GetRaytracingAccelerationStructurePrebuildInfo").is_some());
        assert!(resolve_xbox_only_export("ws2_32.dll", "WSAStartup").is_some());
        assert!(resolve_xbox_only_export("winhttp.dll", "WinHttpOpen").is_some());
        assert!(resolve_xbox_only_ordinal("ws2_32.dll", 115).is_some());
        assert!(resolve_xbox_only_ordinal("gameinput.dll", 1).is_some());
        assert!(resolve_xbox_only_ordinal("xaudio2_9.dll", 1).is_some());

        // Standard Win32 / NT / CRT exports MUST NOT be intercepted by `resolve_xbox_only_export`.
        assert!(resolve_xbox_only_export("kernel32.dll", "GetCurrentThreadId").is_none());
        assert!(resolve_xbox_only_export("kernelbase.dll", "QueryPerformanceCounter").is_none());
        assert!(resolve_xbox_only_export("ntdll.dll", "RtlVirtualUnwind").is_none());
        assert!(resolve_xbox_only_export("ucrtbase.dll", "malloc").is_none());
        assert!(resolve_xbox_only_export("user32.dll", "GetMessageW").is_none());
    }

    #[test]
    fn xbox_bvh_builder_msvc_member_exports_resolve_and_return_nonzero_prebuild_info() {
        let syms = [
            "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
            "??1XboxBvhBuilder@@QEAA@XZ",
            "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
            "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
        ];
        for sym in syms {
            assert!(
                resolve_xbox_only_export("XboxBvhBuilder.dll", sym).is_some(),
                "missing XboxBvhBuilder export {sym}"
            );
        }

        let mut dummy_this = 0u64;
        let this_ptr = (&mut dummy_this as *mut u64).cast::<std::ffi::c_void>();
        assert_eq!(d3d12_bridge::bvh_cpp_ctor(this_ptr, std::ptr::null_mut(), 1), this_ptr);
        d3d12_bridge::bvh_cpp_set_64bit_morton_codes(this_ptr, 1);

        let inputs = vk_d3d12x::D3d12BuildRaytracingAsInputs {
            as_type: 0, // TopLevel
            flags: 0,
            num_descs: 16,
            descs_layout: 0,
            descs: 0,
        };
        let mut out = vk_d3d12x::D3d12RaytracingAsPrebuildInfo::default();
        // SAFETY: Valid stack-allocated `inputs` and `out` structs.
        unsafe {
            d3d12_bridge::bvh_cpp_get_prebuild_info(
                this_ptr,
                &inputs,
                std::ptr::null(),
                &mut out,
            );
        }
        assert!(
            out.result_data_max_size_in_bytes >= 256,
            "BVH prebuild must write non-zero aligned result size, got {}",
            out.result_data_max_size_in_bytes
        );
        assert_eq!(out.result_data_max_size_in_bytes % 256, 0);
        assert_eq!(
            d3d12_bridge::bvh_cpp_rehydrate_as_batched_2x(
                this_ptr,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                std::ptr::null()
            ),
            d3d12_bridge::S_OK
        );
        d3d12_bridge::bvh_cpp_dtor(this_ptr);
    }

    #[test]
    fn single_window_ntuser_exports_cover_lifecycle_and_unaligned_rects() {
        use crate::host_state::HleHostState;
        use crate::win32_ntuser_mf::{
            CreateWindowExA, DestroyWindow, GetClientRect, GetForegroundWindow, GetWindowRect,
            IsWindow, IsWindowVisible, PostMessageW, PeekMessageA, SetWindowPos, SetWindowTextA,
            ShowWindow, UpdateWindow, Win32Rect,
        };

        assert!(is_ntuser_dll("user32.dll"));
        assert!(is_ntuser_dll("ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll"));
        assert!(is_ntuser_dll("ext-ms-win-rtcore-ntuser-message-l1-1-0.dll"));
        assert!(!is_ntuser_dll("kernel32.dll"));
        assert!(resolve_ntuser_export("CreateWindowExA").is_some());
        assert!(resolve_ntuser_export("GetClientRect").is_some());
        assert!(resolve_ntuser_export("DestroyWindow").is_some());

        let host = HleHostState::new();
        host.set_display_extent(1280, 720);
        let _guard = host.activate();

        // SAFETY: Valid NUL-terminated ASCII strings.
        let hwnd = unsafe {
            CreateWindowExA(
                0,
                c"TestCls".as_ptr().cast::<u8>(),
                c"TestWin".as_ptr().cast::<u8>(),
                0,
                0,
                0,
                1920,
                1080,
                0,
                0,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_ne!(hwnd, 0);
        assert_eq!(IsWindow(hwnd), 1);
        assert_eq!(IsWindowVisible(hwnd), 0);
        assert_eq!(ShowWindow(hwnd, 5), 0);
        assert_eq!(IsWindowVisible(hwnd), 1);
        assert_eq!(UpdateWindow(hwnd), 1);
        assert_eq!(GetForegroundWindow(), hwnd);

        // Verify unaligned `RECT*` writes succeed with zero UB.
        let mut raw_buf = [0u8; 24];
        let unaligned_rect = raw_buf.as_mut_ptr().wrapping_add(1).cast::<Win32Rect>();
        // SAFETY: 16 writable bytes at byte offset 1 inside 24-byte stack buffer.
        assert_eq!(unsafe { GetClientRect(hwnd, unaligned_rect) }, 1);
        // SAFETY: Reading back unaligned `Win32Rect` written above.
        let rect = unsafe { std::ptr::read_unaligned(unaligned_rect) };
        assert_eq!(rect, Win32Rect { left: 0, top: 0, right: 1280, bottom: 720 });

        assert_eq!(SetWindowPos(hwnd, 0, 10, 20, 640, 360, 0), 1);
        // SAFETY: 16 writable bytes at byte offset 1 inside 24-byte stack buffer.
        assert_eq!(unsafe { GetWindowRect(hwnd, unaligned_rect) }, 1);
        // SAFETY: Reading back unaligned `Win32Rect` written above.
        let wrect = unsafe { std::ptr::read_unaligned(unaligned_rect) };
        assert_eq!(wrect, Win32Rect { left: 10, top: 20, right: 650, bottom: 380 });

        // SAFETY: Valid NUL-terminated ASCII string.
        assert_eq!(unsafe { SetWindowTextA(hwnd, c"Updated".as_ptr().cast::<u8>()) }, 1);
        assert_eq!(crate::win32_ntuser_mf::ntuser_window_title(hwnd).as_deref(), Some("Updated"));

        assert_eq!(PostMessageW(hwnd, 0x0401, 7, 9), 1);
        let mut msg = crate::win32_ext_state::Win32Msg {
            hwnd: 0,
            message: 0,
            _pad0: 0,
            wparam: 0,
            lparam: 0,
            time: 0,
            pt_x: 0,
            pt_y: 0,
            _pad1: 0,
        };
        // SAFETY: Valid stack `Win32Msg`.
        assert_eq!(unsafe { PeekMessageA(&mut msg, hwnd, 0, 0, 1) }, 1);
        assert_eq!(msg.message, 0x0401);
        assert_eq!(msg.wparam, 7);
        assert_eq!(msg.lparam, 9);

        assert_eq!(DestroyWindow(hwnd), 1);
        assert_eq!(IsWindow(hwnd), 0);
        assert_eq!(DestroyWindow(hwnd), 0);
        assert_eq!(host.last_error(), 1400);
    }

    #[test]
    fn ntuser_register_class_accepts_atoms_and_unaligned_utf16_strings() {
        use crate::win32_ntuser_mf::{
            CreateWindowExW, DestroyWindow, RegisterClassExA, RegisterClassExW, SetWindowTextW,
            WndClassExA, WndClassExW, ntuser_window_title,
        };

        let host = crate::host_state::HleHostState::new();
        let _guard = host.activate();

        // Class atom (`< 0x10000`) passed in `lpsz_class_name` must NOT dereference low memory.
        let wc_a = WndClassExA {
            cb_size: std::mem::size_of::<WndClassExA>() as u32,
            style: 0,
            lpfn_wnd_proc: std::ptr::null(),
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: 0,
            h_icon: 0,
            h_cursor: 0,
            hbr_background: 0,
            lpsz_menu_name: std::ptr::null(),
            lpsz_class_name: 0xC001usize as *const u8,
            h_icon_sm: 0,
        };
        // SAFETY: Valid stack `WndClassExA` whose class name is a Win32 atom (`< 0x10000`).
        assert_ne!(unsafe { RegisterClassExA(&wc_a) }, 0);

        let wc_w_atom = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: 0,
            lpfn_wnd_proc: std::ptr::null(),
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: 0,
            h_icon: 0,
            h_cursor: 0,
            hbr_background: 0,
            lpsz_menu_name: std::ptr::null(),
            lpsz_class_name: 0xC002usize as *const u16,
            h_icon_sm: 0,
        };
        // SAFETY: Valid stack `WndClassExW` whose class name is a Win32 atom (`< 0x10000`).
        assert_ne!(unsafe { RegisterClassExW(&wc_w_atom) }, 0);

        // Odd-aligned (byte offset 1) UTF-16LE strings must be read cleanly without dropping.
        let encode_odd = |s: &str| -> Vec<u8> {
            let mut bytes = vec![0xEEu8]; // force odd address alignment
            for unit in s.encode_utf16().chain(std::iter::once(0u16)) {
                bytes.extend_from_slice(&unit.to_le_bytes());
            }
            bytes
        };
        let cls_bytes = encode_odd("OddClassW");
        let title1_bytes = encode_odd("OddTitle1");
        let title2_bytes = encode_odd("OddTitle2");
        let cls_ptr = cls_bytes.as_ptr().wrapping_add(1).cast::<u16>();
        let title1_ptr = title1_bytes.as_ptr().wrapping_add(1).cast::<u16>();
        let title2_ptr = title2_bytes.as_ptr().wrapping_add(1).cast::<u16>();
        assert_eq!((cls_ptr as usize) % 2, 1);

        let wc_w = WndClassExW {
            lpsz_class_name: cls_ptr,
            ..wc_w_atom
        };
        // SAFETY: Unaligned NUL-terminated UTF-16LE class string is handled via `read_unaligned`.
        let atom = unsafe { RegisterClassExW(&wc_w) };
        assert_ne!(atom, 0);

        // SAFETY: Both UTF-16LE strings are NUL-terminated at odd byte alignment.
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                cls_ptr,
                title1_ptr,
                0,
                0,
                0,
                800,
                600,
                0,
                0,
                0,
                std::ptr::null_mut(),
            )
        };
        assert_ne!(hwnd, 0);
        assert_eq!(ntuser_window_title(hwnd).as_deref(), Some("OddTitle1"));

        // SAFETY: Unaligned NUL-terminated UTF-16LE title string.
        assert_eq!(unsafe { SetWindowTextW(hwnd, title2_ptr) }, 1);
        assert_eq!(ntuser_window_title(hwnd).as_deref(), Some("OddTitle2"));
        assert_eq!(DestroyWindow(hwnd), 1);
    }
}

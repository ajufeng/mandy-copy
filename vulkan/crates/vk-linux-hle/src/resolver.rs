//! [`LinuxHleResolver`] implementing [`vk_linux_loader::ImportResolver`] to bind PE32+
//! imports (`kernelbase`, `kernel32`, `ntdll`, `xmem`, `d3d12_x`, `dstorage`, `dstorage_xs`,
//! `xgameruntime`, `xboxbvhbuilder`) directly to native `extern "win64"` Rust shims.

use rustc_hash::FxHashMap;
use vk_linux_loader::ImportResolver;

use crate::d3d12_bridge;
use crate::dstorage;
use crate::gameinput_evdev;
use crate::host_state::normalize_dll_name;
use crate::kernelbase;
use crate::ntdll;
use crate::threads;
use crate::xaudio2;
use crate::xgameruntime;
use crate::xmem;

/// `xgameruntime!XSystemGetDeviceType` (`extern "win64"`).
pub use crate::xgameruntime::XSystemGetDeviceType as xsystem_get_device_type;
/// `xgameruntime!XGameRuntimeInitialize` (`extern "win64"`).
pub use crate::xgameruntime::XGameRuntimeInitialize as xgame_runtime_initialize;
/// `xgameruntime!XGameRuntimeUninitialize` (`extern "win64"`).
pub use crate::xgameruntime::XGameRuntimeUninitialize as xgame_runtime_uninitialize;

/// Native Linux x86-64 PE import resolver binding Win32/Xbox DLLs to `extern "win64"` HLE shims.
#[derive(Default)]
pub struct LinuxHleResolver {
    overrides: FxHashMap<(String, String), usize>,
}

impl LinuxHleResolver {
    /// Creates a new [`LinuxHleResolver`] with all built-in `extern "win64"` HLE shims.
    pub fn new() -> Self {
        Self::default()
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

        match norm_dll.as_str() {
            "kernelbase"
            | "kernel32"
            | "api-ms-win-core-synch-l1-2-0"
            | "api-ms-win-core-synch-l1-1-0"
            | "api-ms-win-core-memory-l1-1-0"
            | "api-ms-win-core-profile-l1-1-0"
            | "api-ms-win-core-processthreads-l1-1-0"
            | "api-ms-win-core-processthreads-l1-1-1"
            | "api-ms-win-core-file-l1-1-0"
            | "api-ms-win-core-handle-l1-1-0"
            | "api-ms-win-core-libraryloader-l1-2-0"
            | "api-ms-win-core-libraryloader-l1-1-0"
            | "api-ms-win-core-errorhandling-l1-1-0"
            | "api-ms-win-core-sysinfo-l1-1-0"
            | "api-ms-win-core-sysinfo-l1-2-0" => resolve_kernelbase(name),
            "ntdll" => resolve_ntdll(name),
            "xmem" => resolve_xmem(name),
            "d3d12_x" | "d3d12_xs" | "d3d12" => resolve_d3d12(name),
            "dstorage" | "dstorage_xs" => resolve_dstorage(name),
            "xgameruntime" => resolve_xgameruntime(name),
            "xboxbvhbuilder" => resolve_bvh_builder(name),
            "xinput1_4" | "xinput9_1_0" | "xinput1_3" => resolve_xinput(name),
            "gameinput" => resolve_gameinput(name),
            "xaudio2_9" | "xaudio2_9redist" => resolve_xaudio2(name),
            _ => None,
        }
    }
}

impl ImportResolver for LinuxHleResolver {
    fn resolve_by_name(&self, dll: &str, name: &str) -> Option<usize> {
        self.resolve_export_by_name(dll, name)
    }

    fn resolve_by_ordinal(&self, dll: &str, ordinal: u16) -> Option<usize> {
        let norm_dll = normalize_dll_name(dll);
        match (norm_dll.as_str(), ordinal) {
            ("gameinput", 1) => Some(gameinput_evdev::GameInputCreate as *const () as usize),
            ("xaudio2_9" | "xaudio2_9redist", 1) => {
                Some(xaudio2::XAudio2Create as *const () as usize)
            }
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
}

fn resolve_kernelbase(name: &str) -> Option<usize> {
    let addr = match name {
        "VirtualAlloc" => kernelbase::VirtualAlloc as *const () as usize,
        "VirtualFree" => kernelbase::VirtualFree as *const () as usize,
        "VirtualProtect" => kernelbase::VirtualProtect as *const () as usize,
        "VirtualQuery" => kernelbase::VirtualQuery as *const () as usize,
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
        "ReleaseSRWLockExclusive" => kernelbase::ReleaseSRWLockExclusive as *const () as usize,
        "QueryPerformanceCounter" => kernelbase::QueryPerformanceCounter as *const () as usize,
        "QueryPerformanceFrequency" => kernelbase::QueryPerformanceFrequency as *const () as usize,
        "GetCurrentThreadId" => kernelbase::GetCurrentThreadId as *const () as usize,
        "GetCurrentProcessId" => kernelbase::GetCurrentProcessId as *const () as usize,
        "TlsAlloc" => kernelbase::TlsAlloc as *const () as usize,
        "TlsGetValue" => kernelbase::TlsGetValue as *const () as usize,
        "TlsSetValue" => kernelbase::TlsSetValue as *const () as usize,
        "TlsFree" => kernelbase::TlsFree as *const () as usize,
        "GetLastError" => kernelbase::GetLastError as *const () as usize,
        "SetLastError" => kernelbase::SetLastError as *const () as usize,
        "GetModuleHandleW" => kernelbase::GetModuleHandleW as *const () as usize,
        "GetProcAddress" => kernelbase::GetProcAddress as *const () as usize,
        "CreateFileW" => kernelbase::CreateFileW as *const () as usize,
        "ReadFile" => kernelbase::ReadFile as *const () as usize,
        "GetFileSizeEx" => kernelbase::GetFileSizeEx as *const () as usize,
        "CreateThread" => threads::CreateThread as *const () as usize,
        "ExitThread" => threads::ExitThread as *const () as usize,
        "GetExitCodeThread" => threads::GetExitCodeThread as *const () as usize,
        "ResumeThread" => threads::ResumeThread as *const () as usize,
        "SuspendThread" => threads::SuspendThread as *const () as usize,
        "GetCurrentThread" => threads::GetCurrentThread as *const () as usize,
        "SetThreadDescription" => threads::SetThreadDescription as *const () as usize,
        "GetSystemInfo" => ntdll::GetSystemInfo as *const () as usize,
        "GlobalMemoryStatusEx" => ntdll::GlobalMemoryStatusEx as *const () as usize,
        "RtlAddFunctionTable" => ntdll::RtlAddFunctionTable as *const () as usize,
        "RtlDeleteFunctionTable" => ntdll::RtlDeleteFunctionTable as *const () as usize,
        "RtlLookupFunctionEntry" => ntdll::RtlLookupFunctionEntry as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

fn resolve_ntdll(name: &str) -> Option<usize> {
    let addr = match name {
        "NtQueryVirtualMemory" => ntdll::NtQueryVirtualMemory as *const () as usize,
        "RtlAddFunctionTable" => ntdll::RtlAddFunctionTable as *const () as usize,
        "RtlDeleteFunctionTable" => ntdll::RtlDeleteFunctionTable as *const () as usize,
        "RtlLookupFunctionEntry" => ntdll::RtlLookupFunctionEntry as *const () as usize,
        _ => return None,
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
        "XMemVirtualAlloc" => xmem::XMemVirtualAlloc as *const () as usize,
        "XMemAllocatePhysicalPages" => xmem::XMemAllocatePhysicalPages as *const () as usize,
        "XMemFreePhysicalPages" => xmem::XMemFreePhysicalPages as *const () as usize,
        "XMemMapPhysicalPages" => xmem::XMemMapPhysicalPages as *const () as usize,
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

fn resolve_bvh_builder(name: &str) -> Option<usize> {
    let addr = match name {
        "GetRaytracingAccelerationStructurePrebuildInfo" => {
            d3d12_bridge::bvh_get_prebuild_info as *const () as usize
        }
        "BuildRaytracingAccelerationStructure" => d3d12_bridge::bvh_build_as as *const () as usize,
        "BuildRaytracingAccelerationStructureBatched2X" => {
            d3d12_bridge::bvh_build_as_batched_2x as *const () as usize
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
        assert!(r.resolve_by_name("XMEM.dll", "XMemMapPhysicalPages").is_some());
        assert!(r.resolve_by_name("D3D12_X.DLL", "D3D12XboxCreateDevice").is_some());
        assert!(r.resolve_by_name("d3d12_xs", "D3D12XboxCreateDevice").is_some());
        assert!(r.resolve_by_name("xgameruntime.dll", "XSystemGetDeviceType").is_some());
        assert!(r.resolve_by_name("unknown.dll", "Missing").is_none());
    }
}

//! In-process compilation of the runtime's own, self-contained HLSL.

use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::LazyLock;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, FreeLibrary, HMODULE};
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, DXC_CP_UTF8, DxcBuffer, IDxcBlob, IDxcCompiler3, IDxcIncludeHandler, IDxcResult,
};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES, D3DCompile};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::System::LibraryLoader::{
    GetModuleHandleW, GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows::core::{Error, GUID, HRESULT, Interface, PCSTR, PCWSTR, Result, s, w};

pub(super) enum CompiledShader {
    Fxc(ID3DBlob),
    Dxc(IDxcBlob),
}

impl CompiledShader {
    pub(super) fn bytes(&self) -> Result<&[u8]> {
        // SAFETY: each pointer and size describe the bytes of the compiler blob we still own.
        unsafe {
            match self {
                Self::Fxc(blob) => blob_bytes(blob, blob.GetBufferPointer(), blob.GetBufferSize()),
                Self::Dxc(blob) => blob_bytes(blob, blob.GetBufferPointer(), blob.GetBufferSize()),
            }
        }
        .ok_or_else(Error::empty)
    }
}

/// Compiles owned runtime HLSL as native Windows does, or through app-local DXC on Wine.
/// This diagnostics entry point uses the same path as the runtime's SM 5.1 helpers.
///
/// # Safety
/// `entry` and `target` must point to readable NUL-terminated names for the duration of the call.
#[cfg(feature = "diagnostics")]
#[doc(hidden)]
pub unsafe fn compile_runtime_hlsl(source: &str, entry: PCSTR, target: PCSTR, flags: u32) -> Result<Vec<u8>> {
    // SAFETY: the caller supplies valid entry and target names; the source name is optional.
    let code = unsafe { compile_named(source, PCSTR::null(), entry, target, flags)? };
    Ok(code.bytes()?.to_vec())
}

/// # Safety
/// `entry`, `target`, and a non-null `name` must be readable NUL-terminated names.
pub(super) unsafe fn compile_named(source: &str, name: PCSTR, entry: PCSTR, target: PCSTR, flags: u32) -> Result<CompiledShader> {
    // DXC supports unbounded descriptor tables by default. Leave profiles and flags we
    // don't translate to FXC so they are not silently changed.
    if flags & !D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES == 0 && on_wine() {
        // SAFETY: target is a null-terminated profile as required above.
        let profile = match unsafe { target.as_bytes() } {
            b"cs_5_1" => Some(w!("cs_6_0")),
            b"ps_5_1" => Some(w!("ps_6_0")),
            b"vs_5_1" => Some(w!("vs_6_0")),
            _ => None,
        };
        if let Some(profile) = profile {
            static DXC: LazyLock<Option<CreateInstance>> = LazyLock::new(|| match load_dxc() {
                Ok(create) => Some(create),
                Err(error) => {
                    tracing::warn!(%error, "app-local DXC unavailable; using FXC on Wine (embedded root signatures may be missing)");
                    None
                }
            });
            if let Some(create) = *DXC {
                // SAFETY: entry is a null-terminated name as required above.
                let entry = std::str::from_utf8(unsafe { entry.as_bytes() })
                    .map_err(|_| Error::new(E_INVALIDARG, "DXC entry point must be UTF-8"))?;
                return compile_dxc(create, source, entry, profile);
            }
        }
    }

    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call, and both out pointers are ours.
    let compiled = unsafe {
        D3DCompile(source.as_ptr().cast(), source.len(), name, None, None, entry, target, flags, 0, &mut code, Some(&mut errors))
    };
    if let Err(error) = compiled {
        if let Some(errors) = errors {
            // SAFETY: pointer and size refer to this live compiler blob.
            if let Some(text) = unsafe { blob_bytes(&errors, errors.GetBufferPointer(), errors.GetBufferSize()) } {
                tracing::warn!("FXC: {}", String::from_utf8_lossy(text).trim_end_matches('\0'));
            }
        }
        return Err(error);
    }
    code.map(CompiledShader::Fxc).ok_or_else(Error::empty)
}

fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        // SAFETY: ntdll is loaded for the lifetime of the process; these names are terminated.
        unsafe {
            GetModuleHandleW(w!("ntdll.dll"))
                .is_ok_and(|ntdll| GetProcAddress(ntdll, s!("wine_get_version")).is_some())
        }
    });
    *WINE
}

type CreateInstance = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

fn load_app_dll(path: &Path) -> Result<HMODULE> {
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: called with a fully qualified path beside the executable, encoded with a NUL.
    unsafe { LoadLibraryExW(PCWSTR(name.as_ptr()), None, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map_err(|error| Error::new(error.code(), format!("{}: {error}", path.display())))
}

fn load_dxc() -> Result<CreateInstance> {
    let exe = std::env::current_exe().map_err(|error| Error::new(E_FAIL, error.to_string()))?;
    let dir = exe.parent().filter(|dir| dir.is_absolute()).ok_or_else(|| Error::new(E_FAIL, "no executable directory"))?;
    let compiler = load_app_dll(&dir.join("dxcompiler.dll"))?;
    // SAFETY: initialized module and NUL-terminated export name.
    let factory = unsafe { GetProcAddress(compiler, s!("DxcCreateInstance")) }
        .ok_or_else(|| Error::new(Error::from_thread().code(), "dxcompiler.dll has no DxcCreateInstance export"))
        .and_then(|factory| {
            // Keep both DLL references for the life of the process. Preload the matching validator
            // by absolute path so DXC's later lookup by base name finds it without a path search.
            load_app_dll(&dir.join("dxil.dll"))?;
            // SAFETY: resolved the named DXC export; CreateInstance matches dxcapi.h.
            Ok(unsafe { std::mem::transmute::<_, CreateInstance>(factory) })
        });
    if factory.is_err() {
        // SAFETY: we own this reference and won't use the address after an unsuccessful load.
        let _ = unsafe { FreeLibrary(compiler) };
    }
    factory
}

fn compile_dxc(create: CreateInstance, source: &str, entry: &str, profile: PCWSTR) -> Result<CompiledShader> {
    let mut compiler = None::<IDxcCompiler3>;
    // SAFETY: the factory is from the retained DLL, and Option<COM interface> is its nullable out pointer.
    unsafe { create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, (&mut compiler as *mut Option<IDxcCompiler3>).cast()).ok()? };
    let compiler = compiler.ok_or_else(Error::empty)?;
    let entry: Vec<u16> = entry.encode_utf16().chain([0]).collect();
    let buffer = DxcBuffer { Ptr: source.as_ptr().cast(), Size: source.len(), Encoding: DXC_CP_UTF8.0 };
    let args = [
        w!("leonida.hlsl"), w!("-E"), PCWSTR(entry.as_ptr()), w!("-T"), profile,
        w!("-HV"), w!("2016"), w!("-flegacy-macro-expansion"), w!("-O1"),
    ];
    // SAFETY: buffer and arguments are readable and live for this synchronous compile. No includes.
    unsafe {
        let result: IDxcResult = compiler.Compile(&buffer, Some(&args), None::<&IDxcIncludeHandler>)?;
        let status = result.GetStatus()?;
        if let Err(error) = status.ok() {
            if let Ok(errors) = result.GetErrorBuffer() {
                if let Some(text) = blob_bytes(&errors, errors.GetBufferPointer(), errors.GetBufferSize()) {
                    return Err(Error::new(status, String::from_utf8_lossy(text).trim_end_matches('\0')));
                }
            }
            return Err(error);
        }
        result.GetResult().map(CompiledShader::Dxc)
    }
}

/// # Safety
/// The pointer and size must describe the immutable bytes of `blob`.
unsafe fn blob_bytes(_blob: &impl Interface, pointer: *mut c_void, size: usize) -> Option<&[u8]> {
    if pointer.is_null() || size == 0 || size > isize::MAX as usize {
        return None;
    }
    // SAFETY: the caller ties the range to the owning blob, and its length and pointer were checked.
    Some(unsafe { std::slice::from_raw_parts(pointer.cast(), size) })
}

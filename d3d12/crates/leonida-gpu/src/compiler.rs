//! In-process compilation of the runtime's own, self-contained HLSL.

use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, FreeLibrary, HMODULE};
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, DXC_CP_UTF8, DXC_OUT_ERRORS, DxcBuffer, IDxcBlob, IDxcBlobUtf8, IDxcBlobUtf16, IDxcCompiler3,
    IDxcIncludeHandler, IDxcResult,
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

/// Maps a `D3DCompile` target and flag mask to its DXC Shader Model 6.0 equivalent on Wine.
///
/// Native Windows (`wine == false`) intentionally stays on system FXC so Windows shader
/// compilation is unchanged; `compiler/tests.rs` exercises both this routing policy and `compile_dxc`.
fn dxc_profile_for(wine: bool, target: &[u8], flags: u32) -> Option<PCWSTR> {
    // DXC supports unbounded descriptor tables by default. Leave profiles and flags we
    // don't translate to FXC so they are not silently changed.
    if !wine || flags & !D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES != 0 {
        return None;
    }
    match target {
        b"cs_5_1" => Some(w!("cs_6_0")),
        b"ps_5_1" => Some(w!("ps_6_0")),
        b"vs_5_1" => Some(w!("vs_6_0")),
        _ => None,
    }
}

/// # Safety
/// `entry`, `target`, and a non-null `name` must be readable NUL-terminated names.
pub(super) unsafe fn compile_named(
    source: &str,
    name: PCSTR,
    entry: PCSTR,
    target: PCSTR,
    flags: u32,
) -> Result<CompiledShader> {
    // SAFETY: target is a NUL-terminated profile as required above.
    if let Some(profile) = dxc_profile_for(on_wine(), unsafe { target.as_bytes() }, flags) {
        static DXC: LazyLock<Option<Dxc>> = LazyLock::new(|| match load_dxc() {
            Ok(dxc) => Some(dxc),
            Err(error) => {
                tracing::warn!(
                    %error,
                    "app-local DXC unavailable; falling back to FXC on Wine (embedded root signatures may be missing)"
                );
                None
            }
        });
        if let Some(dxc) = DXC.as_ref() {
            // SAFETY: entry is a NUL-terminated name as required above.
            let entry = std::str::from_utf8(unsafe { entry.as_bytes() })
                .map_err(|_| Error::new(E_INVALIDARG, "DXC entry point must be UTF-8"))?;
            // Once DXC is loaded, compile errors return directly without retrying Wine's FXC.
            return compile_dxc(dxc, source, entry, profile);
        }
    }

    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call, and both out pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            entry,
            target,
            flags,
            0,
            &mut code,
            Some(&mut errors),
        )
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

struct SendCompiler(IDxcCompiler3);

// SAFETY: `DxcCreateInstance` binds DXC's stateless process-wide default allocator, and
// `Dxc::compiler` serializes every COM call behind a `Mutex` so the instance is never
// entered concurrently across threads.
unsafe impl Send for SendCompiler {}

struct Dxc {
    compiler: Mutex<SendCompiler>,
}

fn load_app_dll(path: &Path) -> Result<HMODULE> {
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: called with a fully qualified path, encoded as UTF-16 with a trailing NUL.
    unsafe { LoadLibraryExW(PCWSTR(name.as_ptr()), None, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map_err(|error| Error::new(error.code(), format!("{}: {error}", path.display())))
}

fn load_dxc() -> Result<Dxc> {
    let exe = std::env::current_exe().map_err(|error| Error::new(E_FAIL, error.to_string()))?;
    let dir = exe
        .parent()
        .filter(|dir| dir.is_absolute())
        .ok_or_else(|| Error::new(E_FAIL, "no executable directory"))?;
    load_dxc_from(dir)
}

fn load_dxc_from(dir: &Path) -> Result<Dxc> {
    let compiler_dll = load_app_dll(&dir.join("dxcompiler.dll"))?;
    // SAFETY: initialized module and NUL-terminated export name.
    let factory = match unsafe { GetProcAddress(compiler_dll, s!("DxcCreateInstance")) } {
        Some(factory) => {
            // SAFETY: resolved the named DXC export; CreateInstance matches dxcapi.h.
            unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, CreateInstance>(factory) }
        }
        None => {
            let error = Error::new(Error::from_thread().code(), "dxcompiler.dll has no DxcCreateInstance export");
            // SAFETY: we own this reference and won't use any address from it.
            let _ = unsafe { FreeLibrary(compiler_dll) };
            return Err(error);
        }
    };
    // Preload the matching validator by absolute path so DXC's later lookup by base name
    // finds it without searching PATH or System32.
    let dxil_dll = match load_app_dll(&dir.join("dxil.dll")) {
        Ok(dll) => dll,
        Err(error) => {
            // SAFETY: we own this reference and won't call `factory` after a failed validator load.
            let _ = unsafe { FreeLibrary(compiler_dll) };
            return Err(error);
        }
    };
    let mut compiler = None::<IDxcCompiler3>;
    // SAFETY: `factory` comes from `compiler_dll`, and `Option<IDxcCompiler3>` is its nullable COM out-pointer.
    let created = unsafe {
        factory(
            &CLSID_DxcCompiler,
            &IDxcCompiler3::IID,
            (&mut compiler as *mut Option<IDxcCompiler3>).cast(),
        )
        .ok()
    }
    .and_then(|()| compiler.ok_or_else(|| Error::new(E_FAIL, "DxcCreateInstance returned no IDxcCompiler3")));
    match created {
        Ok(compiler) => {
            // Keep both DLL handles loaded for the life of the process so the cached COM
            // compiler and DXC's validator lookup remain resident.
            let _ = (compiler_dll, dxil_dll);
            Ok(Dxc {
                compiler: Mutex::new(SendCompiler(compiler)),
            })
        }
        Err(error) => {
            // SAFETY: no COM object survived; release both DLL references we just took.
            unsafe {
                let _ = FreeLibrary(dxil_dll);
                let _ = FreeLibrary(compiler_dll);
            }
            Err(error)
        }
    }
}

fn invoke_dxc(dxc: &Dxc, source: &str, entry: &str, profile: PCWSTR) -> Result<IDxcResult> {
    let entry: Vec<u16> = entry.encode_utf16().chain([0]).collect();
    let buffer = DxcBuffer {
        Ptr: source.as_ptr().cast(),
        Size: source.len(),
        Encoding: DXC_CP_UTF8.0,
    };
    let args = [
        w!("leonida.hlsl"),
        w!("-E"),
        PCWSTR(entry.as_ptr()),
        w!("-T"),
        profile,
        w!("-HV"),
        w!("2016"),
        w!("-flegacy-macro-expansion"),
        w!("-O1"),
    ];
    let guard = dxc.compiler.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // SAFETY: buffer and arguments are readable and live for this synchronous compile;
    // the mutex serializes access to the cached `IDxcCompiler3`. No includes.
    unsafe { guard.0.Compile(&buffer, Some(&args), None::<&IDxcIncludeHandler>) }
}

fn compile_dxc(dxc: &Dxc, source: &str, entry: &str, profile: PCWSTR) -> Result<CompiledShader> {
    let result = invoke_dxc(dxc, source, entry, profile).inspect_err(|error| {
        let hr = error.code().0 as u32;
        tracing::warn!("DXC: Compile failed ({hr:#010x}): {error}");
    })?;
    // SAFETY: result is a live DXC result from the synchronous call above.
    unsafe {
        let status = result.GetStatus().inspect_err(|error| {
            let hr = error.code().0 as u32;
            tracing::warn!("DXC: GetStatus failed ({hr:#010x}): {error}");
        })?;
        if status.is_err() {
            return Err(dxc_status_error(status, dxc_errors(&result)));
        }
        result
            .GetResult()
            .inspect_err(|error| {
                let hr = error.code().0 as u32;
                tracing::warn!("DXC: GetResult failed ({hr:#010x}): {error}");
            })
            .map(CompiledShader::Dxc)
    }
}

fn dxc_status_error(status: HRESULT, message: Option<String>) -> Error {
    let hr = status.0 as u32;
    let message = message.unwrap_or_else(|| format!("compilation failed without diagnostic output ({hr:#010x})"));
    tracing::warn!("DXC: {message}");
    Error::new(status, message)
}

/// # Safety
/// `result` must be a live DXC compile result on the current thread.
unsafe fn dxc_errors(result: &IDxcResult) -> Option<String> {
    if unsafe { result.HasOutput(DXC_OUT_ERRORS) }.as_bool() {
        let mut output_name = None::<IDxcBlobUtf16>;
        let mut errors = None::<IDxcBlobUtf8>;
        if unsafe { result.GetOutput(DXC_OUT_ERRORS, &mut output_name, &mut errors) }.is_ok()
            && let Some(errors) = errors
        {
            // SAFETY: pointer and length describe the UTF-8 bytes owned by `errors`.
            if let Some(text) = unsafe {
                blob_bytes(&errors, errors.GetStringPointer().0.cast_mut().cast(), errors.GetStringLength())
            } {
                let message = String::from_utf8_lossy(text).trim_end_matches('\0').trim_end().to_owned();
                if !message.is_empty() {
                    return Some(message);
                }
            }
        }
    }
    if let Ok(errors) = unsafe { result.GetErrorBuffer() } {
        // SAFETY: pointer and size describe the fallback diagnostic blob owned by `errors`.
        if let Some(text) = unsafe { blob_bytes(&errors, errors.GetBufferPointer(), errors.GetBufferSize()) } {
            let message = String::from_utf8_lossy(text).trim_end_matches('\0').trim_end().to_owned();
            if !message.is_empty() {
                return Some(message);
            }
        }
    }
    None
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

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use tests::test_dxc_compile;

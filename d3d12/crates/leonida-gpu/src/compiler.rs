//! In-process compilation of the runtime's own, self-contained HLSL.

use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::LazyLock;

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
    load_dxc_from(dir)
}

fn load_dxc_from(dir: &Path) -> Result<CreateInstance> {
    let compiler = load_app_dll(&dir.join("dxcompiler.dll"))?;
    // SAFETY: initialized module and NUL-terminated export name.
    let factory = unsafe { GetProcAddress(compiler, s!("DxcCreateInstance")) }
        .ok_or_else(|| Error::new(Error::from_thread().code(), "dxcompiler.dll has no DxcCreateInstance export"))
        .and_then(|factory| {
            // Keep both DLL references for the life of the process. Preload the matching validator
            // by absolute path so DXC's later lookup by base name finds it without a path search.
            load_app_dll(&dir.join("dxil.dll"))?;
            // SAFETY: resolved the named DXC export; CreateInstance matches dxcapi.h.
            Ok(unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, CreateInstance>(factory) })
        });
    if factory.is_err() {
        // SAFETY: we own this reference and won't use the address after an unsuccessful load.
        let _ = unsafe { FreeLibrary(compiler) };
    }
    factory
}

fn invoke_dxc(create: CreateInstance, source: &str, entry: &str, profile: PCWSTR) -> Result<IDxcResult> {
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
    unsafe { compiler.Compile(&buffer, Some(&args), None::<&IDxcIncludeHandler>) }
}

fn compile_dxc(create: CreateInstance, source: &str, entry: &str, profile: PCWSTR) -> Result<CompiledShader> {
    let result = invoke_dxc(create, source, entry, profile)?;
    // SAFETY: result is a live DXC result from the synchronous call above.
    unsafe {
        let status = result.GetStatus()?;
        if let Err(error) = status.ok() {
            if let Some(message) = dxc_errors(&result) {
                tracing::warn!("DXC: {message}");
                return Err(Error::new(status, message));
            }
            return Err(error);
        }
        result.GetResult().map(CompiledShader::Dxc)
    }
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
fn test_dxc_factory() -> Option<CreateInstance> {
    static TEST_DXC: LazyLock<Option<CreateInstance>> = LazyLock::new(|| {
        let pair = |dir: &Path| dir.is_absolute() && dir.join("dxcompiler.dll").is_file() && dir.join("dxil.dll").is_file();
        if let Some(dir) = std::env::var_os("LEONIDA_TEST_DXC_DIR").map(std::path::PathBuf::from).filter(|d| pair(d)) {
            return load_dxc_from(&dir).ok();
        }
        if let Ok(create) = load_dxc() {
            return Some(create);
        }
        let kits = std::path::PathBuf::from(std::env::var_os("ProgramFiles(x86)")?).join("Windows Kits").join("10").join("bin");
        let mut candidates: Vec<std::path::PathBuf> = std::fs::read_dir(kits)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path().join("x64")))
            .filter(|d| pair(d))
            .collect();
        candidates.sort();
        candidates.into_iter().rev().find_map(|dir| load_dxc_from(&dir).ok())
    });
    *TEST_DXC
}

#[cfg(test)]
pub(crate) fn test_dxc_compile(source: &str, entry: &str, profile: PCWSTR) -> Option<Result<Vec<u8>>> {
    let create = test_dxc_factory()?;
    Some(compile_dxc(create, source, entry, profile).and_then(|code| Ok(code.bytes()?.to_vec())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12PipelineState, ID3D12RootSignature,
    };

    #[test]
    fn native_compile_preserves_embedded_root_signatures_and_reports_invalid_hlsl() {
        // SAFETY: literal NUL-terminated names.
        let cs = unsafe {
            compile_named(crate::host::CARD_COMPARE, s!("card compare"), s!("main"), s!("cs_5_1"), 0)
        }
        .expect("CARD_COMPARE compiles with FXC");
        let bytes = cs.bytes().expect("compiled bytes");
        assert!(!bytes.is_empty());

        let unbounded = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=unbounded))"
ByteAddressBuffer tables[] : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature("UAV(u0), " RS)]
[numthreads(1, 1, 1)]
void main() { out_buf.Store(0, tables[0].Load(0)); }
"#;
        // SAFETY: literal NUL-terminated names.
        let table_cs = unsafe {
            compile_named(
                unbounded,
                s!("unbounded"),
                s!("main"),
                s!("cs_5_1"),
                D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES,
            )
        }
        .expect("unbounded descriptor table shader compiles");
        let table_bytes = table_cs.bytes().expect("compiled bytes");

        if let Some(host) = crate::host::host() {
            // SAFETY: valid compiled blobs with embedded root signatures.
            unsafe {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).expect("CARD_COMPARE root signature");
                let _pso: ID3D12PipelineState = host
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                        ..Default::default()
                    })
                    .expect("CARD_COMPARE compute PSO");
                let _table_root: ID3D12RootSignature =
                    host.device.CreateRootSignature(0, table_bytes).expect("unbounded table root signature");
            }
        }

        // SAFETY: literal NUL-terminated names.
        let bad = unsafe { compile_named("void main( {", s!("invalid"), s!("main"), s!("cs_5_1"), 0) };
        assert!(bad.is_err(), "invalid HLSL must fail compilation");
    }

    #[test]
    fn dxc_compiles_card_compare_with_embedded_root_signature_and_utf8_errors() {
        let Some(create) = test_dxc_factory() else {
            eprintln!("skipping DXC unit check: no dxcompiler.dll + dxil.dll pair found");
            return;
        };
        let compiled = compile_dxc(create, crate::host::CARD_COMPARE, "main", w!("cs_6_0"))
            .expect("DXC compiles CARD_COMPARE as cs_6_0");
        let bytes = compiled.bytes().expect("compiled bytes");
        assert!(!bytes.is_empty());
        if let Some(host) = crate::host::host() {
            // SAFETY: signed DXIL blob with embedded root signature.
            unsafe {
                let root: ID3D12RootSignature =
                    host.device.CreateRootSignature(0, bytes).expect("DXC CARD_COMPARE root signature");
                let _pso: ID3D12PipelineState = host
                    .device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                        ..Default::default()
                    })
                    .expect("DXC CARD_COMPARE compute PSO");
            }
        }

        let bad = invoke_dxc(create, "void main( { not_hlsl;", "main", w!("cs_6_0"))
            .expect("DXC returns a result for invalid HLSL");
        // Check DXC's own output directly because Wine may not preserve extended Error::new text.
        // SAFETY: bad is a live DXC result from the call above.
        let status = unsafe { bad.GetStatus() }.expect("DXC compile status");
        assert!(status.is_err(), "invalid HLSL must fail DXC compilation");
        let msg = unsafe { dxc_errors(&bad) }.expect("DXC diagnostic text");
        assert!(msg.contains("error:"), "expected UTF-8 DXC diagnostic, got: {msg:?}");
        assert!(compile_dxc(create, "void main( { not_hlsl;", "main", w!("cs_6_0")).is_err());
    }
}

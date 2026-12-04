//! The DXIL validator in `dxil.dll` (`IDxcValidator`), for tests and the
//! offline batch. Translated shaders do not need it: they carry the
//! container hash we compute (`container::hash`).
//!
//! The DLL is found at `LEONIDA_DXIL` if set, else the newest Windows SDK's
//! `bin\<version>\x64\dxil.dll`, else wherever `LoadLibrary` finds it.

use std::ffi::{OsString, c_void};
use std::path::{Path, PathBuf};

use windows_sys::Win32::Foundation::FreeLibrary;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

type Hresult = i32;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_DXC_VALIDATOR: Guid = Guid(
    0x8ca3_e215,
    0xf728,
    0x4cf3,
    [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1],
);
const IID_IDXC_VALIDATOR: Guid = Guid(
    0xa6e8_2bd2,
    0x1fd7,
    0x4826,
    [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a],
);
/// `DxcValidatorFlags_InPlaceEdit`: sign the container we pass.
const IN_PLACE_EDIT: u32 = 1;

type CreateInstance =
    unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

/// COM object: a pointer to a table of method pointers.
type Object = *mut *const usize;

unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
    // SAFETY: the caller names a slot of the object's interface.
    unsafe { std::mem::transmute_copy(&*(*obj).add(slot)) }
}

unsafe fn release(obj: Object) {
    if !obj.is_null() {
        // SAFETY: slot 2 of every COM interface is Release.
        unsafe { method::<unsafe extern "system" fn(Object) -> u32>(obj, 2)(obj) };
    }
}

/// One owned COM reference, released exactly once even on early returns.
struct ComPtr(Object);

impl Drop for ComPtr {
    fn drop(&mut self) {
        // SAFETY: we own one reference; `release` no-ops on null.
        unsafe { release(self.0) };
    }
}

/// An `IDxcBlob` over our bytes: QueryInterface, AddRef, Release,
/// GetBufferPointer, GetBufferSize. Lives on the caller's stack.
#[repr(C)]
struct Blob {
    vtable: *const BlobVtable,
    data: *mut u8,
    len: usize,
}

/// IUnknown and IDxcBlob, as raw GUID bytes.
const IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
const IDXC_BLOB: [u8; 16] = [
    0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02,
];

unsafe extern "system" fn blob_qi(
    this: *mut Blob,
    iid: *const [u8; 16],
    out: *mut *mut c_void,
) -> Hresult {
    // SAFETY: the validator passes valid pointers.
    unsafe {
        if *iid == IUNKNOWN || *iid == IDXC_BLOB {
            *out = this.cast();
            0
        } else {
            *out = std::ptr::null_mut();
            0x8000_4002_u32 as i32 // E_NOINTERFACE
        }
    }
}
unsafe extern "system" fn blob_ref(_: *mut Blob) -> u32 {
    1
}
unsafe extern "system" fn blob_ptr(this: *mut Blob) -> *mut u8 {
    // SAFETY: `this` is our blob.
    unsafe { (*this).data }
}
unsafe extern "system" fn blob_len(this: *mut Blob) -> usize {
    // SAFETY: `this` is our blob.
    unsafe { (*this).len }
}

#[repr(C)]
struct BlobVtable {
    qi: unsafe extern "system" fn(*mut Blob, *const [u8; 16], *mut *mut c_void) -> Hresult,
    add_ref: unsafe extern "system" fn(*mut Blob) -> u32,
    release: unsafe extern "system" fn(*mut Blob) -> u32,
    ptr: unsafe extern "system" fn(*mut Blob) -> *mut u8,
    len: unsafe extern "system" fn(*mut Blob) -> usize,
}

static BLOB_VTABLE: BlobVtable = BlobVtable {
    qi: blob_qi,
    add_ref: blob_ref,
    release: blob_ref,
    ptr: blob_ptr,
    len: blob_len,
};

pub struct Validator {
    object: Object,
}

// SAFETY: the validator object is free-threaded (DXC's validator has no
// thread affinity); calls are serialised by `&mut self`.
unsafe impl Send for Validator {}

fn sdk_version_key(path: &Path) -> (u8, Vec<u64>) {
    let parsed = path
        .parent()
        .and_then(Path::parent)
        .and_then(Path::file_name)
        .and_then(|name| {
            name.to_str()?
                .split('.')
                .map(|part| part.parse::<u64>().ok())
                .collect::<Option<Vec<_>>>()
        });
    match parsed {
        Some(parts) => (1, parts),
        None => (0, Vec::new()),
    }
}

fn default_path_from(env_override: Option<OsString>, kits: &Path) -> Option<PathBuf> {
    if let Some(p) = env_override.filter(|v| !v.is_empty()) {
        return Some(p.into());
    }
    std::fs::read_dir(kits)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path().join(r"x64\dxil.dll"))
        .filter(|p| p.exists())
        .max_by(|a, b| sdk_version_key(a).cmp(&sdk_version_key(b)).then_with(|| a.cmp(b)))
}

impl Validator {
    /// Where `dxil.dll` is looked for.
    pub fn default_path() -> Option<PathBuf> {
        default_path_from(
            std::env::var_os("LEONIDA_DXIL"),
            Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin"),
        )
    }

    /// Loads `path`'s validator (or `dxil.dll` from the DLL search path).
    pub fn load(path: Option<&std::path::Path>) -> Result<Self, String> {
        let name: Vec<u16> = path
            .map_or_else(|| "dxil.dll".into(), |p| p.as_os_str().to_owned())
            .to_string_lossy()
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: plain Win32 calls with a NUL-terminated name.
        unsafe {
            let module = LoadLibraryW(name.as_ptr());
            if module.is_null() {
                let display = String::from_utf16_lossy(&name[..name.len().saturating_sub(1)]);
                return Err(format!("cannot load {display}"));
            }
            let Some(create) = GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast()) else {
                FreeLibrary(module);
                return Err("dxil.dll lacks DxcCreateInstance".into());
            };
            let create: CreateInstance = std::mem::transmute(create);
            let mut object = std::ptr::null_mut();
            let hr = create(&CLSID_DXC_VALIDATOR, &IID_IDXC_VALIDATOR, &mut object);
            if hr < 0 || object.is_null() {
                FreeLibrary(module);
                return Err(format!("DxcCreateInstance(validator) failed: {hr:#x}"));
            }
            Ok(Validator {
                object: object.cast(),
            })
        }
    }

    /// Validates `container` and signs it in place; the error text if it
    /// is rejected.
    pub fn validate(&mut self, container: &mut [u8]) -> Result<(), String> {
        // SAFETY: `self.object` is a live validator and the caller holds the
        // only mutable borrow of it for the duration of the call.
        unsafe { validate_with(self.object, container) }
    }
}

/// Calls `IDxcValidator::Validate` and reads the outcome from its result.
///
/// # Safety
/// `object` must be a live `IDxcValidator` whose only owner is the caller.
unsafe fn validate_with(object: Object, container: &mut [u8]) -> Result<(), String> {
    let mut blob = Blob {
        vtable: &BLOB_VTABLE,
        data: container.as_mut_ptr(),
        len: container.len(),
    };
    // SAFETY: IDxcValidator::Validate (slot 3) with our blob; then
    // IDxcOperationResult GetStatus (3) and GetErrorBuffer (5), and
    // IDxcBlob GetBufferPointer (3) / GetBufferSize (4). Every COM object
    // returned by an out-parameter is owned by a `ComPtr` from that point.
    unsafe {
        let mut raw_result: Object = std::ptr::null_mut();
        let validate: unsafe extern "system" fn(
            Object,
            *mut Blob,
            u32,
            *mut Object,
        ) -> Hresult = method(object, 3);
        let hr = validate(object, &mut blob, IN_PLACE_EDIT, &mut raw_result);
        let result = ComPtr(raw_result);
        if hr < 0 || result.0.is_null() {
            return Err(format!("Validate failed: {hr:#x}"));
        }

        let mut status = 0;
        let get_status: unsafe extern "system" fn(Object, *mut Hresult) -> Hresult =
            method(result.0, 3);
        let status_hr = get_status(result.0, &mut status);
        if status_hr < 0 {
            return Err(format!("GetStatus failed: {status_hr:#x}"));
        }
        if status >= 0 {
            return Ok(());
        }

        let mut raw_errors: Object = std::ptr::null_mut();
        let get_errors: unsafe extern "system" fn(Object, *mut Object) -> Hresult =
            method(result.0, 5);
        let errors_hr = get_errors(result.0, &mut raw_errors);
        let errors = ComPtr(raw_errors);
        let mut text = String::new();
        if errors_hr >= 0 && !errors.0.is_null() {
            let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(errors.0, 3);
            let len: unsafe extern "system" fn(Object) -> usize = method(errors.0, 4);
            let ptr = ptr(errors.0);
            let len = len(errors.0);
            if !ptr.is_null() && len > 0 {
                let bytes = std::slice::from_raw_parts(ptr, len);
                text = String::from_utf8_lossy(bytes)
                    .trim_end_matches('\0')
                    .trim()
                    .into();
            }
        }
        if text.is_empty() {
            text = format!("rejected ({status:#x})");
        }
        Err(text)
    }
}

impl Drop for Validator {
    fn drop(&mut self) {
        // SAFETY: we own one reference.
        unsafe { release(self.object) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "leonida-validator-test-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn add_sdk(&self, version: &str) -> PathBuf {
            let dll = self.0.join(version).join("x64").join("dxil.dll");
            std::fs::create_dir_all(dll.parent().unwrap()).unwrap();
            std::fs::write(&dll, []).unwrap();
            dll
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn sdk_version_sorting_prefers_numerically_newest() {
        let kits = TempDir::new();
        kits.add_sdk("10.0.9999.0");
        kits.add_sdk("10.0.19041.0");
        let newest = kits.add_sdk("10.0.26100.0");
        assert_eq!(default_path_from(None, &kits.0), Some(newest));
    }

    #[test]
    fn empty_leonida_dxil_falls_back_to_windows_kits() {
        let kits = TempDir::new();
        let newest = kits.add_sdk("10.0.26100.0");
        assert_eq!(default_path_from(Some(OsString::new()), &kits.0), Some(newest));
    }

    #[test]
    fn explicit_leonida_dxil_is_returned() {
        let kits = TempDir::new();
        kits.add_sdk("10.0.26100.0");
        assert_eq!(
            default_path_from(Some(OsString::from("custom/dxil.dll")), &kits.0),
            Some(PathBuf::from("custom/dxil.dll"))
        );
    }

    #[test]
    fn load_missing_dll_error_has_no_trailing_nul() {
        let err = match Validator::load(Some(Path::new("leonida_nonexistent_dxil_99999.dll"))) {
            Ok(_) => panic!("expected missing DLL load to fail"),
            Err(err) => err,
        };
        assert!(err.contains("leonida_nonexistent_dxil_99999.dll"), "{err:?}");
        assert!(!err.contains('\0'), "unexpected trailing NUL in error: {err:?}");
    }
}

/// Synthetic COM objects for the HRESULT and ownership paths of `validate_with`.
#[cfg(test)]
mod com_tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::LazyLock;

    /// The first two slots every fake interface shares.
    #[repr(C)]
    struct Header {
        vtable: *const usize,
        releases: Cell<u32>,
    }

    #[repr(C)]
    struct FakeValidator {
        header: Header,
        result: Object,
        hr: Hresult,
    }

    #[repr(C)]
    struct FakeResult {
        header: Header,
        status: Hresult,
        status_hr: Hresult,
        errors: Object,
        errors_hr: Hresult,
    }

    #[repr(C)]
    struct FakeBlob {
        header: Header,
        data: *const u8,
        len: usize,
    }

    unsafe extern "system" fn count_release(obj: Object) -> u32 {
        // SAFETY: every fake object starts with `Header`.
        unsafe {
            let header = &*obj.cast::<Header>();
            header.releases.set(header.releases.get() + 1);
            0
        }
    }

    unsafe extern "system" fn fake_validate(
        obj: Object,
        _blob: *mut Blob,
        _flags: u32,
        out: *mut Object,
    ) -> Hresult {
        // SAFETY: this slot is only called on `FakeValidator` objects.
        unsafe {
            let fake = &*obj.cast::<FakeValidator>();
            *out = fake.result;
            fake.hr
        }
    }

    unsafe extern "system" fn fake_get_status(obj: Object, out: *mut Hresult) -> Hresult {
        // SAFETY: this slot is only called on `FakeResult` objects.
        unsafe {
            let fake = &*obj.cast::<FakeResult>();
            *out = fake.status;
            fake.status_hr
        }
    }

    unsafe extern "system" fn fake_get_errors(obj: Object, out: *mut Object) -> Hresult {
        // SAFETY: this slot is only called on `FakeResult` objects.
        unsafe {
            let fake = &*obj.cast::<FakeResult>();
            *out = fake.errors;
            fake.errors_hr
        }
    }

    unsafe extern "system" fn fake_blob_ptr(obj: Object) -> *const u8 {
        // SAFETY: this slot is only called on `FakeBlob` objects.
        unsafe { (*obj.cast::<FakeBlob>()).data }
    }

    unsafe extern "system" fn fake_blob_len(obj: Object) -> usize {
        // SAFETY: this slot is only called on `FakeBlob` objects.
        unsafe { (*obj.cast::<FakeBlob>()).len }
    }

    // Function-to-integer casts are not allowed in const eval; `LazyLock`
    // initializes each table once at runtime and gives it a stable address.
    static VALIDATOR_VTABLE: LazyLock<[usize; 6]> =
        LazyLock::new(|| [0, 0, count_release as *const () as usize, fake_validate as *const () as usize, 0, 0]);
    static RESULT_VTABLE: LazyLock<[usize; 6]> = LazyLock::new(|| {
        [
            0,
            0,
            count_release as *const () as usize,
            fake_get_status as *const () as usize,
            0,
            fake_get_errors as *const () as usize,
        ]
    });
    static ERROR_BLOB_VTABLE: LazyLock<[usize; 6]> = LazyLock::new(|| {
        [
            0,
            0,
            count_release as *const () as usize,
            fake_blob_ptr as *const () as usize,
            fake_blob_len as *const () as usize,
            0,
        ]
    });

    fn header(vtable: &LazyLock<[usize; 6]>) -> Header {
        Header {
            vtable: vtable.as_ptr(),
            releases: Cell::new(0),
        }
    }

    fn as_object<T>(value: &mut T) -> Object {
        value as *mut T as Object
    }

    fn call(validator: &mut FakeValidator) -> Result<(), String> {
        let mut container = [0u8; 8];
        // SAFETY: all fake objects live for the duration of the call and
        // their vtables match their types.
        unsafe { validate_with(as_object(validator), &mut container) }
    }

    #[test]
    fn validate_failure_releases_the_returned_result() {
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: 0,
            status_hr: 0,
            errors: std::ptr::null_mut(),
            errors_hr: 0,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: -1,
        };
        assert!(call(&mut validator).unwrap_err().contains("Validate failed"));
        assert_eq!(result.header.releases.get(), 1);
    }

    #[test]
    fn get_status_failure_is_not_reported_as_success() {
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: 0, // untouched because GetStatus failed
            status_hr: -1,
            errors: std::ptr::null_mut(),
            errors_hr: 0,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: 0,
        };
        assert!(call(&mut validator)
            .unwrap_err()
            .contains("GetStatus failed"));
        assert_eq!(result.header.releases.get(), 1);
    }

    #[test]
    fn get_error_buffer_failure_releases_both_objects() {
        let mut blob = FakeBlob {
            header: header(&ERROR_BLOB_VTABLE),
            data: b"unused".as_ptr(),
            len: 6,
        };
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: -1,
            status_hr: 0,
            errors: as_object(&mut blob),
            errors_hr: -1,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: 0,
        };
        assert!(call(&mut validator)
            .unwrap_err()
            .contains("rejected (0xffffffff)"));
        assert_eq!(blob.header.releases.get(), 1);
        assert_eq!(result.header.releases.get(), 1);
    }

    #[test]
    fn null_error_blob_pointer_is_never_dereferenced() {
        let mut blob = FakeBlob {
            header: header(&ERROR_BLOB_VTABLE),
            data: std::ptr::null(),
            len: usize::MAX, // red on the old code: from_raw_parts panics
        };
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: -1,
            status_hr: 0,
            errors: as_object(&mut blob),
            errors_hr: 0,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: 0,
        };
        assert!(call(&mut validator)
            .unwrap_err()
            .contains("rejected (0xffffffff)"));
        assert_eq!(blob.header.releases.get(), 1);
        assert_eq!(result.header.releases.get(), 1);
    }

    #[test]
    fn rejection_text_comes_from_the_error_blob() {
        let bytes = b" bad dxil\0";
        let mut blob = FakeBlob {
            header: header(&ERROR_BLOB_VTABLE),
            data: bytes.as_ptr(),
            len: bytes.len(),
        };
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: -1,
            status_hr: 0,
            errors: as_object(&mut blob),
            errors_hr: 0,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: 0,
        };
        assert_eq!(call(&mut validator).unwrap_err(), "bad dxil");
        assert_eq!(blob.header.releases.get(), 1);
        assert_eq!(result.header.releases.get(), 1);
    }

    #[test]
    fn null_error_blob_object_falls_back_to_the_status() {
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: -1,
            status_hr: 0,
            errors: std::ptr::null_mut(),
            errors_hr: 0,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: 0,
        };
        assert!(call(&mut validator)
            .unwrap_err()
            .contains("rejected (0xffffffff)"));
        assert_eq!(result.header.releases.get(), 1);
    }

    #[test]
    fn success_releases_the_result_once() {
        let mut result = FakeResult {
            header: header(&RESULT_VTABLE),
            status: 0,
            status_hr: 0,
            errors: std::ptr::null_mut(),
            errors_hr: 0,
        };
        let mut validator = FakeValidator {
            header: header(&VALIDATOR_VTABLE),
            result: as_object(&mut result),
            hr: 0,
        };
        assert!(call(&mut validator).is_ok());
        assert_eq!(result.header.releases.get(), 1);
    }
}

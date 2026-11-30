//! Offline `XGameSaveImpl` (`704c3f58-e629-4cc2-b197-30511b996fe2`) COM vtable
//! (`extern "win64"`), backed by atomic jailed storage in [`super::gamesave_fs`].

use std::ffi::c_void;
use std::fs;
use std::ptr;

use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_ascii_z};
use crate::xgameruntime::{HRESULT_INSUFFICIENT_BUFFER, XAsyncBlock};
use crate::xgameruntime_api::threading::{
    finish_async, finish_async_bytes, get_async_typed_result, xasync_get_result,
};
use crate::xgameruntime_api::{
    RuntimeBinding, RuntimeObject, RuntimeVtable, put_out, runtime_add_ref,
    runtime_query_interface, runtime_release,
};
pub use super::gamesave_fs::{
    CLSID_XGAMESAVE, E_GS_BUFFER_TOO_SMALL, E_GS_HANDLE_EXPIRED,
    E_GS_INVALID_CONTAINER_NAME, E_GS_NO_ACCESS, E_GS_OUT_OF_LOCAL_STORAGE,
    E_GS_UPDATE_TOO_BIG, IID_XGAMESAVE_2, IID_XGAMESAVE_3, XGAMESAVE_QUOTA_BYTES,
    XGameSaveBlobInfo,
};
use super::gamesave_fs::{
    BLOB_ENTRY_SIZE, BlobInfoCallback, ContainerHandle, ContainerInfoCallback, HANDLES,
    MAX_NAME_BYTES, MAX_UPDATE_BYTES, SAVES_IO_LOCK, UpdateHandle, alloc_handle, container_dir,
    cstring_safe, current_named, delete_container_impl, encode_safe_name, ensure_inside_jail,
    layout_blobs, open_provider_impl, read_blob_name_list, read_blobs_impl, remaining_quota,
    report_containers, resolve_save_jail, submit_update_impl, valid_container_name,
};

type This = *const RuntimeObject;

static ID_INIT: u8 = 0;
static ID_QUOTA: u8 = 0;
static ID_DELETE: u8 = 0;
static ID_READ: u8 = 0;
static ID_SUBMIT: u8 = 0;
static ID_FILES_FOLDER: u8 = 0;

// ============================================================================
// COM Vtable Methods (`extern "win64"`)
// ============================================================================

unsafe extern "win64" fn gs_init_sync(
    _: This,
    _user: usize,
    config: *const u8,
    _sync_on_demand: u8,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let cfg = unsafe { read_ascii_z(config, MAX_NAME_BYTES) };
        match open_provider_impl(cfg.as_deref()) {
            Ok(h) => put_out(out, h),
            Err(hr) => hr,
        }
    })
}

unsafe extern "win64" fn gs_init_async(
    _: This,
    _user: usize,
    config: *const u8,
    _sync_on_demand: u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let cfg = unsafe { read_ascii_z(config, MAX_NAME_BYTES) };
        let res = open_provider_impl(cfg.as_deref()).map(|h| h.to_le_bytes().to_vec());
        finish_async_bytes(block, (&raw const ID_INIT).cast(), res)
    })
}

unsafe extern "win64" fn gs_init_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        get_async_typed_result(block, (&raw const ID_INIT).cast(), out)
    })
}

unsafe extern "win64" fn gs_close_provider(_: This, provider: usize) {
    hle_ffi_guard((), || {
        HANDLES.lock().providers.remove(&provider);
    });
}

unsafe extern "win64" fn gs_quota_sync(_: This, provider: usize, out: *mut i64) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(prov) = HANDLES.lock().providers.get(&provider).cloned() else {
            return E_GS_HANDLE_EXPIRED;
        };
        let _io = SAVES_IO_LOCK.lock();
        put_out(out, remaining_quota(&prov.root))
    })
}

unsafe extern "win64" fn gs_quota_async(
    _: This,
    provider: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let res = HANDLES
            .lock()
            .providers
            .get(&provider)
            .cloned()
            .ok_or(E_GS_HANDLE_EXPIRED)
            .map(|p| {
                let _io = SAVES_IO_LOCK.lock();
                remaining_quota(&p.root).to_le_bytes().to_vec()
            });
        finish_async_bytes(block, (&raw const ID_QUOTA).cast(), res)
    })
}

unsafe extern "win64" fn gs_quota_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut i64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        get_async_typed_result(block, (&raw const ID_QUOTA).cast(), out)
    })
}

unsafe extern "win64" fn gs_delete_sync(_: This, provider: usize, name: *const u8) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(name) = (unsafe { read_ascii_z(name, MAX_NAME_BYTES) }) else {
            return E_INVALIDARG;
        };
        delete_container_impl(provider, &name)
    })
}

unsafe extern "win64" fn gs_delete_async(
    _: This,
    provider: usize,
    name: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let hr = match unsafe { read_ascii_z(name, MAX_NAME_BYTES) } {
            Some(n) => delete_container_impl(provider, &n),
            None => E_INVALIDARG,
        };
        finish_async(block, (&raw const ID_DELETE).cast(), hr)
    })
}

unsafe extern "win64" fn gs_delete_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_DELETE).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn gs_get_container_info(
    _: This,
    provider: usize,
    name: *const u8,
    context: *mut c_void,
    callback: Option<ContainerInfoCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let (Some(name), Some(cb)) = (unsafe { read_ascii_z(name, MAX_NAME_BYTES) }, callback)
        else {
            return E_INVALIDARG;
        };
        if !valid_container_name(&name) {
            return E_GS_INVALID_CONTAINER_NAME;
        }
        report_containers(provider, |n| n == name, context, cb)
    })
}

unsafe extern "win64" fn gs_enum_containers(
    _: This,
    provider: usize,
    context: *mut c_void,
    callback: Option<ContainerInfoCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        report_containers(provider, |_| true, context, cb)
    })
}

unsafe extern "win64" fn gs_enum_containers_by_name(
    _: This,
    provider: usize,
    prefix: *const u8,
    context: *mut c_void,
    callback: Option<ContainerInfoCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        // SAFETY: Bounded NUL-terminated ASCII read.
        let pfx = unsafe { read_ascii_z(prefix, MAX_NAME_BYTES) }.unwrap_or_default();
        report_containers(provider, |n| n.starts_with(&pfx), context, cb)
    })
}

unsafe extern "win64" fn gs_create_container(
    _: This,
    provider: usize,
    name: *const u8,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(name) = (unsafe { read_ascii_z(name, MAX_NAME_BYTES) }) else {
            return E_INVALIDARG;
        };
        if !valid_container_name(&name) {
            return E_GS_INVALID_CONTAINER_NAME;
        }
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        let mut tbl = HANDLES.lock();
        let Some(prov) = tbl.providers.get(&provider).cloned() else {
            return E_GS_HANDLE_EXPIRED;
        };
        let dir = container_dir(&prov.root, &name);
        let h = alloc_handle();
        tbl.containers.insert(
            h,
            ContainerHandle {
                jail_root: prov.jail_root,
                name,
                dir,
            },
        );
        drop(tbl);
        put_out(out, h)
    })
}

unsafe extern "win64" fn gs_close_container(_: This, container: usize) {
    hle_ffi_guard((), || {
        HANDLES.lock().containers.remove(&container);
    });
}

fn enum_blobs_filtered(
    container: usize,
    prefix: &str,
    context: *mut c_void,
    cb: BlobInfoCallback,
) -> HResult {
    let Some(c) = HANDLES.lock().containers.get(&container).cloned() else {
        return E_GS_HANDLE_EXPIRED;
    };
    let blobs = {
        let _io = SAVES_IO_LOCK.lock();
        current_named(&c.dir, &c.name)
            .ok()
            .flatten()
            .map(|v| v.sizes())
            .unwrap_or_default()
    };
    for (name, size) in blobs.into_iter().filter(|(n, _)| n.starts_with(prefix)) {
        let cname = cstring_safe(&name);
        let info = XGameSaveBlobInfo {
            name: cname.as_ptr().cast(),
            size: size as u32,
        };
        // SAFETY: Guest provided a valid `extern "win64"` callback; locks are released above.
        if unsafe { cb(&info, context) } == 0 {
            break;
        }
    }
    S_OK
}

unsafe extern "win64" fn gs_enum_blobs(
    _: This,
    container: usize,
    context: *mut c_void,
    callback: Option<BlobInfoCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        enum_blobs_filtered(container, "", context, cb)
    })
}

unsafe extern "win64" fn gs_enum_blobs_by_name(
    _: This,
    container: usize,
    prefix: *const u8,
    context: *mut c_void,
    callback: Option<BlobInfoCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        // SAFETY: Bounded NUL-terminated ASCII read.
        let pfx = unsafe { read_ascii_z(prefix, MAX_NAME_BYTES) }.unwrap_or_default();
        enum_blobs_filtered(container, &pfx, context, cb)
    })
}

unsafe extern "win64" fn gs_read_sync(
    _: This,
    container: usize,
    blob_names: *const *const u8,
    count: *mut u32,
    size: usize,
    out: *mut u8,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(&wanted) = (unsafe { checked_ref(count) }) else {
            return E_POINTER;
        };
        let requested = match read_blob_name_list(blob_names, wanted) {
            Ok(list) => list,
            Err(hr) => return hr,
        };
        let blobs = match read_blobs_impl(container, requested) {
            Ok(b) => b,
            Err(hr) => return hr,
        };
        let bytes = layout_blobs(&blobs, out as usize);
        if out.is_null() || size < bytes.len() {
            return E_GS_BUFFER_TOO_SMALL;
        }
        // SAFETY: `out` is non-null and caller guarantees `size >= bytes.len()` writable bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
        put_out(count, blobs.len() as u32)
    })
}

unsafe extern "win64" fn gs_read_async(
    _: This,
    container: usize,
    blob_names: *const *const u8,
    count: u32,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let res = read_blob_name_list(blob_names, count)
            .and_then(|list| read_blobs_impl(container, list))
            .map(|b| layout_blobs(&b, 0));
        finish_async_bytes(block, (&raw const ID_READ).cast(), res)
    })
}

unsafe extern "win64" fn gs_read_result(
    _: This,
    block: *mut XAsyncBlock,
    size: usize,
    out: *mut u8,
    count: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let mut used = 0usize;
        let hr = xasync_get_result(block, (&raw const ID_READ).cast(), size, out.cast(), &mut used);
        if hr == HRESULT_INSUFFICIENT_BUFFER {
            return E_GS_BUFFER_TOO_SMALL;
        }
        if hr < 0 {
            return hr;
        }
        let blobs = if used == 0 {
            0usize
        } else if used < BLOB_ENTRY_SIZE || out.is_null() {
            return E_FAIL;
        } else {
            // SAFETY: `used >= BLOB_ENTRY_SIZE` bytes were written into `out`.
            let first_name_off = unsafe { out.cast::<usize>().read_unaligned() };
            first_name_off / BLOB_ENTRY_SIZE
        };
        if blobs.saturating_mul(BLOB_ENTRY_SIZE) > used {
            return E_FAIL;
        }
        for i in 0..blobs {
            for field_off in [0usize, 16usize] {
                // SAFETY: `i * BLOB_ENTRY_SIZE + field_off + 8 <= used <= size`.
                unsafe {
                    let p = out.add(i * BLOB_ENTRY_SIZE + field_off).cast::<usize>();
                    p.write_unaligned(p.read_unaligned().wrapping_add(out as usize));
                }
            }
        }
        put_out(count, blobs as u32)
    })
}

unsafe extern "win64" fn gs_create_update(
    _: This,
    container: usize,
    display: *const u8,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Bounded NUL-terminated ASCII read.
        let display_str = unsafe { read_ascii_z(display, MAX_NAME_BYTES) };
        let mut tbl = HANDLES.lock();
        let Some(c) = tbl.containers.get(&container).cloned() else {
            return E_GS_HANDLE_EXPIRED;
        };
        let h = alloc_handle();
        tbl.updates.insert(
            h,
            UpdateHandle {
                jail_root: c.jail_root,
                name: c.name,
                dir: c.dir,
                display: display_str,
                changes: Vec::new(),
            },
        );
        drop(tbl);
        put_out(out, h)
    })
}

unsafe extern "win64" fn gs_close_update(_: This, update: usize) {
    hle_ffi_guard((), || {
        HANDLES.lock().updates.remove(&update);
    });
}

unsafe extern "win64" fn gs_write_blob(
    _: This,
    update: usize,
    name: *const u8,
    data: *const u8,
    size: usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(bname) = (unsafe { read_ascii_z(name, MAX_NAME_BYTES) }) else {
            return E_INVALIDARG;
        };
        if bname.is_empty() || (data.is_null() && size > 0) {
            return E_INVALIDARG;
        }
        if size > MAX_UPDATE_BYTES {
            return E_GS_UPDATE_TOO_BIG;
        }
        let bytes = if size == 0 {
            Vec::new()
        } else {
            // SAFETY: Caller supplies `size` readable bytes at `data`.
            unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
        };
        let mut tbl = HANDLES.lock();
        let Some(u) = tbl.updates.get_mut(&update) else {
            return E_GS_HANDLE_EXPIRED;
        };
        u.changes.push((bname, Some(bytes)));
        S_OK
    })
}

unsafe extern "win64" fn gs_delete_blob(_: This, update: usize, name: *const u8) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(bname) = (unsafe { read_ascii_z(name, MAX_NAME_BYTES) }) else {
            return E_INVALIDARG;
        };
        if bname.is_empty() {
            return E_INVALIDARG;
        }
        let mut tbl = HANDLES.lock();
        let Some(u) = tbl.updates.get_mut(&update) else {
            return E_GS_HANDLE_EXPIRED;
        };
        u.changes.push((bname, None));
        S_OK
    })
}

unsafe extern "win64" fn gs_submit_sync(_: This, update: usize) -> HResult {
    hle_ffi_guard(E_FAIL, || submit_update_impl(update))
}

unsafe extern "win64" fn gs_submit_async(
    _: This,
    update: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let hr = submit_update_impl(update);
        finish_async(block, (&raw const ID_SUBMIT).cast(), hr)
    })
}

unsafe extern "win64" fn gs_submit_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_SUBMIT).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn gs_files_folder_async(
    _: This,
    _user: usize,
    config: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(cfg) = (unsafe { read_ascii_z(config, MAX_NAME_BYTES) }) else {
            return E_INVALIDARG;
        };
        let res = resolve_save_jail().and_then(|jail| {
            let folder = jail.join("files").join(encode_safe_name(&cfg));
            fs::create_dir_all(&folder).map_err(|_| E_GS_NO_ACCESS)?;
            ensure_inside_jail(&jail, &folder)?;
            let mut guest_path = format!("S:\\gamesaves\\files\\{}", encode_safe_name(&cfg))
                .into_bytes();
            guest_path.push(0);
            Ok(guest_path)
        });
        finish_async_bytes(block, (&raw const ID_FILES_FOLDER).cast(), res)
    })
}

unsafe extern "win64" fn gs_files_folder_result(
    _: This,
    block: *mut XAsyncBlock,
    size: usize,
    folder: *mut u8,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if folder.is_null() {
            return E_POINTER;
        }
        let hr = xasync_get_result(
            block,
            (&raw const ID_FILES_FOLDER).cast(),
            size,
            folder.cast(),
            ptr::null_mut(),
        );
        if hr == HRESULT_INSUFFICIENT_BUFFER {
            E_GS_BUFFER_TOO_SMALL
        } else {
            hr
        }
    })
}

unsafe extern "win64" fn gs_files_quota(
    _: This,
    _user: usize,
    config: *const u8,
    out: *mut i64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Bounded NUL-terminated ASCII read.
        let Some(_cfg) = (unsafe { read_ascii_z(config, MAX_NAME_BYTES) }) else {
            return E_INVALIDARG;
        };
        if resolve_save_jail().is_err() {
            return E_GS_OUT_OF_LOCAL_STORAGE;
        }
        // SAFETY: Validated non-null and aligned above.
        let _ = unsafe { checked_write(out, XGAMESAVE_QUOTA_BYTES as i64) };
        S_OK
    })
}

static GAMESAVE_VTABLE: RuntimeVtable<33> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    gs_init_sync as *const (),             // 3: XGameSaveInitializeProvider
    gs_init_async as *const (),            // 4: XGameSaveInitializeProviderAsync
    gs_init_result as *const (),           // 5: XGameSaveInitializeProviderResult
    gs_close_provider as *const (),        // 6: XGameSaveCloseProvider
    gs_quota_sync as *const (),            // 7: XGameSaveGetRemainingQuota
    gs_quota_async as *const (),           // 8: XGameSaveGetRemainingQuotaAsync
    gs_quota_result as *const (),          // 9: XGameSaveGetRemainingQuotaResult
    gs_delete_sync as *const (),           // 10: XGameSaveDeleteContainer
    gs_delete_async as *const (),          // 11: XGameSaveDeleteContainerAsync
    gs_delete_result as *const (),         // 12: XGameSaveDeleteContainerResult
    gs_get_container_info as *const (),    // 13: XGameSaveGetContainerInfo
    gs_enum_containers as *const (),       // 14: XGameSaveEnumerateContainerInfo
    gs_enum_containers_by_name as *const (), // 15: XGameSaveEnumerateContainerInfoByName
    gs_create_container as *const (),      // 16: XGameSaveCreateContainer
    gs_close_container as *const (),       // 17: XGameSaveCloseContainer
    gs_enum_blobs as *const (),            // 18: XGameSaveEnumerateBlobInfo
    gs_enum_blobs_by_name as *const (),    // 19: XGameSaveEnumerateBlobInfoByName
    gs_read_sync as *const (),             // 20: XGameSaveReadBlobData
    gs_read_async as *const (),            // 21: XGameSaveReadBlobDataAsync
    gs_read_result as *const (),           // 22: XGameSaveReadBlobDataResult
    gs_create_update as *const (),         // 23: XGameSaveCreateUpdate
    gs_close_update as *const (),          // 24: XGameSaveCloseUpdate
    gs_write_blob as *const (),            // 25: XGameSaveSubmitBlobWrite
    gs_delete_blob as *const (),           // 26: XGameSaveSubmitBlobDelete
    gs_submit_sync as *const (),           // 27: XGameSaveSubmitUpdate
    gs_submit_async as *const (),          // 28: XGameSaveSubmitUpdateAsync
    gs_submit_result as *const (),         // 29: XGameSaveSubmitUpdateResult
    gs_files_folder_async as *const (),    // 30: XGameSaveFilesGetFolderWithUiAsync
    gs_files_folder_result as *const (),   // 31: XGameSaveFilesGetFolderWithUiResult
    gs_files_quota as *const (),           // 32: XGameSaveFilesGetRemainingQuota
]);

const GAMESAVE_IIDS: &[Guid] = &[IID_XGAMESAVE_2, IID_XGAMESAVE_3];

pub static GAMESAVE_OBJECT: RuntimeObject = RuntimeObject::new(
    "gamesave",
    CLSID_XGAMESAVE,
    GAMESAVE_IIDS,
    &GAMESAVE_VTABLE,
);

pub const BINDINGS: &[RuntimeBinding] = &[
    (CLSID_XGAMESAVE, CLSID_XGAMESAVE, &GAMESAVE_OBJECT),
    (CLSID_XGAMESAVE, IID_XGAMESAVE_2, &GAMESAVE_OBJECT),
    (CLSID_XGAMESAVE, IID_XGAMESAVE_3, &GAMESAVE_OBJECT),
];

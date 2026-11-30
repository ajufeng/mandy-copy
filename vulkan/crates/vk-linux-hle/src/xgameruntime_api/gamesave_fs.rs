//! Offline `XGameSaveImpl` (`704c3f58-e629-4cc2-b197-30511b996fe2`) COM runtime class
//! (`extern "win64"`).
//!
//! Stores game save containers and blobs locally inside a jailed subdirectory of the host's
//! configured writable overlay root (`<overlay>/gamesaves/<xuid>/<config>/`). Every update is
//! committed atomically via a staged version directory (`v<N>.new/` -> `sync_all()` -> rename to
//! `v<N>/`) with a length-prefixed manifest so raw guest container/blob names never become host
//! path components and path traversal is structurally impossible.

use std::ffi::{CString, c_void};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::host_state::with_active_host;
use vk_d3d12x::{E_INVALIDARG, Guid, HResult, S_OK};
use crate::abi::read_ascii_z;
use crate::xgameruntime::OFFLINE_LOCAL_USER_ID;

/// `XGameSaveImpl` class / `IXGameSaveImpl` GUID (`704c3f58-e629-4cc2-b197-30511b996fe2`).
pub const CLSID_XGAMESAVE: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
/// `IXGameSaveImpl2` interface GUID (`704c3f58-e629-4cc2-b197-30511b996ee2`).
pub const IID_XGAMESAVE_2: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6e, 0xe2],
);
/// `IXGameSaveImpl3` interface GUID (`1bfff3af-f14a-40a3-8e35-9ada906593f9`).
pub const IID_XGAMESAVE_3: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

/// `E_GS_INVALID_CONTAINER_NAME` (`0x8083_0001`).
pub const E_GS_INVALID_CONTAINER_NAME: HResult = 0x8083_0001u32 as i32;
/// `E_GS_NO_ACCESS` (`0x8083_0002`).
pub const E_GS_NO_ACCESS: HResult = 0x8083_0002u32 as i32;
/// `E_GS_OUT_OF_LOCAL_STORAGE` (`0x8083_0003`).
pub const E_GS_OUT_OF_LOCAL_STORAGE: HResult = 0x8083_0003u32 as i32;
/// `E_GS_UPDATE_TOO_BIG` (`0x8083_0005`).
pub const E_GS_UPDATE_TOO_BIG: HResult = 0x8083_0005u32 as i32;
/// `E_GS_QUOTA_EXCEEDED` (`0x8083_0006`).
pub const E_GS_QUOTA_EXCEEDED: HResult = 0x8083_0006u32 as i32;
/// `E_GS_PROVIDED_BUFFER_TOO_SMALL` (`0x8083_0007`).
pub const E_GS_BUFFER_TOO_SMALL: HResult = 0x8083_0007u32 as i32;
/// `E_GS_BLOB_NOT_FOUND` (`0x8083_0008`).
pub const E_GS_BLOB_NOT_FOUND: HResult = 0x8083_0008u32 as i32;
/// `E_GS_HANDLE_EXPIRED` (`0x8083_000D`).
pub const E_GS_HANDLE_EXPIRED: HResult = 0x8083_000Du32 as i32;

/// Per-user, per-title save quota (256 MiB).
pub const XGAMESAVE_QUOTA_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum payload bytes written by one atomic update (16 MiB).
pub(super) const MAX_UPDATE_BYTES: usize = 16 * 1024 * 1024;
const MAX_BLOB_READ_COUNT: u32 = 4096;
const MANIFEST_FILE: &str = "manifest";
const READABLE_PREFIX_MAX: usize = 100;
pub(super) const BLOB_ENTRY_SIZE: usize = 24;
pub(super) const MAX_NAME_BYTES: usize = 512;


static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x5847_0001);
pub(super) static SAVES_IO_LOCK: Mutex<()> = Mutex::new(());
pub(super) static HANDLES: LazyLock<Mutex<SaveHandleTable>> =
    LazyLock::new(|| Mutex::new(SaveHandleTable::default()));

/// `XGameSaveContainerInfo` (Win64 `#[repr(C)]`).
#[repr(C)]
pub struct XGameSaveContainerInfo {
    pub name: *const u8,
    pub display_name: *const u8,
    pub blob_count: u32,
    pub total_size: u64,
    pub last_modified: i64,
    pub needs_sync: u8,
}

/// `XGameSaveBlobInfo` (Win64 `#[repr(C)]`).
#[repr(C)]
pub struct XGameSaveBlobInfo {
    pub name: *const u8,
    pub size: u32,
}

pub(super) type ContainerInfoCallback =
    unsafe extern "win64" fn(info: *const XGameSaveContainerInfo, context: *mut c_void) -> u8;
pub(super) type BlobInfoCallback =
    unsafe extern "win64" fn(info: *const XGameSaveBlobInfo, context: *mut c_void) -> u8;

#[derive(Clone)]
pub(super) struct ProviderHandle {
    pub(super) jail_root: PathBuf,
    pub(super) root: PathBuf,
}

#[derive(Clone)]
pub(super) struct ContainerHandle {
    pub(super) jail_root: PathBuf,
    pub(super) name: String,
    pub(super) dir: PathBuf,
}

pub(super) struct UpdateHandle {
    pub(super) jail_root: PathBuf,
    pub(super) name: String,
    pub(super) dir: PathBuf,
    pub(super) display: Option<String>,
    pub(super) changes: Vec<(String, Option<Vec<u8>>)>,
}

#[derive(Default)]
pub(super) struct SaveHandleTable {
    pub(super) providers: FxHashMap<usize, ProviderHandle>,
    pub(super) containers: FxHashMap<usize, ContainerHandle>,
    pub(super) updates: FxHashMap<usize, UpdateHandle>,
}

pub(super) fn alloc_handle() -> usize {
    NEXT_HANDLE.fetch_add(1, Ordering::Relaxed)
}

pub(super) fn encode_safe_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for b in name.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub(super) fn container_dir(root: &Path, name: &str) -> PathBuf {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut readable = encode_safe_name(name);
    readable.truncate(READABLE_PREFIX_MAX);
    root.join(format!("{readable}~{hash:016x}"))
}

pub(super) fn valid_container_name(name: &str) -> bool {
    let (path, file) = name.rsplit_once('/').unwrap_or(("", name));
    name.len() <= 256
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with('.')
        && !file.contains("..")
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub(super) fn resolve_save_jail() -> Result<PathBuf, HResult> {
    with_active_host(Err(E_GS_NO_ACCESS), |host| {
        let overlay = host.fs_extra.lock().writable_overlay.clone();
        let Some(vfs) = overlay else {
            return Err(E_GS_NO_ACCESS);
        };
        let saves_root = vfs.root().join("gamesaves");
        fs::create_dir_all(&saves_root).map_err(|_| E_GS_NO_ACCESS)?;
        let canonical = fs::canonicalize(&saves_root).map_err(|_| E_GS_NO_ACCESS)?;
        if !canonical.starts_with(vfs.root()) {
            return Err(E_GS_NO_ACCESS);
        }
        Ok(canonical)
    })
}

pub(super) fn ensure_inside_jail(jail_root: &Path, path: &Path) -> Result<(), HResult> {
    let mut probe = path;
    while !probe.exists() {
        probe = probe.parent().ok_or(E_GS_NO_ACCESS)?;
    }
    let canonical = fs::canonicalize(probe).map_err(|_| E_GS_NO_ACCESS)?;
    if canonical.starts_with(jail_root) {
        Ok(())
    } else {
        Err(E_GS_NO_ACCESS)
    }
}

pub(super) struct CommittedVersion {
    pub(super) dir: PathBuf,
    highest: u64,
    pub(super) name: String,
    display: String,
    blobs: Vec<String>,
}

impl CommittedVersion {
    fn blob_path(&self, index: usize) -> PathBuf {
        self.dir.join(index.to_string())
    }

    pub(super) fn sizes(&self) -> Vec<(String, u64)> {
        self.blobs
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let sz = fs::metadata(self.blob_path(i)).map_or(0, |m| m.len());
                (n.clone(), sz)
            })
            .collect()
    }
}

fn encode_manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in [name, display].into_iter().chain(blobs.iter().copied()) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn decode_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len_bytes, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len_bytes) as usize;
        let slice = tail.get(..len)?;
        out.push(String::from_utf8(slice.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

fn parse_version_dir(name: &str) -> Option<u64> {
    let n = name.strip_prefix('v')?.parse::<u64>().ok()?;
    (n > 0 && format!("v{n}") == name).then_some(n)
}

fn load_manifest(dir: &Path) -> std::io::Result<Option<(String, String, Vec<String>)>> {
    let bytes = match fs::read(dir.join(MANIFEST_FILE)) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(mut names) = decode_manifest(&bytes) else {
        return Ok(None);
    };
    let blobs = names.split_off(2);
    let Ok([name, display]) = <[String; 2]>::try_from(names) else {
        return Ok(None);
    };
    Ok(Some((name, display, blobs)))
}

fn current_version(dir: &Path) -> std::io::Result<Option<CommittedVersion>> {
    let mut committed = Vec::new();
    let mut highest = 0u64;
    for entry in fs::read_dir(dir)?.flatten() {
        let fname = entry.file_name();
        let file = fname.to_string_lossy();
        if file.ends_with(".new") {
            let _ = fs::remove_dir_all(entry.path());
        } else if let Some(n) = parse_version_dir(&file) {
            highest = highest.max(n);
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                committed.push(n);
            }
        }
    }
    committed.sort_unstable_by(|a, b| b.cmp(a));
    for (idx, &num) in committed.iter().enumerate() {
        let vdir = dir.join(format!("v{num}"));
        let Some((name, display, blobs)) = load_manifest(&vdir)? else {
            continue;
        };
        for &old in &committed[idx + 1..] {
            let _ = fs::remove_dir_all(dir.join(format!("v{old}")));
        }
        return Ok(Some(CommittedVersion {
            dir: vdir,
            highest,
            name,
            display,
            blobs,
        }));
    }
    Ok(None)
}

pub(super) fn current_named(dir: &Path, name: &str) -> std::io::Result<Option<CommittedVersion>> {
    match current_version(dir) {
        Ok(v) => Ok(v.filter(|v| v.name == name)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

enum BlobSource<'a> {
    Data(&'a [u8]),
    Kept(PathBuf),
}

fn commit_version(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, BlobSource<'_>)],
) -> std::io::Result<()> {
    let staged = dir.join(format!("v{number}.new"));
    if staged.exists() {
        fs::remove_dir_all(&staged)?;
    }
    fs::create_dir_all(&staged)?;
    let write_sync = |path: PathBuf, data: &[u8]| -> std::io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(data)?;
        f.sync_all()
    };
    for (i, (_, src)) in blobs.iter().enumerate() {
        let dst = staged.join(i.to_string());
        match src {
            BlobSource::Data(data) => write_sync(dst, data)?,
            BlobSource::Kept(from) => {
                fs::hard_link(from, &dst).or_else(|_| write_sync(dst, &fs::read(from)?))?
            }
        }
    }
    let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
    write_sync(staged.join(MANIFEST_FILE), &encode_manifest(name, display, &names))?;
    fs::rename(&staged, dir.join(format!("v{number}")))?;
    Ok(())
}

fn list_containers(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for entry in fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        let file = entry.file_name().to_string_lossy().into_owned();
        if !path.is_dir() {
            continue;
        }
        if file.ends_with(".gone") {
            let _ = fs::remove_dir_all(&path);
        } else if file.contains('~')
            && let Ok(Some(v)) = current_version(&path)
        {
            out.push((v.name, path));
        }
    }
    out.sort();
    out
}

fn used_bytes(root: &Path) -> u64 {
    list_containers(root)
        .iter()
        .filter_map(|(name, dir)| current_named(dir, name).ok().flatten())
        .map(|v| v.sizes().iter().map(|(_, s)| *s).sum::<u64>())
        .sum()
}

pub(super) fn remaining_quota(root: &Path) -> i64 {
    XGAMESAVE_QUOTA_BYTES.saturating_sub(used_bytes(root)) as i64
}

fn map_io_err(e: &std::io::Error) -> HResult {
    if e.kind() == std::io::ErrorKind::StorageFull {
        E_GS_OUT_OF_LOCAL_STORAGE
    } else {
        E_GS_NO_ACCESS
    }
}

pub(super) fn open_provider_impl(config: Option<&str>) -> Result<usize, HResult> {
    let jail_root = resolve_save_jail()?;
    let cfg = config.filter(|c| !c.is_empty()).unwrap_or("default");
    let root = jail_root
        .join(format!("{OFFLINE_LOCAL_USER_ID:016X}"))
        .join(encode_safe_name(cfg));
    fs::create_dir_all(&root).map_err(|_| E_GS_NO_ACCESS)?;
    ensure_inside_jail(&jail_root, &root)?;
    let _io = SAVES_IO_LOCK.lock();
    let _ = list_containers(&root);
    drop(_io);
    let h = alloc_handle();
    HANDLES
        .lock()
        .providers
        .insert(h, ProviderHandle { jail_root, root });
    Ok(h)
}

pub(super) fn delete_container_impl(provider_handle: usize, name: &str) -> HResult {
    if !valid_container_name(name) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    let Some(prov) = HANDLES.lock().providers.get(&provider_handle).cloned() else {
        return E_GS_HANDLE_EXPIRED;
    };
    let dir = container_dir(&prov.root, name);
    if ensure_inside_jail(&prov.jail_root, &dir).is_err() {
        return E_GS_NO_ACCESS;
    }
    let _io = SAVES_IO_LOCK.lock();
    match current_named(&dir, name) {
        Ok(Some(_)) => {}
        Ok(None) => return S_OK,
        Err(e) => return map_io_err(&e),
    }
    let gone = dir.with_extension("gone");
    let _ = fs::remove_dir_all(&gone);
    if let Err(e) = fs::rename(&dir, &gone) {
        return map_io_err(&e);
    }
    let _ = fs::remove_dir_all(&gone);
    S_OK
}

pub(super) fn read_blobs_impl(
    container_handle: usize,
    wanted: Option<Vec<String>>,
) -> Result<Vec<(String, Vec<u8>)>, HResult> {
    let Some(c) = HANDLES.lock().containers.get(&container_handle).cloned() else {
        return Err(E_GS_HANDLE_EXPIRED);
    };
    ensure_inside_jail(&c.jail_root, &c.dir)?;
    let _io = SAVES_IO_LOCK.lock();
    let version = current_named(&c.dir, &c.name)
        .map_err(|e| map_io_err(&e))?
        .ok_or(E_GS_BLOB_NOT_FOUND)?;
    let names = wanted.unwrap_or_else(|| version.blobs.clone());
    names
        .into_iter()
        .map(|blob_name| {
            let idx = version
                .blobs
                .iter()
                .position(|b| b == &blob_name)
                .ok_or(E_GS_BLOB_NOT_FOUND)?;
            let data = fs::read(version.blob_path(idx)).map_err(|e| map_io_err(&e))?;
            Ok((blob_name, data))
        })
        .collect()
}

pub(super) fn layout_blobs(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let mut out = vec![0u8; blobs.len() * BLOB_ENTRY_SIZE];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base.wrapping_add(out.len());
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base.wrapping_add(out.len());
        out.extend_from_slice(data);
        let entry = &mut out[i * BLOB_ENTRY_SIZE..(i + 1) * BLOB_ENTRY_SIZE];
        entry[..8].copy_from_slice(&name_at.to_le_bytes());
        entry[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        entry[16..24].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

pub(super) fn read_blob_name_list(
    names_ptr: *const *const u8,
    count: u32,
) -> Result<Option<Vec<String>>, HResult> {
    if names_ptr.is_null() {
        return Ok(None);
    }
    if count > MAX_BLOB_READ_COUNT || !names_ptr.is_aligned() {
        return Err(E_INVALIDARG);
    }
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        // SAFETY: Caller supplies `count` readable string pointers (`count <= MAX_BLOB_READ_COUNT`).
        let p = unsafe { *names_ptr.add(i) };
        // SAFETY: Bounded NUL-terminated ASCII read.
        out.push(unsafe { read_ascii_z(p, MAX_NAME_BYTES) }.unwrap_or_default());
    }
    Ok(Some(out))
}

pub(super) fn submit_update_impl(update_handle: usize) -> HResult {
    let snapshot = {
        let guard = HANDLES.lock();
        let Some(u) = guard.updates.get(&update_handle) else {
            return E_GS_HANDLE_EXPIRED;
        };
        (
            u.jail_root.clone(),
            u.name.clone(),
            u.dir.clone(),
            u.display.clone(),
            u.changes.clone(),
        )
    };
    let (jail_root, name, dir, display_opt, changes) = snapshot;
    if ensure_inside_jail(&jail_root, &dir).is_err() {
        return E_GS_NO_ACCESS;
    }
    let _io = SAVES_IO_LOCK.lock();
    let current = match current_version(&dir) {
        Ok(v) => v,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return map_io_err(&e),
    };
    if current.as_ref().is_some_and(|v| v.name != name) {
        return E_GS_NO_ACCESS;
    }
    let mut blobs: Vec<(&str, BlobSource<'_>)> = current
        .iter()
        .flat_map(|v| {
            v.blobs
                .iter()
                .enumerate()
                .map(|(i, n)| (n.as_str(), BlobSource::Kept(v.blob_path(i))))
        })
        .collect();
    for (bname, data_opt) in &changes {
        blobs.retain(|(n, _)| n != bname);
        if let Some(data) = data_opt {
            blobs.push((bname.as_str(), BlobSource::Data(data.as_slice())));
        }
    }
    blobs.sort_by(|a, b| a.0.cmp(b.0));
    let written: usize = blobs
        .iter()
        .map(|(_, s)| match s {
            BlobSource::Data(d) => d.len(),
            BlobSource::Kept(_) => 0,
        })
        .sum();
    if written > MAX_UPDATE_BYTES {
        return E_GS_UPDATE_TOO_BIG;
    }
    let replaced: u64 = current.as_ref().map_or(0, |v| {
        v.sizes()
            .iter()
            .filter(|(n, _)| changes.iter().any(|(c, _)| c == n))
            .map(|(_, sz)| *sz)
            .sum()
    });
    let root = dir.parent().unwrap_or(&dir);
    let used = used_bytes(root);
    if used.saturating_sub(replaced).saturating_add(written as u64) > XGAMESAVE_QUOTA_BYTES {
        return E_GS_QUOTA_EXCEEDED;
    }
    let display = display_opt
        .as_deref()
        .or(current.as_ref().map(|v| v.display.as_str()))
        .unwrap_or("");
    let number = current.as_ref().map_or(1, |v| v.highest + 1);
    if let Err(e) = commit_version(&dir, number, &name, display, &blobs) {
        return map_io_err(&e);
    }
    if let Some(old) = current {
        let _ = fs::remove_dir_all(old.dir);
    }
    S_OK
}

pub(super) fn cstring_safe(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

pub(super) fn report_containers(
    provider_handle: usize,
    keep: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerInfoCallback,
) -> HResult {
    let Some(prov) = HANDLES.lock().providers.get(&provider_handle).cloned() else {
        return E_GS_HANDLE_EXPIRED;
    };
    let infos: Vec<(CString, CString, u32, u64, i64)> = {
        let _io = SAVES_IO_LOCK.lock();
        list_containers(&prov.root)
            .into_iter()
            .filter(|(name, _)| keep(name))
            .filter_map(|(name, dir)| current_named(&dir, &name).ok().flatten())
            .map(|v| {
                let modified = fs::metadata(v.dir.join(MANIFEST_FILE))
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_secs() as i64);
                let size: u64 = v.sizes().iter().map(|(_, s)| *s).sum();
                let count = v.blobs.len() as u32;
                (
                    cstring_safe(&v.name),
                    cstring_safe(&v.display),
                    count,
                    size,
                    modified,
                )
            })
            .collect()
    };
    for (name, display, blob_count, total_size, last_modified) in &infos {
        let info = XGameSaveContainerInfo {
            name: name.as_ptr().cast(),
            display_name: display.as_ptr().cast(),
            blob_count: *blob_count,
            total_size: *total_size,
            last_modified: *last_modified,
            needs_sync: 0,
        };
        // SAFETY: Guest provided a valid `extern "win64"` callback; locks are released above.
        if unsafe { callback(&info, context) } == 0 {
            break;
        }
    }
    S_OK
}


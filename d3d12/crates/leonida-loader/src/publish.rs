//! Portable publication of derived files into a shared cache directory.
//!
//! Several copies of the runner can prepare the same title at once. Each
//! writer stages into its own file, so two of them cannot truncate each
//! other's bytes or rename a file the other already published. The final
//! rename is atomic within the directory, and the staging file is removed
//! if publication fails.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_STAGING: AtomicU64 = AtomicU64::new(0);

/// Content-addressed filename for a prepared image with full BLAKE3 `hash`.
pub(crate) fn content_addressed_name(hash: &blake3::Hash) -> String {
    format!("leonida-image-{}.dll", hash.to_hex())
}

/// Writes `bytes` to `path` unless a content-addressed file whose name matches
/// the precomputed full BLAKE3 `hash` and whose byte length matches `bytes.len()`
/// is already present. Safe to skip re-reading on startup because staging files
/// are synced (`sync_all`) before the atomic rename into `path`.
pub fn write_content_addressed(
    path: &Path,
    bytes: &[u8],
    hash: &blake3::Hash,
) -> std::io::Result<()> {
    let expected = content_addressed_name(hash);
    if path.file_name().is_some_and(|name| name == expected.as_str())
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == bytes.len() as u64)
    {
        return Ok(());
    }
    write_if_changed(path, bytes)
}

/// Writes `bytes` to `path` unless it is already there, using a staging file
/// unique to this process and call, synced to disk before the atomic rename.
pub fn write_if_changed(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if std::fs::read(path).is_ok_and(|existing| existing == bytes) {
        return Ok(());
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("image");
    let sequence = NEXT_STAGING.fetch_add(1, Ordering::Relaxed);
    let staging = path.with_file_name(format!(
        ".{name}.{}.{sequence}.tmp",
        std::process::id()
    ));
    write_staging(&staging, bytes)?;
    publish_staging(&staging, path, bytes)
}

fn write_staging(staging: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(staging)?;
    if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(staging);
        return Err(error);
    }
    Ok(())
}

fn publish_staging(staging: &Path, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Err(error) = std::fs::rename(staging, path) {
        let _ = std::fs::remove_file(staging);
        // On Windows, replacing a destination already mapped/opened by a peer
        // runner returns AccessDenied; succeed if it already holds `bytes`.
        if std::fs::read(path).is_ok_and(|existing| existing == bytes) {
            return Ok(());
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_addressed_fast_path_requires_matching_name_and_size() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = b"prepared image";
        let hash = blake3::hash(bytes);
        let path = dir.path().join(content_addressed_name(&hash));
        write_content_addressed(&path, bytes, &hash).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);

        // Matching content-addressed name and exact length takes the fast path without re-reading.
        let sentinel = b"SAME_LEN_MARK!";
        assert_eq!(sentinel.len(), bytes.len());
        std::fs::write(&path, sentinel).unwrap();
        write_content_addressed(&path, bytes, &hash).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), sentinel);

        // A truncated/different-sized file falls back to rewriting the full bytes.
        std::fs::write(&path, b"short").unwrap();
        write_content_addressed(&path, bytes, &hash).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);

        // An ordinary (non-content-addressed) file name always verifies/rewrites even with matching length.
        let ordinary = dir.path().join("image.dll");
        std::fs::write(&ordinary, sentinel).unwrap();
        write_content_addressed(&ordinary, bytes, &hash).unwrap();
        assert_eq!(std::fs::read(ordinary).unwrap(), bytes);
    }

    /// Two publishers staging the same destination at once both succeed,
    /// and neither leaves a staging file behind.
    #[test]
    fn concurrent_publishers_do_not_share_a_staging_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.bin");
        let bytes = b"a prepared image".to_vec();
        let (first, second) = (path.clone(), path.clone());
        let (first_bytes, second_bytes) = (bytes.clone(), bytes.clone());
        let (one, two) = (
            std::thread::spawn(move || write_if_changed(&first, &first_bytes)),
            std::thread::spawn(move || write_if_changed(&second, &second_bytes)),
        );
        one.join().unwrap().unwrap();
        two.join().unwrap().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path() != path)
            .collect();
        assert!(leftovers.is_empty(), "staging files were removed: {leftovers:?}");
    }

    #[test]
    fn a_failed_publication_removes_its_staging_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing-parent").join("image.bin");
        assert!(write_if_changed(&path, b"bytes").is_err());
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .collect();
        assert!(leftovers.is_empty(), "no staging file survives an error");
    }

    #[cfg(windows)]
    #[test]
    fn rename_denied_succeeds_when_destination_already_matches_bytes() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.bin");
        let staging = dir.path().join(".image.bin.staging.tmp");
        let bytes = b"prepared image payload";
        std::fs::write(&path, bytes).unwrap();
        std::fs::write(&staging, bytes).unwrap();

        // Hold `path` open with FILE_SHARE_READ only (no FILE_SHARE_DELETE),
        // matching a peer runner that has already mapped the published image.
        let _lock = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .unwrap();

        publish_staging(&staging, &path, bytes).unwrap();
        assert!(!staging.exists(), "staging file should be removed");
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }

    #[cfg(windows)]
    #[test]
    fn rename_denied_fails_when_destination_has_different_bytes() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("image.bin");
        let staging = dir.path().join(".image.bin.staging.tmp");
        std::fs::write(&path, b"old prepared image").unwrap();
        std::fs::write(&staging, b"new prepared image").unwrap();

        let _lock = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .unwrap();

        let err = publish_staging(&staging, &path, b"new prepared image").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);
        assert!(!staging.exists(), "staging file should be removed on error");
    }
}

//! Strict canonicalized root-jail Virtual File System (VFS) for guest `CreateFileW`.
//!
//! Defeats `..` path traversal, Windows drive/UNC escapes, Linux absolute path escapes
//! (e.g. `/etc/passwd`), embedded NUL bytes, and symlinks pointing outside the configured root.

use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};

use crate::abi::{ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER};

/// Target filesystem backing an Xbox/Win32 drive letter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveTarget {
    /// `G:` — read-only mounted game package root.
    GameReadOnly,
    /// `T:` (persistent local storage) or `S:` (save/scratch) — writable overlay root.
    WritableOverlay,
    /// Relative or other drive letter — default overlay-first-then-game lookup.
    Default,
}

/// Classifies a guest Win32/Xbox path's leading drive letter (after stripping optional `\\?\` or
/// `\??\` verbatim local-drive prefixes) into [`DriveTarget`].
pub fn classify_guest_drive(raw_guest_path: &str) -> DriveTarget {
    let stripped = strip_verbatim_local_prefix(raw_guest_path).unwrap_or(raw_guest_path);
    let bytes = stripped.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        match bytes[0].to_ascii_uppercase() {
            b'G' => DriveTarget::GameReadOnly,
            b'T' | b'S' => DriveTarget::WritableOverlay,
            _ => DriveTarget::Default,
        }
    } else {
        DriveTarget::Default
    }
}

/// Read-only canonicalized root jail backing guest file operations.
#[derive(Clone, Debug)]
pub struct SandboxedVfs {
    canonical_root: PathBuf,
}

impl SandboxedVfs {
    /// Creates a new sandboxed VFS jailed strictly to `root_dir`.
    ///
    /// Canonicalizes `root_dir` upfront so all subsequent symlink/path checks compare against
    /// the real kernel path.
    pub fn new(root_dir: impl AsRef<Path>) -> std::io::Result<Self> {
        let canonical_root = fs::canonicalize(root_dir.as_ref())?;
        if !canonical_root.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotADirectory,
                "VFS root must be a directory",
            ));
        }
        Ok(Self { canonical_root })
    }

    /// Returns the canonicalized jail root directory.
    #[inline]
    pub fn root(&self) -> &Path {
        &self.canonical_root
    }

    /// Resolves a raw guest Win32/Xbox path strictly inside [`Self::root`], returning a Win32
    /// `ERROR_*` code on any traversal attempt, symlink escape, or missing file.
    pub fn resolve_existing_file(&self, raw_guest_path: &str) -> Result<PathBuf, u32> {
        let candidate = self.join_jailed_relative(raw_guest_path, false, true)?;

        let canonical = match fs::canonicalize(&candidate) {
            Ok(p) => p,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(ERROR_FILE_NOT_FOUND),
            Err(_) => return Err(ERROR_ACCESS_DENIED),
        };

        // Defeat symlink escapes pointing outside `self.canonical_root`.
        if !canonical.starts_with(&self.canonical_root) || canonical == self.canonical_root {
            return Err(ERROR_ACCESS_DENIED);
        }
        if !canonical.is_file() {
            return Err(ERROR_ACCESS_DENIED);
        }

        Ok(canonical)
    }

    /// Opens an existing file read-only after strict root-jail canonicalization.
    pub fn open_read_only(&self, raw_guest_path: &str) -> Result<File, u32> {
        let path = self.resolve_existing_file(raw_guest_path)?;
        File::open(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
            _ => ERROR_ACCESS_DENIED,
        })
    }

    /// Resolves an existing file OR directory strictly inside [`Self::root`] (allowing the root
    /// itself when `raw_guest_path` is `"."`, `""` after drive strip, etc.).
    pub fn resolve_existing_entry(&self, raw_guest_path: &str) -> Result<PathBuf, u32> {
        let candidate = self.join_jailed_relative(raw_guest_path, true, true)?;
        let canonical = match fs::canonicalize(&candidate) {
            Ok(p) => p,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(ERROR_FILE_NOT_FOUND),
            Err(_) => return Err(ERROR_ACCESS_DENIED),
        };
        if !canonical.starts_with(&self.canonical_root) {
            return Err(ERROR_ACCESS_DENIED);
        }
        Ok(canonical)
    }

    /// Resolves a writable file path strictly inside [`Self::root`] (verifying the existing
    /// parent directory canonicalizes inside [`Self::root`] and defeating symlink escapes).
    pub fn resolve_writable_file(&self, raw_guest_path: &str) -> Result<PathBuf, u32> {
        let candidate = self.join_jailed_relative(raw_guest_path, false, true)?;
        let parent = candidate.parent().ok_or(ERROR_ACCESS_DENIED)?;
        let file_name = candidate.file_name().ok_or(ERROR_ACCESS_DENIED)?;
        let canonical_parent = match fs::canonicalize(parent) {
            Ok(p) => p,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(ERROR_FILE_NOT_FOUND),
            Err(_) => return Err(ERROR_ACCESS_DENIED),
        };
        if !canonical_parent.starts_with(&self.canonical_root) || !canonical_parent.is_dir() {
            return Err(ERROR_ACCESS_DENIED);
        }
        let target = canonical_parent.join(file_name);
        match fs::symlink_metadata(&target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || meta.is_dir() {
                    return Err(ERROR_ACCESS_DENIED);
                }
                let canonical_target = fs::canonicalize(&target).map_err(|_| ERROR_ACCESS_DENIED)?;
                if !canonical_target.starts_with(&self.canonical_root)
                    || canonical_target == self.canonical_root
                    || canonical_target.is_dir()
                {
                    return Err(ERROR_ACCESS_DENIED);
                }
                Ok(canonical_target)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(target),
            Err(_) => Err(ERROR_ACCESS_DENIED),
        }
    }

    fn join_jailed_relative(
        &self,
        raw_guest_path: &str,
        allow_root: bool,
        case_insensitive_fallback: bool,
    ) -> Result<PathBuf, u32> {
        if raw_guest_path.is_empty() || raw_guest_path.contains('\0') {
            return Err(ERROR_INVALID_PARAMETER);
        }
        // Strip Win32/NT verbatim local-drive prefixes (`\\?\X:\...` or `\??\X:\...`), while
        // strictly rejecting UNC paths (`\\?\UNC\...`, `\\server\share`), raw POSIX roots
        // (`/etc/passwd`), and non-drive device paths (`\\?\PhysicalDrive0`).
        let stripped = strip_verbatim_local_prefix(raw_guest_path)?;
        if stripped.starts_with('/') || stripped.starts_with("\\\\") {
            return Err(ERROR_ACCESS_DENIED);
        }
        let normalized = stripped.replace('\\', "/");
        let relative_str = strip_single_drive_prefix(&normalized)?;
        if relative_str.contains(':') {
            return Err(ERROR_ACCESS_DENIED);
        }
        let mut candidate = self.canonical_root.clone();
        let mut depth = 0usize;
        for part in relative_str.split('/') {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                return Err(ERROR_ACCESS_DENIED);
            }
            let p = Path::new(part);
            let mut comps = p.components();
            match (comps.next(), comps.next()) {
                (Some(Component::Normal(seg)), None) => {
                    let exact = candidate.join(seg);
                    if case_insensitive_fallback && !exact.exists() {
                        if let Some(matched) = resolve_segment_case_insensitive(&candidate, part) {
                            candidate.push(matched);
                        } else {
                            candidate = exact;
                        }
                    } else {
                        candidate = exact;
                    }
                    depth += 1;
                }
                _ => return Err(ERROR_ACCESS_DENIED),
            }
        }
        if depth == 0 && !allow_root {
            return Err(ERROR_ACCESS_DENIED);
        }
        Ok(candidate)
    }
}

/// Strips `\\?\` or `\??\` ONLY when immediately followed by a local Windows/Xbox drive letter
/// (`X:\` or `X:/`). Rejects `\\?\UNC\...` and other device/network namespaces.
pub(crate) fn strip_verbatim_local_prefix(raw: &str) -> Result<&str, u32> {
    let rest = if let Some(r) = raw.strip_prefix("\\\\?\\") {
        r
    } else if let Some(r) = raw.strip_prefix("\\??\\") {
        r
    } else {
        return Ok(raw);
    };
    let bytes = rest.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        Ok(rest)
    } else {
        Err(ERROR_ACCESS_DENIED)
    }
}

/// Resolves a single directory entry case-insensitively on case-sensitive Linux filesystems.
fn resolve_segment_case_insensitive(parent: &Path, segment: &str) -> Option<std::ffi::OsString> {
    let entries = fs::read_dir(parent).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if let Some(name_str) = name.to_str()
            && name_str.eq_ignore_ascii_case(segment)
        {
            return Some(name);
        }
    }
    None
}

fn strip_single_drive_prefix(path: &str) -> Result<&str, u32> {
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let rest = &path[2..];
        Ok(rest.trim_start_matches('/'))
    } else if path.starts_with('/') {
        Err(ERROR_ACCESS_DENIED)
    } else {
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_and_opens_jailed_file() {
        let dir = std::env::temp_dir().join(format!(
            "leonida-vfs-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("sub")).unwrap();
        fs::write(dir.join("sub/hello.txt"), b"hello-leonida").unwrap();

        let vfs = SandboxedVfs::new(&dir).unwrap();
        assert!(vfs.resolve_existing_file("sub\\hello.txt").is_ok());
        assert!(vfs.resolve_existing_file("D:\\sub\\hello.txt").is_ok());

        assert_eq!(vfs.resolve_existing_file("../etc/passwd"), Err(ERROR_ACCESS_DENIED));
        assert_eq!(vfs.resolve_existing_file("sub\\..\\..\\etc\\passwd"), Err(ERROR_ACCESS_DENIED));
        assert_eq!(vfs.resolve_existing_file("/etc/passwd"), Err(ERROR_ACCESS_DENIED));
        assert_eq!(vfs.resolve_existing_file("\\\\server\\share\\file"), Err(ERROR_ACCESS_DENIED));
        assert_eq!(vfs.resolve_existing_file("sub\\missing.bin"), Err(ERROR_FILE_NOT_FOUND));

        let _ = fs::remove_dir_all(&dir);
    }
}

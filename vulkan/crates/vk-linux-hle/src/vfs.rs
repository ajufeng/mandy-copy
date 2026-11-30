//! Strict canonicalized root-jail Virtual File System (VFS) for guest `CreateFileW`.
//!
//! Defeats `..` path traversal, Windows drive/UNC escapes, Linux absolute path escapes
//! (e.g. `/etc/passwd`), embedded NUL bytes, and symlinks pointing outside the configured root.

use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};

use crate::abi::{ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER};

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
        if raw_guest_path.is_empty() || raw_guest_path.contains('\0') {
            return Err(ERROR_INVALID_PARAMETER);
        }

        // Reject UNC network paths (`\\server\share`) and POSIX absolute paths (`/etc/passwd`).
        if raw_guest_path.starts_with('/') || raw_guest_path.starts_with("\\\\") {
            return Err(ERROR_ACCESS_DENIED);
        }

        // Strip a single Xbox/Win32 drive prefix like `D:\` or `G:/` if present.
        let normalized = raw_guest_path.replace('\\', "/");
        let relative_str = strip_single_drive_prefix(&normalized)?;

        // Reject any remaining colon (e.g. NTFS alternate data streams or second drive prefix)
        // or empty relative path.
        if relative_str.is_empty() || relative_str.contains(':') {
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
                    candidate.push(seg);
                    depth += 1;
                }
                _ => return Err(ERROR_ACCESS_DENIED),
            }
        }

        if depth == 0 {
            return Err(ERROR_ACCESS_DENIED);
        }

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
        let candidate = self.join_jailed_relative(raw_guest_path, true)?;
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
        let candidate = self.join_jailed_relative(raw_guest_path, false)?;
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

    fn join_jailed_relative(&self, raw_guest_path: &str, allow_root: bool) -> Result<PathBuf, u32> {
        if raw_guest_path.is_empty() || raw_guest_path.contains('\0') {
            return Err(ERROR_INVALID_PARAMETER);
        }
        if raw_guest_path.starts_with('/') || raw_guest_path.starts_with("\\\\") {
            return Err(ERROR_ACCESS_DENIED);
        }
        let normalized = raw_guest_path.replace('\\', "/");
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
                    candidate.push(seg);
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

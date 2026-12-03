//! `mods\<name>\mod.json` as the Lua runtime reads it: the same files the mod
//! manager (`tools/leonida_mods.py`) lists. A Lua mod has `"script":
//! "main.lua"` next to the manifest; `"enabled"` is true unless it says
//! otherwise; `"name"` is shown in logs.

use std::path::{Component, Path, PathBuf};

use crate::json::{self, Json};

/// The largest script read.
pub const MAX_SCRIPT: u64 = 1 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// The folder's name.
    pub folder: String,
    pub name: String,
    pub enabled: bool,
    /// The script, relative to the folder; `None`: not a Lua mod.
    pub script: Option<String>,
}

/// Reads `folder/mod.json`.
pub fn read(folder: &Path) -> Result<Manifest, String> {
    let folder_name = folder
        .file_name()
        .map_or_else(|| "mod".to_owned(), |n| n.to_string_lossy().into_owned());
    let text = std::fs::read_to_string(folder.join("mod.json"))
        .map_err(|e| format!("cannot read mod.json: {e}"))?;
    parse(&folder_name, text.trim_start_matches('\u{feff}'))
}

/// Reads a manifest's text.
pub fn parse(folder_name: &str, text: &str) -> Result<Manifest, String> {
    let json = json::parse(text).map_err(|e| format!("mod.json is not valid JSON ({e})"))?;
    let Json::Object(members) = json else {
        return Err("mod.json is not a JSON object".into());
    };
    // The last of a repeated key wins, as in most readers.
    let get = |key: &str| members.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v);
    let enabled = match get("enabled") {
        None => true,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err("\"enabled\" must be true or false".into()),
    };
    let name = match get("name") {
        Some(Json::String(s)) if !s.trim().is_empty() => s.trim().to_owned(),
        _ => folder_name.to_owned(),
    };
    let script = match get("script") {
        None => None,
        Some(Json::String(s)) => {
            check_script_path(s)?;
            Some(s.clone())
        }
        Some(_) => return Err("\"script\" must be a file name such as \"main.lua\"".into()),
    };
    Ok(Manifest {
        folder: folder_name.to_owned(),
        name,
        enabled,
        script,
    })
}

/// A script path stays inside the mod's folder and names a `.lua` file.
fn check_script_path(path: &str) -> Result<(), String> {
    safe_relative(path)?;
    if !path.to_ascii_lowercase().ends_with(".lua") {
        return Err("\"script\" must be a .lua file".into());
    }
    Ok(())
}

/// `root` joined with a plain relative `name`, checked not to leave it: a
/// link or junction inside the folder must not lead out of it.
pub fn inside(root: &Path, name: &str) -> Result<PathBuf, String> {
    let rel = safe_relative(name)?;
    let path = root.join(rel);
    // A link or junction inside the folder must not lead out of it.
    let canon_root = std::fs::canonicalize(root).map_err(|e| format!("the mod's folder: {e}"))?;
    // The deepest entry that is there, a link counted even when its target is missing:
    // canonicalising a link to nothing fails, and that is a refusal.
    let mut probe = path.as_path();
    while std::fs::symlink_metadata(probe).is_err() {
        probe = probe.parent().ok_or("no such folder")?;
    }
    let canon = std::fs::canonicalize(probe)
        .map_err(|e| format!("`{name}` cannot be resolved inside the mod's folder ({e})"))?;
    if !canon.starts_with(&canon_root) {
        return Err(format!("`{name}` leads out of the mod's folder"));
    }
    Ok(path)
}

/// Open the regular file `name` of the mod's folder `root` for reading, with
/// its length. Refused: a path that leaves the folder (`inside`), anything but
/// a regular file, one longer than `max` bytes, and one with more than one
/// link: a hard link is another name for a file that may live outside the
/// folder, which `inside` cannot see. The file is checked on the open handle,
/// so it cannot change between the check and the read.
pub fn open_inside(root: &Path, name: &str, max: u64) -> Result<(std::fs::File, u64), String> {
    let path = inside(root, name)?;
    let not_file = || format!("{name} is not a file of at most {max} bytes");
    // Before opening: opening a FIFO without a writer would block.
    if !std::fs::metadata(&path)
        .map_err(|e| format!("{name}: {e}"))?
        .is_file()
    {
        return Err(not_file());
    }
    let file = std::fs::File::open(&path).map_err(|e| format!("{name}: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("{name}: {e}"))?;
    if !meta.is_file() || meta.len() > max {
        return Err(not_file());
    }
    if link_count(&file).map_err(|e| format!("{name}: {e}"))? > 1 {
        return Err(format!("{name} is a hard link and cannot be read by a mod"));
    }
    Ok((file, meta.len()))
}

/// Read what `file` holds, at most `max` bytes: more is refused, a file that
/// grew after the check included.
pub fn read_capped(file: std::fs::File, len: u64, max: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut data = Vec::with_capacity(len as usize);
    file.take(max + 1).read_to_end(&mut data)?;
    if data.len() as u64 > max {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("longer than {max} bytes"),
        ));
    }
    Ok(data)
}

/// How many directory entries name the file `file` is open on.
#[cfg(unix)]
fn link_count(file: &std::fs::File) -> std::io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(file.metadata()?.nlink())
}

#[cfg(windows)]
fn link_count(file: &std::fs::File) -> std::io::Result<u64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    // SAFETY: the handle stays open for the lifetime of `file`, and `info` is
    // a plain-data out parameter.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(u64::from(info.nNumberOfLinks))
}

/// Whether `path` is a plain relative path of ordinary names (no `..`, no
/// root, no drive, no stream or reserved device syntax): what a mod may name
/// inside its folder.
pub fn safe_relative(path: &str) -> Result<PathBuf, String> {
    if path.is_empty()
        || path.len() > 200
        || path.contains(['\0', ':', '\\', '*', '?', '"', '<', '>', '|'])
    {
        return Err(format!(
            "`{path}` is not a plain path inside the mod's folder"
        ));
    }
    let mut out = PathBuf::new();
    for part in Path::new(path).components() {
        match part {
            Component::Normal(n) => {
                let n = n.to_string_lossy();
                let stem = n.split('.').next().unwrap_or("").to_ascii_uppercase();
                let reserved = ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
                    || (stem.len() == 4
                        && (stem.starts_with("COM") || stem.starts_with("LPT"))
                        && stem.as_bytes()[3].is_ascii_digit());
                if reserved || n.ends_with('.') || n.ends_with(' ') {
                    return Err(format!(
                        "`{path}` is not a plain path inside the mod's folder"
                    ));
                }
                out.push(part);
            }
            _ => {
                return Err(format!(
                    "`{path}` is not a plain path inside the mod's folder"
                ));
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err(format!(
            "`{path}` is not a plain path inside the mod's folder"
        ));
    }
    Ok(out)
}

/// The mods folder: `LEONIDA_MODS`, else `mods` beside the executable or in a
/// folder above it (so a run from `d3d12\target\...` finds the repository's
/// own), else `mods` in the current folder.
pub fn mods_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("LEONIDA_MODS") {
        let dir = PathBuf::from(dir);
        return dir.is_dir().then_some(dir);
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut at = exe.parent().map(Path::to_path_buf);
        for _ in 0..6 {
            let Some(dir) = at else { break };
            candidates.push(dir.join("mods"));
            at = dir.parent().map(Path::to_path_buf);
        }
    }
    candidates.push(PathBuf::from("mods"));
    candidates.into_iter().find(|d| d.is_dir())
}

/// The subfolders of `dir` that have a `mod.json`, by name.
pub fn folders(dir: &Path) -> Vec<PathBuf> {
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut all: Vec<PathBuf> = read
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("mod.json").is_file())
        .collect();
    all.sort();
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lua_manifest_is_read_with_its_defaults() {
        let m = parse("example", r#"{"name": " Example ", "script": "main.lua"}"#).unwrap();
        assert_eq!(
            m,
            Manifest {
                folder: "example".into(),
                name: "Example".into(),
                enabled: true,
                script: Some("main.lua".into())
            }
        );
        let m = parse("x", r#"{"enabled": false, "script": "src/a.LUA"}"#).unwrap();
        assert!(!m.enabled);
        assert_eq!(
            (m.name.as_str(), m.script.as_deref()),
            ("x", Some("src/a.LUA"))
        );
        // An asset mod has no script: not ours.
        let m = parse("assets", r#"{"name": "Mandy", "archetype_swaps": []}"#).unwrap();
        assert_eq!(m.script, None);
    }

    #[test]
    fn bad_manifests_say_why() {
        for bad in [
            "[]",
            "{",
            r#"{"enabled": "yes"}"#,
            r#"{"script": 1}"#,
            r#"{"script": "../main.lua"}"#,
            r#"{"script": "/main.lua"}"#,
            r#"{"script": "C:main.lua"}"#,
            r#"{"script": "main.txt"}"#,
            r#"{"script": "a\\b.lua"}"#,
            r#"{"script": "NUL.lua"}"#,
        ] {
            assert!(parse("m", bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn paths_stay_inside() {
        assert!(safe_relative("data.txt").is_ok());
        assert!(safe_relative("sub/dir/data.txt").is_ok());
        for bad in [
            "",
            "..",
            "../x",
            "a/../../x",
            "/x",
            "x:y",
            "a\\b",
            "a/./..",
            "CON",
            "aux.txt",
            "x.",
            "com1",
        ] {
            assert!(safe_relative(bad).is_err(), "{bad:?}");
        }
    }
}

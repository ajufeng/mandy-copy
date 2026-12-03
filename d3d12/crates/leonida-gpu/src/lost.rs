//! A lost host device as a recoverable event: the exit code, the stable log
//! line, and the marker file a launcher reads.
//!
//! A device loss is not a crash: the adapter may come back (a driver reset,
//! a PnP stop and start), and the title's saves are atomic. So the runtime
//! ends the run with [`EXIT_CODE`] and says what happened, where the launcher
//! can see it even when the log goes to a file. Everything else about a host
//! GPU failure keeps the legacy [`LEGACY_GPU_FAILURE`].
//!
//! Contract: `d3d12/docs/device_loss.md`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// `LEONIDA_EXIT_DEVICE_LOST`: the process status of a run that lost the host
/// device. Small and below `0x80000000`, so PowerShell and Python show it as
/// 75; `EX_TEMPFAIL` says a retry may work.
pub const EXIT_CODE: u32 = 75;

/// The status a host GPU failure keeps when it is not a device loss (out of
/// memory, a bad command, a failed close): the legacy `0x887A0005`.
pub const LEGACY_GPU_FAILURE: u32 = 0x887A_0005;

/// `DXGI_ERROR_DEVICE_REMOVED`.
pub const DXGI_ERROR_DEVICE_REMOVED: i32 = 0x887A_0005_u32 as i32;
/// `DXGI_ERROR_DEVICE_HUNG`.
pub const DXGI_ERROR_DEVICE_HUNG: i32 = 0x887A_0006_u32 as i32;
/// `DXGI_ERROR_DEVICE_RESET`.
pub const DXGI_ERROR_DEVICE_RESET: i32 = 0x887A_0007_u32 as i32;
/// `DXGI_ERROR_DRIVER_INTERNAL_ERROR`.
pub const DXGI_ERROR_DRIVER_INTERNAL_ERROR: i32 = 0x887A_0020_u32 as i32;

/// Whether `code` means the host device is gone (or was reset), rather than
/// a failure the runtime can carry on from.
pub fn is_loss(code: i32) -> bool {
    let code = code as u32;
    code == DXGI_ERROR_DEVICE_REMOVED as u32
        || code == DXGI_ERROR_DEVICE_HUNG as u32
        || code == DXGI_ERROR_DEVICE_RESET as u32
        || code == DXGI_ERROR_DRIVER_INTERNAL_ERROR as u32
}

/// The stable DXGI name of a loss `code`, as the log line and marker carry it.
pub fn name(code: i32) -> &'static str {
    match code {
        DXGI_ERROR_DEVICE_REMOVED => "DXGI_ERROR_DEVICE_REMOVED",
        DXGI_ERROR_DEVICE_HUNG => "DXGI_ERROR_DEVICE_HUNG",
        DXGI_ERROR_DEVICE_RESET => "DXGI_ERROR_DEVICE_RESET",
        DXGI_ERROR_DRIVER_INTERNAL_ERROR => "DXGI_ERROR_DRIVER_INTERNAL_ERROR",
        _ => "DXGI_ERROR_UNKNOWN",
    }
}

/// The status a run ends with: [`EXIT_CODE`] for a loss, the legacy code for
/// any other host GPU failure.
pub fn exit_code_for(removed: Option<i32>) -> u32 {
    match removed {
        Some(code) if is_loss(code) => EXIT_CODE,
        _ => LEGACY_GPU_FAILURE,
    }
}

/// What the runtime says about a loss: the marker's fields and the log line.
#[derive(Clone, Debug)]
pub struct Report {
    /// The stable DXGI name ([`name`]).
    pub reason: &'static str,
    /// The exact HRESULT that failed.
    pub hresult: i32,
    /// `GetAdapterLuid()` as `(HighPart, LowPart)`.
    pub luid: Option<(u32, u32)>,
    /// The adapter's description, if the host knows it.
    pub adapter: Option<String>,
    /// `queue::presented()` when the loss was seen.
    pub frame: u64,
    pub pid: u32,
    pub unix: u64,
    /// What failed, in the runtime's own words; truncated in the marker.
    pub what: String,
}

impl Report {
    /// A report of loss `code`. `frame` is the presented-frame count.
    pub fn new(code: i32, what: impl Into<String>, frame: u64) -> Self {
        let unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            reason: name(code),
            hresult: code,
            luid: None,
            adapter: None,
            frame,
            pid: std::process::id(),
            unix,
            what: what.into(),
        }
    }

    /// The marker's text: `leonida-device-lost/1`, one `key=value` per line,
    /// free text percent-encoded, at most [`MARKER_BYTES`] (the launcher
    /// reads no more than 4 KiB).
    pub fn marker(&self) -> String {
        let mut text = format!("leonida-device-lost/1\ncode={EXIT_CODE}\nreason={}\n", self.reason);
        text.push_str(&format!("hresult=0x{:08X}\n", self.hresult));
        text.push_str(&format!("unix={}\npid={}\n", self.unix, self.pid));
        if let Some((high, low)) = self.luid {
            text.push_str(&format!("luid={high:08X}:{low:08X}\n"));
        }
        if let Some(adapter) = &self.adapter {
            text.push_str(&format!("adapter={}\n", percent(adapter)));
        }
        text.push_str(&format!("frame={}\n", self.frame));
        // `what` is cut so the whole marker stays inside the launcher's read.
        let mut what = truncated(&self.what, WHAT_BYTES);
        loop {
            let encoded = percent(what);
            if text.len() + "what=\n".len() + encoded.len() <= MARKER_BYTES {
                text.push_str("what=");
                text.push_str(&encoded);
                text.push('\n');
                break;
            }
            let shorter = truncated(what, what.len() * 3 / 4);
            if shorter.is_empty() {
                text.push_str("what=\n");
                break;
            }
            what = shorter;
        }
        text
    }

    /// The stable line a log reader matches:
    /// `device lost: reason=… hresult=… luid=… adapter="…" frame=… what="…"`.
    pub fn log_line(&self) -> String {
        let (high, low) = self.luid.unwrap_or((0, 0));
        let adapter = self.adapter.as_deref().unwrap_or("").replace('"', "'");
        let what = self.what.replace(['\n', '\r'], " ").replace('"', "'");
        format!(
            "device lost: reason={} hresult=0x{:08X} luid={high:08X}:{low:08X} adapter=\"{adapter}\" frame={} what=\"{what}\"",
            self.reason, self.hresult, self.frame
        )
    }
}

/// The marker's free text is cut here, in UTF-8 bytes, before it is encoded.
const WHAT_BYTES: usize = 1024;
/// The most the launcher reads of the marker.
const MARKER_BYTES: usize = 4096;

/// The marker path the run was given by `run.rs`.
static FILE: Mutex<Option<PathBuf>> = Mutex::new(None);
/// The marker is written once. A second caller **waits** for the first write
/// to finish before it returns, so no concurrent scheduler can terminate the
/// process while the marker is still being published.
static WRITTEN: Mutex<bool> = Mutex::new(false);

/// Sets the marker's path (`LEONIDA_DEVICE_LOST_FILE`, else the data folder's
/// `device-lost.txt`) and lets the next run write it once.
pub fn use_file(path: PathBuf) {
    let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    *FILE.lock().unwrap_or_else(|e| e.into_inner()) = Some(path);
    *written = false;
}

/// Removes a stale marker and any half-written temp file, before title code.
pub fn clear() {
    if let Some(path) = file() {
        clear_at(&path);
    }
}

/// Writes the marker once; `true` when this call wrote it (so the stable line
/// is logged once too). No path set: nothing is written.
pub fn write(report: &Report) -> bool {
    // Hold the claim for the whole write, not just the decision: a parallel
    // caller blocks here until the marker is published, so it cannot exit 75
    // and leave the launcher without one.
    let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if *written {
        return false;
    }
    if let Some(path) = file()
        && let Err(e) = write_to(&path, report)
    {
        tracing::error!(error = %e, path = %path.display(), "device lost: no marker written");
    }
    *written = true;
    true
}

fn file() -> Option<PathBuf> {
    FILE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Writes `report` to `path` atomically: a temp file beside it, flushed, then
/// renamed. A crash leaves either no marker or a complete one.
pub fn write_to(path: &Path, report: &Report) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let temp = temp_path(path);
    let written = (|| {
        let mut out = std::fs::File::create(&temp)?;
        out.write_all(report.marker().as_bytes())?;
        out.sync_all()?;
        drop(out);
        std::fs::rename(&temp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

/// Removes the marker at `path` and any `device-lost.txt.tmp-*` siblings.
pub fn clear_at(path: &Path) {
    let _ = std::fs::remove_file(path);
    let Some(dir) = path.parent() else { return };
    let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
        return;
    };
    let prefix = format!("{name}.tmp-");
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Ends the run with `code` after flushing what the log/console already has.
pub fn end(code: u32) -> ! {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::process::exit(code as i32)
}

/// `<marker>.tmp-<pid>`: beside the marker, so the rename stays on one volume.
fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!(".tmp-{}", std::process::id()));
    path.with_file_name(name)
}

/// Percent-encodes free text for the marker (`%XX` for every byte but the
/// unreserved set), so a quote, `=`, space or UTF-8 name round-trips.
fn percent(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for &byte in text.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => out.push(byte as char),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// `text` cut to at most `max` bytes, on a character boundary.
fn truncated(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// `LEONIDA_TEST_DEVICE_LOST_AFTER=<frames>`: the frame to lose the device
/// after, in builds with `diagnostics` (or tests). `0`, invalid and unset are
/// off; frame numbers start at 1.
#[cfg(any(test, feature = "diagnostics"))]
pub fn injected_after() -> Option<u64> {
    static AFTER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *AFTER.get_or_init(|| parse_after(std::env::var("LEONIDA_TEST_DEVICE_LOST_AFTER").ok().as_deref()))
}

#[cfg(any(test, feature = "diagnostics"))]
fn parse_after(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_device_loss_codes_are_loss() {
        for code in [
            DXGI_ERROR_DEVICE_REMOVED,
            DXGI_ERROR_DEVICE_HUNG,
            DXGI_ERROR_DEVICE_RESET,
            DXGI_ERROR_DRIVER_INTERNAL_ERROR,
        ] {
            assert!(is_loss(code), "{code:#x}");
        }
        for code in [0x8007_000E_u32 as i32, 0x887A_0002_u32 as i32, 0, 1] {
            assert!(!is_loss(code), "{code:#x}");
        }
    }

    #[test]
    fn the_exit_code_is_the_documented_one() {
        assert_eq!(EXIT_CODE, 75);
        assert_eq!(exit_code_for(Some(DXGI_ERROR_DEVICE_REMOVED)), 75);
        assert_eq!(exit_code_for(Some(DXGI_ERROR_DEVICE_RESET)), 75);
        assert_eq!(exit_code_for(Some(0x8007_000E_u32 as i32)), LEGACY_GPU_FAILURE);
        assert_eq!(exit_code_for(None), LEGACY_GPU_FAILURE);
    }

    #[test]
    fn the_marker_is_atomic_and_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("device-lost.txt");
        let mut report = Report::new(DXGI_ERROR_DEVICE_REMOVED, "Present failed", 13472);
        report.luid = Some((0, 0xA1B2));
        report.adapter = Some("NVIDIA GeForce RTX 4070".into());
        write_to(&path, &report).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text,
            "leonida-device-lost/1\n\
             code=75\n\
             reason=DXGI_ERROR_DEVICE_REMOVED\n\
             hresult=0x887A0005\n\
             unix="
                .to_owned()
                + &report.unix.to_string()
                + "\npid="
                + &report.pid.to_string()
                + "\nluid=00000000:0000A1B2\n\
                   adapter=NVIDIA%20GeForce%20RTX%204070\n\
                   frame=13472\n\
                   what=Present%20failed\n"
        );
        // A second write replaces the marker whole, and no temp file is left.
        report.what = "ResizeBuffers failed".into();
        write_to(&path, &report).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), report.marker());
        assert!(
            std::fs::read_dir(dir.path())
                .unwrap()
                .flatten()
                .all(|e| !e.file_name().to_string_lossy().contains(".tmp-"))
        );
        clear_at(&path);
        assert!(!path.exists());
    }

    #[test]
    fn marker_values_are_percent_encoded() {
        let mut report = Report::new(DXGI_ERROR_DEVICE_RESET, "a \"quote\" = and \u{e9}", 1);
        report.adapter = Some("a \"card\" = caf\u{e9}".into());
        let text = report.marker();
        let adapter = text
            .lines()
            .find_map(|line| line.strip_prefix("adapter="))
            .unwrap();
        assert_eq!(decode(adapter), "a \"card\" = caf\u{e9}");
        let what = text.lines().find_map(|line| line.strip_prefix("what=")).unwrap();
        assert_eq!(decode(what), "a \"quote\" = and \u{e9}");
    }

    #[test]
    fn the_marker_cuts_free_text_to_1024_bytes_on_a_character_boundary() {
        let mut report = Report::new(DXGI_ERROR_DEVICE_REMOVED, "\u{e9}", 0);
        report.what = "\u{e9}".repeat(1000);
        let text = report.marker();
        let what = text.lines().find_map(|line| line.strip_prefix("what=")).unwrap();
        assert!(decode(what).len() <= WHAT_BYTES);
        assert!(decode(what).chars().all(|c| c == '\u{e9}'));
        assert!(text.len() <= MARKER_BYTES);
    }

    #[test]
    fn the_marker_stays_under_the_launchers_read_with_a_long_what_and_adapter() {
        let mut report = Report::new(DXGI_ERROR_DEVICE_REMOVED, "x", 0);
        report.adapter = Some("\u{4e16}".repeat(128));
        report.what = "\u{4e16}".repeat(1000);
        assert!(report.marker().len() <= MARKER_BYTES);
    }

    #[test]
    fn injection_switch_parses() {
        assert_eq!(parse_after(Some("120")), Some(120));
        assert_eq!(parse_after(Some("0")), Some(0));
        assert_eq!(parse_after(Some(" 7 ")), Some(7));
        assert_eq!(parse_after(Some("no")), None);
        assert_eq!(parse_after(Some("")), None);
        assert_eq!(parse_after(None), None);
        // Frames start at 1, so 0 never matches.
        assert_ne!(parse_after(Some("0")), Some(1));
    }

    #[test]
    fn without_the_switch_no_present_is_injected() {
        // The parser is the switch's only reader; a frame is never 0.
        for frame in [1u64, 2, 60, u64::MAX] {
            assert_ne!(parse_after(None), Some(frame));
            assert_ne!(parse_after(Some("0")), Some(frame));
            assert_ne!(parse_after(Some("not a number")), Some(frame));
        }
    }

    /// The injection goes through the real path: the marker is written and the
    /// process ends with 75. Run in a child, because the real path exits.
    #[cfg(windows)]
    #[test]
    fn the_injection_reaches_exit_75_and_writes_the_marker() {
        const NAME: &str = "lost::tests::the_injection_reaches_exit_75_and_writes_the_marker";
        let path = std::env::var_os("LEONIDA_DEVICE_LOST_TEST_MARKER");
        if let Some(path) = path {
            use_file(PathBuf::from(path));
            clear();
            assert_eq!(injected_after(), Some(1));
            crate::queue::injected_loss(1);
            unreachable!("the injection ended the process");
        }
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("device-lost.txt");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"])
            .env("LEONIDA_DEVICE_LOST_TEST_MARKER", &marker)
            .env("LEONIDA_TEST_DEVICE_LOST_AFTER", "1")
            .env_remove("LEONIDA_DEVICE_LOST_FILE")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(75), "{}", String::from_utf8_lossy(&out.stderr));
        let text = std::fs::read_to_string(&marker).unwrap();
        assert!(text.starts_with("leonida-device-lost/1\ncode=75\n"));
        assert!(text.contains("reason=DXGI_ERROR_DEVICE_REMOVED\n"));
        assert!(text.contains("hresult=0x887A0005\n"));
        assert!(text.contains("what=LEONIDA_TEST_DEVICE_LOST_AFTER%3D1\n"));
    }

    fn decode(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%'
                && i + 2 < bytes.len()
                && let Ok(byte) = u8::from_str_radix(&text[i + 1..i + 3], 16)
            {
                out.push(byte);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        }
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn a_concurrent_caller_returns_only_after_the_marker_exists() {
        use std::sync::{Arc, Barrier};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("device-lost.txt");
        for _ in 0..64 {
            use_file(path.clone());
            clear();
            let barrier = Arc::new(Barrier::new(2));
            let mut threads = Vec::new();
            for _ in 0..2 {
                let barrier = Arc::clone(&barrier);
                let path = path.clone();
                threads.push(std::thread::spawn(move || {
                    barrier.wait();
                    let wrote = write(&Report::new(
                        DXGI_ERROR_DEVICE_REMOVED,
                        "Present failed",
                        1,
                    ));
                    if !wrote {
                        assert!(
                            path.exists(),
                            "a losing caller returned before the marker was published"
                        );
                    }
                }));
            }
            for thread in threads {
                thread.join().unwrap();
            }
            assert!(path.exists());
        }
        clear();
    }
}

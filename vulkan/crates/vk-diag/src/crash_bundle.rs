//! Structured crash & hang bundle dumper (`CrashBundle` + `CrashBundleWriter`).
//!
//! Atomically writes `bundle.json`, human-readable `summary.md`, and optional SPIR-V shader
//! `.spv` dumps (with BLAKE3 hashes) into a sanitized crash directory without ever panicking on
//! I/O failures.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ash::vk;
use serde::{Deserialize, Serialize};
use vk_backend::DeviceFaultReport;

mod snapshot;

#[cfg(test)]
pub(crate) use snapshot::find_entry_by_role_and_lo32;
pub use snapshot::{
    BreadcrumbSnapshot, CapturedBreadcrumbEntry, CapturedBreadcrumbKind,
    DeviceFaultAddressSummary, DeviceFaultSummary, DeviceFaultVendorSummary, GateStatsSummary,
    PendingGateSummary, QueueBreadcrumbStatus, SchedulerSummary,
};

use crate::api_ring::{ApiEvent, ApiTraceRing};
use crate::capture::hex_encode;
use crate::config::sanitize_crash_dir;
use crate::error::DiagError;
use crate::telemetry::TelemetrySnapshot;

/// Monotonic nonce ensuring unique sibling temp filenames across concurrent writers.
static ATOMIC_TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// High-level cause triggering a [`CrashBundle`] capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrashReason {
    /// Vulkan returned `VK_ERROR_DEVICE_LOST`.
    DeviceLost,
    /// Scheduler stall watchdog or hang detector tripped.
    WatchdogHang,
    /// GPU breadcrumb started/finished sequence diverged (in-flight draw/dispatch hung).
    BreadcrumbMismatch,
    /// Explicitly triggered by operator, diagnostic hotkey, or test harness.
    Manual,
}

impl CrashReason {
    /// Short snake_case slug suitable for filenames and Markdown headers.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceLost => "device_lost",
            Self::WatchdogHang => "watchdog_hang",
            Self::BreadcrumbMismatch => "breadcrumb_mismatch",
            Self::Manual => "manual",
        }
    }
}

/// Shader stage tag for dumped SPIR-V artifacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
    Geometry,
    TessControl,
    TessEval,
    Mesh,
    Task,
    Unknown,
}

impl ShaderStage {
    /// Short lowercase prefix used when naming `.spv` files.
    #[inline]
    pub const fn short_tag(self) -> &'static str {
        match self {
            Self::Vertex => "vs",
            Self::Fragment => "fs",
            Self::Compute => "cs",
            Self::Geometry => "gs",
            Self::TessControl => "tcs",
            Self::TessEval => "tes",
            Self::Mesh => "ms",
            Self::Task => "ts",
            Self::Unknown => "sh",
        }
    }
}

/// Optional SPIR-V shader binary attached to a [`CrashBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderDumpEntry {
    /// Caller-supplied label (validated against path traversal before writing).
    pub label: String,
    /// Pipeline shader stage.
    pub stage: ShaderStage,
    /// Runtime 64-bit shader cache hash.
    pub shader_hash: u64,
    /// Full BLAKE3 hex digest of the little-endian SPIR-V word bytes.
    pub blake3_hex: String,
    /// Number of 32-bit SPIR-V words.
    pub word_count: usize,
    /// Relative path inside the bundle directory once written (e.g., `shaders/fs_...spv`).
    pub dumped_file: Option<String>,
    /// Raw SPIR-V words (written to disk as `.spv`, omitted from `bundle.json`).
    #[serde(skip)]
    pub spirv_words: Vec<u32>,
}

impl ShaderDumpEntry {
    /// Creates a new [`ShaderDumpEntry`] and computes its BLAKE3 digest over the SPIR-V words.
    pub fn new(
        label: impl Into<String>,
        stage: ShaderStage,
        shader_hash: u64,
        spirv_words: Vec<u32>,
    ) -> Self {
        let bytes = words_to_le_bytes(&spirv_words);
        let blake3_hex = hex_encode(blake3::hash(&bytes).as_bytes());
        let word_count = spirv_words.len();
        Self {
            label: label.into(),
            stage,
            shader_hash,
            blake3_hex,
            word_count,
            dumped_file: None,
            spirv_words,
        }
    }
}

/// Complete structured crash/hang diagnostic bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrashBundle {
    /// Bundle schema version.
    pub schema_version: u32,
    /// Unix epoch timestamp in milliseconds when the bundle was assembled.
    pub created_unix_ms: u64,
    /// Trigger reason (`DeviceLost`, `WatchdogHang`, `BreadcrumbMismatch`, or `Manual`).
    pub reason: CrashReason,
    /// Human-readable summary message.
    pub detail: String,
    /// Optional device/driver label (free of hardcoded vendor checks).
    pub device_label: Option<String>,
    /// GPU/CPU breadcrumb snapshot across all 5 queues.
    pub breadcrumbs: BreadcrumbSnapshot,
    /// Scheduler counters and pending gate summary.
    pub scheduler: SchedulerSummary,
    /// Optional `VK_EXT_device_fault` report.
    pub device_fault: Option<DeviceFaultSummary>,
    /// Chronological snapshot of recent API/submission events.
    pub api_events: Vec<ApiEvent>,
    /// Live runtime telemetry counters and frame-time percentiles.
    pub telemetry: TelemetrySnapshot,
    /// Optional SPIR-V shader dump entries.
    pub shaders: Vec<ShaderDumpEntry>,
}

impl CrashBundle {
    /// Current JSON schema version for [`CrashBundle`].
    pub const SCHEMA_VERSION: u32 = 1;

    /// Assembles a new [`CrashBundle`] from live runtime diagnostic components.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        reason: CrashReason,
        detail: impl Into<String>,
        device_label: Option<String>,
        breadcrumbs: BreadcrumbSnapshot,
        scheduler: SchedulerSummary,
        device_fault: Option<&DeviceFaultReport>,
        api_ring: &ApiTraceRing,
        telemetry: TelemetrySnapshot,
        shaders: Vec<ShaderDumpEntry>,
    ) -> Self {
        let created_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
            .unwrap_or(0);
        Self {
            schema_version: Self::SCHEMA_VERSION,
            created_unix_ms,
            reason,
            detail: detail.into(),
            device_label,
            breadcrumbs,
            scheduler,
            device_fault: device_fault.map(DeviceFaultSummary::from),
            api_events: api_ring.snapshot(),
            telemetry,
            shaders,
        }
    }

    /// Renders a human-readable Markdown post-mortem summary (`summary.md`).
    pub fn render_markdown(&self) -> String {
        let mut md = String::with_capacity(2048);
        let _ = writeln!(md, "# Leonida Vulkan Crash / Hang Bundle\n");
        let _ = writeln!(md, "- **Reason:** `{:?}` (`{}`)", self.reason, self.reason.as_str());
        let _ = writeln!(md, "- **Created (unix ms):** `{}`", self.created_unix_ms);
        if let Some(ref dev) = self.device_label {
            let _ = writeln!(md, "- **Device:** `{dev}`");
        }
        let _ = writeln!(md, "- **Detail:** {}\n", self.detail);

        let _ = writeln!(md, "## Telemetry\n");
        let _ = writeln!(md, "```text\n{}\n```\n", self.telemetry.format_hud_line());

        let _ = writeln!(md, "## Breadcrumbs (`{}`)\n", self.breadcrumbs.backend);
        let _ = writeln!(md, "- Latest ring seq: `{}`", self.breadcrumbs.latest_seq);
        let _ = writeln!(
            md,
            "- Any in-flight mismatch: `{}`\n",
            self.breadcrumbs.has_mismatch()
        );
        let _ = writeln!(
            md,
            "| Queue | GPU Started | GPU Finished | Mismatch | Last Begun Command |"
        );
        let _ = writeln!(md, "| --- | --- | --- | --- | --- |");
        for q in &self.breadcrumbs.queues {
            let started = q
                .gpu_started_seq
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_owned());
            let finished = q
                .gpu_finished_seq
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_owned());
            let begun_desc = q
                .last_begun
                .map(|e| {
                    format!(
                        "seq={} {:?} list={} cmd={} pso={}",
                        e.seq, e.kind, e.list_generation, e.command_index, e.pipeline_id
                    )
                })
                .unwrap_or_else(|| "-".to_owned());
            let _ = writeln!(
                md,
                "| {:?} | {} | {} | {} | {} |",
                q.queue_role, started, finished, q.in_flight_mismatch, begun_desc
            );
        }
        let _ = writeln!(md);

        let _ = writeln!(md, "## Scheduler & Gates\n");
        let _ = writeln!(
            md,
            "- Pending ops: `{}` | Work submits: `{}` | Sparse submits: `{}`",
            self.scheduler.pending_ops,
            self.scheduler.total_work_submits,
            self.scheduler.total_sparse_submits
        );
        let _ = writeln!(
            md,
            "- Gates: immediate=`{}`, cpu_poll=`{}`, gpu_relay=`{}`, watchdog=`{}`, cycles=`{}`, tainted=`{}`",
            self.scheduler.gates.satisfied_immediately,
            self.scheduler.gates.satisfied_by_cpu_poll,
            self.scheduler.gates.satisfied_by_gpu_relay,
            self.scheduler.gates.watchdog_releases,
            self.scheduler.gates.cycle_releases,
            self.scheduler.gates.tainted,
        );
        let _ = writeln!(
            md,
            "- Timeline submitted: `{:?}` | completed: `{:?}`\n",
            self.scheduler.last_submitted, self.scheduler.last_completed
        );
        if !self.scheduler.pending_gates.is_empty() {
            let _ = writeln!(md, "### Pending Gates\n");
            for g in &self.scheduler.pending_gates {
                let _ = writeln!(
                    md,
                    "- `{:?}` va=`0x{:016x}` expected=`0x{:x}` mask=`0x{:x}` op=`{}` held=`{}ms` ({})",
                    g.queue_role, g.target_va, g.expected_value, g.mask, g.compare_op, g.held_ms, g.note
                );
            }
            let _ = writeln!(md);
        }

        if let Some(ref fault) = self.device_fault {
            let _ = writeln!(md, "## Device Fault (`VK_EXT_device_fault`)\n");
            let _ = writeln!(md, "- Description: `{}`", fault.description);
            for a in &fault.address_infos {
                let _ = writeln!(
                    md,
                    "- Address: type=`{}` addr=`0x{:016x}` precision=`0x{:x}`",
                    a.address_type, a.reported_address, a.address_precision
                );
            }
            for v in &fault.vendor_infos {
                let _ = writeln!(
                    md,
                    "- Vendor info: desc=`{}` code=`0x{:x}` data=`0x{:x}`",
                    v.description, v.fault_code, v.fault_data
                );
            }
            let _ = writeln!(md);
        }

        let _ = writeln!(md, "## Recent API Trace ({} events)\n", self.api_events.len());
        let tail_start = self.api_events.len().saturating_sub(32);
        for ev in &self.api_events[tail_start..] {
            let _ = writeln!(
                md,
                "- `#{}` t=`{}ns` `{:?}` queue=`{:?}` fence=`{}` payload=`[0x{:x}, 0x{:x}]`",
                ev.seq,
                ev.timestamp_ns,
                ev.kind,
                ev.queue_role,
                ev.fence_or_seq,
                ev.payload[0],
                ev.payload[1]
            );
        }
        let _ = writeln!(md);

        if !self.shaders.is_empty() {
            let _ = writeln!(md, "## Shader Dumps ({})\n", self.shaders.len());
            for sh in &self.shaders {
                let file = sh.dumped_file.as_deref().unwrap_or("<not written>");
                let _ = writeln!(
                    md,
                    "- `{}` stage=`{:?}` hash=`0x{:016x}` words=`{}` blake3=`{}` file=`{}`",
                    sh.label, sh.stage, sh.shader_hash, sh.word_count, sh.blake3_hex, file
                );
            }
        }
        md
    }
}

/// Output paths produced by [`CrashBundleWriter::write_bundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrashBundlePaths {
    pub bundle_dir: PathBuf,
    pub json_path: PathBuf,
    pub summary_path: PathBuf,
    pub shader_paths: Vec<PathBuf>,
}

/// Path-traversal-safe, atomic writer for [`CrashBundle`] artifacts and shader `.spv` dumps.
#[derive(Clone, Debug)]
pub struct CrashBundleWriter {
    root_dir: PathBuf,
}

impl CrashBundleWriter {
    /// Creates a writer rooted at `crash_dir`, rejecting empty, NUL/control, or `..` traversal paths.
    pub fn new(crash_dir: impl AsRef<Path>) -> Result<Self, DiagError> {
        let raw = crash_dir.as_ref();
        let raw_str = raw.to_str().ok_or_else(|| DiagError::InvalidPath {
            path: raw.to_path_buf(),
            reason: "crash directory path is not valid UTF-8".to_owned(),
        })?;
        let sanitized = sanitize_crash_dir(raw_str)
            .map_err(|reason| DiagError::InvalidPath {
                path: raw.to_path_buf(),
                reason,
            })?
            .ok_or_else(|| DiagError::InvalidPath {
                path: raw.to_path_buf(),
                reason: "crash directory path must not be empty".to_owned(),
            })?;
        Ok(Self {
            root_dir: sanitized,
        })
    }

    /// Returns the sanitized root directory.
    #[inline]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Atomically writes `bundle.json`, `summary.md`, and any attached `shaders/*.spv` into
    /// `root_dir` (or `root_dir/<subdir>` if `subdir` is `Some`).
    ///
    /// Pre-validates all paths, shader labels, and `blake3_hex` digests before creating any
    /// directories or files, rejects symlinks, and never panics on I/O failure.
    pub fn write_bundle(
        &self,
        bundle: &CrashBundle,
        subdir: Option<&str>,
    ) -> Result<CrashBundlePaths, DiagError> {
        reject_symlink(&self.root_dir)?;
        let bundle_dir = match subdir {
            Some(name) => {
                validate_safe_single_segment(name, &self.root_dir)?;
                self.root_dir.join(name)
            }
            None => self.root_dir.clone(),
        };
        reject_symlink(&bundle_dir)?;

        // Pre-validate every shader entry BEFORE creating any directories or writing files so
        // invalid inputs never leave partial artifacts on disk.
        let planned_filenames: Vec<String> = bundle
            .shaders
            .iter()
            .enumerate()
            .map(|(idx, sh)| build_safe_shader_filename(sh, idx))
            .collect::<Result<_, _>>()?;

        let shaders_dir = bundle_dir.join("shaders");
        if !planned_filenames.is_empty() {
            reject_symlink(&shaders_dir)?;
        }

        fs::create_dir_all(&bundle_dir).map_err(|source| DiagError::Io {
            path: bundle_dir.clone(),
            source,
        })?;
        reject_symlink(&bundle_dir)?;

        let mut finalized = bundle.clone();
        let mut shader_paths = Vec::with_capacity(finalized.shaders.len());

        if !finalized.shaders.is_empty() {
            fs::create_dir_all(&shaders_dir).map_err(|source| DiagError::Io {
                path: shaders_dir.clone(),
                source,
            })?;
            reject_symlink(&shaders_dir)?;

            for (sh, filename) in finalized.shaders.iter_mut().zip(planned_filenames) {
                let rel = format!("shaders/{filename}");
                let dest = shaders_dir.join(&filename);
                if !dest.starts_with(&shaders_dir) {
                    return Err(DiagError::InvalidPath {
                        path: dest,
                        reason: "shader dump path escaped shaders directory".to_owned(),
                    });
                }
                reject_symlink(&dest)?;
                let bytes = words_to_le_bytes(&sh.spirv_words);
                write_file_atomic(&dest, &bytes)?;
                sh.dumped_file = Some(rel);
                shader_paths.push(dest);
            }
        }

        let json_bytes = serde_json::to_vec_pretty(&finalized)?;
        let json_path = bundle_dir.join("bundle.json");
        reject_symlink(&json_path)?;
        write_file_atomic(&json_path, &json_bytes)?;

        let summary_md = finalized.render_markdown();
        let summary_path = bundle_dir.join("summary.md");
        reject_symlink(&summary_path)?;
        write_file_atomic(&summary_path, summary_md.as_bytes())?;

        Ok(CrashBundlePaths {
            bundle_dir,
            json_path,
            summary_path,
            shader_paths,
        })
    }

    /// Atomically dumps a single SPIR-V shader into `root_dir/shaders/<safe_name>.spv`.
    pub fn write_shader_dump(&self, entry: &ShaderDumpEntry) -> Result<PathBuf, DiagError> {
        reject_symlink(&self.root_dir)?;
        let filename = build_safe_shader_filename(entry, 0)?;
        let shaders_dir = self.root_dir.join("shaders");
        reject_symlink(&shaders_dir)?;
        fs::create_dir_all(&shaders_dir).map_err(|source| DiagError::Io {
            path: shaders_dir.clone(),
            source,
        })?;
        reject_symlink(&shaders_dir)?;
        let dest = shaders_dir.join(&filename);
        if !dest.starts_with(&shaders_dir) {
            return Err(DiagError::InvalidPath {
                path: dest,
                reason: "shader dump path escaped shaders directory".to_owned(),
            });
        }
        reject_symlink(&dest)?;
        let bytes = words_to_le_bytes(&entry.spirv_words);
        write_file_atomic(&dest, &bytes)?;
        Ok(dest)
    }
}

/// Rejects an existing symlink at `path` via `fs::symlink_metadata` (non-existent paths are OK).
fn reject_symlink(path: &Path) -> Result<(), DiagError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(DiagError::InvalidPath {
            path: path.to_path_buf(),
            reason: "refusing to follow symlink inside crash bundle directory".to_owned(),
        }),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Ok(()),
    }
}

/// Returns `true` if `stem` matches a reserved Windows DOS device filename.
fn is_windows_reserved_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Validates that `name` is a single safe path segment across POSIX and Windows.
fn validate_safe_single_segment(name: &str, base: &Path) -> Result<(), DiagError> {
    let has_forbidden_byte = name.bytes().any(|b| {
        b < 0x20
            || b == 0x7F
            || matches!(b, b'/' | b'\\' | b':' | b'<' | b'>' | b'"' | b'|' | b'?' | b'*')
    });
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains("..")
        || name.ends_with('.')
        || name.ends_with(' ')
        || has_forbidden_byte
        || is_windows_reserved_device_name(name)
    {
        return Err(DiagError::InvalidPath {
            path: base.join(name),
            reason: format!("unsafe path segment '{name}' rejected"),
        });
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(DiagError::InvalidPath {
            path: base.join(name),
            reason: format!("segment '{name}' must be a single normal path component"),
        }),
    }
}

fn build_safe_shader_filename(entry: &ShaderDumpEntry, index: usize) -> Result<String, DiagError> {
    validate_safe_single_segment(&entry.label, Path::new("shaders"))?;
    if entry.blake3_hex.is_empty() || !entry.blake3_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DiagError::InvalidPath {
            path: PathBuf::from(&entry.blake3_hex),
            reason: "shader blake3_hex must be non-empty ASCII hexadecimal digits".to_owned(),
        });
    }
    let clean_label: String = entry
        .label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let hash_prefix: String = entry.blake3_hex.chars().take(12).collect();
    Ok(format!(
        "{:02}_{}_{}_{:016x}_{}.spv",
        index,
        entry.stage.short_tag(),
        clean_label,
        entry.shader_hash,
        hash_prefix,
    ))
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Atomically writes `bytes` to `target` via `O_EXCL` sibling temp file + `sync_all()` + rename.
pub(crate) fn write_file_atomic(target: &Path, bytes: &[u8]) -> Result<(), DiagError> {
    if target.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(DiagError::InvalidPath {
            path: target.to_path_buf(),
            reason: "target path must not contain '..' parent traversal".to_owned(),
        });
    }
    reject_symlink(target)?;
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        reject_symlink(parent)?;
        fs::create_dir_all(parent).map_err(|source| DiagError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
        reject_symlink(parent)?;
    }

    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| DiagError::InvalidPath {
            path: target.to_path_buf(),
            reason: "target path has no valid UTF-8 filename".to_owned(),
        })?;

    let (tmp_path, mut file) = create_unique_temp_file(parent, file_name)?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.flush()?;
        match file.sync_all() {
            Ok(()) => Ok(()),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::Unsupported | std::io::ErrorKind::InvalidInput
                ) =>
            {
                Ok(())
            }
            Err(err) => Err(err),
        }
    })();
    drop(file);

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(DiagError::Io {
            path: tmp_path,
            source,
        });
    }

    let rename_res = rename_replace(&tmp_path, target);
    if let Err(source) = rename_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(DiagError::Io {
            path: target.to_path_buf(),
            source,
        });
    }
    Ok(())
}

/// Creates a brand-new sibling temp file with `create_new(true)` (`O_EXCL`), never following
/// a pre-planted symlink.
fn create_unique_temp_file(parent: &Path, file_name: &str) -> Result<(PathBuf, fs::File), DiagError> {
    const MAX_ATTEMPTS: usize = 16;
    let pid = std::process::id();
    for _ in 0..MAX_ATTEMPTS {
        let nonce = ATOMIC_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{nonce}"));
        match OpenOptions::new().write(true).create_new(true).open(&tmp_path) {
            Ok(f) => return Ok((tmp_path, f)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(DiagError::Io {
                    path: tmp_path,
                    source,
                });
            }
        }
    }
    Err(DiagError::Io {
        path: parent.to_path_buf(),
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted unique temp file attempts",
        ),
    })
}

fn rename_replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        #[cfg(windows)]
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            let _ = fs::remove_file(dst);
            fs::rename(src, dst)
        }
        Err(err) => Err(err),
    }
}

/// Convenience helper checking whether `vk::Result` indicates a lost Vulkan device.
#[inline]
pub const fn is_device_lost_result(res: vk::Result) -> bool {
    matches!(res, vk::Result::ERROR_DEVICE_LOST)
}

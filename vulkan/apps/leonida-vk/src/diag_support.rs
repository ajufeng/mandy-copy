//! Diagnostic configuration inspection and atomic verified `CrashBundle` capture helpers
//! wrapping `vk-diag` for `leonida-vk`.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use vk_diag::{
    ApiTraceRing, BreadcrumbSnapshot, CrashBundle, CrashBundleWriter, CrashReason, DiagConfig,
    DiagConfigWarning, ENV_BISECT_RANGE, ENV_CAPTURE_FRAME, ENV_CRASH_DIR, ENV_DUMP_SHADER,
    ENV_FORCE_MONO_PSO, ENV_FORCE_STRATEGY, ENV_LOG_SUBMITS, ENV_SYNC_EVERY_DRAW, SchedulerSummary,
    ShaderDumpFilter, TelemetrySnapshot,
};

/// Structured output emitted by `leonida-vk diag [--json]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagInspectReport {
    /// `true` when at least one `LEONIDA_VK_*` diagnostic switch is active.
    pub any_enabled: bool,
    /// Parsed diagnostic configuration (safe defaults for unset/invalid switches).
    pub config: DiagConfig,
    /// Non-fatal parse warnings for malformed environment variable values.
    pub warnings: Vec<DiagConfigWarning>,
}

/// Loads `DiagConfig` from the process environment without panicking and logs any warnings.
pub fn load_diag_report() -> DiagInspectReport {
    let (config, warnings) = DiagConfig::from_env();
    DiagConfig::log_warnings(&warnings);
    let any_enabled = config.is_any_enabled();
    DiagInspectReport {
        any_enabled,
        config,
        warnings,
    }
}

/// Renders a human-readable summary of [`DiagInspectReport`].
pub fn render_diag_text(report: &DiagInspectReport) -> String {
    let c = &report.config;
    let mut out = String::with_capacity(512);
    let _ = writeln!(out, "Diagnostics    : any_enabled={}", report.any_enabled);
    let _ = writeln!(
        out,
        "  {ENV_SYNC_EVERY_DRAW:<26}: {}",
        c.sync_every_draw
    );
    let _ = writeln!(
        out,
        "  {ENV_FORCE_STRATEGY:<26}: {}",
        c.force_strategy
            .map(|s| format!("{s:?}"))
            .unwrap_or_else(|| "none".to_owned())
    );
    let _ = writeln!(
        out,
        "  {ENV_FORCE_MONO_PSO:<26}: {}",
        c.force_mono_pso
    );
    let _ = writeln!(
        out,
        "  {ENV_DUMP_SHADER:<26}: {}",
        format_shader_dump_filter(&c.dump_shader)
    );
    let _ = writeln!(
        out,
        "  {ENV_CRASH_DIR:<26}: {}",
        c.crash_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_owned())
    );
    let _ = writeln!(
        out,
        "  {ENV_CAPTURE_FRAME:<26}: {}",
        c.capture_frame
            .map(|f| f.to_string())
            .unwrap_or_else(|| "none".to_owned())
    );
    let _ = writeln!(
        out,
        "  {ENV_BISECT_RANGE:<26}: {}",
        c.bisect_range
            .as_ref()
            .map(|r| format!("{}..={}", r.start(), r.end()))
            .unwrap_or_else(|| "none".to_owned())
    );
    let _ = writeln!(out, "  {ENV_LOG_SUBMITS:<26}: {}", c.log_submits);
    if !report.warnings.is_empty() {
        let _ = writeln!(out, "Warnings ({}):", report.warnings.len());
        for w in &report.warnings {
            let _ = writeln!(
                out,
                "  - {}={:?}: {}",
                w.var_name, w.raw_value, w.message
            );
        }
    }
    out
}

fn format_shader_dump_filter(filter: &ShaderDumpFilter) -> String {
    match filter {
        ShaderDumpFilter::None => "none".to_owned(),
        ShaderDumpFilter::All => "all".to_owned(),
        ShaderDumpFilter::Hashes(hashes) => {
            let hex: Vec<String> = hashes.iter().map(|h| format!("0x{h:016x}")).collect();
            format!("hashes([{}])", hex.join(", "))
        }
    }
}

/// Metadata returned after atomically writing and verifying a [`CrashBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenCrashBundle {
    /// Directory containing `bundle.json` and `summary.md`.
    pub bundle_dir: String,
    /// Path to the written & parsed `bundle.json`.
    pub json_path: String,
    /// Path to the written & verified `summary.md`.
    pub summary_path: String,
    /// `true` once `bundle.json` round-trips cleanly and `summary.md` is verified non-empty.
    pub verified: bool,
    /// Trigger reason recorded inside the bundle.
    pub reason: CrashReason,
}

/// Validates a crash-bundle output directory upfront via [`CrashBundleWriter::new`], rejecting
/// empty, NUL/control-byte, or `..` path-traversal paths before GPU or guest execution starts.
pub fn validate_crash_dir(crash_dir: &Path) -> Result<(), String> {
    CrashBundleWriter::new(crash_dir)
        .map(|_| ())
        .map_err(|e| format!("invalid crash directory `{}`: {e}", crash_dir.display()))
}

/// Resolves the effective crash-bundle output directory (CLI `--crash-dir` overrides
/// `LEONIDA_VK_CRASH_DIR`).
pub fn resolve_crash_dir<'a>(
    cli_override: Option<&'a Path>,
    diag: &'a DiagConfig,
) -> Option<&'a Path> {
    cli_override.or(diag.crash_dir.as_deref())
}

/// Atomically writes a [`CrashBundle`] into `crash_dir` via [`CrashBundleWriter`] and verifies
/// both `bundle.json` (JSON round-trip) and `summary.md` (non-empty Markdown header).
pub fn write_and_verify_crash_bundle(
    crash_dir: &Path,
    reason: CrashReason,
    detail: impl Into<String>,
    device_label: Option<String>,
    api_ring: &ApiTraceRing,
    telemetry: TelemetrySnapshot,
) -> Result<WrittenCrashBundle, String> {
    let writer = CrashBundleWriter::new(crash_dir)
        .map_err(|e| format!("invalid crash directory `{}`: {e}", crash_dir.display()))?;
    let bundle = CrashBundle::assemble(
        reason,
        detail,
        device_label,
        BreadcrumbSnapshot {
            backend: "CpuRingOnly".to_owned(),
            ..BreadcrumbSnapshot::default()
        },
        SchedulerSummary::default(),
        None,
        api_ring,
        telemetry,
        Vec::new(),
    );
    let paths = writer
        .write_bundle(&bundle, None)
        .map_err(|e| format!("failed to write crash bundle: {e}"))?;

    // Verify `bundle.json` parses cleanly and matches expected schema/reason.
    let json_bytes = fs::read(&paths.json_path).map_err(|e| {
        format!(
            "failed to read back `{}` for verification: {e}",
            paths.json_path.display()
        )
    })?;
    let parsed: CrashBundle = serde_json::from_slice(&json_bytes).map_err(|e| {
        format!(
            "written `{}` failed JSON verification: {e}",
            paths.json_path.display()
        )
    })?;
    if parsed.schema_version != CrashBundle::SCHEMA_VERSION || parsed.reason != reason {
        return Err(format!(
            "written `{}` metadata mismatch (schema={}, reason={:?})",
            paths.json_path.display(),
            parsed.schema_version,
            parsed.reason
        ));
    }

    // Verify `summary.md` exists and contains the bundle header.
    let summary_md = fs::read_to_string(&paths.summary_path).map_err(|e| {
        format!(
            "failed to read back `{}` for verification: {e}",
            paths.summary_path.display()
        )
    })?;
    if !summary_md.contains("Leonida Vulkan Crash / Hang Bundle") {
        return Err(format!(
            "written `{}` missing expected Markdown header",
            paths.summary_path.display()
        ));
    }

    Ok(WrittenCrashBundle {
        bundle_dir: paths.bundle_dir.display().to_string(),
        json_path: paths.json_path.display().to_string(),
        summary_path: paths.summary_path.display().to_string(),
        verified: true,
        reason,
    })
}

/// Wraps a failure message with atomic crash-bundle capture when `crash_dir` is configured.
pub fn attach_crash_bundle_on_error(
    err_msg: String,
    crash_dir: Option<&Path>,
    detail: String,
    device_label: Option<String>,
    api_ring: &ApiTraceRing,
    telemetry: TelemetrySnapshot,
) -> String {
    let Some(dir) = crash_dir else {
        return err_msg;
    };
    match write_and_verify_crash_bundle(
        dir,
        CrashReason::Manual,
        detail,
        device_label,
        api_ring,
        telemetry,
    ) {
        Ok(written) => format!("{err_msg} (crash bundle written to `{}`)", written.bundle_dir),
        Err(bundle_err) => {
            format!("{err_msg} (additionally failed to write crash bundle: {bundle_err})")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_backend::QueueRole;
    use vk_diag::{ApiEventKind, TelemetryRecorder};

    #[test]
    fn writes_and_verifies_manual_crash_bundle() {
        let dir = std::env::temp_dir().join(format!(
            "leonida_vk_diag_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let ring = ApiTraceRing::with_capacity(16);
        ring.push(
            ApiEventKind::ExecuteCommandLists,
            Some(QueueRole::Direct),
            1,
            [0xAA, 0xBB],
        );
        let telemetry = TelemetryRecorder::new();
        telemetry.inc_submits(1);
        telemetry.record_frame_time_us(1250);

        let written = write_and_verify_crash_bundle(
            &dir,
            CrashReason::Manual,
            "unit test manual bundle",
            Some("Synthetic Test Adapter".to_owned()),
            &ring,
            telemetry.snapshot(),
        )
        .expect("crash bundle write & verify must succeed");

        assert!(written.verified);
        assert_eq!(written.reason, CrashReason::Manual);
        assert!(Path::new(&written.json_path).is_file());
        assert!(Path::new(&written.summary_path).is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_traversal_crash_dir_upfront() {
        assert!(validate_crash_dir(Path::new("../evil")).is_err());
        assert!(validate_crash_dir(Path::new("/tmp/foo/../bar")).is_err());
        assert!(validate_crash_dir(Path::new("")).is_err());
    }

    #[test]
    fn renders_diag_text_with_warnings() {
        let (config, warnings) = DiagConfig::from_lookup(|k| match k {
            ENV_SYNC_EVERY_DRAW => Some("1".to_owned()),
            ENV_FORCE_MONO_PSO => Some("not_a_bool".to_owned()),
            ENV_BISECT_RANGE => Some("10..=20".to_owned()),
            _ => None,
        });
        let report = DiagInspectReport {
            any_enabled: config.is_any_enabled(),
            config,
            warnings,
        };
        assert!(report.any_enabled);
        assert_eq!(report.warnings.len(), 1);
        let text = render_diag_text(&report);
        assert!(text.contains("any_enabled=true"));
        assert!(text.contains("10..=20"));
        assert!(text.contains("Warnings (1)"));
    }
}

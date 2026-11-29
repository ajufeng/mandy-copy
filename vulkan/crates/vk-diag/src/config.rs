//! Zero-cost opt-in diagnostic environment switches and pure, panic-free parser (`DiagConfig`).
//!
//! All switches default to OFF (`DiagConfig::default()`) so steady-state runtime execution incurs
//! zero diagnostic overhead unless explicitly opted in.

use std::ops::RangeInclusive;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use vk_memory::MemoryBackingKind;

/// Forces a synchronous wait/barrier after every draw/dispatch (`bool`, default `false`).
pub const ENV_SYNC_EVERY_DRAW: &str = "LEONIDA_VK_SYNC_EVERY_DRAW";
/// Overrides capability-selected sparse memory backing strategy (`RebarHostSparse` | `DeviceLocalStaged`).
pub const ENV_FORCE_STRATEGY: &str = "LEONIDA_VK_FORCE_STRATEGY";
/// Forces monolithic pipeline compilation instead of GPL/linked libraries (`bool`, default `false`).
pub const ENV_FORCE_MONO_PSO: &str = "LEONIDA_VK_FORCE_MONO_PSO";
/// Enables SPIR-V shader dumps (`none` | `all` | comma-separated hex/dec u64 hashes).
pub const ENV_DUMP_SHADER: &str = "LEONIDA_VK_DUMP_SHADER";
/// Directory where crash/hang bundles and shader dumps are written atomically.
pub const ENV_CRASH_DIR: &str = "LEONIDA_VK_CRASH_DIR";
/// Captures a specific frame index into a versioned `FrameCapture` artifact.
pub const ENV_CAPTURE_FRAME: &str = "LEONIDA_VK_CAPTURE_FRAME";
/// Restricts executed draws/dispatches to an inclusive range (`start..=end`, `start..end`, or `single`).
pub const ENV_BISECT_RANGE: &str = "LEONIDA_VK_BISECT_RANGE";
/// Enables verbose submission logging (`bool`, default `false`).
pub const ENV_LOG_SUBMITS: &str = "LEONIDA_VK_LOG_SUBMITS";

/// Forced memory backing strategy override from [`ENV_FORCE_STRATEGY`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ForcedStrategy {
    /// Force host-visible ReBAR/APU sparse units.
    RebarHostSparse,
    /// Force device-local-only sparse units with staged ReBAR uploads.
    DeviceLocalStaged,
}

impl ForcedStrategy {
    /// Converts this override to `vk-memory`'s [`MemoryBackingKind`].
    #[inline]
    pub const fn to_memory_backing_kind(self) -> MemoryBackingKind {
        match self {
            Self::RebarHostSparse => MemoryBackingKind::RebarHostSparse,
            Self::DeviceLocalStaged => MemoryBackingKind::DeviceLocalStagedSparse,
        }
    }
}

/// Shader SPIR-V dump filter parsed from [`ENV_DUMP_SHADER`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShaderDumpFilter {
    /// Do not dump shaders (default).
    #[default]
    None,
    /// Dump every compiled shader.
    All,
    /// Dump only shaders whose 64-bit hash appears in this list.
    Hashes(Vec<u64>),
}

impl ShaderDumpFilter {
    /// Returns `true` when dumping is enabled for at least one shader.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Hashes(hashes) => !hashes.is_empty(),
        }
    }

    /// Returns `true` if `shader_hash` matches this filter.
    #[inline]
    pub fn matches(&self, shader_hash: u64) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Hashes(hashes) => hashes.contains(&shader_hash),
        }
    }
}

/// Structured non-fatal warning produced while parsing invalid diagnostic env values.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagConfigWarning {
    /// Environment variable name that produced the warning.
    pub var_name: String,
    /// Raw string value observed from the environment/lookup.
    pub raw_value: String,
    /// Human-readable explanation of why the value was rejected or partially ignored.
    pub message: String,
}

impl DiagConfigWarning {
    fn new(var_name: &str, raw_value: &str, message: impl Into<String>) -> Self {
        Self {
            var_name: var_name.to_owned(),
            raw_value: raw_value.to_owned(),
            message: message.into(),
        }
    }
}

/// Opt-in runtime diagnostic and bisection switches.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagConfig {
    /// Insert synchronization around every draw/dispatch (`LEONIDA_VK_SYNC_EVERY_DRAW`).
    pub sync_every_draw: bool,
    /// Override capability-selected sparse memory strategy (`LEONIDA_VK_FORCE_STRATEGY`).
    pub force_strategy: Option<ForcedStrategy>,
    /// Force monolithic PSO compilation (`LEONIDA_VK_FORCE_MONO_PSO`).
    pub force_mono_pso: bool,
    /// Filter for dumping compiled SPIR-V shaders (`LEONIDA_VK_DUMP_SHADER`).
    pub dump_shader: ShaderDumpFilter,
    /// Sanitized output directory for crash/hang bundles (`LEONIDA_VK_CRASH_DIR`).
    pub crash_dir: Option<PathBuf>,
    /// Specific frame index to capture into a `FrameCapture` (`LEONIDA_VK_CAPTURE_FRAME`).
    pub capture_frame: Option<u64>,
    /// Inclusive draw/dispatch bisection window (`LEONIDA_VK_BISECT_RANGE`).
    pub bisect_range: Option<RangeInclusive<u32>>,
    /// Log every queue submission (`LEONIDA_VK_LOG_SUBMITS`).
    pub log_submits: bool,
}

impl DiagConfig {
    /// Parses diagnostic switches from the process environment without panicking on invalid input.
    pub fn from_env() -> (Self, Vec<DiagConfigWarning>) {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Pure parser reading switches from a caller-provided lookup function.
    ///
    /// Never panics on malformed or hostile values; any invalid input is ignored (leaving that
    /// switch at its safe default) and recorded in the returned [`DiagConfigWarning`] list.
    pub fn from_lookup<F>(mut lookup: F) -> (Self, Vec<DiagConfigWarning>)
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default();
        let mut warnings = Vec::new();

        if let Some(raw) = lookup(ENV_SYNC_EVERY_DRAW) {
            if let Some(val) = parse_bool(&raw) {
                cfg.sync_every_draw = val;
            } else {
                warnings.push(DiagConfigWarning::new(
                    ENV_SYNC_EVERY_DRAW,
                    &raw,
                    "expected boolean (1/0/true/false/yes/no/on/off); defaulting to false",
                ));
            }
        }

        if let Some(raw) = lookup(ENV_FORCE_STRATEGY) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                match parse_strategy(trimmed) {
                    Some(strategy) => cfg.force_strategy = Some(strategy),
                    None => warnings.push(DiagConfigWarning::new(
                        ENV_FORCE_STRATEGY,
                        &raw,
                        "expected RebarHostSparse or DeviceLocalStaged; ignoring override",
                    )),
                }
            }
        }

        if let Some(raw) = lookup(ENV_FORCE_MONO_PSO) {
            if let Some(val) = parse_bool(&raw) {
                cfg.force_mono_pso = val;
            } else {
                warnings.push(DiagConfigWarning::new(
                    ENV_FORCE_MONO_PSO,
                    &raw,
                    "expected boolean (1/0/true/false/yes/no/on/off); defaulting to false",
                ));
            }
        }

        if let Some(raw) = lookup(ENV_DUMP_SHADER) {
            cfg.dump_shader = parse_shader_dump_filter(&raw, &mut warnings);
        }

        if let Some(raw) = lookup(ENV_CRASH_DIR) {
            match sanitize_crash_dir(&raw) {
                Ok(path) => cfg.crash_dir = path,
                Err(reason) => warnings.push(DiagConfigWarning::new(ENV_CRASH_DIR, &raw, reason)),
            }
        }

        if let Some(raw) = lookup(ENV_CAPTURE_FRAME) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                match parse_u64_dec_or_hex(trimmed) {
                    Some(frame) => cfg.capture_frame = Some(frame),
                    None => warnings.push(DiagConfigWarning::new(
                        ENV_CAPTURE_FRAME,
                        &raw,
                        "expected unsigned 64-bit integer frame index; ignoring",
                    )),
                }
            }
        }

        if let Some(raw) = lookup(ENV_BISECT_RANGE) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                match parse_bisect_range(trimmed) {
                    Ok(range) => cfg.bisect_range = Some(range),
                    Err(reason) => {
                        warnings.push(DiagConfigWarning::new(ENV_BISECT_RANGE, &raw, reason));
                    }
                }
            }
        }

        if let Some(raw) = lookup(ENV_LOG_SUBMITS) {
            if let Some(val) = parse_bool(&raw) {
                cfg.log_submits = val;
            } else {
                warnings.push(DiagConfigWarning::new(
                    ENV_LOG_SUBMITS,
                    &raw,
                    "expected boolean (1/0/true/false/yes/no/on/off); defaulting to false",
                ));
            }
        }

        (cfg, warnings)
    }

    /// Returns `true` if any diagnostic switch is active.
    #[inline]
    pub fn is_any_enabled(&self) -> bool {
        self.sync_every_draw
            || self.force_strategy.is_some()
            || self.force_mono_pso
            || self.dump_shader.is_enabled()
            || self.crash_dir.is_some()
            || self.capture_frame.is_some()
            || self.bisect_range.is_some()
            || self.log_submits
    }

    /// Emits all parse warnings via `tracing::warn!`.
    pub fn log_warnings(warnings: &[DiagConfigWarning]) {
        for w in warnings {
            tracing::warn!(
                var = %w.var_name,
                raw = %w.raw_value,
                "{}",
                w.message
            );
        }
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

fn parse_strategy(raw: &str) -> Option<ForcedStrategy> {
    let norm: String = raw
        .chars()
        .filter(|c| !matches!(c, '_' | '-' | ' '))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    match norm.as_str() {
        "rebar" | "rebarhostsparse" | "hostsparse" => Some(ForcedStrategy::RebarHostSparse),
        "staged" | "devicelocalstaged" | "devicelocalstagedsparse" | "devicelocal" => {
            Some(ForcedStrategy::DeviceLocalStaged)
        }
        _ => None,
    }
}

fn parse_shader_dump_filter(
    raw: &str,
    warnings: &mut Vec<DiagConfigWarning>,
) -> ShaderDumpFilter {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ShaderDumpFilter::None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "none" | "off" | "false" => return ShaderDumpFilter::None,
        "1" | "all" | "*" | "true" | "on" => return ShaderDumpFilter::All,
        _ => {}
    }

    let mut hashes = Vec::new();
    for token in trimmed.split([',', ';', ' ']) {
        let tok = token.trim();
        if tok.is_empty() {
            continue;
        }
        match parse_hash_token(tok) {
            Some(h) => {
                if !hashes.contains(&h) {
                    hashes.push(h);
                }
            }
            None => warnings.push(DiagConfigWarning::new(
                ENV_DUMP_SHADER,
                tok,
                "invalid shader hash token (expected hex 0x... or u64); skipped",
            )),
        }
    }

    if hashes.is_empty() {
        ShaderDumpFilter::None
    } else {
        ShaderDumpFilter::Hashes(hashes)
    }
}

fn parse_hash_token(tok: &str) -> Option<u64> {
    if tok.starts_with('+') || tok.starts_with('-') {
        return None;
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else if tok.bytes().any(|b| matches!(b, b'a'..=b'f' | b'A'..=b'F')) {
        if !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(tok, 16).ok()
    } else {
        if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        tok.parse::<u64>().ok()
    }
}

fn parse_u64_dec_or_hex(tok: &str) -> Option<u64> {
    if tok.starts_with('+') || tok.starts_with('-') {
        return None;
    }
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(hex, 16).ok()
    } else {
        if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        tok.parse::<u64>().ok()
    }
}

fn parse_unsigned_u32(tok: &str) -> Option<u32> {
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    tok.parse::<u32>().ok()
}

/// Validates and normalizes `LEONIDA_VK_CRASH_DIR`.
///
/// Rejects NUL/control/DEL characters, Windows UNC/verbatim/device prefixes, and `..`
/// parent-directory traversal components across both POSIX and Windows separators.
pub(crate) fn sanitize_crash_dir(raw: &str) -> Result<Option<PathBuf>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Err("crash dir contains NUL or ASCII control/DEL characters; ignored".to_owned());
    }
    if trimmed.starts_with("\\\\") || trimmed.starts_with("//") {
        return Err("crash dir must not use UNC, verbatim, or device prefixes".to_owned());
    }
    if trimmed.split(['/', '\\']).any(|seg| seg == "..") {
        return Err("crash dir must not contain '..' parent traversal components".to_owned());
    }

    let path = Path::new(trimmed);
    let mut normalized = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                return Err("crash dir must not contain '..' parent traversal components".to_owned());
            }
            Component::Prefix(prefix) => {
                use std::path::Prefix;
                match prefix.kind() {
                    Prefix::Disk(_) => normalized.push(comp),
                    _ => {
                        return Err(
                            "crash dir must not use UNC, verbatim, or device prefixes".to_owned()
                        );
                    }
                }
            }
            Component::CurDir => {}
            other => normalized.push(other),
        }
    }
    if normalized.as_os_str().is_empty() {
        return Err("crash dir normalized to empty path; ignored".to_owned());
    }
    Ok(Some(normalized))
}

fn parse_bisect_range(raw: &str) -> Result<RangeInclusive<u32>, String> {
    if let Some((a, b)) = raw.split_once("..=") {
        let a_trim = a.trim();
        let b_trim = b.trim();
        let start = parse_unsigned_u32(a_trim)
            .ok_or_else(|| format!("invalid inclusive range start '{a_trim}'"))?;
        let end = parse_unsigned_u32(b_trim)
            .ok_or_else(|| format!("invalid inclusive range end '{b_trim}'"))?;
        if start > end {
            return Err(format!("inverted inclusive bisect range {start}..={end}"));
        }
        return Ok(start..=end);
    }

    if let Some((a, b)) = raw.split_once("..") {
        let a_trim = a.trim();
        let b_trim = b.trim();
        let start = parse_unsigned_u32(a_trim)
            .ok_or_else(|| format!("invalid half-open range start '{a_trim}'"))?;
        let end_excl = parse_unsigned_u32(b_trim)
            .ok_or_else(|| format!("invalid half-open range end '{b_trim}'"))?;
        if end_excl <= start {
            return Err(format!(
                "empty or inverted half-open bisect range {start}..{end_excl}"
            ));
        }
        return Ok(start..=(end_excl - 1));
    }

    let single = parse_unsigned_u32(raw).ok_or_else(|| {
        format!("invalid bisect range '{raw}' (expected start..=end, start..end, or single)")
    })?;
    Ok(single..=single)
}

//! Pure-`std::env::args` CLI parser for `leonida-vk`.

use std::path::PathBuf;

use thiserror::Error;

/// Package version reported by `--version`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Usage text printed by `--help`.
pub const HELP_TEXT: &str = "\
leonida-vk - Leonida Rust Vulkan Runtime CLI

USAGE:
    leonida-vk [OPTIONS] <COMMAND>

OPTIONS:
    -h, --help       Print help information
    -V, --version    Print version information

COMMANDS:
    probe [--json]
        Probe Vulkan 1.3/1.4 device capabilities, memory strategy, queue plan,
        GPL/EDS3/maintenance7 support, and OS PAL features.

    warm --spirv-dir <DIR> --cache-dir <DIR> [--no-gpl] [--workers <N>] [--json]
        Compile offline SPIR-V modules & pipeline journal in parallel into
        per-pipeline atomic `.vkcache` entries.

    self-test [--crash-dir <DIR>] [--json]
        Boot VulkanRuntimeHost headless and execute a live GPU compute +
        clear/copy + timeline fence + 3-slot mailbox compose + GPU Async-Compute
        detile + Wave 5A Wayland/evdev/XAudio2 self-test, recording telemetry
        and optional verified crash-bundle output.

    run <PE_PATH> [--headless | --window] [--width <PX>] [--height <PX>]
        [--title <TITLE>] [--no-audio] [--execute] [--vfs-root <DIR>]
        [--crash-dir <DIR>] [--json]
        Parse a Windows/Xbox x64 PE32+ executable via vk-linux-loader, probe
        the host Vulkan/PAL runtime, wire Wayland/evdev/PipeWire interactive
        host backends on Linux, and (with --execute on Linux x86-64) map and
        execute the guest PE natively with vk-linux-hle and zero Wine.

    diag [--json]
        Inspect active LEONIDA_VK_* diagnostic, bisection, strategy override,
        shader dump, and crash-bundle environment switches plus parse warnings.
";

/// Parsed CLI command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    /// Print CLI usage text.
    Help,
    /// Print crate version.
    Version,
    /// Probe Vulkan adapter & OS PAL capabilities.
    Probe {
        /// Emit structured JSON instead of human-readable text.
        json: bool,
    },
    /// Offline AOT SPIR-V pipeline cache warmer.
    Warm {
        /// Directory containing compiled `.spv` files and `index.json`.
        spirv_dir: PathBuf,
        /// Directory where `.vkcache` entries and journal are persisted.
        cache_dir: PathBuf,
        /// Emit structured JSON instead of human-readable text.
        json: bool,
        /// Enable Graphics Pipeline Library (GPL) fast linking when supported.
        enable_gpl: bool,
        /// Optional parallel worker thread count override.
        workers: Option<usize>,
    },
    /// Headless live GPU self-test with diagnostics & optional crash bundle capture.
    SelfTest {
        /// Optional directory where a verified `CrashBundle` (`Manual`) is written.
        crash_dir: Option<PathBuf>,
        /// Emit structured JSON instead of human-readable text.
        json: bool,
    },
    /// Parse, validate, and optionally natively execute a PE32+ executable.
    Run {
        /// Path to the x86-64 PE32+ executable file.
        pe_path: PathBuf,
        /// Run without creating a presentation window (mutually exclusive with `--window`).
        headless: bool,
        /// Opt-in interactive Wayland presentation window (auto-falls back to headless if no
        /// compositor is reachable; mutually exclusive with `--headless`).
        window: bool,
        /// Optional window/surface width in physical pixels (`1..=16384`).
        width: Option<u32>,
        /// Optional window/surface height in physical pixels (`1..=16384`).
        height: Option<u32>,
        /// Optional interactive window title.
        title: Option<String>,
        /// Disable PipeWire audio output and force `SilentAudioSink` ring fallback.
        no_audio: bool,
        /// Map and execute the PE32+ natively on Linux x86-64 (zero Wine).
        execute: bool,
        /// Optional read-only canonicalized VFS root jail for guest file I/O.
        vfs_root: Option<PathBuf>,
        /// Optional directory for atomic `CrashBundle` capture on failure.
        crash_dir: Option<PathBuf>,
        /// Emit structured JSON instead of human-readable text.
        json: bool,
    },
    /// Print parsed `DiagConfig::from_env()` switches and warnings.
    Diag {
        /// Emit structured JSON instead of human-readable text.
        json: bool,
    },
}

/// CLI argument validation error.
#[derive(Debug, Error)]
pub enum CliError {
    /// No subcommand was provided.
    #[error("missing command (run `leonida-vk --help` for usage)")]
    MissingCommand,

    /// Unrecognized subcommand, option, or unexpected positional argument.
    #[error("unknown command or option: `{0}` (run `leonida-vk --help`)")]
    UnknownArg(String),

    /// A required flag value or positional argument was omitted or looked like another flag.
    #[error("missing required argument for `{0}`")]
    MissingValue(&'static str),

    /// A flag was specified more than once on the command line.
    #[error("duplicate option: `{0}`")]
    DuplicateFlag(&'static str),

    /// Two mutually exclusive flags were supplied together.
    #[error("conflicting options: `{0}` cannot be combined with `{1}`")]
    ConflictingFlags(&'static str, &'static str),

    /// A flag received a syntactically or semantically invalid value.
    #[error("invalid value `{value}` for `{flag}`")]
    InvalidValue {
        /// Flag name whose value was rejected.
        flag: &'static str,
        /// Offending raw value.
        value: String,
    },
}

/// Marks a boolean flag as present, returning [`CliError::DuplicateFlag`] if already set.
fn set_bool_flag(slot: &mut bool, flag: &'static str) -> Result<(), CliError> {
    if *slot {
        return Err(CliError::DuplicateFlag(flag));
    }
    *slot = true;
    Ok(())
}

/// Maximum accepted interactive surface dimension in physical pixels.
pub const MAX_WINDOW_DIMENSION: u32 = 16_384;

/// Consumes a required path argument for `flag`, rejecting empty strings, flag-like tokens
/// (starting with `-`), and duplicate occurrences of `flag`.
fn take_unique_path_value(
    slot: &mut Option<PathBuf>,
    it: &mut impl Iterator<Item = String>,
    flag: &'static str,
) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(CliError::DuplicateFlag(flag));
    }
    let v = it.next().ok_or(CliError::MissingValue(flag))?;
    if v.is_empty() || v.starts_with('-') {
        return Err(CliError::MissingValue(flag));
    }
    *slot = Some(PathBuf::from(v));
    Ok(())
}

/// Consumes a required positive pixel dimension (`1..=16384`) for `--width` or `--height`,
/// rejecting duplicates, missing values, flag-swallowing tokens, zero, and out-of-range values.
fn take_unique_dimension_value(
    slot: &mut Option<u32>,
    it: &mut impl Iterator<Item = String>,
    flag: &'static str,
) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(CliError::DuplicateFlag(flag));
    }
    let v = it.next().ok_or(CliError::MissingValue(flag))?;
    if v.is_empty()
        || v.starts_with("--")
        || (v.starts_with('-')
            && (v.len() == 1 || !v[1..].bytes().all(|b| b.is_ascii_digit())))
    {
        return Err(CliError::MissingValue(flag));
    }
    let n = v.parse::<u32>().map_err(|_| CliError::InvalidValue {
        flag,
        value: v.clone(),
    })?;
    if n == 0 || n > MAX_WINDOW_DIMENSION {
        return Err(CliError::InvalidValue { flag, value: v });
    }
    *slot = Some(n);
    Ok(())
}

/// Consumes a required window title string for `--title`, rejecting duplicates, empty strings,
/// flag-swallowing tokens (starting with `-`), and control characters.
fn take_unique_title_value(
    slot: &mut Option<String>,
    it: &mut impl Iterator<Item = String>,
    flag: &'static str,
) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(CliError::DuplicateFlag(flag));
    }
    let v = it.next().ok_or(CliError::MissingValue(flag))?;
    if v.is_empty() || v.starts_with('-') {
        return Err(CliError::MissingValue(flag));
    }
    if v.chars().any(char::is_control) {
        return Err(CliError::InvalidValue { flag, value: v });
    }
    *slot = Some(v);
    Ok(())
}

/// Parses command-line arguments (excluding `argv[0]`).
pub fn parse_args<I, S>(args: I) -> Result<CliCommand, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut it = args.into_iter().map(Into::into);
    let Some(first) = it.next() else {
        return Err(CliError::MissingCommand);
    };
    match first.as_str() {
        "-h" | "--help" | "help" => Ok(CliCommand::Help),
        "-V" | "--version" | "version" => Ok(CliCommand::Version),
        "probe" => parse_probe(&mut it),
        "diag" => parse_diag(&mut it),
        "self-test" => parse_self_test(&mut it),
        "warm" => parse_warm(&mut it),
        "run" => parse_run(&mut it),
        _ => Err(CliError::UnknownArg(first)),
    }
}

fn parse_probe(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut json = false;
    for arg in it {
        match arg.as_str() {
            "--json" => set_bool_flag(&mut json, "--json")?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            _ => return Err(CliError::UnknownArg(arg)),
        }
    }
    Ok(CliCommand::Probe { json })
}

fn parse_diag(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut json = false;
    for arg in it {
        match arg.as_str() {
            "--json" => set_bool_flag(&mut json, "--json")?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            _ => return Err(CliError::UnknownArg(arg)),
        }
    }
    Ok(CliCommand::Diag { json })
}

fn parse_self_test(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut crash_dir: Option<PathBuf> = None;
    let mut json = false;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--crash-dir" => take_unique_path_value(&mut crash_dir, it, "--crash-dir")?,
            "--json" => set_bool_flag(&mut json, "--json")?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            _ => return Err(CliError::UnknownArg(arg)),
        }
    }
    Ok(CliCommand::SelfTest { crash_dir, json })
}

fn parse_warm(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut spirv_dir: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut json = false;
    let mut no_gpl = false;
    let mut workers: Option<usize> = None;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--spirv-dir" => take_unique_path_value(&mut spirv_dir, it, "--spirv-dir")?,
            "--cache-dir" => take_unique_path_value(&mut cache_dir, it, "--cache-dir")?,
            "--workers" => {
                if workers.is_some() {
                    return Err(CliError::DuplicateFlag("--workers"));
                }
                let v = it.next().ok_or(CliError::MissingValue("--workers"))?;
                if v.is_empty() || v.starts_with("--") || v == "-h" || v == "-V" {
                    return Err(CliError::MissingValue("--workers"));
                }
                let n = v.parse::<usize>().map_err(|_| CliError::InvalidValue {
                    flag: "--workers",
                    value: v,
                })?;
                if n == 0 {
                    return Err(CliError::InvalidValue {
                        flag: "--workers",
                        value: "0".to_owned(),
                    });
                }
                workers = Some(n);
            }
            "--no-gpl" => set_bool_flag(&mut no_gpl, "--no-gpl")?,
            "--json" => set_bool_flag(&mut json, "--json")?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            _ => return Err(CliError::UnknownArg(arg)),
        }
    }
    let spirv_dir = spirv_dir.ok_or(CliError::MissingValue("--spirv-dir"))?;
    let cache_dir = cache_dir.ok_or(CliError::MissingValue("--cache-dir"))?;
    Ok(CliCommand::Warm {
        spirv_dir,
        cache_dir,
        json,
        enable_gpl: !no_gpl,
        workers,
    })
}

fn parse_run(it: &mut impl Iterator<Item = String>) -> Result<CliCommand, CliError> {
    let mut pe_path: Option<PathBuf> = None;
    let mut headless = false;
    let mut window = false;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut title: Option<String> = None;
    let mut no_audio = false;
    let mut execute = false;
    let mut vfs_root: Option<PathBuf> = None;
    let mut crash_dir: Option<PathBuf> = None;
    let mut json = false;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--headless" => set_bool_flag(&mut headless, "--headless")?,
            "--window" => set_bool_flag(&mut window, "--window")?,
            "--width" => take_unique_dimension_value(&mut width, it, "--width")?,
            "--height" => take_unique_dimension_value(&mut height, it, "--height")?,
            "--title" => take_unique_title_value(&mut title, it, "--title")?,
            "--no-audio" => set_bool_flag(&mut no_audio, "--no-audio")?,
            "--execute" => set_bool_flag(&mut execute, "--execute")?,
            "--vfs-root" => take_unique_path_value(&mut vfs_root, it, "--vfs-root")?,
            "--crash-dir" => take_unique_path_value(&mut crash_dir, it, "--crash-dir")?,
            "--json" => set_bool_flag(&mut json, "--json")?,
            "-h" | "--help" => return Ok(CliCommand::Help),
            other if other.starts_with('-') => return Err(CliError::UnknownArg(arg)),
            _ => {
                if arg.is_empty() {
                    return Err(CliError::MissingValue("<pe-path>"));
                }
                if pe_path.is_some() {
                    return Err(CliError::UnknownArg(arg));
                }
                pe_path = Some(PathBuf::from(arg));
            }
        }
    }
    if headless && window {
        return Err(CliError::ConflictingFlags("--headless", "--window"));
    }
    let pe_path = pe_path.ok_or(CliError::MissingValue("<pe-path>"))?;
    Ok(CliCommand::Run {
        pe_path,
        headless,
        window,
        width,
        height,
        title,
        no_audio,
        execute,
        vfs_root,
        crash_dir,
        json,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_subcommands() {
        assert_eq!(parse_args(["--help"]).unwrap(), CliCommand::Help);
        assert_eq!(parse_args(["--version"]).unwrap(), CliCommand::Version);
        assert_eq!(
            parse_args(["probe", "--json"]).unwrap(),
            CliCommand::Probe { json: true }
        );
        assert_eq!(
            parse_args(["diag", "--json"]).unwrap(),
            CliCommand::Diag { json: true }
        );
        assert_eq!(
            parse_args(["diag"]).unwrap(),
            CliCommand::Diag { json: false }
        );
        assert_eq!(
            parse_args(["self-test"]).unwrap(),
            CliCommand::SelfTest {
                crash_dir: None,
                json: false,
            }
        );
        assert_eq!(
            parse_args(["self-test", "--crash-dir", "/tmp/crash", "--json"]).unwrap(),
            CliCommand::SelfTest {
                crash_dir: Some(PathBuf::from("/tmp/crash")),
                json: true,
            }
        );
        assert_eq!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/spv",
                "--cache-dir",
                "/tmp/cache",
                "--no-gpl",
                "--workers",
                "4",
                "--json"
            ])
            .unwrap(),
            CliCommand::Warm {
                spirv_dir: PathBuf::from("/tmp/spv"),
                cache_dir: PathBuf::from("/tmp/cache"),
                json: true,
                enable_gpl: false,
                workers: Some(4),
            }
        );
        assert_eq!(
            parse_args([
                "run",
                "game.exe",
                "--headless",
                "--execute",
                "--vfs-root",
                "/tmp/vfs",
                "--crash-dir",
                "/tmp/crashes",
                "--json",
            ])
            .unwrap(),
            CliCommand::Run {
                pe_path: PathBuf::from("game.exe"),
                headless: true,
                window: false,
                width: None,
                height: None,
                title: None,
                no_audio: false,
                execute: true,
                vfs_root: Some(PathBuf::from("/tmp/vfs")),
                crash_dir: Some(PathBuf::from("/tmp/crashes")),
                json: true,
            }
        );
        assert_eq!(
            parse_args([
                "run",
                "game.exe",
                "--window",
                "--width",
                "1920",
                "--height",
                "1080",
                "--title",
                "Leonida Interactive",
                "--no-audio",
                "--json",
            ])
            .unwrap(),
            CliCommand::Run {
                pe_path: PathBuf::from("game.exe"),
                headless: false,
                window: true,
                width: Some(1920),
                height: Some(1080),
                title: Some("Leonida Interactive".to_owned()),
                no_audio: true,
                execute: false,
                vfs_root: None,
                crash_dir: None,
                json: true,
            }
        );
    }

    #[test]
    fn rejects_invalid_args_and_flag_swallowing() {
        assert!(parse_args::<[&str; 0], &str>([]).is_err());
        assert!(parse_args(["unknown"]).is_err());
        assert!(parse_args(["warm", "--spirv-dir", "/tmp"]).is_err());
        assert!(parse_args(["run"]).is_err());
        assert!(matches!(
            parse_args(["run", ""]),
            Err(CliError::MissingValue("<pe-path>"))
        ));
        assert!(parse_args(["diag", "--bogus"]).is_err());

        // Existing warm flag-swallowing checks.
        assert!(matches!(
            parse_args(["warm", "--spirv-dir", "/tmp/s", "--cache-dir", "--json"]),
            Err(CliError::MissingValue("--cache-dir"))
        ));
        assert!(matches!(
            parse_args(["warm", "--spirv-dir", "--cache-dir", "/tmp/c"]),
            Err(CliError::MissingValue("--spirv-dir"))
        ));
        assert!(matches!(
            parse_args(["warm", "--spirv-dir", "", "--cache-dir", "/tmp/c"]),
            Err(CliError::MissingValue("--spirv-dir"))
        ));
        assert!(matches!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/s",
                "--cache-dir",
                "/tmp/c",
                "--workers",
                "--json"
            ]),
            Err(CliError::MissingValue("--workers"))
        ));

        // New run/self-test flag-swallowing and missing-value checks.
        assert!(matches!(
            parse_args(["self-test", "--crash-dir"]),
            Err(CliError::MissingValue("--crash-dir"))
        ));
        assert!(matches!(
            parse_args(["self-test", "--crash-dir", "--json"]),
            Err(CliError::MissingValue("--crash-dir"))
        ));
        assert!(matches!(
            parse_args(["self-test", "--crash-dir", ""]),
            Err(CliError::MissingValue("--crash-dir"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--vfs-root"]),
            Err(CliError::MissingValue("--vfs-root"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--vfs-root", "--execute"]),
            Err(CliError::MissingValue("--vfs-root"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--vfs-root", ""]),
            Err(CliError::MissingValue("--vfs-root"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--crash-dir"]),
            Err(CliError::MissingValue("--crash-dir"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--crash-dir", "--json"]),
            Err(CliError::MissingValue("--crash-dir"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--crash-dir", ""]),
            Err(CliError::MissingValue("--crash-dir"))
        ));
    }

    #[test]
    fn rejects_duplicate_flags_across_all_subcommands() {
        assert!(matches!(
            parse_args(["probe", "--json", "--json"]),
            Err(CliError::DuplicateFlag("--json"))
        ));
        assert!(matches!(
            parse_args(["diag", "--json", "--json"]),
            Err(CliError::DuplicateFlag("--json"))
        ));
        assert!(matches!(
            parse_args(["self-test", "--json", "--json"]),
            Err(CliError::DuplicateFlag("--json"))
        ));
        assert!(matches!(
            parse_args(["self-test", "--crash-dir", "/tmp/a", "--crash-dir", "/tmp/b"]),
            Err(CliError::DuplicateFlag("--crash-dir"))
        ));
        assert!(matches!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/a",
                "--spirv-dir",
                "/tmp/b",
                "--cache-dir",
                "/tmp/c"
            ]),
            Err(CliError::DuplicateFlag("--spirv-dir"))
        ));
        assert!(matches!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/a",
                "--cache-dir",
                "/tmp/b",
                "--cache-dir",
                "/tmp/c"
            ]),
            Err(CliError::DuplicateFlag("--cache-dir"))
        ));
        assert!(matches!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/a",
                "--cache-dir",
                "/tmp/b",
                "--workers",
                "2",
                "--workers",
                "4"
            ]),
            Err(CliError::DuplicateFlag("--workers"))
        ));
        assert!(matches!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/a",
                "--cache-dir",
                "/tmp/b",
                "--no-gpl",
                "--no-gpl"
            ]),
            Err(CliError::DuplicateFlag("--no-gpl"))
        ));
        assert!(matches!(
            parse_args([
                "warm",
                "--spirv-dir",
                "/tmp/a",
                "--cache-dir",
                "/tmp/b",
                "--json",
                "--json"
            ]),
            Err(CliError::DuplicateFlag("--json"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--headless", "--headless"]),
            Err(CliError::DuplicateFlag("--headless"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--execute", "--execute"]),
            Err(CliError::DuplicateFlag("--execute"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--json", "--json"]),
            Err(CliError::DuplicateFlag("--json"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--vfs-root", "/tmp/a", "--vfs-root", "/tmp/b"]),
            Err(CliError::DuplicateFlag("--vfs-root"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--crash-dir", "/tmp/a", "--crash-dir", "/tmp/b"]),
            Err(CliError::DuplicateFlag("--crash-dir"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--window", "--window"]),
            Err(CliError::DuplicateFlag("--window"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--no-audio", "--no-audio"]),
            Err(CliError::DuplicateFlag("--no-audio"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--width", "800", "--width", "1280"]),
            Err(CliError::DuplicateFlag("--width"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--height", "600", "--height", "720"]),
            Err(CliError::DuplicateFlag("--height"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--title", "A", "--title", "B"]),
            Err(CliError::DuplicateFlag("--title"))
        ));
    }

    #[test]
    fn validates_interactive_run_flags_and_mutual_exclusion() {
        assert!(matches!(
            parse_args(["run", "app.exe", "--headless", "--window"]),
            Err(CliError::ConflictingFlags("--headless", "--window"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--window", "--headless"]),
            Err(CliError::ConflictingFlags("--headless", "--window"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--width"]),
            Err(CliError::MissingValue("--width"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--width", "--json"]),
            Err(CliError::MissingValue("--width"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--width", "0"]),
            Err(CliError::InvalidValue { flag: "--width", .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--width", "99999"]),
            Err(CliError::InvalidValue { flag: "--width", .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--width", "-100"]),
            Err(CliError::InvalidValue { flag: "--width", .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--height", "--no-audio"]),
            Err(CliError::MissingValue("--height"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--height", "0"]),
            Err(CliError::InvalidValue { flag: "--height", .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--title"]),
            Err(CliError::MissingValue("--title"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--title", "--json"]),
            Err(CliError::MissingValue("--title"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--title", ""]),
            Err(CliError::MissingValue("--title"))
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--title", "bad\ntitle"]),
            Err(CliError::InvalidValue { flag: "--title", .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--title", "bad\0title"]),
            Err(CliError::InvalidValue { flag: "--title", .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--height", "16384"]),
            Ok(CliCommand::Run { height: Some(16_384), .. })
        ));
        assert!(matches!(
            parse_args(["run", "app.exe", "--height", "16385"]),
            Err(CliError::InvalidValue { flag: "--height", .. })
        ));
    }
}

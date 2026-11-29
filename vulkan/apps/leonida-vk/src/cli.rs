//! Pure-`std::env::args` CLI parser and PE path validator for `leonida-vk`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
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

    self-test [--json]
        Boot VulkanRuntimeHost headless and execute a live GPU compute +
        clear/copy + timeline fence + 3-slot mailbox compose self-test.

    run <PE_PATH> [--headless] [--json]
        Validate a Windows/Xbox x64 PE executable path and report launch-host
        readiness status for Wave 3.5 loader/HLE wiring.
";

/// Parsed CLI command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliCommand {
    Help,
    Version,
    Probe {
        json: bool,
    },
    Warm {
        spirv_dir: PathBuf,
        cache_dir: PathBuf,
        json: bool,
        enable_gpl: bool,
        workers: Option<usize>,
    },
    SelfTest {
        json: bool,
    },
    Run {
        pe_path: PathBuf,
        headless: bool,
        json: bool,
    },
}

/// CLI argument or PE validation error.
#[derive(Debug, Error)]
pub enum CliError {
    #[error("missing command (run `leonida-vk --help` for usage)")]
    MissingCommand,

    #[error("unknown command or option: `{0}` (run `leonida-vk --help`)")]
    UnknownArg(String),

    #[error("missing required argument for `{0}`")]
    MissingValue(&'static str),

    #[error("invalid value `{value}` for `{flag}`")]
    InvalidValue { flag: &'static str, value: String },

    #[error("PE path validation failed for `{path}`: {detail}")]
    InvalidPe { path: String, detail: String },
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
        "probe" => {
            let mut json = false;
            for arg in it {
                match arg.as_str() {
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(CliCommand::Help),
                    _ => return Err(CliError::UnknownArg(arg)),
                }
            }
            Ok(CliCommand::Probe { json })
        }
        "self-test" => {
            let mut json = false;
            for arg in it {
                match arg.as_str() {
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(CliCommand::Help),
                    _ => return Err(CliError::UnknownArg(arg)),
                }
            }
            Ok(CliCommand::SelfTest { json })
        }
        "warm" => {
            fn take_path_value(
                it: &mut impl Iterator<Item = String>,
                flag: &'static str,
            ) -> Result<PathBuf, CliError> {
                let v = it.next().ok_or(CliError::MissingValue(flag))?;
                if v.is_empty() || v.starts_with('-') {
                    return Err(CliError::MissingValue(flag));
                }
                Ok(PathBuf::from(v))
            }
            let mut spirv_dir: Option<PathBuf> = None;
            let mut cache_dir: Option<PathBuf> = None;
            let mut json = false;
            let mut enable_gpl = true;
            let mut workers: Option<usize> = None;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--spirv-dir" => {
                        spirv_dir = Some(take_path_value(&mut it, "--spirv-dir")?);
                    }
                    "--cache-dir" => {
                        cache_dir = Some(take_path_value(&mut it, "--cache-dir")?);
                    }
                    "--workers" => {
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
                    "--no-gpl" => enable_gpl = false,
                    "--json" => json = true,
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
                enable_gpl,
                workers,
            })
        }
        "run" => {
            let mut pe_path: Option<PathBuf> = None;
            let mut headless = false;
            let mut json = false;
            for arg in it {
                match arg.as_str() {
                    "--headless" => headless = true,
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(CliCommand::Help),
                    other if other.starts_with('-') => return Err(CliError::UnknownArg(arg)),
                    _ => {
                        if pe_path.is_some() {
                            return Err(CliError::UnknownArg(arg));
                        }
                        pe_path = Some(PathBuf::from(arg));
                    }
                }
            }
            let pe_path = pe_path.ok_or(CliError::MissingValue("<pe-path>"))?;
            Ok(CliCommand::Run {
                pe_path,
                headless,
                json,
            })
        }
        _ => Err(CliError::UnknownArg(first)),
    }
}

/// Validated PE header metadata (contains only structural header fields, zero game content).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeValidationSummary {
    pub path: String,
    pub file_size_bytes: u64,
    pub pe_offset: u32,
    pub machine_hex: String,
    pub is_x86_64: bool,
    pub section_count: u16,
}

/// Validates that `path` points to a readable regular x86-64 PE/PE32+ file (`MZ` + `PE\0\0`).
pub fn validate_pe_file(path: &Path) -> Result<PeValidationSummary, CliError> {
    let path_str = path.display().to_string();
    let meta = std::fs::metadata(path).map_err(|e| CliError::InvalidPe {
        path: path_str.clone(),
        detail: e.to_string(),
    })?;
    if !meta.is_file() {
        return Err(CliError::InvalidPe {
            path: path_str,
            detail: "path is not a regular file".to_owned(),
        });
    }
    let file_size_bytes = meta.len();
    if file_size_bytes < 0x40 {
        return Err(CliError::InvalidPe {
            path: path_str,
            detail: format!("file too small ({file_size_bytes} bytes) for DOS header"),
        });
    }

    let mut f = File::open(path).map_err(|e| CliError::InvalidPe {
        path: path_str.clone(),
        detail: e.to_string(),
    })?;
    let mut dos = [0u8; 0x40];
    f.read_exact(&mut dos).map_err(|e| CliError::InvalidPe {
        path: path_str.clone(),
        detail: e.to_string(),
    })?;
    if &dos[0..2] != b"MZ" {
        return Err(CliError::InvalidPe {
            path: path_str,
            detail: "missing DOS `MZ` signature".to_owned(),
        });
    }
    let pe_offset = u32::from_le_bytes(dos[0x3C..0x40].try_into().unwrap());
    let pe_end = u64::from(pe_offset).saturating_add(24);
    if pe_end > file_size_bytes {
        return Err(CliError::InvalidPe {
            path: path_str,
            detail: format!("e_lfanew ({pe_offset:#x}) exceeds file length ({file_size_bytes})"),
        });
    }

    f.seek(SeekFrom::Start(u64::from(pe_offset)))
        .map_err(|e| CliError::InvalidPe {
            path: path_str.clone(),
            detail: e.to_string(),
        })?;
    let mut coff = [0u8; 24];
    f.read_exact(&mut coff).map_err(|e| CliError::InvalidPe {
        path: path_str.clone(),
        detail: e.to_string(),
    })?;
    if &coff[0..4] != b"PE\0\0" {
        return Err(CliError::InvalidPe {
            path: path_str,
            detail: "missing `PE\\0\\0` NT header signature".to_owned(),
        });
    }
    let machine = u16::from_le_bytes([coff[4], coff[5]]);
    let section_count = u16::from_le_bytes([coff[6], coff[7]]);
    let is_x86_64 = machine == 0x8664;
    if !is_x86_64 {
        return Err(CliError::InvalidPe {
            path: path_str,
            detail: format!("unsupported COFF machine {machine:#06x} (expected x86-64 0x8664)"),
        });
    }

    Ok(PeValidationSummary {
        path: path_str,
        file_size_bytes,
        pe_offset,
        machine_hex: format!("{machine:#06x}"),
        is_x86_64,
        section_count,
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
            parse_args(["self-test"]).unwrap(),
            CliCommand::SelfTest { json: false }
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
            parse_args(["run", "game.exe", "--headless"]).unwrap(),
            CliCommand::Run {
                pe_path: PathBuf::from("game.exe"),
                headless: true,
                json: false,
            }
        );
    }

    #[test]
    fn rejects_invalid_args() {
        assert!(parse_args::<[&str; 0], &str>([]).is_err());
        assert!(parse_args(["unknown"]).is_err());
        assert!(parse_args(["warm", "--spirv-dir", "/tmp"]).is_err());
        assert!(parse_args(["run"]).is_err());
        // Flag-swallowing and empty values must return MissingValue rather than consuming flags.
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
    }

    #[test]
    fn validates_synthetic_x64_pe_header() {
        let tmp = std::env::temp_dir().join(format!(
            "leonida_vk_unit_pe_{}.bin",
            std::process::id()
        ));
        let mut buf = vec![0u8; 0x80];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        buf[0x40..0x44].copy_from_slice(b"PE\0\0");
        buf[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes());
        buf[0x46..0x48].copy_from_slice(&3u16.to_le_bytes());
        std::fs::write(&tmp, &buf).expect("write temp synthetic PE");

        let info = validate_pe_file(&tmp).expect("synthetic x64 PE must validate");
        assert!(info.is_x86_64);
        assert_eq!(info.section_count, 3);
        assert_eq!(info.pe_offset, 0x40);
        let _ = std::fs::remove_file(&tmp);
    }
}

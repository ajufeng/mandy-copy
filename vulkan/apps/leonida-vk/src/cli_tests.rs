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
            "--unresolved-imports",
            "log-and-stub",
            "--no-sidecars",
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
            unresolved_imports: UnresolvedImportPolicy::LogAndStub,
            no_sidecars: true,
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
            "--unresolved-imports=error",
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
            unresolved_imports: UnresolvedImportPolicy::Error,
            no_sidecars: false,
            crash_dir: None,
            json: true,
        }
    );
    assert!(matches!(
        parse_args(["run", "game.exe", "--unresolved-imports=log-and-stub"]),
        Ok(CliCommand::Run {
            unresolved_imports: UnresolvedImportPolicy::LogAndStub,
            no_sidecars: false,
            ..
        })
    ));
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
    assert!(matches!(
        parse_args(["run", "app.exe", "--unresolved-imports"]),
        Err(CliError::MissingValue("--unresolved-imports"))
    ));
    assert!(matches!(
        parse_args(["run", "app.exe", "--unresolved-imports", "--json"]),
        Err(CliError::MissingValue("--unresolved-imports"))
    ));
    assert!(matches!(
        parse_args(["run", "app.exe", "--unresolved-imports="]),
        Err(CliError::MissingValue("--unresolved-imports"))
    ));
    assert!(matches!(
        parse_args(["run", "app.exe", "--unresolved-imports", "ignore"]),
        Err(CliError::InvalidValue {
            flag: "--unresolved-imports",
            ..
        })
    ));
    assert!(matches!(
        parse_args(["run", "app.exe", "--unresolved-imports=bogus"]),
        Err(CliError::InvalidValue {
            flag: "--unresolved-imports",
            ..
        })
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
        parse_args(["run", "app.exe", "--no-sidecars", "--no-sidecars"]),
        Err(CliError::DuplicateFlag("--no-sidecars"))
    ));
    assert!(matches!(
        parse_args([
            "run",
            "app.exe",
            "--unresolved-imports=error",
            "--unresolved-imports=log-and-stub"
        ]),
        Err(CliError::DuplicateFlag("--unresolved-imports"))
    ));
    assert!(matches!(
        parse_args([
            "run",
            "app.exe",
            "--unresolved-imports",
            "error",
            "--unresolved-imports"
        ]),
        Err(CliError::DuplicateFlag("--unresolved-imports"))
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

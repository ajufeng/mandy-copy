r"""d3d12\scripts\build-nvidia.ps1 names a missing Rust or Visual Studio C++ build tools (#3025, #3131).

A first start through Launcher.bat builds leonida.exe. Without Rust the window showed only PowerShell's own
CommandNotFoundException for `cargo`, in the system's language; a Rust installed after the window opened was not on
its PATH yet. Without the C++ build tools cargo stopped at its first link. The script now looks in CARGO_HOME\bin,
asks vswhere for the C++ tools, and otherwise says what is missing and how to install it. The direct launcher uses
the same lookup for the first build and when a dry run previews rebuilding with DLSS.
The game gate also uses it to reject a build that would change the executable during a measured run.

    python -I tests/test_build_nvidia_cargo.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "d3d12" / "scripts" / "build-nvidia.ps1"
PLAY = BUILD.with_name("play-nvidia.ps1")
CARGO_LOOKUP = BUILD.with_name("find-cargo.ps1")
PWSH = shutil.which("pwsh")
POWERSHELL = PWSH or shutil.which("powershell.exe")
ON_WINDOWS = os.name == "nt"
# Add-Type -OutputType ConsoleApplication is Windows PowerShell's (5.1), not pwsh's.
WINDOWS_POWERSHELL = shutil.which("powershell.exe")

# vswhere.exe stand-in: prints the Visual Studio folder given in FAKE_VS, as `-property installationPath` does.
FAKE_VSWHERE_CS = r"""
public class FakeVswhere {
    public static int Main(string[] args) {
        System.Console.WriteLine(System.Environment.GetEnvironmentVariable("FAKE_VS"));
        return 0;
    }
}
"""


def fake_cargo(cargo_home: Path) -> Path:
    """A cargo in CARGO_HOME\\bin that records its arguments and exits 3, so nothing is written under target."""
    bin_dir = cargo_home / "bin"
    bin_dir.mkdir()
    log = cargo_home / "args.txt"
    if ON_WINDOWS:
        (bin_dir / "cargo.cmd").write_text('@echo %* > "%TEST_CARGO_LOG%"\n@exit /b 3\n', encoding="ascii")
    else:
        stub = bin_dir / "cargo"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$*" > "$TEST_CARGO_LOG"\nexit 3\n', encoding="ascii")
        stub.chmod(0o755)
    return log


def cargo_env(cargo_home: Path, **extra: str) -> dict[str, str]:
    # PowerShell is invoked by absolute path. Only Windows needs a system folder for the batch stand-in.
    path = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32") if ON_WINDOWS else str(cargo_home)
    if shutil.which("cargo", path=path):
        raise unittest.SkipTest("a cargo in the system folders would run a real build")
    # Windows names are case-insensitive: drop every spelling of the names set here, so each is there once.
    settings = {"PATH": path, "CARGO_HOME": str(cargo_home), "TEST_CARGO_LOG": str(cargo_home / "args.txt"), **extra}
    replaced = {name.upper() for name in settings} | {"VCINSTALLDIR"}
    env = {k: v for k, v in os.environ.items() if k.upper() not in replaced and not k.upper().startswith("LEONIDA_")}
    env.update(settings)
    return env


def run_build(cargo_home: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(BUILD), "-NoDlss"],
        env=cargo_env(cargo_home, **extra), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=120,
    )


def stale_diag_build(runtime: Path) -> None:
    target = runtime / "target" / "diag"
    target.mkdir(parents=True)
    (target / "leonida.exe").touch()
    (target / "built-with.txt").write_text("diagnostics,mimalloc", encoding="ascii")
    lib = runtime / "nvidia-sdk" / "DLSS" / "lib" / "Windows_x86_64" / "x64"
    lib.mkdir(parents=True)
    (lib / "nvsdk_ngx_d.lib").touch()


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class BuildNvidiaCargo(unittest.TestCase):
    def test_missing_rust_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            result = run_build(Path(home), HOME=home, USERPROFILE=home)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 9009 if ON_WINDOWS else 9009 % 256, output)
        self.assertIn("cargo was not found", output)
        self.assertIn("https://rustup.rs", output)
        self.assertNotIn("CommandNotFoundException", output)

    def test_cargo_home_bin_is_used_when_path_lacks_it(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            log = fake_cargo(Path(home))
            # A Developer prompt's VCINSTALLDIR stands for the C++ tools, so only cargo is looked for here.
            result = run_build(Path(home), VCINSTALLDIR=home)
            output = result.stdout + result.stderr
            self.assertTrue(log.exists(), output)
            self.assertIn("build --locked --profile diag -p leonida", log.read_text(encoding="ascii", errors="replace"))
        self.assertNotIn("cargo was not found", output)


    def test_cargo_home_with_literal_brackets(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            home = Path(root) / "Rust [custom]"
            home.mkdir()
            log = fake_cargo(home)
            result = run_build(home, VCINSTALLDIR=root)
            self.assertTrue(log.is_file(), result.stdout + result.stderr)

    def test_falls_back_to_profile_cargo_when_custom_home_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            profile = Path(root) / "profile"
            fallback = profile / ".cargo"
            fallback.mkdir(parents=True)
            log = fake_cargo(fallback)
            empty = Path(root) / "empty-cargo-home"
            empty.mkdir()
            result = run_build(empty, VCINSTALLDIR=root, USERPROFILE=str(profile), HOME=str(profile),
                               TEST_CARGO_LOG=str(log))
            self.assertTrue(log.is_file(), result.stdout + result.stderr)


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class PlayNvidiaCargo(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        for script in (PLAY, BUILD, CARGO_LOOKUP):
            shutil.copyfile(script, scripts / script.name)
        self.title = self.root / "synthetic title.exe"
        self.title.touch()
        self.home = self.root / "cargo home"
        self.home.mkdir()
        self.log = fake_cargo(self.home)

    def play(self, switches: str) -> subprocess.CompletedProcess[str]:
        command = r"""
function Get-CimInstance([string]$ClassName) {
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
& $env:TEST_PLAY -Exe $env:TEST_TITLE -NoFrameGen -WindowsBarMB 0
""".rstrip() + " " + switches
        env = cargo_env(self.home, TEST_PLAY=str(self.root / "scripts" / PLAY.name),
                        TEST_TITLE=str(self.title), VCINSTALLDIR=str(self.root))
        return subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )

    def test_direct_first_build_uses_cargo_home(self) -> None:
        result = self.play("-NoDlss")
        output = result.stdout + result.stderr
        self.assertIn("Building the layer", output)
        self.assertTrue(self.log.is_file(), output)
        self.assertIn("build --locked --profile diag -p leonida", self.log.read_text(encoding="ascii"))

    def test_dlss_rebuild_preview_sees_cargo_home_without_building(self) -> None:
        stale_diag_build(self.root)
        result = self.play("-DryRun")
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("builds the layer again with DLSS first", output)
        self.assertNotIn("there is no cargo", output)
        self.assertFalse(self.log.exists(), output)

    @unittest.skipUnless(PWSH, "the game gate requires PowerShell 7")
    def test_game_gate_rejects_rebuild_when_cargo_is_only_in_cargo_home(self) -> None:
        repo = self.root / "gate checkout"
        runtime = repo / "d3d12"
        runtime_scripts = runtime / "scripts"
        runtime_scripts.mkdir(parents=True)
        shutil.copyfile(CARGO_LOOKUP, runtime_scripts / CARGO_LOOKUP.name)
        stale_diag_build(runtime)
        gate = repo / "scripts" / "game-gate.ps1"
        gate.parent.mkdir()
        shutil.copyfile(ROOT / "scripts" / gate.name, gate)
        shutil.copyfile(ROOT / "scripts" / "play-d3d12.ps1", gate.with_name("play-d3d12.ps1"))
        data = self.root / "gate data"
        data.mkdir()
        env = cargo_env(self.home, TEST_GATE=str(gate), TEST_DATA=str(data), TEST_PYTHON=sys.executable)
        command = r"""
$pathBefore = $env:PATH
function Get-CimInstance {
    if ($env:PATH -cne $pathBefore) { throw 'Cargo preflight changed PATH' }
    throw 'passed the build preflight'
}
& $env:TEST_GATE start -Game $env:TEST_DATA -Data $env:TEST_DATA -DataTemplate $env:TEST_DATA `
    -Name synthetic -Python $env:TEST_PYTHON
""".rstrip()
        for switches, message in (("", "build it again first"), (" -PlayArgs '-NoDlss'", "passed the build preflight")):
            with self.subTest(switches=switches):
                result = subprocess.run(
                    [PWSH, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command + switches],
                    env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                )
                output = result.stdout + result.stderr
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn(message, output)
                self.assertFalse(self.log.exists(), output)


@unittest.skipUnless(ON_WINDOWS and POWERSHELL and WINDOWS_POWERSHELL, "requires Windows PowerShell")
class BuildNvidiaBuildTools(unittest.TestCase):
    def test_missing_build_tools_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as program_files:
            log = fake_cargo(Path(home))
            # No Microsoft Visual Studio\Installer\vswhere.exe under this Program Files (x86).
            result = run_build(Path(home), **{"ProgramFiles(x86)": program_files})
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 1, output)
            self.assertIn("Build Tools", output)
            self.assertIn("Microsoft.VisualStudio.Workload.VCTools", output)
            self.assertFalse(log.exists(), "cargo ran without the C++ build tools")

    def test_build_tools_found_by_vswhere(self) -> None:
        with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as program_files:
            log = fake_cargo(Path(home))
            installer = Path(program_files) / "Microsoft Visual Studio" / "Installer"
            installer.mkdir(parents=True)
            compiled = subprocess.run(
                [WINDOWS_POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
                 "Add-Type -OutputAssembly $env:FAKE_EXE -OutputType ConsoleApplication -TypeDefinition $env:FAKE_CS"],
                env={**os.environ, "FAKE_EXE": str(installer / "vswhere.exe"), "FAKE_CS": FAKE_VSWHERE_CS},
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = run_build(Path(home), **{"ProgramFiles(x86)": program_files, "FAKE_VS": program_files})
            output = result.stdout + result.stderr
            self.assertTrue(log.exists(), output)
        self.assertNotIn("Build Tools", output)


if __name__ == "__main__":
    unittest.main()

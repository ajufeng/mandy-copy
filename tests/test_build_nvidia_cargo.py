r"""d3d12\scripts\build-nvidia.ps1 names a missing Rust or Visual Studio C++ build tools (#3025, #3131).

A first start through Launcher.bat builds leonida.exe. Without Rust the window showed only PowerShell's own
CommandNotFoundException for `cargo`, in the system's language; a Rust installed after the window opened was not on
its PATH yet. Without the C++ build tools cargo stopped at its first link. The script now looks in CARGO_HOME\bin,
asks vswhere for the C++ tools, and otherwise says what is missing and how to install it.

    python -I tests/test_build_nvidia_cargo.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "d3d12" / "scripts" / "build-nvidia.ps1"
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell.exe")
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


def system_path() -> list[str]:
    # PowerShell's own folder and the system's, not the runner's Rust.
    if ON_WINDOWS:
        return [str(Path(POWERSHELL).parent), os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")]
    return [str(Path(POWERSHELL).parent), "/usr/bin", "/bin"]


# cargo.exe stand-in: writes its arguments to the file named by FAKE_CARGO_LOG and exits 3. The script looks for
# cargo.exe (not cargo.cmd) in CARGO_HOME\bin, so a batch file would not be found.
FAKE_CARGO_CS = r"""
public class FakeCargo {
    public static int Main(string[] args) {
        System.IO.File.WriteAllText(System.Environment.GetEnvironmentVariable("FAKE_CARGO_LOG"), string.Join(" ", args));
        return 3;
    }
}
"""


def compile_exe(target: Path, source: str) -> None:
    compiled = subprocess.run(
        [WINDOWS_POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
         "Add-Type -OutputAssembly $env:FAKE_EXE -OutputType ConsoleApplication -TypeDefinition $env:FAKE_CS"],
        env={**os.environ, "FAKE_EXE": str(target), "FAKE_CS": source},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    if compiled.returncode != 0:
        raise AssertionError(compiled.stdout + compiled.stderr)


def fake_cargo(cargo_home: Path) -> Path:
    """A cargo in the bin folder of CARGO_HOME that records its arguments and exits 3, so nothing is written under target."""
    bin_dir = cargo_home / "bin"
    bin_dir.mkdir()
    log = cargo_home / "args.txt"
    if ON_WINDOWS:
        compile_exe(bin_dir / "cargo.exe", FAKE_CARGO_CS)
        os.environ["FAKE_CARGO_LOG"] = str(log)
    else:
        stub = bin_dir / "cargo"
        stub.write_text(f'#!/bin/sh\necho "$@" > "{log}"\nexit 3\n', encoding="ascii")
        stub.chmod(0o755)
    return log


def run_build(cargo_home: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    path = os.pathsep.join(system_path())
    if shutil.which("cargo", path=path):
        raise unittest.SkipTest("a cargo in the system folders would run a real build")
    # Windows names are case-insensitive: drop every spelling of the names set here, so each is there once.
    # USERPROFILE too: the script falls back to %USERPROFILE%\.cargo\bin, where a real Rust may sit.
    settings = {"PATH": path, "CARGO_HOME": str(cargo_home), "USERPROFILE": str(cargo_home), **extra}
    replaced = {name.upper() for name in settings} | {"VCINSTALLDIR"}
    env = {k: v for k, v in os.environ.items() if k.upper() not in replaced}
    env.update(settings)
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(BUILD), "-NoDlss"],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class BuildNvidiaCargo(unittest.TestCase):
    def test_missing_rust_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            result = run_build(Path(home))
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 9009, output)
        self.assertIn("Rust is probably not installed", output)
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
        self.assertNotIn("Rust is probably not installed", output)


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
            compile_exe(installer / "vswhere.exe", FAKE_VSWHERE_CS)
            result = run_build(Path(home), **{"ProgramFiles(x86)": program_files, "FAKE_VS": program_files})
            output = result.stdout + result.stderr
            self.assertTrue(log.exists(), output)
        self.assertNotIn("Build Tools", output)


if __name__ == "__main__":
    unittest.main()

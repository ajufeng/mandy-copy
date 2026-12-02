"""Tests for the Windows launchers.

    python -I tests/test_win_launchers.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_BAT = ROOT / "Build.bat"
MODS_BAT = ROOT / "Mods.bat"
NVIDIA_LAUNCHER = ROOT / "d3d12" / "scripts" / "play-nvidia.ps1"
WINDOWS_POWERSHELL = shutil.which("powershell.exe")
POWERSHELL = shutil.which("pwsh") or WINDOWS_POWERSHELL

FAKE_PY_CS = r"""
using System;
using System.IO;
using System.Text;

public class FakePython {
    public static int Main(string[] args) {
        if (args.Length >= 2 && args[0] == "-c") {
            return Environment.GetEnvironmentVariable("FAKE_PY_OLD") == "1" ? 1 : 0;
        }
        string log = Environment.GetEnvironmentVariable("FAKE_PY_LOG");
        if (!string.IsNullOrEmpty(log)) {
            File.WriteAllLines(log, args, Encoding.UTF8);
        }
        string rc = Environment.GetEnvironmentVariable("FAKE_PY_RC");
        return string.IsNullOrEmpty(rc) ? 0 : int.Parse(rc);
    }
}
"""


class WinLaunchersTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
    def test_d3d12_precompile_modes(self) -> None:
        command = r"""
$ErrorActionPreference = 'Stop'
Add-Type -OutputAssembly $env:TEST_RUNTIME -OutputType ConsoleApplication -TypeDefinition @'
using System;
public class FakeRuntime {
    public static void Main(string[] args) {
        if (args[0] == "aspect-output") return;
        string prefix = args[0] == "shaders" ? "shaders in the cache" : "pipelines known";
        Console.WriteLine(prefix + ": " + string.Join(" ", args));
    }
}
'@
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -eq 'Win32_OperatingSystem') { [pscustomobject]@{ BuildNumber = '26100' } }
}
function Start-Process {
    Write-Host 'title launch'
    [pscustomobject]@{ ExitCode = 0 }
}
$options = @{ Game = $env:TEST_GAME; Data = $env:TEST_DATA; NoDlss = $true }
$launcher = $env:TEST_LAUNCHER
& $launcher @options
& $launcher @options -PrecompileUsed
& $launcher @options -NoPrecompile -PrecompileUsed
& $launcher @options -PrecompileAll
& $launcher @options -PrecompileAll:$false
& $launcher @options -DryRun -PrecompileUsed | Where-Object { $_ -like 'LEONIDA_MENU_ARGS=*' }
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            launcher = root / "scripts" / "play-d3d12.ps1"
            nvidia = root / "d3d12" / "scripts" / NVIDIA_LAUNCHER.name
            runtime = root / "d3d12" / "target" / "diag" / "leonida.exe"
            game = root / "synthetic title"
            for folder in (launcher.parent, nvidia.parent, runtime.parent, game):
                folder.mkdir(parents=True)
            shutil.copyfile(ROOT / "scripts" / launcher.name, launcher)
            shutil.copyfile(NVIDIA_LAUNCHER, nvidia)
            (game / "game_scarlett_master.exe").touch()
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_RUNTIME=str(runtime), TEST_GAME=str(game), TEST_DATA=str(root / "data"),
                       TEST_LAUNCHER=str(launcher), LOCALAPPDATA=str(root))
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = [line.strip() for line in result.stdout.splitlines()
                 if line.strip().startswith(("shaders in the cache:", "pipelines known:", "title launch"))]
        shaders = f"shaders in the cache: shaders {game}"
        self.assertEqual(calls, [shaders, "pipelines known: warm", "title launch",
                                 shaders, "pipelines known: warm --used", "title launch",
                                 "title launch", shaders, "pipelines known: warm", "title launch",
                                 shaders, "pipelines known: warm --used", "title launch"])
        restart, = [line for line in result.stdout.splitlines() if line.startswith("LEONIDA_MENU_ARGS=")]
        self.assertIn(" -PrecompileUsed ", restart)

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_rejected_ultrawide_height_preserves_saved_f1_settings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            target = root / "target" / "diag"
            scripts.mkdir()
            target.mkdir(parents=True)
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            (target / "leonida.exe").touch()
            executable = root / "synthetic title.exe"
            executable.touch()
            menu = root / "leonida-settings.txt"
            saved = b"LEONIDA_HUD_POSITION=center\r\nLEONIDA_RENDER_SCALE=0.75\r\n"
            menu.write_bytes(saved)
            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance { [pscustomobject]@{ BuildNumber = '26100' } }
try {
    & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -SeriesX -Resolution 2160 -HudPosition off `
        -NoDlss -NoFrameGen -NoPrecompile -WindowsBarMB 0 -More @{ LEONIDA_NATIVE_ULTRAWIDE = '3440x1440' }
    throw 'Expected an invalid ultrawide render height'
} catch {
    if ($_.Exception.Message -notlike '*2160p is above it*') { throw }
    exit 0
}
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(menu.read_bytes(), saved)

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_only_a_chosen_wide_aspect_overrides_the_saved_console(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            runtime = root / "d3d12"
            game = root / "Synthetic Game"
            for directory in (scripts, runtime / "scripts", game):
                directory.mkdir(parents=True)
            launcher = scripts / "play-d3d12.ps1"
            shutil.copyfile(ROOT / "scripts" / launcher.name, launcher)
            shutil.copyfile(NVIDIA_LAUNCHER, runtime / "scripts" / NVIDIA_LAUNCHER.name)
            (game / "game_scarlett_master.exe").touch()
            (runtime / "leonida-settings.txt").write_text("LEONIDA_MENU_CONSOLE=series-s\n", encoding="utf-8")
            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance { [pscustomobject]@{ BuildNumber = '26100' } }
$options = @{
    Game = $env:TEST_GAME
    Data = $env:TEST_DATA
    AspectRatio = '21:9'
    DryRun = $true
    NoDlss = $true
    NoFrameGen = $true
    NoPrecompile = $true
}
& $env:TEST_LAUNCHER @options -Chosen none
& $env:TEST_LAUNCHER @options -Chosen AspectRatio
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_LAUNCHER=str(launcher), TEST_GAME=str(game), TEST_DATA=str(root / "data"))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
            )
            lines = result.stdout.splitlines()
            self.assertEqual([line for line in lines if line.startswith("LEONIDA_MENU_CONSOLE=")],
                             ["LEONIDA_MENU_CONSOLE=series-s", "LEONIDA_MENU_CONSOLE=series-x"])
            self.assertEqual([line for line in lines if line.startswith("LEONIDA_NATIVE_ULTRAWIDE=")],
                             ["LEONIDA_NATIVE_ULTRAWIDE=3440x1440"])

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_nvidia_menu_restart_preserves_motion_blur_switch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()

            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
$options = @{
    Exe = $env:TEST_NVIDIA_EXE
    DryRun = $true
    NoDlss = $true
    NoPrecompile = $true
    WindowsBarMB = 0
}
& $env:TEST_NVIDIA_LAUNCHER @options -MotionBlur
& $env:TEST_NVIDIA_LAUNCHER @options -MotionBlur:$false
& $env:TEST_NVIDIA_LAUNCHER @options
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env,
                check=True,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            restart_args = [line for line in result.stdout.splitlines() if line.startswith("LEONIDA_MENU_ARGS=")]
            self.assertEqual(len(restart_args), 3, result.stdout)
            self.assertRegex(restart_args[0], r"(?:^| )-MotionBlur(?: |$)")
            for args in restart_args[1:]:
                self.assertNotRegex(args, r"(?:^| )-MotionBlur(?: |$)")

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_aspect_ratio_infers_output_and_preserves_render_height_and_f1_choices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            (root / "leonida-settings.txt").write_text(
                "LEONIDA_NATIVE_ULTRAWIDE=3840x1080\nLEONIDA_HUD_POSITION=center\n", encoding="utf-8", newline="\n"
            )
            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
$options = @{
    Exe = $env:TEST_NVIDIA_EXE
    DryRun = $true
    NoDlss = $true
    NoFrameGen = $true
    WindowsBarMB = 0
    SeriesX = $true
    Resolution = '1080'
    AspectRatio = '21:9'
    HudPosition = 'OFF'
    PrecompileUsed = $true
}
& $env:TEST_NVIDIA_LAUNCHER @options
& $env:TEST_NVIDIA_LAUNCHER @options -MenuRestart
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
            )
            lines = result.stdout.splitlines()
            for key, values in {
                "LEONIDA_ASPECT_RATIO": ["21:9"],
                "LEONIDA_NATIVE_ULTRAWIDE": ["3440x1440", "3840x1080"],
                "LEONIDA_HUD_POSITION": ["off", "center"],
                "LEONIDA_RENDER_SCALE": ["0.75", "1"],
            }.items():
                self.assertEqual([line.split("=", 1)[1] for line in lines if line.startswith(key + "=")], values)
            self.assertFalse(any(line.startswith("LEONIDA_OUTPUT=") for line in lines))
            restart_args = [line for line in lines if line.startswith("LEONIDA_MENU_ARGS=")]
            self.assertEqual(len(restart_args), 2)
            for args in restart_args:
                self.assertRegex(args, r"(?:^| )-PrecompileUsed(?: |$)")
                self.assertIn("-AspectRatio '21:9'", args)
                self.assertIn("-HudPosition 'OFF'", args)

    @unittest.skipUnless(WINDOWS_POWERSHELL, "requires Windows PowerShell")
    def test_existing_runtime_without_aspect_command_can_launch_at_default_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            runtime = root / "target" / "diag" / "leonida.exe"
            runtime.parent.mkdir(parents=True)
            executable = root / "synthetic title.exe"
            executable.touch()

            command = r"""
$ErrorActionPreference = 'Stop'
Add-Type -OutputAssembly $env:TEST_RUNTIME_EXE -OutputType ConsoleApplication -TypeDefinition @'
using System;
class OldRuntime {
    public static int Main() {
        Console.Error.WriteLine("Unrecognized subcommand");
        return 2;
    }
}
'@
function Get-CimInstance { [pscustomobject]@{ BuildNumber = '26100' } }
& $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -SeriesX -DryRun -NoDlss -NoFrameGen -NoPrecompile -WindowsBarMB 0
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable), TEST_RUNTIME_EXE=str(runtime))
            result = subprocess.run(
                [WINDOWS_POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = result.stdout.splitlines()
            self.assertIn("LEONIDA_NATIVE_ULTRAWIDE=off", lines)
            self.assertFalse(any(line.startswith("LEONIDA_ASPECT_RATIO=") for line in lines))

    def test_static_quoting_and_no_pause_guards(self) -> None:
        build_txt = BUILD_BAT.read_text(encoding="utf-8")
        mods_txt = MODS_BAT.read_text(encoding="utf-8")
        for txt in (build_txt, mods_txt):
            self.assertIn('set "PY_EXE=', txt)
            self.assertIn('set "PY_EXE=%~1"', txt)
            self.assertNotIn('set PY="%~1"', txt)
            self.assertIn("LEONIDA_NO_PAUSE", txt)
        self.assertIn(":find_user_python", mods_txt)
        self.assertIn("if not defined PYTMP", build_txt)

    @unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows cmd.exe and PowerShell")
    def test_per_user_python_discovery_with_ampersand_and_exit_propagation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            (repo / "tools").mkdir(parents=True)
            shutil.copy2(BUILD_BAT, repo / "Build.bat")
            shutil.copy2(MODS_BAT, repo / "Mods.bat")
            (repo / "make_game.py").write_text("# stub\n", encoding="utf-8", newline="\n")
            (repo / "tools" / "leonida_mods.py").write_text("# stub\n", encoding="utf-8", newline="\n")

            local_app = root / "user & test"
            py_dir = local_app / "Programs" / "Python" / "Python313"
            py_dir.mkdir(parents=True)
            plain_stub = root / "fake_py.exe"

            ps_base = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
            ps_env = {**os.environ, "FAKE_PY_EXE": str(plain_stub), "FAKE_PY_CS": FAKE_PY_CS}
            ps_env["PSModulePath"] = str(Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/Modules")
            compile_cmd = (
                "$ErrorActionPreference = 'Stop'; "
                "Add-Type -OutputAssembly $env:FAKE_PY_EXE -OutputType ConsoleApplication -TypeDefinition $env:FAKE_PY_CS"
            )
            subprocess.run([*ps_base, "-Command", compile_cmd], env=ps_env, check=True, timeout=60)
            shutil.move(str(plain_stub), str(py_dir / "python.exe"))

            sys32 = str(Path(os.environ["SystemRoot"]) / "System32")
            clean_env = {
                "SystemRoot": os.environ["SystemRoot"],
                "ComSpec": os.environ.get("ComSpec", os.path.join(sys32, "cmd.exe")),
                "PATH": sys32,
                "LOCALAPPDATA": str(local_app),
                "TEMP": str(root),
                "TMP": str(root),
                "LEONIDA_NO_PAUSE": "1",
                "LEONIDA_PY_INSTALL_DRYRUN": "1",
            }

            log_build = root / "build.args"
            r_build = subprocess.run(
                ["cmd.exe", "/c", "call", str(repo / "Build.bat"), "--out", "D:\\Out Dir"],
                env={**clean_env, "FAKE_PY_LOG": str(log_build), "FAKE_PY_RC": "0"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_build.returncode, 0, r_build.stdout + r_build.stderr)
            self.assertEqual(
                log_build.read_text(encoding="utf-8-sig").splitlines(),
                ["-I", str(repo / "make_game.py"), "--out", "D:\\Out Dir"],
            )

            log_mods = root / "mods.args"
            r_mods = subprocess.run(
                ["cmd.exe", "/c", "call", str(repo / "Mods.bat"), "--check"],
                env={**clean_env, "FAKE_PY_LOG": str(log_mods), "FAKE_PY_RC": "5"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_mods.returncode, 5, r_mods.stdout + r_mods.stderr)
            self.assertEqual(
                log_mods.read_text(encoding="utf-8-sig").splitlines(),
                ["-I", str(repo / "tools" / "leonida_mods.py"), "gui", "--check"],
            )

            # Without a qualifying Python, Mods.bat exits 1 cleanly without hanging on pause.
            r_missing = subprocess.run(
                ["cmd.exe", "/c", "call", str(repo / "Mods.bat")],
                env={**clean_env, "FAKE_PY_OLD": "1"},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_missing.returncode, 1, r_missing.stdout + r_missing.stderr)
            self.assertIn("Python 3.12 or newer is needed", r_missing.stdout + r_missing.stderr)

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_dynamic_resolution_preset_forwards_explicit_motion_blur_values(self) -> None:
        preset_source = NVIDIA_LAUNCHER.with_name("play-X-1080-1440p.ps1")
        stub = r"""
param([switch]$SeriesX, [string]$Lowest, [switch]$MotionBlur)
$motionBlurArgument = if ($PSBoundParameters.ContainsKey('MotionBlur')) {
    $MotionBlur.IsPresent.ToString()
} else {
    'omitted'
}
"$($SeriesX.IsPresent) $Lowest $motionBlurArgument"
"""
        command = r"""
$ErrorActionPreference = 'Stop'
& $env:TEST_LAUNCHER_PRESET
& $env:TEST_LAUNCHER_PRESET -MotionBlur:$false
& $env:TEST_LAUNCHER_PRESET -MotionBlur
& $env:TEST_LAUNCHER_PRESET -MotionBlur:$true
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            preset = root / preset_source.name
            shutil.copyfile(preset_source, preset)
            (root / NVIDIA_LAUNCHER.name).write_text(stub, encoding="utf-8", newline="\n")
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env={**os.environ, "TEST_LAUNCHER_PRESET": str(preset)},
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ["True 1080 omitted", "True 1080 False", "True 1080 True", "True 1080 True"])

    def test_dynamic_resolution_preset_binds_motion_blur_switch(self) -> None:
        powershell = shutil.which("pwsh") or shutil.which("powershell.exe")
        if not powershell:
            self.skipTest("requires PowerShell")

        command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
function Show-Preset([string[]]$Lines) {
    $Lines -like 'LEONIDA_OUTPUT=*'
    $Lines -like 'LEONIDA_RENDER_SCALE_MIN=*'
    'PRESET_SKIPS=' + ($Lines -like 'LEONIDA_SKIP_PIPELINES=*')
}
$preset = $env:TEST_LAUNCHER_PRESET
$exe = $env:TEST_LAUNCHER_EXE
Show-Preset (& $preset -Exe $exe -NoDlss -NoPrecompile -WindowsBarMB 0 -DryRun)
Show-Preset (& $preset -Exe $exe -NoDlss -NoPrecompile -WindowsBarMB 0 -DryRun -MotionBlur:$false)
Show-Preset (& $preset -Exe $exe -NoDlss -NoPrecompile -WindowsBarMB 0 -DryRun -MotionBlur)
Show-Preset (& $preset -Exe $exe -NoDlss -NoPrecompile -WindowsBarMB 0 -DryRun -MotionBlur:$true)
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            source = ROOT / "d3d12" / "scripts"
            preset = scripts / "play-X-1080-1440p.ps1"
            shutil.copyfile(source / preset.name, preset)
            shutil.copyfile(source / "play-nvidia.ps1", scripts / "play-nvidia.ps1")
            executable = root / "synthetic title.exe"
            executable.touch()
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_LAUNCHER_PRESET=str(preset), TEST_LAUNCHER_EXE=str(executable))
            result = subprocess.run(
                [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual([line for line in lines if line.startswith("LEONIDA_OUTPUT=")],
                         ["LEONIDA_OUTPUT=2560x1440"] * 4)
        self.assertEqual([line for line in lines if line.startswith("LEONIDA_RENDER_SCALE_MIN=")],
                         ["LEONIDA_RENDER_SCALE_MIN=0.75"] * 4)
        skips = [line for line in lines if line.startswith("PRESET_SKIPS=")]
        self.assertEqual(len(skips), 4, result.stdout)
        self.assertEqual(skips[0], skips[1])
        self.assertEqual(skips[2], skips[3])
        self.assertNotEqual(skips[0], skips[2])


@unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
class RuntimeExitTests(unittest.TestCase):
    powershell = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.launcher = root / "scripts" / "play-d3d12.ps1"
        self.nvidia = root / "d3d12" / "scripts" / NVIDIA_LAUNCHER.name
        self.preset = self.nvidia.with_name("play-X-2160p.ps1")
        runtime = root / "d3d12" / "target" / "diag" / "leonida.exe"
        self.game = root / "synthetic title"
        self.title = self.game / "game_scarlett_master.exe"
        self.data = root / "data"
        for folder in (self.launcher.parent, self.nvidia.parent, runtime.parent, self.game):
            folder.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts" / self.launcher.name, self.launcher)
        shutil.copyfile(NVIDIA_LAUNCHER, self.nvidia)
        shutil.copyfile(NVIDIA_LAUNCHER.with_name(self.preset.name), self.preset)
        agility = runtime.parent / "D3D12" / "D3D12Core.dll"
        agility.parent.mkdir()
        agility.touch()
        self.title.touch()
        self.env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
        self.env.update(TEST_RUNTIME=str(runtime), LOCALAPPDATA=str(root))

    def play(self, script: Path, *args: str) -> subprocess.CompletedProcess[str]:
        script_args = ([str(self.launcher), "-Game", str(self.game), "-Data", str(self.data)] if script == self.launcher
                       else [str(script), "-Exe", str(self.title), "-NoSmoothMotion"])
        return subprocess.run(
            [*self.powershell, "-File", *script_args, "-NoDlss", "-NoFrameGen", "-NoPrecompile", *args],
            env=self.env, capture_output=True, text=True, errors="replace", timeout=30,
        )

    def test_native_status_reaches_both_launchers_with_or_without_log(self) -> None:
        compile_stub = r"""
$ErrorActionPreference = 'Stop'
Add-Type -OutputAssembly $env:TEST_RUNTIME -OutputType ConsoleApplication -TypeDefinition @'
using System;
public class FakeRuntime {
    public static int Main(string[] args) {
        Console.Error.WriteLine("synthetic runtime ran");
        return int.Parse(Environment.GetEnvironmentVariable("TEST_RUNTIME_EXIT"));
    }
}
'@
"""
        subprocess.run([*self.powershell, "-Command", compile_stub], env=self.env, check=True, timeout=60)
        for script, log, status, extra in (
            (self.launcher, False, 23, ()),
            (self.launcher, True, -1073740791, ()),  # 0xC0000409, as a signed Process.ExitCode
            (self.nvidia, False, 23, ("-MenuRestart",)),
            (self.nvidia, True, 23, ()),
            (self.launcher, True, 0, ()),
            (self.preset, False, 23, ()),
        ):
            self.env["TEST_RUNTIME_EXIT"] = str(status)
            resolution = [] if script == self.preset else ["-SeriesX", "-Resolution", "2160"]
            result = self.play(script, *resolution, *extra, *(["-Log"] if log else []))
            self.assertEqual(result.returncode, status & 0xFFFFFFFF,
                             f"{script.name} {log=} {status=} {extra=}\n{result.stdout}{result.stderr}")
            if log:
                logfile, = (Path(line.removeprefix("log: ")) for line in result.stdout.splitlines()
                            if line.startswith("log: "))
                self.assertIn("synthetic runtime ran", logfile.read_text(encoding="utf-8"))
                self.assertEqual(result.stderr, "")
            else:
                self.assertIn("synthetic runtime ran", result.stderr)

    def test_spawn_failure_returns_nonzero(self) -> None:
        Path(self.env["TEST_RUNTIME"]).write_text("not a runnable executable\n", encoding="utf-8", newline="\n")
        for script in (self.nvidia, self.launcher, self.preset):
            for logging in ([], ["-Log"]):
                with self.subTest(script=script.name, logging=logging):
                    result = self.play(script, *logging)
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertIn("Could not start the runtime", result.stderr)

    def test_explicit_height_validation_fails_without_starting_the_runtime(self) -> None:
        Path(self.env["TEST_RUNTIME"]).touch()
        for script in (self.launcher, self.nvidia):
            series_s = ["-SeriesS"] if script == self.launcher else []
            rejected = self.play(script, *series_s, "-Resolution", "2160")
            self.assertEqual(rejected.returncode, 1, f"{script.name}\n{rejected.stdout}{rejected.stderr}")
            self.assertIn("That console outputs 1080p: 2160p is above it.", rejected.stdout)
            self.assertEqual(rejected.stderr, "")
            preview = self.play(script, "-SeriesX", "-Resolution", "2160", "-DryRun")
            self.assertEqual(preview.returncode, 0, f"{script.name}\n{preview.stdout}{preview.stderr}")
            self.assertIn("LEONIDA_RENDER_SCALE=1", preview.stdout)
            self.assertEqual(preview.stderr, "")


if __name__ == "__main__":
    unittest.main()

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
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell.exe")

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
        string prefix = args[0] == "shaders" ? "shaders in the cache" : "pipelines known";
        Console.WriteLine(prefix + ": " + string.Join(" ", args));
    }
}
'@
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -eq 'Win32_OperatingSystem') { [pscustomobject]@{ BuildNumber = '26100' } }
}
function Start-Process { 'title launch' }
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
    def test_nvidia_windows_in_card_memory_by_ram_and_card(self) -> None:
        """The launcher's own title memory windows cap: on PCs of under 48 GB, unless the card has under 6 GB, or
        under 12 GB on a PC of 20 GB or more (its memory is the textures'), by the PC's RAM and the card's memory
        (both faked here, in MiB as Windows and drivers report them); a cap typed on the command line wins."""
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
    if ($ClassName -eq 'Win32_OperatingSystem') { return [pscustomobject]@{ BuildNumber = '26100' } }
    if ($ClassName -eq 'Win32_ComputerSystem') { return [pscustomobject]@{ TotalPhysicalMemory = [uint64]$env:TEST_RAM_MB * 1MB } }
    throw "Unexpected CIM query: $ClassName"
}
function Get-ChildItem {
    if ("$args" -like '*{4d36e968-e325-11ce-bfc1-08002be10318}*') {
        # One card, or with TEST_OTHER_VRAM_MB a second, larger one beside it.
        $cards = @([pscustomobject]@{ PSPath = 'fake-card' })
        if ($env:TEST_OTHER_VRAM_MB) { $cards += [pscustomobject]@{ PSPath = 'fake-other' } }
        return $cards
    }
    Microsoft.PowerShell.Management\Get-ChildItem @args
}
function Get-ItemProperty {
    param($Path, $Name)
    if ($Path -eq 'fake-card') {
        return [pscustomobject]@{ 'HardwareInformation.qwMemorySize' = [uint64]$env:TEST_VRAM_MB * 1MB; DriverDesc = 'NVIDIA GeForce RTX 5060' }
    }
    if ($Path -eq 'fake-other') {
        return [pscustomobject]@{ 'HardwareInformation.qwMemorySize' = [uint64]$env:TEST_OTHER_VRAM_MB * 1MB; DriverDesc = 'NVIDIA GeForce RTX 4080' }
    }
    Microsoft.PowerShell.Management\Get-ItemProperty @PSBoundParameters
}
$typed = @{}
if ($env:TEST_BAR) { $typed.WindowsBarMB = [int]$env:TEST_BAR }
if ($env:TEST_ADAPTER) { $typed.Adapter = $env:TEST_ADAPTER }
& $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoDlss -NoPrecompile @typed
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable))
            # (RAM MiB, VRAM MiB, typed cap, the cap set): as reported, a little under what was sold. With a second
            # card of 16 GB: (RAM, VRAM, typed cap, -Adapter, the cap set) below.
            cases = [
                (16_062, 10_240, "", "3072"),   # a 16 GB PC: its memory runs out first
                (32_606, 10_240, "", None),     # a 32 GB PC, a 10 GB card: the card's memory is the textures'
                (32_606, 8_188, "", None),
                (24_400, 10_240, "", None),     # 24 GB as reported
                (32_606, 12_284, "", "3072"),   # a 12 GB card as reported
                (32_606, 16_376, "", "3072"),
                (32_606, 4_096, "", None),      # under 6 GB: never
                (65_200, 16_376, "", None),     # 48 GB and more: never
                (32_606, 10_240, "3072", "3072"),  # typed: it wins
            ]
            two_cards = [
                (32_606, 8_188, "", "5060", None),     # the 8 GB card picked beside a 16 GB one: its own memory
                (32_606, 8_188, "", "rtx 4080", "3072"),  # the 16 GB one picked
                (32_606, 8_188, "", "nvidia", None),   # part of both names: the smaller card, which the rule protects
                (32_606, 8_188, "", "", "3072"),       # none picked: the largest, as the runtime's own pick
                (32_606, 8_188, "", "9999", "3072"),   # a name that is none of them: the largest
                (32_606, 8_188, "", "[x", "3072"),     # not a pattern: matches none, no error
                (32_606, 8_188, "", "#1", "3072"),     # the runtime's index: not mapped here, the largest
            ]
            runs = [(ram, vram, typed, "", cap, "") for ram, vram, typed, cap in cases]
            runs += [(ram, vram, typed, adapter, cap, "16376") for ram, vram, typed, adapter, cap in two_cards]
            for ram, vram, typed, adapter, cap, other in runs:
                with self.subTest(ram=ram, vram=vram, typed=typed, adapter=adapter, other=other):
                    result = subprocess.run(
                        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                        env={**env, "TEST_RAM_MB": str(ram), "TEST_VRAM_MB": str(vram), "TEST_BAR": typed,
                             "TEST_ADAPTER": adapter, "TEST_OTHER_VRAM_MB": other},
                        check=True,
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=30,
                    )
                    lines = [line for line in result.stdout.splitlines() if line.startswith("LEONIDA_WINDOWS_BAR_MB=")]
                    self.assertEqual(lines, [f"LEONIDA_WINDOWS_BAR_MB={cap}"] if cap else [], result.stdout)
                    # One line about the windows where the rule chose, none where it did not apply.
                    said = sum(
                        result.stdout.count(text)
                        for text in ("title memory windows in the card's memory", "title memory windows stay in the PC's")
                    )
                    # (Every card picked in the two-card runs has 8 GB or more.)
                    small = not other and vram < 6_144
                    self.assertEqual(said, 0 if typed or ram >= 48_000 or small else 1, result.stdout)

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


if __name__ == "__main__":
    unittest.main()

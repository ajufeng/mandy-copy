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
    def test_nvidia_menu_restart_replays_more(self) -> None:
        """SAVE AND RESTART starts the script again with LEONIDA_MENU_ARGS: the -More table (the launcher's options,
        LEONIDA_FG_WITH_RT) comes back with it, quotes included, and a value the F1 menu saved wins there."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            (root / "leonida-settings.txt").write_text("LEONIDA_FG_LIMIT_FPS=90\n", encoding="utf-8")

            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
$quoted = $env:TEST_QUOTED
$more = @{ LEONIDA_FG_WITH_RT = '1'; LEONIDA_FG_LIMIT_FPS = '60'; LEONIDA_TEST_QUOTED = $quoted }
$first = & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoDlss -NoPrecompile -WindowsBarMB 0 -More $more
$first | Where-Object { $_ -like 'LEONIDA_FG_*' } | ForEach-Object { "first $_" }
$replay = ($first | Where-Object { $_ -like 'LEONIDA_MENU_ARGS=*' }) -replace '^LEONIDA_MENU_ARGS=', ''
$again = & ([scriptblock]::Create("& '$($env:TEST_NVIDIA_LAUNCHER -replace "'", "''")' $replay -DryRun"))
$again | Where-Object { $_ -like 'LEONIDA_FG_*' } | ForEach-Object { "again $_" }
if ($again -contains "LEONIDA_TEST_QUOTED=$quoted") { 'again quoted value kept' }
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable),
                       TEST_QUOTED="it's ’ $(x) ; }")
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = [line.strip() for line in result.stdout.splitlines()]
            # The command line's -More wins over the menu at a normal start ...
            self.assertIn("first LEONIDA_FG_LIMIT_FPS=60", lines, result.stdout)
            self.assertIn("first LEONIDA_FG_WITH_RT=1", lines, result.stdout)
            # ... and on the restart the table is back, while the menu's saved value stands.
            self.assertIn("again LEONIDA_FG_WITH_RT=1", lines, result.stdout)
            self.assertIn("again LEONIDA_FG_LIMIT_FPS=90", lines, result.stdout)
            self.assertIn("again quoted value kept", lines, result.stdout + result.stderr)

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_nvidia_frame_generation_with_ray_tracing(self) -> None:
        """Frame generation with hardware ray tracing: kept (and LEONIDA_FG_WITH_RT=1 set for the runtime's guard)
        except on the Series X profile under 20 GB of video memory; -More LEONIDA_FG_WITH_RT=1 keeps it there too,
        and LEONIDA_FG_WITH_RT=0 leaves it off anywhere. The card's memory is a stubbed registry value: an integer or
        the eight little-endian bytes some drivers write, and with several adapters the largest one counts."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            streamline = root / "streamline"
            streamline.mkdir()
            (streamline / "sl.interposer.dll").touch()

            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -eq 'Win32_VideoController') { return [pscustomobject]@{ Name = 'NVIDIA GeForce RTX 4070' } }
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
# The display class key: one adapter per value of $global:vram, each an integer, a byte array, a string, or 'THROW'
# (reading it throws, a terminating error); $global:listError makes the listing report an error (not terminating) before the adapters.
function Get-ChildItem {
    [CmdletBinding()]
    param([Parameter(Position = 0)]$Path, [Parameter(ValueFromRemainingArguments = $true)]$Rest)
    if ("$Path" -like 'HKLM:*{4d36e968*') {
        if ($global:listError) { Write-Error 'Requested registry access is not allowed.' }
        return @(for ($i = 0; $i -lt @($global:vram).Count; $i++) { [pscustomobject]@{ PSPath = "stub$i" } })
    }
    Microsoft.PowerShell.Management\Get-ChildItem -Path $Path @Rest
}
function Get-ItemProperty {
    [CmdletBinding()]
    param([Parameter(Position = 0)]$Path, [string]$Name, [Parameter(ValueFromRemainingArguments = $true)]$Rest)
    if ("$Path" -like 'stub*') {
        $value = @($global:vram)[[int]("$Path".Substring(4))]
        if ($value -is [string] -and $value -eq 'THROW') { throw [System.Security.SecurityException]::new('Requested registry access is not allowed.') }
        return [pscustomobject]@{ 'HardwareInformation.qwMemorySize' = $value }
    }
    Microsoft.PowerShell.Management\Get-ItemProperty -Path $Path -Name $Name @Rest
}
function Bytes([uint64]$memory, [int]$length = 8) {
    $all = [BitConverter]::GetBytes($memory) + [byte[]]::new(8)
    ,[byte[]]$all[0..($length - 1)]
}
$options = @{
    Exe = $env:TEST_NVIDIA_EXE
    DryRun = $true
    NoPrecompile = $true
    WindowsBarMB = 0
    HardwareRT = $true
    FrameGen = 2
    StreamlineDir = $env:TEST_STREAMLINE
}
function Show-Case([string]$name, $memory, [hashtable]$extra) {
    # A byte array is one adapter's value: kept whole, not one adapter per byte.
    if ($memory -is [byte[]]) { $global:vram = @(,$memory) } else { $global:vram = $memory }
    $lines = & $env:TEST_NVIDIA_LAUNCHER @options @extra
    $fg = ($lines | Where-Object { $_ -like 'LEONIDA_FRAME_GEN=*' }) -replace '^LEONIDA_FRAME_GEN=', ''
    $rt = ($lines | Where-Object { $_ -like 'LEONIDA_FG_WITH_RT=*' }) -replace '^LEONIDA_FG_WITH_RT=', ''
    "CASE $name fg=$fg with_rt=$rt"
}
Show-Case 'S-8' 8GB @{}
Show-Case 'X-8' 8GB @{ SeriesX = $true }
Show-Case 'X-16' 16GB @{ SeriesX = $true }
Show-Case 'X-24' 24GB @{ SeriesX = $true }
Show-Case 'X-8-unlocked' 8GB @{ SeriesX = $true; More = @{ LEONIDA_FG_WITH_RT = '1' } }
Show-Case 'S-8-off' 8GB @{ More = @{ LEONIDA_FG_WITH_RT = '0' } }
Show-Case 'X-unknown' 0 @{ SeriesX = $true }
# The value as eight bytes (REG_BINARY), alone and after an integer one.
Show-Case 'X-8-bytes' (Bytes 8GB) @{ SeriesX = $true }
Show-Case 'X-24-bytes' (Bytes 24GB) @{ SeriesX = $true }
Show-Case 'X-8-int-24-bytes' @([uint64]8GB, (Bytes 24GB)) @{ SeriesX = $true }
Show-Case 'X-24-bytes-8-int' @((Bytes 24GB), [uint64]8GB) @{ SeriesX = $true }
# Not a size: a shorter or longer array, a string (the launcher's card_memory says the same).
Show-Case 'X-8-short-bytes' (Bytes 8GB 5) @{ SeriesX = $true }
Show-Case 'X-8-long-bytes' (Bytes 8GB 9) @{ SeriesX = $true }
Show-Case 'X-8-string' ('' + 8GB) @{ SeriesX = $true }
Show-Case 'X-8-int-24-short' @([uint64]8GB, (Bytes 24GB 5)) @{ SeriesX = $true }
Show-Case 'X-8-int-24-long' @([uint64]8GB, (Bytes 24GB 9)) @{ SeriesX = $true }
# An adapter that cannot be read, and a listing that reports an error: the adapters after them still count.
Show-Case 'X-throw-8' @('THROW', [uint64]8GB) @{ SeriesX = $true }
$global:listError = $true
Show-Case 'X-list-error-8' ([uint64]8GB) @{ SeriesX = $true }
$global:listError = $false
# No -FrameGen: the automatic 2x of RTX 40/50 (with -Lowest) never comes with ray tracing, and does without it.
$options.Remove('FrameGen')
Show-Case 'S-auto-hwrt' 8GB @{ Lowest = '1080' }
$options.Remove('HardwareRT')
Show-Case 'S-auto-rt' 8GB @{ Lowest = '1080'; RayTracing = $true }
Show-Case 'S-auto-none' 8GB @{ Lowest = '1080' }
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable),
                       TEST_STREAMLINE=str(streamline))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            cases = dict(line.split(" ", 2)[1:] for line in result.stdout.splitlines() if line.startswith("CASE "))
            self.assertEqual(cases, {
                "S-8": "fg=2 with_rt=1",            # Series S: kept, the runtime's guard told
                "X-8": "fg= with_rt=",              # Series X under 20 GB: left off
                "X-16": "fg= with_rt=",             # 16 GB too (it passed its budget after about 5 minutes)
                "X-24": "fg=2 with_rt=1",           # Series X with 20 GB or more: kept
                "X-8-unlocked": "fg=2 with_rt=1",   # -More LEONIDA_FG_WITH_RT=1 keeps it under 20 GB
                "S-8-off": "fg= with_rt=0",         # LEONIDA_FG_WITH_RT=0 leaves it off
                "X-unknown": "fg=2 with_rt=1",      # memory unknown (0): not held back
                "X-8-bytes": "fg= with_rt=",        # eight bytes are read as the size: 8 GB, left off
                "X-24-bytes": "fg=2 with_rt=1",     # 24 GB as bytes: kept
                "X-8-int-24-bytes": "fg=2 with_rt=1",   # the largest adapter counts, whatever its value's type
                "X-24-bytes-8-int": "fg=2 with_rt=1",
                "X-8-short-bytes": "fg=2 with_rt=1",    # no size read: memory unknown, not held back
                "X-8-long-bytes": "fg=2 with_rt=1",
                "X-8-string": "fg=2 with_rt=1",
                "X-8-int-24-short": "fg= with_rt=",     # the 8 GB integer is the only size: left off
                "X-8-int-24-long": "fg= with_rt=",
                "X-throw-8": "fg= with_rt=",            # the adapter after the unreadable one counts: 8 GB, off
                "X-list-error-8": "fg= with_rt=",       # the listing's error does not stop the walk: 8 GB, off
                "S-auto-hwrt": "fg= with_rt=",      # ray tracing on: no automatic frame generation
                "S-auto-rt": "fg= with_rt=",        # the same with software ray tracing
                "S-auto-none": "fg=2 with_rt=",     # without ray tracing the automatic 2x stays
            }, result.stdout + result.stderr)

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_card_mask_leaves_the_menus_nvidia_values_out_and_in_the_file(self) -> None:
        """Without an NVIDIA card the launcher passes -CardMask NoDlss,NoFrameGen,SmoothMotion (card_mask; play-d3d12.ps1
        hands SmoothMotion over as NoSmoothMotion): this start runs without the F1 menu's saved DLSS, DLSS frame
        generation and Smooth Motion, and keeps its FSR frame generation; the menu file keeps all of them, also after a
        real start (not a dry run), for a later start on an NVIDIA card (review of #3272). Without the mask the menu's
        win. With -Adapter naming the AMD card of an AMD + RTX 4070 PC, no automatic DLSS frame generation; naming the
        RTX 4070, the automatic 2x stays."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            diag = root / "target" / "diag"
            diag.mkdir(parents=True)
            (diag / "leonida.exe").touch()
            (diag / "built-with.txt").write_text("diagnostics\n", encoding="utf-8")
            streamline = root / "streamline"
            streamline.mkdir()
            (streamline / "sl.interposer.dll").touch()
            fidelityfx = root / "amd-sdk" / "FidelityFX" / "bin"
            fidelityfx.mkdir(parents=True)
            for dll in ("amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll"):
                (fidelityfx / dll).touch()
            command = r"""
$ErrorActionPreference = 'Stop'
$global:cards = @('AMD Radeon RX 9070')
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -eq 'Win32_VideoController') { return @($global:cards | ForEach-Object { [pscustomobject]@{ Name = $_ } }) }
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
function Start-Process { [pscustomobject]@{ ExitCode = 0; Id = 1; HasExited = $true } }
$menuFile = Join-Path $env:TEST_ROOT 'leonida-settings.txt'
function Show-Case([string]$name, [string]$menu, [string[]]$mask) {
    Set-Content -LiteralPath $menuFile -Value $menu -Encoding ascii
    $lines = & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoDlss -NoSmoothMotion -NoPrecompile `
        -WindowsBarMB 0 -StreamlineDir $env:TEST_STREAMLINE -Typed @() -CardMask $mask
    foreach ($key in 'LEONIDA_UPSCALE', 'LEONIDA_FRAME_GEN', 'LEONIDA_MENU_SMOOTH_MOTION', 'LEONIDA_FSR_FRAMEGEN') {
        $v = ($lines | Where-Object { $_ -like "$key=*" }) -replace "^$key=", ''
        "CASE $name $key=$v"
    }
}
$nvidiaMenu = "LEONIDA_UPSCALE=dlss`r`nLEONIDA_FRAME_GEN=2`r`nLEONIDA_MENU_SMOOTH_MOTION=1"
$mask = @('NoDlss', 'NoFrameGen', 'NoSmoothMotion')
Show-Case 'menu-wins' $nvidiaMenu @()
Show-Case 'card' $nvidiaMenu $mask
Show-Case 'card-fsr' "LEONIDA_FSR_FRAMEGEN=1`r`nLEONIDA_MENU_SMOOTH_MOTION=1" $mask
# SAVE AND RESTART: the menu starts the script again with LEONIDA_MENU_ARGS, which carries -CardMask, so the menu's
# saved DLSS frame generation stays masked on the second start too.
Set-Content -LiteralPath $menuFile -Value $nvidiaMenu -Encoding ascii
$first = & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoDlss -NoSmoothMotion -NoPrecompile `
    -WindowsBarMB 0 -StreamlineDir $env:TEST_STREAMLINE -Typed @() -CardMask $mask
$replay = ($first | Where-Object { $_ -like 'LEONIDA_MENU_ARGS=*' }) -replace '^LEONIDA_MENU_ARGS=', ''
"REPLAY-MASK $([bool]($replay -match '-CardMask '))"
$second = & ([scriptblock]::Create("& '$($env:TEST_NVIDIA_LAUNCHER -replace "'", "''")' $replay -DryRun"))
"CASE restart LEONIDA_FRAME_GEN=$(($second | Where-Object { $_ -like 'LEONIDA_FRAME_GEN=*' }) -replace '^LEONIDA_FRAME_GEN=', '')"
"CASE restart LEONIDA_UPSCALE=$(($second | Where-Object { $_ -like 'LEONIDA_UPSCALE=*' }) -replace '^LEONIDA_UPSCALE=', '')"
# A real start (no -DryRun), the title's launch stubbed: the menu file keeps the masked values.
Set-Content -LiteralPath $menuFile -Value "$nvidiaMenu`r`nLEONIDA_FSR_FRAMEGEN=1" -Encoding ascii
try {
    & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -NoDlss -NoSmoothMotion -NoPrecompile -WindowsBarMB 0 `
        -StreamlineDir $env:TEST_STREAMLINE -Typed @() -CardMask $mask *> $null
} catch { "START $($_.Exception.Message)" }
foreach ($line in (Get-Content -LiteralPath $menuFile)) { if ($line -like 'LEONIDA_*') { "FILE $line" } }
# Use a fixed aspect so the card-selection cases never invoke the placeholder runtime.
$global:cards = @('AMD Radeon RX 7800 XT', 'NVIDIA GeForce RTX 4070')
Remove-Item -LiteralPath $menuFile
foreach ($case in @(@('mixed-amd', 'AMD Radeon RX 7800 XT'), @('mixed-rtx', 'RTX 4070'), @('mixed-none', ''))) {
    $extra = @{}; if ($case[1]) { $extra.Adapter = $case[1] }
    $lines = & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoPrecompile -WindowsBarMB 0 -SeriesX `
        -Lowest 1080 -AspectRatio 16:9 -StreamlineDir $env:TEST_STREAMLINE -Typed @() @extra
    "CASE $($case[0]) LEONIDA_FRAME_GEN=$(($lines | Where-Object { $_ -like 'LEONIDA_FRAME_GEN=*' }) -replace '^LEONIDA_FRAME_GEN=', '')"
}
$lines = & $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoPrecompile -WindowsBarMB 0 -SeriesX `
    -Lowest 1080 -AspectRatio 16:9 -StreamlineDir $env:TEST_STREAMLINE -Typed @() -CardMask $mask
"CASE mixed-mask LEONIDA_FRAME_GEN=$(($lines | Where-Object { $_ -like 'LEONIDA_FRAME_GEN=*' }) -replace '^LEONIDA_FRAME_GEN=', '')"
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable), TEST_ROOT=str(root),
                       TEST_STREAMLINE=str(streamline))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            got = {line.split(" ", 2)[1] + " " + line.split(" ", 2)[2] for line in result.stdout.splitlines()
                   if line.startswith("CASE ")}
            files = [line[5:] for line in result.stdout.splitlines() if line.startswith("FILE ")]
            # The menu's saved frame generation wins without the mask ...
            self.assertIn("menu-wins LEONIDA_FRAME_GEN=2", got, result.stdout)
            # ... with it this start runs without them, the menu's FSR frame generation kept ...
            for line in ("card LEONIDA_UPSCALE=stretch", "card LEONIDA_FRAME_GEN=", "card LEONIDA_MENU_SMOOTH_MOTION=0",
                         "card-fsr LEONIDA_FSR_FRAMEGEN=1", "card-fsr LEONIDA_MENU_SMOOTH_MOTION=0"):
                self.assertIn(line, got, result.stdout + result.stderr)
            # ... a SAVE AND RESTART keeps the mask (review of #3272) ...
            self.assertIn("REPLAY-MASK True", result.stdout, result.stdout + result.stderr)
            for line in ("restart LEONIDA_FRAME_GEN=", "restart LEONIDA_UPSCALE=stretch"):
                self.assertIn(line, got, result.stdout + result.stderr)
            # ... and a real start leaves every one of them in the menu file.
            for line in ("LEONIDA_UPSCALE=dlss", "LEONIDA_FRAME_GEN=2", "LEONIDA_MENU_SMOOTH_MOTION=1",
                         "LEONIDA_FSR_FRAMEGEN=1"):
                self.assertIn(line, files, result.stdout + result.stderr)
            # Mixed PC: the chosen card decides the automatic DLSS frame generation; the mask keeps it off too.
            for line in ("mixed-amd LEONIDA_FRAME_GEN=", "mixed-rtx LEONIDA_FRAME_GEN=2", "mixed-none LEONIDA_FRAME_GEN=2",
                         "mixed-mask LEONIDA_FRAME_GEN="):
                self.assertIn(line, got, result.stdout + result.stderr)
            # The launcher's names are the script's: each maps (play-d3d12.ps1) to a $switchSettings entry, and
            # play-d3d12.ps1 hands -CardMask over.
            import sys
            sys.path.insert(0, str(ROOT / "tools"))
            import leonida_launcher
            script = NVIDIA_LAUNCHER.read_text(encoding="utf-8")
            for name in leonida_launcher.CARD_MASK:
                typed = {"SmoothMotion": "NoSmoothMotion"}.get(name, name)
                self.assertRegex(script, rf"(?m)^\s+{typed} = 'LEONIDA_", name)
            wrapper = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
            self.assertIn("$launch.CardMask", wrapper)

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

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_menu_restart_prefers_saved_aspect_to_advanced_legacy_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            (root / "leonida-settings.txt").write_text(
                "LEONIDA_ASPECT_RATIO=16:9\nLEONIDA_HUD_POSITION=center\n", encoding="utf-8", newline="\n"
            )
            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance { [pscustomobject]@{ BuildNumber = '26100' } }
$more = @{ LEONIDA_NATIVE_ULTRAWIDE = '3840x1080'; LEONIDA_HUD_POSITION = 'off' }
& $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -SeriesX -DryRun -NoDlss -NoFrameGen -NoPrecompile `
    -WindowsBarMB 0 -More $more -MenuRestart
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env, check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=30,
            )
            lines = result.stdout.splitlines()
            self.assertEqual([line for line in lines if line.startswith("LEONIDA_NATIVE_ULTRAWIDE=")],
                             ["LEONIDA_NATIVE_ULTRAWIDE=off"])
            self.assertEqual([line for line in lines if line.startswith("LEONIDA_HUD_POSITION=")],
                             ["LEONIDA_HUD_POSITION=center"])

    @unittest.skipUnless(POWERSHELL, "requires PowerShell")
    def test_nvidia_menu_restart_preserves_pc_glyphs_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            glyphs = root / "Bob's prompts"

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
& $env:TEST_NVIDIA_LAUNCHER @options -PcGlyphs $env:TEST_GLYPHS
& $env:TEST_NVIDIA_LAUNCHER @options
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable), TEST_GLYPHS=str(glyphs))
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
            self.assertEqual(len(restart_args), 2, result.stdout)
            quoted = str(glyphs).replace("'", "''")
            self.assertIn(f" -PcGlyphs '{quoted}' ", restart_args[0])
            self.assertNotIn("-PcGlyphs", restart_args[1])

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
    def test_nvidia_relative_folders_are_made_whole_from_the_callers_folder(self) -> None:
        # The runtime and the F1 menu's restart run from the launcher's root, not from where the start was typed.
        with tempfile.TemporaryDirectory() as td:
            # The long name: a TEMP given in 8.3 form (RUNNER~1 on the CI) is what PowerShell's location spells out.
            root = Path(os.path.realpath(td))
            scripts = root / "scripts"
            scripts.mkdir()
            launcher = scripts / NVIDIA_LAUNCHER.name
            shutil.copyfile(NVIDIA_LAUNCHER, launcher)
            executable = root / "synthetic title.exe"
            executable.touch()
            caller = root / "caller's folder"
            caller.mkdir()

            command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance {
    param([string]$ClassName)
    if ($ClassName -ne 'Win32_OperatingSystem') { throw "Unexpected CIM query: $ClassName" }
    [pscustomobject]@{ BuildNumber = '26100' }
}
Set-Location -LiteralPath $env:TEST_CALLER
& $env:TEST_NVIDIA_LAUNCHER -Exe $env:TEST_NVIDIA_EXE -DryRun -NoDlss -NoPrecompile -WindowsBarMB 0 `
    -DlssDir 'sdk\dlss' -StreamlineDir 'sdk\streamline' -FidelityFxDir 'sdk\fidelityfx'
"""
            env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LEONIDA_")}
            env.update(TEST_NVIDIA_LAUNCHER=str(launcher), TEST_NVIDIA_EXE=str(executable), TEST_CALLER=str(caller))
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env=env,
                check=True,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            said = dict(line.split("=", 1) for line in result.stdout.splitlines() if line.startswith("LEONIDA_"))
            dlss, streamline, fidelityfx = (str(caller / "sdk" / name) for name in ("dlss", "streamline", "fidelityfx"))
            self.assertEqual(said.get("LEONIDA_DLSS_DIR"), dlss, result.stdout)
            self.assertEqual(said.get("LEONIDA_STREAMLINE_DIR"), streamline, result.stdout)
            restart = said["LEONIDA_MENU_ARGS"]
            for switch, path in (("DlssDir", dlss), ("StreamlineDir", streamline), ("FidelityFxDir", fidelityfx)):
                self.assertIn(f" -{switch} '{path.replace(chr(39), chr(39) * 2)}' ", restart)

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

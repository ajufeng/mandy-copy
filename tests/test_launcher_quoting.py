"""Values the launchers write into PowerShell for a later start keep every quote PowerShell reads as a single quote
(LAUNCHER-SINGLE-QUOTE-ESCAPE).

PowerShell takes the typographic quotes U+2018, U+2019, U+201A and U+201B for single quotes too, so doubling only the
ASCII one ends a value like `Bob's` (typed with U+2019) early. Two places write such text:

- d3d12/scripts/play-nvidia.ps1 builds the F1 menu's SAVE AND RESTART command line (LEONIDA_MENU_ARGS), which the
  runtime later hands to `powershell -Command`. A -DryRun start prints it; the test hands it to a stub script that
  reports what it was given.
- scripts/game-gate.ps1 writes launch.ps1, how a gate run started the game, with the repository, play-script, game
  and data folders and the -More values. Its block is run alone with folders and values made by the test, and the
  file it writes is parsed and its strings read back.

    python -I tests/test_launcher_quoting.py

Windows PowerShell only (the launchers are Windows scripts); synthetic folders, no game files.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NVIDIA = ROOT / "d3d12" / "scripts" / "play-nvidia.ps1"
GATE = ROOT / "scripts" / "game-gate.ps1"
POWERSHELL = shutil.which("powershell.exe")
# Every quote PowerShell reads as a single quote, in one name.
QUOTES = "Bob's \u2018one\u2019 \u201atwo\u201b"


def powershell(command: str, env: dict) -> subprocess.CompletedProcess:
    # Windows PowerShell writes in the console's code page, which has no typographic quotes: UTF-8 here.
    command = "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n" + command
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=60,
    )


def clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LEONIDA_")}
    env.update(extra)
    return env


@unittest.skipUnless(os.name == "nt" and POWERSHELL, "Windows PowerShell launchers")
class LauncherQuotingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(os.path.realpath(tmp.name))

    def test_the_menu_restart_hands_back_every_quote(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        launcher = scripts / NVIDIA.name
        shutil.copyfile(NVIDIA, launcher)
        exe = self.root / f"{QUOTES} title.exe"
        exe.touch()
        glyphs = self.root / f"{QUOTES} prompts"
        # Stands where the restart starts play-nvidia.ps1 again: it says what each switch reached.
        stub = self.root / "stub.ps1"
        stub.write_text("param([string]$Exe, [string]$PcGlyphs, [string]$Build, [switch]$NoDlss,\n"
                        "      [switch]$NoPrecompile, [uint32]$WindowsBarMB, [switch]$MenuRestart)\n"
                        "[pscustomobject]@{ Exe = $Exe; PcGlyphs = $PcGlyphs; MenuRestart = [bool]$MenuRestart } |"
                        " ConvertTo-Json -Compress\n", encoding="utf-8-sig")
        command = r"""
$ErrorActionPreference = 'Stop'
function Get-CimInstance { [pscustomobject]@{ BuildNumber = '26100' } }
$line = & $env:TEST_LAUNCHER -Exe $env:TEST_EXE -DryRun -NoDlss -NoPrecompile -WindowsBarMB 0 `
    -PcGlyphs $env:TEST_GLYPHS | Where-Object { $_ -like 'LEONIDA_MENU_ARGS=*' }
$restart = $line.Substring('LEONIDA_MENU_ARGS='.Length)
# As host/menu.rs restart() does: the arguments go behind the script, through -Command.
Invoke-Expression "& `$env:TEST_STUB $restart"
"""
        res = powershell(command, clean_env(TEST_LAUNCHER=str(launcher), TEST_EXE=str(exe), TEST_GLYPHS=str(glyphs),
                                            TEST_STUB=str(stub)))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        got = json.loads(res.stdout.strip().splitlines()[-1])
        self.assertEqual(got, {"Exe": str(exe), "PcGlyphs": str(glyphs), "MenuRestart": True})

    def test_the_gate_writes_a_launch_script_that_reads_back_every_value(self):
        text = GATE.read_text(encoding="utf-8-sig")
        # From the -More values to the memory stop: the lines that write launch.ps1, in this version and the last.
        block = text[text.index("foreach ($s in ($More -split"):text.index("# The memory stop's limits")]
        folders = {name: self.root / f"{QUOTES} {name}" for name in ("repo", "game", "data", "run")}
        for folder in folders.values():
            folder.mkdir()
        play = folders["repo"] / "scripts" / "play-d3d12.ps1"
        driver = self.root / "driver.ps1"
        driver.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            "$repo = $env:TEST_REPO; $play = $env:TEST_PLAY; $Game = $env:TEST_GAME; $Data = $env:TEST_DATA\n"
            "$RunDir = $env:TEST_RUN; $PlayArgs = '-NoDlss'; $More = ''\n"
            "$settings = [ordered]@{ LEONIDA_DATA_DIR = $env:TEST_DATA; LEONIDA_NOTE = $env:TEST_NOTE }\n"
            + block + "\n"
            # Parse what was written: no errors, and its quoted strings are the values given.
            "$errors = $null\n"
            "$ast = [System.Management.Automation.Language.Parser]::ParseFile($launch, [ref]$null, [ref]$errors)\n"
            "$strings = $ast.FindAll({ $args[0] -is [System.Management.Automation.Language.StringConstantExpressionAst]"
            " -and $args[0].StringConstantType -eq 'SingleQuoted' }, $true) | ForEach-Object { $_.Value }\n"
            "[pscustomobject]@{ errors = @($errors | ForEach-Object { $_.Message }); strings = @($strings) } |"
            " ConvertTo-Json -Compress\n",
            encoding="utf-8-sig",
        )
        note = f"a {QUOTES} value"
        res = powershell("& $env:TEST_DRIVER", clean_env(TEST_DRIVER=str(driver), TEST_REPO=str(folders["repo"]),
                                                          TEST_PLAY=str(play),
                                                     TEST_GAME=str(folders["game"]), TEST_DATA=str(folders["data"]),
                                                     TEST_RUN=str(folders["run"]), TEST_NOTE=note))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        got = json.loads(res.stdout.strip().splitlines()[-1])
        self.assertEqual(got["errors"], [])
        for value in (str(folders["repo"]), str(play), str(folders["game"]), str(folders["data"]), note):
            self.assertIn(value, got["strings"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

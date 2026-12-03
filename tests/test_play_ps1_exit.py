"""The Vulkan launcher returns the runtime's exit status to its caller."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


PLAY = Path(__file__).resolve().parents[1] / "scripts" / "play.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")

DRIVER = r"""
param([string]$Play, [string]$Root, [int]$RuntimeExit)
$global:LASTEXITCODE = 0
function Start-Process {
    $fixture = [pscustomobject]@{ ExitCode = $RuntimeExit }
    Add-Member -InputObject $fixture -MemberType ScriptMethod -Name WaitForExit -Value {} -PassThru
}
& $Play -Game (Join-Path $Root 'game') -Work (Join-Path $Root 'work') -Build (Join-Path $Root 'build')
exit $LASTEXITCODE
"""


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class PlayExitTests(unittest.TestCase):
    def test_play_returns_the_runtime_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in ("game", "build", "work/shaders/spirv"):
                (root / relative).mkdir(parents=True)
            (root / "game/game_scarlett_master.exe").touch()
            (root / "build/gta6rt.exe").touch()
            (root / "work/shaders/spirv/index.json").write_text("{}", encoding="ascii")
            driver = root / "driver.ps1"
            driver.write_text(DRIVER, encoding="ascii")

            for status in (0, 7):
                result = subprocess.run(
                    [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(driver),
                     str(PLAY), str(root), str(status)],
                    capture_output=True, encoding="utf-8", errors="replace", timeout=30,
                )
                output = result.stdout + result.stderr
                self.assertIn(f"exit code 0x{status:08X}", output)
                self.assertEqual(result.returncode, status, output)


if __name__ == "__main__":
    unittest.main()

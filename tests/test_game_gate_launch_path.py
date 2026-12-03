"""scripts/game-gate.ps1 starts launch.ps1 from a run folder with a space in its path (GAME-GATE-LAUNCH-PATH-SPACE).

The gate starts the run with `Start-Process pwsh -ArgumentList @(..., '-File', <launch.ps1>)`. Start-Process joins an
argument list with spaces and quotes none of its elements, so a run folder such as `C:\\Users\\John Doe\\...` (the
default run root is under -Data) handed -File half a path and the run never started. The test takes the gate's own
argument list, points it at a stub launch.ps1 in a folder with a space, starts it the same way and checks the stub ran.

    python -I tests/test_game_gate_launch_path.py

Windows only; pwsh when it is installed (what the gate runs), else Windows PowerShell, whose Start-Process joins the
list the same way. No game files.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "game-gate.ps1"
SHELL = shutil.which("pwsh") or shutil.which("powershell.exe")


@unittest.skipUnless(os.name == "nt" and SHELL, "Windows PowerShell gate")
class GateLaunchPathTests(unittest.TestCase):
    def test_a_run_folder_with_a_space_starts_its_launch_script(self):
        # Exactly what the gate's call passes to -ArgumentList (a list, or a variable), and the lines before it that
        # set the variables it names: a call that went back to an inline list fails even while $launchArgs remains.
        text = GATE.read_text(encoding="utf-8-sig")
        call = re.search(r"^\$launcher = Start-Process pwsh -ArgumentList (.+?) -WindowStyle", text, re.M)
        self.assertIsNotNone(call, "game-gate.ps1: the run's Start-Process was not found")
        arguments = call.group(1)
        setup = [m.group(0) for name in re.findall(r"\$(\w+)", arguments) if name != "launch"
                 for m in [re.search(rf"^\${name} = .*$", text[:call.start()], re.M)] if m]
        with tempfile.TemporaryDirectory() as td:
            run = Path(os.path.realpath(td)) / "John Doe" / "gate-runs" / "one run"
            run.mkdir(parents=True)
            ran = run / "ran.txt"
            launch = run / "launch.ps1"
            launch.write_text("Set-Content -LiteralPath $env:TEST_RAN 'ran'\n", encoding="utf-8-sig")
            command = (
                "$ErrorActionPreference = 'Stop'\n"
                "$launch = $env:TEST_LAUNCH\n"
                + "".join(line + "\n" for line in setup)
                + f"$p = Start-Process $env:TEST_SHELL -ArgumentList {arguments} -WindowStyle Hidden -PassThru -Wait\n"
                "exit $p.ExitCode\n"
            )
            res = subprocess.run(
                [SHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                env={**os.environ, "TEST_LAUNCH": str(launch), "TEST_RAN": str(ran), "TEST_SHELL": SHELL},
                capture_output=True, encoding="utf-8", errors="replace", timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue(ran.exists(), f"launch.ps1 did not run from {run}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

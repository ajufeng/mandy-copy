"""Exercise the public Windows launcher with a synthetic runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
STUB = """
using System;
using System.IO;

public class Stub {
    public static int Main(string[] args) {
        File.AppendAllText(Environment.GetEnvironmentVariable("MANDY_TEST_CALLS"), args[0] + "\\n");
        if (args[0] != Environment.GetEnvironmentVariable("MANDY_TEST_FAILED_PHASE")) {
            return 0;
        }
        return args[0] == "shaders" ? 37 : 42;
    }
}
"""


@unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
class PrecompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stub_dir = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.stub = Path(stub_dir) / "leonida.exe"
        cls.env = {name: value for name, value in os.environ.items() if not name.startswith("LEONIDA_")}
        # PowerShell 7's module paths can hide Windows PowerShell's built-in modules.
        cls.env["PSModulePath"] = str(Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/Modules")
        command = (
            "$ErrorActionPreference = 'Stop'; "
            "Add-Type -OutputType ConsoleApplication -OutputAssembly $env:MANDY_TEST_EXE -TypeDefinition @'\n"
            + STUB + "'@\n"
        )
        subprocess.run([*POWERSHELL, "-Command", command], check=True, timeout=60,
                       env={**cls.env, "MANDY_TEST_EXE": str(cls.stub)})

    def play(self, failed_phase=""):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("scripts/play-d3d12.ps1", "d3d12/scripts/play-nvidia.ps1"):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            exe = root / "d3d12/target/diag/leonida.exe"
            exe.parent.mkdir(parents=True)
            shutil.copyfile(self.stub, exe)
            game = root / "synthetic game"
            game.mkdir()
            (game / "game_scarlett_master.exe").touch()
            local_app_data = root / "localappdata"
            (local_app_data / "NVIDIA/DXCache").mkdir(parents=True)
            calls = root / "calls.txt"
            env = {**self.env, "LOCALAPPDATA": str(local_app_data), "MANDY_TEST_CALLS": str(calls),
                   "MANDY_TEST_FAILED_PHASE": failed_phase}
            result = subprocess.run(
                [*POWERSHELL, "-File", str(root / "scripts/play-d3d12.ps1"), "-Game", str(game), "-NoDlss"],
                env=env, capture_output=True, text=True, errors="replace", timeout=60,
            )
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, output)
            self.assertEqual(calls.read_text(encoding="utf-8").splitlines(), ["shaders", "warm", "run"], output)
            return output

    def test_precompile_failure_warns_and_game_starts(self):
        for phase, warning, other in (
            ("shaders", "Shader translation failed (exit code 37)", "Pipeline warm-up failed"),
            ("warm", "Pipeline warm-up failed (exit code 42)", "Shader translation failed"),
        ):
            with self.subTest(phase=phase):
                output = self.play(phase)
                self.assertIn(warning, output)
                self.assertNotIn(other, output)

    def test_successful_precompile_does_not_warn(self):
        output = self.play()
        self.assertNotIn("Shader translation failed", output)
        self.assertNotIn("Pipeline warm-up failed", output)


if __name__ == "__main__":
    unittest.main()

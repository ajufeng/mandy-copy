"""Smooth Motion help must work without loading the NVIDIA driver."""
from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
SHELLS = [shell for name in ("powershell", "pwsh") if (shell := shutil.which(name))]


@unittest.skipUnless(SHELLS, "requires PowerShell")
class SmoothMotionHelpTests(unittest.TestCase):
    def test_help_returns_before_driver_setup(self):
        for shell in SHELLS:
            for args in ("-Help", "-Help -Exe 'a b.exe'", "-Help -State on", "-? -State on"):
                with self.subTest(shell=shell, args=args):
                    command = (
                        "$ErrorActionPreference = 'Stop'; "
                        "function Add-Type { throw 'help reached NVAPI setup' }; "
                        f"& ./scripts/smooth-motion.ps1 {args}"
                    )
                    run = subprocess.run(
                        [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy",
                         "Bypass", "-Command", command],
                        cwd=ROOT, capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    for term in ("-State", "query", "on", "off", "-Exe"):
                        self.assertIn(term, run.stdout)


if __name__ == "__main__":
    unittest.main()

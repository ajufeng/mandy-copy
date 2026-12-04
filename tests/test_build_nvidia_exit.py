"""Rebuild the runtime reports Cargo's exit status to the launcher."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


BUILD = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "build-nvidia.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class BuildExitTests(unittest.TestCase):
    def test_build_returns_cargo_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts" / BUILD.name
            marker = root / "target" / "diag" / "built-with.txt"
            for folder in (script.parent, marker.parent):
                folder.mkdir(parents=True)
            shutil.copyfile(BUILD, script)

            # rustc -vV fails here, so the build is the plain one whatever this PC's Rust is (with a host that is
            # not MSVC the script builds the msvc target: test_build_nvidia_msvc_target.py).
            if os.name == "nt":
                (root / "cargo.cmd").write_bytes(
                    b"@echo off\r\necho Cargo fixture\r\nexit /b %TEST_CARGO_STATUS%\r\n"
                )
                (root / "rustc.cmd").write_bytes(b"@exit /b 1\r\n")
            else:
                for name, body in (("cargo", 'echo Cargo fixture\nexit "$TEST_CARGO_STATUS"\n'), ("rustc", "exit 1\n")):
                    tool = root / name
                    tool.write_text("#!/bin/sh\n" + body, encoding="utf-8", newline="\n")
                    tool.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"], VCINSTALLDIR=str(root))

            for status in (0, 7):
                with self.subTest(status=status):
                    marker.unlink(missing_ok=True)
                    result = subprocess.run(
                        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                         "-File", str(script), "-NoDlss"],
                        env=dict(env, TEST_CARGO_STATUS=str(status)), capture_output=True,
                        encoding="utf-8", errors="replace", timeout=30,
                    )
                    output = result.stdout + result.stderr
                    self.assertIn("Cargo fixture", output)
                    self.assertEqual(result.returncode, status, output)
                    self.assertEqual(marker.exists(), status == 0)


if __name__ == "__main__":
    unittest.main()

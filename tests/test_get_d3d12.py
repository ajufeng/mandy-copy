"""The Agility installer reuses an installed DLL only for the requested SDK."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "get-d3d12.ps1"
POWERSHELL = shutil.which("powershell.exe")
INSTALL = """
function Get-FileHash {
    param($Path, $Algorithm)
    if ($Path -ne (Join-Path $env:SDK_DEST 'D3D12Core.dll') -or $Algorithm -ne 'SHA256') {
        throw 'Unexpected hash request'
    }
    @{Hash = $env:SDK_HASH}
}
function curl.exe { throw 'Unexpected download' }
$options = @{To = $env:SDK_DEST}
if ($env:SDK_VERSION) { $options.Version = $env:SDK_VERSION }
& $env:SDK_INSTALLER @options
exit $LASTEXITCODE
"""


def install(dest, version, sha256=""):
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", INSTALL],
        env={**os.environ, "SDK_DEST": str(dest), "SDK_INSTALLER": str(SCRIPT),
             "SDK_VERSION": version, "SDK_HASH": sha256},
        capture_output=True, text=True, errors="replace", timeout=30,
    )


@unittest.skipUnless(POWERSHELL, "requires Windows PowerShell")
class GetD3D12Tests(unittest.TestCase):
    def test_reuses_requested_sdk_without_downloading(self):
        cases = [
            ("", "1.614.1", "8A23D826B25B4329522FF451CB52B7F2B34D7F2913CFEB878371CE8BD765FE2D"),
            ("1.621.0", "1.621.0", "156098A8827828F378FC62D1A148B44CD062429E7DEC14F109540F7B5B2048DF"),
        ]
        for requested, installed, sha256 in cases:
            with self.subTest(requested=requested), tempfile.TemporaryDirectory() as dest:
                (Path(dest) / "D3D12Core.dll").touch()
                result = install(dest, requested, sha256)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"runtime {installed} is already in", result.stdout)

    def test_rejects_unpinned_version_before_creating_destination(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "D3D12"
            result = install(dest, "1.999.0")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unsupported Agility SDK version", result.stderr)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()

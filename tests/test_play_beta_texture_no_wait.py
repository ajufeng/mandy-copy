"""Beta branch only (BETA.md, memory batch 2026-12-05): d3d12/scripts/play-nvidia.ps1 sets LEONIDA_TEXTURE_NO_WAIT=1
over the play set's 0, unless the player chose it (-More, the F1 menu's file). The block is run alone in Windows
PowerShell."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "d3d12" / "scripts" / "play-nvidia.ps1"
BEGIN = "# Beta branch only (BETA.md, memory batch 2026-12-05)"
END = "# End of the beta texture block."


def block() -> str:
    text = SCRIPT.read_text(encoding="utf-8-sig")
    return text[text.index(BEGIN):text.index(END)]


def ps(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class BetaTextureNoWaitTests(unittest.TestCase):
    def start(self, more=None, menu=None) -> dict:
        settings = {"LEONIDA_TEXTURE_NO_WAIT": "0"}
        settings.update(menu or {})
        settings.update(more or {})
        table = lambda d: "; ".join(f"{ps(k)} = {ps(v)}" for k, v in d.items())
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "driver.ps1"
            driver.write_text(
                "$ErrorActionPreference = 'Stop'\n"
                f"$settings = @{{ {table(settings)} }}\n"
                f"$More = @{{ {table(more or {})} }}\n"
                f"$menu = [ordered]@{{ {table(menu or {})} }}\n"
                + block()
                + "\n$settings | ConvertTo-Json -Compress\n",
                encoding="utf-8-sig",
            )
            res = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(driver)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            )
        self.assertEqual(res.returncode, 0, res.stderr)
        return json.loads(res.stdout.strip().splitlines()[-1])

    def test_on_by_default_over_the_play_set(self):
        self.assertEqual(self.start()["LEONIDA_TEXTURE_NO_WAIT"], "1")

    def test_the_players_choice_wins(self):
        self.assertEqual(self.start(more={"LEONIDA_TEXTURE_NO_WAIT": "0"})["LEONIDA_TEXTURE_NO_WAIT"], "0")
        self.assertEqual(self.start(menu={"LEONIDA_TEXTURE_NO_WAIT": "0"})["LEONIDA_TEXTURE_NO_WAIT"], "0")

    def test_texture_smoothing_is_a_beta_default(self):
        text = (ROOT / "beta-defaults.txt").read_text(encoding="utf-8")
        self.assertIn("\nLEONIDA_TEXTURE_STAGE_MS=24", text)
        self.assertIn("\nLEONIDA_TEXTURE_FRAME_MS=8", text)
        play = SCRIPT.read_text(encoding="utf-8-sig")
        # The play set must not set them, or the beta defaults would never apply.
        self.assertNotIn("LEONIDA_TEXTURE_STAGE_MS =", play)
        self.assertNotIn("LEONIDA_TEXTURE_FRAME_MS =", play)

    def test_allocator_trim_is_a_beta_default(self):
        text = (ROOT / "beta-defaults.txt").read_text(encoding="utf-8")
        self.assertIn("\nLEONIDA_ALLOCATOR_TRIM=1", text)


if __name__ == "__main__":
    unittest.main()

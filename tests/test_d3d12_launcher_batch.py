"""Exercise the D3D12 launchers' batch reuse settings without running the game."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BATCH_KEPT = "LEONIDA_BATCH_KEPT"
CONSOLE = "LEONIDA_MENU_CONSOLE"
PLAY = r".\scripts\play-d3d12.ps1 -Game .\game -Data .\data"
PLAY_DIRECT = r".\d3d12\scripts\play-nvidia.ps1 -Exe .\game\game_scarlett_master.exe"


@unittest.skipUnless(os.name == "nt", "requires Windows PowerShell")
class LauncherBatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="d3d12 launcher ")))
        for name in ("scripts/play-d3d12.ps1", "d3d12/scripts/play-nvidia.ps1"):
            target = self.root / name
            target.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / name, target)
        (self.root / "game").mkdir()
        (self.root / "game/game_scarlett_master.exe").touch()
        self.menu = self.root / "d3d12/leonida-settings.txt"

    def dry_run(self, command):
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("LEONIDA_")}
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
             f"$ErrorActionPreference = 'Stop'; & {command} -DryRun"],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        settings = dict(line.split("=", 1) for line in result.stdout.splitlines() if line.startswith("LEONIDA_"))
        self.assertIn(CONSOLE, settings, result.stdout)
        return settings

    def test_default_and_explicit_opt_out(self):
        defaults = self.dry_run(PLAY)
        self.assertEqual(defaults[CONSOLE], "series-x")
        self.assertEqual(defaults[BATCH_KEPT], "1")
        self.assertEqual(defaults["LEONIDA_RENDER_SCALE_MIN"], "0.75")
        self.assertEqual(self.dry_run(PLAY + " -More @{LEONIDA_BATCH_KEPT='0'}")[BATCH_KEPT], "0")

    def test_series_s_keeps_runtime_default(self):
        for command in (PLAY + " -SeriesS", PLAY_DIRECT + " -NoDlss"):
            with self.subTest(command=command):
                settings = self.dry_run(command)
                self.assertEqual(settings[CONSOLE], "series-s")
                self.assertNotIn(BATCH_KEPT, settings)

    def test_saved_console_controls_batch_default(self):
        self.menu.write_text(f"{CONSOLE}=series-s\n", encoding="utf-8", newline="\n")
        settings = self.dry_run(PLAY)
        self.assertEqual(settings[CONSOLE], "series-s")
        self.assertNotIn(BATCH_KEPT, settings)

        self.menu.write_text(f"{CONSOLE}=series-x\n", encoding="utf-8", newline="\n")
        settings = self.dry_run(PLAY_DIRECT + " -NoDlss")
        self.assertEqual(settings[CONSOLE], "series-x")
        self.assertEqual(settings[BATCH_KEPT], "1")

    def test_saved_setting_and_more_take_precedence(self):
        self.menu.write_text(f"{BATCH_KEPT}=0\n", encoding="utf-8", newline="\n")
        self.assertEqual(self.dry_run(PLAY)[BATCH_KEPT], "0")
        self.assertEqual(self.dry_run(PLAY + " -More @{LEONIDA_BATCH_KEPT='1'}")[BATCH_KEPT], "1")

        self.menu.write_text(f"{BATCH_KEPT}=\n", encoding="utf-8", newline="\n")
        self.assertNotIn(BATCH_KEPT, self.dry_run(PLAY))


if __name__ == "__main__":
    unittest.main()

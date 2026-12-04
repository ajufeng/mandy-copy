"""-SeriesSOutput 1440|2160 (LEONIDA_SERIES_S_OUTPUT, D3D12-SERIES-S-1440-4K, after Darner): d3d12/scripts/play-nvidia.ps1
sets it only on the Series S profile with DLSS and refuses the start otherwise; scripts/play-d3d12.ps1 wants -SeriesS
with it. play-nvidia.ps1's block is run alone in Windows PowerShell with the settings a start made; play-d3d12.ps1 is
run with -DryRun against an empty stand-in file in a temporary folder (nothing is built or started)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NVIDIA = ROOT / "d3d12" / "scripts" / "play-nvidia.ps1"
D3D12 = ROOT / "scripts" / "play-d3d12.ps1"
BEGIN = "# Leonida: -SeriesSOutput, once the console and the upscale are final"
END = "# Leonida: frame generation (DLSS's and FSR 3's) runs with ray tracing"


def block() -> str:
    text = NVIDIA.read_text(encoding="utf-8-sig")
    return text[text.index(BEGIN):text.index(END)]


def powershell(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class SeriesSOutputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, output: str, settings: dict, console="series-s", vram_gb=8) -> dict:
        pairs = "; ".join(f"'{k}' = '{v}'" for k, v in settings.items())
        driver = self.root / "driver.ps1"
        driver.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            f"$SeriesSOutput = '{output}'\n"
            f"$settings = @{{ {pairs} }}\n"
            f"$console = '{console}'\n"
            f"$vram = [uint64]{vram_gb} * 1GB\n"
            "$ran = $false\n"
            "& {\n" + block() + "\n$script:ran = $true\n}\n"
            "[pscustomobject]@{ settings = $settings; ran = $ran } | ConvertTo-Json -Compress\n",
            encoding="utf-8-sig",
        )
        res = powershell("-File", str(driver))
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout.strip().splitlines()
        ran = json.loads(out[-1])
        ran["said"] = "\n".join(out[:-1])
        return ran

    def test_series_s_with_dlss_sets_the_switch(self):
        for size in ("1440", "2160"):
            ran = self.start(size, {"LEONIDA_UPSCALE": "dlss"})
            self.assertTrue(ran["ran"], ran["said"])
            self.assertEqual(ran["settings"]["LEONIDA_SERIES_S_OUTPUT"], size)
            self.assertIn("1280x720", ran["said"])

    def test_the_4k_output_warns_a_card_under_10_gb(self):
        self.assertIn("5.6 GB", self.start("2160", {"LEONIDA_UPSCALE": "dlss"}, vram_gb=8)["said"])
        self.assertNotIn("5.6 GB", self.start("2160", {"LEONIDA_UPSCALE": "dlss"}, vram_gb=16)["said"])
        self.assertNotIn("5.6 GB", self.start("1440", {"LEONIDA_UPSCALE": "dlss"}, vram_gb=8)["said"])

    def test_refused_without_dlss(self):
        for settings in ({"LEONIDA_UPSCALE": "stretch"}, {}, {"LEONIDA_UPSCALE": "dlss", "LEONIDA_OWN_UPSCALER": "1"}):
            ran = self.start("1440", settings)
            self.assertFalse(ran["ran"], settings)
            self.assertNotIn("LEONIDA_SERIES_S_OUTPUT", ran["settings"])
            self.assertIn("needs DLSS", ran["said"])

    def test_refused_on_series_x(self):
        ran = self.start("1440", {"LEONIDA_UPSCALE": "dlss"}, console="series-x")
        self.assertFalse(ran["ran"])
        self.assertNotIn("LEONIDA_SERIES_S_OUTPUT", ran["settings"])

    def test_the_switch_is_replayed_by_the_menu_restart(self):
        text = NVIDIA.read_text(encoding="utf-8-sig")
        self.assertIn("'Dlss', 'SeriesSOutput',", text)

    def test_play_d3d12_wants_series_s_with_it(self):
        game = self.root / "game"
        game.mkdir()
        (game / "game_scarlett_master.exe").write_bytes(b"")
        res = powershell("-File", str(D3D12), "-Game", str(game), "-Data", str(self.root / "data"),
                         "-SeriesSOutput", "1440", "-DryRun")
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("add -SeriesS", res.stdout)


if __name__ == "__main__":
    unittest.main()

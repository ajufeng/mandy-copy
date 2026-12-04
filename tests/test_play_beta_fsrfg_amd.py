"""Beta branch only (BETA.md, #3465): d3d12/scripts/play-nvidia.ps1 turns FSR frame generation on
(LEONIDA_FSR_FRAMEGEN=auto) when the cards the title may run on hold an AMD card and no NVIDIA card and nobody chose a
frame generation, fetching AMD's frame generation DLLs once when they are missing. The beta blocks are run alone in
Windows PowerShell with the cards given by hand (no real card is asked) and the fetch simulated (nothing is
downloaded)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "play-nvidia.ps1"
BEGIN = "# Beta branch only (BETA.md, #3403)"
END = "# End of the beta FSR frame generation block."
DLLS = ("amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll")

RTX = ("NVIDIA GeForce RTX 4070 Laptop GPU", r"PCI\VEN_10DE&DEV_2820", "NVIDIA")
RX7900 = ("AMD Radeon RX 7900 XTX", r"PCI\VEN_1002&DEV_744C", "Advanced Micro Devices, Inc.")
ARC = ("Intel(R) Arc(TM) A770 Graphics", r"PCI\VEN_8086&DEV_56A0", "Intel Corporation")


def block() -> str:
    text = SCRIPT.read_text(encoding="utf-8-sig")
    return text[text.index(BEGIN):text.index(END)]


def ps(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class BetaFsrFrameGenAmdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fx = self.root / "amd-sdk" / "FidelityFX" / "bin"

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, cards, settings=None, menu=None, dlls=False, fetch="ok", dry_run=False) -> dict:
        base = {"LEONIDA_RELAY": "2", "LEONIDA_UPSCALE": "dlss"}
        base.update(menu or {})
        base.update(settings or {})
        if dlls:
            self.fx.mkdir(parents=True, exist_ok=True)
            for name in DLLS:
                (self.fx / name).write_bytes(b"MZ")
        fetched = self.root / "fetched.txt"
        writes = "; ".join(f"[IO.File]::WriteAllBytes({ps(str(self.fx / n))}, [byte[]](77, 90))" for n in DLLS)
        fetch_body = {
            "ok": f"New-Item -ItemType Directory -Force {ps(str(self.fx))} | Out-Null; {writes}; $true",
            "fail": "Write-Host 'fetcher: the download failed'; $false",
        }[fetch]
        table = lambda d: "; ".join(f"{ps(k)} = {ps(v)}" for k, v in d.items())
        listed = ", ".join(
            f"[pscustomobject]@{{ Name = {ps(n)}; Pnp = {ps(p)}; Maker = {ps(m)} }}" for n, p, m in cards)
        driver = self.root / "driver.ps1"
        driver.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            "Remove-Item Env:LEONIDA_UPSCALE, Env:LEONIDA_FIDELITYFX_DIR, Env:LEONIDA_FSR_FRAMEGEN -ErrorAction SilentlyContinue\n"
            f"$root = {ps(str(self.root))}\n"
            f"$settings = @{{ {table(base)} }}\n"
            "$More = @{}\n"
            f"$menu = [ordered]@{{ {table(menu or {})} }}\n"
            "$Quality = $false\n"
            "$Adapter = ''\n"
            "$FidelityFxDir = ''\n"
            f"$DryRun = ${'true' if dry_run else 'false'}\n"
            "$dlssCan = $true\n"
            "$console = 'series-s'\n"
            f"$betaVideoCards = @({listed})\n"
            "$betaFsr4Fetch = { $false }\n"
            f"$betaFsrFgFetch = {{ Add-Content -LiteralPath {ps(str(fetched))} -Value 'fetch'; {fetch_body} }}\n"
            + block()
            + "\n[pscustomobject]@{ settings = $settings } | ConvertTo-Json -Compress\n",
            encoding="utf-8-sig",
        )
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(driver)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout.strip().splitlines()
        ran = json.loads(out[-1])
        ran["said"] = "\n".join(out[:-1])
        ran["fetches"] = len(fetched.read_text().split()) if fetched.exists() else 0
        return ran

    def test_an_amd_card_gets_auto_without_a_fetch_when_the_dlls_are_here(self):
        ran = self.start([RX7900], dlls=True)
        self.assertEqual(ran["settings"]["LEONIDA_FSR_FRAMEGEN"], "auto")
        self.assertEqual(ran["settings"]["LEONIDA_FIDELITYFX_DIR"], str(self.fx))
        self.assertIn("Beta (#3465): FSR frame generation (auto) on AMD Radeon RX 7900 XTX", ran["said"])
        self.assertEqual(ran["fetches"], 0)

    def test_missing_dlls_are_fetched_once(self):
        ran = self.start([RX7900])
        self.assertEqual(ran["fetches"], 1)
        self.assertEqual(ran["settings"]["LEONIDA_FSR_FRAMEGEN"], "auto")
        self.assertEqual(self.start([RX7900])["fetches"], 1)

    def test_a_failed_fetch_leaves_it_off_and_says_so(self):
        ran = self.start([RX7900], fetch="fail")
        self.assertNotIn("LEONIDA_FSR_FRAMEGEN", ran["settings"])
        self.assertIn("could not be fetched", ran["said"])

    def test_a_dry_run_fetches_nothing(self):
        ran = self.start([RX7900], dry_run=True)
        self.assertEqual(ran["fetches"], 0)
        self.assertEqual(ran["settings"]["LEONIDA_FSR_FRAMEGEN"], "auto")

    def test_a_players_choice_wins(self):
        for chosen in ({"LEONIDA_FSR_FRAMEGEN": "0"}, {"LEONIDA_FSR_FRAMEGEN": "1"}, {"LEONIDA_FRAME_GEN": "2"}):
            ran = self.start([RX7900], settings=chosen, dlls=True)
            for key, value in chosen.items():
                self.assertEqual(ran["settings"][key], value)
            self.assertNotIn("#3465", ran["said"])
        ran = self.start([RX7900], menu={"LEONIDA_FSR_FRAMEGEN": ""}, dlls=True)
        self.assertNotIn("#3465", ran["said"])

    def test_nvidia_and_intel_are_unchanged(self):
        for cards in ([RTX], [ARC], [RTX, RX7900]):
            ran = self.start(cards, dlls=True)
            self.assertNotIn("LEONIDA_FSR_FRAMEGEN", ran["settings"])
            self.assertNotIn("#3465", ran["said"])
            self.assertEqual(ran["fetches"], 0)


if __name__ == "__main__":
    unittest.main()

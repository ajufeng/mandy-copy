"""Beta branch only (BETA.md, #3404): d3d12/scripts/play-nvidia.ps1 picks AMD's FSR 4 upscaler (LEONIDA_UPSCALE=fsr4)
on the AMD cards of #3404's list (fsr4.rs fsr4_card) when the upscale would be the stretch and the player did not choose
LEONIDA_UPSCALE, fetching AMD's upscaler DLL once when it is missing; other AMD cards keep the stretch with one line.
The beta blocks are run alone in Windows PowerShell with the cards given by hand (no real card is asked) and the fetch
simulated (nothing is downloaded)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "play-nvidia.ps1"
BEGIN = "# Beta branch only (BETA.md, #3403)"
END = "# End of the beta FSR 4 block."
DLL = "amd_fidelityfx_upscaler_dx12.dll"
NOT_HERE = "FSR 4: not available on this card, the picture is stretched"

RTX = ("NVIDIA GeForce RTX 4070 Laptop GPU", r"PCI\VEN_10DE&DEV_2820", "NVIDIA")
RX7900 = ("AMD Radeon RX 7900 XTX", r"PCI\VEN_1002&DEV_744C", "Advanced Micro Devices, Inc.")
RX5700 = ("AMD Radeon RX 5700 XT", r"PCI\VEN_1002&DEV_731F", "Advanced Micro Devices, Inc.")
IGPU = ("AMD Radeon(TM) Graphics", r"PCI\VEN_1002&DEV_1681", "Advanced Micro Devices, Inc.")
IGPU_780M = ("AMD Radeon 780M Graphics", r"PCI\VEN_1002&DEV_15BF", "Advanced Micro Devices, Inc.")


def block() -> str:
    text = SCRIPT.read_text(encoding="utf-8-sig")
    return text[text.index(BEGIN):text.index(END)]


def ps(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class BetaFsr4AmdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fx = self.root / "amd-sdk" / "FidelityFX" / "bin"

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, cards, upscale="stretch", more=None, menu=None, adapter="", dll=False, fetch="ok",
              dlss_can=False, dry_run=False) -> dict:
        settings = {"LEONIDA_RELAY": "2", "LEONIDA_UPSCALE": upscale}
        settings.update(menu or {})
        settings.update(more or {})
        if dll:
            self.fx.mkdir(parents=True, exist_ok=True)
            (self.fx / DLL).write_bytes(b"MZ")
        fetched = self.root / "fetched.txt"
        # The fetch stands in for get-amd-fidelityfx.ps1 -Upscaler: it notes the call and puts the DLL where the
        # fetcher would (ok), or fails as a refused download does.
        fetch_body = {
            "ok": f"New-Item -ItemType Directory -Force {ps(str(self.fx))} | Out-Null; "
                  f"[IO.File]::WriteAllBytes({ps(str(self.fx / DLL))}, [byte[]](77, 90)); "
                  "Write-Host 'fetcher: checked and kept'; $true",
            "fail": "Write-Host 'fetcher: the download failed, nothing kept'; $false",
        }[fetch]
        table = lambda d: "; ".join(f"{ps(k)} = {ps(v)}" for k, v in d.items())
        listed = ", ".join(
            f"[pscustomobject]@{{ Name = {ps(n)}; Pnp = {ps(p)}; Maker = {ps(m)} }}" for n, p, m in cards)
        driver = self.root / "driver.ps1"
        driver.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            "Remove-Item Env:LEONIDA_UPSCALE, Env:LEONIDA_FIDELITYFX_DIR -ErrorAction SilentlyContinue\n"
            f"$root = {ps(str(self.root))}\n"
            f"$settings = @{{ {table(settings)} }}\n"
            f"$More = @{{ {table(more or {})} }}\n"
            f"$menu = [ordered]@{{ {table(menu or {})} }}\n"
            "$Quality = $false\n"
            f"$Adapter = {ps(adapter)}\n"
            "$FidelityFxDir = ''\n"
            f"$DryRun = ${'true' if dry_run else 'false'}\n"
            f"$dlssCan = ${'true' if dlss_can else 'false'}\n"
            "$console = 'series-s'\n"
            f"$betaVideoCards = @({listed})\n"
            f"$betaFsr4Fetch = {{ Add-Content -LiteralPath {ps(str(fetched))} -Value 'fetch'; {fetch_body} }}\n"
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

    def test_rx_7900_with_the_dll_gets_fsr4_without_a_fetch(self):
        ran = self.start([RX7900], dll=True)
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "fsr4")
        self.assertEqual(ran["settings"]["LEONIDA_FIDELITYFX_DIR"], str(self.fx))
        self.assertIn("Beta (#3404): FSR 4 on AMD Radeon RX 7900 XTX", ran["said"])
        self.assertEqual(ran["fetches"], 0)

    def test_rx_7900_without_the_dll_fetches_it_once(self):
        ran = self.start([RX7900])
        self.assertEqual(ran["fetches"], 1)
        self.assertIn("fetcher: checked and kept", ran["said"])
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "fsr4")
        self.assertEqual(ran["settings"]["LEONIDA_FIDELITYFX_DIR"], str(self.fx))
        # The next start finds it: no second fetch.
        self.assertEqual(self.start([RX7900])["fetches"], 1)

    def test_a_failed_fetch_keeps_the_stretch_and_says_why(self):
        ran = self.start([RX7900], fetch="fail")
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "stretch")
        self.assertIn("could not be fetched", ran["said"])
        self.assertNotIn("FSR 4 on", ran["said"])

    def test_a_dry_run_fetches_nothing(self):
        ran = self.start([RX7900], dry_run=True)
        self.assertEqual(ran["fetches"], 0)
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "fsr4")

    def test_rx_5700_keeps_the_stretch_with_one_line(self):
        ran = self.start([RX5700])
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "stretch")
        self.assertIn(NOT_HERE, ran["said"])
        self.assertEqual(ran["fetches"], 0)

    def test_an_integrated_780m_is_on_the_list(self):
        self.assertEqual(self.start([IGPU_780M], dll=True)["settings"]["LEONIDA_UPSCALE"], "fsr4")

    def test_nvidia_is_unchanged(self):
        for upscale in ("dlss", "stretch"):
            ran = self.start([RTX], upscale=upscale, dlss_can=upscale == "dlss")
            self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], upscale)
            self.assertNotIn("#3404", ran["said"])
            self.assertNotIn("FSR 4", ran["said"])
            self.assertEqual(ran["fetches"], 0)

    def test_the_players_choice_wins(self):
        for where in ("more", "menu"):
            ran = self.start([RX7900], dll=True, **{where: {"LEONIDA_UPSCALE": "stretch"}})
            self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "stretch")
            self.assertNotIn("#3404", ran["said"])
        ran = self.start([RX7900], dll=True, more={"LEONIDA_UPSCALE": "dlss"}, upscale="dlss")
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "dlss")

    def test_amd_igpu_and_rtx_follow_adapter(self):
        # -Adapter on the RTX: NVIDIA's start, unchanged.
        ran = self.start([IGPU, RTX], adapter="4070")
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "stretch")
        self.assertNotIn("FSR 4", ran["said"])
        # -Adapter on the Radeon iGPU (not on the list): the stretch, said.
        ran = self.start([IGPU, RTX], adapter="Radeon")
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "stretch")
        self.assertIn(NOT_HERE, ran["said"])
        # No -Adapter: an NVIDIA card may be the one the title runs on: nothing changes, nothing fetched.
        ran = self.start([IGPU, RTX])
        self.assertEqual(ran["settings"]["LEONIDA_UPSCALE"], "stretch")
        self.assertEqual(ran["fetches"], 0)


if __name__ == "__main__":
    unittest.main()

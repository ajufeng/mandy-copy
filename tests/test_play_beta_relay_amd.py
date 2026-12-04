"""Beta branch only (BETA.md, #3403): d3d12/scripts/play-nvidia.ps1 leaves LEONIDA_RELAY unset on a PC with an AMD
card, so that the runtime's own default (the relay off on AMD, stage 2 elsewhere) acts, unless the player chose the
relay (-Quality, -More, the F1 menu's file). The block is run alone in Windows PowerShell with the cards given by hand
(no real card is asked)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "play-nvidia.ps1"
BEGIN = "# Beta branch only (BETA.md, #3403)"
END = "# End of the beta relay block."

RTX = ("NVIDIA GeForce RTX 4070 Laptop GPU", r"PCI\VEN_10DE&DEV_2820", "NVIDIA")
RX = ("AMD Radeon RX 7900 GRE", r"PCI\VEN_1002&DEV_744C", "Advanced Micro Devices, Inc.")
IGPU = ("AMD Radeon(TM) Graphics", r"PCI\VEN_1002&DEV_1681", "Advanced Micro Devices, Inc.")


def block() -> str:
    text = SCRIPT.read_text(encoding="utf-8-sig")
    return text[text.index(BEGIN):text.index(END)]


def ps(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@unittest.skipUnless(os.name == "nt", "Windows PowerShell launcher")
class BetaRelayAmdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def start(self, cards, more=None, menu=None, quality=False, adapter="") -> dict:
        settings = {"LEONIDA_RELAY": "1" if quality else "2", "LEONIDA_CARD_STEPS": "2"}
        settings.update(menu or {})
        settings.update(more or {})
        table = lambda d: "; ".join(f"{ps(k)} = {ps(v)}" for k, v in d.items())
        listed = ", ".join(
            f"[pscustomobject]@{{ Name = {ps(n)}; Pnp = {ps(p)}; Maker = {ps(m)} }}" for n, p, m in cards)
        driver = self.root / "driver.ps1"
        driver.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            f"$settings = @{{ {table(settings)} }}\n"
            f"$More = @{{ {table(more or {})} }}\n"
            f"$menu = [ordered]@{{ {table(menu or {})} }}\n"
            f"$Quality = ${'true' if quality else 'false'}\n"
            f"$Adapter = {ps(adapter)}\n"
            f"$betaVideoCards = @({listed})\n"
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
        return ran

    def test_an_nvidia_card_keeps_the_relay_at_stage_2(self):
        ran = self.start([RTX])
        self.assertEqual(ran["settings"]["LEONIDA_RELAY"], "2")
        self.assertNotIn("#3403", ran["said"])

    def test_an_amd_card_leaves_the_relay_to_the_runtime(self):
        ran = self.start([RX])
        self.assertNotIn("LEONIDA_RELAY", ran["settings"])
        self.assertIn("relay is off on AMD", ran["said"])

    def test_the_players_choice_wins_on_amd(self):
        self.assertEqual(self.start([RX], more={"LEONIDA_RELAY": "2"})["settings"]["LEONIDA_RELAY"], "2")
        self.assertEqual(self.start([RX], menu={"LEONIDA_RELAY": "0"})["settings"]["LEONIDA_RELAY"], "0")
        self.assertEqual(self.start([RX], quality=True)["settings"]["LEONIDA_RELAY"], "1")

    def test_adapter_picks_the_card_looked_at(self):
        self.assertEqual(self.start([IGPU, RTX], adapter="4070")["settings"]["LEONIDA_RELAY"], "2")
        self.assertNotIn("LEONIDA_RELAY", self.start([IGPU, RTX], adapter="Radeon")["settings"])

    def test_an_amd_card_beside_another_leaves_it_to_the_runtime(self):
        # Unset is stage 2 on a card that is not AMD (host.rs relay_exact), so the runtime decides by its own card.
        self.assertNotIn("LEONIDA_RELAY", self.start([IGPU, RTX])["settings"])


if __name__ == "__main__":
    unittest.main()

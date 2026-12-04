"""tools/leonida_launcher.py: the game's language (LEONIDA_LANGUAGE). No game data, nothing started.

    python -I tests/test_launcher_language_env.py -v
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402


def settings(**changes):
    value = dict(launcher.DEFAULTS, game_dir="D:/Games/TheGame")
    value.update(changes)
    return value


class LanguageTests(unittest.TestCase):
    """The launcher's Language reaches the game as LEONIDA_LANGUAGE; "" (follow the system) sets nothing."""

    def test_a_chosen_language_is_passed(self):
        self.assertEqual(launcher.extra_variables(settings(language="fr"))["LEONIDA_LANGUAGE"], "fr")

    def test_the_system_language_sets_nothing(self):
        self.assertNotIn("LEONIDA_LANGUAGE", launcher.extra_variables(settings(language="")))
        self.assertEqual(launcher.extra_variables(settings(language="")), {})

    def test_an_unknown_code_is_not_passed(self):
        self.assertNotIn("LEONIDA_LANGUAGE", launcher.extra_variables(settings(language="xx")))

    def test_advanced_wins(self):
        values = launcher.extra_variables(settings(language="fr", advanced="LEONIDA_LANGUAGE=de"))
        self.assertEqual(values["LEONIDA_LANGUAGE"], "de")

    def test_windows_passes_it_through_more(self):
        # play-nvidia.ps1 removes the LEONIDA_* it does not set before the start; -More is what it sets.
        command = launcher.play_command(settings(language="fr"), repo="C:/repo", windows=True, channel="main")
        self.assertEqual(command[4], "-Command")
        self.assertIn("-More @{LEONIDA_LANGUAGE='fr'}", command[5])
        plain = launcher.play_command(settings(language=""), repo="C:/repo", windows=True, channel="main")
        self.assertNotIn("LEONIDA_LANGUAGE", " ".join(plain))

    def test_linux_passes_it_in_the_environment(self):
        command = launcher.play_command(settings(language="es"), repo="/repo", windows=False)
        self.assertEqual(command[0], "env")
        self.assertIn("LEONIDA_LANGUAGE=es", command)
        plain = launcher.play_command(settings(language=""), repo="/repo", windows=False)
        self.assertFalse(any(c.startswith("LEONIDA_LANGUAGE=") for c in plain))

    def test_the_play_script_keeps_more(self):
        script = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        clear = script.index("Get-ChildItem Env:LEONIDA_* | Where-Object")
        self.assertIn("foreach ($k in $settings.Keys) { Set-Item \"Env:$k\" $settings[$k] }", script[clear:clear + 400])
        self.assertIn("foreach ($k in $More.Keys) {", script[:clear])


if __name__ == "__main__":
    unittest.main()

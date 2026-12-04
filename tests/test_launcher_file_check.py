"""tools/leonida_launcher.py: PLAY's check of the game folder against the manifest's sizes (LAUNCHER-FILE-CHECK).
No game data: a tiny fake manifest and files of the right sizes in temporary folders; nothing is started, and the
launcher's settings folders point at a throw-away place.

    python -I tests/test_launcher_file_check.py -v
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402

_HOME = tempfile.mkdtemp(prefix="leonida_file_check_")
_SAVED_ENV: dict = {}

FAKE_FILES = {launcher.EXPECTED_EXE: 12, "data/ttdb/a.ttpf": 5, "data/ttdb/b.ttpf": 7, "Catalog000.bin": 3}


def setUpModule():
    for name in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME"):
        _SAVED_ENV[name] = os.environ.get(name)
        os.environ[name] = os.path.join(_HOME, name)


def tearDownModule():
    for name, value in _SAVED_ENV.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    shutil.rmtree(_HOME, ignore_errors=True)


class FileCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp(prefix="leonida_fc_", dir=_HOME)
        self.addCleanup(shutil.rmtree, tmp, True)
        self.repo = os.path.join(tmp, "repo")
        self.game = os.path.join(tmp, "game folder")
        os.makedirs(os.path.join(self.repo, "game"))
        manifest = {"title": "fake", "version": "0", "files": {
            name: {"size": size, "sha256": "0" * 64} for name, size in FAKE_FILES.items()}}
        with open(os.path.join(self.repo, launcher.GAME_MANIFEST), "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f)
        for name, size in FAKE_FILES.items():
            path = os.path.join(self.game, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"x" * size)

    def settings(self, **changes):
        return {**launcher.DEFAULTS, "game_dir": self.game, **changes}

    def check(self, settings=None, environ=None):
        return launcher.check_game_files(settings or self.settings(), self.repo, environ or {})

    def test_all_there_starts(self):
        check = self.check()
        self.assertEqual(check["state"], "ok")
        self.assertEqual(check["total"], 4)
        self.assertEqual(check["note"], "Game files: all 4 there with the expected sizes")

    def test_one_missing_is_refused_with_its_name(self):
        os.remove(os.path.join(self.game, "data", "ttdb", "b.ttpf"))
        check = self.check()
        self.assertEqual(check["state"], "bad")
        self.assertEqual(check["problems"], [("data/ttdb/b.ttpf", "missing")])
        self.assertIn("data/ttdb/b.ttpf (missing)", launcher.file_check_message(check))
        self.assertIn("1 of the 4 files", launcher.file_check_message(check))

    def test_another_size_is_refused(self):
        with open(os.path.join(self.game, "Catalog000.bin"), "ab") as f:
            f.write(b"y")
        check = self.check()
        self.assertEqual(check["state"], "bad")
        self.assertEqual(check["problems"], [("Catalog000.bin", "4 bytes, expected 3")])

    def test_a_folder_in_place_of_a_file_is_missing(self):
        path = os.path.join(self.game, "Catalog000.bin")
        os.remove(path)
        os.makedirs(path)
        self.assertEqual(self.check()["problems"], [("Catalog000.bin", "missing")])

    def test_the_skip_switch_starts(self):
        os.remove(os.path.join(self.game, "Catalog000.bin"))
        advanced = self.settings(advanced=f"{launcher.FILE_CHECK_SKIP}=1")
        self.assertEqual(self.check(advanced)["state"], "skipped")
        self.assertEqual(self.check(environ={launcher.FILE_CHECK_SKIP: "1"})["state"], "skipped")
        self.assertEqual(self.check(environ={launcher.FILE_CHECK_SKIP: "0"})["state"], "bad")

    def test_no_manifest_starts_with_a_note(self):
        os.remove(os.path.join(self.repo, launcher.GAME_MANIFEST))
        check = self.check()
        self.assertEqual(check["state"], "no_manifest")
        self.assertIn("not checked", check["note"])

    def test_an_unreadable_manifest_does_not_stop_play(self):
        with open(os.path.join(self.repo, launcher.GAME_MANIFEST), "w", encoding="utf-8") as f:
            f.write("{broken")
        self.assertEqual(self.check()["state"], "unreadable")

    def test_no_game_folder_is_left_to_the_existing_message(self):
        self.assertEqual(self.check(self.settings(game_dir=""))["state"], "no_folder")

    def test_a_flat_manifest_reads_too(self):
        path = os.path.join(self.repo, launcher.GAME_MANIFEST)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"title": "fake", "Catalog000.bin": {"size": 3, "sha256": "0" * 64}, "x.bin": "0" * 64}, f)
        self.assertEqual(launcher.manifest_sizes(path), {"Catalog000.bin": 3, "x.bin": None})

    def test_long_lists_are_cut_in_the_dialog_but_not_in_copy_info(self):
        problems = [(f"data/ttdb/{i:02}.ttpf", "missing") for i in range(46)]
        check = {"state": "bad", "total": 108, "problems": problems,
                 "note": "Game files: 46 of 108 missing or of another size"}
        message = launcher.file_check_message(check)
        self.assertIn("data/ttdb/09.ttpf", message)
        self.assertNotIn("data/ttdb/10.ttpf", message)
        self.assertIn("and 36 more", message)
        self.assertIn("manifest_verifier.py", message)
        self.assertIn(launcher.FILE_CHECK_SKIP, message)
        lines = launcher.file_check_info_lines(check)
        self.assertEqual(len(lines), 47)
        self.assertIn("  data/ttdb/45.ttpf (missing)", lines)

    def test_copy_info_lists_missing_files(self):
        os.remove(os.path.join(self.game, "data", "ttdb", "a.ttpf"))
        files = launcher.file_check_info_lines(self.check())
        text = launcher.info_text(self.settings(), "abc", [], "3.12", "8.6", "Windows", files=files)
        self.assertIn("Game files: 1 of 4 missing or of another size:\n  data/ttdb/a.ttpf (missing)\n", text)
        self.assertNotIn(self.game, text)   # no folder names

    def test_the_real_manifest_reads(self):
        sizes = launcher.manifest_sizes(str(ROOT / "game" / "xbox-1.0.2.1.json"))
        self.assertEqual(len(sizes), 108)
        self.assertTrue(all(isinstance(size, int) for size in sizes.values()))

    def test_play_refuses_and_the_play_log_names_every_file(self):
        os.remove(os.path.join(self.game, "data", "ttdb", "a.ttpf"))
        os.remove(os.path.join(self.game, "data", "ttdb", "b.ttpf"))
        log = launcher.LaunchLog.start(os.path.join(self.repo, "logs"), ["Mandy launcher play log"])
        message = launcher.play_file_gate(self.settings(), log, self.repo, {})
        log.fail(launcher.FILE_CHECK_REASON)
        with open(log.path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("data/ttdb/a.ttpf (missing)", message)
        self.assertIn("Game files: 2 of 4 missing or of another size", text)
        self.assertIn("  data/ttdb/a.ttpf (missing)", text)
        self.assertIn("  data/ttdb/b.ttpf (missing)", text)
        self.assertIn("Result: error: the game did not start: " + launcher.FILE_CHECK_REASON, text)

    def test_play_goes_on_when_complete(self):
        log = launcher.LaunchLog.start(os.path.join(self.repo, "logs"), ["Mandy launcher play log"])
        self.assertEqual(launcher.play_file_gate(self.settings(), log, self.repo, {}), "")
        log.fail("end")
        with open(log.path, encoding="utf-8") as f:
            self.assertIn("Game files: all 4 there with the expected sizes", f.read())


if __name__ == "__main__":
    unittest.main()

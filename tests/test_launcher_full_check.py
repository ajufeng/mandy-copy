"""tools/leonida_launcher.py: Tools > Check game files, the full SHA-256 check of the game folder against the
manifest of the copy (LAUNCHER-FULL-CHECK). No game data: a tiny fake manifest and a few small files of known bytes in
temporary folders; nothing is started, no window is opened, and the launcher's settings and logs folders point at a
throw-away place.

    python -I tests/test_launcher_full_check.py -v
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402

_HOME = tempfile.mkdtemp(prefix="leonida_full_check_")
_SAVED_ENV: dict = {}

FAKE_FILES = {launcher.EXPECTED_EXE: b"exe bytes", "data/ttdb/a.ttpf": b"aaaaa", "data/ttdb/b.ttpf": b"bbbbbbb",
              "Catalog000.bin": b"cat"}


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


class FullCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp(prefix="leonida_full_", dir=_HOME)
        self.addCleanup(shutil.rmtree, tmp, True)
        self.repo = os.path.join(tmp, "repo")
        self.game = os.path.join(tmp, "game folder")
        self.logs = os.path.join(tmp, "logs")
        os.makedirs(os.path.join(self.repo, "game"))
        manifest = {"title": "fake", "version": "0", "files": {
            name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in FAKE_FILES.items()}}
        with open(os.path.join(self.repo, launcher.GAME_MANIFEST), "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f)
        for name, data in FAKE_FILES.items():
            self.write(name, data)

    def write(self, name, data):
        path = os.path.join(self.game, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)

    def settings(self):
        return {**launcher.DEFAULTS, "game_dir": self.game}

    def full(self, **kwargs):
        return launcher.full_check_game_files(self.settings(), self.repo, **kwargs)

    def test_all_match(self):
        seen = []
        result = self.full(progress=seen.append)
        self.assertEqual(result["state"], "ok")
        self.assertEqual((result["total"], result["problems"]), (4, []))
        self.assertEqual(launcher.full_check_summary(result, translate=False), "OK - all 4 files match")
        self.assertTrue(seen)
        last = seen[-1]
        self.assertEqual((last["files"], last["total_files"]), (4, 4))
        self.assertEqual(last["bytes"], last["total_bytes"])
        self.assertIn("4 / 4 files", launcher.full_check_progress_text(last))

    def test_one_missing(self):
        os.remove(os.path.join(self.game, "data", "ttdb", "a.ttpf"))
        result = self.full()
        self.assertEqual(result["state"], "bad")
        self.assertEqual(result["problems"], [("data/ttdb/a.ttpf", "MISSING")])
        self.assertEqual(launcher.full_check_summary(result, translate=False), "1 problems: 1 missing, 0 changed")
        self.assertIn("  data/ttdb/a.ttpf (missing)", launcher.full_check_message(result))

    def test_same_size_other_bytes_only_the_full_check_sees(self):
        self.write("data/ttdb/b.ttpf", b"BBBBBBB")
        quick = launcher.check_game_files(self.settings(), self.repo, {})
        self.assertEqual(quick["state"], "ok")   # the size-only gate of PLAY lets it through
        result = self.full()
        self.assertEqual(result["state"], "bad")
        self.assertEqual(result["problems"], [("data/ttdb/b.ttpf", "CHANGED")])
        self.assertEqual(launcher.full_check_summary(result, translate=False), "1 problems: 0 missing, 1 changed")

    def test_new_files_are_not_problems(self):
        self.write("cache/shaders.bin", b"cache")
        result = self.full()
        self.assertEqual(result["state"], "ok")
        self.assertEqual(result["new"], ["cache/shaders.bin"])
        self.assertIn("1 other files", launcher.full_check_message(result))

    def test_cancel_stops_the_worker(self):
        cancel = threading.Event()
        seen = []

        def progress(p):
            seen.append(p)
            if p["bytes"]:
                cancel.set()
        result = self.full(progress=progress, cancel=cancel)
        self.assertEqual(result["state"], "cancelled")
        self.assertLess(seen[-1]["files"], 4)
        self.assertEqual(launcher.full_check_message(result), "The file check was cancelled.")

    def test_cancel_runs_on_a_thread(self):
        cancel = threading.Event()
        cancel.set()
        out = {}
        worker = threading.Thread(target=lambda: out.update(self.full(cancel=cancel)))
        worker.start()
        worker.join(10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(out["state"], "cancelled")

    def test_no_manifest_and_no_folder(self):
        os.remove(os.path.join(self.repo, launcher.GAME_MANIFEST))
        self.assertEqual(self.full()["state"], "no_manifest")
        result = launcher.full_check_game_files({**launcher.DEFAULTS, "game_dir": ""}, self.repo)
        self.assertEqual(result["state"], "no_folder")

    def test_long_lists_are_cut(self):
        result = {"state": "bad", "total": 20, "new": [], "problems": [(f"f{i:02}.bin", "CHANGED") for i in range(13)]}
        message = launcher.full_check_message(result)
        self.assertIn("  f09.bin (changed)", message)
        self.assertNotIn("f10.bin", message)
        self.assertIn("and 3 more", message)

    def test_result_file_and_copy_info(self):
        os.remove(os.path.join(self.game, "data", "ttdb", "a.ttpf"))
        self.write("data/ttdb/b.ttpf", b"BBBBBBB")
        self.write("logs/x.log", b"log")
        result = self.full()
        path = launcher.write_full_check(result, self.logs, channel="main")
        self.assertEqual(os.path.basename(path), launcher.FULL_CHECK_FILE)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("Result: 2 problems: 1 missing, 1 changed", text)
        self.assertIn("  MISSING    data/ttdb/a.ttpf", text)
        self.assertIn("  CHANGED    data/ttdb/b.ttpf", text)
        self.assertIn("  logs/x.log", text)
        self.assertNotIn(self.game, text)   # names relative to the game folder only
        self.assertNotIn(_HOME, text)
        lines = launcher.full_check_info_lines(self.logs)
        self.assertTrue(lines[0].startswith("Full game file check ("))
        self.assertTrue(lines[0].endswith("2 problems: 1 missing, 1 changed:"))
        self.assertIn("  MISSING    data/ttdb/a.ttpf", lines)
        self.assertIn("  (1 other files in the folder, not in the manifest)", lines)
        info = launcher.info_text(self.settings(), "abc", [], "3.12", "8.6", "Windows", files=lines)
        self.assertIn("2 problems: 1 missing, 1 changed:\n  MISSING    data/ttdb/a.ttpf\n", info)
        self.assertNotIn(self.game, info)
        self.assertEqual(launcher.full_check_info_lines(os.path.join(self.logs, "none")), [])

    def test_copy_info_for_a_bug_report_cuts_the_list(self):
        result = {"state": "bad", "total": 20, "new": [], "bytes": 0, "seconds": 1.0,
                  "problems": [(f"f{i:02}.bin", "MISSING") for i in range(12)]}
        launcher.write_full_check(result, self.logs, channel="beta")
        lines = launcher.full_check_info_lines(self.logs, launcher.FILE_CHECK_SHOWN)
        self.assertEqual(len(lines), 1 + 10 + 1)
        self.assertEqual(lines[-1], "  and 2 more")
        report = launcher.bug_report_text(self.settings(), self.repo, self.logs, windows=False,
                                          git=lambda *a, **k: "", system="Windows 11", channel="main")
        self.assertIn("12 problems: 12 missing, 0 changed:\n  MISSING    f00.bin\n", report)
        self.assertIn("  and 2 more\n", report)
        self.assertNotIn(self.game, report)


if __name__ == "__main__":
    unittest.main()

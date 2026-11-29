import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import run_job


HERE = Path(__file__).resolve().parent
PRECHECK = """
import json
from pathlib import Path
import sys

attempt = Path(sys.argv[1])
budget = json.loads((attempt / "space.json").read_text(encoding="utf-8-sig"))
assert Path(budget["output"]) == attempt
assert Path(budget["cargo_target"]).is_dir()
if (attempt / "refuse-preflight").exists():
    sys.exit("fixture rejected capacity")
"""


@unittest.skipUnless(os.name == "nt", "requires Windows PowerShell")
class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="run fixture ")))
        self.scripts = self.root / "guarded runner"
        self.scripts.mkdir()
        for name in ("start.ps1", "runner_options.ps1"):
            shutil.copyfile(HERE / name, self.scripts / name)
        (self.scripts / "verify_space.py").write_text(PRECHECK, encoding="utf-8", newline="\n")
        self.source = self.root / "work tree"
        (self.source / "d3d12").mkdir(parents=True)
        self.runs = self.root / "all attempts"
        (self.runs / "state/cache-2").mkdir(parents=True)
        self.attempt = self.runs / "prepared"
        self.attempt.mkdir()
        self.temp = self.root / "shared temp"

    def call_preflight(self):
        return subprocess.run(
            [
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                str(self.scripts / "start.ps1"), "-Name", self.attempt.name,
                "-Source", self.source.name, "-RunRoot", str(self.runs),
                "-TempDir", str(self.temp), "-Python", sys.executable, "-PreflightOnly",
            ],
            cwd=self.root, capture_output=True, text=True, timeout=10,
        )

    def options(self, options):
        (self.attempt / "options.json").write_text(json.dumps(options), encoding="utf-8", newline="\n")

    def read(self, path):
        return json.loads((self.attempt / path).read_text(encoding="utf-8-sig"))

    def test_rejects_unbudgeted_dump_and_external_synthetic_input(self):
        outside = self.root / "untouched"
        for option in ("LEONIDA_MEMORY_DUMP", "LEONIDA_SHADER_SAVE", "LEONIDA_XMA_DUMP", "LEONIDA_KEYS_FILE"):
            with self.subTest(option=option):
                self.options({option: str(outside)})
                result = self.call_preflight()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Unsupported unattended option: {option}", result.stderr)
                self.assertFalse(outside.exists())
                self.assertFalse((self.attempt / "space.json").exists())
                self.assertFalse((self.attempt / "pid.txt").exists())

    def test_failed_preflight_retries_same_attempt_and_budgets_recording(self):
        output = self.root / "recording volume"
        self.options({"LEONIDA_LOG": "info", "LEONIDA_RECORD": output.name})
        block = self.attempt / "refuse-preflight"
        block.touch()
        first = self.call_preflight()
        self.assertNotEqual(first.returncode, 0)
        self.assertIn("fixture rejected capacity", first.stderr)
        block.unlink()
        second = self.call_preflight()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.read("effective-options.json")["LEONIDA_RECORD"], str(output))
        budget = self.read("space.json")
        self.assertEqual(Path(budget["cargo_target"]), self.source / "d3d12/target")
        self.assertIn(str(output), budget["extra_paths"])
        self.assertEqual(budget["estimates"], [[str(output), 12 * 1024 ** 3]])
        self.assertEqual(budget["system_commit_target_gib"], 62)
        self.assertEqual(budget["minimum_start_system_gib"], 20)
        self.assertFalse((self.attempt / "pid.txt").exists())

    def test_rejects_an_unbudgeted_saved_menu_path(self):
        self.options({"LEONIDA_LOG": "info"})
        (self.source / "d3d12/leonida-settings.txt").write_text(
            "LEONIDA_RECORD=recording\n", encoding="utf-8", newline="\n",
        )
        result = self.call_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Put saved menu output LEONIDA_RECORD in options.json", result.stderr)

    def test_accepts_renderer_experiment_options_without_budgeting_paths(self):
        for mode, seconds in (("0", 2), ("1", 600)):
            with self.subTest(mode=mode, seconds=seconds):
                options = {"LEONIDA_BATCH_KEPT": mode, "LEONIDA_AB": f"{seconds},LEONIDA_BATCH_KEPT"}
                self.options(options)
                result = self.call_preflight()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.read("effective-options.json"), options)
                self.assertEqual(self.read("space.json")["estimates"], [])

    def test_rejects_invalid_renderer_experiment_options(self):
        invalid = {
            "LEONIDA_BATCH_KEPT": ("true", "01", 1),
            "LEONIDA_AB": (
                "0,LEONIDA_BATCH_KEPT", "1,LEONIDA_BATCH_KEPT", "601,LEONIDA_BATCH_KEPT",
                "2.0,LEONIDA_BATCH_KEPT", "inf,LEONIDA_BATCH_KEPT", "2,LEONIDA_MEMORY_DUMP",
                "2,leonida_batch_kept", "2,LEONIDA_BATCH_KEPT,LEONIDA_MEMORY_DUMP", "2,LEONIDA_BATCH_KEPT\n",
            ),
        }
        for option, values in invalid.items():
            for value in values:
                with self.subTest(option=option, value=value):
                    self.options({option: value})
                    result = self.call_preflight()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"Unattended option {option}", result.stderr)
                    self.assertFalse((self.attempt / "space.json").exists())

    def test_validates_saved_renderer_experiment_options(self):
        self.options({"LEONIDA_LOG": "info"})
        menu = self.source / "d3d12/leonida-settings.txt"
        for option, value in (("LEONIDA_BATCH_KEPT", "yes"), ("LEONIDA_AB", "30,LEONIDA_RECORD")):
            with self.subTest(option=option):
                menu.write_text(f"{option}={value}\n", encoding="utf-8", newline="\n")
                result = self.call_preflight()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Saved menu setting {option}", result.stderr)
                self.assertFalse((self.attempt / "space.json").exists())
        menu.write_text("LEONIDA_BATCH_KEPT=0\nLEONIDA_AB=30,LEONIDA_BATCH_KEPT\n", encoding="utf-8", newline="\n")
        result = self.call_preflight()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_worker_environment_cleanup_is_process_local(self):
        command = (
            ". './runner_options.ps1'; Clear-UnattendedRuntimeEnvironment; "
            "if ($env:LEONIDA_MEMORY_DUMP -or $env:LEONIDA_CONFIG -or -not $env:PATH) { exit 1 }"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command], cwd=self.scripts,
            env={**os.environ, "LEONIDA_MEMORY_DUMP": "fixture", "LEONIDA_CONFIG": "fixture"},
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class CapacityAdapterTests(unittest.TestCase):
    def test_verify_space_accepts_guardable_manifest_and_rejects_huge_estimate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifest = path / "space.json"
            budget = dict(
                system=directory, output=directory, temp=directory, cargo_target=directory,
                start_system_gib=0, start_work_gib=0,
            )
            for estimate in (0, 2 ** 62):
                manifest.write_text(json.dumps({**budget, "estimate_bytes": estimate}), encoding="utf-8", newline="\n")
                result = subprocess.run(
                    [sys.executable, "-I", str(HERE / "verify_space.py"), directory],
                    capture_output=True, text=True, timeout=10,
                )
                if estimate:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("Storage guard blocked the run", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("system/pagefile, output", result.stdout)


@unittest.skipUnless(os.name == "nt", "requires Windows Job Objects")
class MonitorTests(unittest.TestCase):
    def run_monitor(self, attempt, **floors):
        directory = str(attempt)
        budget = dict(system=directory, output=directory, temp=directory, cargo_target=directory, **floors)
        (attempt / "space.json").write_text(json.dumps(budget), encoding="utf-8", newline="\n")
        root = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"])
        try:
            (attempt / "pid.txt").write_text(str(root.pid), encoding="ascii", newline="\n")
            created = run_job._creation_time(int(root._handle))
            (attempt / "created.txt").write_text(str(created), encoding="ascii", newline="\n")
            monitor = subprocess.run(
                [sys.executable, "-I", str(HERE / "monitor.py"), directory],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(monitor.returncode, 0, monitor.stderr)
            root.wait(timeout=5)
            self.assertIn("Storage stop:", (attempt / "end.txt").read_text(encoding="utf-8"))
        finally:
            if root.poll() is None:
                root.kill()
            root.wait(timeout=5)

    def test_startup_floor_stops_the_gated_worker_before_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            self.run_monitor(attempt, start_system_gib=2 ** 31, stop_system_gib=0, stop_work_gib=0)
            self.assertFalse((attempt / "guard-ready").exists())

    def test_runtime_floor_stops_the_worker_after_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            self.run_monitor(attempt, start_system_gib=0, start_work_gib=0, stop_system_gib=2 ** 31)
            self.assertTrue((attempt / "guard-ready").exists())


if __name__ == "__main__":
    unittest.main()

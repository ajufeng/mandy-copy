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

    def call_preflight(self, *args):
        return subprocess.run(
            [
                "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                str(self.scripts / "start.ps1"), "-Name", self.attempt.name,
                "-Source", self.source.name, "-RunRoot", str(self.runs),
                "-TempDir", str(self.temp), "-Python", sys.executable, "-PreflightOnly",
                *args,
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
        self.assertEqual(budget["time_limit_minutes"], 20)
        self.assertFalse((self.attempt / "pid.txt").exists())

    def test_accepts_bounded_run_minutes(self):
        for minutes in (1, 90):
            with self.subTest(minutes=minutes):
                result = self.call_preflight("-TimeLimitMinutes", str(minutes))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.read("space.json")["time_limit_minutes"], minutes)

    def test_rejects_invalid_run_minutes(self):
        for minutes in ("0", "91", "1.5", "NaN"):
            with self.subTest(minutes=minutes):
                result = self.call_preflight("-TimeLimitMinutes", minutes)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("TimeLimitMinutes", result.stderr)
                self.assertFalse((self.attempt / "space.json").exists())

    def test_rejects_an_unbudgeted_saved_menu_path(self):
        self.options({"LEONIDA_LOG": "info"})
        (self.source / "d3d12/leonida-settings.txt").write_text(
            "LEONIDA_RECORD=recording\n", encoding="utf-8", newline="\n",
        )
        result = self.call_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Put saved menu output LEONIDA_RECORD in options.json", result.stderr)

    def test_accepts_renderer_experiment_options_without_budgeting_paths(self):
        cases = (
            {"LEONIDA_BATCH_KEPT": "0", "LEONIDA_AB": "2,LEONIDA_BATCH_KEPT"},
            {"LEONIDA_STREAM_FRONT": "1", "LEONIDA_AB": "600,LEONIDA_STREAM_FRONT"},
            {"LEONIDA_WIDE_HALF": "0"},
            {"LEONIDA_WIDE_HALF": "1"},
            {"LEONIDA_AB": "30,LEONIDA_WIDE_HALF"},
            {"LEONIDA_AB": "30,LEONIDA_STREAM_FRONT,LEONIDA_WIDE_HALF"},
            {"LEONIDA_NULL_VIEW_SOURCE": "0"},
            {"LEONIDA_NULL_VIEW_SOURCE": "1"},
            {"LEONIDA_AB": "30,LEONIDA_NULL_VIEW_SOURCE"},
            {"LEONIDA_AB": "30,LEONIDA_STREAM_FRONT,LEONIDA_NULL_VIEW_SOURCE"},
        )
        for options in cases:
            with self.subTest(options=options):
                self.options(options)
                result = self.call_preflight()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.read("effective-options.json"), options)
                self.assertEqual(self.read("space.json")["estimates"], [])

    def test_heap_span_index_is_fixed_only(self):
        option = "LEONIDA_INDEX_HEAP_SPANS"
        menu = self.source / "d3d12/leonida-settings.txt"
        defaults = {"LEONIDA_LOG": "info"}
        cases = (
            ({option: "2"}, "", f"Unattended option {option} needs 0 or 1"),
            (defaults, f"{option}=2\n", f"Saved menu setting {option} needs 0 or 1"),
            ({"LEONIDA_AB": f"30,{option}"}, "", "Unattended option LEONIDA_AB"),
            ({"LEONIDA_AB": f"30,LEONIDA_STREAM_FRONT,{option}"}, "", "Unattended option LEONIDA_AB"),
            (defaults, f"LEONIDA_AB=30,{option}\n", "Saved menu setting LEONIDA_AB"),
            ({option: "0"}, f"{option}=0\n", None),
            ({option: "1"}, f"{option}=1\n", None),
        )
        for options, contents, error in cases:
            with self.subTest(options=options, menu=contents):
                self.options(options)
                menu.write_text(contents, encoding="utf-8", newline="\n")
                result = self.call_preflight()
                if error:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(self.read("effective-options.json"), options)
                    self.assertEqual(self.read("space.json")["estimates"], [])

    def test_rejects_invalid_renderer_experiment_options(self):
        invalid = {
            "LEONIDA_COMPACT_FRAME_LOG": ("true", "01", "2", 1),
            "LEONIDA_BATCH_KEPT": ("true", "01", 1),
            "LEONIDA_STREAM_FRONT": ("true", "01", 1),
            "LEONIDA_WIDE_HALF": ("true", "01", 1),
            "LEONIDA_NULL_VIEW_SOURCE": ("true", "01", "2", "1\u00ad", 1),
            "LEONIDA_AB": (
                "0,LEONIDA_BATCH_KEPT", "1,LEONIDA_BATCH_KEPT", "601,LEONIDA_BATCH_KEPT",
                "2.0,LEONIDA_BATCH_KEPT", "inf,LEONIDA_BATCH_KEPT", "2,LEONIDA_MEMORY_DUMP",
                "2,leonida_batch_kept", "2,LEONIDA_BATCH_KEPT,LEONIDA_MEMORY_DUMP", "2,LEONIDA_BATCH_KEPT\n",
                "2,leonida_stream_front", "2,LEONIDA_BATCH_KEPT,LEONIDA_STREAM_FRONT",
                "2,LEONIDA_WIDE_HALF,LEONIDA_STREAM_FRONT", "2,LEONIDA_WIDE_HALF,LEONIDA_WIDE_HALF",
                "2,LEONIDA_BATCH_KEPT,LEONIDA_WIDE_HALF", "2,LEONIDA_STREAM_FRONT,leonida_wide_half",
                "2,LEONIDA_STREAM_FRONT,LEONIDA_WIDE_HALF,LEONIDA_BATCH_KEPT",
                "2,leonida_null_view_source", "2,LEONIDA_STREAM_FRONT,leonida_null_view_source",
                "2,LEONIDA_NULL_VIEW_SOURCE,LEONIDA_STREAM_FRONT",
                "2,LEONIDA_NULL_VIEW_SOURCE,LEONIDA_NULL_VIEW_SOURCE",
                "2,LEONIDA_NULL_VIEW_SOURCE,LEONIDA_WIDE_HALF", "2,LEONIDA_BATCH_KEPT,LEONIDA_NULL_VIEW_SOURCE",
                "2,LEONIDA_STREAM_FRONT,LEONIDA_NULL_VIEW_SOURCE,LEONIDA_WIDE_HALF",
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

    def test_compact_frame_log_is_fixed_only(self):
        option = "LEONIDA_COMPACT_FRAME_LOG"
        for value in ("0", "1"):
            with self.subTest(value=value):
                options = {option: value}
                self.options(options)
                result = self.call_preflight()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.read("effective-options.json"), options)
                self.assertEqual(self.read("space.json")["estimates"], [])
        self.options({"LEONIDA_AB": f"30,{option}"})
        result = self.call_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unattended option LEONIDA_AB", result.stderr)

    def test_accepts_write_watch_guard_options(self):
        cases = (
            {"LEONIDA_LOG": "info"},
            {"LEONIDA_PORT_GUARD": "1", "LEONIDA_PORT_GUARD_PLAN": "0"},
            {"LEONIDA_PORT_GUARD": "0", "LEONIDA_PORT_GUARD_PLAN": "1"},
        )
        for options in cases:
            with self.subTest(options=options):
                self.options(options)
                result = self.call_preflight()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.read("effective-options.json"), options)
                self.assertEqual(self.read("space.json")["estimates"], [])

    def test_accepts_fixed_page_write_modes(self):
        for value in ("0", "1", "slots", "guards", "all"):
            with self.subTest(value=value):
                options = {"LEONIDA_PAGE_WRITES": value}
                self.options(options)
                result = self.call_preflight()
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.read("effective-options.json"), options)
                self.assertEqual(self.read("space.json")["estimates"], [])

    def test_rejects_invalid_page_write_modes_and_a_b(self):
        cases = (
            ({"LEONIDA_PAGE_WRITES": "2"}, "", "Unattended option LEONIDA_PAGE_WRITES needs 0, 1, slots, guards, or all"),
            ({"LEONIDA_PAGE_WRITES": "ALL"}, "", "Unattended option LEONIDA_PAGE_WRITES needs 0, 1, slots, guards, or all"),
            ({"LEONIDA_PAGE_WRITES": 1}, "", "Unattended option LEONIDA_PAGE_WRITES needs a nonempty string"),
            ({"LEONIDA_AB": "30,LEONIDA_PAGE_WRITES"}, "", "Unattended option LEONIDA_AB"),
            ({}, "LEONIDA_PAGE_WRITES=2\n", "Saved menu setting LEONIDA_PAGE_WRITES needs 0, 1, slots, guards, or all"),
        )
        menu = self.source / "d3d12/leonida-settings.txt"
        for options, contents, error in cases:
            with self.subTest(options=options, menu=contents):
                self.options(options)
                menu.write_text(contents, encoding="utf-8", newline="\n")
                result = self.call_preflight()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse((self.attempt / "space.json").exists())

    def test_rejects_invalid_write_watch_guard_options(self):
        menu = self.source / "d3d12/leonida-settings.txt"
        for option in ("LEONIDA_PORT_GUARD", "LEONIDA_PORT_GUARD_PLAN"):
            cases = (
                ({option: "2"}, "", f"Unattended option {option} needs 0 or 1"),
                ({option: 1}, "", f"Unattended option {option} needs a nonempty string"),
                ({}, f"{option}=2\n", f"Saved menu setting {option} needs 0 or 1"),
                ({"LEONIDA_AB": f"30,{option}"}, "", "Unattended option LEONIDA_AB"),
                ({"LEONIDA_AB": f"30,LEONIDA_STREAM_FRONT,{option}"}, "", "Unattended option LEONIDA_AB"),
                ({}, f"LEONIDA_AB=30,{option}\n", "Saved menu setting LEONIDA_AB"),
            )
            for options, contents, error in cases:
                with self.subTest(option=option, options=options, menu=contents):
                    self.options(options)
                    menu.write_text(contents, encoding="utf-8", newline="\n")
                    result = self.call_preflight()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                    self.assertFalse((self.attempt / "space.json").exists())

    def test_presentation_switches_forward_fixed_options_with_no_frame_gen(self):
        fixture = self.scripts / "presentation recipe.ps1"
        fixture.write_text(
            'param($OptionsPath, $Worktree)\n'
            "$ErrorActionPreference = 'Stop'\n"
            ". (Join-Path $PSScriptRoot 'runner_options.ps1')\n"
            '$options = Read-UnattendedOptions $OptionsPath\n'
            '$launch = @{NoFrameGen=$true; More=$options}\n'
            'Add-UnattendedPresentationOptions $launch $options $Worktree\n'
            '$launch | ConvertTo-Json -Depth 3\n',
            encoding="utf-8", newline="\n",
        )
        enabled = {"LEONIDA_FSR_FRAMEGEN": "1", "LEONIDA_FULLSCREEN": "1"}
        disabled = {"LEONIDA_FSR_FRAMEGEN": "0", "LEONIDA_FULLSCREEN": "0"}
        for options in ({}, disabled, enabled):
            with self.subTest(options=options):
                self.options(options)
                result = subprocess.run(
                    [
                        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(fixture), str(self.attempt / "options.json"), str(self.source),
                    ],
                    cwd=self.root, capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                expected = {"NoFrameGen": True, "More": options}
                if options == enabled:
                    expected.update(
                        FsrFrameGen=True, Fullscreen=True,
                        FidelityFxDir=str(self.source / "d3d12/target/diag/fidelityfx"),
                    )
                self.assertEqual(json.loads(result.stdout), expected)

    def test_presentation_switches_reject_invalid_fixed_values_and_a_b(self):
        for option in ("LEONIDA_FSR_FRAMEGEN", "LEONIDA_FULLSCREEN"):
            for options in ({option: "2"}, {"LEONIDA_AB": f"30,{option}"}):
                with self.subTest(options=options):
                    self.options(options)
                    result = self.call_preflight()
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"Unattended option {next(iter(options))}", result.stderr)
                    self.assertFalse((self.attempt / "space.json").exists())

    def test_validates_saved_renderer_experiment_options(self):
        self.options({"LEONIDA_LOG": "info"})
        menu = self.source / "d3d12/leonida-settings.txt"
        invalid = (
            ("LEONIDA_BATCH_KEPT", "yes"),
            ("LEONIDA_WIDE_HALF", "yes"),
            ("LEONIDA_NULL_VIEW_SOURCE", "2"),
            ("LEONIDA_AB", "30,LEONIDA_RECORD"),
            ("LEONIDA_AB", "30,LEONIDA_WIDE_HALF,LEONIDA_STREAM_FRONT"),
            ("LEONIDA_AB", "30,LEONIDA_NULL_VIEW_SOURCE,LEONIDA_STREAM_FRONT"),
        )
        for option, value in invalid:
            with self.subTest(option=option, value=value):
                menu.write_text(f"{option}={value}\n", encoding="utf-8", newline="\n")
                result = self.call_preflight()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"Saved menu setting {option}", result.stderr)
                self.assertFalse((self.attempt / "space.json").exists())
        for contents in (
            "LEONIDA_BATCH_KEPT=0\nLEONIDA_AB=30,LEONIDA_STREAM_FRONT,LEONIDA_WIDE_HALF\n",
            "LEONIDA_NULL_VIEW_SOURCE=1\nLEONIDA_AB=30,LEONIDA_STREAM_FRONT,LEONIDA_NULL_VIEW_SOURCE\n",
        ):
            with self.subTest(contents=contents):
                menu.write_text(contents, encoding="utf-8", newline="\n")
                result = self.call_preflight()
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_accepts_only_classic_for_explicit_input_layout(self):
        self.options({"LEONIDA_KBM": "CLASSIC"})
        result = self.call_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unattended option LEONIDA_KBM needs classic", result.stderr)
        self.options({"LEONIDA_KBM": "classic"})
        menu = self.source / "d3d12/leonida-settings.txt"
        menu.write_text("LEONIDA_KBM=other\n", encoding="utf-8", newline="\n")
        result = self.call_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Saved menu setting LEONIDA_KBM needs classic", result.stderr)
        menu.write_text("LEONIDA_KBM=classic\n", encoding="utf-8", newline="\n")
        result = self.call_preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.read("effective-options.json")["LEONIDA_KBM"], "classic")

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
                start_system_gib=0, start_work_gib=0, time_limit_minutes=90,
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
    def run_monitor(self, attempt, expected_reason="Storage stop:", **floors):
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
            self.assertIn(expected_reason, (attempt / "end.txt").read_text(encoding="utf-8"))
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

    def test_deadline_uses_default_and_earlier_absolute_stop(self):
        from monitor import run_deadline

        born = (11_644_473_600 + 100) * 10_000_000
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            manifest = attempt / "space.json"
            stop = attempt / "stop-at.txt"
            manifest.write_text("{}", encoding="utf-8", newline="\n")
            self.assertEqual(run_deadline(attempt, born), (1300, "20 minute limit"))
            manifest.write_text('{"time_limit_minutes":90}', encoding="utf-8", newline="\n")
            self.assertEqual(run_deadline(attempt, born), (5500, "90 minute limit"))
            stop.write_text("2000.5\n", encoding="utf-8", newline="\n")
            self.assertEqual(run_deadline(attempt, born), (2000.5, "configured stop time"))
            stop.write_text("6000\n", encoding="utf-8", newline="\n")
            self.assertEqual(run_deadline(attempt, born), (5500, "90 minute limit"))

    def test_invalid_or_elapsed_deadline_stops_before_readiness(self):
        cases = (
            (True, "100", "Invalid run deadline: time_limit_minutes"),
            (90, "NaN", "Invalid run deadline: stop-at.txt"),
            (90, "100", "stopped before launch"),
        )
        for minutes, stop, reason in cases:
            with self.subTest(minutes=minutes, stop=stop), tempfile.TemporaryDirectory() as directory:
                attempt = Path(directory)
                (attempt / "stop-at.txt").write_text(stop, encoding="utf-8", newline="\n")
                self.run_monitor(attempt, expected_reason=reason, time_limit_minutes=minutes)
                self.assertFalse((attempt / "guard-ready").exists())


if __name__ == "__main__":
    unittest.main()

"""tools/game_run_summary.py on synthetic run folders: counts, endings, masked categories, and no log text printed.

    python -I tests/test_game_run_summary.py

Each test writes a small run folder (stderr.log, boot.jsonl, exit_code, seconds) by hand; no game files, no Wine,
no GPU.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import game_run_summary as summary

# A line the summary must never print: it stands for text the title itself would put in a log.
SECRET = "Synthetic Title Text 42"

STDERR = [
    "[rt] loader: mapped 7 modules",
    "[rt] audio: serving the silent output endpoint (LEONIDA_AUDIO=silent): 48 kHz float 7.1, every sample discarded",
    "[d3d12-trace] #1 ID3D12Device::CreateCommandQueue ok",
    "[d3d12-trace] #2 ID3D12Device::CreateHeap failed",
    "[d3d12-trace] #3 ID3D12Device::CreateHeap failed",
    "[d3d12-trace] #4 SetMarker/BeginEvent with unknown metadata unsupported",
    "[d3d12-trace] #5 XboxID3D12CommandQueue::PresentX ok",
    "[d3d12-trace] #6 XboxID3D12CommandQueue::PresentX ok",
    "[d3d12-trace] #7 XboxID3D12CommandQueue::Slot40 console-only",
    "[rt] slot 31: 12 pages at 0x1f000",
    "[rt] slot 32: 3 pages",
    f"[rt] game dialog: {SECRET}",
    f"[rt] {SECRET}, said the title; with a colon: here",
    "[rt] present: pacing summary frames=2 samples=2 target_us=16666 mean_us=16666.0 drift_us=+0.0 p50_us=1 "
    "p95_us=1 p99_us=1 latency_samples=0 latency_p50_us=0 latency_p95_us=0 latency_p99_us=0",
    SECRET,
]
STARTUP = [
    {"seq": 1, "t": 0.0, "kind": "trace_open", "pid": 1},
    {"seq": 2, "kind": "debug_string", "text": SECRET},
    {"seq": 3, "kind": "exception", "code": "0xc0000005", "at": "game.exe+0x1234", "access": "read",
     "address": "0x10"},
    {"seq": 4, "kind": "exception", "code": "0x406d1388", "at": SECRET},
    {"seq": 5, "kind": "file_open_failed", "path": SECRET, "error": 2, "caller": "game.exe+0x10"},
]


class GameRunSummaryTest(unittest.TestCase):
    def run_folder(self, stderr=STDERR, startup=STARTUP, exit_code=None, seconds=None, memory_peak=None,
                   tail=""):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = tmp.name
        with open(os.path.join(run, "stderr.log"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(stderr) + "\n")
        with open(os.path.join(run, "boot.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(e) + "\n" for e in startup) + tail)
        for name, value in (("exit_code", exit_code), ("seconds", seconds), ("memory_peak", memory_peak)):
            if value is not None:
                with open(os.path.join(run, name), "w", encoding="utf-8", newline="\n") as f:
                    f.write(f"{value}\n")
        return run

    def printed(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(summary.main(list(argv)), 0)
        return out.getvalue()

    def test_counts(self):
        s = summary.summarize(self.run_folder(exit_code=124, seconds=121), limit_seconds=120)
        self.assertEqual(s["seconds"], 121)
        self.assertEqual(s["d3d12_calls"], 7)
        self.assertEqual(s["d3d12_outcomes"], {"failed": 2, "ok": 3, "unsupported": 1, "console-only": 1})
        self.assertEqual(s["presents"], 2)
        self.assertEqual(s["presents_by_method"], {"XboxID3D12CommandQueue::PresentX ok": 2})
        self.assertEqual(s["paced_frames"], 2)
        self.assertEqual(s["failing_calls"]["failed"], {"total": 2, "methods": 1,
                                                        "top": {"ID3D12Device::CreateHeap": 2}})
        self.assertEqual(s["failing_calls"]["unsupported"]["top"], {"SetMarker/BeginEvent with unknown metadata": 1})
        self.assertEqual(s["silent_audio_endpoint"], 1)
        self.assertEqual(s["exceptions"], 2)
        self.assertEqual(s["exception_codes"], {"0xc0000005": 1, "0x406d1388": 1})
        self.assertEqual(s["last_exception"], {"code": "0x406d1388", "at": None})
        self.assertEqual(s["startup_events"], {"exception": 2, "trace_open": 1, "debug_string": 1,
                                               "file_open_failed": 1})

    def test_memory_peak_is_printed_in_gib_and_absent_is_no_line(self):
        run = self.run_folder(exit_code=0, memory_peak=25316786176)
        self.assertEqual(summary.summarize(run)["memory_peak_bytes"], 25316786176)
        self.assertIn("cgroup memory peak: 23.6 GiB (the run's scope, else the caller cgroup's lifetime peak)",
                      self.printed(run))
        run = self.run_folder(exit_code=0)
        self.assertIsNone(summary.summarize(run)["memory_peak_bytes"])
        self.assertNotIn("memory peak", self.printed(run))

    def test_categories_mask_numbers_and_hide_free_text(self):
        s = summary.summarize(self.run_folder())
        self.assertEqual(s["rt_lines"], 7)
        self.assertEqual(s["rt_categories"], {"slot #": 2, "loader": 1, "audio": 1, "game dialog": 1,
                                              "(other)": 1, "present": 1})
        self.assertEqual(summary.rt_category("pool 0x1f00 stats: x"), "pool # stats")
        self.assertEqual(summary.rt_category("no colon at all"), "(other)")
        self.assertEqual(summary.rt_category("d3d12_xs: x"), "d3d12_xs")

    def test_endings(self):
        cases = [
            (dict(exit_code=124), [], "time limit (120 s) reached, stopped (exit 124)"),
            (dict(exit_code=137), [], "time limit (120 s) reached, stopped (exit 137)"),
            (dict(exit_code=124, seconds=120), [], "time limit (120 s) reached, stopped (exit 124)"),
            (dict(exit_code=124, seconds=4), [{"kind": "exit", "code": 124}],
             "guest returned 124 (process exit 124)"),
            (dict(exit_code=137, seconds=4), [], "process exit 137 (0x00000089), no exit event"),
            (dict(exit_code=0), [{"kind": "exit", "code": 3}], "guest returned 3 (process exit 0)"),
            (dict(exit_code=1), [{"kind": "error", "what": SECRET}], "loader error event (process exit 1)"),
            (dict(exit_code=3), [{"kind": "exception", "code": "0x80000003", "at": "game.exe+0x1234"}],
             "title breakpoint (process exit 3)"),
            (dict(exit_code=3), [{"kind": "exit", "code": 3},
                                 {"kind": "exception", "code": "0x80000003", "at": "game.exe+0x1234"}],
             "title breakpoint (process exit 3)"),
            (dict(exit_code=3), [], "process exit 3 (0x00000003), no exit event"),
            (dict(exit_code=3), [{"kind": "exception", "code": "0x80000003", "at": "game.exe+0x1234"},
                                 {"kind": "int3_skipped", "at": "game.exe+0x1234"}],
             "process exit 3 (0x00000003), no exit event"),
            (dict(exit_code=-1073741819), [], "process exit -1073741819 (0xc0000005), no exit event"),
            (dict(), [], "no exit code recorded"),
        ]
        for files, events, want in cases:
            with self.subTest(want=want):
                run = self.run_folder(startup=[{"kind": "trace_open"}] + events, **files)
                self.assertIn(want, summary.summarize(run, limit_seconds=120)["end"])

    def test_device_lost_names_the_end_before_the_title_breakpoint(self):
        lost = ("[rt] vulkan: the device was lost (vkWaitSemaphores in the fence dispatcher returned "
                "VK_ERROR_DEVICE_LOST); its fences now read UINT64_MAX and device calls return DXGI_ERROR_DEVICE_REMOVED")
        run = self.run_folder(
            stderr=STDERR + [lost], exit_code=3,
            startup=[{"kind": "trace_open"},
                     {"kind": "exception", "code": "0x80000003", "at": "game.exe+0x1234"}])
        s = summary.summarize(run)
        self.assertEqual(s["end"], "device lost (process exit 3)")
        self.assertNotIn("title breakpoint", s["end"])

    def test_device_lost_does_not_override_a_guest_exit_or_time_limit(self):
        lost = ("[rt] vulkan: the device was lost (vkWaitSemaphores in the fence dispatcher returned "
                "VK_ERROR_DEVICE_LOST); its fences now read UINT64_MAX and device calls return DXGI_ERROR_DEVICE_REMOVED")
        for files, events, want in (
                (dict(exit_code=0), [{"kind": "exit", "code": 0}], "guest returned 0"),
                (dict(exit_code=124, seconds=10), [], "time limit (10 s) reached")):
            with self.subTest(want=want):
                run = self.run_folder(stderr=STDERR + [lost], startup=[{"kind": "trace_open"}] + events, **files)
                self.assertIn(want, summary.summarize(run, limit_seconds=10)["end"])

    def test_title_breakpoint_survives_a_later_exception_and_accepts_a_bare_code(self):
        for code in ("0x80000003", "0X80000003", "80000003"):
            with self.subTest(code=code):
                run = self.run_folder(exit_code=3, startup=[
                    {"kind": "trace_open"},
                    {"kind": "exception", "code": code, "at": "game.exe+0x1234"},
                    {"kind": "exception", "code": "0xc0000005", "at": "game.exe+0x1234"}])
                self.assertEqual(summary.summarize(run)["end"], "title breakpoint (process exit 3)")

    def test_a_later_breakpoint_survives_an_earlier_skipped_one(self):
        a = {"kind": "exception", "code": "0x80000003", "at": "game.exe+0x1111"}
        b = {"kind": "exception", "code": "0x80000003", "at": "game.exe+0x2222"}
        skip_a = {"kind": "int3_skipped", "at": "game.exe+0x1111", "skip": 1}
        for events, want in (
                ([a, skip_a], "process exit 3"),
                ([a, skip_a, b], "title breakpoint"),
                ([a, skip_a, a], "title breakpoint")):
            with self.subTest(want=want, count=len(events)):
                run = self.run_folder(exit_code=3,
                                      startup=[{"kind": "trace_open"}] + events)
                self.assertIn(want, summary.summarize(run)["end"])

    def test_a_truncated_trace_line_is_counted_not_fatal(self):
        s = summary.summarize(self.run_folder(tail='{"kind": "excep'))
        self.assertEqual(s["startup_bad_lines"], 1)
        self.assertEqual(s["exceptions"], 2)

    def test_an_empty_folder_gives_zero_counts(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        text = self.printed(tmp.name)
        self.assertIn("D3D12 calls traced: 0 (none)", text)
        self.assertIn("silent audio endpoint: not seen", text)

    def test_the_printed_report_never_quotes_the_logs(self):
        run = self.run_folder(exit_code=124, seconds=121)
        for argv in ([run, "--limit-seconds", "120"], [run, "--json"]):
            with self.subTest(argv=argv[1:]):
                text = self.printed(*argv)
                self.assertNotIn("Synthetic", text)
                self.assertNotIn("12 pages", text)
                self.assertNotIn("said the title", text)
        text = self.printed(run, "--limit-seconds", "120")
        self.assertIn("run time: 121 s; end: time limit (120 s) reached", text)
        self.assertIn("presents: 2 (XboxID3D12CommandQueue::PresentX ok: 2); pacing summary frames 2", text)
        self.assertIn("failed: 2 -> ID3D12Device::CreateHeap 2", text)
        self.assertIn("silent audio endpoint: served (1 lines)", text)
        self.assertIn("last: 0x406d1388 at (location not printed)", text)
        self.assertEqual(json.loads(self.printed(run, "--json"))["presents"], 2)

    def test_top_limits_the_methods_listed(self):
        lines = [f"[d3d12-trace] #{i} M{i % 5}::Call failed" for i in range(1, 21)]
        text = self.printed(self.run_folder(stderr=lines), "--top", "2")
        self.assertIn("failed: 20 -> ", text)
        self.assertIn("(+3 more methods)", text)

    def test_bad_arguments_fail(self):
        for argv in (["/nonexistent/run/folder"], [HERE, "--top", "0"], [HERE, "--limit-seconds", "0"],
                     [HERE, "--limit-seconds", "-5"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    summary.main(argv)
                self.assertEqual(raised.exception.code, 2)

    def test_utf8_bom_exit_code_and_seconds_are_parsed(self):
        run = self.run_folder(startup=[{"kind": "trace_open"}])
        with open(os.path.join(run, "exit_code"), "w", encoding="utf-8-sig", newline="\n") as f:
            f.write("124\n")
        with open(os.path.join(run, "seconds"), "w", encoding="utf-8-sig", newline="\n") as f:
            f.write("60\n")
        s = summary.summarize(run, limit_seconds=60)
        self.assertEqual(s["exit_code"], 124)
        self.assertEqual(s["seconds"], 60)
        self.assertIn("time limit (60 s) reached", s["end"])

    def test_deeply_nested_boot_jsonl_line_is_counted_as_bad(self):
        run = self.run_folder(startup=[{"kind": "trace_open"}], tail='{"kind": "error"}\n')
        real_loads = summary.json.loads

        def flaky_loads(line, *args, **kwargs):
            if '"error"' in line:
                raise RecursionError("maximum recursion depth exceeded")
            return real_loads(line, *args, **kwargs)

        with mock.patch.object(summary.json, "loads", side_effect=flaky_loads):
            s = summary.summarize(run)
        self.assertEqual(s["startup_bad_lines"], 1)
        self.assertEqual(s["startup_events"], {"trace_open": 1})

    def test_lines_handles_oserror_on_second_open(self):
        real_open = open
        calls = 0

        def flaky_open(path, *args, **kwargs):
            nonlocal calls
            if str(path).endswith("stderr.log"):
                calls += 1
                if calls == 2:
                    raise OSError("vanished")
            return real_open(path, *args, **kwargs)

        run = self.run_folder()
        with mock.patch("builtins.open", side_effect=flaky_open):
            self.assertEqual(list(summary._lines(os.path.join(run, "stderr.log"))), [])

    def test_non_ascii_stdout_is_safe_under_redirected_io(self):
        run = self.run_folder()
        with open(os.path.join(run, "stderr.log"), "a", encoding="utf-8", newline="\n") as f:
            f.write("[d3d12-trace] #99 Custom\u2603Method failed\n")
        proc = subprocess.run(
            [sys.executable, "-I", os.path.join(ROOT, "tools", "game_run_summary.py"), run],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue("Custom?Method" in proc.stdout or "Custom\u2603Method" in proc.stdout, proc.stdout)


if __name__ == "__main__":
    unittest.main()

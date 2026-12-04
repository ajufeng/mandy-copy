"""tools/leonida_launcher.py: the launcher's play log of every PLAY (LAUNCHER-PLAY-LOG), and Copy info
finding it. No game data, nothing started: the play script is a fake child.

    python -I tests/test_launcher_play_log.py -v
"""
import io
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bug_report_info as info  # noqa: E402
import leonida_launcher as launcher  # noqa: E402


def settings(**changes):
    value = dict(launcher.DEFAULTS, game_dir="D:/Games/TheGame")
    value.update(changes)
    return value


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


class LaunchLogTests(unittest.TestCase):
    def test_the_name_holds_the_time_and_the_process(self):
        now = time.mktime((2026, 12, 4, 13, 5, 9, 0, 0, -1))
        name = launcher.launch_log_name(now, 4242)
        self.assertEqual(name, "play-launcher-20261204-130509-4242.log")
        self.assertTrue(info.PLAY_LOG.match(name))
        self.assertEqual(info.launch_started(name), now)

    def test_an_early_failure_leaves_the_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = os.path.join(tmp, "logs")
            log = launcher.LaunchLog.start(logs, ["Mandy launcher play log", "Branch: main"])
            log.fail("Choose the game folder in Settings first.")
            self.assertTrue(log.closed)
            log.note("after the end")   # nothing: the file is closed
            text = read(log.path)
        self.assertTrue(text.startswith("Mandy launcher play log\nBranch: main\n"))
        self.assertIn("Result: error: the game did not start: Choose the game folder in Settings first.\n", text)
        self.assertNotIn("after the end", text)
        self.assertNotIn("\r", text)

    def test_the_exit_code_ends_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = launcher.LaunchLog.start(tmp, ["head"])
            log.output("No leonida.exe. Build it first (scripts\\build-nvidia.ps1).\r\n")
            log.exited(3221226505)
            text = read(log.path)
        self.assertIn("No leonida.exe. Build it first", text)
        self.assertTrue(text.endswith("Result: error: exit code 3221226505 (0xC0000409)\n"), text)

    def test_home_folders_are_scrubbed(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = launcher.LaunchLog.start(tmp, [r"Command: powershell -File C:\Users\Some One\leonida\play.ps1"])
            log.output("log: C:/Users/someone/AppData/Local/Leonida/logs/play-1204-130509.log\n")
            log.close()
            text = read(log.path)
        self.assertNotIn("Some One", text)
        self.assertNotIn("someone", text)
        self.assertIn(r"%USERPROFILE%\leonida\play.ps1", text)

    def test_the_output_is_capped(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launcher, "LAUNCH_LOG_OUTPUT_BYTES", 100):
            log = launcher.LaunchLog.start(tmp, [])
            for _ in range(20):
                log.output("x" * 20 + "\n")
            log.exited(0)
            text = read(log.path)
        self.assertLess(len(text), 300)
        self.assertIn("(output cut here", text)
        self.assertTrue(text.endswith("Result: exit code 0\n"))

    def test_only_the_newest_of_ours_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(12):
                Path(tmp, f"play-launcher-202612{i + 1:02d}-000000-1.log").write_text("old\n")
            Path(tmp, "play-0101-000000.log").write_text("runtime\n")   # the runtime's: play-nvidia.ps1 prunes it
            log = launcher.LaunchLog.start(tmp, ["new"], now=time.mktime((2027, 1, 1, 0, 0, 0, 0, 0, -1)), pid=7)
            log.close()
            names = sorted(os.listdir(tmp))
        ours = [n for n in names if n.startswith("play-launcher-")]
        self.assertEqual(len(ours), launcher.LAUNCH_LOGS_KEPT)
        self.assertIn("play-launcher-20270101-000000-7.log", ours)
        self.assertNotIn("play-launcher-20261201-000000-1.log", ours)
        self.assertIn("play-0101-000000.log", names)

    def test_an_unwritable_folder_gives_no_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = os.path.join(tmp, "file")
            Path(blocker).write_text("x")
            self.assertIsNone(launcher.LaunchLog.start(os.path.join(blocker, "logs"), ["x"]))

    def test_the_header(self):
        lines = launcher.launch_log_header(settings(language="fr", dred=True), repo=tempfile.gettempdir(),
                                           channel="main", now=0)
        text = "\n".join(lines)
        self.assertIn("Channel: main", text)
        self.assertIn("Commit: zip copy", text)   # no .git there
        self.assertIn("LEONIDA_LANGUAGE=fr", text)
        self.assertIn("LEONIDA_D3D12_DRED=1", text)
        self.assertIn("Started: ", text)


class BugReportFindsItTests(unittest.TestCase):
    """Copy info for a bug report reads the launcher's log when the runtime wrote none for the last start."""

    def test_a_failed_start_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp, "play-1201-120000.log")
            old.write_text("ERROR old run of another day\n")
            os.utime(old, (time.time() - 86400, time.time() - 86400))
            log = launcher.LaunchLog.start(tmp, ["Mandy launcher play log"])
            log.output("No leonida.exe. Build it first.\n")
            log.exited(1)
            self.assertEqual(info.newest_play_log(tmp), log.path)
            self.assertEqual(info.launch_result(log.path), "error: exit code 1 <removed>")
            report = launcher.bug_report_text(settings(), repo=tmp, logs=tmp, windows=False,
                                              git=lambda *a: None, system="Windows 11", card={"nvidia": True})
        self.assertIn("Last start: error: exit code 1", report)
        self.assertIn("error: exit code 1", report.split("Last errors of the newest play log:")[1])
        self.assertNotIn("no play log found", report)
        self.assertNotIn("old run", report)

    def test_the_runtime_log_of_the_same_start_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = launcher.LaunchLog.start(tmp, ["Mandy launcher play log"], now=time.time() - 5)
            runtime = Path(tmp, "play-1204-130510.log")
            runtime.write_text("leonida_gpu::host: ERROR device removed 0x887A0005\n")
            log.exited(1)   # written last: the launcher's log is the newer file
            self.assertEqual(info.newest_play_log(tmp), str(runtime))
            report = launcher.bug_report_text(settings(), repo=tmp, logs=tmp, windows=False,
                                              git=lambda *a: None, system="Windows 11", card={"nvidia": True})
        self.assertIn("device removed 0x887A0005", report)
        self.assertIn("Last start: error: exit code 1", report)

    def test_an_older_runtime_log_does_not_hide_a_new_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp, "play-1203-100000.log")
            runtime.write_text("ERROR yesterday\n")
            os.utime(runtime, (time.time() - 3600, time.time() - 3600))
            log = launcher.LaunchLog.start(tmp, ["x"])
            log.fail("could not start the script: [WinError 2]")
            self.assertEqual(info.newest_play_log(tmp), log.path)

    def test_without_any_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(info.newest_logs(tmp), (None, None))
            self.assertIsNone(info.newest_play_log(tmp))
            self.assertIsNone(info.launch_result(None))


class Child:
    """A finished play script that printed `out` and ended with `code`."""

    def __init__(self, out, code):
        self.stdout = io.BytesIO(out)
        self.code = code
        self.pid = 0

    def wait(self, timeout=None):
        return self.code

    def poll(self):
        return self.code


class WindowTests(unittest.TestCase):
    """PLAY in the window (Tk withdrawn): the log is there from the first step, whatever stops the start."""

    def window(self, body, game_dir=""):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is unavailable")
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(self.close, root)
        root.withdraw()
        result = {}

        def loop():
            app = root.report_callback_exception.__self__
            result["body"] = body(app, root)

        with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as repo:
            logs = os.path.join(data, "logs")
            with (patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop", loop),
                  patch.object(launcher, "REPO", repo),
                  patch.object(launcher, "logs_dir", return_value=logs),
                  patch.object(launcher, "save_settings"),
                  patch.object(launcher, "load_settings", return_value=settings(data_dir=data, game_dir=game_dir,
                                                                                 language="fr")),
                  patch.dict(launcher.STRINGS, {}, clear=True),
                  patch.object(launcher, "update_status", return_value={"kind": "current", "behind": 0}),
                  patch.object(launcher, "rail_version", return_value="main aaa"),
                  patch.object(launcher, "graphics_cards", return_value=[]),
                  patch("tkinter.messagebox.showwarning"), patch("tkinter.messagebox.showinfo"),
                  patch("tkinter.messagebox.showerror") as showerror):
                self.assertEqual(launcher.run_gui(), 0, showerror.call_args)
                names = sorted(os.listdir(logs)) if os.path.isdir(logs) else []
                result["logs"] = [read(os.path.join(logs, n)) for n in names]
        return result

    @staticmethod
    def close(root):
        try:
            for pending in root.tk.splitlist(root.tk.call("after", "info")):
                root.after_cancel(pending)
            root.destroy()
        except Exception:
            pass

    @staticmethod
    def until(root, done, seconds=10.0):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            root.update()
            time.sleep(0.01)
        return done()

    def test_no_game_folder(self):
        def body(app, root):
            with patch.object(app, "missing_now", return_value=[]), \
                    patch.object(app, "choose_game_folder", return_value=False):
                app.play()
            return app.play_log
        result = self.window(body)
        self.assertIsNone(result["body"])
        self.assertEqual(len(result["logs"]), 1)
        text = result["logs"][0]
        self.assertTrue(text.startswith("Mandy launcher play log\n"), text)
        self.assertIn("LEONIDA_LANGUAGE=fr", text)
        self.assertIn("Result: error: the game did not start: no game folder holding game_scarlett_master.exe", text)

    def test_missing_build_tools(self):
        def body(app, root):
            with patch.object(app, "missing_now", return_value=["Rust"]), \
                    patch.object(launcher, "runtime_built", return_value=False), \
                    patch.object(app, "install_deps"):
                app.play()
        result = self.window(body)
        self.assertIn("Result: error: the game did not start:", result["logs"][0])
        self.assertIn("(missing: Rust)", result["logs"][0])

    def test_the_script_fails_before_the_game(self):
        def body(app, root):
            child = Child(b"No C:\\Users\\Some One\\leonida\\d3d12\\target\\diag\\leonida.exe. Build it first.\r\n", 1)
            with patch.object(app, "missing_now", return_value=[]), \
                    patch.object(launcher, "game_exe_present", return_value=True), \
                    patch.object(launcher, "needed_files", return_value=[]), \
                    patch.object(launcher, "spawn", return_value=child):
                app.play()
                self.assertTrue(self.until(root, lambda: app.process is None))
        result = self.window(body, game_dir="D:/Games/TheGame")
        text = result["logs"][0]
        self.assertIn("Command: powershell", text) if launcher.WINDOWS else self.assertIn("Command: ", text)
        self.assertIn("LEONIDA_LANGUAGE", text.split("Command: ")[1])
        self.assertIn("Build it first.", text)
        self.assertNotIn("Some One", text)
        self.assertTrue(text.endswith("Result: error: exit code 1 (0x00000001)\n"), text)

    def test_the_script_cannot_be_started(self):
        def body(app, root):
            with patch.object(app, "missing_now", return_value=[]), \
                    patch.object(launcher, "game_exe_present", return_value=True), \
                    patch.object(launcher, "needed_files", return_value=[]), \
                    patch.object(launcher, "spawn", side_effect=FileNotFoundError(2, "not found", "powershell")):
                app.play()
            return app.play_log
        result = self.window(body, game_dir="D:/Games/TheGame")
        self.assertIsNone(result["body"])
        self.assertIn("Result: error: the game did not start: could not start the script:", result["logs"][0])


if __name__ == "__main__":
    unittest.main()

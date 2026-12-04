"""tools/leonida_launcher.py: the in-game F1 menu's file and the launcher's Settings kept the same (sync_menu, the
rule above it). Temp folders only: no game data, no real launcher.json, no network.

    python -I tests/test_launcher_menu_sync.py -v
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402

NVIDIA = {"known": True, "nvidia": True, "vendor": "nvidia", "vram": 0}
AMD = {"known": True, "nvidia": False, "vendor": "amd", "vram": 0}
HEADER = b"# Saved by the F1 menu; play.ps1 applies these after its own settings (an empty value: unset).\r\n"


def settings(**changes):
    return launcher.normalise(dict(launcher.DEFAULTS, **changes))


class Repo:
    """A temp copy with a d3d12 folder; the menu file written and read as bytes."""

    def __init__(self, folder):
        self.path = folder
        os.makedirs(os.path.join(folder, "d3d12"), exist_ok=True)

    @property
    def file(self):
        return launcher.menu_file(self.path)

    def write(self, raw: bytes, mtime: float | None = None):
        with open(self.file, "wb") as f:
            f.write(raw)
        if mtime is not None:
            os.utime(self.file, (mtime, mtime))

    def read(self) -> bytes:
        with open(self.file, "rb") as f:
            return f.read()


class MenuToLauncherTests(unittest.TestCase):
    """What the F1 file says, taken into the launcher's settings."""

    def test_every_shared_setting_is_taken_when_the_menu_is_newer(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            repo.write(HEADER + b"LEONIDA_MENU_CONSOLE=series-s\r\nLEONIDA_FRAME_GEN=3\r\nLEONIDA_HW_RT=1\r\n"
                       b"LEONIDA_ASPECT=21:9\r\nLEONIDA_PRESENT_SCALE=stretch\r\nLEONIDA_UPSCALE=stretch\r\n"
                       b"LEONIDA_MENU_SMOOTH_MOTION=1\r\nLEONIDA_FPS_CAP=60\r\n")
            before = repo.read()
            got = launcher.sync_menu(settings(), tmp, NVIDIA)
            self.assertEqual(repo.read(), before)   # nothing written back: they agree now
        s = got["settings"]
        self.assertEqual(got["error"], "")
        self.assertEqual(sorted(got["taken"]), sorted(launcher.MENU_SYNC_KEYS))
        self.assertEqual(got["written"], [])
        self.assertTrue(s["series_s"])
        self.assertFalse(s["series_x"])
        self.assertEqual((s["frame_gen"], s["no_frame_gen"], s["fsr_frame_gen"]), (3, False, False))
        self.assertTrue(s["hardware_rt"])
        self.assertEqual((s["aspect"], s["present_scale"]), ("21:9", "stretch"))
        self.assertFalse(s["dlss"])
        self.assertTrue(s["smooth_motion"])
        # The times kept are the file's, so the next pass sees nothing newer on either side.
        self.assertEqual(set(launcher.menu_sync_times(s)), set(launcher.MENU_SYNC_KEYS))
        again = launcher.decide_menu_sync(s, launcher.read_menu_file(tmp)[0], time.time(), NVIDIA)
        self.assertEqual(again[1:], ({}, [], []))
        # The launcher's console is the menu's: effective_console says the same.
        self.assertEqual(launcher.effective_console(s, {"LEONIDA_MENU_CONSOLE": "series-s"}, True), "series-s")

    def test_values_settings_has_no_choice_for_are_left_with_the_note(self):
        menu = {"LEONIDA_BVH_BUILDER": "1", "LEONIDA_PRESENT_SCALE": "weird", "LEONIDA_MENU_CONSOLE": "xbox"}
        new, writes, taken, written = launcher.decide_menu_sync(settings(), menu, time.time(), NVIDIA)
        self.assertEqual((taken, writes, written), ([], {}, []))
        self.assertEqual(new, settings())
        self.assertEqual(launcher.menu_note("rt", menu, new), "F1 menu: Ray tracing (real lighting): On")
        self.assertEqual(launcher.menu_note("profile", menu, new), "F1 menu: xbox")

    def test_frame_generation_and_upscaler_values(self):
        s = settings()
        self.assertEqual(launcher.menu_to_launcher("fg_mode", {"LEONIDA_FSR_FRAMEGEN": "1"}, s),
                         {"fsr_frame_gen": True, "no_frame_gen": False})
        self.assertEqual(launcher.menu_to_launcher("fg_mode", {"LEONIDA_FRAME_GEN": ""}, s),
                         {"fsr_frame_gen": False, "no_frame_gen": True})
        self.assertEqual(launcher.menu_to_launcher("fg_mode", {"LEONIDA_FSR_FRAMEGEN": ""}, s), {"fsr_frame_gen": False})
        self.assertIsNone(launcher.menu_to_launcher("fg_mode", {"LEONIDA_FRAME_GEN": "9"}, s))
        # The game's own upscaler is DLSS on with Auto on Series X, nothing on Series S or with a mode.
        self.assertEqual(launcher.menu_to_launcher("dlss", {"LEONIDA_UPSCALE": ""}, s), {"dlss": True})
        self.assertIsNone(launcher.menu_to_launcher("dlss", {"LEONIDA_UPSCALE": ""}, settings(series_s=True)))
        self.assertIsNone(launcher.menu_to_launcher("dlss", {"LEONIDA_UPSCALE": ""}, settings(dlss_mode="quality")))


class LauncherToMenuTests(unittest.TestCase):
    """A change made in the launcher, written into the F1 file."""

    def test_a_change_updates_its_lines_and_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            repo.write(HEADER + b"LEONIDA_RELAY=1\r\nLEONIDA_FRAME_GEN=2\r\n# a note of the player's\r\n"
                       b"LEONIDA_FPS_CAP=60\r\nLEONIDA_FRAME_GEN=4\r\n", mtime=time.time() - 60)
            s = settings(no_frame_gen=True)
            got = launcher.sync_menu(s, tmp, NVIDIA, changed=["fg_mode"])
            self.assertEqual(got["written"], ["fg_mode"])
            self.assertEqual(repo.read(), HEADER + b"LEONIDA_RELAY=1\r\nLEONIDA_FRAME_GEN=\r\n"
                                                   b"# a note of the player's\r\nLEONIDA_FPS_CAP=60\r\n"
                                                   b"LEONIDA_FSR_FRAMEGEN=\r\n")
            self.assertEqual([n for n in os.listdir(os.path.join(tmp, "d3d12"))], [launcher.MENU_FILE])
        self.assertIn("fg_mode", launcher.menu_sync_times(got["settings"]))
        self.assertEqual(got["menu"]["LEONIDA_FRAME_GEN"], "")

    def test_line_endings_and_byte_order_mark_are_the_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            repo.write(b"\xef\xbb\xbfLEONIDA_ASPECT=21:9\nLEONIDA_PANEL=1\n")
            launcher.write_menu_settings({"LEONIDA_ASPECT": "32:9", "LEONIDA_MENU_CONSOLE": "series-x"}, tmp)
            self.assertEqual(repo.read(), b"\xef\xbb\xbfLEONIDA_ASPECT=32:9\nLEONIDA_PANEL=1\n"
                                          b"LEONIDA_MENU_CONSOLE=series-x\n")
            # Nothing to change: the file is not written again (its time stays).
            os.utime(repo.file, (1_000_000, 1_000_000))
            self.assertFalse(launcher.write_menu_settings({"LEONIDA_ASPECT": "32:9"}, tmp))
            self.assertEqual(os.stat(repo.file).st_mtime, 1_000_000)
            # A line taken out (None) goes; the others stay.
            self.assertTrue(launcher.write_menu_settings({"LEONIDA_ASPECT": None}, tmp))
            self.assertEqual(repo.read(), b"\xef\xbb\xbfLEONIDA_PANEL=1\nLEONIDA_MENU_CONSOLE=series-x\n")

    def test_a_new_file_is_the_menus_own_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            self.assertFalse(launcher.write_menu_settings({"LEONIDA_UPSCALE": None}, tmp))
            self.assertFalse(os.path.exists(repo.file))
            launcher.sync_menu(settings(series_s=True), tmp, NVIDIA, changed=["profile"])
            self.assertEqual(repo.read(), HEADER + b"LEONIDA_MENU_CONSOLE=series-s\r\n")
            # play-nvidia.ps1's reading of it (Read-SettingsFile) and the launcher's agree.
            self.assertEqual(launcher.read_menu_settings(tmp), {"LEONIDA_MENU_CONSOLE": "series-s"})

    def test_what_each_setting_writes(self):
        s = settings()
        self.assertEqual(launcher.launcher_to_menu("dlss", settings(dlss=False)), {"LEONIDA_UPSCALE": "stretch"})
        self.assertEqual(launcher.launcher_to_menu("dlss", settings(series_s=True)), {"LEONIDA_UPSCALE": "dlss"})
        self.assertEqual(launcher.launcher_to_menu("dlss", s), {"LEONIDA_UPSCALE": None})   # the game's own
        self.assertEqual(launcher.launcher_to_menu("fg_mode", settings(frame_gen=2)),
                         {"LEONIDA_FRAME_GEN": "2", "LEONIDA_FSR_FRAMEGEN": ""})
        self.assertEqual(launcher.launcher_to_menu("fg_mode", s), {"LEONIDA_FRAME_GEN": None, "LEONIDA_FSR_FRAMEGEN": ""})
        self.assertEqual(launcher.launcher_to_menu("rt", settings(hardware_rt=True)),
                         {"LEONIDA_HW_RT": "1", "LEONIDA_BVH_BUILDER": ""})
        self.assertEqual(launcher.launcher_to_menu("smooth_motion", s), {"LEONIDA_MENU_SMOOTH_MOTION": "0"})
        # Every value written reads back as the same launcher choice.
        for option in launcher.MENU_SYNC_KEYS:
            for case in (s, settings(series_s=True, dlss=False, smooth_motion=True, fsr_frame_gen=True,
                                     hardware_rt=True, aspect="auto", present_scale="fit"),
                         settings(frame_gen=4, dlss_mode="quality", aspect="21:9")):
                lines = {k: v for k, v in launcher.launcher_to_menu(option, case).items() if v is not None}
                self.assertTrue(launcher.menu_agrees(option, case, lines), (option, lines))

    def test_the_dlss_line_follows_its_mode_and_the_profile(self):
        self.assertEqual(launcher.menu_changed_options(settings(), settings(dlss_mode="quality")), ["dlss"])
        self.assertEqual(launcher.menu_changed_options(settings(), settings(series_s=True)), ["profile", "dlss"])
        self.assertEqual(launcher.menu_changed_options(settings(), settings(resolution="720")), [])


class NewestWinsTests(unittest.TestCase):
    """THE RULE: the menu file's time against the launcher's last change of each setting."""

    def test_the_later_side_wins_one_setting_at_a_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            now = time.time()
            repo.write(HEADER + b"LEONIDA_MENU_CONSOLE=series-s\r\nLEONIDA_ASPECT=21:9\r\n", mtime=now - 100)
            times = launcher.menu_sync_store({"profile": now - 50, "aspect": now - 200})
            s = settings(menu_sync=times)   # Series X and no shape in the launcher
            got = launcher.sync_menu(s, tmp, NVIDIA)
            # The console was changed in the launcher after the file: written there. The shape before: taken.
            self.assertEqual(got["written"], ["profile"])
            self.assertEqual(got["taken"], ["aspect"])
            self.assertFalse(got["settings"]["series_s"])
            self.assertEqual(got["settings"]["aspect"], "21:9")
            self.assertEqual(launcher.read_menu_settings(tmp)["LEONIDA_MENU_CONSOLE"], "series-x")

    def test_a_tie_goes_to_the_file(self):
        now = float(int(time.time()))   # kept to the millisecond in launcher.json
        s = settings(menu_sync=launcher.menu_sync_store({"aspect": now}))
        new, writes, taken, _ = launcher.decide_menu_sync(s, {"LEONIDA_ASPECT": "auto"}, now, NVIDIA)
        self.assertEqual((taken, writes, new["aspect"]), (["aspect"], {}, "auto"))

    def test_without_a_time_the_scripts_rule(self):
        menu = {"LEONIDA_MENU_CONSOLE": "series-s"}
        # Changed since the last PLAY (-Chosen): the launcher's.
        s = settings(last_switches=json.dumps(launcher.switch_args(settings(series_s=True))))
        new, writes, taken, written = launcher.decide_menu_sync(s, menu, time.time(), NVIDIA)
        self.assertEqual((written, writes, taken), (["profile"], {"LEONIDA_MENU_CONSOLE": "series-x"}, []))
        # Not changed (or no PLAY yet): the menu's.
        s = settings(last_switches=json.dumps(launcher.switch_args(settings())))
        new, writes, taken, written = launcher.decide_menu_sync(s, menu, time.time(), NVIDIA)
        self.assertEqual((taken, writes), (["profile"], {}))
        self.assertTrue(new["series_s"])

    def test_bad_times_read_as_none(self):
        for raw in ("", "nope", "[1]", '{"aspect": "x", "profile": true, "other": 3}'):
            self.assertEqual(launcher.menu_sync_times(settings(menu_sync=raw)), {})


class AdvancedOnlyTests(unittest.TestCase):
    def test_names_settings_has_no_control_for_stay_in_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            repo.write(HEADER + b"LEONIDA_FPS_CAP=120\r\nLEONIDA_RELAY=0\r\nLEONIDA_RENDER_SCALE=0.5\r\n"
                       b"LEONIDA_ASPECT=auto\r\n")
            got = launcher.sync_menu(settings(), tmp, NVIDIA)
            self.assertEqual(got["taken"], ["aspect"])
            self.assertEqual(launcher.menu_only(got["menu"]),
                             {"LEONIDA_FPS_CAP": "120", "LEONIDA_RELAY": "0", "LEONIDA_RENDER_SCALE": "0.5"})
            # Never into the Advanced field (-More would then win over F1 for good).
            self.assertEqual(got["settings"]["advanced"], "")
            launcher.sync_menu(dict(got["settings"], aspect=""), tmp, NVIDIA, changed=["aspect"])
            self.assertEqual(repo.read(), HEADER + b"LEONIDA_FPS_CAP=120\r\nLEONIDA_RELAY=0\r\n"
                                                   b"LEONIDA_RENDER_SCALE=0.5\r\nLEONIDA_ASPECT=\r\n")


class BetaCopyTests(unittest.TestCase):
    def test_the_copy_in_use_has_its_own_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, beta = os.path.join(tmp, "repo"), os.path.join(tmp, "repo-beta")
            main_repo, beta_repo = Repo(home), Repo(beta)
            main_repo.write(HEADER + b"LEONIDA_ASPECT=21:9\r\n")
            beta_repo.write(HEADER + b"LEONIDA_ASPECT=32:9\r\n")
            s = settings(channel="beta")
            repo = launcher.channel_repo(s, home, is_repo=lambda folder: True)
            self.assertTrue(launcher.same_folder(repo, beta))
            got = launcher.sync_menu(s, repo, NVIDIA)
            self.assertEqual(got["settings"]["aspect"], "32:9")
            launcher.sync_menu(dict(got["settings"], series_s=True), repo, NVIDIA, changed=["profile"])
            self.assertIn(b"LEONIDA_MENU_CONSOLE=series-s", beta_repo.read())
            self.assertEqual(main_repo.read(), HEADER + b"LEONIDA_ASPECT=21:9\r\n")   # main's left alone
            # On main, main's file.
            self.assertEqual(launcher.channel_repo(settings(channel="main"), home, is_repo=lambda f: True), home)


class CardMaskTests(unittest.TestCase):
    def test_an_amd_card_neither_takes_nor_writes_what_it_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            raw = (HEADER + b"LEONIDA_UPSCALE=dlss\r\nLEONIDA_FRAME_GEN=3\r\nLEONIDA_MENU_SMOOTH_MOTION=1\r\n"
                   b"LEONIDA_ASPECT=auto\r\n")
            repo.write(raw, mtime=time.time() - 10)
            s = settings(dlss=False, smooth_motion=False, no_frame_gen=True)
            got = launcher.sync_menu(s, tmp, AMD)
            self.assertEqual(got["taken"], ["aspect"])
            self.assertEqual((got["settings"]["dlss"], got["settings"]["smooth_motion"],
                              got["settings"]["no_frame_gen"]), (False, False, True))
            self.assertEqual(repo.read(), raw)
            # A change the launcher makes there leaves the masked lines for an NVIDIA card; FSR 3 is written.
            got = launcher.sync_menu(dict(got["settings"], no_frame_gen=False, fsr_frame_gen=True), tmp, AMD,
                                     changed=["fg_mode", "dlss", "smooth_motion"])
            menu = launcher.read_menu_settings(tmp)
            self.assertEqual((menu["LEONIDA_UPSCALE"], menu["LEONIDA_FRAME_GEN"],
                              menu["LEONIDA_MENU_SMOOTH_MOTION"], menu["LEONIDA_FSR_FRAMEGEN"]),
                             ("dlss", "3", "1", "1"))
            # On the NVIDIA card the same file is taken whole.
            got = launcher.sync_menu(settings(dlss=False), tmp, NVIDIA)
            self.assertIn("dlss", got["taken"])
            self.assertTrue(got["settings"]["dlss"])


class BrokenFileTests(unittest.TestCase):
    def test_a_folder_in_its_place_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(launcher.menu_file(tmp))
            got = launcher.sync_menu(settings(series_s=True), tmp, NVIDIA, changed=["profile"])
            self.assertEqual(got["error"], "not a file")
            self.assertTrue(got["settings"]["series_s"])
            self.assertIn("profile", launcher.menu_sync_times(got["settings"]))   # written when it can be
            with self.assertRaises(OSError):
                launcher.write_menu_settings({"LEONIDA_ASPECT": "auto"}, tmp)

    def test_a_locked_file_is_left_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            raw = HEADER + b"LEONIDA_ASPECT=21:9\r\n"
            repo.write(raw, mtime=time.time() - 10)
            with patch.object(launcher.os, "replace", side_effect=PermissionError(13, "in use")):
                got = launcher.sync_menu(settings(aspect="auto"), tmp, NVIDIA, changed=["aspect"])
            self.assertEqual(got["error"], "in use")
            self.assertEqual(got["written"], [])
            self.assertEqual(repo.read(), raw)
            self.assertEqual(os.listdir(os.path.join(tmp, "d3d12")), [launcher.MENU_FILE])   # no .tmp left
            # Readable but disagreeing: the note stays.
            self.assertEqual(launcher.menu_note("aspect", got["menu"], got["settings"]), "F1 menu: 21:9")
            # Later, with the file free again, the launcher's newer change goes in.
            again = launcher.sync_menu(got["settings"], tmp, NVIDIA)
            self.assertEqual(again["written"], ["aspect"])
            self.assertEqual(launcher.read_menu_settings(tmp)["LEONIDA_ASPECT"], "auto")

    def test_garbage_reads_as_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            repo.write(b"\x00\xff\xfe garbage \x80\x81\r\nLEONIDA_\r\n=1\r\n")
            got = launcher.sync_menu(settings(), tmp, NVIDIA)
            self.assertEqual((got["error"], got["taken"], got["menu"]), ("", [], {}))

    def test_notes_only_while_they_disagree(self):
        menu = {"LEONIDA_FRAME_GEN": "2", "LEONIDA_MENU_CONSOLE": "series-s"}
        self.assertEqual(launcher.menu_note("fg_mode", menu, settings(frame_gen=2)), "")
        self.assertEqual(launcher.menu_note("fg_mode", menu, settings()), "F1 menu: Frame generation: 2x")
        self.assertEqual(launcher.menu_note("profile", menu, settings(series_s=True)), "")
        self.assertEqual(launcher.menu_note("profile", menu, settings()), "F1 menu: Series S")
        self.assertEqual(launcher.menu_note("fg_mode", menu), "F1 menu: Frame generation: 2x")   # without settings


class WindowTests(unittest.TestCase):
    """The Tk window, withdrawn, on a temp copy and a temp APPDATA: at its start and when it comes back to the front
    it takes what F1 saved into its controls; Save writes its changes into the F1 file."""

    def window(self, repo, body, start):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is unavailable")
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        root.withdraw()
        result = {}

        def loop():
            app = root.report_callback_exception.__self__
            result["body"] = body(app, root)

        def close():
            try:
                for pending in root.tk.splitlist(root.tk.call("after", "info")):
                    root.after_cancel(pending)
                root.destroy()
            except Exception:
                pass
        self.addCleanup(close)
        with tempfile.TemporaryDirectory() as appdata:
            launcher.save_settings(start, os.path.join(appdata, "Leonida", "launcher.json"))
            with (patch.dict(os.environ, {"APPDATA": appdata, "XDG_CONFIG_HOME": appdata}),
                  patch.object(launcher, "WINDOWS", True),
                  patch.object(launcher, "REPO", repo),
                  patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop", loop),
                  patch.dict(launcher.STRINGS, {}, clear=True),
                  patch.object(launcher, "update_status", return_value={"kind": "current", "behind": 0}),
                  patch.object(launcher, "rail_version", return_value="main aaa"),
                  patch.object(launcher, "graphics_cards", return_value=[]),
                  patch.object(launcher, "read_entries", return_value=[]),
                  patch("tkinter.messagebox.showerror") as showerror,
                  patch("tkinter.messagebox.showinfo"), patch("tkinter.messagebox.askyesno", return_value=False)):
                self.assertEqual(launcher.run_gui(), 0, showerror.call_args)
                result["saved"] = launcher.load_settings()
        return result

    def test_f1_values_show_in_the_controls_and_save_writes_back(self):
        if os.name != "nt":
            self.skipTest("the F1 menu is the Windows runtime's")
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repo(tmp)
            repo.write(HEADER + b"LEONIDA_MENU_CONSOLE=series-s\r\nLEONIDA_FRAME_GEN=3\r\nLEONIDA_FPS_CAP=60\r\n",
                       mtime=time.time() - 30)

            def body(app, root):
                seen = {"profile": app.vars["profile"].get(), "fg": app.vars["fg_mode"].get(),
                        "mult": app.choices["frame_gen"][app.vars["frame_gen"].get()],
                        "note": app.menu_notes["profile"].cget("text")}
                # F1 saves while the launcher is open; the window comes back to the front.
                with open(repo.file, "ab") as f:
                    f.write(b"LEONIDA_HW_RT=1\r\nLEONIDA_ASPECT=21:9\r\n")
                root.event_generate("<FocusIn>", when="now")
                root.update()
                seen.update(rt=app.vars["rt"].get(), aspect=app.choices["aspect"][app.vars["aspect"].get()],
                            hw_saved=launcher.load_settings()["hardware_rt"])
                # A change in Settings, saved: written into the F1 file, other lines kept.
                app.vars["fg_mode"].set("off")
                app.save()
                seen["file"] = repo.read()
                seen["note_after"] = app.menu_notes["fg_mode"].cget("text")
                return seen
            got = self.window(tmp, body, settings(language="en", game_dir=""))
        seen = got["body"]
        self.assertEqual((seen["profile"], seen["fg"], seen["mult"], seen["note"]), ("s", "dlss", "3", ""))
        self.assertEqual((seen["rt"], seen["aspect"], seen["hw_saved"]), ("hw", "21:9", True))
        self.assertEqual(seen["file"], HEADER + b"LEONIDA_MENU_CONSOLE=series-s\r\nLEONIDA_FRAME_GEN=\r\n"
                                                b"LEONIDA_FPS_CAP=60\r\nLEONIDA_HW_RT=1\r\nLEONIDA_ASPECT=21:9\r\n"
                                                b"LEONIDA_FSR_FRAMEGEN=\r\n")
        self.assertEqual(seen["note_after"], "")
        saved = got["saved"]
        self.assertTrue(saved["series_s"] and saved["no_frame_gen"] and saved["hardware_rt"])
        self.assertIn("fg_mode", launcher.menu_sync_times(saved))


if __name__ == "__main__":
    unittest.main()

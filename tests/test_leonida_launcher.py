"""tools/leonida_launcher.py: settings, the command line and the update card (no game data).

    python -I tests/test_leonida_launcher.py -v

The update card's widget test requires a Tk display.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402


# The launcher saves its settings to %APPDATA%\Leonida\launcher.json (config_path) and writes logs and copies under
# %LOCALAPPDATA%. Tests that open the real window with load_settings patched used to save their fake settings
# (data_dir a temp folder, game_dir "") into the real file of whoever ran them; every test of this module now sees a
# throw-away APPDATA, LOCALAPPDATA and XDG_CONFIG_HOME.
_HOME = tempfile.mkdtemp(prefix="leonida-test-home-")
_SAVED_ENV = {}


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


def settings(**changes):
    value = dict(launcher.DEFAULTS, game_dir="D:/Games/TheGame")
    value.update(changes)
    return value


class SettingsTests(unittest.TestCase):
    def test_the_settings_file_is_not_the_real_one(self):
        self.assertTrue(os.path.abspath(launcher.config_path()).startswith(os.path.abspath(_HOME)), launcher.config_path())

    def test_round_trip_and_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "launcher.json")
            launcher.save_settings(settings(dlss=False, resolution="1080", data_dir="E:/d"), path)
            with open(path, "rb") as f:
                raw = f.read()
            self.assertNotIn(b"\r", raw)
            self.assertTrue(raw.endswith(b"}\n"))
            loaded = launcher.load_settings(path)
            self.assertFalse(loaded["dlss"])
            self.assertEqual((loaded["resolution"], loaded["data_dir"]), ("1080", "E:/d"))

    def test_missing_or_broken_file_gives_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.load_settings(os.path.join(tmp, "none.json")), launcher.DEFAULTS)
            bad = os.path.join(tmp, "bad.json")
            Path(bad).write_text("{not json", encoding="utf-8")
            self.assertEqual(launcher.load_settings(bad), launcher.DEFAULTS)

    def test_wrong_types_and_unknown_keys_are_dropped(self):
        got = launcher.normalise({"dlss": "yes", "resolution": "999", "game_dir": 5, "extra": 1, "log": True})
        self.assertEqual(got["dlss"], True)
        self.assertEqual(got["resolution"], "")
        self.assertEqual(got["game_dir"], "")
        self.assertTrue(got["log"])
        self.assertNotIn("extra", got)
        self.assertEqual(launcher.normalise([1]), launcher.DEFAULTS)

    def test_game_folder_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(launcher.game_exe_present(tmp))
            Path(tmp, launcher.EXPECTED_EXE).write_bytes(b"")
            self.assertTrue(launcher.game_exe_present(tmp))
            self.assertFalse(launcher.game_exe_present(""))


class CommandTests(unittest.TestCase):
    def test_default_windows_command(self):
        command = launcher.play_command(settings(), repo="R", windows=True)
        self.assertEqual(command[:6], ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                       os.path.join("R", "scripts", "play-d3d12.ps1")])
        self.assertEqual(command[6:], ["-Game", "D:/Games/TheGame"])

    def test_every_option_maps_to_its_switch(self):
        command = launcher.play_command(
            settings(data_dir="E:/d", dlss=False, ray_tracing=True, smooth_motion=True, precompile=False,
                     series_x=True, quality=True, resolution="1440", capture=True, log=True),
            repo="R", windows=True)
        self.assertEqual(command[6:], ["-Game", "D:/Games/TheGame", "-Data", "E:/d", "-NoDlss", "-RayTracing",
                                       "-SmoothMotion", "-NoPrecompile", "-SeriesX", "-Quality",
                                       "-Resolution", "1440", "-Capture", "-Log"])

    def test_the_newer_switches(self):
        got = launcher.switch_args(settings(series_s=True, series_x=True, dlss_mode="balanced", frame_gen=3,
                                            resolution="1080", aspect="21:9", present_scale="stretch",
                                            adapter="5070"))
        # Series S wins over Series X, and -Resolution is left out with a DLSS mode, as the script asks
        self.assertEqual(got, ["-SeriesS", "-Dlss", "balanced", "-FrameGen", "3", "-Aspect", "21:9",
                               "-PresentScale", "stretch", "-Adapter", "5070"])
        self.assertEqual(launcher.switch_args(settings(dlss=False, dlss_mode="quality", resolution="1080")),
                         ["-NoDlss", "-Resolution", "1080"])
        self.assertEqual(launcher.switch_args(settings(present_scale="stretch")), [])   # only with -Aspect

    def test_the_newer_settings_are_checked(self):
        got = launcher.normalise({"frame_gen": False, "dlss_mode": "max", "aspect": "21:9; calc", "adapter": 'a"b',
                                  "present_scale": "fill", "series_s": True, "series_x": True})
        self.assertEqual((got["frame_gen"], got["dlss_mode"], got["aspect"], got["adapter"], got["present_scale"]),
                         (0, "", "", "", ""))
        self.assertEqual((got["series_s"], got["series_x"]), (True, False))
        kept = launcher.normalise({"frame_gen": 4, "dlss_mode": "ultra", "aspect": " auto ", "adapter": "#1"})
        self.assertEqual((kept["frame_gen"], kept["dlss_mode"], kept["aspect"], kept["adapter"]),
                         (4, "ultra", "auto", "#1"))

    def test_only_switches_changed_since_the_last_play_are_chosen(self):
        first = launcher.switch_args(settings(frame_gen=4, dlss_mode="performance", smooth_motion=True))
        # The first PLAY has nothing to compare with: none chosen, the F1 menu's values stand.
        self.assertEqual(launcher.chosen_switches(first, ""), [])
        last = json.dumps(first)
        # The same options again: none chosen.
        self.assertEqual(launcher.chosen_switches(first, last), [])
        # A changed value, a switch turned on and one turned off: those three.
        now = launcher.switch_args(settings(frame_gen=2, dlss_mode="performance", log=True))
        self.assertEqual(launcher.chosen_switches(now, last), ["FrameGen", "Log", "SmoothMotion"])
        # A broken record counts as none.
        self.assertEqual(launcher.chosen_switches(now, "not json"), [])

    def test_play_command_names_the_chosen_switches(self):
        s = settings(game_dir=r"C:\g", frame_gen=2)
        command = launcher.play_command(s, repo="R", windows=True, chosen=["FrameGen"])
        self.assertEqual(command[command.index("-Chosen") + 1], "FrameGen")
        none = launcher.play_command(s, repo="R", windows=True, chosen=[])
        self.assertEqual(none[none.index("-Chosen") + 1], "none")
        self.assertNotIn("-Chosen", launcher.play_command(s, repo="R", windows=True))
        text = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        self.assertIn("$Chosen", text)

    def test_switches_exist_in_the_script(self):
        text = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        every = settings(dlss=False, ray_tracing=True, smooth_motion=True, precompile=False, series_x=True,
                         quality=True, resolution="720", capture=True, log=True, aspect="32:9",
                         present_scale="fit", adapter="#1", frame_gen=2)
        newer = settings(series_s=True, dlss_mode="quality", precompile_all=True)
        for arg in launcher.switch_args(every) + launcher.switch_args(newer):
            if arg.startswith("-") and arg[1:].isalpha():
                self.assertIn("$" + arg[1:], text, arg)
        self.assertIn("$Game", text)
        self.assertIn("$Data", text)

    def test_precompile_all_only_with_the_precompile(self):
        defaults = launcher.normalise({})
        self.assertTrue(defaults["precompile_all"])
        self.assertEqual(launcher.switch_args(defaults), [])
        saved = launcher.normalise({"precompile_all": False})
        self.assertEqual(launcher.switch_args(saved), ["-PrecompileUsed"])
        off = launcher.normalise({"precompile": False})
        self.assertFalse(off["precompile_all"])
        self.assertEqual(launcher.switch_args(off), ["-NoPrecompile"])

    def test_linux_command(self):
        command = launcher.play_command(settings(game_dir="/g", series_x=True, dlss=False), repo="/r",
                                        windows=False)
        self.assertEqual(command, ["sh", os.path.join("/r", "scripts", "play-linux.sh"),
                                   os.path.join("/g", launcher.EXPECTED_EXE), "--series-x"])

    def test_no_game_folder_is_refused(self):
        with self.assertRaises(ValueError):
            launcher.play_command(settings(game_dir="  "), windows=True)

    def test_tools(self):
        self.assertEqual(launcher.tool_command("get_dlss", repo="R", windows=True)[:2], ["cmd", "/c"])
        self.assertTrue(launcher.tool_command("build", repo="R", windows=True)[-1].endswith("build-nvidia.ps1"))
        fidelityfx = launcher.tool_command("get_fidelityfx", repo="R", windows=True)
        self.assertEqual(fidelityfx[0], "powershell")
        self.assertEqual(fidelityfx[-1], os.path.join("R", "d3d12", "scripts", "get-amd-fidelityfx.ps1"))
        with self.assertRaises(ValueError):
            launcher.tool_command("get_fidelityfx", windows=False)
        with self.assertRaises(ValueError):
            launcher.tool_command("build", windows=False)
        with self.assertRaises(ValueError):
            launcher.tool_command("nope", windows=True)

    def test_state_follows_the_scripts_messages(self):
        state = "Starting"
        for line, want in (("Series S, 720p. F1 in the game: settings.\n", "Starting"),
                           ("Precompiling shaders (minutes) ...\n", "Preparing shaders"),
                           ("  1000 shaders\n", "Preparing shaders"),
                           ("log: x.log\n", "Running")):
            state = launcher.state_for_line(state, line)
            self.assertEqual(state, want, line)
        self.assertEqual(launcher.state_for_line("Starting", "Building the layer (a few minutes) ...\n"),
                         "Building the runtime")


class ForCardTests(unittest.TestCase):
    """Without an NVIDIA card PLAY passes DLSS, its mode, DLSS frame generation's multiplier and Smooth Motion off."""

    AMD = {"known": True, "nvidia": False, "vendor": "amd", "vram": 16 << 30}
    NVIDIA = {"known": True, "nvidia": True, "vendor": "nvidia", "vram": 12 << 30}
    UNKNOWN = {"known": False, "nvidia": True, "vendor": "", "vram": 0}

    def settings(self, **over):
        return launcher.normalise(dict({"dlss": True, "dlss_mode": "quality", "frame_gen": 2, "smooth_motion": True,
                                        "resolution": "1440"}, **over))

    def test_amd_card_gets_no_dlss(self) -> None:
        saved = self.settings()
        args = launcher.switch_args(launcher.for_card(saved, self.AMD))
        self.assertIn("-NoDlss", args)
        for gone in ("-Dlss", "-FrameGen", "-SmoothMotion"):
            self.assertNotIn(gone, args)
        self.assertIn("-Resolution", args)          # no DLSS mode: the resolution is passed again
        self.assertEqual(saved, self.settings())   # the saved settings keep their values

    def test_fsr_frame_generation_stays_on_amd(self) -> None:
        args = launcher.switch_args(launcher.for_card(self.settings(fsr_frame_gen=True), self.AMD))
        self.assertIn("-FsrFrameGen", args)
        self.assertIn("-NoDlss", args)

    def test_frame_generation_off_stays_off_on_amd(self) -> None:
        args = launcher.switch_args(launcher.for_card(self.settings(no_frame_gen=True), self.AMD))
        self.assertIn("-NoFrameGen", args)

    def test_resolution_live_on_amd_with_a_saved_dlss_mode(self) -> None:
        values = {"rt": "off", "dlss": True, "dlss_mode": "quality", "fg_mode": "dlss", "frame_gen": "0",
                  "aspect": "", "precompile_all": False, "advanced": ""}
        enabled, _ = launcher.settings_rules(values, self.AMD, launch(console="series-s", rt="off"))
        self.assertTrue(enabled["resolution"])     # PLAY passes -Resolution there (no DLSS mode on AMD)
        enabled, _ = launcher.settings_rules(values, self.NVIDIA, launch(console="series-s", rt="off"))
        self.assertFalse(enabled["resolution"])    # with DLSS's mode the script wants it left out

    def test_card_mask_names_the_menus_nvidia_switches(self) -> None:
        self.assertEqual(launcher.card_mask(self.AMD), ["NoDlss", "NoFrameGen", "SmoothMotion"])
        for card in (self.NVIDIA, self.UNKNOWN):
            self.assertEqual(launcher.card_mask(card), [])
        # Through play_command: -CardMask carries them, and -Chosen does not (a name there would remove the menu's
        # value from its file).
        command = launcher.play_command(self.settings(game_dir="D:\\Games"), repo="R", windows=True, chosen=[],
                                        mask=launcher.card_mask(self.AMD))
        self.assertEqual(command[command.index("-CardMask") + 1], "NoDlss,NoFrameGen,SmoothMotion")
        self.assertEqual(command[command.index("-Chosen") + 1], "none")
        command = launcher.play_command(self.settings(game_dir="D:\\Games"), repo="R", windows=True, chosen=[],
                                        mask=launcher.card_mask(self.NVIDIA))
        self.assertNotIn("-CardMask", command)

    def test_a_resolution_above_series_s_output_stays_out_without_dlss(self) -> None:
        # Series S with DLSS Quality and a saved 1440 (left out by the mode): on AMD it would come back and stop the
        # script (Series S outputs 1080 lines), so it stays out; 1080 or less comes back.
        args = launcher.switch_args(launcher.for_card(self.settings(series_s=True, resolution="1440"), self.AMD))
        self.assertNotIn("-Resolution", args)
        args = launcher.switch_args(launcher.for_card(self.settings(series_s=True, resolution="720"), self.AMD))
        self.assertEqual(args[args.index("-Resolution") + 1], "720")
        # Series X outputs up to 2160: kept.
        args = launcher.switch_args(launcher.for_card(self.settings(series_s=False, series_x=True,
                                                                    resolution="1440"), self.AMD))
        self.assertIn("-Resolution", args)
        # Without a DLSS mode it was passed already: for_card leaves it as it was.
        args = launcher.switch_args(launcher.for_card(self.settings(series_s=True, dlss_mode="",
                                                                    resolution="1440"), self.AMD))
        self.assertIn("-Resolution", args)

    def test_nvidia_and_unknown_cards_unchanged(self) -> None:
        for card in (self.NVIDIA, self.UNKNOWN):
            saved = self.settings()
            self.assertEqual(launcher.switch_args(launcher.for_card(saved, card)), launcher.switch_args(saved))
            self.assertIn("-Dlss", launcher.switch_args(launcher.for_card(saved, card)))


class ModsAndPicturesTests(unittest.TestCase):
    def test_list_and_toggle_mods(self):
        with tempfile.TemporaryDirectory() as tmp:
            mod = Path(tmp, "alpha")
            mod.mkdir()
            manifest = mod / "mod.json"
            manifest.write_text(json.dumps({"name": "Alpha", "archetype_swaps": [{"from": "a_b", "to": "c_d"}]}),
                                encoding="utf-8")
            Path(tmp, "broken").mkdir()
            Path(tmp, "broken", "mod.json").write_text("{", encoding="utf-8")
            Path(tmp, "notamod").mkdir()
            rows, errors = launcher.list_mods(tmp)
            self.assertEqual([(r["folder"], r["name"], r["enabled"], r["swaps"]) for r in rows],
                             [("alpha", "Alpha", True, 1)])
            self.assertEqual(len(errors), 1)
            launcher.set_mod_enabled(rows[0]["path"], False)
            self.assertFalse(json.loads(manifest.read_text(encoding="utf-8"))["enabled"])
            self.assertNotIn(b"\r", manifest.read_bytes())
            self.assertFalse(launcher.list_mods(tmp)[0][0]["enabled"])
            self.assertEqual(launcher.list_mods(os.path.join(tmp, "missing")), ([], []))


class FakeGit:
    """`git -C repo <args>` answered from a table of the first argument; records each call."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, repo, *args, timeout=60):
        self.calls.append(args)
        code, out = self.answers.get(args[0], (0, ""))
        if callable(out):
            out = out(args)
        return launcher.subprocess.CompletedProcess(["git", *args], code, out, "")


class UpdateTests(unittest.TestCase):
    def repo(self, tmp, git=True):
        if git:
            os.mkdir(os.path.join(tmp, ".git"))
        return tmp

    def test_a_zip_copy_is_offered_the_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = launcher.update_status(self.repo(tmp, git=False), FakeGit({}))
        self.assertEqual(status["kind"], "zip")
        self.assertIn("Update Mandy", launcher.update_note(status))

    def test_git_is_found_where_git_for_windows_installs_it(self):
        # A launcher started before Git was installed has a PATH without it.
        env = {"ProgramFiles": r"C:\Program Files", "LOCALAPPDATA": r"C:\Users\p\AppData\Local"}
        machine = os.path.join(r"C:\Program Files", "Git", "cmd", "git.exe")
        user = os.path.join(r"C:\Users\p\AppData\Local", "Programs", "Git", "cmd", "git.exe")
        none = lambda _name: None
        self.assertEqual(launcher.find_git(True, which=lambda _n: "C:/x/git.exe", isfile=lambda _p: False, env=env),
                         "C:/x/git.exe")
        self.assertEqual(launcher.find_git(True, which=none, isfile=lambda p: p == machine, env=env), machine)
        self.assertEqual(launcher.find_git(True, which=none, isfile=lambda p: p == user, env=env), user)
        self.assertIsNone(launcher.find_git(True, which=none, isfile=lambda _p: False, env=env))
        self.assertIsNone(launcher.find_git(False, which=none, isfile=lambda _p: True, env=env))

    def test_git_is_installed_with_winget_or_the_way_is_said(self):
        ran, found = [], iter([None, "C:/Git/cmd/git.exe"])
        with contextlib.redirect_stdout(io.StringIO()):
            got = launcher.install_git(True, run=lambda c: ran.append(c) or 0, find=lambda: next(found),
                                       winget=lambda: "C:/winget.exe")
        self.assertEqual(got, "C:/Git/cmd/git.exe")
        self.assertEqual(ran, [["C:/winget.exe", *launcher.GIT_WINGET]])
        self.assertIn("Git.Git", launcher.GIT_WINGET)
        self.assertIn("--silent", launcher.GIT_WINGET)
        for windows, winget in ((True, lambda: None), (False, lambda: "C:/winget.exe")):
            ran.clear()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                got = launcher.install_git(windows, run=lambda c: ran.append(c) or 0, find=lambda: None, winget=winget)
            self.assertIsNone(got)
            self.assertEqual(ran, [])
            self.assertIn("install", out.getvalue())
        # winget ran but no git.exe appeared: said, None.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(launcher.install_git(True, run=lambda c: 5, find=lambda: None, winget=lambda: "w"))
        self.assertIn("code 5", out.getvalue())

    def test_a_zip_copy_without_git_asks_before_installing(self):
        installs, converted = [], []
        saved = launcher.zip_to_clone
        launcher.zip_to_clone = lambda *a, **k: converted.append(a) or (0, False)
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                def update(**kw):
                    kw.setdefault("get_git", lambda: installs.append(1) or "git")
                    return launcher.run_update(tmp, FakeGit({}), **kw)
                # Not allowed and not asked (the window passes --install-git; a pipe cannot be asked), or refused.
                self.assertEqual(update(find=lambda: None), 1)
                self.assertEqual(update(find=lambda: None, ask=lambda: False), 1)
                self.assertEqual((installs, converted), ([], []))
                # Asked and accepted, or allowed: installed, then converted.
                self.assertEqual(update(find=lambda: None, ask=lambda: True), 0)
                self.assertEqual(update(find=lambda: None, install=True), 0)
                # The install failed: nothing converted.
                self.assertEqual(update(find=lambda: None, install=True, get_git=lambda: None), 1)
                # Git there: no install.
                self.assertEqual(update(find=lambda: "git"), 0)
        finally:
            launcher.zip_to_clone = saved
        self.assertEqual((len(installs), len(converted)), (2, 3))

    def test_the_window_passes_install_git(self):
        self.assertEqual(launcher.update_command("C:/mandy", install_git=True)[-2:], ["C:/mandy", "--install-git"])
        self.assertEqual(launcher.update_command("C:/mandy")[-1], "C:/mandy")

    def test_the_count_is_one_per_merged_pull_request(self):
        # rev-list answers 9 for every commit, 2 for the first-parent ones: the launcher shows 2.
        git = FakeGit({"rev-list": (0, lambda a: "2" if "--first-parent" in a else "9")})
        with tempfile.TemporaryDirectory() as tmp:
            status = launcher.update_status(self.repo(tmp), git)
        self.assertEqual((status["kind"], status["behind"]), ("behind", 2))

    def test_behind_counts_the_new_commits_after_a_fetch(self):
        git = FakeGit({"rev-list": (0, "3\n")})
        with tempfile.TemporaryDirectory() as tmp:
            status = launcher.update_status(self.repo(tmp), git)
        self.assertEqual((status["kind"], status["behind"]), ("behind", 3))
        self.assertIn(("fetch", "--quiet"), git.calls)
        self.assertIn("3 new commit", launcher.update_note(status))
        self.assertEqual(launcher.update_note({"kind": "current", "behind": 0}), "")

    def test_behind_lists_what_is_new(self):
        log = ("abc1234\x1fMerge pull request #3097 from OreoFR/feat/compare-on-sender\x1f"
               "d3d12 host: compare on the sender thread\n\nlonger text\n\x1e\n"
               "def5678\x1fdocs: a fix straight on main\x1f\x1e\n")
        git = FakeGit({"rev-list": (0, "2\n"), "log": (0, log)})
        with tempfile.TemporaryDirectory() as tmp:
            status = launcher.update_status(self.repo(tmp), git)
        self.assertEqual(status["changes"], [
            {"title": "d3d12 host: compare on the sender thread", "pr": 3097, "hash": "abc1234"},
            {"title": "docs: a fix straight on main", "pr": None, "hash": "def5678"}])
        log_call = [c for c in git.calls if c[0] == "log"][0]
        self.assertIn("--first-parent", log_call)
        self.assertEqual(log_call[-1], "HEAD..@{u}")
        self.assertEqual(launcher.change_line(status["changes"][0]), "#3097 d3d12 host: compare on the sender thread")
        self.assertEqual(launcher.change_line(status["changes"][1]), "docs: a fix straight on main")
        self.assertEqual(len(launcher.change_line({"title": "x" * 200, "pr": None}, limit=40)), 40)
        # A merge without a body keeps its subject; a log that fails leaves the list empty, still behind.
        self.assertEqual(launcher.parse_changes("a1\x1fMerge pull request #5 from x/y\x1f\x1e")[0]["title"],
                         "Merge pull request #5 from x/y")
        with tempfile.TemporaryDirectory() as tmp:
            failed = launcher.update_status(self.repo(tmp), FakeGit({"rev-list": (0, "4\n"), "log": (128, "")}))
        self.assertEqual((failed["kind"], failed["behind"], failed["changes"]), ("behind", 4, []))

    def test_a_failed_fetch_or_no_upstream_is_said_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.repo(tmp)
            self.assertEqual(launcher.update_status(repo, FakeGit({"rev-parse": (128, "")}))["kind"], "noupstream")
            failed = launcher.update_status(repo, FakeGit({"fetch": (128, "no network")}))
        self.assertEqual(failed["kind"], "error")
        self.assertIn("no network", launcher.update_note(failed))

    def test_update_rebuilds_only_when_d3d12_moved(self):
        heads = iter(["aaa", "bbb", "aaa", "bbb"])
        for d3d12_changed in (False, True):
            built = []
            git = FakeGit({"rev-list": (0, "2"), "rev-parse": (0, lambda a: "origin/main" if "@{u}" in a else next(heads)),
                           "diff": (1 if d3d12_changed else 0, "")})
            with tempfile.TemporaryDirectory() as tmp:
                code = launcher.run_update(self.repo(tmp), git, build=lambda: built.append(1) or 0, windows=True)
            self.assertEqual(code, 0)
            self.assertIn(("pull", "--ff-only"), git.calls)
            self.assertEqual(built, [1] if d3d12_changed else [])

    def test_a_pull_that_cannot_fast_forward_stops_without_a_build(self):
        built = []
        git = FakeGit({"rev-list": (0, "1"), "pull": (128, "Not possible to fast-forward")})
        with tempfile.TemporaryDirectory() as tmp:
            code = launcher.run_update(self.repo(tmp), git, build=lambda: built.append(1) or 0, windows=True)
        self.assertNotEqual(code, 0)
        self.assertEqual(built, [])

    def test_the_update_command_is_this_file_in_isolated_mode(self):
        command = launcher.update_command("C:/mandy")
        self.assertEqual(command[1:2] + command[3:], ["-I", "--update", "C:/mandy"])
        self.assertTrue(command[2].endswith("leonida_launcher.py"))

    def test_the_check_can_be_turned_off(self):
        self.assertTrue(launcher.DEFAULTS["check_updates"])
        self.assertFalse(launcher.normalise({"check_updates": False})["check_updates"])

    def test_update_card_redraw_discards_pending_layout(self):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is unavailable")
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        errors = []
        current = {"kind": "current", "behind": 0}
        behind = {"kind": "behind", "behind": 1,
                  "changes": [{"title": "An update", "pr": 1, "hash": "0123456"}]}

        def redraw():
            # run_gui installs a bound method on the real root before entering the event loop.
            app = root.report_callback_exception.__self__
            root.report_callback_exception = lambda _kind, error, _tb: errors.append(str(error))
            root.tk.createcommand("bgerror", errors.append)
            app.show_update(behind)
            app.show_update(current)
            root.update()
            app.show_update(behind)
            app.build_all("Play")
            root.update()

        with tempfile.TemporaryDirectory() as tmp:
            with (patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop", redraw),
                  patch.object(launcher, "load_settings", return_value=settings(data_dir=tmp, game_dir="")),
                  patch.object(launcher, "update_status", return_value=current),
                  patch.object(launcher, "rail_version", return_value=""),
                  patch.object(launcher, "graphics_cards", return_value=[]),
                  patch("tkinter.messagebox.showerror") as showerror):
                result = launcher.run_gui()
            self.assertEqual(result, 0, showerror.call_args)
        self.assertEqual(errors, [])


class DarkDialogTests(unittest.TestCase):
    """The launcher's own dialogs in place of tkinter.messagebox's white boxes (dialog_plan, DarkMessages)."""

    def test_each_kind_answers_like_tkinter_messagebox(self):
        self.assertEqual(launcher.dialog_plan("yesno"), ((("Yes", True), ("No", False)), True, False))
        self.assertEqual(launcher.dialog_plan("okcancel"), ((("OK", True), ("Cancel", False)), True, False))
        for kind in ("info", "warning", "error"):
            self.assertEqual(launcher.dialog_plan(kind), ((("OK", "ok"),), "ok", "ok"))
        self.assertEqual(launcher.dialog_plan("unknown"), launcher.dialog_plan("info"))

    def test_enter_is_the_first_button_and_escape_the_last(self):
        for kind in launcher.DIALOG_KINDS:
            buttons, enter, cancel = launcher.dialog_plan(kind)
            self.assertEqual(enter, buttons[0][1], kind)
            self.assertEqual(cancel, buttons[-1][1], kind)

    def test_mark_colour(self):
        self.assertEqual(launcher.dialog_mark("warning"), launcher.WARN)
        self.assertEqual(launcher.dialog_mark("error"), launcher.DANGER)
        self.assertEqual(launcher.dialog_mark("yesno"), launcher.VIOLET)

    def test_the_launcher_dialogs_return_tkinter_values(self):
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is unavailable")
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()
        answers = []

        def press(key):
            dialogs = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)]
            self.assertEqual(len(dialogs), 1)
            dialogs[0].event_generate(key)

        def ask():
            app = root.report_callback_exception.__self__
            # run_gui's messagebox is the DarkMessages every page of the Launcher calls.
            cells = [c.cell_contents for f in vars(type(app)).values() if callable(f)
                     for name, c in zip(getattr(f, "__code__", None) and f.__code__.co_freevars or (),
                                        getattr(f, "__closure__", None) or ()) if name == "messagebox"]
            self.assertTrue(cells)
            boxes = cells[0]
            self.assertNotEqual(type(boxes).__module__, "tkinter.messagebox")
            for call, key in ((boxes.askyesno, "<Return>"), (boxes.askyesno, "<Escape>"),
                              (boxes.askokcancel, "<Return>"), (boxes.askokcancel, "<Escape>"),
                              (boxes.showinfo, "<Return>"), (boxes.showwarning, "<Escape>"),
                              (boxes.showerror, "<Return>")):
                root.after(100, press, key)
                answers.append(call("Mandy", "A question?", parent=root))

        with tempfile.TemporaryDirectory() as tmp:
            with (patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop", ask),
                  patch.object(launcher, "load_settings",
                               return_value=settings(data_dir=tmp, game_dir="", language="en")),
                  patch.object(launcher, "update_status", return_value={"kind": "current", "behind": 0}),
                  patch.dict(launcher.STRINGS, {}, clear=True),   # run_gui loads the system's language
                  patch.object(launcher, "rail_version", return_value=""),
                  patch.object(launcher, "graphics_cards", return_value=[]),
                  patch("tkinter.messagebox.showerror") as showerror):
                result = launcher.run_gui()
            self.assertEqual(result, 0, showerror.call_args)
        self.assertEqual(answers, [True, False, True, False, "ok", "ok", "ok"])


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class ZipToCloneTests(unittest.TestCase):
    """A zip copy made a clone with the real git: a bare repository as the origin, the "zip" an older version with
    one file the player edited, one they added and the repository's ignored builds."""

    @staticmethod
    def run_git(cwd, *args):
        done = subprocess.run(["git", "-C", cwd, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                               "-c", "commit.gpgsign=false", *args], capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise AssertionError(f"git {args}: {done.stderr}")
        return done.stdout.strip()

    @staticmethod
    def write(root, files):
        for rel, text in files.items():
            path = os.path.join(root, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)

    @staticmethod
    def read(root, rel):
        with open(os.path.join(root, *rel.split("/")), encoding="utf-8") as f:
            return f.read().replace("\r\n", "\n")

    def origin(self, tmp):
        work = os.path.join(tmp, "work")
        os.mkdir(work)
        self.run_git(work, "init", "-q")
        self.run_git(work, "symbolic-ref", "HEAD", "refs/heads/main")
        old = {"a.txt": "one\n", "d3d12/x.rs": "old\n", "tools/t.py": "t1\n", ".gitignore": "target/\n"}
        self.write(work, old)
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", "first")
        self.write(work, {"a.txt": "two\n", "d3d12/x.rs": "new\n", "docs/new.md": "new page\n"})
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", "second")
        bare = os.path.join(tmp, "origin.git")
        subprocess.run(["git", "clone", "-q", "--bare", work, bare], capture_output=True, check=True)
        return work, bare, old

    def test_a_zip_copy_becomes_a_clone_and_keeps_what_was_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, bare, old = self.origin(tmp)
            copy = os.path.join(tmp, "mandy-main")
            os.mkdir(copy)
            self.write(copy, dict(old, **{"tools/t.py": "t1 with my edit\n", "game_path.txt": "D:/Games\n",
                                         "target/build.bin": "built\n", "mine.txt": "my notes\n"}))
            backup = os.path.join(tmp, "backup")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code, d3d12 = launcher.zip_to_clone(copy, backup=backup, url=bare, branch="main")
            self.assertEqual(code, 0, out.getvalue())
            self.assertTrue(d3d12)
            self.assertEqual(self.run_git(copy, "rev-parse", "HEAD"), self.run_git(work, "rev-parse", "HEAD"))
            self.assertEqual(self.run_git(copy, "rev-parse", "--abbrev-ref", "@{u}"), "origin/main")
            self.assertEqual(self.run_git(copy, "status", "--porcelain", "--untracked-files=no"), "")
            # The repository's version is in place, new files included ...
            for rel, text in {"a.txt": "two\n", "d3d12/x.rs": "new\n", "tools/t.py": "t1\n",
                              "docs/new.md": "new page\n"}.items():
                self.assertEqual(self.read(copy, rel), text, rel)
            # ... every file that differed was kept first, the player's edit with the zip's old ones ...
            for rel, text in {"a.txt": "one\n", "d3d12/x.rs": "old\n", "tools/t.py": "t1 with my edit\n"}.items():
                self.assertEqual(self.read(backup, rel), text, rel)
            self.assertFalse(os.path.exists(os.path.join(backup, "docs", "new.md")))
            # ... and what git does not track is untouched.
            for rel, text in {"game_path.txt": "D:/Games\n", "target/build.bin": "built\n",
                              "mine.txt": "my notes\n"}.items():
                self.assertEqual(self.read(copy, rel), text, rel)
            # Next time it is a clone: the usual update sees a new commit and pulls it.
            self.assertEqual(launcher.update_status(copy)["kind"], "current")
            self.write(work, {"a.txt": "three\n"})
            self.run_git(work, "commit", "-q", "-am", "third")
            self.run_git(work, "push", "-q", bare, "main")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launcher.run_update(copy, windows=False), 0)
            self.assertEqual(self.read(copy, "a.txt"), "three\n")

    def test_a_failed_download_leaves_the_zip_copy_as_it_was(self):
        with tempfile.TemporaryDirectory() as tmp:
            _work, _bare, old = self.origin(tmp)
            copy = os.path.join(tmp, "mandy-main")
            os.mkdir(copy)
            self.write(copy, old)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code, _ = launcher.zip_to_clone(copy, backup=os.path.join(tmp, "b"),
                                                url=os.path.join(tmp, "no-such-repository"), branch="main")
            self.assertNotEqual(code, 0)
            self.assertIn("zip copy again", out.getvalue())
            self.assertFalse(os.path.exists(os.path.join(copy, ".git")))
            self.assertEqual(launcher.update_status(copy)["kind"], "zip")
            for rel, text in old.items():
                self.assertEqual(self.read(copy, rel), text, rel)


    def collide(self, tmp, local):
        """An origin whose last commit tracks a file `layout` and a folder `settings`, and a zip copy of its first
        commit with `local` added; zip_to_clone's code and output."""
        work, bare, old = self.origin(tmp)
        self.write(work, {"layout": "the repository's layout\n", "settings/defaults.txt": "defaults\n"})
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", "third")
        self.run_git(work, "push", "-q", bare, "main")
        copy = os.path.join(tmp, "mandy-main")
        os.mkdir(copy)
        self.write(copy, dict(old, **local))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code, _ = launcher.zip_to_clone(copy, backup=os.path.join(tmp, "backup"), url=bare, branch="main")
        return copy, code, out.getvalue()

    def test_a_local_folder_where_the_repository_has_a_file_stops_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy, code, out = self.collide(tmp, {"layout/local-notes.txt": "my notes\n"})
            self.assertNotEqual(code, 0, out)
            self.assertIn("layout", out)
            self.assertEqual(self.read(copy, "layout/local-notes.txt"), "my notes\n")
            self.assertFalse(os.path.exists(os.path.join(copy, ".git")))
            self.assertEqual(launcher.update_status(copy)["kind"], "zip")

    def test_a_local_file_where_the_repository_has_a_folder_stops_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy, code, out = self.collide(tmp, {"settings": "my settings\n"})
            self.assertNotEqual(code, 0, out)
            self.assertIn("settings", out)
            self.assertEqual(self.read(copy, "settings"), "my settings\n")
            self.assertFalse(os.path.exists(os.path.join(copy, ".git")))
            self.assertEqual(self.read(copy, "a.txt"), "one\n")   # nothing was written

    def test_zip_collisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, {"dir/inside.txt": "x", "file": "y", "ok/a.txt": "z"})
            self.assertEqual(launcher.zip_collisions(tmp, ["dir", "file/sub.txt", "ok/a.txt", "ok/new.txt",
                                                           "missing/new.txt"]), ["dir", "file"])


class RewrittenHistoryTests(unittest.TestCase):
    """Update Mandy on a copy whose branch is not an ancestor of the server's any more (the history was rewritten):
    the old state is kept as a backup branch and the copy follows the server's, never left on the stale branch."""

    @staticmethod
    def rev_parse(args):
        if "@{u}" in args:
            return "origin/main"
        if args[-2:] == ("--abbrev-ref", "HEAD"):
            return "main"
        if args[-1] == "refs/heads/dev":
            return "0ld0dev"
        return "0ld0head"

    def call_with(self, call, answers):
        git = FakeGit(dict({"rev-parse": (0, self.rev_parse), "diff": (0, "")}, **answers))
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            os.mkdir(os.path.join(tmp, ".git"))
            code = call(tmp, git)
        return code, git.calls, out.getvalue()

    def switch(self, answers):
        return self.call_with(
            lambda tmp, git: launcher.switch_branch(tmp, "dev", git, build=lambda *a: 0, windows=False), answers)

    def update(self, answers):
        return self.call_with(lambda tmp, git: launcher.run_update(tmp, git, build=lambda *a: 0, windows=False),
                              dict({"rev-list": (0, "3")}, **answers))

    def backups(self, calls):
        return [call for call in calls if call[0] == "branch"]

    def test_a_stale_local_branch_is_kept_and_never_checked_out(self):
        code, calls, out = self.switch({"status": (0, ""), "merge-base": (1, "")})
        self.assertEqual(code, 0, out)
        self.assertNotIn(("checkout", "dev"), calls)
        self.assertFalse(any(call[0] == "pull" for call in calls))
        saved = self.backups(calls)
        self.assertEqual(len(saved), 2, saved)
        self.assertRegex(saved[0][1], r"^backup/before-update-\d{8}-\d{6}$")
        self.assertEqual(saved[0][2], "HEAD")
        self.assertEqual(saved[1], ("branch", saved[0][1] + "-dev", "0ld0dev"))
        self.assertIn(("checkout", "-B", "dev", "--track", "origin/dev"), calls)
        self.assertLess(calls.index(saved[1]), calls.index(("checkout", "-B", "dev", "--track", "origin/dev")))
        self.assertIn("The server's history changed", out)
        self.assertIn(f"To go back: git checkout {saved[0][1]}", out)

    def test_a_diverged_pull_is_kept_as_a_backup_and_moved(self):
        code, calls, out = self.update({"merge-base": (1, "")})
        self.assertEqual(code, 0, out)
        self.assertFalse(any(call[0] == "pull" for call in calls))
        self.assertIn(("merge-base", "--is-ancestor", "HEAD", "@{u}"), calls)
        saved = self.backups(calls)
        self.assertEqual(len(saved), 1, saved)
        self.assertEqual(saved[0][2], "HEAD")
        self.assertIn(("checkout", "-B", "main", "--track", "origin/main"), calls)
        self.assertIn(f"saved as the branch {saved[0][1]}, and main now follows origin/main", out)
        self.assertIn("Updated.", out)

    def test_a_fast_forward_is_unchanged(self):
        code, calls, out = self.update({"merge-base": (0, ""), "pull": (0, "")})
        self.assertEqual(code, 0, out)
        self.assertIn(("pull", "--ff-only"), calls)
        self.assertEqual(self.backups(calls), [])
        self.assertFalse(any(call[0] == "checkout" for call in calls))
        code, calls, out = self.switch({"status": (0, ""), "merge-base": (0, "")})
        self.assertEqual(code, 0, out)
        self.assertIn(("checkout", "dev"), calls)
        self.assertIn(("pull", "--ff-only", "origin", "dev"), calls)
        self.assertEqual(self.backups(calls), [])

    def test_local_changes_still_stop_it(self):
        code, calls, out = self.update({"merge-base": (1, ""), "status": (0, " M tools/x.py\n")})
        self.assertEqual(code, 1)
        self.assertIn("local changes", out)
        self.assertIn("Nothing was changed", out)
        self.assertFalse(any(call[0] in ("branch", "checkout", "pull") for call in calls))
        code, calls, out = self.switch({"status": (0, " M tools/x.py\n"), "merge-base": (1, "")})
        self.assertEqual(code, 1)
        self.assertFalse(any(call[0] in ("branch", "checkout", "pull", "fetch") for call in calls))


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class RewrittenHistoryGitTests(unittest.TestCase):
    """The same with the real git: a bare origin whose main is force-pushed onto a rewritten history that shares
    only the first commit with an old clone (as git.leonida.now's after 2026-11-23)."""

    run_git = staticmethod(ZipToCloneTests.run_git)
    write = staticmethod(ZipToCloneTests.write)
    read = staticmethod(ZipToCloneTests.read)

    def setup_origin(self, tmp):
        work, bare = os.path.join(tmp, "work"), os.path.join(tmp, "origin.git")
        os.mkdir(work)
        self.run_git(work, "init", "-q")
        self.run_git(work, "symbolic-ref", "HEAD", "refs/heads/main")
        self.write(work, {"a.txt": "one\n", "d3d12/x.rs": "v1\n"})
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", "root")
        self.write(work, {"a.txt": "old two\n"})
        self.run_git(work, "commit", "-q", "-am", "old second")
        self.run_git(work, "branch", "dev")
        subprocess.run(["git", "clone", "-q", "--bare", work, bare], capture_output=True, check=True)
        copy = os.path.join(tmp, "copy")
        subprocess.run(["git", "clone", "-q", bare, copy], capture_output=True, check=True)
        old = self.run_git(copy, "rev-parse", "HEAD")
        # The server's history is rewritten from the root on: main and dev no longer contain the copy's commits.
        self.run_git(work, "reset", "-q", "--hard", "HEAD~1")
        self.write(work, {"a.txt": "new two\n", "d3d12/x.rs": "v2\n"})
        self.run_git(work, "commit", "-q", "-am", "new second")
        self.run_git(work, "branch", "-f", "dev")
        self.run_git(work, "push", "-q", "--force", bare, "main", "dev")
        return work, copy, old

    def test_an_old_clone_follows_the_rewritten_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, copy, old = self.setup_origin(tmp)
            self.write(copy, {"game_path.txt": "D:/Games\n"})   # untracked: left alone
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(launcher.run_update(copy, windows=False), 0, out.getvalue())
            self.assertEqual(self.run_git(copy, "rev-parse", "HEAD"), self.run_git(work, "rev-parse", "main"))
            self.assertEqual(self.run_git(copy, "rev-parse", "--abbrev-ref", "HEAD"), "main")
            self.assertEqual(self.run_git(copy, "rev-parse", "--abbrev-ref", "@{u}"), "origin/main")
            self.assertEqual(self.read(copy, "a.txt"), "new two\n")
            self.assertEqual(self.read(copy, "game_path.txt"), "D:/Games\n")
            backup = self.run_git(copy, "branch", "--list", "backup/before-update-*", "--format=%(refname:short)")
            self.assertEqual(self.run_git(copy, "rev-parse", backup), old)
            self.assertIn(f"To go back: git checkout {backup}", out.getvalue())
            self.assertIn("d3d12/ changed", out.getvalue())
            self.assertEqual(launcher.update_status(copy)["kind"], "current")

    def test_a_stale_local_branch_is_not_left_checked_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, copy, old = self.setup_origin(tmp)
            # The copy had followed dev before (its old tip), then went back to main.
            self.run_git(copy, "branch", "dev", old)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = launcher.switch_branch(copy, "dev", build=lambda *a: 0, windows=False)
            self.assertEqual(code, 0, out.getvalue())
            self.assertEqual(self.run_git(copy, "rev-parse", "--abbrev-ref", "HEAD"), "dev")
            self.assertEqual(self.run_git(copy, "rev-parse", "HEAD"), self.run_git(work, "rev-parse", "dev"))
            self.assertEqual(self.run_git(copy, "rev-parse", "--abbrev-ref", "@{u}"), "origin/dev")
            backups = self.run_git(copy, "branch", "--list", "backup/before-update-*",
                                   "--format=%(refname:short)").split()
            self.assertEqual(len(backups), 1, backups)   # HEAD and the old dev were the same commit: one backup
            self.assertEqual(self.run_git(copy, "rev-parse", backups[0]), old)


class ClearShaderCacheTests(unittest.TestCase):
    """Tools > Clear shader cache: the data folder's cache-2 goes, the saves in data/ and anything else stay; refused
    while the game runs."""

    def make(self, root):
        for rel in ("cache-2/images/leonida-image-1.dll", "cache-2/shaders/a.bin", "data/7952987A/saves/x/0",
                    "leonida-settings.txt"):
            path = os.path.join(root, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(b"x" * 1000)
        os.chmod(os.path.join(root, "cache-2", "shaders", "a.bin"), 0o444)   # read-only, as some cache files are

    def test_only_the_cache_goes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp)
            settings = launcher.normalise({"data_dir": tmp})
            self.assertEqual(launcher.shader_cache_dir(settings, windows=True), os.path.join(tmp, "cache-2"))
            self.assertEqual(launcher.folder_size(launcher.shader_cache_dir(settings, windows=True)), 2000)
            done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
            self.assertTrue(done, message)
            self.assertFalse(os.path.exists(os.path.join(tmp, "cache-2")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "data", "7952987A", "saves", "x", "0")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "leonida-settings.txt")))
            # Again: already empty, nothing else touched.
            done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
            self.assertTrue(done)
            self.assertIn("already empty", message)

    def test_the_record_of_earlier_runs_pipelines_is_kept(self):
        """LAUNCHER-CLEAR-CACHE-REBUILD: <cache>/pipelines holds what `leonida warm` (play-nvidia.ps1's precompile)
        reads to know which pipelines to make. Deleted with the rest, the next start found none to make and every
        pipeline was compiled in the game; kept, the compiled ones and the notes of what was made go, so all are
        made again."""
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp)
            pipelines = os.path.join(tmp, "cache-2", "pipelines")
            os.makedirs(pipelines)
            names = list(launcher.KEPT_RECORD) + ["host-pipelines.bin", "warm-done.txt", "warm-bad.txt",
                                                  "library-done.txt", "driver-cache-files.txt"]
            for name in names:
                with open(os.path.join(pipelines, name), "wb") as f:
                    f.write(b"y" * 100)
            os.chmod(os.path.join(pipelines, "warm-done.txt"), 0o444)
            settings = launcher.normalise({"data_dir": tmp})
            cache = launcher.shader_cache_dir(settings, windows=True)
            entries = launcher.shader_cache_entries(cache)
            self.assertEqual(launcher.entries_size(entries), 2000 + 5 * 100)
            done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
            self.assertTrue(done, message)
            self.assertEqual(sorted(os.listdir(cache)), ["pipelines"])
            self.assertEqual(sorted(os.listdir(pipelines)), sorted(launcher.KEPT_RECORD))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "data", "7952987A", "saves", "x", "0")))
            # Only the record left: nothing more to clear.
            self.assertEqual(launcher.shader_cache_entries(cache), [])
            done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
            self.assertTrue(done)
            self.assertIn("already empty", message)
            self.assertEqual(sorted(os.listdir(pipelines)), sorted(launcher.KEPT_RECORD))

    def test_the_record_is_kept_whatever_its_case_on_windows(self):
        """Review of #3310: on Windows the runtime's lowercase paths open `Pipelines\\Known-Pipelines.bin` too, so
        the record is kept whatever its case there; elsewhere the names are the runtime's exactly."""
        for folder, record in (("pipelines", "known-pipelines.bin"), ("Pipelines", "known-pipelines.bin"),
                               ("pipelines", "Known-Pipelines.bin"), ("PIPELINES", "EARLY-PIPELINES.TXT")):
            with self.subTest(folder=folder, record=record), tempfile.TemporaryDirectory() as tmp:
                self.make(tmp)
                pipelines = os.path.join(tmp, "cache-2", folder)
                os.makedirs(pipelines)
                for name in (record, "host-pipelines.bin"):
                    with open(os.path.join(pipelines, name), "wb") as f:
                        f.write(b"y")
                settings = launcher.normalise({"data_dir": tmp})
                cache = launcher.shader_cache_dir(settings, windows=True)
                done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
                self.assertTrue(done, message)
                self.assertEqual(os.listdir(os.path.join(tmp, "cache-2")), [folder])
                self.assertEqual(os.listdir(pipelines), [record])
        # Not Windows: a name of another case is not the runtime's file, and goes.
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "Pipelines"))
            open(os.path.join(tmp, "Pipelines", "known-pipelines.bin"), "wb").close()
            os.makedirs(os.path.join(tmp, "pipelines2"))
            self.assertEqual(launcher.shader_cache_entries(tmp, windows=False),
                             [os.path.join(tmp, "Pipelines"), os.path.join(tmp, "pipelines2")])
            self.assertEqual(launcher.shader_cache_entries(tmp, windows=True), [os.path.join(tmp, "pipelines2")])

    def test_a_folder_that_cannot_be_read_deletes_nothing(self):
        """Review of #3310: a listing that fails, of pipelines/ or of the cache itself, is reported and nothing is
        deleted (it was taken for "delete pipelines/ whole", the record with it, or for an empty cache)."""
        from unittest import mock
        real = os.listdir
        for level in ("pipelines", "cache-2"):
            with self.subTest(level=level), tempfile.TemporaryDirectory() as tmp:
                self.make(tmp)
                pipelines = os.path.join(tmp, "cache-2", "pipelines")
                os.makedirs(pipelines)
                for name in list(launcher.KEPT_RECORD) + ["host-pipelines.bin"]:
                    with open(os.path.join(pipelines, name), "wb") as f:
                        f.write(b"y")
                before = sorted(os.path.relpath(os.path.join(r, n), tmp) for r, _, fs in os.walk(tmp) for n in fs)
                target = os.path.normcase(os.path.join(tmp, *level.split("/")) if level == "cache-2" else pipelines)

                def failing(path=".", _target=target):
                    if os.path.normcase(os.fspath(path)) == _target:
                        raise PermissionError(13, "Access is denied", os.fspath(path))
                    return real(path)
                settings = launcher.normalise({"data_dir": tmp})
                cache = launcher.shader_cache_dir(settings, windows=True)
                with mock.patch.object(launcher.os, "listdir", failing):
                    with self.assertRaises(OSError):
                        launcher.shader_cache_entries(cache)
                    done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
                self.assertFalse(done, message)
                self.assertIn("Access is denied", message)
                self.assertNotIn("already empty", message)
                after = sorted(os.path.relpath(os.path.join(r, n), tmp) for r, _, fs in os.walk(tmp) for n in fs)
                self.assertEqual(after, before)

    def test_the_kept_names_are_the_runtimes(self):
        """KEPT_RECORD names the files leonida-gpu writes the record in and `leonida warm` reads it from."""
        gpu = Path(launcher.REPO) / "d3d12" / "crates" / "leonida-gpu" / "src" / "pipeline"
        known = (gpu / "known.rs").read_text(encoding="utf-8")
        library = (gpu / "library.rs").read_text(encoding="utf-8")
        warm = (Path(launcher.REPO) / "d3d12" / "apps" / "leonida" / "src" / "warm.rs").read_text(encoding="utf-8")
        self.assertIn('const PIPELINES: &str = "known-pipelines.bin";', known)
        self.assertIn('const SHADERS: &str = "known-shaders.bin";', known)
        self.assertIn('const EARLY_FILE: &str = "early-pipelines.txt";', library)
        self.assertIn('.with_file_name("pipelines")', warm)
        self.assertIn('dir.join("warm-done.txt")', warm)
        self.assertNotIn("warm-done.txt", launcher.KEPT_RECORD)
        self.assertNotIn("host-pipelines.bin", launcher.KEPT_RECORD)

    def test_refused_while_the_game_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp)
            done, message = launcher.clear_shader_cache(launcher.normalise({"data_dir": tmp}), running=lambda: True)
            self.assertFalse(done)
            self.assertIn("Close the game", message)
            self.assertTrue(os.path.isdir(os.path.join(tmp, "cache-2", "images")))

    def test_the_name_is_the_start_scripts(self):
        script = (Path(launcher.REPO) / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        self.assertIn(f'$env:LEONIDA_CACHE_DIR = Join-Path $Data "{launcher.SHADER_CACHE}"', script)

    def test_an_advanced_cache_dir_is_the_one_cleared(self):
        """Review of #3272: LEONIDA_CACHE_DIR typed in the advanced options is the cache PLAY uses on both systems
        (-More over play-d3d12.ps1's; play-linux.sh's environment), so it is the one Clear shader cache deletes."""
        with tempfile.TemporaryDirectory() as tmp:
            self.make(tmp)
            mine = os.path.join(tmp, "my cache")
            os.makedirs(os.path.join(mine, "shaders"))
            with open(os.path.join(mine, "shaders", "a.bin"), "wb") as f:
                f.write(b"x")
            settings = launcher.normalise({"data_dir": tmp, "advanced": f"LEONIDA_CACHE_DIR={mine}"})
            for windows in (True, False):
                self.assertEqual(launcher.shader_cache_dir(settings, windows=windows, environ={}), mine)
            done, message = launcher.clear_shader_cache(settings, running=lambda: False, windows=True)
            self.assertTrue(done, message)
            self.assertFalse(os.path.exists(mine))
            self.assertTrue(os.path.isdir(os.path.join(tmp, "cache-2")))   # the default one is not the one in use

    def test_the_default_data_folder_and_sizes(self):
        default = launcher.shader_cache_dir(launcher.normalise({}), windows=True)
        self.assertEqual(default, os.path.join(launcher.local_data_dir(), "Leonida", "d3d12", "cache-2"))
        self.assertEqual(launcher.size_text(512), "512 B")
        self.assertEqual(launcher.size_text(3 << 30), "3.0 GB")
        self.assertEqual(launcher.size_text(1536 << 20), "1.5 GB")


class ControlsTests(unittest.TestCase):
    """The Controls page's binds: LEONIDA_KBM_BINDS in kbm.rs's syntax, read back into rows, keys from Tk's events."""

    def test_round_trip(self):
        text = "both:R=none;both:G=X;foot:V=RB;vehicle:Up=RT;foot:Numpad0=LeftY+;both:MouseRight=LT"
        rows = launcher.parse_kbm_binds(text)
        self.assertEqual(rows[:3], [("both", "R", "none"), ("both", "G", "X"), ("foot", "V", "RB")])
        self.assertEqual(launcher.kbm_binds_text(rows), text)
        # Any case, spaces, kbm.rs's other names: read into the page's spelling.
        self.assertEqual(launcher.parse_kbm_binds(" Both : g = x ; FOOT:num3=a; vehicle:return=y;foot:escape=b"),
                         [("both", "G", "X"), ("foot", "Numpad3", "A"), ("vehicle", "Enter", "Y"),
                          ("foot", "Esc", "B")])
        # PlayStation's names, as an older launcher wrote them, read into kbm.rs's first ones.
        self.assertEqual(launcher.parse_kbm_binds("both:G=Square;foot:H=cross;foot:J=Circle;foot:K=TRIANGLE"),
                         [("both", "G", "X"), ("foot", "H", "A"), ("foot", "J", "B"), ("foot", "K", "Y")])
        self.assertEqual(launcher.parse_kbm_binds(""), [])
        self.assertEqual(launcher.kbm_binds_text([("both", "", "X"), ("foot", "Q", "RB")]), "foot:Q=RB")
        # Unreadable or reserved: None, so the page keeps the text instead.
        for bad in ("G=Square", "feet:G=RT", "foot:F13=RT", "foot:G=Jump", "both:F1=A", "both:CapsLock=LT",
                    "foot:Numpad10=RT", "foot:G"):
            self.assertIsNone(launcher.parse_kbm_binds(bad), bad)

    def test_keys_of_events(self):
        cases = {"a": "A", "Z": "Z", "5": "5", "F5": "F5", "F12": "F12", "KP_0": "Numpad0", "KP_9": "Numpad9",
                 "KP_Up": "Up", "Up": "Up", "Left": "Left", "space": "Space", "Return": "Enter", "KP_Enter": "Enter",
                 "Escape": "Esc", "Tab": "Tab", "BackSpace": "Backspace", "Shift_L": "LShift", "Shift_R": "RShift",
                 "Control_L": "LCtrl", "Control_R": "RCtrl", "Prior": "PageUp", "Next": "PageDown",
                 "Alt_L": "LAlt", "Caps_Lock": "CapsLock", "F1": "F1"}
        for keysym, name in cases.items():
            self.assertEqual(launcher.kbm_key_of_event(keysym), name, keysym)
        self.assertEqual(launcher.kbm_key_of_event("", 1), "MouseLeft")
        self.assertEqual(launcher.kbm_key_of_event("", 3), "MouseRight")
        for keysym, button in (("", 2), ("F13", 0), ("eacute", 0), ("XF86AudioPlay", 0), ("semicolon", 0)):
            self.assertIsNone(launcher.kbm_key_of_event(keysym, button), keysym)

    def test_reserved_keys(self):
        self.assertEqual(set(launcher.KBM_RESERVED), {"F1", "F3", "F4", "F8", "F9", "LAlt", "RAlt", "CapsLock"})
        for keysym in ("F1", "F3", "F4", "F8", "F9", "Alt_L", "Alt_R", "Caps_Lock"):
            self.assertIn(launcher.kbm_key_of_event(keysym), launcher.KBM_RESERVED, keysym)
        for keysym in ("F2", "F5", "F12", "r"):
            self.assertNotIn(launcher.kbm_key_of_event(keysym), launcher.KBM_RESERVED, keysym)

    def test_settings_and_play(self):
        self.assertEqual(launcher.normalise({})["kbm_binds"], "")
        self.assertEqual(launcher.normalise({"kbm_binds": 5})["kbm_binds"], "")
        self.assertEqual(launcher.normalise({"kbm_binds": "both:G=Square"})["kbm_binds"], "both:G=Square")
        s = launcher.normalise({"kbm_binds": "both:R=none;both:G=Square"})
        self.assertEqual(launcher.extra_variables(s)["LEONIDA_KBM_BINDS"], "both:R=none;both:G=Square")
        self.assertNotIn("LEONIDA_KBM_BINDS", launcher.extra_variables(launcher.normalise({"kbm_binds": "  "})))
        # A LEONIDA_KBM_BINDS typed in the advanced options wins.
        s["advanced"] = "LEONIDA_KBM_BINDS=foot:V=RB"
        self.assertEqual(launcher.extra_variables(s)["LEONIDA_KBM_BINDS"], "foot:V=RB")
        # PLAY passes it with -More, and Copy my info lists it.
        command = launcher.play_command(launcher.normalise({"game_dir": "D:\\G", "kbm_binds": "both:G=Square"}),
                                        repo="R", windows=True)
        self.assertIn("LEONIDA_KBM_BINDS='both:G=Square'", command[-1])
        info = launcher.info_text(launcher.normalise({"kbm_binds": "both:G=Square"}), "abc", [], "3.12", "8.6",
                                  "Windows 11")
        self.assertIn("LEONIDA_KBM_BINDS=both:G=Square", info)

    def test_every_name_is_the_runtimes(self):
        """Each scope, key and action the page can write is one kbm.rs reads (its key_named, action_named and the
        scopes of entry()), and the reserved keys are its RESERVED ones: the names are taken from kbm.rs's text."""
        import re
        source = Path(os.environ.get("LEONIDA_KBM_RS") or
                      ROOT / "d3d12" / "crates" / "leonida-hle" / "src" / "modules" / "gameinput" / "kbm.rs")
        text = source.read_text(encoding="utf-8") if source.is_file() else ""
        if "fn key_named" not in text:
            self.skipTest("kbm.rs has no LEONIDA_KBM_BINDS yet (#3276 not merged): set LEONIDA_KBM_RS to its file")

        def literals(function):
            body = text[text.index(f"fn {function}("):]
            body = body[:body.index("\n}\n")]
            return {w for arm in re.findall(r'^\s*((?:"[^"]+"\s*\|?\s*)+)=>', body, re.M)
                    for w in re.findall(r'"([^"]+)"', arm)}
        keys = literals("key_named")
        actions = literals("action_named")
        for name in launcher.KBM_NAMED_KEYS + launcher.KBM_RESERVED:
            if not (name.startswith("F") and name[1:].isdigit()):
                self.assertIn(name.lower(), keys, name)
        self.assertIn('strip_prefix("numpad")', text)
        self.assertIn("(1..=12).contains(&n)", text)
        for name, _label in launcher.KBM_ACTIONS:
            if name != "none":
                self.assertIn(name.lower(), actions, name)
        self.assertIn('eq_ignore_ascii_case("none")', text)
        self.assertEqual(set(launcher.KBM_ACTION_ALIASES), {"cross", "circle", "square", "triangle"} & actions)
        # The page's actions are exactly action_named's, by their first name.
        body = text[text.index("fn action_named("):]
        body = body[:body.index("\n}\n")]
        firsts = set(re.findall(r'^\s*"([^"]+)"[^=\n]*=>', body, re.M))
        self.assertEqual({n.lower() for n in launcher.KBM_PAD}, firsts)
        self.assertEqual(len(launcher.KBM_PAD), len(firsts))
        for scope in launcher.KBM_SCOPES:
            self.assertIn(f'"{scope}" => Scope::', text)
        reserved = text[text.index("const RESERVED"):]
        reserved = reserved[:reserved.index("];")]
        for word in ("F1 opens", "F3 shows", "F4 opens", "F8 is", "F9 is", "VK_LMENU", "VK_RMENU", "VK_CAPITAL"):
            self.assertIn(word, reserved)
        self.assertEqual(reserved.count("(VK_"), 8)


class KeyBindingPageTests(unittest.TestCase):
    """The Controls page's layout: kbm.rs's default tables, LEONIDA_KBM_BINDS read and written back, conflicts, Undo
    and the default layout."""

    def test_the_drawn_keyboard_fits_its_height(self):
        board_w, board_h = 26.6, 6.3
        u = launcher.kbm_key_unit(900, launcher.KBM_BOARD_MAX_H, board_w, board_h)
        self.assertLessEqual(u * board_h + 4, launcher.KBM_BOARD_MAX_H)
        self.assertLessEqual(u * board_w, 900)
        narrow = launcher.kbm_key_unit(300, launcher.KBM_BOARD_MAX_H, board_w, board_h)
        self.assertAlmostEqual(narrow, 300 / board_w)   # a narrow window: the width limits it
        self.assertEqual(launcher.kbm_key_unit(0, 100, board_w, board_h), 0.0)

    def test_the_page_fits_one_screen(self):
        """No vertical scrolling on Controls at the launcher's default window (1120x740 at 96 dpi; a 1600x900
        screen gets it too) and at the one a 1366x768 screen gets (1120x675)."""
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("Tkinter is unavailable")
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        # run_gui loads the system's language: the tests after this one read English.
        strings = dict(launcher.STRINGS)
        self.addCleanup(lambda: (launcher.STRINGS.clear(), launcher.STRINGS.update(strings)))
        seen = {}

        def measure():
            app = root.report_callback_exception.__self__
            app.show("Controls")
            for width, height in ((1120, 740), (1120, 675)):
                root.geometry(f"{app.px(width)}x{app.px(height)}+0+0")
                for _ in range(3):
                    root.update()
                canvas = app.scroll_canvases["Controls"]
                seen[(width, height)] = (canvas.yview(), canvas.winfo_height(), canvas.bbox("all"))

        with tempfile.TemporaryDirectory() as tmp:
            with (patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop", measure),
                  patch.object(launcher, "load_settings", return_value=settings(data_dir=tmp, game_dir="")),
                  patch.object(launcher, "update_status", return_value={"kind": "current", "behind": 0}),
                  patch.object(launcher, "rail_version", return_value=""),
                  patch.object(launcher, "graphics_cards", return_value=[]),
                  patch("tkinter.messagebox.showerror") as showerror):
                self.assertEqual(launcher.run_gui(), 0, showerror.call_args)
        for size, (view, shown, box) in seen.items():
            self.assertEqual(tuple(view), (0.0, 1.0), f"{size}: the page is {box[3]} px tall for {shown} px")

    KBM_RS = ROOT / "d3d12" / "crates" / "leonida-hle" / "src" / "modules" / "gameinput" / "kbm.rs"
    # The default layout written as LEONIDA_KBM_BINDS entries (kbm.rs's SHARED, FOOT_ONLY and VEHICLE_ONLY).
    DEFAULTS = ("both:A=LeftX-;both:D=LeftX+;both:Space=A;both:F=Y;both:R=X;both:Tab=LB;both:C=RS;both:Esc=Menu;"
                "both:P=Menu;both:M=View;both:Up=DpadUp;both:Down=DpadDown;both:Left=DpadLeft;both:Right=DpadRight;"
                "both:Enter=A;both:Backspace=B;both:Z=DpadDown;both:Y=Y;both:I=RightY+;both:K=RightY-;both:J=RightX-;"
                "both:L=RightX+;foot:W=LeftY+;foot:S=LeftY-;foot:MouseLeft=RT;foot:MouseRight=LT;foot:LShift=LS;"
                "foot:LCtrl=B;foot:Q=RB;foot:E=Y;vehicle:W=RT;vehicle:S=LT;vehicle:LShift=LeftY+;"
                "vehicle:Numpad8=LeftY+;vehicle:LCtrl=LeftY-;vehicle:Numpad5=LeftY-;vehicle:Numpad4=LeftX-;"
                "vehicle:Numpad6=LeftX+;vehicle:E=LS;vehicle:MouseLeft=RB;vehicle:X=B;vehicle:H=B;vehicle:Q=DpadLeft")

    def test_the_defaults_parse_from_a_fixture_string(self):
        empty = {"foot": [], "vehicle": []}
        layout, kept = launcher.kbm_apply(self.DEFAULTS, empty)
        self.assertEqual(kept, [])
        self.assertTrue(launcher.kbm_same(layout, launcher.kbm_default_layout()))
        self.assertEqual(launcher.kbm_layout_text(launcher.kbm_default_layout()), "")

    def test_the_defaults_are_kbm_rs_tables(self):
        """KBM_DEFAULT_* are kbm.rs's SHARED, FOOT_ONLY and VEHICLE_ONLY, read from its text, in its order."""
        import re
        text = self.KBM_RS.read_text(encoding="utf-8") if self.KBM_RS.is_file() else ""
        if "const VEHICLE_ONLY" not in text:
            self.skipTest("kbm.rs has no default tables here")
        keys = {"VK_SPACE": "Space", "VK_ENTER_EXIT": "F", "VK_TAB": "Tab", "VK_ESCAPE": "Esc", "VK_UP": "Up",
                "VK_DOWN": "Down", "VK_LEFT": "Left", "VK_RIGHT": "Right", "VK_RETURN": "Enter",
                "VK_BACK": "Backspace", "VK_MOUSE_LEFT": "MouseLeft", "VK_MOUSE_RIGHT": "MouseRight",
                "VK_LSHIFT": "LShift", "VK_LCONTROL": "LCtrl", "VK_NUMPAD4": "Numpad4", "VK_NUMPAD5": "Numpad5",
                "VK_NUMPAD6": "Numpad6", "VK_NUMPAD8": "Numpad8"}
        buttons = {"A": "A", "B": "B", "X": "X", "Y": "Y", "LEFT_SHOULDER": "LB", "RIGHT_SHOULDER": "RB",
                   "LEFT_STICK": "LS", "RIGHT_STICK": "RS", "MENU": "Menu", "VIEW": "View", "UP": "DpadUp",
                   "DOWN": "DpadDown", "LEFT": "DpadLeft", "RIGHT": "DpadRight"}

        def table(name):
            body = text[text.index(f"const {name}: &[Bind] = &["):]
            body = body[:body.index("\n];")]
            binds = []
            for key, to in re.findall(r"^\s*\((b'.'|VK_\w+),\s*To::(\w+(?:\([^)]*\))?)\),", body, re.M):
                key = key[2] if key.startswith("b'") else keys[key]
                if to.startswith("Button("):
                    action = buttons[to[7:-1]]
                elif to in ("LeftTrigger", "RightTrigger"):
                    action = "LT" if to == "LeftTrigger" else "RT"
                else:
                    axis, push = re.match(r"(\w+)\((-?[\d.]+)\)", to).groups()
                    action = axis + ("+" if float(push) > 0 else "-")
                binds.append((key, action))
            return tuple(binds)
        self.assertEqual(table("SHARED"), launcher.KBM_DEFAULT_SHARED)
        self.assertEqual(table("FOOT_ONLY"), launcher.KBM_DEFAULT_FOOT)
        self.assertEqual(table("VEHICLE_ONLY"), launcher.KBM_DEFAULT_VEHICLE)

    def test_every_action_has_one_meaning_in_each_table(self):
        for table in launcher.KBM_TABLES:
            names = [m[0] for m in launcher.KBM_MEANINGS[table]]
            self.assertEqual(sorted(names), sorted(launcher.KBM_PAD), table)
            for _action, short, group, icon in launcher.KBM_MEANINGS[table]:
                self.assertIn(group, launcher.KBM_GROUPS)
                self.assertTrue(short and icon)
        # Every default key's action is shown in its table.
        for table, binds in launcher.kbm_default_layout().items():
            for _key, action in binds:
                self.assertIsNotNone(launcher.kbm_meaning(table, action), (table, action))

    def test_round_trip(self):
        editor = launcher.KbmEditor("")
        editor.bind("foot", "X", "G")                        # a second key for reload
        editor.bind("vehicle", "LS", "Numpad0", "E")         # the horn on Num 0, E freed
        editor.bind("foot", "RT", "V", "MouseLeft")          # shoot on V, the left button freed
        editor.unbind("foot", "View", "M")
        text = editor.text()
        # In the tables' order, a replaced key's entry where the key was.
        self.assertEqual(text, "foot:V=RT;foot:G=X;foot:M=none;foot:MouseLeft=none;vehicle:Numpad0=LS;"
                               "vehicle:E=none")
        layout, kept = launcher.kbm_apply(text)
        self.assertEqual(kept, [])
        self.assertTrue(launcher.kbm_same(layout, editor.layout))
        self.assertEqual(launcher.kbm_apply(launcher.kbm_layout_text(layout))[0], layout)
        # The same change in both tables is one `both:` entry; a key with two actions writes both.
        editor = launcher.KbmEditor("")
        editor.bind("foot", "View", "N", "M")
        editor.bind("vehicle", "View", "N", "M")
        self.assertEqual(editor.text(), "both:N=View;both:M=none")
        layout = launcher.kbm_default_layout()
        layout["foot"].append(("G", "X"))
        layout["foot"].append(("G", "Y"))
        self.assertEqual(launcher.kbm_layout_text(layout), "foot:G=X;foot:G=Y")
        self.assertTrue(launcher.kbm_same(launcher.kbm_apply("foot:G=X;foot:G=Y")[0], layout))

    def test_conflicts(self):
        editor = launcher.KbmEditor("")
        # Q is Cover on foot: replacing reload's R by Q swaps, cover gets R.
        done = editor.bind("foot", "X", "Q", "R")
        self.assertEqual(done, {"changed": True, "taken": [], "swapped": ["RB"]})
        self.assertEqual(launcher.kbm_keys(editor.layout, "foot", "X"), ["Q"])
        self.assertEqual(launcher.kbm_keys(editor.layout, "foot", "RB"), ["R"])
        # Added beside its keys, a key is taken from the action that had it.
        done = editor.bind("foot", "LS", "C")
        self.assertEqual(done, {"changed": True, "taken": ["RS"], "swapped": []})
        self.assertEqual(launcher.kbm_keys(editor.layout, "foot", "RS"), [])
        self.assertEqual(launcher.kbm_keys(editor.layout, "foot", "LS"), ["LShift", "C"])
        # The vehicle's table is its own: C is still look behind there.
        self.assertEqual(launcher.kbm_keys(editor.layout, "vehicle", "RS"), ["C"])
        # A key it already has: nothing.
        self.assertEqual(editor.bind("foot", "LS", "C")["changed"], False)
        # Replacing a key by one it already has drops the replaced one.
        self.assertEqual(editor.bind("foot", "LS", "C", "LShift")["changed"], True)
        self.assertEqual(launcher.kbm_keys(editor.layout, "foot", "LS"), ["C"])
        layout, _kept = launcher.kbm_apply(editor.text())
        self.assertTrue(launcher.kbm_same(layout, editor.layout))

    def test_undo_and_reset(self):
        editor = launcher.KbmEditor("foot:G=X")
        self.assertFalse(editor.undo())
        editor.bind("foot", "RB", "T", "Q")
        editor.bind("vehicle", "RT", "Up", "W")
        self.assertTrue(editor.undo())
        self.assertEqual(editor.text(), "foot:T=RB;foot:G=X;foot:Q=none")
        self.assertTrue(editor.undo())
        self.assertEqual(editor.text(), "foot:G=X")
        self.assertTrue(editor.reset())
        self.assertEqual(editor.text(), "")
        self.assertFalse(editor.reset())
        self.assertTrue(editor.undo())
        self.assertEqual(editor.text(), "foot:G=X")

    def test_unknown_and_reserved_keys(self):
        editor = launcher.KbmEditor("")
        for key in ("F1", "F3", "F4", "F8", "F9", "LAlt", "RAlt", "CapsLock", "F13", "MouseMiddle", "Wheel", "",
                    "semicolon"):
            with self.assertRaises(ValueError, msg=key):
                editor.bind("foot", "X", key)
        with self.assertRaises(ValueError):
            editor.bind("foot", "Jump", "G")
        with self.assertRaises(ValueError):
            editor.bind("both", "X", "G")
        self.assertEqual(editor.history, [])
        # Entries the page cannot read are kept as they are, after its own.
        editor = launcher.KbmEditor("foot:F1=A;vehicle:N=FutureAction;foot:G=X")
        self.assertEqual(editor.kept, ["foot:F1=A", "vehicle:N=FutureAction"])
        self.assertEqual(editor.text(), "foot:G=X;foot:F1=A;vehicle:N=FutureAction")

    def test_mouse_speed(self):
        self.assertEqual(launcher.mouse_speed_value(""), 1.0)
        self.assertEqual(launcher.mouse_speed_value("1.35"), 1.35)
        self.assertEqual(launcher.mouse_speed_value("abc"), 1.0)
        self.assertEqual(launcher.mouse_speed_value("50"), 10.0)
        self.assertEqual(launcher.mouse_speed_text(1.0), "")
        self.assertEqual(launcher.mouse_speed_text(1.349), "1.35")
        self.assertEqual(launcher.mouse_speed_text(2.0), "2")
        s = launcher.normalise({"mouse_speed": "1.5", "mouse_invert_y": True})
        self.assertEqual(launcher.extra_variables(s)["LEONIDA_MOUSE_SENSITIVITY"], "1.5")
        self.assertEqual(launcher.extra_variables(s)["LEONIDA_MOUSE_INVERT_Y"], "1")
        self.assertEqual(launcher.normalise({"mouse_speed": "fast"})["mouse_speed"], "")
        default = launcher.extra_variables(launcher.normalise({}))
        self.assertNotIn("LEONIDA_MOUSE_SENSITIVITY", default)
        self.assertNotIn("LEONIDA_MOUSE_INVERT_Y", default)
        # Advanced's value wins.
        s["advanced"] = "LEONIDA_MOUSE_SENSITIVITY=3"
        self.assertEqual(launcher.extra_variables(s)["LEONIDA_MOUSE_SENSITIVITY"], "3")
        # The runtime reads these names, with these bounds.
        source = ROOT / "d3d12" / "crates" / "leonida-hle" / "src" / "modules" / "gameinput.rs"
        if source.is_file():
            text = source.read_text(encoding="utf-8")
            self.assertIn('num("LEONIDA_MOUSE_SENSITIVITY", 1.0, 0.1, 10.0)', text)
            self.assertIn('"LEONIDA_MOUSE_INVERT_Y"', text)


class LinuxPlayTests(unittest.TestCase):
    """Linux PLAY: play-linux.sh gets the Controls page's binds and the advanced options in its environment (the
    runtime inherits it), Advanced winning; the shader cache is the one play-linux.sh uses (review of #3272)."""

    def test_variables_reach_play_linux(self):
        settings = launcher.normalise({"game_dir": "/games/game", "kbm_binds": "both:G=Square",
                                       "advanced": "LEONIDA_HW_RT=1"})
        command = launcher.play_command(settings, repo="/r", windows=False)
        self.assertEqual(command[0], "env")
        self.assertIn("LEONIDA_KBM_BINDS=both:G=Square", command)
        self.assertIn("LEONIDA_HW_RT=1", command)
        self.assertEqual(command[command.index("sh"):][:2], ["sh", os.path.join("/r", "scripts", "play-linux.sh")])
        # Advanced wins over the Controls page.
        settings = launcher.normalise({"game_dir": "/games/game", "kbm_binds": "both:G=Square",
                                       "advanced": "LEONIDA_KBM_BINDS=both:H=Cross"})
        command = launcher.play_command(settings, repo="/r", windows=False)
        self.assertIn("LEONIDA_KBM_BINDS=both:H=Cross", command)
        self.assertNotIn("LEONIDA_KBM_BINDS=both:G=Square", command)
        # Nothing to pass: the script alone, as before.
        command = launcher.play_command(launcher.normalise({"game_dir": "/games/game"}), repo="/r", windows=False)
        self.assertEqual(command[0], "sh")

    def test_the_linux_cache_is_play_linux_shs(self):
        settings = launcher.normalise({"data_dir": "/ignored"})
        self.assertEqual(launcher.shader_cache_dir(settings, windows=False,
                                                   environ={"XDG_DATA_HOME": "/x", "HOME": "/h"}),
                         os.path.join("/x", "leonida", "cache"))
        self.assertEqual(launcher.shader_cache_dir(settings, windows=False, environ={"HOME": "/h"}),
                         os.path.join("/h", ".local", "share", "leonida", "cache"))
        self.assertEqual(launcher.shader_cache_dir(settings, windows=False,
                                                   environ={"LEONIDA_CACHE_DIR": "/c", "HOME": "/h"}),
                         os.path.normpath(os.path.join(launcher.REPO, "/c")))   # "/c" on Linux itself
        self.assertEqual(launcher.shader_cache_dir(settings, windows=True),
                         os.path.join("/ignored", launcher.SHADER_CACHE))
        script = (Path(launcher.REPO) / "scripts" / "play-linux.sh").read_text(encoding="utf-8")
        self.assertIn("data=${XDG_DATA_HOME:-$HOME/.local/share}/leonida", script)
        self.assertIn("LEONIDA_CACHE_DIR=${LEONIDA_CACHE_DIR:-$data/cache}", script)


class SplitBindsTests(unittest.TestCase):
    """Entries the Controls page cannot read are kept beside the rows it edits (review of #3272)."""

    def test_no_t_call_passes_text(self):
        # t(text, **values): a placeholder named {text} made t() fail with two values for `text` (the Controls page
        # crashed as soon as it showed an entry it cannot read).
        source = (Path(launcher.__file__)).read_text(encoding="utf-8")
        self.assertNotRegex(source, r"\bt\((?:[^()]|\([^()]*\))*\btext=")
        self.assertEqual(launcher.t("Kept as saved (the page cannot read it): {entries}", entries="x:Y=Z"),
                         "Kept as saved (the page cannot read it): x:Y=Z")

    def test_readable_and_kept(self):
        rows, kept = launcher.split_kbm_binds("both:G=Square;vehicle:N=FutureAction; foot:F1=A ;foot:V=RB")
        self.assertEqual(rows, [("both", "G", "X"), ("foot", "V", "RB")])
        self.assertEqual(kept, ["vehicle:N=FutureAction", "foot:F1=A"])
        self.assertEqual(launcher.split_kbm_binds(""), ([], []))


class NeededFilesTests(unittest.TestCase):
    """What PLAY fetches first for the card (needed_files), the FSR 3 note, the FidelityFX fetcher."""

    @staticmethod
    def card(*names, known=True):
        vendors = [launcher.card_vendor(n) for n in names]
        return {"known": known, "nvidia": "nvidia" in vendors, "vendor": vendors[0] if vendors else "",
                "vram": 8 << 30, "names": list(names)}

    @staticmethod
    def put(repo, *rels):
        for rel in rels:
            path = os.path.join(repo, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "wb").close()

    DLSS = ("d3d12/nvidia-sdk/DLSS/lib/Windows_x86_64/x64/nvsdk_ngx_d.lib",
            "d3d12/nvidia-sdk/DLSS/lib/Windows_x86_64/rel/nvngx_dlss.dll",
            "d3d12/nvidia-sdk/Streamline/bin/x64/sl.interposer.dll")
    FFX = ("d3d12/amd-sdk/FidelityFX/bin/amd_fidelityfx_loader_dx12.dll",
           "d3d12/amd-sdk/FidelityFX/bin/amd_fidelityfx_framegeneration_dx12.dll")

    def test_each_card_with_nothing_there(self):
        with tempfile.TemporaryDirectory() as repo:
            cases = {"NVIDIA GeForce RTX 4070 Laptop GPU": ["get_dlss"],
                     "NVIDIA GeForce RTX 5080": ["get_dlss"],
                     "NVIDIA GeForce RTX 3060": ["get_dlss", "get_fidelityfx"],
                     "NVIDIA GeForce RTX 2080 SUPER": ["get_dlss", "get_fidelityfx"],
                     "NVIDIA GeForce GTX 1660": ["get_fidelityfx"],
                     "AMD Radeon RX 9070": ["get_fidelityfx"],
                     "Intel(R) Arc(TM) B580 Graphics": ["get_fidelityfx"]}
            for name, want in cases.items():
                self.assertEqual(launcher.needed_files(self.card(name), repo, windows=True), want, name)

    def test_nothing_once_the_files_are_there(self):
        with tempfile.TemporaryDirectory() as repo:
            self.put(repo, *self.DLSS)
            self.assertEqual(launcher.needed_files(self.card("NVIDIA GeForce RTX 4070"), repo, windows=True), [])
            self.assertEqual(launcher.needed_files(self.card("NVIDIA GeForce RTX 3060"), repo, windows=True),
                             ["get_fidelityfx"])
            self.put(repo, *self.FFX)
            for name in ("NVIDIA GeForce RTX 3060", "AMD Radeon RX 9070", "Intel(R) Arc(TM) B580 Graphics"):
                self.assertEqual(launcher.needed_files(self.card(name), repo, windows=True), [], name)
        with tempfile.TemporaryDirectory() as repo:
            self.put(repo, *self.DLSS[:2])   # DLSS without Streamline: the DLSS fetch again (it takes both)
            self.assertEqual(launcher.needed_files(self.card("NVIDIA GeForce RTX 4070"), repo, windows=True),
                             ["get_dlss"])
            self.put(repo, self.FFX[0])      # one DLL of the two: still fetched
            self.assertIn("get_fidelityfx", launcher.needed_files(self.card("AMD Radeon RX 9070"), repo, windows=True))

    def test_nothing_without_a_card_or_off_windows(self):
        with tempfile.TemporaryDirectory() as repo:
            self.assertEqual(launcher.needed_files(self.card(known=False), repo, windows=True), [])
            self.assertEqual(launcher.needed_files(self.card("AMD Radeon RX 9070"), repo, windows=False), [])
            # card_facts of an unread class: known False, nothing fetched.
            self.assertEqual(launcher.needed_files(launcher.card_facts([]), repo, windows=True), [])

    def test_card_facts_names_the_judged_cards(self):
        entries = card_class(("NVIDIA GeForce RTX 4060", 8), ("AMD Radeon RX 9070", 16))
        self.assertEqual(launcher.card_facts(entries, "radeon")["names"], ["AMD Radeon RX 9070"])
        self.assertEqual(len(launcher.card_facts(entries)["names"]), 2)

    def test_the_rtx_40_50_test_is_the_scripts(self):
        script = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        self.assertIn(r"$card -match 'RTX\s*(40|50)\d\d'", script)
        self.assertEqual(launcher.DLSS_FG_CARD.pattern, r"RTX\s*(40|50)\d\d")

    def test_the_folder_is_the_scripts(self):
        script = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        self.assertIn(r"Join-Path $root 'amd-sdk\FidelityFX\bin'", script)
        self.assertEqual(launcher.fidelityfx_dir("R"), os.path.join("R", "d3d12", "amd-sdk", "FidelityFX", "bin"))

    def test_the_chosen_modes_count(self):
        """Review of #3272: an RTX 4070 with FSR 3 chosen fetched only NVIDIA's files and started without AMD's."""
        rtx40 = self.card("NVIDIA GeForce RTX 4070")
        fsr = launcher.normalise({"fsr_frame_gen": True, "dlss": False})
        with tempfile.TemporaryDirectory() as repo:
            self.assertEqual(launcher.needed_files(rtx40, repo, windows=True, settings=fsr), ["get_fidelityfx"])
            # DLSS kept as the upscaler with FSR 3: both.
            both = launcher.normalise({"fsr_frame_gen": True, "dlss": True})
            self.assertEqual(launcher.needed_files(rtx40, repo, windows=True, settings=both),
                             ["get_dlss", "get_fidelityfx"])
            # Neither DLSS nor DLSS frame generation on an RTX 40: nothing of NVIDIA's.
            off = launcher.normalise({"no_frame_gen": True, "dlss": False})
            self.assertEqual(launcher.needed_files(rtx40, repo, windows=True, settings=off), [])
            # The defaults (DLSS, DLSS frame generation) on an RTX 40: NVIDIA's, as before.
            self.assertEqual(launcher.needed_files(rtx40, repo, windows=True, settings=launcher.normalise({})),
                             ["get_dlss"])
            # FSR 3 chosen when no card was read: AMD's still.
            self.assertEqual(launcher.needed_files(self.card(known=False), repo, windows=True, settings=fsr),
                             ["get_fidelityfx"])
            # AMD, whatever is chosen: AMD's (the card decides as before).
            self.assertEqual(launcher.needed_files(self.card("AMD Radeon RX 9070"), repo, windows=True,
                                                   settings=off), ["get_fidelityfx"])
            self.put(repo, *self.FFX)
            self.assertEqual(launcher.needed_files(rtx40, repo, windows=True, settings=fsr), [])
            self.assertEqual(launcher.needed_files(rtx40, repo, windows=False, settings=fsr), [])

    def test_the_options_recorded_are_those_passed(self):
        """Review of #3272: a mode saved while PLAY's downloads ran was recorded as passed (start_game read the live
        settings after them), so the next PLAY left it out of -Chosen. The snapshot is taken with the command."""
        card = self.card("NVIDIA GeForce RTX 4070")
        settings = launcher.normalise({"dlss": True, "dlss_mode": "quality"})
        snapshot = launcher.launch_snapshot(dict(settings), card)
        settings["dlss_mode"] = "performance"   # saved while the download runs
        self.assertIn("quality", json.loads(snapshot))
        self.assertNotIn("performance", json.loads(snapshot))
        self.assertIn("Dlss", launcher.chosen_switches(launcher.switch_args(settings), snapshot))
        # start_game records the snapshot it was given, not the settings as they are once the downloads are done.
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        body = source[source.index("        def start_game("):source.index("        def fetch_chain(")]
        self.assertIn('self.settings["last_switches"] = snapshot', body)
        self.assertNotIn("switch_args(", body)
        # The player's own switches, not the card's output: an AMD card's -NoDlss is no choice of theirs.
        amd = self.card("AMD Radeon RX 9070")
        self.assertNotIn("-NoDlss", json.loads(launcher.launch_snapshot(dict(settings), amd)))

    def test_a_new_card_is_no_change_of_the_players(self):
        """Review of #3272: after an NVIDIA PLAY, choosing the AMD card only made -Chosen name Adapter, Dlss,
        FrameGen, NoDlss and SmoothMotion, so the F1 menu's saved DLSS, frame generation and Smooth Motion were
        dropped from its file. -Chosen compares the player's own switches; the card's part goes as -CardMask."""
        settings = launcher.normalise({"dlss": True, "dlss_mode": "quality", "frame_gen": 2, "smooth_motion": True,
                                       "adapter": ""})
        settings["last_switches"] = launcher.launch_snapshot(dict(settings))   # the NVIDIA PLAY
        settings["adapter"] = "AMD Radeon RX 9070"
        chosen = launcher.chosen_switches(launcher.switch_args(settings), settings["last_switches"])
        self.assertEqual(chosen, ["Adapter"])
        amd = self.card("AMD Radeon RX 9070")
        command = launcher.play_command(dict(launcher.for_card(settings, amd), game_dir="D:\\G"), repo="R",
                                        windows=True, chosen=chosen, mask=launcher.card_mask(amd))
        self.assertEqual(command[command.index("-Chosen") + 1], "Adapter")
        self.assertEqual(command[command.index("-CardMask") + 1], "NoDlss,NoFrameGen,SmoothMotion")
        # play() computes -Chosen from the player's settings (dict(self.settings)), not from for_card's.
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        body = source[source.index("        def play(self, diagnostic=False"):source.index("        def start_game(")]
        self.assertIn("chosen=chosen_switches(switch_args(own)", body)

    def test_fsr3_note(self):
        self.assertIsNone(launcher.fsr3_note("dlss", False, True))
        self.assertIsNone(launcher.fsr3_note("fsr", True, True))
        self.assertIn("PLAY downloads them first", launcher.fsr3_note("fsr", False, True))
        self.assertIn("Tools", launcher.fsr3_note("fsr", False, False))

    def test_no_switch_play_always_fetches_what_is_missing(self):
        # The "Download the files my card needs" row is gone: an old saved value is dropped, PLAY fetches needed_files.
        self.assertNotIn("fetch_needed", launcher.DEFAULTS)
        self.assertNotIn("fetch_needed", launcher.normalise({"fetch_needed": False}))
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        self.assertNotIn('"fetch_needed"', source)
        self.assertIn("fetches = needed_files(card, settings=settings)", source)

    FETCHER = ROOT / "d3d12" / "scripts" / "get-amd-fidelityfx.ps1"
    UPSCALER = "amd_fidelityfx_upscaler_dx12.dll"

    def test_the_fetcher_pins_and_checks(self):
        text = self.FETCHER.read_text(encoding="utf-8")
        self.assertIn("https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/$Tag/Kits/FidelityFX",
                      text)
        self.assertIn("[string]$Tag = 'v2.4.0'", text)
        self.assertIn("Get-AuthenticodeSignature", text)
        self.assertIn("Advanced Micro Devices", text)
        # The two DLLs fsr.rs loads and, with -Upscaler, the one fsr4.rs loads, each with a size and a git blob hash.
        names = set(__import__("re").findall(
            r"'(amd_fidelityfx_\w+\.dll)' = @\{ Size = \d+; Blob = '[0-9a-f]{40}'(?:; Sha256 = '[0-9A-F]{64}')? \}", text))
        self.assertEqual(names, set(launcher.FIDELITYFX_DLLS) | {self.UPSCALER})
        fsr = (ROOT / "d3d12" / "crates" / "leonida-gpu" / "src" / "fsr.rs").read_text(encoding="utf-8")
        for name in launcher.FIDELITYFX_DLLS:
            self.assertIn(f'"{name}"', fsr)
        # FSR 4's upscaler: fetched only when asked (-Upscaler), pinned by SHA-256 too, and the name fsr4.rs loads.
        self.assertIn("[switch]$Upscaler", text)
        self.assertIn("Sha256 = 'AAD4FCCCCB29084A655F9A4F9F613BD22C8C03FB4A0F8840148CC6543B4CCACE'", text)
        self.assertIn("Get-FileHash $Path -Algorithm SHA256", text)
        fsr4 = (ROOT / "d3d12" / "crates" / "leonida-gpu" / "src" / "fsr4.rs").read_text(encoding="utf-8")
        self.assertIn(f'"{self.UPSCALER}"', fsr4)
        # The structure versions fsr.rs speaks are v2.4.0's (frame generation 4.0.2, its DX12 swap chain 4.0.0).
        self.assertIn("const FRAMEGENERATION_VERSION: u32 = (4 << 22) | 2;", fsr)
        self.assertIn("const SWAPCHAIN_VERSION: u32 = 4 << 22;", fsr)
        cmd = (ROOT / "d3d12" / "Get-AMD-FidelityFX.cmd").read_bytes()
        self.assertIn(b"scripts\\get-amd-fidelityfx.ps1", cmd)
        self.assertIn(b"\r\n", cmd)

    @unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
    def test_the_fetcher_keeps_nothing_it_cannot_check(self):
        # A copy of d3d12\scripts in a scratch d3d12, and files "from GitHub" (-From) that are not AMD's: nothing kept.
        with tempfile.TemporaryDirectory() as tmp:
            scripts = os.path.join(tmp, "d3d12", "scripts")
            os.makedirs(scripts)
            shutil.copy2(self.FETCHER, scripts)
            fake = os.path.join(tmp, "from")
            os.makedirs(fake)
            for name in launcher.FIDELITYFX_DLLS:
                with open(os.path.join(fake, name), "wb") as f:
                    f.write(b"MZ not AMD's")
            done = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join(scripts, "get-amd-fidelityfx.ps1"), "-From", fake],
                                  capture_output=True, text=True, timeout=120)
            self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("were not kept", done.stdout)
            kit = os.path.join(tmp, "d3d12", "amd-sdk", "FidelityFX")
            self.assertFalse(launcher.fidelityfx_present(tmp))
            self.assertFalse(os.path.exists(os.path.join(kit, "download")))
            self.assertFalse(os.path.exists(os.path.join(kit, "bin")))
            # An unknown tag has no pins: refused before anything.
            done = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join(scripts, "get-amd-fidelityfx.ps1"), "-Tag", "v9.9.9", "-From", fake],
                                  capture_output=True, text=True, timeout=120)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("No sizes and hashes are pinned", done.stdout)
            # -Upscaler with a fake upscaler as well: nothing kept either.
            with open(os.path.join(fake, self.UPSCALER), "wb") as f:
                f.write(b"MZ not AMD's")
            done = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join(scripts, "get-amd-fidelityfx.ps1"), "-Upscaler", "-From", fake],
                                  capture_output=True, text=True, timeout=120)
            self.assertNotEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("were not kept", done.stdout)
            self.assertFalse(os.path.exists(os.path.join(kit, "bin")))


class NoControlCharactersTests(unittest.TestCase):
    """A backslash before a, b, f, n, r, t or v in a Python string written to a file becomes a control character
    (docs/launcher.md had a BEL and a BS in a path): the docs, the launcher and its translations hold none but tab,
    LF and CR."""

    def test_none(self):
        files = sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "tools" / "launcher_i18n").glob("*.json")) + [
            ROOT / "tools" / "leonida_launcher.py", ROOT / "d3d12" / "README.md", ROOT / "README.md"]
        found = []
        for path in files:
            data = path.read_bytes()
            bad = [i for i, c in enumerate(data) if c < 32 and c not in (9, 10, 13)]
            if bad:
                found.append(f"{path.relative_to(ROOT)}: byte {data[bad[0]]:#04x} at {bad[0]} ({len(bad)} in all)")
        self.assertEqual(found, [])


class CacheDirGuardTests(unittest.TestCase):
    """Clear shader cache with an Advanced LEONIDA_CACHE_DIR (review of #3272, P1): a relative value is made absolute
    from where the runtime starts, and a path that holds or sits in the saves, the game, Mandy's folder, the data
    folder or the home folder, or a drive's root, is never deleted."""

    def settings(self, tmp, cache):
        return launcher.normalise({"data_dir": os.path.join(tmp, "Data"), "game_dir": os.path.join(tmp, "Game"),
                                   "advanced": f"LEONIDA_CACHE_DIR={cache}"})

    def test_relative_is_made_absolute_from_where_the_runtime_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self.settings(tmp, "my-cache")
            self.assertEqual(launcher.shader_cache_dir(s, windows=True),
                             os.path.normpath(os.path.join(launcher.REPO, "d3d12", "my-cache")))
            self.assertEqual(launcher.shader_cache_dir(s, windows=False),
                             os.path.normpath(os.path.join(launcher.REPO, "my-cache")))
            # Inside Mandy's own folder: refused, nothing deleted.
            done, message = launcher.clear_shader_cache(s, running=lambda: False, windows=True)
            self.assertFalse(done)
            self.assertIn("not deleted", message)

    def test_overlapping_folders_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rel in ("Data/data/saves/x/0", "Game/game_scarlett_master.exe", "elsewhere/cache/a.bin"):
                path = os.path.join(tmp, *rel.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").close()
            for cache in (os.path.join(tmp, "Data"), os.path.join(tmp, "Data", "data"),
                          os.path.join(tmp, "Data", "data", "saves"), os.path.join(tmp, "Game"),
                          os.path.join(tmp, "Game", "sub"), tmp, launcher.REPO,
                          os.path.join(launcher.REPO, "d3d12"), os.path.expanduser("~"),
                          os.path.abspath(os.sep)):
                s = self.settings(tmp, cache)
                done, message = launcher.clear_shader_cache(s, running=lambda: False, windows=True)
                self.assertFalse(done, cache)
                self.assertTrue(os.path.isfile(os.path.join(tmp, "Data", "data", "saves", "x", "0")), cache)
                self.assertTrue(os.path.isfile(os.path.join(tmp, "Game", "game_scarlett_master.exe")), cache)
            # A cache of its own elsewhere is cleared.
            s = self.settings(tmp, os.path.join(tmp, "elsewhere", "cache"))
            done, message = launcher.clear_shader_cache(s, running=lambda: False, windows=True)
            self.assertTrue(done, message)
            self.assertFalse(os.path.exists(os.path.join(tmp, "elsewhere", "cache")))
            # The default cache beside the saves stays allowed.
            self.assertIsNone(launcher.cache_dir_problem(os.path.join(tmp, "Data", "cache-2"),
                                                         launcher.normalise({"data_dir": os.path.join(tmp, "Data")})))


class RuntimeDirTests(unittest.TestCase):
    """runtime_dir resolves LEONIDA_CACHE_DIR and LEONIDA_DATA_DIR as PLAY's runtime does (review of #3272): Advanced
    first, Linux's inherited environment next, then each system's default; relative values from where the runtime
    starts, ~ left as it is (the runtime does not expand it). Clear shader cache protects the effective saves."""

    def test_inherited_and_typed_values_resolve_alike(self):
        s = launcher.normalise({"data_dir": "/ignored"})
        # Linux, inherited relative: from the checkout, as play-linux.sh's runtime sees it.
        self.assertEqual(launcher.runtime_dir(s, "LEONIDA_CACHE_DIR", windows=False,
                                              environ={"LEONIDA_CACHE_DIR": "rel", "HOME": "/h"}),
                         os.path.normpath(os.path.join(launcher.REPO, "rel")))
        # A typed ~ is not expanded: the runtime takes it literally, relative to where it starts.
        typed = launcher.normalise({"advanced": "LEONIDA_CACHE_DIR=~/c"})
        self.assertEqual(launcher.runtime_dir(typed, "LEONIDA_CACHE_DIR", windows=False, environ={"HOME": "/h"}),
                         os.path.normpath(os.path.join(launcher.REPO, "~/c")))
        self.assertEqual(launcher.runtime_dir(typed, "LEONIDA_CACHE_DIR", windows=True),
                         os.path.normpath(os.path.join(launcher.REPO, "d3d12", "~/c")))
        # Windows ignores an inherited value (play-d3d12.ps1 sets its own); Advanced wins there.
        self.assertEqual(launcher.runtime_dir(s, "LEONIDA_DATA_DIR", windows=True,
                                              environ={"LEONIDA_DATA_DIR": "/elsewhere"}),
                         os.path.join("/ignored", "data"))

    def test_the_effective_saves_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            xdg = os.path.join(tmp, "xdg")
            saves = os.path.join(xdg, "leonida", "data")
            os.makedirs(os.path.join(saves, "7952987A", "saves"))
            s = launcher.normalise({"data_dir": os.path.join(tmp, "Data")})
            env = {"XDG_DATA_HOME": xdg, "HOME": os.path.join(tmp, "home")}
            # Linux default saves, and a cache typed onto them or their parent: refused.
            for cache in (saves, os.path.join(xdg, "leonida")):
                self.assertIsNotNone(launcher.cache_dir_problem(cache, s, windows=False, environ=env), cache)
            # An Advanced LEONIDA_DATA_DIR elsewhere is protected too (both systems).
            custom = os.path.join(tmp, "MySaves")
            s2 = launcher.normalise({"data_dir": os.path.join(tmp, "Data"),
                                     "advanced": f"LEONIDA_DATA_DIR={custom}"})
            for windows in (True, False):
                self.assertIsNotNone(launcher.cache_dir_problem(custom, s2, windows=windows, environ=env), windows)
                self.assertIsNotNone(launcher.cache_dir_problem(os.path.join(custom, "x"), s2, windows=windows,
                                                                environ=env), windows)
            # The Linux default cache beside them stays allowed.
            self.assertIsNone(launcher.cache_dir_problem(os.path.join(xdg, "leonida", "cache"), s, windows=False,
                                                         environ=env))


class OutputPumpTests(unittest.TestCase):
    """Issue #3175: with -Log off the runtime's stderr comes through the pipe, and the window's pump drained the whole
    queue in one turn with one insert per line, so the window stopped answering clicks while it caught up."""

    def queued(self, items):
        lines = launcher.queue.Queue()
        for item in items:
            lines.put(item)
        return lines

    def test_a_turn_takes_at_most_the_batch_and_leaves_the_rest_queued(self):
        game = object()
        lines = self.queued(("line", game, f"{i}\n") for i in range(launcher.OUTPUT_BATCH * 3 + 5))
        turn = launcher.take_output(lines)
        # One insert's worth: the whole batch in one item, in order, and the rest left for the next turns.
        self.assertEqual(len(turn), 1)
        self.assertEqual(turn[0][:2], ("lines", game))
        self.assertEqual(turn[0][2], [f"{i}\n" for i in range(launcher.OUTPUT_BATCH)])
        self.assertEqual(lines.qsize(), launcher.OUTPUT_BATCH * 2 + 5)
        self.assertEqual(launcher.take_output(lines, limit=3)[0][2],
                         [f"{launcher.OUTPUT_BATCH + i}\n" for i in range(3)])
        self.assertEqual(launcher.take_output(self.queued([])), [])

    def test_runs_are_joined_per_process_and_kept_in_order(self):
        old, new = object(), object()
        status = {"kind": "current", "behind": 0}
        lines = self.queued([("line", old, "a\n"), ("line", old, "b\n"), ("exit", old, 0), ("update", None, status),
                             ("line", old, "late\n"), ("line", new, "c\n"), ("line", new, "d\n")])
        turn = launcher.take_output(lines)
        self.assertEqual([(k, p, v) for k, p, v in turn],
                         [("lines", old, ["a\n", "b\n"]), ("exit", old, 0), ("update", None, status),
                          ("lines", old, ["late\n"]), ("lines", new, ["c\n", "d\n"])])
        self.assertTrue(lines.empty())

    # The two tests above are #3192's (1mshy), as written there; those below are this launcher's.

    def test_info_and_rail_items_keep_their_place(self):
        game = object()
        lines = self.queued([("line", game, "a\n"), ("info", None, "info"), ("line", game, "b\n"),
                             ("rail", None, "abc1234"), ("line", game, "c\n"), ("line", game, "d\n")])
        self.assertEqual(launcher.take_output(lines),
                         [("lines", game, ["a\n"]), ("info", None, "info"), ("lines", game, ["b\n"]),
                          ("rail", None, "abc1234"), ("lines", game, ["c\n", "d\n"])])

    def test_a_flood_of_10001_lines_is_one_insert_a_turn(self):
        game = object()
        lines = self.queued(("line", game, "x\n") for _ in range(10_001))
        turns = []
        while not lines.empty():
            turns.append(launcher.take_output(lines))
        self.assertEqual([len(turn) for turn in turns], [1] * 6)   # 5 full batches and the last line
        self.assertEqual(sum(len(turn[0][2]) for turn in turns), 10_001)
        self.assertEqual(launcher.OUTPUT_RESUME_MS, 10)

    def test_the_window_pump_goes_through_take_output(self):
        # The pump lives in run_gui (Tk only): its source must take the queue through take_output, never drain it
        # line by line, and come back after OUTPUT_RESUME_MS while more is queued.
        import ast
        tree = ast.parse((ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8"))
        pumps = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "pump"]
        self.assertEqual(len(pumps), 1)
        calls = {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
                 for c in ast.walk(pumps[0]) if isinstance(c, ast.Call)}
        self.assertIn("take_output", calls)
        self.assertNotIn("get_nowait", calls)
        self.assertIn("OUTPUT_RESUME_MS", {n.id for n in ast.walk(pumps[0]) if isinstance(n, ast.Name)})


class EffectiveConsoleTests(unittest.TestCase):
    """The Play card's commit-limit warning follows the profile the next PLAY runs: the launcher's when it was changed
    since the last PLAY (-Chosen), else the F1 menu's LEONIDA_MENU_CONSOLE (play-nvidia.ps1)."""

    LOW, RAM = 40 * 1024 ** 3, 32 * 1024 ** 3

    def unchanged(self, **values):
        s = settings(**values)
        s["last_switches"] = launcher.json.dumps(launcher.switch_args(s))
        return s

    def warns(self, s, menu):
        x = launcher.effective_console(s, menu, windows=True) == "series-x"
        return launcher.memory_note(x, self.LOW, self.RAM, short=True) is not None

    def test_an_unchanged_launcher_profile_leaves_the_f1_menus(self):
        s = self.unchanged(series_s=True)
        self.assertEqual(launcher.effective_console(s, {"LEONIDA_MENU_CONSOLE": "series-x"}, windows=True), "series-x")
        self.assertTrue(self.warns(s, {"LEONIDA_MENU_CONSOLE": "series-x"}))
        x = self.unchanged(series_x=True)
        self.assertEqual(launcher.effective_console(x, {"LEONIDA_MENU_CONSOLE": "series-s"}, windows=True), "series-s")
        self.assertFalse(self.warns(x, {"LEONIDA_MENU_CONSOLE": "series-s"}))

    def test_a_profile_changed_since_the_last_play_wins(self):
        s = settings(series_s=True)
        s["last_switches"] = launcher.json.dumps(launcher.switch_args(settings()))   # Series X at the last PLAY
        self.assertEqual(launcher.effective_console(s, {"LEONIDA_MENU_CONSOLE": "series-x"}, windows=True), "series-s")
        self.assertFalse(self.warns(s, {"LEONIDA_MENU_CONSOLE": "series-x"}))
        x = settings()
        x["last_switches"] = launcher.json.dumps(launcher.switch_args(settings(series_s=True)))
        self.assertTrue(self.warns(x, {"LEONIDA_MENU_CONSOLE": "series-s"}))
        # Another option changed since: the profile still counts as unchanged.
        other = self.unchanged(series_s=True)
        other["dlss"] = False
        self.assertTrue(self.warns(other, {"LEONIDA_MENU_CONSOLE": "series-x"}))

    def test_without_a_menu_console_the_launchers(self):
        for s in (self.unchanged(series_s=True), settings(series_s=True)):
            self.assertEqual(launcher.effective_console(s, {}, windows=True), "series-s")
            self.assertFalse(self.warns(s, {}))
            self.assertFalse(self.warns(s, {"LEONIDA_MENU_CONSOLE": ""}))   # unset: the command line's
            self.assertFalse(self.warns(s, {"LEONIDA_MENU_CONSOLE": "xbox"}))
        self.assertEqual(launcher.effective_console(self.unchanged(), {}, windows=True), "series-x")

    def test_the_first_play_follows_the_menu(self):
        # No last PLAY: the launcher passes -Chosen none, so play-d3d12.ps1 counts nothing as typed.
        s = settings(series_s=True)
        self.assertEqual(launcher.chosen_switches(launcher.switch_args(s), s["last_switches"]), [])
        self.assertIn("none", launcher.play_command(s, repo="R", windows=True, chosen=[]))
        self.assertEqual(launcher.effective_console(s, {"LEONIDA_MENU_CONSOLE": "Series-X"}, windows=True),
                         "series-x")

    def test_linux_reads_no_menu_file(self):
        s = settings(series_x=False)
        self.assertEqual(launcher.effective_console(s, {"LEONIDA_MENU_CONSOLE": "series-x"}, windows=False),
                         "series-s")


class NvidiaCacheNoteTests(unittest.TestCase):
    def test_the_note_names_the_setting_and_where_it_is(self):
        note = launcher.NVIDIA_CACHE_NOTE
        for words in ("Shader Cache Size", "Unlimited", "Global Settings", "not per program"):
            self.assertIn(words, note)


class AdvancedOptionTests(unittest.TestCase):
    def test_pairs_are_read_and_the_rest_is_reported(self):
        values, wrong = launcher.parse_advanced(
            "LEONIDA_SUBMIT_SENDER=1; LEONIDA_TIMELINE='420+480,20,t.txt'\nPATH=C:\\x;nothing; lower_case=1;"
            'LEONIDA_Q="a"b"')
        self.assertEqual(values, {"LEONIDA_SUBMIT_SENDER": "1", "LEONIDA_TIMELINE": "420+480,20,t.txt"})
        self.assertEqual(wrong, ["PATH=C:\\x", "nothing", "lower_case=1", 'LEONIDA_Q="a"b"'])
        self.assertEqual(launcher.parse_advanced(""), ({}, []))

    def test_variables_go_to_more_through_command(self):
        s = settings(game_dir=r"C:\it's here", advanced="LEONIDA_X=o'k", dred=True)
        command = launcher.play_command(s, repo="R", windows=True, chosen=["Log"], extra={"LEONIDA_Y": "2"})
        self.assertEqual(command[:5], ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command"])
        self.assertEqual(len(command), 6)
        script = os.path.join("R", "scripts", "play-d3d12.ps1")
        self.assertEqual(command[5], "& " + launcher.ps_quote(script) + " -Game 'C:\\it''s here' -Chosen 'Log' "
                         "-More @{LEONIDA_X='o''k'; LEONIDA_D3D12_DRED='1'; LEONIDA_Y='2'}; exit $LASTEXITCODE")
        # Nothing to pass: the plain -File command, as before.
        self.assertIn("-File", launcher.play_command(settings(advanced="junk"), repo="R", windows=True))

    def test_typographic_quotes_are_doubled(self):
        # PowerShell ends a single-quoted string at U+2018-U+201B too.
        self.assertEqual(launcher.ps_quote("Tony’s; x"), "'Tony’’s; x'")
        self.assertEqual(launcher.ps_quote("a'b‘c"), "'a''b‘‘c'")

    def test_the_script_takes_more_as_a_table(self):
        text = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        self.assertIn("[hashtable]$More", text)
        self.assertIn("$NoFrameGen", text)

    def test_frame_generation_off(self):
        self.assertEqual(launcher.switch_args(settings(no_frame_gen=True)), ["-NoFrameGen"])
        # Off in Settings wins over a multiplier saved earlier; FSR replaces DLSS's.
        self.assertEqual(launcher.switch_args(settings(no_frame_gen=True, frame_gen=2)), ["-NoFrameGen"])
        self.assertEqual(launcher.switch_args(settings(fsr_frame_gen=True, frame_gen=2)), ["-FsrFrameGen"])
        self.assertEqual(launcher.switch_args(settings(frame_gen=2)), ["-FrameGen", "2"])

    def test_frame_limit_goes_to_more_and_advanced_wins(self):
        self.assertEqual(launcher.extra_variables(settings()), {})
        self.assertEqual(launcher.extra_variables(settings(fg_limit="40")), {"LEONIDA_FG_LIMIT_FPS": "40"})
        self.assertEqual(launcher.extra_variables(settings(fg_limit="40", advanced="LEONIDA_FG_LIMIT_FPS=28")),
                         {"LEONIDA_FG_LIMIT_FPS": "28"})
        self.assertEqual(launcher.normalise({"fg_limit": "999"})["fg_limit"], "")
        text = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        self.assertIn("$FsrFrameGen", text)

    def test_new_settings_are_checked(self):
        got = launcher.normalise({"language": "xx", "dred": "yes", "advanced": 3, "no_frame_gen": 1})
        self.assertEqual((got["language"], got["dred"], got["advanced"], got["no_frame_gen"]), ("", False, "", False))
        kept = launcher.normalise({"language": "fr", "dred": True, "advanced": "LEONIDA_A=1"})
        self.assertEqual((kept["language"], kept["dred"], kept["advanced"]), ("fr", True, "LEONIDA_A=1"))


class NewControlsTests(unittest.TestCase):
    """The frame generation multiplier, the window shape with how the picture fills it, and the graphics card: the
    lists Settings offers and the switches they give (scripts/play-d3d12.ps1, d3d12/scripts/play-nvidia.ps1)."""

    def test_the_multiplier_goes_with_dlss_frame_generation_only(self):
        # Mode DLSS (neither flag) with a multiplier: -FrameGen n; FSR and Off drop it (-NoFrameGen wins over both).
        for n in (2, 3, 4, 5, 6):
            self.assertEqual(launcher.switch_args(settings(frame_gen=n)), ["-FrameGen", str(n)])
        self.assertEqual(launcher.switch_args(settings(frame_gen=3, fsr_frame_gen=True)), ["-FsrFrameGen"])
        self.assertEqual(launcher.switch_args(settings(frame_gen=3, no_frame_gen=True)), ["-NoFrameGen"])
        self.assertEqual(launcher.switch_args(settings(frame_gen=3, no_frame_gen=True, fsr_frame_gen=True)),
                         ["-NoFrameGen"])
        self.assertEqual(launcher.switch_args(settings(frame_gen=0)), [])   # Auto: the script's own choice

    def test_the_multiplier_list_is_what_the_scripts_take(self):
        options = launcher.frame_gen_options()
        self.assertEqual([v for v, _ in options], ["0", "2", "3", "4", "5", "6"])
        self.assertEqual(dict(options)["2"], "2x")
        self.assertTrue(all("RTX 50" in label for v, label in options if v in "3456"))
        wrapper = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        self.assertIn("[ValidateSet(0, 2, 3, 4, 5, 6)][int]$FrameGen", wrapper)
        nvidia = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        self.assertIn("[ValidateRange(2, 6)][int]$FrameGen", nvidia)

    def test_an_old_file_with_frame_gen_2_shows_2x(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "launcher.json")
            Path(path).write_text('{"game_dir": "D:/g", "frame_gen": 2}', encoding="utf-8")
            loaded = launcher.load_settings(path)
        self.assertEqual(loaded["frame_gen"], 2)
        self.assertEqual(dict(launcher.frame_gen_options())[str(loaded["frame_gen"])], "2x")
        self.assertEqual(launcher.switch_args(loaded), ["-FrameGen", "2"])

    def test_window_shape_and_how_the_picture_fills_it(self):
        self.assertEqual(launcher.switch_args(settings(aspect="21:9")), ["-Aspect", "21:9"])
        self.assertEqual(launcher.switch_args(settings(aspect="auto", present_scale="stretch")),
                         ["-Aspect", "auto", "-PresentScale", "stretch"])
        self.assertEqual(launcher.switch_args(settings(present_scale="stretch")), [])   # only with -Aspect
        # Every shape offered is one the script's pattern takes; a saved shape of another kind stays a choice.
        nvidia = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        self.assertIn("[ValidatePattern('" + launcher.ASPECT.pattern + "')][string]$Aspect", nvidia)
        values = [v for v, _ in launcher.aspect_options("")]
        self.assertEqual(values, ["", "auto", "21:9", "32:9", "16:10"])
        self.assertTrue(all(launcher.ASPECT.match(v) for v in values if v))
        self.assertEqual(launcher.aspect_options("2.39")[-1], ("2.39", "2.39"))
        self.assertEqual(len(launcher.aspect_options("21:9")), 5)

    def test_the_card_list_from_the_registry(self):
        entries = [
            {"DriverDesc": "Intel(R) Arc(TM) Graphics", "MatchingDeviceId": r"PCI\VEN_8086&DEV_7D55"},
            {"DriverDesc": "NVIDIA GeForce RTX 4070 Laptop GPU", "MatchingDeviceId": r"pci\ven_10de&dev_2820"},
            {"DriverDesc": "nvidia geforce rtx 4070 laptop gpu", "MatchingDeviceId": r"pci\ven_10de&dev_2820"},
            {"DriverDesc": "Microsoft Basic Render Driver"},
            {"DriverDesc": "Microsoft Basic Display Adapter", "MatchingDeviceId": r"PCI\CC_0300"},
            {"DriverDesc": "Parsec Virtual Display Adapter", "MatchingDeviceId": r"Root\Parsec\VDA"},
            {"DriverDesc": "  ", "MatchingDeviceId": r"PCI\VEN_1002"},
            {"MatchingDeviceId": r"PCI\VEN_1002"},
            {"DriverDesc": 7},
            "not a dict",
            {"DriverDesc": "AMD Radeon RX 7800 XT"},
        ]
        self.assertEqual(launcher.display_adapters(lambda: entries),
                         ["Intel(R) Arc(TM) Graphics", "NVIDIA GeForce RTX 4070 Laptop GPU", "AMD Radeon RX 7800 XT"])

        def broken():
            raise OSError("no registry")
        self.assertEqual(launcher.display_adapters(broken), [])
        self.assertEqual(launcher.display_adapters(lambda: []), [])
        self.assertEqual(launcher.read_display_class(windows=False), [])

    def test_a_card_is_stored_as_text_the_script_and_adapter_take(self):
        self.assertEqual(launcher.adapter_value("NVIDIA GeForce RTX 5070"), "NVIDIA GeForce RTX 5070")
        self.assertEqual(launcher.adapter_value("Intel(R) Arc(TM) Graphics"), "Intel(R) Arc(TM) Graphics")
        # Characters ADAPTER refuses: the longest part it takes, which the card's name still contains (the runtime
        # looks for the text in each card's name).
        odd = "Radeon® RX 7800 XT Graphics"
        self.assertEqual(launcher.adapter_value(odd), "RX 7800 XT Graphics")
        long = "A" * 70
        self.assertEqual(launcher.adapter_value(long), "A" * 64)
        for name in (odd, long, "NVIDIA GeForce RTX 5070", '"quoted"; calc'):
            value = launcher.adapter_value(name)
            self.assertTrue(launcher.ADAPTER.match(value), name)
            self.assertIn(value.lower(), name.lower())
        self.assertEqual(launcher.adapter_value("®™"), "")
        options = launcher.adapter_options(["NVIDIA GeForce RTX 5070", "®™"], "")
        self.assertEqual(options, [("", "Default"), ("NVIDIA GeForce RTX 5070", "NVIDIA GeForce RTX 5070")])
        # A saved value no card gives (an index, a card taken out) is kept as a choice.
        self.assertEqual(launcher.adapter_options([], "#1"), [("", "Default"), ("#1", "#1")])
        self.assertEqual(launcher.switch_args(settings(adapter="NVIDIA GeForce RTX 5070")),
                         ["-Adapter", "NVIDIA GeForce RTX 5070"])

    def test_the_default_command_is_unchanged(self):
        fresh = launcher.normalise({"game_dir": "D:/Games/TheGame"})
        self.assertEqual((fresh["frame_gen"], fresh["aspect"], fresh["present_scale"], fresh["adapter"]),
                         (0, "", "", ""))
        command = launcher.play_command(fresh, repo="R", windows=True)
        self.assertEqual(command, ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join("R", "scripts", "play-d3d12.ps1"), "-Game", "D:/Games/TheGame"])


GB = 1024 ** 3


def card_class(*cards):
    """Display class entries (read_display_class) for (name, memory in GB or None) pairs, on the PCI bus."""
    entries = []
    for name, memory in cards:
        entry = {"DriverDesc": name, "MatchingDeviceId": r"PCI\VEN_0000&DEV_0000"}
        if memory is not None:
            entry[launcher.CARD_MEMORY] = int(memory * GB)
        entries.append(entry)
    return entries


def rule_values(**changes):
    values = {"rt": "hw", "dlss": True, "dlss_mode": "", "fg_mode": "dlss", "aspect": "", "precompile_all": False}
    values.update(changes)
    return values


def launch(console="series-x", rt="hw", frame_gen=0, advanced="", menu=None, last=None, fg_mode="dlss", **extra):
    """launch_values (Windows) of the launcher's settings for those choices and the F1 menu's file `menu`. The switches
    are those of the last PLAY (nothing changed since) unless `last` gives the settings the last PLAY had."""
    s = settings(series_s=console == "series-s", hardware_rt=rt == "hw", frame_gen=frame_gen, advanced=advanced,
                 no_frame_gen=fg_mode == "off", fsr_frame_gen=fg_mode == "fsr", **extra)
    s["last_switches"] = json.dumps(launcher.switch_args(s if last is None else last))
    return launcher.launch_values(s, menu or {}, windows=True)


def rules(card, console="series-x", rt="hw", frame_gen=0, advanced="", menu=None, last=None, **values):
    """settings_rules for the controls `values` (rt and fg_mode included) over launch() of the same choices."""
    values = rule_values(rt=rt, **values)
    return launcher.settings_rules(values, card, launch(console, rt, frame_gen, advanced, menu, last,
                                                        values["fg_mode"]))


class SettingsRulesTests(unittest.TestCase):
    """settings_rules: frame generation with ray tracing as play-nvidia.ps1 of #3230 decides it (Series X under 20 GB
    of video memory off unless LEONIDA_FG_WITH_RT=1, =0 off everywhere, never the automatic 2x), and the NVIDIA-only
    controls greyed without an NVIDIA card. The registry is stubbed: no hardware is read."""

    CHOOSE = "With ray tracing, frame generation runs only when asked: choose 2x"
    MEMORY = "Series X with ray tracing needs 20 GB of video memory for frame generation"
    UNLOCKED = "Frame generation with ray tracing: unlocked in Advanced (LEONIDA_FG_WITH_RT=1)"
    OFF = "Frame generation is off with ray tracing: LEONIDA_FG_WITH_RT=0 in Advanced"
    NVIDIA = "DLSS and Smooth Motion need an NVIDIA RTX card"
    UNTESTED = "Not tested on AMD/Intel cards yet"

    def test_the_matrix_of_console_memory_and_unlock(self):
        rows = []
        for console in ("series-s", "series-x"):
            for memory in (8, 16, 24):
                card = launcher.card_facts(card_class(("NVIDIA GeForce RTX 4070", memory)))
                for unlock in (None, "1", "0"):
                    for multiplier in (2, 0):
                        advanced = "" if unlock is None else f"LEONIDA_FG_WITH_RT={unlock}"
                        enabled, notes = rules(card, console, advanced=advanced, frame_gen=multiplier)
                        held = unlock == "0" or (console == "series-x" and memory < 20 and unlock != "1")
                        name = (console, memory, unlock, multiplier)
                        rows.append(name)
                        self.assertEqual(enabled["fg_mode"], not held, name)
                        self.assertEqual(enabled["frame_gen"], not held, name)
                        self.assertEqual(enabled["fg_limit"], not held, name)
                        lines = notes["fg"][0].split("\n") if notes["fg"] else []
                        if unlock == "0":
                            self.assertEqual(notes["fg"], (self.OFF, True), name)
                        elif held:
                            self.assertEqual(notes["fg"], (self.MEMORY, True), name)
                        else:
                            unlocked = console == "series-x" and memory < 20 and unlock == "1"
                            want = ([self.UNLOCKED] if unlocked else []) + ([self.CHOOSE] if multiplier == 0 else [])
                            self.assertEqual(lines, want, name)
                            self.assertFalse(notes["fg"] and notes["fg"][1], name)   # muted, not a warning
                        # Nothing NVIDIA-only greyed on an NVIDIA card, and no card or ray tracing note.
                        self.assertTrue(enabled["dlss"] and enabled["fg_dlss"] and enabled["smooth_motion"], name)
                        self.assertIsNone(notes["nvidia"], name)
                        self.assertIsNone(notes["rt"], name)
        self.assertEqual(len(rows), 2 * 3 * 3 * 2)

    def test_without_ray_tracing_nothing_changes(self):
        card = launcher.card_facts(card_class(("NVIDIA GeForce RTX 4060", 8)))
        for advanced in ("", "LEONIDA_FG_WITH_RT=0", "LEONIDA_FG_WITH_RT=1"):
            enabled, notes = rules(card, rt="off", advanced=advanced)
            self.assertTrue(enabled["fg_mode"] and enabled["frame_gen"] and enabled["fg_limit"], advanced)
            self.assertIsNone(notes["fg"], advanced)

    def test_the_script_rule(self):
        self.assertEqual(launcher.fg_with_rt(False, "series-x", 8 * GB, None), "")
        self.assertEqual(launcher.fg_with_rt(True, "series-x", 8 * GB, " 0 "), "off")
        self.assertEqual(launcher.fg_with_rt(True, "series-s", 8 * GB, "0"), "off")
        self.assertEqual(launcher.fg_with_rt(True, "series-x", 20 * GB - 1, None), "memory")
        self.assertEqual(launcher.fg_with_rt(True, "series-x", 20 * GB, None), "asked")   # -lt 20GB in the script
        self.assertEqual(launcher.fg_with_rt(True, "series-x", 0, None), "asked")         # unknown: not held back
        self.assertEqual(launcher.fg_with_rt(True, "series-x", 8 * GB, "1"), "unlocked")
        self.assertEqual(launcher.fg_with_rt(True, "series-s", 8 * GB, "1"), "asked")
        self.assertEqual(launcher.fg_with_rt(True, "series-x", 8 * GB, "2"), "memory")    # only 1 unlocks

    def test_fsr_or_off_gives_no_choose_note(self):
        card = launcher.card_facts(card_class(("NVIDIA GeForce RTX 4070", 8)))
        for mode in ("fsr", "off"):
            enabled, notes = rules(card, "series-s", fg_mode=mode)
            self.assertTrue(enabled["fg_mode"], mode)
            self.assertFalse(enabled["frame_gen"], mode)
            self.assertIsNone(notes["fg"], mode)
        self.assertFalse(rules(card, "series-s", fg_mode="off")[0]["fg_limit"])

    def test_the_20_gb_rule_reads_the_largest_card_as_the_script(self):
        # play-nvidia.ps1's $vram is the largest qwMemorySize of the display class, whatever -Adapter names: an 8 GB
        # card chosen beside a 24 GB one keeps frame generation with ray tracing on Series X, as the launch does.
        entries = card_class(("NVIDIA GeForce RTX 4090", 24), ("NVIDIA GeForce RTX 4060", 8))
        for adapter in ("", "RTX 4060", "nvidia geforce rtx 4060", "#1"):
            card = launcher.card_facts(entries, adapter)
            self.assertEqual(card["vram"], 24 * GB, adapter)
            self.assertTrue(rules(card, frame_gen=2)[0]["fg_mode"], adapter)
        # With the 8 GB card alone, both hold it back.
        only = launcher.card_facts(card_class(("NVIDIA GeForce RTX 4060", 8)), "RTX 4060")
        self.assertFalse(rules(only, frame_gen=2)[0]["fg_mode"])
        # A binary qwMemorySize, a value of another kind, and none at all.
        self.assertEqual(launcher.card_memory((16 * GB).to_bytes(8, "little")), 16 * GB)
        self.assertEqual(launcher.card_memory("16"), 0)
        self.assertEqual(launcher.card_memory(True), 0)
        # Exactly eight bytes, as play-nvidia.ps1 reads it: a shorter or longer array is no size.
        self.assertEqual(launcher.card_memory((8 * GB).to_bytes(8, "little")[:5]), 0)
        self.assertEqual(launcher.card_memory((8 * GB).to_bytes(9, "little")), 0)
        self.assertEqual(launcher.card_facts(card_class(("NVIDIA GeForce RTX 3090", None)))["vram"], 0)
        # The largest of the class counts every subkey, as the script's does.
        entries = card_class(("NVIDIA GeForce RTX 4060", 8)) + [{"DriverDesc": "Parsec Virtual Display Adapter",
                                                                 "MatchingDeviceId": r"Root\Parsec\VDA",
                                                                 launcher.CARD_MEMORY: 24 * GB}]
        self.assertEqual(launcher.card_facts(entries)["vram"], 24 * GB)
        self.assertEqual(launcher.card_facts(entries, "RTX 4060")["vram"], 24 * GB)
        # The script reads it that way (a static look, so that a change there shows here).
        script = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        self.assertIn("'HardwareInformation.qwMemorySize'", script)
        self.assertIn("[uint64]$q -gt $vram) { $vram = [uint64]$q }", script)

    def test_nvidia_amd_intel_and_a_chosen_card(self):
        nvidia = launcher.card_facts(card_class(("NVIDIA GeForce RTX 5070", 12)))
        amd = launcher.card_facts(card_class(("AMD Radeon RX 7800 XT", 16)))
        intel = launcher.card_facts(card_class(("Intel(R) Arc(TM) B580 Graphics", 12)))
        both = card_class(("Intel(R) Arc(TM) Graphics", None), ("NVIDIA GeForce RTX 4070 Laptop GPU", 8))
        nvidia_only = ("dlss", "dlss_mode", "smooth_motion", "fg_dlss", "frame_gen")
        for name, card, vendor in (("nvidia", nvidia, "nvidia"), ("amd", amd, "amd"), ("intel", intel, "intel"),
                                   ("default of both", launcher.card_facts(both), "nvidia"),
                                   ("Intel chosen", launcher.card_facts(both, "Intel(R) Arc(TM) Graphics"), "intel"),
                                   ("NVIDIA chosen", launcher.card_facts(both, "RTX 4070"), "nvidia")):
            self.assertEqual(card["vendor"], vendor, name)
            enabled, notes = rules(card, "series-s", rt="off")
            on_nvidia = vendor == "nvidia"
            for key in nvidia_only:
                self.assertEqual(enabled[key], on_nvidia, (name, key))
            self.assertTrue(enabled["fg_mode"] and enabled["fg_limit"], name)   # FSR stays
            self.assertEqual(notes["nvidia"], None if on_nvidia else self.NVIDIA, name)
            self.assertEqual(notes["rt"], None if on_nvidia else self.UNTESTED, name)   # ray tracing never greyed
            # With ray tracing on Series S: no "choose 2x" without DLSS frame generation to choose it for.
            enabled, notes = rules(card, "series-s")
            self.assertEqual(notes["fg"], (self.CHOOSE, False) if on_nvidia else None, name)
        # Another maker: DLSS greyed (no NVIDIA card), no ray-tracing note.
        other = launcher.card_facts(card_class(("Qualcomm Adreno X1-85 GPU", 4)))
        enabled, notes = rules(other, "series-s", rt="off")
        self.assertFalse(enabled["dlss"])
        self.assertIsNone(notes["rt"])

    def test_nothing_read_greys_nothing(self):
        for entries in ([], [{"DriverDesc": "Microsoft Basic Render Driver"}], ["not a dict"]):
            card = launcher.card_facts(entries)
            self.assertFalse(card["known"])
            enabled, notes = rules(card, rt="off")
            self.assertTrue(all(enabled[k] for k in ("dlss", "dlss_mode", "smooth_motion", "fg_dlss", "frame_gen")))
            self.assertEqual((notes["nvidia"], notes["rt"]), (None, None))
            # Video memory unknown: Series X with ray tracing is not held back.
            self.assertTrue(rules(card)[0]["fg_mode"])

        def broken():
            raise OSError("no registry")
        self.assertEqual(launcher.read_entries(broken), [])
        self.assertEqual(launcher.read_entries(lambda: None), [])

    def test_the_launcher_never_adds_the_unlock(self):
        for series in ({"series_s": True}, {"series_x": True}, {}):
            for frame_gen in (0, 2):
                value = settings(hardware_rt=True, frame_gen=frame_gen, **series)
                self.assertNotIn("LEONIDA_FG_WITH_RT", launcher.extra_variables(value))
                self.assertNotIn("LEONIDA_FG_WITH_RT", " ".join(launcher.play_command(value, repo="R", windows=True)))
        # Typed in Advanced, it is passed as typed.
        value = settings(hardware_rt=True, advanced="LEONIDA_FG_WITH_RT=1")
        self.assertEqual(launcher.extra_variables(value), {"LEONIDA_FG_WITH_RT": "1"})


class FrameGenMemoryWarningTests(unittest.TestCase):
    """DLSS frame generation at 4x or more on a card of 8 GB or less: a warning, nothing blocked."""

    def test_the_condition(self):
        warn = launcher.fg_memory_warning
        self.assertTrue(warn(4, 8 * GB))
        self.assertTrue(warn(6, 6 * GB))
        self.assertFalse(warn(3, 8 * GB))
        self.assertFalse(warn(2, 8 * GB))
        self.assertFalse(warn(0, 8 * GB))            # Auto
        self.assertFalse(warn(4, 12 * GB))
        self.assertFalse(warn(4, 8 * GB + 1))
        self.assertFalse(warn(4, 0))                 # unknown video memory
        self.assertFalse(warn(4, 8 * GB, "fsr"))     # the multiplier is DLSS's only
        self.assertFalse(warn(4, 8 * GB, "off"))
        self.assertFalse(warn("x", 8 * GB))

    def test_the_note(self):
        self.assertIn("4x", launcher.fg_memory_note(4, 8 * GB))
        self.assertIn("2x", launcher.fg_memory_note(5, 8 * GB))
        self.assertIsNone(launcher.fg_memory_note(3, 8 * GB))
        self.assertIsNone(launcher.fg_memory_note(4, 16 * GB))

    def test_the_saved_mode(self):
        self.assertEqual(launcher.saved_fg_mode(settings()), "dlss")
        self.assertEqual(launcher.saved_fg_mode(settings(fsr_frame_gen=True)), "fsr")
        self.assertEqual(launcher.saved_fg_mode(settings(no_frame_gen=True)), "off")

    def test_the_choice_is_not_blocked(self):
        value = settings(frame_gen=4)
        self.assertIn("-FrameGen", launcher.switch_args(value))


class LaunchValuesTests(unittest.TestCase):
    """launch_values: the ray tracing, frame generation, LEONIDA_FG_WITH_RT and console play-nvidia.ps1 will hold, in
    its order (the launcher's switches, the F1 menu's file for what no switch changed since the last PLAY took, -More
    last), and settings_rules greying from them rather than from the Ray tracing control alone."""

    CARD8 = launcher.card_facts(card_class(("NVIDIA GeForce RTX 4060", 8)))
    MENU_ON = "Hardware ray tracing is on from the F1 menu"

    def greyed(self, **choices):
        return not rules(self.CARD8, frame_gen=2, **choices)[0]["fg_mode"]

    def test_hardware_rt_from_the_f1_menu_greys_with_the_control_off(self):
        values = launch(rt="off", frame_gen=2, menu={"LEONIDA_HW_RT": "1"})
        self.assertEqual((values["LEONIDA_HW_RT"], values["from"]["LEONIDA_HW_RT"]), ("1", "menu"))
        enabled, notes = rules(self.CARD8, rt="off", frame_gen=2, menu={"LEONIDA_HW_RT": "1"})
        self.assertFalse(enabled["fg_mode"] or enabled["frame_gen"] or enabled["fg_limit"])
        self.assertEqual(notes["fg"], (SettingsRulesTests.MEMORY, True))
        self.assertEqual(notes["rt"], self.MENU_ON)
        # Software ray tracing the menu saved does the same.
        enabled, notes = rules(self.CARD8, rt="off", frame_gen=2, menu={"LEONIDA_BVH_BUILDER": "1"})
        self.assertFalse(enabled["fg_mode"])
        self.assertEqual(notes["rt"], "Ray tracing is on from the F1 menu")

    def test_hardware_rt_from_advanced_greys_with_the_control_off(self):
        self.assertTrue(self.greyed(rt="off", advanced="LEONIDA_HW_RT=1"))
        notes = rules(self.CARD8, rt="off", frame_gen=2, advanced="LEONIDA_HW_RT=1")[1]
        self.assertEqual(notes["rt"], "Hardware ray tracing is on from Advanced")
        self.assertTrue(self.greyed(rt="off", advanced="LEONIDA_BVH_BUILDER=1"))
        # Advanced wins over the menu file, both ways.
        self.assertTrue(self.greyed(rt="off", advanced="LEONIDA_HW_RT=1", menu={"LEONIDA_HW_RT": ""}))
        self.assertFalse(self.greyed(rt="off", advanced="LEONIDA_HW_RT=0", menu={"LEONIDA_HW_RT": "1"}))
        enabled, notes = rules(self.CARD8, frame_gen=2, advanced="LEONIDA_HW_RT=0")
        self.assertTrue(enabled["fg_mode"])
        self.assertEqual(notes["rt"], "Hardware ray tracing is off from Advanced")

    def test_ray_tracing_off_everywhere_greys_nothing(self):
        for menu in ({}, {"LEONIDA_HW_RT": ""}, {"LEONIDA_BVH_BUILDER": "", "LEONIDA_FG_WITH_RT": "0"}):
            enabled, notes = rules(self.CARD8, rt="off", frame_gen=2, menu=menu)
            self.assertTrue(enabled["fg_mode"] and enabled["frame_gen"] and enabled["fg_limit"], menu)
            self.assertEqual((notes["fg"], notes["rt"]), (None, None), menu)

    def test_a_switch_changed_since_the_last_play_wins_over_the_f1_menu(self):
        # play-nvidia.ps1's -RayTracing takes LEONIDA_BVH_BUILDER: an older launcher's software ray tracing at the
        # last PLAY, Off now, drops the menu's value; unchanged, the menu's stands.
        older = settings(ray_tracing=True, frame_gen=2)
        self.assertFalse(self.greyed(rt="off", menu={"LEONIDA_BVH_BUILDER": "1"}, last=older))
        self.assertTrue(self.greyed(rt="off", menu={"LEONIDA_BVH_BUILDER": "1"}))
        # The profile: Series S chosen since the last PLAY wins over the menu's Series X (the 20 GB rule is Series X's).
        before = settings(frame_gen=2, hardware_rt=True)
        self.assertFalse(self.greyed(console="series-s", menu={"LEONIDA_MENU_CONSOLE": "series-x"}, last=before))
        self.assertTrue(self.greyed(console="series-s", menu={"LEONIDA_MENU_CONSOLE": "series-x"}))
        self.assertEqual(launch("series-s", menu={"LEONIDA_MENU_CONSOLE": "series-x"}, last=before)["console"],
                         "series-s")
        # Frame generation: -FrameGen 2 chosen now replaces the menu's Off (an empty value), unchanged it does not.
        values = launch(frame_gen=2, menu={"LEONIDA_FRAME_GEN": ""}, last=settings(hardware_rt=True))
        self.assertEqual((values["LEONIDA_FRAME_GEN"], values["from"]["LEONIDA_FRAME_GEN"]), ("2", "launcher"))
        self.assertNotIn("LEONIDA_FRAME_GEN", launch(frame_gen=2, menu={"LEONIDA_FRAME_GEN": ""}))

    def test_hardware_rt_is_not_in_the_scripts_switch_table(self):
        # $switchSettings has no HardwareRT: the menu file's LEONIDA_HW_RT stands even over a control changed since
        # the last PLAY, either way (the launch does the same; see the cross-check of this change).
        before = settings(hardware_rt=True, frame_gen=2)
        self.assertTrue(self.greyed(rt="off", menu={"LEONIDA_HW_RT": "1"}, last=before))
        enabled, notes = rules(self.CARD8, frame_gen=2, menu={"LEONIDA_HW_RT": ""}, last=settings(frame_gen=2))
        self.assertTrue(enabled["fg_mode"])
        self.assertEqual(notes["rt"], "Hardware ray tracing is off from the F1 menu")

    def test_the_menu_files_unlock_and_frame_generation(self):
        values = launch(frame_gen=2, menu={"LEONIDA_FG_WITH_RT": "1"})
        self.assertEqual(values["from"]["LEONIDA_FG_WITH_RT"], "menu")
        enabled, notes = rules(self.CARD8, frame_gen=2, menu={"LEONIDA_FG_WITH_RT": "1"})
        self.assertTrue(enabled["fg_mode"])
        self.assertEqual(notes["fg"][0], "Frame generation with ray tracing: unlocked in the F1 menu's file "
                                         "(LEONIDA_FG_WITH_RT=1)")
        enabled, notes = rules(self.CARD8, "series-s", frame_gen=2, menu={"LEONIDA_FG_WITH_RT": "0"})
        self.assertEqual(notes["fg"], ("Frame generation is off with ray tracing: LEONIDA_FG_WITH_RT=0 in the F1 "
                                       "menu's file", True))
        self.assertFalse(self.greyed(menu={"LEONIDA_FG_WITH_RT": "0"}, advanced="LEONIDA_FG_WITH_RT=1"))
        # A multiplier the menu saved is asked for: no "choose 2x" under the Auto control.
        self.assertEqual(rules(self.CARD8, "series-s")[1]["fg"], (SettingsRulesTests.CHOOSE, False))
        self.assertIsNone(rules(self.CARD8, "series-s", menu={"LEONIDA_FRAME_GEN": "2"})[1]["fg"])

    def test_linux_reads_neither_the_menu_nor_advanced(self):
        s = settings(advanced="LEONIDA_HW_RT=1")
        values = launcher.launch_values(s, {"LEONIDA_HW_RT": "1", "LEONIDA_MENU_CONSOLE": "series-x"}, windows=False)
        self.assertNotIn("LEONIDA_HW_RT", values)
        self.assertEqual(values["console"], "series-s")
        self.assertEqual(launcher.launch_values(settings(hardware_rt=True), {}, windows=False)["LEONIDA_HW_RT"], "1")

    def test_the_switch_table_is_the_scripts(self):
        script = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        block = script.split("$switchSettings = @{", 1)[1].split("\n}", 1)[0]
        table = {}
        for line in block.splitlines():
            name, sep, names = line.strip().partition(" = ")
            if sep and not name.startswith("#"):
                table[name] = tuple(n.strip().strip("'") for n in names.split(","))
        watched = set(launcher.LAUNCH_KEYS) | {"LEONIDA_MENU_CONSOLE"}
        ours = {k: v for k, v in launcher.LAUNCH_SWITCH_SETTINGS.items() if k != "SeriesS"}
        self.assertEqual({k: v for k, v in table.items() if watched & set(v)}, ours)
        self.assertEqual(launcher.LAUNCH_SWITCH_SETTINGS["SeriesS"], table["SeriesX"])   # play-d3d12.ps1 renames it


SWITCHES_SNIPPET = """# The D3D12 runtime's `LEONIDA_*` variables

It is **not** a list of recommended settings.

## leonida

| Name | Kind | A/B | L | F | Named in | In the code's words |
|---|---|---|---|---|---|---|
| `LEONIDA_AB` | see the code |  |  | yes | `leonida/leonida.rs` +41 | `LEONIDA_AB=&lt;s&gt;,&lt;n&gt;`: A &amp; B |
| `LEONIDA_D3D12_DRED` | off unless set and not `0` |  | yes | yes | `leonida/replay.rs` +8 | Whether DRED is on. |

## leonida-gpu

| Name | Kind | A/B | L | F | Named in | In the code's words |
|---|---|---|---|---|---|---|
| `LEONIDA_AHEAD_INDEX` | on, `0` turns it off | yes |  |  | `leonida-gpu/watch.rs` | `x=&lt;a&gt;\\|&lt;b&gt;` or `0` |
| `LEONIDA_lower` | see the code |  |  |  | `x.rs` | not a name the advanced options take |
| `LEONIDA_SHORT` | see the code |
| `LEONIDA_EMPTY` | see the code |  |  |  | `scripts/play-nvidia.ps1` |  |

## Only in tests

Read by test code alone: `LEONIDA_A`, `LEONIDA_B`.
"""


class AdvancedModeTests(unittest.TestCase):
    """The Advanced mode window's pure parts: reading d3d12/docs/switches.md and writing edits into the advanced
    options (settings["advanced"]) that PLAY passes to -More."""

    def test_the_table_is_read_with_its_sections_and_escapes(self):
        rows = launcher.parse_switches(SWITCHES_SNIPPET)
        self.assertEqual([r["name"] for r in rows],
                         ["LEONIDA_AB", "LEONIDA_D3D12_DRED", "LEONIDA_AHEAD_INDEX", "LEONIDA_EMPTY"])
        self.assertEqual([r["section"] for r in rows], ["leonida", "leonida", "leonida-gpu", "leonida-gpu"])
        ab, dred, ahead, empty = rows
        self.assertEqual(ab["text"], "LEONIDA_AB=<s>,<n>: A & B")
        self.assertEqual((ab["kind"], ab["ab"], ab["launcher"], ab["findings"]), ("see the code", False, False, True))
        self.assertEqual(dred["kind"], launcher.KIND_OFF_UNLESS_SET)
        self.assertEqual((dred["launcher"], dred["findings"]), (True, True))
        self.assertEqual(ahead["kind"], launcher.KIND_ON_UNLESS_ZERO)
        self.assertTrue(ahead["ab"])
        self.assertEqual(ahead["text"], "x=<a>|<b> or 0")   # an escaped | stays in the cell
        self.assertEqual(empty["text"], "")
        self.assertEqual(launcher.parse_switches(""), [])

    def test_a_missing_file_reads_as_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(launcher.read_switches(tmp))
            os.makedirs(os.path.join(tmp, "d3d12", "docs"))
            Path(launcher.switches_file(tmp)).write_text(SWITCHES_SNIPPET, encoding="utf-8")
            self.assertEqual(len(launcher.read_switches(tmp)), 4)

    def test_the_repositorys_list_reads_whole(self):
        """Every LEONIDA_* row of switches.md is read, and the kinds are the generator's own words. The rows are
        counted, not the header's "N names": a row added by hand (main's LEONIDA_TITLE_RANGE, 683 rows under a
        header of 682) must not fail the launcher."""
        import re
        path = ROOT / "d3d12" / "docs" / "switches.md"
        if not path.is_file():
            self.skipTest("no d3d12/docs/switches.md")
        text = path.read_text(encoding="utf-8")
        rows = launcher.parse_switches(text)
        self.assertEqual(len(rows), len(re.findall(r"^\| `LEONIDA_[A-Z0-9_]+` \|", text, re.M)))
        self.assertGreater(len(rows), 600)
        self.assertEqual(len({r["name"] for r in rows}), len(rows))
        generator = (ROOT / "tools" / "d3d12_switches.py").read_text(encoding="utf-8").replace("`", "")
        for kind in (launcher.KIND_OFF_UNLESS_SET, launcher.KIND_ON_UNLESS_ZERO):
            self.assertIn(f'"{kind}"', generator)
        self.assertIn("not** a list of recommended", text)

    def test_edits_add_update_and_remove_pairs(self):
        text = "LEONIDA_A=1; LEONIDA_B=2"
        self.assertEqual(launcher.merge_advanced(text, {}), text)
        self.assertEqual(launcher.merge_advanced("", {"LEONIDA_X": "1"}), "LEONIDA_X=1")
        self.assertEqual(launcher.merge_advanced(text, {"LEONIDA_C": " 3 "}), "LEONIDA_A=1; LEONIDA_B=2; LEONIDA_C=3")
        self.assertEqual(launcher.merge_advanced(text, {"LEONIDA_A": "9"}), "LEONIDA_A=9; LEONIDA_B=2")
        self.assertEqual(launcher.merge_advanced(text, {"LEONIDA_A": ""}), "LEONIDA_B=2")
        self.assertEqual(launcher.merge_advanced(text, {"LEONIDA_B": None, "LEONIDA_A": ""}), "")
        # A name twice: the first place takes the value, the later pair goes (parse_advanced kept the last one).
        self.assertEqual(launcher.merge_advanced("LEONIDA_A=1;LEONIDA_A=2", {"LEONIDA_A": "5"}), "LEONIDA_A=5")
        # Removing a name that is not there changes nothing but the separators.
        self.assertEqual(launcher.merge_advanced("LEONIDA_A=1\nLEONIDA_B=2", {"LEONIDA_Z": ""}),
                         "LEONIDA_A=1; LEONIDA_B=2")

    def test_unknown_pairs_and_wrong_parts_are_kept_as_typed(self):
        text = "LEONIDA_NOT_LISTED='a b'; junk; lower=1; LEONIDA_Q=\"x\"y\"; LEONIDA_A=1"
        merged = launcher.merge_advanced(text, {"LEONIDA_A": "2", "LEONIDA_NEW": "on"})
        self.assertEqual(merged, "LEONIDA_NOT_LISTED='a b'; junk; lower=1; LEONIDA_Q=\"x\"y\"; LEONIDA_A=2; "
                                 "LEONIDA_NEW=on")
        values, wrong = launcher.parse_advanced(merged)
        self.assertEqual(values, {"LEONIDA_NOT_LISTED": "a b", "LEONIDA_A": "2", "LEONIDA_NEW": "on"})
        self.assertEqual(wrong, ["junk", "lower=1", 'LEONIDA_Q="x"y"'])

    def test_values_that_cannot_be_passed_are_refused(self):
        for value in ('a"b', '"', "a;b", "a\nb", "a\x00"):
            self.assertTrue(launcher.advanced_value_problem(value), repr(value))
            with self.assertRaises(ValueError):
                launcher.merge_advanced("LEONIDA_A=1", {"LEONIDA_A": value})
        for value in ("1", "o'k", "420+480,20,t.txt", "C:\\x y", "a|b<c>"):
            self.assertEqual(launcher.advanced_value_problem(value), "", repr(value))
        with self.assertRaises(ValueError):
            launcher.merge_advanced("", {"PATH": "1"})
        # Removing a pair whose value parse_advanced refuses is allowed: that is how it gets fixed.
        self.assertEqual(launcher.merge_advanced('LEONIDA_Q="a"b"', {"LEONIDA_Q": ""}), "")

    def test_the_value_hint_is_the_format_after_the_name(self):
        hint = launcher.value_hint
        # A bare number is an example, not a format: no hint (the field shows "value").
        self.assertEqual(hint("LEONIDA_FPS_LINE", "Whether the line is shown (LEONIDA_FPS_LINE=0: not; the menu changes it)."), "")
        self.assertEqual(hint("LEONIDA_AB", "LEONIDA_AB=<seconds>,<switch>[,<switch>..]: turns each switch on, then "
                                            "off, every <seconds>"), "<seconds>,<switch>[,<switch>..]")
        self.assertEqual(hint("LEONIDA_CAPTURE", "Saves frames to LEONIDA_CAPTURE=<folder>, one file each."),
                         "<folder>")
        self.assertEqual(hint("LEONIDA_FG_LIMIT_FPS", "LEONIDA_FG_LIMIT_FPS=<n>: Reflex holds the frames **shown** to "
                                                      "n a second"), "<n>")
        # A space inside <...> belongs to the format; a colon inside the format stays.
        self.assertEqual(hint("LEONIDA_TELEPORT", "LEONIDA_TELEPORT=<delay s>,<x>,<y>,<z> moves the player"),
                         "<delay s>,<x>,<y>,<z>")
        self.assertEqual(hint("LEONIDA_POKE", "LEONIDA_POKE=<rva>:<byte>,... writes bytes"), "<rva>:<byte>,...")
        self.assertEqual(hint("LEONIDA_ASPECT", "LEONIDA_ASPECT=21:9|32:9|<decimal>|auto: the ratio"),
                         "21:9|32:9|<decimal>|auto")
        # The sentence's own punctuation is not part of it.
        self.assertEqual(hint("LEONIDA_X", "(set LEONIDA_X=<n>). Then"), "<n>")
        self.assertEqual(hint("LEONIDA_X", "LEONIDA_X=flag|off) picks"), "flag|off")
        self.assertEqual(hint("LEONIDA_X", "LEONIDA_X=<0..1>.... sharper"), "<0..1>")
        self.assertEqual(hint("LEONIDA_X", 'LEONIDA_X="<s>:<command>;..." runs'), "<s>:<command>;...")
        # Another name that ends the same, or no NAME= at all: no hint.
        self.assertEqual(hint("LEONIDA_AB", "LEONIDA_FG_AB=1 does"), "")
        self.assertEqual(hint("LEONIDA_X", "Reads LEONIDA_X once at start."), "")
        self.assertEqual(hint("LEONIDA_X", ""), "")
        long = hint("LEONIDA_X", "LEONIDA_X=<time constant in ms>[,<jump factor>[,<floor>]] smooths")
        self.assertEqual(len(long), launcher.HINT_LIMIT)
        self.assertTrue(long.startswith("<time constant in ms>[,") and long.endswith("…"), long)

    def test_the_shown_description_drops_markdown(self):
        text = "LEONIDA_FG_LIMIT_FPS=<n>: Reflex holds the frames **shown** to n a `second`"
        self.assertEqual(launcher.plain_description(text), "LEONIDA_FG_LIMIT_FPS=<n>: Reflex holds the frames shown "
                                                           "to n a second")
        self.assertEqual(launcher.plain_description(""), "")
        rows = launcher.parse_switches("## s\n| `LEONIDA_FG_LIMIT_FPS` | see the code | no | no | no | x | a **b** |\n")
        self.assertEqual(rows[0]["text"], "a **b**")   # what is stored keeps it

    def test_edits_reach_more_and_the_default_command_is_unchanged(self):
        default = launcher.play_command(settings(), repo="R", windows=True)
        self.assertEqual(default, ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join("R", "scripts", "play-d3d12.ps1"), "-Game", "D:/Games/TheGame"])
        self.assertEqual(launcher.DEFAULTS["advanced"], "")
        # Nothing set, then cleared again: the advanced options are empty and PLAY is the same command.
        cleared = launcher.merge_advanced(launcher.merge_advanced("", {"LEONIDA_X": "1"}), {"LEONIDA_X": ""})
        self.assertEqual(launcher.play_command(settings(advanced=cleared), repo="R", windows=True), default)
        two = launcher.merge_advanced("", {"LEONIDA_CARD_AWAKE": "1", "LEONIDA_D3D12_DRED": "1"})
        command = launcher.play_command(settings(advanced=two), repo="R", windows=True)
        self.assertTrue(command[5].endswith(" -More @{LEONIDA_CARD_AWAKE='1'; LEONIDA_D3D12_DRED='1'}; "
                                            "exit $LASTEXITCODE"), command[5])


class MenuSettingsTests(unittest.TestCase):
    """What the in-game F1 menu saved (d3d12/leonida-settings.txt), read as play-nvidia.ps1 reads it."""

    def write(self, repo, raw):
        os.makedirs(os.path.join(repo, "d3d12"), exist_ok=True)
        with open(os.path.join(repo, "d3d12", launcher.MENU_FILE), "wb") as f:
            f.write(raw)

    def test_comments_crlf_empty_values_and_duplicates(self):
        with tempfile.TemporaryDirectory() as repo:
            self.write(repo, b"# Saved by the F1 menu; play.ps1 applies these after its own settings.\r\n"
                             b"\r\n"
                             b"LEONIDA_FRAME_GEN=2\r\n"
                             b"  # LEONIDA_HW_RT=1\r\n"
                             b"LEONIDA_UPSCALE = dlss \r\n"
                             b"LEONIDA_FPS_CAP=60\r\n"
                             b"LEONIDA_ASPECT=\r\n"
                             b"not a setting\r\n"
                             b"LEONIDA_FPS_CAP=120\r\n"
                             b"LEONIDA_RELAY=1")
            got = launcher.read_menu_settings(repo)
        self.assertEqual(got, {"LEONIDA_FRAME_GEN": "2", "LEONIDA_UPSCALE": "dlss", "LEONIDA_FPS_CAP": "120",
                               "LEONIDA_ASPECT": "", "LEONIDA_RELAY": "1"})
        self.assertEqual(list(got), ["LEONIDA_FRAME_GEN", "LEONIDA_UPSCALE", "LEONIDA_FPS_CAP", "LEONIDA_ASPECT",
                                     "LEONIDA_RELAY"])

    def test_a_missing_file_or_folder_reads_as_nothing(self):
        with tempfile.TemporaryDirectory() as repo:
            self.assertEqual(launcher.read_menu_settings(repo), {})
            os.makedirs(os.path.join(repo, "d3d12", launcher.MENU_FILE))   # a folder of that name
            self.assertEqual(launcher.read_menu_settings(repo), {})
            self.assertFalse(launcher.clear_menu_settings(repo))
            self.assertTrue(os.path.isdir(os.path.join(repo, "d3d12", launcher.MENU_FILE)))

    def test_lines_and_notes(self):
        values = {"LEONIDA_FRAME_GEN": "2", "LEONIDA_UPSCALE": "dlss", "LEONIDA_FPS_CAP": "60",
                  "LEONIDA_BVH_BUILDER": "1", "LEONIDA_ASPECT": "", "LEONIDA_RELAY": "1"}
        self.assertEqual(launcher.menu_lines(values),
                         ["Frame generation: 2x", "Upscaler: DLSS", "Frame rate cap: 60",
                          "Ray tracing (real lighting): On", "Window shape: unset", "LEONIDA_RELAY: 1"])
        self.assertEqual(launcher.menu_note("fg_mode", values), "F1 menu: Frame generation: 2x")
        self.assertEqual(launcher.menu_note("dlss", values), "F1 menu: DLSS")
        self.assertEqual(launcher.menu_note("rt", values), "F1 menu: Ray tracing (real lighting): On")
        self.assertEqual(launcher.menu_note("profile", values), "")
        self.assertEqual(launcher.menu_note("profile", {"LEONIDA_MENU_CONSOLE": "series-s"}), "F1 menu: Series S")
        self.assertEqual(launcher.menu_note("resolution", values), "")
        # Every variable named here is one of the menu's (ITEMS in menu.rs).
        items = (ROOT / "d3d12" / "crates" / "leonida-gpu" / "src" / "host" / "menu.rs").read_text(encoding="utf-8")
        for names in launcher.MENU_FOR_OPTION.values():
            for name in names:
                self.assertIn(f'var: "{name}"', items)
        for name in launcher.MENU_LABELS:
            self.assertIn(f'var: "{name}"', items)

    def test_clear_deletes_only_that_file(self):
        with tempfile.TemporaryDirectory() as repo:
            self.write(repo, b"LEONIDA_FRAME_GEN=2\r\n")
            beside = [os.path.join(repo, "d3d12", n) for n in ("leonida-settings.txt.tmp", "other.txt")]
            beside.append(os.path.join(repo, launcher.MENU_FILE))
            for path in beside:
                Path(path).write_text("keep", encoding="utf-8")
            self.assertTrue(launcher.clear_menu_settings(repo))
            self.assertFalse(os.path.exists(launcher.menu_file(repo)))
            self.assertTrue(all(os.path.isfile(p) for p in beside))
            self.assertFalse(launcher.clear_menu_settings(repo))   # nothing left to delete
            self.assertEqual(launcher.read_menu_settings(repo), {})


class LanguageTests(unittest.TestCase):
    def texts(self):
        """Every text the window translates: the literal first argument of each t() call, and the texts passed to
        t() by name (the cache note, About, the states, the F1 menu's setting names)."""
        import ast
        tree = ast.parse((ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8"))
        found, named = set(), {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "t" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    found.add(arg.value)
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                named[node.targets[0].id] = node.value
        found |= {ast.literal_eval(named["NVIDIA_CACHE_NOTE"]), ast.literal_eval(named["ABOUT"])}
        # The required tools' reason and the Git-only note (PLAY and Update Mandy while a tool is missing).
        found |= {ast.literal_eval(named["DEPS_REASON"]), ast.literal_eval(named["GIT_ONLY_NOTE"])}
        found |= set(ast.literal_eval(named["STATE_TEXTS"]))
        found |= set(ast.literal_eval(named["MENU_LABELS"]).values())
        # The Controls page's actions and groups.
        found |= {m[1] for table in ast.literal_eval(named["KBM_MEANINGS"]).values() for m in table}
        found |= set(ast.literal_eval(named["KBM_GROUP_NAMES"]).values())
        return found

    def test_every_language_translates_every_text(self):
        import string

        def fields(text):
            return sorted(f for _, f, _, _ in string.Formatter().parse(text) if f)
        texts = self.texts()
        self.assertGreater(len(texts), 100)
        for code in launcher.LANGUAGE_NAMES:
            if code == "en":
                continue
            path = ROOT / "tools" / "launcher_i18n" / f"{code}.json"
            raw = path.read_bytes()
            data = json.loads(raw.decode("utf-8"))
            self.assertEqual(set(data), texts, f"{code}: missing {sorted(texts - set(data))[:3]}, "
                                               f"stale {sorted(set(data) - texts)[:3]}")
            for english, translated in data.items():
                self.assertEqual(fields(english), fields(translated), f"{code}: {english!r}")
                self.assertTrue(translated.strip(), f"{code}: {english!r}")
            self.assertTrue(raw.endswith(b"}\n"))
            self.assertNotIn(b"\r", raw)

    def test_pick_and_load(self):
        self.assertEqual(launcher.pick_language("de", "fr"), "de")
        self.assertEqual(launcher.pick_language("", "fr"), "fr")
        self.assertEqual(launcher.pick_language("", "ja"), "en")
        self.assertEqual(launcher.load_strings("en"), {})
        self.assertEqual(launcher.load_strings("zz"), {})
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "fr.json").write_text('{"Play": "Jouer", "Bad": 3, "Empty": ""}', encoding="utf-8")
            self.assertEqual(launcher.load_strings("fr", tmp), {"Play": "Jouer"})
            Path(tmp, "de.json").write_text("[1]", encoding="utf-8")
            self.assertEqual(launcher.load_strings("de", tmp), {})

    def test_t_falls_back_to_english_and_fills_fields(self):
        saved = dict(launcher.STRINGS)
        try:
            launcher.STRINGS.clear()
            self.assertEqual(launcher.t("Found {exe}.", exe="a.exe"), "Found a.exe.")
            launcher.STRINGS["Found {exe}."] = "Trouvé : {exe}."
            self.assertEqual(launcher.t("Found {exe}.", exe="a.exe"), "Trouvé : a.exe.")
            self.assertEqual(launcher.t("Untranslated"), "Untranslated")
        finally:
            launcher.STRINGS.clear()
            launcher.STRINGS.update(saved)

    def test_locale_variables_name_the_language(self):
        saved = {k: os.environ.get(k) for k in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE")}
        try:
            for k in saved:
                os.environ.pop(k, None)
            os.environ["LANG"] = "pt_BR.UTF-8"
            self.assertEqual(launcher.system_language(windows=False), "pt")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class HelpInfoTests(unittest.TestCase):
    def test_nvidia_driver_number(self):
        self.assertEqual(launcher.nvidia_driver("32.0.16.2147"), "621.47")
        self.assertEqual(launcher.nvidia_driver("32.0.15.6094"), "560.94")
        self.assertEqual(launcher.nvidia_driver("1.2"), "")
        self.assertEqual(launcher.nvidia_driver("a.b.c.d"), "")

    def test_info_names_no_folder(self):
        s = settings(game_dir=r"C:\Users\someone\Game", frame_gen=2, advanced="LEONIDA_A=1")
        text = launcher.info_text(s, "abc1234 2026-12-02", [("NVIDIA GeForce RTX 4070", "32.0.16.2147"),
                                                            ("Intel(R) Arc(TM) B580", "32.0.101.6979")],
                                  "3.12.10 (64bit)", "8.6", "Windows 11")
        self.assertIn("Mandy: abc1234 2026-12-02", text)
        self.assertIn("GPU: NVIDIA GeForce RTX 4070, driver 621.47 (32.0.16.2147)", text)
        self.assertIn("GPU: Intel(R) Arc(TM) B580, driver 32.0.101.6979", text)
        self.assertIn("-FrameGen 2", text)
        self.assertIn("LEONIDA_A=1", text)
        self.assertNotIn("someone", text)
        self.assertIn("Game folder found: no", text)

    def test_version_of_a_zip_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.leonida_version(tmp), "zip copy")


class MemoryNoteTests(unittest.TestCase):
    GIB = 1 << 30

    def test_only_series_x_under_the_threshold_gets_a_note(self):
        low, ram = 58 * self.GIB, 32 * self.GIB
        self.assertIsNone(launcher.memory_note(False, low, ram))
        self.assertIsNone(launcher.memory_note(False, low, ram, short=True))
        note = launcher.memory_note(True, low, ram)
        self.assertIn("32 GB of RAM", note)
        self.assertIn("58.0 GB", note)
        self.assertIn("59 GB", note)
        self.assertIn("Series S", note)
        self.assertIn("80 GB", note)
        self.assertIn("58.0 GB", launcher.memory_note(True, low, ram, short=True))
        self.assertIsNone(launcher.memory_note(True, launcher.SERIES_X_COMMIT_BYTES, ram))
        self.assertIsNotNone(launcher.memory_note(True, launcher.SERIES_X_COMMIT_BYTES - 1, ram))
        self.assertIsNone(launcher.memory_note(True, 80 * self.GIB, 48 * self.GIB))
        self.assertIsNone(launcher.memory_note(True, None, ram))
        self.assertIsNone(launcher.memory_note(True, None, None, short=True))
        self.assertEqual(launcher.SERIES_X_COMMIT_BYTES, 64 * self.GIB)

    def test_the_page_file_steps_name_a_size_when_the_ram_is_known(self):
        steps = launcher.page_file_steps(32 * self.GIB)
        self.assertIn("sysdm.cpl", steps)
        self.assertIn("49152 MB", steps)          # 80 - 32 GB
        self.assertIn("50176 MB", launcher.page_file_steps(int(31.9 * self.GIB)))   # rounded up to a whole GB
        self.assertNotIn(" MB as initial", launcher.page_file_steps(None))
        self.assertIn("windows-memory.md", launcher.page_file_steps(None))

    @unittest.skipUnless(os.name == "nt", "GlobalMemoryStatusEx is Windows'")
    def test_commit_limit_is_read_on_windows(self):
        limit, ram = launcher.commit_limit_bytes(), launcher.physical_memory_bytes()
        self.assertIsInstance(limit, int)
        self.assertGreater(limit, 0)
        self.assertIsInstance(ram, int)
        self.assertGreaterEqual(limit, ram // 2)

    def test_nothing_is_read_off_windows(self):
        self.assertIsNone(launcher.commit_limit_bytes(windows=False))
        self.assertIsNone(launcher.physical_memory_bytes(windows=False))

    def test_the_note_never_changes_the_play_command(self):
        saved = launcher.commit_limit_bytes
        try:
            launcher.commit_limit_bytes = lambda *a, **k: 58 * self.GIB
            command = launcher.play_command(settings(), repo="R", windows=True)
        finally:
            launcher.commit_limit_bytes = saved
        self.assertEqual(command, ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join("R", "scripts", "play-d3d12.ps1"), "-Game", "D:/Games/TheGame"])
        self.assertNotIn("-SeriesS", launcher.switch_args(settings()))

    def test_info_names_the_ram_and_the_commit_limit(self):
        text = launcher.info_text(settings(), "abc", [], "3.12", "8.6", "Windows 11",
                                  (58 * self.GIB, 32 * self.GIB))
        self.assertIn("Memory: 32.0 GB RAM, commit limit (RAM + page file) 58.0 GB", text)
        self.assertIn("Memory: ? GB RAM", launcher.info_text(settings(), "abc", [], "3.12", "8.6", "Linux"))


class LauncherBatTests(unittest.TestCase):
    def test_it_looks_for_tk_and_offers_the_same_python_as_build(self):
        launcher_bat = (ROOT / "Launcher.bat").read_text(encoding="ascii").splitlines()
        build_bat = (ROOT / "Build.bat").read_text(encoding="ascii").splitlines()
        self.assertTrue(any("import tkinter" in line for line in launcher_bat))
        pinned = [line for line in build_bat if line.startswith(('set "PYURL=', 'set "PYSHA='))]
        self.assertEqual(len(pinned), 2)
        for line in pinned:
            self.assertIn(line, launcher_bat)
        self.assertTrue(any("Include_tcltk=1" in line for line in launcher_bat))
        self.assertTrue(any("LEONIDA_PY_INSTALL_DRYRUN" in line for line in launcher_bat))

    def test_an_update_that_replaces_it_while_it_runs_ends_cleanly(self):
        # cmd reads the next line of a running batch file from the byte where it stopped. The Launcher.bat before
        # the overhaul stopped at byte 749 (after its python line, CRLF): there the new file must hold only :: lines
        # (labels, skipped from any byte) up to the exit, and its own python line must end the script itself.
        # The exit passes ERRORLEVEL explicitly so Wine's CMD also returns git's or the build's status.
        raw = (ROOT / "Launcher.bat").read_bytes()
        if b"\r\n" not in raw:   # a checkout without the CRLF attribute applied
            raw = raw.replace(b"\n", b"\r\n")
        start = raw.index(b"goto :start\r\n") + len(b"goto :start\r\n")
        resume_exit = b"exit /b %ERRORLEVEL%\r\n:start\r\n"
        self.assertIn(resume_exit, raw, "the replacement batch must return the updater's status")
        stop = raw.index(resume_exit)
        self.assertLess(start, 749)
        self.assertGreater(stop, 749 + 200)
        self.assertTrue(all(line and set(line) == {":"} for line in raw[start:stop].decode("ascii").split("\r\n")[:-1]))
        run = [line for line in raw.decode("ascii").split("\r\n") if "leonida_launcher.py" in line and "PY_EXE" in line]
        self.assertEqual(len(run), 1)
        self.assertIn("&& exit /b 0 ||", run[0])
        # The launcher's own exit code (git's or the build's with --update) goes back to the caller, and the whole
        # error path is on that line: no label the replacing file would have to keep.
        self.assertIn('call set "RC=%%errorlevel%%"', run[0])
        self.assertIn("exit /b !RC!", run[0])
        self.assertNotIn("call :", run[0])


class InstalledAppTests(unittest.TestCase):
    """The installed Mandy app (PyInstaller, LAUNCHER-EXE-PREBUILT): its own files from the bundle, the repository
    the player chose or downloaded at the first start, the window's icon, and the commands that start Python."""

    def test_bundle_and_resources_follow_the_frozen_app(self):
        here = os.path.dirname(os.path.abspath(launcher.__file__))
        self.assertEqual(launcher.bundle_dir(False), here)
        self.assertEqual(launcher.bundle_dir(True, meipass="B:/bundle/_internal"), "B:/bundle/_internal")
        exe = os.path.join("C:", os.sep, "Mandy", "Mandy.exe")
        self.assertEqual(launcher.bundle_dir(True, meipass="", executable=exe), os.path.join("C:", os.sep, "Mandy"))
        with tempfile.TemporaryDirectory() as tmp:
            bundle, repo = os.path.join(tmp, "bundle"), os.path.join(tmp, "repo")
            os.makedirs(os.path.join(bundle, "launcher_i18n"))
            # In the bundle: its copy. Missing there: the repository's tools/. From source: beside this file.
            self.assertEqual(launcher.resource_path("launcher_i18n", frozen=True, bundle=bundle, repo=repo),
                             os.path.join(bundle, "launcher_i18n"))
            self.assertEqual(launcher.resource_path("leonida_mods.py", frozen=True, bundle=bundle, repo=repo),
                             os.path.join(repo, "tools", "leonida_mods.py"))
            self.assertEqual(launcher.resource_path("leonida_mods.py", frozen=False),
                             os.path.join(here, "leonida_mods.py"))

    def test_frozen_icon_comes_from_the_bundle_or_beside_the_exe(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle, exe_dir, repo = (os.path.join(tmp, n) for n in ("bundle", "app", "repo"))
            for d in (bundle, exe_dir, os.path.join(repo, "assets")):
                os.makedirs(d)
            Path(bundle, "mandy.png").write_bytes(b"png")
            Path(exe_dir, "mandy.ico").write_bytes(b"ico")
            Path(repo, "assets", "mandy.png").write_bytes(b"png")
            png, ico = launcher.icon_files(True, bundle=bundle, repo=repo, executable=os.path.join(exe_dir, "Mandy.exe"))
            self.assertEqual(png, os.path.join(bundle, "mandy.png"))
            self.assertEqual(ico, os.path.join(exe_dir, "mandy.ico"))
            # From source: assets/mandy.png of the repository, no .ico.
            self.assertEqual(launcher.icon_files(False, repo=repo), (os.path.join(repo, "assets", "mandy.png"), None))
            # The bundle's assets/ folder (an older --add-data) is found too.
            other = os.path.join(tmp, "other")
            os.makedirs(os.path.join(other, "assets"))
            Path(other, "assets", "mandy.png").write_bytes(b"png")
            self.assertEqual(launcher.icon_files(True, bundle=other, repo=os.path.join(tmp, "none"),
                                                 executable=os.path.join(tmp, "Mandy.exe"))[0],
                             os.path.join(other, "assets", "mandy.png"))
            # Nothing anywhere: no icon, nothing raised.
            empty = os.path.join(tmp, "empty")
            self.assertEqual(launcher.icon_files(True, bundle=empty, repo=empty,
                                                 executable=os.path.join(empty, "Mandy.exe")), (None, None))
        self.assertTrue(os.path.isfile(ROOT / "assets" / "mandy.png"))

    def test_first_start_takes_only_a_mandy_folder_and_remembers_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "Mandy")
            self.assertFalse(launcher.is_mandy_repo(folder))
            self.assertFalse(launcher.is_mandy_repo(""))
            os.makedirs(os.path.join(folder, "scripts"))
            Path(folder, "scripts", "play-d3d12.ps1").write_text("", encoding="utf-8")
            self.assertFalse(launcher.is_mandy_repo(folder))   # play-nvidia.ps1 too
            os.makedirs(os.path.join(folder, "d3d12", "scripts"))
            Path(folder, "d3d12", "scripts", "play-nvidia.ps1").write_text("", encoding="utf-8")
            self.assertTrue(launcher.is_mandy_repo(folder))
            config = os.path.join(tmp, "launcher.json")
            self.assertEqual(launcher.frozen_repo(config), "")
            launcher.remember_repo(folder, config)
            self.assertEqual(launcher.frozen_repo(config), os.path.abspath(folder))
        self.assertTrue(launcher.is_mandy_repo(str(ROOT)))
        self.assertEqual(launcher.default_repo_dir({"LOCALAPPDATA": "L"}), os.path.join("L", "Mandy", "repo"))
        self.assertEqual(launcher.clone_command("git", "F"),
                         ["git", "clone", "--branch", "main", "https://git.leonida.now/leonida/mandy.git", "F"])

    def test_the_repository_s_zip_is_unpacked_without_its_top_folder(self):
        import zipfile
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "s.zip")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("mandy-main/", "")
                z.writestr("mandy-main/scripts/play-d3d12.ps1", "x")
                z.writestr("mandy-main/d3d12/scripts/play-nvidia.ps1", "y")
            folder = os.path.join(tmp, "repo")
            self.assertEqual(launcher.unpack_source_zip(archive, folder), 2)
            self.assertTrue(launcher.is_mandy_repo(folder))
            evil = os.path.join(tmp, "evil.zip")
            with zipfile.ZipFile(evil, "w") as z:
                z.writestr("mandy-main/../../outside.txt", "x")
            with self.assertRaises(ValueError):
                launcher.unpack_source_zip(evil, os.path.join(tmp, "repo2"))
            self.assertFalse(os.path.exists(os.path.join(tmp, "outside.txt")))
        self.assertEqual(launcher.MAIN_ZIP, "https://git.leonida.now/leonida/mandy/archive/main.zip")

    def test_the_frozen_app_starts_itself_and_finds_a_python(self):
        exe = os.path.join("C:", os.sep, "Mandy", "Mandy.exe")
        self.assertEqual(launcher.launcher_command("--update", "R", frozen=True, executable=exe), [exe, "--update", "R"])
        self.assertEqual(launcher.launcher_command("--update", "R", frozen=False, executable="py.exe"),
                         ["py.exe", "-I", os.path.abspath(launcher.__file__), "--update", "R"])
        self.assertEqual(launcher.python_command(False), [sys.executable, "-I"])
        # The installed app runs the repository's tools with the Python it carries: no Python needed on the PC.
        self.assertEqual(launcher.python_command(True, executable=exe), [exe, "--run-python", "-I"])
        # Without it (bundled=False), the PC's: python, else py, else none.
        self.assertEqual(launcher.python_command(True, which=lambda n: "P/python.exe" if n == "python" else None,
                                                 bundled=False), ["P/python.exe", "-I"])
        self.assertEqual(launcher.python_command(True, which=lambda n: "P/py.exe" if n == "py" else None,
                                                 bundled=False), ["P/py.exe", "-3", "-I"])
        self.assertIsNone(launcher.python_command(True, which=lambda n: None, bundled=False))

    def test_no_prebuilt_runtime_is_left(self):
        """The prebuilt runtime was dropped (OreoFR, 2026-12-03): the runtime is always built on the PC."""
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        for gone in ("prebuilt", "PREBUILT", "build-info.json", "leonida.exe.sha256", "releases?per_page"):
            self.assertNotIn(gone, source)
        self.assertNotIn("prebuilt", launcher.DEFAULTS)


class BuildToolsTests(unittest.TestCase):
    """The runtime is built on this PC (with DLSS on NVIDIA cards): Rust and the C++ build tools, for every card."""

    def test_the_tools_are_required_for_play_and_update(self):
        git, rust, tools = launcher.deps.GIT, launcher.deps.RUST, launcher.deps.BUILD_TOOLS
        # Nothing missing: PLAY and Update Mandy run.
        self.assertEqual(launcher.play_gate([], built=False), "play")
        self.assertEqual(launcher.update_gate([]), "update")
        # Rust or the Build Tools missing: PLAY is locked, a runtime built or not.
        for missing in ([rust], [tools], [rust, tools], [git, rust], [git, rust, tools]):
            self.assertEqual(launcher.play_gate(missing, built=False), "locked", missing)
            self.assertEqual(launcher.play_gate(missing, built=True), "locked", missing)
            self.assertEqual(launcher.update_gate(missing), "locked", missing)
        # Only Git missing: the game still starts on a runtime built earlier, never without one; Update waits.
        self.assertEqual(launcher.play_gate([git], built=True), "play")
        self.assertEqual(launcher.play_gate([git], built=False), "locked")
        self.assertEqual(launcher.update_gate([git]), "locked")
        # No "don't ask again" any more: the setting is gone and an old saved value is dropped.
        self.assertNotIn("build_tools", launcher.DEFAULTS)
        self.assertNotIn("build_tools", launcher.normalise({"build_tools": "no"}))
        self.assertFalse(hasattr(launcher, "tools_plan"))
        with tempfile.TemporaryDirectory() as repo:
            self.assertFalse(launcher.runtime_built(repo))
            exe = os.path.join(repo, "d3d12", "target", "diag", "leonida.exe")
            os.makedirs(os.path.dirname(exe))
            Path(exe).write_bytes(b"MZ")
            self.assertTrue(launcher.runtime_built(repo))

    def test_cargo_where_build_nvidia_finds_it(self):
        name = "cargo.exe" if launcher.WINDOWS else "cargo"
        with tempfile.TemporaryDirectory() as tmp:
            home, cargo_home = os.path.join(tmp, "home"), os.path.join(tmp, "cargo-home")
            self.assertIsNone(launcher.cargo_path(which=lambda n: None, env={"USERPROFILE": home}))
            self.assertEqual(launcher.cargo_path(which=lambda n: "P/cargo" if n == "cargo" else None, env={}),
                             "P/cargo")
            os.makedirs(os.path.join(cargo_home, "bin"))
            Path(cargo_home, "bin", name).write_bytes(b"")
            self.assertEqual(launcher.cargo_path(which=lambda n: None, env={"USERPROFILE": home,
                                                                             "CARGO_HOME": cargo_home}),
                             os.path.join(cargo_home, "bin", name))
            rustup = os.path.join(home, ".cargo", "bin", name)
            os.makedirs(os.path.dirname(rustup))
            Path(rustup).write_bytes(b"")
            self.assertEqual(launcher.cargo_path(which=lambda n: None, env={"USERPROFILE": home}), rustup)
            env = {"USERPROFILE": home, "PATH": "A"}
            launcher.add_cargo_to_path(env, find=lambda env: launcher.cargo_path(which=lambda n: None, env=env))
            self.assertEqual(env["PATH"].split(os.pathsep)[0], os.path.dirname(rustup))

    def test_the_cpp_tools_through_vswhere_previews_included(self):
        class Done:
            def __init__(self, code, out):
                self.returncode, self.stdout = code, out
        with tempfile.TemporaryDirectory() as tmp:
            vs = os.path.join(tmp, "pf86")
            vswhere = os.path.join(vs, "Microsoft Visual Studio", "Installer", "vswhere.exe")
            self.assertFalse(launcher.msvc_present(env={"ProgramFiles(x86)": vs}))
            os.makedirs(os.path.dirname(vswhere))
            Path(vswhere).write_bytes(b"")
            seen = []
            self.assertTrue(launcher.msvc_present(run=lambda c: seen.append(c) or Done(0, "C:/BuildTools\n"),
                                                  env={"ProgramFiles(x86)": vs}))
            self.assertIn(launcher.MSVC_COMPONENT, seen[0])
            self.assertIn("-prerelease", seen[0])
            self.assertFalse(launcher.msvc_present(run=lambda c: Done(0, ""), env={"ProgramFiles(x86)": vs}))
        self.assertTrue(launcher.build_tools_present(cargo=lambda: "cargo", msvc=lambda: True))
        self.assertFalse(launcher.build_tools_present(cargo=lambda: None, msvc=lambda: True))
        self.assertFalse(launcher.build_tools_present(cargo=lambda: "cargo", msvc=lambda: False))

    def test_the_install_is_the_installer_s_winget_packages(self):
        script = launcher.build_tools_command("W:/winget.exe")[-1]
        self.assertIn("'Rustlang.Rustup'", script)
        self.assertIn("'Microsoft.VisualStudio.2022.BuildTools'", script)
        self.assertIn("'--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'", script)
        self.assertEqual(script.count("& 'W:/winget.exe'"), 2)

    def test_after_an_update_without_cargo_nothing_stale_is_kept_quiet(self):
        """d3d12/ changed and no cargo: no build that would fail, and the next PLAY offers the tools; with cargo the
        runtime is rebuilt as before (the script's normal logic, no other runtime in between)."""
        built = []
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(launcher.rebuild_if_changed(True, "R", windows=True, cargo=lambda: None), 0)
            self.assertEqual(launcher.rebuild_if_changed(True, "R", build=lambda: built.append(1) or 0,
                                                         windows=True), 0)
        self.assertEqual(built, [1])
        self.assertIn("PLAY offers the build tools", out.getvalue())

    def test_play_goes_through_the_tools_check(self):
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        play = source[source.index("        def play(self, diagnostic=False"):source.index("        def start_game(")]
        self.assertIn("self.with_build_tools(lambda: self.play(diagnostic, checked=True))", play)
        self.assertIn('(t("Install build tools"),', source)


class RunPythonTests(unittest.TestCase):
    """Mandy.exe --run-python: the installed app runs the repository's Python tools with the Python it carries."""

    def test_runs_a_script_as_main_with_its_argv_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.json")
            script = os.path.join(tmp, "tool.py")
            Path(script).write_text(
                "import json, os, sys\n"
                f"json.dump({{'name': __name__, 'argv': sys.argv, 'cwd': os.getcwd()}}, open({out!r}, 'w'))\n"
                "sys.exit(3 if '--fail' in sys.argv else 0)\n", encoding="utf-8")
            argv = list(sys.argv)
            cwd = os.getcwd()
            self.assertEqual(launcher.run_python(["-I", script, "--game", "G"]), 0)
            data = json.loads(Path(out).read_text(encoding="utf-8"))
            self.assertEqual(data["name"], "__main__")
            self.assertEqual(data["argv"], [script, "--game", "G"])
            self.assertEqual(os.path.normcase(data["cwd"]), os.path.normcase(cwd))
            self.assertEqual(sys.argv, argv)   # restored
            self.assertEqual(launcher.run_python(["-I", "-3", script, "--fail"]), 3)
            self.assertEqual(launcher.run_python([]), 2)

    def test_main_dispatches_run_python(self):
        with patch.object(launcher, "run_python", lambda args: 7 if args == ["-I", "x.py"] else 0), \
                patch.object(sys, "argv", ["Mandy.exe", "--run-python", "-I", "x.py"]):
            self.assertEqual(launcher.main(), 7)

    def test_the_start_scripts_get_the_installed_app_s_python(self):
        exe = os.path.join("C:", os.sep, "Mandy app", "Mandy.exe")
        env = launcher.tool_python_env(True, executable=exe)
        self.assertEqual(json.loads(env["LEONIDA_PYTHON"]), [exe, "--run-python"])
        self.assertEqual(launcher.tool_python_env(False), {})
        # The mod manager in the installed app: Mandy.exe --run-python, no Python of the PC needed.
        self.assertEqual(launcher.python_command(True, executable=exe)[:2], [exe, "--run-python"])
        script = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
        self.assertIn("$env:LEONIDA_PYTHON", script)
        self.assertIn("'LEONIDA_PYTHON'", script)   # kept through the clean-up of LEONIDA_* variables


class HelpPageTests(unittest.TestCase):
    """Help (the sidebar page) and docs/launcher.md's "Troubleshooting": the same seven steps, with the launcher's own
    labels, and Copy info's button running the Play page's copy."""

    def test_seven_steps_with_the_launcher_s_own_labels(self):
        steps = launcher.help_steps()
        self.assertEqual(len(steps), 7)
        text = "\n".join(s for s, _ in steps)
        for label in ("Update Mandy", "Precompile every pipeline", "Settings", "Clear shader cache", "Tools",
                      "Copy info for a bug report", "Series S", "Shader Cache Size", "Unlimited"):
            self.assertIn(label, text)
        self.assertEqual([a for _, a in steps if a], ["update", "clear_cache", "copy_report"])

    def test_every_step_is_translated_with_the_translated_labels(self):
        for code in ("fr", "es", "pt", "de"):
            strings = launcher.load_strings(code)
            with patch.dict(launcher.STRINGS, strings, clear=True):
                steps = launcher.help_steps()
                self.assertIn(strings["Copy info for a bug report"], steps[-1][0], code)
                self.assertIn(strings["Clear shader cache"], steps[4][0], code)
                for english in ("Help", "Most stutters and crashes go away with these steps, in this order."):
                    self.assertIn(english, strings, code)

    def test_the_buttons_run_the_window_s_own_methods(self):
        """build_help binds each step's action by name (getattr): Copy info is the Play page's copy_report."""
        import ast
        tree = ast.parse((ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8"))
        methods = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for _, action in launcher.help_steps():
            if action:
                self.assertIn(action, methods)
        help_page = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_help")
        self.assertIn("getattr(self, action)", ast.unparse(help_page))
        play = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "build_play")
        self.assertIn("command=self.copy_report", ast.unparse(play))

    def test_the_doc_has_the_same_steps(self):
        doc = (ROOT / "docs" / "launcher.md").read_text(encoding="utf-8")
        self.assertIn("## Troubleshooting", doc)
        section = doc.split("## Troubleshooting", 1)[1].split("\n## ", 1)[0]
        for label in ("Update Mandy", "Precompile every pipeline", "Shader Cache Size", "Unlimited", "Series S",
                      "Clear shader cache", "Copy info for a bug report", "Help"):
            self.assertIn(label, section)
        self.assertEqual(sum(1 for line in section.splitlines() if line[:3] in {f"{i}. " for i in range(1, 8)}), 7)
        self.assertIn("## Installed Mandy (Setup.exe) vs running from the repository", doc)


class ReleasePackagingMatchTests(unittest.TestCase):
    """The launcher and the release's packaging (#3346) agree on the shortcuts' AppUserModelID."""

    def test_the_app_id_is_the_shortcuts(self):
        self.assertEqual(launcher.APP_ID, "ProjectLeonida.Mandy")
        iss = ROOT / "packaging" / "windows" / "mandy.iss"
        if not iss.exists():
            self.skipTest("packaging/windows/mandy.iss is not on this branch (#3346)")
        import re
        ids = set(re.findall(r'AppUserModelID:\s*"([^"]+)"', iss.read_text(encoding="utf-8")))
        self.assertEqual(ids, {launcher.APP_ID})


class DepsBannerTests(unittest.TestCase):
    """What Mandy needs on the PC (tools/mandy_deps.py, shared with Mandy Setup): the Play page's banner, its
    install, the PATH brought up to date after it, and Not now; from source too (Launcher.bat, old zip copies)."""

    def test_the_probes_name_what_is_missing_in_order(self):
        deps = launcher.deps
        self.assertEqual(deps.missing(git=lambda: "g", cargo=lambda: "c", msvc=lambda: True), [])
        self.assertEqual(deps.missing(git=lambda: None, cargo=lambda: None, msvc=lambda: False),
                         ["git", "rust", "build_tools"])
        self.assertEqual(deps.missing(git=lambda: None, cargo=lambda: "c", msvc=lambda: True), ["git"])
        # The launcher's own probes are the module's (Mandy Setup imports the same).
        self.assertIs(launcher.find_git, deps.find_git)
        self.assertIs(launcher.cargo_path, deps.find_cargo)
        self.assertIs(launcher.msvc_present, deps.msvc_present)

    def test_the_banner_per_missing_set(self):
        self.assertIsNone(launcher.deps_banner([]))
        reason = ". " + launcher.DEPS_REASON
        self.assertEqual(launcher.deps_banner(["git"]), "Missing: Git" + reason)
        self.assertEqual(launcher.deps_banner(["build_tools", "rust"]), "Missing: Rust, C++ Build Tools" + reason)
        self.assertEqual(launcher.deps_banner(["git", "rust", "build_tools"]),
                         "Missing: Git, Rust, C++ Build Tools" + reason)
        self.assertIn("Install them to continue", launcher.DEPS_REASON)
        # No "Not now": the banner has no dismissed state.
        with self.assertRaises(TypeError):
            launcher.deps_banner(["rust"], dismissed=True)
        self.assertIn("administrator rights", launcher.deps_install_note(["build_tools"]))
        self.assertNotIn("administrator rights", launcher.deps_install_note(["git", "rust"]))
        # No winget: what to install, no link.
        text = launcher.no_winget_text(["git", "build_tools"])
        self.assertIn("Git, C++ Build Tools", text)
        self.assertNotIn("http", text)

    def test_the_install_plan(self):
        deps = launcher.deps
        plan = deps.install_plan(["build_tools", "git"], "W")
        self.assertEqual([c[3] for c in plan], ["Git.Git", "Microsoft.VisualStudio.2022.BuildTools"])
        self.assertEqual(plan[1][-2:], ["--override", deps.BUILD_TOOLS_OVERRIDE])
        self.assertNotIn("--override", plan[0])
        script = launcher.deps_install_command(["rust"], "W:/winget.exe")[-1]
        self.assertEqual(script.count("& 'W:/winget.exe'"), 1)
        self.assertIn("'Rustlang.Rustup'", script)

    def test_without_winget_the_official_installers_run_through_mandy_deps(self):
        command = launcher.deps_install_command(["rust", "build_tools"], None)
        self.assertEqual(os.path.basename(command[-4]), "mandy_deps.py")
        self.assertEqual(command[-3:], ["--install", "rust", "build_tools"])
        self.assertIn("official installer", launcher.deps_install_note(["rust"], None))

    def test_the_path_is_brought_up_to_windows_own(self):
        registry = {("HKEY_LOCAL_MACHINE", "Path"): os.pathsep.join(["C:\\A", "C:\\Git\\cmd"]),
                    ("HKEY_CURRENT_USER", "Path"): "%TESTHOME%\\.cargo\\bin"}

        def read(hive, key, value):
            if (hive, value) not in registry:
                raise OSError("no such value")
            return registry[(hive, value)]
        env = {"PATH": "C:\\A"}
        with patch.dict(os.environ, {"TESTHOME": "C:\\Users\\x"}):
            added = launcher.deps.refresh_path(env, read=read)
            self.assertEqual(launcher.deps.refresh_path(env, read=read), [])   # nothing new the second time
        self.assertEqual(added, ["C:\\Git\\cmd", "C:\\Users\\x\\.cargo\\bin"])
        self.assertEqual(env["PATH"].split(os.pathsep), ["C:\\A", "C:\\Git\\cmd", "C:\\Users\\x\\.cargo\\bin"])

    def test_the_banner_is_wired_from_source_too(self):
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        init = source[source.index("            self.read_rail()\n            self.deps_missing"):][:400]
        self.assertIn("self.check_deps()", init)
        self.assertNotIn("FROZEN", init)
        finished = source[source.index("        def finished(self, code):"):][:2500]
        self.assertIn("deps.refresh_path()", finished)
        self.assertIn("self.check_deps()", finished)
        # One action on the banner, no "Not now" anywhere, no remembered refusal.
        self.assertNotIn('t("Not now")', source)
        self.assertNotIn("deps_dismissed", source)
        self.assertNotIn("dismiss_deps", source)
        self.assertNotIn('"build_tools", "no"', source)
        banner = source[source.index("self.deps_banner = tk.Frame("):][:900]
        self.assertEqual(banner.count("ttk.Button("), 1)
        # PLAY and Update Mandy go through the gates and lock while a tool is missing.
        self.assertIn("play_gate(missing, runtime_built(REPO))", source)
        update = source[source.index("        def update(self):"):][:400]
        self.assertIn('update_gate(missing) == "locked"', update)
        self.assertIn("self.locked(missing)", update)
        # A failed install leaves PLAY locked: the install's end re-probes, it does not start the game.
        finished = source[source.index("        def finished(self, code):"):][:2500]
        deps_end = finished[finished.index('if self.kind == "deps":'):][:300]
        self.assertNotIn("self.play(", deps_end)

    def test_the_install_is_offered_at_the_first_start(self):
        git = launcher.deps.GIT
        self.assertTrue(launcher.deps_prompt_due([git], prompted=False, busy=False))
        self.assertFalse(launcher.deps_prompt_due([git], prompted=True, busy=False))   # once a session
        self.assertFalse(launcher.deps_prompt_due([git], prompted=False, busy=True))   # not over a running task
        self.assertFalse(launcher.deps_prompt_due([], prompted=False, busy=False))
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        show = source[source.index("        def show_deps(self, names):"):][:1200]
        self.assertIn("deps_prompt_due(", show)
        self.assertIn("self.root.after(300, self.install_deps)", show)

    def test_the_zip_is_only_the_last_resort(self):
        plan = launcher.first_download_plan
        self.assertEqual(plan(True, False, None), "clone")
        self.assertEqual(plan(True, True, "https://h/x.zip"), "clone")
        # Without Git: install it first, never the zip straight away.
        self.assertEqual(plan(False, False, "https://h/x.zip"), "install_git")
        # Git's install failed: the zip, when the host serves one.
        self.assertEqual(plan(False, True, "https://h/x.zip"), "zip")
        self.assertEqual(plan(False, True, None), "need_git")
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        first = source[source.index("    def first_run(root, preview: bool = False) -> bool:"):]
        self.assertIn("isinstance(error, GitInstallFailed)", first)
        self.assertIn('t("Download a zip instead")', first)
        self.assertIn("zip_link.pack(", first)


class GitForUpdateTests(unittest.TestCase):
    """A git copy on a PC without Git: Update Mandy says Git is needed and installs it first (PLAY does not need it)."""

    def test_update_installs_git_first(self):
        statuses = iter([{"kind": "nogit", "behind": 0}, {"kind": "current", "behind": 0}])
        installed = []
        with patch.object(launcher, "update_status", lambda repo, git: next(statuses)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = launcher.run_update("R", git=lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""),
                                       install=True, get_git=lambda: installed.append(1) or "git")
        self.assertEqual(code, 0)
        self.assertEqual(installed, [1])
        self.assertIn("Already up to date", out.getvalue())
        # Without the window's OK (or a console's yes): nothing installed, the note says Git is missing.
        with patch.object(launcher, "update_status", lambda repo, git: {"kind": "nogit", "behind": 0}), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.run_update("R", get_git=lambda: self.fail("installed")), 1)

    def test_the_update_button_offers_git(self):
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        update = source[source.index("        def update(self):"):source.index("        def update_zip(self):")]
        self.assertIn("missing = find_git() is None", update)
        self.assertIn("update_command(install_git=missing)", update)
        self.assertIn("Updating Mandy needs Git", update)


class DesktopShortcutTests(unittest.TestCase):
    """From source (Launcher.bat), the "Mandy" desktop shortcut: offered once, never over an existing one, never in
    the installed app (Mandy Setup made its own), and Tools can make it later."""

    def test_offered_once_from_source_only(self):
        settings = launcher.normalise({})
        self.assertTrue(launcher.shortcut_offer_due(settings, lnk_exists=False, frozen=False, windows=True))
        self.assertFalse(launcher.shortcut_offer_due(settings, lnk_exists=True, frozen=False, windows=True))
        self.assertFalse(launcher.shortcut_offer_due(settings, lnk_exists=False, frozen=True, windows=True))
        self.assertFalse(launcher.shortcut_offer_due(settings, lnk_exists=False, frozen=False, windows=False))
        # Add or No thanks: remembered, not asked again.
        settings["shortcut_offered"] = True
        settings = launcher.normalise(settings)
        self.assertTrue(settings["shortcut_offered"])
        self.assertFalse(launcher.shortcut_offer_due(settings, lnk_exists=False, frozen=False, windows=True))
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        offer = source[source.index("        def offer_shortcut(self):"):source.index("        def create_shortcut(self):")]
        self.assertIn('self.remember_answer("shortcut_offered", True)', offer)
        self.assertIn('(t("Create desktop shortcut"),', source)

    def test_the_shortcut_s_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            made = []
            repo = os.path.join(tmp, "repo")
            lnk = launcher.make_desktop_shortcut(repo, desktop=tmp, create=lambda *a: made.append(a),
                                                 icon=lambda r: "I.ico")
            self.assertEqual(lnk, os.path.join(tmp, "Mandy.lnk"))
            self.assertEqual(made, [(lnk, os.path.join(repo, "Launcher.bat"), "", repo, "I.ico",
                                     "ProjectLeonida.Mandy", launcher.deps.SHOW_MINIMIZED)])
            # An existing Mandy.lnk is never touched.
            Path(lnk).write_bytes(b"theirs")
            with self.assertRaises(FileExistsError):
                launcher.make_desktop_shortcut(repo, desktop=tmp, create=lambda *a: self.fail("written"))
            self.assertEqual(Path(lnk).read_bytes(), b"theirs")
        command = launcher.deps.shortcut_command("L.lnk", "T.bat", "", "D", "I.ico", "ProjectLeonida.Mandy", 7, "s.ps1")
        self.assertEqual(command[command.index("-AppId") + 1], "ProjectLeonida.Mandy")
        self.assertEqual(command[command.index("-Target") + 1], "T.bat")
        self.assertEqual(command[command.index("-Show") + 1], "7")
        self.assertIn("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3", launcher.deps._LINK_SCRIPT)   # PKEY_AppUserModel_ID

    def test_the_icon_is_made_once_from_the_png(self):
        import struct
        with tempfile.TemporaryDirectory() as tmp:
            repo, folder = os.path.join(tmp, "repo"), os.path.join(tmp, "cfg")
            os.makedirs(os.path.join(repo, "assets"))
            shutil.copyfile(ROOT / "assets" / "mandy.png", os.path.join(repo, "assets", "mandy.png"))
            ico = launcher.shortcut_icon(repo, folder)
            self.assertEqual(ico, os.path.join(folder, "mandy.ico"))
            data = Path(ico).read_bytes()
            self.assertEqual(struct.unpack("<HHH", data[:6]), (0, 1, 1))
            self.assertEqual(data[22:30], b"\x89PNG\r\n\x1a\n")
            width = struct.unpack(">I", data[22 + 16:22 + 20])[0]
            self.assertLessEqual(width, 256)
            # The repository's own .ico wins.
            Path(repo, "assets", "mandy.ico").write_bytes(b"ico")
            self.assertEqual(launcher.shortcut_icon(repo, folder), os.path.join(repo, "assets", "mandy.ico"))

    @unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
    def test_a_real_shortcut_carries_the_app_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            lnk = os.path.join(tmp, "Mandy.lnk")
            launcher.deps.create_shortcut(lnk, str(ROOT / "Launcher.bat"), "", str(ROOT), "", "ProjectLeonida.Mandy")
            data = Path(lnk).read_bytes()
            self.assertIn("ProjectLeonida.Mandy".encode("utf-16-le"), data)
            with self.assertRaises(FileExistsError):
                launcher.deps.create_shortcut(lnk, "x", "", "", "", "x")


class GamePathTests(unittest.TestCase):
    """A repository made with make_game.py names the game in game_path.txt: the installed app starts from it."""

    def test_game_path_fills_an_empty_game_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, game = os.path.join(tmp, "repo"), os.path.join(tmp, "game")
            os.makedirs(repo)
            os.makedirs(game)
            self.assertEqual(launcher.game_dir_from_repo(repo), "")
            Path(repo, "game_path.txt").write_text(game + "\n", encoding="utf-8")
            self.assertEqual(launcher.game_dir_from_repo(repo), "")   # no game executable there
            Path(game, launcher.EXPECTED_EXE).write_bytes(b"")
            self.assertEqual(launcher.game_dir_from_repo(repo), game)
            # The executable's own path: its folder.
            Path(repo, "game_path.txt").write_text(os.path.join(game, launcher.EXPECTED_EXE), encoding="utf-8")
            self.assertEqual(launcher.game_dir_from_repo(repo), game)
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        self.assertIn('if not settings["game_dir"].strip():\n        # A repository made with make_game.py', source)


class DarkTitleBarTests(unittest.TestCase):
    """The launcher's windows get Windows' dark title bar as Mandy Setup's does (deps.dark_title_bar)."""

    class Window:
        def __init__(self):
            self.later = []

        def update_idletasks(self):
            pass

        def winfo_id(self):
            return 1234

        def after(self, ms, call):
            self.later.append(call)

    def dll(self, codes):
        calls = []

        class User32:
            @staticmethod
            def GetParent(child):
                calls.append(("GetParent", child))
                return 99

        class Dwm:
            @staticmethod
            def DwmSetWindowAttribute(hwnd, attribute, value, size):
                calls.append(("Dwm", hwnd, attribute, size))
                return codes.pop(0)

        class Dll:
            user32, dwmapi = User32, Dwm
        return Dll, calls

    def test_attribute_20_then_19(self):
        dll, calls = self.dll([0])
        self.assertTrue(launcher.deps.dark_title_bar(self.Window(), windows=True, dll=dll))
        self.assertEqual(calls[0], ("GetParent", 1234))
        self.assertEqual([c[2] for c in calls[1:]], [20])
        # Windows 10 before 20H1 refuses 20 and takes 19.
        dll, calls = self.dll([1, 0])
        self.assertTrue(launcher.deps.dark_title_bar(self.Window(), windows=True, dll=dll))
        self.assertEqual([c[2] for c in calls[1:]], [20, 19])
        self.assertEqual(calls[1][1], 99)   # the frame's handle, not Tk's child
        dll, calls = self.dll([1, 1])
        self.assertFalse(launcher.deps.dark_title_bar(self.Window(), windows=True, dll=dll))
        self.assertFalse(launcher.deps.dark_title_bar(self.Window(), windows=False, dll=dll))

    def test_every_launcher_window_asks_for_it_once_mapped(self):
        window = self.Window()
        with patch.object(launcher, "WINDOWS", True),                 patch.object(launcher.deps, "dark_title_bar", lambda w: w.later.append("dark")):
            launcher.dark_window(window)
            self.assertEqual(len(window.later), 1)   # after Tk maps it, not now
            window.later[0]()
        self.assertEqual(window.later[-1], "dark")
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        titled = source.count("tk.Toplevel(") - source.count("wm_overrideredirect(True)")
        import re
        calls = re.findall(r"(?m)^ {12}dark_window\((?:win|window)\)$", source)
        self.assertEqual(len(calls), titled)
        self.assertIn("    dark_window(root)", source)


class RepoSourceTests(unittest.TestCase):
    """The Mandy repository setting (update source): any git host, the default left alone."""

    def test_addresses_of_every_host(self):
        ok = ("https://github.com/ProjectLeonida/mandy", "https://github.com/a/b.git", "https://gitlab.com/a/b",
              "https://codeberg.org/a/b", "https://git.example.org/team/mandy.git", "ssh://git@host.org/a/b.git",
              "git://host.org/a/b", "git@gitlab.com:a/b.git", "")
        for url in ok:
            self.assertEqual(launcher.repo_url_problem(url), "", url)
        self.assertIn("user name or password", launcher.repo_url_problem("https://me:pw@github.com/a/b"))
        self.assertIn("user name or password", launcher.repo_url_problem("https://token@github.com/a/b"))
        self.assertIn("spaces", launcher.repo_url_problem("https://github.com/a b/c"))
        self.assertIn("full address", launcher.repo_url_problem("https://github.com/a"))
        self.assertIn("https, ssh or git", launcher.repo_url_problem("ftp://host/a/b"))
        self.assertIn("https, ssh or git", launcher.repo_url_problem("C:/folder"))

    def test_the_archive_on_each_host(self):
        self.assertEqual(launcher.archive_url("https://github.com/ProjectLeonida/mandy.git"),
                         "https://github.com/ProjectLeonida/mandy/archive/refs/heads/main.zip")
        self.assertEqual(launcher.archive_url(launcher.DEFAULT_REPO), launcher.MAIN_ZIP)
        self.assertEqual(launcher.archive_url("https://gitlab.com/team/mandy"),
                         "https://gitlab.com/team/mandy/-/archive/main/mandy-main.zip")
        self.assertEqual(launcher.archive_url("https://gitlab.example.org/team/mandy.git"),
                         "https://gitlab.example.org/team/mandy/-/archive/main/mandy-main.zip")
        self.assertEqual(launcher.archive_url("https://codeberg.org/team/mandy"),
                         "https://codeberg.org/team/mandy/archive/main.zip")
        self.assertEqual(launcher.archive_url("https://gitea.example.org/team/mandy"),
                         "https://gitea.example.org/team/mandy/archive/main.zip")
        # An unknown host or an ssh address: no zip, the player is told to install Git.
        self.assertEqual(launcher.archive_url("https://git.example.org/team/mandy"), "")
        self.assertEqual(launcher.archive_url("git@gitlab.com:team/mandy.git"), "")
        self.assertIn("install Git", launcher.ZIP_NEEDS_GIT)

    def test_the_default_never_moves_origin(self):
        for old, new in (("", ""), ("", launcher.DEFAULT_REPO), (launcher.DEFAULT_REPO + ".git", ""),
                         ("", "https://GitHub.com/ProjectLeonida/mandy/")):
            self.assertFalse(launcher.origin_change_due(old, new), (old, new))
        self.assertTrue(launcher.origin_change_due("", "https://codeberg.org/team/mandy"))
        self.assertTrue(launcher.origin_change_due("https://codeberg.org/team/mandy", ""))   # back to the default
        self.assertFalse(launcher.origin_change_due("https://codeberg.org/team/mandy",
                                                    "https://codeberg.org/team/mandy.git"))
        self.assertEqual(launcher.source_url({}), launcher.REPO_URL)
        self.assertEqual(launcher.source_url({"repo_url": launcher.DEFAULT_REPO}), launcher.REPO_URL)
        self.assertEqual(launcher.source_url({"repo_url": "https://me:pw@x.org/a/b"}), launcher.REPO_URL)
        self.assertEqual(launcher.source_url({"repo_url": "https://codeberg.org/a/b"}), "https://codeberg.org/a/b")
        self.assertEqual(launcher.normalise({})["repo_url"], "")

    def test_set_origin_touches_origin_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            git = FakeGit({"remote": (0, lambda a: "https://git.leonida.now/leonida/mandy.git\n"
                                       if a[1] == "get-url" else "")})
            self.assertEqual(launcher.set_origin(tmp, "https://codeberg.org/team/mandy", git), (True, ""))
            self.assertEqual(git.calls[-1], ("remote", "set-url", "origin", "https://codeberg.org/team/mandy"))
            git.calls.clear()
            # The same repository spelled another way: nothing is run but the read.
            self.assertEqual(launcher.set_origin(tmp, launcher.DEFAULT_REPO, git), (True, ""))
            self.assertEqual(git.calls, [("remote", "get-url", "origin")])
            for call in git.calls:
                self.assertNotIn("push", call)
        with tempfile.TemporaryDirectory() as tmp:   # a zip copy: nothing to point
            done, why = launcher.set_origin(tmp, "https://codeberg.org/team/mandy", FakeGit({}))
            self.assertFalse(done)
            self.assertIn("not a git clone", why)

    def test_the_update_check_is_git_for_any_host(self):
        # update_status fetches origin with git (no host's web API), so a moved origin is followed as is; the default
        # repository is checked exactly as before.
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            git = FakeGit({"rev-list": (0, "0")})
            with patch.object(launcher.urllib.request, "urlopen", side_effect=AssertionError("no web call")):
                status = launcher.update_status(tmp, git)
        self.assertEqual(status["kind"], "current")
        self.assertIn(("fetch", "--quiet"), git.calls)

    def test_the_settings_page_has_the_field_and_reset(self):
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        self.assertIn('t("Mandy repository (update source)")', source)
        self.assertIn('var.set(DEFAULT_REPO)', source)
        self.assertIn('branch.set(REPO_BRANCH)', source)   # Reset: the repository and the branch
        self.assertIn('t("Update source: {url} (branch {branch})"', source)


class LauncherRestartTests(unittest.TestCase):
    """An update that changes the launcher's own files starts it again (from source), never under the game."""

    def test_which_files_are_the_launchers(self):
        self.assertTrue(launcher.launcher_files_changed(["tools/leonida_launcher.py"]))
        self.assertTrue(launcher.launcher_files_changed(["d3d12/x.rs", "tools/launcher_i18n/fr.json"]))
        self.assertTrue(launcher.launcher_files_changed(["Launcher.bat"]))
        self.assertFalse(launcher.launcher_files_changed(["d3d12/crates/a.rs", "docs/launcher.md"]))
        self.assertFalse(launcher.launcher_files_changed([]))

    def test_when_it_restarts(self):
        self.assertTrue(launcher.restart_due(True, 0, game_running=False))   # from source and installed alike
        self.assertFalse(launcher.restart_due(False, 0, game_running=False))   # no launcher file
        self.assertFalse(launcher.restart_due(True, 1, game_running=False))    # the update failed
        self.assertFalse(launcher.restart_due(True, 0, game_running=True))     # the game runs: wait

    def test_the_installed_app_restarts_as_itself(self):
        # Mandy.exe started again, so it hands over to the repository's new launcher.
        self.assertEqual(launcher.launcher_command(frozen=True, executable="C:/P/Mandy/Mandy.exe"),
                         ["C:/P/Mandy/Mandy.exe"])

    def test_what_the_window_does_after_the_update(self):
        self.assertEqual(launcher.update_restart(True, 0, game_running=False), "restart")
        self.assertEqual(launcher.update_restart(True, 1, game_running=False), "ask")   # the build failed after git
        self.assertEqual(launcher.update_restart(False, 0, game_running=False), "")
        self.assertEqual(launcher.update_restart(False, 1, game_running=False), "")
        self.assertEqual(launcher.update_restart(True, 0, game_running=True), "")

    def test_a_moved_head_counts_only_with_a_launcher_file(self):
        # The window's own check, without the update's output: HEAD before and after, git's names between them.
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            before = launcher.launcher_fingerprint(tmp, FakeGit({"rev-parse": (0, "aaa\n")}))
            self.assertEqual(before["head"], "aaa")
            for names, changed in (("tools/leonida_launcher.py\n", True), ("tools/launcher_i18n/fr.json\n", True),
                                   ("d3d12/crates/a.rs\nd3d12/docs/switches.md\n", False)):
                git = FakeGit({"rev-parse": (0, "bbb\n"), "diff": (0, names)})
                self.assertEqual(launcher.launcher_changed(tmp, before, git), changed, names)
                self.assertIn(("diff", "--name-only", "aaa", "bbb"), git.calls)
            same = FakeGit({"rev-parse": (0, "aaa\n"), "diff": (0, "tools/leonida_launcher.py\n")})
            self.assertFalse(launcher.launcher_changed(tmp, before, same))   # HEAD did not move
            self.assertFalse(launcher.launcher_changed(tmp, None, same))     # nothing noted before

    def test_the_files_on_disk_count_without_git(self):
        # A zip copy has no HEAD: the hash of the launcher's files tells the change.
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "tools", "launcher_i18n").mkdir(parents=True)
            Path(tmp, "tools", "launcher_i18n", "fr.json").write_text("{}\n", encoding="utf-8")
            Path(tmp, "d3d12").mkdir()
            Path(tmp, "d3d12", "a.rs").write_text("a\n", encoding="utf-8")
            before = launcher.launcher_fingerprint(tmp)
            self.assertEqual(before["head"], "")
            Path(tmp, "d3d12", "a.rs").write_text("b\n", encoding="utf-8")
            self.assertFalse(launcher.launcher_changed(tmp, before))
            Path(tmp, "tools", "launcher_i18n", "fr.json").write_text('{"Play": "Jouer"}\n', encoding="utf-8")
            self.assertTrue(launcher.launcher_changed(tmp, before))

    def test_the_rail_corner(self):
        self.assertEqual(launcher.rail_text("main e1a13ab25", "RTX 4070 · 591.44"),
                         "main e1a13ab25\nRTX 4070 · 591.44")
        self.assertEqual(launcher.rail_text("", "RTX 4070"), "RTX 4070")
        self.assertEqual(launcher.rail_text("main e1a13ab25", ""), "main e1a13ab25")


class BootstrapperTests(unittest.TestCase):
    """The installed Mandy.exe runs the repository's launcher, so Update Mandy updates the launcher without a new
    Mandy Setup."""

    def make_repo(self, tmp, min_bootstrap=None):
        os.makedirs(os.path.join(tmp, "scripts"))
        os.makedirs(os.path.join(tmp, "d3d12", "scripts"))
        os.makedirs(os.path.join(tmp, "tools"))
        Path(tmp, "scripts", "play-d3d12.ps1").write_text("", encoding="utf-8")
        Path(tmp, "d3d12", "scripts", "play-nvidia.ps1").write_text("", encoding="utf-8")
        body = "" if min_bootstrap is None else f"MIN_BOOTSTRAP = {min_bootstrap}\n"
        path = Path(tmp, "tools", "leonida_launcher.py")
        path.write_text("import sys\n" + body, encoding="utf-8")
        return str(path)

    def test_the_app_hands_over_to_a_valid_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_repo(tmp)
            self.assertEqual(launcher.repo_launcher(tmp, frozen=True, hosted=False), path)
            self.assertEqual(launcher.repo_launcher(tmp, frozen=False, hosted=False), "")   # from source
            self.assertEqual(launcher.repo_launcher(tmp, frozen=True, hosted=True), "")     # already the repo's copy
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.repo_launcher(tmp, frozen=True, hosted=False), "")    # no repository yet

    def test_hand_over_sets_argv_path_and_environment(self):
        seen = {}

        def run(path, run_name):
            seen.update(path=path, name=run_name, argv=list(sys.argv), first=sys.path[0])
            raise SystemExit(3)
        env = {}
        saved_argv, saved_path = list(sys.argv), list(sys.path)
        try:
            code = launcher.hand_over("C:/repo/tools/leonida_launcher.py", ["Mandy.exe", "--update", "C:/repo"],
                                      environ=env, run=run)
        finally:
            sys.argv, sys.path[:] = saved_argv, saved_path
        self.assertEqual(code, 3)
        self.assertEqual(seen["name"], "__main__")
        self.assertEqual(seen["argv"], ["C:/repo/tools/leonida_launcher.py", "--update", "C:/repo"])
        self.assertEqual(seen["first"], os.path.dirname("C:/repo/tools/leonida_launcher.py"))
        self.assertEqual(env[launcher.HOST_ENV], "frozen")
        self.assertEqual(env[launcher.HOST_VERSION_ENV], str(launcher.BOOTSTRAP_VERSION))

    def test_a_repository_launcher_that_breaks_falls_back(self):
        def run(path, run_name):
            raise ImportError("no module named something_new")
        env = {}
        saved_argv, saved_path = list(sys.argv), list(sys.path)
        with contextlib.redirect_stderr(io.StringIO()):
            code = launcher.hand_over("C:/repo/tools/leonida_launcher.py", ["Mandy.exe"], environ=env, run=run)
        self.assertIsNone(code)
        self.assertEqual(sys.argv, saved_argv)   # put back for the installed copy
        self.assertEqual(sys.path, saved_path)
        self.assertNotIn(launcher.HOST_ENV, env)

    def test_hosted_only_outside_the_bundle_and_when_told(self):
        env = {launcher.HOST_ENV: "frozen"}
        self.assertTrue(launcher.is_hosted(True, env, here="C:/repo/tools/leonida_launcher.py", bundle="C:/P/_internal"))
        self.assertFalse(launcher.is_hosted(True, env, here="C:/P/_internal/leonida_launcher.py",
                                            bundle="C:/P/_internal"))   # the app's own copy, restarted
        self.assertFalse(launcher.is_hosted(True, {}, here="C:/repo/tools/leonida_launcher.py", bundle="C:/P/_internal"))
        self.assertFalse(launcher.is_hosted(False, env, here="C:/repo/tools/leonida_launcher.py", bundle="C:/P/x"))

    def test_the_repository_copy_reads_its_own_files(self):
        here = os.path.dirname(os.path.abspath(launcher.__file__))
        self.assertEqual(launcher.code_dir(frozen=True, hosted=True), here)
        self.assertEqual(launcher.code_dir(frozen=False, hosted=False), here)

    def test_bootstrap_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.needed_bootstrap(self.make_repo(tmp)), 1)   # says none
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.needed_bootstrap(self.make_repo(tmp, 2)), 2)
        self.assertEqual(launcher.needed_bootstrap("C:/nowhere/leonida_launcher.py"), 1)
        self.assertEqual(launcher.host_bootstrap({launcher.HOST_VERSION_ENV: "2"}), 2)
        self.assertEqual(launcher.host_bootstrap({}), launcher.BOOTSTRAP_VERSION)
        self.assertEqual(launcher.needed_bootstrap(launcher.__file__), launcher.MIN_BOOTSTRAP)
        self.assertLessEqual(launcher.MIN_BOOTSTRAP, launcher.BOOTSTRAP_VERSION)   # this file runs in today's app

    def test_a_new_setup_is_asked_only_for_a_newer_bootstrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_repo(tmp, launcher.BOOTSTRAP_VERSION + 1)
            calls = []
            with patch.object(launcher, "repo_launcher", return_value=path), \
                    patch.object(launcher, "hand_over", side_effect=lambda *a, **k: calls.append(a) or 0), \
                    patch.object(launcher, "run_gui", return_value=0), \
                    patch.object(sys, "argv", ["Mandy.exe"]):
                launcher.BOOTSTRAP_NOTE.clear()
                launcher.main()
            self.assertEqual(calls, [])
            self.assertEqual(launcher.BOOTSTRAP_NOTE.get("setup"), launcher.BOOTSTRAP_VERSION + 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_repo(tmp, launcher.BOOTSTRAP_VERSION)
            calls = []
            with patch.object(launcher, "repo_launcher", return_value=path), \
                    patch.object(launcher, "hand_over", side_effect=lambda *a, **k: calls.append(a) or 0), \
                    patch.object(sys, "argv", ["Mandy.exe"]):
                launcher.BOOTSTRAP_NOTE.clear()
                self.assertEqual(launcher.main(), 0)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("setup", launcher.BOOTSTRAP_NOTE)

    def test_releases_page(self):
        self.assertEqual(launcher.releases_url({"repo_url": ""}),
                         launcher.plain_repo(launcher.REPO_URL) + "/releases")

    def test_run_python_puts_the_script_folder_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "helper_mod_x.py").write_text("VALUE = 7\n", encoding="utf-8")
            Path(tmp, "main_x.py").write_text("import sys, helper_mod_x\nsys.exit(helper_mod_x.VALUE)\n",
                                              encoding="utf-8")
            saved = list(sys.path)
            code = launcher.run_python(["-I", os.path.join(tmp, "main_x.py")])
            sys.modules.pop("helper_mod_x", None)
            self.assertEqual(code, 7)
            self.assertEqual(sys.path, saved)

    def test_the_update_marks_a_launcher_change(self):
        def diff(args):
            return "tools/leonida_launcher.py\n" if args[:2] == ("diff", "--name-only") else ""
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            for names, marked in (("tools/leonida_launcher.py\n", True), ("d3d12/a.rs\n", False)):
                git = FakeGit({"rev-list": (0, "1"), "pull": (0, ""), "rev-parse": (0, "abc"),
                               "diff": (0, lambda a, n=names: n if a[:2] == ("diff", "--name-only") else "")})
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    launcher.run_update(tmp, git, build=lambda *a: 0, windows=False)
                self.assertEqual(launcher.LAUNCHER_UPDATED in out.getvalue(), marked, names)

    def test_the_window_restarts_only_after_the_game(self):
        source = (ROOT / "tools" / "leonida_launcher.py").read_text(encoding="utf-8")
        body = source[source.index("def restart_launcher(self):"):]
        body = body[:body.index("def copy_info")]
        self.assertIn("if self.process is not None:", body)   # never under a running game
        self.assertIn("launcher_command()", body)
        self.assertIn('t("Launcher updated: restarting…")', source)


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class UpdateRestartWindowTests(unittest.TestCase):
    """The window after Update Mandy, with a real git repository as the copy and a fake update child that prints
    nothing (the installed app's --update, whose output may never reach the window) and moves the copy itself."""

    run_git = staticmethod(ZipToCloneTests.run_git)

    def make_repo(self, tmp):
        repo = os.path.join(tmp, "repo")
        files = {"tools/leonida_launcher.py": "MIN_BOOTSTRAP = 1\n", "tools/launcher_i18n/fr.json": "{}\n",
                 "d3d12/crates/a.rs": "fn a() {}\n"}
        ZipToCloneTests.write(repo, files)
        self.run_git(repo, "init", "-q", "-b", "main")
        self.run_git(repo, "add", "-A")
        self.run_git(repo, "commit", "-q", "-m", "first")
        return repo

    def commit(self, repo, rel, text):
        ZipToCloneTests.write(repo, {rel: text})
        self.run_git(repo, "commit", "-q", "-am", "next")

    class SilentChild:
        """A finished update process whose stdout carried nothing."""

        def __init__(self, code):
            self.stdout = io.BytesIO(b"")
            self.code = code
            self.pid = 0

        def wait(self, timeout=None):
            return self.code

        def poll(self):
            return self.code

    def window(self, repo, body, versions=("main aaa",)):
        """Runs run_gui with Tk withdrawn and calls body(app, root) as its main loop; returns body's result."""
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
        rail = list(versions)

        def loop():
            app = root.report_callback_exception.__self__
            app.restart_launcher = lambda: result.setdefault("restarted", True)   # never a real process here
            app.ask_restart = lambda: result.setdefault("asked", True)
            with patch.object(launcher, "REPO", repo):
                result["body"] = body(app, root)

        def version():
            return rail.pop(0) if len(rail) > 1 else rail[0]

        with tempfile.TemporaryDirectory() as data:
            with (patch.object(tk, "Tk", return_value=root), patch.object(root, "mainloop", loop),
                  patch.object(launcher, "load_settings", return_value=settings(data_dir=data, game_dir="",
                                                                                 language="en")),
                  patch.dict(launcher.STRINGS, {}, clear=True),
                  patch.object(launcher, "update_status", return_value={"kind": "current", "behind": 0}),
                  patch.object(launcher, "rail_version", side_effect=version),
                  patch.object(launcher, "graphics_cards", return_value=[]),
                  patch("tkinter.messagebox.showerror") as showerror):
                self.assertEqual(launcher.run_gui(), 0, showerror.call_args)
        return result

    @staticmethod
    def close(root):
        """The window's pending after() calls cancelled first: the next test's Tk would run them otherwise."""
        try:
            for pending in root.tk.splitlist(root.tk.call("after", "info")):
                root.after_cancel(pending)
            root.destroy()
        except Exception:
            pass

    @staticmethod
    def until(root, done, seconds=10.0):
        import time
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            root.update()
            time.sleep(0.01)
        return done()

    def update_moving(self, repo, rel, code=0):
        """The update as the window runs it, the child committing `rel` and printing nothing."""
        def body(app, root):
            def spawn(command, cwd):
                self.commit(repo, rel, "changed\n")
                return self.SilentChild(code)
            with patch.object(launcher, "spawn", side_effect=spawn):
                app.run(["Mandy.exe", "--update", repo], "update", "the update", "Updating")
            self.assertTrue(self.until(root, lambda: app.process is None))
            return {"pending": bool(getattr(app, "restart_pending", False)),
                    "log": app.log.get("1.0", "end")}
        return self.window(repo, body)

    def test_a_silent_update_that_changed_the_launcher_restarts_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp)
            result = self.update_moving(repo, "tools/leonida_launcher.py")
        self.assertTrue(result["body"]["pending"], result["body"]["log"])
        self.assertIn("Launcher updated: restarting…", result["body"]["log"])

    def test_a_silent_update_of_the_translations_restarts_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp)
            result = self.update_moving(repo, "tools/launcher_i18n/fr.json")
        self.assertTrue(result["body"]["pending"])

    def test_an_update_of_the_runtime_alone_does_not_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp)
            result = self.update_moving(repo, "d3d12/crates/a.rs")
        self.assertFalse(result["body"]["pending"])
        self.assertNotIn("restarting", result["body"]["log"])
        self.assertNotIn("asked", result)

    def test_a_failed_build_after_git_moved_the_launcher_offers_the_restart(self):
        # Tonight's case: git moved the copy (launcher files new), then the runtime build stopped with an error.
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp)
            result = self.update_moving(repo, "tools/leonida_launcher.py", code=1)
            self.assertFalse(result["body"]["pending"])
            self.assertTrue(result.get("asked"))

    def test_the_corner_shows_the_new_commit_after_a_check(self):
        def body(app, root):
            self.assertTrue(self.until(root, lambda: app.rail_info.get() == "main 312d88d1d"))
            app.show_update({"kind": "current", "behind": 0})
            self.until(root, lambda: app.rail_info.get() != "main 312d88d1d", seconds=3)
            return app.rail_info.get()
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp)
            result = self.window(repo, body, versions=("main 312d88d1d", "main e1a13ab25"))
        self.assertEqual(result["body"], "main e1a13ab25")

    def test_the_corner_shows_the_new_commit_after_an_update(self):
        def body(app, root):
            self.assertTrue(self.until(root, lambda: app.rail_info.get() == "main 312d88d1d"))
            with patch.object(launcher, "spawn", return_value=self.SilentChild(0)), \
                    patch.object(app, "check_updates"):   # the update's own path, not the check's
                app.run(["Mandy.exe", "--update", repo], "update", "the update", "Updating")
                self.assertTrue(self.until(root, lambda: app.process is None))
            self.until(root, lambda: app.rail_info.get() != "main 312d88d1d", seconds=3)
            return app.rail_info.get()
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp)
            result = self.window(repo, body, versions=("main 312d88d1d", "main e1a13ab25"))
        self.assertEqual(result["body"], "main e1a13ab25")


class RepoBranchTests(unittest.TestCase):
    """The branch next to the repository: empty = main and the copy's branch left alone."""

    def test_branch_names(self):
        for name in ("", "main", "dev", "feature/new-ui", "release-1.2"):
            self.assertEqual(launcher.branch_problem(name), "", name)
        for name in ("a b", "a..b", "-x", "x/", "x.lock", "a~1", "a^", "a:b", "a?", "a*", "a[", "a\\b", "a@{1}"):
            self.assertIn("not a valid git branch name", launcher.branch_problem(name), name)

    def test_the_default_changes_nothing(self):
        self.assertIsNone(launcher.chosen_branch({}))
        self.assertIsNone(launcher.chosen_branch({"repo_branch": ""}))
        self.assertIsNone(launcher.chosen_branch({"repo_branch": "a b"}))
        self.assertEqual(launcher.source_branch({}), "main")
        self.assertEqual(launcher.stored_branch("", "main"), "")
        self.assertEqual(launcher.stored_branch("", ""), "")
        self.assertEqual(launcher.stored_branch("", "dev"), "dev")
        self.assertEqual(launcher.stored_branch("dev", "main"), "main")   # back to main: the next update moves there
        self.assertEqual(launcher.normalise({})["repo_branch"], "")
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            git = FakeGit({"rev-list": (0, "0")})
            launcher.update_status(tmp, git)
        self.assertFalse(any(call[0] in ("ls-remote", "checkout") for call in git.calls))

    def test_the_check_asks_origin_for_the_chosen_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            git = FakeGit({"rev-parse": (0, "main\n"), "ls-remote": (0, "abc\trefs/heads/dev\n")})
            status = launcher.update_status(tmp, git, branch="dev")
            self.assertEqual(status["kind"], "switch")
            self.assertIn(("ls-remote", "--heads", "origin", "dev"), git.calls)
            self.assertIn("dev", launcher.update_note(status))
            missing = launcher.update_status(tmp, FakeGit({"rev-parse": (0, "main\n"), "ls-remote": (0, "")}),
                                             branch="dev")
            self.assertEqual(missing["kind"], "error")
            self.assertIn("no branch dev", missing["detail"])

    def run_switch(self, answers):
        git = FakeGit(answers)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            os.mkdir(os.path.join(tmp, ".git"))
            code = launcher.switch_branch(tmp, "dev", git, build=lambda *a: 0, windows=False)
        return code, git.calls, out.getvalue()

    def test_a_new_branch_is_checked_out_tracking_origin(self):
        code, calls, _ = self.run_switch({"status": (0, ""), "rev-parse": (1, ""), "diff": (0, "")})
        self.assertEqual(code, 0)
        self.assertIn(("fetch", "origin", "dev"), calls)
        self.assertIn(("checkout", "-b", "dev", "--track", "origin/dev"), calls)

    def test_an_existing_branch_is_fast_forwarded(self):
        code, calls, _ = self.run_switch({"status": (0, ""), "rev-parse": (0, "abc"), "diff": (0, "")})
        self.assertEqual(code, 0)
        self.assertIn(("checkout", "dev"), calls)
        self.assertIn(("pull", "--ff-only", "origin", "dev"), calls)

    def test_local_changes_stop_the_switch(self):
        code, calls, out = self.run_switch({"status": (0, " M tools/x.py\n")})
        self.assertEqual(code, 1)
        self.assertIn("local changes", out)
        self.assertFalse(any(call[0] in ("checkout", "pull", "fetch") for call in calls))

    def test_the_archive_follows_the_branch(self):
        self.assertEqual(launcher.archive_url(launcher.DEFAULT_REPO, "dev"),
                         "https://git.leonida.now/leonida/mandy/archive/dev.zip")
        self.assertEqual(launcher.archive_url("https://github.com/ProjectLeonida/mandy", "dev"),
                         "https://github.com/ProjectLeonida/mandy/archive/refs/heads/dev.zip")
        # An unknown host: its archive address only when it answers Gitea's or Forgejo's API.
        self.assertEqual(launcher.archive_url("https://git.example.org/t/mandy", "main"), "")
        self.assertEqual(launcher.archive_url("https://git.example.org/t/mandy", "main", probe=lambda h: True),
                         "https://git.example.org/t/mandy/archive/main.zip")
        self.assertEqual(launcher.archive_url("https://git.example.org/t/mandy", "main", probe=lambda h: False), "")
        self.assertEqual(launcher.archive_url("https://gitlab.com/t/mandy", "dev"),
                         "https://gitlab.com/t/mandy/-/archive/dev/mandy-dev.zip")
        self.assertEqual(launcher.clone_command("git", "F", "U", "dev"), ["git", "clone", "--branch", "dev", "U", "F"])


class SourceGoneTests(unittest.TestCase):
    """An update source that is gone (taken down, deleted, made private) is told calmly, apart from network trouble,
    and is not retried in a loop."""

    GONE = (
        "remote: Repository unavailable due to DMCA takedown.\nfatal: unable to access 'https://x/y/': "
        "The requested URL returned error: 403",
        "remote: Repository not found.\nfatal: repository 'https://x/y/' not found",
        "fatal: unable to access 'https://x/y/': The requested URL returned error: 404",
        "fatal: unable to access 'https://x/y/': The requested URL returned error: 451",
        "fatal: 'origin' does not appear to be a git repository",
        "This content was removed after a DMCA notice",
    )
    NETWORK = (
        "fatal: unable to access 'https://x/y/': Could not resolve host: x",
        "fatal: unable to access 'https://x/y/': Failed to connect to x port 443: Connection refused",
        "ssh: connect to host x port 22: Network is unreachable",
    )
    BUSY = (
        "fatal: expected flush after ref listing",
        "error: RPC failed; HTTP 502 curl 22 The requested URL returned error: 502",
        "fatal: early EOF",
        "fatal: unexpected disconnect while reading sideband packet",
        "fatal: unable to access 'https://x/y/': The requested URL returned error: 503",
        "fatal: unable to access 'https://x/y/': The requested URL returned error: 429",
        "fatal: unable to access 'https://x/y/': The requested URL returned error: 500",
        "fatal: unable to access 'https://x/y/': The requested URL returned error: 504",
        "fatal: unable to access 'https://x/y/': Connection timed out after 30000 milliseconds",
        "fatal: unable to access 'https://x/y/': Recv failure: Connection was reset",
    )

    def test_each_gone_marker_is_recognised(self):
        for text in self.GONE:
            self.assertTrue(launcher.source_gone(text), text)
            self.assertEqual(launcher.classify_failure(text)["kind"], "gone", text)

    def test_network_trouble_is_not_taken_for_a_gone_source(self):
        for text in self.NETWORK:
            self.assertFalse(launcher.source_gone(text), text)
            self.assertEqual(launcher.classify_failure(text)["kind"], "offline", text)
        self.assertEqual(launcher.classify_failure("something else broke")["kind"], "error")

    def test_a_failed_fetch_on_a_gone_source_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            status = launcher.update_status(tmp, FakeGit({"fetch": (128, self.GONE[0])}))
            offline = launcher.update_status(tmp, FakeGit({"fetch": (128, self.NETWORK[0])}))
        self.assertEqual(status["kind"], "gone")
        self.assertIn("DMCA", status["detail"])   # the raw output kept, for the log
        self.assertEqual(launcher.update_note(status), launcher.gone_text())
        self.assertEqual(offline["kind"], "offline")
        self.assertIn("No connection", launcher.update_note(offline))

    def test_a_branch_lookup_on_a_gone_source_is_gone(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            git = FakeGit({"rev-parse": (0, "main\n"), "ls-remote": (128, self.GONE[1])})
            self.assertEqual(launcher.update_status(tmp, git, branch="dev")["kind"], "gone")

    def test_the_message_names_no_replacement_address(self):
        text = launcher.gone_text()
        self.assertIn("Settings > Mandy repository", text)
        self.assertNotIn("http", text)
        self.assertNotIn("github", text.lower())

    def test_a_busy_server_is_never_taken_for_a_gone_source(self):
        for text in self.BUSY:
            self.assertFalse(launcher.source_gone(text), text)
            self.assertTrue(launcher.server_busy(text), text)
            self.assertEqual(launcher.classify_failure(text)["kind"], "busy", text)
            self.assertFalse(launcher.network_trouble(text), text)
        for text in self.GONE:
            self.assertFalse(launcher.server_busy(text), text)
        note = launcher.update_note({"kind": "busy", "behind": 0})
        self.assertIn("busy", note)
        self.assertIn("playable", note)
        self.assertNotIn("Settings", note)

    def test_busy_http_codes_and_timeouts(self):
        import urllib.error
        for code in (429, 500, 502, 503, 504):
            exc = urllib.error.HTTPError("u", code, "x", {}, None)
            self.assertEqual(launcher.download_failure(exc), "busy", code)
            self.assertIn("busy", launcher.download_error_text(exc))
        self.assertEqual(launcher.download_failure(TimeoutError("slow")), "busy")
        self.assertEqual(launcher.download_failure(ConnectionResetError("reset")), "busy")
        self.assertEqual(launcher.download_failure(urllib.error.URLError(TimeoutError("slow"))), "busy")

    def test_a_busy_server_is_asked_again_at_the_next_start(self):
        busy = {"kind": "busy", "behind": 0}
        self.assertTrue(launcher.check_due(busy, manual=False))
        self.assertTrue(launcher.check_due(busy, manual=True))

    def test_a_timed_out_git_is_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))

            def git(repo, *args, **kw):
                if args[:1] == ("fetch",):
                    raise subprocess.TimeoutExpired("git", 1)
                return subprocess.CompletedProcess(args, 0, "origin/main" + chr(10), "")
            self.assertEqual(launcher.update_status(tmp, git)["kind"], "busy")

    def test_http_codes_of_a_gone_source(self):
        import urllib.error
        for code in (403, 404, 451):
            exc = urllib.error.HTTPError("u", code, "x", {}, None)
            self.assertEqual(launcher.download_failure(exc), "gone", code)
            self.assertIn("unavailable", launcher.download_error_text(exc))
        self.assertEqual(launcher.download_failure(urllib.error.HTTPError("u", 500, "x", {}, None)), "busy")
        self.assertEqual(launcher.download_failure(urllib.error.HTTPError("u", 418, "x", {}, None)), "error")
        no_answer = urllib.error.URLError("getaddrinfo failed")
        self.assertEqual(launcher.download_failure(no_answer), "offline")
        self.assertIn("No connection", launcher.download_error_text(no_answer))
        self.assertEqual(launcher.download_failure(OSError(self.GONE[0])), "gone")   # a failed git clone

    GIT_ERRORS = (
        # (Git's output on a failed clone, the detail the first-run window shows)
        ("Cloning into 'C:\\Users\\alice\\AppData\\Local\\Mandy\\mandy'...\n"
         "fatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': Could not resolve host: "
         "git.leonida.now\n", "Could not resolve host: git.leonida.now"),
        ("Cloning into 'mandy'...\nfatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': Failed to "
         "connect to git.leonida.now port 443 after 21038 ms: Couldn't connect to server",
         "Failed to connect to git.leonida.now port 443 after 21038 ms: Couldn't connect to server"),
        ("fatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': SSL certificate problem: unable to "
         "get local issuer certificate", "SSL certificate problem: unable to get local issuer certificate"),
        ("Cloning into 'mandy'...\r\nfatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': "
         "Connection timed out after 300000 milliseconds\r\n", "Connection timed out after 300000 milliseconds"),
        ("Cloning into 'mandy'...\nremote: Enumerating objects: 9, done.\nerror: RPC failed; curl 92 HTTP/2 stream "
         "5 was not closed cleanly: CANCEL (err 8)\nerror: 1234 bytes of body are still expected\nfetch-pack: "
         "unexpected disconnect while reading sideband packet\nfatal: early EOF\nhint: try again\n", "early EOF"),
    )

    def test_git_error_detail_is_the_last_meaningful_line(self):
        for output, detail in self.GIT_ERRORS:
            self.assertEqual(launcher.git_error_detail(output, home=""), detail, output)
        self.assertEqual(launcher.git_error_detail("", home=""), "")
        self.assertEqual(launcher.git_error_detail("Cloning into 'x'...\nhint: nothing\n", home=""), "")

    def test_git_error_detail_hides_the_user_and_credentials(self):
        home = "C:\\Users\\alice"
        out = ("fatal: could not create work tree dir 'C:\\Users\\alice\\AppData\\Local\\Mandy\\mandy': "
               "Permission denied")
        detail = launcher.git_error_detail(out, home=home)
        self.assertNotIn("alice", detail)
        self.assertIn("~\\AppData", detail)
        other = launcher.git_error_detail("fatal: destination path 'C:/Users/bob/mandy' already exists", home=home)
        self.assertNotIn("bob", other)
        self.assertIn("C:/Users/…", other)
        creds = ("fatal: unable to access 'https://bob:hunter2@git.leonida.now/leonida/mandy.git/': The requested "
                 "URL returned error: 401 at https://bob:hunter2@git.leonida.now/leonida/mandy.git")
        detail = launcher.git_error_detail(creds, home=home)
        self.assertNotIn("hunter2", detail)
        self.assertNotIn("bob", detail)
        self.assertIn("https://git.leonida.now/", detail)
        token = launcher.git_error_detail("fatal: Authentication failed for 'https://ghp_abc123@x.org/r.git/'", "")
        self.assertNotIn("ghp_abc123", token)

    def test_git_error_detail_is_short(self):
        detail = launcher.git_error_detail("fatal: " + "x" * 500, home="")
        self.assertLessEqual(len(detail), launcher.GIT_DETAIL_MAX)
        self.assertTrue(detail.endswith("…"))

    def test_first_run_error_keeps_its_category_and_adds_what_git_said(self):
        exc = launcher.GitCloneFailed(self.GIT_ERRORS[0][0])
        text = launcher.download_error_text(exc)
        lines = text.splitlines()
        self.assertIn("No connection", lines[0])
        self.assertEqual(lines[1], "Git said: Could not resolve host: git.leonida.now")
        self.assertIn("DNS", lines[2])
        self.assertIn("VPN", lines[2])
        self.assertNotIn("alice", text)
        busy = launcher.download_error_text(launcher.GitCloneFailed(self.GIT_ERRORS[3][0])).splitlines()
        self.assertIn("busy", busy[0])
        self.assertEqual(busy[1], "Git said: Connection timed out after 300000 milliseconds")
        self.assertEqual(len(busy), 2)   # no hint: only a name that does not resolve has one
        other = launcher.download_error_text(launcher.GitCloneFailed("fatal: something new")).splitlines()
        self.assertEqual(other, ["The download failed.", "Git said: something new"])
        # Not a git clone (the zip): the error itself, as before, without "Git said".
        self.assertNotIn("Git said", launcher.download_error_text(OSError("disk full")))

    def test_git_error_hint_only_for_a_name_that_does_not_resolve(self):
        self.assertIn("DNS", launcher.git_error_hint("Could not resolve host: git.leonida.now"))
        self.assertEqual(launcher.git_error_hint("Failed to connect to git.leonida.now port 443"), "")
        self.assertEqual(launcher.git_error_hint(""), "")

    SCHANNEL_ERRORS = (
        "fatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': schannel: next "
        "InitializeSecurityContext failed: SEC_E_INVALID_TOKEN (0x80090308) - The token supplied to the function is "
        "invalid",
        "fatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': schannel: failed to receive handshake, "
        "SSL/TLS connection failed",
        "fatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': schannel: next "
        "InitializeSecurityContext failed: SEC_E_ILLEGAL_MESSAGE (0x80090326) - This error usually occurs when a fatal "
        "SSL/TLS alert is received (e.g. handshake failed).",
    )
    REVOCATION_ERRORS = (
        "fatal: unable to access 'https://git.leonida.now/leonida/mandy.git/': schannel: next "
        "InitializeSecurityContext failed: Unknown error (0x80092012) - The revocation function was unable to check "
        "revocation for the certificate.",
        "fatal: unable to access 'https://git.leonida.now/x.git/': schannel: next InitializeSecurityContext failed: "
        "CRYPT_E_NO_REVOCATION_CHECK (0x80092012) - The revocation function was unable to check revocation for the "
        "certificate.",
    )

    def test_tls_retry_option_by_error(self):
        for text in self.SCHANNEL_ERRORS:
            self.assertEqual(launcher.tls_retry_option(text), "http.sslBackend=openssl", text)
        for text in self.REVOCATION_ERRORS:
            self.assertEqual(launcher.tls_retry_option(text), "http.schannelCheckRevoke=false", text)
        for text in ("fatal: unable to access 'https://x/': SSL certificate problem: unable to get local issuer "
                     "certificate", "fatal: unable to access 'https://x/': Could not resolve host: x",
                     "fatal: early EOF", ""):
            self.assertIsNone(launcher.tls_retry_option(text), text)

    @staticmethod
    def _runner(results):
        calls = []

        def run(args):
            calls.append(tuple(args))
            code, err = results[len(calls) - 1]
            return subprocess.CompletedProcess(args, code, "", err)
        return run, calls

    def test_tls_retry_adds_the_option_once(self):
        for text, option in ((self.SCHANNEL_ERRORS[0], "http.sslBackend=openssl"),
                             (self.REVOCATION_ERRORS[0], "http.schannelCheckRevoke=false")):
            run, calls = self._runner([(128, text), (0, "")])
            logged = []
            done = launcher.tls_retry(run, ("clone", "--branch", "main", "u", "f"), log=logged.append)
            self.assertEqual(done.returncode, 0)
            self.assertEqual(calls, [("clone", "--branch", "main", "u", "f"),
                                     ("-c", option, "clone", "--branch", "main", "u", "f")])
            self.assertEqual(logged, [launcher.TLS_RETRY_NOTES[option]])
        self.assertEqual(launcher.TLS_RETRY_NOTES["http.sslBackend=openssl"],
                         "Windows TLS (schannel) refused the connection: retried with Git's own TLS (OpenSSL)")
        # The retry fails on schannel too: not a third try, and the hint is said.
        run, calls = self._runner([(128, self.SCHANNEL_ERRORS[0]), (128, self.SCHANNEL_ERRORS[1]), (0, "")])
        logged = []
        done = launcher.tls_retry(run, ("fetch",), log=logged.append)
        self.assertEqual(done.returncode, 128)
        self.assertEqual(len(calls), 2)
        self.assertEqual(sum(1 for c in calls for a in c if a == "-c"), 1)
        self.assertIn("antivirus", logged[-1])
        # Success first time, or another error: no retry.
        for results in ([(0, "")], [(128, "fatal: Could not resolve host: x")]):
            run, calls = self._runner(results)
            launcher.tls_retry(run, ("fetch",), log=self.fail)
            self.assertEqual(len(calls), 1)

    def test_tls_retry_never_touches_the_global_config(self):
        seen = []

        def git(repo, *args, **kw):
            seen.append(args)
            failed = "-c" not in args
            return subprocess.CompletedProcess(args, 1 if failed else 0, "", self.SCHANNEL_ERRORS[0] if failed else "")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            done = launcher.git_network(git, "repo", "pull", "--ff-only", timeout=5)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(seen, [("pull", "--ff-only"), ("-c", "http.sslBackend=openssl", "pull", "--ff-only")])
        self.assertIn("retried with Git's own TLS", out.getvalue())
        for args in seen:
            self.assertNotIn("config", args)
            self.assertNotIn("--global", args)
        source = Path(launcher.__file__).read_text(encoding="utf-8")
        self.assertNotIn('"config", "--global"', source)

    def test_update_retries_a_schannel_pull(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            pulls = []

            def git(repo, *args, **kw):
                if "pull" in args:
                    pulls.append(args)
                    if "-c" not in args:
                        return subprocess.CompletedProcess(args, 1, "", self.SCHANNEL_ERRORS[0])
                if args[:1] == ("rev-list",) and "--count" in args:
                    return subprocess.CompletedProcess(args, 0, "1\n", "")
                if args[:1] == ("merge-base",):
                    return subprocess.CompletedProcess(args, 0, "", "")
                return subprocess.CompletedProcess(args, 0, "", "")
            with contextlib.redirect_stdout(io.StringIO()):
                launcher.run_update(tmp, git, build=lambda *a, **k: 0, windows=False)
            self.assertEqual(pulls, [("pull", "--ff-only"), ("-c", "http.sslBackend=openssl", "pull", "--ff-only")])

    def test_schannel_hint_after_the_retry(self):
        text = launcher.download_error_text(launcher.GitCloneFailed(self.SCHANNEL_ERRORS[0]))
        lines = text.splitlines()
        self.assertTrue(lines[1].startswith("Git said: schannel:"), lines)
        self.assertLessEqual(len(lines[1]), len("Git said: ") + launcher.GIT_DETAIL_MAX)
        self.assertIn("antivirus", lines[2])
        self.assertIn("antivirus", launcher.git_error_hint(self.REVOCATION_ERRORS[1]))

    def test_update_says_the_source_is_gone_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = launcher.run_update(tmp, git=FakeGit({"fetch": (128, self.GONE[0])}), build=lambda *a: 0)
        self.assertEqual(code, 1)
        self.assertIn("update source is unavailable", out.getvalue())

    def test_the_check_does_not_retry_a_gone_source_by_itself(self):
        gone = {"kind": "gone", "behind": 0}
        self.assertFalse(launcher.check_due(gone, manual=False))     # at start, after an update: skipped
        self.assertTrue(launcher.check_due(gone, manual=True))       # Check now asks again
        self.assertTrue(launcher.check_due({"kind": "offline"}, manual=False))
        self.assertTrue(launcher.check_due(None, manual=False))
        source = Path(launcher.__file__).read_text(encoding="utf-8")
        self.assertIn("if not check_due(self.update_seen, manual):", source)
        self.assertIn("self.check_updates(fetch=True, manual=True)", source)

class NewDefaultSourceTests(unittest.TestCase):
    """git.leonida.now is the default update source; clones still following the project's earlier GitHub homes move
    there by themselves, a player's own address never does."""

    def test_the_default_is_the_new_host(self):
        self.assertEqual(launcher.DEFAULT_REPO, "https://git.leonida.now/leonida/mandy")
        self.assertEqual(launcher.plain_repo(launcher.REPO_URL), launcher.DEFAULT_REPO)
        self.assertEqual(launcher.source_url({}), launcher.REPO_URL)
        self.assertEqual(launcher.source_branch({}), "main")
        self.assertIn("git.leonida.now/leonida/mandy", launcher.about_source_line({}) if hasattr(
            launcher, "about_source_line") else launcher.DEFAULT_REPO)

    def test_old_defaults_count_as_not_set(self):
        for old in ("https://github.com/ProjectLeonida/mandy", "https://github.com/ProjectLeonida/mandy.git",
                    "https://github.com/OreoFR/leonida", "https://github.com/OreoFR/leonida.git/"):
            self.assertTrue(launcher.is_old_default(old), old)
            self.assertTrue(launcher.is_default_repo(old), old)
            self.assertEqual(launcher.source_url({"repo_url": old}), launcher.REPO_URL)
        self.assertFalse(launcher.is_old_default("https://codeberg.org/team/mandy"))

    def _git(self, origin):
        calls = []

        def git(repo, *args, **kw):
            calls.append(args)
            if args[:2] == ("remote", "get-url"):
                return subprocess.CompletedProcess(args, 0, origin + chr(10), "")
            return subprocess.CompletedProcess(args, 0, "", "")
        return git, calls

    def test_migration_from_each_old_github_home(self):
        for old in ("https://github.com/ProjectLeonida/mandy.git", "https://github.com/OreoFR/leonida.git",
                    "https://github.com/ProjectLeonida/mandy"):
            with tempfile.TemporaryDirectory() as tmp:
                os.mkdir(os.path.join(tmp, ".git"))
                git, calls = self._git(old)
                self.assertEqual(launcher.migrate_origin(tmp, "", git), launcher.MOVED_LINE, old)
                self.assertIn(("remote", "set-url", "origin", launcher.REPO_URL), calls)
                for call in calls:
                    self.assertNotIn("push", call)
                # A setting still holding the old default is not an address of the player's own.
                git, calls = self._git(old)
                self.assertEqual(launcher.migrate_origin(tmp, old, git), launcher.MOVED_LINE)

    def test_a_custom_address_is_never_touched(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            git, calls = self._git("https://github.com/ProjectLeonida/mandy.git")
            self.assertEqual(launcher.migrate_origin(tmp, "https://codeberg.org/team/mandy", git), "")
            self.assertEqual(calls, [])
            git, calls = self._git("https://codeberg.org/team/mandy.git")   # origin already elsewhere
            self.assertEqual(launcher.migrate_origin(tmp, "", git), "")
            self.assertEqual(calls, [("remote", "get-url", "origin")])
            git, calls = self._git("https://git.leonida.now/leonida/mandy.git")   # already moved
            self.assertEqual(launcher.migrate_origin(tmp, "", git), "")
        with tempfile.TemporaryDirectory() as tmp:   # a zip copy: nothing to move
            git, calls = self._git("https://github.com/ProjectLeonida/mandy.git")
            self.assertEqual(launcher.migrate_origin(tmp, "", git), "")
            self.assertEqual(calls, [])

    def test_the_update_moves_the_source_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, ".git"))
            calls = []

            def git(repo, *args, **kw):
                calls.append(args)
                if args[:2] == ("remote", "get-url"):
                    return subprocess.CompletedProcess(args, 0, "https://github.com/ProjectLeonida/mandy.git" + chr(10), "")
                if args[:1] == ("fetch",):   # the new host busy: the move is kept, the update says so
                    return subprocess.CompletedProcess(args, 128, "", "fatal: expected flush after ref listing")
                return subprocess.CompletedProcess(args, 0, "origin/main" + chr(10), "")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = launcher.run_update(tmp, git, build=lambda *a: 0, url=None)
            self.assertNotEqual(code, 0)
            self.assertIn(("remote", "set-url", "origin", launcher.REPO_URL), calls)
            self.assertIn(launcher.MOVED_LINE, out.getvalue())
            self.assertIn("busy", out.getvalue())
            self.assertNotIn("unavailable", out.getvalue())

    def test_reset_to_default_gives_the_new_host_and_main(self):
        self.assertFalse(launcher.origin_change_due("", launcher.DEFAULT_REPO))
        self.assertTrue(launcher.origin_change_due("https://codeberg.org/team/mandy", launcher.DEFAULT_REPO))
        self.assertEqual(launcher.stored_branch("", "main"), "")


class AutoPresetTests(unittest.TestCase):
    """The Auto preset (LAUNCHER-AUTO-DETECT): the tier of the card's memory and the PC's RAM, and the first start."""

    G = 1 << 30

    def pick(self, vram_gb, ram_gb=32, name="NVIDIA GeForce RTX 4070"):
        return launcher.auto_pick(int(vram_gb * self.G), int(ram_gb * self.G) if ram_gb else None, name)

    def test_tier_edges(self):
        for vram, tier in ((4, 0), (5.49, 0), (5.5, 1), (8, 1), (8.99, 1), (9, 2), (12, 2), (13.99, 2), (14, 3),
                           (16, 3), (19.99, 3), (20, 4), (24, 4), (32, 4)):
            self.assertEqual(self.pick(vram, ram_gb=64)["tier"], tier, vram)
        self.assertEqual(launcher.auto_tier(0), 1)   # memory unknown: the tier measured on the most PCs

    def test_picks_by_tier_on_an_rtx_40(self):
        p = self.pick(4, name="NVIDIA GeForce RTX 4050 Laptop GPU")
        self.assertEqual((p["series_s"], p["dlss"], p["dlss_mode"], p["no_frame_gen"]), (True, True, "ultra", True))
        for vram, mode in ((5.5, "performance"), (8, "performance"), (9, "quality"), (12, "quality")):
            p = self.pick(vram)
            self.assertEqual((p["series_s"], p["dlss"], p["dlss_mode"], p["resolution"], p["no_frame_gen"]),
                             (True, True, mode, "", False), vram)
        # Series S 960x540 DLSS Performance and 1280x720 DLSS Quality are -SeriesS -Dlss <mode>, nothing new.
        self.assertEqual(launcher.switch_args(launcher.apply_auto(settings(), self.pick(8), windows=True))[:3],
                         ["-SeriesS", "-Dlss", "performance"])
        self.assertEqual(launcher.switch_args(launcher.apply_auto(settings(), self.pick(12), windows=True))[:3],
                         ["-SeriesS", "-Dlss", "quality"])
        p = self.pick(16, name="NVIDIA GeForce RTX 4060 Ti")
        self.assertEqual((p["series_s"], p["dlss_mode"], p["no_frame_gen"]), (False, "", False))
        p = self.pick(24, name="NVIDIA GeForce RTX 4090")
        self.assertEqual((p["series_s"], p["dlss_mode"], p["no_frame_gen"]), (False, "quality", False))
        self.assertEqual(p["frame_gen"], 0)   # Auto: the script's own 2x rule decides

    def test_16_gb_of_ram_caps_at_series_s(self):
        for ram in (8, 15.8, 16, 16.4):
            p = self.pick(24, ram_gb=ram, name="NVIDIA GeForce RTX 4090")
            self.assertEqual((p["tier"], p["memory_tier"], p["cap"], p["series_s"], p["dlss_mode"]),
                             (1, 4, "ram", True, "performance"), ram)
        p = self.pick(24, ram_gb=31.8, name="NVIDIA GeForce RTX 4090")
        self.assertEqual((p["tier"], p["cap"], p["series_s"]), (4, "", False))
        # RAM unknown: no cap; the cap never raises a tier.
        self.assertEqual(self.pick(16, ram_gb=None)["tier"], 3)
        self.assertEqual(self.pick(4, ram_gb=8)["tier"], 0)

    def test_laptop_cards_stay_on_series_s(self):
        p = self.pick(16, ram_gb=64, name="NVIDIA GeForce RTX 4090 Laptop GPU")
        self.assertEqual((p["tier"], p["cap"], p["series_s"], p["dlss_mode"]), (2, "laptop", True, "quality"))
        p = self.pick(8, ram_gb=64, name="NVIDIA GeForce RTX 4070 Laptop GPU")   # under the cap: its own tier
        self.assertEqual((p["tier"], p["cap"], p["dlss_mode"]), (1, "", "performance"))
        p = self.pick(16, ram_gb=16, name="NVIDIA GeForce RTX 4090 Laptop GPU")   # the RAM cap goes lower
        self.assertEqual((p["tier"], p["cap"]), (1, "ram"))

    def test_amd_and_intel_get_no_dlss_and_no_frame_generation(self):
        for name in ("AMD Radeon RX 6800", "Intel(R) Arc(TM) A770 Graphics", "NVIDIA GeForce GTX 1660 SUPER"):
            for vram in (4, 8, 16, 24):
                p = self.pick(vram, name=name)
                self.assertFalse(p["dlss"], name)
                self.assertEqual(p["dlss_mode"], "", name)
                self.assertTrue(p["no_frame_gen"], name)
                self.assertFalse(p["fsr_frame_gen"], name)
            self.assertEqual(self.pick(4, name=name)["resolution"], "540")   # tier 0 without DLSS
            self.assertEqual(self.pick(16, name=name)["series_s"], False)    # RX 6800 16 GB: Series X, measured

    def test_rtx_20_30_keep_their_tier_without_dlss_frame_generation(self):
        p = self.pick(24, ram_gb=64, name="NVIDIA GeForce RTX 3090")
        self.assertEqual((p["tier"], p["series_s"], p["dlss_mode"], p["no_frame_gen"]), (4, False, "quality", True))
        p = self.pick(8, name="NVIDIA GeForce RTX 2070 SUPER")
        self.assertEqual((p["tier"], p["dlss"], p["dlss_mode"], p["no_frame_gen"]), (1, True, "performance", True))
        p = self.pick(16, name="NVIDIA GeForce RTX 3080 Ti")
        self.assertEqual((p["tier"], p["series_s"], p["no_frame_gen"]), (3, False, True))
        # An RTX the name does not date: frame generation left to the script.
        self.assertFalse(self.pick(16, name="NVIDIA RTX A4000")["no_frame_gen"])
        self.assertFalse(self.pick(8, name="NVIDIA GeForce RTX 5070")["no_frame_gen"])

    def test_unknown_card(self):
        p = launcher.auto_pick(0, None, "")
        self.assertEqual((p["tier"], p["series_s"], p["dlss"], p["no_frame_gen"]), (1, True, True, False))
        self.assertIn("card memory not read", launcher.auto_summary(p))
        # A card read without its memory: tier 1, judged by its name.
        p = launcher.auto_pick(0, 32 * self.G, "AMD Radeon RX 7900 XTX")
        self.assertEqual((p["tier"], p["dlss"]), (1, False))

    def test_auto_card_takes_the_largest_of_the_chosen(self):
        entries = card_class(("Intel(R) UHD Graphics", 1), ("NVIDIA GeForce RTX 4070 Laptop GPU", 8))
        self.assertEqual(launcher.auto_card(entries), ("NVIDIA GeForce RTX 4070 Laptop GPU", 8 * self.G))
        self.assertEqual(launcher.auto_card(entries, "UHD"), ("Intel(R) UHD Graphics", 1 * self.G))
        self.assertEqual(launcher.auto_card(entries, "#1")[0], "NVIDIA GeForce RTX 4070 Laptop GPU")
        self.assertEqual(launcher.auto_card([]), ("", 0))

    def test_summary_and_apply(self):
        p = self.pick(8, ram_gb=32)
        self.assertEqual(launcher.auto_summary(p),
                         "Series S 960x540, DLSS Performance, frame generation Auto (8 GB card, 32 GB of RAM)")
        self.assertEqual(launcher.auto_summary(self.pick(12, ram_gb=32)),
                         "Series S 1280x720, DLSS Quality, frame generation Auto (12 GB card, 32 GB of RAM)")
        self.assertEqual(launcher.auto_summary(self.pick(16, ram_gb=32)),
                         "Series X 1440p, frame generation Auto (16 GB card, 32 GB of RAM)")
        self.assertEqual(launcher.auto_summary(self.pick(24, ram_gb=64, name="NVIDIA GeForce RTX 3090")),
                         "Series X, DLSS Quality, no frame generation (24 GB card, 64 GB of RAM)")
        self.assertEqual(launcher.auto_summary(self.pick(4, ram_gb=16, name="AMD Radeon RX 6500 XT")),
                         "Series S, no DLSS, 540 lines, no frame generation (4 GB card, 16 GB of RAM)")
        old = settings(series_s=False, dlss_mode="balanced", hardware_rt=True, log=True)
        got = launcher.apply_auto(old, self.pick(4, name="AMD Radeon RX 6500 XT"), windows=True)
        self.assertEqual(launcher.switch_args(got)[:3], ["-SeriesS", "-NoDlss", "-NoFrameGen"])
        self.assertIn("-Resolution", launcher.switch_args(got))
        self.assertTrue(got["hardware_rt"] and got["log"])            # what Auto does not pick stays
        self.assertEqual(got["game_dir"], "D:/Games/TheGame")
        x = launcher.apply_auto(settings(series_s=True), self.pick(16), windows=True)
        self.assertNotIn("-SeriesX", launcher.switch_args(x))          # Windows: Series X is the script's default
        self.assertNotIn("-SeriesS", launcher.switch_args(x))
        self.assertTrue(launcher.apply_auto(settings(), self.pick(16), windows=False)["series_x"])   # Linux

    def test_first_start_applies_once(self):
        entries = card_class(("NVIDIA GeForce RTX 4070 Laptop GPU", 8))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "launcher.json")
            first = launcher.load_settings(path)                        # no file yet
            self.assertFalse(first["auto_offered"])
            got, pick = launcher.auto_first_start(first, entries, 32 * self.G, path, windows=True)
            self.assertEqual(pick["tier"], 1)
            self.assertTrue(got["series_s"] and got["auto_offered"])
            saved = launcher.load_settings(path)
            self.assertTrue(saved["series_s"] and saved["auto_offered"])
            # The player picks Series X and saves: the next starts leave it.
            saved["series_s"] = False
            launcher.save_settings(saved, path)
            again = launcher.load_settings(path)
            got, pick = launcher.auto_first_start(again, entries, 32 * self.G, path, windows=True)
            self.assertIsNone(pick)
            self.assertFalse(got["series_s"])
            self.assertFalse(launcher.load_settings(path)["series_s"])

    def test_never_over_saved_settings(self):
        entries = card_class(("NVIDIA GeForce RTX 4090", 24))
        with tempfile.TemporaryDirectory() as tmp:
            # A file from before the Auto preset (no auto_offered): the player's own, never replaced.
            path = os.path.join(tmp, "launcher.json")
            Path(path).write_text(json.dumps({"series_s": True, "dlss_mode": "performance"}), encoding="utf-8")
            loaded = launcher.load_settings(path)
            self.assertTrue(loaded["auto_offered"])
            got, pick = launcher.auto_first_start(loaded, entries, 64 * self.G, path, windows=True)
            self.assertIsNone(pick)
            self.assertEqual((got["series_s"], got["dlss_mode"]), (True, "performance"))
            # Saved again by this launcher, it stays the player's.
            launcher.save_settings(got, path)
            self.assertTrue(launcher.load_settings(path)["auto_offered"])
            # The installed app's first start wrote only its repository: Auto still runs, the repository stays.
            fresh = os.path.join(tmp, "fresh.json")
            launcher.remember_repo(tmp, fresh)
            loaded = launcher.load_settings(fresh)
            got, pick = launcher.auto_first_start(loaded, entries, 64 * self.G, fresh, windows=True)
            self.assertEqual(pick["tier"], 4)
            self.assertEqual(launcher.load_settings(fresh)["repo_dir"], os.path.abspath(tmp))
            # Off Windows nothing is applied.
            none = os.path.join(tmp, "linux.json")
            got, pick = launcher.auto_first_start(launcher.load_settings(none), entries, None, none, windows=False)
            self.assertIsNone(pick)
            self.assertFalse(os.path.exists(none))


class BranchMenuTests(unittest.TestCase):
    """The status corner's main/beta menu: two copies side by side, main's never touched by beta."""

    HOME = os.path.abspath(os.path.join("C:\\", "Mandy", "repo"))

    def test_menu_shows_main_beta_and_a_custom_branch(self):
        self.assertEqual(launcher.branch_menu(settings(), "main"), ("main", ["main", "beta"]))
        self.assertEqual(launcher.branch_menu(settings(), "beta"), ("beta", ["main", "beta"]))
        custom = settings(repo_url="https://example.org/me/mandy", repo_branch="feature/x")
        self.assertEqual(launcher.branch_menu(custom, "main"), ("feature/x", ["main", "beta", "feature/x"]))
        self.assertEqual(launcher.branch_menu(custom, "beta"), ("beta", ["main", "beta", "feature/x"]))
        self.assertEqual(launcher.branch_menu(settings(repo_branch="main"), "main"), ("main", ["main", "beta"]))

    def test_popup_rows_mark_the_one_in_use_and_explain_beta(self):
        rows = launcher.branch_menu_rows(settings(), "main")
        self.assertEqual([(r["value"], r["active"], r["beta"]) for r in rows],
                         [("main", True, False), ("beta", False, True)])
        self.assertEqual([r["help"] for r in rows], ["", "changes under test"])
        on_beta = launcher.branch_menu_rows(settings(repo_branch="feature/x"), "beta")
        self.assertEqual([(r["value"], r["active"]) for r in on_beta],
                         [("main", False), ("beta", True), ("feature/x", False)])

    def test_popup_keyboard_wraps(self):
        self.assertEqual(launcher.menu_step(-1, 1, 2), 0)
        self.assertEqual(launcher.menu_step(-1, -1, 2), 1)
        self.assertEqual(launcher.menu_step(1, 1, 2), 0)
        self.assertEqual(launcher.menu_step(0, -1, 3), 2)
        self.assertEqual(launcher.menu_step(0, 1, 0), -1)

    def test_plan_asks_only_for_beta(self):
        first = launcher.branch_menu_plan(settings(), "main", "beta", beta_present=False)
        self.assertEqual((first["action"], first["confirm"], first["changes"], first["then"]),
                         ("clone", True, {}, "clone"))
        again = launcher.branch_menu_plan(settings(), "main", "beta", beta_present=True)
        self.assertEqual((again["action"], again["confirm"], again["changes"], again["then"]),
                         ("beta", True, {"channel": "beta"}, "restart"))
        back = launcher.branch_menu_plan(settings(), "beta", "main", beta_present=True)
        self.assertEqual((back["action"], back["confirm"], back["changes"], back["then"]),
                         ("main", False, {"channel": "main"}, "restart"))
        for same in (("main", "main"), ("beta", "beta")):
            self.assertEqual(launcher.branch_menu_plan(settings(), *same, beta_present=True)["action"], "none")
        self.assertEqual(launcher.branch_menu_plan(settings(), "main", "nope", True)["action"], "none")

    def test_plan_with_a_custom_branch(self):
        custom = settings(repo_branch="feature/x")
        to_main = launcher.branch_menu_plan(custom, "main", "main", beta_present=True)
        self.assertEqual((to_main["action"], to_main["then"], to_main["confirm"]), ("main_update", "update", False))
        self.assertEqual(to_main["changes"], {"channel": "main", "repo_branch": "main"})
        from_beta = launcher.branch_menu_plan(custom, "beta", "main", beta_present=True)
        self.assertEqual(from_beta["then"], "restart")
        own = launcher.branch_menu_plan(custom, "beta", "feature/x", beta_present=True)
        # The custom branch picked from beta: the restarted main copy is moved to it (start_update_due).
        self.assertEqual((own["action"], own["changes"]),
                         ("main", {"channel": "main", "update_on_start": "feature/x"}))

    def test_choosing_runs_the_existing_update_path(self):
        calls = []
        write = lambda changes: calls.append(("write", changes))   # noqa: E731
        update, restart, clone = (lambda n=n: calls.append(n) for n in ("update", "restart", "clone"))
        plan = launcher.branch_menu_plan(settings(repo_branch="feature/x"), "main", "main", True)
        self.assertEqual(launcher.apply_branch_plan(plan, write, update, restart, clone), "update")
        self.assertEqual(calls, [("write", {"channel": "main", "repo_branch": "main"}), "update"])
        calls.clear()
        launcher.apply_branch_plan(launcher.branch_menu_plan(settings(), "main", "beta", False), write, update,
                                   restart, clone)
        self.assertEqual(calls, ["clone"])   # the channel is written only once the download succeeded
        calls.clear()
        launcher.apply_branch_plan(launcher.branch_menu_plan(settings(), "main", "beta", True), write, update,
                                   restart, clone)
        self.assertEqual(calls, [("write", {"channel": "beta"}), "restart"])

    def test_settings_written_are_the_ones_settings_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "launcher.json")
            saved = launcher.load_settings(path)
            saved.update(launcher.branch_menu_plan(settings(repo_branch="feature/x"), "main", "main", True)["changes"])
            launcher.save_settings(saved, path)
            loaded = launcher.load_settings(path)
            self.assertEqual((loaded["channel"], loaded["repo_branch"]), ("main", "main"))
            self.assertEqual(launcher.chosen_branch(loaded), "main")
        self.assertEqual(launcher.normalise({"channel": "nightly"})["channel"], "")

    def test_beta_has_its_own_folder_and_main_is_untouched(self):
        home = self.HOME
        beta = home + "-beta"
        self.assertEqual(launcher.beta_folder(settings(), home), beta)
        self.assertEqual(launcher.beta_folder(settings(beta_dir="D:\\Beta"), home), os.path.abspath("D:\\Beta"))
        there = lambda folder: launcher.same_folder(folder, beta)   # noqa: E731
        on_beta = settings(channel="beta")
        self.assertEqual(launcher.channel_repo(on_beta, home, there), beta)
        self.assertEqual(launcher.active_channel(on_beta, home, there), "beta")
        # Not downloaded (yet): the main copy stays in use.
        self.assertEqual(launcher.channel_repo(on_beta, home, lambda _f: False), home)
        # Back to main: the main copy again, and nothing names the beta folder to change.
        back = dict(on_beta, **launcher.branch_menu_plan(on_beta, "beta", "main", True)["changes"])
        self.assertEqual(launcher.channel_repo(back, home, there), home)
        self.assertEqual(launcher.followed_branch(back, "main"), None)
        self.assertEqual(launcher.followed_branch(on_beta, "beta"), "beta")
        # The launcher started from the beta folder itself (recorded as beta_dir by the download) is on beta.
        self.assertEqual(launcher.active_channel(settings(beta_dir=beta), beta, there), "beta")
        self.assertEqual(launcher.channel_repo(settings(beta_dir=beta), beta, there), beta)

    def test_first_beta_download_is_a_clone_of_beta(self):
        command = launcher.clone_command("git", "C:\\Mandy\\repo-beta", launcher.REPO_URL, launcher.BETA_BRANCH)
        self.assertEqual(command, ["git", "clone", "--branch", "beta", launcher.REPO_URL, "C:\\Mandy\\repo-beta"])
        with tempfile.TemporaryDirectory() as tmp:
            main, beta = os.path.join(tmp, "repo"), os.path.join(tmp, "repo-beta")
            os.makedirs(os.path.join(main, "d3d12"))
            os.makedirs(os.path.join(beta, "d3d12"))
            Path(main, "d3d12", "leonida-settings.txt").write_text("LEONIDA_X=1\n", encoding="utf-8")
            Path(main, "game_path.txt").write_text("D:\\Games\\GameFolder\n", encoding="utf-8")
            Path(beta, "game_path.txt").write_text("E:\\Other\n", encoding="utf-8")
            self.assertEqual(launcher.seed_beta_copy(main, beta), ["d3d12/leonida-settings.txt"])
            self.assertEqual(Path(beta, "game_path.txt").read_text(encoding="utf-8"), "E:\\Other\n")
            self.assertEqual(Path(beta, "d3d12", "leonida-settings.txt").read_text(encoding="utf-8"), "LEONIDA_X=1\n")
            self.assertEqual(Path(main, "game_path.txt").read_text(encoding="utf-8"), "D:\\Games\\GameFolder\n")

    def test_each_channel_has_its_cache_and_shares_the_saves(self):
        s = settings(data_dir="E:\\Leonida\\d3d12")
        self.assertEqual(launcher.channel_data_root(s, "main"), "E:\\Leonida\\d3d12")
        self.assertEqual(launcher.channel_data_root(s, "beta"), "E:\\Leonida\\d3d12-beta")
        self.assertEqual(launcher.beta_saves_variable(s, "main"), {})
        self.assertEqual(launcher.beta_saves_variable(s, "beta"),
                         {"LEONIDA_DATA_DIR": os.path.join("E:\\Leonida\\d3d12", "data")})
        self.assertEqual(launcher.beta_saves_variable(settings(advanced="LEONIDA_DATA_DIR=D:\\S"), "beta"), {})
        main = launcher.play_command(s, repo="R", windows=True, channel="main")
        self.assertEqual(main[6:], ["-Game", "D:/Games/TheGame", "-Data", "E:\\Leonida\\d3d12"])
        beta = launcher.play_command(s, repo="R-beta", windows=True, channel="beta")
        self.assertEqual(beta[4], "-Command")
        self.assertIn("-Data 'E:\\Leonida\\d3d12-beta'", beta[5])
        self.assertIn("LEONIDA_DATA_DIR='" + os.path.join("E:\\Leonida\\d3d12", "data") + "'", beta[5])
        with patch.object(launcher, "CHANNEL", "beta"):
            self.assertEqual(launcher.runtime_dir(s, "LEONIDA_CACHE_DIR", windows=True),
                             os.path.join("E:\\Leonida\\d3d12-beta", "cache-2"))
            self.assertEqual(launcher.runtime_dir(s, "LEONIDA_DATA_DIR", windows=True),
                             os.path.join("E:\\Leonida\\d3d12", "data"))

    def test_copy_info_names_branch_commit_and_beta_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.beta_built_line(tmp), "")
            Path(tmp, "BETA.md").write_text("# Beta\n\n**Built on 2026-12-04 03:00 UTC from main at 528614662.**\n",
                                            encoding="utf-8")
            built = launcher.beta_built_line(tmp)
        self.assertEqual(built, "Built on 2026-12-04 03:00 UTC from main at 528614662.")
        lines = launcher.channel_lines("beta", "beta", built)
        self.assertEqual(lines, ["Branch: beta", "Channel: beta", "Beta: " + built])
        self.assertEqual(launcher.channel_lines("main", "main"), ["Branch: main"])
        text = launcher.info_text(settings(), "abc1234 2026-12-04", [], "3.12", "8.6", "Windows 11",
                                  channel=lines)
        self.assertIn("Mandy: abc1234 2026-12-04\nBranch: beta\nChannel: beta\nBeta: Built on", text)
        report = launcher._bug_report_module().build_report("abc1234 2026-12-04", "Windows 11", "Series X", [], {},
                                                            None, None, branch="beta", beta=built)
        self.assertIn("Version: abc1234 2026-12-04\nBranch: beta\nChannel: beta\nBeta: Built on 2026-12-04", report)
        plain = launcher._bug_report_module().build_report("abc1234", "Windows 11", "Series X", [], {}, None, None,
                                                           branch="main")
        self.assertIn("Branch: main\n", plain)
        self.assertNotIn("Channel:", plain)

    def test_head_branch(self):
        class Git:
            def __init__(self, out):
                self.out = out

            def __call__(self, repo, *args, **kw):
                return subprocess.CompletedProcess(args, 0, self.out + "\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.head_branch(tmp, Git("main")), "")   # not a clone
            os.makedirs(os.path.join(tmp, ".git"))
            self.assertEqual(launcher.head_branch(tmp, Git("beta")), "beta")
            self.assertEqual(launcher.head_branch(tmp, Git("HEAD")), "")


class AutoUpdateCheckTests(unittest.TestCase):
    """The window's automatic update checks (auto_check_due) on a fake clock: every 30 minutes, on focus after
    10 minutes, 2 hours after a failure, never while a game runs or against a gone source, off with check_updates."""
    T0 = 1_000_000.0
    CURRENT = {"kind": "current", "behind": 0}

    def due(self, minutes, seen=None, **kw):
        kw.setdefault("running", False)
        kw.setdefault("checking", False)
        return launcher.auto_check_due(self.T0 + minutes * 60, self.T0, self.CURRENT if seen is None else seen, **kw)

    def test_every_30_minutes_while_open(self):
        self.assertFalse(self.due(29))
        self.assertTrue(self.due(30))
        self.assertTrue(self.due(31))

    def test_focus_back_after_10_minutes(self):
        self.assertFalse(self.due(9, focus=True))
        self.assertTrue(self.due(10, focus=True))
        self.assertFalse(self.due(10))   # the timer alone still waits for 30 minutes

    def test_never_while_a_game_or_a_check_runs(self):
        self.assertFalse(self.due(60, running=True))
        self.assertFalse(self.due(60, running=True, focus=True))
        self.assertFalse(self.due(60, checking=True))

    def test_backs_off_to_2_hours_after_a_failure(self):
        for kind in ("offline", "busy", "error"):
            failed = {"kind": kind, "behind": 0, "detail": "x"}
            self.assertFalse(self.due(30, failed), kind)
            self.assertFalse(self.due(119, failed, focus=True), kind)
            self.assertTrue(self.due(120, failed), kind)
        # Back to every 30 minutes once a check answers again.
        self.assertTrue(self.due(30, {"kind": "behind", "behind": 2}))

    def test_a_gone_source_is_never_asked_again_by_itself(self):
        gone = {"kind": "gone", "behind": 0}
        self.assertFalse(self.due(24 * 60, gone))
        self.assertFalse(self.due(24 * 60, gone, focus=True))

    def test_the_setting_turns_it_off(self):
        self.assertFalse(self.due(24 * 60, enabled=False))
        self.assertFalse(self.due(24 * 60, enabled=False, focus=True))

    def test_not_checked_yet(self):
        self.assertTrue(launcher.auto_check_due(self.T0, None, None, running=False, checking=False))

    def test_the_window_runs_it_and_never_updates_by_itself(self):
        source = Path(launcher.__file__).read_text(encoding="utf-8")
        body = source[source.index("        def auto_check(self, focus=False):"):]
        body = body[:body.index("        def open_repo_setting(self):")]
        self.assertIn("auto_check_due(time.time(), self.last_check, self.update_seen, self.process is not None,", body)
        self.assertIn("self.check_updates(fetch=True)", body)
        self.assertNotIn("self.update()", body)
        self.assertIn("self.root.after(AUTO_CHECK_TICK_MS, self.auto_check_tick)", source)
        self.assertIn('root.bind("<FocusIn>", lambda _e: self.auto_check(focus=True), add="+")', source)


@unittest.skipIf(shutil.which("git") is None, "git is not installed")
class BetaCopyUpdateTests(unittest.TestCase):
    """The beta copy (git clone --branch beta, as clone_beta makes it) against a real origin whose beta moves ahead:
    the check sees the new commits of origin/beta, Update Mandy moves the beta copy, and a rewritten beta is reached
    through the backup branch (move_to_server_history)."""
    run_git = staticmethod(ZipToCloneTests.run_git)
    write = staticmethod(ZipToCloneTests.write)

    def origin(self, tmp):
        work = os.path.join(tmp, "work")
        os.mkdir(work)
        self.run_git(work, "init", "-q")
        self.run_git(work, "symbolic-ref", "HEAD", "refs/heads/main")
        self.write(work, {"a.txt": "main\n"})
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", "main one")
        self.run_git(work, "checkout", "-q", "-b", "beta")
        self.write(work, {"b.txt": "beta one\n"})
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", "beta one")
        bare = os.path.join(tmp, "origin.git")
        subprocess.run(["git", "clone", "-q", "--bare", work, bare], capture_output=True, check=True)
        beta = os.path.join(tmp, "repo-beta")
        clone = launcher.clone_command("git", beta, bare, launcher.BETA_BRANCH)
        subprocess.run(clone, capture_output=True, check=True)
        return work, bare, beta

    def push_beta(self, work, bare, text, force=False):
        self.write(work, {"b.txt": text})
        self.run_git(work, "add", "-A")
        self.run_git(work, "commit", "-q", "-m", text.strip())
        self.run_git(work, "push", "-q", *(["--force"] if force else []), bare, "beta")

    def test_the_check_follows_origin_beta_in_the_beta_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, bare, beta = self.origin(tmp)
            self.assertEqual(self.run_git(beta, "rev-parse", "--abbrev-ref", "@{u}"), "origin/beta")
            branch = launcher.followed_branch({"channel": "beta"}, "beta")
            self.assertEqual(launcher.update_status(beta, branch=branch)["kind"], "current")
            self.push_beta(work, bare, "beta two\n")
            self.push_beta(work, bare, "beta three\n")
            status = launcher.update_status(beta, branch=branch)
            self.assertEqual((status["kind"], status["behind"]), ("behind", 2))
            self.assertEqual([c["title"] for c in status["changes"]], ["beta three", "beta two"])
            # The same again (no cached answer), then Update Mandy on the beta copy fast-forwards it.
            self.assertEqual(launcher.update_status(beta, branch=branch)["behind"], 2)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launcher.run_update(beta, windows=False, branch=branch), 0)
            self.assertEqual(self.run_git(beta, "rev-parse", "HEAD"), self.run_git(work, "rev-parse", "HEAD"))
            self.assertEqual(self.run_git(beta, "rev-parse", "--abbrev-ref", "HEAD"), "beta")
            self.assertEqual(launcher.update_status(beta, branch=branch)["kind"], "current")

    def test_a_rewritten_beta_is_reached_through_a_backup_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, bare, beta = self.origin(tmp)
            old = self.run_git(beta, "rev-parse", "HEAD")
            self.run_git(work, "reset", "-q", "--hard", "main")
            self.push_beta(work, bare, "beta rebuilt\n", force=True)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(launcher.run_update(beta, windows=False, branch="beta"), 0, out.getvalue())
            self.assertEqual(self.run_git(beta, "rev-parse", "HEAD"), self.run_git(work, "rev-parse", "HEAD"))
            self.assertEqual(self.run_git(beta, "rev-parse", "--abbrev-ref", "@{u}"), "origin/beta")
            backups = self.run_git(beta, "branch", "--list", "backup/before-update-*", "--format=%(objectname)")
            self.assertIn(old, backups.split())


if __name__ == "__main__":
    unittest.main()

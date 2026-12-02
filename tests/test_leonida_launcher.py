"""tools/leonida_launcher.py: settings, the command line and the mod list (no game data).

    python -I tests/test_leonida_launcher.py -v
"""
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402


def settings(**changes):
    value = dict(launcher.DEFAULTS, game_dir="D:/Games/GTA")
    value.update(changes)
    return value


class SettingsTests(unittest.TestCase):
    def test_round_trip_and_line_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "launcher.json")
            custom = r'-Fullscreen -PcGlyphs "C:\My Pictures\Glyphs"'
            launcher.save_settings(settings(dlss=False, resolution="1080", data_dir="E:/d",
                                            custom_launch_parameters=custom), path)
            with open(path, "rb") as f:
                raw = f.read()
            self.assertNotIn(b"\r", raw)
            self.assertTrue(raw.endswith(b"}\n"))
            loaded = launcher.load_settings(path)
            self.assertFalse(loaded["dlss"])
            self.assertEqual((loaded["resolution"], loaded["data_dir"]), ("1080", "E:/d"))
            self.assertEqual(loaded["custom_launch_parameters"], custom)

    def test_old_or_mistyped_custom_parameters_default_to_empty(self):
        for data in ({}, {"custom_launch_parameters": ["-Fullscreen"]}):
            self.assertEqual(launcher.normalise(data)["custom_launch_parameters"], "")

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
        self.assertEqual(command[6:], ["-Game", "D:/Games/GTA"])

    def test_every_option_maps_to_its_switch(self):
        command = launcher.play_command(
            settings(data_dir="E:/d", dlss=False, ray_tracing=True, smooth_motion=True, precompile=False,
                     series_x=True, quality=True, resolution="1440", capture=True, log=True),
            repo="R", windows=True)
        self.assertEqual(command[6:], ["-Game", "D:/Games/GTA", "-Data", "E:/d", "-NoDlss", "-RayTracing",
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

    def test_custom_switch_catalog_matches_the_scripts_scalar_parameters(self):
        text = (ROOT / "scripts" / "play-d3d12.ps1").read_text(encoding="utf-8")
        declaration = text.split("\nparam(\n", 1)[1].split("\n)", 1)[0]
        scalars = set(re.findall(r"\[(?:switch|string|int)\]\$(\w+)", declaration))
        self.assertEqual(set(launcher.CUSTOM_NAMES.values()), scalars - {"Game", "Data", "Chosen"})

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

    def test_desktop_windows_custom_parameters_preserve_argument_boundaries(self):
        custom = r"""-fullscreen -PcGlyphs "C:\My Pictures\O'Brien & $(name)\" -Adapter '#1'"""
        configured = settings(data_dir="E:/my data", log=True, custom_launch_parameters=custom)
        command, args = launcher.desktop_play_command(configured, repo="R", windows=True)
        self.assertEqual(args, ["-Log", "-Fullscreen", "-PcGlyphs",
                                "C:\\My Pictures\\O'Brien & $(name)\\", "-Adapter", "#1"])
        self.assertEqual(command[6:], ["-Game", configured["game_dir"], "-Data", "E:/my data",
                                       "-Chosen", "Adapter,Fullscreen,PcGlyphs", *args])
        self.assertEqual(launcher.play_command(configured, repo="R", windows=True)[6:],
                         ["-Game", configured["game_dir"], "-Data", "E:/my data", "-Log"])

    @unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
    def test_desktop_custom_parameters_bind_in_the_windows_script(self):
        with tempfile.TemporaryDirectory(prefix="leonida launcher ") as tmp:
            root = Path(tmp)
            scripts = root / "scripts"
            runtime_scripts = root / "d3d12" / "scripts"
            tools = root / "tools"
            game = root / "synthetic title"
            glyphs = root / "O'Brien & $(literal) [original]"
            for folder in (scripts, runtime_scripts, tools, game, glyphs):
                folder.mkdir(parents=True)
            shutil.copyfile(ROOT / "scripts" / "play-d3d12.ps1", scripts / "play-d3d12.ps1")
            (game / launcher.EXPECTED_EXE).touch()
            (tools / "prompt_glyph_movies.py").write_text(
                "import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8", newline="\n",
            )
            source = (ROOT / "d3d12" / "scripts" / "play-nvidia.ps1").read_text(encoding="utf-8")
            glyph_invocation = source[source.index("$glyphTool = "):source.index("# The title's own graphics settings")]
            (runtime_scripts / "play-nvidia.ps1").write_text(
                "param([string]$Exe, [string]$PcGlyphs, [string]$Adapter, [string[]]$Typed)\n"
                "$root = Split-Path -Parent $PSScriptRoot\n"
                + glyph_invocation
                + "@{ glyphs = $PcGlyphs; adapter = $Adapter; typed = $Typed } | ConvertTo-Json -Compress\n",
                encoding="utf-8", newline="\n",
            )
            configured = settings(game_dir=str(game), data_dir=str(root / "my data"),
                                  custom_launch_parameters=f'-DryRun -PcGlyphs "{glyphs}\\\\" -Adapter #1')
            command, history = launcher.desktop_play_command(configured, repo=tmp, windows=True)
            env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30, check=True)
            glyph_argv, received = map(json.loads, result.stdout.splitlines())
            self.assertEqual(Path(received["glyphs"]), glyphs)
            self.assertEqual(glyph_argv, ["--game", str(game), "--pc-glyphs", received["glyphs"]])
            self.assertEqual(received["adapter"], "#1")
            self.assertEqual(received["typed"], ["Adapter", "DryRun", "PcGlyphs"])
            self.assertIsNone(history)

    def test_desktop_custom_parameters_participate_in_preset_precedence(self):
        configured = settings(custom_launch_parameters="-Fullscreen -Lowest 720 -MotionBlur",
                              last_switches=json.dumps(["-Capture", "-Fullscreen", "-Lowest", "1080"]))
        command, args = launcher.desktop_play_command(configured, windows=True)
        self.assertEqual(command[command.index("-Chosen") + 1], "Capture,Lowest,MotionBlur")
        configured["last_switches"] = json.dumps(args)
        command, _ = launcher.desktop_play_command(configured, windows=True)
        self.assertEqual(command[command.index("-Chosen") + 1], "none")
        configured["custom_launch_parameters"] = "-MotionBlur"
        command, _ = launcher.desktop_play_command(configured, windows=True)
        self.assertEqual(command[command.index("-Chosen") + 1], "Fullscreen,Lowest")

    def test_desktop_refuses_invalid_custom_parameters(self):
        for custom, error in (
            ('-PcGlyphs "C:\\My Pictures', "No closing quotation"),
            ("-Lowest", "-Lowest needs a value"),
            ("-Lowest -Fullscreen", "-Lowest needs a value"),
            ("-Lowest 2160", "-Lowest"),
            ("-FrameGen 7", "-FrameGen"),
            ("-Aspect 16:9;", "-Aspect"),
            ("-Fullscreen $false", "Expected a switch"),
            ("-Fullscreen ; exit", "Expected a switch"),
            ("-Fullscreen\n-DryRun", "single line"),
            ("-Game C:\\other", "-Game"),
            ("-Data C:\\other", "-Data"),
            ("-Chosen none", "-Chosen"),
            ("-More arbitrary", "-More"),
            ("-Command exit", "-Command"),
            ("-Full", "-Full"),
            ("-FullScreen -fullscreen", "already"),
            ("-Capture", "already"),
            ("-Lowest 1080 -Dlss balanced", "cannot be combined"),
            ("-SeriesS -SeriesX", "cannot be combined"),
        ):
            with self.subTest(custom=custom), self.assertRaisesRegex(ValueError, error):
                launcher.desktop_play_command(settings(custom_launch_parameters=custom, capture=True), windows=True)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            launcher.desktop_play_command(settings(resolution="1080", custom_launch_parameters="-Lowest 720"),
                                          windows=True)

    def test_desktop_linux_uses_the_script_own_options(self):
        configured = settings(game_dir="/g", series_x=True, custom_launch_parameters="-Fullscreen")
        command, history = launcher.desktop_play_command(configured, repo="/r", windows=False)
        self.assertEqual(command, ["sh", os.path.join("/r", "scripts", "play-linux.sh"),
                                   os.path.join("/g", launcher.EXPECTED_EXE), "--series-x"])
        self.assertIsNone(history)

    def test_no_game_folder_is_refused(self):
        with self.assertRaises(ValueError):
            launcher.play_command(settings(game_dir="  "), windows=True)

    def test_tools(self):
        self.assertEqual(launcher.tool_command("get_dlss", repo="R", windows=True)[:2], ["cmd", "/c"])
        self.assertTrue(launcher.tool_command("build", repo="R", windows=True)[-1].endswith("build-nvidia.ps1"))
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


@unittest.skipUnless(os.name == "nt", "Windows desktop launcher")
class PlayHistoryTests(unittest.TestCase):
    def test_retry_keeps_overrides_until_the_script_applies_them(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f"Tkinter unavailable: {exc}")
        except tk.TclError as exc:
            self.skipTest(f"Display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()

        def process(output, code):
            return SimpleNamespace(stdout=io.BytesIO(output), wait=lambda: code)

        def inline_thread(*, target, args=(), daemon):
            return SimpleNamespace(start=lambda: target(*args))

        with tempfile.TemporaryDirectory() as tmp:
            configured = settings(check_updates=False, data_dir=tmp, mods_dir=tmp, last_switches="[]",
                                  custom_launch_parameters="-Fullscreen")
            saved = []
            summary = b"Series X, native output. F1 in the game: settings.\n"
            outputs = [process(b"Glyph directory missing\n", 1),
                       process(b"The F1 menu file was not updated.\n" + summary, 0),
                       process(b"F1 settings applied.\n" + summary, 23)]
            with (
                patch.object(tk, "Tk", return_value=root),
                patch.object(root, "protocol") as protocol,
                patch.object(root, "mainloop"),
                patch.object(launcher, "load_settings", return_value=configured),
                patch.object(launcher, "save_settings", side_effect=lambda data: saved.append(data["last_switches"])),
                patch.object(launcher, "newest_picture", return_value=None),
                patch.object(launcher, "game_exe_present", return_value=True),
                patch.object(launcher, "spawn", side_effect=outputs) as spawn,
                patch.object(launcher.threading, "Thread", side_effect=inline_thread),
            ):
                launcher.run_gui()
                app = protocol.call_args.args[1].__self__
                app.play()
                app.pump()
                self.assertEqual(saved[-1], "[]")
                app.play()
                app.pump()
                self.assertEqual(saved[-1], "[]")
                app.play()
                app.pump()
                for call in spawn.call_args_list:
                    command = call.args[0]
                    self.assertEqual(command[command.index("-Chosen") + 1], "Fullscreen")
                self.assertEqual(json.loads(saved[-1]), ["-Fullscreen"])
                self.assertEqual(app.state, "Exited with code 23")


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

    def test_newest_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp, "a", "old.png"), Path(tmp, "b", "new.png")
            old.parent.mkdir()
            new.parent.mkdir()
            old.write_bytes(b"x")
            new.write_bytes(b"x")
            Path(tmp, "note.txt").write_bytes(b"x")
            os.utime(old, (1000, 1000))
            os.utime(new, (2000, 2000))
            self.assertEqual(launcher.newest_picture([tmp]), str(new))
            self.assertIsNone(launcher.newest_picture([os.path.join(tmp, "none")]))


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

    def test_a_zip_copy_is_told_to_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = launcher.update_status(self.repo(tmp, git=False), FakeGit({}))
        self.assertEqual(status["kind"], "zip")
        self.assertIn("git clone", launcher.update_note(status))

    def test_behind_counts_the_new_commits_after_a_fetch(self):
        git = FakeGit({"rev-list": (0, "3\n")})
        with tempfile.TemporaryDirectory() as tmp:
            status = launcher.update_status(self.repo(tmp), git)
        self.assertEqual((status["kind"], status["behind"]), ("behind", 3))
        self.assertIn(("fetch", "--quiet"), git.calls)
        self.assertIn("3 new commits", launcher.update_note(status))
        self.assertEqual(launcher.update_note({"kind": "current", "behind": 0}), "")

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


class NvidiaCacheNoteTests(unittest.TestCase):
    def test_the_note_names_the_setting_and_where_it_is(self):
        note = launcher.NVIDIA_CACHE_NOTE
        for words in ("Shader Cache Size", "Unlimited", "Global Settings", "not per program"):
            self.assertIn(words, note)


if __name__ == "__main__":
    unittest.main()

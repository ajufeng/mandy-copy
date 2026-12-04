"""scripts/run_game_wine.sh, the Linux/Wine launcher for one game run, checked without the game, Wine or a GPU.

    python -I tests/test_run_game_wine.py

The script must parse (`bash -n`), print its inputs with --help, and stop with a clear message (exit 2) for a missing
or wrong argument, a missing host tool (headless without kwin_wayland names it and says why Xvfb is no substitute) or
a held lock. A whole --visible run is then made against stubs: `wine` and `wineserver` are shell scripts that record
their arguments and environment, `setsid` just runs its command, and the build, executable, package and shader
folders are empty files and folders made by the test. The run must reach the summary with the sound off
(Wine's audio drivers disabled, LEONIDA_AUDIO=silent), the device pinned or a warning printed, the traces on and the
extra gta6rt arguments passed. PATH holds only the stubs and the few real commands the script uses, so the machine's
own Wine and KWin are never started. POSIX only; no game files.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_game_wine.sh"
# Real commands the launcher (and its inner half) runs, besides bash builtins and the stubs.
REAL = ("bash", "dirname", "readlink", "mkdir", "rm", "cat", "env", "grep", "sort", "chmod", "date", "sed", "tr", "sleep",
        "pkill", "flock", "timeout", "tee")

WINE_STUB = """#!/bin/sh
if [ "$1" = wineboot ]; then exit 0; fi
for a in "$@"; do printf '%s\\n' "$a"; done > "$STUB_LOG/wine.args"
env | grep -E '^(LEONIDA_|MESA_VK|WINEDLL|WINEPREFIX|PULSE_SERVER|PIPEWIRE_REMOTE|DISPLAY|XDG_CACHE_HOME|MESA_SHADER_CACHE_DIR|MESA_GLSL_CACHE_DIR|__GL_SHADER_DISK_CACHE_PATH)' | sort > "$STUB_LOG/wine.env"
pwd > "$STUB_LOG/wine.cwd"
if [ -n "${XDG_CACHE_HOME:-}" ]; then mkdir -p "$XDG_CACHE_HOME/nvidia" && echo x >> "$XDG_CACHE_HOME/nvidia/GLCache"; fi
echo "[rt] audio: serving the silent output endpoint (LEONIDA_AUDIO=silent): 48 kHz float 7.1" >&2
echo "[d3d12-trace] #1 XboxID3D12CommandQueue::PresentX ok" >&2
exit 0
"""
WINESERVER_STUB = "#!/bin/sh\nexit 0\n"
SETSID_STUB = '#!/bin/sh\nexec "$@"\n'
# Room above the script's own bound for its teardown and summary.
TEARDOWN_ROOM = 60


def run_timeout(args) -> int:
    """How long one run of the script may take. Its own watchdog ends a run --seconds (else its default) plus a margin
    later (run_game_wine.sh `LIMIT=` and `sleep $((LIMIT + ...))`); the test's timeout stands above that, so a broken
    run reaches the script's own error path. Arguments after `--` are the game's, not the script's."""
    text = SCRIPT.read_text(encoding="utf-8")
    default = re.search(r"^SRC=.* LIMIT=(\d+) ", text, re.M)
    margin = re.search(r"sleep \$\(\(LIMIT \+ (\d+)\)\)", text)
    assert default and margin, "run_game_wine.sh: its default LIMIT= or its watchdog's sleep was not found"
    head = list(args[:args.index("--")] if "--" in args else args)
    seconds = int(default.group(1))
    # As the script's parser, the last --seconds counts.
    given = [head[i + 1] for i, a in enumerate(head[:-1]) if a == "--seconds"]
    if given and given[-1].isdigit():
        seconds = int(given[-1])
    return seconds + int(margin.group(1)) + TEARDOWN_ROOM


@unittest.skipIf(os.name == "nt" or not shutil.which("bash"), "a POSIX bash launcher")
class RunGameWineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        for name in REAL:
            found = shutil.which(name)
            if not found:
                self.skipTest(f"no {name}")
            (self.bin / name).symlink_to(found)
        (self.bin / "python3").symlink_to(sys.executable)
        self.stub("wine", WINE_STUB)
        self.stub("wineserver", WINESERVER_STUB)
        self.stub("setsid", SETSID_STUB)
        self.log = self.tmp / "log"
        self.log.mkdir()
        # The inputs: empty stand-ins, nothing of the game.
        self.build = self.tmp / "build"
        self.build.mkdir()
        (self.build / "gta6rt.exe").write_bytes(b"")
        (self.build / "gta6rt_tls_host.dll").write_bytes(b"")
        self.exe = self.tmp / "title.exe"
        self.exe.write_bytes(b"")
        self.game = self.tmp / "package"
        self.game.mkdir()
        self.shaders = self.tmp / "spirv"
        self.shaders.mkdir()
        self.out = self.tmp / "run"
        self.lock = self.tmp / "run.lock"

    def stub(self, name, text):
        path = self.bin / name
        path.write_text(text, encoding="utf-8", newline="\n")
        path.chmod(0o755)

    def inputs(self, **drop):
        args = {"--build": self.build, "--exe": self.exe, "--game-dir": self.game, "--shaders": self.shaders,
                "--out": self.out, "--lock": self.lock}
        flat = []
        for flag, value in args.items():
            if flag not in drop.values():
                flat += [flag, str(value)]
        return flat

    def run_script(self, *args, display=":99", **extra):
        env = {"PATH": str(self.bin), "HOME": str(self.tmp), "STUB_LOG": str(self.log), **extra}
        if display:
            env["DISPLAY"] = display
        return subprocess.run([str(self.bin / "bash"), str(SCRIPT), *args], cwd=self.tmp, env=env, capture_output=True, text=True,
                              timeout=run_timeout(args))

    def test_a_runs_timeout_stands_above_the_scripts_own_watchdog(self):
        # The full runs pass --seconds 30, which the script's watchdog ends 30 + 180 s later; the others run with its
        # default of 600 s. A shorter test timeout would fire before the script could report a broken run.
        self.assertGreater(run_timeout(["--visible", "--seconds", "30"]), 30 + 180)
        self.assertGreater(run_timeout(["--visible"]), 600 + 180)
        self.assertGreater(run_timeout(["--seconds", "ten"]), 600 + 180)
        self.assertEqual(run_timeout(["--seconds", "30", "--", "--seconds", "5"]), run_timeout(["--seconds", "30"]))
        # And each run is really given it: a run_script that went back to a fixed bound would pass the checks above.
        with mock.patch.object(subprocess, "run") as run:
            for args in (["--visible", "--seconds", "30"], ["--visible"]):
                self.run_script(*args)
                self.assertEqual(run.call_args.kwargs["timeout"], run_timeout(args), args)

    def test_the_script_parses_is_executable_and_lf(self):
        p = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        data = SCRIPT.read_bytes()
        self.assertTrue(os.access(SCRIPT, os.X_OK), "scripts/run_game_wine.sh lost its executable bit")
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.startswith(b"#!/usr/bin/env bash\n"))

    def test_help_lists_the_inputs(self):
        p = self.run_script("--help")
        self.assertEqual(p.returncode, 0, p.stderr)
        for word in ("--build", "--exe", "--game-dir", "--shaders", "--out", "--seconds", "--visible", "--device",
                     "--screenshot-every", "LEONIDA_SHADERS", "LEONIDA_GAME_EXE", "LEONIDA_AUDIO=silent",
                     "kwin_wayland", "DRI3"):
            self.assertIn(word, p.stdout)
        # The Usage line itself names every required input, not just the Inputs section below it.
        self.assertIn("--shaders", p.stdout.splitlines()[0])

    def test_a_missing_input_is_named(self):
        for flag, word in (("--build", "--build is required"), ("--exe", "--exe (or LEONIDA_GAME_EXE)"),
                           ("--game-dir", "--game-dir (or LEONIDA_GAME_DIR)"), ("--out", "--out is required"),
                           ("--shaders", "--shaders (or LEONIDA_SHADERS)")):
            with self.subTest(flag=flag):
                p = self.run_script(*self.inputs(drop=flag), "--visible")
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(word, p.stderr)

    def test_unresolvable_output_stops_before_creating_the_run_lock(self):
        (self.bin / "readlink").rename(self.bin / "real_readlink")
        self.stub("readlink", """#!/bin/sh
for path do :; done
if [ "$path" = "$STUB_BAD_OUT" ]; then exit 1; fi
exec "${0%/*}/real_readlink" "$@"
""")
        # Stop the old path at the fixture lock too, before it can use an empty run directory.
        (self.bin / "flock").unlink()
        self.stub("flock", "#!/bin/sh\nexit 1\n")
        proc = self.run_script(*self.inputs(), "--visible", "--cache", "fresh", STUB_BAD_OUT=str(self.out))
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn(f"cannot resolve output directory {self.out}", proc.stderr)
        self.assertFalse(self.lock.exists())

    def test_wrong_arguments_are_refused(self):
        cases = (
            (["--seconds", "ten"], "--seconds must be a whole number"),
            (["--seconds", "0"], "--seconds must be a whole number"),
            (["--seconds", "08"], "--seconds must be a whole number"),
            (["--device", "radeon"], "--device takes VID:DID"),
            (["--screenshot-every", "x"], "--screenshot-every must be"),
            (["--exe", str(self.tmp / "nothing.exe")], "no game executable at"),
            (["--game-dir", str(self.tmp / "nothing")], "no package folder at"),
            (["--shaders", str(self.tmp / "nothing")], "no shader library at"),
            (["--build", str(self.game)], "neither a build folder with gta6rt.exe nor a checkout"),
            (["--bogus"], "unknown argument: --bogus"),
            (["--out"], "--out needs a value"),
        )
        for extra, word in cases:
            with self.subTest(extra=extra):
                p = self.run_script(*self.inputs(), "--visible", *extra)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(word, p.stderr)
        self.assertFalse((self.log / "wine.args").exists())

    def test_headless_without_kwin_names_what_is_missing(self):
        p = self.run_script(*self.inputs())
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("missing: kwin_wayland dbus-run-session Xwayland", p.stderr)
        self.assertIn("Xvfb has no DRI3", p.stderr)

    def test_visible_needs_a_display(self):
        p = self.run_script(*self.inputs(), "--visible", display=None)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("--visible needs DISPLAY", p.stderr)

    def test_a_held_lock_stops_a_second_run(self):
        # POSIX only, like the launcher: the class-level skip above keeps this off Windows, where `fcntl` does not exist
        # and a module-level import of it made the file fail to load before the skip could run.
        import fcntl

        with open(self.lock, "w", encoding="utf-8", newline="\n") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            p = self.run_script(*self.inputs(), "--visible")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("another run holds", p.stderr)
        self.assertFalse((self.log / "wine.args").exists())

    def test_a_visible_run_against_stubs(self):
        p = self.run_script(*self.inputs(), "--visible", "--device", "1002:744C", "--seconds", "30", "--",
                            "--extra", "a b")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("Mesa picks", p.stderr)
        args = (self.log / "wine.args").read_text(encoding="utf-8").splitlines()
        self.assertEqual(args[0], str(self.build / "gta6rt.exe"))
        self.assertEqual(args[1:5], ["--run", f"Z:{self.exe}", "--game-dir", f"Z:{self.game}"])
        self.assertIn("--trace-d3d12", args)
        self.assertEqual(args[-2:], ["--extra", "a b"])
        env = dict(line.split("=", 1) for line in (self.log / "wine.env").read_text(encoding="utf-8").splitlines())
        self.assertEqual(env["LEONIDA_AUDIO"], "silent")
        self.assertEqual(env["MESA_VK_DEVICE_SELECT"], "1002:744C!")
        self.assertEqual(env["LEONIDA_SHADERS"], f"Z:{self.shaders}")
        self.assertEqual(env["LEONIDA_D3D12"], "vulkan")
        self.assertEqual(env["PULSE_SERVER"], "unix:/nonexistent")
        self.assertEqual(env["WINEPREFIX"], str(self.out / "prefix"))
        self.assertEqual(env["DISPLAY"], ":99")
        for driver in ("winepulse.drv=d", "winealsa.drv=d", "wineoss.drv=d", "winecoreaudio.drv=d"):
            self.assertIn(driver, env["WINEDLLOVERRIDES"])
        self.assertNotIn("LEONIDA_GAME_DIR", env)
        self.assertEqual((self.log / "wine.cwd").read_text(encoding="utf-8").strip(), str(self.game))
        self.assertIn("end: process exit 0", p.stdout)
        self.assertIn("silent audio endpoint: served (1 lines)", p.stdout)
        self.assertIn("presents: 1", p.stdout)
        self.assertTrue((self.out / "summary.txt").is_file())
        self.assertFalse((self.out / "xdg").exists(), "the private XDG_RUNTIME_DIR outlived the run")
        # The same folder again is refused: the trace would not be overwritten.
        p = self.run_script(*self.inputs(), "--visible")
        self.assertEqual(p.returncode, 2)
        self.assertIn("already holds a run", p.stderr)

    def test_records_the_cgroup_memory_peak(self):
        proc = self.tmp / "cgroup"
        proc.write_text("0::/test.scope\n", encoding="utf-8", newline="\n")
        root = self.tmp / "sys_cgroup"
        (root / "test.scope").mkdir(parents=True)
        (root / "test.scope" / "memory.peak").write_text("25316786176\n", encoding="utf-8", newline="\n")
        p = self.run_script(*self.inputs(), "--visible", "--seconds", "30",
                            LEONIDA_SELF_CGROUP_PATH=str(proc), LEONIDA_CGROUP_ROOT=str(root))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((self.out / "memory_peak").read_text(encoding="utf-8").strip(), "25316786176")
        self.assertIn("cgroup memory peak: 23.6 GiB (the run's scope, else the caller cgroup's lifetime peak)", p.stdout)

    def test_no_cgroup_v2_peak_is_not_an_error(self):
        proc = self.tmp / "cgroup"
        proc.write_text("12:memory:/test.scope\n", encoding="utf-8", newline="\n")
        # A peak at the root itself: an empty v2 path must not read it (the cgroup file has no "0::" line).
        (self.tmp / "memory.peak").write_text("999\n", encoding="utf-8", newline="\n")
        p = self.run_script(*self.inputs(), "--visible", "--seconds", "30",
                            LEONIDA_SELF_CGROUP_PATH=str(proc), LEONIDA_CGROUP_ROOT=str(self.tmp))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((self.out / "memory_peak").exists())
        self.assertNotIn("memory peak", p.stdout)

    def test_a_run_is_torn_down_once(self):
        # The inner run ends its wineserver when the title returns, and the outer half's teardown once more before
        # the summary. The EXIT trap would do that teardown a second time: a wineserver that is gone killed again
        # and a folder that is gone removed again, two more spawns at the end of every run.
        self.stub("wineserver", '#!/bin/sh\necho "$*" >> "$STUB_LOG/wineserver.calls"\nexit 0\n')
        p = self.run_script(*self.inputs(), "--visible", "--seconds", "30")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        calls = (self.log / "wineserver.calls").read_text(encoding="utf-8").splitlines()
        self.assertEqual(calls.count("-k"), 2, f"the inner run's and the teardown's, once each: {calls}")

    def test_without_a_device_it_warns(self):
        p = self.run_script(*self.inputs(), "--visible", "--seconds", "30")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("warning: no --device: Mesa picks the Vulkan device", p.stderr)
        env = (self.log / "wine.env").read_text(encoding="utf-8")
        self.assertNotIn("MESA_VK_DEVICE_SELECT", env)

    def wine_env(self):
        return dict(line.split("=", 1) for line in (self.log / "wine.env").read_text(encoding="utf-8").splitlines())

    def run_with_cache(self, out, *args, **extra):
        self.out = self.tmp / out
        p = self.run_script(*self.inputs(), "--visible", "--device", "1002:744C", "--seconds", "30", *args, **extra)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p, self.wine_env()["XDG_CACHE_HOME"]

    def test_without_a_cache_each_run_gets_a_fresh_one(self):
        p, cache = self.run_with_cache("run1")
        self.assertEqual(cache, str(self.tmp / "run1" / "session" / "cache"))
        self.assertIn("shader cache: fresh", p.stdout)

    def test_the_callers_cache_is_kept_from_run_to_run(self):
        # The drivers' shader caches (NVIDIA's GLCache here) live under XDG_CACHE_HOME: a caller's one is used, so
        # the second launch finds what the first compiled.
        kept = self.tmp / "cache"
        for n in (1, 2):
            p, cache = self.run_with_cache(f"run{n}", XDG_CACHE_HOME=str(kept))
            self.assertEqual(cache, str(kept))
            self.assertIn(f"shader cache: kept in {kept}", p.stdout)
        self.assertEqual((kept / "nvidia" / "GLCache").read_text(encoding="utf-8"), "x\nx\n")

    def test_cache_option_names_the_folder_or_fresh(self):
        named = self.tmp / "named-cache"
        _, cache = self.run_with_cache("run1", "--cache", str(named), XDG_CACHE_HOME=str(self.tmp / "other"))
        self.assertEqual(cache, str(named))
        self.assertTrue((named / "nvidia" / "GLCache").is_file())
        _, cache = self.run_with_cache("run2", "--cache", "fresh", XDG_CACHE_HOME=str(self.tmp / "other"))
        self.assertEqual(cache, str(self.tmp / "run2" / "session" / "cache"))
        self.assertFalse((self.tmp / "other").exists())

    def test_a_fresh_cache_drops_the_drivers_own_cache_variables(self):
        # A driver's own variable wins over XDG_CACHE_HOME: a fresh run must not hand a warm one to the driver.
        warm = {"MESA_SHADER_CACHE_DIR": str(self.tmp / "warm-mesa"), "MESA_GLSL_CACHE_DIR": str(self.tmp / "warm-glsl"),
                "__GL_SHADER_DISK_CACHE_PATH": str(self.tmp / "warm-nv")}
        _, cache = self.run_with_cache("run1", "--cache", "fresh", **warm)
        self.assertEqual(cache, str(self.tmp / "run1" / "session" / "cache"))
        for name in warm:
            self.assertNotIn(name, self.wine_env())
        # A kept cache leaves them to the caller, and they win.
        self.run_with_cache("run2", "--cache", str(self.tmp / "kept"), **warm)
        for name, value in warm.items():
            self.assertEqual(self.wine_env()[name], value)

    def test_a_fresh_cache_is_empty_in_an_accepted_run_folder(self):
        # A run folder whose earlier launch did not start is accepted again; its old cache is not reused, and the
        # status line is written anew, not added to.
        old = self.tmp / "run1" / "session" / "cache" / "nvidia"
        old.mkdir(parents=True)
        (old / "GLCache").write_text("old\n", encoding="utf-8")
        (self.tmp / "run1" / "session.txt").write_text("shader cache: kept in /elsewhere\n", encoding="utf-8")
        p, _ = self.run_with_cache("run1", "--cache", "fresh")
        self.assertEqual((old / "GLCache").read_text(encoding="utf-8"), "x\n")
        session = (self.tmp / "run1" / "session.txt").read_text(encoding="utf-8")
        self.assertNotIn("kept in /elsewhere", session)
        self.assertEqual(session.count("shader cache:"), 1)
        self.assertIn("shader cache: fresh", p.stdout)


if __name__ == "__main__":
    unittest.main()

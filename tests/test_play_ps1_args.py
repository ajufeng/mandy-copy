"""scripts/play.ps1 hands gta6rt the folders as they were typed (PLAY-PS1-ARG-QUOTING).

play.ps1 starts gta6rt.exe with Start-Process, which quotes nothing, so it quotes each value itself. Windows reads the
line back by CommandLineToArgvW's rules, where backslashes in front of a quote escape it: a folder typed with its last
backslash (`-Game D:\\pkg\\`) must not swallow its closing quote and the arguments after it. The test runs play.ps1
against a stand-in gta6rt.exe that writes down the arguments it was given, with folders that have spaces and end in
a backslash.

    python -I tests/test_play_ps1_args.py

Windows PowerShell only; synthetic folders, no game files.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAY = ROOT / "scripts" / "play.ps1"
POWERSHELL = shutil.which("powershell.exe")

FAKE_RUNTIME = r"""
using System;
using System.IO;
using System.Text;
public class FakeRuntime {
    public static int Main(string[] args) {
        File.WriteAllLines(Environment.GetEnvironmentVariable("TEST_ARGS"), args, Encoding.UTF8);
        return 0;
    }
}
"""


@unittest.skipUnless(os.name == "nt" and POWERSHELL, "Windows PowerShell launcher")
class PlayArgsTests(unittest.TestCase):
    def test_folders_ending_in_a_backslash_reach_the_runtime_whole(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(os.path.realpath(td))
            build, game, work, overlay = (root / name for name in ("my build", "my game", "my work", "my overlay"))
            for folder in (build, game, work / "shaders" / "spirv"):
                folder.mkdir(parents=True)
            (game / "game_scarlett_master.exe").touch()
            (work / "shaders" / "spirv" / "index.json").write_text("{}", encoding="utf-8")
            got = root / "args.txt"
            make = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
                 "Add-Type -OutputAssembly $env:TEST_EXE -OutputType ConsoleApplication"
                 " -TypeDefinition $env:TEST_CODE"],
                env={**os.environ, "TEST_EXE": str(build / "gta6rt.exe"), "TEST_CODE": FAKE_RUNTIME},
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(make.returncode, 0, make.stderr)
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LEONIDA_")}
            env["TEST_ARGS"] = str(got)
            # The folders as a user types them: with their last backslash.
            typed_game, typed_overlay = f"{game}\\", f"{overlay}\\"
            res = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(PLAY),
                 "-Game", typed_game, "-Work", str(work), "-Build", str(build), "-Overlay", typed_overlay],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            args = got.read_text(encoding="utf-8-sig").splitlines()
            self.assertEqual(args[:6], ["--run", str(game / "game_scarlett_master.exe"), "--game-dir", typed_game,
                                        "--overlay", typed_overlay], args)
            self.assertEqual(args[6], "--trace", args)
            self.assertTrue(args[7].startswith(str(work / "logs" / "trace-")), args)
            self.assertEqual(len(args), 8, args)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""build-nvidia.ps1 builds leonida.exe for x86_64-pc-windows-msvc when Rust's host is not MSVC.

A plain `cargo build` makes an executable for the host of the toolchain rustup picks, and d3d12/rust-toolchain.toml
installs the msvc target without selecting it. With Rust set up by hand on a GNU host (rustup's default host
x86_64-pc-windows-gnu; Mandy Setup installs rustup for the msvc host) that was a GNU leonida.exe: about 128 MB, mostly
DWARF debug information, against about 22, with no export table and d3d12.dll loaded at start instead of on first use
(apps/leonida/build.rs gives the exports and the delay-load to the msvc linker only), so Direct3D 12 cannot take the
Agility SDK from the D3D12 folder. The msvc target's exe goes to target/diag, where play-nvidia.ps1, play-d3d12.ps1 and
the launcher take it. When the toolchain lacks that target's standard library, the script stops with the rustup
command that adds it.

Stand-ins for cargo and rustc (a small Python script) record what the script asks for and make the files cargo would;
no Rust, MSVC, GPU or game files are needed.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


BUILD = Path(__file__).resolve().parents[1] / "d3d12" / "scripts" / "build-nvidia.ps1"
POWERSHELL = shutil.which("powershell.exe") or shutil.which("pwsh")
GNU = "x86_64-pc-windows-gnu"
MSVC = "x86_64-pc-windows-msvc"
# What the script has always asked cargo for (-NoDlss).
TODAY = ["build", "--locked", "--profile", "diag", "-p", "leonida", "--features", "diagnostics,mimalloc"]

# rustc -vV: the host line from TEST_RUST_HOST (none when empty), the exit status from TEST_RUSTC_STATUS.
# rustc --print sysroot: TEST_RUST_SYSROOT, or exit status 1 when it is unset.
# Each rustc call records its folder (rustc-vV-cwd.txt, rustc-sysroot-cwd.txt) and, with TEST_RUSTC_STDERR, first
# writes a line to stderr as rustup does when it syncs a toolchain.
# cargo: records its arguments, exits with TEST_CARGO_STATUS when it is set, and otherwise makes leonida.exe and
# leonida.pdb (TEST_CARGO_MAKES) where cargo puts them, target/<triple>/diag with --target and target/diag without,
# dated TEST_CARGO_MTIME (seconds) when set.
STAND_IN = r'''
import json
import os
import sys
from pathlib import Path

tool, args = sys.argv[1], sys.argv[2:]
log = Path(os.environ["TEST_RUST_LOG"])
if tool == "rustc":
    if os.environ.get("TEST_RUSTC_STDERR"):
        print("info: syncing channel updates for '1.98.1'", file=sys.stderr, flush=True)
    if args == ["--print", "sysroot"]:
        (log / "rustc-sysroot-cwd.txt").write_text(os.getcwd(), encoding="utf-8", newline="\n")
        if not os.environ.get("TEST_RUST_SYSROOT"):
            sys.exit(1)
        print(os.environ["TEST_RUST_SYSROOT"])
        sys.exit(0)
    (log / "rustc-vV-cwd.txt").write_text(os.getcwd(), encoding="utf-8", newline="\n")
    print("rustc 1.98.1 (stand-in)")
    print("binary: rustc")
    if os.environ.get("TEST_RUST_HOST"):
        print("host: " + os.environ["TEST_RUST_HOST"])
    print("release: 1.98.1")
    sys.exit(int(os.environ.get("TEST_RUSTC_STATUS", "0")))
(log / "cargo-args.json").write_text(json.dumps(args), encoding="utf-8", newline="\n")
if os.environ.get("TEST_CARGO_STATUS"):
    sys.exit(int(os.environ["TEST_CARGO_STATUS"]))
target = args[args.index("--target") + 1] if "--target" in args else None
out = Path("target", target, "diag") if target else Path("target", "diag")
out.mkdir(parents=True, exist_ok=True)
for kind in os.environ.get("TEST_CARGO_MAKES", "exe,pdb").split(","):
    if kind:
        made = out / ("leonida." + kind)
        made.write_text(target or "host", encoding="utf-8", newline="\n")
        if os.environ.get("TEST_CARGO_MTIME"):
            os.utime(made, (float(os.environ["TEST_CARGO_MTIME"]),) * 2)
'''


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class MsvcTargetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="leonida_msvc_target_", ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root = base / "d3d12"
        self.diag = self.root / "target" / "diag"
        self.script = self.root / "scripts" / BUILD.name
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(BUILD, self.script)
        self.log = base / "log"
        tools = base / "tools"
        for folder in (self.log, tools):
            folder.mkdir()
        stand_in = tools / "stand_in.py"
        stand_in.write_text(STAND_IN, encoding="utf-8", newline="\n")
        for tool in ("cargo", "rustc"):
            if os.name == "nt":
                (tools / f"{tool}.cmd").write_text(
                    f'@"{sys.executable}" -I "{stand_in}" {tool} %*\n@exit /b %errorlevel%\n',
                    encoding="utf-8", newline="\r\n")
            else:
                path = tools / tool
                path.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{stand_in}" {tool} "$@"\n',
                                encoding="utf-8", newline="\n")
                path.chmod(0o755)
        # A toolchain with the msvc target's standard library installed beside the GNU host's, as rustup lays it out.
        self.sysroot = base / "toolchain"
        for triple in (GNU, MSVC):
            libs = self.sysroot / "lib" / "rustlib" / triple / "lib"
            libs.mkdir(parents=True)
            (libs / "libcore-0123456789abcdef.rlib").write_bytes(b"")
        # The stand-ins come first on PATH, so this PC's own Rust does not decide.
        self.env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"], TEST_RUST_LOG=str(self.log),
                        TEST_RUST_SYSROOT=str(self.sysroot))

    def build(self, stop=False, **env):
        """Runs the script; returns its exit status, its output and the arguments cargo got (None if not run).

        stop: run it with $ErrorActionPreference "Stop", as scripts/play-d3d12.ps1 calls it, and its error stream merged
        into its output inside PowerShell (2>&1), where Windows PowerShell turns a program's stderr lines into errors."""
        (self.log / "cargo-args.json").unlink(missing_ok=True)
        if stop:
            run = ["-Command", f"$ErrorActionPreference = 'Stop'; & '{self.script}' -NoDlss 2>&1 | "
                               "ForEach-Object { \"$_\" }; exit $LASTEXITCODE"]
        else:
            run = ["-File", str(self.script), "-NoDlss"]
        result = subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", *run],
            env=dict(self.env, **env), capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        )
        recorded = self.log / "cargo-args.json"
        args = json.loads(recorded.read_text(encoding="utf-8")) if recorded.exists() else None
        return result.returncode, result.stdout + result.stderr, args

    def stale_gnu_build(self):
        """A GNU leonida.exe left in target/diag by an earlier build, as cargo leaves it: a hard link to its own file
        in target/diag/deps, which this returns."""
        deps = self.diag / "deps"
        deps.mkdir(parents=True)
        made = deps / "leonida-0123456789abcdef.exe"
        made.write_text("stale gnu build", encoding="utf-8", newline="\n")
        os.link(made, self.diag / "leonida.exe")
        return made

    def assertMsvcTarget(self, args, output):
        self.assertIsNotNone(args, output)
        self.assertIn("--target", args, output)
        at = args.index("--target")
        self.assertEqual(args[at + 1], MSVC, output)
        self.assertEqual(args[:at] + args[at + 2:], TODAY, output)

    def test_gnu_host_builds_the_msvc_target_into_target_diag(self):
        self.stale_gnu_build()
        status, output, args = self.build(TEST_RUST_HOST=GNU)
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 0, output)
        # Where the play scripts and the launcher take it, in place of the stale GNU build.
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)
        self.assertEqual((self.diag / "leonida.pdb").read_text(encoding="utf-8"), MSVC)
        self.assertEqual((self.diag / "built-with.txt").read_text(encoding="ascii").strip(), "diagnostics,mimalloc")
        # Both rustc calls ran in the d3d12 folder, where rust-toolchain.toml picks the toolchain cargo builds with.
        for call in ("vV", "sysroot"):
            with self.subTest(call=call):
                folder = (self.log / f"rustc-{call}-cwd.txt").read_text(encoding="utf-8")
                self.assertTrue(Path(folder).samefile(self.root), folder)
        self.assertIn(GNU, output)
        self.assertIn("Built:", output)

    def test_gnullvm_host_builds_the_msvc_target_too(self):
        # Any host that is not *-pc-windows-msvc counts, not only x86_64-pc-windows-gnu.
        status, output, args = self.build(TEST_RUST_HOST="x86_64-pc-windows-gnullvm")
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)

    def test_gnu_host_leaves_cargos_own_gnu_file_alone(self):
        # target/diag/leonida.exe is a hard link to cargo's file in deps: written through, that GNU file would end up
        # holding the msvc exe.
        deps_exe = self.stale_gnu_build()
        status, output, args = self.build(TEST_RUST_HOST=GNU)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)
        self.assertEqual(deps_exe.read_text(encoding="utf-8"), "stale gnu build")

    def test_gnu_host_copy_is_newer_than_the_build_it_replaces(self):
        # play-nvidia.ps1 refreshes its leonida_sm.exe copy only from a newer leonida.exe. An msvc build cargo found up
        # to date keeps the date it was made, which can be older than the GNU build (and leonida_sm.exe) it replaces.
        self.stale_gnu_build()
        smooth_motion_copy = self.diag / "leonida_sm.exe"
        shutil.copyfile(self.diag / "leonida.exe", smooth_motion_copy)
        os.utime(smooth_motion_copy, (time.time() - 60, time.time() - 60))
        status, output, args = self.build(TEST_RUST_HOST=GNU, TEST_CARGO_MTIME=str(time.time() - 3600))
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)
        self.assertGreater((self.diag / "leonida.exe").stat().st_mtime, smooth_motion_copy.stat().st_mtime)

    def test_gnu_host_without_a_pdb_still_copies_the_exe(self):
        status, output, args = self.build(TEST_RUST_HOST=GNU, TEST_CARGO_MAKES="exe")
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)
        self.assertFalse((self.diag / "leonida.pdb").exists())
        self.assertNotIn("not copied", output)

    def test_gnu_host_pdb_that_cannot_be_replaced_does_not_fail_the_build(self):
        # A pdb that cannot be replaced (held open by a debugger; a folder in the way here) costs only the symbols: the
        # exe is already the new one, so the build is reported as built.
        in_the_way = self.diag / "leonida.pdb"
        in_the_way.mkdir(parents=True)
        (in_the_way / "file.txt").write_text("in the way", encoding="utf-8", newline="\n")
        status, output, args = self.build(TEST_RUST_HOST=GNU)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)
        self.assertEqual((self.diag / "built-with.txt").read_text(encoding="ascii").strip(), "diagnostics,mimalloc")
        self.assertIn("Built:", output)

    def test_gnu_host_failing_cargo_copies_nothing(self):
        self.stale_gnu_build()
        earlier = self.root / "target" / MSVC / "diag"
        earlier.mkdir(parents=True)
        (earlier / "leonida.exe").write_text("earlier msvc build", encoding="utf-8", newline="\n")
        status, output, args = self.build(TEST_RUST_HOST=GNU, TEST_CARGO_STATUS="7")
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 7, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), "stale gnu build")
        self.assertFalse((self.diag / "built-with.txt").exists(), output)
        self.assertNotIn("Built:", output)

    def test_gnu_host_fails_when_the_msvc_exe_is_not_there(self):
        # cargo says it built, but leonida.exe is not where the msvc target puts it (a CARGO_TARGET_DIR elsewhere):
        # the stale build in target/diag must not be announced as built, and stays there rather than leave none.
        self.stale_gnu_build()
        status, output, args = self.build(TEST_RUST_HOST=GNU, TEST_CARGO_MAKES="")
        self.assertNotEqual(status, 0, output)
        self.assertTrue((self.diag / "leonida.exe").exists(), output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), "stale gnu build")
        self.assertFalse((self.diag / "built-with.txt").exists(), output)
        self.assertNotIn("Built:", output)

    def test_gnu_host_without_the_msvc_target_says_how_to_add_it(self):
        # Without the target's standard library cargo stops at "can't find crate for `core`"; the launcher shows this
        # script's line as it is, so the line holds the command.
        shutil.rmtree(self.sysroot / "lib" / "rustlib" / MSVC)
        self.stale_gnu_build()
        status, output, args = self.build(TEST_RUST_HOST=GNU)
        self.assertIsNone(args, output)
        self.assertNotEqual(status, 0, output)
        self.assertIn("rustup target add x86_64-pc-windows-msvc", output)
        self.assertFalse((self.diag / "built-with.txt").exists(), output)
        self.assertNotIn("Built:", output)

    def test_gnu_host_with_an_unknown_sysroot_leaves_it_to_cargo(self):
        status, output, args = self.build(TEST_RUST_HOST=GNU, TEST_RUST_SYSROOT="")
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)

    def test_gnu_host_with_a_sysroot_that_is_not_there_leaves_it_to_cargo(self):
        # rustc prints the sysroot in UTF-8 and Windows PowerShell reads it in the console's code page, so a user
        # folder with an accent comes back as a path that is not there: that says nothing about the target.
        status, output, args = self.build(TEST_RUST_HOST=GNU, TEST_RUST_SYSROOT=str(self.sysroot) + "-not-there")
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 0, output)
        self.assertNotIn("rustup target add", output)

    def test_stop_preference_and_rustc_stderr_still_build_the_msvc_target(self):
        # scripts/play-d3d12.ps1 runs this script with $ErrorActionPreference = "Stop". When its output is also taken
        # inside PowerShell (2>&1), Windows PowerShell makes a line rustup or rustc writes to stderr an error that ends
        # the call, and the build fell back to the GNU one without a word.
        status, output, args = self.build(stop=True, TEST_RUST_HOST=GNU, TEST_RUSTC_STDERR="1")
        self.assertMsvcTarget(args, output)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), MSVC)

    def test_msvc_host_keeps_todays_cargo_arguments(self):
        status, output, args = self.build(TEST_RUST_HOST=MSVC)
        self.assertEqual(args, TODAY, output)
        self.assertEqual(status, 0, output)
        self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), "host")
        self.assertFalse((self.root / "target" / MSVC).exists())

    def test_rustc_failing_keeps_todays_cargo_arguments(self):
        for name, env in (("exit status 1", {"TEST_RUST_HOST": GNU, "TEST_RUSTC_STATUS": "1"}),
                          ("no host line", {"TEST_RUST_HOST": ""})):
            with self.subTest(name):
                status, output, args = self.build(**env)
                self.assertEqual(args, TODAY, output)
                self.assertEqual(status, 0, output)
                self.assertEqual((self.diag / "leonida.exe").read_text(encoding="utf-8"), "host")


if __name__ == "__main__":
    unittest.main()

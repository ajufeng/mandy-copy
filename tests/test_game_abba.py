"""scripts/game-abba.ps1: its plan and gate commands (-DryRun, no game), its refusals, a PowerShell name trap, and
whole runs over a stand-in for scripts/game-gate.ps1 that writes run.json and summary.json (no game, no game data)."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "game-abba.ps1")
PWSH = shutil.which("pwsh")

# Stands in for scripts\game-gate.ps1 in a made-up checkout: the same parameters, no game. It notes each call (the
# parameters it was given among them), copies "data" (a file named by the test's tag), and writes run.json and
# summary.json in the shapes of tools/game_gate.py (the fields tools/d3d12_ab_compare.py reads): A at 50 fps, B at
# 40, settings as the gate reads -More. stub.json, next to it, says how a run named there ends: FAIL (a failed
# verdict, exit 1), cut (summary.json cut short, exit 1), otherexe (another exe), othersettings (LEONIDA_X shows
# another value) or nofps (a PASS without a frame rate); any other run passes.
STUB_GATE = r"""param([Parameter(Position = 0)][string]$Verb, [string]$Game, [string]$Data, [string]$DataTemplate,
    [string]$Name, [string]$RunRoot, [string]$RunDir, [int]$WorldSeconds, [int]$MaxMinutes, [string]$More,
    [string]$PlayArgs, [string]$Python, [int]$StopPrivateMB, [int]$StopCommitLeftMB, [int]$StopOverBudgetSeconds)
$ErrorActionPreference = 'Stop'
$stub = Get-Content (Join-Path $PSScriptRoot 'stub.json') -Raw | ConvertFrom-Json -AsHashtable
$bound = ($PSBoundParameters.Keys | Sort-Object) -join ','
$stops = (@('StopPrivateMB', 'StopCommitLeftMB', 'StopOverBudgetSeconds') | Where-Object { $PSBoundParameters.ContainsKey($_) } |
    ForEach-Object { "$_=$($PSBoundParameters[$_])" }) -join ','
Add-Content (Join-Path $PSScriptRoot 'calls.txt') "$Name|$More|$PlayArgs|$bound|$stops"
New-Item -ItemType Directory -Force (Join-Path $RunDir 'data') | Out-Null
Set-Content (Join-Path $RunDir 'data' "$($stub.tag).txt") 'saves'
$how = if ($stub.runs.ContainsKey($Name)) { $stub.runs[$Name] } else { 'PASS' }
$exe = if ($how -eq 'otherexe') { '2' * 16 } else { '1' * 16 }
[ordered]@{ name = $Name; commit = 'abc1234'; exe_sha16 = $exe; play_args = $PlayArgs } |
    ConvertTo-Json | Set-Content (Join-Path $RunDir 'run.json')
$summary = Join-Path $RunDir 'summary.json'
if ($how -eq 'cut') { Set-Content $summary '{"run": {"exe_sha16": ' -NoNewline; exit 1 }
$settings = [ordered]@{}
foreach ($s in ($More -split ';' | Where-Object { $_ -match '=' })) { $k, $v = $s -split '=', 2; $settings[$k.Trim()] = $v.Trim() }
if ($how -eq 'othersettings') { $settings['LEONIDA_X'] = 'other' }
$fps = if ($how -eq 'nofps') { $null } elseif ($Name -match '-B(-retry\d+)?$') { 40.0 } else { 50.0 }
$result = if ($how -eq 'FAIL') { 'FAIL' } else { 'PASS' }
[ordered]@{ run = @{ exe_sha16 = $exe }; verdict = @{ result = $result }; settings = $settings
    times = @{ world_at_s = 80.0; warm_at_s = 90.0 }; fps = @{ median = $fps; draws_median = 4000 } } |
    ConvertTo-Json -Depth 4 | Set-Content $summary
exit $(if ($result -eq 'PASS') { 0 } else { 1 })
"""

# Stands in for -Python where one command of the comparator fails: everything else goes to this Python.
FAILING_COMMAND = '@echo off\r\nif /i "%~3"=="{command}" exit /b 3\r\n"{python}" %*\r\n'


# A terminal's colour and style sequences (ESC [ ... letter), which PowerShell puts around error text on some consoles.
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def unwrapped(err):
    """PowerShell's error text without colour sequences, and with the lines it wraps at the console width
    ("\n     | ") joined again."""
    return re.sub(r"\s*\n\s*\|\s?", " ", ANSI.sub("", err))


def pwsh_env():
    """The tests' environment for pwsh: NO_COLOR, so that its error text is plain wherever the tests run."""
    return dict(os.environ, NO_COLOR="1")


def real(path):
    """A folder's one spelling: the real path (a temporary folder may be given in its 8.3 short form, such as
    C:\\Users\\RUNNER~1, where the script's full paths have the long one), in the case the system compares in."""
    return os.path.normcase(os.path.realpath(path))


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


class Script(unittest.TestCase):
    def test_it_needs_powershell_7(self):
        # Windows PowerShell 5.1 would fail on it without a clear word: it says so before running anything.
        with open(SCRIPT, encoding="utf-8") as f:
            self.assertEqual(f.readline().strip(), "#Requires -Version 7.0")

    def test_no_variable_takes_a_parameters_name_in_another_case(self):
        # PowerShell names ignore case: a variable `$out` would be the `[string]$Out` parameter.
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        block = text[text.index("param("):text.index("\n)\n")]
        params = re.findall(r"\$(\w+)", block)
        self.assertIn("Out", params)
        for name in params:
            others = {m for m in re.findall(r"\$(\w+)\b", text) if m.lower() == name.lower() and m != name}
            self.assertFalse(others, f"${name} is also written {sorted(others)}")

    def test_the_checkout_check_uses_the_systems_separator(self):
        # A backslash written into the path would never match a checkout under PowerShell on another system.
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        starts = re.findall(r"\.StartsWith\(([^\n]*)", text)
        self.assertTrue(starts)
        for line in starts:
            self.assertNotIn("'\\'", line)
        self.assertIn("[IO.Path]::DirectorySeparatorChar", text)

    def test_files_are_written_beside_and_moved_over(self):
        # A file written in place is cut short for a moment (and for good if the run stops then): abba.json is
        # rewritten after every run. The move is not seen by a test run, so the text says it.
        with open(SCRIPT, encoding="utf-8") as f:
            text = f.read()
        body = text[text.index("function Write-TextFile"):]
        body = body[:body.index("\n}")]
        self.assertIn("[IO.File]::WriteAllText($part,", body)
        self.assertIn("[IO.File]::Move($part, $Path, $true)", body)
        self.assertNotIn("WriteAllText($Path", body)


@unittest.skipUnless(os.name == "nt" and PWSH, "needs Windows and pwsh")
class DryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="abba-test-", ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.realpath(self.tmp.name)  # the long path, as the script spells it

    def run_script(self, *args, out=None, game="G", template="T"):
        r = subprocess.run([PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, "-Game", game,
                            "-DataTemplate", template, "-Out", out or os.path.join(self.dir, "out"), "-Python",
                            sys.executable, "-DryRun", *args], capture_output=True, text=True, timeout=120,
                           env=pwsh_env())
        return r.returncode, r.stdout, unwrapped(r.stderr)

    def slots(self, out):
        return [re.match(r"(\d+) (\S+) ([AB]): (.*)$", line).groups() for line in out.splitlines()
                if re.match(r"\d+ ", line)]

    def test_one_exe_two_settings(self):
        code, out, err = self.run_script("-Data", os.path.join(self.dir, "data"), "-MoreA", "LEONIDA_X=0",
                                         "-MoreB", "LEONIDA_X=1", "-More", "LEONIDA_Y=2", "-Pairs", "4")
        self.assertEqual(code, 0, err)
        self.assertIn("mode: one exe, two settings; 11 runs, 4 pairs", out)
        slots = self.slots(out)
        self.assertEqual([(k, a) for _, k, a, _ in slots],
                         [("warm-up", "A"), ("warm-up", "B"), ("discarded", "A")] +
                         [("measured", a) for a in "ABBAABBA"])
        for _, _, arm, command in slots:
            self.assertIn(f"-More 'LEONIDA_Y=2;LEONIDA_X={'0' if arm == 'A' else '1'}'", command)
        then = [line for line in out.splitlines() if line.startswith("then: ")]
        self.assertEqual(len(then), 1)
        self.assertEqual(re.findall(r" ([AB]):", then[0]), list("ABBAABBA"))

    def test_the_plan_shows_the_memory_stops_given(self):
        code, out, err = self.run_script("-Data", os.path.join(self.dir, "data"), "-MoreA", "LEONIDA_X=0",
                                         "-MoreB", "LEONIDA_X=1", "-StopPrivateMB", "25000",
                                         "-StopOverBudgetSeconds", "0")
        self.assertEqual(code, 0, err)
        for _, _, _, command in self.slots(out):
            self.assertTrue(command.endswith(" -StopPrivateMB 25000 -StopOverBudgetSeconds 0"), command)
        code, out, err = self.run_script("-Data", os.path.join(self.dir, "data"), "-MoreA", "LEONIDA_X=0",
                                         "-MoreB", "LEONIDA_X=1")
        self.assertEqual(code, 0, err)
        self.assertNotIn("-Stop", out)

    def test_two_builds_run_their_own_gate_and_data(self):
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(os.path.join(a, "scripts"))
        os.makedirs(os.path.join(b, "scripts"))
        code, out, err = self.run_script("-CheckoutA", a, "-DataA", os.path.join(self.dir, "da"),
                                         "-CheckoutB", b, "-DataB", os.path.join(self.dir, "db"), "-Pairs", "3")
        self.assertEqual(code, 0, err)
        slots = self.slots(out)
        self.assertEqual([(k, arm) for _, k, arm, _ in slots],
                         [("warm-up", "A"), ("warm-up", "B"), ("discarded", "B"), ("discarded", "A")] +
                         [("measured", arm) for arm in "ABBAAB"])
        for _, _, arm, command in slots:
            checkout, data = (a, "da") if arm == "A" else (b, "db")
            self.assertTrue(os.path.normcase(command).startswith(real(os.path.join(checkout, "scripts", "game-gate.ps1"))),
                            command)
            self.assertIn(real(os.path.join(self.dir, data)), os.path.normcase(command))

    def test_refusals(self):
        same = os.path.join(self.dir, "d")
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(a)
        os.makedirs(b)
        one = ("-Data", same, "-MoreA", "LEONIDA_X=0")
        cases = [
            ("share their caches", ("-CheckoutA", a, "-CheckoutB", b, "-DataA", same, "-DataB", same)),
            # One folder spelled with an ending separator, or in another case (Windows), is still one folder.
            ("share their caches", ("-CheckoutA", a, "-CheckoutB", b, "-DataA", same, "-DataB", same + os.sep)),
            ("share their caches", ("-CheckoutA", a, "-CheckoutB", b, "-DataA", same, "-DataB", same.swapcase())),
            ("need -DataA and -DataB", ("-CheckoutA", a, "-CheckoutB", b)),
            ("the arms would be the same", ("-Data", same)),
            ("-Pairs is 3 or more", ("-Data", same, "-MoreB", "LEONIDA_X=1", "-Pairs", "1")),
            # 2 pairs are 2 runs a side: no comparison could come of them, so nothing runs.
            ("-Pairs is 3 or more", ("-Data", same, "-MoreB", "LEONIDA_X=1", "-Pairs", "2")),
            ("-Retry is 0 or more", ("-Data", same, "-MoreB", "LEONIDA_X=1", "-Retry", "-1")),
            # What the runtime's settings line can never show, so that no run of the arm could pass its check.
            ("-MoreB: item 1 (LEONIDA_X) has a space in a value the line shows", one + ("-MoreB", "LEONIDA_X=a b")),
            ("-MoreB: item 1's name is not LEONIDA_", one + ("-MoreB", "leonida_x=1")),
            ("-MoreB: item 2 is not NAME=value", one + ("-MoreB", "LEONIDA_Y=1;LEONIDA_X")),
            ("-MoreA: item 1 (LEONIDA_X) is longer than the 120 characters", ("-Data", same, "-MoreA",
                                                                               "LEONIDA_X=" + "1" * 121)),
        ]
        for message, args in cases:
            code, _out, err = self.run_script(*args)
            self.assertNotEqual(code, 0, args)
            self.assertIn(message, err)

    def test_a_value_the_line_hides_is_an_arm(self):
        # Per-arm DLL folders: shown as "<hidden, N chars>", which the check takes as shown, however long or spaced.
        code, out, err = self.run_script("-Data", os.path.join(self.dir, "data"),
                                         "-MoreA", "LEONIDA_DLSS_DIR=C:\\Program Files\\NVIDIA",
                                         "-MoreB", "LEONIDA_DLSS_DIR=D:\\" + "dlss\\" * 30, "-Pairs", "3")
        self.assertEqual(code, 0, err)
        self.assertIn("mode: one exe, two settings; 9 runs, 3 pairs", out)

    def test_no_checkout_is_inside_the_output(self):
        # A checkout at <Out>\runs\a would go with a re-run's clean-up.
        out = os.path.join(self.dir, "out")
        a, b = os.path.join(out, "runs", "a"), os.path.join(self.dir, "b")
        os.makedirs(os.path.join(a, "scripts"))
        os.makedirs(os.path.join(b, "scripts"))
        code, _out, err = self.run_script("-CheckoutA", a, "-DataA", os.path.join(self.dir, "da"), "-CheckoutB", b,
                                          "-DataB", os.path.join(self.dir, "db"), out=out)
        self.assertNotEqual(code, 0)
        self.assertIn("a checkout is inside -Out", err)

    def test_the_output_is_not_in_a_checkout(self):
        for root in (ROOT, ROOT.swapcase()):  # Windows paths ignore case
            code, out, err = self.run_script("-Data", "D", "-MoreB", "LEONIDA_X=1", out=os.path.join(root, "abba-out"))
            self.assertNotEqual(code, 0, out)
            self.assertIn("-Out is inside a checkout", err)

    def test_two_builds_keep_the_output_out_of_the_runners_checkout_too(self):
        # Neither arm's checkout is this one, where the runner lives: its tree is no place for runs either.
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(os.path.join(a, "scripts"))
        os.makedirs(os.path.join(b, "scripts"))
        code, out, err = self.run_script("-CheckoutA", a, "-DataA", os.path.join(self.dir, "da"), "-CheckoutB", b,
                                         "-DataB", os.path.join(self.dir, "db"), "-Pairs", "3",
                                         out=os.path.join(ROOT, "abba-out"))
        self.assertNotEqual(code, 0, out)
        self.assertIn("-Out is inside a checkout", err)

    def test_the_output_is_apart_from_the_game_the_template_and_the_data(self):
        # A re-run deletes what the runner wrote in -Out: -Out is none of those folders, in none, and holds none.
        out = os.path.join(self.dir, "out")
        for flag, key in (("-Game", "game"), ("-DataTemplate", "template"), ("-Data", "data")):
            for relation in ("the same", "inside", "around"):
                folders = {k: os.path.join(self.dir, k) for k in ("game", "template", "data")}
                where = out
                if relation == "the same":
                    where = folders[key]
                elif relation == "inside":
                    where = os.path.join(folders[key], "out")
                else:
                    folders[key] = os.path.join(out, key)
                code, _out, err = self.run_script("-Data", folders["data"], "-MoreB", "LEONIDA_X=1", out=where,
                                                  game=folders["game"], template=folders["template"])
                self.assertNotEqual(code, 0, (flag, relation))
                self.assertIn(f"-Out and {flag} are one folder", err)
        # In another case (Windows), and a build's own data folder.
        data = os.path.join(self.dir, "data")
        code, _out, err = self.run_script("-Data", data, "-MoreB", "LEONIDA_X=1", out=data.swapcase())
        self.assertIn("-Out and -Data are one folder", err)
        a, b = os.path.join(self.dir, "a"), os.path.join(self.dir, "b")
        os.makedirs(a)
        os.makedirs(b)
        code, _out, err = self.run_script("-CheckoutA", a, "-DataA", os.path.join(self.dir, "da"), "-CheckoutB", b,
                                          "-DataB", os.path.join(out, "db"), out=out)
        self.assertIn("-Out and -DataB are one folder", err)


@unittest.skipUnless(os.name == "nt" and PWSH, "needs Windows and pwsh")
class StubGate(unittest.TestCase):
    """Whole runs, one exe and two settings at 3 pairs: the stand-in gate is both arms' scripts\\game-gate.ps1."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="abba-stub-", ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = os.path.realpath(self.tmp.name)  # the long path, as the script spells it
        self.checkout = os.path.join(self.dir, "checkout")
        os.makedirs(os.path.join(self.checkout, "scripts"))
        self.gate = os.path.join(self.checkout, "scripts", "game-gate.ps1")
        write(self.gate, STUB_GATE)
        self.folders = {k: os.path.join(self.dir, k) for k in ("game", "template", "data")}
        for folder in self.folders.values():
            os.makedirs(folder)
        self.out = os.path.join(self.dir, "out")

    def run_abba(self, tag, ends=None, python=sys.executable, opts=None):
        """(the runner's result, the stand-in gate's calls as dicts); opts change or (None) drop an argument."""
        write(os.path.join(self.checkout, "scripts", "stub.json"), json.dumps({"tag": tag, "runs": ends or {}}))
        calls = os.path.join(self.checkout, "scripts", "calls.txt")
        if os.path.exists(calls):
            os.remove(calls)
        args = {"-Game": self.folders["game"], "-DataTemplate": self.folders["template"], "-Out": self.out,
                "-Data": self.folders["data"], "-CheckoutA": self.checkout, "-CheckoutB": self.checkout,
                "-More": "LEONIDA_Y=2", "-MoreA": "LEONIDA_X=0", "-MoreB": "LEONIDA_X=1",
                "-PlayArgs": "-SeriesS -NoFrameGen", "-Pairs": "3", "-MaxMinutes": "30", "-Python": python}
        args.update(opts or {})
        command = [PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT]
        for name, value in args.items():
            if value is not None:
                command += [name, value]
        r = subprocess.run(command, capture_output=True, text=True, timeout=600, env=pwsh_env())
        made = []
        if os.path.exists(calls):
            with open(calls, encoding="utf-8") as f:
                for line in f.read().splitlines():
                    name, more, play, bound, stops = line.split("|")
                    made.append({"name": name, "more": more, "play": play, "bound": bound.split(","),
                                 "stops": dict(s.split("=") for s in stops.split(",") if s)})
        return r, made

    def read_json(self, name):
        with open(os.path.join(self.out, name), encoding="utf-8") as f:
            return json.load(f)

    def assert_compared(self, r):
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        c = self.read_json("comparison.json")
        self.assertEqual([(run["arm"], run["left_out"]) for run in c["runs"]], [(arm, None) for arm in "ABBAAB"])
        self.assertEqual(c["verdict"], "B slower")  # 25 ms a frame against 20
        with open(os.path.join(self.out, "comparison.txt"), encoding="utf-8") as f:
            self.assertIn("verdict: B slower", f.read())

    def left_out(self):
        return [(run["folder"], run["left_out"]) for run in self.read_json("abba.json")["runs"] if run["left_out"]]

    def test_a_failed_run_is_left_out_and_its_slot_runs_again(self):
        r, made = self.run_abba("first", {"06-measured-B": "FAIL"})
        self.assert_compared(r)
        self.assertEqual([call["name"] for call in made],
                         ["01-warm-up-A", "02-warm-up-B", "03-discarded-A", "04-measured-A", "05-measured-B",
                          "06-measured-B", "06-measured-B-retry1", "07-measured-A", "08-measured-A", "09-measured-B"])
        for call in made:
            self.assertEqual(call["more"], "LEONIDA_Y=2;LEONIDA_X=" + ("1" if re.search(r"-B(-retry\d+)?$", call["name"]) else "0"))
            self.assertEqual(call["play"], "-SeriesS -NoFrameGen")
        with open(os.path.join(self.out, "runs", "06-measured-B", "ab-excluded.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "gate FAIL\n")
        self.assertEqual(self.left_out(), [("06-measured-B", "gate FAIL")])
        # The record holds the arms' inputs, enough to run them again.
        record = self.read_json("abba.json")
        self.assertEqual(len(record["runs"]), 10)
        self.assertEqual({k: record[k] for k in ("schema", "more", "more_a", "more_b", "play_args", "world_seconds",
                                                 "max_minutes", "retry", "pairs", "builds")},
                         {"schema": "leonida-abba-run/1", "more": "LEONIDA_Y=2", "more_a": "LEONIDA_X=0",
                          "more_b": "LEONIDA_X=1", "play_args": "-SeriesS -NoFrameGen", "world_seconds": 300,
                          "max_minutes": 30, "retry": 1, "pairs": 3, "builds": False})
        paths = {"game": self.folders["game"], "data_template": self.folders["template"], "checkout_a": self.checkout,
                 "checkout_b": self.checkout, "data_a": self.folders["data"], "data_b": self.folders["data"]}
        self.assertEqual({k: real(record[k]) for k in paths}, {k: real(v) for k, v in paths.items()})
        self.assertEqual({(run["exe"], run["commit"]) for run in record["runs"]}, {("1" * 16, "abc1234")})
        # What the runner writes is LF text with one final newline (CONTRIBUTING).
        for name in ("abba.json", "comparison.txt", "comparison.json", os.path.join("runs", "06-measured-B", "ab-excluded.txt")):
            with open(os.path.join(self.out, name), "rb") as f:
                data = f.read()
            self.assertNotIn(b"\r", data, name)
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"), name)
            self.assertTrue(data.endswith(b"\n") and not data.endswith(b"\n\n"), name)
        # Each was written beside itself and moved over: no part is left.
        parts = [os.path.join(base, n) for base, _dirs, names in os.walk(self.out) for n in names if n.endswith(".part")]
        self.assertEqual(parts, [])

    def test_the_memory_stops_given_go_to_every_gate_run(self):
        # On a 16 GB PC the gate's default private-bytes cap is under what the title holds: without these the measured
        # runs fail their gate and there is never a comparison. Given here, each gate run of both arms gets them, a
        # negative -StopCommitLeftMB too (the gate's "work it out"), and the record keeps them as given.
        stops = {"-StopPrivateMB": "25000", "-StopCommitLeftMB": "-1", "-StopOverBudgetSeconds": "0"}
        r, made = self.run_abba("first", opts=stops)
        self.assert_compared(r)
        self.assertEqual(len(made), 9)
        for call in made:
            self.assertEqual(call["stops"], {"StopPrivateMB": "25000", "StopCommitLeftMB": "-1",
                                             "StopOverBudgetSeconds": "0"}, call["name"])
        self.assertEqual(self.read_json("abba.json")["memory_stops"],
                         {"StopPrivateMB": 25000, "StopCommitLeftMB": -1, "StopOverBudgetSeconds": 0})
        # Only those given: one alone goes alone, and the gate keeps its own default for the other two.
        r, made = self.run_abba("second", opts={"-StopPrivateMB": "25000"})
        self.assert_compared(r)
        self.assertEqual({tuple(call["stops"].items()) for call in made}, {(("StopPrivateMB", "25000"),)})
        self.assertEqual(self.read_json("abba.json")["memory_stops"], {"StopPrivateMB": 25000})

    def test_without_memory_stops_the_gate_keeps_its_defaults(self):
        r, made = self.run_abba("first")
        self.assert_compared(r)
        for call in made:
            self.assertEqual(call["stops"], {}, call["name"])
            self.assertFalse({"StopPrivateMB", "StopCommitLeftMB", "StopOverBudgetSeconds"} & set(call["bound"]))
        self.assertEqual(self.read_json("abba.json")["memory_stops"], {})

    def test_a_run_into_the_same_out_starts_clean(self):
        # The first run leaves 06-measured-B out; in the second it passes and must count, with nothing kept from the
        # first: no exclusion, no retry folder, no data copy.
        r, _made = self.run_abba("first", {"06-measured-B": "FAIL"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r, made = self.run_abba("second")
        self.assert_compared(r)
        self.assertEqual(len(made), 9)
        runs = os.path.join(self.out, "runs")
        self.assertEqual(sorted(os.listdir(runs)), sorted(call["name"] for call in made))
        self.assertFalse(os.path.exists(os.path.join(runs, "06-measured-B", "ab-excluded.txt")))
        for name in os.listdir(runs):
            self.assertEqual(os.listdir(os.path.join(runs, name, "data")), ["second.txt"], name)
        self.assertEqual(self.left_out(), [])

    def test_a_re_run_deletes_only_what_the_runner_wrote(self):
        # Another file in -Out stays; the earlier comparison goes even when the new run stops before its own; the
        # record of the new run is there as far as it went.
        r, _made = self.run_abba("first")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        write(os.path.join(self.out, "notes.txt"), "mine\n")
        r, made = self.run_abba("second", {"01-warm-up-A": "FAIL"})
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(len(made), 1)
        self.assertEqual(sorted(os.listdir(self.out)), ["abba.json", "notes.txt", "runs"])
        self.assertEqual(os.listdir(os.path.join(self.out, "runs")), ["01-warm-up-A"])
        self.assertEqual([run["folder"] for run in self.read_json("abba.json")["runs"]], ["01-warm-up-A"])

    def test_an_out_the_runner_did_not_write_is_refused_and_kept(self):
        # Without an abba.json of its own, what -Out holds is someone else's: nothing is deleted and nothing runs.
        held = [
            (os.path.join("runs", "other-tool", "keep.txt"), "keep\n", "(no abba.json of this runner)"),
            ("abba.json", json.dumps({"schema": "another-tool/1"}), "(no readable abba.json of this runner)"),
            ("abba.json", '{"schema": "leonida-abba-run/1", "runs": [', "(no readable abba.json of this runner)"),
            ("comparison.txt", "keep\n", "(no abba.json of this runner)"),
        ]
        for name, text, whose in held:
            shutil.rmtree(self.out, ignore_errors=True)
            os.makedirs(os.path.dirname(os.path.join(self.out, name)), exist_ok=True)
            write(os.path.join(self.out, name), text)
            r, made = self.run_abba("refused")
            self.assertNotEqual(r.returncode, 0, name)
            self.assertIn(f"that this runner did not write {whose}", unwrapped(r.stderr))
            self.assertEqual(made, [], name)
            with open(os.path.join(self.out, name), encoding="utf-8") as f:
                self.assertEqual(f.read(), text, name)

    def test_nothing_is_deleted_before_every_folder_and_gate_is_there(self):
        r, _made = self.run_abba("first")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        before = sorted(os.listdir(os.path.join(self.out, "runs")))
        moved = self.gate + ".away"
        cases = [("no scripts\\game-gate.ps1 in", self.gate)] + [
            (f"{flag} is not a folder", self.folders[key])
            for flag, key in (("-Game", "game"), ("-DataTemplate", "template"), ("-Data", "data"))]
        for message, path in cases:
            os.rename(path, moved)
            try:
                r, made = self.run_abba("refused")
            finally:
                os.rename(moved, path)
            self.assertNotEqual(r.returncode, 0, message)
            self.assertIn(message, unwrapped(r.stderr))
            self.assertEqual(made, [], message)
            self.assertEqual(sorted(os.listdir(os.path.join(self.out, "runs"))), before, message)
            self.assertEqual(self.read_json("comparison.json")["verdict"], "B slower", message)

    def test_a_gate_without_the_memory_stops_given_is_refused_before_any_run(self):
        # A checkout older than the gate's memory stops: refused up front, not at its arm's first run.
        r, _made = self.run_abba("first")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        before = sorted(os.listdir(os.path.join(self.out, "runs")))
        with open(self.gate, encoding="utf-8") as f:
            gate = f.read()
        with open(os.path.join(self.out, "comparison.json"), encoding="utf-8") as f:
            comparison = f.read()
        # The name in a comment or a variable is not a parameter: only the param block counts.
        write(self.gate, gate.replace(", [int]$StopOverBudgetSeconds", "") +
              "\n# $StopOverBudgetSeconds is not a parameter here\n$StopOverBudgetSeconds = 1\n")
        r, made = self.run_abba("refused", opts={"-StopPrivateMB": "25000", "-StopOverBudgetSeconds": "0"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("has no -StopOverBudgetSeconds", unwrapped(r.stderr))
        self.assertEqual(made, [])
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "runs"))), before)
        with open(os.path.join(self.out, "comparison.json"), encoding="utf-8") as f:
            self.assertEqual(f.read(), comparison)
        write(self.gate, gate)
        # Stops it has are fine.
        r, made = self.run_abba("first", opts={"-StopPrivateMB": "25000"})
        self.assert_compared(r)

    def test_a_cut_summary_is_left_out_and_its_slot_runs_again(self):
        # A gate stopped while writing summary.json: the comparator cannot read it, so the run is left out and retried.
        r, made = self.run_abba("cut", {"04-measured-A": "cut"})
        self.assert_compared(r)
        self.assertIn("04-measured-A-retry1", [call["name"] for call in made])
        self.assertEqual(self.left_out(), [("04-measured-A", "unreadable summary")])

    def test_runs_that_measure_something_else_are_left_out_and_run_again(self):
        # Another exe than the arm's first run's, the arm's setting showing another value, a PASS without a frame rate.
        r, made = self.run_abba("other", {"04-measured-A": "otherexe", "05-measured-B": "othersettings",
                                          "07-measured-A": "nofps"})
        self.assert_compared(r)
        self.assertEqual(self.left_out(), [("04-measured-A", "another exe than its arm's first run"),
                                           ("05-measured-B", "LEONIDA_X shows another value"),
                                           ("07-measured-A", "no frame rate")])
        self.assertEqual(len(made), 12)

    def test_empty_settings_and_play_arguments_are_not_passed_to_the_gate(self):
        # PowerShell 7.0 to 7.2 drop an empty argument to a program: the gate would take the next name for its value.
        r, made = self.run_abba("empty", opts={"-More": None, "-MoreA": None, "-PlayArgs": None})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(made), 9)
        for call in made:
            self.assertNotIn("PlayArgs", call["bound"], call["name"])
            self.assertEqual("More" in call["bound"], call["name"].endswith("-B"), call["name"])

    def test_a_failed_warm_up_or_discarded_run_stops_at_once(self):
        for slot, count in (("01-warm-up-A", 1), ("02-warm-up-B", 2), ("03-discarded-A", 3)):
            r, made = self.run_abba("stop", {slot: "FAIL"})
            self.assertNotEqual(r.returncode, 0, slot)
            self.assertIn(f"{slot} failed its gate", unwrapped(r.stderr))
            self.assertEqual(len(made), count, slot)
            self.assertFalse(os.path.exists(os.path.join(self.out, "comparison.json")), slot)
            # The record says what ran before the stop.
            self.assertEqual([run["folder"] for run in self.read_json("abba.json")["runs"]][-1], slot)

    def test_a_failed_comparator_is_not_read_and_exits_non_zero(self):
        # `check` failing on the first measured run stops there; `abba` failing at the end writes no comparison.
        for command, count in (("check", 4), ("abba", 9)):
            wrapper = os.path.join(self.dir, f"python-{command}-fails.cmd")
            write(wrapper, FAILING_COMMAND.format(command=command, python=sys.executable))
            r, made = self.run_abba("first", python=wrapper)
            self.assertNotEqual(r.returncode, 0, r.stdout)
            self.assertIn(f"{command} failed", unwrapped(r.stderr))
            self.assertEqual(len(made), count, command)
            self.assertEqual(len(self.read_json("abba.json")["runs"]), count, command)
            for name in ("comparison.json", "comparison.txt"):
                self.assertFalse(os.path.exists(os.path.join(self.out, name)), name)

    def test_too_few_runs_left_exits_non_zero_with_the_reason(self):
        # Every B run fails, first try and retry alike: no comparison is possible, and comparison.txt says so. Each
        # slot keeps its place, left out, so the order stays A B B A A B.
        ends = {f"{i:02d}-measured-B{retry}": "FAIL" for i in (5, 6, 9) for retry in ("", "-retry1")}
        r, _made = self.run_abba("few", ends)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        c = self.read_json("comparison.json")
        self.assertEqual(c["verdict"], "not enough runs")
        self.assertEqual([(run["arm"], run["left_out"]) for run in c["runs"]],
                         [(arm, "excluded: gate FAIL" if arm == "B" else None) for arm in "ABBAAB"])
        with open(os.path.join(self.out, "comparison.txt"), encoding="utf-8") as f:
            self.assertIn("verdict: not enough runs", f.read())


if __name__ == "__main__":
    unittest.main()

"""Arguments the launchers quote for a Windows command line come back intact (GAME-GATE-START-QUOTING).

`start` builds one Windows command line for the detached supervisor (Win32_Process Create), quoting each value with
the script's own `$quote`. Windows reads it back by CommandLineToArgvW's rules, where backslashes in front of a quote
escape it: a folder such as `D:\\runs\\` must not swallow its closing quote and the arguments after it. The test runs
the script's `$quote` line on awkward values and parses the joined line back with CommandLineToArgvW itself.
d3d12/scripts/play-nvidia.ps1 quotes the button-prompt tool's arguments (-PcGlyphs among them) by the same rules.

    python -I tests/test_game_gate_start_quoting.py

Windows only (the gate and the parser are Windows'); no game files.
"""
import ctypes
import json
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "game-gate.ps1"
NVIDIA = ROOT / "d3d12" / "scripts" / "play-nvidia.ps1"
POWERSHELL = shutil.which("powershell.exe")

VALUES = [
    "D:\\runs\\",                                # a folder typed with its last backslash
    "C:\\Program Files\\x",                      # a space
    "D:\\two\\\\",                               # two backslashes at the end
    'LEONIDA_X=1;LEONIDA_Y="a b"',               # -More with quotes
    '-Note "C:\\dir\\" -Other',                  # -PlayArgs with a quoted folder ending in a backslash
    'a\\"b',                                     # a backslash in front of a quote inside
    "",                                          # an empty value
    "plain",
]


def argv(line: str) -> list:
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    free = ctypes.windll.kernel32.LocalFree
    free.argtypes = [ctypes.c_void_p]
    count = ctypes.c_int()
    words = parse(line, ctypes.byref(count))
    if not words:
        raise ctypes.WinError()
    try:
        return [words[i] for i in range(count.value)]
    finally:
        free(ctypes.cast(words, ctypes.c_void_p))


def quoted_line(quote_each: str) -> str:
    """The values joined after `prog.exe -Arg`, each passed through `quote_each` (PowerShell text that turns $_ into
    one argument's text)."""
    command = (
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
        "$values = $env:TEST_VALUES | ConvertFrom-Json\n"
        "@('prog.exe'; foreach ($v in $values) { '-Arg'; $v | ForEach-Object { " + quote_each + " } }) -join ' '\n"
    )
    res = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        env={**os.environ, "TEST_VALUES": json.dumps(VALUES)},
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
    )
    if res.returncode:
        raise AssertionError(res.stderr)
    return res.stdout.strip().splitlines()[-1]


@unittest.skipUnless(os.name == "nt" and POWERSHELL, "Windows PowerShell launchers")
class StartQuotingTests(unittest.TestCase):
    def expect(self, line: str):
        expected = ["prog.exe"]
        for value in VALUES:
            expected += ["-Arg", value]
        self.assertEqual(argv(line), expected, line)

    def test_the_gate_start_hands_each_value_back_as_one_argument(self):
        quote = next(line.strip() for line in GATE.read_text(encoding="utf-8-sig").splitlines()
                     if line.strip().startswith("$quote = {"))
        self.expect(quoted_line(quote + "; & $quote $_"))

    def test_the_glyph_tools_arguments_come_back_as_given(self):
        # play-nvidia.ps1 quotes the button-prompt tool's arguments (its -PcGlyphs folder among them) when they need
        # it; the `if ... else { $_ }` that does it, run on each value.
        each = re.search(r"if \(\$_ -match .*? else \{ \$_ \}", NVIDIA.read_text(encoding="utf-8-sig")).group(0)
        self.expect(quoted_line(each))


if __name__ == "__main__":
    unittest.main(verbosity=2)

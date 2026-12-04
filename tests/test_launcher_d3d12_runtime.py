"""tools/leonida_launcher.py: the Settings page's Direct3D 12 runtime choice (LAUNCHER-D3D12-RUNTIME). No game data,
no network: get-d3d12.ps1 is read, and run only up to its version check.

    python -I tests/test_launcher_d3d12_runtime.py -v
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402

SCRIPT = """param(
    [string]$Version = '1.614.1',
    [string]$To = ''
)
switch ($Version) {
    '1.614.1' {
        # tested in game: PASS (RTX 4070 Laptop, 2026-12-03)
        $core = 'AA'
    }
    '1.621.0' {
        # experimental: present_gap FAIL on RTX 3090
        $core = 'BB'
    }
    '1.700.0' {
        $core = 'CC'
    }
    default { throw "Unsupported" }
}
"""


def block(version, marker=""):
    return f"    '{version}' {{\n" + (f"        {marker}\n" if marker else "") + "        $core = 'XX'\n    }\n"


def script(*blocks, default="1.614.1"):
    return (f"param(\n    [string]$Version = '{default}'\n)\nswitch ($Version) {{\n" + "".join(blocks) +
            "    default { throw 'Unsupported' }\n}\n")


def kinds(entries):
    return [(e["version"], e["kind"]) for e in entries]


def fixed_file_info(major, minor, build, private):
    """A few bytes holding a VS_FIXEDFILEINFO with that file version (what dll_file_version reads)."""
    most, least = (major << 16) | minor, (build << 16) | private
    return (b"\0" * 32 + b"\xbd\x04\xef\xfe" + (0x10000).to_bytes(4, "little") + most.to_bytes(4, "little") +
            least.to_bytes(4, "little") + b"\0" * 32)


class MarkerTests(unittest.TestCase):
    def test_versions_and_markers_from_the_script(self):
        entries = launcher.agility_entries(SCRIPT)
        self.assertEqual(kinds(entries), [("1.614.1", "tested"), ("1.621.0", "experimental"), ("1.700.0", "")])
        self.assertEqual(launcher.agility_versions(SCRIPT), ["1.614.1", "1.621.0", "1.700.0"])
        # Unmarked versions stay out of the menu; experimental ones come after the tested ones.
        self.assertEqual([e["version"] for e in launcher.d3d12_menu(entries)], ["1.614.1", "1.621.0"])
        self.assertEqual(launcher.agility_entries(""), [])

    def test_the_default_comes_first_and_a_marker_must_open_the_block(self):
        text = script(block("1.600.0", "# tested in game: PASS"), block("1.614.1", "# tested in game: PASS"))
        self.assertEqual(launcher.agility_versions(text), ["1.614.1", "1.600.0"])
        late = "    '1.614.1' {\n        $core = 'XX'\n        # tested in game: PASS\n    }\n"
        self.assertEqual(kinds(launcher.agility_entries(script(late))), [("1.614.1", "")])
        self.assertEqual(kinds(launcher.agility_entries(script(block("1.614.1", "# tested in game: FAIL")))),
                         [("1.614.1", "")])

    def test_recommended_first_and_only_one(self):
        text = script(block("1.614.1", "# tested in game: PASS"), block("1.621.0", "# experimental: x"),
                      block("1.619.0", "# recommended (RTX 4070 Laptop)"), block("1.618.0", "# recommended"),
                      block("1.722.1-preview", "# preview: needs Windows Developer Mode"))
        menu = launcher.d3d12_menu(launcher.agility_entries(text))
        self.assertEqual(kinds(menu), [("1.619.0", "recommended"), ("1.614.1", "tested"), ("1.618.0", "tested"),
                                       ("1.621.0", "experimental"), ("1.722.1-preview", "preview")])
        labels = [c["label"] for c in launcher.d3d12_choices(26100, launcher.agility_entries(text), True)]
        self.assertEqual(sum("(recommended)" in label for label in labels), 1)
        # Defaults unchanged: Windows on 11, the script's default (tested) on 10, even with a recommended one.
        self.assertEqual(launcher.d3d12_default(26100, launcher.agility_entries(text)), "windows")
        self.assertEqual(launcher.d3d12_default(19045, launcher.agility_entries(text)), "1.614.1")

    def test_no_recommended_version(self):
        labels = [c["label"] for c in launcher.d3d12_choices(26100, launcher.agility_entries(SCRIPT))]
        self.assertFalse(any("recommended" in label for label in labels))

    def test_one_preview_listed_last(self):
        text = script(block("1.722.1-preview", "# preview: needs Windows Developer Mode"),
                      block("1.723.0-preview", "# preview: needs Windows Developer Mode"),
                      block("1.614.1", "# tested in game: PASS"), block("1.621.0", "# experimental: x"))
        menu = launcher.d3d12_menu(launcher.agility_entries(text))
        self.assertEqual([e["version"] for e in menu], ["1.614.1", "1.621.0", "1.722.1-preview"])

    def test_the_repository_script(self):
        text = (ROOT / "d3d12" / "scripts" / "get-d3d12.ps1").read_text(encoding="utf-8")
        entries = launcher.agility_entries(text)
        self.assertEqual(entries[0], {"version": "1.614.1", "kind": "tested"})
        self.assertIn({"version": "1.621.0", "kind": "experimental"}, entries)
        self.assertEqual(launcher.d3d12_default(19045, entries), "1.614.1")


class ChoiceTests(unittest.TestCase):
    entries = launcher.agility_entries(SCRIPT)

    def test_windows_11(self):
        self.assertEqual([(c["value"], c["label"]) for c in launcher.d3d12_choices(22000, self.entries)],
                         [("windows", "Windows (built in)"), ("1.614.1", "Agility SDK 1.614.1"),
                          ("1.621.0", "Agility SDK 1.621.0 (experimental)")])
        self.assertEqual(launcher.d3d12_default(26100, self.entries), "windows")

    def test_windows_10(self):
        self.assertEqual([c["value"] for c in launcher.d3d12_choices(21999, self.entries)], ["1.614.1", "1.621.0"])
        self.assertEqual(launcher.d3d12_default(19045, self.entries), "1.614.1")
        # Nothing marked as tested: 1.614.1 all the same, never an experimental or unmarked one.
        unmarked = launcher.agility_entries(script(block("1.621.0", "# experimental: x"), block("1.700.0"),
                                                   default="1.700.0"))
        self.assertEqual(launcher.d3d12_default(19045, unmarked), "1.614.1")
        self.assertEqual(launcher.d3d12_default(19045, []), "1.614.1")

    def test_preview_needs_developer_mode(self):
        entries = launcher.agility_entries(script(block("1.614.1", "# tested in game: PASS"),
                                                  block("1.722.1-preview", "# preview: needs Developer Mode")))
        off = launcher.d3d12_choices(26100, entries, developer_mode=False)[-1]
        on = launcher.d3d12_choices(26100, entries, developer_mode=True)[-1]
        self.assertEqual(off["label"], "Agility SDK 1.722.1-preview (preview, needs Developer Mode)")
        self.assertFalse(off["enabled"])
        self.assertTrue(on["enabled"])
        self.assertEqual(launcher.d3d12_action("1.722.1-preview"), ("fetch", "1.722.1-preview"))

    def test_warnings(self):
        self.assertIn("RTX 3090", launcher.d3d12_warning("experimental"))
        self.assertIn("Preview", launcher.d3d12_warning("preview"))
        self.assertEqual(launcher.d3d12_warning("tested"), "")
        self.assertEqual(launcher.d3d12_warning("recommended"), "")

    def test_developer_mode_is_read_from_either_key(self):
        def reader(values):
            def read(key, name):
                self.assertEqual(name, "AllowDevelopmentWithoutDevLicense")
                if key not in values:
                    raise OSError("no key")
                return values[key]
            return read
        unlock, policy = launcher.DEVELOPER_MODE_KEYS
        self.assertFalse(launcher.developer_mode(reader({})))
        self.assertFalse(launcher.developer_mode(reader({unlock: 0})))
        self.assertTrue(launcher.developer_mode(reader({unlock: 1})))
        self.assertTrue(launcher.developer_mode(reader({unlock: 0, policy: 1})))

    def test_folder_action(self):
        self.assertEqual(launcher.d3d12_action("windows"), ("remove", ""))
        self.assertEqual(launcher.d3d12_action("1.621.0"), ("fetch", "1.621.0"))
        repo = os.path.join("C:\\", "copy-beta")
        self.assertEqual(launcher.d3d12_folder(repo), os.path.join(repo, "d3d12", "target", "diag", "D3D12"))
        command = launcher.d3d12_command(repo, "1.621.0")
        self.assertEqual(command[-3:], [os.path.join(repo, "d3d12", "scripts", "get-d3d12.ps1"), "-Version",
                                        "1.621.0"])
        self.assertEqual(command[:2], ["powershell", "-NoProfile"])

    def test_choice_on_disk(self):
        versions = ["1.614.1", "1.621.0"]
        self.assertEqual(launcher.d3d12_on_disk("", versions), "windows")
        self.assertEqual(launcher.d3d12_on_disk("1.614.1", versions), "1.614.1")
        self.assertEqual(launcher.d3d12_on_disk("1.621.3", versions), "1.621.0")
        self.assertEqual(launcher.d3d12_on_disk("1.700.0", versions), "1.700.0")

    def test_saved_per_copy(self):
        settings = dict(launcher.DEFAULTS)
        self.assertEqual(launcher.d3d12_saved(settings, "main"), "")
        settings["d3d12_runtime"] = launcher.d3d12_store(settings, "main", "windows")
        settings["d3d12_runtime"] = launcher.d3d12_store(settings, "beta", "1.621.0")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "launcher.json")
            launcher.save_settings(settings, path)
            loaded = launcher.load_settings(path)
        self.assertEqual(launcher.d3d12_saved(loaded, "main"), "windows")
        self.assertEqual(launcher.d3d12_saved(loaded, "beta"), "1.621.0")
        for bad in ("x", "[1]", json.dumps({"main": 3})):
            self.assertEqual(launcher.d3d12_saved({"d3d12_runtime": bad}, "main"), "")


class StatusTests(unittest.TestCase):
    def test_file_version(self):
        self.assertEqual(launcher.dll_file_version(fixed_file_info(1, 614, 1, 0)), "1.614.1")
        self.assertEqual(launcher.dll_file_version(fixed_file_info(10, 0, 26100, 10068)), "10.0.26100.10068")
        self.assertEqual(launcher.dll_file_version(b"MZ no version"), "")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "D3D12Core.dll")
            Path(path).write_bytes(fixed_file_info(1, 621, 0, 0))
            self.assertEqual(launcher.file_version(path), "1.621.0")
            self.assertEqual(launcher.file_version(os.path.join(tmp, "none.dll")), "")

    def test_last_start_from_the_log(self):
        line = "C:\\m\\d3d12\\target\\diag\\D3D12\\D3D12Core.dll is the D3D12 Agility SDK 1.621: asking Windows " \
               "for that version.\n"
        self.assertEqual(launcher.d3d12_from_log("x\n" + line + "y\n"), "1.621")
        self.assertEqual(launcher.d3d12_from_log("nothing about it\n"), "")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(launcher.newest_play_log(tmp), "")
            old, new = os.path.join(tmp, "play-1.log"), os.path.join(tmp, "play-2.log")
            Path(old).write_text("old\n", encoding="utf-8")
            Path(new).write_text(line, encoding="utf-8")
            os.utime(old, (1, 1))
            self.assertEqual(launcher.d3d12_from_log(launcher.newest_play_log(tmp)), "1.621")
            self.assertEqual(launcher.newest_play_log(os.path.join(tmp, "missing")), "")

    def test_status_line(self):
        self.assertEqual(launcher.d3d12_status("1.621.0", "1.621", "", 26100), "Last start: Agility 1.621")
        self.assertEqual(launcher.d3d12_status("1.614.1", "", "", 26100),
                         "D3D12 folder: Agility 1.614.1 (the runtime logs this only for test versions)")
        self.assertEqual(launcher.d3d12_status("", "", "10.0.26100.10068", 26100),
                         "No D3D12 folder: Windows' own runtime (built in 10.0.26100.10068)")
        self.assertEqual(launcher.d3d12_status("", "", "", 19045),
                         "No D3D12 folder: Windows 10 needs an Agility SDK version, choose one.")


POWERSHELL = shutil.which("powershell.exe")


@unittest.skipUnless(POWERSHELL, "requires Windows PowerShell")
class ScriptTests(unittest.TestCase):
    def test_a_preview_version_string_reaches_the_version_check(self):
        """get-d3d12.ps1 takes a "-preview" version (no ValidateSet or pattern on -Version): one it does not pin stops
        at its own "Unsupported" line, before any download."""
        text = (ROOT / "d3d12" / "scripts" / "get-d3d12.ps1").read_text(encoding="utf-8")
        self.assertNotRegex(text.split("switch", 1)[0], r"(?i)Validate(Set|Pattern)")
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                                   str(ROOT / "d3d12" / "scripts" / "get-d3d12.ps1"), "-Version", "1.999.0-preview",
                                   "-To", tmp], capture_output=True, text=True, errors="replace", timeout=60,
                                  stdin=subprocess.DEVNULL)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("Unsupported Agility SDK version '1.999.0-preview'", done.stdout + done.stderr)
            self.assertEqual(os.listdir(tmp), [])


if __name__ == "__main__":
    unittest.main()

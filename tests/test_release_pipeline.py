"""The v1 release pipeline: .github/workflows/release.yml, packaging/windows/mandy.iss and the asset check.

    python -I tests/test_release_pipeline.py

Standard library only, no network: the workflow and the installer script are read as text, and the asset check
runs on small files written to a temporary folder.
"""
import importlib.util
import os
import re
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(REPO, ".github", "workflows", "release.yml")
ISS = os.path.join(REPO, "packaging", "windows", "mandy.iss")
CHECKER = os.path.join(REPO, "packaging", "windows", "check_release_assets.py")
ASSETS = ("leonida.exe", "leonida.exe.sha256", "build-info.json", "Mandy-Setup-${TAG}.exe")
SDK_LIBRARIES = ("nvngx", "nvsdk_ngx", "sl.interposer", "amd_fidelityfx", "ffx_", "d3d12core")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_checker():
    spec = importlib.util.spec_from_file_location("check_release_assets", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pe_bytes():
    """A minimal file the detector reads as a PE executable: MZ, e_lfanew at 0x40, PE\\0\\0 there."""
    head = bytearray(0x80)
    head[0:2] = b"MZ"
    head[0x3C:0x40] = (0x40).to_bytes(4, "little")
    head[0x40:0x44] = b"PE\0\0"
    return bytes(head)


class Workflow(unittest.TestCase):
    def setUp(self):
        self.text = read(WORKFLOW)

    def test_runs_on_a_v_tag_and_by_hand(self):
        self.assertRegex(self.text, r'tags:\s*\[\s*"v\*"\s*\]')
        self.assertIn("workflow_dispatch:", self.text)

    def test_the_release_is_a_draft(self):
        create = re.search(r"gh release create[^\n]*", self.text)
        self.assertIsNotNone(create)
        self.assertIn("--draft", create.group(0))
        self.assertNotIn("--draft=false", self.text)

    def test_attaches_the_four_assets(self):
        upload = self.text[self.text.index("gh release create"):]
        for name in ASSETS:
            self.assertIn(f"release/{name}", upload, name)

    def test_checks_every_asset_before_the_release(self):
        check = self.text.index("check_release_assets.py release dist/Mandy")
        self.assertIn("scripts/check_no_game_data.py", self.text)
        self.assertLess(check, self.text.index("gh release create"))

    def test_no_sdk_library_is_built_or_attached(self):
        lowered = self.text.lower()
        for name in SDK_LIBRARIES:
            self.assertNotIn(name, lowered, name)
        build = re.search(r"cargo build[^\n]*-p leonida[^\n]*", self.text).group(0)
        self.assertNotIn("dlss", build)
        self.assertIn("--profile diag", build)

    def test_write_permission_only_for_the_release_job(self):
        self.assertRegex(self.text, r"(?m)^permissions:\n  contents: read$")
        self.assertEqual(self.text.count("contents: write"), 1)

    def test_launcher_is_frozen_onedir_windowed_with_mandys_icon(self):
        freeze = self.text[self.text.index("python -m PyInstaller"):]
        freeze = freeze[:freeze.index("tools/leonida_launcher.py") + 1]
        for flag in ("--onedir", "--windowed", "--name Mandy", "--icon build/mandy.ico"):
            self.assertIn(flag, freeze, flag)
        self.assertIn("assets/mandy.png", self.text)
        self.assertIn("build/mandy.ico", self.text)

    def test_build_tools_are_pinned(self):
        self.assertRegex(self.text, r'PYINSTALLER_VERSION: "\d+\.\d+\.\d+"')
        self.assertRegex(self.text, r'PILLOW_VERSION: "\d+\.\d+\.\d+"')

    def test_the_files_the_launcher_reads_beside_itself_are_frozen_with_it(self):
        for path in ("tools/launcher_i18n", "tools/bug_report_info.py", "tools/leonida_mods.py",
                     "tools/leonida_saves.py", "assets/mandy.png"):
            self.assertIn(f"--add-data \"{path};", self.text, path)
            self.assertTrue(os.path.exists(os.path.join(REPO, *path.split("/"))), path)

    def test_actions_are_pinned_by_commit(self):
        for use in re.findall(r"uses:\s*(\S+)", self.text):
            self.assertRegex(use, r"@[0-9a-f]{40}$", use)


class Installer(unittest.TestCase):
    def setUp(self):
        self.text = read(ISS)

    def setting(self, name):
        match = re.search(rf"(?m)^{name}=(.*)$", self.text)
        self.assertIsNotNone(match, name)
        return match.group(1).strip()

    def test_per_user_into_local_programs(self):
        self.assertEqual(self.setting("DefaultDirName"), r"{localappdata}\Programs\Mandy")
        self.assertEqual(self.setting("PrivilegesRequired"), "lowest")

    def test_mandys_icon_everywhere(self):
        self.assertEqual(self.setting("SetupIconFile"), "{#IconFile}")
        self.assertEqual(self.setting("UninstallDisplayIcon"), r"{app}\mandy.ico")
        shortcuts = [line for line in self.text.splitlines() if line.startswith("Name: \"{")
                     and "Filename:" in line]
        self.assertEqual(len(shortcuts), 3)
        for line in shortcuts:
            self.assertIn(r'IconFilename: "{app}\mandy.ico"', line)
        self.assertRegex(self.text, r'Source: "\{#IconFile\}"; DestDir: "\{app\}"; DestName: "mandy.ico"')

    def test_shortcuts_are_named_mandy_and_the_desktop_one_is_ticked_by_default(self):
        self.assertIn(r'Name: "{group}\Mandy"; Filename: "{app}\Mandy.exe"', self.text)
        self.assertIn(r'Name: "{userdesktop}\Mandy"; Filename: "{app}\Mandy.exe"', self.text)
        desktop = re.search(r'(?m)^Name: "desktopicon".*$', self.text).group(0)
        self.assertNotIn("unchecked", desktop)

    def test_the_setup_is_named_after_the_tag(self):
        self.assertEqual(self.setting("OutputBaseFilename"), "Mandy-Setup-{#AppVersion}")

    def test_files_it_names_exist(self):
        here = os.path.dirname(ISS)
        for source in re.findall(r'(?m)^(?:Source|LicenseFile)[:=][ \t]*"?([^";{\n]+)"?', self.text):
            source = source.strip()
            if "{" in source:
                continue
            path = os.path.join(here, *re.split(r"[\\/]", source))
            self.assertTrue(os.path.exists(os.path.normpath(path)), source)

    def test_nothing_of_the_game_or_the_runtime_is_installed(self):
        code = "\n".join(line for line in self.text.lower().splitlines() if not line.startswith(";"))
        for name in ("leonida.exe", "git clone", ".rpf"):
            self.assertNotIn(name, code)


class DlssBuildTools(unittest.TestCase):
    """NVIDIA players get DLSS from a local build: the installer offers Rust and the C++ Build Tools."""

    def setUp(self):
        self.text = read(ISS)
        self.code = self.text[self.text.index("[Code]"):]

    def test_nvidia_is_found_through_wmi(self):
        self.assertIn("WbemScripting.SWbemLocator", self.code)
        self.assertIn("FROM Win32_VideoController", self.code)
        self.assertIn("AdapterCompatibility", self.code)
        self.assertIn("Pos('NVIDIA', Uppercase(Text))", self.code)

    def test_the_task_is_unticked_unless_an_nvidia_card_is_found(self):
        task = re.search(r'(?m)^Name: "dlsstools";.*$', self.text).group(0)
        self.assertIn("Flags: unchecked", task)
        self.assertIn("about 5 GB", task)
        self.assertIn("can't be redistributed", task)
        self.assertIn("administrator rights", task)
        wizard = self.code[self.code.index("procedure InitializeWizard"):]
        wizard = wizard[:wizard.index("end;") + 4]
        self.assertIn("if HasNvidiaGpu then", wizard)
        self.assertIn("WizardSelectTasks('dlsstools')", wizard)

    def test_winget_installs_rustup_and_the_vc_build_tools(self):
        self.assertIn("RustupId = 'Rustlang.Rustup';", self.code)
        self.assertIn("BuildToolsId = 'Microsoft.VisualStudio.2022.BuildTools';", self.code)
        self.assertIn("'Microsoft.VisualStudio.Workload.VCTools --includeRecommended", self.code)
        self.assertIn("--accept-package-agreements --accept-source-agreements", self.code)
        self.assertIn("SW_SHOW", self.code[self.code.index("function WingetInstall"):])

    def test_each_tool_is_skipped_when_present(self):
        self.assertIn(r"{%USERPROFILE}\.cargo\bin\cargo.exe", self.code)
        self.assertIn(r"Microsoft Visual Studio\Installer\vswhere.exe", self.code)
        self.assertIn("Microsoft.VisualStudio.Component.VC.Tools.x86.x64", self.code)
        install = self.code[self.code.index("procedure InstallDlssTools"):]
        self.assertLess(install.index("if CargoPresent then"), install.index("WingetInstall('--id ' + RustupId"))
        self.assertLess(install.index("if VCToolsPresent then"), install.index("WingetInstall('--id ' + BuildToolsId"))

    def test_a_missing_or_failing_winget_does_not_fail_the_install(self):
        install = self.code[self.code.index("procedure InstallDlssTools"):]
        self.assertIn("if not WingetPresent then", install)
        self.assertIn("LaterNote", install)
        self.assertNotIn("Abort", install)
        self.assertNotIn("RaiseException", install)
        self.assertIn("Mandy still runs without DLSS", self.code)

    def test_runs_after_the_install_and_only_when_ticked(self):
        self.assertRegex(self.code, r"CurStep = ssPostInstall\) and WizardIsTaskSelected\('dlsstools'\)")

    def test_mandy_itself_stays_per_user(self):
        self.assertRegex(self.text, r"(?m)^PrivilegesRequired=lowest$")


class AssetCheck(unittest.TestCase):
    def setUp(self):
        self.checker = load_checker()
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, name, data):
        path = os.path.join(self.folder.name, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_built_executables_and_text_assets_pass(self):
        self.write("leonida.exe", pe_bytes())
        self.write("Mandy/_internal/python312.dll", pe_bytes())
        self.write("Mandy/_internal/select.pyd", pe_bytes())
        self.write("build-info.json", b'{"commit": "0"}\n')
        self.assertEqual(self.checker.problems([self.folder.name]), [])

    def test_a_renamed_executable_fails(self):
        path = self.write("Mandy/_internal/data.bin", pe_bytes())
        self.assertEqual(self.checker.problems([self.folder.name]), [(path, "PE executable")])

    def test_game_data_fails(self):
        path = self.write("Mandy/_internal/blob.dat", b"DDS " + bytes(124))
        self.assertEqual(self.checker.problems([self.folder.name]), [(path, "DDS texture")])

    def test_sdk_libraries_fail_whatever_they_hold(self):
        names = ("nvngx_dlss.dll", "sl.interposer.dll", "amd_fidelityfx_dx12.dll", "D3D12Core.dll")
        paths = [self.write(f"Mandy/{name}", pe_bytes()) for name in names]
        found = dict(self.checker.problems([self.folder.name]))
        self.assertEqual(sorted(found), sorted(paths))

    def test_main_exit_codes(self):
        self.write("leonida.exe", pe_bytes())
        self.assertEqual(self.checker.main([self.folder.name]), 0)
        self.write("x.dds.bin", b"DDS " + bytes(124))
        self.assertEqual(self.checker.main([self.folder.name]), 1)
        self.assertEqual(self.checker.main([os.path.join(self.folder.name, "missing")]), 2)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=1))

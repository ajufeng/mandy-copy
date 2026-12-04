"""Mandy Setup (tools/mandy_setup.py): what it finds, what it plans, what it installs and removes.

    python -I tests/test_mandy_setup.py

Standard library only, no network, no install: the probes get stand-in `which`, `exists` and `run`, winget is a
stand-in runner, and files go to a temporary folder. The window itself is not opened.
"""
import ast
import json
import os
import re
import sys
import tempfile
import unittest
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))

import mandy_deps as deps  # noqa: E402
import mandy_setup as setup  # noqa: E402

LAUNCHER = os.path.join(REPO, "tools", "leonida_launcher.py")
I18N = os.path.join(REPO, "tools", "mandy_setup_i18n")


def never(*_a, **_k):
    return None


def no_file(_path):
    return False


class Probes(unittest.TestCase):
    """The probes are tools/mandy_deps.py's, shared with the launcher; the Setup only maps them."""

    def test_the_setup_uses_the_shared_probes(self):
        self.assertIs(setup.deps, deps)
        self.assertEqual([d.key for d in setup.DEPENDENCIES], list(deps.ORDER))
        for dep in setup.DEPENDENCIES:
            self.assertEqual(dep.name, deps.LABELS[dep.key])
            self.assertEqual(dep.winget_id, deps.WINGET_IDS[dep.key])
            self.assertEqual(dep.admin, dep.key in deps.NEEDS_ADMIN)

    def test_a_probe_that_breaks_means_not_found(self):
        def boom():
            raise RuntimeError("x")
        found = setup.detect({deps.GIT: lambda: "C:/git.exe", deps.RUST: boom, deps.BUILD_TOOLS: lambda: False})
        self.assertEqual(found, {deps.GIT: True, deps.RUST: False, deps.BUILD_TOOLS: False})


class Plan(unittest.TestCase):
    def test_mandy_first_then_each_missing_tool(self):
        steps = [k for k, _ in setup.plan({deps.GIT: True, deps.RUST: False, deps.BUILD_TOOLS: False}, desktop=True)]
        self.assertEqual(steps, ["copy", "shortcuts", "register", deps.RUST, deps.BUILD_TOOLS])

    def test_nothing_to_install_when_all_found(self):
        found = {d.key: True for d in setup.DEPENDENCIES}
        self.assertEqual([k for k, _ in setup.plan(found, desktop=False)], ["copy", "shortcuts", "register"])
        self.assertEqual(setup.download_mb(found), 0)

    def test_git_is_a_dependency(self):
        keys = {d.key: d for d in setup.DEPENDENCIES}
        self.assertEqual(keys[deps.GIT].winget_id, "Git.Git")
        self.assertEqual(keys[deps.RUST].winget_id, "Rustlang.Rustup")
        self.assertEqual(keys[deps.BUILD_TOOLS].winget_id, "Microsoft.VisualStudio.2022.BuildTools")

    def test_winget_command_for_the_build_tools(self):
        dep = next(d for d in setup.DEPENDENCIES if d.key == deps.BUILD_TOOLS)
        cmd = setup.winget_command("winget", dep)
        self.assertEqual(cmd[:5], ["winget", "install", "--id", "Microsoft.VisualStudio.2022.BuildTools", "-e"])
        self.assertIn("--accept-package-agreements", cmd)
        self.assertIn("--accept-source-agreements", cmd)
        override = cmd[cmd.index("--override") + 1]
        self.assertIn("Microsoft.VisualStudio.Workload.VCTools", override)
        self.assertIn("--passive", override)
        self.assertIn("--wait", override)

    def test_shortcuts(self):
        self.assertEqual(setup.shortcut_paths(False, "P", "D"), [os.path.join("P", "Mandy.lnk")])
        self.assertEqual(setup.shortcut_paths(True, "P", "D"),
                         [os.path.join("P", "Mandy.lnk"), os.path.join("D", "Mandy.lnk")])

    def test_the_icon_is_made_from_the_png_when_none_is_shipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = os.path.join(tmp, "bundle")
            os.makedirs(bundle)
            target = os.path.join(tmp, "Mandy")
            os.makedirs(target)
            ico = setup.write_icon(target, bundle)
            with open(ico, "rb") as f:
                self.assertEqual(f.read(4), b"\x00\x00\x01\x00")


def states(results):
    return {key: info["state"] for key, info in results.items()}


class Dependencies(unittest.TestCase):
    def run_install(self, codes, winget="winget", lines=None, stop_after=None, recheck=None):
        events = []
        calls = []

        def runner(args, on_line):
            calls.append(args)
            on_line((lines or {}).get(len(calls) - 1, "line from " + args[3]))
            code = codes[len(calls) - 1]
            if isinstance(code, Exception):
                raise code
            return code
        stop = (lambda: len(calls) >= stop_after) if stop_after is not None else None
        done = setup.install_dependencies(list(setup.DEPENDENCIES), winget, runner,
                                          lambda kind, key, text: events.append((kind, key)),
                                          should_stop=stop, recheck=recheck)
        return done, events, calls

    def test_all_install(self):
        done, events, calls = self.run_install([0, 0, 0])
        self.assertEqual(states(done), {deps.GIT: "done", deps.RUST: "done", deps.BUILD_TOOLS: "done"})
        self.assertEqual(len(calls), 3)

    def test_a_failure_does_not_stop_the_next_one(self):
        done, events, calls = self.run_install([0, 1, OSError("gone")])
        self.assertEqual(states(done), {deps.GIT: "done", deps.RUST: "failed", deps.BUILD_TOOLS: "failed"})
        self.assertEqual(len(calls), 3)
        self.assertIn(("failed", deps.RUST), events)
        self.assertIn(("failed", deps.BUILD_TOOLS), events)
        self.assertIn(("log", deps.GIT), events)

    def test_no_winget_offline_fails_each_tool_and_retry_can_help(self):
        events = []

        def direct(name, workdir, runner, on_line, on_phase):
            raise deps.DirectFailure("network", "offline")
        done = setup.install_dependencies(list(setup.DEPENDENCIES), "", never,
                                          lambda kind, key, text: events.append((kind, key)), direct=direct)
        self.assertEqual(set(states(done).values()), {"failed"})
        self.assertTrue(all(info["retry"] for info in done.values()))

    def test_no_winget_cancel_keeps_what_is_done(self):
        ran = []

        def direct(name, workdir, runner, on_line, on_phase):
            ran.append(name)
            return 0
        done = setup.install_dependencies(list(setup.DEPENDENCIES), "", never, lambda *a: None,
                                          should_stop=lambda: len(ran) >= 1, direct=direct)
        self.assertEqual(states(done), {deps.GIT: "done", deps.RUST: "skipped", deps.BUILD_TOOLS: "skipped"})

    def test_cancel_keeps_what_is_done_and_skips_the_rest(self):
        done, events, calls = self.run_install([0, 0, 0], stop_after=1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(states(done), {deps.GIT: "done", deps.RUST: "skipped", deps.BUILD_TOOLS: "skipped"})
        self.assertIn(("skipped", deps.RUST), events)
        self.assertNotIn(("start", deps.RUST), events)
        self.assertTrue(done[deps.RUST]["retry"])

    def test_a_tool_found_after_a_failure_code_counts_as_installed(self):
        done, _events, _calls = self.run_install([0, 1, 0], recheck=lambda key: key == deps.RUST)
        self.assertEqual(states(done)[deps.RUST], "done")

    def test_failure_causes(self):
        self.assertTrue(setup.failure_cause(1, "Installer failed: 1223 cancelled by the user")[1])
        self.assertTrue(setup.failure_cause(1, "download error 0x80072efd")[1])
        self.assertFalse(setup.failure_cause(1, "No package found matching input criteria.")[1])
        self.assertFalse(setup.failure_cause(None, "")[1])
        self.assertFalse(setup.failure_cause(0, "", winget_present=False)[1])
        cause, retry = setup.failure_cause(-1978335189, "something else")
        self.assertIn("-1978335189", cause)
        self.assertTrue(retry)


class Progress(unittest.TestCase):
    def test_each_step_is_named(self):
        self.assertEqual(setup.step_text("copy"), "Copying Mandy\u2026")
        self.assertEqual(setup.step_text(deps.RUST), "Installing Rust\u2026")
        self.assertEqual(setup.step_text(deps.BUILD_TOOLS), "Installing C++ Build Tools\u2026")
        self.assertEqual(setup.step_text("nothing"), "")

    def test_elapsed_time_from_ten_seconds(self):
        self.assertEqual(setup.elapsed_text(9.9), "")
        self.assertEqual(setup.elapsed_text(42), "42 s")
        self.assertEqual(setup.elapsed_text(192), "3 min 12 s")
        self.assertEqual(setup.elapsed_text(3600), "60 min 0 s")

    def test_the_line_saying_what_changes(self):
        line = setup.changes_line(r"C:\P\Mandy", True, list(setup.DEPENDENCIES)[1:])
        self.assertIn(r"C:\P\Mandy", line)
        self.assertIn("desktop", line)
        self.assertIn("Rust, C++ Build Tools", line)
        self.assertNotIn("Git", line)
        self.assertNotIn("winget", setup.changes_line(r"C:\P\Mandy", False, []))


class End(unittest.TestCase):
    def results(self, **kinds):
        return {key: {"state": state, "cause": "c", "retry": state != "failed" or key != deps.BUILD_TOOLS}
                for key, state in kinds.items()}

    def test_all_in(self):
        done = setup.summary(self.results(git="done", rust="done", build_tools="done"))
        self.assertEqual((done["ok"], done["total"], done["failed"]), (4, 4, []))
        self.assertEqual(setup.retry_plan(self.results(git="done")), [])

    def test_partial_counts_and_retries_only_what_is_out(self):
        results = self.results(git="done", rust="failed", build_tools="skipped")
        done = setup.summary(results)
        self.assertEqual((done["ok"], done["total"]), (2, 4))
        self.assertEqual([dep.key for dep, _info in done["failed"]], [deps.RUST, deps.BUILD_TOOLS])
        again = setup.retry_plan(results)
        self.assertEqual([dep.key for dep in again], [deps.RUST, deps.BUILD_TOOLS])
        self.assertEqual(setup.retry_label(again[:1]), "Retry Rust")
        self.assertEqual(setup.retry_label(again), "Retry 2 tools")

    def test_mandy_alone_counts_as_one(self):
        done = setup.summary({})
        self.assertEqual((done["ok"], done["total"]), (1, 1))

    def test_the_uninstall_lists_exactly_what_goes(self):
        items = setup.uninstall_items(r"C:\P\Mandy", [r"C:\S\Mandy.lnk", r"C:\D\Mandy.lnk"])
        self.assertEqual(items[:3], [r"C:\P\Mandy", r"C:\S\Mandy.lnk", r"C:\D\Mandy.lnk"])
        self.assertEqual(items[3], "Mandy's entry in Windows' apps")
        self.assertEqual(len(items), 4)


class Files(unittest.TestCase):
    def test_extract_replaces_the_previous_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "app.zip")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("Mandy.exe", b"MZ")
                z.writestr("_internal/base.dll", b"x" * 10)
            target = os.path.join(tmp, "Mandy")
            os.makedirs(os.path.join(target, "_internal"))
            with open(os.path.join(target, "_internal", "old.dll"), "w") as f:
                f.write("old")
            size = setup.extract_app(archive, target)
            self.assertEqual(size, 12)
            self.assertTrue(os.path.exists(os.path.join(target, "_internal", "base.dll")))
            self.assertFalse(os.path.exists(os.path.join(target, "_internal", "old.dll")))

    def test_extract_refuses_a_path_outside_the_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "bad.zip")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../evil.txt", b"x")
            with self.assertRaises(ValueError):
                setup.extract_app(archive, os.path.join(tmp, "Mandy"))
            self.assertFalse(os.path.exists(os.path.join(tmp, "evil.txt")))

    def test_registry_values(self):
        v = setup.registry_values(r"C:\Users\u\AppData\Local\Programs\Mandy", "v1.0.0", 4096)
        self.assertEqual(v["DisplayName"], ("Mandy", False))
        self.assertEqual(v["Publisher"], ("Mandy contributors", False))
        self.assertEqual(v["DisplayVersion"], ("v1.0.0", False))
        self.assertEqual(v["InstallLocation"], (r"C:\Users\u\AppData\Local\Programs\Mandy", False))
        self.assertTrue(v["DisplayIcon"][0].endswith("mandy.ico"))
        self.assertEqual(v["UninstallString"][0], '"%s" --uninstall' % os.path.join(
            r"C:\Users\u\AppData\Local\Programs\Mandy", "Mandy-Setup.exe"))
        self.assertEqual(v["EstimatedSize"], (4, True))
        self.assertEqual(setup.UNINSTALL_KEY, r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Mandy")

    def test_uninstall_keeps_the_repository_unless_ticked(self):
        env = {"LOCALAPPDATA": r"C:\L"}
        kept = setup.uninstall_targets(r"C:\L\Programs\Mandy", [r"C:\S\Mandy.lnk"], False, env)
        self.assertEqual(kept, [r"C:\L\Programs\Mandy", r"C:\S\Mandy.lnk"])
        gone = setup.uninstall_targets(r"C:\L\Programs\Mandy", [r"C:\S\Mandy.lnk"], True, env)
        self.assertEqual(gone[-1], os.path.join(r"C:\L", "Mandy"))

    def test_remove_paths_removes_only_what_it_is_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            keep = os.path.join(tmp, "game")
            os.makedirs(keep)
            app = os.path.join(tmp, "app")
            os.makedirs(os.path.join(app, "x"))
            link = os.path.join(tmp, "Mandy.lnk")
            open(link, "w").close()
            left = setup.remove_paths([app, link, os.path.join(tmp, "absent")])
            self.assertEqual(left, [])
            self.assertFalse(os.path.exists(app))
            self.assertFalse(os.path.exists(link))
            self.assertTrue(os.path.exists(keep))

    def test_default_folders(self):
        env = {"LOCALAPPDATA": r"C:\L"}
        self.assertEqual(setup.default_install_dir(env), os.path.join(r"C:\L", "Programs", "Mandy"))
        self.assertEqual(setup.user_data_dir(env), os.path.join(r"C:\L", "Mandy"))


class Shortcuts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.exe = os.path.join(self.tmp.name, "Programs", "Mandy", "Mandy.exe")
        self.lnk = os.path.join(self.tmp.name, "Mandy.lnk")
        self.made = []

    def create(self, lnk, target, arguments, workdir, icon, app_id, show):
        self.made.append((lnk, target, icon, app_id, show))
        open(lnk, "w").close()

    def test_a_new_shortcut_carries_the_app_id_and_opens_normally(self):
        state = setup.place_shortcut(self.lnk, self.exe, "i.ico", create=self.create, target_of=lambda p: "")
        self.assertEqual(state, "made")
        self.assertEqual(self.made, [(self.lnk, self.exe, "i.ico", "ProjectLeonida.Mandy", 1)])

    def test_ours_is_replaced(self):
        open(self.lnk, "w").close()
        state = setup.place_shortcut(self.lnk, self.exe, "i.ico", create=self.create,
                                     target_of=lambda p: self.exe.upper())
        self.assertEqual(state, "replaced")
        self.assertEqual(len(self.made), 1)

    def test_someone_elses_is_kept(self):
        open(self.lnk, "w").close()
        state = setup.place_shortcut(self.lnk, self.exe, "i.ico", create=self.create,
                                     target_of=lambda p: r"C:\Other\Mandy.exe")
        self.assertEqual(state, "kept")
        self.assertEqual(self.made, [])
        self.assertTrue(os.path.exists(self.lnk))

    def test_the_uninstall_takes_only_ours(self):
        other = os.path.join(self.tmp.name, "Other.lnk")
        for p in (self.lnk, other):
            open(p, "w").close()
        targets = {self.lnk: self.exe, other: r"C:\Other\Mandy.exe"}
        found = setup.our_shortcuts([self.lnk, other, os.path.join(self.tmp.name, "absent.lnk")], self.exe,
                                    target_of=targets.get)
        self.assertEqual(found, [self.lnk])

    def test_shortcut_name_is_the_shared_one(self):
        self.assertEqual(setup.shortcut_paths(False, "P", "D"), [os.path.join("P", deps.SHORTCUT_NAME)])


class Uninstall(unittest.TestCase):
    """The order the real uninstall runs in: find our shortcuts while the install folder is there, then remove."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.install = os.path.join(root, "Programs", "Mandy")
        os.makedirs(os.path.join(self.install, "_internal"))
        open(os.path.join(self.install, "Mandy.exe"), "w").close()
        self.start_menu = os.path.join(root, "Start", "Mandy.lnk")
        self.desktop = os.path.join(root, "Desktop", "Mandy.lnk")
        self.other = os.path.join(root, "Other", "Mandy.lnk")
        for lnk in (self.start_menu, self.desktop, self.other):
            os.makedirs(os.path.dirname(lnk))
            open(lnk, "w").close()
        exe = os.path.join(self.install, "Mandy.exe")
        # Windows hands targets back in its own spelling: other case, forward slashes.
        upper = exe.upper() if os.name == "nt" else exe
        self.targets = {self.start_menu: upper, self.desktop: exe.replace(os.sep, "/"),
                        self.other: os.path.join(root, "Elsewhere", "Mandy.exe")}

    def test_our_shortcuts_go_with_the_folder_and_someone_elses_stays(self):
        install = self.install

        def target_of(lnk):
            self.assertTrue(os.path.isdir(install), "a shortcut was read after the install folder went")
            return self.targets[lnk]
        shortcuts, left = setup.uninstall(self.install, [self.start_menu, self.desktop, self.other], False,
                                          target_of=target_of, environ={"LOCALAPPDATA": self.tmp.name})
        self.assertEqual(sorted(shortcuts), sorted([self.start_menu, self.desktop]))
        self.assertEqual(left, [])
        self.assertFalse(os.path.exists(self.install))
        self.assertFalse(os.path.exists(self.start_menu))
        self.assertFalse(os.path.exists(self.desktop))
        self.assertTrue(os.path.exists(self.other))

    def test_the_users_folder_stays_unless_ticked(self):
        data = os.path.join(self.tmp.name, "Mandy")
        os.makedirs(os.path.join(data, "repo"))
        env = {"LOCALAPPDATA": self.tmp.name}
        setup.uninstall(self.install, [], False, target_of=self.targets.get, environ=env)
        self.assertTrue(os.path.isdir(data))
        os.makedirs(self.install)
        setup.uninstall(self.install, [], True, target_of=self.targets.get, environ=env)
        self.assertFalse(os.path.exists(data))

    def test_the_target_is_read_through_an_environment_variable(self):
        lnk = os.path.join("C:" + os.sep, "Users", "u", "Desktop", "Mandy.lnk")
        command, env = setup.shortcut_target_command(lnk)
        self.assertEqual(env["MANDY_LNK"], lnk)
        self.assertIn("$env:MANDY_LNK", command[-1])
        self.assertNotIn("$args", " ".join(command))

    def test_same_path_ignores_case_and_slashes_on_windows(self):
        if os.name == "nt":
            self.assertTrue(setup.same_path("C:/A/Mandy.exe", "c:\\a\\MANDY.EXE"))
        self.assertFalse(setup.same_path("", "x"))


class ReadOnlyFiles(unittest.TestCase):
    """A Git clone's .git/objects/pack files are read-only on Windows: uninstalling with "also delete my Mandy
    folder" must remove them instead of leaving the folder behind."""

    def test_remove_paths_deletes_read_only_files(self):
        import stat
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "Mandy", "repo", ".git", "objects", "pack")
            os.makedirs(folder)
            pack = os.path.join(folder, "pack-x.pack")
            with open(pack, "wb") as f:
                f.write(b"x")
            os.chmod(pack, stat.S_IREAD)
            left = setup.remove_paths([os.path.join(tmp, "Mandy")])
            self.assertEqual(left, [])
            self.assertFalse(os.path.exists(os.path.join(tmp, "Mandy")))


class TempUninstaller(unittest.TestCase):
    def test_it_deletes_itself_after_it_exits(self):
        path = os.path.join("C:" + os.sep, "T", "Mandy-Uninstall.exe")
        line = setup.delete_later_command(path)
        self.assertTrue(line.startswith("cmd /c ping -n 3 127.0.0.1 >nul & del /f /q "))
        self.assertTrue(line.endswith('"%s"' % path))

    def test_an_old_leftover_is_removed_at_the_next_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"TEMP": tmp}
            old = setup.temp_uninstaller(env)
            open(old, "w").close()
            self.assertFalse(setup.clean_leftover(old, env))   # the one running is never removed
            self.assertTrue(os.path.exists(old))
            self.assertTrue(setup.clean_leftover(os.path.join(tmp, "Mandy-Setup.exe"), env))
            self.assertFalse(os.path.exists(old))
            self.assertFalse(setup.clean_leftover(os.path.join(tmp, "Mandy-Setup.exe"), env))


class Look(unittest.TestCase):
    def test_palette_matches_the_launcher(self):
        with open(LAUNCHER, encoding="utf-8") as f:
            text = f.read()
        for name in ("BG", "PANEL", "PANEL2", "RAISED", "LINE", "TEXT", "MUTED", "FAINT", "VIOLET", "PINK", "OK",
                     "WARN", "DANGER"):
            m = re.search(r'^%s = "(#[0-9a-fA-F]{6})"' % name, text, re.M)
            self.assertIsNotNone(m, name)
            self.assertEqual(getattr(setup, name).lower(), m.group(1).lower(), name)

    def test_app_id_is_the_launchers(self):
        with open(LAUNCHER, encoding="utf-8") as f:
            text = f.read()
        m = re.search(r'^APP_ID = "([^"]+)"', text, re.M)
        if m is None:
            self.skipTest("the launcher on this branch has no APP_ID yet (#3348)")
        self.assertEqual(setup.APP_ID, m.group(1))

    def test_blend(self):
        self.assertEqual(setup.blend("#000000", "#ffffff", 0.5), "#7f7f7f")


class Translations(unittest.TestCase):
    def texts(self):
        with open(os.path.join(REPO, "tools", "mandy_setup.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        found = [n.args[0].value for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "t" and n.args
                 and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)]
        return set(found) | {d.why for d in setup.DEPENDENCIES}

    def test_every_text_in_every_language(self):
        texts = self.texts()
        self.assertGreater(len(texts), 30)
        for code in setup.LANGUAGES:
            with open(os.path.join(I18N, code + ".json"), encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(sorted(texts - set(data)), [], code)
            for key, value in data.items():
                self.assertEqual(set(re.findall(r"\{(\w+)\}", key)), set(re.findall(r"\{(\w+)\}", value)),
                                 (code, key))

    def test_a_partial_result_says_the_tools_are_required(self):
        with open(os.path.join(REPO, "tools", "mandy_setup.py"), encoding="utf-8") as f:
            source = f.read()
        texts = self.texts()
        self.assertIn("{tools} are required: Mandy needs them to build and update. The launcher asks for them again "
                      "at start.", texts)
        # Nothing says the tools are optional, or that the launcher only offers them when Play needs them.
        for text in texts:
            self.assertNotIn("optional", text.lower(), text)
            self.assertNotIn("when Play needs them", text, text)
        self.assertNotIn("offers this tool again later", source)

    def test_load_strings(self):
        self.assertEqual(setup.load_strings("en", I18N), {})
        self.assertEqual(setup.load_strings("fr", I18N)["Install"], "Installer")
        self.assertEqual(setup.load_strings("fr", "/nowhere"), {})


class WithoutWinget(unittest.TestCase):
    """No winget: each tool from its official installer, downloaded, checked, then run (deps.direct_install)."""

    RELEASE = {"assets": [{"name": "Git-2.56.1.2-32-bit.exe", "browser_download_url": "https://x/32"},
                          {"name": "PortableGit-2.56.1.2-64-bit.7z.exe", "browser_download_url": "https://x/p"},
                          {"name": "Git-2.56.1.2-64-bit.exe", "browser_download_url": "https://x/64"}]}

    def test_the_plan_without_winget_is_direct_steps_in_order(self):
        self.assertEqual(deps.install_plan([deps.BUILD_TOOLS, deps.GIT], None),
                         [[deps.DIRECT, deps.GIT], [deps.DIRECT, deps.BUILD_TOOLS]])

    def test_the_winget_plan_is_unchanged(self):
        self.assertEqual(deps.install_plan([deps.RUST], "C:/w/winget.exe"),
                         [["C:/w/winget.exe", "install", "--id", "Rustlang.Rustup", *deps.WINGET_COMMON]])

    def test_the_64_bit_git_installer_is_picked(self):
        self.assertEqual(deps.git_asset_url(self.RELEASE), "https://x/64")
        self.assertIsNone(deps.git_asset_url({"assets": [{"name": "Git-2.0-32-bit.exe"}]}))

    def test_the_commands(self):
        self.assertEqual(deps.direct_command(deps.RUST, "r.exe"),
                         ["r.exe", "-y", "--default-toolchain", "stable", "--profile", "minimal"])
        self.assertEqual(deps.direct_command(deps.GIT, "g.exe")[1:], ["/VERYSILENT", "/NORESTART", "/NOCANCEL", "/SP-"])
        admin = deps.direct_command(deps.BUILD_TOOLS, "C:/t/vs_BuildTools.exe")
        self.assertEqual(admin[0], "powershell")
        self.assertIn("-Verb RunAs", admin[-1])
        self.assertIn("'Microsoft.VisualStudio.Workload.VCTools'", admin[-1])

    def _install(self, name, verdict, code=0):
        """direct_install with the download, the check and the run stood in; what ran."""
        ran = []
        saved = deps.direct_url, deps.download, deps.verify
        deps.direct_url = lambda n, urlopen=None: "https://x/" + n
        deps.download = lambda url, dest, urlopen=None, on_progress=None: open(dest, "wb").close() or dest
        deps.verify = lambda n, path, run=None, urlopen=None: verdict
        phases = []
        try:
            with tempfile.TemporaryDirectory() as work:
                result = deps.direct_install(name, work, lambda args, on_line: ran.append(args) or code,
                                             on_phase=phases.append)
        finally:
            deps.direct_url, deps.download, deps.verify = saved
        return result, ran, phases

    def test_a_genuine_file_runs(self):
        result, ran, phases = self._install(deps.GIT, (True, "Valid: CN=Johannes Schindelin"))
        self.assertEqual(result, 0)
        self.assertEqual(len(ran), 1)
        self.assertEqual(phases, ["download", "verify", "install"])

    def test_a_bad_signature_is_not_run(self):
        with self.assertRaises(deps.DirectFailure) as caught:
            self._install(deps.BUILD_TOOLS, (False, "NotSigned: no signer"))
        self.assertEqual(caught.exception.kind, "signature")

    def test_verify_wants_valid_and_the_publisher(self):
        with tempfile.TemporaryDirectory() as work:
            path = os.path.join(work, "x.exe")
            open(path, "wb").close()
            good = lambda *a, **k: type("R", (), {"stdout": "Valid\nCN=Microsoft Corporation, O=Microsoft"})()
            other = lambda *a, **k: type("R", (), {"stdout": "Valid\nCN=Someone Else"})()
            unsigned = lambda *a, **k: type("R", (), {"stdout": "NotSigned\n"})()
            self.assertTrue(deps.verify(deps.BUILD_TOOLS, path, run=good)[0])
            self.assertFalse(deps.verify(deps.BUILD_TOOLS, path, run=other)[0])
            self.assertFalse(deps.verify(deps.GIT, path, run=unsigned)[0])

    def test_rustup_is_checked_against_its_published_sha256(self):
        import hashlib
        import io
        with tempfile.TemporaryDirectory() as work:
            path = os.path.join(work, "rustup-init.exe")
            with open(path, "wb") as f:
                f.write(b"rustup")
            right = hashlib.sha256(b"rustup").hexdigest()

            def opener(text):
                return lambda request, timeout=60: io.BytesIO(text.encode("ascii"))
            self.assertTrue(deps.verify(deps.RUST, path, urlopen=opener(right + " *rustup-init.exe\n"))[0])
            self.assertFalse(deps.verify(deps.RUST, path, urlopen=opener("0" * 64 + "\n"))[0])

    def test_the_setup_reports_a_refused_file_and_goes_on(self):
        events = []

        def direct(name, workdir, runner, on_line, on_phase):
            on_phase("download")
            if name == deps.RUST:
                raise deps.DirectFailure("signature", "NotSigned")
            return 0
        done = setup.install_dependencies(list(setup.DEPENDENCIES), "", lambda *a: 0,
                                          lambda kind, key, text: events.append((kind, key, text)), direct=direct)
        self.assertEqual(done[deps.GIT]["state"], "done")
        self.assertEqual(done[deps.RUST]["state"], "failed")
        self.assertTrue(done[deps.RUST]["retry"])
        self.assertEqual(done[deps.BUILD_TOOLS]["state"], "done")
        self.assertIn(("phase", deps.RUST, "download"), events)
        self.assertEqual(setup.retry_plan(done), [dep for dep in setup.DEPENDENCIES if dep.key == deps.RUST])

    def test_no_connection_says_so(self):
        cause, retry = setup.direct_failure_cause("network")
        self.assertTrue(retry)
        self.assertIn("online", cause)

    def test_named_phases(self):
        self.assertTrue(setup.phase_text(deps.RUST, "verify").startswith("Checking Rust"))
        self.assertTrue(setup.phase_text(deps.GIT, "download").startswith("Downloading Git"))


class Pill(unittest.TestCase):
    def test_the_pill_acts_on_the_release_inside_it(self):
        source = open(os.path.join(REPO, "tools", "mandy_setup.py"), encoding="utf-8").read()
        self.assertIn('canvas.bind("<ButtonRelease-1>", release)', source)
        self.assertIn("focus_force()", source)


if __name__ == "__main__":
    unittest.main()

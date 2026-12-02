"""scripts/red_green.py on throwaway git repositories, with a stub cargo (standard library only, no game data)."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import red_green as rg  # noqa: E402

LIB = """pub fn value() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    #[test]
    fn value_is_one() {
        assert_eq!(super::value(), 1);
    }
}
"""

# Reads crates/foo/src/lib.rs as cargo would build it, and "runs" its tests: `pub fn <f>() -> u32 { N }` returns N,
# and a test `fn <name>() { assert_eq!(super::<f>(), M) }` passes when N == M. A test calling a missing function does
# not build.
STUB_CARGO = r'''
import re, sys
text = open("crates/foo/src/lib.rs", encoding="utf-8").read()
fns = dict(re.findall(r"pub fn (\w+)\(\) -> u32 \{\s*(\d+)", text))
tests = re.findall(r"fn (\w+)\(\) \{\s*assert_eq!\(super::(\w+)\(\), (\d+)", text)
for name, fn, want in tests:
    if fn not in fns:
        print(f"error[E0425]: cannot find function `{fn}` in module `super`")
        sys.exit(101)
print("     Running unittests src/lib.rs (target/debug/deps/foo-0123456789abcdef.exe)")
failed = False
for name, fn, want in tests:
    ok = fns[fn] == want
    failed |= not ok
    print(f"test tests::{name} ... {'ok' if ok else 'FAILED'}")
sys.exit(101 if failed else 0)
'''


# A cargo whose rustc crashes like an access violation on Windows: always, or on its first call only (a marker file
# beside it), then the stub above.
CRASH_STUB = r'''
import os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__))
mark = os.path.join(here, "crashed")
if __MODE__ == "always" or not os.path.exists(mark):
    open(mark, "w").close()
    print("   Compiling foo v0.1.0")
    print("error: could not compile `foo` (lib test)")
    print("")
    print("Caused by:")
    print("  process didn't exit successfully: `rustc --crate-name foo --edition=2021 src/lib.rs --test` "
          "(exit code: 0xc0000005, STATUS_ACCESS_VIOLATION)")
    sys.exit(101)
runpy.run_path(os.path.join(here, "cargo_stub.py"), run_name="__main__")
'''


class Repo:
    def crash_stub(self, mode):
        path = os.path.join(self.tmp.name, f"cargo_crash_{mode}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(CRASH_STUB.replace("__MODE__", repr(mode)))
        return path

    def __init__(self, test):
        self.tmp = tempfile.TemporaryDirectory(prefix="red-green-test-", ignore_cleanup_errors=True)
        test.addCleanup(self.tmp.cleanup)
        self.dir = os.path.join(self.tmp.name, "repo")
        os.makedirs(self.dir)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@localhost")
        self.git("config", "core.autocrlf", "false")
        self.stub = os.path.join(self.tmp.name, "cargo_stub.py")
        with open(self.stub, "w", encoding="utf-8") as f:
            f.write(STUB_CARGO)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.dir, check=True, capture_output=True, text=True).stdout

    def write(self, path, text):
        full = os.path.join(self.dir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def commit(self, message, files):
        for path, text in files.items():
            self.write(path, text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def run(self, *args):
        out, err = io.StringIO(), io.StringIO()
        here = os.getcwd()
        os.chdir(self.dir)
        try:
            with redirect_stdout(out), redirect_stderr(err):
                code = rg.main(["pr", "--base", "main", "--no-fetch", "--cargo", self.stub, "--json", *args])
        finally:
            os.chdir(here)
        return code, (json.loads(out.getvalue()) if out.getvalue().strip() else None), err.getvalue()


def crate_repo(test):
    repo = Repo(test)
    repo.commit("base", {"d3d12/crates/foo/Cargo.toml": '[package]\nname = "foo"\n',
                         "d3d12/crates/foo/src/lib.rs": LIB, "README.md": "base\n"})
    repo.git("switch", "-q", "-c", "pr")
    return repo


class Sides(unittest.TestCase):
    def test_a_fix_with_its_test_goes_red_then_green(self):
        repo = crate_repo(self)
        repo.commit("fix", {"d3d12/crates/foo/src/lib.rs": LIB.replace("    1\n", "    2\n").replace(
            "fn value_is_one() {\n        assert_eq!(super::value(), 1);",
            "fn value_is_two() {\n        assert_eq!(super::value(), 2);")})
        repo.git("switch", "-q", "main")
        repo.commit("main moves on", {"README.md": "main moved\n"})
        code, r, _ = repo.run()
        self.assertEqual(r["verdict"], "red then green", r)
        self.assertEqual(code, 0)
        self.assertEqual(r["rows"]["red_to_green"], ["foo::tests::value_is_two"])
        self.assertEqual(r["red_files"], ["d3d12/crates/foo/src/lib.rs"])
        self.assertEqual(r["crates"], ["foo"])
        # The red side had the new test without the fix: value() still 1 there.
        self.assertEqual(r["red"]["tests"], {"foo::tests::value_is_two": "failed"})
        # The worktree is kept for the next run, back on the base.
        tree = os.path.join(repo.dir, ".git", "red-green", "tree")
        self.assertTrue(os.path.isdir(tree))
        with open(os.path.join(tree, "README.md"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "main moved\n")
        # A second run reuses it.
        code, r, _ = repo.run()
        self.assertEqual((code, r["verdict"]), (0, "red then green"))

    def test_a_test_that_passes_on_both_is_no_red(self):
        repo = crate_repo(self)
        repo.commit("test only", {"d3d12/crates/foo/src/lib.rs": LIB.replace(
            "        assert_eq!(super::value(), 1);\n    }\n",
            "        assert_eq!(super::value(), 1);\n    }\n\n    #[test]\n    fn value_again() {\n"
            "        assert_eq!(super::value(), 1);\n    }\n")})
        code, r, _ = repo.run()
        self.assertEqual((code, r["verdict"]), (1, "no red"))
        self.assertEqual(r["rows"]["pass_on_both"], 2)

    def test_a_change_with_no_test_has_no_red_side(self):
        repo = crate_repo(self)
        repo.commit("docs", {"README.md": "changed\n"})
        code, r, _ = repo.run()
        self.assertEqual(r["verdict"], "red not constructible")
        self.assertIn("changes no test", r["red_why"])
        self.assertEqual(code, 1)

    def test_a_pull_request_that_breaks_a_test_is_green_fails(self):
        repo = crate_repo(self)
        repo.commit("break", {"d3d12/crates/foo/src/lib.rs": LIB.replace("    1\n", "    3\n").replace(
            "#[cfg(test)]\nmod tests {\n", "#[cfg(test)]\nmod tests {\n    // a comment in the tests\n")})
        code, r, _ = repo.run()
        self.assertEqual(r["verdict"], "green fails")
        self.assertEqual(r["rows"]["regressions"], ["foo::tests::value_is_one"])

    def test_a_test_that_needs_new_code_to_build_is_said_so(self):
        repo = crate_repo(self)
        repo.commit("new fn", {"d3d12/crates/foo/src/lib.rs": LIB.replace(
            "pub fn value", "pub fn other() -> u32 {\n    2\n}\n\npub fn value").replace(
            "mod tests {\n", "mod tests {\n    #[test]\n    fn other_is_two() {\n"
            "        assert_eq!(super::other(), 2);\n    }\n\n")})
        code, r, _ = repo.run()
        # Red has the new test without other(): it does not build, which shows the test needs the new code, not
        # that it catches a bug.
        self.assertEqual(r["verdict"], "red does not build", r)
        self.assertIn("E0425", r["red"]["no_build"][0])
        self.assertEqual(r["rows"]["only_on_green"], ["foo::tests::other_is_two (ok)", "foo::tests::value_is_one (ok)"])
        self.assertEqual(code, 1)

    def test_a_pull_request_that_conflicts_with_the_base(self):
        repo = crate_repo(self)
        repo.commit("pr", {"d3d12/crates/foo/src/lib.rs": LIB.replace("assert_eq!(super::value(), 1);",
                                                                      "assert_eq!(super::value(), 1, \"pr\");")})
        repo.git("switch", "-q", "main")
        repo.commit("main", {"d3d12/crates/foo/src/lib.rs": LIB.replace("assert_eq!(super::value(), 1);",
                                                                        "assert_eq!(super::value(), 1, \"main\");")})
        code, r, _ = repo.run()
        self.assertEqual(r["verdict"], "green not constructible")
        self.assertIn("conflict", r["red_why"])
        self.assertIn("lib.rs", r["green_why"])
        self.assertEqual(code, 1)

    def test_a_second_run_at_the_same_time_is_refused(self):
        repo = crate_repo(self)
        os.makedirs(os.path.join(repo.dir, ".git", "red-green"))
        with open(os.path.join(repo.dir, ".git", "red-green", "lock"), "w") as f:
            f.write("1")
        code, r, err = repo.run()
        self.assertEqual((code, r), (2, None))
        self.assertIn("another run is going", err)


class Python(unittest.TestCase):
    TEST = ("import os, sys, unittest\n"
            "sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))\n"
            "import bar\n\n\nclass T(unittest.TestCase):\n    def test_two(self):\n"
            "        self.assertEqual(bar.two(), 2)\n")

    def test_a_python_fix_with_its_test_goes_red_then_green(self):
        repo = Repo(self)
        repo.commit("base", {"tools/bar.py": "def two():\n    return 1\n"})
        repo.git("switch", "-q", "-c", "pr")
        repo.commit("fix", {"tools/bar.py": "def two():\n    return 2\n", "tests/test_bar.py": self.TEST})
        code, r, _ = repo.run("--no-cargo")
        self.assertEqual(r["verdict"], "red then green", r)
        self.assertEqual(r["rows"]["red_to_green"], ["tests/test_bar.py::test_bar.T.test_two"])
        self.assertEqual(code, 0)

    def test_a_test_of_a_new_tool_does_not_import_on_red(self):
        repo = Repo(self)
        repo.commit("base", {"README.md": "base\n"})
        repo.git("switch", "-q", "-c", "pr")
        repo.commit("new tool", {"tools/bar.py": "def two():\n    return 2\n", "tests/test_bar.py": self.TEST})
        code, r, _ = repo.run("--no-cargo")
        self.assertEqual(r["verdict"], "red does not build", r)
        self.assertIn("does not import", r["red"]["no_build"][0])
        self.assertEqual(code, 1)


class CompilerCrash(unittest.TestCase):
    def fixed_repo(self):
        repo = crate_repo(self)
        repo.commit("fix", {"d3d12/crates/foo/src/lib.rs": LIB.replace("    1\n", "    2\n").replace(
            "fn value_is_one() {\n        assert_eq!(super::value(), 1);",
            "fn value_is_two() {\n        assert_eq!(super::value(), 2);")})
        return repo

    def test_a_compiler_that_crashes_once_is_run_again(self):
        repo = self.fixed_repo()
        code, r, err = repo.run("--cargo", repo.crash_stub("once"))
        self.assertEqual((code, r["verdict"]), (0, "red then green"), r)
        self.assertEqual(r["red"]["rerun_after"], "0xc0000005, STATUS_ACCESS_VIOLATION")
        self.assertIsNone(r["red"]["compiler_crashed"])
        self.assertIn("the compiler crashed (0xc0000005, STATUS_ACCESS_VIOLATION), running again", err)

    def test_a_compiler_that_crashes_twice_is_not_a_build_error(self):
        repo = self.fixed_repo()
        code, r, _ = repo.run("--cargo", repo.crash_stub("always"))
        self.assertEqual((code, r["verdict"]), (1, "compiler crashed"), r)
        self.assertEqual(r["red"]["compiler_crashed"], "0xc0000005, STATUS_ACCESS_VIOLATION")
        self.assertEqual(r["red"]["no_build"], [])
        self.assertIn("red: the compiler crashed twice", rg.report(r))

    def test_what_counts_as_a_crashed_compiler(self):
        crashed = [
            "  process didn't exit successfully: `C:\\x\\rustc.exe --crate-name a` (exit code: 0xc00000fd, STATUS_STACK_OVERFLOW)",
            "  process didn't exit successfully: `C:\\t\\build\\a-1\\build-script-build` (exit code: 0xc0000409)",
            "error: internal compiler error: compiler/rustc_middle/src/ty/mod.rs:1: oops",
            "note: the compiler unexpectedly panicked. this is a bug.",
            "memory allocation of 1048576 bytes failed",
        ]
        for line in crashed:
            self.assertIsNotNone(rg.COMPILER_CRASH.search(line), line)
        not_crashed = [
            # A test binary that crashes is a test result, and an ordinary failure is a build error.
            "  process didn't exit successfully: `C:\\t\\debug\\deps\\foo-0123456789abcdef.exe` (exit code: 0xc0000005, STATUS_ACCESS_VIOLATION)",
            "  process didn't exit successfully: `C:\\x\\rustc.exe --crate-name a` (exit code: 1)",
            "error[E0425]: cannot find value `x` in this scope",
        ]
        for line in not_crashed:
            self.assertIsNone(rg.COMPILER_CRASH.search(line), line)


class Hunks(unittest.TestCase):
    def diff(self, old, new):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            a, b = os.path.join(tmp, "a.rs"), os.path.join(tmp, "b.rs")
            for path, text in ((a, old), (b, new)):
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
            d = subprocess.run(["git", "diff", "--no-index", "-U0", "--no-color", a, b], capture_output=True, text=True)
            return rg.test_hunks(old.encode(), new.encode(), d.stdout)

    def test_only_the_test_hunk_is_kept(self):
        new = LIB.replace("    1\n", "    2\n").replace("value(), 1);", "value(), 2);")
        self.assertEqual(self.diff(LIB, new).decode(), LIB.replace("value(), 1);", "value(), 2);"))

    def test_a_test_module_line_is_kept_and_not_test_is_not(self):
        old = "pub fn a() {}\n\npub fn c() {}\n"
        new = "pub fn a() {}\n\n#[cfg(test)]\nmod a_tests;\n\npub fn c() {}\n\n#[cfg(not(test))]\nfn b() {}\n"
        self.assertEqual(self.diff(old, new).decode(), "pub fn a() {}\n\n#[cfg(test)]\nmod a_tests;\n\npub fn c() {}\n")
        # A hunk that mixes test and other code is left out whole.
        mixed = "pub fn a() {}\n\n#[cfg(test)]\nmod a_tests;\nfn b() {}\n\npub fn c() {}\n"
        self.assertIsNone(self.diff(old, mixed))

    def test_braces_in_strings_and_comments_do_not_end_the_module(self):
        old = 'pub fn a() {}\n\n#[cfg(test)]\nmod tests {\n    const S: &str = r#"}"#;\n    // }\n    fn x() {}\n}\n\nfn c() {}\n'
        new = old.replace("    fn x() {}\n}", "    fn x() {}\n    fn y() { let _ = '}'; }\n}")
        self.assertEqual(self.diff(old, new).decode(), new)

    def test_all_with_test_counts_and_test_files_are_whole(self):
        self.assertTrue(rg.is_test_cfg("all(test, windows)"))
        self.assertFalse(rg.is_test_cfg("all(not(test), windows)"))
        self.assertFalse(rg.is_test_cfg("feature = \"test-utils\""))
        for path in ("tests/test_x.py", "d3d12/crates/a/tests/b.rs", "d3d12/crates/a/src/x_tests.rs",
                     "d3d12/crates/a/src/tests.rs"):
            self.assertTrue(rg.is_test_file(path), path)
        for path in ("tools/tests_helper.py", "d3d12/crates/a/src/lib.rs", "runtime/test/a.cpp"):
            self.assertFalse(rg.is_test_file(path), path)


if __name__ == "__main__":
    unittest.main()

"""The area-labels workflow runs without pull_request_target, and its list step hands the label job the
pull requests that may need a label.

    python -I tests/test_area_labels_workflow.py

`.github/workflows/labeler.yml` used to run on pull_request_target, which GitHub's default has blocked on public
repositories since 2026-12-02: every run ended in startup_failure (run 47109744557). It now runs on a schedule
from main, one actions/labeler run for every open pull request that may need a label, through the action's
pr-number input (several numbers, one per line). This test guards the shape of that replacement and the list
step's selection: a pull request opened or updated in the last 25 hours, or carrying no `area:` label yet and
updated in the last 7 days, is listed; a pull request whose labels are already right and that nobody touched is
not, so a full pass does not spend the token's request budget on pull requests that need nothing.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = os.path.join(".github", "workflows", "labeler.yml")
LIST_STEP = "List the pull requests that may need a label"


def read_workflow(root):
    with open(os.path.join(root, WORKFLOW), encoding="utf-8") as f:
        return f.read()


def step_script(root, step_name):
    """The ``run: |`` block of the workflow step called ``step_name``, dedented, exactly as CI runs it."""
    lines = read_workflow(root).splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f"- name: {step_name}":
            step_indent = len(line) - len(line.lstrip()) + 2
            for j in range(i + 1, len(lines)):
                text = lines[j]
                if text.strip() and len(text) - len(text.lstrip()) < step_indent:
                    break                          # the next step: this one has no run block
                if text.strip() == "run: |":
                    body = []
                    for k in range(j + 1, len(lines)):
                        if lines[k].strip() and len(lines[k]) - len(lines[k].lstrip()) <= step_indent:
                            break
                        body.append(lines[k])
                    indent = min(len(b) - len(b.lstrip()) for b in body if b.strip())
                    return "\n".join(b[indent:] for b in body).strip("\n") + "\n"
    raise AssertionError(f"{WORKFLOW} has no step named {step_name!r} with a `run: |` block; update "
                         "tests/test_area_labels_workflow.py together with the workflow")


def git_bash():
    """The bash GitHub's `shell: bash` uses: Git for Windows' on Windows (not WSL's), PATH's elsewhere."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if git:
        folder = os.path.dirname(os.path.realpath(git))
        for _ in range(3):
            folder = os.path.dirname(folder)
            for candidate in (os.path.join(folder, "bin", "bash.exe"), os.path.join(folder, "usr", "bin", "bash.exe")):
                if os.path.isfile(candidate):
                    return candidate
    return None


def has_gnu_date():
    """Whether `date -u -d` works: the list step needs GNU date, which the ubuntu runner has."""
    try:
        subprocess.run(["date", "-u", "-d", "25 hours ago", "+%s"], capture_output=True, timeout=10, check=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


def iso(hours_ago):
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


# (number, hours since updated, labels): recent and unlabeled are listed; stale and already labeled is not.
# #104 carries only `needs in-game run`, so it still needs an area label. #106 has no label but is older than
# the 7-day bound for the no-label clause, so it is not listed again every hour.
FIXTURE = [
    {"number": 101, "updatedAt": iso(1), "labels": [{"name": "area: docs"}]},
    {"number": 102, "updatedAt": iso(30), "labels": []},
    {"number": 103, "updatedAt": iso(30), "labels": [{"name": "area: ci"}]},
    {"number": 104, "updatedAt": iso(30), "labels": [{"name": "needs in-game run"}]},
    {"number": 105, "updatedAt": iso(1), "labels": []},
    {"number": 106, "updatedAt": iso(24 * 10), "labels": []},
    {"number": 107, "updatedAt": iso(24 * 10), "labels": [{"name": "area: docs"}]},
]


def numbers_output(output):
    """The `numbers` value the list step wrote to GITHUB_OUTPUT, as a list of ints (empty when none)."""
    match = re.search(r"(?ms)^numbers<<EOF\n(.*?)\nEOF$", output)
    if match:
        return [int(n) for n in match.group(1).splitlines() if n.strip()]
    if re.search(r"(?m)^numbers=$", output):
        return []
    raise AssertionError(f"the list step wrote no numbers= line: {output!r}")


class LabelerWorkflowTest(unittest.TestCase):
    def test_no_pull_request_target(self):
        workflow = read_workflow(ROOT)
        # The header comment names the old event to say why it went; only the `on:` block may not trigger on it.
        on_match = re.search(r"(?m)^on:\n(.*?)(?=^[^\s#])", workflow, re.S)
        self.assertIsNotNone(on_match, "the workflow has no `on:` block")
        triggers = on_match.group(1)
        self.assertNotIn("pull_request_target", triggers,
                         "the workflow still triggers on pull_request_target, which GitHub's default blocks on "
                         "public repositories: every run ends in startup_failure")
        self.assertNotIn("pull_request:", triggers,
                         "the workflow still triggers on pull_request, whose token cannot label a fork's pull request")

    def test_trusted_triggers(self):
        workflow = read_workflow(ROOT)
        self.assertIn("schedule:", workflow)
        self.assertRegex(workflow, r"(?m)^\s+- cron: '\d+ \* \* \* \*'")
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("label_all:", workflow, "workflow_dispatch lost its label_all input: there is no on-demand "
                      "way to re-label every open pull request after .github/labeler.yml changes")

    def test_labeler_action_pinned_with_pr_number(self):
        workflow = read_workflow(ROOT)
        self.assertRegex(workflow, r"actions/labeler@[0-9a-f]{40} # v7\.0\.0",
                         "actions/labeler is not pinned to its v7.0.0 SHA")
        self.assertIn("pr-number: ${{ needs.list.outputs.numbers }}", workflow,
                      "the label job does not hand the listed pull request numbers to actions/labeler")
        self.assertIn("sync-labels: false", workflow)
        self.assertIn("configuration-path: .github/labeler.yml", workflow)
        self.assertNotIn("matrix:", workflow,
                         "the label job fans out a matrix leg per pull request; GitHub caps a matrix at 256 jobs, "
                         "so a full re-label would fail at expansion. One actions/labeler run takes several "
                         "pr-number values.")

    def test_label_job_skips_when_nothing_needs_a_label(self):
        workflow = read_workflow(ROOT)
        self.assertIn("if: ${{ needs.list.outputs.numbers != '' }}", workflow,
                      "the label job has no guard for an empty list: actions/labeler would run with no pr-number "
                      "and fail to detect one from a schedule event")

    def test_jobs_have_timeouts_permissions_and_concurrency(self):
        workflow = read_workflow(ROOT)
        self.assertIn("permissions: {}", workflow, "the workflow no longer starts with empty permissions")
        self.assertIn("group: area-labels", workflow)
        jobs = re.findall(r"(?m)^  (list|label):\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", workflow, re.S)
        self.assertEqual({name for name, _ in jobs}, {"list", "label"})
        for name, job in jobs:
            with self.subTest(job=name):
                self.assertIn("timeout-minutes:", job, f"the {name} job has no timeout")
                self.assertIn("permissions:", job, f"the {name} job has no permissions block")

    def run_list_step(self, tmp, fixture, label_all, fail_gh=False):
        """Run the list step's script with a stub `gh` serving `fixture`; return (returncode, stdout+stderr)."""
        bash = git_bash()
        fixture_path = os.path.join(tmp, "prs.json")
        with open(fixture_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(fixture, f)
        bindir = os.path.join(tmp, "bin")
        os.makedirs(bindir, exist_ok=True)
        stub = os.path.join(bindir, "gh")
        with open(stub, "w", encoding="utf-8", newline="\n") as f:
            # The stub serves the fixture but checks the call asks for what the step needs, so a regression in
            # the `gh pr list` arguments is caught instead of silently served.
            f.write("#!/bin/sh\n"
                    "case \" $* \" in\n"
                    "  *' --state open '*) : ;;\n"
                    "  *) echo 'gh stub: expected --state open' >&2; exit 1 ;;\n"
                    "esac\n"
                    "case \" $* \" in\n"
                    "  *' --limit 1000 '*) : ;;\n"
                    "  *) echo 'gh stub: expected --limit 1000' >&2; exit 1 ;;\n"
                    "esac\n"
                    "case \" $* \" in\n"
                    "  *'number,updatedAt,labels'*) : ;;\n"
                    "  *) echo 'gh stub: expected --json number,updatedAt,labels' >&2; exit 1 ;;\n"
                    "esac\n"
                    "case \" $* \" in\n"
                    "  *' --repo owner/repo '*) : ;;\n"
                    "  *) echo 'gh stub: expected --repo owner/repo' >&2; exit 1 ;;\n"
                    "esac\n"
                    "if [ -n \"${GH_FAIL:-}\" ]; then echo 'gh stub: failing on purpose' >&2; exit 1; fi\n"
                    "cat '%s'\n" % fixture_path.replace("'", "'\\''"))
        os.chmod(stub, 0o755)
        step_path = os.path.join(tmp, "step.sh")
        with open(step_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(step_script(ROOT, LIST_STEP))
        out_path = tempfile.mktemp(prefix="gh-output-", dir=tmp)
        env = dict(os.environ, PATH=bindir + os.pathsep + os.environ.get("PATH", ""),
                   GITHUB_OUTPUT=out_path, GH_TOKEN="test", GH_REPO="owner/repo")
        if label_all is None:
            env.pop("LABEL_ALL", None)
        else:
            env["LABEL_ALL"] = label_all
        if fail_gh:
            env["GH_FAIL"] = "1"
        # GitHub runs `shell: bash` as `bash --noprofile --norc -eo pipefail {0}`.
        result = subprocess.run([bash, "--noprofile", "--norc", "-eo", "pipefail", step_path],
                                cwd=tmp, env=env, capture_output=True, text=True, timeout=60)
        # A failed `gh pr list` exits before writing anything: the output stays empty.
        output = ""
        if os.path.isfile(out_path):
            with open(out_path, encoding="utf-8") as f:
                output = f.read()
        return result, output

    def test_list_step_selection(self):
        bash = git_bash()
        if not bash:
            # On a runner a missing bash would turn this check into a silent skip.
            self.assertFalse(os.environ.get("GITHUB_ACTIONS"), "no bash found on the CI runner")
            self.skipTest("needs bash (Git for Windows on Windows)")
        if not has_gnu_date():
            self.skipTest("needs GNU date (the ubuntu runner has it)")
        with tempfile.TemporaryDirectory() as tmp:
            cases = (
                # LABEL_ALL unset (the step's default) and empty (what a schedule event renders) agree.
                (None, [101, 102, 104, 105]),
                ("", [101, 102, 104, 105]),
                ("true", [101, 102, 103, 104, 105, 106, 107]),
            )
            for label_all, expected in cases:
                with self.subTest(label_all=label_all):
                    result, output = self.run_list_step(tmp, FIXTURE, label_all)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(numbers_output(output), expected,
                                     f"with LABEL_ALL={label_all!r}: {result.stdout}")
                    self.assertNotIn("::warning::", result.stdout + result.stderr)
            with self.subTest(label_all="empty selection"):
                stale = [dict(p, updatedAt=iso(30), labels=[{"name": "area: docs"}]) for p in FIXTURE]
                result, output = self.run_list_step(tmp, stale, None)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(numbers_output(output), [],
                                 "a selection of nothing must write an empty numbers=, so the label job is skipped")
            with self.subTest(label_all="gh failure"):
                result, _ = self.run_list_step(tmp, FIXTURE, None, fail_gh=True)
                self.assertNotEqual(result.returncode, 0,
                                    "a failed `gh pr list` must fail the step, not hand the label job an empty list")
            with self.subTest(label_all="1000 listed"):
                big = [{"number": 1000 + i, "updatedAt": iso(30), "labels": [{"name": "area: docs"}]}
                       for i in range(1000)]
                result, output = self.run_list_step(tmp, big, None)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(numbers_output(output), [])
                self.assertIn("::warning::at the 1000-PR list limit", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

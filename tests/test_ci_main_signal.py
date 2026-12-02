"""Bounded nightly main signal without expanding the per-push runner queue. No hosted CI required."""
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = {"ci": "23 3 * * *"}
DEPRECATED_RUNTIME_WORKFLOWS = ("runtime", "xma2-decoder")
SUFFIX = (
    "${{ github.event_name }}-${{ github.event.pull_request.number || "
    "(github.event_name == 'push' && github.ref) || github.run_id }}"
)


def workflow(name):
    return (ROOT / ".github" / "workflows" / (name + ".yml")).read_text(encoding="utf-8")


def group(name, event, run_id, *, ref="refs/heads/main", pr=None):
    """Model the exact expression asserted below, not GitHub's scheduler or runner availability."""
    key = pr or (ref if event == "push" else None) or run_id
    return f"{name}-{event}-{key}"


class MainSignal(unittest.TestCase):
    def test_one_daily_schedule_per_active_workflow(self):
        for name, cron in WORKFLOWS.items():
            with self.subTest(workflow=name):
                text = workflow(name)
                self.assertEqual(re.findall(r'^    - cron: "([^"]+)"$', text, re.M), [cron])
                self.assertIn("  schedule:\n", text)
                self.assertEqual(cron.split()[2:], ["*", "*", "*"])

    def test_push_pr_and_manual_triggers_remain(self):
        for name in WORKFLOWS:
            text = workflow(name)
            for trigger in ("push", "pull_request", "workflow_dispatch"):
                self.assertRegex(text, rf"(?m)^  {trigger}:")
            self.assertRegex(text, r"(?m)^    branches: \[main\]$")

    def test_existing_coalescing_expression_is_unchanged(self):
        for name in WORKFLOWS:
            self.assertIn("  group: " + name + "-" + SUFFIX + "\n", workflow(name))

    def test_only_pull_requests_cancel_running_jobs(self):
        for name in WORKFLOWS:
            self.assertIn(
                "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n",
                workflow(name),
            )

    def test_groups_keep_bursts_bounded_and_schedules_independent(self):
        for name in WORKFLOWS:
            self.assertEqual(group(name, "push", 1), group(name, "push", 2))
            self.assertEqual(group(name, "pull_request", 1, pr=771), group(name, "pull_request", 2, pr=771))
            self.assertNotEqual(group(name, "pull_request", 1, pr=771), group(name, "pull_request", 2, pr=782))
            self.assertNotEqual(group(name, "schedule", 1), group(name, "push", 1))
            self.assertNotEqual(group(name, "schedule", 1), group(name, "schedule", 2))
            self.assertNotEqual(group(name, "workflow_dispatch", 1), group(name, "schedule", 1))

    def test_jobs_are_not_restricted_to_push_events(self):
        # A job that runs only on push would leave the nightly snapshot without it. change-scope is the exception:
        # it runs on pull requests and pushes and only decides what the other jobs skip.
        for name in WORKFLOWS:
            jobs = workflow(name).split("\njobs:\n", 1)[1]
            for job, body in re.findall(r"(?ms)^  ([A-Za-z0-9_-]+):\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", jobs):
                if job == "change-scope":
                    continue
                with self.subTest(workflow=name, job=job):
                    self.assertNotRegex(body, r"(?m)^\s+if:.*github\.event_name\s*==\s*'push'")

    def test_merge_queue_shortcut_never_skips_the_nightly_snapshot(self):
        # change-scope may skip a push the merge queue already passed, but only a push: the daily scheduled run and
        # a manual dispatch still run every job on main.
        text = workflow("ci")
        scope = re.search(r"(?ms)^  change-scope:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n)", text).group(1)
        step = re.search(r"(?ms)- name: Check whether the merge queue already passed this commit\n(.*?)\n      - ", scope)
        self.assertIsNotNone(step, "change-scope no longer has the merge-queue step; update this test with it")
        self.assertRegex(step.group(1), r"(?m)^\s+if: github\.event_name == 'push'$")
        self.assertIn("event=merge_group&head_sha=$GITHUB_SHA&status=success", step.group(1))

    def test_legacy_runtime_workflows_are_manual_dispatch_only(self):
        # Legacy C++ runtime/ is deprecated in favor of d3d12/ and the new Rust Vulkan runtime,
        # so its workflows are excluded from automatic push, pull_request, and scheduled CI runs.
        for name in DEPRECATED_RUNTIME_WORKFLOWS:
            with self.subTest(workflow=name):
                text = workflow(name)
                self.assertRegex(text, r"(?m)^  workflow_dispatch:\s*$")
                for trigger in ("push", "pull_request", "schedule"):
                    self.assertNotRegex(text, rf"(?m)^  {trigger}:")
                self.assertIn("  cancel-in-progress: false\n", text)
        # When runtime.yml is dispatched manually, the Wine artifact consumer still needs a real artifact.
        runtime = workflow("runtime")
        self.assertIn("needs.windows.outputs.wine-artifact == 'success'", runtime)


if __name__ == "__main__":
    unittest.main()

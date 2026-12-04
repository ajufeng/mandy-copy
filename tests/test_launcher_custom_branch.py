"""tools/leonida_launcher.py: a custom branch typed in Settings (Mandy repository -> Branch) is followed by the copy
in use. On beta it is not silently ignored: the launcher offers to switch to the main copy and move it to that
branch (beta_custom_plan), then updates it once restarted (start_update_due). Nothing is started or downloaded.

    python -I tests/test_launcher_custom_branch.py -v
"""
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import leonida_launcher as launcher  # noqa: E402

BRANCH = "test/main-0312"


def settings(**changes):
    value = dict(launcher.DEFAULTS)
    value.update(changes)
    return value


class CustomBranchTests(unittest.TestCase):
    def test_only_a_valid_branch_other_than_main_and_beta_is_custom(self):
        self.assertEqual(launcher.custom_branch(f"  {BRANCH} "), BRANCH)
        for name in ("", "  ", "main", "beta", "a b", "-x", "x..y"):
            self.assertIsNone(launcher.custom_branch(name), name)

    def test_on_beta_a_custom_branch_switches_to_the_main_copy_and_moves_it(self):
        plan = launcher.beta_custom_plan("beta", BRANCH)
        self.assertEqual((plan["action"], plan["confirm"], plan["then"]), ("main_custom", True, "restart"))
        self.assertEqual(plan["changes"], {"channel": "main", "repo_branch": BRANCH, "update_on_start": BRANCH})
        # What the restarted launcher reads: the main copy in use, following the branch, its update due once.
        after = dict(settings(channel="beta"), **plan["changes"])
        home = os.path.abspath("C:/Mandy/repo")
        self.assertEqual(launcher.active_channel(after, home, lambda _f: True), "main")
        self.assertEqual(launcher.channel_repo(after, home, lambda _f: True), home)
        self.assertEqual(launcher.followed_branch(after, "main"), BRANCH)
        self.assertEqual(launcher.start_update_due(after, "main"), BRANCH)
        self.assertIn(BRANCH, launcher.custom_switch_text(BRANCH))

    def test_the_branch_menu_then_shows_the_custom_branch_and_offers_main_and_beta(self):
        after = settings(channel="main", repo_branch=BRANCH)
        self.assertEqual(launcher.branch_menu(after, "main"), (BRANCH, ["main", "beta", BRANCH]))
        rows = launcher.branch_menu_rows(after, "main")
        self.assertEqual([(r["value"], r["active"]) for r in rows], [("main", False), ("beta", False), (BRANCH, True)])
        back = launcher.branch_menu_plan(after, "main", "main", beta_present=True)
        self.assertEqual((back["action"], back["changes"]["repo_branch"]), ("main_update", "main"))
        self.assertEqual(launcher.branch_menu_plan(after, "main", "beta", True)["action"], "beta")

    def test_on_main_a_custom_branch_is_the_one_update_moves_to(self):
        self.assertIsNone(launcher.beta_custom_plan("main", BRANCH))   # the existing Update Mandy does it
        self.assertEqual(launcher.followed_branch(settings(repo_branch=BRANCH), "main"), BRANCH)
        self.assertEqual(launcher.source_branch(settings(repo_branch=BRANCH)), BRANCH)

    def test_beta_itself_keeps_following_beta(self):
        self.assertEqual(launcher.followed_branch(settings(repo_branch=BRANCH, channel="beta"), "beta"), "beta")
        self.assertIsNone(launcher.start_update_due(settings(repo_branch=BRANCH, update_on_start=BRANCH), "beta"))

    def test_an_empty_field_is_main_again(self):
        stored = launcher.stored_branch(BRANCH, "")
        self.assertEqual(stored, "main")
        self.assertEqual(launcher.followed_branch(settings(repo_branch=stored), "main"), "main")
        self.assertIsNone(launcher.beta_custom_plan("beta", ""))
        # A switch asked for a branch since cleared does not run.
        self.assertIsNone(launcher.start_update_due(settings(repo_branch=stored, update_on_start=BRANCH), "main"))

    def test_an_invalid_name_is_refused_with_the_existing_message(self):
        self.assertEqual(launcher.branch_problem("test main"),
                         "The branch is not a valid git branch name (no spaces, no .., not starting with -).")
        self.assertIsNone(launcher.beta_custom_plan("beta", "test main"))

    def test_the_request_survives_the_settings_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "launcher.json")
            saved = launcher.load_settings(path)
            saved.update(launcher.beta_custom_plan("beta", BRANCH)["changes"])
            launcher.save_settings(saved, path)
            loaded = launcher.load_settings(path)
            self.assertEqual((loaded["channel"], loaded["repo_branch"], loaded["update_on_start"]),
                             ("main", BRANCH, BRANCH))
        self.assertEqual(launcher.normalise({"update_on_start": 3})["update_on_start"], "")

    def test_picking_the_custom_branch_from_beta_moves_the_main_copy_to_it(self):
        plan = launcher.branch_menu_plan(settings(repo_branch=BRANCH), "beta", BRANCH, beta_present=True)
        self.assertEqual((plan["action"], plan["then"]), ("main", "restart"))
        self.assertEqual(launcher.start_update_due(dict(settings(repo_branch=BRANCH), **plan["changes"]), "main"),
                         BRANCH)


if __name__ == "__main__":
    unittest.main()

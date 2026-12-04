"""tools/leonida_launcher.py: the What's new page's changelog reading (LAUNCHER-WHATS-NEW). No game data, no network.

    python -I tests/test_launcher_whats_new.py -v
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

OLD = """# Changelog

Intro text, not a change (#1).

## December 3, 2026

- Setup v1.0.1 (first installer).
"""

NEW = """# Changelog

Intro text, not a change (#1).

## December 4, 2026

### Crashes and device losses
- Fewer device losses (0x887A0005):
  - command lists handle more memory waits
    (#3439);
  - background compilation is off on NVIDIA with Developer Mode (#3437, with #3301).
- No more **0xC0000094** after the first upscale: a `safe` stand-in (#3443).

### Launcher
- A failed start is reported to the
  launcher (#3220).

### Known issues
- With no controller, prompts show PlayStation icons: `LEONIDA_PROMPTS_PAD=xbox`.

## December 3, 2026

- Setup v1.0.1 (first installer).
"""


def entries(days):
    return [e["text"] for d in days for c in d["categories"] for e in c["entries"]]


class ParseTests(unittest.TestCase):
    def test_days_categories_and_entries(self):
        days = launcher.parse_changelog(NEW)
        self.assertEqual([d["day"] for d in days], ["December 4, 2026", "December 3, 2026"])
        self.assertEqual([c["name"] for c in days[0]["categories"]],
                         ["Crashes and device losses", "Launcher", "Known issues"])
        self.assertEqual([c["name"] for c in days[1]["categories"]], [""])   # a day with no ###
        self.assertEqual(launcher.changelog_count(days), 5)
        self.assertEqual(launcher.changelog_categories(days), ["Crashes and device losses", "Launcher",
                                                               "Known issues"])

    def test_wrapped_lines_sub_lines_refs_and_markdown(self):
        crashes = launcher.parse_changelog(NEW)[0]["categories"][0]["entries"]
        first, second = crashes
        self.assertEqual(first["text"], "Fewer device losses (0x887A0005):")
        self.assertEqual(first["refs"], "")
        self.assertEqual([s["text"] for s in first["subs"]], ["command lists handle more memory waits",
                                                              "background compilation is off on NVIDIA with "
                                                              "Developer Mode"])
        self.assertEqual([s["refs"] for s in first["subs"]], ["#3439", "#3437, with #3301"])
        self.assertEqual(second["text"], "No more 0xC0000094 after the first upscale: a safe stand-in")
        self.assertEqual(second["refs"], "#3443")
        launcher_entry = launcher.parse_changelog(NEW)[0]["categories"][1]["entries"][0]
        self.assertEqual((launcher_entry["text"], launcher_entry["refs"]),
                         ("A failed start is reported to the launcher", "#3220"))

    def test_day_headings_are_kept_as_written(self):
        days = launcher.parse_changelog("## December 4, 2026\n- a\n## 2026-12-03\n- b\n")
        self.assertEqual([d["day"] for d in days], ["December 4, 2026", "2026-12-03"])

    def test_intro_and_empty_text(self):
        self.assertEqual(launcher.parse_changelog("# Changelog\n\n- not a day yet\n"), [])
        self.assertEqual(launcher.parse_changelog(""), [])
        self.assertEqual(launcher.parse_changelog(None), [])

    def test_known_issues(self):
        days = launcher.parse_changelog(NEW)
        known = [c for c in days[0]["categories"] if launcher.is_known_issues(c["name"])]
        self.assertEqual(len(known), 1)
        self.assertTrue(launcher.is_known_issues(" known Issues "))
        self.assertFalse(launcher.is_known_issues("Launcher"))
        only = launcher.changelog_filter(days, "Known issues")
        self.assertEqual(entries(only), ["With no controller, prompts show PlayStation icons: "
                                         "LEONIDA_PROMPTS_PAD=xbox."])
        self.assertIs(launcher.changelog_filter(days, ""), days)


class NewsTests(unittest.TestCase):
    def test_only_the_entries_the_update_added(self):
        news = launcher.changelog_news(OLD, NEW)
        self.assertEqual([d["day"] for d in news], ["December 4, 2026"])
        self.assertEqual(launcher.changelog_count(news), 4)
        self.assertNotIn("Setup v1.0.1 (first installer).", entries(news))

    def test_a_rewrapped_or_moved_entry_is_not_new(self):
        rewrapped = NEW.replace("A failed start is reported to the\n  launcher (#3220).",
                                "A failed start is reported to the launcher (#3220).")
        self.assertEqual(launcher.changelog_news(NEW, rewrapped), [])
        line = "- A failed start is reported to the launcher (#3220).\n"
        moved = rewrapped.replace(line, "").replace("- Setup v1.0.1", line + "- Setup v1.0.1")
        self.assertNotEqual(moved, rewrapped)
        self.assertEqual(launcher.changelog_news(rewrapped, moved), [])

    def test_an_edited_entry_and_a_new_sub_line_count(self):
        edited = NEW.replace("PlayStation icons", "PlayStation buttons")
        news = launcher.changelog_news(NEW, edited)
        self.assertEqual(launcher.changelog_count(news), 1)
        self.assertEqual(news[0]["categories"][0]["name"], "Known issues")
        more = NEW.replace("  - background", "  - a third wait (#3450);\n  - background")
        self.assertEqual(entries(launcher.changelog_news(NEW, more)), ["Fewer device losses (0x887A0005):"])

    def test_the_same_entry_twice_counts_twice(self):
        twice = NEW.replace("- Setup v1.0.1 (first installer).\n",
                            "- Setup v1.0.1 (first installer).\n- Setup v1.0.1 (first installer).\n")
        self.assertEqual(launcher.changelog_count(launcher.changelog_news(NEW, twice)), 1)

    def test_first_run_or_no_previous_file_shows_the_latest_day(self):
        for old in (None, "", "# Changelog\n\nNo day yet.\n"):
            news = launcher.changelog_news(old, NEW)
            self.assertEqual([d["day"] for d in news], ["December 4, 2026"])
            self.assertEqual(launcher.changelog_count(news), 4)

    def test_toast_text(self):
        news = launcher.changelog_news(OLD, NEW)
        self.assertEqual(launcher.news_toast_text(news), "Fewer device losses (0x887A0005), and 3 more.")
        one = launcher.changelog_filter(news, "Launcher")
        self.assertEqual(launcher.news_toast_text(one), "A failed start is reported to the launcher.")
        self.assertEqual(launcher.news_toast_text([]), "")


HEAD_A, HEAD_B, HEAD_C = "a" * 40, "b" * 40, "c" * 40


class StateTests(unittest.TestCase):
    def test_settings_round_trip_per_copy(self):
        settings = dict(launcher.DEFAULTS)
        self.assertEqual(launcher.news_state(settings, "main"), launcher.NEWS_BLANK)
        main = dict(launcher.NEWS_BLANK, head=HEAD_A, unseen=3, toast=True)
        settings["whats_new"] = launcher.news_store(settings, "main", main)
        beta = dict(launcher.NEWS_BLANK, head=HEAD_B)
        settings["whats_new"] = launcher.news_store(settings, "beta", beta)
        self.assertEqual(launcher.news_state(settings, "main"), main)   # beta's record leaves main's alone
        self.assertEqual(launcher.news_state(settings, "beta"), beta)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "launcher.json")
            launcher.save_settings(settings, path)
            self.assertEqual(launcher.news_state(launcher.load_settings(path), "main"), main)

    def test_bad_records_fall_back(self):
        for value in ("not json", "[1]", json.dumps({"main": 3}),
                      json.dumps({"main": {"head": 5, "unseen": "x", "toast": 1}})):
            self.assertEqual(launcher.news_state({"whats_new": value}, "main"), launcher.NEWS_BLANK)
        self.assertEqual(launcher.news_state({"whats_new": json.dumps({"main": {"unseen": -4}})}, "main")["unseen"], 0)

    def test_first_start_only_notes_the_commit(self):
        state = launcher.news_after(launcher.NEWS_BLANK, HEAD_A, NEW, lambda c: OLD)
        self.assertEqual(state, dict(launcher.NEWS_BLANK, head=HEAD_A))

    def test_an_update_with_new_entries_sets_the_badge_and_the_banner(self):
        state = dict(launcher.NEWS_BLANK, head=HEAD_A)
        asked = []
        state = launcher.news_after(state, HEAD_B, NEW, lambda c: asked.append(c) or OLD)
        self.assertEqual(asked, [HEAD_A])
        self.assertEqual(state, {"head": HEAD_B, "from": HEAD_A, "to": HEAD_B, "unseen": 4, "toast": True})
        page = launcher.news_page(state, NEW, {HEAD_A: OLD}.get)
        self.assertFalse(page["missing"] or page["first"])
        self.assertEqual((page["from"], page["to"]), (HEAD_A, HEAD_B))
        self.assertEqual(launcher.changelog_count(page["days"]), 4)
        # Started again on the same commit (the restart after an update of the launcher): the banner is still due.
        self.assertEqual(launcher.news_after(state, HEAD_B, NEW, {HEAD_A: OLD}.get), state)

    def test_two_updates_before_the_page_is_opened_add_up(self):
        middle = NEW.replace("### Known issues", "### Graphics\n- Mesh pipelines (#3128).\n\n### Known issues")
        state = dict(launcher.NEWS_BLANK, head=HEAD_A)
        state = launcher.news_after(state, HEAD_B, NEW, {HEAD_A: OLD, HEAD_B: NEW}.get)
        state = launcher.news_after(state, HEAD_C, middle, {HEAD_A: OLD, HEAD_B: NEW}.get)
        self.assertEqual((state["from"], state["to"], state["unseen"]), (HEAD_A, HEAD_C, 5))
        # Once opened (unseen 0), the next update counts from the commit before it only.
        seen = dict(state, unseen=0, toast=False)
        later = launcher.news_after(dict(seen, head=HEAD_B), HEAD_C, middle, {HEAD_B: NEW}.get)
        self.assertEqual((later["from"], later["unseen"]), (HEAD_B, 1))

    def test_an_update_without_new_entries_keeps_the_last_news(self):
        seen = {"head": HEAD_B, "from": HEAD_A, "to": HEAD_B, "unseen": 0, "toast": False}
        state = launcher.news_after(seen, HEAD_C, NEW, {HEAD_B: NEW}.get)
        self.assertEqual(state, dict(seen, head=HEAD_C))

    def test_unreadable_previous_commit_gives_no_banner(self):
        state = launcher.news_after(dict(launcher.NEWS_BLANK, head=HEAD_A), HEAD_B, NEW, lambda c: None)
        self.assertEqual((state["head"], state["unseen"], state["toast"]), (HEAD_B, 0, False))

    def test_missing_changelog_hides_the_badge(self):
        state = {"head": HEAD_A, "from": HEAD_A, "to": HEAD_A, "unseen": 4, "toast": True}
        after = launcher.news_after(state, HEAD_B, None, lambda c: OLD)
        self.assertEqual((after["head"], after["unseen"], after["toast"]), (HEAD_B, 0, False))
        page = launcher.news_page(after, None, lambda c: OLD)
        self.assertTrue(page["missing"])
        self.assertEqual(page["days"], [])

    def test_page_without_an_update_shows_the_latest_day(self):
        page = launcher.news_page(dict(launcher.NEWS_BLANK, head=HEAD_A), NEW, lambda c: OLD)
        self.assertTrue(page["first"])
        self.assertEqual([d["day"] for d in page["days"]], ["December 4, 2026"])


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class GitTests(unittest.TestCase):
    """read_changelog, changelog_at and repo_head on a real repository (main and a beta copy beside it)."""

    def git(self, repo, *args):
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True,
                              stdin=subprocess.DEVNULL).stdout.strip()

    def make_repo(self, tmp, name, text):
        repo = os.path.join(tmp, name)
        os.makedirs(repo)
        self.git(repo, "init", "-q")
        self.git(repo, "config", "user.email", "test@example.invalid")
        self.git(repo, "config", "user.name", "test")
        self.git(repo, "config", "core.autocrlf", "false")
        if text is not None:
            Path(repo, "CHANGELOG.md").write_text(text, encoding="utf-8", newline="\n")
        Path(repo, "README.md").write_text("x\n", encoding="utf-8", newline="\n")
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", "one")
        return repo

    def test_old_and_new_file_through_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = self.make_repo(tmp, "main", OLD)
            old = launcher.repo_head(repo)
            self.assertRegex(old, r"^[0-9a-f]{40}$")
            Path(repo, "CHANGELOG.md").write_text(NEW, encoding="utf-8", newline="\n")
            self.git(repo, "commit", "-q", "-am", "two")
            new = launcher.repo_head(repo)
            self.assertEqual(launcher.changelog_at(repo, old), OLD)
            self.assertIsNone(launcher.changelog_at(repo, "0" * 40))
            self.assertIsNone(launcher.changelog_at(repo, "HEAD; rm"))   # only a hash goes to git
            self.assertEqual(launcher.read_changelog(repo), NEW)
            state = launcher.news_after(dict(launcher.NEWS_BLANK, head=old), new, launcher.read_changelog(repo),
                                        lambda c: launcher.changelog_at(repo, c))
            self.assertEqual((state["from"], state["to"], state["unseen"]), (old, new, 4))

    def test_copy_before_the_changelog_and_beta_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_copy = self.make_repo(tmp, "old", None)
            self.assertIsNone(launcher.read_changelog(old_copy))
            self.assertIsNone(launcher.changelog_at(old_copy, launcher.repo_head(old_copy)))
            self.assertTrue(launcher.news_page(launcher.NEWS_BLANK, None)["missing"])
            # The beta copy reads its own file, never main's.
            main = self.make_repo(tmp, "repo", OLD)
            beta = self.make_repo(tmp, "repo-beta", NEW)
            self.assertEqual(launcher.read_changelog(main), OLD)
            self.assertEqual(launcher.read_changelog(beta), NEW)
            self.assertEqual(launcher.beta_folder({}, main), os.path.abspath(beta))
            self.assertEqual(launcher.repo_head(os.path.join(tmp, "nothing")), "")


if __name__ == "__main__":
    unittest.main()

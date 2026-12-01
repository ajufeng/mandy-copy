"""tools/prompt_glyph_movies.py: the step that builds the two button prompt movies where the D3D12 runtime looks
for them writes them once, rebuilds only its own, and never touches or shadows a movie the player made. No game
file: the archive is missing here, so the standalone movies are built, and the slow keyboard set is stood in for."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import prompt_glyph_movies as pgm  # noqa: E402
import ps_prompt_glyphs as ps  # noqa: E402

STANDIN = ps.pad_movie(ps.build(), pgm.MOVIE_SIZE)


class Step(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = self.tmp.name
        self.exe_dir = os.path.join(root, "target", "diag")
        self.dest = os.path.join(root, "target")
        self.above = os.path.join(root, "repo")
        for d in (self.exe_dir, self.above):
            os.makedirs(d)
        self.dirs = [self.exe_dir, self.dest, self.above]
        self.calls = []
        was = dict(pgm.BUILDERS)
        self.addCleanup(pgm.BUILDERS.update, was)

        def keyboard(archive, pictures):
            self.calls.append(("keyboard", archive, pictures))
            return STANDIN, "standalone"

        pgm.BUILDERS["keyboard"] = keyboard
        self.logged = []

    def run_step(self, env=None, pictures=None):
        return pgm.build_movies(None, self.dest, pictures, self.dirs, env or {}, self.logged.append)

    def path(self, which, folder=None):
        return os.path.join(folder or self.dest, pgm.SETS[which][0])

    def test_both_movies_are_built_once_with_a_stamp(self):
        done = self.run_step()
        self.assertEqual(done, {"keyboard": "built (standalone)", "PlayStation": "built (standalone)",
                                "live": "left out: it needs the title's movie (data.rpf)"})
        for which in ("keyboard", "PlayStation"):
            with open(self.path(which), "rb") as f:
                data = f.read()
            self.assertEqual(len(data), 28148)
            self.assertEqual(data[:3], b"GFX")
            self.assertIsNotNone(pgm.stamp_of(self.path(which)))
            with open(self.path(which) + ".stamp", "rb") as f:
                self.assertNotIn(b"\r\n", f.read())
        self.assertEqual(len(self.logged), 1, "one line when something was built")
        self.assertEqual(self.calls, [("keyboard", None, None)])
        # Nothing changed: nothing is built or said.
        self.assertEqual(self.run_step(), {"keyboard": "up to date", "PlayStation": "up to date",
                                           "live": "left out: it needs the title's movie (data.rpf)"})
        self.assertEqual(len(self.logged), 1)
        self.assertEqual(len(self.calls), 1)

    def test_a_movie_of_the_player_s_is_left_alone_and_never_shadowed(self):
        self.run_step()
        theirs = self.path("keyboard", self.above)
        with open(theirs, "wb") as f:
            f.write(b"mine")
        done = self.run_step()
        self.assertTrue(done["keyboard"].startswith("left alone"), done)
        self.assertFalse(os.path.exists(self.path("keyboard")), "ours would be found before theirs: removed")
        self.assertFalse(os.path.exists(self.path("keyboard") + ".stamp"))
        with open(theirs, "rb") as f:
            self.assertEqual(f.read(), b"mine")
        self.assertEqual(done["PlayStation"], "up to date")

    def test_a_movie_the_player_put_in_its_place_is_not_overwritten(self):
        self.run_step()
        target = self.path("PlayStation")
        with open(target, "wb") as f:
            f.write(b"x" * 28148)  # the stamp no longer matches: the player's now
        done = self.run_step()
        self.assertTrue(done["PlayStation"].startswith("left alone"), done)
        with open(target, "rb") as f:
            self.assertEqual(f.read(), b"x" * 28148)

    def test_a_set_whose_variable_is_set_is_not_built(self):
        done = self.run_step(env={"LEONIDA_PC_GLYPHS": "off"})
        self.assertEqual(done["keyboard"], "left alone: LEONIDA_PC_GLYPHS is set")
        self.assertFalse(os.path.exists(self.path("keyboard")))
        self.assertEqual(done["PlayStation"], "built (standalone)")

    def test_new_inputs_rebuild_this_step_s_own_movie(self):
        self.run_step()
        pictures = os.path.join(self.tmp.name, "pictures")
        os.makedirs(pictures)
        done = self.run_step(pictures=pictures)
        self.assertEqual(done["keyboard"], "built (standalone)")
        self.assertEqual(self.calls[-1], ("keyboard", None, pictures))
        with open(self.path("keyboard") + ".stamp", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["pictures"], "yours")

    def test_a_failure_is_reported_and_the_other_set_still_built(self):
        def broken(archive, pictures):
            raise ValueError("no room")

        pgm.BUILDERS["keyboard"] = broken
        done = self.run_step()
        self.assertEqual(done["keyboard"], "failed: no room")
        self.assertEqual(done["PlayStation"], "built (standalone)")
        self.assertTrue(any("not built (no room)" in line for line in self.logged))

    def test_the_live_movie_is_built_over_the_title_s_and_follows_the_keyboard_pictures(self):
        game = os.path.join(self.tmp.name, "game")
        os.makedirs(game)
        with open(os.path.join(game, "data.rpf"), "wb") as f:
            f.write(b"stand-in")
        built = []

        def stub(which):
            def build(archive, pictures):
                built.append((which, archive, pictures))
                return STANDIN, "over the title's movie"
            return build

        for which in pgm.SETS:
            pgm.BUILDERS[which] = stub(which)
        done = pgm.build_movies(game, self.dest, None, self.dirs, {}, self.logged.append)
        self.assertEqual(done["live"], "built (over the title's movie)")
        self.assertTrue(os.path.isfile(self.path("live")))
        self.assertEqual(self.run_step()["live"], "left out: it needs the title's movie (data.rpf)")
        self.assertFalse(os.path.exists(self.path("live")), "a live movie of an archive no longer there is removed")
        env = {"LEONIDA_PS_LIVE_GLYPHS": "off"}
        done = pgm.build_movies(game, self.dest, None, self.dirs, env, self.logged.append)
        self.assertEqual(done["live"], "left alone: LEONIDA_PS_LIVE_GLYPHS is set")
        # The keyboard pictures are part of the live movie's inputs.
        self.assertNotEqual(pgm.inputs_digest("live", None, None), pgm.inputs_digest("live", None, self.tmp.name))

    def test_a_failed_live_movie_says_what_the_player_gets(self):
        game = os.path.join(self.tmp.name, "game")
        os.makedirs(game)
        with open(os.path.join(game, "data.rpf"), "wb") as f:
            f.write(b"not a movie")
        pgm.BUILDERS["PlayStation"] = lambda archive, pictures: (STANDIN, "standalone")
        done = pgm.build_movies(game, self.dest, None, self.dirs, {}, self.logged.append)
        self.assertTrue(done["live"].startswith("failed"), done)
        self.assertTrue(any("keep the device in use at start" in line for line in self.logged), self.logged)

    def test_the_runtime_s_folders_are_searched(self):
        dirs = pgm.search_dirs(os.path.join("C:\\", "x", "leonida"))
        self.assertEqual(dirs[0], os.path.join("C:\\", "x", "leonida", "d3d12", "target", "diag"))
        self.assertIn(os.path.join("C:\\", "x", "leonida", "d3d12", "target", "release"), dirs)
        self.assertIn(pgm.default_dest(os.path.join("C:\\", "x", "leonida")), dirs)
        self.assertIn(os.path.join("C:\\", "x", "leonida"), dirs)


if __name__ == "__main__":
    unittest.main()

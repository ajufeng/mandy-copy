import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import call, patch

import space_guard


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.options = dict(system="system", output="output", temp="temp", cargo_target="cargo")
        self.volumes = {
            "system": (1, "system volume", "system"),
            "output": (2, "work volume", "output"),
            "temp": (2, "work volume", "temp"),
            "cargo": (1, "system volume", "cargo"),
            "extra": (2, "work volume", "extra"),
        }
        self.free = {"system": 50 * space_guard.GIB, "output": 50 * space_guard.GIB}
        self.probe = self.enterContext(
            patch.object(space_guard, "volume_for", side_effect=self.volumes.__getitem__)
        )
        self.usage = self.enterContext(
            patch.object(space_guard, "free_bytes", side_effect=self.free.__getitem__)
        )

    def test_aliases_merge_with_stricter_floor_and_additive_estimates(self):
        gib = space_guard.GIB
        statuses = space_guard.check_space(
            **self.options,
            start_system_gib=9,
            start_work_gib=10,
            full_replay=True,
            estimate_bytes=2 * gib,
            estimates=[("extra", 3 * gib)],
        )
        self.assertEqual(self.usage.call_args_list, [call("system"), call("output")])
        self.assertIn("system/pagefile, Cargo target", statuses[0])
        self.assertIn("requires 10.00 GiB", statuses[0])
        self.assertIn("output, temporary files, estimated work", statuses[1])
        self.assertIn("requires 27.00 GiB", statuses[1])

    def test_system_floor_can_block_healthy_work_volume(self):
        self.free["system"] = 7 * space_guard.GIB
        with self.assertRaisesRegex(space_guard.CapacityError, r"system volume .*requires 8.00 GiB"):
            space_guard.check_space(**self.options)

    def test_unprovisioned_commit_blocks_startup_on_the_system_volume(self):
        gib = space_guard.GIB
        self.free["system"] = 23 * gib
        with patch.object(space_guard, "system_commit_limit_bytes", return_value=46 * gib):
            with self.assertRaisesRegex(space_guard.CapacityError, r"16.00 GiB pagefile growth reserve.*requires 24.00 GiB"):
                space_guard.check_space(**self.options, system_commit_target_gib=62, minimum_start_system_gib=20)

    def test_game_startup_minimum_covers_transients_without_a_commit_gap(self):
        gib = space_guard.GIB
        self.free.update(system=19 * gib, output=8 * gib)
        with patch.object(space_guard, "system_commit_limit_bytes", return_value=62 * gib):
            with self.assertRaisesRegex(space_guard.CapacityError, r"system volume .*requires 20.00 GiB"):
                space_guard.check_space(**self.options, system_commit_target_gib=62, minimum_start_system_gib=20)
            self.free["system"] = 20 * gib
            statuses = space_guard.check_space(
                **self.options, system_commit_target_gib=62, minimum_start_system_gib=20,
            )
        self.assertIn("requires 20.00 GiB", statuses[0])
        self.assertIn("requires 8.00 GiB", statuses[1])

    def test_game_minimum_and_replay_add_once_on_the_system_volume(self):
        gib = space_guard.GIB
        self.volumes["output"] = self.volumes["system"]
        self.free["temp"] = 8 * gib
        self.free["system"] = 32 * gib
        with patch.object(space_guard, "system_commit_limit_bytes", return_value=60 * gib):
            statuses = space_guard.check_space(
                **self.options, full_replay=True, system_commit_target_gib=62, minimum_start_system_gib=20,
            )
        self.assertIn("requires 32.00 GiB", statuses[0])
        self.assertIn("requires 8.00 GiB", statuses[1])

    def test_provisioned_commit_is_not_charged_again(self):
        gib = space_guard.GIB
        self.free["system"] = 8 * gib
        with patch.object(space_guard, "system_commit_limit_bytes", return_value=62 * gib):
            statuses = space_guard.check_space(**self.options, system_commit_target_gib=62)
        self.assertIn("requires 8.00 GiB", statuses[0])
        self.assertNotIn("growth reserve", statuses[0])

    def test_pagefile_growth_and_replay_estimates_add_on_a_shared_volume(self):
        gib = space_guard.GIB
        self.volumes["output"] = self.volumes["system"]
        self.free["temp"] = 50 * gib
        with patch.object(space_guard, "system_commit_limit_bytes", return_value=46 * gib):
            statuses = space_guard.check_space(
                **self.options, start_work_gib=10, full_replay=True, system_commit_target_gib=62,
            )
        self.assertIn("pagefile growth reserve, output, Cargo target", statuses[0])
        self.assertIn("requires 38.00 GiB", statuses[0])
        self.assertIn("requires 10.00 GiB", statuses[1])

    def test_commit_measurement_is_required_only_for_opted_in_startup(self):
        with patch.object(space_guard, "system_commit_limit_bytes", side_effect=OSError("fixture")) as limit:
            space_guard.check_space(**self.options)
            space_guard.check_space(
                **self.options, runtime=True, system_commit_target_gib=62, minimum_start_system_gib=20,
            )
            limit.assert_not_called()
            with self.assertRaisesRegex(space_guard.CapacityError, "Cannot verify Windows system commit capacity"):
                space_guard.check_space(**self.options, system_commit_target_gib=62)

    def test_runtime_reserve_blocks_below_floor_and_allows_exact_floor(self):
        gib = space_guard.GIB
        self.free.update(system=5 * gib, output=4 * gib)
        self.assertEqual(
            len(space_guard.check_space(**self.options, runtime=True, full_replay=True, estimate_bytes=16 * gib)),
            2,
        )
        self.free["output"] -= 1
        with self.assertRaisesRegex(space_guard.CapacityError, r"work volume .*Free at least"):
            space_guard.check_space(**self.options, runtime=True)

    def test_reports_invalid_location_and_unreadable_volume(self):
        def volume_for(path):
            if path == "temp":
                raise FileNotFoundError("missing directory")
            return self.volumes[path]

        self.probe.side_effect = volume_for
        self.usage.side_effect = PermissionError("disk usage denied")
        with self.assertRaises(space_guard.CapacityError) as error:
            space_guard.check_space(**self.options)
        self.assertIn("Cannot check temporary files directory temp", str(error.exception))
        self.assertIn("Cannot read free space on system volume", str(error.exception))
        self.assertIn("Cannot read free space on work volume", str(error.exception))

    def test_refuses_negative_estimate(self):
        with self.assertRaisesRegex(space_guard.CapacityError, "non-negative integer"):
            space_guard.check_space(**self.options, estimate_bytes=-1)


class PathTests(unittest.TestCase):
    def test_cli_fails_closed_before_running_with_a_missing_directory(self):
        with tempfile.TemporaryDirectory() as root:
            script = Path(space_guard.__file__).resolve()
            result = subprocess.run(
                [
                    sys.executable, "-I", str(script),
                    "--system", root, "--output", str(Path(root) / "missing"),
                    "--temp", root, "--cargo-target", root,
                    "--start-system-gib", "0", "--start-work-gib", "0",
                ],
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Cannot check output directory", result.stderr)

    @unittest.skipUnless(os.name == "nt", "requires Windows directory junctions")
    def test_windows_junction_resolves_to_the_target_volume(self):
        with tempfile.TemporaryDirectory() as root:
            physical = Path(root) / "physical target"
            physical.mkdir()
            junction = Path(root) / "junction"
            subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(physical)],
                check=True,
                capture_output=True,
            )
            try:
                self.assertEqual(space_guard.volume_for(junction), space_guard.volume_for(physical))
            finally:
                junction.rmdir()


if __name__ == "__main__":
    unittest.main()

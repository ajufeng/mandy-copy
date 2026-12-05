"""Synthetic tests for the offline ExecuteIndirect and CPU A/B report."""

import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import indirect_census


EPOCH = dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc)
START_US = int(EPOCH.timestamp()) * 1_000_000


def clock(frame):
    return START_US + frame * 10_000


def log_row(time, level, target, message):
    stamp = EPOCH + dt.timedelta(microseconds=time - START_US)
    return f"{stamp.isoformat()} {level} {target}: {message}\n"


def census_row(frame, passes=12, counted=2):
    return log_row(
        clock(frame) + 100, "INFO", "leonida_gpu::indirect::census",
        f"indirect-clamp: frames=300 passes={passes} per_frame=0 batched=8 single=4 with_count={counted} "
        "by_reason{count=2, records=0, in_place=0, off=2, no_batch=0, no_room=0} "
        "by_kind{draw=8, indexed=0, dispatch=4, mesh=0}",
    )


def phase_row(phase, frame, host, *, cpu=True, names=None):
    bits = phase & 3
    if names is None:
        names = " ".join(name for bit, name in enumerate(("LEONIDA_A", "LEONIDA_B")) if bits & 1 << bit)
    tail = 40 if bits & 1 else 50
    cpu_fields = (
        f"; cpu: list_calls={3 if bits & 1 else 4}.0ms tables=2.0 search=0.1ms "
        "submit_user=0.2ms submit_kernel=0.3ms"
    )
    return log_row(
        clock(frame) + 1000, "INFO", "leonida_gpu::ab",
        f"A/B phase {phase} bits {bits} on [{names}]: {max(host, 1)} frames, "
        "mean 20.0 ms, median 19.0, p90 25.0, 4000 draws a frame; "
        f"title presents jitter 0.0 ms spread 0.0; host presents {host} mean 10.0 ms jitter 0.0 spread 0.0; "
        f"card idle 5.0 ms a frame, busy 15.0; submitting thread worked 2.0; "
        f"tail: p99={tail}.0ms max=70.0ms over100=0{cpu_fields if cpu else ''}",
    )


def make_capture(root, end=634, *, census=(300, 600), skip=(), omit_marker=(), double_marker=(), extras=None):
    root.mkdir()
    frames, runtime = [], []
    extras = extras or {}
    for frame in range(1, end + 1):
        if frame not in skip:
            frames.append(f"{frame} {clock(frame)}\n")
        if frame in census:
            runtime.append(census_row(frame))
        if frame not in omit_marker:
            runtime.append(log_row(clock(frame) + 200, "DEBUG", "leonida_gpu::frame", f"present token={frame}"))
        if frame in double_marker:
            runtime.append(log_row(clock(frame) + 300, "DEBUG", "leonida_gpu::frame", "present"))
        runtime.extend(extras.get(frame, []))
    (root / "frames.txt").write_text("".join(frames), encoding="utf-8", newline="\n")
    (root / "leonida.log").write_text("".join(runtime), encoding="utf-8", newline="\n")
    return root


def make_cpu_capture(root, *, last=True, truncate=False, wrong_count=False, names=None, census=(300, 600, 900, 1200)):
    extras = {
        10: [phase_row(0, 10, 0)],
        150: [phase_row(1, 150, 40)],
        700: [phase_row(2, 700, 449 if wrong_count else 450)],
    }
    if last:
        extras[1320] = [phase_row(3, 1320, 520, cpu=not truncate, names=names)]
    return make_capture(root, end=1350, census=census, extras=extras)


def write_window(root, start_frame, end_frame, *, end_first=False):
    def stamp(frame):
        return (EPOCH + dt.timedelta(microseconds=clock(frame) - START_US)).isoformat()

    marker = {"DlaaUtc": stamp(start_frame), "EndRequestedUtc": stamp(end_frame),
              "CloseUtc": stamp(start_frame if end_first else end_frame + 1)}
    (root / "short-stop.json").write_text(json.dumps(marker), encoding="utf-8", newline="\n")


class IndirectCensusTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def cli(self, capture, *args):
        return subprocess.run(
            [sys.executable, "-B", "-I", str(SCRIPTS / "indirect_census.py"), str(capture), *map(str, args)],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )

    def pair_two(self, report):
        return next(pair for pair in report["cpu"]["pairs"] if pair["bit"] == 0 and pair["off_phase"] == 2)

    def test_confirms_two_blocks_and_one_bounded_join(self):
        report = indirect_census.analyze(make_capture(self.root / "capture"))
        census = report["census"]
        first, second = census["rows"]
        self.assertEqual((census["aligned_blocks"], census["bounded_joins"], census["missing_boundaries"]), (2, 1, 0))
        self.assertEqual(first["host_frames"]["intervals"], 299)
        self.assertNotIn("window_utc_us", first)
        self.assertEqual(second["window_utc_us"], [clock(300) + 100, clock(600) + 100])
        self.assertEqual(second["host_frames"]["last_frame"], 600)
        self.assertEqual(second["counts"]["by_kind"]["dispatch"], 4)

    def test_trimmed_trace_does_not_count_boundaries_before_the_capture(self):
        capture = make_capture(self.root / "capture", end=334, census=(300,))
        frames = capture / "frames.txt"
        rows = (line.split() for line in frames.read_text(encoding="utf-8").splitlines())
        frames.write_text("".join(f"{90300 + int(frame)} {timestamp}\n" for frame, timestamp in rows),
                          encoding="utf-8", newline="\n")
        census = indirect_census.analyze(capture)["census"]
        self.assertIsNone(census["missing_boundaries"])
        self.assertEqual(census["rows"][0]["issue"], "UnconfirmedCensusCadence")

    def test_a_missing_or_duplicate_present_invalidates_its_block(self):
        for label, kwargs in (
            ("gap", {"skip": (320,)}),
            ("missing", {"omit_marker": (320,)}),
            ("duplicate", {"double_marker": (320,)}),
        ):
            with self.subTest(case=label):
                report = indirect_census.analyze(make_capture(self.root / label, **kwargs))
                self.assertEqual(report["census"]["aligned_blocks"], 1)
                self.assertEqual(report["census"]["bounded_joins"], 0)
                self.assertEqual(report["census"]["rows"][1]["issue"], "MissingHostFrameOrPresentMarker")

    def test_a_missing_boundary_leaves_the_next_block_without_a_join(self):
        root = make_capture(self.root / "capture", end=920, census=(300, 900))
        census = indirect_census.analyze(root)["census"]
        self.assertEqual((census["aligned_blocks"], census["bounded_joins"], census["missing_boundaries"]), (2, 0, 1))

    def test_stale_census_cannot_use_the_next_frames_present(self):
        root = make_capture(self.root / "capture", census=(300,), extras={599: [census_row(599)]})
        census = indirect_census.analyze(root)["census"]
        self.assertEqual(census["rows"][1]["issue"], "CensusOutsidePresentInterval")

    def test_duplicate_census_boundary_is_ambiguous_even_with_a_bad_row(self):
        root = make_capture(self.root / "capture", extras={599: [census_row(600, passes=13)]})
        rows = indirect_census.analyze(root)["census"]["rows"]
        self.assertEqual([row.get("issue") for row in rows], [None, "DuplicateCensusBoundary", "DuplicateCensusBoundary"])

    def test_inconsistent_totals_are_reported(self):
        root = make_capture(self.root / "capture", census=(300,), extras={599: [census_row(600, passes=13)]})
        rows = indirect_census.analyze(root)["census"]["rows"]
        self.assertEqual(rows[1]["issue"], "inconsistent census totals or cadence")
        self.assertNotIn("host_frames", rows[1])

    def test_impossible_counted_subtotals_are_rejected(self):
        too_few = census_row(300, counted=1)
        not_counted = census_row(600, counted=4).replace("off=2, no_batch=0", "off=0, no_batch=2")
        path = make_capture(self.root / "capture", census=(), extras={299: [too_few], 599: [not_counted]})
        rows = indirect_census.analyze(path)["census"]["rows"]
        self.assertEqual([row["issue"] for row in rows], ["inconsistent census totals or cadence"] * 2)

    def test_unplaceable_rows_cannot_hide_ambiguous_evidence(self):
        for label, bad_row, message in (
            ("time", "not-a-time INFO " + census_row(600).split(" INFO ", 1)[1], "invalid diagnostic timestamp"),
            ("header", "DEBUG leonida_gpu::frame: present token=600\n", "unreadable diagnostic header"),
        ):
            with self.subTest(case=label):
                path = make_capture(self.root / label, extras={599: [bad_row]})
                result = self.cli(path)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_last_frame_needs_a_later_timestamp_to_be_bounded(self):
        root = make_capture(self.root / "capture", end=600)
        rows = indirect_census.analyze(root)["census"]["rows"]
        self.assertEqual(rows[1]["issue"], "CensusOutsidePresentInterval")

    def test_cpu_pairs_compare_confirmed_windows_and_find_contained_blocks(self):
        report = indirect_census.analyze(make_cpu_capture(self.root / "capture"))
        pair = self.pair_two(report)
        self.assertEqual((pair["status"], pair["switch"]), ("Complete", "LEONIDA_A"))
        self.assertEqual(pair["on_minus_off"]["list_calls_ms"], -1.0)
        self.assertEqual(pair["on_minus_off"]["p99_ms"], -10.0)
        phases = {phase["phase"]: phase for phase in report["cpu"]["phases"]}
        self.assertEqual(phases[2]["contained_census_end_frames"], [600])
        self.assertEqual(phases[3]["contained_census_end_frames"], [1200])
        self.assertEqual((phases[2]["host_frames"]["intervals"], phases[3]["host_frames"]["intervals"]), (450, 520))
        self.assertEqual(report["cpu"]["unclosed_tail_frames"], 30)

    def test_missing_and_truncated_cpu_partner_do_not_produce_deltas(self):
        for label, kwargs, expected in (
            ("missing", {"last": False}, "MissingPartner"),
            ("truncated", {"truncate": True}, "IncompletePartner"),
        ):
            with self.subTest(case=label):
                pair = self.pair_two(indirect_census.analyze(make_cpu_capture(self.root / label, **kwargs)))
                self.assertEqual(pair["issue"], expected)
                self.assertNotIn("on_minus_off", pair)

    def test_cpu_requires_the_reported_count_and_unchanged_shared_switch(self):
        count = make_cpu_capture(self.root / "count", wrong_count=True)
        pair = self.pair_two(indirect_census.analyze(count))
        self.assertEqual(pair["issue"], "IncompletePartner")
        self.assertNotIn("on_minus_off", pair)

        names = make_cpu_capture(self.root / "names", names="LEONIDA_A LEONIDA_OTHER")
        cpu = indirect_census.analyze(names)["cpu"]
        self.assertEqual(cpu["issue"], "InconsistentSwitchConfiguration")
        self.assertEqual(cpu["pairs"], [])

    def test_cpu_masks_must_agree_on_one_fixed_width(self):
        path = make_cpu_capture(self.root / "capture")
        log = path / "leonida.log"
        text = log.read_text(encoding="utf-8").replace("A/B phase 2 bits 2 on [LEONIDA_B]", "A/B phase 2 bits 0 on []")
        text = text.replace("A/B phase 3 bits 3 on [LEONIDA_A LEONIDA_B]", "A/B phase 3 bits 1 on [LEONIDA_A]")
        phase_four = phase_row(4, 1340, 0).replace("bits 0 on []", "bits 4 on [LEONIDA_C]")
        log.write_text(text + phase_four, encoding="utf-8", newline="\n")
        report = indirect_census.analyze(path)["cpu"]
        self.assertEqual(report["issue"], "InconsistentSwitchConfiguration")
        self.assertEqual(report["complete_pairs"], 0)

    def test_cpu_tail_must_be_complete_and_well_formed(self):
        path = make_cpu_capture(self.root / "capture")
        log = path / "leonida.log"
        lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
        log.write_text("".join(line.replace("over100=0;", "over100=0oops;") if "A/B phase 3 " in line else line
                               for line in lines), encoding="utf-8", newline="\n")
        pair = self.pair_two(indirect_census.analyze(path))
        self.assertEqual(pair["issue"], "IncompletePartner")
        self.assertNotIn("on_minus_off", pair)

    def test_contradictory_title_timing_leaves_the_cpu_pair_partial(self):
        for index, (before, after) in enumerate((
            ("mean 20.0 ms", "mean 10000.0 ms"),
            ("median 19.0", "median 31.0"),
            ("p90 25.0", "p90 45.0"),
            ("over100=0", "over100=1"),
            ("max=70.0ms", "max=120.0ms"),
        )):
            with self.subTest(field=after):
                capture = make_cpu_capture(self.root / str(index))
                log = capture / "leonida.log"
                lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
                log.write_text("".join(line.replace(before, after) if "A/B phase 3 " in line else line
                                       for line in lines), encoding="utf-8", newline="\n")
                report = indirect_census.analyze(capture)
                self.assertIn("InconsistentPhaseMetrics", report["cpu"]["phases"][-1]["issues"])
                self.assertEqual(self.pair_two(report)["issue"], "IncompletePartner")
                self.assertNotIn("on_minus_off", self.pair_two(report))

    def test_title_tail_count_must_agree_with_the_p99_rank(self):
        for index, replacement in enumerate((
            "p99=40.0ms max=120.0ms over100=520",
            "p99=110.0ms max=120.0ms over100=1",
        )):
            with self.subTest(tail=replacement):
                capture = make_cpu_capture(self.root / str(index))
                log = capture / "leonida.log"
                lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
                log.write_text("".join(line.replace("p99=40.0ms max=70.0ms over100=0", replacement)
                                       if "A/B phase 3 " in line else line for line in lines),
                               encoding="utf-8", newline="\n")
                report = indirect_census.analyze(capture)
                self.assertIn("InconsistentPhaseMetrics", report["cpu"]["phases"][-1]["issues"])
                self.assertEqual(self.pair_two(report)["issue"], "IncompletePartner")

    def test_reported_maximum_at_the_threshold_allows_rounding(self):
        capture = make_cpu_capture(self.root / "capture")
        log = capture / "leonida.log"
        text = log.read_text(encoding="utf-8").replace("max=70.0ms over100=0", "max=100.0ms over100=1")
        log.write_text(text, encoding="utf-8", newline="\n")
        self.assertEqual(self.pair_two(indirect_census.analyze(capture))["status"], "Complete")

    def test_unknown_phase_header_disables_pairing(self):
        path = make_cpu_capture(self.root / "capture")
        log = path / "leonida.log"
        lines = log.read_text(encoding="utf-8").splitlines(keepends=True)
        log.write_text("".join(line.replace("A/B phase 0 bits", "A/B phase ? bits") for line in lines),
                       encoding="utf-8", newline="\n")
        cpu = indirect_census.analyze(path)["cpu"]
        self.assertEqual(cpu["issue"], "UnconfirmedPhaseSequence")
        self.assertEqual(cpu["complete_pairs"], 0)


    def test_clipped_and_invalid_measurement_windows_leave_no_pair_delta(self):
        for label in ("clipped", "invalid"):
            with self.subTest(case=label):
                path = make_cpu_capture(self.root / label)
                write_window(path, 300, 1340, end_first=label == "invalid")
                report = indirect_census.analyze(path)
                self.assertEqual(self.pair_two(report)["issue"], "IncompletePartner")
                self.assertNotIn("on_minus_off", self.pair_two(report))
                self.assertIn("ClippedByMeasurementWindow" if label == "clipped" else "InvalidMeasurementWindow",
                              report["cpu"]["phases"][2]["issues"])

    def test_measurement_window_reports_only_fully_contained_census_blocks(self):
        path = make_cpu_capture(self.root / "capture")
        write_window(path, 301, 910)
        window = indirect_census.analyze(path)["measurement_window"]
        self.assertEqual(window["contained_census_end_frames"], [900])

    def test_duplicate_measurement_window_fields_disable_cpu_pairs(self):
        path = make_cpu_capture(self.root / "capture")
        write_window(path, 1, 1350)
        window = path / "short-stop.json"
        text = window.read_text(encoding="utf-8").replace("{", '{"EndRequestedUtc": "2000-01-01T00:00:00Z",', 1)
        window.write_text(text, encoding="utf-8", newline="\n")
        report = indirect_census.analyze(path)
        self.assertEqual(report["measurement_window"]["status"], "Invalid")
        self.assertEqual(report["cpu"]["complete_pairs"], 0)

    def test_colored_log_matches_plain_and_invalid_switch_names_are_omitted(self):
        plain = make_cpu_capture(self.root / "plain", names="LEONIDA_A LEONIDA_B/invalid")
        colored = make_cpu_capture(self.root / "colored", names="LEONIDA_A LEONIDA_B/invalid")
        log = colored / "leonida.log"
        text = log.read_text(encoding="utf-8").replace(" DEBUG leonida_gpu::frame:", " \x1b[34mDEBUG\x1b[0m \x1b[2mleonida_gpu::frame:\x1b[0m")
        log.write_text(text, encoding="utf-8", newline="\n")
        report = indirect_census.analyze(plain)
        self.assertEqual(report, indirect_census.analyze(colored))
        row = report["cpu"]["phases"][-1]
        self.assertIn("InvalidSwitchBitsOrNames", row["issues"])
        self.assertNotIn("switches_on", row)
        self.assertNotIn("invalid", json.dumps(report))

    def test_cpu_can_pair_without_census_lines(self):
        report = indirect_census.analyze(make_cpu_capture(self.root / "capture", census=()))
        self.assertEqual(self.pair_two(report)["status"], "Complete")
        self.assertEqual(report["census"]["aligned_blocks"], 0)

    def test_zip_and_directory_produce_identical_cli_reports(self):
        root = make_capture(self.root / "capture")
        bundle = self.root / "capture.zip"
        with zipfile.ZipFile(bundle, mode="w") as archive:
            archive.write(root / "frames.txt", "frames.txt")
            archive.write(root / "leonida.log", "stderr.log")
        plain, zipped = self.cli(root), self.cli(bundle)
        self.assertEqual((plain.returncode, zipped.returncode), (0, 0), (plain.stderr, zipped.stderr))
        self.assertEqual(plain.stdout, zipped.stdout)
        output = self.root / "report.json"
        saved = self.cli(bundle, "--output", output)
        self.assertEqual(saved.returncode, 0, saved.stderr)
        self.assertEqual(output.read_bytes(), plain.stdout.encode())
        self.assertEqual(json.loads(plain.stdout)["census"]["aligned_blocks"], 2)

    def test_corrupt_compressed_members_keep_previous_report_and_hide_traceback(self):
        output = self.root / "report.json"
        output.write_text("previous report\n", encoding="utf-8", newline="\n")
        for codec in (zipfile.ZIP_DEFLATED, zipfile.ZIP_LZMA):
            with self.subTest(codec=codec):
                bundle = self.root / f"{codec}.zip"
                with zipfile.ZipFile(bundle, "w", compression=codec) as archive:
                    archive.writestr("frames.txt", "1 1\n2 2\n")
                    archive.writestr("leonida.log", "")
                    info = archive.getinfo("frames.txt")
                data = bytearray(bundle.read_bytes())
                payload = info.header_offset + 30 + len(info.filename) + len(info.extra)
                if codec == zipfile.ZIP_DEFLATED:
                    data[payload] |= 0x06  # Deflate block type 3 is reserved.
                else:
                    data[payload + 4] = 0xFF  # The LZMA properties follow its four-byte header.
                bundle.write_bytes(data)
                result = self.cli(bundle, "--output", output)
                self.assertEqual(result.returncode, 1)
                self.assertIn("could not read the capture", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(output.read_text(encoding="utf-8"), "previous report\n")

    def test_duplicate_zip_members_and_aliasing_outputs_are_refused(self):
        bundle = self.root / "capture.zip"
        with warnings.catch_warnings(), zipfile.ZipFile(bundle, "w") as archive:
            warnings.simplefilter("ignore", UserWarning)
            archive.writestr("frames.txt", "1 1\n2 2\n")
            archive.writestr("frames.txt", "1 1\n2 2\n")
            archive.writestr("leonida.log", "")
        result = self.cli(bundle)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicate capture entry", result.stderr)
        original = bundle.read_bytes()
        result = self.cli(bundle, "--output", bundle)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("output must be distinct", result.stderr)
        self.assertEqual(bundle.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()

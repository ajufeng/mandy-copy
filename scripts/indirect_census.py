"""Join the ExecuteIndirect census and CPU A/B phases to an offline Present trace."""

import argparse
import bisect
from collections import Counter, defaultdict
from contextlib import contextmanager
import datetime as dt
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_cpu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from report_paths import same_report_path


BLOCK = 300
WARM_UP_US = 1_000_000
EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
FRAME_ROW = re.compile(r"(\d+) (\d+)")
LOG_ROW = re.compile(r"(\S+)\s+(?:TRACE|DEBUG|INFO|WARN|ERROR)\s+([\w:]+):\s*(.*)")
LOG_TARGET = re.compile(r"(?:^|\s)(leonida_gpu::(?:frame|indirect::census|ab)):\s*")
PRESENT = re.compile(r"present token=(\d+)")
ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
CENSUS = re.compile(
    r"indirect-clamp: frames=(\d+) passes=(\d+) per_frame=(\d+) batched=(\d+) single=(\d+) with_count=(\d+) "
    r"by_reason\{([^{}]+)\} by_kind\{([^{}]+)\}"
)
REASONS = {"in_place", "off", "records", "count", "no_batch", "no_room"}
KINDS = {"draw", "indexed", "dispatch", "mesh"}
METRIC = dict(ab_cpu.METRICS)
PHASE_FRAMES = re.compile(r": (\d+) " + METRIC["frame_ms"]
                          + r", median ([\d.]+), p90 ([\d.]+), " + ab_cpu.DRAWS.pattern)
PHASE_TITLE = re.compile(r"title presents jitter [\d.]+ ms spread [\d.]+")
PHASE_HOST = re.compile(r"host presents (\d+) mean [\d.]+ ms jitter [\d.]+ spread [\d.]+")
PHASE_WORK = re.compile(r"submitting thread worked [\d.]+")
PHASE_FIELDS = (
    (3, ("card_busy_ms",)),
    (5, ("p99_ms", "max_ms", "over100")),
    (6, ("list_calls_ms", "tables", "search_ms", "submit_user_ms", "submit_kernel_ms")),
)
PHASE_METRICS = [(index, keys, re.compile(" ".join(METRIC[key] for key in keys)))
                 for index, keys in PHASE_FIELDS]
LOG_NAMES = ("leonida.log", "stderr.log")
INPUT_NAMES = ("frames.txt", *LOG_NAMES, "short-stop.json")
CAPTURE_IO_ERRORS = (OSError, EOFError, zipfile.BadZipFile, RuntimeError)
try:
    from lzma import LZMAError
except ImportError:
    pass
else:
    CAPTURE_IO_ERRORS += (LZMAError,)
try:
    from zlib import error as ZlibError
except ImportError:
    pass
else:
    CAPTURE_IO_ERRORS += (ZlibError,)


def utc_us(stamp):
    at = dt.datetime.fromisoformat(stamp)
    if at.utcoffset() is None:
        raise ValueError("timestamp needs a UTC offset")
    delta = at - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def parse_frames(lines):
    ids, times = [], []
    for line in lines:
        match = FRAME_ROW.fullmatch(line.strip())
        if not match:
            raise ValueError("malformed frames.txt row")
        frame, time = map(int, match.groups())
        if frame < 1 or time < 1 or (ids and (frame <= ids[-1] or time <= times[-1])):
            raise ValueError("frames.txt frame numbers and UTC timestamps must strictly increase")
        ids.append(frame)
        times.append(time)
    if len(ids) < 2:
        raise ValueError("frames.txt needs at least two timestamps to bound a Present")
    return ids, times


def counters(text, names):
    fields = {}
    for item in text.split(","):
        match = re.fullmatch(r"\s*([a-z_]+)=(\d+)\s*", item)
        if not match or match[1] in fields:
            raise ValueError("malformed or duplicate counter")
        fields[match[1]] = int(match[2])
    if fields.keys() != names:
        raise ValueError("unexpected counter names")
    return fields


def census_counts(text):
    match = CENSUS.fullmatch(text)
    if not match:
        raise ValueError("malformed census line")
    frames, total, per_frame, batched, single, with_count = map(int, match.groups()[:6])
    reasons = counters(match[7], REASONS)
    kinds = counters(match[8], KINDS)
    if (frames != BLOCK or total != batched + single or sum(kinds.values()) != total
            or sum(reasons.values()) != single
            or not reasons["count"] <= with_count <= single - reasons["no_batch"] - reasons["no_room"]
            or per_frame != (total + BLOCK // 2) // BLOCK):
        raise ValueError("inconsistent census totals or cadence")
    return {"passes": total, "batched": batched, "single": single, "with_count": with_count,
            "by_reason": reasons, "by_kind": kinds}


def inconsistent_title_timing(frame, metrics):
    median_ms, p90_ms = float(frame[3]), float(frame[4])
    samples = int(frame[1])
    p99_ms, maximum_ms = metrics["p99_ms"], metrics["max_ms"]
    over100 = metrics["over100"]
    # ab.rs takes the sample at index floor(n * 0.99). The printed maximum
    # or P99 of 100.0 ms may have rounded from either side of the threshold.
    upper_tail = samples - samples * 99 // 100
    return (metrics["frame_ms"] > maximum_ms + 0.1
            or not median_ms <= p90_ms <= p99_ms <= maximum_ms
            or (maximum_ms < 100 and over100 > 0)
            or (maximum_ms > 100 and over100 == 0)
            or (samples > 0 and p99_ms < 100 and over100 >= upper_tail)
            or (p99_ms > 100 and over100 < upper_tail))


def phase_record(text, time, line):
    row = {"line": line, "utc_us": time, "issues": []}
    head = ab_cpu.HEAD.match(text)
    if not head:
        row["issues"].append("MalformedPhaseHeader")
        return row
    phase, bits = map(int, head.groups()[:2])
    names = head[3].split()
    row.update(phase=phase, bits=bits)
    if (bits > 255 or phase & bits != bits or len(names) != bits.bit_count()
            or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[a-zA-Z_]\w*", name, re.ASCII) for name in names)):
        row["issues"].append("InvalidSwitchBitsOrNames")
    else:
        row["switches_on"] = names

    sections = text[head.end():].split("; ")
    frame = PHASE_FRAMES.fullmatch(sections[0])
    host = PHASE_HOST.fullmatch(sections[2]) if len(sections) > 2 else None
    metrics = {}
    if frame:
        row.update(title_frames=int(frame[1]), draws_per_frame=float(frame[5]))
        metrics["frame_ms"] = float(frame[2])
    if host:
        row["host_presents_reported"] = int(host[1])
    for index, keys, pattern in PHASE_METRICS:
        found = pattern.fullmatch(sections[index]) if len(sections) > index else None
        if found:
            metrics.update((key, int(value) if key == "over100" else float(value))
                           for key, value in zip(keys, found.groups()))
    row["metrics"] = metrics
    if (len(sections) != 7 or not frame or not host or len(metrics) != len(METRIC)
            or not PHASE_TITLE.fullmatch(sections[1]) or not PHASE_WORK.fullmatch(sections[4])):
        row["issues"].append("MissingOrMalformedPhaseFields")
    if (not math.isfinite(row.get("draws_per_frame", 0))
            or any(not math.isfinite(value) for value in metrics.values())
            or (frame and (row["title_frames"] == 0 and row["draws_per_frame"] > 0
                           or metrics.get("over100", 0) > row["title_frames"]))
            or (frame and len(metrics) == len(METRIC) and inconsistent_title_timing(frame, metrics))):
        row["issues"].append("InconsistentPhaseMetrics")
        row["metrics"] = {}
    return row


def parse_log(lines):
    presents, census, phases, issues = [], [], [], []
    for line, text in enumerate(lines, start=1):
        if "\x1b" in text:
            text = ANSI_COLOR.sub("", text)
        if "leonida_gpu::" not in text:
            continue
        logged = LOG_ROW.fullmatch(text.rstrip())
        if logged:
            stamp, target, message = logged.groups()
        else:
            target_match = LOG_TARGET.search(text)
            if not target_match:
                continue
            stamp, target, message = None, target_match[1], text[target_match.end():].rstrip()
        is_present = target == "leonida_gpu::frame" and message.startswith("present")
        is_census = target == "leonida_gpu::indirect::census" and message.startswith("indirect-clamp:")
        is_phase = target == "leonida_gpu::ab" and message.startswith("A/B phase ")
        if not (is_present or is_census or is_phase):
            continue
        if stamp is None:
            raise ValueError(f"unreadable diagnostic header at log line {line}")
        try:
            time = utc_us(stamp)
        except (ValueError, OverflowError):
            raise ValueError(f"invalid diagnostic timestamp at log line {line}") from None
        if is_present:
            present = PRESENT.fullmatch(message)
            presents.append((line, time, present is not None))
            if not present:
                issues.append({"line": line, "issue": "MalformedPresent"})
        elif is_census:
            row = {"line": line, "utc_us": time}
            try:
                row["counts"] = census_counts(message)
            except ValueError as exc:
                row["issue"] = str(exc)
            census.append(row)
        else:
            try:
                phases.append(phase_record(message, time, line))
            except (ValueError, OverflowError):
                phases.append({"line": line, "utc_us": time, "issues": ["InvalidPhaseNumberOrMetric"]})
    return presents, census, phases, issues


class PresentTrace:
    def __init__(self, ids, times, presents):
        self.ids, self.times, self.presents = ids, times, presents
        self.indices = [bisect.bisect_right(times, time) - 1 for _, time, _ in presents]
        counts = Counter(self.indices)
        self.markers = {index: time for index, (_, time, valid) in zip(self.indices, presents)
                        if valid and 0 <= index < len(times) - 1 and counts[index] == 1}

    def covers(self, first, last):
        return (0 <= first <= last < len(self.ids) - 1
                and self.ids[last + 1] - self.ids[first] == last + 1 - first
                and all(index in self.markers for index in range(first, last + 1)))

    def summary(self, first, last, *, include_previous=False):
        # CPU phases count the interval ending at the first included Present.
        start = first if include_previous else first + 1
        samples = sorted(self.times[i] - self.times[i - 1] for i in range(start, last + 1))
        return {"first_frame": self.ids[first], "last_frame": self.ids[last], "intervals": len(samples),
                "median_ms": statistics.median(samples) / 1000 if samples else None,
                "p99_ms": samples[math.ceil(0.99 * len(samples)) - 1] / 1000 if samples else None,
                "over250": sum(sample > 250_000 for sample in samples)}


def align_census(rows, trace):
    marker_lines = [line for line, _, _ in trace.presents]
    candidates = defaultdict(list)
    for row in rows:
        marker = bisect.bisect_right(marker_lines, row["line"])
        if marker == len(marker_lines):
            row.setdefault("issue", "MissingNextPresent")
            continue
        index = trace.indices[marker]
        if not 0 <= index < len(trace.times) - 1 or not trace.times[index] <= row["utc_us"] <= trace.presents[marker][1]:
            row.setdefault("issue", "CensusOutsidePresentInterval")
            continue
        frame = trace.ids[index]
        row["candidate_end_frame"] = frame
        candidates[frame].append((row, index))

    aligned = {}
    for frame, matching in sorted(candidates.items()):
        if len(matching) != 1:
            for row, _ in matching:
                row["issue"] = "DuplicateCensusBoundary"
            continue
        row, last = matching[0]
        if "issue" in row:
            continue
        first = last - BLOCK + 1
        if trace.ids[0] != 1 or frame % BLOCK:
            row["issue"] = "UnconfirmedCensusCadence"
        elif not trace.covers(first, last):
            row["issue"] = "MissingHostFrameOrPresentMarker"
        else:
            row["host_frames"] = trace.summary(first, last)
            aligned[frame] = row
            previous = aligned.get(frame - BLOCK)
            if previous and previous["line"] < row["line"] and previous["utc_us"] < row["utc_us"]:
                row["window_utc_us"] = [previous["utc_us"], row["utc_us"]]
    return aligned


def unique_window_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate measurement-window field")
    return fields


def measurement_window(root):
    path = root / "short-stop.json"
    if not path.is_file():
        return {"status": "Missing"}
    try:
        with path.open("r", encoding="utf-8-sig") as file:
            marker = json.load(file, object_pairs_hook=unique_window_fields)
        starts = [key for key in ("DlaaUtc", "DlssUtc") if isinstance(marker, dict) and key in marker]
        if len(starts) == 1:
            start = utc_us(marker[starts[0]])
            end = utc_us(marker["EndRequestedUtc"])
            if start < end <= utc_us(marker["CloseUtc"]):
                return {"status": "Available", "utc_us": [start, end]}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        pass
    return {"status": "Invalid"}


def contained_blocks(blocks, lower, upper):
    return [end for end, row in blocks.items() if "window_utc_us" in row
            and lower <= row["window_utc_us"][0] < row["window_utc_us"][1] <= upper]


def align_phase(row, previous, trace, cut, blocks):
    if previous is None:
        return "MissingConsecutivePhaseBoundary"
    lower, upper = previous["utc_us"] + WARM_UP_US, row["utc_us"]
    if lower >= upper:
        return "InvalidPhaseBoundaries"
    if cut["status"] == "Invalid":
        return "InvalidMeasurementWindow"
    if cut["status"] == "Available":
        start, end = cut["utc_us"]
        if upper <= start or lower >= end:
            return "OutsideMeasurementWindow"
        if lower < start or upper > end:
            return "ClippedByMeasurementWindow"

    first = bisect.bisect_left(trace.times, lower)
    after = bisect.bisect_left(trace.times, upper)
    if not 0 < first < after < len(trace.times) or not trace.covers(first - 1, after - 1):
        return "MissingHostFrameOrPresentMarker"
    if trace.markers[first - 1] >= lower or trace.markers[after - 1] >= upper:
        return "PresentStraddlesPhaseBoundary"
    if after - first != row.get("host_presents_reported"):
        return "HostPresentCountUnconfirmed"
    row["host_frames"] = trace.summary(first, after - 1, include_previous=True)
    row["contained_census_end_frames"] = contained_blocks(blocks, lower, upper)
    return None


def switch_labels(rows):
    # ab.rs uses one fixed bit width throughout the capture. A missing high-bit
    # observation may leave several possible widths, but at least one must fit.
    if not any(all(row["phase"] % (1 << width) == row["bits"] for row in rows) for width in range(1, 9)):
        return None
    labels = {}
    for row in rows:
        if "switches_on" not in row:
            return None
        active = (bit for bit in range(8) if row["bits"] & (1 << bit))
        for bit, name in zip(active, row["switches_on"]):
            if labels.setdefault(bit, name) != name:
                return None
    return labels if len(set(labels.values())) == len(labels) else None


def pair_phases(world, numbered, switches):
    pairs = []
    for bit, switch in sorted(switches.items()):
        mask = 1 << bit
        for off in sorted({row["phase"] & ~mask for row in world}):
            on = off ^ mask
            a, b = numbered.get(off), numbered.get(on)
            pair = {"bit": bit, "off_phase": off, "on_phase": on, "status": "Partial"}
            if a is None or b is None:
                pair["issue"] = "MissingPartner"
            elif a["status"] != "Complete" or b["status"] != "Complete":
                pair["issue"] = "IncompletePartner"
            else:
                pair.update(status="Complete", switch=switch, on_minus_off={
                    key: round(b["metrics"][key] - value, 6) for key, value in a["metrics"].items()
                })
            pairs.append(pair)
    return pairs


def cpu_report(phases, trace, cut, blocks):
    rows = [row for row in phases if "phase" in row]
    ordered = len(rows) == len(phases) and all(
        a["phase"] < b["phase"] and a["utc_us"] < b["utc_us"] for a, b in zip(rows, rows[1:])
    )
    switches = switch_labels(rows) if ordered else None
    issue = None if switches is not None else ("InconsistentSwitchConfiguration" if ordered else "UnconfirmedPhaseSequence")
    numbered = {row["phase"]: row for row in rows}
    world = []
    for row in phases:
        if issue:
            row["issues"].append(issue)
        elif row.get("draws_per_frame", ab_cpu.MIN_DRAWS) < ab_cpu.MIN_DRAWS:
            row["status"] = "OutsideWorld"
            continue
        elif "phase" in row:
            phase_issue = align_phase(row, numbered.get(row["phase"] - 1), trace, cut, blocks)
            if phase_issue == "OutsideMeasurementWindow":
                row["status"] = "OutsideWindow"
                continue
            if phase_issue:
                row["issues"].append(phase_issue)
        if "phase" in row and "draws_per_frame" in row:
            world.append(row)
        row["status"] = "Partial" if row["issues"] else "Complete"

    pairs = pair_phases(world, numbered, switches) if switches is not None else []
    tail = 0
    if ordered and rows:
        start, end = cut.get("utc_us", (0, trace.times[-1]))
        left = bisect.bisect_right(trace.times, max(start, rows[-1]["utc_us"]))
        tail = max(0, bisect.bisect_right(trace.times, end) - left)
    report = {"phases": phases, "pairs": pairs, "complete_pairs": sum(p["status"] == "Complete" for p in pairs),
              "unclosed_tail_frames": tail}
    if issue:
        report["issue"] = issue
    return report


@contextmanager
def open_capture(source):
    if source.is_dir():
        yield source
        return
    with zipfile.ZipFile(source) as archive:
        counts = Counter(archive.namelist())
        if any(counts[name] > 1 for name in INPUT_NAMES):
            raise ValueError("duplicate capture entry")
        yield zipfile.Path(archive)


def analyze(source):
    with open_capture(source) as root:
        logs = [root / name for name in LOG_NAMES if (root / name).is_file()]
        if len(logs) != 1:
            raise ValueError("capture must contain exactly one of leonida.log and stderr.log")
        with (root / "frames.txt").open("r", encoding="utf-8-sig") as stream:
            ids, times = parse_frames(stream)
        with logs[0].open("r", encoding="utf-8-sig", errors="replace") as stream:
            presents, rows, phases, issues = parse_log(stream)
        cut = measurement_window(root)

    trace = PresentTrace(ids, times, presents)
    aligned = align_census(rows, trace)
    if cut["status"] == "Available":
        cut["contained_census_end_frames"] = contained_blocks(aligned, *cut["utc_us"])
    missing = ids[-1] // BLOCK - len(aligned) if ids[0] == 1 else None
    return {"census": {"rows": rows, "aligned_blocks": len(aligned),
                       "bounded_joins": sum("window_utc_us" in row for row in aligned.values()),
                       "missing_boundaries": missing},
            "measurement_window": cut, "log_issues": issues, "cpu": cpu_report(phases, trace, cut, aligned)}


def write_report(output, report):
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=output.parent, delete=False) as file:
            staged = Path(file.name)
            file.write(report)
        staged.replace(output)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="directory or ZIP with frames.txt and the runtime log at its root")
    parser.add_argument("--output", type=Path, help="write the JSON report to this file (default: stdout)")
    args = parser.parse_args(argv)
    inputs = [args.capture]
    if args.capture.is_dir():
        inputs.extend(args.capture / name for name in INPUT_NAMES)
    if args.output is not None and any(same_report_path(path, args.output) for path in inputs):
        parser.error("output must be distinct from the capture and its inputs")
    try:
        result = json.dumps(analyze(args.capture), indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(result, end="")
        else:
            write_report(args.output, result)
    except ValueError as exc:
        parser.exit(1, f"indirect_census: {exc}\n")
    except CAPTURE_IO_ERRORS:
        parser.exit(1, "indirect_census: could not read the capture or write the report\n")


if __name__ == "__main__":
    main()

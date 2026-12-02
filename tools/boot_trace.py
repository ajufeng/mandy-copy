"""Summarize `gta6rt`'s two first-boot traces: the startup JSONL and the `[d3d12-trace]` lines.

The loader writes the startup trace with `gta6rt --trace FILE` (one JSON object per line, flushed per event so it
survives a crash; `runtime/README.md`, "Startup trace"), and the D3D12 proxy writes one `[d3d12-trace] #<seq>
<method> <outcome>` line to stderr with `--trace-d3d12`. This tool turns both into the small report a first-boot
triage needs: modules, unimplemented calls and their callers, DllMain/TLS results, exceptions and the exit, then
the D3D12 calls by outcome and the first call per method. The stderr summary also recognizes missing shader
translations, stub pipeline creation milestones and presenter readback measurements when the runtime emits them.

With LEONIDA_TRACE_PIPELINE_COMPILE=1, the D3D12 log also reports time spent building and waiting for Vulkan
pipelines. Builds with a recorded start and no matching end are counted separately.

The method field can contain spaces (`SetMarker/BeginEvent with unknown metadata`), so the parser takes the
outcome as the last field instead of assuming a single-word method. PowerShell 5.1 wraps the first stderr line of
a native program in an error record (`program.exe : [d3d12-trace] #1 ...`), so a `<name> : ` prefix before the
tag is accepted too. The reader accepts UTF-8 and BOM-marked UTF-16, including PowerShell 5.1 stderr redirection.

Usage:
    python -I boot_trace.py boot.jsonl [--d3d12 d3d12.log] [--json] [--counts-only] [--limit N]

Use --counts-only for an aggregate JSON report to share. The traces can quote what the game prints, so they
stay on the player's machine. The text report counts debug
strings instead of printing them, and only the tests' synthetic fixtures go into the repository. Share counts and
error classes from a real run, not its trace (AGENTS.md, "No game data").

Standard library only; reads files, never runs them. A truncated last line (the expected shape after a crash) is
counted, not fatal; a file with no valid event is an error (exit 2). When one of two requested traces fails to
parse, the report still includes the other trace.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import re
import sys

D3D12_LINE = re.compile(r"^(?:.+ : )?\[d3d12-trace\] #(\d+) (.+) (\S+)\s*$")
PACING_LINE = re.compile(
    r"^(?:.+ : )?\[rt\] present: pacing summary "
    r"frames=(\d+) samples=(\d+) target_us=(\d+) mean_us=(-?\d+(?:\.\d+)?) drift_us=([+-]?\d+(?:\.\d+)?) "
    r"p50_us=(\d+) p95_us=(\d+) p99_us=(\d+) "
    r"latency_samples=(\d+) latency_p50_us=(\d+) latency_p95_us=(\d+) latency_p99_us=(\d+)\s*$"
)
PIPELINE_PREFIX = r"^(?:.+ : )?\[rt\] pipeline-"
PIPELINE_BEGIN = re.compile(
    PIPELINE_PREFIX + r"compile-begin trigger=(?P<trigger>\S+) tid=(?P<tid>\d+) bytes=\d+ "
    r"variant=(?P<variant>\d+) begin_ms=\d+ key=(?P<key>\S+) shaders=.*$"
)
PIPELINE_END = re.compile(
    PIPELINE_PREFIX + r"compile trigger=(?P<trigger>\S+) tid=(?P<tid>\d+) start_us=\d+ "
    r"us=(?P<us>\d+) hit=(?P<hit>-1|0|1) bytes=\d+ variant=(?P<variant>\d+) "
    r"result=(?P<result>-?\d+) end_ms=\d+ key=(?P<key>\S+) shaders=.*$"
)
PIPELINE_USE = re.compile(PIPELINE_PREFIX + r"use trigger=\S+ tid=\d+ us=(\d+) ready=([01]) end_ms=\d+\s*$")
PIPELINE_ID = ("tid", "trigger", "variant", "key")
D3D12_PROBLEMS = ("failed", "unsupported", "refused", "partial")
D3D12_OUTCOMES = frozenset((*D3D12_PROBLEMS, "called", "ok", "ignored"))
CAPTURE_LINE = re.compile(
    r"\[rt\] present: capture frame_[0-9]{5,20}\.ppm \(([1-9][0-9]{0,9})x([1-9][0-9]{0,9}), mean rgb "
    r"([0-9]{1,3}\.\d{2}) ([0-9]{1,3}\.\d{2}) ([0-9]{1,3}\.\d{2})(?:, nonzero_rgb_pixels ([0-9]{1,20}))?\)"
)
SHADER_MISS = re.compile(
    r"\[rt\] d3d12: no translated (?:(vs|gs|ps|ms) for FSSM|compute shader for "
    r"(?:FSSM|FSPX kind-6(?: and kind-0)?)) sha256 [0-9a-f]{64}"
)
STUB_MILESTONE = re.compile(
    r"\[rt\] d3d12: LEONIDA_STUB_PIPELINES: (?:graphics|compute) pipeline without a translated shader "
    r"is a no-op stub \(([1-9][0-9]{0,9}) so far\)"
)


class TraceError(ValueError):
    """The file is unreadable or holds no valid trace event."""


@contextmanager
def _open_text(path: str):
    """Read UTF-8 or use the byte-order mark to decode a UTF-16 trace."""
    try:
        with open(path, "rb") as raw:
            head = raw.read(2)
        encoding = "utf-16" if head in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        with open(path, encoding=encoding, errors="replace") as stream:
            yield stream
    except OSError as e:
        raise TraceError(f"cannot read {path}: {e.strerror or e}") from e


def parse_startup(path: str, limit: int = 10) -> dict:
    """Read the `--trace` JSONL into the units the first-boot triage uses."""
    trace = {
        "path": path,
        "pid": None,
        "events": 0,
        "bad_lines": 0,
        "bad_line_numbers": [],
        "kinds": {},
        "modules": [],
        "tls_callbacks": 0,
        "dllmain": {"ok": 0, "failed": 0, "failed_modules": []},
        "unimplemented": [],
        "unimplemented_by_dll": {},
        "unimplemented_call_counts": {},
        "debug_strings": 0,
        "file_open_failed": [],
        "file_open_failed_count": 0,
        "file_open_errors": {},
        "int3_skipped": [],
        "exceptions": [],
        "exception_count": 0,
        "xmem_physical_pages": [],
        "xmem_attributes": [],
        "exit": None,
        "error": None,
    }
    with _open_text(path) as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
                if isinstance(event, dict) and event.get("kind") == "exit" and type(event.get("code")) is not int:
                    event = None
            except (ValueError, RecursionError):
                event = None
            if not isinstance(event, dict) or "kind" not in event:
                trace["bad_lines"] += 1
                if len(trace["bad_line_numbers"]) < limit:
                    trace["bad_line_numbers"].append(number)
                continue
            trace["events"] += 1
            kind = str(event.get("kind"))
            seq, elapsed = event.get("seq"), event.get("t")
            trace["last_event"] = {
                "kind": kind,
                "seq": seq if type(seq) is int and seq >= 0 else None,
                "t": elapsed if (type(elapsed) is int and elapsed >= 0 or
                                 type(elapsed) is float and math.isfinite(elapsed) and elapsed >= 0) else None,
            }
            trace["kinds"][kind] = trace["kinds"].get(kind, 0) + 1
            if kind == "trace_open":
                trace["pid"] = event.get("pid")
            elif kind == "map":
                trace["modules"].append(
                    {
                        "module": event.get("module"),
                        "base": event.get("base"),
                        "size": event.get("size"),
                        "relocated": event.get("relocated"),
                    }
                )
            elif kind == "tls_callback":
                trace["tls_callbacks"] += 1
                trace["last_tls_callback"] = {
                    "module": event.get("module"),
                    "at": event.get("at"),
                    "reason": event.get("reason"),
                }
            elif kind == "dllmain":
                if event.get("result"):
                    trace["dllmain"]["ok"] += 1
                else:
                    trace["dllmain"]["failed"] += 1
                    if len(trace["dllmain"]["failed_modules"]) < limit:
                        trace["dllmain"]["failed_modules"].append(event.get("module"))
            elif kind == "unimplemented_call":
                name = str(event.get("import", "?"))
                calls = trace["unimplemented_call_counts"]
                calls[name] = calls.get(name, 0) + 1
                if calls[name] == 1:
                    trace["unimplemented"].append(
                        {"import": name, "caller": event.get("caller")}
                    )
                    dll = name.split("!", 1)[0]
                    trace["unimplemented_by_dll"][dll] = (
                        trace["unimplemented_by_dll"].get(dll, 0) + 1
                    )
            elif kind == "debug_string":
                trace["debug_strings"] += 1
            elif kind == "file_open_failed":
                trace["file_open_failed_count"] += 1
                error = event.get("error")
                code = str(error) if type(error) is int and 0 <= error < (1 << 32) else "unknown"
                errors = trace["file_open_errors"]
                errors[code] = errors.get(code, 0) + 1
                if len(trace["file_open_failed"]) < limit:
                    trace["file_open_failed"].append(
                        {
                            "path": event.get("path"),
                            "error": event.get("error"),
                            "caller": event.get("caller"),
                        }
                    )
            elif kind == "int3_skipped":
                trace["int3_skipped"].append(event.get("at"))
            elif kind == "exception":
                trace["exception_count"] += 1
                if limit <= 0:
                    continue
                stack = event.get("stack")
                detail = {
                    "code": event.get("code"),
                    "at": event.get("at"),
                    "cpp": event.get("cpp"),
                    "access": event.get("access"),
                    "address": event.get("address"),
                    "stack": stack[:8] if isinstance(stack, list) else [],
                }
                if len(trace["exceptions"]) < limit:
                    trace["exceptions"].append(detail)
                else:
                    trace["exceptions"][-1] = detail
            elif kind in ("xmem_physical_pages", "xmem_attributes"):
                samples = trace[kind]
                if len(samples) < limit:
                    attributes = event.get("attributes")
                    quantity = "pages" if kind == "xmem_physical_pages" else "size"
                    value = event.get(quantity)
                    record = {
                        "attributes": (
                            attributes
                            if isinstance(attributes, str) and re.fullmatch(r"0x[0-9a-fA-F]{1,16}", attributes)
                            else None
                        ),
                        quantity: value if type(value) is int and 0 <= value < (1 << 64) else None,
                    }
                    for key in ("api", "caller"):
                        value = event.get(key)
                        record[key] = (
                            value
                            if isinstance(value, str)
                            and bool(value.strip())
                            and not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F or ch in ("\u2028", "\u2029")
                                        for ch in value)
                            else None
                        )
                    samples.append(record)
            elif kind == "exit":
                trace["exit"] = event.get("code")
            elif kind == "error":
                trace["error"] = event.get("what")
    if trace["events"] == 0:
        raise TraceError(f"{path} has no valid startup event")
    return trace


def _record_render(line: str, counts: dict) -> bool:
    """Record only measurements and fixed categories emitted by the render diagnostics."""
    if not line.startswith("[rt] "):
        _, _, line = line.partition(" : ")  # PowerShell native stderr prefix
    if match := CAPTURE_LINE.fullmatch(line):
        width, height, red, green, blue, pixels = match.groups()
        peak = max(float(red), float(green), float(blue))
        if peak > 255:
            return False
        if pixels is None:
            # Legacy means are rounded to two decimals. Sparse color can round to zero.
            key = "nonblack_captures" if peak else "inconclusive_captures"
        else:
            nonzero = int(pixels)
            if nonzero > int(width) * int(height) or (not nonzero and peak):
                return False
            key = "nonblack_captures" if nonzero else "black_captures"
    elif match := SHADER_MISS.fullmatch(line):
        key = f"missing_{match.group(1) or 'cs'}_messages"
    elif line == "[rt] d3d12: no translated shaders: set LEONIDA_SHADERS to <work>/shaders/spirv":
        key = "shader_directory_unset_messages"
    elif match := STUB_MILESTONE.fullmatch(line):
        # The diagnostic shares one counter across graphics/compute and logs powers of two.
        n = int(match.group(1))
        if n & (n - 1):
            return False
        key = "stub_pipelines_at_least"
        counts[key] = max(counts.get(key, 0), n)
        return True
    else:
        return False
    counts[key] = counts.get(key, 0) + 1
    return True


def _record_pipeline_timing(line: str, timing: dict, active: dict) -> bool:
    if match := PIPELINE_BEGIN.match(line):
        key = match.group(*PIPELINE_ID)
        active[key] = active.get(key, 0) + 1
        timing["started"] += 1
        return True
    if match := PIPELINE_END.match(line):
        key = match.group(*PIPELINE_ID)
        count = active.get(key, 0)
        if count > 1:
            active[key] -= 1
        elif count:
            del active[key]
        else:
            timing["completions_without_start"] += 1
        timing["completed"] += 1
        timing["non_success_results"] += int(match["result"]) != 0
        timing["cache_hits"] += match["hit"] == "1"
        timing["max_compile_us"] = max(timing["max_compile_us"], int(match["us"]))
        return True
    if match := PIPELINE_USE.match(line):
        timing["logged_waits"] += 1
        timing["waits_not_ready"] += match[2] == "0"
        timing["max_wait_us"] = max(timing["max_wait_us"], int(match[1]))
        return True
    return False


def parse_d3d12(path: str, limit: int = 10) -> dict:
    """Read D3D12 calls and selected runtime diagnostics (pipeline timing, rendering) from stderr."""
    trace = {
        "path": path,
        "calls": 0,
        "ignored_lines": 0,
        "outcomes": {},
        "methods": [],
        "first": {},
        "method_outcomes": {},
        "failed": [],
        "unsupported": [],
        "refused": [],
        "partial": [],
        "last_seq": 0,
        "sequence_break_count": 0,
        "sequence_breaks": [],
        "frame_pacing": None,
    }
    render = {}
    timing = dict.fromkeys(("started", "completed", "completions_without_start", "non_success_results",
                            "cache_hits", "max_compile_us", "logged_waits", "waits_not_ready", "max_wait_us"), 0)
    active = {}
    with _open_text(path) as fh:
        for line in fh:
            record = line.rstrip("\n")
            if _record_pipeline_timing(record, timing, active):
                continue
            pacing_match = PACING_LINE.match(record)
            if pacing_match:
                trace["frame_pacing"] = {
                    "frames": int(pacing_match.group(1)),
                    "samples": int(pacing_match.group(2)),
                    "target_us": int(pacing_match.group(3)),
                    "mean_us": float(pacing_match.group(4)),
                    "drift_us": float(pacing_match.group(5)),
                    "p50_us": int(pacing_match.group(6)),
                    "p95_us": int(pacing_match.group(7)),
                    "p99_us": int(pacing_match.group(8)),
                    "latency_samples": int(pacing_match.group(9)),
                    "latency_p50_us": int(pacing_match.group(10)),
                    "latency_p95_us": int(pacing_match.group(11)),
                    "latency_p99_us": int(pacing_match.group(12)),
                }
                continue
            match = D3D12_LINE.match(record)
            # A crash can truncate the final outcome. A known complete outcome is
            # still usable when the trace ends just before the newline.
            if not match or (not line.endswith("\n") and match.group(3) not in D3D12_OUTCOMES):
                if line.strip() and not _record_render(record, render):
                    trace["ignored_lines"] += 1
                continue
            try:
                seq = int(match.group(1))
            except ValueError:
                # Corrupt sequence fields can exceed Python's integer digit limit.
                # Treat them like other malformed lines and keep later calls.
                trace["ignored_lines"] += 1
                continue
            method, outcome = match.group(2), match.group(3)
            trace["calls"] += 1
            expected = trace["last_seq"] + 1
            if seq != expected:
                trace["sequence_break_count"] += 1
                if len(trace["sequence_breaks"]) < limit:
                    trace["sequence_breaks"].append({"expected": expected, "observed": seq})
            trace["last_seq"] = seq
            trace["outcomes"][outcome] = trace["outcomes"].get(outcome, 0) + 1
            counts = trace["method_outcomes"].setdefault(method, {})
            counts[outcome] = counts.get(outcome, 0) + 1
            if method not in trace["first"]:
                trace["methods"].append(method)
                trace["first"][method] = {"seq": seq, "outcome": outcome}
            if outcome in D3D12_PROBLEMS:
                bucket = trace[outcome]
                if len(bucket) < limit:
                    bucket.append({"seq": seq, "method": method})
    if render:
        trace["render"] = render
    if trace["calls"]:
        trace["last_call"] = {"seq": seq, "method": method, "outcome": outcome}
    elif not render:
        raise TraceError(
            f"{path} has no [d3d12-trace] line among {trace['ignored_lines']} line(s); "
            "is it the stderr log of a --trace-d3d12 run, with the Vulkan device enabled?"
        )
    if timing["started"] or timing["completed"] or timing["logged_waits"]:
        timing["starts_without_completion"] = sum(active.values())
        trace["pipeline_timing"] = timing
    return trace


def summarize(startup: dict | None, d3d12: dict | None) -> dict:
    return {"startup": startup, "d3d12": d3d12}


def counts_only(summary: dict) -> dict:
    """Project only fixed counters into the summary intended for sharing."""
    counters = summarize(None, None)
    if startup := summary["startup"]:
        counters["startup"] = {
            name: startup[name] for name in ("events", "bad_lines", "tls_callbacks", "debug_strings",
                                             "file_open_failed_count", "exception_count")
        }
        counters["startup"].update(
            file_open_errors=dict(startup["file_open_errors"]),
            modules=len(startup["modules"]),
            dllmain_failed=startup["dllmain"]["failed"],
            unimplemented_imports=len(startup["unimplemented"]),
            int3_skipped=len(startup["int3_skipped"]),
            xmem_physical_pages_count=startup["kinds"].get("xmem_physical_pages", 0),
            xmem_attributes_count=startup["kinds"].get("xmem_attributes", 0),
            exit_observed=startup["exit"] is not None,
        )
    if d3d12 := summary["d3d12"]:
        outcomes = {}
        for outcome, count in d3d12["outcomes"].items():
            key = outcome if outcome in ("failed", "unsupported", "refused", "partial", "ok", "called", "ignored") else "other"
            outcomes[key] = outcomes.get(key, 0) + count
        counters["d3d12"] = {
            "calls": d3d12["calls"],
            "ignored_lines": d3d12["ignored_lines"],
            "sequence_break_count": d3d12["sequence_break_count"],
            "outcomes": outcomes,
        }
        if d3d12.get("frame_pacing") is not None:
            counters["d3d12"]["frame_pacing"] = dict(d3d12["frame_pacing"])
        if "render" in d3d12:
            counters["d3d12"]["render"] = d3d12["render"]
        if "pipeline_timing" in d3d12:
            counters["d3d12"]["pipeline_timing"] = dict(d3d12["pipeline_timing"])
    return counters


def _tail(items, limit: int) -> str:
    shown = [str(x) for x in items[:limit]]
    if len(items) > limit:
        shown.append(f"... {len(items) - limit} more")
    return ", ".join(shown)


def format_text(summary: dict, limit: int) -> str:
    out = []
    startup = summary.get("startup")
    if startup:
        out.append(f"startup trace: {startup['path']}")
        if startup["events"]:
            out.append(
                f"  pid {startup['pid']}, {startup['events']} event(s), {startup['bad_lines']} bad line(s)"
            )
            kinds = ", ".join(f"{k} {v}" for k, v in sorted(startup["kinds"].items()))
            out.append(f"  kinds: {kinds}")
            if startup["exit"] is None:
                last = startup["last_event"]
                seq = f" #{last['seq']}" if last["seq"] is not None else ""
                elapsed = f" at {last['t']} s" if last["t"] is not None else ""
                out.append(f"  last startup event: {last['kind']}{seq}{elapsed}")
        if startup["modules"]:
            # A relocated module is marked: triage step 1 asks whether the executable sits at its preferred base.
            names = []
            for module in startup["modules"]:
                name = module.get("module")
                if not isinstance(name, str) or not name:
                    name = "<unknown module>"
                if module.get("relocated"):
                    name += " (relocated)"
                names.append(name)
            out.append(f"  modules ({len(names)}): {_tail(names, limit)}")
        out.append(f"  tls callbacks: {startup['tls_callbacks']}")
        if callback := startup.get("last_tls_callback"):
            reason = callback["reason"]
            phase = "phase unknown"
            if type(reason) is int:
                phase = {0: "process detach", 1: "process attach"}.get(reason, phase)
            at = callback["at"] or "address unknown"
            out.append(f"    last observed TLS callback: {at} ({phase})")
        dm = startup["dllmain"]
        line = f"  dllmain: {dm['ok']} ok, {dm['failed']} failed"
        if dm["failed_modules"]:
            line += f" ({_tail(dm['failed_modules'], limit)})"
        out.append(line)
        if startup["unimplemented"]:
            calls = startup["unimplemented_call_counts"]
            out.append(f"  unimplemented: {len(calls)} unique, {sum(calls.values())} calls")
            for item in sorted(startup["unimplemented"], key=lambda item: -calls[item["import"]])[:limit]:
                count = calls[item["import"]]
                out.append(f"    {item['import']} from {item['caller']} ({count} {'call' if count == 1 else 'calls'})")
            if len(startup["unimplemented"]) > limit:
                out.append(f"    ... {len(startup['unimplemented']) - limit} more")
            by_dll = ", ".join(
                f"{dll} {count}"
                for dll, count in sorted(startup["unimplemented_by_dll"].items())
            )
            out.append(f"  by dll (unique imports): {by_dll}")
        else:
            out.append("  unimplemented: none")
        if startup["debug_strings"]:
            out.append(f"  debug strings: {startup['debug_strings']} (text not shown)")
        if startup["file_open_failed_count"]:
            out.append(f"  failed file opens: {startup['file_open_failed_count']}")
            ranked = sorted(startup["file_open_errors"].items(), key=lambda item: (-item[1], item[0]))
            if limit:
                out.append("    Win32 errors: " + _tail([f"{code} ({n})" for code, n in ranked], limit))
            for item in startup["file_open_failed"][:limit]:
                out.append(f"    {item['path']} error {item['error']} from {item['caller']}")
            if startup["file_open_failed_count"] > limit:
                out.append(f"    ... {startup['file_open_failed_count'] - limit} more")
        if startup["int3_skipped"]:
            out.append("  int3 skipped (LEONIDA_SKIP_INT3: one per address; LEONIDA_SKIP_ASSERTS: each one): "
                       f"{_tail(startup['int3_skipped'], limit)}")
        if startup["exception_count"]:
            out.append(f"  exceptions: {startup['exception_count']}")
            for exc in startup["exceptions"][:limit]:
                cpp = exc.get("cpp")
                detail = " (C++ throw)" if cpp is True else f" ({cpp})" if cpp else ""
                if exc.get("access"):
                    detail += f" ({exc['access']}"
                    if exc.get("address"):
                        detail += f" {exc['address']}"
                    detail += ")"
                out.append(f"    code {exc['code']} at {exc['at']}{detail}")
                if exc.get("stack"):
                    out.append(f"      stack: {_tail(exc['stack'], limit)}")
        if count := startup["kinds"].get("xmem_attributes"):
            out.append(f"  XMem attribute observations: {count}")
            shown = startup["xmem_attributes"][:limit]
            for item in shown:
                size = f" size {item['size']}" if item["size"] is not None else ""
                out.append(f"    {item['api'] or '?'} attributes {item['attributes'] or '?'}{size}"
                           f" from {item['caller'] or '?'}")
            if len(shown) < count:
                out.append(f"    ... {count - len(shown)} more")
        if count := startup["kinds"].get("xmem_physical_pages"):
            out.append(f"  XMem physical page observations: {count}")
            shown = startup.get("xmem_physical_pages", [])[:limit]
            for item in shown:
                pages = item["pages"] if item["pages"] is not None else "?"
                out.append(
                    f"    {item['api'] or '?'} attributes {item['attributes'] or '?'}"
                    f" requested {pages} pages from {item['caller'] or '?'}"
                )
            if len(shown) < count:
                out.append(f"    ... {count - len(shown)} more")
        if startup["error"]:
            out.append(f"  error: {startup['error']}")
        if startup["exit"] is not None:
            out.append(f"  exit: {startup['exit']}")
    d3d12 = summary.get("d3d12")
    if d3d12:
        out.append(f"d3d12 trace: {d3d12['path']}")
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(d3d12["outcomes"].items()))
        out.append(
            f"  {d3d12['calls']} call(s), {d3d12['ignored_lines']} other line(s)"
            " (other [rt] diagnostics are not summarized)"
            + (f": {outcomes}" if outcomes else "")
        )
        if timing := d3d12.get("pipeline_timing"):
            out.append(
                f"  Vulkan pipelines: {timing['started']} started, {timing['completed']} completed, "
                f"{timing['starts_without_completion']} without a recorded completion, "
                f"{timing['completions_without_start']} without a recorded start, "
                f"{timing['non_success_results']} non-success result(s), {timing['cache_hits']} cache hit(s), "
                f"longest compile {timing['max_compile_us']} us"
            )
            out.append(
                f"  Vulkan pipeline waits: {timing['logged_waits']} logged, "
                f"{timing['waits_not_ready']} ended without a pipeline, longest {timing['max_wait_us']} us"
            )
        if fp := d3d12.get("frame_pacing"):
            line = (
                f"  frame pacing: {fp['frames']} frame(s), {fp['samples']} interval(s), "
                f"target {fp['target_us']} us, mean {fp['mean_us']:.1f} us (drift {fp['drift_us']:+.1f} us), "
                f"p50/p95/p99 {fp['p50_us']}/{fp['p95_us']}/{fp['p99_us']} us"
            )
            if fp["latency_samples"]:
                line += (
                    f"; origin-to-present p50/p95/p99 "
                    f"{fp['latency_p50_us']}/{fp['latency_p95_us']}/{fp['latency_p99_us']} us"
                )
            out.append(line)
        for key, count in sorted(d3d12.get("render", {}).items()):
            if key == "stub_pipelines_at_least":
                out.append(f"  at least {count} stub pipelines created")
            else:
                out.append(f"  {key.replace('_', ' ')}: {count}")
        if last_call := d3d12.get("last_call"):
            out.append(f"  last recorded call: #{last_call['seq']} {last_call['method']} {last_call['outcome']}")
        if d3d12["sequence_break_count"]:
            out.append(f"  sequence breaks: {d3d12['sequence_break_count']}")
            for item in d3d12["sequence_breaks"][:limit]:
                out.append(f"    expected #{item['expected']}, observed #{item['observed']}")
        if d3d12["methods"]:
            out.append(f"  first per method: {_tail(d3d12['methods'], limit)}")
        problems = []
        for method, counts in d3d12["method_outcomes"].items():
            failures = {outcome: counts[outcome] for outcome in D3D12_PROBLEMS if outcome in counts}
            if failures:
                problems.append((sum(failures.values()), method, failures))
        if problems:
            out.append("  methods by problem count:")
            for _, method, counts in sorted(problems, key=lambda row: (-row[0], row[1]))[:limit]:
                out.append(f"    {method}: " + ", ".join(f"{outcome} {n}" for outcome, n in counts.items()))
        if d3d12["unsupported"]:
            unsupported = [f"#{c['seq']} {c['method']}" for c in d3d12["unsupported"]]
            out.append(f"  unsupported: {_tail(unsupported, limit)}")
        if d3d12["failed"]:
            failed = [f"#{c['seq']} {c['method']}" for c in d3d12["failed"]]
            out.append(f"  failed: {_tail(failed, limit)}")
        if d3d12["refused"]:
            refused = [f"#{c['seq']} {c['method']}" for c in d3d12["refused"]]
            out.append(f"  refused: {_tail(refused, limit)}")
        if d3d12.get("partial"):
            partial = [f"#{c['seq']} {c['method']}" for c in d3d12["partial"]]
            out.append(f"  partial: {_tail(partial, limit)}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Summarize gta6rt's startup and D3D12 first-boot traces."
    )
    ap.add_argument("startup", nargs="?", help="the JSONL written by gta6rt --trace")
    ap.add_argument("--d3d12", help="runtime stderr with D3D12 calls or rendering diagnostics")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--counts-only", action="store_true", help="print aggregate JSON without paths or event details")
    ap.add_argument(
        "--limit", type=int, default=10, help="items listed per section (default 10; 0 omits XMem observation lists)"
    )
    a = ap.parse_args(argv)
    if not a.startup and not a.d3d12:
        print("error: give the startup trace, --d3d12, or both", file=sys.stderr)
        return 2
    if a.limit < 0:
        print("error: --limit must be non-negative", file=sys.stderr)
        return 2
    summary = summarize(None, None)
    exit_code = 0
    for section, path, parse in (("startup", a.startup, parse_startup), ("d3d12", a.d3d12, parse_d3d12)):
        if path:
            try:
                summary[section] = parse(path, a.limit)
            except TraceError as e:
                print(f"error: {section} trace unavailable" if a.counts_only else f"error: {e}", file=sys.stderr)
                exit_code = 2
    if not any(summary.values()):
        return 2
    if a.counts_only:
        print(json.dumps(counts_only(summary), indent=1))
    elif a.json:
        print(json.dumps(summary, indent=1))
    else:
        print(format_text(summary, a.limit))
    return exit_code


if __name__ == "__main__":
    try:  # a redirected stdout is strict ANSI code page under -I; write '?' for what it cannot encode
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    sys.exit(main())

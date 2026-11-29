"""Tests for tools/call_trace_diff.py.

    python -I tests/test_call_trace_diff.py

Every trace here is written by the test; no game data and no fixture file is used.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "call_trace_diff.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))

import call_trace_diff  # noqa: E402

RULES = "0123456789abcdef"
CALLER = "game+0x10"


class Tr:
    """Builds a version 1 trace; every record takes the next seq, as the writer does."""

    def __init__(self, stack=None, rules=RULES, header=True, extra_lines=()):
        self.seq = 0
        self.lines = []
        self.threads = set()
        if header:
            self.lines.append("# leonida-call-trace 1" + (" stack=%s" % stack if stack else "")
                              + (" rules=%s" % rules if rules else ""))
        self.lines.extend(extra_lines)

    def raw(self, line):
        self.lines.append(line)
        return self

    def _emit(self, *fields):
        self.seq += 1
        self.lines.append("\t".join([str(self.seq)] + [str(f) for f in fields]))
        return self.seq

    def thread(self, tid, start="main", created=None):
        self.threads.add(tid)
        return self._emit(tid, "T", start, 1000 + tid if created is None else created)

    def _ensure(self, tid):
        if tid not in self.threads:
            self.thread(tid, "main" if tid == 1 else "game+0x%x" % (0x1000 * tid))

    def enter(self, tid, call, caller=CALLER, bind="shim"):
        self._ensure(tid)
        return self._emit(tid, "C", call, caller, bind)

    def leave(self, tid, call_seq, ret="-"):
        return self._emit(tid, "R", call_seq, ret)

    def call(self, tid, call, ret="-", caller=CALLER, bind="shim"):
        seq = self.enter(tid, call, caller, bind)
        self.leave(tid, seq, ret)
        return seq

    def entry(self, tid, call, caller=CALLER, bind="shim"):
        self._ensure(tid)
        return self._emit(tid, "E", call, caller, bind)

    def text(self, trailer=""):
        return "\n".join(self.lines) + "\n" + trailer


def mk(*specs, tid=1, **kwargs):
    """A trace of calls on one thread; a spec is a call name or (call, ret[, caller]). The n-th call has seq 2n+2."""
    tr = Tr(**kwargs)
    for spec in specs:
        if isinstance(spec, str):
            spec = (spec,)
        tr.call(tid, *spec)
    return tr.text()


def seq_of(index):
    return 2 * index + 2


class TraceDiffCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return path

    def run_tool(self, left, right, *args):
        a = self.write("left.trace", left)
        b = self.write("right.trace", right)
        proc = subprocess.run([sys.executable, "-I", TOOL, a, b, *args], capture_output=True, text=True,
                              encoding="utf-8")
        return proc

    def run_json(self, left, right, *args):
        proc = self.run_tool(left, right, "--json", *args)
        self.assertIn(proc.returncode, (0, 1), proc.stderr)
        return proc.returncode, json.loads(proc.stdout)

    def kinds(self, data):
        return [(d["kind"], d["left_seq"], d["right_seq"]) for d in data["divergences"]["shown"]]


BASE = [("kernel32!CreateFileW", "p:1"),
        ("d3d12!D3D12CreateDevice", "hr:0x00000000"),
        ("kernel32!CloseHandle", "u:0x1")]


class DiffTests(TraceDiffCase):
    def test_identical_traces(self):
        proc = self.run_tool(mk(*BASE, stack="gta6rt"), mk(*BASE, stack="leonida-hle"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("left: gta6rt", proc.stdout)
        self.assertIn("right: leonida-hle", proc.stdout)
        self.assertIn("records=3 threads=1", proc.stdout)
        self.assertIn("divergences: 0", proc.stdout)
        self.assertIn("Open calls at end of trace: 0", proc.stdout)
        self.assertNotIn("kind=", proc.stdout)
        self.assertNotIn("WARNING", proc.stdout)

    def test_label_falls_back_to_file_name(self):
        proc = self.run_tool(mk(*BASE), mk(*BASE))
        self.assertIn("left: left.trace", proc.stdout)

    def test_missing_header_is_accepted(self):
        proc = self.run_tool(mk(*BASE, header=False), mk(*BASE))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("rules=-", proc.stdout)
        self.assertIn("WARNING: left.trace: no leonida-call-trace header", proc.stdout)
        self.assertNotIn("right.trace: no leonida-call-trace header", proc.stdout)
        rc, data = self.run_json(mk(*BASE, header=False), mk(*BASE))
        self.assertEqual((data["left"]["header"], data["right"]["header"]), (False, True))
        self.assertNotIn("no leonida-call-trace header", self.run_tool(mk(*BASE), mk(*BASE)).stdout)

    def test_extra_call_on_left(self):
        left = mk(BASE[0], BASE[1], "kernel32!Sleep", BASE[2])
        rc, data = self.run_json(left, mk(*BASE))
        self.assertEqual(rc, 1)
        self.assertEqual(self.kinds(data), [("only-left", seq_of(2), None)])
        self.assertEqual(data["divergences"]["shown"][0]["call"], "kernel32!Sleep")
        proc = self.run_tool(left, mk(*BASE))
        self.assertIn("kind=only-left left_seq=%d right_seq=- call=kernel32!Sleep caller=game+0x10 bind=shim"
                      % seq_of(2), proc.stdout)

    def test_extra_calls_on_right_run(self):
        right = mk(BASE[0], "kernel32!Sleep", "kernel32!Sleep", *BASE[1:])
        rc, data = self.run_json(mk(*BASE), right)
        self.assertEqual(rc, 1)
        self.assertEqual(self.kinds(data), [("only-right", None, seq_of(1))])
        shown = data["divergences"]["shown"][0]
        self.assertEqual((shown["calls"], shown["last_seq"]), (2, seq_of(2)))

    def test_different_hresult(self):
        right = mk(BASE[0], ("d3d12!D3D12CreateDevice", "hr:0x80004005"), BASE[2])
        rc, data = self.run_json(mk(*BASE), right)
        self.assertEqual(rc, 1)
        shown = data["divergences"]["shown"]
        self.assertEqual([(d["kind"], d["left"], d["right"]) for d in shown],
                         [("ret", "hr:0x00000000", "hr:0x80004005")])
        proc = self.run_tool(mk(*BASE), right)
        self.assertIn("left=hr:0x00000000 right=hr:0x80004005", proc.stdout)

    def test_pointer_null_vs_non_null(self):
        left = mk(("kernel32!GetModuleHandleW", "p:1"), ("kernel32!LoadLibraryW", "p:1"))
        right = mk(("kernel32!GetModuleHandleW", "p:0"), ("kernel32!LoadLibraryW", "p:1"))
        rc, data = self.run_json(left, right)
        self.assertEqual(rc, 1)
        self.assertEqual([(d["kind"], d["call"]) for d in data["divergences"]["shown"]],
                         [("ret", "kernel32!GetModuleHandleW")])

    def test_pointer_values_are_only_null_or_not(self):
        self.assertEqual(self.run_tool(mk(("kernel32!HeapAlloc", "p:1")), mk(("kernel32!HeapAlloc", "p:1"))).returncode, 0)

    def test_all_ones_pointer_differs_from_non_null(self):
        left = mk(("kernel32!CreateFileW", "p:-1"))
        right = mk(("kernel32!CreateFileW", "p:1"))
        rc, data = self.run_json(left, right)
        self.assertEqual(rc, 1)
        shown = data["divergences"]["shown"]
        self.assertEqual([(d["kind"], d["left"], d["right"]) for d in shown], [("ret", "p:-1", "p:1")])
        self.assertEqual(self.run_tool(left, mk(("kernel32!CreateFileW", "p:-1"))).returncode, 0)

    def test_bool_zero_vs_one(self):
        left = mk(("kernel32!CloseHandle", "b:0"), ("kernel32!SetEvent", "b:1"))
        right = mk(("kernel32!CloseHandle", "b:1"), ("kernel32!SetEvent", "b:1"))
        rc, data = self.run_json(left, right)
        self.assertEqual(rc, 1)
        shown = data["divergences"]["shown"]
        self.assertEqual([(d["kind"], d["call"], d["left"], d["right"]) for d in shown],
                         [("ret", "kernel32!CloseHandle", "b:0", "b:1")])

    def test_dash_is_never_compared(self):
        left = mk(("kernel32!Sleep", "-"), ("kernel32!A", "hr:0x00000000"))
        right = mk(("kernel32!Sleep", "hr:0x80004005"), ("kernel32!A", "-"))
        self.assertEqual(self.run_tool(left, right).returncode, 0)

    def test_different_kinds_that_are_both_comparable_differ(self):
        rc, data = self.run_json(mk(("kernel32!X", "hr:0x00000000")), mk(("kernel32!X", "u:0x0")))
        self.assertEqual((rc, self.kinds(data)), (1, [("ret", 2, 2)]))
        rc, data = self.run_json(mk(("kernel32!X", "b:0")), mk(("kernel32!X", "p:0")))
        self.assertEqual((rc, self.kinds(data)), (1, [("ret", 2, 2)]))

    def test_ignore_ret(self):
        left = mk(*BASE)
        right = mk(BASE[0], ("d3d12!D3D12CreateDevice", "hr:0x80004005"), BASE[2])
        self.assertEqual(self.run_tool(left, right).returncode, 1)
        proc = self.run_tool(left, right, "--ignore-ret", "D3D12!D3D12CreateDevice")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        proc = self.run_tool(left, right, "--ignore-ret", "d3d12!Other", "--ignore-ret", "d3d12!D3D12CreateDevice")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        proc = self.run_tool(left, right, "--ignore-ret", "d3d12!d3d12createdevice")
        self.assertEqual(proc.returncode, 1)  # the function name is case-sensitive

    def test_ignore_ret_needs_module_and_function(self):
        self.assertEqual(self.run_tool(mk(*BASE), mk(*BASE), "--ignore-ret", "Sleep").returncode, 2)

    def test_bind_is_shown_but_not_part_of_identity(self):
        left, right = Tr(), Tr()
        left.call(1, "kernel32!A", "u:0x1", bind="shim")
        left.call(1, "kernel32!B", "-", bind="shim")
        right.call(1, "kernel32!A", "u:0x2", bind="hle")
        right.call(1, "kernel32!B", "-", bind="host")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual((rc, self.kinds(data)), (1, [("ret", 2, 2)]))
        shown = data["divergences"]["shown"][0]
        self.assertEqual((shown["left_bind"], shown["right_bind"]), ("shim", "hle"))
        proc = self.run_tool(left.text(), right.text())
        self.assertIn("left=u:0x1 right=u:0x2 left_bind=shim right_bind=hle", proc.stdout)

    def test_count_summary(self):
        left = mk(*["kernel32!Sleep"] * 5, "kernel32!Other")
        right = mk(*["kernel32!Sleep"] * 2, "kernel32!Other")
        rc, data = self.run_json(left, right)
        self.assertEqual(rc, 1)
        self.assertEqual(data["counts"]["shown"],
                         [{"thread": "main", "call": "kernel32!Sleep", "left": 5, "right": 2, "delta": -3}])
        self.assertEqual([d["kind"] for d in data["divergences"]["shown"]], ["only-left"])
        self.assertEqual(data["divergences"]["shown"][0]["calls"], 3)

    def test_thread_interleaving_is_not_a_divergence(self):
        left, right = Tr(), Tr()
        left.thread(1, "main")
        left.thread(2, "game+0x2000")
        for name, tid in (("A", 1), ("B", 2), ("C", 1), ("D", 2)):
            left.call(tid, "kernel32!" + name)
        right.thread(7, "game+0x2000")
        right.thread(8, "main")
        right.call(7, "kernel32!B")
        right.call(7, "kernel32!D")
        right.call(8, "kernel32!A")
        right.call(8, "kernel32!C")
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("threads=2", proc.stdout)

    def test_order_inside_a_thread_still_matters(self):
        self.assertEqual(self.run_tool(mk("kernel32!A", "kernel32!B"), mk("kernel32!B", "kernel32!A")).returncode, 1)

    def test_thread_on_one_side_only(self):
        left, right = Tr(), Tr()
        left.call(1, "kernel32!A")
        left.thread(9, "game+0x900")
        left.call(9, "kernel32!B")
        left.call(9, "kernel32!C")
        right.call(1, "kernel32!A")
        right.thread(7, "game+0x700")
        right.call(7, "kernel32!B")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual(rc, 1)
        self.assertEqual(data["threads_only"], [{"thread": "game+0x700#1", "side": "right", "calls": 1},
                                                {"thread": "game+0x900#1", "side": "left", "calls": 2}])
        self.assertEqual(data["divergences"]["total"], 0)
        proc = self.run_tool(left.text(), right.text())
        self.assertIn("thread=game+0x900#1 only-left calls=2", proc.stdout)
        self.assertIn("thread=game+0x700#1 only-right calls=1", proc.stdout)

    def test_extra_worker_with_the_same_start_is_thread_only(self):
        left, right = Tr(), Tr()
        for tid in (2, 3):
            left.thread(tid, "game+0x500", created=100 * tid)
            left.call(tid, "kernel32!W")
        right.thread(9, "game+0x500", created=5)
        right.call(9, "kernel32!W")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual(rc, 1)
        self.assertEqual(data["threads_only"], [{"thread": "game+0x500#2", "side": "left", "calls": 1}])
        self.assertEqual(data["divergences"]["total"], 0)

    def test_thread_option_limits_comparison(self):
        left, right = Tr(), Tr()
        for tr, name in ((left, "B"), (right, "Z")):
            tr.call(1, "kernel32!A")
            tr.thread(2, "game+0x100")
            tr.call(2, "kernel32!" + name)
        self.assertEqual(self.run_tool(left.text(), right.text()).returncode, 1)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "main").returncode, 0)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "game+0x100").returncode, 1)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "game+0x100#1").returncode, 1)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "game+0x100#2").returncode, 2)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "nope").returncode, 2)

    def test_thread_selector_is_normalised_like_the_starts(self):
        left, right = Tr(), Tr()
        for tr, name in ((left, "B"), (right, "Z")):
            tr.thread(2, "Game+0x1A")
            tr.call(2, "kernel32!" + name)
        for selector in ("game+0x01A", "GAME+0x1a#1", "game+0x1a"):
            with self.subTest(selector):
                self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", selector).returncode, 1)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "game+0x1b").returncode, 2)

    def test_module_and_caller_module_are_case_insensitive(self):
        left = mk(("KERNEL32.dll!Sleep", "-", "Game+0x1A"))
        right = mk(("kernel32.DLL!Sleep", "-", "GAME+0x1a"))
        self.assertEqual(self.run_tool(left, right).returncode, 0)

    def test_function_is_case_sensitive(self):
        self.assertEqual(self.run_tool(mk("kernel32!Sleep"), mk("kernel32!sleep")).returncode, 1)

    def test_ordinal_function_name(self):
        self.assertEqual(self.run_tool(mk("ws2_32.dll!#115"), mk("ws2_32.dll!#115")).returncode, 0)

    def test_caller_offset_differs(self):
        left = mk(("kernel32!Sleep", "-", "game+0x10"))
        right = mk(("kernel32!Sleep", "-", "game+0x20"))
        rc, data = self.run_json(left, right)
        self.assertEqual((rc, [d["kind"] for d in data["divergences"]["shown"]]), (1, ["only-left", "only-right"]))

    def test_unknown_caller_falls_back_to_module_and_function(self):
        left = mk(("kernel32!Sleep", "-", "game+0x10"), ("kernel32!Other", "-", "?"))
        right = mk(("kernel32!Sleep", "-", "?"), ("kernel32!Other", "-", "game+0x99"))
        proc = self.run_tool(left, right)
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_unknown_caller_ret_is_still_compared(self):
        left = mk(("kernel32!Sleep", "u:0x1", "?"))
        right = mk(("kernel32!Sleep", "u:0x2", "game+0x4"))
        rc, data = self.run_json(left, right)
        shown = data["divergences"]["shown"]
        self.assertEqual((rc, [d["kind"] for d in shown], shown[0]["caller"]), (1, ["ret"], "game+0x4"))

    def test_comments_and_blank_lines(self):
        left = Tr(stack="gta6rt", extra_lines=["# a comment", ""])
        left.call(1, "kernel32!A", "p:1", "game+0x1")
        left.raw("")
        left.raw("   ")
        left.call(1, "kernel32!B")
        right = Tr(stack="leonida-hle")
        right.call(1, "kernel32!A", "p:1", "game+0x1")
        right.call(1, "kernel32!B")
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("records=2 threads=1", proc.stdout)

    def test_crlf_input(self):
        text = mk(*BASE).replace("\n", "\r\n")
        path = os.path.join(self.dir, "crlf.trace")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        trace = call_trace_diff.parse_trace(path)
        self.assertEqual((trace.label, trace.ncalls, trace.rules), ("crlf.trace", 3, RULES))


class JoinTests(TraceDiffCase):
    def nested(self, outer_ret="u:0x1", inner_ret="hr:0x00000000"):
        tr = Tr()
        outer = tr.enter(1, "kernel32!Outer")
        inner = tr.enter(1, "kernel32!Inner", "game+0x20")
        tr.leave(1, inner, inner_ret)
        tr.leave(1, outer, outer_ret)
        return tr.text(), outer, inner

    def test_nested_calls_are_joined_by_call_seq(self):
        left, outer, inner = self.nested()
        self.assertEqual(self.run_tool(left, self.nested()[0]).returncode, 0)
        right, _, _ = self.nested(outer_ret="u:0x2")
        rc, data = self.run_json(left, right)
        self.assertEqual(rc, 1)
        shown = data["divergences"]["shown"]
        self.assertEqual([(d["kind"], d["call"], d["left_seq"], d["left"], d["right"]) for d in shown],
                         [("ret", "kernel32!Outer", outer, "u:0x1", "u:0x2")])
        right, _, _ = self.nested(inner_ret="hr:0x80004005")
        rc, data = self.run_json(left, right)
        self.assertEqual([(d["call"], d["left_seq"]) for d in data["divergences"]["shown"]],
                         [("kernel32!Inner", inner)])

    def test_open_call_section_and_open_kind(self):
        left, right = Tr(), Tr()
        left.call(1, "kernel32!A", "u:0x1")
        crash = left.enter(1, "kernel32!B", "game+0x30", "hle")
        right.call(1, "kernel32!A", "u:0x1")
        returned = right.call(1, "kernel32!B", "hr:0x00000000", "game+0x30", "shim")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual((rc, self.kinds(data)), (1, [("open", crash, returned)]))
        shown = data["divergences"]["shown"][0]
        self.assertEqual((shown["left"], shown["right"]), ("open", "hr:0x00000000"))
        self.assertEqual(data["open_calls"], {"total": 1, "shown": [
            {"side": "left", "thread": "main", "seq": crash, "call": "kernel32!B", "caller": "game+0x30",
             "bind": "hle"}]})
        proc = self.run_tool(left.text(), right.text())
        self.assertIn("kind=open left_seq=%d right_seq=%d call=kernel32!B caller=game+0x30 left=open "
                      "right=hr:0x00000000 left_bind=hle right_bind=shim" % (crash, returned), proc.stdout)
        self.assertIn("Open calls at end of trace: 1", proc.stdout)
        self.assertIn("side=left thread=main seq=%d call=kernel32!B caller=game+0x30 bind=hle" % crash, proc.stdout)

    def test_open_on_right_side(self):
        left, right = Tr(), Tr()
        left.call(1, "kernel32!A", "u:0x1")
        right.enter(1, "kernel32!A")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual((rc, [d["kind"] for d in data["divergences"]["shown"]]), (1, ["open"]))
        self.assertEqual([o["side"] for o in data["open_calls"]["shown"]], ["right"])

    def test_open_on_both_sides_is_listed_but_not_a_divergence(self):
        left, right = Tr(), Tr()
        for tr in (left, right):
            tr.call(1, "kernel32!A")
            tr.enter(1, "kernel32!Wait")
            tr.thread(2, "game+0x200")
            tr.enter(2, "kernel32!Wait2")
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("Open calls at end of trace: 4", proc.stdout)
        self.assertIn("side=left thread=main", proc.stdout)
        self.assertIn("side=right thread=game+0x200#1", proc.stdout)

    def test_open_nested_stack_lists_every_open_call(self):
        tr = Tr()
        tr.enter(1, "kernel32!Outer")
        tr.enter(1, "kernel32!Inner")
        rc, data = self.run_json(tr.text(), tr.text())
        self.assertEqual(rc, 0)
        self.assertEqual([o["call"] for o in data["open_calls"]["shown"] if o["side"] == "left"],
                         ["kernel32!Outer", "kernel32!Inner"])

    def test_open_against_an_entry_only_call_is_not_reported(self):
        left, right = Tr(), Tr()
        left.enter(1, "kernel32!A")
        right.entry(1, "kernel32!A")
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_open_against_a_void_return_is_reported(self):
        left, right = Tr(), Tr()
        left.enter(1, "kernel32!ExitThing")
        right.call(1, "kernel32!ExitThing", "-")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual((rc, [d["kind"] for d in data["divergences"]["shown"]]), (1, ["open"]))

    def test_entry_records_are_never_compared(self):
        left, right = Tr(), Tr()
        left.entry(1, "kernel32!A", bind="unimpl")
        left.entry(1, "kernel32!B")
        left.call(1, "kernel32!C", "u:0x1")
        right.call(1, "kernel32!A", "hr:0x80004005")
        right.entry(1, "kernel32!B")
        right.entry(1, "kernel32!C")
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("records=3", proc.stdout)

    def test_unimpl_calls_are_counted_per_side(self):
        left, right = Tr(), Tr()
        left.entry(1, "kernel32!A", bind="unimpl")
        left.call(1, "kernel32!B", bind="unimpl")
        left.call(1, "kernel32!C")
        right.call(1, "kernel32!A")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual((data["left"]["unimpl"], data["right"]["unimpl"]), (2, 0))
        proc = self.run_tool(left.text(), right.text())
        self.assertIn("unimpl=2", proc.stdout.splitlines()[0])
        self.assertIn("unimpl=0", proc.stdout.splitlines()[1])


class FileShapeTests(TraceDiffCase):
    def test_trailing_nuls_and_partial_last_line_are_accepted(self):
        full = mk(*BASE)
        partial = "99\t1\tC\tkernel32!Cut\tgame+0x"
        for name, trailer in (("nuls", "\0" * 64), ("partial", partial), ("partial+nuls", partial + "\0" * 64),
                              ("partial mid-character", "99\t1\tC\tkernel32!é"[:-1] + "\0" * 5)):
            with self.subTest(name):
                proc = self.run_tool(full + trailer, full)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("records=3 threads=1", proc.stdout)

    def test_partial_last_line_cut_inside_a_utf8_character(self):
        data = mk(*BASE).encode("utf-8") + "99\txé".encode("utf-8")[:-1] + b"\0\0"
        path = os.path.join(self.dir, "cut.trace")
        with open(path, "wb") as handle:
            handle.write(data)
        self.assertEqual(call_trace_diff.parse_trace(path).ncalls, 3)

    def test_a_half_written_r_does_not_close_its_call(self):
        tr = Tr()
        crash = tr.enter(1, "kernel32!A")
        rc, data = self.run_json(tr.text("%d\t1\tR\t%d\thr:0x0000" % (tr.seq + 1, crash)), tr.text())
        self.assertEqual((rc, data["open_calls"]["total"]), (0, 2))

    def test_malformed_full_line_before_nuls_is_still_an_error(self):
        proc = self.run_tool(mk(*BASE) + "9\t1\tQ\n" + "\0" * 8, mk(*BASE))
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("left.trace:9:", proc.stderr)

    def test_malformed_lines_exit_2_with_line_number(self):
        tr = Tr()
        tr.call(1, "kernel32!A")  # header line 1, T line 2, C line 3, R line 4
        good = tr.text()
        done = tr.seq
        bad_cases = {
            "too few fields": "100\t1",
            "bad seq": "x\t1\tC\tkernel32!A\tgame+0x1\tshim",
            "bad tid": "100\tmain\tC\tkernel32!A\tgame+0x1\tshim",
            "empty tid": "100\t\tC\tkernel32!A\tgame+0x1\tshim",
            "unknown kind": "100\t1\tX\tkernel32!A\tgame+0x1\tshim",
            "C too few fields": "100\t1\tC\tkernel32!A\tgame+0x1",
            "C too many fields": "100\t1\tC\tkernel32!A\tgame+0x1\tshim\textra",
            "no bang": "100\t1\tC\tkernel32\tgame+0x1\tshim",
            "bad caller": "100\t1\tC\tkernel32!A\tgame\tshim",
            "bad bind": "100\t1\tC\tkernel32!A\tgame+0x1\tpointer",
            "duplicate seq": "%d\t1\tC\tkernel32!A\tgame+0x1\tshim" % (done - 1),
            "no T before a call": "100\t77\tC\tkernel32!A\tgame+0x1\tshim",
            "T too few fields": "100\t5\tT\tmain",
            "bad start": "100\t5\tT\tgame\t1",
            "bad created": "100\t5\tT\tmain\tlater",
            "R unknown call-seq": "100\t1\tR\t999\tu:0x1",
            "R call-seq not a number": "100\t1\tR\tx\tu:0x1",
            "R twice": "100\t1\tR\t%d\tu:0x1" % (done - 1),
            "bad ret": "100\t1\tR\t%d\thr:0x1" % (done - 1),
            "R too few fields": "100\t1\tR\t%d" % (done - 1),
            "bad pointer": "100\t1\tR\t%d\tp:2" % (done - 1),
            "bad bool": "100\t1\tR\t%d\tb:2" % (done - 1),
            "raw rax": "100\t1\tR\t%d\t0x1234" % (done - 1),
            "bad rules": None,
        }
        for name, bad in bad_cases.items():
            with self.subTest(name):
                if bad is None:
                    left = good.replace("rules=" + RULES, "rules=xyz")
                    line = 1
                else:
                    left = good + "\n" + bad + "\n"  # a blank line 5, the bad record line 6
                    line = 6
                proc = self.run_tool(left, good)
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("left.trace:%d:" % line, proc.stderr)
                proc = self.run_tool(good, left)
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("right.trace:%d:" % line, proc.stderr)

    def test_seq_must_start_at_one_and_increase(self):
        head = "# leonida-call-trace 1 stack=x rules=%s\n" % RULES
        cases = {
            "zero": head + "0\t1\tT\tmain\t1\n",
            "repeated": head + "1\t1\tT\tmain\t1\n1\t1\tC\tk!A\tgame+0x1\tshim\n",
            "backwards": head + "5\t1\tT\tmain\t1\n3\t1\tC\tk!A\tgame+0x1\tshim\n",
        }
        for name, text in cases.items():
            with self.subTest(name):
                proc = self.run_tool(text, mk(*BASE))
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("left.trace:%d:" % (3 if name != "zero" else 2), proc.stderr)
                self.assertIn("seq", proc.stderr)

    def test_r_for_another_thread_or_an_entry_record_is_an_error(self):
        tr = Tr()
        seq = tr.enter(1, "kernel32!A")
        tr.thread(2, "game+0x200")
        tr.raw("%d\t2\tR\t%d\tu:0x1" % (tr.seq + 1, seq))
        proc = self.run_tool(tr.text(), mk(*BASE))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("left.trace:5:", proc.stderr)
        tr = Tr()
        seq = tr.entry(1, "kernel32!A")
        tr.raw("%d\t1\tR\t%d\tu:0x1" % (tr.seq + 1, seq))
        proc = self.run_tool(tr.text(), mk(*BASE))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("left.trace:4:", proc.stderr)

    def test_unsupported_version_is_a_parse_error(self):
        proc = self.run_tool("# leonida-call-trace 2 stack=x\n", mk("kernel32!A"))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("left.trace:1:", proc.stderr)

    def test_provisional_record_shape_is_rejected(self):
        old = "# leonida-call-trace 1\n1\tmain\tkernel32!A\tp:1\tgame+0x10\n"
        proc = self.run_tool(old, mk("kernel32!A"))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("left.trace:2:", proc.stderr)

    def test_a_reused_thread_id_starts_a_new_thread(self):
        tr = Tr()
        tr.thread(5, "game+0x100")
        tr.call(5, "kernel32!A")
        tr.thread(5, "game+0x200")
        tr.call(5, "kernel32!B")
        path = self.write("reuse.trace", tr.text())
        trace = call_trace_diff.parse_trace(path)
        self.assertEqual([(t.start, [c.func for c in t.calls]) for t in trace.threads],
                         [("game+0x100", ["A"]), ("game+0x200", ["B"])])

    def test_missing_input_exits_2(self):
        proc = subprocess.run([sys.executable, "-I", TOOL, os.path.join(self.dir, "none.a"),
                               os.path.join(self.dir, "none.b")], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)


class HeaderTests(TraceDiffCase):
    def test_title_bound_module_is_dropped_from_both_sides(self):
        left = Tr(stack="gta6rt", extra_lines=["# title-bound VCRuntime140.dll"])
        right = Tr(stack="leonida-hle")
        left.call(1, "kernel32!A", "u:0x1")
        left.call(1, "vcruntime140.dll!memcpy", "p:1")
        left.call(1, "kernel32!B")
        right.call(1, "kernel32!A", "u:0x1")
        right.call(1, "VCRUNTIME140.dll!memset", "p:1")  # bound to the title on the left only, dropped anyway
        right.call(1, "vcruntime140.dll!memcpy", "p:0")
        right.call(1, "kernel32!B")
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("title-bound modules dropped from both sides: vcruntime140.dll (calls dropped: left=1 right=2)",
                      proc.stdout)
        self.assertIn("records=2 threads=1", proc.stdout)
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual((rc, data["title_bound"]), (0, ["vcruntime140.dll"]))

    def test_thread_with_only_title_bound_calls_disappears(self):
        left = Tr(extra_lines=["# title-bound t.dll"])
        right = Tr()
        left.call(1, "kernel32!A")
        left.thread(2, "game+0x200")
        left.call(2, "t.dll!X")
        right.call(1, "kernel32!A")
        self.assertEqual(self.run_tool(left.text(), right.text()).returncode, 0)

    def test_differing_rules_print_a_warning(self):
        left = mk(*BASE, rules="aaaaaaaaaaaaaaaa")
        right = mk(*BASE, rules="bbbbbbbbbbbbbbbb")
        proc = self.run_tool(left, right)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("WARNING: rules differ (left=aaaaaaaaaaaaaaaa right=bbbbbbbbbbbbbbbb)", proc.stdout)
        self.assertIn("rules=aaaaaaaaaaaaaaaa", proc.stdout.splitlines()[0])
        rc, data = self.run_json(left, right)
        self.assertTrue(data["rules_differ"])
        proc = self.run_tool(left, mk(*BASE, rules="AAAAAAAAAAAAAAAA"))
        self.assertNotIn("WARNING", proc.stdout)

    def test_dropped_last_value_wins_and_warns(self):
        left = Tr(extra_lines=["# dropped 3"])
        left.call(1, "kernel32!A")
        left.raw("# dropped 12")
        left.call(1, "kernel32!B")
        right = mk("kernel32!A", "kernel32!B")
        proc = self.run_tool(left.text(), right)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        lines = proc.stdout.splitlines()
        self.assertIn("dropped=12", lines[0])
        self.assertIn("dropped=0", lines[1])
        self.assertIn("WARNING: left: the writer dropped 12 records", proc.stdout)
        self.assertIn("may be drops, not behaviour", proc.stdout)
        self.assertNotIn("WARNING: right", proc.stdout)
        rc, data = self.run_json(left.text(), right)
        self.assertEqual((data["left"]["dropped"], data["right"]["dropped"]), (12, 0))
        self.assertEqual(data["left"]["title_bound_calls"], 0)

    def test_dropped_zero_has_no_warning(self):
        proc = self.run_tool(mk("kernel32!A", extra_lines=["# dropped 0"]), mk("kernel32!A"))
        self.assertNotIn("WARNING", proc.stdout)

    def test_malformed_dropped_exit_2_with_line_number(self):
        for bad in ("# dropped", "# dropped many", "# dropped -1", "# dropped 1 2", "# dropped 0x10"):
            with self.subTest(bad):
                tr = Tr()
                tr.call(1, "kernel32!A")
                tr.raw(bad)  # header 1, T 2, C 3, R 4, bad 5
                proc = self.run_tool(tr.text(), mk("kernel32!A"))
                self.assertEqual(proc.returncode, 2, proc.stdout)
                self.assertIn("left.trace:5:", proc.stderr)

    def test_truncated_is_shown_per_side(self):
        left = Tr(extra_lines=["# truncated"])
        left.call(1, "kernel32!A")
        proc = self.run_tool(left.text(), mk("kernel32!A"))
        lines = proc.stdout.splitlines()
        self.assertIn("truncated=yes", lines[0])
        self.assertIn("truncated=no", lines[1])
        rc, data = self.run_json(left.text(), mk("kernel32!A"))
        self.assertEqual((data["left"]["truncated"], data["right"]["truncated"]), (True, False))


class PairingTests(TraceDiffCase):
    WORKER = "game+0xa000"

    def traces(self):
        """Two workers with one start; the sides create them in the opposite order."""
        left, right = Tr(), Tr()
        left.call(1, "kernel32!Main")
        right.call(1, "kernel32!Main")
        left.thread(10, self.WORKER, created=100)
        left.thread(11, self.WORKER, created=200)
        right.thread(20, self.WORKER, created=100)
        right.thread(21, self.WORKER, created=200)
        # left: 10 runs X, Y and 11 runs P, Q. right: 20 (created first) runs P, Q and 21 runs X, Y.
        for tr, first, second in ((left, 10, 11), (right, 21, 20)):
            tr.call(first, "kernel32!X", "u:0x1", "game+0x100")
            tr.call(first, "kernel32!Y", "u:0x2", "game+0x110")
            tr.call(second, "kernel32!P", "u:0x3", "game+0x200")
            tr.call(second, "kernel32!Q", "u:0x4", "game+0x210")
        return left, right

    def test_threads_with_one_start_pair_by_call_sequence_not_by_created(self):
        left, right = self.traces()
        proc = self.run_tool(left.text(), right.text())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("threads on one side only: 0", proc.stdout)

    def test_pair_keys_follow_the_left_creation_order(self):
        left, right = self.traces()
        # make the right's P/Q thread return something else: it pairs with the left's second thread
        right.lines = [line.replace("u:0x4", "u:0x9") for line in right.lines]
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual(rc, 1)
        self.assertEqual([(d["thread"], d["call"]) for d in data["divergences"]["shown"]],
                         [("%s#2" % self.WORKER, "kernel32!Q")])
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", self.WORKER + "#1").returncode, 0)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", self.WORKER + "#2").returncode, 1)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", self.WORKER).returncode, 1)
        self.assertEqual(self.run_tool(left.text(), right.text(), "--thread", "main").returncode, 0)

    def test_the_best_prefix_pairs_first(self):
        left, right = Tr(), Tr()
        left.thread(10, self.WORKER, created=1)
        left.thread(11, self.WORKER, created=2)
        right.thread(20, self.WORKER, created=1)
        right.thread(21, self.WORKER, created=2)
        for name in ("A", "B", "C"):
            left.call(10, "kernel32!" + name)
        for name in ("A", "B", "D"):
            left.call(11, "kernel32!" + name)
        for name in ("A", "B", "D"):
            right.call(20, "kernel32!" + name)  # the first created on the right matches left 11, not left 10
        for name in ("A", "X", "Y"):
            right.call(21, "kernel32!" + name)
        rc, data = self.run_json(left.text(), right.text())
        # pairs: (left 11, right 20) with a 3-call prefix, then (left 10, right 21) with 1
        self.assertEqual({d["thread"] for d in data["divergences"]["shown"]}, {"%s#1" % self.WORKER})
        self.assertEqual(data["threads_only"], [])
        self.assertEqual({c["thread"] for c in data["counts"]["shown"]}, {"%s#1" % self.WORKER})
        self.assertEqual(data["counts"]["total"], 4)  # B, C, X, Y: only the poorly matched pair differs

    def test_equal_prefixes_pair_by_created_order(self):
        left, right = Tr(), Tr()
        for tr, order in ((left, (10, 11)), (right, (21, 20))):
            tr.thread(order[0], self.WORKER, created=1)
            tr.thread(order[1], self.WORKER, created=2)
            tr.call(order[0], "kernel32!A", "u:0x1")
            tr.call(order[1], "kernel32!A", "u:0x2")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual(rc, 0, data)

    def test_main_is_keyed_main_and_starts_compare_case_insensitively(self):
        left, right = Tr(), Tr()
        left.thread(1, "main")
        left.thread(2, "Game+0xA000")
        left.call(2, "kernel32!W", "u:0x1")
        right.thread(1, "main")
        right.thread(2, "game+0xa000")
        right.call(2, "kernel32!W", "u:0x2")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual([d["thread"] for d in data["divergences"]["shown"]], ["game+0xa000#1"])


class OutputTests(TraceDiffCase):
    def test_out_same_as_input_is_refused(self):
        a = self.write("left.trace", mk(*BASE))
        b = self.write("right.trace", mk(*BASE))
        for out in (a, b):
            proc = subprocess.run([sys.executable, "-I", TOOL, a, b, "--out", out], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            with open(out, encoding="utf-8", newline="") as handle:
                self.assertEqual(handle.read(), mk(*BASE))

    def test_unwritable_out_exits_2_with_a_message(self):
        out = os.path.join(self.dir, "no-such-dir", "report.txt")
        proc = self.run_tool(mk(*BASE), mk(BASE[0], BASE[2]), "--out", out)
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertIn("error: cannot write", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        proc = self.run_tool(mk(*BASE), mk(*BASE), "--out", self.dir)  # a directory
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)

    def test_out_writes_lf_file(self):
        out = os.path.join(self.dir, "report.txt")
        proc = self.run_tool(mk(*BASE), mk(BASE[0], BASE[2]), "--out", out)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        with open(out, "rb") as handle:
            data = handle.read()
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"\n"))
        self.assertIn(b"kind=only-left", data)

    def test_json_matches_text(self):
        left, right = Tr(), Tr()
        left.call(1, *BASE[0])
        left.call(1, BASE[1][0], "hr:0x00000000")
        left.call(1, *BASE[2])
        left.thread(3, "game+0x300")
        left.call(3, "kernel32!Sleep")
        left.call(1, "kernel32!Extra")
        right.call(1, *BASE[0])
        right.call(1, BASE[1][0], "hr:0x80004005")
        right.call(1, *BASE[2])
        text = self.run_tool(left.text(), right.text()).stdout
        proc = self.run_tool(left.text(), right.text(), "--json")
        self.assertTrue(proc.stdout.endswith("}\n"))
        data = json.loads(proc.stdout)
        self.assertEqual(proc.stdout, json.dumps(data, sort_keys=True, indent=2) + "\n")
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(data["diverged"])
        self.assertEqual(data["left"]["records"], 5)
        self.assertEqual(data["right"]["threads"], 1)
        self.assertEqual(data["divergences"]["total"], 2)
        for d in data["divergences"]["shown"]:
            self.assertIn("kind=%s" % d["kind"], text)
            self.assertIn("call=%s" % d["call"], text)
        self.assertEqual([d["kind"] for d in data["divergences"]["shown"]], ["ret", "only-left"])
        self.assertIn("thread=game+0x300#1 only-left calls=1", text)
        self.assertEqual(data["threads_only"], [{"thread": "game+0x300#1", "side": "left", "calls": 1}])
        self.assertEqual(data["counts"]["total"], 1)
        self.assertIn("call=kernel32!Extra left=1 right=0 delta=-1", text)

    def test_json_identical(self):
        rc, data = self.run_json(mk(*BASE), mk(*BASE))
        self.assertEqual(rc, 0)
        self.assertFalse(data["diverged"])
        self.assertEqual(data["divergences"], {"shown": [], "total": 0})
        self.assertEqual(data["open_calls"], {"shown": [], "total": 0})

    def test_max_limits_listing_not_total(self):
        left = mk(*[("kernel32!F%d" % i, "u:0x1") for i in range(1, 8)])
        right = mk(*[("kernel32!F%d" % i, "u:0x2") for i in range(1, 8)])
        rc, data = self.run_json(left, right, "--max", "3")
        self.assertEqual((data["divergences"]["total"], len(data["divergences"]["shown"])), (7, 3))
        self.assertEqual([d["left_seq"] for d in data["divergences"]["shown"]], [seq_of(0), seq_of(1), seq_of(2)])
        self.assertEqual(data["counts"]["total"], 0)

    def test_ordering_by_left_seq_and_right_seq_for_only_right(self):
        left = mk(("kernel32!A", "u:0x1"), "kernel32!B", "kernel32!B2", "kernel32!B3", ("kernel32!C", "u:0x1"))
        right = mk(("kernel32!A", "u:0x2"), "kernel32!B", "kernel32!New", "kernel32!B2", "kernel32!B3",
                   ("kernel32!C", "u:0x2"))
        rc, data = self.run_json(left, right)
        self.assertEqual(self.kinds(data), [("ret", seq_of(0), seq_of(0)), ("only-right", None, seq_of(2)),
                                            ("ret", seq_of(4), seq_of(5))])


class OrderTests(TraceDiffCase):
    def test_divergences_are_positional_across_threads(self):
        # the right side makes many calls on another thread before the divergences: its seqs are far above the left's
        left, right = Tr(), Tr()
        right.thread(9, "game+0x900")
        for i in range(50):
            right.call(9, "kernel32!Spin%d" % i)
        left.call(1, "kernel32!A")
        left.call(1, "kernel32!B")
        left.call(1, "kernel32!C", "u:0x1")
        right.call(1, "kernel32!A")
        extra = right.call(1, "kernel32!Extra")
        right.call(1, "kernel32!B")
        right.call(1, "kernel32!C", "u:0x2")
        self.assertGreater(extra, 100)
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual([(d["kind"], d["call"]) for d in data["divergences"]["shown"]],
                         [("only-right", "kernel32!Extra"), ("ret", "kernel32!C")])
        self.assertEqual([d["anchor"] for d in data["divergences"]["shown"]], [seq_of(0), seq_of(2)])
        self.assertTrue(all("_pos" not in d and "_order" not in d for d in data["divergences"]["shown"]))

    def test_only_right_before_the_first_left_call_has_anchor_zero(self):
        left, right = Tr(), Tr()
        left.call(1, "kernel32!A", "u:0x1")
        right.call(1, "kernel32!New")
        right.call(1, "kernel32!A", "u:0x2")
        rc, data = self.run_json(left.text(), right.text())
        self.assertEqual([(d["kind"], d["anchor"]) for d in data["divergences"]["shown"]],
                         [("only-right", 0), ("ret", seq_of(0))])

    def test_same_anchor_orders_by_thread_pairing_then_place(self):
        left, right = Tr(), Tr()
        for tr in (left, right):
            tr.thread(1, "main")
            tr.thread(2, "game+0x200")
        left.call(1, "kernel32!A")
        left.call(2, "kernel32!B")
        right.call(1, "kernel32!New1")  # both extra calls sit before the first left call of their thread: anchor 0
        right.call(1, "kernel32!A")
        right.call(2, "kernel32!New2")
        right.call(2, "kernel32!B")
        rc, data = self.run_json(left.text(), right.text())
        shown = data["divergences"]["shown"]
        self.assertEqual([(d["anchor"], d["thread"]) for d in shown], [(0, "game+0x200#1"), (0, "main")])


class MemoryTests(TraceDiffCase):
    CALLS = 200000
    PEAK_LIMIT = 60 * 1024 * 1024  # measured peak 28.6 MB (150 bytes per call)

    def test_parsing_a_large_trace_keeps_few_bytes_per_call(self):
        import tracemalloc
        path = os.path.join(self.dir, "big.trace")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("# leonida-call-trace 1 stack=x rules=%s\n1\t7\tT\tmain\t1\n" % RULES)
            seq = 2
            for i in range(self.CALLS):
                handle.write("%d\t7\tC\tkernel32!Func%d\tgame+0x%x\tshim\n" % (seq, i % 400, 0x1000 + (i % 700) * 8))
                handle.write("%d\t7\tR\t%d\tu:0x%08x\n" % (seq + 1, seq, i % 5))
                seq += 2
        tracemalloc.start()
        try:
            trace = call_trace_diff.parse_trace(path)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(trace.ncalls, self.CALLS)
        self.assertLess(peak, self.PEAK_LIMIT, "peak %.1f MB, %.0f bytes per call" % (peak / 2**20, peak / self.CALLS))


class WindowTests(TraceDiffCase):
    def test_window_smaller_than_trace_still_finds_divergence(self):
        names = ["kernel32!F%d" % (i % 37) for i in range(1000)]
        right_names = names[:700] + ["kernel32!Injected"] + names[700:]
        for window in ("50", "7", "2000"):
            with self.subTest(window=window):
                rc, data = self.run_json(mk(*names), mk(*right_names), "--window", window)
                self.assertEqual(rc, 1)
                self.assertEqual(self.kinds(data), [("only-right", None, seq_of(700))])
                self.assertEqual(data["divergences"]["shown"][0]["call"], "kernel32!Injected")

    def test_window_bridges_insertion_longer_than_window(self):
        names = ["kernel32!F%d" % i for i in range(300)]
        extra = ["kernel32!X%d" % i for i in range(200)]
        rc, data = self.run_json(mk(*names), mk(*(names[:100] + extra + names[100:])), "--window", "20")
        self.assertEqual(self.kinds(data), [("only-right", None, seq_of(100))])
        self.assertEqual(data["divergences"]["shown"][0]["calls"], 200)

    def test_window_must_be_positive(self):
        self.assertEqual(self.run_tool(mk(*BASE), mk(*BASE), "--window", "0").returncode, 2)

    def test_long_trace_terminates(self):
        calls = [("kernel32!F%d" % (i % 500), "u:0x%x" % (i % 3)) for i in range(150000)]
        right_calls = list(calls)
        right_calls[100000] = ("kernel32!Changed", "u:0x1")
        rc, data = self.run_json(mk(*calls), mk(*right_calls))
        self.assertEqual(rc, 1)
        self.assertEqual([d["kind"] for d in data["divergences"]["shown"]], ["only-left", "only-right"])
        self.assertEqual(data["divergences"]["shown"][0]["left_seq"], seq_of(100000))

    def test_help(self):
        proc = subprocess.run([sys.executable, "-I", TOOL, "--help"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--window", proc.stdout)
        self.assertIn("START[#N]", proc.stdout)


class AlignTests(unittest.TestCase):
    def test_align_covers_both_sequences(self):
        a = list("abcdefgh")
        b = list("abxdefyyh")
        ops = call_trace_diff.align(a, b, 3)
        self.assertEqual(sum(i2 - i1 for tag, i1, i2, j1, j2 in ops), len(a))
        self.assertEqual(sum(j2 - j1 for tag, i1, i2, j1, j2 in ops), len(b))
        self.assertEqual([(i1, j1) for tag, i1, i2, j1, j2 in ops][0], (0, 0))


if __name__ == "__main__":
    unittest.main()

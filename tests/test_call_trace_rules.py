"""The import call trace's rules file and the one rule that keeps gta6rt's shims honest about their caller.

    python -I tests/test_call_trace_rules.py

`tools/call_trace_rules.def` is read by both runtimes (runtime/shims/call_trace.h includes it, leonida-hle parses the
same text), so its grammar is checked here: one rule per line, string literals only, a known macro with the right
number of arguments. Its FNV-1a 64 hash (the macro name, a NUL, each argument, a NUL, in file order: the `rules=` of
the trace header) is recomputed and compared with the constant runtime/test/call_trace_test.cpp asserts, so a rule
change fails here until that constant is updated, and the same constant has to be updated in the leonida-hle tests.

With the trace on, a shim is called by the trace's wrap stub, not by the title: a raw `_ReturnAddress()` there names
the stub. Every shim reads its caller through `RT_CALLER()` (runtime/shims/call_trace_caller.h); the only raw uses
left are that header and the two D3D12 COM files, whose methods are not reached through an import table.

Standard library only; sources only: no build, no GPU, no game files.
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = os.path.join(ROOT, "tools", "call_trace_rules.def")
CPP_TEST = os.path.join(ROOT, "runtime", "test", "call_trace_test.cpp")

# macro -> number of string arguments
MACROS = {
    "CT_SKIP": 1,
    "CT_SKIP_HAS": 1,
    "CT_SKIP_MODULE": 1,
    "CT_ENTRY": 1,
    "CT_ENTRY_HAS": 1,
    "CT_VOID": 1,
    "CT_BOOL": 1,
    "CT_U32": 1,
    "CT_HR": 1,
    "CT_HR_MOD": 2,
    "CT_NOT_HR": 1,
}
LITERAL = r'"[^"\\]*"'
RULE = re.compile(r"(CT_[A-Z0-9_]+)\((%s(?:, %s)*)\)" % (LITERAL, LITERAL))

# Raw _ReturnAddress() is allowed here only.
RAW_ALLOWED = {
    "runtime/shims/call_trace_caller.h",
    "runtime/shims/d3d12_xs_device.cpp",
    "runtime/shims/d3d12_vulkan_device.cpp",
}
SCANNED_DIRS = ("runtime/shims", "runtime/src")
SOURCE_SUFFIXES = (".cpp", ".h", ".hpp", ".cc", ".cxx", ".inl")


def read(path):
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return f.read()


def parse_rules(text):
    """[(macro, [argument, ...])] in file order; raises ValueError naming the line that breaks the grammar."""
    rules = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        m = RULE.fullmatch(line)
        if not m:
            raise ValueError("line %d is not one rule of string literals: %r" % (number, raw))
        macro = m.group(1)
        args = [a[1:-1] for a in re.findall(LITERAL, m.group(2))]
        if macro not in MACROS:
            raise ValueError("line %d: unknown macro %s" % (number, macro))
        if len(args) != MACROS[macro]:
            raise ValueError("line %d: %s takes %d argument(s), has %d" % (number, macro, MACROS[macro], len(args)))
        if any(not a for a in args):
            raise ValueError("line %d: an empty argument" % number)
        rules.append((macro, args))
    return rules


def rules_hash(rules):
    h = 0xCBF29CE484222325
    for macro, args in rules:
        for part in [macro] + args:
            for byte in part.encode("utf-8") + b"\0":
                h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def strip_comments(text):
    """The text without // and /* */ comments and with string and character literals blanked, lines kept."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        two = text[i:i + 2]
        if two == "//":
            while i < n and text[i] != "\n":
                i += 1
        elif two == "/*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append("\n" * text.count("\n", i, end))
            i = end
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def raw_return_address_uses(root=ROOT):
    """["path:line"] of every `_ReturnAddress(` in code under runtime/shims and runtime/src outside RAW_ALLOWED."""
    found = []
    for directory in SCANNED_DIRS:
        for base, dirs, files in os.walk(os.path.join(root, *directory.split("/"))):
            dirs[:] = [d for d in dirs if d not in ("build", "__pycache__")]
            for name in sorted(files):
                if not name.endswith(SOURCE_SUFFIXES):
                    continue
                path = os.path.join(base, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                if rel in RAW_ALLOWED:
                    continue
                for number, line in enumerate(strip_comments(read(path)).splitlines(), 1):
                    if re.search(r"(?<![A-Za-z0-9_])_ReturnAddress\s*\(", line):
                        found.append("%s:%d" % (rel, number))
    return found


class CallTraceRulesTest(unittest.TestCase):
    def test_grammar(self):
        rules = parse_rules(read(RULES))
        self.assertEqual(len(rules), 199)  # leonida-hle asserts the same count
        self.assertEqual({m for m, _ in rules} - set(MACROS), set())

    def test_grammar_rejects(self):
        for bad in ('CT_SKIP(malloc)', 'CT_SKIP("a", "b")', 'CT_HR_MOD("a")', 'CT_NOPE("a")', 'CT_SKIP("")',
                    'CT_SKIP("a") // trailing', 'CT_SKIP("a\\"b")', 'CT_SKIP("a"),', "CT_SKIP('a')"):
            with self.assertRaises(ValueError, msg=bad):
                parse_rules(bad)
        self.assertEqual(parse_rules('// c\n\nCT_HR_MOD("m.dll", "P")\n'), [("CT_HR_MOD", ["m.dll", "P"])])

    def test_no_duplicate_rules(self):
        seen = {}
        for number, line in enumerate(read(RULES).splitlines(), 1):
            line = line.strip()
            if line and not line.startswith("//"):
                self.assertNotIn(line, seen, "line %d repeats line %d" % (number, seen.get(line, 0)))
                seen[line] = number

    def test_names_are_not_in_both_skip_and_entry(self):
        rules = parse_rules(read(RULES))
        skipped = {a[0] for m, a in rules if m == "CT_SKIP"}
        entry = {a[0] for m, a in rules if m == "CT_ENTRY"}
        self.assertEqual(skipped & entry, set())

    def test_hash_matches_the_cpp_test(self):
        want = rules_hash(parse_rules(read(RULES)))
        m = re.search(r'kExpectedRulesHash\[\]\s*=\s*"([0-9a-f]{16})"', read(CPP_TEST))
        self.assertIsNotNone(m, "runtime/test/call_trace_test.cpp has no kExpectedRulesHash")
        self.assertEqual(m.group(1), want, "the rules changed: update kExpectedRulesHash here and in the leonida-hle tests")

    def test_hash_of_a_known_input(self):
        # FNV-1a 64 of "CT_SKIP\0malloc\0", computed by hand once, so the algorithm itself is pinned.
        h = 0xCBF29CE484222325
        for byte in b"CT_SKIP\0malloc\0":
            h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        self.assertEqual(rules_hash([("CT_SKIP", ["malloc"])]), "%016x" % h)
        self.assertEqual(rules_hash([]), "cbf29ce484222325")
        # The value the leonida-hle tests assert for these two rules.
        self.assertEqual(rules_hash([("CT_SKIP", ["a"]), ("CT_HR_MOD", ["m", "p"])]), "a0d02896c3400acb")


class ReturnAddressTest(unittest.TestCase):
    def test_no_raw_return_address_in_shims(self):
        self.assertEqual(raw_return_address_uses(), [],
                         "use RT_CALLER() (runtime/shims/call_trace_caller.h): with LEONIDA_CALL_TRACE set a shim's "
                         "return address is the trace's wrap stub")

    def test_the_scan_sees_a_raw_use(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            shims = os.path.join(root, "runtime", "shims")
            os.makedirs(shims)
            os.makedirs(os.path.join(root, "runtime", "src"))
            with open(os.path.join(shims, "a.cpp"), "w", encoding="utf-8", newline="\n") as f:
                f.write('// _ReturnAddress() in a comment\nconst char* s = "_ReturnAddress()";\n'
                        "void* f() { return _ReturnAddress(); }\n")
            self.assertEqual(raw_return_address_uses(root), ["runtime/shims/a.cpp:3"])

    def test_the_replacement_exists(self):
        text = read(os.path.join(ROOT, "runtime", "shims", "call_trace_caller.h"))
        self.assertIn("#define RT_CALLER()", text)
        for name in ("xmem.cpp", "file_system.cpp", "xapu_chad.cpp", "xapu_queue.cpp", "xg_xs.cpp"):
            self.assertIn('#include "call_trace_caller.h"', read(os.path.join(ROOT, "runtime", "shims", name)), name)


if __name__ == "__main__":
    unittest.main()

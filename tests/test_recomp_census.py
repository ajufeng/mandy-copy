"""Unit tests for tools/recomp_census.py: the .pdata recompiler census.

The PE fixture is built byte by byte — a minimal PE32+ image whose .pdata lists
three functions over .text: one clean, one containing an unhandled (x87) insn,
one exercising indirect control flow — so the test needs no game files and no
third-party packages.

    python -I tests/test_recomp_census.py
"""
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TOOLS_DIR = os.path.join(ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import recomp_census as rc  # noqa: E402
import pe_inspect  # noqa: E402

TEXT_RVA = 0x1000
TEXT_RAW = 0x200
TEXT_SIZE = 0x2000
IMAGE_BASE = 0x140000000


def build_pe() -> bytes:
    """PE32+ with .text holding 3 functions and .pdata/.xdata describing them."""
    opt_size = 240
    buf = bytearray(TEXT_RAW + TEXT_SIZE)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x40)
    buf[0x40:0x44] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", buf, 0x44, 0x8664, 2, 0, 0, 0, opt_size, 0x0022)
    opt = 0x58
    struct.pack_into("<H", buf, opt, 0x20B)
    struct.pack_into("<I", buf, opt + 20, TEXT_RVA + 0x50)            # AddressOfEntryPoint
    struct.pack_into("<Q", buf, opt + 24, IMAGE_BASE)                 # ImageBase
    struct.pack_into("<I", buf, opt + 56, 0x4000)                     # SizeOfImage
    struct.pack_into("<I", buf, opt + 60, TEXT_RAW)                   # SizeOfHeaders
    struct.pack_into("<I", buf, opt + 108, 16)                        # NumberOfRvaAndSizes
    # exception directory: .pdata @ 0x2000, unwind info @ 0x2100 (same section)
    struct.pack_into("<II", buf, opt + 112 + 3 * 8, 0x2000, 3 * 12)
    sec = opt + opt_size
    buf[sec:sec + 8] = b".text\0\0\0"
    struct.pack_into("<IIII", buf, sec + 8, TEXT_SIZE, TEXT_RVA, TEXT_SIZE, TEXT_RAW)

    def place(rva: int, blob: bytes) -> None:
        at = TEXT_RAW + (rva - TEXT_RVA)
        buf[at:at + len(blob)] = blob

    # fn1 @ 0x1000: mov eax,5; add eax,3; ret          (clean)
    place(0x1000, bytes.fromhex("b805000000" "83c003" "c3"))
    # fn2 @ 0x1010: mov eax,1; fldz (x87); ret         (gap)
    place(0x1010, bytes.fromhex("b801000000" "d9e8" "c3"))
    # fn3 @ 0x1020: mov rax,target; jmp rax; ret       (indirect)
    target = IMAGE_BASE + 0x102F
    place(0x1020, bytes.fromhex("48b8" + target.to_bytes(8, "little").hex() + "ffe0" "c3"))
    place(0x102F, bytes.fromhex("c3"))
    # .pdata: (begin, end, unwind_rva)
    entries = [(0x1000, 0x1009, 0x2100), (0x1010, 0x1018, 0x2104), (0x1020, 0x1030, 0x2108)]
    for i, (b, e, u) in enumerate(entries):
        place(0x2000 + i * 12, struct.pack("<III", b, e, u))
    # UNWIND_INFO headers: ver=1, flags=0, codes=1
    for i in range(3):
        place(0x2100 + i * 4, bytes([0x01, 0x01, 0x00, 0x00]))
    return bytes(buf)


class CensusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.path = os.path.join(cls.tmp, "fixture.exe")
        with open(cls.path, "wb") as f:
            f.write(build_pe())
        cls.r = rc.census(cls.path)

    def test_pdata_walk(self):
        r = self.r
        self.assertEqual(r["pdata_functions"], 3)
        self.assertGreaterEqual(r["insns"], 6)

    def test_coverage_split(self):
        r = self.r
        # fn1 and fn3 translate (indirect jmp goes through the dispatch table);
        # fn2 has the x87 gap.
        self.assertEqual(r["functions_fully_covered"], 2)
        self.assertEqual(r["functions_with_gaps"], 1)

    def test_unhandled_and_indirect(self):
        r = self.r
        unh = dict(r["unhandled"])
        self.assertIn("x87", unh)
        ind = r["indirect_control_flow"]
        self.assertGreaterEqual(ind.get("jmp", 0), 1)
        self.assertGreaterEqual(ind.get("ret", 0), 2)

    def test_unwind_flags(self):
        r = self.r
        self.assertEqual(r["unwind_flags"].get("none"), 3)

    def test_mnemonic_histogram(self):
        r = self.r
        names = {k for k, _ in r["top_mnemonics"]}
        self.assertIn("mov", names)
        self.assertIn("ret", names)

    def test_markdown_report(self):
        md = rc.to_markdown(self.r)
        self.assertIn(".pdata functions: 3", md)
        self.assertIn("x87", md)


def build_pe_insertq() -> bytes:
    """build_pe() with fn1 replaced by F2 0F 78 (insertq) + ret.

    SSE4a F2 0F 78 /r reads two imm8 bytes. A decoder that reads one stops in the
    middle of the second immediate where fn1's ret begins, so the rest of the
    function decodes as garbage and its ret is never seen.
    """
    buf = bytearray(build_pe())
    at = TEXT_RAW + (0x1000 - TEXT_RVA)
    buf[at:at + 7] = bytes.fromhex("f20f78c11010c3")
    struct.pack_into("<I", buf, TEXT_RAW + (0x2004 - TEXT_RVA), 0x1007)  # fn1 end
    return bytes(buf)


class InsertqCensusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.path = os.path.join(cls.tmp, "insertq.exe")
        with open(cls.path, "wb") as f:
            f.write(build_pe_insertq())
        cls.r = rc.census(cls.path)

    def test_insertq_fn1_decodes_to_end(self):
        with open(self.path, "rb") as f:
            img = pe_inspect.PeImage(f.read())
        st = rc.census_function(img, 0x1000, 0x1007, IMAGE_BASE)
        self.assertEqual(dict(st["mnem"]), {"sse": 1, "ret": 1})

    def test_insertq_census_has_no_resync_garbage(self):
        r = self.r
        mnems = {k for k, _ in r["top_mnemonics"]}
        self.assertIn("sse", mnems)
        self.assertNotIn("adc", mnems)  # the second immediate byte, mis-decoded
        self.assertEqual(r["decode_errors"], 0)
        # fn1's ret is only counted when both immediate bytes are consumed
        self.assertEqual(r["indirect_control_flow"].get("ret"), 4)


class EdgeTests(unittest.TestCase):
    def test_non_x64_rejected(self):
        buf = bytearray(build_pe())
        struct.pack_into("<H", buf, 0x44, 0x14C)  # x86, not x86-64
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
            f.write(bytes(buf))
            path = f.name
        try:
            with self.assertRaises(pe_inspect.PeFormatError):
                rc.census(path)
        finally:
            os.unlink(path)

    def test_truncated_vex_prefix_is_a_gap_not_a_crash(self):
        # A .pdata function whose bytes end inside a three-byte VEX prefix: decode_one must report a
        # decode gap rather than read past the function's buffer and abort the whole census. Any
        # .pdata boundary can cut a prefix; the retail image reached the same read through the
        # vzeroupper desync covered by test_vzeroupper_does_not_desync_a_function.
        buf = bytearray(build_pe())

        def at(rva):
            return TEXT_RAW + (rva - TEXT_RVA)

        buf[at(0x1040):at(0x1043)] = bytes.fromhex("c468c3")
        struct.pack_into("<III", buf, at(0x2024), 0x1040, 0x1043, 0x210C)   # 4th .pdata entry
        struct.pack_into("<II", buf, 0x58 + 112 + 3 * 8, 0x2000, 4 * 12)   # exception dir: 4
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
            f.write(bytes(buf))
            path = f.name
        try:
            r = rc.census(path)
        finally:
            os.unlink(path)
        self.assertEqual(r["pdata_functions"], 4)
        self.assertGreaterEqual(r["decode_errors"], 1)

    def test_vzeroupper_does_not_desync_a_function(self):
        # A .pdata function that is exactly "vzeroupper; ret". vzeroupper takes no ModRM byte,
        # so both instructions must be decoded (the ret is indirect control flow). Reading a
        # ModRM byte after the three-byte vzeroupper ate the 0xc3 and swallowed the ret. In
        # the retail image rva 0xa4ab00 ends "add rsp,68h; ret" and the walk read "c4 68 c3".
        buf = bytearray(build_pe())

        def at(rva):
            return TEXT_RAW + (rva - TEXT_RVA)

        buf[at(0x1050):at(0x1054)] = bytes.fromhex("c5f877c3")
        struct.pack_into("<III", buf, at(0x2024), 0x1050, 0x1054, 0x210C)   # 4th .pdata entry
        struct.pack_into("<II", buf, 0x58 + 112 + 3 * 8, 0x2000, 4 * 12)   # exception dir: 4
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as f:
            f.write(bytes(buf))
            path = f.name
        try:
            r = rc.census(path)
        finally:
            os.unlink(path)
        self.assertEqual(r["pdata_functions"], 4)
        self.assertEqual(r["decode_errors"], 0)
        self.assertEqual(r["insns"], 13)                          # 12 without the fix
        self.assertEqual(r["indirect_control_flow"].get("ret"), 5)   # 4 without the fix
        self.assertIn("v77", {k for k, _ in r["top_mnemonics"]})


class WrongInputTests(unittest.TestCase):
    """A wrong input is one ERROR line and exit 2, not a traceback."""

    def run_main(self, argv):
        import contextlib
        import io
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
            code = rc.main(argv)
        return code, err.getvalue(), out.getvalue()

    def assert_error_line(self, code, err):
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("ERROR: "), err)
        self.assertEqual(err.count("\n"), 1, err)
        self.assertNotIn("Traceback", err)

    def test_missing_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, err, _ = self.run_main([os.path.join(tmp, "missing.exe"), "--out", tmp])
            self.assert_error_line(code, err)
            self.assertEqual(os.listdir(tmp), [])

    def test_folder_as_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "image")
            os.mkdir(folder)
            code, err, _ = self.run_main([folder, "--out", tmp])
            self.assert_error_line(code, err)
            self.assertEqual(os.listdir(tmp), ["image"])

    def test_out_is_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "good.exe")
            with open(image, "wb") as f:
                f.write(build_pe())
            out = os.path.join(tmp, "out")
            with open(out, "wb") as f:
                f.write(b"keep")
            code, err, _ = self.run_main([image, "--out", out])
            self.assert_error_line(code, err)
            with open(out, "rb") as f:
                self.assertEqual(f.read(), b"keep")

    def test_good_image_still_writes_both_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = os.path.join(tmp, "good.exe")
            with open(image, "wb") as f:
                f.write(build_pe())
            out = os.path.join(tmp, "out")
            code, err, stdout = self.run_main([image, "--out", out])
            self.assertEqual(code, 0, err)
            self.assertEqual(sorted(os.listdir(out)), ["good.exe.recomp.json", "good.exe.recomp.md"])
            self.assertIn("3 fns", stdout)


if __name__ == "__main__":
    unittest.main()

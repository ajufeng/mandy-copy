"""FIX 9b-2: PS DB_SHADER_CONTROL bit 12 (DEPTH_BEFORE_SHADER) -> OpExecutionMode EarlyFragmentTests.

Verifies Mandy f33940415 / bf479a3cd parity:
- When FSSM PS header DB_SHADER_CONTROL (E + 0x138 = 0x24C for rec = 0xB0) sets bit 12 (0x1000)
  and the shader does not export depth/stencil (neither exp mrtz, nor DB_SHADER_CONTROL bits 0..2,
  nor OSG1 SV_Depth*/SV_StencilRef), emit OpExecutionMode %main EarlyFragmentTests.
- When bit 12 is clear, or the shader exports depth/stencil, or --no-early-depth is set, or no
  valid FSSM header is present, EarlyFragmentTests is NOT emitted.

All fixtures and synthetic FSSM/DXBC blobs are hand-written; no game data.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import support  # noqa: E402

rdna2spirv = support.rdna2spirv
fssm_header = rdna2spirv.fssm_header
FIXTURES = os.path.join(HERE, "fixtures")


def _load_asm(filename):
    with open(os.path.join(FIXTURES, filename), encoding="utf-8") as f:
        return [ln.split(";")[0].strip() for ln in f if ln.split(";")[0].strip()]


def _ps_fssm(db_shader_control, rec_off=0xB0, wave32=True):
    """Minimal FSSM blob carrying magic, wave flag, PS record slot at 0x40, and DB_SHADER_CONTROL."""
    at = 0x10 + rec_off + 0x54 + 0x138
    blob = bytearray(at + 4)
    blob[0:4] = b"FSSM"
    struct.pack_into("<Q", blob, 0x40, rec_off)
    if wave32:
        struct.pack_into("<I", blob, 0xD4, fssm_header.FLAG_WAVE32)
    struct.pack_into("<I", blob, at, db_shader_control)
    return bytes(blob)


def _dxbc_osg1(entries):
    """Build a minimal DXBC container with one OSG1 part. entries: [(name, sem_idx, sysv, reg, mask, rw, ctype)]."""
    n = len(entries)
    str_off = 8 + 32 * n
    strs = bytearray()
    recs = bytearray()
    for name, sem_idx, sysv, reg, mask, rw, ctype in entries:
        off = str_off + len(strs)
        strs += name.encode("ascii") + b"\x00"
        recs += struct.pack("<IIIIIIBBHI", 0, off, sem_idx, sysv, ctype, reg, mask, rw, 0, 0)
    part_body = struct.pack("<II", n, 8) + bytes(recs) + bytes(strs)
    part = b"OSG1" + struct.pack("<I", len(part_body)) + part_body
    head = 36
    return b"DXBC" + bytes(16) + struct.pack("<IIII", 1, head + len(part), 1, head) + part


def _validate_if_available(testcase, spv_text):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        return
    with tempfile.TemporaryDirectory() as tmp:
        sa = os.path.join(tmp, "t.spvasm")
        sv = os.path.join(tmp, "t.spv")
        with open(sa, "w", encoding="utf-8") as f:
            f.write(spv_text)
        r = subprocess.run(["spirv-as", "--target-env", "vulkan1.2", sa, "-o", sv], capture_output=True, text=True)
        testcase.assertEqual(r.returncode, 0, f"spirv-as failed:\n{r.stderr}")
        v = subprocess.run(["spirv-val", "--target-env", "vulkan1.2", sv], capture_output=True, text=True)
        testcase.assertEqual(v.returncode, 0, f"spirv-val failed:\n{v.stderr}")


class PsEarlyDepthTests(unittest.TestCase):
    def test_fssm_header_db_shader_control_parsing(self):
        self.assertEqual(fssm_header.db_shader_control(_ps_fssm(0x1450)), 0x1450)
        self.assertEqual(fssm_header.db_shader_control(_ps_fssm(0x1050, rec_off=0x100)), 0x1050)
        self.assertIsNone(fssm_header.db_shader_control(b"\x00" * 0x300))
        self.assertIsNone(fssm_header.db_shader_control(b"FSSM" + bytes(0x40)))
        self.assertIsNone(fssm_header.db_shader_control(b"FSSM" + bytes(0x300)))
        unset = bytearray(0x300)
        unset[0:4] = b"FSSM"
        struct.pack_into("<Q", unset, 0x40, fssm_header.CODE_END_UNSET)
        self.assertIsNone(fssm_header.db_shader_control(bytes(unset)))

    def test_emits_early_fragment_tests_when_bit12_set_and_no_depth_export(self):
        lines = _load_asm("ps_early_depth.asm")
        for db_val in (0x1050, 0x1450, 0x1010, 0x1410):
            with self.subTest(db_shader_control=hex(db_val)):
                spv = support.translate_lines("ps_early_depth", lines, fssm=_ps_fssm(db_val))
                gen = rdna2spirv.translate.last_gen
                self.assertTrue(gen.early_depth)
                self.assertIn("OpExecutionMode %main EarlyFragmentTests", spv)
                self.assertNotIn("OpExecutionMode %main DepthReplacing", spv)
                meta = rdna2spirv.shader_meta(gen, spv)
                self.assertTrue(meta.get("early_depth"))
                _validate_if_available(self, spv)

    def test_omits_early_fragment_tests_when_bit12_clear_or_no_fssm(self):
        lines = _load_asm("ps_early_depth.asm")
        for db_val in (0x0, 0x10, 0x50, 0x70, 0x200, 0x450):
            with self.subTest(db_shader_control=hex(db_val)):
                spv = support.translate_lines("ps_early_depth", lines, fssm=_ps_fssm(db_val))
                gen = rdna2spirv.translate.last_gen
                self.assertFalse(gen.early_depth)
                self.assertNotIn("OpExecutionMode %main EarlyFragmentTests", spv)
                self.assertNotIn("early_depth", rdna2spirv.shader_meta(gen, spv))
        spv_no_fssm = support.translate_lines("ps_early_depth", lines)
        self.assertNotIn("OpExecutionMode %main EarlyFragmentTests", spv_no_fssm)

    def test_omits_early_fragment_tests_when_shader_exports_depth_or_stencil(self):
        # 1. exp mrtz sets DepthReplacing -> must NOT combine with EarlyFragmentTests.
        mrtz_lines = _load_asm("ps_early_depth_mrtz.asm")
        spv_mrtz = support.translate_lines("ps_early_depth_mrtz", mrtz_lines, fssm=_ps_fssm(0x1450))
        gen = rdna2spirv.translate.last_gen
        self.assertTrue(gen.writes_depth)
        self.assertFalse(gen.early_depth)
        self.assertIn("OpExecutionMode %main DepthReplacing", spv_mrtz)
        self.assertNotIn("OpExecutionMode %main EarlyFragmentTests", spv_mrtz)
        _validate_if_available(self, spv_mrtz)

        # 2. DB_SHADER_CONTROL bits 0..2 set -> must NOT emit EarlyFragmentTests.
        lines = _load_asm("ps_early_depth.asm")
        for export_bit in (1, 2, 4):
            with self.subTest(export_bit=export_bit):
                spv = support.translate_lines("ps_early_depth", lines, fssm=_ps_fssm(0x1450 | export_bit))
                self.assertFalse(rdna2spirv.translate.last_gen.early_depth)
                self.assertNotIn("OpExecutionMode %main EarlyFragmentTests", spv)

        # 3. OSG1 declares SV_Depth / SV_DepthGreaterEqual / SV_DepthLessEqual / SV_StencilRef.
        for sysv in (65, 67, 68, 69):
            with self.subTest(osg1_sysv=sysv):
                dxbc = _dxbc_osg1([
                    ("SV_Target", 0, 64, 0, 0xF, 0xF, 3),
                    ("SV_Depth", 0, sysv, 1, 0x1, 0x1, 3),
                ])
                spv = support.translate_lines("ps_early_depth", lines, dxbc=dxbc, fssm=_ps_fssm(0x1450))
                self.assertFalse(rdna2spirv.translate.last_gen.early_depth)
                self.assertNotIn("OpExecutionMode %main EarlyFragmentTests", spv)

    def test_no_early_depth_opt_out(self):
        lines = _load_asm("ps_early_depth.asm")
        prev = rdna2spirv.EARLY_DEPTH
        rdna2spirv.EARLY_DEPTH = False
        try:
            spv = support.translate_lines("ps_early_depth", lines, fssm=_ps_fssm(0x1450))
            self.assertFalse(rdna2spirv.translate.last_gen.early_depth)
            self.assertNotIn("OpExecutionMode %main EarlyFragmentTests", spv)
        finally:
            rdna2spirv.EARLY_DEPTH = prev


if __name__ == "__main__":
    unittest.main()

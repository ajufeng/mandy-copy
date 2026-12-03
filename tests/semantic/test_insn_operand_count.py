"""A listing line with too few operands is a rejection naming the instruction, not a translator error.

A short line (`v_add_f32_e32 v0, v1`) comes from a hand-written fixture or a corrupted listing. Lowering read the
missing operand and failed with IndexError, ValueError (tuple unpacking) or TypeError deep inside Gen; Gen.insn
turned that into Unsupported only when the line had no operands at all. Gen.insn now calls
rdna2spirv.check_operand_count for each instruction it lowers, which compares the line with the operand count the
RDNA2 ISA tables (tools/rdna2_isa_tables.py, the decoder's tables) give its mnemonic and printed encoding (_e64 is
VOP3, _e32/_sdwa/_dpp are VOP1/VOP2/VOPC) and refuses `<op>: expects N operands, got M`. Operands a listing may
leave out do not count: the destination of a GFX10 v_cmpx, the destination of a FLAT/GLOBAL/SCRATCH atomic without
glc and of a buffer or FLAT-family load with lds (LLVM prints `buffer_load_dword v0, s[4:7], 0 offen lds`), and the
implicit VCC operands of a VOP2 or VOPC line (v_cndmask_b32 vD, src0, src1, v_add_co_ci_u32 vD, src0, src1,
v_cmp_class_f32_e32 src0, src1). Code that is never lowered (constant tables after s_endpgm), mnemonics outside
the tables (exp, the translator's own pseudo-ops) and the instructions lowered to nothing (NOOPS, such as
s_waitcnt_vscnt) are not checked.

    python -I tests/semantic/test_insn_operand_count.py

Standard library only: no GPU, no LLVM, no game data.
"""
import os
import struct
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support  # noqa: E402
from rdna2spirv import Unsupported  # noqa: E402

PS_END = ["exp mrt0 v0, v0, v0, v0 done vm", "s_endpgm"]
CS_END = ["s_endpgm"]


def compute_fssm(threads=64):
    """A minimal FSSM header for a wave32 compute program: RSRC2 (4 user SGPRs, TGID_X, LDS) and the group size."""
    hdr = bytearray(0x148)
    struct.pack_into("<I", hdr, 0xD4, 1 << 25)
    struct.pack_into("<4I", hdr, 0x138, 0x8088, threads, 1, 1)
    return bytes(hdr)

# One truncated line per lowering site the mutation sweep of D3D12-TRANSLATOR-MISSING-OPERAND found crashing:
# (stage, line, expected operand count, given operand count).
SHORT = (
    ("ps", "v_add_f32_e32 v0, v1", 3, 2),                         # Gen._insn VOP2 source read: IndexError
    ("ps", "v_max3_f32 v0, v1, v2", 4, 3),                        # Gen._insn tuple unpacking: ValueError
    ("ps", "v_med3_f32 v0, v1, v2", 4, 3),                        # Gen.med3_f tuple unpacking: ValueError
    ("ps", "v_cmp_lt_f32_e32 v1", 2, 1),                          # Gen.compare: IndexError
    ("ps", "s_add_u32 s0, s1", 3, 2),                             # Gen.sop2_b32_srcs: IndexError
    ("ps", "s_and_b64 s[0:1], exec", 3, 2),                       # Gen.holds_lane_mask(None): TypeError
    ("ps", "s_load_dwordx4 s[4:7]", 3, 1),                        # Gen.scalar_load: IndexError
    ("ps", "buffer_load_dword v1, v0 offen", 4, 2),               # Gen.buffer_address: IndexError
    ("cs", "ds_write_b32 v0", 2, 1),                              # Gen.lds_op: IndexError
    ("cs", "global_load_dword v[0:1], off", 3, 2),                # a load without lds prints its destination
    ("ps", "v_cndmask_b32_e64 v0, v1, v2", 4, 3),                 # VOP3 has no implicit VCC
    # Lines a pass before lowering used to read or rewrite, so Gen.insn's check never saw them as written:
    ("ps", "s_setreg_imm32_b32", 2, 0),                           # the rounding-mode scan read args[0]: IndexError
    ("ps", "s_setreg_b32", 2, 0),
    # explicit_carry_vcc gave these the two VCC operands of the VOP2 short form and they translated; VOP3B names
    # both SGPRs and has no short form (LLVM rejects the line).
    ("ps", "v_add_co_ci_u32_e64 v0, v1, v2", 5, 3),
    ("ps", "v_sub_co_ci_u32_e64 v0, v1, v2", 5, 3),
    ("ps", "v_subrev_co_ci_u32_e64 v0, v1, v2", 5, 3),
)


class ShortOperandLists(unittest.TestCase):
    def test_short_lines_raise_unsupported_naming_the_op(self):
        for stage, line, want, got in SHORT:
            op = line.split()[0]
            with self.subTest(line=line):
                end, fssm = (PS_END, None) if stage == "ps" else (CS_END, compute_fssm())
                try:
                    support.translate_lines(f"{stage}_short_operands", [line] + end, fssm=fssm)
                except Unsupported as e:
                    noun = "operand" if want == 1 else "operands"
                    self.assertEqual(str(e), f"{op}: expects {want} {noun}, got {got}")
                except Exception as e:     # noqa: BLE001 - the regression is exactly a non-Unsupported error
                    self.fail(f"{line}: raised {type(e).__name__}: {e}, not Unsupported")
                else:
                    self.fail(f"{line}: a short operand list translated")

    def test_full_lines_still_translate(self):
        # The same instructions with all their operands, and the forms whose optional operands are left out.
        ps = ["v_add_f32_e32 v0, v1, v0",
              "v_max3_f32 v0, v1, v2, v3",
              "v_med3_f32 v0, v1, v2, v3",
              "v_cmp_lt_f32_e32 vcc_lo, v1, v0",
              "v_cmpx_lt_f32_e32 v1, v0",                 # GFX10 v_cmpx prints no destination
              "v_cmp_class_f32_e32 v1, v0",               # VOPC short form: the destination is VCC
              "v_cndmask_b32_e32 v0, v1, v0",             # VOP2 short form: the condition is VCC
              "v_add_co_ci_u32_e32 v0, v1, v0",           # VOP2 short form: carry-out and carry-in are VCC
              "v_add_co_ci_u32_e64 v0, s4, v1, v0, vcc_lo",  # VOP3B: all five operands
              "s_add_u32 s0, s1, s2",
              "s_load_dwordx4 s[4:7], s[0:1], 0x0",
              "buffer_load_dword v1, v0, s[4:7], 0 offen",
              "s_waitcnt vmcnt(0) lgkmcnt(0)"]
        self.assertIn("OpEntryPoint", support.translate_lines("ps_full_operands", ps + PS_END))
        cs = ["v_lshlrev_b32_e32 v1, 2, v0",
              "ds_write_b32 v1, v0",
              "global_atomic_add v1, v0, s[0:1]",         # no glc: LLVM prints no destination
              "s_endpgm"]
        self.assertIn("OpEntryPoint", support.translate_lines("cs_full_operands", cs, fssm=compute_fssm()))

    def test_buffer_load_lds_has_no_destination(self):
        # Valid LLVM output: the load into LDS prints no vdata. The translator does not lower it, and says so
        # with its own message, not as a short line.
        with self.assertRaises(Unsupported) as cm:
            support.translate_lines("ps_buffer_lds", ["buffer_load_dword v0, s[4:7], 0 offen lds"] + PS_END)
        self.assertEqual(str(cm.exception), "buffer_load_dword form")

    def test_bare_exp_in_a_vertex_shader_is_not_a_translator_error(self):
        # exp is outside the ISA tables; the vertex-stage scan of its param targets read args[0] before lowering:
        # IndexError. The scan now skips the bare line and leaves it to lowering.
        try:
            support.translate_lines("vs_bare_exp", ["exp"] + CS_END)
        except Unsupported:
            pass
        except Exception as e:     # noqa: BLE001 - the regression is exactly a non-Unsupported error
            self.fail(f"bare exp: raised {type(e).__name__}: {e}, not Unsupported")

    def test_short_line_after_s_endpgm_is_not_checked(self):
        # Constant tables after the end of the program decode into arbitrary, possibly short, lines; they are never
        # lowered, so they are not refused.
        self.assertIn("OpEntryPoint", support.translate_lines(
            "ps_junk_after_end", PS_END + ["v_add_f32_e32 v0, v1", "v_madak_f32_dpp v1, v2, v3 dpp8:[0,1,2,3,4,5,6,7]"]))


if __name__ == "__main__":
    unittest.main()

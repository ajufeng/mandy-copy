"""The translator refuses a listing it cannot read; it does not fail on it.

A listing is data: llvm-mc's text for what it decoded. What the translator does not model is reported
(`Unsupported`, by name), never guessed - the contract in docs/design.md. An operand the parser did not
understand (the parser leaves it raw) and a modifier whose value is not a bit are text the translator
cannot read, so the listing is refused the same way: the shader is skipped and the run continues, instead
of ending in a Python traceback.

The seeds are the fixtures in this directory, so the test needs no game files, no GPU and no SPIR-V tools.
The sweep is seeded, so a failure names the listing and the operand that caused it and can be reproduced.
"""
import os
import random
import struct
import unittest

import support

# The translator and the listing parser under test; support puts the repository's tools/ on the path.
rdna2spirv = support.rdna2spirv
import shader_ir  # noqa: E402  (the path is set by support)

# The seed of the sweep: the same run every time, so a failure is the same failure.
SEED = 20261202

# A token the parser cannot read as an operand: it is neither a register, nor a number, nor a special
# register, so tools/shader_ir.py leaves it raw.
UNREADABLE = "v3x"


def fssm(threads=64, wave64=False, user_sgprs=4):
    """A minimal synthetic FSSM header, for the compute and mesh fixtures."""
    hdr = bytearray(0x148)
    rsrc2 = (user_sgprs << 1) | 0x8080        # USER_SGPR + TGID_X + LDS
    if not wave64:
        struct.pack_into("<I", hdr, 0xD4, 1 << 25)      # the wave32 bit
    struct.pack_into("<4I", hdr, 0x138, rsrc2, threads, 1, 1)
    return bytes(hdr)


def replace_operand(line, index, text):
    """The instruction line with its `index`-th operand replaced by `text` (the comment is kept).

    The operands are the ones the parser sees: a modifier (``op_sel:[...]`` and the like) is not an
    operand, and the text of a modifier must not be cut in half."""
    code, sep, comment = line.partition(";")
    fields = code.split(maxsplit=1)
    rest = fields[1] if len(fields) > 1 else ""
    operands = [a.strip() for a in shader_ir.split_args(shader_ir.MODWORDS.sub("", rest)) if a.strip()]
    if len(operands) <= index:
        return None
    first = operands[index]
    at = code.find(first, code.index(fields[0]) + len(fields[0]))
    if at < 0:
        return None
    return code[:at] + text + code[at + len(first):] + sep + comment


class UnreadableListing(unittest.TestCase):
    """A listing the translator cannot read is refused by name, not fatal."""

    def translate(self, name, lines, header=None):
        return support.translate_listing(name, "\n".join(lines).encode("utf-8"), fssm=header)

    def test_an_operand_the_parser_cannot_read_is_refused(self):
        """An operand the parser does not understand, in every position an operand can be in."""
        cases = (
            # (name, the listing, the FSSM header)
            ("ps_read", ["\tv_mov_b32 v0, v1", "\tv_mov_b32 v3x, v1"], None),        # the destination
            ("ps_read", ["\tv_mov_b32 v0, v1", "\tv_add_u32_e32 v2, v1, v3x"], None),  # a source
            ("cs_read", ["\tbuffer_load_dword v5, v3x, s[8:11], 0 offen"], fssm()),  # an address
        )
        for name, lines, header in cases:
            with self.assertRaises(rdna2spirv.Unsupported) as cm:
                self.translate(name, lines, header)
            self.assertIn("operand not understood", str(cm.exception))
            self.assertIn(UNREADABLE, str(cm.exception))

    def test_a_modifier_the_translator_cannot_read_is_refused(self):
        """A modifier whose value is not a bit: the listing is refused, not failed on."""
        for mod in ("op_sel:[0,v3x,0]", "op_sel_hi:[0,v3x,0]"):
            with self.assertRaises(rdna2spirv.Unsupported) as cm:
                self.translate("cs_read", ["\tv_pk_mul_lo_u16 v30, v3, s8 " + mod], fssm())
            self.assertIn("modifier", str(cm.exception))

    def test_a_modifier_that_is_not_one_is_refused(self):
        """A modifier with no closing bracket is not a modifier the parser strips: the operand is unreadable."""
        with self.assertRaises(rdna2spirv.Unsupported) as cm:
            self.translate("cs_read", ["\tv_pk_mul_lo_u16 v30, v3, s8 op_sel:[0,1"], fssm())
        self.assertIn("operand not understood", str(cm.exception))

    def test_a_sweep_over_the_fixtures_refuses_one_unreadable_operand_each(self):
        """One operand of one instruction of every fixture, replaced by text the parser cannot read.

        The listing keeps its shape (the same instructions, the same number of operands); only the operand
        is unreadable. The translator must refuse the listing, every time."""
        rnd = random.Random(SEED)
        seeds = []
        for name in sorted(os.listdir(support.FIXTURE_DIR)):
            if not name.endswith(".s"):
                continue
            with open(os.path.join(support.FIXTURE_DIR, name), "rb") as f:
                data = f.read()
            stem = name[:-2]
            header = None
            if stem.startswith(("cs_", "ms_")):
                header = fssm(wave64=("wave64" in stem or "w64x" in stem))
            seeds.append((stem, data, header))
        self.assertTrue(seeds, "the fixtures are the seeds; there are none")

        refused = 0
        for stem, data, header in seeds:
            lines = data.decode("utf-8", "replace").splitlines()
            # the instructions with at least one operand (the parser's own split says so)
            with_operands = [i for i, ln in enumerate(lines)
                             if ln.startswith("\t") and replace_operand(ln, 0, UNREADABLE) is not None]
            if not with_operands:
                continue
            index = with_operands[rnd.randrange(len(with_operands))]
            line = lines[index]
            mutant = "\n".join(lines[:index] + [replace_operand(line, 0, UNREADABLE)] + lines[index + 1:])
            with self.assertRaises(rdna2spirv.Unsupported) as cm:
                support.translate_listing(stem, mutant.encode("utf-8"), fssm=header)
            self.assertIn("operand not understood", str(cm.exception))
            refused += 1
        self.assertEqual(refused, len(seeds), "every fixture was refused")


if __name__ == "__main__":
    unittest.main()

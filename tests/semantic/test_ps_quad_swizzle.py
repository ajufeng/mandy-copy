"""FIX 9b-3: PS quad-local ds_swizzle_b32 uses SPIR-V quad ops to preserve helper lanes.

On AMD RADV, OpGroupNonUniformBallot and OpGroupNonUniformShuffle exclude fragment helper
invocations, causing quad-local ds_swizzle_b32 (used for 2x2 quad derivatives in 6,141/12,101
corpus pixel shaders) to read 0 from helper neighbors. Lowering quad-local ds_swizzle_b32 in PS
via OpGroupNonUniformQuadBroadcast / OpGroupNonUniformQuadSwap (GroupNonUniformQuad capability)
includes helper invocations per the Vulkan/SPIR-V specification while still returning 0 for
lanes masked off in EXEC.

All listings are hand-written; no game data.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import support  # noqa: E402
import spirv_mini_interp as si  # noqa: E402

VSHARP = [0, 0, 0x1000, 0x31016FAC]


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


def _ps_swizzle_program(swizzle_mod, disable_mask=None):
    # Each lane computes unique value = 0x100 + lane (using v_mbcnt_lo_u32_b32).
    # Optional disable_mask turns off selected lanes in EXEC before ds_swizzle_b32.
    lines = [
        "v_mbcnt_lo_u32_b32 v0, -1, 0",
        "v_add_nc_u32_e32 v1, 0x100, v0",
        "v_mov_b32_e32 v2, 0xdeadbeef",
    ]
    if disable_mask is not None:
        lines.append(f"s_mov_b32 exec_lo, {disable_mask:#x}")
    lines += [
        f"ds_swizzle_b32 v2, v1 offset:{swizzle_mod}",
        "s_mov_b32 exec_lo, -1",
        "v_lshlrev_b32_e32 v3, 2, v0",
        "buffer_store_dword v2, v3, s[0:3], 0 offen",
        "exp mrt0 v2, v2, v2, v2 done vm",
        "s_endpgm",
    ]
    return lines


def _run_ps(spv, lanes=8, helpers=()):
    mem = si.run_workgroup(
        spv, lanes, 32,
        inputs_for=lambda i: {"%wg_id": (0, 0, 0), "%local_id": (i, 0, 0), "%sg_lane": i},
        push_constants=VSHARP + [0] * 28, memory={}, helpers=helpers,
    )
    return [mem.get(4 * i) for i in range(lanes)]


class PsQuadSwizzleTests(unittest.TestCase):
    def test_all_quad_local_patterns_preserve_helper_lanes(self):
        # Every corpus PS pattern plus uniform swaps, general permute, SWAP, REVERSE, BROADCAST, BITMASK_PERM.
        # Mark lanes 1, 2, 3 (in quad 0) and 4, 6 (in quad 1) as helper invocations: all 4 lanes in every quad
        # must still see their helper neighbors' active values (0x100 + src_lane)!
        cases = [
            ("swizzle(QUAD_PERM,0,0,0,0)", (0, 0, 0, 0), "OpGroupNonUniformQuadBroadcast"),
            ("swizzle(QUAD_PERM,1,1,1,1)", (1, 1, 1, 1), "OpGroupNonUniformQuadBroadcast"),
            ("swizzle(QUAD_PERM,2,2,2,2)", (2, 2, 2, 2), "OpGroupNonUniformQuadBroadcast"),
            ("swizzle(QUAD_PERM,3,3,3,3)", (3, 3, 3, 3), "OpGroupNonUniformQuadBroadcast"),
            ("swizzle(QUAD_PERM,0,1,0,1)", (0, 1, 0, 1), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,2,3,2,3)", (2, 3, 2, 3), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,0,0,2,2)", (0, 0, 2, 2), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,1,1,3,3)", (1, 1, 3, 3), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,1,0,3,2)", (1, 0, 3, 2), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,2,3,0,1)", (2, 3, 0, 1), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,3,2,1,0)", (3, 2, 1, 0), "OpGroupNonUniformQuadSwap"),
            ("swizzle(QUAD_PERM,1,2,3,0)", (1, 2, 3, 0), "OpGroupNonUniformQuadBroadcast"),
            ("swizzle(QUAD_PERM,0,1,2,3)", (0, 1, 2, 3), None),
            ("swizzle(SWAP,1)", (1, 0, 3, 2), "OpGroupNonUniformQuadSwap"),
            ("swizzle(SWAP,2)", (2, 3, 0, 1), "OpGroupNonUniformQuadSwap"),
            ("swizzle(REVERSE,2)", (1, 0, 3, 2), "OpGroupNonUniformQuadSwap"),
            ("swizzle(REVERSE,4)", (3, 2, 1, 0), "OpGroupNonUniformQuadSwap"),
            ("swizzle(BROADCAST,4,2)", (2, 2, 2, 2), "OpGroupNonUniformQuadBroadcast"),
            ("swizzle(BROADCAST,2,1)", (1, 1, 3, 3), "OpGroupNonUniformQuadSwap"),
            ('swizzle(BITMASK_PERM,"ppppi")', (1, 0, 3, 2), "OpGroupNonUniformQuadSwap"),
            ('swizzle(BITMASK_PERM,"ppp10")', (2, 2, 2, 2), "OpGroupNonUniformQuadBroadcast"),
        ]
        helpers = (1, 2, 3, 4, 6)
        for mod, qmap, expect_op in cases:
            with self.subTest(mod=mod):
                spv = support.translate_lines("ps_qswiz", _ps_swizzle_program(mod))
                self.assertIn("OpCapability GroupNonUniformQuad", spv)
                self.assertNotIn("OpGroupNonUniformShuffle", spv)
                if expect_op is not None:
                    self.assertIn(expect_op, spv)
                _validate_if_available(self, spv)
                got = _run_ps(spv, lanes=8, helpers=helpers)
                expected = [0x100 + ((i & ~3) | qmap[i & 3]) for i in range(8)]
                self.assertEqual(got, expected)

    def test_inactive_exec_lane_still_reads_zero_and_keeps_dst(self):
        # Disable lane 1 and lane 5 in EXEC (bitmask 0xDD). Lane 0 reads lane 1 (disabled -> 0),
        # lane 1 keeps old v2 (0xdeadbeef), lane 2 reads helper lane 3 (active -> 0x103).
        spv = support.translate_lines("ps_qswiz_exec", _ps_swizzle_program("swizzle(QUAD_PERM,1,1,3,3)", disable_mask=0xDD))
        _validate_if_available(self, spv)
        got = _run_ps(spv, lanes=8, helpers=(3, 7))
        self.assertEqual(got, [0, 0xDEADBEEF, 0x103, 0x103, 0, 0xDEADBEEF, 0x107, 0x107])

    def test_non_quad_swizzle_falls_back_to_subgroup_shuffle(self):
        # Cross-quad SWAP,8 cannot use quad ops; it must still use OpGroupNonUniformShuffle.
        spv = support.translate_lines("ps_swiz_cross", _ps_swizzle_program("swizzle(SWAP,8)"))
        self.assertIn("OpGroupNonUniformShuffle", spv)
        self.assertNotIn("OpGroupNonUniformQuadSwap", spv)
        self.assertNotIn("OpGroupNonUniformQuadBroadcast", spv)
        _validate_if_available(self, spv)


if __name__ == "__main__":
    unittest.main()

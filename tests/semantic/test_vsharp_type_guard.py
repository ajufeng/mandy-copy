"""Semantic regression tests for the GFX10.3 SQ_RSRC_BUF.TYPE == 0 (w[3][31:30] == 0) V# guard.

On AMD GFX10/RDNA2, word3[31:30] of a buffer resource descriptor (V#) is SQ_RSRC_BUF.TYPE and must
be 0 (`uint32(w[3]) < 0x40000000`). A non-zero TYPE identifies a non-buffer descriptor (for example,
an image T# with TYPE 8..15 -> word3[31:30] in {2, 3}, such as 0x90000fac). When a shader issues
s_buffer_load*, buffer_load*, buffer_store*, buffer_atomic*, or tbuffer_* against a descriptor slot
holding a non-buffer descriptor (TYPE != 0), the access must be treated as out of bounds with zero
memory dereference (loads return 0; stores and atomics leave memory untouched).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TOOLS_DIR = os.environ.get("LEONIDA_TOOLS_DIR") or os.path.join(ROOT, "tools")

sys.dont_write_bytecode = True
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import rdna2spirv  # noqa: E402
import support  # noqa: E402
import test_value_semantics as tv  # noqa: E402

OUT = 0x2000
OUT_V = 0x31016FAC  # RAW output V#, OOB_SELECT 3, TYPE 0
TARGET = 0x4000
SENTINEL = 0x5A5A5A5A
SEED = 0x12345678

# 10 user SGPRs: s[0:3] output V#, s[4:7] test V#/T#, s8 dynamic byte offset, s9 spare.
CS_10_USER_FSSM = tv._fssm(10 << 1, (64, 1, 1))

NON_BUFFER_W3 = (
    0x40000000,  # TYPE=1, OOB_SELECT=0
    0x70014FAC,  # TYPE=1, OOB_SELECT=3
    0x80000000,  # TYPE=2 (1D T#), OOB_SELECT=0
    0x90000FAC,  # TYPE=2 (2D T#), OOB_SELECT=1
    0xA0014FAC,  # TYPE=2 (3D T#), OOB_SELECT=2 (DISABLED)
    0xB0014FAC,  # TYPE=2 (CUBE T#), OOB_SELECT=3
    0xC0000000,  # TYPE=3 (1D_ARRAY T#), OOB_SELECT=0
    0xF0014FAC,  # TYPE=3 (2D_MSAA_ARRAY T#), OOB_SELECT=3
)

VALID_BUFFER_W3 = (
    0x00014FAC,  # TYPE=0, OOB_SELECT=0 (structured with offset)
    0x10014FAC,  # TYPE=0, OOB_SELECT=1 (structured)
    0x20014FAC,  # TYPE=0, OOB_SELECT=2 (disabled)
    0x31014FAC,  # TYPE=0, OOB_SELECT=3 (raw)
    0x3FFFFFFF,  # max valid TYPE=0 word3 (OOB_SELECT=3)
)

SPIRV_AS = shutil.which("spirv-as")
SPIRV_VAL = shutil.which("spirv-val")


def validate_spirv(spvasm: str, envs=("vulkan1.2", "vulkan1.3")) -> None:
    if not SPIRV_AS or not SPIRV_VAL:
        return
    with tempfile.TemporaryDirectory() as tmp:
        asm_path = os.path.join(tmp, "test.spvasm")
        spv_path = os.path.join(tmp, "test.spv")
        with open(asm_path, "w", encoding="utf-8") as f:
            f.write(spvasm)
        for env in envs:
            r = subprocess.run([SPIRV_AS, "--target-env", env, asm_path, "-o", spv_path],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise AssertionError(f"spirv-as ({env}) failed:\n{r.stderr}")
            v = subprocess.run([SPIRV_VAL, "--target-env", env, spv_path],
                               capture_output=True, text=True)
            if v.returncode != 0:
                raise AssertionError(f"spirv-val ({env}) failed:\n{v.stderr}")


def find_type_guard_const(spvasm: str) -> str | None:
    m = re.search(r"(%\S+)\s*=\s*OpConstant\s+%uint\s+1073741824\b", spvasm)
    return m.group(1) if m else None


# Comprehensive program exercising s_buffer_load*, buffer_load*, buffer_store*, buffer_atomic*, tbuffer_*
# against a runtime descriptor in s[4:7].
RUNTIME_DESC_PROGRAM = [
    "v_cmpx_eq_u32_e32 0, v0",
    "v_mov_b32 v1, 0",
    f"v_mov_b32 v2, {SEED:#x}",
    f"v_mov_b32 v3, {SEED:#x}",
    f"v_mov_b32 v4, {SEED:#x}",
    f"v_mov_b32 v5, {SEED:#x}",
    f"v_mov_b32 v6, {SEED:#x}",
    f"v_mov_b32 v7, {SEED:#x}",
    f"v_mov_b32 v8, {SEED:#x}",
    f"v_mov_b32 v9, {SEED:#x}",
    f"v_mov_b32 v10, {SEED:#x}",
    "v_mov_b32 v11, 0xdeadbeef",
    "v_mov_b32 v12, 7",
    "v_mov_b32 v13, 0x3f800000",  # 1.0f for fmin
    "v_mov_b32 v14, 0x11111111",
    "v_mov_b32 v15, 0x22222222",
    # s_buffer_load*: constant offset 0, dynamic offset s8, coherent glc, wide x4/x8
    "s_buffer_load_dword s16, s[4:7], 0x0",
    "s_buffer_load_dword s17, s[4:7], s8",
    "s_buffer_load_dwordx4 s[20:23], s[4:7], 0x0",
    "s_buffer_load_dwordx4 s[24:27], s[4:7], s8",
    "s_buffer_load_dwordx4 s[28:31], s[4:7], s8 glc",
    "s_waitcnt lgkmcnt(0)",
    # buffer_load*: raw, sub-dword, d16, tbuffer_load_format
    "buffer_load_dword v2, v1, s[4:7], 0 offen",
    "buffer_load_dwordx2 v[3:4], v1, s[4:7], 0 offen",
    "buffer_load_ubyte v5, v1, s[4:7], 0 offen",
    "buffer_load_ushort v6, v1, s[4:7], 0 offen",
    "buffer_load_ubyte_d16 v7, v1, s[4:7], 0 offen",
    "tbuffer_load_format_x v8, v1, s[4:7], 0 format:[BUF_FMT_32_UINT] offen",
    "s_waitcnt vmcnt(0)",
    # Stores and atomics (must be dropped when TYPE != 0)
    "buffer_store_dword v11, v1, s[4:7], 0 offen",
    "buffer_store_dwordx2 v[14:15], v1, s[4:7], 0 offen offset:8",
    "buffer_store_byte v11, v1, s[4:7], 0 offen offset:16",
    "tbuffer_store_format_x v11, v1, s[4:7], 0 format:[BUF_FMT_32_UINT] offen offset:20",
    "buffer_atomic_add v12, v1, s[4:7], 0 offen glc",
    "buffer_atomic_fmin v13, v1, s[4:7], 0 offen offset:4 glc",
    "buffer_atomic_or_x2 v[14:15], v1, s[4:7], 0 offen offset:8 glc",
    "s_waitcnt vmcnt(0)",
    # Write scalar and vector results to OUT[0..21]
    "v_mov_b32 v20, s16",
    "v_mov_b32 v21, s17",
    "v_mov_b32 v22, s20",
    "v_mov_b32 v23, s21",
    "v_mov_b32 v24, s22",
    "v_mov_b32 v25, s23",
    "v_mov_b32 v26, s24",
    "v_mov_b32 v27, s25",
    "v_mov_b32 v28, s26",
    "v_mov_b32 v29, s27",
    "v_mov_b32 v30, s28",
    "v_mov_b32 v31, s29",
    "v_mov_b32 v32, s30",
    "v_mov_b32 v33, s31",
    "buffer_store_dwordx4 v[20:23], off, s[0:3], 0 offset:0",
    "buffer_store_dwordx4 v[24:27], off, s[0:3], 0 offset:16",
    "buffer_store_dwordx4 v[28:31], off, s[0:3], 0 offset:32",
    "buffer_store_dwordx2 v[32:33], off, s[0:3], 0 offset:48",
    "buffer_store_dwordx4 v[2:5], off, s[0:3], 0 offset:56",
    "buffer_store_dwordx4 v[6:9], off, s[0:3], 0 offset:72",
    "buffer_store_dwordx4 v[12:15], off, s[0:3], 0 offset:88",
    "s_endpgm",
]


class VsharpTypeGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime_spv = support.translate_lines("cs_vsharp_type_guard", RUNTIME_DESC_PROGRAM, fssm=CS_10_USER_FSSM)

    def test_runtime_descriptor_emits_type_guard_and_validates(self):
        c4 = find_type_guard_const(self.runtime_spv)
        self.assertIsNotNone(c4, "expected OpConstant %uint 1073741824 (0x40000000)")
        guards = re.findall(rf"OpULessThan\s+%bool\s+%\S+\s+{re.escape(c4)}\b", self.runtime_spv)
        # 5 s_buffer_load + 6 buffer/tbuffer loads + 4 buffer/tbuffer stores + 3 buffer_atomic = 18 V# ops
        # (s[0:3] output stores also have runtime w3 so they emit the guard too)
        self.assertGreaterEqual(len(guards), 18)
        validate_spirv(self.runtime_spv)

    def test_non_buffer_w3_returns_zero_and_never_reads_or_writes_memory(self):
        """Every w[3][31:30] != 0 pattern (with stride==0 or stride!=0) causes zero dereference."""
        for w3 in NON_BUFFER_W3:
            for w1 in (0, 16 << 16):  # stride = 0 (raw) and stride = 16 (structured)
                with self.subTest(w3=hex(w3), stride=w1 >> 16):
                    target_mem = {TARGET + 4 * i: SENTINEL + i for i in range(16)}
                    mem = tv.ReadLog(dict(target_mem))
                    support.run_fragment(
                        self.runtime_spv,
                        inputs={"%wg_id": (0, 0, 0), "%local_id": (0, 0, 0)},
                        push_constants=[OUT, 0, 0x100, OUT_V, TARGET, w1, 0x100, w3, 0, 0] + [0] * 22,
                        memory=mem,
                    )
                    # Zero reads from memory — TARGET must never be dereferenced.
                    self.assertEqual(mem.reads, [])
                    # All 14 scalar load outputs (s16, s17, s20..s31) must be 0.
                    self.assertEqual([dict.get(mem, OUT + 4 * i) for i in range(14)], [0] * 14)
                    # Vector loads: v2..v6 and v8 must be 0; v7 (d16) clears low 16 bits and keeps high 16 bits of SEED.
                    self.assertEqual([dict.get(mem, OUT + 56 + 4 * i) for i in range(5)], [0] * 5)
                    self.assertEqual(dict.get(mem, OUT + 76), SEED & 0xFFFF0000)
                    self.assertEqual(dict.get(mem, OUT + 80), 0)
                    # Atomics with glc (v12, v13, v14, v15) all return 0 when OOB.
                    self.assertEqual([dict.get(mem, OUT + 88 + 4 * i) for i in range(4)], [0] * 4)
                    # TARGET memory is completely untouched (all stores and atomics dropped).
                    self.assertEqual({a: v for a, v in mem.items() if a >= TARGET}, target_mem)

    def test_valid_buffer_w3_still_reads_and_writes(self):
        """Valid V#s with w[3][31:30] == 0 (including 0x31014fac) continue to work normally."""
        prog = [
            "v_cmpx_eq_u32_e32 0, v0",
            "v_mov_b32 v1, 0",
            "v_mov_b32 v2, 0",
            "v_mov_b32 v3, 5",
            "v_mov_b32 v4, 0xCAFEBABE",
            "s_buffer_load_dword s16, s[4:7], 0x0",
            "s_buffer_load_dwordx4 s[20:23], s[4:7], 0x0",
            "s_waitcnt lgkmcnt(0)",
            "buffer_load_dword v2, v1, s[4:7], 0 offen",
            "buffer_atomic_add v3, v1, s[4:7], 0 offen offset:4 glc",
            "buffer_store_dword v4, v1, s[4:7], 0 offen offset:8",
            "s_waitcnt vmcnt(0)",
            "v_mov_b32 v10, s16",
            "v_mov_b32 v11, s20",
            "v_mov_b32 v12, s21",
            "v_mov_b32 v13, s22",
            "v_mov_b32 v14, s23",
            "buffer_store_dwordx4 v[10:13], off, s[0:3], 0 offset:0",
            "buffer_store_dword v14, off, s[0:3], 0 offset:16",
            "buffer_store_dword v2, off, s[0:3], 0 offset:20",
            "buffer_store_dword v3, off, s[0:3], 0 offset:24",
            "s_endpgm",
        ]
        spv = support.translate_lines("cs_vsharp_valid_buf", prog, fssm=CS_10_USER_FSSM)
        validate_spirv(spv)
        for w3 in VALID_BUFFER_W3:
            # OOB_SELECT 0 (mode 0) checks off + end <= stride, so pass stride = 16 for mode 0.
            w1 = (16 << 16) if ((w3 >> 28) & 3) == 0 else 0
            with self.subTest(w3=hex(w3)):
                mem = {TARGET: 0x11223344, TARGET + 4: 100, TARGET + 8: 0x33445566, TARGET + 12: 0x44556677}
                support.run_fragment(
                    spv,
                    inputs={"%wg_id": (0, 0, 0), "%local_id": (0, 0, 0)},
                    push_constants=[OUT, 0, 0x100, OUT_V, TARGET, w1, 0x40, w3, 0, 0] + [0] * 22,
                    memory=mem,
                )
                self.assertEqual(mem[OUT + 0], 0x11223344)
                self.assertEqual([mem[OUT + 4 + 4 * i] for i in range(4)],
                                 [0x11223344, 100, 0x33445566, 0x44556677])
                self.assertEqual(mem[OUT + 20], 0x11223344)
                self.assertEqual(mem[OUT + 24], 100)       # old value returned by atomic_add glc
                self.assertEqual(mem[TARGET + 4], 105)     # atomic_add applied
                self.assertEqual(mem[TARGET + 8], 0xCAFEBABE)  # buffer_store applied

    def test_literal_w3_fast_paths_and_static_oob(self):
        """Literal valid w3 skips runtime OpULessThan; literal non-buffer w3 forces OOB with zero reads."""
        # 1. Literal valid w3 (< 0x40000000): no 0x40000000 guard needed for s[16:19].
        valid_lit_prog = [
            "s_mov_b32 s16, 0x4000",
            "s_mov_b32 s17, 0",
            "s_mov_b32 s18, 0x40",
            "s_mov_b32 s19, 0x31014fac",
            "s_buffer_load_dwordx4 s[20:23], s[16:19], 0x0",
            "buffer_load_dword v2, off, s[16:19], 0",
            "buffer_store_dword v2, off, s[16:19], 0 offset:4",
            "buffer_atomic_add v2, off, s[16:19], 0 offset:8 glc",
            "s_endpgm",
        ]
        spv_valid = support.translate_lines("cs_vsharp_lit_valid", valid_lit_prog, fssm=CS_10_USER_FSSM)
        self.assertIsNone(find_type_guard_const(spv_valid))
        validate_spirv(spv_valid)

        # 2. Literal non-buffer w3 (>= 0x40000000): forces lim = 0 / %false -> zero reads, zero stores, outputs 0.
        for bad_w3 in (0x40000000, 0x80000000, 0x90000FAC, 0xC0000000):
            with self.subTest(bad_w3=hex(bad_w3)):
                lit_bad_prog = [
                    "v_cmpx_eq_u32_e32 0, v0",
                    f"s_mov_b32 s16, {TARGET:#x}",
                    "s_mov_b32 s17, 0",
                    "s_mov_b32 s18, 0x100",
                    f"s_mov_b32 s19, {bad_w3:#x}",
                    "s_buffer_load_dword s20, s[16:19], 0x0",
                    "s_buffer_load_dwordx4 s[24:27], s[16:19], 0x0",
                    "s_buffer_load_dwordx4 s[28:31], s[16:19], s8",  # dynamic offset with literal bad w3
                    "s_waitcnt lgkmcnt(0)",
                    f"v_mov_b32 v2, {SEED:#x}",
                    "v_mov_b32 v3, 0xdeadbeef",
                    "v_mov_b32 v4, 9",
                    "buffer_load_dword v2, off, s[16:19], 0",
                    "buffer_store_dword v3, off, s[16:19], 0",
                    "buffer_atomic_add v4, off, s[16:19], 0 glc",
                    "s_waitcnt vmcnt(0)",
                    "v_mov_b32 v10, s20",
                    "v_mov_b32 v11, s24",
                    "v_mov_b32 v12, s25",
                    "v_mov_b32 v13, s26",
                    "v_mov_b32 v14, s27",
                    "v_mov_b32 v15, s28",
                    "v_mov_b32 v16, s29",
                    "v_mov_b32 v17, s30",
                    "v_mov_b32 v18, s31",
                    "buffer_store_dwordx4 v[10:13], off, s[0:3], 0 offset:0",
                    "buffer_store_dwordx4 v[14:17], off, s[0:3], 0 offset:16",
                    "buffer_store_dword v18, off, s[0:3], 0 offset:32",
                    "buffer_store_dword v2, off, s[0:3], 0 offset:36",
                    "buffer_store_dword v4, off, s[0:3], 0 offset:40",
                    "s_endpgm",
                ]
                spv_bad = support.translate_lines("cs_vsharp_lit_bad", lit_bad_prog, fssm=CS_10_USER_FSSM)
                validate_spirv(spv_bad)
                target_mem = {TARGET + 4 * i: SENTINEL + i for i in range(8)}
                mem = tv.ReadLog(dict(target_mem))
                support.run_fragment(
                    spv_bad,
                    inputs={"%wg_id": (0, 0, 0), "%local_id": (0, 0, 0)},
                    push_constants=[OUT, 0, 0x100, OUT_V, 0, 0, 0, 0, 0, 0] + [0] * 22,
                    memory=mem,
                )
                self.assertEqual(mem.reads, [])
                self.assertEqual([dict.get(mem, OUT + 4 * i) for i in range(11)], [0] * 11)
                self.assertEqual({a: v for a, v in mem.items() if a >= TARGET}, target_mem)

    def test_sbuf_literal_w1_w2_with_runtime_w3_still_guards(self):
        """Regression: literal stride/num_records with runtime w3 must NOT bypass the runtime TYPE guard."""
        prog = [
            "v_cmpx_eq_u32_e32 0, v0",
            f"s_mov_b32 s16, {TARGET:#x}",
            "s_mov_b32 s17, 0",
            "s_mov_b32 s18, 0x100",
            "s_mov_b32 s19, s7",  # runtime w3 from user SGPR s7
            "s_buffer_load_dwordx4 s[20:23], s[16:19], 0x0",
            "s_waitcnt lgkmcnt(0)",
            "v_mov_b32 v10, s20",
            "v_mov_b32 v11, s21",
            "v_mov_b32 v12, s22",
            "v_mov_b32 v13, s23",
            "buffer_store_dwordx4 v[10:13], off, s[0:3], 0 offset:0",
            "s_endpgm",
        ]
        spv = support.translate_lines("cs_vsharp_mixed_lit", prog, fssm=CS_10_USER_FSSM)
        self.assertIsNotNone(find_type_guard_const(spv))
        validate_spirv(spv)
        target_mem = {TARGET + 4 * i: SENTINEL + i for i in range(4)}
        mem = tv.ReadLog(dict(target_mem))
        support.run_fragment(
            spv,
            inputs={"%wg_id": (0, 0, 0), "%local_id": (0, 0, 0)},
            push_constants=[OUT, 0, 0x100, OUT_V, 0, 0, 0, 0x90000FAC, 0, 0] + [0] * 22,
            memory=mem,
        )
        self.assertEqual(mem.reads, [])
        self.assertEqual([dict.get(mem, OUT + 4 * i) for i in range(4)], [0] * 4)

    def test_sbuf_dwordx8_x16_and_address_guard_validate(self):
        """Wide s_buffer_load_dwordx8/x16 (with and without --address-guard) gate on TYPE == 0 and validate."""
        prog = [
            "v_cmpx_eq_u32_e32 0, v0",
            "s_buffer_load_dwordx8 s[16:23], s[4:7], 0x0",
            "s_buffer_load_dwordx16 s[32:47], s[4:7], s8",
            "s_waitcnt lgkmcnt(0)",
            "v_mov_b32 v10, s16",
            "v_mov_b32 v11, s23",
            "v_mov_b32 v12, s32",
            "v_mov_b32 v13, s47",
            "buffer_store_dwordx4 v[10:13], off, s[0:3], 0 offset:0",
            "s_endpgm",
        ]
        spv = support.translate_lines("cs_vsharp_wide_sbuf", prog, fssm=CS_10_USER_FSSM)
        validate_spirv(spv)
        target_mem = {TARGET + 4 * i: SENTINEL + i for i in range(16)}
        mem = tv.ReadLog(dict(target_mem))
        support.run_fragment(
            spv,
            inputs={"%wg_id": (0, 0, 0), "%local_id": (0, 0, 0)},
            push_constants=[OUT, 0, 0x100, OUT_V, TARGET, 0, 0x100, 0x90000FAC, 0, 0] + [0] * 22,
            memory=mem,
        )
        self.assertEqual(mem.reads, [])
        self.assertEqual([dict.get(mem, OUT + 4 * i) for i in range(4)], [0] * 4)

        saved = rdna2spirv.ADDRESS_GUARD
        rdna2spirv.ADDRESS_GUARD = True
        try:
            spv_guarded = support.translate_lines("cs_vsharp_wide_sbuf_gd", prog, fssm=CS_10_USER_FSSM)
        finally:
            rdna2spirv.ADDRESS_GUARD = saved
        validate_spirv(spv_guarded)

    def test_mubuf_format_and_swizzled_non_buffer_w3(self):
        """MUBUF buffer_load_format_xyzw, buffer_store_format_xyzw, and swizzled buffer_load_dword gate on TYPE == 0."""
        prog = [
            "v_cmpx_eq_u32_e32 0, v0",
            "v_mov_b32 v1, 0",
            f"v_mov_b32 v2, {SEED:#x}",
            f"v_mov_b32 v3, {SEED:#x}",
            f"v_mov_b32 v4, {SEED:#x}",
            f"v_mov_b32 v5, {SEED:#x}",
            f"v_mov_b32 v6, {SEED:#x}",
            "v_mov_b32 v7, 0xdeadbeef",
            "v_mov_b32 v8, 0xdeadbeef",
            "v_mov_b32 v9, 0xdeadbeef",
            "v_mov_b32 v10, 0xdeadbeef",
            "buffer_load_format_xyzw v[2:5], v1, s[4:7], 0 idxen",
            "buffer_store_format_xyzw v[7:10], v1, s[4:7], 0 idxen",
            "buffer_load_dword v6, v1, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "buffer_store_dwordx4 v[2:5], off, s[0:3], 0 offset:0",
            "buffer_store_dword v6, off, s[0:3], 0 offset:16",
            "s_endpgm",
        ]
        spv = support.translate_lines("cs_vsharp_fmt_swz", prog, fssm=CS_10_USER_FSSM)
        validate_spirv(spv)
        # w1 sets SWIZZLE_ENABLE (bit 31) and stride=16; w3 sets TYPE=2, ADD_TID_ENABLE (bit 23), FORMAT=75, DST_SEL=0xfac
        swz_w1 = (1 << 31) | (16 << 16)
        for bad_w3 in (0x9084BFAC, 0xA084BFAC, 0xC084BFAC):
            with self.subTest(w3=hex(bad_w3)):
                target_mem = {TARGET + 4 * i: SENTINEL + i for i in range(8)}
                mem = tv.ReadLog(dict(target_mem))
                support.run_fragment(
                    spv,
                    inputs={"%wg_id": (0, 0, 0), "%local_id": (0, 0, 0)},
                    push_constants=[OUT, 0, 0x100, OUT_V, TARGET, swz_w1, 0x100, bad_w3, 0, 0] + [0] * 22,
                    memory=mem,
                )
                self.assertEqual(mem.reads, [])
                self.assertEqual([dict.get(mem, OUT + 4 * i) for i in range(5)], [0] * 5)
                self.assertEqual({a: v for a, v in mem.items() if a >= TARGET}, target_mem)


if __name__ == "__main__":
    unittest.main()

"""Intra-workgroup s_barrier memory coherency under VulkanMemoryModel.

Under GLSL450, `OpControlBarrier 2 2 0x948` (UniformMemory | WorkgroupMemory | ImageMemory | AcquireRelease)
only orders Coherent memory, so RADV/ACO on Navi31 omits per-CU GL0 vector cache invalidation across
`s_barrier`. Even under VulkanMemoryModel, plain PSB `OpLoad`/`OpStore` without `NonPrivatePointer`
and plain `OpImageRead`/`OpImageWrite` without `NonPrivateTexel` are invocation-private and remain
unordered across CUs.

This test verifies:
  1. `s_barrier` + PSB write + PSB read (no glc/dlc) promotes to VulkanMemoryModel, adds
     `NonPrivatePointer` to every PSB OpLoad/OpStore (including `%sbuf_slow_*` helpers), upgrades
     `OpControlBarrier` to `0x6948`, leaves non-PSB ops untouched, and does NOT set `reads_glc_buffer`.
  2. Atomic-RMW PSB write (`R16_UINT` `buffer_store_format_x`) + `s_barrier` + plain PSB load
     (`buffer_load_format_x`) promotes to VulkanMemoryModel + `NonPrivatePointer` + `0x6948`.
  3. Already-VMM shaders (due to an unrelated `glc` op) with `s_barrier` + plain PSB load/store
     also add `NonPrivatePointer` to plain PSB ops without double-decorating `glc` ops.
  4. `s_barrier` + storage image write + storage image read promotes to VulkanMemoryModel, adds
     `NonPrivateTexel` to `OpImageRead`/`OpImageWrite`, omits `Coherent`, and emits `0x6948`.
  5. Mixing `coherent_images` (`glc` image_load/store) with `bar_psb_coh`/`bar_img_coh` omits the
     banned `Coherent` decoration and uses `MakeTexelVisible/Available|NonPrivateTexel` without
     double-decorating `NonPrivateTexel`.
  6. `s_barrier` WITHOUT both memory reads and writes (LDS-only, PSB read-only, PSB write-only,
     image write-only) stays on `GLSL450` with `0x948` and zero VMM overhead.
  7. `bar_rounds` (divergent `s_barrier`) and `--wave64-emulate` with PSB write + read upgrade
     ALL `OpControlBarrier` instructions to `0x6948` and validate cleanly under `spirv-val`.
  8. Unit tests for `_add_non_private_psb` and `_add_non_private_texel` edge cases (non-4 alignments,
     existing image operand masks, non-PSB pointers).
"""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import support
import rdna2spirv
import spirv_asm

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def _cs_fssm(sx=128, sy=1, sz=1):
    fssm = bytearray(0x148)
    struct.pack_into("<4I", fssm, 0x138, 0x8088, sx, sy, sz)
    return bytes(fssm)


def _load_fixture_lines(filename):
    path = os.path.join(FIXTURES, filename)
    lines = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            s = raw.split(";", 1)[0].strip()
            if s:
                lines.append(s)
    return lines


def _validate(testcase, asm, label):
    if not shutil.which("spirv-val"):
        return
    with tempfile.TemporaryDirectory() as tmp:
        for env in ("vulkan1.2", "vulkan1.3"):
            spv = os.path.join(tmp, f"{label}_{env}.spv")
            with open(spv, "wb") as f:
                f.write(spirv_asm.assemble(asm, target_env=env))
            res = subprocess.run(["spirv-val", "--target-env", env, spv], capture_output=True, text=True)
            testcase.assertEqual(res.returncode, 0, f"{label} ({env}) spirv-val failed:\n{res.stderr}\n{res.stdout}")


def _psb_pointers_in_asm(asm):
    ptr_types = set(re.findall(r"(?m)^\s*(%[\w.]+) = OpTypePointer PhysicalStorageBuffer ", asm))
    return {r for r, t in re.findall(r"(?m)^\s*(%[\w.]+) = Op\w+ (%[\w.]+)", asm) if t in ptr_types}


def _check_all_psb_ops_non_private(testcase, asm):
    psb_ptrs = _psb_pointers_in_asm(asm)
    testcase.assertTrue(psb_ptrs, "expected at least one PSB pointer in module")
    psb_ops = 0
    for line in asm.splitlines():
        s = line.strip()
        if " = OpLoad " in s:
            parts = s.split()
            if parts[4] in psb_ptrs:
                psb_ops += 1
                testcase.assertGreaterEqual(len(parts), 6, f"PSB OpLoad missing memory operand: {s}")
                testcase.assertIn("NonPrivatePointer", parts[5].split("|"), f"PSB OpLoad missing NonPrivatePointer: {s}")
                testcase.assertEqual(parts[5].split("|").count("NonPrivatePointer"), 1, f"duplicate NonPrivatePointer: {s}")
            else:
                testcase.assertNotIn("NonPrivatePointer", s, f"non-PSB OpLoad got NonPrivatePointer: {s}")
        elif s.startswith("OpStore "):
            parts = s.split()
            if parts[1] in psb_ptrs:
                psb_ops += 1
                testcase.assertGreaterEqual(len(parts), 4, f"PSB OpStore missing memory operand: {s}")
                testcase.assertIn("NonPrivatePointer", parts[3].split("|"), f"PSB OpStore missing NonPrivatePointer: {s}")
                testcase.assertEqual(parts[3].split("|").count("NonPrivatePointer"), 1, f"duplicate NonPrivatePointer: {s}")
            else:
                testcase.assertNotIn("NonPrivatePointer", s, f"non-PSB OpStore got NonPrivatePointer: {s}")
    testcase.assertGreater(psb_ops, 0, "expected at least one PSB OpLoad/OpStore")


def _check_all_barriers_vmm(testcase, asm):
    c948_ids = set(re.findall(r"(?m)^\s*(%[\w.]+) = OpConstant %uint 2376\b", asm))
    c6948_ids = set(re.findall(r"(?m)^\s*(%[\w.]+) = OpConstant %uint 26952\b", asm))
    bars = [l.strip() for l in asm.splitlines() if l.strip().startswith("OpControlBarrier ")]
    testcase.assertTrue(bars, "expected at least one OpControlBarrier")
    for b in bars:
        sem = b.split()[3]
        testcase.assertNotIn(sem, c948_ids, f"non-VMM 0x948 barrier left in VMM module: {b}")
        testcase.assertIn(sem, c6948_ids, f"expected 0x6948 barrier semantics: {b}")


class BarrierVmmCoherencyTests(unittest.TestCase):
    def test_psb_write_read_across_barrier_promotes_to_vmm(self):
        lines = _load_fixture_lines("cs_barrier_psb_coherency.asm")
        asm = support.translate_lines("cs_bar_psb_coh", lines, fssm=_cs_fssm(128))
        meta = rdna2spirv.shader_meta(rdna2spirv.translate.last_gen, asm)
        self.assertIn("OpCapability VulkanMemoryModel", asm)
        self.assertIn("OpCapability VulkanMemoryModelDeviceScope", asm)
        self.assertIn('OpExtension "SPV_KHR_vulkan_memory_model"', asm)
        self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm)
        self.assertNotIn("reads_glc_buffer", meta)
        self.assertIn("%sbuf_slow_", asm)
        _check_all_psb_ops_non_private(self, asm)
        _check_all_barriers_vmm(self, asm)
        _validate(self, asm, "cs_bar_psb_coh")

    def test_r16_atomic_write_and_plain_load_across_barrier(self):
        # R16_UINT atomic-RMW pattern: buffer_store_format_x (OpAtomicAnd/OpAtomicOr) +
        # s_barrier + plain buffer_load_format_x (OpLoad Aligned 4), zero glc/dlc.
        # V# word3: DATA_FORMAT=20 (R16_UINT = 0x14 << 12 = 0x14000), NUM_FORMAT=0, DST_SEL=XYZW (0x0fac)
        lines = [
            "s_mov_b32 s4, 0x1000",
            "s_mov_b32 s5, 0",
            "s_mov_b32 s6, 0x1000",
            "s_mov_b32 s7, 0x30014fac",
            "v_mov_b32 v1, v0",
            "buffer_store_format_x v0, v1, s[4:7], 0 idxen",
            "s_waitcnt vmcnt(0)",
            "s_barrier",
            "v_xor_b32 v2, 64, v0",
            "buffer_load_format_x v3, v2, s[4:7], 0 idxen",
            "s_waitcnt vmcnt(0)",
            "buffer_store_format_x v3, v1, s[4:7], 0 idxen",
            "s_endpgm",
        ]
        asm = support.translate_lines("cs_bar_r16_atomic", lines, fssm=_cs_fssm(128))
        meta = rdna2spirv.shader_meta(rdna2spirv.translate.last_gen, asm)
        self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm)
        self.assertIn("OpAtomicAnd", asm)
        self.assertIn("OpAtomicOr", asm)
        self.assertNotIn("reads_glc_buffer", meta)
        _check_all_psb_ops_non_private(self, asm)
        _check_all_barriers_vmm(self, asm)
        _validate(self, asm, "cs_bar_r16_atomic")

    def test_existing_vmm_shader_still_decorates_plain_psb_ops_across_barrier(self):
        lines = [
            "s_mov_b32 s4, 0x1000",
            "s_mov_b32 s5, 0",
            "s_mov_b32 s6, 0x1000",
            "s_mov_b32 s7, 0x30016fac",
            "v_lshlrev_b32 v1, 2, v0",
            "buffer_load_dword v5, v1, s[4:7], 0 offen glc",
            "buffer_store_dword v5, v1, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "s_barrier",
            "v_xor_b32 v2, 64, v0",
            "v_lshlrev_b32 v3, 2, v2",
            "buffer_load_dword v4, v3, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "buffer_store_dword v4, v1, s[4:7], 0 offen glc",
            "s_endpgm",
        ]
        asm = support.translate_lines("cs_bar_mixed_glc", lines, fssm=_cs_fssm(128))
        meta = rdna2spirv.shader_meta(rdna2spirv.translate.last_gen, asm)
        self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm)
        self.assertTrue(meta.get("reads_glc_buffer"))
        self.assertIn("Aligned|MakePointerVisible|NonPrivatePointer 4 %c1", asm)
        self.assertIn("Aligned|MakePointerAvailable|NonPrivatePointer 4 %c1", asm)
        self.assertIn("Aligned|NonPrivatePointer 4", asm)
        _check_all_psb_ops_non_private(self, asm)
        _check_all_barriers_vmm(self, asm)
        _validate(self, asm, "cs_bar_mixed_glc")

    def test_storage_image_write_read_across_barrier_promotes_to_vmm(self):
        lines = _load_fixture_lines("cs_barrier_img_coherency.asm")
        asm = support.translate_lines("cs_bar_img_coh", lines, fssm=_cs_fssm(128))
        meta = rdna2spirv.shader_meta(rdna2spirv.translate.last_gen, asm)
        self.assertIn("OpCapability VulkanMemoryModel", asm)
        self.assertIn("OpCapability VulkanMemoryModelDeviceScope", asm)
        self.assertIn("Vulkan", asm)
        self.assertNotIn("GLSL450", [l.split()[-1] for l in asm.splitlines() if l.strip().startswith("OpMemoryModel ")])
        self.assertNotIn(" Coherent", asm)
        self.assertNotIn("reads_glc_buffer", meta)
        reads = [l.strip() for l in asm.splitlines() if " = OpImageRead " in l]
        writes = [l.strip() for l in asm.splitlines() if l.strip().startswith("OpImageWrite ")]
        self.assertTrue(reads and writes)
        for r in reads:
            self.assertIn("NonPrivateTexel", r)
            self.assertEqual(r.count("NonPrivateTexel"), 1)
        for w in writes:
            self.assertIn("NonPrivateTexel", w)
            self.assertEqual(w.count("NonPrivateTexel"), 1)
        _check_all_barriers_vmm(self, asm)
        _validate(self, asm, "cs_bar_img_coh")

    def test_coherent_images_with_barrier_psb_omits_coherent_and_no_double_decorate(self):
        lines = [
            "s_mov_b32 s4, 0x1000",
            "s_mov_b32 s5, 0",
            "s_mov_b32 s6, 0x1000",
            "s_mov_b32 s7, 0x30016fac",
            "v_lshlrev_b32 v1, 2, v0",
            "v_mov_b32 v6, 0",
            "image_load v[2:3], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            "buffer_store_dword v2, v1, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "s_barrier",
            "buffer_load_dword v4, v1, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "image_store v[4:5], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc",
            "s_endpgm",
        ]
        asm = support.translate_lines("cs_bar_psb_and_coh_img", lines, fssm=_cs_fssm(128))
        self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm)
        self.assertNotIn(" Coherent", asm)
        self.assertIn("MakeTexelVisible|NonPrivateTexel %c1", asm)
        self.assertIn("MakeTexelAvailable|NonPrivateTexel %c1", asm)
        for l in asm.splitlines():
            if "OpImageRead" in l or "OpImageWrite" in l:
                self.assertEqual(l.count("NonPrivateTexel"), 1, f"double NonPrivateTexel: {l}")
        _check_all_psb_ops_non_private(self, asm)
        _check_all_barriers_vmm(self, asm)
        _validate(self, asm, "cs_bar_psb_and_coh_img")

    def test_barrier_without_psb_or_img_rw_stays_glsl450(self):
        cases = {
            "lds_only": [
                "v_lshlrev_b32 v1, 2, v0",
                "ds_write_b32 v1, v0",
                "s_waitcnt lgkmcnt(0)",
                "s_barrier",
                "ds_read_b32 v2, v1",
                "s_endpgm",
            ],
            "psb_read_only": [
                "s_mov_b32 s4, 0x1000",
                "s_mov_b32 s5, 0",
                "s_mov_b32 s6, 0x1000",
                "s_mov_b32 s7, 0x30016fac",
                "v_lshlrev_b32 v1, 2, v0",
                "buffer_load_dword v2, v1, s[4:7], 0 offen",
                "s_waitcnt vmcnt(0)",
                "ds_write_b32 v1, v2",
                "s_waitcnt lgkmcnt(0)",
                "s_barrier",
                "ds_read_b32 v3, v1",
                "s_endpgm",
            ],
            "psb_write_only": [
                "s_mov_b32 s4, 0x1000",
                "s_mov_b32 s5, 0",
                "s_mov_b32 s6, 0x1000",
                "s_mov_b32 s7, 0x30016fac",
                "v_lshlrev_b32 v1, 2, v0",
                "ds_write_b32 v1, v0",
                "s_waitcnt lgkmcnt(0)",
                "s_barrier",
                "ds_read_b32 v2, v1",
                "s_waitcnt lgkmcnt(0)",
                "buffer_store_dword v2, v1, s[4:7], 0 offen",
                "s_endpgm",
            ],
            "img_write_only": [
                "v_lshlrev_b32 v1, 2, v0",
                "ds_write_b32 v1, v0",
                "s_waitcnt lgkmcnt(0)",
                "s_barrier",
                "ds_read_b32 v2, v1",
                "s_waitcnt lgkmcnt(0)",
                "v_mov_b32 v3, 0",
                "image_store v2, v[0:1], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm",
                "s_endpgm",
            ],
        }
        for name, lines in cases.items():
            with self.subTest(case=name):
                asm = support.translate_lines(f"cs_bar_noop_{name}", lines, fssm=_cs_fssm(128))
                self.assertNotIn("OpCapability VulkanMemoryModel", asm)
                self.assertIn("GLSL450", asm)
                self.assertNotIn("NonPrivatePointer", asm)
                self.assertNotIn("NonPrivateTexel", asm)
                self.assertIn("OpControlBarrier %c2 %c2 %c948", asm)
                _validate(self, asm, f"cs_bar_noop_{name}")

    def test_bar_rounds_and_wave64_emulate_upgrade_all_barriers(self):
        # Divergent branch around s_barrier forces bar_rounds in wave32; 64-bit exec triggers wave64-emulate.
        listing_w32 = (
            "; cs_bar_rounds_psb_coh\n"
            "\ts_mov_b32 s4, 0x1000\t; encoding: [0xff,0x03,0x84,0xbe,0x00,0x10,0x00,0x00]\n"
            "\ts_mov_b32 s5, 0\t; encoding: [0x80,0x03,0x85,0xbe]\n"
            "\ts_mov_b32 s6, 0x100\t; encoding: [0xff,0x03,0x86,0xbe,0x00,0x01,0x00,0x00]\n"
            "\ts_mov_b32 s7, 0x30016fac\t; encoding: [0xff,0x03,0x87,0xbe,0xac,0x6f,0x01,0x30]\n"
            "\tv_lshlrev_b32_e32 v1, 2, v0\t; encoding: [0x82,0x00,0x02,0x24]\n"
            "\tbuffer_store_dword v0, v1, s[4:7], 0 offen\t; encoding: [0x00,0x10,0x70,0xe0,0x01,0x00,0x01,0x80]\n"
            "\ts_waitcnt vmcnt(0)\t; encoding: [0x70,0x0f,0x8c,0xbf]\n"
            "\tv_cmp_eq_u32_e32 vcc_lo, 0, v0\t; encoding: [0x80,0x00,0x94,0x7d]\n"
            "\ts_cbranch_vccnz 1\t; encoding: [0x01,0x00,0x87,0xbf]\n"
            "\ts_barrier\t; encoding: [0x00,0x00,0x8a,0xbf]\n"
            "\tbuffer_load_dword v2, v1, s[4:7], 0 offen\t; encoding: [0x00,0x10,0x30,0xe0,0x01,0x02,0x01,0x80]\n"
            "\ts_waitcnt vmcnt(0)\t; encoding: [0x70,0x0f,0x8c,0xbf]\n"
            "\ts_endpgm\t; encoding: [0x00,0x00,0x81,0xbf]\n"
        ).encode("utf-8")
        asm_br = support.translate_listing("cs_bar_rounds_psb_coh", listing_w32, fssm=_cs_fssm(128))
        self.assertEqual(rdna2spirv.translate.last_gen.control_flow, "barrier rounds")
        self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm_br)
        _check_all_psb_ops_non_private(self, asm_br)
        _check_all_barriers_vmm(self, asm_br)
        _validate(self, asm_br, "cs_bar_rounds_psb_coh")

        lines_w64 = ["s_mov_b64 exec, -1"] + _load_fixture_lines("cs_barrier_psb_coherency.asm")
        old_emu = rdna2spirv.WAVE64_EMULATE
        rdna2spirv.WAVE64_EMULATE = True
        try:
            asm_emu = support.translate_lines("cs_bar_psb_w64_emu", lines_w64, fssm=_cs_fssm(128))
        finally:
            rdna2spirv.WAVE64_EMULATE = old_emu
        self.assertTrue(rdna2spirv.translate.last_gen.emulate)
        self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm_emu)
        _check_all_psb_ops_non_private(self, asm_emu)
        _check_all_barriers_vmm(self, asm_emu)
        _validate(self, asm_emu, "cs_bar_psb_w64_emu")

    def test_wave64_emulate_without_s_barrier_promotes_to_vmm(self):
        # Under --wave64-emulate without s_barrier, two wave32 halves can sit on separate CUs and rely on
        # x_round (v_readlane_b32) or round-loop branch barriers to order PSB writes before PSB reads.
        x_round_lines = [
            "s_mov_b64 exec, -1",
            "s_mov_b32 s4, 0x1000",
            "s_mov_b32 s5, 0",
            "s_mov_b32 s6, 0x1000",
            "s_mov_b32 s7, 0x30016fac",
            "v_lshlrev_b32 v1, 2, v0",
            "buffer_store_dword v0, v1, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "v_readlane_b32 s8, v0, 32",
            "v_xor_b32 v2, 32, v0",
            "v_lshlrev_b32 v3, 2, v2",
            "buffer_load_dword v4, v3, s[4:7], 0 offen",
            "s_waitcnt vmcnt(0)",
            "v_add_nc_u32 v4, s8, v4",
            "s_endpgm",
        ]
        branch_listing = (
            "; cs_w64_emu_branch_no_sbar\n"
            "\ts_mov_b64 exec, -1\t; encoding: [0xc1,0x03,0xfe,0xbe]\n"
            "\ts_mov_b32 s4, 0x1000\t; encoding: [0xff,0x03,0x84,0xbe,0x00,0x10,0x00,0x00]\n"
            "\ts_mov_b32 s5, 0\t; encoding: [0x80,0x03,0x85,0xbe]\n"
            "\ts_mov_b32 s6, 0x100\t; encoding: [0xff,0x03,0x86,0xbe,0x00,0x01,0x00,0x00]\n"
            "\ts_mov_b32 s7, 0x30016fac\t; encoding: [0xff,0x03,0x87,0xbe,0xac,0x6f,0x01,0x30]\n"
            "\tv_lshlrev_b32_e32 v1, 2, v0\t; encoding: [0x82,0x00,0x02,0x24]\n"
            "\tbuffer_store_dword v0, v1, s[4:7], 0 offen\t; encoding: [0x00,0x10,0x70,0xe0,0x01,0x00,0x01,0x80]\n"
            "\ts_waitcnt vmcnt(0)\t; encoding: [0x70,0x0f,0x8c,0xbf]\n"
            "\tv_cmp_eq_u32_e32 vcc, 0, v0\t; encoding: [0x80,0x00,0x94,0x7d]\n"
            "\ts_cbranch_vccnz 1\t; encoding: [0x01,0x00,0x87,0xbf]\n"
            "\tv_nop\t; encoding: [0x00,0x00,0x80,0x7e]\n"
            "\tbuffer_load_dword v2, v1, s[4:7], 0 offen\t; encoding: [0x00,0x10,0x30,0xe0,0x01,0x02,0x01,0x80]\n"
            "\ts_waitcnt vmcnt(0)\t; encoding: [0x70,0x0f,0x8c,0xbf]\n"
            "\ts_endpgm\t; encoding: [0x00,0x00,0x81,0xbf]\n"
        ).encode("utf-8")
        old_emu = rdna2spirv.WAVE64_EMULATE
        rdna2spirv.WAVE64_EMULATE = True
        try:
            asm_xr = support.translate_lines("cs_w64_emu_xround_no_sbar", x_round_lines, fssm=_cs_fssm(128))
            gen_xr = rdna2spirv.translate.last_gen
            meta_xr = rdna2spirv.shader_meta(gen_xr, asm_xr)
            self.assertTrue(gen_xr.emulate)
            self.assertFalse(gen_xr.uses_barrier)
            self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm_xr)
            self.assertNotIn("reads_glc_buffer", meta_xr)
            _check_all_psb_ops_non_private(self, asm_xr)
            _check_all_barriers_vmm(self, asm_xr)
            _validate(self, asm_xr, "cs_w64_emu_xround_no_sbar")

            asm_br = support.translate_listing("cs_w64_emu_branch_no_sbar", branch_listing, fssm=_cs_fssm(128))
            gen_br = rdna2spirv.translate.last_gen
            meta_br = rdna2spirv.shader_meta(gen_br, asm_br)
            self.assertTrue(gen_br.emulate)
            self.assertFalse(gen_br.uses_barrier)
            self.assertIn("OpMemoryModel PhysicalStorageBuffer64 Vulkan", asm_br)
            self.assertNotIn("reads_glc_buffer", meta_br)
            _check_all_psb_ops_non_private(self, asm_br)
            _check_all_barriers_vmm(self, asm_br)
            _validate(self, asm_br, "cs_w64_emu_branch_no_sbar")
        finally:
            rdna2spirv.WAVE64_EMULATE = old_emu

    def test_rewriter_helpers_handle_alignments_and_existing_masks(self):
        psb = {"%p1", "%p2"}
        for align in (1, 2, 4, 8, 16):
            self.assertEqual(
                rdna2spirv._add_non_private_psb(f"         %v = OpLoad %uint %p1 Aligned {align}", psb),
                f"         %v = OpLoad %uint %p1 Aligned|NonPrivatePointer {align}",
            )
            self.assertEqual(
                rdna2spirv._add_non_private_psb(f"         OpStore %p2 %v Aligned {align}", psb),
                f"         OpStore %p2 %v Aligned|NonPrivatePointer {align}",
            )
        # Already-VMM ops untouched
        glc_ld = "         %v = OpLoad %uint %p1 Aligned|MakePointerVisible|NonPrivatePointer 4 %c1"
        glc_st = "         OpStore %p2 %v Aligned|MakePointerAvailable|NonPrivatePointer 4 %c1"
        self.assertEqual(rdna2spirv._add_non_private_psb(glc_ld, psb), glc_ld)
        self.assertEqual(rdna2spirv._add_non_private_psb(glc_st, psb), glc_st)
        # Non-PSB pointers untouched
        non_psb_ld = "         %v = OpLoad %uint %wg_p Aligned 4"
        non_psb_st = "         OpStore %fn_p %v Aligned 4"
        self.assertEqual(rdna2spirv._add_non_private_psb(non_psb_ld, psb), non_psb_ld)
        self.assertEqual(rdna2spirv._add_non_private_psb(non_psb_st, psb), non_psb_st)
        # Image texel helper: no-mask, existing mask, None mask, already-VMM mask
        self.assertEqual(
            rdna2spirv._add_non_private_texel("         %r = OpImageRead %v4uint %im %iv"),
            "         %r = OpImageRead %v4uint %im %iv NonPrivateTexel",
        )
        self.assertEqual(
            rdna2spirv._add_non_private_texel("         %r = OpImageRead %v4uint %im %iv SignExtend"),
            "         %r = OpImageRead %v4uint %im %iv SignExtend|NonPrivateTexel",
        )
        self.assertEqual(
            rdna2spirv._add_non_private_texel("         %r = OpImageRead %v4uint %im %iv None"),
            "         %r = OpImageRead %v4uint %im %iv NonPrivateTexel",
        )
        vmm_rd = "         %r = OpImageRead %v4uint %im %iv MakeTexelVisible|NonPrivateTexel %c1"
        self.assertEqual(rdna2spirv._add_non_private_texel(vmm_rd), vmm_rd)
        self.assertEqual(
            rdna2spirv._add_non_private_texel("         OpImageWrite %im %iv %v"),
            "         OpImageWrite %im %iv %v NonPrivateTexel",
        )
        self.assertEqual(
            rdna2spirv._add_non_private_texel("         OpImageWrite %im %iv %v ZeroExtend"),
            "         OpImageWrite %im %iv %v ZeroExtend|NonPrivateTexel",
        )
        vmm_wr = "         OpImageWrite %im %iv %v MakeTexelAvailable|NonPrivateTexel %c1"
        self.assertEqual(rdna2spirv._add_non_private_texel(vmm_wr), vmm_wr)


if __name__ == "__main__":
    unittest.main()

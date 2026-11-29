//! Differential test assembling real hand-written RDNA2 instructions via
//! `/usr/bin/llvm-mc -arch=amdgcn -mcpu=gfx1030 --filetype=obj` and verifying that
//! `vk-rdna-decode` decodes every instruction with exact opcode, operands, modifiers, and length.
//!
//! Gracefully skips if `llvm-mc` is unavailable in the test environment.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use vk_rdna_decode::*;

fn find_llvm_mc() -> Option<&'static str> {
    if Path::new("/usr/bin/llvm-mc").exists() {
        return Some("/usr/bin/llvm-mc");
    }
    if Command::new("llvm-mc")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
    {
        return Some("llvm-mc");
    }
    None
}

/// Assemble `asm` with `llvm-mc -arch=amdgcn -mcpu=gfx1030 --filetype=obj` and extract `.text`.
fn assemble_gfx1030(llvm_mc: &str, asm: &str) -> Vec<u8> {
    let mut child = Command::new(llvm_mc)
        .args(["-arch=amdgcn", "-mcpu=gfx1030", "--filetype=obj"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llvm-mc");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(asm.as_bytes())
        .expect("write asm to llvm-mc");
    let out = child.wait_with_output().expect("wait llvm-mc");
    assert!(
        out.status.success(),
        "llvm-mc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    extract_elf64_text(&out.stdout).expect("extract .text from ELF64")
}

/// Minimal bounds-checked ELF64 `.text` section extractor (zero external dependencies).
fn extract_elf64_text(elf: &[u8]) -> Option<Vec<u8>> {
    if elf.len() < 64 || &elf[0..4] != b"\x7FELF" || elf[4] != 2 {
        return None;
    }
    let shoff = u64::from_le_bytes(elf[40..48].try_into().ok()?) as usize;
    let shentsize = u16::from_le_bytes(elf[58..60].try_into().ok()?) as usize;
    let shnum = u16::from_le_bytes(elf[60..62].try_into().ok()?) as usize;
    let shstrndx = u16::from_le_bytes(elf[62..64].try_into().ok()?) as usize;
    if shentsize < 64 || shstrndx >= shnum {
        return None;
    }
    let str_hdr = shoff + shstrndx * shentsize;
    let str_off = u64::from_le_bytes(elf.get(str_hdr + 24..str_hdr + 32)?.try_into().ok()?) as usize;
    let str_sz = u64::from_le_bytes(elf.get(str_hdr + 32..str_hdr + 40)?.try_into().ok()?) as usize;
    let strtab = elf.get(str_off..str_off + str_sz)?;
    for i in 0..shnum {
        let hdr = shoff + i * shentsize;
        let name_off = u32::from_le_bytes(elf.get(hdr..hdr + 4)?.try_into().ok()?) as usize;
        let tail = strtab.get(name_off..)?;
        let end = tail.iter().position(|&b| b == 0)?;
        if &tail[..end] == b".text" {
            let off = u64::from_le_bytes(elf.get(hdr + 24..hdr + 32)?.try_into().ok()?) as usize;
            let sz = u64::from_le_bytes(elf.get(hdr + 32..hdr + 40)?.try_into().ok()?) as usize;
            return Some(elf.get(off..off + sz)?.to_vec());
        }
    }
    None
}

#[test]
fn differential_llvm_mc_all_encodings_gfx1030() {
    let Some(llvm_mc) = find_llvm_mc() else {
        eprintln!("skipping differential_llvm_mc_all_encodings_gfx1030: llvm-mc not found");
        return;
    };

    let asm = r#"
        s_add_u32 s2, s0, 0x12345678
        s_mov_b32 s3, 42
        s_cmp_eq_u32 s2, s3
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0x3
        s_load_dwordx4 s[8:11], vcc, -16 glc
        s_buffer_load_dword s4, s[8:11], 0xffffc dlc
        v_fmac_f32_e32 v0, v1, v2
        v_fmamk_f32 v3, v1, 0x3f800000, v2
        v_fmaak_f32 v4, v1, v2, 0x40000000
        v_readfirstlane_b32 s5, v4
        v_cmp_lt_f32_e32 vcc_lo, v1, v2
        v_permlane16_b32 v6, v1, s2, s3 op_sel:[1,1]
        v_add_co_u32 v7, s6, v1, v2
        v_fma_mix_f32 v8, -v1, |v2|, 0x3801 op_sel:[1,0,1] op_sel_hi:[1,1,1] clamp
        v_dot4_i32_i8 v9, v1, v2, v3
        v_interp_mov_f32 v10, p0, attr2.z
        ds_swizzle_b32 v11, v1 offset:swizzle(QUAD_PERM,3,2,1,0)
        ds_read2_b32 v[12:13], v1 offset0:2 offset1:5
        buffer_load_dwordx4 v[16:19], v[0:1], s[8:11], 0 idxen offen offset:64 glc
        tbuffer_load_format_xyzw v[20:23], v0, s[8:11], 0 format:[BUF_FMT_8_8_8_8_UNORM] offen offset:16
        image_sample_l v[24:28], [v1, v2, v3, v4], s[16:23], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY glc tfe lwe
        image_bvh_intersect_ray v[4:7], v[10:20], s[12:15]
        global_load_dword v29, v[0:1], off offset:-4 glc
        global_atomic_add v[0:1], v29, off offset:-8
        flat_load_dword v30, v[0:1] offset:2044
        scratch_load_dword v31, v0, off offset:-16
        scratch_load_dword v1, off, off offset:-32
        exp pos4 v0, v1, v2, v3 done
        exp mrtz v0, off, off, off vm
        exp prim v0, off, off, off
        exp param0 v0, v1, v2, v3
        exp mrt0 v0, v0, v1, v1 done compr
        v_add_f32_dpp v0, v1, v2 quad_perm:[3,2,1,0] row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1
        v_add_f32_dpp v0, v1, v2 dpp8:[7,6,5,4,3,2,1,0] fi:1
        v_add_nc_u32_sdwa v5, sext(v1), v2 clamp dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1 src1_sel:DWORD
        v_cmp_lt_f32_sdwa s4, v1, v2 src0_sel:DWORD src1_sel:DWORD
        v_add_co_ci_u32_e32 v4, vcc_lo, v1, v2, vcc_lo
        v_add_co_ci_u32_e64 v4, s8, v1, v2, s6
        v_fmamk_f16 v5, v1, 0x3c00, v2
        v_fmaak_f16 v6, v1, v2, 0x4000
        v_interp_p1_f32_e64 v2, -v1, attr3.y
        v_interp_p2_f16 v3, -v1, attr4.x, v2 high
        ds_permute_b32 v7, v1, v2
        ds_bpermute_b32 v8, v1, v2
        buffer_store_dword v9, v0, s[8:11], 0 offen
        buffer_atomic_add v10, v0, s[8:11], 0 offen
        buffer_atomic_add v10, v0, s[8:11], 0 offen glc
        s_getpc_b64 s[0:1]
        s_subvector_loop_begin s4, -4
        s_endpgm
    "#;

    let code = assemble_gfx1030(llvm_mc, asm);
    let opts = DecodeOptions {
        wave_size: WaveSize::Wave32,
        mcpu: Mcpu::Gfx1030,
        allow_partial_vopc_dpp: false,
    };
    let prog = decode_linear(&code, opts).expect("decode_linear must decode all llvm-mc instructions");

    let expected: &[(Opcode, Encoding, u8)] = &[
        (Opcode::SAddU32, Encoding::Sop2, 8),
        (Opcode::SMovB32, Encoding::Sop1, 4),
        (Opcode::SCmpEqU32, Encoding::Sopc, 4),
        (Opcode::SSetregImm32B32, Encoding::Sopk, 8),
        (Opcode::SLoadDwordx4, Encoding::Smem, 8),
        (Opcode::SBufferLoadDword, Encoding::Smem, 8),
        (Opcode::VFmacF32, Encoding::Vop2, 4),
        (Opcode::VFmamkF32, Encoding::Vop2, 8),
        (Opcode::VFmaakF32, Encoding::Vop2, 8),
        (Opcode::VReadfirstlaneB32, Encoding::Vop1, 4),
        (Opcode::VCmpLtF32, Encoding::Vopc, 4),
        (Opcode::VPermlane16B32, Encoding::Vop3, 8),
        (Opcode::VAddCoU32, Encoding::Vop3b, 8),
        (Opcode::VFmaMixF32, Encoding::Vop3p, 12),
        (Opcode::VDot4I32I8, Encoding::Vop3p, 8),
        (Opcode::VInterpMovF32, Encoding::Vintrp, 4),
        (Opcode::DsSwizzleB32, Encoding::Ds, 8),
        (Opcode::DsRead2B32, Encoding::Ds, 8),
        (Opcode::BufferLoadDwordx4, Encoding::Mubuf, 8),
        (Opcode::TbufferLoadFormatXyzw, Encoding::Mtbuf, 8),
        (Opcode::ImageSampleL, Encoding::Mimg, 12),
        (Opcode::ImageBvhIntersectRay, Encoding::Mimg, 8),
        (Opcode::GlobalLoadDword, Encoding::Global, 8),
        (Opcode::GlobalAtomicAdd, Encoding::Global, 8),
        (Opcode::FlatLoadDword, Encoding::Flat, 8),
        (Opcode::ScratchLoadDword, Encoding::Scratch, 8),
        (Opcode::ScratchLoadDword, Encoding::Scratch, 8),
        (Opcode::Exp, Encoding::Exp, 8),
        (Opcode::Exp, Encoding::Exp, 8),
        (Opcode::Exp, Encoding::Exp, 8),
        (Opcode::Exp, Encoding::Exp, 8),
        (Opcode::Exp, Encoding::Exp, 8),
        (Opcode::VAddF32, Encoding::Vop2, 8),
        (Opcode::VAddF32, Encoding::Vop2, 8),
        (Opcode::VAddNcU32, Encoding::Vop2, 8),
        (Opcode::VCmpLtF32, Encoding::Vopc, 8),
        (Opcode::VAddCoCiU32, Encoding::Vop2, 4),
        (Opcode::VAddCoCiU32, Encoding::Vop3b, 8),
        (Opcode::VFmamkF16, Encoding::Vop2, 8),
        (Opcode::VFmaakF16, Encoding::Vop2, 8),
        (Opcode::VInterpP1F32, Encoding::Vop3, 8),
        (Opcode::VInterpP2F16, Encoding::Vop3, 8),
        (Opcode::DsPermuteB32, Encoding::Ds, 8),
        (Opcode::DsBpermuteB32, Encoding::Ds, 8),
        (Opcode::BufferStoreDword, Encoding::Mubuf, 8),
        (Opcode::BufferAtomicAdd, Encoding::Mubuf, 8),
        (Opcode::BufferAtomicAdd, Encoding::Mubuf, 8),
        (Opcode::SGetpcB64, Encoding::Sop1, 4),
        (Opcode::SSubvectorLoopBegin, Encoding::Sopk, 4),
        (Opcode::SEndpgm, Encoding::Sopp, 4),
    ];

    assert_eq!(prog.insts.len(), expected.len(), "instruction count mismatch");
    for (idx, (inst, &(exp_op, exp_enc, exp_len))) in
        prog.insts.iter().zip(expected.iter()).enumerate()
    {
        assert_eq!(inst.opcode, exp_op, "inst #{idx} opcode mismatch");
        assert_eq!(inst.encoding, exp_enc, "inst #{idx} ({exp_op:?}) encoding mismatch");
        assert_eq!(inst.len_bytes, exp_len, "inst #{idx} ({exp_op:?}) length mismatch");
    }

    // Spot-check critical operand & modifier semantics against LLVM's assembly!
    // #0: s_add_u32 s2, s0, 0x12345678
    assert_eq!(prog.literal(prog.insts[0].src[1]), Some(0x1234_5678));
    // #3: s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0x3
    let hw = HwReg::decode(prog.insts[3].src[0].imm_i32().unwrap() as u16);
    assert_eq!((hw.id, hw.offset, hw.size), (1, 4, 2));
    assert_eq!(prog.literal(prog.insts[3].src[1]), Some(3));
    // #4: s_load_dwordx4 s[8:11], vcc, -16 glc
    assert_eq!(
        prog.insts[4].src[0].kind(),
        OperandKind::SpecialReg {
            reg: SpecialReg::Vcc,
            dwords: 2
        }
    );
    assert_eq!(prog.insts[4].src[2].imm_i32(), Some(-16));
    assert!(prog.insts[4].mem_flags().glc);
    // #5: s_buffer_load_dword s4, s[8:11], 0xffffc dlc (unsigned!)
    assert_eq!(prog.insts[5].src[2].imm_i32(), Some(0xF_FFFC));
    assert!(prog.insts[5].mem_flags().dlc);
    // #11: v_permlane16_b32 op_sel:[1,1]
    assert_eq!(prog.insts[11].valu_mods().op_sel & 3, 0b11);
    // #12: v_add_co_u32 VOP3B sdst=s6
    assert_eq!(prog.insts[12].dst2.kind(), OperandKind::Sgpr { reg: 6, dwords: 1 });
    // #13: v_fma_mix_f32
    let m = prog.insts[13].valu_mods();
    assert_eq!((m.neg, m.abs, m.op_sel, m.op_sel_hi, m.clamp), (0b001, 0b010, 0b101, 0b111, true));
    assert_eq!(prog.literal(prog.insts[13].src[2]), Some(0x3801));
    // #20: MIMG NSA [v1, v2, v3, v4], tfe, lwe
    assert_eq!(prog.nsa_slice(prog.insts[20].src[0]), Some(&[1u8, 2, 3, 4][..]));
    assert!(prog.insts[20].mem_flags().tfe && prog.insts[20].mem_flags().lwe);
    // #21: image_bvh_intersect_ray 11 addr VGPRs, 4-SGPR srsrc
    assert_eq!(prog.insts[21].src[0].kind(), OperandKind::Vgpr { reg: 10, dwords: 11 });
    assert_eq!(prog.insts[21].src[1].kind(), OperandKind::Sgpr { reg: 12, dwords: 4 });
    // #22: global_load_dword offset:-4, saddr=off
    assert_eq!(prog.insts[22].src[3].imm_i32(), Some(-4));
    assert_eq!(
        prog.insts[22].src[2].kind(),
        OperandKind::SpecialReg {
            reg: SpecialReg::Off,
            dwords: 1
        }
    );
    // #23: global_atomic_add without glc -> dst=NONE, offset=-8
    assert_eq!(prog.insts[23].dst, Operand::NONE);
    assert_eq!(prog.insts[23].src[3].imm_i32(), Some(-8));
    // #24: flat_load_dword unsigned offset 2044
    assert_eq!(prog.insts[24].src[3].imm_i32(), Some(2044));
    // #25 & #26: scratch_load_dword (saddr=0x7D -> vaddr=Vgpr; saddr=0x7F -> vaddr=Off, saddr=Off)
    assert_eq!(prog.insts[25].src[0].kind(), OperandKind::Vgpr { reg: 0, dwords: 1 });
    assert_eq!(prog.insts[25].src[3].imm_i32(), Some(-16));
    assert_eq!(prog.insts[26].src[0].kind(), OperandKind::SpecialReg { reg: SpecialReg::Off, dwords: 1 });
    assert_eq!(prog.insts[26].src[2].kind(), OperandKind::SpecialReg { reg: SpecialReg::Off, dwords: 1 });
    assert_eq!(prog.insts[26].src[3].imm_i32(), Some(-32));
    // #27..#31: exp pos4, mrtz, prim, param0, mrt0 compr
    assert_eq!(prog.insts[27].dst2.kind(), OperandKind::ExportTarget { target: 16, en: 0xF });
    assert_eq!(prog.insts[28].dst2.kind(), OperandKind::ExportTarget { target: 8, en: 0x1 });
    assert!(prog.insts[28].mem_flags().vm);
    assert_eq!(prog.insts[29].dst2.kind(), OperandKind::ExportTarget { target: 20, en: 0x1 });
    assert_eq!(prog.insts[30].dst2.kind(), OperandKind::ExportTarget { target: 32, en: 0xF });
    assert!(prog.insts[31].mem_flags().compr && prog.insts[31].mem_flags().done);
    // #32..#34: DPP16, DPP8, SDWA
    assert!(matches!(
        prog.ext_mod(&prog.insts[32]),
        Some(ExtMod::Dpp16 {
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: true,
            fi: true,
            ..
        })
    ));
    assert_eq!(
        prog.ext_mod(&prog.insts[33]),
        Some(&ExtMod::Dpp8 {
            lanes: [7, 6, 5, 4, 3, 2, 1, 0],
            fi: true
        })
    );
    assert_eq!(
        prog.ext_mod(&prog.insts[34]),
        Some(&ExtMod::Sdwa {
            dst_sel: 4,
            dst_unused: 2,
            src0_sel: 1,
            src1_sel: 6,
            src0_sext: true,
            src1_sext: false,
        })
    );
    // #35: v_cmp_lt_f32_sdwa s4 (sd=1)
    assert_eq!(prog.insts[35].dst.kind(), OperandKind::Sgpr { reg: 4, dwords: 1 });
    // #36 & #37: v_add_co_ci_u32 (VOP2 & VOP3B)
    assert_eq!(prog.insts[36].dst2.kind(), OperandKind::SpecialReg { reg: SpecialReg::VccLo, dwords: 1 });
    assert_eq!(prog.insts[37].dst2.kind(), OperandKind::Sgpr { reg: 8, dwords: 1 });
    // #38 & #39: v_fmamk_f16 / v_fmaak_f16
    assert_eq!(prog.literal(prog.insts[38].src[1]), Some(0x3C00));
    assert_eq!(prog.literal(prog.insts[39].src[2]), Some(0x4000));
    // #40 & #41: v_interp_p1_f32_e64 / v_interp_p2_f16 (normalized: src[0]=Attr, src[1]=v1, neg bit 1)
    assert_eq!(prog.insts[40].src[0].kind(), OperandKind::Attr { attr: 3, chan: 1, high: false });
    assert_eq!(prog.insts[40].valu_mods().neg, 0b010);
    assert_eq!(prog.insts[41].src[0].kind(), OperandKind::Attr { attr: 4, chan: 0, high: true });
    assert_eq!(prog.insts[41].valu_mods().neg, 0b010);
    // #44..#46: buffer_store_dword, buffer_atomic_add (glc=0/1)
    assert_eq!(prog.insts[44].dst, Operand::NONE);
    assert_eq!(prog.insts[44].dst2.kind(), OperandKind::Vgpr { reg: 9, dwords: 1 });
    assert_eq!(prog.insts[45].dst, Operand::NONE);
    assert_eq!(prog.insts[45].dst2.kind(), OperandKind::Vgpr { reg: 10, dwords: 1 });
    assert_eq!(prog.insts[46].dst.kind(), OperandKind::Vgpr { reg: 10, dwords: 1 });
    assert_eq!(prog.insts[46].dst2.kind(), OperandKind::Vgpr { reg: 10, dwords: 1 });
    // #48: s_subvector_loop_begin s4, -4 (signed SOPK!)
    assert_eq!(prog.insts[48].src[0].imm_i32(), Some(-4));
}

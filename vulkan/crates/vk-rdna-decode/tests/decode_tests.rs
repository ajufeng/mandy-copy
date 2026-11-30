//! Unit and fuzz tests covering all 20 RDNA2 encodings, bitfield edge cases, CFG reachability,
//! far jumps, and pre-CFG integer MRT export unpatching.

use vk_rdna_decode::*;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn decode_one_words(words: &[u32], opts: DecodeOptions) -> (DecodedProgram, MachineInst) {
    let bytes = words_to_bytes(words);
    let prog = decode_linear(&bytes, opts).expect("decode should succeed");
    assert_eq!(prog.insts.len(), 1, "expected 1 decoded instruction");
    let inst = prog.insts[0];
    assert_eq!(inst.len_bytes as usize, bytes.len());
    (prog, inst)
}

#[test]
fn machine_inst_size_and_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<MachineInst>();
    assert_copy::<Operand>();
    assert!(std::mem::size_of::<MachineInst>() <= 48);
    assert_eq!(std::mem::size_of::<MachineInst>(), 40);
    assert_eq!(std::mem::size_of::<Operand>(), 4);
}

#[test]
fn decode_sop2_sop1_sopc_sopp() {
    // SOP2: s_add_u32 s2, s0, 0x12345678 (opc=0, sdst=2, ssrc0=0, ssrc1=0xFF)
    let w0 = (0b10u32 << 30) | (2 << 16) | (0xFF << 8);
    let (prog, inst) = decode_one_words(&[w0, 0x1234_5678], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Sop2);
    assert_eq!(inst.opcode, Opcode::SAddU32);
    assert_eq!(inst.dst.kind(), OperandKind::Sgpr { reg: 2, dwords: 1 });
    assert_eq!(inst.src[0].kind(), OperandKind::Sgpr { reg: 0, dwords: 1 });
    assert_eq!(prog.literal(inst.src[1]), Some(0x1234_5678));

    // SOP1: s_and_saveexec_b64 s[4:5], s[6:7] in wave64 (opc=0x24)
    let w0 = (0x17Du32 << 23) | (4 << 16) | (0x24 << 8) | 6;
    let opts64 = DecodeOptions {
        wave_size: WaveSize::Wave64,
        ..DecodeOptions::default()
    };
    let (_, inst) = decode_one_words(&[w0], opts64);
    assert_eq!(inst.encoding, Encoding::Sop1);
    assert_eq!(inst.opcode, Opcode::SAndSaveexecB64);
    assert_eq!(inst.dst.kind(), OperandKind::Sgpr { reg: 4, dwords: 2 });
    assert_eq!(inst.src[0].kind(), OperandKind::Sgpr { reg: 6, dwords: 2 });

    // SOPC: s_cmp_eq_u32 s1, 42 (opc=0x06, ssrc0=1, ssrc1=128+42=170)
    let w0 = (0x17Eu32 << 23) | (0x06 << 16) | (170 << 8) | 1;
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Sopc);
    assert_eq!(inst.opcode, Opcode::SCmpEqU32);
    assert_eq!(inst.dst, Operand::NONE);
    assert_eq!(inst.src[0].kind(), OperandKind::Sgpr { reg: 1, dwords: 1 });
    assert_eq!(inst.src[1].imm_i32(), Some(42));

    // SOPP: s_cbranch_scc1 -4 (opc=0x05, simm16=-4i16 as u16)
    let w0 = (0x17Fu32 << 23) | (0x05 << 16) | u32::from((-4i16) as u16);
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Sopp);
    assert_eq!(inst.opcode, Opcode::SCbranchScc1);
    assert_eq!(inst.src[0].imm_i32(), Some(-4));

    // SOPP: s_waitcnt vmcnt(3) expcnt(2) lgkmcnt(5)
    let wait_imm: u16 = 3 | (2 << 4) | (5 << 8);
    let w0 = (0x17Fu32 << 23) | (0x0C << 16) | u32::from(wait_imm);
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::SWaitcnt);
    let wc = WaitCnt::decode(wait_imm);
    assert_eq!((wc.vmcnt, wc.expcnt, wc.lgkmcnt), (3, 2, 5));

    // SOPP: s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    let w0 = (0x17Fu32 << 23) | (0x10 << 16) | 9;
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::SSendmsg);
    let msg = SendMsg::decode(inst.src[0].imm_i32().unwrap() as u16);
    assert_eq!(msg.msg_id, SendMsg::MSG_GS_ALLOC_REQ);
}

#[test]
fn decode_sopk_and_setreg_imm32() {
    // SOPK: s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0x3 (opc=0x15, 64-bit!)
    let hw_imm: u16 = 1 | (4 << 6) | (1 << 11); // id=1, offset=4, size=2
    let w0 = (0xBu32 << 28) | (0x15 << 23) | u32::from(hw_imm);
    let (prog, inst) = decode_one_words(&[w0, 0x0000_0003], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Sopk);
    assert_eq!(inst.opcode, Opcode::SSetregImm32B32);
    assert_eq!(inst.len_bytes, 8);
    assert_eq!(inst.dst, Operand::NONE);
    let hw = HwReg::decode(inst.src[0].imm_i32().unwrap() as u16);
    assert_eq!((hw.id, hw.offset, hw.size), (1, 4, 2));
    assert_eq!(prog.literal(inst.src[1]), Some(3));

    // Truncated s_setreg_imm32_b32 must return TruncatedInstruction error.
    let err = decode_linear(&w0.to_le_bytes(), DecodeOptions::default()).unwrap_err();
    assert!(matches!(err, DecodeError::TruncatedInstruction { pc: 0, .. }));

    // SOPK: s_movk_i32 s5, -100 (opc=0x00)
    let w0 = (0xBu32 << 28) | (5 << 16) | u32::from((-100i16) as u16);
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::SMovkI32);
    assert_eq!(inst.dst.kind(), OperandKind::Sgpr { reg: 5, dwords: 1 });
    assert_eq!(inst.src[0].imm_i32(), Some(-100));
}

#[test]
fn decode_smem_vcc_base_and_imm21_signedness() {
    // s_load_dwordx4 s[8:11], vcc, -16 glc (opc=0x02, sbase_field=53 -> sbase=106=vcc, soff=125=null)
    let neg16: u32 = ((-16i32) as u32) & 0x1F_FFFF;
    let w0 = (0x3Du32 << 26) | (0x02 << 18) | (1 << 16) | (8 << 6) | 53;
    let w1 = (125u32 << 25) | neg16;
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Smem);
    assert_eq!(inst.opcode, Opcode::SLoadDwordx4);
    assert_eq!(inst.dst.kind(), OperandKind::Sgpr { reg: 8, dwords: 4 });
    assert_eq!(
        inst.src[0].kind(),
        OperandKind::SpecialReg {
            reg: SpecialReg::Vcc,
            dwords: 2
        }
    );
    assert_eq!(
        inst.src[1].kind(),
        OperandKind::SpecialReg {
            reg: SpecialReg::Null,
            dwords: 1
        }
    );
    assert_eq!(inst.src[2].imm_i32(), Some(-16));
    assert!(inst.mem_flags().glc);

    // Most negative 21-bit signed offset (-1048576 = 0x10_0000) on s_load_dword
    let w0_min = (0x3Du32 << 26) | (4 << 6) | 2; // s_load_dword s4, s[4:5]
    let w1_min = (125u32 << 25) | 0x10_0000;
    let (_, inst) = decode_one_words(&[w0_min, w1_min], DecodeOptions::default());
    assert_eq!(inst.src[2].imm_i32(), Some(-1_048_576));

    // Most positive 21-bit UNSIGNED offset (0x1F_FFFF = 2097151) on s_buffer_load_dword (opc=0x08)
    let w0_buf = (0x3Du32 << 26) | (0x08 << 18) | (1 << 14) | (6 << 6) | 4; // s[8:11], dlc=1
    let w1_buf = (10u32 << 25) | 0x1F_FFFF; // soff=s10
    let (_, inst) = decode_one_words(&[w0_buf, w1_buf], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::SBufferLoadDword);
    assert_eq!(inst.src[0].kind(), OperandKind::Sgpr { reg: 8, dwords: 4 });
    assert_eq!(inst.src[1].kind(), OperandKind::Sgpr { reg: 10, dwords: 1 });
    assert_eq!(inst.src[2].imm_i32(), Some(2_097_151));
    assert!(inst.mem_flags().dlc);

    // s_buffer_load* MUST reject sbase_field == 53 (vcc is only 2 dwords, not 4!).
    let w0_bad = (0x3Du32 << 26) | (0x08 << 18) | (6 << 6) | 53;
    let err = decode_linear(&words_to_bytes(&[w0_bad, w1_buf]), DecodeOptions::default())
        .unwrap_err();
    assert_eq!(
        err,
        DecodeError::InvalidSmemBase {
            pc: 0,
            sbase_field: 53
        }
    );
}

#[test]
fn decode_vop2_vop1_vopc_variants() {
    // VOP2 opc=0x06: v_mac_legacy_f32 on gfx1013 vs v_fmac_legacy_f32 on gfx1030
    let w0 = (0x06u32 << 25) | (3 << 17) | (2 << 9) | (256 + 1);
    let (_, inst1013) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst1013.opcode, Opcode::VMacLegacyF32);
    let (_, inst1030) = decode_one_words(
        &[w0],
        DecodeOptions {
            mcpu: Mcpu::Gfx1030,
            ..DecodeOptions::default()
        },
    );
    assert_eq!(inst1030.opcode, Opcode::VFmacLegacyF32);

    // VOP2 mandatory literal: v_madmk_f32 v4, v1, 0x3f800000, v2 (opc=0x20)
    let w0 = (0x20u32 << 25) | (4 << 17) | (2 << 9) | (256 + 1);
    let (prog, inst) = decode_one_words(&[w0, 0x3F80_0000], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::VMadmkF32);
    assert_eq!(inst.src[0].kind(), OperandKind::Vgpr { reg: 1, dwords: 1 });
    assert_eq!(prog.literal(inst.src[1]), Some(0x3F80_0000));
    assert_eq!(inst.src[2].kind(), OperandKind::Vgpr { reg: 2, dwords: 1 });

    // VOP2 mandatory literal: v_fmaak_f32 v5, v1, v2, 0x40000000 (opc=0x2D)
    let w0 = (0x2Du32 << 25) | (5 << 17) | (2 << 9) | (256 + 1);
    let (prog, inst) = decode_one_words(&[w0, 0x4000_0000], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::VFmaakF32);
    assert_eq!(inst.src[1].kind(), OperandKind::Vgpr { reg: 2, dwords: 1 });
    assert_eq!(prog.literal(inst.src[2]), Some(0x4000_0000));

    // VOP1: v_readfirstlane_b32 s7, v3 (opc=0x02)
    let w0 = (0x3Fu32 << 25) | (7 << 17) | (0x02 << 9) | (256 + 3);
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Vop1);
    assert_eq!(inst.opcode, Opcode::VReadfirstlaneB32);
    assert_eq!(inst.dst.kind(), OperandKind::Sgpr { reg: 7, dwords: 1 });
    assert_eq!(inst.src[0].kind(), OperandKind::Vgpr { reg: 3, dwords: 1 });

    // VOPC DPP16: full-write v_cmpx_gt_f32_dpp (opc=0x14, src0=0xFA, row_mask=0xF, bank_mask=0xF, bc=1, fi=1)
    let w0 = (0x3Eu32 << 25) | (0x14 << 17) | (5 << 9) | 0xFA;
    let w1_full = (0xFu32 << 28) | (0xFu32 << 24) | (1 << 22) | (1 << 19) | (1 << 18) | (0x4E << 8) | 4;
    let (prog, inst) = decode_one_words(&[w0, w1_full], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Vopc);
    assert_eq!(inst.opcode, Opcode::VCmpxGtF32);
    assert_eq!(
        inst.dst.kind(),
        OperandKind::SpecialReg {
            reg: SpecialReg::ExecLo,
            dwords: 1
        }
    );
    assert_eq!(inst.valu_mods().neg, 0b10);
    assert_eq!(
        prog.ext_mod(&inst),
        Some(&ExtMod::Dpp16 {
            ctrl: 0x4E,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: true,
            fi: true,
        })
    );

    // Partial-write VOPC DPP16 (bound_ctrl=0) is rejected by default, allowed when opted in.
    let w1_partial = w1_full & !(1 << 19);
    let err = decode_linear(&words_to_bytes(&[w0, w1_partial]), DecodeOptions::default())
        .unwrap_err();
    assert_eq!(err, DecodeError::UnsupportedPartialVopcDpp { pc: 0 });
    let (_, inst) = decode_one_words(
        &[w0, w1_partial],
        DecodeOptions {
            allow_partial_vopc_dpp: true,
            ..DecodeOptions::default()
        },
    );
    assert_eq!(inst.opcode, Opcode::VCmpxGtF32);
}

#[test]
fn decode_vop3_vop3b_vop3p_vintrp() {
    // VOP3 v_permlane16_b32 (opc=0x377) with op_sel[0]=FI=1, op_sel[1]=BOUND_CTRL=1
    let w0 = (0x35u32 << 26) | (0x377 << 16) | (0b0011 << 11) | 9;
    let w1 = (256 + 1) | (2 << 9) | (3 << 18);
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Vop3);
    assert_eq!(inst.opcode, Opcode::VPermlane16B32);
    assert_eq!(inst.valu_mods().op_sel, 0b0011);

    // VOP3B v_add_co_u32 (opc=0x30F) with explicit sdst=s12 in dst2
    let w0 = (0x35u32 << 26) | (0x30F << 16) | (12 << 8) | 7;
    let w1 = (256 + 1) | ((256 + 2) << 9);
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Vop3b);
    assert_eq!(inst.opcode, Opcode::VAddCoU32);
    assert_eq!(inst.dst.kind(), OperandKind::Vgpr { reg: 7, dwords: 1 });
    assert_eq!(inst.dst2.kind(), OperandKind::Sgpr { reg: 12, dwords: 1 });

    // VOP3P v_fma_mix_f32 (opc=0x20) with op_sel, op_sel_hi, neg_lo (neg), neg_hi (abs), clamp, literal32
    let w0 = (0x33u32 << 26)
        | (0x20 << 16)
        | (1 << 15) // clamp
        | (1 << 14) // op_sel_hi[2]
        | (0b101 << 11) // op_sel
        | (0b010 << 8) // neg_hi (abs on src1)
        | 10; // vdst=v10
    let w1 = (0b001 << 29) // neg_lo (neg on src0)
        | (0b11 << 27) // op_sel_hi[1:0]
        | (0xFF << 18) // src2 = literal32
        | ((256 + 2) << 9) // src1 = v2
        | (256 + 1); // src0 = v1
    let (prog, inst) = decode_one_words(&[w0, w1, 0x3C00_3800], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Vop3p);
    assert_eq!(inst.opcode, Opcode::VFmaMixF32);
    assert_eq!(inst.len_bytes, 12);
    assert_eq!(prog.literal(inst.src[2]), Some(0x3C00_3800));
    let m = inst.valu_mods();
    assert_eq!((m.op_sel, m.op_sel_hi, m.neg, m.abs, m.clamp), (0b101, 0b111, 0b001, 0b010, true));

    // VINTRP: v_interp_mov_f32 v3, p0, attr2.z (normalized: src[0]=Attr, src[1]=InterpParam)
    let w0 = (0x32u32 << 26) | (3 << 18) | (2 << 16) | (2 << 10) | (2 << 8) | 2;
    let (_, inst) = decode_one_words(&[w0], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Vintrp);
    assert_eq!(inst.opcode, Opcode::VInterpMovF32);
    assert_eq!(
        inst.src[0].kind(),
        OperandKind::Attr {
            attr: 2,
            chan: 2,
            high: false
        }
    );
    assert_eq!(inst.src[1].kind(), OperandKind::InterpParam(2));
}

#[test]
fn decode_ds_mubuf_mtbuf_mimg_flat_global_exp() {
    // DS: ds_swizzle_b32 v2, v1 offset:swizzle(QUAD_PERM, 3,2,1,0)
    let swiz: u16 = 0x8000 | 3 | (2 << 2) | (1 << 4);
    let w0 = (0x36u32 << 26) | (0x35 << 18) | u32::from(swiz);
    let w1 = (2u32 << 24) | 1;
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Ds);
    assert_eq!(inst.opcode, Opcode::DsSwizzleB32);
    assert_eq!(
        DsSwizzleMode::decode(inst.src[3].imm_i32().unwrap() as u16),
        DsSwizzleMode::QuadPerm([3, 2, 1, 0])
    );

    // DS: ds_read2_b32 v[4:5], v1 offset0:3 offset1:7
    let w0 = (0x36u32 << 26) | (0x37 << 18) | (7 << 8) | 3;
    let w1 = (4u32 << 24) | 1;
    let (prog, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::DsRead2B32);
    assert_eq!(inst.dst.kind(), OperandKind::Vgpr { reg: 4, dwords: 2 });
    assert_eq!(
        prog.ext_mod(&inst),
        Some(&ExtMod::DsOffsets {
            offset0: 3,
            offset1: 7
        })
    );

    // MUBUF: buffer_load_dwordx4 v[4:7], v[0:1], s[8:11], 0 idxen offen offset:64 glc slc dlc
    let w0 = (0x38u32 << 26) | (0x0E << 18) | (1 << 15) | (1 << 14) | (1 << 13) | (1 << 12) | 64;
    let w1 = (128u32 << 24) | (1 << 22) | (2 << 16) | (4 << 8);
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Mubuf);
    assert_eq!(inst.opcode, Opcode::BufferLoadDwordx4);
    assert_eq!(inst.dst.kind(), OperandKind::Vgpr { reg: 4, dwords: 4 });
    assert_eq!(inst.src[0].kind(), OperandKind::Vgpr { reg: 0, dwords: 2 });
    assert_eq!(inst.src[1].kind(), OperandKind::Sgpr { reg: 8, dwords: 4 });
    assert_eq!(inst.src[3].imm_i32(), Some(64));

    // MTBUF: tbuffer_load_format_xyzw (opc=0x03), format=56 (8_8_8_8_UNORM)
    let w0 = (0x3Au32 << 26) | (56 << 19) | (3 << 16) | (1 << 12) | 16;
    let w1 = (128u32 << 24) | (1 << 16) | (2 << 8) | 1;
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Mtbuf);
    assert_eq!(inst.opcode, Opcode::TbufferLoadFormatXyzw);
    assert_eq!(inst.mem_flags().mtbuf_format, 56);
    assert_eq!(mtbuf_format_name(56), Some("BUF_FMT_8_8_8_8_UNORM"));

    // MIMG NSA: image_sample_l (opc=0x24) 2D_ARRAY (dim=5, coords=3 + lod=1 => 4 addr VGPRs, nsa_dwords=1 -> 12 B)
    let w0 = (0x3Cu32 << 26)
        | (0x24 << 18)
        | (1 << 17) // lwe
        | (1 << 16) // tfe
        | (1 << 13) // glc
        | (0xF << 8) // dmask
        | (5 << 3) // dim=2D_ARRAY
        | (1 << 1); // nsa_dwords=1
    let w1 = (2u32 << 21) | (4 << 16) | (8 << 8) | 10; // ssamp=s[8:11], srsrc=s[16:23], vdata=v8, vaddr0=v10
    let w2 = 20u32 | (30 << 8) | (40 << 16);
    let (prog, inst) = decode_one_words(&[w0, w1, w2], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Mimg);
    assert_eq!(inst.opcode, Opcode::ImageSampleL);
    assert_eq!(inst.len_bytes, 12);
    assert_eq!(prog.nsa_slice(inst.src[0]), Some(&[10u8, 20, 30, 40][..]));
    assert_eq!(inst.src[1].kind(), OperandKind::Sgpr { reg: 16, dwords: 8 });
    assert_eq!(inst.dst2.kind(), OperandKind::Sgpr { reg: 8, dwords: 4 });
    assert_eq!(inst.dst.kind(), OperandKind::Vgpr { reg: 8, dwords: 5 }); // 4 + tfe
    let mf = inst.mem_flags();
    assert!(mf.tfe && mf.lwe && mf.glc && mf.is_nsa() && mf.dim == 5 && mf.dmask == 0xF);

    // MIMG BVH4: image_bvh64_intersect_ray (opc=0xE7 => bit0=1, bits[24:18]=0x67), 12 addr VGPRs, 4-SGPR srsrc!
    let w0 = (0x3Cu32 << 26) | (0x67 << 18) | (0xF << 8) | (3 << 1) | 1; // nsa_dwords=3 => 20 bytes
    let w1 = (3u32 << 16) | 1; // srsrc=s[12:15] (4 SGPRs!), vdata=v[0:3], vaddr0=v1
    let w2 = 2u32 | (3 << 8) | (4 << 16) | (5 << 24);
    let w3 = 6u32 | (7 << 8) | (8 << 16) | (9 << 24);
    let w4 = 10u32 | (11 << 8) | (12 << 16);
    let (prog, inst) = decode_one_words(&[w0, w1, w2, w3, w4], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::ImageBvh64IntersectRay);
    assert_eq!(inst.len_bytes, 20);
    assert_eq!(inst.src[1].kind(), OperandKind::Sgpr { reg: 12, dwords: 4 });
    assert_eq!(prog.nsa_slice(inst.src[0]).unwrap().len(), 12);

    // GLOBAL with saddr = 0x7D and 0x7F (both -> Off, 64-bit VGPR addr) and signed -4 offset; non-glc atomic dst=None
    for saddr in [0x7Du32, 0x7Fu32] {
        let w0 = (0x37u32 << 26) | (0x32 << 18) | (2 << 14) | 0xFFC; // global_atomic_add, glc=0, offset=-4
        let w1 = (9u32 << 24) | (saddr << 16) | (3 << 8) | 2;
        let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
        assert_eq!(inst.encoding, Encoding::Global);
        assert_eq!(inst.opcode, Opcode::GlobalAtomicAdd);
        assert_eq!(inst.dst, Operand::NONE);
        assert_eq!(inst.src[0].kind(), OperandKind::Vgpr { reg: 2, dwords: 2 });
        assert_eq!(inst.src[1].kind(), OperandKind::Vgpr { reg: 3, dwords: 1 });
        assert_eq!(
            inst.src[2].kind(),
            OperandKind::SpecialReg {
                reg: SpecialReg::Off,
                dwords: 1
            }
        );
        assert_eq!(inst.src[3].imm_i32(), Some(-4));
    }

    // FLAT unsigned 12-bit offset 0xFFC == +4092 (not -4!)
    let w0 = (0x37u32 << 26) | (0x0C << 18) | 0xFFC;
    let w1 = (5u32 << 24) | 2;
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Flat);
    assert_eq!(inst.src[3].imm_i32(), Some(0xFFC));

    // EXP pos4 (tgt=16), en=0xF, done=1, vm=0
    let w0 = (0x3Eu32 << 26) | (1 << 11) | (16 << 4) | 0xF;
    let w1 = 1u32 | (2 << 8) | (3 << 16) | (4 << 24);
    let (_, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.encoding, Encoding::Exp);
    assert_eq!(inst.opcode, Opcode::Exp);
    assert_eq!(
        inst.dst2.kind(),
        OperandKind::ExportTarget {
            target: 16,
            en: 0xF
        }
    );
    assert_eq!(ExportTargetKind::from_raw(16), ExportTargetKind::Pos(4));
    assert!(inst.mem_flags().done && !inst.mem_flags().compr && !inst.mem_flags().vm);
}

#[test]
fn decode_dpp8_and_sdwa() {
    // VOP2 DPP8+FI (src0=0xEA): v_add_f32_dpp v3, v1, v2 dpp8:[7,6,5,4,3,2,1,0] fi:1
    let w0 = (0x03u32 << 25) | (3 << 17) | (2 << 9) | 0xEA;
    let w1 = 1u32
        | (7 << 8)
        | (6 << 11)
        | (5 << 14)
        | (4 << 17)
        | (3 << 20)
        | (2 << 23)
        | (1 << 26);
    let (prog, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::VAddF32);
    assert!(inst.valu_mods().is_dpp8);
    assert_eq!(
        prog.ext_mod(&inst),
        Some(&ExtMod::Dpp8 {
            lanes: [7, 6, 5, 4, 3, 2, 1, 0],
            fi: true,
        })
    );

    // VOP2 SDWA (src0=0xF9): v_add_nc_u32_sdwa v5, sext(v1), s2 clamp mul:2 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1 src1_sel:DWORD
    let w0 = (0x25u32 << 25) | (5 << 17) | (2 << 9) | 0xF9;
    let w1 = 1u32
        | (4 << 8) // dst_sel=WORD_0
        | (2 << 11) // dst_unused=UNUSED_PRESERVE
        | (1 << 13) // clamp
        | (1 << 14) // omod=mul:2
        | (1 << 16) // src0_sel=BYTE_1
        | (1 << 19) // src0_sext
        | (6 << 24) // src1_sel=DWORD
        | (1 << 31); // s1_is_sgpr
    let (prog, inst) = decode_one_words(&[w0, w1], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::VAddNcU32);
    assert_eq!(inst.src[0].kind(), OperandKind::Vgpr { reg: 1, dwords: 1 });
    assert_eq!(inst.src[1].kind(), OperandKind::Sgpr { reg: 2, dwords: 1 });
    let vm = inst.valu_mods();
    assert!(vm.is_sdwa && vm.clamp && vm.omod == 1);
    assert_eq!(
        prog.ext_mod(&inst),
        Some(&ExtMod::Sdwa {
            dst_sel: 4,
            dst_unused: 2,
            src0_sel: 1,
            src1_sel: 6,
            src0_sext: true,
            src1_sext: false,
        })
    );
}

#[test]
fn cfg_reachability_skips_const_table_resolves_far_jump_and_rejects_mid_inst() {
    // Program: s_getpc_b64 s[0:1]; s_add_u32 s0, s0, 20; s_addc_u32 s1, s1, 0; s_setpc_b64 s[0:1];
    //          <garbage const table>; s_endpgm
    // Offsets:
    //   0x00: s_getpc_b64 s[0:1]          (4 B, next_pc = 4)
    //   0x04: s_add_u32 s0, s0, 20        (8 B -> target = 4 + 20 = 24 = 0x18)
    //   0x0C: s_addc_u32 s1, s1, 0        (4 B)
    //   0x10: s_setpc_b64 s[0:1]          (4 B)
    //   0x14: 0xFFFF_FFFF (undecodable const table word!)
    //   0x18: s_endpgm                    (4 B)
    let words = [
        (0x17Du32 << 23) | (0x1F << 8),                        // s_getpc_b64 s[0:1]
        (0b10u32 << 30) | (0xFF << 8),                         // s_add_u32 s0, s0, lit
        20u32,                                                 // literal 20
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1, // s_addc_u32 s1, s1, 0
        (0x17Du32 << 23) | (0x20 << 8),                        // s_setpc_b64 s[0:1]
        0xFFFF_FFFFu32,                                        // unreachable data word
        (0x17Fu32 << 23) | (0x01 << 16),                       // s_endpgm
    ];
    let prog = decode_reachable(&words_to_bytes(&words), DecodeOptions::default()).unwrap();
    let pcs: Vec<u32> = prog.insts.iter().map(|i| i.pc).collect();
    assert_eq!(pcs, vec![0x00, 0x04, 0x0C, 0x10, 0x18]);
    assert_eq!(prog.insts.last().unwrap().opcode, Opcode::SEndpgm);

    // Mid-instruction branch target: s_cbranch_scc1 +1 jumping into literal word of s_add_u32!
    let bad_words = [
        (0x17Fu32 << 23) | (0x05 << 16) | 1, // pc=0: next=4, target=4+4=8 (mid-inst of pc=4!)
        (0b10u32 << 30) | (0xFF << 8),       // pc=4: 8-byte s_add_u32
        0xBF81_0000u32,                      // pc=8: literal looks like s_endpgm
        (0x17Fu32 << 23) | (0x01 << 16),     // pc=12: s_endpgm
    ];
    let err = decode_reachable(&words_to_bytes(&bad_words), DecodeOptions::default()).unwrap_err();
    assert_eq!(err, DecodeError::MidInstructionBranch { pc: 8 });
}

#[test]
fn unpatch_integer_mrt_export() {
    // v_cvt_pkrtz_f16_f32 v0, v4, v5 (VOP3 opc=0x12F) + exp mrt0 v0, v0, off, off done compr
    let w0_pk = (0x35u32 << 26) | (0x12F << 16);
    let w1_pk = (256 + 4) | ((256 + 5) << 9);
    let w0_exp = (0x3Eu32 << 26) | (1 << 11) | (1 << 10) | 0x3; // mrt0, en=0x3, compr=1, done=1
    let w1_exp = 0u32;
    let mut prog = decode_linear(
        &words_to_bytes(&[w0_pk, w1_pk, w0_exp, w1_exp]),
        DecodeOptions::default(),
    )
    .unwrap();
    let osg1 = vec![SignatureElement {
        stream: 0,
        semantic: "SV_Target".into(),
        semantic_index: 0,
        system_value: 64,
        component_type: ComponentType::Uint,
        register: 0,
        mask: 0x3,
        rw_mask: 0x3,
    }];
    unpatch_int_mrt_exports(&mut prog, &osg1).unwrap();
    assert_eq!(prog.insts[0].opcode, Opcode::SNop);
    assert_eq!(prog.insts[0].pc, 0);
    assert_eq!(prog.insts[1].opcode, Opcode::Exp);
    assert!(!prog.insts[1].mem_flags().compr);
    assert_eq!(prog.insts[1].src[0].kind(), OperandKind::Vgpr { reg: 4, dwords: 1 });
    assert_eq!(prog.insts[1].src[1].kind(), OperandKind::Vgpr { reg: 5, dwords: 1 });

    // Sparse packed MRT: OSG1 declares ONLY SV_Target2 (UINT) -> `exp mrt0` maps to packed index 0!
    let mut prog_sparse = decode_linear(
        &words_to_bytes(&[w0_pk, w1_pk, w0_exp, w1_exp]),
        DecodeOptions::default(),
    )
    .unwrap();
    let sparse_osg1 = vec![SignatureElement {
        stream: 0,
        semantic: "SV_Target".into(),
        semantic_index: 2,
        system_value: 64,
        component_type: ComponentType::Uint,
        register: 2,
        mask: 0x3,
        rw_mask: 0x3,
    }];
    unpatch_int_mrt_exports(&mut prog_sparse, &sparse_osg1).unwrap();
    assert_eq!(prog_sparse.insts[0].opcode, Opcode::SNop);
    assert!(!prog_sparse.insts[1].mem_flags().compr);

    // Reject pkrtz with VALU modifier (e.g., neg on src0)
    let w1_pk_neg = w1_pk | (1 << 29);
    let mut prog_mod = decode_linear(
        &words_to_bytes(&[w0_pk, w1_pk_neg, w0_exp, w1_exp]),
        DecodeOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        unpatch_int_mrt_exports(&mut prog_mod, &osg1),
        Err(DecodeError::UnpatchableCompressedIntExport { mrt: 0, .. })
    ));

    // Reject 2-pair cross-clobber (2nd pkrtz reads r0 = v0)
    let w0_pk1 = (0x35u32 << 26) | (0x12F << 16) | 1; // v1 = pkrtz(v0, v6)
    let w1_pk1 = 256u32 | ((256 + 6) << 9);
    let w0_exp4 = (0x3Eu32 << 26) | (1 << 11) | (1 << 10) | 0xF;
    let w1_exp4 = 1u32 << 8;
    let mut prog_clob = decode_linear(
        &words_to_bytes(&[w0_pk, w1_pk, w0_pk1, w1_pk1, w0_exp4, w1_exp4]),
        DecodeOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        unpatch_int_mrt_exports(&mut prog_clob, &osg1),
        Err(DecodeError::UnpatchableCompressedIntExport { mrt: 0, .. })
    ));

    // Reject branch landing directly on `exp` between `pkrtz` and `exp` (pc=0: s_cbranch_scc1 +2 -> pc=12=exp)
    let w_br = (0x17Fu32 << 23) | (0x05 << 16) | 2; // next=4, target=4+8=12
    let mut prog_br = decode_linear(
        &words_to_bytes(&[w_br, w0_pk, w1_pk, w0_exp, w1_exp]),
        DecodeOptions::default(),
    )
    .unwrap();
    assert!(matches!(
        unpatch_int_mrt_exports(&mut prog_br, &osg1),
        Err(DecodeError::UnpatchableCompressedIntExport { pc: 12, mrt: 0 })
    ));
}

#[test]
fn review_edge_cases_getpc_lit_scratch_smem_and_far_jumps() {
    // 1. s_getpc_b64 with w0[7:0] == 0xFF is ALWAYS 4 bytes (no phantom literal!)
    let w0_getpc_ff = (0x17Du32 << 23) | (0x1F << 8) | 0xFF;
    let (_, inst) = decode_one_words(&[w0_getpc_ff], DecodeOptions::default());
    assert_eq!(inst.opcode, Opcode::SGetpcB64);
    assert_eq!(inst.len_bytes, 4);

    // 2. decode_src rejects 0xFF when literal is forbidden (SDWA s0_is_sgpr=1 with src0_reg=0xFF; MUBUF soff=0xFF)
    let w0_sdwa = (0x25u32 << 25) | (5 << 17) | (2 << 9) | 0xF9;
    let w1_sdwa_bad = 0xFFu32 | (1 << 23);
    assert_eq!(
        decode_linear(&words_to_bytes(&[w0_sdwa, w1_sdwa_bad]), DecodeOptions::default()).unwrap_err(),
        DecodeError::InvalidOperand { pc: 0, code: 0xFF }
    );
    let w0_mubuf = (0x38u32 << 26) | (0x0Cu32 << 18);
    let w1_mubuf_bad = 0xFFu32 << 24;
    assert_eq!(
        decode_linear(&words_to_bytes(&[w0_mubuf, w1_mubuf_bad]), DecodeOptions::default()).unwrap_err(),
        DecodeError::InvalidOperand { pc: 0, code: 0xFF }
    );

    // 3. SCRATCH saddr=0x7F -> BOTH vaddr=Off AND saddr=Off; saddr=0x7D -> vaddr=Vgpr, saddr=Off
    let w0_scr = (0x37u32 << 26) | (0x0Cu32 << 18) | (1 << 14);
    let w1_7f = (4u32 << 24) | (0x7F << 16) | 2;
    let (_, i7f) = decode_one_words(&[w0_scr, w1_7f], DecodeOptions::default());
    assert_eq!(i7f.src[0].kind(), OperandKind::SpecialReg { reg: SpecialReg::Off, dwords: 1 });
    assert_eq!(i7f.src[2].kind(), OperandKind::SpecialReg { reg: SpecialReg::Off, dwords: 1 });
    let w1_7d = (4u32 << 24) | (0x7D << 16) | 2;
    let (_, i7d) = decode_one_words(&[w0_scr, w1_7d], DecodeOptions::default());
    assert_eq!(i7d.src[0].kind(), OperandKind::Vgpr { reg: 2, dwords: 1 });
    assert_eq!(i7d.src[2].kind(), OperandKind::SpecialReg { reg: SpecialReg::Off, dwords: 1 });

    // 4. SMEM rejects invalid 4-dword sbase (61/62/63) on buffer loads and 62 (m0) on s_load
    for bad in [53u32, 61, 62, 63] {
        let w0 = (0x3Du32 << 26) | (0x08 << 18) | bad;
        assert_eq!(
            decode_linear(&words_to_bytes(&[w0, 125 << 25]), DecodeOptions::default()).unwrap_err(),
            DecodeError::InvalidSmemBase { pc: 0, sbase_field: bad as u8 }
        );
    }
    let w0_m0 = (0x3Du32 << 26) | 62;
    assert_eq!(
        decode_linear(&words_to_bytes(&[w0_m0, 125 << 25]), DecodeOptions::default()).unwrap_err(),
        DecodeError::InvalidSmemBase { pc: 0, sbase_field: 62 }
    );

    // 5. Backward far jump (s_sub_u32 + s_subb_u32 with inline constant 4 -> cycles cleanly back to pc=0!)
    //   0x00: s_cbranch_scc1 +5 (pc=0, next=4, target=4+20=24=0x18: s_endpgm)
    //   0x04: s_getpc_b64 s[0:1] (next=8)
    //   0x08: s_sub_u32 s0, s0, 8 (inline 128+8=136 -> target=8-8=0)
    //   0x0C: s_subb_u32 s1, s1, 0 (inline 128)
    //   0x10: s_setpc_b64 s[0:1]
    //   0x14: 0xFFFF_FFFF (unreachable data)
    //   0x18: s_endpgm
    let loop_words = [
        (0x17Fu32 << 23) | (0x05 << 16) | 5,
        (0x17Du32 << 23) | (0x1F << 8),
        (0b10u32 << 30) | (0x01 << 23) | (136 << 8),
        (0b10u32 << 30) | (0x05 << 23) | (1 << 16) | (128 << 8) | 1,
        (0x17Du32 << 23) | (0x20 << 8),
        0xFFFF_FFFFu32,
        (0x17Fu32 << 23) | (0x01 << 16),
    ];
    let lp = decode_reachable(&words_to_bytes(&loop_words), DecodeOptions::default()).unwrap();
    let pcs: Vec<u32> = lp.insts.iter().map(|i| i.pc).collect();
    assert_eq!(pcs, vec![0x00, 0x04, 0x08, 0x0C, 0x10, 0x18]);

    // 6. Clobbered far jump (intervening s_mov_b32 s0, 0 before s_setpc_b64) stops instead of jumping!
    let clob_words = [
        (0x17Du32 << 23) | (0x1F << 8),
        (0b10u32 << 30) | (148 << 8), // s_add_u32 s0, s0, 20
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1,
        (0x17Du32 << 23) | (0x03 << 8) | 128, // s_mov_b32 s0, 0 (clobber!)
        (0x17Du32 << 23) | (0x20 << 8),       // s_setpc_b64 s[0:1]
        0xFFFF_FFFFu32,                       // NOT decoded because clobbered jump stops!
    ];
    let clob = decode_reachable(&words_to_bytes(&clob_words), DecodeOptions::default()).unwrap();
    assert_eq!(clob.insts.len(), 5);
}

#[test]
fn fuzz_arbitrary_bytes_never_panic() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u8 = || -> u8 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state & 0xFF) as u8
    };
    for case in 0..1000 {
        let len = (case % 64) + 1;
        let bytes: Vec<u8> = (0..len).map(|_| next_u8()).collect();
        let _ = decode_linear(&bytes, DecodeOptions::default());
        let _ = decode_reachable(&bytes, DecodeOptions::default());
    }
}

#[test]
fn decode_special_src_operands_235_to_239() {
    // SOP1 s_mov_b32 s0, <src>: hi9 = 0x17D, sdst = 0, opc = 0x03, ssrc0 = 235..=239.
    let cases = [
        (235u32, SpecialReg::SharedBase, "src_shared_base"),
        (236u32, SpecialReg::SharedLimit, "src_shared_limit"),
        (237u32, SpecialReg::PrivateBase, "src_private_base"),
        (238u32, SpecialReg::PrivateLimit, "src_private_limit"),
        (239u32, SpecialReg::PopsExitingWaveId, "src_pops_exiting_wave_id"),
    ];
    for (code, expected_reg, expected_name) in cases {
        let w0 = (0x17Du32 << 23) | (0x03 << 8) | code;
        let prog = decode_linear(&w0.to_le_bytes(), DecodeOptions::default()).unwrap();
        assert_eq!(prog.insts.len(), 1);
        assert_eq!(prog.insts[0].opcode, Opcode::SMovB32);
        assert_eq!(
            prog.insts[0].src[0].kind(),
            OperandKind::SpecialReg {
                reg: expected_reg,
                dwords: 1,
            }
        );
        assert_eq!(expected_reg.name(), expected_name);
    }
}

#[test]
fn decode_reachable_follows_swappc_in_blob_and_external() {
    // 1. In-blob PC-relative s_swappc_b64 + s_setpc_b64 return:
    //   0x00: s_getpc_b64 s[0:1]          (next = 0x04)
    //   0x04: s_add_u32 s0, s0, 20        (inline 128+20=148 -> target = 0x04 + 20 = 0x18)
    //   0x08: s_addc_u32 s1, s1, 0        (inline 128)
    //   0x0C: s_swappc_b64 s[2:3], s[0:1] (opc=0x21, dst=s2, src0=s0; returns to 0x10)
    //   0x10: s_endpgm
    //   0x14: 0xFFFF_FFFF (unreachable data word between caller and callee!)
    //   0x18: s_nop 0 (callee entry)
    //   0x1C: s_setpc_b64 s[2:3] (callee return)
    let words = [
        (0x17Du32 << 23) | (0x1F << 8),
        (0b10u32 << 30) | (148 << 8),
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1,
        (0x17Du32 << 23) | (2 << 16) | (0x21 << 8),
        (0x17Fu32 << 23) | (0x01 << 16),
        0xFFFF_FFFFu32,
        (0x17Fu32 << 23),
        (0x17Du32 << 23) | (0x20 << 8) | 2,
    ];
    let prog = decode_reachable(&words_to_bytes(&words), DecodeOptions::default()).unwrap();
    let pcs: Vec<u32> = prog.insts.iter().map(|i| i.pc).collect();
    assert_eq!(pcs, vec![0x00, 0x04, 0x08, 0x0C, 0x10, 0x18, 0x1C]);

    // 2. External VS fetch s_swappc_b64 (target in user SGPRs s[0:1], not PC-relative):
    //    decode_reachable continues cleanly to the following instruction!
    let ext_words = [
        (0x17Du32 << 23) | (30 << 16) | (0x21 << 8), // s_swappc_b64 s[30:31], s[0:1]
        (0x17Fu32 << 23) | (0x01 << 16),             // s_endpgm
    ];
    let ext = decode_reachable(&words_to_bytes(&ext_words), DecodeOptions::default()).unwrap();
    assert_eq!(ext.insts.len(), 2);
    assert_eq!(ext.insts[0].opcode, Opcode::SSwappcB64);
    assert_eq!(ext.insts[1].opcode, Opcode::SEndpgm);
}

#[test]
fn resolve_pc_relative_rejects_inverted_scc_clobber_and_dangling_carry_and_handles_sethalt() {
    // 1. Inverted order (`s_addc_u32` BEFORE `s_add_u32`) must NOT resolve!
    //   0x00: s_getpc_b64 s[0:1]
    //   0x04: s_addc_u32 s1, s1, 0
    //   0x08: s_add_u32 s0, s0, 20
    //   0x0C: s_setpc_b64 s[0:1]
    let inverted = [
        (0x17Du32 << 23) | (0x1F << 8),
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1,
        (0b10u32 << 30) | (148 << 8),
        (0x17Du32 << 23) | (0x20 << 8),
    ];
    let inv_prog = decode_linear(&words_to_bytes(&inverted), DecodeOptions::default()).unwrap();
    assert_eq!(
        resolve_pc_relative_target(&inv_prog.insts, 3, &inv_prog.literals),
        None,
        "s_addc_u32 before s_add_u32 must be rejected"
    );

    // 2. Carry/borrow without low-half `s_add_u32`/`s_sub_u32` must NOT resolve!
    let dangling_carry = [
        (0x17Du32 << 23) | (0x1F << 8),
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1,
        (0x17Du32 << 23) | (0x20 << 8),
    ];
    let dc_prog = decode_linear(&words_to_bytes(&dangling_carry), DecodeOptions::default()).unwrap();
    assert_eq!(
        resolve_pc_relative_target(&dc_prog.insts, 2, &dc_prog.literals),
        None,
        "s_addc_u32 without s_add_u32 must be rejected"
    );

    // 3. Intervening SCC-clobbering SALU (`s_add_u32 s4, s4, 1`) between `s_add_u32 s0` and
    //    `s_addc_u32 s1` must NOT resolve!
    let scc_clobber = [
        (0x17Du32 << 23) | (0x1F << 8),
        (0b10u32 << 30) | (148 << 8),                                  // s_add_u32 s0, s0, 20
        (0b10u32 << 30) | (4 << 16) | (129 << 8) | 4,                  // s_add_u32 s4, s4, 1 (clobbers SCC!)
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1,   // s_addc_u32 s1, s1, 0
        (0x17Du32 << 23) | (0x20 << 8),                                // s_setpc_b64 s[0:1]
    ];
    let sc_prog = decode_linear(&words_to_bytes(&scc_clobber), DecodeOptions::default()).unwrap();
    assert_eq!(
        resolve_pc_relative_target(&sc_prog.insts, 4, &sc_prog.literals),
        None,
        "SCC clobber between s_add_u32 and s_addc_u32 must be rejected"
    );

    // 4. Intervening SCC-preserving SALU (`s_mov_b32 s4, 0`) between `s_add_u32` and `s_addc_u32`
    //    STILL resolves cleanly!
    let scc_ok = [
        (0x17Du32 << 23) | (0x1F << 8),                                // pc=0, next=4
        (0b10u32 << 30) | (148 << 8),                                  // s_add_u32 s0, s0, 20 -> target=24
        (0x17Du32 << 23) | (4 << 16) | (0x03 << 8) | 128,              // s_mov_b32 s4, 0 (preserves SCC)
        (0b10u32 << 30) | (0x04 << 23) | (1 << 16) | (128 << 8) | 1,   // s_addc_u32 s1, s1, 0
        (0x17Du32 << 23) | (0x20 << 8),                                // s_setpc_b64 s[0:1]
    ];
    let ok_prog = decode_linear(&words_to_bytes(&scc_ok), DecodeOptions::default()).unwrap();
    assert_eq!(
        resolve_pc_relative_target(&ok_prog.insts, 4, &ok_prog.literals),
        Some(24)
    );

    // 5. `s_sethalt 0` falls through, `s_sethalt 1` stops reachability before trailing garbage.
    let halt_words = [
        (0x17Fu32 << 23) | (0x0D << 16),      // s_sethalt 0 (no-op, continues)
        (0x17Fu32 << 23) | (0x0D << 16) | 1,  // s_sethalt 1 (halts wave -> Flow::Stop)
        0xFFFF_FFFFu32,                       // unreachable trailing data
    ];
    let hp = decode_reachable(&words_to_bytes(&halt_words), DecodeOptions::default()).unwrap();
    assert_eq!(hp.insts.len(), 2);
    assert_eq!(hp.insts[0].opcode, Opcode::SSethalt);
    assert_eq!(hp.insts[1].opcode, Opcode::SSethalt);
}

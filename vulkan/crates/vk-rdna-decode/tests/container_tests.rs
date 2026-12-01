//! Unit and fuzz tests for DXBC, FSSM, FSPX, PSV0, ISG1/OSG1, RDEF, SFI0, and Blob A parsing.

use vk_rdna_decode::*;

fn build_dxbc(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fcc, d) in parts {
        out.extend_from_slice(&fcc.0);
        out.extend_from_slice(&(d.len() as u32).to_le_bytes());
        out.extend_from_slice(d);
    }
    out
}

fn build_sig(elems: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let hdr_and_elems = 8 + 32 * elems.len();
    let mut strings = Vec::new();
    let mut offsets = Vec::new();
    for (name, ..) in elems {
        offsets.push((hdr_and_elems + strings.len()) as u32);
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, (_, sidx, sysv, ctype, reg, mask, rw)) in elems.iter().enumerate() {
        out.extend_from_slice(&0u32.to_le_bytes()); // stream 0
        out.extend_from_slice(&offsets[i].to_le_bytes());
        out.extend_from_slice(&sidx.to_le_bytes());
        out.extend_from_slice(&sysv.to_le_bytes());
        out.extend_from_slice(&ctype.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(*mask);
        out.push(*rw);
        out.extend_from_slice(&[0u8; 6]);
    }
    out.extend_from_slice(&strings);
    out
}

fn build_fssm_ps(db_ctrl: u32, wave32: bool, code: &[u8]) -> Vec<u8> {
    const STAGE_DATA_LEN: usize = 0x14C + 8 * (4 + 10 * 10 * 4);
    let mut payload = 6u64.to_le_bytes().to_vec();
    payload.resize(0x68, 0);
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[slot_off..slot_off + 8].copy_from_slice(&CODE_END_UNSET.to_le_bytes());
    }
    payload.resize(0xB0, 0);
    let rec_off = payload.len() as u64; // 0xB0
    payload[0x30..0x38].copy_from_slice(&rec_off.to_le_bytes());
    let code_off = rec_off + 0x54 + STAGE_DATA_LEN as u64;
    payload.extend_from_slice(&code_off.to_le_bytes());
    payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());
    let flags: u32 = if wave32 { 1 << 5 } else { 0 };
    payload.extend_from_slice(&flags.to_le_bytes());
    payload.resize(rec_off as usize + 0x50, 0);
    payload.extend_from_slice(&(24u32 | (16 << 20)).to_le_bytes()); // 24 VGPRs, 16 SGPRs

    let mut stage_data = vec![0u8; STAGE_DATA_LEN];
    stage_data[0x134..0x138].copy_from_slice(&0x0002u32.to_le_bytes()); // SPI_PS_INPUT_ADDR
    stage_data[0x138..0x13C].copy_from_slice(&db_ctrl.to_le_bytes()); // DB_SHADER_CONTROL
    for mrt in 0..8 {
        let at = 0x14C + mrt * (4 + 10 * 10 * 4);
        stage_data[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    payload.extend_from_slice(&stage_data);
    payload.extend_from_slice(code);

    let mut blob = b"FSSM".to_vec();
    blob.extend_from_slice(&0x101u32.to_le_bytes());
    blob.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    blob.extend_from_slice(&payload);
    blob
}

fn build_xbch_dxil(fssm: &[u8]) -> Vec<u8> {
    let mut comp = vec![0u8; zlib_rs::compress_bound(fssm.len())];
    let (stream, rc) = zlib_rs::compress_slice(&mut comp, fssm, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let mut xbch = b"XBCH".to_vec();
    xbch.extend_from_slice(&3u32.to_le_bytes());
    xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    xbch.extend_from_slice(stream);

    let mut dxil = vec![0u8; 0x18];
    dxil.extend_from_slice(b"XDAT");
    dxil.extend_from_slice(&1u32.to_le_bytes());
    dxil.extend_from_slice(&0x24u32.to_le_bytes());
    let off = (dxil.len() + 12) as u32;
    dxil.extend_from_slice(&0x0Du32.to_le_bytes());
    dxil.extend_from_slice(&off.to_le_bytes());
    dxil.extend_from_slice(&(xbch.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&xbch);
    dxil
}

#[test]
fn fssm_db_shader_control_guards_rec_bounds() {
    let code = 0xBF81_0000u32.to_le_bytes(); // s_endpgm
    let fssm = build_fssm_ps(DB_DEPTH_BEFORE_SHADER, true, &code);
    assert_eq!(fssm_db_shader_control(&fssm), Some(DB_DEPTH_BEFORE_SHADER));
    assert_eq!(fssm_wave_size(&fssm), Some(WaveSize::Wave32));

    // rec < 0x38 MUST return None (even if bytes exist at E + 0x138!)
    for bad_rec in [0u64, 0x10, 0x37] {
        let mut bad = fssm.clone();
        bad[0x40..0x48].copy_from_slice(&bad_rec.to_le_bytes());
        assert_eq!(fssm_db_shader_control(&bad), None);
    }

    // rec == CODE_END_UNSET MUST return None
    let mut unset = fssm.clone();
    unset[0x40..0x48].copy_from_slice(&CODE_END_UNSET.to_le_bytes());
    assert_eq!(fssm_db_shader_control(&unset), None);

    // Overflowing rec MUST return None without panicking
    let mut ovf = fssm.clone();
    ovf[0x40..0x48].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
    assert_eq!(fssm_db_shader_control(&ovf), None);

    // Truncated before E + 0x138 + 4 MUST return None
    assert_eq!(fssm_db_shader_control(&fssm[..0x24D]), None);
    assert_eq!(fssm_db_shader_control(&fssm[..0x40]), None);
}

#[test]
fn parse_dxbc_wrapped_ps_with_signatures_and_sfi0() {
    let code = 0xBF81_0000u32.to_le_bytes();
    let fssm = build_fssm_ps(DB_DEPTH_BEFORE_SHADER, true, &code);
    let dxil = build_xbch_dxil(&fssm);
    let isg1 = build_sig(&[("SV_Position", 0, 1, 3, 0, 0xF, 0xF)]);
    let osg1 = build_sig(&[("SV_Target", 0, 64, 1, 0, 0xF, 0xF)]);
    let sfi0 = ((1u64 << 25) | (1u64 << 26)).to_le_bytes();
    let dxbc = build_dxbc(&[
        (FourCC::ISG1, &isg1),
        (FourCC::OSG1, &osg1),
        (FourCC::SFI0, &sfi0),
        (FourCC::DXIL, &dxil),
    ]);

    let progs = parse_programs(&dxbc).unwrap();
    assert_eq!(progs.len(), 1);
    let p = &progs[0];
    assert_eq!(p.stage, ShaderStage::Ps);
    assert_eq!(p.wave_size, WaveSize::Wave32);
    assert_eq!(p.db_shader_control, Some(DB_DEPTH_BEFORE_SHADER));
    assert!(p.early_depth());
    assert!(!p.exports_depth_or_stencil());
    assert_eq!(p.vgpr_count, 24);
    assert_eq!(p.sgpr_count, 16);
    assert_eq!(p.isg1.len(), 1);
    assert_eq!(p.isg1[0].semantic, "SV_Position");
    assert_eq!(p.osg1.len(), 1);
    assert_eq!(p.osg1[0].component_type, ComponentType::Uint);
    assert!(p.sfi0.unwrap().resource_heap_directly_indexed);
    assert!(p.sfi0.unwrap().sampler_heap_directly_indexed);
    assert_eq!(p.code(), &code);
}

#[test]
fn parse_fspx_compute_and_psv0_mesh_and_shex_rdef() {
    // FSPX v1 compute program: 16x8x1 threads, wave32, RSRC2 with 6 user SGPRs and LDS_SIZE=4 (2048 B = 512 dwords)
    let code = 0xBF81_0000u32.to_le_bytes();
    let mut packet = vec![0u8; 0x1C];
    packet[0x0C..0x0E].copy_from_slice(&16u16.to_le_bytes());
    packet[0x0E..0x10].copy_from_slice(&8u16.to_le_bytes());
    packet[0x10..0x12].copy_from_slice(&1u16.to_le_bytes());
    packet[0x12..0x14].copy_from_slice(&(1u16 << 4).to_le_bytes()); // wave32
    packet[0x14..0x18].copy_from_slice(&3u32.to_le_bytes()); // RSRC1: (3+1)*8 = 32 VGPRs
    let rsrc2: u32 = (6 << 1) | (4 << 15);
    packet[0x18..0x1C].copy_from_slice(&rsrc2.to_le_bytes());
    let mut meta = vec![0u8; 0x18];
    meta[8..12].copy_from_slice(&1u32.to_le_bytes()); // 1 dword of code

    let mut fspx = b"FSPX".to_vec();
    fspx.extend_from_slice(&1u32.to_le_bytes());
    fspx.extend_from_slice(&3u32.to_le_bytes());
    let p_off = 0x10 + 3 * 16;
    let c_off = p_off + packet.len();
    let m_off = c_off + code.len();
    let total = m_off + meta.len();
    fspx.extend_from_slice(&(total as u32).to_le_bytes());
    for (kind, off, len) in [(0u32, p_off, packet.len()), (6, c_off, code.len()), (7, m_off, meta.len())] {
        fspx.extend_from_slice(&kind.to_le_bytes());
        fspx.extend_from_slice(&(off as u32).to_le_bytes());
        fspx.extend_from_slice(&(len as u32).to_le_bytes());
        fspx.extend_from_slice(&0u32.to_le_bytes());
    }
    fspx.extend_from_slice(&packet);
    fspx.extend_from_slice(&code);
    fspx.extend_from_slice(&meta);

    let prog = parse_fspx_program(&fspx).unwrap();
    assert_eq!(prog.stage, ShaderStage::Cs);
    assert_eq!(prog.wave_size, WaveSize::Wave32);
    assert_eq!(prog.user_sgprs, 6);
    assert_eq!(prog.lds_bytes, 4 * 512);
    assert_eq!(prog.lds_dwords(), 4 * 128);
    assert_eq!(prog.vgpr_count, 32);
    assert_eq!(prog.num_threads, [16, 8, 1]);

    // PSV0 mesh + SHEX/RDEF metadata-only DXBC
    let mut psv0 = Vec::new();
    psv0.extend_from_slice(&48u32.to_le_bytes());
    let mut rt = vec![0u8; 48];
    rt[0..4].copy_from_slice(&3072u32.to_le_bytes()); // GroupSharedBytesUsed
    rt[12..14].copy_from_slice(&128u16.to_le_bytes()); // max_vertices
    rt[14..16].copy_from_slice(&64u16.to_le_bytes()); // max_primitives
    rt[24] = 13; // MS
    rt[27] = 2; // triangles
    rt[36..40].copy_from_slice(&128u32.to_le_bytes());
    rt[40..44].copy_from_slice(&1u32.to_le_bytes());
    rt[44..48].copy_from_slice(&1u32.to_le_bytes());
    psv0.extend_from_slice(&rt);

    let mut rdef = vec![0u8; 20];
    rdef[0..4].copy_from_slice(&2u32.to_le_bytes());
    rdef[8..12].copy_from_slice(&5u32.to_le_bytes());
    rdef[16] = 0;
    rdef[17] = 5;
    rdef[18..20].copy_from_slice(&0x4353u16.to_le_bytes()); // CS

    let dxbc = build_dxbc(&[(FourCC::PSV0, &psv0), (FourCC::RDEF, &rdef)]);
    let progs = parse_programs(&dxbc).unwrap();
    assert_eq!(progs.len(), 1);
    assert_eq!(progs[0].stage, ShaderStage::Ms);
    assert_eq!(progs[0].lds_bytes, 3072);
    assert_eq!(progs[0].max_vertices, 128);
    assert_eq!(progs[0].max_primitives, 64);
    assert_eq!(progs[0].rdef.unwrap().cbuffer_count, 2);
}

#[test]
fn blob_a_cb_target_mask_vs_and_mesh() {
    for (size, shift) in [(380usize, 0usize), (464usize, 84usize)] {
        let mut blob = vec![0u8; size];
        blob[0..4].copy_from_slice(&(0x4005_D808u32).to_le_bytes());
        blob[0x78 + shift..0x7C + shift].copy_from_slice(&0x0FFFu32.to_le_bytes()); // CB_SHADER_MASK
        blob[0x7C + shift..0x80 + shift].copy_from_slice(&0x00CC_0010u32.to_le_bytes()); // CB_COLOR_CONTROL (MODE=1)
        blob[0xCC + shift..0xD0 + shift].copy_from_slice(&0x00FFu32.to_le_bytes()); // CB_TARGET_MASK
        let b = decode_blob_a_blend(&blob).unwrap();
        assert_eq!(b.target_mask, 0x00FF);
        assert_eq!(b.mrt_write_mask(0), 0xF);
        assert_eq!(b.mrt_write_mask(2), 0x0);

        // CB_DISABLE (MODE [6:4] == 0) forces effective target_mask to 0!
        blob[0x7C + shift..0x80 + shift].copy_from_slice(&0x00CC_0000u32.to_le_bytes());
        let b_dis = decode_blob_a_blend(&blob).unwrap();
        assert!(b_dis.is_cb_disabled());
        assert_eq!(b_dis.target_mask, 0);
    }
    assert_eq!(effective_cb_target_mask(0xF, 0x10, 0x5), 0x5);
    assert_eq!(effective_cb_target_mask(0xF, 0x00, 0x5), 0x0);
    assert_eq!(mrt_nibble(0x00A5_1234, 1), 0x3);
}

#[test]
fn blob_a_ps_input_addr_vs_and_mesh() {
    for (size, shift) in [(388usize, 0usize), (464usize, 84usize)] {
        let mut blob = vec![0u8; size];
        blob[0..4].copy_from_slice(&0x4005_D808u32.to_le_bytes());
        // Zero word falls back cleanly to None for minimal synthetic blobs.
        assert_eq!(vk_rdna_decode::decode_blob_a_ps_input_addr(&blob), None);

        // PERSP_CENTER (bit 1) | POS_FIXED_PT (bit 15) = 0x8002.
        blob[0x58 + shift..0x5C + shift].copy_from_slice(&0x8002u32.to_le_bytes());
        assert_eq!(
            vk_rdna_decode::decode_blob_a_ps_input_addr(&blob),
            Some(0x8002)
        );

        // Reserved upper bits [31:16] must be rejected.
        blob[0x58 + shift..0x5C + shift].copy_from_slice(&0x0001_8002u32.to_le_bytes());
        assert_eq!(vk_rdna_decode::decode_blob_a_ps_input_addr(&blob), None);
    }
}

#[test]
fn xbch_decompression_bombs_and_pal_psv0_mesh_3d_threads() {
    // 1. XBCH decompression bomb: unpacked > 16 MiB rejected immediately
    let mut bomb_hdr = b"XBCH".to_vec();
    bomb_hdr.extend_from_slice(&3u32.to_le_bytes());
    bomb_hdr.extend_from_slice(&4u64.to_le_bytes());
    bomb_hdr.extend_from_slice(&(32u64 << 20).to_le_bytes());
    bomb_hdr.extend_from_slice(&[0x78, 0x9C, 0x03, 0x00]);
    let mut dxil = vec![0u8; 0x18];
    dxil.extend_from_slice(b"XDAT");
    dxil.extend_from_slice(&1u32.to_le_bytes());
    dxil.extend_from_slice(&0x24u32.to_le_bytes());
    let off = (dxil.len() + 12) as u32;
    dxil.extend_from_slice(&0x0Du32.to_le_bytes());
    dxil.extend_from_slice(&off.to_le_bytes());
    dxil.extend_from_slice(&(bomb_hdr.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&bomb_hdr);
    assert!(parse_programs(&build_dxbc(&[(FourCC::DXIL, &dxil)])).is_err());

    // 2. XBCH oversized inflated stream (stated size smaller than actual inflated output)
    let raw = vec![0xAAu8; 64];
    let mut comp = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (stream, rc) = zlib_rs::compress_slice(&mut comp, &raw, zlib_rs::DeflateConfig::new(6));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let mut bad_xbch = b"XBCH".to_vec();
    bad_xbch.extend_from_slice(&3u32.to_le_bytes());
    bad_xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
    bad_xbch.extend_from_slice(&32u64.to_le_bytes()); // lies: 32 < 64
    bad_xbch.extend_from_slice(stream);
    let mut dxil2 = vec![0u8; 0x18];
    dxil2.extend_from_slice(b"XDAT");
    dxil2.extend_from_slice(&1u32.to_le_bytes());
    dxil2.extend_from_slice(&0x24u32.to_le_bytes());
    let off2 = (dxil2.len() + 12) as u32;
    dxil2.extend_from_slice(&0x0Du32.to_le_bytes());
    dxil2.extend_from_slice(&off2.to_le_bytes());
    dxil2.extend_from_slice(&(bad_xbch.len() as u32).to_le_bytes());
    dxil2.extend_from_slice(&bad_xbch);
    assert_eq!(
        parse_programs(&build_dxbc(&[(FourCC::DXIL, &dxil2)])).unwrap_err(),
        ContainerError::ZlibFailed
    );

    // 3. PAL stage descriptors (2-record GS+VS table at 0x100, stride 0x88)
    let mut pal_blob = vec![0u8; 0x220];
    pal_blob[0..4].copy_from_slice(b"FSSM");
    let tag_gs: u64 = 0x0000_00C0_0002_0203; // api=2(gs), hw=3(gs)
    let tag_vs: u64 = 0x0000_00C0_0002_0004; // api=0(vs), hw=4(vs)
    pal_blob[0x100..0x108].copy_from_slice(&tag_gs.to_le_bytes());
    pal_blob[0x188..0x190].copy_from_slice(&tag_vs.to_le_bytes());
    let descs = fssm_pal_stages(&pal_blob);
    assert_eq!(descs.len(), 2);
    assert_eq!((descs[0].api_stage, descs[0].hardware_id), (Some(ShaderStage::Gs), 3));
    assert_eq!((descs[1].api_stage, descs[1].hardware_id), (Some(ShaderStage::Vs), 4));

    // 4. PSV0 input_elements parsing (with string table and interpolation mode)
    let mut psv0_ps = Vec::new();
    psv0_ps.extend_from_slice(&36u32.to_le_bytes()); // rt_size = 36
    let mut rt_ps = vec![0u8; 36];
    rt_ps[24] = 0; // PS
    rt_ps[28] = 1; // 1 input element
    psv0_ps.extend_from_slice(&rt_ps);
    psv0_ps.extend_from_slice(&0u32.to_le_bytes()); // 0 resources
    let str_tbl = b"\0TEXCOORD\0";
    psv0_ps.extend_from_slice(&(str_tbl.len() as u32).to_le_bytes());
    psv0_ps.extend_from_slice(str_tbl);
    psv0_ps.extend_from_slice(&0u32.to_le_bytes()); // 0 semantic indices
    psv0_ps.extend_from_slice(&16u32.to_le_bytes()); // esz = 16
    let mut elem = [0u8; 16];
    elem[0..4].copy_from_slice(&1u32.to_le_bytes()); // name offset 1 -> "TEXCOORD"
    elem[8] = 1; // rows
    elem[9] = 2; // start_row
    elem[10] = 4; // cols=4, start_col=0
    elem[11] = 0; // kind
    elem[12] = 3; // float
    elem[13] = 2; // linear interp mode
    psv0_ps.extend_from_slice(&elem);
    let parsed_psv = parse_psv0(&psv0_ps).unwrap();
    assert_eq!(parsed_psv.input_elements.len(), 1);
    assert_eq!(parsed_psv.input_elements[0].name, "TEXCOORD");
    assert_eq!(parsed_psv.input_elements[0].interp_mode, 2);

    // 5. FSSM Mesh + PSV0 3D num_threads override: PSV0 [8, 4, 2] MUST win over FSSM flat [64, 1, 1]!
    const MS_STAGE_LEN: usize = 0x45C;
    let code = 0xBF81_0000u32.to_le_bytes();
    let mut payload = 6u64.to_le_bytes().to_vec();
    payload.resize(0x68, 0);
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[slot_off..slot_off + 8].copy_from_slice(&CODE_END_UNSET.to_le_bytes());
    }
    payload.resize(0xB0, 0);
    let rec_off = payload.len() as u64;
    payload[0x48..0x50].copy_from_slice(&rec_off.to_le_bytes());
    let code_off = rec_off + 0x54 + MS_STAGE_LEN as u64;
    payload.extend_from_slice(&code_off.to_le_bytes());
    payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
    payload.resize(rec_off as usize + 0x4C, 0);
    payload.extend_from_slice(&1024u32.to_le_bytes()); // record+0x4C lds_bytes
    payload.extend_from_slice(&16u32.to_le_bytes()); // regs
    let mut stage_ms = vec![0u8; MS_STAGE_LEN];
    stage_ms[0x448..0x450].copy_from_slice(&[64, 0, 128, 0, 64, 0, 10, 2]); // flat 64 lanes
    payload.extend_from_slice(&stage_ms);
    payload.extend_from_slice(&code);
    let mut fssm_ms = b"FSSM".to_vec();
    fssm_ms.extend_from_slice(&0x101u32.to_le_bytes());
    fssm_ms.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm_ms.extend_from_slice(&payload);

    let mut psv0_ms = Vec::new();
    psv0_ms.extend_from_slice(&48u32.to_le_bytes());
    let mut rt_ms = vec![0u8; 48];
    rt_ms[0..4].copy_from_slice(&2048u32.to_le_bytes());
    rt_ms[12..14].copy_from_slice(&128u16.to_le_bytes());
    rt_ms[14..16].copy_from_slice(&64u16.to_le_bytes());
    rt_ms[24] = 13;
    rt_ms[27] = 2;
    rt_ms[36..40].copy_from_slice(&8u32.to_le_bytes());
    rt_ms[40..44].copy_from_slice(&4u32.to_le_bytes());
    rt_ms[44..48].copy_from_slice(&2u32.to_le_bytes());
    psv0_ms.extend_from_slice(&rt_ms);

    let dxbc_ms = build_dxbc(&[(FourCC::PSV0, &psv0_ms), (FourCC::FSSM, &fssm_ms)]);
    let progs = parse_programs(&dxbc_ms).unwrap();
    assert_eq!(progs.len(), 1);
    assert_eq!(progs[0].stage, ShaderStage::Ms);
    assert_eq!(progs[0].num_threads, [8, 4, 2]);
    assert_eq!(progs[0].lds_bytes, 2048);
}

#[test]
fn fuzz_malformed_containers_never_panic() {
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u8 = || -> u8 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u8
    };
    let prefixes: [&[u8]; 5] = [b"DXBC", b"FSSM", b"FSPX", b"", b"\x00\xD8\x05\x40"];
    for case in 0..1000 {
        let pfx = prefixes[case % prefixes.len()];
        let extra = case % 128;
        let mut buf = pfx.to_vec();
        for _ in 0..extra {
            buf.push(next_u8());
        }
        let _ = parse_programs(&buf);
        let _ = fssm_db_shader_control(&buf);
        let _ = fssm_wave_size(&buf);
        let _ = fssm_pal_stages(&buf);
        let _ = decode_blob_a_blend(&buf);
        let _ = decode_blob_a_depth_raster(&buf);
    }
}

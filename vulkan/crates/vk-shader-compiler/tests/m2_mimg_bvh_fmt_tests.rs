#![forbid(unsafe_code)]

//! M2 end-to-end tests: `MIMG` texture ops, bindless Set 0 (`0..=29`) + `R64ui` Binding 29
//! 64-bit atomics, `BVH4` ray intersection (`BOX16`/`BOX32`/`TRI0..3`), and formatted
//! `MUBUF`/`MTBUF` (including `3b9060496` dynamic `R32_UINT` format channel).

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{ShaderStage as DecodeStage, WaveSize as DecodeWave};
use vk_shader_compiler::compile_program_with_header;
use vk_spv_emit::constants::{cap, dec, op};
use vk_spv_interp::{DispatchEnv, ImageData, InterpConfig, run_compute};
use vk_spv_ir::{
    DescriptorHashMode, ImageFormat, ShaderStage, StageSubgroupGuarantee, TargetCaps,
    WaveLoweringMode, WaveSize,
};

fn strict_cfg(sg: u32) -> InterpConfig {
    InterpConfig {
        subgroup_size: sg,
        check_workgroup_races: true,
        trap_on_poison_store: true,
        ..Default::default()
    }
}

fn has_opcode(words: &[u32], opcode: u16) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == opcode {
            return true;
        }
        i += wc;
    }
    false
}

fn has_capability(words: &[u32], cap_id: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == op::CAPABILITY && wc >= 2 && words[i + 1] == cap_id {
            return true;
        }
        i += wc;
    }
    false
}

fn has_decoration(words: &[u32], deco_id: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == op::DECORATE && wc >= 3 && words[i + 2] == deco_id {
            return true;
        }
        i += wc;
    }
    false
}

/// Builds an inline-tagged 8-dword T# (`dword 6` `0xA` tag, `w3[31]=1`) pointing to `idx`
/// with format `fmt` and `kind` mask (sampled 2D = bit 0, storage 2D = bit 8).
fn tagged_tsharp_2d(idx: u32, fmt: u32, kind_mask: u32) -> [u32; 8] {
    let w1 = (fmt & 0x1FF) << 20;
    let w3 = 0x8000_0000; // TYPE >= 8
    let w6 = (0xAu32 << 28)
        | (((kind_mask >> 8) & 0x1F) << 23)
        | ((kind_mask & 0x7F) << 16)
        | (idx & 0xFFFF);
    [0, w1, 0, w3, 0, 0, w6, 0]
}

fn fnv1a_8(words: &[u32; 8]) -> u32 {
    let mut h = 2_166_136_261u32;
    for &w in words {
        h ^= w;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// Builds a Set 0 Binding 2 open-addressed descriptor hash table (`{ mask, entries[] }`)
/// holding `(key, index, kind)` records.
fn build_desc_table(entries: &[([u32; 8], u32, u32)]) -> Vec<u8> {
    let cap_slots = 16u32;
    let mask = cap_slots - 1;
    let mut table = vec![0u32; 1 + (cap_slots as usize) * 10];
    table[0] = mask;
    for &(key, idx, kind) in entries {
        let mut slot = fnv1a_8(&key) & mask;
        loop {
            let base = 1 + (slot as usize) * 10;
            if table[base + 9] == 0 {
                table[base..base + 8].copy_from_slice(&key);
                table[base + 8] = idx;
                table[base + 9] = kind;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    let mut bytes = Vec::with_capacity(table.len() * 4);
    for w in table {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

// ---------------------------------------------------------------------------
// 1. MIMG sample / gather4 / load / partial store RMW / resinfo / get_lod / NonUniform
// ---------------------------------------------------------------------------

#[test]
fn test_mimg_sample_load_store_rmw_resinfo_and_non_uniform_split_halves() {
    // Compute shader:
    // - s[0:1] = output PSB addr
    // - s[4:11] = tagged 2D T# (idx=1, fmt=77 RGBA32F, sampled|storage 2D)
    // - s[12:15] = S# sampler (looked up in Binding 2 -> sampler idx 2)
    // Tests: image_load, image_store (partial dmask:0x5 RMW!), image_get_resinfo,
    //        image_sample_lz, image_gather4, image_sample_o (with --texel-offset-fallback).
    let asm = r#"
        v_mov_b32 v1, 1
        v_mov_b32 v2, 0
        image_load v[4:7], v[1:2], s[4:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_mov_b32 v8, 0x41200000
        v_mov_b32 v9, 0x41a00000
        image_store v[8:9], v[1:2], s[4:11] dmask:0x5 dim:SQ_RSRC_IMG_2D
        v_mov_b32 v10, 0
        image_get_resinfo v[12:15], v10, s[4:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_mov_b32 v16, 0.25
        v_mov_b32 v17, 0.25
        image_sample_lz v[20:23], v[16:17], s[4:11], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D
        image_gather4 v[24:27], v[16:17], s[4:11], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D
        v_mov_b32 v28, 0x00000101
        image_sample_o v[29:32], v[28:30], s[4:11], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D
        s_cmp_eq_u32 s3, 0
        v_mov_b32 v33, 0
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s20, vcc_lo
        global_store_dwordx4 v33, v[4:7], s[0:1] offset:0
        global_store_dwordx4 v33, v[12:15], s[0:1] offset:16
        global_store_dwordx4 v33, v[20:23], s[0:1] offset:32
        s_mov_b32 exec_lo, s20
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);

    // Compile under Native AND SplitHalves (with --texel-offset-fallback) and validate both!
    let mut caps = caps_cs(32);
    caps.subgroup_compute = StageSubgroupGuarantee::Exact(32);
    let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    key.descriptor_hash = DescriptorHashMode::Fnv1a;
    key.texel_offset_fallback = true;
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile mimg cs");
    validate_spirv(&compiled.spirv, "mimg_cs_native");
    assert!(has_decoration(&compiled.spirv, dec::NON_UNIFORM));
    assert!(!compiled.manifest.uses_int64);

    let caps_sh = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(64),
        ..Default::default()
    };
    let mut key_sh = caps_sh.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    key_sh.wave_mode = WaveLoweringMode::SplitHalves;
    let comp_sh = compile_program_with_header(&decoded, &hdr, &key_sh).expect("compile split_halves");
    validate_spirv(&comp_sh.spirv, "mimg_cs_split_halves");
    assert!(has_decoration(&comp_sh.spirv, dec::NON_UNIFORM));

    // Semantic execution in vk-spv-interp!
    let out_va: u64 = 0x1_0000_0000;
    let tsharp = tagged_tsharp_2d(1, 77, (1 << 0) | (1 << 8));
    let ssamp = [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    let samp_key = [ssamp[0], ssamp[1], ssamp[2], ssamp[3], u32::MAX, u32::MAX, u32::MAX, u32::MAX];
    let desc_tab = build_desc_table(&[(samp_key, 2, 1)]);

    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    for (i, &w) in tsharp.iter().enumerate() {
        put_u32(&mut pc, (4 + i) * 4, w);
    }
    for (i, &w) in ssamp.iter().enumerate() {
        put_u32(&mut pc, (12 + i) * 4, w);
    }

    let mut sampled_img = ImageData::new_2d_rgba32f(4, 4);
    sampled_img.mip_levels = 3;
    // Texel (1, 0) = (1.5, 2.5, 3.5, 4.5)
    sampled_img.texels[1] = [
        1.5f32.to_bits() as u64,
        2.5f32.to_bits() as u64,
        3.5f32.to_bits() as u64,
        4.5f32.to_bits() as u64,
    ];
    let mut storage_img = sampled_img.clone();
    // Pre-populate storage texel (1, 0) = (1.0, 2.0, 3.0, 4.0) so partial dmask:0x5 RMW must
    // overwrite R=10.0, B=20.0 while PRESERVING G=2.0 and A=4.0!
    storage_img.texels[1] = [
        1.0f32.to_bits() as u64,
        2.0f32.to_bits() as u64,
        3.0f32.to_bits() as u64,
        4.0f32.to_bits() as u64,
    ];

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 64])
        .with_storage_buffer(0, 2, desc_tab)
        .with_image(0, 0, 1, sampled_img)
        .with_image(0, 8, 1, storage_img);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp mimg cs");
    let mem = &res.memory.psb_buffers[0];
    // image_load(1, 0) returned (1.5, 2.5, 3.5, 4.5)
    assert_eq!(f32::from_bits(mem.read_u32(0).unwrap()), 1.5);
    assert_eq!(f32::from_bits(mem.read_u32(4).unwrap()), 2.5);
    assert_eq!(f32::from_bits(mem.read_u32(8).unwrap()), 3.5);
    assert_eq!(f32::from_bits(mem.read_u32(12).unwrap()), 4.5);
    // image_get_resinfo returned (width=4, height=4, 0, levels=3)
    assert_eq!(mem.read_u32(16), Some(4));
    assert_eq!(mem.read_u32(20), Some(4));
    assert_eq!(mem.read_u32(28), Some(3));
    // Partial image_store dmask:0x5 RMW wrote R=10.0, B=20.0 and PRESERVED G=2.0, A=4.0!
    let after_img = res.memory.images.get(&(0, 8, 1)).unwrap();
    assert_eq!(f32::from_bits(after_img.texels[1][0] as u32), 10.0);
    assert_eq!(f32::from_bits(after_img.texels[1][1] as u32), 2.0);
    assert_eq!(f32::from_bits(after_img.texels[1][2] as u32), 20.0);
    assert_eq!(f32::from_bits(after_img.texels[1][3] as u32), 4.0);

    // Also test implicit-LOD image_sample + image_get_lod in Fragment shader!
    let ps_asm = r#"
        v_mov_b32 v4, 0.25
        v_mov_b32 v5, 0.25
        image_sample v[6:9], v[4:5], s[4:11], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D
        image_get_lod v[10:11], v[4:5], s[4:11], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D
        exp mrt0 v6, v7, v10, v11 done vm
        s_endpgm
    "#;
    let (ps_code, ps_dec) = decode_asm(ps_asm, DecodeWave::Wave32);
    let ps_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &ps_code, 1);
    let ps_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let ps_comp = compile_program_with_header(&ps_dec, &ps_hdr, &ps_key).expect("compile mimg ps");
    validate_spirv(&ps_comp.spirv, "mimg_ps_implicit_and_get_lod");
    assert!(has_opcode(&ps_comp.spirv, op::IMAGE_SAMPLE_IMPLICIT_LOD));
    assert!(has_opcode(&ps_comp.spirv, op::IMAGE_QUERY_LOD));
}

// ---------------------------------------------------------------------------
// 2. Image Atomics: 32-bit R32ui Binding 4 AND 64-bit R64ui Binding 29
// ---------------------------------------------------------------------------

#[test]
fn test_mimg_image_atomic_32bit_and_r64ui_binding29() {
    // 4 lanes each add:
    // - 32-bit atomic add (+10) to 2D R32ui image (idx 1) at (0, 0)
    // - 64-bit atomic add (+1) to 2D R64ui Binding 29 image (idx 2) at (0, 0)
    let asm = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        v_mov_b32 v4, 10
        image_atomic_add v4, v[1:2], s[4:11] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
        v_mov_b32 v6, 1
        v_mov_b32 v7, 0
        image_atomic_add v[6:7], v[1:2], s[12:19] dmask:0x3 dim:SQ_RSRC_IMG_2D glc
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile img atomics");
    validate_spirv(&compiled.spirv, "mimg_atomics_r32ui_and_r64ui");
    assert!(has_opcode(&compiled.spirv, op::IMAGE_TEXEL_POINTER));
    assert!(has_capability(&compiled.spirv, cap::INT64));
    assert!(has_capability(&compiled.spirv, cap::INT64_ATOMICS));
    assert!(has_capability(&compiled.spirv, cap::INT64_IMAGE_EXT));

    let t32 = tagged_tsharp_2d(1, 20, 1 << 8); // 32_UINT, storage 2D
    let t64 = tagged_tsharp_2d(2, 62, 1 << 8); // 32_32_UINT (64-bit!), storage 2D
    let mut pc = vec![0u8; 160];
    for (i, &w) in t32.iter().enumerate() {
        put_u32(&mut pc, (4 + i) * 4, w);
    }
    for (i, &w) in t64.iter().enumerate() {
        put_u32(&mut pc, (12 + i) * 4, w);
    }

    let mut img32 = ImageData::new(4, 4, 1, ImageFormat::R32ui);
    img32.texels[0][0] = 100;
    let mut img64 = ImageData::new(4, 4, 1, ImageFormat::R64ui);
    img64.texels[0][0] = 0x0000_0001_FFFF_FFFEu64;

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_image(0, 4, 1, img32)
        .with_image(0, 29, 2, img64);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp img atomics");
    assert_eq!(res.memory.images[&(0, 4, 1)].texels[0][0], 100 + 4 * 10);
    assert_eq!(
        res.memory.images[&(0, 29, 2)].texels[0][0],
        0x0000_0002_0000_0002u64
    );
}

// ---------------------------------------------------------------------------
// 3. BVH4 Ray Tracing (image_bvh_intersect_ray & image_bvh64_intersect_ray)
// ---------------------------------------------------------------------------

#[test]
fn test_bvh4_box32_sort_tri_hit_miss_and_bad_ray() {
    // Lane 0: BOX32 hit with sort (child 0 at t=5..6, child 1 at t=1..2 -> sorted [child1, child0, miss, miss])
    // Lane 1: TRI0 hit (triangle at z=2.0, ray (0.25, 0.25, 0) dir (0, 0, 1) -> T/det == 2.0)
    // Lane 2: TRI0 miss (ray misses triangle -> T == +inf)
    // Lane 3: Bad ray (NaN origin -> (inf, 1.0, 0.0, 0.0))
    let asm = r#"
        v_lshlrev_b32 v20, 6, v0
        global_load_dwordx4 v[4:7], v20, s[0:1] offset:0
        global_load_dwordx4 v[8:11], v20, s[0:1] offset:16
        global_load_dwordx4 v[12:15], v20, s[0:1] offset:32
        s_waitcnt vmcnt(0)
        image_bvh64_intersect_ray v[16:19], v[4:15], s[4:7]
        v_lshlrev_b32 v21, 4, v0
        global_store_dwordx4 v21, v[16:19], s[2:3]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile bvh64");
    validate_spirv(&compiled.spirv, "bvh64_intersect_ray");
    assert!(!compiled.manifest.uses_int64);

    // Prepare BVH memory at VA 0x2_0000_0000 (256-byte aligned).
    let bvh_base: u64 = 0x2_0000_0000;
    let mut bvh_mem = vec![0u8; 512];

    // Node 0 (offset 0, type 5 = BOX32):
    //   child 0 = 0x100 (box [0,0,5]..[1,1,6]), child 1 = 0x200 (box [0,0,1]..[1,1,2]),
    //   child 2 = 0xFFFFFFFF, child 3 = 0xFFFFFFFF.
    put_u32(&mut bvh_mem, 0, 0x100);
    put_u32(&mut bvh_mem, 4, 0x200);
    put_u32(&mut bvh_mem, 8, u32::MAX);
    put_u32(&mut bvh_mem, 12, u32::MAX);
    let box0 = [0.0f32, 0.0, 5.0, 1.0, 1.0, 6.0];
    let box1 = [0.0f32, 0.0, 1.0, 1.0, 1.0, 2.0];
    for (i, &v) in box0.iter().enumerate() {
        put_u32(&mut bvh_mem, 16 + i * 4, v.to_bits());
    }
    for (i, &v) in box1.iter().enumerate() {
        put_u32(&mut bvh_mem, 40 + i * 4, v.to_bits());
    }

    // Node 1 (offset 128 -> node_id = (128 >> 3) | 0 = 16, type 0 = TRI0):
    //   v0 = (0, 0, 2), v1 = (1, 0, 2), v2 = (0, 1, 2), triangle_id word at +60 = 0x09 (b_i=v, b_j=w).
    let tri_verts = [
        0.0f32, 0.0, 2.0, // v0
        1.0, 0.0, 2.0, // v1
        0.0, 1.0, 2.0, // v2
    ];
    for (i, &v) in tri_verts.iter().enumerate() {
        put_u32(&mut bvh_mem, 128 + i * 4, v.to_bits());
    }
    put_u32(&mut bvh_mem, 128 + 60, 0x0000_0009);

    // Input rays (64 bytes per lane = 12 dwords + 4 padding).
    let rays_va: u64 = 0x1_0000_0000;
    let out_va: u64 = 0x1_0001_0000;
    let mut rays = vec![0u8; 4 * 64];
    let write_ray = |buf: &mut [u8], lane: usize, node: u64, tmax: f32, org: [f32; 3], dir: [f32; 3]| {
        let base = lane * 64;
        put_u64(buf, base, node);
        put_u32(buf, base + 8, tmax.to_bits());
        for i in 0..3 {
            put_u32(buf, base + 12 + i * 4, org[i].to_bits());
            put_u32(buf, base + 24 + i * 4, dir[i].to_bits());
            let inv = if dir[i] == 0.0 { f32::INFINITY } else { 1.0 / dir[i] };
            put_u32(buf, base + 36 + i * 4, inv.to_bits());
        }
    };
    write_ray(&mut rays, 0, 5, 10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]); // BOX32
    write_ray(&mut rays, 1, 16, 10.0, [0.25, 0.25, 0.0], [0.0, 0.0, 1.0]); // TRI0 hit
    write_ray(&mut rays, 2, 16, 10.0, [2.0, 2.0, 0.0], [0.0, 0.0, 1.0]); // TRI0 miss
    write_ray(&mut rays, 3, 16, 10.0, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]); // bad ray

    // 4-SGPR BVH descriptor: base40 = bvh_base >> 8, sort_en = bit 31 of d1.
    let base40 = bvh_base >> 8;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, rays_va);
    put_u64(&mut pc, 8, out_va);
    put_u32(&mut pc, 16, base40 as u32);
    put_u32(&mut pc, 20, ((base40 >> 32) as u32 & 0xFF) | 0x8000_0000);

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(rays_va, rays)
        .with_psb(out_va, vec![0u8; 4 * 16])
        .with_psb(bvh_base, bvh_mem);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp bvh64");
    let out = &res.memory.psb_buffers[1];

    // Lane 0: BOX32 sorted -> closer child 0x200 comes first, then 0x100, then misses!
    assert_eq!(out.read_u32(0), Some(0x200));
    assert_eq!(out.read_u32(4), Some(0x100));
    assert_eq!(out.read_u32(8), Some(u32::MAX));
    assert_eq!(out.read_u32(12), Some(u32::MAX));

    // Lane 1: TRI0 hit -> t = T/det == 2.0, b_i/det == 0.25, b_j/det == 0.25!
    let t_num = f32::from_bits(out.read_u32(16).unwrap());
    let det = f32::from_bits(out.read_u32(20).unwrap());
    let bi = f32::from_bits(out.read_u32(24).unwrap());
    let bj = f32::from_bits(out.read_u32(28).unwrap());
    assert!(det.abs() > 0.0);
    assert!((t_num / det - 2.0).abs() < 1e-5);
    assert!((bi / det - 0.25).abs() < 1e-5);
    assert!((bj / det - 0.25).abs() < 1e-5);

    // Lane 2: TRI0 miss -> |T| == inf!
    let miss_t = f32::from_bits(out.read_u32(32).unwrap());
    assert!(miss_t.is_infinite());

    // Lane 3: Bad ray -> (inf, 1.0, 0.0, 0.0)!
    assert!(f32::from_bits(out.read_u32(48).unwrap()).is_infinite());
    assert_eq!(f32::from_bits(out.read_u32(52).unwrap()), 1.0);
    assert_eq!(f32::from_bits(out.read_u32(56).unwrap()), 0.0);
    assert_eq!(f32::from_bits(out.read_u32(60).unwrap()), 0.0);
}

// ---------------------------------------------------------------------------
// 4. Formatted MUBUF / MTBUF & 3b9060496 Dynamic R32_UINT Format Channel
// ---------------------------------------------------------------------------

#[test]
fn test_formatted_mubuf_mtbuf_and_3b9060496_dynamic_r32_uint() {
    // Tests:
    // - s[4:7]: dynamic MUBUF V# with FORMAT=20 (32_UINT), DST_SEL=(4,5,6,7) -> all 4 channels
    //   must repeat channel 0 with ALL 32 BITS intact (0xDEADBEEF, commit 3b9060496!).
    // - s[8:11]: dynamic MUBUF V# with FORMAT=56 (8_8_8_8_UNORM), DST_SEL=XYZW -> exact UNORM8!
    // - s[12:15]: invalid V# with TYPE=2 (w3 = 0x8000_0000) -> SQ_RSRC_BUF.TYPE==0 guard yields 0!
    // - s[16:19]: 1-byte buffer_store_format_x (FORMAT=5, 8_UINT) at byte offset 1 -> preserves
    //   neighbour bytes 0, 2, 3 via atomic AND/OR RMW!
    // - tbuffer_load_format_xyzw with explicit format:[BUF_FMT_16_16_16_16_FLOAT] (code 71)
    let asm = r#"
        v_mov_b32 v1, 0
        buffer_load_format_xyzw v[4:7], v1, s[4:7], 0 offen
        buffer_load_format_xyzw v[8:11], v1, s[8:11], 0 offen
        buffer_load_format_x v12, v1, s[12:15], 0 offen
        v_mov_b32 v13, 1
        v_mov_b32 v14, 0xAB
        buffer_store_format_x v14, v13, s[16:19], 0 offen
        tbuffer_load_format_xyzw v[16:19], v1, s[20:23], 0 format:[BUF_FMT_16_16_16_16_FLOAT] offen
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s24, vcc_lo
        global_store_dwordx4 v1, v[4:7], s[0:1] offset:0
        global_store_dwordx4 v1, v[8:11], s[0:1] offset:16
        global_store_dword v1, v12, s[0:1] offset:32
        global_store_dwordx4 v1, v[16:19], s[0:1] offset:48
        s_mov_b32 exec_lo, s24
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile fmt buf");
    validate_spirv(&compiled.spirv, "formatted_mubuf_mtbuf_3b9060496");
    assert!(
        !compiled.manifest.uses_int64,
        "formatted buffers must emit ZERO Int64 capability!"
    );

    let out_va: u64 = 0x1_0000_0000;
    let src_va: u64 = 0x1_0001_0000;
    let rmw_va: u64 = 0x1_0002_0000;

    let mut src_mem = vec![0u8; 64];
    put_u32(&mut src_mem, 0, 0xDEAD_BEEF); // for 32_UINT
    put_u32(&mut src_mem, 16, 0xFF80_4000); // UNORM8: (0, 64, 128, 255)
    // 4× f16 at offset 32: (1.0=0x3C00, -2.0=0xC000, 0.5=0x3800, 4.0=0x4400)
    put_u32(&mut src_mem, 32, (0xC000u32 << 16) | 0x3C00);
    put_u32(&mut src_mem, 36, (0x4400u32 << 16) | 0x3800);

    let mut rmw_mem = vec![0u8; 16];
    put_u32(&mut rmw_mem, 0, 0x4433_2211); // byte 1 (0x22) -> 0xAB, others kept -> 0x4433_AB11!

    let make_vsharp = |va: u64, num_rec: u32, fmt: u32, dst_sel: u32, type_bits: u32| -> [u32; 4] {
        [
            va as u32,
            (va >> 32) as u32 & 0xFFFF,
            num_rec,
            (type_bits << 30) | ((fmt & 0x7F) << 12) | (dst_sel & 0xFFF),
        ]
    };
    let sel_xyzw = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let v_r32u = make_vsharp(src_va, 16, 20, sel_xyzw, 0);
    let v_unorm8 = make_vsharp(src_va + 16, 16, 56, sel_xyzw, 0);
    let v_bad_type = make_vsharp(src_va, 16, 20, sel_xyzw, 2); // TYPE=2 != 0!
    let v_rmw8 = make_vsharp(rmw_va, 16, 5, sel_xyzw, 0); // 8_UINT
    let v_f16 = make_vsharp(src_va + 32, 16, 1, sel_xyzw, 0); // non-zero V# format for MTBUF

    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    for (slot, vs) in [
        (4usize, v_r32u),
        (8, v_unorm8),
        (12, v_bad_type),
        (16, v_rmw8),
        (20, v_f16),
    ] {
        for (i, &w) in vs.iter().enumerate() {
            put_u32(&mut pc, (slot + i) * 4, w);
        }
    }

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 64])
        .with_psb(src_va, src_mem)
        .with_psb(rmw_va, rmw_mem);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp fmt buf");
    let out = &res.memory.psb_buffers[0];
    let rmw_after = &res.memory.psb_buffers[2];

    // 3b9060496 dynamic R32_UINT: ALL 4 swizzled channels preserve full 32-bit 0xDEADBEEF!
    for c in 0..4usize {
        assert_eq!(out.read_u32(c * 4), Some(0xDEAD_BEEF));
    }
    // UNORM8 (0, 64, 128, 255) -> (0.0, 64/255, 128/255, 1.0)
    assert_eq!(f32::from_bits(out.read_u32(16).unwrap()), 0.0);
    assert!((f32::from_bits(out.read_u32(20).unwrap()) - (64.0 / 255.0)).abs() < 1e-6);
    assert!((f32::from_bits(out.read_u32(24).unwrap()) - (128.0 / 255.0)).abs() < 1e-6);
    assert_eq!(f32::from_bits(out.read_u32(28).unwrap()), 1.0);
    // TYPE != 0 guard yields 0!
    assert_eq!(out.read_u32(32), Some(0));
    // Sub-dword 1-byte store RMW preserved neighbour bytes!
    assert_eq!(rmw_after.read_u32(0), Some(0x4433_AB11));
    // MTBUF F16_16_16_16 decoded (1.0, -2.0, 0.5, 4.0)
    assert_eq!(f32::from_bits(out.read_u32(48).unwrap()), 1.0);
    assert_eq!(f32::from_bits(out.read_u32(52).unwrap()), -2.0);
    assert_eq!(f32::from_bits(out.read_u32(56).unwrap()), 0.5);
    assert_eq!(f32::from_bits(out.read_u32(60).unwrap()), 4.0);
}

// ---------------------------------------------------------------------------
// 5. Round-2 Regressions: 1D_ARRAY, CUBE coords, Dref PCF/gather, a16 bias,
//    d16 integer image_load, NonUniform ImageTexelPointer, MTBUF store & odd 2B
// ---------------------------------------------------------------------------

fn decorated_ids(words: &[u32], decoration: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == op::DECORATE && wc >= 3 && words[i + 2] == decoration {
            out.push(words[i + 1]);
        }
        i += wc;
    }
    out
}

fn result_ids_for_opcode(words: &[u32], opcode: u16) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == opcode && wc >= 3 {
            out.push(words[i + 2]);
        }
        i += wc;
    }
    out
}

#[test]
fn test_mimg_regressions_1d_array_cube_dref_a16_d16_int_nonuniform_and_mtbuf() {
    // A. MUST-FIX #1 (1D_ARRAY), #2 (CUBE coords), #3 (Dref sample & gather), #5 (d16 UINT load)
    let asm = r#"
        ; 1D_ARRAY load, sample_lz, resinfo
        v_mov_b32 v10, 0
        v_mov_b32 v11, 1
        image_load v[12:15], v[10:11], s[4:11] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY
        v_mov_b32 v16, 0x3f000000
        v_mov_b32 v17, 0x3f800000
        image_sample_lz v[18:21], v[16:17], s[4:11], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY
        image_get_resinfo v[22:25], v10, s[4:11] dmask:0xf dim:SQ_RSRC_IMG_1D_ARRAY

        ; CUBE sample_lz: RDNA2 (s=1.5, t=1.5, face=2.0) -> 2D_ARRAY (0.5, 0.5, layer=2.0)
        v_mov_b32 v26, 0x3fc00000
        v_mov_b32 v27, 0x3fc00000
        v_mov_b32 v28, 0x40000000
        image_sample_lz v[30:33], v[26:28], s[16:23], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE

        ; Shadow Dref: image_sample_c_lz (dref=0.25 <= 0.75 -> 1.0) & image_gather4_c_lz (dref=0.9 -> 0.0)
        v_mov_b32 v34, 0x3e800000
        v_mov_b32 v35, 0x3f000000
        v_mov_b32 v36, 0x3f000000
        image_sample_c_lz v37, v[34:36], s[24:31], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D
        v_mov_b32 v38, 0x3f666666
        v_mov_b32 v39, 0x3f000000
        v_mov_b32 v40, 0x3f000000
        image_gather4_c_lz v[41:44], v[38:40], s[24:31], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D
        s_waitcnt vmcnt(0)

        ; Write results to output buffer at s[0:1]
        v_mov_b32 v1, 0
        global_store_dword v1, v30, s[0:1]
        v_mov_b32 v1, 4
        global_store_dword v1, v37, s[0:1]
        v_mov_b32 v1, 8
        global_store_dword v1, v41, s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile regressions");
    validate_spirv(&compiled.spirv, "mimg_regressions_a");
    assert!(has_opcode(&compiled.spirv, op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD));
    assert!(has_opcode(&compiled.spirv, op::IMAGE_DREF_GATHER));

    let out_va: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    // s[4:11] = 1D_ARRAY at index 1 (dim_tag_bit=4 -> sampled_k=1<<4, storage_k=1<<4)
    let mut t_1da = tagged_tsharp_2d(1, 0x04, (1 << 4) | (1 << (8 + 4)));
    t_1da[3] |= 4 << 28;
    for (i, &w) in t_1da.iter().enumerate() {
        put_u32(&mut pc, (4 + i) * 4, w);
    }
    // s[12:15] = sampler
    let smp_w = [0x1111_0000u32, 0x2222_0000, 0x3333_0000, 0x4444_0000];
    for (i, &w) in smp_w.iter().enumerate() {
        put_u32(&mut pc, (12 + i) * 4, w);
    }
    // s[16:23] = CUBE at index 2 (dim_tag_bit=1 -> sampled_k=1<<1)
    let t_cube = tagged_tsharp_2d(2, 0x04, 1 << 1);
    for (i, &w) in t_cube.iter().enumerate() {
        put_u32(&mut pc, (16 + i) * 4, w);
    }
    // s[24:31] = 2D depth image at index 1 (dim_tag_bit=0 -> sampled_k=1)
    let t_depth = tagged_tsharp_2d(1, 0x04, 1);
    for (i, &w) in t_depth.iter().enumerate() {
        put_u32(&mut pc, (24 + i) * 4, w);
    }

    // Binding 3 (2D_ARRAY) index 1 (1D_ARRAY) & index 2 (CUBE 6 layers, layer 2 = 42.0f)
    let mut img_1da = ImageData::new_2d_array_rgba32f(4, 1, 2);
    img_1da.set_rgba32f(0, 0, 1, [1.0, 0.0, 0.0, 1.0]);
    let mut img_cube = ImageData::new_2d_array_rgba32f(2, 2, 6);
    for y in 0..2 {
        for x in 0..2 {
            img_cube.set_rgba32f(x, y, 2, [42.0, 0.0, 0.0, 1.0]);
        }
    }
    // Binding 0 index 1 = depth 0.75f
    let mut img_depth = ImageData::new_2d_rgba32f(2, 2);
    for y in 0..2 {
        for x in 0..2 {
            img_depth.set_rgba32f(x, y, 0, [0.75, 0.0, 0.0, 1.0]);
        }
    }

    let desc_bytes = build_desc_table(&[(
        [smp_w[0], smp_w[1], smp_w[2], smp_w[3], u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        0,
        0,
    )]);
    let mut env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 32]);
    env.storage_buffers
        .insert((0, 2), vk_spv_interp::FlatBuffer::new(0, desc_bytes));
    env.images.insert((0, 3, 1), img_1da);
    env.images.insert((0, 3, 2), img_cube);
    env.images.insert((0, 0, 1), img_depth);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp regressions");
    let out = &res.memory.psb_buffers[0];
    // Cube sample (s=1.5, t=1.5, face=2.0) hit layer 2 -> 42.0f!
    assert_eq!(f32::from_bits(out.read_u32(0).unwrap()), 42.0);
    // Dref sample (0.25 <= 0.75) -> 1.0f; Dref gather (0.9 > 0.75) -> 0.0f!
    assert_eq!(f32::from_bits(out.read_u32(4).unwrap()), 1.0);
    assert_eq!(f32::from_bits(out.read_u32(8).unwrap()), 0.0);

    // A2. MUST-FIX #5: d16 integer image_load (R32G32_UINT -> raw low 16 bits packed, NOT PackHalf2x16!)
    let d16_asm = r#"
        v_mov_b32 v2, 0
        v_mov_b32 v3, 0
        image_load v4, v[2:3], s[4:11] dmask:0x3 dim:SQ_RSRC_IMG_2D d16
        s_waitcnt vmcnt(0)
        v_mov_b32 v1, 0
        global_store_dword v1, v4, s[0:1]
        s_endpgm
    "#;
    let (d16_code, d16_dec) = decode_asm(d16_asm, DecodeWave::Wave32);
    let d16_hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &d16_code, 12);
    let d16_comp = compile_program_with_header(&d16_dec, &d16_hdr, &key).expect("compile d16 int");
    validate_spirv(&d16_comp.spirv, "mimg_d16_int_load");
    let mut d16_pc = vec![0u8; 160];
    put_u64(&mut d16_pc, 0, out_va);
    let t_uint = tagged_tsharp_2d(1, 62, 1); // GFX10_FORMAT 62 = 32_32_UINT
    for (i, &w) in t_uint.iter().enumerate() {
        put_u32(&mut d16_pc, (4 + i) * 4, w);
    }
    let mut img_uint = ImageData::new(2, 2, 1, ImageFormat::Rgba32ui);
    img_uint.write_texel(
        [0, 0, 0, 0],
        &vk_spv_interp::Value::uvec4([0x0042, 0x0077, 0, 0]),
    );
    let mut d16_env = DispatchEnv::new()
        .with_push_constants(d16_pc)
        .with_psb(out_va, vec![0u8; 16]);
    d16_env.images.insert((0, 0, 1), img_uint);
    let d16_res = run_compute(&d16_comp.spirv, &strict_cfg(32), &d16_env).expect("interp d16 int");
    assert_eq!(d16_res.memory.psb_buffers[0].read_u32(0), Some(0x0077_0042));

    // B. MUST-FIX #4 (PS a16 bias) & SHOULD-FIX #1 (PS image_sample_b_o quad sign + Exp2)
    let ps_asm = r#"
        v_mov_b32 v10, 0x3c00
        v_mov_b32 v11, 0x38003800
        image_sample_b v[12:15], v[10:11], s[4:11], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D a16
        v_mov_b32 v16, 0x00000101
        v_mov_b32 v17, 0x3f800000
        v_mov_b32 v18, 0x3f000000
        v_mov_b32 v19, 0x3f000000
        image_sample_b_o v[20:23], v[16:19], s[4:11], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D
        s_waitcnt vmcnt(0)
        exp mrt0 v20, v21, v22, v23 done vm
        s_endpgm
    "#;
    let (ps_code, ps_dec) = decode_asm(ps_asm, DecodeWave::Wave32);
    let ps_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &ps_code, 16);
    let ps_caps = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let ps_key = ps_caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let ps_comp = compile_program_with_header(&ps_dec, &ps_hdr, &ps_key).expect("compile ps a16/b_o");
    validate_spirv(&ps_comp.spirv, "ps_a16_bias_and_sample_b_o");

    // C. MUST-FIX #6 (NonUniform on OpImageTexelPointer) + image_atomic_{inc,dec,fmin,fmax,fcmpswap}
    let atom_asm = r#"
        v_mov_b32 v2, 0
        v_mov_b32 v3, 0
        v_mov_b32 v4, 5
        v_mov_b32 v5, 0
        image_atomic_add v[4:5], v[2:3], s[4:11] dmask:0x3 dim:SQ_RSRC_IMG_2D glc
        v_mov_b32 v6, 10
        image_atomic_inc v6, v[2:3], s[4:11] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
        image_atomic_dec v6, v[2:3], s[4:11] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
        image_atomic_fmin v6, v[2:3], s[4:11] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
        image_atomic_fmax v6, v[2:3], s[4:11] dmask:0x1 dim:SQ_RSRC_IMG_2D glc
        v_mov_b32 v7, 10
        image_atomic_fcmpswap v[6:7], v[2:3], s[4:11] dmask:0x3 dim:SQ_RSRC_IMG_2D glc
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let (acode, adec) = decode_asm(atom_asm, DecodeWave::Wave32);
    let ahdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &acode, 12);
    let akey = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let acomp = compile_program_with_header(&adec, &ahdr, &akey).expect("compile image atomics");
    validate_spirv(&acomp.spirv, "mimg_atomic_nonuniform_tp_and_cas");
    let tp_ids = result_ids_for_opcode(&acomp.spirv, op::IMAGE_TEXEL_POINTER);
    let nu_ids = decorated_ids(&acomp.spirv, dec::NON_UNIFORM);
    assert!(!tp_ids.is_empty());
    for tp in &tp_ids {
        assert!(
            nu_ids.contains(tp),
            "OpImageTexelPointer %{tp} MUST carry NonUniform decoration"
        );
    }

    // D. SHOULD-FIX #4: MTBUF store ignores V# BGRA DST_SEL 0xF2E & odd 2-byte store is dropped!
    let mtbuf_asm = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v4, 0x3f800000
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0x3f800000
        tbuffer_store_format_xyzw v[4:7], v1, s[4:7], 0 format:[BUF_FMT_8_8_8_8_UNORM] offen
        v_mov_b32 v2, 3
        v_mov_b32 v8, 0x3f800000
        tbuffer_store_format_x v8, v2, s[8:11], 0 format:[BUF_FMT_16_UNORM] offen
        s_waitcnt vmcnt(0)
        s_endpgm
    "#;
    let (mcode, mdec) = decode_asm(mtbuf_asm, DecodeWave::Wave32);
    let mhdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &mcode, 12);
    let mcomp = compile_program_with_header(&mdec, &mhdr, &akey).expect("compile mtbuf store");
    validate_spirv(&mcomp.spirv, "mtbuf_no_bgra_and_odd_2b_drop");
    let dst_va: u64 = 0x2_0000_0000;
    let odd_va: u64 = 0x2_0000_1000;
    let mut mpc = vec![0u8; 160];
    // s[4:7]: V# with BGRA DST_SEL 0xF2E (MTBUF must IGNORE DST_SEL and write RGBA = 0xFF00_00FF!)
    let v_mtbuf_rgba = [
        dst_va as u32,
        (dst_va >> 32) as u32 & 0xFFFF,
        16u32,
        (56u32 << 12) | 0xF2E,
    ];
    let v_mtbuf_16 = [
        odd_va as u32,
        (odd_va >> 32) as u32 & 0xFFFF,
        16u32,
        (10u32 << 12) | 0xFAC,
    ];
    for (i, &w) in v_mtbuf_rgba.iter().enumerate() {
        put_u32(&mut mpc, (4 + i) * 4, w);
    }
    for (i, &w) in v_mtbuf_16.iter().enumerate() {
        put_u32(&mut mpc, (8 + i) * 4, w);
    }
    let menv = DispatchEnv::new()
        .with_push_constants(mpc)
        .with_psb(dst_va, vec![0u8; 16])
        .with_psb(odd_va, vec![0x5Au8; 16]);
    let mres = run_compute(&mcomp.spirv, &strict_cfg(32), &menv).expect("interp mtbuf store");
    // RGBA (1, 0, 0, 1) -> R=0xFF at byte 0, A=0xFF at byte 3 -> 0xFF00_00FF (NOT swapped!)
    assert_eq!(mres.memory.psb_buffers[0].read_u32(0), Some(0xFF00_00FF));
    // Odd 2-byte store at offset 3 dropped without touching sentinel 0x5A5A_5A5A!
    assert_eq!(mres.memory.psb_buffers[1].read_u32(0), Some(0x5A5A_5A5A));
}

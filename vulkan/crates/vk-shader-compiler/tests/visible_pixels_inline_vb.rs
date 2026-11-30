//! Clean-room unit test verifying Xbox inline VB `V#` table VS ABI compilation (`s[0:1]` from
//! `tail.mesh_out_va`, `s2 = BaseVertex`, `s3 = BaseInstance`, `s4..31 = pc[4..31]`).

use std::borrow::Cow;

use vk_rdna_decode::{ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWave};
use vk_shader_compiler::compile_bytes;
use vk_spv_ir::{StageSubgroupGuarantee, TargetCaps};

#[test]
fn inline_vb_table_abi_vertex_shader_compiles_cleanly() {
    // Minimal RDNA2 VS:
    //   s_load_dwordx4 s[4:7], s[0:1], 0x0   (loads V#0 from inline VB table at s[0:1])
    //   s_waitcnt lgkmcnt(0)
    //   v_mov_b32 v0, 0x3f800000             (1.0)
    //   exp pos0 v0, v0, v0, v0 done
    //   s_endpgm
    let words: [u32; 8] = [
        0xF408_0100, // s_load_dwordx4 s[4:7], s[0:1], 0x0 (word 0)
        0x0000_0000, // word 1 (offset 0)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0xF800_08CF, // exp pos0 v0, v0, v0, v0 done (RDNA2 EXP encoding, word 0)
        0x0000_0000, // word 1 (vsrc0..3 = v0)
        0xBF81_0000, // s_endpgm
        0x0000_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let hdr = ProgramHeader {
        stage: DecodeStage::Vs,
        wave_size: DecodeWave::Wave32,
        lds_bytes: 0,
        user_sgprs: 16,
        vgpr_count: 8,
        sgpr_count: 16,
        db_shader_control: None,
        spi_ps_input_addr: None,
        compute_rsrc1: None,
        compute_rsrc2: None,
        num_threads: [1, 1, 1],
        max_vertices: 0,
        max_primitives: 0,
        mesh_topology: 0,
        clip_cntl: 0,
        ps_inputs: Vec::new(),
        vs_inputs: Vec::new(),
        producer_outputs: Vec::new(),
        export_patches: Vec::new(),
        isg1: Vec::new(),
        osg1: Vec::new(),
        psg1: Vec::new(),
        psv0: None,
        rdef: None,
        sfi0: None,
        inline_vb_table_abi: true,
        code: Cow::Borrowed(&code),
    };
    let caps = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let compiled =
        compile_bytes(&code, &caps, Some(&hdr), None).expect("inline VB table VS must compile");
    assert_eq!(compiled.spirv[0], 0x0723_0203, "valid SPIR-V magic");
    assert!(compiled.spirv.len() > 64);
}

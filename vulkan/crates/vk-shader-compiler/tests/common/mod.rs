//! Shared clean-room RDNA2 assembly, SPIR-V validation, and test buffer helpers.
//! Zero game data anywhere.

use std::borrow::Cow;
use std::io::Write;
use std::process::{Command, Stdio};

use vk_rdna_decode::{
    DecodeOptions, DecodedProgram, Mcpu, ProgramHeader, ShaderStage as DecodeStage,
    WaveSize as DecodeWave, decode_reachable,
};
use vk_spv_ir::{StageSubgroupGuarantee, TargetCaps};

pub fn assemble_rdna2(asm: &str, wave64: bool) -> Vec<u8> {
    let mut cmd = Command::new("/usr/bin/llvm-mc");
    cmd.args(["-arch=amdgcn", "-mcpu=gfx1030", "--filetype=obj"]);
    cmd.arg(if wave64 {
        "-mattr=+wavefrontsize64"
    } else {
        "-mattr=+wavefrontsize32"
    });
    let mut child = cmd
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
        .expect("write asm");
    let out = child.wait_with_output().expect("wait llvm-mc");
    assert!(
        out.status.success(),
        "llvm-mc failed:\n{}\nasm:\n{asm}",
        String::from_utf8_lossy(&out.stderr)
    );
    extract_elf64_text(&out.stdout)
}

fn extract_elf64_text(elf: &[u8]) -> Vec<u8> {
    assert!(elf.len() >= 64 && &elf[0..4] == b"\x7fELF" && elf[4] == 2);
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
    let e_shstrndx = u16::from_le_bytes(elf[62..64].try_into().unwrap()) as usize;
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off =
        u64::from_le_bytes(elf[shstr_hdr + 24..shstr_hdr + 32].try_into().unwrap()) as usize;
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let sh_name = u32::from_le_bytes(elf[off..off + 4].try_into().unwrap()) as usize;
        let ns = shstr_off + sh_name;
        let ne = elf[ns..].iter().position(|&b| b == 0).unwrap() + ns;
        if &elf[ns..ne] == b".text" {
            let so = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
            let ss = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
            return elf[so..so + ss].to_vec();
        }
    }
    panic!("missing .text section");
}

pub fn validate_spirv(words: &[u32], label: &str) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for env in ["vulkan1.2", "vulkan1.3"] {
        let mut child = Command::new("/usr/bin/spirv-val")
            .args(["--target-env", env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn spirv-val");
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&bytes)
            .expect("write spv");
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val ({env}) failed for {label}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

pub fn decode_asm(asm: &str, wave: DecodeWave) -> (Vec<u8>, DecodedProgram) {
    let code = assemble_rdna2(asm, wave == DecodeWave::Wave64);
    let prog = decode_reachable(
        &code,
        DecodeOptions {
            wave_size: wave,
            mcpu: Mcpu::Gfx1030,
            allow_partial_vopc_dpp: false,
        },
    )
    .expect("decode failed");
    (code, prog)
}

pub fn synth_header<'a>(
    stage: DecodeStage,
    wave: DecodeWave,
    code: &'a [u8],
    wg_x: u32,
) -> ProgramHeader<'a> {
    ProgramHeader {
        stage,
        wave_size: wave,
        lds_bytes: 0,
        user_sgprs: 16,
        vgpr_count: 16,
        sgpr_count: 32,
        db_shader_control: None,
        spi_ps_input_addr: None,
        compute_rsrc1: None,
        compute_rsrc2: None,
        num_threads: [wg_x, 1, 1],
        max_vertices: 32,
        max_primitives: 32,
        mesh_topology: 2,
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
        inline_vb_table_abi: false,
        code: Cow::Borrowed(code),
    }
}

pub fn caps_cs(sg: u32) -> TargetCaps {
    TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(sg),
        ..Default::default()
    }
}

pub fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

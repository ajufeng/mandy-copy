//! Suite 3: Shader Recompiler Stack Benchmarks
//! (`vk-rdna-decode`, `vk-shader-compiler`, `vk-spv-emit`, `vk-spv-interp`).
//!
//! Zero game data and zero external assembler/validator tools at runtime: all RDNA2 machine
//! code streams and SPIR-V interpreter kernels are clean-room synthetic instructions.

use std::borrow::Cow;
use std::hint::black_box;

use vk_rdna_decode::{
    DecodeOptions, Mcpu, ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWave,
    decode_linear, decode_reachable,
};
use vk_shader_compiler::compile_program_with_header;
use vk_spv_emit::{emit_module, verify_spirv_words};
use vk_spv_interp::{DispatchEnv, InterpConfig, run_compute};
use vk_spv_ir::{
    AddressingModel, ExecutionMode, IrBuilder, MemoryModel, ShaderStage, StageSubgroupGuarantee,
    TargetCaps, WaveSize,
};

use crate::stats::{BenchConfig, BenchResult, TargetSpec, Throughput, measure_samples};

const SUITE: &str = "shader";

/// Clean-room synthetic Compute Shader (SALU + VALU + LDS `ds_write`/`ds_read` + `s_barrier` + BDA store).
const SYNTH_CS_WORDS: &[u32] = &[
    0x8004_9000, // s_add_u32 s4, s0, 16
    0x8205_8001, // s_addc_u32 s5, s1, 0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xD525_0002, 0x0201_5500, // v_add_nc_u32 v2, v0, 42
    0x7E06_0D02, // v_cvt_f32_u32 v3, v2
    0xD54B_0003, 0x03C1_E903, // v_fma_f32 v3, v3, 2.0, 0.5
    0xD508_0004, 0x0201_FF03, 0x3E80_0000, // v_mul_f32 v4, v3, 0.25
    0xD503_0004, 0x0201_E504, // v_add_f32 v4, v4, 1.0
    0xD834_0000, 0x0000_0401, // ds_write_b32 v1, v4
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xBF8A_0000, // s_barrier
    0xD8D8_0000, 0x0500_0001, // ds_read_b32 v5, v1
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xD70F_6A06, 0x0202_0204, // v_add_co_u32 v6, vcc_lo, s4, v1
    0xD528_6A07, 0x01A9_0005, // v_add_co_ci_u32 v7, vcc_lo, s5, 0, vcc_lo
    0xD54B_0005, 0x0411_FF05, 0x3FC0_0000, // v_fma_f32 v5, v5, 1.5, v4
    0xDC70_8000, 0x007D_0506, // global_store_dword v[6:7], v5, off
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xBF81_0000, // s_endpgm
];

/// Clean-room synthetic Pixel Shader (`VINTRP` + `MIMG image_sample` + VALU + MRT0 export).
const SYNTH_PS_WORDS: &[u32] = &[
    0xC810_0000, // v_interp_p1_f32 v4, v0, attr0.x
    0xC811_0001, // v_interp_p2_f32 v4, v1, attr0.x
    0xC814_0100, // v_interp_p1_f32 v5, v0, attr0.y
    0xC815_0101, // v_interp_p2_f32 v5, v1, attr0.y
    0xC81A_0402, // v_interp_mov_f32 v6, p0, attr1.x
    0xF080_0F08, 0x0061_0804, // image_sample v[8:11], v[4:5], s[4:11], s[12:15] dmask:0xf dim:2D
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x1010_0D08, // v_mul_f32 v8, v8, v6
    0xD54B_0009, 0x03FE_0D09, 0x3E80_0000, // v_fma_f32 v9, v9, v6, 0.25
    0x0614_090A, // v_add_f32 v10, v10, v4
    0xD510_000B, 0x0201_E10B, // v_max_f32 v11, v11, 0.5
    0xF800_180F, 0x0B0A_0908, // exp mrt0 v8, v9, v10, v11 done vm
    0xBF81_0000, // s_endpgm
];

/// Clean-room synthetic Mesh Shader (`MSG_GS_ALLOC_REQ` + `exp pos0` + `exp prim` -> `MeshEXT`).
const SYNTH_MS_WORDS: &[u32] = &[
    0xBEFC_03FF, 0x0000_1003, // s_mov_b32 m0, 0x00001003
    0xBF90_0009, // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    0x7E02_0D00, // v_cvt_f32_u32 v1, v0
    0xD508_0001, 0x0201_FF01, 0x3E80_0000, // v_mul_f32 v1, v1, 0.25
    0x7E04_02F2, // v_mov_b32 v2, 1.0
    0xD503_0004, 0x0201_E101, // v_add_f32 v4, v1, 0.5
    0xF800_00CF, 0x0201_0401, // exp pos0 v1, v4, v1, v2
    0x7E06_02FF, 0x0010_0400, // v_mov_b32 v3, 0x00100400
    0xF800_0941, 0x0000_0003, // exp prim v3, off, off, off done
    0xBF81_0000, // s_endpgm
];

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn synth_header<'a>(stage: DecodeStage, code: &'a [u8]) -> ProgramHeader<'a> {
    ProgramHeader {
        stage,
        wave_size: DecodeWave::Wave32,
        lds_bytes: if stage == DecodeStage::Cs { 1024 } else { 0 },
        user_sgprs: 16,
        vgpr_count: 16,
        sgpr_count: 32,
        db_shader_control: None,
        spi_ps_input_addr: None,
        compute_rsrc1: None,
        compute_rsrc2: None,
        num_threads: [32, 1, 1],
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

fn default_caps() -> TargetCaps {
    TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        subgroup_mesh: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    }
}

/// Builds a pure-Rust synthetic compute SPIR-V module executing a dense straight-line chain of
/// integer & float ALU operations so `vk-spv-interp` instruction throughput is measured cleanly.
fn build_interp_alu_kernel_spv(unroll_rounds: usize) -> Vec<u32> {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(8, 1, 1));

    let mut u_acc = b.const_u32(0x1357_9BDF);
    let u_step = b.const_u32(0x9E37_79B9);
    let u_mask = b.const_u32(0x00FF_FFFF);
    let u_one = b.const_u32(1);
    let mut f_acc = b.const_f32(1.25);
    let f_mul = b.const_f32(1.000_122);
    let f_add = b.const_f32(0.125);

    for _ in 0..unroll_rounds {
        u_acc = b.iadd(u_acc, u_step);
        u_acc = b.bitwise_and(u_acc, u_mask);
        u_acc = b.bitwise_or(u_acc, u_one);
        f_acc = b.fmul_no_contraction(f_acc, f_mul);
        f_acc = b.fadd_no_contraction(f_acc, f_add);
    }
    let _ = black_box((u_acc, f_acc));
    b.ret();
    emit_module(&b.finish()).expect("emit synthetic interp SPIR-V")
}

pub fn run(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    let want_decode = cfg.matches(SUITE, "rdna_decode_throughput");
    let want_cs = cfg.matches(SUITE, "compile_cs_lds_bda");
    let want_ps = cfg.matches(SUITE, "compile_ps_vintrp_mimg_mask");
    let want_ms = cfg.matches(SUITE, "compile_ms_mesh_ext");
    let want_verify = cfg.matches(SUITE, "spv_verify_words");
    let want_interp = cfg.matches(SUITE, "spv_interp_vm_throughput");
    if !want_decode && !want_cs && !want_ps && !want_ms && !want_verify && !want_interp {
        return;
    }

    let cs_bytes = words_to_bytes(SYNTH_CS_WORDS);
    let ps_bytes = words_to_bytes(SYNTH_PS_WORDS);
    let ms_bytes = words_to_bytes(SYNTH_MS_WORDS);
    let dec_opts = DecodeOptions {
        wave_size: DecodeWave::Wave32,
        mcpu: Mcpu::Gfx1030,
        allow_partial_vopc_dpp: false,
    };

    // 1. RDNA2 binary decode throughput (M inst/s) on a ~2,000-instruction mixed CS/PS/MS stream.
    if want_decode {
        let mut mixed_words = Vec::with_capacity(4096);
        let cs_body = &SYNTH_CS_WORDS[..SYNTH_CS_WORDS.len() - 1];
        let ps_body = &SYNTH_PS_WORDS[..SYNTH_PS_WORDS.len() - 1];
        let ms_body = &SYNTH_MS_WORDS[..SYNTH_MS_WORDS.len() - 1];
        for _ in 0..50 {
            mixed_words.extend_from_slice(cs_body);
            mixed_words.extend_from_slice(ps_body);
            mixed_words.extend_from_slice(ms_body);
        }
        mixed_words.push(0xBF81_0000); // s_endpgm
        let mixed_bytes = words_to_bytes(&mixed_words);
        let probe = decode_linear(&mixed_bytes, dec_opts).expect("decode mixed RDNA2 stream");
        let inst_count = probe.insts.len();

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_samples(warmup, iters, 1.0, || {
            let p = decode_linear(black_box(&mixed_bytes), dec_opts).expect("decode_linear");
            p.insts.len()
        });
        let m_inst_per_sec = if stats.mean_ns > 0.0 {
            (inst_count as f64) * 1e3 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE,
            "rdna_decode_throughput",
            stats,
            Throughput::MInstPerSec(m_inst_per_sec),
            TargetSpec::Info,
            format!("{inst_count} mixed CS/PS/MS insts ({} B)", mixed_bytes.len()),
        ));
    }

    if want_cs || want_ps || want_ms || want_verify {
        let caps = default_caps();
        let cs_dec = decode_reachable(&cs_bytes, dec_opts).expect("decode CS");
        let ps_dec = decode_reachable(&ps_bytes, dec_opts).expect("decode PS");
        let ms_dec = decode_reachable(&ms_bytes, dec_opts).expect("decode MS");

        let cs_hdr = synth_header(DecodeStage::Cs, &cs_bytes);
        let ps_hdr = synth_header(DecodeStage::Ps, &ps_bytes);
        let ms_hdr = synth_header(DecodeStage::Ms, &ms_bytes);

        let cs_key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
        let mut ps_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
        ps_key.sample_mask_demote = true;
        let ms_key = caps.default_specialization_key(ShaderStage::Mesh, WaveSize::Wave32);

        let mut compiled_modules: Vec<Vec<u32>> = Vec::with_capacity(3);

        // 2. Full compile latency: Compute Shader (SALU/VALU/LDS/barrier/BDA).
        if want_cs || want_verify {
            let cs_compiled =
                compile_program_with_header(&cs_dec, &cs_hdr, &cs_key).expect("compile CS");
            let cs_words = cs_compiled.spirv.len();
            compiled_modules.push(cs_compiled.spirv);

            if want_cs {
                let (warmup, iters) = cfg.resolve_counts(5, 100);
                let stats = measure_samples(warmup, iters, 1.0, || {
                    let c = compile_program_with_header(
                        black_box(&cs_dec),
                        black_box(&cs_hdr),
                        black_box(&cs_key),
                    )
                    .expect("compile CS");
                    c.spirv.len()
                });
                let ops = if stats.mean_ns > 0.0 {
                    1e9 / stats.mean_ns
                } else {
                    0.0
                };
                results.push(BenchResult::from_stats(
                    SUITE,
                    "compile_cs_lds_bda",
                    stats,
                    Throughput::OpsPerSec(ops),
                    TargetSpec::max_mean_ms(2.0),
                    format!("{} insts -> {cs_words} SPIR-V words", cs_dec.insts.len()),
                ));
            }
        }

        // 3. Full compile latency: Pixel Shader (VINTRP/MIMG/OMSetSampleMaskX).
        if want_ps || want_verify {
            let ps_compiled =
                compile_program_with_header(&ps_dec, &ps_hdr, &ps_key).expect("compile PS");
            let ps_words = ps_compiled.spirv.len();
            compiled_modules.push(ps_compiled.spirv);

            if want_ps {
                let (warmup, iters) = cfg.resolve_counts(5, 100);
                let stats = measure_samples(warmup, iters, 1.0, || {
                    let c = compile_program_with_header(
                        black_box(&ps_dec),
                        black_box(&ps_hdr),
                        black_box(&ps_key),
                    )
                    .expect("compile PS");
                    c.spirv.len()
                });
                let ops = if stats.mean_ns > 0.0 {
                    1e9 / stats.mean_ns
                } else {
                    0.0
                };
                results.push(BenchResult::from_stats(
                    SUITE,
                    "compile_ps_vintrp_mimg_mask",
                    stats,
                    Throughput::OpsPerSec(ops),
                    TargetSpec::max_mean_ms(2.0),
                    format!(
                        "{} insts -> {ps_words} SPIR-V words (sample-mask)",
                        ps_dec.insts.len()
                    ),
                ));
            }
        }

        // 4. Full compile latency: Mesh Shader (MeshEXT).
        if want_ms || want_verify {
            let ms_compiled =
                compile_program_with_header(&ms_dec, &ms_hdr, &ms_key).expect("compile MS");
            let ms_words = ms_compiled.spirv.len();
            compiled_modules.push(ms_compiled.spirv);

            if want_ms {
                let (warmup, iters) = cfg.resolve_counts(5, 100);
                let stats = measure_samples(warmup, iters, 1.0, || {
                    let c = compile_program_with_header(
                        black_box(&ms_dec),
                        black_box(&ms_hdr),
                        black_box(&ms_key),
                    )
                    .expect("compile MS");
                    c.spirv.len()
                });
                let ops = if stats.mean_ns > 0.0 {
                    1e9 / stats.mean_ns
                } else {
                    0.0
                };
                results.push(BenchResult::from_stats(
                    SUITE,
                    "compile_ms_mesh_ext",
                    stats,
                    Throughput::OpsPerSec(ops),
                    TargetSpec::max_mean_ms(2.0),
                    format!(
                        "{} insts -> {ms_words} SPIR-V words (MeshEXT)",
                        ms_dec.insts.len()
                    ),
                ));
            }
        }

        // 5. `vk-spv-emit::verify_spirv_words` latency across all 3 compiled modules.
        if want_verify {
            let total_words: usize = compiled_modules.iter().map(Vec::len).sum();
            let (warmup, iters) = cfg.resolve_counts(10, 500);
            let stats = measure_samples(warmup, iters, compiled_modules.len() as f64, || {
                for spv in &compiled_modules {
                    verify_spirv_words(black_box(spv)).expect("verify_spirv_words");
                }
                total_words
            });
            let avg_words_per_mod = (total_words as f64) / (compiled_modules.len() as f64);
            let m_words_per_sec = if stats.mean_ns > 0.0 {
                avg_words_per_mod * 1e3 / stats.mean_ns
            } else {
                0.0
            };
            results.push(BenchResult::from_stats(
                SUITE,
                "spv_verify_words",
                stats,
                Throughput::MWordsPerSec(m_words_per_sec),
                TargetSpec::Info,
                format!("CS+PS+MS avg {avg_words_per_mod:.0} words/module"),
            ));
        }
    }

    // 6. `vk-spv-interp` CPU VM instruction execution throughput (M ops/s).
    if want_interp {
        let spv = build_interp_alu_kernel_spv(100);
        let env = DispatchEnv::new();
        let icfg = InterpConfig {
            subgroup_size: 32,
            active_lanes: Some(8),
            fuel_limit: 500_000,
            ..Default::default()
        };
        let probe = run_compute(&spv, &icfg, &env).expect("probe interp run_compute");
        let vm_steps = probe.steps;
        let lane_ops = vm_steps * 8;

        let (warmup, iters) = cfg.resolve_counts(3, 50);
        let stats = measure_samples(warmup, iters, 1.0, || {
            let res = run_compute(black_box(&spv), &icfg, &env).expect("run_compute");
            res.steps
        });
        let m_ops_per_sec = if stats.mean_ns > 0.0 {
            (lane_ops as f64) * 1e3 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE,
            "spv_interp_vm_throughput",
            stats,
            Throughput::MOpsPerSec(m_ops_per_sec),
            TargetSpec::Info,
            format!("{vm_steps} lockstep steps x 8 lanes ({lane_ops} lane-ops)"),
        ));
    }
}

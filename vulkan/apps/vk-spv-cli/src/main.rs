#![forbid(unsafe_code)]

//! Standalone CLI and persistent JSON-RPC `--asm-bridge` harness for `vk-shader-compiler`.
//!
//! Modes:
//! - `vk-spv-cli --asm-bridge` — persistent newline-delimited JSON-RPC over stdin/stdout
//! - `vk-spv-cli --disasm <input> [--wave64]` — disassemble raw `.bin` or `.dxbc`/`.fssm`/`.fspx`
//! - `vk-spv-cli compile <input> [-o <out.spv>] [--validate] [--stage ...] [--wave32|--wave64] [flags...]`

mod asm;
mod bridge;
mod spec_json;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use vk_rdna_decode::{DecodeOptions, Mcpu, WaveSize as DecodeWave, decode_reachable, parse_programs};
use vk_shader_compiler::compile_bytes;
use vk_spv_emit::verify_spirv_words;
use vk_spv_ir::{ShaderStage, StageSubgroupGuarantee, TargetCaps, WaveSize};

use crate::asm::CachedAssembler;
use crate::spec_json::{BridgeRequest, compile_asm_request, run_external_spirv_val};

fn main() -> ExitCode {
    match run_cli(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli(args: Vec<String>) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    if args[0] == "--asm-bridge" {
        return bridge::run_asm_bridge();
    }

    if args[0] == "--disasm" || args[0] == "disasm" {
        return cmd_disasm(&args[1..]);
    }

    let rest = if args[0] == "compile" {
        &args[1..]
    } else {
        &args[..]
    };
    cmd_compile(rest)
}

fn print_usage() {
    println!(
        "vk-spv-cli — RDNA2 -> SPIR-V 1.5 compiler & semantic test harness\n\
         \n\
         USAGE:\n\
           vk-spv-cli --asm-bridge\n\
           vk-spv-cli --disasm <input.bin|input.dxbc> [--wave64]\n\
           vk-spv-cli compile <input.bin|input.dxbc|input.s> [-o <out.spv>] [--validate]\n\
                      [--stage cs|ps|vs|gs|ms] [--wave32|--wave64] [--tail-ubo128]\n\
                      [--sample-mask-demote] [--depth24|--depth16] [--hdr-clamp] [--nan-scrub]\n\
                      [--address-guard] [--no-ftz32] [--f16-interp-fallback] [--bary-fallback]\n\
                      [--texel-offset-fallback]"
    );
}

fn cmd_disasm(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut wave = DecodeWave::Wave32;
    for a in args {
        match a.as_str() {
            "--wave64" => wave = DecodeWave::Wave64,
            "--wave32" => wave = DecodeWave::Wave32,
            _ if !a.starts_with('-') => input = Some(a.clone()),
            other => return Err(format!("unknown --disasm flag `{other}`")),
        }
    }
    let path = input.ok_or_else(|| "missing input file for --disasm".to_string())?;
    let bytes = fs::read(&path).map_err(|e| format!("failed to read `{path}`: {e}"))?;

    let (code, eff_wave) = if bytes.len() >= 4
        && matches!(&bytes[0..4], b"DXBC" | b"FSSM" | b"FSPX")
    {
        let progs = parse_programs(&bytes).map_err(|e| e.to_string())?;
        let first = progs
            .first()
            .ok_or_else(|| "container has no shader programs".to_string())?;
        println!(
            "; container stage={:?} wave={:?} lds={}B code={}B",
            first.stage,
            first.wave_size,
            first.lds_bytes,
            first.code().len()
        );
        (first.code().to_vec(), first.wave_size)
    } else {
        (bytes, wave)
    };

    let decoded = decode_reachable(
        &code,
        DecodeOptions {
            wave_size: eff_wave,
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        },
    )
    .map_err(|e| e.to_string())?;

    for inst in &decoded.insts {
        println!(
            "{:06x}: {:<8?} {:<28} dst={:?} src=[{:?}, {:?}, {:?}, {:?}]",
            inst.pc,
            inst.encoding,
            inst.opcode.name(),
            inst.dst.kind(),
            inst.src[0].kind(),
            inst.src[1].kind(),
            inst.src[2].kind(),
            inst.src[3].kind(),
        );
    }
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut validate = false;
    let mut req = BridgeRequest::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                output = Some(
                    args.get(i)
                        .ok_or_else(|| "missing path after -o/--out".to_string())?
                        .clone(),
                );
            }
            "--validate" => validate = true,
            "--stage" => {
                i += 1;
                req.stage = Some(
                    args.get(i)
                        .ok_or_else(|| "missing stage after --stage".to_string())?
                        .clone(),
                );
            }
            "--wave32" => req.wave = Some(32),
            "--wave64" => req.wave = Some(64),
            "--tail-ubo128" => req.pc_tier = Some("tail_ubo128".to_string()),
            "--sample-mask-demote" => req.sample_mask_demote = Some(true),
            "--depth24" => req.depth24_export = Some("d24".to_string()),
            "--depth16" => req.depth24_export = Some("d16".to_string()),
            "--hdr-clamp" => req.hdr_clamp_enabled = Some(true),
            "--nan-scrub" => req.nan_scrub = Some(true),
            "--address-guard" => req.address_guard = Some(true),
            "--no-ftz32" => req.no_ftz32 = Some(true),
            "--f16-interp-fallback" => req.f16_interp_fallback = Some(true),
            "--bary-fallback" => req.bary_fallback = Some(true),
            "--texel-offset-fallback" => req.texel_offset_fallback = Some(true),
            "--interp-smoke" => req.interp_smoke = Some(true),
            other if !other.starts_with('-') && input.is_none() => {
                input = Some(other.to_string());
            }
            other => return Err(format!("unknown compile argument `{other}`")),
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| "missing input file".to_string())?;
    let ext = Path::new(&in_path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (compiled, mut diags) = if ext == "s" || ext == "asm" {
        let src = fs::read_to_string(&in_path)
            .map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
        req.asm = Some(src);
        req.name = Path::new(&in_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(ToString::to_string);
        req.validate = Some(validate);
        let mut assembler = CachedAssembler::default();
        compile_asm_request(&mut assembler, &req)?
    } else {
        let bytes = fs::read(&in_path).map_err(|e| format!("failed to read `{in_path}`: {e}"))?;
        let is_container =
            bytes.len() >= 4 && matches!(&bytes[0..4], b"DXBC" | b"FSSM" | b"FSPX");
        let has_spec_flags = req.stage.is_some()
            || req.wave.is_some()
            || req.wave_mode.is_some()
            || req.pc_tier.is_some()
            || req.sample_mask_demote.is_some()
            || req.depth24_export.is_some()
            || req.hdr_clamp_enabled.is_some()
            || req.nan_scrub.is_some()
            || req.address_guard.is_some()
            || req.lower_addr64.is_some()
            || req.lds_bounds.is_some()
            || req.early_depth.is_some()
            || req.f16_interp_fallback.is_some()
            || req.bary_fallback.is_some()
            || req.texel_offset_fallback.is_some()
            || req.no_ftz32.is_some();

        let (container_stage, container_wave) = if is_container {
            if let Ok(progs) = vk_rdna_decode::parse_programs(&bytes)
                && let Some(p) = progs.first()
            {
                let st = match p.stage {
                    vk_rdna_decode::ShaderStage::Cs => ShaderStage::Compute,
                    vk_rdna_decode::ShaderStage::Vs => ShaderStage::Vertex,
                    vk_rdna_decode::ShaderStage::Ps => ShaderStage::Fragment,
                    vk_rdna_decode::ShaderStage::Gs => ShaderStage::Geometry,
                    vk_rdna_decode::ShaderStage::Ms => ShaderStage::Mesh,
                    _ => ShaderStage::Compute,
                };
                let w = match p.wave_size {
                    vk_rdna_decode::WaveSize::Wave64 => WaveSize::Wave64,
                    vk_rdna_decode::WaveSize::Wave32 => WaveSize::Wave32,
                };
                (Some(st), Some(w))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let mut req_eff = req.clone();
        if req_eff.wave.is_none()
            && let Some(cw) = container_wave
        {
            req_eff.wave = Some(cw.lanes());
        }
        let eff_wave = if req_eff.wave == Some(64) {
            WaveSize::Wave64
        } else {
            WaveSize::Wave32
        };
        let mut caps = TargetCaps {
            subgroup_compute: StageSubgroupGuarantee::Exact(eff_wave.lanes()),
            subgroup_fragment: StageSubgroupGuarantee::Exact(eff_wave.lanes()),
            subgroup_geometry: StageSubgroupGuarantee::Exact(eff_wave.lanes()),
            subgroup_vertex: StageSubgroupGuarantee::Exact(eff_wave.lanes()),
            subgroup_mesh: StageSubgroupGuarantee::Exact(eff_wave.lanes()),
            ..Default::default()
        };
        if req_eff.pc_tier.as_deref() == Some("tail_ubo128") {
            caps.max_push_constants_size = 128;
        }
        if req_eff.no_ftz32 == Some(true) {
            caps.ftz32 = false;
        }

        let key_override = if is_container && !has_spec_flags {
            None
        } else {
            let mut empty_listing = crate::asm::parse_listing("").map_err(|e| e.to_string())?;
            empty_listing.stage = container_stage;
            empty_listing.wave_size = container_wave;
            let k = crate::spec_json::build_key_from_request(&req_eff, &empty_listing)?;
            Some(k)
        };
        let compiled =
            compile_bytes(&bytes, &caps, None, key_override.as_ref()).map_err(|e| e.to_string())?;
        verify_spirv_words(&compiled.spirv)
            .map_err(|e| format!("verify_spirv_words failed: {e}"))?;
        let mut d = Vec::new();
        if validate {
            run_external_spirv_val(&compiled.spirv, &mut d)?;
        }
        (compiled, d)
    };

    if let Some(out_path) = output {
        let mut raw = Vec::with_capacity(compiled.spirv.len() * 4);
        for &w in &compiled.spirv {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(&out_path, &raw)
            .map_err(|e| format!("failed to write `{out_path}`: {e}"))?;
    }

    diags.push(format!(
        "ok: stage={:?} wave={} words={} addr64_lowered={} int64={} tail_ubo={}",
        compiled.manifest.stage,
        compiled.manifest.program_wave.lanes(),
        compiled.spirv.len(),
        compiled.manifest.addr64_lowered,
        compiled.manifest.uses_int64,
        compiled.manifest.uses_tail_ubo,
    ));
    for d in diags {
        eprintln!("{d}");
    }
    Ok(())
}

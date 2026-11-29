#![forbid(unsafe_code)]

//! End-to-end integration tests for `vk-spv-cli` (`--asm-bridge`, `compile`, `--disasm`),
//! verifying multi-request JSON-RPC pipes + `/usr/bin/spirv-val` (`vulkan1.2` & `vulkan1.3`)
//! + `vk-spv-interp` semantic execution.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use vk_spv_interp::{
    DispatchEnv, FlatBuffer, HelperBallotPolicy, InterpConfig, Scalar, Value as InterpValue,
    run_compute, run_fragment_quad,
};

fn validate_spirv_both_envs(words: &[u32], label: &str) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for env in ["vulkan1.2", "vulkan1.3"] {
        let mut child = Command::new("spirv-val")
            .args(["--target-env", env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spirv-val must be installed");
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "[{label}] spirv-val ({env}) failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn decode_hex_words(hex: &str) -> Vec<u32> {
    assert_eq!(hex.len() % 8, 0);
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(chunk).unwrap();
        bytes.push(u8::from_str_radix(s, 16).unwrap());
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn test_asm_bridge_multi_request_roundtrip_and_interp() {
    let bin = env!("CARGO_BIN_EXE_vk-spv-cli");
    let mut child = Command::new(bin)
        .arg("--asm-bridge")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn vk-spv-cli --asm-bridge");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut send = |req: Value| -> Value {
        let line = serde_json::to_string(&req).unwrap();
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line).unwrap();
        serde_json::from_str(&resp_line).expect("valid JSON response")
    };

    // 1. Compute shader with ; stage:, ; group:, ; rsrc2: (LDS), ; mattr: + BDA store.
    let cs_asm = r#"
        ; stage: cs
        ; group: 32, 1, 1
        ; rsrc2: 0x00010000
        ; mattr: +wavefrontsize32
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v2, v0, 10
        ds_write_b32 v1, v2
        s_barrier
        ds_read_b32 v3, v1
        global_store_dword v1, v3, s[0:1]
        s_endpgm
    "#;
    let r1 = send(json!({
        "id": 1,
        "asm": cs_asm,
        "validate": true,
        "include_words": true
    }));
    assert_eq!(r1["ok"], json!(true), "r1 failed: {r1}");
    assert_eq!(r1["id"], json!(1));
    assert_eq!(r1["manifest"]["stage"], json!("Compute"));
    assert_eq!(r1["manifest"]["lds_bytes"], json!(1024));
    let words1 = decode_hex_words(r1["spirv_hex"].as_str().unwrap());
    let arr_words1: Vec<u32> = r1["spirv_words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(words1, arr_words1);
    assert!(!r1["spirv_b64"].as_str().unwrap().is_empty());
    validate_spirv_both_envs(&words1, "bridge_cs");

    // Execute returned SPIR-V in vk-spv-interp!
    let buf_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u32(&mut pc, 0, buf_va as u32);
    put_u32(&mut pc, 4, (buf_va >> 32) as u32);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(buf_va, vec![0u8; 32 * 4]);
    let cfg = InterpConfig {
        subgroup_size: 32,
        check_workgroup_races: true,
        trap_on_poison_store: true,
        ..Default::default()
    };
    let cs_res = run_compute(&words1, &cfg, &env).expect("interp cs from bridge failed");
    let mem = &cs_res.memory.psb_buffers[0];
    for lane in 0..32u32 {
        let got = mem.read_u32((lane as usize) * 4).unwrap();
        assert_eq!(got, lane + 10);
    }

    // 2. Fragment shader with ; db_shader_control:, ; osg1:, ; encoding: raw s_nop splice,
    //    depth24_export + hdr_clamp_enabled + nan_scrub + sample_mask_demote (TailUbo128).
    let ps_asm = r#"
        ; stage: ps
        ; db_shader_control: 0x1000
        ; osg1: SV_Target0:float:xyzw
        v_mov_b32 v4, 0x47c35000
        s_nop 0 ; encoding: [0x00,0x00,0x80,0xbf]
        exp mrt0 v4, v1, v2, v3 done vm
        s_endpgm
    "#;
    let r2 = send(json!({
        "id": "ps-spec",
        "asm": ps_asm,
        "pc_tier": "tail_ubo128",
        "sample_mask_demote": true,
        "depth24_export": "d24",
        "hdr_clamp_enabled": true,
        "nan_scrub": true,
        "validate": true
    }));
    assert_eq!(r2["ok"], json!(true), "r2 failed: {r2}");
    assert_eq!(r2["manifest"]["uses_tail_ubo"], json!(true));
    let words2 = decode_hex_words(r2["spirv_hex"].as_str().unwrap());
    validate_spirv_both_envs(&words2, "bridge_ps_specialized");

    let mut tail_ubo = vec![0u8; 32];
    put_u32(&mut tail_ubo, 24, 0x5); // keep lanes 0 & 2, demote lanes 1 & 3
    let mut fenv = DispatchEnv::new().with_push_constants(vec![0u8; 128]);
    fenv.uniform_buffers
        .insert((1, 0), FlatBuffer::new(0, tail_ubo));
    let frag_cfg = InterpConfig {
        subgroup_size: 32,
        helper_ballot_policy: HelperBallotPolicy::StrictNonHelperZero,
        ..Default::default()
    };
    let ps_out =
        run_fragment_quad(&words2, &frag_cfg, &fenv, [false; 4]).expect("interp ps failed");
    assert!(!ps_out.invocations[0].is_helper);
    assert!(ps_out.invocations[1].is_helper);
    assert!(!ps_out.invocations[2].is_helper);
    assert!(ps_out.invocations[3].is_helper);
    // 100000.0f clamped to default SpecId 3 = 65504.0f!
    match ps_out.invocations[0].location_outputs.get(&0) {
        Some(InterpValue::Vec(comps)) => {
            assert_eq!(comps[0], Scalar::F32(65504.0));
        }
        other => panic!("unexpected MRT0 output: {other:?}"),
    }
    assert!(ps_out.invocations[0].frag_depth.is_some());

    // 3. Invalid request returns ok:false without killing the persistent bridge.
    let r_err = send(json!({
        "id": 3,
        "asm": "; stage: cs\ns_trap 0\ns_endpgm\n"
    }));
    assert_eq!(r_err["ok"], json!(false));
    assert!(r_err["error"].as_str().unwrap().contains("unsupported"));

    // 4. Cached follow-up request succeeds after error recovery.
    let r4 = send(json!({
        "id": 4,
        "asm": cs_asm
    }));
    assert_eq!(r4["ok"], json!(true));
    assert_eq!(r4["spirv_hex"], r1["spirv_hex"]);

    // 5. MUST-FIX #11: Branch label spanning inline `; encoding:` & label on `; encoding:` line,
    //    plus SHOULD-FIX #5 (`; mattr: -wavefrontsize64` -> Wave32, invalid stage -> error).
    let label_enc_asm = r#"
        ; stage: cs
        ; mattr: -wavefrontsize64
        s_branch .L_done
        s_nop 0 ; encoding: [0x00,0x00,0x80,0xbf]
        .L_done: s_nop 0 ; encoding: [0x00,0x00,0x80,0xbf]
        s_endpgm
    "#;
    let r5 = send(json!({
        "id": "label-enc",
        "asm": label_enc_asm,
        "validate": true
    }));
    assert_eq!(r5["ok"], json!(true), "r5 failed: {r5}");
    assert_eq!(r5["manifest"]["program_wave"], json!(32));
    let words5 = decode_hex_words(r5["spirv_hex"].as_str().unwrap());
    validate_spirv_both_envs(&words5, "bridge_label_across_encoding");

    let r_bad_stage = send(json!({
        "id": "bad-stage",
        "stage": "bogus_stage",
        "asm": "s_endpgm\n"
    }));
    assert_eq!(r_bad_stage["ok"], json!(false));
    assert!(
        r_bad_stage["error"]
            .as_str()
            .unwrap()
            .contains("unknown stage")
    );

    // 6. Clean shutdown.
    let r_quit = send(json!({ "id": 6, "cmd": "quit" }));
    assert_eq!(r_quit["ok"], json!(true));

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
}

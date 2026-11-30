//! Persistent newline-delimited JSON-RPC `--asm-bridge` worker over stdin/stdout.

use std::io::{self, BufRead, Write};

use crate::asm::CachedAssembler;
use crate::spec_json::{
    BridgeRequest, BridgeResponse, compile_asm_request_timed, err_response, ok_response,
};

/// Runs the persistent `--asm-bridge` loop reading one JSON request per line from `stdin`
/// and writing one JSON response per line to `stdout` (flushing after every response).
pub fn run_asm_bridge() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut assembler = CachedAssembler::default();

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: BridgeRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let resp = err_response(serde_json::Value::Null, format!("invalid JSON: {e}"));
                write_json_line(&mut out, &resp)?;
                continue;
            }
        };

        if matches!(req.cmd.as_deref(), Some("quit") | Some("exit")) {
            let resp = BridgeResponse {
                id: req.id,
                ok: true,
                spirv_b64: None,
                spirv_hex: None,
                spirv_words: None,
                manifest: None,
                llvm_mc_ms: None,
                compile_ms: None,
                diagnostics: vec!["bye".to_string()],
                error: None,
            };
            write_json_line(&mut out, &resp)?;
            break;
        }

        let include_words = req.include_words.unwrap_or(false);
        let include_hex = req.include_hex.unwrap_or(true);
        let resp = match compile_asm_request_timed(&mut assembler, &req) {
            Ok((compiled, diags, timings)) => {
                ok_response(req.id, &compiled, diags, include_words, include_hex, timings)
            }
            Err(err) => err_response(req.id, err),
        };
        write_json_line(&mut out, &resp)?;
    }

    Ok(())
}

fn write_json_line<W: Write>(w: &mut W, resp: &BridgeResponse) -> Result<(), String> {
    let encoded = serde_json::to_string(resp).map_err(|e| format!("JSON encode failed: {e}"))?;
    writeln!(w, "{encoded}").map_err(|e| format!("stdout write failed: {e}"))?;
    w.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    Ok(())
}

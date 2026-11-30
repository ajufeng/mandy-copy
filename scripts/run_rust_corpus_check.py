"""Parallel Rust shader compiler (`vk-spv-cli`) corpus benchmark and validation driver.

Reuses persistent `vk-spv-cli --asm-bridge` worker processes across N threads for `.asm`/`.s`
listings and invokes `vk-spv-cli compile` for binary `.bin`/`.dxbc`/`.fssm`/`.fspx` inputs,
optionally validating every emitted SPIR-V module with `spirv-val --target-env vulkan1.3`.

Standard library only; requires Python 3.11+ and contains zero game data.

Examples:
    python3 -W error -I scripts/run_rust_corpus_check.py --dir runtime/test/shaders
    python3 -W error -I scripts/run_rust_corpus_check.py --dir /path/to/shaders --workers 8 --limit 500 --json report.json
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import IO, Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CLI_CANDIDATES = (
    os.path.join(REPO_ROOT, "vulkan", "target", "release", "vk-spv-cli"),
    os.path.join(REPO_ROOT, "vulkan", "target", "release", "vk-spv-cli.exe"),
    os.path.join(REPO_ROOT, "vulkan", "target", "debug", "vk-spv-cli"),
    os.path.join(REPO_ROOT, "vulkan", "target", "debug", "vk-spv-cli.exe"),
)
DEFAULT_SPIRV_VAL = "/usr/bin/spirv-val"
DEFAULT_TIMEOUT_SECONDS = 30.0
TEXT_EXTENSIONS = frozenset({".asm", ".s"})
BINARY_EXTENSIONS = frozenset({".bin", ".dxbc", ".fssm", ".fspx"})
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | BINARY_EXTENSIONS

STAGE_ALIASES = {
    "cs": "cs",
    "compute": "cs",
    "ps": "ps",
    "fs": "ps",
    "fragment": "ps",
    "pixel": "ps",
    "vs": "vs",
    "vertex": "vs",
    "gs": "gs",
    "geometry": "gs",
    "ms": "ms",
    "mesh": "ms",
}

RE_SPVASM = re.compile(r"^\s*OpCapability\b", re.MULTILINE)
RE_ENDPGM = re.compile(r"\bs_endpgm\b")
RE_STAGE_DIRECTIVE = re.compile(r"^\s*;\s*stage\s*:\s*([^\s;]+)", re.MULTILINE | re.IGNORECASE)
RE_MATTR_DIRECTIVE = re.compile(r"^\s*;\s*mattr\s*:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
RE_EXP_PRIM = re.compile(r"\bexp\s+prim\b|\bMSG_GS_ALLOC_REQ\b")
RE_MSG_GS = re.compile(r"\bMSG_GS(?:_DONE)?\b")
RE_PS_OPS = re.compile(r"\bexp\s+(?:mrt\d+|mrtz|null)\b|\bv_interp_|\bimage_get_lod\b")
RE_VS_OPS = re.compile(r"\bexp\s+(?:pos|param)\d*\b")
RE_WAVE64_OPS = re.compile(
    r"\b(?:"
    r"s_\w+_b64\s+(?:exec|vcc)\b"
    r"|s_\w+_saveexec_b64\b"
    r"|s_\w+_wrexec_b64\b"
    r"|v_cmp\w*\s+vcc\b"
    r"|v_cndmask_b32\w*\s+[^,]+,[^,]+,[^,]+,\s*vcc\b"
    r"|\bexec\b"
    r")"
)
RE_WAVE32_REGS = re.compile(r"\b(?:exec_lo|vcc_lo)\b")


@dataclass
class ShaderOutcome:
    rel_path: str
    ext: str
    stage: str
    wave: int | None
    compiled_ok: bool
    spirv_val_checked: bool
    spirv_val_ok: bool
    spirv_bytes: int
    elapsed_ms: float
    llvm_mc_ms: float = 0.0
    compile_ms: float = 0.0
    spirv_val_ms: float = 0.0
    error_phase: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.rel_path,
            "ext": self.ext,
            "stage": self.stage,
            "wave": self.wave,
            "compiled_ok": self.compiled_ok,
            "spirv_val_checked": self.spirv_val_checked,
            "spirv_val_ok": self.spirv_val_ok,
            "spirv_bytes": self.spirv_bytes,
            "spirv_words": self.spirv_bytes // 4,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "llvm_mc_ms": round(self.llvm_mc_ms, 3),
            "compile_ms": round(self.compile_ms, 3),
            "spirv_val_ms": round(self.spirv_val_ms, 3),
            "error_phase": self.error_phase,
            "error_message": self.error_message,
        }


def to_posix_rel(path: str, base_dir: str) -> str:
    try:
        rel = os.path.relpath(path, base_dir)
    except ValueError:
        rel = path
    return rel.replace(os.sep, "/").replace("\\", "/")


def parse_shard_spec(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    parts = raw.split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid --shard `{raw}` (expected K/N, e.g. 0/4)")
    idx = int(parts[0])
    total = int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"invalid --shard `{raw}` (require 0 <= K < N)")
    return idx, total


def discover_shaders(
    root_dir: str,
    substr: str | None,
    limit: int | None,
    shard: tuple[int, int] | None,
) -> list[tuple[str, str]]:
    abs_root = os.path.abspath(root_dir)
    if not os.path.isdir(abs_root):
        raise FileNotFoundError(f"shader directory not found: {root_dir}")
    discovered: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(abs_root):
        dirs.sort()
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            full = os.path.join(root, fname)
            rel = to_posix_rel(full, abs_root)
            if substr and substr.lower() not in rel.lower():
                continue
            discovered.append((full, rel))
    discovered.sort(key=lambda item: item[1])
    if shard is not None:
        shard_idx, shard_total = shard
        discovered = [item for i, item in enumerate(discovered) if i % shard_total == shard_idx]
    if limit is not None:
        discovered = discovered[:limit]
    return discovered


def strip_comments(text: str) -> str:
    return "\n".join(line.split(";", 1)[0] for line in text.splitlines())


def parse_directive_stage(text: str) -> str | None:
    resolved: str | None = None
    for m in RE_STAGE_DIRECTIVE.finditer(text):
        val = m.group(1).strip().lower()
        resolved = STAGE_ALIASES.get(val, val)
    return resolved


def parse_directive_wave(text: str) -> int | None:
    resolved: int | None = None
    for m in RE_MATTR_DIRECTIVE.finditer(text):
        for tok in re.split(r"[,\s]+", m.group(1).strip()):
            lower = tok.lower()
            if lower in ("+wavefrontsize64", "wavefrontsize64", "-wavefrontsize32"):
                resolved = 64
            elif lower in ("+wavefrontsize32", "wavefrontsize32", "-wavefrontsize64"):
                resolved = 32
    return resolved


def infer_stage_from_stem(stem: str) -> str | None:
    for prefix, stage in (("cs_", "cs"), ("ps_", "ps"), ("vs_", "vs"), ("gs_", "gs"), ("ms_", "ms")):
        if stem.startswith(prefix):
            return stage
    return None


def infer_stage_and_wave(rel_path: str, text: str) -> tuple[str, int, bool, bool]:
    stem = os.path.splitext(os.path.basename(rel_path))[0].lower()
    body = strip_comments(text)

    directive_stage = parse_directive_stage(text)
    if directive_stage is not None:
        stage = directive_stage
    elif (stem_stage := infer_stage_from_stem(stem)) is not None:
        stage = stem_stage
    elif RE_EXP_PRIM.search(body):
        stage = "ms"
    elif RE_MSG_GS.search(body):
        stage = "gs"
    elif RE_PS_OPS.search(body):
        stage = "ps"
    elif RE_VS_OPS.search(body):
        stage = "vs"
    else:
        stage = "cs"

    directive_wave = parse_directive_wave(text)
    if directive_wave is not None:
        wave = directive_wave
    elif any(tok in stem for tok in ("w64", "wave64", "wm_", "wavemask")) or (
        stem.startswith("ms_") and not RE_WAVE32_REGS.search(body)
    ):
        wave = 64
    elif RE_WAVE64_OPS.search(body) and not RE_WAVE32_REGS.search(body):
        wave = 64
    else:
        wave = 32

    return stage, wave, directive_stage is not None, directive_wave is not None


def prepare_asm_payload(text: str) -> str:
    body = strip_comments(text)
    if RE_SPVASM.search(body):
        return text
    if not RE_ENDPGM.search(body):
        return text.rstrip() + "\n\ts_endpgm\n"
    return text


def resolve_cli_path(explicit: str | None) -> str:
    if explicit:
        if os.path.isfile(explicit):
            return explicit
        raise FileNotFoundError(f"vk-spv-cli not found at {explicit}")
    for candidate in DEFAULT_CLI_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    on_path = shutil.which("vk-spv-cli")
    if on_path:
        return on_path
    raise FileNotFoundError(
        "vk-spv-cli binary not found; build it with "
        "`cargo build --manifest-path vulkan/Cargo.toml --release -p vk-spv-cli --offline`"
    )


def resolve_spirv_val(explicit: str | None, disabled: bool) -> str | None:
    if disabled:
        return None
    if explicit:
        if os.path.isfile(explicit) and os.access(explicit, os.X_OK):
            return explicit
        raise FileNotFoundError(f"spirv-val not executable at {explicit}")
    on_path = shutil.which("spirv-val")
    if on_path:
        return on_path
    if os.path.isfile(DEFAULT_SPIRV_VAL) and os.access(DEFAULT_SPIRV_VAL, os.X_OK):
        return DEFAULT_SPIRV_VAL
    return None


def _safe_close_stream(stream: IO[str] | None) -> None:
    if stream is None:
        return
    try:
        if not stream.closed:
            stream.close()
    except OSError:
        pass


class PersistentAsmBridge:
    """Single persistent `vk-spv-cli --asm-bridge` worker with async pipe draining."""

    def __init__(
        self,
        cli_path: str,
        timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._timeout_s = timeout_s
        self._stop_event = stop_event
        self._close_lock = threading.Lock()
        self._closed = False
        self._stderr_lock = threading.Lock()
        self._stderr_lines: deque[str] = deque(maxlen=32)
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()

        self._proc = subprocess.Popen(
            [cli_path, "--asm-bridge"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, name="corpus-cli-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="corpus-cli-stderr", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _drain_stdout(self) -> None:
        stream = self._proc.stdout
        if stream is None:
            self._stdout_queue.put(None)
            return
        try:
            for line in stream:
                self._stdout_queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._stdout_queue.put(None)

    def _drain_stderr(self) -> None:
        stream = self._proc.stderr
        if stream is None:
            return
        try:
            for line in stream:
                with self._stderr_lock:
                    self._stderr_lines.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def _stderr_tail(self) -> str:
        with self._stderr_lock:
            return " | ".join(self._stderr_lines)

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        stdin = self._proc.stdin
        if stdin is None or stdin.closed:
            raise RuntimeError("vk-spv-cli --asm-bridge stdin is not open")
        encoded = json.dumps(payload, separators=(",", ":")) + "\n"
        try:
            stdin.write(encoded)
            stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge write failed (rc={self._proc.poll()}): {exc}; "
                f"stderr={self._stderr_tail()}"
            ) from exc

        deadline = time.monotonic() + self._timeout_s
        while True:
            if self._stop_event is not None and self._stop_event.is_set():
                self.close()
                raise InterruptedError("bridge request aborted by interrupt")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self.close()
                raise RuntimeError(
                    f"vk-spv-cli --asm-bridge timed out after {self._timeout_s:.1f}s "
                    f"on id={payload.get('id')!r}; stderr={self._stderr_tail()}"
                )
            try:
                line = self._stdout_queue.get(timeout=min(0.25, remaining))
                break
            except queue.Empty:
                continue

        if line is None:
            if self._stop_event is not None and self._stop_event.is_set():
                raise InterruptedError("bridge closed by interrupt")
            self._stderr_thread.join(timeout=0.5)
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge exited unexpectedly (rc={self._proc.poll()}): "
                f"{self._stderr_tail()}"
            )

        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge emitted invalid JSON for id={payload.get('id')!r}: {exc}"
            ) from exc
        if not isinstance(resp, dict) or resp.get("id") != payload.get("id"):
            raise RuntimeError(f"vk-spv-cli --asm-bridge malformed response for id={payload.get('id')!r}")
        return resp

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            if self._proc.poll() is None:
                stdin = self._proc.stdin
                if stdin is not None and not stdin.closed:
                    try:
                        stdin.write('{"id":"quit","cmd":"quit"}\n')
                        stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass
                _safe_close_stream(self._proc.stdin)
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=2)
        finally:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
                except BaseException:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
            _safe_close_stream(self._proc.stdin)
            self._stdout_thread.join(timeout=1.0)
            self._stderr_thread.join(timeout=1.0)
            _safe_close_stream(self._proc.stdout)
            _safe_close_stream(self._proc.stderr)


def run_spirv_val(
    spirv_val_path: str, spirv_bytes: bytes, timeout_s: float = DEFAULT_TIMEOUT_SECONDS
) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [spirv_val_path, "--target-env", "vulkan1.3", "-"],
            input=spirv_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"spirv-val timed out after {timeout_s:.1f}s"
    except OSError as exc:
        return False, f"spirv-val execution error: {exc}"
    if proc.returncode == 0:
        return True, ""
    err = proc.stderr.decode("utf-8", errors="replace").strip()
    if not err:
        err = proc.stdout.decode("utf-8", errors="replace").strip()
    return False, err or f"spirv-val exited with status {proc.returncode}"


def process_text_shader(
    bridge: PersistentAsmBridge,
    req_id: int,
    full_path: str,
    rel_path: str,
    ext: str,
    spirv_val_path: str | None,
    timeout_s: float,
) -> ShaderOutcome:
    t0 = time.monotonic()
    with open(full_path, "r", encoding="utf-8", errors="replace") as fh:
        raw_text = fh.read()
    payload_asm = prepare_asm_payload(raw_text)
    stage, wave, has_stage_dir, has_wave_dir = infer_stage_and_wave(rel_path, payload_asm)
    stem = os.path.splitext(os.path.basename(rel_path))[0]

    req: dict[str, Any] = {
        "id": req_id,
        "name": stem,
        "asm": payload_asm,
        "validate": False,
        "include_hex": False,
    }
    if not has_stage_dir:
        req["stage"] = stage
    if not has_wave_dir:
        req["wave"] = wave

    t_bridge = time.monotonic()
    resp = bridge.request(req)
    bridge_ms = (time.monotonic() - t_bridge) * 1000.0
    llvm_mc_ms = float(resp.get("llvm_mc_ms") or 0.0)
    compile_ms = float(resp.get("compile_ms") if resp.get("compile_ms") is not None else max(0.0, bridge_ms - llvm_mc_ms))
    if resp.get("ok"):
        try:
            spv_bytes = base64.b64decode(resp.get("spirv_b64") or "", validate=True)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge emitted invalid base64 for id={req_id!r}: {exc}"
            ) from exc
        if spirv_val_path is not None:
            t_val = time.monotonic()
            val_ok, val_err = run_spirv_val(spirv_val_path, spv_bytes, timeout_s=timeout_s)
            spirv_val_ms = (time.monotonic() - t_val) * 1000.0
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return ShaderOutcome(
                rel_path=rel_path,
                ext=ext,
                stage=stage,
                wave=wave,
                compiled_ok=True,
                spirv_val_checked=True,
                spirv_val_ok=val_ok,
                spirv_bytes=len(spv_bytes),
                elapsed_ms=elapsed_ms,
                llvm_mc_ms=llvm_mc_ms,
                compile_ms=compile_ms,
                spirv_val_ms=spirv_val_ms,
                error_phase=None if val_ok else "spirv_val",
                error_message=None if val_ok else val_err,
            )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return ShaderOutcome(
            rel_path=rel_path,
            ext=ext,
            stage=stage,
            wave=wave,
            compiled_ok=True,
            spirv_val_checked=False,
            spirv_val_ok=False,
            spirv_bytes=len(spv_bytes),
            elapsed_ms=elapsed_ms,
            llvm_mc_ms=llvm_mc_ms,
            compile_ms=compile_ms,
            spirv_val_ms=0.0,
        )

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return ShaderOutcome(
        rel_path=rel_path,
        ext=ext,
        stage=stage,
        wave=wave,
        compiled_ok=False,
        spirv_val_checked=False,
        spirv_val_ok=False,
        spirv_bytes=0,
        elapsed_ms=elapsed_ms,
        llvm_mc_ms=llvm_mc_ms,
        compile_ms=compile_ms,
        error_phase="compile",
        error_message=str(resp.get("error") or "unknown bridge error").strip(),
    )


def process_binary_shader(
    cli_path: str,
    full_path: str,
    rel_path: str,
    ext: str,
    spirv_val_path: str | None,
    timeout_s: float,
    tmp_dir: str,
    req_id: int,
) -> ShaderOutcome:
    t0 = time.monotonic()
    out_spv = os.path.join(tmp_dir, f"shader_{req_id}.spv")
    stem = os.path.splitext(os.path.basename(rel_path))[0].lower()
    stage = infer_stage_from_stem(stem) or ("container" if ext != ".bin" else "cs")
    wave: int | None = None
    cmd = [cli_path, "compile", full_path, "-o", out_spv]
    if ext == ".bin":
        cmd.extend(["--stage", stage])
        wave = 64 if any(tok in stem for tok in ("w64", "wave64")) else 32
        cmd.append("--wave64" if wave == 64 else "--wave32")

    try:
        t_comp = time.monotonic()
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            check=False,
        )
        compile_ms = (time.monotonic() - t_comp) * 1000.0
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            if not err:
                err = proc.stdout.decode("utf-8", errors="replace").strip()
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return ShaderOutcome(
                rel_path=rel_path,
                ext=ext,
                stage=stage,
                wave=wave,
                compiled_ok=False,
                spirv_val_checked=False,
                spirv_val_ok=False,
                spirv_bytes=0,
                elapsed_ms=elapsed_ms,
                compile_ms=compile_ms,
                error_phase="compile",
                error_message=err or f"vk-spv-cli exited with status {proc.returncode}",
            )
        with open(out_spv, "rb") as fh:
            spv_bytes = fh.read()
        if spirv_val_path is not None:
            t_val = time.monotonic()
            val_ok, val_err = run_spirv_val(spirv_val_path, spv_bytes, timeout_s=timeout_s)
            spirv_val_ms = (time.monotonic() - t_val) * 1000.0
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return ShaderOutcome(
                rel_path=rel_path,
                ext=ext,
                stage=stage,
                wave=wave,
                compiled_ok=True,
                spirv_val_checked=True,
                spirv_val_ok=val_ok,
                spirv_bytes=len(spv_bytes),
                elapsed_ms=elapsed_ms,
                compile_ms=compile_ms,
                spirv_val_ms=spirv_val_ms,
                error_phase=None if val_ok else "spirv_val",
                error_message=None if val_ok else val_err,
            )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return ShaderOutcome(
            rel_path=rel_path,
            ext=ext,
            stage=stage,
            wave=wave,
            compiled_ok=True,
            spirv_val_checked=False,
            spirv_val_ok=False,
            spirv_bytes=len(spv_bytes),
            elapsed_ms=elapsed_ms,
            compile_ms=compile_ms,
        )
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return ShaderOutcome(
            rel_path=rel_path,
            ext=ext,
            stage=stage,
            wave=wave,
            compiled_ok=False,
            spirv_val_checked=False,
            spirv_val_ok=False,
            spirv_bytes=0,
            elapsed_ms=elapsed_ms,
            error_phase="compile",
            error_message=f"vk-spv-cli timed out after {timeout_s:.1f}s",
        )
    except OSError as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return ShaderOutcome(
            rel_path=rel_path,
            ext=ext,
            stage=stage,
            wave=wave,
            compiled_ok=False,
            spirv_val_checked=False,
            spirv_val_ok=False,
            spirv_bytes=0,
            elapsed_ms=elapsed_ms,
            error_phase="compile",
            error_message=f"vk-spv-cli I/O error: {exc}",
        )
    finally:
        try:
            if os.path.exists(out_spv):
                os.remove(out_spv)
        except OSError:
            pass


def normalize_error_bucket(phase: str | None, msg: str | None) -> str:
    first = ((msg or "unknown").splitlines() or ["unknown"])[0].strip() or "unknown"
    # Collapse line/column/pc specifics so similar root causes aggregate cleanly.
    first = re.sub(r"<stdin>:\d+:\d+:\s*", "", first)
    first = re.sub(r"\bat pc 0x[0-9a-fA-F]+\b", "at pc <hex>", first)
    first = first[:120]
    return f"{phase or 'error'}: {first}"


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_workers = min(os.cpu_count() or 1, 8)
    parser = argparse.ArgumentParser(
        description="Parallel vk-spv-cli + spirv-val 1.3 benchmark/validation sweep over a shader directory."
    )
    parser.add_argument(
        "--dir",
        required=True,
        help="Root directory to scan recursively for .asm/.s/.bin/.dxbc/.fssm/.fspx shaders",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Number of parallel worker threads / persistent bridge processes (default: {default_workers})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most M discovered shaders",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help="Optional shard selector K/N (e.g. 0/4) for deterministic multi-host splitting",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Only include shaders whose relative path contains this case-insensitive substring",
    )
    parser.add_argument(
        "--cli",
        default=None,
        help="Path to vk-spv-cli binary (default: auto-detect vulkan/target/{release,debug}/vk-spv-cli)",
    )
    parser.add_argument(
        "--spirv-val",
        default=None,
        help="Path to spirv-val binary (default: PATH lookup, then /usr/bin/spirv-val)",
    )
    parser.add_argument(
        "--no-spirv-val",
        action="store_true",
        help="Skip external spirv-val --target-env vulkan1.3 validation",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Per-shader timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Write structured JSON report to <path> (or '-' for stdout)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any shader fails compilation or spirv-val validation",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print individual failure lines",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be >= 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        print("error: --timeout must be a finite number > 0", file=sys.stderr)
        return 2

    try:
        shard = parse_shard_spec(args.shard)
        cli_path = resolve_cli_path(args.cli)
        spirv_val_path = resolve_spirv_val(args.spirv_val, args.no_spirv_val)
        items = discover_shaders(args.dir, args.filter, args.limit, shard)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not items:
        print(f"error: no supported shaders found under `{args.dir}`", file=sys.stderr)
        return 2

    worker_count = min(args.workers, len(items))
    work_q: queue.Queue[tuple[int, str, str] | None] = queue.Queue()
    for idx, (full_path, rel_path) in enumerate(items):
        work_q.put((idx, full_path, rel_path))
    for _ in range(worker_count):
        work_q.put(None)

    outcomes: list[ShaderOutcome | None] = [None] * len(items)
    fatal_errors: list[str] = []
    fatal_lock = threading.Lock()
    bridges_lock = threading.Lock()
    active_bridges: set[PersistentAsmBridge] = set()
    stop_event = threading.Event()

    def register_bridge(b: PersistentAsmBridge) -> None:
        with bridges_lock:
            active_bridges.add(b)

    def unregister_bridge(b: PersistentAsmBridge) -> None:
        with bridges_lock:
            active_bridges.discard(b)

    def worker_fn(worker_idx: int) -> None:
        bridge: PersistentAsmBridge | None = None
        tmp_dir: str | None = None
        try:
            while not stop_event.is_set():
                try:
                    item = work_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                req_id, full_path, rel_path = item
                ext = os.path.splitext(full_path)[1].lower()
                if ext in TEXT_EXTENSIONS:
                    if bridge is None:
                        bridge = PersistentAsmBridge(
                            cli_path, timeout_s=args.timeout, stop_event=stop_event
                        )
                        register_bridge(bridge)
                    item_t0 = time.monotonic()
                    try:
                        outcome = process_text_shader(
                            bridge, req_id, full_path, rel_path, ext, spirv_val_path, args.timeout
                        )
                    except InterruptedError:
                        break
                    except RuntimeError as exc:
                        # Recycle crashed/timed-out bridge so remaining items on this worker proceed.
                        unregister_bridge(bridge)
                        bridge.close()
                        bridge = None
                        outcome = ShaderOutcome(
                            rel_path=rel_path,
                            ext=ext,
                            stage="unknown",
                            wave=None,
                            compiled_ok=False,
                            spirv_val_checked=False,
                            spirv_val_ok=False,
                            spirv_bytes=0,
                            elapsed_ms=(time.monotonic() - item_t0) * 1000.0,
                            error_phase="bridge",
                            error_message=str(exc),
                        )
                else:
                    if tmp_dir is None:
                        tmp_dir = tempfile.mkdtemp(prefix=f"vk_corpus_w{worker_idx}_")
                    outcome = process_binary_shader(
                        cli_path, full_path, rel_path, ext, spirv_val_path, args.timeout, tmp_dir, req_id
                    )
                outcomes[req_id] = outcome
        except BaseException as exc:  # pragma: no cover - defensive worker guard
            with fatal_lock:
                fatal_errors.append(f"worker {worker_idx}: {exc}")
            stop_event.set()
        finally:
            if bridge is not None:
                unregister_bridge(bridge)
                bridge.close()
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    t0 = time.monotonic()
    threads = [
        threading.Thread(target=worker_fn, args=(w,), name=f"corpus-worker-{w}")
        for w in range(worker_count)
    ]
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.1)
    except KeyboardInterrupt:
        stop_event.set()
        with bridges_lock:
            snapshot = list(active_bridges)
        for b in snapshot:
            b.close()
        for t in threads:
            t.join(timeout=5.0)
        print("interrupted by user", file=sys.stderr)
        return 130

    elapsed_s = time.monotonic() - t0
    if fatal_errors:
        for err in fatal_errors:
            print(f"error: {err}", file=sys.stderr)
        return 2

    finished: list[ShaderOutcome] = [o for o in outcomes if o is not None]
    total = len(finished)
    compiled_ok = sum(1 for o in finished if o.compiled_ok)
    compile_failed = total - compiled_ok
    spv_checked = sum(1 for o in finished if o.spirv_val_checked)
    spv_valid = sum(1 for o in finished if o.spirv_val_checked and o.spirv_val_ok)
    spv_failed = spv_checked - spv_valid
    total_spv_bytes = sum(o.spirv_bytes for o in finished)
    total_spv_words = total_spv_bytes // 4
    mean_spv_words = (total_spv_words / compiled_ok) if compiled_ok else 0.0
    latencies = sorted(o.elapsed_ms for o in finished)
    llvm_mc_times = sorted(o.llvm_mc_ms for o in finished)
    compile_times = sorted(o.compile_ms for o in finished)
    spirv_val_times = sorted(o.spirv_val_ms for o in finished if o.spirv_val_checked)

    def summarize_ms(vals: list[float]) -> dict[str, float]:
        n = len(vals)
        return {
            "total_ms": round(sum(vals), 3),
            "mean": round(sum(vals) / n, 3) if n else 0.0,
            "p50": round(percentile(vals, 0.50), 3),
            "p95": round(percentile(vals, 0.95), 3),
            "max": round(vals[-1], 3) if n else 0.0,
        }

    ext_counts = Counter(o.ext for o in finished)
    stage_counts = Counter(o.stage for o in finished)
    err_buckets = Counter(
        normalize_error_bucket(o.error_phase, o.error_message)
        for o in finished
        if o.error_phase is not None
    )
    throughput = total / elapsed_s if elapsed_s > 0 else 0.0

    report = {
        "dir": args.dir,
        "cli": cli_path,
        "spirv_val": spirv_val_path,
        "workers": worker_count,
        "shard": args.shard,
        "elapsed_seconds": round(elapsed_s, 3),
        "throughput_shaders_per_sec": round(throughput, 2),
        "summary": {
            "total": total,
            "compiled_ok": compiled_ok,
            "compile_failed": compile_failed,
            "spirv_val_checked": spv_checked,
            "spirv_val_valid": spv_valid,
            "spirv_val_failed": spv_failed,
            "total_spirv_bytes": total_spv_bytes,
            "total_spirv_words": total_spv_words,
            "mean_spirv_words": round(mean_spv_words, 1),
            "by_extension": dict(sorted(ext_counts.items())),
            "by_stage": dict(sorted(stage_counts.items())),
            "latency_ms": {
                "mean": round(sum(latencies) / total, 3) if total else 0.0,
                "p50": round(percentile(latencies, 0.50), 3),
                "p95": round(percentile(latencies, 0.95), 3),
                "max": round(latencies[-1], 3) if latencies else 0.0,
            },
            "timing_breakdown_ms": {
                "llvm_mc": summarize_ms(llvm_mc_times),
                "compile": summarize_ms(compile_times),
                "spirv_val": summarize_ms(spirv_val_times),
            },
            "top_error_categories": dict(err_buckets.most_common(15)),
        },
        "outcomes": [o.to_dict() for o in finished],
    }

    json_to_stdout = args.json == "-"
    if not json_to_stdout:
        comp_pct = (100.0 * compiled_ok / total) if total else 0.0
        val_pct = (100.0 * spv_valid / compiled_ok) if compiled_ok else 0.0
        tb = report["summary"]["timing_breakdown_ms"]
        print("Rust Shader Corpus Check Summary (vk-spv-cli)")
        print("=============================================")
        print(f"  Directory            : {args.dir}")
        print(f"  CLI binary           : {cli_path}")
        print(f"  spirv-val            : {spirv_val_path or 'disabled/unavailable'}")
        print(f"  Workers              : {worker_count}")
        print(f"  Total shaders        : {total} ({', '.join(f'{k}={v}' for k, v in sorted(ext_counts.items()))})")
        print(f"  Rust compiled OK     : {compiled_ok} / {total} ({comp_pct:.1f}%)")
        if spirv_val_path:
            print(
                f"  spirv-val valid (1.3): {spv_valid} / {compiled_ok} compiled "
                f"({val_pct:.1f}%, {spv_failed} failed)"
            )
        print(
            f"  SPIR-V size          : {total_spv_words:,} words "
            f"({total_spv_bytes / (1024 * 1024):.2f} MiB, mean {mean_spv_words:.1f} words/shader)"
        )
        print(
            f"  Throughput           : {throughput:.1f} shaders/s "
            f"(elapsed {elapsed_s:.2f}s, p50={report['summary']['latency_ms']['p50']:.1f}ms, "
            f"p95={report['summary']['latency_ms']['p95']:.1f}ms)"
        )
        print(
            f"  Phase breakdown (CPU): llvm-mc={tb['llvm_mc']['total_ms'] / 1000.0:.2f}s "
            f"(mean {tb['llvm_mc']['mean']:.2f}ms), "
            f"compile={tb['compile']['total_ms'] / 1000.0:.2f}s "
            f"(mean {tb['compile']['mean']:.2f}ms), "
            f"spirv-val={tb['spirv_val']['total_ms'] / 1000.0:.2f}s "
            f"(mean {tb['spirv_val']['mean']:.2f}ms)"
        )
        if err_buckets:
            print("\nTop failure categories:")
            for bucket, count in err_buckets.most_common(10):
                print(f"  {count:4d}x  {bucket}")
        if args.verbose:
            failures = [o for o in finished if o.error_phase is not None]
            if failures:
                print("\nIndividual failures:")
                for o in failures:
                    first = ((o.error_message or "unknown").splitlines() or ["unknown"])[0][:140]
                    print(f"  [{o.error_phase}] {o.rel_path} ({o.stage}/w{o.wave}): {first}")

    if args.json:
        encoded = json.dumps(report, indent=2) + "\n"
        if json_to_stdout:
            sys.stdout.write(encoded)
        else:
            try:
                with open(args.json, "w", encoding="utf-8") as fh:
                    fh.write(encoded)
            except OSError as exc:
                print(f"error: failed to write JSON report to '{args.json}': {exc}", file=sys.stderr)
                return 2

    if args.strict and (compile_failed > 0 or spv_failed > 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

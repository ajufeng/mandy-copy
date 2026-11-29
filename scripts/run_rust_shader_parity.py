"""Run Rust shader compiler (`vk-spv-cli --asm-bridge`) parity over tests/semantic/ fixtures.

Standard library only; requires Python 3.11+ (`tomllib`) and zero game data.

Examples:
    python3 -I scripts/run_rust_shader_parity.py
    python3 -I scripts/run_rust_shader_parity.py --check-divergences docs/shader_rust_divergences.toml
    python3 -I scripts/run_rust_shader_parity.py --filter cs_w32 --limit 20 --json report.json
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import IO, Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FIXTURES_DIR = os.path.join(REPO_ROOT, "tests", "semantic")
DEFAULT_CLI_CANDIDATES = (
    os.path.join(REPO_ROOT, "vulkan", "target", "release", "vk-spv-cli"),
    os.path.join(REPO_ROOT, "vulkan", "target", "release", "vk-spv-cli.exe"),
    os.path.join(REPO_ROOT, "vulkan", "target", "debug", "vk-spv-cli"),
    os.path.join(REPO_ROOT, "vulkan", "target", "debug", "vk-spv-cli.exe"),
)
DEFAULT_SPIRV_VAL = "/usr/bin/spirv-val"
DEFAULT_TIMEOUT_SECONDS = 30.0
VALID_DIVERGENCE_KINDS = frozenset({"intentional", "todo_m3"})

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


@dataclass(frozen=True)
class DivergenceEntry:
    fixture: str
    category: str
    kind: str
    reason: str
    target: str


@dataclass
class FixtureOutcome:
    fixture: str
    stage: str
    wave: int
    compiled_ok: bool
    spirv_val_checked: bool
    spirv_val_ok: bool
    error_phase: str | None = None
    error_message: str | None = None
    divergence_kind: str | None = None
    divergence_category: str | None = None
    unexpected_failure: bool = False
    stale_divergence: bool = False
    validation_skipped_divergence: bool = False
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture": self.fixture,
            "stage": self.stage,
            "wave": self.wave,
            "compiled_ok": self.compiled_ok,
            "spirv_val_checked": self.spirv_val_checked,
            "spirv_val_ok": self.spirv_val_ok,
            "error_phase": self.error_phase,
            "error_message": self.error_message,
            "divergence_kind": self.divergence_kind,
            "divergence_category": self.divergence_category,
            "unexpected_failure": self.unexpected_failure,
            "stale_divergence": self.stale_divergence,
            "validation_skipped_divergence": self.validation_skipped_divergence,
        }


def to_repo_posix(path: str) -> str:
    abs_path = os.path.abspath(path)
    try:
        rel = os.path.relpath(abs_path, REPO_ROOT)
    except ValueError:
        rel = abs_path
    return rel.replace(os.sep, "/").replace("\\", "/")


def discover_fixtures(fixtures_dir: str, substr: str | None, limit: int | None) -> list[str]:
    found: list[str] = []
    for root, dirs, files in os.walk(fixtures_dir):
        dirs.sort()
        for fname in sorted(files):
            lower = fname.lower()
            if not (lower.endswith(".asm") or lower.endswith(".s")):
                continue
            full = os.path.join(root, fname)
            rel = to_repo_posix(full)
            if substr and substr.lower() not in rel.lower():
                continue
            found.append(full)
    found.sort(key=to_repo_posix)
    if limit is not None:
        found = found[:limit]
    return found


def strip_comments(text: str) -> str:
    return "\n".join(line.split(";", 1)[0] for line in text.splitlines())


def parse_directive_stage(text: str) -> str | None:
    resolved: str | None = None
    for m in RE_STAGE_DIRECTIVE.finditer(text):
        val = m.group(1).strip().lower()
        resolved = STAGE_ALIASES.get(val, val)
    return resolved


def parse_directive_wave(text: str) -> int | None:
    """Parse `; mattr:` wavefrontsize tokens matching `vk-spv-cli/src/asm.rs:155-169`."""
    resolved: int | None = None
    for m in RE_MATTR_DIRECTIVE.finditer(text):
        for tok in re.split(r"[,\s]+", m.group(1).strip()):
            lower = tok.lower()
            if lower in ("+wavefrontsize64", "wavefrontsize64", "-wavefrontsize32"):
                resolved = 64
            elif lower in ("+wavefrontsize32", "wavefrontsize32", "-wavefrontsize64"):
                resolved = 32
    return resolved


def infer_stage_and_wave(rel_path: str, text: str) -> tuple[str, int, bool, bool]:
    stem = os.path.splitext(os.path.basename(rel_path))[0].lower()
    body = strip_comments(text)

    directive_stage = parse_directive_stage(text)
    if directive_stage is not None:
        stage = directive_stage
    elif stem.startswith("cs_"):
        stage = "cs"
    elif stem.startswith("ps_"):
        stage = "ps"
    elif stem.startswith("vs_"):
        stage = "vs"
    elif stem.startswith("gs_"):
        stage = "gs"
    elif stem.startswith("ms_"):
        stage = "ms"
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
    elif any(tok in stem for tok in ("w64", "wave64", "wm_", "wavemask")) or stem.startswith("ms_"):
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


def load_divergences(path: str) -> dict[str, DivergenceEntry]:
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    raw_entries = data.get("divergence", [])
    if not isinstance(raw_entries, list):
        raise ValueError(f"{path}: expected [[divergence]] array of tables")

    entries: dict[str, DivergenceEntry] = {}
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: divergence[{idx}] is not a table")
        for key in ("fixture", "category", "kind", "reason", "target"):
            val = item.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{path}: divergence[{idx}] missing non-empty string `{key}`")
        kind = item["kind"].strip()
        if kind not in VALID_DIVERGENCE_KINDS:
            raise ValueError(
                f"{path}: divergence[{idx}] invalid kind `{kind}` (expected one of {sorted(VALID_DIVERGENCE_KINDS)})"
            )
        fixture = item["fixture"].strip().replace("\\", "/")
        if fixture in entries:
            raise ValueError(f"{path}: duplicate divergence entry for `{fixture}`")
        entries[fixture] = DivergenceEntry(
            fixture=fixture,
            category=item["category"].strip(),
            kind=kind,
            reason=item["reason"].strip(),
            target=item["target"].strip(),
        )
    return entries


def _safe_close_stream(stream: IO[str] | None) -> None:
    if stream is None:
        return
    try:
        if not stream.closed:
            stream.close()
    except OSError:
        pass


class PersistentAsmBridge:
    """Single persistent `vk-spv-cli --asm-bridge` JSON-RPC worker with bounded async pipe draining."""

    def __init__(self, cli_path: str, timeout_s: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self._timeout_s = timeout_s
        self._closed = False
        self._stderr_lock = threading.Lock()
        self._stderr_lines: deque[str] = deque(maxlen=64)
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
            target=self._drain_stdout, name="vk-spv-cli-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="vk-spv-cli-stderr", daemon=True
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

    def __enter__(self) -> PersistentAsmBridge:
        return self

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

        try:
            line = self._stdout_queue.get(timeout=self._timeout_s)
        except queue.Empty as exc:
            self.close()
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge timed out after {self._timeout_s:.1f}s "
                f"on id={payload.get('id')!r}; stderr={self._stderr_tail()}"
            ) from exc

        if line is None:
            self._stderr_thread.join(timeout=0.5)
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge terminated unexpectedly (rc={self._proc.poll()}): "
                f"{self._stderr_tail()}"
            )

        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge emitted invalid JSON for id={payload.get('id')!r}: {exc}"
            ) from exc

        if not isinstance(resp, dict):
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge emitted non-object JSON response for id={payload.get('id')!r}"
            )
        if resp.get("id") != payload.get("id"):
            raise RuntimeError(
                f"vk-spv-cli --asm-bridge response id mismatch: expected {payload.get('id')!r}, "
                f"got {resp.get('id')!r}"
            )
        return resp

    def close(self) -> None:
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

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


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


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run persistent vk-spv-cli --asm-bridge parity verification on tests/semantic/ fixtures."
    )
    parser.add_argument(
        "--fixtures-dir",
        default=DEFAULT_FIXTURES_DIR,
        help="Root directory to scan recursively for .asm/.s fixtures (default: tests/semantic)",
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
        help="Per-fixture timeout in seconds for bridge/spirv-val calls (default: 30)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run at most N discovered fixtures",
    )
    parser.add_argument(
        "--filter",
        default=None,
        help="Run only fixtures whose relative path contains this case-insensitive substring",
    )
    parser.add_argument(
        "--check-divergences",
        default=None,
        help="Path to TOML divergence register (e.g. docs/shader_rust_divergences.toml)",
    )
    parser.add_argument(
        "--strict-stale",
        action="store_true",
        help="Exit non-zero if a registered divergence now compiles and validates cleanly",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Write structured JSON report to <path> (or '-' for stdout)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print per-fixture outcomes and tracked divergences",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be >= 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        print("error: --timeout must be a finite number > 0", file=sys.stderr)
        return 2

    try:
        cli_path = resolve_cli_path(args.cli)
        spirv_val_path = resolve_spirv_val(args.spirv_val, args.no_spirv_val)
        divergences: dict[str, DivergenceEntry] = (
            load_divergences(args.check_divergences) if args.check_divergences else {}
        )
    except (FileNotFoundError, OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    fixtures = discover_fixtures(args.fixtures_dir, args.filter, args.limit)
    if not fixtures:
        print("error: no .asm/.s fixtures discovered", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    outcomes: list[FixtureOutcome] = []

    try:
        with PersistentAsmBridge(cli_path, timeout_s=args.timeout) as bridge:
            for idx, path in enumerate(fixtures):
                rel = to_repo_posix(path)
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    raw_text = fh.read()
                payload_asm = prepare_asm_payload(raw_text)
                stage, wave, has_stage_dir, has_wave_dir = infer_stage_and_wave(rel, payload_asm)
                stem = os.path.splitext(os.path.basename(rel))[0]

                req: dict[str, Any] = {
                    "id": idx,
                    "name": stem,
                    "asm": payload_asm,
                    "validate": False,
                }
                if not has_stage_dir:
                    req["stage"] = stage
                if not has_wave_dir:
                    req["wave"] = wave

                resp = bridge.request(req)
                diags = list(resp.get("diagnostics") or [])

                if resp.get("ok"):
                    compiled_ok = True
                    spirv_val_checked = spirv_val_path is not None
                    spirv_val_ok = True
                    err_phase: str | None = None
                    err_msg: str | None = None
                    if spirv_val_path is not None:
                        spv_b64 = resp.get("spirv_b64") or ""
                        spv_bytes = base64.b64decode(spv_b64)
                        spirv_val_ok, val_err = run_spirv_val(
                            spirv_val_path, spv_bytes, timeout_s=args.timeout
                        )
                        if not spirv_val_ok:
                            err_phase = "spirv_val"
                            err_msg = val_err
                else:
                    compiled_ok = False
                    spirv_val_checked = False
                    spirv_val_ok = False
                    err_phase = "compile"
                    err_msg = str(resp.get("error") or "unknown bridge error").strip()

                passed = compiled_ok and (not spirv_val_checked or spirv_val_ok)
                div = divergences.get(rel)
                # Do not report a `spirv_val*` divergence as stale when spirv-val was skipped.
                val_skipped_div = (
                    passed
                    and div is not None
                    and not spirv_val_checked
                    and div.category.startswith("spirv_val")
                )

                outcome = FixtureOutcome(
                    fixture=rel,
                    stage=stage,
                    wave=wave,
                    compiled_ok=compiled_ok,
                    spirv_val_checked=spirv_val_checked,
                    spirv_val_ok=spirv_val_ok,
                    error_phase=err_phase,
                    error_message=err_msg,
                    divergence_kind=div.kind if div else None,
                    divergence_category=div.category if div else None,
                    unexpected_failure=(not passed and div is None),
                    stale_divergence=(passed and div is not None and not val_skipped_div),
                    validation_skipped_divergence=val_skipped_div,
                    diagnostics=diags,
                )
                outcomes.append(outcome)
    except KeyboardInterrupt:
        print("interrupted by user", file=sys.stderr)
        return 130
    except (RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    elapsed_s = time.monotonic() - t0

    total = len(outcomes)
    compiled_ok_count = sum(1 for o in outcomes if o.compiled_ok)
    spirv_val_ok_count = sum(1 for o in outcomes if o.spirv_val_checked and o.spirv_val_ok)
    spirv_val_fail_count = sum(1 for o in outcomes if o.spirv_val_checked and not o.spirv_val_ok)
    tracked_divergences = [
        o for o in outcomes if o.error_phase is not None and not o.unexpected_failure
    ]
    unexpected_failures = [o for o in outcomes if o.unexpected_failure]
    stale_divergences = [o for o in outcomes if o.stale_divergence]
    val_skipped_divergences = [o for o in outcomes if o.validation_skipped_divergence]
    kind_counts = Counter(o.divergence_kind for o in tracked_divergences)
    cat_counts = Counter(o.divergence_category for o in tracked_divergences)

    # Report any TOML entries referencing non-existent fixture files (when running unfiltered).
    missing_fixture_entries: list[str] = []
    if args.check_divergences and not args.filter and args.limit is None:
        discovered_set = {o.fixture for o in outcomes}
        for reg_fixture in sorted(divergences):
            if reg_fixture not in discovered_set:
                missing_fixture_entries.append(reg_fixture)

    report = {
        "cli": to_repo_posix(cli_path),
        "spirv_val": spirv_val_path,
        "divergences_file": args.check_divergences,
        "elapsed_seconds": round(elapsed_s, 3),
        "summary": {
            "total_fixtures": total,
            "rust_compiled_ok": compiled_ok_count,
            "spirv_val_valid": spirv_val_ok_count,
            "spirv_val_failed": spirv_val_fail_count,
            "tracked_divergences": len(tracked_divergences),
            "tracked_intentional": kind_counts.get("intentional", 0),
            "tracked_todo_m3": kind_counts.get("todo_m3", 0),
            "validation_skipped_divergences": len(val_skipped_divergences),
            "unexpected_failures": len(unexpected_failures),
            "stale_divergences": len(stale_divergences),
            "missing_divergence_targets": len(missing_fixture_entries),
            "divergence_categories": dict(sorted(cat_counts.items())),
        },
        "outcomes": [o.to_dict() for o in outcomes],
    }

    json_to_stdout = args.json == "-"
    if not json_to_stdout:
        print("Rust Shader Compiler Parity Summary (vk-spv-cli --asm-bridge)")
        print("=============================================================")
        print(f"  CLI binary           : {report['cli']}")
        print(f"  spirv-val            : {spirv_val_path or 'disabled/unavailable'}")
        if args.check_divergences:
            print(f"  Divergence register  : {args.check_divergences} ({len(divergences)} entries)")
        print(f"  Total fixtures       : {total}")
        print(f"  Rust compiled OK     : {compiled_ok_count} / {total}")
        if spirv_val_path:
            print(
                f"  spirv-val valid (1.3): {spirv_val_ok_count} / {compiled_ok_count} "
                f"compiled ({spirv_val_fail_count} failed)"
            )
        print(
            f"  Tracked divergences  : {len(tracked_divergences)} "
            f"(intentional={kind_counts.get('intentional', 0)}, todo_m3={kind_counts.get('todo_m3', 0)})"
        )
        if val_skipped_divergences:
            print(f"  Unchecked spv-val div: {len(val_skipped_divergences)} (spirv-val disabled)")
        print(f"  Unexpected failures  : {len(unexpected_failures)}")
        print(f"  Stale divergences    : {len(stale_divergences)}")
        print(f"  Elapsed              : {elapsed_s:.2f}s")

        if args.verbose and tracked_divergences:
            print("\nTracked divergences:")
            for o in tracked_divergences:
                first = (o.error_message or "").splitlines()[0][:120]
                print(
                    f"  [{o.divergence_kind}:{o.divergence_category}] "
                    f"{o.fixture} ({o.stage}/w{o.wave}): {first}"
                )

        if stale_divergences:
            print("\nStale divergences (now pass cleanly! Remove from TOML):")
            for o in stale_divergences:
                print(f"  [STALE] {o.fixture} ({o.stage}/w{o.wave})")

        if missing_fixture_entries:
            print("\nMissing divergence targets (fixture not found on disk):")
            for mf in missing_fixture_entries:
                print(f"  [MISSING] {mf}")

        if unexpected_failures:
            print("\nUnexpected failures:")
            for o in unexpected_failures:
                first = (o.error_message or "").splitlines()[0][:160]
                print(f"  [FAIL:{o.error_phase}] {o.fixture} ({o.stage}/w{o.wave}): {first}")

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

    if unexpected_failures or missing_fixture_entries:
        return 1
    if args.strict_stale and stale_divergences:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

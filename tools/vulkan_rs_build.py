"""Opt-in Rust Vulkan runtime (`vulkan-rs`) build, shader compilation, and launch helpers.

Pure Python standard library only (`python -I`), Windows-first (`os.path`, zero bash required
during build). Used by `make_game.py` only when `--runtime vulkan-rs` or
`--shader-compiler rust` is explicitly requested.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import ntpath
import os
import platform
import posixpath
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from replace_retry import replace as replace_retry  # noqa: E402

RUNTIME_CHOICES = ("cpp", "vulkan-rs")
SHADER_COMPILER_CHOICES = ("python", "rust")

CARGO_PROFILE = "play"
BIN_LEONIDA_VK = "leonida-vk"
BIN_VK_SPV_CLI = "vk-spv-cli"
WORKSPACE_PACKAGES = (BIN_LEONIDA_VK, BIN_VK_SPV_CLI)

STAGE_SUBDIR = "vulkan-rs"
CRASH_SUBDIR = "crashes"
MANIFEST_NAME = "launch.json"
MANIFEST_SCHEMA_VERSION = 1
WINDOWS_WRAPPER_NAME = "play-vulkan-rs.bat"
POSIX_WRAPPER_NAME = "play-vulkan-rs.sh"

SHADER_EXTENSIONS = (".s", ".asm")
VALID_STAGES = frozenset({"cs", "ps", "vs", "gs", "ms"})

# Workspace crates whose sources determine `vk-spv-cli` shader translation output.
RUST_COMPILER_SOURCE_DIRS = (
    os.path.join("vulkan", "crates", "vk-rdna-decode"),
    os.path.join("vulkan", "crates", "vk-spv-ir"),
    os.path.join("vulkan", "crates", "vk-spv-emit"),
    os.path.join("vulkan", "crates", "vk-shader-compiler"),
    os.path.join("vulkan", "apps", "vk-spv-cli"),
)

# Mapping from make_game.py translator fallback flags to vk-spv-cli compile flags.
VK_SPV_CLI_FALLBACK_MAP: Mapping[str, str] = {
    "--pc-tail-ubo": "--tail-ubo128",
    "--no-ftz32": "--no-ftz32",
    "--f16-interp-fallback": "--f16-interp-fallback",
    "--bary-fallback": "--bary-fallback",
    "--texel-offset-fallback": "--texel-offset-fallback",
}

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})
_DRIVE_ROOT_RE = re.compile(r"^[A-Za-z]:[\\/]*$")
_UNC_ROOT_RE = re.compile(r"^(?:\\\\|//)[^\\/]+[\\/]+[^\\/]+[\\/]*$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

# Reentrant lock serializing Cargo builds and binary staging across concurrent stages.
_BUILD_LOCK = threading.RLock()


class VulkanRsBuildError(RuntimeError):
    """Actionable error raised during vulkan-rs preflight, build, staging, or shader compilation."""


def is_windows_host(is_windows: bool | None = None) -> bool:
    """Return True when targeting Windows naming/wrappers."""
    return (os.name == "nt") if is_windows is None else bool(is_windows)


def default_execute_flag(
    *,
    is_windows: bool | None = None,
    platform_name: str | None = None,
    machine: str | None = None,
) -> bool:
    """Return True only when the target host supports `leonida-vk run --execute` (Linux x86-64)."""
    if is_windows is True:
        return False
    if is_windows is False and platform_name is None and machine is None:
        return True
    plat = sys.platform if platform_name is None else platform_name
    arch = (platform.machine() if machine is None else machine).lower()
    return plat.startswith("linux") and arch in ("x86_64", "amd64")


def binary_name(stem: str, *, is_windows: bool | None = None) -> str:
    """Return the platform executable filename for `stem` (`<stem>.exe` on Windows)."""
    if not stem or "/" in stem or "\\" in stem or ".." in stem:
        raise ValueError(f"invalid binary stem: {stem!r}")
    return f"{stem}.exe" if is_windows_host(is_windows) else stem


def wrapper_name(*, is_windows: bool | None = None) -> str:
    """Return the platform launch wrapper filename."""
    return WINDOWS_WRAPPER_NAME if is_windows_host(is_windows) else POSIX_WRAPPER_NAME


def resolve_shader_compiler(runtime_kind: str, shader_compiler: str | None) -> str:
    """Resolve the active shader compiler backend.

    Default `cpp` runtime stays on `python`; `vulkan-rs` defaults to `rust` unless overridden.
    """
    if runtime_kind not in RUNTIME_CHOICES:
        raise ValueError(f"unsupported runtime: {runtime_kind!r}")
    if shader_compiler is not None:
        if shader_compiler not in SHADER_COMPILER_CHOICES:
            raise ValueError(f"unsupported shader compiler: {shader_compiler!r}")
        return shader_compiler
    return "rust" if runtime_kind == "vulkan-rs" else "python"


def cargo_offline_enabled(flag: bool = False, env: Mapping[str, str] | None = None) -> bool:
    """Return True when `--offline` should be passed to Cargo.

    Precedence: explicit CLI `--cargo-offline` > `LEONIDA_CARGO_OFFLINE` (truthy or falsy)
    > `CARGO_NET_OFFLINE`.
    """
    if flag:
        return True
    source = os.environ if env is None else env
    leonida_raw = (source.get("LEONIDA_CARGO_OFFLINE") or "").strip().lower()
    if leonida_raw in _TRUTHY_ENV:
        return True
    if leonida_raw in _FALSY_ENV:
        return False
    cargo_raw = (source.get("CARGO_NET_OFFLINE") or "").strip().lower()
    return cargo_raw in _TRUTHY_ENV


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def _has_parent_traversal(path: str) -> bool:
    parts = re.split(r"[\\/]+", path)
    return ".." in parts


def _looks_like_fs_root(path: str) -> bool:
    stripped = path.strip()
    if stripped in ("/", "\\"):
        return True
    if _DRIVE_ROOT_RE.fullmatch(stripped) or _UNC_ROOT_RE.fullmatch(stripped):
        return True
    norm_posix = posixpath.normpath(stripped.replace("\\", "/"))
    if norm_posix == "/":
        return True
    drive, tail = ntpath.splitdrive(stripped)
    if drive and ntpath.normpath(tail or "\\") in ("\\", "/", "."):
        return True
    abs_path = os.path.abspath(stripped)
    if os.path.dirname(abs_path) == abs_path:
        return True
    return False


def validate_safe_path(
    path: str,
    label: str = "path",
    *,
    reject_parent_traversal: bool = True,
    reject_leading_dash: bool = False,
) -> str:
    """Validate that `path` is non-empty, control-char-free, and optionally free of `..` or `-`."""
    if not isinstance(path, str) or not path.strip():
        raise VulkanRsBuildError(f"invalid {label}: must not be empty")
    if _has_control_chars(path):
        raise VulkanRsBuildError(f"invalid {label}: contains NUL or control characters")
    if reject_parent_traversal and _has_parent_traversal(path):
        raise VulkanRsBuildError(f"invalid {label}: parent traversal ('..') is not allowed: {path!r}")
    if reject_leading_dash and path.startswith("-"):
        raise VulkanRsBuildError(
            f"invalid {label}: relative path starting with '-' would be parsed as a flag: {path!r}"
        )
    return path


def validate_vfs_root(vfs_root: str, *, require_exists: bool = False) -> str:
    """Validate a `--vfs-root` jail path before embedding it in manifests or launch wrappers.

    Rejects empty strings, NUL/control characters, raw `..` traversal components, regular files,
    dangling symlinks, and filesystem roots (`/` or drive/UNC roots) so the guest VFS jail cannot
    span the whole host.
    """
    validate_safe_path(vfs_root, label="vfs_root", reject_parent_traversal=True, reject_leading_dash=True)
    if _looks_like_fs_root(vfs_root):
        raise VulkanRsBuildError(f"invalid vfs_root: refusing filesystem root {vfs_root!r}")

    if os.path.lexists(vfs_root):
        if os.path.islink(vfs_root) and not os.path.exists(vfs_root):
            raise VulkanRsBuildError(f"invalid vfs_root: dangling symlink: {vfs_root}")
        if not os.path.isdir(vfs_root):
            raise VulkanRsBuildError(f"invalid vfs_root: path is not a directory: {vfs_root}")

    resolved = os.path.realpath(vfs_root)
    if _looks_like_fs_root(resolved):
        raise VulkanRsBuildError(f"invalid vfs_root: resolves to filesystem root {resolved!r}")
    if require_exists and not os.path.isdir(resolved):
        raise VulkanRsBuildError(f"invalid vfs_root: directory does not exist: {vfs_root}")
    return resolved


def quote_cmd_arg(value: str) -> str:
    """Safely quote a single argument for a Windows `.bat` (`cmd.exe`) wrapper.

    Rejects NUL/control characters and embedded double quotes, doubles `%` so `cmd.exe`
    cannot expand environment variables or batch parameters, and doubles any trailing
    backslashes so Windows `CommandLineToArgvW` never escapes the closing quote.
    """
    if not isinstance(value, str):
        raise ValueError("command argument must be a string")
    if _has_control_chars(value):
        raise ValueError("Windows batch argument must not contain NUL or control characters")
    if '"' in value:
        raise ValueError(f"Windows batch argument must not contain double quotes: {value!r}")
    escaped = value.replace("%", "%%")
    trailing = len(escaped) - len(escaped.rstrip("\\"))
    if trailing:
        escaped += "\\" * trailing
    return f'"{escaped}"'


def quote_sh_arg(value: str) -> str:
    """Safely quote a single argument for a POSIX `/bin/sh` wrapper."""
    if not isinstance(value, str):
        raise ValueError("command argument must be a string")
    if _has_control_chars(value):
        raise ValueError("POSIX shell argument must not contain NUL or control characters")
    return shlex.quote(value)


def _format_cmd_for_log(cmd: Sequence[str]) -> str:
    display = [os.path.basename(a) if i == 0 else a for i, a in enumerate(cmd)]
    if os.name == "nt":
        return subprocess.list2cmdline(display)
    return shlex.join(display)


def vulkan_manifest_path(repo_root: str) -> str:
    """Return `<repo_root>/vulkan/Cargo.toml`."""
    return os.path.join(os.path.abspath(repo_root), "vulkan", "Cargo.toml")


def cargo_profile_dir_name(profile: str = CARGO_PROFILE) -> str:
    """Return the Cargo target subdirectory name for `profile`."""
    return "debug" if profile == "dev" else profile


def cargo_target_dir(
    repo_root: str,
    *,
    profile: str = CARGO_PROFILE,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the directory where Cargo writes compiled binaries for `profile`."""
    source = os.environ if env is None else env
    override = (source.get("CARGO_TARGET_DIR") or "").strip()
    base = os.path.abspath(override) if override else os.path.join(os.path.abspath(repo_root), "vulkan", "target")
    return os.path.join(base, cargo_profile_dir_name(profile))


def stage_dir_for_work(work_dir: str) -> str:
    """Return `<work>/vulkan-rs`."""
    validate_safe_path(work_dir, label="work_dir", reject_parent_traversal=False)
    return os.path.join(os.path.abspath(work_dir), STAGE_SUBDIR)


def staged_binary_path(work_dir: str, stem: str, *, is_windows: bool | None = None) -> str:
    """Return `<work>/vulkan-rs/<stem>[.exe]`."""
    return os.path.join(stage_dir_for_work(work_dir), binary_name(stem, is_windows=is_windows))


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files_identical(src: str, dst: str) -> bool:
    """Return True when `src` and `dst` are regular files with identical size and SHA-256."""
    try:
        st_src = os.stat(src)
        st_dst = os.stat(dst)
    except OSError:
        return False
    if not (stat.S_ISREG(st_src.st_mode) and stat.S_ISREG(st_dst.st_mode)):
        return False
    if st_src.st_size != st_dst.st_size:
        return False
    try:
        return _file_sha256(src) == _file_sha256(dst)
    except OSError:
        return False


def rust_compiler_fingerprint(repo_root: str, *, cli_exe: str | None = None) -> str:
    """Return a deterministic SHA-256 fingerprint of the Rust shader compiler sources and binary.

    When `cli_exe` is given and missing on disk, returns an empty string so callers treat cached
    Rust shader outputs as stale until `vk-spv-cli` is rebuilt and staged.
    """
    abs_root = os.path.abspath(repo_root)
    h = hashlib.sha256(b"vk-spv-cli-v1\0")
    if cli_exe is not None:
        if not os.path.isfile(cli_exe):
            return ""
        h.update(b"cli_exe\0")
        h.update(_file_sha256(cli_exe).encode("ascii") + b"\0")
    for rel in (os.path.join("vulkan", "Cargo.toml"), os.path.join("vulkan", "Cargo.lock")):
        full = os.path.join(abs_root, rel)
        if os.path.isfile(full):
            norm = rel.replace(os.sep, "/")
            h.update(f"{norm}\0".encode("utf-8"))
            h.update(_file_sha256(full).encode("ascii") + b"\0")
    source_files: list[tuple[str, str]] = []
    for rel_dir in RUST_COMPILER_SOURCE_DIRS:
        abs_dir = os.path.join(abs_root, rel_dir)
        if not os.path.isdir(abs_dir):
            continue
        for root, dirs, files in os.walk(abs_dir):
            dirs[:] = sorted(d for d in dirs if d != "target")
            for fname in sorted(files):
                if fname == "Cargo.toml" or fname.endswith(".rs"):
                    full = os.path.join(root, fname)
                    rel = os.path.relpath(full, abs_root).replace(os.sep, "/")
                    source_files.append((rel, full))
    source_files.sort(key=lambda item: item[0])
    for rel, full in source_files:
        h.update(f"{rel}\0".encode("utf-8"))
        h.update(_file_sha256(full).encode("ascii") + b"\0")
    return h.hexdigest()


def preflight_missing(
    repo_root: str,
    *,
    which: Callable[[str], str | None] | None = None,
) -> list[str]:
    """Return actionable descriptions for any missing `vulkan-rs` build prerequisites."""
    resolve_which = shutil.which if which is None else which
    missing: list[str] = []
    if not resolve_which("cargo"):
        missing.append(
            "cargo (Rust 1.88+ toolchain required for --runtime vulkan-rs / --shader-compiler rust): "
            "install from https://rustup.rs/ and reopen the terminal"
        )
    manifest = vulkan_manifest_path(repo_root)
    if not os.path.isfile(manifest):
        missing.append(
            f"vulkan/Cargo.toml (expected at {manifest}; ensure the Rust Vulkan workspace is present)"
        )
    return missing


def require_prerequisites(
    repo_root: str,
    *,
    which: Callable[[str], str | None] | None = None,
) -> str:
    """Verify `cargo` and `vulkan/Cargo.toml` exist and return the resolved `cargo` executable."""
    resolve_which = shutil.which if which is None else which
    missing = preflight_missing(repo_root, which=resolve_which)
    if missing:
        raise VulkanRsBuildError(
            "Cannot build vulkan-rs; missing prerequisite(s):\n  - " + "\n  - ".join(missing)
        )
    cargo_exe = resolve_which("cargo")
    assert cargo_exe is not None
    return cargo_exe


def build_cargo_command(
    repo_root: str,
    *,
    packages: Sequence[str] = WORKSPACE_PACKAGES,
    profile: str = CARGO_PROFILE,
    offline: bool = False,
    jobs: int | None = None,
    cargo_exe: str = "cargo",
) -> list[str]:
    """Construct the exact `cargo build` argv list (always executed with `shell=False`)."""
    if not packages:
        raise ValueError("packages must not be empty")
    if not _SAFE_IDENT_RE.fullmatch(profile):
        raise ValueError(f"invalid cargo profile: {profile!r}")
    for pkg in packages:
        if not _SAFE_IDENT_RE.fullmatch(pkg):
            raise ValueError(f"invalid cargo package name: {pkg!r}")
    validate_safe_path(cargo_exe, label="cargo", reject_parent_traversal=False)
    manifest = vulkan_manifest_path(repo_root)
    cmd = [cargo_exe, "build", "--manifest-path", manifest, "--profile", profile]
    for pkg in packages:
        cmd.extend(["-p", pkg])
    if offline:
        cmd.append("--offline")
    if jobs is not None:
        if jobs < 1:
            raise ValueError(f"jobs must be >= 1, got {jobs}")
        cmd.extend(["-j", str(jobs)])
    return cmd


def built_binary_paths(
    repo_root: str,
    *,
    packages: Sequence[str] = WORKSPACE_PACKAGES,
    profile: str = CARGO_PROFILE,
    is_windows: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Map each workspace binary package name to its expected compiled path."""
    target_dir = cargo_target_dir(repo_root, profile=profile, env=env)
    return {pkg: os.path.join(target_dir, binary_name(pkg, is_windows=is_windows)) for pkg in packages}


def build_vulkan_rs(
    repo_root: str,
    *,
    packages: Sequence[str] = WORKSPACE_PACKAGES,
    profile: str = CARGO_PROFILE,
    offline: bool = False,
    jobs: int | None = None,
    is_windows: bool | None = None,
    which: Callable[[str], str | None] | None = None,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    env: Mapping[str, str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Build the requested Rust Vulkan workspace binaries with Cargo (`shell=False`)."""
    run_proc = subprocess.run if runner is None else runner
    with _BUILD_LOCK:
        cargo_exe = require_prerequisites(repo_root, which=which)
        cmd = build_cargo_command(
            repo_root,
            packages=packages,
            profile=profile,
            offline=offline,
            jobs=jobs,
            cargo_exe=cargo_exe,
        )
        if log_fn is not None:
            log_fn(f"vulkan-rs: building {', '.join(packages)} (profile={profile})")
            log_fn("  " + _format_cmd_for_log(cmd))
        run_kwargs: dict[str, object] = {"check": False, "shell": False}
        if env is not None:
            run_kwargs["env"] = dict(env)
        result = run_proc(cmd, **run_kwargs)
        if result.returncode != 0:
            offline_hint = " (remove --cargo-offline / CARGO_NET_OFFLINE if crates are not cached)" if offline else ""
            raise VulkanRsBuildError(
                f"vulkan-rs: cargo build exited with {result.returncode} while building "
                f"{', '.join(packages)}{offline_hint}"
            )
        paths = built_binary_paths(
            repo_root,
            packages=packages,
            profile=profile,
            is_windows=is_windows,
            env=env,
        )
        missing = [p for p in paths.values() if not os.path.isfile(p)]
        if missing:
            raise VulkanRsBuildError(
                "vulkan-rs: cargo build succeeded but expected binary was not produced: "
                + ", ".join(missing)
            )
        return paths


def _atomic_write_text(path: str, text: str, *, newline: str = "\n", executable: bool = False) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)
        if executable and os.name != "nt":
            os.chmod(tmp_path, 0o755)
        replace_retry(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def stage_binaries(
    built: Mapping[str, str],
    work_dir: str,
    *,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """Atomically stage built Rust binaries into `<work>/vulkan-rs/`.

    Serialized under `_BUILD_LOCK`, skips replacing an identical binary on disk (so a concurrent
    Windows `shaders` stage running `vk-spv-cli.exe` never hits a file-lock violation), and uses
    `replace_retry` for transient Windows share locks.
    """
    with _BUILD_LOCK:
        stage_dir = stage_dir_for_work(work_dir)
        os.makedirs(stage_dir, exist_ok=True)
        staged: dict[str, str] = {}
        nt = is_windows_host(is_windows)
        for pkg, src in built.items():
            if not os.path.isfile(src):
                raise VulkanRsBuildError(f"vulkan-rs: cannot stage missing binary for {pkg}: {src}")
            dst = os.path.join(stage_dir, binary_name(pkg, is_windows=is_windows))
            if os.path.exists(dst) and (os.path.samefile(src, dst) or _files_identical(src, dst)):
                if not nt and os.name != "nt" and not os.access(dst, os.X_OK):
                    mode = os.stat(dst).st_mode
                    os.chmod(dst, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                staged[pkg] = dst
                continue
            fd, tmp_path = tempfile.mkstemp(prefix=f".{pkg}.", suffix=".tmp", dir=stage_dir)
            os.close(fd)
            try:
                shutil.copy2(src, tmp_path)
                if not nt and os.name != "nt":
                    mode = os.stat(tmp_path).st_mode
                    os.chmod(tmp_path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                replace_retry(tmp_path, dst)
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            staged[pkg] = dst
        return staged


def ensure_vk_spv_cli(
    repo_root: str,
    work_dir: str,
    *,
    profile: str = CARGO_PROFILE,
    offline: bool = False,
    jobs: int | None = None,
    is_windows: bool | None = None,
    which: Callable[[str], str | None] | None = None,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    env: Mapping[str, str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> str:
    """Build and stage `vk-spv-cli` into `<work>/vulkan-rs/` and return its staged path."""
    with _BUILD_LOCK:
        built = build_vulkan_rs(
            repo_root,
            packages=(BIN_VK_SPV_CLI,),
            profile=profile,
            offline=offline,
            jobs=jobs,
            is_windows=is_windows,
            which=which,
            runner=runner,
            env=env,
            log_fn=log_fn,
        )
        staged = stage_binaries(built, work_dir, is_windows=is_windows)
        return staged[BIN_VK_SPV_CLI]


def discover_disasm_files(disasm_dir: str) -> list[tuple[str, str]]:
    """Return sorted `(stem, full_path)` pairs for `.s` and `.asm` listings in `disasm_dir`."""
    abs_dir = os.path.abspath(disasm_dir)
    if not os.path.isdir(abs_dir):
        raise VulkanRsBuildError(f"vulkan-rs: disassembly directory not found: {disasm_dir}")
    by_stem: dict[str, str] = {}
    with os.scandir(abs_dir) as entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            stem, ext = os.path.splitext(entry.name)
            if ext.lower() not in SHADER_EXTENSIONS:
                continue
            if stem in by_stem:
                raise VulkanRsBuildError(
                    f"vulkan-rs: duplicate shader stem {stem!r} in {disasm_dir}: "
                    f"{os.path.basename(by_stem[stem])} and {entry.name}"
                )
            by_stem[stem] = entry.path
    return [(stem, by_stem[stem]) for stem in sorted(by_stem)]


def _load_carve_stage_hints(disasm_dir: str) -> dict[str, str]:
    """Read optional stage hints from `<parent_of_disasm>/index.json` written by `shader_carve.py`."""
    carve_index = os.path.join(os.path.dirname(os.path.abspath(disasm_dir)), "index.json")
    if not os.path.isfile(carve_index):
        return {}
    try:
        with open(carve_index, encoding="utf-8") as f:
            rows = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(rows, list):
        return {}
    hints: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        fname = row.get("file")
        stage = row.get("stage")
        if isinstance(fname, str) and isinstance(stage, str):
            norm_stage = stage.strip().lower()
            if norm_stage in VALID_STAGES:
                hints[os.path.splitext(os.path.basename(fname))[0]] = norm_stage
    return hints


def _fssm_sha256_for_stem(disasm_dir: str, stem: str) -> str | None:
    """Return SHA-256 hex digest of `<disasm_dir>/../fssm/<stem>.fssm`, or None if absent."""
    parent = os.path.dirname(os.path.realpath(disasm_dir))
    fssm_path = os.path.join(parent, "fssm", f"{stem}.fssm")
    if not os.path.isfile(fssm_path):
        return None
    return _file_sha256(fssm_path)


def unmapped_fallbacks(fallbacks: Sequence[str]) -> list[str]:
    """Return any `make_game.py` fallback flags that `vk-spv-cli compile` does not accept."""
    return [flag for flag in fallbacks if flag not in VK_SPV_CLI_FALLBACK_MAP]


def build_vk_spv_cli_command(
    cli_exe: str,
    src_path: str,
    out_spv_path: str,
    *,
    stage: str | None = None,
    wave: int | None = None,
    validate: bool = True,
    fallbacks: Sequence[str] = (),
) -> list[str]:
    """Build a safe `vk-spv-cli compile` argv list (`shell=False`)."""
    validate_safe_path(cli_exe, label="vk_spv_cli", reject_parent_traversal=False)
    validate_safe_path(
        src_path, label="shader_source", reject_parent_traversal=False, reject_leading_dash=True
    )
    validate_safe_path(
        out_spv_path, label="shader_output", reject_parent_traversal=False, reject_leading_dash=True
    )
    cmd = [cli_exe, "compile", src_path, "-o", out_spv_path]
    if validate:
        cmd.append("--validate")
    if stage is not None:
        norm = stage.strip().lower()
        if norm not in VALID_STAGES:
            raise ValueError(f"unsupported shader stage: {stage!r}")
        cmd.extend(["--stage", norm])
    if wave == 64:
        cmd.append("--wave64")
    elif wave == 32:
        cmd.append("--wave32")
    elif wave is not None:
        raise ValueError(f"unsupported wave size: {wave!r}")
    seen: set[str] = set()
    for flag in fallbacks:
        mapped = VK_SPV_CLI_FALLBACK_MAP.get(flag)
        if mapped and mapped not in seen:
            seen.add(mapped)
            cmd.append(mapped)
    return cmd


def compile_shaders_rust(
    disasm_dir: str,
    spirv_dir: str,
    cli_exe: str,
    *,
    jobs: int = 1,
    validate: bool = True,
    emulate: bool = False,
    fallbacks: Sequence[str] = (),
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Compile `.s`/`.asm` listings in `disasm_dir` into `<spirv_dir>/*.spv` + `index.json`.

    Invokes `vk-spv-cli compile` in parallel with `shell=False` and writes `.spv` outputs and
    `index.json` atomically. Populates `fssm_sha256` from `<dxbc>/fssm/<stem>.fssm` when present
    so `native_pso_hashes()` and the runtime shader index stay consistent.
    """
    run_proc = subprocess.run if runner is None else runner
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    if not os.path.isfile(cli_exe):
        raise VulkanRsBuildError(f"vulkan-rs: vk-spv-cli executable not found: {cli_exe}")
    sources = discover_disasm_files(disasm_dir)
    if not sources:
        raise VulkanRsBuildError(f"vulkan-rs: no .s or .asm shader listings found in {disasm_dir}")

    abs_spirv = os.path.abspath(spirv_dir)
    os.makedirs(abs_spirv, exist_ok=True)
    stage_hints = _load_carve_stage_hints(disasm_dir)
    if log_fn is not None:
        log_fn(f"shaders: compiling {len(sources)} listing(s) with vk-spv-cli ({jobs} worker(s))")
        ignored = unmapped_fallbacks(fallbacks)
        if ignored:
            log_fn(
                "shaders (vulkan-rs): ignoring Python-only fallback flag(s) not exposed by vk-spv-cli: "
                + ", ".join(ignored)
            )
        if emulate:
            log_fn(
                "shaders (vulkan-rs): wave64 emulation is managed automatically by vk-spv-cli per shader"
            )

    def compile_one(item: tuple[str, str]) -> tuple[str, dict[str, object] | None, str | None]:
        stem, src_path = item
        stage = stage_hints.get(stem)
        final_spv = os.path.join(abs_spirv, f"{stem}.spv")
        fd, tmp_spv = tempfile.mkstemp(prefix=f".{stem}.", suffix=".spv.tmp", dir=abs_spirv)
        os.close(fd)
        cmd = build_vk_spv_cli_command(
            cli_exe,
            src_path,
            tmp_spv,
            stage=stage,
            validate=validate,
            fallbacks=fallbacks,
        )
        try:
            res = run_proc(cmd, capture_output=True, text=True, check=False, shell=False)
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
                first_line = detail.splitlines()[0] if detail else f"exit code {res.returncode}"
                return stem, None, first_line
            if not os.path.isfile(tmp_spv) or os.path.getsize(tmp_spv) == 0:
                return stem, None, "vk-spv-cli exited 0 without producing a non-empty .spv file"
            digest = _file_sha256(tmp_spv)
            fssm_digest = _fssm_sha256_for_stem(disasm_dir, stem)
            replace_retry(tmp_spv, final_spv)
            meta: dict[str, object] = {
                "file": f"{stem}.spv",
                "stage": stage or "unknown",
                "compiler": "vk-spv-cli",
                "spv_sha256": digest,
            }
            if fssm_digest is not None:
                meta["fssm_sha256"] = fssm_digest
            return stem, meta, None
        except OSError as exc:
            return stem, None, str(exc)
        finally:
            if os.path.exists(tmp_spv):
                try:
                    os.unlink(tmp_spv)
                except OSError:
                    pass

    workers = min(jobs, len(sources))
    if workers <= 1:
        outcomes = [compile_one(item) for item in sources]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            outcomes = list(ex.map(compile_one, sources))

    index: dict[str, dict[str, object]] = {}
    failures: list[tuple[str, str]] = []
    for stem, meta, err in outcomes:
        if err is not None or meta is None:
            failures.append((stem, err or "unknown error"))
        else:
            index[stem] = meta

    index_path = os.path.join(abs_spirv, "index.json")
    if failures:
        stale_note = ""
        if os.path.isfile(index_path):
            try:
                os.remove(index_path)
            except OSError as exc:
                stale_note = (
                    f" ({index_path} could not be removed: {exc.strerror or exc}; "
                    "delete it before running the shaders stage again)"
                )
        sample = "; ".join(f"{name}: {msg}" for name, msg in failures[:3])
        extra = f" (+{len(failures) - 3} more)" if len(failures) > 3 else ""
        raise VulkanRsBuildError(
            f"vulkan-rs: vk-spv-cli failed on {len(failures)} of {len(sources)} shader(s): "
            f"{sample}{extra}{stale_note}"
        )

    _atomic_write_text(index_path, json.dumps(index, indent=2, sort_keys=True) + "\n")
    return {
        "total": len(sources),
        "compiled": len(index),
        "failed": 0,
        "index_path": index_path,
    }


def build_launch_command(
    leonida_vk_exe: str,
    pe_path: str,
    vfs_root: str,
    *,
    crash_dir: str | None = None,
    execute: bool = True,
    headless: bool = False,
) -> list[str]:
    """Construct the native `leonida-vk run ...` argv list."""
    validate_safe_path(leonida_vk_exe, label="leonida_vk", reject_parent_traversal=False)
    validate_safe_path(pe_path, label="pe_path", reject_parent_traversal=False, reject_leading_dash=True)
    safe_vfs = validate_vfs_root(vfs_root)
    cmd = [leonida_vk_exe, "run"]
    if execute:
        cmd.append("--execute")
    if headless:
        cmd.append("--headless")
    else:
        cmd.append("--window")
    cmd.extend(["--vfs-root", safe_vfs])
    if crash_dir is not None:
        validate_safe_path(
            crash_dir, label="crash_dir", reject_parent_traversal=True, reject_leading_dash=True
        )
        cmd.extend(["--crash-dir", os.path.abspath(crash_dir)])
    cmd.append(pe_path)
    return cmd


def build_launch_manifest(
    *,
    game_dir: str,
    pe_path: str,
    work_dir: str,
    out_dir: str,
    leonida_vk_exe: str,
    vk_spv_cli_exe: str,
    vfs_root: str,
    spirv_dir: str,
    crash_dir: str,
    wrapper_path: str,
    shader_compiler: str = "rust",
    profile: str = CARGO_PROFILE,
    execute: bool | None = None,
    is_windows: bool | None = None,
) -> dict[str, object]:
    """Build the JSON-serializable `<work>/vulkan-rs/launch.json` manifest."""
    safe_vfs = validate_vfs_root(vfs_root)
    for label, value in (
        ("game_dir", game_dir),
        ("pe_path", pe_path),
        ("work_dir", work_dir),
        ("out_dir", out_dir),
        ("leonida_vk_exe", leonida_vk_exe),
        ("vk_spv_cli_exe", vk_spv_cli_exe),
        ("spirv_dir", spirv_dir),
        ("crash_dir", crash_dir),
        ("wrapper_path", wrapper_path),
    ):
        validate_safe_path(value, label=label, reject_parent_traversal=False)
    eff_execute = default_execute_flag(is_windows=is_windows) if execute is None else bool(execute)
    command = build_launch_command(
        leonida_vk_exe,
        pe_path,
        safe_vfs,
        crash_dir=crash_dir,
        execute=eff_execute,
    )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "runtime": "vulkan-rs",
        "profile": profile,
        "shader_compiler": shader_compiler,
        "binaries": {
            "leonida_vk": leonida_vk_exe,
            "vk_spv_cli": vk_spv_cli_exe,
        },
        "paths": {
            "game_dir": game_dir,
            "pe_path": pe_path,
            "work_dir": work_dir,
            "out_dir": out_dir,
            "vfs_root": safe_vfs,
            "spirv_dir": spirv_dir,
            "crash_dir": crash_dir,
            "wrapper": wrapper_path,
        },
        "command": command,
    }


def render_windows_wrapper(command: Sequence[str], *, spirv_dir: str | None = None) -> str:
    """Render `play-vulkan-rs.bat` using strict `cmd.exe` escaping (no bash, no shell injection)."""
    if not command:
        raise ValueError("command must not be empty")
    lines = [
        "@echo off",
        "setlocal DisableDelayedExpansion",
        "chcp 65001 >nul",
        "rem Generated by make_game.py --runtime vulkan-rs",
    ]
    if spirv_dir is not None:
        if _has_control_chars(spirv_dir) or '"' in spirv_dir:
            raise ValueError(f"invalid spirv_dir for Windows batch wrapper: {spirv_dir!r}")
        escaped_spirv = spirv_dir.replace("%", "%%")
        lines.append(f'if not defined LEONIDA_SHADERS set "LEONIDA_SHADERS={escaped_spirv}"')
    quoted_cmd = " ".join(quote_cmd_arg(arg) for arg in command)
    lines.append(f"{quoted_cmd} %*")
    lines.append("exit /b %ERRORLEVEL%")
    return "\r\n".join(lines) + "\r\n"


def render_posix_wrapper(command: Sequence[str], *, spirv_dir: str | None = None) -> str:
    """Render `play-vulkan-rs.sh` using POSIX `/bin/sh` and `shlex.quote`."""
    if not command:
        raise ValueError("command must not be empty")
    lines = [
        "#!/bin/sh",
        "# Generated by make_game.py --runtime vulkan-rs",
        "set -eu",
    ]
    if spirv_dir is not None:
        lines.append('if [ -z "${LEONIDA_SHADERS:-}" ]; then')
        lines.append(f"    LEONIDA_SHADERS={quote_sh_arg(spirv_dir)}")
        lines.append("fi")
        lines.append("export LEONIDA_SHADERS")
    quoted_cmd = " ".join(quote_sh_arg(arg) for arg in command)
    lines.append(f'exec {quoted_cmd} "$@"')
    return "\n".join(lines) + "\n"


def write_launch_artifacts(
    *,
    game_dir: str,
    expected_exe: str,
    work_dir: str,
    out_dir: str,
    staged_binaries: Mapping[str, str],
    shader_compiler: str = "rust",
    profile: str = CARGO_PROFILE,
    execute: bool | None = None,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """Write `<work>/vulkan-rs/launch.json` and the platform launch wrapper atomically."""
    if BIN_LEONIDA_VK not in staged_binaries or BIN_VK_SPV_CLI not in staged_binaries:
        raise VulkanRsBuildError("vulkan-rs: staged binaries must include both leonida-vk and vk-spv-cli")
    validate_safe_path(expected_exe, label="expected_exe", reject_parent_traversal=True)
    if os.path.isabs(expected_exe) or ntpath.isabs(expected_exe) or expected_exe.startswith(("/", "\\")):
        raise VulkanRsBuildError(f"invalid expected_exe: must be a relative path: {expected_exe!r}")

    safe_vfs = validate_vfs_root(game_dir if game_dir else work_dir)
    abs_game = os.path.abspath(game_dir)
    abs_work = os.path.abspath(work_dir)
    abs_out = os.path.abspath(out_dir)

    stage_dir = stage_dir_for_work(abs_work)
    crash_dir = os.path.join(stage_dir, CRASH_SUBDIR)
    spirv_dir = os.path.join(abs_work, "shaders", "spirv")
    pe_path = os.path.join(abs_game, expected_exe)
    manifest_path = os.path.join(stage_dir, MANIFEST_NAME)
    nt = is_windows_host(is_windows)
    wrapper_path = os.path.join(abs_out, wrapper_name(is_windows=nt))

    os.makedirs(crash_dir, exist_ok=True)
    os.makedirs(abs_out, exist_ok=True)

    manifest = build_launch_manifest(
        game_dir=abs_game,
        pe_path=pe_path,
        work_dir=abs_work,
        out_dir=abs_out,
        leonida_vk_exe=staged_binaries[BIN_LEONIDA_VK],
        vk_spv_cli_exe=staged_binaries[BIN_VK_SPV_CLI],
        vfs_root=safe_vfs,
        spirv_dir=spirv_dir,
        crash_dir=crash_dir,
        wrapper_path=wrapper_path,
        shader_compiler=shader_compiler,
        profile=profile,
        execute=execute,
        is_windows=is_windows,
    )
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    command = manifest["command"]
    assert isinstance(command, list)
    if nt:
        wrapper_text = render_windows_wrapper(command, spirv_dir=spirv_dir)
        _atomic_write_text(wrapper_path, wrapper_text, newline="", executable=False)
    else:
        wrapper_text = render_posix_wrapper(command, spirv_dir=spirv_dir)
        _atomic_write_text(wrapper_path, wrapper_text, newline="\n", executable=True)

    return {
        "stage_dir": stage_dir,
        "crash_dir": crash_dir,
        "manifest": manifest_path,
        "wrapper": wrapper_path,
    }


def run_vulkan_rs_runtime_stage(
    *,
    repo_root: str,
    game_dir: str,
    out_dir: str,
    work_dir: str,
    expected_exe: str,
    jobs: int = 1,
    offline: bool = False,
    shader_compiler: str = "rust",
    profile: str = CARGO_PROFILE,
    execute: bool | None = None,
    is_windows: bool | None = None,
    which: Callable[[str], str | None] | None = None,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
    env: Mapping[str, str] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Execute the complete `--runtime vulkan-rs` build, stage, manifest, and wrapper pipeline."""
    with _BUILD_LOCK:
        built = build_vulkan_rs(
            repo_root,
            packages=WORKSPACE_PACKAGES,
            profile=profile,
            offline=offline,
            jobs=jobs,
            is_windows=is_windows,
            which=which,
            runner=runner,
            env=env,
            log_fn=log_fn,
        )
        staged = stage_binaries(built, work_dir, is_windows=is_windows)
    artifacts = write_launch_artifacts(
        game_dir=game_dir,
        expected_exe=expected_exe,
        work_dir=work_dir,
        out_dir=out_dir,
        staged_binaries=staged,
        shader_compiler=shader_compiler,
        profile=profile,
        execute=execute,
        is_windows=is_windows,
    )
    if log_fn is not None:
        log_fn(f"runtime (vulkan-rs): staged binaries in {artifacts['stage_dir']}")
        log_fn(f"runtime (vulkan-rs): wrote launch manifest {artifacts['manifest']}")
        log_fn(f"runtime (vulkan-rs): launch wrapper ready at {artifacts['wrapper']}")
    return {
        "built": built,
        "staged": staged,
        **artifacts,
    }

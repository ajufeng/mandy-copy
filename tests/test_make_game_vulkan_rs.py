"""Unit tests for opt-in `make_game.py --runtime vulkan-rs` and `tools/vulkan_rs_build.py`.

    python3 -I tests/test_make_game_vulkan_rs.py

Pure Python standard library only; zero game files; runs in <1s.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
for _p in (ROOT, TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import make_game  # noqa: E402
import vulkan_rs_build  # noqa: E402


def _make_fake_repo(base_dir: str) -> str:
    repo = os.path.join(base_dir, "repo")
    vulkan_dir = os.path.join(repo, "vulkan")
    cli_src = os.path.join(vulkan_dir, "apps", "vk-spv-cli", "src")
    os.makedirs(cli_src, exist_ok=True)
    with open(os.path.join(vulkan_dir, "Cargo.toml"), "w", encoding="utf-8", newline="\n") as f:
        f.write("[workspace]\nmembers = []\n")
    with open(os.path.join(cli_src, "main.rs"), "w", encoding="utf-8", newline="\n") as f:
        f.write("fn main() {}\n")
    return repo


def _make_synthetic_dxbc_with_hash(digest16: bytes) -> bytes:
    """Build a minimal 64-byte synthetic container with one HASH chunk for native_pso_hashes."""
    assert len(digest16) == 16
    chunk_payload = struct.pack("<I", 0) + digest16
    part_offset = 36  # 32-byte header + 1 u32 offset entry
    header = b"DXBC" + (b"\x00" * 24) + struct.pack("<II", 1, part_offset)
    part = b"HASH" + struct.pack("<I", len(chunk_payload)) + chunk_payload
    return header + part


class HelpAndCliDefaultsTest(unittest.TestCase):
    """Verify `--help` exposes opt-in flags and defaults preserve 100% legacy behavior."""

    def test_help_exposes_runtime_and_shader_compiler_flags(self):
        proc = subprocess.run(
            [sys.executable, "-I", os.path.join(ROOT, "make_game.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--runtime", proc.stdout)
        self.assertIn("vulkan-rs", proc.stdout)
        self.assertIn("--shader-compiler", proc.stdout)
        self.assertIn("--cargo-offline", proc.stdout)

    def test_default_cli_preserves_legacy_cpp_and_python_behavior_even_with_cargo_offline_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = os.path.join(tmp, "game")
            out = os.path.join(tmp, "out")
            work = os.path.join(tmp, "work")
            os.makedirs(game)
            captured = []
            orig_parse = argparse.ArgumentParser.parse_args

            def wrap_parse(parser_self, *args, **kwargs):
                ns = orig_parse(parser_self, *args, **kwargs)
                captured.append(ns)
                return ns

            argv = [
                "make_game.py",
                "--game", game,
                "--out", out,
                "--work", work,
                "--stages", "shaders,runtime",
                "--no-tui",
                "--jobs", "4",
            ]
            # Even with CARGO_NET_OFFLINE=true in environment, default cpp/python path must not leak rs_extra.
            with mock.patch.dict(os.environ, {"CARGO_NET_OFFLINE": "true"}, clear=False), \
                    mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(argparse.ArgumentParser, "parse_args", wrap_parse), \
                    mock.patch("make_game.leonida_tui.os.cpu_count", return_value=16), \
                    mock.patch("make_game.below_normal"), \
                    mock.patch("make_game.check", return_value={"expected_exe": "synthetic.exe"}), \
                    mock.patch("make_game.wave64_settings", return_value=(False, True)), \
                    mock.patch("make_game.runtime_gpu_per_vertex", return_value=None), \
                    mock.patch("make_game.runtime_gpu_barycentric_fallback", return_value=None), \
                    mock.patch("make_game.runtime_gpu_max_push_constants", return_value=None), \
                    mock.patch("make_game.runtime_gpu_integer_dot_product", return_value=None), \
                    mock.patch("make_game.runtime_gpu_denorm_ftz_f32", return_value=None), \
                    mock.patch("make_game.runtime_gpu_mesh_draws_crash", return_value=None), \
                    mock.patch("make_game.preflight") as mock_preflight, \
                    mock.patch("make_game.shaders") as mock_shaders, \
                    mock.patch("make_game.runtime") as mock_runtime, \
                    mock.patch("make_game.log"):
                rc = make_game.main()

            self.assertEqual(rc, 0)
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].runtime, "cpp")
            self.assertIsNone(captured[0].shader_compiler)
            self.assertFalse(captured[0].cargo_offline)
            mock_preflight.assert_called_once_with(
                ["shaders", "runtime"], os.path.abspath(work), False, None,
                emulate=False, keep_emulated=True, fallbacks=(), jobs=4, overlap=True,
            )
            mock_shaders.assert_called_once_with(
                os.path.abspath(game), os.path.abspath(work), 4,
                emulate=False, keep_emulated=True, fallbacks=(),
            )
            mock_runtime.assert_called_once_with(
                os.path.abspath(game), os.path.abspath(out), {"expected_exe": "synthetic.exe"},
                None, 4, work=os.path.abspath(work), sdl3=True,
            )

    def test_resolve_shader_compiler_defaults_and_overrides(self):
        self.assertEqual(vulkan_rs_build.resolve_shader_compiler("cpp", None), "python")
        self.assertEqual(vulkan_rs_build.resolve_shader_compiler("cpp", "rust"), "rust")
        self.assertEqual(vulkan_rs_build.resolve_shader_compiler("vulkan-rs", None), "rust")
        self.assertEqual(vulkan_rs_build.resolve_shader_compiler("vulkan-rs", "python"), "python")
        with self.assertRaises(ValueError):
            vulkan_rs_build.resolve_shader_compiler("unknown", None)
        with self.assertRaises(ValueError):
            vulkan_rs_build.resolve_shader_compiler("cpp", "llvm")

    def test_runtime_vulkan_rs_rejects_runtime_build(self):
        with mock.patch.object(
            sys, "argv", ["make_game.py", "--runtime", "vulkan-rs", "--runtime-build", "/tmp/rb"]
        ), mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as ctx:
                make_game.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--runtime-build only applies to --runtime cpp", err.getvalue())

    def test_invalid_runtime_choice_rejected(self):
        with mock.patch.object(sys, "argv", ["make_game.py", "--runtime", "dx11"]), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as ctx:
                make_game.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("invalid choice", err.getvalue())

    def test_vulkan_rs_default_stages_keep_runtime_and_omit_cpp_pipelines_on_posix_and_windows(self):
        for os_name in ("posix", "nt"):
            with self.subTest(os_name=os_name), tempfile.TemporaryDirectory() as tmp:
                game = os.path.join(tmp, "game")
                out = os.path.join(tmp, "out")
                os.makedirs(game)
                argv = [
                    "make_game.py",
                    "--game", game,
                    "--out", out,
                    "--runtime", "vulkan-rs",
                    "--no-tui",
                ]
                with mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(make_game.os, "name", os_name), \
                        mock.patch("make_game.cross_build_missing", return_value=["clang-cl"]) as mock_cross, \
                        mock.patch("make_game.below_normal"), \
                        mock.patch("make_game.check", return_value={"expected_exe": "synthetic.exe"}), \
                        mock.patch("make_game.wave64_settings", return_value=(False, True)), \
                        mock.patch("make_game.preflight") as mock_preflight, \
                        mock.patch("make_game.shaders") as mock_shaders, \
                        mock.patch("make_game.assets"), \
                        mock.patch("make_game.runtime") as mock_runtime, \
                        mock.patch("make_game.pipelines") as mock_pipelines, \
                        mock.patch("make_game.log"):
                    rc = make_game.main()
                self.assertEqual(rc, 0)
                mock_cross.assert_not_called()
                selected_stages = mock_preflight.call_args.args[0]
                self.assertEqual(selected_stages, ["check", "shaders", "assets", "runtime"])
                self.assertEqual(mock_preflight.call_args.kwargs["runtime_kind"], "vulkan-rs")
                self.assertEqual(mock_preflight.call_args.kwargs["shader_compiler"], "rust")
                self.assertEqual(mock_shaders.call_args.kwargs["shader_compiler"], "rust")
                self.assertEqual(mock_runtime.call_args.kwargs["runtime_kind"], "vulkan-rs")
                mock_pipelines.assert_not_called()


class VulkanRsCommandAndValidationTest(unittest.TestCase):
    """Test command construction, platform naming, quoting, and path validation."""

    def test_binary_and_wrapper_names_windows_vs_linux(self):
        self.assertEqual(vulkan_rs_build.binary_name("leonida-vk", is_windows=True), "leonida-vk.exe")
        self.assertEqual(vulkan_rs_build.binary_name("vk-spv-cli", is_windows=True), "vk-spv-cli.exe")
        self.assertEqual(vulkan_rs_build.binary_name("leonida-vk", is_windows=False), "leonida-vk")
        self.assertEqual(vulkan_rs_build.binary_name("vk-spv-cli", is_windows=False), "vk-spv-cli")
        self.assertEqual(vulkan_rs_build.wrapper_name(is_windows=True), "play-vulkan-rs.bat")
        self.assertEqual(vulkan_rs_build.wrapper_name(is_windows=False), "play-vulkan-rs.sh")

    def test_default_execute_flag_gates_on_linux_x86_64(self):
        self.assertFalse(vulkan_rs_build.default_execute_flag(is_windows=True))
        self.assertTrue(vulkan_rs_build.default_execute_flag(is_windows=False))
        self.assertTrue(
            vulkan_rs_build.default_execute_flag(is_windows=None, platform_name="linux", machine="x86_64")
        )
        self.assertFalse(
            vulkan_rs_build.default_execute_flag(is_windows=None, platform_name="linux", machine="aarch64")
        )
        self.assertFalse(
            vulkan_rs_build.default_execute_flag(is_windows=None, platform_name="darwin", machine="x86_64")
        )

    def test_build_cargo_command_profile_play_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_fake_repo(tmp)
            cmd = vulkan_rs_build.build_cargo_command(repo)
            expected_manifest = os.path.join(os.path.abspath(repo), "vulkan", "Cargo.toml")
            self.assertEqual(
                cmd,
                [
                    "cargo",
                    "build",
                    "--manifest-path",
                    expected_manifest,
                    "--profile",
                    "play",
                    "-p",
                    "leonida-vk",
                    "-p",
                    "vk-spv-cli",
                ],
            )
            cmd_offline = vulkan_rs_build.build_cargo_command(
                repo, offline=True, jobs=6, cargo_exe="/usr/bin/cargo"
            )
            self.assertEqual(cmd_offline[0], "/usr/bin/cargo")
            self.assertIn("--offline", cmd_offline)
            self.assertEqual(cmd_offline[-2:], ["-j", "6"])

    def test_cargo_offline_env_precedence(self):
        self.assertFalse(vulkan_rs_build.cargo_offline_enabled(False, env={}))
        self.assertTrue(vulkan_rs_build.cargo_offline_enabled(True, env={"LEONIDA_CARGO_OFFLINE": "0"}))
        self.assertTrue(vulkan_rs_build.cargo_offline_enabled(False, env={"LEONIDA_CARGO_OFFLINE": "1"}))
        self.assertTrue(vulkan_rs_build.cargo_offline_enabled(False, env={"CARGO_NET_OFFLINE": "true"}))
        # Explicit falsy LEONIDA_CARGO_OFFLINE must override CARGO_NET_OFFLINE=true.
        for falsy in ("0", "false", "no", "off", "FALSE"):
            with self.subTest(falsy=falsy):
                self.assertFalse(
                    vulkan_rs_build.cargo_offline_enabled(
                        False, env={"LEONIDA_CARGO_OFFLINE": falsy, "CARGO_NET_OFFLINE": "true"}
                    )
                )

    def test_missing_cargo_and_manifest_produce_actionable_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_repo = os.path.join(tmp, "empty_repo")
            os.makedirs(empty_repo)
            missing = vulkan_rs_build.preflight_missing(empty_repo, which=lambda _: None)
            self.assertEqual(len(missing), 2)
            self.assertIn("cargo", missing[0])
            self.assertIn("rustup.rs", missing[0])
            self.assertIn("vulkan/Cargo.toml", missing[1])

            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError) as ctx:
                vulkan_rs_build.require_prerequisites(empty_repo, which=lambda _: None)
            self.assertIn("cargo", str(ctx.exception))
            self.assertIn("vulkan/Cargo.toml", str(ctx.exception))

    def test_vfs_root_validation_rejects_unsafe_paths_files_and_dangling_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = os.path.join(tmp, "work")
            os.makedirs(valid)
            resolved = vulkan_rs_build.validate_vfs_root(valid, require_exists=True)
            self.assertEqual(resolved, os.path.realpath(valid))

            regular_file = os.path.join(tmp, "plain.txt")
            with open(regular_file, "w", encoding="utf-8") as f:
                f.write("not a dir")
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                vulkan_rs_build.validate_vfs_root(regular_file, require_exists=False)

            if os.name != "nt":
                dangling = os.path.join(tmp, "dangling_link")
                os.symlink(os.path.join(tmp, "no_such_target"), dangling)
                with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                    vulkan_rs_build.validate_vfs_root(dangling, require_exists=False)

                root_link = os.path.join(tmp, "root_link")
                os.symlink("/", root_link)
                with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                    vulkan_rs_build.validate_vfs_root(root_link, require_exists=False)

            bad_inputs = [
                "",
                "   ",
                "-flag-like",
                "/",
                "\\",
                "C:\\",
                "D:/",
                "\\\\server\\share\\",
                os.path.join(tmp, "work", "..", "other"),
                "a\\..\\b",
                os.path.join(tmp, "bad\x00path"),
                os.path.join(tmp, "bad\npath"),
                os.path.join(tmp, "bad\rpath"),
            ]
            for bad in bad_inputs:
                with self.subTest(bad=bad):
                    with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                        vulkan_rs_build.validate_vfs_root(bad)

            missing_dir = os.path.join(tmp, "does_not_exist")
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                vulkan_rs_build.validate_vfs_root(missing_dir, require_exists=True)

    def test_leading_dash_paths_rejected_in_command_builders(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = os.path.join(tmp, "work")
            os.makedirs(work)
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                vulkan_rs_build.build_launch_command("/bin/leonida-vk", "-evil.exe", work)
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                vulkan_rs_build.build_launch_command("/bin/leonida-vk", "/game/a.exe", work, crash_dir="-bad")
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                vulkan_rs_build.build_vk_spv_cli_command("/bin/vk-spv-cli", "-in.s", "/tmp/out.spv")
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError):
                vulkan_rs_build.build_vk_spv_cli_command("/bin/vk-spv-cli", "/tmp/in.s", "-out.spv")

    def test_build_launch_command_emits_window_or_headless_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = os.path.join(tmp, "game")
            os.makedirs(game)
            win_cmd = vulkan_rs_build.build_launch_command(
                "/bin/leonida-vk", os.path.join(game, "title.exe"), game, headless=False
            )
            self.assertIn("--window", win_cmd)
            self.assertNotIn("--headless", win_cmd)
            self.assertIn("--vfs-root", win_cmd)
            self.assertEqual(win_cmd[win_cmd.index("--vfs-root") + 1], os.path.realpath(game))

            hl_cmd = vulkan_rs_build.build_launch_command(
                "/bin/leonida-vk", os.path.join(game, "title.exe"), game, headless=True
            )
            self.assertIn("--headless", hl_cmd)
            self.assertNotIn("--window", hl_cmd)

    def test_windows_and_posix_quoting_and_wrappers(self):
        self.assertEqual(vulkan_rs_build.quote_cmd_arg(r"C:\My Games\Leonida"), r'"C:\My Games\Leonida"')
        self.assertEqual(vulkan_rs_build.quote_cmd_arg(r"C:\100%Pure\work"), r'"C:\100%%Pure\work"')
        # Trailing backslash must be doubled so CommandLineToArgvW does not escape the closing quote.
        self.assertEqual(vulkan_rs_build.quote_cmd_arg("C:\\work\\"), '"C:\\work\\\\"')
        for bad in ('a"b', "a\nb", "a\rb", "a\x00b"):
            with self.assertRaises(ValueError):
                vulkan_rs_build.quote_cmd_arg(bad)

        cmd = [
            r"C:\My Work\100%!bang!\vulkan-rs\leonida-vk.exe",
            "run",
            "--vfs-root",
            r"C:\My Work\100%!bang!",
            r"C:\Game & Assets\synthetic.exe",
        ]
        bat = vulkan_rs_build.render_windows_wrapper(cmd, spirv_dir=r"C:\My Work\100%!bang!\shaders\spirv")
        self.assertIn("\r\n", bat)
        self.assertTrue(bat.startswith("@echo off\r\nsetlocal DisableDelayedExpansion\r\nchcp 65001 >nul\r\n"))
        self.assertIn(
            'if not defined LEONIDA_SHADERS set "LEONIDA_SHADERS=C:\\My Work\\100%%!bang!\\shaders\\spirv"',
            bat,
        )
        self.assertIn('"C:\\My Work\\100%%!bang!\\vulkan-rs\\leonida-vk.exe" "run" "--vfs-root"', bat)
        self.assertIn("%*", bat)
        self.assertIn("exit /b %ERRORLEVEL%", bat)

        posix_cmd = [
            "/tmp/my work/it's $SAFE/vulkan-rs/leonida-vk",
            "run",
            "--execute",
            "--vfs-root",
            "/tmp/my work/it's $SAFE",
            "/tmp/game dir/synthetic.exe",
        ]
        sh_text = vulkan_rs_build.render_posix_wrapper(
            posix_cmd, spirv_dir="/tmp/my work/it's $SAFE/shaders/spirv"
        )
        self.assertTrue(sh_text.startswith("#!/bin/sh\n"))
        self.assertNotIn("\r", sh_text)
        self.assertIn('if [ -z "${LEONIDA_SHADERS:-}" ]; then\n', sh_text)
        self.assertIn('exec ', sh_text)
        self.assertIn('"$@"', sh_text)
        sh_bin = shutil.which("sh")
        if os.name != "nt" and sh_bin:
            with tempfile.TemporaryDirectory() as tmp:
                script_path = os.path.join(tmp, "play-vulkan-rs.sh")
                with open(script_path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(sh_text)
                check_proc = subprocess.run(
                    [sh_bin, "-n", script_path],
                    capture_output=True,
                    text=True,
                    check=False,
                    shell=False,
                )
                self.assertEqual(check_proc.returncode, 0, check_proc.stderr)

    def test_build_vk_spv_cli_command_maps_flags_safely(self):
        cmd = vulkan_rs_build.build_vk_spv_cli_command(
            "/work/vulkan-rs/vk-spv-cli",
            "/work/shaders/dxbc/disasm/cs_test.s",
            "/work/shaders/spirv/cs_test.spv",
            stage="cs",
            wave=64,
            validate=True,
            fallbacks=("--pc-tail-ubo", "--no-ftz32", "--bary-fallback", "--compact-spirv"),
        )
        self.assertEqual(
            cmd,
            [
                "/work/vulkan-rs/vk-spv-cli",
                "compile",
                "/work/shaders/dxbc/disasm/cs_test.s",
                "-o",
                "/work/shaders/spirv/cs_test.spv",
                "--validate",
                "--stage",
                "cs",
                "--wave64",
                "--tail-ubo128",
                "--no-ftz32",
                "--bary-fallback",
            ],
        )

    def test_rust_compiler_fingerprint_tracks_binary_and_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_fake_repo(tmp)
            cli = os.path.join(tmp, "vk-spv-cli")
            self.assertEqual(vulkan_rs_build.rust_compiler_fingerprint(repo, cli_exe=cli), "")
            with open(cli, "wb") as f:
                f.write(b"cli-v1")
            fp1 = vulkan_rs_build.rust_compiler_fingerprint(repo, cli_exe=cli)
            self.assertEqual(len(fp1), 64)
            # Rebuilding the binary changes the fingerprint.
            with open(cli, "wb") as f:
                f.write(b"cli-v2")
            fp2 = vulkan_rs_build.rust_compiler_fingerprint(repo, cli_exe=cli)
            self.assertNotEqual(fp1, fp2)
            # Editing a Rust compiler source file also changes the fingerprint.
            main_rs = os.path.join(repo, "vulkan", "apps", "vk-spv-cli", "src", "main.rs")
            with open(main_rs, "w", encoding="utf-8") as f:
                f.write("fn main() { /* edited */ }\n")
            fp3 = vulkan_rs_build.rust_compiler_fingerprint(repo, cli_exe=cli)
            self.assertNotEqual(fp2, fp3)


class VulkanRsMockedEndToEndTest(unittest.TestCase):
    """End-to-end tests with mocked subprocesses inside TemporaryDirectory (zero game files)."""

    def test_build_vulkan_rs_forwards_custom_env_and_quotes_logged_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            spaced = os.path.join(tmp, "my repo")
            os.makedirs(spaced)
            repo = _make_fake_repo(spaced)
            custom_target = os.path.join(tmp, "custom target")
            custom_env = {"CARGO_TARGET_DIR": custom_target, "PATH": "/usr/bin"}

            seen_kwargs: list[dict] = []
            logs: list[str] = []

            def fake_runner(cmd, **kwargs):
                seen_kwargs.append(dict(kwargs))
                self.assertIs(kwargs.get("shell"), False)
                out_dir = os.path.join(custom_target, "play")
                os.makedirs(out_dir, exist_ok=True)
                for pkg in vulkan_rs_build.WORKSPACE_PACKAGES:
                    with open(os.path.join(out_dir, vulkan_rs_build.binary_name(pkg, is_windows=False)), "wb") as f:
                        f.write(b"bin")
                return subprocess.CompletedProcess(cmd, 0)

            built = vulkan_rs_build.build_vulkan_rs(
                repo,
                is_windows=False,
                which=lambda n: "/usr/bin/cargo" if n == "cargo" else None,
                runner=fake_runner,
                env=custom_env,
                log_fn=logs.append,
            )
            self.assertEqual(seen_kwargs[0]["env"], custom_env)
            self.assertTrue(built["leonida-vk"].startswith(os.path.abspath(custom_target)))
            # Logged Cargo invocation must quote the path containing spaces.
            self.assertTrue(any("'"+os.path.join(os.path.abspath(repo), "vulkan", "Cargo.toml")+"'" in line
                                or '"'+os.path.join(os.path.abspath(repo), "vulkan", "Cargo.toml")+'"' in line
                                for line in logs), logs)

    def test_stage_binaries_skips_identical_destination_and_uses_replace_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "target")
            work = os.path.join(tmp, "work")
            os.makedirs(src_dir)
            src_bin = os.path.join(src_dir, "vk-spv-cli")
            with open(src_bin, "wb") as f:
                f.write(b"identical-payload")

            with mock.patch("vulkan_rs_build.replace_retry", wraps=vulkan_rs_build.replace_retry) as spy_replace:
                staged1 = vulkan_rs_build.stage_binaries({"vk-spv-cli": src_bin}, work, is_windows=False)
                self.assertEqual(spy_replace.call_count, 1)
                # Second call with identical bytes must NOT replace the destination file (safe on Windows!).
                staged2 = vulkan_rs_build.stage_binaries({"vk-spv-cli": src_bin}, work, is_windows=False)
                self.assertEqual(spy_replace.call_count, 1)
                self.assertEqual(staged1, staged2)
                # If execute bit was stripped on POSIX, identical-bytes fast path still repairs +x without replacing.
                if os.name != "nt":
                    os.chmod(staged2["vk-spv-cli"], 0o644)
                    self.assertFalse(os.access(staged2["vk-spv-cli"], os.X_OK))
                    vulkan_rs_build.stage_binaries({"vk-spv-cli": src_bin}, work, is_windows=False)
                    self.assertEqual(spy_replace.call_count, 1)
                    self.assertTrue(os.access(staged2["vk-spv-cli"], os.X_OK))
                # Mutating source triggers atomic replace again.
                with open(src_bin, "wb") as f:
                    f.write(b"updated-payload")
                vulkan_rs_build.stage_binaries({"vk-spv-cli": src_bin}, work, is_windows=False)
                self.assertEqual(spy_replace.call_count, 2)

    def test_build_stage_manifest_and_wrapper_linux_and_windows(self):
        for target_windows in (False, True):
            with self.subTest(target_windows=target_windows), tempfile.TemporaryDirectory() as tmp:
                repo = _make_fake_repo(tmp)
                game = os.path.join(tmp, "game")
                out = os.path.join(tmp, "out")
                work = os.path.join(tmp, "work")
                os.makedirs(game)
                os.makedirs(work)

                recorded_calls: list[tuple[list[str], dict]] = []

                def fake_runner(cmd, **kwargs):
                    recorded_calls.append((list(cmd), dict(kwargs)))
                    self.assertFalse(kwargs.get("shell", False))
                    target_dir = vulkan_rs_build.cargo_target_dir(repo, profile="play", env={})
                    os.makedirs(target_dir, exist_ok=True)
                    for pkg in vulkan_rs_build.WORKSPACE_PACKAGES:
                        bname = vulkan_rs_build.binary_name(pkg, is_windows=target_windows)
                        with open(os.path.join(target_dir, bname), "wb") as f:
                            f.write(f"synthetic-{pkg}-binary".encode("ascii"))
                    return subprocess.CompletedProcess(cmd, 0)

                logs: list[str] = []
                result = vulkan_rs_build.run_vulkan_rs_runtime_stage(
                    repo_root=repo,
                    game_dir=game,
                    out_dir=out,
                    work_dir=work,
                    expected_exe="synthetic_title.exe",
                    jobs=4,
                    offline=True,
                    shader_compiler="rust",
                    is_windows=target_windows,
                    which=lambda name: "/usr/bin/cargo" if name == "cargo" else None,
                    runner=fake_runner,
                    env={},
                    log_fn=logs.append,
                )

                self.assertEqual(len(recorded_calls), 1)
                cargo_cmd, cargo_kw = recorded_calls[0]
                self.assertIs(cargo_kw["shell"], False)
                self.assertEqual(cargo_cmd[:6], [
                    "/usr/bin/cargo",
                    "build",
                    "--manifest-path",
                    os.path.join(os.path.abspath(repo), "vulkan", "Cargo.toml"),
                    "--profile",
                    "play",
                ])
                self.assertIn("--offline", cargo_cmd)
                self.assertIn("leonida-vk", cargo_cmd)
                self.assertIn("vk-spv-cli", cargo_cmd)

                stage_dir = os.path.join(os.path.abspath(work), "vulkan-rs")
                self.assertEqual(result["stage_dir"], stage_dir)
                expected_vk = os.path.join(
                    stage_dir, vulkan_rs_build.binary_name("leonida-vk", is_windows=target_windows)
                )
                expected_cli = os.path.join(
                    stage_dir, vulkan_rs_build.binary_name("vk-spv-cli", is_windows=target_windows)
                )
                self.assertTrue(os.path.isfile(expected_vk))
                self.assertTrue(os.path.isfile(expected_cli))

                manifest_path = os.path.join(stage_dir, "launch.json")
                self.assertTrue(os.path.isfile(manifest_path))
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)
                self.assertEqual(manifest["schema_version"], 1)
                self.assertEqual(manifest["runtime"], "vulkan-rs")
                self.assertEqual(manifest["profile"], "play")
                self.assertEqual(manifest["shader_compiler"], "rust")
                self.assertEqual(manifest["binaries"]["leonida_vk"], expected_vk)
                self.assertEqual(manifest["binaries"]["vk_spv_cli"], expected_cli)
                self.assertEqual(manifest["paths"]["vfs_root"], os.path.realpath(game))
                self.assertEqual(manifest["command"][0], expected_vk)
                if target_windows:
                    # Windows omits --execute because leonida-vk native PE execution is Linux x86-64 only.
                    self.assertNotIn("--execute", manifest["command"])
                    self.assertEqual(manifest["command"][1:4], ["run", "--window", "--vfs-root"])
                    self.assertEqual(manifest["command"][4], os.path.realpath(game))
                else:
                    self.assertEqual(
                        manifest["command"][1:5], ["run", "--execute", "--window", "--vfs-root"]
                    )
                    self.assertEqual(manifest["command"][5], os.path.realpath(game))
                self.assertEqual(manifest["command"][-1], os.path.join(os.path.abspath(game), "synthetic_title.exe"))

                expected_wrapper = os.path.join(
                    os.path.abspath(out),
                    "play-vulkan-rs.bat" if target_windows else "play-vulkan-rs.sh",
                )
                self.assertEqual(result["wrapper"], expected_wrapper)
                self.assertTrue(os.path.isfile(expected_wrapper))
                if not target_windows and os.name != "nt":
                    self.assertTrue(os.stat(expected_wrapper).st_mode & stat.S_IXUSR)

    def test_write_launch_artifacts_omits_execute_on_non_linux_x86_64_posix_hosts(self):
        for plat, arch in (("darwin", "arm64"), ("linux", "aarch64")):
            with self.subTest(platform=plat, machine=arch), tempfile.TemporaryDirectory() as tmp:
                game = os.path.join(tmp, "game")
                out = os.path.join(tmp, "out")
                work = os.path.join(tmp, "work")
                stage = os.path.join(work, "vulkan-rs")
                os.makedirs(game)
                os.makedirs(stage)
                staged = {
                    "leonida-vk": os.path.join(stage, "leonida-vk"),
                    "vk-spv-cli": os.path.join(stage, "vk-spv-cli"),
                }
                for p in staged.values():
                    with open(p, "wb") as f:
                        f.write(b"bin")
                with mock.patch.object(vulkan_rs_build.os, "name", "posix"), \
                        mock.patch.object(vulkan_rs_build.sys, "platform", plat), \
                        mock.patch.object(vulkan_rs_build.platform, "machine", return_value=arch):
                    artifacts = vulkan_rs_build.write_launch_artifacts(
                        game_dir=game,
                        expected_exe="synthetic.exe",
                        work_dir=work,
                        out_dir=out,
                        staged_binaries=staged,
                        is_windows=None,
                    )
                with open(artifacts["manifest"], encoding="utf-8") as f:
                    manifest = json.load(f)
                self.assertNotIn("--execute", manifest["command"])
                with open(artifacts["wrapper"], encoding="utf-8") as f:
                    wrapper_text = f.read()
                self.assertNotIn("--execute", wrapper_text)

    def test_compile_shaders_rust_populates_fssm_sha256_and_passes_unmocked_native_pso_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dxbc = os.path.join(tmp, "shaders", "dxbc")
            fssm_dir = os.path.join(dxbc, "fssm")
            disasm = os.path.join(dxbc, "disasm")
            spirv = os.path.join(tmp, "shaders", "spirv")
            os.makedirs(fssm_dir)
            os.makedirs(disasm)
            cli_exe = os.path.join(tmp, "vk-spv-cli")
            with open(cli_exe, "wb") as f:
                f.write(b"fake-cli")

            digest16 = bytes(range(16))
            fssm_bytes = b"SYNTHETIC_FSSM_PAYLOAD"
            expected_fssm_sha = hashlib.sha256(fssm_bytes).hexdigest()

            with open(os.path.join(dxbc, "cs_zero.dxbc"), "wb") as f:
                f.write(_make_synthetic_dxbc_with_hash(digest16))
            with open(os.path.join(fssm_dir, "cs_zero.fssm"), "wb") as f:
                f.write(fssm_bytes)
            with open(os.path.join(dxbc, "index.json"), "w", encoding="utf-8") as f:
                json.dump([{"file": "cs_zero.dxbc", "stage": "cs"}, {"file": "ps_zero.dxbc", "stage": "ps"}], f)
            with open(os.path.join(disasm, "cs_zero.s"), "w", encoding="utf-8") as f:
                f.write("; stage: cs\n\ts_endpgm\n")
            with open(os.path.join(disasm, "ps_zero.asm"), "w", encoding="utf-8") as f:
                f.write("; stage: ps\n\ts_endpgm\n")

            seen_cmds: list[list[str]] = []
            logs: list[str] = []

            def fake_cli_runner(cmd, **kwargs):
                self.assertIs(kwargs.get("shell"), False)
                seen_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                with open(cmd[out_idx], "wb") as out_f:
                    out_f.write(b"SYNTHETIC_SPV_BYTES_" + os.path.basename(cmd[2]).encode("ascii"))
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="ok")

            summary = vulkan_rs_build.compile_shaders_rust(
                disasm,
                spirv,
                cli_exe,
                jobs=2,
                validate=True,
                emulate=True,
                fallbacks=("--pc-tail-ubo", "--compact-spirv"),
                runner=fake_cli_runner,
                log_fn=logs.append,
            )

            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["compiled"], 2)
            self.assertEqual(summary["failed"], 0)
            self.assertEqual(len(seen_cmds), 2)
            for cmd in seen_cmds:
                self.assertEqual(cmd[:2], [cli_exe, "compile"])
                self.assertIn("--validate", cmd)
                self.assertIn("--tail-ubo128", cmd)

            # Verify NIT-1 notes for unmapped fallback & emulate=True were logged.
            self.assertTrue(any("--compact-spirv" in line for line in logs), logs)
            self.assertTrue(any("wave64 emulation" in line for line in logs), logs)

            with open(os.path.join(spirv, "index.json"), encoding="utf-8") as f:
                index = json.load(f)
            self.assertEqual(sorted(index.keys()), ["cs_zero", "ps_zero"])
            self.assertEqual(index["cs_zero"]["fssm_sha256"], expected_fssm_sha)
            self.assertNotIn("fssm_sha256", index["ps_zero"])

            # Unmocked native_pso_hashes must succeed and index cs_zero's HASH digest!
            with mock.patch("make_game.log"):
                make_game.native_pso_hashes(dxbc, spirv)
            catalog = os.path.join(spirv, "native_hashes.txt")
            self.assertTrue(os.path.isfile(catalog))
            with open(catalog, encoding="utf-8") as f:
                catalog_text = f.read()
            self.assertIn(f"{digest16.hex()}\tcs\t../dxbc/cs_zero.dxbc", catalog_text)

    def test_compile_shaders_rust_failure_drops_stale_index_and_reports_unlink_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            disasm = os.path.join(tmp, "disasm")
            spirv = os.path.join(tmp, "spirv")
            os.makedirs(disasm)
            os.makedirs(spirv)
            cli_exe = os.path.join(tmp, "vk-spv-cli")
            with open(cli_exe, "wb") as f:
                f.write(b"fake-cli")
            with open(os.path.join(disasm, "bad.asm"), "w", encoding="utf-8") as f:
                f.write("\ts_endpgm\n")
            stale_index = os.path.join(spirv, "index.json")
            with open(stale_index, "w", encoding="utf-8") as f:
                json.dump({"old": {}}, f)

            def failing_runner(cmd, **kwargs):
                self.assertIs(kwargs.get("shell"), False)
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="error: synthetic decode fail")

            # First verify OSError removing stale index is reported, not swallowed.
            with mock.patch("os.remove", side_effect=PermissionError(13, "Access denied")):
                with self.assertRaises(vulkan_rs_build.VulkanRsBuildError) as ctx:
                    vulkan_rs_build.compile_shaders_rust(disasm, spirv, cli_exe, runner=failing_runner)
            self.assertIn("could not be removed", str(ctx.exception))
            self.assertIn("Access denied", str(ctx.exception))

            # Now verify normal removal deletes the stale index.
            with self.assertRaises(vulkan_rs_build.VulkanRsBuildError) as ctx:
                vulkan_rs_build.compile_shaders_rust(disasm, spirv, cli_exe, runner=failing_runner)
            self.assertIn("failed on 1 of 1", str(ctx.exception))
            self.assertIn("synthetic decode fail", str(ctx.exception))
            self.assertFalse(os.path.exists(stale_index))

    def test_make_game_preflight_vulkan_rs_checks_cargo_and_skips_cpp_toolchains(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = os.path.join(tmp, "work")
            err = io.StringIO()
            with mock.patch("sys.stderr", err), \
                    mock.patch.object(make_game.sys, "version_info", (3, 12, 0)), \
                    mock.patch("make_game.visual_cpp_tools_ok") as mock_vs, \
                    mock.patch("make_game.cross_build_missing") as mock_cross, \
                    mock.patch("make_game.cross_configure") as mock_cfg, \
                    mock.patch("make_game.vulkan_rs_build.shutil.which", return_value=None):
                with self.assertRaises(SystemExit) as ctx:
                    make_game.preflight(["runtime"], work, runtime_kind="vulkan-rs", shader_compiler="rust")
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn("cargo", err.getvalue())
            mock_vs.assert_not_called()
            mock_cross.assert_not_called()
            mock_cfg.assert_not_called()

    def test_make_game_preflight_shaders_rust_still_requires_spirv_as_and_cargo(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = os.path.join(tmp, "work")
            err = io.StringIO()
            with mock.patch("sys.stderr", err), \
                    mock.patch.object(make_game.sys, "version_info", (3, 12, 0)), \
                    mock.patch("make_game.mc_command", return_value=["llvm-mc"]), \
                    mock.patch("make_game.shutil.which", side_effect=lambda t: "/usr/bin/" + t if t in ("llvm-mc", "spirv-val") else None), \
                    mock.patch("make_game.vulkan_rs_build.shutil.which", return_value=None):
                with self.assertRaises(SystemExit) as ctx:
                    make_game.preflight(["shaders"], work, runtime_kind="vulkan-rs", shader_compiler="rust")
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn("spirv-as", err.getvalue())
            self.assertIn("cargo", err.getvalue())

    def test_make_game_main_end_to_end_runtime_vulkan_rs_mocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_fake_repo(tmp)
            game = os.path.join(tmp, "game")
            out = os.path.join(tmp, "out")
            work = os.path.join(tmp, "work")
            os.makedirs(game)

            calls: list[list[str]] = []

            def fake_subprocess_run(cmd, **kwargs):
                self.assertIs(kwargs.get("shell"), False)
                calls.append(list(cmd))
                target_dir = vulkan_rs_build.cargo_target_dir(repo, profile="play", env={})
                os.makedirs(target_dir, exist_ok=True)
                for pkg in vulkan_rs_build.WORKSPACE_PACKAGES:
                    with open(os.path.join(target_dir, vulkan_rs_build.binary_name(pkg)), "wb") as f:
                        f.write(b"fake-rust-bin")
                return subprocess.CompletedProcess(cmd, 0)

            argv = [
                "make_game.py",
                "--game", game,
                "--out", out,
                "--work", work,
                "--runtime", "vulkan-rs",
                "--stages", "runtime",
                "--cargo-offline",
                "--jobs", "2",
                "--no-tui",
            ]
            clean_env = {k: v for k, v in os.environ.items() if k != "CARGO_TARGET_DIR"}
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                    mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(make_game, "ROOT", repo), \
                    mock.patch("make_game.leonida_tui.os.cpu_count", return_value=8), \
                    mock.patch("make_game.below_normal"), \
                    mock.patch("make_game.check", return_value={"expected_exe": "synthetic.exe"}), \
                    mock.patch("make_game.vulkan_rs_build.shutil.which", side_effect=lambda n: "/usr/bin/cargo" if n == "cargo" else None), \
                    mock.patch("make_game.vulkan_rs_build.subprocess.run", side_effect=fake_subprocess_run), \
                    mock.patch("make_game.log"):
                rc = make_game.main()

            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertIn("--profile", calls[0])
            self.assertIn("play", calls[0])
            self.assertIn("--offline", calls[0])
            self.assertTrue(os.path.isfile(os.path.join(work, "vulkan-rs", "launch.json")))
            self.assertTrue(os.path.isfile(os.path.join(out, vulkan_rs_build.wrapper_name())))

    def test_make_game_shaders_stage_rust_clears_python_shards_and_updates_reusability(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_fake_repo(tmp)
            game = os.path.join(tmp, "game")
            work = os.path.join(tmp, "work")
            dxbc = os.path.join(work, "shaders", "dxbc")
            fssm_dir = os.path.join(dxbc, "fssm")
            disasm = os.path.join(dxbc, "disasm")
            spirv_dir = os.path.join(work, "shaders", "spirv")
            os.makedirs(game)
            os.makedirs(fssm_dir)
            os.makedirs(disasm)
            os.makedirs(spirv_dir)

            sig = '["llvm-mc", "21.0"]'
            with open(os.path.join(dxbc, "cs_one.dxbc"), "wb") as f:
                f.write(_make_synthetic_dxbc_with_hash(b"\x11" * 16))
            with open(os.path.join(fssm_dir, "cs_one.fssm"), "wb") as f:
                f.write(b"FSSM_BODY")
            with open(os.path.join(dxbc, "index.json"), "w", encoding="utf-8") as f:
                json.dump([{"file": "cs_one.dxbc", "stage": "cs"}], f)
            with open(os.path.join(dxbc, "fssm_index.json"), "w", encoding="utf-8") as f:
                json.dump([{"name": "cs_one"}], f)
            with open(os.path.join(disasm, "cs_one.s"), "w", encoding="utf-8") as f:
                f.write("; stage: cs\n\ts_endpgm\n")
            with open(os.path.join(dxbc, "disasm.done"), "w", encoding="utf-8") as f:
                json.dump({"llvm": sig, "listings": ["cs_one"]}, f)

            # Seed stale Python shard files that MUST be cleared when switching to Rust.
            for stale_name in ("shards.json", "shard0.json", "index.part0.json"):
                with open(os.path.join(spirv_dir, stale_name), "w", encoding="utf-8") as f:
                    f.write("{}\n")

            def fake_run(cmd, **kwargs):
                self.assertIs(kwargs.get("shell"), False)
                if os.path.basename(cmd[0]) == "cargo":
                    target_dir = vulkan_rs_build.cargo_target_dir(repo, profile="play", env={})
                    os.makedirs(target_dir, exist_ok=True)
                    with open(os.path.join(target_dir, vulkan_rs_build.binary_name("vk-spv-cli")), "wb") as f:
                        f.write(b"fake-vk-spv-cli-v1")
                    return subprocess.CompletedProcess(cmd, 0)
                if "compile" in cmd:
                    out_idx = cmd.index("-o") + 1
                    with open(cmd[out_idx], "wb") as f:
                        f.write(b"SYNTHETIC_SPV_OK")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="ok")
                raise AssertionError(f"unexpected subprocess command: {cmd!r}")

            clean_env = {k: v for k, v in os.environ.items() if k != "CARGO_TARGET_DIR"}
            with mock.patch.dict(os.environ, clean_env, clear=True), \
                    mock.patch.object(make_game, "ROOT", repo), \
                    mock.patch("make_game.llvm_mc_signature", return_value=sig), \
                    mock.patch("make_game.fspx_shaders"), \
                    mock.patch("make_game.bvh_shaders"), \
                    mock.patch("make_game.library_shaders"), \
                    mock.patch("make_game.exe_shaders"), \
                    mock.patch("make_game.shutil.which", return_value="/usr/bin/spirv-val"), \
                    mock.patch("make_game.vulkan_rs_build.shutil.which", return_value="/usr/bin/cargo"), \
                    mock.patch("make_game.vulkan_rs_build.subprocess.run", side_effect=fake_run), \
                    mock.patch("make_game.log"):
                make_game.shaders(game, work, jobs=1, shader_compiler="rust", cargo_offline=True)

                # Stale Python shards must be gone, native_hashes.txt written unmocked.
                for stale_name in ("shards.json", "shard0.json", "index.part0.json"):
                    self.assertFalse(os.path.exists(os.path.join(spirv_dir, stale_name)), stale_name)
                self.assertTrue(os.path.isfile(os.path.join(spirv_dir, "native_hashes.txt")))

                # Reusability checks compiler match AND Rust binary/source fingerprint.
                self.assertTrue(
                    make_game.shader_outputs_reusable(work, False, False, shader_compiler="rust")
                )
                self.assertFalse(
                    make_game.shader_outputs_reusable(work, False, False, shader_compiler="python")
                )
                # Replacing staged vk-spv-cli binary invalidates Rust reusability!
                staged_cli = vulkan_rs_build.staged_binary_path(work, vulkan_rs_build.BIN_VK_SPV_CLI)
                with open(staged_cli, "wb") as f:
                    f.write(b"fake-vk-spv-cli-v2")
                self.assertFalse(
                    make_game.shader_outputs_reusable(work, False, False, shader_compiler="rust")
                )

            with open(os.path.join(spirv_dir, "shader_compiler.txt"), encoding="utf-8") as f:
                self.assertEqual(f.read().strip(), "rust")
            with open(os.path.join(spirv_dir, "index.json"), encoding="utf-8") as f:
                idx = json.load(f)
            self.assertIn("cs_one", idx)
            self.assertIn("fssm_sha256", idx["cs_one"])
            self.assertTrue(os.path.isfile(os.path.join(spirv_dir, "cs_one.spv")))


if __name__ == "__main__":
    unittest.main()

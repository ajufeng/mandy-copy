#!/usr/bin/env python3
"""Leonida Launcher: a desktop window to start the port, set its options and look after it.

Pages: Play (the PLAY button, the launcher's output and the state), Settings (game and data folders, the switches of
scripts/play-d3d12.ps1), Mods (the enabled switches of mods/*/mod.json), Tools (fetch NVIDIA's DLSS files, rebuild the
runtime, open folders) and About. Settings are kept in a JSON file under the user's config folder
(%APPDATA%\\Leonida\\launcher.json, ~/.config/leonida/launcher.json).

Standard library only (Tkinter for the window). It is Leonida's own design: no artwork of the game, no company logos;
the hero picture is the newest screenshot the user has made, read at run time, else a generated gradient.

    python -I tools/leonida_launcher.py           (Windows: Launcher.bat)
    python3 tools/leonida_launcher.py             (Linux)

The pure parts (settings, the command line, the mod list) have no Tkinter in them and are tested without a display
(tests/test_leonida_launcher.py).
"""
from __future__ import annotations

import importlib.util
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time

EXPECTED_EXE = "game_scarlett_master.exe"
# Shown beside "Precompile every pipeline" and when it is ticked: players kept compiling in the game after the full
# precompile because NVIDIA's shader cache was at its default size, which throws part of it away.
NVIDIA_CACHE_NOTE = ("Set NVIDIA's shader cache to Unlimited first: NVIDIA Control Panel > Manage 3D settings > "
                     "Global Settings > Shader Cache Size > Unlimited > Apply (a global setting, not per program). "
                     "With the default size the driver throws part of the precompiled pipelines away and the game "
                     "compiles them again while it runs.")
WINDOWS = os.name == "nt"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Switches of scripts/play-d3d12.ps1 that the Settings page offers, with the value they have by default.
RESOLUTIONS = ("", "2160", "1440", "1080", "720", "540", "480")
DLSS_MODES = ("", "quality", "balanced", "performance", "ultra")
FRAME_GEN = (0, 2, 3, 4, 5, 6)
ASPECT_RATIOS = {"": "default", "auto": "Match monitor", "16:9": "16:9", "21:9": "21:9", "32:9": "32:9"}
LEGACY_ASPECT_RATIOS = {"off": "16:9", "0": "16:9", "3440x1440": "21:9", "3840x1080": "32:9", "5120x1440": "32:9"}
WIDE_ASPECTS = ("21:9", "32:9")
HUD_POSITIONS = {"": "default", "edges": "Screen edges", "center": "Centered", "off": "Off"}
PRESENT_SCALES = ("", "fit", "stretch")
ASPECT = re.compile(r"^(auto|\d+(\.\d+)?([:x/]\d+(\.\d+)?)?)$")   # the script's own pattern for -Aspect
ADAPTER = re.compile(r"^[\w #.()+-]{0,64}$")                         # part of a card's name, or #<index>
DEFAULTS: dict = {
    "game_dir": "",
    "data_dir": "",
    "mods_dir": "",
    "dlss": True,            # off = -NoDlss
    "ray_tracing": False,    # -RayTracing
    "hardware_rt": False,    # -HardwareRT (a trial, in place of -RayTracing)
    "smooth_motion": False,  # -SmoothMotion
    "precompile": True,      # off = -NoPrecompile
    "precompile_all": True, # off = -PrecompileUsed
    "series_x": False,       # -SeriesX
    "quality": False,        # -Quality
    "resolution": "",        # -Resolution <height>, empty = the default path
    "capture": False,        # -Capture
    "log": False,            # -Log
    "series_s": False,       # -SeriesS (the script's default is Series X)
    "dlss_mode": "",         # -Dlss <mode>, empty = the profile's own path
    "frame_gen": 0,          # -FrameGen <n>, 0 = off
    "aspect_ratio": "",      # -AspectRatio <ratio>, empty = follow the F1 settings
    "hud_position": "",      # -HudPosition <position>, empty = follow the F1 settings
    "aspect": "",            # -Aspect <shape>, empty = 16:9
    "present_scale": "",     # -PresentScale, with -Aspect; empty = the script's default (fit)
    "adapter": "",           # -Adapter <part of the card's name, or #index>
    "last_switches": "",     # switch_args at the last PLAY, as JSON: only the ones changed since are -Chosen
    "background": "",        # the picture behind PLAY in launcher/; "" = background.* in config_dir()
    "check_updates": True,   # at start: is the clone behind its upstream (git fetch)
}
# The options with a fixed set of values, and the others whose text has to match a pattern.
CHOICES: dict = {"resolution": RESOLUTIONS, "dlss_mode": DLSS_MODES, "frame_gen": FRAME_GEN,
                 "present_scale": PRESENT_SCALES, "aspect_ratio": ASPECT_RATIOS, "hud_position": HUD_POSITIONS}
PATTERNS: dict = {"aspect": ASPECT, "adapter": ADAPTER}


# ---------------------------------------------------------------- settings

def config_dir() -> str:
    if WINDOWS:
        base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "Leonida")


def config_path() -> str:
    return os.path.join(config_dir(), "launcher.json")


def normalise(data: object) -> dict:
    """The defaults with every valid value of `data` laid over them; anything of the wrong type is dropped."""
    settings = dict(DEFAULTS)
    if not isinstance(data, dict):
        return settings
    for key, default in DEFAULTS.items():
        value = data.get(key, default)
        if key in CHOICES:   # the type is checked too: False == 0 would pass for frame_gen
            settings[key] = value if type(value) is type(default) and value in CHOICES[key] else default
        elif isinstance(default, bool):
            settings[key] = value if isinstance(value, bool) else default
        elif key in PATTERNS:
            settings[key] = value.strip() if isinstance(value, str) and PATTERNS[key].match(value.strip()) else default
        else:
            settings[key] = value if isinstance(value, str) else default
    legacy = data.get("ultrawide")
    if "aspect_ratio" not in data and isinstance(legacy, str):
        settings["aspect_ratio"] = LEGACY_ASPECT_RATIOS.get(legacy, "")
    if settings["series_s"]:
        settings["series_x"] = False
    if not settings["precompile"]:
        settings["precompile_all"] = False
    return settings


def load_settings(path: str | None = None) -> dict:
    try:
        with open(path or config_path(), encoding="utf-8") as f:
            return normalise(json.load(f))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return normalise(None)


def save_settings(settings: dict, path: str | None = None) -> None:
    path = path or config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(normalise(settings), f, indent=2, ensure_ascii=False)
        f.write("\n")


def game_exe_present(folder: str) -> bool:
    return bool(folder) and os.path.isfile(os.path.join(folder, EXPECTED_EXE))


def mods_dir_of(settings: dict) -> str:
    return settings.get("mods_dir") or os.path.join(REPO, "mods")


# ---------------------------------------------------------------- the command line

def primary_display_size() -> tuple[int, int] | None:
    """Read the current primary display mode in physical pixels on Windows."""
    if not WINDOWS:
        return None
    import ctypes
    from ctypes import wintypes

    class DevMode(ctypes.Structure):
        # DEVMODEW, with the unused union members represented by their display fields.
        _fields_ = [
            ("device_name", wintypes.WCHAR * 32),
            ("spec_version", wintypes.WORD), ("driver_version", wintypes.WORD),
            ("size", wintypes.WORD), ("driver_extra", wintypes.WORD), ("fields", wintypes.DWORD),
            ("display", wintypes.DWORD * 4),
            ("print_fields", ctypes.c_short * 5), ("form_name", wintypes.WCHAR * 32),
            ("log_pixels", wintypes.WORD), ("bits_per_pixel", wintypes.DWORD),
            ("width", wintypes.DWORD), ("height", wintypes.DWORD), ("remaining", wintypes.DWORD * 10),
        ]

    mode = DevMode()
    mode.size = ctypes.sizeof(mode)
    current_display_settings = 0xFFFFFFFF
    read_mode = ctypes.windll.user32.EnumDisplaySettingsW
    read_mode.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.LPVOID)
    read_mode.restype = wintypes.BOOL
    if read_mode(None, current_display_settings, ctypes.byref(mode)):
        return mode.width, mode.height
    width = ctypes.windll.user32.GetSystemMetrics(0)
    height = ctypes.windll.user32.GetSystemMetrics(1)
    return (width, height) if width > 0 and height > 0 else None


def monitor_is_ultrawide(size: tuple[int, int]) -> bool:
    """Match the native aspect classifier in leonida-gpu/src/aspect.rs."""
    width, height = size
    return ((height >= 1080 and width * 9 == height * 32)
            or (width >= 2560 and height >= 1080 and abs(width * 27 - height * 64) * 100 <= height * 64 * 2))


def picture_context(repo: str = REPO, windows: bool = WINDOWS,
                    screen: tuple[int, int] | None = None) -> dict:
    saved = {}
    if windows:
        keys = {"LEONIDA_MENU_CONSOLE", "LEONIDA_ASPECT_RATIO", "LEONIDA_NATIVE_ULTRAWIDE"}
        try:
            with open(os.path.join(repo, "d3d12", "leonida-settings.txt"), encoding="utf-8-sig") as file:
                for line in file:
                    key, _, value = line.partition("=")
                    key = key.strip().upper()
                    if key in keys:
                        saved[key] = value.strip().lower()
        except (OSError, UnicodeError):
            pass
        screen = primary_display_size() or screen
    aspect = saved.get("LEONIDA_ASPECT_RATIO")
    if aspect not in ASPECT_RATIOS or not aspect:
        legacy = saved.get("LEONIDA_NATIVE_ULTRAWIDE")
        aspect = "16:9" if legacy == "" else LEGACY_ASPECT_RATIOS.get(legacy, "auto")
    return {"monitor_ultrawide": None if screen is None else monitor_is_ultrawide(screen),
            "saved_aspect_ratio": aspect,
            "default_series_x": windows and saved.get("LEONIDA_MENU_CONSOLE") != "series-s"}


def ultrawide_selected(settings: dict, picture: dict, windows: bool = WINDOWS) -> bool | None:
    """None means the automatic selection depends on a display we could not query."""
    aspect = settings["aspect_ratio"]
    if settings["series_s"]:
        return False
    if aspect in WIDE_ASPECTS:
        return True
    if not (settings["series_x"] or picture["default_series_x"]):
        return False
    aspect = aspect or picture["saved_aspect_ratio"]
    if aspect != "auto":
        return aspect in WIDE_ASPECTS
    if windows and settings["resolution"] == "2160" and not (settings["dlss"] and settings["dlss_mode"]):
        return False
    return picture["monitor_ultrawide"]


def switch_args(settings: dict, picture: dict | None = None) -> list[str]:
    """The PowerShell switches the options stand for (scripts/play-d3d12.ps1)."""
    args: list[str] = []
    if settings["series_s"]:
        args.append("-SeriesS")
    if not settings["dlss"]:
        args.append("-NoDlss")
    elif settings["dlss_mode"]:
        args += ["-Dlss", settings["dlss_mode"]]
    if settings["frame_gen"]:
        args += ["-FrameGen", str(settings["frame_gen"])]
    if settings.get("hardware_rt"):
        args.append("-HardwareRT")
    elif settings["ray_tracing"]:
        args.append("-RayTracing")
    if settings["smooth_motion"]:
        args.append("-SmoothMotion")
    if not settings["precompile"]:
        args.append("-NoPrecompile")
    elif not settings["precompile_all"]:
        args.append("-PrecompileUsed")
    if settings["series_x"] and not settings["series_s"]:
        args.append("-SeriesX")
    if settings["quality"]:
        args.append("-Quality")
    if settings["resolution"] and not (settings["dlss"] and settings["dlss_mode"]):
        args += ["-Resolution", settings["resolution"]]   # the script wants it left out with a DLSS mode
    if not settings["series_s"]:
        if settings["aspect_ratio"]:
            args += ["-AspectRatio", settings["aspect_ratio"]]
        if settings["hud_position"] and ultrawide_selected(settings, picture or picture_context(windows=True), True) is not False:
            args += ["-HudPosition", settings["hud_position"]]
    if settings["aspect"]:
        args += ["-Aspect", settings["aspect"]]
        if settings["present_scale"]:
            args += ["-PresentScale", settings["present_scale"]]
    if settings["adapter"]:
        args += ["-Adapter", settings["adapter"]]
    if settings["capture"]:
        args.append("-Capture")
    if settings["log"]:
        args.append("-Log")
    return args


def switch_values(args: list[str]) -> dict:
    """The switches of `args` (switch_args) by name, each with its value or True."""
    values: dict = {}
    for i, arg in enumerate(args):
        if arg.startswith("-") and arg[1:].isalpha():
            nxt = args[i + 1] if i + 1 < len(args) else None
            values[arg[1:]] = nxt if nxt is not None and not (nxt.startswith("-") and nxt[1:].isalpha()) else True
    return values


def chosen_switches(args: list[str], last: str) -> list[str]:
    """The switches whose value changed since the last PLAY (`last`: its switch_args as JSON), sorted: those were
    chosen now and win over the F1 menu's saved values (scripts/play-d3d12.ps1 -Chosen); the others the launcher
    passes at every start leave the menu's standing. None at the first PLAY, which has nothing to compare with."""
    try:
        before = json.loads(last) if last else None
    except json.JSONDecodeError:
        before = None
    if not isinstance(before, list):
        return []
    now, then = switch_values(args), switch_values([a for a in before if isinstance(a, str)])
    return sorted(k for k in now.keys() | then.keys() if now.get(k) != then.get(k))


def play_command(settings: dict, repo: str = REPO, windows: bool = WINDOWS,
                 picture: dict | None = None, *, chosen: list[str] | None = None) -> list[str]:
    """The command PLAY runs. Raises ValueError when the game folder is not set. With `chosen`, only those switches
    count as typed for the F1 menu (-Chosen; `none` for none)."""
    game = settings["game_dir"].strip()
    if not game:
        raise ValueError("Choose the game folder in Settings first.")
    if windows:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   os.path.join(repo, "scripts", "play-d3d12.ps1"), "-Game", game]
        if settings["data_dir"].strip():
            command += ["-Data", settings["data_dir"].strip()]
        if chosen is not None:
            command += ["-Chosen", ",".join(chosen) or "none"]
        if picture is None and settings["hud_position"]:
            picture = picture_context(repo, windows)
        return command + switch_args(settings, picture)
    command = ["sh", os.path.join(repo, "scripts", "play-linux.sh"), os.path.join(game, EXPECTED_EXE)]
    if not settings["series_s"] and (settings["series_x"] or settings["aspect_ratio"] in WIDE_ASPECTS):
        command.append("--series-x")
    if not settings["series_s"]:
        if settings["aspect_ratio"]:
            command += ["--aspect-ratio", settings["aspect_ratio"]]
        if settings["hud_position"] and ultrawide_selected(settings, picture or picture_context(repo, windows), False) is not False:
            command += ["--hud-position", settings["hud_position"]]
    return command


def tool_command(name: str, repo: str = REPO, windows: bool = WINDOWS) -> list[str]:
    """The command of a Tools button: `get_dlss` or `build`. Both are Windows scripts."""
    if not windows:
        raise ValueError("This tool is a Windows script; on Linux see docs/linux.md.")
    runtime = os.path.join(repo, "d3d12")
    if name == "get_dlss":
        return ["cmd", "/c", os.path.join(runtime, "Get-NVIDIA-DLSS.cmd")]
    if name == "build":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                os.path.join(runtime, "scripts", "build-nvidia.ps1")]
    raise ValueError(f"unknown tool {name}")


def state_for_line(state: str, line: str) -> str:
    """The state shown after a line of output (a heuristic over the scripts' own messages)."""
    text = line.strip()
    if "Building the layer" in text or text.startswith("Compiling "):
        return "Building the runtime"
    if "Precompiling" in text:
        return "Preparing shaders"
    if state == "Preparing shaders" and text and not line.startswith(" "):
        return "Running"
    if text.startswith("Series ") and "F1 in the game" in text:
        return "Running" if state != "Starting" else state
    return state


# ---------------------------------------------------------------- updates

def _git(repo: str, *args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, check=False, **kwargs)


def update_status(repo: str = REPO, git=_git, fetch: bool = True) -> dict:
    """Whether this copy can be updated and how far behind it is.

    `kind` is "zip" (no .git: downloaded as an archive), "nogit" (git is not installed), "noupstream" (the branch
    follows nothing), "error" (the fetch failed, `detail` says why), "behind" (`behind` new commits upstream) or
    "current". `git` runs `git -C repo <args>` and returns a CompletedProcess (replaced in the tests).
    """
    if not os.path.exists(os.path.join(repo, ".git")):
        return {"kind": "zip", "behind": 0}
    try:
        if git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}").returncode != 0:
            return {"kind": "noupstream", "behind": 0}
        if fetch:
            done = git(repo, "fetch", "--quiet")
            if done.returncode != 0:
                return {"kind": "error", "behind": 0, "detail": (done.stderr or done.stdout).strip()[:300]}
        count = git(repo, "rev-list", "--count", "HEAD..@{u}")
    except FileNotFoundError:
        return {"kind": "nogit", "behind": 0}
    except subprocess.TimeoutExpired:
        return {"kind": "error", "behind": 0, "detail": "git took too long"}
    if count.returncode != 0 or not count.stdout.strip().isdigit():
        return {"kind": "error", "behind": 0, "detail": (count.stderr or count.stdout).strip()[:300]}
    behind = int(count.stdout.strip())
    return {"kind": "behind" if behind else "current", "behind": behind}


def update_note(status: dict) -> str:
    """The line the launcher shows for an update status ("" when there is nothing to say)."""
    kind = status.get("kind")
    if kind == "behind":
        n = status["behind"]
        return f"Update available: {n} new commit{'s' if n != 1 else ''}: the Update button, or Tools > Update Leonida."
    if kind == "zip":
        return "This copy was downloaded as a zip: to update from the launcher, use a git clone (docs/launcher.md)."
    if kind == "nogit":
        return "Git is not installed: the launcher cannot check for updates."
    if kind == "error":
        return "Could not check for updates: " + (status.get("detail") or "git failed")
    return ""


def update_command(repo: str = REPO) -> list[str]:
    """The Update button's command: this file's own --update (git pull --ff-only, then a rebuild if d3d12/ moved),
    so its output streams into the launcher like the other tools."""
    return [sys.executable, "-I", os.path.abspath(__file__), "--update", repo]


def run_update(repo: str, git=_git, build=None, windows: bool = WINDOWS) -> int:
    """`--update`: fast-forward the clone to its upstream, then rebuild the runtime when d3d12/ changed. Prints what
    it does; returns the exit code. `build` runs the build (the tests replace it)."""
    status = update_status(repo, git)
    if status["kind"] not in ("behind", "current"):
        print(update_note(status) or f"Cannot update ({status['kind']}).", flush=True)
        return 1
    before = git(repo, "rev-parse", "HEAD").stdout.strip()
    if status["kind"] == "current":
        print("Already up to date.", flush=True)
        return 0
    print(f"Updating: {status['behind']} new commit(s) ...", flush=True)
    pulled = git(repo, "pull", "--ff-only", timeout=600)
    print((pulled.stdout + pulled.stderr).strip(), flush=True)
    if pulled.returncode != 0:
        print("The update stopped: git could not fast-forward (local changes or another branch?). "
              "Nothing was changed.", flush=True)
        return pulled.returncode
    after = git(repo, "rev-parse", "HEAD").stdout.strip()
    if git(repo, "diff", "--quiet", before, after, "--", "d3d12").returncode == 0:
        print("Updated. The runtime did not change: no rebuild needed.", flush=True)
        return 0
    if not windows:
        print("Updated. d3d12/ changed: rebuild the runtime (docs/linux.md).", flush=True)
        return 0
    print("Updated. d3d12/ changed: rebuilding the runtime (a few minutes) ...", flush=True)
    if build is None:
        build = lambda: subprocess.call(tool_command("build", repo))
    return build()


# ---------------------------------------------------------------- folders

def local_data_dir() -> str:
    if WINDOWS:
        return os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")


def logs_dir() -> str:
    return os.path.join(local_data_dir(), "Leonida", "logs")


def captures_dir() -> str:
    return os.path.join(local_data_dir(), "Leonida", "captures")


def screenshot_dirs(repo: str = REPO) -> list[str]:
    """Where the runtime saves pictures: the F4 menu's screenshots (next to the exe) and F9 captures."""
    return [os.path.join(repo, "d3d12", "target", "diag", "screenshots"), captures_dir()]


def newest_picture(folders: list[str], limit: int = 2000) -> str | None:
    """The newest PNG under `folders` (read at run time; nothing is copied anywhere)."""
    best, best_time, seen = None, -1.0, 0
    for folder in folders:
        for root, _dirs, files in os.walk(folder):
            for name in files:
                if not name.lower().endswith(".png"):
                    continue
                seen += 1
                if seen > limit:
                    return best
                path = os.path.join(root, name)
                try:
                    stamp = os.path.getmtime(path)
                except OSError:
                    continue
                if stamp > best_time:
                    best, best_time = path, stamp
    return best


# ---------------------------------------------------------------- mods

def _mods_module():
    """tools/leonida_mods.py, loaded by path (`python -I` leaves this folder off sys.path)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leonida_mods.py")
    spec = importlib.util.spec_from_file_location("leonida_mods", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("leonida_mods", module)
    spec.loader.exec_module(module)
    return module


def list_mods(mods_dir: str) -> tuple[list[dict], list[str]]:
    """Every mods/*/mod.json as {folder, name, enabled, swaps, path}, and the errors of the ones that did not parse."""
    mods_module = _mods_module()
    mods, errors = mods_module.load_mods(mods_dir)
    rows = [{"folder": m.folder, "name": m.name, "enabled": m.enabled, "swaps": len(m.swaps),
             "path": os.path.join(mods_dir, m.folder, mods_module.MANIFEST)} for m in mods]
    return rows, errors


def set_mod_enabled(manifest_path: str, enabled: bool) -> None:
    """Writes `enabled` into the manifest the way the mod manager does (mods.ModsError on failure)."""
    _mods_module().set_enabled_in_manifest(manifest_path, enabled)


# ---------------------------------------------------------------- saves

def _saves_module():
    """tools/leonida_saves.py, loaded by path like the mod manager."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leonida_saves.py")
    spec = importlib.util.spec_from_file_location("leonida_saves", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("leonida_saves", module)
    spec.loader.exec_module(module)
    return module


def data_root(settings: dict) -> str:
    """The data folder in use: the setting, else the default of scripts/play-d3d12.ps1 (<local>/Leonida/d3d12)."""
    return settings.get("data_dir", "").strip() or os.path.join(local_data_dir(), "Leonida", "d3d12")


def game_running(windows: bool = WINDOWS) -> bool:
    """Whether a runtime process (leonida.exe or its Smooth Motion copy) is running, started here or not."""
    try:
        if windows:
            out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                                 creationflags=subprocess.CREATE_NO_WINDOW, check=False).stdout.lower()
            return '"leonida.exe"' in out or '"leonida_sm.exe"' in out
        return subprocess.run(["pgrep", "-f", "leonida(_sm)?[.]exe"], capture_output=True, check=False).returncode == 0
    except OSError:
        return False


# ---------------------------------------------------------------- processes

def stop_tree(process: subprocess.Popen) -> None:
    """Ends the process and everything it started."""
    if process.poll() is not None:
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except OSError:
            process.terminate()


def spawn(command: list[str], cwd: str) -> subprocess.Popen:
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, **kwargs)


def open_folder(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    if WINDOWS:
        os.startfile(path)  # noqa: S606 (a folder the user asked to see)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ---------------------------------------------------------------- the window

BG = "#0e1116"
PANEL = "#151a22"
NAV = "#0a0d12"
LINE = "#232b36"
TEXT = "#e6e9ee"
MUTED = "#8a94a3"
ACCENT = "#22c3b0"
ACCENT_DARK = "#159a8b"
DANGER = "#d9534f"

ABOUT = """Leonida is a compatibility runtime that runs your own copy of the Xbox Series build of GTA VI on a PC: a \
loader that maps the game's executable and a Direct3D 12 layer that draws its frames on your graphics card. It is an \
unofficial, independent project. It is not made, endorsed or supported by the game's publisher, and it contains none of \
the game: you build it from a copy you own, and nothing goes online.

Built on the work of others (full credits in d3d12/README.md):
  - VIctory by Marvisak and its contributors: the loader, the runtime services, the Direct3D 12 back end, the shader \
recompiler
  - avatarmanz/VIctory-7900XTX, the fork this one started from
  - fxceless/victory-fork, DexNom/VIctory, Belobug/VIctory-Belobug-AMD, FQY55kai/ZJOU-VICTORY, myokex/victory-amd, \
and the people named in d3d12/README.md
  - NVIDIA's DLSS and Streamline, which you fetch yourself under NVIDIA's own licences

Licence: GPL-3.0-or-later (the LICENSE file in the repository). The launcher is part of it."""


def run_gui() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError:
        print("Tkinter is not installed; on Windows install Python from python.org with Tcl/Tk, "
              "on Linux the python3-tk package.", file=sys.stderr)
        return 1

    class Launcher:
        PAGES = ("Play", "Settings", "Mods", "Saves", "Tools", "About")
        PICTURE_CHOICES = {
            "resolution": {value: value or "default" for value in RESOLUTIONS},
            "aspect_ratio": ASPECT_RATIOS,
            "hud_position": HUD_POSITIONS,
        }

        def __init__(self, root):
            self.root = root
            self.settings = load_settings()
            self.process: subprocess.Popen | None = None
            self.what = ""
            self.lines: queue.Queue = queue.Queue()
            self.state = "Ready"
            self.hero_image = None
            self.vars: dict = {}
            self.current = ""
            self.nav_buttons: dict = {}
            root.title("Leonida Launcher")
            root.configure(bg=BG)
            root.geometry("1100x700")
            root.minsize(900, 600)
            root.protocol("WM_DELETE_WINDOW", self.close)
            self.style()
            root.columnconfigure(1, weight=1)
            root.rowconfigure(0, weight=1)
            self.build_nav()
            self.content = tk.Frame(root, bg=BG)
            self.content.grid(row=0, column=1, sticky="nsew")
            self.content.columnconfigure(0, weight=1)
            self.content.rowconfigure(0, weight=1)
            self.pages = {name: tk.Frame(self.content, bg=BG) for name in self.PAGES}
            for page in self.pages.values():
                page.grid(row=0, column=0, sticky="nsew")
            self.build_play()
            self.build_settings()
            self.build_mods()
            self.build_saves()
            self.build_tools()
            self.build_about()
            self.show("Play")
            self.pump()
            if self.settings["check_updates"]:
                self.check_updates()

        # ---- look
        def style(self):
            s = ttk.Style(self.root)
            try:
                s.theme_use("clam")
            except tk.TclError:
                pass
            s.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL, bordercolor=LINE,
                        lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL, font=("Segoe UI", 10))
            s.configure("TFrame", background=BG)
            s.configure("TLabel", background=BG, foreground=TEXT)
            s.configure("Muted.TLabel", foreground=MUTED)
            s.configure("TCheckbutton", background=BG, foreground=TEXT)
            s.map("TCheckbutton", background=[("active", BG)], foreground=[("disabled", MUTED)])
            s.configure("TButton", background=PANEL, foreground=TEXT, padding=(14, 7), borderwidth=1)
            s.map("TButton", background=[("active", LINE), ("disabled", NAV)], foreground=[("disabled", MUTED)])
            s.configure("TEntry", insertcolor=TEXT, padding=5)
            s.configure("TCombobox", arrowcolor=TEXT, padding=4)
            s.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)])
            s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=28,
                        borderwidth=0)
            s.configure("Treeview.Heading", background=NAV, foreground=MUTED, relief="flat")
            s.map("Treeview", background=[("selected", ACCENT_DARK)])
            s.configure("Play.TButton", background=ACCENT, foreground="#04201c", font=("Segoe UI", 18, "bold"),
                        padding=(52, 14))
            s.map("Play.TButton", background=[("active", "#3ad8c5"), ("disabled", LINE)],
                  foreground=[("disabled", MUTED)])
            s.configure("Stop.TButton", background=DANGER, foreground="white", font=("Segoe UI", 12, "bold"),
                        padding=(24, 10))
            s.map("Stop.TButton", background=[("active", "#e2706c")])

        def build_nav(self):
            nav = tk.Frame(self.root, bg=NAV, width=190)
            nav.grid(row=0, column=0, sticky="ns")
            nav.grid_propagate(False)
            tk.Label(nav, text="LEONIDA", bg=NAV, fg=ACCENT, font=("Segoe UI", 17, "bold"),
                     anchor="w").pack(fill="x", padx=22, pady=(26, 0))
            tk.Label(nav, text="Launcher", bg=NAV, fg=MUTED, font=("Segoe UI", 10),
                     anchor="w").pack(fill="x", padx=22, pady=(0, 24))
            for name in self.PAGES:
                label = tk.Label(nav, text=name, bg=NAV, fg=MUTED, font=("Segoe UI", 12), anchor="w",
                                 padx=22, pady=11, cursor="hand2")
                label.pack(fill="x")
                label.bind("<Button-1>", lambda _e, n=name: self.show(n))
                label.bind("<Enter>", lambda _e, n=name: self.nav_hover(n, True))
                label.bind("<Leave>", lambda _e, n=name: self.nav_hover(n, False))
                self.nav_buttons[name] = label
            tk.Label(nav, text="Unofficial. Runs your own copy.", bg=NAV, fg=MUTED, font=("Segoe UI", 8),
                     anchor="w", wraplength=160, justify="left").pack(side="bottom", fill="x", padx=22, pady=16)

        def nav_hover(self, name, inside):
            if name != self.current:
                self.nav_buttons[name].configure(bg=PANEL if inside else NAV)

        def show(self, name):
            self.current = name
            self.pages[name].tkraise()
            for key, label in self.nav_buttons.items():
                label.configure(bg=PANEL if key == name else NAV, fg=TEXT if key == name else MUTED)
            if name == "Mods":
                self.refresh_mods()
            if name == "Saves":
                self.refresh_saves()
            if name == "Play":
                self.refresh_hero()
            if name == "Settings":
                self.update_picture_choices()

        # ---- Play
        def build_play(self):
            page = self.pages["Play"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(1, weight=1)
            self.hero = tk.Canvas(page, height=300, bg=NAV, highlightthickness=0)
            self.hero.grid(row=0, column=0, sticky="ew")
            self.hero.bind("<Configure>", lambda _e: self.draw_hero())
            self.play_button = ttk.Button(page, text="PLAY", style="Play.TButton", command=self.play)
            self.stop_button = ttk.Button(page, text="Stop", style="Stop.TButton", command=self.stop)
            self.hero_window = self.hero.create_window(40, 250, window=self.play_button, anchor="sw")
            # Beside PLAY, only when the clone is behind its upstream: how many new commits, and the Update button.
            self.update_box = tk.Frame(self.hero, bg=NAV, highlightthickness=1, highlightbackground=ACCENT)
            self.update_title = tk.StringVar()
            tk.Label(self.update_box, textvariable=self.update_title, bg=NAV, fg=ACCENT,
                     font=("Segoe UI", 12, "bold"), anchor="w").pack(side="left", padx=(14, 10), pady=10)
            ttk.Button(self.update_box, text="Update", command=self.update).pack(side="left", padx=(0, 10), pady=8)
            self.update_item = self.hero.create_window(330, 236, window=self.update_box, anchor="sw",
                                                       state="hidden")
            self.status_var = tk.StringVar(value="Ready")
            bar = tk.Frame(page, bg=PANEL)
            bar.grid(row=2, column=0, sticky="ew")
            tk.Label(bar, textvariable=self.status_var, bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold"),
                     anchor="w").pack(side="left", padx=18, pady=9)
            self.hint_var = tk.StringVar()
            tk.Label(bar, textvariable=self.hint_var, bg=PANEL, fg=MUTED, anchor="e").pack(side="right", padx=18)
            # What the update check found when there is no update to offer (update_note: a zip copy, no git, a
            # failed check), in the bar; an update itself is shown beside PLAY.
            self.update_var = tk.StringVar()
            tk.Label(bar, textvariable=self.update_var, bg=PANEL, fg=MUTED, anchor="w",
                     wraplength=520, justify="left").pack(side="left", padx=(0, 8))
            box = tk.Frame(page, bg=BG)
            box.grid(row=1, column=0, sticky="nsew", padx=24, pady=(16, 12))
            box.columnconfigure(0, weight=1)
            box.rowconfigure(1, weight=1)
            ttk.Label(box, text="Output", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
            self.log = tk.Text(box, bg=NAV, fg=TEXT, insertbackground=TEXT, relief="flat", wrap="word",
                               font=("Consolas" if WINDOWS else "monospace", 9), state="disabled", height=8,
                               highlightthickness=1, highlightbackground=LINE)
            scroll = ttk.Scrollbar(box, orient="vertical", command=self.log.yview)
            self.log.configure(yscrollcommand=scroll.set)
            self.log.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
            scroll.grid(row=1, column=1, sticky="ns", pady=(4, 0))
            self.refresh_hint()

        def refresh_hero(self):
            self.hero_image = None
            path = newest_picture(screenshot_dirs())
            if path:
                try:
                    image = tk.PhotoImage(file=path)
                    factor = max(1, image.width() // max(1, self.hero.winfo_width() or 1100))
                    self.hero_image = image.subsample(factor, factor) if factor > 1 else image
                except tk.TclError:
                    self.hero_image = None
            self.draw_hero()

        def draw_hero(self):
            canvas = self.hero
            canvas.delete("art")
            width = max(canvas.winfo_width(), 200)
            height = int(canvas["height"])
            if self.hero_image is not None:
                canvas.create_image(width // 2, height // 2, image=self.hero_image, tags="art")
                canvas.create_rectangle(0, 0, width, height, fill=NAV, stipple="gray50", outline="", tags="art")
            else:
                top, bottom = (0x0a, 0x2a, 0x33), (0x0e, 0x11, 0x16)
                for y in range(0, height, 3):
                    t = y / height
                    colour = "#%02x%02x%02x" % tuple(int(a + (b - a) * t) for a, b in zip(top, bottom))
                    canvas.create_rectangle(0, y, width, y + 3, fill=colour, outline="", tags="art")
            canvas.create_text(40, 56, text="GTA VI", fill=TEXT, anchor="w", font=("Segoe UI", 44, "bold"),
                               tags="art")
            canvas.create_text(42, 112, text="on Leonida, an unofficial compatibility runtime", fill=MUTED,
                               anchor="w", font=("Segoe UI", 12), tags="art")
            canvas.tag_lower("art")

        def refresh_hint(self):
            if self.process is not None:
                self.hint_var.set("")
            elif not game_exe_present(self.settings["game_dir"]):
                self.hint_var.set("Choose your game folder in Settings")
            else:
                self.hint_var.set(self.settings["game_dir"])

        def append(self, text):
            self.log.configure(state="normal")
            self.log.insert("end", text)
            self.log.see("end")
            self.log.configure(state="disabled")

        def set_state(self, state):
            self.state = state
            self.status_var.set(state)

        def play(self):
            if self.process is not None:
                return
            self.collect_settings()
            if not game_exe_present(self.settings["game_dir"]):
                messagebox.showwarning("Game folder", f"{EXPECTED_EXE} is not in the game folder.\n"
                                       "Choose the folder of your own copy in Settings.")
                self.show("Settings")
                return
            settings = self.settings
            if not settings["series_x"]:
                settings = dict(settings, aspect_ratio="", hud_position="")
            picture = picture_context() if settings["hud_position"] else None
            args = switch_args(settings, picture)
            chosen = chosen_switches(args, self.settings["last_switches"])
            try:
                command = play_command(settings, picture=picture, chosen=chosen)
            except ValueError as exc:
                messagebox.showwarning("Play", str(exc))
                return
            self.run(command, "the game", "Starting")
            # A failed spawn leaves the options pending for the next PLAY.
            if self.process is not None:
                self.settings["last_switches"] = json.dumps(args)
                try:
                    save_settings(self.settings)
                except OSError:
                    pass

        def run(self, command, what, state):
            if self.process is not None:
                messagebox.showinfo("Leonida", "Something is already running. Stop it first.")
                return
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.configure(state="disabled")
            self.append("> " + " ".join(f'"{c}"' if " " in c else c for c in command) + "\n")
            try:
                self.process = spawn(command, REPO)
            except OSError as exc:
                self.append(f"Could not start: {exc}\n")
                self.set_state("Could not start")
                return
            self.what = what
            self.set_state(state)
            self.play_button.state(["disabled"])
            self.hero.itemconfigure(self.hero_window, window=self.stop_button)
            self.hint_var.set("")
            process = self.process
            threading.Thread(target=self.read_output, args=(process,), daemon=True).start()

        def read_output(self, process):
            for raw in iter(process.stdout.readline, b""):
                self.lines.put(("line", process, raw.decode("utf-8", errors="replace")))
            code = process.wait()
            self.lines.put(("exit", process, code))

        def pump(self):
            try:
                while True:
                    kind, process, value = self.lines.get_nowait()
                    if kind == "update":
                        self.show_update(value)
                        continue
                    if process is not self.process:
                        continue
                    if kind == "line":
                        self.append(value)
                        if self.what == "the game":
                            self.set_state(state_for_line(self.state, value))
                    else:
                        self.append(f"\nExited with code {value}.\n")
                        self.set_state(f"Exited with code {value}")
                        if self.what == "the update":
                            self.check_updates(fetch=False)
                        self.process = None
                        self.play_button.state(["!disabled"])
                        self.hero.itemconfigure(self.hero_window, window=self.play_button)
                        self.refresh_hint()
                        self.refresh_hero()
            except queue.Empty:
                pass
            self.root.after(100, self.pump)

        # ---- updates
        def check_updates(self, fetch=True):
            def work():
                try:
                    status = update_status(REPO, fetch=fetch)
                except Exception as exc:   # a broken git must not take the launcher down
                    status = {"kind": "error", "behind": 0, "detail": str(exc)[:300]}
                self.lines.put(("update", None, status))
            threading.Thread(target=work, daemon=True).start()

        def show_update(self, status):
            behind = status.get("kind") == "behind"
            if behind:
                n = status["behind"]
                self.update_title.set(f"Update available: {n} new commit{'s' if n != 1 else ''}")
            self.hero.itemconfigure(self.update_item, state="normal" if behind else "hidden")
            self.update_var.set("" if behind else update_note(status))

        def update(self):
            if not messagebox.askokcancel("Update Leonida", "This runs git pull in the launcher's folder, then "
                                          "rebuilds the runtime if it changed (a few minutes).\n\nContinue?"):
                return
            self.show("Play")
            self.run(update_command(), "the update", "Updating")

        def stop(self):
            if self.process is None:
                return
            if messagebox.askyesno("Stop", f"Stop {self.what}? Everything it started is ended."):
                stop_tree(self.process)
                self.append("\nStopping ...\n")

        def close(self):
            if self.process is not None:
                if not messagebox.askyesno("Leonida", f"{self.what.capitalize()} is still running. "
                                           "Stop it and close the launcher?"):
                    return
                stop_tree(self.process)
            self.collect_settings()
            self.root.destroy()

        # ---- Settings
        def folder_row(self, parent, row, title, key, note):
            ttk.Label(parent, text=title).grid(row=row, column=0, sticky="w", pady=(10, 0))
            var = tk.StringVar(value=self.settings[key])
            self.vars[key] = var
            ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=8, pady=(10, 0))
            ttk.Button(parent, text="Browse ...",
                       command=lambda: self.browse(var)).grid(row=row, column=2, pady=(10, 0))
            ttk.Label(parent, text=note, style="Muted.TLabel", wraplength=640).grid(
                row=row + 1, column=1, sticky="w", padx=8)

        def build_settings(self):
            page = self.pages["Settings"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            page_padding, options_padding = 28, 12
            canvas = tk.Canvas(page, bg=BG, highlightthickness=0, borderwidth=0)
            scroll = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
            canvas.configure(yscrollcommand=scroll.set)
            canvas.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            inner = ttk.Frame(canvas, padding=(page_padding, 22))
            body = canvas.create_window(0, 0, window=inner, anchor="nw")
            inner.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox(body)))
            inner.columnconfigure(1, weight=1)
            ttk.Label(inner, text="Settings", font=("Segoe UI", 20, "bold")).grid(row=0, column=0, columnspan=3,
                                                                                    sticky="w")
            self.folder_row(inner, 1, "Game folder", "game_dir",
                            f"The folder of your own copy, the one with {EXPECTED_EXE}.")
            self.game_check = tk.StringVar()
            ttk.Label(inner, textvariable=self.game_check).grid(row=3, column=1, sticky="w", padx=8)
            self.vars["game_dir"].trace_add("write", lambda *_: self.check_game())
            self.folder_row(inner, 4, "Data folder", "data_dir",
                            "Shader caches and saves. Empty: the default (%LOCALAPPDATA%\\Leonida\\d3d12).")
            self.folder_row(inner, 6, "Mods folder", "mods_dir", "Empty: the mods folder of this repository.")
            options = ttk.LabelFrame(inner, text="Options (the switches of scripts\\play-d3d12.ps1)",
                                     padding=options_padding)
            options.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(20, 0))
            options.columnconfigure(0, weight=1)
            options.columnconfigure(1, weight=1)
            checks = (("dlss", "DLSS (off = -NoDlss: the picture is stretched)"),
                      ("ray_tracing", "Ray tracing (-RayTracing, slower)"),
                      ("hardware_rt", "Hardware ray tracing (-HardwareRT, a trial)"),
                      ("smooth_motion", "Smooth Motion (-SmoothMotion, RTX 40 and 50)"),
                      ("precompile", "Prepare shaders before starting (off = -NoPrecompile)"),
                      ("series_x", "Series X profile (-SeriesX, much slower)"),
                      ("quality", "Quality (-Quality, slower)"),
                      ("capture", "Capture: F9 saves a frame (-Capture)"),
                      ("log", "Log to a file (-Log)"),
                      ("precompile_all", "Precompile every pipeline (-PrecompileAll, with Prepare shaders; very long the first time)"),
                      ("check_updates", "Check for updates at start (git fetch)"))
            for index, (key, text) in enumerate(checks):
                var = tk.BooleanVar(value=self.settings[key])
                self.vars[key] = var
                ttk.Checkbutton(options, text=text, variable=var).grid(row=index // 2, column=index % 2,
                                                                       sticky="w", pady=3)
            # Selecting a full warm-up enables shader preparation. Disabling preparation clears both boxes.
            def precompile_all_ticked(*_):
                if self.vars["precompile_all"].get():
                    self.vars["precompile"].set(True)
                    messagebox.showinfo("Precompile every pipeline", NVIDIA_CACHE_NOTE)

            self.vars["precompile_all"].trace_add("write", precompile_all_ticked)
            self.vars["precompile"].trace_add(
                "write", lambda *_: self.vars["precompile"].get() or self.vars["precompile_all"].set(False))

            def picture_choice(row, key, label):
                values = self.PICTURE_CHOICES[key]
                name = ttk.Label(options, text=label)
                name.grid(row=row, column=0, sticky="w", pady=(8, 0))
                var = tk.StringVar(value=values[self.settings[key]])
                self.vars[key] = var
                box = ttk.Combobox(options, textvariable=var, state="readonly", width=16,
                                   values=list(values.values()))
                box.grid(row=row, column=1, sticky="w", pady=(8, 0))
                return name, box

            picture_row = (len(checks) + 1) // 2
            picture_choice(picture_row, "resolution", "Resolution (-Resolution)")
            self.aspect_controls = picture_choice(picture_row + 1, "aspect_ratio", "Aspect ratio (-AspectRatio)")
            self.hud_controls = picture_choice(picture_row + 2, "hud_position", "Ultrawide HUD correction (-HudPosition)")
            for key in ("aspect_ratio", "resolution", "series_x", "dlss"):
                self.vars[key].trace_add("write", self.update_picture_choices)
            self.update_picture_choices()
            preparation_note = ttk.Label(options, text="Precompile every pipeline needs Prepare shaders before "
                                          "starting ticked too: without it nothing is precompiled.",
                                          style="Muted.TLabel")
            preparation_note.grid(row=picture_row + 3, column=0, columnspan=2, sticky="w", pady=(10, 0))
            cache_note = tk.Label(options, text=NVIDIA_CACHE_NOTE, bg=BG, fg=ACCENT,
                                  font=("Segoe UI", 10, "bold"), anchor="w", justify="left")
            cache_note.grid(row=picture_row + 4, column=0, columnspan=2, sticky="w", pady=(6, 0))

            def fit_settings(event):
                canvas.itemconfigure(body, width=event.width)
                note_width = max(1, event.width - 2 * (page_padding + options_padding) - 4)
                preparation_note.configure(wraplength=note_width)
                cache_note.configure(wraplength=note_width)

            canvas.bind("<Configure>", fit_settings)
            if not WINDOWS:
                ttk.Label(inner, text="On Linux the launcher starts scripts/play-linux.sh, which takes the "
                          "game folder, Series X profile and ultrawide settings.",
                          style="Muted.TLabel", wraplength=720).grid(row=9, column=0, columnspan=3, sticky="w",
                                                                     pady=(10, 0))
            buttons = ttk.Frame(page, padding=(page_padding, 8, page_padding, 16))
            buttons.grid(row=1, column=0, columnspan=2, sticky="ew")
            ttk.Button(buttons, text="Save", command=self.save).pack(side="left")
            self.saved_var = tk.StringVar()
            ttk.Label(buttons, textvariable=self.saved_var, style="Muted.TLabel").pack(side="left", padx=12)

            window_system = canvas.tk.call("tk", "windowingsystem")
            wheel_step = 1 if window_system == "aqua" else 120

            def scroll_settings(event):
                if event.num in (4, 5):
                    units = -1 if event.num == 4 else 1
                elif event.delta:
                    steps = max(1, abs(event.delta) // wheel_step)
                    units = -steps if event.delta > 0 else steps
                else:
                    return "break"
                canvas.yview_scroll(units, "units")
                return "break"

            wheel_tag = f"SettingsWheel{canvas}"
            canvas.bind_class(wheel_tag, "<MouseWheel>", scroll_settings)
            if window_system == "x11":
                canvas.bind_class(wheel_tag, "<Button-4>", scroll_settings)
                canvas.bind_class(wheel_tag, "<Button-5>", scroll_settings)

            def bind_settings_wheel(widget):
                # Handle the wheel before a dropdown can change its selection.
                widget.bindtags((wheel_tag, *widget.bindtags()))
                for child in widget.winfo_children():
                    bind_settings_wheel(child)

            bind_settings_wheel(canvas)
            bind_settings_wheel(buttons)
            self.check_game()

        def browse(self, var):
            chosen = filedialog.askdirectory(initialdir=var.get() or os.path.expanduser("~"))
            if chosen:
                var.set(os.path.normpath(chosen))

        def check_game(self):
            folder = self.vars["game_dir"].get().strip()
            if not folder:
                self.game_check.set("")
            elif game_exe_present(folder):
                self.game_check.set(f"Found {EXPECTED_EXE}.")
            else:
                self.game_check.set(f"{EXPECTED_EXE} is not in this folder.")

        def update_picture_choices(self, *_):
            series_x = self.vars["series_x"].get()
            wide = False
            if series_x:
                settings = dict(self.settings, series_x=True, series_s=False,
                                aspect_ratio=self.setting_value("aspect_ratio"),
                                resolution=self.setting_value("resolution"), dlss=self.vars["dlss"].get())
                screen = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
                wide = ultrawide_selected(settings, picture_context(screen=screen))
            for controls, visible in ((self.aspect_controls, series_x), (self.hud_controls, wide)):
                for control in controls:
                    if visible:
                        control.grid()
                    else:
                        control.grid_remove()

        def setting_value(self, key):
            value = self.vars[key].get()
            if key in self.PICTURE_CHOICES:
                return next((option for option, label in self.PICTURE_CHOICES[key].items() if label == value), "")
            return value.strip() if isinstance(value, str) else value

        def collect_settings(self):
            self.settings.update({key: self.setting_value(key) for key in self.vars})
            if self.settings["series_x"]:
                self.settings["series_s"] = False
            self.settings = normalise(self.settings)

        def save(self):
            self.collect_settings()
            try:
                save_settings(self.settings)
                self.saved_var.set("Saved to " + config_path())
            except OSError as exc:
                self.saved_var.set(f"Could not save: {exc}")
            self.refresh_hint()

        # ---- Mods
        def build_mods(self):
            page = self.pages["Mods"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = ttk.Frame(page, padding=(28, 22))
            inner.grid(row=0, column=0, sticky="nsew")
            inner.columnconfigure(0, weight=1)
            inner.rowconfigure(2, weight=1)
            ttk.Label(inner, text="Mods", font=("Segoe UI", 20, "bold")).grid(row=0, column=0, sticky="w")
            self.mods_note = tk.StringVar()
            ttk.Label(inner, textvariable=self.mods_note, style="Muted.TLabel").grid(row=1, column=0, sticky="w",
                                                                                      pady=(2, 10))
            self.tree = ttk.Treeview(inner, columns=("on", "folder", "name", "swaps"), show="headings",
                                     selectmode="browse")
            for column, title, width in (("on", "Enabled", 80), ("folder", "Folder", 200), ("name", "Name", 300),
                                         ("swaps", "Swaps", 70)):
                self.tree.heading(column, text=title)
                self.tree.column(column, width=width, anchor="w")
            self.tree.grid(row=2, column=0, sticky="nsew")
            self.tree.bind("<Double-1>", lambda _e: self.toggle_mod())
            row = ttk.Frame(inner)
            row.grid(row=3, column=0, sticky="w", pady=(12, 0))
            ttk.Button(row, text="Enable / disable", command=self.toggle_mod).pack(side="left")
            ttk.Button(row, text="Refresh", command=self.refresh_mods).pack(side="left", padx=8)
            ttk.Button(row, text="Open the mod manager", command=self.open_mod_manager).pack(side="left")
            self.mod_paths: dict = {}

        def refresh_mods(self):
            mods_dir = mods_dir_of(self.settings)
            self.tree.delete(*self.tree.get_children())
            self.mod_paths.clear()
            try:
                rows, errors = list_mods(mods_dir)
            except Exception as exc:  # a broken folder is shown, not raised
                rows, errors = [], [str(exc)]
            for index, mod in enumerate(rows):
                self.tree.insert("", "end", iid=str(index), values=("yes" if mod["enabled"] else "no",
                                 mod["folder"], mod["name"], mod["swaps"]))
                self.mod_paths[str(index)] = (mod["path"], mod["enabled"])
            note = f"{len(rows)} mod(s) in {mods_dir}"
            self.mods_note.set(note + (f"; {len(errors)} could not be read: " + errors[0] if errors else ""))

        def toggle_mod(self):
            selected = self.tree.selection()
            if not selected:
                return
            path, enabled = self.mod_paths[selected[0]]
            try:
                set_mod_enabled(path, not enabled)
            except Exception as exc:
                messagebox.showerror("Mods", str(exc))
            self.refresh_mods()

        def open_mod_manager(self):
            command = [sys.executable, "-I", os.path.join(REPO, "tools", "leonida_mods.py"),
                       "--dir", mods_dir_of(self.settings), "gui"]
            try:
                subprocess.Popen(command, cwd=REPO)
            except OSError as exc:
                messagebox.showerror("Mods", f"Could not open the mod manager: {exc}")

        # ---- Saves
        def build_saves(self):
            self.saves = _saves_module()
            page = self.pages["Saves"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = ttk.Frame(page, padding=(28, 22))
            inner.grid(row=0, column=0, sticky="nsew")
            inner.columnconfigure(0, weight=1)
            inner.rowconfigure(2, weight=1)
            ttk.Label(inner, text="Saves", font=("Segoe UI", 20, "bold")).grid(row=0, column=0, sticky="w")
            self.saves_note = tk.StringVar()
            ttk.Label(inner, textvariable=self.saves_note, style="Muted.TLabel", wraplength=800).grid(
                row=1, column=0, sticky="w", pady=(2, 10))
            self.stree = ttk.Treeview(inner, columns=("size", "modified", "version"), selectmode="browse")
            self.stree.heading("#0", text="Container / blob")
            self.stree.column("#0", width=330)
            for column, title, width in (("size", "Size", 90), ("modified", "Modified", 160),
                                         ("version", "Version", 70)):
                self.stree.heading(column, text=title)
                self.stree.column(column, width=width, anchor="w")
            self.stree.grid(row=2, column=0, sticky="nsew")
            self.stree.bind("<<TreeviewSelect>>", lambda _e: self.describe_selection())
            self.save_info = tk.StringVar()
            ttk.Label(inner, textvariable=self.save_info, style="Muted.TLabel", wraplength=800).grid(
                row=3, column=0, sticky="w", pady=(8, 0))
            rows = ((("Back up all", self.save_backup_all), ("Back up selected", self.save_backup_one),
                     ("Restore ...", self.save_restore), ("Duplicate ...", self.save_duplicate),
                     ("Delete", self.save_delete)),
                    (("Export blob ...", self.save_export), ("Import blob ...", self.save_import),
                     ("View bytes", self.save_view), ("Backups folder", self.save_open_backups),
                     ("Refresh", self.refresh_saves)))
            for number, buttons in enumerate(rows):
                row = ttk.Frame(inner)
                row.grid(row=4 + number, column=0, sticky="w", pady=(10 if number == 0 else 6, 0))
                for text, command in buttons:
                    ttk.Button(row, text=text, command=command).pack(side="left", padx=(0, 6))
            self.save_items: dict = {}

        def saves_paths(self):
            data = data_root(self.settings)
            return data, self.saves.saves_root(data), self.saves.backups_dir(data)

        def refresh_saves(self):
            _data, root, _backups = self.saves_paths()
            self.stree.delete(*self.stree.get_children())
            self.save_items.clear()
            containers = self.saves.scan(root)
            for index, c in enumerate(containers):
                iid = f"c{index}"
                self.save_items[iid] = (c, None)
                self.stree.insert("", "end", iid=iid, open=True, text=c.name or c.folder,
                                  values=(self.fmt_size(c.size), self.fmt_time(c.modified),
                                          f"v{c.version}" if c.version else c.problem))
                for blob in c.blobs:
                    bid = f"{iid}b{blob.index}"
                    self.save_items[bid] = (c, blob)
                    self.stree.insert(iid, "end", iid=bid, text=blob.name,
                                      values=(self.fmt_size(blob.size), self.fmt_time(blob.modified),
                                              f"v{c.version}"))
            self.saves_note.set(f"{len(containers)} container(s) in {root}" if containers else
                                f"No saves found in {root}. They appear after the game has saved once.")
            self.save_info.set("")

        @staticmethod
        def fmt_size(n):
            return f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"

        @staticmethod
        def fmt_time(t):
            return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else ""

        def selected(self, want_blob=False):
            chosen = self.stree.selection()
            if not chosen:
                messagebox.showinfo("Saves", "Select a container or a blob first.")
                return None
            container, blob = self.save_items[chosen[0]]
            if want_blob and blob is None:
                messagebox.showinfo("Saves", "Select a blob (a row under a container).")
                return None
            return container, blob

        def describe_selection(self):
            chosen = self.stree.selection()
            if not chosen or chosen[0] not in self.save_items:
                return
            container, blob = self.save_items[chosen[0]]
            if blob is None:
                self.save_info.set(f"{container.name}: {len(container.blobs)} blob(s), newest version "
                                   f"v{container.version}, folder {container.folder}")
                return
            try:
                with open(blob.path, "rb") as f:
                    self.save_info.set(self.saves.explain(self.saves.describe(f.read())))
            except OSError as exc:
                self.save_info.set(str(exc))

        def guarded(self, action):
            """Runs a save action unless the game (or anything started here) is running."""
            if self.process is not None or game_running():
                messagebox.showwarning("Saves", "The game is running. Close it before changing saves.")
                return
            try:
                action()
            except (self.saves.SaveError, OSError) as exc:
                messagebox.showerror("Saves", str(exc))
            self.refresh_saves()

        def save_backup_all(self):
            def go():
                _d, root, backups = self.saves_paths()
                messagebox.showinfo("Saves", "Backed up to " + self.saves.backup(root, backups))
            self.guarded(go)

        def save_backup_one(self):
            def go():
                got = self.selected()
                if got:
                    _d, root, backups = self.saves_paths()
                    messagebox.showinfo("Saves", "Backed up to " + self.saves.backup(root, backups, [got[0]]))
            self.guarded(go)

        def save_restore(self):
            def go():
                _d, root, backups = self.saves_paths()
                zip_path = filedialog.askopenfilename(title="Restore from a backup",
                                                      initialdir=backups if os.path.isdir(backups) else None,
                                                      filetypes=[("Save backups", "*.zip")])
                if not zip_path:
                    return
                names = sorted(self.saves.zip_containers(zip_path))
                if not messagebox.askyesno("Restore", f"Restore {len(names)} container(s) from\n{zip_path}?\n\n"
                                           "The same containers now in your saves are replaced. The current "
                                           "saves are backed up first."):
                    return
                before = self.saves.restore(root, backups, zip_path)
                messagebox.showinfo("Saves", "Restored." + (f"\nPrevious state: {before}" if before else ""))
            self.guarded(go)

        def save_duplicate(self):
            def go():
                got = self.selected()
                if not got:
                    return
                from tkinter import simpledialog
                name = simpledialog.askstring("Duplicate", "Name of the copy (letters, digits, _ . -):",
                                              initialvalue=got[0].name + "_copy")
                if name:
                    self.saves.duplicate(self.saves_paths()[1], got[0], name.strip())
            self.guarded(go)

        def save_delete(self):
            def go():
                got = self.selected()
                if got and messagebox.askyesno(
                        "Delete", f"Delete {got[0].name}?\n\nIt is moved to the backups folder "
                        "(save-backups, deleted), not erased."):
                    messagebox.showinfo("Saves", "Moved to " + self.saves.delete(got[0], self.saves_paths()[2]))
            self.guarded(go)

        def save_export(self):
            def go():
                got = self.selected(want_blob=True)
                if got:
                    target = filedialog.asksaveasfilename(
                        initialfile=f"{got[0].name}-{got[1].name}.bin".replace(" ", "_"))
                    if target:
                        self.saves.export_blob(got[1], target)
            self.guarded(go)

        def save_import(self):
            def go():
                got = self.selected(want_blob=True)
                if not got:
                    return
                source = filedialog.askopenfilename(title="Blob file to import")
                if source and messagebox.askyesno(
                        "Import", f"Replace '{got[1].name}' of {got[0].name} with this file?\n\nThe container is "
                        "backed up first and the change is written as a new version. The header blob is not "
                        "changed: a size that no longer matches it can make the title reject the save."):
                    _d, root, backups = self.saves_paths()
                    number, _saved = self.saves.import_blob(root, backups, got[0], got[1], source)
                    messagebox.showinfo("Saves", f"Written as v{number}.")
            self.guarded(go)

        def save_view(self):
            got = self.selected(want_blob=True)
            if not got:
                return
            try:
                with open(got[1].path, "rb") as f:
                    data = f.read()
            except OSError as exc:
                messagebox.showerror("Saves", str(exc))
                return
            window = tk.Toplevel(self.root)
            window.title(f"{got[0].name} / {got[1].name} (read only)")
            window.configure(bg=BG)
            window.geometry("820x560")
            ttk.Label(window, text=self.saves.explain(self.saves.describe(data)), wraplength=780).pack(
                anchor="w", padx=12, pady=8)
            box = tk.Text(window, bg=NAV, fg=TEXT, relief="flat", font=("Consolas" if WINDOWS else "monospace", 9))
            box.pack(fill="both", expand=True, padx=12, pady=(0, 12))
            box.insert("end", self.saves.hexdump(data) + "\n\nStrings:\n" + "\n".join(self.saves.strings(data)))
            box.configure(state="disabled")

        def save_open_backups(self):
            self.open(self.saves_paths()[2])

        # ---- Tools
        def build_tools(self):
            page = self.pages["Tools"]
            inner = ttk.Frame(page, padding=(28, 22))
            inner.grid(row=0, column=0, sticky="nsew")
            ttk.Label(inner, text="Tools", font=("Segoe UI", 20, "bold")).grid(row=0, column=0, columnspan=2,
                                                                                sticky="w", pady=(0, 10))
            items = (("Update Leonida", "git pull, then a rebuild if the runtime changed.", self.update),
                     ("Fetch NVIDIA DLSS files", "Downloads about 70 MB from NVIDIA's GitHub, once.",
                      self.fetch_dlss),
                     ("Rebuild the runtime", "d3d12\\scripts\\build-nvidia.ps1 (a few minutes).", self.rebuild),
                     ("Open the logs folder", logs_dir(), lambda: self.open(logs_dir())),
                     ("Open the screenshots folder", "The F4 menu's screenshots, else the F9 captures.",
                      self.open_screenshots))
            for row, (title, note, command) in enumerate(items, start=1):
                ttk.Button(inner, text=title, command=command, width=28).grid(row=row, column=0, sticky="w",
                                                                              pady=6)
                ttk.Label(inner, text=note, style="Muted.TLabel").grid(row=row, column=1, sticky="w", padx=14)

        def fetch_dlss(self):
            if not messagebox.askokcancel("Fetch NVIDIA DLSS files",
                                          "This downloads about 70 MB from NVIDIA's GitHub "
                                          "(DLSS and Streamline, under NVIDIA's own licences).\n\nContinue?"):
                return
            self.run_tool("get_dlss", "the DLSS download")

        def rebuild(self):
            self.run_tool("build", "the runtime build")

        def run_tool(self, name, what):
            try:
                command = tool_command(name)
            except ValueError as exc:
                messagebox.showinfo("Tools", str(exc))
                return
            self.show("Play")
            self.run(command, what, what.capitalize())

        def open(self, path):
            try:
                open_folder(path)
            except OSError as exc:
                messagebox.showerror("Leonida", f"Could not open {path}: {exc}")

        def open_screenshots(self):
            shots = [d for d in screenshot_dirs() if os.path.isdir(d)]
            self.open(shots[0] if shots else screenshot_dirs()[-1])

        # ---- About
        def build_about(self):
            page = self.pages["About"]
            inner = ttk.Frame(page, padding=(28, 22))
            inner.grid(row=0, column=0, sticky="nsew")
            ttk.Label(inner, text="About", font=("Segoe UI", 20, "bold")).pack(anchor="w")
            ttk.Label(inner, text=ABOUT, wraplength=760, justify="left").pack(anchor="w", pady=(14, 0))

    root = tk.Tk()
    Launcher(root)
    root.mainloop()
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--update":
        return run_update(sys.argv[2] if len(sys.argv) > 2 else REPO)
    return run_gui()


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    raise SystemExit(main())

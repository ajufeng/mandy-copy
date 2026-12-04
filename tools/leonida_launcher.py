#!/usr/bin/env python3
# Launcher code: changes go through @OreoFR (see AGENTS.md).
"""Mandy Launcher (formerly Leonida): a desktop window to start the port, set its options and look after it.

Pages: Play (the PLAY button, the launcher's output and the state), Settings (game and data folders, the switches of
scripts/play-d3d12.ps1), Mods (the enabled switches of mods/*/mod.json), Tools (fetch NVIDIA's DLSS files, rebuild the
runtime, open folders) and About. Settings are kept in a JSON file under the user's config folder
(%APPDATA%\\Leonida\\launcher.json, ~/.config/leonida/launcher.json).

Standard library only (Tkinter for the window). Its look is the launcher mockup's: indigo, violet and pink, drawn by the
window itself. No picture files, no artwork of the game, no company logos.

    python -I tools/leonida_launcher.py           (Windows: Launcher.bat)
    python3 tools/leonida_launcher.py             (Linux)

The pure parts (settings, the command line, the mod list) have no Tkinter in them and are tested without a display
(tests/test_leonida_launcher.py).
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import platform
import queue
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

EXPECTED_EXE = "game_scarlett_master.exe"
# Shown beside "Precompile every pipeline" and when it is ticked: players kept compiling in the game after the full
# precompile because NVIDIA's shader cache was at its default size, which throws part of it away.
NVIDIA_CACHE_NOTE = ("Set NVIDIA's shader cache to Unlimited first: NVIDIA Control Panel > Manage 3D settings > "
                     "Global Settings > Shader Cache Size > Unlimited > Apply (a global setting, not per program). "
                     "With the default size the driver throws part of the precompiled pipelines away and the game "
                     "compiles them again while it runs.")
WINDOWS = os.name == "nt"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The installed Mandy app (Mandy-Setup-<tag>.exe): this file frozen by PyInstaller (--onedir). Its own files (the
# translations, the helper modules, the icon) are then in the bundle, and the repository is the folder the player
# chose or the launcher downloaded at its first start (REPO below, from the settings), not the folder above this file.
FROZEN = bool(getattr(sys, "frozen", False))


def bundle_dir(frozen: bool = FROZEN, meipass: str | None = None, executable: str | None = None) -> str:
    """Where the launcher's own files are: tools/ from the repository, or the PyInstaller bundle when frozen (its
    _MEIPASS folder, else the exe's folder)."""
    if not frozen:
        return os.path.dirname(os.path.abspath(__file__))
    meipass = meipass if meipass is not None else getattr(sys, "_MEIPASS", None)
    return meipass or os.path.dirname(os.path.abspath(executable or sys.executable))


# The installed app is a thin bootstrapper: once the player has a repository, Mandy.exe runs the repository's own
# launcher (this file in <repo>/tools) with the Python it carries (hand_over), so Update Mandy updates the launcher
# like it updates the repository, and a new Mandy Setup is needed only when the bootstrapper itself must change.
PREVIEW_FIRST_RUN = "--preview-first-run"   # shows the first start's window from a checkout (screenshots)
HOST_ENV = "MANDY_HOST"            # "frozen": this module is the repository's copy, run inside the installed app
HOST_VERSION_ENV = "MANDY_BOOTSTRAP"   # the bootstrapper version of the installed app that runs it
BOOTSTRAP_VERSION = 1   # this file's bootstrapper (hand_over), as the installed app carries it
MIN_BOOTSTRAP = 1       # the oldest installed app this file runs under (needed_bootstrap reads it without running it)


def inside_folder(path: str, folder: str | None) -> bool:
    """Whether `path` is in `folder` (case-insensitive on Windows)."""
    if not folder:
        return False
    path, folder = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(folder))
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def is_hosted(frozen: bool = FROZEN, environ=None, here: str | None = None, bundle: str | None = None) -> bool:
    """Whether this module is the repository's launcher run by the installed app (hand_over), not the app's own copy:
    frozen, told so by the host, and not a file of the bundle."""
    environ = os.environ if environ is None else environ
    if not frozen or environ.get(HOST_ENV) != "frozen":
        return False
    return not inside_folder(here or os.path.abspath(__file__), bundle or bundle_dir(True))


HOSTED = is_hosted()


def code_dir(frozen: bool = FROZEN, hosted: bool | None = None) -> str:
    """Where this launcher's code and its own files (translations, helper modules) are: beside this file from source
    and in the repository copy the installed app runs, else the bundle (the app's own copy, first start)."""
    hosted = HOSTED if hosted is None else hosted
    if not frozen or hosted:
        return os.path.dirname(os.path.abspath(__file__))
    return bundle_dir(True)


def _load_deps():
    """tools/mandy_deps.py (what Mandy needs on the PC: Git, Rust, the C++ Build Tools), shared with Mandy Setup:
    the bundle's copy in the installed app, the one beside this file from source. Loaded by path, as the other
    helper modules (`python -I` leaves this folder off sys.path)."""
    path = os.path.join(code_dir(), "mandy_deps.py")
    spec = importlib.util.spec_from_file_location("mandy_deps", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("mandy_deps", module)
    spec.loader.exec_module(module)
    return module


deps = _load_deps()


def dark_window(window) -> None:
    """Windows' dark title bar on one of the launcher's windows (the main one, its dialogs), once Tk has mapped it:
    the same call as Mandy Setup's (deps.dark_title_bar). Windows only; nothing elsewhere."""
    if WINDOWS:
        window.after(0, lambda: deps.dark_title_bar(window))

# Switches of scripts/play-d3d12.ps1 that the Settings page offers, with the value they have by default.
RESOLUTIONS = ("", "2160", "1440", "1080", "720", "540", "480")
DLSS_MODES = ("", "quality", "balanced", "performance", "ultra")
FRAME_GEN = (0, 2, 3, 4, 5, 6)
PRESENT_SCALES = ("", "fit", "stretch")
ASPECT = re.compile(r"^(auto|\d+(\.\d+)?([:x/]\d+(\.\d+)?)?)$")   # the script's own pattern for -Aspect
ADAPTER = re.compile(r"^[\w #.()+-]{0,64}$")                         # part of a card's name, or #<index>
# The window shapes Settings offers (-Aspect); "" is the script's default, 16:9. A shape saved otherwise (W:H, a
# decimal) is kept and shown as it is.
ASPECTS = ("", "auto", "21:9", "32:9", "16:10")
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
    "frame_gen": 0,          # -FrameGen <n>, 0 = the script's own choice (2x on RTX 40 and 50 with NVIDIA's files)
    "no_frame_gen": False,   # -NoFrameGen: none at all (with frame_gen 0)
    "fsr_frame_gen": False,  # -FsrFrameGen: AMD's FSR 3 frame generation instead of DLSS's
    "fg_limit": "",          # LEONIDA_FG_LIMIT_FPS: "" = auto (the runtime's default), "0" = none, or shown frames a second
    "aspect": "",            # -Aspect <shape>, empty = 16:9
    "present_scale": "",     # -PresentScale, with -Aspect; empty = the script's default (fit)
    "adapter": "",           # -Adapter <part of the card's name, or #index>
    "last_switches": "",     # switch_args at the last PLAY, as JSON: only the ones changed since are -Chosen
    "background": "",        # the picture behind PLAY in launcher/; "" = background.* in config_dir()
    "check_updates": True,   # False: no automatic check while the window is open (auto_check_due); the one at
                             # every start runs whatever it says (older launchers saved False for some players)
    "language": "",          # the window's language, "" = the system's (system_language)
    "dred": False,           # crash tracing: LEONIDA_D3D12_DRED=1 (names what the card was doing when it stopped)
    "advanced": "",          # LEONIDA_* variables for -More, "NAME=value" separated by ; or new lines
    "kbm_binds": "",         # the Controls page's binds: LEONIDA_KBM_BINDS, "scope:key=action;..." (kbm.rs syntax)
    "mouse_speed": "",       # LEONIDA_MOUSE_SENSITIVITY, "" = the runtime's 1 (the Controls page's slider)
    "mouse_invert_y": False,  # LEONIDA_MOUSE_INVERT_Y=1: the mouse's up looks down
    "repo_url": "",          # where Update Mandy pulls from (the clone's origin); "" = leave origin as it is
    "repo_branch": "",       # the branch Update Mandy follows there; "" = main, and the copy's branch is left alone
    "repo_dir": "",          # the installed app's repository (first start: chosen, or downloaded); unused from source
    "channel": "",           # the copy in use: "" or "main" = the one above (or this file's), "beta" = beta_folder's
    "beta_dir": "",          # the beta copy's folder, "" = the main copy's folder + "-beta" (beta_folder)
    "update_on_start": "",   # a custom branch set on beta (beta_custom_plan): the main copy's next start updates to
                             # it once (start_update_due), then this is cleared
    "shortcut_offered": False,   # from source: the "Mandy" desktop shortcut was offered once (Add or No thanks)
                             # while a runtime is built (without one, PLAY always says what is missing)
    "auto_offered": False,   # the Auto preset was applied once at the first start (auto_first_start); a file
                             # from before it counts as done (load_settings), so a player's own choices stay
    "d3d12_runtime": "",     # the Direct3D 12 runtime per copy, as JSON (d3d12_saved): "windows" or an Agility
                             # SDK version of d3d12/scripts/get-d3d12.ps1; the D3D12 folder on disk is the truth
    "whats_new": "",         # the What's new page per copy, as JSON (news_state): the commit last seen, the
                             # update shown, the rail's badge and the "Mandy updated" banner still to show
    "menu_sync": "",         # when each setting the F1 menu shares was last changed in the launcher, as JSON
                             # {group: seconds since 1970} (menu_sync_times): the F1 sync's newest-wins rule
}
# The remembered answer to "Install the build tools?".
# The frame limits Settings offers (LEONIDA_FG_LIMIT_FPS); "" leaves the runtime's own, which follows the PC.
FG_LIMITS = ("", "30", "40", "60", "0")
# The languages the window is translated into (tools/launcher_i18n/<code>.json); "" follows the system.
LANGUAGES = ("", "en", "fr", "es", "pt", "de")
CHANNELS = ("", "main", "beta")   # the status corner's branch menu (channel_repo)
# The options with a fixed set of values, and the others whose text has to match a pattern.
CHOICES: dict = {"resolution": RESOLUTIONS, "dlss_mode": DLSS_MODES, "frame_gen": FRAME_GEN,
                 "present_scale": PRESENT_SCALES, "language": LANGUAGES, "fg_limit": FG_LIMITS,
                 "channel": CHANNELS}
PATTERNS: dict = {"aspect": ASPECT, "adapter": ADAPTER,
                  "mouse_speed": re.compile(r"^(\d{1,2}(\.\d{1,2})?)?$")}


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
    if settings["series_s"]:
        settings["series_x"] = False
    if not settings["precompile"]:
        settings["precompile_all"] = False
    return settings


def load_settings(path: str | None = None) -> dict:
    try:
        with open(path or config_path(), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return normalise(None)
    settings = normalise(data)
    if isinstance(data, dict) and "auto_offered" not in data:
        # Saved by a launcher from before the Auto preset: the player's own choices, never replaced by it.
        settings["auto_offered"] = True
    return settings


def save_settings(settings: dict, path: str | None = None) -> None:
    path = path or config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(normalise(settings), f, indent=2, ensure_ascii=False)
        f.write("\n")


# ---------------------------------------------------------------- the installed app's repository

# What makes a folder a Mandy repository for the launcher: the start scripts it runs.
REPO_MARKERS = (("scripts", "play-d3d12.ps1"), ("d3d12", "scripts", "play-nvidia.ps1"))


def is_mandy_repo(folder: str) -> bool:
    """Whether `folder` holds Mandy's start scripts (REPO_MARKERS), so the launcher can run them from it."""
    return bool(folder) and all(os.path.isfile(os.path.join(folder, *parts)) for parts in REPO_MARKERS)


def default_repo_dir(env=None) -> str:
    """Where the installed app downloads the repository when the player has none: <local app data>/Mandy/repo."""
    env = os.environ if env is None else env
    base = env.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, "Mandy", "repo")


def frozen_repo(path: str | None = None) -> str:
    """The repository the installed app was given at its first start ("" before that)."""
    folder = load_settings(path)["repo_dir"].strip()
    return os.path.abspath(folder) if folder else ""


if FROZEN:
    # Every function below takes REPO as its default: it is the chosen repository from here on. Before the first
    # start's choice it is the download folder, and run_gui asks first (first_run).
    REPO = frozen_repo() or default_repo_dir()


# ---------------------------------------------------------------- main and beta: two copies side by side

BETA_BRANCH = "beta"   # main plus the pull requests under test, rebuilt at most once a day (history rewritten)
BETA_FILE = "BETA.md"  # the beta branch's list of pull requests and switches, with its "Built on ..." line


def beta_folder(settings: dict, home: str) -> str:
    """The beta copy's folder: the setting, else the main copy's folder + "-beta" (%LOCALAPPDATA%\\Mandy\\repo-beta
    for the installed app). The main copy is never touched by beta, nor beta's by main."""
    folder = (settings.get("beta_dir") or "").strip()
    return os.path.abspath(folder) if folder else os.path.abspath(home).rstrip("\\/") + "-beta"


def same_folder(a: str, b: str) -> bool:
    return bool(a) and bool(b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def active_channel(settings: dict, home: str, is_repo=None) -> str:
    """"beta" when the beta copy is the one in use (chosen and there, or the launcher started from it), else "main"."""
    is_repo = is_repo or is_mandy_repo
    beta = beta_folder(settings, home)
    if same_folder(home, beta):
        return "beta"
    return "beta" if settings.get("channel") == "beta" and is_repo(beta) else "main"


def channel_repo(settings: dict, home: str, is_repo=None) -> str:
    """The copy the launcher runs its scripts from: the beta copy on beta, the main copy (`home`) otherwise."""
    return beta_folder(settings, home) if active_channel(settings, home, is_repo) == "beta" and not same_folder(
        home, beta_folder(settings, home)) else home


# The main copy: the installed app's repository, or the checkout this file is in. A launcher run as the program (not
# imported by a test) runs the scripts of the copy its channel names; switching restarts it (every default below is
# REPO as it was at the start).
HOME_REPO = REPO
CHANNEL = "main"
RUN_AS_PROGRAM = __name__ == "__main__"   # not a test importing this file (the frozen app runs it as __main__ too)
if RUN_AS_PROGRAM:
    _saved = load_settings()
    CHANNEL = active_channel(_saved, HOME_REPO)
    REPO = channel_repo(_saved, HOME_REPO)


def game_exe_present(folder: str) -> bool:
    return bool(folder) and os.path.isfile(os.path.join(folder, EXPECTED_EXE))


# ---------------------------------------------------------------- the game's files before PLAY (LAUNCHER-FILE-CHECK)
# A game folder without some of the files the package holds (a player's lacked all 46 data/ttdb/*.ttpf) starts, then
# stops at the title's own breakpoint (0x80000003 at image+0x3e42541) as the intro loads, with nothing to say why.
# PLAY first compares the folder with the manifest's sizes (game/xbox-1.0.2.1.json, 108 files: one stat each, no
# hashing) and refuses a copy that differs. Ported from Darner (their issue/PR #421, DARNER_SKIP_FILE_CHECK): the
# idea, not its code. Names and sizes only: no game file is opened.
GAME_MANIFEST = os.path.join("game", "xbox-1.0.2.1.json")
FILE_CHECK_SKIP = "LEONIDA_SKIP_FILE_CHECK"
FILE_CHECK_SHOWN = 10   # the dialog and the Output panel name this many files, then "and N more"


def manifest_sizes(path: str) -> dict | None:
    """The manifest's files (relative path with "/" -> size, None when it gives none), read as
    manifest_verifier.load_manifest reads the same file (`{"files": {...}}` or flat), with the standard library alone
    (the installed app's frozen Python). None when there is no manifest; ValueError when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        return None
    except OSError as exc:   # strerror alone: the full text names the folder, which can carry the user's name
        raise ValueError(f"{os.path.basename(path)} could not be read: {exc.strerror or type(exc).__name__}") from None
    except ValueError as exc:
        raise ValueError(f"{os.path.basename(path)} could not be read: {exc}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{os.path.basename(path)} is not a JSON object")
    files = doc.get("files")
    if not (isinstance(files, dict) and "sha256" not in files):
        files = {k: v for k, v in doc.items()
                 if k not in ("created", "title", "version", "note") or (isinstance(v, dict) and "sha256" in v)}
    sizes: dict = {}
    for name, entry in files.items():
        size = entry.get("size") if isinstance(entry, dict) else None
        ok = isinstance(size, int) and not isinstance(size, bool) and size >= 0
        sizes[str(name).replace("\\", "/")] = size if ok else None
    return sizes


def game_file_problems(folder: str, sizes: dict) -> list:
    """The manifest's files the game folder lacks or holds with another size, in the manifest's order:
    (name, "missing") or (name, "<n> bytes, expected <m>"). One stat per file, nothing opened."""
    problems = []
    for name, size in sizes.items():
        try:
            st = os.stat(os.path.join(folder, *name.split("/")))
        except OSError:
            problems.append((name, "missing"))
            continue
        if not stat.S_ISREG(st.st_mode):
            problems.append((name, "missing"))
        elif size is not None and st.st_size != size:
            problems.append((name, f"{st.st_size} bytes, expected {size}"))
    return problems


def file_check_skipped(settings: dict, environ=None) -> bool:
    """LEONIDA_SKIP_FILE_CHECK set to anything but "" or 0, in the advanced options or the launcher's own environment
    (a developer with another packaging on purpose)."""
    env = os.environ if environ is None else environ
    value = extra_variables(settings).get(FILE_CHECK_SKIP) or env.get(FILE_CHECK_SKIP, "")
    return str(value).strip() not in ("", "0")


def check_game_files(settings: dict, repo: str | None = None, environ=None) -> dict:
    """The game folder against the manifest of the copy in use: {"state": "ok" | "bad" | "skipped" | "no_manifest" |
    "no_folder" | "unreadable", "total": the files listed, "problems": game_file_problems, "note": a line for the play
    log and Copy info}. Only "bad" stops PLAY."""
    folder = settings.get("game_dir", "")
    result = {"state": "ok", "total": 0, "problems": [], "note": ""}
    if file_check_skipped(settings, environ):
        return dict(result, state="skipped", note=f"Game files: not checked ({FILE_CHECK_SKIP} is set)")
    if not game_exe_present(folder):
        return dict(result, state="no_folder", note="Game files: not checked (no game folder)")
    try:
        sizes = manifest_sizes(os.path.join(repo or REPO, GAME_MANIFEST))
    except ValueError as exc:
        return dict(result, state="unreadable", note=f"Game files: not checked ({exc})")
    if sizes is None:
        return dict(result, state="no_manifest", note="Game files: not checked (game/xbox-1.0.2.1.json is not in this copy)")
    problems = game_file_problems(folder, sizes)
    if not problems:
        return dict(result, total=len(sizes), note=f"Game files: all {len(sizes)} there with the expected sizes")
    return dict(result, state="bad", total=len(sizes), problems=problems,
                note=f"Game files: {len(problems)} of {len(sizes)} missing or of another size")


def file_check_list(problems: list, limit: int | None = FILE_CHECK_SHOWN, translate: bool = False) -> list:
    """The files as lines ("  data/ttdb/x.ttpf (missing)"): the first `limit`, then "  and N more" (None: all), in
    the window's language with `translate` (English otherwise: Copy info and the play log)."""
    shown = problems if limit is None else problems[:limit]
    lines = [f"  {name} ({why})" for name, why in shown]
    rest = len(problems) - len(shown)
    if rest:
        lines.append("  " + (t("and {n} more", n=rest) if translate else f"and {rest} more"))
    return lines


def file_check_message(check: dict) -> str:
    """What the dialog and the Output panel say when PLAY refuses the game folder (in the window's language)."""
    problems = check["problems"]
    return "\n".join([
        t("The game's files are incomplete, or from another packaging than the one Mandy is made for: {n} of the "
          "{total} files are missing or have another size:", n=len(problems), total=check["total"]),
        *file_check_list(problems, translate=True),
        "",
        t("Without them the game stops while loading, at its own breakpoint +0x3e42541. Copy the whole game again "
          "from your own Xbox, then press PLAY."),
        t("A full check of every file's SHA-256: {command}",
          command='python -I tools/manifest_verifier.py "<game folder>" --manifest game/xbox-1.0.2.1.json'),
        t("Developers: {name}=1 in the advanced options starts without this check.", name=FILE_CHECK_SKIP),
    ])


FILE_CHECK_REASON = "the game's files are incomplete or from another packaging"


def play_file_gate(settings: dict, log=None, repo: str | None = None, environ=None) -> str:
    """PLAY's check (check_game_files): its line in the play log `log` (a LaunchLog) and, when the folder differs,
    every file there too; returns the message to show ("" when the start goes on)."""
    check = check_game_files(settings, repo, environ)
    if log is not None and check["note"]:
        log.note(check["note"])
    if check["state"] != "bad":
        return ""
    if log is not None:
        for line in file_check_list(check["problems"], None):
            log.note(line)
    return file_check_message(check)


def file_check_info_lines(check: dict) -> list:
    """Copy info's lines on the check (English): its note, then every file that differs."""
    if not check.get("note"):
        return []
    return [check["note"] + (":" if check["problems"] else ""), *file_check_list(check["problems"], None)]


# ---------------------------------------------------------------- the full check of the game's files (LAUNCHER-FULL-CHECK)
# Tools > Check game files: every file's SHA-256 against the manifest of the copy in use, the check PLAY's size-only
# gate points at, so support can ask a player to press a button instead of pasting a command. tools/manifest_verifier.py
# runs in the launcher's own process (loaded by path like the mod manager, one file at a time, which also works on an
# installed app's Python without concurrent.futures) on a worker thread; the window gets its progress through the
# output queue. The result goes to the logs folder (FULL_CHECK_FILE, names relative to the game folder) for Copy info.
FULL_CHECK_FILE = "game-files-check.txt"
FULL_CHECK_LABELS = {"MISSING": "missing", "SIZE": "changed (size)", "CHANGED": "changed", "UNREADABLE": "unreadable"}


class FullCheckCancelled(Exception):
    """Raised from the verifier's hooks when Cancel was pressed: the read stops within one chunk (8 MiB)."""


def _verifier_module(repo: str | None = None):
    """tools/manifest_verifier.py of the copy (resource_path: beside this file from source, the copy's tools/ in the
    installed app), loaded by path; its own folder goes on sys.path for its sibling modules."""
    path = resource_path("manifest_verifier.py", repo=repo)
    spec = importlib.util.spec_from_file_location("manifest_verifier", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("manifest_verifier", module)
    spec.loader.exec_module(module)
    return module


def full_check_game_files(settings: dict, repo: str | None = None, progress=None, cancel=None,
                          verifier=None) -> dict:
    """The full check of the game folder: {"state": "ok" | "bad" | "cancelled" | "no_folder" | "no_manifest" |
    "error", "total": the manifest's files, "problems": [(name, MISSING | SIZE | CHANGED | UNREADABLE)], "new": the
    folder's files the manifest does not list (caches, logs: informational), "bytes", "seconds", "error"}.
    `progress(dict)` gets files done / to hash, bytes done / to hash and MiB/s after every chunk; `cancel` (a
    threading.Event) stops the run within one chunk. Names are relative to the game folder; `error` may name the
    folder, so it is shown in the window only, never written to the result file."""
    result = {"state": "ok", "total": 0, "problems": [], "new": [], "bytes": 0, "seconds": 0.0, "error": ""}
    folder = settings.get("game_dir", "")
    if not game_exe_present(folder):
        return dict(result, state="no_folder")
    manifest = os.path.join(repo or REPO, GAME_MANIFEST)
    try:
        sizes = manifest_sizes(manifest)
    except ValueError as exc:
        return dict(result, state="error", error=str(exc))
    if sizes is None:
        return dict(result, state="no_manifest")
    bad = dict(game_file_problems(folder, sizes))
    todo_files = len(sizes) - len(bad)
    todo_bytes = sum(size or 0 for name, size in sizes.items() if name not in bad)
    done = {"files": 0, "bytes": 0}
    start = time.monotonic()

    def report():
        if cancel is not None and cancel.is_set():
            raise FullCheckCancelled()
        if progress is not None:
            elapsed = max(time.monotonic() - start, 1e-6)
            progress({"files": done["files"], "total_files": todo_files, "bytes": done["bytes"],
                      "total_bytes": todo_bytes, "mib_s": done["bytes"] / elapsed / (1024 * 1024)})

    def on_chunk(count):
        done["bytes"] += count
        report()

    def on_file(info):
        done["files"] = info.completed_files
        report()

    try:
        module = verifier or _verifier_module(repo)
        extra = {"on_chunk": on_chunk} if "on_chunk" in module.verify_manifest.__code__.co_varnames else {}
        report()
        found = module.verify_manifest(folder, manifest, jobs=1, progress_callback=on_file, **extra)
    except FullCheckCancelled:
        return dict(result, state="cancelled", total=len(sizes), seconds=time.monotonic() - start)
    except Exception as exc:   # ManifestError, OSError, an old copy's module: shown, not raised in the window
        return dict(result, state="error", total=len(sizes), error=f"{type(exc).__name__}: {exc}")
    problems = sorted(found.problems.items())
    return dict(result, state="bad" if problems else "ok", total=found.total_manifest_files, problems=problems,
                new=list(found.untracked), bytes=found.bytes_verified, seconds=time.monotonic() - start)


def full_check_progress_text(p: dict) -> str:
    """The Output panel's progress line: files and GiB done of those to hash, and the read speed."""
    return t("Checking: {files} / {total} files, {done:.1f} / {size:.1f} GiB, {speed:.0f} MiB/s",
             files=p["files"], total=p["total_files"], done=p["bytes"] / 2**30, size=p["total_bytes"] / 2**30,
             speed=p["mib_s"])


def full_check_counts(result: dict) -> dict:
    counts = {"missing": 0, "changed": 0, "unreadable": 0}
    for _, kind in result["problems"]:
        counts["missing" if kind == "MISSING" else "unreadable" if kind == "UNREADABLE" else "changed"] += 1
    return counts


def full_check_summary(result: dict, translate: bool = True) -> str:
    """One line: "OK - all 108 files match" or "3 problems: 1 missing, 2 changed" (", 1 unreadable" when any);
    in the window's language with `translate`, English otherwise (the result file and Copy info)."""
    if result["state"] == "ok":
        n = result["total"]
        return t("OK - all {n} files match", n=n) if translate else f"OK - all {n} files match"
    counts = full_check_counts(result)
    n, unreadable = len(result["problems"]), counts["unreadable"]
    if translate:
        line = t("{n} problems: {missing} missing, {changed} changed", n=n, **counts)
        return line + (t(", {n} unreadable", n=unreadable) if unreadable else "")
    line = f"{n} problems: {counts['missing']} missing, {counts['changed']} changed"
    return line + (f", {unreadable} unreadable" if unreadable else "")


def full_check_list(result: dict, limit: int | None = FILE_CHECK_SHOWN, translate: bool = False) -> list:
    """The files that differ as lines ("  data/x.rpf (changed)"), the first `limit`, then "  and N more"."""
    return file_check_list([(name, FULL_CHECK_LABELS.get(kind, kind.lower())) for name, kind in result["problems"]],
                           limit, translate)


def full_check_message(result: dict) -> str:
    """The dialog's and the Output panel's text at the end (in the window's language)."""
    if result["state"] == "cancelled":
        return t("The file check was cancelled.")
    if result["state"] == "no_folder":
        return t("{exe} is not in the game folder: choose it in Settings first.", exe=EXPECTED_EXE)
    if result["state"] == "no_manifest":
        return t("This copy has no game/xbox-1.0.2.1.json: the files cannot be checked.")
    if result["state"] == "error":
        return t("The file check could not run: {error}", error=result["error"])
    lines = [full_check_summary(result)]
    if result["problems"]:
        lines += [*full_check_list(result, translate=True), "",
                  t("Copy the whole game again from your own Xbox, then check again.")]
    if result["new"]:
        lines.append(t("{n} other files in the folder (caches, logs) are not in the list: that is fine.",
                       n=len(result["new"])))
    return "\n".join(lines)


def full_check_file_text(result: dict, channel: str | None = None, now: float | None = None) -> str:
    """The result file (English, names relative to the game folder, no folder path): when, which copy, the summary,
    every file that differs, then the files the manifest does not list."""
    lines = ["Mandy full game file check (SHA-256 of every file against game/xbox-1.0.2.1.json)",
             "Checked: " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() if now is None else now)),
             f"Channel: {CHANNEL if channel is None else channel}",
             "Result: " + full_check_summary(result, translate=False),
             f"Read: {result['bytes'] / 2**30:.1f} GiB in {result['seconds']:.0f} s"]
    if result["problems"]:
        lines.append("Files that differ:")
        lines += [f"  {kind:<10} {name}" for name, kind in result["problems"]]
    lines.append(f"Other files in the folder (not in the manifest, not a problem): {len(result['new'])}")
    lines += [f"  {name}" for name in result["new"]]
    return "\n".join(lines) + "\n"


def write_full_check(result: dict, folder: str | None = None, channel: str | None = None) -> str:
    """Writes full_check_file_text to the logs folder; its path, "" when it could not be written."""
    folder = folder or logs_dir()
    path = os.path.join(folder, FULL_CHECK_FILE)
    try:
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(full_check_file_text(result, channel))
    except OSError:
        return ""
    return path


def full_check_info_lines(folder: str | None = None, limit: int | None = None) -> list:
    """Copy info's lines on the last full check (the result file): its time and result, then the files that differ
    (every one, or the first `limit` then "and N more"); the other files only as their count. [] without one."""
    try:
        with open(os.path.join(folder or logs_dir(), FULL_CHECK_FILE), encoding="utf-8") as f:
            text = f.read(1024 * 1024)
    except OSError:
        return []
    checked = result = ""
    files, others = [], ""
    for line in text.splitlines():
        if line.startswith("Checked: "):
            checked = line[len("Checked: "):]
        elif line.startswith("Result: "):
            result = line[len("Result: "):]
        elif line.startswith("Other files in the folder"):
            others = line.rsplit(": ", 1)[-1]
            break
        elif line.startswith("  ") and result:
            files.append(line.strip())
    if not result:
        return []
    shown = files if limit is None else files[:limit]
    lines = [f"Full game file check ({checked}): {result}" + (":" if files else ""), *(f"  {f}" for f in shown)]
    if len(files) > len(shown):
        lines.append(f"  and {len(files) - len(shown)} more")
    if others and others != "0":
        lines.append(f"  ({others} other files in the folder, not in the manifest)")
    return lines


def mods_dir_of(settings: dict) -> str:
    return settings.get("mods_dir") or os.path.join(REPO, "mods")


# ---------------------------------------------------------------- the command line

def switch_args(settings: dict) -> list[str]:
    """The PowerShell switches the options stand for (scripts/play-d3d12.ps1)."""
    args: list[str] = []
    if settings["series_s"]:
        args.append("-SeriesS")
    if not settings["dlss"]:
        args.append("-NoDlss")
    elif settings["dlss_mode"]:
        args += ["-Dlss", settings["dlss_mode"]]
    if settings.get("no_frame_gen"):
        args.append("-NoFrameGen")
    elif settings.get("fsr_frame_gen"):
        args.append("-FsrFrameGen")
    elif settings["frame_gen"]:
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


def for_card(settings: dict, card: dict) -> dict:
    """The settings PLAY passes on `card` (card_facts): without an NVIDIA card (one was read and none is NVIDIA), DLSS,
    its mode, DLSS frame generation's multiplier and Smooth Motion are off, as settings_rules greys them (-NoDlss: an
    AMD or Intel card does not get DLSS asked of it); FSR 3 frame generation stays. The saved settings keep their values,
    so choosing an NVIDIA card again brings them back."""
    if card.get("nvidia", True):
        return settings
    hidden = settings.get("dlss") and settings.get("dlss_mode")   # a DLSS mode left the resolution out (switch_args)
    settings = dict(settings, dlss=False, dlss_mode="", smooth_motion=False)
    if not settings.get("no_frame_gen") and not settings.get("fsr_frame_gen"):
        settings["frame_gen"] = 0
    # That resolution comes back without DLSS: one above what the Series S outputs (1080 lines) would stop the
    # script, so it stays out (review of #3272).
    if hidden and settings.get("series_s") and settings.get("resolution", "").isdigit()             and int(settings["resolution"]) > SERIES_S_OUTPUT_LINES:
        settings["resolution"] = ""
    return settings


SERIES_S_OUTPUT_LINES = 1080   # play-nvidia.ps1: $outHeight on the Series S profile
# The switches whose settings the F1 menu's file also holds and that an AMD or Intel card cannot run (for_card),
# passed as play-d3d12.ps1's -CardMask: play-nvidia.ps1 leaves the menu's values for them out of this start only and
# keeps them in the menu file, for a later start on an NVIDIA card ($switchSettings: NoDlss, NoFrameGen,
# NoSmoothMotion). The menu's FSR frame generation stays. They are not named in -Chosen: a switch named there removes
# the menu's value from its file (review of #3272: the saved choices were lost after one start on the AMD card).
CARD_MASK = ("NoDlss", "NoFrameGen", "SmoothMotion")


def card_mask(card: dict) -> list[str]:
    """The -CardMask of a start on `card`: CARD_MASK without an NVIDIA card, nothing otherwise."""
    return [] if card.get("nvidia", True) else list(CARD_MASK)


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


ADVANCED_NAME = re.compile(r"^LEONIDA_[A-Z0-9_]{1,64}$")


def parse_advanced(text: str) -> tuple[dict, list[str]]:
    """The advanced options of the Settings page: `NAME=value` pairs separated by `;` or new lines, each NAME a
    LEONIDA_* variable. Returns them in order, and the parts that are not such a pair (to show, not to pass)."""
    values: dict = {}
    wrong: list[str] = []
    for part in re.split(r"[;\r\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        name, sep, value = part.partition("=")
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        # A double quote would end the -Command argument Windows hands PowerShell: such a value is not passed.
        if not sep or not ADVANCED_NAME.match(name) or any(c in value for c in "\"\x00"):
            wrong.append(part)
            continue
        values[name] = value
    return values, wrong


def extra_variables(settings: dict, extra: dict | None = None) -> dict:
    """What PLAY passes to -More: the frame limit when one is chosen, the Controls page's binds, mouse speed and
    inverted look, the advanced options over them (a LEONIDA_KBM_BINDS typed there wins), crash tracing when it is on,
    then `extra` (the diagnostic start's) over them. The launcher's Language goes first as LEONIDA_LANGUAGE (the game
    follows the window's language); "" (the system's) sets nothing: the runtime reads Windows' language itself, with
    the same table (WINDOWS_LANGUAGES). play-nvidia.ps1 clears the LEONIDA_* it does not set, so it goes through -More."""
    values = {}
    language = settings.get("language", "")
    if language and language in LANGUAGES:
        values["LEONIDA_LANGUAGE"] = language
    if settings.get("fg_limit"):
        values["LEONIDA_FG_LIMIT_FPS"] = settings["fg_limit"]
    if settings.get("kbm_binds", "").strip():
        values["LEONIDA_KBM_BINDS"] = settings["kbm_binds"].strip()
    if settings.get("mouse_speed", ""):
        values["LEONIDA_MOUSE_SENSITIVITY"] = settings["mouse_speed"]
    if settings.get("mouse_invert_y"):
        values["LEONIDA_MOUSE_INVERT_Y"] = "1"
    values.update(parse_advanced(settings.get("advanced", ""))[0])
    if settings.get("dred"):
        values["LEONIDA_D3D12_DRED"] = "1"
    values.update(extra or {})
    return values


# ---------------------------------------------------------------- the Controls page (LEONIDA_KBM_BINDS)

# The runtime's own words for LEONIDA_KBM_BINDS (d3d12/crates/leonida-hle/src/modules/gameinput/kbm.rs: key_named,
# action_named, RESERVED; docs/gameinput.md "Your own binds"), as the page writes them. A test checks each against
# kbm.rs. The scopes, in the page's order.
KBM_SCOPES = ("both", "foot", "vehicle")
# Key names other than a letter, a digit, F1 to F12 and Numpad0 to Numpad9.
KBM_NAMED_KEYS = ("Space", "Enter", "Tab", "Esc", "Backspace", "LShift", "RShift", "LCtrl", "RCtrl", "Up", "Down",
                  "Left", "Right", "Insert", "Delete", "Home", "End", "PageUp", "PageDown", "MouseLeft", "MouseRight")
# The runtime's own keys: kbm.rs skips an entry naming one (F1 settings menu, F3 numbers panel, F4 trainer, F8 ped
# dump, F9 capture, Alt for Windows' shortcuts, Caps Lock the switch to the driving keys).
KBM_RESERVED = ("F1", "F3", "F4", "F8", "F9", "LAlt", "RAlt", "CapsLock")
# The pad's inputs, (the runtime's name, a label), in kbm.rs's action_named order (the first name of each arm);
# "none" unbinds. A test checks that the names are exactly action_named's.
KBM_ACTIONS = (("A", "A (Cross)"), ("B", "B (Circle)"), ("X", "X (Square)"), ("Y", "Y (Triangle)"),
               ("LB", "LB (L1)"), ("RB", "RB (R1)"), ("LS", "Left stick click (L3)"), ("RS", "Right stick click (R3)"),
               ("View", "View"), ("Menu", "Menu"), ("DpadUp", "D-pad up"), ("DpadDown", "D-pad down"),
               ("DpadLeft", "D-pad left"), ("DpadRight", "D-pad right"), ("LT", "LT (L2)"), ("RT", "RT (R2)"),
               ("LeftX+", "Left stick right"), ("LeftX-", "Left stick left"), ("LeftY+", "Left stick up"),
               ("LeftY-", "Left stick down"), ("RightX+", "Right stick right"), ("RightX-", "Right stick left"),
               ("RightY+", "Right stick up"), ("RightY-", "Right stick down"), ("none", "Nothing"))
KBM_PAD = tuple(name for name, _label in KBM_ACTIONS if name != "none")
# Other names kbm.rs reads for the same inputs (PlayStation's), read back as the page's.
KBM_ACTION_ALIASES = {"cross": "A", "circle": "B", "square": "X", "triangle": "Y"}
# Tk's keysyms whose runtime name is not the keysym itself (letters, digits and F keys are).
KBM_KEYSYMS = {"space": "Space", "Return": "Enter", "KP_Enter": "Enter", "Tab": "Tab", "Escape": "Esc",
               "BackSpace": "Backspace", "Shift_L": "LShift", "Shift_R": "RShift", "Control_L": "LCtrl",
               "Control_R": "RCtrl", "Alt_L": "LAlt", "Alt_R": "RAlt", "Caps_Lock": "CapsLock", "Up": "Up",
               "Down": "Down", "Left": "Left", "Right": "Right", "Insert": "Insert", "Delete": "Delete",
               "Home": "Home", "End": "End", "Prior": "PageUp", "Next": "PageDown",
               # The keypad with Num Lock off is the arrows and the block above them, as Windows reports it.
               "KP_Up": "Up", "KP_Down": "Down", "KP_Left": "Left", "KP_Right": "Right", "KP_Home": "Home",
               "KP_End": "End", "KP_Prior": "PageUp", "KP_Next": "PageDown", "KP_Insert": "Insert",
               "KP_Delete": "Delete"}


def kbm_key_name(name: str) -> str | None:
    """A key's name as kbm.rs reads it, in the page's spelling: a letter or digit upper case, F1 to F12, Numpad0 to
    Numpad9 (Num0 too), the KBM_NAMED_KEYS and the reserved ones (any case); None when kbm.rs knows no such key."""
    low = name.strip().lower()
    if len(low) == 1 and low.isascii() and low.isalnum():
        return low.upper()
    for prefix in ("numpad", "num"):
        rest = low[len(prefix):]
        if low.startswith(prefix) and rest.isdigit() and int(rest) <= 9 and rest.isascii():
            return f"Numpad{int(rest)}"
    if low.startswith("f") and low[1:].isdigit() and low[1:].isascii() and 1 <= int(low[1:]) <= 12:
        return f"F{int(low[1:])}"
    aliases = {"return": "Enter", "escape": "Esc"}
    if low in aliases:
        return aliases[low]
    return next((k for k in KBM_NAMED_KEYS + KBM_RESERVED if k.lower() == low), None)


def kbm_key_of_event(keysym: str, button: int = 0) -> str | None:
    """The runtime's name of the key Tk reports (`keysym`) or of a mouse button (1 left, 3 right); None for one the
    runtime cannot bind (the wheel, a media key...)."""
    if button:
        return {1: "MouseLeft", 3: "MouseRight"}.get(button)
    if keysym in KBM_KEYSYMS:
        return KBM_KEYSYMS[keysym]
    if keysym.startswith("KP_") and keysym[3:].isdigit():
        return kbm_key_name("Numpad" + keysym[3:])
    return kbm_key_name(keysym) if keysym.isascii() and (len(keysym) == 1 or keysym[:1] in "Ff") else None


def kbm_action_name(name: str) -> str | None:
    """An action's name in the page's spelling (KBM_ACTIONS: kbm.rs's first name of each), any case and kbm.rs's other
    names (Cross, Circle, Square, Triangle); None if unknown."""
    low = name.strip().lower()
    if low in KBM_ACTION_ALIASES:
        return KBM_ACTION_ALIASES[low]
    return next((n for n, _label in KBM_ACTIONS if n.lower() == low), None)


def parse_kbm_binds(text: str) -> list[tuple[str, str, str]] | None:
    """The rows of a LEONIDA_KBM_BINDS value, (scope, key, action) in the page's spelling; None when an entry does not
    read or names a reserved key (the page then keeps the text as it is rather than lose it)."""
    rows = []
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        scope, sep, rest = part.partition(":")
        key, sep2, action = rest.partition("=")
        scope, key, action = scope.strip().lower(), kbm_key_name(key), kbm_action_name(action)
        if not sep or not sep2 or scope not in KBM_SCOPES or key is None or key in KBM_RESERVED or action is None:
            return None
        rows.append((scope, key, action))
    return rows


def split_kbm_binds(text: str) -> tuple[list[tuple[str, str, str]], list[str]]:
    """The entries of a LEONIDA_KBM_BINDS value the page reads, as rows (parse_kbm_binds's), and the others as they
    are (an unknown key or action, a reserved key, a newer launcher's): the page edits the rows and writes the others
    back unchanged after them, so adding a row never loses one (review of #3272)."""
    rows, kept = [], []
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        read = parse_kbm_binds(part)
        if read:
            rows.extend(read)
        else:
            kept.append(part)
    return rows, kept


def kbm_binds_text(rows) -> str:
    """The LEONIDA_KBM_BINDS value of the rows: `scope:key=action` joined by `;`; rows without a key are left out."""
    return ";".join(f"{scope}:{key}={action}" for scope, key, action in rows if key and action)


# ---------------------------------------------------------------- the key-binding page's layout

# kbm.rs's default tables (SHARED, FOOT_ONLY, VEHICLE_ONLY) as (key, action) in the page's spelling, in kbm.rs's
# order. A test reads the three consts from kbm.rs's text and checks they are these.
KBM_DEFAULT_SHARED = (("A", "LeftX-"), ("D", "LeftX+"), ("Space", "A"), ("F", "Y"), ("R", "X"), ("Tab", "LB"),
                      ("C", "RS"), ("Esc", "Menu"), ("P", "Menu"), ("M", "View"), ("Up", "DpadUp"),
                      ("Down", "DpadDown"), ("Left", "DpadLeft"), ("Right", "DpadRight"), ("Enter", "A"),
                      ("Backspace", "B"), ("Z", "DpadDown"), ("Y", "Y"), ("I", "RightY+"), ("K", "RightY-"),
                      ("J", "RightX-"), ("L", "RightX+"))
KBM_DEFAULT_FOOT = (("W", "LeftY+"), ("S", "LeftY-"), ("MouseLeft", "RT"), ("MouseRight", "LT"), ("LShift", "LS"),
                    ("LCtrl", "B"), ("Q", "RB"), ("E", "Y"))
KBM_DEFAULT_VEHICLE = (("W", "RT"), ("S", "LT"), ("LShift", "LeftY+"), ("Numpad8", "LeftY+"), ("LCtrl", "LeftY-"),
                       ("Numpad5", "LeftY-"), ("Numpad4", "LeftX-"), ("Numpad6", "LeftX+"), ("E", "LS"),
                       ("MouseLeft", "RB"), ("X", "B"), ("H", "B"), ("Q", "DpadLeft"))
# The two tables the page edits, in its order (kbm.rs's `both` is a way of writing an entry, not a table).
KBM_TABLES = ("foot", "vehicle")
# The page's groups of actions, in its order, and their colour on the drawn keyboard.
KBM_GROUPS = ("move", "fight", "around", "phone")
KBM_GROUP_NAMES = {"move": "Moving", "fight": "Fighting", "around": "Around you", "phone": "Phone and menus"}
# What each pad input does in the title, by table: (action, short name, group, icon), as kbm.rs's comments on its
# defaults say. Every input of KBM_PAD is in each table once (a test checks), so a key bound to any of them shows.
KBM_MEANINGS = {
    "foot": (
        ("LeftY+", "Forward", "move", "\u2191"), ("LeftY-", "Back", "move", "\u2193"),
        ("LeftX-", "Left", "move", "\u2190"), ("LeftX+", "Right", "move", "\u2192"),
        ("LS", "Sprint", "move", "\u00bb"), ("A", "Jump / OK", "move", "\u2912"),
        ("B", "Crouch / back", "move", "\u2913"),
        ("RT", "Shoot", "fight", "\u2736"), ("LT", "Aim", "fight", "\u2316"),
        ("X", "Reload, melee", "fight", "\u27f3"), ("LB", "Weapon wheel", "fight", "\u25d4"),
        ("RB", "Cover", "fight", "\u25a3"), ("RS", "Look behind, zoom", "fight", "\u21b6"),
        ("Y", "Get in, interact", "around", "\u2b95"),
        ("RightY+", "Camera up", "around", "\u21e1"), ("RightY-", "Camera down", "around", "\u21e3"),
        ("RightX-", "Camera left", "around", "\u21e0"), ("RightX+", "Camera right", "around", "\u21e2"),
        ("DpadUp", "Phone", "phone", "\u260f"), ("DpadDown", "HUD, objective", "phone", "\u25ce"),
        ("DpadLeft", "Radio menu", "phone", "\u266b"), ("DpadRight", "Partner menu", "phone", "\u263a"),
        ("Menu", "Pause", "phone", "\u23f8"), ("View", "Map", "phone", "\u25a6"),
    ),
    "vehicle": (
        ("RT", "Accelerate", "move", "\u2191"), ("LT", "Brake, reverse", "move", "\u2193"),
        ("LeftX-", "Steer left", "move", "\u2190"), ("LeftX+", "Steer right", "move", "\u2192"),
        ("LeftY+", "Lean forward", "move", "\u2197"), ("LeftY-", "Lean back", "move", "\u2199"),
        ("A", "Handbrake / OK", "move", "\u2913"),
        ("RB", "Shoot", "fight", "\u2736"), ("X", "Reload", "fight", "\u27f3"),
        ("LB", "Weapon wheel", "fight", "\u25d4"), ("RS", "Look behind", "fight", "\u21b6"),
        ("Y", "Get out", "around", "\u2b95"), ("LS", "Horn", "around", "\u266a"),
        ("B", "Duck, lights / back", "around", "\u263c"),
        ("RightY+", "Camera up", "around", "\u21e1"), ("RightY-", "Camera down", "around", "\u21e3"),
        ("RightX-", "Camera left", "around", "\u21e0"), ("RightX+", "Camera right", "around", "\u21e2"),
        ("DpadUp", "Phone", "phone", "\u260f"), ("DpadDown", "HUD, objective", "phone", "\u25ce"),
        ("DpadLeft", "Radio menu", "phone", "\u266b"), ("DpadRight", "Partner menu", "phone", "\u263a"),
        ("Menu", "Pause", "phone", "\u23f8"), ("View", "Map", "phone", "\u25a6"),
    ),
}


def kbm_meaning(table: str, action: str) -> tuple[str, str, str, str] | None:
    """(action, short name, group, icon) of a pad input in a table (KBM_MEANINGS), None if it has none there."""
    return next((m for m in KBM_MEANINGS.get(table, ()) if m[0] == action), None)


def kbm_default_layout() -> dict:
    """kbm.rs's default tables: {"foot": [(key, action), ...], "vehicle": [...]}, each SHARED then its own."""
    return {"foot": list(KBM_DEFAULT_SHARED + KBM_DEFAULT_FOOT),
            "vehicle": list(KBM_DEFAULT_SHARED + KBM_DEFAULT_VEHICLE)}


def kbm_apply(text: str, base: dict | None = None) -> tuple[dict, list[str]]:
    """The tables a LEONIDA_KBM_BINDS value gives, as kbm.rs's Binds::parse builds them: in each table, a key named by
    an entry that covers it (its scope, or `both`) loses every bind of `base` (the defaults when None), then gets the
    entries' own (`none` gives nothing), no bind twice. Returns (tables, the entries the page cannot read, as they
    are: an unknown key or action, a reserved key; split_kbm_binds keeps them and saving writes them back)."""
    rows, kept = split_kbm_binds(text)
    base = kbm_default_layout() if base is None else base
    tables = {}
    for table in KBM_TABLES:
        ours = [(key, action) for scope, key, action in rows if scope in (table, "both")]
        named = {key for key, _action in ours}
        binds = [tuple(b) for b in base.get(table, ()) if b[0] not in named]
        for key, action in ours:
            if action != "none" and (key, action) not in binds:
                binds.append((key, action))
        tables[table] = binds
    return tables, kept


def kbm_keys(layout: dict, table: str, action: str) -> list[str]:
    """The keys of an action in a table, in the table's order."""
    return [key for key, act in layout.get(table, ()) if act == action]


def kbm_actions(layout: dict, table: str, key: str) -> list[str]:
    """The actions of a key in a table, in the table's order."""
    return [act for k, act in layout.get(table, ()) if k == key]


def kbm_same(a: dict, b: dict) -> bool:
    """Whether two layouts bind the same keys to the same actions (the order of a table is not compared)."""
    return all(sorted(a.get(t, ())) == sorted(b.get(t, ())) for t in KBM_TABLES)


def kbm_layout_text(layout: dict) -> str:
    """The shortest LEONIDA_KBM_BINDS of `layout`: an entry for each key whose actions differ from kbm.rs's defaults
    in a table (all its actions, or `none`), written once as `both:` when they differ the same way in both tables.
    "" for the default layout. kbm_apply(kbm_layout_text(L)) gives L back (kbm_same)."""
    defaults = kbm_default_layout()
    changed = {}
    order: list[str] = []
    for table in KBM_TABLES:
        keys = [k for k, _a in layout.get(table, ())] + [k for k, _a in defaults[table]]
        for key in dict.fromkeys(keys):
            mine = sorted(kbm_actions(layout, table, key))
            if mine != sorted(kbm_actions(defaults, table, key)):
                changed[(table, key)] = kbm_actions(layout, table, key)
                if key not in order:
                    order.append(key)
    entries = []
    for key in order:
        foot, vehicle = changed.get(("foot", key)), changed.get(("vehicle", key))
        if foot is not None and vehicle is not None and sorted(foot) == sorted(vehicle):
            parts = [("both", foot)]
        else:
            parts = [(t, v) for t, v in (("foot", foot), ("vehicle", vehicle)) if v is not None]
        for scope, actions in parts:
            entries += [f"{scope}:{key}={a}" for a in actions] or [f"{scope}:{key}=none"]
    return ";".join(entries)


class KbmEditor:
    """The key-binding page's edits on the two tables, with Undo: bind a key to an action (a new key, or in place
    of one of its keys), unbind one, reset to the default layout. Conflicts: a key is one action's in a table (the
    page keeps it so, as kbm.rs's defaults are); binding a key another action holds there takes it from that
    action, and when it replaces a key of this one, that action gets the replaced key (a swap), so no action loses
    its only key by surprise. Every change is one step of Undo."""

    def __init__(self, text: str = ""):
        self.layout, self.kept = kbm_apply(text)
        self.history: list[dict] = []

    def _push(self):
        self.history.append({t: list(v) for t, v in self.layout.items()})

    def text(self) -> str:
        """The LEONIDA_KBM_BINDS to save: the page's entries, then the ones it could not read, as they were."""
        return ";".join(p for p in (kbm_layout_text(self.layout), ";".join(self.kept)) if p)

    def bind(self, table: str, action: str, key: str, replace: str | None = None) -> dict:
        """`key` does `action` in `table`, in place of `replace` (one of its keys) or beside its keys. Returns what
        happened: {"changed": bool, "taken": [actions the key was taken from], "swapped": [actions that got
        `replace` instead]}. A key kbm.rs cannot bind (unknown, reserved) raises ValueError."""
        name = kbm_key_name(key or "")
        if name is None or name in KBM_RESERVED:
            raise ValueError(key)
        if action not in KBM_PAD or table not in KBM_TABLES:
            raise ValueError(action)
        binds = self.layout[table]
        others = [a for a in kbm_actions(self.layout, table, name) if a != action]
        if name in kbm_keys(self.layout, table, action) and not others:
            if replace and replace != name and replace in kbm_keys(self.layout, table, action):
                self._push()
                binds.remove((replace, action))
                return {"changed": True, "taken": [], "swapped": []}
            return {"changed": False, "taken": [], "swapped": []}
        self._push()
        swapped = []
        for other in others:
            at = binds.index((name, other))
            if replace and replace != name and (replace, other) not in binds:
                binds[at] = (replace, other)
                swapped.append(other)
            else:
                del binds[at]
        if replace and (replace, action) in binds:
            at = binds.index((replace, action))
            if (name, action) in binds:
                del binds[at]
            else:
                binds[at] = (name, action)
        elif (name, action) not in binds:
            binds.append((name, action))
        return {"changed": True, "taken": [a for a in others if a not in swapped], "swapped": swapped}

    def unbind(self, table: str, action: str, key: str) -> bool:
        if (key, action) not in self.layout.get(table, ()):
            return False
        self._push()
        self.layout[table].remove((key, action))
        return True

    def reset(self) -> bool:
        """The default layout (the entries the page could not read go too); False when it already is."""
        if kbm_same(self.layout, kbm_default_layout()) and not self.kept:
            return False
        self._push()
        self.layout, self.kept = kbm_default_layout(), []
        return True

    def undo(self) -> bool:
        if not self.history:
            return False
        self.layout = self.history.pop()
        return True


# The mouse's look speed: LEONIDA_MOUSE_SENSITIVITY (d3d12/crates/leonida-hle/src/modules/gameinput.rs LookTune:
# 1 by default, 0.1 to 10). The page's slider covers MOUSE_SPEED_RANGE; "" in the settings is the runtime's 1.
MOUSE_SPEED_RANGE = (0.25, 3.0)
MOUSE_SPEED = re.compile(r"^\d{1,2}(\.\d{1,2})?$")

# The Controls page fits one screen without scrolling (the launcher's default window, and the one a 1366x768 screen
# gets): the drawn keyboard is at most this tall (pixels at 96 dpi; px() scales it) and narrower when that limits it.
KBM_BOARD_MAX_H = 176


def kbm_key_unit(width: float, max_height: float, board_w: float, board_h: float) -> float:
    """The drawn keyboard's key size in pixels: as wide as the canvas allows, unless that would make the drawing
    taller than `max_height` (then it is scaled down and centred)."""
    if width <= 0 or board_w <= 0 or board_h <= 0:
        return 0.0
    return min(width / board_w, max(0.0, max_height - 4) / board_h)


def mouse_speed_value(text: str) -> float:
    """The slider's value of the saved speed: 1 for "" or one that does not read, kept in the runtime's 0.1..10."""
    try:
        value = float(text) if MOUSE_SPEED.match((text or "").strip()) else 1.0
    except ValueError:
        value = 1.0
    return min(10.0, max(0.1, value))


def mouse_speed_text(value: float) -> str:
    """What the settings keep for a slider value: "" at 1 (the runtime's default: nothing passed), else 2 decimals."""
    value = round(min(10.0, max(0.1, value)) * 20) / 20
    return "" if abs(value - 1.0) < 1e-9 else f"{value:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------- the runtime's variables (Advanced mode)

# The list the Advanced mode window shows: every LEONIDA_* name the D3D12 runtime reads, made by
# tools/d3d12_switches.py. Read from the repository when the window opens, never copied into this file.
SWITCHES_DOC = ("d3d12", "docs", "switches.md")
FINDINGS_DOC = ("d3d12", "docs", "findings.md")
# The kinds of switches.md whose value is on or off (a toggle in the window); the others take a text.
KIND_OFF_UNLESS_SET = "off unless set and not 0"
KIND_ON_UNLESS_ZERO = "on, 0 turns it off"
SWITCH_CELL = re.compile(r"(?<!\\)\|")


def switches_file(repo: str = REPO) -> str:
    return os.path.join(repo, *SWITCHES_DOC)


def switch_cell(text: str) -> str:
    """A cell of switches.md as plain text: the backticks dropped, `\\|`, `&lt;`, `&gt;` and `&amp;` undone (the
    escapes tools/d3d12_switches.py writes)."""
    text = text.strip().replace("`", "").replace("\\|", "|")
    return text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def parse_switches(text: str) -> list[dict]:
    """The rows of switches.md's tables, in the file's order, as {section, name, kind, ab, launcher, findings, text}:
    `section` is the `## ` heading above the table, `ab`, `launcher` (the L column) and `findings` (F) are booleans,
    `text` is "In the code's words". A row whose name is not a LEONIDA_* name the advanced options take is skipped."""
    rows: list[dict] = []
    section = ""
    for line in (text or "").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.startswith("| `LEONIDA_"):
            continue
        cells = [switch_cell(c) for c in SWITCH_CELL.split(line.strip())[1:-1]]
        if len(cells) < 7 or not ADVANCED_NAME.match(cells[0]):
            continue
        rows.append({"section": section, "name": cells[0], "kind": cells[1], "ab": cells[2] == "yes",
                     "launcher": cells[3] == "yes", "findings": cells[4] == "yes", "text": cells[6]})
    return rows


def read_switches(repo: str = REPO) -> list[dict] | None:
    """parse_switches of the repository's d3d12/docs/switches.md; None when the file is missing or does not read."""
    try:
        with open(switches_file(repo), encoding="utf-8") as f:
            return parse_switches(f.read())
    except (OSError, UnicodeDecodeError):
        return None


HINT_LIMIT = 40   # the longest placeholder a value field shows, "…" included


def value_hint(name: str, description: str) -> str:
    """The placeholder of `name`'s value field: the format the description gives after `NAME=` (`<seconds>,<switch>`,
    `<folder>`, `<n>`), up to the first space or the colon that ends it, without the punctuation of the sentence
    around it; at most HINT_LIMIT characters, cut with "…". "" when the description names no value."""
    match = re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"=((?:<[^<>\n]{1,40}>|\S)+)", description or "")
    if not match:
        return ""
    hint = match.group(1)
    if len(hint) > 1 and hint[0] == hint[-1] and hint[0] in "\"'":
        hint = hint[1:-1]
    hint = re.sub(r"\.{4,}$", "", hint)    # "1...." : the end of the sentence after an ellipsis
    while hint:
        last = hint[-1]
        if last in ":;,":
            hint = hint[:-1]
        elif last == "." and not hint.endswith(".."):
            hint = hint[:-1]
        elif last == ")" and hint.count(")") > hint.count("("):
            hint = hint[:-1]
        else:
            break
    hint = hint.strip("*`")
    # A bare number is an example ("LEONIDA_FPS_LINE=0: not"), not a format: shown grey it would read as a value set.
    if re.fullmatch(r"-?\d+(\.\d+)?", hint):
        return ""
    if len(hint) > HINT_LIMIT:
        hint = hint[:HINT_LIMIT - 1].rstrip() + "…"
    return hint


def plain_description(text: str) -> str:
    """A description as the window shows it: the markdown switches.md kept in a cell (`**shown**`, a stray backtick)
    dropped. The stored text keeps it."""
    return (text or "").replace("**", "").replace("`", "")


def advanced_value_problem(value: str) -> str:
    """Why `value` cannot go into the advanced options ("" when it can): a double quote would end the -Command
    argument (parse_advanced refuses it too), and `;` or a new line would split the pair in two."""
    if any(c in value for c in "\"\x00"):
        return '"'
    if any(c in value for c in ";\r\n"):
        return ";"
    return ""


def merge_advanced(text: str, edits: dict) -> str:
    """The advanced options `text` with `edits` (NAME -> value; "" or None removes the pair) laid over it. A pair for an
    edited name is replaced where it stands (later pairs of the same name are dropped) or removed; new names go at the
    end; every other part, an unknown pair or one parse_advanced reports, is kept as it was written. Raises
    ValueError for a value advanced_value_problem refuses. `text` comes back unchanged when `edits` is empty."""
    for name, value in edits.items():
        if not ADVANCED_NAME.match(name):
            raise ValueError(f"not a LEONIDA_ name: {name}")
        if value and advanced_value_problem(value):
            raise ValueError(f"{name}: a value with \" or ; cannot be passed")
    if not edits:
        return text
    parts: list[str] = []
    done: set = set()
    for part in re.split(r"[;\r\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        name = part.partition("=")[0].strip()
        if "=" in part and name in edits:
            if name not in done:
                done.add(name)
                value = (edits[name] or "").strip()
                if value:
                    parts.append(f"{name}={value}")
            continue
        parts.append(part)
    for name, value in edits.items():
        value = (value or "").strip()
        if name not in done and value:
            parts.append(f"{name}={value}")
    return "; ".join(parts)


# ---------------------------------------------------------------- what the F1 menu saved

MENU_FILE = "leonida-settings.txt"
# A line d3d12/scripts/play-nvidia.ps1 takes (Read-SettingsFile; PowerShell's -match ignores case): NAME=value, the
# value trimmed. Anything else (the # header, blank lines) is skipped.
MENU_LINE = re.compile(r"^\s*(LEONIDA_[A-Z0-9_]+)\s*=(.*)$", re.IGNORECASE)
# The names the F1 menu gives its settings (ITEMS in d3d12/crates/leonida-gpu/src/host/menu.rs), as the launcher
# writes them; a variable not listed here is shown by its own name.
MENU_LABELS = {
    "LEONIDA_UPSCALE": "Upscaler",
    "LEONIDA_RENDER_SCALE": "Render scale (DLSS mode)",
    "LEONIDA_RENDER_SCALE_MIN": "Lowest scale (dynamic resolution)",
    "LEONIDA_FRAME_GEN": "Frame generation",
    "LEONIDA_FSR_FRAMEGEN": "FSR 3 frame generation",
    "LEONIDA_ASPECT": "Window shape",
    "LEONIDA_PRESENT_SCALE": "Picture in another shape",
    "LEONIDA_FULLSCREEN": "Fullscreen (no border)",
    "LEONIDA_FPS_LINE": "FPS at the top",
    "LEONIDA_FPS_CAP": "Frame rate cap",
    "LEONIDA_BVH_BUILDER": "Ray tracing (real lighting)",
    "LEONIDA_HW_RT": "Hardware ray tracing (trial)",
    "LEONIDA_DLSS_PRESET": "DLSS model",
    "LEONIDA_DLSS_SHARPNESS": "DLSS sharpness",
    "LEONIDA_MENU_SMOOTH_MOTION": "Smooth Motion",
    "LEONIDA_MENU_CONSOLE": "Console",
    "LEONIDA_ADAPTER": "Graphics card",
    "LEONIDA_PANEL": "Stats panel (F3)",
    "LEONIDA_D3D12_DRED": "Crash breadcrumbs",
}
# The menu's settings whose 1 and 0 are on and off.
MENU_ON_OFF = {"LEONIDA_FSR_FRAMEGEN", "LEONIDA_FULLSCREEN", "LEONIDA_FPS_LINE", "LEONIDA_BVH_BUILDER",
               "LEONIDA_HW_RT", "LEONIDA_MENU_SMOOTH_MOTION", "LEONIDA_PANEL"}
MENU_NAMED_VALUES = {"dlss": "DLSS", "series-s": "Series S", "series-x": "Series X"}
# The Settings controls whose choice a variable of the menu file also makes (play-nvidia.ps1's $switchSettings).
MENU_FOR_OPTION = {"fg_mode": ("LEONIDA_FRAME_GEN", "LEONIDA_FSR_FRAMEGEN"), "dlss": ("LEONIDA_UPSCALE",),
                   "rt": ("LEONIDA_BVH_BUILDER", "LEONIDA_HW_RT"), "profile": ("LEONIDA_MENU_CONSOLE",),
                   "smooth_motion": ("LEONIDA_MENU_SMOOTH_MOTION",), "aspect": ("LEONIDA_ASPECT",),
                   "present_scale": ("LEONIDA_PRESENT_SCALE",)}


def menu_file(repo: str = REPO) -> str:
    """The file the in-game F1 menu saves its choices to: d3d12/leonida-settings.txt of the repository."""
    return os.path.join(repo, "d3d12", MENU_FILE)


def read_menu_settings(repo: str = REPO) -> dict:
    """What the F1 menu saved, as play-nvidia.ps1 reads it: NAME -> value in the file's order, the last line of a name
    winning, "" for a value left empty (unset: the script removes that setting). {} without a file that reads."""
    values: dict = {}
    try:
        with open(menu_file(repo), encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                match = MENU_LINE.match(line.rstrip("\r\n"))
                if match:
                    values[match.group(1).upper()] = match.group(2).strip()
    except OSError:
        return {}
    return values


def clear_menu_settings(repo: str = REPO) -> bool:
    """Deletes the F1 menu's file, and only that file, when it is a regular file (not a link or a folder). True when
    it was deleted."""
    path = menu_file(repo)
    if os.path.islink(path) or not os.path.isfile(path):
        return False
    os.remove(path)
    return True


def menu_label(name: str) -> str:
    return t(MENU_LABELS[name]) if name in MENU_LABELS else name


def menu_value(name: str, value: str) -> str:
    """A saved value as the launcher shows it: unset, On/Off, 2x, DLSS ...; otherwise the value itself."""
    if value == "":
        return t("unset")
    if name in MENU_ON_OFF and value in ("0", "1"):
        return t("On") if value == "1" else t("Off")
    if name == "LEONIDA_FRAME_GEN" and value.isdigit():
        return value + "x"
    if name == "LEONIDA_FPS_CAP" and value == "0":
        return t("No limit")
    return MENU_NAMED_VALUES.get(value, value)


def menu_lines(values: dict) -> list[str]:
    """Each saved setting as "label: value"."""
    return [t("{name}: {value}", name=menu_label(k), value=menu_value(k, v)) for k, v in values.items()]


def menu_note(option: str, values: dict, settings: dict | None = None) -> str:
    """The note beside a Settings control when the F1 menu file holds a value for the same setting; "" otherwise.
    With `settings` (the launcher's), only while the two still disagree (menu_agrees): the sync (sync_menu) makes
    them the same, so the note is left for a value it could not take over or write (an unknown value, a file it
    could not write, a setting the card cannot run)."""
    names = [n for n in MENU_FOR_OPTION.get(option, ()) if n in values]
    if not names:
        return ""
    if settings is not None and option in MENU_SYNC_KEYS and menu_agrees(option, settings, values):
        return ""
    if len(MENU_FOR_OPTION[option]) == 1:
        shown = menu_value(names[0], values[names[0]])
    else:
        shown = ", ".join(t("{name}: {value}", name=menu_label(n), value=menu_value(n, values[n])) for n in names)
    return t("F1 menu: {value}", value=shown)


CONSOLE_SWITCHES = {"SeriesS", "SeriesX"}


def effective_console(settings: dict, menu: dict, windows: bool = WINDOWS) -> str:
    """The profile the next PLAY runs, "series-x" or "series-s", with the start scripts' precedence: the launcher's
    profile when its switch is among those changed since the last PLAY (chosen_switches: play-d3d12.ps1 -Chosen),
    otherwise the F1 menu's LEONIDA_MENU_CONSOLE when the menu file (`menu`: read_menu_settings) holds one, otherwise
    the launcher's. At the first PLAY nothing counts as changed (`-Chosen none`), so the menu's wins there too, as in
    play-nvidia.ps1 ("What the F1 menu saved"). Linux: play-linux.sh reads no menu file, the launcher's profile."""
    if not windows:
        return "series-x" if settings["series_x"] else "series-s"
    own = "series-s" if settings["series_s"] else "series-x"   # Series X unless -SeriesS (the script's default)
    if CONSOLE_SWITCHES & set(chosen_switches(switch_args(settings), settings.get("last_switches", ""))):
        return own
    saved = str(menu.get("LEONIDA_MENU_CONSOLE", "")).strip().lower()
    # An empty value leaves the command line's console (play-nvidia.ps1: `if ($v) { $console = $v }`).
    return saved if saved in ("series-x", "series-s") else own


# ---------------------------------------------------------------- the F1 menu and Settings kept the same (sync_menu)
#
# THE RULE (one place; docs/launcher.md "The launcher and the F1 menu" says the same): the launcher and the F1 menu's
# file show and use the same value for every setting both have (MENU_SYNC_KEYS: a Settings control, its launcher.json
# keys and its menu variables, MENU_FOR_OPTION). When they disagree, the newest choice wins, one setting at a time:
# - the menu file's modification time against the time the launcher last changed that setting (menu_sync in
#   launcher.json, written when Save or PLAY changes it); the later one wins, the menu file on a tie;
# - with no time kept for the setting (a launcher.json from before this), the start scripts' own rule: the launcher's
#   if its switch changed since the last PLAY (chosen_switches, what -Chosen passes), the menu's otherwise.
# The menu's value is taken into launcher.json and the controls; the launcher's is written into the menu file
# (write_menu_settings: the file's other lines and order kept, its line ending, an atomic replace). The launcher reads
# the file of the copy it runs (REPO: channel_repo, beta's own on beta). A value the launcher has no control for (a
# software ray tracing, a render scale the menu holds) is not taken: the "F1 menu: ..." note stays beside the control.
# Without an NVIDIA card the menu's DLSS, DLSS frame generation and Smooth Motion (MENU_CARD_MASKED, the -CardMask
# settings) are neither taken nor written: they stay in the file for an NVIDIA card. play-nvidia.ps1's merge at every
# start stays the safety net for a file changed while the launcher was closed. Windows only: play-linux.sh reads no
# menu file.
MENU_SYNC_KEYS = {
    "profile": ("series_s", "series_x"),
    "dlss": ("dlss",),
    "smooth_motion": ("smooth_motion",),
    "fg_mode": ("no_frame_gen", "fsr_frame_gen", "frame_gen"),
    "rt": ("hardware_rt", "ray_tracing"),
    "aspect": ("aspect",),
    "present_scale": ("present_scale",),
}
# The switches (switch_values' names) of each setting, for the rule without a time.
MENU_SYNC_SWITCHES = {
    "profile": ("SeriesS", "SeriesX"),
    "dlss": ("NoDlss", "Dlss"),
    "smooth_motion": ("SmoothMotion",),
    "fg_mode": ("FrameGen", "NoFrameGen", "FsrFrameGen"),
    "rt": ("HardwareRT", "RayTracing"),
    "aspect": ("Aspect",),
    "present_scale": ("PresentScale",),
}
MENU_SYNC_NAMES = {n for names in MENU_FOR_OPTION.values() for n in names}
# The menu variables of the -CardMask switches (CARD_MASK): what an AMD or Intel card cannot run.
MENU_CARD_MASKED = ("LEONIDA_UPSCALE", "LEONIDA_FRAME_GEN", "LEONIDA_MENU_SMOOTH_MOTION")
MENU_HEADER = "# Saved by the F1 menu; play.ps1 applies these after its own settings (an empty value: unset)."


def menu_only(values: dict) -> dict:
    """The menu file's values Settings has no control for: shown in Advanced mode's list, never taken over."""
    return {k: v for k, v in values.items() if k not in MENU_SYNC_NAMES}


def menu_for_card(values: dict, card: dict) -> dict:
    """The menu's values the sync may use on `card`: without an NVIDIA card, not MENU_CARD_MASKED's."""
    if card.get("nvidia", True):
        return dict(values)
    return {k: v for k, v in values.items() if k not in MENU_CARD_MASKED}


def menu_to_launcher(option: str, menu: dict, settings: dict) -> dict | None:
    """The launcher keys the menu's values of `option` (MENU_SYNC_KEYS) stand for, or None when the file says
    nothing of it or holds a value the launcher has no choice for."""
    names = MENU_FOR_OPTION[option]
    if not any(n in menu for n in names):
        return None
    get = lambda n: None if menu.get(n) is None else str(menu[n]).strip()   # noqa: E731
    if option == "profile":
        value = (get("LEONIDA_MENU_CONSOLE") or "").lower()
        if value == "series-s":
            return {"series_s": True, "series_x": False}
        if value == "series-x":
            return {"series_s": False}
        return None
    if option == "dlss":
        value = get("LEONIDA_UPSCALE")
        value = value.lower() if value is not None else None
        if value == "dlss":
            return {"dlss": True}
        if value == "stretch":
            return {"dlss": False}
        # The game's own upscaler: the launcher's DLSS on with Auto on Series X is that (its tooltip), nothing else.
        if value == "" and not settings.get("series_s") and not settings.get("dlss_mode"):
            return {"dlss": True}
        return None
    if option == "smooth_motion":
        value = get("LEONIDA_MENU_SMOOTH_MOTION")
        return {"smooth_motion": value == "1"} if value in ("0", "1") else None
    if option == "fg_mode":
        fg, fsr = get("LEONIDA_FRAME_GEN"), get("LEONIDA_FSR_FRAMEGEN")
        if fsr == "1":
            return {"fsr_frame_gen": True, "no_frame_gen": False}
        if fg is not None and fg.isdigit() and int(fg) in FRAME_GEN and int(fg):
            return {"fsr_frame_gen": False, "no_frame_gen": False, "frame_gen": int(fg)}
        if fg in ("", "0"):   # the menu's OFF
            return {"fsr_frame_gen": False, "no_frame_gen": True}
        if fg is None and fsr in ("", "0"):   # not FSR 3; DLSS's multiplier left to the launcher (or the script)
            return {"fsr_frame_gen": False}
        return None
    if option == "rt":
        hw, bvh = get("LEONIDA_HW_RT"), get("LEONIDA_BVH_BUILDER")
        if hw == "1":
            return {"hardware_rt": True, "ray_tracing": False}
        if bvh == "1":
            return None   # software ray tracing: no longer a choice of Settings
        if hw in ("", "0") or (hw is None and bvh in ("", "0")):
            return {"hardware_rt": False, "ray_tracing": False}
        return None
    if option == "aspect":
        value = get("LEONIDA_ASPECT")
        return {"aspect": value} if value == "" or ASPECT.match(value) else None
    if option == "present_scale":
        value = (get("LEONIDA_PRESENT_SCALE") or "").lower()
        return {"present_scale": value} if value in PRESENT_SCALES else None
    raise KeyError(option)


def launcher_to_menu(option: str, settings: dict, card: dict | None = None) -> dict:
    """The menu file's lines for the launcher's value of `option`: NAME -> value, None to take the line out (the
    script's own choice, which F1 then shows as the start set it). Without an NVIDIA card, MENU_CARD_MASKED's lines
    are left as they are."""
    if option == "profile":
        out = {"LEONIDA_MENU_CONSOLE": "series-s" if settings.get("series_s") else "series-x"}
    elif option == "dlss":
        if not settings.get("dlss"):
            value = "stretch"
        elif settings.get("dlss_mode") or settings.get("series_s"):
            value = "dlss"
        else:
            value = None   # DLSS with Auto on Series X: the game's own upscaler, as the script decides it
        out = {"LEONIDA_UPSCALE": value}
    elif option == "smooth_motion":
        out = {"LEONIDA_MENU_SMOOTH_MOTION": "1" if settings.get("smooth_motion") else "0"}
    elif option == "fg_mode":
        mode = saved_fg_mode(settings)
        if mode == "off":
            out = {"LEONIDA_FRAME_GEN": "", "LEONIDA_FSR_FRAMEGEN": ""}
        elif mode == "fsr":
            out = {"LEONIDA_FRAME_GEN": "", "LEONIDA_FSR_FRAMEGEN": "1"}
        else:   # DLSS's: the multiplier, or Auto (the script's own choice: the line out)
            n = settings.get("frame_gen") or 0
            out = {"LEONIDA_FRAME_GEN": str(n) if n else None, "LEONIDA_FSR_FRAMEGEN": ""}
    elif option == "rt":
        out = {"LEONIDA_HW_RT": "1" if settings.get("hardware_rt") else "", "LEONIDA_BVH_BUILDER": ""}
    elif option == "aspect":
        out = {"LEONIDA_ASPECT": settings.get("aspect", "")}
    elif option == "present_scale":
        out = {"LEONIDA_PRESENT_SCALE": settings.get("present_scale", "")}
    else:
        raise KeyError(option)
    if card is not None and not card.get("nvidia", True):
        out = {k: v for k, v in out.items() if k not in MENU_CARD_MASKED}
    return out


def menu_agrees(option: str, settings: dict, menu: dict) -> bool:
    """Whether the menu file and the launcher say the same for `option`: the file holds nothing of it, or what it
    holds stands for the launcher's values (menu_to_launcher)."""
    if not any(n in menu for n in MENU_FOR_OPTION[option]):
        return True
    got = menu_to_launcher(option, menu, settings)
    return got is not None and all(settings.get(k) == v for k, v in got.items())


def menu_sync_times(settings: dict) -> dict:
    """menu_sync of the settings: {option: when the launcher last changed it}, {} when unreadable."""
    try:
        data = json.loads(settings.get("menu_sync") or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: float(v) for k, v in data.items() if k in MENU_SYNC_KEYS and isinstance(v, (int, float))
            and not isinstance(v, bool)}


def menu_sync_store(times: dict) -> str:
    return json.dumps({k: round(float(v), 3) for k, v in sorted(times.items())}, separators=(",", ":"))


def menu_changed_options(before: dict, after: dict) -> list[str]:
    """The settings both have whose launcher keys differ between `before` and `after` (DLSS's line also follows its
    mode and the profile: launcher_to_menu writes it from them)."""
    return [o for o, keys in MENU_SYNC_KEYS.items()
            if any(before.get(k) != after.get(k) for k in MENU_SYNC_DEPENDS.get(o, keys))]


MENU_SYNC_DEPENDS = {"dlss": ("dlss", "dlss_mode", "series_s")}


def decide_menu_sync(settings: dict, menu: dict, menu_mtime: float | None, card: dict | None = None
                     ) -> tuple[dict, dict, list[str], list[str]]:
    """THE RULE above, without touching a file: (the settings with what the menu wins taken over, the lines to write
    into the menu file for what the launcher wins, the options taken, the options written). `menu_mtime` is the file's
    modification time (None without a file)."""
    card = card or {}
    view = menu_for_card(menu, card)
    times = menu_sync_times(settings)
    chosen = set(chosen_switches(switch_args(settings), settings.get("last_switches", "")))
    new = dict(settings)
    writes: dict = {}
    taken, written = [], []
    for option in MENU_SYNC_KEYS:
        if menu_agrees(option, new, view):
            continue
        when = times.get(option)
        if when is None:
            launcher_newer = bool(chosen & set(MENU_SYNC_SWITCHES[option]))
        else:
            launcher_newer = menu_mtime is None or when > menu_mtime
        if launcher_newer:
            lines = launcher_to_menu(option, new, card)
            if lines:
                writes.update(lines)
                written.append(option)
            continue
        got = menu_to_launcher(option, view, new)
        if got is None:
            continue   # a value Settings has no choice for: the note says it
        new.update(got)
        times[option] = menu_mtime if menu_mtime is not None else time.time()
        taken.append(option)
    if taken:
        new["menu_sync"] = menu_sync_store(times)
        new = normalise(new)
    return new, writes, taken, written


def read_menu_file(repo: str = REPO) -> tuple[dict, float | None, str]:
    """read_menu_settings with the file's modification time (None without a file) and the reason it could not be
    read ("" when it was, or when there is none): a file that is there but cannot be opened (locked, a folder) is
    not the same as no file."""
    path = menu_file(repo)
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return {}, None, ""
    if not os.path.isfile(path):
        return {}, None, "not a file"
    values: dict = {}
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                match = MENU_LINE.match(line.rstrip("\r\n"))
                if match:
                    values[match.group(1).upper()] = match.group(2).strip()
    except OSError as exc:
        return {}, mtime, str(exc.strerror or exc)
    return values, mtime, ""


def write_menu_settings(edits: dict, repo: str = REPO) -> bool:
    """Writes `edits` (NAME -> value; None takes the line out) into the F1 menu's file as menu.rs and play-nvidia.ps1
    write it: each NAME=value line replaced where it stands (a later line of the same name dropped), new names at the
    end, every other line (the # header, a setting the launcher does not know) kept as it was, in its order, with the
    file's own line ending (CRLF, the menu's, for a new file) and byte order mark. Written to a file beside it and put
    in place in one step (os.replace), so a reader never sees half of it. False when nothing had to change; raises
    OSError when it cannot be read or written (the file is then left as it was)."""
    path = menu_file(repo)
    if os.path.islink(path) or (os.path.exists(path) and not os.path.isfile(path)):
        raise OSError(f"{path} is not a file")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        raw = None
    if raw is None:
        if not any(v is not None for v in edits.values()):
            return False
        bom, newline, lines, ends = b"", "\r\n", [MENU_HEADER], True
    else:
        bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
        text = raw[len(bom):].decode("utf-8", errors="surrogateescape")
        newline = "\r\n" if "\r\n" in text or "\n" not in text else "\n"
        lines = text.splitlines()
        ends = text.endswith(("\n", "\r")) or not text
    wanted = {k.upper(): v for k, v in edits.items()}
    out, done = [], set()
    for line in lines:
        match = MENU_LINE.match(line)
        name = match.group(1).upper() if match else None
        if name in wanted:
            if name not in done:
                done.add(name)
                if wanted[name] is not None:
                    out.append(f"{name}={wanted[name]}")
            continue
        out.append(line)
    for name, value in wanted.items():
        if name not in done and value is not None:
            out.append(f"{name}={value}")
    new = newline.join(out) + (newline if out and ends else "")
    if raw is not None and new == text:
        return False
    folder = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=MENU_FILE + ".", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(bom + new.encode("utf-8", errors="surrogateescape"))
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
    return True


def sync_menu(settings: dict, repo: str = REPO, card: dict | None = None, changed: list[str] | None = None,
              now: float | None = None) -> dict:
    """One pass of THE RULE above on the menu file of `repo` (the copy in use: channel_repo). `changed`: the options
    the launcher changed just now (Save, PLAY): their time is set to `now` first, so they win and are written. Returns
    {"settings": the launcher's settings after it (taken over, times kept), "taken": options taken from the menu,
    "written": options written into it, "menu": the file's values after it, "error": why the file could not be read
    or written ("" when it was)}. Never raises for the file: a locked or broken one leaves both sides as they were."""
    settings = dict(settings)
    if changed:
        times = menu_sync_times(settings)
        stamp = time.time() if now is None else now
        for option in changed:
            times[option] = stamp
        settings["menu_sync"] = menu_sync_store(times)
    values, mtime, error = read_menu_file(repo)
    if error:
        return {"settings": settings, "taken": [], "written": [], "menu": values, "error": error}
    new, writes, taken, written = decide_menu_sync(settings, values, mtime, card)
    if changed:   # what the launcher changed now is written even where the file says nothing of it yet
        for option in changed:
            lines = launcher_to_menu(option, new, card)
            if lines and option not in written:
                writes.update(lines)
                written.append(option)
    if writes:
        try:
            write_menu_settings(writes, repo)
        except OSError as exc:
            return {"settings": new, "taken": taken, "written": [], "menu": values, "error": str(exc.strerror or exc)}
        values = read_menu_file(repo)[0]
    return {"settings": new, "taken": taken, "written": written, "menu": values, "error": ""}


def ps_quote(text: str) -> str:
    """`text` as a single-quoted PowerShell string. Every quote inside is doubled: PowerShell takes the typographic
    single quotes (U+2018 to U+201B) for ' too, so a folder named with one would end the string."""
    return "'" + re.sub("['‘’‚‛]", lambda m: m.group() * 2, text) + "'"


def play_command(settings: dict, repo: str = REPO, windows: bool = WINDOWS, chosen: list[str] | None = None,
                 extra: dict | None = None, mask: list[str] | None = None, channel: str | None = None) -> list[str]:
    """The command PLAY runs. Raises ValueError when the game folder is not set. With `chosen`, only those switches
    count as typed for the F1 menu (-Chosen; `none` for none); `mask` (card_mask) is -CardMask. With variables to pass
    (extra_variables), the script is started with -Command, since -More takes a hashtable that -File cannot hand
    over. On Linux the variables go into play-linux.sh's environment (`env NAME=value ...`), which the runtime
    inherits: the Controls page's binds and the advanced options, as on Windows (review of #3272)."""
    game = settings["game_dir"].strip()
    if not game:
        raise ValueError("Choose the game folder in Settings first.")
    if windows:
        script = os.path.join(repo, "scripts", "play-d3d12.ps1")
        args = ["-Game", game]
        beta = (CHANNEL if channel is None else channel) == "beta"
        if beta:   # beta's own caches (channel_data_root), main's saves (beta_saves_variable)
            args += ["-Data", channel_data_root(settings, "beta")]
        elif settings["data_dir"].strip():
            args += ["-Data", settings["data_dir"].strip()]
        if chosen is not None:
            args += ["-Chosen", ",".join(chosen) or "none"]
        if mask:
            args += ["-CardMask", ",".join(mask)]
        args += switch_args(settings)
        more = {**beta_saves_variable(settings, "beta" if beta else "main"), **extra_variables(settings, extra)}
        if not more:
            return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script] + args
        words = [a if re.fullmatch(r"-[A-Za-z]+", a) else ps_quote(a) for a in args]
        table = "@{" + "; ".join(f"{k}={ps_quote(v)}" for k, v in more.items()) + "}"
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
                "& " + ps_quote(script) + " " + " ".join(words) + " -More " + table + "; exit $LASTEXITCODE"]
    # scripts/play-linux.sh takes the executable and --series-x; the other options are Windows launcher switches.
    command = ["sh", os.path.join(repo, "scripts", "play-linux.sh"), os.path.join(game, EXPECTED_EXE)]
    if settings["series_x"]:
        command.append("--series-x")
    more = extra_variables(settings, extra)
    if more:
        command = ["env"] + [f"{k}={v}" for k, v in more.items()] + command
    return command


def tool_command(name: str, repo: str = REPO, windows: bool = WINDOWS) -> list[str]:
    """The command of a Tools button: `get_dlss`, `get_fidelityfx` or `build`. All are Windows scripts."""
    if not windows:
        raise ValueError("This tool is a Windows script; on Linux see docs/linux.md.")
    runtime = os.path.join(repo, "d3d12")
    if name == "get_dlss":
        return ["cmd", "/c", os.path.join(runtime, "Get-NVIDIA-DLSS.cmd")]
    if name == "get_fidelityfx":   # the script itself: Get-AMD-FidelityFX.cmd only adds a pause for a double-click
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                os.path.join(runtime, "scripts", "get-amd-fidelityfx.ps1")]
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

REPO_URL = "https://git.leonida.now/leonida/mandy.git"   # what a zip copy becomes a clone of: the default source
REPO_BRANCH = "main"
# The installed app's mod manager runs on the Python it carries (python_command); this is the last resort.
PYTHON_WINGET = ["install", "--id", "Python.Python.3.12", "-e", "--source", "winget", "--accept-package-agreements",
                 "--accept-source-agreements"]
GIT_WINGET = ["install", "--id", "Git.Git", "-e", "--source", "winget", "--silent", "--accept-package-agreements",
              "--accept-source-agreements"]


# Git and winget where Mandy Setup looks for them (tools/mandy_deps.py).
find_git = deps.find_git
find_winget = deps.find_winget


def _git(repo: str, *args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run([find_git() or "git", "-C", repo, *args], capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL, check=False, **kwargs)


# Git for Windows talks HTTPS through Windows' own TLS (schannel) by default. Antivirus HTTPS scanning, a VPN or a
# proxy can make it refuse the connection (SEC_E_INVALID_TOKEN, a failed handshake), and a PC that cannot reach the
# certificate's revocation list fails with CRYPT_E_NO_REVOCATION_CHECK. Each is retried once with a per-command
# option (`git -c`); the player's global Git configuration is never changed.
SCHANNEL_OPENSSL = "http.sslBackend=openssl"
SCHANNEL_NO_REVOKE = "http.schannelCheckRevoke=false"
TLS_RETRY_NOTES = {
    SCHANNEL_OPENSSL: "Windows TLS (schannel) refused the connection: retried with Git's own TLS (OpenSSL)",
    SCHANNEL_NO_REVOKE: "Windows TLS (schannel) could not check the certificate's revocation: retried without that "
                        "check",
}
REVOCATION_MARKERS = ("crypt_e_no_revocation_check", "crypt_e_revocation_offline", "0x80092012", "0x80092013",
                      "revocation")


def tls_retry_option(output: str) -> str | None:
    """The `git -c` option a failed network command is retried with once, from Git's error text: the revocation
    check off for schannel's CRYPT_E_NO_REVOCATION_CHECK, Git's own TLS (OpenSSL) for any other schannel error, None
    for everything else (no retry)."""
    low = (output or "").lower()
    if "schannel" not in low and "crypt_e_" not in low:
        return None
    if any(marker in low for marker in REVOCATION_MARKERS):
        return SCHANNEL_NO_REVOKE
    return SCHANNEL_OPENSSL if "schannel" in low else None


def tls_retry(run, args, log=print) -> subprocess.CompletedProcess:
    """Runs a network git command (`run(args)`: the arguments after `git` or `git -C repo`) and, when it failed on
    Windows' TLS (tls_retry_option), runs it once more with `-c <option>` in front, saying so in one line. Once only:
    the retry's result is returned as it is, with the antivirus/VPN hint logged when it failed on schannel again."""
    done = run(tuple(args))
    if done.returncode == 0:
        return done
    option = tls_retry_option((done.stderr or "") + (done.stdout or ""))
    if option is None:
        return done
    log(TLS_RETRY_NOTES[option])
    again = run(("-c", option, *args))
    if again.returncode != 0 and tls_retry_option((again.stderr or "") + (again.stdout or "")):
        log(tls_blocked_hint())
    return again


def git_network(git, repo: str, *args: str, **kw) -> subprocess.CompletedProcess:
    """`git(repo, *args)` for a command that talks to the server (fetch, pull, ls-remote): tls_retry around it."""
    return tls_retry(lambda a: git(repo, *a, **kw), args, log=lambda line: print(line, flush=True))


def tls_blocked_hint() -> str:
    """What to try when Windows' TLS refused Git's connection even after the retry."""
    return t("Your antivirus's HTTPS/web scanning, a VPN or a proxy may be blocking Git: turn it off for a moment and "
             "try again.")


# What git or an HTTP server answers when the update source itself is gone (taken down, deleted, made private): no
# retry helps, the player is told calmly and pointed at Settings > Mandy repository. Network trouble (offline, DNS,
# a timeout) is told apart: it passes once the PC is back online.
SOURCE_GONE_MARKERS = ("repository unavailable", "dmca", "repository not found", "returned error: 403",
                       "returned error: 404", "returned error: 451", "does not appear to be a git repository")
NETWORK_MARKERS = ("could not resolve host", "failed to connect", "network is unreachable", "connection refused",
                   "unable to access", "no route to host", "getaddrinfo failed", "temporary failure in name resolution")
# An overloaded or briefly broken server: a temporary problem, never "gone". The check runs again at the next start
# or on Check now; nothing retries in a loop.
BUSY_MARKERS = ("expected flush after ref listing", "rpc failed", "early eof", "unexpected disconnect",
                "returned error: 429", "returned error: 500", "returned error: 502", "returned error: 503",
                "returned error: 504", "timed out", "connection was reset", "connection reset", "reset by peer")
GONE_HTTP_CODES = (403, 404, 451)
BUSY_HTTP_CODES = (429, 500, 502, 503, 504)


def source_gone(text: str) -> bool:
    """Whether git's or a download's error text says the update source is gone (SOURCE_GONE_MARKERS)."""
    low = (text or "").lower()
    return any(marker in low for marker in SOURCE_GONE_MARKERS)


def server_busy(text: str) -> bool:
    """Whether the error text is a temporary server problem (BUSY_MARKERS): overloaded, timed out, cut off."""
    low = (text or "").lower()
    return not source_gone(text) and any(marker in low for marker in BUSY_MARKERS)


def network_trouble(text: str) -> bool:
    """Whether the error text is a network problem (NETWORK_MARKERS) rather than a source that is gone or busy."""
    low = (text or "").lower()
    return not source_gone(text) and not server_busy(text) and any(marker in low for marker in NETWORK_MARKERS)


def classify_failure(detail: str) -> dict:
    """An update check's failure as a status: "gone" (the source is unavailable), "offline" (no connection) or
    "error" (anything else, `detail` kept for the log)."""
    detail = (detail or "").strip()[:300]
    if source_gone(detail):
        return {"kind": "gone", "behind": 0, "detail": detail}
    if server_busy(detail):
        return {"kind": "busy", "behind": 0, "detail": detail}
    if network_trouble(detail):
        return {"kind": "offline", "behind": 0, "detail": detail}
    return {"kind": "error", "behind": 0, "detail": detail}


def download_failure(exc: BaseException) -> str:
    """The first start's or a zip update's download error as "gone", "offline" or "error": an HTTP 403, 404 or 451
    is a source that is gone; a URLError (no answer) is the network."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in GONE_HTTP_CODES:
        return "gone"
    if isinstance(code, int) and code in BUSY_HTTP_CODES:
        return "busy"
    if isinstance(exc, urllib.error.HTTPError):
        return "error"
    reason = getattr(exc, "reason", None)
    if isinstance(exc, (TimeoutError, ConnectionResetError)) or isinstance(reason, (TimeoutError, ConnectionResetError)):
        return "busy"
    if isinstance(exc, (urllib.error.URLError, ConnectionError)):
        return "offline"
    return classify_failure(str(exc))["kind"]


def check_due(seen: dict | None, manual: bool) -> bool:
    """Whether an update check runs: always when the player pressed Check now; an automatic one (at start, after an
    update) not while the last answer was a source that is gone, so the launcher never retries it in a loop."""
    return manual or (seen or {}).get("kind") != "gone"


# The automatic checks while the window is open (auto_check_due): every 30 minutes, 2 hours after a failed one (no
# connection, server busy, any error), and when the window comes back to the front 10 minutes or more after the
# last one. Never while a game or an update runs, never against a source that is gone; none of them updates.
AUTO_CHECK_EVERY = 30 * 60
AUTO_CHECK_AFTER_FAILURE = 2 * 60 * 60
AUTO_CHECK_ON_FOCUS = 10 * 60
AUTO_CHECK_TICK_MS = 60 * 1000   # how often the window asks auto_check_due
FAILED_CHECKS = ("error", "offline", "busy")


def auto_check_due(now: float, last_check: float | None, seen: dict | None, running: bool, checking: bool,
                   enabled: bool = True, focus: bool = False) -> bool:
    """Whether an automatic update check runs now (the window's timer, or `focus`: it came back to the front).
    `last_check` is when the last answer came (time.time(), None before the first); `seen` that answer. Off with the
    check_updates setting, while a game or an update runs (`running`) or a check runs, and while the source is gone
    (check_due); after a failed check the next waits AUTO_CHECK_AFTER_FAILURE, so a PC offline is not asked every
    30 minutes."""
    if not enabled or running or checking or not check_due(seen, False):
        return False
    if last_check is None:
        return True
    elapsed = now - last_check
    if (seen or {}).get("kind") in FAILED_CHECKS:
        return elapsed >= AUTO_CHECK_AFTER_FAILURE
    return elapsed >= (AUTO_CHECK_ON_FOCUS if focus else AUTO_CHECK_EVERY)


class GitCloneFailed(OSError):
    """The first start's git clone failed: its text is the tail of Git's own output (git_error_detail reads it)."""


GIT_DETAIL_MAX = 120
# Git's lines that say what it was doing, not what went wrong: never the detail shown to the player.
GIT_NOISE_PREFIXES = ("cloning into", "remote:", "receiving objects", "resolving deltas", "updating files",
                      "hint:", "warning:")


def scrub_user_text(text: str, home: str | None = None) -> str:
    """A text shown or logged without the player's private parts: credentials in a URL (user:pass@ or a token@) are
    dropped, the home folder becomes ~ and another C:\\Users\\<name> (or /home/<name>, /Users/<name>) loses its name."""
    text = re.sub(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/@\s'\"]+@", r"\1", text or "")
    home = home if home is not None else os.path.expanduser("~")
    if home and len(home) > 3:
        for form in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
            text = re.sub(re.escape(form), "~", text, flags=re.IGNORECASE)
    text = re.sub(r"(?i)([a-z]:[\\/]+users[\\/]+)[^\\/\s'\"]+", r"\1…", text)
    return re.sub(r"(?<![\w.])(/home/|/Users/)[^/\s'\"]+", r"\1…", text)


def git_error_detail(output: str, home: str | None = None) -> str:
    """The last meaningful line of Git's own error output, for the player: what it said went wrong ("Could not
    resolve host: …", "Failed to connect to … port 443", "SSL certificate problem: …"), without its "fatal:" prefix
    or the "unable to access '<url>':" in front, scrubbed (scrub_user_text) and at most GIT_DETAIL_MAX characters.
    Empty when Git said nothing useful."""
    for raw in reversed((output or "").replace("\r", "\n").splitlines()):
        line = raw.strip()
        if not line or line.lower().startswith(GIT_NOISE_PREFIXES):
            continue
        line = re.sub(r"^(fatal|error):\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^unable to access '[^']*':\s*", "", line, flags=re.IGNORECASE)
        line = scrub_user_text(line, home).strip()
        if not line:
            continue
        if len(line) > GIT_DETAIL_MAX:
            line = line[:GIT_DETAIL_MAX - 1].rstrip() + "…"
        return line
    return ""


def git_error_hint(detail: str) -> str:
    """One line of what to try for a Git error the player can fix on their side, or "": a name that does not
    resolve is most often the DNS, a VPN or a proxy."""
    if "could not resolve host" in (detail or "").lower():
        return t("The address could not be found: try another DNS (such as 1.1.1.1), or turn off your VPN or proxy.")
    if tls_retry_option(detail):
        return tls_blocked_hint()
    return ""


def download_error_text(exc: BaseException) -> str:
    """The first start's download error, told by kind (download_failure): a source that is gone, no connection, or
    the error itself. After a failed git clone (GitCloneFailed), a second line says what Git said (git_error_detail)
    and a third, for some errors, what to try (git_error_hint)."""
    kind = download_failure(exc)
    detail = git_error_detail(str(exc)) if isinstance(exc, GitCloneFailed) else ""
    if kind == "gone":
        text = t("The download source is unavailable. If the project announces a new address, set it in Settings > "
                 "Mandy repository; or use a Mandy folder you already have.")
    elif kind == "busy":
        text = busy_text()
    elif kind == "offline":
        text = t("No connection: the download could not start. Check your internet, then try again.")
    elif detail:
        text = t("The download failed.")
    else:
        return t("The download failed: {error}", error=scrub_user_text(str(exc)))
    if detail:
        text += "\n" + t("Git said: {detail}", detail=detail)
        hint = git_error_hint(detail)
        if hint:
            text += "\n" + hint
    return text


def update_status(repo: str = REPO, git=_git, fetch: bool = True, branch: str | None = None) -> dict:
    """Whether this copy can be updated, how far behind it is and what the new commits are.

    `kind` is "zip" (no .git: downloaded as an archive), "nogit" (git is not installed), "noupstream" (the branch
    follows nothing), "error" (the fetch failed, `detail` says why), "behind" (`behind` new commits upstream) or
    "current". A "behind" status also has `changes` (parse_changes: what the new first-parent commits are, newest
    first; empty when git log failed). `git` runs `git -C repo <args>` and returns a CompletedProcess (replaced in the
    tests).
    """
    if not os.path.exists(os.path.join(repo, ".git")):
        return {"kind": "zip", "behind": 0}
    try:
        if branch:
            current = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
            if current.returncode == 0 and current.stdout.strip() != branch:
                # Another branch chosen in the settings: Update Mandy moves the copy there if origin has it.
                found = git_network(git, repo, "ls-remote", "--heads", "origin", branch)
                if found.returncode != 0:
                    return classify_failure(found.stderr or found.stdout)
                if not found.stdout.strip():
                    return {"kind": "error", "behind": 0, "detail": f"the repository has no branch {branch}"}
                return {"kind": "switch", "behind": 1, "branch": branch}
        if git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}").returncode != 0:
            return {"kind": "noupstream", "behind": 0}
        if fetch:
            done = git_network(git, repo, "fetch", "--quiet")
            if done.returncode != 0:
                return classify_failure(done.stderr or done.stdout)
        # First-parent only: one per pull request merged (or commit pushed) on the followed branch, the same as the
        # lines of "what is new", not every commit inside each pull request.
        count = git(repo, "rev-list", "--first-parent", "--count", "HEAD..@{u}")
        if count.returncode == 0 and count.stdout.strip().isdigit() and int(count.stdout.strip()):
            log = git(repo, "log", "--first-parent", "-n", str(CHANGES_READ), "--format=%h%x1f%s%x1f%b%x1e",
                      "HEAD..@{u}")
            changes = parse_changes(log.stdout) if log.returncode == 0 else []
        else:
            changes = []
    except FileNotFoundError:
        return {"kind": "nogit", "behind": 0}
    except subprocess.TimeoutExpired:
        return {"kind": "busy", "behind": 0, "detail": "git took too long"}
    if count.returncode != 0 or not count.stdout.strip().isdigit():
        return {"kind": "error", "behind": 0, "detail": (count.stderr or count.stdout).strip()[:300]}
    behind = int(count.stdout.strip())
    if behind:
        return {"kind": "behind", "behind": behind, "changes": changes}
    return {"kind": "current", "behind": 0}


CHANGES_READ = 50   # first-parent commits read for "what is new"
MERGE_SUBJECT = re.compile(r"^Merge pull request #(\d+) from \S+")


def parse_changes(text: str) -> list[dict]:
    """The new commits from `git log --first-parent --format=%h%x1f%s%x1f%b%x1e`, newest first, as {title, pr, hash}.
    A merge of a pull request ("Merge pull request #N from owner/branch") is named by the first line of its body, the
    pull request's title, with pr = N; any other commit by its subject, pr = None."""
    changes = []
    for record in text.split("\x1e"):
        record = record.strip("\r\n")
        if not record.strip():
            continue
        parts = record.split("\x1f")
        if len(parts) < 2:
            continue
        commit, subject = parts[0].strip(), parts[1].strip()
        body = parts[2] if len(parts) > 2 else ""
        title, pr = subject, None
        merge = MERGE_SUBJECT.match(subject)
        if merge:
            pr = int(merge.group(1))
            lines = [line.strip() for line in body.splitlines() if line.strip()]
            if lines:
                title = lines[0]
        changes.append({"title": title, "pr": pr, "hash": commit})
    return changes


def change_line(change: dict, limit: int = 70) -> str:
    """One line of "what is new": "#3097 Compare on the sender thread", cut with an ellipsis past `limit`."""
    text = (f"#{change['pr']} " if change.get("pr") else "") + change.get("title", "")
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "\u2026"


# The launcher's own files: an update that changes one restarts the launcher (launcher_files_changed).
LAUNCHER_FILES = ("tools/leonida_launcher.py", "tools/launcher_i18n/", "tools/mandy_deps.py",
                  "tools/bug_report_info.py", "tools/leonida_mods.py", "tools/leonida_saves.py", "Launcher.bat")
# The line --update prints when it changed one of them; the window restarts once the update is over.
LAUNCHER_UPDATED = "@@launcher-updated"


def launcher_files_changed(paths) -> bool:
    """Whether one of `paths` (repository-relative, as git prints them) is one of the launcher's own files."""
    for path in paths:
        path = path.strip().replace("\\", "/")
        if any(path == f or (f.endswith("/") and path.startswith(f)) for f in LAUNCHER_FILES):
            return True
    return False


def restart_due(updated: bool, code: int, game_running: bool) -> bool:
    """After Update Mandy: start the launcher again when the update changed its own files, succeeded and no game
    runs. From source and in the installed app alike: Mandy.exe started again runs the repository's new launcher
    (hand_over)."""
    return updated and code == 0 and not game_running


def launcher_fingerprint(repo: str, git=_git) -> dict:
    """What the window notes before Update Mandy starts, to see afterwards whether the update changed the launcher
    without counting on the update's output (launcher_changed): HEAD, and a hash of the launcher's own files as they
    are on disk (a zip copy has no HEAD)."""
    import hashlib
    head = ""
    if os.path.exists(os.path.join(repo, ".git")):
        try:
            done = git(repo, "rev-parse", "HEAD")
            head = done.stdout.strip() if done.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            head = ""
    digest = hashlib.sha256()
    for name in LAUNCHER_FILES:
        path = os.path.join(repo, *name.rstrip("/").split("/"))
        files = [os.path.join(path, f) for f in sorted(os.listdir(path))] if os.path.isdir(path) else [path]
        for file in files:
            try:
                with open(file, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            digest.update(os.path.relpath(file, repo).replace("\\", "/").encode("utf-8") + b"\0")
            digest.update(hashlib.sha256(data).digest())
    return {"head": head, "files": digest.hexdigest()}


def launcher_changed(repo: str, before: dict | None, git=_git) -> bool:
    """Whether the launcher's own files changed since `before` (launcher_fingerprint, taken when the update started):
    their hash on disk differs, or HEAD moved and `git diff --name-only` names one of them. The window decides the
    restart from this, so an update whose output never reached it (an installed app's child without a console) or
    that stopped after git had moved the copy (a failed runtime build) still restarts the launcher."""
    if not before:
        return False
    after = launcher_fingerprint(repo, git)
    if after["files"] != before.get("files"):
        return True
    old, new = before.get("head") or "", after["head"]
    if not old or not new or old == new:
        return False
    try:
        names = git(repo, "diff", "--name-only", old, new)
    except (OSError, subprocess.SubprocessError):
        return False
    return names.returncode == 0 and launcher_files_changed(names.stdout.splitlines())


def update_restart(updated: bool, code: int, game_running: bool) -> str:
    """What the window does once Update Mandy is over: "restart" (the launcher's files changed and the update
    succeeded), "ask" (they changed, then the update stopped with an error, a failed runtime build for one: the window
    runs old code over new files, so it offers the restart and keeps the output on screen until the player answers)
    or "" (nothing of the launcher changed, or a game runs)."""
    if restart_due(updated, code, game_running):
        return "restart"
    return "ask" if updated and not game_running else ""


def repo_url_problem(url: str) -> str:
    """What is wrong with `url` as the repository Update Mandy follows ("" = nothing; empty = the default one). Any
    host: https://host/owner/name(.git), ssh://, git://, or git@host:owner/name; never a user name or password in an
    https address, never spaces."""
    url = (url or "").strip()
    if not url:
        return ""
    if any(c.isspace() for c in url):
        return "The address has spaces."
    m = re.match(r"^(https|ssh|git)://([^/]+)(/.+)$", url)
    if m:
        if "@" in m.group(2) and m.group(1) == "https":
            return "The address holds a user name or password: give the repository's plain address."
        if "/" not in m.group(3).strip("/"):
            return "Give the repository's full address, like https://host/owner/name."
        return ""
    if re.match(r"^git@[A-Za-z0-9.-]+:[^\s]+/[^\s]+$", url):
        return ""
    return "Give an https, ssh or git address, like https://host/owner/name."


DEFAULT_REPO = "https://git.leonida.now/leonida/mandy"   # what the Repository setting shows and Reset brings back
# The project's earlier homes on GitHub (both taken down): a clone still following one of them, with no address of
# the player's own set, is moved to DEFAULT_REPO (migrate_origin).
OLD_DEFAULT_REPOS = ("https://github.com/ProjectLeonida/mandy", "https://github.com/OreoFR/leonida")
MOVED_LINE = "Update source moved to git.leonida.now"


def plain_repo(url: str) -> str:
    """`url` without spaces, a trailing slash or .git, lower-cased host: two spellings of one repository compare equal."""
    url = (url or "").strip().rstrip("/")
    if url.endswith(".git"):
        url = url[:-4]
    m = re.match(r"^([a-z]+://)([^/]+)(.*)$", url)
    return (m.group(1) + m.group(2).lower() + m.group(3)) if m else url


def is_default_repo(url: str) -> bool:
    """Whether `url` is the default repository (empty counts as it)."""
    return not (url or "").strip() or plain_repo(url) == plain_repo(DEFAULT_REPO) or is_old_default(url)


def is_old_default(url: str) -> bool:
    """Whether `url` is one of the project's earlier homes (OLD_DEFAULT_REPOS)."""
    return bool((url or "").strip()) and plain_repo(url) in {plain_repo(u) for u in OLD_DEFAULT_REPOS}


def source_url(settings: dict) -> str:
    """The repository Update Mandy and the first download use: the setting when it is a valid other address, else the
    default one (REPO_URL)."""
    url = (settings.get("repo_url") or "").strip()
    return url if url and not is_default_repo(url) and not repo_url_problem(url) else REPO_URL


def branch_problem(name: str) -> str:
    """What is wrong with `name` as the branch Update Mandy follows ("" = nothing; empty = main): a git ref name, so no
    spaces, no "..", no leading "-", none of ~^:?*[\\ and no empty part."""
    name = (name or "").strip()
    if not name:
        return ""
    if (any(c.isspace() for c in name) or ".." in name or name.startswith("-") or name.startswith("/")
            or name.endswith("/") or name.endswith(".") or name.endswith(".lock") or "//" in name or "@{" in name
            or any(c in name for c in "~^:?*[\\")):
        return "The branch is not a valid git branch name (no spaces, no .., not starting with -)."
    return ""


def source_branch(settings: dict) -> str:
    """The branch Update Mandy and the first download use: the setting when valid, else main (REPO_BRANCH)."""
    name = (settings.get("repo_branch") or "").strip()
    return name if name and not branch_problem(name) else REPO_BRANCH


def chosen_branch(settings: dict) -> str | None:
    """The branch Update Mandy moves the copy to, or None to leave the copy's branch alone (the setting is empty: a
    player who never touched it, a developer on a work branch)."""
    name = (settings.get("repo_branch") or "").strip()
    return name if name and not branch_problem(name) else None


def shown_problem(text: str) -> str:
    """repo_url_problem's, branch_problem's and set_origin's English messages in the window's language (each one a
    literal t() call, so the translation files carry them); anything else (git's own words) as it is."""
    return {
        "The address has spaces.": t("The address has spaces."),
        "The address holds a user name or password: give the repository's plain address.":
            t("The address holds a user name or password: give the repository's plain address."),
        "Give the repository's full address, like https://host/owner/name.":
            t("Give the repository's full address, like https://host/owner/name."),
        "Give an https, ssh or git address, like https://host/owner/name.":
            t("Give an https, ssh or git address, like https://host/owner/name."),
        "The branch is not a valid git branch name (no spaces, no .., not starting with -).":
            t("The branch is not a valid git branch name (no spaces, no .., not starting with -)."),
        "This copy is not a git clone yet: the next Update Mandy makes it one from that address.":
            t("This copy is not a git clone yet: the next Update Mandy makes it one from that address."),
        ZIP_NEEDS_GIT: t("Downloading without Git works from GitHub, GitLab, Codeberg, Gitea or Forgejo only: install "
                         "Git (the Missing banner on the Play page) and try again."),
    }.get(text, text)


def stored_branch(old: str, new: str) -> str:
    """What Save keeps for the branch: "" while it is main and was never set (nothing changes for that player), the
    name otherwise; main after another branch is kept as "main", so the next Update Mandy moves the copy back."""
    new = (new or "").strip()
    if not new or new == REPO_BRANCH:
        return REPO_BRANCH if (old or "").strip() and old.strip() != REPO_BRANCH else ("" if not old else old)
    return new


def followed_branch(settings: dict, channel: str = "main") -> str | None:
    """The branch Update Mandy and the update check follow in the copy in use: beta in the beta copy, the Repository
    setting's (chosen_branch) in the main copy."""
    return BETA_BRANCH if channel == "beta" else chosen_branch(settings)


def custom_branch(name: str) -> str | None:
    """A branch typed in Settings that is neither main nor beta (a test branch support puts a player on), when valid;
    None otherwise. Only the main copy follows one: the beta copy always follows beta."""
    name = (name or "").strip()
    return name if name and not branch_problem(name) and name not in (REPO_BRANCH, BETA_BRANCH) else None


def beta_custom_plan(channel: str, name: str) -> dict | None:
    """On beta, a custom branch typed in Settings (Save, or Update Mandy with the field changed): the launcher asks,
    then switches to the main copy and moves it to that branch. `changes` are the saved settings: the main copy in
    use, the branch it follows, and `update_on_start` so the restarted launcher runs the normal Update Mandy (backup
    branch, refused over local changes). None when nothing is to switch (on main, empty, main, beta, invalid)."""
    branch = custom_branch(name)
    if channel != "beta" or not branch:
        return None
    return {"action": "main_custom", "confirm": True, "then": "restart",
            "changes": {"channel": "main", "repo_branch": branch, "update_on_start": branch}}


def custom_switch_text(branch: str) -> str:
    """The question before beta_custom_plan's switch (one short paragraph)."""
    return t("You are on beta, which always follows beta. To follow {branch}, Mandy switches to the main copy and "
             "moves it to {branch} (the normal Update Mandy: a backup branch first, never over local changes). Your "
             "saves are not touched. Pick main or beta in the branch menu (bottom left) to go back.\n\nContinue?",
             branch=branch)


def start_update_due(settings: dict, channel: str) -> str | None:
    """The branch the launcher updates the main copy to once it started (beta_custom_plan's switch), or None: only
    on the main copy, and only while Settings still names that branch."""
    pending = (settings.get("update_on_start") or "").strip()
    return pending if pending and channel != "beta" and chosen_branch(settings) == pending else None


def main_label(settings: dict) -> str:
    """What the branch menu calls the main copy: main, or the other branch set in Settings for it (a custom setup)."""
    name = chosen_branch(settings)
    return name if name and name != REPO_BRANCH else REPO_BRANCH


def branch_menu(settings: dict, channel: str) -> tuple[str, list[str]]:
    """The status corner's branch menu: (the value shown, the choices). main and beta, plus the main copy's own branch
    when Settings names another one; no network call."""
    label = main_label(settings)
    current = BETA_BRANCH if channel == "beta" else label
    choices = [REPO_BRANCH, BETA_BRANCH] + ([label] if label not in (REPO_BRANCH, BETA_BRANCH) else [])
    return current, choices


def branch_menu_rows(settings: dict, channel: str) -> list[dict]:
    """The branch popup's lines, in order: {"value", "help" (a grey line under it, "" for none), "active" (the value
    shown, which gets the check mark), "beta" (drawn in the beta accent)}."""
    current, choices = branch_menu(settings, channel)
    return [{"value": value, "help": t("changes under test") if value == BETA_BRANCH else "",
             "active": value == current, "beta": value == BETA_BRANCH} for value in choices]


def menu_step(index: int, delta: int, count: int) -> int:
    """The popup's highlighted line after Up (-1) or Down (+1), wrapping; the first line from none (-1)."""
    if count <= 0:
        return -1
    if index < 0:
        return 0 if delta > 0 else count - 1
    return (index + delta) % count


def branch_menu_plan(settings: dict, channel: str, choice: str, beta_present: bool) -> dict:
    """What picking `choice` in the branch menu does: {"action", "confirm", "changes"}. `changes` are the settings it
    writes (the same keys the Settings page and the next start read). Actions: "none"; "clone" (first beta: download
    the beta copy, then restart on it); "beta" (restart on the beta copy); "main" (restart on the main copy);
    "main_update" (the main copy follows main again instead of its custom branch: the normal Update Mandy). Only a
    move to beta asks first."""
    current, choices = branch_menu(settings, channel)
    if choice == current or choice not in choices:
        return {"action": "none", "confirm": False, "changes": {}, "then": None}
    if choice == BETA_BRANCH:
        if beta_present:
            return {"action": "beta", "confirm": True, "changes": {"channel": BETA_BRANCH}, "then": "restart"}
        # The channel is written once the download succeeded (finish_beta_clone).
        return {"action": "clone", "confirm": True, "changes": {}, "then": "clone"}
    if choice == REPO_BRANCH and main_label(settings) != REPO_BRANCH:
        return {"action": "main_update", "confirm": False,
                "changes": {"channel": "main",
                            "repo_branch": stored_branch(settings.get("repo_branch", ""), REPO_BRANCH)},
                "then": "update" if channel != "beta" else "restart"}
    if choice == main_label(settings) != REPO_BRANCH:
        # From beta to the main copy's custom branch: the restarted launcher moves the copy to it (start_update_due).
        return {"action": "main", "confirm": False, "changes": {"channel": "main", "update_on_start": choice},
                "then": "restart"}
    return {"action": "main", "confirm": False, "changes": {"channel": "main"}, "then": "restart"}


def apply_branch_plan(plan: dict, write, update, restart, clone) -> str | None:
    """Carries out branch_menu_plan's answer (after its question, when it has one): the settings written first
    (`write(changes)`), then the normal Update Mandy (`update()`), a restart on the other copy (`restart()`) or the
    beta copy's first download (`clone()`). Returns what ran."""
    then = plan.get("then")
    if plan.get("changes"):
        write(dict(plan["changes"]))
    {"update": update, "restart": restart, "clone": clone}.get(then, lambda: None)()
    return then


def beta_confirm_text(action: str, folder: str) -> str:
    """The question before moving to beta (one short paragraph): the download is named the first time."""
    if action == "clone":
        return t("Beta is main plus changes still under test, so it may be less stable. Mandy downloads a second "
                 "copy into {folder} (about the size of this one) and builds it at the first PLAY; your main copy "
                 "and your saves are not touched. Report problems with Copy my info, which says beta. You can go back "
                 "to main here at any time.", folder=folder)
    return t("Beta is main plus changes still under test, so it may be less stable. Your main copy and your saves "
             "are not touched. Report problems with Copy my info, which says beta. You can go back to main here at any "
             "time.")


def beta_built_line(repo: str) -> str:
    """BETA.md's "Built on ... from main at ..." line, as plain text ("" without the file or the line)."""
    try:
        with open(os.path.join(repo, BETA_FILE), encoding="utf-8", errors="replace") as f:
            for line in f:
                if "Built on" in line:
                    text = re.sub(r"[`*_#>]", "", line).strip(" -\t\r\n")
                    return re.sub(r"\s+", " ", text)[:200]
    except OSError:
        pass
    return ""


def seed_beta_copy(main: str, beta: str) -> list[str]:
    """Copies the main copy's own untracked choices the beta copy has not got yet (the F1 menu's settings, the game
    folder make_game.py wrote): the first beta start feels like the player's. Returns what it copied."""
    copied = []
    for parts in (("d3d12", "leonida-settings.txt"), ("game_path.txt",)):
        source, target = os.path.join(main, *parts), os.path.join(beta, *parts)
        if os.path.isfile(source) and not os.path.exists(target):
            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(source, target)
                copied.append("/".join(parts))
            except OSError:
                pass
    return copied


def origin_change_due(old: str, new: str) -> bool:
    """Whether Save points origin somewhere: only when the setting changed and one side is another repository than the
    default. A player who never touches it, or keeps the default, never gets a set-url."""
    if is_default_repo(old) and is_default_repo(new):
        return False
    return plain_repo(old or DEFAULT_REPO) != plain_repo(new or DEFAULT_REPO)


# Hosts known to run Gitea or Forgejo (their archive address is /archive/<branch>.zip), the project's own included.
GITEA_HOSTS = ("codeberg.org", "git.leonida.now")


def gitea_probe(host: str, timeout: float = 5) -> bool:
    """Whether `host` answers Gitea's and Forgejo's /api/v1/version (an unknown host's archive address)."""
    try:
        request = urllib.request.Request(f"https://{host}/api/v1/version", headers={"User-Agent": "Mandy-Launcher"})
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return answer.status == 200 and b'"version"' in answer.read(512)
    except (OSError, ValueError):
        return False


def archive_url(url: str, branch: str = REPO_BRANCH, probe=None) -> str:
    """The branch's zip on the repository's host, for a download without Git ("" when the host is not one whose
    archive address is known): GitHub, GitLab, and Gitea / Forgejo / Codeberg. `probe(host)` (gitea_probe), when
    given, asks an unknown host whether it serves Gitea's or Forgejo's API, which then gives the same address form."""
    base = plain_repo(url)
    m = re.match(r"^https://([^/]+)/(.+)$", base)
    if not m:
        return ""
    host, path = m.group(1), m.group(2)
    name = path.rsplit("/", 1)[-1]
    if host == "github.com":
        return f"{base}/archive/refs/heads/{branch}.zip"
    if host == "gitlab.com" or "gitlab" in host:
        return f"{base}/-/archive/{branch}/{name}-{branch}.zip"
    if host in GITEA_HOSTS or "gitea" in host or "forgejo" in host:
        return f"{base}/archive/{branch}.zip"
    if probe is not None and probe(host):
        return f"{base}/archive/{branch}.zip"
    return ""


ZIP_NEEDS_GIT = ("Downloading without Git works from GitHub, GitLab, Codeberg, Gitea or Forgejo only: install Git (the "
                 "Missing banner on the Play page) and try again.")


def set_origin(repo: str, url: str, git=_git) -> tuple[bool, str]:
    """Points the clone's origin at `url` (git remote set-url origin), the only remote touched; (done, message)."""
    if not os.path.exists(os.path.join(repo, ".git")):
        return False, "This copy is not a git clone yet: the next Update Mandy makes it one from that address."
    current = git(repo, "remote", "get-url", "origin")
    if current.returncode == 0 and plain_repo(current.stdout.strip()) == plain_repo(url):
        return True, ""
    verb = ("set-url",) if current.returncode == 0 else ("add",)
    done = git(repo, "remote", *verb, "origin", url)
    if done.returncode != 0:
        return False, (done.stderr or done.stdout).strip()[:300]
    return True, ""


def migrate_origin(repo: str, custom: str = "", git=_git) -> str:
    """Moves a clone that still follows one of the project's earlier homes (OLD_DEFAULT_REPOS) to DEFAULT_REPO, when
    the player set no address of their own (`custom`, the Repository setting); returns MOVED_LINE when it did, ""
    otherwise. A player's own address is never touched; the move is made even while the new host is busy."""
    if (custom or "").strip() and not is_default_repo(custom):
        return ""
    if not os.path.exists(os.path.join(repo, ".git")):
        return ""
    try:
        current = git(repo, "remote", "get-url", "origin")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""
    if current.returncode != 0 or not is_old_default(current.stdout.strip()):
        return ""
    done = git(repo, "remote", "set-url", "origin", REPO_URL)
    return MOVED_LINE if done.returncode == 0 else ""


def origin_url(repo: str = REPO, git=_git) -> str:
    """The clone's origin address, "" when there is none (a zip copy, no Git)."""
    if not os.path.exists(os.path.join(repo, ".git")) or find_git() is None:
        return ""
    try:
        done = git(repo, "remote", "get-url", "origin")
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def update_note(status: dict) -> str:
    """The line the launcher shows for an update status ("" when there is nothing to say)."""
    kind = status.get("kind")
    if kind == "behind":
        return t("Update available: {n} new commit(s): the Update button, or Tools > Update Mandy.",
                 n=status["behind"])
    if kind == "switch":
        return t("Update Mandy moves this copy to the branch {branch}.", branch=status.get("branch", ""))
    if kind == "zip":
        return t("This copy was downloaded as a zip: Update Mandy turns it into a git copy that updates itself.")
    if kind == "nogit":
        return t("Git is not installed: the launcher cannot check for updates.")
    if kind == "gone":
        return gone_text()
    if kind == "busy":
        return busy_text()
    if kind == "offline":
        return t("No connection: the launcher could not reach the update source. Check your internet, then press "
                 "Check now.")
    if kind == "error":
        return t("Could not check for updates: {detail}", detail=status.get("detail") or "git failed")
    return ""


def busy_text() -> str:
    """The calm line for an update server that is overloaded or briefly down (server_busy): try again later."""
    return t("The update server is busy, try again in a moment. Your game stays playable.")


def gone_text() -> str:
    """The calm line for an update source that is gone (source_gone): the game stays playable, and where to set a
    new address if the project announces one. No replacement address is ever built in."""
    return t("The update source is unavailable. Your game stays playable. If the project announces a new address, "
             "set it in Settings > Mandy repository.")


def update_command(repo: str = REPO, install_git: bool = False) -> list[str]:
    """The Update button's command: this file's own --update (git pull --ff-only, then a rebuild if d3d12/ moved),
    so its output streams into the launcher like the other tools. `install_git`: the window asked already."""
    command = launcher_command("--update", repo)
    return command + ["--install-git"] if install_git else command


def launcher_command(*args: str, frozen: bool = FROZEN, executable: str | None = None) -> list[str]:
    """This launcher run again with `args`: the installed app's exe itself, or Python with this file."""
    executable = executable or sys.executable
    if frozen:
        return [executable, *args]
    return [executable, "-I", os.path.abspath(__file__), *args]


# The installed app's hidden mode that runs one of the repository's Python tools with the Python it carries.
RUN_PYTHON = "--run-python"


def python_command(frozen: bool = FROZEN, which=shutil.which, executable: str | None = None,
                   bundled: bool = True) -> list[str] | None:
    """A Python to run one of the repository's tools (the mod manager) with: this launcher's own from source; in the
    installed app the Python it carries (Mandy.exe --run-python), else the PC's (python, else the py launcher), or
    None when there is none."""
    if not frozen:
        return [sys.executable, "-I"]
    if bundled:
        return [executable or sys.executable, RUN_PYTHON, "-I"]
    found = which("python")
    if found:
        return [found, "-I"]
    found = which("py")
    return [found, "-3", "-I"] if found else None


def tool_python_env(frozen: bool = FROZEN, executable: str | None = None) -> dict:
    """LEONIDA_PYTHON for the start scripts: the program and first arguments (a JSON list) that run a Python tool
    (play-nvidia.ps1's button prompts, prompt_glyph_movies.py). Only the installed app sets it; the scripts take
    python or py otherwise."""
    if not frozen:
        return {}
    return {"LEONIDA_PYTHON": json.dumps([executable or sys.executable, RUN_PYTHON])}


def run_python(args: list[str]) -> int:
    """`Mandy.exe --run-python [-I] [-3] <script.py> [args...]`: the script run as __main__ with this Python, its
    sys.argv set as python would, the working folder left as it is. Returns its exit code."""
    import runpy
    while args and args[0] in ("-I", "-3", "-E", "-s"):
        args = args[1:]
    if not args:
        print("--run-python needs a script.", file=sys.stderr)
        return 2
    saved, saved_path = sys.argv, list(sys.path)
    sys.argv = list(args)
    sys.path.insert(0, os.path.dirname(os.path.abspath(args[0])))   # as python does: the script's siblings import
    try:
        runpy.run_path(args[0], run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    finally:
        sys.argv = saved
        sys.path[:] = saved_path
    return 0


def needed_bootstrap(launcher: str) -> int:
    """The MIN_BOOTSTRAP a launcher file declares, read without running it (1 when it says none or cannot be read)."""
    try:
        with open(launcher, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"^MIN_BOOTSTRAP\s*=\s*(\d+)", line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return 1


def host_bootstrap(environ=None) -> int:
    """The bootstrapper version of the installed app running this launcher (this file's own when not hosted)."""
    environ = os.environ if environ is None else environ
    try:
        return int(environ.get(HOST_VERSION_ENV) or BOOTSTRAP_VERSION)
    except ValueError:
        return BOOTSTRAP_VERSION


def repo_launcher(repo: str = REPO, frozen: bool = FROZEN, hosted: bool | None = None) -> str:
    """The repository's launcher the installed app hands over to: <repo>/tools/leonida_launcher.py when this is the
    app's own copy and the repository is set ("" otherwise: from source, already hosted, or before the first start's
    choice)."""
    hosted = HOSTED if hosted is None else hosted
    if not frozen or hosted or not is_mandy_repo(repo):
        return ""
    path = os.path.join(repo, "tools", "leonida_launcher.py")
    return path if os.path.isfile(path) else ""


def hand_over(launcher: str, argv: list[str], environ=None, run=None) -> int | None:
    """Runs the repository's launcher in this process, as python would run the file: __main__, its tools/ first on
    sys.path, the same arguments, the host's flags in the environment. Returns its exit code, or None when it could
    not start (the caller then runs the installed app's own copy, which says why)."""
    import runpy
    import traceback
    environ = os.environ if environ is None else environ
    run = run or runpy.run_path
    environ[HOST_ENV] = "frozen"
    environ[HOST_VERSION_ENV] = str(BOOTSTRAP_VERSION)
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [launcher, *argv[1:]]
    sys.path.insert(0, os.path.dirname(launcher))
    try:
        run(launcher, run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else (0 if code is None else 1)
    except Exception:
        traceback.print_exc()
        sys.argv, sys.path[:] = saved_argv, saved_path
        environ.pop(HOST_ENV, None)
        return None
    return 0


def releases_url(settings: dict) -> str:
    """Where a new Mandy Setup is: the update source's releases page."""
    return plain_repo(source_url(settings)) + "/releases"


# Set by main() when the installed app could not hand over: what its own copy says in the output at start.
BOOTSTRAP_NOTE: dict = {}


def install_git(windows: bool = WINDOWS, run=None, find=find_git, winget=find_winget) -> str | None:
    """Installs Git for Windows with winget (Windows may ask for permission) and returns git's program, or prints how
    to install it and returns None (no winget, Linux, macOS, or the install failed)."""
    found = find()
    if found:
        return found
    if not windows:
        print("Git is not installed: install it with your package manager (for example: sudo apt install git), "
              "then update again.", flush=True)
        return None
    program = winget()
    if program is None:
        print("Git is not installed and winget is not available: install Git from https://git-scm.com/download/win, "
              "then update again.", flush=True)
        return None
    print("Installing Git with winget (Windows may ask for permission) ...", flush=True)
    code = (run or subprocess.call)([program, *GIT_WINGET])
    found = find()
    if found is None:
        print(f"Git could not be installed (winget ended with code {code}): install it from "
              "https://git-scm.com/download/win, then update again.", flush=True)
        return None
    print(f"Git is installed: {found}", flush=True)
    return found


def zip_backup_dir(now: float | None = None) -> str:
    """Where a zip copy's files that differ from the repository are kept before they are replaced."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    return os.path.join(local_data_dir(), "Leonida", f"zip-copy-backup-{stamp}")


def _remove_tree(path: str) -> None:
    def writable(func, target, _exc):   # git's packs and objects are read-only on Windows
        os.chmod(target, stat.S_IWRITE)
        func(target)
    shutil.rmtree(path, onexc=writable)


def zip_collisions(repo: str, paths: list[str]) -> list[str]:
    """The local files and folders that would be lost writing the repository's `paths` over a zip copy: a folder where
    a tracked file goes, or a file (or link) where a tracked file's folder goes. git's checkout replaces those without a
    word, and the backup copies files only, so zip_to_clone stops before it when there is one (review of #3272)."""
    found: set[str] = set()
    for path in paths:
        parts = path.split("/")
        local = os.path.join(repo, *parts)
        if os.path.isdir(local) and not os.path.islink(local):
            found.add(path)
            continue
        for i in range(1, len(parts)):
            parent = os.path.join(repo, *parts[:i])
            if os.path.lexists(parent) and (os.path.islink(parent) or not os.path.isdir(parent)):
                found.add("/".join(parts[:i]))
                break
    return sorted(found)


def zip_to_clone(repo: str, git=_git, backup: str | None = None, url: str = REPO_URL,
                 branch: str = REPO_BRANCH) -> tuple[int, bool]:
    """Turns a copy downloaded as a zip into a clone of `url`'s `branch`, in place, and returns (exit code, whether a
    file under d3d12/ was replaced or added).

    git init, an origin remote, a fetch of the branch, a local branch following it, the index set to it with the files
    left as they are; then every tracked file that differs (the zip's older version or the player's own edit: they
    cannot be told apart) is copied to `backup`, and the branch's version is checked out over the tracked files. Files
    the repository does not track (builds, caches, settings) are not touched. A local folder where the branch has a
    file, or a file where it has a folder (zip_collisions), stops it before anything is written. Any failure removes the new .git, so the
    next start finds a zip copy again (one whose replaced files already match, if it got that far), never half a
    clone."""
    git_dir = os.path.join(repo, ".git")
    backup = backup or zip_backup_dir()

    def give_up(what: str, done: subprocess.CompletedProcess | None = None) -> tuple[int, bool]:
        detail = (done.stderr or done.stdout or "").strip()[:300] if done is not None else ""
        print(f"The update stopped: {what}" + (f" ({detail})" if detail else "") + ".", flush=True)
        try:
            if os.path.isdir(git_dir):
                _remove_tree(git_dir)
            print("This copy is a zip copy again: press Update Mandy to try again.", flush=True)
        except OSError as exc:
            print(f"The new .git folder could not be removed ({exc}): delete {git_dir} before trying again.",
                  flush=True)
        return ((done.returncode or 1) if done is not None else 1), False

    print("This copy was downloaded as a zip: making it a git copy of the repository, so it can update itself.",
          flush=True)
    replaced: list[str] = []
    try:
        for args, what in ((("init", "-q"), "git init failed"),
                           (("symbolic-ref", "HEAD", f"refs/heads/{branch}"), "git could not name the branch"),
                           (("remote", "add", "origin", url), "git could not add the repository")):
            done = git(repo, *args)
            if done.returncode != 0:
                return give_up(what, done)
        print(f"Downloading {url} ({branch}): a few minutes the first time ...", flush=True)
        done = git_network(git, repo, "fetch", "--quiet", "origin", branch, timeout=3600)
        if done.returncode != 0:
            if source_gone(done.stderr + done.stdout):
                print(gone_text(), flush=True)
            elif server_busy(done.stderr + done.stdout):
                print(busy_text(), flush=True)
            return give_up("the download failed", done)
        for args, what in ((("update-ref", f"refs/heads/{branch}", f"refs/remotes/origin/{branch}"),
                            "git could not make the branch"),
                           (("branch", "-q", f"--set-upstream-to=origin/{branch}", branch),
                            "git could not make the branch follow the repository's"),
                           (("reset", "-q"), "git could not read the files")):
            done = git(repo, *args, timeout=600)
            if done.returncode != 0:
                return give_up(what, done)
        # Tracked files that differ from the branch: changed (kept first) or missing (new in the repository).
        changed = git(repo, "diff", "--name-only", "-z", "--no-renames", "--diff-filter=MT", timeout=600)
        every = git(repo, "diff", "--name-only", "-z", "--no-renames", timeout=600)
        if changed.returncode != 0 or every.returncode != 0:
            return give_up("git could not compare the files", changed if changed.returncode else every)
        kept = [p for p in changed.stdout.split("\0") if p]
        replaced = [p for p in every.stdout.split("\0") if p]
        # A folder where the repository puts a file, or a file where it puts a folder: the checkout would replace it
        # and the backup (files only) would not have it. Stop first: nothing is changed, the copy stays a zip copy.
        blocked = zip_collisions(repo, replaced)
        if blocked:
            shown = ", ".join(blocked[:5]) + (f" and {len(blocked) - 5} more" if len(blocked) > 5 else "")
            return give_up(f"these are in the way of the repository's files: {shown}. Move or rename them, then "
                           "press Update Mandy again")
        for path in kept:
            source = os.path.join(repo, *path.split("/"))
            target = os.path.join(backup, *path.split("/"))
            try:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copy2(source, target)
            except OSError as exc:
                return give_up(f"{path} could not be kept in {backup}: {exc}")
        if kept:
            print(f"{len(kept)} file(s) differ from the repository: a copy of each is in {backup}", flush=True)
        if replaced:
            done = git(repo, "checkout", "-q", "HEAD", "--", ".", timeout=600)
            if done.returncode != 0:
                if kept:
                    print(f"Your copies of the files are still in {backup}.", flush=True)
                return give_up("git could not write the new files", done)
        left = git(repo, "status", "--porcelain", "--untracked-files=no")
        if left.returncode == 0 and left.stdout.strip():
            print("Still different after the update (line endings?):\n" + left.stdout.rstrip(), flush=True)
    except FileNotFoundError:
        return give_up("git is not installed")
    except subprocess.TimeoutExpired:
        return give_up("git took too long")
    head = git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
    print(f"This copy is now a git copy of {branch} ({head}): {len(replaced)} file(s) updated. "
          "Next time, Update Mandy is a git pull.", flush=True)
    return 0, any(p.startswith("d3d12/") for p in replaced)


def rebuild_if_changed(changed: bool, repo: str, build=None, windows: bool = WINDOWS, cargo=None) -> int:
    """The end of an update: rebuild the runtime when d3d12/ changed (Windows; on Linux only say so). Without cargo
    nothing is built: the next PLAY offers the build tools (with_build_tools) and the start script builds it."""
    if not changed:
        print("Updated. The runtime did not change: no rebuild needed.", flush=True)
        return 0
    if not windows:
        print("Updated. d3d12/ changed: rebuild the runtime (docs/linux.md).", flush=True)
        return 0
    if build is None and (cargo or cargo_path)() is None:
        print("Updated. d3d12/ changed, and there is no cargo here to rebuild the runtime: PLAY offers the build "
              "tools (Rust and the C++ Build Tools), then builds it.", flush=True)
        return 0
    print("Updated. d3d12/ changed: rebuilding the runtime (a few minutes) ...", flush=True)
    if build is None:
        build = lambda: subprocess.call(tool_command("build", repo))
    return build()


# ---------------------------------------------------------------- the build tools (Rust, the C++ Build Tools)

# The launcher builds the runtime on this PC (build-nvidia.ps1, with DLSS on NVIDIA cards): it needs Rust and
# Visual Studio's C++ build tools, the same winget packages as Mandy Setup's installer.
# The packages Mandy Setup installs for the build (tools/mandy_deps.py), and where it finds them.
BUILD_TOOLS_WINGET = (deps.winget_args(deps.RUST), deps.winget_args(deps.BUILD_TOOLS))
MSVC_COMPONENT = deps.MSVC_COMPONENT
cargo_path = deps.find_cargo


def add_cargo_to_path(env=None, find=cargo_path) -> None:
    """cargo's folder on this launcher's PATH, which the start scripts inherit, when it is only in rustup's folder."""
    env = os.environ if env is None else env
    found = find(env=env)
    if not found:
        return
    folder = os.path.dirname(found)
    parts = env.get("PATH", "").split(os.pathsep)
    if folder not in parts:
        env["PATH"] = os.pathsep.join([folder] + [p for p in parts if p])


msvc_present = deps.msvc_present


def build_tools_present(cargo=cargo_path, msvc=msvc_present) -> bool:
    """Whether this PC can build the runtime: cargo and the C++ build tools."""
    return bool(cargo()) and msvc()


def runtime_built(repo: str = REPO) -> bool:
    """Whether a runtime is built here (target/diag/leonida.exe, where play-d3d12.ps1 and play-nvidia.ps1 take it)."""
    return os.path.isfile(os.path.join(repo, "d3d12", "target", "diag", "leonida.exe"))


# Git, Rust and the C++ Build Tools are required: what the banner, PLAY and Update Mandy say while one is missing.
DEPS_REASON = "Mandy needs Git, Rust and the C++ Build Tools to build and update. Install them to continue."
# Only Git missing and a runtime built: the game starts, Update Mandy waits for Git (play_gate).
GIT_ONLY_NOTE = ("Git is missing: the game starts on the runtime built earlier, but Update Mandy needs Git. Install it "
                 "from the banner on the Play page.")


def deps_banner(names) -> str | None:
    """The Play page's banner for what is missing (tools/mandy_deps.py's names), None when nothing is. There is no
    "Not now": the tools are required, the banner stays until they are installed."""
    if not names:
        return None
    return t("Missing: {names}", names=", ".join(deps.labels(names))) + ". " + t(DEPS_REASON)


def deps_install_note(names, winget=True) -> str:
    """What the install does, said before it runs: the Build Tools are the only ones that ask for permission."""
    if winget:
        note = t("Installs {names} with winget, one after the other, in the Output panel.",
                 names=", ".join(deps.labels(names)))
    else:
        note = t("winget is not on this PC: Mandy downloads the official installer of {names}, checks each one's "
                 "signature, then runs it, in the Output panel.", names=", ".join(deps.labels(names)))
    if deps.BUILD_TOOLS in names:
        note += " " + t("The C++ Build Tools (about 5 GB) ask Windows for administrator rights.")
    return note


def no_winget_text(names) -> str:
    """Without winget: what to install by hand (no link, nothing downloaded)."""
    return t("winget (Windows' package manager) is not on this PC, so Mandy cannot install these itself: {names}. "
             "Install them, then start the launcher again.", names=", ".join(deps.labels(names)))


def deps_install_command(names, winget: str | None) -> list[str]:
    """One PowerShell run of the winget installs (deps.install_plan), stopping at nothing: each one's result shows.
    Without winget: tools/mandy_deps.py --install, which downloads each tool's official installer, checks it and runs
    it (as Mandy Setup does), with this launcher's Python."""
    if not winget:
        return [*(python_command() or [sys.executable, "-I"]), os.path.abspath(deps.__file__), "--install", *names]
    steps = [f"& {ps_quote(c[0])} " + " ".join(ps_quote(a) for a in c[1:]) for c in deps.install_plan(names, winget)]
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "; ".join(steps)]


def game_dir_from_repo(repo: str = REPO) -> str:
    """The game folder make_game.py noted in the repository (game_path.txt, its first line), when the game's
    executable is there: what an existing copy brings into the installed app at its first start."""
    try:
        with open(os.path.join(repo, "game_path.txt"), encoding="utf-8") as f:
            line = f.readline().strip()
    except (OSError, UnicodeDecodeError):
        return ""
    if not line:
        return ""
    folder = os.path.dirname(line) if os.path.isfile(line) else line
    return folder if game_exe_present(folder) else ""


def desktop_shortcut(desktop: str | None = None) -> str:
    """Where the "Mandy" desktop shortcut is (Mandy Setup's, or the one the launcher makes from source)."""
    return os.path.join(desktop or deps.desktop_dir(), deps.SHORTCUT_NAME)


def shortcut_offer_due(settings: dict, lnk_exists: bool, frozen: bool = FROZEN, windows: bool = WINDOWS) -> bool:
    """Whether the launcher offers the desktop shortcut at this start: from source on Windows, once, and only when
    the desktop has no Mandy.lnk (the installed app's shortcuts are Mandy Setup's)."""
    return windows and not frozen and not settings.get("shortcut_offered") and not lnk_exists


def shortcut_icon(repo: str = REPO, folder: str | None = None) -> str:
    """The shortcut's icon: the repository's assets/mandy.ico, else one made once from assets/mandy.png in the
    launcher's settings folder (deps.png_to_ico); "" when neither can be had (Windows then shows Launcher.bat's)."""
    ico = os.path.join(repo, "assets", "mandy.ico")
    if os.path.isfile(ico):
        return ico
    made = os.path.join(folder or config_dir(), "mandy.ico")
    if os.path.isfile(made):
        return made
    try:
        with open(os.path.join(repo, "assets", "mandy.png"), "rb") as f:
            data = deps.png_to_ico(f.read())
        os.makedirs(os.path.dirname(made), exist_ok=True)
        with open(made, "wb") as f:
            f.write(data)
    except (OSError, ValueError):
        return ""
    return made


def make_desktop_shortcut(repo: str = REPO, desktop: str | None = None, create=None, icon=None) -> str:
    """The "Mandy" desktop shortcut from source: Launcher.bat (its console minimized), started in the repository,
    Mandy's icon, the AppUserModelID the window and Mandy Setup's shortcuts have. Returns its path; an existing
    Mandy.lnk is left as it is (FileExistsError). OSError when it could not be written."""
    lnk = desktop_shortcut(desktop)
    if os.path.lexists(lnk):
        raise FileExistsError(lnk)
    (create or deps.create_shortcut)(lnk, os.path.join(repo, "Launcher.bat"), "", repo,
                                     (icon or shortcut_icon)(repo), APP_ID, deps.SHOW_MINIMIZED)
    return lnk


def deps_prompt_due(missing, prompted: bool, busy: bool) -> bool:
    """Whether the launcher offers the install by itself: something is missing, it has not asked yet this session,
    and nothing runs (the first start, without waiting for PLAY)."""
    return bool(missing) and not prompted and not busy


def play_gate(missing, built: bool) -> str:
    """PLAY with Git, Rust and the C++ Build Tools required: "play" when none is missing, or when only Git is and a
    runtime is already built (the game does not need Git to start); "locked" otherwise (the install is offered)."""
    missing = set(missing)
    if not missing or (missing == {deps.GIT} and built):
        return "play"
    return "locked"


def update_gate(missing) -> str:
    """Update Mandy needs every tool: "update" when none is missing, "locked" otherwise."""
    return "locked" if missing else "update"


class GitInstallFailed(Exception):
    """The installed app's first start could not install Git (first_download_plan then allows the zip)."""


def first_download_plan(git_found: bool, git_failed: bool, zip_url: str | None) -> str:
    """The installed app's first download: "clone" with Git; without it, "install_git" first; the zip only once
    Git's install failed ("zip", when the host serves one), else "need_git"."""
    if git_found:
        return "clone"
    if not git_failed:
        return "install_git"
    return "zip" if zip_url else "need_git"


def build_tools_command(winget: str | None) -> list[str]:
    """The one-click install of the build tools (Rust and the C++ Build Tools), one after the other."""
    return deps_install_command([deps.RUST, deps.BUILD_TOOLS], winget)


# ---------------------------------------------------------------- the installed app's first start

MAIN_ZIP = "https://git.leonida.now/leonida/mandy/archive/main.zip"   # archive_url(DEFAULT_REPO)


def clone_command(git: str, folder: str, url: str = REPO_URL, branch: str = REPO_BRANCH) -> list[str]:
    """The first start's download with git: a clone of the repository's branch into `folder`."""
    return [git, "clone", "--branch", branch, url, folder]


def http_download(url: str, target: str, timeout: float = 60) -> int:
    """Downloads `url` into `target` (the repository's zip, on a PC without Git) and returns its size."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mandy-Launcher"})
    size = 0
    with urllib.request.urlopen(request, timeout=timeout) as response, open(target, "wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                return size
            out.write(block)
            size += len(block)


def unpack_source_zip(archive: str, folder: str) -> int:
    """The repository's zip (GitHub's: one top folder) unpacked into `folder`; returns the files written. Raises
    ValueError for an entry that would land outside. Update Mandy later makes it a git copy (zip_to_clone)."""
    written = 0
    target_root = os.path.abspath(folder)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            parts = entry.filename.replace("\\", "/").split("/")[1:]   # GitHub's <repo>-<branch>/ folder dropped
            if not [p for p in parts if p]:
                continue
            target = os.path.abspath(os.path.join(target_root, *[p for p in parts if p]))
            if ".." in parts or os.path.commonpath([target_root, target]) != target_root:
                raise ValueError(f"an entry would land outside the folder: {entry.filename}")
            if entry.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(entry) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out)
            written += 1
    return written


def remember_repo(folder: str, path: str | None = None) -> dict:
    """Saves the installed app's repository in the settings and returns them."""
    settings = load_settings(path)
    settings["repo_dir"] = os.path.abspath(folder)
    save_settings(settings, path)
    return settings


# ---------------------------------------------------------------- the window's icon

ICON_PNG = "mandy.png"   # assets/mandy.png; the installed app has it at its bundle's root, and mandy.ico by the exe
ICON_ICO = "mandy.ico"
APP_ID = "ProjectLeonida.Mandy"   # the shortcuts' AppUserModelID (packaging/windows/mandy.iss): one taskbar icon


def icon_files(frozen: bool = FROZEN, bundle: str | None = None, repo: str | None = None,
               executable: str | None = None) -> tuple[str | None, str | None]:
    """(png, ico) of Mandy's icon that exist: from source assets/mandy.png; in the installed app the bundle's copies
    (its root, or its assets/), the .ico beside the exe too, else the repository's assets/."""
    if frozen:
        inside = bundle or bundle_dir(True)
        places = [inside, os.path.join(inside, "assets"), os.path.dirname(os.path.abspath(executable or sys.executable)),
                  os.path.join(repo or REPO, "assets")]
    else:
        places = [os.path.join(repo or REPO, "assets")]
    png = next((os.path.join(p, ICON_PNG) for p in places if os.path.isfile(os.path.join(p, ICON_PNG))), None)
    ico = next((os.path.join(p, ICON_ICO) for p in places if os.path.isfile(os.path.join(p, ICON_ICO))), None)
    return png, ico


def set_app_id(windows: bool = WINDOWS) -> None:
    """An explicit AppUserModelID, so Windows' taskbar shows Mandy's icon for the window, not Python's."""
    if not windows:
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except (OSError, AttributeError, ImportError):
        pass


def reaches(repo: str, ref: str, target: str, git=_git) -> bool:
    """Whether `ref` is an ancestor of `target` (a fast-forward gets there). Only git's clear "no" (exit 1) is a no:
    any other failure is left to the fast-forward, which then says what went wrong."""
    return git(repo, "merge-base", "--is-ancestor", ref, target).returncode != 1


def safe_ref_part(name: str) -> str:
    """A branch name made one path part of a backup branch's name (feature/x -> feature-x)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.") or "branch"


def backup_branch_name(now: float | None = None) -> str:
    return "backup/before-update-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(now))


def move_to_server_history(repo: str, branch: str, upstream: str, git=_git, extra=(), now: float | None = None) -> int:
    """Moves the copy onto `upstream` (origin/<branch>) when a fast-forward cannot: the server's history was rewritten
    or this copy diverged. Never over local changes to tracked files. HEAD is first kept as the branch
    backup/before-update-<date>-<time>; each (commit, suffix) of `extra` (a local branch's own tip) as that name plus
    the suffix. Then `branch` is reset to `upstream` and follows it (checkout -B --track). Prints what it did and how
    to go back; returns git's exit code (0 when moved)."""
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no")
    if dirty.returncode != 0 or dirty.stdout.strip():
        print("The update stopped: this copy has local changes, and the server's history changed, so it cannot be "
              "fast-forwarded. Nothing was changed: keep or undo them first (git stash, or git checkout -- <file>).",
              flush=True)
        return 1
    name = backup_branch_name(now)
    saved = []
    for commit, suffix in [("HEAD", "")] + list(extra):
        done = git(repo, "branch", name + suffix, commit)
        if done.returncode != 0:
            print("The update stopped: git could not save this copy's state as a backup branch. Nothing else was "
                  "changed. " + (done.stderr or done.stdout).strip()[:300], flush=True)
            return done.returncode
        saved.append(name + suffix)
    done = git(repo, "checkout", "-B", branch, "--track", upstream, timeout=600)
    if done.returncode != 0:
        print(f"The update stopped: git checkout failed. This copy's state is saved as the branch {saved[0]}. "
              + (done.stderr or done.stdout).strip()[:300], flush=True)
        return done.returncode
    kept = saved[0] if len(saved) == 1 else ", ".join(saved[:-1]) + " and " + saved[-1]
    print(f"The server's history changed, so this copy could not simply be fast-forwarded. Its old state was saved as "
          f"the branch{'es' if len(saved) > 1 else ''} {kept}, and {branch} now follows {upstream}. "
          f"To go back: git checkout {saved[0]}", flush=True)
    return 0


def switch_branch(repo: str, branch: str, git=_git, build=None, windows: bool = WINDOWS) -> int:
    """Moves the clone to origin's `branch` (the Repository settings' branch): never over local changes; a branch new
    here is checked out tracking origin's, an existing one is fast-forwarded (pull --ff-only), or, when origin's
    history no longer contains it, kept as a backup branch and reset to origin's (move_to_server_history). Then the
    runtime is rebuilt when d3d12/ differs and the launcher marked when its own files do."""
    dirty = git(repo, "status", "--porcelain", "--untracked-files=no")
    if dirty.returncode != 0 or dirty.stdout.strip():
        print(f"The update stopped: this copy has local changes, so it was not moved to the branch {branch}. "
              "Nothing was changed: keep or undo them first (git stash, or git checkout -- <file>).", flush=True)
        return 1
    print(f"Moving this copy to the branch {branch} ...", flush=True)
    before = git(repo, "rev-parse", "HEAD").stdout.strip()
    fetched = git_network(git, repo, "fetch", "origin", branch, timeout=600)
    if fetched.returncode != 0:
        print("The update stopped: git could not fetch the branch. Nothing was changed. "
              + (fetched.stderr or fetched.stdout).strip()[:300], flush=True)
        return fetched.returncode
    if git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}").returncode == 0:
        if not reaches(repo, f"refs/heads/{branch}", f"origin/{branch}", git):
            # The local branch is not an ancestor of origin's (the server's history was rewritten): checking it out
            # first would leave the copy on the stale branch if the pull then failed. Keep it, move to origin's.
            tip = git(repo, "rev-parse", f"refs/heads/{branch}").stdout.strip()
            code = move_to_server_history(repo, branch, f"origin/{branch}", git,
                                          [] if tip == before else [(tip, f"-{safe_ref_part(branch)}")])
            if code:
                return code
            steps = ()
        else:
            steps = (("checkout", branch), ("pull", "--ff-only", "origin", branch))
    else:
        steps = (("checkout", "-b", branch, "--track", f"origin/{branch}"),)
    for step in steps:
        if step[0] == "pull":
            done = git_network(git, repo, *step, timeout=600)
        else:
            done = git(repo, *step, timeout=600)
        if done.returncode != 0:
            print(f"The update stopped: git {step[0]} failed. " + (done.stderr or done.stdout).strip()[:300],
                  flush=True)
            return done.returncode
    after = git(repo, "rev-parse", "HEAD").stdout.strip()
    names = git(repo, "diff", "--name-only", before, after)
    if names.returncode == 0 and launcher_files_changed(names.stdout.splitlines()):
        print(LAUNCHER_UPDATED, flush=True)
    changed = git(repo, "diff", "--quiet", before, after, "--", "d3d12").returncode != 0
    return rebuild_if_changed(changed, repo, build, windows)


def run_update(repo: str, git=_git, build=None, windows: bool = WINDOWS, install: bool = False, ask=None,
               find=find_git, get_git=None, backup: str | None = None, url: str | None = None,
               branch: str | None = None) -> int:
    """`--update`: fast-forward the clone to its upstream, then rebuild the runtime when d3d12/ changed. Prints what
    it does; returns the exit code. `build` runs the build (the tests replace it).

    A zip copy is made a clone first (zip_to_clone). Without Git, Git is installed first (install_git; `get_git` in
    the tests) when `install` is set (the launcher's window asked already) or `ask()` says yes (a console)."""
    moved = migrate_origin(repo, "" if url is None or is_default_repo(url) else url, git)
    if moved:
        print(moved, flush=True)
    status = update_status(repo, git, branch=branch) if branch else update_status(repo, git)
    if status["kind"] == "zip":
        if find() is None:
            if not (install or (ask is not None and ask())):
                print("A zip copy needs Git to update, and Git is not installed: use the launcher's Update Mandy, "
                      "or install Git (https://git-scm.com/download/win) and update again.", flush=True)
                return 1
            if (get_git or (lambda: install_git(windows)))() is None:
                return 1
        code, changed = zip_to_clone(repo, git, backup, url=url or REPO_URL, branch=branch or REPO_BRANCH)
        if code:
            return code
        print(LAUNCHER_UPDATED, flush=True)   # every file is the repository's now: the launcher's too
        return rebuild_if_changed(changed, repo, build, windows)
    if status["kind"] == "nogit" and (install or (ask is not None and ask())):
        # A git copy on a PC without Git (an older install, or Git removed): Git first, then the update.
        if (get_git or (lambda: install_git(windows)))() is None:
            return 1
        status = update_status(repo, git, branch=branch) if branch else update_status(repo, git)
    if status["kind"] == "switch":
        return switch_branch(repo, branch, git, build, windows)
    if status["kind"] not in ("behind", "current"):
        print(update_note(status) or f"Cannot update ({status['kind']}).", flush=True)
        return 1
    before = git(repo, "rev-parse", "HEAD").stdout.strip()
    if status["kind"] == "current":
        print("Already up to date.", flush=True)
        return 0
    print(f"Updating: {status['behind']} new commit(s) ...", flush=True)
    if not reaches(repo, "HEAD", "@{u}", git):
        # HEAD is not an ancestor of the upstream: the server's history was rewritten (or this copy has commits of
        # its own), and a fast-forward cannot get there. Keep HEAD as a backup branch, then follow the server's.
        local = git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        upstream = git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}").stdout.strip()
        if not local or local == "HEAD" or not upstream:
            print("The update stopped: git could not fast-forward (local changes or another branch?). "
                  "Nothing was changed.", flush=True)
            return 1
        code = move_to_server_history(repo, local, upstream, git)
        if code:
            return code
        after = git(repo, "rev-parse", "HEAD").stdout.strip()
        names = git(repo, "diff", "--name-only", before, after)
        if names.returncode == 0 and launcher_files_changed(names.stdout.splitlines()):
            print(LAUNCHER_UPDATED, flush=True)
        changed = git(repo, "diff", "--quiet", before, after, "--", "d3d12").returncode != 0
        return rebuild_if_changed(changed, repo, build, windows)
    pulled = git_network(git, repo, "pull", "--ff-only", timeout=600)
    print((pulled.stdout + pulled.stderr).strip(), flush=True)
    if pulled.returncode != 0:
        if source_gone(pulled.stderr + pulled.stdout):
            print(gone_text() + " Nothing was changed.", flush=True)
        elif server_busy(pulled.stderr + pulled.stdout):
            print(busy_text() + " Nothing was changed.", flush=True)
        else:
            print("The update stopped: git could not fast-forward (local changes or another branch?). "
                  "Nothing was changed.", flush=True)
        return pulled.returncode
    after = git(repo, "rev-parse", "HEAD").stdout.strip()
    names = git(repo, "diff", "--name-only", before, after)
    if names.returncode == 0 and launcher_files_changed(names.stdout.splitlines()):
        print(LAUNCHER_UPDATED, flush=True)
    changed = git(repo, "diff", "--quiet", before, after, "--", "d3d12").returncode != 0
    return rebuild_if_changed(changed, repo, build, windows)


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


# ---------------------------------------------------------------- languages

def resource_path(*parts: str, frozen: bool = FROZEN, bundle: str | None = None, repo: str | None = None) -> str:
    """One of the launcher's own files (the translations, a helper module): beside this file from source; in the
    installed app the bundle's copy, else the repository's tools/ when the bundle lacks it."""
    here = os.path.join(bundle or code_dir(frozen), *parts)
    if not frozen or os.path.exists(here):
        return here
    return os.path.join(repo or REPO, "tools", *parts)


I18N_DIR = resource_path("launcher_i18n")
# The names the language menu shows, each in its own language; English is the text in this file.
LANGUAGE_NAMES = {"en": "English", "fr": "Français", "es": "Español", "pt": "Português", "de": "Deutsch"}
# Windows' primary language identifiers (the low 10 bits of a LANGID) of the languages above.
WINDOWS_LANGUAGES = {0x09: "en", 0x0C: "fr", 0x0A: "es", 0x16: "pt", 0x07: "de"}
STRINGS: dict = {}   # English text -> the chosen language's (load_strings); empty = English


def t(text: str, **values) -> str:
    """`text` in the window's language (STRINGS), English when it has no translation, with {names} filled in."""
    text = STRINGS.get(text) or text
    return text.format(**values) if values else text


def system_language(windows: bool = WINDOWS) -> str:
    """The user's language as a two-letter code: Windows' display language, else the locale variables; "" when
    neither says."""
    if windows:
        try:
            import ctypes
            primary = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF
            if primary in WINDOWS_LANGUAGES:
                return WINDOWS_LANGUAGES[primary]
        except (OSError, AttributeError, ImportError):
            pass
    for name in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        value = os.environ.get(name, "")
        if value and value not in ("C", "POSIX"):
            return value.split(":")[0][:2].lower()
    try:
        import locale
        code = locale.getlocale()[0] or ""
    except (ValueError, TypeError):
        code = ""
    return code[:2].lower()


def pick_language(setting: str, system: str) -> str:
    """The language to show: the setting when it names one, else the system's when it is translated, else English."""
    if setting in LANGUAGE_NAMES:
        return setting
    return system if system in LANGUAGE_NAMES else "en"


def load_strings(language: str, folder: str = I18N_DIR) -> dict:
    """tools/launcher_i18n/<language>.json: English text -> translation. {} for English or a file that does not read;
    a value that is not text is left out (that text stays English)."""
    if language == "en":
        return {}
    try:
        with open(os.path.join(folder, language + ".json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str) and v}


# ---------------------------------------------------------------- what to send when asking for help

def nvidia_driver(version: str) -> str:
    """NVIDIA's own driver number (621.47) from the Windows one (32.0.16.2147): the last five digits of its last two
    fields. "" when `version` is not of that form."""
    parts = version.strip().split(".")
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        return ""
    digits = (parts[2] + parts[3])[-5:]
    if len(digits) < 5:
        return ""
    return f"{int(digits[:3])}.{digits[3:]}"


def graphics_cards(windows: bool = WINDOWS) -> list[tuple[str, str]]:
    """Each graphics card's name and Windows driver version (WMI). Slow (about a second): not on the window's thread."""
    if not windows:
        return []
    command = ["powershell", "-NoProfile", "-Command",
               "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.DriverVersion }"]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    cards = []
    for line in out.splitlines():
        name, _sep, version = line.strip().partition("|")
        if name:
            cards.append((name.strip(), version.strip()))
    return cards


# Windows' display adapter class: one numbered subkey (0000, 0001 ...) per graphics driver installed, its card's name in
# DriverDesc and its own memory in HardwareInformation.qwMemorySize (64-bit; play-nvidia.ps1 reads the same value).
# Read from the registry (winreg): about 10 ms the first time, under 1 ms after, so on the window's thread.
DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
CARD_MEMORY = "HardwareInformation.qwMemorySize"


def read_display_class(windows: bool = WINDOWS) -> list[dict]:
    """Each numbered subkey of the display adapter class as {"DriverDesc": ..., "MatchingDeviceId": ...,
    CARD_MEMORY: ...} (the values it has); [] off Windows or when the key does not read."""
    if not windows:
        return []
    try:
        import winreg
    except ImportError:
        return []
    entries = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, DISPLAY_CLASS) as root:
            for index in range(1000):
                try:
                    name = winreg.EnumKey(root, index)
                except OSError:
                    break
                if not name.isdigit():   # Configuration, Properties
                    continue
                entry = {}
                try:
                    with winreg.OpenKey(root, name) as key:
                        for value in ("DriverDesc", "MatchingDeviceId", CARD_MEMORY):
                            try:
                                entry[value] = winreg.QueryValueEx(key, value)[0]
                            except OSError:
                                pass
                except OSError:
                    continue
                entries.append(entry)
    except OSError:
        return []
    return entries


def read_entries(read=None) -> list:
    """read_display_class's entries (or `read`'s); [] when reading raises."""
    try:
        entries = (read or read_display_class)()
    except Exception:
        return []
    return entries if isinstance(entries, list) else []


def card_entries(entries: list) -> list[dict]:
    """The real cards among the display class `entries`, as {"name", "memory"} in the registry's order: each name once
    (any case), without Windows' software adapters (Microsoft Basic Render Driver, Basic Display Adapter, Remote
    Display Adapter, Hyper-V Video) or drivers that are not on the PCI bus (virtual displays)."""
    cards, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("DriverDesc")
        device = entry.get("MatchingDeviceId")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if name.lower().startswith("microsoft "):
            continue
        if isinstance(device, str) and device and not device.lower().startswith("pci\\"):
            continue
        if name.lower() not in seen:
            seen.add(name.lower())
            cards.append({"name": name, "memory": card_memory(entry.get(CARD_MEMORY))})
    return cards


def display_adapters(read=None) -> list[str]:
    """The names of this PC's graphics cards for the Graphics card list (card_entries), from read_display_class or
    `read`. [] when nothing reads."""
    return [card["name"] for card in card_entries(read_entries(read))]


def card_memory(value) -> int:
    """A qwMemorySize value in bytes: the QWORD's number, or its 8 bytes when a driver wrote it as binary; 0 when
    there is none or it is of another kind, a shorter or longer byte array included (unknown, as in play-nvidia.ps1,
    which reads exactly the same values)."""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(value, 0)
    if isinstance(value, (bytes, bytearray)) and len(value) == 8:
        return int.from_bytes(bytes(value), "little")
    return 0


def card_vendor(name: str) -> str:
    """"nvidia", "amd" or "intel" from a card's name (DriverDesc); "" for another maker."""
    low = name.lower()
    if "nvidia" in low:
        return "nvidia"
    if "amd" in low or "radeon" in low:
        return "amd"
    if "intel" in low:
        return "intel"
    return ""


def card_facts(entries: list, adapter: str = "") -> dict:
    """What Settings' rules know of the card the game runs on, from the display class `entries` (read_entries):
    {"known": a card was read, "nvidia": an NVIDIA card is among those judged, "vendor": their maker (card_vendor;
    "nvidia" when one is), "vram": play-nvidia.ps1's $vram, in bytes, 0 when unknown}. With `adapter` (the Graphics
    card list's value) the cards whose name contains it (any case, as the runtime looks for it) are judged; without
    one, or when no card's name has it (#1, a card taken out), every card. That choice is about what the chosen card
    can do (DLSS, Smooth Motion, its maker) and leaves "vram" alone. Nothing read (off Windows): known False, NVIDIA
    assumed, nothing greyed."""
    # play-nvidia.ps1's $vram: the largest qwMemorySize of every subkey of the display class, whatever -Adapter says
    # (the script does not look at -Adapter for it). Its 20 GB rule of frame generation with ray tracing reads it, so
    # Settings does too: an 8 GB card chosen beside a 24 GB one runs that rule with 24 GB.
    vram = max([card_memory(e.get(CARD_MEMORY)) for e in entries if isinstance(e, dict)] + [0])
    cards = card_entries(entries)
    if not cards:
        return {"known": False, "nvidia": True, "vendor": "", "vram": vram, "names": []}
    wanted = adapter.strip().lower()
    judged = [c for c in cards if wanted and wanted in c["name"].lower()] or cards
    vendors = [card_vendor(c["name"]) for c in judged]
    vendor = "nvidia" if "nvidia" in vendors else next((v for v in vendors if v), "")
    return {"known": True, "nvidia": "nvidia" in vendors, "vendor": vendor, "vram": vram,
            "names": [c["name"] for c in judged]}


# play-nvidia.ps1's test for DLSS frame generation's cards (its automatic 2x): `$card -match 'RTX\s*(40|50)\d\d'`.
DLSS_FG_CARD = re.compile(r"RTX\s*(40|50)\d\d", re.I)
FIDELITYFX_DLLS = ("amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll")


def fidelityfx_dir(repo: str = REPO) -> str:
    """Where play-nvidia.ps1 looks for AMD's FSR 3 DLLs by default (-FidelityFxDir): d3d12\\amd-sdk\\FidelityFX\\bin."""
    return os.path.join(repo, "d3d12", "amd-sdk", "FidelityFX", "bin")


def fidelityfx_present(repo: str = REPO) -> bool:
    """AMD's two FSR 3 frame generation DLLs are where play-nvidia.ps1 looks (scripts/get-amd-fidelityfx.ps1 puts
    them there); without them the script leaves FSR 3 off."""
    return all(os.path.isfile(os.path.join(fidelityfx_dir(repo), name)) for name in FIDELITYFX_DLLS)


def dlss_present(repo: str = REPO) -> bool:
    """NVIDIA's files that scripts/get-nvidia-sdks.ps1 fetches and play-nvidia.ps1 looks for: DLSS's library and DLL,
    and Streamline's interposer (DLSS frame generation)."""
    sdk = os.path.join(repo, "d3d12", "nvidia-sdk")
    return all(os.path.isfile(os.path.join(sdk, *rel)) for rel in (
        ("DLSS", "lib", "Windows_x86_64", "x64", "nvsdk_ngx_d.lib"),
        ("DLSS", "lib", "Windows_x86_64", "rel", "nvngx_dlss.dll"),
        ("Streamline", "bin", "x64", "sl.interposer.dll")))


def fsr3_note(fg_mode: str, present: bool, fetch: bool) -> str | None:
    """The note under Frame generation when FSR 3 is chosen and AMD's DLLs are not here (play-nvidia.ps1 would leave
    it off): PLAY fetches them first, or Tools does."""
    if fg_mode != "fsr" or present:
        return None
    if fetch:
        return t("AMD's FSR 3 files are not here yet: PLAY downloads them first (about 29 MB).")
    return t("AMD's FSR 3 files are not here, so FSR 3 stays off: Tools > Fetch AMD FidelityFX files.")


def needed_files(card: dict, repo: str = REPO, windows: bool = WINDOWS, settings: dict | None = None) -> list[str]:
    """The fetches (tool_command names) the start needs and that are not done yet, from the card the game runs on
    and, with `settings` (the ones PLAY passes: for_card), the modes chosen:
    - NVIDIA's DLSS and Streamline files (get_dlss) on an NVIDIA RTX card, unless the settings use neither DLSS nor
      DLSS frame generation;
    - AMD's FSR 3 frame generation DLLs (get_fidelityfx) when FSR 3 is chosen, on any card (review of #3272: an RTX
      4070 with FSR 3 chosen fetched only NVIDIA's files and started without AMD's), and on a card DLSS frame
      generation does not run on (not an RTX 40 or 50 by play-nvidia.ps1's test) whatever is chosen.
    Nothing off Windows (the fetchers are Windows scripts). Once the files are there, nothing."""
    if not windows:
        return []
    needed = []
    fsr = bool(settings and settings.get("fsr_frame_gen"))
    if card.get("known"):
        names = card.get("names") or []
        uses_dlss = settings is None or settings.get("dlss") or not (
            settings.get("no_frame_gen") or settings.get("fsr_frame_gen"))
        if card.get("nvidia") and any("rtx" in name.lower() for name in names) and uses_dlss \
                and not dlss_present(repo):
            needed.append("get_dlss")
        if not any(DLSS_FG_CARD.search(name) for name in names):
            fsr = True
    if fsr and not fidelityfx_present(repo):
        needed.append("get_fidelityfx")
    return needed


def launch_snapshot(settings: dict, card: dict | None = None) -> str:
    """The player's own switches at this PLAY (switch_args of the saved settings, before for_card), as last_switches
    keeps them: taken with the command, so a start that waits for downloads records what it was given, not a change
    saved while they ran. Not the card's output: a switch for_card adds (-NoDlss on an AMD card) is no choice of the
    player's, and counting it as one would make -Chosen drop the F1 menu's values when the card changes (review of
    #3272; the card's part goes as -CardMask). `card` is not used; kept for the callers."""
    return json.dumps(switch_args(settings))


# The settings play-nvidia.ps1 decides frame generation with ray tracing from (after the menu merge and -More).
LAUNCH_KEYS = ("LEONIDA_HW_RT", "LEONIDA_BVH_BUILDER", "LEONIDA_FG_WITH_RT", "LEONIDA_FRAME_GEN",
               "LEONIDA_FSR_FRAMEGEN")
# play-nvidia.ps1's $switchSettings for those keys and the console: a switch named in -Chosen (changed since the last
# PLAY) takes them from the F1 menu's file. A switch not listed takes none: -HardwareRT is not in the script's table,
# so the menu file's LEONIDA_HW_RT wins over the Ray tracing control even when it was changed since the last PLAY.
# play-d3d12.ps1 passes -SeriesS on as SeriesX. A test reads the script's table to keep this one equal to it.
LAUNCH_SWITCH_SETTINGS = {
    "SeriesX": ("LEONIDA_MENU_CONSOLE",),
    "SeriesS": ("LEONIDA_MENU_CONSOLE",),
    "FrameGen": ("LEONIDA_FRAME_GEN", "LEONIDA_FSR_FRAMEGEN"),
    "NoFrameGen": ("LEONIDA_FRAME_GEN",),
    "FsrFrameGen": ("LEONIDA_FSR_FRAMEGEN", "LEONIDA_FRAME_GEN"),
    "RayTracing": ("LEONIDA_BVH_BUILDER", "LEONIDA_AMBIENT"),
}


def launch_values(settings: dict, menu: dict, windows: bool = WINDOWS) -> dict:
    """What play-nvidia.ps1 will hold for LAUNCH_KEYS and the console when PLAY starts it with `settings` (the
    launcher's, as the controls are now) and the F1 menu's file `menu` (read_menu_settings), in the script's order:
    the launcher's switches (switch_args) first; then the menu file's value of each key that no switch changed since
    the last PLAY takes (LAUNCH_SWITCH_SETTINGS; an empty value unsets it); then -More (extra_variables: the Advanced
    field, the frame limit), which always wins. Returns {"console": effective_console's, KEY: value for each key set,
    "from": {KEY: "launcher", "menu" or "advanced", the last step that set or unset it}}. Linux: play-linux.sh reads
    neither the menu file nor -More, the launcher's switches only."""
    passed = switch_values(switch_args(settings))
    values: dict = {}
    sources: dict = {}

    def put(name, value, source):
        if value:
            values[name] = value
        else:
            values.pop(name, None)
        sources[name] = source

    if "HardwareRT" in passed:   # the script's -HardwareRT, else -RayTracing
        put("LEONIDA_HW_RT", "1", "launcher")
    elif "RayTracing" in passed:
        put("LEONIDA_BVH_BUILDER", "1", "launcher")
    if passed.get("FrameGen") not in (None, True):
        put("LEONIDA_FRAME_GEN", str(passed["FrameGen"]), "launcher")
    if "FsrFrameGen" in passed:
        put("LEONIDA_FSR_FRAMEGEN", "1", "launcher")
    if not windows:
        return {"console": effective_console(settings, menu, windows), **values, "from": sources}
    more = extra_variables(settings)
    chosen = {k for name in chosen_switches(switch_args(settings), settings.get("last_switches", ""))
              for k in LAUNCH_SWITCH_SETTINGS.get(name, ())}
    for name, value in menu.items():
        if name in LAUNCH_KEYS and name not in chosen and name not in more:
            put(name, str(value).strip(), "menu")
    for name, value in more.items():
        if name in LAUNCH_KEYS:
            put(name, str(value), "advanced")
    # A -More name counts as chosen now in the script too: the menu's value of it is dropped (the console's as well).
    kept = {k: v for k, v in menu.items() if k not in more}
    return {"console": effective_console(settings, kept, windows), **values, "from": sources}


# Frame generation with ray tracing (play-nvidia.ps1, LEONIDA_FG_WITH_RT): left off on the Series X profile with under
# 20 GB of video memory, where it ran out of it after a few minutes (16 GB cards); 0 (unknown) holds nothing back.
FG_RT_MEMORY = 20 * 1024 ** 3


def fg_with_rt(ray_tracing: bool, console: str, vram: int, unlock: str | None) -> str:
    """What play-nvidia.ps1 does with frame generation under ray tracing (software or hardware): "" without ray
    tracing; "off" with LEONIDA_FG_WITH_RT=0 (left off everywhere); "memory" on the Series X profile with `vram` (the
    script's $vram: card_facts) under FG_RT_MEMORY (left off); "unlocked" there with LEONIDA_FG_WITH_RT=1; "asked"
    otherwise (it runs when asked for: never the automatic 2x)."""
    if not ray_tracing:
        return ""
    unlock = (unlock or "").strip()
    if unlock == "0":
        return "off"
    if console == "series-x" and 0 < vram < FG_RT_MEMORY:
        return "unlocked" if unlock == "1" else "memory"
    return "asked"


# Frame generation at 4x or more on a card of 8 GB or less can freeze the game (players' reports): a warning only,
# the choice stays. qwMemorySize of an 8 GB card is exactly 8 GiB.
FG_SMALL_CARD = 8 * 1024 ** 3
FG_SMALL_CARD_MULT = 4


def fg_memory_warning(frame_gen: int, vram: int, fg_mode: str = "dlss") -> bool:
    """True when DLSS frame generation is asked for at FG_SMALL_CARD_MULT (4x) or more and the card's video memory
    (auto_card's, the card the Auto preset judges; 0 when unknown) is known and FG_SMALL_CARD (8 GB) or less.
    Auto (0), FSR 3 and Off never warn: the multiplier is DLSS's only (switch_args)."""
    try:
        frame_gen = int(frame_gen or 0)
    except (TypeError, ValueError):
        return False
    return fg_mode == "dlss" and frame_gen >= FG_SMALL_CARD_MULT and 0 < (vram or 0) <= FG_SMALL_CARD


def fg_memory_note(frame_gen: int, vram: int, fg_mode: str = "dlss") -> str | None:
    """The warning line of fg_memory_warning, or None."""
    if not fg_memory_warning(frame_gen, vram, fg_mode):
        return None
    return t("Frame generation {n}x on a card of 8 GB or less can freeze the game: 2x is safer", n=int(frame_gen))


def saved_fg_mode(settings: dict) -> str:
    """The frame generation mode the saved settings hold: "off", "fsr" or "dlss"."""
    return "off" if settings.get("no_frame_gen") else ("fsr" if settings.get("fsr_frame_gen") else "dlss")


def settings_rules(values: dict, card: dict, launch: dict) -> tuple[dict, dict]:
    """Settings' greying and notes from the controls' values, the card (card_facts) and what the next PLAY's script
    will hold (launch_values: the console, ray tracing, frame generation and LEONIDA_FG_WITH_RT after the F1 menu's
    file and Advanced), so that the greying, the notes and the launch agree. `values`: rt ("off"/"hw"), dlss (bool),
    dlss_mode ("" = Auto), fg_mode ("dlss"/"fsr"/"off"), aspect, precompile_all. Returns ({control: enabled}, notes):
    "fg_dlss" is the DLSS button of the frame generation mode, and the notes are {"fg": (text, warning) or None,
    "nvidia": text or None, "rt": text or None}. Nothing here changes a value: a greyed control keeps its own."""
    nvidia = bool(card.get("nvidia", True)) or not card.get("known")
    dlss_on = bool(values.get("dlss"))
    fg_mode = values.get("fg_mode", "dlss")
    sources = launch.get("from", {})
    hardware = launch.get("LEONIDA_HW_RT") == "1"
    software = launch.get("LEONIDA_BVH_BUILDER") == "1"
    state = fg_with_rt(hardware or software, launch.get("console", ""), card.get("vram", 0),
                       launch.get("LEONIDA_FG_WITH_RT"))
    blocked = state in ("off", "memory")
    enabled = {
        "dlss": nvidia,
        "dlss_mode": nvidia and dlss_on,
        "resolution": not (nvidia and dlss_on and values.get("dlss_mode", "")),
        "smooth_motion": nvidia,
        "fg_mode": not blocked,
        "fg_dlss": nvidia,
        "fg_limit": not blocked and fg_mode != "off",
        "frame_gen": not blocked and fg_mode == "dlss" and nvidia,
        "present_scale": values.get("aspect", "") != "",
        "precompile": not values.get("precompile_all"),
    }
    in_file = sources.get("LEONIDA_FG_WITH_RT") == "menu"
    lines, warning = [], False
    if state == "off":
        lines.append(t("Frame generation is off with ray tracing: LEONIDA_FG_WITH_RT=0 in the F1 menu's file")
                     if in_file else t("Frame generation is off with ray tracing: LEONIDA_FG_WITH_RT=0 in Advanced"))
        warning = True
    elif state == "memory":
        lines.append(t("Series X with ray tracing needs 20 GB of video memory for frame generation"))
        warning = True
    elif state == "unlocked":
        lines.append(t("Frame generation with ray tracing: unlocked in the F1 menu's file (LEONIDA_FG_WITH_RT=1)")
                     if in_file else t("Frame generation with ray tracing: unlocked in Advanced (LEONIDA_FG_WITH_RT=1)"))
    asked = launch.get("LEONIDA_FRAME_GEN") or launch.get("LEONIDA_FSR_FRAMEGEN") == "1"
    if state in ("asked", "unlocked") and fg_mode == "dlss" and nvidia and not asked:
        lines.append(t("With ray tracing, frame generation runs only when asked: choose 2x"))
    # Muted notes under the Ray tracing control when the F1 menu's file or Advanced decides it, not the control.
    rt_lines = []
    where = sources.get("LEONIDA_HW_RT")
    if where == "menu" and hardware:
        rt_lines.append(t("Hardware ray tracing is on from the F1 menu"))
    elif where == "advanced" and hardware:
        rt_lines.append(t("Hardware ray tracing is on from Advanced"))
    elif where == "menu" and values.get("rt") == "hw":
        rt_lines.append(t("Hardware ray tracing is off from the F1 menu"))
    elif where == "advanced" and values.get("rt") == "hw":
        rt_lines.append(t("Hardware ray tracing is off from Advanced"))
    where = sources.get("LEONIDA_BVH_BUILDER")
    if software and where in ("menu", "advanced"):
        rt_lines.append(t("Ray tracing is on from the F1 menu") if where == "menu"
                        else t("Ray tracing is on from Advanced"))
    if card.get("known") and card.get("vendor") in ("amd", "intel"):
        rt_lines.append(t("Not tested on AMD/Intel cards yet"))
    notes = {"fg": ("\n".join(lines), warning) if lines else None,
             "nvidia": None if nvidia else t("DLSS and Smooth Motion need an NVIDIA RTX card"),
             "rt": "\n".join(rt_lines) or None}
    return enabled, notes


def adapter_value(name: str) -> str:
    """What -Adapter gets for the card `name`: the name itself, which play-nvidia.ps1 hands the runtime as
    LEONIDA_ADAPTER and the runtime looks for in each card's name (any case, host.rs chosen_adapter). A name ADAPTER
    does not take (longer than 64, or other characters such as ®) gives its longest part ADAPTER takes, which the
    name still contains. "" when nothing of it fits."""
    name = name.strip()
    if ADAPTER.match(name):
        return name
    parts = sorted((p.strip() for p in re.findall(r"[\w #.()+-]+", name)), key=len, reverse=True)
    best = parts[0][:64].strip() if parts else ""
    return best if ADAPTER.match(best) else ""


def frame_gen_options() -> list[tuple[str, str]]:
    """The frame generation multiplier list as (value, label): Auto (0, nothing passed: the script's own choice), then
    2x to 6x (-FrameGen n). 3x and up are marked RTX 50: the runtime makes no more than the card does (fg.rs asks
    Streamline for its most), which is 2x on an RTX 40."""
    return [("0", t("Auto"))] + [(str(n), f"{n}x" if n == 2 else f"{n}x (RTX 50)") for n in FRAME_GEN if n]


def aspect_options(saved: str) -> list[tuple[str, str]]:
    """The window shape list as (value, label): Default (nothing passed, 16:9), the screen's (auto) and the usual
    shapes, then the saved shape when it is another one (W:H, a decimal: ASPECT takes them), kept as it is."""
    options = [("", t("Default (16:9)")), ("auto", t("Your screen's"))] + [(a, a) for a in ASPECTS if a and a != "auto"]
    if saved and saved not in ASPECTS:
        options.append((saved, saved))
    return options


def adapter_options(names: list[str], saved: str) -> list[tuple[str, str]]:
    """The Graphics card list as (value, label): Default first (empty: the script's own choice, Windows' default card),
    then each card by its name, then the saved value when no card gives it (an older choice, #1, a card taken out)."""
    options = [("", t("Default"))]
    for name in names:
        value = adapter_value(name)
        if value and value not in dict(options):
            options.append((value, name))
    if saved and saved not in dict(options):
        options.append((saved, saved))
    return options


def leonida_version(repo: str = REPO, git=_git) -> str:
    """The commit this copy is at, with its date ("zip copy" without .git)."""
    if not os.path.exists(os.path.join(repo, ".git")):
        return "zip copy"
    try:
        done = git(repo, "log", "-1", "--format=%h %cs")
    except (OSError, subprocess.TimeoutExpired):
        return "unknown (git did not run)"
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unknown"


def rail_version(repo: str = REPO, git=_git) -> str:
    """The branch and commit for the rail ("main 4910c5c2e"); "zip copy" without .git, "" when git does not run."""
    if not os.path.exists(os.path.join(repo, ".git")):
        return "zip copy"
    try:
        branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        commit = git(repo, "rev-parse", "--short", "HEAD")
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if commit.returncode != 0:
        return ""
    name = branch.stdout.strip() if branch.returncode == 0 else ""
    return f"{name} {commit.stdout.strip()}".strip()


def rail_text(version: str, card: str) -> str:
    """The rail's corner: the branch and commit (rail_version), then the graphics card, each when known."""
    return "\n".join(x for x in (version, card) if x)


# ---------------------------------------------------------------- Windows' commit limit (RAM + page file)

GIB = 1 << 30
# The Series X profile commits about 59 GB in all: 58.8 GB measured in an open-world run on a 48 GB PC, where a
# 52.8 GB commit limit (automatic page file) fell short and a fixed 32 GB page file (79.8 GB limit) left 0 seconds
# under pressure (d3d12/docs/windows-memory.md, "Fixed page file sizing for the Series X profile"). 64 GiB leaves
# room for Windows and the applications left open. Below it, long frames are likely, and every frame over 100 ms
# resets DLSS frame generation. Series S has no such total measured (that page only has one cutscene's peak, with
# gameplay unverified), so it gets no note.
SERIES_X_COMMIT_BYTES = 64 * GIB
COMMIT_TARGET_GB = 80   # what the note suggests reaching: the measured 79.8 GB limit


def _memory_status(windows: bool = WINDOWS):
    """GlobalMemoryStatusEx's answer, or None off Windows or when the call fails."""
    if not windows:
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status
    except (OSError, AttributeError, ImportError):
        return None


def commit_limit_bytes(windows: bool = WINDOWS) -> int | None:
    """Windows' current commit limit in bytes (GlobalMemoryStatusEx's ullTotalPageFile: RAM plus the page file, the
    second figure of Task Manager's "Committed"); None off Windows or when it cannot be read."""
    status = _memory_status(windows)
    if status is None or not status.ullTotalPageFile:
        return None
    return int(status.ullTotalPageFile)


def physical_memory_bytes(windows: bool = WINDOWS) -> int | None:
    """The PC's usable RAM in bytes (ullTotalPhys, read by the same call); None off Windows or when it cannot be
    read."""
    status = _memory_status(windows)
    if status is None or not status.ullTotalPhys:
        return None
    return int(status.ullTotalPhys)


def gb(n: int | None, digits: int = 0) -> str:
    """Bytes as Windows' GB (GiB, as Task Manager counts them); "?" when unknown."""
    return "?" if n is None else f"{n / GIB:.{digits}f}"


# ---------------------------------------------------------------- the Auto preset (LAUNCHER-AUTO-DETECT)

# Tiers after Darner (TrustNo1/Darner, GPL-3.0-or-later) rig.rs, commits fa6e1e1..cb4bc0d; adjusted to Mandy's own
# measurements. Darner cuts on the DXGI local budget (about 93 % of the card's memory); the launcher reads the card's
# own memory (qwMemorySize, as play-nvidia.ps1), and the same cut-offs fall between the sizes cards are sold in, so a
# 6 or 8 GB card is tier 1 either way, a 10 or 12 GB one tier 2, a 16 GB one tier 3, a 24 GB one tier 4.
#
# A mix of Darner's tiers and Mandy's measurements, as OreoFR chose (review of #3405). The render sizes are the DLSS
# modes' on the Series S output of 1080 lines (play-nvidia.ps1 $dlssScale): Ultra performance 1/3 = 640x360,
# Performance 1/2 = 960x540, Quality on Series S its own 2/3 = 1280x720; no new switch is needed for them.
# - tier 0, under 5.5 GB: Series S, DLSS Ultra performance (640x360; no DLSS: 540 lines), no frame generation.
#   Basis: Darner (player reports, 4-6 GB laptops); NOT measured by Mandy.
# - tier 1, 5.5 to 9 GB: Series S, DLSS Performance (960x540), frame generation Auto (2x on RTX 40/50). Basis: the
#   render is Darner's (measured there on an RTX 2070 SUPER 8 GB; more room on 8 GB), frame generation Mandy's (RTX
#   4070 Laptop 8 GB, 15-18 fps, 2x shows about 30, 2026-11-28, one PC; Darner leaves it off here).
# - tier 2, 9 to 14 GB: Series S, DLSS Quality (1280x720), frame generation Auto. Basis: both; Mandy runs Series S on
#   an RTX 3080 10 GB and an RTX 5070 12 GB (d3d12/docs/findings.md), Series X crashed at boot on a 12 GB card
#   (Darner's player reports).
# - tier 3, 14 to 20 GB: Series X 1440p: its defaults (2560x1440 output, the game's own upscaler at 1080 to 1440
#   lines), frame generation Auto. Basis: both; Mandy measured an RTX 4060 Ti 16 GB, 16-18 fps (README), and an RX
#   6800 16 GB, 14-16 fps. Darner renders 1440 natively with DLSS Quality; held 1440 lines measured slower here
#   (66-68 ms against 57-60, README), so the defaults stay.
# - tier 4, 20 GB and more: Series X, DLSS Quality, frame generation Auto. Basis: Mandy, an RTX 3090 24 GB, Series X
#   DLSS Quality 26.5-32.8 fps against 20.6-24.5 at 1440 lines (issue #3312, comment 8164).
#
# Caps: 16 GB of RAM or less -> tier 1, Series S 960x540 DLSS Performance (Darner's cap, player reports; here the
# Series X profile alone commits about 59 GB, memory_note); a laptop card -> Series S, at most tier 2 (Darner caps
# laptops; not measured by Mandy). Darner also caps RTX 20/30 at tier 2; Mandy's RTX 3090 run plays Series X, so
# RTX 20/30 keep their tier and only lose DLSS frame generation, which they do not have. Cards without DLSS (AMD,
# Intel, a GTX): DLSS off and no frame generation (FSR 3 stays a choice in Settings; not measured as a default), the
# profile of their tier at its own resolution (540 lines at tier 0). Unknown memory: tier 1.
AUTO_TIER_LIMITS = (int(5.5 * GIB), 9 * GIB, 14 * GIB, 20 * GIB)   # the first memory of tiers 1, 2, 3 and 4
AUTO_RAM_CAP = 16 * GIB + GIB // 2   # "16 GB" PCs show a little under 16 GiB
AUTO_KEYS = ("series_s", "series_x", "dlss", "dlss_mode", "resolution", "frame_gen", "no_frame_gen", "fsr_frame_gen")
AUTO_DLSS_MODES = ("ultra", "performance", "quality", "", "quality")   # by tier, with DLSS
# The render each DLSS mode gives on the Series S profile (1080 output lines), for the summary line.
SERIES_S_RENDER = {"ultra": "640x360", "performance": "960x540", "quality": "1280x720"}
RTX_SERIES = re.compile(r"RTX\s*(\d\d)\d\d", re.I)   # RTX 2070 -> 20, RTX 4090 -> 40, RTX 5070 Ti -> 50


def auto_tier(vram: int) -> int:
    """The tier of a card's memory in bytes (AUTO_TIER_LIMITS): 0 under 5.5 GB up to 4 at 20 GB and more; 1 when the
    memory is unknown (0), the tier measured on the most PCs."""
    if vram <= 0:
        return 1
    return sum(1 for limit in AUTO_TIER_LIMITS if vram >= limit)


def auto_card(entries: list, adapter: str = "") -> tuple[str, int]:
    """(name, memory in bytes) of the card the Auto preset judges, from the display class `entries` (read_entries):
    among the cards the Graphics card list's `adapter` names (all when it is empty or names none, as card_facts), the
    one with the most memory, an NVIDIA one first on a tie. ("", 0) when no card is read."""
    cards = card_entries(entries)
    wanted = adapter.strip().lower()
    judged = [c for c in cards if wanted and wanted in c["name"].lower()] or cards
    if not judged:
        return "", 0
    best = max(judged, key=lambda c: (c["memory"], card_vendor(c["name"]) == "nvidia"))
    return best["name"], best["memory"]


def auto_pick(vram: int, ram: int | None, name: str) -> dict:
    """The Auto preset for a card with `vram` bytes of its own memory (0: unknown) named `name` ("" when none was
    read) on a PC with `ram` bytes of RAM (None or 0: unknown), as the table above: {"tier", "memory_tier" (before the
    caps), "cap" ("ram", "laptop" or ""), "vram", "ram", "name"} and the settings of AUTO_KEYS but series_x (Windows:
    apply_auto). Pure: nothing is read here."""
    memory_tier = auto_tier(vram)
    tier, cap = memory_tier, ""
    if ram and ram <= AUTO_RAM_CAP and tier > 1:
        tier, cap = 1, "ram"
    if "laptop" in name.lower() and tier > 2:
        tier, cap = 2, "laptop"
    vendor = card_vendor(name)
    rtx = vendor == "nvidia" and "rtx" in name.lower()
    dlss = rtx or not name.strip()   # nothing read: the script's own defaults, as card_facts assumes NVIDIA
    series = RTX_SERIES.search(name)
    series = int(series.group(1)) if series and rtx else None
    # DLSS frame generation: RTX 40 and later (or an RTX the name does not date, where the script decides), never at
    # tier 0. Auto passes nothing, so play-nvidia.ps1's own rule (2x on RTX 40/50 with NVIDIA's files) still holds.
    frame_gen = dlss and tier > 0 and (series is None or series >= 40)
    return {"tier": tier, "memory_tier": memory_tier, "cap": cap, "vram": vram, "ram": ram or 0, "name": name,
            "series_s": tier <= 2, "dlss": dlss,
            "dlss_mode": AUTO_DLSS_MODES[tier] if dlss else "",
            "resolution": "540" if tier == 0 and not dlss else "",
            "frame_gen": 0, "no_frame_gen": not frame_gen, "fsr_frame_gen": False}


def apply_auto(settings: dict, pick: dict, windows: bool = WINDOWS) -> dict:
    """`settings` with the picture and frame generation settings of `pick` (auto_pick), the others as they are. On
    Windows Series X is the script's default (series_x stays off, no -SeriesX); on Linux it is --series-x."""
    out = dict(settings)
    for key in AUTO_KEYS:
        if key in pick:
            out[key] = pick[key]
    out["series_x"] = not pick["series_s"] and not windows
    return normalise(out)


def auto_summary(pick: dict) -> str:
    """What the Auto preset picks, in one line: "Series S 960x540, DLSS Performance, frame generation Auto (8 GB card,
    32 GB of RAM)"."""
    if pick["series_s"]:
        render = SERIES_S_RENDER.get(pick["dlss_mode"], "") if pick["dlss"] else ""
        parts = ["Series S " + render if render else "Series S"]
    else:
        parts = ["Series X 1440p" if not pick["dlss_mode"] else "Series X"]
    modes = {"quality": t("Quality"), "balanced": t("Balanced"), "performance": t("Performance"),
             "ultra": t("Ultra performance")}
    if pick["dlss"] and pick["dlss_mode"]:
        parts.append(t("DLSS {mode}", mode=modes[pick["dlss_mode"]]))
    elif pick["dlss"] and pick["series_s"]:
        parts.append("DLSS")
    elif not pick["dlss"]:
        parts.append(t("no DLSS"))
    if pick["resolution"]:
        parts.append(t("{lines} lines", lines=pick["resolution"]))
    parts.append(t("no frame generation") if pick["no_frame_gen"] else t("frame generation Auto"))
    card = t("{gb} GB card", gb=gb(pick["vram"])) if pick["vram"] else t("card memory not read")
    where = card + (", " + t("{gb} GB of RAM", gb=gb(pick["ram"])) if pick["ram"] else "")
    return ", ".join(parts) + f" ({where})"


def auto_first_start(settings: dict, entries: list, ram: int | None, path: str | None = None,
                     windows: bool = WINDOWS) -> tuple[dict, dict | None]:
    """At the first start (settings["auto_offered"] off: no settings file yet, or one the installed app's first start
    wrote with only its repository), the Auto preset applied once and saved, with auto_offered on so it never runs
    again: (settings, the pick). Otherwise, and off Windows, (settings, None) unchanged: settings a player saved are
    never replaced."""
    if settings.get("auto_offered") or not windows:
        return settings, None
    name, vram = auto_card(entries, settings.get("adapter", ""))
    pick = auto_pick(vram, ram, name)
    settings = apply_auto(settings, pick, windows)
    settings["auto_offered"] = True
    try:
        save_settings(settings, path)
    except OSError:
        pass
    return settings, pick


def memory_note(series_x: bool, commit_limit: int | None, total_phys: int | None, short: bool = False) -> str | None:
    """The warning for a commit limit too low for the Series X profile: the long one under Settings' Profile, the
    `short` one on the Play card. None with Series S, a limit of SERIES_X_COMMIT_BYTES or more, or an unknown limit.
    Only a warning: PLAY and its command stay the same."""
    if not series_x or commit_limit is None or commit_limit >= SERIES_X_COMMIT_BYTES:
        return None
    if short:
        return t("Series X needs about 59 GB of memory (RAM + page file), this PC has {limit} GB: expect stutters",
                 limit=gb(commit_limit, 1))
    return t("This PC: {ram} GB of RAM, {limit} GB of memory with the page file. The Series X profile alone needs "
             "about 59 GB, whatever the DLSS and ray tracing settings, plus room for Windows and your apps (64 GB in "
             "all): expect stutters and frame generation cutting in and out. Use Series S, or a fixed page file that "
             "brings it to about {target} GB.",
             ram=gb(total_phys), limit=gb(commit_limit, 1),
             target=COMMIT_TARGET_GB)


def page_file_steps(total_phys: int | None) -> str:
    """How to set a fixed page file, for the note's tooltip, with the size that brings RAM + page file to about
    COMMIT_TARGET_GB (rounded up to a whole GB) when the RAM is known."""
    steps = t("Fixed page file: Win+R, sysdm.cpl > Advanced > Performance Settings > Advanced > Virtual memory > "
              "Change. Untick the automatic size, choose Custom size, then Set, OK and restart Windows.")
    if total_phys:
        mb = max(1024, -(-(COMMIT_TARGET_GB * GIB - total_phys) // GIB) * 1024)
        steps += "\n" + t("Here: {mb} MB as initial and maximum size (RAM + page file: about {target} GB).",
                          mb=mb, target=COMMIT_TARGET_GB)
    return steps + "\n" + t("More in d3d12/docs/windows-memory.md.")


def head_branch(repo: str = REPO, git=_git) -> str:
    """The copy's branch ("" for a zip copy, a detached HEAD or when git does not run)."""
    if not os.path.exists(os.path.join(repo, ".git")):
        return ""
    try:
        done = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    except (OSError, subprocess.TimeoutExpired):
        return ""
    name = done.stdout.strip() if done.returncode == 0 else ""
    return "" if name == "HEAD" else name


def channel_lines(channel: str, branch: str, built: str = "") -> list[str]:
    """Copy info's lines on the copy in use: its branch, and on beta "Channel: beta" with BETA.md's build line."""
    lines = [f"Branch: {branch}"] if branch else []
    if channel == "beta":
        lines.append("Channel: beta")
        if built:
            lines.append(f"Beta: {built}")
    return lines


def info_text(settings: dict, version: str, cards: list[tuple[str, str]], python: str, tk_version: str,
              system: str, memory: tuple = (None, None), channel: list[str] | None = None,
              files: list[str] | None = None) -> str:
    """What "Copy my info" puts on the clipboard, to paste when asking for help: the Mandy commit, its branch and
    channel (`channel`: channel_lines), the cards and drivers, Windows, the RAM and commit limit (`memory`:
    commit_limit_bytes, physical_memory_bytes), Python and the options PLAY passes, then `files`
    (file_check_info_lines: every game file missing or of another size, names relative to the game folder). No folder
    names: they can carry the user's name."""
    lines = ["Mandy launcher info", f"Mandy: {version}", *(channel or [])]
    for name, driver in cards or [("unknown", "")]:
        shown = driver
        if "nvidia" in name.lower() and nvidia_driver(driver):
            shown = f"{nvidia_driver(driver)} ({driver})"
        lines.append(f"GPU: {name}" + (f", driver {shown}" if shown else ""))
    lines.append(f"System: {system}")
    limit, phys = memory
    lines.append(f"Memory: {gb(phys, 1)} GB RAM, commit limit (RAM + page file) {gb(limit, 1)} GB")
    lines.append(f"Python: {python}, Tk {tk_version}")
    lines.append("Options: " + (" ".join(switch_args(settings)) or "(defaults)"))
    extra = extra_variables(settings)
    if extra:
        lines.append("Variables: " + "; ".join(f"{k}={v}" for k, v in extra.items()))
    lines.append("Game folder found: " + ("yes" if game_exe_present(settings.get("game_dir", "")) else "no"))
    lines.extend(files or [])
    return "\n".join(lines) + "\n"


def _bug_report_module():
    """tools/bug_report_info.py, loaded by path (`python -I` leaves this folder off sys.path)."""
    path = resource_path("bug_report_info.py")
    spec = importlib.util.spec_from_file_location("bug_report_info", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("bug_report_info", module)
    spec.loader.exec_module(module)
    return module


def bug_report_text(settings: dict, repo: str = REPO, logs: str | None = None, windows: bool = WINDOWS,
                    git=_git, system: str | None = None, card: dict | None = None, channel: str | None = None) -> str:
    """What "Copy info for a bug report" puts on the clipboard (tools/bug_report_info.py): the commit (leonida_version),
    Windows, the card the runtime's newest play log in the logs folder names, the play settings in effect (the profile
    the next PLAY runs, the switches it passes, the LEONIDA_* values it sets) and that log's last error lines, scrubbed.
    No game data, no folder names. Reads a log and runs git: not on the window's thread. `card` (card_facts of the
    chosen card) makes the switches the ones PLAY passes on it (for_card): no DLSS shown for an AMD or Intel card
    (#3336); without it an NVIDIA card is assumed, as card_facts does when nothing was read. With a game folder, the
    game file check's line at the end, with the first files that differ (file_check_info_lines; all of them are in Copy
    my info and the play log), then the last full check's (Tools > Check game files: full_check_info_lines)."""
    info = _bug_report_module()
    menu = read_menu_settings(repo) if windows else {}
    values = launch_values(settings, menu, windows)
    variables = {k: v for k, v in values.items() if k not in ("console", "from")}
    variables.update(extra_variables(settings))
    folder = logs if logs is not None else logs_dir()
    path = info.newest_play_log(folder)
    head, tail = info.read_log_ends(path) if path else (None, None)
    if path and head == "" and tail == "":
        head = tail = None
    text = info.build_report(
        leonida_version(repo, git),
        system or f"{platform.system()} {platform.release()} ({platform.version()})",
        values["console"], switch_args(for_card(settings, card or {})), variables, head, tail,
        nvidia=(card or {}).get("nvidia", True), branch=head_branch(repo, git),
        beta=beta_built_line(repo) if (CHANNEL if channel is None else channel) == "beta" else None,
        launch=info.launch_result(info.newest_logs(folder)[1]))
    full = full_check_info_lines(folder, FILE_CHECK_SHOWN)
    if not game_exe_present(settings.get("game_dir", "")):
        return text + "".join(line + "\n" for line in full)
    check = check_game_files(settings, repo)
    files = [check["note"] + (":" if check["problems"] else ""), *file_check_list(check["problems"]), *full]
    return text + "".join(line + "\n" for line in files if line)


def enable_dpi_awareness(windows: bool = WINDOWS) -> None:
    """Tells Windows the window draws at the screen's own scale, so its text is not a blurred, stretched bitmap.
    System-wide awareness: Tk does not follow a window moved to a monitor of another scale."""
    if not windows:
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (OSError, AttributeError):
            ctypes.windll.user32.SetProcessDPIAware()
    except (OSError, AttributeError, ImportError):
        pass


# ---------------------------------------------------------------- What's new (CHANGELOG.md, LAUNCHER-WHATS-NEW)

# CHANGELOG.md (docs: CHANGELOG-BY-DAY): one "## <Month D, YYYY>" section per UTC day, newest first, "### <category>"
# subsections, "- " lines with their pull requests at the end, "  - " lines under one of them. The page shows the lines
# an update brought: the file at the commit before it against the file after it, entry by entry (a rewrapped line is
# the same entry; one moved to another day is not new). Nothing is fetched: the copy is already up to date.
CHANGELOG_FILE = "CHANGELOG.md"
KNOWN_ISSUES = "known issues"   # the category shown in the warning colour (compared lower-case)
WHATS_NEW_KEY = "whats_new"     # the settings key: JSON, one record per copy ("main", "beta"), see news_state
_REFS = re.compile(r"\s*\(([^()]*#\d+[^()]*)\)[.;:,]?\s*$")


def changelog_plain(text: str) -> str:
    """A changelog line as the page shows it: no Markdown marks (bold, code spans, links), spaces collapsed."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def changelog_item(raw: str) -> dict:
    """One bullet's text (its wrapped lines joined) as {"text", "refs"}: the pull requests of a closing "(#N, ...)"
    apart, to show them on the side."""
    text = changelog_plain(raw)
    m = _REFS.search(text)
    if m and m.start() > 0:
        return {"text": text[:m.start()].rstrip(" ;,"), "refs": m.group(1).strip()}
    return {"text": text, "refs": ""}


def parse_changelog(text: str) -> list[dict]:
    """CHANGELOG.md as days, newest first as written: [{"day": "December 4, 2026", "categories": [{"name": "Graphics"
    (or "" for lines before any ###), "entries": [{"text", "refs", "subs": [{"text", "refs"}], "key"}]}]}]. A day
    heading is kept as written; "key" (the entry's Markdown with its sub-lines, spaces collapsed) is what
    changelog_news compares. Text before the first day (the intro) is not an entry."""
    days: list[dict] = []
    entry = sub = None
    raw_entry: list[str] = []

    def close():
        nonlocal entry, sub
        if entry is not None:
            entry["key"] = re.sub(r"\s+", " ", "\n".join(raw_entry)).strip()
            first = changelog_item(entry.pop("_raw"))
            entry.update(first)
            entry["subs"] = [changelog_item(s) for s in entry["subs"]]
        entry = sub = None

    for line in (text or "").splitlines():
        stripped = line.strip()
        if line.startswith("## "):
            close()
            days.append({"day": stripped[3:].strip(), "categories": []})
            continue
        if not days:
            continue
        day = days[-1]
        if line.startswith("### "):
            close()
            day["categories"].append({"name": stripped[4:].strip(), "entries": []})
            continue
        if line.startswith("#"):
            close()
            continue
        if not stripped:
            continue   # a blank line inside a list: the next "- " starts the next entry
        indent = len(line) - len(line.lstrip())
        if indent == 0 and re.match(r"^[-*+] ", line):
            close()
            if not day["categories"]:
                day["categories"].append({"name": "", "entries": []})
            entry = {"_raw": stripped[2:], "subs": []}
            raw_entry[:] = [stripped]
            day["categories"][-1]["entries"].append(entry)
            continue
        if entry is None:
            continue   # a paragraph under a day: not a change
        raw_entry.append(stripped)
        if re.match(r"^[-*+] ", stripped):
            entry["subs"].append(stripped[2:])
            sub = len(entry["subs"]) - 1
        elif sub is not None:
            entry["subs"][sub] += " " + stripped
        else:
            entry["_raw"] += " " + stripped
    close()
    for day in days:
        day["categories"] = [c for c in day["categories"] if c["entries"]]
    return days


def changelog_count(days: list[dict]) -> int:
    """How many changes `days` hold (an entry with its sub-lines counts once)."""
    return sum(len(c["entries"]) for d in days for c in d["categories"])


def changelog_categories(days: list[dict]) -> list[str]:
    """The categories present in `days`, in their first order, once each (the page's filter row)."""
    seen: list[str] = []
    for day in days:
        for category in day["categories"]:
            if category["name"] and category["name"] not in seen:
                seen.append(category["name"])
    return seen


def is_known_issues(name: str) -> bool:
    return (name or "").strip().lower() == KNOWN_ISSUES


def changelog_news(old_text: str | None, new_text: str) -> list[dict]:
    """The entries of `new_text` that `old_text` (the file before the update) did not have, in parse_changelog's
    shape, days and categories without new entries left out. Entries are compared whole (a rewrapped line is not new;
    the same entry twice counts twice). Without a previous file (`old_text` None or without any day: a first start,
    a copy from before CHANGELOG.md), the latest day."""
    new = parse_changelog(new_text)
    old = parse_changelog(old_text) if old_text else []
    if not old:
        return new[:1]
    from collections import Counter
    left = Counter(e["key"] for d in old for c in d["categories"] for e in c["entries"])
    out = []
    for day in new:
        categories = []
        for category in day["categories"]:
            fresh = []
            for entry in category["entries"]:
                if left[entry["key"]] > 0:
                    left[entry["key"]] -= 1
                else:
                    fresh.append(entry)
            if fresh:
                categories.append({"name": category["name"], "entries": fresh})
        if categories:
            out.append({"day": day["day"], "categories": categories})
    return out


def changelog_filter(days: list[dict], category: str) -> list[dict]:
    """`days` with only `category` ("" = all of them)."""
    if not category:
        return days
    out = []
    for day in days:
        kept = [c for c in day["categories"] if c["name"] == category]
        if kept:
            out.append({"day": day["day"], "categories": kept})
    return out


def read_changelog(repo: str) -> str | None:
    """The copy's CHANGELOG.md as it is on disk; None when it has none (an old copy)."""
    try:
        with open(os.path.join(repo, CHANGELOG_FILE), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def changelog_at(repo: str, commit: str, git=_git) -> str | None:
    """CHANGELOG.md as it was at `commit` (git show); None when git cannot say (no such commit, no file then)."""
    if not commit or not re.fullmatch(r"[0-9a-fA-F]{7,64}", commit):
        return None
    try:
        done = git(repo, "show", f"{commit}:{CHANGELOG_FILE}")
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def repo_head(repo: str, git=_git) -> str:
    """The copy's HEAD as a full hash; "" for a zip copy or when git does not run."""
    if not os.path.exists(os.path.join(repo, ".git")):
        return ""
    try:
        done = git(repo, "rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return ""
    head = done.stdout.strip() if done.returncode == 0 else ""
    return head if re.fullmatch(r"[0-9a-f]{40,64}", head) else ""


NEWS_BLANK = {"head": "", "from": "", "to": "", "unseen": 0, "toast": False}


def news_state(settings: dict, channel: str) -> dict:
    """The copy's What's new record from the settings: "head" (the commit the launcher last saw the copy at), "from"
    and "to" (the update the page shows; "from" "" = the latest day), "unseen" (the rail's badge, 0 once the page was
    opened) and "toast" (the "Mandy updated" banner still to show, after a restart too)."""
    try:
        data = json.loads(settings.get(WHATS_NEW_KEY) or "{}")
    except (TypeError, ValueError):
        data = {}
    record = data.get(channel) if isinstance(data, dict) else None
    state = dict(NEWS_BLANK)
    if isinstance(record, dict):
        for key, default in NEWS_BLANK.items():
            value = record.get(key, default)
            if type(value) is type(default):
                state[key] = value
    state["unseen"] = max(0, state["unseen"])
    return state


def news_store(settings: dict, channel: str, state: dict) -> str:
    """The settings' WHATS_NEW_KEY value with `channel`'s record set to `state` (the other copy's kept)."""
    try:
        data = json.loads(settings.get(WHATS_NEW_KEY) or "{}")
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[channel] = {key: state.get(key, default) for key, default in NEWS_BLANK.items()}
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def news_after(state: dict, head: str, changelog: str | None, old_changelog=None) -> dict:
    """The record once the copy is at `head` (after Update Mandy, or found moved at a start). `changelog` is the file
    now (None: the copy has none: no badge, no banner); old_changelog(commit) reads it at an earlier commit. The first
    time (no "head" noted) only notes it. When HEAD moved, the update's new entries are counted from the commit before
    it, or from the one before the update whose news the player has not opened yet (two updates, one page); entries
    found -> the badge and the banner, none -> the record of the last news is left as it was."""
    state = dict(state)
    if not head:
        return state
    if changelog is None:
        state.update(head=head, unseen=0, toast=False)
        return state
    before = state["head"]
    state["head"] = head
    if not before or before == head:
        return state
    base = state["from"] if state["unseen"] and state["from"] else before
    old = old_changelog(base) if old_changelog else None
    count = changelog_count(changelog_news(old, changelog)) if old is not None else 0
    if count:
        state.update({"from": base, "to": head, "unseen": count, "toast": True})
    return state


def news_page(state: dict, changelog: str | None, old_changelog=None) -> dict:
    """What the What's new page shows: {"missing": no CHANGELOG.md, "days": the update's new entries (the latest day
    without an update noted, or when the file before it cannot be read), "first": no update to compare,
    "from"/"to": the update's commits}."""
    if changelog is None:
        return {"missing": True, "days": [], "first": True, "from": "", "to": ""}
    old = old_changelog(state["from"]) if (old_changelog and state["from"]) else None
    days = changelog_news(old, changelog)
    first = old is None or not parse_changelog(old)
    return {"missing": False, "days": days, "first": first, "from": "" if first else state["from"],
            "to": "" if first else state["to"]}


def news_toast_text(days: list[dict]) -> str:
    """The banner's second line: the first new entry, and how many more."""
    entries = [e for d in days for c in d["categories"] for e in c["entries"]]
    if not entries:
        return ""
    first = entries[0]["text"].rstrip(":;,. ")
    if len(first) > 90:
        first = first[:87].rstrip() + "…"
    return t("{first}, and {n} more.", first=first, n=len(entries) - 1) if len(entries) > 1 else first + "."


# ---------------------------------------------------------------- the Direct3D 12 runtime (LAUNCHER-D3D12-RUNTIME)

# leonida.exe asks Windows for the D3D12Core.dll in the D3D12 folder beside it, else for Windows' own
# (d3d12/apps/leonida/src/agility.rs). Windows 11's own is enough; Windows 10's stops at shader model 6.5 and refuses
# the translated pipelines (d3d12/README.md), so there an Agility SDK version is needed. The menu offers the versions
# d3d12/scripts/get-d3d12.ps1 pins (its switch on $Version, each with the package's and the DLL's SHA-256) that carry a
# marker on their block's first line: "# recommended" (the newest that passed in game, one at most, listed first),
# "# tested in game: PASS" (passed an in-game run), "# experimental:" (listed after the tested ones, with a warning) or "# preview:" (one at most, last, only with Windows Developer Mode on). An
# unmarked version stays usable from the command line and is not offered. The script downloads from nuget.org and
# checks both hashes and Microsoft's signature; the launcher runs it as it is (Get-D3D12.cmd only adds a pause).
D3D12_SCRIPT = ("d3d12", "scripts", "get-d3d12.ps1")
D3D12_WINDOWS = "windows"        # the choice "Windows (built in)": no D3D12 folder beside leonida.exe
D3D12_KEY = "d3d12_runtime"      # the settings key: JSON, the choice per copy ("main", "beta")
D3D12_FALLBACK = "1.614.1"       # Windows 10's version when the script marks none as tested
WINDOWS_11_BUILD = 22000
_AGILITY_VERSION = r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?"
_MARKERS = (("recommended", re.compile(r"^#\s*recommended\b", re.I)),
            ("tested", re.compile(r"^#\s*tested in game:\s*PASS\b", re.I)),
            ("experimental", re.compile(r"^#\s*experimental:", re.I)),
            ("preview", re.compile(r"^#\s*preview:", re.I)))
# Windows Developer Mode, as d3d12 host.rs developer_mode() reads it (HKLM, DWORD AllowDevelopmentWithoutDevLicense = 1).
DEVELOPER_MODE_KEYS = (r"SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock",
                       r"SOFTWARE\Policies\Microsoft\Windows\Appx")


def agility_entries(script: str) -> list[dict]:
    """The Agility SDK versions get-d3d12.ps1 pins, as {"version", "kind"} ("tested", "experimental", "preview" or ""
    for an unmarked one, from the first line of the version's block), the script's default
    (`[string]$Version = '...'`) first, the others in the script's order."""
    m = re.search(r"switch\s*\(\s*\$Version\s*\)\s*\{(.*?)\n\s*default\b", script or "", re.S | re.I)
    entries = []
    if m:
        for case in re.finditer(r"^\s*'(" + _AGILITY_VERSION + r")'\s*\{[ \t]*\r?\n[ \t]*([^\r\n]*)", m.group(1),
                                re.M):
            first = case.group(2).strip()
            kind = next((name for name, marker in _MARKERS if marker.match(first)), "")
            entries.append({"version": case.group(1), "kind": kind})
    default = re.search(r"\[string\]\s*\$Version\s*=\s*'(" + _AGILITY_VERSION + ")'", script or "", re.I)
    if default:
        entries.sort(key=lambda e: e["version"] != default.group(1))
    return entries


def agility_versions(script: str) -> list[str]:
    """Every version the script pins, marked or not, its default first."""
    return [e["version"] for e in agility_entries(script)]


def d3d12_menu(entries: list[dict]) -> list[dict]:
    """The versions the menu offers, in its order: the recommended one (the first marked so; another one marked so
    counts as tested), the other tested ones (the script's default first), the experimental ones, then the first
    preview; unmarked versions are left out."""
    marked = [e for e in entries if e["kind"] == "recommended"]
    recommended = marked[:1]
    tested = [e if e["kind"] == "tested" else dict(e, kind="tested") for e in entries
              if e["kind"] == "tested" or e in marked[1:]]
    experimental = [e for e in entries if e["kind"] == "experimental"]
    preview = [e for e in entries if e["kind"] == "preview"][:1]
    return recommended + tested + experimental + preview


def d3d12_default(build: int, entries: list[dict]) -> str:
    """The choice with nothing chosen: Windows' own on Windows 11; on Windows 10 the first version that passed in game
    in the script's order, its default first (never an experimental or preview one), D3D12_FALLBACK when the script
    marks none."""
    if build >= WINDOWS_11_BUILD:
        return D3D12_WINDOWS
    tested = [e["version"] for e in entries if e["kind"] in ("tested", "recommended")]
    return tested[0] if tested else D3D12_FALLBACK


def d3d12_choices(build: int, entries: list[dict], developer_mode: bool = False) -> list[dict]:
    """The menu as {"value", "label", "kind", "enabled"}: "Windows (built in)" on Windows 11 only, then d3d12_menu's
    versions. A preview needs Windows Developer Mode: without it, it is listed but cannot be picked."""
    out = []
    if build >= WINDOWS_11_BUILD:
        out.append({"value": D3D12_WINDOWS, "label": t("Windows (built in)"), "kind": "", "enabled": True})
    for entry in d3d12_menu(entries):
        version, kind = entry["version"], entry["kind"]
        label = t("Agility SDK {version}", version=version)
        if kind == "recommended":
            label += " " + t("(recommended)")
        elif kind == "experimental":
            label += " " + t("(experimental)")
        elif kind == "preview":
            label += " " + t("(preview, needs Developer Mode)")
        out.append({"value": version, "label": label, "kind": kind,
                    "enabled": kind != "preview" or developer_mode})
    return out


def d3d12_warning(kind: str) -> str:
    """What the player reads when picking an experimental or preview version ("" for the others)."""
    if kind == "experimental":
        return t("Experimental: it stuttered on an RTX 3090. Go back if anything goes wrong.")
    if kind == "preview":
        return t("Preview: may break anything. Go back if needed.")
    return ""


def developer_mode(read=None) -> bool:
    """Whether Windows Developer Mode is on (read only, never changed): AllowDevelopmentWithoutDevLicense = 1 under
    either DEVELOPER_MODE_KEYS of HKLM. `read(key, name)` returns the value or raises OSError (winreg by default)."""
    if read is None:
        if not WINDOWS:
            return False
        import winreg

        def read(key, name):
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return winreg.QueryValueEx(handle, name)[0]
    for key in DEVELOPER_MODE_KEYS:
        try:
            if read(key, "AllowDevelopmentWithoutDevLicense") == 1:
                return True
        except OSError:
            continue
    return False


def d3d12_action(choice: str) -> tuple[str, str]:
    """What a choice does to the copy's D3D12 folder: ("remove", "") for Windows' own, ("fetch", version)."""
    return ("remove", "") if choice == D3D12_WINDOWS else ("fetch", choice)


def d3d12_folder(repo: str) -> str:
    """The D3D12 folder beside the copy's leonida.exe (target\\diag, the build play-nvidia.ps1 runs)."""
    return os.path.join(repo, "d3d12", "target", "diag", "D3D12")


def d3d12_command(repo: str, version: str) -> list[str]:
    """get-d3d12.ps1 for `version` into the copy's D3D12 folder (its own default folder)."""
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(repo, *D3D12_SCRIPT),
            "-Version", version]


def dll_file_version(data: bytes) -> str:
    """A DLL's file version from its VS_FIXEDFILEINFO ("1.614.1", "10.0.26100.1"), "" without one. Agility SDK files
    are 1.<sdk>.<patch>.0: the trailing .0 is dropped for them."""
    at = data.find(b"\xbd\x04\xef\xfe")
    if at < 0 or len(data) < at + 16:
        return ""
    most, least = int.from_bytes(data[at + 8:at + 12], "little"), int.from_bytes(data[at + 12:at + 16], "little")
    parts = [most >> 16, most & 0xFFFF, least >> 16, least & 0xFFFF]
    if parts[0] == 1 and parts[3] == 0:
        parts = parts[:3]
    return ".".join(str(p) for p in parts)


def file_version(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return dll_file_version(f.read())
    except OSError:
        return ""


def d3d12_from_log(text: str) -> str:
    """The Agility SDK version leonida.exe said it asked Windows for ("1.621"), "" when the log does not say: it
    writes the line only for a D3D12 folder whose version is not the one it was tested with (agility.rs)."""
    m = re.search(r"is the D3D12 Agility SDK 1\.(\d+): asking Windows", text or "")
    return f"1.{m.group(1)}" if m else ""


def d3d12_on_disk(folder_version: str, versions: list[str]) -> str:
    """The choice the copy's folder holds: its version's (the closest pinned one, by 1.<sdk>), or Windows' own."""
    if not folder_version:
        return D3D12_WINDOWS
    for version in versions:
        if folder_version == version or folder_version.split(".")[:2] == version.split(".")[:2]:
            return version
    return folder_version


def d3d12_status(folder_version: str, log_version: str, windows_version: str, build: int) -> str:
    """The line beside the menu: the last start's runtime when its log names one, else what is in the D3D12 folder
    (or Windows' own runtime where there is none)."""
    if log_version:
        head = t("Last start: Agility {version}", version=log_version)
    elif folder_version:
        head = t("D3D12 folder: Agility {version} (the runtime logs this only for test versions)",
                 version=folder_version)
    elif build and build < WINDOWS_11_BUILD:
        return t("No D3D12 folder: Windows 10 needs an Agility SDK version, choose one.")
    else:
        head = t("No D3D12 folder: Windows' own runtime")
        if windows_version:
            head += " " + t("(built in {version})", version=windows_version)
    return head


def d3d12_saved(settings: dict, channel: str) -> str:
    try:
        data = json.loads(settings.get(D3D12_KEY) or "{}")
    except (TypeError, ValueError):
        return ""
    value = data.get(channel, "") if isinstance(data, dict) else ""
    return value if isinstance(value, str) else ""


def d3d12_store(settings: dict, channel: str, choice: str) -> str:
    try:
        data = json.loads(settings.get(D3D12_KEY) or "{}")
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[channel] = choice
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def windows_build_number() -> int:
    if not WINDOWS:
        return 0
    try:
        return int(sys.getwindowsversion().build)
    except (AttributeError, ValueError):
        return 0


def newest_play_log(folder: str) -> str:
    """The start of the newest play log (leonida.exe writes the runtime line first thing), "" without one: the
    runtime's own -Log file of the last start when it wrote one, else the launcher's log of it (bug_report_info's
    newest_play_log, the same choice as Copy info)."""
    try:
        newest = _bug_report_module().newest_play_log(folder)
        if not newest:
            return ""
        with open(newest, "rb") as f:
            return f.read(256 * 1024).decode("utf-8", errors="replace")
    except OSError:
        return ""


# ---------------------------------------------------------------- the launcher's play log (LAUNCHER-PLAY-LOG)

# Every PLAY writes %LOCALAPPDATA%\Leonida\logs\play-launcher-<date>-<time>-<pid>.log from its first step, before the
# scripts run: the time, the copy (channel, branch, commit), the switches and LEONIDA_* values, the command, the
# scripts' and the game's output (the runtime's stderr when -Log is off) and how it ended ("Result:" lines: the exit
# code, or why it never started). A start that fails before the runtime logs anything (no game folder, a missing
# build, a script error, a fetch that cannot start) still leaves a file for Copy info. The idea, a log written for a
# start that fails while it is prepared, is Darner's (apps/darner/src/play.rs record_startup_error and log_file:
# the process id in the name, the newest ten kept); written again here for the Python launcher and its scripts.
LAUNCH_LOG_PREFIX = "play-launcher-"
LAUNCH_LOGS_KEPT = 10
LAUNCH_LOG_OUTPUT_BYTES = 32 * 1024 * 1024   # the output copied in at most; the Result line always comes after


def launch_log_name(now: float | None = None, pid: int | None = None) -> str:
    """play-launcher-<YYYYMMDD-HHMMSS>-<pid>.log in local time (bug_report_info.LAUNCH_LOG reads the time back): two
    starts in one second (a launcher beside another) get two files."""
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() if now is None else now))
    return f"{LAUNCH_LOG_PREFIX}{stamp}-{os.getpid() if pid is None else pid}.log"


def launch_log_header(settings: dict, repo: str = REPO, git=_git, channel: str | None = None,
                      extra: dict | None = None, now: float | None = None) -> list[str]:
    """The first lines of a launcher play log: when, which copy (channel, branch, commit), the switches PLAY passes
    and the LEONIDA_* values it sets (extra_variables, with beta's saves folder). Home folders are scrubbed when the
    lines are written (LaunchLog)."""
    now = time.time() if now is None else now
    channel = CHANNEL if channel is None else channel
    variables = {**beta_saves_variable(settings, channel), **extra_variables(settings, extra)}
    return [
        "Mandy launcher play log",
        "Started: " + time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
        + time.strftime(" (UTC %Y-%m-%dT%H:%M:%SZ)", time.gmtime(now)),
        f"Channel: {channel}",
        f"Branch: {head_branch(repo, git) or '(none)'}",
        f"Commit: {leonida_version(repo, git)}",
        f"System: {platform.system()} {platform.release()} ({platform.version()})",
        "Options: " + (" ".join(switch_args(settings)) or "(defaults)"),
        "Variables: " + ("; ".join(f"{k}={v}" for k, v in variables.items()) or "(none)"),
    ]


class LaunchLog:
    """One PLAY's launcher log (LAUNCHER-PLAY-LOG). Every write goes to the file at once (flushed), with home folders
    as %USERPROFILE%; the reader thread copies the output in while the window's thread notes the steps, hence the
    lock. After `fail` or `exited` the file is closed and further writes do nothing."""

    def __init__(self, path: str, handle):
        self.path = path
        self._file = handle
        self._lock = threading.Lock()
        self._copied = 0
        self._cut = False
        self._home = _bug_report_module()

    @classmethod
    def start(cls, folder: str, lines: list[str], now: float | None = None, pid: int | None = None):
        """Makes `folder`, removes our older logs beyond LAUNCH_LOGS_KEPT (the runtime's play-*.log are
        play-nvidia.ps1's to prune) and opens a new one with `lines`; None when the folder cannot be written."""
        try:
            os.makedirs(folder, exist_ok=True)
            ours = sorted(n for n in os.listdir(folder) if n.startswith(LAUNCH_LOG_PREFIX) and n.endswith(".log"))
            for gone in ours[:max(0, len(ours) - (LAUNCH_LOGS_KEPT - 1))]:
                try:
                    os.remove(os.path.join(folder, gone))
                except OSError:
                    pass
            path = os.path.join(folder, launch_log_name(now, pid))
            handle = open(path, "a", encoding="utf-8", newline="\n")
        except OSError:
            return None
        log = cls(path, handle)
        for line in lines:
            log.note(line)
        return log

    @property
    def closed(self) -> bool:
        return self._file is None

    def _write(self, text: str) -> None:
        with self._lock:
            if self._file is None:
                return
            try:
                self._file.write(self._home.HOME_FOLDER.sub(self._home.HOME, text))
                self._file.flush()
            except (OSError, ValueError):
                pass

    def note(self, line: str) -> None:
        """A line of the launcher's own (a step, the command)."""
        self._write(line.rstrip("\r\n") + "\n")

    def output(self, text: str) -> None:
        """A line of the scripts' or the game's output, up to LAUNCH_LOG_OUTPUT_BYTES in all."""
        if self._cut:
            return
        self._copied += len(text)
        if self._copied > LAUNCH_LOG_OUTPUT_BYTES:
            self._cut = True
            self.note(f"(output cut here: more than {LAUNCH_LOG_OUTPUT_BYTES // (1024 * 1024)} MB)")
            return
        self._write(text if text.endswith("\n") else text + "\n")

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                except OSError:
                    pass
                self._file = None

    def fail(self, reason: str) -> None:
        """The start ended before the game ran: why, then the file is closed."""
        self.note(f"Result: error: the game did not start: {reason}")
        self.close()

    def exited(self, code: int) -> None:
        """The game's script ended with `code`: 0 is a normal end; any other is an error (with its hex form, an
        NTSTATUS such as 0xC0000409 reads there)."""
        if code == 0:
            self.note("Result: exit code 0")
        else:
            self.note(f"Result: error: exit code {code} (0x{code & 0xFFFFFFFF:08X})")
        self.close()


# ---------------------------------------------------------------- mods

def _mods_module():
    """tools/leonida_mods.py, loaded by path (`python -I` leaves this folder off sys.path)."""
    path = resource_path("leonida_mods.py")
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
    path = resource_path("leonida_saves.py")
    spec = importlib.util.spec_from_file_location("leonida_saves", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("leonida_saves", module)
    spec.loader.exec_module(module)
    return module


def data_root(settings: dict) -> str:
    """The data folder in use: the setting, else the default of scripts/play-d3d12.ps1 (<local>/Leonida/d3d12)."""
    return settings.get("data_dir", "").strip() or os.path.join(local_data_dir(), "Leonida", "d3d12")


def channel_data_root(settings: dict, channel: str | None = None) -> str:
    """The -Data folder PLAY passes for the copy in use: data_root on main, data_root + "-beta" on beta, so beta's
    shader and pipeline cache (<data>/cache-2) never mixes with main's. The saves stay main's (beta_saves_variable)."""
    channel = CHANNEL if channel is None else channel
    root = data_root(settings)
    return root.rstrip("\\/") + "-beta" if channel == "beta" else root


def beta_saves_variable(settings: dict, channel: str | None = None) -> dict:
    """On beta, LEONIDA_DATA_DIR (the saves, <data>/data) pointed at main's folder, so both copies share one set of
    saves; {} on main or when Advanced already names a LEONIDA_DATA_DIR of its own."""
    channel = CHANNEL if channel is None else channel
    if channel != "beta" or parse_advanced(settings.get("advanced", ""))[0].get("LEONIDA_DATA_DIR", "").strip():
        return {}
    return {"LEONIDA_DATA_DIR": os.path.join(data_root(settings), "data")}


SHADER_CACHE = "cache-2"   # scripts/play-d3d12.ps1: LEONIDA_CACHE_DIR = <data>\cache-2 (made again at each start)


def runtime_dir(settings: dict, key: str, windows: bool = WINDOWS, environ=None) -> str:
    """The absolute folder the runtime uses for LEONIDA_CACHE_DIR or LEONIDA_DATA_DIR (the saves) when PLAY starts it,
    resolved as the runtime does (leonida-core's config: the value as it is, no ~, relative to the folder it starts
    in). Windows: Advanced's value (-More, over play-d3d12.ps1's), else <data>/cache-2 and <data>/data; the runtime
    starts in d3d12/ (play-nvidia.ps1 pushes there). Linux: Advanced's value, else the launcher's own environment
    (play-linux.sh keeps an inherited one), else ${XDG_DATA_HOME:-~/.local/share}/leonida/cache or /data; it starts in
    the checkout (the launcher's working folder for PLAY). Review of #3272."""
    name = {"LEONIDA_CACHE_DIR": "cache", "LEONIDA_DATA_DIR": "data"}[key]
    env = os.environ if environ is None else environ
    value = parse_advanced(settings.get("advanced", ""))[0].get(key, "").strip()
    if not value and not windows:
        value = env.get(key, "")
    if value:
        base = os.path.join(REPO, "d3d12") if windows else REPO
        return os.path.normpath(os.path.join(base, value))
    if windows:
        if name == "cache":
            return os.path.join(channel_data_root(settings), SHADER_CACHE)
        return os.path.join(data_root(settings), "data")
    data = env.get("XDG_DATA_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".local", "share")
    return os.path.join(data, "leonida", name)


def shader_cache_dir(settings: dict, windows: bool = WINDOWS, environ=None) -> str:
    """The runtime's cache for PLAY's starts: translated shaders, pipelines, the title's prepared images
    (runtime_dir's LEONIDA_CACHE_DIR: one absolute path for PLAY, the confirmation and the deletion)."""
    return runtime_dir(settings, "LEONIDA_CACHE_DIR", windows, environ)


def folder_size(path: str) -> int:
    """The bytes of the files under `path` (links not followed); 0 when it is not there."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def size_text(n: int) -> str:
    """`n` bytes in the largest unit that keeps it at 1 or more: B, KB, MB or GB."""
    for unit, scale in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n} B"


def _inside(path: str, folder: str) -> bool:
    """Whether `path` is `folder` or under it (both made absolute, links resolved, case as the system compares)."""
    a, b = (os.path.normcase(os.path.realpath(x)) for x in (path, folder))
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:   # other drives
        return False


def cache_dir_problem(path: str, settings: dict, windows: bool = WINDOWS, environ=None) -> str | None:
    """Why `path` must not be deleted as the shader cache, or None. Clear shader cache deletes it whole, and an
    Advanced LEONIDA_CACHE_DIR makes it whatever was typed: a drive's root, the home folder, or a folder that holds or
    sits in the saves, the game, Mandy's own folder or the data folder is refused (review of #3272)."""
    full = os.path.realpath(path)
    if os.path.dirname(full) == full:
        return t("{path} is a drive's root.", path=full)
    # The saves where PLAY really puts them (runtime_dir: Advanced's LEONIDA_DATA_DIR, Linux's own default or
    # environment), and the launcher's data folder's too.
    saves = runtime_dir(settings, "LEONIDA_DATA_DIR", windows, environ)
    guarded = [(os.path.expanduser("~"), False), (REPO, True), (settings.get("game_dir", "").strip(), True),
               (saves, True), (os.path.join(data_root(settings), "data"), True), (data_root(settings), False)]
    for folder, both_ways in guarded:
        if not folder:
            continue
        if _inside(folder, full) or (both_ways and _inside(full, folder)):
            return t("{path} holds or is inside {folder}: it is not deleted. Clear it by hand if you are sure.",
                     path=full, folder=os.path.realpath(folder))
    return None


# What earlier runs recorded in <cache>/pipelines, which Clear shader cache keeps: every pipeline the title created
# (leonida-gpu pipeline/known.rs, LEONIDA_PIPELINE_BOOK=1 from play-nvidia.ps1) and those it drew with (library.rs,
# EARLY_FILE). `leonida warm` (play-nvidia.ps1's precompile) reads them to know what to make; deleted, it finds no
# pipeline to make and every one is compiled in the game again, as the title meets it.
KEPT_RECORD = ("known-pipelines.bin", "known-shaders.bin", "early-pipelines.txt")


def shader_cache_entries(path: str, windows: bool = WINDOWS) -> list[str]:
    """What Clear shader cache deletes in the cache `path`: everything (translated shaders, the pipeline library, the
    precompile's notes, the title's prepared images), the record of earlier runs' pipelines (KEPT_RECORD) excepted.
    A folder that cannot be read raises OSError: nothing is then deleted, since what it holds is not known (a failed
    listing of pipelines/ taken for "delete it whole" lost the record, review of #3310). Windows: names are matched
    whatever their case, as the runtime's lowercase paths open `Pipelines/Known-Pipelines.bin` too (review of #3310).
    """
    fold = str.casefold if windows else str
    kept = {fold(n) for n in KEPT_RECORD}
    found = []
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if fold(name) == "pipelines" and os.path.isdir(full) and not os.path.islink(full):
            found += [os.path.join(full, n) for n in sorted(os.listdir(full)) if fold(n) not in kept]
        else:
            found.append(full)
    return found


def entries_size(entries: list[str]) -> int:
    """The bytes of `entries` (files or folders; links not followed)."""
    total = 0
    for entry in entries:
        if os.path.isdir(entry) and not os.path.islink(entry):
            total += folder_size(entry)
        else:
            try:
                total += os.lstat(entry).st_size
            except OSError:
                pass
    return total


def clear_shader_cache(settings: dict, running=None, windows: bool = WINDOWS) -> tuple[bool, str]:
    """Tools > Clear shader cache: deletes what the data folder's cache-2 (shader_cache_dir) holds, nothing else, the
    saves in <data>/data included, and keeps the record of the pipelines earlier runs created (KEPT_RECORD): without
    it the next start's precompile has none to make again. Refused while the game runs. (done, message)."""
    if (running or game_running)():
        return False, t("Close the game first: its cache is in use.")
    path = shader_cache_dir(settings, windows=windows)
    problem = cache_dir_problem(path, settings, windows=windows)
    if problem:
        return False, problem
    try:
        entries = shader_cache_entries(path, windows) if os.path.isdir(path) else []
    except OSError as exc:   # not read: nothing deleted
        return False, t("The shader cache could not be deleted: {error}", error=exc)
    if not entries:
        return True, t("The shader cache is already empty.")
    try:
        for entry in entries:
            if os.path.isdir(entry) and not os.path.islink(entry):
                _remove_tree(entry)
            else:
                try:
                    os.remove(entry)
                except PermissionError:   # read-only, as some cache files are
                    os.chmod(entry, stat.S_IWRITE)
                    os.remove(entry)
    except OSError as exc:
        return False, t("The shader cache could not be deleted: {error}", error=exc)
    # Gone when nothing was kept, as before (pipelines/ in whatever case it has on Windows).
    fold = str.casefold if windows else str
    try:
        folders = [os.path.join(path, n) for n in os.listdir(path) if fold(n) == "pipelines"] + [path]
    except OSError:
        folders = []
    for folder in folders:
        try:
            os.rmdir(folder)
        except OSError:
            pass
    return True, t("Shader cache deleted. The next start makes it again, which takes a while.")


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


# The window's output pump (Launcher.pump) takes at most OUTPUT_BATCH items of the reader threads' queue a turn, so a
# run that writes faster than the output box draws (the runtime's stderr with -Log off) cannot hold Tk's thread: clicks
# and redraws get their turn between two. A turn that leaves more queued comes back after OUTPUT_RESUME_MS, not 100 ms.
OUTPUT_BATCH = 2000
OUTPUT_RESUME_MS = 10


def take_output(lines: queue.Queue, limit: int = OUTPUT_BATCH) -> list[tuple]:
    """Up to `limit` items of `lines` ((kind, process, value) from the reader threads), in order and without waiting,
    with each run of "line" items of one process joined into one ("lines", process, [text, ...]) item: the output box
    then takes one insert per run rather than one per line, which is what kept the window from its own events."""
    taken: list[tuple] = []
    for _ in range(limit):
        try:
            kind, process, value = lines.get_nowait()
        except queue.Empty:
            break
        if kind != "line":
            taken.append((kind, process, value))
        elif taken and taken[-1][0] == "lines" and taken[-1][1] is process:
            taken[-1][2].append(value)
        else:
            taken.append(("lines", process, [value]))
    return taken


def open_folder(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    if WINDOWS:
        os.startfile(path)  # noqa: S606 (a folder the user asked to see)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


# ---------------------------------------------------------------- the window

# The mockup's palette (leonida-notes/launcher_mockup.html) taken toward neutral: a city at night, its surfaces a
# grey with a little blue in it. Violet and pink are kept for what matters: the PLAY pill (their only gradient), the
# rail's mark on the page shown and a switch that is on. Three text roles: TEXT, MUTED (secondary, 4.5:1 or more on
# PANEL) and FAINT (what can be missed).
BG = "#14121f"
PANEL = "#1b1829"
PANEL2 = "#221f33"
RAISED = "#2c2940"
NAV = "#100e19"
LINE = "#2a2738"
EDGE = "#46425a"
ROW_LINE = "#242131"
TEXT = "#ecebf3"
MUTED = "#a9a6bd"
FAINT = "#7d7a93"
DISABLED = "#5c596f"
VIOLET = "#8b5cf6"
VIOLET_DEEP = "#7c3aed"   # a chosen segment: white text on it at 5.7:1 (VIOLET gives 4.2)
PINK = "#ec4899"
ON_ACCENT = "#ffffff"
OK = "#4cc38a"
WARN = "#d9a441"
DANGER = "#ec5a5f"
TIP_BG = PANEL2
TIP_LINE = LINE
TIP_TEXT = MUTED
FIELD = "#110f1a"


def blend(a: str, b: str, f: float) -> str:
    """The colour a fraction `f` of the way from `a` to `b` (#rrggbb)."""
    x = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    y = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(p + (q - p) * f) for p, q in zip(x, y))


# The launcher's own dialogs (DarkDialog in run_gui) in place of Windows' white message boxes. Each kind: its buttons
# (label, value) left to right, the value Enter gives (the first) and the one Escape or closing the window gives. The
# show* kinds answer "ok" like tkinter.messagebox; the ask* kinds True or False.
DIALOG_KINDS = {
    "info": ((("OK", "ok"),), "ok", "ok"),
    "warning": ((("OK", "ok"),), "ok", "ok"),
    "error": ((("OK", "ok"),), "ok", "ok"),
    "yesno": ((("Yes", True), ("No", False)), True, False),
    "okcancel": ((("OK", True), ("Cancel", False)), True, False),
}


def dialog_plan(kind: str):
    """(buttons, Enter's value, Escape's value) for a dialog kind of DIALOG_KINDS (an unknown kind is "info")."""
    return DIALOG_KINDS.get(kind, DIALOG_KINDS["info"])


def dialog_mark(kind: str) -> str:
    """The colour of the small mark beside a dialog's title: amber for a warning, red for an error, violet else."""
    return {"warning": WARN, "error": DANGER}.get(kind, VIOLET)


ABOUT = """Mandy (formerly Leonida) is a compatibility runtime that runs your own copy of an Xbox Series game on a PC: a \
loader that maps the game's executable and a Direct3D 12 layer that draws its frames on your graphics card. It is an \
unofficial, independent project. It is not made, endorsed or supported by the game's publisher, and it contains none of \
the game: you build it from a copy you own, and nothing goes online."""

CREDITS = """Built on the work of others (full credits in d3d12/README.md):
  - VIctory by Marvisak and its contributors: the loader, the runtime services, the Direct3D 12 back end, the shader \
recompiler
  - avatarmanz/VIctory-7900XTX, the fork this one started from
  - fxceless/victory-fork, DexNom/VIctory, Belobug/VIctory-Belobug-AMD, FQY55kai/ZJOU-VICTORY, myokex/victory-amd, \
and the people named in d3d12/README.md
  - NVIDIA's DLSS and Streamline, which you fetch yourself under NVIDIA's own licences

Licence: GPL-3.0-or-later (the LICENSE file in the repository). The launcher is part of it."""

# The states the bar under PLAY shows (state_for_line and the buttons), translated when shown.
STATE_TEXTS = ("Ready", "Starting", "Running", "Preparing shaders", "Building the runtime", "Updating",
               "Fetching the DLSS files", "Fetching the FidelityFX files", "Fetching the files your card needs",
               "Rebuilding the runtime", "Could not start", "Checking the game files")


def help_steps() -> list[tuple[str, str]]:
    """The Help page's steps (docs/launcher.md, "Troubleshooting"), translated, each with the name of the window's
    method its button runs ("" for none). The launcher's own labels go in by name, so a step says exactly what the
    window shows, in every language."""
    return [
        (t("Press {update} in the launcher, then update your graphics card's driver.", update=t("Update Mandy")),
         "update"),
        (t("The first start is slow and stutters: tick {option} in {page} and let it finish once.",
           option=t("Precompile every pipeline"), page=t("Settings")), ""),
        (t("NVIDIA: set Shader Cache Size to Unlimited in the NVIDIA Control Panel (Manage 3D settings)."), ""),
        (t("A card with 8 GB: use the Series S profile. Series X with ray tracing or frame generation fills 8 GB."),
         ""),
        (t("Stutter or broken pictures after an update: {clear} in {page}, then start once to rebuild it.",
           clear=t("Clear shader cache"), page=t("Tools")), "clear_cache"),
        (t("A crash or \"device removed\": close overlays and recorders, lower the settings, try again."), ""),
        (t("Still broken? {copy} and paste it in the help channel.", copy=t("Copy info for a bug report")),
         "copy_report"),
    ]


def run_gui() -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, ttk
        from tkinter import messagebox as tk_messagebox
    except ImportError:
        print("Tkinter is not installed; on Windows install Python from python.org with Tcl/Tk, "
              "on Linux the python3-tk package.", file=sys.stderr)
        return 1
    import platform
    import traceback

    class Toggle(tk.Canvas):
        """An on/off switch bound to a BooleanVar: a click or the space bar turns it over. On, it is the mockup's
        violet-to-pink track with a white knob."""

        def __init__(self, parent, var, k, bg=PANEL):
            self.w, self.h = int(38 * k), int(21 * k)
            super().__init__(parent, width=self.w, height=self.h, bg=bg, highlightthickness=0, cursor="hand2",
                             takefocus=1)
            self.var = var
            self.focused = False
            self.active = True
            self.shown_off = False   # greyed because the card cannot run it: drawn off (PLAY passes it off: for_card)
            self.bind("<Button-1>", lambda _e: self.flip())
            self.bind("<space>", lambda _e: self.flip())
            self.bind("<FocusIn>", lambda _e: self.set_focus(True))
            self.bind("<FocusOut>", lambda _e: self.set_focus(False))
            var.trace_add("write", lambda *_: self.draw())
            self.draw()

        def set_focus(self, inside):
            self.focused = inside
            self.draw()

        def flip(self):
            if not self.active:
                return
            self.focus_set()
            self.var.set(not self.var.get())

        def enabled(self, flag):
            """Greyed and deaf to clicks and the space bar when off; the value stays as it is."""
            flag = bool(flag)
            if flag != self.active:
                self.active = flag
                self.configure(cursor="hand2" if flag else "arrow", takefocus=1 if flag else 0)
                self.draw()

        def show_off(self, flag):
            """Drawn off while greyed (the card cannot run it and PLAY passes it off); the value stays as it is."""
            flag = bool(flag)
            if flag != self.shown_off:
                self.shown_off = flag
                self.draw()

        def draw(self):
            self.delete("all")
            on = bool(self.var.get()) and not (self.shown_off and not self.active)
            w, h = self.w, self.h
            r = h // 2
            if not self.active:
                track = blend(VIOLET, PANEL, 0.55) if on else "#262333"
                self.create_oval(0, 0, h - 1, h - 1, fill=track, outline="")
                self.create_oval(w - h, 0, w - 1, h - 1, fill=track, outline="")
                self.create_rectangle(r, 0, w - r, h - 1, fill=track, outline="")
                pad = max(3, h // 7)
                x = w - h + pad if on else pad
                self.create_oval(x, pad, x + h - 2 * pad, h - pad, fill=DISABLED, outline="")
                return
            track = VIOLET if on else "#34314a"
            self.create_oval(0, 0, h - 1, h - 1, fill=track, outline="")
            self.create_oval(w - h, 0, w - 1, h - 1, fill=track, outline="")
            self.create_rectangle(r, 0, w - r, h - 1, fill=track, outline="")
            if self.focused:
                self.create_rectangle(0, 0, w - 1, h - 1, outline=TEXT, dash=(1, 2))
            pad = max(3, h // 7)
            x = w - h + pad if on else pad
            self.create_oval(x, pad, x + h - 2 * pad, h - pad, fill="#ffffff" if on else "#c9c7d6", outline="")

    class Slider(tk.Canvas):
        """A value between two bounds as a rounded track, violet up to the knob, and a white knob: a click or a drag
        moves it, the arrow keys step it by 0.05, a double-click sets 1. `command(value)` runs at each change."""

        def __init__(self, parent, value, bounds, command, k, bg=PANEL, length=220):
            self.w, self.h = int(length * k), int(22 * k)
            super().__init__(parent, width=self.w, height=self.h, bg=bg, highlightthickness=0, cursor="hand2",
                             takefocus=1)
            self.lo, self.hi = bounds
            self.value = min(self.hi, max(self.lo, value))
            self.command, self.k = command, k
            for sequence in ("<Button-1>", "<B1-Motion>"):
                self.bind(sequence, self.drag)
            self.bind("<Double-Button-1>", lambda _e: self.set(1.0))
            self.bind("<Left>", lambda _e: self.set(self.value - 0.05))
            self.bind("<Right>", lambda _e: self.set(self.value + 0.05))
            self.bind("<Configure>", lambda _e: self.draw())
            self.draw()

        def ends(self):
            r = self.h // 2
            return r, self.w - r

        def drag(self, event):
            self.focus_set()
            left, right = self.ends()
            share = (min(max(event.x, left), right) - left) / max(1, right - left)
            self.set(self.lo + share * (self.hi - self.lo))

        def set(self, value):
            value = round(min(self.hi, max(self.lo, value)) * 20) / 20
            if abs(value - self.value) < 1e-9:
                return
            self.value = value
            self.draw()
            self.command(value)

        def draw(self):
            self.delete("all")
            left, right = self.ends()
            mid = self.h // 2
            track = max(4, int(5 * self.k))
            x = left + (self.value - self.lo) / (self.hi - self.lo) * (right - left)
            self.create_line(left, mid, right, mid, fill="#34314a", width=track, capstyle="round")
            self.create_line(left, mid, x, mid, fill=VIOLET, width=track, capstyle="round")
            one = left + (1.0 - self.lo) / (self.hi - self.lo) * (right - left)
            self.create_line(one, mid - track, one, mid + track, fill=FAINT, width=1)
            knob = self.h // 2 - 2
            self.create_oval(x - knob, mid - knob, x + knob, mid + knob, fill="#ffffff", outline=PINK, width=2)

    class Segmented(tk.Frame):
        """One choice among a few, as a row of buttons bound to a StringVar; `options` are (value, label)."""

        def __init__(self, parent, var, options, k):
            super().__init__(parent, bg=LINE)
            self.var = var
            self.active = True
            self.off: set = set()   # buttons greyed on their own (option_enabled), the others still live
            self.labels: dict = {}
            for index, (value, text) in enumerate(options):
                label = tk.Label(self, text=text, bg=PANEL, fg=MUTED, font=("Segoe UI", 9), padx=int(12 * k),
                                 pady=int(4 * k), cursor="hand2", highlightthickness=1)
                label.pack(side="left", padx=(1 if index == 0 else 0, 1), pady=1)
                label.bind("<Button-1>", lambda _e, v=value: self.live(v) and var.set(v))
                # Hover: an unchosen button's text brightens while the pointer is on it (a recolour, nothing drawn).
                label.bind("<Enter>", lambda _e, v=value: self.hover(v, True), add="+")
                label.bind("<Leave>", lambda _e, v=value: self.hover(v, False), add="+")
                self.labels[value] = label
            var.trace_add("write", lambda *_: self.draw())
            self.draw()

        def enabled(self, flag):
            """Greyed and deaf to clicks when off; the choice stays as it is."""
            flag = bool(flag)
            if flag != self.active:
                self.active = flag
                self.draw()

        def option_enabled(self, value, flag):
            """Greys one button and makes it deaf to clicks, the others staying live; when it is the choice, the
            choice stays as it is (shown greyed) until another button is clicked."""
            if value in self.labels and bool(flag) == (value in self.off):
                if flag:
                    self.off.discard(value)
                else:
                    self.off.add(value)
                self.draw()

        def live(self, value):
            return self.active and value not in self.off

        def hover(self, value, inside):
            if self.live(value) and value != self.var.get():
                self.labels[value].configure(fg=TEXT if inside else MUTED)

        def draw(self):
            current = self.var.get()
            for value, label in self.labels.items():
                chosen = value == current
                live = self.live(value)
                label.configure(cursor="hand2" if live else "arrow")
                # The choice in the switches' violet with white text, as an "on" switch: a raised grey was too close
                # to the others to read on a screenshot (players could not tell FSR was chosen). Greyed, the same violet
                # dimmed, as a greyed "on" switch.
                if chosen:
                    bg = VIOLET_DEEP if live else blend(VIOLET_DEEP, PANEL, 0.55)
                    fg = ON_ACCENT if live else TEXT
                else:
                    bg = PANEL
                    fg = MUTED if live else DISABLED
                label.configure(bg=bg, fg=fg, highlightbackground=bg, highlightcolor=bg)

    class Tip:
        """The longer text of an option, shown when the pointer rests on it ("Hover any option for what it does")."""

        def __init__(self, widgets, text, k):
            self.text, self.k, self.window, self.job = text, k, None, None
            for widget in widgets:
                widget.bind("<Enter>", self.later, add="+")
                widget.bind("<Leave>", self.hide, add="+")
                widget.bind("<ButtonPress>", self.hide, add="+")
            self.widget = widgets[0]

        def later(self, _event=None):
            self.hide()
            self.job = self.widget.after(450, self.show)

        def show(self):
            self.job = None
            if not self.widget.winfo_exists():
                return
            x, y = self.widget.winfo_pointerx() + int(14 * self.k), self.widget.winfo_pointery() + int(16 * self.k)
            self.window = tk.Toplevel(self.widget)
            self.window.wm_overrideredirect(True)
            self.window.configure(bg=LINE)
            tk.Label(self.window, text=self.text, bg=PANEL2, fg=TEXT, justify="left", font=("Segoe UI", 9),
                     wraplength=int(320 * self.k), padx=int(10 * self.k), pady=int(7 * self.k)).pack(padx=1, pady=1)
            self.window.wm_geometry(f"+{x}+{y}")

        def hide(self, _event=None):
            if self.job is not None:
                self.widget.after_cancel(self.job)
                self.job = None
            if self.window is not None:
                self.window.destroy()
                self.window = None

    def window_scale(window) -> float:
        """The screen's scale for `window` (1.0 at 96 dpi), as the launcher's px() uses."""
        try:
            return max(1.0, window.winfo_fpixels("1i") / 96.0)
        except tk.TclError:
            return 1.0

    def gradient_pill(canvas, w, h, text, size=14):
        """The PLAY pill's look on `canvas` (violet to pink, round ends, white bold capitals): one vertical line per
        column cut to the rounded ends. Returns its lines, to recolour on hover (colour_pill)."""
        r = h / 2
        lines = []
        for i in range(w):
            cx = i + 0.5
            if cx < r:
                dy = r - (r * r - (r - cx) ** 2) ** 0.5
            elif cx > w - r:
                dy = r - (r * r - (cx - (w - r)) ** 2) ** 0.5
            else:
                dy = 0
            lines.append(canvas.create_line(i, dy, i, h - dy))
        canvas.create_text(w // 2, h // 2, text=text.upper(), fill=ON_ACCENT, font=("Segoe UI", size, "bold"))
        colour_pill(canvas, lines, False)
        return lines

    def colour_pill(canvas, lines, hover, enabled=True):
        left, right = (VIOLET, PINK) if enabled else (RAISED, RAISED)
        if hover and enabled:
            left, right = blend(left, "#ffffff", 0.15), blend(right, "#ffffff", 0.15)
        last = max(1, len(lines) - 1)
        for i, item in enumerate(lines):
            canvas.itemconfigure(item, fill=blend(left, right, i / last))

    class QuietButton(tk.Label):
        """A secondary action in the launcher's look: a raised surface, text in TEXT, a lighter face on hover."""

        def __init__(self, parent, text, command, k, bg=RAISED):
            super().__init__(parent, text=text, bg=bg, fg=TEXT, font=("Segoe UI", 10), cursor="hand2",
                             padx=int(16 * k), pady=int(8 * k))
            self.command, self.base, self.enabled = command, bg, True
            self.bind("<Button-1>", lambda _e: self.enabled and self.command())
            self.bind("<Enter>", lambda _e: self.enabled and self.configure(bg=blend(self.base, "#ffffff", 0.08)))
            self.bind("<Leave>", lambda _e: self.configure(bg=self.base))

        def set_enabled(self, on: bool):
            self.enabled = on
            self.configure(fg=TEXT if on else DISABLED, cursor="hand2" if on else "arrow", bg=self.base)

    class DarkDialog:
        """A modal dialog in the launcher's dark look (dialog_plan): a dark title bar, a coloured mark, the message,
        the buttons; Enter gives the first button's value, Escape or closing the window the cancel value."""

        def __init__(self, parent, kind, title, message):
            buttons, self.enter_value, self.cancel_value = dialog_plan(kind)
            self.value = self.cancel_value
            k = window_scale(parent)
            px = lambda n: int(n * k)   # noqa: E731
            win = self.win = tk.Toplevel(parent)
            win.withdraw()
            win.title(title or "Mandy")
            win.configure(bg=BG)
            win.resizable(False, False)
            if parent.winfo_viewable():
                win.transient(parent)   # a withdrawn parent would keep its transient dialog hidden
            dark_window(win)
            body = tk.Frame(win, bg=BG, padx=px(24), pady=px(20))
            body.pack(fill="both", expand=True)
            head = tk.Frame(body, bg=BG)
            head.pack(anchor="w", fill="x")
            mark = tk.Canvas(head, width=px(10), height=px(10), bg=BG, highlightthickness=0)
            mark.create_oval(0, 0, px(10), px(10), fill=dialog_mark(kind), outline="")
            mark.pack(side="left", padx=(0, px(10)))
            tk.Label(head, text=title or "Mandy", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 12)).pack(side="left")
            tk.Label(body, text=message, bg=BG, fg=MUTED, font=("Segoe UI", 10), justify="left", anchor="w",
                     wraplength=px(440)).pack(anchor="w", pady=(px(12), px(20)))
            row = tk.Frame(body, bg=BG)
            row.pack(anchor="e")
            labels = {"OK": t("OK"), "Yes": t("Yes"), "No": t("No"), "Cancel": t("Cancel")}
            for i, (label, value) in enumerate(buttons):
                command = (lambda v=value: self.close(v))
                if i == 0:
                    PrimaryButton(row, labels.get(label, label), command, k).pack(side="left")
                else:
                    QuietButton(row, labels.get(label, label), command, k).pack(side="left", padx=(px(8), 0))
            win.bind("<Return>", lambda _e: self.close(self.enter_value))
            win.bind("<KP_Enter>", lambda _e: self.close(self.enter_value))
            win.bind("<Escape>", lambda _e: self.close(self.cancel_value))
            win.protocol("WM_DELETE_WINDOW", lambda: self.close(self.cancel_value))
            win.update_idletasks()
            try:
                pw, ph = parent.winfo_width(), parent.winfo_height()
                x = parent.winfo_rootx() + max(0, (pw - win.winfo_reqwidth()) // 2)
                y = parent.winfo_rooty() + max(0, (ph - win.winfo_reqheight()) // 3)
                if pw > 1 and parent.winfo_viewable():
                    win.geometry(f"+{x}+{y}")
            except tk.TclError:
                pass
            win.deiconify()
            win.lift()
            win.focus_force()
            self.grab(10)

        def grab(self, tries):
            """Modal: the dialog takes every click of the app's windows, once it is mapped (Tk refuses before)."""
            try:
                if self.win.winfo_exists():
                    self.win.grab_set()
            except tk.TclError:
                if tries > 1:
                    self.win.after(50, lambda: self.grab(tries - 1))

        def close(self, value):
            self.value = value
            try:
                self.win.grab_release()
            except tk.TclError:
                pass
            self.win.destroy()

        def run(self):
            self.win.wait_window()
            return self.value

    class DarkMessages:
        """tkinter.messagebox's calls the launcher makes, answered by DarkDialog (the native box if Tk cannot make
        one). parent= is the window the dialog belongs to; without it, the launcher's root."""
        root = None

        def ask(self, kind, title, message, parent=None, **_kw):
            parent = parent or self.root or tk._default_root   # noqa: SLF001 (the app's only root)
            try:
                return DarkDialog(parent, kind, title, message).run()
            except tk.TclError:
                native = {"info": tk_messagebox.showinfo, "warning": tk_messagebox.showwarning,
                          "error": tk_messagebox.showerror, "yesno": tk_messagebox.askyesno,
                          "okcancel": tk_messagebox.askokcancel}[kind]
                return native(title, message, parent=parent) if parent is not None else native(title, message)

        def showinfo(self, title=None, message=None, **kw):
            return self.ask("info", title, message, **kw)

        def showwarning(self, title=None, message=None, **kw):
            return self.ask("warning", title, message, **kw)

        def showerror(self, title=None, message=None, **kw):
            return self.ask("error", title, message, **kw)

        def askyesno(self, title=None, message=None, **kw):
            return bool(self.ask("yesno", title, message, **kw))

        def askokcancel(self, title=None, message=None, **kw):
            return bool(self.ask("okcancel", title, message, **kw))

    messagebox = DarkMessages()

    class PrimaryButton(tk.Canvas):
        """The page's main button (Save, Update Mandy): off-white with dark text, no gradient (that is PLAY's)."""

        def __init__(self, parent, text, command, k, bg=BG):
            import tkinter.font as tkfont
            font = tkfont.Font(family="Segoe UI", size=10)
            w, h = font.measure(text) + int(32 * k), int(36 * k)
            super().__init__(parent, width=w, height=h, bg=bg, highlightthickness=0, cursor="hand2")
            self.command = command
            self.face = self.create_rectangle(0, 0, w, h, fill=TEXT, outline="")
            self.create_text(w // 2, h // 2, text=text, fill=BG, font=font)
            self.bind("<Button-1>", lambda _e: self.command())
            self.bind("<Enter>", lambda _e: self.itemconfigure(self.face, fill="#ffffff"))
            self.bind("<Leave>", lambda _e: self.itemconfigure(self.face, fill=TEXT))

    def round_rect(canvas, x0, y0, x1, y1, r, **kw):
        """A rectangle with round corners of radius `r` on `canvas` (a smoothed polygon)."""
        r = max(1, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
        points = (x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1, x0 + r, y1, x0, y1,
                  x0, y1 - r, x0, y0 + r, x0, y0)
        return canvas.create_polygon(points, smooth=True, **kw)

    BETA_TEXT = blend(VIOLET, "#ffffff", 0.45)   # the beta accent for text on the dark surfaces

    def branch_dot(value):
        """The dot before a branch's name: green main, violet beta, grey a custom branch."""
        return VIOLET if value == BETA_BRANCH else (OK if value == REPO_BRANCH else MUTED)

    class BranchPill(tk.Canvas):
        """The rail's branch choice, closed: a dark pill (the launcher's surface, a thin border) with a dot, the
        branch's name and a chevron, all drawn here; on beta its border, dot and name take the beta accent.
        A click, Enter, Space or Down opens `open_popup()` (BranchPopup)."""

        def __init__(self, parent, var, k, open_popup):
            self.k = k
            super().__init__(parent, height=int(30 * k), bg=parent["bg"], highlightthickness=0, cursor="hand2",
                             takefocus=1)
            self.var, self.open_popup, self.hot, self.popup = var, open_popup, False, None
            self.bind("<Configure>", lambda _e: self.draw())
            self.bind("<Enter>", lambda _e: self.set_hot(True))
            self.bind("<Leave>", lambda _e: self.set_hot(False))
            for key in ("<Button-1>", "<Return>", "<space>", "<Down>"):
                self.bind(key, lambda _e: self.toggle())
            var.trace_add("write", lambda *_: self.draw())

        def set_hot(self, on):
            self.hot = on
            self.draw()

        def toggle(self):
            if self.popup is not None:
                self.popup.close()
            else:
                self.popup = self.open_popup()
                self.draw()

        def popup_closed(self):
            self.popup = None
            self.draw()

        def draw(self):
            k = self.k
            w, h = max(self.winfo_width(), int(60 * k)), int(30 * k)
            self.delete("all")
            value = self.var.get()
            beta = value == BETA_BRANCH
            fill = blend(PANEL2, VIOLET, 0.10) if beta else PANEL2
            if self.hot or self.popup is not None:
                fill = blend(fill, "#ffffff", 0.04)
            outline = blend(LINE, VIOLET, 0.6) if beta else (EDGE if self.hot or self.popup is not None else LINE)
            round_rect(self, 1, 1, w - 2, h - 2, (h - 3) // 2, fill=fill, outline=outline)
            cx, cy, r = int(14 * k), h // 2, max(2, int(3.5 * k))
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=branch_dot(value), outline="")
            self.create_text(int(25 * k), cy, text=value, anchor="w", fill=BETA_TEXT if beta else TEXT,
                             font=("Segoe UI Semibold" if beta else "Segoe UI", 9))
            x, d = w - int(15 * k), max(2, int(3.5 * k))
            up = self.popup is not None   # the popup opens above: the chevron points at it
            ys = (cy + d // 2, cy - d // 2, cy + d // 2) if up else (cy - d // 2, cy + d // 2, cy - d // 2)
            self.create_line(x - d, ys[0], x, ys[1], x + d, ys[2], fill=MUTED, width=max(1, int(1.4 * k)),
                             capstyle="round", joinstyle="round")

    class BranchPopup:
        """The branch choice, open: a borderless dark panel with round corners above the pill (below when there is
        no room), one line per branch_menu_rows entry with a hover highlight and a check mark on the one in use,
        a grey help line under beta. Up/Down/Enter choose by keyboard; Escape or a click outside closes it.
        `choose(value)` runs after it closed."""

        KEY = "#010203"   # the window's transparent colour (Windows): what lies outside the round corners

        def __init__(self, anchor, rows, k, choose):
            self.anchor, self.rows, self.k, self.choose = anchor, rows, k, choose
            self.hover = next((i for i, row in enumerate(rows) if row["active"]), -1)
            px = lambda n: int(n * k)   # noqa: E731
            win = self.win = tk.Toplevel(anchor)
            win.withdraw()
            win.wm_overrideredirect(True)   # borderless: no title bar to darken
            bg = NAV
            try:
                win.attributes("-transparentcolor", self.KEY)
                bg = self.KEY
            except tk.TclError:
                pass
            self.w = max(anchor.winfo_width(), px(120))
            self.pad, self.line, self.help = px(6), px(32), px(16)
            self.spans, y = [], self.pad
            for row in rows:
                height = self.line + (self.help if row["help"] else 0)
                self.spans.append((y, y + height))
                y += height
            self.h = y + self.pad
            self.canvas = tk.Canvas(win, width=self.w, height=self.h, bg=bg, highlightthickness=0, cursor="hand2")
            self.canvas.pack()
            self.draw()
            x = anchor.winfo_rootx()
            top = anchor.winfo_rooty() - self.h - px(6)
            if top < 0:
                top = anchor.winfo_rooty() + anchor.winfo_height() + px(6)
            win.geometry(f"{self.w}x{self.h}+{x}+{top}")
            win.deiconify()
            win.lift()
            win.focus_force()
            self.canvas.bind("<Motion>", lambda e: self.set_hover(self.row_at(e.y)))
            win.bind("<Button-1>", self.click)
            win.bind("<Escape>", lambda _e: self.close())
            win.bind("<Up>", lambda _e: self.set_hover(menu_step(self.hover, -1, len(self.rows))))
            win.bind("<Down>", lambda _e: self.set_hover(menu_step(self.hover, 1, len(self.rows))))
            for key in ("<Return>", "<KP_Enter>", "<space>"):
                win.bind(key, lambda _e: self.pick(self.hover))
            win.bind("<FocusOut>", lambda _e: win.after(50, self.focus_gone))
            self.grab(10)

        def grab(self, tries):
            """Every click of the app's windows comes here while it is open (a click outside closes it)."""
            try:
                if self.win.winfo_exists():
                    self.win.grab_set()
            except tk.TclError:
                if tries > 1:
                    self.win.after(50, lambda: self.grab(tries - 1))

        def focus_gone(self):
            """Another program took the focus: closed, as a click outside."""
            try:
                if self.win.winfo_exists() and self.win.focus_get() is None:
                    self.close()
            except (tk.TclError, KeyError):
                self.close()

        def row_at(self, y):
            return next((i for i, (top, bottom) in enumerate(self.spans) if top <= y < bottom), -1)

        def set_hover(self, index):
            if index != self.hover:
                self.hover = index
                self.draw()

        def click(self, event):
            x = event.x_root - self.win.winfo_rootx()
            y = event.y_root - self.win.winfo_rooty()
            if 0 <= x < self.w and 0 <= y < self.h:
                index = self.row_at(y)
                if index >= 0:
                    self.pick(index)
            else:
                self.close()

        def pick(self, index):
            if not 0 <= index < len(self.rows):
                return
            value = self.rows[index]["value"]
            self.close()
            self.anchor.after(0, lambda: self.choose(value))

        def close(self):
            try:
                self.win.grab_release()
                self.win.destroy()
            except tk.TclError:
                pass
            closed = getattr(self.anchor, "popup_closed", None)
            if closed is not None:
                closed()

        def draw(self):
            k, c, w = self.k, self.canvas, self.w
            px = lambda n: int(n * k)   # noqa: E731
            c.delete("all")
            round_rect(c, 0, 0, w - 1, self.h - 1, px(10), fill=PANEL2, outline=EDGE)
            for index, (row, (top, bottom)) in enumerate(zip(self.rows, self.spans)):
                if index == self.hover:
                    round_rect(c, px(4), top, w - px(5), bottom, px(7), fill=RAISED, outline="")
                mid = top + self.line // 2
                r = max(2, int(3.5 * k))
                c.create_oval(px(14) - r, mid - r, px(14) + r, mid + r, fill=branch_dot(row["value"]), outline="")
                c.create_text(px(25), mid, text=row["value"], anchor="w", font=("Segoe UI", 9),
                              fill=BETA_TEXT if row["beta"] else TEXT)
                if row["help"]:
                    c.create_text(px(25), mid + px(15), text=row["help"], anchor="w", font=("Segoe UI", 8),
                                  fill=MUTED)
                if row["active"]:
                    x = w - px(20)
                    c.create_line(x - px(4), mid, x - px(1), mid + px(3), x + px(5), mid - px(4),
                                  fill=BETA_TEXT if row["beta"] else TEXT, width=max(1, int(1.6 * k)),
                                  capstyle="round", joinstyle="round")

    class AdvancedWindow:
        """Advanced mode: every LEONIDA_* variable of d3d12/docs/switches.md in a second window, edited into the same
        advanced options as the Settings field (settings["advanced"], NAME=value pairs that PLAY passes to -More).
        Apply or Close writes the edits into that field, so its own checks and rules run as if they were typed.

        The list is virtual: a pool of rows as tall as the window shows, filled again from the filtered list when it
        scrolls, so the 682 names cost no more than the dozen rows on screen. Hovering only recolours widgets."""

        ROW_H = 64        # one row, before px() scaling
        CONTROL_W = 230   # the value's column

        def __init__(self, app):
            started = time.perf_counter()
            self.app, self.k = app, app.k
            px = app.px
            self.switches = read_switches(REPO) or []
            self.missing = not self.switches
            self.by_name = {r["name"]: r for r in self.switches}
            self.names = set(self.by_name)
            self.hay = [(r["name"] + " " + plain_description(r["text"])).lower() for r in self.switches]
            self.hints = {r["name"]: value_hint(r["name"], r["text"]) for r in self.switches}
            self.values: dict = {}    # name -> the value shown ("" = not set)
            self.edited: set = set()  # names changed here since the last Apply
            self.seen_text = None     # the field's text the values were read from
            self.shown: list[int] = list(range(len(self.switches)))
            self.first = 0
            self.pool: list = []
            self.filling = False
            self.visible = 0
            self.desc_width = px(400)
            self.tip_window = self.tip_job = None
            self.filter_ms = 0.0
            import tkinter.font as tkfont
            self.desc_font = tkfont.Font(family="Segoe UI", size=8)
            self.hint_font = tkfont.Font(family="Consolas", size=9)

            win = self.win = tk.Toplevel(app.root)
            dark_window(win)
            win.title(t("Advanced mode") + " · Mandy")
            win.configure(bg=BG)
            width = min(px(1000), int(win.winfo_screenwidth() * 0.9))
            height = min(px(740), int(win.winfo_screenheight() * 0.85))
            win.geometry(f"{width}x{height}")
            win.minsize(min(px(720), width), min(px(480), height))
            win.protocol("WM_DELETE_WINDOW", self.close)
            win.columnconfigure(0, weight=1)
            win.rowconfigure(4, weight=1)

            head = tk.Frame(win, bg=BG)
            head.grid(row=0, column=0, sticky="ew", padx=px(24), pady=(px(20), px(12)))
            tk.Label(head, text=t("Advanced mode"), bg=BG, fg=TEXT, font=("Segoe UI Semibold", 16), anchor="w",
                     padx=0).pack(fill="x")
            tk.Label(head, text=t("Every variable the runtime reads, written into the Advanced field of Settings"),
                     bg=BG, fg=MUTED, font=("Segoe UI", 9), anchor="w", padx=0).pack(fill="x")

            # The warning switches.md opens with: it is not a list of settings to try.
            warn = tk.Frame(win, bg=TIP_BG, highlightthickness=1, highlightbackground=TIP_LINE)
            warn.grid(row=1, column=0, sticky="ew", padx=px(24), pady=(0, px(12)))
            warn.columnconfigure(0, weight=1)
            tk.Label(warn, text=t("Not a list of recommended settings."), bg=TIP_BG, fg=WARN,
                     font=("Segoe UI Semibold", 9), anchor="w", padx=0).grid(row=0, column=0, sticky="w",
                                                                           padx=px(12), pady=(px(10), 0))
            body = tk.Label(warn, text=t("It says which names exist and what the code's comments say of them, nothing "
                                         "of what a switch gains: read d3d12/docs/findings.md first, and set one only "
                                         "when someone asks you to. The names and descriptions come from the code and "
                                         "stay in English."),
                            bg=TIP_BG, fg=TIP_TEXT, font=("Segoe UI", 9), anchor="w", justify="left", padx=0,
                            wraplength=px(700))
            body.grid(row=1, column=0, sticky="ew", padx=px(12), pady=(px(2), px(10)))
            body.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(200), e.width - 4)))
            link_fg = blend(VIOLET, "#ffffff", 0.35)
            link = tk.Label(warn, text=t("Open findings.md"), bg=TIP_BG, fg=link_fg, cursor="hand2",
                            font=("Segoe UI", 9, "underline"), padx=0)
            link.grid(row=0, column=1, rowspan=2, sticky="ne", padx=px(12), pady=px(10))
            link.bind("<Button-1>", lambda _e: self.open_findings())
            link.bind("<Enter>", lambda _e: link.configure(fg=TEXT))
            link.bind("<Leave>", lambda _e: link.configure(fg=link_fg))

            bar = tk.Frame(win, bg=BG)
            bar.grid(row=2, column=0, sticky="ew", padx=px(24), pady=(0, px(6)))
            self.search = tk.StringVar()
            tk.Label(bar, text=t("Search"), bg=BG, fg=MUTED, font=("Segoe UI", 9), padx=0).pack(side="left")
            self.search_entry = tk.Entry(bar, textvariable=self.search, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                                         relief="flat", font=("Segoe UI", 10), width=26, highlightthickness=1,
                                         highlightbackground=LINE, highlightcolor=EDGE)
            self.search_entry.pack(side="left", padx=(px(8), px(16)), ipady=px(4))
            self.all_sections = t("All sections")
            sections = list(dict.fromkeys(r["section"] for r in self.switches))
            self.section = tk.StringVar(value=self.all_sections)
            self.section_box = ttk.Combobox(bar, textvariable=self.section, state="readonly", width=18,
                                            values=[self.all_sections] + sections)
            self.section_box.pack(side="left", padx=(0, px(16)))
            self.only_set = tk.BooleanVar(value=False)
            self.only_launcher = tk.BooleanVar(value=False)
            for var, text, tip in ((self.only_set, t("Only what I set"),
                                    t("Only the variables you set here, that is the ones in the Advanced field and "
                                      "passed to the game.")),
                                   (self.only_launcher, t("Only those the play script sets"),
                                    t("Variables the play script (play-nvidia.ps1) already sets by itself, sometimes "
                                      "only with some option (the L column of switches.md). A value typed here "
                                      "replaces the script's."))):
                toggle = Toggle(bar, var, self.k, bg=BG)
                toggle.pack(side="left")
                label = tk.Label(bar, text=text, bg=BG, fg=TEXT, font=("Segoe UI", 9), padx=0, cursor="hand2")
                label.pack(side="left", padx=(px(6), px(16)))
                label.bind("<Button-1>", lambda _e, w=toggle: w.flip())
                if tip:
                    Tip([toggle, label], tip, self.k)
            self.shown_var = tk.StringVar()
            tk.Label(bar, textvariable=self.shown_var, bg=BG, fg=FAINT, font=("Segoe UI", 8)).pack(side="right")

            # What a value field takes: the value alone, an empty one leaves the name out.
            tk.Label(win, text=t("Type only the value: the name is already on the row. Empty = not set (the "
                                 "runtime's default)."), bg=BG, fg=MUTED, font=("Segoe UI", 8), anchor="w",
                     padx=0).grid(row=3, column=0, sticky="ew", padx=px(24), pady=(0, px(6)))

            box = tk.Frame(win, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            box.grid(row=4, column=0, sticky="nsew", padx=px(24))
            box.columnconfigure(0, weight=1)
            box.rowconfigure(0, weight=1)
            self.area = tk.Frame(box, bg=PANEL)
            self.area.grid(row=0, column=0, sticky="nsew")
            self.scroll = ttk.Scrollbar(box, orient="vertical", command=self.yview)
            self.scroll.grid(row=0, column=1, sticky="ns")
            self.empty = tk.Label(self.area, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 9), justify="left",
                                  wraplength=px(600))

            foot = tk.Frame(win, bg=BG)
            foot.grid(row=5, column=0, sticky="ew", padx=px(24), pady=(px(10), px(18)))
            foot.columnconfigure(0, weight=1)
            self.count_var = tk.StringVar()
            self.count_label = tk.Label(foot, textvariable=self.count_var, bg=BG, fg=TEXT, font=("Segoe UI", 10),
                                        anchor="w", padx=0)
            self.count_label.grid(row=0, column=0, sticky="w")
            tk.Label(foot, text=t("Passed through -More, which wins over the F1 menu's file at a normal start."),
                     bg=BG, fg=MUTED, font=("Segoe UI", 8), anchor="w", padx=0).grid(row=1, column=0, sticky="w",
                                                                                   pady=(px(2), 0))
            self.problem_var = tk.StringVar()
            tk.Label(foot, textvariable=self.problem_var, bg=BG, fg=DANGER, font=("Segoe UI", 8), anchor="w",
                     padx=0).grid(row=2, column=0, sticky="w")
            buttons = self.buttons = tk.Frame(foot, bg=BG)
            buttons.grid(row=0, column=1, rowspan=3, sticky="e")
            ttk.Button(buttons, text=t("Reset all"), command=self.reset_all).pack(side="left", padx=(0, px(8)))
            ttk.Button(buttons, text=t("Close"), command=self.close).pack(side="left", padx=(0, px(8)))
            PrimaryButton(buttons, t("Apply"), self.apply, self.k).pack(side="left")

            # The wheel scrolls the list wherever the pointer is in this window; "break" keeps the Settings page's
            # handler (bound for the whole application) from scrolling it too.
            for name in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                win.bind(name, self.wheel)
            win.bind("<Control-f>", lambda _e: self.search_entry.focus_set())
            self.area.bind("<Configure>", self.resized)
            self.search.trace_add("write", lambda *_: self.refilter())
            for var in (self.section, self.only_set, self.only_launcher):
                var.trace_add("write", lambda *_: self.refilter())
            # Typed in Settings while this window is open: shown here at once (the names not edited here).
            self.field_trace = app.vars["advanced"].trace_add("write", lambda *_: self.sync())
            if self.missing:
                self.empty.configure(text=t("d3d12/docs/switches.md is not in this copy, so there is no list to show. "
                                            "The Advanced field in Settings still takes NAME=value pairs."))
                self.empty.place(x=px(16), y=px(16))
                for widget in (self.search_entry, self.section_box):
                    widget.configure(state="disabled")
            self.sync(force=True)
            self.search_entry.focus_set()
            win.update_idletasks()
            self.open_ms = (time.perf_counter() - started) * 1000

        # ---- the values
        def sync(self, force=False):
            """Reads the Settings field again: every name not edited here takes the field's value."""
            try:
                text = self.app.vars["advanced"].get()
            except (KeyError, tk.TclError):
                return
            if not force and text == self.seen_text:
                return
            self.seen_text = text
            parsed = parse_advanced(text)[0]
            for name in self.names - self.edited:
                if parsed.get(name):
                    self.values[name] = parsed[name]
                else:
                    self.values.pop(name, None)
            self.render()
            self.count()

        def set_value(self, name, value):
            if value:
                self.values[name] = value
            else:
                self.values.pop(name, None)
            self.edited.add(name)
            self.count()

        def problems(self):
            return sorted(n for n, v in self.values.items() if advanced_value_problem(v))

        def count(self):
            n = sum(1 for v in self.values.values() if v.strip())
            text = t("{n} set", n=n)
            values, wrong = parse_advanced(self.seen_text or "")
            other = len([k for k in values if k not in self.names]) + len(wrong)
            if other:
                text += "  ·  " + t("{n} other entries of the field kept as typed", n=other)
            self.count_var.set(text)
            bad = self.problems()
            self.problem_var.set(t("Cannot be passed (a double quote or ;): {names}", names=", ".join(bad))
                                 if bad else "")

        def edits(self):
            """What Apply writes: the names edited here whose value differs from the field's."""
            now = parse_advanced(self.app.vars["advanced"].get())[0]
            return {n: self.values.get(n, "").strip() for n in sorted(self.edited)
                    if self.values.get(n, "").strip() != now.get(n, "")}

        def apply(self):
            """Writes the edits into the Settings field (its checks and rules then run). False, with a message, when a
            value cannot be passed."""
            bad = self.problems()
            if bad:
                messagebox.showwarning(t("Advanced mode"), t(
                    "These values cannot be passed: a double quote or ; would break the command line. Change them "
                    "first: {names}", names=", ".join(bad)), parent=self.win)
                return False
            var = self.app.vars["advanced"]
            current = var.get()
            merged = merge_advanced(current, self.edits())
            self.edited.clear()
            if merged != current:
                var.set(merged)
            self.sync(force=True)
            return True

        def close(self):
            if not self.apply():
                return
            self.hide_tip()
            try:
                self.app.vars["advanced"].trace_remove("write", self.field_trace)
            except (KeyError, tk.TclError, ValueError):
                pass
            self.app.advanced_window = None
            self.win.destroy()

        def reset_all(self):
            if not any(v for v in self.values.values()):
                return
            if not messagebox.askyesno(t("Reset all"), t(
                    "Clear every variable of this list? The other entries of the Advanced field are kept, and nothing "
                    "changes until Apply or Close."), parent=self.win):
                return
            for name in list(self.values):
                self.set_value(name, "")
            self.render()

        def open_findings(self):
            path = os.path.join(REPO, *FINDINGS_DOC)
            try:
                if WINDOWS:
                    os.startfile(path if os.path.isfile(path) else os.path.dirname(path))  # noqa: S606
                else:
                    subprocess.Popen(["xdg-open", path])
            except OSError:
                messagebox.showinfo(t("Advanced mode"), path, parent=self.win)

        # ---- the list
        def refilter(self):
            started = time.perf_counter()
            words = self.search.get().lower().split()
            section = self.section.get()
            section = "" if section == self.all_sections else section
            only_set, only_launcher = self.only_set.get(), self.only_launcher.get()
            self.shown = [i for i, r in enumerate(self.switches)
                          if (not section or r["section"] == section)
                          and (not only_set or self.values.get(r["name"], "").strip())
                          and (not only_launcher or r["launcher"])
                          and all(w in self.hay[i] for w in words)]
            self.first = 0
            self.render()
            self.win.update_idletasks()
            self.filter_ms = (time.perf_counter() - started) * 1000

        def full_rows(self):
            return max(1, self.area.winfo_height() // self.app.px(self.ROW_H))

        def resized(self, event):
            px = self.app.px
            row_h = px(self.ROW_H)
            self.visible = event.height // row_h + 1
            while len(self.pool) < self.visible:
                self.pool.append(self.make_row())
            self.desc_width = max(px(200), event.width - px(3) - px(16) - px(self.CONTROL_W) - px(32))
            for row in self.pool:
                row.desc.configure(wraplength=self.desc_width)
                row.key = None   # filled again at the new width
            self.render()

        def make_row(self):
            px = self.app.px
            row = tk.Frame(self.area, bg=PANEL, height=px(self.ROW_H))
            row.columnconfigure(1, weight=1)
            row.rowconfigure(0, weight=1)
            row.mark = tk.Frame(row, bg=PANEL, width=px(3))
            row.mark.grid(row=0, column=0, sticky="ns")
            body = tk.Frame(row, bg=PANEL)
            body.grid(row=0, column=1, sticky="nsew", padx=(px(13), px(16)), pady=(px(8), 0))
            line = tk.Frame(body, bg=PANEL)
            line.pack(fill="x")
            row.title = tk.Label(line, text="", bg=PANEL, fg=TEXT, font=("Consolas", 10), anchor="w", padx=0)
            row.title.pack(side="left")
            row.meta = tk.Label(line, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w", padx=0)
            row.meta.pack(side="left", padx=(px(10), 0))
            row.desc = tk.Label(body, text="", bg=PANEL, fg=MUTED, font=self.desc_font, anchor="nw", justify="left",
                                padx=0, wraplength=self.desc_width)
            row.desc.pack(fill="x", pady=(px(2), 0))
            control = tk.Frame(row, bg=PANEL, width=px(self.CONTROL_W))
            control.grid(row=0, column=2, sticky="nse", padx=(0, px(16)))
            control.pack_propagate(False)
            row.text_var = tk.StringVar()
            row.entry = tk.Entry(control, textvariable=row.text_var, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                                 relief="flat", font=("Consolas", 9), highlightthickness=1, highlightbackground=LINE,
                                 highlightcolor=EDGE)
            # The placeholder: a label laid over the empty entry, never its text, so it cannot become a value.
            row.hint = tk.Label(row.entry, text="", bg=FIELD, fg=FAINT, font=self.hint_font, padx=0, pady=0,
                                cursor="xterm")
            row.hint_text = ""
            row.focused = False
            row.hint.bind("<Button-1>", lambda _e: (row.entry.focus_set(), row.entry.icursor("end")))
            row.entry.bind("<FocusIn>", lambda _e: self.entry_focus(row, True), add="+")
            row.entry.bind("<FocusOut>", lambda _e: self.entry_focus(row, False), add="+")
            row.bool_var = tk.BooleanVar()
            row.switch = tk.Frame(control, bg=PANEL)
            row.toggle = Toggle(row.switch, row.bool_var, self.k)
            row.toggle.pack(side="left")
            row.state = tk.Label(row.switch, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 8), padx=0)
            row.state.pack(side="left", padx=(px(8), 0))
            tk.Frame(row, bg=ROW_LINE, height=1).grid(row=1, column=0, columnspan=3, sticky="ew")
            row.paint = [row, body, line, row.title, row.meta, row.desc, control, row.switch, row.toggle, row.state]
            row.name = row.key = row.mode = None
            row.meta_base = ""
            row.cut = False
            row.placed = False
            row.text_var.trace_add("write", lambda *_: self.typed(row))
            row.bool_var.trace_add("write", lambda *_: self.flipped(row))
            for widget in row.paint + [row.entry, row.hint, row.mark]:
                widget.bind("<Enter>", lambda _e: self.hover(row, True), add="+")
                widget.bind("<Leave>", lambda _e: self.left(row), add="+")
            for widget in (row.title, row.desc):
                widget.bind("<Enter>", lambda _e: self.tip_later(row), add="+")
                widget.bind("<Leave>", lambda _e: self.hide_tip(), add="+")
            return row

        def fit(self, text):
            """At most about two lines of the description column, cut with an ellipsis (the rest in a tooltip)."""
            room = self.desc_width * 1.8
            if self.desc_font.measure(text) <= room:
                return text, False
            low, high = 0, len(text)
            while low < high:
                mid = (low + high + 1) // 2
                if self.desc_font.measure(text[:mid] + "…") <= room:
                    low = mid
                else:
                    high = mid - 1
            return text[:low].rstrip() + "…", True

        def fit_hint(self, hint):
            """The placeholder cut with "…" to the value field's width (a long one would be clipped silently)."""
            room = self.app.px(self.CONTROL_W) - self.app.px(12)
            if self.hint_font.measure(hint) <= room:
                return hint
            hint = hint.rstrip("…")
            while hint and self.hint_font.measure(hint + "…") > room:
                hint = hint[:-1]
            return hint.rstrip() + "…"

        def render(self):
            """Fills the pool's rows from the filtered list, from self.first on."""
            if not self.pool:
                self.update_bar()
                return
            px = self.app.px
            row_h = px(self.ROW_H)
            limit = max(0, len(self.shown) - self.full_rows())
            self.first = max(0, min(self.first, limit))
            self.filling = True
            try:
                for i, row in enumerate(self.pool):
                    index = self.first + i
                    if i >= self.visible or index >= len(self.shown):
                        if row.placed:
                            row.place_forget()
                            row.placed = False
                        row.name = None
                        continue
                    if not row.placed:
                        row.place(x=0, y=i * row_h, relwidth=1, height=row_h)
                        row.placed = True
                    self.fill(row, self.switches[self.shown[index]])
            finally:
                self.filling = False
            if self.missing:
                return
            if self.shown:
                self.empty.place_forget()
            else:
                self.empty.configure(text=t("Nothing matches."))
                self.empty.place(x=px(16), y=px(16))
            self.update_bar()

        def fill(self, row, switch):
            name = switch["name"]
            value = self.values.get(name, "")
            if row.key != name:
                row.key = name
                row.name = name
                row.title.configure(text=name)
                meta = [switch["section"], switch["kind"]]
                if switch["ab"]:
                    meta.append("A/B")
                if switch["launcher"]:
                    meta.append(t("set by the launcher script"))
                if switch["findings"]:
                    meta.append(t("in findings.md"))
                row.meta_base = "  ·  ".join(meta)
                text, row.cut = self.fit(plain_description(switch["text"]) or t("No comment in the code."))
                row.desc.configure(text=text)
                mode = "switch" if switch["kind"] in (KIND_OFF_UNLESS_SET, KIND_ON_UNLESS_ZERO) else "entry"
                if mode != row.mode:
                    if row.mode is not None:
                        (row.entry if row.mode == "entry" else row.switch).pack_forget()
                    if mode == "entry":
                        row.entry.pack(fill="x", expand=True, ipady=self.app.px(4))
                    else:
                        row.switch.pack(side="right")
                    row.mode = mode
            # A value only the F1 menu's file holds (no Settings control has it: menu_only), shown on its row; the
            # menu file keeps it, the Advanced field does not take it.
            held = menu_only(getattr(self.app, "menu_shown", None) or {})
            meta = row.meta_base
            if name in held:
                meta += "  ·  " + t("F1 menu: {value}", value=menu_value(name, held[name]))
            if row.meta.cget("text") != meta:
                row.meta.configure(text=meta)
            if row.mode == "entry":
                if row.text_var.get() != value:
                    row.text_var.set(value)
                hint = self.hints.get(name) or t("value")
                if hint != row.hint_text:
                    row.hint_text = hint
                    row.hint.configure(text=self.fit_hint(hint))
                self.show_hint(row)
            else:
                on = value != "0" if switch["kind"] == KIND_ON_UNLESS_ZERO else bool(value) and value != "0"
                if row.bool_var.get() != on:
                    row.bool_var.set(on)
            self.paint_state(row, switch, value)

        def paint_state(self, row, switch, value):
            row.mark.configure(bg=PINK if value else row.cget("bg"))
            bad = bool(advanced_value_problem(value))
            edge = DANGER if bad else LINE
            row.entry.configure(highlightbackground=edge, highlightcolor=DANGER if bad else EDGE)
            if row.mode == "switch":
                on = row.bool_var.get()
                state = t("On") if on else t("Off")
                if not value:
                    state += " · " + t("default")
                row.state.configure(text=state, fg=TEXT if value else MUTED)

        def show_hint(self, row):
            """The placeholder shows while the entry is empty and does not have the focus."""
            show = row.mode == "entry" and not row.text_var.get() and not row.focused
            if show and not row.hint.winfo_manager():
                # Where the entry starts its text: inside its border and focus ring.
                inset = int(row.entry.cget("borderwidth")) + int(row.entry.cget("highlightthickness"))
                row.hint.place(x=inset, rely=0.5, anchor="w")
            elif not show and row.hint.winfo_manager():
                row.hint.place_forget()

        def entry_focus(self, row, inside):
            row.focused = inside
            self.show_hint(row)

        def typed(self, row):
            self.show_hint(row)
            if self.filling or row.name is None:
                return
            value = row.text_var.get()
            self.set_value(row.name, value.strip())
            self.paint_state(row, self.switches_by(row.name), value.strip())

        def flipped(self, row):
            if self.filling or row.name is None:
                return
            switch = self.switches_by(row.name)
            on = row.bool_var.get()
            if switch["kind"] == KIND_ON_UNLESS_ZERO:
                value = "" if on else "0"
            else:
                value = "1" if on else ""
            self.set_value(row.name, value)
            self.paint_state(row, switch, value)

        def switches_by(self, name):
            return self.by_name[name]

        def update_bar(self):
            total = len(self.shown)
            if self.missing:
                self.shown_var.set("")
                self.scroll.set(0, 1)
                return
            self.shown_var.set(t("{shown} of {total} shown", shown=total, total=len(self.switches)))
            if not total:
                self.scroll.set(0, 1)
                return
            full = self.full_rows()
            self.scroll.set(self.first / total, min(1.0, (self.first + full) / total))

        def scroll_to(self, first):
            limit = max(0, len(self.shown) - self.full_rows())
            first = max(0, min(int(first), limit))
            if first == self.first:
                return
            self.first = first
            self.hide_tip()
            # An entry keeps the focus while its row shows another name: the focus goes back to the list.
            focus = self.win.focus_get()
            if isinstance(focus, tk.Entry) and focus is not self.search_entry:
                self.area.focus_set()
            self.render()

        def yview(self, *args):
            if not args:
                return
            if args[0] == "moveto":
                self.scroll_to(round(float(args[1]) * len(self.shown)))
            elif args[0] == "scroll":
                step = self.full_rows() if args[2] == "pages" else 1
                self.scroll_to(self.first + int(args[1]) * step)

        def wheel(self, event):
            if getattr(event, "num", 0) in (4, 5):
                rows = -3 if event.num == 4 else 3
            elif event.delta:
                rows = -3 * (int(event.delta / 120) or (1 if event.delta > 0 else -1))
            else:
                return "break"
            self.scroll_to(self.first + rows)
            return "break"

        # ---- hover: colours only, nothing is drawn again under the pointer
        def hover(self, row, inside):
            colour = PANEL2 if inside else PANEL
            if row.cget("bg") == colour:
                return
            for widget in row.paint:
                widget.configure(bg=colour)
            if not (row.name and self.values.get(row.name)):
                row.mark.configure(bg=colour)

        def left(self, row):
            def check():
                try:
                    under = self.win.winfo_containing(*self.win.winfo_pointerxy())
                except (tk.TclError, KeyError):
                    under = None
                inside = under is not None and str(under).startswith(str(row))
                self.hover(row, inside)
            self.win.after(15, check)

        def tip_later(self, row):
            self.hide_tip()
            if row.cut and row.name:
                self.tip_job = self.win.after(450, lambda: self.show_tip(row))

        def show_tip(self, row):
            self.tip_job = None
            if not row.name or not self.win.winfo_exists():
                return
            x, y = self.win.winfo_pointerx() + self.app.px(14), self.win.winfo_pointery() + self.app.px(16)
            self.tip_window = tk.Toplevel(self.win)
            self.tip_window.wm_overrideredirect(True)
            self.tip_window.configure(bg=LINE)
            tip = plain_description(self.switches_by(row.name)["text"])
            tk.Label(self.tip_window, text=tip, bg=PANEL2, fg=TEXT, justify="left",
                     font=("Segoe UI", 9), wraplength=self.app.px(420), padx=self.app.px(10),
                     pady=self.app.px(7)).pack(padx=1, pady=1)
            self.tip_window.wm_geometry(f"+{x}+{y}")

        def hide_tip(self):
            if self.tip_job is not None:
                self.win.after_cancel(self.tip_job)
                self.tip_job = None
            if self.tip_window is not None:
                self.tip_window.destroy()
                self.tip_window = None

    class Launcher:
        PAGES = ("Play", "Settings", "Controls", "Mods", "Saves", "Tools", "News", "Help", "About")

        def __init__(self, root, settings):
            self.root = root
            self.settings = settings
            self.process: subprocess.Popen | None = None
            self.play_log: LaunchLog | None = None   # this PLAY's launcher log, from its first step to its end
            self.kind = ""          # what runs: "game", "update" or "tool"
            self.what = ""          # the same, as the dialogs name it (translated)
            self.diagnostic = False
            self.lines: queue.Queue = queue.Queue()
            self.state = "Ready"
            self.update_seen: dict | None = None
            self.checking = False            # an update check is running
            self.last_check: float | None = None
            self.rail_seen = ""
            self.news = None        # the What's new record (news_state) and page (news_page), read off the thread
            self.news_shown: dict | None = None
            self.news_all = False   # the page shows the whole CHANGELOG.md ("Earlier changes")
            self.news_filter = ""   # the category the page shows, "" = all
            # Tk sizes fonts in points, which follow the screen's scale; sizes in pixels go through px().
            self.k = max(1.0, root.winfo_fpixels("1i") / 96.0)
            root.title("Mandy Launcher")
            root.configure(bg=BG)
            width, height = self.px(1120), self.px(740)
            width = min(width, int(root.winfo_screenwidth() * 0.94))
            height = min(height, int(root.winfo_screenheight() * 0.88))
            root.geometry(f"{width}x{height}")
            root.minsize(min(self.px(900), width), min(self.px(600), height))
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.report_callback_exception = self.callback_failed
            self.auto_shown = None   # the first start's Auto preset (auto_first_start), shown on the Play card
            root.columnconfigure(1, weight=1)
            root.rowconfigure(0, weight=1)
            self.build_all("Play")
            # The F1 menu saves while the game runs: what the Play card shows of it is read again when the window
            # comes back to the front (and when a run ends, in finished()).
            root.bind("<FocusIn>", lambda _e: self.render_menu_settings(), add="+")
            self.read_rail()
            self.deps_missing, self.deps_prompted = [], False
            self.check_deps()   # from source too: Launcher.bat players and old zip copies never ran Mandy Setup
            self.read_news()   # What's new: the copy's CHANGELOG.md, and whether an update brought new lines
            self.root.after(1500, self.offer_shortcut)
            self.pump()
            # At every start, whatever an older launcher saved: players with the old "Check for updates at start"
            # unticked never saw an update. The check runs off the window's thread; without git or network the
            # Updates card says so.
            self.take_start_update()
            self.check_updates()
            self.tick_updates()
            # Then every 30 minutes while the window is open, and when it comes back to the front 10 minutes or
            # more after the last check (auto_check_due): an update shows in the Updates card and the rail, never
            # installed without the player's Update Mandy.
            root.bind("<FocusIn>", lambda _e: self.auto_check(focus=True), add="+")
            self.root.after(AUTO_CHECK_TICK_MS, self.auto_check_tick)

        def px(self, n):
            return int(n * self.k)

        def callback_failed(self, kind, value, tb):
            """An error in a button's code is shown in the output, not lost in a console nobody sees."""
            text = "".join(traceback.format_exception(kind, value, tb))
            print(text, file=sys.stderr)
            try:
                self.append("\n" + t("The launcher hit an error (please report it):") + "\n" + text)
            except tk.TclError:
                pass

        def build_all(self, page):
            """Builds every page (again after a language change: the texts are read when a page is built)."""
            for child in self.root.winfo_children():
                child.destroy()
            self.language_shown = self.settings["language"]
            self.advanced_window = None   # destroyed above with the other windows of the launcher
            self.vars: dict = {}
            self.choices: dict = {}   # a drop-down's shown text -> its value, by setting
            self.controls: dict = {}  # the Settings control of a setting, for apply_rules
            self.menu_notes: dict = {}  # the "F1 menu: <value>" label under a control, by setting
            # Windows' commit limit and RAM (commit_limit_bytes, physical_memory_bytes: one quick call each), read
            # again at every build; refresh_memory warns from them.
            self.memory = (commit_limit_bytes(), physical_memory_bytes())
            self.memory_line = self.profile_memory = self.fg_memory_play = None
            self.nav_buttons: dict = {}
            self.current = ""
            self.style()
            self.build_nav()
            self.content = tk.Frame(self.root, bg=BG)
            self.content.grid(row=0, column=1, sticky="nsew")
            self.content.columnconfigure(0, weight=1)
            self.content.rowconfigure(0, weight=1)
            self.pages = {name: tk.Frame(self.content, bg=BG) for name in self.PAGES}
            for frame in self.pages.values():
                frame.grid(row=0, column=0, sticky="nsew")
            self.build_play()
            self.build_settings()
            self.build_controls()
            self.build_mods()
            self.build_saves()
            self.build_tools()
            self.build_news()
            self.build_help()
            self.build_about()
            self.render_updates()
            self.show(page)
            self.render_news()

        # ---- look
        def style(self):
            s = ttk.Style(self.root)
            try:
                s.theme_use("clam")
            except tk.TclError:
                pass
            px = self.px
            s.configure(".", background=BG, foreground=TEXT, fieldbackground=NAV, bordercolor=LINE,
                        lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL, font=("Segoe UI", 10))
            s.configure("TFrame", background=BG)
            s.configure("TLabel", background=BG, foreground=TEXT)
            s.configure("Muted.TLabel", foreground=MUTED)
            s.configure("TButton", background=PANEL2, foreground=TEXT, padding=(px(14), px(6)), borderwidth=1,
                        bordercolor=LINE, font=("Segoe UI", 10), width=0)
            s.map("TButton", background=[("active", RAISED), ("disabled", NAV)], bordercolor=[("active", EDGE)],
                  foreground=[("disabled", FAINT)])
            s.configure("TEntry", insertcolor=TEXT, padding=px(5))
            s.configure("TCombobox", arrowcolor=TEXT, padding=px(4), fieldbackground=PANEL2, background=PANEL2)
            s.map("TCombobox", fieldbackground=[("disabled", PANEL), ("readonly", PANEL2)],
                  foreground=[("disabled", DISABLED), ("readonly", TEXT)], arrowcolor=[("disabled", DISABLED)],
                  selectbackground=[("readonly", PANEL2)], selectforeground=[("readonly", TEXT)],
                  background=[("readonly", PANEL2)])
            self.root.option_add("*TCombobox*Listbox.background", PANEL2)
            self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
            self.root.option_add("*TCombobox*Listbox.selectBackground", RAISED)
            self.root.option_add("*TCombobox*Listbox.selectForeground", TEXT)
            s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=px(32),
                        borderwidth=0)
            s.configure("Treeview.Heading", background=NAV, foreground=MUTED, relief="flat", font=("Segoe UI", 9),
                        padding=(px(8), px(6)))
            s.map("Treeview.Heading", background=[("active", NAV)], foreground=[("active", TEXT)])
            s.configure("Treeview.Item", padding=(px(8), 0))
            s.configure("Treeview.Cell", padding=(px(8), 0))
            s.map("Treeview", background=[("selected", RAISED)], foreground=[("selected", TEXT)])
            s.configure("Vertical.TScrollbar", background=PANEL, troughcolor=NAV, arrowcolor=MUTED, bordercolor=NAV,
                        lightcolor=PANEL, darkcolor=PANEL)
            s.map("Vertical.TScrollbar", background=[("active", LINE)])

        def build_nav(self):
            px = self.px
            nav = tk.Frame(self.root, bg=NAV, width=px(170))
            nav.grid(row=0, column=0, sticky="ns")
            nav.grid_propagate(False)
            nav.pack_propagate(False)
            tk.Label(nav, text="Mandy", bg=NAV, fg=TEXT, font=("Segoe UI Semibold", 15), anchor="w",
                     padx=0, pady=0).pack(fill="x", padx=px(16), pady=(px(16), 0))
            tk.Label(nav, text=t("Launcher"), bg=NAV, fg=MUTED, font=("Segoe UI", 9),
                     anchor="w").pack(fill="x", padx=px(16), pady=(0, px(16)))
            names = {"Play": t("Play"), "Settings": t("Settings"), "Controls": t("Controls"), "Mods": t("Mods"),
                     "Saves": t("Saves"), "Tools": t("Tools"), "News": t("What's new"), "Help": t("Help"),
                     "About": t("About")}
            for name in self.PAGES:
                row = tk.Frame(nav, bg=NAV, cursor="hand2")
                row.pack(fill="x", pady=(0, px(2)))
                mark = tk.Frame(row, bg=NAV, width=px(3))
                mark.pack(side="left", fill="y")
                label = tk.Label(row, text=names[name], bg=NAV, fg=MUTED, font=("Segoe UI", 10), anchor="w",
                                 padx=px(13), pady=px(6), cursor="hand2")
                label.pack(side="left", fill="x", expand=True)
                if name == "News":
                    # The count of changes the last update brought and the page has not shown yet (news_state).
                    self.news_badge = tk.Label(row, text="", bg=PINK, fg=ON_ACCENT, font=("Segoe UI Semibold", 8),
                                               padx=px(6), pady=0, cursor="hand2")
                    self.news_badge.bind("<Button-1>", lambda _e: self.show("News"))
                for widget in (row, label):
                    widget.bind("<Button-1>", lambda _e, n=name: self.show(n))
                    widget.bind("<Enter>", lambda _e, n=name: self.nav_hover(n, True))
                    widget.bind("<Leave>", lambda _e, n=name: self.nav_hover(n, False))
                self.nav_buttons[name] = (row, mark, label)
            # At the bottom of the rail, as in the mockup: up to date or not, the commit, the card and its driver.
            foot = tk.Frame(nav, bg=NAV)
            foot.pack(side="bottom", fill="x", padx=px(16), pady=(0, px(16)))
            self.build_branch_menu(foot)
            state = tk.Frame(foot, bg=NAV)
            state.pack(fill="x")
            self.rail_dot = self.status_dot(state, NAV)
            self.rail_dot.pack(side="left", anchor="n")
            self.rail_state = tk.StringVar(value="")
            tk.Label(state, textvariable=self.rail_state, bg=NAV, fg=TEXT, font=("Segoe UI", 8), anchor="w",
                     justify="left", wraplength=px(120)).pack(side="left", padx=(px(4), 0))
            self.rail_checked = tk.StringVar(value="")
            tk.Label(foot, textvariable=self.rail_checked, bg=NAV, fg=MUTED, font=("Segoe UI", 8),
                     anchor="w").pack(fill="x", pady=(0, px(4)))
            self.rail_info = tk.StringVar(value=self.rail_seen)
            tk.Label(foot, textvariable=self.rail_info, bg=NAV, fg=FAINT, font=("Segoe UI", 8), anchor="w",
                     justify="left", wraplength=px(136)).pack(fill="x")
            tk.Label(foot, text=t("Unofficial \u00b7 Runs your own copy"), bg=NAV, fg=FAINT, font=("Segoe UI", 8),
                     anchor="w", wraplength=px(136), justify="left").pack(fill="x", pady=(px(8), 0))

        def read_rail(self):
            """The commit and the card for the rail, read off the window's thread (the card takes a second)."""
            def work():
                try:
                    version = rail_version()
                    cards = graphics_cards()
                except Exception:
                    version, cards = "", []
                card = ""
                for name, driver in cards[:1]:
                    short = name.replace("NVIDIA GeForce ", "").replace("Laptop GPU", "Laptop")
                    number = nvidia_driver(driver) if "nvidia" in name.lower() else ""
                    card = short + (f" \u00b7 {number}" if number else "")
                self.lines.put(("rail", None, (version, card)))
            threading.Thread(target=work, daemon=True).start()

        def read_rail_version(self):
            """The rail's branch and commit read again (git only, not the card): after every update check and every
            update, so the corner names the commit the copy is at now, not the one it was at when the window
            opened."""
            def work():
                try:
                    version = rail_version()
                except Exception:
                    return
                self.lines.put(("rail_version", None, version))
            threading.Thread(target=work, daemon=True).start()

        # ---- main or beta (branch_menu): the copy the launcher runs, picked in the rail's corner
        def build_branch_menu(self, foot):
            current = branch_menu(self.settings, CHANNEL)[0]
            self.branch_var = tk.StringVar(value=current)
            pill = BranchPill(foot, self.branch_var, self.k,
                              lambda: BranchPopup(pill, branch_menu_rows(self.settings, CHANNEL), self.k,
                                                  self.pick_branch))
            pill.pack(fill="x", pady=(0, self.px(10)))
            self.branch_box = pill
            Tip([pill], t("main: the tested version. beta: main plus changes under test, in a second copy of its own; "
                          "your saves are shared."), self.k)

        def pick_branch(self, choice):
            current = branch_menu(self.settings, CHANNEL)[0]
            folder = beta_folder(self.settings, HOME_REPO)
            plan = branch_menu_plan(self.settings, CHANNEL, choice, is_mandy_repo(folder))
            if plan["action"] == "none":
                return
            if self.process is not None:
                messagebox.showinfo("Mandy", t("Something is already running. Stop it first."))
                self.branch_var.set(current)
                return
            if plan["confirm"] and not messagebox.askokcancel(t("Switch to beta"),
                                                              beta_confirm_text(plan["action"], folder)):
                self.branch_var.set(current)
                return
            apply_branch_plan(plan, self.write_channel, self.update, self.restart_launcher,
                              lambda: self.clone_beta(folder, current))

        def write_channel(self, changes):
            """The branch menu's choice into the saved settings (only these keys: an unsaved edit on the Settings page
            stays unsaved) and into the Settings page's own fields."""
            saved = load_settings()
            saved.update(changes)
            self.settings.update(changes)
            try:
                save_settings(saved)
            except OSError as exc:
                self.append(t("Could not save: {error}", error=exc) + "\n")
            if "repo_branch" in changes and "repo_branch" in getattr(self, "vars", {}):
                self.vars["repo_branch"].set(changes["repo_branch"] or REPO_BRANCH)

        def clone_beta(self, folder, current):
            """beta's first pick: git clone --branch beta into its own folder, then a restart on it."""
            missing = self.missing_now()
            git = find_git()
            if update_gate(missing) == "locked" or git is None:
                self.branch_var.set(current)
                self.locked(missing or [deps.GIT])
                return
            if os.path.exists(folder) and os.listdir(folder):
                self.branch_var.set(current)
                messagebox.showwarning(t("Switch to beta"), t(
                    "{folder} already exists and is not a Mandy copy: move or delete it, then pick beta again.",
                    folder=folder))
                return
            self.beta_target, self.branch_shown = folder, current
            self.show("Play")
            self.run(clone_command(git, folder, source_url(self.settings), BETA_BRANCH), "beta_clone",
                     t("the beta download"), "Updating")

        def finish_beta_clone(self, code):
            folder = getattr(self, "beta_target", "")
            if code == 0 and is_mandy_repo(folder):
                seed_beta_copy(HOME_REPO, folder)
                self.write_channel({"channel": BETA_BRANCH, "beta_dir": folder})
                self.append(t("Beta downloaded to {folder}: the launcher restarts on it.", folder=folder) + "\n")
                self.restart_pending = True
            else:
                self.branch_var.set(getattr(self, "branch_shown", REPO_BRANCH))
                self.append(t("Beta could not be downloaded: you stay on main.") + "\n")

        def nav_hover(self, name, inside):
            if name != self.current:
                row, mark, label = self.nav_buttons[name]
                for widget in (row, label):
                    widget.configure(bg=PANEL if inside else NAV)

        def show(self, name):
            self.current = name
            self.pages[name].tkraise()
            for key, (row, mark, label) in self.nav_buttons.items():
                chosen = key == name
                row.configure(bg=PANEL if chosen else NAV)
                label.configure(bg=PANEL if chosen else NAV, fg=TEXT if chosen else MUTED)
                mark.configure(bg=PINK if chosen else NAV)
            if name == "Mods":
                self.refresh_mods()
            if name == "Saves":
                self.refresh_saves()
            if name == "Controls":
                self.refresh_controls_note()
            if name == "News":
                self.news_opened()

        def title(self, parent, text, row=0, note=None):
            ttk.Label(parent, text=text, font=("Segoe UI Semibold", 20)).grid(row=row, column=0, columnspan=3,
                                                                               sticky="w")
            if note:
                ttk.Label(parent, text=note, style="Muted.TLabel", wraplength=self.px(760), justify="left").grid(
                    row=row + 1, column=0, columnspan=3, sticky="w", pady=(self.px(2), 0))

        # ---- Play
        def build_play(self):
            """The Play page as cards: PLAY with the state and the game folder, the updates (state, last check, what
            is new) beside it, and the output under both."""
            px = self.px
            page = self.pages["Play"]
            page.columnconfigure(0, weight=1, uniform="play")
            page.columnconfigure(1, weight=1, uniform="play")
            page.rowconfigure(2, weight=1)
            tk.Frame(page, bg=BG, height=px(24)).grid(row=0, column=0, columnspan=2)
            # What Mandy needs on this PC and lacks (check_deps): "Missing: Git, Rust [Install] [Not now]", over the
            # page's top margin, hidden while nothing is missing.
            self.deps_banner = tk.Frame(page, bg=PANEL2, highlightthickness=1, highlightbackground=EDGE)
            self.deps_text = tk.StringVar(value="")
            # One action: the tools are required, so there is no "Not now" (play_gate, update_gate).
            ttk.Button(self.deps_banner, text=t("Install"), command=self.install_deps).pack(
                side="right", padx=(px(4), px(8)), pady=px(4))
            tk.Label(self.deps_banner, textvariable=self.deps_text, bg=PANEL2, fg=TEXT, font=("Segoe UI Semibold", 10),
                     anchor="w", justify="left", wraplength=px(640)).pack(side="left", fill="x", expand=True,
                                                                         padx=px(12), pady=px(6))

            play = self.card(page, 1, 0, t("Play"), t("Starts the game from your own copy \u00b7 Unofficial"))
            self.play_canvas = tk.Canvas(play, bg=PANEL, highlightthickness=0, width=px(260), height=px(64))
            self.play_canvas.grid(row=play.next_row, column=0, columnspan=2, sticky="w", padx=px(16),
                                  pady=(px(8), px(10)))
            play.next_row += 1
            # PLAY (Stop while something runs): a rounded pill in the violet-to-pink gradient, lighter under the
            # pointer.
            self.button_hover = False
            self.play_canvas.tag_bind("button", "<Button-1>", lambda _e: self.stop() if self.process else self.play())
            # The widget's own Enter/Leave, not its items': the pill's items are made again when PLAY turns into
            # Stop, and items made under the pointer send Leave/Enter again; hovering only recolours them in place.
            self.play_canvas.bind("<Enter>", lambda _e: self.hover_button(True))
            self.play_canvas.bind("<Leave>", lambda _e: self.hover_button(False))
            self.status_var = tk.StringVar(value=t(self.state))
            tk.Label(play, textvariable=self.status_var, bg=PANEL, fg=TEXT, font=("Segoe UI", 10),
                     anchor="w", justify="left", wraplength=px(420)).grid(row=play.next_row, column=0, columnspan=2,
                                                                          sticky="ew", padx=px(16))
            play.next_row += 1
            self.hint_var = tk.StringVar()
            tk.Label(play, textvariable=self.hint_var, bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w",
                     justify="left", wraplength=px(420)).grid(row=play.next_row, column=0, columnspan=2, sticky="ew",
                                                              padx=px(16), pady=(px(4), 0))
            play.next_row += 1
            # While no game folder with the executable is set: a box that says so where PLAY is, with the button that
            # picks it (refresh_hint shows or hides it; the same field as Settings' Game folder).
            self.folder_box = tk.Frame(play, bg=PANEL2, highlightthickness=1, highlightbackground=WARN)
            self.folder_box.grid(row=play.next_row, column=0, columnspan=2, sticky="ew", padx=px(16),
                                 pady=(px(12), px(4)))
            self.folder_box.columnconfigure(0, weight=1)
            tk.Label(self.folder_box, text=t("Where is your game?"), bg=PANEL2, fg=TEXT, font=("Segoe UI", 10),
                     anchor="w").grid(row=0, column=0, sticky="ew", padx=px(12), pady=(px(10), 0))
            tk.Label(self.folder_box, text=t("Choose the folder of your own copy, the one with {exe}.",
                                             exe=EXPECTED_EXE),
                     bg=PANEL2, fg=MUTED, font=("Segoe UI", 8), anchor="w", justify="left",
                     wraplength=px(380)).grid(row=1, column=0, sticky="ew", padx=px(12), pady=(px(2), 0))
            self.folder_error = tk.StringVar()
            self.folder_error_label = tk.Label(self.folder_box, textvariable=self.folder_error, bg=PANEL2, fg=DANGER,
                                               font=("Segoe UI", 8), anchor="w", justify="left", wraplength=px(380))
            self.folder_error_label.grid(row=2, column=0, sticky="ew", padx=px(12), pady=(px(2), 0))
            self.folder_error_label.grid_remove()
            PrimaryButton(self.folder_box, t("Choose game folder"), self.choose_game_folder, self.k,
                          bg=PANEL2).grid(row=3, column=0, sticky="w", padx=px(12), pady=(px(10), px(12)))
            self.folder_box.grid_remove()
            play.next_row += 1
            # One line while the saved profile is Series X and Windows' commit limit is under what it needs
            # (memory_note); refresh_hint shows or hides it. A warning only: PLAY stays as it is.
            self.memory_line = tk.Label(play, text="", bg=PANEL, fg=WARN, font=("Segoe UI", 8), anchor="w",
                                        justify="left", wraplength=px(420))
            self.memory_line.grid(row=play.next_row, column=0, columnspan=2, sticky="ew", padx=px(16),
                                  pady=(px(4), 0))
            self.memory_line.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))
            Tip([self.memory_line], page_file_steps(self.memory[1]), self.k)
            play.next_row += 1
            # After the first start applied the Auto preset (auto_first_start): what it picked, in one line, and
            # Change, which opens Settings. Hidden otherwise (render_auto).
            self.auto_box = tk.Frame(play, bg=PANEL)
            self.auto_box.grid(row=play.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(4), 0))
            self.auto_box.columnconfigure(0, weight=1)
            self.auto_label = tk.Label(self.auto_box, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w",
                                       justify="left", wraplength=px(360), padx=0)
            self.auto_label.grid(row=0, column=0, sticky="ew")
            self.auto_label.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(140), e.width - 4)))
            change = tk.Label(self.auto_box, text=t("Change"), bg=PANEL, fg=TEXT, font=("Segoe UI", 8, "underline"),
                              cursor="hand2", padx=0)
            change.grid(row=0, column=1, sticky="ne", padx=(px(8), 0))
            change.bind("<Button-1>", lambda _e: self.show("Settings"))
            play.next_row += 1
            self.render_auto()
            # One line while the saved frame generation is DLSS at 4x or more on a card of 8 GB or less
            # (fg_memory_note); refresh_memory shows or hides it. A warning only.
            self.fg_memory_play = tk.Label(play, text="", bg=PANEL, fg=WARN, font=("Segoe UI", 8), anchor="w",
                                           justify="left", wraplength=px(420))
            self.fg_memory_play.grid(row=play.next_row, column=0, columnspan=2, sticky="ew", padx=px(16),
                                     pady=(px(2), 0))
            self.fg_memory_play.bind("<Configure>",
                                     lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))
            self.fg_memory_play.grid_remove()
            play.next_row += 1
            # What PLAY passes, so a player sees the options before starting (Settings changes them).
            self.options_var = tk.StringVar()
            options = tk.Label(play, textvariable=self.options_var, bg=PANEL, fg=MUTED, font=("Consolas", 8),
                               anchor="w", justify="left", wraplength=px(420))
            options.grid(row=play.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(8), px(12)))
            options.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))
            play.next_row += 1
            # What the in-game F1 menu saved (d3d12/leonida-settings.txt), which the script applies at every start
            # over the options above unless one of them was changed since the last PLAY.
            self.menu_box = tk.Frame(play, bg=PANEL)
            self.menu_box.grid(row=play.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(0, px(16)))
            self.menu_box.columnconfigure(0, weight=1)
            play.next_row += 1
            self.menu_shown = None
            self.render_menu_settings()
            self.draw_button()

            news = self.card(page, 1, 1, t("Updates"))
            self.update_body = tk.Frame(news, bg=PANEL)
            self.update_body.grid(row=news.next_row, column=0, columnspan=2, sticky="nsew", padx=px(16),
                                  pady=(px(8), px(16)))
            self.update_body.columnconfigure(0, weight=1)
            news.next_row += 1

            out = self.card(page, 2, 0, t("Output"), wide=True)
            out.grid_configure(pady=(0, px(24)))
            buttons = tk.Frame(out, bg=PANEL)
            buttons.grid(row=0, column=1, sticky="e", padx=px(16), pady=(px(12), 0))
            ttk.Button(buttons, text=t("Run in diagnostic mode"), command=self.play_diagnostic).pack(side="left")
            ttk.Button(buttons, text=t("Copy my info"), command=self.copy_info).pack(side="left", padx=(px(8), 0))
            ttk.Button(buttons, text=t("Copy info for a bug report"), command=self.copy_report).pack(
                side="left", padx=(px(8), 0))
            box = tk.Frame(out, bg=PANEL)
            box.grid(row=out.next_row, column=0, columnspan=2, sticky="nsew", padx=px(16), pady=(px(8), px(16)))
            out.rowconfigure(out.next_row, weight=1)
            box.columnconfigure(0, weight=1)
            box.rowconfigure(0, weight=1)
            self.log = tk.Text(box, bg=FIELD, fg=TEXT, insertbackground=TEXT, relief="flat", wrap="word",
                               font=("Consolas" if WINDOWS else "monospace", 9), state="disabled", height=6,
                               highlightthickness=1, highlightbackground=LINE, padx=px(8), pady=px(6))
            scroll = ttk.Scrollbar(box, orient="vertical", command=self.log.yview)
            self.log.configure(yscrollcommand=scroll.set)
            self.log.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            self.refresh_hint()

        def render_menu_settings(self, force=False):
            """The Play card's "Saved in the F1 menu" section and the F1 notes of Settings, from the menu file as it
            is now. Built again only when what the file says changed (the window's focus calls this often). The sync
            runs first (sync_menu_now: what F1 saved taken into Settings, the launcher's changes written there)."""
            synced = self.sync_menu_now()
            values, _mtime, error = read_menu_file(REPO)
            taken = bool(synced and synced["taken"])
            if values == self.menu_shown and error == getattr(self, "menu_error", "") and not force and not taken:
                return
            self.menu_shown = values
            self.menu_error = error
            self.render_menu_notes(values)
            window = getattr(self, "advanced_window", None)
            if window is not None:
                with contextlib.suppress(tk.TclError, AttributeError):
                    window.render()   # its rows show what only the F1 menu holds (menu_only)
            # The F1 menu's console can be the one the next PLAY runs: Play's commit-limit line follows it, and so
            # does frame generation with ray tracing on Settings (apply_rules), as the menu's ray tracing and frame
            # generation do (launch_values).
            self.refresh_memory()
            self.apply_rules()
            px = self.px
            box = getattr(self, "menu_box", None)
            if box is None:
                return
            for child in box.winfo_children():
                child.destroy()
            tk.Frame(box, bg=ROW_LINE, height=1).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, px(10)))
            tk.Label(box, text=t("Saved in the F1 menu"), bg=PANEL, fg=TEXT, font=("Segoe UI Semibold", 9),
                     anchor="w", padx=0).grid(row=1, column=0, sticky="w")
            if not values:
                tk.Label(box, text=t("Nothing saved in the F1 menu"), bg=PANEL, fg=MUTED, font=("Segoe UI", 8),
                         anchor="w", padx=0).grid(row=2, column=0, columnspan=2, sticky="w", pady=(px(2), 0))
                return
            self.quiet_button(box, t("Clear F1 settings"), self.clear_menu).grid(row=1, column=1, sticky="e")
            lines = menu_lines(values)
            shown = 5 if len(lines) > 6 else 6
            row = 2
            for text in lines[:shown]:
                tk.Label(box, text=text, bg=PANEL, fg=TEXT, font=("Segoe UI", 9), anchor="w", padx=0).grid(
                    row=row, column=0, columnspan=2, sticky="w", pady=(px(4) if row == 2 else 0, 0))
                row += 1
            if len(lines) > shown:
                more = tk.Label(box, text=t("+ {n} more", n=len(lines) - shown), bg=PANEL, fg=FAINT,
                                font=("Segoe UI", 8), anchor="w", padx=0)
                more.grid(row=row, column=0, columnspan=2, sticky="w")
                Tip([more], "\n".join(lines), self.k)
                row += 1
            note = tk.Label(box, text=t("These apply at every start unless you change the same option here before "
                                        "PLAY"), bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w",
                            justify="left", wraplength=px(400), padx=0)
            note.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(px(6), 0))
            note.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))

        def quiet_button(self, parent, text, command):
            """A secondary action that stays out of the way: muted text in a thin frame, brighter under the pointer
            (the widget's own Enter/Leave, recolouring only)."""
            px = self.px
            label = tk.Label(parent, text=text, bg=PANEL, fg=MUTED, font=("Segoe UI", 8), padx=px(10), pady=px(3),
                             cursor="hand2", highlightthickness=1, highlightbackground=LINE, highlightcolor=EDGE,
                             takefocus=1)
            label.bind("<Button-1>", lambda _e: command())
            label.bind("<Return>", lambda _e: command())
            label.bind("<space>", lambda _e: command())
            label.bind("<Enter>", lambda _e: label.configure(fg=TEXT, highlightbackground=EDGE))
            label.bind("<Leave>", lambda _e: label.configure(fg=MUTED, highlightbackground=LINE))
            return label

        def clear_menu(self):
            if self.process is not None and self.kind == "game":
                messagebox.showinfo(t("Clear F1 settings"), t("Close the game first: it writes this file."))
                return
            if not messagebox.askyesno(t("Clear F1 settings"), t(
                    "Delete what the F1 menu saved ({file})? The next start uses the launcher's options and the "
                    "game's defaults.", file=os.path.join("d3d12", MENU_FILE))):
                return
            try:
                clear_menu_settings(REPO)
            except OSError as exc:
                messagebox.showwarning(t("Clear F1 settings"), t("Could not delete it: {error}", error=exc))
            self.render_menu_settings()

        def sync_card(self):
            """The card the sync judges the masked settings by (card_facts of the saved Graphics card)."""
            try:
                if getattr(self, "card_read", None) is None:
                    self.card_read = read_entries()
                return card_facts(self.card_read, self.settings.get("adapter", ""))
            except (AttributeError, OSError):
                return {}

        def sync_menu_now(self, force=False):
            """The F1 sync (sync_menu, THE RULE there) for the window, on the menu file of the copy in use (REPO):
            what the launcher changed since the last pass (Save, PLAY: menu_base) wins and is written; otherwise the
            newer of the file and the launcher wins. What the menu wins goes into launcher.json (only those keys and
            the times: other unsaved choices stay unsaved) and into the controls that hold no edit of the player's.
            Skipped while neither the file (time, size) nor the launcher's settings changed. None when skipped."""
            if not WINDOWS:
                return None
            base = getattr(self, "menu_base", None)
            changed = menu_changed_options(base, self.settings) if base is not None else []
            try:
                info = os.stat(menu_file(REPO))
                stamp = (info.st_mtime_ns, info.st_size)
            except OSError:
                stamp = None
            if base is not None and not changed and not force and stamp == getattr(self, "menu_stamp", None):
                return None
            before = dict(self.settings)
            result = sync_menu(self.settings, REPO, self.sync_card(), changed=changed)
            new = result["settings"]
            keys = {k for option in result["taken"] for k in MENU_SYNC_KEYS[option]}
            if new.get("menu_sync") != before.get("menu_sync"):
                keys.add("menu_sync")
            if keys:
                edited = self.edited_options(before) if result["taken"] else set()
                update = {k: new[k] for k in keys}
                self.settings.update(update)
                try:
                    saved = load_settings()
                    saved.update(update)
                    save_settings(saved)
                except OSError as exc:
                    self.append(t("Could not save: {error}", error=exc) + "\n")
                for option in result["taken"]:
                    if option not in edited:
                        self.show_option(option)
            if result["error"] and changed:
                self.append(t("The F1 menu file was not updated: {error}", error=result["error"]) + "\n")
            self.menu_base = {k: self.settings.get(k) for o, ks in MENU_SYNC_KEYS.items()
                              for k in MENU_SYNC_DEPENDS.get(o, ks) + ks}
            try:
                info = os.stat(menu_file(REPO))
                self.menu_stamp = (info.st_mtime_ns, info.st_size)
            except OSError:
                self.menu_stamp = None
            return result

        def edited_options(self, saved):
            """The settings shared with F1 whose Settings control holds a value not saved yet (`saved`): the sync
            leaves those controls as the player set them."""
            if "rt" not in getattr(self, "vars", {}):
                return set()
            try:
                now = self.settings_now()
            except (tk.TclError, KeyError, ValueError):
                return set(MENU_SYNC_KEYS)
            return {o for o, keys in MENU_SYNC_KEYS.items() if any(now.get(k) != saved.get(k) for k in keys)}

        def show_option(self, option):
            """The Settings control of `option` set to the saved value (after the F1 sync took it over)."""
            v, s = getattr(self, "vars", {}), self.settings
            if option == "profile" and "profile" in v:
                v["profile"].set(("s" if s["series_s"] else "x") if WINDOWS else ("x" if s["series_x"] else "s"))
            elif option in ("dlss", "smooth_motion") and option in v:
                v[option].set(bool(s[option]))
            elif option == "fg_mode" and "fg_mode" in v:
                v["fg_mode"].set(saved_fg_mode(s))
                self.set_choice_value("frame_gen", str(s["frame_gen"]))
            elif option == "rt" and "rt" in v:
                v["rt"].set("hw" if s["hardware_rt"] else "off")
            elif option in ("aspect", "present_scale"):
                self.set_choice_value(option, s[option])

        def set_choice_value(self, key, value):
            """set_choice, adding `value` to the list when it is not one of its entries (a shape the menu saved);
            the Fit button of Picture in the window stands for "" and "fit" alike."""
            choices = self.choices.get(key)
            if choices is None or key not in self.vars:
                return
            if value not in choices.values():
                if key == "present_scale" and value in ("", "fit"):
                    label = next((text for text, v in choices.items() if v in ("", "fit")), None)
                    if label is not None:
                        choices[label] = value
                else:
                    choices[value] = value
                    control = self.controls.get(key)
                    if isinstance(control, ttk.Combobox):
                        control.configure(values=list(control.cget("values")) + [value])
            self.set_choice(key, value)

        def render_menu_notes(self, values):
            """The muted "F1 menu: <value>" under a Settings control whose setting the menu file also holds, while
            the two still disagree (menu_note with the launcher's settings); every one says so when the file is there
            but could not be read."""
            error = getattr(self, "menu_error", "")
            for key, label in getattr(self, "menu_notes", {}).items():
                text = (t("F1 menu file not read: {error}", error=error) if error
                        else menu_note(key, values, self.settings))
                label.configure(text=text)
                if text:
                    label.pack(fill="x")
                else:
                    label.pack_forget()

        def render_updates(self):
            """The Updates card and the rail's state, from update_seen, checking and last_check (they outlive a
            rebuild of the window)."""
            px = self.px
            body = self.update_body
            for child in body.winfo_children():
                child.destroy()
            status = self.update_seen or {}
            kind = status.get("kind")
            if kind == "behind":
                head = t("{n} update(s) available", n=status["behind"])
            elif kind == "current":
                head = t("Up to date")
            elif kind == "noupstream":
                head = t("No branch to follow")
            elif kind == "gone":
                head = t("Update source unavailable")
            elif kind == "busy":
                head = t("Update server busy")
            elif kind == "offline":
                head = t("No connection")
            elif kind:
                head = update_note(status) or t("Could not check for updates")
            else:
                head = t("Not checked yet")
            top = tk.Frame(body, bg=PANEL)
            top.grid(row=0, column=0, sticky="ew")
            self.status_dot(top, PANEL).pack(side="left", anchor="n")
            tk.Label(top, text=head, bg=PANEL, fg=TEXT, font=("Segoe UI", 10), anchor="w", justify="left",
                     wraplength=px(300)).pack(side="left", padx=(px(4), 0), fill="x")
            line = tk.Frame(body, bg=PANEL)
            line.grid(row=1, column=0, sticky="ew", pady=(px(4), px(8)))
            self.last_check_var = tk.StringVar(value=self.last_check_text())
            tk.Label(line, textvariable=self.last_check_var, bg=PANEL, fg=MUTED, font=("Segoe UI", 8),
                     anchor="w").pack(side="left")
            check = ttk.Button(line, text=t("Check now"), command=lambda: self.check_updates(fetch=True, manual=True))
            check.pack(side="right")
            if self.checking:
                check.state(["disabled"])
            changes = status.get("changes") or [] if kind == "behind" else []
            row = 2
            if changes:
                tk.Label(body, text=t("What is new:"), bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w").grid(
                    row=row, column=0, sticky="ew", pady=(px(4), px(4)))
                row += 1
                # A log: the pull request's number in mono in a column of its own (blank for a direct commit),
                # the title in the interface font, cut to the card's width.
                entries = tk.Frame(body, bg=PANEL)
                entries.grid(row=row, column=0, sticky="ew")
                entries.columnconfigure(0, weight=1)
                lines = []
                for index, change in enumerate(changes[:6]):
                    entry = tk.Frame(entries, bg=PANEL)
                    entry.grid(row=index, column=0, sticky="ew")
                    number = f"#{change['pr']}" if change.get("pr") else ""
                    tk.Label(entry, text=number, bg=PANEL, fg=MUTED, font=("Consolas", 9), width=6, anchor="w",
                             padx=0).pack(side="left")
                    label = tk.Label(entry, text="", bg=PANEL, fg=TEXT, font=("Segoe UI", 9), anchor="w", padx=0)
                    label.pack(side="left", fill="x", expand=True, padx=(px(4), 0))
                    title = change_line(dict(change, pr=None), limit=200)
                    lines.append((label, title))
                self.fit_lines(entries, lines, indent=lines[0][0].master.winfo_children()[0])
                row += 1
                more = status["behind"] - min(6, len(changes))
                if more > 0:
                    tk.Label(body, text=t("+ {n} more", n=more), bg=PANEL, fg=FAINT, font=("Segoe UI", 8),
                             anchor="w").grid(row=row, column=0, sticky="ew", pady=(px(4), 0))
                    row += 1
            if kind in ("gone", "busy", "offline"):
                tk.Label(body, text=update_note(status), bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w",
                         justify="left", wraplength=px(300)).grid(row=row, column=0, sticky="ew", pady=(0, px(4)))
                row += 1
            if kind == "gone":
                holder = tk.Frame(body, bg=PANEL)
                holder.grid(row=row, column=0, sticky="w", pady=(px(8), 0))
                ttk.Button(holder, text=t("Open the repository setting"), command=self.open_repo_setting).pack(
                    side="left")
                row += 1
            if kind in ("behind", "zip"):
                holder = tk.Frame(body, bg=PANEL)
                holder.grid(row=row, column=0, sticky="w", pady=(px(12), 0))
                PrimaryButton(holder, t("Update Mandy"), self.update, self.k, bg=PANEL).pack(side="left")
            self.render_rail()

        def dot_colour(self):
            """The status dot's colour, the same in the Updates card and the rail: green up to date, amber with
            updates, red when the check failed, grey otherwise and while a check runs."""
            kind = (self.update_seen or {}).get("kind")
            if self.checking:
                return FAINT
            return {"current": OK, "behind": WARN, "zip": WARN, "error": DANGER, "gone": WARN, "busy": WARN}.get(
                kind, FAINT)

        def status_dot(self, parent, bg):
            return tk.Label(parent, text="\u25cf", bg=bg, fg=self.dot_colour(), font=("Segoe UI", 9), padx=0, pady=0)

        def render_rail(self):
            """The update state at the bottom of the rail, in step with the Updates card, and when it was checked."""
            status = self.update_seen or {}
            kind = status.get("kind")
            if self.checking:
                text = t("Checking ...")
            elif kind == "behind":
                text = t("{n} update(s) available", n=status["behind"])
            elif kind == "current":
                text = t("Up to date")
            elif kind == "zip":
                text = t("Zip copy: press Update Mandy")
            elif kind == "nogit":
                text = t("Git not installed")
            elif kind == "noupstream":
                text = t("No branch to follow")
            elif kind == "gone":
                text = t("Update source unavailable")
            elif kind == "busy":
                text = t("Update server busy")
            elif kind == "offline":
                text = t("No connection")
            elif kind == "error":
                text = t("Update check failed")
            else:
                text = t("Not checked yet")
            self.rail_state.set(text)
            self.rail_dot.configure(fg=self.dot_colour())
            self.rail_checked.set(t("Checked {time}", time=time.strftime("%H:%M", time.localtime(self.last_check)))
                                  if self.last_check is not None and not self.checking else "")

        def fit_lines(self, body, lines, indent=None):
            """Each line cut with an ellipsis to the width the card gives it (less the `indent` widget before each
            line), again when the window is resized."""
            import tkinter.font as tkfont
            font = tkfont.Font(family="Segoe UI", size=9)

            def fit(_event=None):
                room = body.winfo_width() - self.px(8) - (indent.winfo_reqwidth() if indent is not None else 0)
                if room <= 1:
                    return
                for label, text in lines:
                    shown = text
                    if font.measure(shown) > room:
                        while shown and font.measure(shown + "\u2026") > room:
                            shown = shown[:-1]
                        shown = shown.rstrip() + "\u2026"
                    label.configure(text=shown)
            for label, text in lines:
                label.configure(text=text)
            body.bind("<Configure>", fit)
            job = body.after_idle(fit)
            body.bind("<Destroy>", lambda _event: body.after_cancel(job))

        def last_check_text(self):
            if self.checking:
                return t("Checking ...")
            if self.last_check is None:
                return ""
            ago = time.time() - self.last_check
            when = time.strftime("%H:%M", time.localtime(self.last_check))
            if ago < 60:
                since = t("just now")
            elif ago < 3600:
                since = t("{n} min ago", n=int(ago // 60))
            else:
                since = t("{n} h ago", n=int(ago // 3600))
            return t("Last check: {time} ({since})", time=when, since=since)

        def tick_updates(self):
            """Keeps "Last check: ... (n min ago)" current."""
            try:
                self.last_check_var.set(self.last_check_text())
            except (AttributeError, tk.TclError):
                pass
            self.root.after(30000, self.tick_updates)

        def hover_button(self, inside):
            if inside == self.button_hover:
                return
            self.button_hover = inside
            self.play_canvas.configure(cursor="hand2" if inside else "")
            self.colour_button()

        def colour_button(self):
            """The pill's colours for the state and the pointer, set on the lines draw_button made."""
            running = self.process is not None
            left, right = (DANGER, "#dc2626") if running else (VIOLET, PINK)
            if self.button_hover:
                left, right = blend(left, "#ffffff", 0.15), blend(right, "#ffffff", 0.15)
            lines = getattr(self, "button_lines", [])
            last = max(1, len(lines) - 1)
            for i, item in enumerate(lines):
                self.play_canvas.itemconfigure(item, fill=blend(left, right, i / last))

        def draw_button(self):
            """The pill: one vertical line a pixel wide per column, cut to the rounded ends, so the gradient keeps
            round corners. No shadow: a stippled one shows as dots."""
            canvas, px = self.play_canvas, self.px
            canvas.delete("button")
            self.sync_full_check_button()   # greyed while the game runs: every start and end comes through here
            running = self.process is not None
            text = ("\u25a0  " + t("Stop")) if running else t("PLAY")
            w, h = px(250), px(60)
            x0, y0 = 0, px(2)
            r = h / 2
            lines = []
            for i in range(w):
                cx = i + 0.5
                if cx < r:
                    dy = r - (r * r - (r - cx) ** 2) ** 0.5
                elif cx > w - r:
                    dy = r - (r * r - (cx - (w - r)) ** 2) ** 0.5
                else:
                    dy = 0
                lines.append(canvas.create_line(x0 + i, y0 + dy, x0 + i, y0 + h - dy, tags="button"))
            self.button_lines = lines
            canvas.create_text(x0 + w // 2, y0 + h // 2, text=text, fill=ON_ACCENT,
                               font=("Segoe UI", 16, "bold"), tags="button")
            self.colour_button()

        def refresh_options(self):
            try:
                args = (switch_args(for_card(self.settings, self.card_now()))
                        + [f"{k}={v}" for k, v in extra_variables(self.settings).items()])
                self.options_var.set(t("Options: {switches}", switches=" ".join(args) or t("the defaults")))
            except (AttributeError, tk.TclError):
                pass

        def show_auto(self, pick):
            """The Play card's line for the Auto preset the first start applied (`pick`: auto_pick)."""
            self.auto_shown = pick
            self.render_auto()

        def render_auto(self):
            box = getattr(self, "auto_box", None)
            if box is None:
                return
            pick = getattr(self, "auto_shown", None)
            if pick:
                self.auto_label.configure(text=t("Settings picked for this PC: {what}", what=auto_summary(pick)))
                box.grid()
            else:
                box.grid_remove()

        def refresh_memory(self):
            """The commit-limit warnings: Play's line from the profile the next PLAY runs (effective_console: the saved
            one, or the F1 menu's when the launcher's has not changed since the last PLAY), Settings' note from the
            Profile control as it is now (so it follows a switch between S and X before Save; the control's own
            "F1 menu: Series X" note says when the menu holds another)."""
            limit, phys = self.memory
            menu = self.menu_shown if getattr(self, "menu_shown", None) is not None else read_menu_settings(REPO)
            runs_x = effective_console(self.settings, menu) == "series-x"
            line = getattr(self, "memory_line", None)
            if line is not None:
                text = memory_note(runs_x, limit, phys, short=True)
                line.configure(text=text or "")
                if text:
                    line.grid()
                else:
                    line.grid_remove()
            line = getattr(self, "fg_memory_play", None)
            if line is not None:
                text = fg_memory_note(self.settings.get("frame_gen", 0), self.card_vram(saved=True),
                                      saved_fg_mode(self.settings))
                line.configure(text=text or "")
                if text:
                    line.grid()
                else:
                    line.grid_remove()
            note = getattr(self, "profile_memory", None)
            if note is not None and "profile" in self.vars:
                text = memory_note(self.vars["profile"].get() == "x", limit, phys)
                note.configure(text=text or "")
                if text:
                    note.grid()
                else:
                    note.grid_remove()

        def refresh_hint(self):
            self.refresh_options()
            self.refresh_memory()
            if self.process is not None:
                self.hint_var.set("")
            elif not game_exe_present(self.settings["game_dir"]):
                self.hint_var.set("")
            else:
                self.hint_var.set(self.settings["game_dir"])
            box = getattr(self, "folder_box", None)
            if box is not None:
                if self.process is None and not game_exe_present(self.settings["game_dir"]):
                    box.grid()
                else:
                    box.grid_remove()
                    self.folder_error.set("")
                    self.folder_error_label.grid_remove()

        def choose_game_folder(self):
            """The Play page's Choose game folder (and PLAY without one): the folder picker; a folder with the
            executable is saved at once, as Settings' Game folder; another one says so in the box and changes nothing.
            True when a folder with the executable is set."""
            start = self.settings.get("game_dir") or os.path.expanduser("~")
            chosen = filedialog.askdirectory(title=t("Where is your game?"), initialdir=start, mustexist=True)
            if not chosen:
                return False
            folder = os.path.normpath(chosen)
            if not game_exe_present(folder):
                self.folder_error.set(t("{exe} is not in this folder", exe=EXPECTED_EXE) + ": " + folder)
                self.folder_error_label.grid()
                return False
            if "game_dir" in self.vars:
                self.vars["game_dir"].set(folder)
            self.settings["game_dir"] = folder
            try:
                save_settings(self.settings)
            except OSError as exc:
                self.folder_error.set(t("Could not save: {error}", error=exc))
                self.folder_error_label.grid()
                return False
            self.refresh_hint()
            return True

        def append(self, text):
            self.log.configure(state="normal")
            self.log.insert("end", text)
            self.log.see("end")
            self.log.configure(state="disabled")

        def set_state(self, state):
            self.state = state
            self.status_var.set(t(state))

        def play_diagnostic(self):
            if self.process is not None:
                return
            if messagebox.askokcancel(t("Run in diagnostic mode"), t(
                    "This starts the game with a log file and crash tracing (DRED), a little slower. When the game "
                    "closes or stops, the logs folder opens: send the newest file with your report.")):
                self.play(diagnostic=True)

        def play(self, diagnostic=False, checked=False):
            if self.process is not None:
                return
            if getattr(self, "full_check_cancel", None) is not None:   # the full file check reads the game's files
                messagebox.showinfo(t("Play"), t("The game files are being checked: wait until the check ends, or "
                                                 "cancel it in Tools."))
                return
            if not checked:   # the build tools first (with_build_tools), then this start
                self.open_play_log(diagnostic)
                self.with_build_tools(lambda: self.play(diagnostic, checked=True))
                return
            self.collect_settings()
            # A change made in Settings without Save goes into the F1 menu's file before the script reads it.
            self.render_menu_settings()
            if not game_exe_present(self.settings["game_dir"]) and not self.choose_game_folder():
                self.play_log_failed("no game folder holding " + EXPECTED_EXE + " was chosen")
                return
            if not self.game_files_ok():
                return
            card = self.card_now()
            settings, extra = for_card(dict(self.settings), card), None
            if diagnostic:
                settings["log"] = True
                extra = {"LEONIDA_D3D12_DRED": "1"}
            # -Chosen compares the player's own switches with the last PLAY's (both before the card's filter, as
            # last_switches keeps them): the card's output (for_card, -CardMask) is not a change of theirs.
            own = dict(self.settings, log=True) if diagnostic else dict(self.settings)
            try:
                command = play_command(settings, extra=extra, mask=card_mask(card),
                                       chosen=chosen_switches(switch_args(own), self.settings["last_switches"]))
            except ValueError as exc:
                self.play_log_failed(str(exc))
                messagebox.showwarning(t("Play"), str(exc))
                return
            if self.play_log is not None:
                self.play_log.note("Command: " + " ".join(f'"{c}"' if " " in c else c for c in command))
            snapshot = launch_snapshot(dict(self.settings))   # the player's switches at this start, recorded once it runs
            # The files the card needs and lacks are always fetched first (no switch: needed_files is empty once
            # they are there); fetch_chain names the step in the Output panel.
            fetches = needed_files(card, settings=settings)
            if fetches:
                # The files the card needs first, one after another in the Output panel, then the game, whatever the
                # fetches did: without the files the script starts without DLSS or FSR 3 (fetch_chain).
                self.fetch_chain(fetches, lambda: self.start_game(command, card, diagnostic, snapshot, clear=False))
                return
            self.start_game(command, card, diagnostic, snapshot)

        def game_files_ok(self):
            """PLAY's check of the game folder against the manifest's sizes (check_game_files, LAUNCHER-FILE-CHECK):
            its line goes into the play log; a folder that differs is refused with a dialog and the same text in the
            Output panel, every file named in the play log. True when the start may go on."""
            message = play_file_gate(self.settings, self.play_log)
            if not message:
                return True
            self.play_log_failed(FILE_CHECK_REASON)
            self.append(message + "\n")
            messagebox.showerror(t("Play"), message)
            return False

        def open_play_log(self, diagnostic):
            """The launcher's log of this PLAY (LaunchLog), opened before anything else is checked; a log a start
            before left open (a fetch stopped before the game) is closed first."""
            if self.play_log is not None:
                self.play_log.fail("a new start began before this one ended")
            self.collect_settings()
            extra = {"LEONIDA_D3D12_DRED": "1"} if diagnostic else None
            settings = dict(self.settings, log=True) if diagnostic else dict(self.settings)
            try:
                lines = launch_log_header(settings, extra=extra)
            except Exception as exc:   # git or the settings must not stop PLAY: the log says what it could not read
                lines = ["Mandy launcher play log", f"(header not read: {type(exc).__name__})"]
            if diagnostic:
                lines.append("Run in diagnostic mode")
            self.play_log = LaunchLog.start(logs_dir(), lines)

        def play_log_failed(self, reason):
            """The start ended before the game ran: the reason goes into the launcher's log, which is closed."""
            if self.play_log is not None:
                self.play_log.fail(reason)
                self.play_log = None

        def offer_shortcut(self):
            """From source, once: "Add a Mandy shortcut to your desktop?" (never made without asking)."""
            try:
                exists = os.path.lexists(desktop_shortcut())
            except OSError:
                return
            if not shortcut_offer_due(self.settings, exists):
                return
            yes, _remember = self.ask_remember(t("Add a Mandy shortcut to your desktop?"),
                                               t("It starts this launcher (Launcher.bat) with Mandy's icon. Tools > "
                                                 "Create desktop shortcut adds it later."),
                                               t("Add"), t("No thanks"), offer_remember=False)
            self.remember_answer("shortcut_offered", True)
            if yes:
                self.create_shortcut()

        def create_shortcut(self):
            """Tools > Create desktop shortcut, and the offer's Add."""
            try:
                lnk = make_desktop_shortcut()
            except FileExistsError:
                messagebox.showinfo("Mandy", t("A Mandy shortcut is already on the desktop: it is left as it is."))
                return
            except OSError as exc:
                messagebox.showwarning("Mandy", t("The shortcut could not be made: {error}", error=exc))
                return
            self.status_var.set(t("Shortcut added: {path}", path=lnk))

        def check_deps(self):
            """Git, Rust and the C++ Build Tools, probed off the window's thread (vswhere takes a moment): the
            Play page's banner (show_deps) names what is missing. Windows only: the installs are winget's."""
            if not WINDOWS:
                return

            def work():
                try:
                    found = deps.missing()
                except Exception:   # a broken probe must not take the launcher down: no banner
                    found = []
                self.lines.put(("deps", None, found))
            threading.Thread(target=work, daemon=True).start()

        def show_deps(self, names):
            self.deps_missing = list(names)
            text = deps_banner(self.deps_missing)
            if text is None:
                self.deps_banner.grid_remove()
                return
            self.deps_text.set(text)
            self.deps_banner.grid(row=0, column=0, columnspan=2, sticky="ew", padx=self.px(20),
                                  pady=(self.px(8), 0))
            # The first time this session that something is missing, the install is offered at once (one question
            # before anything is downloaded or asks Windows for rights), not only when PLAY is pressed.
            if deps_prompt_due(self.deps_missing, self.deps_prompted, self.process is not None):
                self.deps_prompted = True
                self.root.after(300, self.install_deps)

        def install_deps(self):
            """The banner's Install: winget installs what is missing, in the Output panel; then the probes again."""
            names = list(self.deps_missing)
            if not names:
                return
            winget = find_winget()
            if not messagebox.askokcancel(t("Install"), deps_install_note(names, winget) + "\n\n" + t("Continue?")):
                return
            self.show("Play")
            self.run(deps_install_command(names, winget), "deps", t("the install"), "Starting")

        def missing_now(self):
            """Git, Rust and the C++ Build Tools missing on this PC now (Windows; [] elsewhere or on a broken probe),
            with cargo's folder on PATH first, as the start scripts get it."""
            if not WINDOWS:
                return []
            add_cargo_to_path()
            try:
                return deps.missing()
            except Exception:
                return []

        def locked(self, missing):
            """PLAY or Update Mandy cannot run: the banner names what is missing, the Output panel and the status say
            why, and the install is offered (one question first)."""
            self.show_deps(missing)
            self.play_log_failed(DEPS_REASON + " (missing: " + ", ".join(missing) + ")")
            self.append(t(DEPS_REASON) + "\n")
            self.status_var.set(t(DEPS_REASON))
            self.install_deps()

        def with_build_tools(self, then):
            """Git, Rust and the C++ Build Tools are required (play_gate): with them `then`; with only Git missing
            and a runtime built, `then` too, saying Update Mandy waits for Git; otherwise PLAY is locked and the
            install offered. A failed install leaves it locked until it succeeds."""
            missing = self.missing_now()
            if play_gate(missing, runtime_built(REPO)) == "locked":
                self.locked(missing)
                return
            if missing:
                self.append(t(GIT_ONLY_NOTE) + "\n")
            then()

        def install_build_tools(self, winget=None):
            """Tools > Install build tools: the installer's winget packages, in the Output panel."""
            winget = winget or find_winget()   # None: the official installers (deps_install_command)
            self.show("Play")
            self.run(build_tools_command(winget), "tool", t("the build tools' install"), "Starting")

        def remember_answer(self, key, value):
            self.settings[key] = value
            try:
                save_settings(self.settings)
            except OSError:
                pass

        def ask_remember(self, text, detail, yes_label, no_label, offer_remember=True):
            """A question with Yes/No buttons named `yes_label`/`no_label` and "Remember my choice": (yes, remember)."""
            px = self.px
            win = tk.Toplevel(self.root)
            win.configure(bg=BG)   # the whole body on the launcher's background: no light window behind the labels
            win.resizable(False, False)
            dark_window(win)
            win.title("Mandy")
            if self.root.winfo_viewable():
                win.transient(self.root)
            body = tk.Frame(win, bg=BG, padx=px(24), pady=px(20))
            body.pack(fill="both", expand=True)
            tk.Label(body, text=text, bg=BG, fg=TEXT, font=("Segoe UI Semibold", 12), wraplength=px(460),
                     justify="left").pack(anchor="w")
            tk.Label(body, text=detail, bg=BG, fg=MUTED, font=("Segoe UI", 10), wraplength=px(460),
                     justify="left").pack(anchor="w", pady=(px(8), 0))
            remember = tk.BooleanVar(value=False)
            if offer_remember:
                tk.Checkbutton(body, text=t("Remember my choice"), variable=remember, bg=BG, fg=MUTED,
                               activebackground=BG, activeforeground=TEXT, selectcolor=FIELD,
                               font=("Segoe UI", 10), highlightthickness=0, bd=0, cursor="hand2").pack(
                    anchor="w", pady=(px(12), 0))
            answer = {"yes": False}
            row = tk.Frame(body, bg=BG)
            row.pack(anchor="e", pady=(px(20), 0))

            def choose(yes):
                answer["yes"] = yes
                win.destroy()
            PrimaryButton(row, yes_label, lambda: choose(True), self.k).pack(side="left")
            QuietButton(row, no_label, lambda: choose(False), self.k).pack(side="left", padx=(px(8), 0))
            win.bind("<Return>", lambda _e: choose(True))
            win.bind("<Escape>", lambda _e: choose(False))
            win.protocol("WM_DELETE_WINDOW", lambda: choose(False))
            win.focus_force()
            try:
                win.grab_set()
            except tk.TclError:
                pass
            self.root.wait_window(win)
            return answer["yes"], remember.get()

        def start_game(self, command, card, diagnostic, snapshot, clear=True):
            self.run(command, "game", t("the game"), "Starting", clear=clear)
            # The options this start passed, for the next one to tell a changed option from one passed again; only
            # once it started, so a start that failed leaves a change to count as one the next time.
            if self.process is not None:
                self.diagnostic = diagnostic
                # The options of a normal PLAY: a diagnostic start's -Log must not count as chosen at the next one.
                self.settings["last_switches"] = snapshot
                try:
                    save_settings(self.settings)
                except OSError:
                    pass
                # Nothing counts as changed now: the F1 menu's values stand again for the next PLAY (launch_values).
                self.apply_rules()

        def fetch_chain(self, names, then):
            """PLAY's fetches of the files the card needs (needed_files), one after another in the Output panel, then
            `then` (the game), once, whether they worked or not; Stop during a fetch ends the chain, game included."""
            self.chain = {"names": list(names), "then": then, "failed": [], "first": True}
            self.next_fetch()

        def next_fetch(self):
            chain = getattr(self, "chain", None)
            if chain is None:
                return
            if chain["names"]:
                name = chain["names"].pop(0)
                try:
                    command = tool_command(name)
                except ValueError:
                    chain["failed"].append(name)
                    self.next_fetch()
                    return
                what = {"get_dlss": t("NVIDIA's DLSS files"), "get_fidelityfx": t("AMD's FidelityFX files")}.get(name, name)
                self.run(command, "fetch", what, "Fetching the files your card needs", clear=chain["first"])
                chain["first"] = False
                if self.process is None:   # it could not start
                    chain["failed"].append(name)
                    self.next_fetch()
                else:
                    self.fetching = name
                return
            self.chain = None
            if chain["failed"]:
                self.append("\n" + t("Not every file could be downloaded: the game starts without them (Tools can "
                                      "fetch them later).") + "\n")
            chain["then"]()

        def run(self, command, kind, what, state, clear=True):
            if self.process is not None or getattr(self, "full_check_cancel", None) is not None:
                messagebox.showinfo("Mandy", t("Something is already running. Stop it first."))
                return
            if clear:
                self.log.configure(state="normal")
                self.log.delete("1.0", "end")
                self.log.configure(state="disabled")
            self.append("> " + " ".join(f'"{c}"' if " " in c else c for c in command) + "\n")
            # Update Mandy: HEAD and the launcher's files noted first, so finished sees a launcher change even when
            # the update's own line (LAUNCHER_UPDATED) never arrives.
            self.update_before = None
            self.launcher_updated = False
            if kind == "update":
                try:
                    self.update_before = launcher_fingerprint(REPO)
                except Exception:   # a broken git must not stop the update: the printed line still counts
                    self.update_before = None
            log = self.play_log if kind in ("game", "fetch") else None
            try:
                self.process = spawn(command, REPO)
            except OSError as exc:
                self.append(t("Could not start: {error}", error=exc) + "\n")
                self.set_state("Could not start")
                if kind == "game":
                    self.play_log_failed(f"could not start the script: {exc}")
                elif log is not None:
                    log.note(f"{what}: could not start: {exc}")
                return
            if kind == "game":   # the log is the reader thread's from here: it writes the exit code and closes it
                self.play_log = None
            self.kind, self.what = kind, what
            self.started = time.monotonic()
            self.diagnostic = False
            self.set_state(state)
            self.button_hover = False
            self.draw_button()
            self.hint_var.set("")
            process = self.process
            threading.Thread(target=self.read_output, args=(process, log, kind, what), daemon=True).start()

        def read_output(self, process, log=None, kind="", what=""):
            """The run's output into the window's queue, and into PLAY's launcher log (`log`) when it is a fetch or
            the game: then the game's exit code ends the log."""
            for raw in iter(process.stdout.readline, b""):
                text = raw.decode("utf-8", errors="replace")
                if log is not None:
                    log.output(text)
                self.lines.put(("line", process, text))
            code = process.wait()
            if log is not None:
                if kind == "game":
                    log.exited(code)
                else:
                    log.note(f"{what}: exit code {code}")
            self.lines.put(("exit", process, code))

        def pump(self):
            # At most OUTPUT_BATCH items a turn, each run of lines in one insert (take_output, whose design and names
            # are those of #3192 by 1mshy, the same fix on main's launcher): a run that floods the pipe (the runtime's
            # stderr with -Log off, issue #3175) no longer holds the window. take_output keeps info and rail items in
            # their place like exit and update.
            for kind, process, value in take_output(self.lines):
                if kind == "update":
                    self.show_update(value)
                    continue
                if kind == "info":
                    self.show_info(value)
                    continue
                if kind == "report":
                    self.show_report(value)
                    continue
                if kind == "deps":
                    self.show_deps(value)
                    continue
                if kind == "fullcheck":
                    self.full_check_update(*value)
                    continue
                if kind == "news":
                    self.apply_news(*value)
                    continue
                if kind in ("rail", "rail_version"):
                    # read_rail: (version, card); read_rail_version: the version alone, the card kept.
                    version, card = value if kind == "rail" else (value, getattr(self, "rail_card", ""))
                    self.rail_card = card
                    self.rail_seen = rail_text(version, card)
                    self.rail_info.set(self.rail_seen)
                    continue
                if process is not self.process:
                    continue
                if kind == "lines":
                    if self.kind == "update":
                        kept = [line for line in value if line.strip() != LAUNCHER_UPDATED]
                        if len(kept) != len(value):
                            self.launcher_updated = True
                        value = kept
                    self.append("".join(value))
                    if self.kind == "game":
                        state = self.state
                        for line in value:
                            state = state_for_line(state, line)
                        if state != self.state:
                            self.set_state(state)
                else:
                    self.finished(value)
            self.root.after(100 if self.lines.empty() else OUTPUT_RESUME_MS, self.pump)

        def finished(self, code):
            quick = time.monotonic() - self.started < 30
            if code == 0 and self.kind == "game" and quick:
                text = t("The game closed right after starting. Run in diagnostic mode, then send the newest log "
                         "and Copy my info with your report.")
            elif code == 0:
                text = t("The game closed.") if self.kind == "game" else t("Done.")
            else:
                text = t("Stopped with an error (code {code}).", code=code)
            self.append("\n" + text + "\n")
            self.state = "Ready"
            self.status_var.set(text)
            restart_ask = self.after_update(code) == "ask" if self.kind == "update" else False
            if self.kind == "beta_clone":
                self.finish_beta_clone(code)
            if self.kind == "d3d12":
                self.finish_d3d12(code)
            if self.kind == "deps":
                # A new git or cargo is found without starting again: PATH as Windows now has it, then the probes.
                deps.refresh_path()
                add_cargo_to_path()
                self.check_deps()
            if self.diagnostic:
                self.append(t("Diagnostic run over: the logs folder is {folder}", folder=logs_dir()) + "\n")
                self.open(logs_dir())
            kind = self.kind
            self.process = None
            self.diagnostic = False
            self.button_hover = False
            self.draw_button()
            self.refresh_hint()
            self.render_menu_settings()
            if getattr(self, "restart_pending", False):
                self.root.after(1500, self.restart_launcher)
            elif restart_ask:
                self.root.after(0, self.ask_restart)
            chain = getattr(self, "chain", None)
            if kind == "fetch" and chain is not None:
                if code != 0:
                    chain["failed"].append(getattr(self, "fetching", ""))
                self.apply_rules()   # the FSR 3 note follows what is there now
                self.root.after(0, self.next_fetch)

        def after_update(self, code):
            """The end of Update Mandy: the check and the rail's commit read again, then whether the launcher starts
            again ("restart": restart_pending set), asks first ("ask") or stays (""). The printed line, or HEAD and
            the launcher's files compared with what run() noted: the installed app's update child may print nothing
            the window reads, and a failed build after git moved the copy still leaves this window on old code over
            new files."""
            self.check_updates(fetch=False)
            self.read_rail_version()   # the corner's commit: the one the update moved the copy to
            updated = getattr(self, "launcher_updated", False)
            try:
                updated = launcher_changed(REPO, getattr(self, "update_before", None)) or updated
            except Exception:   # a broken git must not take the launcher down: the printed line still counts
                pass
            self.launcher_updated = False
            before = getattr(self, "update_before", None) or {}
            self.update_before = None
            try:   # What's new: noted now, so a restart below finds the banner to show (news_after)
                self.note_news(before.get("head", ""))
            except Exception:
                pass
            if not updated:
                return ""
            need = needed_bootstrap(os.path.join(REPO, "tools", "leonida_launcher.py"))
            if FROZEN and need > host_bootstrap():
                self.append(t("Mandy Setup {version} or newer is needed for this update: download it from {url}",
                              version=need, url=releases_url(self.settings)) + "\n")
                return ""
            action = update_restart(True, code, game_running=False)
            if action == "restart":
                self.append(t("Launcher updated: restarting…") + "\n")
                self.restart_pending = True
            return action

        def restart_launcher(self):
            """Starts this launcher again (after an update changed its files) and closes this window: Python with this
            file from source, Mandy.exe in the installed app, which then hands over to the repository's new launcher.
            Never under a running game: then once it closes (finished)."""
            if self.process is not None:
                return
            self.restart_pending = False
            try:
                subprocess.Popen(launcher_command(), cwd=REPO, close_fds=True)
            except OSError as exc:
                self.append(t("Could not restart the launcher: {error}. Close it and start it again.",
                              error=exc) + "\n")
                return
            self.root.destroy()

        def ask_restart(self):
            """The update changed the launcher's files, then stopped with an error (a failed runtime build): the
            output stays on screen, and the player chooses when this window, still on the old code, starts again."""
            if self.process is not None:
                return
            if messagebox.askyesno("Mandy", t("The update changed the launcher, then stopped with an error (see the "
                                              "output). Restart the launcher now, on its new version?")):
                self.append(t("Launcher updated: restarting…") + "\n")
                self.restart_launcher()
            else:
                self.append(t("The launcher's files are new: close it and start it again to use them.") + "\n")

        # ---- the Direct3D 12 runtime (Settings): applied at once, for this copy only
        def d3d12_facts(self):
            """What the row shows: the pinned versions, the menu, the choice on disk and the status line."""
            try:
                with open(os.path.join(REPO, *D3D12_SCRIPT), encoding="utf-8", errors="replace") as f:
                    entries = agility_entries(f.read())
            except OSError:
                entries = []
            versions = [e["version"] for e in entries]
            build = windows_build_number()
            folder_version = file_version(os.path.join(d3d12_folder(REPO), "D3D12Core.dll"))
            system = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "D3D12Core.dll")
            status = d3d12_status(folder_version, d3d12_from_log(newest_play_log(logs_dir())),
                                  file_version(system) if not folder_version else "", build)
            on_disk = d3d12_on_disk(folder_version, versions) if folder_version else (
                D3D12_WINDOWS if build >= WINDOWS_11_BUILD else d3d12_saved(self.settings, CHANNEL) or
                d3d12_default(build, entries))
            return {"versions": versions, "build": build,
                    "choices": d3d12_choices(build, entries, developer_mode()), "current": on_disk, "status": status}

        def d3d12_label(self, value):
            return next((c["label"] for c in self.d3d12_choices if c["value"] == value), value)

        def build_d3d12_row(self, card):
            px = self.px
            facts = self.d3d12_facts()
            if not WINDOWS or not facts["choices"]:
                return
            self.d3d12_choices = facts["choices"]
            self.d3d12_var = tk.StringVar(value=self.d3d12_label(facts["current"]))
            self.d3d12_current = facts["current"]

            def make(parent):
                box = ttk.Combobox(parent, textvariable=self.d3d12_var, state="readonly", width=30,
                                   values=[c["label"] for c in facts["choices"]])
                box.bind("<<ComboboxSelected>>", lambda _e: self.pick_d3d12())
                return box
            self.d3d12_box = self.option(card, t("Direct3D 12 runtime"), t("For this copy (main or beta)"), make,
                                         tip=t("Which Direct3D 12 runtime leonida.exe uses: Windows' own, or "
                                               "Microsoft's Agility SDK downloaded beside it from nuget.org (checked "
                                               "against its SHA-256 and Microsoft's signature)."))
            self.d3d12_status = tk.StringVar(value=facts["status"])
            tk.Label(card, textvariable=self.d3d12_status, bg=PANEL, fg=MUTED, anchor="w", justify="left",
                     font=("Segoe UI", 8), wraplength=px(700), padx=0).grid(row=card.next_row, column=0,
                                                                          columnspan=2, sticky="w", padx=px(16))
            card.next_row += 1
            self.d3d12_hint = tk.StringVar(value=t("Agility SDK versions appear here once they pass an in-game run; "
                                                   "go back to Windows if anything goes wrong."))
            tk.Label(card, textvariable=self.d3d12_hint, bg=PANEL, fg=FAINT, anchor="w", justify="left",
                     font=("Segoe UI", 8), wraplength=px(700), padx=0).grid(row=card.next_row, column=0,
                                                                          columnspan=2, sticky="w", padx=px(16),
                                                                          pady=(0, px(6)))
            card.next_row += 1

        def refresh_d3d12(self):
            if getattr(self, "d3d12_var", None) is None:
                return
            facts = self.d3d12_facts()
            self.d3d12_choices = facts["choices"]
            self.d3d12_current = facts["current"]
            self.d3d12_var.set(self.d3d12_label(facts["current"]))
            self.d3d12_status.set(facts["status"])

        def pick_d3d12(self):
            """A choice in the menu: Windows' own removes the copy's D3D12 folder; a version runs get-d3d12.ps1 (output
            in the Play page's box). A failed download keeps the previous runtime (the script replaces the file only
            once both hashes and the signature are checked). A preview needs Windows Developer Mode, which the
            launcher only reads; an experimental or preview version is picked after its warning."""
            picked = next((c for c in self.d3d12_choices if c["label"] == self.d3d12_var.get()), None)
            if picked is None:
                return
            choice = picked["value"]
            previous = self.d3d12_current
            folder = d3d12_folder(REPO)
            action, version = d3d12_action(choice)
            if not picked["enabled"]:
                messagebox.showinfo(t("Direct3D 12 runtime"), t("This preview needs Windows Developer Mode (Settings "
                                                                "\u2192 System \u2192 For developers)."))
                self.refresh_d3d12()
                return
            warning = d3d12_warning(picked["kind"])
            if warning and choice != previous and not messagebox.askokcancel(t("Direct3D 12 runtime"), warning):
                self.refresh_d3d12()
                return
            self.d3d12_hint.set(warning or t("Agility SDK versions appear here once they pass an in-game run; go "
                                             "back to Windows if anything goes wrong."))
            if self.process is not None:
                messagebox.showinfo("Mandy", t("Something is already running. Stop it first."))
                self.refresh_d3d12()
                return
            if action == "remove":
                try:
                    if os.path.isdir(folder) and os.path.basename(folder) == "D3D12":
                        shutil.rmtree(folder)
                except OSError as exc:
                    messagebox.showerror("Mandy", t("Could not remove {path}: {error}", path=folder, error=exc))
                    self.refresh_d3d12()
                    return
                self.save_d3d12(choice)
                self.refresh_d3d12()
                return
            if choice == previous and os.path.isfile(os.path.join(folder, "D3D12Core.dll")):
                return
            self.d3d12_previous, self.d3d12_wanted = previous, choice
            self.show("Play")
            self.run(d3d12_command(REPO, version), "d3d12", t("the Direct3D 12 runtime download"), "Updating")
            if self.process is None:   # it could not start
                self.refresh_d3d12()

        def save_d3d12(self, choice):
            saved = load_settings()
            saved[D3D12_KEY] = self.settings[D3D12_KEY] = d3d12_store(saved, CHANNEL, choice)
            try:
                save_settings(saved)
            except OSError as exc:
                self.append(t("Could not save: {error}", error=exc) + "\n")

        def finish_d3d12(self, code):
            wanted = getattr(self, "d3d12_wanted", "")
            if code == 0:
                self.save_d3d12(wanted)
            else:
                previous = self.d3d12_label(getattr(self, "d3d12_previous", ""))
                self.append(t("The Direct3D 12 runtime could not be downloaded (see above): you keep {previous}.",
                              previous=previous or t("the previous one")) + "\n")
            self.refresh_d3d12()

        # ---- What's new (CHANGELOG.md): the page, the rail's badge and the banner after Update Mandy
        def news_compute(self, before_head=""):
            """The record and the page from the copy as it is now (git and the file; no network). `before_head`: the
            commit Update Mandy started from, when the launcher had none noted (its first start was this one)."""
            saved = news_state(load_settings(), CHANNEL)
            if before_head and not saved["head"]:
                saved["head"] = before_head
            changelog = read_changelog(REPO)
            older = lambda commit: changelog_at(REPO, commit)   # noqa: E731
            state = news_after(saved, repo_head(REPO), changelog, older)
            return state, news_page(state, changelog, older), saved

        def read_news(self):
            """At the start, off the window's thread: the copy may have moved since the last start (an update that
            restarted the launcher, a git pull of the player's own)."""
            def work():
                try:
                    state, page, saved = self.news_compute()
                except Exception:
                    return
                self.lines.put(("news", None, (state, page, saved)))
            threading.Thread(target=work, daemon=True).start()

        def note_news(self, before_head=""):
            """The end of Update Mandy, on the window's thread so the record is saved before a restart."""
            self.apply_news(*self.news_compute(before_head))

        def apply_news(self, state, page, saved=None):
            if state != saved:
                self.write_news(state)
            self.news = {"state": state, "page": page}
            self.render_news()
            if state["toast"] and state["unseen"] and not getattr(self, "restart_pending", False):
                self.show_news_toast()

        def write_news(self, state):
            """The record into the saved settings (this key only, as write_channel: an unsaved edit on the Settings page
            stays unsaved) and into the window's own."""
            saved = load_settings()
            value = news_store(saved, CHANNEL, state)
            saved[WHATS_NEW_KEY] = self.settings[WHATS_NEW_KEY] = value
            try:
                save_settings(saved)
            except OSError:
                pass

        def news_opened(self):
            """The page was shown: the badge and the banner go."""
            self.hide_news_toast()
            news = self.news
            if not news or not (news["state"]["unseen"] or news["state"]["toast"]):
                return
            news["state"] = dict(news["state"], unseen=0, toast=False)
            self.write_news(news["state"])
            self.render_news_badge()

        def build_news(self):
            px = self.px
            page = self.pages["News"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = ttk.Frame(page, padding=(px(28), px(22)))
            inner.grid(row=0, column=0, sticky="nsew")
            inner.columnconfigure(0, weight=1)
            inner.rowconfigure(3, weight=1)
            self.news_title = tk.StringVar(value=t("What's new"))
            ttk.Label(inner, textvariable=self.news_title, font=("Segoe UI Semibold", 20)).grid(row=0, column=0,
                                                                                               sticky="w")
            self.news_lead = tk.StringVar(value="")
            ttk.Label(inner, textvariable=self.news_lead, style="Muted.TLabel", wraplength=px(760),
                      justify="left").grid(row=1, column=0, sticky="w", pady=(px(2), px(12)))
            self.news_chips = tk.Frame(inner, bg=BG)
            self.news_chips.grid(row=2, column=0, sticky="w", pady=(0, px(12)))
            box = tk.Frame(inner, bg=BG)
            box.grid(row=3, column=0, sticky="nsew")
            box.columnconfigure(0, weight=1)
            box.rowconfigure(0, weight=1)
            text = tk.Text(box, bg=PANEL, fg=TEXT, relief="flat", wrap="word", font=("Segoe UI", 10),
                           highlightthickness=1, highlightbackground=LINE, padx=px(18), pady=px(14), cursor="arrow",
                           spacing1=px(2), spacing3=px(2), height=8, state="disabled", takefocus=0)
            scroll = ttk.Scrollbar(box, orient="vertical", command=text.yview)
            text.configure(yscrollcommand=scroll.set)
            text.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            indent, sub = px(18), px(36)
            text.tag_configure("day", font=("Segoe UI Semibold", 12), foreground=TEXT, spacing1=px(10),
                               spacing3=px(4))
            text.tag_configure("cat", font=("Segoe UI Semibold", 9), foreground=blend(VIOLET, "#ffffff", 0.35),
                               spacing1=px(8))
            text.tag_configure("known", font=("Segoe UI Semibold", 9), foreground=WARN, spacing1=px(8))
            text.tag_configure("entry", lmargin1=0, lmargin2=indent)
            text.tag_configure("sub", lmargin1=indent, lmargin2=sub, foreground=MUTED)
            text.tag_configure("dot", foreground=PINK)
            text.tag_configure("warn_dot", foreground=WARN)
            text.tag_configure("refs", foreground=FAINT, font=("Segoe UI", 9))
            text.tag_configure("note", foreground=MUTED)
            self.news_text = text
            foot = tk.Frame(inner, bg=BG)
            foot.grid(row=4, column=0, sticky="ew", pady=(px(10), 0))
            self.news_more = tk.Label(foot, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9), cursor="hand2")
            self.news_more.pack(side="left")
            self.news_more.bind("<Button-1>", lambda _e: self.toggle_news_all())
            self.news_more.bind("<Enter>", lambda _e: self.news_more.configure(fg=TEXT))
            self.news_more.bind("<Leave>", lambda _e: self.news_more.configure(fg=MUTED))
            self.news_beta = None
            if CHANNEL == BETA_BRANCH:
                # The beta copy reads its own CHANGELOG.md; what beta adds over main is in BETA.md.
                self.news_beta = tk.Label(foot, text=t("Beta copy: the changes under test are listed in BETA.md ›"),
                                          bg=BG, fg=BETA_TEXT, font=("Segoe UI", 9), cursor="hand2")
                self.news_beta.pack(side="right")
                self.news_beta.bind("<Button-1>", lambda _e: self.open_file(os.path.join(REPO, BETA_FILE)))

        def open_file(self, path):
            try:
                if WINDOWS:
                    os.startfile(path)  # noqa: S606 (a file of the player's copy they asked to read)
                else:
                    subprocess.Popen(["xdg-open", path])
            except OSError as exc:
                messagebox.showerror("Mandy", t("Could not open {path}: {error}", path=path, error=exc))

        def toggle_news_all(self):
            self.news_all = not self.news_all
            self.news_filter = ""
            self.render_news()

        def pick_news_filter(self, name):
            self.news_filter = name
            self.render_news()

        def render_news_badge(self):
            badge = getattr(self, "news_badge", None)
            if badge is None:
                return
            news = self.news
            count = news["state"]["unseen"] if news and not news["page"]["missing"] else 0
            if count and self.current != "News":
                badge.configure(text=str(count) if count < 100 else "99+")
                badge.pack(side="right", padx=(0, self.px(12)))
            else:
                badge.pack_forget()

        def render_news(self):
            """The What's new page from self.news: the update's new entries (or the latest day), or the whole file."""
            if getattr(self, "news_text", None) is None:
                return
            self.render_news_badge()
            news = self.news
            text = self.news_text
            for child in self.news_chips.winfo_children():
                child.destroy()
            text.configure(state="normal")
            text.delete("1.0", "end")
            if news is None:
                self.news_lead.set(t("Reading the changelog…"))
                self.news_more.configure(text="")
                text.configure(state="disabled")
                return
            page, state = news["page"], news["state"]
            if page["missing"]:
                self.news_title.set(t("What's new"))
                self.news_lead.set(t("This copy has no CHANGELOG.md yet: Update Mandy brings it."))
                self.news_more.configure(text="")
                text.configure(state="disabled")
                return
            if self.news_all:
                days = parse_changelog(read_changelog(REPO) or "")
                self.news_title.set(t("What's new"))
                self.news_lead.set(t("Every change, newest first."))
                self.news_more.configure(text=t("‹ Back to the latest changes"))
            else:
                days = page["days"]
                count = changelog_count(days)
                if page["first"]:
                    self.news_title.set(t("What's new"))
                    self.news_lead.set(t("The latest day of the changelog. After your next Update Mandy, this page "
                                         "shows what it brought."))
                else:
                    self.news_title.set(t("What's new since your last update"))
                    self.news_lead.set(t("You were on {old}, you're now on {new}: {n} change(s).",
                                         old=page["from"][:9], new=page["to"][:9], n=count))
                self.news_more.configure(text=t("Earlier changes ›"))
            categories = changelog_categories(days)
            if self.news_filter not in categories:
                self.news_filter = ""
            if len(categories) > 1:
                for name in [""] + categories:
                    chosen = name == self.news_filter
                    known = is_known_issues(name)
                    chip = tk.Label(self.news_chips, text=name or t("All"), font=("Segoe UI", 9), cursor="hand2",
                                    bg=VIOLET_DEEP if chosen else RAISED,
                                    fg=ON_ACCENT if chosen else (WARN if known else TEXT),
                                    padx=self.px(12), pady=self.px(3))
                    chip.pack(side="left", padx=(0, self.px(6)))
                    chip.bind("<Button-1>", lambda _e, n=name: self.pick_news_filter(n))
            shown = changelog_filter(days, self.news_filter)
            if not shown:
                text.insert("end", t("Nothing in the changelog yet."), ("note",))
            for d, day in enumerate(shown):
                text.insert("end", ("\n" if d else "") + day["day"] + "\n", ("day",))
                for category in day["categories"]:
                    known = is_known_issues(category["name"])
                    if category["name"]:
                        text.insert("end", category["name"] + "\n", ("known" if known else "cat",))
                    for entry in category["entries"]:
                        text.insert("end", "•  ", ("entry", "warn_dot" if known else "dot"),
                                    entry["text"], ("entry",))
                        if entry["refs"]:
                            text.insert("end", "   " + entry["refs"], ("entry", "refs"))
                        text.insert("end", "\n", ("entry",))
                        for sub in entry["subs"]:
                            text.insert("end", "–  " + sub["text"], ("sub",))
                            if sub["refs"]:
                                text.insert("end", "   " + sub["refs"], ("sub", "refs"))
                            text.insert("end", "\n", ("sub",))
            text.configure(state="disabled")
            text.yview_moveto(0)

        def show_news_toast(self):
            """The "Mandy updated" banner at the bottom of the window: See what's new, or Later (the badge stays)."""
            self.hide_news_toast()
            news = self.news
            if not news or getattr(self, "content", None) is None:
                return
            px = self.px
            count = news["state"]["unseen"]
            toast = tk.Frame(self.content, bg=PANEL2, highlightthickness=1, highlightbackground=VIOLET)
            title = (t("Mandy updated: 1 change") if count == 1 else
                     t("Mandy updated: {n} changes", n=count))
            tk.Label(toast, text=title, bg=PANEL2, fg=TEXT, font=("Segoe UI Semibold", 11),
                     anchor="w").pack(fill="x", padx=px(16), pady=(px(12), 0))
            line = news_toast_text(news["page"]["days"])
            if line:
                tk.Label(toast, text=line, bg=PANEL2, fg=MUTED, font=("Segoe UI", 9), anchor="w", justify="left",
                         wraplength=px(420)).pack(fill="x", padx=px(16), pady=(px(2), 0))
            buttons = tk.Frame(toast, bg=PANEL2)
            buttons.pack(fill="x", padx=px(16), pady=(px(10), px(12)))
            see = tk.Label(buttons, text=t("See what's new"), bg=VIOLET_DEEP, fg=ON_ACCENT, font=("Segoe UI", 9),
                           cursor="hand2", padx=px(14), pady=px(5))
            see.pack(side="left")
            see.bind("<Button-1>", lambda _e: self.show("News"))
            see.bind("<Enter>", lambda _e: see.configure(bg=VIOLET))
            see.bind("<Leave>", lambda _e: see.configure(bg=VIOLET_DEEP))
            later = tk.Label(buttons, text=t("Later"), bg=RAISED, fg=TEXT, font=("Segoe UI", 9), cursor="hand2",
                             padx=px(14), pady=px(5))
            later.pack(side="left", padx=(px(8), 0))
            later.bind("<Button-1>", lambda _e: self.news_later())
            toast.place(relx=0.5, rely=1.0, anchor="s", y=-px(18))
            toast.lift()
            self.news_toast = toast

        def hide_news_toast(self):
            toast = getattr(self, "news_toast", None)
            self.news_toast = None
            if toast is not None:
                try:
                    toast.destroy()
                except tk.TclError:
                    pass

        def news_later(self):
            """The banner goes for good; the badge stays until the page is opened."""
            self.hide_news_toast()
            if self.news and self.news["state"]["toast"]:
                self.news["state"] = dict(self.news["state"], toast=False)
                self.write_news(self.news["state"])

        # ---- what to send when asking for help
        def copy_info(self):
            self.collect_settings()
            settings = dict(self.settings)
            tk_version = str(tk.TkVersion)

            def work():
                try:
                    text = info_text(settings, leonida_version(), graphics_cards(),
                                     f"{platform.python_version()} ({platform.architecture()[0]})", tk_version,
                                     f"{platform.system()} {platform.release()} ({platform.version()})",
                                     (commit_limit_bytes(), physical_memory_bytes()),
                                     channel_lines(CHANNEL, head_branch(), beta_built_line(REPO)),
                                     file_check_info_lines(check_game_files(settings)) + full_check_info_lines())
                except Exception as exc:
                    text = f"Mandy launcher info\n(could not be read: {exc})\n"
                self.lines.put(("info", None, text))
            self.set_status_note(t("Reading the graphics card ..."))
            threading.Thread(target=work, daemon=True).start()

        def copy_report(self):
            self.collect_settings()
            settings = dict(self.settings)
            card = self.card_now()   # the Graphics card list is read here, on the window's thread

            def work():
                try:
                    text = bug_report_text(settings, card=card)
                except Exception as exc:   # a broken git or an unreadable log must not take the launcher down
                    text = "Leonida bug report info\n(could not be read: " + info.scrub_line(str(exc)) + ")\n"
                self.lines.put(("report", None, text))
            self.set_status_note(t("Reading the newest log ..."))
            threading.Thread(target=work, daemon=True).start()

        def show_report(self, text):
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status_var.set(t("Copied: paste it in Discord or in a GitHub issue"))
            messagebox.showinfo(t("Copy info for a bug report"),
                                t("Copied: paste it in Discord or in a GitHub issue") + "\n\n" + text)

        def set_status_note(self, text):
            self.status_var.set(text)

        def show_info(self, text):
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status_var.set(t(self.state))
            messagebox.showinfo(t("Copy my info"), t("Copied. Paste it with your report:") + "\n\n" + text)

        # ---- updates
        def check_updates(self, fetch=True, manual=False):
            if self.checking:
                return
            if not check_due(self.update_seen, manual):
                return   # the source is gone: no automatic retry; Check now still asks again
            self.checking = True
            self.render_updates()

            def work():
                try:
                    moved = migrate_origin(REPO, self.settings.get("repo_url") or "")
                    if moved:
                        self.lines.put(("lines", None, [t("Update source moved to git.leonida.now") + "\n"]))
                    status = update_status(REPO, fetch=fetch, branch=followed_branch(self.settings, CHANNEL))
                except Exception as exc:   # a broken git must not take the launcher down
                    status = {"kind": "error", "behind": 0, "detail": str(exc)[:300]}
                self.lines.put(("update", None, status))
            threading.Thread(target=work, daemon=True).start()

        def auto_check(self, focus=False):
            """An automatic update check when auto_check_due says it is time (the timer, or the window back to the
            front): off with the check_updates setting, never while a game or an update runs."""
            if auto_check_due(time.time(), self.last_check, self.update_seen, self.process is not None,
                              self.checking, bool(self.settings.get("check_updates", True)), focus=focus):
                self.check_updates(fetch=True)

        def auto_check_tick(self):
            try:
                self.auto_check()
            finally:
                self.root.after(AUTO_CHECK_TICK_MS, self.auto_check_tick)

        def open_repo_setting(self):
            """Settings, scrolled to Mandy repository (update source), its field focused."""
            self.show("Settings")
            field = getattr(self, "repo_field", None)
            canvas = getattr(self, "scroll_canvases", {}).get("Settings")
            if field is None or canvas is None:
                return

            def reach():
                try:
                    region = canvas.bbox("all")
                    total = (region[3] - region[1]) if region else 0
                    y = field.winfo_rooty() - canvas.winfo_rooty() + canvas.canvasy(0)
                    if total > 0:
                        canvas.yview_moveto(max(0.0, (y - self.px(80)) / total))
                    field.focus_set()
                    field.icursor("end")
                except tk.TclError:
                    pass
            self.root.after_idle(reach)

        def show_update(self, status):
            if status.get("kind") in ("gone", "busy", "offline", "error") and status.get("detail"):
                self.append("\n[update check] " + status["detail"] + "\n")   # the raw git output, for a bug report
            self.update_seen = status
            self.checking = False
            self.last_check = time.time()
            self.render_updates()
            self.read_rail_version()   # every check: the corner follows the copy (moved by an update, git, a branch)
            due, self.start_update = getattr(self, "start_update", None), None
            if due and self.process is None:   # after the first check, so two gits never run in the copy at once
                self.append(t("Moving this copy to {branch} (set in Settings while on beta).", branch=due) + "\n")
                self.root.after(0, self.update)

        def take_start_update(self):
            """A custom branch set on beta (beta_custom_plan) restarted the launcher on the main copy: its Update Mandy
            runs once the first update check is over. The saved request is cleared at once, used or not."""
            self.start_update = start_update_due(self.settings, CHANNEL)
            if not (self.settings.get("update_on_start") or ""):
                return
            self.settings["update_on_start"] = ""
            saved = load_settings()
            saved["update_on_start"] = ""
            try:
                save_settings(saved)
            except OSError as exc:
                self.append(t("Could not save: {error}", error=exc) + "\n")

        def switch_to_custom(self, plan):
            """beta_custom_plan's switch, after its question: the settings written (the branch menu's way), a line in
            the output, then the restart on the main copy, whose first update check is followed by Update Mandy."""
            branch = plan["changes"]["repo_branch"]
            self.write_channel(plan["changes"])
            self.append(t("Switching to the main copy to follow {branch}: the launcher restarts, then updates it.",
                          branch=branch) + "\n")
            self.restart_launcher()

        def offer_custom_switch(self, name) -> bool:
            """On beta with a custom branch in Settings: asks, then switches (True); False when nothing to switch or
            the player said no (then the output says how to get there later)."""
            plan = beta_custom_plan(CHANNEL, name)
            if plan is None:
                return False
            if self.process is not None:
                messagebox.showinfo("Mandy", t("Something is already running. Stop it first."))
                return True
            branch = plan["changes"]["repo_branch"]
            if not messagebox.askokcancel(t("Follow {branch}", branch=branch), custom_switch_text(branch)):
                self.append(t("The beta copy keeps following beta. Pick {branch} in the branch menu (bottom left) "
                              "to switch to it later.", branch=branch) + "\n")
                return True
            self.switch_to_custom(plan)
            return True

        def typed_custom_switch(self) -> bool:
            """On beta, a custom branch typed but not saved yet in Settings: the switch it stands for (True), not
            beta's own update."""
            field = getattr(self, "vars", {}).get("repo_branch")
            typed = field.get().strip() if field is not None else ""
            return typed != (self.settings.get("repo_branch") or "").strip() and self.offer_custom_switch(typed)

        def update(self):
            if self.typed_custom_switch():
                return
            missing = self.missing_now()
            if update_gate(missing) == "locked":   # every tool is required, Git first of all
                self.locked(missing)
                return
            if not os.path.exists(os.path.join(REPO, ".git")):
                self.update_zip()
                return
            missing = find_git() is None
            if missing:
                if not WINDOWS or find_winget() is None:
                    messagebox.showinfo(t("Update Mandy"), no_winget_text([deps.GIT]) if WINDOWS else t(
                        "Git is not installed: install it with your package manager, then press Update Mandy again."))
                    return
                if not messagebox.askokcancel(t("Update Mandy"), t(
                        "Updating Mandy needs Git, which is not installed. It is installed first with winget, then "
                        "the update runs (git pull, then a rebuild of the runtime if it changed).\n\nContinue?")):
                    return
            elif not messagebox.askokcancel(t("Update Mandy"), t(
                    "This runs git pull in the launcher's folder, then rebuilds the runtime if it changed (a few "
                    "minutes).\n\nContinue?")):
                return
            self.show("Play")
            self.run(update_command(install_git=missing), "update", t("the update"), "Updating")

        def update_zip(self):
            """Update on a zip copy: one question (Git's install included when it is missing), then --update makes
            the folder a clone (zip_to_clone)."""
            missing = find_git() is None
            if missing and not WINDOWS:
                messagebox.showinfo(t("Update Mandy"), t("Git is not installed: install it with your package manager, "
                                                         "then press Update Mandy again."))
                return
            text = t("This copy was downloaded as a zip, so it cannot update itself. Update Mandy makes this folder a "
                     "git copy of the repository: it downloads the repository, keeps a copy of every file that "
                     "differs in {folder}, puts the current version in their place, then rebuilds the runtime (a few "
                     "minutes). Your settings, saves and builds are not touched.",
                     folder=os.path.dirname(zip_backup_dir()))
            if missing:
                text += "\n\n" + t("Git is not installed: it is installed first, with winget (Windows may ask for "
                                    "permission).")
            if not messagebox.askokcancel(t("Update Mandy"), text + "\n\n" + t("Continue?")):
                return
            self.show("Play")
            self.run(update_command(install_git=missing), "update", t("the update"), "Updating")

        def stop(self):
            if self.process is None:
                return
            if messagebox.askyesno(t("Stop"), t("Stop {what}? Everything it started is ended.", what=self.what)):
                self.chain = None   # a fetch PLAY started: the game does not start after it either
                if self.kind == "fetch":
                    self.play_log_failed("stopped by the player during the downloads")
                stop_tree(self.process)
                self.append("\n" + t("Stopping ...") + "\n")

        def close(self):
            if self.process is not None:
                if not messagebox.askyesno("Mandy", t("{what} is still running. Stop it and close the launcher?",
                                                        what=self.what)):
                    return
                stop_tree(self.process)
            self.collect_settings()
            self.root.destroy()

        # ---- Settings
        def scrolled(self, page, name="Settings", hide_bar=False):
            """A frame in `page` that scrolls with the wheel when it is taller than the window. `name` is the page's
            key: one wheel handler serves every scrolled page and scrolls the one shown (a second page binding its own
            handler for the whole window used to replace the first, so Settings' wheel moved the hidden Controls).
            With `hide_bar`, the scroll bar shows only while the page is taller than the window (Controls fits)."""
            canvas = tk.Canvas(page, bg=BG, highlightthickness=0)
            bar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)

            def moved(first, last):
                bar.set(first, last)
                if hide_bar:
                    if float(first) <= 0.0 and float(last) >= 1.0:
                        bar.grid_remove()
                    else:
                        bar.grid()
            canvas.configure(yscrollcommand=moved)
            canvas.grid(row=0, column=0, sticky="nsew")
            bar.grid(row=0, column=1, sticky="ns")
            inner = tk.Frame(canvas, bg=BG)
            item = canvas.create_window(0, 0, window=inner, anchor="nw")
            inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
            canvas.bind("<Configure>", lambda e: canvas.itemconfigure(item, width=e.width))

            # The wheel scrolls the page wherever the pointer is on it (over a card too): bound for the whole
            # window, it acts only while this page is shown.
            canvases = self.__dict__.setdefault("scroll_canvases", {})
            canvases[name] = canvas

            def wheel(event):
                shown = canvases.get(self.current)
                if shown is None or shown.yview() == (0.0, 1.0):
                    return
                if isinstance(event.widget, tk.Misc) and event.widget.winfo_toplevel() is not self.root:
                    return   # another window's (Advanced mode scrolls its own list)
                if getattr(event, "num", 0) in (4, 5):
                    shown.yview_scroll(-1 if event.num == 4 else 1, "units")
                elif event.delta:
                    shown.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1), "units")
            for name in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.root.bind_all(name, wheel)
                # Tk's own Combobox binding steps a read-only list's value on the wheel: a player scrolling the page
                # over Frame limit would change it without seeing. Replaced, so the wheel only scrolls.
                self.root.bind_class("TCombobox", name, lambda _e: None)
            return inner

        def card(self, parent, row, column, title, note=None, wide=False):
            """A section of a page, as in the mockup: a panel with a title and a short line, its options in rows
            (the name on the left, the control on the right)."""
            px = self.px
            frame = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            left = px(24) if column == 0 else px(8)
            right = px(24) if wide or column == 1 else px(8)
            frame.grid(row=row, column=column, columnspan=2 if wide else 1, sticky="nsew", padx=(left, right),
                       pady=(0, px(16)))
            frame.columnconfigure(0, weight=1)
            head = tk.Frame(frame, bg=PANEL)
            head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(16), 0))
            tk.Label(head, text=title, bg=PANEL, fg=TEXT, font=("Segoe UI Semibold", 10), anchor="w",
                     padx=0).pack(side="left")
            if note:
                small = tk.Label(frame, text=note, bg=PANEL, fg=MUTED, anchor="w", justify="left",
                                 font=("Segoe UI", 9), wraplength=px(300), padx=0)
                small.grid(row=1, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(4), px(8)))
                small.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))
            frame.next_row = 2
            frame.rows = 0
            return frame

        def card_end(self, card):
            tk.Frame(card, bg=PANEL, height=self.px(8)).grid(row=card.next_row, column=0)
            card.next_row += 1

        def option(self, card, label, small, make, tip=None):
            """A row of a card: its name (and a short line under it) on the left, the control `make(card)` builds on
            the right, a thin line above every row but the first, and `tip` shown when the pointer rests on it."""
            px = self.px
            if card.rows:
                tk.Frame(card, bg=ROW_LINE, height=1).grid(row=card.next_row, column=0, columnspan=2, sticky="ew",
                                                           padx=px(16))
                card.next_row += 1
            card.rows += 1
            row = card.next_row
            card.next_row += 1
            text = tk.Frame(card, bg=PANEL)
            text.grid(row=row, column=0, sticky="ew", padx=(px(16), px(12)), pady=px(6))
            name = tk.Label(text, text=label, bg=PANEL, fg=TEXT, font=("Segoe UI", 10), anchor="w", padx=0)
            name.pack(fill="x")
            widgets = [text, name]
            if small:
                note = tk.Label(text, text=small, bg=PANEL, fg=MUTED, anchor="w", justify="left",
                                font=("Segoe UI", 8), wraplength=px(200), padx=0)
                note.pack(fill="x")
                note.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(120), e.width - 4)))
                widgets.append(note)
            control = make(card)
            control.grid(row=row, column=1, sticky="e", padx=(0, px(16)), pady=px(6))
            control.text_frame = text
            if tip:
                Tip(widgets + [control], tip, self.k)
            return control

        def toggle(self, card, key, label, small=None, tip=None):
            var = tk.BooleanVar(value=self.settings[key])
            self.vars[key] = var
            self.controls[key] = self.option(card, label, small, lambda parent: Toggle(parent, var, self.k), tip)
            self.menu_note_for(key)
            return self.controls[key]

        def segmented(self, card, key, value, label, options, small=None, tip=None):
            var = tk.StringVar(value=value)
            self.vars[key] = var
            self.controls[key] = self.option(card, label, small, lambda parent: Segmented(parent, var, options,
                                                                                           self.k), tip)
            self.menu_note_for(key)
            return self.controls[key]

        def select(self, card, key, value, label, options, small=None, tip=None, width=12, buttons=False):
            """A drop-down list; `options` are (value, label) and collect_settings reads the value back. With
            `buttons`, the same choice as a row of buttons (Segmented), for a short list whose every label fits
            beside the option's name in every language, at the window's default and minimum width. Either way the
            variable holds the shown label and `choices` maps it back, so the rules and the settings read it alike."""
            names = dict(options)
            var = tk.StringVar(value=names.get(value, options[0][1]))
            self.vars[key] = var
            self.choices[key] = {text: v for v, text in options}
            texts = [text for _v, text in options]
            if buttons:
                def make(parent):
                    return Segmented(parent, var, [(text, text) for text in texts], self.k)
            else:
                def make(parent):
                    return ttk.Combobox(parent, textvariable=var, state="readonly", width=width, values=texts)
            self.controls[key] = self.option(card, label, small, make, tip)
            self.menu_note_for(key)
            return self.controls[key]

        def menu_note_for(self, key):
            """Room under the control's name for render_menu_notes, when the F1 menu has the same setting."""
            if key in MENU_FOR_OPTION:
                self.menu_notes[key] = tk.Label(self.controls[key].text_frame, text="", bg=PANEL, fg=MUTED,
                                                font=("Segoe UI", 8), anchor="w", justify="left", padx=0)

        def repo_row(self, card):
            """Mandy repository (update source): where Update Mandy and the update check go. Empty or the default
            address leave origin alone; Reset to default brings git.leonida.now/leonida/mandy back."""
            px = self.px
            line = tk.Frame(card, bg=PANEL)
            line.grid(row=card.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(12), 0))
            card.next_row += 1
            tk.Label(line, text=t("Mandy repository (update source)"), bg=PANEL, fg=TEXT, font=("Segoe UI", 10),
                     padx=0).pack(side="left")
            var = self.vars["repo_url"] = tk.StringVar(value=self.settings.get("repo_url") or DEFAULT_REPO)
            branch = self.vars["repo_branch"] = tk.StringVar(value=self.settings.get("repo_branch") or REPO_BRANCH)

            def reset():
                var.set(DEFAULT_REPO)
                branch.set(REPO_BRANCH)
            ttk.Button(line, text=t("Reset to default"), command=reset).pack(side="right")
            row = tk.Frame(card, bg=PANEL)
            row.grid(row=card.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(8), px(4)))
            row.columnconfigure(0, weight=1)
            card.next_row += 1
            field = tk.Entry(row, textvariable=var, bg=FIELD, fg=TEXT, insertbackground=TEXT, relief="flat",
                             font=("Consolas", 9), highlightthickness=1, highlightbackground=LINE,
                             highlightcolor=EDGE)
            field.grid(row=0, column=0, sticky="ew", ipady=px(6))
            self.repo_field = field
            tk.Label(row, text=t("Branch"), bg=PANEL, fg=MUTED, font=("Segoe UI", 9), padx=0).grid(
                row=0, column=1, padx=(px(12), px(6)))
            branch_field = tk.Entry(row, textvariable=branch, width=16, bg=FIELD, fg=TEXT, insertbackground=TEXT,
                                    relief="flat", font=("Consolas", 9), highlightthickness=1,
                                    highlightbackground=LINE, highlightcolor=EDGE)
            branch_field.grid(row=0, column=2, sticky="e", ipady=px(6))
            Tip([field, branch_field, line], t("Change it only if Mandy moves to a new address: GitHub, GitLab, "
                                               "Codeberg or any git server, and its branch. Saved with Save."), self.k)
            if CHANNEL == "beta":   # the branch menu's choice, said where the branch is set
                tk.Label(card, text=t("In use: the beta copy in {folder} (branch beta). The branch above is the main "
                                      "copy's: another branch there (Save or Update Mandy) offers to switch to the "
                                      "main copy and move it to that branch.", folder=REPO),
                         bg=PANEL, fg=MUTED, anchor="w", justify="left", wraplength=px(700), font=("Segoe UI", 8),
                         padx=0).grid(row=card.next_row, column=0, columnspan=2, sticky="w", padx=px(16),
                                      pady=(0, px(4)))
                card.next_row += 1
            check = tk.StringVar()
            tk.Label(card, textvariable=check, bg=PANEL, fg=DANGER, anchor="w", justify="left", wraplength=px(700),
                     font=("Segoe UI", 8), padx=0).grid(row=card.next_row, column=0, columnspan=2, sticky="w",
                                                        padx=px(16), pady=(0, px(8)))
            card.next_row += 1
            def recheck(*_):
                problem = repo_url_problem(var.get()) or branch_problem(branch.get())
                check.set(shown_problem(problem) if problem else "")
            var.trace_add("write", recheck)
            branch.trace_add("write", recheck)

        def folder(self, card, key, label, tip):
            var = tk.StringVar(value=self.settings[key])
            self.vars[key] = var

            def make(parent):
                box = tk.Frame(parent, bg=PANEL)
                ttk.Entry(box, textvariable=var, width=40).pack(side="left")
                ttk.Button(box, text=t("Browse ..."), command=lambda: self.browse(var)).pack(side="left",
                                                                                           padx=(self.px(8), 0))
                return box
            self.option(card, label, None, make, tip)
            return var

        def build_settings(self):
            px = self.px
            page = self.pages["Settings"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = self.scrolled(page)
            inner.columnconfigure(0, weight=1, uniform="cards")
            inner.columnconfigure(1, weight=1, uniform="cards")
            head = tk.Frame(inner, bg=BG)
            head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=px(24), pady=(px(24), px(16)))
            tk.Label(head, text=t("Settings"), bg=BG, fg=TEXT, font=("Segoe UI Semibold", 16), anchor="w",
                     padx=0).pack(fill="x")
            tk.Label(head, text=t("Changes apply at the next PLAY; hover any option for what it does"), bg=BG,
                     fg=MUTED, font=("Segoe UI", 9), anchor="w", padx=0).pack(fill="x")
            s = self.settings

            picture = self.card(inner, 1, 0, t("Picture"), t("How the game is drawn and scaled"))
            # Windows: Series X is the script's default and -SeriesS the choice; Linux: play-linux.sh is Series S
            # unless --series-x.
            # The Auto preset (auto_pick): fills Picture's and Frame generation's controls for this PC's card and
            # RAM; Save keeps them, as any other change.
            self.option(picture, t("Preset"), t("This PC: {what}", what=auto_summary(self.auto_now())),
                        lambda parent: QuietButton(parent, t("Auto (recommended)"), self.apply_auto_preset, self.k),
                        tip=t("Picks the profile, DLSS and frame generation from the card's memory and the PC's "
                              "RAM: Series S under 14 GB of video memory, with 16 GB of RAM or less or on a laptop "
                              "card; Series X from 14 GB; DLSS Quality from 20 GB. Press Save to keep it. Tiers "
                              "after Darner's, set from Mandy's own runs."))
            self.auto_note = self.rule_note(picture)
            profile = ("s" if s["series_s"] else "x") if WINDOWS else ("x" if s["series_x"] else "s")
            self.segmented(picture, "profile", profile, t("Profile"),
                           [("s", "Series S"), ("x", "Series X")],
                           tip=t("Series X: 1080 to 1440 lines, the default. Series S: lighter, 720 lines taken to "
                                 "1080 by DLSS."))
            # Under the profile, while Series X is chosen and Windows' commit limit is under what it needs
            # (memory_note): a warning, nothing is blocked. The pointer on it shows how to set a fixed page file.
            self.profile_memory = tk.Label(picture, text="", bg=PANEL, fg=WARN, anchor="w", justify="left",
                                           font=("Segoe UI", 8), wraplength=px(300), padx=0)
            self.profile_memory.grid(row=picture.next_row, column=0, columnspan=2, sticky="ew", padx=px(16),
                                     pady=(0, px(6)))
            self.profile_memory.bind("<Configure>",
                                     lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))
            Tip([self.profile_memory], page_file_steps(self.memory[1]), self.k)
            picture.next_row += 1
            self.vars["profile"].trace_add("write", lambda *_: self.refresh_memory())
            self.refresh_memory()
            self.toggle(picture, "dlss", "DLSS", t("When off, the picture is stretched"),
                        t("NVIDIA's upscaler (its files come from Tools). Off: the picture is stretched instead."))
            # Without an NVIDIA card (the one chosen in Graphics card, or none on this PC): DLSS and its mode greyed.
            self.nvidia_note = self.rule_note(picture)
            # The DLSS mode (-Dlss): on the Series X profile DLSS makes the picture only with one; Auto passes none.
            self.select(picture, "dlss_mode", s["dlss_mode"], t("DLSS mode"),
                        [("", t("Auto")), ("quality", t("Quality")), ("balanced", t("Balanced")),
                         ("performance", t("Performance")), ("ultra", t("Ultra performance"))],
                        small=t("Series X: pick one for DLSS"), width=16,
                        tip=t("Auto: Series S uses DLSS by itself, Series X uses the game's own upscaler. A mode makes "
                              "DLSS draw the picture from that share of the lines, on Series X too (-Dlss)."))
            self.select(picture, "resolution", s["resolution"], t("Resolution"),
                        [("", t("Default"))] + [(r, r) for r in RESOLUTIONS if r],
                        tip=t("Lines the game renders. Left out with a DLSS mode."))
            # -Aspect and -PresentScale (play-nvidia.ps1: the window's shape; the game still draws 16:9).
            self.select(picture, "aspect", s["aspect"], t("Window shape"), aspect_options(s["aspect"]), width=16,
                        tip=t("The shape of the game's window (-Aspect): your screen's, or 21:9 and 32:9 for "
                              "ultrawide monitors. The game still draws 16:9 inside it."))
            # Fit is the script's own with -Aspect: nothing is passed for it, unless "fit" was saved as such.
            fit = "fit" if s["present_scale"] == "fit" else ""
            self.select(picture, "present_scale", s["present_scale"], t("Picture in the window"),
                        [(fit, t("Fit")), ("stretch", t("Stretch"))], small=t("With a window shape"), buttons=True,
                        tip=t("Fit: the 16:9 picture centred, black bars beside it. Stretch: it fills the window "
                              "(-PresentScale). Only with a window shape."))
            self.toggle(picture, "quality", t("Steady bodies"), t("Fewer stretched bodies, slower"),
                        t("Fewer stretched or jumping bodies (the relay's first stage, no steps on the card); slower. "
                          "Not a picture-quality setting."))
            self.card_end(picture)

            frames = self.card(inner, 1, 1, t("Frame generation"), t("More frames shown per frame rendered"))
            mode = "off" if s["no_frame_gen"] else ("fsr" if s["fsr_frame_gen"] else "dlss")
            self.segmented(frames, "fg_mode", mode, t("Mode"), [("dlss", "DLSS"), ("fsr", "FSR 3"), ("off", t("Off"))],
                           tip=t("DLSS: NVIDIA's frame generation, on by itself on RTX 40 and 50 with NVIDIA's files. "
                                 "FSR 3: AMD's, for other cards, with AMD's files. Off: only the frames the game "
                                 "renders."))
            # -FrameGen n (play-nvidia.ps1 takes 2 to 6). The runtime asks the card for its most and makes no more
            # (fg.rs): an RTX 40 makes 2x whatever is asked, 3x and up are RTX 50's.
            self.select(frames, "frame_gen", str(s["frame_gen"]), t("Multiplier"), frame_gen_options(),
                        small=t("3x and more: RTX 50"), width=12,
                        tip=t("Frames shown per frame rendered, with DLSS (-FrameGen). Auto: the script's own "
                              "choice, 2x on RTX 40 and 50 with NVIDIA's files. 3x to 6x need an RTX 50: an RTX 40 "
                              "makes 2x. On Series X a number also brings DLSS in (Quality unless a DLSS mode is "
                              "chosen)."))
            self.select(frames, "fg_limit", s["fg_limit"], t("Frame limit"),
                        [("", t("Auto")), ("30", "30"), ("40", "40"), ("60", "60"), ("0", t("No limit"))],
                        small=t("Auto follows your PC"), width=10,
                        tip=t("Auto: the limit follows what your PC holds, so frames come evenly. A number holds the "
                              "frames shown to it; No limit leaves them free."))
            self.toggle(frames, "smooth_motion", "Smooth Motion", "RTX 40 / 50",
                        t("NVIDIA's driver doubles the frames shown (RTX 40 and 50). A trial."))
            # Without an NVIDIA card: DLSS's frame generation and Smooth Motion greyed, the same note as Picture's.
            self.nvidia_fg_note = self.rule_note(frames)
            # With ray tracing (the control's, the F1 menu's or Advanced's), what play-nvidia.ps1 does with frame
            # generation (settings_rules): off on the Series X profile under 20 GB of video memory (unless
            # LEONIDA_FG_WITH_RT=1) or with LEONIDA_FG_WITH_RT=0, otherwise only when a multiplier is asked for.
            self.fg_note = self.rule_note(frames)
            # FSR 3 chosen and AMD's DLLs not here: what PLAY does about it (fsr3_note).
            self.fsr_note = self.rule_note(frames)
            # DLSS frame generation at 4x or more on a card of 8 GB or less (fg_memory_note): a warning, nothing greyed.
            self.fg_memory_line = self.rule_note(frames)
            self.card_end(frames)

            rays = self.card(inner, 2, 0, t("Ray tracing"), t("Off by default"))
            self.segmented(rays, "rt", "hw" if s["hardware_rt"] else "off", t("Ray tracing"),
                           [("off", t("Off")), ("hw", t("Hardware"))],
                           tip=t("On the card's ray-tracing cores (-HardwareRT). Needs a card that has them."))
            self.rt_note = self.rule_note(rays)
            self.card_end(rays)

            shaders = self.card(inner, 2, 1, t("Shaders"), t("Compile before the game instead of while playing"))
            self.toggle(shaders, "precompile", t("Prepare shaders before starting"),
                        tip=t("Compiles what the game needs first, so it stutters less. Off: -NoPrecompile."))
            self.toggle(shaders, "precompile_all", t("Precompile every pipeline"), t("40-60 min the first time"),
                        t("Every pipeline, once: very long the first time. Needs Prepare shaders, which it turns on."))
            tip = tk.Frame(shaders, bg=TIP_BG, highlightthickness=1, highlightbackground=TIP_LINE)
            tip.grid(row=shaders.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(8), px(16)))
            shaders.next_row += 1
            tip_text = tk.Text(tip, bg=TIP_BG, fg=TIP_TEXT, relief="flat", wrap="word", height=3,
                               font=("Segoe UI", 8), highlightthickness=0, padx=px(8), pady=px(8), cursor="arrow")
            tip_text.tag_configure("b", foreground=WARN, font=("Segoe UI Semibold", 8))
            tip_text.insert("end", "NVIDIA: ", "b")
            tip_text.insert("end", t("set Shader Cache Size to Unlimited (Control Panel \u203a Manage 3D settings "
                                     "\u203a Global), or part of it is compiled again in game."))
            tip_text.configure(state="disabled")
            tip_text.pack(fill="x")
            Tip([tip_text], t(NVIDIA_CACHE_NOTE), self.k)

            # -PrecompileAll is only passed with the shader preparation on (switch_args): turning it on turns that
            # on too, and turning the preparation off turns it off, so the two never say what does not run.
            def precompile_all_changed(*_):
                if self.vars["precompile_all"].get():
                    self.vars["precompile"].set(True)
                    messagebox.showinfo(t("Precompile every pipeline"), t(NVIDIA_CACHE_NOTE))
            self.vars["precompile_all"].trace_add("write", precompile_all_changed)
            self.vars["precompile"].trace_add(
                "write", lambda *_: self.vars["precompile"].get() or self.vars["precompile_all"].set(False))
            for key in ("rt", "dlss", "dlss_mode", "fg_mode", "frame_gen", "precompile_all", "precompile", "aspect",
                        "profile"):
                self.vars[key].trace_add("write", lambda *_: self.apply_rules())

            diag = self.card(inner, 3, 0, t("General, diagnostics & advanced"),
                             t("For bug reports; nothing here changes how the game looks"), wide=True)
            detected = LANGUAGE_NAMES[pick_language("", system_language())]
            self.select(diag, "language", s["language"], t("Language"),
                        [("", t("Auto ({language})", language=detected))] + list(LANGUAGE_NAMES.items()),
                        tip=t("The launcher's language. Automatic follows Windows."), buttons=True)
            # -Adapter (play-nvidia.ps1, LEONIDA_ADAPTER): the cards Windows has drivers for, by name.
            self.select(diag, "adapter", s["adapter"], t("Graphics card"),
                        adapter_options(display_adapters(), s["adapter"]), small=t("On a PC with more than one"),
                        width=30, tip=t("The card the game runs on (-Adapter). Default: Windows' own choice."))
            # The card chosen there is the one DLSS, Smooth Motion and the card notes are judged by; frame generation
            # with ray tracing is not: the script's 20 GB rule reads the largest card of the registry (card_facts).
            self.vars["adapter"].trace_add("write", lambda *_: self.apply_rules())
            self.build_d3d12_row(diag)   # the Direct3D 12 runtime of this copy (LAUNCHER-D3D12-RUNTIME)
            self.toggle(diag, "log", t("Log to a file"), tip=t("Writes the game's output to the logs folder (-Log)."))
            self.toggle(diag, "dred", t("Crash tracing (DRED)"), t("Names what the GPU was doing when it stopped"),
                        t("When the graphics card stops the game, the log says what it was doing."))
            self.toggle(diag, "capture", t("Capture"), t("F9 saves a frame (-Capture)"))
            line = tk.Frame(diag, bg=PANEL)
            line.grid(row=diag.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(12), 0))
            diag.next_row += 1
            tk.Label(line, text=t("Advanced options"), bg=PANEL, fg=TEXT, font=("Segoe UI", 10),
                     padx=0).pack(side="left")
            tk.Label(line, text=t("(what -More passes, no PowerShell needed)"), bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8)).pack(side="left", padx=(px(4), 0))
            # Every variable of d3d12/docs/switches.md in a second window, written into the same field.
            self.advanced_button = ttk.Button(line, text=t("Advanced mode…"), command=self.open_advanced)
            self.advanced_button.pack(side="right")
            self.vars["advanced"] = tk.StringVar(value=s["advanced"])
            field = tk.Entry(diag, textvariable=self.vars["advanced"], bg=FIELD, fg=MUTED, insertbackground=TEXT,
                             relief="flat", font=("Consolas", 9), highlightthickness=1, highlightbackground=LINE,
                             highlightcolor=EDGE)
            field.grid(row=diag.next_row, column=0, columnspan=2, sticky="ew", padx=px(16), pady=(px(8), px(4)),
                       ipady=px(6))
            diag.next_row += 1
            Tip([field, line], t("LEONIDA_* variables for the runtime, as NAME=value separated by ;. Only when "
                                 "someone asks you to."), self.k)
            self.advanced_check = tk.StringVar()
            tk.Label(diag, textvariable=self.advanced_check, bg=PANEL, fg=DANGER, anchor="w", justify="left",
                     wraplength=px(700), padx=0).grid(row=diag.next_row, column=0, columnspan=2, sticky="w",
                                                      padx=px(16), pady=(0, px(12)))
            diag.next_row += 1
            self.vars["advanced"].trace_add("write", lambda *_: self.check_advanced())
            # LEONIDA_FG_WITH_RT=1 there lifts the greying of frame generation under ray tracing, =0 brings it, as typed.
            self.vars["advanced"].trace_add("write", lambda *_: self.apply_rules())

            # Not in the mockup, but the launcher needs them: where the game, its data and the mods are.
            game = self.card(inner, 4, 0, t("Game folders"), wide=True)
            self.folder(game, "game_dir", t("Game folder"),
                        t("The folder of your own copy, the one with {exe}.", exe=EXPECTED_EXE))
            self.game_check = tk.StringVar()
            self.game_check_label = tk.Label(game, textvariable=self.game_check, bg=PANEL, fg=OK, anchor="w",
                                             font=("Segoe UI", 8), padx=0)
            self.game_check_label.grid(row=game.next_row, column=0, columnspan=2, sticky="w", padx=px(16))
            game.next_row += 1
            self.vars["game_dir"].trace_add("write", lambda *_: self.check_game())
            self.folder(game, "data_dir", t("Data folder"),
                        t("Shader caches and saves. Empty: the default (%LOCALAPPDATA%\\Leonida\\d3d12)."))
            self.folder(game, "mods_dir", t("Mods folder"), t("Empty: the mods folder of this repository."))
            self.repo_row(game)
            self.card_end(game)

            if not WINDOWS:
                ttk.Label(inner, text=t("On Linux the launcher starts scripts/play-linux.sh, which takes the game "
                                        "folder and the Series X profile; the other options are for Windows."),
                          style="Muted.TLabel", wraplength=px(720)).grid(row=5, column=0, columnspan=2, sticky="w",
                                                                         padx=px(24))
            actions = tk.Frame(inner, bg=BG)
            actions.grid(row=6, column=0, columnspan=2, sticky="ew", padx=px(24), pady=(px(4), 0))
            PrimaryButton(actions, t("Save"), self.save, self.k).pack(side="left")
            ttk.Button(actions, text=t("Copy my info"), command=self.copy_info).pack(side="left", padx=(px(8), 0))
            ttk.Button(actions, text=t("Run in diagnostic mode"), command=self.play_diagnostic).pack(
                side="left", padx=(px(8), 0))
            self.saved_var = tk.StringVar()
            tk.Label(actions, textvariable=self.saved_var, bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="right")
            legend = tk.Label(inner, text=t("Copy my info copies the Mandy commit, GPU, driver and options for a bug "
                                            "report. Run in diagnostic mode starts with the log and crash tracing "
                                            "on, then opens the logs folder."),
                              bg=BG, fg=MUTED, font=("Segoe UI", 8), anchor="w", justify="left", wraplength=px(700),
                              padx=0)
            legend.grid(row=7, column=0, columnspan=2, sticky="ew", padx=px(24), pady=(px(12), px(24)))
            legend.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(200), e.width - 4)))
            self.check_game()
            self.check_advanced()
            self.apply_rules()
            self.render_menu_notes(self.menu_shown or {})

        def set_enabled(self, key, flag):
            control = self.controls.get(key)
            if control is None:
                return
            if isinstance(control, ttk.Combobox):
                control.state(["!disabled"] if flag else ["disabled"])
            else:
                control.enabled(flag)

        def rule_note(self, card):
            """A short line under a card's last option for settings_rules' notes, hidden until apply_rules fills it."""
            px = self.px
            note = tk.Label(card, text="", bg=PANEL, fg=MUTED, anchor="w", justify="left", font=("Segoe UI", 8),
                            wraplength=px(300), padx=0)
            note.grid(row=card.next_row, column=0, columnspan=2, sticky="ew", padx=px(16))
            note.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(160), e.width - 4)))
            note.grid_remove()
            card.next_row += 1
            return note

        def auto_now(self):
            """auto_pick for the card chosen in the Graphics card list (Default: this PC's card with the most memory)
            and this PC's RAM, from the registry read once per window."""
            if getattr(self, "card_read", None) is None:
                self.card_read = read_entries()
            adapter = self.settings.get("adapter", "")
            if "adapter" in self.vars:
                adapter = self.choices.get("adapter", {}).get(self.vars["adapter"].get(), "")
            name, vram = auto_card(self.card_read, adapter)
            return auto_pick(vram, self.memory[1], name)

        def set_choice(self, key, value):
            """A drop-down's or a row of buttons' control set to the entry of `value` (its label in the variable)."""
            labels = {v: text for text, v in self.choices.get(key, {}).items()}
            if key in self.vars and value in labels:
                self.vars[key].set(labels[value])

        def apply_auto_preset(self):
            """Settings' Auto (recommended): the controls set to auto_pick's choices; nothing is saved before Save."""
            pick = self.auto_now()
            self.vars["profile"].set("s" if pick["series_s"] else "x")
            self.vars["dlss"].set(pick["dlss"])
            self.set_choice("dlss_mode", pick["dlss_mode"])
            self.set_choice("resolution", pick["resolution"])
            self.vars["fg_mode"].set("off" if pick["no_frame_gen"] else "dlss")
            self.set_choice("frame_gen", "0")
            note = getattr(self, "auto_note", None)
            if note is not None:
                note.configure(text=t("Auto set: {what}. Press Save to keep it.", what=auto_summary(pick)), fg=OK)
                note.grid()

        def card_now(self):
            """card_facts of the card chosen in the Graphics card list (Default: this PC's cards; "vram" is always the
            largest of the registry, as play-nvidia.ps1 reads it), from the registry read once per window
            (read_entries)."""
            if getattr(self, "card_read", None) is None:
                self.card_read = read_entries()
            adapter = ""
            if "adapter" in self.vars:
                adapter = self.choices.get("adapter", {}).get(self.vars["adapter"].get(), "")
            return card_facts(self.card_read, adapter)

        def card_vram(self, saved: bool = False) -> int:
            """The memory in bytes of the card the game runs on, as the Auto preset judges it (auto_card: the
            Graphics card list's card, the one with the most memory among those it names; 0 when none is read).
            `saved`: the saved Graphics card rather than the list's value now (the Play page)."""
            try:
                if getattr(self, "card_read", None) is None:
                    self.card_read = read_entries()
                adapter = self.settings.get("adapter", "")
                if not saved and "adapter" in self.vars:
                    adapter = self.choices.get("adapter", {}).get(self.vars["adapter"].get(), "")
                return auto_card(self.card_read, adapter)[1]
            except (AttributeError, tk.TclError, OSError):
                return 0

        def apply_rules(self):
            """Greys what the other choices or the card make pointless (settings_rules), from the controls' values:
            only the controls change, never a value, so turning the other choice back brings the earlier one back.
            - ray tracing as the next PLAY's script will have it (launch_values: the control, then the F1 menu's file
              for what was not changed since the last PLAY, then Advanced; a note says when it is not the control's):
              frame generation's mode, multiplier and limit on the Series X profile (the one the next PLAY runs) with
              under 20 GB of video memory (the largest card's, as the script reads it), unless LEONIDA_FG_WITH_RT=1,
              and everywhere with LEONIDA_FG_WITH_RT=0 (play-nvidia.ps1 leaves it off there); otherwise live, with a
              note when no multiplier is asked for (the script's automatic 2x never comes with ray tracing);
            - no NVIDIA card (the chosen one, or none read on this PC): DLSS, its mode, DLSS frame generation (the
              mode's button and the multiplier) and Smooth Motion; FSR 3 stays;
            - DLSS off: the DLSS mode; DLSS with a mode: the resolution (switch_args leaves it out);
            - frame generation off: its limit; frame generation off or FSR: the multiplier (switch_args passes
              -FrameGen with DLSS's only);
            - the default window shape: how the picture fills the window (-PresentScale goes with -Aspect only);
            - every pipeline precompiled: shader preparation stays on (it needs it)."""
            v = getattr(self, "vars", {})
            if "rt" not in v or "precompile_all" not in v:
                return
            values = {"rt": v["rt"].get(), "dlss": bool(v["dlss"].get()),
                      "dlss_mode": self.choices.get("dlss_mode", {}).get(v["dlss_mode"].get(), ""),
                      "fg_mode": v["fg_mode"].get(),
                      "aspect": self.choices.get("aspect", {}).get(v["aspect"].get(), "") if "aspect" in v else "",
                      "precompile_all": bool(v["precompile_all"].get())}
            menu = self.menu_shown if getattr(self, "menu_shown", None) is not None else read_menu_settings(REPO)
            card = self.card_now()
            enabled, notes = settings_rules(values, card, launch_values(self.settings_now(), menu))
            for key, flag in enabled.items():
                if key == "fg_dlss":
                    control = self.controls.get("fg_mode")
                    if control is not None:
                        control.option_enabled("dlss", flag)
                elif key != "present_scale" or "aspect" in v:
                    self.set_enabled(key, flag)
            note = getattr(self, "fsr_note", None)
            if note is not None:
                # The same decision as PLAY's (needed_files): FSR 3 chosen makes PLAY fetch AMD's files first.
                fetch = True   # PLAY always fetches the files the card needs and lacks
                if fetch and WINDOWS:
                    plan = needed_files(self.card_now(), settings=for_card(self.settings_now(), self.card_now()))
                    fetch = "get_fidelityfx" in plan
                text = fsr3_note(v["fg_mode"].get(), fidelityfx_present(), fetch)
                note.configure(text=text or "")
                if text:
                    note.grid()
                else:
                    note.grid_remove()
            # Without an NVIDIA card PLAY passes DLSS and Smooth Motion off (for_card): their switches show it.
            for key in ("dlss", "smooth_motion"):
                control = self.controls.get(key)
                if control is not None and hasattr(control, "show_off"):
                    control.show_off(not card.get("nvidia", True))
            self.refresh_options()
            line = getattr(self, "fg_memory_line", None)
            if line is not None and "frame_gen" in v:
                chosen = self.choices.get("frame_gen", {}).get(v["frame_gen"].get(), "")
                text = fg_memory_note(int(chosen) if str(chosen).isdigit() else 0, self.card_vram(),
                                      v["fg_mode"].get())
                if text:
                    line.configure(text=text, fg=WARN)
                    line.grid()
                else:
                    line.grid_remove()
            fg = notes["fg"]
            shown = [(getattr(self, "fg_note", None), fg[0] if fg else None, WARN if fg and fg[1] else MUTED),
                     (getattr(self, "nvidia_note", None), notes["nvidia"], MUTED),
                     (getattr(self, "nvidia_fg_note", None), notes["nvidia"], MUTED),
                     (getattr(self, "rt_note", None), notes["rt"], MUTED)]
            for label, text, colour in shown:
                if label is None:
                    continue
                if text:
                    label.configure(text=text, fg=colour)
                    label.grid()
                else:
                    label.grid_remove()

        def browse(self, var):
            chosen = filedialog.askdirectory(initialdir=var.get() or os.path.expanduser("~"))
            if chosen:
                var.set(os.path.normpath(chosen))

        def check_game(self):
            folder = self.vars["game_dir"].get().strip()
            if not folder:
                self.game_check.set("")
            elif game_exe_present(folder):
                self.game_check.set(t("Found {exe}", exe=EXPECTED_EXE))
                self.game_check_label.configure(fg=OK)
            else:
                self.game_check.set(t("{exe} is not in this folder", exe=EXPECTED_EXE))
                self.game_check_label.configure(fg=DANGER)

        def open_advanced(self):
            """The Advanced mode window; a second click brings the open one to the front instead of a second."""
            window = getattr(self, "advanced_window", None)
            if window is not None:
                try:
                    if window.win.winfo_exists():
                        window.win.deiconify()
                        window.win.lift()
                        window.win.focus_force()
                        return window
                except tk.TclError:
                    pass
            self.advanced_window = AdvancedWindow(self)
            return self.advanced_window

        def check_advanced(self):
            wrong = parse_advanced(self.vars["advanced"].get())[1]
            self.advanced_check.set(t("Not passed (not NAME=value with a LEONIDA_ name): {parts}",
                                      parts="; ".join(wrong)) if wrong else "")

        def settings_now(self):
            """The launcher's settings with the controls' values as they are now (what Save keeps), self.settings left
            as it is: what the rules judge the next PLAY by."""
            settings = dict(self.settings)
            for key, var in self.vars.items():
                value = var.get()
                if key in self.choices:
                    value = self.choices[key].get(value, "")
                if key == "profile":
                    settings["series_s"] = value == "s"
                    if value == "s":
                        settings["series_x"] = False
                    if not WINDOWS:
                        settings["series_x"] = value == "x"
                elif key == "fg_mode":
                    settings["no_frame_gen"] = value == "off"
                    settings["fsr_frame_gen"] = value == "fsr"
                elif key == "frame_gen":
                    settings["frame_gen"] = int(value) if value.isdigit() else 0
                elif key == "rt":
                    # Software ray tracing is no longer offered: a choice saved by an older launcher is dropped.
                    settings["hardware_rt"] = value == "hw"
                    settings["ray_tracing"] = False
                else:
                    settings[key] = value.strip() if isinstance(value, str) else value
            return normalise(settings)

        def collect_settings(self):
            self.settings = self.settings_now()

        def save(self):
            old_url = self.settings.get("repo_url", "")
            old_branch = self.settings.get("repo_branch", "")
            self.collect_settings()
            name = self.settings.get("repo_branch", "").strip()
            if branch_problem(name):
                self.settings["repo_branch"] = old_branch
                messagebox.showwarning(t("Branch"), shown_problem(branch_problem(name)))
            else:
                self.settings["repo_branch"] = stored_branch(old_branch, name)
            url = self.settings.get("repo_url", "").strip()
            problem = repo_url_problem(url)
            if problem:
                self.settings["repo_url"] = old_url
                messagebox.showwarning(t("Mandy repository (update source)"), shown_problem(problem))
            else:
                self.settings["repo_url"] = "" if is_default_repo(url) else url
                if origin_change_due(old_url, self.settings["repo_url"]):
                    target = self.settings["repo_url"] or REPO_URL
                    done, message = set_origin(REPO, target)
                    self.append((t("Update source set to {url}.", url=target) if done else
                                 t("Could not change the update source: {error}", error=shown_problem(message))) + "\n")
            try:
                save_settings(self.settings)
                self.saved_var.set(t("Saved to {path}", path="%APPDATA%\\Leonida\\launcher.json" if WINDOWS
                                     else config_path()))
            except OSError as exc:
                self.saved_var.set(t("Could not save: {error}", error=exc))
            # What Save changed of the settings F1 has too goes into the F1 menu's file (sync_menu_now).
            self.render_menu_settings()
            self.refresh_hint()
            if self.settings["language"] != self.language_shown:
                if self.process is None:
                    STRINGS.clear()
                    STRINGS.update(load_strings(pick_language(self.settings["language"], system_language())))
                    self.build_all("Settings")
                else:
                    messagebox.showinfo(t("Language"), t("The new language shows at the next start of the launcher."))
            # On beta, a new custom branch is for the main copy: the switch to it is offered (beta_custom_plan).
            if self.settings.get("repo_branch", "") != old_branch:
                self.offer_custom_switch(self.settings.get("repo_branch", ""))

        # ---- Mods
        def build_mods(self):
            px = self.px
            page = self.pages["Mods"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = ttk.Frame(page, padding=(px(28), px(22)))
            inner.grid(row=0, column=0, sticky="nsew")
            inner.columnconfigure(0, weight=1)
            inner.rowconfigure(2, weight=1)
            ttk.Label(inner, text=t("Mods"), font=("Segoe UI Semibold", 20)).grid(row=0, column=0, sticky="w")
            self.mods_note = tk.StringVar()
            ttk.Label(inner, textvariable=self.mods_note, style="Muted.TLabel").grid(row=1, column=0, sticky="w",
                                                                                      pady=(px(4), px(16)))
            self.tree = ttk.Treeview(inner, columns=("on", "folder", "name", "swaps"), show="headings",
                                     selectmode="browse")
            for column, title, width in (("on", t("Enabled"), 88), ("folder", t("Folder"), 200),
                                         ("name", t("Name"), 300), ("swaps", t("Swaps"), 120)):
                self.tree.heading(column, text=title, anchor="w")
                self.tree.column(column, width=px(width), anchor="w")
            self.tree.grid(row=2, column=0, sticky="nsew")
            self.tree.bind("<Double-1>", lambda _e: self.toggle_mod())
            row = ttk.Frame(inner)
            row.grid(row=3, column=0, sticky="w", pady=(px(16), 0))
            for text, command in ((t("Enable / disable"), self.toggle_mod), (t("Refresh"), self.refresh_mods),
                                  (t("Open the mod manager"), self.open_mod_manager)):
                ttk.Button(row, text=text, command=command).pack(side="left", padx=(0, px(8)))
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
                self.tree.insert("", "end", iid=str(index), values=(t("yes") if mod["enabled"] else t("no"),
                                 mod["folder"], mod["name"], mod["swaps"]))
                self.mod_paths[str(index)] = (mod["path"], mod["enabled"])
            note = t("{n} mod(s) in {folder}", n=len(rows), folder=mods_dir)
            if errors:
                note += "; " + t("{n} could not be read: {error}", n=len(errors), error=errors[0])
            self.mods_note.set(note)

        def toggle_mod(self):
            selected = self.tree.selection()
            if not selected:
                return
            path, enabled = self.mod_paths[selected[0]]
            try:
                set_mod_enabled(path, not enabled)
            except Exception as exc:
                messagebox.showerror(t("Mods"), str(exc))
            self.refresh_mods()

        def open_mod_manager(self):
            python = python_command()
            if python is None:   # from source and in the installed app there is always one; the last resort
                winget = find_winget() if WINDOWS else None
                if winget is None:
                    messagebox.showerror(t("Mods"), t("The mod manager needs Python: install it from python.org, "
                                                      "then try again."))
                elif messagebox.askyesno(t("Mods"), t("The mod manager needs Python, which is not installed. "
                                                      "Install it now with winget (Windows may ask for permission)?")):
                    self.show("Play")
                    self.run([winget, *PYTHON_WINGET], "tool", t("Python's install"), "Starting")
                return
            command = python + [os.path.join(REPO, "tools", "leonida_mods.py"),
                                "--dir", mods_dir_of(self.settings), "gui"]
            try:
                subprocess.Popen(command, cwd=REPO)
            except OSError as exc:
                messagebox.showerror(t("Mods"), t("Could not open the mod manager: {error}", error=exc))

        # ---- Saves
        def build_saves(self):
            px = self.px
            self.saves = _saves_module()
            page = self.pages["Saves"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = ttk.Frame(page, padding=(px(28), px(22)))
            inner.grid(row=0, column=0, sticky="nsew")
            inner.columnconfigure(0, weight=1)
            inner.rowconfigure(3, weight=1)
            ttk.Label(inner, text=t("Saves"), font=("Segoe UI Semibold", 20)).grid(row=0, column=0, sticky="w")
            self.saves_note = tk.StringVar()
            ttk.Label(inner, textvariable=self.saves_note, style="Muted.TLabel", wraplength=px(800)).grid(
                row=1, column=0, sticky="w", pady=(px(4), px(12)))
            bar = ttk.Frame(inner)
            bar.grid(row=2, column=0, sticky="ew", pady=(0, px(14)))
            PrimaryButton(bar, t("Import saves ..."), self.save_import_saves, self.k).pack(side="left")
            ttk.Label(bar, text=t("Saves from another PC or an older install: Import saves ..., or on the other PC "
                                  "Back up all and import the ZIP here."), style="Muted.TLabel",
                      wraplength=px(600), justify="left").pack(side="left", padx=(px(14), 0))
            self.stree = ttk.Treeview(inner, columns=("size", "modified", "version"), selectmode="browse")
            self.stree.heading("#0", text=t("Container / blob"), anchor="w")
            self.stree.column("#0", width=px(330))
            for column, title, width in (("size", t("Size"), 90), ("modified", t("Modified"), 160),
                                         ("version", t("Version"), 70)):
                self.stree.heading(column, text=title, anchor="w")
                self.stree.column(column, width=px(width), anchor="w")
            self.stree.grid(row=3, column=0, sticky="nsew")
            self.stree.bind("<<TreeviewSelect>>", lambda _e: self.describe_selection())
            self.save_info = tk.StringVar()
            ttk.Label(inner, textvariable=self.save_info, style="Muted.TLabel", wraplength=px(800)).grid(
                row=4, column=0, sticky="w", pady=(px(12), 0))
            rows = (((t("Back up all"), self.save_backup_all), (t("Back up selected"), self.save_backup_one),
                     (t("Restore a backup ..."), self.save_restore), (t("Duplicate ..."), self.save_duplicate),
                     (t("Delete"), self.save_delete)),
                    ((t("Export blob ..."), self.save_export), (t("Import blob ..."), self.save_import),
                     (t("View bytes"), self.save_view), (t("Backups folder"), self.save_open_backups),
                     (t("Refresh"), self.refresh_saves)))
            for number, buttons in enumerate(rows):
                row = ttk.Frame(inner)
                row.grid(row=5 + number, column=0, sticky="w", pady=(px(12) if number == 0 else px(8), 0))
                for text, command in buttons:
                    ttk.Button(row, text=text, command=command).pack(side="left", padx=(0, px(8)))
            self.save_items: dict = {}
            self.import_dialog = None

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
            self.saves_note.set(t("{n} container(s) in {folder}", n=len(containers), folder=root) if containers
                                else t("No saves found in {folder}. They appear after the game has saved once.",
                                       folder=root))
            self.save_info.set("")

        @staticmethod
        def fmt_size(n):
            return f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"

        @staticmethod
        def fmt_time(stamp):
            return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp)) if stamp else ""

        def selected(self, want_blob=False):
            chosen = self.stree.selection()
            if not chosen:
                messagebox.showinfo(t("Saves"), t("Select a container or a blob first."))
                return None
            container, blob = self.save_items[chosen[0]]
            if want_blob and blob is None:
                messagebox.showinfo(t("Saves"), t("Select a blob (a row under a container)."))
                return None
            return container, blob

        def describe_selection(self):
            chosen = self.stree.selection()
            if not chosen or chosen[0] not in self.save_items:
                return
            container, blob = self.save_items[chosen[0]]
            if blob is None:
                self.save_info.set(t("{name}: {n} blob(s), newest version v{version}, folder {folder}",
                                     name=container.name, n=len(container.blobs), version=container.version,
                                     folder=container.folder))
                return
            try:
                with open(blob.path, "rb") as f:
                    self.save_info.set(self.saves.explain(self.saves.describe(f.read())))
            except OSError as exc:
                self.save_info.set(str(exc))

        def guarded(self, action):
            """Runs a save action unless the game (or anything started here) is running."""
            if self.process is not None or game_running():
                messagebox.showwarning(t("Saves"), t("The game is running. Close it before changing saves."))
                return
            try:
                action()
            except (self.saves.SaveError, OSError) as exc:
                messagebox.showerror(t("Saves"), str(exc))
            self.refresh_saves()

        def save_backup_all(self):
            def go():
                _d, root, backups = self.saves_paths()
                messagebox.showinfo(t("Saves"), t("Backed up to {path}", path=self.saves.backup(root, backups)))
            self.guarded(go)

        def save_backup_one(self):
            def go():
                got = self.selected()
                if got:
                    _d, root, backups = self.saves_paths()
                    messagebox.showinfo(t("Saves"), t("Backed up to {path}",
                                                      path=self.saves.backup(root, backups, [got[0]])))
            self.guarded(go)

        def save_restore(self):
            def go():
                _d, root, backups = self.saves_paths()
                zip_path = filedialog.askopenfilename(title=t("Restore from a backup"),
                                                      initialdir=backups if os.path.isdir(backups) else None,
                                                      filetypes=[(t("Save backups"), "*.zip")])
                if not zip_path:
                    return
                names = sorted(self.saves.zip_containers(zip_path))
                if not messagebox.askyesno(t("Restore"), t(
                        "Restore {n} container(s) from\n{path}?\n\nThe same containers now in your saves are "
                        "replaced. The current saves are backed up first.", n=len(names), path=zip_path)):
                    return
                before = self.saves.restore(root, backups, zip_path)
                messagebox.showinfo(t("Saves"), t("Restored.") + ("\n" + t("Previous state: {path}", path=before)
                                                                  if before else ""))
            self.guarded(go)

        def save_dialog(self, title):
            """A small modal window over the launcher, in its colours."""
            win = self.import_dialog = tk.Toplevel(self.root)
            dark_window(win)
            win.title(title)
            win.configure(bg=BG)
            win.transient(self.root)
            win.resizable(False, False)
            return win

        def save_dialog_wait(self, win):
            win.update_idletasks()
            x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - win.winfo_reqwidth()) // 2)
            y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - win.winfo_reqheight()) // 3)
            win.geometry(f"+{x}+{y}")
            win.grab_set()
            win.bind("<Escape>", lambda _e: win.destroy())
            self.root.wait_window(win)
            self.import_dialog = None

        def ask_import_source(self):
            """A ZIP or a folder: Windows' pickers choose one kind or the other, so the dialog asks which first."""
            px, chosen = self.px, {}
            win = self.save_dialog(t("Import saves"))
            body = ttk.Frame(win, padding=(px(22), px(18)))
            body.pack(fill="both", expand=True)
            ttk.Label(body, text=t("Import saves from"), font=("Segoe UI Semibold", 13)).pack(anchor="w")
            ttk.Label(body, text=t("A ZIP made by Back up all, a ZIP or a copy of a saves folder, or a whole old data "
                                   "folder (the one that holds data\\7952987A\\saves). Only saves this runtime wrote."),
                      style="Muted.TLabel", wraplength=px(460), justify="left").pack(anchor="w", pady=(px(6), px(16)))
            buttons = ttk.Frame(body)
            buttons.pack(anchor="w")

            def pick(kind):
                win.grab_release()
                if kind == "zip":
                    path = filedialog.askopenfilename(parent=win, title=t("Import saves from a ZIP"),
                                                      filetypes=[(t("ZIP files"), "*.zip"), (t("All files"), "*")])
                else:
                    path = filedialog.askdirectory(parent=win, title=t("Import saves from a folder"), mustexist=True)
                if path:
                    chosen["path"] = os.path.normpath(path)
                    win.destroy()
                elif win.winfo_exists():
                    win.grab_set()
            ttk.Button(buttons, text=t("A folder ..."), command=lambda: pick("folder")).pack(side="left")
            ttk.Button(buttons, text=t("A ZIP file ..."), command=lambda: pick("zip")).pack(side="left",
                                                                                         padx=(px(8), 0))
            ttk.Button(buttons, text=t("Cancel"), command=win.destroy).pack(side="left", padx=(px(8), 0))
            self.save_dialog_wait(win)
            return chosen.get("path", "")

        def confirm_import(self, plan):
            """The containers found, what each does here, Import or Cancel."""
            px, answer = self.px, {}
            items = plan.items
            win = self.save_dialog(t("Import saves"))
            body = ttk.Frame(win, padding=(px(22), px(18)))
            body.pack(fill="both", expand=True)
            ttk.Label(body, text=t("Import {n} save(s)?", n=len(items)), font=("Segoe UI Semibold", 13)).pack(
                anchor="w")
            lines = [t("From {source}", source=plan.source),
                     t("Into {folder}", folder="; ".join(sorted({os.path.dirname(i.target) for i in items})))]
            if plan.skipped:
                lines.append(t("{n} other folder(s) skipped: no readable version, already in place, or an older "
                               "copy.", n=len(plan.skipped)))
            if not all(i.from_source for i in items):
                lines.append(t("The source does not name a configuration folder: they go to the one this PC has."))
            ttk.Label(body, text="\n".join(lines), style="Muted.TLabel", wraplength=px(620), justify="left").pack(
                anchor="w", pady=(px(6), px(12)))
            tree = ttk.Treeview(body, columns=("version", "modified", "here"), selectmode="none",
                                height=min(max(len(items), 3), 10))
            for column, title, width in (("#0", t("Save"), 250), ("version", t("Version"), 70),
                                         ("modified", t("Modified"), 160), ("here", t("On this PC"), 160)):
                tree.heading(column, text=title, anchor="w")
                tree.column(column, width=px(width), anchor="w")
            for item in items:
                c = item.container
                tree.insert("", "end", text=c.display or c.name, values=(
                    f"v{c.version}", self.fmt_time(c.modified), t("replaced") if item.replaces else t("new")))
            tree.pack(fill="both", expand=True)
            replaced = sum(1 for i in items if i.replaces)
            if replaced:
                ttk.Label(body, text=t("{n} save(s) with the same folder are already on this PC and will be replaced. "
                                       "All your current saves are backed up first.", n=replaced),
                          wraplength=px(620), justify="left").pack(anchor="w", pady=(px(12), 0))
            buttons = ttk.Frame(body)
            buttons.pack(anchor="w", pady=(px(16), 0))

            def ok():
                answer["ok"] = True
                win.destroy()
            PrimaryButton(buttons, t("Import"), ok, self.k).pack(side="left")
            ttk.Button(buttons, text=t("Cancel"), command=win.destroy).pack(side="left", padx=(px(8), 0))
            self.save_dialog_wait(win)
            return bool(answer)

        def save_import_saves(self):
            def go():
                source = self.ask_import_source()
                if not source:
                    return
                _d, root, backups = self.saves_paths()
                try:
                    plan = self.saves.plan_import(root, source)
                except self.saves.NeedsConfiguration as exc:
                    messagebox.showwarning(t("Import saves"), t(
                        "These saves do not say which configuration folder they belong to, and this PC has several. "
                        "Import the whole saves folder or the old data folder instead.") if exc.several else t(
                        "These saves do not say which configuration folder they belong to, and this PC has none yet. "
                        "Start the game once and let it save, then import again."))
                    return
                try:
                    if not self.confirm_import(plan):
                        return
                    before = self.saves.apply_import(root, backups, plan)
                finally:
                    self.saves.discard_import(plan)
                messagebox.showinfo(t("Saves"), t("Imported {n} save(s).", n=len(plan.items))
                                    + ("\n" + t("Previous state: {path}", path=before) if before else ""))
            self.guarded(go)

        def save_duplicate(self):
            def go():
                got = self.selected()
                if not got:
                    return
                from tkinter import simpledialog
                name = simpledialog.askstring(t("Duplicate"), t("Name of the copy (letters, digits, _ . -):"),
                                              initialvalue=got[0].name + "_copy")
                if name:
                    self.saves.duplicate(self.saves_paths()[1], got[0], name.strip())
            self.guarded(go)

        def save_delete(self):
            def go():
                got = self.selected()
                if got and messagebox.askyesno(t("Delete"), t(
                        "Delete {name}?\n\nIt is moved to the backups folder (save-backups, deleted), not erased.",
                        name=got[0].name)):
                    messagebox.showinfo(t("Saves"), t("Moved to {path}",
                                                      path=self.saves.delete(got[0], self.saves_paths()[2])))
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
                source = filedialog.askopenfilename(title=t("Blob file to import"))
                if source and messagebox.askyesno(t("Import"), t(
                        "Replace '{blob}' of {name} with this file?\n\nThe container is backed up first and the "
                        "change is written as a new version. The header blob is not changed: a size that no longer "
                        "matches it can make the title reject the save.", blob=got[1].name, name=got[0].name)):
                    _d, root, backups = self.saves_paths()
                    number, _saved = self.saves.import_blob(root, backups, got[0], got[1], source)
                    messagebox.showinfo(t("Saves"), t("Written as v{n}.", n=number))
            self.guarded(go)

        def save_view(self):
            got = self.selected(want_blob=True)
            if not got:
                return
            try:
                with open(got[1].path, "rb") as f:
                    data = f.read()
            except OSError as exc:
                messagebox.showerror(t("Saves"), str(exc))
                return
            window = tk.Toplevel(self.root)
            dark_window(window)
            window.title(t("{name} / {blob} (read only)", name=got[0].name, blob=got[1].name))
            window.configure(bg=BG)
            window.geometry(f"{self.px(820)}x{self.px(560)}")
            ttk.Label(window, text=self.saves.explain(self.saves.describe(data)), wraplength=self.px(780),
                      style="Muted.TLabel", justify="left").pack(anchor="w", padx=self.px(16),
                                                                 pady=(self.px(16), self.px(12)))
            box = tk.Text(window, bg=FIELD, fg=TEXT, relief="flat", highlightthickness=1, highlightbackground=LINE,
                          highlightcolor=LINE, padx=self.px(12), pady=self.px(8), selectbackground=RAISED,
                          inactiveselectbackground=RAISED, font=("Consolas" if WINDOWS else "monospace", 9))
            box.pack(fill="both", expand=True, padx=self.px(16), pady=(0, self.px(16)))
            box.insert("end", self.saves.hexdump(data) + "\n\nStrings:\n" + "\n".join(self.saves.strings(data)))
            box.configure(state="disabled")

        def save_open_backups(self):
            self.open(self.saves_paths()[2])

        # ---- Controls
        # The drawn keyboard, in key units: (the runtime's key name or None for a key it cannot read, its caption,
        # x, y, width, height). QWERTY captions: kbm.rs reads Windows virtual keys, so a letter is the key that types
        # it on the player's layout (on AZERTY, A is the key QWERTY calls Q); the page says so.
        KBM_BOARD = (
            [("Esc", "Esc", 0, 0, 1, 1)]
            + [(f"F{n}", f"F{n}", 2 + (n - 1) + 0.5 * ((n - 1) // 4), 0, 1, 1) for n in range(1, 13)]
            + [(None, "`", 0, 1.25, 1, 1)] + [(str(d % 10), str(d % 10), d, 1.25, 1, 1) for d in range(1, 11)]
            + [(None, "-", 11, 1.25, 1, 1), (None, "=", 12, 1.25, 1, 1), ("Backspace", "Backspace", 13, 1.25, 2, 1),
               ("Tab", "Tab", 0, 2.25, 1.5, 1)]
            + [(c, c, 1.5 + i, 2.25, 1, 1) for i, c in enumerate("QWERTYUIOP")]
            + [(None, "[", 11.5, 2.25, 1, 1), (None, "]", 12.5, 2.25, 1, 1), (None, "\\", 13.5, 2.25, 1.5, 1),
               ("CapsLock", "Caps", 0, 3.25, 1.75, 1)]
            + [(c, c, 1.75 + i, 3.25, 1, 1) for i, c in enumerate("ASDFGHJKL")]
            + [(None, ";", 10.75, 3.25, 1, 1), (None, "'", 11.75, 3.25, 1, 1),
               ("Enter", "Enter", 12.75, 3.25, 2.25, 1), ("LShift", "Shift", 0, 4.25, 2.25, 1)]
            + [(c, c, 2.25 + i, 4.25, 1, 1) for i, c in enumerate("ZXCVBNM")]
            + [(None, ",", 9.25, 4.25, 1, 1), (None, ".", 10.25, 4.25, 1, 1), (None, "/", 11.25, 4.25, 1, 1),
               ("RShift", "Shift", 12.25, 4.25, 2.75, 1),
               ("LCtrl", "Ctrl", 0, 5.25, 1.25, 1), (None, "Win", 1.25, 5.25, 1.25, 1),
               ("LAlt", "Alt", 2.5, 5.25, 1.25, 1), ("Space", "Space", 3.75, 5.25, 6.25, 1),
               ("RAlt", "Alt", 10, 5.25, 1.25, 1), (None, "Win", 11.25, 5.25, 1.25, 1),
               (None, "\u2261", 12.5, 5.25, 1.25, 1), ("RCtrl", "Ctrl", 13.75, 5.25, 1.25, 1),
               (None, "PrtSc", 15.5, 0, 1, 1), (None, "ScrLk", 16.5, 0, 1, 1), (None, "Pause", 17.5, 0, 1, 1),
               ("Insert", "Ins", 15.5, 1.25, 1, 1), ("Home", "Home", 16.5, 1.25, 1, 1),
               ("PageUp", "PgUp", 17.5, 1.25, 1, 1), ("Delete", "Del", 15.5, 2.25, 1, 1),
               ("End", "End", 16.5, 2.25, 1, 1), ("PageDown", "PgDn", 17.5, 2.25, 1, 1),
               ("Up", "\u2191", 16.5, 4.25, 1, 1), ("Left", "\u2190", 15.5, 5.25, 1, 1),
               ("Down", "\u2193", 16.5, 5.25, 1, 1), ("Right", "\u2192", 17.5, 5.25, 1, 1),
               (None, "Num", 18.75, 1.25, 1, 1), (None, "/", 19.75, 1.25, 1, 1), (None, "*", 20.75, 1.25, 1, 1),
               (None, "-", 21.75, 1.25, 1, 1), (None, "+", 21.75, 2.25, 1, 2),
               ("Enter", "Enter", 21.75, 4.25, 1, 2), ("Numpad0", "0", 18.75, 5.25, 2, 1),
               (None, ".", 20.75, 5.25, 1, 1)]
            + [(f"Numpad{n}", str(n), 18.75 + (n - 1) % 3, 4.25 - (n - 1) // 3, 1, 1) for n in range(1, 10)])
        KBM_BOARD_W, KBM_BOARD_H = 26.6, 6.3        # the keyboard and the mouse beside it, in key units
        KBM_MOUSE = (23.35, 0.55, 3.2, 5.7)         # x, y, width, height
        # One muted colour per group, from the launcher's palette: violet, pink, green, amber.
        KBM_COLOURS = {"move": VIOLET, "fight": PINK, "around": OK, "phone": WARN}

        def build_controls(self):
            """The Controls page: a drawn keyboard and mouse showing what each key does on foot or in a vehicle (the
            two tables of kbm.rs), the actions listed by group with their keys, Undo and Default layout, and the
            mouse's look speed. Clicking an action's key (or + to add one, or a key on the keyboard) and pressing the
            new key binds it; Esc cancels. Every change is written to settings["kbm_binds"] as LEONIDA_KBM_BINDS
            (only what differs from kbm.rs's defaults) and saved at once."""
            px = self.px
            page = self.pages["Controls"]
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            inner = self.scrolled(page, "Controls", hide_bar=True)
            inner.columnconfigure(0, weight=1)
            head = tk.Frame(inner, bg=BG)
            head.grid(row=0, column=0, sticky="ew", padx=px(24), pady=(px(14), px(8)))
            tk.Label(head, text=t("Controls"), bg=BG, fg=TEXT, font=("Segoe UI Semibold", 16), anchor="w",
                     padx=0).pack(fill="x")
            tk.Label(head, text=t("Keyboard and mouse keys of the DX12 runtime, on foot and in a vehicle. Saved at "
                                  "once; they apply at the next PLAY."), bg=BG, fg=MUTED, font=("Segoe UI", 9),
                     anchor="w", padx=0).pack(fill="x")
            if "kbm_binds" not in self.vars:
                self.vars["kbm_binds"] = tk.StringVar(value=self.settings.get("kbm_binds", ""))
            self.kbm = KbmEditor(self.vars["kbm_binds"].get())
            self.kbm_table = tk.StringVar(value="foot")
            self.kbm_listening = None    # (action, the key it replaces or None) while waiting for a key
            self.kbm_pick = None         # a free key clicked on the keyboard, waiting for its action
            self.kbm_hover = None
            self.kbm_pulse = False
            self.kbm_saved_tab = None

            board = tk.Frame(inner, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            board.grid(row=1, column=0, sticky="ew", padx=px(24), pady=(0, px(8)))
            board.columnconfigure(0, weight=1)
            strip = tk.Frame(board, bg=PANEL2)
            strip.grid(row=0, column=0, sticky="ew")
            strip.columnconfigure(1, weight=1)
            Segmented(strip, self.kbm_table, [("foot", t("On foot")), ("vehicle", t("In a vehicle"))],
                      self.k).grid(row=0, column=0, sticky="w", padx=px(12), pady=px(6))
            self.kbm_hint = tk.Label(strip, text="", bg=PANEL2, fg=MUTED, font=("Segoe UI", 9), anchor="w",
                                     padx=px(12))
            self.kbm_hint.grid(row=0, column=1, sticky="ew")
            self.kbm_undo = QuietButton(strip, t("Undo"), self.kbm_do_undo, self.k)
            self.kbm_undo.grid(row=0, column=2, sticky="e", padx=(0, px(8)))
            self.kbm_reset_button = QuietButton(strip, t("Default layout"), self.kbm_do_reset, self.k)
            self.kbm_reset_button.grid(row=0, column=3, sticky="e", padx=(0, px(12)))
            Tip([self.kbm_reset_button], t("Back to the runtime's own layout (GTA V's PC keys). Undo brings yours "
                                           "back."), self.k)
            self.kbm_canvas = tk.Canvas(board, bg=PANEL, highlightthickness=0, height=px(KBM_BOARD_MAX_H))
            self.kbm_canvas.grid(row=1, column=0, sticky="ew", padx=px(16), pady=(px(8), px(2)))
            self.kbm_canvas.bind("<Configure>", lambda _e: self.kbm_draw())
            self.kbm_canvas.tag_bind("key", "<Enter>", self.kbm_key_enter)
            self.kbm_canvas.tag_bind("key", "<Leave>", self.kbm_key_leave)
            self.kbm_canvas.tag_bind("key", "<ButtonPress-1>", self.kbm_key_click)
            self.kbm_canvas.tag_bind("key", "<ButtonPress-3>", self.kbm_key_click)
            self.kbm_canvas.tag_bind("wheel", "<Enter>", lambda _e: self.kbm_status.configure(
                text=t("The wheel and the middle button cannot be bound: the runtime reads the left and right "
                       "buttons only."), fg=MUTED))
            self.kbm_canvas.tag_bind("wheel", "<Leave>", lambda _e: self.kbm_status.configure(text=""))
            # Under the drawing, on one line: what the pointer is on (or the last change) and the mouse's look
            # speed and inversion. The groups' colours are the lists' own titles: no legend.
            foot = tk.Frame(board, bg=PANEL)
            foot.grid(row=2, column=0, sticky="ew", padx=px(16), pady=(0, px(6)))
            foot.columnconfigure(0, weight=1)
            self.kbm_status = tk.Label(foot, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w",
                                       justify="left", padx=0, wraplength=px(420))
            self.kbm_status.grid(row=0, column=0, sticky="ew")
            tk.Label(foot, text=t("Mouse look speed"), bg=PANEL, fg=TEXT, font=("Segoe UI", 9), anchor="e",
                     padx=0).grid(row=0, column=1, sticky="e", padx=(px(12), px(8)))
            self.vars["mouse_speed"] = tk.StringVar(value=self.settings.get("mouse_speed", ""))
            self.kbm_speed = Slider(foot, mouse_speed_value(self.vars["mouse_speed"].get()), MOUSE_SPEED_RANGE,
                                    self.kbm_speed_changed, self.k, length=150)
            self.kbm_speed.grid(row=0, column=2, sticky="e")
            self.kbm_speed_label = tk.Label(foot, text="", bg=PANEL, fg=TEXT, font=("Consolas", 9), width=6,
                                            anchor="w", padx=px(6))
            self.kbm_speed_label.grid(row=0, column=3, sticky="e")
            Tip([self.kbm_speed], t("How fast the mouse turns the camera (LEONIDA_MOUSE_SENSITIVITY; 1 is the "
                                    "runtime's own). Double-click: back to 1."), self.k)
            tk.Label(foot, text=t("Invert up and down"), bg=PANEL, fg=TEXT, font=("Segoe UI", 9), anchor="e",
                     padx=0).grid(row=0, column=4, sticky="e", padx=(px(12), px(8)))
            self.vars["mouse_invert_y"] = tk.BooleanVar(value=bool(self.settings.get("mouse_invert_y")))
            Toggle(foot, self.vars["mouse_invert_y"], self.k).grid(row=0, column=5, sticky="e")
            self.vars["mouse_invert_y"].trace_add("write", lambda *_: self.kbm_store())
            self.kbm_speed_shown()

            lists = tk.Frame(inner, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            lists.grid(row=2, column=0, sticky="ew", padx=px(24), pady=(0, px(6)))
            self.kbm_columns = []
            for _group in KBM_GROUPS:
                column = tk.Frame(lists, bg=PANEL)
                column.columnconfigure(0, weight=1)
                self.kbm_columns.append(column)
            self.kbm_across = 0
            self.kbm_arrange(lists, 0)
            lists.bind("<Configure>", lambda e: self.kbm_arrange(lists, e.width))

            notes = tk.Frame(inner, bg=BG)
            notes.grid(row=3, column=0, sticky="ew", padx=px(24), pady=(0, px(8)))
            self.kbm_note = tk.Label(notes, text="", bg=BG, fg=WARN, anchor="w", justify="left",
                                     font=("Segoe UI", 9), padx=0)
            self.kbm_kept = tk.Label(notes, text="", bg=BG, fg=WARN, anchor="w", justify="left",
                                     font=("Segoe UI", 9), padx=0)
            caption = tk.Label(notes, text=t("Keys are Windows' virtual keys: a letter is the key that types it on "
                                             "your layout (drawn here as QWERTY). F1, F3, F4, F8, F9, Alt and Caps "
                                             "Lock are the runtime's own; dimmed keys cannot be read. Right-click a "
                                             "key to free it."),
                               bg=BG, fg=FAINT, anchor="w", justify="left", font=("Segoe UI", 8), padx=0,
                               wraplength=px(820))
            caption.pack(fill="x")
            self.kbm_caption_line = caption
            caption.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(px(200), e.width - 4)))
            self.kbm_table.trace_add("write", lambda *_: self.kbm_changed_table())
            self.kbm_render()

        # ---- the page's state, drawn

        def kbm_render(self):
            """Everything that shows the layout: the keyboard, the lists, the hint, Undo."""
            self.kbm_draw()
            self.kbm_lists()
            self.kbm_show_hint()
            self.kbm_undo.set_enabled(bool(self.kbm.history))
            kept = ";".join(self.kbm.kept)
            self.kbm_line(self.kbm_kept, t("Kept as saved (the page cannot read it): {entries}", entries=kept)
                          if kept else "")

        def kbm_line(self, label, text):
            """A warning line above the page's note, shown only while it has a text."""
            label.configure(text=text)
            if text and not label.winfo_ismapped():
                label.pack(fill="x", before=self.kbm_caption_line)
            elif not text:
                label.pack_forget()

        def kbm_show_hint(self):
            if self.kbm_listening:
                action, replace = self.kbm_listening
                name = self.kbm_name(action)
                text = (t("Press the new key for {action} (in place of {key}). Esc cancels.", action=name,
                          key=self.kbm_caption(replace)) if replace
                        else t("Press a key for {action}, or click one on the keyboard. Esc cancels.", action=name))
                self.kbm_hint.configure(text=text, fg=TEXT)
            elif self.kbm_pick:
                self.kbm_hint.configure(text=t("Now click the action {key} should do. Esc cancels.",
                                               key=self.kbm_caption(self.kbm_pick)), fg=TEXT)
            else:
                self.kbm_hint.configure(text=t("Click an action or a key, then press its new key."), fg=MUTED)

        def kbm_name(self, action):
            meaning = kbm_meaning(self.kbm_table.get(), action)
            return t(meaning[1]) if meaning else action

        def kbm_caption(self, key):
            names = {"MouseLeft": t("Left button"), "MouseRight": t("Right button"), "LShift": t("Left Shift"),
                     "RShift": t("Right Shift"), "LCtrl": t("Left Ctrl"), "RCtrl": t("Right Ctrl"),
                     "Up": "\u2191", "Down": "\u2193", "Left": "\u2190", "Right": "\u2192"}
            if key in names:
                return names[key]
            if key and key.startswith("Numpad"):
                return t("Num {n}", n=key[6:])
            return key or ""

        def kbm_chip_caption(self, key):
            """A key's caption on a chip of the lists: short, the full name being on the keyboard and its hover."""
            short = {"MouseLeft": t("L click"), "MouseRight": t("R click"), "LShift": "Shift", "RShift": "R Shift",
                     "LCtrl": "Ctrl", "RCtrl": "R Ctrl", "Backspace": "\u232b", "PageUp": "PgUp",
                     "PageDown": "PgDn", "Insert": "Ins", "Delete": "Del"}
            if key in short:
                return short[key]
            if key.startswith("Numpad"):
                return t("Num {n}", n=key[6:])
            return self.kbm_caption(key)

        def kbm_face(self, meaning, key):
            """(face, edge, ink, accent) of a key: tinted by its action's group, plain when free, dark when the
            runtime keeps it or cannot read it; lighter under the pointer."""
            if meaning:
                colour = self.KBM_COLOURS[meaning[2]]
                face, edge, ink, accent = (blend(colour, PANEL2, 0.74), blend(colour, PANEL2, 0.35), TEXT,
                                           blend(colour, "#ffffff", 0.35))
            elif key and key not in KBM_RESERVED:
                face, edge, ink, accent = "#232036", "#34304a", MUTED, MUTED
            else:
                face, edge, ink, accent = "#18161f", "#221f2e", "#4f4b63", "#4f4b63"
            if key and key == self.kbm_hover and key not in KBM_RESERVED:
                face, edge = blend(face, "#ffffff", 0.08), blend(edge, "#ffffff", 0.25)
            return face, edge, ink, accent

        def kbm_draw(self):
            canvas = getattr(self, "kbm_canvas", None)
            if canvas is None:
                return
            canvas.delete("all")
            width = canvas.winfo_width()
            if width < 50:
                return
            u = kbm_key_unit(width, self.px(KBM_BOARD_MAX_H), self.KBM_BOARD_W, self.KBM_BOARD_H)
            height = int(u * self.KBM_BOARD_H) + 4
            if abs(int(canvas.cget("height")) - height) > 2:
                canvas.configure(height=height)
            # Narrower than the canvas when the height limits it: centred.
            left = max(0.0, (width - u * self.KBM_BOARD_W) / 2)
            table = self.kbm_table.get()
            layout = self.kbm.layout
            marked = (self.kbm_listening[1] if self.kbm_listening else None) or self.kbm_pick
            gap = max(2, u * 0.08)
            radius = max(3, int(u * 0.16))
            small = ("Segoe UI", -max(10, int(u * 0.3)))
            label_font = ("Segoe UI Semibold", -max(10, int(u * 0.28)))
            icon_font = ("Segoe UI Symbol", -max(12, int(u * 0.44)))
            import tkinter.font as tkfont
            measure = tkfont.Font(root=canvas, font=label_font).measure
            seen = set()
            for key, caption, x, y, w, h in self.KBM_BOARD:
                x0, y0 = left + x * u + gap / 2, y * u + gap / 2 + 2
                x1, y1 = left + (x + w) * u - gap / 2, (y + h) * u - gap / 2
                tags = ("key", f"id={key}") if key else ()
                actions = kbm_actions(layout, table, key) if key else []
                meaning = kbm_meaning(table, actions[0]) if actions else None
                face, edge, ink, accent = self.kbm_face(meaning, key)
                # A keycap: a darker base under a face lifted by two pixels.
                round_rect(canvas, x0, y0, x1, y1 + 2, radius, fill=blend(face, "#000000", 0.35), outline="",
                           tags=tags)
                round_rect(canvas, x0, y0, x1, y1, radius, fill=face, outline=edge, width=1, tags=tags)
                if meaning:
                    canvas.create_line(x0 + radius, y1 - 2, x1 - radius, y1 - 2, fill=self.KBM_COLOURS[meaning[2]],
                                       width=2, capstyle="round", tags=tags)
                if key and key == marked:
                    round_rect(canvas, x0 - 1, y0 - 1, x1 + 1, y1 + 1, radius + 1, fill="",
                               outline=PINK if self.kbm_pulse else VIOLET, width=2, tags=tags + ("pulse",))
                canvas.create_text(x0 + u * 0.12, y0 + u * 0.08, text=caption, anchor="nw", fill=ink, font=small,
                                   tags=tags)
                if key in KBM_RESERVED:
                    canvas.create_text(x1 - u * 0.12, y1 - u * 0.1, text="\u2298", anchor="se", fill="#5c5873",
                                       font=small, tags=tags)
                if meaning:
                    room = (x1 - x0) - measure(caption) - u * 0.5
                    if w >= 2.2 and key not in seen and measure(t(meaning[1])) <= room:
                        canvas.create_text(x1 - u * 0.14, y1 - u * 0.12, text=t(meaning[1]), anchor="se",
                                           fill=accent, font=label_font, tags=tags)
                        canvas.create_text(x0 + u * 0.14, y1 - u * 0.06, text=meaning[3], anchor="sw", fill=accent,
                                           font=icon_font, tags=tags)
                    else:
                        canvas.create_text((x0 + x1) / 2 + u * 0.1, y1 - u * 0.06, text=meaning[3], anchor="s",
                                           fill=accent, font=icon_font, tags=tags)
                if key:
                    seen.add(key)
            self.kbm_draw_mouse(canvas, u, left, table, layout, marked, small, label_font, icon_font)

        def kbm_draw_mouse(self, canvas, u, left, table, layout, marked, small, label_font, icon_font):
            mx, my, mw, mh = self.KBM_MOUSE
            x0, y0, x1, y1 = left + mx * u, my * u + 2, left + (mx + mw) * u, (my + mh) * u
            split = y0 + (y1 - y0) * 0.44
            middle = (x0 + x1) / 2
            r = int(mw * u * 0.47)
            round_rect(canvas, x0, y0 + 3, x1, y1 + 3, r, fill="#0f0d17", outline="")
            round_rect(canvas, x0, y0, x1, y1, r, fill="#1d1a2b", outline="#34304a", width=1)
            for key, side in (("MouseLeft", -1), ("MouseRight", 1)):
                actions = kbm_actions(layout, table, key)
                meaning = kbm_meaning(table, actions[0]) if actions else None
                face, edge, _ink, accent = self.kbm_face(meaning, key)
                inner_x = middle + side * u * 0.05
                outer_x = x0 + u * 0.1 if side < 0 else x1 - u * 0.1
                top = y0 + u * 0.1
                bend = (x1 - x0) * 0.36
                # A button: square at the middle and at the split, round at its outer top corner.
                points = (inner_x, split, inner_x, split, inner_x, top, inner_x, top, outer_x - side * bend, top,
                          outer_x, top + bend, outer_x, split, outer_x, split)
                tags = ("key", f"id={key}")
                canvas.create_polygon(points, smooth=True, fill=face, outline=edge, tags=tags)
                if key == marked:
                    canvas.create_polygon(points, smooth=True, fill="", width=2,
                                          outline=PINK if self.kbm_pulse else VIOLET, tags=tags + ("pulse",))
                cx, cy = (inner_x + outer_x) / 2, (top + split) / 2 + u * 0.15
                span = abs(outer_x - inner_x) - 6
                if meaning:
                    canvas.create_text(cx, cy - u * 0.25, text=meaning[3], fill=accent, font=icon_font, tags=tags)
                    canvas.create_text(cx, cy + u * 0.3, text=t(meaning[1]), fill=accent, font=label_font,
                                       width=span, justify="center", tags=tags)
                else:
                    canvas.create_text(cx, cy, text=self.kbm_caption(key), fill=MUTED, font=small, width=span,
                                       justify="center", tags=tags)
            # The wheel and the middle button: drawn, not bound (kbm.rs reads the left and right buttons only).
            round_rect(canvas, middle - u * 0.15, y0 + u * 0.5, middle + u * 0.15, y0 + u * 1.3, int(u * 0.14),
                       fill="#2b2740", outline="#3d3856", tags=("wheel",))
            canvas.create_text(middle, (split + y1) / 2, text="\u25ce\n" + t("Moving the mouse turns the camera"),
                               fill=FAINT, font=small, width=(x1 - x0) - u * 0.5, justify="center")

        def kbm_arrange(self, lists, width):
            """The four groups side by side in a wide window, two by two otherwise (each row keeps its keys on
            its line)."""
            px = self.px
            across = 4 if width >= px(800) else 2
            if across == self.kbm_across:
                return
            self.kbm_across = across
            for index in range(4):
                lists.columnconfigure(index, weight=1 if index < across else 0, uniform="kbm" if index < across else "")
            for index, column in enumerate(self.kbm_columns):
                spot = index % across
                column.grid(row=index // across, column=spot, sticky="nsew",
                            padx=(px(14) if spot == 0 else px(10), px(14) if spot == across - 1 else px(10)),
                            pady=(px(8), px(6)))
            if width:
                self.root.after(1, self.kbm_lists)

        def kbm_lists(self):
            """The actions of the table by group, each with its keys as chips, + to add one."""
            if getattr(self, "kbm_listing", False):
                # Asked again while a row measures itself (update_idletasks runs the window's idle work).
                self.root.after(20, self.kbm_lists)
                return
            self.kbm_listing = True
            try:
                self.kbm_fill_lists()
            finally:
                self.kbm_listing = False

        def kbm_fill_lists(self):
            px = self.px
            table = self.kbm_table.get()
            for column in self.kbm_columns:
                for child in column.winfo_children():
                    child.destroy()
            for column, group in zip(self.kbm_columns, KBM_GROUPS):
                colour = self.KBM_COLOURS[group]
                tk.Label(column, text=t(KBM_GROUP_NAMES[group]), bg=PANEL, fg=blend(colour, "#ffffff", 0.25),
                         font=("Segoe UI Semibold", 10), anchor="w", padx=px(4)).grid(row=0, column=0, sticky="ew",
                                                                                      pady=(0, px(2)))
                rows = [m for m in KBM_MEANINGS[table] if m[2] == group]
                for index, (action, short, _group, icon) in enumerate(rows):
                    self.kbm_row(column, index + 1, table, action, t(short), icon, colour)

        def kbm_row(self, column, row, table, action, name, icon, colour):
            px = self.px
            chosen = bool(self.kbm_listening and self.kbm_listening[0] == action)
            adding = chosen and not self.kbm_listening[1]
            base = blend(VIOLET, PANEL, 0.82) if chosen else PANEL
            line = tk.Frame(column, bg=base, cursor="hand2")
            line.grid(row=row, column=0, sticky="ew", pady=(0, px(1)))
            line.columnconfigure(2, weight=1)
            mark = tk.Label(line, text=icon, bg=base, fg=blend(colour, "#ffffff", 0.2), font=("Segoe UI Symbol", 10),
                            width=2, padx=0)
            mark.grid(row=0, column=0, sticky="w", padx=(px(4), px(2)), pady=px(1))
            label = tk.Label(line, text=name, bg=base, fg=TEXT, font=("Segoe UI", 9), anchor="w", padx=0)
            label.grid(row=0, column=1, sticky="w")
            pad = tk.Frame(line, bg=base, width=px(4))
            pad.grid(row=0, column=2, sticky="ew")
            Tip([label], t("The pad input it gives the game: {input}. Click to change its key.", input=action), self.k)
            chips = tk.Frame(line, bg=base)
            chips.grid(row=0, column=3, sticky="e", padx=(px(4), 0))
            parts = [line, mark, label, pad, chips]
            keys = kbm_keys(self.kbm.layout, table, action)
            for key in keys:
                chip = self.kbm_chip(chips, key, base, colour, chosen and self.kbm_listening[1] == key)
                chip.pack(side="left", padx=(px(2), 0))
                chip.bind("<Button-1>", lambda _e, k=key: self.kbm_on_row(action, 1, lambda: self.kbm_start(action, k)))
                chip.bind("<Button-3>", lambda _e, k=key: self.kbm_on_row(action, 3, lambda: self.kbm_free(action, k)))
                parts.append(chip)
            plus = tk.Label(line, text="\u2026" if adding else "+", bg=base, fg=PINK if adding else FAINT,
                            font=("Segoe UI Semibold", 10), padx=px(6), cursor="hand2")
            plus.grid(row=0, column=4, sticky="e")
            plus.bind("<Button-1>", lambda _e: self.kbm_on_row(action, 1, lambda: self.kbm_start(action, None)))
            parts.append(plus)
            # A long name (or a language's) with several keys: the keys go on a line of their own under it.
            line.update_idletasks()
            if not line.winfo_exists():
                return
            room = column.winfo_width() if column.winfo_width() > 1 else px(220)
            if line.winfo_reqwidth() > room:
                chips.grid_configure(row=1, column=1, columnspan=3, sticky="w", padx=0, pady=(0, px(2)))

            def hover(inside):
                if chosen:
                    return
                shade = blend(PANEL2, "#ffffff", 0.03) if inside else PANEL
                for part in parts:
                    part.configure(bg=shade)
            for part in parts:
                part.bind("<Enter>", lambda _e: hover(True), add="+")
                part.bind("<Leave>", lambda _e: hover(False), add="+")
            for part in (line, mark, label, pad, chips):
                part.bind("<Button-1>", lambda _e: self.kbm_on_row(action, 1, lambda: self.kbm_row_click(action)))
                part.bind("<Button-3>", lambda _e: self.kbm_on_row(action, 3, lambda: None))

        def kbm_chip(self, parent, key, bg, colour, listening):
            """A key as a small rounded cap: its caption on the group's tint."""
            import tkinter.font as tkfont
            font = tkfont.Font(family="Segoe UI Semibold", size=8)
            text = self.kbm_chip_caption(key)
            w = max(int(19 * self.k), font.measure(text) + int(9 * self.k))
            h = int(17 * self.k)
            chip = tk.Canvas(parent, width=w + 2, height=h + 3, bg=bg, highlightthickness=0, cursor="hand2")
            face = blend(colour, PANEL2, 0.72)
            round_rect(chip, 1, 3, w, h + 2, int(4 * self.k), fill=blend(face, "#000000", 0.35), outline="")
            round_rect(chip, 1, 1, w, h, int(4 * self.k), fill=face,
                       outline=(PINK if self.kbm_pulse else VIOLET) if listening else blend(colour, PANEL2, 0.4),
                       width=2 if listening else 1, tags=("pulse",) if listening else ())
            chip.create_text(w // 2 + 1, h // 2 + 1, text=text, fill=TEXT, font=font)
            return chip

        # ---- clicks and keys

        def kbm_on_row(self, action, button, otherwise):
            """A mouse button on an action's row: while that action waits for its key, the button is the key (left
            or right); otherwise `otherwise` runs."""
            if self.kbm_listening and self.kbm_listening[0] == action:
                _action, replace = self.kbm_stop()
                self.kbm_apply_bind(action, "MouseLeft" if button == 1 else "MouseRight", replace)
            else:
                otherwise()
            return "break"

        def kbm_row_click(self, action):
            """An action clicked: with a free key picked on the keyboard, that key is bound to it; otherwise its
            first key is replaced (or one added when it has none)."""
            if self.kbm_pick:
                key, self.kbm_pick = self.kbm_pick, None
                self.kbm_apply_bind(action, key, None)
                return
            keys = kbm_keys(self.kbm.layout, self.kbm_table.get(), action)
            self.kbm_start(action, keys[0] if keys else None)

        def kbm_key_click(self, event):
            key = self.kbm_event_key()
            if key is None:
                return "break"
            table = self.kbm_table.get()
            if key in KBM_RESERVED:
                self.kbm_status.configure(text=t("{key} is the runtime's own key: it cannot be bound.",
                                                 key=self.kbm_caption(key)), fg=WARN)
                return "break"
            if self.kbm_listening:
                action, replace = self.kbm_stop()
                self.kbm_apply_bind(action, key, replace)
                return "break"
            actions = kbm_actions(self.kbm.layout, table, key)
            if getattr(event, "num", 1) == 3:
                if actions:
                    self.kbm_free(actions[0], key)
                return "break"
            if actions:
                self.kbm_start(actions[0], key)
            else:
                self.kbm_pick = None if self.kbm_pick == key else key
                self.kbm_render()
                self.kbm_pulse_step()
                if self.kbm_pick:
                    self.root.after(150, self.kbm_listen)
            return "break"

        def kbm_event_key(self):
            for tag in self.kbm_canvas.gettags("current"):
                if tag.startswith("id="):
                    return tag[3:]
            return None

        def kbm_key_enter(self, _event):
            key = self.kbm_event_key()
            if key == self.kbm_hover:
                return
            self.kbm_hover = key
            self.kbm_draw()
            if key in KBM_RESERVED:
                self.kbm_status.configure(text=t("{key} is the runtime's own key: it cannot be bound.",
                                                 key=self.kbm_caption(key)), fg=MUTED)
                return
            actions = kbm_actions(self.kbm.layout, self.kbm_table.get(), key) if key else []
            if actions:
                names = ", ".join(f"{self.kbm_name(a)} ({a})" for a in actions)
                self.kbm_status.configure(text=f"{self.kbm_caption(key)}: {names}", fg=TEXT)
            elif key:
                self.kbm_status.configure(text=t("{key}: free", key=self.kbm_caption(key)), fg=MUTED)

        def kbm_key_leave(self, _event):
            if self.kbm_hover is not None:
                self.kbm_hover = None
                self.kbm_draw()
            self.kbm_status.configure(text="")

        def kbm_start(self, action, replace):
            """Waits for the key `action` gets (in place of `replace`, or added): the next key pressed, a mouse
            button clicked on the action's row, or a key clicked on the drawn keyboard or mouse."""
            self.kbm_stop()
            self.kbm_pick = None
            self.kbm_listening = (action, replace)
            self.kbm_status.configure(text="")
            self.kbm_render()
            self.kbm_pulse_step()
            # After this click's own release, so the click that started it is not taken as a key.
            self.root.after(150, self.kbm_listen)

        def kbm_listen(self):
            if not (self.kbm_listening or self.kbm_pick):
                return
            self.root.bind_all("<KeyPress>", self.kbm_caught)
            # Tab moves the focus through the window's own binding: held back while a key is awaited.
            if self.kbm_saved_tab is None:
                self.kbm_saved_tab = self.root.bind_all("<Tab>") or ""
            self.root.bind_all("<Tab>", self.kbm_caught)
            self.root.bind_all("<ButtonPress-1>", self.kbm_click_elsewhere)
            self.root.bind_all("<ButtonPress-3>", self.kbm_click_elsewhere)

        def kbm_stop(self):
            was = self.kbm_listening
            self.kbm_listening = None
            for sequence in ("<KeyPress>", "<ButtonPress-1>", "<ButtonPress-3>"):
                self.root.unbind_all(sequence)
            if self.kbm_saved_tab is not None:
                self.root.unbind_all("<Tab>")
                if self.kbm_saved_tab:
                    self.root.bind_all("<Tab>", self.kbm_saved_tab)
                self.kbm_saved_tab = None
            return was

        def kbm_pulse_step(self):
            """The key being changed blinks between violet and pink while the page waits for its new key."""
            if not (self.kbm_listening or self.kbm_pick):
                self.kbm_pulse = False
                return
            if getattr(self, "kbm_pulsing", False):
                return
            self.kbm_pulsing = True

            def step():
                if not (self.kbm_listening or self.kbm_pick):
                    self.kbm_pulsing = self.kbm_pulse = False
                    return
                self.kbm_pulse = not self.kbm_pulse
                colour = PINK if self.kbm_pulse else VIOLET
                try:
                    self.kbm_canvas.itemconfigure("pulse", outline=colour)
                    for column in self.kbm_columns:
                        self.kbm_pulse_chips(column, colour)
                except tk.TclError:
                    self.kbm_pulsing = False
                    return
                self.root.after(420, step)
            self.root.after(420, step)

        def kbm_pulse_chips(self, widget, colour):
            if isinstance(widget, tk.Canvas):
                widget.itemconfigure("pulse", outline=colour)
            for child in widget.winfo_children():
                self.kbm_pulse_chips(child, colour)

        def kbm_click_elsewhere(self, event):
            """A mouse button while a key is awaited: the drawn keyboard and mouse and the action's own row take it
            themselves (kbm_key_click, kbm_on_row); anywhere else, the wait ends."""
            widget = event.widget
            if widget is self.kbm_canvas:
                return None
            self.kbm_cancel()
            return None

        def kbm_caught(self, event):
            if not (self.kbm_listening or self.kbm_pick):
                return "break"
            if event.keysym == "Escape":
                self.kbm_cancel()
                return "break"
            if not self.kbm_listening:
                return "break"
            name = kbm_key_of_event(event.keysym)
            if name is None or name in KBM_RESERVED:
                self.kbm_status.configure(text=t("{key} cannot be bound: it is the runtime's own key or one it "
                                                 "cannot read. Press another.", key=name or event.keysym or "?"),
                                          fg=WARN)
                return "break"
            action, replace = self.kbm_stop()
            self.kbm_apply_bind(action, name, replace)
            return "break"

        def kbm_cancel(self):
            self.kbm_stop()
            self.kbm_pick = None
            self.kbm_render()

        def kbm_apply_bind(self, action, key, replace):
            table = self.kbm_table.get()
            try:
                done = self.kbm.bind(table, action, key, replace)
            except ValueError:
                self.kbm_status.configure(text=t("{key} cannot be bound: it is the runtime's own key or one it "
                                                 "cannot read. Press another.", key=key), fg=WARN)
                self.kbm_render()
                return
            name = self.kbm_caption(kbm_key_name(key) or key)
            notes = []
            for other in done["swapped"]:
                notes.append(t("{key} was on {action}: swapped, {action} now has {old}.", key=name,
                               action=self.kbm_name(other), old=self.kbm_caption(replace)))
            for other in done["taken"]:
                if kbm_keys(self.kbm.layout, table, other):
                    notes.append(t("{key} was on {action}: moved here.", key=name, action=self.kbm_name(other)))
                else:
                    notes.append(t("{key} was on {action}: moved here, {action} has no key now.", key=name,
                                   action=self.kbm_name(other)))
            self.kbm_status.configure(text=" ".join(notes), fg=WARN if notes else MUTED)
            if done["changed"]:
                self.kbm_store()
            self.kbm_render()

        def kbm_free(self, action, key):
            self.kbm_stop()
            if self.kbm.unbind(self.kbm_table.get(), action, key):
                self.kbm_status.configure(text=t("{key} is free now.", key=self.kbm_caption(key)), fg=MUTED)
                self.kbm_store()
            self.kbm_render()

        def kbm_do_undo(self):
            self.kbm_cancel()
            if self.kbm.undo():
                self.kbm_status.configure(text=t("Last change undone."), fg=MUTED)
                self.kbm_store()
            self.kbm_render()

        def kbm_do_reset(self):
            self.kbm_cancel()
            if self.kbm.reset():
                self.kbm_status.configure(text=t("Default layout back. Undo brings yours back."), fg=MUTED)
                self.kbm_store()
            self.kbm_render()

        def kbm_changed_table(self):
            self.kbm_stop()
            self.kbm_pick = None
            self.kbm_hover = None
            self.kbm_status.configure(text="")
            self.kbm_render()

        def kbm_speed_changed(self, value):
            self.vars["mouse_speed"].set(mouse_speed_text(value))
            self.kbm_speed_shown()
            self.kbm_store()

        def kbm_speed_shown(self):
            value = mouse_speed_value(self.vars["mouse_speed"].get())
            self.kbm_speed_label.configure(text=f"{value:.2f}\u00d7")

        def kbm_store(self):
            """Writes the layout to kbm_binds (only what differs from kbm.rs's defaults) and saves the settings: the
            page has no Save button."""
            self.vars["kbm_binds"].set(self.kbm.text())
            self.collect_settings()
            try:
                save_settings(self.settings)
            except OSError as exc:
                self.kbm_status.configure(text=t("Could not save: {error}", error=exc), fg=DANGER)
            self.refresh_hint()
            self.refresh_controls_note()

        def refresh_controls_note(self):
            note = getattr(self, "kbm_note", None)
            if note is None:
                return
            typed = "LEONIDA_KBM_BINDS" in parse_advanced(self.settings.get("advanced", ""))[0]
            self.kbm_line(note, t("LEONIDA_KBM_BINDS is also in Settings' advanced options: that one wins at PLAY.")
                          if typed else "")

        # ---- Tools
        def build_tools(self):
            px = self.px
            page = self.pages["Tools"]
            inner = ttk.Frame(page, padding=(px(28), px(22)))
            inner.grid(row=0, column=0, sticky="nsew")
            ttk.Label(inner, text=t("Tools"), font=("Segoe UI Semibold", 20)).grid(row=0, column=0, columnspan=2,
                                                                                   sticky="w", pady=(0, px(16)))
            items = ((t("Update Mandy"), t("git pull, then a rebuild if the runtime changed"), self.update),
                     (t("Fetch NVIDIA DLSS files"), t("Downloads about 70 MB from NVIDIA's GitHub, once"),
                      self.fetch_dlss),
                     (t("Fetch AMD FidelityFX files"), t("Downloads about 29 MB from AMD's GitHub, once (FSR 3)"),
                      self.fetch_fidelityfx),
                     (t("Rebuild the runtime"), t("d3d12\\scripts\\build-nvidia.ps1 (a few minutes)"), self.rebuild),
                     (t("Install build tools"),
                      t("Rust and the C++ Build Tools the runtime is built with, with winget (about 5 GB)"),
                      self.install_build_tools),
                     (t("Create desktop shortcut"), t("A \"Mandy\" shortcut that starts this launcher"),
                      self.create_shortcut),
                     (t("Run in diagnostic mode"), t("PLAY with a log file and crash tracing, then the logs folder"),
                      self.play_diagnostic),
                     (t("Copy my info"), t("Your card, driver, Mandy version and options, to paste in a report"),
                      self.copy_info),
                     (t("Copy info for a bug report"),
                      t("Version, card, settings and the last errors of the newest log, to paste in a report"),
                      self.copy_report),
                     (t("Clear shader cache"), t("Deletes the shaders and pipelines made so far; your saves stay"),
                      self.clear_cache),
                     (t("Check game files (full, a few minutes)"),
                      t("Reads every game file and compares its SHA-256 with the list; the result goes in Copy info"),
                      self.full_check),
                     (t("Open the logs folder"), t("The files -Log and the diagnostic mode write"),
                      lambda: self.open(logs_dir())),
                     (t("Open the screenshots folder"), t("The F4 menu's screenshots, else the F9 captures"),
                      self.open_screenshots))
            for row, (title, note, command) in enumerate(items, start=1):
                button = ttk.Button(inner, text=title, command=command)
                button.grid(row=row, column=0, sticky="ew", pady=(0, px(8)))
                ttk.Label(inner, text=note, style="Muted.TLabel").grid(row=row, column=1, sticky="w", padx=(px(16), 0),
                                                                       pady=(0, px(8)))
                if command == self.full_check:
                    self.full_check_button = button
            self.sync_full_check_button()

        # Tools > Check game files (LAUNCHER-FULL-CHECK): full_check_game_files on a worker thread, its progress and
        # result through the output queue ("fullcheck" items); the same button cancels it.
        def sync_full_check_button(self):
            """The button's text and state: Cancel while the check runs, greyed while the game runs."""
            button = getattr(self, "full_check_button", None)
            if button is None or not button.winfo_exists():   # pages rebuilt (language, update card): made again
                return
            if getattr(self, "full_check_cancel", None) is not None:
                button.configure(text=t("Cancel the file check"), state="normal")
            else:
                game = self.process is not None and getattr(self, "kind", "") == "game"
                button.configure(text=t("Check game files (full, a few minutes)"),
                                 state="disabled" if game else "normal")

        def full_check(self):
            cancel = getattr(self, "full_check_cancel", None)
            if cancel is not None:
                cancel.set()
                self.set_status_note(t("Cancelling the file check ..."))
                return
            title = t("Check game files (full, a few minutes)")
            self.collect_settings()
            if self.process is not None:
                messagebox.showinfo(title, t("Close the game first: its files are in use.")
                                    if getattr(self, "kind", "") == "game" else
                                    t("Something is already running. Stop it first."))
                return
            if game_running():
                messagebox.showinfo(title, t("Close the game first: its files are in use."))
                return
            if not game_exe_present(self.settings["game_dir"]) and not self.choose_game_folder():
                return
            settings = dict(self.settings)
            cancel = threading.Event()
            self.full_check_cancel = cancel
            self.sync_full_check_button()
            self.show("Play")
            self.append("\n" + t("Checking every game file against the list (SHA-256). This takes a few minutes; "
                                 "PLAY waits until it is done.") + "\n")
            self.log.mark_set("fullcheck", "end-1c")
            self.log.mark_gravity("fullcheck", "left")
            self.set_state("Checking the game files")

            def work():
                last = [0.0]

                def progress(p):
                    now = time.monotonic()
                    if now - last[0] >= 0.5:
                        last[0] = now
                        self.lines.put(("fullcheck", None, ("progress", p)))
                try:
                    result = full_check_game_files(settings, progress=progress, cancel=cancel)
                except Exception as exc:   # never left running: the window must get its button back
                    result = {"state": "error", "total": 0, "problems": [], "new": [], "bytes": 0, "seconds": 0.0,
                              "error": f"{type(exc).__name__}: {exc}"}
                if result["state"] in ("ok", "bad"):
                    result["file"] = write_full_check(result)
                self.lines.put(("fullcheck", None, ("done", result)))
            threading.Thread(target=work, daemon=True).start()

        def full_check_update(self, what, value):
            """A "fullcheck" item of the output queue: the progress line rewritten in place, or the end."""
            if what == "progress":
                self.log.configure(state="normal")
                if "fullcheck" not in self.log.mark_names():   # the Output panel was built again meanwhile
                    self.log.mark_set("fullcheck", "end-1c")
                    self.log.mark_gravity("fullcheck", "left")
                self.log.delete("fullcheck", "fullcheck lineend")
                self.log.insert("fullcheck", full_check_progress_text(value))
                self.log.see("end")
                self.log.configure(state="disabled")
                return
            self.full_check_cancel = None
            self.sync_full_check_button()
            message = full_check_message(value)
            if value.get("file"):
                message += "\n\n" + t("Full list: {path}", path=value["file"])
            self.append("\n" + message + "\n")
            self.state = "Ready"
            self.status_var.set(full_check_summary(value) if value["state"] in ("ok", "bad") else message)
            title = t("Check game files (full, a few minutes)")
            if value["state"] == "ok":
                messagebox.showinfo(title, message)
            elif value["state"] == "cancelled":
                return
            elif value["state"] == "bad":
                messagebox.showerror(title, message)
            else:
                messagebox.showwarning(title, message)

        def fetch_dlss(self):
            if not messagebox.askokcancel(t("Fetch NVIDIA DLSS files"), t(
                    "This downloads about 70 MB from NVIDIA's GitHub (DLSS and Streamline, under NVIDIA's own "
                    "licences).\n\nContinue?")):
                return
            self.run_tool("get_dlss", t("the DLSS download"), "Fetching the DLSS files")

        def fetch_fidelityfx(self):
            if not messagebox.askokcancel(t("Fetch AMD FidelityFX files"), t(
                    "This downloads about 29 MB from AMD's GitHub (the two signed FidelityFX DLLs FSR 3 frame "
                    "generation needs, under AMD's licence); each is checked against its pinned size, hash and AMD's "
                    "signature.\n\nContinue?")):
                return
            self.run_tool("get_fidelityfx", t("the FidelityFX download"), "Fetching the FidelityFX files")

        def rebuild(self):
            self.run_tool("build", t("the runtime build"), "Rebuilding the runtime")

        def clear_cache(self):
            """Tools > Clear shader cache: what and how much, a confirmation, then clear_shader_cache."""
            self.collect_settings()
            if self.process is not None or game_running():
                messagebox.showinfo(t("Clear shader cache"), t("Close the game first: its cache is in use."))
                return
            path = shader_cache_dir(self.settings)
            problem = cache_dir_problem(path, self.settings)
            if problem:
                messagebox.showwarning(t("Clear shader cache"), problem)
                return
            try:
                entries = shader_cache_entries(path) if os.path.isdir(path) else []
            except OSError as exc:   # not read: nothing asked, nothing deleted
                messagebox.showwarning(t("Clear shader cache"),
                                       t("The shader cache could not be deleted: {error}", error=exc))
                return
            if not entries:
                messagebox.showinfo(t("Clear shader cache"), t("The shader cache is already empty."))
                return
            if not messagebox.askokcancel(t("Clear shader cache"), t(
                    "This deletes the content of {path} ({size}): the shaders and pipelines made so far. The list of "
                    "pipelines earlier runs created is kept, so the next start makes them again, which takes a while "
                    "(longer with Precompile every pipeline).\n\nYour saves are not touched.\n\nContinue?",
                    path=path, size=size_text(entries_size(entries))), icon="warning"):
                return
            # The game may have been started (here or elsewhere) while the dialog was open: asked again now.
            done, message = clear_shader_cache(self.settings,
                                               running=lambda: self.process is not None or game_running())
            (messagebox.showinfo if done else messagebox.showwarning)(t("Clear shader cache"), message)

        def run_tool(self, name, what, state):
            try:
                command = tool_command(name)
            except ValueError as exc:
                messagebox.showinfo(t("Tools"), str(exc))
                return
            self.show("Play")
            self.run(command, "tool", what, state)

        def open(self, path):
            try:
                open_folder(path)
            except OSError as exc:
                messagebox.showerror("Mandy", t("Could not open {path}: {error}", path=path, error=exc))

        def open_screenshots(self):
            shots = [d for d in screenshot_dirs() if os.path.isdir(d)]
            self.open(shots[0] if shots else screenshot_dirs()[-1])

        # ---- About
        def build_help(self):
            """Help: the troubleshooting steps (help_steps), each with its button where the launcher does it."""
            px = self.px
            page = self.pages["Help"]
            inner = ttk.Frame(page, padding=(px(28), px(22)))
            inner.grid(row=0, column=0, sticky="nsew")
            ttk.Label(inner, text=t("Help"), font=("Segoe UI Semibold", 20)).pack(anchor="w")
            ttk.Label(inner, text=t("Most stutters and crashes go away with these steps, in this order."),
                      style="Muted.TLabel", wraplength=px(700), justify="left").pack(anchor="w", pady=(px(8), px(14)))
            labels = {"update": t("Update Mandy"), "clear_cache": t("Clear shader cache"),
                      "copy_report": t("Copy info for a bug report")}
            self.help_buttons = {}
            for number, (text, action) in enumerate(help_steps(), 1):
                row = ttk.Frame(inner)
                row.pack(fill="x", anchor="w", pady=(0, px(10)))
                ttk.Label(row, text=f"{number}.", font=("Segoe UI Semibold", 11), width=3).pack(side="left", anchor="n")
                ttk.Label(row, text=text, wraplength=px(560), justify="left").pack(side="left", anchor="n")
                if action:
                    button = ttk.Button(row, text=labels[action], command=getattr(self, action))
                    button.pack(side="right", anchor="n", padx=(px(12), 0))
                    self.help_buttons[action] = button

        def build_about(self):
            px = self.px
            page = self.pages["About"]
            inner = ttk.Frame(page, padding=(px(28), px(22)))
            inner.grid(row=0, column=0, sticky="nsew")
            ttk.Label(inner, text=t("About"), font=("Segoe UI Semibold", 20)).pack(anchor="w")
            ttk.Label(inner, text=t(ABOUT), wraplength=px(700), justify="left").pack(anchor="w", pady=(px(16), 0))
            source = origin_url() or source_url(self.settings)
            ttk.Label(inner, text=t("Update source: {url} (branch {branch})", url=plain_repo(source),
                                    branch=BETA_BRANCH if CHANNEL == "beta" else source_branch(self.settings)),
                      style="Muted.TLabel", wraplength=px(700), justify="left").pack(anchor="w", pady=(px(8), 0))
            # The credits as secondary text; each "  - " line is a list item whose wrapped lines keep its indent.
            credits = ttk.Frame(inner)
            credits.pack(anchor="w", pady=(px(16), 0))
            row, gap = 0, False
            for line in CREDITS.split("\n"):
                if not line:
                    gap = True
                    continue
                top = px(12) if gap else 0
                if line.startswith("  - "):
                    ttk.Label(credits, text="–", style="Muted.TLabel").grid(row=row, column=0, sticky="nw",
                                                                                padx=(px(8), px(8)), pady=(top, 0))
                    ttk.Label(credits, text=line[4:], wraplength=px(670), justify="left",
                              style="Muted.TLabel").grid(row=row, column=1, sticky="w", pady=(top, 0))
                else:
                    ttk.Label(credits, text=line, wraplength=px(700), justify="left", style="Muted.TLabel").grid(
                        row=row, column=0, columnspan=2, sticky="w", pady=(top, 0))
                row, gap = row + 1, False

    def apply_icon(root):
        """Mandy's icon on the window and the taskbar (icon_files): the .ico where Windows takes one, the PNG too."""
        png, ico = icon_files()
        try:
            if ico and WINDOWS:
                root.iconbitmap(default=ico)
            if png:
                root.icon_image = tk.PhotoImage(file=png)   # kept: Tk drops an image nothing refers to
                root.iconphoto(True, root.icon_image)
        except tk.TclError:
            pass

    def first_run(root, preview: bool = False) -> bool:
        """The installed app's first start (no repository yet): the player picks a Mandy folder they have, or the
        launcher downloads it (git clone; without Git, the repository's zip). True once one is saved. Drawn in the
        launcher's dark look with plain Tk widgets: the Launcher's ttk styles do not exist yet. A preview
        (--preview-first-run) saves and downloads nothing."""
        done = {"ok": False}
        results: queue.Queue = queue.Queue()
        k = window_scale(root)
        px = lambda n: int(n * k)   # noqa: E731
        root.title("Mandy")
        root.configure(bg=BG)
        root.resizable(False, False)
        frame = tk.Frame(root, bg=BG, padx=px(32), pady=px(28))
        frame.pack(fill="both", expand=True)
        # The brand, as the launcher's nav shows it: the icon (when the app has one) beside "Mandy" / "Launcher".
        brand = tk.Frame(frame, bg=BG)
        brand.pack(anchor="w")
        png, _ico = icon_files()
        if png:
            try:
                image = tk.PhotoImage(file=png)
                step = max(1, image.width() // px(40))
                root.brand_image = image.subsample(step, step)   # kept: Tk drops an image nothing refers to
                tk.Label(brand, image=root.brand_image, bg=BG).pack(side="left", padx=(0, px(12)))
            except tk.TclError:
                pass
        names = tk.Frame(brand, bg=BG)
        names.pack(side="left")
        tk.Label(names, text="Mandy", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 15)).pack(anchor="w")
        tk.Label(names, text=t("Launcher"), bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        tk.Label(frame, text=t("Welcome to Mandy"), bg=BG, fg=TEXT, font=("Segoe UI Semibold", 20)).pack(
            anchor="w", pady=(px(24), 0))
        tk.Label(frame, text=t("Mandy needs its folder: the scripts and the runtime's source (no game files). Pick "
                               "a Mandy folder you already have, or download it."), bg=BG, fg=MUTED,
                 font=("Segoe UI", 10), wraplength=px(480), justify="left").pack(anchor="w", pady=(px(8), px(24)))
        status = tk.StringVar(value="")
        buttons = tk.Frame(frame, bg=BG)
        buttons.pack(anchor="w")
        tk.Label(frame, textvariable=status, bg=BG, fg=MUTED, font=("Segoe UI", 9), wraplength=px(480),
                 justify="left").pack(anchor="w", pady=(px(16), 0))

        def finish(folder):
            if not preview:
                remember_repo(folder)
            done["ok"] = True
            root.quit()

        def pick():
            folder = filedialog.askdirectory(parent=root, title=t("Your Mandy folder"))
            if not folder:
                return
            if not is_mandy_repo(folder):
                messagebox.showwarning("Mandy", t("This is not a Mandy folder: it has no scripts/play-d3d12.ps1 and "
                                                  "d3d12/scripts/play-nvidia.ps1."), parent=root)
                return
            finish(folder)

        state = {"git_failed": False, "busy": False}
        zip_link = QuietButton(frame, t("Download a zip instead"), lambda: download(use_zip=True), k)

        def download(use_zip=False):
            if state["busy"]:
                return
            folder = default_repo_dir()
            if is_mandy_repo(folder):
                finish(folder)
                return
            if os.path.isdir(folder) and os.listdir(folder):
                messagebox.showwarning("Mandy", t("{folder} is not empty: empty it or pick your Mandy folder.",
                                                  folder=folder), parent=root)
                return
            git = find_git()
            saved = load_settings()
            url, branch = source_url(saved), source_branch(saved)
            # Git is required: it is installed first; the zip is the last resort, only once its install failed.
            failed = state["git_failed"] or use_zip
            zip_url = archive_url(url, branch, probe=gitea_probe) if not git and failed else None
            plan = first_download_plan(bool(git), failed, zip_url)
            if plan == "need_git" or (plan == "install_git" and not WINDOWS):
                messagebox.showwarning("Mandy", shown_problem(ZIP_NEEDS_GIT), parent=root)
                return
            if plan == "install_git":
                text = t("Mandy's folder is downloaded with Git from {url} into {folder}. Git is not installed: it is "
                         "installed first (Windows may ask for permission).\n\nContinue?", url=plain_repo(url),
                         folder=folder)
            elif plan == "zip":
                text = t("Mandy's folder is downloaded as a zip from {url} into {folder}. Update Mandy needs Git: "
                         "the launcher asks for it again at start.\n\nContinue?", url=plain_repo(url), folder=folder)
            else:
                text = t("Mandy's folder is downloaded with Git from {url} into {folder}.\n\nContinue?",
                         url=plain_repo(url), folder=folder)
            if not messagebox.askokcancel("Mandy", text, parent=root) or preview:
                return
            zip_link.pack_forget()
            set_busy(True)
            status.set(t("Installing Git first ... (a few minutes)") if plan == "install_git" else
                       t("Downloading Mandy ... (a few minutes)"))

            def work():
                try:
                    git_now = git
                    if plan == "install_git":
                        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
                        installed = subprocess.run(deps_install_command([deps.GIT], find_winget()),
                                                   capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                                   check=False, **kwargs)
                        deps.refresh_path()
                        git_now = find_git()
                        if not git_now:
                            tail = (installed.stderr or installed.stdout or "").strip()[-300:]
                            results.put(GitInstallFailed(tail or t("Git is still not found after its install.")))
                            return
                    if git_now:
                        os.makedirs(os.path.dirname(folder), exist_ok=True)
                        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
                        command = clone_command(git_now, folder, url, branch)

                        def clone(args):
                            return subprocess.run([command[0], *args], capture_output=True, text=True,
                                                  stdin=subprocess.DEVNULL, check=False, **kwargs)

                        def retried(line):
                            print(line, flush=True)
                            # A half-made folder from the first try would stop the second clone.
                            if os.path.isdir(folder) and not is_mandy_repo(folder):
                                shutil.rmtree(folder, ignore_errors=True)
                        cloned = tls_retry(clone, command[1:], log=retried)
                        if cloned.returncode != 0:
                            raise GitCloneFailed((cloned.stderr or cloned.stdout or "git clone failed").strip()[-300:])
                    else:
                        archive = os.path.join(os.path.dirname(folder), "mandy-source.zip")
                        os.makedirs(folder, exist_ok=True)
                        http_download(zip_url, archive)
                        try:
                            unpack_source_zip(archive, folder)
                        finally:
                            os.remove(archive)
                    results.put(None if is_mandy_repo(folder) else
                                OSError(t("the download has no Mandy start scripts")))
                except Exception as exc:
                    results.put(exc)

            def wait():
                try:
                    error = results.get_nowait()
                except queue.Empty:
                    root.after(200, wait)
                    return
                if error is None:
                    finish(folder)
                    return
                set_busy(False)
                if isinstance(error, GitInstallFailed):
                    # The last resort, offered only now: the zip (Update Mandy waits for Git until it is there).
                    state["git_failed"] = True
                    status.set(t("Git could not be installed: {error}", error=error) + " " +
                               t("Try again, or download a zip instead."))
                    zip_link.pack(anchor="w", pady=(px(8), 0))
                    return
                status.set(download_error_text(error))
            threading.Thread(target=work, daemon=True).start()
            root.after(200, wait)

        # The main action is the PLAY pill's look (capitals, no play mark); the other, a quiet raised button under
        # it. Each as wide as its text, at least the pill's width: a long translation is never cut.
        import tkinter.font as tkfont
        label = t("Download Mandy").upper()
        pill_font = tkfont.Font(family="Segoe UI", size=13, weight="bold")
        pill_w, pill_h = max(px(260), pill_font.measure(label) + px(64)), px(52)
        pill = tk.Canvas(buttons, width=pill_w, height=pill_h, bg=BG, highlightthickness=0, cursor="hand2")
        pill_lines = gradient_pill(pill, pill_w, pill_h, label, size=13)
        pill.pack(anchor="w")
        pill.bind("<Button-1>", lambda _e: download())
        pill.bind("<Enter>", lambda _e: colour_pill(pill, pill_lines, True, not state["busy"]))
        pill.bind("<Leave>", lambda _e: colour_pill(pill, pill_lines, False, not state["busy"]))
        have = QuietButton(buttons, t("Use a Mandy folder I have"), lambda: state["busy"] or pick(), k)
        have.pack(anchor="w", fill="x", pady=(px(12), 0))

        def set_busy(on: bool):
            state["busy"] = on
            colour_pill(pill, pill_lines, False, not on)
            pill.configure(cursor="arrow" if on else "hand2")
            have.set_enabled(not on)

        root.bind("<Return>", lambda _e: download())
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.update_idletasks()
        x = max(0, (root.winfo_screenwidth() - root.winfo_reqwidth()) // 2)
        y = max(0, (root.winfo_screenheight() - root.winfo_reqheight()) // 3)
        root.geometry(f"+{x}+{y}")
        root.mainloop()
        return done["ok"]

    enable_dpi_awareness()
    set_app_id()
    os.environ.update(tool_python_env())   # the start scripts' Python tools run on the installed app's Python
    settings = load_settings()
    STRINGS.clear()
    STRINGS.update(load_strings(pick_language(settings["language"], system_language())))
    root = tk.Tk()
    messagebox.root = root
    apply_icon(root)
    dark_window(root)   # the first start's window and the launcher's: the same root
    preview = PREVIEW_FIRST_RUN in sys.argv[1:]
    if preview or (FROZEN and not is_mandy_repo(REPO)):
        chosen = first_run(root, preview)
        root.destroy()
        if chosen and not preview:
            # Started again: every default of this module takes the repository from the settings at its start.
            subprocess.Popen(launcher_command())
        return 0
    if not settings["game_dir"].strip():
        # A repository made with make_game.py names the game in game_path.txt: the installed app starts from it.
        settings["game_dir"] = game_dir_from_repo(REPO)
    # The first start (no settings saved yet): the Auto preset once, said on the Play card. Never over saved ones.
    settings, auto = auto_first_start(settings, read_entries(), physical_memory_bytes())
    try:
        app = Launcher(root, settings)
        if auto:
            app.show_auto(auto)
        if BOOTSTRAP_NOTE.get("setup"):
            app.append(t("Mandy Setup {version} or newer is needed for this update: download it from {url}",
                         version=BOOTSTRAP_NOTE["setup"], url=releases_url(settings)) + "\n")
        elif BOOTSTRAP_NOTE.get("fallback"):
            app.append(t("The repository's launcher could not start, so the installed one runs. Copy info for a bug "
                         "report says why.") + "\n")
    except Exception:
        # The window could not be built: say why in a dialog too, since Launcher.bat's console may be hidden.
        text = traceback.format_exc()
        print(text, file=sys.stderr)
        try:
            tk_messagebox.showerror("Mandy Launcher", "The launcher could not open its window:\n\n" + text[-1500:])
        except tk.TclError:
            pass
        return 1
    root.mainloop()
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == RUN_PYTHON:
        return run_python(sys.argv[2:])
    launcher = repo_launcher()
    if launcher:
        need = needed_bootstrap(launcher)
        if need > BOOTSTRAP_VERSION:
            BOOTSTRAP_NOTE["setup"] = need
        else:
            code = hand_over(launcher, sys.argv)
            if code is not None:
                return code
            print("Mandy: the repository's launcher could not start; using the installed one.", file=sys.stderr)
            BOOTSTRAP_NOTE["fallback"] = True
    if len(sys.argv) >= 2 and sys.argv[1] == "--update":
        rest = sys.argv[2:]
        paths = [a for a in rest if a != "--install-git"]

        def ask() -> bool:
            """A console asks before installing Git; the launcher's window passes --install-git instead."""
            if sys.stdin is None or not sys.stdin.isatty():
                return False
            try:
                answer = input("Git is needed and not installed. Install it now with winget? [y/N] ")
            except EOFError:
                return False
            return answer.strip().lower() in ("y", "yes", "o", "oui")
        saved = load_settings()
        return run_update(paths[0] if paths else REPO, install="--install-git" in rest, ask=ask,
                          url=source_url(saved), branch=followed_branch(saved, CHANNEL))
    return run_gui()


def console_streams() -> None:
    """The installed app is a window without a console, so PyInstaller gives it no sys.stdout; started as --update
    by the launcher, its output pipe is there all the same: it is opened, so the update's lines reach the window."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        if getattr(sys, name) is None:
            try:
                setattr(sys, name, open(fd, "w", encoding="utf-8", errors="replace", newline="\n",
                                        closefd=False))
            except OSError:
                pass
    if sys.stdout is not None:
        sys.stdout.reconfigure(errors="replace")


if __name__ == "__main__":
    console_streams()
    try:  # a redirected stdout is strict ANSI code page under -I; write '?' for what it cannot encode
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    raise SystemExit(main())
